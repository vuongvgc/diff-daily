"""Multi-stage Gemini scriptwriter (Outline -> Multi-Section Generation + NotebookLM Source MD)."""

from __future__ import annotations

import json
import logging
import os
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any, Literal

from google import genai
from google.genai import types
from pydantic import BaseModel, Field
from tenacity import retry, stop_after_attempt, wait_exponential

from src.fetcher import fetch_urls_content, format_extracted_documents

logger = logging.getLogger(__name__)


# --- Pydantic Schemas for Gemini Structured Output ---

class OutlineSection(BaseModel):
    chapter_number: int = Field(description="Thứ tự chương từ 1 đến 5")
    title: str = Field(description="Tiêu đề ngắn gọn, hấp dẫn của chương")
    key_points: list[str] = Field(description="3-5 ý chính sẽ phân tích sâu trong chương này")
    target_words: int = Field(description="Số từ mục tiêu cho chương này (khoảng 550-700)")
    contains_english_dialogue: bool = Field(
        default=False,
        description="True nếu chương này có hội thoại tiếng Anh giữa Andrew và Ava (chỉ dùng cho Tập 3 Thứ 2-Thứ 6)",
    )


class EpisodeOutline(BaseModel):
    episode_title: str = Field(description="Tiêu đề chính thức của tập podcast bằng tiếng Việt")
    chosen_topic: str = Field(description="Chủ đề cốt lõi cụ thể đã chọn (ngắn gọn để lưu lịch sử tránh lặp)")
    summary_bullets: list[str] = Field(
        description="4-5 gạch đầu dòng tóm tắt các điểm chính để làm caption Telegram"
    )
    selected_urls: list[str] = Field(
        default_factory=list,
        description="Danh sách 5-7 URL bài báo gốc chính xác đã chọn từ nguồn RSS để hệ thống tải toàn văn (để rỗng nếu không dùng RSS)",
    )
    sections: list[OutlineSection] = Field(description="Danh sách 4 đến 5 chương mạch lạc")


class DialogueTurn(BaseModel):
    speaker: Literal["Minh", "Linh", "Andrew", "Ava"] = Field(
        description="Tên người nói. Tiếng Việt dùng Minh/Linh. Hội thoại tiếng Anh mẫu dùng Andrew/Ava."
    )
    lang: Literal["vi", "en"] = Field(
        description="'vi' cho Minh/Linh, 'en' cho các câu thoại tiếng Anh chuẩn của Andrew/Ava."
    )
    text: str = Field(
        description="Lời thoại tự nhiên để đọc thành tiếng. KHÔNG chứa markdown (*, #, `), KHÔNG chứa emoji hay ghi chú trong ngoặc vuông."
    )


class SectionScript(BaseModel):
    chapter_title: str
    turns: list[DialogueTurn]
    rolling_summary: str = Field(
        description="Tóm tắt 2-3 câu những gì vừa bàn để chuyển mạch mượt sang chương tiếp theo"
    )


@dataclass
class EpisodeContent:
    episode_num: int
    date_str: str
    day_vn: str
    title: str
    chosen_topic: str
    summary_bullets: list[str]
    sections: list[SectionScript]
    source_markdown: str
    word_count: int = 0
    metadata: dict[str, Any] = field(default_factory=dict)


DEFAULT_GEMINI_MODEL = "gemini-3.5-flash-lite"
DEEP_DIVE_GEMINI_MODEL = "gemini-3.6-flash"
FALLBACK_GEMINI_MODELS = [
    "gemini-3.5-flash-lite",
    "gemini-3.5-flash",
    "gemini-flash-latest",
]


class ScriptWriter:
    """Generates NotebookLM-ready Markdown source docs and 20-min multi-section podcast scripts."""

    def __init__(
        self,
        api_key: str | None = None,
        model_name: str | None = None,
    ) -> None:
        self.api_key = api_key or os.getenv("GEMINI_API_KEY")
        if not self.api_key:
            raise ValueError("GEMINI_API_KEY is required.")
        self.default_model = model_name or os.getenv("GEMINI_MODEL", DEFAULT_GEMINI_MODEL)
        self.ep2_model = os.getenv("GEMINI_EP2_MODEL", DEEP_DIVE_GEMINI_MODEL)
        self.model_name = self.default_model
        self.client = genai.Client(api_key=self.api_key)

    def _candidate_models(self) -> list[str]:
        models = [self.model_name]
        for m in FALLBACK_GEMINI_MODELS:
            if m not in models:
                models.append(m)
        return models

    @retry(
        reraise=True,
        stop=stop_after_attempt(5),
        wait=wait_exponential(multiplier=2, min=3, max=45),
    )
    def _generate_with_fallback(
        self,
        contents: str,
        config: types.GenerateContentConfig,
    ) -> Any:
        last_err: Exception | None = None
        candidates = self._candidate_models()
        for idx, model in enumerate(candidates):
            has_next = idx < len(candidates) - 1
            try:
                resp = self.client.models.generate_content(
                    model=model,
                    contents=contents,
                    config=config,
                )
                if model != self.model_name:
                    logger.info("Switched active Gemini model to fallback: %s", model)
                    self.model_name = model
                return resp
            except Exception as exc:
                err_str = str(exc)
                if "404" in err_str or "NOT_FOUND" in err_str:
                    logger.warning("Gemini model '%s' not available (404), trying next fallback...", model)
                    last_err = exc
                    continue
                if has_next and ("429" in err_str or "RESOURCE_EXHAUSTED" in err_str):
                    logger.warning(
                        "Gemini model '%s' hit rate/daily quota (429), switching to fallback '%s'...",
                        model,
                        candidates[idx + 1],
                    )
                    last_err = exc
                    continue
                raise
        raise last_err or RuntimeError("All candidate Gemini models failed.")

    def _call_gemini_structured(
        self,
        prompt: str,
        schema: type[BaseModel],
        system_instruction: str,
        temperature: float = 0.75,
    ) -> Any:
        response = self._generate_with_fallback(
            contents=prompt,
            config=types.GenerateContentConfig(
                system_instruction=system_instruction,
                response_mime_type="application/json",
                response_schema=schema,
                temperature=temperature,
            ),
        )
        raw_text = response.text
        if not raw_text:
            raise RuntimeError("Gemini returned an empty response.")
        return schema.model_validate_json(raw_text)

    def _call_gemini_markdown(
        self,
        prompt: str,
        system_instruction: str,
        temperature: float = 0.5,
        use_google_search: bool = False,
    ) -> str:
        if use_google_search:
            try:
                response = self._generate_with_fallback(
                    contents=prompt,
                    config=types.GenerateContentConfig(
                        system_instruction=system_instruction,
                        temperature=temperature,
                        tools=[types.Tool(google_search=types.GoogleSearch())],
                    ),
                )
                text = (response.text or "").strip()
                if text:
                    logger.info("Step 2 grounded with live Google Search.")
                    return text
            except Exception as exc:
                logger.warning(
                    "Google Search grounding unavailable (%s); falling back to standard generation.",
                    exc,
                )

        response = self._generate_with_fallback(
            contents=prompt,
            config=types.GenerateContentConfig(
                system_instruction=system_instruction,
                temperature=temperature,
            ),
        )
        return (response.text or "").strip()

    def _build_episode_brief_prompt(
        self,
        episode_num: int,
        now: datetime,
        schedule_cfg: dict[str, Any],
        news_digest: str,
        recent_topics: list[str],
        selected_seed_topic: str,
        weekly_ep2_topics: list[str],
        curriculum_lesson: dict[str, Any] | None = None,
        previous_lesson: dict[str, Any] | None = None,
        spaced_rep_lesson: dict[str, Any] | None = None,
    ) -> tuple[str, str]:
        day_name = now.strftime("%A")
        day_cfg = schedule_cfg["days"][day_name]
        day_vn = day_cfg["vn_name"]
        date_str = now.strftime("%Y-%m-%d")

        avoid_str = (
            "\n".join(f"- {t}" for t in recent_topics)
            if recent_topics
            else "(Chưa có lịch sử)"
        )

        if episode_num == 1:
            ep1_cfg = schedule_cfg["episode_1_daily"]
            system_msg = (
                "Bạn là biên tập viên trưởng của podcast công nghệ & thời sự cao cấp 'Cron-Cast Morning'. "
                "Nhiệm vụ: chọn lọc tin đắt giá, phân tích bản chất sâu sắc như NotebookLM Audio Overview."
            )
            brief = f"""
Ngày phát sóng: {day_vn}, {date_str}
Tập 1/3: {ep1_cfg['title_prefix']}

Yêu cầu biên tập:
{ep1_cfg['instructions']}

Nguồn tin RSS thu thập trong 24-36h qua:
{news_digest}
"""
            return system_msg, brief

        if episode_num == 2:
            ep2_cfg = day_cfg["episode_2"]
            weekly_context = ""
            if day_name == "Saturday":
                if weekly_ep2_topics:
                    weekly_context += (
                        "\nCác chủ đề Tập 2 đã phát trong tuần (Thứ 2 - Thứ 6) cần kết nối:\n"
                        + "\n".join(f"- {t}" for t in weekly_ep2_topics)
                    )
                if spaced_rep_lesson:
                    weekly_context += (
                        f"\n\nÔn tập giãn cách (Spaced Repetition — dành ~3 phút ở Chương 4 hoặc 5): "
                        f"Hãy nhắc lại ngắn gọn các nguyên lý cốt lõi của bài đã học ngày {spaced_rep_lesson.get('date', '')}: "
                        f"'{spaced_rep_lesson.get('title', '')}' (ID: {spaced_rep_lesson.get('lesson_id', '')}) "
                        f"và đặt 2 câu hỏi tự kiểm tra (Active Recall) cho người lái xe."
                    )

            curriculum_block = ""
            if curriculum_lesson:
                bridge_note = (
                    f"\n- Bài học liền trước trong cùng lộ trình (cần nhắc lại ~30-45 giây ở đầu Chương 1 để móc nối kiến thức cũ -> mới): "
                    f"[{previous_lesson.get('lesson_id')}] {previous_lesson.get('title')} (học ngày {previous_lesson.get('date')})"
                    if previous_lesson
                    else "\n- Đây là bài mở đầu của lộ trình này: hãy giới thiệu ngắn gọn bản đồ kiến thức tổng quan của track trước khi đi sâu."
                )
                curriculum_block = f"""
Lộ trình học có hệ thống (Curriculum):
- Track: {curriculum_lesson.get('track_name')} (Bài {curriculum_lesson.get('lesson_index')}/{curriculum_lesson.get('total_lessons')} — Cấp độ {curriculum_lesson.get('level')})
- Mã bài: {curriculum_lesson.get('id')}
- Chủ đề chính hôm nay (BẮT BUỘC bám sát): {curriculum_lesson.get('title')}
- Trọng tâm kỹ thuật cần làm rõ: {curriculum_lesson.get('focus')}{bridge_note}
"""
            elif selected_seed_topic:
                curriculum_block = f"\nChủ đề ưu tiên cho hôm nay: {selected_seed_topic}\n"
            else:
                curriculum_block = (
                    "\nNgười học đã hoàn thành toàn bộ lộ trình cơ bản của Track này. "
                    "Hãy thiết kế một bài **Level 4 (Advanced Production Case Study / Staff-level Deep Dive)** "
                    "hoàn toàn mới, không trùng khái niệm với các bài đã học bên dưới.\n"
                )

            system_msg = (
                "Bạn là Principal Software Architect & Systems Engineer. "
                "Bạn dạy theo lộ trình có hệ thống (từ nguyên lý gốc đến trade-offs thực tế trong production), "
                "biết móc nối bài cũ với bài mới để người nghe xây dựng mental model vững chắc."
            )
            rss_grounding = (
                f"\nCác bài viết mới nhất từ blog chuyên ngành (chọn 2-4 URL liên quan nhất đưa vào `selected_urls` để tải toàn văn và lồng ghép ví dụ thực tế mới nhất vào bài):\n{news_digest}\n"
                if news_digest
                else ""
            )
            brief = f"""
Ngày phát sóng: {day_vn}, {date_str}
Tập 2/3 — Chuyên đề: {ep2_cfg['theme']}
Mô tả: {ep2_cfg['description']}
{curriculum_block}{weekly_context}{rss_grounding}

Các chủ đề đã phát trước đây (TUYỆT ĐỐI KHÔNG LẶP LẠI NỘI DUNG CŨ):
{avoid_str}
"""
            return system_msg, brief

        # Episode 3
        ep3_cfg = day_cfg["episode_3"]
        mode = ep3_cfg.get("mode", "english_workplace_and_relax")
        priority_override = ""
        if selected_seed_topic:
            priority_override = f"\nChủ đề ưu tiên người nghe đặt hàng cho hôm nay: {selected_seed_topic}\n"
        elif curriculum_lesson:
            bridge_note = (
                f"\n- Bài tiếng Anh liền trước cùng ngày: {previous_lesson.get('title')} (học ngày {previous_lesson.get('date')}) — có thể nhắc nhanh 1-2 cụm từ cũ để ôn tập."
                if previous_lesson
                else ""
            )
            priority_override = (
                f"\nLộ trình Tiếng Anh Công Sở (Bài {curriculum_lesson.get('lesson_index')}/{curriculum_lesson.get('total_lessons')} — Level {curriculum_lesson.get('level')}):\n"
                f"- Tình huống cụ thể hôm nay: {curriculum_lesson.get('title')}\n"
                f"- Trọng tâm mẫu câu & sắc thái: {curriculum_lesson.get('focus')}{bridge_note}\n"
            )
        if mode == "english_workplace_and_relax":
            system_msg = (
                "Bạn là chuyên gia đào tạo tiếng Anh công sở cho Software Engineers (level B1-B2) "
                "kiêm host podcast hài hước, sâu sắc."
            )
            brief = f"""
Ngày phát sóng: {day_vn}, {date_str}
Tập 3/3 — Luyện Nghe Tiếng Anh Công Sở & Thư Giãn Cuối Chuyến (20 phút)
{priority_override}
Cấu trúc BẮT BUỘC gồm 5 chương:
- Chương 1, 2, 3 (tổng ~12 phút, ~1.700 từ): Luyện phản xạ tiếng Anh chuyên ngành Software Engineering (B1-B2).
  + Tình huống hôm nay: {ep3_cfg['english_scenario']}
  + Trọng tâm: {ep3_cfg['english_focus']}
  + QUAN TRỌNG: Đánh dấu `contains_english_dialogue = true` cho Chương 1, 2, 3.
  + Trong mỗi chương tiếng Anh: Minh & Linh giới thiệu ngữ cảnh bằng tiếng Việt -> Andrew & Ava đóng vai hội thoại tiếng Anh chuẩn, chậm rõ (mỗi câu ngắn vừa phải, tự nhiên) -> Minh & Linh phân tích cụm từ hay, sắc thái giao tiếp (nuance) và lỗi hay gặp của dev Việt.
- Chương 4 & 5 (tổng ~8 phút, ~1.100 từ): Thư giãn cuối chuyến (`contains_english_dialogue = false`).
  + Chủ đề: {ep3_cfg['relax_theme']}

Các chủ đề đã phát gần đây (tránh lặp tình huống y hệt):
{avoid_str}
"""
        else:
            system_msg = (
                "Bạn là biên tập viên podcast cuối tuần am hiểu công nghệ, chiến thuật bóng đá "
                "(Ngoại hạng Anh, La Liga, Real Madrid) và các câu chuyện đời sống truyền cảm hứng."
            )
            brief = f"""
Ngày phát sóng: {day_vn}, {date_str}
Tập 3/3 — Cuối Tuần Thư Giãn, Công Nghệ & Chiến Thuật Bóng Đá (20 phút)
{priority_override}
Mô tả: {ep3_cfg['description']}
Lưu ý: Tất cả các chương đều dùng tiếng Việt (Minh và Linh), `contains_english_dialogue = false`.

Tin tức thể thao & công nghệ tham khảo cuối tuần:
{news_digest}

Các chủ đề đã phát gần đây (tránh lặp lại):
{avoid_str}
"""
        return system_msg, brief

    async def generate_episode(
        self,
        episode_num: int,
        now: datetime,
        schedule_cfg: dict[str, Any],
        news_digest: str = "",
        recent_topics: list[str] | None = None,
        selected_seed_topic: str = "",
        weekly_ep2_topics: list[str] | None = None,
        curriculum_lesson: dict[str, Any] | None = None,
        previous_lesson: dict[str, Any] | None = None,
        spaced_rep_lesson: dict[str, Any] | None = None,
        extra_reference_docs: str = "",
    ) -> EpisodeContent:
        """Run 3-step pipeline: 1) Outline -> 1.5) Deep Article Fetch -> 2) Grounded Source MD -> 3) Debate Script."""
        recent_topics = recent_topics or []
        weekly_ep2_topics = weekly_ep2_topics or []
        day_name = now.strftime("%A")
        day_vn = schedule_cfg["days"][day_name]["vn_name"]
        date_str = now.strftime("%Y-%m-%d")
        podcast_cfg = schedule_cfg["podcast"]
        sections_count = int(podcast_cfg.get("sections_per_episode", 5))

        # Route Episode 2 (technical deep dive) to stronger model with automatic fallback to flash-lite
        self.model_name = self.ep2_model if episode_num == 2 else self.default_model
        logger.info("[Ep %d] Active Gemini model: %s", episode_num, self.model_name)

        system_msg, brief = self._build_episode_brief_prompt(
            episode_num=episode_num,
            now=now,
            schedule_cfg=schedule_cfg,
            news_digest=news_digest,
            recent_topics=recent_topics,
            selected_seed_topic=selected_seed_topic,
            weekly_ep2_topics=weekly_ep2_topics,
            curriculum_lesson=curriculum_lesson,
            previous_lesson=previous_lesson,
            spaced_rep_lesson=spaced_rep_lesson,
        )

        # STEP 1: Generate Outline
        logger.info("[Ep %d] Step 1/3: Generating %d-chapter outline...", episode_num, sections_count)
        url_pick_rule = (
            "- BẮT BUỘC điền `selected_urls` gồm đúng 5-7 URL bài báo gốc (copy nguyên văn trường `Link` từ nguồn tin RSS bên trên) mà bạn chọn để phân tích sâu, giúp hệ thống tải toàn văn bài gốc trước khi viết."
            if news_digest
            else "- Để `selected_urls: []`."
        )
        extra_ref_preview = (
            f"\nTài liệu gốc người nghe cung cấp (ưu tiên bám sát số liệu/luận điểm trong đây):\n{extra_reference_docs[:6000]}\n"
            if extra_reference_docs
            else ""
        )
        outline_prompt = f"""
Hãy lập dàn ý chi tiết cho tập podcast dài ~20 phút (~2.800 từ tiếng Việt) gồm đúng {sections_count} chương nối tiếp nhau mạch lạc.

{brief}{extra_ref_preview}

Yêu cầu:
- Tổng `target_words` của {sections_count} chương cộng lại nằm trong khoảng 2700 - 3000 từ.
- Mỗi chương phải có góc nhìn sâu, ví dụ cụ thể, có điểm đáng tranh luận, không chung chung.
- `summary_bullets` gồm 4-5 gạch đầu dòng ngắn gọn, súc tích.
{url_pick_rule}
"""
        outline: EpisodeOutline = self._call_gemini_structured(
            prompt=outline_prompt,
            schema=EpisodeOutline,
            system_instruction=system_msg,
            temperature=0.65,
        )
        logger.info(
            "[Ep %d] Outline created: %s (%d chapters, %d selected URLs)",
            episode_num,
            outline.episode_title,
            len(outline.sections),
            len(outline.selected_urls),
        )

        # STEP 1.5: Deep Full-Article Extraction for selected RSS URLs (Ep 1 & Weekend Ep 3)
        deep_articles_md = ""
        if outline.selected_urls:
            logger.info("[Ep %d] Extracting full text for %d selected articles...", episode_num, len(outline.selected_urls))
            docs = await fetch_urls_content(
                outline.selected_urls,
                max_chars_per_url=3200,
                max_urls=7,
            )
            deep_articles_md = format_extracted_documents(docs)

        grounding_blocks = [b for b in (deep_articles_md, extra_reference_docs) if b.strip()]
        grounding_section = (
            "\n\n## TOÀN VĂN TÀI LIỆU GỐC (ƯU TIÊN TRÍCH DẪN SỐ LIỆU, BENCHMARK VÀ CHI TIẾT KỸ THUẬT THẬT TỪ ĐÂY):\n\n"
            + "\n\n".join(grounding_blocks)
            if grounding_blocks
            else ""
        )

        # STEP 2: Generate NotebookLM-ready Source Reference Markdown
        # Enable live Google Search Grounding for Episode 2 (especially valuable for fast-moving Salesforce Agentforce & AI Engineering)
        use_search_grounding = episode_num == 2 and not extra_reference_docs
        logger.info(
            "[Ep %d] Step 2/3: Generating NotebookLM-ready Markdown source brief (google_search=%s)...",
            episode_num,
            use_search_grounding,
        )
        source_md_prompt = f"""
Hãy viết một tài liệu tổng hợp chuyên sâu bằng Markdown (dùng để người nghe nạp trực tiếp vào NotebookLM tạo Audio Overview hoặc tra cứu lại sau khi lái xe).

Tiêu đề tập: {outline.episode_title}
Ngày: {day_vn}, {date_str}
Chủ đề cốt lõi: {outline.chosen_topic}
Dàn ý các chương:
{json.dumps(outline.model_dump(), ensure_ascii=False, indent=2)}

Dữ liệu đầu vào / Nguồn tin:
{brief}{grounding_section}

Yêu cầu cấu trúc file Markdown:
1. `# {outline.episode_title}` và metadata (Ngày, Tập {episode_num}/3, Chủ đề).
2. `## Tóm tắt nhanh (Executive Summary)` với các bullet chính.
3. Các phần phân tích sâu theo từng chương: nêu rõ nguyên lý, SỐ LIỆU THẬT, trích dẫn/case study production cụ thể (từ toàn văn bài báo gốc hoặc nguồn thực tế uy tín), trade-offs, các điểm gây tranh cãi (để 2 host phản biện nhau), bảng so sánh (nếu phù hợp).
   - Nếu là Tập 1: giữ lại đầy đủ tên nguồn và link bài gốc, tuyệt đối bám sát chi tiết từ toàn văn bài báo gốc thay vì suy diễn chung chung.
   - Nếu là Tập 3 (Thứ 2-Thứ 6): trình bày rõ kịch bản hội thoại tiếng Anh mẫu + bảng từ vựng / cấu trúc câu (Expression, Nghĩa, Cách dùng thực tế).
4. `## Câu hỏi gợi mở cho NotebookLM / Tự suy ngẫm`: 3-5 câu hỏi hay để đào sâu thêm.
Viết giàu thông tin, mật độ kiến thức cao (~1.400 - 2.000 từ), rõ ràng, sạch đẹp.
"""
        source_doc_body = self._call_gemini_markdown(
            prompt=source_md_prompt,
            system_instruction=system_msg,
            temperature=0.45,
            use_google_search=use_search_grounding,
        )

        # STEP 3: Multi-Section Dialogue Script Generation
        logger.info("[Ep %d] Step 3/3: Generating dialogue script across %d sections...", episode_num, len(outline.sections))
        hosts_cfg = podcast_cfg["hosts"]
        dialogue_system = f"""
Bạn là biên kịch podcast TRANH LUẬN & BÀN TRÒN KỸ THUẬT sắc bén (phong cách All-In Podcast / NotebookLM deep banter bằng tiếng Việt đời thường) giữa 2 kỹ sư senior ngang cơ nhau.

Nhân vật (NGANG CƠ — KHÔNG CÓ THẦY VÀ TRÒ):
- Minh (`speaker: "Minh"`, `lang: "vi"`): {hosts_cfg['minh']['role']}.
- Linh (`speaker: "Linh"`, `lang: "vi"`): {hosts_cfg['linh']['role']}.
- Andrew (`speaker: "Andrew"`, `lang: "en"`): {hosts_cfg['andrew']['role']} (CHỈ dùng khi chương có `contains_english_dialogue: true`).
- Ava (`speaker: "Ava"`, `lang: "en"`): {hosts_cfg['ava']['role']} (CHỈ dùng khi chương có `contains_english_dialogue: true`).

QUY TẮC BẮT BUỘC ĐỂ NGHE NHƯ TRANH LUẬN THẬT (CHỐNG CẢM GIÁC "TRẢ BÀI / HỎI-ĐÁP"):
1. CẤM TUYỆT ĐỐI kiểu Hỏi-Đáp sách giáo khoa: Cấm Linh đóng vai người hỏi ("Minh ơi, X là gì?", "Vậy ưu điểm của Y là gì?") rồi Minh đọc bài giải thích dài. Cả hai đều là kỹ sư kỳ cựu đã biết khái niệm đó rồi — họ đang ĐÁNH GIÁ, BẮT BẺ và TRANH LUẬN xem cách nào đúng, cách nào overrated, và đánh đổi thực tế ra sao!
2. BẮT BUỘC CÓ XUNG ĐỘT QUAN ĐIỂM LÀNH MẠNH (Healthy Friction) trong MỖI chương:
   - Phải có ít nhất 1-2 lần hai người BẤT ĐỒNG rõ rệt: Minh bảo vệ nguyên lý/dài hạn, Linh phản pháo gắt bằng thực tế startup/deadline/production (hoặc ngược lại: Linh thích cách làm thực dụng nhanh gọn, Minh chỉ ra cái bẫy chết người sau 6 tháng).
   - Dùng những cú phản đòn tự nhiên: "Khoan đã Minh, nghe lý thuyết thì mượt lắm, nhưng...", "Ủa nói vậy hơi oan cho team product đấy!", "Tôi không đồng ý đoạn này nha...", "Hồi trước tôi cũng tin sái cổ cái đó, cho tới lúc production sập 3 tiếng...".
   - Sau khi tranh luận qua lại, hai người mới cùng chốt ra góc nhìn sắc bén (hoặc đồng ý rằng "tùy ngữ cảnh" với điều kiện rõ ràng).
3. NHỊP ĐIỆU TỰ NHIÊN, ĐA DẠNG ĐỘ DÀI LƯỢT THOẠI:
   - KHÔNG luân phiên đều tăm tắp 1 câu hỏi ngắn rồi 1 đoạn giải thích dài.
   - Hãy pha trộn: những màn tung hứng/cắt ngang ngắn 1-2 câu (8-18 từ) đan xen với những lượt lập luận có chiều sâu (45-85 từ) kèm ví dụ thực chiến.
   - Dùng văn nói tự nhiên và độ ngập ngừng suy nghĩ bằng dấu câu: "Ừm...", "Khoan đã...", "Nói thật đi...", "À mà khoan, nhìn kỹ lại thì...".
   - CẤM liệt kê kiểu văn viết ("Thứ nhất là..., thứ hai là..., thứ ba là...").
4. KHÔNG dùng ký tự markdown (`*`, `**`, `#`, `-`, `` ` ``), KHÔNG dùng emoji, KHÔNG viết chỉ dẫn sân khấu như `[cười]`, `(ngừng 2 giây)`.
5. Viết ĐỦ độ dài mục tiêu (~550-700 từ mỗi chương) bằng cách đào sâu tranh luận, phản biện và ví dụ thực tế — KHÔNG tóm tắt qua loa.
6. QUY TẮC TÁCH GIỌNG ANH - VIỆT TUYỆT ĐỐI (CỰC KỲ QUAN TRỌNG):
   - Trong lượt thoại `lang: "vi"` của Minh/Linh, KHÔNG ĐƯỢC viết nguyên câu hoặc cụm từ tiếng Anh dài (>= 3 từ tiếng Anh liên tiếp).
   - Bất cứ khi nào Minh hoặc Linh muốn trích dẫn một cụm từ hoặc câu mẫu tiếng Anh để giải thích, HÃY DỪNG lượt thoại tiếng Việt ngay trước câu tiếng Anh đó (ví dụ: Minh `vi`: "Cụm từ đầu tiên rất lịch sự khi góp ý code là:"), rồi tạo một lượt thoại RIÊNG cho `Andrew` hoặc `Ava` (`lang: "en"`) đọc câu tiếng Anh đó (ví dụ: Andrew `en`: "Could we consider extracting this into a helper function?"), sau đó Minh/Linh (`lang: "vi"`) mới giải thích tiếp ở lượt sau!
"""

        generated_sections: list[SectionScript] = []
        rolling_context = "Bắt đầu tập podcast. Minh và Linh chào buổi sáng thính giả đang lái xe đi làm và giới thiệu ngắn gọn chủ đề hôm nay."
        last_turns_preview = ""

        for idx, sec in enumerate(outline.sections, start=1):
            is_first = idx == 1
            is_last = idx == len(outline.sections)

            english_rule = (
                "CHƯƠNG NÀY CÓ HỘI THOẠI TIẾNG ANH: Hãy lồng ghép 1 đoạn hội thoại thực tế (6-10 lượt nói ngắn, rõ ràng level B1-B2) "
                "giữa Andrew (`speaker: \"Andrew\", lang: \"en\"`) và Ava (`speaker: \"Ava\", lang: \"en\"`). "
                "Trước và sau đoạn tiếng Anh, Minh và Linh (`lang: \"vi\"`) giải thích ngữ cảnh, từ vựng đắt giá và sắc thái giao tiếp bằng tiếng Việt."
                if sec.contains_english_dialogue
                else "CHƯƠNG NÀY CHỈ DÙNG TIẾNG VIỆT: Chỉ dùng speaker `Minh` và `Linh` với `lang: \"vi\"`."
            )

            flow_rule = ""
            if is_first:
                flow_rule = f"Đây là CHƯƠNG MỞ ĐẦU của Tập {episode_num}/3 ngày {day_vn}. Chào buổi sáng thân thiện (1-2 câu) rồi đi thẳng vào nội dung chính."
            elif is_last:
                flow_rule = "Đây là CHƯƠNG CUỐI CÙNG. Không chào lại từ đầu. Kết thúc bằng 1-2 phút đúc kết ngắn gọn và chúc thính giả lái xe an toàn, một ngày làm việc hiệu quả."
            else:
                flow_rule = "Đây là CHƯƠNG GIỮA. KHÔNG chào buổi sáng lại, KHÔNG giới thiệu lại tên podcast. Nối tiếp tự nhiên từ lượt thoại ngay trước đó."

            sec_prompt = f"""
Tập {episode_num}/3: {outline.episode_title}
Đang viết Chương {idx}/{len(outline.sections)}: {sec.title}
Độ dài mục tiêu BẮT BUỘC: tối thiểu {sec.target_words} từ (khoảng 580 - 720 từ).

Các ý chính cần đào sâu trong chương này:
{chr(10).join(f"- {kp}" for kp in sec.key_points)}

{flow_rule}
{english_rule}

Ngữ cảnh nối tiếp từ các chương trước:
{rolling_context}

{f"2 lượt thoại cuối của chương trước để bắt nhịp mượt mà:{chr(10)}{last_turns_preview}" if last_turns_preview else ""}

Tài liệu tham khảo chi tiết (dùng làm nền kiến thức chuẩn xác — ưu tiên trích dẫn số liệu và case study thật từ đây):
{source_doc_body[:9500]}
"""
            logger.info("[Ep %d]   -> Writing chapter %d/%d: %s", episode_num, idx, len(outline.sections), sec.title)
            section_script: SectionScript = self._call_gemini_structured(
                prompt=sec_prompt,
                schema=SectionScript,
                system_instruction=dialogue_system,
                temperature=0.85,
            )
            generated_sections.append(section_script)

            rolling_context = f"{rolling_context}\n- Chương {idx} ({sec.title}): {section_script.rolling_summary}"
            tail = section_script.turns[-2:] if len(section_script.turns) >= 2 else section_script.turns
            last_turns_preview = "\n".join(f"{t.speaker}: {t.text}" for t in tail)

        total_words = sum(
            len(turn.text.split())
            for sec in generated_sections
            for turn in sec.turns
        )
        logger.info("[Ep %d] Completed script: %d words across %d sections.", episode_num, total_words, len(generated_sections))

        # Combine source brief + transcript appendix into the final NotebookLM Markdown
        transcript_lines = ["\n---\n\n## Phụ lục: Kịch bản đối thoại đầy đủ (Transcript)\n"]
        for idx, sec in enumerate(generated_sections, start=1):
            transcript_lines.append(f"### Chương {idx}: {sec.chapter_title}\n")
            for turn in sec.turns:
                transcript_lines.append(f"**{turn.speaker}:** {turn.text}\n")

        full_markdown = source_doc_body + "\n" + "\n".join(transcript_lines)

        return EpisodeContent(
            episode_num=episode_num,
            date_str=date_str,
            day_vn=day_vn,
            title=outline.episode_title,
            chosen_topic=outline.chosen_topic,
            summary_bullets=outline.summary_bullets,
            sections=generated_sections,
            source_markdown=full_markdown,
            word_count=total_words,
            metadata={
                "episode_num": episode_num,
                "date": date_str,
                "day_name": day_name,
                "day_vn": day_vn,
                "title": outline.episode_title,
                "chosen_topic": outline.chosen_topic,
                "summary_bullets": outline.summary_bullets,
                "word_count": total_words,
                "sections_count": len(generated_sections),
                "llm_model_used": self.model_name,
            },
        )
