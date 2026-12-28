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
        description="Danh sách URL bài báo gốc chính xác đã chọn từ nguồn RSS để hệ thống tải toàn văn: 14-18 URL cho Tập 1, 2-4 URL cho Tập 2/3 (để rỗng nếu không dùng RSS)",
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
    pause_after_ms: int | None = Field(
        default=None,
        description=(
            "Khoảng lặng tùy chỉnh (mili-giây) sau lượt nói này. CHỈ điền ở phần luyện nói tương tác của Tập 3: "
            "Shadowing Drill (3000-4500 ms tùy độ dài câu để người nghe nhại theo) hoặc "
            "Interactive Roleplay (6000 ms để người nghe tự trả lời). Các lượt hội thoại bình thường ĐỂ null."
        ),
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
                if has_next and any(
                    tok in err_str
                    for tok in ("503", "UNAVAILABLE", "500", "INTERNAL", "504", "DEADLINE_EXCEEDED", "overloaded")
                ):
                    logger.warning(
                        "Gemini model '%s' transient server error (%s), switching to fallback '%s'...",
                        model,
                        err_str[:120],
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

        total_episodes = int(schedule_cfg.get("podcast", {}).get("total_episodes", 4))

        if episode_num == 1:
            ep1_cfg = schedule_cfg["episode_1_daily"]
            system_msg = (
                "Bạn là biên tập viên trưởng của bản tin công nghệ & thời sự mật độ thông tin cao 'Cron-Cast Morning' "
                "(phong cách Techmeme Ride Home / Bloomberg Daybreak). "
                "Nhiệm vụ: chọn lọc 14-18 tin đắt giá nhất, bám sát số liệu thật, đi thẳng vào bản chất, tuyệt đối không lan man hay câu giờ."
            )
            recent_ep1_block = (
                f"\nCác bản tin gần đây đã phát (ưu tiên tin mới phát sinh hoặc góc cập nhật mới, tránh lặp lại y hệt):\n{avoid_str}\n"
                if recent_topics
                else ""
            )
            brief = f"""
Ngày phát sóng: {day_vn}, {date_str}
Tập 1/{total_episodes}: {ep1_cfg['title_prefix']}

Yêu cầu biên tập:
{ep1_cfg['instructions']}{recent_ep1_block}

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

            if day_name == "Sunday":
                system_msg = (
                    "Bạn là Principal Software Architect & Systems Engineer. "
                    "Bạn dạy theo lộ trình có hệ thống (từ nguyên lý gốc đến trade-offs thực tế trong production), "
                    "biết móc nối bài cũ với bài mới để người nghe xây dựng mental model vững chắc."
                )
            else:
                system_msg = (
                    "Bạn là Salesforce Certified Technical Architect (CTA) & Principal Enterprise Architect. "
                    "Bạn chuyên sâu kiến trúc Salesforce (Multi-tenant, Hyperforce, Governor Limits, LDV, Data Skew, "
                    "Sharing & Visibility, Integration Patterns, Platform Events/CDC, Agentforce, Data Cloud, Enterprise DevOps). "
                    "Bạn dạy theo lộ trình có hệ thống từ nguyên lý gốc đến trade-offs thực chiến trong dự án Enterprise lớn, "
                    "biết móc nối bài cũ với bài mới để anh em xây dựng mental model chuẩn CTA."
                )
            rss_grounding = (
                f"\nCác bài viết mới nhất từ blog chuyên ngành (chọn 2-4 URL liên quan nhất đưa vào `selected_urls` để tải toàn văn và lồng ghép ví dụ thực tế mới nhất vào bài):\n{news_digest}\n"
                if news_digest
                else ""
            )
            brief = f"""
Ngày phát sóng: {day_vn}, {date_str}
Tập 2/{total_episodes} — Chuyên đề: {ep2_cfg['theme']}
Mô tả: {ep2_cfg['description']}
{curriculum_block}{weekly_context}{rss_grounding}

Các chủ đề đã phát trước đây (TUYỆT ĐỐI KHÔNG LẶP LẠI NỘI DUNG CŨ):
{avoid_str}
"""
            return system_msg, brief

        if episode_num == 4:
            ep4_cfg = day_cfg["episode_4"]
            topic_block = (
                f"\nChủ đề ưu tiên cho hôm nay: {selected_seed_topic}\n"
                if selected_seed_topic
                else ""
            )
            rss_block = (
                f"\nTin tức / bài viết tham khảo gần đây (có thể chọn 2-3 URL liên quan đưa vào `selected_urls` để làm ví dụ thực tế mới nhất):\n{news_digest}\n"
                if news_digest
                else ""
            )
            system_msg = (
                "Bạn là nhà phân tích đa ngành sắc sảo (AI Engineering, System Design, Tài chính/Kinh doanh, Tech Leadership, Sách & Văn hóa kỹ sư). "
                "Nhiệm vụ: biên tập tập podcast 15 phút súc tích, giàu góc nhìn thực tế, dễ nghe và truyền cảm hứng cho 15 phút cuối chuyến lái xe."
            )
            brief = f"""
Ngày phát sóng: {day_vn}, {date_str}
Tập 4/{total_episodes} — Chuyên đề 15 Phút Xoay Vòng: {ep4_cfg['theme']}
Mô tả: {ep4_cfg['description']}
{topic_block}{rss_block}
Lưu ý:
- Đây là tập 15 phút gọn gàng, súc tích, không dài dòng; tất cả các chương đều dùng tiếng Việt (anh Minh & em Linh, `contains_english_dialogue = false`).
- Xưng hô `anh - em` thân thiện, tranh luận sắc bén, rút ra bài học áp dụng được ngay.

Các chủ đề Tập 4 đã phát gần đây (TUYỆT ĐỐI KHÔNG LẶP LẠI):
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
                "Bạn là chuyên gia đào tạo tiếng Anh giao tiếp công sở cho Software / Salesforce Engineers (level B1-B2). "
                "Mục tiêu số 1 là giúp người nghe TẮM TIẾNG ANH và luyện phản xạ nghe-nói thực tế (65-75% thời lượng là tiếng Anh chuẩn), "
                "KHÔNG lan man nói chuyện cách làm việc bằng tiếng Việt."
            )
            brief = f"""
Ngày phát sóng: {day_vn}, {date_str}
Tập 3/{total_episodes} — Luyện Nghe & Phản Xạ Tiếng Anh Công Sở Thực Chiến (20 phút — Ưu tiên 65-75% Tiếng Anh)
{priority_override}
YÊU CẦU CỐT LÕI:
- TỶ LỆ TIẾNG ANH BẮT BUỘC: Tối thiểu 65% đến 75% tổng số từ của CẢ TẬP phải là lời thoại tiếng Anh của Andrew và Ava (`lang: "en"`).
- CẤM anh Minh & em Linh nói dài dòng về "cách làm việc / văn hóa công sở / kỹ năng mềm" bằng tiếng Việt. Tiếng Việt chỉ dùng cực ngắn gọn để mở ngữ cảnh, giải thích nhanh cụm từ/sắc thái (nuance) và lỗi dịch word-by-word, rồi nhường mic ngay cho Andrew & Ava nói tiếng Anh!
- QUAN TRỌNG: BẮT BUỘC đánh dấu `contains_english_dialogue = true` cho TẤT CẢ 5 chương (Chương 1, 2, 3, 4, 5).

Cấu trúc BẮT BUỘC gồm 5 chương (tách rõ phần Nghe -> Shadowing -> Đối thoại 2 bên):
- Chương 1 (`contains_english_dialogue = true`): Mở đầu ngữ cảnh nhanh & Hội thoại tiếng Anh Part 1.
  + Tình huống hôm nay: {ep3_cfg['english_scenario']}
  + Trọng tâm: {ep3_cfg['english_focus']}
  + Anh Minh & em Linh giới thiệu tình huống cực ngắn (~60-80 từ tiếng Việt) -> Andrew & Ava hội thoại tiếng Anh dài, tự nhiên (10-14 lượt, ~320-380 từ tiếng Anh) -> anh Minh & em Linh chốt nhanh 3 cụm từ đắt giá.
- Chương 2 (`contains_english_dialogue = true`): Hội thoại tiếng Anh Part 2 (Đào sâu kỹ thuật / Phản biện / Xử lý vấn đề).
  + Tiếp nối câu chuyện với 10-14 lượt hội thoại tiếng Anh (~320-380 từ tiếng Anh) có hỏi ngược, làm rõ giải pháp/trade-offs (ưu tiên bối cảnh Software / Salesforce project) -> anh Minh & em Linh phân tích cực ngắn sắc thái giao tiếp (nuance).
- Chương 3 (`contains_english_dialogue = true`): Extended English Immersion (Tắm tiếng Anh mở rộng gần như 100% tiếng Anh).
  + Andrew & Ava đóng vai một biến thể khác của tình huống (ví dụ trao đổi với Client / Architect / PM) trong 12-16 lượt tiếng Anh liên tục (~380-450 từ tiếng Anh) để người nghe tắm tiếng Anh không bị ngắt quãng. Anh Minh & em Linh chỉ tóm tắt 2-3 câu cuối chương.
- Chương 4 (`contains_english_dialogue = true`): Phần Riêng 1 — Shadowing Drill (Tổng Hợp Mẫu Câu & Biến Thể Tương Đương).
  + Anh Minh hoặc em Linh dẫn nhập cực ngắn (1-2 câu tiếng Việt: thông báo chuyển sang phần tổng hợp mẫu câu Shadowing, nghe câu mẫu rồi dừng 3-4 giây để nhại theo khi đang lái xe).
  + Chọn 5-6 khung mẫu câu (core patterns) đắt giá nhất của cả tập (ví dụ dạng `I'm blocked by [X]`, `Would it make sense to [X]?`, `Just a heads-up, [X]`).
  + Với MỖI khung mẫu câu: Minh/Linh nêu nghĩa/ngữ cảnh siêu ngắn (1 câu tiếng Việt) -> Andrew và Ava luân phiên đọc 2-3 ví dụ tương đương (áp dụng cùng khung câu vào các tình huống Software/Salesforce khác nhau, hoặc 1 câu paraphrase tương đương), MỖI ví dụ là 1 lượt thoại tiếng Anh riêng biệt và BẮT BUỘC đặt `pause_after_ms` trong khoảng `3000` đến `4500` để hệ thống tạo khoảng lặng cho người nghe nhại theo.
- Chương 5 (`contains_english_dialogue = true`): Phần Riêng 2 — Interactive Roleplay (Đối Thoại 2 Bên Thực Chiến).
  + Anh Minh & em Linh giao vai cực ngắn gọn (2-3 câu tiếng Việt: nêu rõ tình huống, Andrew đóng vai đồng nghiệp/PM/Client/Tech Lead nói chuyện trực tiếp với thính giả, còn thính giả vào vai kỹ sư trả lời thành tiếng trong 6 giây sau tiếng tín hiệu).
  + Thực hiện 5-6 lượt đối thoại 2 bên giữa Andrew (hoặc Ava) và người nghe: Andrew nói lượt của mình bằng tiếng Anh tự nhiên (đặt câu hỏi hoặc nêu vấn đề mở) và BẮT BUỘC đặt `pause_after_ms: 6000` để dừng đợi người nghe trả lời -> lượt sau Andrew phản hồi tự nhiên bằng câu nối linh hoạt rồi nói tiếp ý/câu hỏi tiếp theo và lại đặt `pause_after_ms: 6000`.
  + Kết thúc bằng 1 câu chốt cuộc trò chuyện của Andrew (`pause_after_ms: null`) -> anh Minh & em Linh chào kết ngắn gọn, thân thiện kiểu anh em.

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
Tập 3/{total_episodes} — Cuối Tuần Thư Giãn, Công Nghệ & Chiến Thuật Bóng Đá (20 phút)
{priority_override}
Mô tả: {ep3_cfg['description']}
Lưu ý: Tất cả các chương đều dùng tiếng Việt (Minh và Linh), `contains_english_dialogue = false`.

Tin tức thể thao & công nghệ tham khảo cuối tuần:
{news_digest}

Các chủ đề đã phát gần đây (tránh lặp lại):
{avoid_str}
"""
        return system_msg, brief

    @staticmethod
    def _build_dialogue_system_prompt(episode_num: int, hosts_cfg: dict[str, Any]) -> str:
        """Build Step 3 dialogue system prompt (dedicated high-density newsroom prompt for Episode 1)."""
        if episode_num == 1:
            return f"""
Bạn là biên kịch bản tin công nghệ, kinh tế & thể thao MẬT ĐỘ THÔNG TIN CAO (phong cách Techmeme Ride Home / Bloomberg Daybreak phiên bản tiếng Việt đời thường, nhanh gọn, sắc bén) do 2 kỹ sư senior dẫn dắt.

Nhân vật (ĐỒNG DẪN BẢN TIN — PHỐI HỢP NHỊP NHÀNG, KHÔNG DÀI DÒNG):
- Minh (`speaker: "Minh"`, `lang: "vi"`): {hosts_cfg['minh']['role']}.
- Linh (`speaker: "Linh"`, `lang: "vi"`): {hosts_cfg['linh']['role']}.

QUY TẮC BẮT BUỘC CHO BẢN TIN MẬT ĐỘ CAO (FACT-FIRST, ZERO RAMBLING):
1. XƯNG HÔ THÂN THIỆN `ANH - EM` (BẮT BUỘC 100% LƯỢT THOẠI):
   - Minh luôn xưng **"anh"**, gọi Linh là **"em"** (hoặc **"Linh"**); Linh luôn xưng **"em"**, gọi Minh là **"anh"** (hoặc **"anh Minh"**).
   - Gọi thính giả là **"anh em"** hoặc **"mọi người"**. TUYỆT ĐỐI KHÔNG dùng `"tôi - bạn"`, `"mình - cậu"`, `"quý vị"`.
2. CÔNG THỨC 3 NHỊP GỌN GHẼ CHO MỖI TIN (TỐI ĐA 4-6 LƯỢT NGẮN/TIN RỒI CHUYỂN TIN NGAY):
   - Nhịp 1 — Dữ kiện & Số liệu cứng (What + Hard Numbers): Nêu thẳng ai làm gì, con số thật (%, USD, phiên bản, benchmark, mốc thời gian, tỷ số, tên công ty/nhân vật).
   - Nhịp 2 — Cơ chế / Bối cảnh thật (How / Why): Bổ sung chi tiết kỹ thuật hoặc nguyên nhân cốt lõi lấy trực tiếp từ bài báo gốc.
   - Nhịp 3 — Tác động thực tế (So What — tối đa 1-2 câu sắc bén): Chốt nhanh ý nghĩa với dev/doanh nghiệp/thị trường rồi chuyển NGAY sang tin kế tiếp.
3. PHỐI HỢP TUNG HỨNG THÔNG TIN (TAG-TEAM BRIEFING), KHÔNG CÂU GIỜ:
   - Anh Minh đưa tin + số liệu chính -> em Linh bổ sung ngay chi tiết kỹ thuật thứ hai hoặc 1 góc nhìn phản biện thực tế ngắn (1-2 câu) -> sang tin mới.
   - Chỉ phản biện khi có mặt trái/trade-off cụ thể từ dữ kiện thật, KHÔNG cố ép tranh cãi giả tạo để kéo dài thời lượng.
4. DANH SÁCH CẤM TUYỆT ĐỐI (ANTI-RAMBLING BLACKLIST):
   - CẤM các câu cảm thán rỗng lặp đi lặp lại: "Nghe mà lạnh sống lưng", "Nghe con số đó thấy chóng mặt rồi", "Hay thật đấy", "Quá thú vị luôn ấy chứ", "Đúng là một tuần sóng gió", "Nhanh thật đấy mới đó đã hết thời gian".
   - CẤM các câu hỏi mớm câu giờ kiểu "Anh có thấy công nghệ này thú vị không?" -> "Quá thú vị luôn ấy chứ...".
   - CẤM giảng lý thuyết sách giáo khoa chung chung không có trong bài báo (ví dụ: có 1 tin cloud outage lại dành nửa chương giảng Multi-Cloud, Graceful Degradation, Chaos Engineering; hay có tin chứng khoán lại giảng chung chung về "quản trị rủi ro và tối ưu dòng tiền").
   - CẤM lặp lại nguyên văn câu kết của chương trước ở đầu chương mới!
   - CẤM liệt kê kiểu văn viết ("Thứ nhất là..., thứ hai là..., thứ ba là...").
5. KHÔNG dùng ký tự markdown (`*`, `**`, `#`, `-`, `` ` ``), KHÔNG dùng emoji, KHÔNG viết chỉ dẫn sân khấu như `[cười]`, `(ngừng 2 giây)`.
6. ĐẠT ĐỦ ĐỘ DÀI MỤC TIÊU (~550-700 từ/chương) BẰNG CÁCH NHỒI THÊM DỮ KIỆN THẬT, SỐ LIỆU VÀ ĐỦ SỐ LƯỢNG TIN (2-3 tin chính/chương + mục Điểm Tin Nhanh 4-5 tin ở Chương 5) — TUYỆT ĐỐI KHÔNG kéo dài câu chữ bằng lời nói thừa.
7. QUY TẮC TIẾNG VIỆT TỰ NHIÊN: Thuật ngữ công nghệ ngắn (API, GPU, Rust, CloudFront, La Liga) giữ nguyên tự nhiên; không chèn nguyên câu tiếng Anh dài vào lời thoại tiếng Việt.
"""

        return f"""
Bạn là biên kịch podcast TRANH LUẬN & BÀN TRÒN KỸ THUẬT sắc bén (phong cách All-In Podcast / NotebookLM deep banter bằng tiếng Việt đời thường) giữa 2 kỹ sư senior ngang cơ nhau.

Nhân vật (NGANG CƠ — KHÔNG CÓ THẦY VÀ TRÒ):
- Minh (`speaker: "Minh"`, `lang: "vi"`): {hosts_cfg['minh']['role']}.
- Linh (`speaker: "Linh"`, `lang: "vi"`): {hosts_cfg['linh']['role']}.
- Andrew (`speaker: "Andrew"`, `lang: "en"`): {hosts_cfg['andrew']['role']} (CHỈ dùng khi chương có `contains_english_dialogue: true`).
- Ava (`speaker: "Ava"`, `lang: "en"`): {hosts_cfg['ava']['role']} (CHỈ dùng khi chương có `contains_english_dialogue: true`).

QUY TẮC BẮT BUỘC ĐỂ NGHE TỰ NHIÊN, THÂN THIỆN VÀ TRANH LUẬN THẬT (CHỐNG CẢM GIÁC "TRẢ BÀI / HỎI-ĐÁP"):
1. XƯNG HÔ THÂN THIỆN `ANH - EM` (BẮT BUỘC 100% LƯỢT THOẠI TIẾNG VIỆT):
   - Minh luôn xưng **"anh"**, gọi Linh là **"em"** (hoặc **"Linh"**).
   - Linh luôn xưng **"em"**, gọi Minh là **"anh"** (hoặc **"anh Minh"**).
   - Khi nói chuyện với thính giả đang lái xe, cả hai gọi thân mật là **"anh em"** hoặc **"mọi người"**.
   - TUYỆT ĐỐI KHÔNG xưng hô xa cách kiểu `"tôi - bạn"`, `"mình - cậu"`, hay gọi thính giả là `"quý vị"`.
   - Quan trọng: Xưng hô `anh - em` thân thiện như hai anh em đồng nghiệp lâu năm đi uống cà phê, nhưng tranh luận vẫn NGANG CƠ, SÒNG PHẲNG — em Linh thoải mái phản biện gắt, bắt bẻ và cà khịa nhẹ anh Minh bằng trải nghiệm thực chiến!
2. CẤM TUYỆT ĐỐI kiểu Hỏi-Đáp sách giáo khoa: Cấm em Linh đóng vai học trò ngây thơ ("Anh Minh ơi, X là gì?", "Vậy ưu điểm của Y là gì?") rồi anh Minh đọc bài giải thích dài. Cả hai đều là kỹ sư kỳ cựu đã biết khái niệm đó rồi — hai anh em đang ĐÁNH GIÁ, BẮT BẺ và TRANH LUẬN xem cách nào đúng, cách nào overrated, và đánh đổi thực tế ra sao!
3. BẮT BUỘC CÓ XUNG ĐỘT QUAN ĐIỂM LÀNH MẠNH (Healthy Friction) trong MỖI chương:
   - Phải có ít nhất 1-2 lần hai anh em BẤT ĐỒNG rõ rệt: anh Minh bảo vệ nguyên lý/dài hạn, em Linh phản pháo gắt bằng thực tế deadline/production (hoặc ngược lại: em Linh thích cách làm thực dụng nhanh gọn, anh Minh chỉ ra cái bẫy chết người sau 6 tháng).
   - Dùng những cú phản đòn tự nhiên đúng kiểu anh em: "Khoan đã anh Minh, nghe lý thuyết thì mượt lắm, nhưng...", "Ủa anh nói vậy hơi oan cho team product đấy nha!", "Em không đồng ý đoạn này đâu anh ơi...", "Hồi trước em cũng tin sái cổ cái đó, cho tới lúc production sập 3 tiếng...".
   - Sau khi tranh luận qua lại, hai anh em mới cùng chốt ra góc nhìn sắc bén (hoặc đồng ý rằng "tùy ngữ cảnh" với điều kiện rõ ràng).
4. NHỊP ĐIỆU TỰ NHIÊN, ĐA DẠNG ĐỘ DÀI LƯỢT THOẠI:
   - KHÔNG luân phiên đều tăm tắp 1 câu hỏi ngắn rồi 1 đoạn giải thích dài.
   - Hãy pha trộn: những màn tung hứng/cắt ngang ngắn 1-2 câu (8-18 từ) đan xen với những lượt lập luận có chiều sâu (45-85 từ) kèm ví dụ thực chiến.
   - Dùng văn nói tự nhiên và độ ngập ngừng suy nghĩ bằng dấu câu: "Ừm...", "Khoan đã...", "Nói thật đi anh...", "À mà khoan, nhìn kỹ lại thì...".
   - CẤM liệt kê kiểu văn viết ("Thứ nhất là..., thứ hai là..., thứ ba là...").
5. KHÔNG dùng ký tự markdown (`*`, `**`, `#`, `-`, `` ` ``), KHÔNG dùng emoji, KHÔNG viết chỉ dẫn sân khấu như `[cười]`, `(ngừng 2 giây)`.
6. Viết ĐỦ độ dài mục tiêu (~550-700 từ mỗi chương) bằng cách đào sâu nội dung, số liệu thực tế và tranh luận sắc bén — KHÔNG tóm tắt qua loa.
7. QUY TẮC TÁCH GIỌNG ANH - VIỆT TUYỆT ĐỐI (CỰC KỲ QUAN TRỌNG):
   - Trong lượt thoại `lang: "vi"` của Minh/Linh, KHÔNG ĐƯỢC viết nguyên câu hoặc cụm từ tiếng Anh dài (>= 3 từ tiếng Anh liên tiếp).
   - Bất cứ khi nào anh Minh hoặc em Linh muốn trích dẫn một cụm từ hoặc câu mẫu tiếng Anh để giải thích, HÃY DỪNG lượt thoại tiếng Việt ngay trước câu tiếng Anh đó (ví dụ: Minh `vi`: "Cụm từ đầu tiên rất lịch sự khi góp ý code là:"), rồi tạo một lượt thoại RIÊNG cho `Andrew` hoặc `Ava` (`lang: "en"`) đọc câu tiếng Anh đó (ví dụ: Andrew `en`: "Could we consider extracting this into a helper function?"), sau đó Minh/Linh (`lang: "vi"`) mới giải thích tiếp ở lượt sau!
"""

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
        session: str = "morning",
    ) -> EpisodeContent:
        """Run 3-step pipeline: 1) Outline -> 1.5) Deep Article Fetch -> 2) Grounded Source MD -> 3) Debate Script."""
        recent_topics = recent_topics or []
        weekly_ep2_topics = weekly_ep2_topics or []
        day_name = now.strftime("%A")
        day_vn = schedule_cfg["days"][day_name]["vn_name"]
        date_str = now.strftime("%Y-%m-%d")
        podcast_cfg = schedule_cfg["podcast"]
        total_episodes = int(podcast_cfg.get("total_episodes", 4))
        if episode_num == 4:
            sections_count = int(podcast_cfg.get("episode_4_sections", 4))
            target_total_words = int(podcast_cfg.get("episode_4_target_words", 2000))
            sec_min_words = int(podcast_cfg.get("episode_4_words_per_section_min", 460))
            sec_max_words = int(podcast_cfg.get("episode_4_words_per_section_max", 560))
            target_minutes = 15
        else:
            sections_count = int(podcast_cfg.get("sections_per_episode", 5))
            target_total_words = int(podcast_cfg.get("target_words_per_episode", 2800))
            sec_min_words = int(podcast_cfg.get("words_per_section_min", 550))
            sec_max_words = int(podcast_cfg.get("words_per_section_max", 700))
            target_minutes = 20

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
        if news_digest:
            if episode_num == 1:
                url_pick_rule = (
                    "- BẮT BUỘC điền `selected_urls` gồm đúng 14-18 URL bài báo gốc đa dạng cả 5 mảng "
                    "(copy nguyên văn trường `Link` từ nguồn tin RSS bên trên) để hệ thống tải toàn văn bài gốc trước khi viết.\n"
                    "- MỖI CHƯƠNG trong Chương 1-3 PHẢI có đúng 3 tin cụ thể riêng biệt; Chương 4 có 2-3 tin cụ thể; "
                    "Chương 5 có 2-3 tin bóng đá + mục 'Điểm Tin Nhanh 90 Giây' gồm 4-5 tin ngắn khác (tổng cả tập 14-18 tin nóng riêng biệt). "
                    "TUYỆT ĐỐI không dành cả chương để nói lý thuyết chung chung quanh 1 tin duy nhất.\n"
                    "- Trong `key_points` của mỗi chương, liệt kê trực tiếp tên từng tin + con số/sự kiện cốt lõi cần đưa tin."
                )
            else:
                url_pick_rule = (
                    "- BẮT BUỘC điền `selected_urls` gồm 3-5 URL bài báo gốc liên quan nhất "
                    "(copy nguyên văn trường `Link` từ nguồn tin RSS bên trên) để hệ thống tải toàn văn trước khi viết."
                )
        else:
            url_pick_rule = "- Để `selected_urls: []`."
        extra_ref_preview = (
            f"\nTài liệu gốc người nghe cung cấp (ưu tiên bám sát số liệu/luận điểm trong đây):\n{extra_reference_docs[:6000]}\n"
            if extra_reference_docs
            else ""
        )
        outline_prompt = f"""
Hãy lập dàn ý chi tiết cho tập podcast dài ~{target_minutes} phút (~{target_total_words} từ) gồm đúng {sections_count} chương nối tiếp nhau mạch lạc.

{brief}{extra_ref_preview}

Yêu cầu:
- Tổng `target_words` của {sections_count} chương cộng lại nằm trong khoảng {target_total_words - 100} - {target_total_words + 150} từ (mỗi chương khoảng {sec_min_words} - {sec_max_words} từ).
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
        # Safeguard: ensure all chapters of weekday Episode 3 enforce English-heavy dialogue
        if episode_num == 3 and schedule_cfg["days"][day_name]["episode_3"].get("mode") == "english_workplace_and_relax":
            for sec in outline.sections:
                sec.contains_english_dialogue = True
        logger.info(
            "[Ep %d] Outline created: %s (%d chapters, %d selected URLs)",
            episode_num,
            outline.episode_title,
            len(outline.sections),
            len(outline.selected_urls),
        )

        # STEP 1.5: Deep Full-Article Extraction for selected RSS URLs
        deep_articles_md = ""
        if outline.selected_urls:
            max_fetch_urls = 16 if episode_num == 1 else 6
            max_chars = 2600 if episode_num == 1 else 3200
            logger.info("[Ep %d] Extracting full text for %d selected articles...", episode_num, len(outline.selected_urls))
            docs = await fetch_urls_content(
                outline.selected_urls,
                max_chars_per_url=max_chars,
                max_urls=max_fetch_urls,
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
1. `# {outline.episode_title}` và metadata (Ngày, Tập {episode_num}/{total_episodes}, Chủ đề).
2. `## Tóm tắt nhanh (Executive Summary)` với các bullet chính.
3. Các phần phân tích sâu theo từng chương: nêu rõ nguyên lý, SỐ LIỆU THẬT, trích dẫn/case study production cụ thể (từ toàn văn bài báo gốc hoặc nguồn thực tế uy tín), trade-offs, các điểm gây tranh cãi (để 2 host phản biện nhau), bảng so sánh (nếu phù hợp).
   - Nếu là Tập 1: trình bày đầy đủ 14-18 tin nóng cụ thể theo dạng hồ sơ dữ kiện dày đặc (mỗi chương 2-3 tin chính + mục riêng `### Điểm tin nhanh 90 giây` gồm 4-5 tin ngắn ở Chương 5). Với MỖI tin, nêu rõ: (a) Sự kiện & số liệu cứng (%, USD, phiên bản, benchmark, mốc thời gian, tên công ty/nhân vật), (b) Cơ chế kỹ thuật/bối cảnh thật từ toàn văn bài báo, (c) Tác động thực tế trong 1-2 câu, kèm tên nguồn & link bài gốc. TUYỆT ĐỐI tránh viết lý thuyết sách giáo khoa chung chung không có trong bài báo.
   - Nếu là Tập 3 (Thứ 2-Thứ 6): trình bày đầy đủ các kịch bản hội thoại tiếng Anh dài của Andrew & Ava (Chương 1-3) + bảng tổng hợp 5-6 khung mẫu câu trọng tâm cho Chương 4 (cột: `Khung mẫu câu (Pattern)`, `Nghĩa & Sắc thái`, `3 Ví dụ tương đương thực chiến`, `Cách nói thay thế (Paraphrase)`) + kịch bản đối thoại 2 bên Interactive Roleplay (các lượt hỏi của Andrew kèm gợi ý hướng trả lời) ở Chương 5 + thêm mục riêng `## Bộ Thẻ Ghi Nhớ (Flashcards cho NotebookLM)` gồm 12-15 thẻ rõ ràng theo cặp **Mặt trước (Tình huống/Ý tiếng Việt)** ↔ **Mặt sau (Khung mẫu câu + 2-3 ví dụ tương đương + Phiên âm/Trọng âm ngắn + Paraphrase)** để người nghe nạp thẳng vào NotebookLM luyện Flashcard.
4. `## Câu hỏi gợi mở cho NotebookLM / Tự suy ngẫm`: 3-5 câu hỏi hay để đào sâu thêm.
Viết giàu thông tin, mật độ kiến thức cao (~{"2.000 - 2.800" if episode_num == 1 else "1.400 - 2.000"} từ), rõ ràng, sạch đẹp.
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
        dialogue_system = self._build_dialogue_system_prompt(episode_num=episode_num, hosts_cfg=hosts_cfg)

        generated_sections: list[SectionScript] = []
        is_afternoon = session == "afternoon"
        rolling_context = (
            "Bắt đầu tập podcast buổi chiều. Minh và Linh chào buổi chiều thính giả đang lái xe từ công ty về nhà và giới thiệu ngắn gọn chủ đề hôm nay."
            if is_afternoon
            else "Bắt đầu tập podcast. Minh và Linh chào buổi sáng thính giả đang lái xe đi làm và giới thiệu ngắn gọn chủ đề hôm nay."
        )
        last_turns_preview = ""

        is_english_ep3 = (
            episode_num == 3
            and schedule_cfg["days"][day_name]["episode_3"].get("mode") == "english_workplace_and_relax"
        )

        for idx, sec in enumerate(outline.sections, start=1):
            is_first = idx == 1
            is_last = idx == len(outline.sections)

            if is_english_ep3 and idx == 4:
                english_rule = (
                    "CHƯƠNG 4 — PHẦN RIÊNG 1: SHADOWING DRILL (KHUNG MẪU CÂU & NHIỀU VÍ DỤ TƯƠNG ĐƯƠNG): "
                    "Mở đầu bằng 1-2 câu tiếng Việt cực ngắn của Minh/Linh báo chuyển sang phần Shadowing. "
                    "Sau đó chọn 5-6 khung mẫu câu đắt giá nhất từ Chương 1-3 (ví dụ: 'I'm blocked by ...', 'Would it make sense to ...?'). "
                    "Với MỖI khung mẫu câu: Minh hoặc Linh nói 1 câu tiếng Việt siêu ngắn nêu nghĩa/ngữ cảnh (`pause_after_ms: null`), "
                    "rồi Andrew và Ava (`lang: \"en\"`) luân phiên đọc 2-3 ví dụ tương đương áp dụng cùng khung câu đó vào các tình huống dev/Salesforce khác nhau "
                    "(ví dụ: 'I'm blocked by the API rate limit on staging.', 'I'm blocked by missing permissions from the security team.', 'We're currently held up by a legacy dependency.'). "
                    "MỖI ví dụ PHẢI là một lượt thoại tiếng Anh RIÊNG BIỆT và BẮT BUỘC đặt `pause_after_ms: 3500` "
                    "(hoặc `3000` cho câu ngắn dưới 8 từ, `4500` cho câu dài trên 13 từ) để người nghe nhại theo từng câu. "
                    "KHÔNG viết ghi chú kiểu '(dừng 3 giây)' vào trong `text`, chỉ dùng trường `pause_after_ms`!"
                )
            elif is_english_ep3 and idx == 5:
                english_rule = (
                    "CHƯƠNG 5 — PHẦN RIÊNG 2: INTERACTIVE ROLEPLAY (ĐỐI THOẠI 2 BÊN VỚI NGƯỜI NGHE): "
                    "Mở đầu bằng 2-3 câu tiếng Việt ngắn gọn của Minh & Linh giao vai rõ ràng (Andrew đóng vai PM/Client/Tech Lead/Đồng nghiệp, "
                    "người nghe đóng vai kỹ sư trả lời trực tiếp thành tiếng sau tiếng tín hiệu trong 6 giây). "
                    "Tiếp theo là 5-6 lượt thoại tiếng Anh liên tiếp CHỈ CỦA Andrew (`speaker: \"Andrew\", lang: \"en\"`) đang nói chuyện trực tiếp 1-1 với người nghe "
                    "(KHÔNG có Ava xen vào trả lời hộ): mỗi lượt Andrew hỏi hoặc nêu 1 ý mở tự nhiên rồi BẮT BUỘC đặt `pause_after_ms: 6000` để dừng đợi người nghe trả lời. "
                    "Ở lượt tiếp theo, Andrew phản hồi tự nhiên theo kiểu trung lập-tích cực (ví dụ 'That makes sense...', 'Good point, thanks for clarifying...', 'Got it, appreciate the heads-up...') "
                    "rồi dẫn sang câu hỏi/ý kế tiếp và tiếp tục đặt `pause_after_ms: 6000`. "
                    "Lượt tiếng Anh cuối cùng của Andrew là câu kết cuộc hội thoại tự nhiên với `pause_after_ms: null`, "
                    "rồi Minh & Linh chốt kết tập 2-3 câu tiếng Việt thân thiện. "
                    "KHÔNG viết ghi chú kiểu '(chờ 6 giây)' vào trong `text`, chỉ dùng trường `pause_after_ms`!"
                )
            elif sec.contains_english_dialogue:
                english_rule = (
                    "CHƯƠNG NÀY ƯU TIÊN HỘI THOẠI TIẾNG ANH (65% - 75% THỜI LƯỢNG LÀ TIẾNG ANH): "
                    "BẮT BUỘC viết tối thiểu 10-16 lượt nói tiếng Anh tự nhiên, giàu nội dung (~350-450 từ tiếng Anh) "
                    "giữa Andrew (`speaker: \"Andrew\", lang: \"en\"`) và Ava (`speaker: \"Ava\", lang: \"en\"`) ở level B1-B2. "
                    "Anh Minh và em Linh (`lang: \"vi\"`) CHỈ nói cực ngắn gọn (tổng cộng dưới 180-220 từ tiếng Việt trong chương, mỗi lượt 1-3 câu) "
                    "để dẫn ngữ cảnh hoặc giải thích nhanh cụm từ/sắc thái (nuance). "
                    "CẤM anh Minh & em Linh lan man bàn về văn hóa làm việc hay kỹ năng mềm bằng tiếng Việt! "
                    "Để `pause_after_ms: null` cho tất cả các lượt trong chương này."
                )
            else:
                english_rule = (
                    "CHƯƠNG NÀY CHỈ DÙNG TIẾNG VIỆT: Chỉ dùng speaker `Minh` và `Linh` với `lang: \"vi\"`, "
                    "xưng hô anh - em thân thiện, để `pause_after_ms: null`."
                )

            flow_rule = ""
            if is_first:
                if episode_num == 1:
                    greeting_slot = "buổi chiều anh em đang lái xe về nhà" if is_afternoon else "buổi sáng anh em đang lái xe đi làm"
                    flow_rule = (
                        f"Đây là CHƯƠNG MỞ ĐẦU của Tập 1/{total_episodes} ngày {day_vn}. "
                        f"Chào {greeting_slot} đúng 1 câu cực ngắn (~10-15 từ) + điểm tên 3 tin lớn nhất trong 1 câu, "
                        "rồi VÀO THẲNG tin số 1 kèm số liệu ngay lập tức, không hàn huyên."
                    )
                elif is_afternoon:
                    flow_rule = f"Đây là CHƯƠNG MỞ ĐẦU của Tập {episode_num}/{total_episodes} ca chiều ngày {day_vn}. Chào buổi chiều thân thiện anh em đang lái xe về nhà (1-2 câu) rồi đi thẳng vào nội dung chính."
                else:
                    flow_rule = f"Đây là CHƯƠNG MỞ ĐẦU của Tập {episode_num}/{total_episodes} ngày {day_vn}. Chào buổi sáng thân thiện (1-2 câu) rồi đi thẳng vào nội dung chính."
            elif is_last:
                if episode_num == 1:
                    farewell = "chúc anh em lái xe về nhà an toàn, buổi tối thư giãn" if is_afternoon else "chúc anh em lái xe an toàn, một ngày làm việc hiệu quả"
                    flow_rule = (
                        "Đây là CHƯƠNG CUỐI CÙNG của bản tin. Không chào lại từ đầu. "
                        "PHẢI có mục 'Điểm Tin Nhanh 90 Giây' (lướt nhanh 4-5 tin ngắn, mỗi tin 1-2 câu có số liệu/tên sự kiện rõ ràng). "
                        f"Sau đó kết thúc CỰC GỌN trong đúng 2 lượt ngắn (~25-35 từ tổng cộng: 1 câu chốt + {farewell}), KHÔNG tóm tắt lại dài dòng."
                    )
                elif is_afternoon:
                    flow_rule = "Đây là CHƯƠNG CUỐI CÙNG. Không chào lại từ đầu. Kết thúc bằng 1-2 phút đúc kết ngắn gọn và chúc anh em lái xe về nhà an toàn, buổi tối thư giãn."
                else:
                    flow_rule = "Đây là CHƯƠNG CUỐI CÙNG. Không chào lại từ đầu. Kết thúc bằng 1-2 phút đúc kết ngắn gọn và chúc thính giả lái xe an toàn, một ngày làm việc hiệu quả."
            else:
                if episode_num == 1:
                    flow_rule = "Đây là CHƯƠNG GIỮA. KHÔNG chào lại, KHÔNG giới thiệu lại tên podcast, KHÔNG lặp lại nguyên văn câu kết của chương trước. Chuyển thẳng vào tin đầu tiên của chương này."
                else:
                    flow_rule = "Đây là CHƯƠNG GIỮA. KHÔNG chào lại, KHÔNG giới thiệu lại tên podcast. Nối tiếp tự nhiên từ lượt thoại ngay trước đó."

            sec_prompt = f"""
Tập {episode_num}/{total_episodes}: {outline.episode_title}
Đang viết Chương {idx}/{len(outline.sections)}: {sec.title}
Độ dài mục tiêu BẮT BUỘC: tối thiểu {sec.target_words} từ (khoảng {sec_min_words} - {sec_max_words} từ).

Các ý chính cần đào sâu trong chương này:
{chr(10).join(f"- {kp}" for kp in sec.key_points)}

{flow_rule}
{english_rule}

Ngữ cảnh nối tiếp từ các chương trước:
{rolling_context}

{f"2 lượt thoại cuối của chương trước để bắt nhịp mượt mà (CHỈ tham khảo mạch, KHÔNG chép lại nguyên văn):{chr(10)}{last_turns_preview}" if last_turns_preview else ""}

Tài liệu tham khảo chi tiết (dùng làm nền kiến thức chuẩn xác — ưu tiên trích dẫn số liệu và case study thật từ đây):
{source_doc_body[:22000]}
"""
            logger.info("[Ep %d]   -> Writing chapter %d/%d: %s", episode_num, idx, len(outline.sections), sec.title)
            section_script: SectionScript = self._call_gemini_structured(
                prompt=sec_prompt,
                schema=SectionScript,
                system_instruction=dialogue_system,
                temperature=0.65 if episode_num == 1 else 0.85,
            )
            # Safeguard: enforce speaking drill pauses in Episode 3 Ch 4 (Shadowing) & Ch 5 (Roleplay)
            if is_english_ep3 and idx == 4:
                for turn in section_script.turns:
                    if turn.lang == "en" and (turn.pause_after_ms is None or turn.pause_after_ms < 2500):
                        words = len(turn.text.split())
                        turn.pause_after_ms = 3000 if words <= 8 else (4500 if words >= 14 else 3500)
            elif is_english_ep3 and idx == 5:
                en_indices = [i for i, t in enumerate(section_script.turns) if t.lang == "en"]
                for pos, turn_idx in enumerate(en_indices):
                    turn = section_script.turns[turn_idx]
                    is_final_en = pos == len(en_indices) - 1 and len(en_indices) >= 2
                    if not is_final_en and (turn.pause_after_ms is None or turn.pause_after_ms < 4500):
                        turn.pause_after_ms = 6000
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
                pause_note = ""
                if turn.pause_after_ms and turn.pause_after_ms >= 2500:
                    sec_label = f"{turn.pause_after_ms / 1000:.1f}".rstrip("0").rstrip(".")
                    action = "trả lời" if turn.pause_after_ms >= 5000 else "nhại theo"
                    pause_note = f" *(dừng {sec_label}s để {action})*"
                transcript_lines.append(f"**{turn.speaker}:** {turn.text}{pause_note}\n")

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
                "session": session,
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
