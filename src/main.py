"""CLI entry point for cron-cast: generate episodes (MP3 + NotebookLM MD) and publish to Google Drive."""

from __future__ import annotations

import argparse
import asyncio
import json
import logging
import os
import re
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

from dotenv import load_dotenv

from src.config_loader import (
    consume_topic_queue_item,
    get_local_now,
    get_next_curriculum_lesson,
    get_recent_topics,
    get_spaced_repetition_lesson,
    get_this_week_ep2_topics,
    load_schedule_config,
    mark_lesson_completed,
    peek_topic_queue,
    pick_rotated_seed_topic,
    save_history_entry,
)
from src.drive_uploader import GoogleDriveUploader
from src.fetcher import (
    fetch_news_for_categories,
    fetch_urls_content,
    format_extracted_documents,
    format_news_digest,
)
from src.scriptwriter import ScriptWriter
from src.tts_engine import build_episode_audio

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)-7s | %(name)s | %(message)s",
)
logger = logging.getLogger("cron-cast")


def _slugify(text: str, max_len: int = 45) -> str:
    slug = re.sub(r"[^\w\s-]", "", text, flags=re.UNICODE).strip().lower()
    slug = re.sub(r"[-\s]+", "_", slug)
    return slug[:max_len].strip("_") or "episode"


def _resolve_target_datetime(date_override: str | None) -> datetime:
    tz_name = os.getenv("TIMEZONE", "Asia/Ho_Chi_Minh")
    if date_override:
        return datetime.strptime(date_override, "%Y-%m-%d").replace(tzinfo=ZoneInfo(tz_name))
    return get_local_now(tz_name)


def _resolve_session(session: str | None, now: datetime) -> str:
    """Resolve 'morning' or 'afternoon' from explicit flag or current local hour."""
    if session in ("morning", "afternoon"):
        return session
    return "afternoon" if now.hour >= 12 else "morning"


async def run_generate(
    episodes: list[int],
    output_dir: Path,
    date_override: str | None = None,
    tts_engine: str | None = None,
    skip_audio: bool = False,
    session: str | None = None,
) -> list[Path]:
    """Generate requested episode(s): NotebookLM .md source file, metadata .json, and .mp3 audio."""
    cfg = load_schedule_config()
    now = _resolve_target_datetime(date_override)
    resolved_session = _resolve_session(session, now)
    session_tag = "Chieu" if resolved_session == "afternoon" else "Sang"
    date_str = now.strftime("%Y-%m-%d")
    day_name = now.strftime("%A")
    day_cfg = cfg["days"][day_name]

    logger.info(
        "Running cron-cast generate for %s (%s, session=%s) | Episodes: %s",
        date_str,
        day_name,
        resolved_session,
        episodes,
    )
    day_out_dir = output_dir / date_str
    day_out_dir.mkdir(parents=True, exist_ok=True)

    writer = ScriptWriter()
    created_files: list[Path] = []

    for ep_num in episodes:
        news_digest = ""
        selected_seed_topic = ""
        weekly_ep2_topics: list[str] = []
        curriculum_lesson: dict | None = None
        previous_lesson: dict | None = None
        spaced_rep_lesson: dict | None = None
        recent_topics = get_recent_topics(episode_num=ep_num, day_name=day_name, limit=30)
        queued_item = peek_topic_queue(episode_num=ep_num) if ep_num in (2, 3, 4) else None
        extra_reference_docs = ""
        if queued_item and queued_item.get("urls"):
            logger.info("[Ep %d] Fetching %d user-provided reference URLs from topic_queue...", ep_num, len(queued_item["urls"]))
            user_docs = await fetch_urls_content(
                queued_item["urls"],
                max_chars_per_url=4500,
                max_urls=5,
            )
            extra_reference_docs = format_extracted_documents(user_docs)

        if ep_num == 1:
            ep1_cfg = cfg["episode_1_daily"]
            items = await fetch_news_for_categories(
                rss_config=cfg["rss_feeds"],
                categories=ep1_cfg["categories"],
                max_age_hours=int(ep1_cfg.get("max_age_hours", 36)),
            )
            news_digest = format_news_digest(items, max_items_per_cat=20)

        elif ep_num == 2:
            if queued_item:
                selected_seed_topic = queued_item["topic"]
                if queued_item.get("notes"):
                    selected_seed_topic += f" (Ghi chú ưu tiên từ người nghe: {queued_item['notes']})"
                logger.info("[Ep 2] Using priority queued topic: %s", queued_item["topic"])
            elif day_name == "Saturday":
                weekly_ep2_topics = get_this_week_ep2_topics()
                spaced_rep_lesson = get_spaced_repetition_lesson(now=now)
                ep2_cfg = day_cfg["episode_2"]
                selected_seed_topic = pick_rotated_seed_topic(
                    ep2_cfg.get("seed_topics", []), now=now, recent_topics=recent_topics
                )
                if spaced_rep_lesson:
                    logger.info("[Ep 2] Saturday Spaced Repetition target: %s", spaced_rep_lesson.get("lesson_id"))
            else:
                curriculum_lesson, previous_lesson, completed_titles = get_next_curriculum_lesson(
                    day_name=day_name, episode_num=2
                )
                recent_topics = list(dict.fromkeys(completed_titles + recent_topics))
                if curriculum_lesson:
                    logger.info(
                        "[Ep 2] Curriculum lesson %s/%s: [%s] %s",
                        curriculum_lesson["lesson_index"],
                        curriculum_lesson["total_lessons"],
                        curriculum_lesson["id"],
                        curriculum_lesson["title"],
                    )
                else:
                    logger.info("[Ep 2] Track %s completed all predefined lessons -> Level 4 deep dive.", day_name)

            # Ground Mon-Sat Salesforce Architecture episodes with fresh Salesforce Blog RSS
            if day_name != "Sunday" and "salesforce" in cfg.get("rss_feeds", {}):
                sf_items = await fetch_news_for_categories(
                    rss_config=cfg["rss_feeds"],
                    categories=["salesforce"],
                    max_age_hours=168,
                )
                if sf_items:
                    news_digest = format_news_digest(sf_items, max_items_per_cat=10)

        elif ep_num == 3:
            if queued_item:
                selected_seed_topic = queued_item["topic"]
                if queued_item.get("notes"):
                    selected_seed_topic += f" (Ghi chú ưu tiên từ người nghe: {queued_item['notes']})"
                logger.info("[Ep 3] Using priority queued topic: %s", queued_item["topic"])
            else:
                curriculum_lesson, previous_lesson, completed_titles = get_next_curriculum_lesson(
                    day_name=day_name, episode_num=3
                )
                recent_topics = list(dict.fromkeys(completed_titles + recent_topics))
                if curriculum_lesson:
                    logger.info(
                        "[Ep 3] English curriculum lesson %s/%s: [%s] %s",
                        curriculum_lesson["lesson_index"],
                        curriculum_lesson["total_lessons"],
                        curriculum_lesson["id"],
                        curriculum_lesson["title"],
                    )
            ep3_cfg = day_cfg["episode_3"]
            if ep3_cfg.get("mode") == "weekend_relax":
                items = await fetch_news_for_categories(
                    rss_config=cfg["rss_feeds"],
                    categories=ep3_cfg.get("rss_categories", ["football", "tech_ai"]),
                    max_age_hours=48,
                )
                news_digest = format_news_digest(items, max_items_per_cat=18)

        elif ep_num == 4:
            ep4_cfg = day_cfg["episode_4"]
            if queued_item:
                selected_seed_topic = queued_item["topic"]
                if queued_item.get("notes"):
                    selected_seed_topic += f" (Ghi chú ưu tiên từ người nghe: {queued_item['notes']})"
                logger.info("[Ep 4] Using priority queued topic: %s", queued_item["topic"])
            else:
                selected_seed_topic = pick_rotated_seed_topic(
                    ep4_cfg.get("seed_topics", []), now=now, recent_topics=recent_topics
                )
                logger.info("[Ep 4] Rotating topic (%s): %s", ep4_cfg.get("theme", ""), selected_seed_topic)
            ep4_rss_cats = ep4_cfg.get("rss_categories") or []
            if ep4_rss_cats:
                ep4_items = await fetch_news_for_categories(
                    rss_config=cfg["rss_feeds"],
                    categories=ep4_rss_cats,
                    max_age_hours=72,
                )
                if ep4_items:
                    news_digest = format_news_digest(ep4_items, max_items_per_cat=8)

        content = await writer.generate_episode(
            episode_num=ep_num,
            now=now,
            schedule_cfg=cfg,
            news_digest=news_digest,
            recent_topics=recent_topics,
            selected_seed_topic=selected_seed_topic,
            weekly_ep2_topics=weekly_ep2_topics,
            curriculum_lesson=curriculum_lesson,
            previous_lesson=previous_lesson,
            spaced_rep_lesson=spaced_rep_lesson,
            extra_reference_docs=extra_reference_docs,
            session=resolved_session,
        )

        # Clean, sortable filenames for Google Drive & NotebookLM
        total_episodes = int(cfg.get("podcast", {}).get("total_episodes", 4))
        base_name = f"Tap_{ep_num}_of_{total_episodes}_{date_str}_{session_tag}_{_slugify(content.chosen_topic)}"
        md_path = day_out_dir / f"{base_name}.md"
        mp3_path = day_out_dir / f"{base_name}.mp3"
        meta_path = day_out_dir / f"ep{ep_num}_{resolved_session}_metadata.json"

        md_path.write_text(content.source_markdown, encoding="utf-8")
        created_files.append(md_path)
        logger.info("[Ep %d] Saved NotebookLM Markdown: %s", ep_num, md_path)

        metadata = dict(content.metadata)
        metadata["md_file"] = md_path.name
        if queued_item:
            metadata["from_queue"] = True
            metadata["queued_topic"] = queued_item["topic"]
        if curriculum_lesson:
            metadata["curriculum_lesson_id"] = curriculum_lesson["id"]
            metadata["curriculum_track_id"] = curriculum_lesson["track_id"]
            metadata["curriculum_lesson_title"] = curriculum_lesson["title"]

        if not skip_audio:
            audio_res = await build_episode_audio(
                episode=content,
                output_mp3_path=mp3_path,
                schedule_cfg=cfg,
                engine=tts_engine,
            )
            created_files.append(audio_res.mp3_path)
            metadata["mp3_file"] = audio_res.mp3_path.name
            metadata["duration_seconds"] = audio_res.duration_seconds
            metadata["file_size_mb"] = audio_res.file_size_mb
            metadata["tts_engine_used"] = audio_res.engine_used

        meta_path.write_text(json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8")
        created_files.append(meta_path)

    return created_files


def run_publish(
    output_dir: Path,
    date_override: str | None = None,
    skip_drive: bool = False,
    update_history: bool = True,
    session: str | None = None,
) -> None:
    """Upload all generated .mp3 and .md files for the date & session to Google Drive & update history.json."""
    now = _resolve_target_datetime(date_override)
    resolved_session = _resolve_session(session, now)
    date_str = now.strftime("%Y-%m-%d")
    day_out_dir = output_dir / date_str

    if not day_out_dir.exists():
        raise FileNotFoundError(f"No output directory found for {date_str}: {day_out_dir}")

    meta_files = sorted(day_out_dir.glob(f"ep*_{resolved_session}_metadata.json"))
    if not meta_files:
        # Backward compatibility with legacy metadata filenames
        meta_files = sorted(day_out_dir.glob("ep*_metadata.json"))

    if meta_files:
        referenced_targets: list[Path] = []
        for mf in meta_files:
            meta = json.loads(mf.read_text(encoding="utf-8"))
            for key in ("mp3_file", "md_file"):
                fname = meta.get(key)
                if fname:
                    fpath = day_out_dir / fname
                    if fpath.exists() and fpath not in referenced_targets:
                        referenced_targets.append(fpath)
        upload_targets = sorted(referenced_targets)
    else:
        upload_targets = sorted(
            list(day_out_dir.glob("*.mp3")) + list(day_out_dir.glob("*.md"))
        )

    if not upload_targets:
        raise RuntimeError(f"No .mp3 or .md files found in {day_out_dir} to upload.")

    if not skip_drive:
        uploader = GoogleDriveUploader()
        folder_link, uploaded = uploader.upload_daily_bundle(
            date_str=date_str,
            files_to_upload=upload_targets,
        )
        logger.info(
            "Uploaded %d files to Google Drive folder '%s' (session=%s): %s",
            len(uploaded),
            date_str,
            resolved_session,
            folder_link,
        )
        uploaded_by_name = {item.name: item for item in uploaded}
        for item in uploaded:
            logger.info("  - %s -> %s", item.name, item.web_view_link)

        # Build catalog.json entries for external player apps (e.g. Minimal-Offline-Audio-)
        catalog_entries = []
        total_episodes = int(load_schedule_config().get("podcast", {}).get("total_episodes", 4))
        for mf in meta_files:
            meta = json.loads(mf.read_text(encoding="utf-8"))
            mp3_name = meta.get("mp3_file", "")
            md_name = meta.get("md_file", "")
            mp3_info = uploaded_by_name.get(mp3_name)
            md_info = uploaded_by_name.get(md_name)
            if not mp3_info:
                continue
            ep_session = meta.get("session", resolved_session)
            session_vn = "Chiều" if ep_session == "afternoon" else "Sáng"
            entry_id = (
                f"{meta['date']}-ep{meta['episode_num']}"
                if ep_session == "morning"
                else f"{meta['date']}-{ep_session}-ep{meta['episode_num']}"
            )
            catalog_entries.append(
                {
                    "id": entry_id,
                    "date": meta["date"],
                    "session": ep_session,
                    "day_vn": meta.get("day_vn", ""),
                    "episode_num": int(meta["episode_num"]),
                    "title": f"Tập {meta['episode_num']}/{total_episodes} ({session_vn} {meta['date']}) - {meta['title']}",
                    "raw_title": meta["title"],
                    "summary_bullets": meta.get("summary_bullets", []),
                    "duration_seconds": int(meta.get("duration_seconds", 0)),
                    "file_size_mb": float(meta.get("file_size_mb", 0)),
                    "mp3_file_id": mp3_info.file_id,
                    "mp3_filename": mp3_info.name,
                    "md_file_id": md_info.file_id if md_info else "",
                    "md_filename": md_info.name if md_info else "",
                }
            )
        if catalog_entries:
            uploader.update_catalog(catalog_entries)
    else:
        logger.info("Skipping Google Drive upload (--skip-drive). Files ready in %s", day_out_dir)

    if update_history:
        for mf in meta_files:
            meta = json.loads(mf.read_text(encoding="utf-8"))
            ep_num = int(meta["episode_num"])
            ep_session = meta.get("session", resolved_session)
            save_history_entry(
                date_str=meta["date"],
                episode_num=ep_num,
                day_name=meta["day_name"],
                title=meta["title"],
                topic=meta["chosen_topic"],
                session=ep_session,
            )
            if meta.get("from_queue") and meta.get("queued_topic"):
                if consume_topic_queue_item(meta["queued_topic"], episode_num=ep_num):
                    logger.info("Consumed queued topic for Ep %d: %s", ep_num, meta["queued_topic"])
            if meta.get("curriculum_lesson_id") and meta.get("curriculum_track_id"):
                mark_lesson_completed(
                    lesson_id=meta["curriculum_lesson_id"],
                    track_id=meta["curriculum_track_id"],
                    date_str=meta["date"],
                    title=meta.get("curriculum_lesson_title") or meta["title"],
                    episode_num=ep_num,
                )
                logger.info("Marked curriculum lesson completed: %s", meta["curriculum_lesson_id"])
        logger.info("Updated state/history.json with %d episode entries.", len(meta_files))


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="cron-cast: Daily Morning Podcast & NotebookLM Pipeline")
    sub = parser.add_subparsers(dest="command", required=True)

    # generate
    gen_p = sub.add_parser("generate", help="Generate episode(s) (.md + .mp3 + metadata.json)")
    gen_p.add_argument(
        "--episode",
        type=str,
        default="all",
        help="Episode number (1, 2, 3, 4) or 'all'",
    )
    gen_p.add_argument("--date", type=str, default=None, help="Override date (YYYY-MM-DD)")
    gen_p.add_argument("--session", type=str, default="auto", choices=["auto", "morning", "afternoon"], help="Broadcast session (morning/afternoon/auto)")
    gen_p.add_argument("--tts-engine", type=str, default=None, choices=["vieneu", "zerotts", "gemini", "edge"])
    gen_p.add_argument("--skip-audio", action="store_true", help="Only generate NotebookLM .md docs")
    gen_p.add_argument("--output-dir", type=Path, default=Path(os.getenv("OUTPUT_DIR", "output")))

    # publish
    pub_p = sub.add_parser("publish", help="Upload generated .mp3 + .md files to Google Drive & update history")
    pub_p.add_argument("--date", type=str, default=None, help="Override date (YYYY-MM-DD)")
    pub_p.add_argument("--session", type=str, default="auto", choices=["auto", "morning", "afternoon"], help="Broadcast session (morning/afternoon/auto)")
    pub_p.add_argument("--skip-drive", action="store_true", help="Skip Google Drive upload (dry run)")
    pub_p.add_argument("--no-history", action="store_true", help="Do not update state/history.json")
    pub_p.add_argument("--output-dir", type=Path, default=Path(os.getenv("OUTPUT_DIR", "output")))

    # run-all (convenience for local runs)
    all_p = sub.add_parser("run-all", help="Generate all 4 episodes and upload to Google Drive")
    all_p.add_argument("--date", type=str, default=None, help="Override date (YYYY-MM-DD)")
    all_p.add_argument("--session", type=str, default="auto", choices=["auto", "morning", "afternoon"], help="Broadcast session (morning/afternoon/auto)")
    all_p.add_argument("--tts-engine", type=str, default=None, choices=["vieneu", "zerotts", "gemini", "edge"])
    all_p.add_argument("--skip-audio", action="store_true")
    all_p.add_argument("--skip-drive", action="store_true")
    all_p.add_argument("--output-dir", type=Path, default=Path(os.getenv("OUTPUT_DIR", "output")))

    return parser.parse_args()


def main() -> None:
    load_dotenv()
    args = parse_args()

    if args.command == "generate":
        eps = [1, 2, 3, 4] if args.episode == "all" else [int(args.episode)]
        asyncio.run(
            run_generate(
                episodes=eps,
                output_dir=args.output_dir,
                date_override=args.date,
                tts_engine=args.tts_engine,
                skip_audio=args.skip_audio,
                session=args.session,
            )
        )
    elif args.command == "publish":
        run_publish(
            output_dir=args.output_dir,
            date_override=args.date,
            skip_drive=args.skip_drive,
            update_history=not args.no_history,
            session=args.session,
        )
    elif args.command == "run-all":
        asyncio.run(
            run_generate(
                episodes=[1, 2, 3, 4],
                output_dir=args.output_dir,
                date_override=args.date,
                tts_engine=args.tts_engine,
                skip_audio=args.skip_audio,
                session=args.session,
            )
        )
        run_publish(
            output_dir=args.output_dir,
            date_override=args.date,
            skip_drive=args.skip_drive,
            update_history=True,
            session=args.session,
        )


if __name__ == "__main__":
    main()
