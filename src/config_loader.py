"""Configuration loader and episode topic history manager."""

from __future__ import annotations

import json
import os
from datetime import datetime
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

import yaml

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_CONFIG_PATH = PROJECT_ROOT / "config" / "schedule_config.yaml"
DEFAULT_CURRICULUM_PATH = PROJECT_ROOT / "config" / "curriculum.yaml"
DEFAULT_HISTORY_PATH = PROJECT_ROOT / "state" / "history.json"
DEFAULT_PROGRESS_PATH = PROJECT_ROOT / "state" / "progress.json"
DEFAULT_QUEUE_PATH = PROJECT_ROOT / "config" / "topic_queue.yaml"


def load_schedule_config(config_path: Path | None = None) -> dict[str, Any]:
    """Load the YAML schedule and RSS configuration."""
    path = config_path or DEFAULT_CONFIG_PATH
    with path.open("r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def get_local_now(tz_name: str | None = None) -> datetime:
    """Return current datetime in the configured timezone (default Asia/Ho_Chi_Minh)."""
    tz = tz_name or os.getenv("TIMEZONE", "Asia/Ho_Chi_Minh")
    return datetime.now(ZoneInfo(tz))


def load_history(history_path: Path | None = None) -> list[dict[str, Any]]:
    """Load past episode records from state/history.json."""
    path = history_path or DEFAULT_HISTORY_PATH
    if not path.exists():
        return []
    try:
        with path.open("r", encoding="utf-8") as f:
            data = json.load(f)
        return data.get("episodes", [])
    except (json.JSONDecodeError, OSError):
        return []


def save_history_entry(
    date_str: str,
    episode_num: int,
    day_name: str,
    title: str,
    topic: str,
    history_path: Path | None = None,
    max_entries: int = 240,
    session: str = "morning",
) -> None:
    """Append a generated episode to history.json (deduplicated by date + session + episode_num)."""
    path = history_path or DEFAULT_HISTORY_PATH
    path.parent.mkdir(parents=True, exist_ok=True)
    episodes = load_history(path)

    episodes = [
        ep
        for ep in episodes
        if not (
            ep.get("date") == date_str
            and ep.get("episode_num") == episode_num
            and ep.get("session", "morning") == session
        )
    ]
    episodes.append(
        {
            "date": date_str,
            "session": session,
            "episode_num": episode_num,
            "day_name": day_name,
            "title": title,
            "topic": topic,
        }
    )
    # Keep only the most recent entries
    episodes = episodes[-max_entries:]

    with path.open("w", encoding="utf-8") as f:
        json.dump({"episodes": episodes}, f, ensure_ascii=False, indent=2)


def get_recent_topics(
    episode_num: int,
    day_name: str | None = None,
    limit: int = 15,
    history_path: Path | None = None,
) -> list[str]:
    """Return recent topics for a given episode number (and optionally day of week)."""
    episodes = load_history(history_path)
    matched = [
        ep.get("topic") or ep.get("title", "")
        for ep in episodes
        if ep.get("episode_num") == episode_num
        and (day_name is None or ep.get("day_name") == day_name)
    ]
    return [t for t in matched[-limit:] if t]


def get_this_week_ep2_topics(history_path: Path | None = None) -> list[str]:
    """Return the last 5 Episode 2 topics (Mon-Fri) for Saturday's Weekly Synthesis."""
    episodes = load_history(history_path)
    ep2 = [
        f"{ep.get('day_name', '')}: {ep.get('title', '')} ({ep.get('topic', '')})"
        for ep in episodes
        if ep.get("episode_num") == 2 and ep.get("day_name") not in ("Saturday", "Sunday")
    ]
    return ep2[-5:]


def pick_rotated_seed_topic(
    seed_topics: list[str],
    now: datetime,
    recent_topics: list[str],
) -> str:
    """Deterministically rotate through seed topics by ISO week, avoiding recent repeats."""
    if not seed_topics:
        return ""
    iso_week = now.isocalendar().week
    recent_lower = {t.lower() for t in recent_topics}

    for offset in range(len(seed_topics)):
        candidate = seed_topics[(iso_week + offset) % len(seed_topics)]
        if candidate.lower() not in recent_lower:
            return candidate
    return seed_topics[iso_week % len(seed_topics)]


def _normalize_queue_item(raw: Any) -> dict[str, Any] | None:
    if isinstance(raw, str) and raw.strip():
        return {"topic": raw.strip(), "notes": "", "episode": 2, "urls": []}
    if isinstance(raw, dict) and str(raw.get("topic", "")).strip():
        raw_urls = raw.get("urls") or raw.get("url") or []
        if isinstance(raw_urls, str):
            urls = [raw_urls.strip()] if raw_urls.strip() else []
        elif isinstance(raw_urls, list):
            urls = [str(u).strip() for u in raw_urls if str(u).strip()]
        else:
            urls = []
        return {
            "topic": str(raw["topic"]).strip(),
            "notes": str(raw.get("notes", "")).strip(),
            "episode": int(raw.get("episode", 2)),
            "urls": urls,
        }
    return None


def peek_topic_queue(
    episode_num: int = 2,
    queue_path: Path | None = None,
) -> dict[str, Any] | None:
    """Return the first queued topic matching episode_num without removing it."""
    path = queue_path or DEFAULT_QUEUE_PATH
    if not path.exists():
        return None
    try:
        with path.open("r", encoding="utf-8") as f:
            data = yaml.safe_load(f) or {}
    except (yaml.YAMLError, OSError):
        return None

    items = data.get("queue") or []
    for raw in items:
        item = _normalize_queue_item(raw)
        if item and item["episode"] == episode_num:
            return item
    return None


def consume_topic_queue_item(
    topic_text: str,
    episode_num: int = 2,
    queue_path: Path | None = None,
) -> bool:
    """Remove the first matching topic from topic_queue.yaml after successful publish."""
    path = queue_path or DEFAULT_QUEUE_PATH
    if not path.exists():
        return False
    try:
        with path.open("r", encoding="utf-8") as f:
            data = yaml.safe_load(f) or {}
    except (yaml.YAMLError, OSError):
        return False

    items = data.get("queue") or []
    removed = False
    remaining: list[Any] = []
    for raw in items:
        item = _normalize_queue_item(raw)
        if (
            not removed
            and item
            and item["episode"] == episode_num
            and item["topic"] == topic_text
        ):
            removed = True
            continue
        remaining.append(raw)

    if not removed:
        return False

    header = (
        "# Hàng đợi đặt hàng chủ đề ưu tiên (Priority Topic Queue)\n"
        "# Thêm chủ đề dưới `queue:` để ưu tiên phát vào sáng hôm sau (mặc định Tập 2).\n"
        "# Hệ thống tự xóa mục đã phát sau khi upload lên Google Drive thành công.\n\n"
    )
    dumped = yaml.safe_dump({"queue": remaining}, allow_unicode=True, sort_keys=False)
    path.write_text(header + dumped, encoding="utf-8")
    return True


# --- Systematic Curriculum & Progress Tracking ---

def load_curriculum(curriculum_path: Path | None = None) -> dict[str, Any]:
    """Load structured progressive tracks from config/curriculum.yaml."""
    path = curriculum_path or DEFAULT_CURRICULUM_PATH
    if not path.exists():
        return {}
    with path.open("r", encoding="utf-8") as f:
        return yaml.safe_load(f) or {}


def load_progress(progress_path: Path | None = None) -> list[dict[str, Any]]:
    """Load completed curriculum lessons from state/progress.json."""
    path = progress_path or DEFAULT_PROGRESS_PATH
    if not path.exists():
        return []
    try:
        with path.open("r", encoding="utf-8") as f:
            data = json.load(f)
        return data.get("completed_lessons", [])
    except (json.JSONDecodeError, OSError):
        return []


def mark_lesson_completed(
    lesson_id: str,
    track_id: str,
    date_str: str,
    title: str,
    episode_num: int,
    progress_path: Path | None = None,
) -> None:
    """Idempotently record a completed curriculum lesson after successful publish."""
    path = progress_path or DEFAULT_PROGRESS_PATH
    path.parent.mkdir(parents=True, exist_ok=True)
    completed = load_progress(path)

    if any(item.get("lesson_id") == lesson_id for item in completed):
        return

    completed.append(
        {
            "lesson_id": lesson_id,
            "track_id": track_id,
            "date": date_str,
            "title": title,
            "episode_num": episode_num,
        }
    )
    with path.open("w", encoding="utf-8") as f:
        json.dump({"completed_lessons": completed}, f, ensure_ascii=False, indent=2)


def get_next_curriculum_lesson(
    day_name: str,
    episode_num: int,
    curriculum_path: Path | None = None,
    progress_path: Path | None = None,
) -> tuple[dict[str, Any] | None, dict[str, Any] | None, list[str]]:
    """Return (next_lesson, previous_completed_lesson_in_track, all_completed_titles_in_track).

    - Enforces strict progression (L1 -> L2 -> L3) without skipping or duplicating lesson_ids.
    - Returns previous_completed_lesson so the scriptwriter can bridge from last week's concept.
    - When all predefined lessons in a track are completed, next_lesson is None and
      all_completed_titles_in_track lists every covered topic for Level 4 generation.
    """
    curriculum = load_curriculum(curriculum_path)
    section_key = "episode_2_tracks" if episode_num == 2 else "episode_3_english_tracks"
    track = (curriculum.get(section_key) or {}).get(day_name)
    if not track:
        return None, None, []

    track_id = track["track_id"]
    lessons = track.get("lessons") or []
    completed = load_progress(progress_path)
    completed_ids = {item.get("lesson_id") for item in completed}
    track_completed = [item for item in completed if item.get("track_id") == track_id]

    previous_lesson = track_completed[-1] if track_completed else None
    completed_titles = [item.get("title", "") for item in track_completed if item.get("title")]

    for idx, lesson in enumerate(lessons, start=1):
        if lesson["id"] not in completed_ids:
            enriched = dict(lesson)
            enriched["track_id"] = track_id
            enriched["track_name"] = track.get("name", track_id)
            enriched["lesson_index"] = idx
            enriched["total_lessons"] = len(lessons)
            return enriched, previous_lesson, completed_titles

    return None, previous_lesson, completed_titles


def get_spaced_repetition_lesson(
    now: datetime,
    min_days_ago: int = 14,
    max_days_ago: int = 45,
    progress_path: Path | None = None,
) -> dict[str, Any] | None:
    """Pick one completed Episode 2 lesson from 2-6 weeks ago for Saturday Active Recall."""
    completed = load_progress(progress_path)
    today = now.date()
    candidates: list[tuple[int, dict[str, Any]]] = []

    for item in completed:
        if item.get("episode_num") != 2 or not item.get("date"):
            continue
        try:
            d = datetime.strptime(item["date"], "%Y-%m-%d").date()
        except ValueError:
            continue
        age_days = (today - d).days
        if min_days_ago <= age_days <= max_days_ago:
            candidates.append((age_days, item))

    if not candidates:
        # Fallback: if the user is in weeks 1-2, pick the oldest completed ep2 lesson (>= 5 days ago)
        older = []
        for item in completed:
            if item.get("episode_num") != 2 or not item.get("date"):
                continue
            try:
                d = datetime.strptime(item["date"], "%Y-%m-%d").date()
            except ValueError:
                continue
            age_days = (today - d).days
            if age_days >= 5:
                older.append((age_days, item))
        if not older:
            return None
        older.sort(key=lambda x: x[0], reverse=True)
        return older[0][1]

    # Pick deterministically by ISO week so re-runs on the same Saturday stay consistent
    candidates.sort(key=lambda x: x[0], reverse=True)
    return candidates[now.isocalendar().week % len(candidates)][1]


