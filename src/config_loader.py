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
DEFAULT_HISTORY_PATH = PROJECT_ROOT / "state" / "history.json"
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
    max_entries: int = 120,
) -> None:
    """Append a generated episode to history.json (deduplicated by date + episode_num)."""
    path = history_path or DEFAULT_HISTORY_PATH
    path.parent.mkdir(parents=True, exist_ok=True)
    episodes = load_history(path)

    episodes = [
        ep
        for ep in episodes
        if not (ep.get("date") == date_str and ep.get("episode_num") == episode_num)
    ]
    episodes.append(
        {
            "date": date_str,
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
        return {"topic": raw.strip(), "notes": "", "episode": 2}
    if isinstance(raw, dict) and str(raw.get("topic", "")).strip():
        return {
            "topic": str(raw["topic"]).strip(),
            "notes": str(raw.get("notes", "")).strip(),
            "episode": int(raw.get("episode", 2)),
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

