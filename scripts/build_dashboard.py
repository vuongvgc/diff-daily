"""Build static dashboard data (docs/data.json & docs/data.js) for GitHub Pages.

Reads:
  - config/schedule_config.yaml
  - config/curriculum.yaml
  - config/topic_queue.yaml
  - state/progress.json
  - state/history.json

Outputs:
  - docs/data.json
  - docs/data.js  (window.__DASHBOARD_DATA__ fallback so docs/index.html also works via file://)
  - docs/.nojekyll
"""

from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

import yaml

REPO_ROOT = Path(__file__).resolve().parent.parent
CONFIG_DIR = REPO_ROOT / "config"
STATE_DIR = REPO_ROOT / "state"
DOCS_DIR = REPO_ROOT / "docs"

DAY_ORDER = [
    "Monday",
    "Tuesday",
    "Wednesday",
    "Thursday",
    "Friday",
    "Saturday",
    "Sunday",
]

RSS_CATEGORY_LABELS = {
    "tech_ai": "Công nghệ & AI",
    "software_engineering": "Kỹ thuật Phần mềm",
    "ai_engineering": "AI cho Công việc Kỹ sư",
    "system_design": "Thiết kế Hệ thống",
    "world_economy": "Kinh tế & Thế giới",
    "football": "Bóng đá (EPL / La Liga / Real Madrid)",
}


def _load_yaml(path: Path) -> dict[str, Any]:
    if not path.exists():
        return {}
    with path.open("r", encoding="utf-8") as f:
        return yaml.safe_load(f) or {}


def _load_json(path: Path) -> dict[str, Any]:
    if not path.exists():
        return {}
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def _normalize_queue(raw_queue: list[Any]) -> list[dict[str, Any]]:
    normalized: list[dict[str, Any]] = []
    for item in raw_queue or []:
        if isinstance(item, str) and item.strip():
            normalized.append({"topic": item.strip(), "episode": 2, "notes": ""})
        elif isinstance(item, dict) and item.get("topic"):
            normalized.append(
                {
                    "topic": str(item["topic"]).strip(),
                    "episode": int(item.get("episode", 2)),
                    "notes": str(item.get("notes", "")).strip(),
                }
            )
    return normalized


def _annotate_track(
    day_key: str,
    vn_name: str,
    track: dict[str, Any],
    completed_map: dict[str, dict[str, Any]],
    episode_num: int,
    fallback_name: str = "",
) -> dict[str, Any]:
    lessons_out: list[dict[str, Any]] = []
    next_lesson: dict[str, Any] | None = None
    completed_count = 0

    for idx, lesson in enumerate(track.get("lessons", []), start=1):
        lid = str(lesson["id"])
        done_record = completed_map.get(lid)
        if done_record:
            status = "done"
            completed_count += 1
            completed_date = done_record.get("date", "")
        elif next_lesson is None:
            status = "next"
            completed_date = ""
        else:
            status = "upcoming"
            completed_date = ""

        item = {
            "index": idx,
            "id": lid,
            "level": str(lesson.get("level", "")),
            "title": str(lesson.get("title", "")),
            "focus": str(lesson.get("focus", "")),
            "status": status,
            "completed_date": completed_date,
        }
        if status == "next":
            next_lesson = item
        lessons_out.append(item)

    total = len(lessons_out)
    return {
        "day_key": day_key,
        "vn_name": vn_name,
        "episode_num": episode_num,
        "track_id": str(track.get("track_id", "")),
        "name": str(track.get("name") or fallback_name),
        "completed_count": completed_count,
        "total_count": total,
        "percent": round((completed_count / total) * 100) if total else 0,
        "next_lesson": next_lesson,
        "lessons": lessons_out,
    }


def build_dashboard_data() -> dict[str, Any]:
    schedule = _load_yaml(CONFIG_DIR / "schedule_config.yaml")
    curriculum = _load_yaml(CONFIG_DIR / "curriculum.yaml")
    topic_queue_cfg = _load_yaml(CONFIG_DIR / "topic_queue.yaml")
    progress = _load_json(STATE_DIR / "progress.json")
    history = _load_json(STATE_DIR / "history.json")

    completed_list = progress.get("completed_lessons", [])
    completed_map: dict[str, dict[str, Any]] = {
        str(item["lesson_id"]): item for item in completed_list if item.get("lesson_id")
    }

    days_cfg = schedule.get("days", {})
    ep1_cfg = schedule.get("episode_1_daily", {})
    ep2_tracks_raw = curriculum.get("episode_2_tracks", {})
    ep3_tracks_raw = curriculum.get("episode_3_english_tracks") or curriculum.get("episode_3_tracks", {})

    tracks_ep2: list[dict[str, Any]] = []
    tracks_ep3: list[dict[str, Any]] = []
    tracks_ep2_by_day: dict[str, dict[str, Any]] = {}
    tracks_ep3_by_day: dict[str, dict[str, Any]] = {}

    for day_key in DAY_ORDER:
        day_cfg = days_cfg.get(day_key, {})
        vn_name = str(day_cfg.get("vn_name", day_key))

        if day_key in ep2_tracks_raw:
            t2 = _annotate_track(
                day_key=day_key,
                vn_name=vn_name,
                track=ep2_tracks_raw[day_key],
                completed_map=completed_map,
                episode_num=2,
            )
            tracks_ep2.append(t2)
            tracks_ep2_by_day[day_key] = t2

        if day_key in ep3_tracks_raw:
            ep3_scenario = str(
                day_cfg.get("episode_3", {}).get("english_scenario", day_key)
            )
            t3 = _annotate_track(
                day_key=day_key,
                vn_name=vn_name,
                track=ep3_tracks_raw[day_key],
                completed_map=completed_map,
                episode_num=3,
                fallback_name=ep3_scenario,
            )
            tracks_ep3.append(t3)
            tracks_ep3_by_day[day_key] = t3

    weekly_schedule: list[dict[str, Any]] = []
    for day_key in DAY_ORDER:
        day_cfg = days_cfg.get(day_key, {})
        vn_name = str(day_cfg.get("vn_name", day_key))
        ep2_cfg = day_cfg.get("episode_2", {})
        ep3_cfg = day_cfg.get("episode_3", {})
        ep4_cfg = day_cfg.get("episode_4", {})
        t2 = tracks_ep2_by_day.get(day_key)
        t3 = tracks_ep3_by_day.get(day_key)

        weekly_schedule.append(
            {
                "day_key": day_key,
                "vn_name": vn_name,
                "episode_1": {
                    "title": str(ep1_cfg.get("title_prefix", "Tin Nóng 24h")),
                    "categories": ep1_cfg.get("categories", []),
                },
                "episode_2": {
                    "theme": str(ep2_cfg.get("theme", "")),
                    "description": str(ep2_cfg.get("description", "")),
                    "is_weekly_review": day_key == "Saturday",
                    "track_id": t2["track_id"] if t2 else None,
                    "completed_count": t2["completed_count"] if t2 else 0,
                    "total_count": t2["total_count"] if t2 else 0,
                    "next_lesson": t2["next_lesson"] if t2 else None,
                },
                "episode_3": {
                    "mode": str(ep3_cfg.get("mode", "")),
                    "scenario": str(
                        ep3_cfg.get("english_scenario")
                        or ep3_cfg.get("description")
                        or ""
                    ),
                    "focus": str(ep3_cfg.get("english_focus", "")),
                    "relax_theme": str(ep3_cfg.get("relax_theme", "")),
                    "track_id": t3["track_id"] if t3 else None,
                    "completed_count": t3["completed_count"] if t3 else 0,
                    "total_count": t3["total_count"] if t3 else 0,
                    "next_lesson": t3["next_lesson"] if t3 else None,
                },
                "episode_4": {
                    "theme": str(ep4_cfg.get("theme", "")),
                    "description": str(ep4_cfg.get("description", "")),
                    "seed_topics": ep4_cfg.get("seed_topics", []),
                },
            }
        )

    queue_items = _normalize_queue(topic_queue_cfg.get("queue", []))

    episodes_history = sorted(
        history.get("episodes", []),
        key=lambda e: (str(e.get("date", "")), int(e.get("episode_num", 0))),
        reverse=True,
    )

    rss_groups: list[dict[str, Any]] = []
    total_rss = 0
    for cat_key, feeds in (schedule.get("rss_feeds") or {}).items():
        feed_list = [
            {
                "name": str(f.get("name", "")),
                "url": str(f.get("url", "")),
                "max_items": int(f.get("max_items", 5)),
            }
            for f in (feeds or [])
        ]
        total_rss += len(feed_list)
        rss_groups.append(
            {
                "key": cat_key,
                "label": RSS_CATEGORY_LABELS.get(cat_key, cat_key),
                "feeds": feed_list,
            }
        )

    ep2_total = sum(t["total_count"] for t in tracks_ep2)
    ep2_done = sum(t["completed_count"] for t in tracks_ep2)
    ep3_total = sum(t["total_count"] for t in tracks_ep3)
    ep3_done = sum(t["completed_count"] for t in tracks_ep3)

    now_vn = datetime.now(ZoneInfo("Asia/Ho_Chi_Minh"))

    return {
        "generated_at": now_vn.strftime("%Y-%m-%d %H:%M ICT"),
        "podcast": {
            "name": schedule.get("podcast", {}).get("name", "Cron-Cast Morning"),
            "schedule_time": "05:30 AM (UTC+7) hằng ngày",
            "tts_summary": "VieNeu-TTS v3 Turbo (Hải Đăng & Trúc Ly) + Edge-TTS (Andrew & Ava)",
            "repo_url": "https://github.com/vuongvgc/diff-daily",
        },
        "summary": {
            "ep2_done": ep2_done,
            "ep2_total": ep2_total,
            "ep2_percent": round((ep2_done / ep2_total) * 100) if ep2_total else 0,
            "ep3_done": ep3_done,
            "ep3_total": ep3_total,
            "ep3_percent": round((ep3_done / ep3_total) * 100) if ep3_total else 0,
            "queue_count": len(queue_items),
            "episodes_generated": len(episodes_history),
            "rss_count": total_rss,
        },
        "weekly_schedule": weekly_schedule,
        "tracks_ep2": tracks_ep2,
        "tracks_ep3": tracks_ep3,
        "topic_queue": queue_items,
        "history": episodes_history,
        "rss_groups": rss_groups,
    }


def main() -> None:
    DOCS_DIR.mkdir(parents=True, exist_ok=True)
    data = build_dashboard_data()

    json_str = json.dumps(data, ensure_ascii=False, indent=2)
    (DOCS_DIR / "data.json").write_text(json_str + "\n", encoding="utf-8")
    (DOCS_DIR / "data.js").write_text(
        f"window.__DASHBOARD_DATA__ = {json_str};\n",
        encoding="utf-8",
    )
    (DOCS_DIR / ".nojekyll").write_text("", encoding="utf-8")

    s = data["summary"]
    print(
        f"Dashboard data built -> docs/data.json "
        f"(Ep2: {s['ep2_done']}/{s['ep2_total']}, "
        f"Ep3: {s['ep3_done']}/{s['ep3_total']}, "
        f"History: {s['episodes_generated']}, Queue: {s['queue_count']})"
    )


if __name__ == "__main__":
    main()
