"""Unit tests for schedule_config.yaml, topic rotation, and history persistence."""

from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

from src.config_loader import (
    consume_topic_queue_item,
    get_next_curriculum_lesson,
    get_recent_topics,
    get_spaced_repetition_lesson,
    load_schedule_config,
    mark_lesson_completed,
    peek_topic_queue,
    pick_rotated_seed_topic,
    save_history_entry,
)


def test_schedule_config_has_all_7_days() -> None:
    cfg = load_schedule_config()
    expected_days = [
        "Monday",
        "Tuesday",
        "Wednesday",
        "Thursday",
        "Friday",
        "Saturday",
        "Sunday",
    ]
    for day in expected_days:
        assert day in cfg["days"], f"Missing {day} in schedule_config.yaml"
        assert "episode_2" in cfg["days"][day]
        assert "episode_3" in cfg["days"][day]
        assert "episode_4" in cfg["days"][day]
        assert cfg["days"][day]["episode_4"].get("seed_topics")

    assert "tech_ai" in cfg["rss_feeds"]
    assert "software_engineering" in cfg["rss_feeds"]
    assert "world_economy" in cfg["rss_feeds"]
    assert "football" in cfg["rss_feeds"]


def test_topic_rotation_avoids_recent() -> None:
    seeds = ["Topic A", "Topic B", "Topic C"]
    now = datetime(2026, 12, 14, 6, 0, tzinfo=ZoneInfo("Asia/Ho_Chi_Minh"))

    first = pick_rotated_seed_topic(seeds, now, recent_topics=[])
    second = pick_rotated_seed_topic(seeds, now, recent_topics=[first])
    assert first != second


def test_history_save_and_deduplicate(tmp_path: Path) -> None:
    hist_file = tmp_path / "history.json"
    save_history_entry("2026-12-14", 2, "Monday", "Title 1", "Topic A", history_path=hist_file)
    save_history_entry("2026-12-14", 2, "Monday", "Title 1 Updated", "Topic A", history_path=hist_file)
    save_history_entry("2026-12-21", 2, "Monday", "Title 2", "Topic B", history_path=hist_file)

    topics = get_recent_topics(episode_num=2, day_name="Monday", history_path=hist_file)
    assert topics == ["Topic A", "Topic B"]


def test_topic_queue_peek_and_consume(tmp_path: Path) -> None:
    queue_file = tmp_path / "topic_queue.yaml"
    queue_file.write_text(
        'queue:\n  - topic: "Redis Redlock"\n    notes: "Focus on fencing tokens"\n  - "Kafka Internals"\n',
        encoding="utf-8",
    )

    first = peek_topic_queue(episode_num=2, queue_path=queue_file)
    assert first is not None
    assert first["topic"] == "Redis Redlock"
    assert "fencing tokens" in first["notes"]

    assert consume_topic_queue_item("Redis Redlock", episode_num=2, queue_path=queue_file) is True
    second = peek_topic_queue(episode_num=2, queue_path=queue_file)
    assert second is not None
    assert second["topic"] == "Kafka Internals"


def test_curriculum_progression_and_spaced_repetition(tmp_path: Path) -> None:
    prog_file = tmp_path / "progress.json"

    # First Monday lesson should be sf-sys-01 with no previous lesson
    lesson1, prev1, completed1 = get_next_curriculum_lesson("Monday", 2, progress_path=prog_file)
    assert lesson1 is not None
    assert lesson1["id"] == "sf-sys-01"
    assert prev1 is None
    assert completed1 == []

    # Mark sf-sys-01 completed 21 days ago
    mark_lesson_completed("sf-sys-01", "sf-sys", "2026-11-23", lesson1["title"], 2, progress_path=prog_file)
    # Idempotent duplicate call should not duplicate
    mark_lesson_completed("sf-sys-01", "sf-sys", "2026-11-23", lesson1["title"], 2, progress_path=prog_file)

    # Next Monday lesson should be sf-sys-02 bridging from sf-sys-01
    lesson2, prev2, completed2 = get_next_curriculum_lesson("Monday", 2, progress_path=prog_file)
    assert lesson2 is not None
    assert lesson2["id"] == "sf-sys-02"
    assert prev2 is not None and prev2["lesson_id"] == "sf-sys-01"
    assert len(completed2) == 1

    # Spaced repetition on 2026-12-14 (21 days after 2026-11-23) should pick sf-sys-01
    now = datetime(2026, 12, 14, 6, 0, tzinfo=ZoneInfo("Asia/Ho_Chi_Minh"))
    review = get_spaced_repetition_lesson(now, progress_path=prog_file)
    assert review is not None
    assert review["lesson_id"] == "sf-sys-01"


def test_topic_queue_preserves_urls(tmp_path: Path) -> None:
    queue_file = tmp_path / "topic_queue.yaml"
    queue_file.write_text(
        'queue:\n'
        '  - topic: "Agentforce Deep Dive"\n'
        '    urls:\n'
        '      - "https://developer.salesforce.com/blogs/test"\n'
        '      - "https://youtu.be/dQw4w9WgXcQ"\n',
        encoding="utf-8",
    )
    item = peek_topic_queue(episode_num=2, queue_path=queue_file)
    assert item is not None
    assert len(item["urls"]) == 2
    assert item["urls"][0] == "https://developer.salesforce.com/blogs/test"


def test_youtube_id_and_html_article_extraction() -> None:
    from src.fetcher import (
        ExtractedDocument,
        _extract_article_from_html,
        extract_youtube_video_id,
        format_extracted_documents,
    )

    assert extract_youtube_video_id("https://www.youtube.com/watch?v=dQw4w9WgXcQ&t=30") == "dQw4w9WgXcQ"
    assert extract_youtube_video_id("https://youtu.be/abc123XYZ_0") == "abc123XYZ_0"
    assert extract_youtube_video_id("https://www.youtube.com/shorts/abc123XYZ_0") == "abc123XYZ_0"
    assert extract_youtube_video_id("https://blog.cloudflare.com/some-post") is None

    sample_html = """
    <html>
      <head><title>Scaling PostgreSQL to 1M QPS</title></head>
      <body>
        <nav>Home | Pricing | Login</nav>
        <article>
          <h1>Scaling PostgreSQL to 1M QPS</h1>
          <p>In production, we reduced p99 query latency from 420ms to 18ms by tuning connection pooling with PgBouncer and eliminating N+1 queries.</p>
          <p>Partitioning the events table by month also cut VACUUM overhead by 70 percent and stabilized disk IOPS during peak traffic.</p>
        </article>
      </body>
    </html>
    """
    title, body = _extract_article_from_html(sample_html, "https://example.com/pg", max_chars=2000)
    assert "Scaling PostgreSQL" in title
    assert "420ms" in body
    assert "PgBouncer" in body

    md = format_extracted_documents(
        [ExtractedDocument(url="https://example.com/pg", title=title, source_type="article", content=body)]
    )
    assert "Full Article #1" in md
    assert "https://example.com/pg" in md


def test_history_keeps_morning_and_afternoon_sessions_distinct(tmp_path: Path) -> None:
    from src.main import _resolve_session

    hist_file = tmp_path / "history.json"
    save_history_entry("2026-12-15", 1, "Tuesday", "Morning News", "AI Chips", history_path=hist_file, session="morning")
    save_history_entry("2026-12-15", 1, "Tuesday", "Afternoon News", "Cloud Outage", history_path=hist_file, session="afternoon")
    # Re-saving afternoon overwrites afternoon only, preserving morning
    save_history_entry("2026-12-15", 1, "Tuesday", "Afternoon News v2", "Cloud Outage v2", history_path=hist_file, session="afternoon")

    recent = get_recent_topics(1, day_name="Tuesday", history_path=hist_file)
    assert recent == ["AI Chips", "Cloud Outage v2"]

    assert _resolve_session("morning", datetime(2026, 12, 15, 16, 0)) == "morning"
    assert _resolve_session("afternoon", datetime(2026, 12, 15, 5, 0)) == "afternoon"
    assert _resolve_session("auto", datetime(2026, 12, 15, 5, 17)) == "morning"
    assert _resolve_session("auto", datetime(2026, 12, 15, 16, 17)) == "afternoon"


def test_episode_1_high_density_newsroom_prompt_and_config() -> None:
    from src.scriptwriter import ScriptWriter

    cfg = load_schedule_config()
    ep1_instructions = cfg["episode_1_daily"]["instructions"]
    assert "14 đến 18" in ep1_instructions
    assert "Điểm Tin Nhanh 90 Giây" in ep1_instructions

    hosts_cfg = cfg["podcast"]["hosts"]
    ep1_prompt = ScriptWriter._build_dialogue_system_prompt(1, hosts_cfg)
    ep2_prompt = ScriptWriter._build_dialogue_system_prompt(2, hosts_cfg)

    assert "ANTI-RAMBLING BLACKLIST" in ep1_prompt
    assert "TAG-TEAM BRIEFING" in ep1_prompt
    assert "Healthy Friction" not in ep1_prompt

    assert "Healthy Friction" in ep2_prompt
    assert "ANTI-RAMBLING BLACKLIST" not in ep2_prompt





