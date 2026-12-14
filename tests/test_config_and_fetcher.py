"""Unit tests for schedule_config.yaml, topic rotation, and history persistence."""

from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

from src.config_loader import (
    consume_topic_queue_item,
    get_recent_topics,
    load_schedule_config,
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

