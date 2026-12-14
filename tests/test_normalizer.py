"""Unit tests for TTS text & pronunciation normalizer."""

from src.normalizer import normalize_for_tts
from src.tts_engine import split_embedded_english


def test_vietnamese_acronyms_and_symbols() -> None:
    raw = "**CI/CD** chạy `SQL` qua API với độ trễ 350ms và tiết kiệm 40% chi phí ($500) 🚀 [cười]"
    result = normalize_for_tts(raw, lang="vi")

    assert "C I C D" in result
    assert "S Q L" in result
    assert "A P I" in result
    assert "350 mili giây" in result
    assert "40 phần trăm" in result
    assert "500 đô la" in result
    assert "**" not in result
    assert "`" not in result
    assert "🚀" not in result
    assert "[cười]" not in result


def test_vietnamese_vs_and_arrows() -> None:
    raw = "B-Tree vs LSM-Tree -> tối ưu write throughput 10x trên SSD 24/7"
    result = normalize_for_tts(raw, lang="vi")

    assert "B Tree so với L S M Tree dẫn tới" in result
    assert "10 lần" in result
    assert "S S D" in result
    assert "24 trên 7" in result


def test_english_keeps_native_terms() -> None:
    raw = "**Let's check** the `API` latency and SQL query before merging this PR! [smiles]"
    result = normalize_for_tts(raw, lang="en")

    assert "API" in result
    assert "SQL" in result
    assert "PR" in result
    assert "**" not in result
    assert "`" not in result
    assert "[smiles]" not in result


def test_split_embedded_english_in_vietnamese_turn() -> None:
    text = 'Bạn có thể nói nhẹ nhàng là "Could we consider extracting this helper?" thay vì chê thẳng.'
    segs = split_embedded_english(text, "vi")

    assert segs == [
        ("Bạn có thể nói nhẹ nhàng là", "vi"),
        ("Could we consider extracting this helper?", "en"),
        ("thay vì chê thẳng.", "vi"),
    ]

