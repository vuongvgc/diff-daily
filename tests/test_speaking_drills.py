"""Unit tests for Episode 3 Shadowing Drill & Interactive Roleplay pauses and cues."""

from __future__ import annotations

import shutil
import wave
from pathlib import Path

import pytest

from src.scriptwriter import DialogueTurn
from src.tts_engine import (
    RenderedSegment,
    _generate_speaking_cue_wav,
    _get_wav_duration_ms,
    _is_shadowing_turn,
    _resolve_effective_pause_ms,
)


def _write_dummy_wav(path: Path, duration_ms: int, sample_rate: int = 24000) -> None:
    num_frames = int(sample_rate * (duration_ms / 1000.0))
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(b"\x00\x00" * num_frames)


def test_dialogue_turn_pause_after_ms_defaults_to_none() -> None:
    turn = DialogueTurn(speaker="Andrew", lang="en", text="Could we push the release by two days?")
    assert turn.pause_after_ms is None

    shadow_turn = DialogueTurn(
        speaker="Ava",
        lang="en",
        text="Let's align on the scope before we commit.",
        pause_after_ms=3500,
    )
    assert shadow_turn.pause_after_ms == 3500


def test_resolve_effective_pause_ms_shadowing_and_roleplay(tmp_path: Path) -> None:
    short_wav = tmp_path / "short.wav"
    _write_dummy_wav(short_wav, duration_ms=1800)

    long_wav = tmp_path / "long.wav"
    _write_dummy_wav(long_wav, duration_ms=4200)

    # Normal turn -> None
    assert _resolve_effective_pause_ms(RenderedSegment(wav_path=short_wav)) is None

    # Short shadowing sentence keeps requested >= 3000ms
    seg_short = RenderedSegment(wav_path=short_wav, custom_pause_ms=3000)
    assert _resolve_effective_pause_ms(seg_short) == 3000

    # Long shadowing sentence auto-scales to ~1.15x spoken duration (4200 * 1.15 = 4830 -> 4750ms)
    seg_long = RenderedSegment(wav_path=long_wav, custom_pause_ms=3000)
    resolved_long = _resolve_effective_pause_ms(seg_long, shadowing_min_ms=3000, shadowing_max_ms=5500)
    assert resolved_long == 4750

    # Roleplay pause (6000ms) is preserved cleanly
    seg_roleplay = RenderedSegment(wav_path=short_wav, custom_pause_ms=6000)
    assert _resolve_effective_pause_ms(seg_roleplay) == 6000

    # Clamped at 10000ms max
    seg_huge = RenderedSegment(wav_path=short_wav, custom_pause_ms=25000)
    assert _resolve_effective_pause_ms(seg_huge) == 10000


@pytest.mark.skipif(not shutil.which("ffmpeg"), reason="ffmpeg not installed")
def test_generate_speaking_cue_wav(tmp_path: Path) -> None:
    cue_path = tmp_path / "cue.wav"
    _generate_speaking_cue_wav(cue_path, sample_rate=24000)
    assert cue_path.exists()
    assert cue_path.stat().st_size > 0
    dur_ms = _get_wav_duration_ms(cue_path)
    assert 200 <= dur_ms <= 500


def test_is_shadowing_turn_classification() -> None:
    assert _is_shadowing_turn(None) is False
    assert _is_shadowing_turn(1000) is False
    assert _is_shadowing_turn(3000) is True
    assert _is_shadowing_turn(4500) is True
    assert _is_shadowing_turn(6000) is False
