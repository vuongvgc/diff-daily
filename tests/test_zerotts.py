"""Unit tests for ZeroTTSRenderer hybrid engine integration."""

from __future__ import annotations

import asyncio
import shutil
import sys
import types
from pathlib import Path

import numpy as np
import pytest

from src.config_loader import load_schedule_config
from src.scriptwriter import DialogueTurn, EpisodeContent, SectionScript
from src.tts_engine import ZeroTTSRenderer, build_episode_audio


class _FakeZeroTTS:
    sample_rate = 48000
    calls: list[dict] = []

    @classmethod
    def from_pretrained(cls, repo_id: str) -> "_FakeZeroTTS":
        cls.calls.append({"loaded_repo": repo_id})
        return cls()

    def synthesize(self, text: str, voice: str | None = None, cfg_scale: float = 1.0):
        self.calls.append({"text": text, "voice": voice, "cfg_scale": cfg_scale})
        # 0.25s 440Hz sine wave at 48kHz (non-silent so ffmpeg loudnorm succeeds)
        t = np.linspace(0.0, 0.25, 12000, endpoint=False, dtype=np.float32)
        return (0.1 * np.sin(2.0 * np.pi * 440.0 * t)).astype(np.float32), 48000


def _make_sample_episode() -> EpisodeContent:
    return EpisodeContent(
        episode_num=1,
        date_str="2026-12-21",
        day_vn="Thứ Hai",
        title="Test ZeroTTS Code-Switching",
        chosen_topic="ZeroTTS Code-Switching",
        summary_bullets=["Test bullet"],
        source_markdown="# Test",
        sections=[
            SectionScript(
                chapter_title="Intro",
                rolling_summary="Intro summary",
                turns=[
                    DialogueTurn(
                        speaker="Minh",
                        lang="vi",
                        text="Hôm nay mình bàn về Event-driven architecture trên Salesforce nhé.",
                    ),
                    DialogueTurn(
                        speaker="Linh",
                        lang="vi",
                        text="Nghe hay đấy anh, nhất là phần Governor Limits trong production.",
                    ),
                ],
            )
        ],
        metadata={},
    )


def test_zerotts_voice_mapping_from_config() -> None:
    cfg = load_schedule_config()
    renderer = ZeroTTSRenderer(hosts_cfg=cfg["podcast"]["hosts"])
    assert renderer.zerotts_voice_map["Minh"] == "quangminh"
    assert renderer.zerotts_voice_map["Linh"] == "maichi"


@pytest.mark.skipif(not shutil.which("ffmpeg"), reason="ffmpeg not installed")
def test_zerotts_build_episode_audio_hybrid(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    _FakeZeroTTS.calls = []
    fake_mod = types.ModuleType("zerotts")
    fake_mod.ZeroTTS = _FakeZeroTTS  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "zerotts", fake_mod)

    cfg = load_schedule_config()
    ep = _make_sample_episode()
    out_mp3 = tmp_path / "test_zerotts.mp3"

    res = asyncio.run(
        build_episode_audio(
            episode=ep,
            output_mp3_path=out_mp3,
            schedule_cfg=cfg,
            engine="zerotts",
        )
    )

    assert res.engine_used == "zerotts (hybrid)"
    assert out_mp3.exists()
    assert out_mp3.stat().st_size > 0

    synth_calls = [c for c in _FakeZeroTTS.calls if "text" in c]
    assert len(synth_calls) == 2
    assert synth_calls[0]["voice"] == "quangminh"
    assert synth_calls[1]["voice"] == "maichi"
    assert "Event-driven architecture" in synth_calls[0]["text"]
