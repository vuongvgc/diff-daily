"""Pluggable TTS engine (VieNeu-TTS Hybrid, ZeroTTS Hybrid, Gemini Multi-Speaker TTS, edge-tts) + FFmpeg post-processing."""

from __future__ import annotations

import asyncio
import gc
import inspect
import logging
import os
import re
import shutil
import subprocess
import tempfile
import time
import wave
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import edge_tts
from google import genai
from google.genai import types
from tenacity import retry, stop_after_attempt, wait_exponential

from src.normalizer import normalize_for_tts
from src.scriptwriter import EpisodeContent

logger = logging.getLogger(__name__)


@dataclass
class AudioBuildResult:
    mp3_path: Path
    duration_seconds: int
    file_size_mb: float
    engine_used: str


def _run_ffmpeg(cmd: list[str]) -> None:
    proc = subprocess.run(cmd, capture_output=True, text=True)
    if proc.returncode != 0:
        raise RuntimeError(f"FFmpeg failed ({proc.returncode}): {proc.stderr[-600:]}")


def _get_audio_duration_seconds(audio_path: Path) -> int:
    cmd = [
        "ffprobe",
        "-v",
        "error",
        "-show_entries",
        "format=duration",
        "-of",
        "default=noprint_wrappers=1:nokey=1",
        str(audio_path),
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True)
    if proc.returncode != 0:
        return 0
    try:
        return int(round(float(proc.stdout.strip())))
    except ValueError:
        return 0


def _generate_silence_wav(out_path: Path, duration_ms: int, sample_rate: int = 24000) -> None:
    duration_sec = duration_ms / 1000.0
    _run_ffmpeg(
        [
            "ffmpeg",
            "-y",
            "-f",
            "lavfi",
            "-i",
            f"anullsrc=r={sample_rate}:cl=mono",
            "-t",
            f"{duration_sec:.3f}",
            "-c:a",
            "pcm_s16le",
            str(out_path),
        ]
    )


def _generate_chapter_chime_wav(out_path: Path, sample_rate: int = 24000) -> None:
    """Synthesize a soft, warm two-note (C5 -> G5) podcast chapter-transition chime (~1.25s total)."""
    # Soft attack + exponential decay perfect fifth (C5 523.25Hz -> G5 783.99Hz) at gentle volume
    expr = (
        "0.09*min(1,t/0.015)*exp(-6.5*t)*(sin(2*PI*523.25*t)+0.22*sin(2*PI*1046.5*t))"
        "+0.08*gte(t,0.16)*min(1,(t-0.16)/0.015)*exp(-5.8*(t-0.16))*sin(2*PI*783.99*(t-0.16))"
    )
    _run_ffmpeg(
        [
            "ffmpeg",
            "-y",
            "-f",
            "lavfi",
            "-i",
            f"aevalsrc='{expr}':s={sample_rate}:d=0.65",
            "-af",
            "adelay=280:all=1,apad=pad_dur=0.32,afade=t=out:st=0.85:d=0.12",
            "-ar",
            str(sample_rate),
            "-ac",
            "1",
            "-c:a",
            "pcm_s16le",
            str(out_path),
        ]
    )


def _generate_speaking_cue_wav(out_path: Path, sample_rate: int = 24000) -> None:
    """Synthesize a soft, subtle single-note cue (~0.30s) signaling the listener's turn to speak."""
    # Gentle E5 (659.25Hz) soft marimba-like ping at low volume so it is clear while driving but never jarring
    expr = "0.075*min(1,t/0.008)*exp(-14.0*t)*(sin(2*PI*659.25*t)+0.18*sin(2*PI*1318.5*t))"
    _run_ffmpeg(
        [
            "ffmpeg",
            "-y",
            "-f",
            "lavfi",
            "-i",
            f"aevalsrc='{expr}':s={sample_rate}:d=0.22",
            "-af",
            "adelay=100:all=1,afade=t=out:st=0.26:d=0.05",
            "-ar",
            str(sample_rate),
            "-ac",
            "1",
            "-c:a",
            "pcm_s16le",
            str(out_path),
        ]
    )


def _get_wav_duration_ms(wav_path: Path) -> int:
    """Return WAV duration in milliseconds using stdlib wave header (fast, no subprocess)."""
    try:
        with wave.open(str(wav_path), "rb") as wf:
            frames = wf.getnframes()
            rate = wf.getframerate()
            if rate > 0:
                return int(round((frames / rate) * 1000))
    except Exception:
        pass
    return 0


@dataclass
class RenderedSegment:
    wav_path: Path
    pause_after: str = "turn"  # "subsegment" | "interjection" | "turn" | "thinking"
    custom_pause_ms: int | None = None


def _resolve_effective_pause_ms(
    seg: RenderedSegment,
    shadowing_min_ms: int = 3000,
    shadowing_max_ms: int = 5500,
) -> int | None:
    """Compute effective custom pause in ms; auto-scales shadowing pauses to match sentence length."""
    if seg.custom_pause_ms is None or seg.custom_pause_ms <= 0:
        return None
    raw_ms = max(500, min(10000, int(seg.custom_pause_ms)))
    if 2500 <= raw_ms < 5000:
        wav_ms = _get_wav_duration_ms(seg.wav_path)
        scaled = max(shadowing_min_ms, raw_ms, int(round(wav_ms * 1.15)))
        raw_ms = min(shadowing_max_ms, scaled)
    # Quantize to nearest 250ms so silence WAVs can be cached & reused cleanly
    return max(500, int(round(raw_ms / 250.0) * 250))


_INTERJECTION_PREFIXES = (
    "khoan",
    "ủa",
    "chưa chắc",
    "ơ",
    "đúng rồi",
    "này",
    "thôi",
    "không hẳn",
    "chờ chút",
    "ê",
    "khoan đã",
)


def _classify_turn_pause(current_text: str, next_text: str | None) -> str:
    """Choose a natural conversational pause after a dialogue turn."""
    if next_text:
        nxt_low = next_text.strip().lower()
        nxt_words = len(nxt_low.split())
        if nxt_words <= 14 and any(nxt_low.startswith(p) for p in _INTERJECTION_PREFIXES):
            return "interjection"
    cur = current_text.strip()
    if cur.endswith("?") or len(cur.split()) >= 35:
        return "thinking"
    return "turn"


def _convert_to_standard_wav(
    src_path: Path,
    dst_path: Path,
    sample_rate: int = 24000,
    tempo: float = 1.0,
) -> None:
    cmd = ["ffmpeg", "-y", "-i", str(src_path)]
    if abs(tempo - 1.0) > 0.005:
        clamped = max(0.75, min(1.35, tempo))
        cmd.extend(["-af", f"atempo={clamped:.3f}"])
    cmd.extend(["-ar", str(sample_rate), "-ac", "1", "-c:a", "pcm_s16le", str(dst_path)])
    _run_ffmpeg(cmd)


def _write_pcm_to_wav(pcm_bytes: bytes, out_path: Path, sample_rate: int = 24000) -> None:
    with wave.open(str(out_path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)  # 16-bit PCM
        wf.setframerate(sample_rate)
        wf.writeframes(pcm_bytes)


# Detects quoted or standalone English phrases (>= 3 ASCII words) embedded inside a Vietnamese turn
_EMBEDDED_EN_RE = re.compile(
    r'(["“]([A-Za-z][A-Za-z0-9\'\-,?!.: ]{8,}[A-Za-z0-9?!.])["”])'
)
_VI_DIACRITICS_RE = re.compile(r"[àáạảãâầấậẩẫăằắặẳẵèéẹẻẽêềếệểễìíịỉĩòóọỏõôồốộổỗơờớợởỡùúụủũưừứựửữỳýỵỷỹđ]", re.IGNORECASE)


def split_embedded_english(text: str, lang: str) -> list[tuple[str, str]]:
    """Split quoted English phrases (>= 3 words, no Vietnamese diacritics) out of a Vietnamese turn
    so edge-tts switches to an English voice automatically instead of mispronouncing English in Vietnamese."""
    if lang != "vi":
        return [(text, lang)]

    segments: list[tuple[str, str]] = []
    last_end = 0
    for match in _EMBEDDED_EN_RE.finditer(text):
        inner = match.group(2).strip()
        words = inner.split()
        # Only switch to English voice if it has >= 3 words and zero Vietnamese diacritics
        if len(words) >= 3 and not _VI_DIACRITICS_RE.search(inner):
            before = text[last_end : match.start()].strip()
            if before:
                segments.append((before, "vi"))
            segments.append((inner, "en"))
            last_end = match.end()

    tail = text[last_end:].strip()
    if tail:
        segments.append((tail, "vi"))

    return segments or [(text, lang)]


def _is_shadowing_turn(custom_pause_ms: int | None) -> bool:
    """Return True when a turn is a Shadowing Drill turn (2.5s..4.9s pause)."""
    return custom_pause_ms is not None and 2500 <= custom_pause_ms < 5000


class EdgeTTSRenderer:
    """Async edge-tts renderer with concurrency throttling, retry, and inline EN/VI code-switching."""

    def __init__(
        self,
        hosts_cfg: dict[str, Any],
        max_concurrency: int = 4,
        en_rate: str = "-15%",
        en_shadowing_rate: str = "-20%",
    ) -> None:
        self.voice_map = {
            "Minh": hosts_cfg["minh"]["edge_voice"],
            "Linh": hosts_cfg["linh"]["edge_voice"],
            "Andrew": hosts_cfg["andrew"]["edge_voice"],
            "Ava": hosts_cfg["ava"]["edge_voice"],
        }
        self.en_rate = en_rate
        self.en_shadowing_rate = en_shadowing_rate
        self.rate_map = {
            "Minh": "-4%",
            "Linh": "-2%",
            "Andrew": en_rate,
            "Ava": en_rate,
        }
        self.semaphore = asyncio.Semaphore(max_concurrency)

    @retry(
        reraise=True,
        stop=stop_after_attempt(4),
        wait=wait_exponential(multiplier=1.5, min=2, max=20),
    )
    async def _synthesize_one(
        self,
        text: str,
        voice: str,
        rate: str,
        raw_mp3_path: Path,
    ) -> None:
        async with self.semaphore:
            communicate = edge_tts.Communicate(text=text, voice=voice, rate=rate)
            await communicate.save(str(raw_mp3_path))

    async def render_turns(
        self,
        episode: EpisodeContent,
        work_dir: Path,
        sample_rate: int = 24000,
    ) -> list[list[RenderedSegment]]:
        """Render all sections & turns into standardized WAV files (auto-switching voice for embedded English)."""
        tasks = []
        plan: list[list[tuple[Path, Path, str, int | None]]] = []

        for s_idx, section in enumerate(episode.sections):
            sec_pairs: list[tuple[Path, Path, str, int | None]] = []
            turns = section.turns
            for t_idx, turn in enumerate(turns):
                next_text = turns[t_idx + 1].text if t_idx + 1 < len(turns) else None
                turn_pause = _classify_turn_pause(turn.text, next_text)
                turn_custom_pause = getattr(turn, "pause_after_ms", None)
                sub_segments = split_embedded_english(turn.text, turn.lang)
                cleaned_subs: list[tuple[str, str]] = []
                for seg_text, seg_lang in sub_segments:
                    ct = normalize_for_tts(seg_text, lang=seg_lang)
                    if ct:
                        cleaned_subs.append((ct, seg_lang))

                for sub_idx, (clean_text, seg_lang) in enumerate(cleaned_subs):
                    if seg_lang == "en" and turn.speaker in ("Minh", "Linh"):
                        eff_speaker = "Andrew" if turn.speaker == "Minh" else "Ava"
                    else:
                        eff_speaker = turn.speaker

                    voice = self.voice_map.get(eff_speaker, self.voice_map["Minh"])
                    if seg_lang == "en" or eff_speaker in ("Andrew", "Ava"):
                        rate = self.en_shadowing_rate if _is_shadowing_turn(turn_custom_pause) else self.en_rate
                    else:
                        rate = self.rate_map.get(eff_speaker, "+0%")
                    is_last_sub = sub_idx == len(cleaned_subs) - 1
                    pause_kind = turn_pause if is_last_sub else "subsegment"
                    seg_custom_pause = turn_custom_pause if is_last_sub else None

                    raw_mp3 = work_dir / f"s{s_idx:02d}_t{t_idx:03d}_{sub_idx:02d}.mp3"
                    std_wav = work_dir / f"s{s_idx:02d}_t{t_idx:03d}_{sub_idx:02d}.wav"
                    sec_pairs.append((raw_mp3, std_wav, pause_kind, seg_custom_pause))
                    tasks.append(self._synthesize_one(clean_text, voice, rate, raw_mp3))
            plan.append(sec_pairs)

        logger.info("[Ep %d] Rendering %d dialogue segments via edge-tts...", episode.episode_num, len(tasks))
        await asyncio.gather(*tasks)

        section_wavs: list[list[RenderedSegment]] = []
        for sec_pairs in plan:
            segs: list[RenderedSegment] = []
            for raw_mp3, std_wav, pause_kind, seg_custom_pause in sec_pairs:
                if raw_mp3.exists() and raw_mp3.stat().st_size > 0:
                    _convert_to_standard_wav(raw_mp3, std_wav, sample_rate=sample_rate)
                    segs.append(
                        RenderedSegment(
                            wav_path=std_wav,
                            pause_after=pause_kind,
                            custom_pause_ms=seg_custom_pause,
                        )
                    )
            if segs:
                section_wavs.append(segs)
        return section_wavs


class VieNeuTTSRenderer:
    """Hybrid TTS renderer: VieNeu-TTS v3 Turbo (48kHz local ONNX) for Vietnamese turns
    + edge-tts native US English (Andrew/Ava) for English turns & embedded English phrases."""

    def __init__(
        self,
        hosts_cfg: dict[str, Any],
        max_concurrency: int = 4,
        en_rate: str = "-15%",
        en_shadowing_rate: str = "-20%",
    ) -> None:
        self.vieneu_voice_map = {
            "Minh": hosts_cfg["minh"].get("vieneu_voice", "Hải Đăng"),
            "Linh": hosts_cfg["linh"].get("vieneu_voice", "Trúc Ly"),
        }
        self.edge_en_renderer = EdgeTTSRenderer(
            hosts_cfg=hosts_cfg,
            max_concurrency=max_concurrency,
            en_rate=en_rate,
            en_shadowing_rate=en_shadowing_rate,
        )

    def _render_vietnamese_batch(
        self,
        vi_jobs: list[tuple[str, str, Path]],
    ) -> None:
        """Render all Vietnamese segments sequentially using a single warm VieNeu-TTS v3turbo instance."""
        if not vi_jobs:
            return
        import numpy as np
        import soundfile as sf
        from vieneu import Vieneu

        mode = os.getenv("VIENEU_MODE", "v3turbo").strip() or "v3turbo"
        logger.info("Loading VieNeu-TTS (mode=%s) for %d Vietnamese segments...", mode, len(vi_jobs))
        tts = Vieneu(mode=mode)
        sr = int(getattr(tts, "sample_rate", 48000))
        try:
            for idx, (text, voice, raw_wav_path) in enumerate(vi_jobs, 1):
                audio = tts.infer(
                    text=text,
                    voice=voice,
                    silence_p=0.28,
                    temperature=0.85,
                )
                sf.write(str(raw_wav_path), np.asarray(audio, dtype=np.float32), sr)
                if idx % 10 == 0 or idx == len(vi_jobs):
                    logger.info("VieNeu-TTS rendered %d/%d Vietnamese segments...", idx, len(vi_jobs))
        finally:
            try:
                tts.close()
            except Exception:
                pass

    async def render_turns(
        self,
        episode: EpisodeContent,
        work_dir: Path,
        sample_rate: int = 24000,
        vi_tempo: float = 0.94,
    ) -> list[list[RenderedSegment]]:
        """Render Vietnamese segments via VieNeu-TTS and English segments via native edge-tts."""
        vi_jobs: list[tuple[str, str, Path]] = []
        en_tasks = []
        plan: list[list[tuple[Path, Path, bool, str, int | None]]] = []

        for s_idx, section in enumerate(episode.sections):
            sec_pairs: list[tuple[Path, Path, bool, str, int | None]] = []
            turns = section.turns
            for t_idx, turn in enumerate(turns):
                next_text = turns[t_idx + 1].text if t_idx + 1 < len(turns) else None
                turn_pause = _classify_turn_pause(turn.text, next_text)
                turn_custom_pause = getattr(turn, "pause_after_ms", None)
                sub_segments = split_embedded_english(turn.text, turn.lang)
                cleaned_subs: list[tuple[str, str]] = []
                for seg_text, seg_lang in sub_segments:
                    ct = normalize_for_tts(seg_text, lang=seg_lang)
                    if ct:
                        cleaned_subs.append((ct, seg_lang))

                for sub_idx, (clean_text, seg_lang) in enumerate(cleaned_subs):
                    is_english = seg_lang == "en" or turn.speaker in ("Andrew", "Ava")
                    is_last_sub = sub_idx == len(cleaned_subs) - 1
                    pause_kind = turn_pause if is_last_sub else "subsegment"
                    seg_custom_pause = turn_custom_pause if is_last_sub else None
                    std_wav = work_dir / f"vn_s{s_idx:02d}_t{t_idx:03d}_{sub_idx:02d}.wav"

                    if is_english:
                        eff_speaker = (
                            turn.speaker
                            if turn.speaker in ("Andrew", "Ava")
                            else ("Andrew" if turn.speaker == "Minh" else "Ava")
                        )
                        voice = self.edge_en_renderer.voice_map.get(eff_speaker, self.edge_en_renderer.voice_map["Andrew"])
                        rate = (
                            self.edge_en_renderer.en_shadowing_rate
                            if _is_shadowing_turn(turn_custom_pause)
                            else self.edge_en_renderer.en_rate
                        )
                        raw_en = work_dir / f"vn_s{s_idx:02d}_t{t_idx:03d}_{sub_idx:02d}_en.mp3"
                        sec_pairs.append((raw_en, std_wav, True, pause_kind, seg_custom_pause))
                        en_tasks.append(self.edge_en_renderer._synthesize_one(clean_text, voice, rate, raw_en))
                    else:
                        voice = self.vieneu_voice_map.get(turn.speaker, self.vieneu_voice_map["Minh"])
                        raw_vi = work_dir / f"vn_s{s_idx:02d}_t{t_idx:03d}_{sub_idx:02d}_vi.raw.wav"
                        sec_pairs.append((raw_vi, std_wav, False, pause_kind, seg_custom_pause))
                        vi_jobs.append((clean_text, voice, raw_vi))
            plan.append(sec_pairs)

        logger.info(
            "[Ep %d] Rendering hybrid audio: %d Vietnamese segments (VieNeu-TTS) + %d English segments (edge-tts)...",
            episode.episode_num,
            len(vi_jobs),
            len(en_tasks),
        )

        # Run English edge-tts async tasks concurrently with local VieNeu-TTS CPU thread
        coros = []
        if en_tasks:
            coros.append(asyncio.gather(*en_tasks))
        if vi_jobs:
            coros.append(asyncio.to_thread(self._render_vietnamese_batch, vi_jobs))
        if coros:
            await asyncio.gather(*coros)

        section_wavs: list[list[RenderedSegment]] = []
        for sec_pairs in plan:
            segs: list[RenderedSegment] = []
            for raw_file, std_wav, is_english, pause_kind, seg_custom_pause in sec_pairs:
                if raw_file.exists() and raw_file.stat().st_size > 0:
                    _convert_to_standard_wav(
                        raw_file,
                        std_wav,
                        sample_rate=sample_rate,
                        tempo=1.0 if is_english else vi_tempo,
                    )
                    segs.append(
                        RenderedSegment(
                            wav_path=std_wav,
                            pause_after=pause_kind,
                            custom_pause_ms=seg_custom_pause,
                        )
                    )
            if segs:
                section_wavs.append(segs)
        return section_wavs


def _call_filtered(fn: Any, *args: Any, **kwargs: Any) -> Any:
    """Invoke callable with only the non-None keyword arguments accepted by its signature."""
    try:
        params = inspect.signature(fn).parameters
        if any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values()):
            filtered = {k: v for k, v in kwargs.items() if v is not None}
        else:
            filtered = {k: v for k, v in kwargs.items() if v is not None and k in params}
    except (ValueError, TypeError):
        filtered = {k: v for k, v in kwargs.items() if v is not None}
    return fn(*args, **filtered)


class ZeroTTSRenderer:
    """Hybrid TTS renderer: ZeroTTS (48kHz fast CPU ONNX, Vietnamese + inline English code-switching)
    for Vietnamese turns + edge-tts native US English (Andrew/Ava) for English turns & quoted English phrases."""

    DEFAULT_REPO_ID = "zeroweight-ai/ZeroTTS"

    def __init__(
        self,
        hosts_cfg: dict[str, Any],
        max_concurrency: int = 4,
        en_rate: str = "-15%",
        en_shadowing_rate: str = "-20%",
    ) -> None:
        self.zerotts_voice_map = {
            "Minh": hosts_cfg["minh"].get("zerotts_voice", "quangminh"),
            "Linh": hosts_cfg["linh"].get("zerotts_voice", "maichi"),
        }
        self.edge_en_renderer = EdgeTTSRenderer(
            hosts_cfg=hosts_cfg,
            max_concurrency=max_concurrency,
            en_rate=en_rate,
            en_shadowing_rate=en_shadowing_rate,
        )

    def _render_vietnamese_batch(
        self,
        vi_jobs: list[tuple[str, str, Path]],
    ) -> None:
        """Render all Vietnamese/code-switched segments sequentially using a single warm ZeroTTS instance."""
        if not vi_jobs:
            return
        import numpy as np
        import soundfile as sf
        from zerotts import ZeroTTS

        repo_id = os.getenv("ZEROTTS_REPO_ID", self.DEFAULT_REPO_ID).strip() or self.DEFAULT_REPO_ID
        cfg_scale_raw = os.getenv("ZEROTTS_CFG_SCALE", "1.0").strip()
        try:
            cfg_scale = max(0.5, min(5.0, float(cfg_scale_raw)))
        except ValueError:
            cfg_scale = 1.0

        logger.info("Loading ZeroTTS (repo=%s) for %d Vietnamese segments...", repo_id, len(vi_jobs))
        tts = ZeroTTS.from_pretrained(repo_id)
        default_sr = int(getattr(tts, "sample_rate", 48000) or 48000)
        try:
            for idx, (text, voice, raw_wav_path) in enumerate(vi_jobs, 1):
                raw_out = _call_filtered(
                    tts.synthesize,
                    text,
                    voice=voice,
                    cfg_scale=cfg_scale,
                )
                audio = raw_out
                sr = default_sr
                if (
                    isinstance(raw_out, (tuple, list))
                    and len(raw_out) == 2
                    and isinstance(raw_out[1], (int, float))
                ):
                    audio = raw_out[0]
                    sr = int(raw_out[1])

                arr = np.asarray(audio, dtype=np.float32)
                if arr.ndim > 1:
                    arr = arr.reshape(-1)
                sf.write(str(raw_wav_path), arr, sr)
                if idx % 10 == 0 or idx == len(vi_jobs):
                    logger.info("ZeroTTS rendered %d/%d Vietnamese segments...", idx, len(vi_jobs))
        finally:
            del tts
            gc.collect()

    async def render_turns(
        self,
        episode: EpisodeContent,
        work_dir: Path,
        sample_rate: int = 24000,
        vi_tempo: float = 0.94,
    ) -> list[list[RenderedSegment]]:
        """Render Vietnamese (and inline EN code-switched) segments via ZeroTTS and pure EN via edge-tts."""
        vi_jobs: list[tuple[str, str, Path]] = []
        en_tasks = []
        plan: list[list[tuple[Path, Path, bool, str, int | None]]] = []

        for s_idx, section in enumerate(episode.sections):
            sec_pairs: list[tuple[Path, Path, bool, str, int | None]] = []
            turns = section.turns
            for t_idx, turn in enumerate(turns):
                next_text = turns[t_idx + 1].text if t_idx + 1 < len(turns) else None
                turn_pause = _classify_turn_pause(turn.text, next_text)
                turn_custom_pause = getattr(turn, "pause_after_ms", None)
                sub_segments = split_embedded_english(turn.text, turn.lang)
                cleaned_subs: list[tuple[str, str]] = []
                for seg_text, seg_lang in sub_segments:
                    ct = normalize_for_tts(seg_text, lang=seg_lang)
                    if ct:
                        cleaned_subs.append((ct, seg_lang))

                for sub_idx, (clean_text, seg_lang) in enumerate(cleaned_subs):
                    is_english = seg_lang == "en" or turn.speaker in ("Andrew", "Ava")
                    is_last_sub = sub_idx == len(cleaned_subs) - 1
                    pause_kind = turn_pause if is_last_sub else "subsegment"
                    seg_custom_pause = turn_custom_pause if is_last_sub else None
                    std_wav = work_dir / f"zt_s{s_idx:02d}_t{t_idx:03d}_{sub_idx:02d}.wav"

                    if is_english:
                        eff_speaker = (
                            turn.speaker
                            if turn.speaker in ("Andrew", "Ava")
                            else ("Andrew" if turn.speaker == "Minh" else "Ava")
                        )
                        voice = self.edge_en_renderer.voice_map.get(
                            eff_speaker, self.edge_en_renderer.voice_map["Andrew"]
                        )
                        rate = (
                            self.edge_en_renderer.en_shadowing_rate
                            if _is_shadowing_turn(turn_custom_pause)
                            else self.edge_en_renderer.en_rate
                        )
                        raw_en = work_dir / f"zt_s{s_idx:02d}_t{t_idx:03d}_{sub_idx:02d}_en.mp3"
                        sec_pairs.append((raw_en, std_wav, True, pause_kind, seg_custom_pause))
                        en_tasks.append(self.edge_en_renderer._synthesize_one(clean_text, voice, rate, raw_en))
                    else:
                        voice = self.zerotts_voice_map.get(turn.speaker, self.zerotts_voice_map["Minh"])
                        raw_vi = work_dir / f"zt_s{s_idx:02d}_t{t_idx:03d}_{sub_idx:02d}_vi.raw.wav"
                        sec_pairs.append((raw_vi, std_wav, False, pause_kind, seg_custom_pause))
                        vi_jobs.append((clean_text, voice, raw_vi))
            plan.append(sec_pairs)

        logger.info(
            "[Ep %d] Rendering hybrid audio: %d Vietnamese segments (ZeroTTS) + %d English segments (edge-tts)...",
            episode.episode_num,
            len(vi_jobs),
            len(en_tasks),
        )

        coros = []
        if en_tasks:
            coros.append(asyncio.gather(*en_tasks))
        if vi_jobs:
            coros.append(asyncio.to_thread(self._render_vietnamese_batch, vi_jobs))
        if coros:
            await asyncio.gather(*coros)

        section_wavs: list[list[RenderedSegment]] = []
        for sec_pairs in plan:
            segs: list[RenderedSegment] = []
            for raw_file, std_wav, is_english, pause_kind, seg_custom_pause in sec_pairs:
                if raw_file.exists() and raw_file.stat().st_size > 0:
                    _convert_to_standard_wav(
                        raw_file,
                        std_wav,
                        sample_rate=sample_rate,
                        tempo=1.0 if is_english else vi_tempo,
                    )
                    segs.append(
                        RenderedSegment(
                            wav_path=std_wav,
                            pause_after=pause_kind,
                            custom_pause_ms=seg_custom_pause,
                        )
                    )
            if segs:
                section_wavs.append(segs)
        return section_wavs


FALLBACK_GEMINI_TTS_MODELS = [
    "gemini-3.8-flash-tts",
    "gemini-3.8-flash-lite-tts",
]


class GeminiTTSRenderer:
    """Gemini Multi-Speaker TTS renderer with 2-model RPD rotation (20 RPD total) & 3 RPM pacing."""

    def __init__(
        self,
        hosts_cfg: dict[str, Any],
        api_key: str | None = None,
        model_name: str | None = None,
    ) -> None:
        self.api_key = api_key or os.getenv("GEMINI_API_KEY")
        if not self.api_key:
            raise ValueError("GEMINI_API_KEY is required for gemini-tts.")
        primary = model_name or os.getenv("GEMINI_TTS_MODEL", FALLBACK_GEMINI_TTS_MODELS[0])
        self.models: list[str] = [primary] + [m for m in FALLBACK_GEMINI_TTS_MODELS if m != primary]
        self.model_idx = 0
        # speechConfig is only available on the v1beta Gemini API endpoint
        self.client = genai.Client(
            api_key=self.api_key,
            http_options=types.HttpOptions(api_version="v1beta"),
        )
        self.voice_map = {
            "Minh": hosts_cfg["minh"].get("gemini_voice", "Charon"),
            "Linh": hosts_cfg["linh"].get("gemini_voice", "Aoede"),
            "Andrew": hosts_cfg["andrew"].get("gemini_voice", "Puck"),
            "Ava": hosts_cfg["ava"].get("gemini_voice", "Kore"),
        }
        # Free Tier is 3 RPM -> enforce >= 21s between request starts to avoid RPM 429
        self.min_interval_sec = float(os.getenv("GEMINI_TTS_MIN_INTERVAL_SEC", "21"))
        self._last_request_ts: float = 0.0

    @property
    def current_model(self) -> str:
        return self.models[self.model_idx]

    def _wait_for_rpm_slot(self) -> None:
        if self._last_request_ts <= 0:
            return
        elapsed = time.monotonic() - self._last_request_ts
        if elapsed < self.min_interval_sec:
            sleep_sec = self.min_interval_sec - elapsed
            logger.info("Pacing Gemini TTS (3 RPM Free Tier): waiting %.1fs...", sleep_sec)
            time.sleep(sleep_sec)

    def _synthesize_chunk(
        self,
        chunk_turns: list[tuple[str, str, str]],
        out_wav_path: Path,
        sample_rate: int = 24000,
    ) -> None:
        # Determine the 2 speakers in this chunk (Gemini multi-speaker supports 2 speakers per call)
        speakers = sorted({spk for spk, _, _ in chunk_turns})
        lang = chunk_turns[0][1]
        if len(speakers) == 1:
            partner = "Linh" if speakers[0] == "Minh" else ("Minh" if lang == "vi" else ("Ava" if speakers[0] == "Andrew" else "Andrew"))
            speakers.append(partner)

        style_hint = (
            "clear, natural, slightly slow B1-B2 English speaking pace"
            if lang == "en"
            else "warm, natural, conversational Vietnamese podcast discussion"
        )
        parts = [
            types.Part(
                text=txt,
                speech_metadata=types.SpeechMetadata(
                    speaker=spk,
                    style=style_hint,
                ),
            )
            for spk, _, txt in chunk_turns
        ]

        speaker_configs = [
            types.SpeakerVoiceConfig(
                speaker=spk,
                voice_config=types.VoiceConfig(
                    prebuilt_voice_config=types.PrebuiltVoiceConfig(
                        voice_name=self.voice_map.get(spk, "Charon")
                    )
                ),
            )
            for spk in speakers[:2]
        ]

        config = types.GenerateContentConfig(
            response_modalities=["AUDIO"],
            speech_config=types.SpeechConfig(
                multi_speaker_voice_config=types.MultiSpeakerVoiceConfig(
                    speaker_voice_configs=speaker_configs
                )
            ),
        )

        # Try current model; rotate immediately on daily RPD exhaustion or 404, retry on RPM 429
        response = None
        last_err: Exception | None = None
        for attempt in range(6):
            self._wait_for_rpm_slot()
            model_name = self.current_model
            self._last_request_ts = time.monotonic()
            try:
                response = self.client.models.generate_content(
                    model=model_name,
                    contents=[types.Content(role="user", parts=parts)],
                    config=config,
                )
                break
            except Exception as exc:
                last_err = exc
                err_str = str(exc)
                is_daily_limit = "PerDay" in err_str or "per day" in err_str.lower()
                is_not_found = "404" in err_str or "NOT_FOUND" in err_str
                is_rate_limit = "429" in err_str or "RESOURCE_EXHAUSTED" in err_str

                if (is_daily_limit or is_not_found) and self.model_idx + 1 < len(self.models):
                    self.model_idx += 1
                    self._last_request_ts = 0.0  # Fresh model has its own RPM bucket
                    logger.warning(
                        "Gemini TTS model '%s' exhausted/unavailable -> rotating to '%s'!",
                        model_name,
                        self.current_model,
                    )
                    continue

                if is_rate_limit and not is_daily_limit and attempt < 5:
                    # Wait for RPM window to clear
                    wait_sec = 22.0 + attempt * 5.0
                    logger.warning(
                        "Gemini TTS '%s' hit RPM limit (attempt %d/5). Waiting %.0fs...",
                        model_name,
                        attempt + 1,
                        wait_sec,
                    )
                    time.sleep(wait_sec)
                    self._last_request_ts = 0.0
                    continue

                # If daily limit and no more models left, or non-retryable error -> abort to edge-tts fallback
                raise

        if response is None:
            raise last_err or RuntimeError("Gemini TTS failed after retries.")

        audio_bytes = None
        for cand in response.candidates or []:
            for part in cand.content.parts or []:
                if getattr(part, "inline_data", None) and part.inline_data.data:
                    audio_bytes = part.inline_data.data
                    break
            if audio_bytes:
                break

        if not audio_bytes:
            raise RuntimeError("Gemini TTS returned no audio bytes.")

        raw_wav = out_wav_path.with_suffix(".raw.wav")
        _write_pcm_to_wav(audio_bytes, raw_wav, sample_rate=24000)
        _convert_to_standard_wav(raw_wav, out_wav_path, sample_rate=sample_rate)

    def render_sections(
        self,
        episode: EpisodeContent,
        work_dir: Path,
        sample_rate: int = 24000,
    ) -> list[list[RenderedSegment]]:
        """Group consecutive same-language turns into chunks (max ~750 words) and render."""
        section_wavs: list[list[RenderedSegment]] = []
        for s_idx, section in enumerate(episode.sections):
            chunks: list[tuple[list[tuple[str, str, str]], int | None]] = []
            current_chunk: list[tuple[str, str, str]] = []
            current_lang: str | None = None
            current_words = 0

            for turn in section.turns:
                clean_text = normalize_for_tts(turn.text, lang=turn.lang)
                if not clean_text:
                    continue
                words = len(clean_text.split())
                turn_custom_pause = getattr(turn, "pause_after_ms", None)
                if current_chunk and (turn.lang != current_lang or current_words + words > 750):
                    chunks.append((current_chunk, None))
                    current_chunk = []
                    current_words = 0
                current_chunk.append((turn.speaker, turn.lang, clean_text))
                current_lang = turn.lang
                current_words += words
                if turn_custom_pause and turn_custom_pause > 0:
                    chunks.append((current_chunk, turn_custom_pause))
                    current_chunk = []
                    current_words = 0

            if current_chunk:
                chunks.append((current_chunk, None))

            segs: list[RenderedSegment] = []
            for c_idx, (chunk, chunk_custom_pause) in enumerate(chunks):
                out_wav = work_dir / f"gem_s{s_idx:02d}_c{c_idx:02d}.wav"
                logger.info(
                    "[Ep %d] Rendering section %d chunk %d/%d via Gemini TTS...",
                    episode.episode_num,
                    s_idx + 1,
                    c_idx + 1,
                    len(chunks),
                )
                self._synthesize_chunk(chunk, out_wav, sample_rate=sample_rate)
                segs.append(
                    RenderedSegment(
                        wav_path=out_wav,
                        pause_after="turn",
                        custom_pause_ms=chunk_custom_pause,
                    )
                )
            if segs:
                section_wavs.append(segs)
        return section_wavs


async def build_episode_audio(
    episode: EpisodeContent,
    output_mp3_path: Path,
    schedule_cfg: dict[str, Any],
    engine: str | None = None,
) -> AudioBuildResult:
    """Synthesize episode audio, insert pauses, normalize loudness for car cabin, export MP3."""
    if not shutil.which("ffmpeg"):
        raise RuntimeError("ffmpeg is not installed or not in PATH.")

    podcast_cfg = schedule_cfg["podcast"]
    audio_cfg = podcast_cfg["audio"]
    hosts_cfg = podcast_cfg["hosts"]

    sample_rate = int(audio_cfg.get("sample_rate", 24000))
    bitrate = str(audio_cfg.get("bitrate", "96k"))
    vi_tempo = float(audio_cfg.get("vi_tempo", 0.94))
    en_rate = str(audio_cfg.get("en_rate", "-15%"))
    en_shadowing_rate = str(audio_cfg.get("en_shadowing_rate", "-20%"))
    turn_pause_ms = int(audio_cfg.get("turn_pause_ms", 420))
    thinking_pause_ms = int(audio_cfg.get("thinking_pause_ms", 600))
    interjection_pause_ms = int(audio_cfg.get("interjection_pause_ms", 220))
    subsegment_pause_ms = int(audio_cfg.get("subsegment_pause_ms", 140))
    section_pause_ms = int(audio_cfg.get("section_pause_ms", 1000))
    shadowing_min_pause_ms = int(audio_cfg.get("shadowing_min_pause_ms", 3000))
    shadowing_max_pause_ms = int(audio_cfg.get("shadowing_max_pause_ms", 5500))
    speaking_cue_beep = bool(audio_cfg.get("speaking_cue_beep", True))
    loudnorm_filter = str(audio_cfg.get("loudnorm_filter", "loudnorm=I=-16:TP=-1.5:LRA=7"))

    chosen_engine = (engine or os.getenv("TTS_ENGINE", "zerotts")).strip().lower()
    output_mp3_path.parent.mkdir(parents=True, exist_ok=True)

    with tempfile.TemporaryDirectory(prefix=f"croncast_ep{episode.episode_num}_") as tmp:
        work_dir = Path(tmp)
        section_wavs: list[list[RenderedSegment]] = []
        engine_used = chosen_engine

        if chosen_engine == "vieneu":
            try:
                engine_used = "vieneu (hybrid)"
                vieneu_renderer = VieNeuTTSRenderer(
                    hosts_cfg=hosts_cfg,
                    en_rate=en_rate,
                    en_shadowing_rate=en_shadowing_rate,
                )
                section_wavs = await vieneu_renderer.render_turns(
                    episode, work_dir, sample_rate=sample_rate, vi_tempo=vi_tempo
                )
            except Exception as exc:
                logger.warning(
                    "[Ep %d] VieNeu-TTS failed (%s). Falling back automatically to edge-tts!",
                    episode.episode_num,
                    exc,
                )
                engine_used = "edge (fallback)"
                edge_renderer = EdgeTTSRenderer(
                    hosts_cfg=hosts_cfg,
                    en_rate=en_rate,
                    en_shadowing_rate=en_shadowing_rate,
                )
                section_wavs = await edge_renderer.render_turns(
                    episode, work_dir, sample_rate=sample_rate
                )
        elif chosen_engine == "zerotts":
            try:
                engine_used = "zerotts (hybrid)"
                zerotts_renderer = ZeroTTSRenderer(
                    hosts_cfg=hosts_cfg,
                    en_rate=en_rate,
                    en_shadowing_rate=en_shadowing_rate,
                )
                section_wavs = await zerotts_renderer.render_turns(
                    episode, work_dir, sample_rate=sample_rate, vi_tempo=vi_tempo
                )
            except Exception as exc:
                logger.warning(
                    "[Ep %d] ZeroTTS failed (%s). Falling back automatically to edge-tts!",
                    episode.episode_num,
                    exc,
                )
                engine_used = "edge (fallback)"
                edge_renderer = EdgeTTSRenderer(
                    hosts_cfg=hosts_cfg,
                    en_rate=en_rate,
                    en_shadowing_rate=en_shadowing_rate,
                )
                section_wavs = await edge_renderer.render_turns(
                    episode, work_dir, sample_rate=sample_rate
                )
        elif chosen_engine == "gemini":
            try:
                gemini_renderer = GeminiTTSRenderer(hosts_cfg=hosts_cfg)
                section_wavs = await asyncio.to_thread(
                    gemini_renderer.render_sections,
                    episode,
                    work_dir,
                    sample_rate,
                )
            except Exception as exc:
                logger.warning(
                    "[Ep %d] Gemini TTS failed (%s). Falling back automatically to edge-tts!",
                    episode.episode_num,
                    exc,
                )
                engine_used = "edge (fallback)"
                edge_renderer = EdgeTTSRenderer(
                    hosts_cfg=hosts_cfg,
                    en_rate=en_rate,
                    en_shadowing_rate=en_shadowing_rate,
                )
                section_wavs = await edge_renderer.render_turns(
                    episode, work_dir, sample_rate=sample_rate
                )
        else:
            engine_used = "edge"
            edge_renderer = EdgeTTSRenderer(
                hosts_cfg=hosts_cfg,
                en_rate=en_rate,
                en_shadowing_rate=en_shadowing_rate,
            )
            section_wavs = await edge_renderer.render_turns(
                episode, work_dir, sample_rate=sample_rate
            )

        if not section_wavs:
            raise RuntimeError(f"[Ep {episode.episode_num}] No audio segments were generated.")

        # Generate reusable silence tracks for natural conversational pacing
        silence_map = {
            "subsegment": work_dir / "silence_subsegment.wav",
            "interjection": work_dir / "silence_interjection.wav",
            "turn": work_dir / "silence_turn.wav",
            "thinking": work_dir / "silence_thinking.wav",
        }
        _generate_silence_wav(silence_map["subsegment"], subsegment_pause_ms, sample_rate=sample_rate)
        _generate_silence_wav(silence_map["interjection"], interjection_pause_ms, sample_rate=sample_rate)
        _generate_silence_wav(silence_map["turn"], turn_pause_ms, sample_rate=sample_rate)
        _generate_silence_wav(silence_map["thinking"], thinking_pause_ms, sample_rate=sample_rate)

        section_silence = work_dir / "silence_section.wav"
        _generate_silence_wav(section_silence, section_pause_ms, sample_rate=sample_rate)

        section_transition = section_silence
        if audio_cfg.get("chapter_chime", True):
            chime_wav = work_dir / "chapter_chime.wav"
            try:
                _generate_chapter_chime_wav(chime_wav, sample_rate=sample_rate)
                if chime_wav.exists() and chime_wav.stat().st_size > 0:
                    section_transition = chime_wav
            except Exception as exc:
                logger.warning("Could not synthesize chapter chime (%s); using silence.", exc)

        speaking_cue_wav: Path | None = None
        if speaking_cue_beep:
            cue_path = work_dir / "speaking_cue.wav"
            try:
                _generate_speaking_cue_wav(cue_path, sample_rate=sample_rate)
                if cue_path.exists() and cue_path.stat().st_size > 0:
                    speaking_cue_wav = cue_path
            except Exception as exc:
                logger.warning("Could not synthesize speaking cue beep (%s); using silence only.", exc)

        custom_silence_cache: dict[int, Path] = {}

        # Build FFmpeg concat list with dynamic pauses & speaking drill silence windows
        concat_lines: list[str] = []
        for s_idx, segs in enumerate(section_wavs):
            for w_idx, seg in enumerate(segs):
                concat_lines.append(f"file '{seg.wav_path.as_posix()}'")
                eff_custom_ms = _resolve_effective_pause_ms(
                    seg,
                    shadowing_min_ms=shadowing_min_pause_ms,
                    shadowing_max_ms=shadowing_max_pause_ms,
                )
                if eff_custom_ms is not None:
                    if speaking_cue_wav is not None and eff_custom_ms >= 2500:
                        concat_lines.append(f"file '{speaking_cue_wav.as_posix()}'")
                    if eff_custom_ms not in custom_silence_cache:
                        c_wav = work_dir / f"silence_custom_{eff_custom_ms}ms.wav"
                        _generate_silence_wav(c_wav, eff_custom_ms, sample_rate=sample_rate)
                        custom_silence_cache[eff_custom_ms] = c_wav
                    concat_lines.append(f"file '{custom_silence_cache[eff_custom_ms].as_posix()}'")
                elif w_idx < len(segs) - 1:
                    pause_wav = silence_map.get(seg.pause_after, silence_map["turn"])
                    concat_lines.append(f"file '{pause_wav.as_posix()}'")
            if s_idx < len(section_wavs) - 1:
                concat_lines.append(f"file '{section_transition.as_posix()}'")

        concat_list_path = work_dir / "concat_list.txt"
        concat_list_path.write_text("\n".join(concat_lines), encoding="utf-8")

        merged_wav = work_dir / "merged.wav"
        logger.info("[Ep %d] Concatenating audio segments with FFmpeg...", episode.episode_num)
        _run_ffmpeg(
            [
                "ffmpeg",
                "-y",
                "-f",
                "concat",
                "-safe",
                "0",
                "-i",
                str(concat_list_path),
                "-c",
                "copy",
                str(merged_wav),
            ]
        )

        # Post-process: loudnorm for car cabin + export mono MP3 with ID3 tags
        logger.info("[Ep %d] Applying loudnorm & encoding MP3 (%s)...", episode.episode_num, bitrate)
        _run_ffmpeg(
            [
                "ffmpeg",
                "-y",
                "-i",
                str(merged_wav),
                "-af",
                loudnorm_filter,
                "-ac",
                "1",
                "-ar",
                str(sample_rate),
                "-c:a",
                "libmp3lame",
                "-b:a",
                bitrate,
                "-metadata",
                f"title=Tập {episode.episode_num}/{int(schedule_cfg.get('podcast', {}).get('total_episodes', 4))} - {episode.title}",
                "-metadata",
                "artist=Cron-Cast (Minh & Linh)",
                "-metadata",
                f"album=Cron-Cast {episode.date_str}",
                "-metadata",
                f"date={episode.date_str}",
                str(output_mp3_path),
            ]
        )

    duration_sec = _get_audio_duration_seconds(output_mp3_path)
    size_mb = round(output_mp3_path.stat().st_size / (1024 * 1024), 2)
    logger.info(
        "[Ep %d] Audio ready: %s (%.1f min, %.2f MB, engine=%s)",
        episode.episode_num,
        output_mp3_path.name,
        duration_sec / 60.0,
        size_mb,
        engine_used,
    )
    return AudioBuildResult(
        mp3_path=output_mp3_path,
        duration_seconds=duration_sec,
        file_size_mb=size_mb,
        engine_used=engine_used,
    )
