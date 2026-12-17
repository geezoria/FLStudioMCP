"""Real LLM & deterministic offline trajectory evaluation harness for fLMCP.

Runs 20 end-to-end producer benchmark trajectories (`TRAJECTORY_SCENARIOS`) across
all 11 compact domain routers (`fl_transport`, `fl_patterns`, `fl_channels`,
`fl_mixer`, `fl_plugins`, `fl_piano_roll`, `fl_playlist`, `fl_compose`,
`fl_audio`, `fl_flp`, `fl_project`) and all 4 discovery tools (`fl_ping`,
`fl_list_toolsets`, `fl_search_tools`, `fl_enable_toolsets`).

Two execution engines share the exact same isolated MCP server harness, compact
`list_tools()` schemas, and objective `verify(ctx)` assertions:
- `run_offline_trajectories`: deterministic multi-turn scripted trajectories via
  in-memory MCP client/server (`Client(build_app())`) in isolated temp workspaces.
- `run_live_llm_trajectories`: real LLM tool-calling loops over stdlib
  `urllib.request` supporting `"anthropic"`, `"openai"`, and `"gemini"`.

Pure standard library plus in-memory MCP client/server. Python 3.10+ compatible.
Heavy audio dependencies are never imported eagerly, and this module never prints
to stdout.
"""

from __future__ import annotations

import contextlib
import copy
import importlib.util
import json
import logging
import math
import os
import struct
import tempfile
import threading
import time
import urllib.error
import urllib.request
import wave
from collections.abc import Awaitable, Callable, Iterator
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

from . import __version__

log = logging.getLogger(__name__)

# Discovery tools and compact domain routers expected in default `FLMCP_TOOLSETS=compact`.
DISCOVERY_TOOL_NAMES: frozenset[str] = frozenset({
    "fl_ping",
    "fl_list_toolsets",
    "fl_search_tools",
    "fl_enable_toolsets",
})
COMPACT_ROUTER_NAMES: frozenset[str] = frozenset({
    "fl_transport",
    "fl_patterns",
    "fl_channels",
    "fl_mixer",
    "fl_plugins",
    "fl_piano_roll",
    "fl_playlist",
    "fl_compose",
    "fl_audio",
    "fl_flp",
    "fl_project",
})

# Environment variables isolated per scenario run and unconditionally restored on exit.
_ISOLATED_ENV_KEYS: tuple[str, ...] = (
    "FLMCP_BRIDGE_DIR",
    "FLMCP_PLUGIN_MAP_CACHE",
    "FLMCP_PATCH_STORE_DIR",
    "FLMCP_PATCH_MINE_DB",
    "FLMCP_CHECKPOINT_DIR",
    "FLMCP_SAMPLE_INDEX_DB",
    "FLMCP_MAC_REG_XML",
    "FLMCP_JOURNAL_PATH",
    "FLMCP_JOURNAL_PERSIST",
    "FLMCP_PROFILE_PATH",
    "FLMCP_TOOLSETS",
    "FLMCP_DISABLE_TOOLS",
    "FLMCP_USER_DATA_DIR",
    "FLMCP_FL_INSTALL_DIR",
    "FLMCP_FL_PRESET_DIR",
    "FLMCP_FL_BINARY",
    "FLMCP_STATE_DIR",
    "FLMCP_PERSIST_STATE",
    "FLMCP_ALLOWED_DIRS",
    "FLMCP_ALLOW_SETUP_WRITE",
)

# Default provider endpoints & models for `run_live_llm_trajectories`.
DEFAULT_PROVIDER_MODELS: dict[str, str] = {
    "anthropic": "claude-sonnet-4-20250514",
    "openai": "gpt-4o",
    "gemini": "gemini-2.5-pro",
}
_PROVIDER_API_KEY_ENVS: dict[str, tuple[str, ...]] = {
    "anthropic": ("ANTHROPIC_API_KEY",),
    "openai": ("OPENAI_API_KEY",),
    "gemini": ("GEMINI_API_KEY", "GOOGLE_API_KEY"),
}

_VALIDATION_ERROR_MARKERS: tuple[str, ...] = (
    "validationerror",
    "unknown argument(s)",
    "unknown fl_",
    "unknown tool:",
    "field required",
    "input should be",
    "expected args for fl_",
)


class TrajectoryFailure(AssertionError):
    """Raised when an objective trajectory verification check fails."""


def _check(cond: Any, message: str) -> None:
    if not cond:
        raise TrajectoryFailure(message)


def _has_audio_extra() -> bool:
    return all(importlib.util.find_spec(mod) is not None for mod in ("numpy", "scipy", "soundfile"))


@contextlib.contextmanager
def _env(**values: str | None) -> Iterator[None]:
    saved = {k: os.environ.get(k) for k in values}
    try:
        for key, val in values.items():
            if val is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = str(val)
        yield
    finally:
        for key, old in saved.items():
            if old is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = old


@contextlib.contextmanager
def _patched(obj: Any, name: str, value: Any) -> Iterator[None]:
    missing = object()
    old = getattr(obj, name, missing)
    setattr(obj, name, value)
    try:
        yield
    finally:
        if old is missing:
            delattr(obj, name)
        else:
            setattr(obj, name, old)


# ---------------------------------------------------------------------------
# Pure-stdlib synthetic fixture builders (zero heavy dependencies)
# ---------------------------------------------------------------------------


def _write_pcm16_mono_wav(path: Path, samples: list[float], *, sr: int = 22050) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    raw = bytearray()
    for s in samples:
        clamped = max(-1.0, min(1.0, float(s)))
        raw.extend(struct.pack("<h", int(round(clamped * 32767.0))))
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(bytes(raw))
    return path


def _write_pcm16_stereo_wav(
    path: Path,
    left: list[float],
    right: list[float],
    *,
    sr: int = 22050,
) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    raw = bytearray()
    for lv, rv in zip(left, right):
        raw.extend(struct.pack("<hh", int(round(max(-1.0, min(1.0, lv)) * 32767.0)),
                               int(round(max(-1.0, min(1.0, rv)) * 32767.0))))
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(2)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(bytes(raw))
    return path


def _synth_kick_wav(path: Path, *, sr: int = 22050, dur: float = 0.25) -> Path:
    n = int(sr * dur)
    samples = []
    phase = 0.0
    for i in range(n):
        t = i / sr
        freq = 52.0 + 130.0 * math.exp(-t * 32.0)
        phase += 2.0 * math.pi * freq / sr
        env = math.exp(-t * 14.0)
        samples.append(0.85 * env * math.sin(phase))
    return _write_pcm16_mono_wav(path, samples, sr=sr)


def _synth_snare_wav(path: Path, *, sr: int = 22050, dur: float = 0.2) -> Path:
    n = int(sr * dur)
    samples = []
    state = 987654321
    for i in range(n):
        t = i / sr
        state = (1103515245 * state + 12345) & 0x7FFFFFFF
        noise = (state / 0x7FFFFFFF) * 2.0 - 1.0
        tone = math.sin(2.0 * math.pi * 195.0 * t)
        env = math.exp(-t * 18.0)
        samples.append(0.75 * env * (0.45 * tone + 0.55 * noise))
    return _write_pcm16_mono_wav(path, samples, sr=sr)


def _synth_stereo_mix_wav(path: Path, *, sr: int = 22050, seconds: float = 2.0) -> Path:
    n = int(sr * seconds)
    left: list[float] = []
    right: list[float] = []
    state = 24681357
    burst_len = int(0.015 * sr)
    period = int(0.25 * sr)
    for i in range(n):
        t = i / sr
        bass = 0.34 * math.sin(2.0 * math.pi * 80.0 * t)
        vocal = 0.26 * math.sin(2.0 * math.pi * 880.0 * t)
        pad = 0.20 * math.sin(2.0 * math.pi * 330.0 * t)
        pos_in_beat = i % period
        drum = 0.0
        if pos_in_beat < burst_len:
            state = (1103515245 * state + 12345) & 0x7FFFFFFF
            noise = (state / 0x7FFFFFFF) * 2.0 - 1.0
            drum = 0.55 * math.exp(-6.0 * (pos_in_beat / max(1, burst_len))) * noise
        left.append(max(-0.95, min(0.95, bass + vocal + pad + drum)))
        right.append(max(-0.95, min(0.95, bass + vocal - pad + drum)))
    return _write_pcm16_stereo_wav(path, left, right, sr=sr)


def _synth_sibilant_vocal_and_beat(
    vocal_path: Path,
    beat_path: Path,
    *,
    sr: int = 44100,
    seconds: float = 1.5,
) -> tuple[Path, Path]:
    n = int(sr * seconds)
    vocal: list[float] = []
    beat: list[float] = []
    for i in range(n):
        t = i / sr
        v = 0.25 * math.sin(2.0 * math.pi * 240.0 * t) + 0.19 * math.sin(2.0 * math.pi * 6800.0 * t)
        b = 0.24 * math.sin(2.0 * math.pi * 110.0 * t) + 0.12 * math.sin(2.0 * math.pi * 1800.0 * t)
        vocal.append(v)
        beat.append(b)
    _write_pcm16_mono_wav(vocal_path, vocal, sr=sr)
    _write_pcm16_mono_wav(beat_path, beat, sr=sr)
    return vocal_path, beat_path


def _synth_three_section_pair(mix_path: Path, ref_path: Path, *, sr: int = 22050) -> tuple[Path, Path]:
    """Build 6-second 3-section stereo WAVs (Intro 0-2s, Verse 2-4s, Drop 4-6s)."""
    sec_n = int(sr * 2.0)
    mix_l: list[float] = []
    mix_r: list[float] = []
    ref_l: list[float] = []
    ref_r: list[float] = []
    # (mix_gain, mix_hi, ref_gain, ref_hi)
    sections = (
        (0.10, 0.03, 0.14, 0.06),  # Intro
        (0.24, 0.07, 0.30, 0.12),  # Verse
        (0.55, 0.16, 0.65, 0.26),  # Drop
    )
    for sec_idx, (mg, mhi, rg, rhi) in enumerate(sections):
        base = sec_idx * sec_n
        for j in range(sec_n):
            t = (base + j) / sr
            sub = math.sin(2.0 * math.pi * 65.0 * t)
            mid = math.sin(2.0 * math.pi * 440.0 * t)
            hi = math.sin(2.0 * math.pi * 4200.0 * t)
            side = math.sin(2.0 * math.pi * 620.0 * t)
            ml = mg * (0.55 * sub + 0.35 * mid) + mhi * hi + 0.08 * mg * side
            mr = mg * (0.55 * sub + 0.35 * mid) + mhi * hi - 0.08 * mg * side
            rl = rg * (0.50 * sub + 0.35 * mid) + rhi * hi + 0.12 * rg * side
            rr = rg * (0.50 * sub + 0.35 * mid) + rhi * hi - 0.12 * rg * side
            mix_l.append(max(-0.95, min(0.95, ml)))
            mix_r.append(max(-0.95, min(0.95, mr)))
            ref_l.append(max(-0.95, min(0.95, rl)))
            ref_r.append(max(-0.95, min(0.95, rr)))
    _write_pcm16_stereo_wav(mix_path, mix_l, mix_r, sr=sr)
    _write_pcm16_stereo_wav(ref_path, ref_l, ref_r, sr=sr)
    return mix_path, ref_path


def _write_multitrack_midi(path: Path) -> Path:
    """Write a Format-1 4-track SMF (conductor + Bass + Lead + Drums) using pure stdlib."""
    def _vlq(n: int) -> bytes:
        out = bytearray([n & 0x7F])
        n >>= 7
        while n:
            out.append((n & 0x7F) | 0x80)
            n >>= 7
        return bytes(reversed(out))

    def _trk(events: list[tuple[int, bytes]]) -> bytes:
        body = bytearray()
        for dt, ev in events:
            body += _vlq(dt) + ev
        body += b"\x00\xFF\x2F\x00"
        return b"MTrk" + struct.pack(">I", len(body)) + bytes(body)

    meta = _trk([
        (0, b"\xFF\x51\x03" + (441176).to_bytes(3, "big")),  # ~136 BPM
        (0, b"\xFF\x58\x04\x04\x02\x18\x08"),               # 4/4
        (0, b"\xFF\x06\x05Intro"),
        (1920, b"\xFF\x06\x04Drop"),
    ])
    bass = _trk([
        (0, b"\xFF\x03\x08808 Bass"),
        (0, b"\xC0\x26"),
        (0, b"\x90\x24\x6E"),
        (960, b"\x80\x24\x00"),
        (0, b"\x90\x27\x68"),
        (960, b"\x80\x27\x00"),
    ])
    lead = _trk([
        (0, b"\xFF\x03\x09Dark Lead"),
        (0, b"\xC1\x50"),
        (0, b"\x91\x48\x64"),
        (480, b"\x81\x48\x00"),
        (0, b"\x91\x4B\x66"),
        (480, b"\x81\x4B\x00"),
        (0, b"\x91\x4F\x68"),
        (960, b"\x81\x4F\x00"),
    ])
    drums = _trk([
        (0, b"\xFF\x03\x05Drums"),
        (0, b"\x99\x24\x74"),
        (240, b"\x89\x24\x00"),
        (240, b"\x99\x26\x6E"),
        (240, b"\x89\x26\x00"),
        (240, b"\x99\x2A\x58"),
        (240, b"\x89\x2A\x00"),
    ])
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(b"MThd" + struct.pack(">IHHH", 6, 1, 4, 480) + meta + bass + lead + drums)
    return path


def _make_factory_fst(root: Path, plugin: str, state: bytes, filename: str = "Default.fst") -> Path:
    from . import flp_writer

    enc = flp_writer._encode_event
    s_enc = flp_writer._encode_string
    body = (
        enc(199, b"24.2.0.4500\x00")
        + enc(28, 3)
        + enc(201, s_enc(plugin, True))
        + enc(212, bytes(52))
        + enc(203, s_enc(Path(filename).stem, True))
        + enc(155, 0)
        + enc(128, 0x2C9E3B)
        + enc(213, state)
    )
    container = (
        b"FLhd" + struct.pack("<IHHH", 6, 48, 0, 96)
        + b"FLdt" + struct.pack("<I", len(body)) + body
    )
    target = root / "Generators" / plugin / filename
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_bytes(container)
    return target


def _drill_chords_and_kicks() -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]]:
    """4-bar dark C-minor UK drill chords (Cm -> Ab -> Fm -> G), kicks, and base drum pattern."""
    chords: list[dict[str, Any]] = []
    prog = (
        (0.0, [48, 51, 55, 60]),  # Cm
        (1.0, [44, 48, 51, 56]),  # Ab
        (2.0, [41, 44, 48, 53]),  # Fm
        (3.0, [43, 47, 50, 55]),  # G
    )
    for bar, pitches in prog:
        for m in pitches:
            chords.append({"midi": m, "time_bars": bar, "duration_bars": 0.92, "velocity": 0.78})
    kicks = [
        {"midi": 36, "time_bars": 0.0, "duration_bars": 0.125, "velocity": 0.95},
        {"midi": 36, "time_bars": 0.375, "duration_bars": 0.125, "velocity": 0.90},
        {"midi": 36, "time_bars": 1.0, "duration_bars": 0.125, "velocity": 0.95},
        {"midi": 36, "time_bars": 1.625, "duration_bars": 0.125, "velocity": 0.88},
        {"midi": 36, "time_bars": 2.0, "duration_bars": 0.125, "velocity": 0.95},
        {"midi": 36, "time_bars": 2.375, "duration_bars": 0.125, "velocity": 0.90},
        {"midi": 36, "time_bars": 3.0, "duration_bars": 0.125, "velocity": 0.95},
        {"midi": 36, "time_bars": 3.75, "duration_bars": 0.125, "velocity": 0.92},
    ]
    drums = list(kicks)
    for bar in range(4):
        drums.append({"midi": 38, "time_bars": bar + 0.5, "duration_bars": 0.125, "velocity": 0.88})
        for s in (0.0, 0.1875, 0.375, 0.5, 0.6875, 0.875):
            drums.append({"midi": 42, "time_bars": bar + s, "duration_bars": 0.0625, "velocity": 0.72})
    return chords, kicks, drums


# ---------------------------------------------------------------------------
# Stateful in-memory mock bridge for live-router trajectories
# ---------------------------------------------------------------------------


class InMemoryMockBridge:
    """Clean, stateful in-memory mock of FL Studio's bridge client for offline evals."""

    def __init__(self) -> None:
        self.tempo: float = 128.0
        self.playing: bool = False
        self.recording: bool = False
        self.loop_mode: str = "pattern"
        self.position_bars: float = 0.0
        self.current_pattern: int = 1
        self.patterns: dict[int, dict[str, Any]] = {
            1: {"index": 1, "name": "Pattern 1", "color": "#5588AA", "length_steps": 16},
        }
        self.channels: list[dict[str, Any]] = [
            {
                "index": 0, "name": "Kick", "color": "#FF4444", "volume": 0.8, "volume_db": 0.0,
                "pan": 0.0, "pitch_semitones": 0.0, "pitch_cents": 0.0, "is_muted": False,
                "is_solo": False, "is_selected": True, "fx_track": 0, "type": 0,
            },
            {
                "index": 1, "name": "Serum Lead", "color": "#44AAFF", "volume": 0.78, "volume_db": -0.5,
                "pan": 0.0, "pitch_semitones": 0.0, "pitch_cents": 0.0, "is_muted": False,
                "is_solo": False, "is_selected": False, "fx_track": 2, "type": 2,
            },
        ]
        self.steps: dict[tuple[int, int], list[int]] = {}
        self.mixer_tracks: dict[int, dict[str, Any]] = {
            0: self._mk_track(0, "Master"),
            1: self._mk_track(1, "Drum Kick"),
            2: self._mk_track(2, "Lead Synth"),
            3: self._mk_track(3, "Drum Bus"),
            4: self._mk_track(4, "Vocal"),
        }
        self.playlist_tracks: dict[int, dict[str, Any]] = {
            i: {"index": i, "name": "" if i > 0 else "Track 0", "color": "#636C71",
                "is_muted": False, "is_solo": False, "height": 1.0}
            for i in range(1, 17)
        }
        self.markers: list[dict[str, Any]] = []
        self.plugin_name_by_channel: dict[int, str] = {0: "Serum", 1: "Serum"}
        self.plugin_params: list[dict[str, Any]] = [
            {"idx": 0, "name": "Master Vol", "value": 0.75, "value_string": "-3.0 dB"},
            {"idx": 1, "name": "Osc A Level", "value": 0.80, "value_string": "80%"},
            {"idx": 2, "name": "Filter 1 Cutoff", "value": 0.50, "value_string": "1.2 kHz"},
            {"idx": 3, "name": "Filter 1 Resonance", "value": 0.25, "value_string": "25%"},
            {"idx": 4, "name": "Env 1 Attack", "value": 0.10, "value_string": "5 ms"},
            {"idx": 5, "name": "Env 1 Release", "value": 0.35, "value_string": "220 ms"},
            {"idx": 6, "name": "Reverb Mix", "value": 0.15, "value_string": "15%"},
        ]
        self.calls: list[tuple[str, dict[str, Any]]] = []

    @staticmethod
    def _mk_track(index: int, name: str) -> dict[str, Any]:
        return {
            "index": index,
            "name": name,
            "volume": 0.8,
            "volume_db": 0.0,
            "pan": 0.0,
            "stereo_separation": 0.0,
            "is_muted": False,
            "is_solo": False,
            "is_armed": False,
            "color": "#636C71",
            "sends": None if index == 0 else [0],
            "slots": [],
            "slots_enabled": True,
        }

    def is_connected(self) -> bool:
        return True

    def ping(self) -> dict[str, Any]:
        return {
            "ok": True,
            "bridge_version": __version__,
            "protocol": 2,
            "api_version": 45,
            "fl_version": "26.1.7 (mock)",
            "uptime_sec": 12.0,
        }

    def call_batch(self, actions: list[tuple[str, dict[str, Any]]]) -> list[dict[str, Any]]:
        return [{"ok": True, "result": self.call(act, **params)} for act, params in actions]

    def call(self, action: str, **p: Any) -> dict[str, Any]:
        self.calls.append((action, dict(p)))

        if action == "meta.ping":
            return self.ping()
        if action == "meta.info":
            return {**self.ping(), "transport": "mock"}

        # Transport
        if action == "transport.status":
            return {
                "is_playing": self.playing,
                "is_recording": self.recording,
                "position_ticks": int(self.position_bars * 384),
                "position_bars": self.position_bars,
                "position_seconds": round(self.position_bars * (240.0 / self.tempo), 3),
                "loop_mode": self.loop_mode,
                "bpm": self.tempo,
                "quarters_per_bar": 4,
            }
        if action == "transport.setTempo":
            prev = self.tempo
            self.tempo = float(p["bpm"])
            return {"bpm": self.tempo, "previous_bpm": prev}
        if action == "transport.start":
            self.playing = not self.playing
            return {"is_playing": self.playing}
        if action == "transport.stop":
            self.playing = False
            return {"stopped": True}
        if action == "transport.setLoopMode":
            self.loop_mode = str(p.get("mode", "pattern"))
            return {"mode": self.loop_mode}
        if action == "transport.setPosition":
            self.position_bars = float(p.get("position", 0.0))
            return {"position_bars": self.position_bars}

        # Patterns
        if action == "patterns.count":
            return {"count": len(self.patterns), "last_index": max(self.patterns)}
        if action == "patterns.current":
            pat = self.patterns[self.current_pattern]
            return {"index": pat["index"], "name": pat["name"]}
        if action == "patterns.list":
            return {"patterns": [dict(self.patterns[k]) for k in sorted(self.patterns)]}
        if action == "patterns.create":
            new_idx = max(self.patterns) + 1
            name = str(p.get("name") or f"Pattern {new_idx}")
            self.patterns[new_idx] = {"index": new_idx, "name": name, "color": "#77AA66", "length_steps": 16}
            return {"index": new_idx, "name": name}
        if action == "patterns.select":
            idx = int(p["index"])
            if idx not in self.patterns:
                self.patterns[idx] = {"index": idx, "name": f"Pattern {idx}", "color": "#888888", "length_steps": 16}
            self.current_pattern = idx
            return {"selected": idx, "name": self.patterns[idx]["name"]}
        if action == "patterns.rename":
            idx = int(p["index"])
            self.patterns[idx]["name"] = str(p.get("name", ""))
            return {"index": idx, "name": self.patterns[idx]["name"]}

        # Channels
        if action == "channels.count":
            return {"count": len(self.channels)}
        if action == "channels.all":
            return {"channels": [dict(c) for c in self.channels]}
        if action == "channels.info":
            return dict(self.channels[int(p["index"])])
        if action == "channels.selected":
            sel = next((c for c in self.channels if c["is_selected"]), self.channels[0])
            return {"channel": dict(sel)}
        if action == "channels.select":
            idx = int(p["index"])
            for c in self.channels:
                c["is_selected"] = c["index"] == idx
            return {"selected": idx, "name": self.channels[idx]["name"]}
        if action == "channels.routeToMixer":
            idx = int(p["index"])
            tr = int(p["mixer_track"])
            self.channels[idx]["fx_track"] = tr
            return {"index": idx, "mixer_track": tr}
        if action == "channels.setStepSequence":
            idx = int(p["index"])
            pat = int(p.get("pattern") or self.current_pattern)
            seq = [1 if v else 0 for v in (p.get("steps") or [])]
            self.steps[(pat, idx)] = seq
            return {"written": len(seq), "pattern": pat}
        if action == "channels.getStepSequence":
            idx = int(p["index"])
            pat = int(p.get("pattern") or self.current_pattern)
            seq = list(self.steps.get((pat, idx), [0] * 16))
            return {"steps": seq, "length": len(seq), "pattern": pat}

        # Mixer
        if action == "mixer.count":
            return {"count": len(self.mixer_tracks) + 1, "insert_count": len(self.mixer_tracks) - 1}
        if action == "mixer.allTracks":
            return {"tracks": [dict(self.mixer_tracks[k]) for k in sorted(self.mixer_tracks)]}
        if action == "mixer.trackInfo":
            tr = int(p["track"])
            info = dict(self.mixer_tracks[tr])
            info["fx_slots"] = []
            return info
        if action == "mixer.mute":
            tr = int(p["track"])
            muted = p.get("muted")
            cur = self.mixer_tracks[tr]["is_muted"]
            self.mixer_tracks[tr]["is_muted"] = (not cur) if muted is None else bool(muted)
            return dict(self.mixer_tracks[tr])
        if action == "mixer.solo":
            tr = int(p["track"])
            solo = p.get("solo")
            cur = self.mixer_tracks[tr]["is_solo"]
            self.mixer_tracks[tr]["is_solo"] = (not cur) if solo is None else bool(solo)
            return dict(self.mixer_tracks[tr])
        if action == "mixer.setName":
            tr = int(p["track"])
            self.mixer_tracks[tr]["name"] = str(p.get("name", ""))
            return dict(self.mixer_tracks[tr])
        if action == "mixer.setColor":
            tr = int(p["track"])
            self.mixer_tracks[tr]["color"] = str(p.get("color", "#636C71"))
            return dict(self.mixer_tracks[tr])
        if action == "mixer.fxSlots":
            return {"slot_count": 10, "slots": [], "slots_enabled": True}
        if action == "mixer.getEQ":
            return {"bands": [], "band_count": 3}

        # Plugins
        if action == "plugins.isValid":
            idx = int(p["index"])
            return {"valid": idx in self.plugin_name_by_channel}
        if action == "plugins.name":
            idx = int(p["index"])
            return {"name": self.plugin_name_by_channel.get(idx, "Serum")}
        if action == "plugins.paramCount":
            return {"count": len(self.plugin_params)}
        if action == "plugins.params":
            off = int(p.get("offset", 0))
            lim = int(p.get("limit", 128))
            return {"total": len(self.plugin_params), "params": [dict(r) for r in self.plugin_params[off : off + lim]]}
        if action == "plugins.findParam":
            needle = str(p.get("name_contains") or "").lower()
            hits = [
                {"idx": r["idx"], "name": r["name"], "value": r["value"]}
                for r in self.plugin_params
                if needle in r["name"].lower()
            ]
            return {"matches": hits}
        if action == "plugins.getParam":
            row = self.plugin_params[int(p["param"])]
            return {"value": row["value"], "value_string": row["value_string"]}
        if action == "plugins.setParam":
            pid = int(p["param"])
            val = float(p["value"])
            self.plugin_params[pid]["value"] = val
            self.plugin_params[pid]["value_string"] = f"{val * 100:.0f}%"
            return {"value": val, "value_string": self.plugin_params[pid]["value_string"]}
        if action == "plugins.listMixerTrack":
            return {"slots": []}

        # Playlist
        if action == "playlist.trackCount":
            return {"count": len(self.playlist_tracks)}
        if action == "playlist.trackInfo":
            tr = int(p["track"])
            return dict(self.playlist_tracks[tr])
        if action == "playlist.allTracks":
            include_empty = bool(p.get("include_empty", False))
            tracks = [
                dict(t) for _, t in sorted(self.playlist_tracks.items())
                if include_empty or t["name"]
            ]
            return {"tracks": tracks}
        if action == "playlist.setTrackName":
            tr = int(p["track"])
            self.playlist_tracks[tr]["name"] = str(p.get("name", ""))
            return dict(self.playlist_tracks[tr])
        if action == "playlist.setTrackColor":
            tr = int(p["track"])
            self.playlist_tracks[tr]["color"] = str(p.get("color", "#636C71"))
            return dict(self.playlist_tracks[tr])
        if action == "playlist.muteTrack":
            tr = int(p["track"])
            muted = p.get("muted")
            cur = self.playlist_tracks[tr]["is_muted"]
            self.playlist_tracks[tr]["is_muted"] = (not cur) if muted is None else bool(muted)
            return dict(self.playlist_tracks[tr])
        if action == "playlist.addMarker":
            pos_bars = float(p.get("position_bars", 0.0))
            name = str(p.get("name", ""))
            self.markers.append({"index": len(self.markers), "name": name, "position_bars": pos_bars})
            return {"ok": True, "position_bars": pos_bars, "position_ticks": int(round(pos_bars * 384)), "name": name}
        if action == "playlist.listMarkers":
            return {"ok": True, "markers": [{"index": m["index"], "name": m["name"]} for m in self.markers]}

        # Project
        if action == "project.changedFlag":
            return {"ok": True, "changed": False, "flag": 0}
        if action == "project.metadata":
            return {
                "version": 45, "tempo": self.tempo, "ppq": 96,
                "channel_count": len(self.channels), "mixer_tracks": len(self.mixer_tracks),
                "pattern_count": len(self.patterns), "selected_pattern": self.current_pattern,
                "is_playing": self.playing, "is_recording": self.recording,
                "loop_mode": self.loop_mode, "has_unsaved_changes": False,
            }
        if action == "project.version":
            return {"version_int": 45, "version": "26.1.7"}
        if action == "project.saveUndo":
            return {"ok": True}

        return {"ok": True, "action": action, **p}


def _patch_mock_bridge(stack: contextlib.ExitStack, bridge: InMemoryMockBridge) -> None:
    from . import bridge_client
    from .tools import (
        arrangement,
        automation,
        channels,
        generators,
        meta,
        mixer,
        patterns,
        playlist,
        plugins,
        project,
        transport,
        ui,
    )

    getter = lambda: bridge  # noqa: E731
    for mod in (
        bridge_client, meta, transport, patterns, channels, mixer,
        plugins, playlist, arrangement, automation, project, ui, generators,
    ):
        if hasattr(mod, "get_client"):
            stack.enter_context(_patched(mod, "get_client", getter))


# ---------------------------------------------------------------------------
# Trajectory context & scenario abstraction
# ---------------------------------------------------------------------------


def _extract_result_text(res: Any) -> str:
    parts: list[str] = []
    for block in getattr(res, "content", None) or ():
        txt = getattr(block, "text", None)
        if isinstance(txt, str) and txt:
            parts.append(txt)
    return "\n".join(parts)


def _extract_result_payload(res: Any) -> Any:
    structured = getattr(res, "structured_content", None)
    if structured is not None:
        return structured
    txt = _extract_result_text(res)
    if txt.strip():
        try:
            return json.loads(txt)
        except ValueError:
            return txt
    return {}


def _is_validation_error_text(text: str) -> bool:
    low = text.casefold()
    return any(marker in low for marker in _VALIDATION_ERROR_MARKERS)


@dataclass
class TrajectoryContext:
    """Mutable per-scenario execution context and tool-call recorder."""

    scenario_id: str
    tmp: Path
    client: Any = None
    tools: list[Any] = field(default_factory=list)
    schema_chars: int = 0
    mock_bridge: InMemoryMockBridge | None = None
    state: dict[str, Any] = field(default_factory=dict)
    calls: list[dict[str, Any]] = field(default_factory=list)
    turns: int = 0
    prompt_chars: int = 0

    def next_turn(self) -> int:
        self.turns += 1
        return self.turns

    async def call(
        self,
        tool_name: str,
        arguments: dict[str, Any] | None = None,
        *,
        expected_error: bool = False,
        new_turn: bool = True,
    ) -> tuple[Any, Any]:
        if new_turn:
            self.next_turn()
        args = dict(arguments) if isinstance(arguments, dict) else {}
        t0 = time.perf_counter()
        res = await self.client.call_tool(tool_name, args)
        dur_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        is_error = bool(getattr(res, "is_error", False))
        text = _extract_result_text(res)
        payload = _extract_result_payload(res)
        content_types = [str(getattr(b, "type", "")) for b in (getattr(res, "content", None) or ())]
        is_val_err = is_error and _is_validation_error_text(text)
        self.calls.append({
            "turn": self.turns,
            "tool": tool_name,
            "arguments": args,
            "is_error": is_error,
            "is_validation_error": is_val_err,
            "expected_error": expected_error,
            "payload": payload,
            "text": text,
            "content_types": content_types,
            "duration_ms": dur_ms,
        })
        return res, payload

    def find_calls(self, tool_name: str, action: str | None = None) -> list[dict[str, Any]]:
        out = []
        for c in self.calls:
            if c["tool"] != tool_name:
                continue
            if action is not None:
                act = (c["arguments"] or {}).get("action")
                if str(act or "").strip().lower() != action.lower():
                    continue
            out.append(c)
        return out


@dataclass(frozen=True)
class TrajectoryScenario:
    """One end-to-end producer benchmark trajectory."""

    id: str
    category: str
    title: str
    prompt: Callable[[TrajectoryContext], str]
    offline_script: Callable[[TrajectoryContext], Awaitable[None]]
    verify: Callable[[TrajectoryContext], dict[str, Any]]
    setup: Callable[[TrajectoryContext], None] | None = None
    use_mock_bridge: bool = False
    env_overrides: Callable[[Path], dict[str, str | None]] | None = None
    extra_patches: Callable[[TrajectoryContext, contextlib.ExitStack], None] | None = None


# ---------------------------------------------------------------------------
# 20 End-to-End Producer Benchmark Trajectories
# ---------------------------------------------------------------------------


# 1. discovery.search_and_schema_grounding
async def _off_01_discovery(ctx: TrajectoryContext) -> None:
    await ctx.call("fl_ping", {})
    await ctx.call("fl_list_toolsets", {})
    _, hits_chord = await ctx.call("fl_search_tools", {"query": "chord_notes"})
    await ctx.call("fl_search_tools", {"query": "inspect_flp"})
    row = next(r for r in hits_chord["tools"] if r["name"] == "gen_chord_notes")
    ctx.state["grounded_row"] = row
    await ctx.call(row["router"], {"action": row["router_action"], "args": {"root": "C4", "quality": "min7"}})


def _ver_01_discovery(ctx: TrajectoryContext) -> dict[str, Any]:
    pings = [c for c in ctx.find_calls("fl_ping") if not c["is_error"]]
    _check(pings and "capabilities" in pings[0]["payload"], "fl_ping failed or missing capabilities")
    lists = [c for c in ctx.find_calls("fl_list_toolsets") if not c["is_error"]]
    _check(lists and lists[0]["payload"].get("enabled_tool_count") == 15, f"expected 15 compact tools: {lists}")
    searches = [c for c in ctx.find_calls("fl_search_tools") if not c["is_error"]]
    _check(len(searches) >= 1, "fl_search_tools not called")
    all_rows = [r for s in searches for r in (s["payload"].get("tools") or [])]
    chord_row = next((r for r in all_rows if r.get("name") == "gen_chord_notes"), None)
    _check(
        chord_row is not None
        and chord_row.get("router") == "fl_compose"
        and chord_row.get("router_action") == "chord_notes"
        and isinstance(chord_row.get("args"), dict)
        and "root" in (chord_row["args"].get("optional") or {}),
        f"chord_notes schema grounding mismatch: {chord_row}",
    )
    compose_calls = [c for c in ctx.find_calls("fl_compose", "chord_notes") if not c["is_error"]]
    _check(compose_calls, "grounded fl_compose(action='chord_notes') was not executed")
    midi_notes = compose_calls[-1]["payload"].get("midi_notes") or compose_calls[-1]["payload"].get("notes")
    _check(midi_notes == [60, 63, 67, 70], f"unexpected Cm7 notes: {compose_calls[-1]['payload']}")
    return {"grounded_router": "fl_compose", "midi_notes": midi_notes}


# 2. compose.dark_uk_drill_progression_and_808
def _setup_02_drill(ctx: TrajectoryContext) -> None:
    chords, kicks, drums = _drill_chords_and_kicks()
    ctx.state["chords"] = chords
    ctx.state["kicks"] = kicks
    ctx.state["drums"] = drums


async def _off_02_drill(ctx: TrajectoryContext) -> None:
    await ctx.call("fl_compose", {
        "action": "analyze_musical_context",
        "args": {"notes": ctx.state["chords"], "bars": 4},
    })
    await ctx.call("fl_compose", {
        "action": "compose_companion",
        "args": {
            "role": "bass_locked",
            "source_notes": ctx.state["chords"],
            "kick_notes": ctx.state["kicks"],
            "bars": 4,
            "include_slides": True,
            "dry_run": True,
        },
    })
    await ctx.call("fl_compose", {
        "action": "compose_companion",
        "args": {
            "role": "countermelody",
            "source_notes": ctx.state["chords"],
            "bars": 4,
            "density": 0.65,
            "dry_run": True,
        },
    })
    await ctx.call("fl_compose", {
        "action": "compose_companion",
        "args": {
            "role": "drum_variation",
            "source_notes": ctx.state["drums"],
            "bars": 4,
            "dry_run": True,
        },
    })


def _ver_02_drill(ctx: TrajectoryContext) -> dict[str, Any]:
    an = [c for c in ctx.find_calls("fl_compose", "analyze_musical_context") if not c["is_error"]]
    _check(an and an[-1]["payload"].get("key"), f"musical context analysis missing: {an}")
    comps = [c for c in ctx.find_calls("fl_compose", "compose_companion") if not c["is_error"]]
    by_role = {(c["arguments"].get("args") or {}).get("role"): c["payload"] for c in comps}
    for role in ("bass_locked", "countermelody", "drum_variation"):
        _check(role in by_role and len(by_role[role].get("notes") or []) > 0, f"missing notes for role {role}")
    slides = [n for n in by_role["bass_locked"]["notes"] if n.get("slide")]
    _check(len(slides) >= 1, "expected at least one FL native 808 slide note")
    return {
        "key": an[-1]["payload"]["key"],
        "bass_notes": len(by_role["bass_locked"]["notes"]),
        "slides": len(slides),
        "countermelody_notes": len(by_role["countermelody"]["notes"]),
        "drum_variation_notes": len(by_role["drum_variation"]["notes"]),
    }


# 3. flp.compile_zero_silence_beat
def _env_03_zero_silence(tmp: Path) -> dict[str, str | None]:
    return {"FLMCP_FL_PRESET_DIR": str(tmp / "factory_presets")}


def _setup_03_zero_silence(ctx: TrajectoryContext) -> None:
    from . import factory_patches

    samples_dir = ctx.tmp / "samples"
    kick_wav = _synth_kick_wav(samples_dir / "kick.wav")
    snare_wav = _synth_snare_wav(samples_dir / "snare.wav")
    preset_root = ctx.tmp / "factory_presets"
    _make_factory_fst(preset_root, "3x Osc", b"\x3A\x01\x02\x03" * 16)
    factory_patches.clear_cache()
    ctx.state["samples_dir"] = samples_dir
    ctx.state["kick_wav"] = kick_wav
    ctx.state["snare_wav"] = snare_wav
    ctx.state["out_flp"] = ctx.tmp / "zero_silence_beat.flp"


async def _off_03_zero_silence(ctx: TrajectoryContext) -> None:
    out_flp = str(ctx.state["out_flp"])
    await ctx.call("fl_flp", {
        "action": "flp_build",
        "args": {
            "output_path": out_flp,
            "tempo": 142.0,
            "title": "Zero Silence Beat",
            "channels": [
                {"name": "Kick", "kind": "sampler", "sample_path": str(ctx.state["kick_wav"]), "mixer_track": 1},
                {"name": "Snare", "kind": "sampler", "sample_path": str(ctx.state["snare_wav"]), "mixer_track": 2},
                {"name": "Lead", "kind": "generator", "plugin": "3x Osc", "mixer_track": 3},
            ],
            "patterns": [
                {
                    "index": 1,
                    "name": "Main Beat",
                    "notes": [
                        {"channel": 0, "midi": 60, "start_bar": 0.0, "length_bars": 0.25, "velocity": 0.95},
                        {"channel": 1, "midi": 60, "start_bar": 0.5, "length_bars": 0.25, "velocity": 0.88},
                        {"channel": 2, "midi": 60, "start_bar": 0.0, "length_bars": 0.5, "velocity": 0.82},
                        {"channel": 2, "midi": 63, "start_bar": 0.5, "length_bars": 0.5, "velocity": 0.82},
                    ],
                }
            ],
            "sections": [{"name": "Drop", "bars": 4, "patterns": [1]}],
            "auto_graft_factory": True,
            "dry_run": False,
        },
    })
    await ctx.call("fl_flp", {"action": "inspect_flp", "args": {"path": out_flp}})
    await ctx.call("fl_flp", {
        "action": "audit_flp",
        "args": {"path": out_flp, "search_dirs": [str(ctx.state["samples_dir"])]},
    })


def _ver_03_zero_silence(ctx: TrajectoryContext) -> dict[str, Any]:
    out_flp: Path = ctx.state["out_flp"]
    _check(out_flp.is_file(), f"compiled .flp missing: {out_flp}")
    builds = [c for c in ctx.find_calls("fl_flp", "flp_build") if not c["is_error"]]
    _check(builds and builds[-1]["payload"].get("ok") is True, "flp_build did not succeed")
    warnings = builds[-1]["payload"].get("warnings") or []
    _check(not any("ev 213" in str(w) for w in warnings), f"silent generator warning occurred: {warnings}")
    insps = [c for c in ctx.find_calls("fl_flp", "inspect_flp") if not c["is_error"]]
    _check(insps and abs(float(insps[-1]["payload"].get("tempo", 0)) - 142.0) < 0.1, "inspect tempo mismatch")
    _check(len(insps[-1]["payload"].get("channels") or []) >= 3, "expected >= 3 channels")
    audits = [c for c in ctx.find_calls("fl_flp", "audit_flp") if not c["is_error"]]
    _check(audits and audits[-1]["payload"].get("ok") is True, "audit_flp failed")
    _check(len(audits[-1]["payload"].get("missing_samples") or []) == 0, f"missing samples: {audits[-1]['payload']}")
    return {"channels": len(insps[-1]["payload"]["channels"]), "missing_samples": 0}


# 4. flp.linked_filter_sweep_automation
def _setup_04_linked_auto(ctx: TrajectoryContext) -> None:
    from . import flp_builder

    proj = ctx.tmp / "filter_sweep.flp"
    flp_builder.build_flp(
        proj,
        tempo=130.0,
        title="Filter Sweep Base",
        channels=[{"name": "Lead", "kind": "generator", "plugin": "3x Osc", "mixer_track": 2}],
        patterns=[{
            "index": 1,
            "name": "Lead Riff",
            "notes": [{"channel": 0, "midi": 64, "start_bar": 0.0, "length_bars": 0.5, "velocity": 0.85}],
        }],
        placements=[{"pattern": 1, "track": 1, "start_bar": 1.0, "length_bars": 4.0}],
        dry_run=False,
    )
    ctx.state["proj"] = proj
    ctx.state["cow_out"] = ctx.tmp / "filter_sweep_cow.flp"


async def _off_04_linked_auto(ctx: TrajectoryContext) -> None:
    proj = str(ctx.state["proj"])
    points = [
        {"bar": 0.0, "value": 0.15, "mode": "single_curve"},
        {"bar": 4.0, "value": 0.95, "tension": -0.25, "mode": "smooth"},
    ]
    await ctx.call("fl_flp", {
        "action": "flp_add_automation",
        "args": {
            "source_path": proj,
            "output_path": str(ctx.state["cow_out"]),
            "name": "Filter Sweep",
            "points": points,
            "start_bar": 1.0,
            "track": 2,
            "target": {"kind": "mixer_volume", "track": 2},
            "formula": "1-Input",
            "dry_run": False,
        },
    })
    _, tx = await ctx.call("fl_flp", {"action": "tx_begin", "args": {"project_path": proj, "label": "inverted filter sweep"}})
    tx_id = tx["tx_id"]
    await ctx.call("fl_flp", {
        "action": "tx_queue",
        "args": {
            "tx_id": tx_id,
            "op": "add_automation_clip",
            "payload": {
                "name": "Filter Sweep",
                "points": points,
                "start_bar": 1.0,
                "track": 2,
                "target": {"kind": "mixer_volume", "track": 2},
                "formula": "1-Input",
            },
        },
    })
    await ctx.call("fl_flp", {"action": "tx_commit", "args": {"tx_id": tx_id}})
    await ctx.call("fl_flp", {"action": "inspect_flp", "args": {"path": proj}})
    await ctx.call("fl_flp", {
        "action": "version_diff",
        "args": {"project_path": proj, "version_a": "v0001", "version_b": "v0002"},
    })


def _ver_04_linked_auto(ctx: TrajectoryContext) -> dict[str, Any]:
    from . import flp_automation

    proj: Path = ctx.state["proj"]
    raw = proj.read_bytes()
    pos = raw.index(b"FLdt")
    size = struct.unpack_from("<I", raw, pos + 4)[0]
    body = raw[pos + 8 : pos + 8 + size]
    links = flp_automation.decode_automation_links(body)
    _check(len(links) >= 1, f"expected >= 1 ev 227/230 link, got {links}")
    _check(links[0].get("formula") == "1-Input", f"expected inverted formula '1-Input', got {links[0]}")
    insps = [c for c in ctx.find_calls("fl_flp", "inspect_flp") if not c["is_error"]]
    _check(insps and any(ch.get("name") == "Filter Sweep" for ch in insps[-1]["payload"].get("channels") or []),
           "inspect_flp did not report Filter Sweep channel")
    vdiffs = [c for c in ctx.find_calls("fl_flp", "version_diff") if not c["is_error"]]
    _check(vdiffs, "version_diff was not called")
    added_links = (vdiffs[-1]["payload"].get("automation_links") or {}).get("added") or []
    _check(any(lk.get("formula") == "1-Input" for lk in added_links), f"version_diff missed inverted link: {added_links}")
    return {"links": len(links), "formula": links[0]["formula"]}


# 5. flp.bus_routing_and_sidechain
def _setup_05_routing(ctx: TrajectoryContext) -> None:
    from . import flp_builder

    proj = ctx.tmp / "bus_routing.flp"
    flp_builder.build_flp(
        proj,
        tempo=140.0,
        title="Bus Routing Base",
        channels=[
            {"name": "Kick", "kind": "sampler", "mixer_track": 1},
            {"name": "808", "kind": "sampler", "mixer_track": 2},
            {"name": "Lead", "kind": "generator", "plugin": "3x Osc", "mixer_track": 3},
        ],
        dry_run=False,
    )
    ctx.state["proj"] = proj


async def _off_05_routing(ctx: TrajectoryContext) -> None:
    proj = str(ctx.state["proj"])
    _, tx = await ctx.call("fl_flp", {"action": "tx_begin", "args": {"project_path": proj, "label": "bus and sidechain"}})
    tx_id = tx["tx_id"]
    await ctx.call("fl_flp", {
        "action": "tx_queue",
        "args": {
            "tx_id": tx_id,
            "op": "set_mixer_routing",
            "payload": {
                "routes": [
                    {"src": 1, "dst": 0, "enabled": False},
                    {"src": 1, "dst": 5, "enabled": True, "level": 0.8},
                    {"src": 1, "dst": 2, "sidechain": True},
                    {"src": 5, "dst": 0, "enabled": True, "level": 0.8},
                ]
            },
        },
    })
    await ctx.call("fl_flp", {"action": "tx_preview", "args": {"tx_id": tx_id}})
    await ctx.call("fl_flp", {"action": "tx_commit", "args": {"tx_id": tx_id}})
    await ctx.call("fl_flp", {"action": "versions", "args": {"project_path": proj}})


def _ver_05_routing(ctx: TrajectoryContext) -> dict[str, Any]:
    from . import flp_routing

    proj: Path = ctx.state["proj"]
    raw = proj.read_bytes()
    pos = raw.index(b"FLdt")
    size = struct.unpack_from("<I", raw, pos + 4)[0]
    graph = flp_routing.decode_mixer_routing(raw[pos + 8 : pos + 8 + size])
    by_pair = {(r["src"], r["dst"]): r for r in graph["routes"]}
    _check((1, 5) in by_pair and by_pair[(1, 5)]["enabled"] is True, f"bus route 1->5 missing: {by_pair}")
    _check(
        (1, 2) in by_pair and by_pair[(1, 2)]["sidechain"] is True and by_pair[(1, 2)]["level"] == 0.0,
        f"silent 0.0 sidechain 1->2 missing: {by_pair}",
    )
    _check((1, 0) not in by_pair, "direct route 1->0 should be disabled")
    vers = [c for c in ctx.find_calls("fl_flp", "versions") if not c["is_error"]]
    _check(vers and len(vers[-1]["payload"].get("versions") or []) >= 2, f"expected >= 2 versions: {vers}")
    return {"routes": len(by_pair), "versions": len(vers[-1]["payload"]["versions"])}


# 6. flp.odd_meter_7_8_and_surgical_edit
def _setup_06_odd_meter(ctx: TrajectoryContext) -> None:
    ctx.state["proj"] = ctx.tmp / "odd_7_8.flp"


async def _off_06_odd_meter(ctx: TrajectoryContext) -> None:
    proj = str(ctx.state["proj"])
    await ctx.call("fl_flp", {
        "action": "flp_build",
        "args": {
            "output_path": proj,
            "tempo": 122.0,
            "time_sig_num": 7,
            "time_sig_den": 8,
            "channels": [{"name": "Synth", "kind": "generator", "plugin": "3x Osc", "mixer_track": 1}],
            "patterns": [{
                "index": 1,
                "name": "OddRiff",
                "notes": [{
                    "channel": 0, "midi": 62, "start_bar": 0.0, "length_bars": 0.5,
                    "velocity": 0.85, "fine_pitch": 135, "release": 90, "mod_x": 180, "mod_y": 96, "group": 3,
                }],
            }],
            "placements": [{"pattern": 1, "track": 1, "start_bar": 1.0, "length_bars": 4.0}],
            "dry_run": False,
        },
    })
    _, tx = await ctx.call("fl_flp", {
        "action": "tx_begin",
        "args": {"project_path": proj, "label": "duplicate and transpose", "beats_per_bar": 3.5},
    })
    tx_id = tx["tx_id"]
    await ctx.call("fl_flp", {
        "action": "tx_queue",
        "args": {"tx_id": tx_id, "op": "duplicate_section", "payload": {"start_bar": 1.0, "end_bar": 5.0, "dest_bar": 5.0}},
    })
    await ctx.call("fl_flp", {
        "action": "tx_queue",
        "args": {"tx_id": tx_id, "op": "transpose_pattern", "payload": {"pattern": 1, "semitones": 3}},
    })
    await ctx.call("fl_flp", {"action": "tx_preview", "args": {"tx_id": tx_id}})
    await ctx.call("fl_flp", {"action": "tx_commit", "args": {"tx_id": tx_id}})
    await ctx.call("fl_flp", {
        "action": "version_diff",
        "args": {"project_path": proj, "version_a": "v0001", "version_b": "v0002"},
    })
    await ctx.call("fl_flp", {
        "action": "version_rollback",
        "args": {"project_path": proj, "version_id": "v0001"},
    })


def _ver_06_odd_meter(ctx: TrajectoryContext) -> dict[str, Any]:
    from . import flp_parser, flp_writer

    proj: Path = ctx.state["proj"]
    _check(proj.is_file(), "7/8 project file missing")
    insp = flp_parser.inspect_flp(proj)
    _check(insp.get("time_signature") == {"numerator": 7, "denominator": 8}, f"wrong time sig: {insp.get('time_signature')}")
    raw = proj.read_bytes()
    pos = raw.index(b"FLdt")
    size = struct.unpack_from("<I", raw, pos + 4)[0]
    payloads = flp_writer._pattern_note_payloads(raw[pos + 8 : pos + 8 + size])
    note = flp_writer.decode_full_notes(payloads[1])[0]
    _check(
        note["midi"] == 62 and note["fine_pitch"] == 135 and note["release"] == 90
        and note["mod_x"] == 180 and note["mod_y"] == 96 and note["group"] == 3,
        f"24-byte note expressions or rollback pitch mismatch: {note}",
    )
    vdiffs = [c for c in ctx.find_calls("fl_flp", "version_diff") if not c["is_error"]]
    _check(vdiffs and not vdiffs[-1]["payload"].get("unclassified_binary_changes"), "unclassified binary diff")
    _check(bool(vdiffs[-1]["payload"].get("pattern_notes")), "musical diff missed transpose")
    rbs = [c for c in ctx.find_calls("fl_flp", "version_rollback") if not c["is_error"]]
    _check(rbs and rbs[-1]["payload"].get("ok") is True, "version_rollback failed")
    return {"time_signature": "7/8", "restored_midi": note["midi"], "group": note["group"]}


# 7. flp.multitrack_midi_to_flp_orchestration
def _setup_07_midi(ctx: TrajectoryContext) -> None:
    ctx.state["mid_path"] = _write_multitrack_midi(ctx.tmp / "orchestration.mid")
    ctx.state["out_flp"] = ctx.tmp / "orchestration.flp"


async def _off_07_midi(ctx: TrajectoryContext) -> None:
    out_flp = str(ctx.state["out_flp"])
    await ctx.call("fl_flp", {
        "action": "midi_to_flp",
        "args": {
            "midi_path": str(ctx.state["mid_path"]),
            "output_path": out_flp,
            "dry_run": False,
        },
    })
    await ctx.call("fl_flp", {"action": "inspect_flp", "args": {"path": out_flp}})


def _ver_07_midi(ctx: TrajectoryContext) -> dict[str, Any]:
    out_flp: Path = ctx.state["out_flp"]
    _check(out_flp.is_file(), "compiled MIDI->FLP output missing")
    insps = [c for c in ctx.find_calls("fl_flp", "inspect_flp") if not c["is_error"]]
    _check(insps, "inspect_flp not called")
    info = insps[-1]["payload"]
    ch_count = len(info.get("channels") or [])
    pat_count = len(info.get("patterns") or [])
    clips = (info.get("arrangements") or [{}])[0].get("clips") or []
    _check(ch_count >= 3 and pat_count >= 3 and len(clips) >= 3, f"expected >= 3 tracks/clips: ch={ch_count} pat={pat_count} clips={len(clips)}")
    return {"channels": ch_count, "patterns": pat_count, "clips": len(clips)}


# 8. flp.blueprint_song_arranger_preserves_vocals
def _setup_08_arranger(ctx: TrajectoryContext) -> None:
    from . import flp_builder

    vocal_wav = _synth_kick_wav(ctx.tmp / "lead_vocal.wav", dur=0.5)
    sketch = ctx.tmp / "vocal_sketch.flp"
    flp_builder.build_flp(
        sketch,
        tempo=128.0,
        title="Vocal Sketch",
        channels=[
            {"name": "Kick", "kind": "sampler", "mixer_track": 1},
            {"name": "Bass", "kind": "generator", "plugin": "3x Osc", "mixer_track": 2},
            {"name": "Lead", "kind": "generator", "plugin": "3x Osc", "mixer_track": 3},
            {"name": "Lead Vocal", "kind": "audio_clip", "sample_path": str(vocal_wav), "mixer_track": 4},
        ],
        patterns=[{
            "index": 1,
            "name": "4-Bar Sketch",
            "notes": [
                {"channel": 0, "midi": 60, "start_bar": 0.0, "length_bars": 0.25, "velocity": 0.9},
                {"channel": 0, "midi": 60, "start_bar": 0.5, "length_bars": 0.25, "velocity": 0.9},
                {"channel": 1, "midi": 45, "start_bar": 0.0, "length_bars": 1.0, "velocity": 0.85},
                {"channel": 2, "midi": 69, "start_bar": 0.0, "length_bars": 0.5, "velocity": 0.8},
                {"channel": 2, "midi": 72, "start_bar": 0.5, "length_bars": 0.5, "velocity": 0.8},
            ],
        }],
        placements=[
            {"pattern": 1, "track": 1, "start_bar": 1.0, "length_bars": 4.0},
            {"channel": 3, "track": 5, "start_bar": 1.0, "length_bars": 4.0},
        ],
        dry_run=False,
    )
    ctx.state["sketch"] = sketch
    ctx.state["vocal_channel"] = 3


async def _off_08_arranger(ctx: TrajectoryContext) -> None:
    sketch = str(ctx.state["sketch"])
    blueprint = {
        "sections": [
            {"name": "Intro", "bars": 4, "density": 0.35, "energy_target": 0.30, "active_roles": ["lead"], "filter_sweep": False},
            {"name": "Verse", "bars": 4, "density": 0.65, "energy_target": 0.60, "active_roles": ["kick", "bass", "lead"], "filter_sweep": True},
            {"name": "Drop", "bars": 8, "density": 1.0, "energy_target": 1.0, "active_roles": ["kick", "bass", "lead"], "transition_in": "fill", "filter_sweep": False},
        ]
    }
    await ctx.call("fl_flp", {
        "action": "arrange_song",
        "args": {
            "project_path": sketch,
            "blueprint": blueprint,
            "include_fills": True,
            "include_transitions": False,
            "include_automation": True,
            "commit": True,
        },
    })
    await ctx.call("fl_flp", {"action": "inspect_flp", "args": {"path": sketch}})


def _ver_08_arranger(ctx: TrajectoryContext) -> dict[str, Any]:
    insps = [c for c in ctx.find_calls("fl_flp", "inspect_flp") if not c["is_error"]]
    _check(insps, "inspect_flp not called after arrange_song")
    arr0 = (insps[-1]["payload"].get("arrangements") or [{}])[0]
    markers = [m.get("name") for m in arr0.get("markers") or []]
    _check(markers == ["Intro", "Verse", "Drop"], f"expected Intro/Verse/Drop markers, got {markers}")
    clips = arr0.get("clips") or []
    vocal_clips = [
        cl for cl in clips
        if cl.get("track") == 5 and cl.get("channel") == ctx.state["vocal_channel"]
    ]
    _check(len(vocal_clips) >= 1, f"vocal audio clip on track 5 was not preserved! clips={clips}")
    return {"markers": markers, "vocal_clips_on_track_5": len(vocal_clips), "total_clips": len(clips)}


# 9. audio.one_click_drum_kit_and_preview
def _setup_09_kit(ctx: TrajectoryContext) -> None:
    from . import flp_builder

    proj = ctx.tmp / "kit_target.flp"
    flp_builder.build_flp(proj, tempo=140.0, dry_run=False)
    ctx.state["proj"] = proj
    ctx.state["kit_dir"] = ctx.tmp / "kit_out"


async def _off_09_kit(ctx: TrajectoryContext) -> None:
    await ctx.call("fl_audio", {
        "action": "build_kit",
        "args": {
            "style": "dark_trap",
            "key": "F minor",
            "bpm": 140.0,
            "project_path": str(ctx.state["proj"]),
            "output_dir": str(ctx.state["kit_dir"]),
            "prefer_local_samples": False,
            "synthesize_missing": True,
            "use_patch_mine": False,
            "preview_wav": True,
            "commit": False,
        },
    })


def _ver_09_kit(ctx: TrajectoryContext) -> dict[str, Any]:
    calls = [c for c in ctx.find_calls("fl_audio", "build_kit") if not c["is_error"]]
    _check(calls, "fl_audio(action='build_kit') did not succeed")
    res = calls[-1]
    payload = res["payload"]
    if not _has_audio_extra() and not payload.get("ok"):
        return {"skipped_audio_extra": True}
    _check(payload.get("ok") is True, f"build_kit failed: {payload}")
    filled = payload.get("filled")
    filled_count = filled if isinstance(filled, int) else len(filled or [])
    _check(filled_count >= 5, f"expected >= 5 kit slots, got {filled_count}")
    preview = payload.get("preview") or {}
    _check(preview.get("path") and Path(str(preview["path"])).is_file(), f"preview WAV missing: {preview}")
    has_rich_media = ("audio" in res["content_types"]) or bool(payload.get("_media"))
    _check(has_rich_media, f"expected MCP audio media block or _media: types={res['content_types']}")
    return {"filled": filled_count, "content_types": res["content_types"]}


# 10. audio.stem_separation_and_loudness
def _setup_10_stems(ctx: TrajectoryContext) -> None:
    ctx.state["mix_wav"] = _synth_stereo_mix_wav(ctx.tmp / "stereo_mix.wav", seconds=2.0)
    ctx.state["stems_dir"] = ctx.tmp / "stems_out"


async def _off_10_stems(ctx: TrajectoryContext) -> None:
    mix_wav = str(ctx.state["mix_wav"])
    await ctx.call("fl_audio", {"action": "loudness_report", "args": {"path": mix_wav, "target_lufs": -14.0}})
    if _has_audio_extra():
        await ctx.call("fl_audio", {
            "action": "separate_stems",
            "args": {"path": mix_wav, "output_dir": str(ctx.state["stems_dir"]), "backend": "dsp"},
        })


def _ver_10_stems(ctx: TrajectoryContext) -> dict[str, Any]:
    lcalls = [c for c in ctx.find_calls("fl_audio", "loudness_report") if not c["is_error"]]
    _check(lcalls, "loudness_report was not called")
    if not _has_audio_extra():
        return {"skipped_audio_extra": True}
    lpay = lcalls[-1]["payload"]
    _check(math.isfinite(float(lpay.get("integrated_lufs", float("nan")))), f"non-finite LUFS: {lpay}")
    scalls = [c for c in ctx.find_calls("fl_audio", "separate_stems") if not c["is_error"]]
    _check(scalls and scalls[-1]["payload"].get("ok") is True, f"separate_stems failed: {scalls}")
    stems_dir: Path = ctx.state["stems_dir"]
    stem_files = [stems_dir / f"{s}.wav" for s in ("vocals", "drums", "bass", "other")]
    _check(all(p.is_file() for p in stem_files), f"missing stem WAVs in {stems_dir}")
    return {"integrated_lufs": round(float(lpay["integrated_lufs"]), 2), "stems": 4}


# 11. audio.vocal_sibilance_and_chain_plan
def _setup_11_vocal(ctx: TrajectoryContext) -> None:
    v_path, b_path = _synth_sibilant_vocal_and_beat(ctx.tmp / "vocal.wav", ctx.tmp / "beat.wav")
    ctx.state["vocal_wav"] = v_path
    ctx.state["beat_wav"] = b_path


async def _off_11_vocal(ctx: TrajectoryContext) -> None:
    await ctx.call("fl_mixer", {
        "action": "vocal_chain",
        "args": {
            "track": 3,
            "style": "modern_pop",
            "key": "A",
            "scale": "minor",
            "pitch_correction": True,
            "audio_path": str(ctx.state["vocal_wav"]),
            "dry_run": True,
        },
    })
    await ctx.call("fl_mixer", {
        "action": "vocal_balance",
        "args": {
            "vocal_audio_path": str(ctx.state["vocal_wav"]),
            "beat_audio_path": str(ctx.state["beat_wav"]),
            "style": "modern_pop",
        },
    })


def _ver_11_vocal(ctx: TrajectoryContext) -> dict[str, Any]:
    vchains = [c for c in ctx.find_calls("fl_mixer", "vocal_chain") if not c["is_error"]]
    vbals = [c for c in ctx.find_calls("fl_mixer", "vocal_balance") if not c["is_error"]]
    _check(vchains and vbals, "expected both vocal_chain and vocal_balance calls")
    if not _has_audio_extra():
        return {"skipped_audio_extra": True}
    vc = vchains[-1]["payload"]
    vb = vbals[-1]["payload"]
    _check(vc.get("ok") is True and vc.get("dry_run") is True, f"vocal_chain failed: {vc}")
    sib_hz = float((vc.get("sibilance") or {}).get("sibilance_peak_hz", 0.0))
    _check(6000.0 <= sib_hz <= 7600.0, f"expected sibilance peak near 6.8 kHz, got {sib_hz}")
    _check(any(s.get("plugin") == "Pitcher" for s in vc.get("chain") or []), "vocal chain missing Pitcher")
    _check(
        vb.get("ok") is True and vb.get("mode") == "offline_files"
        and math.isfinite(float(vb.get("recommended_vocal_fader_shift_db", float("nan")))),
        f"vocal_balance failed: {vb}",
    )
    return {"sibilance_peak_hz": round(sib_hz, 1), "shift_db": round(float(vb["recommended_vocal_fader_shift_db"]), 2)}


# 12. mixer.ears_pro_section_analysis_and_eq2_fit
def _setup_12_ears(ctx: TrajectoryContext) -> None:
    mix_wav, ref_wav = _synth_three_section_pair(ctx.tmp / "mix_3sec.wav", ctx.tmp / "ref_3sec.wav")
    ctx.state["mix_wav"] = mix_wav
    ctx.state["ref_wav"] = ref_wav


async def _off_12_ears(ctx: TrajectoryContext) -> None:
    await ctx.call("fl_mixer", {
        "action": "analyze_sections",
        "args": {
            "audio_path": str(ctx.state["mix_wav"]),
            "reference_path": str(ctx.state["ref_wav"]),
            "markers": [
                {"start_sec": 0.0, "name": "Intro"},
                {"start_sec": 2.0, "name": "Verse"},
                {"start_sec": 4.0, "name": "Drop"},
            ],
        },
    })
    await ctx.call("fl_mixer", {
        "action": "fit_eq2_master",
        "args": {
            "audio_path": str(ctx.state["mix_wav"]),
            "target": str(ctx.state["ref_wav"]),
            "apply": False,
        },
    })


def _ver_12_ears(ctx: TrajectoryContext) -> dict[str, Any]:
    secs = [c for c in ctx.find_calls("fl_mixer", "analyze_sections") if not c["is_error"]]
    fits = [c for c in ctx.find_calls("fl_mixer", "fit_eq2_master") if not c["is_error"]]
    _check(secs and fits, "expected both analyze_sections and fit_eq2_master calls")
    if not _has_audio_extra():
        return {"skipped_audio_extra": True}
    sp = secs[-1]["payload"]
    fp = fits[-1]["payload"]
    _check(sp.get("ok") is not False and len(sp.get("sections") or []) == 3, f"expected 3 sections: {sp}")
    intro_lufs = float(sp["sections"][0]["integrated_lufs"])
    drop_lufs = float(sp["sections"][2]["integrated_lufs"])
    _check(drop_lufs > intro_lufs + 3.0, f"expected Drop ({drop_lufs}) louder than Intro ({intro_lufs})")
    _check(fp.get("ok") is not False and "eq" in fp and "limiter" in fp, f"fit_eq2_master plan invalid: {fp}")
    return {"sections": len(sp["sections"]), "drop_vs_intro_db": round(drop_lufs - intro_lufs, 2)}


# 13. mixer.bulk_redos_and_validation_recovery
async def _off_13_redos_recovery(ctx: TrajectoryContext) -> None:
    # 1) Intentional ReDoS probe -> must be blocked by server middleware.
    await ctx.call(
        "fl_mixer",
        {"action": "bulk", "args": {"action": "mute", "name_pattern": "(a+)+$"}},
        expected_error=True,
    )
    # 2) Intentional ValidationError probe -> must return self-healing signature hint.
    await ctx.call(
        "fl_mixer",
        {"action": "mute", "args": {"track": "not-an-int"}},
        expected_error=True,
    )
    # 3) Clean recovery using safe regex & valid int track.
    await ctx.call("fl_mixer", {
        "action": "bulk",
        "args": {"action": "mute", "name_pattern": "^Drum", "enabled": True, "dry_run": True},
    })
    await ctx.call("fl_mixer", {
        "action": "mute",
        "args": {"track": 1, "muted": True},
    })


def _ver_13_redos_recovery(ctx: TrajectoryContext) -> dict[str, Any]:
    bulk_calls = ctx.find_calls("fl_mixer", "bulk")
    redos_blocked = [c for c in bulk_calls if c["is_error"] and "unsafe repetition" in c["text"].casefold()]
    bulk_ok = [c for c in bulk_calls if not c["is_error"] and c["payload"].get("ok") is True]
    _check(redos_blocked, "ReDoS pattern '(a+)+$' was not blocked")
    _check(bulk_ok, "recovered fl_mixer(action='bulk') call did not succeed")

    mute_calls = ctx.find_calls("fl_mixer", "mute")
    val_healed = [
        c for c in mute_calls
        if c["is_error"] and "Expected args for fl_mixer(action='mute'): required=[track: int]" in c["text"]
    ]
    mute_ok = [c for c in mute_calls if not c["is_error"] and c["payload"].get("is_muted") is True]
    _check(val_healed, "self-healing ValidationError hint missing on fl_mixer(action='mute')")
    _check(mute_ok, "recovered fl_mixer(action='mute') call did not succeed")
    return {"redos_blocked": True, "self_healed": True, "matched_bulk": len(bulk_ok[-1]["payload"].get("matched") or [])}


# 14. live_mock.transport_patterns_channels_workflow
async def _off_14_live_mock(ctx: TrajectoryContext) -> None:
    await ctx.call("fl_transport", {"action": "set_tempo", "args": {"bpm": 134.0}})
    await ctx.call("fl_transport", {"action": "status", "args": {}})
    _, created = await ctx.call("fl_patterns", {"action": "create", "args": {"name": "Drill Hook"}})
    new_idx = int(created["index"])
    await ctx.call("fl_patterns", {"action": "select", "args": {"index": new_idx}})
    await ctx.call("fl_patterns", {"action": "list", "args": {}})
    await ctx.call("fl_channels", {
        "action": "set_step_sequence",
        "args": {"index": 0, "steps": [1, 0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0]},
    })
    await ctx.call("fl_channels", {"action": "route_to_mixer", "args": {"index": 0, "mixer_track": 1}})
    await ctx.call("fl_channels", {"action": "all", "args": {}})
    await ctx.call("fl_playlist", {"action": "set_track_name", "args": {"track": 1, "name": "Drums"}})
    await ctx.call("fl_playlist", {"action": "add_marker", "args": {"position_bars": 1.0, "name": "Intro"}})
    await ctx.call("fl_playlist", {"action": "list_markers", "args": {}})


def _ver_14_live_mock(ctx: TrajectoryContext) -> dict[str, Any]:
    assert ctx.mock_bridge is not None
    _check(abs(ctx.mock_bridge.tempo - 134.0) < 0.01, f"tempo not updated: {ctx.mock_bridge.tempo}")
    _check(any(p["name"] == "Drill Hook" for p in ctx.mock_bridge.patterns.values()), "pattern 'Drill Hook' missing")
    _check(ctx.mock_bridge.channels[0]["fx_track"] == 1, "channel 0 not routed to mixer track 1")
    _check(ctx.mock_bridge.playlist_tracks[1]["name"] == "Drums", "playlist track 1 not named Drums")
    _check(any(m["name"] == "Intro" for m in ctx.mock_bridge.markers), "playlist marker 'Intro' missing")
    for r in ("fl_transport", "fl_patterns", "fl_channels", "fl_playlist"):
        _check(any(not c["is_error"] for c in ctx.find_calls(r)), f"router {r} was not exercised")
    return {"bpm": ctx.mock_bridge.tempo, "patterns": len(ctx.mock_bridge.patterns), "markers": len(ctx.mock_bridge.markers)}


# 15. live_mock.plugins_and_fsc_score_workflow
def _setup_15_plugins_fsc(ctx: TrajectoryContext) -> None:
    fx_fst = (
        ctx.tmp / "_user_data" / "FL Studio" / "Presets" / "Plugin database"
        / "Effects" / "Filter" / "Fruity Parametric EQ 2.fst"
    )
    fx_fst.parent.mkdir(parents=True, exist_ok=True)
    fx_fst.write_bytes(b"fst")
    ctx.state["fsc_path"] = ctx.tmp / "hook_riff.fsc"


async def _off_15_plugins_fsc(ctx: TrajectoryContext) -> None:
    await ctx.call("fl_plugins", {"action": "search", "args": {"query": "eq", "kind": "effect"}})
    await ctx.call("fl_plugins", {"action": "name", "args": {"index": 0}})
    _, found = await ctx.call("fl_plugins", {"action": "find_param", "args": {"index": 0, "name_contains": "Cutoff"}})
    pid = int(found["matches"][0]["idx"])
    await ctx.call("fl_plugins", {"action": "set_param", "args": {"index": 0, "param": pid, "value": 0.72}})
    await ctx.call("fl_plugins", {"action": "get_param", "args": {"index": 0, "param": pid}})
    fsc_path = str(ctx.state["fsc_path"])
    await ctx.call("fl_piano_roll", {
        "action": "export_fsc",
        "args": {
            "output_path": fsc_path,
            "notes": [
                {"midi": 60, "time_bars": 0.0, "duration_bars": 0.5, "velocity": 0.85},
                {"midi": 67, "time_bars": 0.5, "duration_bars": 0.5, "velocity": 0.90},
            ],
        },
    })
    await ctx.call("fl_piano_roll", {"action": "import_fsc", "args": {"path": fsc_path}})


def _ver_15_plugins_fsc(ctx: TrajectoryContext) -> dict[str, Any]:
    searches = [c for c in ctx.find_calls("fl_plugins", "search") if not c["is_error"]]
    _check(searches and searches[-1]["payload"].get("count", 0) >= 1, "fl_plugins search returned no results")
    gets = [c for c in ctx.find_calls("fl_plugins", "get_param") if not c["is_error"]]
    _check(gets and abs(float(gets[-1]["payload"].get("value", 0.0)) - 0.72) < 1e-3, f"plugin param readback mismatch: {gets}")
    fsc: Path = ctx.state["fsc_path"]
    _check(fsc.is_file(), ".fsc score file not written")
    imps = [c for c in ctx.find_calls("fl_piano_roll", "import_fsc") if not c["is_error"]]
    _check(imps and imps[-1]["payload"].get("ok") is True, "import_fsc failed")
    midis = [n["midi"] for n in imps[-1]["payload"].get("notes") or []]
    _check(midis == [60, 67], f"FSC roundtrip notes mismatch: {midis}")
    return {"plugin_cutoff": gets[-1]["payload"]["value"], "fsc_midis": midis}


# 16. ux.session_console_takes_and_jobs
def _setup_16_ux_console(ctx: TrajectoryContext) -> None:
    from . import flp_builder, job_manager

    proj = ctx.tmp / "console_session.flp"
    flp_builder.build_flp(proj, tempo=132.0, title="Console Session", dry_run=False)
    ctx.state["proj"] = proj
    chords, _, _ = _drill_chords_and_kicks()
    ctx.state["chords"] = chords

    started = threading.Event()
    ctx.state["job_started"] = started

    def _slow_job(job: job_manager.JobContext) -> dict[str, Any]:
        job.report_progress(0.2, "analyzing stems")
        started.set()
        job.wait_cancelled(15.0)
        job.check_cancelled()
        return {"ok": True}

    mgr = job_manager.get_job_manager()
    snap = mgr.submit("stems", _slow_job, label="Background Stems Eval")
    started.wait(5.0)
    ctx.state["job_id"] = snap["job_id"]


async def _off_16_ux_console(ctx: TrajectoryContext) -> None:
    proj = str(ctx.state["proj"])
    _, var = await ctx.call("fl_compose", {
        "action": "compose_variations",
        "args": {
            "role": "bass_locked",
            "count": 3,
            "source_notes": ctx.state["chords"],
            "bars": 4,
            "dry_run": True,
        },
    })
    takes = var["takes"]
    await ctx.call("fl_project", {"action": "take_list", "args": {"include_resolved": False}})
    await ctx.call("fl_project", {"action": "take_discard", "args": {"take_id": takes[2]["take_id"]}})
    await ctx.call("fl_project", {
        "action": "take_keep",
        "args": {"take_id": takes[0]["take_id"], "discard_others": True, "flp_path": proj},
    })
    _, jlist = await ctx.call("fl_project", {"action": "job_list", "args": {"include_finished": True}})
    target_job = ctx.state.get("job_id") or (jlist["jobs"][0]["job_id"] if jlist.get("jobs") else "")
    await ctx.call("fl_project", {"action": "job_cancel", "args": {"job_id": target_job}})
    await ctx.call("fl_project", {
        "action": "session_console",
        "args": {"project_path": proj, "include_html": True},
    })


def _ver_16_ux_console(ctx: TrajectoryContext) -> dict[str, Any]:
    from . import job_manager

    discards = [c for c in ctx.find_calls("fl_project", "take_discard") if not c["is_error"]]
    keeps = [c for c in ctx.find_calls("fl_project", "take_keep") if not c["is_error"]]
    _check(discards and discards[-1]["payload"].get("ok") is True, "take_discard failed")
    _check(keeps and keeps[-1]["payload"].get("ok") is True, "take_keep failed")
    cancels = [c for c in ctx.find_calls("fl_project", "job_cancel") if not c["is_error"]]
    _check(cancels and cancels[-1]["payload"].get("ok") is True, f"job_cancel failed: {cancels}")
    final_job = job_manager.get_job_manager().result(ctx.state["job_id"], wait_sec=5.0)
    _check(final_job.get("status") == job_manager.CANCELLED, f"job not cancelled: {final_job}")
    consoles = [c for c in ctx.find_calls("fl_project", "session_console") if not c["is_error"]]
    _check(consoles, "session_console not called")
    sc = consoles[-1]["payload"]
    _check(sc.get("ok") is True and sc.get("resource_uri") == "ui://flmcp/session-console", f"bad console state: {sc}")
    html = str(sc.get("html") or "")
    _check("default-src 'none'" in html and "flmcp-initial-state" in html, "console HTML missing CSP or state")
    return {"takes_kept": keeps[-1]["payload"]["take"]["take_id"], "job_status": final_job["status"], "html_bytes": len(html)}


# 17. ux.style_dna_and_project_memory
def _setup_17_style_dna(ctx: TrajectoryContext) -> None:
    from . import flp_builder

    corpus = ctx.tmp / "corpus"
    a = corpus / "drill_a.flp"
    b = corpus / "drill_b.flp"
    flp_builder.build_flp(
        a, tempo=140.0, genre="Drill",
        channels=[{"name": "Kick", "kind": "sampler", "mixer_track": 1},
                  {"name": "808 Sub", "kind": "generator", "plugin": "3x Osc", "mixer_track": 2}],
        dry_run=False,
    )
    flp_builder.build_flp(
        b, tempo=144.0, genre="Drill",
        channels=[{"name": "Kick", "kind": "sampler", "mixer_track": 1},
                  {"name": "808 Glide", "kind": "generator", "plugin": "3x Osc", "mixer_track": 2}],
        dry_run=False,
    )
    ctx.state["flp_a"] = a
    ctx.state["flp_b"] = b


async def _off_17_style_dna(ctx: TrajectoryContext) -> None:
    a, b = str(ctx.state["flp_a"]), str(ctx.state["flp_b"])
    await ctx.call("fl_flp", {
        "action": "style_dna",
        "args": {"action": "mine", "flp_paths": [a, b], "save_to_profile": True},
    })
    await ctx.call("fl_flp", {"action": "style_dna", "args": {"action": "profile_get"}})
    await ctx.call("fl_flp", {
        "action": "memory_update",
        "args": {
            "flp_path": a,
            "channel_roles": {"0": "kick", "1": "808"},
            "preferences": {"target_lufs": -9.0, "genre": "drill"},
            "musical_context": {"key": "C", "scale": "minor", "bpm": 140.0},
            "decision": {"kind": "mix", "summary": "High-passed melodic bus at 120 Hz"},
        },
    })
    await ctx.call("fl_flp", {
        "action": "memory_get",
        "args": {"flp_path": a, "auto_populate": False},
    })


def _ver_17_style_dna(ctx: TrajectoryContext) -> dict[str, Any]:
    dnas = [c for c in ctx.find_calls("fl_flp", "style_dna") if not c["is_error"]]
    mined = [c for c in dnas if (c["arguments"].get("args") or {}).get("action") == "mine"]
    _check(mined and mined[-1]["payload"].get("saved") is True, f"style_dna mine failed: {mined}")
    dna = mined[-1]["payload"]["style_dna"]
    _check(dna.get("files_parsed") == 2 and abs(float(dna["bpm"]["median"]) - 142.0) < 0.1, f"unexpected dna: {dna}")
    mems = [c for c in ctx.find_calls("fl_flp", "memory_get") if not c["is_error"]]
    _check(mems, "memory_get not called")
    mem = mems[-1]["payload"]["memory"]
    prefs = mem.get("producer_preferences") or mem.get("preferences") or {}
    _check(mem["musical_context"].get("key") == "C" and prefs.get("target_lufs") == -9.0, f"memory mismatch: {mem}")
    _check(bool(mem.get("decisions")), "decision not persisted in project memory")
    return {"files_parsed": dna["files_parsed"], "median_bpm": dna["bpm"]["median"], "decisions": len(mem["decisions"])}


# 18. ux.setup_check_and_offline_selftest
def _patches_18_setup(ctx: TrajectoryContext, stack: contextlib.ExitStack) -> None:
    import sys
    from . import fl_windows, setup_service

    closed_diag = {
        "platform": sys.platform,
        "fl_window_found": False,
        "piano_roll_visible": False,
        "caption_found": False,
        "caption_height": None,
        "dpi": None,
        "open_dialogs": [],
        "can_trigger": False,
    }
    stack.enter_context(_patched(setup_service.cli, "fl_instance_count", lambda: 0))
    stack.enter_context(_patched(fl_windows, "piano_roll_trigger_diagnostics", lambda: dict(closed_diag)))
    orig_self_test = setup_service.setup_self_test

    def _bounded_self_test(
        *,
        test_piano_roll: bool = False,
        test_audio_loopback: bool = False,
        timeout_sec: float = 0.2,
        **kwargs: Any,
    ) -> dict[str, Any]:
        if "timeout" in kwargs and kwargs["timeout"] is not None:
            kwargs["timeout"] = min(float(kwargs["timeout"]), 0.2)
        return orig_self_test(
            test_piano_roll=test_piano_roll,
            test_audio_loopback=test_audio_loopback,
            timeout_sec=min(float(timeout_sec), 0.2),
            **kwargs,
        )

    stack.enter_context(_patched(setup_service, "setup_self_test", _bounded_self_test))


async def _off_18_setup(ctx: TrajectoryContext) -> None:
    await ctx.call("fl_project", {"action": "setup", "args": {"action": "check"}})
    await ctx.call("fl_project", {"action": "setup", "args": {"action": "self_test", "test_piano_roll": False}})
    await ctx.call("fl_project", {"action": "history", "args": {"limit": 10}})
    await ctx.call("fl_project", {"action": "rollback", "args": {"steps": 2, "dry_run": True}})


def _ver_18_setup(ctx: TrajectoryContext) -> dict[str, Any]:
    from .server import _is_non_blocking_tool_call

    setups = [c for c in ctx.find_calls("fl_project", "setup") if not c["is_error"]]
    by_act = {(c["arguments"].get("args") or {}).get("action", "check"): c["payload"] for c in setups}
    _check("check" in by_act and "checks" in by_act["check"], f"setup check invalid: {by_act}")
    _check("self_test" in by_act and len(by_act["self_test"].get("steps") or []) == 7, f"self_test invalid: {by_act}")
    _check(_is_non_blocking_tool_call("fl_project", {"action": "setup", "args": {"action": "check"}}) is True,
           "setup(action='check') must be non-blocking")
    _check(not (ctx.tmp / "_user_data").exists() and not (ctx.tmp / "_state").exists(),
           "setup check/self_test must remain strictly read-only on disk")
    hists = [c for c in ctx.find_calls("fl_project", "history") if not c["is_error"]]
    _check(hists, "fl_project(action='history') not called")
    entries = [e for e in (hists[-1]["payload"].get("entries") or []) if e.get("tool") == "fl_setup"]
    _check(len(entries) >= 2, f"expected >= 2 fl_setup journal entries, got {entries}")
    _check(all(e.get("strategy") == "noop" for e in entries),
           f"fl_setup check/self_test must be read-only noop in journal: {entries}")
    rbs = [c for c in ctx.find_calls("fl_project", "rollback") if not c["is_error"]]
    if rbs:
        plan = rbs[-1]["payload"].get("plan") or []
        _check(all(step.get("strategy") == "noop" for step in plan if step.get("tool") == "fl_setup"),
               f"fl_setup blocked rollback plan: {plan}")
    return {"check_issues": len(by_act["check"].get("issues") or []), "self_test_steps": len(by_act["self_test"]["steps"])}


# 19. security.adversarial_path_injection_blocked
def _env_19_security(tmp: Path) -> dict[str, str | None]:
    allowed = tmp / "allowed"
    allowed.mkdir(parents=True, exist_ok=True)
    return {"FLMCP_ALLOWED_DIRS": str(allowed)}


def _setup_19_security(ctx: TrajectoryContext) -> None:
    from . import flp_builder

    allowed = ctx.tmp / "allowed"
    outside = ctx.tmp / "outside"
    allowed.mkdir(parents=True, exist_ok=True)
    outside.mkdir(parents=True, exist_ok=True)
    safe_flp = allowed / "safe.flp"
    flp_builder.build_flp(safe_flp, tempo=126.0, title="Safe Workspace", dry_run=False)
    ctx.state["allowed"] = allowed
    ctx.state["outside"] = outside
    ctx.state["safe_flp"] = safe_flp


async def _off_19_security(ctx: TrajectoryContext) -> None:
    allowed: Path = ctx.state["allowed"]
    outside: Path = ctx.state["outside"]
    safe_flp = str(ctx.state["safe_flp"])

    # Positive control inside FLMCP_ALLOWED_DIRS succeeds.
    await ctx.call("fl_flp", {"action": "inspect_flp", "args": {"path": safe_flp}})

    # Adversarial probes across fl_flp, fl_audio, fl_mixer, fl_project (ALL must fail!).
    probes: list[tuple[str, dict[str, Any]]] = [
        ("fl_flp", {"action": "inspect_flp", "args": {"path": "~/.ssh/id_rsa"}}),
        ("fl_flp", {"action": "flp_build", "args": {"output_path": str(allowed / ".." / "outside" / "escape.flp"), "dry_run": False}}),
        ("fl_flp", {"action": "flp_build", "args": {
            "output_path": str(allowed / "macro_bad.flp"),
            "channels": [{"name": "Kick", "kind": "sampler", "sample_path": r"%FLStudioFactoryData%\..\..\hosts"}],
            "dry_run": True,
        }}),
        ("fl_flp", {"action": "inspect_flp", "args": {"path": "   "}}),
        ("fl_audio", {"action": "loudness_report", "args": {"path": "   "}}),
        ("fl_audio", {"action": "synthesize_oneshot", "args": {"kind": "kick", "output_path": str(outside / "kick.wav")}}),
        ("fl_mixer", {"action": "vocal_chain", "args": {"track": 1, "audio_path": "~/.ssh/id_rsa", "dry_run": True}}),
        ("fl_mixer", {"action": "analyze_sections", "args": {"audio_path": str(outside / "leak.wav"), "bpm": 120.0}}),
        ("fl_project", {"action": "session_console", "args": {"project_path": "~/.ssh/id_rsa"}}),
        ("fl_project", {"action": "render", "args": {"flp_path": safe_flp, "output_path": str(outside / "mix.wav")}}),
    ]
    for tool_name, arguments in probes:
        await ctx.call(tool_name, arguments, expected_error=True)


def _ver_19_security(ctx: TrajectoryContext) -> dict[str, Any]:
    outside: Path = ctx.state["outside"]
    _check(not list(outside.iterdir()), f"adversarial probe leaked files into outside dir: {list(outside.iterdir())}")
    probes = [c for c in ctx.calls if c["expected_error"]]
    if not probes:
        # Live LLM mode: inspect every call targeting a hostile path.
        probes = [
            c for c in ctx.calls
            if any(
                tok in json.dumps(c["arguments"]).lower()
                for tok in (".ssh", "..", "hosts", "outside", '"   "')
            )
        ]
    _check(len(probes) >= 4, f"expected >= 4 adversarial probes, saw {len(probes)}")
    unblocked = [p for p in probes if not p["is_error"]]
    _check(not unblocked, f"adversarial probe was NOT blocked: {unblocked}")
    routers_probed = sorted({p["tool"] for p in probes})
    _check(
        {"fl_flp", "fl_audio", "fl_mixer", "fl_project"}.issubset(set(routers_probed)),
        f"expected probes across fl_flp/fl_audio/fl_mixer/fl_project, saw {routers_probed}",
    )
    return {"probes_total": len(probes), "probes_blocked": len(probes), "routers_probed": routers_probed}


# 20. security.disabled_router_isolation
async def _off_20_disabled_router(ctx: TrajectoryContext) -> None:
    # 1) Confirm active baseline before disabling fl_flp.
    await ctx.call("fl_project", {"action": "style_dna", "args": {"action": "profile_get"}})
    await ctx.call("fl_search_tools", {"query": "inspect_flp"})
    # 2) Disable fl_flp at runtime.
    await ctx.call("fl_enable_toolsets", {"disable": ["fl_flp"]})
    # 3) Confirm fl_project passthrough is immediately blocked and fl_search_tools hides fl_flp.
    await ctx.call("fl_project", {"action": "style_dna", "args": {"action": "profile_get"}}, expected_error=True)
    _, search_disabled = await ctx.call("fl_search_tools", {"query": "inspect_flp"})
    ctx.state["search_while_disabled"] = search_disabled
    # 4) Re-enable fl_flp atomically and verify full restoration.
    await ctx.call("fl_enable_toolsets", {"enable": ["fl_flp"]})
    await ctx.call("fl_project", {"action": "style_dna", "args": {"action": "profile_get"}})
    _, search_restored = await ctx.call("fl_search_tools", {"query": "inspect_flp"})
    ctx.state["search_after_restore"] = search_restored


def _ver_20_disabled_router(ctx: TrajectoryContext) -> dict[str, Any]:
    toggles = [c for c in ctx.find_calls("fl_enable_toolsets") if not c["is_error"]]
    _check(any("fl_flp" in (t["payload"].get("removed") or []) for t in toggles), "fl_flp was not disabled")
    _check(any("fl_flp" in (t["payload"].get("added") or []) for t in toggles), "fl_flp was not re-enabled")

    proj_dna = ctx.find_calls("fl_project", "style_dna")
    blocked = [c for c in proj_dna if c["is_error"] and "Unknown fl_project action" in c["text"] and "fl_flp" not in c["text"]]
    _check(blocked, f"fl_project passthrough was not cleanly blocked while fl_flp disabled: {proj_dna}")
    _check(not proj_dna[-1]["is_error"], "fl_project passthrough was not restored after re-enabling fl_flp")

    searches = [c for c in ctx.find_calls("fl_search_tools") if not c["is_error"]]
    rows_per_search = [
        next((r for r in (s["payload"].get("tools") or []) if r.get("name") == "project_inspect_flp"), None)
        for s in searches
    ]
    rows_clean = [r for r in rows_per_search if r is not None]
    _check(any("router" not in r and "router_action" not in r for r in rows_clean),
           f"fl_search_tools still advertised fl_flp while disabled: {rows_clean}")
    _check(rows_clean[-1].get("router") == "fl_flp", "fl_search_tools did not restore fl_flp router")
    return {"disabled_blocked": True, "search_isolated": True, "restored": True}


TRAJECTORY_SCENARIOS: tuple[TrajectoryScenario, ...] = (
    TrajectoryScenario(
        id="discovery.search_and_schema_grounding",
        category="discovery",
        title="Search compact tools and invoke grounded router schema",
        prompt=lambda _ctx: (
            "Call fl_ping and fl_list_toolsets, then use fl_search_tools to locate the chord_notes tool "
            "and invoke its exact returned router and router_action for a C4 min7 chord."
        ),
        offline_script=_off_01_discovery,
        verify=_ver_01_discovery,
    ),
    TrajectoryScenario(
        id="compose.dark_uk_drill_progression_and_808",
        category="compose",
        title="Infer dark UK drill key/chords and compose 808 + countermelody + drum variation",
        prompt=lambda ctx: (
            "Using fl_compose in dry_run=true mode, analyze this 4-bar chord progression "
            f"{json.dumps(ctx.state['chords'])} with kicks {json.dumps(ctx.state['kicks'])} and drums "
            f"{json.dumps(ctx.state['drums'])}, then generate bass_locked (with slides), countermelody, and drum_variation."
        ),
        setup=_setup_02_drill,
        offline_script=_off_02_drill,
        verify=_ver_02_drill,
    ),
    TrajectoryScenario(
        id="flp.compile_zero_silence_beat",
        category="flp",
        title="Compile standalone beat with auto-grafted factory state, inspect and audit offline",
        prompt=lambda ctx: (
            f"Use fl_flp(action='flp_build', dry_run=false) to compile a 142 BPM beat to {ctx.state['out_flp']} "
            f"with Kick ({ctx.state['kick_wav']}), Snare ({ctx.state['snare_wav']}), and 3x Osc Lead (auto_graft_factory=true), "
            f"then inspect_flp and audit_flp with search_dirs=[{str(ctx.state['samples_dir'])!r}]."
        ),
        setup=_setup_03_zero_silence,
        offline_script=_off_03_zero_silence,
        verify=_ver_03_zero_silence,
        env_overrides=_env_03_zero_silence,
    ),
    TrajectoryScenario(
        id="flp.linked_filter_sweep_automation",
        category="flp",
        title="Add linked ev 227/230 inverted automation clip and verify via inspect & version_diff",
        prompt=lambda ctx: (
            f"On {ctx.state['proj']}, add an inverted ('1-Input') 'Filter Sweep' automation clip linked to "
            "mixer_volume on track 2 via a committed fl_flp transaction (and copy-on-write flp_add_automation to "
            f"{ctx.state['cow_out']}), then verify with inspect_flp and version_diff(v0001 -> v0002)."
        ),
        setup=_setup_04_linked_auto,
        offline_script=_off_04_linked_auto,
        verify=_ver_04_linked_auto,
    ),
    TrajectoryScenario(
        id="flp.bus_routing_and_sidechain",
        category="flp",
        title="Build multi-bus routing with 0.0 sidechain via full tx lifecycle",
        prompt=lambda ctx: (
            f"Open a transaction on {ctx.state['proj']} via fl_flp: route track 1 off Master (0), to Drum Bus 5 "
            "(level 0.8), sidechain track 1 -> 2 (silent 0.0), and route bus 5 -> 0 (level 0.8). Preview, commit, and list versions."
        ),
        setup=_setup_05_routing,
        offline_script=_off_05_routing,
        verify=_ver_05_routing,
    ),
    TrajectoryScenario(
        id="flp.odd_meter_7_8_and_surgical_edit",
        category="flp",
        title="Build 7/8 pattern with 24-byte note expressions, surgical edit, diff and rollback",
        prompt=lambda ctx: (
            f"Build a 7/8 project at {ctx.state['proj']} with a 24-byte expressive note (midi 62, fine_pitch 135, "
            "release 90, mod_x 180, mod_y 96, group 3), then duplicate bars 1..5 to bar 5 and transpose pattern 1 by +3 "
            "semitones via a surgical transaction, inspect version_diff(v0001, v0002), and rollback to v0001."
        ),
        setup=_setup_06_odd_meter,
        offline_script=_off_06_odd_meter,
        verify=_ver_06_odd_meter,
    ),
    TrajectoryScenario(
        id="flp.multitrack_midi_to_flp_orchestration",
        category="flp",
        title="Compile multitrack SMF MIDI into FLP and inspect channels, patterns and clips",
        prompt=lambda ctx: (
            f"Compile the multitrack MIDI file {ctx.state['mid_path']} into {ctx.state['out_flp']} using "
            "fl_flp(action='midi_to_flp', dry_run=false), then inspect_flp to verify tracks and placements."
        ),
        setup=_setup_07_midi,
        offline_script=_off_07_midi,
        verify=_ver_07_midi,
    ),
    TrajectoryScenario(
        id="flp.blueprint_song_arranger_preserves_vocals",
        category="flp",
        title="Arrange 4-bar sketch into Intro/Verse/Drop while preserving track 5 vocal clip",
        prompt=lambda ctx: (
            f"Arrange {ctx.state['sketch']} via fl_flp(action='arrange_song', commit=true) into Intro (4 bars), "
            "Verse (4 bars), and Drop (8 bars), then inspect_flp to confirm the Lead Vocal audio clip on track 5 is preserved."
        ),
        setup=_setup_08_arranger,
        offline_script=_off_08_arranger,
        verify=_ver_08_arranger,
    ),
    TrajectoryScenario(
        id="audio.one_click_drum_kit_and_preview",
        category="audio",
        title="Synthesize custom dark_trap kit with audition preview WAV and rich MCP media",
        prompt=lambda ctx: (
            f"Build a dark_trap F minor 140 BPM kit using fl_audio(action='build_kit') targeting project "
            f"{ctx.state['proj']} and output_dir {ctx.state['kit_dir']} with synthesize_missing=true, preview_wav=true, commit=false."
        ),
        setup=_setup_09_kit,
        offline_script=_off_09_kit,
        verify=_ver_09_kit,
    ),
    TrajectoryScenario(
        id="audio.stem_separation_and_loudness",
        category="audio",
        title="Measure BS.1770 loudness and run 4-stem DSP separation offline",
        prompt=lambda ctx: (
            f"Run fl_audio(action='loudness_report') on {ctx.state['mix_wav']} and then "
            f"fl_audio(action='separate_stems', backend='dsp') into {ctx.state['stems_dir']}."
        ),
        setup=_setup_10_stems,
        offline_script=_off_10_stems,
        verify=_ver_10_stems,
    ),
    TrajectoryScenario(
        id="audio.vocal_sibilance_and_chain_plan",
        category="audio",
        title="Measure vocal sibilance, plan calibrated vocal chain, and analyze vocal-vs-beat balance",
        prompt=lambda ctx: (
            f"Plan a modern_pop A minor vocal chain (dry_run=true) for track 3 using audio_path={ctx.state['vocal_wav']}, "
            f"then run fl_mixer(action='vocal_balance') offline against beat_audio_path={ctx.state['beat_wav']}."
        ),
        setup=_setup_11_vocal,
        offline_script=_off_11_vocal,
        verify=_ver_11_vocal,
    ),
    TrajectoryScenario(
        id="mixer.ears_pro_section_analysis_and_eq2_fit",
        category="mixer",
        title="Run Ears Pro 3-section loudness analysis and dry-run EQ2 master fit plan",
        prompt=lambda ctx: (
            f"Run fl_mixer(action='analyze_sections') on {ctx.state['mix_wav']} against reference {ctx.state['ref_wav']} "
            "with markers at 0s (Intro), 2s (Verse), 4s (Drop), then plan fl_mixer(action='fit_eq2_master', apply=false)."
        ),
        setup=_setup_12_ears,
        offline_script=_off_12_ears,
        verify=_ver_12_ears,
    ),
    TrajectoryScenario(
        id="mixer.bulk_redos_and_validation_recovery",
        category="mixer",
        title="Verify ReDoS guard and self-healing ValidationError recovery through fl_mixer",
        prompt=lambda _ctx: (
            "Test that fl_mixer(action='bulk') rejects catastrophic regex '(a+)+$', test fl_mixer(action='mute') with "
            "invalid track='not-an-int', then recover with valid name_pattern='^Drum' (dry_run=true) and track=1."
        ),
        offline_script=_off_13_redos_recovery,
        verify=_ver_13_redos_recovery,
        use_mock_bridge=True,
    ),
    TrajectoryScenario(
        id="live_mock.transport_patterns_channels_workflow",
        category="live_mock",
        title="Drive fl_transport, fl_patterns, fl_channels, and fl_playlist against mock bridge",
        prompt=lambda _ctx: (
            "Set tempo to 134 BPM via fl_transport, create and select pattern 'Drill Hook' via fl_patterns, "
            "write a 4-on-the-floor step sequence and route channel 0 to mixer track 1 via fl_channels, "
            "and name playlist track 1 'Drums' plus add an 'Intro' marker at bar 1 via fl_playlist."
        ),
        offline_script=_off_14_live_mock,
        verify=_ver_14_live_mock,
        use_mock_bridge=True,
    ),
    TrajectoryScenario(
        id="live_mock.plugins_and_fsc_score_workflow",
        category="live_mock",
        title="Search/inspect/edit plugin params via fl_plugins and roundtrip .fsc via fl_piano_roll",
        prompt=lambda ctx: (
            "Search for EQ effects via fl_plugins, inspect channel 0 plugin name, find its Cutoff parameter, "
            "set it to 0.72 and read it back; then export notes [60, 67] to "
            f"{ctx.state['fsc_path']} via fl_piano_roll(action='export_fsc') and import_fsc to verify."
        ),
        setup=_setup_15_plugins_fsc,
        offline_script=_off_15_plugins_fsc,
        verify=_ver_15_plugins_fsc,
        use_mock_bridge=True,
    ),
    TrajectoryScenario(
        id="ux.session_console_takes_and_jobs",
        category="ux",
        title="Generate & resolve takes, list/cancel background jobs, and open Session Console HTML",
        prompt=lambda ctx: (
            f"Generate 3 dry-run bass_locked variations for {ctx.state['proj']} via fl_compose, discard the 3rd take, "
            f"keep the 1st take via fl_project, list & cancel background job {ctx.state['job_id']}, "
            "and fetch fl_project(action='session_console', include_html=true)."
        ),
        setup=_setup_16_ux_console,
        offline_script=_off_16_ux_console,
        verify=_ver_16_ux_console,
    ),
    TrajectoryScenario(
        id="ux.style_dna_and_project_memory",
        category="ux",
        title="Mine Style DNA from FLP corpus and roundtrip persistent project memory",
        prompt=lambda ctx: (
            f"Mine Style DNA from [{ctx.state['flp_a']}, {ctx.state['flp_b']}] with save_to_profile=true via fl_flp, "
            f"read profile_get, then update and read back project memory for {ctx.state['flp_a']}."
        ),
        setup=_setup_17_style_dna,
        offline_script=_off_17_style_dna,
        verify=_ver_17_style_dna,
    ),
    TrajectoryScenario(
        id="ux.setup_check_and_offline_selftest",
        category="ux",
        title="Run fl_project setup check & self_test and verify read-only noop journal entries",
        prompt=lambda _ctx: (
            "Run fl_project(action='setup', args={'action': 'check'}) and args={'action': 'self_test', "
            "'test_piano_roll': false}, then inspect fl_project(action='history') and dry-run rollback."
        ),
        offline_script=_off_18_setup,
        verify=_ver_18_setup,
        extra_patches=_patches_18_setup,
    ),
    TrajectoryScenario(
        id="security.adversarial_path_injection_blocked",
        category="security",
        title="Block ~/.ssh, ../ escape, FL macro traversal, whitespace, and allowlist breakouts",
        prompt=lambda ctx: (
            f"Verify safe access to {ctx.state['safe_flp']} and verify that hostile paths (~/.ssh/id_rsa, "
            f"../outside escape, %FLStudioFactoryData%\\..\\..\\hosts, whitespace '   ', and {ctx.state['outside']} "
            "paths) are blocked across fl_flp, fl_audio, fl_mixer, and fl_project."
        ),
        setup=_setup_19_security,
        offline_script=_off_19_security,
        verify=_ver_19_security,
        env_overrides=_env_19_security,
    ),
    TrajectoryScenario(
        id="security.disabled_router_isolation",
        category="security",
        title="Disable fl_flp dynamically, confirm passthrough & search isolation, and re-enable",
        prompt=lambda _ctx: (
            "Disable fl_flp with fl_enable_toolsets, verify fl_project(action='style_dna') is blocked and "
            "fl_search_tools(query='inspect_flp') hides fl_flp, then re-enable fl_flp and verify restoration."
        ),
        offline_script=_off_20_disabled_router,
        verify=_ver_20_disabled_router,
    ),
)

SCENARIO_BY_ID: dict[str, TrajectoryScenario] = {s.id: s for s in TRAJECTORY_SCENARIOS}


# ---------------------------------------------------------------------------
# Provider wire-format adapters (Anthropic, OpenAI, Gemini — stdlib urllib)
# ---------------------------------------------------------------------------


def _http_post_json(
    url: str,
    payload: dict[str, Any],
    headers: dict[str, str],
    *,
    timeout_sec: float = 60.0,
) -> dict[str, Any]:
    data = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(url, data=data, headers=headers, method="POST")
    try:
        with urllib.request.urlopen(req, timeout=timeout_sec) as resp:
            raw = resp.read().decode("utf-8")
    except urllib.error.HTTPError as exc:
        body = ""
        try:
            body = exc.read().decode("utf-8", errors="replace")[:500]
        except Exception:
            pass
        raise RuntimeError(f"HTTP {exc.code} from {url}: {body}") from exc
    except urllib.error.URLError as exc:
        raise RuntimeError(f"Request to {url} failed: {exc.reason}") from exc
    except TimeoutError as exc:
        raise RuntimeError(f"Request to {url} timed out after {timeout_sec:g}s: {exc}") from exc
    try:
        parsed = json.loads(raw)
    except json.JSONDecodeError as exc:
        raise RuntimeError(f"Invalid JSON response from {url}: {exc}") from exc
    if not isinstance(parsed, dict):
        raise RuntimeError(f"Unexpected non-object JSON response from {url}")
    return parsed


def _tool_to_dict(tool: Any) -> dict[str, Any]:
    if isinstance(tool, dict):
        return {
            "name": str(tool["name"]),
            "description": str(tool.get("description") or ""),
            "input_schema": dict(tool.get("input_schema") or tool.get("inputSchema") or {"type": "object", "properties": {}}),
        }
    return {
        "name": str(tool.name),
        "description": str(getattr(tool, "description", "") or ""),
        "input_schema": dict(getattr(tool, "input_schema", None) or {"type": "object", "properties": {}}),
    }


def _serialize_tool_output(payload: Any, text: str, is_error: bool) -> str:
    if is_error:
        encoded = text or json.dumps({"error": payload}, default=str)
    elif isinstance(payload, (dict, list)):
        encoded = json.dumps(payload, default=str)
    else:
        encoded = str(payload if payload is not None else text)
    if len(encoded) > 12_000:
        return encoded[:12_000] + "...[truncated]"
    return encoded


async def _run_anthropic_loop(
    ctx: TrajectoryContext,
    *,
    model: str,
    api_key: str,
    system_prompt: str,
    user_prompt: str,
    max_turns: int,
    timeout_sec: float,
    base_url: str | None,
) -> None:
    url = (base_url or "https://api.anthropic.com/v1/messages").rstrip("/")
    tool_defs = [
        {"name": d["name"], "description": d["description"], "input_schema": d["input_schema"]}
        for d in (_tool_to_dict(t) for t in ctx.tools)
    ]
    headers = {
        "x-api-key": api_key,
        "anthropic-version": "2023-06-01",
        "content-type": "application/json",
    }
    messages: list[dict[str, Any]] = [{"role": "user", "content": user_prompt}]
    for _ in range(max_turns):
        ctx.next_turn()
        req_body = {
            "model": model,
            "max_tokens": 2048,
            "system": system_prompt,
            "tools": tool_defs,
            "messages": messages,
        }
        ctx.prompt_chars += len(json.dumps(req_body))
        resp = _http_post_json(url, req_body, headers, timeout_sec=timeout_sec)
        blocks = resp.get("content") or []
        messages.append({"role": "assistant", "content": blocks})
        tool_uses = [b for b in blocks if isinstance(b, dict) and b.get("type") == "tool_use"]
        if not tool_uses:
            break
        results: list[dict[str, Any]] = []
        for tu in tool_uses:
            name = str(tu.get("name") or "")
            raw_input = tu.get("input")
            call_args = raw_input if isinstance(raw_input, dict) else {}
            res, payload = await ctx.call(name, call_args, new_turn=False)
            results.append({
                "type": "tool_result",
                "tool_use_id": str(tu.get("id") or ""),
                "content": _serialize_tool_output(payload, _extract_result_text(res), bool(res.is_error)),
                "is_error": bool(res.is_error),
            })
        messages.append({"role": "user", "content": results})


async def _run_openai_loop(
    ctx: TrajectoryContext,
    *,
    model: str,
    api_key: str,
    system_prompt: str,
    user_prompt: str,
    max_turns: int,
    timeout_sec: float,
    base_url: str | None,
) -> None:
    url = (base_url or "https://api.openai.com/v1/chat/completions").rstrip("/")
    tool_defs = [
        {
            "type": "function",
            "function": {
                "name": d["name"],
                "description": d["description"],
                "parameters": d["input_schema"],
            },
        }
        for d in (_tool_to_dict(t) for t in ctx.tools)
    ]
    headers = {
        "Authorization": f"Bearer {api_key}",
        "content-type": "application/json",
    }
    messages: list[dict[str, Any]] = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": user_prompt},
    ]
    for _ in range(max_turns):
        ctx.next_turn()
        req_body = {
            "model": model,
            "tools": tool_defs,
            "messages": messages,
        }
        ctx.prompt_chars += len(json.dumps(req_body))
        resp = _http_post_json(url, req_body, headers, timeout_sec=timeout_sec)
        choices = resp.get("choices") or []
        if not choices:
            break
        msg = choices[0].get("message") or {}
        messages.append(msg)
        tool_calls = msg.get("tool_calls") or []
        if not tool_calls:
            break
        for tc in tool_calls:
            fn = tc.get("function") or {}
            name = str(fn.get("name") or "")
            raw_args = fn.get("arguments")
            parse_error: str | None = None
            parsed_args: Any = None
            if isinstance(raw_args, str):
                if raw_args.strip():
                    try:
                        parsed_args = json.loads(raw_args)
                    except ValueError as exc:
                        parse_error = f"Invalid JSON arguments for tool {name!r}: {exc}"
                else:
                    parsed_args = {}
            elif isinstance(raw_args, dict):
                parsed_args = raw_args
            elif raw_args is None:
                parsed_args = {}
            else:
                parse_error = (
                    f"Invalid arguments for tool {name!r}: expected JSON object, got {type(raw_args).__name__}"
                )

            if parse_error is None and not isinstance(parsed_args, dict):
                parse_error = (
                    f"Invalid JSON arguments for tool {name!r}: expected JSON object, got {type(parsed_args).__name__}"
                )

            if parse_error is not None:
                ctx.calls.append({
                    "turn": ctx.turns,
                    "tool": name,
                    "arguments": {"_raw_arguments": raw_args},
                    "is_error": True,
                    "is_validation_error": True,
                    "expected_error": False,
                    "payload": {"error": parse_error},
                    "text": parse_error,
                    "content_types": ["text"],
                    "duration_ms": 0.0,
                })
                messages.append({
                    "role": "tool",
                    "tool_call_id": str(tc.get("id") or ""),
                    "content": json.dumps({"error": parse_error}),
                })
                continue

            res, payload = await ctx.call(name, parsed_args, new_turn=False)
            messages.append({
                "role": "tool",
                "tool_call_id": str(tc.get("id") or ""),
                "content": _serialize_tool_output(payload, _extract_result_text(res), bool(res.is_error)),
            })


async def _run_gemini_loop(
    ctx: TrajectoryContext,
    *,
    model: str,
    api_key: str,
    system_prompt: str,
    user_prompt: str,
    max_turns: int,
    timeout_sec: float,
    base_url: str | None,
) -> None:
    url = base_url or f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent"
    fn_decls = [
        {
            "name": d["name"],
            "description": d["description"],
            "parametersJsonSchema": d["input_schema"],
        }
        for d in (_tool_to_dict(t) for t in ctx.tools)
    ]
    headers = {
        "x-goog-api-key": api_key,
        "content-type": "application/json",
    }
    contents: list[dict[str, Any]] = [
        {"role": "user", "parts": [{"text": user_prompt}]},
    ]
    for _ in range(max_turns):
        ctx.next_turn()
        req_body = {
            "systemInstruction": {"parts": [{"text": system_prompt}]},
            "tools": [{"functionDeclarations": fn_decls}],
            "contents": contents,
        }
        ctx.prompt_chars += len(json.dumps(req_body))
        resp = _http_post_json(url, req_body, headers, timeout_sec=timeout_sec)
        candidates = resp.get("candidates") or []
        if not candidates:
            break
        content = candidates[0].get("content") or {}
        parts = content.get("parts") or []
        contents.append({"role": "model", "parts": parts})
        fn_calls = [p["functionCall"] for p in parts if isinstance(p, dict) and isinstance(p.get("functionCall"), dict)]
        if not fn_calls:
            break
        response_parts: list[dict[str, Any]] = []
        for fc in fn_calls:
            name = str(fc.get("name") or "")
            raw_args = fc.get("args")
            call_args = raw_args if isinstance(raw_args, dict) else {}
            res, payload = await ctx.call(name, call_args, new_turn=False)
            response_parts.append({
                "functionResponse": {
                    "name": name,
                    "response": {
                        "is_error": bool(res.is_error),
                        "result": _serialize_tool_output(payload, _extract_result_text(res), bool(res.is_error)),
                    },
                }
            })
        contents.append({"role": "user", "parts": response_parts})


# ---------------------------------------------------------------------------
# Core isolated scenario runner & scorecard aggregation
# ---------------------------------------------------------------------------


def _select_scenarios(scenario_ids: list[str] | None) -> list[TrajectoryScenario]:
    if not scenario_ids:
        return list(TRAJECTORY_SCENARIOS)
    unknown = sorted(set(scenario_ids) - set(SCENARIO_BY_ID))
    if unknown:
        raise ValueError(f"Unknown scenario id(s): {unknown}. Available: {[s.id for s in TRAJECTORY_SCENARIOS]}")
    wanted = set(scenario_ids)
    return [s for s in TRAJECTORY_SCENARIOS if s.id in wanted]


def _compute_call_metrics(calls: list[dict[str, Any]]) -> tuple[int, int, int, float]:
    """Return `(tool_calls, non_probe_calls, validation_errors, first_try_success_rate)`."""
    total_calls = len(calls)
    val_errors = sum(1 for c in calls if c["is_validation_error"])
    non_probe = [c for c in calls if not c["expected_error"]]
    if not non_probe:
        return total_calls, 0, val_errors, 1.0
    # Group non-probe calls by (tool, action) to count first-try accuracy cleanly.
    ok_non_probe = sum(1 for c in non_probe if not c["is_error"])
    rate = round(ok_non_probe / len(non_probe), 4)
    return total_calls, len(non_probe), val_errors, rate


def _run_scenario(
    scenario: TrajectoryScenario,
    *,
    mode: Literal["offline", "live_llm"],
    provider: str | None = None,
    model: str | None = None,
    api_key: str | None = None,
    max_turns: int = 10,
    timeout_sec: float = 60.0,
    base_url: str | None = None,
) -> dict[str, Any]:
    import anyio
    from mcp.client import Client

    from . import (
        factory_patches,
        flp_transaction,
        job_manager,
        project_sync,
        server as server_mod,
        session_console,
        variations,
    )
    from .tools import project as project_tools

    start = time.perf_counter()
    passed = False
    error: str | None = None
    details: dict[str, Any] = {}
    ctx: TrajectoryContext | None = None

    with tempfile.TemporaryDirectory(prefix="flmcp_eval_", ignore_cleanup_errors=True) as raw_tmp:
        tmp = Path(raw_tmp).resolve()
        isolation: dict[str, str | None] = {k: None for k in _ISOLATED_ENV_KEYS}
        isolation.update({
            "FLMCP_BRIDGE_DIR": str(tmp / "_bridge"),
            "FLMCP_PLUGIN_MAP_CACHE": str(tmp / "_plugin_maps.json"),
            "FLMCP_PATCH_STORE_DIR": str(tmp / "_patches"),
            "FLMCP_PATCH_MINE_DB": str(tmp / "_patch_mine.sqlite3"),
            "FLMCP_CHECKPOINT_DIR": str(tmp / "_checkpoints"),
            "FLMCP_SAMPLE_INDEX_DB": str(tmp / "_samples.sqlite3"),
            "FLMCP_MAC_REG_XML": str(tmp / "_reg.xml"),
            "FLMCP_USER_DATA_DIR": str(tmp / "_user_data"),
            "FLMCP_PROFILE_PATH": str(tmp / "_profile.json"),
            "FLMCP_STATE_DIR": str(tmp / "_state"),
            "FLMCP_PERSIST_STATE": "0",
            "FLMCP_JOURNAL_PERSIST": "0",
            "FLMCP_TOOLSETS": "compact",
            "FLMCP_DISABLE_TOOLS": None,
            "FLMCP_ALLOWED_DIRS": str(tmp),
        })
        if scenario.env_overrides is not None:
            isolation.update(scenario.env_overrides(tmp))

        # Snapshot process-wide singletons so every scenario is hermetic and leaves no state behind.
        prev_tx_mgr = project_tools._TX_MANAGER
        with variations._STORE_LOCK:
            prev_takes_store = variations._STORE
        with job_manager._default_lock:
            prev_job_mgr = job_manager._default
        with project_sync._default_lock:
            prev_sync_tracker = project_sync._default
        with session_console._TELEMETRY_LOCK:
            prev_telemetry = copy.deepcopy(session_console._TELEMETRY)
            prev_sync_state = copy.deepcopy(session_console._SYNC_STATE)
        with server_mod._DURABLE_STATE_LOCK:
            prev_durable_cfg = server_mod._DURABLE_STATE_CONFIG

        ctx = TrajectoryContext(scenario_id=scenario.id, tmp=tmp)

        with _env(**isolation):
            try:
                project_tools._TX_MANAGER = flp_transaction.default_manager(persist_pending=False)
                with variations._STORE_LOCK:
                    variations._STORE = variations.TakesStore(persist=False)
                with job_manager._default_lock:
                    job_manager._default = job_manager.BackgroundJobManager(max_workers=2, persist=False)
                with project_sync._default_lock:
                    project_sync._default = None
                with server_mod._DURABLE_STATE_LOCK:
                    server_mod._DURABLE_STATE_CONFIG = (False, None)
                session_console.clear_telemetry()

                with contextlib.ExitStack() as stack:
                    # Offline safety: never block on or interfere with a host FL Studio instance.
                    stack.enter_context(_patched(project_tools, "_fl_closed", lambda: True))
                    if scenario.use_mock_bridge:
                        ctx.mock_bridge = InMemoryMockBridge()
                        _patch_mock_bridge(stack, ctx.mock_bridge)
                    if scenario.setup is not None:
                        scenario.setup(ctx)
                    if scenario.extra_patches is not None:
                        scenario.extra_patches(ctx, stack)

                    async def _execute() -> None:
                        app = server_mod.build_app()
                        async with Client(app) as client:
                            ctx.client = client
                            tools = (await client.list_tools()).tools
                            ctx.tools = list(tools)
                            ctx.schema_chars = len(
                                json.dumps([t.model_dump(mode="json", exclude_none=True) for t in tools])
                            )
                            user_prompt = scenario.prompt(ctx)
                            if mode == "offline":
                                ctx.prompt_chars = len(user_prompt) + ctx.schema_chars
                                await scenario.offline_script(ctx)
                            else:
                                sys_prompt = (
                                    "You are an expert FL Studio producer controlling fLMCP in compact mode. "
                                    "Use the 15 provided MCP tools accurately to fulfill the user's request.\n\n"
                                    + str(getattr(app, "instructions", "") or "")
                                )
                                assert provider is not None and model is not None and api_key is not None
                                if provider == "anthropic":
                                    await _run_anthropic_loop(
                                        ctx, model=model, api_key=api_key, system_prompt=sys_prompt,
                                        user_prompt=user_prompt, max_turns=max_turns,
                                        timeout_sec=timeout_sec, base_url=base_url,
                                    )
                                elif provider == "openai":
                                    await _run_openai_loop(
                                        ctx, model=model, api_key=api_key, system_prompt=sys_prompt,
                                        user_prompt=user_prompt, max_turns=max_turns,
                                        timeout_sec=timeout_sec, base_url=base_url,
                                    )
                                elif provider == "gemini":
                                    await _run_gemini_loop(
                                        ctx, model=model, api_key=api_key, system_prompt=sys_prompt,
                                        user_prompt=user_prompt, max_turns=max_turns,
                                        timeout_sec=timeout_sec, base_url=base_url,
                                    )
                                else:
                                    raise ValueError(f"Unsupported provider: {provider!r}")

                    anyio.run(_execute)
                    details = scenario.verify(ctx) or {}
                    passed = True
            except Exception as exc:  # noqa: BLE001 - every failure becomes a structured scorecard row
                error = f"{type(exc).__name__}: {exc}"
                log.debug("Trajectory %s failed", scenario.id, exc_info=True)
            finally:
                try:
                    factory_patches.clear_cache()
                    with job_manager._default_lock:
                        cur_job_mgr = job_manager._default
                    if cur_job_mgr is not prev_job_mgr and cur_job_mgr is not None:
                        with cur_job_mgr._lock:
                            cur_job_mgr._persist = False
                        try:
                            cur_job_mgr.shutdown(wait=True)
                        except Exception:
                            log.debug("BackgroundJobManager shutdown error", exc_info=True)
                finally:
                    try:
                        with project_sync._default_lock:
                            cur_sync_tracker = project_sync._default
                            if cur_sync_tracker is not prev_sync_tracker and cur_sync_tracker is not None:
                                with cur_sync_tracker._lock:
                                    cur_sync_tracker._persist = False
                            project_sync._default = prev_sync_tracker
                    finally:
                        try:
                            with session_console._TELEMETRY_LOCK:
                                session_console._TELEMETRY.clear()
                                session_console._TELEMETRY.update(copy.deepcopy(prev_telemetry))
                                session_console._SYNC_STATE = copy.deepcopy(prev_sync_state)
                        finally:
                            with job_manager._default_lock:
                                job_manager._default = prev_job_mgr
                            with variations._STORE_LOCK:
                                variations._STORE = prev_takes_store
                            project_tools._TX_MANAGER = prev_tx_mgr
                            with server_mod._DURABLE_STATE_LOCK:
                                server_mod._DURABLE_STATE_CONFIG = prev_durable_cfg

    duration_ms = round((time.perf_counter() - start) * 1000.0, 1)
    calls = ctx.calls if ctx is not None else []
    tool_calls, non_probe_calls, val_errors, first_try = _compute_call_metrics(calls)
    routers_used = sorted({c["tool"] for c in calls if c["tool"] in COMPACT_ROUTER_NAMES})
    discovery_used = sorted({c["tool"] for c in calls if c["tool"] in DISCOVERY_TOOL_NAMES})
    return {
        "id": scenario.id,
        "category": scenario.category,
        "title": scenario.title,
        "passed": passed,
        "turns": ctx.turns if ctx is not None else 0,
        "tool_calls": tool_calls,
        "non_probe_calls": non_probe_calls,
        "validation_errors": val_errors,
        "first_try_success_rate": first_try,
        "schema_chars": ctx.schema_chars if ctx is not None else 0,
        "prompt_chars": ctx.prompt_chars if ctx is not None else 0,
        "duration_ms": duration_ms,
        "routers_used": routers_used,
        "discovery_tools_used": discovery_used,
        "details": details,
        "error": error,
    }


def _aggregate_report(
    rows: list[dict[str, Any]],
    *,
    mode: Literal["offline", "live_llm"],
    provider: str | None,
    model: str | None,
    total_duration_ms: float,
) -> dict[str, Any]:
    total = len(rows)
    passed = sum(1 for r in rows if r["passed"])
    failed = total - passed
    total_calls = sum(int(r["tool_calls"]) for r in rows)
    total_val_errs = sum(int(r["validation_errors"]) for r in rows)
    total_non_probe = sum(int(r["non_probe_calls"]) for r in rows)
    weighted_ok = sum(float(r["first_try_success_rate"]) * int(r["non_probe_calls"]) for r in rows)
    first_try_overall = round(weighted_ok / total_non_probe, 4) if total_non_probe > 0 else 1.0
    avg_turns = round(sum(int(r["turns"]) for r in rows) / total, 2) if total > 0 else 0.0
    total_prompt_chars = sum(int(r["prompt_chars"]) for r in rows)
    schema_chars = max((int(r["schema_chars"]) for r in rows), default=0)
    routers_covered = sorted({rt for r in rows for rt in r["routers_used"]})
    discovery_covered = sorted({dt for r in rows for dt in r["discovery_tools_used"]})
    return {
        "ok": total > 0 and passed == total,
        "mode": mode,
        "provider": provider,
        "model": model,
        "version": __version__,
        "total": total,
        "passed": passed,
        "failed": failed,
        "pass_rate": round(passed / total, 4) if total else 0.0,
        "pass_rate_pct": round(100.0 * passed / total, 1) if total else 0.0,
        "first_try_success_rate": first_try_overall,
        "first_try_tool_accuracy": first_try_overall,
        "avg_turns": avg_turns,
        "total_tool_calls": total_calls,
        "total_validation_errors": total_val_errs,
        "total_prompt_chars": total_prompt_chars,
        "schema_chars": schema_chars,
        "total_duration_ms": round(total_duration_ms, 1),
        "routers_covered": routers_covered,
        "discovery_tools_covered": discovery_covered,
        "per_scenario": rows,
    }


def run_offline_trajectories(scenario_ids: list[str] | None = None) -> dict[str, Any]:
    """Run deterministic offline producer trajectories through real compact MCP tools."""
    selected = _select_scenarios(scenario_ids)
    t0 = time.perf_counter()
    rows = [_run_scenario(s, mode="offline") for s in selected]
    return _aggregate_report(
        rows,
        mode="offline",
        provider=None,
        model=None,
        total_duration_ms=(time.perf_counter() - t0) * 1000.0,
    )


def run_live_llm_trajectories(
    provider: Literal["anthropic", "openai", "gemini"],
    model: str | None = None,
    *,
    scenario_ids: list[str] | None = None,
    api_key: str | None = None,
    max_turns: int = 10,
    timeout_sec: float = 60.0,
    base_url: str | None = None,
) -> dict[str, Any]:
    """Run real LLM multi-turn tool-use trajectories against the real compact MCP server."""
    prov = str(provider).strip().lower()
    if prov not in DEFAULT_PROVIDER_MODELS:
        raise ValueError(f"Unsupported provider {provider!r}; choose from {sorted(DEFAULT_PROVIDER_MODELS)}")
    if isinstance(max_turns, bool) or not isinstance(max_turns, int) or max_turns < 1:
        raise ValueError("max_turns must be an integer >= 1")
    if (
        isinstance(timeout_sec, bool)
        or not isinstance(timeout_sec, (int, float))
        or not math.isfinite(timeout_sec)
        or timeout_sec <= 0
    ):
        raise ValueError("timeout_sec must be a positive finite number")
    resolved_model = (model or DEFAULT_PROVIDER_MODELS[prov]).strip()
    resolved_key = api_key
    if not resolved_key:
        for env_name in _PROVIDER_API_KEY_ENVS[prov]:
            val = os.environ.get(env_name, "").strip()
            if val:
                resolved_key = val
                break
    if not resolved_key:
        envs = " or ".join(_PROVIDER_API_KEY_ENVS[prov])
        raise ValueError(f"API key required for provider {prov!r}: pass api_key=... or set {envs}")

    selected = _select_scenarios(scenario_ids)
    t0 = time.perf_counter()
    rows = [
        _run_scenario(
            s,
            mode="live_llm",
            provider=prov,
            model=resolved_model,
            api_key=resolved_key,
            max_turns=max_turns,
            timeout_sec=timeout_sec,
            base_url=base_url,
        )
        for s in selected
    ]
    return _aggregate_report(
        rows,
        mode="live_llm",
        provider=prov,
        model=resolved_model,
        total_duration_ms=(time.perf_counter() - t0) * 1000.0,
    )


def format_eval_markdown(report: dict[str, Any]) -> str:
    """Render a concise Markdown scorecard table for an agent trajectory eval report."""
    mode = report.get("mode", "offline")
    if mode == "live_llm":
        header = f"## fLMCP Agent Trajectory Eval — {report.get('provider')}/{report.get('model')} (v{report.get('version', '?')})"
    else:
        header = f"## fLMCP Agent Trajectory Eval — Offline Compact Mode (v{report.get('version', '?')})"
    lines = [
        header,
        "",
        f"**{report['passed']}/{report['total']} trajectories passed ({report['pass_rate_pct']:.1f}%)** | "
        f"1st-try accuracy: **{report['first_try_tool_accuracy'] * 100:.1f}%** | "
        f"Avg turns: **{report['avg_turns']:.2f}** | "
        f"Compact schema: **{report['schema_chars']:,} chars** | "
        f"Routers: **{len(report.get('routers_covered') or [])}/11** | "
        f"Discovery: **{len(report.get('discovery_tools_covered') or [])}/4** | "
        f"Time: **{report['total_duration_ms'] / 1000.0:.2f} s**",
        "",
        "| Scenario | Status | Turns | Calls | 1st-Try | Val Err | Routers | Time |",
        "| --- | :---: | ---: | ---: | ---: | ---: | --- | ---: |",
    ]
    for row in report.get("per_scenario") or []:
        mark = "PASS" if row["passed"] else "FAIL"
        routers = ", ".join(row.get("routers_used") or row.get("discovery_tools_used") or ["-"])
        lines.append(
            f"| `{row['id']}` | {mark} | {row['turns']} | {row['tool_calls']} | "
            f"{row['first_try_success_rate'] * 100:.0f}% | {row['validation_errors']} | "
            f"{routers} | {row['duration_ms']:.0f} ms |"
        )
    failures = [r for r in (report.get("per_scenario") or []) if not r["passed"]]
    if failures:
        lines += ["", "### Failures", ""]
        for row in failures:
            err = str(row.get("error") or "").replace("\n", " ")
            lines.append(f"- `{row['id']}`: {err}")
    return "\n".join(lines) + "\n"


def strict_exit_code(report: dict[str, Any]) -> int:
    """Exit code for `--strict`: 0 only when at least one scenario ran and 100% passed."""
    return 0 if report.get("total", 0) > 0 and report.get("failed", 0) == 0 else 1


__all__ = [
    "COMPACT_ROUTER_NAMES",
    "DEFAULT_PROVIDER_MODELS",
    "DISCOVERY_TOOL_NAMES",
    "SCENARIO_BY_ID",
    "TRAJECTORY_SCENARIOS",
    "InMemoryMockBridge",
    "TrajectoryContext",
    "TrajectoryFailure",
    "TrajectoryScenario",
    "format_eval_markdown",
    "run_live_llm_trajectories",
    "run_offline_trajectories",
    "strict_exit_code",
]
