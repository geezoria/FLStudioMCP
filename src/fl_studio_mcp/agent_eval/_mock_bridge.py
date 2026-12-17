"""Shared eval constants, isolation helpers, stdlib fixture builders, and `InMemoryMockBridge`.

Pure standard library. Python 3.10+ compatible. Never imports heavy audio deps
eagerly and never prints to stdout.
"""

from __future__ import annotations

import contextlib
import math
import os
import struct
import wave
from collections.abc import Iterator
from pathlib import Path
from typing import Any

from .. import __version__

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
        raw.extend(struct.pack(
            "<hh",
            int(round(max(-1.0, min(1.0, lv)) * 32767.0)),
            int(round(max(-1.0, min(1.0, rv)) * 32767.0)),
        ))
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
    from .. import flp_writer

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
        self.plugin_params: dict[tuple[str, int, int], list[dict[str, Any]]] = {
            ("channel", ch, -1): self._default_plugin_params()
            for ch in self.plugin_name_by_channel
        }
        self.calls: list[tuple[str, dict[str, Any]]] = []

    @staticmethod
    def _default_plugin_params() -> list[dict[str, Any]]:
        return [
            {"idx": 0, "name": "Master Vol", "value": 0.75, "value_string": "-3.0 dB"},
            {"idx": 1, "name": "Osc A Level", "value": 0.80, "value_string": "80%"},
            {"idx": 2, "name": "Filter 1 Cutoff", "value": 0.50, "value_string": "1.2 kHz"},
            {"idx": 3, "name": "Filter 1 Resonance", "value": 0.25, "value_string": "25%"},
            {"idx": 4, "name": "Env 1 Attack", "value": 0.10, "value_string": "5 ms"},
            {"idx": 5, "name": "Env 1 Release", "value": 0.35, "value_string": "220 ms"},
            {"idx": 6, "name": "Reverb Mix", "value": 0.15, "value_string": "15%"},
        ]

    @staticmethod
    def _plugin_key(p: dict[str, Any]) -> tuple[str, int, int]:
        loc = str(p.get("location") or "channel")
        idx = int(p.get("index", 0))
        slot = -1 if loc == "channel" else int(p.get("slot", 0))
        return (loc, idx, slot)

    def _params_for(self, p: dict[str, Any]) -> list[dict[str, Any]]:
        key = self._plugin_key(p)
        if key not in self.plugin_params:
            self.plugin_params[key] = self._default_plugin_params()
        return self.plugin_params[key]

    @staticmethod
    def _param_row(plist: list[dict[str, Any]], pid: int) -> dict[str, Any]:
        if 0 <= pid < len(plist) and plist[pid].get("idx") == pid:
            return plist[pid]
        return next(r for r in plist if r.get("idx") == pid)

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
            key = self._plugin_key(p)
            return {"valid": key in self.plugin_params or (key[0] == "channel" and key[1] in self.plugin_name_by_channel)}
        if action == "plugins.name":
            key = self._plugin_key(p)
            if key[0] == "channel":
                return {"name": self.plugin_name_by_channel.get(key[1], "Serum")}
            return {"name": self.plugin_name_by_channel.get(key[1], "Fruity Reeverb 2")}
        if action == "plugins.paramCount":
            return {"count": len(self._params_for(p))}
        if action == "plugins.params":
            plist = self._params_for(p)
            off = int(p.get("offset", 0))
            lim = int(p.get("limit", 128))
            return {"total": len(plist), "params": [dict(r) for r in plist[off : off + lim]]}
        if action == "plugins.findParam":
            needle = str(p.get("name_contains") or "").lower()
            hits = [
                {"idx": r["idx"], "name": r["name"], "value": r["value"]}
                for r in self._params_for(p)
                if needle in r["name"].lower()
            ]
            return {"matches": hits}
        if action == "plugins.getParam":
            row = self._param_row(self._params_for(p), int(p["param"]))
            return {"value": row["value"], "value_string": row["value_string"]}
        if action == "plugins.setParam":
            row = self._param_row(self._params_for(p), int(p["param"]))
            val = float(p["value"])
            row["value"] = val
            row["value_string"] = f"{val * 100:.0f}%"
            return {"value": val, "value_string": row["value_string"]}
        if action == "plugins.setParamValue":
            row = self._param_row(self._params_for(p), int(p["param"]))
            target = str(p.get("target") or "")
            row["value_string"] = target
            return {"value": row["value"], "value_string": target, "target": target, "verified": True}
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
    from .. import bridge_client
    from ..tools import (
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
