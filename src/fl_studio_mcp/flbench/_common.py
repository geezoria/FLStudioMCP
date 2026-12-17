"""Shared helpers, constants, and fixtures for the FLBench offline benchmark suite.

Heavy dependencies (numpy, scipy, soundfile, librosa) are imported lazily inside
the helpers/tasks that need them, and this module never writes to stdout.
"""

from __future__ import annotations

import contextlib
import json
import math
import os
import struct
import wave
from collections.abc import Callable, Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import Any

CATEGORIES: tuple[str, ...] = (
    "discovery",
    "composition",
    "flp_compiler",
    "stems_remix",
    "mixing_audio",
    "sound_design",
    "sample_library",
    "reliability",
    "v1_compiler",
    "v1_production",
    "v11_binary",
    "v11_studio",
    "v11_ux_platform",
    "v12_hardening",
)

CATEGORY_TITLES: dict[str, str] = {
    "discovery": "Tool discovery & routing",
    "composition": "Composition intelligence",
    "flp_compiler": "FLP compiler",
    "stems_remix": "Stems & remix",
    "mixing_audio": "Mixing & audio analysis",
    "sound_design": "Sound design",
    "sample_library": "Sample library",
    "reliability": "Reliability & release",
    "v1_compiler": "v1.0 Patch Mine, transactions & scores",
    "v1_production": "v1.0 synth, drums, mastering & console",
    "v11_binary": "v1.1 binary links, routing, surgical FLP & MIDI",
    "v11_studio": "v1.1 arranger, kit builder, takes, vocals & balance",
    "v11_ux_platform": "v1.1 rich media, jobs, console 2.0, setup & DNA",
    "v12_hardening": "v1.2 factory grafting, sandbox, durable state, DPI & assets",
}

# Env vars that point engines at per-task scratch locations (set for every task, then restored).
_ISOLATED_ENV: tuple[str, ...] = (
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


class BenchmarkFailure(AssertionError):
    """A benchmark expectation did not hold."""


@dataclass(frozen=True)
class BenchmarkTask:
    """One deterministic benchmark task. `run(tmp_dir)` returns details or raises."""

    id: str
    category: str
    title: str
    run: Callable[[Path], dict[str, Any]]


def _task(id: str, category: str, title: str, fn: Callable[[Path], dict[str, Any]]) -> BenchmarkTask:
    return BenchmarkTask(id=id, category=category, title=title, run=fn)


def _check(cond: Any, message: str) -> None:
    if not cond:
        raise BenchmarkFailure(message)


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


def _run_mcp(toolsets: str, fn: Callable[[Any], Any]) -> Any:
    """Run `await fn(client)` against an in-memory MCP client of `build_app()`."""
    import anyio
    from mcp.client import Client

    from ..server import build_app

    async def main() -> Any:
        async with Client(build_app()) as client:
            return await fn(client)

    with _env(FLMCP_TOOLSETS=toolsets, FLMCP_DISABLE_TOOLS=None):
        return anyio.run(main)


def _result_text(res: Any) -> str:
    parts = []
    for item in getattr(res, "content", None) or []:
        parts.append(str(getattr(item, "text", "") or ""))
    return "\n".join(parts)


def _schema_chars(tools: list[Any]) -> int:
    return len(json.dumps([t.model_dump(mode="json", exclude_none=True) for t in tools]))


def _write_wav16(path: Path, samples: list[float], sr: int = 22050) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        raw = bytearray()
        for s in samples:
            raw.extend(struct.pack("<h", max(-32767, min(32767, int(round(s * 32767.0))))))
        wf.writeframes(bytes(raw))
    return path


def _sine(freq: float, dur: float, sr: int = 22050, amp: float = 0.8, decay: float = 0.0) -> list[float]:
    n = int(dur * sr)
    return [amp * math.exp(-decay * (i / sr)) * math.sin(2.0 * math.pi * freq * (i / sr)) for i in range(n)]


def _noise_burst(dur: float, sr: int = 22050, amp: float = 0.7) -> list[float]:
    out = []
    state = 1234567
    for i in range(int(dur * sr)):
        state = (1103515245 * state + 12345) & 0x7FFFFFFF
        val = ((state / 0x7FFFFFFF) * 2.0 - 1.0) * (1.0 if i % 2 == 0 else -1.0)
        out.append(amp * math.exp(-12.0 * (i / sr)) * val)
    return out


def _am_f_c_g() -> list[dict[str, Any]]:
    out = []
    for bar, midis in ((0.0, [57, 60, 64]), (1.0, [53, 57, 60]), (2.0, [48, 52, 55]), (3.0, [55, 59, 62])):
        for m in midis:
            out.append({"midi": m, "time_bars": bar, "duration_bars": 0.95, "velocity": 0.8})
    return out


def _write_synthetic_mix(path: Path, *, sr: int = 22050, seconds: float = 2.0) -> Path:
    """Stereo mix: 80 Hz sub, 880 Hz centre tone, ±330 Hz side pad and noise bursts every 0.25 s."""
    import numpy as np
    import soundfile as sf

    n = int(sr * seconds)
    t = np.arange(n, dtype=np.float32) / sr
    bass = 0.35 * np.sin(2.0 * math.pi * 80.0 * t)
    vocal = 0.28 * np.sin(2.0 * math.pi * 880.0 * t)
    pad = 0.22 * np.sin(2.0 * math.pi * 330.0 * t)
    drums = np.zeros(n, dtype=np.float32)
    rng = np.random.default_rng(7)
    for beat_i in range(int(seconds * 4)):
        idx = int(beat_i * 0.25 * sr)
        burst_len = min(int(0.015 * sr), n - idx)
        if burst_len > 0:
            env = np.exp(-np.linspace(0.0, 6.0, burst_len)).astype(np.float32)
            drums[idx : idx + burst_len] += 0.65 * env * rng.standard_normal(burst_len).astype(np.float32)
    left = bass + vocal + pad + drums
    right = bass + vocal - pad + drums
    stereo = np.clip(np.stack([left, right], axis=1), -0.95, 0.95).astype(np.float32)
    sf.write(str(path), stereo, sr, subtype="PCM_24")
    return path


def _fake_loudness(
    lufs: float = -12.5,
    tp: float = -2.5,
    width: float = 0.48,
    low_corr: float = 0.8,
    sub: float = -4.0,
    bass: float = -3.0,
    low_mid: float = -10.5,
    mid: float = -10.0,
    high_mid: float = -11.0,
    air: float = -13.0,
) -> dict[str, Any]:
    rel = {"Sub": sub, "Bass": bass, "Low-Mid": low_mid, "Mid": mid, "High-Mid": high_mid, "Air": air}
    return {
        "integrated_lufs": lufs,
        "true_peak_dbtp": tp,
        "width_side_mid": width,
        "low_end_correlation": low_corr,
        "bands": {k: {"rms_dbfs": lufs + v, "relative_db": v} for k, v in rel.items()},
    }


def _serum_inventory() -> list[dict[str, Any]]:
    rows = [
        ("Master Vol", 0.75, "-3.0 dB"), ("Osc A Level", 0.80, "80%"), ("Osc A Detune", 0.25, "0.25"),
        ("Osc A WT Pos", 0.40, "40%"), ("Osc A Coarse", 0.50, "0 st"), ("Sub Osc Level", 0.30, "30%"),
        ("Noise Level", 0.10, "10%"), ("Filter 1 Cutoff", 0.50, "1.2 kHz"), ("Filter 1 Resonance", 0.20, "20%"),
        ("Filter 1 Drive", 0.10, "10%"), ("Filter Env Amt", 0.30, "30%"), ("Filter Attack", 0.40, "40 ms"),
        ("LFO Cutoff Mod", 0.10, "10%"), ("Env 1 Attack", 0.10, "5 ms"), ("Env 1 Decay", 0.50, "300 ms"),
        ("Env 1 Sustain", 0.70, "70%"), ("Env 1 Release", 0.35, "220 ms"), ("Portamento Time", 0.05, "10 ms"),
        ("Distortion Drive", 0.15, "15%"), ("Chorus Mix", 0.10, "10%"), ("Delay Mix", 0.10, "10%"),
        ("Reverb Mix", 0.15, "15%"), ("Stereo Width", 0.50, "100%"),
    ]
    return [{"idx": i, "name": n, "value": v, "value_string": s} for i, (n, v, s) in enumerate(rows)]


class _FakeSynthClient:
    """Bridge stand-in that exposes a Serum-like parameter inventory."""

    def __init__(self, plugin_name: str = "Serum") -> None:
        self.plugin_name = plugin_name
        self.params = [dict(p) for p in _serum_inventory()]

    def call(self, action: str, **p: Any) -> dict[str, Any]:
        if action == "plugins.name":
            return {"name": self.plugin_name}
        if action == "plugins.paramCount":
            return {"count": len(self.params)}
        if action == "plugins.params":
            off = p.get("offset", 0)
            lim = p.get("limit", 128)
            return {"params": self.params[off : off + lim]}
        if action == "plugins.getParam":
            row = self.params[p["param"]]
            return {"value": row["value"], "value_string": row["value_string"]}
        return {"ok": True}

    def call_batch(self, actions: list[tuple[str, dict[str, Any]]]) -> list[dict[str, Any]]:
        out = []
        for act, p in actions:
            if act == "plugins.getParam":
                row = self.params[p["param"]]
                out.append({"ok": True, "result": {"value": row["value"], "value_string": row["value_string"]}})
            elif act == "plugins.setParam":
                self.params[p["param"]]["value"] = float(p["value"])
                out.append({"ok": True, "result": {}})
            else:
                out.append({"ok": True, "result": {}})
        return out


def _mapped_serum() -> dict[str, Any]:
    from .. import sound_design

    inv = _serum_inventory()
    classified = sound_design.classify_parameters(inv)
    controls = {name: {**info, "value": inv[info["idx"]]["value"]} for name, info in classified.items()}
    return {"plugin": "Serum", "controls": controls}


def _repo_root() -> Path:
    return Path(__file__).resolve().parents[3]


def _src_dir() -> Path:
    return Path(__file__).resolve().parents[2]


def _fl_container(events: bytes, *, fmt: int = 0, channel_count: int = 0, ppq: int = 96) -> bytes:
    """Wrap FL events in the `FLhd`/`FLdt` container used by .flp, .fst and .fsc files."""
    return (
        b"FLhd" + struct.pack("<IHHH", 6, fmt, channel_count, ppq)
        + b"FLdt" + struct.pack("<I", len(events)) + events
    )


def _flp_body(raw: bytes) -> bytes:
    pos = raw.index(b"FLdt")
    size = struct.unpack_from("<I", raw, pos + 4)[0]
    return raw[pos + 8 : pos + 8 + size]


def _build_demo_flp(out: Path, **extra: Any) -> dict[str, Any]:
    from .. import flp_builder

    kwargs: dict[str, Any] = {
        "tempo": 140.0,
        "title": "FLBench Sketch",
        "channels": [
            {"name": "Kick", "kind": "sampler", "sample_path": r"D:\Kits\kick_01.wav", "mixer_track": 1},
            {"name": "808 Sub", "kind": "sampler", "sample_path": r"D:\Kits\808_F#.wav", "mixer_track": 2},
        ],
        "patterns": [
            {
                "index": 1,
                "name": "808 Glide",
                "notes": [
                    {"channel": 0, "midi": 60, "start_bar": 0.0, "length_bars": 0.25, "velocity": 0.95},
                    {"channel": 1, "midi": 42, "start_bar": 0.0, "length_bars": 1.0, "velocity": 0.9},
                    {"channel": 1, "midi": 54, "start_bar": 0.875, "length_bars": 0.125, "slide": True, "color": 3},
                ],
            }
        ],
        "sections": [{"name": "Drop", "bars": 8, "patterns": [1]}],
        "dry_run": False,
    }
    kwargs.update(extra)
    return flp_builder.build_flp(out, **kwargs)


def strict_exit_code(report: dict[str, Any]) -> int:
    """`--strict` status: 1 when any task failed or the filters selected no task at all."""
    return 1 if report["failed"] > 0 or report["total"] == 0 else 0
