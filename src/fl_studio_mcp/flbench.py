"""FLBench: fLMCP's offline engine self-test & benchmark suite.

65 deterministic tasks across 13 categories exercise the real engines (MCP
routing, composition, FLP compiler, stem separation, mixing, sound design,
sample library, reliability, v1.0 engines, and v1.1 binary linking/routing,
surgical FLP edits, MIDI-to-FLP, blueprint arranger, kit builder, takes,
vocal engine, role balancing, MCP media/jobs, Session Console 2.0, setup &
Style DNA) against synthetic data, each inside its own temporary directory.
No FL Studio is needed.

Heavy dependencies (numpy, scipy, soundfile, librosa) are imported lazily inside
the tasks that need them, and this module never writes to stdout.
"""

from __future__ import annotations

import contextlib
import json
import logging
import math
import os
import struct
import tempfile
import time
import wave
from collections.abc import Callable, Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from . import __version__

log = logging.getLogger(__name__)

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
}

# Env vars that point engines at per-task scratch locations (set for every task, then restored).
_ISOLATED_ENV = (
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


# --------------------------------------------------------------------------- helpers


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

    from .server import build_app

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
    from . import sound_design

    inv = _serum_inventory()
    classified = sound_design.classify_parameters(inv)
    controls = {name: {**info, "value": inv[info["idx"]]["value"]} for name, info in classified.items()}
    return {"plugin": "Serum", "controls": controls}


def _repo_root() -> Path:
    return Path(__file__).resolve().parents[2]


# --------------------------------------------------------------------------- discovery


def t_discovery_compact_budget(tmp: Path) -> dict[str, Any]:
    async def lst(client: Any) -> list[Any]:
        return list((await client.list_tools()).tools)

    compact = _run_mcp("compact", lst)
    full = _run_mcp("all", lst)
    c_chars, a_chars = _schema_chars(compact), _schema_chars(full)
    reduction = 1.0 - c_chars / a_chars
    _check(len(compact) <= 15, f"compact exposes {len(compact)} tools (> 15)")
    _check(len(full) >= 200, f"'all' exposes only {len(full)} tools")
    _check(reduction >= 0.85, f"schema reduction {reduction:.1%} < 85%")
    return {
        "compact_tools": len(compact),
        "all_tools": len(full),
        "compact_schema_chars": c_chars,
        "all_schema_chars": a_chars,
        "schema_reduction_pct": round(reduction * 100.0, 1),
    }


def t_discovery_router_dispatch(tmp: Path) -> dict[str, Any]:
    async def go(client: Any) -> Any:
        return await client.call_tool(
            "fl_compose", {"action": "analyze_musical_context", "args": {"notes": _am_f_c_g(), "bars": 4}}
        )

    res = _run_mcp("compact", go)
    _check(not res.is_error, f"fl_compose dispatch failed: {_result_text(res)[:200]}")
    summary = (res.structured_content or {}).get("progression_summary")
    _check(summary == "Am | F | C | G", f"progression_summary={summary!r}")
    return {"router": "fl_compose", "action": "analyze_musical_context", "progression_summary": summary}


def t_discovery_search_tools(tmp: Path) -> dict[str, Any]:
    async def go(client: Any) -> Any:
        return await client.call_tool("fl_search_tools", {"query": "sidechain"})

    res = _run_mcp("compact", go)
    _check(not res.is_error, "fl_search_tools failed")
    rows = (res.structured_content or {}).get("tools") or []
    hit = next((r for r in rows if r.get("name") == "mixer_setup_sidechain"), None)
    _check(hit is not None, "mixer_setup_sidechain not found")
    _check(hit.get("router") == "fl_mixer", f"router={hit.get('router')!r}")
    _check(hit.get("router_action") == "setup_sidechain", f"router_action={hit.get('router_action')!r}")
    return {"matches": len(rows), "router": hit["router"], "router_action": hit["router_action"]}


def t_discovery_enable_atomic(tmp: Path) -> dict[str, Any]:
    async def go(client: Any) -> dict[str, Any]:
        before = sorted(t.name for t in (await client.list_tools()).tools)
        bad_only = await client.call_tool("fl_enable_toolsets", {"enable": ["definitely_not_a_toolset"]})
        mixed = await client.call_tool("fl_enable_toolsets", {"enable": ["patterns", "definitely_not_a_toolset"]})
        after = sorted(t.name for t in (await client.list_tools()).tools)
        good = await client.call_tool("fl_enable_toolsets", {"enable": ["patterns"]})
        grown = sorted(t.name for t in (await client.list_tools()).tools)
        return {
            "before": before, "after": after, "grown": grown,
            "bad_only": bad_only, "mixed": mixed, "good": good,
        }

    out = _run_mcp("compact", go)
    for key in ("bad_only", "mixed"):
        res = out[key]
        rejected = res.is_error or (res.structured_content or {}).get("ok") is False
        _check(rejected, f"{key} target was not rejected: {_result_text(res)[:200]}")
    _check(out["before"] == out["after"], "rejected enable changed the tool list")
    _check(not out["good"].is_error and len(out["grown"]) > len(out["before"]), "valid enable did not add tools")
    return {
        "tools_before": len(out["before"]),
        "tools_after_rejected": len(out["after"]),
        "tools_after_valid_enable": len(out["grown"]),
    }


def t_discovery_bulk_redos(tmp: Path) -> dict[str, Any]:
    from .tools.mixer import _compile_bulk_pattern

    unsafe = ["(a+)+$", r"(a)\1", "a(?=b)", ".*a.*b", "(kick.*|snare).*"]
    blocked = 0
    for pat in unsafe:
        try:
            _compile_bulk_pattern(pat)
        except ValueError:
            blocked += 1
    _check(blocked == len(unsafe), f"only {blocked}/{len(unsafe)} unsafe patterns blocked")
    _compile_bulk_pattern("^Kick")  # a safe pattern still compiles

    async def flat(client: Any) -> Any:
        return await client.call_tool("mixer_bulk", {"action": "mute", "name_pattern": "(a+)+$"})

    async def compact(client: Any) -> Any:
        return await client.call_tool(
            "fl_mixer", {"action": "bulk", "args": {"action": "mute", "name_pattern": "(a+)+$"}}
        )

    with _env(FLMCP_BRIDGE_DIR=str(tmp / "bridge")):
        r_flat = _run_mcp("all", flat)
        r_compact = _run_mcp("compact", compact)
    for label, res in (("flat", r_flat), ("compact", r_compact)):
        _check(res.is_error and "unsafe" in _result_text(res).lower(), f"{label} path did not block the pattern")
    return {"unsafe_patterns_blocked": blocked, "flat_blocked": True, "compact_blocked": True}


# --------------------------------------------------------------------------- composition


def t_comp_key_chords(tmp: Path) -> dict[str, Any]:
    from . import compose_context

    ctx = compose_context.analyze_musical_context(_am_f_c_g(), bars=4)
    _check(ctx["ok"], "analysis failed")
    roots = [c["root"] for c in ctx["chords"]]
    quals = [c["quality"] for c in ctx["chords"]]
    _check(roots == ["A", "F", "C", "G"], f"roots={roots}")
    _check(quals == ["min", "maj", "maj", "maj"], f"qualities={quals}")
    _check(ctx["progression_summary"] == "Am | F | C | G", f"summary={ctx['progression_summary']!r}")
    _check(ctx["key"]["root"] in ("A", "C"), f"key={ctx['key']}")
    return {"key": ctx["key"].get("root"), "scale": ctx["key"].get("scale"), "progression": ctx["progression_summary"]}


def t_comp_bass_locked(tmp: Path) -> dict[str, Any]:
    from . import compose_context

    ctx = compose_context.analyze_musical_context(_am_f_c_g(), bars=4)
    kicks = [
        {"midi": 36, "time_bars": 0.0, "duration_bars": 0.125, "velocity": 1.0},
        {"midi": 36, "time_bars": 0.375, "duration_bars": 0.125, "velocity": 0.95},
        {"midi": 36, "time_bars": 0.625, "duration_bars": 0.125, "velocity": 0.9},
    ]
    bass = compose_context.compose_companion(ctx, role="bass_locked", kick_notes=kicks, bars=4, include_slides=True)
    _check(bass["ok"] and bass["note_count"] >= 12, f"note_count={bass.get('note_count')}")
    slides = [n for n in bass["notes"] if n.get("slide") is True]
    _check(slides, "no slide notes")
    expected_pcs = [9, 5, 0, 7]  # A, F, C, G
    for bar, pc in enumerate(expected_pcs):
        downbeat = [n for n in bass["notes"] if n["time_bars"] == float(bar) and not n.get("slide")]
        _check(downbeat and downbeat[0]["midi"] % 12 == pc, f"bar {bar} root is not pitch class {pc}")
    return {"note_count": bass["note_count"], "slides": len(slides), "roots_locked": "A F C G"}


def t_comp_countermelody(tmp: Path) -> dict[str, Any]:
    from . import compose_context

    lead = [{"midi": 64, "time_bars": float(b), "duration_bars": 0.5, "velocity": 0.8} for b in range(4)]
    lctx = compose_context.analyze_musical_context(lead, bars=4)
    counter = compose_context.compose_companion(lctx, role="countermelody", bars=4)
    _check(counter["ok"] and counter["note_count"] > 0, "no countermelody notes")
    offbeat = [n for n in counter["notes"] if (n["time_bars"] % 1.0) >= 0.45]
    _check(len(offbeat) == counter["note_count"], "countermelody notes overlap the lead")
    return {"note_count": counter["note_count"], "gap_fill_ratio": 1.0, "gaps_found": len(lctx.get("melodic_gaps") or [])}


def t_comp_drum_variation(tmp: Path) -> dict[str, Any]:
    from . import compose_context

    ctx = compose_context.analyze_musical_context(_am_f_c_g(), bars=4)
    base = [
        {"midi": 36, "time_bars": 0.0, "duration_bars": 0.0625, "velocity": 0.95},
        {"midi": 38, "time_bars": 0.25, "duration_bars": 0.0625, "velocity": 0.9},
        {"midi": 42, "time_bars": 0.125, "duration_bars": 0.0625, "velocity": 0.7},
    ]
    var = compose_context.compose_companion(ctx, role="drum_variation", drum_notes=base, bars=4)
    _check(var["ok"] and var["note_count"] > len(base) * 4, f"note_count={var.get('note_count')}")
    fill = [n for n in var["notes"] if n["midi"] == 38 and 3.75 <= n["time_bars"] < 4.0]
    _check(len(fill) >= 4, f"only {len(fill)} fill snares in bar 4")
    hats = [n for n in var["notes"] if n["midi"] == 42]
    _check(len(hats) > 4, f"only {len(hats)} hats (no rolls)")
    return {"note_count": var["note_count"], "bar4_fill_snares": len(fill), "hats": len(hats)}


def t_comp_transfer_groove(tmp: Path) -> dict[str, Any]:
    from . import compose_context

    src = [
        {"midi": 42, "time_bars": 0.0, "duration_bars": 0.05, "velocity": 0.95},
        {"midi": 42, "time_bars": 0.0625 + 0.015, "duration_bars": 0.05, "velocity": 0.40},
    ]
    tgt = [
        {"midi": 60, "time_bars": 0.0, "duration_bars": 0.05, "velocity": 0.80},
        {"midi": 62, "time_bars": 0.0625, "duration_bars": 0.05, "velocity": 0.80},
    ]
    res = compose_context.transfer_groove(src, tgt, timing_strength=1.0, velocity_strength=0.5)
    _check(res["ok"] and res["modified_count"] == 2, "groove was not applied")
    _check(abs(res["notes"][1]["time_bars"] - 0.0775) < 1e-4, "swing offset not transferred")
    _check(abs(res["notes"][1]["velocity"] - 0.60) < 0.01, "velocity not blended")
    mixed = [
        {"midi": 60, "position_ticks": 384, "length_ticks": 96, "velocity": 0.80, "pan": 0.25},
        {"midi": 64, "time": 8.0, "duration": 2.0, "velocity": 0.70},
        {"midi": 67, "start_bar": 1.5, "length_bars": 0.5, "velocity": 0.60, "muted": True, "release": 0.4},
    ]
    res2 = compose_context.transfer_groove(src, mixed, timing_strength=1.0, velocity_strength=0.0)
    by = {n["midi"]: n for n in res2["notes"]}
    _check(len(res2["notes"]) == 3, "notes were dropped")
    _check(abs(by[60]["time_bars"] - 1.0) < 0.02 and by[60]["pan"] == 0.25, "tick note lost position or pan")
    _check(abs(by[60]["duration_bars"] - 0.25) < 1e-4, "tick length not converted")
    _check(abs(by[64]["time_bars"] - 2.0) < 0.02 and abs(by[64]["duration_bars"] - 0.5) < 1e-4, "beat note moved")
    _check(by[67]["muted"] is True and by[67]["time_bars"] == 1.5 and by[67]["release"] == 0.4, "muted note changed")
    return {"modified_count": res["modified_count"], "preserved_fields": ["muted", "pan", "release"]}


# --------------------------------------------------------------------------- flp compiler


def _build_demo_flp(out: Path, **extra: Any) -> dict[str, Any]:
    from . import flp_builder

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


def t_flp_roundtrip(tmp: Path) -> dict[str, Any]:
    from . import flp_parser

    out = tmp / "sketch.flp"
    res = _build_demo_flp(out)
    _check(res["ok"] and out.is_file(), "build failed")
    parsed = flp_parser.inspect_flp(out)
    _check(parsed["ok"], "inspect failed")
    _check(not parsed["warnings"], f"warnings: {parsed['warnings']}")
    _check(parsed["tempo"] == 140.0, f"tempo={parsed['tempo']}")
    _check(parsed["channels"][0]["sample_path"] == r"D:\Kits\kick_01.wav", "sample path lost")
    _check(parsed["channels"][1]["mixer_track"] == 2, "mixer routing lost")
    p1 = parsed["patterns"][0]
    _check(p1["note_count"] == 3 and p1["notes"][2]["slide"] is True, "notes or slide flag lost")
    return {"bytes": out.stat().st_size, "channels": len(parsed["channels"]), "notes": p1["note_count"], "warnings": 0}


def t_flp_binary_invariants(tmp: Path) -> dict[str, Any]:
    from . import flp_builder, flp_parser

    out = tmp / "standalone_audio_clip.flp"
    res = flp_builder.build_flp(
        out,
        tempo=140.0,
        channels=[{"name": "Drums", "kind": "audio_clip", "sample_path": str(tmp / "drums.wav"), "mixer_track": 1}],
        placements=[{"channel": 0, "track": 1, "start_bar": 1.0, "length_bars": 4.0}],
        track_names={"1": "Drums"},
        mixer_tracks={"1": "Drums"},
        dry_run=False,
    )
    _check(res["ok"], "build failed")
    raw = out.read_bytes()
    dlen = struct.unpack_from("<I", raw, 18)[0]
    evs = list(flp_parser._iter_raw_events(raw[22 : 22 + dlen]))
    keys = {k for k, _, _ in evs}
    for k in (159, 215, 219, 237):
        _check(k in keys, f"event {k} missing")
    ev9 = next(d for k, d, _ in evs if k == 9)
    ev10 = next(d for k, d, _ in evs if k == 10)
    _check(ev9 == b"\x01" and ev10 == b"\x01", "Song Mode events are not 1")
    ev103 = struct.unpack("<H", next(d for k, d, _ in evs if k == 103))[0]
    ev236 = [d for k, d, _ in evs if k == 236]
    _check(ev103 == len(ev236) == 18, f"mixer tracks ev103={ev103}, ev236={len(ev236)}")
    tracks = [d for k, d, _ in evs if k == 238]
    _check(tracks and all(len(d) == 70 for d in tracks), f"track event sizes {sorted({len(d) for d in tracks})}")
    ev233 = next(d for k, d, _ in evs if k == 233)
    _check(len(ev233) == 80, f"clip record is {len(ev233)} bytes")
    offsets = struct.unpack_from("<ff", ev233, 24)
    _check(offsets == (-1.0, -1.0), f"audio clip offsets {offsets}")
    return {"mixer_tracks": ev103, "track_events": len(tracks), "track_bytes": 70, "clip_offsets": list(offsets)}


def t_flp_arrange_cow(tmp: Path) -> dict[str, Any]:
    from . import flp_parser, flp_writer

    src = tmp / "base.flp"
    _build_demo_flp(src, sections=None)
    original = src.read_bytes()
    out = tmp / "arranged.flp"
    try:
        flp_writer.arrange_flp(src, src, placements=[{"pattern": 1, "track": 1, "start_bar": 1, "length_bars": 1}], dry_run=False)
        raise BenchmarkFailure("in-place arrange was not refused")
    except ValueError:
        pass
    res = flp_writer.arrange_flp(
        src,
        out,
        placements=[
            {"pattern": 1, "track": 1, "start_bar": 1, "length_bars": 1, "repeat": 4},
            {"channel": 1, "track": 3, "start_bar": 1, "length_bars": 4},
        ],
        markers=[{"name": "Intro", "bar": 1}, {"name": "Drop", "bar": 5, "numerator": 3, "denominator": 4}],
        track_names={"1": "Drums", "3": "808"},
        dry_run=False,
    )
    _check(res["ok"] and res["clips_added"] == 5, f"clips_added={res.get('clips_added')}")
    _check(src.read_bytes() == original, "source bytes changed")
    parsed = flp_parser.inspect_flp(out)
    arr = parsed["arrangements"][0]
    kinds = [c.get("kind") for c in arr["clips"]]
    _check(kinds.count("pattern") == 4 and kinds.count("channel") == 1, f"clip kinds {kinds}")
    names = [m["name"] for m in arr["markers"]]
    _check(names == ["Intro", "Drop"], f"markers {names}")
    _check(not parsed["warnings"], f"warnings {parsed['warnings']}")
    return {"clips_after": res["clips_after"], "pattern_clips": 4, "channel_clips": 1, "markers": len(names), "source_unchanged": True}


def t_flp_audit(tmp: Path) -> dict[str, Any]:
    from . import flp_builder, flp_writer

    udd = tmp / "udd"
    install = tmp / "fl"
    user_sample = udd / "FL Studio" / "Samples" / "user_clap.wav"
    factory_sample = install / "Data" / "Patches" / "Packs" / "Drums" / "factory_kick.wav"
    for p in (user_sample, factory_sample):
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(b"RIFF")
    proj_dir = tmp / "project"
    proj_dir.mkdir()
    (proj_dir / "moved_hat.wav").write_bytes(b"RIFF")
    out = proj_dir / "audit.flp"
    channels = [
        {"name": "Factory Kick", "kind": "sampler", "mixer_track": 1,
         "sample_path": r"%FLStudioFactoryData%\Data\Patches\Packs\Drums\factory_kick.wav"},
        {"name": "User Clap", "kind": "sampler", "mixer_track": 2,
         "sample_path": r"%FLStudioUserData%\Samples\user_clap.wav"},
        {"name": "Moved Hat", "kind": "sampler", "mixer_track": 3, "sample_path": r"E:\Old Kits\moved_hat.wav"},
        {"name": "Win Missing", "kind": "sampler", "mixer_track": 4, "sample_path": r"C:\Nowhere\missing_snare.wav"},
        {"name": "Posix Missing", "kind": "sampler", "mixer_track": 5, "sample_path": "/Volumes/Gone/missing_perc.wav"},
    ]
    with _env(FLMCP_USER_DATA_DIR=str(udd), FLMCP_FL_INSTALL_DIR=str(install)):
        flp_builder.build_flp(out, tempo=120.0, channels=channels, dry_run=False)
        aud = flp_writer.audit_flp(out)
    _check(aud["ok"], "audit failed")
    counts = aud["counts"]
    _check(counts["found_samples"] == 3, f"found={counts['found_samples']}")
    _check(counts["missing_samples"] == 2, f"missing={counts['missing_samples']}")
    missing_text = json.dumps(aud["missing_samples"])
    _check("missing_snare" in missing_text and "missing_perc" in missing_text, "wrong missing samples")
    return {"found_samples": counts["found_samples"], "missing_samples": counts["missing_samples"], "macros_expanded": 2}


def t_flp_diff(tmp: Path) -> dict[str, Any]:
    from . import flp_builder, flp_writer

    base = tmp / "base.flp"
    flp_builder.build_flp(base, tempo=120.0, channels=[{"name": "Original", "kind": "sampler", "mixer_track": 1}], dry_run=False)
    v2 = tmp / "v2.flp"
    flp_builder.build_flp(
        v2,
        source_path=base,
        tempo=128.0,
        channels=[{"name": "Added 808", "kind": "sampler", "sample_path": r"C:\808.wav", "mixer_track": 2}],
        patterns=[{"index": 1, "name": "Bass", "notes": [
            {"channel": 1, "midi": 36, "start_bar": 0.0, "length_bars": 0.5},
            {"channel": 1, "midi": 43, "start_bar": 0.5, "length_bars": 0.5},
        ]}],
        sections=[{"name": "Verse", "bars": 4, "patterns": [1]}, {"name": "Hook", "bars": 4, "patterns": [1]}],
        dry_run=False,
    )
    diff = flp_writer.diff_flp(base, v2)
    _check(diff["ok"] and diff["identical"] is False, "diff reported identical")
    _check(len(diff["channels"]["added"]) == 1, f"channels added {diff['channels']['added']}")
    _check(len(diff["patterns"]["added"]) == 1, f"patterns added {diff['patterns']['added']}")
    arrs = diff["arrangements"]
    clips_added = sum(int(a.get("clips_added_count") or 0) for a in arrs)
    markers_after = sum(len(a.get("markers_after") or []) if isinstance(a.get("markers_after"), list)
                        else int(a.get("markers_after") or 0) for a in arrs)
    _check(clips_added >= 2, f"clips_added={clips_added}")
    _check(markers_after >= 2, f"markers_after={markers_after}")
    _check(flp_writer.diff_flp(base, base)["identical"] is True, "self-diff not identical")
    return {"channels_added": 1, "patterns_added": 1, "clips_added": clips_added, "markers_after": markers_after}


# --------------------------------------------------------------------------- stems & remix


def t_stems_dsp_separation(tmp: Path) -> dict[str, Any]:
    import numpy as np
    import soundfile as sf

    from . import stem_separation

    mix = _write_synthetic_mix(tmp / "mix.wav")
    res = stem_separation.separate_stems(mix, output_dir=tmp / "stems", backend="dsp")
    _check(res["ok"] and res["backend"] == "dsp", "separation failed")
    _check(set(res["stems"]) == set(stem_separation.STEM_NAMES), f"stems {sorted(res['stems'])}")
    mix_arr, _ = sf.read(str(mix), dtype="float64", always_2d=True)
    total = np.zeros_like(mix_arr)
    for name in stem_separation.STEM_NAMES:
        p = Path(res["stems"][name]["path"])
        info = sf.info(str(p))
        _check(info.subtype == "PCM_24", f"{name} is {info.subtype}")
        arr, sr = sf.read(str(p), dtype="float64", always_2d=True)
        _check(sr == 22050 and arr.shape == mix_arr.shape, f"{name} shape {arr.shape}")
        total += arr
    resid = float(np.sum((total - mix_arr) ** 2) / max(np.sum(mix_arr ** 2), 1e-12))
    energy_ratio = float(np.sum(total ** 2) / max(np.sum(mix_arr ** 2), 1e-12))
    _check(resid < 0.05, f"stem sum residual {resid:.4f} >= 5%")
    return {"stems": 4, "subtype": "PCM_24", "residual_energy_pct": round(resid * 100, 3),
            "energy_ratio": round(energy_ratio, 4)}


def t_stems_short_clips(tmp: Path) -> dict[str, Any]:
    import numpy as np
    import soundfile as sf

    from . import stem_separation

    frames = []
    for n in (64, 1500, 2047):
        wav = tmp / f"short_{n}.wav"
        arr = (0.2 * np.sin(np.linspace(0, 12.0, n))).astype(np.float32)
        sf.write(str(wav), np.stack([arr, arr], axis=1), 22050, subtype="PCM_24")
        res = stem_separation.separate_stems(wav, output_dir=tmp / f"out_{n}", backend="dsp")
        _check(res["ok"], f"{n}-frame clip failed")
        for name in stem_separation.STEM_NAMES:
            got = sf.info(res["stems"][name]["path"]).frames
            _check(got == n, f"{n}-frame clip produced {got}-frame {name}")
        frames.append(n)
    return {"clip_lengths": frames, "frames_preserved": True}


def t_stems_reject_nonfinite(tmp: Path) -> dict[str, Any]:
    import numpy as np
    import soundfile as sf

    from . import stem_separation

    rejected = []
    for label, bad in (("nan", np.nan), ("inf", np.inf)):
        arr = np.full((4096, 2), 0.1, dtype=np.float32)
        arr[100, 0] = bad
        wav = tmp / f"{label}.wav"
        sf.write(str(wav), arr, 22050, subtype="FLOAT")
        try:
            res = stem_separation.separate_stems(wav, output_dir=tmp / f"out_{label}", backend="dsp")
        except ValueError as exc:
            _check("non-finite" in str(exc).lower(), f"unexpected error: {exc}")
            rejected.append(label)
            continue
        _check(res.get("ok") is False and "non-finite" in str(res.get("error", "")).lower(), f"{label} audio accepted")
        rejected.append(label)
    leaked = [p for x in ("nan", "inf") for p in (tmp / f"out_{x}").glob("*.wav")]
    _check(not leaked, f"stems written for invalid audio: {leaked}")
    return {"rejected": rejected}


def t_stems_remix_lanes(tmp: Path) -> dict[str, Any]:
    from . import flp_parser, stem_separation

    mix = _write_synthetic_mix(tmp / "song.wav")
    out = tmp / "song_remix.flp"
    res = stem_separation.remix_audio_to_flp(
        mix, out, stems_dir=tmp / "song_stems", style="trap", target_bpm=142.0, backend="dsp", bars=8, dry_run=False
    )
    _check(res["ok"] and out.is_file(), "remix failed")
    parsed = flp_parser.inspect_flp(out)
    _check(parsed["tempo"] == 142.0, f"tempo={parsed['tempo']}")
    _check(len(parsed["channels"]) == 8 and len(parsed["patterns"]) == 2, "unexpected channel/pattern count")
    _check(bool(res.get("synthesized_oneshots")), "missing synthesized one-shots in remix")
    arr = parsed["arrangements"][0]
    ch_lanes = sorted({c["track"] for c in arr["clips"] if c.get("kind") == "channel"})
    pat_lanes = sorted({c["track"] for c in arr["clips"] if c.get("kind") == "pattern"})
    _check(ch_lanes == [1, 2, 3, 4], f"stem lanes {ch_lanes}")
    _check(pat_lanes == [5, 6], f"pattern lanes {pat_lanes}")
    _check(len(arr["markers"]) == 2, f"markers {len(arr['markers'])}")
    return {"stem_lanes": ch_lanes, "pattern_lanes": pat_lanes, "channels": len(parsed["channels"]), "tempo": 142.0}


def t_stems_compact_router(tmp: Path) -> dict[str, Any]:
    mix = _write_synthetic_mix(tmp / "track.wav")
    stems_dir = tmp / "router_stems"

    async def go(client: Any) -> tuple[Any, Any]:
        sep = await client.call_tool("fl_audio", {"action": "separate_stems", "args": {
            "path": str(mix), "output_dir": str(stems_dir), "backend": "dsp"}})
        rmx = await client.call_tool("fl_audio", {"action": "remix_to_flp", "args": {
            "audio_path": str(mix), "output_flp": str(tmp / "dnb.flp"), "style": "dnb", "backend": "dsp", "dry_run": True}})
        return sep, rmx

    sep, rmx = _run_mcp("compact", go)
    _check(not sep.is_error and (sep.structured_content or {}).get("ok"), f"separate_stems: {_result_text(sep)[:200]}")
    _check(len((sep.structured_content or {}).get("stems") or {}) == 4, "router did not return 4 stems")
    _check(not rmx.is_error and (rmx.structured_content or {}).get("ok"), f"remix_to_flp: {_result_text(rmx)[:200]}")
    _check(not (tmp / "dnb.flp").exists(), "dry run wrote the FLP")
    return {"separate_stems": "ok", "remix_to_flp": "ok (dry run)", "style": "dnb"}


# --------------------------------------------------------------------------- mixing & audio


def t_mix_loudness_report(tmp: Path) -> dict[str, Any]:
    import numpy as np
    import soundfile as sf

    from . import loudness

    sr = 48000
    t = np.arange(sr * 4) / sr
    amp = 10 ** (-18.0 / 20.0)
    sine = amp * np.sin(2 * np.pi * 1000.0 * t)
    ref = tmp / "sine_-18.wav"
    sf.write(str(ref), np.stack([sine, sine], axis=1), sr, subtype="FLOAT")
    m = loudness.measure(str(ref))
    _check(abs(m["integrated_lufs"] - (-18.0)) < 0.6, f"1 kHz -18 dBFS sine measured {m['integrated_lufs']} LUFS")

    rng = np.random.default_rng(3)
    mix = 0.3 * np.sin(2 * np.pi * 60.0 * t) + 0.05 * rng.standard_normal(t.size)
    mix_path = tmp / "mix.wav"
    sf.write(str(mix_path), np.stack([mix, mix * 0.9], axis=1), sr, subtype="FLOAT")
    rep = loudness.report(str(mix_path), target_lufs=-14.0)
    for key in ("integrated_lufs", "true_peak_dbtp", "sample_peak_dbfs", "lra_lu", "correlation"):
        _check(rep.get(key) is not None, f"{key} missing")
    _check(rep["true_peak_dbtp"] >= rep["sample_peak_dbfs"] - 0.05, "true peak below sample peak")
    _check(set(rep["bands"]) >= {"Sub", "Bass", "Mid", "Air"}, "band analysis missing")
    _check(rep["correlation"] > 0.9, f"correlation {rep['correlation']}")
    return {"sine_lufs": round(m["integrated_lufs"], 2), "mix_lufs": round(rep["integrated_lufs"], 2),
            "mix_true_peak_dbtp": round(rep["true_peak_dbtp"], 2), "flags": len(rep["flags"])}


def t_mix_master_iteration(tmp: Path) -> dict[str, Any]:
    from . import mix_converge

    target = mix_converge.resolve_target(profile="modern_trap")
    groups = {idx: members for idx, _label, _hz, members in mix_converge._EQ_BAND_GROUPS}
    state = _fake_loudness(lufs=-14.0, tp=-6.0, width=0.80, high_mid=-16.0, air=-18.0)
    eq = [{"band": 0, "gain_db": 0.0}, {"band": 1, "gain_db": 0.0}, {"band": 2, "gain_db": 0.0}]
    vol, sep = 0.0, 0.0
    errors = [mix_converge.score_measurement(state, target)["composite_error"]]
    kinds: set[str] = set()
    first = None
    for _ in range(6):
        plan = mix_converge.plan_master_iteration(state, target, eq, vol, sep)
        if first is None:
            first = plan["actions"]
        if not plan["actions"]:
            break
        for act in plan["actions"]:
            kinds.add(act["kind"])
            if act["kind"] == "eq_band":
                eq[act["band"]]["gain_db"] = act["after_db"]
                for m in groups[act["band"]]:
                    state["bands"][m]["relative_db"] += act["delta_db"]
            elif act["kind"] == "master_volume_db":
                vol = act["after_db"]
                state["integrated_lufs"] += act["delta_db"]
                state["true_peak_dbtp"] += act["delta_db"]
            elif act["kind"] == "stereo_separation":
                sep = act["after"]
                state["width_side_mid"] -= act["delta"] * 0.8
        errors.append(mix_converge.score_measurement(state, target)["composite_error"])
    _check(first is not None, "no plan")
    by_kind = {a["kind"]: a for a in first}
    _check(by_kind.get("master_volume_db", {}).get("delta_db", 0) > 0, "quiet mix did not get a gain boost")
    _check(by_kind.get("stereo_separation", {}).get("delta", 0) > 0, "over-wide mix was not narrowed")
    high = [a for a in first if a["kind"] == "eq_band" and a["band"] == 2]
    _check(high and high[0]["delta_db"] > 0, "dull mix did not get a high-band boost")
    _check(all(b <= a + 1e-9 for a, b in zip(errors, errors[1:])), f"error not monotonic: {errors}")
    _check(errors[-1] < errors[0] * 0.6, f"error only fell from {errors[0]} to {errors[-1]}")
    return {"iterations": len(errors) - 1, "composite_error": [round(e, 3) for e in errors], "action_kinds": sorted(kinds)}


def t_mix_true_peak_rollback(tmp: Path) -> dict[str, Any]:
    from . import live_audio, loudness, mix_converge
    from .tools import mixer as mixer_tools

    target = mix_converge.resolve_target(profile="modern_trap")
    hot = mix_converge.plan_master_iteration(_fake_loudness(lufs=-7.0, tp=2.5), target, [], 0.0, 0.0)
    vol_actions = [a for a in hot["actions"] if a["kind"] == "master_volume_db"]
    _check(vol_actions and vol_actions[0]["delta_db"] < 0, "true-peak overshoot did not lower the master")

    class MasterStub:
        def __init__(self) -> None:
            self.eq = [{"band": i, "gain_db": 0.0} for i in range(3)]
            self.vol_db = 0.0
            self.sep = 0.0

        def call(self, action: str, **p: Any) -> dict[str, Any]:
            if action == "mixer.trackInfo":
                return {"track": 0, "volume_db": self.vol_db, "stereo_separation": self.sep}
            if action == "mixer.getEQ":
                return {"track": 0, "bands": list(self.eq)}
            if action == "mixer.setEQBand":
                self.eq[p["band"]]["gain_db"] = p["gain_db"]
            elif action == "mixer.setVolumeDb":
                self.vol_db = p["db"]
                return {"ok": True, "track": p["track"], "expected_db": self.vol_db, "clamped": False}
            elif action == "mixer.setStereoSep":
                self.sep = p["separation"]
            return {"ok": True}

    stub = MasterStub()
    saved: list[str] = []
    restored: list[str] = []
    seq = iter([_fake_loudness(lufs=-11.5, tp=-3.0), _fake_loudness(lufs=-7.0, tp=2.5)])
    counter = iter(range(100))

    def fake_capture(seconds: float, output_path: Any = None, **kw: Any) -> dict[str, Any]:
        p = tmp / f"capture_{next(counter)}.wav"
        p.write_bytes(b"RIFF")
        return {"ok": True, "path": str(p), "temporary": True, "silent_capture": False}

    async def go(client: Any) -> Any:
        return await client.call_tool("fl_mixer", {"action": "auto_match_reference", "args": {
            "profile": "modern_trap", "max_iterations": 2, "dry_run": False}})

    with contextlib.ExitStack() as stack:
        stack.enter_context(_patched(mixer_tools, "get_client", lambda: stub))
        stack.enter_context(_patched(mixer_tools.mix_session, "save", lambda name, **kw: saved.append(name) or {"ok": True}))
        stack.enter_context(_patched(mixer_tools.mix_session, "restore", lambda name, **kw: restored.append(name) or {"ok": True}))
        stack.enter_context(_patched(live_audio, "capture_live", fake_capture))
        stack.enter_context(_patched(loudness, "report", lambda wav, tgt: next(seq)))
        res = _run_mcp("compact", go)
    _check(not res.is_error, f"auto_match_reference failed: {_result_text(res)[:200]}")
    data = res.structured_content or {}
    _check(data.get("rolled_back") is True, "regression was not rolled back")
    _check(len(saved) >= 1 and len(restored) == 1, f"saved={saved} restored={restored}")
    return {"overshoot_gain_delta_db": vol_actions[0]["delta_db"], "rolled_back": True, "checkpoint": restored[0]}


def t_mix_unmask_carve(tmp: Path) -> dict[str, Any]:
    import numpy as np
    import soundfile as sf

    from . import live_audio, mix_converge

    sr = 22050
    t = np.arange(sr * 2) / sr
    kick = 0.6 * np.sin(2 * np.pi * 70.0 * t) + 0.05 * np.sin(2 * np.pi * 3000.0 * t)
    bass = 0.6 * np.sin(2 * np.pi * 75.0 * t) + 0.05 * np.sin(2 * np.pi * 600.0 * t)
    a, b = tmp / "kick.wav", tmp / "bass.wav"
    sf.write(str(a), np.stack([kick, kick], axis=1), sr, subtype="FLOAT")
    sf.write(str(b), np.stack([bass, bass], axis=1), sr, subtype="FLOAT")
    report = live_audio.analyze_masking(str(a), str(b), "Kick", "808")
    _check(report.get("clashes"), "no clash detected between kick and 808")
    plan = mix_converge.plan_unmask_actions(
        report, primary_track=1, secondary_track=2,
        current_secondary_eq=[{"band": 0, "gain_db": 0.0}, {"band": 1, "gain_db": 0.0}, {"band": 2, "gain_db": 0.0}],
    )
    cuts = plan["eq_cuts"]
    _check(cuts, "no EQ cut proposed")
    low = [c for c in cuts if c["band"] == 0]
    _check(low and low[0]["after_db"] < 0, f"no low-band cut: {cuts}")
    _check(plan["recommend_sidechain"] is True, "low-end clash did not recommend sidechain")
    return {"clashes": len(report["clashes"]), "eq_cuts": [{k: c.get(k) for k in ("band", "after_db", "freq_hz")} for c in cuts],
            "recommend_sidechain": True, "planner": "plan_unmask_actions"}


def t_mix_stereo_sign(tmp: Path) -> dict[str, Any]:
    from . import mix_converge

    target = mix_converge.resolve_target(profile="modern_trap")

    def sep_delta(**kw: Any) -> float:
        plan = mix_converge.plan_master_iteration(_fake_loudness(lufs=target.integrated_lufs, **kw), target, [], 0.0, 0.0,
                                                   adjust_eq=False, adjust_gain=False)
        acts = [a for a in plan["actions"] if a["kind"] == "stereo_separation"]
        return acts[0]["delta"] if acts else 0.0

    too_wide = sep_delta(width=0.95)
    too_narrow = sep_delta(width=0.05)
    mono_bass = sep_delta(low_corr=0.2)
    on_target = sep_delta(width=target.width_side_mid)
    _check(too_wide > 0, f"too-wide delta {too_wide} should move toward +1 (mono)")
    _check(too_narrow < 0, f"too-narrow delta {too_narrow} should move toward -1 (widest)")
    _check(mono_bass > 0, f"poor low-end correlation delta {mono_bass} should merge")
    _check(on_target == 0.0, "on-target width still moved")
    return {"too_wide": too_wide, "too_narrow": too_narrow, "poor_low_corr": mono_bass,
            "convention": "-1.0 widest .. +1.0 merged mono"}


# --------------------------------------------------------------------------- sound design


def t_sd_classifier(tmp: Path) -> dict[str, Any]:
    from . import sound_design

    _check(len(sound_design.CONTROL_SPECS) == 24, f"{len(sound_design.CONTROL_SPECS)} control specs")
    mapped = sound_design.classify_parameters(_serum_inventory())
    expected = {"filter_cutoff": 7, "filter_resonance": 8, "amp_attack": 13, "amp_decay": 14, "amp_sustain": 15,
                "amp_release": 16, "osc_detune": 2, "osc_pitch": 4, "reverb_mix": 21, "master_volume": 0,
                "stereo_width": 22}
    wrong = {k: (mapped.get(k) or {}).get("idx") for k, v in expected.items() if (mapped.get(k) or {}).get("idx") != v}
    _check(not wrong, f"misclassified: {wrong}")
    spread = sound_design.classify_parameters([
        {"idx": 0, "name": "Stereo Spread", "value": 0.5},
        {"idx": 1, "name": "Unison Detune", "value": 0.3},
    ])
    _check(spread["stereo_width"]["idx"] == 0 and spread["osc_detune"]["idx"] == 1, "Stereo Spread vs Unison Detune confused")
    return {"control_specs": 24, "mapped": len(mapped), "checked": len(expected) + 2}


def t_sd_shape_sound(tmp: Path) -> dict[str, Any]:
    from . import sound_design

    mapped = _mapped_serum()

    def changes(intent: str, base: dict[str, Any]) -> dict[str, dict[str, Any]]:
        plan = sound_design.plan_shape_sound(base, intent=intent)
        return {c["control"]: c for c in plan["changes"]}

    def apply(base: dict[str, Any], ch: dict[str, dict[str, Any]]) -> dict[str, Any]:
        ctrls = {k: dict(v) for k, v in base["controls"].items()}
        for name, c in ch.items():
            ctrls[name]["value"] = c["after"]
        return {**base, "controls": ctrls}

    reese = changes("reese_bass", mapped)
    dark_reese = apply(apply(mapped, reese), changes("darker", apply(mapped, reese)))
    pluck = changes("plucky_lead", mapped)
    bright_pluck = apply(apply(mapped, pluck), changes("brighter", apply(mapped, pluck)))
    base = mapped["controls"]
    _check(dark_reese["controls"]["osc_detune"]["value"] > base["osc_detune"]["value"], "dark_reese did not add detune")
    _check(dark_reese["controls"]["filter_cutoff"]["value"] < base["filter_cutoff"]["value"], "dark_reese did not close the filter")
    _check(bright_pluck["controls"]["filter_cutoff"]["value"] > base["filter_cutoff"]["value"], "bright_pluck did not open the filter")
    _check(bright_pluck["controls"]["amp_sustain"]["value"] < base["amp_sustain"]["value"], "bright_pluck kept a long sustain")
    return {
        "dark_reese": "reese_bass + darker",
        "bright_pluck": "plucky_lead + brighter",
        "dark_reese_cutoff": dark_reese["controls"]["filter_cutoff"]["value"],
        "bright_pluck_cutoff": bright_pluck["controls"]["filter_cutoff"]["value"],
    }


def t_sd_snapshot_roundtrip(tmp: Path) -> dict[str, Any]:
    from . import sound_design

    client = _FakeSynthClient("Serum")
    with _env(FLMCP_PATCH_STORE_DIR=str(tmp / "patches"), FLMCP_PLUGIN_MAP_CACHE=str(tmp / "maps.json")):
        saved = sound_design.save_patch_snapshot(client, "init_pad", index=0)
        _check(saved["ok"] and saved["param_count"] == len(client.params), "snapshot not saved")
        client.params[21]["value"] = 0.6
        sound_design.save_patch_snapshot(client, "wet_pad", index=0)
        listing = sound_design.list_patch_snapshots("serum")
        loaded = sound_design.load_patch_snapshot("init_pad")
        try:
            sound_design.load_patch_snapshot("does_not_exist")
            raise BenchmarkFailure("missing snapshot loaded")
        except ValueError:
            pass
    names = sorted(r["name"] for r in listing["snapshots"])
    _check(names == ["init_pad", "wet_pad"], f"listing {names}")
    _check(loaded["plugin"] == "Serum" and abs(loaded["params"]["21"] - 0.15) < 1e-6, "loaded values differ")
    _check(all(abs(loaded["params"][str(p["idx"])] - v["value"]) < 1e-5
               for p, v in zip(_serum_inventory(), _serum_inventory())), "param vector changed")
    return {"snapshots": names, "param_count": saved["param_count"], "mapped_controls": saved["mapped_controls"]}


def t_sd_mutate_locks(tmp: Path) -> dict[str, Any]:
    from . import sound_design

    mapped = _mapped_serum()
    a = sound_design.plan_mutate_patch(mapped, amount=0.25, seed=7, lock_groups=["level", "pitch"])
    b = sound_design.plan_mutate_patch(mapped, amount=0.25, seed=7, lock_groups=["level", "pitch"])
    c = sound_design.plan_mutate_patch(mapped, amount=0.25, seed=8, lock_groups=["level", "pitch"])
    _check(a["locked_groups"] == ["level", "pitch"], f"locked {a['locked_groups']}")
    _check(a["changes"], "mutation changed nothing")
    _check(a["changes"] == b["changes"], "same seed gave different results")
    _check(a["changes"] != c["changes"], "different seed gave identical results")
    touched = {ch["group"] for ch in a["changes"]}
    _check(not touched & {"level", "pitch"}, f"locked groups mutated: {touched}")
    _check(all(0.0 <= ch["after"] <= 1.0 for ch in a["changes"]), "value out of range")
    return {"changes": len(a["changes"]), "groups_touched": sorted(touched), "deterministic": True}


def t_sd_morph(tmp: Path) -> dict[str, Any]:
    from . import sound_design

    ctrls = {"amp_attack": {"idx": 1, "group": "amp_env"}}
    sa = {"name": "a", "plugin": "Serum", "controls": ctrls, "params": {"0": 0.2, "1": 0.1, "2": 1.0}}
    sb = {"name": "b", "plugin": "Serum", "controls": ctrls, "params": {"0": 0.6, "1": 0.9, "3": 0.5}}
    plan = sound_design.plan_morph_patches(sa, sb, t=0.25)
    by = {c["param"]: c["after"] for c in plan["changes"]}
    _check(abs(by[0] - 0.3) < 1e-6 and abs(by[1] - 0.3) < 1e-6, f"interpolation wrong: {by}")
    _check(set(by) == {0, 1}, "non-shared params were morphed")
    locked = sound_design.plan_morph_patches(sa, sb, t=0.5, lock_groups=["amp_env"])
    _check({c["param"] for c in locked["changes"]} == {0}, "locked group was morphed")
    try:
        sound_design.plan_morph_patches(sa, {**sb, "plugin": "Vital"}, t=0.5)
        raise BenchmarkFailure("cross-plugin morph accepted")
    except ValueError as exc:
        _check("different plugins" in str(exc), f"unexpected error {exc}")
    return {"t": 0.25, "interpolated": by, "cross_plugin_rejected": True}


# --------------------------------------------------------------------------- sample library


def _sample_pack(tmp: Path) -> dict[str, Path]:
    pack = tmp / "MyTrapKit"
    return {
        "808_fs": _write_wav16(pack / "808s" / "Dark_808_F#.wav", _sine(46.25, 0.9, decay=1.2)),
        "808_g": _write_wav16(pack / "808s" / "Sub_808_G.wav", _sine(49.0, 0.85, decay=1.3)),
        "hat": _write_wav16(pack / "Hats" / "Crisp_HiHat_01.wav", _noise_burst(0.18)),
        "loop": _write_wav16(pack / "Loops" / "Trap_Loop_140bpm_Cm.wav", _sine(110.0, 2.5, decay=0.2)),
        "pack": pack,
    }


def t_lib_incremental(tmp: Path) -> dict[str, Any]:
    from . import sample_library

    files = _sample_pack(tmp)
    db = tmp / "samples.sqlite3"
    r1 = sample_library.index_samples(folders=[files["pack"]], db_path=db)
    _check(r1["ok"] and r1["new"] == 4 and r1["total_indexed"] == 4, f"first index {r1}")
    r2 = sample_library.index_samples(folders=[files["pack"]], db_path=db)
    _check(r2["new"] == 0 and r2["updated"] == 0 and r2["unchanged_skipped"] == 4, f"re-index {r2}")
    _write_wav16(files["hat"], _noise_burst(0.30))
    st = files["hat"].stat()
    os.utime(files["hat"], (st.st_atime, st.st_mtime + 5))
    r3 = sample_library.index_samples(folders=[files["pack"]], db_path=db)
    _check(r3["updated"] == 1 and r3["unchanged_skipped"] == 3 and r3["new"] == 0, f"modified re-index {r3}")
    return {"first_new": r1["new"], "skipped": r2["unchanged_skipped"], "modified_detected": r3["updated"],
            "categories": r1["categories"]}


def t_lib_key_bpm(tmp: Path) -> dict[str, Any]:
    from . import sample_library

    files = _sample_pack(tmp)
    db = tmp / "samples.sqlite3"
    sample_library.index_samples(folders=[files["pack"]], db_path=db)
    by_key = [r["filename"] for r in sample_library.search_samples(category="808", key="Gb", db_path=db)["results"]]
    _check(by_key == ["Dark_808_F#.wav"], f"Gb search {by_key}")
    half = [r["filename"] for r in sample_library.search_samples(bpm=70.0, bpm_tolerance=4.0, db_path=db)["results"]]
    double = [r["filename"] for r in sample_library.search_samples(bpm=280.0, bpm_tolerance=4.0, db_path=db)["results"]]
    exact = [r["filename"] for r in sample_library.search_samples(bpm=140.0, bpm_tolerance=2.0, db_path=db)["results"]]
    for label, got in (("half", half), ("double", double), ("exact", exact)):
        _check(got == ["Trap_Loop_140bpm_Cm.wav"], f"{label}-time search {got}")
    return {"Gb_matches": by_key, "half_time_70": half, "double_time_280": double}


def t_lib_similarity(tmp: Path) -> dict[str, Any]:
    from . import sample_library

    files = _sample_pack(tmp)
    db = tmp / "samples.sqlite3"
    sample_library.index_samples(folders=[files["pack"]], db_path=db)
    sim = sample_library.search_samples(similar_to=str(files["808_fs"]), db_path=db)["results"]
    _check(sim and sim[0]["filename"] == "Sub_808_G.wav", f"nearest {[r['filename'] for r in sim]}")
    _check(sim[0]["similarity"] > sim[-1]["similarity"], "ranking not descending")
    _check(all(r["path"] != str(files["808_fs"].resolve()) for r in sim), "anchor returned as its own match")
    return {"ranking": [(r["filename"], round(r["similarity"], 3)) for r in sim]}


def t_lib_fade_in_pitch(tmp: Path) -> dict[str, Any]:
    from . import sample_library

    sr = 22050
    n = int(4.0 * sr)
    fade = int(3.0 * sr)
    samples = [0.8 * min(1.0, i / fade) * math.sin(2.0 * math.pi * 110.0 * i / sr) for i in range(n)]
    path = _write_wav16(tmp / "Slow_Swell_Pad.wav", samples, sr)
    feats = sample_library._extract_features(path)
    _check(feats.get("root_note") == "A", f"root_note={feats.get('root_note')!r}")
    return {"expected": "A (110 Hz)", "root_note": feats.get("root_note"), "attack_ms": feats.get("attack_ms")}


def t_lib_ogg_in_wav(tmp: Path) -> dict[str, Any]:
    import io

    import numpy as np
    import soundfile as sf

    from . import sample_library

    plain = _write_wav16(tmp / "plain_pcm.wav", _sine(220.0, 0.2))
    _check(sample_library._extract_embedded_ogg(plain) is None, "plain PCM WAV treated as Ogg")
    sr = 22050
    t = np.linspace(0, 0.35, int(sr * 0.35), endpoint=False, dtype=np.float32)
    data = (0.7 * np.sin(2.0 * np.pi * 65.4 * t) * np.exp(-4.0 * t)).astype(np.float32)
    buf = io.BytesIO()
    sf.write(buf, data, sr, format="OGG", subtype="VORBIS")
    payload = buf.getvalue()
    fmt_chunk = struct.pack("<4sIHHIIHH", b"fmt ", 16, 0x674F, 1, sr, sr * 2, 2, 16)
    junk = struct.pack("<4sI", b"LIST", 4) + b"INFO"
    data_chunk = struct.pack("<4sI", b"data", len(payload)) + payload
    body = fmt_chunk + junk + data_chunk
    riff = struct.pack("<4sI4s", b"RIFF", 4 + len(body), b"WAVE") + body
    wrapped = tmp / "22in_Kick_C.wav"
    wrapped.write_bytes(riff)
    extracted = sample_library._extract_embedded_ogg(wrapped)
    _check(extracted is not None and extracted.startswith(b"OggS"), "embedded Ogg not found")
    _check(extracted[: len(payload)] == payload, "extracted payload differs")
    fake = tmp / "fake_tag.wav"
    fake.write_bytes(riff.replace(struct.pack("<H", 0x674F), struct.pack("<H", 0x0001), 1))
    _check(sample_library._extract_embedded_ogg(fake) is None, "PCM-tagged WAV treated as Ogg")
    return {"plain_rejected": True, "ogg_bytes": len(extracted), "fmt_tag": "0x674F"}


# --------------------------------------------------------------------------- reliability


def t_rel_journal(tmp: Path) -> dict[str, Any]:
    from .action_journal import ActionJournal

    j = ActionJournal(max_entries=20)
    j.mark_read_only("mixer_peaks")
    _check(j.record("mixer_peaks", {}) is None and j.record("fl_history", {}) is None, "read-only call journaled")
    e_inv = j.record("mixer_set_volume_db", {"track": 1, "db": -3.0}, result={"volume_db": -3.0, "previous_db": 0.0})
    e_noop = j.record("mixer_apply_intent", {"track": 1, "intent": "de_mud", "dry_run": True}, result={"ok": True, "dry_run": True})
    e_cp = j.record("mixer_apply_intent", {"track": 1, "intent": "de_mud", "dry_run": False}, result={"ok": True, "checkpoint": "pre-intent-1"})
    e_fx = j.record("mixer_load_effect", {"track": 2, "plugin": "Fruity Limiter"}, result={"ok": True, "loaded": [{"slot": 3}]})
    e_undo = j.record("pattern_rename", {"index": 1, "name": "Verse"}, result={"ok": True})
    e_man = j.record("project_save", {}, result={"ok": True})
    e_fail = j.record("mixer_route", {"src_track": 1, "dst_track": 99}, ok=False, error="out of range")
    e_pre = j.record("plugin_next_preset", {"index": 0, "slot": -1, "location": "channel"}, result={"ok": True})
    _check(e_inv.strategy == "inverse" and e_inv.inverse == ("mixer.setVolumeDb", {"track": 1, "db": 0.0}), "volume inverse")
    _check(e_noop.strategy == "noop", "dry run not noop")
    _check(e_cp.strategy == "checkpoint" and e_cp.checkpoint == "pre-intent-1", "checkpoint")
    _check(e_fx.strategy == "inverse" and e_fx.inverse == ("mixer.setSlot", {"track": 2, "slot": 3, "enabled": False}), "fx inverse")
    _check(e_undo.strategy == "fl_undo", "fl_undo")
    _check(e_man.strategy == "manual", "manual")
    _check(e_fail.strategy == "noop" and not e_fail.ok, "failed write")
    _check(e_pre.strategy == "inverse" and e_pre.inverse[0] == "plugins.prevPreset", "preset inverse")
    hist = j.history(limit=20, include_failed=False)
    _check(hist["returned"] == 7 and hist["rollbackable_count"] == 5, f"history {hist['returned']}/{hist['rollbackable_count']}")
    strategies = sorted({e.strategy for e in (e_inv, e_noop, e_cp, e_fx, e_undo, e_man, e_fail, e_pre)})
    return {"strategies": strategies, "journaled": hist["returned"], "rollbackable": hist["rollbackable_count"]}


_MAC_REG_XML = """<?xml version="1.0" encoding="UTF-8"?>
<XMLReg>
  <Key Name="Key1">
    <Key Name="HKEY_CURRENT_USER">
      <Key Name="Software">
        <Key Name="Image-Line">
          <Key Name="Shared">
            <Key Name="Paths">
              <Value Name="Shared data" Type="2">/Users/tester/Documents/Image-Line/</Value>
            </Key>
          </Key>
          <Key Name="FL Studio 26">
            <Key Name="General">
              <Value Name="Run counter" Type="2">2</Value>
            </Key>
            <Key Name="Devices">
              <Key Name="Audio output">
                <Value Name="Device name" Type="2">4Default audio device</Value>
                <Value Name="Sample rate" Type="2">44100</Value>
              </Key>
            </Key>
          </Key>
        </Key>
      </Key>
    </Key>
  </Key>
</XMLReg>
"""


def t_rel_mac_reg(tmp: Path) -> dict[str, Any]:
    import stat

    from . import mac_reg

    reg = tmp / "reg.xml"
    reg.write_text(_MAC_REG_XML, encoding="utf-8")
    os.chmod(reg, 0o644)
    mode_before = stat.S_IMODE(reg.stat().st_mode)
    with _env(FLMCP_MAC_REG_XML=str(reg)):
        _check(mac_reg.fl_midi_inputs_mac() == [], "fresh reg.xml lists ports")
        changed = mac_reg.enable_fl_controller_mac(port="fLMCP")
        changed2 = mac_reg.enable_fl_controller_mac(port="IAC Bus 1")
        rows = mac_reg.fl_midi_inputs_mac()
    _check(changed == ["FL Studio 26/Devices/MIDI input/fLMCP"], f"changed {changed}")
    _check(changed2 == ["FL Studio 26/Devices/MIDI input/IAC Bus 1"], f"changed {changed2}")
    backup = tmp / "reg.xml.flmcp.bak"
    _check(backup.is_file() and backup.read_text(encoding="utf-8") == _MAC_REG_XML, "backup missing or overwritten")
    text = reg.read_text(encoding="utf-8")
    _check(text.startswith('<?xml version="1.0" encoding="UTF-8"?>'), "XML declaration lost")
    _check("/Users/tester/Documents/Image-Line/" in text and "4Default audio device" in text, "unrelated keys lost")
    _check(stat.S_IMODE(reg.stat().st_mode) == mode_before, "file permissions changed")
    row = next(r for r in rows if r["port"] == "fLMCP")
    _check(row["Type"] == "-3" and row["ScriptFolder"] == "fLMCP Bridge" and row["Enabled"] == "1", f"row {row}")
    missing = tmp / "nope.xml"
    broken = tmp / "broken.xml"
    broken.write_text("<XMLReg><unclosed", encoding="utf-8")
    _check(mac_reg.enable_fl_controller_mac(reg_path=missing) == [] and mac_reg.enable_fl_controller_mac(reg_path=broken) == [],
           "missing/corrupt reg.xml not handled")
    return {"ports": sorted(r["port"] for r in rows), "backup": True, "declaration_kept": True, "mode": oct(mode_before)}


def t_rel_resolve_preset(tmp: Path) -> dict[str, Any]:
    from . import plugin_database

    user_p, factory_p, factory_m = tmp / "user", tmp / "factory", tmp / "factory_mix"
    for p in (
        user_p / "Effects/Fruity Reeverb 2/Cathedral.fst",
        factory_p / "Effects/Fruity Reeverb 2/Cathedral.fst",
        factory_p / "Effects/Fruity Reeverb 2/Small Studio.fst",
        factory_p / "General purpose mastering.fst",
        factory_m / "General purpose mastering.fst",
    ):
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(b"fst")
    p_roots = [("user", user_p), ("factory", factory_p)]
    _check(plugin_database.resolve_preset("cathedral", plugin="Fruity Reeverb 2", preset_roots=p_roots).source == "user",
           "user preset did not win")
    try:
        plugin_database.resolve_preset("General purpose mastering", kind="mixer", preset_roots=p_roots, mixer_roots=[])
        raise BenchmarkFailure("mixer preset resolved from effect roots")
    except ValueError:
        pass
    mix = plugin_database.resolve_preset("General purpose mastering", kind="mixer", preset_roots=p_roots,
                                         mixer_roots=[("factory", factory_m)])
    _check(Path(mix.path).resolve().parent == factory_m.resolve(), f"mixer preset from {mix.path}")

    udd, install = tmp / "udd", tmp / "fl"
    user_db = udd / "FL Studio" / "Presets" / "Plugin database" / "Effects" / "Dynamics"
    fac_db = install / "Data" / "Patches" / "Plugin database" / "Effects" / "Dynamics"
    for d in (user_db, fac_db):
        d.mkdir(parents=True, exist_ok=True)
    (user_db / "Fruity Limiter.fst").write_bytes(b"")
    (fac_db / "Fruity Limiter.fst").write_bytes(b"")
    (fac_db / "Fruity Compressor.fst").write_bytes(b"")
    with _env(FLMCP_USER_DATA_DIR=str(udd), FLMCP_FL_INSTALL_DIR=str(install)):
        names = [e.name for e in plugin_database.list_plugins()]
        limiter = next(e for e in plugin_database.list_plugins() if e.name == "Fruity Limiter")
    _check(names == ["Fruity Compressor", "Fruity Limiter"], f"plugins {names}")
    _check(limiter.path.resolve().is_relative_to(udd.resolve()), "factory entry overrode the user entry")
    return {"user_over_factory": True, "mixer_roots_isolated": True, "factory_plugins": names}


def t_rel_versions(tmp: Path) -> dict[str, Any]:
    import re

    root = _repo_root()
    version = __version__
    pyproject = root / "pyproject.toml"
    if not pyproject.is_file():
        from importlib.metadata import version as dist_version

        installed = dist_version("flmcp-studio")
        _check(installed == version, f"installed {installed} != {version}")
        return {"version": version, "source": "installed metadata"}
    found: dict[str, str | None] = {}
    m = re.search(r'(?m)^version\s*=\s*"([^"]+)"', pyproject.read_text(encoding="utf-8"))
    found["pyproject.toml"] = m.group(1) if m else None
    bridge = (root / "fl_bridge" / "device_FLStudioMCP.py").read_text(encoding="utf-8")
    m = re.search(r'(?m)^BRIDGE_VERSION\s*=\s*"([^"]+)"', bridge)
    found["BRIDGE_VERSION"] = m.group(1) if m else None
    server = json.loads((root / "server.json").read_text(encoding="utf-8"))
    found["server.json"] = server.get("version")
    for i, pkg in enumerate(server.get("packages") or []):
        found[f"server.json packages[{i}]"] = pkg.get("version")
    manifest = json.loads((root / "mcpb" / "manifest.json").read_text(encoding="utf-8"))
    found["mcpb/manifest.json"] = manifest.get("version")
    mcpb_py = (root / "mcpb" / "pyproject.toml").read_text(encoding="utf-8")
    m = re.search(r'(?m)^version\s*=\s*"([^"]+)"', mcpb_py)
    found["mcpb/pyproject.toml"] = m.group(1) if m else None
    m = re.search(r'flmcp-studio==([0-9][^"\s]*)', mcpb_py)
    found["mcpb pin"] = m.group(1) if m else None
    bad = {k: v for k, v in found.items() if v != version}
    _check(not bad, f"version mismatch vs {version}: {bad}")
    return {"version": version, "checked": sorted(found)}


def t_rel_lazy_imports(tmp: Path) -> dict[str, Any]:
    import subprocess
    import sys

    heavy = ["numpy", "scipy", "librosa", "sounddevice", "soundfile", "torch", "demucs"]
    code = (
        "import json, sys\n"
        "import fl_studio_mcp.server, fl_studio_mcp.flbench\n"
        "from fl_studio_mcp.server import build_app\n"
        "build_app()\n"
        f"print(json.dumps(sorted(m for m in {heavy!r} if m in sys.modules)))\n"
    )
    src_dir = str(Path(__file__).resolve().parents[1])
    env = dict(os.environ)
    env["PYTHONPATH"] = src_dir + (os.pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") else "")
    env["FLMCP_TOOLSETS"] = "all"
    proc = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, cwd=str(tmp), env=env, timeout=120)
    _check(proc.returncode == 0, f"subprocess failed: {proc.stderr[-400:]}")
    loaded = json.loads(proc.stdout.strip().splitlines()[-1])
    _check(not loaded, f"heavy modules imported at startup: {loaded}")
    return {"checked": heavy, "loaded": loaded}


# --------------------------------------------------------------------------- v1.0 compiler engines


def _fl_container(events: bytes, *, fmt: int = 0, channel_count: int = 0, ppq: int = 96) -> bytes:
    """Wrap FL events in the `FLhd`/`FLdt` container used by .flp, .fst and .fsc files."""
    return (b"FLhd" + struct.pack("<IHHH", 6, fmt, channel_count, ppq)
            + b"FLdt" + struct.pack("<I", len(events)) + events)


_GEN_STATE = bytes(range(64)) * 3
_FX_STATE = b"\x07" * 40 + b"\x01\x02"


def _write_patch_presets(root: Path) -> tuple[Path, Path]:
    """A Sytrus generator `.fst` and a 2-slot mixer-chain `.fst`, both synthetic."""
    from . import flp_writer

    enc = flp_writer._encode_event

    def s(text: str) -> bytes:
        return flp_writer._encode_string(text, True)

    def version(text: str) -> bytes:
        return enc(199, (text + "\0").encode("ascii"))

    ev212 = bytes(52)
    gen_dir = root / "Generators" / "Sytrus"
    gen_dir.mkdir(parents=True, exist_ok=True)
    gen = gen_dir / "Deep Bass.fst"
    body = version("12.3.0.72") + enc(28, 3) + enc(201, s("Sytrus")) + enc(212, ev212)
    body += enc(203, s("Deep Bass")) + enc(155, 0) + enc(128, 0x2C9E3B) + enc(213, _GEN_STATE)
    gen.write_bytes(_fl_container(body, fmt=48))

    def slot(plugin: str, state: bytes, index: int, display: str | None = None) -> bytes:
        out = enc(201, s(plugin)) + enc(212, ev212)
        if display:
            out += enc(203, s(display))
        return out + enc(155, 0) + enc(128, 0x565148) + enc(41, 0) + enc(213, state) + enc(98, index)

    def pid(base: int, track: int, slot_index: int, offset: int) -> int:
        return ((base + (track << 6) + slot_index) << 16) | offset

    ev225 = b"".join(struct.pack("<III", 0, p, v) for p, v in (
        (pid(0x2000, 0, 0, 0x1F00), 1), (pid(0x2000, 0, 2, 0x1F01), 9000), (pid(0x2000, 0, 0, 0x1FC0), 10000),
    ))
    body = version("21.1.0.3682") + enc(42, 0) + enc(236, bytes(12))
    body += slot("Fruity Parametric EQ 2", _GEN_STATE, 0) + enc(98, 1)
    body += slot("Fruity Reeverb 2", _FX_STATE, 2, display="Big Room")
    body += b"".join(enc(98, i) for i in range(3, 10)) + enc(225, ev225)
    mixer = root / "Vocal Chain.fst"
    mixer.write_bytes(_fl_container(body, fmt=64))
    return gen, mixer


def t_v1_patch_mine(tmp: Path) -> dict[str, Any]:
    from . import flp_builder, flp_parser, patch_mine

    lib = tmp / "presets"
    _write_patch_presets(lib)
    db = Path(os.environ["FLMCP_PATCH_MINE_DB"])
    _check(patch_mine.default_db_path() == db, f"Patch Mine DB escaped the sandbox: {patch_mine.default_db_path()}")
    _check(patch_mine.search_patches("bass")["results"] == [], "search before indexing returned hits")

    idx = patch_mine.index_patches([lib], include_factory=False, include_user=False, include_flps=False)
    _check(idx["scanned"] == 2 and idx["indexed"] == 2 and idx["errors"] == 0, f"index {idx}")
    _check(idx["patches"] == {"channel": 1, "mixer": 1}, f"patch counts {idx['patches']}")
    _check(db.is_file(), "index DB was not written to FLMCP_PATCH_MINE_DB")
    again = patch_mine.index_patches([lib], include_factory=False, include_user=False, include_flps=False)
    _check(again["unchanged"] == 2 and again["indexed"] == 0, f"re-index not incremental: {again}")

    bass = patch_mine.search_patches(role="bass")["results"]
    _check([r["name"] for r in bass] == ["Deep Bass"], f"role=bass {bass}")
    _check(bass[0]["source_kind"] == "fst_generator", f"source_kind {bass[0]['source_kind']}")
    _check([r["name"] for r in patch_mine.search_patches("deep")["results"]] == ["Deep Bass"], "query 'deep'")
    chains = patch_mine.search_patches(kind="mixer")["results"]
    _check([r["name"] for r in chains] == ["Vocal Chain"], f"kind=mixer {chains}")
    reverb = patch_mine.search_patches(plugin="reeverb")["results"]
    _check(len(reverb) == 1 and reverb[0]["plugins"] == ["Fruity Parametric EQ 2", "Fruity Reeverb 2"],
           f"plugin=reeverb {reverb}")
    try:
        patch_mine.search_patches(kind="banana")
        raise BenchmarkFailure("unknown kind was accepted")
    except ValueError:
        pass

    graft = patch_mine.get_patch_graft(bass[0]["id"])
    _check(graft["plugin"] == "Sytrus" and graft["ev213"] == _GEN_STATE, "channel graft lost the plugin state")
    chain = patch_mine.get_patch_graft(chains[0]["id"])
    _check([sl["slot"] for sl in chain["slots"]] == [0, 2], f"chain slots {chain['slots']}")

    out = tmp / "grafted.flp"
    flp_builder.build_flp(
        out, tempo=140.0, title="Mined",
        channels=[{"name": "Mined Bass", "patch_graft": graft, "mixer_track": 1}],
        mixer_chains={"1": chain}, dry_run=False,
    )
    info = flp_parser.inspect_flp(out)
    _check(info["ok"] and info["warnings"] == [], f"grafted project: {info.get('warnings')}")
    back = patch_mine.extract_channel_graft(out, channel_index=0)
    _check(back["plugin"] == "Sytrus" and back["ev213"] == _GEN_STATE, "channel state did not round-trip")
    mixers = {m["mixer_track"]: m for m in patch_mine.harvest_file(out)["mixers"]}
    _check(1 in mixers, f"mixer track 1 has no grafted chain: {sorted(mixers)}")
    slots = [(sl["slot"], sl["plugin"]) for sl in mixers[1]["slots"]]
    _check(slots == [(0, "Fruity Parametric EQ 2"), (2, "Fruity Reeverb 2")], f"grafted slots {slots}")
    return {"indexed": idx["patches"], "grafted_slots": len(slots), "db": db.name}


def t_v1_flp_tx(tmp: Path) -> dict[str, Any]:
    from . import flp_builder, flp_parser
    from .flp_transaction import FlpTransactionManager, store_dir

    proj = tmp / "Song.flp"
    flp_builder.build_flp(
        proj, tempo=120.0, title="Base",
        channels=[{"name": "Kick", "kind": "sampler", "mixer_track": 1}],
        patterns=[{"index": 1, "name": "Drums",
                   "notes": [{"channel": 0, "midi": 60, "start_bar": 0.0, "length_bars": 0.25}]}],
        dry_run=False,
    )
    original = proj.read_bytes()
    mgr = FlpTransactionManager()
    tx = mgr.begin(proj, label="FLBench")["tx_id"]
    mgr.queue(tx, "set_tempo", tempo=140)
    mgr.queue(tx, "add_channels", channels=[{"name": "Bass", "kind": "sampler", "mixer_track": 2}])
    mgr.queue(tx, "add_patterns", patterns=[{"index": 2, "name": "Bassline", "notes": [
        {"channel": 1, "midi": 36, "start_bar": 0.0, "length_bars": 0.5}]}])
    mgr.queue(tx, "add_placements", placements=[{"pattern": 1, "track": 1, "start_bar": 1, "length_bars": 1}])

    pv = mgr.preview(tx)
    _check(pv["ok"] and pv["base_changed_on_disk"] is False, f"preview {pv.get('error')}")
    _check(proj.read_bytes() == original, "preview mutated the project")
    _check(not (tmp / ".flmcp").exists(), "preview wrote a version store")
    _check(pv["diff"]["metadata"]["tempo"]["after"] == 140.0, "preview diff lost the tempo")
    _check(len(pv["diff"]["channels"]["added"]) == 1 and len(pv["diff"]["patterns"]["added"]) == 1,
           "preview diff lost the channel/pattern")

    res = mgr.commit(tx, check_changed_fn=lambda: False, reopen_fn=lambda _p: True)
    _check(res["ok"] and res["version_id"] == "v0002" and res["parent_version_id"] == "v0001", f"commit {res}")
    _check(Path(res["archive_path"]).read_bytes() == proj.read_bytes(), "archive differs from the committed file")
    parsed = flp_parser.inspect_flp(proj)
    _check(parsed["tempo"] == 140.0 and len(parsed["channels"]) == 2, "commit did not apply")
    _check(tmp.resolve() in store_dir(proj).resolve().parents, "version store escaped the project folder")

    listed = mgr.list_versions(proj)
    _check([v["id"] for v in listed["versions"]] == ["v0001", "v0002"] and listed["head"] == "v0002",
           f"versions {listed}")
    d = mgr.diff_versions(proj, "v0001", "head")
    _check(d["ok"] and d["metadata"]["tempo"] == {"before": 120.0, "after": 140.0}, f"diff {d.get('metadata')}")

    rb = mgr.rollback(proj, "v0001", check_changed_fn=lambda: False)
    _check(rb["ok"] and rb["version_id"] == "v0001" and rb["previous_version_id"] == "v0002", f"rollback {rb}")
    _check(proj.read_bytes() == original, "rollback did not restore the exact original bytes")
    return {"versions": len(listed["versions"]), "restored_bytes": len(original)}


def t_v1_fsc(tmp: Path) -> dict[str, Any]:
    from . import fsc_scores

    notes = [
        {"midi": 60, "position_ticks": 0, "length_ticks": 96, "velocity": 0.5, "slide": True, "color": 3},
        {"midi": 64, "time_bars": 0.25, "duration_bars": 0.5, "velocity": 1.0, "porta": True},
        {"midi": 67, "position_ticks": 192, "length_ticks": 48, "muted": True, "velocity": 0.0, "color": 15},
    ]
    out = tmp / "riff.fsc"
    res = fsc_scores.write_fsc(out, notes)
    _check(res["ok"] and res["note_count"] == 3, f"write_fsc {res}")
    data = out.read_bytes()
    _check(data[:4] == b"FLhd" and data[14:18] == b"FLdt", "bad container magic")
    _check(struct.unpack_from("<IHHH", data, 4) == (6, 16, 1, 96), f"header {struct.unpack_from('<IHHH', data, 4)}")
    _check(struct.unpack_from("<I", data, 18)[0] == len(data) - 22, "FLdt length mismatch")

    parsed = fsc_scores.read_fsc(out)
    _check(parsed["ok"] and parsed["ppq"] == 96 and parsed["record_bytes"] == 24, f"read_fsc {parsed.get('error')}")
    _check(parsed["events"] == [199, 65, 224], f"events {parsed['events']}")
    n = {x["midi"]: x for x in parsed["notes"]}
    _check(len(n) == 3, f"note count {len(parsed['notes'])}")
    _check((n[60]["position_ticks"], n[60]["length_ticks"]) == (0, 96), "C5 ticks")
    _check(n[60]["slide"] and not n[60]["porta"] and n[60]["color"] == 3, "C5 slide/color")
    _check(abs(n[60]["velocity"] - 0.5) < 0.01, "C5 velocity")
    _check((n[64]["position_ticks"], n[64]["length_ticks"]) == (96, 192) and n[64]["porta"], "E5 ticks/porta")
    _check(n[67]["muted"] and n[67]["color"] == 15 and n[67]["velocity"] == 0.0, "G5 mute/color/velocity")
    _check(fsc_scores.build_fsc_bytes(parsed["notes"]) == data, "decoded notes did not re-encode byte for byte")

    hi = tmp / "hi_ppq.fsc"
    fsc_scores.write_fsc(hi, [{"midi": 62, "time_bars": 1, "duration_bars": 1}], ppq=192, beats_per_bar=3.0)
    waltz = fsc_scores.read_fsc(hi, beats_per_bar=3.0)
    _check(waltz["ppq"] == 192, f"ppq {waltz['ppq']}")
    _check((waltz["notes"][0]["position_ticks"], waltz["notes"][0]["length_ticks"]) == (576, 576),
           f"3/4 bar at PPQ 192: {waltz['notes'][0]}")
    return {"notes": 3, "bytes": len(data), "ppq_checked": [96, 192]}


def t_v1_automation(tmp: Path) -> dict[str, Any]:
    from . import flp_automation, flp_parser, flp_writer

    modes = ("single_curve", "hold", "smooth")
    points = [{"position_beats": 0, "value": 0.0}]
    for i, mode in enumerate(modes, start=1):
        points.append({"bar": float(i), "value": round(0.3 * i, 2), "tension": 0.25 * (i - 2), "mode": mode})
    raw = flp_automation.encode_automation_envelope(points)
    dec = flp_automation.decode_automation_envelope(raw)
    _check(dec["point_count"] == 4 and dec["length_beats"] == 12.0, f"decoded {dec['point_count']} points")
    _check([p["mode"] for p in dec["points"][1:]] == list(modes), f"modes {[p['mode'] for p in dec['points']]}")
    _check([p["mode_code"] for p in dec["points"][1:]] == [flp_automation.CURVE_MODES[m] for m in modes],
           "mode codes")
    again = flp_automation.encode_automation_envelope(dec["points"], raw_header=dec["raw_header"],
                                                      raw_tail=dec["raw_tail"])
    _check(again == raw, "decoded envelope did not re-encode byte for byte")

    block = flp_automation.build_automation_channel_events(7, "Cutoff Sweep", points, color="#48B858")
    keys = [k for k, _ in flp_parser._events(memoryview(block))]
    _check(keys[0] == 64 and keys[-1] == 51 and keys.count(234) == 1, f"channel block keys {keys}")
    body = flp_writer._encode_event(199, b"24.2.99.4720\0") + block
    project = _fl_container(body, channel_count=1)
    inspected = flp_parser._inspect(project)
    _check(inspected["ok"] and inspected["channels"][0]["name"] == "Cutoff Sweep", "automation channel not parsed")
    found = flp_automation.iter_automation_envelopes(project)
    _check(found == [{"channel": 7, "name": "Cutoff Sweep", "raw": raw}], f"iter_automation_envelopes {found}")
    _check(flp_automation.automation_length_ticks(points) == 12 * 96, "length ticks")
    return {"points": 4, "modes": list(modes), "ev234_bytes": len(raw)}


def t_v1_loopback(tmp: Path) -> dict[str, Any]:
    import ctypes

    from . import win_process_loopback as wpl

    _check(ctypes.sizeof(wpl.WAVEFORMATEX) == 18, f"WAVEFORMATEX is {ctypes.sizeof(wpl.WAVEFORMATEX)} bytes")
    fmt = wpl.make_float_waveformat(48000)
    fields = struct.unpack("<HHIIHHH", ctypes.string_at(ctypes.addressof(fmt), 18))
    _check(fields == (3, 2, 48000, 384000, 8, 32, 0), f"float WAVEFORMATEX {fields}")
    _check(ctypes.sizeof(wpl.AUDIOCLIENT_PROCESS_LOOPBACK_PARAMS) == 8, "loopback params size")
    _check(ctypes.sizeof(wpl.AUDIOCLIENT_ACTIVATION_PARAMS) == 12, "activation params size")
    _check(wpl.AUDIOCLIENT_ACTIVATION_PARAMS.ProcessLoopbackParams.offset == 4, "activation params layout")
    ptr = ctypes.sizeof(ctypes.c_void_p)
    _check(ctypes.sizeof(wpl.PROPVARIANT) == 8 + 2 * ptr, f"PROPVARIANT is {ctypes.sizeof(wpl.PROPVARIANT)} bytes")
    _check(wpl.PROPVARIANT.vt.offset == 0 and wpl.PROPVARIANT.blob.offset == 8, "PROPVARIANT layout")

    pv, params = wpl.make_activation_params(4321)
    _check(pv.vt == wpl.VT_BLOB == 0x41 and pv.blob.cbSize == 12, "VT_BLOB propvariant")
    blob = struct.unpack("<III", ctypes.string_at(pv.blob.pBlobData, 12))
    _check(blob == (1, 4321, 0), f"activation blob {blob}")
    _check(params.ProcessLoopbackParams.TargetProcessId == 4321, "params not kept alive with the blob")
    rejected = 0
    for bad in (0, -1, True, "123", 2 ** 32):
        try:
            wpl.make_activation_params(bad)  # type: ignore[arg-type]
        except ValueError:
            rejected += 1
    _check(rejected == 5, f"only {rejected}/5 bad pids rejected")
    _check(wpl.PROCESS_LOOPBACK_STREAM_FLAGS == 0x88020000, f"stream flags {wpl.PROCESS_LOOPBACK_STREAM_FLAGS:#x}")
    return {"propvariant_bytes": ctypes.sizeof(wpl.PROPVARIANT), "pointer_bytes": ptr}


# --------------------------------------------------------------------------- v1.0 production engines


def t_v1_oneshots(tmp: Path) -> dict[str, Any]:
    import numpy as np
    import soundfile as sf

    from . import audio_synth

    sr = 22050
    res = audio_synth.synthesize_808(tmp / "808.wav", root_note="A1", duration_sec=1.0, sample_rate=sr)
    _check(res["bit_depth"] == 24 and sf.info(str(tmp / "808.wav")).subtype == "PCM_24", "808 is not 24-bit")
    data, rate = sf.read(str(tmp / "808.wav"), always_2d=True, dtype="float64")
    body = data[int(0.15 * rate):].mean(axis=1)
    lo = 20.0
    spec = np.abs(np.fft.rfft(body * np.hanning(len(body)), 1 << 19))
    freqs = np.fft.rfftfreq(1 << 19, 1.0 / rate)
    band = (freqs >= lo) & (freqs <= 200.0)
    measured = float(freqs[band][int(np.argmax(spec[band]))])
    _check(abs(measured - 55.0) <= 1.5, f"808 fundamental {measured:.2f} Hz, expected 55 Hz ±1.5")

    made = {"808": res}
    made["kick"] = audio_synth.synthesize_kick(tmp / "kick.wav", style="trap", sample_rate=sr)
    made["snare"] = audio_synth.synthesize_snare(tmp / "snare.wav", style="house", sample_rate=sr)
    made["hihat"] = audio_synth.synthesize_hihat(tmp / "hat.wav", sample_rate=sr)
    made["riser"] = audio_synth.synthesize_riser(tmp / "riser.wav", duration_bars=1.0, bpm=150.0, sample_rate=sr)
    _check(abs(made["riser"]["duration_sec"] - 1.6) < 0.01, f"riser length {made['riser']['duration_sec']}")
    peaks = {}
    for kind, info in made.items():
        audio, _ = sf.read(info["path"], always_2d=True, dtype="float64")
        _check(np.all(np.isfinite(audio)), f"{kind} has non-finite samples")
        peak = float(np.max(np.abs(audio)))
        _check(peak < 1.0, f"{kind} clips ({peak:.4f})")
        _check(-1.2 <= info["peak_dbfs"] <= -0.5, f"{kind} peak {info['peak_dbfs']} dBFS")
        peaks[kind] = info["peak_dbfs"]
    try:
        audio_synth.synthesize_kick(tmp / "x.wav", sample_rate=float("nan"))
        raise BenchmarkFailure("NaN sample_rate was accepted")
    except ValueError:
        pass
    return {"fundamental_hz": round(measured, 2), "peaks_dbfs": peaks}


def t_v1_drum_swing(tmp: Path) -> dict[str, Any]:
    import numpy as np
    import soundfile as sf

    from . import audio_synth, drum_transcribe

    sr, bpm = 44100, 120.0
    shots = {}
    for kind, fn in (("kick", audio_synth.synthesize_kick), ("snare", audio_synth.synthesize_snare),
                     ("hihat", audio_synth.synthesize_hihat)):
        fn(tmp / f"{kind}.wav", sample_rate=sr)
        shots[kind] = sf.read(str(tmp / f"{kind}.wav"), always_2d=True, dtype="float64")[0]
    step16 = 60.0 / bpm / 4.0
    total = int(sr * (step16 * 32 + 0.5))
    mix = np.zeros((total, 2))
    plan = {"kick": ([0, 8, 16, 24], 0.9), "snare": ([4, 12, 20, 28], 0.7), "hihat": (list(range(32)), 0.35)}
    for kind, (steps, gain) in plan.items():
        for step in steps:
            swing = 1.0 / 3.0 if step % 2 == 1 else 0.0  # triplet swing: odd 16ths +1/3 step
            i0 = int(round((step + swing) * step16 * sr))
            seg = shots[kind][: total - i0]
            mix[i0:i0 + len(seg)] += gain * seg
    mix /= np.max(np.abs(mix)) * 1.12
    loop = tmp / "swung_loop.wav"
    sf.write(str(loop), mix, sr, subtype="PCM_24")

    res = drum_transcribe.transcribe_drum_stem(loop, bpm=bpm, bars=2)
    counts = res["hit_counts"]
    _check(counts.get("kick", 0) >= 3, f"kick hits {counts}")
    _check(counts.get("snare", 0) >= 3, f"snare hits {counts}")
    _check(counts.get("hihat", 0) + counts.get("open_hat", 0) >= 12, f"hat hits {counts}")
    swing = res["estimated_groove_swing"]
    _check(60.0 <= swing <= 72.0, f"swing {swing}% not in 60..72")
    return {"hit_counts": counts, "swing_percent": swing}


def _write_three_sections(path: Path, sr: int = 22050, seconds: float = 2.0) -> None:
    import numpy as np
    import soundfile as sf

    rng = np.random.default_rng(3)
    parts = []
    for amp, tone in ((0.02, 220.0), (0.15, 55.0), (0.04, 440.0)):
        t = np.arange(int(seconds * sr)) / sr
        x = rng.standard_normal((len(t), 2)) * amp
        parts.append(x + (np.sin(2 * np.pi * tone * t) * amp * 2)[:, None])
    sf.write(str(path), np.concatenate(parts), sr)


def t_v1_ears_pro(tmp: Path) -> dict[str, Any]:
    from . import ears_pro

    song = tmp / "song.wav"
    _write_three_sections(song)
    fake = {"true_peak_dbtp": -0.2, "sample_peak_dbfs": -0.9, "integrated_lufs": -12.0, "flags": []}
    plan = ears_pro.plan_eq2_limiter_iteration(song, [0.0] * 30, ceiling_dbtp=-1.0, report_fn=lambda p, t: fake)
    eq, lim = plan["eq"], plan["limiter"]
    _check(len(eq["bands"]) == 7, f"EQ 2 plan has {len(eq['bands'])} bands, expected 7")
    _check(eq["owned_tag"] == "fLMCP EQ2" and lim["owned_tag"] == "fLMCP Limiter", "owned tags")
    _check(eq["rms_error_after_db"] <= eq["rms_error_before_db"], "EQ fit made the error worse")
    _check(abs(lim["ceiling_db"] - (-1.0 - 0.7 - 0.1)) < 0.01, f"limiter ceiling {lim['ceiling_db']}")
    _check(lim["predicted_true_peak_max_dbtp"] <= -1.0, f"TP guard {lim['predicted_true_peak_max_dbtp']}")

    out = ears_pro.analyze_sections(song, markers=[{"time": 0, "name": "intro"}, {"time": 2, "name": "drop"},
                                                   {"time": 4, "name": "outro"}])
    secs = out["sections"]
    _check([s["label"] for s in secs] == ["intro", "drop", "outro"], f"labels {[s['label'] for s in secs]}")
    _check(secs[1]["integrated_lufs"] > secs[0]["integrated_lufs"] + 6.0, "drop is not louder than the intro")

    png = ears_pro.render_spectrogram_png(song, tmp / "spec" / "song.png", width=320, height=128, markers=[2, 4])
    data = Path(png["path"]).read_bytes()
    _check(ears_pro.png_dimensions(data) == (320, 128) == (png["width"], png["height"]), "PNG dimensions")
    return {"bands": len(eq["bands"]), "ceiling_db": lim["ceiling_db"], "sections": len(secs), "png_bytes": len(data)}


def t_v1_project_memory(tmp: Path) -> dict[str, Any]:
    from . import project_memory as pmem

    flp = tmp / "beat.flp"
    mem = pmem.load_memory(flp)
    _check(mem["channel_roles"] == {} and mem["project_name"] == "beat", "fresh memory is not empty")
    pmem.update_roles(mem, {0: "kick", "1": {"role": "808", "mixer_track": 3}})
    pmem.update_roles(mem, pmem.infer_channel_roles([{"index": 2, "name": "Hats"}]), source="auto")
    pmem.update_roles(mem, {5: "bass"}, kind="mixer")
    pmem.record_decision(mem, "mix", "Cut 300 Hz on the 808", details={"db": -2})
    path = pmem.save_memory(mem)
    _check(path == tmp / "beat.flmcp.json", f"sidecar path {path}")

    loaded = pmem.load_memory(flp)
    _check(loaded["channel_roles"]["0"]["role"] == "kick" and loaded["channel_roles"]["0"]["locked"],
           "user role not locked")
    _check(loaded["channel_roles"]["1"]["mixer_track"] == 3, "mixer_track lost")
    _check(loaded["decisions"][0]["summary"] == "Cut 300 Hz on the 808", "decision lost")
    low = pmem.resolve_role_targets(loaded, "low_end")
    _check({(t["source"], t["role"]) for t in low} == {
        ("channel_roles", "kick"), ("channel_roles", "808"), ("mixer_roles", "bass")}, f"low_end {low}")
    _check({t["role"] for t in pmem.resolve_role_targets(loaded, "drums")} == {"kick", "hats"}, "drums family")
    try:
        pmem.resolve_role_targets(loaded, "kazoo")
        raise BenchmarkFailure("unknown role accepted")
    except ValueError:
        pass

    path.write_text("{not json", encoding="utf-8")
    recovered = pmem.load_memory(flp)
    _check(recovered["channel_roles"] == {}, "corrupt sidecar was not replaced by defaults")
    quarantined = list(tmp.glob("beat.flmcp.json.corrupt-*"))
    _check(len(quarantined) == 1 and quarantined[0].read_text(encoding="utf-8") == "{not json",
           "corrupt sidecar was not quarantined")
    return {"roles": len(loaded["channel_roles"]), "low_end_targets": len(low), "quarantined": quarantined[0].name}


def t_v1_journal_console(tmp: Path) -> dict[str, Any]:
    import re
    from types import SimpleNamespace

    from . import action_journal, session_console
    from .action_journal import ActionJournal

    _check(strict_exit_code({"failed": 0, "total": 0}) == 1, "strict mode passed an empty run")
    calls: list[tuple[str, dict[str, Any]]] = []
    restored: list[str] = []
    client = SimpleNamespace(call=lambda action, **params: calls.append((action, params)) or {"ok": True})
    path = tmp / "journal" / "journal.json"
    with _patched(action_journal, "get_client", lambda: client), \
            _patched(action_journal.mix_session, "restore",
                     lambda name, dry_run=False: restored.append(name) or {"ok": True}):
        j = ActionJournal(persist_path=path)
        j.record("mixer_set_volume_db", {"track": 1, "db": -3.0}, result={"previous_db": 0.0})
        e_chain = j.record("mixer_apply_chain", {"track": 1, "chain": "x", "dry_run": False},
                           result={"ok": True, "checkpoint": "cp-7"})
        _check(json.loads(path.read_text(encoding="utf-8"))["next_id"] == 3, "journal not persisted")

        j2 = ActionJournal(persist_path=path)  # a server restart
        _check(j2.history()["total_recorded"] == 2, "restart lost journal entries")
        blocked = j2.rollback(entry_id=e_chain.id, dry_run=False)
        _check(not blocked["ok"] and e_chain.id in blocked["skipped"] and restored == [],
               "prior-session entry rolled back without allow_prior_session")
        _check(any(r.get("reason") == action_journal.PRIOR_SESSION_REASON for r in blocked["results"]),
               "missing prior-session reason")
        done = j2.rollback(entry_id=e_chain.id, dry_run=False, allow_prior_session=True)
        _check(done["ok"] and restored == ["cp-7"], f"opt-in rollback {done}")

        older = j2.record("pattern_move", {"direction": -1}, result={"ok": True})
        e_undo = j2.record("channel_set_name", {"index": 0, "name": "Lead"}, result={"ok": True})
        j2.record("pattern_move", {"direction": 1}, result={"ok": True})
        guarded = j2.rollback(steps=3, dry_run=False, skip_blocked=False)
        _check(not guarded["ok"] and guarded["skipped"] == [e_undo.id], f"global undo guard {guarded}")
        _check(guarded.get("stopped_at") == e_undo.id and guarded.get("not_attempted") == [older.id],
               f"rollback did not stop at the blocked entry: {guarded}")
        _check(calls == [("patterns.move", {"direction": -1})], f"bridge calls {calls}")
        skipped = next(r for r in guarded["results"] if r["id"] == e_undo.id)
        _check(skipped["reason"] == "global_undo_requires_opt_in", f"skip reason {skipped['reason']}")
        opted = j2.rollback(steps=1, dry_run=False, allow_global_undo=True)
        _check(opted["ok"] and calls[-1] == ("project.undo", {}), "allow_global_undo did not undo")

    evil = "</script><img src=x onerror=alert(1)><!--"
    html = session_console.build_console_html({"project": {"name": evil, "bpm": 140},
                                               "journal": [{"tool": evil, "summary": "x"}]})
    _check("Content-Security-Policy" in html and "default-src 'none'" in html, "console CSP missing")
    _check("<img" not in html and "<!--" not in html and html.count("</script>") == 2, "console XSS escape")
    _check("innerHTML" not in html, "console uses innerHTML")
    m = re.search(r'<script type="application/json" id="flmcp-initial-state">(.*?)</script>', html, re.S)
    _check(m is not None and json.loads(m.group(1))["project"]["name"] == evil, "initial state did not round-trip")
    _check(session_console.script_safe_json("</script>") == '"\\u003c/script\\u003e"', "script_safe_json")
    try:
        session_console.build_console_html({"meters": {"lufs_integrated": math.nan}})
        raise BenchmarkFailure("NaN meter accepted")
    except ValueError:
        pass
    return {"journal_calls": len(calls), "restored": restored, "html_bytes": len(html)}


# --------------------------------------------------------------------------- 11. v11_binary


def _flp_body(raw: bytes) -> bytes:
    pos = raw.index(b"FLdt")
    size = struct.unpack_from("<I", raw, pos + 4)[0]
    return raw[pos + 8:pos + 8 + size]


def t_v11_linked_automation(tmp: Path) -> dict[str, Any]:
    """Build an .flp with a linked ev 227/230 automation clip, round-trip and diff it."""
    from . import flp_automation, flp_builder, flp_writer

    unlinked = tmp / "unlinked.flp"
    linked = tmp / "linked.flp"
    points = [
        {"bar": 0.0, "value": 0.15, "mode": "single_curve"},
        {"bar": 4.0, "value": 0.95, "tension": -0.25, "mode": "smooth"},
    ]
    flp_builder.build_flp(
        output_path=unlinked,
        tempo=128.0,
        channels=[
            {"name": "Lead", "kind": "generator", "plugin": "3x Osc", "mixer_track": 2},
            {"name": "Filter Sweep", "kind": "automation_clip", "points": points},
        ],
        dry_run=False,
    )
    res = flp_builder.build_flp(
        output_path=linked,
        tempo=128.0,
        channels=[
            {"name": "Lead", "kind": "generator", "plugin": "3x Osc", "mixer_track": 2},
            {
                "name": "Filter Sweep",
                "kind": "automation_clip",
                "points": points,
                "target": {"kind": "mixer_volume", "track": 2},
                "formula": "1-Input",
            },
        ],
        dry_run=False,
    )
    _check(flp_builder.automation_target_supported() is True, "automation_target_supported must be True")
    _check(res["verified"]["automation_link_count"] >= 1, f"expected link count >= 1: {res['verified']}")
    body = _flp_body(linked.read_bytes())
    links = flp_automation.decode_automation_links(body)
    _check(len(links) == 1 and links[0]["kind"] == "mixer_volume", f"decoded links: {links}")
    _check(links[0]["track"] == 2 and links[0].get("formula") == "1-Input", f"link target: {links[0]}")
    diff = flp_writer.diff_flp(unlinked, linked)
    _check(not diff["musically_identical"] and diff["automation_links"]["added"], f"diff missed link: {diff}")
    return {"links": len(links), "formula": links[0].get("formula")}


def t_v11_mixer_routing_graph(tmp: Path) -> dict[str, Any]:
    """Offline mixer buses, sends and 0% sidechain routing + cycle rejection + diff."""
    from . import flp_builder, flp_routing, flp_writer

    plain = tmp / "plain.flp"
    routed = tmp / "routed.flp"
    flp_builder.build_flp(output_path=plain, tempo=140.0, dry_run=False)
    flp_builder.build_flp(
        output_path=routed,
        tempo=140.0,
        mixer_routes=[
            {"src": 1, "dst": 0, "enabled": False},
            {"src": 1, "dst": 5, "enabled": True, "level": 0.8},
            {"src": 1, "dst": 2, "sidechain": True},
            {"src": 5, "dst": 0, "enabled": True, "level": 0.8},
        ],
        dry_run=False,
    )
    body = _flp_body(routed.read_bytes())
    graph = flp_routing.decode_mixer_routing(body)
    routes = {(r["src"], r["dst"]): r for r in graph["routes"]}
    _check((1, 5) in routes and routes[(1, 5)]["enabled"] is True, f"bus route missing: {routes}")
    _check((1, 2) in routes and routes[(1, 2)]["sidechain"] is True and routes[(1, 2)]["level"] == 0.0, f"sidechain: {routes}")
    _check((1, 0) not in routes, "disabled master route stayed enabled")
    diff = flp_writer.diff_flp(plain, routed)
    _check(not diff["musically_identical"] and diff["mixer_routing"]["added"], f"diff missed routing: {diff}")
    try:
        flp_routing.apply_mixer_routing(body, [{"src": 5, "dst": 1, "enabled": True}])
        raise BenchmarkFailure("cycle 1->5->1 was not rejected")
    except ValueError:
        pass
    return {"routes": len(routes), "sidechain_verified": True}


def t_v11_surgical_tx_and_diff(tmp: Path) -> dict[str, Any]:
    """Surgical FLP transaction ops (move/duplicate/transpose/replace) and trustworthy musical diff."""
    from . import flp_builder, flp_transaction, flp_writer

    song = tmp / "song.flp"
    flp_builder.build_flp(
        output_path=song,
        tempo=130.0,
        channels=[{"name": "Lead", "kind": "generator", "plugin": "3x Osc"}],
        patterns=[{
            "index": 1,
            "name": "Hook",
            "notes": [
                {"channel": 0, "midi": 60, "start_bar": 0.0, "length_bars": 0.5, "velocity": 0.8},
                {"channel": 0, "midi": 64, "start_bar": 0.5, "length_bars": 0.5, "velocity": 0.8},
            ],
        }],
        placements=[{"pattern": 1, "track": 1, "start_bar": 1.0, "length_bars": 4.0}],
        dry_run=False,
    )
    before = tmp / "before.flp"
    before.write_bytes(song.read_bytes())
    mgr = flp_transaction.FlpTransactionManager()
    tx_id = mgr.begin(song, label="surgical")["tx_id"]
    mgr.queue(tx_id, "duplicate_section", start_bar=1.0, end_bar=5.0, dest_bar=5.0)
    mgr.queue(tx_id, "transpose_pattern", pattern=1, semitones=2)
    preview = mgr.preview(tx_id)
    _check(preview["ok"] and len(preview["edits"]) == 2, f"preview failed: {preview}")
    committed = mgr.commit(tx_id)
    _check(committed["ok"], f"commit failed: {committed}")
    diff = flp_writer.diff_flp(before, song)
    _check(not diff["byte_identical"] and not diff["musically_identical"], f"diff wrong: {diff}")
    _check(not diff["unclassified_binary_changes"], f"unclassified diff: {diff}")
    _check(bool(diff["pattern_notes"]), f"transpose not in pattern_notes diff: {diff['pattern_notes']}")
    return {"edits": len(preview["edits"]), "version": committed["version_id"]}


def t_v11_odd_meter_and_full_notes(tmp: Path) -> dict[str, Any]:
    """Odd-meter 7/8 header + full 24-byte note fields (fine_pitch/release/mod_x/mod_y/group)."""
    from . import flp_builder, flp_writer

    plain44 = tmp / "plain44.flp"
    out = tmp / "odd78.flp"
    flp_builder.build_flp(output_path=plain44, tempo=118.0, dry_run=False)
    flp_builder.build_flp(
        output_path=out,
        tempo=118.0,
        time_sig_num=7,
        time_sig_den=8,
        beats_per_bar=None,
        channels=[{"name": "Synth", "kind": "generator", "plugin": "3x Osc"}],
        patterns=[{
            "index": 1,
            "name": "Riff",
            "notes": [{
                "channel": 0, "midi": 62, "start_bar": 0.0, "length_bars": 0.5,
                "velocity": 0.85, "fine_pitch": 135, "release": 90, "mod_x": 180, "mod_y": 96, "group": 3,
            }],
        }],
        dry_run=False,
    )
    ts_diff = flp_writer.diff_flp(plain44, out).get("time_signature") or {}
    _check(ts_diff.get("after") == {"numerator": 7, "denominator": 8}, f"odd meter diff wrong: {ts_diff}")
    payloads = flp_writer._pattern_note_payloads(_flp_body(out.read_bytes()))
    note = flp_writer.decode_full_notes(payloads[1])[0]
    _check(
        note["fine_pitch"] == 135 and note["release"] == 90
        and note["mod_x"] == 180 and note["mod_y"] == 96 and note["group"] == 3,
        f"full note fields dropped: {note}",
    )
    return {"time_signature": "7/8", "group": note["group"]}


def t_v11_multitrack_midi_to_flp(tmp: Path) -> dict[str, Any]:
    """Multitrack SMF with tempo/meter compiles into channels, patterns, lanes and markers."""
    from . import flp_builder, flp_parser, flp_writer, midi_io, midi_to_flp

    # Build a minimal format-1 2-track MIDI file (tempo/meter + bass + lead) using stdlib bytes.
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

    meta_trk = _trk([
        (0, b"\xFF\x51\x03" + (468750).to_bytes(3, "big")),  # 128 BPM
        (0, b"\xFF\x58\x04\x03\x02\x18\x08"),               # 3/4 meter
    ])
    bass_trk = _trk([
        (0, b"\xFF\x03\x04Bass"),
        (0, b"\xC0\x26"),                                    # GM Synth Bass 1
        (0, b"\x90\x24\x64"),
        (480, b"\x80\x24\x00"),
    ])
    lead_trk = _trk([
        (0, b"\xFF\x03\x04Lead"),
        (0, b"\xC1\x50"),                                    # GM Square Lead
        (0, b"\x91\x48\x6E"),
        (480, b"\x81\x48\x00"),
    ])
    mid_path = tmp / "multi.mid"
    mid_path.write_bytes(b"MThd" + struct.pack(">IHHH", 6, 1, 3, 480) + meta_trk + bass_trk + lead_trk)
    parsed = midi_io.read_midi_multitrack(mid_path)
    _check(len(parsed["tracks"]) >= 2 and abs(parsed["initial_bpm"] - 128.0) < 0.2, f"midi parse: {parsed}")
    out_flp = tmp / "multi.flp"
    plain44 = tmp / "plain44_m.flp"
    flp_builder.build_flp(output_path=plain44, tempo=128.0, dry_run=False)
    res = midi_to_flp.compile_midi_to_flp(mid_path, out_flp, dry_run=False)
    _check(res["ok"] and out_flp.is_file(), f"compile failed: {res}")
    info = flp_parser.inspect_flp(out_flp)
    ts_diff = flp_writer.diff_flp(plain44, out_flp).get("time_signature") or {}
    _check(len(info["channels"]) >= 2 and ts_diff.get("after") == {"numerator": 3, "denominator": 4}, f"flp info: {ts_diff}")
    return {"tracks": len(parsed["tracks"]), "channels": len(info["channels"])}


# --------------------------------------------------------------------------- 12. v11_studio


def t_v11_blueprint_song_arranger(tmp: Path) -> dict[str, Any]:
    """Blueprint song arranger builds a previewed transaction with sections, fills and energy curve."""
    from . import flp_builder, song_arranger

    song = tmp / "loop.flp"
    flp_builder.build_flp(
        output_path=song,
        tempo=128.0,
        channels=[
            {"name": "Kick", "kind": "sampler", "mixer_track": 1},
            {"name": "Lead", "kind": "generator", "plugin": "3x Osc", "mixer_track": 2},
        ],
        patterns=[{
            "index": 1,
            "name": "Main Loop",
            "notes": [
                {"channel": 0, "midi": 60, "start_bar": 0.0, "length_bars": 0.25},
                {"channel": 0, "midi": 60, "start_bar": 0.5, "length_bars": 0.25},
                {"channel": 1, "midi": 69, "start_bar": 0.0, "length_bars": 0.5},
            ],
        }],
        placements=[{"pattern": 1, "track": 1, "start_bar": 1.0, "length_bars": 4.0}],
        dry_run=False,
    )
    res = song_arranger.arrange_song_from_blueprint(
        song,
        template="trap_banger",
        include_fills=True,
        include_transitions=False,
        include_automation=True,
        commit=False,
    )
    _check(res["ok"] and res["tx_id"] and not res["committed"], f"arranger failed: {res}")
    _check(len(res["blueprint"]["sections"]) >= 4 and len(res["planned_energy_curve"]) >= 4, "missing sections/curve")
    _check(res["preview"]["ok"], f"preview failed: {res['preview']}")
    return {"sections": len(res["blueprint"]["sections"]), "tx_id": res["tx_id"]}


def t_v11_kit_builder_and_preview(tmp: Path) -> dict[str, Any]:
    """One-click kit builder synthesizes a key-matched kit, preview WAV, _media and previewed tx."""
    from . import flp_builder, kit_builder

    song = tmp / "kit_song.flp"
    flp_builder.build_flp(output_path=song, tempo=140.0, dry_run=False)
    out_dir = tmp / "kit_out"
    res = kit_builder.build_kit(
        style="dark_trap",
        key="F minor",
        bpm=140.0,
        project_path=song,
        output_dir=out_dir,
        prefer_local_samples=False,
        synthesize_missing=True,
        use_patch_mine=False,
        preview_wav=True,
        commit=False,
    )
    filled_count = res["filled"] if isinstance(res["filled"], int) else len(res["filled"])
    _check(res["ok"] and filled_count >= 5, f"kit failed: {res}")
    _check(res.get("preview") and Path(res["preview"]["path"]).is_file(), f"preview missing: {res.get('preview')}")
    _check(bool(res.get("_media")), "missing _media attachment")
    _check(res["transaction"]["ok"] and res["transaction"]["tx_id"], f"tx missing: {res['transaction']}")
    return {"filled": filled_count, "media": len(res["_media"])}


def t_v11_takes_and_variations(tmp: Path) -> dict[str, Any]:
    """Generate 3 companion variations, keep winner, discard others and log decision to memory."""
    from . import project_memory, variations

    store = variations.TakesStore()
    flp = tmp / "takes.flp"
    flp.write_bytes(b"FLhd")
    out = variations.generate_compose_variations(
        role="bass_locked",
        count=3,
        source_notes=[
            {"midi": 57, "time_bars": 0.0, "duration_bars": 1.0, "velocity": 0.8},
            {"midi": 60, "time_bars": 0.0, "duration_bars": 1.0, "velocity": 0.8},
            {"midi": 64, "time_bars": 0.0, "duration_bars": 1.0, "velocity": 0.8},
        ],
        bars=4,
        dry_run=True,
        store=store,
    )
    _check(out["ok"] and len(out["takes"]) == 3, f"variations failed: {out}")
    winner = out["takes"][1]["take_id"]
    kept = store.keep_take(winner, discard_others=True, log_memory=True, flp_path=flp)
    _check(kept["ok"] and kept["take"]["status"] == "kept" and len(kept["discarded"]) == 2, f"keep failed: {kept}")
    mem = project_memory.load_memory(flp_path=flp)
    _check(bool(mem["decisions"]), "keep decision not logged in memory")
    return {"takes": len(out["takes"]), "kept": winner}


def t_v11_vocal_engine_and_balance(tmp: Path) -> dict[str, Any]:
    """Vocal sibilance measurement, vocal chain planning and vocal-vs-beat balance."""
    import numpy as np

    from . import vocal_engine

    sr = 44100
    t = np.linspace(0.0, 1.5, int(sr * 1.5), endpoint=False, dtype=np.float32)
    vocal = 0.25 * np.sin(2.0 * math.pi * 240.0 * t) + 0.18 * np.sin(2.0 * math.pi * 6800.0 * t)
    beat = 0.22 * np.sin(2.0 * math.pi * 110.0 * t) + 0.12 * np.sin(2.0 * math.pi * 1800.0 * t)
    v_path = tmp / "vocal.wav"
    b_path = tmp / "beat.wav"
    _write_wav16(v_path, vocal.tolist(), sr)
    _write_wav16(b_path, beat.tolist(), sr)

    sib = vocal_engine.measure_vocal_sibilance(v_path)
    _check(6000.0 <= sib["sibilance_peak_hz"] <= 7600.0, f"sibilance peak off: {sib}")
    plan = vocal_engine.plan_vocal_chain(
        style="modern_pop", key="A", scale="minor", pitch_correction=True, sibilance_metrics=sib,
    )
    _check(plan["ok"] and any(s["plugin"] == "Pitcher" for s in plan["chain"]), f"vocal plan: {plan}")
    bal = vocal_engine.measure_vocal_balance(v_path, b_path, style="modern_pop")
    _check(bal["ok"] and math.isfinite(bal["recommended_vocal_fader_shift_db"]), f"vocal balance: {bal}")
    return {"sibilance_peak_hz": round(sib["sibilance_peak_hz"], 1), "stages": len(plan["chain"])}


def t_v11_role_balance_and_eq2_width(tmp: Path) -> dict[str, Any]:
    """Role-based mix balance planner, calibrated EQ2 width mapping and strict capture guard."""
    from . import ears_pro, live_audio, mix_balance

    w_mid = ears_pro.q_to_eq2_width(1.4)
    q_rt = ears_pro.eq2_width_to_q(w_mid)
    _check(0.0 <= w_mid <= 1.0 and abs(q_rt - 1.4) < 0.05, f"EQ2 width round-trip failed: {w_mid} -> {q_rt}")
    plan = mix_balance.plan_role_balance(
        {
            "kick": {"track": 1, "short_term_lufs": -12.0, "peak_db": -3.0},
            "bass_808": {"track": 2, "short_term_lufs": -8.0, "peak_db": -1.5},
            "vocal": {"track": 3, "short_term_lufs": -18.0, "peak_db": -9.0},
        },
        profile="trap",
        max_step_db=6.0,
    )
    _check(plan["ok"] and plan["adjustments"], f"role balance plan failed: {plan}")
    by_role = {a["role"]: a["delta_db"] for a in plan["adjustments"]}
    _check(by_role.get("bass_808", 0.0) < 0 and by_role.get("vocal", 0.0) > 0, f"wrong direction: {by_role}")
    qual = live_audio.measure_signal_quality(None, silent_hint=True)
    _check(qual["usable"] is False, f"silent quality should be unusable: {qual}")
    return {"eq2_width": round(w_mid, 3), "roles_planned": len(by_role)}


# --------------------------------------------------------------------------- 13. v11_ux_platform


def t_v11_mcp_rich_media_envelope(tmp: Path) -> dict[str, Any]:
    """MCP 2.x rich media envelope turns PNG + WAV paths into ImageContent, AudioContent & ResourceLink."""
    from . import mcp_ux

    png = tmp / "chart.png"
    png.write_bytes(b"\x89PNG\r\n\x1a\n" + b"\x00" * 32)
    wav = tmp / "clip.wav"
    with wave.open(str(wav), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(22050)
        wf.writeframes(struct.pack("<100h", *([0] * 100)))
    payload = {
        "ok": True,
        mcp_ux.MEDIA_KEY: [
            mcp_ux.make_media_entry("image", png, label="Spectrum"),
            mcp_ux.make_media_entry("audio", wav, label="Preview"),
        ],
    }
    res = mcp_ux.build_rich_call_result(payload)
    types = [c.type for c in res.content]
    _check("text" in types and "image" in types and "audio" in types and "resource_link" in types, f"types: {types}")
    _check(mcp_ux.MEDIA_KEY not in (res.structured_content or {}), "_media not stripped from structured_content")
    return {"content_types": types}


def t_v11_background_jobs_cancel(tmp: Path) -> dict[str, Any]:
    """BackgroundJobManager runs progress, conflict locks and cancellation hooks cleanly."""
    import threading

    from . import job_manager

    mgr = job_manager.BackgroundJobManager(max_workers=2)
    try:
        started = threading.Event()
        hooks: list[str] = []

        def slow(job: job_manager.JobContext) -> str:
            job.report_progress(0.25, "working")
            job.register_cancel_hook(lambda: hooks.append("stopped"))
            started.set()
            job.wait_cancelled(5.0)
            job.check_cancelled()
            return "done"

        target = str(tmp / "out.wav")
        jid = mgr.submit("stems", slow, label="test", conflict_paths=[target])["job_id"]
        _check(started.wait(5.0), "job did not start")
        try:
            mgr.submit("stems", lambda j: "dup", conflict_paths=[target])
            raise BenchmarkFailure("conflict path allowed")
        except job_manager.JobConflictError:
            pass
        mgr.cancel(jid)
        final = mgr.result(jid, wait_sec=5.0)
        _check(final["status"] == "cancelled" and hooks == ["stopped"], f"cancel failed: {final}, {hooks}")
        return {"status": final["status"], "hooks": hooks}
    finally:
        mgr.shutdown(wait=True)


def t_v11_console_v2_and_resources(tmp: Path) -> dict[str, Any]:
    """Session Console 2.0 A/B audio CSP, Takes panel, rich diff & live resources."""
    from . import session_console

    wav = tmp / "ab.wav"
    with wave.open(str(wav), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(22050)
        wf.writeframes(struct.pack("<100h", *([0] * 100)))
    try:
        ab = session_console.record_ab_audio(wav, wav, label="EQ2 Pass", before_lufs=-14.0, after_lufs=-11.5)
        _check(ab is not None and ab["before_uri"].startswith("data:audio/wav;base64,"), f"ab audio failed: {ab}")
        html = session_console.build_console_html({
            "ab_audio": ab,
            "takes": [{"take_id": "t1", "label": "Take 1", "kind": "compose", "status": "pending"}],
            "jobs": [{"job_id": "j1", "kind": "stems", "label": "Stems", "status": "running", "progress": 0.5}],
        })
        _check("media-src data: blob:" in html and "default-src 'none'" in html, "console v2 CSP missing")
        _check("A / B" in html or "ab-audio" in html or "ab_audio" in html, "A/B UI missing")
        return {"html_bytes": len(html), "ab_recorded": True}
    finally:
        session_console.clear_telemetry()


def t_v11_setup_and_audio_bundle(tmp: Path) -> dict[str, Any]:
    """setup_service capability/check report & opt-in mcpb-audio bundle integrity."""
    from . import setup_service

    cap = setup_service.capability_report()
    _check("server_version" in cap and "audio_extra" in cap and "capture_backends" in cap, f"cap keys: {cap}")
    chk = setup_service.setup_check()
    _check("checks" in chk and "issues" in chk and isinstance(chk["issues"], list), f"check keys: {chk}")
    root = Path(__file__).resolve().parents[2]
    audio_manifest = root / "mcpb-audio" / "manifest.json"
    audio_pyproj = root / "mcpb-audio" / "pyproject.toml"
    if audio_manifest.is_file() and audio_pyproj.is_file():
        data = json.loads(audio_manifest.read_text(encoding="utf-8"))
        _check(data["name"] == "flmcp-audio" and data["version"] == __version__, f"audio manifest: {data}")
        _check(f"flmcp-studio[audio]=={__version__}" in audio_pyproj.read_text(encoding="utf-8"), "audio pin mismatch")
    return {"issues": len(chk["issues"]), "audio_extra_ok": cap["audio_extra"].get("ok")}


def t_v11_style_dna_and_prompts(tmp: Path) -> dict[str, Any]:
    """Auto-populated project memory, Style DNA FLP mining, and 12 MCP prompts + completions."""
    from . import flp_builder, project_memory, prompts

    sample_flp = tmp / "dna_track.flp"
    flp_builder.build_flp(
        output_path=sample_flp,
        tempo=142.0,
        channels=[{"name": "808 Bass", "kind": "generator", "plugin": "3x Osc", "mixer_track": 2}],
        dry_run=False,
    )
    mem, changed = project_memory.auto_populate_memory(
        project_memory.default_memory(),
        snapshot={"tempo": 142.0, "channels": [{"index": 0, "name": "808 Bass", "fx_track": 2}]},
    )
    _check(changed and mem["musical_context"]["bpm"] == 142.0, f"auto_populate failed: {mem}")
    dna = project_memory.mine_style_dna([sample_flp])
    _check(dna["ok"] and dna["files_parsed"] == 1 and dna["bpm"]["median"] == 142.0, f"dna failed: {dna}")
    comp = prompts.complete_prompt_argument("vocal_production", "style", "mod")
    _check("modern_pop" in comp.values, f"prompt completion failed: {comp}")
    return {"dna_median_bpm": dna["bpm"]["median"], "completion": comp.values}


# --------------------------------------------------------------------------- registry & runner


def _task(id: str, category: str, title: str, fn: Callable[[Path], dict[str, Any]]) -> BenchmarkTask:
    return BenchmarkTask(id=id, category=category, title=title, run=fn)


BENCHMARK_TASKS: tuple[BenchmarkTask, ...] = (
    _task("discovery.compact_budget", "discovery", "Compact default ≤15 tools with ≥85% schema reduction", t_discovery_compact_budget),
    _task("discovery.router_dispatch", "discovery", "fl_compose router dispatches analyze_musical_context", t_discovery_router_dispatch),
    _task("discovery.search_tools", "discovery", "fl_search_tools returns router and router_action", t_discovery_search_tools),
    _task("discovery.enable_atomic", "discovery", "fl_enable_toolsets rejects invalid targets atomically", t_discovery_enable_atomic),
    _task("discovery.bulk_redos", "discovery", "mixer_bulk ReDoS preflight on flat and compact paths", t_discovery_bulk_redos),
    _task("composition.key_chords", "composition", "Key and chord inference: Am | F | C | G", t_comp_key_chords),
    _task("composition.bass_locked", "composition", "Kick-locked 808 bass on chord roots with slides", t_comp_bass_locked),
    _task("composition.countermelody", "composition", "Countermelody fills the lead's gaps", t_comp_countermelody),
    _task("composition.drum_variation", "composition", "Drum variation adds a bar-4 fill and hat rolls", t_comp_drum_variation),
    _task("composition.transfer_groove", "composition", "Groove transfer keeps ticks, beats, mutes, pan and release", t_comp_transfer_groove),
    _task("flp_compiler.roundtrip", "flp_compiler", "Standalone .flp round-trips with 0 warnings", t_flp_roundtrip),
    _task("flp_compiler.binary_invariants", "flp_compiler", "FL 24–26 binary invariants (song mode, 18 inserts, 70 B tracks, clip offsets)", t_flp_binary_invariants),
    _task("flp_compiler.arrange_cow", "flp_compiler", "Copy-on-write arrange_flp adds clips and markers", t_flp_arrange_cow),
    _task("flp_compiler.audit", "flp_compiler", "audit_flp expands macros and finds missing Windows/POSIX assets", t_flp_audit),
    _task("flp_compiler.diff", "flp_compiler", "diff_flp reports added channels, notes, clips and markers", t_flp_diff),
    _task("stems_remix.dsp_separation", "stems_remix", "DSP 4-stem separation: 24-bit WAVs, energy conserved", t_stems_dsp_separation),
    _task("stems_remix.short_clips", "stems_remix", "Clips under 2048 samples separate with exact length", t_stems_short_clips),
    _task("stems_remix.reject_nonfinite", "stems_remix", "NaN/Inf audio is rejected", t_stems_reject_nonfinite),
    _task("stems_remix.remix_lanes", "stems_remix", "remix_audio_to_flp: stems on lanes 1–4, 808/Drums on 5–6", t_stems_remix_lanes),
    _task("stems_remix.compact_router", "stems_remix", "fl_audio router runs separate_stems and remix_to_flp", t_stems_compact_router),
    _task("mixing_audio.loudness_report", "mixing_audio", "BS.1770 loudness report on synthetic audio", t_mix_loudness_report),
    _task("mixing_audio.master_iteration", "mixing_audio", "plan_master_iteration converges monotonically to the profile", t_mix_master_iteration),
    _task("mixing_audio.true_peak_rollback", "mixing_audio", "True-peak overshoot lowers gain and rolls back", t_mix_true_peak_rollback),
    _task("mixing_audio.unmask_carve", "mixing_audio", "Masking clash yields a targeted EQ carve", t_mix_unmask_carve),
    _task("mixing_audio.stereo_sign", "mixing_audio", "Stereo separation sign: -1 widest, +1 merged mono", t_mix_stereo_sign),
    _task("sound_design.classifier", "sound_design", "24-control classifier maps synth parameters", t_sd_classifier),
    _task("sound_design.shape_sound", "sound_design", "plan_shape_sound: dark_reese and bright_pluck", t_sd_shape_sound),
    _task("sound_design.snapshot_roundtrip", "sound_design", "Patch snapshot save → list → load", t_sd_snapshot_roundtrip),
    _task("sound_design.mutate_locks", "sound_design", "Seeded mutation honours level/pitch locks", t_sd_mutate_locks),
    _task("sound_design.morph", "sound_design", "Patch morph interpolates and rejects cross-plugin", t_sd_morph),
    _task("sample_library.incremental", "sample_library", "Incremental index skips unchanged, detects modified", t_lib_incremental),
    _task("sample_library.key_bpm", "sample_library", "F# ≡ Gb and half/double-time BPM search", t_lib_key_bpm),
    _task("sample_library.similarity", "sample_library", "similar_to cosine ranking", t_lib_similarity),
    _task("sample_library.fade_in_pitch", "sample_library", "Peak-centred pitch on a long fade-in", t_lib_fade_in_pitch),
    _task("sample_library.ogg_in_wav", "sample_library", "Ogg-in-WAV RIFF walker", t_lib_ogg_in_wav),
    _task("reliability.action_journal", "reliability", "ActionJournal rollback strategies", t_rel_journal),
    _task("reliability.mac_reg_xml", "reliability", "macOS reg.xml controller assignment is safe", t_rel_mac_reg),
    _task("reliability.resolve_preset", "reliability", "Preset/mixer roots stay separate; factory DBs merge", t_rel_resolve_preset),
    _task("reliability.release_versions", "reliability", "Release version metadata is consistent", t_rel_versions),
    _task("reliability.lazy_imports", "reliability", "No heavy imports at server startup", t_rel_lazy_imports),
    _task("v1_compiler.patch_mine_index_search", "v1_compiler", "Patch Mine indexes .fst presets, searches, grafts into an .flp", t_v1_patch_mine),
    _task("v1_compiler.flp_tx_lifecycle", "v1_compiler", "FLP transaction: begin → queue → preview → commit → diff → rollback", t_v1_flp_tx),
    _task("v1_compiler.fsc_roundtrip", "v1_compiler", ".fsc score round-trips notes, flags and PPQ byte for byte", t_v1_fsc),
    _task("v1_compiler.ev234_automation", "v1_compiler", "Event 234 automation envelope encodes, decodes and embeds", t_v1_automation),
    _task("v1_compiler.win_loopback_contract", "v1_compiler", "Process-loopback ctypes layouts and activation blob", t_v1_loopback),
    _task("v1_production.oneshot_synth", "v1_production", "Synthesized 808/kick/snare/hat/riser: tuned, 24-bit, no clipping", t_v1_oneshots),
    _task("v1_production.drum_transcribe_swing", "v1_production", "Drum transcription finds hits and triplet swing", t_v1_drum_swing),
    _task("v1_production.ears_pro_eq2_png", "v1_production", "Ears Pro: 7-band EQ 2 + limiter plan, sections, spectrogram PNG", t_v1_ears_pro),
    _task("v1_production.project_memory_sidecar", "v1_production", "Project memory sidecar: locked roles, families, corrupt quarantine", t_v1_project_memory),
    _task("v1_production.persistent_journal_and_console", "v1_production", "Persistent journal guards + CSP-locked Session Console", t_v1_journal_console),
    _task("v11_binary.linked_automation", "v11_binary", "Linked ev 227/230 automation clips build, decode and diff", t_v11_linked_automation),
    _task("v11_binary.mixer_routing_graph", "v11_binary", "Offline ev 235/225 mixer buses, sidechains, cycle guard and diff", t_v11_mixer_routing_graph),
    _task("v11_binary.surgical_tx_and_diff", "v11_binary", "Surgical FLP tx ops (duplicate/transpose) and trustworthy musical diff", t_v11_surgical_tx_and_diff),
    _task("v11_binary.odd_meter_and_full_notes", "v11_binary", "Odd-meter 7/8 header and full 24-byte note fields round-trip", t_v11_odd_meter_and_full_notes),
    _task("v11_binary.multitrack_midi_to_flp", "v11_binary", "Multitrack SMF with tempo/meter compiles into FLP channels & lanes", t_v11_multitrack_midi_to_flp),
    _task("v11_studio.blueprint_song_arranger", "v11_studio", "Blueprint song arranger queues sections, fills and energy curve", t_v11_blueprint_song_arranger),
    _task("v11_studio.kit_builder_and_preview", "v11_studio", "One-click kit builder synthesizes kit, preview WAV, _media and tx", t_v11_kit_builder_and_preview),
    _task("v11_studio.takes_and_variations", "v11_studio", "Takes & variations: generate 3 takes, keep winner, log memory", t_v11_takes_and_variations),
    _task("v11_studio.vocal_engine_and_balance", "v11_studio", "Vocal sibilance detection, Pitcher chain plan and vocal-vs-beat balance", t_v11_vocal_engine_and_balance),
    _task("v11_studio.role_balance_and_eq2_width", "v11_studio", "Role-based mix balance, calibrated EQ2 width and signal quality guard", t_v11_role_balance_and_eq2_width),
    _task("v11_ux_platform.mcp_rich_media_envelope", "v11_ux_platform", "MCP 2.x rich media emits ImageContent, AudioContent & ResourceLink", t_v11_mcp_rich_media_envelope),
    _task("v11_ux_platform.background_jobs_cancel", "v11_ux_platform", "BackgroundJobManager progress, conflict lock and cancel hooks", t_v11_background_jobs_cancel),
    _task("v11_ux_platform.console_v2_and_resources", "v11_ux_platform", "Session Console 2.0 A/B audio CSP, takes panel and jobs strip", t_v11_console_v2_and_resources),
    _task("v11_ux_platform.setup_and_audio_bundle", "v11_ux_platform", "setup_service diagnostics and opt-in mcpb-audio bundle parity", t_v11_setup_and_audio_bundle),
    _task("v11_ux_platform.style_dna_and_prompts", "v11_ux_platform", "Auto-memory, Style DNA FLP mining and prompt argument completions", t_v11_style_dna_and_prompts),
)


def _run_one(task: BenchmarkTask) -> dict[str, Any]:
    start = time.perf_counter()
    details: dict[str, Any] = {}
    error: str | None = None
    passed = False
    with tempfile.TemporaryDirectory(prefix="flbench_", ignore_cleanup_errors=True) as raw_tmp:
        tmp = Path(raw_tmp).resolve()
        isolation = {k: None for k in _ISOLATED_ENV}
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
        })
        try:
            with _env(**isolation):
                details = task.run(tmp) or {}
            passed = True
        except Exception as exc:  # noqa: BLE001 - every failure becomes a result row
            error = f"{type(exc).__name__}: {exc}"
            log.debug("FLBench task %s failed", task.id, exc_info=True)
    return {
        "id": task.id,
        "category": task.category,
        "title": task.title,
        "passed": passed,
        "elapsed_ms": round((time.perf_counter() - start) * 1000.0, 1),
        "details": details,
        "error": error,
    }


def run_flbench(*, categories: list[str] | None = None, task_ids: list[str] | None = None) -> dict[str, Any]:
    """Run the selected FLBench tasks (all 50 by default) and return a scorecard."""
    if categories:
        unknown = sorted(set(categories) - set(CATEGORIES))
        if unknown:
            raise ValueError(f"Unknown categories {unknown}; choose from {list(CATEGORIES)}")
    if task_ids:
        known = {t.id for t in BENCHMARK_TASKS}
        unknown = sorted(set(task_ids) - known)
        if unknown:
            raise ValueError(f"Unknown task ids {unknown}")
    selected = [
        t for t in BENCHMARK_TASKS
        if (not categories or t.category in categories) and (not task_ids or t.id in task_ids)
    ]
    start = time.perf_counter()
    results = [_run_one(t) for t in selected]
    total_ms = round((time.perf_counter() - start) * 1000.0, 1)
    passed = sum(1 for r in results if r["passed"])
    by_category: dict[str, dict[str, Any]] = {}
    for cat in CATEGORIES:
        rows = [r for r in results if r["category"] == cat]
        if not rows:
            continue
        ok = sum(1 for r in rows if r["passed"])
        by_category[cat] = {
            "total": len(rows),
            "passed": ok,
            "failed": len(rows) - ok,
            "pass_rate": round(100.0 * ok / len(rows), 1),
            "elapsed_ms": round(sum(r["elapsed_ms"] for r in rows), 1),
        }
    total = len(results)
    return {
        "ok": total > 0 and passed == total,
        "version": __version__,
        "total": total,
        "passed": passed,
        "failed": total - passed,
        "pass_rate": round(100.0 * passed / total, 1) if total else 0.0,
        "total_ms": total_ms,
        "by_category": by_category,
        "results": results,
    }


def format_markdown_report(report: dict[str, Any]) -> str:
    """Render a README-ready Markdown scorecard for an FLBench report."""
    lines = [
        f"## FLBench — fLMCP {report.get('version', '?')}",
        "",
        f"**{report['passed']}/{report['total']} tasks passed ({report['pass_rate']:.1f}%)** "
        f"in {report['total_ms'] / 1000.0:.1f} s, offline, with no FL Studio running.",
        "",
        "| Category | Passed | Pass rate | Time |",
        "| --- | ---: | ---: | ---: |",
    ]
    for cat, row in report.get("by_category", {}).items():
        lines.append(
            f"| {CATEGORY_TITLES.get(cat, cat)} | {row['passed']}/{row['total']} | "
            f"{row['pass_rate']:.1f}% | {row['elapsed_ms'] / 1000.0:.2f} s |"
        )
    lines += ["", "| Task | Result | Time |", "| --- | :---: | ---: |"]
    for r in report.get("results", []):
        mark = "✅" if r["passed"] else "❌"
        title = str(r["title"]).replace("|", "\\|")
        lines.append(f"| `{r['id']}` — {title} | {mark} | {r['elapsed_ms']:.0f} ms |")
    failures = [r for r in report.get("results", []) if not r["passed"]]
    if failures:
        lines += ["", "### Failures", ""]
        for r in failures:
            err = str(r.get("error") or "").replace("\n", " ")
            lines.append(f"- `{r['id']}`: {err}")
    return "\n".join(lines) + "\n"


def strict_exit_code(report: dict[str, Any]) -> int:
    """`--strict` status: 1 when any task failed or the filters selected no task at all."""
    return 1 if report["failed"] > 0 or report["total"] == 0 else 0


def main(argv: list[str] | None = None) -> int:
    """`python -m fl_studio_mcp.flbench`: run FLBench in this process and print the report.

    `fl_run_benchmark` runs this in a child process, so the sandboxing below (environment
    overrides, patched module globals) never touches the live MCP server.
    """
    import argparse
    import sys

    parser = argparse.ArgumentParser(prog="python -m fl_studio_mcp.flbench", description="Run FLBench offline.")
    parser.add_argument("--category", action="append", help="Run only this category (repeatable).")
    parser.add_argument("--task", action="append", help="Run only this task id (repeatable).")
    out = parser.add_mutually_exclusive_group()
    out.add_argument("--json", action="store_true", help="Print the full JSON report.")
    out.add_argument("--markdown", action="store_true", help="Print a Markdown scorecard.")
    parser.add_argument("--strict", action="store_true", help="Exit 1 if any task fails or none ran.")
    args = parser.parse_args(argv)

    stdout = sys.stdout
    reconfigure = getattr(stdout, "reconfigure", None)
    if reconfigure is not None:  # Windows consoles default to cp1252, which lacks ✅/❌/≤
        reconfigure(encoding="utf-8", errors="replace")
    try:
        # Whatever a task prints goes to stderr: stdout carries only the report.
        with contextlib.redirect_stdout(sys.stderr):
            report = run_flbench(categories=args.category, task_ids=args.task)
    except ValueError as exc:
        sys.stderr.write(f"error: {exc}\n")
        return 2

    if args.json:
        stdout.write(json.dumps(report, default=str) + "\n")
    elif args.markdown:
        stdout.write(format_markdown_report(report))
    else:
        stdout.write(
            f"FLBench {report['version']}: {report['passed']}/{report['total']} passed "
            f"({report['pass_rate']:.1f}%) in {report['total_ms'] / 1000.0:.1f} s\n"
        )
    stdout.flush()
    return strict_exit_code(report) if args.strict else 0


__all__ = [
    "BENCHMARK_TASKS",
    "CATEGORIES",
    "BenchmarkFailure",
    "BenchmarkTask",
    "format_markdown_report",
    "main",
    "run_flbench",
    "strict_exit_code",
]


if __name__ == "__main__":
    raise SystemExit(main())
