"""FLBench categories 16-20: v2.0 Next-Gen Production Intelligence (25 tasks).

Categories:
16. ``v20_preview``     — Headless ``.flp`` preview rendering, automation, mutes, audit & compact dispatch
17. ``v20_convergence`` — Closed-loop sound design & multi-track mix convergence with strict rollback
18. ``v20_audio_ai``    — Crate Digger 2.0 40-D semantic IR, v1->v2 migration, bass/chord/groove MIR
19. ``v20_platform``    — FL 2026 Script Studio sandbox/sim, HTTP bearer auth & Session Console SSE
20. ``v20_ux_bench``    — Compact 15-tool UX budget, v2.0 discovery, path_guard, bench_suite & E2E critique

All heavy audio dependencies (``numpy``, ``scipy``, ``soundfile``) are imported lazily
inside task bodies so ``tests/test_lazy_imports.py`` stays green, and tasks write only
inside their isolated ``tmp`` directory.
"""

from __future__ import annotations

import asyncio
import json
import math
import sqlite3
import struct
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
import wave
from collections.abc import Callable
from pathlib import Path
from typing import Any

from ._common import (
    BenchmarkFailure,
    BenchmarkTask,
    _check,
    _env,
    _fl_container,
    _result_text,
    _run_mcp,
    _schema_chars,
    _task,
    _write_wav16,
)

V20_CATEGORIES: tuple[str, ...] = (
    "v20_preview",
    "v20_convergence",
    "v20_audio_ai",
    "v20_platform",
    "v20_ux_bench",
)

V20_CATEGORY_TITLES: dict[str, str] = {
    "v20_preview": "v2.0 Headless FLP Preview",
    "v20_convergence": "v2.0 Closed-Loop Sound & Mix Convergence",
    "v20_audio_ai": "v2.0 Neural Audio Intelligence",
    "v20_platform": "v2.0 Script Studio, HTTP Auth & Console SSE",
    "v20_ux_bench": "v2.0 Benchmark Suite & Compact UX Budget",
}


# ---------------------------------------------------------------------------
# Internal pure-stdlib / lazy helpers
# ---------------------------------------------------------------------------


def _pack_ev224_note(
    *,
    tick: int = 0,
    flags: int = 0x4000,
    channel: int = 0,
    length: int = 96,
    midi: int = 60,
    vel: int = 100,
    pan: int = 64,
    fine: int = 120,
    release: int = 64,
    color: int = 0,
    modx: int = 128,
    mody: int = 128,
) -> bytes:
    return struct.pack(
        "<IHHIHHBBBBBBBB",
        tick, flags, channel, length, midi, 0, fine, 0, release, color, pan, vel, modx, mody,
    )


def _pack_ev233_clip(
    *,
    start: int = 0,
    item: int = 20481,
    length: int = 384,
    track: int = 1,
    max_tracks: int = 500,
    clip_flags: int = 0x0040,
    stride: int = 80,
) -> bytes:
    buf = bytearray(stride)
    reverse = max_tracks - track
    struct.pack_into("<IHHIH", buf, 0, start, 20480, item, length, reverse)
    struct.pack_into("<H", buf, 18, clip_flags)
    struct.pack_into("<II", buf, 24, 0xFFFFFFFF, 0xFFFFFFFF)
    return bytes(buf)


def _write_stereo_wav16(path: Path, left: Any, right: Any, sr: int = 22050) -> Path:
    import numpy as np

    path.parent.mkdir(parents=True, exist_ok=True)
    stereo = np.clip(np.stack([left, right], axis=1), -1.0, 1.0)
    interleaved = np.round(stereo * 32767.0).astype("<i2")
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(2)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(interleaved.tobytes())
    return path


def _http_req(
    url: str,
    *,
    method: str = "GET",
    headers: dict[str, str] | None = None,
    body: bytes | None = None,
) -> tuple[int, dict[str, str], bytes]:
    req = urllib.request.Request(url, data=body, headers=headers or {}, method=method)
    try:
        with urllib.request.urlopen(req, timeout=5.0) as resp:
            return resp.status, {k.lower(): v for k, v in resp.headers.items()}, resp.read()
    except urllib.error.HTTPError as exc:
        return exc.code, {k.lower(): v for k, v in exc.headers.items()}, exc.read()


def _make_console_state(project_path: str | None, bpm: float = 128.0) -> dict[str, Any]:
    from .. import session_console

    name = Path(project_path).stem if project_path else "Default"
    return {
        "ok": True,
        "resource_uri": session_console.CONSOLE_RESOURCE_URI,
        "mode": "flat",
        "project": {"name": name, "path": project_path, "bpm": bpm},
        "bridge": {"connected": True, "status": "online"},
        "transport": {"playing": True, "recording": False, "bpm": bpm, "bar": 2.0},
        "meters": {"lufs_integrated": -11.0, "true_peak_db": -1.2, "correlation": 0.85, "peak_l": -2.0, "peak_r": -2.1},
        "versions": [],
        "journal": [],
        "takes": [],
        "jobs": [],
        "tools": dict(session_console.ALL_DEFAULT_TOOLS),
        "tool_actions": {},
    }


def _synth_swung_drums_wav(path: Path, *, bpm: float = 120.0, swing_frac: float = 0.25, sr: int = 22050) -> Path:
    bar_sec = 4.0 * 60.0 / bpm
    step_sec = bar_sec / 16.0
    total_sec = 2.0 * bar_sec
    n = int(sr * total_sec)
    mono = [0.0] * n
    hit_len = int(0.025 * sr)
    for step in range(32):
        t_hit = step * step_sec + (swing_frac * step_sec if step % 2 == 1 else 0.0)
        start = int(round(t_hit * sr))
        amp = 0.9 if step % 4 == 0 else 0.65
        freq = 1800.0 if step % 2 else 140.0
        for j in range(hit_len):
            idx = start + j
            if idx >= n:
                break
            decay = math.exp(-j / (0.004 * sr))
            sig = amp * decay * math.sin(2.0 * math.pi * freq * (j / sr))
            mono[idx] = max(-1.0, min(1.0, mono[idx] + sig))
    return _write_wav16(path, mono, sr=sr)


# ===========================================================================
# Category 16: v20_preview — v2.0 Headless FLP Preview
# ===========================================================================


def t_v20_preview_beat_render_speed_and_fidelity(tmp: Path) -> dict[str, Any]:
    """8-bar sampler+synth beat compiles and renders headlessly in < 2000 ms with finite LUFS & valid PCM WAV."""
    import numpy as np
    import soundfile as sf

    from .. import audio_synth, flp_builder, flp_preview
    from ..bench_suite import _compute_chroma_12, _detect_onsets_sec, _onset_f1

    kick_wav = tmp / "kick.wav"
    snare_wav = tmp / "snare.wav"
    audio_synth.synthesize_kick(kick_wav, style="trap", overwrite=True)
    audio_synth.synthesize_snare(snare_wav, style="trap", overwrite=True)

    notes_drums: list[dict[str, Any]] = []
    notes_mel: list[dict[str, Any]] = []
    for b in range(2):
        notes_drums.append({"channel": 0, "midi": 60, "time_bars": float(b), "duration_bars": 0.125, "velocity": 0.95})
        notes_drums.append({"channel": 0, "midi": 60, "time_bars": b + 0.5, "duration_bars": 0.125, "velocity": 0.90})
        notes_drums.append({"channel": 1, "midi": 60, "time_bars": b + 0.25, "duration_bars": 0.125, "velocity": 0.85})
        notes_drums.append({"channel": 1, "midi": 60, "time_bars": b + 0.75, "duration_bars": 0.125, "velocity": 0.85})
        for step_idx, midi in enumerate((60, 63, 67, 70)):
            notes_mel.append({
                "channel": 2,
                "midi": midi,
                "time_bars": b + step_idx * 0.25,
                "duration_bars": 0.22,
                "velocity": 0.80,
            })

    beat_flp = tmp / "beat_8bar.flp"
    flp_builder.build_flp(
        beat_flp,
        tempo=120.0,
        title="FLBench 8-Bar Beat",
        channels=[
            {"name": "Kick", "kind": "sampler", "sample_path": str(kick_wav), "mixer_track": 1},
            {"name": "Snare", "kind": "sampler", "sample_path": str(snare_wav), "mixer_track": 2},
            {"name": "Lead", "kind": "generator", "plugin": "Sytrus", "mixer_track": 3},
        ],
        patterns=[
            {"index": 1, "name": "Drums", "notes": notes_drums},
            {"index": 2, "name": "Lead", "notes": notes_mel},
        ],
        placements=[
            {"pattern": 1, "track": 1, "start_bar": 1.0, "length_bars": 2.0},
            {"pattern": 1, "track": 1, "start_bar": 3.0, "length_bars": 2.0},
            {"pattern": 1, "track": 1, "start_bar": 5.0, "length_bars": 2.0},
            {"pattern": 1, "track": 1, "start_bar": 7.0, "length_bars": 2.0},
            {"pattern": 2, "track": 2, "start_bar": 1.0, "length_bars": 2.0},
            {"pattern": 2, "track": 2, "start_bar": 3.0, "length_bars": 2.0},
            {"pattern": 2, "track": 2, "start_bar": 5.0, "length_bars": 2.0},
            {"pattern": 2, "track": 2, "start_bar": 7.0, "length_bars": 2.0},
        ],
        auto_graft_factory=False,
        overwrite=True,
        dry_run=False,
    )

    out_wav = tmp / "beat_8bar_preview.wav"
    t0 = time.perf_counter()
    res = flp_preview.render_flp_preview(beat_flp, output_path=out_wav, max_seconds=20.0)
    wall_ms = (time.perf_counter() - t0) * 1000.0

    _check(res.get("ok") is True, f"render_flp_preview failed: {res}")
    _check(wall_ms < 2000.0 and float(res.get("render_ms", 9999.0)) < 2000.0,
           f"8-bar preview exceeded 2000 ms budget: wall={wall_ms:.1f} ms render_ms={res.get('render_ms')}")
    audit = res.get("audit") or {}
    _check(audit.get("silent") is False, f"8-bar preview rendered silent: {audit}")
    lufs = audit.get("integrated_lufs")
    _check(isinstance(lufs, (int, float)) and math.isfinite(float(lufs)), f"non-finite LUFS: {lufs!r}")
    _check(out_wav.is_file(), f"preview WAV not created at {out_wav}")

    with wave.open(str(out_wav), "rb") as wf:
        nchannels = wf.getnchannels()
        sampwidth = wf.getsampwidth()
        framerate = wf.getframerate()
        nframes = wf.getnframes()
    _check(nchannels == 2 and sampwidth == 2 and nframes > 0,
           f"invalid PCM WAV params: ch={nchannels}, sw={sampwidth}, frames={nframes}")

    stereo, sr = sf.read(str(out_wav), dtype="float32", always_2d=True)
    clip_4bar = stereo[: min(stereo.shape[0], int(sr * 8.0))].mean(axis=1)
    onset_f1 = _onset_f1([i * 0.5 for i in range(16)], _detect_onsets_sec(clip_4bar, int(sr)), tol_sec=0.045)
    est_chroma = _compute_chroma_12(clip_4bar, int(sr))
    ref_chroma = np.zeros(12, dtype=np.float64)
    for pc in (0, 3, 7, 10):
        ref_chroma[pc] = 1.0
    ref_chroma /= np.linalg.norm(ref_chroma)
    chroma_cos = float(np.dot(est_chroma, ref_chroma))
    _check(onset_f1 >= 0.90, f"onset F1 too low: {onset_f1}")
    _check(chroma_cos >= 0.85, f"chroma cosine too low: {chroma_cos:.3f}")

    return {
        "wall_ms": round(wall_ms, 1),
        "render_ms": res.get("render_ms"),
        "integrated_lufs": lufs,
        "onset_f1": onset_f1,
        "chroma_cosine": round(chroma_cos, 4),
        "wav_frames": nframes,
        "sample_rate": framerate,
    }


def t_v20_preview_automation_volume_sweep(tmp: Path) -> dict[str, Any]:
    """Linked ev 227/230 mixer volume automation (0.85 -> 0.0) drops bar 2 RMS by >= 15 dB."""
    import numpy as np
    import soundfile as sf

    from .. import flp_builder, flp_preview

    sr = 22050
    auto_flp = tmp / "auto_vol_sweep.flp"
    flp_builder.build_flp(
        auto_flp,
        tempo=120.0,
        title="Auto Vol Sweep",
        channels=[
            {"name": "Tone", "kind": "generator", "plugin": "3x Osc", "mixer_track": 1},
            {
                "name": "Track 1 Vol",
                "kind": "automation_clip",
                "target": {"kind": "mixer_volume", "track": 1},
                "points": [
                    {"bar": 0.0, "value": 0.85, "tension": 0.0},
                    {"bar": 1.0, "value": 0.85, "tension": 0.0},
                    {"bar": 1.05, "value": 0.0, "tension": 0.0},
                    {"bar": 2.0, "value": 0.0, "tension": 0.0},
                ],
            },
        ],
        patterns=[{
            "index": 1,
            "name": "Hold",
            "notes": [{"channel": 0, "midi": 60, "time_bars": 0.0, "duration_bars": 2.0, "velocity": 0.9}],
        }],
        placements=[
            {"pattern": 1, "track": 1, "start_bar": 1.0, "length_bars": 2.0},
            {"channel": 1, "track": 2, "start_bar": 1.0, "length_bars": 2.0},
        ],
        auto_graft_factory=False,
        overwrite=True,
        dry_run=False,
    )

    graph = flp_preview.inspect_flp_render_graph(auto_flp)
    links = graph.get("automation_links") or []
    _check(len(links) == 1 and links[0].get("kind") == "mixer_volume", f"linked automation missing: {links}")

    out_wav = tmp / "auto_vol_sweep.wav"
    res = flp_preview.render_flp_preview(auto_flp, output_path=out_wav, sample_rate=sr, max_seconds=6.0)
    _check(res.get("ok") is True and res.get("automation_lanes_active", 0) >= 1, f"auto render failed: {res}")

    data, actual_sr = sf.read(str(out_wav), dtype="float32", always_2d=True)
    mono = data.mean(axis=1)
    bar_len = int(actual_sr * 2.0)  # 1 bar @ 120 BPM = 2.0 s
    bar1 = mono[int(actual_sr * 0.2) : min(mono.size, bar_len - int(actual_sr * 0.2))]
    bar2 = mono[min(mono.size, bar_len + int(actual_sr * 0.3)) : min(mono.size, 2 * bar_len - int(actual_sr * 0.2))]
    rms1 = math.sqrt(float(np.mean(bar1 ** 2)) + 1e-12)
    rms2 = math.sqrt(float(np.mean(bar2 ** 2)) + 1e-12)
    delta_db = 20.0 * math.log10(rms1 / max(rms2, 1e-6))
    _check(delta_db >= 15.0, f"expected bar 1 RMS >= bar 2 RMS + 15 dB, got {delta_db:.2f} dB")

    return {"delta_db": round(delta_db, 2), "rms_bar1": round(rms1, 4), "rms_bar2": round(rms2, 6)}


def t_v20_preview_muted_clip_and_track_honored(tmp: Path) -> dict[str, Any]:
    """Muted playlist clips (0x2000) and muted mixer tracks (ev 236 flags & 0x08 == 0) render silent."""
    from .. import flp_preview, flp_writer

    enc = flp_writer._encode_event
    base_header = b"".join([
        enc(199, b"25.1.0\0"),
        enc(156, 120000),
        enc(64, 0),
        enc(21, 2),
        enc(203, "Lead\0".encode("utf-16le")),
        enc(22, 1),
        enc(65, 1),
        enc(224, _pack_ev224_note(tick=0, channel=0, length=192, midi=60, vel=110)),
    ])

    # Control: unmuted clip + unmuted track renders audio cleanly.
    active_flp = tmp / "active.flp"
    active_flp.write_bytes(_fl_container(
        base_header
        + enc(99, 0)
        + enc(233, _pack_ev233_clip(start=0, item=20481, length=384, track=1, clip_flags=0x0040))
        + enc(236, struct.pack("<III", 0, 0x0C, 0))
        + enc(236, struct.pack("<III", 0, 0x4C, 0))
        + enc(235, b"\x01"),
        channel_count=1,
    ))
    r_active = flp_preview.render_flp_preview(active_flp, output_path=tmp / "active.wav", max_seconds=2.0)
    _check(r_active["ok"] and r_active["audit"]["silent"] is False, f"unmuted control silent: {r_active}")

    # 1. Muted ev 233 clip (bit 0x2000 set).
    muted_clip_flp = tmp / "muted_clip.flp"
    muted_clip_flp.write_bytes(_fl_container(
        base_header
        + enc(99, 0)
        + enc(233, _pack_ev233_clip(start=0, item=20481, length=384, track=1, clip_flags=0x2040)),
        channel_count=1,
    ))
    g_mc = flp_preview.inspect_flp_render_graph(muted_clip_flp)
    _check(g_mc["placements"][0]["muted"] is True, f"muted clip not flagged in graph: {g_mc['placements']}")
    r_mc = flp_preview.render_flp_preview(muted_clip_flp, output_path=tmp / "muted_clip.wav", max_seconds=2.0)
    _check(r_mc["notes_rendered"] == 0 and r_mc["audit"]["silent"] is True, f"muted clip rendered audio: {r_mc}")

    # 2. Muted ev 236 mixer track (FL64/OsxFL verified: bit 0x08 == 0 is track mute; 0x04 is FX enable -> 0x44).
    muted_mixer_flp = tmp / "muted_mixer.flp"
    muted_mixer_flp.write_bytes(_fl_container(
        base_header
        + enc(99, 0)
        + enc(233, _pack_ev233_clip(start=0, item=20481, length=384, track=1, clip_flags=0x0040))
        + enc(236, struct.pack("<III", 0, 0x0C, 0))
        + enc(236, struct.pack("<III", 0, 0x44, 0))
        + enc(235, b"\x01"),
        channel_count=1,
    ))
    g_mm = flp_preview.inspect_flp_render_graph(muted_mixer_flp)
    _check(g_mm["mixer_tracks"][1]["muted"] is True, f"muted mixer track not flagged: {g_mm['mixer_tracks']}")
    r_mm = flp_preview.render_flp_preview(muted_mixer_flp, output_path=tmp / "muted_mixer.wav", max_seconds=2.0)
    _check(r_mm["audit"]["track_rms_dbfs"]["1"] <= -85.0 and r_mm["audit"]["silent"] is True,
           f"muted mixer track rendered audio: {r_mm['audit']}")

    # 3. FX-bypassed but enabled ev 236 mixer track (0x48: bit 0x08 set, bit 0x04 clear) stays unmuted.
    fx_bypass_flp = tmp / "fx_bypass_mixer.flp"
    fx_bypass_flp.write_bytes(_fl_container(
        base_header
        + enc(99, 0)
        + enc(233, _pack_ev233_clip(start=0, item=20481, length=384, track=1, clip_flags=0x0040))
        + enc(236, struct.pack("<III", 0, 0x0C, 0))
        + enc(236, struct.pack("<III", 0, 0x48, 0))
        + enc(235, b"\x01"),
        channel_count=1,
    ))
    g_fx = flp_preview.inspect_flp_render_graph(fx_bypass_flp)
    _check(g_fx["mixer_tracks"][1]["muted"] is False, f"fx-bypassed track wrongly flagged muted: {g_fx['mixer_tracks']}")

    return {
        "control_silent": r_active["audit"]["silent"],
        "muted_clip_silent": r_mc["audit"]["silent"],
        "muted_mixer_silent": r_mm["audit"]["silent"],
        "muted_track1_rms_dbfs": r_mm["audit"]["track_rms_dbfs"]["1"],
    }


def t_v20_preview_broken_flp_audit_catches(tmp: Path) -> dict[str, Any]:
    """Missing-sample and empty-pattern .flp files are caught in preview audit (silent/missing_samples/warnings)."""
    from .. import flp_builder, flp_preview

    # 1. Missing sampler audio file.
    missing_flp = tmp / "broken_missing_sample.flp"
    flp_builder.build_flp(
        missing_flp,
        tempo=120.0,
        channels=[{"name": "GhostKick", "kind": "sampler", "sample_path": str(tmp / "missing_kick.wav"), "mixer_track": 1}],
        patterns=[{"index": 1, "name": "Hit", "notes": [{"channel": 0, "midi": 60, "time_bars": 0.0, "duration_bars": 0.5}]}],
        placements=[{"pattern": 1, "track": 1, "start_bar": 1.0, "length_bars": 1.0}],
        auto_graft_factory=False,
        overwrite=True,
        dry_run=False,
    )
    r_miss = flp_preview.render_flp_preview(missing_flp, output_path=tmp / "miss.wav", max_seconds=3.0)
    audit_miss = r_miss.get("audit") or {}
    _check(audit_miss.get("silent") is True, f"missing-sample FLP not flagged silent: {audit_miss}")
    _check(len(audit_miss.get("missing_samples") or []) == 1, f"missing_samples not reported: {audit_miss}")

    # 2. Empty pattern & zero placements.
    empty_flp = tmp / "broken_empty.flp"
    flp_builder.build_flp(
        empty_flp,
        tempo=120.0,
        channels=[{"name": "IdleSynth", "kind": "generator", "plugin": "3x Osc", "mixer_track": 1}],
        patterns=[{"index": 1, "name": "Empty", "notes": []}],
        placements=[],
        auto_graft_factory=False,
        overwrite=True,
        dry_run=False,
    )
    r_empty = flp_preview.render_flp_preview(empty_flp, output_path=tmp / "empty.wav", max_seconds=3.0)
    audit_empty = r_empty.get("audit") or {}
    warnings_empty = audit_empty.get("warnings") or r_empty.get("warnings") or []
    _check(audit_empty.get("silent") is True, f"empty FLP not flagged silent: {audit_empty}")
    _check(bool(warnings_empty) and "no_playlist_placements" in warnings_empty,
           f"empty FLP warnings missing no_playlist_placements: {warnings_empty}")

    return {
        "missing_samples_count": len(audit_miss["missing_samples"]),
        "missing_silent": audit_miss["silent"],
        "empty_silent": audit_empty["silent"],
        "empty_warnings": warnings_empty,
    }


def t_v20_preview_compact_fl_flp_preview_dispatch(tmp: Path) -> dict[str, Any]:
    """fl_flp(action='flp_preview') dispatches via build_app() returning ok=True, audit, WAV path & inline media."""
    from mcp.types import AudioContent, ResourceLink

    from .. import flp_builder

    flp = tmp / "compact_preview.flp"
    out_wav = tmp / "compact_preview.wav"
    flp_builder.build_flp(
        flp,
        tempo=128.0,
        title="Compact Preview",
        channels=[{"name": "Lead", "kind": "generator", "plugin": "3x Osc", "mixer_track": 1}],
        patterns=[{
            "index": 1,
            "name": "Phrase",
            "notes": [
                {"channel": 0, "midi": 60, "start_bar": 0.0, "length_bars": 0.5, "velocity": 0.85},
                {"channel": 0, "midi": 64, "start_bar": 0.5, "length_bars": 0.5, "velocity": 0.85},
                {"channel": 0, "midi": 67, "start_bar": 1.0, "length_bars": 0.5, "velocity": 0.90},
            ],
        }],
        placements=[{"pattern": 1, "track": 1, "start_bar": 1.0, "length_bars": 2.0}],
        auto_graft_factory=False,
        overwrite=True,
        dry_run=False,
    )

    async def exercise(client: Any) -> dict[str, Any]:
        res = await client.call_tool(
            "fl_flp",
            {
                "action": "flp_preview",
                "args": {
                    "path": str(flp),
                    "output_path": str(out_wav),
                    "max_seconds": 3.0,
                    "include_media": True,
                },
            },
        )
        _check(not res.is_error, f"fl_flp(flp_preview) errored: {_result_text(res)}")
        data = res.structured_content or {}
        _check(data.get("ok") is True, f"fl_flp(flp_preview) ok!=True: {data}")
        _check(Path(data["output_path"]).is_file(), f"WAV missing at {data.get('output_path')}")
        _check((data.get("audit") or {}).get("silent") is False, f"preview audit silent: {data.get('audit')}")
        has_audio = any(isinstance(b, AudioContent) for b in res.content)
        has_link = any(isinstance(b, ResourceLink) for b in res.content)
        _check(has_audio and has_link, f"inline media missing (audio={has_audio}, link={has_link})")
        return {
            "output_path": Path(data["output_path"]).name,
            "notes_rendered": data.get("notes_rendered"),
            "has_audio_content": has_audio,
            "has_resource_link": has_link,
        }

    return _run_mcp("compact", exercise)


# ===========================================================================
# Category 17: v20_convergence — v2.0 Closed-Loop Sound & Mix Convergence
# ===========================================================================


def t_v20_convergence_synth_archetype_convergence(tmp: Path) -> dict[str, Any]:
    """Closed-loop sound design converges mismatched SimulatedSynthEngine toward plucky_lead (>= 60% reduction)."""
    from .. import closed_loop_sound as cls

    start = {
        "filter_cutoff": 0.12,
        "filter_resonance": 0.05,
        "amp_attack": 0.72,
        "amp_decay": 0.85,
        "amp_sustain": 0.92,
        "sub_level": 0.70,
        "drive": 0.05,
        "stereo_width": 0.15,
    }
    eng = cls.SimulatedSynthEngine(start)
    res = cls.converge_sound_design(
        controls=eng.controls_map(),
        target=cls.resolve_sound_target(intent="plucky_lead"),
        apply_fn=eng.apply,
        audition_fn=eng.audition,
        max_iterations=8,
    )
    _check(res.get("ok") is True, f"converge_sound_design failed: {res}")
    _check(res["final_distance"] <= res["baseline_distance"],
           f"timbral regression: baseline={res['baseline_distance']} final={res['final_distance']}")
    _check(res["reduction_pct"] >= 60.0, f"expected >= 60% error reduction, got {res['reduction_pct']}%")
    live_score = cls.score_timbral_distance(eng.measure_clean_features(), cls.SOUND_TARGET_PROFILES["plucky_lead"])
    _check(abs(live_score["distance"] - res["final_distance"]) < 1e-4,
           f"live synth state diverged from reported final_distance: {live_score} vs {res['final_distance']}")

    return {
        "baseline_distance": res["baseline_distance"],
        "final_distance": res["final_distance"],
        "reduction_pct": res["reduction_pct"],
        "iterations_used": res["iterations_used"],
    }


def t_v20_convergence_inverted_knob_adaptation_and_rollback(tmp: Path) -> dict[str, Any]:
    """Inverted synth knobs adapt cleanly AND mid-loop audition exception rolls back with zero corruption."""
    from .. import closed_loop_sound as cls

    start = {
        "filter_cutoff": 0.12,
        "filter_resonance": 0.05,
        "amp_attack": 0.72,
        "amp_decay": 0.85,
        "amp_sustain": 0.92,
        "sub_level": 0.70,
        "drive": 0.05,
        "stereo_width": 0.15,
    }

    # 1. Unknown inverted controls still converge cleanly.
    eng_inv = cls.SimulatedSynthEngine(start, inverted_controls={"filter_cutoff", "amp_attack"})
    res_inv = cls.converge_sound_design(
        controls=eng_inv.controls_map(),
        target=cls.SOUND_TARGET_PROFILES["plucky_lead"],
        apply_fn=eng_inv.apply,
        audition_fn=eng_inv.audition,
        max_iterations=8,
    )
    _check(res_inv["ok"] is True and res_inv["reduction_pct"] >= 60.0, f"inverted synth failed to converge: {res_inv}")

    # 2. Forced audition exception on iter 1 -> strict rollback to exact baseline snapshot!
    eng_fail1 = cls.SimulatedSynthEngine(start, inverted_controls={"filter_cutoff"})
    snap0 = eng_fail1.snapshot()
    calls1 = {"n": 0}

    def _boom_iter1() -> dict[str, Any]:
        calls1["n"] += 1
        if calls1["n"] == 1:
            return eng_fail1.audition()
        raise RuntimeError("mid-loop audio disconnect")

    res_fail1 = cls.converge_sound_design(
        controls=eng_fail1.controls_map(),
        target=cls.SOUND_TARGET_PROFILES["plucky_lead"],
        apply_fn=eng_fail1.apply,
        audition_fn=_boom_iter1,
        max_iterations=4,
    )
    _check(res_fail1["ok"] is False and res_fail1["rolled_back_to_best"] is True, f"iter1 rollback failed: {res_fail1}")
    _check(res_fail1["best_iteration"] == 0, f"expected best_iteration=0, got {res_fail1['best_iteration']}")
    _check(eng_fail1.snapshot() == snap0, f"parameter corruption after rollback: {eng_fail1.snapshot()} != {snap0}")

    # 3. Forced audition exception on iter 2 after iter 1 improved -> rolls back to exact iter 1 snapshot!
    eng_fail2 = cls.SimulatedSynthEngine(start)
    iter1_snap: dict[str, float] = {}
    calls2 = {"n": 0}

    def _boom_iter2() -> dict[str, Any]:
        calls2["n"] += 1
        if calls2["n"] == 2:
            out = eng_fail2.audition()
            iter1_snap.update(eng_fail2.snapshot())
            return out
        if calls2["n"] == 3:
            raise RuntimeError("transient iter2 timeout")
        return eng_fail2.audition()

    res_fail2 = cls.converge_sound_design(
        controls=eng_fail2.controls_map(),
        target=cls.SOUND_TARGET_PROFILES["plucky_lead"],
        apply_fn=eng_fail2.apply,
        audition_fn=_boom_iter2,
        max_iterations=5,
        tolerance=0.001,
    )
    _check(res_fail2["best_iteration"] == 1 and res_fail2["rolled_back_to_best"] is True,
           f"iter2 rollback failed: {res_fail2}")
    _check(eng_fail2.snapshot() == iter1_snap, "iter1 checkpoint corrupted after iter2 exception")

    return {
        "inverted_reduction_pct": res_inv["reduction_pct"],
        "iter1_rollback_exact": eng_fail1.snapshot() == snap0,
        "iter2_rollback_exact": eng_fail2.snapshot() == iter1_snap,
    }


def t_v20_convergence_kick_bass_unmask_convergence(tmp: Path) -> dict[str, Any]:
    """Closed-loop kick/bass unmasking cuts masking by >= 4.0 dB while preserving mono correlation."""
    from .. import closed_loop_mix as clm

    eng = clm.SimulatedMixerEngine(
        tracks=[
            {
                "track": 1, "name": "Kick", "role": "kick", "crest_db": 10.0, "stereo_width": 0.05,
                "bands": {"sub": -15.0, "bass": -18.0, "low_mid": -28.0, "mid": -27.0, "presence": -32.0, "sibilance": -40.0, "air": -46.0},
            },
            {
                "track": 2, "name": "808", "role": "bass_808", "crest_db": 5.5, "stereo_width": 0.10, "gain_db": 1.5,
                "bands": {"sub": -14.5, "bass": -17.0, "low_mid": -24.0, "mid": -32.0, "presence": -42.0, "sibilance": -48.0, "air": -52.0},
            },
        ]
    )
    res = clm.converge_kick_bass_unmask(
        kick_track=1,
        bass_track=2,
        measure_pair_fn=lambda: eng.measure_kick_bass_pair(1, 2),
        apply_eq_fn=eng.apply_eq,
        apply_gain_fn=eng.apply_gain,
        max_iterations=4,
        target_masking_db=3.0,
    )
    _check(res["ok"] is True and res["converged"] is True, f"kick/bass convergence failed: {res}")
    _check(res["masking_reduction_db"] >= 4.0, f"expected >= 4.0 dB masking reduction, got {res['masking_reduction_db']}")
    _check(res["final_correlation"] >= 0.65, f"mono correlation degraded: {res['final_correlation']}")

    return {
        "baseline_masking_db": res["baseline_masking_db"],
        "final_masking_db": res["final_masking_db"],
        "masking_reduction_db": res["masking_reduction_db"],
        "final_correlation": res["final_correlation"],
    }


def t_v20_convergence_vocal_pocket_and_deess_convergence(tmp: Path) -> dict[str, Any]:
    """Closed-loop vocal pocket improves intelligibility & controls sibilance with JSON string track keys."""
    from .. import closed_loop_mix as clm

    eng = clm.SimulatedMixerEngine(
        tracks=[
            {
                "track": 1, "name": "Lead Vocal", "role": "vocal", "crest_db": 7.5, "stereo_width": 0.10, "gain_db": -3.0,
                "bands": {"sub": -48.0, "bass": -38.0, "low_mid": -26.0, "mid": -22.0, "presence": -22.5, "sibilance": -17.5, "air": -29.0},
            },
            {
                "track": 2, "name": "Bright Synth", "role": "lead", "crest_db": 6.5, "stereo_width": 0.55, "gain_db": 2.0,
                "bands": {"sub": -42.0, "bass": -32.0, "low_mid": -24.0, "mid": -22.0, "presence": -18.5, "sibilance": -26.0, "air": -31.0},
            },
            {
                "track": 3, "name": "Chords Pad", "role": "chords_pad", "crest_db": 5.0, "stereo_width": 0.65,
                "bands": {"sub": -44.0, "bass": -32.0, "low_mid": -24.0, "mid": -24.0, "presence": -23.0, "sibilance": -32.0, "air": -38.0},
            },
        ]
    )

    def _json_string_keyed_measure() -> dict[str, Any]:
        # Simulate MCP JSON deserialization where dict keys arrive as strings ("2", "3").
        raw = eng.measure_vocal_pocket(1, [2, 3])
        if isinstance(raw.get("inst_eq_db"), dict):
            raw["inst_eq_db"] = {str(k): v for k, v in raw["inst_eq_db"].items()}
        raw["instrumental_clash_weights"] = {"2": 1.0, "3": 0.35}
        return raw

    # Verify dry_run reads JSON string keys & respects per-track clash weights.
    dry = clm.converge_vocal_pocket(
        vocal_track=1,
        instrumental_tracks=[2, 3],
        measure_fn=_json_string_keyed_measure,
        apply_eq_fn=eng.apply_eq,
        apply_gain_fn=eng.apply_gain,
        dry_run=True,
    )
    by_track = {e["track"]: e for e in dry["proposed_eq"] if e["track"] in (2, 3)}
    _check(2 in by_track and 3 in by_track, f"missing instrumental EQ proposals: {dry['proposed_eq']}")
    cut2 = by_track[2]["before_db"] - by_track[2]["after_db"]
    cut3 = by_track[3]["before_db"] - by_track[3]["after_db"]
    _check(cut2 > cut3 * 1.8, f"string-key clash weights ignored: cut2={cut2}, cut3={cut3}")

    res = clm.converge_vocal_pocket(
        vocal_track=1,
        instrumental_tracks=[2, 3],
        measure_fn=_json_string_keyed_measure,
        apply_eq_fn=eng.apply_eq,
        apply_gain_fn=eng.apply_gain,
        max_iterations=4,
        target_intelligibility_db=2.5,
        max_sibilance_ratio=0.28,
    )
    _check(res["ok"] is True and res["converged"] is True, f"vocal pocket convergence failed: {res}")
    _check(res["intelligibility_gain_db"] >= 3.0, f"intelligibility gain too small: {res['intelligibility_gain_db']}")
    _check(res["final_sibilance_ratio"] <= 0.29 and res["final_sibilance_ratio"] < res["baseline_sibilance_ratio"],
           f"sibilance not controlled: {res['baseline_sibilance_ratio']} -> {res['final_sibilance_ratio']}")

    return {
        "intelligibility_gain_db": res["intelligibility_gain_db"],
        "baseline_sibilance_ratio": res["baseline_sibilance_ratio"],
        "final_sibilance_ratio": res["final_sibilance_ratio"],
    }


def t_v20_convergence_multitrack_6_scenario_benchmark(tmp: Path) -> dict[str, Any]:
    """6-scenario simulated mix benchmark hits >= 20 score gain, >= 4 dB unmasking, 0 TP violations & 100% non-regression."""
    from .. import closed_loop_mix as clm

    res = clm.run_simulated_mix_benchmark()
    _check(res.get("ok") is True and res.get("scenario_count") == 6, f"6-scenario benchmark failed: {res}")
    _check(res["mean_score_gain"] >= 20.0, f"mean_score_gain < 20.0: {res['mean_score_gain']}")
    _check(res["mean_masking_reduction_db"] >= 4.0, f"mean_masking_reduction_db < 4.0: {res['mean_masking_reduction_db']}")
    _check(res["true_peak_violations"] == 0, f"true_peak_violations != 0: {res['true_peak_violations']}")
    _check(res["non_regression_rate"] == 1.0, f"non_regression_rate != 1.0: {res['non_regression_rate']}")

    return {
        "scenario_count": res["scenario_count"],
        "mean_score_gain": res["mean_score_gain"],
        "mean_masking_reduction_db": res["mean_masking_reduction_db"],
        "true_peak_violations": res["true_peak_violations"],
        "non_regression_rate": res["non_regression_rate"],
    }


# ===========================================================================
# Category 18: v20_audio_ai — v2.0 Neural Audio Intelligence
# ===========================================================================


def t_v20_audio_ai_crate_digger_opaque_semantic_ir(tmp: Path) -> dict[str, Any]:
    """Crate Digger 2.0 achieves >= 0.85 top-3 precision on opaque S001..S036 WAVs and 0 matches on nonexistent packs."""
    from .. import bench_suite, sample_library

    pack = tmp / "OpaquePack"
    pack.mkdir()
    records = bench_suite._build_opaque_sample_corpus(pack, sr=22050)
    label_by_name = {r["filename"]: r["label"] for r in records}
    db = tmp / "opaque.sqlite"

    idx = sample_library.index_samples(folders=[pack], db_path=db)
    _check(idx["ok"] is True and idx["total_indexed"] == 36, f"indexing opaque pack failed: {idx}")

    queries = (
        ("deep subby 808", "deep_808"),
        ("dusty vintage snare", "dusty_snare"),
        ("bright crispy hihat", "crispy_hihat"),
    )
    precs: list[float] = []
    for q_text, expected_label in queries:
        res = sample_library.search_samples(query=q_text, limit=3, db_path=db)
        _check(res["ok"] is True and len(res["results"]) == 3, f"query {q_text!r} returned unexpected hits: {res}")
        hits = res["results"]
        p3 = sum(1 for h in hits if label_by_name.get(h["filename"]) == expected_label) / 3.0
        precs.append(p3)
    mean_p3 = sum(precs) / len(precs)
    _check(mean_p3 >= 0.85, f"opaque semantic top-3 precision < 0.85: {mean_p3:.3f} ({precs})")

    # Nonexistent pack query MUST return 0 matches in auto mode.
    bogus = sample_library.search_samples(query="nonexistent_xyz_pack punchy kick", semantic_mode="auto", db_path=db)
    _check(bogus["ok"] is True and bogus["total_matches"] == 0 and bogus["results"] == [],
           f"nonexistent pack query returned false matches: {bogus}")

    return {"indexed": idx["total_indexed"], "mean_p_at_3": round(mean_p3, 4), "bogus_matches": bogus["total_matches"]}


def t_v20_audio_ai_sqlite_v1_migration_and_40d_similarity(tmp: Path) -> dict[str, Any]:
    """Legacy v1 SQLite DB migrates cleanly via _open_db and similar_to achieves >= 0.9 precision with 40-D vectors."""
    from .. import bench_suite, sample_library

    pack = tmp / "MigPack"
    pack.mkdir()
    records = bench_suite._build_opaque_sample_corpus(pack, sr=22050)
    # Keep 3 clearly distinct classes (6 samples each = 18 samples) for fast, crisp migration & similarity.
    keep_labels = {"deep_808", "crispy_hihat", "dusty_snare"}
    kept = []
    for r in records:
        if r["label"] in keep_labels:
            kept.append(r)
        else:
            Path(r["path"]).unlink(missing_ok=True)
    label_by_name = {r["filename"]: r["label"] for r in kept}

    db = tmp / "legacy_v1.sqlite"
    conn = sqlite3.connect(str(db))
    conn.execute(
        """
        CREATE TABLE samples (
            path TEXT PRIMARY KEY,
            mtime_ns INTEGER NOT NULL,
            size_bytes INTEGER NOT NULL,
            filename TEXT NOT NULL,
            folder TEXT NOT NULL,
            category TEXT NOT NULL,
            duration_sec REAL NOT NULL,
            sample_rate INTEGER NOT NULL,
            channels INTEGER NOT NULL,
            rms_dbfs REAL NOT NULL,
            peak_dbfs REAL NOT NULL,
            crest_db REAL NOT NULL,
            centroid_hz REAL NOT NULL,
            sub_ratio REAL NOT NULL,
            low_mid_ratio REAL NOT NULL,
            mid_ratio REAL NOT NULL,
            high_ratio REAL NOT NULL,
            attack_ms REAL NOT NULL,
            tonality REAL NOT NULL,
            root_note TEXT,
            root_midi INTEGER,
            key_scale TEXT,
            bpm REAL,
            feature_vec TEXT NOT NULL
        )
        """
    )
    seed_p = Path(kept[0]["path"])
    st = seed_p.stat()
    conn.execute(
        "INSERT INTO samples VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
        (
            str(seed_p.resolve()), st.st_mtime_ns, st.st_size, seed_p.name, seed_p.parent.name, "808",
            1.4, 22050, 1, -12.0, -2.0, 8.0, 55.0, 0.95, 0.02, 0.02, 0.01, 5.0, 0.95,
            "G", 43, None, None, json.dumps([0.35] * 8),
        ),
    )
    conn.commit()
    conn.close()

    # 1. Direct v1 -> v2 schema migration via _open_db.
    mig_conn = sample_library._open_db(db)
    try:
        cols = {r[1] for r in mig_conn.execute("PRAGMA table_info(samples)")}
        tables = {r[0] for r in mig_conn.execute("SELECT name FROM sqlite_master WHERE type='table'")}
    finally:
        mig_conn.close()
    _check({"feature_vec_v2", "rolloff_hz", "flatness", "zcr", "decay_ms"} <= cols, f"v2 columns missing: {cols}")
    _check("clap_embeddings" in tables, f"clap_embeddings table missing: {tables}")

    # 2. Index & backfill 40-D vectors across all 18 samples.
    idx = sample_library.index_samples(folders=[pack], db_path=db)
    _check(idx["ok"] is True and idx["total_indexed"] == len(kept), f"migration re-index failed: {idx}")

    check_conn = sqlite3.connect(str(db))
    try:
        v2_lens = [len(json.loads(r[0])) for r in check_conn.execute("SELECT feature_vec_v2 FROM samples")]
    finally:
        check_conn.close()
    _check(len(v2_lens) == len(kept) and all(n == 40 for n in v2_lens), f"40-D vectors incomplete: {set(v2_lens)}")

    # 3. Verify 40-D similar_to precision >= 0.9 across anchors from each class.
    precs: list[float] = []
    seen_cls: set[str] = set()
    for r in kept:
        if r["label"] in seen_cls:
            continue
        seen_cls.add(r["label"])
        sim = sample_library.search_samples(similar_to=r["path"], limit=3, db_path=db)
        _check(sim["ok"] is True and len(sim["results"]) == 3, f"similar_to failed: {sim}")
        precs.append(sum(1 for h in sim["results"] if label_by_name.get(h["filename"]) == r["label"]) / 3.0)
    mean_prec = sum(precs) / len(precs)
    _check(mean_prec >= 0.9, f"40-D similarity precision < 0.9: {mean_prec:.3f} ({precs})")

    return {"migrated_rows": len(v2_lens), "vector_dim": 40, "similarity_precision": round(mean_prec, 4)}


def t_v20_audio_ai_bass_stem_transcription_with_808_glide(tmp: Path) -> dict[str, Any]:
    """Bass stem transcription detects E1 root MIDI and upward 1-octave E1 -> E2 slide=True note."""
    import numpy as np

    from .. import stem_transcription

    sr = 22050
    dur = 1.25
    t = np.arange(int(sr * dur), dtype=np.float64) / sr
    midi_curve = np.where(
        t < 0.75,
        28.0,  # E1
        np.where(t < 0.90, 28.0 + 12.0 * ((t - 0.75) / 0.15), 40.0),  # glide -> E2
    )
    freq_curve = 440.0 * (2.0 ** ((midi_curve - 69.0) / 12.0))
    phase = 2.0 * np.pi * np.cumsum(freq_curve) / sr
    env = np.minimum(1.0, t / 0.015) * np.minimum(1.0, (dur - t) / 0.06)
    sig = 0.75 * (np.sin(phase) + 0.2 * np.sin(2.0 * phase)) * env
    wav = _write_wav16(tmp / "e1_to_e2_808.wav", sig.tolist(), sr=sr)

    tx = stem_transcription.transcribe_bass_stem(wav, bpm=120.0, include_slides=True)
    _check(tx["ok"] is True, f"transcribe_bass_stem failed: {tx}")
    carriers = [n for n in tx["notes"] if not n.get("slide")]
    slides = [n for n in tx["notes"] if n.get("slide")]
    _check(len(carriers) >= 1 and abs(carriers[0]["midi"] - 28) <= 1, f"expected E1 (28) root carrier: {carriers}")
    _check(len(slides) >= 1 and abs(slides[0]["midi"] - 40) <= 1, f"expected E2 (40) slide note: {slides}")
    _check(slides[0]["midi"] > carriers[0]["midi"] and slides[0]["time_bars"] > carriers[0]["time_bars"],
           f"slide direction/timing invalid: carrier={carriers[0]} slide={slides[0]}")

    return {
        "carrier_midi": carriers[0]["midi"],
        "slide_midi": slides[0]["midi"],
        "slide_count": tx["slide_count"],
    }


def t_v20_audio_ai_harmonic_chord_transcription(tmp: Path) -> dict[str, Any]:
    """Stereo harmonic transcription detects C minor -> F minor progression accurately."""
    import numpy as np

    from .. import stem_transcription

    sr = 22050
    dur = 8.0  # 4 bars @ 120 BPM
    n = int(sr * dur)
    left = np.zeros(n, dtype=np.float64)
    right = np.zeros(n, dtype=np.float64)
    # Phase-inverted stereo chords prove stereo-safe chroma (mono sum is zero!).
    for t0, t1, midis in ((0.0, 4.0, (60, 63, 67)), (4.0, 8.0, (65, 68, 72))):
        i0, i1 = int(t0 * sr), int(t1 * sr)
        tt = np.arange(i1 - i0, dtype=np.float64) / sr
        for m in midis:
            f0 = 440.0 * (2.0 ** ((m - 69.0) / 12.0))
            tone = 0.20 * np.sin(2.0 * np.pi * f0 * tt)
            left[i0:i1] += tone
            right[i0:i1] -= tone

    wav = _write_stereo_wav16(tmp / "cm_fm_stereo.wav", left, right, sr=sr)
    htx = stem_transcription.transcribe_harmonic_stem(wav, bpm=120.0, extract_melody=False)
    _check(htx["ok"] is True, f"transcribe_harmonic_stem failed: {htx}")
    chords = htx.get("chords") or []
    _check(len(chords) >= 2, f"expected >= 2 chords, got {chords}")
    _check(chords[0]["root"] == "C" and chords[0]["quality"] == "minor", f"bar 1-2 chord mismatch: {chords[0]}")
    _check(chords[1]["root"] == "F" and chords[1]["quality"] == "minor", f"bar 3-4 chord mismatch: {chords[1]}")

    return {
        "progression_summary": htx.get("progression_summary"),
        "chord_count": len(chords),
        "chord_notes": len(htx.get("chord_notes") or []),
    }


def t_v20_audio_ai_groove_extraction_and_compact_dispatch(tmp: Path) -> dict[str, Any]:
    """fl_audio(action='extract_groove') extracts swung micro-timing + stem capabilities expose bs_roformer_available."""
    from .. import stem_separation

    drum_wav = _synth_swung_drums_wav(tmp / "swung_drums.wav", bpm=120.0, swing_frac=0.25)
    caps = stem_separation.detect_stem_capabilities()
    _check("bs_roformer_available" in caps and isinstance(caps["bs_roformer_available"], bool),
           f"bs_roformer_available capability missing: {caps}")

    async def exercise(client: Any) -> dict[str, Any]:
        res = await client.call_tool(
            "fl_audio",
            {"action": "extract_groove", "args": {"audio_path": str(drum_wav), "bpm": 120.0, "grid_steps": 16}},
        )
        _check(not res.is_error, f"fl_audio(extract_groove) errored: {_result_text(res)}")
        data = res.structured_content or {}
        _check(data.get("ok") is True, f"extract_groove ok!=True: {data}")
        swing = float(data.get("swing_pct", 0.0))
        _check(55.0 <= swing <= 72.0, f"expected swung groove 55..72%, got {swing}")
        tpl = data.get("groove_template") or {}
        _check(len(tpl.get("source_notes") or []) >= 8, f"groove_template.source_notes missing: {tpl}")
        return {
            "swing_pct": swing,
            "onset_count": data.get("onset_count"),
            "template_notes": len(tpl["source_notes"]),
            "bs_roformer_available": caps["bs_roformer_available"],
        }

    return _run_mcp("compact", exercise)


# ===========================================================================
# Category 19: v20_platform — v2.0 Script Studio, HTTP Auth & Console SSE
# ===========================================================================


def t_v20_platform_script_studio_templates_and_simulation(tmp: Path) -> dict[str, Any]:
    """All curated VFX & Piano Roll script templates validate and simulate 100% in isolated subprocesses."""
    from concurrent.futures import ThreadPoolExecutor

    from .. import fl_script_studio as studio

    templates = studio.list_script_templates()
    _check(len(templates) >= 18, f"expected >= 18 script templates, got {len(templates)}")

    def _run_template(tpl: dict[str, Any]) -> tuple[str, bool, bool, int]:
        gen = studio.generate_fl_script(tpl["id"])
        val = studio.validate_fl_script(gen["code"], kind=gen["kind"])
        val_ok = bool(val.get("ok")) and val.get("errors") == []
        if gen["kind"] == "vfx":
            sim = studio.simulate_vfx_script(gen["code"], ticks=12)
            count = int(sim.get("emitted_count", 0)) + len(sim.get("controller_events") or [])
        else:
            sim = studio.simulate_piano_roll_script(gen["code"])
            count = int(sim.get("output_count", 0))
        return tpl["id"], val_ok, bool(sim.get("ok")) and count > 0, count

    # Isolated child processes per template; bounded fan-out keeps 12 subprocesses well under 2 s.
    with ThreadPoolExecutor(max_workers=4) as pool:
        rows = list(pool.map(_run_template, templates))

    val_failed = [tid for tid, vok, _sok, _cnt in rows if not vok]
    sim_failed = [tid for tid, _vok, sok, _cnt in rows if not sok]
    _check(not val_failed, f"template validation failed: {val_failed}")
    _check(not sim_failed, f"template simulation failed: {sim_failed}")

    return {"templates": len(rows), "validated": len(rows) - len(val_failed), "simulated": len(rows) - len(sim_failed)}


def t_v20_platform_script_sandbox_blocks_escapes(tmp: Path) -> dict[str, Any]:
    """validate_fl_script blocks gi_frame, __spec__, _os, MatchClass, str.format & fn=eval escapes."""
    from .. import fl_script_studio as studio

    attacks: list[tuple[str, str]] = [
        ("gi_frame", "import flpianoroll as flp\ndef apply(form):\n    g = (x for x in [1])\n    _ = g.gi_frame\n"),
        ("math___spec__", "from math import __spec__\ndef apply(form):\n    pass\n"),
        ("random__os", "from random import _os\ndef apply(form):\n    pass\n"),
        (
            "match_class",
            "import flpianoroll as flp\ndef apply(form):\n    match '':\n        case str(__class__=c):\n            pass\n",
        ),
        ("str_format_call", "import flpianoroll as flp\ndef apply(form):\n    _ = '{0.__class__}'.format(1)\n"),
        ("str_format_ref", "import flpianoroll as flp\ndef apply(form):\n    f = str.format\n"),
        ("fn_eval_alias", "import flpianoroll as flp\ndef apply(form):\n    fn = eval\n"),
    ]
    blocked: list[str] = []
    for label, code in attacks:
        res = studio.validate_fl_script(code, kind="piano_roll")
        _check(res.get("ok") is False and bool(res.get("errors")), f"sandbox failed to block {label}: {res}")
        blocked.append(label)

    # Benign control passes cleanly.
    benign = studio.validate_fl_script("import flpianoroll as flp\ndef apply(form):\n    x = 1 + 2\n", kind="piano_roll")
    _check(benign.get("ok") is True, f"benign script rejected: {benign}")

    return {"blocked_count": len(blocked), "blocked": blocked}


def t_v20_platform_http_bearer_auth_and_transport_security(tmp: Path) -> dict[str, Any]:
    """StaticBearerTokenVerifier, fail-closed remote auth, empty FLMCP_HTTP_TOKEN rejection & strict DNS/IPv6 rules."""
    from mcp.server.transport_security import TransportSecurityMiddleware

    from .. import http_auth

    with _env(**{http_auth.HTTP_TOKEN_ENV: None, http_auth.ALLOWED_HOSTS_ENV: None}):
        # 1. StaticBearerTokenVerifier constant-time accept/reject + constructor guards.
        verifier = http_auth.StaticBearerTokenVerifier(
            ["studio-alpha-secret-01", "studio-beta-secret-02"],
            client_id="flbench-client",
            scopes=["flmcp"],
            resource="http://127.0.0.1:8765/mcp",
        )
        ok_tok = asyncio.run(verifier.verify_token("studio-alpha-secret-01"))
        bad_tok = asyncio.run(verifier.verify_token("wrong-secret-token-99"))
        empty_tok = asyncio.run(verifier.verify_token(""))
        _check(ok_tok is not None and ok_tok.client_id == "flbench-client", f"valid token rejected: {ok_tok}")
        _check(bad_tok is None and empty_tok is None, "invalid/empty bearer token accepted")

        # 2. allow_remote=True without token -> fail-closed strong ephemeral bearer token.
        remote = http_auth.resolve_http_auth(host="0.0.0.0", port=8765, allow_remote=True)
        _check(
            remote["auth_enabled"] is True
            and remote["auto_generated"] is True
            and remote["token_source"] == "generated"
            and isinstance(remote["token"], str)
            and len(remote["token"]) >= 32
            and remote["token_verifier"] is not None
            and remote["auth_settings"] is not None,
            f"fail-closed remote auth unexpected: {remote}",
        )

        # 3. Empty / whitespace FLMCP_HTTP_TOKEN fails closed (ValueError).
        for blank in ("", "   "):
            with _env(**{http_auth.HTTP_TOKEN_ENV: blank}):
                try:
                    http_auth.resolve_http_auth(host="127.0.0.1", port=8765, allow_remote=False)
                except ValueError:
                    pass
                else:
                    raise BenchmarkFailure(f"blank FLMCP_HTTP_TOKEN={blank!r} was not rejected")

        # 4. Strict build_transport_security DNS-rebinding & IPv6 normalization.
        ts = http_auth.build_transport_security(
            "StudioPC.Local",
            8765,
            extra_allowed_hosts=["2001:DB8::1", "[FD7A:115C:A1E0::2]:9443"],
        )
        _check(ts.enable_dns_rebinding_protection is True, "DNS rebinding protection disabled")
        _check("studiopc.local:8765" in ts.allowed_hosts, f"lowercased DNS host missing: {ts.allowed_hosts}")
        _check("[2001:db8::1]:8765" in ts.allowed_hosts, f"normalized IPv6 missing: {ts.allowed_hosts}")
        _check("[fd7a:115c:a1e0::2]:9443" in ts.allowed_hosts, f"bracketed IPv6 missing: {ts.allowed_hosts}")
        _check(all(not h.endswith(":*") for h in ts.allowed_hosts), f"wildcard host emitted: {ts.allowed_hosts}")

        mw = TransportSecurityMiddleware(ts)
        _check(mw._validate_host("studiopc.local:8765") is True, "valid host rejected by middleware")
        _check(mw._validate_host("127.0.0.1:80@evil.com") is False, "userinfo host spoofing accepted")

        for bad_host in ("127.0.0.1:80@evil.com", "127.0.0.1:*", "*.local", "[not-ipv6]"):
            try:
                http_auth.build_transport_security(bad_host, 8765)
            except ValueError:
                pass
            else:
                raise BenchmarkFailure(f"malicious host {bad_host!r} was not rejected")

        try:
            http_auth.build_transport_security("::1", 0)
        except ValueError:
            pass
        else:
            raise BenchmarkFailure("port=0 wildcard was not rejected")

    return {"remote_token_len": len(remote["token"]), "allowed_hosts_count": len(ts.allowed_hosts)}


def t_v20_platform_console_sse_push_and_pin_isolation(tmp: Path) -> dict[str, Any]:
    """Real loopback ConsoleServer pushes SSE < 200 ms, isolates projects, and enforces pinned --project 403."""
    from .. import console_server

    proj_a = tmp / "ProjA.flp"
    proj_b = tmp / "ProjB.flp"
    proj_a.write_bytes(b"FLhd-A")
    proj_b.write_bytes(b"FLhd-B")

    bpm_a = [128.0]

    def provider(pp: str | None) -> dict[str, Any]:
        is_a = pp is not None and Path(pp).resolve() == proj_a.resolve()
        return _make_console_state(pp, bpm=bpm_a[0] if is_a else 140.0)

    # 1. Real-time SSE push latency < 200 ms + per-project broadcast isolation.
    with console_server.ConsoleServer(port=0, project_path=None, state_provider=provider, sse_heartbeat_sec=5.0) as srv:
        frames_a: list[tuple[float, dict[str, Any]]] = []
        frames_b: list[tuple[float, dict[str, Any]]] = []
        ready_a, ready_b = threading.Event(), threading.Event()
        done_a, done_b = threading.Event(), threading.Event()
        errs: list[str] = []

        def _sub(
            path: Path,
            out: list[tuple[float, dict[str, Any]]],
            ev_ready: threading.Event,
            ev_done: threading.Event,
            is_last: Callable[[dict[str, Any]], bool],
        ) -> None:
            try:
                q = urllib.parse.urlencode({"project_path": str(path)})
                req = urllib.request.Request(
                    f"{srv.url}api/events?{q}",
                    headers={console_server.TOKEN_HEADER: srv.token, "Accept": "text/event-stream"},
                )
                with urllib.request.urlopen(req, timeout=5.0) as resp:
                    for raw_line in resp:
                        line = raw_line.decode("utf-8", errors="replace").strip()
                        if line.startswith("data:"):
                            out.append((time.perf_counter(), json.loads(line.split(":", 1)[1].strip())))
                            if len(out) == 1:
                                ev_ready.set()
                            elif is_last(out[-1][1]):
                                ev_done.set()
                                break
            except Exception as exc:  # noqa: BLE001
                errs.append(str(exc))
                ev_ready.set()
                ev_done.set()

        # The server's own watcher may push another frame with the old tempo before the update, so
        # ProjA reads on until the new tempo arrives. ProjB only needs one more frame.
        def _has_new_bpm(frame: dict[str, Any]) -> bool:
            return frame["project"]["bpm"] == 136.0

        ta = threading.Thread(target=_sub, args=(proj_a, frames_a, ready_a, done_a, _has_new_bpm), daemon=True)
        tb = threading.Thread(target=_sub, args=(proj_b, frames_b, ready_b, done_b, lambda _: True), daemon=True)
        ta.start()
        tb.start()
        _check(ready_a.wait(timeout=3.0) and ready_b.wait(timeout=3.0), f"SSE connect timed out: {errs}")
        _check(not errs, f"SSE reader errors: {errs}")

        bpm_a[0] = 136.0
        t_push = time.perf_counter()
        srv.notify_state_changed("tempo_update", payload=provider(str(proj_a.resolve())))
        _check(done_a.wait(timeout=2.0), f"ProjA did not receive updated BPM: {[f for _, f in frames_a]}")
        _check(done_b.wait(timeout=2.0) and not errs, f"SSE push timed out: {errs}")
        ta.join(timeout=2.0)
        tb.join(timeout=2.0)

        push_ms = (frames_a[-1][0] - t_push) * 1000.0
        _check(push_ms < 200.0, f"SSE push latency >= 200 ms: {push_ms:.2f} ms")
        _check(all(Path(f["project"]["path"]).resolve() == proj_a.resolve() for _, f in frames_a),
               "ProjA stream leaked wrong project")
        _check(all(Path(f["project"]["path"]).resolve() == proj_b.resolve() for _, f in frames_b),
               "ProjB stream leaked ProjA payload")

    # 2. Pinned --project enforces 403 on mismatched project_path for both /api/state and /api/events.
    with console_server.ConsoleServer(port=0, project_path=str(proj_a), state_provider=provider) as pinned:
        hdrs = {console_server.TOKEN_HEADER: pinned.token}
        q_b = urllib.parse.urlencode({"project_path": str(proj_b)})
        q_a = urllib.parse.urlencode({"project_path": str(proj_a)})
        for ep in ("api/state", "api/events"):
            st, _, body = _http_req(f"{pinned.url}{ep}?{q_b}", headers=hdrs)
            _check(st == 403 and json.loads(body).get("error") == "project_path_pinned",
                   f"pinned {ep} did not return 403 project_path_pinned: status={st} body={body!r}")
        st_ok, _, body_ok = _http_req(f"{pinned.url}api/state?{q_a}", headers=hdrs)
        _check(st_ok == 200 and Path(json.loads(body_ok)["project"]["path"]).resolve() == proj_a.resolve(),
               f"pinned matching project failed: status={st_ok}")

    return {"sse_push_ms": round(push_ms, 2), "isolated_streams": 2, "pinned_403_enforced": True}


def t_v20_platform_compact_script_generate_and_install_dryrun(tmp: Path) -> dict[str, Any]:
    """fl_piano_roll script_generate & script_install(dry_run=True) run via build_app() with zero disk writes."""
    scripts_dir = tmp / "scripts"
    scripts_dir.mkdir()

    async def exercise(client: Any) -> dict[str, Any]:
        gen = await client.call_tool(
            "fl_piano_roll",
            {
                "action": "script_generate",
                "args": {"template_id": "pr_euclidean_rhythm", "params": {"steps": 16, "pulses": 5, "bars": 2}},
            },
        )
        _check(not gen.is_error, f"script_generate errored: {_result_text(gen)}")
        gd = gen.structured_content or {}
        _check(gd.get("ok") is True and (gd.get("validation") or {}).get("ok") is True, f"script_generate invalid: {gd}")
        _check((gd.get("simulation") or {}).get("ok") is True and gd["simulation"]["output_count"] == 10,
               f"script_generate simulation unexpected: {gd.get('simulation')}")

        inst = await client.call_tool(
            "fl_piano_roll",
            {
                "action": "script_install",
                "args": {
                    "name": "FLBench_Euclid",
                    "template_id": "pr_euclidean_rhythm",
                    "target_dir": str(scripts_dir),
                    "dry_run": True,
                },
            },
        )
        _check(not inst.is_error, f"script_install dry_run errored: {_result_text(inst)}")
        id_data = inst.structured_content or {}
        _check(id_data.get("ok") is True and id_data.get("dry_run") is True and id_data.get("installed") is False,
               f"script_install dry_run response unexpected: {id_data}")
        written = list(scripts_dir.iterdir())
        _check(written == [], f"dry_run=True wrote files to disk: {written}")
        return {
            "generated_notes": gd["simulation"]["output_count"],
            "dry_run_installed": id_data["installed"],
            "files_written": len(written),
        }

    return _run_mcp("compact", exercise)


# ===========================================================================
# Category 20: v20_ux_bench — v2.0 Benchmark Suite & Compact UX Budget
# ===========================================================================


def t_v20_ux_bench_compact_router_15_tools_under_30k(tmp: Path) -> dict[str, Any]:
    """FLMCP_TOOLSETS=compact exposes exact 15 tools under 30,000 schema chars (>= 93% reduction vs all)."""

    async def list_tools(client: Any) -> list[Any]:
        return (await client.list_tools()).tools

    compact_tools = _run_mcp("compact", list_tools)
    all_tools = _run_mcp("all", list_tools)

    compact_chars = _schema_chars(compact_tools)
    all_chars = _schema_chars(all_tools)
    reduction = 1.0 - (compact_chars / max(1, all_chars))

    _check(len(compact_tools) == 15, f"expected 15 compact tools, got {len(compact_tools)}")
    _check(compact_chars < 30_000, f"compact schema exceeded 30k chars: {compact_chars}")
    _check(reduction >= 0.93, f"schema reduction < 93%: {reduction:.4%}")

    return {
        "compact_tools": len(compact_tools),
        "all_tools": len(all_tools),
        "compact_chars": compact_chars,
        "all_chars": all_chars,
        "reduction_pct": round(reduction * 100.0, 2),
    }


def t_v20_ux_bench_search_tools_finds_all_9_v20_tools(tmp: Path) -> dict[str, Any]:
    """fl_search_tools discovers all 9 new v2.0 tools with accurate router, router_action & typed args schema."""
    expected_v20: dict[str, tuple[str, str]] = {
        "project_flp_preview": ("fl_flp", "flp_preview"),
        "plugin_design_to_target": ("fl_plugins", "design_to_target"),
        "mixer_converge_mix": ("fl_mixer", "converge_mix"),
        "audio_transcribe_bass": ("fl_audio", "transcribe_bass"),
        "audio_transcribe_chords": ("fl_audio", "transcribe_chords"),
        "audio_extract_groove": ("fl_audio", "extract_groove"),
        "fl_script_list": ("fl_piano_roll", "script_list"),
        "fl_script_generate": ("fl_piano_roll", "script_generate"),
        "fl_script_install": ("fl_piano_roll", "script_install"),
    }

    async def exercise(client: Any) -> dict[str, Any]:
        tools = {t.name: t for t in (await client.list_tools()).tools}
        verified = 0
        for tool_name, (router_name, action_name) in expected_v20.items():
            enum_vals = tools[router_name].input_schema["properties"]["action"]["enum"]
            _check(action_name in enum_vals, f"{router_name} enum missing {action_name}")

            srch = (await client.call_tool("fl_search_tools", {"query": tool_name})).structured_content or {}
            match = next((r for r in (srch.get("tools") or []) if r.get("name") == tool_name), None)
            _check(match is not None, f"fl_search_tools missed {tool_name}: {srch}")
            _check(match.get("router") == router_name and match.get("router_action") == action_name,
                   f"wrong router mapping for {tool_name}: {match}")
            args_schema = match.get("args")
            _check(isinstance(args_schema, dict) and "required" in args_schema and "optional" in args_schema,
                   f"typed args schema missing for {tool_name}: {args_schema}")
            verified += 1
        return {"v20_tools_verified": verified}

    return _run_mcp("compact", exercise)


def t_v20_ux_bench_v20_path_guard_security(tmp: Path) -> dict[str, Any]:
    """project_flp_preview, audio_transcribe_bass & fl_script_install block ~/.ssh and outside-FLMCP_ALLOWED_DIRS."""
    allowed = tmp / "allowed"
    outside = tmp / "outside"
    allowed.mkdir()
    outside.mkdir()
    ssh_dir = Path.home() / ".ssh"
    ssh_flp = str(ssh_dir / "secret.flp")
    ssh_wav = str(ssh_dir / "secret.wav")
    out_flp = str(outside / "outside.flp")
    out_wav = str(outside / "outside.wav")

    async def exercise(client: Any) -> dict[str, Any]:
        checks: list[tuple[str, str, dict[str, Any], str]] = [
            ("fl_flp", "flp_preview", {"path": ssh_flp}, "sensitive"),
            ("fl_audio", "transcribe_bass", {"audio_path": ssh_wav}, "sensitive"),
            (
                "fl_piano_roll",
                "script_install",
                {"name": "Evil", "template_id": "pr_euclidean_rhythm", "target_dir": str(ssh_dir), "dry_run": True},
                "sensitive",
            ),
        ]
        blocked_sensitive = 0
        for router, action, args, needle in checks:
            res = await client.call_tool(router, {"action": action, "args": args})
            text = _result_text(res).lower()
            _check(res.is_error and (needle in text or "refusing" in text or "blocked" in text),
                   f"{router}.{action} failed to block sensitive ~/.ssh path: is_error={res.is_error} text={text!r}")
            blocked_sensitive += 1

        allowlist_checks: list[tuple[str, str, dict[str, Any]]] = [
            ("fl_flp", "flp_preview", {"path": out_flp}),
            ("fl_audio", "transcribe_bass", {"audio_path": out_wav}),
            (
                "fl_piano_roll",
                "script_install",
                {"name": "Outside", "template_id": "pr_euclidean_rhythm", "target_dir": str(outside), "dry_run": True},
            ),
        ]
        blocked_outside = 0
        with _env(FLMCP_ALLOWED_DIRS=str(allowed)):
            for router, action, args in allowlist_checks:
                res = await client.call_tool(router, {"action": action, "args": args})
                text = _result_text(res).lower()
                _check(res.is_error and ("outside" in text or "flmcp_allowed_dirs" in text),
                       f"{router}.{action} failed to block outside FLMCP_ALLOWED_DIRS: is_error={res.is_error} text={text!r}")
                blocked_outside += 1
        return {"blocked_sensitive": blocked_sensitive, "blocked_outside": blocked_outside}

    return _run_mcp("compact", exercise)


def t_v20_ux_bench_bench_suite_compare_engine(tmp: Path) -> dict[str, Any]:
    """bench_suite.compare_reports & format_comparison_markdown classify improved/regressed/unchanged including latency."""
    from .. import bench_suite

    baseline = {
        "flmcp_version": "1.3.0",
        "pillars": {
            "preview": {
                "available": False,
                "render_8bar_ms": 1500.0,
                "onset_f1": 0.0,
            },
            "audio_ai": {
                "opaque_recall_at_5": 0.90,
                "sample_query_latency_ms": 4.0,
            },
            "ux_eval": {
                "flbench_passed": 75,
                "compact_schema_chars": 28000,
                "flbench_pass_rate": 1.0,
            },
        },
    }
    current = {
        "flmcp_version": "2.0.0",
        "pillars": {
            "preview": {
                "available": True,           # bool False -> True => improved
                "render_8bar_ms": 420.0,     # lower-is-better decreased => improved
                "onset_f1": 0.98,            # higher-is-better increased => improved
            },
            "audio_ai": {
                "opaque_recall_at_5": 0.72,       # higher-is-better decreased => regressed
                "sample_query_latency_ms": 35.0,  # lower-is-better increased => regressed
            },
            "ux_eval": {
                "flbench_passed": 100,       # higher-is-better increased => improved
                "compact_schema_chars": 26500,  # lower-is-better decreased => improved
                "flbench_pass_rate": 1.0,    # unchanged
            },
        },
    }

    rows = bench_suite.compare_reports(baseline, current)
    by_metric = {r["metric"]: r for r in rows}
    expected_status = {
        "available": "improved",
        "render_8bar_ms": "improved",
        "onset_f1": "improved",
        "opaque_recall_at_5": "regressed",
        "sample_query_latency_ms": "regressed",
        "flbench_passed": "improved",
        "compact_schema_chars": "improved",
        "flbench_pass_rate": "unchanged",
    }
    for metric, want in expected_status.items():
        _check(metric in by_metric, f"missing comparison row for {metric}")
        _check(by_metric[metric]["status"] == want, f"{metric}: expected {want}, got {by_metric[metric]}")

    _check(by_metric["render_8bar_ms"]["delta"] == -1080.0, f"bad latency delta: {by_metric['render_8bar_ms']}")
    _check(by_metric["flbench_passed"]["delta"] == 25.0, f"bad count delta: {by_metric['flbench_passed']}")

    md = bench_suite.format_comparison_markdown(baseline, current)
    _check("| Pillar | Metric | Before | After | Delta | Status |" in md, "markdown header missing")
    _check("**UP**" in md and "**DOWN**" in md and "**=**" in md, f"markdown missing status badges:\n{md}")

    return {"rows": len(rows), "markdown_bytes": len(md)}


def t_v20_ux_bench_compile_preview_and_critique_e2e(tmp: Path) -> dict[str, Any]:
    """Compile multi-track .flp, render preview with run_critique=True & verify audit + critique in < 3 s."""
    import numpy as np  # noqa: F401
    import scipy.signal  # noqa: F401
    import soundfile as sf  # noqa: F401

    from .. import audio_synth, flp_builder, flp_preview, musical_critique  # noqa: F401

    kick_wav = tmp / "e2e_kick.wav"
    audio_synth.synthesize_kick(kick_wav, style="trap", overwrite=True)

    t0 = time.perf_counter()
    flp_path = tmp / "e2e_track.flp"
    flp_builder.build_flp(
        flp_path,
        tempo=128.0,
        title="E2E Preview Critique",
        channels=[
            {"name": "Kick", "kind": "sampler", "sample_path": str(kick_wav), "mixer_track": 1},
            {"name": "808 Sub", "kind": "generator", "plugin": "3x Osc", "mixer_track": 2},
            {"name": "Lead", "kind": "generator", "plugin": "Sytrus", "mixer_track": 3},
        ],
        patterns=[{
            "index": 1,
            "name": "Drop",
            "notes": [
                {"channel": 0, "midi": 60, "start_bar": 0.0, "length_bars": 0.25, "velocity": 0.95},
                {"channel": 0, "midi": 60, "start_bar": 0.5, "length_bars": 0.25, "velocity": 0.90},
                {"channel": 0, "midi": 60, "start_bar": 1.0, "length_bars": 0.25, "velocity": 0.95},
                {"channel": 0, "midi": 60, "start_bar": 1.5, "length_bars": 0.25, "velocity": 0.90},
                {"channel": 1, "midi": 36, "start_bar": 0.0, "length_bars": 1.0, "velocity": 0.88},
                {"channel": 1, "midi": 41, "start_bar": 1.0, "length_bars": 1.0, "velocity": 0.88},
                {"channel": 2, "midi": 60, "start_bar": 0.0, "length_bars": 0.5, "velocity": 0.80},
                {"channel": 2, "midi": 63, "start_bar": 0.5, "length_bars": 0.5, "velocity": 0.80},
                {"channel": 2, "midi": 67, "start_bar": 1.0, "length_bars": 0.5, "velocity": 0.82},
                {"channel": 2, "midi": 70, "start_bar": 1.5, "length_bars": 0.5, "velocity": 0.82},
            ],
        }],
        placements=[{"pattern": 1, "track": 1, "start_bar": 1.0, "length_bars": 2.0}],
        auto_graft_factory=False,
        overwrite=True,
        dry_run=False,
    )

    out_wav = tmp / "e2e_preview.wav"
    res = flp_preview.render_flp_preview(flp_path, output_path=out_wav, max_seconds=6.0, run_critique=True)
    elapsed_sec = time.perf_counter() - t0

    _check(res.get("ok") is True, f"e2e preview failed: {res}")
    _check(elapsed_sec < 3.0, f"compile+preview+critique exceeded 3.0 s: {elapsed_sec:.2f} s")
    audit = res.get("audit") or {}
    _check(audit.get("silent") is False and audit.get("integrated_lufs") is not None, f"audit invalid: {audit}")

    critique = res.get("critique") or {}
    _check(critique.get("ok") is True, f"musical_critique failed: {critique}")
    score = critique.get("overall_score")
    _check(isinstance(score, (int, float)) and math.isfinite(float(score)) and 0.0 <= float(score) <= 100.0,
           f"critique overall_score out of range: {score!r}")
    _check(isinstance(critique.get("sub_scores"), dict) and len(critique["sub_scores"]) >= 3,
           f"critique sub_scores missing: {critique}")

    return {
        "elapsed_sec": round(elapsed_sec, 3),
        "integrated_lufs": audit["integrated_lufs"],
        "critique_score": score,
        "issue_count": len(critique.get("issues") or []),
    }


TASKS: tuple[BenchmarkTask, ...] = (
    # Category 16: v20_preview
    _task(
        "v20_preview.beat_render_speed_and_fidelity",
        "v20_preview",
        "8-bar sampler+synth beat renders headlessly in < 2000 ms with finite LUFS & valid PCM WAV",
        t_v20_preview_beat_render_speed_and_fidelity,
    ),
    _task(
        "v20_preview.automation_volume_sweep",
        "v20_preview",
        "Linked ev 227/230 mixer volume automation drops bar 2 RMS by >= 15 dB",
        t_v20_preview_automation_volume_sweep,
    ),
    _task(
        "v20_preview.muted_clip_and_track_honored",
        "v20_preview",
        "Muted playlist clips (0x2000) and muted mixer tracks (ev 236) render silent",
        t_v20_preview_muted_clip_and_track_honored,
    ),
    _task(
        "v20_preview.broken_flp_audit_catches",
        "v20_preview",
        "Missing-sample and empty-pattern .flp files are flagged in preview audit",
        t_v20_preview_broken_flp_audit_catches,
    ),
    _task(
        "v20_preview.compact_fl_flp_preview_dispatch",
        "v20_preview",
        "fl_flp(action='flp_preview') dispatches via build_app() with audit, WAV & inline media",
        t_v20_preview_compact_fl_flp_preview_dispatch,
    ),
    # Category 17: v20_convergence
    _task(
        "v20_convergence.synth_archetype_convergence",
        "v20_convergence",
        "Closed-loop sound design reduces plucky_lead timbral error >= 60% with non-regression",
        t_v20_convergence_synth_archetype_convergence,
    ),
    _task(
        "v20_convergence.inverted_knob_adaptation_and_rollback",
        "v20_convergence",
        "Inverted synth controls adapt & mid-loop audition exception rolls back cleanly",
        t_v20_convergence_inverted_knob_adaptation_and_rollback,
    ),
    _task(
        "v20_convergence.kick_bass_unmask_convergence",
        "v20_convergence",
        "Closed-loop kick/bass unmask cuts >= 4.0 dB masking while preserving mono correlation",
        t_v20_convergence_kick_bass_unmask_convergence,
    ),
    _task(
        "v20_convergence.vocal_pocket_and_deess_convergence",
        "v20_convergence",
        "Closed-loop vocal pocket improves intelligibility & de-esses with JSON string track keys",
        t_v20_convergence_vocal_pocket_and_deess_convergence,
    ),
    _task(
        "v20_convergence.multitrack_6_scenario_benchmark",
        "v20_convergence",
        "6-scenario simulated mix benchmark hits >= 20 gain, >= 4 dB unmask, 0 TP violations & 1.0 non-regression",
        t_v20_convergence_multitrack_6_scenario_benchmark,
    ),
    # Category 18: v20_audio_ai
    _task(
        "v20_audio_ai.crate_digger_opaque_semantic_ir",
        "v20_audio_ai",
        "Crate Digger 2.0 achieves >= 0.85 P@3 on opaque S001..S036 WAVs & 0 matches for bogus packs",
        t_v20_audio_ai_crate_digger_opaque_semantic_ir,
    ),
    _task(
        "v20_audio_ai.sqlite_v1_migration_and_40d_similarity",
        "v20_audio_ai",
        "Legacy v1 SQLite migrates cleanly & similar_to achieves >= 0.9 precision with 40-D matching",
        t_v20_audio_ai_sqlite_v1_migration_and_40d_similarity,
    ),
    _task(
        "v20_audio_ai.bass_stem_transcription_with_808_glide",
        "v20_audio_ai",
        "Bass stem transcription detects E1 root MIDI & upward 1-octave E1 -> E2 slide=True note",
        t_v20_audio_ai_bass_stem_transcription_with_808_glide,
    ),
    _task(
        "v20_audio_ai.harmonic_chord_transcription",
        "v20_audio_ai",
        "Stereo harmonic transcription detects C minor -> F minor chord progression",
        t_v20_audio_ai_harmonic_chord_transcription,
    ),
    _task(
        "v20_audio_ai.groove_extraction_and_compact_dispatch",
        "v20_audio_ai",
        "fl_audio(action='extract_groove') returns swing_pct, groove_template & bs_roformer capability",
        t_v20_audio_ai_groove_extraction_and_compact_dispatch,
    ),
    # Category 19: v20_platform
    _task(
        "v20_platform.script_studio_templates_and_simulation",
        "v20_platform",
        "All 12 VFX & Piano Roll script templates validate and simulate 100% in isolated subprocesses",
        t_v20_platform_script_studio_templates_and_simulation,
    ),
    _task(
        "v20_platform.script_sandbox_blocks_escapes",
        "v20_platform",
        "validate_fl_script blocks gi_frame, __spec__, _os, MatchClass, str.format & fn=eval escapes",
        t_v20_platform_script_sandbox_blocks_escapes,
    ),
    _task(
        "v20_platform.http_bearer_auth_and_transport_security",
        "v20_platform",
        "Bearer auth verifier, fail-closed remote token, empty env rejection & strict DNS/IPv6 rules",
        t_v20_platform_http_bearer_auth_and_transport_security,
    ),
    _task(
        "v20_platform.console_sse_push_and_pin_isolation",
        "v20_platform",
        "Loopback ConsoleServer pushes SSE < 200 ms, isolates projects & enforces pinned --project 403",
        t_v20_platform_console_sse_push_and_pin_isolation,
    ),
    _task(
        "v20_platform.compact_script_generate_and_install_dryrun",
        "v20_platform",
        "fl_piano_roll script_generate & script_install(dry_run=True) succeed with zero disk writes",
        t_v20_platform_compact_script_generate_and_install_dryrun,
    ),
    # Category 20: v20_ux_bench
    _task(
        "v20_ux_bench.compact_router_15_tools_under_30k",
        "v20_ux_bench",
        "FLMCP_TOOLSETS=compact exposes 15 tools under 30k schema chars (>= 93% reduction vs all)",
        t_v20_ux_bench_compact_router_15_tools_under_30k,
    ),
    _task(
        "v20_ux_bench.search_tools_finds_all_9_v20_tools",
        "v20_ux_bench",
        "fl_search_tools finds all 9 v2.0 tools with accurate router, router_action & typed args schema",
        t_v20_ux_bench_search_tools_finds_all_9_v20_tools,
    ),
    _task(
        "v20_ux_bench.v20_path_guard_security",
        "v20_ux_bench",
        "v2.0 file tools block ~/.ssh sensitive paths and outside-FLMCP_ALLOWED_DIRS paths",
        t_v20_ux_bench_v20_path_guard_security,
    ),
    _task(
        "v20_ux_bench.bench_suite_compare_engine",
        "v20_ux_bench",
        "bench_suite.compare_reports & Markdown table classify improved/regressed/unchanged & latency",
        t_v20_ux_bench_bench_suite_compare_engine,
    ),
    _task(
        "v20_ux_bench.compile_preview_and_critique_e2e",
        "v20_ux_bench",
        "Compile multi-track .flp, render preview + musical_critique E2E in < 3 s",
        t_v20_ux_bench_compile_preview_and_critique_e2e,
    ),
)
