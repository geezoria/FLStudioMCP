"""Unified quantitative benchmark suite for measuring fLMCP v1.2.1 -> v2.0.0 progress.

Measures concrete, reproducible, before/after KPIs across all 5 pillars:
1. ``preview``      — Headless offline ``.flp`` preview latency, onset/chroma fidelity & silent-bug catch rate.
2. ``convergence``  — Open-loop vs closed-loop synth sound design & multi-track mix convergence + rollback safety.
3. ``audio_ai``     — Opaque-filename semantic sample search (Recall@5, MRR, NDCG@5), audio similarity,
                      stem separation SI-SDR, and bass/chord/drum stem-to-MIDI transcription accuracy.
4. ``platform_v2``  — FL 2026 VFX/Piano-Roll script studio sandbox & simulation, remote HTTP bearer auth,
                      and Session Console real-time SSE push latency.
5. ``ux_eval``      — FLBench coverage/score, Agent Trajectory Eval coverage, compact schema footprint,
                      and JS Session Console test count.

Pure stdlib at import time (lazy-imports ``numpy``/``scipy``/``soundfile`` inside DSP
benchmarks so ``tests/test_lazy_imports.py`` stays green). Never mutates ``~/.flmcp/state``.
"""

from __future__ import annotations

import importlib
import inspect
import json
import math
import os
import re
import struct
import subprocess
import sys
import tempfile
import threading
import time
import urllib.error
import urllib.request
import wave
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from . import __version__

ALL_PILLARS: tuple[str, ...] = (
    "preview",
    "convergence",
    "audio_ai",
    "platform_v2",
    "ux_eval",
)


# ---------------------------------------------------------------------------
# Pure-stdlib / numpy WAV helpers for deterministic synthetic corpora
# ---------------------------------------------------------------------------

def _write_mono_wav_float(path: Path, samples: Any, sr: int = 22050) -> Path:
    """Write a normalized mono float iterable/array as 16-bit PCM WAV (stdlib-safe)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    pcm = bytearray()
    for s in samples:
        v = max(-1.0, min(1.0, float(s)))
        pcm.extend(struct.pack("<h", int(round(v * 32767.0))))
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(bytes(pcm))
    return path


def _write_stereo_wav_np(path: Path, stereo: Any, sr: int = 22050) -> Path:
    """Write a float32/float64 ``(N, 2)`` numpy array as 16-bit PCM WAV."""
    import numpy as np

    path.parent.mkdir(parents=True, exist_ok=True)
    clipped = np.clip(stereo, -1.0, 1.0)
    interleaved = np.round(clipped * 32767.0).astype("<i2")
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(2)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(interleaved.tobytes())
    return path


def _read_mono_np(path: Path) -> tuple[Any, int]:
    import numpy as np
    import soundfile as sf

    data, sr = sf.read(str(path), dtype="float32", always_2d=True)
    mono = np.mean(data, axis=1).astype(np.float32)
    return mono, int(sr)


def _si_sdr_db(reference: Any, estimate: Any) -> float:
    """Compute Scale-Invariant Signal-to-Distortion Ratio (SI-SDR) in dB."""
    import numpy as np

    ref = np.asarray(reference, dtype=np.float64).reshape(-1)
    est = np.asarray(estimate, dtype=np.float64).reshape(-1)
    n = min(ref.size, est.size)
    if n == 0:
        return -40.0
    ref = ref[:n] - np.mean(ref[:n])
    est = est[:n] - np.mean(est[:n])
    ref_energy = float(np.dot(ref, ref))
    if ref_energy < 1e-12:
        return -40.0
    alpha = float(np.dot(est, ref)) / ref_energy
    proj = alpha * ref
    noise = est - proj
    num = float(np.dot(proj, proj))
    den = float(np.dot(noise, noise))
    if num < 1e-12:
        return -40.0
    if den < 1e-12:
        return 40.0
    return float(max(-40.0, min(40.0, 10.0 * math.log10(num / den))))


def _compute_chroma_12(mono: Any, sr: int) -> Any:
    """Compute normalized 12-bin pitch-class chroma energy vector from mono audio."""
    import numpy as np

    x = np.asarray(mono, dtype=np.float64)
    if x.size < 256:
        return np.zeros(12, dtype=np.float64)
    win = np.hanning(x.size)
    spec = np.abs(np.fft.rfft(x * win))
    freqs = np.fft.rfftfreq(x.size, d=1.0 / sr)
    chroma = np.zeros(12, dtype=np.float64)
    mask = (freqs >= 35.0) & (freqs <= 4200.0)
    f_valid = freqs[mask]
    m_valid = spec[mask] ** 2
    if f_valid.size == 0:
        return chroma
    midi = np.round(69.0 + 12.0 * np.log2(f_valid / 440.0)).astype(int)
    pcs = midi % 12
    for pc in range(12):
        chroma[pc] = float(np.sum(m_valid[pcs == pc]))
    norm = float(np.linalg.norm(chroma))
    return chroma / norm if norm > 1e-12 else chroma


def _detect_onsets_sec(mono: Any, sr: int, hop: int = 256) -> list[float]:
    """Simple deterministic RMS-flux onset detector for preview timing validation."""
    import numpy as np

    x = np.asarray(mono, dtype=np.float64)
    n_frames = max(0, (x.size - hop) // hop)
    if n_frames < 4:
        return []
    rms = np.array([
        math.sqrt(float(np.mean(x[i * hop : i * hop + hop * 2] ** 2)) + 1e-12)
        for i in range(n_frames)
    ])
    diff = np.maximum(0.0, np.diff(rms, prepend=0.0))
    thresh = max(0.015, float(np.max(diff)) * 0.22)
    min_gap_frames = max(1, int(round(0.08 * sr / hop)))
    onsets: list[float] = []
    last = -min_gap_frames
    for i in range(1, n_frames - 1):
        if diff[i] >= thresh and diff[i] >= diff[i - 1] and diff[i] >= diff[i + 1]:
            if i - last >= min_gap_frames:
                onsets.append(i * hop / float(sr))
                last = i
    return onsets


def _onset_f1(ref_times: list[float], est_times: list[float], tol_sec: float = 0.035) -> float:
    if not ref_times and not est_times:
        return 1.0
    if not ref_times or not est_times:
        return 0.0
    used: set[int] = set()
    hits = 0
    for rt in ref_times:
        best_j = -1
        best_d = tol_sec + 1.0
        for j, et in enumerate(est_times):
            if j in used:
                continue
            d = abs(rt - et)
            if d <= tol_sec and d < best_d:
                best_d = d
                best_j = j
        if best_j >= 0:
            used.add(best_j)
            hits += 1
    p = hits / len(est_times)
    r = hits / len(ref_times)
    return round((2 * p * r / (p + r)) if (p + r) > 0 else 0.0, 4)


# ---------------------------------------------------------------------------
# Pillar 1: Instant Headless .flp Preview Engine Benchmark
# ---------------------------------------------------------------------------

def bench_preview() -> dict[str, Any]:
    """Benchmark offline headless ``.flp`` preview rendering speed, accuracy & bug detection."""
    try:
        flp_preview = importlib.import_module("fl_studio_mcp.flp_preview")
    except ModuleNotFoundError:
        return {
            "pillar": "preview",
            "available": False,
            "render_8bar_ms": None,
            "onset_f1": 0.0,
            "chroma_cosine": 0.0,
            "automation_delta_db": 0.0,
            "broken_flp_catch_rate": 0.0,
            "pedalboard_available": False,
            "note": "flp_preview module not yet implemented (v1.2.1 requires closing FL + 12-40s FL64/OsxFL CLI render).",
        }

    import numpy as np
    from . import audio_synth, flp_builder

    render_fn = getattr(flp_preview, "render_flp_preview", None)
    if not callable(render_fn):
        return {
            "pillar": "preview",
            "available": False,
            "render_8bar_ms": None,
            "onset_f1": 0.0,
            "chroma_cosine": 0.0,
            "automation_delta_db": 0.0,
            "broken_flp_catch_rate": 0.0,
            "pedalboard_available": False,
        }

    with tempfile.TemporaryDirectory(prefix="flmcp-bench-preview-") as td:
        tmp = Path(td)
        kick_wav = tmp / "kick.wav"
        snare_wav = tmp / "snare.wav"
        audio_synth.synthesize_kick(kick_wav, style="trap", overwrite=True)
        audio_synth.synthesize_snare(snare_wav, style="trap", overwrite=True)

        # 1. 8-bar multi-track .flp with sampler drums + melodic synth + automation ramp.
        beat_flp = tmp / "beat_8bar.flp"
        notes_drums = []
        notes_mel = []
        melody_midis = [60, 63, 67, 70]  # C minor 7
        for b in range(2):
            notes_drums.append({"channel": 0, "midi": 60, "time_bars": float(b), "duration_bars": 0.125, "velocity": 0.95})
            notes_drums.append({"channel": 0, "midi": 60, "time_bars": b + 0.5, "duration_bars": 0.125, "velocity": 0.90})
            notes_drums.append({"channel": 1, "midi": 60, "time_bars": b + 0.25, "duration_bars": 0.125, "velocity": 0.85})
            notes_drums.append({"channel": 1, "midi": 60, "time_bars": b + 0.75, "duration_bars": 0.125, "velocity": 0.85})
            for step_idx, m in enumerate(melody_midis):
                notes_mel.append({
                    "channel": 2,
                    "midi": m,
                    "time_bars": b + step_idx * 0.25,
                    "duration_bars": 0.22,
                    "velocity": 0.8,
                })

        flp_builder.build_flp(
            beat_flp,
            tempo=120.0,
            title="Bench 8-Bar Beat",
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

        out_wav = tmp / "beat_preview.wav"
        t0 = time.perf_counter()
        res = render_fn(beat_flp, output_path=out_wav, max_seconds=20.0)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0

        onset_f1 = 0.0
        chroma_cos = 0.0
        if res.get("ok") and out_wav.is_file():
            mono, sr = _read_mono_np(out_wav)
            # Expected quarter-note onsets at 120 BPM (0.5 s apart) for first 4 bars (8.0 s).
            clip_4bar = mono[: min(mono.size, int(sr * 8.0))]
            est_onsets = _detect_onsets_sec(clip_4bar, sr)
            ref_onsets = [i * 0.5 for i in range(16)]
            onset_f1 = _onset_f1(ref_onsets, est_onsets, tol_sec=0.045)

            # Chroma cosine against ideal C minor 7 pitch classes (C=0, D#=3, G=7, A#=10).
            est_chroma = _compute_chroma_12(clip_4bar, sr)
            ref_chroma = np.zeros(12, dtype=np.float64)
            for pc in (0, 3, 7, 10):
                ref_chroma[pc] = 1.0
            ref_chroma /= np.linalg.norm(ref_chroma)
            chroma_cos = round(float(np.dot(est_chroma, ref_chroma)), 4)

        # 2. Automation gain sweep check (loud 0.9 -> quiet 0.05 on mixer track 1 volume).
        auto_delta_db = 0.0
        auto_flp = tmp / "auto_sweep.flp"
        flp_builder.build_flp(
            auto_flp,
            tempo=120.0,
            title="Auto Sweep",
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
        auto_wav = tmp / "auto_preview.wav"
        ares = render_fn(auto_flp, output_path=auto_wav, max_seconds=6.0)
        if ares.get("ok") and auto_wav.is_file():
            amono, asr = _read_mono_np(auto_wav)
            bar_len = int(asr * 2.0)  # 1 bar @ 120 BPM = 2.0 s
            first = amono[int(asr * 0.2) : min(amono.size, bar_len - int(asr * 0.2))]
            second = amono[min(amono.size, bar_len + int(asr * 0.3)) : min(amono.size, 2 * bar_len - int(asr * 0.2))]
            rms1 = math.sqrt(float(np.mean(first ** 2)) + 1e-12) if first.size else 1e-6
            rms2 = math.sqrt(float(np.mean(second ** 2)) + 1e-12) if second.size else 1e-6
            auto_delta_db = round(20.0 * math.log10(rms1 / max(rms2, 1e-6)), 2)

        # 3. Broken / silent FLP catch rate (2 cases: missing sample file, empty pattern/no audio).
        catches = 0
        cases = 2
        broken_missing = tmp / "broken_missing.flp"
        flp_builder.build_flp(
            broken_missing,
            tempo=120.0,
            channels=[{"name": "Ghost", "kind": "sampler", "sample_path": str(tmp / "does_not_exist.wav"), "mixer_track": 1}],
            patterns=[{"index": 1, "name": "Hit", "notes": [{"channel": 0, "midi": 60, "time_bars": 0.0, "duration_bars": 0.5}]}],
            placements=[{"pattern": 1, "track": 1, "start_bar": 1.0, "length_bars": 1.0}],
            auto_graft_factory=False,
            overwrite=True,
            dry_run=False,
        )
        bres1 = render_fn(broken_missing, output_path=tmp / "b1.wav", max_seconds=4.0)
        audit1 = bres1.get("audit") or {}
        if audit1.get("silent") or audit1.get("missing_samples") or bres1.get("warnings"):
            catches += 1

        broken_empty = tmp / "broken_empty.flp"
        flp_builder.build_flp(
            broken_empty,
            tempo=120.0,
            channels=[{"name": "Idle", "kind": "generator", "plugin": "3x Osc", "mixer_track": 1}],
            patterns=[{"index": 1, "name": "Empty", "notes": []}],
            placements=[],
            auto_graft_factory=False,
            overwrite=True,
            dry_run=False,
        )
        bres2 = render_fn(broken_empty, output_path=tmp / "b2.wav", max_seconds=4.0)
        audit2 = bres2.get("audit") or {}
        if audit2.get("silent") or bres2.get("warnings") or not bres2.get("ok"):
            catches += 1

        return {
            "pillar": "preview",
            "available": True,
            "render_8bar_ms": round(elapsed_ms, 1),
            "onset_f1": onset_f1,
            "chroma_cosine": chroma_cos,
            "automation_delta_db": auto_delta_db,
            "broken_flp_catch_rate": round(catches / cases, 4),
            "pedalboard_available": bool(getattr(flp_preview, "pedalboard_available", lambda: False)()),
        }


# ---------------------------------------------------------------------------
# Pillar 2: Closed-Loop Sound Design & Multi-Track Mix Convergence Benchmark
# ---------------------------------------------------------------------------

def _synth_preview_features(params: dict[str, float]) -> dict[str, float]:
    """Deterministic acoustic synth response model for fair open-loop vs closed-loop comparison."""
    cutoff = max(0.0, min(1.0, float(params.get("filter_cutoff", 0.5))))
    reso = max(0.0, min(1.0, float(params.get("filter_resonance", 0.2))))
    attack = max(0.0, min(1.0, float(params.get("amp_attack", 0.1))))
    decay = max(0.0, min(1.0, float(params.get("amp_decay", 0.4))))
    sustain = max(0.0, min(1.0, float(params.get("amp_sustain", 0.5))))
    sub = max(0.0, min(1.0, float(params.get("sub_level", 0.3))))
    drive = max(0.0, min(1.0, float(params.get("drive", 0.15))))
    width = max(0.0, min(1.0, float(params.get("stereo_width", 0.5))))

    # Nonlinear response mimicking real synth DSP curves (exponential filter, coupled drive/sub).
    centroid_hz = 160.0 + 5200.0 * (cutoff ** 1.8) + 900.0 * drive + 450.0 * reso - 280.0 * sub
    attack_ms = 2.0 + 420.0 * (attack ** 2.1)
    sub_ratio = max(0.02, min(0.95, 0.12 + 0.68 * sub - 0.24 * cutoff + 0.08 * sustain))
    high_ratio = max(0.01, min(0.85, 0.04 + 0.55 * (cutoff ** 1.5) + 0.22 * drive + 0.10 * reso))
    crest_db = max(2.0, min(20.0, 15.5 - 7.5 * sustain - 4.0 * drive - 3.5 * attack + 3.0 * (1.0 - decay)))
    stereo_w = max(0.0, min(1.0, 0.08 + 0.85 * width))
    return {
        "centroid_hz": round(centroid_hz, 2),
        "attack_ms": round(attack_ms, 2),
        "sub_ratio": round(sub_ratio, 4),
        "high_ratio": round(high_ratio, 4),
        "crest_db": round(crest_db, 2),
        "stereo_width": round(stereo_w, 4),
    }


def _timbral_distance(meas: dict[str, float], target: dict[str, float]) -> float:
    scales = {
        "centroid_hz": 2000.0,
        "attack_ms": 120.0,
        "sub_ratio": 0.35,
        "high_ratio": 0.30,
        "crest_db": 6.0,
        "stereo_width": 0.40,
    }
    sq = 0.0
    n = 0
    for k, scale in scales.items():
        if k in target and k in meas:
            sq += ((float(meas[k]) - float(target[k])) / scale) ** 2
            n += 1
    return math.sqrt(sq / max(1, n))


def bench_convergence() -> dict[str, Any]:
    """Benchmark open-loop vs closed-loop sound design & multi-track mix convergence."""
    from . import sound_design

    archetypes: list[tuple[str, dict[str, float], dict[str, float]]] = [
        # (intent_name, mismatched_start_params, target_acoustic_features)
        ("plucky_lead", {"filter_cutoff": 0.12, "filter_resonance": 0.05, "amp_attack": 0.72, "amp_decay": 0.85, "amp_sustain": 0.92, "sub_level": 0.70, "drive": 0.05, "stereo_width": 0.15},
         {"centroid_hz": 2100.0, "attack_ms": 6.0, "sub_ratio": 0.15, "high_ratio": 0.30, "crest_db": 13.0, "stereo_width": 0.55}),
        ("warm_pad", {"filter_cutoff": 0.92, "filter_resonance": 0.75, "amp_attack": 0.02, "amp_decay": 0.15, "amp_sustain": 0.10, "sub_level": 0.10, "drive": 0.80, "stereo_width": 0.10},
         {"centroid_hz": 780.0, "attack_ms": 160.0, "sub_ratio": 0.34, "high_ratio": 0.14, "crest_db": 5.5, "stereo_width": 0.82}),
        ("reese_bass", {"filter_cutoff": 0.88, "filter_resonance": 0.10, "amp_attack": 0.55, "amp_decay": 0.20, "amp_sustain": 0.15, "sub_level": 0.08, "drive": 0.05, "stereo_width": 0.12},
         {"centroid_hz": 850.0, "attack_ms": 15.0, "sub_ratio": 0.62, "high_ratio": 0.22, "crest_db": 5.8, "stereo_width": 0.62}),
        ("sub_bass", {"filter_cutoff": 0.85, "filter_resonance": 0.60, "amp_attack": 0.45, "amp_decay": 0.25, "amp_sustain": 0.20, "sub_level": 0.10, "drive": 0.75, "stereo_width": 0.90},
         {"centroid_hz": 320.0, "attack_ms": 8.0, "sub_ratio": 0.72, "high_ratio": 0.07, "crest_db": 7.5, "stereo_width": 0.15}),
        ("brighter", {"filter_cutoff": 0.18, "filter_resonance": 0.10, "amp_attack": 0.25, "amp_decay": 0.50, "amp_sustain": 0.60, "sub_level": 0.55, "drive": 0.10, "stereo_width": 0.35},
         {"centroid_hz": 3400.0, "attack_ms": 18.0, "sub_ratio": 0.18, "high_ratio": 0.48, "crest_db": 9.5, "stereo_width": 0.65}),
    ]

    # Measure current v1.2.1 open-loop reduction using sound_design.plan_shape_sound.
    open_reductions: list[float] = []
    open_regressions = 0
    for intent, start_p, target_feat in archetypes:
        d0 = _timbral_distance(_synth_preview_features(start_p), target_feat)
        mapped = {
            "plugin": "BenchSynth",
            "controls": {
                k: {"idx": idx, "name": k, "group": "filter" if "filter" in k else "amp_env", "value": v}
                for idx, (k, v) in enumerate(start_p.items())
            },
        }
        try:
            plan = sound_design.plan_shape_sound(mapped, intent=intent, amount=0.85)
            after_p = dict(start_p)
            for ch in plan.get("changes") or []:
                after_p[ch["control"]] = float(ch["after"])
            d1 = _timbral_distance(_synth_preview_features(after_p), target_feat)
        except Exception:
            d1 = d0
        if d1 > d0 + 1e-6:
            open_regressions += 1
        open_reductions.append((d0 - d1) / max(d0, 1e-6) * 100.0)

    open_mean_pct = round(sum(open_reductions) / len(open_reductions), 2)

    # Measure closed-loop sound design if available.
    closed_sound_available = False
    closed_mean_pct = open_mean_pct
    closed_non_regression_rate = round(1.0 - open_regressions / len(archetypes), 4)
    try:
        cl_sound = importlib.import_module("fl_studio_mcp.closed_loop_sound")
        converge_fn = getattr(cl_sound, "converge_sound_design", None)
        if callable(converge_fn):
            closed_sound_available = True
            cl_reductions: list[float] = []
            cl_regs = 0
            for intent, start_p, target_feat in archetypes:
                state = dict(start_p)
                d0 = _timbral_distance(_synth_preview_features(state), target_feat)
                controls = {
                    k: {"idx": idx, "name": k, "group": "filter" if "filter" in k else "amp_env", "value": v}
                    for idx, (k, v) in enumerate(start_p.items())
                }
                idx_to_key = {idx: k for idx, k in enumerate(start_p.keys())}

                def _apply(changes: list[dict[str, Any]], _st: dict[str, float] = state, _map: dict[int, str] = idx_to_key) -> None:
                    for c in changes:
                        key = c.get("control") or _map.get(int(c["param"]))
                        if key in _st:
                            _st[key] = max(0.0, min(1.0, float(c["after"])))

                def _audition(_st: dict[str, float] = state) -> dict[str, Any]:
                    return {"ok": True, "silent": False, **_synth_preview_features(_st)}

                converge_fn(
                    controls=controls,
                    target=target_feat,
                    apply_fn=_apply,
                    audition_fn=_audition,
                    max_iterations=8,
                )
                d1 = _timbral_distance(_synth_preview_features(state), target_feat)
                if d1 > d0 + 1e-6:
                    cl_regs += 1
                cl_reductions.append((d0 - d1) / max(d0, 1e-6) * 100.0)
            closed_mean_pct = round(sum(cl_reductions) / len(cl_reductions), 2)
            closed_non_regression_rate = round(1.0 - cl_regs / len(archetypes), 4)
    except ModuleNotFoundError:
        pass

    # Measure closed-loop multi-track mix convergence if available.
    closed_mix_available = False
    multitrack_score_gain = 0.0
    masking_reduction_db = 0.0
    mix_tp_violations = 0
    mix_non_regression_rate = 0.0
    try:
        cl_mix = importlib.import_module("fl_studio_mcp.closed_loop_mix")
        bench_fn = getattr(cl_mix, "run_simulated_mix_benchmark", None)
        if callable(bench_fn):
            mres = bench_fn()
            closed_mix_available = True
            multitrack_score_gain = round(float(mres.get("mean_score_gain", 0.0)), 2)
            masking_reduction_db = round(float(mres.get("mean_masking_reduction_db", 0.0)), 2)
            mix_tp_violations = int(mres.get("true_peak_violations", 0))
            mix_non_regression_rate = round(float(mres.get("non_regression_rate", 0.0)), 4)
    except ModuleNotFoundError:
        pass

    return {
        "pillar": "convergence",
        "closed_sound_available": closed_sound_available,
        "closed_mix_available": closed_mix_available,
        "open_loop_timbral_reduction_pct": open_mean_pct,
        "closed_loop_timbral_reduction_pct": closed_mean_pct,
        "sound_non_regression_rate": closed_non_regression_rate,
        "multitrack_score_gain": multitrack_score_gain,
        "masking_reduction_db": masking_reduction_db,
        "mix_true_peak_violations": mix_tp_violations,
        "mix_non_regression_rate": mix_non_regression_rate,
    }


# ---------------------------------------------------------------------------
# Pillar 3: Neural Audio Intelligence 2.0 Benchmark
# ---------------------------------------------------------------------------

def _build_opaque_sample_corpus(folder: Path, sr: int = 22050) -> list[dict[str, Any]]:
    """Build 36 deterministically synthesized WAV samples with ZERO class hints in filenames."""
    import numpy as np
    from scipy import signal

    rng = np.random.default_rng(2026)
    records: list[dict[str, Any]] = []
    idx = 0

    def _save(arr: Any, label: str) -> None:
        nonlocal idx
        idx += 1
        peak = float(np.max(np.abs(arr))) + 1e-9
        arr = (arr / peak) * 0.85
        path = folder / f"S{idx:03d}.wav"
        _write_mono_wav_float(path, arr, sr=sr)
        records.append({"path": str(path.resolve()), "filename": path.name, "label": label})

    # 1. deep_808 (6 samples): 42-62 Hz long sustaining sine/sub with mild warmth
    for f0 in (41.2, 46.2, 49.0, 55.0, 58.3, 61.7):
        t = np.linspace(0.0, 1.4, int(sr * 1.4), endpoint=False)
        env = np.minimum(1.0, t / 0.006) * np.exp(-t * 1.4)
        sig = np.tanh(1.5 * np.sin(2 * np.pi * f0 * t) + 0.15 * np.sin(4 * np.pi * f0 * t)) * env
        _save(sig, "deep_808")

    # 2. punchy_kick (6 samples): fast pitch drop 160->48 Hz, short punchy decay, high crest
    for f_end in (46.0, 50.0, 52.0, 55.0, 48.0, 54.0):
        t = np.linspace(0.0, 0.35, int(sr * 0.35), endpoint=False)
        freq = f_end + 140.0 * np.exp(-t * 45.0)
        phase = 2 * np.pi * np.cumsum(freq) / sr
        env = np.exp(-t * 15.0)
        click = rng.normal(0.0, 0.25, t.size) * np.exp(-t * 240.0)
        _save(np.sin(phase) * env + click, "punchy_kick")

    # 3. crispy_hihat (6 samples): high-passed (>6.5 kHz) metallic short transient noise
    sos_hp = signal.butter(4, 6500.0 / (sr / 2.0), btype="highpass", output="sos")
    for decay in (35.0, 42.0, 50.0, 28.0, 46.0, 38.0):
        t = np.linspace(0.0, 0.16, int(sr * 0.16), endpoint=False)
        noise = rng.normal(0.0, 1.0, t.size)
        metallic = sum(np.sin(2 * np.pi * f * t) for f in (7100, 8450, 9620)) * 0.25
        sig = signal.sosfilt(sos_hp, noise + metallic) * np.exp(-t * decay)
        _save(sig, "crispy_hihat")

    # 4. dusty_snare (6 samples): 190 Hz body + band-limited dusty mid noise (400-3200 Hz)
    sos_bp = signal.butter(3, [450.0 / (sr / 2.0), 3000.0 / (sr / 2.0)], btype="bandpass", output="sos")
    for body_f in (175.0, 188.0, 200.0, 212.0, 182.0, 196.0):
        t = np.linspace(0.0, 0.28, int(sr * 0.28), endpoint=False)
        body = np.sin(2 * np.pi * body_f * t) * np.exp(-t * 22.0)
        noise = signal.sosfilt(sos_bp, rng.normal(0.0, 1.0, t.size)) * np.exp(-t * 14.0)
        _save(0.75 * body + 0.85 * noise, "dusty_snare")

    # 5. dark_pad (6 samples): slow attack (350 ms), long 2.2 s low-passed rich triad
    sos_lp = signal.butter(4, 720.0 / (sr / 2.0), btype="lowpass", output="sos")
    for root in (220.0, 246.9, 261.6, 293.7, 196.0, 233.1):
        t = np.linspace(0.0, 2.2, int(sr * 2.2), endpoint=False)
        env = np.minimum(1.0, t / 0.40) * np.minimum(1.0, (2.2 - t) / 0.35)
        chord = (
            np.sin(2 * np.pi * root * t)
            + 0.8 * np.sin(2 * np.pi * root * 1.1892 * t)
            + 0.7 * np.sin(2 * np.pi * root * 1.4983 * t)
            + 0.4 * np.sin(2 * np.pi * root * 2.004 * t)
        )
        _save(signal.sosfilt(sos_lp, chord) * env, "dark_pad")

    # 6. bright_lead (6 samples): bright harmonic saw-like tonal lead (1.2 s)
    for root in (523.25, 587.33, 659.25, 698.46, 783.99, 880.0):
        t = np.linspace(0.0, 1.1, int(sr * 1.1), endpoint=False)
        env = np.minimum(1.0, t / 0.015) * np.exp(-t * 1.1)
        sig = sum((1.0 / h) * np.sin(2 * np.pi * root * h * t) for h in range(1, 9)) * env
        _save(sig, "bright_lead")

    return records


def bench_audio_ai() -> dict[str, Any]:
    """Benchmark Crate Digger 2.0 opaque-file IR + stem SI-SDR + stem-to-MIDI MIR accuracy."""
    import numpy as np
    from . import drum_transcribe, sample_library, stem_separation

    sr = 22050
    with tempfile.TemporaryDirectory(prefix="flmcp-bench-audioai-") as td:
        tmp = Path(td)
        corpus_dir = tmp / "opaque_pack"
        corpus_dir.mkdir()
        records = _build_opaque_sample_corpus(corpus_dir, sr=sr)
        label_by_name = {r["filename"]: r["label"] for r in records}

        db_path = tmp / "samples.sqlite"
        sample_library.index_samples(folders=[corpus_dir], db_path=db_path)

        # 12 natural-language producer queries against opaque filenames (S001.wav..S036.wav).
        queries: list[tuple[str, str]] = [
            ("deep subby 808", "deep_808"),
            ("warm sub bass 808", "deep_808"),
            ("punchy dry kick", "punchy_kick"),
            ("tight short kick", "punchy_kick"),
            ("bright crispy hihat", "crispy_hihat"),
            ("short metallic hat", "crispy_hihat"),
            ("dusty vintage snare", "dusty_snare"),
            ("warm lofi snare", "dusty_snare"),
            ("dark lush ambient pad", "dark_pad"),
            ("slow warm pad", "dark_pad"),
            ("bright tonal synth lead", "bright_lead"),
            ("clean harmonic lead", "bright_lead"),
        ]

        recalls: list[float] = []
        mrrs: list[float] = []
        ndcgs: list[float] = []
        latencies_ms: list[float] = []
        for q_text, expected_label in queries:
            t0 = time.perf_counter()
            res = sample_library.search_samples(query=q_text, limit=5, db_path=db_path)
            latencies_ms.append((time.perf_counter() - t0) * 1000.0)
            hits = res.get("results") or []
            rels = [1 if label_by_name.get(h["filename"]) == expected_label else 0 for h in hits[:5]]
            recalls.append(sum(rels) / 5.0)
            rr = 0.0
            for rank, rel in enumerate(rels, start=1):
                if rel:
                    rr = 1.0 / rank
                    break
            mrrs.append(rr)
            dcg = sum(rel / math.log2(rank + 1) for rank, rel in enumerate(rels, start=1))
            idcg = sum(1.0 / math.log2(rank + 1) for rank in range(1, 6))
            ndcgs.append(dcg / idcg if idcg > 0 else 0.0)

        # Audio-to-audio similarity precision@3 (1 anchor per class).
        sim_precs: list[float] = []
        seen_labels: set[str] = set()
        for r in records:
            if r["label"] in seen_labels:
                continue
            seen_labels.add(r["label"])
            sres = sample_library.search_samples(similar_to=r["path"], limit=3, db_path=db_path)
            shits = sres.get("results") or []
            if shits:
                sim_precs.append(sum(1 for h in shits if label_by_name.get(h["filename"]) == r["label"]) / len(shits))
            else:
                sim_precs.append(0.0)

        # Stem separation & stem-to-MIDI synthetic ground-truth benchmark (4 bars @ 120 BPM = 8.0 s).
        dur_sec = 8.0
        n_samp = int(sr * dur_sec)

        # Ground-truth bass: 4 half-bar notes (C2=36, G1=31, A#1=34, F1=29 -> 2.0 s each = 1 bar each).
        gt_bass = [(0.0, 36), (2.0, 43), (4.0, 41), (6.0, 39)]  # C2, G2, F2, D#2 (65..98 Hz)
        bass_sig = np.zeros(n_samp, dtype=np.float64)
        for st_s, midi in gt_bass:
            i0 = int(st_s * sr)
            i1 = min(n_samp, int((st_s + 1.85) * sr))
            seg_t = np.linspace(0.0, (i1 - i0) / sr, i1 - i0, endpoint=False)
            f0 = 440.0 * (2.0 ** ((midi - 69) / 12.0))
            env = np.minimum(1.0, seg_t / 0.015) * np.minimum(1.0, (seg_t[-1] - seg_t + 1e-4) / 0.08)
            bass_sig[i0:i1] += 0.45 * (np.sin(2 * np.pi * f0 * seg_t) + 0.25 * np.sin(4 * np.pi * f0 * seg_t)) * env

        # Ground-truth chords (wide stereo pad): Bar 1-2 C minor (0,3,7), Bar 3-4 F minor (5,8,0).
        gt_chords = [(0.0, 4.0, "C", "minor", (60, 63, 67)), (4.0, 8.0, "F", "minor", (65, 68, 72))]
        other_L = np.zeros(n_samp, dtype=np.float64)
        other_R = np.zeros(n_samp, dtype=np.float64)
        for s0, s1, _r, _q, midis in gt_chords:
            i0, i1 = int(s0 * sr), int(s1 * sr)
            seg_t = np.linspace(0.0, (i1 - i0) / sr, i1 - i0, endpoint=False)
            for idx_m, m in enumerate(midis):
                f0 = 440.0 * (2.0 ** ((m - 69) / 12.0))
                other_L[i0:i1] += 0.14 * np.sin(2 * np.pi * f0 * seg_t)
                other_R[i0:i1] += 0.14 * np.sin(2 * np.pi * f0 * seg_t + 0.7 * (idx_m + 1))

        # Ground-truth drums: quarter-note kicks (0, 0.5, 1.0, ..., 7.5 s).
        gt_kick_times = [i * 0.5 for i in range(16)]
        drums_sig = np.zeros(n_samp, dtype=np.float64)
        for kt in gt_kick_times:
            i0 = int(kt * sr)
            ln = min(int(0.18 * sr), n_samp - i0)
            seg_t = np.linspace(0.0, ln / sr, ln, endpoint=False)
            freq = 52.0 + 130.0 * np.exp(-seg_t * 40.0)
            phase = 2 * np.pi * np.cumsum(freq) / sr
            drums_sig[i0 : i0 + ln] += 0.55 * np.sin(phase) * np.exp(-seg_t * 18.0)

        # Ground-truth center vocal tone (C5=72, D#5=75).
        vocal_sig = np.zeros(n_samp, dtype=np.float64)
        for s0, m in ((0.5, 72), (2.5, 75), (4.5, 77), (6.5, 75)):
            i0, i1 = int(s0 * sr), min(n_samp, int((s0 + 1.2) * sr))
            seg_t = np.linspace(0.0, (i1 - i0) / sr, i1 - i0, endpoint=False)
            f0 = 440.0 * (2.0 ** ((m - 69) / 12.0))
            vocal_sig[i0:i1] += 0.25 * (np.sin(2 * np.pi * f0 * seg_t) + 0.35 * np.sin(4 * np.pi * f0 * seg_t))

        mix_L = bass_sig + other_L + drums_sig + vocal_sig
        mix_R = bass_sig + other_R + drums_sig + vocal_sig
        peak = max(float(np.max(np.abs(mix_L))), float(np.max(np.abs(mix_R))), 1e-6)
        scale = 0.85 / peak
        mix_stereo = np.stack([mix_L * scale, mix_R * scale], axis=1).astype(np.float32)
        mix_wav = _write_stereo_wav_np(tmp / "gt_mix.wav", mix_stereo, sr=sr)

        stems_dir = tmp / "stems"
        sep = stem_separation.separate_stems(mix_wav, output_dir=stems_dir, backend="dsp")
        gt_map = {
            "bass": bass_sig * scale,
            "drums": drums_sig * scale,
            "vocals": vocal_sig * scale,
            "other": 0.5 * (other_L + other_R) * scale,
        }
        sdr_scores: list[float] = []
        for sname, gt_arr in gt_map.items():
            spath = Path(sep["stems"][sname]["path"])
            est_mono, _ = _read_mono_np(spath)
            sdr_scores.append(_si_sdr_db(gt_arr, est_mono))
        mean_sdr = round(sum(sdr_scores) / len(sdr_scores), 2)

        # Drum onset F1 on isolated drum stem (clean GT drum stem).
        drum_gt_wav = _write_mono_wav_float(tmp / "gt_drums.wav", drums_sig * scale, sr=sr)
        dtx = drum_transcribe.transcribe_drum_stem(drum_gt_wav, bpm=120.0)
        est_kick_times = [
            float(n.get("time_sec", float(n.get("time_bars", 0.0)) * 2.0))
            for n in (dtx.get("notes") or [])
            if (n.get("drum") or n.get("part")) == "kick"
        ]
        drum_f1 = _onset_f1(gt_kick_times, est_kick_times, tol_sec=0.06)

        # Bass & Harmonic stem transcription (new in v2.0; 0.0 baseline in v1.2.1).
        bass_f1 = 0.0
        chord_acc = 0.0
        groove_avail = False
        try:
            st_mod = importlib.import_module("fl_studio_mcp.stem_transcription")
            bass_gt_wav = _write_mono_wav_float(tmp / "gt_bass.wav", bass_sig * scale, sr=sr)
            other_gt_wav = _write_stereo_wav_np(
                tmp / "gt_other.wav",
                np.stack([other_L * scale, other_R * scale], axis=1).astype(np.float32),
                sr=sr,
            )
            if callable(getattr(st_mod, "transcribe_bass_stem", None)):
                btx = st_mod.transcribe_bass_stem(bass_gt_wav, bpm=120.0)
                bnotes = btx.get("notes") or []
                matched = 0
                used_b: set[int] = set()
                for gt_t, gt_m in gt_bass:
                    for j, bn in enumerate(bnotes):
                        if j in used_b:
                            continue
                        bt = float(bn.get("time_bars", 0.0)) * 2.0
                        bm = int(bn.get("midi", -1))
                        if abs(bt - gt_t) <= 0.12 and abs(bm - gt_m) <= 1:
                            used_b.add(j)
                            matched += 1
                            break
                if bnotes:
                    p = matched / len(bnotes)
                    r = matched / len(gt_bass)
                    bass_f1 = round((2 * p * r / (p + r)) if (p + r) > 0 else 0.0, 4)

            if callable(getattr(st_mod, "transcribe_harmonic_stem", None)):
                htx = st_mod.transcribe_harmonic_stem(other_gt_wav, bpm=120.0)
                chords = htx.get("chords") or []
                correct = 0
                total_bars = 4
                for bar_i in range(total_bars):
                    expected_root = "C" if bar_i < 2 else "F"
                    expected_qual = "minor"
                    # Find chord covering this bar
                    hit = next(
                        (c for c in chords if float(c.get("start_bar", 0.0)) <= bar_i + 0.5 < float(c.get("end_bar", bar_i + 1.0))),
                        None,
                    )
                    if hit and str(hit.get("root", "")).upper() == expected_root and expected_qual[:3] in str(hit.get("quality", "")).lower():
                        correct += 1
                chord_acc = round(correct / total_bars, 4)

            if callable(getattr(st_mod, "extract_audio_groove", None)):
                gres = st_mod.extract_audio_groove(drum_gt_wav, bpm=120.0)
                groove_avail = bool(gres.get("ok"))
        except ModuleNotFoundError:
            pass

        caps = stem_separation.detect_stem_capabilities()
        bs_roformer_supported = "bs_roformer_available" in caps
        clap_supported = hasattr(sample_library, "detect_clap_capabilities")

        return {
            "pillar": "audio_ai",
            "opaque_recall_at_5": round(sum(recalls) / len(recalls), 4),
            "opaque_mrr": round(sum(mrrs) / len(mrrs), 4),
            "opaque_ndcg_at_5": round(sum(ndcgs) / len(ndcgs), 4),
            "sample_query_latency_ms": round(sum(latencies_ms) / len(latencies_ms), 2),
            "audio_similarity_p_at_3": round(sum(sim_precs) / max(1, len(sim_precs)), 4),
            "clap_supported": clap_supported,
            "bs_roformer_supported": bs_roformer_supported,
            "dsp_mean_si_sdr_db": mean_sdr,
            "drum_onset_f1": drum_f1,
            "bass_note_f1": bass_f1,
            "chord_frame_accuracy": chord_acc,
            "groove_extraction_available": groove_avail,
        }


# ---------------------------------------------------------------------------
# Pillar 4: FL 2026 Script Studio + Authenticated HTTP + Console 3.0 SSE
# ---------------------------------------------------------------------------

def bench_platform_v2() -> dict[str, Any]:
    """Benchmark VFX/PR Script Studio, remote HTTP bearer auth, and Console SSE latency."""
    # 1. FL 2026 Script Studio
    script_studio_avail = False
    templates_count = 0
    sandbox_pass_rate = 0.0
    sim_pass_rate = 0.0
    try:
        studio = importlib.import_module("fl_studio_mcp.fl_script_studio")
        script_studio_avail = True
        templates = studio.list_script_templates()
        templates_count = len(templates)
        if templates_count > 0:
            s_ok = 0
            sim_ok = 0
            for tpl in templates:
                gen = studio.generate_fl_script(tpl["id"])
                val = studio.validate_fl_script(gen["code"], kind=gen["kind"])
                if val.get("ok"):
                    s_ok += 1
                if gen["kind"] == "vfx":
                    sim = studio.simulate_vfx_script(gen["code"])
                else:
                    sim = studio.simulate_piano_roll_script(gen["code"])
                if sim.get("ok"):
                    sim_ok += 1
            sandbox_pass_rate = round(s_ok / templates_count, 4)
            sim_pass_rate = round(sim_ok / templates_count, 4)
    except ModuleNotFoundError:
        pass

    # 2. Remote Streamable HTTP Auth enforcement
    http_auth_avail = False
    http_auth_pass_rate = 0.0
    try:
        http_auth = importlib.import_module("fl_studio_mcp.http_auth")
        from . import server

        http_auth_avail = True
        checks = 0
        passed = 0

        # Check 1: remote bind requires auth unless explicitly bypassed
        checks += 1
        sig = inspect.signature(server.main)
        if "token" in sig.parameters or "allow_insecure_no_auth" in sig.parameters:
            passed += 1

        # Check 2: StaticBearerTokenVerifier rejects missing/wrong token and accepts valid token
        checks += 1
        verifier = http_auth.StaticBearerTokenVerifier(["bench-secret-token-123456"])
        import asyncio

        bad = asyncio.run(verifier.verify_token("wrong-token"))
        good = asyncio.run(verifier.verify_token("bench-secret-token-123456"))
        if bad is None and good is not None:
            passed += 1

        # Check 3: TransportSecuritySettings helper builds strict allowlist
        checks += 1
        if callable(getattr(http_auth, "build_transport_security", None)):
            ts = http_auth.build_transport_security("127.0.0.1", 8765)
            if getattr(ts, "enable_dns_rebinding_protection", False):
                passed += 1

        http_auth_pass_rate = round(passed / max(1, checks), 4)
    except ModuleNotFoundError:
        pass

    # 3. Session Console SSE support & real push latency
    from . import console_server

    console_sse_supported = False
    console_update_latency_ms = float(getattr(console_server, "DEFAULT_POLL_MS", 2500))

    if hasattr(console_server, "SSE_EVENTS_PATH") or "/api/events" in inspect.getsource(console_server):
        srv = console_server.ConsoleServer(host="127.0.0.1", port=0)
        srv.start()
        try:
            url_events = f"{srv.url}/api/events"
            req = urllib.request.Request(
                url_events,
                headers={
                    console_server.TOKEN_HEADER: srv.token,
                    "Accept": "text/event-stream",
                },
            )
            received_at: list[float] = []
            connected = threading.Event()
            error_holder: list[str] = []

            def _reader() -> None:
                try:
                    with urllib.request.urlopen(req, timeout=3.0) as resp:
                        connected.set()
                        for raw_line in resp:
                            line = raw_line.decode("utf-8", errors="replace").strip()
                            if line.startswith("data:"):
                                received_at.append(time.perf_counter())
                                if len(received_at) >= 2:
                                    break
                except Exception as exc:
                    error_holder.append(str(exc))
                    connected.set()

            th = threading.Thread(target=_reader, daemon=True)
            th.start()
            connected.wait(timeout=2.0)
            time.sleep(0.05)
            notify_fn = getattr(srv, "notify_state_changed", None)
            t_trigger = time.perf_counter()
            if callable(notify_fn):
                notify_fn("bench_ping")
            th.join(timeout=2.5)
            if len(received_at) >= 2 and not error_holder:
                console_sse_supported = True
                console_update_latency_ms = round(max(0.1, (received_at[1] - t_trigger) * 1000.0), 2)
            elif len(received_at) == 1 and not error_holder:
                console_sse_supported = True
                console_update_latency_ms = round(max(0.1, (received_at[0] - t_trigger) * 1000.0), 2)
        except Exception:
            pass
        finally:
            srv.stop()

    return {
        "pillar": "platform_v2",
        "script_studio_available": script_studio_avail,
        "script_templates_count": templates_count,
        "script_sandbox_pass_rate": sandbox_pass_rate,
        "script_simulation_pass_rate": sim_pass_rate,
        "http_auth_available": http_auth_avail,
        "http_auth_pass_rate": http_auth_pass_rate,
        "console_sse_supported": console_sse_supported,
        "console_update_latency_ms": console_update_latency_ms,
    }


# ---------------------------------------------------------------------------
# Pillar 5: FLBench, Agent Eval & Compact UX Footprint Benchmark
# ---------------------------------------------------------------------------

def bench_ux_eval() -> dict[str, Any]:
    """Benchmark FLBench coverage, Agent Trajectory Eval coverage, schema footprint & JS tests."""
    from anyio import run as anyio_run

    from . import agent_eval, flbench
    from .server import build_app

    # 1. FLBench (runs fully isolated with FLMCP_PERSIST_STATE=0)
    fb = flbench.run_flbench()
    flbench_passed = int(fb.get("passed", 0))
    flbench_total = int(fb.get("total", 0))

    # 2. Agent Eval offline trajectories
    ae = agent_eval.run_offline_trajectories()
    ae_passed = int(ae.get("passed", 0))
    ae_total = int(ae.get("total", 0))

    # 3. Compact vs Flat schema footprint
    old_ts = os.environ.get("FLMCP_TOOLSETS")
    old_ps = os.environ.get("FLMCP_PERSIST_STATE")
    try:
        os.environ["FLMCP_PERSIST_STATE"] = "0"
        os.environ["FLMCP_TOOLSETS"] = "compact"
        app_c = build_app()
        tools_c = anyio_run(app_c.list_tools)
        compact_chars = sum(len(json.dumps(t.model_dump(), default=str)) for t in tools_c)

        os.environ["FLMCP_TOOLSETS"] = "all"
        app_a = build_app()
        tools_a = anyio_run(app_a.list_tools)
        flat_chars = sum(len(json.dumps(t.model_dump(), default=str)) for t in tools_a)
    finally:
        if old_ts is None:
            os.environ.pop("FLMCP_TOOLSETS", None)
        else:
            os.environ["FLMCP_TOOLSETS"] = old_ts
        if old_ps is None:
            os.environ.pop("FLMCP_PERSIST_STATE", None)
        else:
            os.environ["FLMCP_PERSIST_STATE"] = old_ps

    reduction_pct = round((1.0 - compact_chars / max(1, flat_chars)) * 100.0, 2)

    # 4. Node.js Session Console test count (if node is available)
    js_tests_passed = 0
    js_test_file = Path(__file__).resolve().parents[2] / "tests" / "js" / "session_console.test.mjs"
    if js_test_file.is_file():
        try:
            proc = subprocess.run(
                ["node", "--test", str(js_test_file)],
                capture_output=True,
                text=True,
                timeout=30,
            )
            if proc.returncode == 0:
                m = re.search(r"pass\s+(\d+)", proc.stdout + "\n" + proc.stderr)
                if m:
                    js_tests_passed = int(m.group(1))
        except (FileNotFoundError, subprocess.SubprocessError):
            pass

    return {
        "pillar": "ux_eval",
        "flbench_passed": flbench_passed,
        "flbench_total": flbench_total,
        "flbench_pass_rate": round(flbench_passed / max(1, flbench_total), 4),
        "agent_eval_passed": ae_passed,
        "agent_eval_total": ae_total,
        "compact_tool_count": len(tools_c),
        "flat_tool_count": len(tools_a),
        "compact_schema_chars": compact_chars,
        "schema_reduction_pct": reduction_pct,
        "js_console_tests_passed": js_tests_passed,
    }


# ---------------------------------------------------------------------------
# Suite runner + Before/After comparison engine
# ---------------------------------------------------------------------------

_RUNNERS = {
    "preview": bench_preview,
    "convergence": bench_convergence,
    "audio_ai": bench_audio_ai,
    "platform_v2": bench_platform_v2,
    "ux_eval": bench_ux_eval,
}


def run_benchmark_suite(pillars: list[str] | tuple[str, ...] | None = None) -> dict[str, Any]:
    """Execute the quantitative benchmark suite and return a structured JSON report."""
    selected = tuple(pillars) if pillars else ALL_PILLARS
    unknown = [p for p in selected if p not in _RUNNERS]
    if unknown:
        raise ValueError(f"Unknown benchmark pillar(s): {unknown}. Expected subset of {ALL_PILLARS}")

    old_persist = os.environ.get("FLMCP_PERSIST_STATE")
    os.environ["FLMCP_PERSIST_STATE"] = "0"
    t0 = time.perf_counter()
    results: dict[str, Any] = {}
    try:
        for name in selected:
            pt0 = time.perf_counter()
            data = _RUNNERS[name]()
            data["duration_sec"] = round(time.perf_counter() - pt0, 3)
            results[name] = data
    finally:
        if old_persist is None:
            os.environ.pop("FLMCP_PERSIST_STATE", None)
        else:
            os.environ["FLMCP_PERSIST_STATE"] = old_persist

    return {
        "schema_version": 1,
        "flmcp_version": __version__,
        "platform": sys.platform,
        "python": f"{sys.version_info.major}.{sys.version_info.minor}.{sys.version_info.micro}",
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "total_duration_sec": round(time.perf_counter() - t0, 3),
        "pillars": results,
    }


# Metrics where LOWER is better (all other numeric metrics default to HIGHER is better).
_LOWER_IS_BETTER: frozenset[str] = frozenset({
    "render_8bar_ms",
    "sample_query_latency_ms",
    "console_update_latency_ms",
    "compact_schema_chars",
    "mix_true_peak_violations",
})


def compare_reports(baseline: dict[str, Any], current: dict[str, Any]) -> list[dict[str, Any]]:
    """Compute metric-by-metric Before -> After deltas between two benchmark reports."""
    rows: list[dict[str, Any]] = []
    b_pillars = baseline.get("pillars") or {}
    c_pillars = current.get("pillars") or {}
    for pname in ALL_PILLARS:
        if pname not in b_pillars and pname not in c_pillars:
            continue
        bp = b_pillars.get(pname) or {}
        cp = c_pillars.get(pname) or {}
        keys = [k for k in cp.keys() if k not in ("pillar", "duration_sec", "note")]
        for k in keys:
            bv = bp.get(k)
            cv = cp.get(k)
            delta: Any = None
            status = "unchanged"
            if isinstance(bv, bool) or isinstance(cv, bool):
                if bv != cv:
                    status = "improved" if bool(cv) and not bool(bv) else "regressed"
                delta = f"{bv} -> {cv}"
            elif isinstance(cv, (int, float)) and isinstance(bv, (int, float)):
                diff = round(float(cv) - float(bv), 4)
                delta = diff
                if abs(diff) > 1e-6:
                    if k in _LOWER_IS_BETTER:
                        status = "improved" if diff < 0 else "regressed"
                    else:
                        status = "improved" if diff > 0 else "regressed"
            elif bv is None and cv is not None:
                delta = f"N/A -> {cv}"
                status = "improved"
            rows.append({
                "pillar": pname,
                "metric": k,
                "before": bv,
                "after": cv,
                "delta": delta,
                "status": status,
            })
    return rows


def format_comparison_markdown(baseline: dict[str, Any], current: dict[str, Any]) -> str:
    """Format a Markdown Before vs After scoreboard table."""
    rows = compare_reports(baseline, current)
    lines = [
        f"## fLMCP Quantitative Benchmark Scoreboard (`{baseline.get('flmcp_version')}` -> `{current.get('flmcp_version')}`)",
        "",
        "| Pillar | Metric | Before | After | Delta | Status |",
        "| --- | --- | ---: | ---: | ---: | --- |",
    ]
    badge = {"improved": "UP", "regressed": "DOWN", "unchanged": "="}
    for r in rows:
        b_str = "N/A" if r["before"] is None else str(r["before"])
        a_str = "N/A" if r["after"] is None else str(r["after"])
        d_str = "-" if r["delta"] is None else (f"+{r['delta']}" if isinstance(r["delta"], (int, float)) and r["delta"] > 0 else str(r["delta"]))
        lines.append(f"| `{r['pillar']}` | `{r['metric']}` | `{b_str}` | `{a_str}` | `{d_str}` | **{badge[r['status']]}** |")
    return "\n".join(lines)
