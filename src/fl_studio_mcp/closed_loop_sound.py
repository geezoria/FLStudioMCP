"""Closed-loop audio-guided sound design optimizer for FL Studio synths & FX.

Iteratively drives a synthesizer's semantic controls toward an acoustic target
(a named musical archetype, a relative sculpting intent, explicit numeric target
features, or a reference WAV file) using live or simulated audition feedback:

  Baseline Audition -> Phase A Physics-Guided Levenberg-Marquardt Step ->
  Phase B Online Sparse-Broyden / Coordinate-Secant Refinement ->
  Strict Non-Regression Rollback to Best Checkpoint.

Pure standard library at import time (lazy-imports ``numpy`` / ``soundfile`` only
when inspecting stereo reference WAV files) so ``tests/test_lazy_imports.py``
stays 100% green. Python 3.10+ compatible. Never prints to stdout.
"""

from __future__ import annotations

import io
import logging
import math
import random
import re
import struct
import wave
from pathlib import Path
from typing import Any, Callable, Iterable, Mapping

from . import path_guard

log = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Acoustic feature schema & normalization scales (aligned with bench_suite)
# ---------------------------------------------------------------------------

TIMBRAL_METRICS: tuple[str, ...] = (
    "centroid_hz",
    "attack_ms",
    "sub_ratio",
    "high_ratio",
    "crest_db",
    "stereo_width",
    "spectral_peakiness",
)

TIMBRAL_SCALES: dict[str, float] = {
    "centroid_hz": 2000.0,
    "attack_ms": 120.0,
    "sub_ratio": 0.35,
    "high_ratio": 0.30,
    "crest_db": 6.0,
    "stereo_width": 0.40,
    "spectral_peakiness": 0.25,
}

_METRIC_BOUNDS: dict[str, tuple[float, float]] = {
    "centroid_hz": (40.0, 14000.0),
    "attack_ms": (0.5, 2000.0),
    "sub_ratio": (0.0, 1.0),
    "high_ratio": (0.0, 1.0),
    "crest_db": (0.5, 30.0),
    "stereo_width": (0.0, 1.0),
    "spectral_peakiness": (0.0, 1.0),
}

# ---------------------------------------------------------------------------
# Calibrated acoustic target profiles (absolute archetypes & relative intents)
# ---------------------------------------------------------------------------

SOUND_TARGET_PROFILES: dict[str, dict[str, Any]] = {
    "plucky_lead": {
        "mode": "absolute",
        "description": "Fast transient pluck lead with crisp upper mids, low sub weight, and high crest.",
        "centroid_hz": 2100.0,
        "attack_ms": 6.0,
        "sub_ratio": 0.15,
        "high_ratio": 0.30,
        "crest_db": 13.0,
        "stereo_width": 0.55,
        "spectral_peakiness": 0.28,
    },
    "warm_pad": {
        "mode": "absolute",
        "description": "Slow-blooming warm wide pad with gentle highs, sustained body, and low crest.",
        "centroid_hz": 780.0,
        "attack_ms": 160.0,
        "sub_ratio": 0.34,
        "high_ratio": 0.14,
        "crest_db": 5.5,
        "stereo_width": 0.82,
        "spectral_peakiness": 0.22,
    },
    "reese_bass": {
        "mode": "absolute",
        "description": (
            "Moving detuned Reese bass with mono-safe low-end balance; for wide club basses, "
            "pair `reese_mid` (wide >120 Hz) over `sub_pure` (mono <120 Hz) or mono-sum below 120 Hz."
        ),
        "recommended_layers": ["reese_mid", "sub_pure"],
        "centroid_hz": 850.0,
        "attack_ms": 15.0,
        "sub_ratio": 0.56,
        "high_ratio": 0.22,
        "crest_db": 6.0,
        "stereo_width": 0.38,
        "spectral_peakiness": 0.26,
    },
    "reese_mid": {
        "mode": "absolute",
        "description": (
            "Wide detuned mid-bass Reese layer high-passed above ~120 Hz to layer cleanly "
            "over a dedicated mono `sub_pure` foundation."
        ),
        "centroid_hz": 1150.0,
        "attack_ms": 15.0,
        "sub_ratio": 0.20,
        "high_ratio": 0.24,
        "crest_db": 6.8,
        "stereo_width": 0.72,
        "spectral_peakiness": 0.30,
    },
    "sub_pure": {
        "mode": "absolute",
        "description": (
            "Pure phase-locked mono sub-bass foundation anchored below 100 Hz with minimal "
            "upper harmonics and near-zero stereo width for club mono translation."
        ),
        "centroid_hz": 260.0,
        "attack_ms": 8.0,
        "sub_ratio": 0.76,
        "high_ratio": 0.07,
        "crest_db": 7.5,
        "stereo_width": 0.08,
        "spectral_peakiness": 0.14,
    },
    "sub_bass": {
        "mode": "absolute",
        "description": "Focused mono sub-bass anchored below 100 Hz with minimal upper harmonics.",
        "centroid_hz": 320.0,
        "attack_ms": 8.0,
        "sub_ratio": 0.72,
        "high_ratio": 0.07,
        "crest_db": 7.5,
        "stereo_width": 0.15,
        "spectral_peakiness": 0.16,
    },
    "bright_lead": {
        "mode": "absolute",
        "description": "Cutting, harmonic-rich bright synth lead with assertive presence and air.",
        "centroid_hz": 3600.0,
        "attack_ms": 10.0,
        "sub_ratio": 0.10,
        "high_ratio": 0.52,
        "crest_db": 10.5,
        "stereo_width": 0.65,
        "spectral_peakiness": 0.28,
    },
    "dark_pad": {
        "mode": "absolute",
        "description": "Deep, moody dark ambient pad with slow swell, rolled-off highs, and wide stereo field.",
        "centroid_hz": 480.0,
        "attack_ms": 240.0,
        "sub_ratio": 0.42,
        "high_ratio": 0.08,
        "crest_db": 5.0,
        "stereo_width": 0.85,
        "spectral_peakiness": 0.20,
    },
    "punchy_bass": {
        "mode": "absolute",
        "description": "Tight, percussive mono-focused bass with fast attack, strong sub, and snappy transient crest.",
        "centroid_hz": 620.0,
        "attack_ms": 5.0,
        "sub_ratio": 0.65,
        "high_ratio": 0.14,
        "crest_db": 12.5,
        "stereo_width": 0.20,
        "spectral_peakiness": 0.24,
    },
    "supersaw": {
        "mode": "absolute",
        "description": "Wide detuned festival supersaw lead with bright upper shimmer, dense sustained body, and expansive stereo width.",
        "centroid_hz": 3200.0,
        "attack_ms": 8.0,
        "sub_ratio": 0.14,
        "high_ratio": 0.46,
        "crest_db": 7.5,
        "stereo_width": 0.84,
        "spectral_peakiness": 0.22,
    },
    "acid_303": {
        "mode": "absolute",
        "description": "Squelchy high-resonance TB-303 acid line with pronounced resonant spectral peakiness, snappy attack, and tight mono focus.",
        "centroid_hz": 1650.0,
        "attack_ms": 4.0,
        "sub_ratio": 0.26,
        "high_ratio": 0.34,
        "crest_db": 11.5,
        "stereo_width": 0.18,
        "spectral_peakiness": 0.78,
    },
    "neuro_growl": {
        "mode": "absolute",
        "description": "Aggressive DnB/dubstep neuro growl with strong mid-band resonant peakiness, saturated harmonics, and controlled low-end width.",
        "centroid_hz": 1550.0,
        "attack_ms": 6.0,
        "sub_ratio": 0.36,
        "high_ratio": 0.34,
        "crest_db": 6.8,
        "stereo_width": 0.42,
        "spectral_peakiness": 0.58,
    },
    "wobble_sub": {
        "mode": "absolute",
        "description": "Mono-locked dubstep/DnB wobble sub-bass with deep low-end anchor and moderate resonant filter peakiness.",
        "centroid_hz": 520.0,
        "attack_ms": 8.0,
        "sub_ratio": 0.66,
        "high_ratio": 0.14,
        "crest_db": 7.2,
        "stereo_width": 0.12,
        "spectral_peakiness": 0.44,
    },
    "sub_drop": {
        "mode": "absolute",
        "description": "Deep mono cinematic/EDM sub-bass impact drop with instant transient onset, heavy sub weight, and clean low Q.",
        "centroid_hz": 220.0,
        "attack_ms": 3.0,
        "sub_ratio": 0.80,
        "high_ratio": 0.06,
        "crest_db": 6.5,
        "stereo_width": 0.08,
        "spectral_peakiness": 0.14,
    },
    "chord_stab": {
        "mode": "absolute",
        "description": "Punchy house/techno chord stab with instant attack, snappy transient crest, crisp upper mids, and moderate stereo width.",
        "centroid_hz": 1750.0,
        "attack_ms": 4.0,
        "sub_ratio": 0.22,
        "high_ratio": 0.32,
        "crest_db": 12.0,
        "stereo_width": 0.62,
        "spectral_peakiness": 0.30,
    },
    "brighter": {
        "mode": "relative",
        "description": "Increase spectral centroid and upper harmonic presence while trimming excess sub mud.",
        "centroid_hz": 3400.0,
        "attack_ms": 18.0,
        "sub_ratio": 0.18,
        "high_ratio": 0.48,
        "crest_db": 9.5,
        "stereo_width": 0.65,
        "spectral_peakiness": 0.28,
        "relative_ops": {
            "centroid_hz": ("mul_add", 1.55, 500.0, 400.0, 7200.0),
            "high_ratio": ("add", 0.20, 0.05, 0.82),
            "sub_ratio": ("add", -0.08, 0.03, 0.85),
        },
        "focus_weights": {
            "centroid_hz": 2.0,
            "high_ratio": 2.0,
            "sub_ratio": 1.0,
            "attack_ms": 0.4,
            "crest_db": 0.5,
            "stereo_width": 0.4,
            "spectral_peakiness": 0.4,
        },
    },
    "darker": {
        "mode": "relative",
        "description": "Pull back spectral centroid and high-frequency energy for a warmer, darker timbre.",
        "centroid_hz": 520.0,
        "attack_ms": 35.0,
        "sub_ratio": 0.46,
        "high_ratio": 0.09,
        "crest_db": 8.0,
        "stereo_width": 0.45,
        "spectral_peakiness": 0.20,
        "relative_ops": {
            "centroid_hz": ("mul_add", 0.52, -120.0, 140.0, 4500.0),
            "high_ratio": ("add", -0.18, 0.02, 0.70),
            "sub_ratio": ("add", 0.10, 0.05, 0.88),
        },
        "focus_weights": {
            "centroid_hz": 2.0,
            "high_ratio": 2.0,
            "sub_ratio": 1.0,
            "attack_ms": 0.4,
            "crest_db": 0.5,
            "stereo_width": 0.4,
            "spectral_peakiness": 0.4,
        },
    },
    "snappier": {
        "mode": "relative",
        "description": "Sharpen transient onset and increase dynamic crest factor for tighter punch.",
        "centroid_hz": 1900.0,
        "attack_ms": 4.0,
        "sub_ratio": 0.22,
        "high_ratio": 0.28,
        "crest_db": 14.0,
        "stereo_width": 0.45,
        "spectral_peakiness": 0.28,
        "relative_ops": {
            "attack_ms": ("mul_add", 0.28, 0.0, 2.0, 18.0),
            "crest_db": ("add", 3.8, 5.0, 18.0),
            "high_ratio": ("add", 0.06, 0.05, 0.80),
        },
        "focus_weights": {
            "attack_ms": 2.2,
            "crest_db": 2.2,
            "high_ratio": 1.0,
            "centroid_hz": 0.6,
            "sub_ratio": 0.4,
            "stereo_width": 0.3,
            "spectral_peakiness": 0.4,
        },
    },
    "wider": {
        "mode": "relative",
        "description": "Expand stereo image width while preserving tonal core and transient shape.",
        "centroid_hz": 1500.0,
        "attack_ms": 25.0,
        "sub_ratio": 0.22,
        "high_ratio": 0.25,
        "crest_db": 8.5,
        "stereo_width": 0.86,
        "spectral_peakiness": 0.25,
        "relative_ops": {
            "stereo_width": ("add", 0.32, 0.15, 0.92),
        },
        "focus_weights": {
            "stereo_width": 3.0,
            "centroid_hz": 0.5,
            "attack_ms": 0.4,
            "sub_ratio": 0.4,
            "high_ratio": 0.5,
            "crest_db": 0.4,
            "spectral_peakiness": 0.4,
        },
    },
    "tighter_bass": {
        "mode": "relative",
        "description": "Focus low-end weight in mono with fast onset, strong sub anchor, and controlled crest.",
        "centroid_hz": 420.0,
        "attack_ms": 6.0,
        "sub_ratio": 0.68,
        "high_ratio": 0.09,
        "crest_db": 11.5,
        "stereo_width": 0.15,
        "spectral_peakiness": 0.20,
        "relative_ops": {
            "stereo_width": ("mul_add", 0.35, -0.05, 0.08, 0.22),
            "attack_ms": ("mul_add", 0.35, 0.0, 2.0, 16.0),
            "sub_ratio": ("add", 0.14, 0.35, 0.88),
            "crest_db": ("add", 2.5, 6.0, 16.0),
            "centroid_hz": ("mul_add", 0.72, 0.0, 180.0, 1200.0),
        },
        "focus_weights": {
            "sub_ratio": 2.0,
            "stereo_width": 2.0,
            "attack_ms": 1.6,
            "crest_db": 1.4,
            "centroid_hz": 1.2,
            "high_ratio": 0.8,
            "spectral_peakiness": 0.4,
        },
    },
}

_INTENT_ALIASES: dict[str, str] = {
    "pluck": "plucky_lead",
    "pluck_lead": "plucky_lead",
    "pluck_arp": "plucky_lead",
    "fm_pluck": "plucky_lead",
    "pad_swell": "warm_pad",
    "tight_808": "sub_bass",
    "808": "sub_bass",
    "dark_808": "sub_pure",
    "sub": "sub_bass",
    "sub_heavy": "tighter_bass",
    "punchier": "snappier",
    "warmer": "darker",
    "lush": "warm_pad",
    "reese": "reese_bass",
    "wide_reese": "reese_mid",
    "pure_sub": "sub_pure",
    "clean_sub": "sub_pure",
    "mono_sub": "sub_pure",
    "supersaw_lead": "supersaw",
    "super_saw": "supersaw",
    "acid": "acid_303",
    "303": "acid_303",
    "neuro": "neuro_growl",
    "neuro_reese": "neuro_growl",
    "growl": "neuro_growl",
    "stab": "chord_stab",
    "house_stab": "chord_stab",
    "wobble": "wobble_sub",
    "wobble_bass": "wobble_sub",
    "sub_boom": "sub_drop",
    "808_drop": "sub_drop",
}

# ---------------------------------------------------------------------------
# Control ontology aliases & prior acoustic physics Jacobian
# ---------------------------------------------------------------------------
# Maps both `sound_design.py` and `plugin_semantics` control names to a unified
# acoustic role key used for the prior physics Jacobian and sparse Broyden mask.

_CONTROL_ROLE_ALIASES: dict[str, str] = {
    "filter_cutoff": "filter_cutoff",
    "cutoff": "filter_cutoff",
    "lowpass_hz": "filter_cutoff",
    "filter_resonance": "filter_resonance",
    "resonance": "filter_resonance",
    "amp_attack": "amp_attack",
    "env_attack": "amp_attack",
    "attack_ms": "amp_attack",
    "amp_decay": "amp_decay",
    "env_decay": "amp_decay",
    "amp_sustain": "amp_sustain",
    "env_sustain": "amp_sustain",
    "amp_release": "amp_release",
    "env_release": "amp_release",
    "sub_level": "sub_level",
    "drive": "drive",
    "filter_drive": "drive",
    "saturation": "drive",
    "stereo_width": "stereo_width",
    "osc_detune": "osc_detune",
    "detune": "osc_detune",
    "chorus_mix": "chorus_mix",
    "reverb_mix": "reverb_mix",
    "wet": "reverb_mix",
    "mix": "reverb_mix",
    "noise_level": "noise_level",
    "filter_env_amt": "filter_env_amt",
    "filter_env_amount": "filter_env_amt",
    "highpass_hz": "highpass_hz",
    "wt_pos": "osc_wavetable",
    "osc_wavetable": "osc_wavetable",
    "wt_warp": "wt_warp",
    "fm_amount": "fm_amount",
}

# Prior normalized partial derivatives: d(metric / TIMBRAL_SCALES[metric]) / d(control_0_to_1)
# General physical order-of-magnitude synth sensitivities (not tuned to any single plugin).
_PHYSICS_JACOBIAN_PRIORS: dict[str, dict[str, float]] = {
    "filter_cutoff": {
        "centroid_hz": +2.20,
        "high_ratio": +1.70,
        "sub_ratio": -0.65,
    },
    "osc_wavetable": {
        "centroid_hz": +0.75,
        "high_ratio": +0.65,
    },
    "wt_warp": {
        "centroid_hz": +0.60,
        "high_ratio": +0.70,
    },
    "fm_amount": {
        "centroid_hz": +0.95,
        "high_ratio": +1.10,
        "sub_ratio": -0.25,
    },
    "filter_resonance": {
        "centroid_hz": +0.25,
        "high_ratio": +0.35,
        "spectral_peakiness": +3.20,
    },
    "amp_attack": {
        "attack_ms": +2.60,
        "crest_db": -0.55,
    },
    "amp_decay": {
        "crest_db": -0.50,
    },
    "amp_sustain": {
        "crest_db": -1.25,
        "sub_ratio": +0.22,
    },
    "amp_release": {
        "crest_db": -0.35,
    },
    "sub_level": {
        "sub_ratio": +1.90,
        "centroid_hz": -0.15,
    },
    "drive": {
        "centroid_hz": +0.48,
        "high_ratio": +0.72,
        "crest_db": -0.65,
        "spectral_peakiness": -0.24,
    },
    "stereo_width": {
        "stereo_width": +2.10,
    },
    "osc_detune": {
        "stereo_width": +0.85,
        "centroid_hz": +0.15,
    },
    "chorus_mix": {
        "stereo_width": +1.10,
    },
    "reverb_mix": {
        "stereo_width": +0.75,
        "crest_db": -0.40,
    },
    "noise_level": {
        "centroid_hz": +0.60,
        "high_ratio": +0.90,
    },
    "filter_env_amt": {
        "centroid_hz": +0.45,
        "crest_db": +0.45,
    },
    "highpass_hz": {
        "sub_ratio": -1.60,
        "centroid_hz": +0.75,
    },
}


# ---------------------------------------------------------------------------
# Pure-stdlib helpers
# ---------------------------------------------------------------------------

def _clamp(value: float, lo: float, hi: float) -> float:
    return max(lo, min(hi, float(value)))


def _is_finite_number(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(float(value))


def _normalize_key(raw: str) -> str:
    return re.sub(r"[\s\-]+", "_", str(raw or "").strip().lower()).strip("_")


def _canonical_role(ctrl_key: str) -> str:
    norm = _normalize_key(ctrl_key)
    return _CONTROL_ROLE_ALIASES.get(norm, norm)


def _infer_control_group_candidates(key: str, role: str) -> tuple[str, set[str]]:
    """Infer canonical control group (plus all matching group aliases) from ontology tables."""
    from .plugin_semantics import SEMANTIC_CONTROLS
    from .sound_design import CONTROL_GROUPS

    norm_key = _normalize_key(key)
    norm_role = _normalize_key(role)

    candidates: list[str] = []

    def _collect(lookup_key: str) -> None:
        sem_entry = SEMANTIC_CONTROLS.get(lookup_key)
        if isinstance(sem_entry, Mapping):
            g = str(sem_entry.get("group") or "").strip().lower()
            if g and g not in candidates:
                candidates.append(g)
        sd_group = CONTROL_GROUPS.get(lookup_key)
        if isinstance(sd_group, str):
            g = sd_group.strip().lower()
            if g and g not in candidates:
                candidates.append(g)

    for direct_key in (key, norm_key):
        _collect(direct_key)
    if not candidates and norm_role:
        _collect(norm_role)

    primary = candidates[0] if candidates else "other"
    return primary, {_normalize_key(g) for g in candidates} | {_normalize_key(primary)}


def _solve_linear_system(a_in: list[list[float]], b_in: list[float]) -> list[float]:
    """Solve ``A x = b`` via Gaussian elimination with partial pivoting (pure stdlib)."""
    n = len(b_in)
    if n == 0:
        return []
    a = [list(row) for row in a_in]
    b = list(b_in)
    for col in range(n):
        pivot_row = col
        pivot_abs = abs(a[col][col])
        for r in range(col + 1, n):
            val = abs(a[r][col])
            if val > pivot_abs:
                pivot_abs = val
                pivot_row = r
        if pivot_abs < 1e-12:
            continue
        if pivot_row != col:
            a[col], a[pivot_row] = a[pivot_row], a[col]
            b[col], b[pivot_row] = b[pivot_row], b[col]
        piv = a[col][col]
        for r in range(col + 1, n):
            factor = a[r][col] / piv
            if factor == 0.0:
                continue
            for c in range(col, n):
                a[r][c] -= factor * a[col][c]
            b[r] -= factor * b[col]
    x = [0.0] * n
    for r in range(n - 1, -1, -1):
        diag = a[r][r]
        if abs(diag) < 1e-12:
            x[r] = 0.0
            continue
        acc = b[r]
        for c in range(r + 1, n):
            acc -= a[r][c] * x[c]
        x[r] = acc / diag
    return x


def _matvec(m: list[list[float]], v: list[float]) -> list[float]:
    return [sum(row[j] * v[j] for j in range(len(v))) for row in m]


def _dot(a: list[float], b: list[float]) -> float:
    return sum(x * y for x, y in zip(a, b))


def _norm2(v: list[float]) -> float:
    return math.sqrt(sum(x * x for x in v))


# ---------------------------------------------------------------------------
# Reference WAV timbre & stereo-width extraction (lazy audio imports)
# ---------------------------------------------------------------------------

def _measure_wav_stereo_width(path: Path, max_seconds: float = 12.0) -> float:
    """Measure normalized Side/Mid stereo width in ``[0.0, 1.0]`` from a WAV/audio file."""
    # Prefer soundfile + numpy lazily when installed (supports WAV/FLAC/OGG/MP3 + FL Ogg-in-WAV).
    def _width_from_soundfile(source: Any, np_mod: Any, sf_mod: Any) -> float:
        with sf_mod.SoundFile(source) as fh:
            if fh.channels < 2:
                return 0.0
            n_read = min(fh.frames, int(fh.samplerate * max_seconds))
            data = fh.read(n_read, dtype="float64", always_2d=True)
        if data.size == 0 or data.shape[1] < 2:
            return 0.0
        with np_mod.errstate(all="ignore"):
            left = np_mod.where(np_mod.isfinite(data[:, 0]) & (np_mod.abs(data[:, 0]) >= 1e-15), data[:, 0], 0.0)
            right = np_mod.where(np_mod.isfinite(data[:, 1]) & (np_mod.abs(data[:, 1]) >= 1e-15), data[:, 1], 0.0)
            mid = 0.5 * (left + right)
            side = 0.5 * (left - right)
            mid_pwr = float(np_mod.mean(mid * mid))
            side_pwr = float(np_mod.mean(side * side))
        if not math.isfinite(mid_pwr) or mid_pwr <= 1e-12:
            return 1.0 if (math.isfinite(side_pwr) and side_pwr > 1e-12) else 0.0
        if not math.isfinite(side_pwr) or side_pwr <= 0.0:
            return 0.0
        return round(_clamp(math.sqrt(side_pwr / mid_pwr), 0.0, 1.0), 4)

    have_sf = False
    np_mod: Any = None
    sf_mod: Any = None
    try:
        import numpy as np
        import soundfile as sf

        np_mod = np
        sf_mod = sf
        have_sf = True
    except Exception:
        have_sf = False

    if have_sf:
        try:
            return _width_from_soundfile(str(path), np_mod, sf_mod)
        except Exception:
            pass
        # FL Studio factory Packs store `.wav` samples as Ogg-Vorbis-in-WAV (0x674F / 0x6750).
        try:
            from .sample_library import _extract_embedded_ogg

            ogg_bytes = _extract_embedded_ogg(path)
            if ogg_bytes is not None:
                return _width_from_soundfile(io.BytesIO(ogg_bytes), np_mod, sf_mod)
        except Exception:
            pass

    # Pure-stdlib PCM WAV fallback.
    try:
        with wave.open(str(path), "rb") as wf:
            ch = wf.getnchannels()
            sw = wf.getsampwidth()
            sr = wf.getframerate()
            if ch < 2 or sr <= 0:
                return 0.0
            read_frames = min(wf.getnframes(), int(sr * max_seconds))
            raw = wf.readframes(read_frames)
    except (wave.Error, OSError):
        return 0.0

    frame_bytes = ch * sw
    frame_count = len(raw) // frame_bytes if frame_bytes > 0 else 0
    if frame_count <= 0:
        return 0.0
    stride = max(1, frame_count // 48000)
    mid_acc = 0.0
    side_acc = 0.0
    samples_used = 0
    for i in range(0, frame_count, stride):
        off = i * frame_bytes
        if sw == 2:
            lv = struct.unpack_from("<h", raw, off)[0] / 32768.0
            rv = struct.unpack_from("<h", raw, off + 2)[0] / 32768.0
        elif sw == 1:
            lv = (raw[off] - 128) / 128.0
            rv = (raw[off + 1] - 128) / 128.0
        elif sw == 3:
            b0, b1, b2 = raw[off : off + 3]
            l_int = b0 | (b1 << 8) | (b2 << 16)
            if l_int & 0x800000:
                l_int -= 0x1000000
            r0, r1, r2 = raw[off + 3 : off + 6]
            r_int = r0 | (r1 << 8) | (r2 << 16)
            if r_int & 0x800000:
                r_int -= 0x1000000
            lv = l_int / 8388608.0
            rv = r_int / 8388608.0
        elif sw == 4:
            lv = struct.unpack_from("<i", raw, off)[0] / 2147483648.0
            rv = struct.unpack_from("<i", raw, off + 4)[0] / 2147483648.0
        else:
            break
        m = 0.5 * (lv + rv)
        s = 0.5 * (lv - rv)
        mid_acc += m * m
        side_acc += s * s
        samples_used += 1
    if samples_used == 0:
        return 0.0
    if mid_acc <= 1e-12:
        return 1.0 if side_acc > 1e-12 else 0.0
    return round(_clamp(math.sqrt(side_acc / mid_acc), 0.0, 1.0), 4)


def _median_float(vals: list[float]) -> float:
    s = sorted(vals)
    m = len(s)
    if m == 0:
        return 0.0
    mid = m // 2
    return s[mid] if (m & 1) else 0.5 * (s[mid - 1] + s[mid])


def _morph_close_valleys(db_vals: list[float], *, max_span: int = 6) -> list[float]:
    """Bridge narrow inter-harmonic gaps (<= 1 octave wide) without altering resonant peaks."""
    out = list(db_vals)
    n = len(out)
    for left in range(n):
        dl = db_vals[left]
        hi_r = min(n, left + max_span + 1)
        for right in range(left + 2, hi_r):
            cap = dl if dl < db_vals[right] else db_vals[right]
            for k in range(left + 1, right):
                if cap > out[k]:
                    out[k] = cap
    return out


def _peakiness_from_octave_bands(centers: list[float], band_energies: list[float]) -> float:
    """Compute calibrated ``[0.0, 1.0]`` resonant spectral peakiness from 1/3-octave band energies.

    Evaluates local resonant prominence in dB over a symmetric moving-median envelope across
    ``150..6000 Hz`` (ignoring pure sub fundamentals < 150 Hz and flat low-pass rolloff knees)
    after bridging sparse inter-harmonic valleys so pitched saw/pad waveforms never saturate.
    """
    if not band_energies or len(centers) != len(band_energies):
        return 0.2
    global_max = max(band_energies)
    if global_max <= 1e-24:
        return 0.0
    floor_e = global_max * 1e-5  # -50 dB noise floor relative to peak band
    raw_db = [10.0 * math.log10(max(e, floor_e)) for e in band_energies]
    env_db = _morph_close_valleys(raw_db, max_span=6)
    n_b = len(centers)

    # Anchor above the lowest active spectral ridge (within -24 dB of peak) so the silent cliff
    # below a note/chord fundamental is never mistaken for filter resonance.
    peak_thresh_db = 10.0 * math.log10(global_max) - 24.0
    i_fund = 0
    for idx in range(n_b):
        if env_db[idx] >= peak_thresh_db:
            i_fund = idx
            while i_fund + 1 < n_b and env_db[i_fund + 1] > env_db[i_fund] + 0.5:
                i_fund += 1
            break

    best_prom = 0.0
    floor_db = 10.0 * math.log10(floor_e)
    for i, c in enumerate(centers):
        if not (150.0 <= c <= 6000.0):
            continue
        if band_energies[i] < global_max * 3e-4:
            continue
        if i <= i_fund + 1:
            # At the lowest active fundamental: only score genuine narrowband resonance
            # (steep drop on BOTH flanks within +/- 1/2 octave).
            l_nb = env_db[i - 3] if i >= 3 else floor_db
            r_nb = env_db[i + 3] if i + 3 < n_b else env_db[i]
            both_drop = min(env_db[i] - l_nb, env_db[i] - r_nb)
            prom = max(0.0, both_drop - 14.0) * 0.65
        else:
            # Strictly symmetric 1/3-octave moving median (stride 2 on 1/6-oct grid -> 5..7 bands):
            # guaranteed 0.0 dB prominence on any monotonic low-pass rolloff!
            half_k = min(3, (i - i_fund) // 2, (n_b - 1 - i) // 2)
            if half_k >= 1:
                med_idxs = [i + 2 * d for d in range(-half_k, half_k + 1)]
                local_med = _median_float([env_db[j] for j in med_idxs])
                med_prom = max(0.0, env_db[i] - local_med)
            else:
                med_prom = 0.0

            # Symmetric flank chord excess gated on non-downhill left flank so flat Q=0.707
            # Butterworth knees read low while resonant Q=2..12 peaks scale smoothly.
            l_lo = max(i_fund, i - 6)
            l_hi = max(l_lo + 1, i - 2)
            r_lo = min(n_b - 1, i + 3)
            r_hi = min(n_b, i + 7)
            left_med = _median_float(env_db[l_lo:l_hi])
            right_med = _median_float(env_db[r_lo:r_hi]) if r_lo < r_hi else env_db[i]
            left_lift = max(0.0, env_db[i] - (left_med - 1.5))
            raw_chord = max(0.0, (env_db[i] - 0.5 * (left_med + right_med)) - 2.0)
            chord_prom = min(raw_chord, 2.0 * left_lift)
            prom = 0.50 * med_prom + 0.50 * chord_prom
        if prom > best_prom:
            best_prom = prom

    if best_prom <= 0.0:
        return 0.0
    return round(_clamp(best_prom / (best_prom + 2.4), 0.0, 1.0), 4)


def _measure_wav_spectral_peakiness(path: Path, max_seconds: float = 8.0) -> float:
    """Measure normalized resonant spectral peakiness in ``[0.0, 1.0]`` via 1/3-octave prominence.

    Averages FFT bin power inside 1/3-octave smoothed bands across ``80..9000 Hz`` (anchored with
    sub context below 80 Hz) and measures local resonant prominence in dB above the moving-median
    spectral envelope across ``150..6000 Hz``. High values indicate strong narrowband resonant
    filter Q / formant peaks (e.g. TB-303 acid); flat Butterworth pads, saws, noise, and pure sub
    sines (< 150 Hz) score low without saturating. Uses lazy numpy/soundfile with subnormal
    flushing and ``np.errstate`` guards, plus a pure-stdlib Goertzel fallback.
    """
    def _peakiness_from_mono(mono: Any, sr: int, np_mod: Any) -> float:
        with np_mod.errstate(all="ignore"):
            arr = np_mod.asarray(mono, dtype=np_mod.float64)
            n = int(arr.shape[0])
            if n < 256 or sr <= 0:
                return 0.2
            win_n = min(4096, 1 << (n.bit_length() - 1))
            if win_n < 256:
                return 0.2
            arr = np_mod.where(np_mod.isfinite(arr), arr, 0.0)
            arr = np_mod.where(np_mod.abs(arr) < 1e-15, 0.0, arr)

            hop = max(1, win_n // 2)
            window = np_mod.hanning(win_n)
            acc = np_mod.zeros(win_n // 2 + 1, dtype=np_mod.float64)
            cnt = 0
            start0 = min(max(0, (n - win_n) // 8), max(0, n - win_n))
            for s in range(start0, n - win_n + 1, hop):
                seg = arr[s : s + win_n]
                frame_spec = np_mod.abs(np_mod.fft.rfft(seg * window)) ** 2
                frame_spec = np_mod.where(
                    np_mod.isfinite(frame_spec) & (frame_spec >= 1e-30),
                    frame_spec,
                    0.0,
                )
                acc += frame_spec
                cnt += 1
                if cnt >= 16:
                    break
            if cnt == 0:
                return 0.0
            spec = acc / float(cnt)
            freqs = np_mod.fft.rfftfreq(win_n, d=1.0 / float(sr))

            hi_limit = min(9000.0, sr * 0.45)
            step_ratio = 2.0 ** (1.0 / 6.0)
            half_band = 2.0 ** (1.0 / 6.0)
            centers: list[float] = []
            band_e: list[float] = []
            fc = 40.0
            while fc <= hi_limit:
                mask = (freqs >= fc / half_band) & (freqs <= fc * half_band)
                if bool(np_mod.any(mask)):
                    val = float(np_mod.mean(spec[mask]))
                    centers.append(fc)
                    band_e.append(val if math.isfinite(val) and val >= 1e-30 else 0.0)
                fc *= step_ratio
        return _peakiness_from_octave_bands(centers, band_e)

    have_sf = False
    np_mod: Any = None
    sf_mod: Any = None
    try:
        import numpy as np
        import soundfile as sf

        np_mod = np
        sf_mod = sf
        have_sf = True
    except Exception:
        have_sf = False

    if have_sf:
        try:
            with sf_mod.SoundFile(str(path)) as fh:
                n_read = min(fh.frames, int(fh.samplerate * max_seconds))
                data = fh.read(n_read, dtype="float64", always_2d=True)
                sr = int(fh.samplerate)
            if data.size > 0:
                with np_mod.errstate(all="ignore"):
                    mono = np_mod.mean(data, axis=1)
                return _peakiness_from_mono(mono, sr, np_mod)
        except Exception:
            pass
        try:
            from .sample_library import _extract_embedded_ogg

            ogg_bytes = _extract_embedded_ogg(path)
            if ogg_bytes is not None:
                with sf_mod.SoundFile(io.BytesIO(ogg_bytes)) as fh:
                    n_read = min(fh.frames, int(fh.samplerate * max_seconds))
                    data = fh.read(n_read, dtype="float64", always_2d=True)
                    sr = int(fh.samplerate)
                if data.size > 0:
                    with np_mod.errstate(all="ignore"):
                        mono = np_mod.mean(data, axis=1)
                    return _peakiness_from_mono(mono, sr, np_mod)
        except Exception:
            pass

    # Pure-stdlib PCM WAV 1/3-octave Goertzel band-bank fallback (zero numpy dependency).
    try:
        with wave.open(str(path), "rb") as wf:
            ch = wf.getnchannels()
            sw = wf.getsampwidth()
            sr = wf.getframerate()
            if ch < 1 or sr < 4000 or sw not in (1, 2, 3, 4):
                return 0.2
            read_frames = min(wf.getnframes(), int(sr * min(max_seconds, 2.0)))
            raw = wf.readframes(read_frames)
    except (wave.Error, OSError):
        return 0.2

    frame_bytes = ch * sw
    frame_count = len(raw) // frame_bytes if frame_bytes > 0 else 0
    if frame_count < 128:
        return 0.2
    win_frames = min(2048, frame_count)
    offset_f = max(0, (frame_count - win_frames) // 4)
    samples: list[float] = []
    denom_w = float(max(1, win_frames - 1))
    for k_idx, i in enumerate(range(offset_f, offset_f + win_frames)):
        off = i * frame_bytes
        if sw == 2:
            v = struct.unpack_from("<h", raw, off)[0] / 32768.0
        elif sw == 1:
            v = (raw[off] - 128) / 128.0
        elif sw == 3:
            b0, b1, b2 = raw[off : off + 3]
            val = b0 | (b1 << 8) | (b2 << 16)
            if val & 0x800000:
                val -= 0x1000000
            v = val / 8388608.0
        else:
            v = struct.unpack_from("<i", raw, off)[0] / 2147483648.0
        hann = 0.5 * (1.0 - math.cos(2.0 * math.pi * k_idx / denom_w))
        samples.append(v * hann)

    hi_hz = min(9000.0, sr * 0.44)
    step_ratio = 2.0 ** (1.0 / 6.0)
    sub_offsets = (2.0 ** (-1.0 / 9.0), 1.0, 2.0 ** (1.0 / 9.0))
    n_s = len(samples)
    inv_n2 = 1.0 / float(n_s * n_s)
    centers_std: list[float] = []
    band_e_std: list[float] = []
    fc = 40.0
    while fc <= hi_hz:
        pwr_acc = 0.0
        probes = 0
        for mult in sub_offsets:
            freq = fc * mult
            if freq >= sr * 0.45:
                continue
            omega = 2.0 * math.pi * freq / float(sr)
            coeff = 2.0 * math.cos(omega)
            s1 = 0.0
            s2 = 0.0
            for x in samples:
                s0 = x + coeff * s1 - s2
                s2 = s1
                s1 = s0
            pwr = max(0.0, s1 * s1 + s2 * s2 - coeff * s1 * s2) * inv_n2
            pwr_acc += pwr
            probes += 1
        if probes > 0:
            centers_std.append(fc)
            band_e_std.append(pwr_acc / float(probes))
        fc *= step_ratio
    return _peakiness_from_octave_bands(centers_std, band_e_std)


def extract_audio_timbre_features(path: str | Path) -> dict[str, Any]:
    """Extract canonical 7-D timbre features from an audio file (path-guarded, lazy DSP)."""
    safe_path = path_guard.guard_path(path, mode="read", purpose="reference audio", allow_missing=False)
    if not safe_path.is_file():
        raise ValueError(f"reference audio path is not a file: {safe_path}")

    from .sample_library import _extract_features

    feat = _extract_features(safe_path)
    rms_dbfs = float(feat.get("rms_dbfs", -96.0))
    if rms_dbfs <= -80.0:
        raise ValueError(f"Reference audio file appears silent ({rms_dbfs:.1f} dBFS): {safe_path}")

    stereo_width = _measure_wav_stereo_width(safe_path)
    spectral_peakiness = _measure_wav_spectral_peakiness(safe_path)
    return {
        "centroid_hz": round(float(feat["centroid_hz"]), 2),
        "attack_ms": round(float(feat["attack_ms"]), 2),
        "sub_ratio": round(float(feat["sub_ratio"]), 4),
        "high_ratio": round(float(feat["high_ratio"]), 4),
        "crest_db": round(float(feat["crest_db"]), 2),
        "stereo_width": stereo_width,
        "spectral_peakiness": spectral_peakiness,
        "rms_dbfs": round(rms_dbfs, 2),
        "duration_sec": float(feat.get("duration_sec", 0.0)),
        "channels": int(feat.get("channels", 1)),
        "path": str(safe_path),
    }


# ---------------------------------------------------------------------------
# Target resolution & timbral distance scoring
# ---------------------------------------------------------------------------

def mono_sub_safety_hint(features: Mapping[str, Any] | None) -> str | None:
    """Return a mono-sub phase-safety hint when both ``sub_ratio > 0.45`` and ``stereo_width > 0.5``."""
    if not isinstance(features, Mapping):
        return None
    raw_sub = features.get("sub_ratio")
    raw_width = features.get("stereo_width")
    if not (_is_finite_number(raw_sub) and _is_finite_number(raw_width)):
        return None
    sub_val = float(raw_sub)
    width_val = float(raw_width)
    if sub_val > 0.45 and width_val > 0.5:
        return (
            f"Mono-sub safety warning: heavy sub energy (sub_ratio={sub_val:.2f} > 0.45) "
            f"combined with wide stereo image (stereo_width={width_val:.2f} > 0.50) risks "
            "low-end phase cancellation on mono club systems; split into `sub_pure` "
            "(mono <120 Hz) + `reese_mid` (wide >120 Hz) or apply a mid/side mono-maker below 120 Hz."
        )
    return None


def _collect_safety_hints(*feature_sets: Mapping[str, Any] | None) -> list[str]:
    """Collect deduplicated safety hints keyed by warning category (never duplicates per category)."""
    by_category: dict[str, str] = {}
    for fs in feature_sets:
        if "mono_sub" not in by_category:
            msg = mono_sub_safety_hint(fs)
            if msg:
                by_category["mono_sub"] = msg
    return list(by_category.values())


def resolve_sound_target(
    *,
    intent: str | None = None,
    reference_path: str | Path | None = None,
    target_features: dict[str, float] | None = None,
    baseline_features: dict[str, float] | None = None,
) -> dict[str, Any]:
    """Resolve an acoustic target from a reference WAV, named intent, or explicit features.

    Supports:
      - ``reference_path``: extracts 7-D timbre features from a reference audio file
        (validated via ``path_guard.guard_path(..., mode="read")``).
      - ``intent``: resolves one of ``SOUND_TARGET_PROFILES`` (or alias). For relative
        intents (``brighter``, ``darker``, ``snappier``, ``wider``, ``tighter_bass``),
        shifts relative to ``baseline_features`` when provided.
      - ``target_features``: explicit numeric target dict (standalone or overriding
        specific dimensions from ``intent``/``reference_path``).
    """
    if intent is None and reference_path is None and not target_features:
        raise ValueError(
            "Provide at least one of `intent`, `reference_path`, or `target_features`."
        )

    features: dict[str, float] = {}
    weights: dict[str, float] | None = None
    source = "explicit"
    mode = "explicit"
    canon_intent: str | None = None
    resolved_ref: str | None = None

    if reference_path is not None:
        extracted = extract_audio_timbre_features(reference_path)
        resolved_ref = extracted["path"]
        features = {k: float(extracted[k]) for k in TIMBRAL_METRICS}
        source = f"reference:{Path(resolved_ref).name}"
        mode = "reference"
    elif intent is not None:
        raw_key = _normalize_key(intent)
        canon_intent = _INTENT_ALIASES.get(raw_key, raw_key)
        if canon_intent not in SOUND_TARGET_PROFILES:
            valid = ", ".join(sorted(SOUND_TARGET_PROFILES))
            raise ValueError(f"Unknown sound target intent {intent!r}. Choose from: {valid}")
        prof = SOUND_TARGET_PROFILES[canon_intent]
        source = f"intent:{canon_intent}"
        if prof.get("mode") == "relative" and isinstance(baseline_features, Mapping) and baseline_features:
            mode = "relative"
            rel_ops: Mapping[str, tuple[Any, ...]] = prof.get("relative_ops") or {}
            # Anchor untouched metrics to baseline so relative moves don't drift unrelated timbre.
            for k in TIMBRAL_METRICS:
                if _is_finite_number(baseline_features.get(k)):
                    features[k] = float(baseline_features[k])
                else:
                    features[k] = float(prof[k])
            for k, op in rel_ops.items():
                base_val = features[k]
                kind = op[0]
                if kind == "add":
                    delta, lo, hi = float(op[1]), float(op[2]), float(op[3])
                    features[k] = round(_clamp(base_val + delta, lo, hi), 4)
                elif kind == "mul_add":
                    mul, add, lo, hi = float(op[1]), float(op[2]), float(op[3]), float(op[4])
                    features[k] = round(_clamp(base_val * mul + add, lo, hi), 4)
            if isinstance(prof.get("focus_weights"), Mapping):
                weights = {k: float(v) for k, v in prof["focus_weights"].items() if k in TIMBRAL_METRICS}
        else:
            mode = str(prof.get("mode", "absolute"))
            features = {k: float(prof[k]) for k in TIMBRAL_METRICS}

    if target_features is not None:
        if not isinstance(target_features, Mapping):
            raise ValueError("`target_features` must be a mapping of metric names to finite numbers")
        for raw_k, raw_v in target_features.items():
            k = str(raw_k).strip()
            if k not in TIMBRAL_SCALES:
                raise ValueError(
                    f"Unknown timbral feature {raw_k!r}. Valid metrics: {', '.join(TIMBRAL_METRICS)}"
                )
            if not _is_finite_number(raw_v):
                raise ValueError(f"Target feature {k!r} must be a finite number, got {raw_v!r}")
            lo, hi = _METRIC_BOUNDS[k]
            features[k] = round(_clamp(float(raw_v), lo, hi), 4)
        if intent is None and reference_path is None:
            source = "explicit"
            mode = "explicit"

    if not features:
        raise ValueError("Resolved sound target contains no numeric timbral features")

    safety_hints = _collect_safety_hints(features)
    resolved: dict[str, Any] = {
        "ok": True,
        "source": source,
        "intent": canon_intent,
        "reference_path": resolved_ref,
        "mode": mode,
        "features": features,
        "weights": weights,
        "safety_hints": safety_hints,
        "mono_sub_warning": safety_hints[0] if safety_hints else None,
    }
    if canon_intent and "recommended_layers" in SOUND_TARGET_PROFILES[canon_intent]:
        resolved["recommended_layers"] = list(SOUND_TARGET_PROFILES[canon_intent]["recommended_layers"])
    return resolved


def _unwrap_target(
    target: Mapping[str, Any],
    explicit_weights: Mapping[str, float] | None = None,
) -> tuple[dict[str, float], dict[str, float] | None]:
    """Accept either a flat ``{metric: float}`` dict or the output of ``resolve_sound_target``."""
    if not isinstance(target, Mapping):
        raise ValueError("target must be a mapping of acoustic features")
    raw_features = target.get("features") if isinstance(target.get("features"), Mapping) else target
    clean: dict[str, float] = {}
    for k in TIMBRAL_METRICS:
        if k in raw_features and _is_finite_number(raw_features[k]):
            clean[k] = float(raw_features[k])
    if not clean:
        raise ValueError(
            f"target must include at least one valid timbral metric ({', '.join(TIMBRAL_METRICS)})"
        )
    weights: dict[str, float] | None = None
    src_weights = explicit_weights if explicit_weights is not None else (
        target.get("weights") if isinstance(target.get("weights"), Mapping) else None
    )
    if src_weights is not None:
        weights = {}
        for k, v in src_weights.items():
            if k in clean and _is_finite_number(v) and float(v) > 0.0:
                weights[k] = float(v)
        if not weights:
            weights = None
    return clean, weights


def score_timbral_distance(
    measured: Mapping[str, Any],
    target: Mapping[str, Any],
    weights: Mapping[str, float] | None = None,
    *,
    tolerance: float = 0.08,
) -> dict[str, Any]:
    """Compute normalized weighted RMS timbral distance between measured and target features.

    Distance ``0.0`` is an exact match; ``converged`` is True when ``distance <= tolerance``.
    """
    if not _is_finite_number(tolerance) or float(tolerance) <= 0.0:
        raise ValueError("tolerance must be a finite positive number")
    tgt_features, eff_weights = _unwrap_target(target, weights)

    if not isinstance(measured, Mapping) or measured.get("silent") is True or measured.get("ok") is False:
        return {
            "distance": None,
            "valid": False,
            "per_metric_error": {},
            "worst_metric": None,
            "metric_count": 0,
            "tolerance": float(tolerance),
            "converged": False,
        }

    per_metric: dict[str, dict[str, float]] = {}
    weighted_sq = 0.0
    total_w = 0.0
    worst_key: str | None = None
    worst_abs = -1.0

    for k, t_val in tgt_features.items():
        if k not in measured:
            continue
        raw_m = measured[k]
        if not _is_finite_number(raw_m):
            return {
                "distance": None,
                "valid": False,
                "per_metric_error": {},
                "worst_metric": k,
                "metric_count": 0,
                "tolerance": float(tolerance),
                "converged": False,
            }
        m_val = float(raw_m)
        scale = TIMBRAL_SCALES[k]
        w = float(eff_weights.get(k, 1.0)) if eff_weights else 1.0
        delta = m_val - t_val
        norm_err = delta / scale
        abs_norm = abs(norm_err)
        weighted_sq += w * (norm_err * norm_err)
        total_w += w
        per_metric[k] = {
            "measured": round(m_val, 4),
            "target": round(t_val, 4),
            "delta": round(delta, 4),
            "normalized_error": round(norm_err, 5),
            "abs_normalized_error": round(abs_norm, 5),
            "weight": round(w, 4),
        }
        if abs_norm > worst_abs:
            worst_abs = abs_norm
            worst_key = k

    if total_w <= 0.0 or not per_metric:
        return {
            "distance": None,
            "valid": False,
            "per_metric_error": {},
            "worst_metric": None,
            "metric_count": 0,
            "tolerance": float(tolerance),
            "converged": False,
        }

    dist = math.sqrt(weighted_sq / total_w)
    return {
        "distance": round(dist, 6),
        "valid": True,
        "per_metric_error": per_metric,
        "worst_metric": worst_key,
        "metric_count": len(per_metric),
        "tolerance": float(tolerance),
        "converged": bool(dist <= float(tolerance)),
    }


# ---------------------------------------------------------------------------
# Closed-loop hybrid sound-design optimizer
# ---------------------------------------------------------------------------

def _extract_audition_features(aud: Mapping[str, Any]) -> dict[str, float]:
    out: dict[str, float] = {}
    for k in TIMBRAL_METRICS:
        if k in aud and _is_finite_number(aud[k]):
            out[k] = float(aud[k])
    return out


def _build_change_list(
    ctrl_specs: list[dict[str, Any]],
    from_vec: list[float],
    to_vec: list[float],
    *,
    restore_keys: set[str] | None = None,
) -> list[dict[str, Any]]:
    changes: list[dict[str, Any]] = []
    for spec, before, after in zip(ctrl_specs, from_vec, to_vec):
        if restore_keys is not None:
            if spec["key"] not in restore_keys:
                continue
        elif abs(after - before) < 1e-5:
            continue
        changes.append({
            "control": spec["key"],
            "param": spec["idx"],
            "index": spec["idx"],
            "name": spec["name"],
            "group": spec["group"],
            "before": before,
            "after": after,
            "delta": round(after - before, 6),
        })
    return changes


def verify_restoration(expected: Mapping[int, float], actual: Mapping[int, float]) -> None:
    """A setter can also move a different, linked parameter."""
    for i, value in expected.items():
        if actual.get(i) != value:
            raise ValueError(f"Parameter {i} did not return to {value!r}. Read back {actual.get(i)!r}.")


def _compute_residual_vec(
    measured: Mapping[str, Any],
    metrics: list[str],
    tgt_features: Mapping[str, float],
    sqrt_w: list[float],
) -> list[float] | None:
    if not isinstance(measured, Mapping) or measured.get("silent") is True or measured.get("ok") is False:
        return None
    r: list[float] = []
    for idx, k in enumerate(metrics):
        val = measured.get(k)
        if not _is_finite_number(val):
            return None
        r.append(sqrt_w[idx] * (float(val) - tgt_features[k]) / TIMBRAL_SCALES[k])
    return r


def _lm_step(
    j_mat: list[list[float]],
    r_vec: list[float],
    lam: float,
    step_cap: float,
) -> list[float]:
    """Compute a box-capped Levenberg-Marquardt step ``-(J^T J + lam I)^{-1} J^T r``."""
    m = len(r_vec)
    p = len(j_mat[0]) if m > 0 else 0
    if p == 0:
        return []
    jtj = [[0.0] * p for _ in range(p)]
    jtr = [0.0] * p
    for j in range(p):
        for k in range(j, p):
            acc = 0.0
            for i in range(m):
                acc += j_mat[i][j] * j_mat[i][k]
            jtj[j][k] = acc
            jtj[k][j] = acc
        jtj[j][j] += lam
        acc_r = 0.0
        for i in range(m):
            acc_r += j_mat[i][j] * r_vec[i]
        jtr[j] = -acc_r
    delta = _solve_linear_system(jtj, jtr)
    max_abs = max((abs(d) for d in delta), default=0.0)
    if max_abs > step_cap and max_abs > 1e-12:
        scale = step_cap / max_abs
        delta = [d * scale for d in delta]
    return delta


def _sparse_broyden_update(
    j_mat: list[list[float]],
    row_masks: list[list[int]],
    step_s: list[float],
    actual_dr: list[float],
    *,
    alpha: float = 0.85,
) -> None:
    """In-place Schubert sparse Broyden Jacobian update preserving physical sparsity."""
    m = len(j_mat)
    p = len(step_s)
    full_s2 = sum(x * x for x in step_s)
    if full_s2 < 1e-10:
        return
    pred_dr = _matvec(j_mat, step_s)
    for i in range(m):
        err_i = actual_dr[i] - pred_dr[i]
        cols = row_masks[i]
        masked_s2 = sum(step_s[j] * step_s[j] for j in cols)
        if masked_s2 >= 1e-8:
            scale = alpha * err_i / masked_s2
            for j in cols:
                j_mat[i][j] = _clamp(j_mat[i][j] + scale * step_s[j], -12.0, 12.0)
        elif abs(err_i) > 0.05:
            # Unexpected empirical coupling outside the prior mask: fall back to dense row update.
            scale = (alpha * 0.5) * err_i / full_s2
            for j in range(p):
                j_mat[i][j] = _clamp(j_mat[i][j] + scale * step_s[j], -12.0, 12.0)


def converge_sound_design(
    *,
    controls: dict[str, dict[str, Any]],
    target: dict[str, float] | dict[str, Any],
    apply_fn: Callable[[list[dict[str, Any]]], Any],
    audition_fn: Callable[[], dict[str, Any]],
    readback_fn: Callable[[], Mapping[int, float]] | None = None,
    initial_readback: Mapping[int, float] | None = None,
    restore_fn: Callable[[list[dict[str, Any]]], Any] | None = None,
    max_iterations: int = 8,
    tolerance: float = 0.08,
    lock_groups: list[str] | None = None,
    dry_run: bool = False,
    weights: dict[str, float] | None = None,
) -> dict[str, Any]:
    """Closed-loop hybrid sound-design optimizer with strict non-regression rollback.

    Phase A takes a physics-guided damped Levenberg-Marquardt jump using domain Jacobian
    priors (respecting control ``polarity`` and ``safe_range``). Phase B refines with
    online Schubert sparse-Broyden updates and targeted single-control secant probes to
    adapt automatically to nonlinear or unexpectedly inverted VST knobs.

    Strict Non-Regression Invariant:
      - If baseline audition is silent or invalid, aborts immediately without calling ``apply_fn``.
      - Tracks ``best_params`` and ``best_distance`` at every evaluation.
      - If the final state is worse than ``best_params`` (or hits silence/NaN), explicitly
        restores ``best_params`` via ``apply_fn`` and sets ``rolled_back_to_best=True``.
    """
    if isinstance(max_iterations, bool) or not isinstance(max_iterations, int) or not 1 <= max_iterations <= 64:
        raise ValueError("max_iterations must be an integer between 1 and 64")
    if not _is_finite_number(tolerance) or float(tolerance) <= 0.0:
        raise ValueError("tolerance must be a finite positive number")
    if not isinstance(controls, Mapping):
        raise ValueError("controls must be a mapping")

    tgt_features, eff_weights = _unwrap_target(target, weights)
    locked = {_normalize_key(g) for g in (lock_groups or []) if str(g).strip()}

    # Build immutable baseline snapshot of all controls & list of active unlocked controls.
    all_baseline: dict[str, float] = {}
    ctrl_specs: list[dict[str, Any]] = []
    for fallback_idx, (key, info) in enumerate(controls.items()):
        if not isinstance(info, Mapping):
            continue
        raw_val = info.get("value", 0.5)
        cur_val = _clamp(float(raw_val), 0.0, 1.0) if _is_finite_number(raw_val) else 0.5
        all_baseline[key] = cur_val

        role = _canonical_role(key)
        raw_group = str(info.get("group") or "").strip().lower()
        if raw_group:
            group = raw_group
            group_tokens = {_normalize_key(group)}
        else:
            group, group_tokens = _infer_control_group_candidates(key, role)
        if (group_tokens & locked) or _normalize_key(key) in locked or role in locked:
            continue

        raw_pol = info.get("polarity", 1)
        polarity = -1 if (_is_finite_number(raw_pol) and float(raw_pol) < 0.0) else 1
        lo, hi = 0.0, 1.0
        raw_sr = info.get("safe_range")
        if isinstance(raw_sr, (list, tuple)) and len(raw_sr) == 2:
            if _is_finite_number(raw_sr[0]) and _is_finite_number(raw_sr[1]):
                s0, s1 = float(raw_sr[0]), float(raw_sr[1])
                lo = _clamp(min(s0, s1), 0.0, 1.0)
                hi = _clamp(max(s0, s1), lo, 1.0)
        param_idx = fallback_idx
        for idx_key in ("idx", "index", "param_idx"):
            raw_idx = info.get(idx_key)
            if isinstance(raw_idx, int) and not isinstance(raw_idx, bool):
                param_idx = int(raw_idx)
                break

        ctrl_specs.append({
            "key": key,
            "role": role,
            "idx": param_idx,
            "name": str(info.get("name") or key),
            "group": group,
            "polarity": polarity,
            "lo": lo,
            "hi": hi,
            "initial": cur_val,
        })

    # 1. Baseline audition (NEVER mutate before confirming audible baseline).
    try:
        baseline_aud = audition_fn()
    except Exception as exc:  # noqa: BLE001
        err_msg = str(exc) or type(exc).__name__
        return {
            "ok": False,
            "dry_run": dry_run,
            "error": f"Baseline audition failed: {err_msg}",
            "audition_error": err_msg,
            "converged": False,
            "baseline_distance": None,
            "final_distance": None,
            "reduction_pct": 0.0,
            "iterations_used": 0,
            "best_iteration": 0,
            "rolled_back_to_best": False,
            "final_params": dict(all_baseline),
            "history": [],
            "baseline_features": {},
            "final_features": {},
        }
    baseline_score = score_timbral_distance(baseline_aud, tgt_features, eff_weights, tolerance=tolerance)
    baseline_features = _extract_audition_features(baseline_aud) if isinstance(baseline_aud, Mapping) else {}

    if (
        not isinstance(baseline_aud, Mapping)
        or baseline_aud.get("ok") is False
        or baseline_aud.get("silent") is True
        or not baseline_score["valid"]
    ):
        return {
            "ok": False,
            "dry_run": dry_run,
            "error": "Baseline audition captured silence or invalid metrics; aborted without mutating synth.",
            "converged": False,
            "baseline_distance": None,
            "final_distance": None,
            "reduction_pct": 0.0,
            "iterations_used": 0,
            "best_iteration": 0,
            "rolled_back_to_best": False,
            "final_params": dict(all_baseline),
            "history": [],
            "baseline_features": baseline_features,
            "final_features": baseline_features,
        }

    baseline_dist = float(baseline_score["distance"])
    active_metrics = [k for k in TIMBRAL_METRICS if k in tgt_features and k in baseline_features]
    raw_weights = [float(eff_weights.get(k, 1.0)) if eff_weights else 1.0 for k in active_metrics]
    total_w = sum(raw_weights) or 1.0
    sqrt_w = [math.sqrt(w / total_w) for w in raw_weights]

    # Build initial physics Jacobian J (m x p) and sparse row masks.
    m = len(active_metrics)
    p = len(ctrl_specs)
    j_mat: list[list[float]] = [[0.0] * p for _ in range(m)]
    row_masks: list[list[int]] = [[] for _ in range(m)]
    for col_idx, spec in enumerate(ctrl_specs):
        priors = _PHYSICS_JACOBIAN_PRIORS.get(spec["role"], {})
        pol = float(spec["polarity"])
        for row_idx, metric in enumerate(active_metrics):
            sens = priors.get(metric)
            if sens is not None:
                j_mat[row_idx][col_idx] = sens * sqrt_w[row_idx] * pol
                row_masks[row_idx].append(col_idx)
    for row_idx in range(m):
        if not row_masks[row_idx]:
            row_masks[row_idx] = list(range(p))

    theta_baseline = [spec["initial"] for spec in ctrl_specs]
    r_baseline = _compute_residual_vec(baseline_aud, active_metrics, tgt_features, sqrt_w)
    assert r_baseline is not None

    def _full_params(vec: list[float]) -> dict[str, float]:
        merged = dict(all_baseline)
        for spec, val in zip(ctrl_specs, vec):
            merged[spec["key"]] = val
        return merged

    # Early exit if already converged or no unlocked controls exist.
    if baseline_score["converged"] or p == 0:
        early_hints = _collect_safety_hints(tgt_features, baseline_features)
        return {
            "ok": True,
            "dry_run": dry_run,
            "converged": bool(baseline_score["converged"]),
            "baseline_distance": round(baseline_dist, 6),
            "final_distance": round(baseline_dist, 6),
            "reduction_pct": 0.0,
            "iterations_used": 0,
            "best_iteration": 0,
            "rolled_back_to_best": False,
            "final_params": _full_params(theta_baseline),
            "history": [],
            "baseline_features": baseline_features,
            "final_features": baseline_features,
            "safety_hints": early_hints,
            "mono_sub_warning": early_hints[0] if early_hints else None,
        }

    # Dry-run: compute Phase A planned jump without calling apply_fn.
    if dry_run:
        delta0 = _lm_step(j_mat, r_baseline, lam=0.22, step_cap=0.60)
        cand0 = [
            _clamp(theta_baseline[j] + delta0[j], ctrl_specs[j]["lo"], ctrl_specs[j]["hi"])
            if abs(delta0[j]) >= 1e-6
            else theta_baseline[j]
            for j in range(p)
        ]
        proposed = _build_change_list(ctrl_specs, theta_baseline, [round(v, 6) for v in cand0])
        dry_hints = _collect_safety_hints(tgt_features, baseline_features)
        return {
            "ok": True,
            "dry_run": True,
            "converged": False,
            "baseline_distance": round(baseline_dist, 6),
            "final_distance": round(baseline_dist, 6),
            "reduction_pct": 0.0,
            "iterations_used": 0,
            "best_iteration": 0,
            "rolled_back_to_best": False,
            "proposed_changes": proposed,
            "final_params": _full_params(theta_baseline),
            "history": [],
            "baseline_features": baseline_features,
            "final_features": baseline_features,
            "safety_hints": dry_hints,
            "mono_sub_warning": dry_hints[0] if dry_hints else None,
        }

    # Active optimization state.
    current_vec = list(theta_baseline)
    best_vec = list(theta_baseline)
    best_readback = initial_readback if initial_readback is not None else {
        spec["idx"]: spec["initial"] for spec in ctrl_specs
    }
    actual = best_readback
    best_r = list(r_baseline)
    best_dist = baseline_dist
    best_features = dict(baseline_features)
    best_score_dict = baseline_score
    best_iteration = 0

    lam = 0.22
    step_cap = 0.62
    stalled = 0
    flagged_metrics: set[str] = set()
    probed_cols: set[int] = set()
    history: list[dict[str, Any]] = []
    iterations_used = 0
    apply_error: str | None = None
    unconfirmed_write = False
    audition_error: str | None = None
    attempted_keys: set[str] = set()

    def _pick_probe_column(worst_metric_name: str | None) -> int:
        """Select the best control column to empirically probe for `worst_metric_name`."""
        row_idx = active_metrics.index(worst_metric_name) if worst_metric_name in active_metrics else 0
        # Prefer controls physically coupled to the worst metric that haven't been probed yet.
        coupled = sorted(
            row_masks[row_idx],
            key=lambda j: (j in probed_cols, -abs(j_mat[row_idx][j]), j),
        )
        if coupled:
            return coupled[0]
        unprobed = [j for j in range(p) if j not in probed_cols]
        return unprobed[0] if unprobed else (iterations_used % p)

    for step_idx in range(1, max_iterations + 1):
        # Choose Phase A (physics LM), Phase B (LM with learned J), or targeted coordinate secant probe.
        use_probe = False
        probe_col = -1
        phase = "phase_a_physics_lm" if step_idx == 1 else "phase_b_quasi_newton"

        if step_idx > 1 and (flagged_metrics or stalled >= 1):
            # Pick highest-error flagged metric (or overall worst metric) for exact 1-D secant probe.
            per_err = best_score_dict.get("per_metric_error") or {}
            candidates = list(flagged_metrics) if flagged_metrics else list(active_metrics)
            worst_m = max(
                candidates,
                key=lambda k: float((per_err.get(k) or {}).get("abs_normalized_error", 0.0)),
            )
            probe_col = _pick_probe_column(worst_m)
            if probe_col not in probed_cols or flagged_metrics:
                use_probe = True
                phase = "phase_b_coordinate_probe"

        if use_probe:
            row_idx = active_metrics.index(worst_m) if worst_m in active_metrics else 0
            # Step in predicted descent direction (or away from wall if pinned at 0/1).
            slope = j_mat[row_idx][probe_col]
            r_val = best_r[row_idx]
            direction = -1.0 if (slope * r_val) > 0 else 1.0
            if abs(slope) < 1e-4:
                direction = 1.0 if best_vec[probe_col] < 0.5 else -1.0
            probe_size = 0.18
            spec = ctrl_specs[probe_col]
            proposed_val = _clamp(best_vec[probe_col] + direction * probe_size, spec["lo"], spec["hi"])
            if abs(proposed_val - best_vec[probe_col]) < 0.04:
                proposed_val = _clamp(best_vec[probe_col] - direction * probe_size, spec["lo"], spec["hi"])
            cand_vec = list(best_vec)
            cand_vec[probe_col] = proposed_val
            probed_cols.add(probe_col)
        else:
            delta = _lm_step(j_mat, best_r, lam=lam, step_cap=step_cap)
            cand_vec = [
                _clamp(best_vec[j] + delta[j], ctrl_specs[j]["lo"], ctrl_specs[j]["hi"])
                if abs(delta[j]) >= 1e-6
                else best_vec[j]
                for j in range(p)
            ]

        # If box clamping made candidate indistinguishable from best_vec, try an unprobed coordinate.
        step_from_best = [cand_vec[j] - best_vec[j] for j in range(p)]
        if _norm2(step_from_best) < 1e-4:
            unprobed = [j for j in range(p) if j not in probed_cols]
            if not unprobed:
                break
            probe_col = unprobed[0]
            probed_cols.add(probe_col)
            spec = ctrl_specs[probe_col]
            d_dir = 0.15 if best_vec[probe_col] <= 0.5 else -0.15
            cand_vec = list(best_vec)
            cand_vec[probe_col] = _clamp(best_vec[probe_col] + d_dir, spec["lo"], spec["hi"])
            step_from_best = [cand_vec[j] - best_vec[j] for j in range(p)]
            if _norm2(step_from_best) < 1e-4:
                break
            use_probe = True
            phase = "phase_b_coordinate_probe"

        # Keep the existing six-decimal search grid for new proposals only.
        # A probe can also return other controls to a previously heard value.
        for j, spec in enumerate(ctrl_specs):
            if cand_vec[j] != best_vec[j]:
                cand_vec[j] = round(cand_vec[j], 6)
            elif spec["key"] not in attempted_keys:
                # An indirect change is not permission to write this knob.
                cand_vec[j] = current_vec[j]
        changes = _build_change_list(ctrl_specs, current_vec, cand_vec)
        if not changes:
            break

        iterations_used += 1
        touched_keys = {c["control"] for c in changes}
        # A proposed delta below the write threshold never reached the plugin.
        for j, spec in enumerate(ctrl_specs):
            if spec["key"] not in touched_keys:
                cand_vec[j] = current_vec[j]
        try:
            apply_res = apply_fn(changes)
        except Exception as exc:  # noqa: BLE001 - guarantee rollback on apply failure
            apply_res = {"ok": False, "error": str(exc) or type(exc).__name__}

        if isinstance(apply_res, Mapping) and apply_res.get("ok") is False:
            # Legacy callbacks can raise after a partial edit. Without a
            # dispatch record conservatively include the whole proposal.
            sent = apply_res.get("dispatched_params")
            dispatched = [c for c in changes if sent is None or c["param"] in sent]
            unconfirmed_write = bool(dispatched)
            attempted_keys.update(c["control"] for c in dispatched)
            apply_error = str(apply_res.get("error") or "apply_fn returned ok=False")
            history.append({
                "iteration": step_idx,
                "phase": phase,
                "applied_changes": dispatched,
                "accepted": False,
                "error": apply_error,
            })
            break

        attempted_keys.update(touched_keys)
        current_vec = list(cand_vec)
        try:
            cand_aud = audition_fn()
            if readback_fn is not None:
                # Plugins quantize writes. Keep the setting we heard, including
                # when the best audition is an intermediate iteration.
                actual = readback_fn()
                for j, spec in enumerate(ctrl_specs):
                    cand_vec[j] = actual[spec["idx"]]
                current_vec = list(cand_vec)
            step_from_best = [cand_vec[j] - best_vec[j] for j in range(p)]
        except Exception as exc:  # noqa: BLE001 - guarantee rollback on audition failure
            audition_error = str(exc) or type(exc).__name__
            history.append({
                "iteration": step_idx,
                "phase": phase,
                "applied_changes": changes,
                "accepted": False,
                "error": audition_error,
            })
            break
        cand_score = score_timbral_distance(cand_aud, tgt_features, eff_weights, tolerance=tolerance)
        cand_r = _compute_residual_vec(cand_aud, active_metrics, tgt_features, sqrt_w)
        cand_features = _extract_audition_features(cand_aud) if isinstance(cand_aud, Mapping) else {}

        if cand_r is None or not cand_score["valid"]:
            stalled += 1
            lam = min(4.0, lam * 2.5)
            step_cap = max(0.15, step_cap * 0.65)
            history.append({
                "iteration": step_idx,
                "phase": phase,
                "applied_changes": changes,
                "distance": None,
                "accepted": False,
                "silent_or_invalid": True,
            })
            continue

        cand_dist = float(cand_score["distance"])
        actual_dr = [cand_r[i] - best_r[i] for i in range(m)]
        pred_dr = _matvec(j_mat, step_from_best)

        # Learn empirical Jacobian from this audition (exact column on 1-D probe, sparse Broyden otherwise).
        if use_probe and probe_col >= 0 and abs(step_from_best[probe_col]) > 1e-6:
            ds = step_from_best[probe_col]
            for i in range(m):
                emp_slope = _clamp(actual_dr[i] / ds, -12.0, 12.0)
                j_mat[i][probe_col] = emp_slope
                if probe_col not in row_masks[i] and abs(emp_slope) > 0.15:
                    row_masks[i].append(probe_col)
                if active_metrics[i] in flagged_metrics and probe_col in row_masks[i]:
                    flagged_metrics.discard(active_metrics[i])
        else:
            # Check for global polarity inversion vs per-row sign opposition before Broyden update.
            n_pred = _norm2(pred_dr)
            n_act = _norm2(actual_dr)
            cos_align = _dot(pred_dr, actual_dr) / (n_pred * n_act) if (n_pred > 1e-6 and n_act > 1e-6) else 0.0
            if cos_align < -0.35 and cand_dist > best_dist:
                # Global sign opposition (e.g. inverted VST polarity): flip J and keep anchor at best.
                for i in range(m):
                    for j in range(p):
                        j_mat[i][j] = -j_mat[i][j]
                flagged_metrics.clear()
            else:
                for i in range(m):
                    if abs(pred_dr[i]) > 0.08 and abs(actual_dr[i]) > 0.08:
                        if pred_dr[i] * actual_dr[i] < -0.25 * abs(pred_dr[i]) * abs(actual_dr[i]):
                            flagged_metrics.add(active_metrics[i])
                _sparse_broyden_update(j_mat, row_masks, step_from_best, actual_dr, alpha=0.85)

        improved = cand_dist < best_dist - 1e-6
        rel_gain = (best_dist - cand_dist) / max(best_dist, 1e-9)
        if improved:
            best_vec = list(cand_vec)
            best_readback = actual
            # Earlier writes are part of this snapshot. Only subsequent
            # attempts can authorize a reset to it. The tool separately
            # tracks the whole run for recovery to the original backup.
            attempted_keys.clear()
            best_r = list(cand_r)
            best_dist = cand_dist
            best_features = dict(cand_features)
            best_score_dict = cand_score
            best_iteration = step_idx
            if rel_gain >= 0.04:
                stalled = 0
                lam = max(0.025, lam * 0.65)
                step_cap = min(0.65, step_cap * 1.1)
            else:
                stalled += 1
                lam = max(0.05, lam * 0.85)
        else:
            stalled += 1
            lam = min(3.0, lam * 2.0)
            step_cap = max(0.18, step_cap * 0.72)

        history.append({
            "iteration": step_idx,
            "phase": phase,
            "applied_changes": changes,
            "distance": round(cand_dist, 6),
            "best_distance": round(best_dist, 6),
            "accepted": improved,
            "features": cand_features,
        })

        if best_dist <= float(tolerance):
            break

    # Even a knob that already reads correctly can move as a side effect
    # of resetting another one. Restore the attempted set once in order.
    # Check the whole snapshot, including controls we must never write.
    rolled_back = False
    rollback_error: str | None = None
    final_params = _full_params(best_vec)
    if attempted_keys and (unconfirmed_write or audition_error or current_vec != best_vec or actual != best_readback):
        restore_changes = _build_change_list(ctrl_specs, current_vec, best_vec, restore_keys=attempted_keys)
        try:
            rb_res = (restore_fn or apply_fn)(restore_changes)
            if isinstance(rb_res, Mapping) and rb_res.get("ok") is False:
                rollback_error = str(rb_res.get("error") or "rollback apply_fn returned ok=False")
            else:
                if readback_fn is not None:
                    restored = readback_fn()
                    final_params.update((s["key"], restored[s["idx"]]) for s in ctrl_specs)
                    verify_restoration(best_readback, restored)
                rolled_back = True
        except Exception as exc:  # noqa: BLE001
            rollback_error = str(exc) or type(exc).__name__

    reduction_pct = (
        round((baseline_dist - best_dist) / baseline_dist * 100.0, 2)
        if baseline_dist > 1e-9
        else 0.0
    )

    step_error = apply_error or audition_error
    ok = (rollback_error is None) and (step_error is None or (best_iteration > 0 and rolled_back))
    final_hints = _collect_safety_hints(tgt_features, best_features)

    result: dict[str, Any] = {
        "ok": ok,
        "dry_run": False,
        "converged": bool(ok and best_dist <= float(tolerance)),
        "baseline_distance": round(baseline_dist, 6),
        "final_distance": round(best_dist, 6),
        "reduction_pct": reduction_pct,
        "iterations_used": iterations_used,
        "best_iteration": best_iteration,
        "rolled_back_to_best": rolled_back,
        "final_params": final_params,
        "history": history,
        "baseline_features": baseline_features,
        "final_features": best_features,
        "safety_hints": final_hints,
        "mono_sub_warning": final_hints[0] if final_hints else None,
    }
    if step_error is not None and rollback_error is not None:
        result["error"] = f"{step_error}; rollback failed: {rollback_error}"
    elif rollback_error is not None:
        result["error"] = f"Rollback failed: {rollback_error}"
    elif step_error is not None:
        result["error"] = step_error
    if apply_error is not None:
        result["apply_error"] = apply_error
    if audition_error is not None:
        result["audition_error"] = audition_error
    if rollback_error is not None:
        result["rollback_error"] = rollback_error
    return result


# ---------------------------------------------------------------------------
# Deterministic nonlinear DSP synth simulator for offline CI & fault testing
# ---------------------------------------------------------------------------

class SimulatedSynthEngine:
    """Deterministic in-memory nonlinear DSP synth model with optional fault injection.

    Supports ``inverted_controls`` (unknown reversed VST knob polarity), seeded
    measurement noise (``noise_std``), silence faults (``silent`` / ``silent_when``),
    and optional WAV rendering for end-to-end reference-matching tests.
    """

    DEFAULT_PARAMS: dict[str, float] = {
        "filter_cutoff": 0.50,
        "filter_resonance": 0.20,
        "amp_attack": 0.10,
        "amp_decay": 0.40,
        "amp_sustain": 0.50,
        "sub_level": 0.30,
        "drive": 0.15,
        "stereo_width": 0.50,
    }

    _GROUPS: dict[str, str] = {
        "filter_cutoff": "filter",
        "filter_resonance": "filter",
        "amp_attack": "amp_env",
        "amp_decay": "amp_env",
        "amp_sustain": "amp_env",
        "sub_level": "osc",
        "drive": "fx",
        "stereo_width": "fx",
    }

    def __init__(
        self,
        initial_params: Mapping[str, float] | None = None,
        *,
        inverted_controls: Iterable[str] | None = None,
        noise_std: float = 0.0,
        seed: int = 42,
        silent: bool = False,
        silent_when: Callable[[dict[str, float]], bool] | None = None,
        polarity_metadata_known: bool = False,
    ) -> None:
        self._params: dict[str, float] = dict(self.DEFAULT_PARAMS)
        if initial_params:
            for k, v in initial_params.items():
                self._params[str(k)] = _clamp(float(v), 0.0, 1.0)
        self._keys: list[str] = list(self._params.keys())
        self._idx_to_key: dict[int, str] = {idx: k for idx, k in enumerate(self._keys)}
        self.inverted_controls: set[str] = {str(k) for k in (inverted_controls or ())}
        self.noise_std: float = max(0.0, float(noise_std))
        self.seed: int = int(seed)
        self._rng = random.Random(self.seed)
        self.silent: bool = bool(silent)
        self.silent_when = silent_when
        self.polarity_metadata_known: bool = bool(polarity_metadata_known)
        self.apply_count: int = 0
        self.audition_count: int = 0

    @property
    def params(self) -> dict[str, float]:
        return dict(self._params)

    def snapshot(self) -> dict[str, float]:
        return dict(self._params)

    def restore(self, snap: Mapping[str, float]) -> None:
        for k, v in snap.items():
            if k in self._params:
                self._params[k] = _clamp(float(v), 0.0, 1.0)

    def controls_map(self) -> dict[str, dict[str, Any]]:
        out: dict[str, dict[str, Any]] = {}
        for idx, k in enumerate(self._keys):
            pol = -1 if (self.polarity_metadata_known and k in self.inverted_controls) else 1
            out[k] = {
                "idx": idx,
                "index": idx,
                "name": k,
                "group": self._GROUPS.get(k, "other"),
                "value": round(self._params[k], 6),
                "polarity": pol,
            }
        return out

    def apply(self, changes: list[dict[str, Any]]) -> dict[str, Any]:
        self.apply_count += 1
        for c in changes:
            key = c.get("control")
            if key not in self._params and "param" in c:
                key = self._idx_to_key.get(int(c["param"]))
            if key in self._params:
                self._params[key] = _clamp(float(c["after"]), 0.0, 1.0)
        return {"ok": True, "applied": len(changes)}

    def _effective(self, key: str, default: float) -> float:
        raw = self._params.get(key, default)
        return (1.0 - raw) if key in self.inverted_controls else raw

    def measure_clean_features(self) -> dict[str, float]:
        """Compute deterministic noise-free nonlinear DSP acoustic features."""
        cutoff = self._effective("filter_cutoff", 0.5)
        reso = self._effective("filter_resonance", 0.2)
        attack = self._effective("amp_attack", 0.1)
        decay = self._effective("amp_decay", 0.4)
        sustain = self._effective("amp_sustain", 0.5)
        sub = self._effective("sub_level", 0.3)
        drive = self._effective("drive", 0.15)
        width = self._effective("stereo_width", 0.5)

        centroid_hz = 160.0 + 5200.0 * (cutoff ** 1.8) + 900.0 * drive + 450.0 * reso - 280.0 * sub
        attack_ms = 2.0 + 420.0 * (attack ** 2.1)
        sub_ratio = _clamp(0.12 + 0.68 * sub - 0.24 * cutoff + 0.08 * sustain, 0.02, 0.95)
        high_ratio = _clamp(0.04 + 0.55 * (cutoff ** 1.5) + 0.22 * drive + 0.10 * reso, 0.01, 0.85)
        crest_db = _clamp(15.5 - 7.5 * sustain - 4.0 * drive - 3.5 * attack + 3.0 * (1.0 - decay), 2.0, 20.0)
        stereo_w = _clamp(0.08 + 0.85 * width, 0.0, 1.0)
        peakiness = _clamp(0.08 + 0.84 * (reso ** 1.15) - 0.06 * drive + 0.04 * cutoff, 0.02, 0.98)
        return {
            "centroid_hz": round(max(60.0, centroid_hz), 2),
            "attack_ms": round(attack_ms, 2),
            "sub_ratio": round(sub_ratio, 4),
            "high_ratio": round(high_ratio, 4),
            "crest_db": round(crest_db, 2),
            "stereo_width": round(stereo_w, 4),
            "spectral_peakiness": round(peakiness, 4),
        }

    def audition(self) -> dict[str, Any]:
        self.audition_count += 1
        if self.silent or (self.silent_when is not None and self.silent_when(dict(self._params))):
            return {"ok": True, "silent": True}
        feats = self.measure_clean_features()
        if self.noise_std > 0.0:
            noisy: dict[str, float] = {}
            for k, v in feats.items():
                jitter = self._rng.gauss(0.0, self.noise_std * TIMBRAL_SCALES[k])
                lo, hi = _METRIC_BOUNDS[k]
                noisy[k] = round(_clamp(v + jitter, lo, hi), 4)
            feats = noisy
        return {"ok": True, "silent": False, **feats}

    def render_wav(self, path: str | Path, *, duration_sec: float = 0.8, sr: int = 22050, f0_hz: float = 130.81) -> Path:
        """Render a deterministic stereo 16-bit PCM WAV reflecting current synth settings."""
        out = Path(path)
        out.parent.mkdir(parents=True, exist_ok=True)
        cutoff = self._effective("filter_cutoff", 0.5)
        attack = self._effective("amp_attack", 0.1)
        sustain = self._effective("amp_sustain", 0.5)
        sub = self._effective("sub_level", 0.3)
        drive = self._effective("drive", 0.15)
        width = self._effective("stereo_width", 0.5)

        n_frames = max(256, int(sr * duration_sec))
        atk_sec = max(0.002, 0.002 + 0.35 * (attack ** 2.0))
        max_harm = max(2, min(14, int(round(2 + cutoff * 12))))
        drive_gain = 1.0 + 3.0 * drive
        phase_spread = width * 1.45

        pcm = bytearray()
        for i in range(n_frames):
            t = i / float(sr)
            if t < atk_sec:
                env = t / atk_sec
            else:
                dt = t - atk_sec
                env = sustain + (1.0 - sustain) * math.exp(-dt * 7.0)
            env *= min(1.0, (duration_sec - t) / 0.03) if t > duration_sec - 0.03 else 1.0

            sub_sig = sub * 0.9 * math.sin(2.0 * math.pi * (f0_hz * 0.5) * t)
            left = sub_sig
            right = sub_sig
            for h in range(1, max_harm + 1):
                freq = f0_hz * h
                if freq >= sr * 0.45:
                    break
                rolloff = (cutoff ** 0.6 + 0.25) / (h ** (1.6 - 0.9 * cutoff))
                left += rolloff * math.sin(2.0 * math.pi * freq * t)
                right += rolloff * math.sin(2.0 * math.pi * freq * t + phase_spread * (0.4 * h))

            lv = math.tanh(left * drive_gain) * env * 0.75
            rv = math.tanh(right * drive_gain) * env * 0.75
            pcm.extend(struct.pack("<hh", int(round(_clamp(lv, -1.0, 1.0) * 32767.0)), int(round(_clamp(rv, -1.0, 1.0) * 32767.0))))

        with wave.open(str(out), "wb") as wf:
            wf.setnchannels(2)
            wf.setsampwidth(2)
            wf.setframerate(sr)
            wf.writeframes(bytes(pcm))
        return out


__all__ = [
    "SOUND_TARGET_PROFILES",
    "TIMBRAL_METRICS",
    "TIMBRAL_SCALES",
    "SimulatedSynthEngine",
    "converge_sound_design",
    "extract_audio_timbre_features",
    "mono_sub_safety_hint",
    "resolve_sound_target",
    "score_timbral_distance",
]
