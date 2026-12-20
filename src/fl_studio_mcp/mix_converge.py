"""Closed-loop iterative mixing & mastering convergence engine.

Measure -> compute bounded EQ / limiter / stereo deltas -> apply under a scoped
checkpoint -> re-measure via live loopback audio -> converge or auto-rollback if
True Peak clips or tonal/loudness error worsens.

Heavy optional audio libraries (`numpy`, `scipy`, `soundfile`) are imported lazily
inside `loudness` / `live_audio` only when measuring live audio or reference files.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Callable

# ---------------------------------------------------------------------------
# Calibrated genre / delivery target profiles
# ---------------------------------------------------------------------------
# `bands_relative_db` follows `loudness.BANDS` order:
#   Sub (20-60), Bass (60-250), Low-Mid (250-500), Mid (500-2k), High-Mid (2k-6k), Air (6k-20k)
# Values are relative to integrated full-band RMS (dB), matching `loudness.measure()`.

GENRE_PROFILES: dict[str, dict[str, Any]] = {
    "modern_trap": {
        "description": "Punchy modern trap / hip-hop master with strong sub/bass weight and crisp top end.",
        "integrated_lufs": -8.5,
        "true_peak_ceiling_dbtp": -1.0,
        "width_side_mid": 0.48,
        "low_end_min_correlation": 0.65,
        "bands_relative_db": {
            "Sub": -4.0,
            "Bass": -3.0,
            "Low-Mid": -10.5,
            "Mid": -10.0,
            "High-Mid": -11.0,
            "Air": -13.0,
        },
    },
    "dnb": {
        "description": "Loud, tight Drum & Bass club master with controlled sub and forward upper mids.",
        "integrated_lufs": -7.5,
        "true_peak_ceiling_dbtp": -1.0,
        "width_side_mid": 0.50,
        "low_end_min_correlation": 0.70,
        "bands_relative_db": {
            "Sub": -4.5,
            "Bass": -3.5,
            "Low-Mid": -10.0,
            "Mid": -9.0,
            "High-Mid": -9.5,
            "Air": -12.0,
        },
    },
    "streaming_pop": {
        "description": "Balanced commercial streaming pop target with clear vocal mids and controlled low end.",
        "integrated_lufs": -11.0,
        "true_peak_ceiling_dbtp": -1.0,
        "width_side_mid": 0.52,
        "low_end_min_correlation": 0.55,
        "bands_relative_db": {
            "Sub": -7.0,
            "Bass": -4.5,
            "Low-Mid": -9.5,
            "Mid": -8.0,
            "High-Mid": -9.5,
            "Air": -12.5,
        },
    },
    "house_club": {
        "description": "Club-ready house / techno master with tight low-end punch and open hats.",
        "integrated_lufs": -8.0,
        "true_peak_ceiling_dbtp": -1.0,
        "width_side_mid": 0.50,
        "low_end_min_correlation": 0.70,
        "bands_relative_db": {
            "Sub": -4.5,
            "Bass": -3.0,
            "Low-Mid": -10.0,
            "Mid": -9.5,
            "High-Mid": -10.5,
            "Air": -12.0,
        },
    },
    "lofi_chill": {
        "description": "Warm, dynamic lo-fi / chill beat master with rolled-off highs and gentle loudness.",
        "integrated_lufs": -14.0,
        "true_peak_ceiling_dbtp": -1.2,
        "width_side_mid": 0.45,
        "low_end_min_correlation": 0.50,
        "bands_relative_db": {
            "Sub": -8.0,
            "Bass": -4.0,
            "Low-Mid": -7.5,
            "Mid": -8.5,
            "High-Mid": -13.0,
            "Air": -18.5,
        },
    },
    "hiphop_boom_bap": {
        "description": "Punchy golden-era boom-bap with warm low-mids and natural transient crest.",
        "integrated_lufs": -10.5,
        "true_peak_ceiling_dbtp": -1.0,
        "width_side_mid": 0.42,
        "low_end_min_correlation": 0.60,
        "bands_relative_db": {
            "Sub": -6.0,
            "Bass": -3.5,
            "Low-Mid": -8.5,
            "Mid": -8.5,
            "High-Mid": -11.0,
            "Air": -15.0,
        },
    },
    "rock_master": {
        "description": "Full-bodied rock / indie master with strong midrange presence and controlled bass.",
        "integrated_lufs": -10.0,
        "true_peak_ceiling_dbtp": -1.0,
        "width_side_mid": 0.55,
        "low_end_min_correlation": 0.50,
        "bands_relative_db": {
            "Sub": -9.0,
            "Bass": -4.5,
            "Low-Mid": -8.5,
            "Mid": -7.5,
            "High-Mid": -8.5,
            "Air": -13.0,
        },
    },
}

# Mapping from the 6 loudness bands into FL Studio's 3-band Master track EQ:
# band 0 (low): Sub + Bass around 110 Hz
# band 1 (mid): Low-Mid + Mid around 900 Hz
# band 2 (high): High-Mid + Air around 6500 Hz
_EQ_BAND_GROUPS: tuple[tuple[int, str, float, tuple[str, ...]], ...] = (
    (0, "Low", 110.0, ("Sub", "Bass")),
    (1, "Mid", 900.0, ("Low-Mid", "Mid")),
    (2, "High", 6500.0, ("High-Mid", "Air")),
)


@dataclass(frozen=True)
class TargetSpec:
    label: str
    integrated_lufs: float
    true_peak_ceiling_dbtp: float
    width_side_mid: float | None
    low_end_min_correlation: float
    bands_relative_db: dict[str, float]


def _finite_opt(value: Any) -> float | None:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    val = float(value)
    return val if math.isfinite(val) else None


def resolve_target(
    *,
    reference_path: str | None = None,
    profile: str | None = None,
    target_lufs: float | None = None,
    ceiling_dbtp: float = -1.0,
    measure_fn: Callable[[str], dict[str, Any]] | None = None,
) -> TargetSpec:
    """Resolve either a reference audio file or a built-in genre profile into a `TargetSpec`."""
    if reference_path is None and profile is None:
        profile = "streaming_pop"
    if isinstance(ceiling_dbtp, bool) or not isinstance(ceiling_dbtp, (int, float)) or not math.isfinite(ceiling_dbtp) or not -6.0 <= ceiling_dbtp <= 0.0:
        raise ValueError("ceiling_dbtp must be finite and between -6.0 and 0.0")
    if target_lufs is not None and (
        isinstance(target_lufs, bool) or not isinstance(target_lufs, (int, float)) or not math.isfinite(target_lufs) or not -30.0 <= target_lufs <= -3.0
    ):
        raise ValueError("target_lufs must be finite and between -30.0 and -3.0")

    if reference_path is not None:
        if measure_fn is None:
            from .loudness import measure as measure_fn
        try:
            ref = measure_fn(reference_path)
        except ImportError as exc:
            raise RuntimeError(
                'Measuring a reference audio file requires optional `[audio]` dependencies '
                '(`numpy`, `scipy`, `soundfile`). Install with: pip install "flmcp-studio[audio]"'
            ) from exc
        ref_lufs = _finite_opt(ref.get("integrated_lufs"))
        if ref_lufs is None:
            raise ValueError(f"Reference file appears silent or too short to measure LUFS: {reference_path}")
        bands: dict[str, float] = {}
        for bname, binfo in (ref.get("bands") or {}).items():
            rel = _finite_opt((binfo or {}).get("relative_db")) if isinstance(binfo, dict) else None
            if rel is not None:
                bands[bname] = rel
        ref_low_corr = _finite_opt(ref.get("low_end_correlation"))
        return TargetSpec(
            label=f"reference:{reference_path}",
            integrated_lufs=float(target_lufs if target_lufs is not None else ref_lufs),
            true_peak_ceiling_dbtp=float(ceiling_dbtp),
            width_side_mid=_finite_opt(ref.get("width_side_mid")),
            low_end_min_correlation=max(0.45, ref_low_corr if ref_low_corr is not None else 0.55),
            bands_relative_db=bands,
        )

    assert profile is not None
    key = profile.strip().lower()
    if key not in GENRE_PROFILES:
        raise ValueError(f"Unknown genre profile {profile!r}. Choose from {', '.join(sorted(GENRE_PROFILES))}")
    p = GENRE_PROFILES[key]
    return TargetSpec(
        label=f"profile:{key}",
        integrated_lufs=float(target_lufs if target_lufs is not None else p["integrated_lufs"]),
        true_peak_ceiling_dbtp=float(min(ceiling_dbtp, p["true_peak_ceiling_dbtp"])),
        width_side_mid=float(p["width_side_mid"]),
        low_end_min_correlation=float(p["low_end_min_correlation"]),
        bands_relative_db=dict(p["bands_relative_db"]),
    )


def score_measurement(measured: dict[str, Any], target: TargetSpec) -> dict[str, Any]:
    """Compute signed deltas and a scalar composite error score (lower is better; 0 = exact match)."""
    lufs = _finite_opt(measured.get("integrated_lufs"))
    tp = _finite_opt(measured.get("true_peak_dbtp"))
    width = _finite_opt(measured.get("width_side_mid"))
    low_corr = _finite_opt(measured.get("low_end_correlation"))

    lufs_delta = (lufs - target.integrated_lufs) if lufs is not None else None
    tp_excess = max(0.0, tp - target.true_peak_ceiling_dbtp) if tp is not None else 0.0
    width_delta = (
        width - target.width_side_mid
        if width is not None and target.width_side_mid is not None
        else None
    )

    band_deltas: dict[str, float] = {}
    raw_bands = measured.get("bands") or {}
    for bname, tgt_rel in target.bands_relative_db.items():
        b_entry = raw_bands.get(bname)
        m_rel = _finite_opt(b_entry.get("relative_db")) if isinstance(b_entry, dict) else None
        if m_rel is not None:
            band_deltas[bname] = round(m_rel - tgt_rel, 2)

    # Composite scalar error: weighted LUFS error + mean tonal error + heavy penalty for TP clipping + stereo/mono issues.
    lufs_err = abs(lufs_delta) if lufs_delta is not None else 12.0
    tonal_err = (sum(abs(v) for v in band_deltas.values()) / len(band_deltas)) if band_deltas else 0.0
    width_err = abs(width_delta) * 4.0 if width_delta is not None else 0.0
    mono_penalty = max(0.0, target.low_end_min_correlation - low_corr) * 5.0 if low_corr is not None else 0.0
    tp_penalty = tp_excess * 4.0

    composite = round(lufs_err * 0.45 + tonal_err * 0.40 + width_err * 0.15 + tp_penalty + mono_penalty, 3)
    return {
        "composite_error": composite,
        "lufs_delta_db": round(lufs_delta, 2) if lufs_delta is not None else None,
        "true_peak_dbtp": round(tp, 2) if tp is not None else None,
        "true_peak_excess_db": round(tp_excess, 2),
        "width_delta": round(width_delta, 3) if width_delta is not None else None,
        "low_end_correlation": round(low_corr, 3) if low_corr is not None else None,
        "band_deltas_db": band_deltas,
    }


def _clamp_directional(cur: float, step: float, lo: float, hi: float) -> float | None:
    """Apply `step` within `[lo, hi]` without ever reversing the intended direction when `cur` starts out-of-bounds."""
    if not (math.isfinite(cur) and math.isfinite(step)) or step == 0.0:
        return None
    if step < 0.0:
        if cur <= lo:
            return None
        return max(lo, cur + step)
    if cur >= hi:
        return None
    return min(hi, cur + step)


def plan_master_iteration(
    measured: dict[str, Any],
    target: TargetSpec,
    current_eq: list[dict[str, Any]],
    current_volume_db: float,
    current_stereo_sep: float,
    *,
    damping: float = 0.65,
    max_eq_step_db: float = 3.0,
    max_gain_step_db: float = 4.0,
    adjust_eq: bool = True,
    adjust_gain: bool = True,
    adjust_stereo: bool = True,
    eq_tolerance_db: float = 1.2,
    lufs_tolerance_db: float = 0.7,
) -> dict[str, Any]:
    """Compute a damped, safe adjustment step for the Master track from the current measurement."""
    scored = score_measurement(measured, target)
    actions: list[dict[str, Any]] = []

    # 1. Tonal balance -> Master 3-band EQ (damped, bounded within +-6 dB total).
    eq_by_band = {int(b.get("band", idx)): b for idx, b in enumerate(current_eq)}
    band_deltas = scored["band_deltas_db"]
    if adjust_eq and band_deltas:
        for band_idx, label, default_hz, members in _EQ_BAND_GROUPS:
            vals = [band_deltas[m] for m in members if m in band_deltas]
            if not vals:
                continue
            avg_delta = sum(vals) / len(vals)
            if abs(avg_delta) < eq_tolerance_db:
                continue
            raw_step = -avg_delta * damping
            step_db = max(-max_eq_step_db, min(max_eq_step_db, raw_step))
            cur_gain = float((eq_by_band.get(band_idx) or {}).get("gain_db", 0.0) or 0.0)
            clamped = _clamp_directional(cur_gain, step_db, -6.0, 6.0)
            if clamped is None:
                continue
            new_gain = round(clamped, 2)
            if abs(new_gain - cur_gain) < 0.25:
                continue
            actions.append({
                "kind": "eq_band",
                "track": 0,
                "band": band_idx,
                "label": label,
                "freq_hz": default_hz,
                "before_db": round(cur_gain, 2),
                "after_db": new_gain,
                "delta_db": round(new_gain - cur_gain, 2),
                "reason": f"{'/'.join(members)} average error {avg_delta:+.1f} dB vs target",
            })

    # 2. Loudness + True-Peak safety -> Master fader / headroom trim (bounded to safe range).
    lufs_delta = scored["lufs_delta_db"]
    tp_excess = scored["true_peak_excess_db"]
    if adjust_gain and math.isfinite(current_volume_db):
        gain_step = 0.0
        reason = ""
        if tp_excess > 0.15:
            # Priority: protect true-peak ceiling immediately!
            gain_step = -min(max_gain_step_db, tp_excess + 0.3)
            reason = f"True Peak {scored['true_peak_dbtp']:+.1f} dBTP exceeds ceiling {target.true_peak_ceiling_dbtp:+.1f} dBTP"
        elif lufs_delta is not None and abs(lufs_delta) >= lufs_tolerance_db:
            desired = -lufs_delta * damping
            # Do not push Master above ceiling headroom if we know current True Peak!
            cur_tp = scored["true_peak_dbtp"]
            if desired > 0 and cur_tp is not None:
                headroom = max(0.0, target.true_peak_ceiling_dbtp - cur_tp - 0.1)
                if headroom < 0.25:
                    desired = 0.0
                else:
                    desired = min(desired, headroom)
            gain_step = max(-max_gain_step_db, min(max_gain_step_db, desired))
            if abs(gain_step) >= 0.25:
                reason = f"Integrated loudness {lufs_delta:+.1f} LU vs {target.integrated_lufs:+.1f} LUFS target"

        if abs(gain_step) >= 0.25:
            clamped_vol = _clamp_directional(current_volume_db, gain_step, -18.0, 3.0)
            if clamped_vol is not None:
                new_vol = round(clamped_vol, 2)
                if abs(new_vol - current_volume_db) >= 0.2:
                    actions.append({
                        "kind": "master_volume_db",
                        "track": 0,
                        "before_db": round(current_volume_db, 2),
                        "after_db": new_vol,
                        "delta_db": round(new_vol - current_volume_db, 2),
                        "reason": reason,
                    })

    # 3. Stereo image / low-end mono safety -> FL Mixer stereo separation (-1.0 widest .. +1.0 merged mono).
    width_delta = scored["width_delta"]
    low_corr = scored["low_end_correlation"]
    if adjust_stereo and math.isfinite(current_stereo_sep):
        sep_step = 0.0
        sep_reason = ""
        if low_corr is not None and low_corr < target.low_end_min_correlation - 0.15:
            # Positive moves toward +1.0 (merged/mono) to fix poor low-end mono correlation.
            sep_step = +0.15
            sep_reason = f"Low-end mono correlation {low_corr:.2f} below {target.low_end_min_correlation:.2f}"
        elif width_delta is not None and abs(width_delta) >= 0.10:
            # width_delta > 0 (too wide) -> positive (more merged); width_delta < 0 (too narrow) -> negative (wider).
            sep_step = max(-0.20, min(0.20, width_delta * 0.6))
            sep_reason = f"Stereo width {width_delta:+.2f} vs target {target.width_side_mid:.2f}"
        if abs(sep_step) >= 0.04:
            clamped_sep = _clamp_directional(current_stereo_sep, sep_step, -0.5, 0.5)
            if clamped_sep is not None:
                new_sep = round(clamped_sep, 3)
                if abs(new_sep - current_stereo_sep) >= 0.03:
                    actions.append({
                        "kind": "stereo_separation",
                        "track": 0,
                        "before": round(current_stereo_sep, 3),
                        "after": new_sep,
                        "delta": round(new_sep - current_stereo_sep, 3),
                        "reason": sep_reason,
                    })

    has_signal = lufs_delta is not None and bool(band_deltas)
    converged = (
        has_signal
        and not actions
        and tp_excess <= 0.15
        and abs(lufs_delta) < lufs_tolerance_db
        and all(abs(v) < eq_tolerance_db * 1.3 for v in band_deltas.values())
    )
    return {
        "scored": scored,
        "actions": actions,
        "converged": converged,
        "has_signal": has_signal,
    }


def plan_unmask_actions(
    masking_report: dict[str, Any],
    *,
    primary_track: int,
    secondary_track: int,
    current_secondary_eq: list[dict[str, Any]],
    max_cut_db: float = 4.5,
    max_bands: int = 2,
    use_sidechain_for_low_end: bool = True,
) -> dict[str, Any]:
    """Derive targeted EQ cuts (and optional sub/bass sidechain) on `secondary_track` from a masking report."""
    clashes = masking_report.get("clashes") or []
    if not clashes:
        return {
            "ok": True,
            "primary_track": primary_track,
            "secondary_track": secondary_track,
            "eq_cuts": [],
            "recommend_sidechain": False,
            "reason": "No significant spectral clashes detected between the two tracks.",
        }

    # Map masking bands (8 bands) onto FL's 3-band track EQ (0: <=250 Hz, 1: 250-2500 Hz, 2: >2500 Hz).
    eq_by_band = {int(b.get("band", idx)): b for idx, b in enumerate(current_secondary_eq)}
    used_eq_slots: set[int] = set()
    eq_cuts: list[dict[str, Any]] = []
    recommend_sidechain = False

    for clash in clashes:
        lo, hi = clash["hz"]
        center = float(clash["center_hz"])
        overlap = float(clash["overlap"])
        if hi <= 250 and use_sidechain_for_low_end:
            recommend_sidechain = True
        if len(eq_cuts) >= max_bands:
            continue
        eq_slot = 0 if hi <= 250 else (1 if hi <= 2500 else 2)
        if eq_slot in used_eq_slots:
            continue
        used_eq_slots.add(eq_slot)
        cut_mag = round(min(max_cut_db, 1.5 + overlap * 3.0), 2)
        cur_gain = float((eq_by_band.get(eq_slot) or {}).get("gain_db", 0.0) or 0.0)
        clamped_cut = _clamp_directional(cur_gain, -cut_mag, -12.0, 12.0)
        if clamped_cut is None:
            continue
        new_gain = round(clamped_cut, 2)
        if abs(new_gain - cur_gain) < 0.2:
            continue
        eq_cuts.append({
            "track": secondary_track,
            "band": eq_slot,
            "clash_band": clash["band"],
            "freq_hz": center,
            "bandwidth": 0.45 if eq_slot == 1 else 0.55,
            "before_db": round(cur_gain, 2),
            "after_db": new_gain,
            "cut_db": round(new_gain - cur_gain, 2),
            "overlap": overlap,
            "severity": clash["severity"],
        })

    return {
        "ok": True,
        "primary_track": primary_track,
        "secondary_track": secondary_track,
        "eq_cuts": eq_cuts,
        "recommend_sidechain": recommend_sidechain,
        "overall_overlap_before": masking_report.get("overall_overlap", 0.0),
    }


def list_profiles() -> dict[str, dict[str, Any]]:
    """Return human-readable summary of all built-in mastering reference profiles."""
    return {
        name: {
            "description": p["description"],
            "integrated_lufs": p["integrated_lufs"],
            "true_peak_ceiling_dbtp": p["true_peak_ceiling_dbtp"],
            "width_side_mid": p["width_side_mid"],
            "bands_relative_db": dict(p["bands_relative_db"]),
        }
        for name, p in GENRE_PROFILES.items()
    }
