"""Closed-loop multi-track mix convergence engine with strict non-regression rollback.

Provides three composable closed-loop controllers plus a deterministic multi-band
stereo DSP mixer simulator for offline CI benchmarking and fault verification:

* ``converge_kick_bass_unmask`` — Iterative 40–140 Hz kick/bass pocket carving and
  low-end mono correlation guard with automatic rollback on regression.
* ``converge_vocal_pocket`` — Iterative 1.5–4 kHz instrumental pocket carving,
  5–9 kHz vocal de-essing, and vocal/instrumental level balance with rollback.
* ``converge_multitrack_mix`` — Full multi-track closed-loop orchestrator combining
  role gain balance, kick/bass unmasking, vocal pocket, harshness/mud control,
  stereo/phase cleanup, and Master True-Peak/LUFS protection under strict
  non-regression rollback (``final_score >= baseline_score`` and
  ``true_peak_dbtp <= ceiling_dbtp + 0.05``).
* ``SimulatedMixerEngine`` & ``run_simulated_mix_benchmark`` — 6 realistic broken
  multi-track mix scenarios (including an adversarial inverted-EQ plugin fault)
  evaluated against an Ears-style 0–100 composite score.

Pure standard library at import time (zero eager ``numpy``/``scipy`` imports) so
``tests/test_lazy_imports.py`` stays 100% green. Python 3.10+. Never prints to stdout.
"""

from __future__ import annotations

import copy
import inspect
import logging
import math
from typing import Any, Callable, Iterable, Mapping

log = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Multi-band spectral & role balance definitions
# ---------------------------------------------------------------------------

# (band_key, low_hz, high_hz, center_hz, k_weight_db)
MIX_BANDS: tuple[tuple[str, float, float, float, float], ...] = (
    ("sub", 40.0, 80.0, 60.0, -3.2),
    ("bass", 80.0, 140.0, 105.0, -1.2),
    ("low_mid", 200.0, 450.0, 310.0, 0.0),
    ("mid", 500.0, 1500.0, 900.0, 0.4),
    ("presence", 1500.0, 4000.0, 2700.0, 3.0),
    ("sibilance", 5000.0, 9000.0, 6800.0, 3.8),
    ("air", 9000.0, 16000.0, 12000.0, 3.6),
)

_BAND_CENTERS: dict[str, float] = {b[0]: b[3] for b in MIX_BANDS}
_BAND_K_WEIGHTS: dict[str, float] = {b[0]: b[4] for b in MIX_BANDS}

# Relative LUFS offsets (dB vs kick = 0.0 dB), aligned with mix_balance.ROLE_BALANCE_PROFILES.
DEFAULT_ROLE_OFFSETS_DB: dict[str, float] = {
    "kick": 0.0,
    "bass_808": -1.5,
    "drums": -2.0,
    "vocal": 1.0,
    "lead": -3.5,
    "chords_pad": -5.5,
    "fx_perc": -8.0,
}

_FLOOR_DB = -96.0


# ---------------------------------------------------------------------------
# Pure-stdlib numeric & callback helpers
# ---------------------------------------------------------------------------

def _clamp(value: float, lo: float, hi: float) -> float:
    return max(lo, min(hi, float(value)))


def _is_finite(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(float(value))


def _db_to_power(db: float) -> float:
    if db <= _FLOOR_DB:
        return 0.0
    return 10.0 ** (db / 10.0)


def _power_to_db(pwr: float) -> float:
    if pwr <= 1e-12:
        return _FLOOR_DB
    return 10.0 * math.log10(pwr)


def _pick_float(mapping: Mapping[str, Any], *keys: str, default: float | None = None) -> float | None:
    for key in keys:
        val = mapping.get(key)
        if _is_finite(val):
            return float(val)
    return default


def _lookup_track_float(mapping: Mapping[Any, Any], track: int, default: float) -> float:
    """Look up a finite float by either integer or JSON-string track key."""
    t_int = int(track)
    raw = mapping.get(t_int)
    if not _is_finite(raw):
        raw = mapping.get(str(t_int))
    return float(raw) if _is_finite(raw) else default


def _call_eq(
    apply_eq_fn: Callable[..., Any],
    *,
    track: int,
    band: int,
    freq_hz: float,
    gain_db: float,
    bandwidth: float = 0.5,
) -> Any:
    """Invoke ``apply_eq_fn`` adapting cleanly to its declared parameter signature."""
    payload = {
        "track": int(track),
        "band": int(band),
        "freq_hz": round(float(freq_hz), 1),
        "gain_db": round(float(gain_db), 2),
        "bandwidth": round(float(bandwidth), 3),
    }
    try:
        sig = inspect.signature(apply_eq_fn)
    except (TypeError, ValueError):
        return apply_eq_fn(**payload)
    params = sig.parameters
    has_var_kw = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values())
    if has_var_kw:
        return apply_eq_fn(**payload)
    filtered = {k: v for k, v in payload.items() if k in params}
    if "db" in params and "gain_db" not in params:
        filtered["db"] = payload["gain_db"]
    return apply_eq_fn(**filtered)


def _call_gain(
    apply_gain_fn: Callable[..., Any],
    *,
    track: int,
    gain_db: float,
) -> Any:
    """Invoke ``apply_gain_fn`` supporting ``gain_db`` or ``db`` keyword/positional args."""
    val = round(float(gain_db), 2)
    try:
        sig = inspect.signature(apply_gain_fn)
    except (TypeError, ValueError):
        return apply_gain_fn(track=int(track), gain_db=val)
    params = sig.parameters
    has_var_kw = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values())
    if has_var_kw or "gain_db" in params:
        return apply_gain_fn(track=int(track), gain_db=val)
    if "db" in params:
        return apply_gain_fn(track=int(track), db=val)
    if "volume_db" in params:
        return apply_gain_fn(track=int(track), volume_db=val)
    return apply_gain_fn(int(track), val)


def _eq_transfer_db(freq_hz: float, center_hz: float, gain_db: float, bandwidth: float = 0.5) -> float:
    """Smooth log-frequency parametric bell transfer function in dB."""
    if abs(gain_db) < 1e-6 or freq_hz <= 0.0 or center_hz <= 0.0:
        return 0.0
    sigma_oct = max(0.28, float(bandwidth) * 1.35)
    dist_oct = math.log2(freq_hz / center_hz)
    return gain_db * math.exp(-0.5 * (dist_oct / sigma_oct) ** 2)


def _compute_band_masking_db(primary_db: float, secondary_db: float) -> float:
    """Perceptual spectral masking overlap (dB) when secondary competes with primary."""
    if primary_db <= -42.0 or secondary_db <= -42.0:
        return 0.0
    activity = _clamp((secondary_db + 42.0) / 16.0, 0.0, 1.0)
    return round(max(0.0, 10.0 + (secondary_db - primary_db)) * activity, 3)


# ---------------------------------------------------------------------------
# 1. Closed-Loop Kick / Bass Low-End Unmasking
# ---------------------------------------------------------------------------

def converge_kick_bass_unmask(
    *,
    kick_track: int,
    bass_track: int,
    measure_pair_fn: Callable[[], dict[str, Any]],
    apply_eq_fn: Callable[..., Any],
    apply_gain_fn: Callable[..., Any],
    max_iterations: int = 4,
    target_masking_db: float = 3.0,
    dry_run: bool = False,
    min_correlation: float = 0.65,
) -> dict[str, Any]:
    """Iteratively unmask 40–140 Hz kick/bass clash with mono-correlation & rollback safety.

    Measures low-end overlap masking and mono correlation, applies damped complementary
    EQ pocket carving (plus optional sub/level trim on the bass track), re-measures,
    and automatically rolls back to the best checkpoint if masking fails to decrease or
    low-end mono correlation degrades.
    """
    if isinstance(kick_track, bool) or not isinstance(kick_track, int) or kick_track < 1:
        raise ValueError("kick_track must be an insert track index >= 1")
    if isinstance(bass_track, bool) or not isinstance(bass_track, int) or bass_track < 1:
        raise ValueError("bass_track must be an insert track index >= 1")
    if kick_track == bass_track:
        raise ValueError("kick_track and bass_track must be distinct tracks")
    if isinstance(max_iterations, bool) or not isinstance(max_iterations, int) or not 1 <= max_iterations <= 16:
        raise ValueError("max_iterations must be an integer between 1 and 16")
    if not _is_finite(target_masking_db) or float(target_masking_db) < 0.0:
        raise ValueError("target_masking_db must be finite and >= 0.0")
    if not _is_finite(min_correlation) or not -1.0 <= float(min_correlation) <= 1.0:
        raise ValueError("min_correlation must be finite and between -1.0 and 1.0")

    try:
        base_meas = measure_pair_fn()
    except Exception as exc:  # noqa: BLE001
        err_msg = str(exc) or type(exc).__name__
        return {
            "ok": False,
            "dry_run": dry_run,
            "error": f"Baseline kick/bass measurement failed: {err_msg}",
            "converged": False,
            "kick_track": kick_track,
            "bass_track": bass_track,
            "iterations_used": 0,
            "best_iteration": 0,
            "rolled_back_to_best": False,
            "history": [],
        }
    if (
        not isinstance(base_meas, Mapping)
        or base_meas.get("ok") is False
        or base_meas.get("silent") is True
    ):
        return {
            "ok": False,
            "dry_run": dry_run,
            "error": "Baseline kick/bass measurement returned silence or failure; aborted without mutating.",
            "converged": False,
            "kick_track": kick_track,
            "bass_track": bass_track,
            "iterations_used": 0,
            "best_iteration": 0,
            "rolled_back_to_best": False,
            "history": [],
        }

    base_mask = _pick_float(base_meas, "masking_db", "low_end_masking_db", "overlap_db")
    if base_mask is None:
        return {
            "ok": False,
            "dry_run": dry_run,
            "error": "Baseline measurement missing finite masking_db; aborted without mutating.",
            "converged": False,
            "kick_track": kick_track,
            "bass_track": bass_track,
            "iterations_used": 0,
            "best_iteration": 0,
            "rolled_back_to_best": False,
            "history": [],
        }

    base_corr = _pick_float(base_meas, "low_end_correlation", "mono_correlation", default=0.85)
    assert base_corr is not None
    base_clash_hz = _clamp(
        _pick_float(base_meas, "clash_freq_hz", default=60.0) or 60.0, 40.0, 140.0
    )

    def _pair_cost(mask_db: float, corr: float) -> float:
        return float(mask_db) + max(0.0, float(min_correlation) - float(corr)) * 14.0

    default_kick_hz = 95.0 if base_clash_hz <= 75.0 else 58.0
    init_bass_hz = _pick_float(base_meas, "bass_eq_hz", default=base_clash_hz)
    init_bass_bw = _pick_float(base_meas, "bass_eq_bw", "bass_eq_bandwidth", default=0.5)
    init_kick_hz = _pick_float(base_meas, "kick_eq_hz", default=default_kick_hz)
    init_kick_bw = _pick_float(base_meas, "kick_eq_bw", "kick_eq_bandwidth", default=0.5)
    assert init_bass_hz is not None and init_bass_bw is not None
    assert init_kick_hz is not None and init_kick_bw is not None

    init_state = {
        "bass_eq_db": float(_pick_float(base_meas, "bass_eq_db", default=0.0) or 0.0),
        "bass_eq_hz": _clamp(init_bass_hz, 20.0, 18000.0),
        "bass_eq_bw": _clamp(init_bass_bw, 0.15, 1.5),
        "kick_eq_db": float(_pick_float(base_meas, "kick_eq_db", default=0.0) or 0.0),
        "kick_eq_hz": _clamp(init_kick_hz, 20.0, 18000.0),
        "kick_eq_bw": _clamp(init_kick_bw, 0.15, 1.5),
        "bass_gain_db": float(_pick_float(base_meas, "bass_gain_db", default=0.0) or 0.0),
    }

    best_state = dict(init_state)
    cur_state = dict(init_state)
    best_mask = float(base_mask)
    best_corr = float(base_corr)
    best_cost = _pair_cost(best_mask, best_corr)
    best_iteration = 0
    cur_meas: Mapping[str, Any] = base_meas

    def _plan_step(meas: Mapping[str, Any], st: dict[str, float], damping: float, eq_enabled: bool) -> dict[str, Any]:
        mask_db = float(_pick_float(meas, "masking_db", "low_end_masking_db", "overlap_db", default=best_mask) or 0.0)
        corr = float(_pick_float(meas, "low_end_correlation", "mono_correlation", default=best_corr) or 0.85)
        clash_hz = _clamp(_pick_float(meas, "clash_freq_hz", default=st["bass_eq_hz"]) or 60.0, 40.0, 140.0)
        bass_low = _pick_float(meas, "bass_low_db")
        kick_low = _pick_float(meas, "kick_low_db")
        sub_excess = float(_pick_float(meas, "bass_sub_excess_db", default=0.0) or 0.0)

        excess = max(0.0, mask_db - float(target_masking_db))
        eq_edits: list[dict[str, Any]] = []
        gain_edits: list[dict[str, Any]] = []
        next_state = dict(st)

        if eq_enabled and (excess > 0.15 or sub_excess > 1.5 or corr < min_correlation):
            raw_cut = -min(4.8, max(1.0, excess * 0.68 + max(0.0, sub_excess * 0.35))) * damping
            new_bass_eq = round(_clamp(st["bass_eq_db"] + raw_cut, -10.5, 0.0), 2)
            eff_bw = _clamp(float(_pick_float(meas, "clash_bw", default=0.65) or 0.65), 0.40, 0.90)
            eff_hz = clash_hz
            if st["bass_eq_db"] <= -0.5 and abs(math.log2(max(20.0, clash_hz) / max(20.0, st["bass_eq_hz"]))) > 0.25:
                eff_hz = math.sqrt(st["bass_eq_hz"] * clash_hz)
                eff_bw = max(eff_bw, 0.78)
            if abs(new_bass_eq - st["bass_eq_db"]) >= 0.2:
                next_state["bass_eq_db"] = new_bass_eq
                next_state["bass_eq_hz"] = round(eff_hz, 1)
                next_state["bass_eq_bw"] = round(eff_bw, 3)
                eq_edits.append({
                    "track": bass_track,
                    "band": 0,
                    "freq_hz": round(eff_hz, 1),
                    "before_db": round(st["bass_eq_db"], 2),
                    "after_db": new_bass_eq,
                    "bandwidth": round(eff_bw, 3),
                    "reason": f"Carve {eff_hz:.0f} Hz bass pocket for kick ({mask_db:.1f} dB masking)",
                })

            # Modest complementary kick punch lift away from the clash if masking is heavy.
            if excess >= 3.5 and st["kick_eq_db"] < 1.5:
                kick_hz = 78.0
                kick_bw = 0.60
                new_kick_eq = round(_clamp(st["kick_eq_db"] + 0.8 * damping, 0.0, 1.8), 2)
                if abs(new_kick_eq - st["kick_eq_db"]) >= 0.2:
                    next_state["kick_eq_db"] = new_kick_eq
                    next_state["kick_eq_hz"] = kick_hz
                    next_state["kick_eq_bw"] = kick_bw
                    eq_edits.append({
                        "track": kick_track,
                        "band": 0,
                        "freq_hz": kick_hz,
                        "before_db": round(st["kick_eq_db"], 2),
                        "after_db": new_kick_eq,
                        "bandwidth": kick_bw,
                        "reason": f"Complementary kick clarity nudge at {kick_hz:.0f} Hz",
                    })

        # Trim bass gain if bass dominates kick low-end or EQ is disabled/saturated.
        needs_gain_trim = (
            (bass_low is not None and kick_low is not None and bass_low > kick_low + 1.2)
            or (excess > 0.5 and (not eq_enabled or next_state["bass_eq_db"] <= -9.5))
            or (corr < min_correlation - 0.12)
        )
        if needs_gain_trim and (excess > 0.2 or corr < min_correlation):
            dom_diff = (bass_low - kick_low) if (bass_low is not None and kick_low is not None) else excess * 0.5
            trim = -min(2.8, max(0.6, max(dom_diff, excess * 0.45) * 0.55)) * damping
            floor_gain = init_state["bass_gain_db"] - 6.0
            new_bass_gain = round(_clamp(st["bass_gain_db"] + trim, floor_gain, init_state["bass_gain_db"]), 2)
            if abs(new_bass_gain - st["bass_gain_db"]) >= 0.2:
                next_state["bass_gain_db"] = new_bass_gain
                gain_edits.append({
                    "track": bass_track,
                    "before_db": round(st["bass_gain_db"], 2),
                    "after_db": new_bass_gain,
                    "delta_db": round(new_bass_gain - st["bass_gain_db"], 2),
                    "reason": "Low-end level trim on bass to clear kick transient headroom",
                })

        return {"eq_edits": eq_edits, "gain_edits": gain_edits, "next_state": next_state}

    def _mark_eq_edit(edit: Mapping[str, Any]) -> None:
        t_id = int(edit["track"])
        if t_id == bass_track:
            cur_state["bass_eq_db"] = float(edit["after_db"])
            cur_state["bass_eq_hz"] = float(edit["freq_hz"])
            cur_state["bass_eq_bw"] = float(edit["bandwidth"])
        elif t_id == kick_track:
            cur_state["kick_eq_db"] = float(edit["after_db"])
            cur_state["kick_eq_hz"] = float(edit["freq_hz"])
            cur_state["kick_eq_bw"] = float(edit["bandwidth"])

    def _mark_gain_edit(edit: Mapping[str, Any]) -> None:
        if int(edit["track"]) == bass_track:
            cur_state["bass_gain_db"] = float(edit["after_db"])

    def _restore_to(target_st: dict[str, float]) -> tuple[bool, str | None]:
        nonlocal cur_state
        errors: list[str] = []
        if (
            abs(cur_state["bass_eq_db"] - target_st["bass_eq_db"]) >= 1e-4
            or abs(cur_state["bass_eq_hz"] - target_st["bass_eq_hz"]) >= 1e-3
            or abs(cur_state["bass_eq_bw"] - target_st["bass_eq_bw"]) >= 1e-4
        ):
            try:
                rb = _call_eq(
                    apply_eq_fn,
                    track=bass_track,
                    band=0,
                    freq_hz=target_st["bass_eq_hz"],
                    gain_db=target_st["bass_eq_db"],
                    bandwidth=target_st["bass_eq_bw"],
                )
                if isinstance(rb, Mapping) and rb.get("ok") is False:
                    errors.append(str(rb.get("error") or "restore bass EQ returned ok=False"))
                else:
                    cur_state["bass_eq_db"] = target_st["bass_eq_db"]
                    cur_state["bass_eq_hz"] = target_st["bass_eq_hz"]
                    cur_state["bass_eq_bw"] = target_st["bass_eq_bw"]
            except Exception as exc:  # noqa: BLE001
                errors.append(str(exc) or type(exc).__name__)
        if (
            abs(cur_state["kick_eq_db"] - target_st["kick_eq_db"]) >= 1e-4
            or abs(cur_state["kick_eq_hz"] - target_st["kick_eq_hz"]) >= 1e-3
            or abs(cur_state["kick_eq_bw"] - target_st["kick_eq_bw"]) >= 1e-4
        ):
            try:
                rb = _call_eq(
                    apply_eq_fn,
                    track=kick_track,
                    band=0,
                    freq_hz=target_st["kick_eq_hz"],
                    gain_db=target_st["kick_eq_db"],
                    bandwidth=target_st["kick_eq_bw"],
                )
                if isinstance(rb, Mapping) and rb.get("ok") is False:
                    errors.append(str(rb.get("error") or "restore kick EQ returned ok=False"))
                else:
                    cur_state["kick_eq_db"] = target_st["kick_eq_db"]
                    cur_state["kick_eq_hz"] = target_st["kick_eq_hz"]
                    cur_state["kick_eq_bw"] = target_st["kick_eq_bw"]
            except Exception as exc:  # noqa: BLE001
                errors.append(str(exc) or type(exc).__name__)
        if abs(cur_state["bass_gain_db"] - target_st["bass_gain_db"]) >= 1e-4:
            try:
                rb = _call_gain(apply_gain_fn, track=bass_track, gain_db=target_st["bass_gain_db"])
                if isinstance(rb, Mapping) and rb.get("ok") is False:
                    errors.append(str(rb.get("error") or "restore bass gain returned ok=False"))
                else:
                    cur_state["bass_gain_db"] = target_st["bass_gain_db"]
            except Exception as exc:  # noqa: BLE001
                errors.append(str(exc) or type(exc).__name__)
        if errors:
            return False, "; ".join(errors)
        cur_state = dict(target_st)
        return True, None

    already_ok = best_mask <= float(target_masking_db) and best_corr >= float(min_correlation)
    if dry_run or already_ok:
        preview = None if already_ok else _plan_step(base_meas, best_state, 1.0, True)
        return {
            "ok": True,
            "dry_run": dry_run,
            "converged": already_ok,
            "kick_track": kick_track,
            "bass_track": bass_track,
            "baseline_masking_db": round(float(base_mask), 3),
            "final_masking_db": round(best_mask, 3),
            "masking_reduction_db": 0.0,
            "baseline_correlation": round(float(base_corr), 3),
            "final_correlation": round(best_corr, 3),
            "iterations_used": 0,
            "best_iteration": 0,
            "rolled_back_to_best": False,
            "proposed_eq": preview["eq_edits"] if preview else [],
            "proposed_gain": preview["gain_edits"] if preview else [],
            "applied_eq": [],
            "applied_gain": [],
            "history": [],
        }

    damping = 1.0
    eq_enabled = True
    rolled_back = False
    applied_eq: list[dict[str, Any]] = []
    applied_gain: list[dict[str, Any]] = []
    history: list[dict[str, Any]] = []
    iterations_used = 0
    fatal_error: str | None = None
    rollback_error: str | None = None

    for step in range(1, max_iterations + 1):
        plan = _plan_step(cur_meas, best_state, damping, eq_enabled)
        if not plan["eq_edits"] and not plan["gain_edits"]:
            break

        iterations_used += 1
        step_error: str | None = None
        for edit in plan["eq_edits"]:
            _mark_eq_edit(edit)
            try:
                eq_res = _call_eq(
                    apply_eq_fn,
                    track=edit["track"],
                    band=edit["band"],
                    freq_hz=edit["freq_hz"],
                    gain_db=edit["after_db"],
                    bandwidth=edit["bandwidth"],
                )
            except Exception as exc:  # noqa: BLE001
                step_error = str(exc) or type(exc).__name__
                break
            if isinstance(eq_res, Mapping) and eq_res.get("ok") is False:
                step_error = str(eq_res.get("error") or "apply_eq_fn returned ok=False")
                break

        if step_error is None:
            for edit in plan["gain_edits"]:
                _mark_gain_edit(edit)
                try:
                    gain_res = _call_gain(apply_gain_fn, track=edit["track"], gain_db=edit["after_db"])
                except Exception as exc:  # noqa: BLE001
                    step_error = str(exc) or type(exc).__name__
                    break
                if isinstance(gain_res, Mapping) and gain_res.get("ok") is False:
                    step_error = str(gain_res.get("error") or "apply_gain_fn returned ok=False")
                    break

        if step_error is not None:
            fatal_error = step_error
            rb_ok, rb_err = _restore_to(best_state)
            if rb_ok:
                rolled_back = True
            if rb_err is not None:
                rollback_error = rb_err
            entry: dict[str, Any] = {
                "iteration": step,
                "eq_edits": plan["eq_edits"],
                "gain_edits": plan["gain_edits"],
                "accepted": False,
                "rolled_back": rb_ok,
                "error": step_error,
            }
            if rb_err is not None:
                entry["rollback_error"] = rb_err
            history.append(entry)
            break

        cur_state = dict(plan["next_state"])

        try:
            cand = measure_pair_fn()
        except Exception as exc:  # noqa: BLE001
            fatal_error = str(exc) or type(exc).__name__
            rb_ok, rb_err = _restore_to(best_state)
            if rb_ok:
                rolled_back = True
            if rb_err is not None:
                rollback_error = rb_err
            entry = {
                "iteration": step,
                "eq_edits": plan["eq_edits"],
                "gain_edits": plan["gain_edits"],
                "accepted": False,
                "rolled_back": rb_ok,
                "error": fatal_error,
            }
            if rb_err is not None:
                entry["rollback_error"] = rb_err
            history.append(entry)
            break

        if isinstance(cand, Mapping) and cand.get("ok") is False:
            fatal_error = str(cand.get("error") or "measure_pair_fn returned ok=False")
            rb_ok, rb_err = _restore_to(best_state)
            if rb_ok:
                rolled_back = True
            if rb_err is not None:
                rollback_error = rb_err
            entry = {
                "iteration": step,
                "eq_edits": plan["eq_edits"],
                "gain_edits": plan["gain_edits"],
                "accepted": False,
                "rolled_back": rb_ok,
                "error": fatal_error,
            }
            if rb_err is not None:
                entry["rollback_error"] = rb_err
            history.append(entry)
            break

        cand_mask = (
            _pick_float(cand, "masking_db", "low_end_masking_db", "overlap_db")
            if isinstance(cand, Mapping) and cand.get("ok") is not False and cand.get("silent") is not True
            else None
        )
        cand_corr = (
            _pick_float(cand, "low_end_correlation", "mono_correlation", default=best_corr)
            if isinstance(cand, Mapping)
            else None
        )

        if cand_mask is None or cand_corr is None:
            rb_ok, rb_err = _restore_to(best_state)
            if rb_ok:
                rolled_back = True
            if rb_err is not None:
                rollback_error = rb_err
            entry = {
                "iteration": step,
                "accepted": False,
                "rolled_back": rb_ok,
                "reason": "Measurement returned silence or invalid masking value",
            }
            if rb_err is not None:
                entry["rollback_error"] = rb_err
            history.append(entry)
            break

        cand_cost = _pair_cost(cand_mask, cand_corr)
        corr_ok = cand_corr >= min(best_corr - 0.03, float(min_correlation))
        improved = (cand_cost < best_cost - 0.05) and (cand_mask <= best_mask + 0.05) and corr_ok

        if improved:
            best_state = dict(cur_state)
            best_mask = float(cand_mask)
            best_corr = float(cand_corr)
            best_cost = cand_cost
            best_iteration = step
            cur_meas = cand
            applied_eq.extend(plan["eq_edits"])
            applied_gain.extend(plan["gain_edits"])
            history.append({
                "iteration": step,
                "masking_db": round(best_mask, 3),
                "low_end_correlation": round(best_corr, 3),
                "eq_edits": plan["eq_edits"],
                "gain_edits": plan["gain_edits"],
                "accepted": True,
                "rolled_back": False,
            })
            if best_mask <= float(target_masking_db) and best_corr >= float(min_correlation):
                break
        else:
            # Roll back immediately on any masking or correlation regression.
            rb_ok, rb_err = _restore_to(best_state)
            if rb_ok:
                rolled_back = True
            if rb_err is not None:
                rollback_error = rb_err
            entry = {
                "iteration": step,
                "masking_db": round(float(cand_mask), 3),
                "low_end_correlation": round(float(cand_corr), 3),
                "eq_edits": plan["eq_edits"],
                "gain_edits": plan["gain_edits"],
                "accepted": False,
                "rolled_back": rb_ok,
            }
            if rb_err is not None:
                entry["rollback_error"] = rb_err
            history.append(entry)
            if rb_err is not None:
                break
            if plan["eq_edits"] and cand_mask > best_mask + 0.2:
                # Likely inverted or broken EQ on bass track: disable EQ and continue into gain fallback.
                was_eq_enabled = eq_enabled
                eq_enabled = False
                if not was_eq_enabled:
                    break
            else:
                damping *= 0.5
                if damping < 0.2:
                    break

    ok = (rollback_error is None) and (fatal_error is None or best_iteration > 0)
    result: dict[str, Any] = {
        "ok": ok,
        "dry_run": False,
        "converged": bool(ok and best_mask <= float(target_masking_db) and best_corr >= float(min_correlation)),
        "kick_track": kick_track,
        "bass_track": bass_track,
        "baseline_masking_db": round(float(base_mask), 3),
        "final_masking_db": round(best_mask, 3),
        "masking_reduction_db": round(float(base_mask) - best_mask, 3),
        "baseline_correlation": round(float(base_corr), 3),
        "final_correlation": round(best_corr, 3),
        "iterations_used": iterations_used,
        "best_iteration": best_iteration,
        "rolled_back_to_best": rolled_back,
        "applied_eq": applied_eq,
        "applied_gain": applied_gain,
        "history": history,
    }
    if fatal_error is not None and rollback_error is not None:
        result["error"] = f"{fatal_error}; rollback failed: {rollback_error}"
    elif rollback_error is not None:
        result["error"] = f"Rollback failed: {rollback_error}"
    elif fatal_error is not None:
        result["error"] = fatal_error
    if rollback_error is not None:
        result["rollback_error"] = rollback_error
    return result


# ---------------------------------------------------------------------------
# 2. Closed-Loop Vocal Pocket & Sibilance Convergence
# ---------------------------------------------------------------------------

def converge_vocal_pocket(
    *,
    vocal_track: int,
    instrumental_tracks: list[int],
    measure_fn: Callable[[], dict[str, Any]],
    apply_eq_fn: Callable[..., Any],
    apply_gain_fn: Callable[..., Any],
    max_iterations: int = 4,
    target_intelligibility_db: float = 2.5,
    max_sibilance_ratio: float = 0.28,
    dry_run: bool = False,
) -> dict[str, Any]:
    """Iteratively carve 1.5–4 kHz instrumental pocket, tame 5–9 kHz sibilance, and balance vocal level.

    Verifies intelligibility and sibilance after every iteration and rolls back to the
    best checkpoint on any regression.
    """
    if isinstance(vocal_track, bool) or not isinstance(vocal_track, int) or vocal_track < 1:
        raise ValueError("vocal_track must be an insert track index >= 1")
    clean_inst = [
        int(t) for t in instrumental_tracks
        if isinstance(t, int) and not isinstance(t, bool) and t >= 1 and t != vocal_track
    ]
    if not clean_inst:
        raise ValueError("instrumental_tracks must include at least one insert track index >= 1 distinct from vocal_track")
    if isinstance(max_iterations, bool) or not isinstance(max_iterations, int) or not 1 <= max_iterations <= 16:
        raise ValueError("max_iterations must be an integer between 1 and 16")
    if not _is_finite(target_intelligibility_db):
        raise ValueError("target_intelligibility_db must be finite")
    if not _is_finite(max_sibilance_ratio) or not 0.05 <= float(max_sibilance_ratio) <= 0.95:
        raise ValueError("max_sibilance_ratio must be finite and between 0.05 and 0.95")

    try:
        base_meas = measure_fn()
    except Exception as exc:  # noqa: BLE001
        err_msg = str(exc) or type(exc).__name__
        return {
            "ok": False,
            "dry_run": dry_run,
            "error": f"Baseline vocal pocket measurement failed: {err_msg}",
            "converged": False,
            "vocal_track": vocal_track,
            "instrumental_tracks": clean_inst,
            "iterations_used": 0,
            "best_iteration": 0,
            "rolled_back_to_best": False,
            "history": [],
        }
    if (
        not isinstance(base_meas, Mapping)
        or base_meas.get("ok") is False
        or base_meas.get("silent") is True
    ):
        return {
            "ok": False,
            "dry_run": dry_run,
            "error": "Baseline vocal pocket measurement returned silence or failure; aborted without mutating.",
            "converged": False,
            "vocal_track": vocal_track,
            "instrumental_tracks": clean_inst,
            "iterations_used": 0,
            "best_iteration": 0,
            "rolled_back_to_best": False,
            "history": [],
        }

    base_intel = _pick_float(base_meas, "intelligibility_db", "vocal_intelligibility_db", "vocal_presence_margin_db")
    base_sib = _pick_float(base_meas, "sibilance_ratio", default=0.20)
    base_v2i = _pick_float(base_meas, "vocal_to_inst_db", "vocal_to_beat_db", default=1.0)
    if base_intel is None or base_sib is None or base_v2i is None:
        return {
            "ok": False,
            "dry_run": dry_run,
            "error": "Baseline vocal pocket measurement missing finite intelligibility_db; aborted.",
            "converged": False,
            "vocal_track": vocal_track,
            "instrumental_tracks": clean_inst,
            "iterations_used": 0,
            "best_iteration": 0,
            "rolled_back_to_best": False,
            "history": [],
        }

    pocket_hz = _clamp(_pick_float(base_meas, "pocket_freq_hz", default=2700.0) or 2700.0, 1500.0, 4000.0)
    sib_hz = _clamp(_pick_float(base_meas, "sibilance_freq_hz", default=6800.0) or 6800.0, 5000.0, 9000.0)

    def _vocal_cost(intel: float, sib: float, v2i: float) -> float:
        intel_def = max(0.0, float(target_intelligibility_db) - intel)
        sib_ex = max(0.0, sib - float(max_sibilance_ratio))
        lvl_err = max(0.0, abs(v2i - 1.5) - 1.2)
        return 1.6 * intel_def + 28.0 * sib_ex + 0.7 * lvl_err

    raw_inst_eq = base_meas.get("inst_eq_db") if isinstance(base_meas.get("inst_eq_db"), Mapping) else {}
    init_state: dict[str, Any] = {
        "inst_eq_db": {t: _lookup_track_float(raw_inst_eq, t, 0.0) for t in clean_inst},
        "vocal_deess_db": float(_pick_float(base_meas, "vocal_deess_db", default=0.0) or 0.0),
        "vocal_gain_db": float(_pick_float(base_meas, "vocal_gain_db", default=0.0) or 0.0),
    }

    best_state = copy.deepcopy(init_state)
    cur_state = copy.deepcopy(init_state)
    best_intel = float(base_intel)
    best_sib = float(base_sib)
    best_v2i = float(base_v2i)
    best_cost = _vocal_cost(best_intel, best_sib, best_v2i)
    best_iteration = 0
    cur_meas: Mapping[str, Any] = base_meas

    def _plan_step(meas: Mapping[str, Any], st: dict[str, Any], damping: float, eq_enabled: bool) -> dict[str, Any]:
        intel = float(_pick_float(meas, "intelligibility_db", "vocal_intelligibility_db", "vocal_presence_margin_db", default=best_intel) or 0.0)
        sib = float(_pick_float(meas, "sibilance_ratio", default=best_sib) or 0.0)
        v2i = float(_pick_float(meas, "vocal_to_inst_db", "vocal_to_beat_db", default=best_v2i) or 0.0)
        weights_raw = meas.get("instrumental_clash_weights") if isinstance(meas.get("instrumental_clash_weights"), Mapping) else {}

        next_st = copy.deepcopy(st)
        eq_edits: list[dict[str, Any]] = []
        gain_edits: list[dict[str, Any]] = []

        intel_def = max(0.0, float(target_intelligibility_db) - intel)
        if eq_enabled and intel_def > 0.15:
            for t in clean_inst:
                w = _clamp(_lookup_track_float(weights_raw, t, 1.0), 0.25, 1.25)
                cut = -min(4.0, max(0.9, intel_def * 0.62)) * w * damping
                cur_eq = float(st["inst_eq_db"][t])
                new_eq = round(_clamp(cur_eq + cut, -8.5, 0.0), 2)
                if abs(new_eq - cur_eq) >= 0.2:
                    next_st["inst_eq_db"][t] = new_eq
                    eq_edits.append({
                        "track": t,
                        "band": 1,
                        "freq_hz": round(pocket_hz, 1),
                        "before_db": round(cur_eq, 2),
                        "after_db": new_eq,
                        "bandwidth": 0.45,
                        "reason": f"Carve {pocket_hz:.0f} Hz vocal pocket (intelligibility {intel:+.1f} dB)",
                    })

        sib_ex = max(0.0, sib - float(max_sibilance_ratio))
        if eq_enabled and sib_ex > 0.005:
            deess_step = -min(4.5, max(1.2, sib_ex * 30.0)) * damping
            cur_de = float(st["vocal_deess_db"])
            new_de = round(_clamp(cur_de + deess_step, -9.0, 0.0), 2)
            if abs(new_de - cur_de) >= 0.2:
                next_st["vocal_deess_db"] = new_de
                eq_edits.append({
                    "track": vocal_track,
                    "band": 2,
                    "freq_hz": round(sib_hz, 1),
                    "before_db": round(cur_de, 2),
                    "after_db": new_de,
                    "bandwidth": 0.35,
                    "reason": f"Tame vocal sibilance at {sib_hz:.0f} Hz (ratio {sib:.2f} > {max_sibilance_ratio:.2f})",
                })

        if v2i < 0.8 or (intel_def > 0.6 and (not eq_enabled or v2i < 1.8)):
            nudge = min(2.8, max(0.5, (1.8 - v2i) * 0.55 + (0.0 if eq_enabled else intel_def * 0.4))) * damping
            cur_g = float(st["vocal_gain_db"])
            new_g = round(_clamp(cur_g + nudge, init_state["vocal_gain_db"] - 4.0, init_state["vocal_gain_db"] + 6.0), 2)
            if abs(new_g - cur_g) >= 0.2:
                next_st["vocal_gain_db"] = new_g
                gain_edits.append({
                    "track": vocal_track,
                    "before_db": round(cur_g, 2),
                    "after_db": new_g,
                    "delta_db": round(new_g - cur_g, 2),
                    "reason": f"Raise vocal level vs instrumental bus ({v2i:+.1f} dB)",
                })
        elif v2i > 3.5 and intel > float(target_intelligibility_db) + 1.5:
            trim = -min(2.0, (v2i - 2.0) * 0.5) * damping
            cur_g = float(st["vocal_gain_db"])
            new_g = round(_clamp(cur_g + trim, init_state["vocal_gain_db"] - 4.0, init_state["vocal_gain_db"] + 6.0), 2)
            if abs(new_g - cur_g) >= 0.2:
                next_st["vocal_gain_db"] = new_g
                gain_edits.append({
                    "track": vocal_track,
                    "before_db": round(cur_g, 2),
                    "after_db": new_g,
                    "delta_db": round(new_g - cur_g, 2),
                    "reason": f"Tuck overly loud vocal toward balanced pocket ({v2i:+.1f} dB)",
                })

        return {"eq_edits": eq_edits, "gain_edits": gain_edits, "next_state": next_st}

    def _mark_eq_edit(edit: Mapping[str, Any]) -> None:
        t_id = int(edit["track"])
        if t_id == vocal_track and int(edit["band"]) == 2:
            cur_state["vocal_deess_db"] = float(edit["after_db"])
        elif t_id in cur_state["inst_eq_db"]:
            cur_state["inst_eq_db"][t_id] = float(edit["after_db"])

    def _mark_gain_edit(edit: Mapping[str, Any]) -> None:
        if int(edit["track"]) == vocal_track:
            cur_state["vocal_gain_db"] = float(edit["after_db"])

    def _restore_to(target_st: dict[str, Any]) -> tuple[bool, str | None]:
        nonlocal cur_state
        errors: list[str] = []
        for t in clean_inst:
            if abs(cur_state["inst_eq_db"][t] - target_st["inst_eq_db"][t]) >= 1e-4:
                try:
                    rb = _call_eq(
                        apply_eq_fn,
                        track=t,
                        band=1,
                        freq_hz=pocket_hz,
                        gain_db=target_st["inst_eq_db"][t],
                        bandwidth=0.45,
                    )
                    if isinstance(rb, Mapping) and rb.get("ok") is False:
                        errors.append(str(rb.get("error") or f"restore track {t} EQ returned ok=False"))
                    else:
                        cur_state["inst_eq_db"][t] = target_st["inst_eq_db"][t]
                except Exception as exc:  # noqa: BLE001
                    errors.append(str(exc) or type(exc).__name__)
        if abs(cur_state["vocal_deess_db"] - target_st["vocal_deess_db"]) >= 1e-4:
            try:
                rb = _call_eq(
                    apply_eq_fn,
                    track=vocal_track,
                    band=2,
                    freq_hz=sib_hz,
                    gain_db=target_st["vocal_deess_db"],
                    bandwidth=0.35,
                )
                if isinstance(rb, Mapping) and rb.get("ok") is False:
                    errors.append(str(rb.get("error") or "restore vocal de-ess EQ returned ok=False"))
                else:
                    cur_state["vocal_deess_db"] = target_st["vocal_deess_db"]
            except Exception as exc:  # noqa: BLE001
                errors.append(str(exc) or type(exc).__name__)
        if abs(cur_state["vocal_gain_db"] - target_st["vocal_gain_db"]) >= 1e-4:
            try:
                rb = _call_gain(apply_gain_fn, track=vocal_track, gain_db=target_st["vocal_gain_db"])
                if isinstance(rb, Mapping) and rb.get("ok") is False:
                    errors.append(str(rb.get("error") or "restore vocal gain returned ok=False"))
                else:
                    cur_state["vocal_gain_db"] = target_st["vocal_gain_db"]
            except Exception as exc:  # noqa: BLE001
                errors.append(str(exc) or type(exc).__name__)
        if errors:
            return False, "; ".join(errors)
        cur_state = copy.deepcopy(target_st)
        return True, None

    already_ok = best_intel >= float(target_intelligibility_db) - 0.15 and best_sib <= float(max_sibilance_ratio) + 0.01
    if dry_run or already_ok:
        preview = None if already_ok else _plan_step(base_meas, best_state, 1.0, True)
        return {
            "ok": True,
            "dry_run": dry_run,
            "converged": already_ok,
            "vocal_track": vocal_track,
            "instrumental_tracks": clean_inst,
            "baseline_intelligibility_db": round(float(base_intel), 3),
            "final_intelligibility_db": round(best_intel, 3),
            "intelligibility_gain_db": 0.0,
            "baseline_sibilance_ratio": round(float(base_sib), 4),
            "final_sibilance_ratio": round(best_sib, 4),
            "iterations_used": 0,
            "best_iteration": 0,
            "rolled_back_to_best": False,
            "proposed_eq": preview["eq_edits"] if preview else [],
            "proposed_gain": preview["gain_edits"] if preview else [],
            "applied_eq": [],
            "applied_gain": [],
            "history": [],
        }

    damping = 1.0
    eq_enabled = True
    rolled_back = False
    applied_eq: list[dict[str, Any]] = []
    applied_gain: list[dict[str, Any]] = []
    history: list[dict[str, Any]] = []
    iterations_used = 0
    fatal_error: str | None = None
    rollback_error: str | None = None

    for step in range(1, max_iterations + 1):
        plan = _plan_step(cur_meas, best_state, damping, eq_enabled)
        if not plan["eq_edits"] and not plan["gain_edits"]:
            break

        iterations_used += 1
        step_error: str | None = None
        for edit in plan["eq_edits"]:
            _mark_eq_edit(edit)
            try:
                eq_res = _call_eq(
                    apply_eq_fn,
                    track=edit["track"],
                    band=edit["band"],
                    freq_hz=edit["freq_hz"],
                    gain_db=edit["after_db"],
                    bandwidth=edit["bandwidth"],
                )
            except Exception as exc:  # noqa: BLE001
                step_error = str(exc) or type(exc).__name__
                break
            if isinstance(eq_res, Mapping) and eq_res.get("ok") is False:
                step_error = str(eq_res.get("error") or "apply_eq_fn returned ok=False")
                break

        if step_error is None:
            for edit in plan["gain_edits"]:
                _mark_gain_edit(edit)
                try:
                    gain_res = _call_gain(apply_gain_fn, track=edit["track"], gain_db=edit["after_db"])
                except Exception as exc:  # noqa: BLE001
                    step_error = str(exc) or type(exc).__name__
                    break
                if isinstance(gain_res, Mapping) and gain_res.get("ok") is False:
                    step_error = str(gain_res.get("error") or "apply_gain_fn returned ok=False")
                    break

        if step_error is not None:
            fatal_error = step_error
            rb_ok, rb_err = _restore_to(best_state)
            if rb_ok:
                rolled_back = True
            if rb_err is not None:
                rollback_error = rb_err
            entry: dict[str, Any] = {
                "iteration": step,
                "eq_edits": plan["eq_edits"],
                "gain_edits": plan["gain_edits"],
                "accepted": False,
                "rolled_back": rb_ok,
                "error": step_error,
            }
            if rb_err is not None:
                entry["rollback_error"] = rb_err
            history.append(entry)
            break

        cur_state = copy.deepcopy(plan["next_state"])

        try:
            cand = measure_fn()
        except Exception as exc:  # noqa: BLE001
            fatal_error = str(exc) or type(exc).__name__
            rb_ok, rb_err = _restore_to(best_state)
            if rb_ok:
                rolled_back = True
            if rb_err is not None:
                rollback_error = rb_err
            entry = {
                "iteration": step,
                "eq_edits": plan["eq_edits"],
                "gain_edits": plan["gain_edits"],
                "accepted": False,
                "rolled_back": rb_ok,
                "error": fatal_error,
            }
            if rb_err is not None:
                entry["rollback_error"] = rb_err
            history.append(entry)
            break

        if isinstance(cand, Mapping) and cand.get("ok") is False:
            fatal_error = str(cand.get("error") or "measure_fn returned ok=False")
            rb_ok, rb_err = _restore_to(best_state)
            if rb_ok:
                rolled_back = True
            if rb_err is not None:
                rollback_error = rb_err
            entry = {
                "iteration": step,
                "eq_edits": plan["eq_edits"],
                "gain_edits": plan["gain_edits"],
                "accepted": False,
                "rolled_back": rb_ok,
                "error": fatal_error,
            }
            if rb_err is not None:
                entry["rollback_error"] = rb_err
            history.append(entry)
            break

        cand_intel = (
            _pick_float(cand, "intelligibility_db", "vocal_intelligibility_db", "vocal_presence_margin_db")
            if isinstance(cand, Mapping) and cand.get("ok") is not False and cand.get("silent") is not True
            else None
        )
        cand_sib = _pick_float(cand, "sibilance_ratio", default=best_sib) if isinstance(cand, Mapping) else None
        cand_v2i = _pick_float(cand, "vocal_to_inst_db", "vocal_to_beat_db", default=best_v2i) if isinstance(cand, Mapping) else None

        if cand_intel is None or cand_sib is None or cand_v2i is None:
            rb_ok, rb_err = _restore_to(best_state)
            if rb_ok:
                rolled_back = True
            if rb_err is not None:
                rollback_error = rb_err
            entry = {
                "iteration": step,
                "accepted": False,
                "rolled_back": rb_ok,
                "reason": "Measurement returned silence or invalid vocal metrics",
            }
            if rb_err is not None:
                entry["rollback_error"] = rb_err
            history.append(entry)
            break

        cand_cost = _vocal_cost(cand_intel, cand_sib, cand_v2i)
        sib_ok = cand_sib <= max(best_sib + 0.015, float(max_sibilance_ratio) + 0.01)
        improved = (cand_cost < best_cost - 0.05) and sib_ok

        if improved:
            best_state = copy.deepcopy(cur_state)
            best_intel = float(cand_intel)
            best_sib = float(cand_sib)
            best_v2i = float(cand_v2i)
            best_cost = cand_cost
            best_iteration = step
            cur_meas = cand
            applied_eq.extend(plan["eq_edits"])
            applied_gain.extend(plan["gain_edits"])
            history.append({
                "iteration": step,
                "intelligibility_db": round(best_intel, 3),
                "sibilance_ratio": round(best_sib, 4),
                "vocal_to_inst_db": round(best_v2i, 3),
                "eq_edits": plan["eq_edits"],
                "gain_edits": plan["gain_edits"],
                "accepted": True,
                "rolled_back": False,
            })
            if best_intel >= float(target_intelligibility_db) - 0.15 and best_sib <= float(max_sibilance_ratio) + 0.01:
                break
        else:
            rb_ok, rb_err = _restore_to(best_state)
            if rb_ok:
                rolled_back = True
            if rb_err is not None:
                rollback_error = rb_err
            entry = {
                "iteration": step,
                "intelligibility_db": round(float(cand_intel), 3),
                "sibilance_ratio": round(float(cand_sib), 4),
                "eq_edits": plan["eq_edits"],
                "gain_edits": plan["gain_edits"],
                "accepted": False,
                "rolled_back": rb_ok,
            }
            if rb_err is not None:
                entry["rollback_error"] = rb_err
            history.append(entry)
            if rb_err is not None:
                break
            if plan["eq_edits"] and (cand_intel < best_intel - 0.2 or cand_sib > best_sib + 0.02):
                was_eq_enabled = eq_enabled
                eq_enabled = False
                if not was_eq_enabled:
                    break
            else:
                damping *= 0.5
                if damping < 0.2:
                    break

    ok = (rollback_error is None) and (fatal_error is None or best_iteration > 0)
    result: dict[str, Any] = {
        "ok": ok,
        "dry_run": False,
        "converged": bool(
            ok
            and best_intel >= float(target_intelligibility_db) - 0.15
            and best_sib <= float(max_sibilance_ratio) + 0.01
        ),
        "vocal_track": vocal_track,
        "instrumental_tracks": clean_inst,
        "baseline_intelligibility_db": round(float(base_intel), 3),
        "final_intelligibility_db": round(best_intel, 3),
        "intelligibility_gain_db": round(best_intel - float(base_intel), 3),
        "baseline_sibilance_ratio": round(float(base_sib), 4),
        "final_sibilance_ratio": round(best_sib, 4),
        "iterations_used": iterations_used,
        "best_iteration": best_iteration,
        "rolled_back_to_best": rolled_back,
        "applied_eq": applied_eq,
        "applied_gain": applied_gain,
        "history": history,
    }
    if fatal_error is not None and rollback_error is not None:
        result["error"] = f"{fatal_error}; rollback failed: {rollback_error}"
    elif rollback_error is not None:
        result["error"] = f"Rollback failed: {rollback_error}"
    elif fatal_error is not None:
        result["error"] = fatal_error
    if rollback_error is not None:
        result["rollback_error"] = rollback_error
    return result


# ---------------------------------------------------------------------------
# 3. Ears-Style 0–100 Multi-Track Composite Scoring
# ---------------------------------------------------------------------------

def score_multitrack_mix(
    measured: Mapping[str, Any],
    *,
    ceiling_dbtp: float = -1.0,
    target_lufs: float = -14.0,
) -> dict[str, Any]:
    """Compute a calibrated 0–100 Ears-style composite multi-track mix score."""
    if not isinstance(measured, Mapping) or measured.get("ok") is False or measured.get("silent") is True:
        return {
            "valid": False,
            "score": 0.0,
            "true_peak_violation": False,
            "subscores": {},
        }

    lufs = _pick_float(measured, "integrated_lufs")
    tp = _pick_float(measured, "true_peak_dbtp")
    if lufs is None or tp is None:
        return {
            "valid": False,
            "score": 0.0,
            "true_peak_violation": False,
            "subscores": {},
        }

    kb_mask = float(_pick_float(measured, "kick_bass_masking_db", default=0.0) or 0.0)
    low_corr = float(_pick_float(measured, "low_end_correlation", default=0.90) or 0.90)
    has_vocal = bool(measured.get("has_vocal")) or (measured.get("vocal_intelligibility_db") is not None)
    vox_intel = _pick_float(measured, "vocal_intelligibility_db")
    sib_ratio = float(_pick_float(measured, "sibilance_ratio", default=0.18) or 0.18)
    mid_mask = float(_pick_float(measured, "mid_masking_db", "overall_masking_db", default=0.0) or 0.0)
    harsh_db = float(_pick_float(measured, "harshness_db", default=0.0) or 0.0)
    mud_db = float(_pick_float(measured, "mud_db", default=0.0) or 0.0)
    role_err = float(_pick_float(measured, "role_balance_error_db", default=0.0) or 0.0)
    stereo_imb = float(_pick_float(measured, "stereo_imbalance_db", default=0.0) or 0.0)
    overall_corr = float(_pick_float(measured, "overall_correlation", default=0.75) or 0.75)
    width = float(_pick_float(measured, "width_side_mid", default=0.45) or 0.45)

    # 1. Loudness & True-Peak Headroom (22 pts)
    lufs_err = max(0.0, abs(lufs - float(target_lufs)) - 0.8)
    lufs_pts = max(0.0, 12.0 - lufs_err * 1.6)
    tp_excess = max(0.0, tp - float(ceiling_dbtp))
    tp_violation = tp > float(ceiling_dbtp) + 0.05
    tp_pts = max(0.0, 10.0 - tp_excess * 5.0)
    loudness_headroom = round(lufs_pts + tp_pts, 2)

    # 2. Low-End Unmasking & Mono Phase Compatibility (22 pts)
    kb_pts = max(0.0, 14.0 - max(0.0, kb_mask - 2.5) * 1.6)
    corr_pts = max(0.0, 8.0 - max(0.0, 0.78 - low_corr) * 12.0)
    low_end_unmask = round(kb_pts + corr_pts, 2)

    # 3. Vocal Clarity / Mid Separation (18 pts)
    if has_vocal and vox_intel is not None:
        intel_pts = max(0.0, 12.0 - max(0.0, 2.5 - vox_intel) * 1.8)
        sib_pts = max(0.0, 6.0 - max(0.0, sib_ratio - 0.28) * 32.0)
        vocal_clarity = round(intel_pts + sib_pts, 2)
    else:
        vocal_clarity = round(max(0.0, 18.0 - max(0.0, mid_mask - 2.5) * 2.0), 2)

    # 4. Tonal Clarity: Harshness & Low-Mid Mud (16 pts)
    harsh_pts = max(0.0, 10.0 - max(0.0, harsh_db - 1.5) * 1.35)
    mud_pts = max(0.0, 6.0 - max(0.0, mud_db - 1.5) * 1.2)
    tonal_clarity = round(harsh_pts + mud_pts, 2)

    # 5. Role Gain Balance (12 pts)
    role_balance = round(max(0.0, 12.0 - max(0.0, role_err - 1.0) * 1.8), 2)

    # 6. Stereo Image Balance & Correlation (10 pts)
    imb_pts = max(0.0, 6.0 - max(0.0, stereo_imb - 0.5) * 1.45)
    img_pen = max(0.0, 0.35 - overall_corr) * 6.0 + max(0.0, width - 0.85) * 8.0
    corr_img_pts = max(0.0, 4.0 - img_pen)
    stereo_image = round(imb_pts + corr_img_pts, 2)

    tp_hard_penalty = min(15.0, tp_excess * 4.0) if tp_violation else 0.0
    total = _clamp(
        loudness_headroom + low_end_unmask + vocal_clarity + tonal_clarity + role_balance + stereo_image - tp_hard_penalty,
        0.0,
        100.0,
    )

    return {
        "valid": True,
        "score": round(total, 2),
        "true_peak_violation": tp_violation,
        "true_peak_excess_db": round(tp_excess, 3),
        "subscores": {
            "loudness_headroom": loudness_headroom,
            "low_end_unmask": low_end_unmask,
            "vocal_clarity": vocal_clarity,
            "tonal_clarity": tonal_clarity,
            "role_balance": role_balance,
            "stereo_image": stereo_image,
        },
    }


# ---------------------------------------------------------------------------
# 4. Full Closed-Loop Multi-Track Mix Convergence Orchestrator
# ---------------------------------------------------------------------------

def _plan_multitrack_iteration(
    measured: Mapping[str, Any],
    tracks: list[dict[str, Any]],
    *,
    ceiling_dbtp: float,
    target_lufs: float,
    role_offsets: Mapping[str, float],
    damping: float,
    disabled_kinds: set[str],
) -> list[dict[str, Any]]:
    """Compute a coordinated, bounded multi-track adjustment step from current measurements."""
    actions: list[dict[str, Any]] = []
    used_eq_slots: set[tuple[int, int]] = set()
    planned_gain: dict[int, dict[str, Any]] = {}

    meas_tracks_raw = measured.get("tracks")
    meas_by_idx: dict[int, dict[str, Any]] = {}
    if isinstance(meas_tracks_raw, Mapping):
        for k, v in meas_tracks_raw.items():
            if isinstance(v, Mapping):
                meas_by_idx[int(k)] = dict(v)
    elif isinstance(meas_tracks_raw, list):
        for v in meas_tracks_raw:
            if isinstance(v, Mapping) and "track" in v:
                meas_by_idx[int(v["track"])] = dict(v)

    role_by_track: dict[int, str] = {}
    for t in tracks:
        t_idx = int(t.get("track", t.get("index", 0)))
        if t_idx > 0:
            role_by_track[t_idx] = str(t.get("role") or meas_by_idx.get(t_idx, {}).get("role") or "other")
    for t_idx, info in meas_by_idx.items():
        if t_idx > 0 and t_idx not in role_by_track:
            role_by_track[t_idx] = str(info.get("role") or "other")

    # Helper to read current EQ gain on a track/band.
    def _cur_eq_db(t_idx: int, band: int) -> float:
        info = meas_by_idx.get(t_idx, {})
        eq_map = info.get("eq") or {}
        if isinstance(eq_map, Mapping):
            entry = eq_map.get(band, eq_map.get(str(band)))
            if isinstance(entry, Mapping) and _is_finite(entry.get("gain_db")):
                return float(entry["gain_db"])
        return 0.0

    def _cur_gain_db(t_idx: int) -> float:
        info = meas_by_idx.get(t_idx, {})
        val = _pick_float(info, "gain_db", "volume_db", default=0.0)
        return float(val if val is not None else 0.0)

    def _add_eq(track: int, band: int, freq_hz: float, delta_db: float, lo: float, hi: float, bw: float, reason: str) -> None:
        if "eq_band" in disabled_kinds or (track, band) in used_eq_slots:
            return
        cur = _cur_eq_db(track, band)
        nxt = round(_clamp(cur + delta_db, lo, hi), 2)
        if abs(nxt - cur) < 0.25:
            return
        used_eq_slots.add((track, band))
        actions.append({
            "kind": "eq_band",
            "track": track,
            "band": band,
            "freq_hz": round(freq_hz, 1),
            "before_db": round(cur, 2),
            "after_db": nxt,
            "delta_db": round(nxt - cur, 2),
            "bandwidth": round(bw, 3),
            "reason": reason,
        })

    def _queue_gain(track: int, delta_db: float, reason: str) -> None:
        if "gain_db" in disabled_kinds:
            return
        cur = _cur_gain_db(track)
        if track in planned_gain:
            prev_delta = float(planned_gain[track]["delta_db"])
            combined = _clamp(prev_delta + delta_db, -5.0, 4.0)
            nxt = round(_clamp(cur + combined, -18.0, 4.0), 2)
            planned_gain[track]["after_db"] = nxt
            planned_gain[track]["delta_db"] = round(nxt - cur, 2)
            planned_gain[track]["reason"] += f"; {reason}"
            return
        nxt = round(_clamp(cur + _clamp(delta_db, -5.0, 4.0), -18.0, 4.0), 2)
        if abs(nxt - cur) < 0.25:
            return
        planned_gain[track] = {
            "kind": "gain_db",
            "track": track,
            "before_db": round(cur, 2),
            "after_db": nxt,
            "delta_db": round(nxt - cur, 2),
            "reason": reason,
        }

    # 1. Role Gain Balance (anchor-referenced, zero-mean biased to protect headroom)
    kb_mask = float(_pick_float(measured, "kick_bass_masking_db", default=0.0) or 0.0)
    kb_hz = _clamp(float(_pick_float(measured, "kick_bass_clash_hz", default=78.0) or 78.0), 40.0, 140.0)
    kb_bw = _clamp(float(_pick_float(measured, "kick_bass_clash_bw", default=0.68) or 0.68), 0.40, 0.90)
    mid_mask_db = float(_pick_float(measured, "mid_masking_db", default=0.0) or 0.0)
    harsh_db = float(_pick_float(measured, "harshness_db", default=0.0) or 0.0)
    vox_intel = _pick_float(measured, "vocal_intelligibility_db")

    role_tracks: list[tuple[int, str, float, float]] = []
    for t_idx, role in sorted(role_by_track.items()):
        if role not in role_offsets:
            continue
        t_lufs = _pick_float(meas_by_idx.get(t_idx, {}), "lufs", "short_term_lufs")
        if t_lufs is not None and t_lufs > -70.0:
            role_tracks.append((t_idx, role, t_lufs, float(role_offsets[role])))

    if len(role_tracks) >= 2 and "gain_db" not in disabled_kinds:
        # Estimate optimal anchor level so mean gain move is ~0 dB (preserving headroom).
        diffs = [t_lufs - offset for _, _, t_lufs, offset in role_tracks]
        anchor_level = sum(diffs) / len(diffs)
        for t_idx, role, t_lufs, offset in role_tracks:
            target_t = anchor_level + offset
            err = t_lufs - target_t
            if abs(err) >= 1.0:
                step = -err * 0.65 * damping
                # Do not boost a clashing secondary track while actively carving its pocket.
                if step > 0.0 and role == "bass_808" and kb_mask > 2.2:
                    step = 0.0
                if step < 0.0 and role == "kick" and kb_mask > 2.2:
                    step = 0.0
                if step > 0.0 and role == "lead" and (mid_mask_db > 2.2 or harsh_db > 1.5 or (vox_intel is not None and vox_intel < 2.5)):
                    step = 0.0
                if abs(step) >= 0.25:
                    _queue_gain(t_idx, step, f"Role balance {role} ({err:+.1f} dB vs target offset)")

    # 2. Kick / Bass Low-End Unmasking & Phase/Mono Tightening
    low_corr = float(_pick_float(measured, "low_end_correlation", default=0.90) or 0.90)
    bass_tracks = [t for t, r in sorted(role_by_track.items()) if r == "bass_808"]
    kick_tracks = [t for t, r in sorted(role_by_track.items()) if r == "kick"]

    if kb_mask > 2.5 and bass_tracks:
        cut_step = -min(5.2, max(1.2, (kb_mask - 2.0) * 0.72)) * damping
        for bt in bass_tracks:
            # Keep band 0 frequency smoothly anchored once carved so we never oscillate 60 <-> 105 Hz.
            cur_b0 = (meas_by_idx.get(bt, {}).get("eq") or {}).get(0) or {}
            eff_hz = kb_hz
            eff_bw = kb_bw
            if _is_finite(cur_b0.get("gain_db")) and float(cur_b0["gain_db"]) <= -0.5 and _is_finite(cur_b0.get("freq_hz")):
                prev_hz = float(cur_b0["freq_hz"])
                if abs(math.log2(max(20.0, kb_hz) / max(20.0, prev_hz))) > 0.25:
                    eff_hz = math.sqrt(prev_hz * kb_hz)
                    eff_bw = max(kb_bw, 0.78)
                else:
                    eff_hz = prev_hz
                    eff_bw = max(float(cur_b0.get("bandwidth", kb_bw)), kb_bw)
            _add_eq(bt, 0, eff_hz, cut_step, -11.5, 0.0, eff_bw, f"Kick/bass {eff_hz:.0f} Hz unmask ({kb_mask:.1f} dB clash)")
        if kb_mask > 4.5 and kick_tracks:
            kick_lift_hz = 78.0
            _add_eq(kick_tracks[0], 0, kick_lift_hz, 0.9 * damping, 0.0, 2.0, 0.65, "Complementary kick punch clarity")

    if low_corr < 0.78 and "stereo_separation" not in disabled_kinds:
        for t_idx in bass_tracks + kick_tracks:
            info = meas_by_idx.get(t_idx, {})
            cur_sep = float(_pick_float(info, "stereo_separation", default=0.0) or 0.0)
            t_width = float(_pick_float(info, "effective_width", "stereo_width", default=0.0) or 0.0)
            if t_width > 0.15 or cur_sep < 0.85:
                step_sep = min(0.65, max(0.25, (0.88 - low_corr) * 0.95)) * damping
                nxt_sep = round(_clamp(cur_sep + step_sep, -1.0, 0.98), 3)
                if nxt_sep - cur_sep >= 0.04:
                    actions.append({
                        "kind": "stereo_separation",
                        "track": t_idx,
                        "before": round(cur_sep, 3),
                        "after": nxt_sep,
                        "delta": round(nxt_sep - cur_sep, 3),
                        "reason": f"Merge low-end track {t_idx} toward mono (low corr {low_corr:.2f})",
                    })

    # 3. Vocal Pocket Carving & Sibilance Control
    vocal_tracks = [t for t, r in sorted(role_by_track.items()) if r == "vocal"]
    sib_ratio = float(_pick_float(measured, "sibilance_ratio", default=0.18) or 0.18)
    vox_to_inst = _pick_float(measured, "vocal_to_inst_db")

    if vocal_tracks:
        vt = vocal_tracks[0]
        if vox_intel is not None and vox_intel < 2.5:
            deficit = 2.6 - vox_intel
            # Rank non-vocal melodic/harmonic tracks by their presence-band energy.
            inst_candidates = [
                t for t, r in sorted(role_by_track.items())
                if r in ("lead", "chords_pad", "drums", "fx_perc") and t != vt
            ]
            inst_candidates.sort(
                key=lambda t: -float(_pick_float(meas_by_idx.get(t, {}).get("bands", {}), "presence", default=-60.0) or -60.0)
            )
            for it in inst_candidates[:2]:
                cut = -min(4.8, max(1.2, deficit * 0.68)) * damping
                _add_eq(it, 1, 2700.0, cut, -10.0, 0.0, 0.48, f"Carve 2.7 kHz vocal pocket (intel {vox_intel:+.1f} dB)")
            if vox_to_inst is not None and vox_to_inst < 1.0:
                _queue_gain(vt, min(2.8, (1.5 - vox_to_inst) * 0.55) * damping, "Lift buried vocal level")

        if sib_ratio > 0.28:
            deess = -min(4.8, max(1.2, (sib_ratio - 0.24) * 30.0)) * damping
            _add_eq(vt, 2, 6800.0, deess, -9.5, 0.0, 0.35, f"Tame vocal sibilance (ratio {sib_ratio:.2f})")

    # 4. Harshness (2–5 kHz), Non-Vocal Mid Masking & Low-Mid Mud (200–450 Hz) Control
    if harsh_db > 1.5 or (not vocal_tracks and mid_mask_db > 2.6):
        # For non-vocal mid masking, carve the competing lead; for broadband harshness, also allow chords_pad.
        eligible_roles = ("lead", "chords_pad") if harsh_db > 1.5 else ("lead",)
        harsh_tracks = [
            (
                float(_pick_float(meas_by_idx.get(t, {}).get("bands", {}), "presence", default=-60.0) or -60.0),
                t,
            )
            for t, r in role_by_track.items()
            if r in eligible_roles
        ]
        harsh_tracks.sort(reverse=True)
        drive_err = max(max(0.0, harsh_db - 1.0), max(0.0, mid_mask_db - 2.2) if not vocal_tracks else 0.0)
        for _, t_idx in harsh_tracks[:1]:
            cut = -min(5.5, max(1.4, drive_err * 0.72)) * damping
            _add_eq(t_idx, 1, 2800.0, cut, -11.5, 0.0, 0.48, f"Tame 2.8 kHz presence masking/harshness ({drive_err:.1f} dB)")

    mud_db = float(_pick_float(measured, "mud_db", default=0.0) or 0.0)
    if mud_db > 1.5:
        mud_tracks = [
            (
                float(_pick_float(meas_by_idx.get(t, {}).get("bands", {}), "low_mid", default=-60.0) or -60.0),
                t,
            )
            for t, r in role_by_track.items()
            if r in ("chords_pad", "bass_808", "lead")
        ]
        mud_tracks.sort(reverse=True)
        for _, t_idx in mud_tracks[:2]:
            # Never overwrite band 0 (40-140 Hz sub pocket) on bass tracks; use band 1 for 310 Hz de-mud!
            role = role_by_track.get(t_idx, "")
            band_slot = 1 if (role == "bass_808" or (t_idx, 0) in used_eq_slots) else 0
            cur_slot_cfg = (meas_by_idx.get(t_idx, {}).get("eq") or {}).get(band_slot) or {}
            if (
                _is_finite(cur_slot_cfg.get("gain_db"))
                and float(cur_slot_cfg["gain_db"]) <= -0.5
                and _is_finite(cur_slot_cfg.get("freq_hz"))
                and abs(math.log2(310.0 / max(20.0, float(cur_slot_cfg["freq_hz"])))) > 0.9
            ):
                continue
            cut = -min(3.8, max(1.0, (mud_db - 1.0) * 0.62)) * damping
            _add_eq(t_idx, band_slot, 310.0, cut, -7.5, 0.0, 0.45, f"De-mud 310 Hz buildup ({mud_db:.1f} dB)")

    # 5. Stereo L/R Imbalance Cleanup
    stereo_imb = float(_pick_float(measured, "stereo_imbalance_db", default=0.0) or 0.0)
    stereo_bias = float(_pick_float(measured, "stereo_lr_bias_db", default=0.0) or 0.0)  # L - R (positive = left heavy)
    if stereo_imb > 0.6 and "pan" not in disabled_kinds:
        for t_idx in sorted(role_by_track):
            info = meas_by_idx.get(t_idx, {})
            cur_pan = float(_pick_float(info, "pan", default=0.0) or 0.0)
            # Pull tracks contributing to the heavier side back toward balanced center.
            if abs(cur_pan) > 0.15 and ((stereo_bias > 0.3 and cur_pan < -0.15) or (stereo_bias < -0.3 and cur_pan > 0.15) or abs(cur_pan) > 0.55):
                nxt_pan = round(_clamp(cur_pan * (1.0 - 0.72 * damping), -1.0, 1.0), 3)
                if abs(nxt_pan - cur_pan) >= 0.04:
                    actions.append({
                        "kind": "pan",
                        "track": t_idx,
                        "before": round(cur_pan, 3),
                        "after": nxt_pan,
                        "delta": round(nxt_pan - cur_pan, 3),
                        "reason": f"Re-center lopsided stereo pan (L/R imbalance {stereo_imb:.1f} dB)",
                    })

    # Append queued track gain edits.
    actions.extend(planned_gain[k] for k in sorted(planned_gain))

    # 6. Master True-Peak Ceiling & LUFS Guard
    _tp_raw = _pick_float(measured, "true_peak_dbtp", default=-3.0)
    tp = float(_tp_raw) if _tp_raw is not None else -3.0
    lufs = float(_pick_float(measured, "integrated_lufs", default=-14.0) or -14.0)
    cur_master_db = float(_pick_float(measured, "master_gain_db", default=0.0) or 0.0)
    cur_lim_db = _pick_float(measured, "limiter_ceiling_db")

    # Estimate broadband shift from insert gain moves to avoid Master overshoot.
    est_insert_shift = (
        sum(float(g["delta_db"]) for g in planned_gain.values()) / max(1, len(role_by_track))
        if planned_gain
        else 0.0
    )
    proj_tp = tp + est_insert_shift
    proj_lufs = lufs + est_insert_shift

    if "master_volume_db" not in disabled_kinds:
        if proj_tp > ceiling_dbtp + 0.02:
            # Strict priority: eliminate True Peak clipping immediately.
            trim = -min(14.0, (proj_tp - ceiling_dbtp) + 0.5)
            # Also pull toward target_lufs if Master is dramatically over-loud.
            if proj_lufs + trim > target_lufs + 1.0:
                trim = max(-14.0, min(trim, -(proj_lufs - target_lufs) * 0.8))
            nxt_master = round(_clamp(cur_master_db + trim, -20.0, 3.0), 2)
            if abs(nxt_master - cur_master_db) >= 0.2:
                actions.append({
                    "kind": "master_volume_db",
                    "track": 0,
                    "before_db": round(cur_master_db, 2),
                    "after_db": nxt_master,
                    "delta_db": round(nxt_master - cur_master_db, 2),
                    "reason": f"Master True Peak {tp:+.1f} dBTP exceeds ceiling {ceiling_dbtp:+.1f} dBTP",
                })
        elif abs(proj_lufs - target_lufs) >= 0.85:
            desired = -(proj_lufs - target_lufs) * 0.72 * damping
            if desired > 0.0:
                headroom = max(0.0, ceiling_dbtp - proj_tp - 0.15)
                desired = min(desired, headroom)
            desired = _clamp(desired, -6.0, 4.0)
            nxt_master = round(_clamp(cur_master_db + desired, -20.0, 3.0), 2)
            if abs(nxt_master - cur_master_db) >= 0.25:
                actions.append({
                    "kind": "master_volume_db",
                    "track": 0,
                    "before_db": round(cur_master_db, 2),
                    "after_db": nxt_master,
                    "delta_db": round(nxt_master - cur_master_db, 2),
                    "reason": f"Converge integrated loudness ({lufs:+.1f} -> {target_lufs:+.1f} LUFS)",
                })

    if tp > ceiling_dbtp + 0.02 and (cur_lim_db is None or cur_lim_db > ceiling_dbtp + 0.02):
        actions.append({
            "kind": "limiter_ceiling_db",
            "track": 0,
            "before_db": round(cur_lim_db, 2) if cur_lim_db is not None else None,
            "after_db": round(ceiling_dbtp, 2),
            "reason": f"Engage Master brickwall safety ceiling at {ceiling_dbtp:+.1f} dBTP",
        })

    return actions


def converge_multitrack_mix(
    *,
    tracks: list[dict[str, Any]],
    measure_fn: Callable[[], dict[str, Any]],
    apply_fn: Callable[[list[dict[str, Any]]], Any],
    restore_fn: Callable[[Any], Any],
    max_iterations: int = 5,
    ceiling_dbtp: float = -1.0,
    target_lufs: float = -14.0,
    dry_run: bool = False,
    role_offsets_db: dict[str, float] | None = None,
) -> dict[str, Any]:
    """Full closed-loop multi-track mix convergence orchestrator with strict rollback.

    Coordinates role gain balance, kick/bass unmasking, vocal pocket & de-essing,
    harshness/mud control, stereo balance/low-end mono safety, and Master True-Peak/LUFS
    guard. Every iteration is verified via ``measure_fn()`` and scored against an
    Ears-style 0–100 composite score; any regression or True-Peak ceiling violation
    immediately invokes ``restore_fn(best_snapshot)`` and isolates faulted subsystems.
    """
    if isinstance(max_iterations, bool) or not isinstance(max_iterations, int) or not 1 <= max_iterations <= 16:
        raise ValueError("max_iterations must be an integer between 1 and 16")
    if not _is_finite(ceiling_dbtp) or not -6.0 <= float(ceiling_dbtp) <= 0.0:
        raise ValueError("ceiling_dbtp must be finite and between -6.0 and 0.0")
    if not _is_finite(target_lufs) or not -30.0 <= float(target_lufs) <= -3.0:
        raise ValueError("target_lufs must be finite and between -30.0 and -3.0")

    offsets = dict(DEFAULT_ROLE_OFFSETS_DB)
    if role_offsets_db:
        for k, v in role_offsets_db.items():
            if _is_finite(v):
                offsets[str(k)] = float(v)

    try:
        base_meas = measure_fn()
    except Exception as exc:  # noqa: BLE001
        err_msg = str(exc) or type(exc).__name__
        return {
            "ok": False,
            "dry_run": dry_run,
            "error": f"Baseline multi-track measurement failed: {err_msg}",
            "converged": False,
            "baseline_score": 0.0,
            "final_score": 0.0,
            "score_gain": 0.0,
            "baseline_masking_db": 0.0,
            "final_masking_db": 0.0,
            "masking_reduction_db": 0.0,
            "baseline_true_peak_dbtp": None,
            "final_true_peak_dbtp": None,
            "true_peak_violation": False,
            "iterations_used": 0,
            "best_iteration": 0,
            "rolled_back_to_best": False,
            "history": [],
        }
    base_scored = score_multitrack_mix(base_meas, ceiling_dbtp=ceiling_dbtp, target_lufs=target_lufs)
    if not base_scored["valid"]:
        return {
            "ok": False,
            "dry_run": dry_run,
            "error": "Baseline multi-track measurement returned silence or invalid metrics; aborted without mutating.",
            "converged": False,
            "baseline_score": 0.0,
            "final_score": 0.0,
            "score_gain": 0.0,
            "baseline_masking_db": 0.0,
            "final_masking_db": 0.0,
            "masking_reduction_db": 0.0,
            "baseline_true_peak_dbtp": None,
            "final_true_peak_dbtp": None,
            "true_peak_violation": False,
            "iterations_used": 0,
            "best_iteration": 0,
            "rolled_back_to_best": False,
            "history": [],
        }

    def _snapshot_from(meas: Mapping[str, Any]) -> Any:
        if "snapshot" in meas:
            return copy.deepcopy(meas["snapshot"])
        return copy.deepcopy({"tracks": meas.get("tracks", tracks), "master_gain_db": meas.get("master_gain_db", 0.0)})

    base_score = float(base_scored["score"])
    base_mask = float(_pick_float(base_meas, "overall_masking_db", "kick_bass_masking_db", default=0.0) or 0.0)
    _base_tp_raw = _pick_float(base_meas, "true_peak_dbtp", default=-3.0)
    base_tp = float(_base_tp_raw) if _base_tp_raw is not None else -3.0

    best_meas = base_meas
    best_scored = base_scored
    best_score = base_score
    best_mask = base_mask
    best_tp = base_tp
    best_snapshot = _snapshot_from(base_meas)
    best_iteration = 0

    if dry_run:
        proposed = _plan_multitrack_iteration(
            base_meas,
            tracks,
            ceiling_dbtp=ceiling_dbtp,
            target_lufs=target_lufs,
            role_offsets=offsets,
            damping=1.0,
            disabled_kinds=set(),
        )
        return {
            "ok": True,
            "dry_run": True,
            "converged": bool(best_score >= 94.0 and not best_scored["true_peak_violation"]),
            "baseline_score": round(base_score, 2),
            "final_score": round(base_score, 2),
            "score_gain": 0.0,
            "baseline_masking_db": round(base_mask, 3),
            "final_masking_db": round(base_mask, 3),
            "masking_reduction_db": 0.0,
            "baseline_true_peak_dbtp": round(base_tp, 2),
            "final_true_peak_dbtp": round(base_tp, 2),
            "true_peak_violation": bool(best_scored["true_peak_violation"]),
            "ceiling_dbtp": float(ceiling_dbtp),
            "target_lufs": float(target_lufs),
            "iterations_used": 0,
            "best_iteration": 0,
            "rolled_back_to_best": False,
            "proposed_actions": proposed,
            "baseline_breakdown": base_scored["subscores"],
            "final_breakdown": base_scored["subscores"],
            "history": [],
        }

    damping = 1.0
    disabled_kinds: set[str] = set()
    rolled_back = False
    history: list[dict[str, Any]] = []
    iterations_used = 0
    fatal_error: str | None = None
    rollback_error: str | None = None

    def _safe_restore() -> tuple[bool, str | None]:
        try:
            rb_res = restore_fn(copy.deepcopy(best_snapshot))
        except Exception as rb_exc:  # noqa: BLE001
            return False, str(rb_exc) or type(rb_exc).__name__
        if isinstance(rb_res, Mapping) and rb_res.get("ok") is False:
            return False, str(rb_res.get("error") or "restore_fn returned ok=False")
        return True, None

    for step in range(1, max_iterations + 1):
        actions = _plan_multitrack_iteration(
            best_meas,
            tracks,
            ceiling_dbtp=ceiling_dbtp,
            target_lufs=target_lufs,
            role_offsets=offsets,
            damping=damping,
            disabled_kinds=disabled_kinds,
        )
        if not actions:
            break

        iterations_used += 1
        applied_kinds = {str(a.get("kind")) for a in actions}
        try:
            apply_res = apply_fn(actions)
        except Exception as exc:  # noqa: BLE001 - guarantee rollback on apply error
            fatal_error = str(exc) or type(exc).__name__
            rb_ok, rb_err = _safe_restore()
            if rb_ok:
                rolled_back = True
            if rb_err is not None:
                rollback_error = rb_err
            entry: dict[str, Any] = {
                "iteration": step,
                "actions": actions,
                "accepted": False,
                "rolled_back": rb_ok,
                "error": fatal_error,
            }
            if rb_err is not None:
                entry["rollback_error"] = rb_err
            history.append(entry)
            break

        if isinstance(apply_res, Mapping) and apply_res.get("ok") is False:
            fatal_error = str(apply_res.get("error") or "apply_fn returned ok=False")
            rb_ok, rb_err = _safe_restore()
            if rb_ok:
                rolled_back = True
            if rb_err is not None:
                rollback_error = rb_err
            entry = {
                "iteration": step,
                "actions": actions,
                "accepted": False,
                "rolled_back": rb_ok,
                "error": fatal_error,
            }
            if rb_err is not None:
                entry["rollback_error"] = rb_err
            history.append(entry)
            break

        try:
            cand_meas = measure_fn()
        except Exception as exc:  # noqa: BLE001 - guarantee rollback on measure error
            fatal_error = str(exc) or type(exc).__name__
            rb_ok, rb_err = _safe_restore()
            if rb_ok:
                rolled_back = True
            if rb_err is not None:
                rollback_error = rb_err
            entry = {
                "iteration": step,
                "actions": actions,
                "accepted": False,
                "rolled_back": rb_ok,
                "error": fatal_error,
            }
            if rb_err is not None:
                entry["rollback_error"] = rb_err
            history.append(entry)
            break

        if isinstance(cand_meas, Mapping) and cand_meas.get("ok") is False:
            fatal_error = str(cand_meas.get("error") or "measure_fn returned ok=False")
            rb_ok, rb_err = _safe_restore()
            if rb_ok:
                rolled_back = True
            if rb_err is not None:
                rollback_error = rb_err
            entry = {
                "iteration": step,
                "actions": actions,
                "accepted": False,
                "rolled_back": rb_ok,
                "error": fatal_error,
            }
            if rb_err is not None:
                entry["rollback_error"] = rb_err
            history.append(entry)
            break

        cand_scored = score_multitrack_mix(cand_meas, ceiling_dbtp=ceiling_dbtp, target_lufs=target_lufs)
        if not cand_scored["valid"]:
            rb_ok, rb_err = _safe_restore()
            if rb_ok:
                rolled_back = True
            if rb_err is not None:
                rollback_error = rb_err
            entry = {
                "iteration": step,
                "actions": actions,
                "accepted": False,
                "rolled_back": rb_ok,
                "reason": "Re-measurement returned silence or invalid metrics",
            }
            if rb_err is not None:
                entry["rollback_error"] = rb_err
            history.append(entry)
            break

        cand_score = float(cand_scored["score"])
        cand_tp = float(_pick_float(cand_meas, "true_peak_dbtp", default=best_tp) or best_tp)
        cand_mask = float(_pick_float(cand_meas, "overall_masking_db", "kick_bass_masking_db", default=0.0) or 0.0)

        tp_safe = (not cand_scored["true_peak_violation"]) or (
            best_scored["true_peak_violation"] and cand_tp < best_tp - 0.05
        )
        improved = tp_safe and (cand_score > best_score + 0.05)

        if improved:
            best_meas = cand_meas
            best_scored = cand_scored
            best_score = cand_score
            best_mask = cand_mask
            best_tp = cand_tp
            best_snapshot = _snapshot_from(cand_meas)
            best_iteration = step
            history.append({
                "iteration": step,
                "actions": actions,
                "score": round(best_score, 2),
                "masking_db": round(best_mask, 3),
                "true_peak_dbtp": round(best_tp, 2),
                "accepted": True,
                "rolled_back": False,
            })
            if best_score >= 96.0 and not best_scored["true_peak_violation"]:
                break
        else:
            # Strict non-regression: restore best checkpoint immediately!
            rb_ok, rb_err = _safe_restore()
            if rb_ok:
                rolled_back = True
            if rb_err is not None:
                rollback_error = rb_err
            entry = {
                "iteration": step,
                "actions": actions,
                "score": round(cand_score, 2),
                "masking_db": round(cand_mask, 3),
                "true_peak_dbtp": round(cand_tp, 2),
                "accepted": False,
                "rolled_back": rb_ok,
            }
            if rb_err is not None:
                entry["rollback_error"] = rb_err
            history.append(entry)
            if rb_err is not None:
                break

            # Online fault isolation: disable any subsystem whose edits actively worsened its target metrics.
            fault_isolated = False
            if "eq_band" in applied_kinds:
                best_kb = float(_pick_float(best_meas, "kick_bass_masking_db", default=0.0) or 0.0)
                cand_kb = float(_pick_float(cand_meas, "kick_bass_masking_db", default=0.0) or 0.0)
                best_mid = float(_pick_float(best_meas, "mid_masking_db", default=0.0) or 0.0)
                cand_mid = float(_pick_float(cand_meas, "mid_masking_db", default=0.0) or 0.0)
                best_harsh = float(_pick_float(best_meas, "harshness_db", default=0.0) or 0.0)
                cand_harsh = float(_pick_float(cand_meas, "harshness_db", default=0.0) or 0.0)
                best_mud = float(_pick_float(best_meas, "mud_db", default=0.0) or 0.0)
                cand_mud = float(_pick_float(cand_meas, "mud_db", default=0.0) or 0.0)
                best_sib = float(_pick_float(best_meas, "sibilance_ratio", default=0.0) or 0.0)
                cand_sib = float(_pick_float(cand_meas, "sibilance_ratio", default=0.0) or 0.0)
                # Account for any simultaneous gain moves so gain shifts aren't misattributed to EQ.
                role_lookup = {
                    int(t.get("track", t.get("index", 0))): str(t.get("role") or "")
                    for t in tracks
                }
                bass_gain_up = sum(
                    max(0.0, float(a.get("delta_db", 0.0)))
                    for a in actions
                    if a.get("kind") == "gain_db" and role_lookup.get(int(a.get("track", 0))) == "bass_808"
                )
                kick_gain_down = sum(
                    max(0.0, -float(a.get("delta_db", 0.0)))
                    for a in actions
                    if a.get("kind") == "gain_db" and role_lookup.get(int(a.get("track", 0))) == "kick"
                )
                kb_margin = 0.35 + bass_gain_up + kick_gain_down
                if (
                    cand_kb > best_kb + kb_margin
                    or cand_mid > best_mid + 0.50
                    or cand_harsh > best_harsh + 0.35
                    or cand_mud > best_mud + 0.35
                    or cand_sib > best_sib + 0.015
                ):
                    disabled_kinds.add("eq_band")
                    fault_isolated = True
            if "pan" in applied_kinds:
                best_imb = float(_pick_float(best_meas, "stereo_imbalance_db", default=0.0) or 0.0)
                cand_imb = float(_pick_float(cand_meas, "stereo_imbalance_db", default=0.0) or 0.0)
                if cand_imb > best_imb + 0.25:
                    disabled_kinds.add("pan")
                    fault_isolated = True
            if "stereo_separation" in applied_kinds:
                best_lc = float(_pick_float(best_meas, "low_end_correlation", default=0.9) or 0.9)
                cand_lc = float(_pick_float(cand_meas, "low_end_correlation", default=0.9) or 0.9)
                if cand_lc < best_lc - 0.04:
                    disabled_kinds.add("stereo_separation")
                    fault_isolated = True
            if "gain_db" in applied_kinds:
                best_re = float(_pick_float(best_meas, "role_balance_error_db", default=0.0) or 0.0)
                cand_re = float(_pick_float(cand_meas, "role_balance_error_db", default=0.0) or 0.0)
                if cand_re > best_re + 0.35:
                    disabled_kinds.add("gain_db")
                    fault_isolated = True
            if not fault_isolated:
                damping *= 0.5
                if damping < 0.2:
                    break

    ok = (rollback_error is None) and (fatal_error is None or best_iteration > 0)
    result: dict[str, Any] = {
        "ok": ok,
        "dry_run": False,
        "converged": bool(ok and best_score >= 82.0 and not best_scored["true_peak_violation"]),
        "baseline_score": round(base_score, 2),
        "final_score": round(best_score, 2),
        "score_gain": round(best_score - base_score, 2),
        "baseline_masking_db": round(base_mask, 3),
        "final_masking_db": round(best_mask, 3),
        "masking_reduction_db": round(base_mask - best_mask, 3),
        "baseline_true_peak_dbtp": round(base_tp, 2),
        "final_true_peak_dbtp": round(best_tp, 2),
        "true_peak_violation": bool(best_scored["true_peak_violation"]),
        "ceiling_dbtp": float(ceiling_dbtp),
        "target_lufs": float(target_lufs),
        "iterations_used": iterations_used,
        "best_iteration": best_iteration,
        "rolled_back_to_best": rolled_back,
        "disabled_fault_kinds": sorted(disabled_kinds),
        "baseline_breakdown": base_scored["subscores"],
        "final_breakdown": best_scored["subscores"],
        "history": history,
    }
    if fatal_error is not None and rollback_error is not None:
        result["error"] = f"{fatal_error}; rollback failed: {rollback_error}"
    elif rollback_error is not None:
        result["error"] = f"Rollback failed: {rollback_error}"
    elif fatal_error is not None:
        result["error"] = fatal_error
    if rollback_error is not None:
        result["rollback_error"] = rollback_error
    return result


# ---------------------------------------------------------------------------
# 5. Deterministic Multi-Band Stereo DSP Mixer Simulator
# ---------------------------------------------------------------------------

class SimulatedMixerEngine:
    """Deterministic multi-band stereo mixer simulator with fault-injection support.

    Models per-track 7-band spectra, parametric 3-band EQ bell curves, fader gain,
    panning, FL stereo separation (``-1.0`` wide .. ``+1.0`` merged mono), low-end
    L/R phase offset, Master gain, brickwall limiter ceiling, and adversarial
    inverted-EQ / silent faults.
    """

    def __init__(
        self,
        tracks: list[dict[str, Any]],
        *,
        master_gain_db: float = 0.0,
        limiter_ceiling_db: float | None = None,
        inverted_eq_tracks: Iterable[int] | None = None,
        inverted_gain_tracks: Iterable[int] | None = None,
        silent: bool = False,
        role_offsets_db: Mapping[str, float] | None = None,
    ) -> None:
        self._tracks: dict[int, dict[str, Any]] = {}
        for raw in tracks:
            t_idx = int(raw["track"])
            bands_in = raw.get("bands") or {}
            bands = {b[0]: float(bands_in.get(b[0], -50.0)) for b in MIX_BANDS}
            eq_in = raw.get("eq") or {}
            eq: dict[int, dict[str, float]] = {}
            for b_slot, default_hz in ((0, 80.0), (1, 1200.0), (2, 6800.0)):
                src = eq_in.get(b_slot, eq_in.get(str(b_slot))) or {}
                eq[b_slot] = {
                    "freq_hz": float(src.get("freq_hz", default_hz)),
                    "gain_db": float(src.get("gain_db", 0.0)),
                    "bandwidth": float(src.get("bandwidth", 0.5)),
                }
            self._tracks[t_idx] = {
                "track": t_idx,
                "name": str(raw.get("name") or f"Insert {t_idx}"),
                "role": str(raw.get("role") or "other"),
                "bands": bands,
                "crest_db": float(raw.get("crest_db", 8.5)),
                "gain_db": float(raw.get("gain_db", 0.0)),
                "pan": _clamp(float(raw.get("pan", 0.0)), -1.0, 1.0),
                "stereo_width": _clamp(float(raw.get("stereo_width", 0.35)), 0.0, 1.0),
                "stereo_separation": _clamp(float(raw.get("stereo_separation", 0.0)), -1.0, 1.0),
                "low_end_phase_offset_deg": float(raw.get("low_end_phase_offset_deg", 0.0)),
                "eq": eq,
            }
        self.master_gain_db: float = float(master_gain_db)
        self.limiter_ceiling_db: float | None = float(limiter_ceiling_db) if limiter_ceiling_db is not None else None
        self.inverted_eq_tracks: set[int] = {int(t) for t in (inverted_eq_tracks or ())}
        self.inverted_gain_tracks: set[int] = {int(t) for t in (inverted_gain_tracks or ())}
        self.silent: bool = bool(silent)
        self.role_offsets_db: dict[str, float] = dict(DEFAULT_ROLE_OFFSETS_DB)
        if role_offsets_db:
            self.role_offsets_db.update({str(k): float(v) for k, v in role_offsets_db.items()})

    def track_descriptors(self) -> list[dict[str, Any]]:
        return [
            {"track": t["track"], "name": t["name"], "role": t["role"]}
            for _, t in sorted(self._tracks.items())
        ]

    def snapshot(self) -> dict[str, Any]:
        return copy.deepcopy({
            "tracks": self._tracks,
            "master_gain_db": self.master_gain_db,
            "limiter_ceiling_db": self.limiter_ceiling_db,
        })

    def restore(self, snap: Mapping[str, Any]) -> dict[str, Any]:
        self._tracks = copy.deepcopy(dict(snap["tracks"]))
        self.master_gain_db = float(snap.get("master_gain_db", 0.0))
        raw_lim = snap.get("limiter_ceiling_db")
        self.limiter_ceiling_db = float(raw_lim) if raw_lim is not None else None
        return {"ok": True}

    def apply_eq(
        self,
        *,
        track: int,
        band: int,
        freq_hz: float,
        gain_db: float,
        bandwidth: float = 0.5,
    ) -> dict[str, Any]:
        t = self._tracks.get(int(track))
        if t is None:
            return {"ok": False, "error": f"Unknown track {track}"}
        t["eq"][int(band)] = {
            "freq_hz": _clamp(float(freq_hz), 20.0, 18000.0),
            "gain_db": _clamp(float(gain_db), -15.0, 15.0),
            "bandwidth": _clamp(float(bandwidth), 0.15, 1.5),
        }
        return {"ok": True}

    def apply_gain(self, *, track: int, gain_db: float) -> dict[str, Any]:
        t_idx = int(track)
        if t_idx == 0:
            self.master_gain_db = _clamp(float(gain_db), -24.0, 6.0)
            return {"ok": True}
        t = self._tracks.get(t_idx)
        if t is None:
            return {"ok": False, "error": f"Unknown track {track}"}
        t["gain_db"] = _clamp(float(gain_db), -24.0, 6.0)
        return {"ok": True}

    def apply(self, actions: list[dict[str, Any]]) -> dict[str, Any]:
        for act in actions:
            kind = str(act.get("kind") or "")
            t_idx = int(act.get("track", 0))
            if kind == "eq_band":
                self.apply_eq(
                    track=t_idx,
                    band=int(act["band"]),
                    freq_hz=float(act["freq_hz"]),
                    gain_db=float(act["after_db"]),
                    bandwidth=float(act.get("bandwidth", 0.5)),
                )
            elif kind == "gain_db":
                self.apply_gain(track=t_idx, gain_db=float(act["after_db"]))
            elif kind == "master_volume_db":
                self.master_gain_db = _clamp(float(act["after_db"]), -24.0, 6.0)
            elif kind == "limiter_ceiling_db":
                self.limiter_ceiling_db = _clamp(float(act["after_db"]), -6.0, 0.0)
            elif kind == "pan":
                if t_idx in self._tracks:
                    self._tracks[t_idx]["pan"] = _clamp(float(act["after"]), -1.0, 1.0)
            elif kind == "stereo_separation":
                if t_idx in self._tracks:
                    self._tracks[t_idx]["stereo_separation"] = _clamp(float(act["after"]), -1.0, 1.0)
        return {"ok": True, "applied": len(actions)}

    def _effective_track_state(self, t: Mapping[str, Any]) -> dict[str, Any]:
        t_idx = int(t["track"])
        eq_sign = -1.0 if t_idx in self.inverted_eq_tracks else 1.0
        gain_sign = -1.0 if t_idx in self.inverted_gain_tracks else 1.0
        eff_gain = float(t["gain_db"]) * gain_sign

        band_db: dict[str, float] = {}
        band_pwr: dict[str, float] = {}
        k_pwr_total = 0.0
        raw_pwr_total = 0.0
        for bname, _lo, _hi, center_hz, k_wt in MIX_BANDS:
            eq_total = 0.0
            for b_cfg in t["eq"].values():
                eq_total += _eq_transfer_db(
                    center_hz,
                    float(b_cfg["freq_hz"]),
                    float(b_cfg["gain_db"]) * eq_sign,
                    float(b_cfg["bandwidth"]),
                )
            lv = float(t["bands"][bname]) + eff_gain + eq_total
            p = _db_to_power(lv)
            band_db[bname] = round(lv, 2)
            band_pwr[bname] = p
            raw_pwr_total += p
            k_pwr_total += _db_to_power(lv + k_wt)

        lufs = _power_to_db(k_pwr_total) - 0.691
        rms_db = _power_to_db(raw_pwr_total)

        # Stereo separation: +1.0 merges to pure mono (eff_width -> 0), -1.0 widens up to 1.0.
        sep = float(t["stereo_separation"])
        base_w = float(t["stereo_width"])
        eff_width = _clamp(base_w * (1.0 - sep), 0.0, 1.0)

        # Constant-power pan split + phase-dependent low-end correlation.
        pan = float(t["pan"])
        theta = (pan + 1.0) * (math.pi / 4.0)
        l_gain2 = math.cos(theta) ** 2
        r_gain2 = math.sin(theta) ** 2
        l_pwr = raw_pwr_total * l_gain2
        r_pwr = raw_pwr_total * r_gain2

        phase_rad = math.radians(float(t["low_end_phase_offset_deg"])) * (1.0 - max(0.0, sep))
        # High stereo width also lowers L/R correlation toward 0; phase offset > 90 deg drives it negative.
        base_corr = (1.0 - 0.85 * eff_width * eff_width) * math.cos(phase_rad)
        low_corr = _clamp(base_corr, -1.0, 1.0)
        low_pwr = band_pwr["sub"] + band_pwr["bass"]

        return {
            "track": t_idx,
            "name": t["name"],
            "role": t["role"],
            "bands": band_db,
            "band_pwr": band_pwr,
            "lufs": round(lufs, 2),
            "rms_db": round(rms_db, 2),
            "crest_db": float(t["crest_db"]),
            "gain_db": round(float(t["gain_db"]), 2),
            "pan": round(pan, 3),
            "stereo_width": round(base_w, 3),
            "stereo_separation": round(sep, 3),
            "effective_width": round(eff_width, 3),
            "eq": copy.deepcopy(t["eq"]),
            "l_pwr": l_pwr,
            "r_pwr": r_pwr,
            "low_pwr": low_pwr,
            "low_corr": low_corr,
            "raw_pwr": raw_pwr_total,
            "k_pwr": k_pwr_total,
        }

    def measure(self) -> dict[str, Any]:
        """Compute full Master + per-track acoustic & masking metrics."""
        if self.silent or not self._tracks:
            return {"ok": True, "silent": True}

        eff_list = [self._effective_track_state(t) for _, t in sorted(self._tracks.items())]
        eff_by_idx = {e["track"]: e for e in eff_list}
        master_lin = _db_to_power(self.master_gain_db)

        master_band_pwr: dict[str, float] = {b[0]: 0.0 for b in MIX_BANDS}
        total_k_pwr = 0.0
        total_l_pwr = 0.0
        total_r_pwr = 0.0
        low_corr_num = 0.0
        low_corr_den = 0.0
        overall_corr_num = 0.0
        overall_corr_den = 0.0
        side_pwr_acc = 0.0
        mid_pwr_acc = 0.0
        peak_lin_acc = 0.0

        for e in eff_list:
            for bname in master_band_pwr:
                master_band_pwr[bname] += e["band_pwr"][bname] * master_lin
            total_k_pwr += e["k_pwr"] * master_lin
            total_l_pwr += e["l_pwr"] * master_lin
            total_r_pwr += e["r_pwr"] * master_lin
            low_corr_num += e["low_pwr"] * e["low_corr"]
            low_corr_den += e["low_pwr"]
            t_corr = _clamp(1.0 - 0.85 * (e["effective_width"] ** 2), -1.0, 1.0)
            overall_corr_num += e["raw_pwr"] * t_corr
            overall_corr_den += e["raw_pwr"]
            w2 = e["effective_width"] ** 2
            side_pwr_acc += e["raw_pwr"] * w2 * master_lin
            mid_pwr_acc += e["raw_pwr"] * max(0.05, 1.0 - 0.5 * w2) * master_lin
            # Sum peak amplitude contributions conservatively (partially correlated peaks + master gain).
            t_rms_lin = math.sqrt(max(0.0, e["raw_pwr"] * master_lin))
            t_peak_lin = t_rms_lin * (10.0 ** (e["crest_db"] / 20.0))
            peak_lin_acc += t_peak_lin * t_peak_lin

        if total_k_pwr <= 1e-12:
            return {"ok": True, "silent": True}

        integrated_lufs = _power_to_db(total_k_pwr) - 0.691
        # Combine root-sum-of-squares peak with dominant transient peak for realistic mix True Peak.
        max_single_peak = max(
            math.sqrt(max(0.0, e["raw_pwr"] * master_lin)) * (10.0 ** (e["crest_db"] / 20.0))
            for e in eff_list
        )
        raw_tp_lin = 0.68 * math.sqrt(peak_lin_acc) + 0.45 * max_single_peak
        raw_tp_db = 20.0 * math.log10(max(raw_tp_lin, 1e-9))

        # Apply brickwall limiter ceiling if engaged (models clean ceiling protection with subtle loudness clamp).
        if self.limiter_ceiling_db is not None and raw_tp_db > self.limiter_ceiling_db:
            gr_db = raw_tp_db - self.limiter_ceiling_db
            true_peak_dbtp = self.limiter_ceiling_db
            integrated_lufs -= gr_db * 0.15
        else:
            true_peak_dbtp = raw_tp_db

        # Stereo balance & correlations
        l_db = _power_to_db(total_l_pwr)
        r_db = _power_to_db(total_r_pwr)
        stereo_lr_bias_db = l_db - r_db
        stereo_imbalance_db = abs(stereo_lr_bias_db)
        low_end_correlation = low_corr_num / low_corr_den if low_corr_den > 1e-12 else 0.95
        overall_correlation = overall_corr_num / overall_corr_den if overall_corr_den > 1e-12 else 0.90
        width_side_mid = _clamp(math.sqrt(side_pwr_acc / max(mid_pwr_acc, 1e-12)), 0.0, 1.0)

        # Kick vs Bass 40-140 Hz masking
        kicks = [e for e in eff_list if e["role"] == "kick"]
        basses = [e for e in eff_list if e["role"] == "bass_808"]
        kb_mask = 0.0
        kb_clash_hz = 78.0
        kb_clash_bw = 0.68
        if kicks and basses:
            sub_k = _power_to_db(sum(k["band_pwr"]["sub"] for k in kicks))
            sub_b = _power_to_db(sum(b["band_pwr"]["sub"] for b in basses))
            bass_k = _power_to_db(sum(k["band_pwr"]["bass"] for k in kicks))
            bass_b = _power_to_db(sum(b["band_pwr"]["bass"] for b in basses))
            m_sub = _compute_band_masking_db(sub_k, sub_b)
            m_bass = _compute_band_masking_db(bass_k, bass_b)
            kb_mask = max(m_sub, m_bass)
            if m_sub > 3.0 and m_bass > 3.0:
                # Both 40-80 and 80-140 Hz clash: center pocket smoothly between them.
                w_sub = m_sub / (m_sub + m_bass)
                kb_clash_hz = round((60.0 ** w_sub) * (105.0 ** (1.0 - w_sub)), 1)
                kb_clash_bw = 0.78
            elif m_sub >= m_bass:
                kb_clash_hz = 60.0
                kb_clash_bw = 0.55
            else:
                kb_clash_hz = 105.0
                kb_clash_bw = 0.55

        # Vocal pocket intelligibility, masking, and sibilance
        vocals = [e for e in eff_list if e["role"] == "vocal"]
        non_vocals = [e for e in eff_list if e["role"] != "vocal"]
        has_vocal = bool(vocals)
        vox_intel_db: float | None = None
        vox_to_inst_db: float | None = None
        vox_mask_db = 0.0
        sibilance_ratio = 0.16
        if vocals:
            vp = _power_to_db(sum(v["band_pwr"]["presence"] for v in vocals))
            ip = _power_to_db(sum(n["band_pwr"]["presence"] for n in non_vocals))
            vox_intel_db = round(vp - ip, 3)
            vox_mask_db = _compute_band_masking_db(vp, ip)
            v_lufs = _power_to_db(sum(v["k_pwr"] for v in vocals)) - 0.691
            i_lufs = _power_to_db(sum(n["k_pwr"] for n in non_vocals)) - 0.691
            vox_to_inst_db = round(v_lufs - i_lufs, 3)
            v_sib_p = sum(v["band_pwr"]["sibilance"] for v in vocals)
            v_tot_p = sum(
                v["band_pwr"]["mid"] + v["band_pwr"]["presence"] + v["band_pwr"]["sibilance"]
                for v in vocals
            )
            sibilance_ratio = round(v_sib_p / max(v_tot_p, 1e-12), 4)

        # Mid/Presence masking (for non-vocal mixes or harsh synths burying drums/chords)
        leads = [e for e in eff_list if e["role"] == "lead"]
        others_mid = [e for e in eff_list if e["role"] in ("drums", "chords_pad", "vocal")]
        mid_mask_db = vox_mask_db
        if leads and others_mid:
            lead_p = _power_to_db(sum(l["band_pwr"]["presence"] for l in leads))
            other_p = _power_to_db(sum(o["band_pwr"]["presence"] for o in others_mid))
            mid_mask_db = max(mid_mask_db, _compute_band_masking_db(other_p, lead_p))

        # Harshness (2-5 kHz overload relative to mid body) & Low-Mid Mud (200-450 Hz)
        m_pres_db = _power_to_db(master_band_pwr["presence"])
        m_mid_db = _power_to_db(master_band_pwr["mid"])
        m_lm_db = _power_to_db(master_band_pwr["low_mid"])
        m_bass_db = _power_to_db(master_band_pwr["bass"])
        # Healthy presence sits ~2 dB below mid; healthy low-mid sits ~2 dB below bass/mid average.
        harshness_db = round(max(0.0, (m_pres_db - m_mid_db) - 0.5), 3)
        mud_db = round(max(0.0, m_lm_db - (0.5 * (m_mid_db + m_bass_db) + 1.0)), 3)

        # Role balance error (mean abs deviation from genre offsets around mean anchor)
        role_entries = [
            (e["lufs"], self.role_offsets_db[e["role"]])
            for e in eff_list
            if e["role"] in self.role_offsets_db
        ]
        if len(role_entries) >= 2:
            anchor_est = sum(lv - off for lv, off in role_entries) / len(role_entries)
            role_err = sum(abs((lv - off) - anchor_est) for lv, off in role_entries) / len(role_entries)
        else:
            role_err = 0.0

        overall_masking_db = round(max(kb_mask, vox_mask_db, mid_mask_db), 3)

        return {
            "ok": True,
            "silent": False,
            "integrated_lufs": round(integrated_lufs, 2),
            "true_peak_dbtp": round(true_peak_dbtp, 2),
            "master_gain_db": round(self.master_gain_db, 2),
            "limiter_ceiling_db": self.limiter_ceiling_db,
            "kick_bass_masking_db": round(kb_mask, 3),
            "kick_bass_clash_hz": kb_clash_hz,
            "kick_bass_clash_bw": kb_clash_bw,
            "vocal_masking_db": round(vox_mask_db, 3),
            "mid_masking_db": round(mid_mask_db, 3),
            "overall_masking_db": overall_masking_db,
            "has_vocal": has_vocal,
            "vocal_intelligibility_db": vox_intel_db,
            "vocal_to_inst_db": vox_to_inst_db,
            "sibilance_ratio": sibilance_ratio,
            "harshness_db": harshness_db,
            "mud_db": mud_db,
            "role_balance_error_db": round(role_err, 3),
            "stereo_imbalance_db": round(stereo_imbalance_db, 3),
            "stereo_lr_bias_db": round(stereo_lr_bias_db, 3),
            "low_end_correlation": round(low_end_correlation, 4),
            "overall_correlation": round(overall_correlation, 4),
            "width_side_mid": round(width_side_mid, 4),
            "tracks": {
                t_idx: {
                    "track": e["track"],
                    "name": e["name"],
                    "role": e["role"],
                    "lufs": e["lufs"],
                    "rms_db": e["rms_db"],
                    "gain_db": e["gain_db"],
                    "pan": e["pan"],
                    "stereo_width": e["stereo_width"],
                    "stereo_separation": e["stereo_separation"],
                    "effective_width": e["effective_width"],
                    "bands": e["bands"],
                    "eq": e["eq"],
                }
                for t_idx, e in eff_by_idx.items()
            },
            "snapshot": self.snapshot(),
        }

    def measure_kick_bass_pair(self, kick_track: int, bass_track: int) -> dict[str, Any]:
        """Dedicated pair measurement adapter for ``converge_kick_bass_unmask``."""
        m = self.measure()
        if m.get("silent"):
            return {"ok": True, "silent": True}
        tk = m["tracks"].get(int(kick_track))
        tb = m["tracks"].get(int(bass_track))
        if tk is None or tb is None:
            return {"ok": False, "error": "Requested kick or bass track missing"}
        m_sub = _compute_band_masking_db(tk["bands"]["sub"], tb["bands"]["sub"])
        m_bass = _compute_band_masking_db(tk["bands"]["bass"], tb["bands"]["bass"])
        mask_db = max(m_sub, m_bass)
        if m_sub > 3.0 and m_bass > 3.0:
            w_sub = m_sub / (m_sub + m_bass)
            clash_hz = round((60.0 ** w_sub) * (105.0 ** (1.0 - w_sub)), 1)
            clash_bw = 0.78
        elif m_sub >= m_bass:
            clash_hz, clash_bw = 60.0, 0.55
        else:
            clash_hz, clash_bw = 105.0, 0.55
        return {
            "ok": True,
            "silent": False,
            "masking_db": mask_db,
            "clash_freq_hz": clash_hz,
            "clash_bw": clash_bw,
            "low_end_correlation": m["low_end_correlation"],
            "kick_low_db": max(tk["bands"]["sub"], tk["bands"]["bass"]),
            "bass_low_db": max(tb["bands"]["sub"], tb["bands"]["bass"]),
            "kick_eq_db": tk["eq"][0]["gain_db"],
            "kick_eq_hz": tk["eq"][0]["freq_hz"],
            "kick_eq_bw": tk["eq"][0]["bandwidth"],
            "bass_eq_db": tb["eq"][0]["gain_db"],
            "bass_eq_hz": tb["eq"][0]["freq_hz"],
            "bass_eq_bw": tb["eq"][0]["bandwidth"],
            "bass_gain_db": tb["gain_db"],
        }

    def measure_vocal_pocket(self, vocal_track: int, instrumental_tracks: list[int]) -> dict[str, Any]:
        """Dedicated vocal pocket adapter for ``converge_vocal_pocket``."""
        m = self.measure()
        if m.get("silent"):
            return {"ok": True, "silent": True}
        tv = m["tracks"].get(int(vocal_track))
        if tv is None:
            return {"ok": False, "error": "Requested vocal track missing"}
        inst_list = [m["tracks"][t] for t in instrumental_tracks if t in m["tracks"]]
        if not inst_list:
            return {"ok": False, "error": "No matching instrumental tracks"}
        vp = tv["bands"]["presence"]
        ip = _power_to_db(sum(_db_to_power(it["bands"]["presence"]) for it in inst_list))
        intel_db = round(vp - ip, 3)
        inst_pres = {it["track"]: it["bands"]["presence"] for it in inst_list}
        max_ip = max(inst_pres.values())
        weights = {
            t: round(_clamp(1.0 - max(0.0, max_ip - lv) / 10.0, 0.35, 1.0), 3)
            for t, lv in inst_pres.items()
        }
        return {
            "ok": True,
            "silent": False,
            "intelligibility_db": intel_db,
            "sibilance_ratio": m["sibilance_ratio"],
            "vocal_to_inst_db": m["vocal_to_inst_db"] if m["vocal_to_inst_db"] is not None else 0.0,
            "pocket_freq_hz": 2700.0,
            "sibilance_freq_hz": 6800.0,
            "inst_eq_db": {it["track"]: it["eq"][1]["gain_db"] for it in inst_list},
            "vocal_deess_db": tv["eq"][2]["gain_db"],
            "vocal_gain_db": tv["gain_db"],
            "instrumental_clash_weights": weights,
        }


# ---------------------------------------------------------------------------
# 6. Six-Scenario Multi-Track Mix Benchmark Suite
# ---------------------------------------------------------------------------

def _build_benchmark_scenarios() -> list[tuple[str, str, SimulatedMixerEngine]]:
    """Build 6 deliberately broken realistic multi-track mix scenarios."""
    scenarios: list[tuple[str, str, SimulatedMixerEngine]] = []

    # 1. Muddy kick/808 60 Hz clash + low-mid buildup
    s1 = SimulatedMixerEngine(
        tracks=[
            {
                "track": 1, "name": "Kick", "role": "kick", "crest_db": 10.5, "stereo_width": 0.05,
                "bands": {"sub": -16.0, "bass": -18.0, "low_mid": -28.0, "mid": -27.0, "presence": -31.0, "sibilance": -38.0, "air": -44.0},
            },
            {
                "track": 2, "name": "808 Bass", "role": "bass_808", "crest_db": 5.5, "stereo_width": 0.15, "gain_db": 2.5,
                "bands": {"sub": -14.5, "bass": -17.5, "low_mid": -19.0, "mid": -30.0, "presence": -40.0, "sibilance": -46.0, "air": -50.0},
            },
            {
                "track": 3, "name": "Drums", "role": "drums", "crest_db": 10.0, "stereo_width": 0.40, "gain_db": -2.5,
                "bands": {"sub": -42.0, "bass": -30.0, "low_mid": -24.0, "mid": -22.0, "presence": -24.0, "sibilance": -26.0, "air": -29.0},
            },
            {
                "track": 4, "name": "Chords Pad", "role": "chords_pad", "crest_db": 5.0, "stereo_width": 0.65, "gain_db": 2.0,
                "bands": {"sub": -34.0, "bass": -24.0, "low_mid": -17.5, "mid": -24.0, "presence": -29.0, "sibilance": -36.0, "air": -42.0},
            },
        ],
        master_gain_db=-2.0,
    )
    scenarios.append(("muddy_kick_808_clash", "Muddy kick/808 60 Hz clash & low-mid mud", s1))

    # 2. Buried vocal behind bright synth + vocal sibilance
    s2 = SimulatedMixerEngine(
        tracks=[
            {
                "track": 1, "name": "Kick", "role": "kick", "crest_db": 10.0, "stereo_width": 0.05,
                "bands": {"sub": -18.0, "bass": -20.0, "low_mid": -30.0, "mid": -29.0, "presence": -33.0, "sibilance": -40.0, "air": -45.0},
            },
            {
                "track": 2, "name": "808 Bass", "role": "bass_808", "crest_db": 5.5, "stereo_width": 0.10,
                "bands": {"sub": -23.0, "bass": -19.5, "low_mid": -28.0, "mid": -32.0, "presence": -42.0, "sibilance": -48.0, "air": -52.0},
            },
            {
                "track": 3, "name": "Lead Vocal", "role": "vocal", "crest_db": 7.5, "stereo_width": 0.12, "gain_db": -3.5,
                "bands": {"sub": -48.0, "bass": -38.0, "low_mid": -26.0, "mid": -22.0, "presence": -22.5, "sibilance": -18.0, "air": -29.0},
            },
            {
                "track": 4, "name": "Bright Synth", "role": "lead", "crest_db": 6.5, "stereo_width": 0.55, "gain_db": 2.5,
                "bands": {"sub": -42.0, "bass": -32.0, "low_mid": -24.0, "mid": -22.0, "presence": -18.5, "sibilance": -26.0, "air": -31.0},
            },
            {
                "track": 5, "name": "Chords Pad", "role": "chords_pad", "crest_db": 5.0, "stereo_width": 0.65,
                "bands": {"sub": -44.0, "bass": -32.0, "low_mid": -24.0, "mid": -24.0, "presence": -24.5, "sibilance": -32.0, "air": -38.0},
            },
        ],
        master_gain_db=0.0,
    )
    scenarios.append(("buried_vocal_bright_synth", "Buried vocal behind bright synth & sibilance", s2))

    # 3. Harsh 3 kHz synth overload
    s3 = SimulatedMixerEngine(
        tracks=[
            {
                "track": 1, "name": "Kick", "role": "kick", "crest_db": 10.0, "stereo_width": 0.05,
                "bands": {"sub": -17.0, "bass": -19.0, "low_mid": -29.0, "mid": -28.0, "presence": -33.0, "sibilance": -40.0, "air": -46.0},
            },
            {
                "track": 2, "name": "Sub Bass", "role": "bass_808", "crest_db": 5.5, "stereo_width": 0.10,
                "bands": {"sub": -18.5, "bass": -19.0, "low_mid": -29.0, "mid": -34.0, "presence": -44.0, "sibilance": -50.0, "air": -54.0},
            },
            {
                "track": 3, "name": "Drums", "role": "drums", "crest_db": 9.5, "stereo_width": 0.42,
                "bands": {"sub": -42.0, "bass": -31.0, "low_mid": -26.0, "mid": -22.5, "presence": -25.0, "sibilance": -27.0, "air": -30.0},
            },
            {
                "track": 4, "name": "Harsh Lead", "role": "lead", "crest_db": 6.5, "stereo_width": 0.50, "gain_db": 2.5,
                "bands": {"sub": -44.0, "bass": -34.0, "low_mid": -26.0, "mid": -24.0, "presence": -15.0, "sibilance": -25.0, "air": -32.0},
            },
            {
                "track": 5, "name": "Warm Pad", "role": "chords_pad", "crest_db": 5.0, "stereo_width": 0.65,
                "bands": {"sub": -44.0, "bass": -32.0, "low_mid": -25.0, "mid": -25.0, "presence": -28.0, "sibilance": -35.0, "air": -42.0},
            },
        ],
        master_gain_db=-1.0,
    )
    scenarios.append(("harsh_3khz_synth_overload", "Harsh 3 kHz synth overload & mid masking", s3))

    # 4. Lopsided stereo & low-end phase mud
    s4 = SimulatedMixerEngine(
        tracks=[
            {
                "track": 1, "name": "Kick", "role": "kick", "crest_db": 10.0, "stereo_width": 0.05,
                "bands": {"sub": -17.0, "bass": -19.5, "low_mid": -30.0, "mid": -28.0, "presence": -33.0, "sibilance": -40.0, "air": -45.0},
            },
            {
                "track": 2, "name": "Wide Phase 808", "role": "bass_808", "crest_db": 5.5,
                "stereo_width": 0.92, "low_end_phase_offset_deg": 115.0,
                "bands": {"sub": -16.5, "bass": -18.0, "low_mid": -24.0, "mid": -32.0, "presence": -42.0, "sibilance": -48.0, "air": -52.0},
            },
            {
                "track": 3, "name": "Drums", "role": "drums", "crest_db": 9.5, "stereo_width": 0.45,
                "bands": {"sub": -42.0, "bass": -32.0, "low_mid": -25.0, "mid": -22.5, "presence": -24.0, "sibilance": -27.0, "air": -30.0},
            },
            {
                "track": 4, "name": "Left-Panned Lead", "role": "lead", "crest_db": 6.5, "stereo_width": 0.40, "pan": -0.90,
                "bands": {"sub": -44.0, "bass": -34.0, "low_mid": -26.0, "mid": -21.0, "presence": -23.0, "sibilance": -29.0, "air": -35.0},
            },
            {
                "track": 5, "name": "Left-Panned Pad", "role": "chords_pad", "crest_db": 5.0, "stereo_width": 0.55, "pan": -0.80,
                "bands": {"sub": -42.0, "bass": -30.0, "low_mid": -23.0, "mid": -22.5, "presence": -27.0, "sibilance": -35.0, "air": -40.0},
            },
        ],
        master_gain_db=0.0,
    )
    scenarios.append(("lopsided_stereo_phase_mud", "Lopsided stereo pan & wide out-of-phase low end", s4))

    # 5. Clipping / over-loud master exceeding -1.0 dBTP + low-end overlap
    s5 = SimulatedMixerEngine(
        tracks=[
            {
                "track": 1, "name": "Hot Kick", "role": "kick", "crest_db": 11.0, "stereo_width": 0.05, "gain_db": 2.0,
                "bands": {"sub": -14.0, "bass": -16.0, "low_mid": -27.0, "mid": -25.0, "presence": -30.0, "sibilance": -37.0, "air": -43.0},
            },
            {
                "track": 2, "name": "Hot 808", "role": "bass_808", "crest_db": 6.0, "stereo_width": 0.15, "gain_db": 2.5,
                "bands": {"sub": -14.5, "bass": -16.5, "low_mid": -25.0, "mid": -31.0, "presence": -41.0, "sibilance": -47.0, "air": -51.0},
            },
            {
                "track": 3, "name": "Hot Drums", "role": "drums", "crest_db": 10.5, "stereo_width": 0.42, "gain_db": 1.5,
                "bands": {"sub": -40.0, "bass": -29.0, "low_mid": -23.0, "mid": -20.0, "presence": -22.0, "sibilance": -25.0, "air": -28.0},
            },
            {
                "track": 4, "name": "Hot Lead", "role": "lead", "crest_db": 7.0, "stereo_width": 0.55, "gain_db": 2.0,
                "bands": {"sub": -42.0, "bass": -32.0, "low_mid": -24.0, "mid": -21.0, "presence": -22.5, "sibilance": -28.0, "air": -34.0},
            },
        ],
        master_gain_db=3.5,
    )
    scenarios.append(("clipping_overloud_master", "Clipping over-loud master exceeding -1.0 dBTP", s5))

    # 6. Adversarial faulty/inverted EQ plugin (proves 100% rollback protection!)
    s6 = SimulatedMixerEngine(
        tracks=[
            {
                "track": 1, "name": "Kick", "role": "kick", "crest_db": 8.0, "stereo_width": 0.05,
                "bands": {"sub": -18.5, "bass": -21.0, "low_mid": -30.0, "mid": -28.0, "presence": -33.0, "sibilance": -40.0, "air": -46.0},
            },
            {
                "track": 2, "name": "Faulty-EQ Bass", "role": "bass_808", "crest_db": 5.5, "stereo_width": 0.08,
                "bands": {"sub": -19.5, "bass": -22.5, "low_mid": -28.0, "mid": -34.0, "presence": -44.0, "sibilance": -50.0, "air": -54.0},
            },
            {
                "track": 3, "name": "Drums", "role": "drums", "crest_db": 8.0, "stereo_width": 0.40,
                "bands": {"sub": -44.0, "bass": -32.0, "low_mid": -27.0, "mid": -24.5, "presence": -25.5, "sibilance": -29.0, "air": -33.0},
            },
            {
                "track": 4, "name": "Faulty-EQ Synth", "role": "lead", "crest_db": 6.0, "stereo_width": 0.48,
                "bands": {"sub": -44.0, "bass": -34.0, "low_mid": -28.0, "mid": -26.5, "presence": -21.5, "sibilance": -30.0, "air": -36.0},
            },
        ],
        master_gain_db=-1.6,
        inverted_eq_tracks={2, 4},
    )
    scenarios.append(("adversarial_inverted_eq", "Adversarial inverted EQ plugin rollback proof", s6))

    return scenarios


def run_simulated_mix_benchmark(
    *,
    max_iterations: int = 5,
    ceiling_dbtp: float = -1.0,
    target_lufs: float = -14.0,
) -> dict[str, Any]:
    """Run all 6 simulated broken-mix scenarios through ``converge_multitrack_mix``."""
    scenarios_out: list[dict[str, Any]] = []
    score_gains: list[float] = []
    mask_reductions: list[float] = []
    tp_violations = 0
    non_regressions = 0

    for name, description, engine in _build_benchmark_scenarios():
        res = converge_multitrack_mix(
            tracks=engine.track_descriptors(),
            measure_fn=engine.measure,
            apply_fn=engine.apply,
            restore_fn=engine.restore,
            max_iterations=max_iterations,
            ceiling_dbtp=ceiling_dbtp,
            target_lufs=target_lufs,
        )
        # Independently re-measure the live simulator after convergence to verify rollback integrity!
        post_meas = engine.measure()
        post_scored = score_multitrack_mix(post_meas, ceiling_dbtp=ceiling_dbtp, target_lufs=target_lufs)
        post_score = float(post_scored["score"])
        base_score = float(res["baseline_score"])
        non_reg = post_score >= base_score - 1e-6
        tp_viol = bool(post_scored["true_peak_violation"])

        if non_reg:
            non_regressions += 1
        if tp_viol:
            tp_violations += 1
        gain = round(post_score - base_score, 2)
        mask_red = round(float(res["masking_reduction_db"]), 3)
        score_gains.append(gain)
        mask_reductions.append(mask_red)

        scenarios_out.append({
            "name": name,
            "description": description,
            "ok": bool(res["ok"]),
            "baseline_score": base_score,
            "final_score": post_score,
            "score_gain": gain,
            "baseline_masking_db": res["baseline_masking_db"],
            "final_masking_db": res["final_masking_db"],
            "masking_reduction_db": mask_red,
            "baseline_true_peak_dbtp": res["baseline_true_peak_dbtp"],
            "final_true_peak_dbtp": round(float(post_meas["true_peak_dbtp"]), 2),
            "true_peak_violation": tp_viol,
            "non_regression": non_reg,
            "iterations_used": res["iterations_used"],
            "best_iteration": res["best_iteration"],
            "rolled_back_to_best": res["rolled_back_to_best"],
            "disabled_fault_kinds": res["disabled_fault_kinds"],
        })

    n = max(1, len(scenarios_out))
    return {
        "ok": tp_violations == 0 and non_regressions == len(scenarios_out),
        "scenario_count": len(scenarios_out),
        "scenarios": scenarios_out,
        "mean_score_gain": round(sum(score_gains) / n, 2),
        "mean_masking_reduction_db": round(sum(mask_reductions) / n, 2),
        "true_peak_violations": tp_violations,
        "non_regression_rate": round(non_regressions / n, 4),
    }


__all__ = [
    "DEFAULT_ROLE_OFFSETS_DB",
    "MIX_BANDS",
    "SimulatedMixerEngine",
    "converge_kick_bass_unmask",
    "converge_multitrack_mix",
    "converge_vocal_pocket",
    "run_simulated_mix_benchmark",
    "score_multitrack_mix",
]
