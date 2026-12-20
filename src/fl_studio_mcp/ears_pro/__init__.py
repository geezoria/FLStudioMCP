"""Producer Ears 2.0: EQ 2 fitting, section dynamics and dependency-free PNG renders.

* ``fit_eq2_bands`` fits FL Studio's 7-band Fruity Parametric EQ 2 to the
  1/3-octave smoothed difference between a mix and a reference WAV or a genre
  curve from ``mix_converge``. It's a box-constrained, damped coordinate
  descent that never accepts a step that raises the spectral error.
* ``plan_eq2_limiter_iteration`` adds a Fruity Limiter sample-peak ceiling
  derived from the 4x oversampled true peak in ``loudness.report``.
* ``analyze_sections`` measures loudness, dynamics, width and brightness per
  arrangement section and compares them with a reference.
* ``render_spectrogram_png`` and ``render_section_comparison_png`` write 24-bit
  RGB PNGs with only ``zlib`` and ``struct``.

``numpy``, ``scipy`` and ``soundfile`` load lazily inside the functions that
need them. Nothing here prints to stdout (the MCP channel).
"""

from __future__ import annotations

import base64
import logging
import math
import os
import re
import struct
import tempfile
import zlib
from pathlib import Path
from typing import Any, Callable, Sequence
from uuid import uuid4

from .. import loudness
from . import _dsp, _eq2_fit, _profiles, _visuals
from ._dsp import (
    _analyze_array,
    _as_spectrum,
    _contrast,
    _energy_score,
    _marker_time,
    _read_audio,
    analyze_sections,
    band_spectrum,
    section_bounds,
    six_band_db,
    spectral_delta_db,
)
from ._eq2_fit import (
    _initial_bands,
    apply_eq2_plan_live,
    fit_eq2_bands,
    plan_eq2_limiter_iteration,
)
from ._profiles import (
    BAND_CENTERS,
    BAND_EDGES,
    EQ2_BANDS,
    EQ2_LAYOUT,
    EQ2_PLUGIN,
    EQ2_SHAPES,
    EQ2_WIDTH_MAX_Q,
    EQ2_WIDTH_MIN_Q,
    EQ2_WIDTH_SAFE_RANGE,
    GENRE_PROFILES,
    LIMITER_PLUGIN,
    MAX_ANALYSIS_SECONDS,
    MAX_HZ,
    MAX_TOTAL_DB,
    MIN_HZ,
    MIN_SPECTRUM_SECONDS,
    N_BANDS,
    PROFILE_NAMES,
    Q_RANGE,
    _DISPLAY_NUM,
    _DROP_WORDS,
    _FLOOR_DB,
    _OCT,
    _STEP,
    _attr,
    _bridge_call,
    _db10,
    _finite,
    _genre_bands,
    _golden,
    _interp_log,
    _parse_plugin_display,
    _pick_eq2_limiter_slots,
    _r,
    _weighted_rms,
    band_response_db,
    eq2_width_to_q,
    limiter_ceiling_plan,
    q_to_eq2_width,
    q_to_octaves,
    read_eq2_limiter_state_live,
)
from ._visuals import (
    _BG,
    _BOTTOM,
    _FONT_ROWS,
    _GRID,
    _LEFT,
    _MAGMA,
    _TEXT,
    MAX_H,
    MAX_W,
    MIN_DIM,
    PNG_SIGNATURE,
    _Canvas,
    _atomic_write,
    _check_dims,
    _chunk,
    _finish,
    _freq_label,
    _time_label,
    _time_step,
    collect_media_candidates,
    colormap_lut,
    encode_png,
    png_dimensions,
    render_comparison_png,
    render_section_comparison_png,
    render_spectrogram_png,
)

log = logging.getLogger(__name__)
fit_eq2_master = plan_eq2_limiter_iteration


def converge_eq2_master(
    bridge: Any,
    capture_fn: Callable[[], str | os.PathLike | dict[str, Any]],
    target: Any,
    *,
    max_iterations: int = 3,
    master_track: int = 0,
    max_step_db: float = 2.5,
    ceiling_dbtp: float = -1.0,
    target_lufs: float | None = None,
    tolerance_db: float = 0.7,
    lufs_tolerance_db: float = 0.75,
    min_improvement_db: float = 0.05,
    true_peak_tolerance_db: float = 0.15,
    apply_width: bool = True,
    auto_load_plugins: bool = False,
    load_effect: Callable[[int, str], dict[str, Any]] | None = None,
    save_checkpoint_fn: Callable[[str], Any] | None = None,
    restore_checkpoint_fn: Callable[[str], Any] | None = None,
    report_fn: Callable[..., dict[str, Any]] | None = None,
    cleanup_temp_captures: bool = True,
) -> dict[str, Any]:
    """Run a multi-step Measure -> Fit -> Apply -> Re-Measure Parametric EQ 2 convergence loop.

    Tracks the best-scoring checkpoint
    (`rms_error_db + 4.0 * true_peak_excess_db + 0.8 * lufs_error_db` when LUFS targeting /
    Limiter gain control is active) and automatically rolls back to that checkpoint if any
    subsequent step degrades spectral error, overshoots ``ceiling_dbtp``, fails to improve,
    or encounters a live apply error.
    """
    read_state_fn = _attr("read_eq2_limiter_state_live", read_eq2_limiter_state_live)
    plan_iter_fn = _attr("plan_eq2_limiter_iteration", plan_eq2_limiter_iteration)
    apply_live_fn = _attr("apply_eq2_plan_live", apply_eq2_plan_live)

    if isinstance(max_iterations, bool) or not isinstance(max_iterations, int) or not 1 <= max_iterations <= 8:
        raise ValueError("max_iterations must be an integer between 1 and 8")
    if isinstance(master_track, bool) or not isinstance(master_track, int) or master_track < 0:
        raise ValueError("master_track must be a mixer track index >= 0")
    ceiling_dbtp = _finite(ceiling_dbtp, "ceiling_dbtp")
    if not -6.0 <= ceiling_dbtp <= 0.0:
        raise ValueError("ceiling_dbtp must be between -6.0 and 0.0")
    lufs_tolerance_db = _finite(lufs_tolerance_db, "lufs_tolerance_db")
    if lufs_tolerance_db <= 0.0:
        raise ValueError("lufs_tolerance_db must be > 0")
    if target_lufs is not None:
        target_lufs = _finite(target_lufs, "target_lufs")
        if not -30.0 <= target_lufs <= -3.0:
            raise ValueError("target_lufs must be between -30.0 and -3.0")

    if save_checkpoint_fn is None or restore_checkpoint_fn is None:
        from .. import mix_session

        if save_checkpoint_fn is None:
            def save_checkpoint_fn(name: str) -> Any:
                return mix_session.save(name, include_plugin_params=True, track_indices=[master_track])
        if restore_checkpoint_fn is None:
            def restore_checkpoint_fn(name: str) -> Any:
                return mix_session.restore(name)

    def _cp_name(tag: str) -> str:
        return f"eq2-conv-{tag}-{uuid4().hex[:8]}"

    def _read_limiter_gain_live(state: dict[str, Any] | None) -> float | None:
        if isinstance(state, dict) and state.get("current_limiter_gain_db") is not None:
            raw = state["current_limiter_gain_db"]
            if isinstance(raw, (int, float)) and not isinstance(raw, bool) and math.isfinite(float(raw)):
                return float(raw)
        readback = state.get("readback") if isinstance(state, dict) else None
        limiter_slot = readback.get("limiter_slot") if isinstance(readback, dict) else None
        if limiter_slot is None:
            return None
        try:
            bridge_call = _attr("_bridge_call", _bridge_call)
            loc = {"index": master_track, "slot": limiter_slot, "location": "mixer"}
            found = bridge_call(bridge, "plugins.findParam", **loc, name_contains="Gain")
            for match in (found or {}).get("matches") or ():
                mname = str(match.get("name", "")).casefold()
                if mname in ("gain", "limiter gain"):
                    got = bridge_call(bridge, "plugins.getParam", **loc, param=match["idx"])
                    parsed = _parse_plugin_display((got or {}).get("value_string"), "db")
                    if parsed is not None:
                        return parsed
        except Exception:  # noqa: BLE001 - best-effort live gain readback
            return None
        return None

    def _measure_step() -> tuple[dict[str, Any], dict[str, Any] | None, dict[str, Any]]:
        cap = capture_fn()
        temp_wav: Path | None = None
        provenance: dict[str, Any] | None = None
        if isinstance(cap, dict):
            if cap.get("ok") is False:
                raise RuntimeError(str(cap.get("error") or "Live capture failed"))
            provenance = cap.get("capture_provenance") if isinstance(cap.get("capture_provenance"), dict) else None
            sig_q = (provenance or {}).get("signal_quality") if isinstance(provenance, dict) else None
            if cap.get("silent_capture") or (isinstance(sig_q, dict) and sig_q.get("usable") is False):
                raise RuntimeError("Captured silence or unusable signal during EQ2 convergence")
            wav_path = Path(str(cap["path"]))
            if cap.get("temporary") and cleanup_temp_captures:
                temp_wav = wav_path
        else:
            wav_path = Path(cap)

        try:
            state = read_state_fn(bridge, master_track)
            plan_kwargs: dict[str, Any] = {
                "max_step_db": max_step_db,
                "ceiling_dbtp": ceiling_dbtp,
                "current_bands": state["current_bands"],
                "current_limiter_ceiling_db": state["current_limiter_ceiling_db"],
                "tolerance_db": tolerance_db,
                "report_fn": report_fn,
            }
            cur_lim_gain = _read_limiter_gain_live(state)
            if cur_lim_gain is not None:
                plan_kwargs["current_limiter_gain_db"] = cur_lim_gain
            if target_lufs is not None:
                plan_kwargs["target_lufs"] = target_lufs
            plan = plan_iter_fn(
                wav_path,
                target,
                **plan_kwargs,
            )
            return plan, provenance, state
        finally:
            if temp_wav is not None:
                temp_wav.unlink(missing_ok=True)

    lufs_weight = 0.8

    def _planned_gain_change(plan: dict[str, Any]) -> float:
        lim = plan.get("limiter") if isinstance(plan.get("limiter"), dict) else {}
        val = lim.get("gain_change_db")
        if isinstance(val, (int, float)) and not isinstance(val, bool) and math.isfinite(float(val)):
            return float(val)
        return 0.0

    def _has_limiter_control(state: dict[str, Any] | None, plan: dict[str, Any]) -> bool:
        readback = state.get("readback") if isinstance(state, dict) else None
        if isinstance(readback, dict) and "limiter_slot" in readback:
            return (readback["limiter_slot"] is not None) or (auto_load_plugins and load_effect is not None)
        if isinstance(state, dict) and (
            state.get("current_limiter_ceiling_db") is not None
            or state.get("current_limiter_gain_db") is not None
        ):
            return True
        if auto_load_plugins and load_effect is not None:
            return True
        lim = plan.get("limiter") if isinstance(plan.get("limiter"), dict) else {}
        return abs(_planned_gain_change(plan)) >= 0.05 or bool(lim.get("gain_param"))

    def _lufs_error(plan: dict[str, Any], has_limiter: bool) -> tuple[float | None, float | None]:
        loud = plan.get("loudness") if isinstance(plan.get("loudness"), dict) else {}
        meas = loud.get("integrated_lufs")
        tgt = loud.get("target_lufs")
        meas_f = (
            float(meas)
            if isinstance(meas, (int, float)) and not isinstance(meas, bool) and math.isfinite(float(meas))
            else None
        )
        tgt_f = (
            float(tgt)
            if isinstance(tgt, (int, float)) and not isinstance(tgt, bool) and math.isfinite(float(tgt))
            else None
        )
        if meas_f is None or tgt_f is None:
            return meas_f, None
        lufs_active = target_lufs is not None or has_limiter or abs(_planned_gain_change(plan)) >= 0.05
        if not lufs_active:
            return meas_f, None
        return meas_f, abs(meas_f - tgt_f)

    def _score_plan(
        plan: dict[str, Any],
        has_limiter: bool,
    ) -> tuple[float, float | None, float, float | None, float | None, float]:
        rms_err = float(plan["eq"]["rms_error_before_db"])
        tp = plan["loudness"].get("true_peak_dbtp")
        tp_f = float(tp) if tp is not None and math.isfinite(tp) else None
        tp_excess = max(0.0, tp_f - ceiling_dbtp) if tp_f is not None else 0.0
        lufs_meas, lufs_err = _lufs_error(plan, has_limiter)
        lufs_term = (lufs_err * lufs_weight) if lufs_err is not None else 0.0
        score = round(rms_err + tp_excess * 4.0 + lufs_term, 4)
        return rms_err, tp_f, tp_excess, lufs_meas, lufs_err, score

    def _has_pending_edits(plan: dict[str, Any], has_limiter: bool) -> bool:
        if plan["eq"]["edits"]:
            return True
        if abs(float(plan["limiter"].get("change_db") or 0.0)) >= 0.05:
            return True
        if has_limiter and abs(_planned_gain_change(plan)) >= 0.05:
            return True
        return False

    def _is_measured_converged(plan: dict[str, Any], rms_err: float, has_limiter: bool) -> bool:
        lim = plan["limiter"]
        lim_settled = bool(lim.get("true_peak_ok", True)) and abs(float(lim.get("change_db") or 0.0)) < 0.05
        gain_change = abs(_planned_gain_change(plan))
        _lufs_meas, lufs_err = _lufs_error(plan, has_limiter)
        lufs_settled = True
        if has_limiter and (target_lufs is not None or gain_change >= 0.05 or lufs_err is not None):
            lufs_settled = (gain_change <= lufs_tolerance_db) and (
                lufs_err is None or lufs_err <= lufs_tolerance_db
            )
        return rms_err <= tolerance_db and lim_settled and lufs_settled

    baseline_plan, last_provenance, baseline_state = _measure_step()
    baseline_has_limiter = _has_limiter_control(baseline_state, baseline_plan)
    (
        baseline_rms,
        baseline_tp,
        baseline_tp_excess,
        baseline_lufs,
        _baseline_lufs_err,
        baseline_score,
    ) = _score_plan(baseline_plan, baseline_has_limiter)
    resolved_target_lufs = baseline_plan.get("loudness", {}).get("target_lufs")

    baseline_converged = _is_measured_converged(baseline_plan, baseline_rms, baseline_has_limiter)
    if baseline_converged or not _has_pending_edits(baseline_plan, baseline_has_limiter):
        return {
            "ok": True,
            "master_track": master_track,
            "target": baseline_plan["eq"]["target"],
            "target_lufs": _r(resolved_target_lufs),
            "initial_checkpoint": None,
            "best_checkpoint": None,
            "best_iteration": 0,
            "rolled_back": False,
            "rollback_reason": None,
            "converged": baseline_converged,
            "baseline_rms_error_db": round(baseline_rms, 3),
            "final_rms_error_db": round(baseline_rms, 3),
            "rms_error_reduction_db": 0.0,
            "baseline_true_peak_dbtp": _r(baseline_tp),
            "final_true_peak_dbtp": _r(baseline_tp),
            "baseline_integrated_lufs": _r(baseline_lufs),
            "final_integrated_lufs": _r(baseline_lufs),
            "baseline_score": baseline_score,
            "final_score": baseline_score,
            "iterations": [],
            "last_provenance": last_provenance,
        }

    initial_cp = _cp_name("init")
    save_checkpoint_fn(initial_cp)
    best_cp = initial_cp
    best_rms = baseline_rms
    best_tp = baseline_tp
    best_tp_excess = baseline_tp_excess
    best_lufs = baseline_lufs
    best_score = baseline_score
    best_iteration = 0
    cur_plan = baseline_plan
    iterations: list[dict[str, Any]] = []
    rolled_back = False
    rollback_reason: str | None = None
    loop_rollback_error: str | None = None
    converged = False

    def _rollback(cp: str) -> tuple[bool, str | None]:
        """Restore `cp`; `(ok, error)` honours a structured ``{"ok": False}`` reply."""
        try:
            rb = restore_checkpoint_fn(cp)
        except Exception as rb_exc:  # noqa: BLE001 - surfaced as rollback_error
            return False, str(rb_exc) or type(rb_exc).__name__
        if isinstance(rb, dict) and not bool(rb.get("ok", True)):
            return False, str(rb.get("error") or "checkpoint restore failed")
        return True, None

    try:
        for step in range(1, max_iterations + 1):
            apply_res = apply_live_fn(
                bridge,
                cur_plan,
                track=master_track,
                apply_width=apply_width,
                auto_load_plugins=auto_load_plugins and step == 1,
                load_effect=load_effect,
                save_undo=(step == 1),
            )
            if not apply_res.get("ok"):
                rolled_back, loop_rollback_error = _rollback(best_cp)
                rollback_reason = "apply_failed"
                failed_entry: dict[str, Any] = {
                    "iteration": step,
                    "applied": apply_res,
                    "improved": False,
                    "rolled_back_to": best_cp,
                    "rollback_reason": rollback_reason,
                }
                if loop_rollback_error is not None:
                    failed_entry["rollback_error"] = loop_rollback_error
                iterations.append(failed_entry)
                break

            next_plan, step_prov, next_state = _measure_step()
            if step_prov is not None:
                last_provenance = step_prov
            next_has_limiter = _has_limiter_control(next_state, next_plan)
            (
                after_rms,
                after_tp,
                after_tp_excess,
                after_lufs,
                after_lufs_err,
                after_score,
            ) = _score_plan(next_plan, next_has_limiter)

            tp_overshot = after_tp_excess > true_peak_tolerance_db and after_tp_excess > best_tp_excess + 0.05
            spectral_degraded = after_rms > best_rms + 0.05
            score_improved = after_score < best_score - min_improvement_db
            improved = (not tp_overshot) and (not spectral_degraded) and score_improved

            entry: dict[str, Any] = {
                "iteration": step,
                "rms_error_before_db": round(best_rms, 3),
                "rms_error_after_db": round(after_rms, 3),
                "true_peak_after_dbtp": _r(after_tp),
                "integrated_lufs_after": _r(after_lufs),
                "lufs_error_after_db": _r(after_lufs_err),
                "score_before": best_score,
                "score_after": after_score,
                "applied_edits_count": len(apply_res.get("applied_edits") or []),
                "width_applied": bool(apply_res.get("width_applied")),
                "improved": improved,
            }

            if improved:
                step_cp = _cp_name(f"iter{step}")
                save_checkpoint_fn(step_cp)
                best_cp = step_cp
                best_rms = after_rms
                best_tp = after_tp
                best_tp_excess = after_tp_excess
                best_lufs = after_lufs
                best_score = after_score
                best_iteration = step
                entry["checkpoint"] = step_cp
                iterations.append(entry)
                cur_plan = next_plan
                if _is_measured_converged(next_plan, after_rms, next_has_limiter):
                    converged = True
                    break
                if not _has_pending_edits(next_plan, next_has_limiter):
                    break
            else:
                if tp_overshot:
                    rollback_reason = "true_peak_overshoot"
                elif spectral_degraded:
                    rollback_reason = "spectral_error_degraded"
                else:
                    rollback_reason = "no_improvement"
                rolled_back, loop_rollback_error = _rollback(best_cp)
                entry["rolled_back_to"] = best_cp
                entry["rollback_reason"] = rollback_reason
                if loop_rollback_error is not None:
                    entry["rollback_error"] = loop_rollback_error
                iterations.append(entry)
                break
    except Exception as exc:  # noqa: BLE001
        rollback_ok, rollback_error = _rollback(best_cp)
        err_out: dict[str, Any] = {
            "ok": False,
            "master_track": master_track,
            "target": baseline_plan["eq"]["target"],
            "target_lufs": _r(resolved_target_lufs),
            "initial_checkpoint": initial_cp,
            "best_checkpoint": best_cp,
            "best_iteration": best_iteration,
            "rolled_back": rollback_ok,
            "rollback_reason": "exception",
            "error": str(exc),
            "iterations": iterations,
            "last_provenance": last_provenance,
        }
        if rollback_error is not None:
            err_out["rollback_error"] = rollback_error
        return err_out

    result: dict[str, Any] = {
        "ok": loop_rollback_error is None,
        "master_track": master_track,
        "target": baseline_plan["eq"]["target"],
        "target_lufs": _r(resolved_target_lufs),
        "initial_checkpoint": initial_cp,
        "best_checkpoint": best_cp,
        "best_iteration": best_iteration,
        "rolled_back": rolled_back,
        "rollback_reason": rollback_reason,
        "converged": converged,
        "baseline_rms_error_db": round(baseline_rms, 3),
        "final_rms_error_db": round(best_rms, 3),
        "rms_error_reduction_db": round(baseline_rms - best_rms, 3),
        "baseline_true_peak_dbtp": _r(baseline_tp),
        "final_true_peak_dbtp": _r(best_tp),
        "baseline_integrated_lufs": _r(baseline_lufs),
        "final_integrated_lufs": _r(best_lufs),
        "baseline_score": baseline_score,
        "final_score": best_score,
        "iterations": iterations,
        "last_provenance": last_provenance,
    }
    if loop_rollback_error is not None:
        result["rollback_error"] = loop_rollback_error
    return result


__all__ = [
    "BAND_CENTERS",
    "BAND_EDGES",
    "EQ2_BANDS",
    "EQ2_LAYOUT",
    "EQ2_PLUGIN",
    "EQ2_SHAPES",
    "EQ2_WIDTH_MAX_Q",
    "EQ2_WIDTH_MIN_Q",
    "EQ2_WIDTH_SAFE_RANGE",
    "GENRE_PROFILES",
    "LIMITER_PLUGIN",
    "MAX_ANALYSIS_SECONDS",
    "MAX_H",
    "MAX_HZ",
    "MAX_TOTAL_DB",
    "MAX_W",
    "MIN_DIM",
    "MIN_HZ",
    "MIN_SPECTRUM_SECONDS",
    "N_BANDS",
    "PNG_SIGNATURE",
    "PROFILE_NAMES",
    "Q_RANGE",
    "_BG",
    "_BOTTOM",
    "_Canvas",
    "_DISPLAY_NUM",
    "_DROP_WORDS",
    "_FLOOR_DB",
    "_FONT_ROWS",
    "_GRID",
    "_LEFT",
    "_MAGMA",
    "_OCT",
    "_STEP",
    "_TEXT",
    "_analyze_array",
    "_as_spectrum",
    "_atomic_write",
    "_bridge_call",
    "_check_dims",
    "_chunk",
    "_contrast",
    "_db10",
    "_dsp",
    "_energy_score",
    "_eq2_fit",
    "_finish",
    "_finite",
    "_freq_label",
    "_genre_bands",
    "_golden",
    "_initial_bands",
    "_interp_log",
    "_marker_time",
    "_parse_plugin_display",
    "_pick_eq2_limiter_slots",
    "_profiles",
    "_r",
    "_read_audio",
    "_time_label",
    "_time_step",
    "_visuals",
    "_weighted_rms",
    "analyze_sections",
    "apply_eq2_plan_live",
    "band_response_db",
    "band_spectrum",
    "base64",
    "collect_media_candidates",
    "colormap_lut",
    "converge_eq2_master",
    "encode_png",
    "eq2_width_to_q",
    "fit_eq2_bands",
    "fit_eq2_master",
    "limiter_ceiling_plan",
    "log",
    "logging",
    "loudness",
    "math",
    "os",
    "Path",
    "plan_eq2_limiter_iteration",
    "png_dimensions",
    "q_to_eq2_width",
    "q_to_octaves",
    "re",
    "read_eq2_limiter_state_live",
    "render_comparison_png",
    "render_section_comparison_png",
    "render_spectrogram_png",
    "section_bounds",
    "six_band_db",
    "spectral_delta_db",
    "struct",
    "tempfile",
    "uuid4",
    "zlib",
    "Sequence",
    "Callable",
    "Any",
]
