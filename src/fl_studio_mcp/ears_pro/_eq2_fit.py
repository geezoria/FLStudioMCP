"""7-band Fruity Parametric EQ 2 fitter, closed-loop planner, and live bridge application."""

from __future__ import annotations

import math
import os
from pathlib import Path
from typing import Any, Callable, Sequence

from .. import loudness
from ._dsp import spectral_delta_db
from ._profiles import (
    BAND_CENTERS,
    EQ2_LAYOUT,
    EQ2_PLUGIN,
    EQ2_SHAPES,
    EQ2_WIDTH_SAFE_RANGE,
    GENRE_PROFILES,
    LIMITER_PLUGIN,
    MAX_TOTAL_DB,
    N_BANDS,
    Q_RANGE,
    _attr,
    _bridge_call,
    _confirm_fit_slots,
    _finite,
    _genre_bands,
    _golden,
    _parse_plugin_display,
    _pick_eq2_limiter_slots,
    _r,
    _weighted_rms,
    band_response_db,
    eq2_width_to_q,
    limiter_ceiling_plan,
    q_to_eq2_width,
    q_to_octaves,
)


def _initial_bands(current_bands: Sequence[dict[str, Any]] | None, nyquist: float) -> list[dict[str, Any]]:
    width_to_q = _attr("eq2_width_to_q", eq2_width_to_q)
    by_band = {}
    for i, entry in enumerate(current_bands or ()):
        by_band[int(entry.get("band", i + 1))] = entry
    out = []
    for spec in EQ2_LAYOUT:
        given = by_band.get(spec["band"], {})
        freq = spec["freq_hz"]
        if "freq_hz" in given:
            freq = min(0.95 * nyquist, max(20.0, _finite(given["freq_hz"], "freq_hz")))
        lo_q, hi_q = spec["q_range"]
        if "bw_q" in given or "q" in given:
            raw_q = _finite(given.get("bw_q", given.get("q")), "bw_q")
        elif "width_norm" in given and given["width_norm"] is not None:
            raw_q = width_to_q(_finite(given["width_norm"], "width_norm"))
        else:
            raw_q = spec["q"]
        out.append({
            "band": spec["band"], "shape": spec["shape"],
            "freq": freq,
            "gain": _finite(given.get("gain_db", 0.0), "gain_db"),
            "q": min(hi_q, max(lo_q, raw_q)),
        })
    return out


def fit_eq2_bands(current: Any, target: Any = None, *,
                  current_bands: Sequence[dict[str, Any]] | None = None,
                  max_step_db: float = 2.5, max_total_db: float = MAX_TOTAL_DB,
                  tolerance_db: float = 0.7, damping: float = 0.01, sweeps: int = 12,
                  fit_freq: bool = True, fit_q: bool = True) -> dict[str, Any]:
    """Fit 7 Parametric EQ 2 bands so the EQ cancels the smoothed spectral delta.

    ``current``/``target`` are as in :func:`spectral_delta_db`. When ``target`` is
    None, ``current`` must already be a 30-value delta (``mix - target``, dB).
    ``current_bands`` describes the EQ that is already on the mix (``band``
    1–7, ``freq_hz``, ``gain_db``, ``bw_q``); the measured mix includes it.

    Guardrails: each gain moves at most ``±max_step_db`` from its current value
    in one call and stays within ``±max_total_db``; Q stays within 0.5–4.0
    (0.5–1.0 for the shelves); frequencies stay near their home bands. A move
    back into range is mandatory. Subsequent moves lower the damped objective
    without increasing RMS error, so after this initial correction
    ``history_db`` never rises. ``converged`` is true when the predicted RMS error
    is ``<= tolerance_db``.
    """
    delta_fn = _attr("spectral_delta_db", spectral_delta_db)
    resp_fn = _attr("band_response_db", band_response_db)
    q_to_w = _attr("q_to_eq2_width", q_to_eq2_width)
    eq2_plugin = _attr("EQ2_PLUGIN", EQ2_PLUGIN)

    max_step_db = _finite(max_step_db, "max_step_db")
    max_total_db = _finite(max_total_db, "max_total_db")
    if not 0 < max_step_db <= 12:
        raise ValueError("max_step_db must be in (0, 12]")
    if not 0 < max_total_db <= 18:
        raise ValueError("max_total_db must be in (0, 18]")
    rate = 44100.0  # Bare deltas and lists have no sample-rate metadata.
    if target is None:
        delta = [_finite(v, "delta") for v in current]
        if len(delta) != N_BANDS:
            raise ValueError(f"delta must have {N_BANDS} values")
        weights = [1.0] * N_BANDS
        label = "delta"
    else:
        spec = delta_fn(current, target)
        delta, weights, label = spec["delta_db"], spec["weights"], spec["target"]
        if spec["sample_rate"] is not None:
            rate = _finite(spec["sample_rate"], "sample_rate")
            if rate < 4000:
                raise ValueError("sample_rate must be at least 4000 Hz")

    max_freq = 0.95 * (rate / 2.0)
    eff_ranges: list[tuple[float, float] | None] = []
    for spec in EQ2_LAYOUT:
        lo_f, hi_f = spec["freq_range"]
        capped_hi = min(hi_f, max_freq)
        eff_ranges.append((lo_f, capped_hi) if lo_f <= capped_hi else None)

    initial_bands_fn = _attr("_initial_bands", _initial_bands)
    start = initial_bands_fn(current_bands, rate / 2)
    eq0 = [sum(col) for col in zip(*(resp_fn(b["shape"], b["freq"], b["gain"], b["q"])
                                   for b in start))]
    base = [d - e for d, e in zip(delta, eq0)]  # spectrum delta with the EQ removed
    bands = [dict(b) for b in start]
    for b, frange in zip(bands, eff_ranges):
        if frange is not None:
            lo_f, hi_f = frange
            b["freq"] = min(hi_f, max(lo_f, b["freq"]))
    resp = [resp_fn(b["shape"], b["freq"], b["gain"], b["q"]) for b in bands]
    n = len(bands)

    bounds = []
    for b in bands:
        g0 = b["gain"]
        lo, hi = max(-max_total_db, g0 - max_step_db), min(max_total_db, g0 + max_step_db)
        if lo > hi:  # starts outside the total range: move back toward it by one step
            lo = hi = g0 - max_step_db if g0 > 0 else g0 + max_step_db
        bounds.append((lo, hi))

    def total_eq(skip: int, extra: list[float]) -> list[float]:
        return [sum(resp[j][i] for j in range(n) if j != skip) + extra[i] for i in range(N_BANDS)]

    def scores(residual: list[float], gains: list[float]) -> tuple[float, float]:
        err = _weighted_rms(residual, weights)
        return err, err * err + damping * sum(g * g for g in gains) / n

    def evaluate(k: int, freq: float, gain: float, q: float) -> tuple[float, float, list[float]]:
        r = resp_fn(bands[k]["shape"], freq, gain, q)
        other = total_eq(k, [0.0] * N_BANDS)
        residual = [base[i] + other[i] + r[i] for i in range(N_BANDS)]
        gains = [gain if j == k else bands[j]["gain"] for j in range(n)]
        err, obj = scores(residual, gains)
        return err, obj, r

    before = _weighted_rms(delta, weights)
    err, obj = scores([b + sum(col) for b, col in zip(base, zip(*resp))], [b["gain"] for b in bands])
    history = [err]
    for _ in range(max(1, int(sweeps))):
        for k, spec in enumerate(EQ2_LAYOUT):
            frange = eff_ranges[k]
            if frange is None:
                continue
            b = bands[k]

            def try_set(freq: float, gain: float, q: float) -> None:
                nonlocal err, obj
                e2, o2, r = evaluate(k, freq, gain, q)
                if o2 < obj - 1e-12 and e2 <= err + 1e-12:
                    b.update(freq=freq, gain=gain, q=q)
                    resp[k] = r
                    err, obj = e2, o2

            lo, hi = bounds[k]
            try_set(b["freq"], _golden(lambda g: evaluate(k, b["freq"], g, b["q"])[1], lo, hi), b["q"])
            if fit_freq and abs(b["gain"]) > 0.05:
                f_lo, f_hi = frange
                cands = [f_lo] if f_hi <= f_lo else [f_lo * (f_hi / f_lo) ** (i / 10) for i in range(11)]
                best = min(cands, key=lambda f: evaluate(k, f, b["gain"], b["q"])[1])
                try_set(best, b["gain"], b["q"])
            if fit_q and abs(b["gain"]) > 0.05:
                q_lo, q_hi = spec["q_range"]
                cands = [q_lo * (q_hi / q_lo) ** (i / 10) for i in range(11)]
                best = min(cands, key=lambda q: evaluate(k, b["freq"], b["gain"], q)[1])
                try_set(b["freq"], b["gain"], best)
        improvement = history[-1] - err
        history.append(err)
        if improvement < 1e-4:
            break

    # Round to the values a tool will actually send, then re-check bounds.
    rows, edits, width_param_targets = [], [], []
    for b, b0, (lo, hi), frange in zip(bands, start, bounds, eff_ranges):
        before_w = round(q_to_w(b0["q"]), 4)
        if frange is None:
            b.update(gain=round(b0["gain"], 2), freq=round(b0["freq"], 1), q=round(b0["q"], 3))
            target_w = round(q_to_w(b["q"]), 4)
            delta_w = round(target_w - before_w, 4)
            row = {"band": b["band"], "shape": b["shape"], "freq_hz": b["freq"], "gain_db": b["gain"],
                   "bw_q": b["q"], "bandwidth_octaves": round(q_to_octaves(b["q"]), 3),
                   "target_width_norm": target_w, "delta_width_norm": delta_w,
                   "before": {"freq_hz": round(b0["freq"], 1), "gain_db": round(b0["gain"], 2),
                              "bw_q": round(b0["q"], 3), "width_norm": before_w},
                   "delta_db": 0.0, "step_limited": False}
            rows.append(row)
            continue
        gain = min(hi, max(lo, round(b["gain"], 2)))
        lo_f, hi_f = frange
        freq = min(math.floor(hi_f * 10) / 10, max(math.ceil(lo_f * 10) / 10, round(b["freq"], 1)))
        b.update(gain=gain, freq=freq, q=round(b["q"], 3))
        target_w = round(q_to_w(b["q"]), 4)
        delta_w = round(target_w - before_w, 4)
        row = {"band": b["band"], "shape": b["shape"], "freq_hz": b["freq"], "gain_db": gain,
               "bw_q": b["q"], "bandwidth_octaves": round(q_to_octaves(b["q"]), 3),
               "target_width_norm": target_w, "delta_width_norm": delta_w,
               "before": {"freq_hz": round(b0["freq"], 1), "gain_db": round(b0["gain"], 2),
                          "bw_q": round(b0["q"], 3), "width_norm": before_w},
               "delta_db": round(gain - b0["gain"], 2),
               "step_limited": abs(abs(gain - b0["gain"]) - max_step_db) < 0.02}
        rows.append(row)
        if (not lo_f <= b0["freq"] <= hi_f or abs(row["delta_db"]) >= 0.05 or abs(b["freq"] - b0["freq"]) > 0.5
                or abs(b["q"] - b0["q"]) > 0.005):
            edits.append({k: row[k] for k in ("band", "freq_hz", "gain_db", "bw_q", "shape",
                                              "target_width_norm", "delta_width_norm")})
            width_param_targets.append({
                "band": b["band"],
                "param": f"Band {b['band']} width",
                "bw_q": b["q"],
                "target_width_norm": target_w,
                "before_width_norm": before_w,
                "delta_width_norm": delta_w,
                "display": f"{round(target_w * 100)}%",
            })
    eq = [sum(col) for col in zip(*(resp_fn(b["shape"], b["freq"], b["gain"], b["q"]) for b in bands))]
    residual = [x + e for x, e in zip(base, eq)]
    after = _weighted_rms(residual, weights)
    return {
        "plugin": eq2_plugin, "target": label,
        "centers_hz": [round(c, 1) for c in BAND_CENTERS],
        "delta_db": [round(d, 2) for d in delta],
        "predicted_residual_db": [round(v, 2) for v in residual],
        "eq_curve_db": [round(v, 2) for v in eq],
        "bands": rows, "edits": edits, "width_param_targets": width_param_targets,
        "rms_error_before_db": round(before, 3), "rms_error_after_db": round(after, 3),
        "history_db": [round(h, 4) for h in history],
        "converged": after <= tolerance_db,
        "step_limited": any(r["step_limited"] for r in rows),
        "guardrails": {"max_step_db": max_step_db, "max_total_db": max_total_db,
                       "q_range": list(Q_RANGE), "width_safe_range": list(EQ2_WIDTH_SAFE_RANGE),
                       "tolerance_db": tolerance_db},
    }


def _limiter_gain_drive_plan(
    integrated_lufs: float | None,
    target_lufs: float,
    sample_peak_dbfs: float | None,
    ceiling_db: float,
    *,
    current_gain_db: float | None = None,
    max_step_db: float = 2.5,
) -> dict[str, Any]:
    """Compute bounded Fruity Limiter `Gain` (input drive) to converge integrated LUFS safely."""
    cur_gain = 0.0 if current_gain_db is None else _finite(current_gain_db, "current_limiter_gain_db")
    if integrated_lufs is None or not math.isfinite(float(integrated_lufs)):
        return {
            "gain_db": round(cur_gain, 2), "current_gain_db": round(cur_gain, 2),
            "gain_change_db": 0.0, "gain_param": "Gain",
            "predicted_gain_reduction_db": 0.0, "predicted_lufs": None,
            "loudness_ok": True, "gain_reason": "Audio is silent; leave Fruity Limiter Gain unchanged.",
        }
    lufs, gap_lu = float(integrated_lufs), float(target_lufs) - float(integrated_lufs)
    sp = (float(sample_peak_dbfs) if sample_peak_dbfs is not None and math.isfinite(float(sample_peak_dbfs))
          else float(ceiling_db))
    linear_headroom_db = max(0.0, float(ceiling_db) - sp)
    if abs(gap_lu) < 0.5:
        step_db = 0.0
        reason = f"Integrated loudness ({lufs:+.1f} LUFS) is already within 0.5 LU of target ({target_lufs:+.1f} LUFS)."
    elif gap_lu > 0.0:
        # Use available clean headroom freely plus up to max_step_db of limiting gain reduction per step.
        step_db = min(gap_lu, min(12.0, linear_headroom_db + max(float(max_step_db), 2.5)))
        reason = (f"Mix is {gap_lu:.1f} LU quieter than target ({lufs:+.1f} vs {target_lufs:+.1f} LUFS): "
                  f"drive Fruity Limiter Gain by {step_db:+.2f} dB into the {ceiling_db:+.2f} dB ceiling.")
    else:
        step_db = max(gap_lu, -max(float(max_step_db), 4.0))
        reason = (f"Mix is {abs(gap_lu):.1f} LU louder than target ({lufs:+.1f} vs {target_lufs:+.1f} LUFS): "
                  f"reduce Fruity Limiter Gain by {step_db:+.2f} dB.")
    new_gain = round(max(-12.0, min(12.0, cur_gain + step_db)), 2)
    gain_change = round(new_gain - cur_gain, 2)
    predicted_gr = round(max(0.0, (sp + gain_change) - float(ceiling_db)), 2)
    predicted_lufs = round(lufs + gain_change - 0.35 * predicted_gr, 2)
    return {
        "gain_db": new_gain, "current_gain_db": round(cur_gain, 2),
        "gain_change_db": gain_change, "gain_param": "Gain",
        "predicted_gain_reduction_db": predicted_gr, "predicted_lufs": predicted_lufs,
        "loudness_ok": abs(gap_lu) <= 1.0, "gain_reason": reason,
    }


def plan_eq2_limiter_iteration(current_wav: str | os.PathLike, target_wav_or_genre: Any, *,
                               max_step_db: float = 2.5, ceiling_dbtp: float = -1.0,
                               owned_eq_tag: str = "fLMCP EQ2", owned_limiter_tag: str = "fLMCP Limiter",
                               current_bands: Sequence[dict[str, Any]] | None = None,
                               current_limiter_ceiling_db: float | None = None,
                               current_limiter_gain_db: float | None = None,
                               target_lufs: float | None = None, tolerance_db: float = 0.7,
                               margin_db: float = 0.1, report_fn=None) -> dict[str, Any]:
    """One closed-loop step: 7-band EQ 2 edits plus Fruity Limiter ceiling and input Gain drive.

    Apply ``eq.edits`` to the EQ 2 instance named ``owned_eq_tag`` and
    ``limiter.ceiling_db`` / ``limiter.gain_db`` to the limiter named ``owned_limiter_tag``
    (EQ before the limiter), re-render, and call again until ``converged``. When
    ``target_wav_or_genre`` is a reference WAV file and ``target_lufs`` is omitted,
    automatically inherits the reference file's measured BS.1770 ``integrated_lufs``.
    """
    fit_fn = _attr("fit_eq2_bands", fit_eq2_bands)
    genre_fn = _attr("_genre_bands", _genre_bands)
    profiles = _attr("GENRE_PROFILES", GENRE_PROFILES)
    loud_mod = _attr("loudness", loudness)
    lim_plan_fn = _attr("limiter_ceiling_plan", limiter_ceiling_plan)
    eq2_plugin = _attr("EQ2_PLUGIN", EQ2_PLUGIN)
    lim_plugin = _attr("LIMITER_PLUGIN", LIMITER_PLUGIN)

    ceiling_dbtp = _finite(ceiling_dbtp, "ceiling_dbtp")
    if not -6.0 <= ceiling_dbtp <= 0.0:
        raise ValueError("ceiling_dbtp must be between -6.0 and 0.0")
    if target_lufs is not None:
        target_lufs = _finite(target_lufs, "target_lufs")
        if not -30.0 <= target_lufs <= -3.0:
            raise ValueError("target_lufs must be between -30.0 and -3.0")
    if not Path(current_wav).is_file():
        raise ValueError(f"current_wav not found: {current_wav}")
    fit = fit_fn(current_wav, target_wav_or_genre, current_bands=current_bands,
                 max_step_db=max_step_db, tolerance_db=tolerance_db)
    genre = genre_fn(target_wav_or_genre) if isinstance(target_wav_or_genre, str) else None
    target_lufs_source = "explicit"
    if target_lufs is None:
        if genre:
            target_lufs = float(profiles[target_wav_or_genre.strip().lower()]["integrated_lufs"])
            target_lufs_source = "genre_profile"
        elif isinstance(target_wav_or_genre, (str, os.PathLike)) and Path(target_wav_or_genre).is_file():
            try:
                ref_meas = loud_mod.measure(str(target_wav_or_genre))
                ref_lufs = ref_meas.get("integrated_lufs") if isinstance(ref_meas, dict) else None
                if isinstance(ref_lufs, (int, float)) and not isinstance(ref_lufs, bool) and math.isfinite(float(ref_lufs)):
                    target_lufs = round(float(ref_lufs), 2)
                    target_lufs_source = "reference_wav"
                else:
                    target_lufs = -14.0
                    target_lufs_source = "default_fallback"
            except Exception:
                target_lufs = -14.0
                target_lufs_source = "default_fallback"
        elif (
            isinstance(target_wav_or_genre, dict)
            and isinstance(target_wav_or_genre.get("integrated_lufs"), (int, float))
            and not isinstance(target_wav_or_genre.get("integrated_lufs"), bool)
            and math.isfinite(float(target_wav_or_genre["integrated_lufs"]))
        ):
            target_lufs = round(float(target_wav_or_genre["integrated_lufs"]), 2)
            target_lufs_source = "target_dict"
        else:
            target_lufs = -14.0
            target_lufs_source = "default_fallback"

    rep = (report_fn or loud_mod.report)(str(current_wav), target_lufs)
    lim = lim_plan_fn(rep.get("true_peak_dbtp"), rep.get("sample_peak_dbfs"),
                      ceiling_dbtp=ceiling_dbtp, current_ceiling_db=current_limiter_ceiling_db,
                      max_step_db=max_step_db, margin_db=margin_db)
    lufs = rep.get("integrated_lufs")
    gain_plan = _limiter_gain_drive_plan(
        lufs,
        target_lufs,
        rep.get("sample_peak_dbfs"),
        lim["ceiling_db"],
        current_gain_db=current_limiter_gain_db,
        max_step_db=max_step_db,
    )
    lim_combined = {**lim, **gain_plan}
    converged = (
        fit["converged"]
        and lim["true_peak_ok"]
        and abs(lim["change_db"]) < 0.05
        and abs(gain_plan["gain_change_db"]) < 0.25
    )
    steps = []
    if fit["edits"]:
        steps.append(f"Apply {len(fit['edits'])} band edit(s) to '{owned_eq_tag}'.")
    if abs(lim["change_db"]) >= 0.05:
        steps.append(f"Set '{owned_limiter_tag}' ceiling to {lim['ceiling_db']:+.2f} dB.")
    if abs(gain_plan["gain_change_db"]) >= 0.05:
        steps.append(f"Set '{owned_limiter_tag}' Gain (input drive) to {gain_plan['gain_db']:+.2f} dB.")
    steps.append("Converged: stop iterating." if converged else "Re-render and plan again.")
    return {
        "eq": {"plugin": eq2_plugin, "owned_tag": owned_eq_tag, "edits": fit["edits"],
               "bands": fit["bands"], "width_param_targets": fit["width_param_targets"],
               "rms_error_before_db": fit["rms_error_before_db"],
               "rms_error_after_db": fit["rms_error_after_db"], "history_db": fit["history_db"],
               "converged": fit["converged"], "step_limited": fit["step_limited"],
               "delta_db": fit["delta_db"], "centers_hz": fit["centers_hz"], "target": fit["target"]},
        "limiter": {"plugin": lim_plugin, "owned_tag": owned_limiter_tag, **lim_combined},
        "loudness": {"integrated_lufs": _r(lufs), "target_lufs": target_lufs,
                     "target_lufs_source": target_lufs_source,
                     "gap_lu": _r(target_lufs - lufs) if lufs is not None else None,
                     "true_peak_dbtp": _r(rep.get("true_peak_dbtp")),
                     "sample_peak_dbfs": _r(rep.get("sample_peak_dbfs")), "flags": rep.get("flags", [])},
        "converged": converged, "next_steps": steps,
        "guardrails": {**fit["guardrails"], "ceiling_dbtp": ceiling_dbtp, "margin_db": margin_db},
    }


def apply_eq2_plan_live(
    bridge: Any,
    plan: dict[str, Any],
    *,
    track: int = 0,
    eq_slot: int | None = None,
    limiter_slot: int | None = None,
    apply_width: bool = True,
    apply_limiter: bool = True,
    auto_load_plugins: bool = False,
    load_effect: Callable[[int, str], dict[str, Any]] | None = None,
    width_range: tuple[float, float] = EQ2_WIDTH_SAFE_RANGE,
    width_readback_tol: float = 0.03,
    save_undo: bool = True,
    expected_slots: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Apply a Parametric EQ 2 + Limiter plan live, setting shape, freq, level, calibrated width, and Limiter Gain."""
    eq2_plugin = _attr("EQ2_PLUGIN", EQ2_PLUGIN)
    lim_plugin = _attr("LIMITER_PLUGIN", LIMITER_PLUGIN)
    pick_slots = _attr("_pick_eq2_limiter_slots", _pick_eq2_limiter_slots)
    bridge_call = _attr("_bridge_call", _bridge_call)
    q_to_w = _attr("q_to_eq2_width", q_to_eq2_width)
    w_to_q = _attr("eq2_width_to_q", eq2_width_to_q)

    if isinstance(track, bool) or not isinstance(track, int) or track < 0:
        raise ValueError("track must be a mixer track index >= 0")
    w_lo, w_hi = _finite(width_range[0], "width_range[0]"), _finite(width_range[1], "width_range[1]")
    if not 0.0 <= w_lo < w_hi <= 1.0:
        raise ValueError("width_range must satisfy 0.0 <= lo < hi <= 1.0")
    tol = _finite(width_readback_tol, "width_readback_tol")
    if tol <= 0:
        raise ValueError("width_readback_tol must be > 0")

    eq_section = plan["eq"] if isinstance(plan.get("eq"), dict) else plan
    limiter_section = plan.get("limiter") if isinstance(plan.get("limiter"), dict) else None
    eq_edits = list(eq_section.get("edits") or [])
    want_limiter = bool(
        apply_limiter and limiter_section is not None
        and limiter_section.get("ceiling_db") is not None
        and limiter_section.get("intersample_overshoot_db") is not None
    )

    eq_slots: list[int] = []
    limiter_slots: list[int] = []
    if expected_slots is not None and (eq_slot is not None or limiter_slot is not None):
        raise ValueError("Measured slot selection cannot be combined with explicit slots")
    if eq_slot is None or (want_limiter and limiter_slot is None):
        picked = _confirm_fit_slots(pick_slots, bridge, track, expected_slots)
        eq_slot = picked["eq_slot"] if eq_slot is None else eq_slot
        limiter_slot = picked["limiter_slot"] if limiter_slot is None else limiter_slot
        eq_slots, limiter_slots = picked["eq_slots"], picked["limiter_slots"]

    missing = ([eq2_plugin] if (eq_edits and eq_slot is None) else []) + (
        [lim_plugin] if (want_limiter and limiter_slot is None) else []
    )
    if missing and (not auto_load_plugins or load_effect is None):
        return {
            "ok": False, "applied": False, "master_track": track, "applied_edits": [], "width_applied": False,
            "error": f"{' and '.join(missing)} not found on mixer track {track}",
            "hint": "Load the plugin(s) (EQ before Limiter) or pass auto_load_plugins=True with load_effect.",
        }

    def _order_error(eq_at: int, lim_at: int) -> dict[str, Any]:
        return {
            "ok": False, "applied": False, "master_track": track, "applied_edits": [], "width_applied": False,
            "targets": {"eq": {"plugin": eq2_plugin, "slot": eq_at}, "limiter": {"plugin": lim_plugin, "slot": lim_at}},
            "error": (f"{eq2_plugin} (slot {eq_at}) sits after {lim_plugin} (slot {lim_at}) on mixer track {track}; "
                      "EQ edits there would bypass the ceiling, so nothing was written"),
            "hint": f"Move {eq2_plugin} before {lim_plugin} in FL's mixer, then call again.",
        }

    if eq_edits and not missing and eq_slot is not None and limiter_slot is not None and eq_slot > limiter_slot:
        return _order_error(eq_slot, limiter_slot)

    loaded: list[str] = []
    if save_undo:
        bridge_call(bridge, "project.saveUndo", name="fLMCP EQ2 master fit")

    for plugin in missing:
        assert load_effect is not None
        got = load_effect(track, plugin)
        new = got.get("loaded") or []
        if not got.get("ok") or len(new) != 1:
            return {
                "ok": False, "applied": bool(loaded), "master_track": track, "applied_edits": [],
                "width_applied": False, "loaded": loaded, "load": got,
                "error": f"Could not load {plugin} on mixer track {track}",
            }
        loaded.append(plugin)
        if plugin == eq2_plugin:
            eq_slot = int(new[0]["slot"])
        else:
            limiter_slot = int(new[0]["slot"])

    if eq_edits and eq_slot is not None and limiter_slot is not None and eq_slot > limiter_slot:
        fail = _order_error(eq_slot, limiter_slot)
        fail.update(applied=bool(loaded), loaded=loaded)
        return fail

    warnings: list[str] = []
    if len(eq_slots) > 1 or len(limiter_slots) > 1:
        warnings.append(
            f"Several instances found (EQ 2 slots {eq_slots}, limiter slots {limiter_slots}): "
            f"edited EQ slot {eq_slot} and limiter slot {limiter_slot}."
        )

    def _find_unique(loc: dict[str, Any], param_name: str) -> int | None:
        found = bridge_call(bridge, "plugins.findParam", **loc, name_contains=param_name)
        matches = [m for m in (found.get("matches") or [])
                   if str(m.get("name", "")).casefold() == param_name.casefold()]
        return int(matches[0]["idx"]) if len(matches) == 1 else None

    def _write_display_param(plugin: str, slot: int, param_name: str, target_text: str, band: int | None) -> dict[str, Any]:
        loc = {"index": track, "slot": slot, "location": "mixer"}
        row: dict[str, Any] = {"plugin": plugin, "slot": slot, "param": param_name, "target": target_text}
        if band is not None:
            row["band"] = band
        try:
            pid = _find_unique(loc, param_name)
            if pid is None:
                row.update(verified=False, error="No unique parameter with this name")
                return row
            written = bridge_call(bridge, "plugins.setParamValue", **loc, param=pid, target=target_text)
            if written.get("ok") is False:
                row.update(verified=False, error=str(written.get("error") or "setParamValue failed"))
                return row
            actual = bridge_call(bridge, "plugins.getParam", **loc, param=pid, target=target_text)
            row.update(verified=actual.get("verified") is True,
                       value_string=actual.get("value_string", written.get("value_string")))
            if written.get("clamped"):
                row["clamped"] = True
        except Exception as exc:  # noqa: BLE001
            row.update(verified=False, error=str(exc))
        return row

    def _write_norm_param(
        plugin: str, slot: int, param_name: str, value: float, display: str, band: int | None,
        *, numeric_verify: bool = False, clamped: bool = False, extra: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        loc = {"index": track, "slot": slot, "location": "mixer"}
        row: dict[str, Any] = {"plugin": plugin, "slot": slot, "param": param_name,
                               "target": display, "value": round(float(value), 4)}
        if band is not None:
            row["band"] = band
        if clamped:
            row["clamped"] = True
        if extra:
            row.update(extra)
        try:
            pid = _find_unique(loc, param_name)
            if pid is None:
                row.update(verified=False, error="No unique parameter with this name")
                return row
            written = bridge_call(bridge, "plugins.setParam", **loc, param=pid, value=float(value))
            if written.get("ok") is False:
                row.update(verified=False, error=str(written.get("error") or "setParam failed"))
                return row
            actual = bridge_call(bridge, "plugins.getParam", **loc, param=pid)
            rb_str, rb_val = actual.get("value_string", written.get("value_string")), actual.get("value")
            if numeric_verify:
                verified = False
                if isinstance(rb_val, (int, float)) and not isinstance(rb_val, bool) and math.isfinite(rb_val):
                    row["readback_value"] = round(float(rb_val), 4)
                    row["readback_q"] = round(w_to_q(float(rb_val)), 3)
                    verified = abs(float(rb_val) - float(value)) <= tol
                if not verified:
                    pct = _parse_plugin_display(rb_str, "%")
                    if pct is not None:
                        pct_norm = pct / 100.0
                        row.setdefault("readback_value", round(pct_norm, 4))
                        row.setdefault("readback_q", round(w_to_q(pct_norm), 3))
                        verified = abs(pct_norm - float(value)) <= tol
            else:
                verified = str(rb_str or "").casefold() == display.casefold()
            row.update(verified=verified, value_string=rb_str)
        except Exception as exc:  # noqa: BLE001
            row.update(verified=False, error=str(exc))
        return row

    applied_edits: list[dict[str, Any]] = []
    width_writes = 0
    for edit in eq_edits:
        assert eq_slot is not None
        band = int(edit["band"])
        shape = EQ2_SHAPES.get(str(edit.get("shape")))
        if shape:
            applied_edits.append(_write_norm_param(eq2_plugin, eq_slot, f"Band {band} type", shape[0], shape[1], band))
        applied_edits.append(_write_display_param(eq2_plugin, eq_slot, f"Band {band} freq", f"{float(edit['freq_hz']):g} Hz", band))
        applied_edits.append(_write_display_param(eq2_plugin, eq_slot, f"Band {band} level", f"{float(edit['gain_db']):g} dB", band))
        if apply_width:
            raw_w = (_finite(edit["target_width_norm"], "target_width_norm")
                     if edit.get("target_width_norm") is not None else q_to_w(float(edit.get("bw_q", 1.0))))
            clamped_w = min(w_hi, max(w_lo, raw_w))
            applied_edits.append(_write_norm_param(
                eq2_plugin, eq_slot, f"Band {band} width", clamped_w, f"{round(clamped_w * 100)}%", band,
                numeric_verify=True, clamped=abs(clamped_w - raw_w) > 1e-9, extra={"bw_q": round(w_to_q(clamped_w), 3)},
            ))
            width_writes += 1

    if want_limiter and limiter_slot is not None and limiter_section is not None:
        applied_edits.append(_write_display_param(
            lim_plugin, limiter_slot, "Limiter ceiling", f"{float(limiter_section['ceiling_db']):g} dB", None,
        ))
        raw_gain = limiter_section.get("gain_db")
        raw_gain_change = limiter_section.get("gain_change_db", raw_gain)
        if (isinstance(raw_gain, (int, float)) and not isinstance(raw_gain, bool) and math.isfinite(float(raw_gain))
                and isinstance(raw_gain_change, (int, float)) and not isinstance(raw_gain_change, bool)
                and abs(float(raw_gain_change)) >= 0.05):
            lim_loc = {"index": track, "slot": limiter_slot, "location": "mixer"}
            gain_param = str(limiter_section.get("gain_param") or "Gain")
            if _find_unique(lim_loc, gain_param) is None:
                for fb in ("Gain", "Limiter gain"):
                    if fb != gain_param and _find_unique(lim_loc, fb) is not None:
                        gain_param = fb
                        break
            applied_edits.append(_write_display_param(lim_plugin, limiter_slot, gain_param, f"{float(raw_gain):g} dB", None))

    failed = [row for row in applied_edits if not row.get("verified")]
    out: dict[str, Any] = {
        "ok": not failed,
        "applied": any(row.get("verified") for row in applied_edits) or bool(loaded),
        "master_track": track,
        "targets": {
            "eq": {"plugin": eq2_plugin, "slot": eq_slot, "loaded": eq2_plugin in loaded},
            "limiter": {"plugin": lim_plugin, "slot": limiter_slot, "loaded": lim_plugin in loaded},
        },
        "applied_edits": applied_edits,
        "width_applied": width_writes > 0,
    }
    if failed:
        out["error"] = f"{len(failed)} of {len(applied_edits)} parameter writes were not verified"
    if warnings:
        out["warnings"] = warnings
    return out
