"""Constants, genre profiles, Q-width calibration, limiter ceiling plan, and live EQ2 readback."""

from __future__ import annotations

import logging
import math
import re
import sys
from typing import Any, Sequence

from ..mix_converge import GENRE_PROFILES

log = logging.getLogger("fl_studio_mcp.ears_pro")

PROFILE_NAMES: tuple[str, ...] = tuple(sorted(GENRE_PROFILES))

# ---------------------------------------------------------------------------
# 1/3-octave analysis grid
# ---------------------------------------------------------------------------

N_BANDS = 30
MIN_HZ = 25.0
MAX_HZ = 18000.0
_STEP = (MAX_HZ / MIN_HZ) ** (1.0 / (N_BANDS - 1))  # about 1/3 octave
BAND_CENTERS: tuple[float, ...] = tuple(MIN_HZ * _STEP ** i for i in range(N_BANDS))
BAND_EDGES: tuple[tuple[float, float], ...] = tuple(
    (c / math.sqrt(_STEP), c * math.sqrt(_STEP)) for c in BAND_CENTERS)

_FLOOR_DB = -150.0

# FL Studio Fruity Parametric EQ 2 layout used by the fitter.
_OCT = 0.45  # how far a bell may move from its home frequency, in octaves
EQ2_LAYOUT: tuple[dict[str, Any], ...] = (
    {"band": 1, "shape": "low_shelf", "freq_hz": 60.0, "freq_range": (45.0, 80.0),
     "q": 0.707, "q_range": (0.5, 1.0)},
    *({"band": b, "shape": "peaking", "freq_hz": f, "freq_range": (f * 2 ** -_OCT, f * 2 ** _OCT),
       "q": 1.0, "q_range": (0.5, 4.0)}
      for b, f in ((2, 120.0), (3, 320.0), (4, 900.0), (5, 2800.0), (6, 6500.0))),
    {"band": 7, "shape": "high_shelf", "freq_hz": 12000.0, "freq_range": (10000.0, 14000.0),
     "q": 0.707, "q_range": (0.5, 1.0)},
)
EQ2_BANDS: tuple[dict[str, Any], ...] = EQ2_LAYOUT
EQ2_PLUGIN = "Fruity Parametric EQ 2"
LIMITER_PLUGIN = "Fruity Limiter"
MAX_TOTAL_DB = 6.0
# Shortest clip `band_spectrum` measures: a blip gives a meaningless 1/3-octave spectrum.
MIN_SPECTRUM_SECONDS = 0.25
MAX_ANALYSIS_SECONDS = 1200.0
Q_RANGE = (0.5, 4.0)

# Calibrated Fruity Parametric EQ 2 `Band N width` (0..1) <-> RBJ Q-factor mapping.
# In PEQ2, smaller normalized width is narrower (higher Q), 0.5 centers at Q = 1.0,
# and each 0.125 step corresponds to 1 octave of Q across Q in [0.0625, 16.0].
# Mastering guardrails (Q in [0.5, 4.0]) sit cleanly in norm [0.25, 0.625].
EQ2_WIDTH_MIN_Q = 0.0625
EQ2_WIDTH_MAX_Q = 16.0
EQ2_WIDTH_SAFE_RANGE: tuple[float, float] = (0.15, 0.85)
EQ2_SHAPES: dict[str, tuple[float, str]] = {
    "low_shelf": (5 / 7, "Low shelf"),
    "peaking": (6 / 7, "Peaking"),
    "high_shelf": (1.0, "High shelf"),
}

_DROP_WORDS = ("drop", "chorus", "hook", "climax")
_DISPLAY_NUM = re.compile(r"([-+]?\d+(?:[.,]\d+)?)\s*(k)?\s*(hz|db|%)\b", re.IGNORECASE)


def _pkg() -> Any:
    """Return the parent ``fl_studio_mcp.ears_pro`` package module if loaded."""
    return sys.modules.get("fl_studio_mcp.ears_pro")


def _attr(name: str, default: Any) -> Any:
    """Resolve a possibly monkeypatched attribute on the ``ears_pro`` package facade."""
    pkg = _pkg()
    return getattr(pkg, name, default) if pkg is not None else default


# ---------------------------------------------------------------------------
# Pure numeric, profile, filter response, and Q-width helpers
# ---------------------------------------------------------------------------


def _db10(power: float) -> float:
    return 10.0 * math.log10(power) if power > 0 else _FLOOR_DB


def _finite(value: Any, name: str) -> float:
    try:
        out = float(value)
    except (TypeError, ValueError):
        raise ValueError(f"{name} must be a number") from None
    if not math.isfinite(out):
        raise ValueError(f"{name} must be finite")
    return out


def _r(value: float | None, digits: int = 2) -> float | None:
    if value is None or not math.isfinite(value):
        return None
    return round(float(value), digits)


def _interp_log(points: list[tuple[float, float]], freq: float) -> float:
    """Piecewise-linear interpolation in log-frequency with flat ends."""
    points = sorted(points)
    if freq <= points[0][0]:
        return points[0][1]
    if freq >= points[-1][0]:
        return points[-1][1]
    for (f0, v0), (f1, v1) in zip(points, points[1:]):
        if f0 <= freq <= f1:
            t = math.log(freq / f0) / math.log(f1 / f0)
            return v0 + t * (v1 - v0)
    return points[-1][1]  # pragma: no cover


def _genre_bands(target: Any) -> tuple[str, dict[str, float]] | None:
    profiles = _attr("GENRE_PROFILES", GENRE_PROFILES)
    if isinstance(target, str):
        key = target.strip().lower()
        if key in profiles:
            return f"profile:{key}", dict(profiles[key]["bands_relative_db"])
        return None
    bands = getattr(target, "bands_relative_db", None)
    if bands is None and isinstance(target, dict):
        bands = target.get("bands_relative_db")
    if isinstance(bands, dict) and bands:
        label = getattr(target, "label", None) or (target.get("label") if isinstance(target, dict) else None)
        return str(label or "custom_bands"), {k: _finite(v, k) for k, v in bands.items()}
    return None


def band_response_db(shape: str, freq_hz: float, gain_db: float, q: float,
                     freqs: Sequence[float] = BAND_CENTERS) -> list[float]:
    """Magnitude (dB) of an analog RBJ peaking/shelf filter at ``freqs``."""
    if abs(gain_db) < 1e-9:
        return [0.0] * len(freqs)
    a = 10 ** (gain_db / 40)
    sa = math.sqrt(a)
    out = []
    for f in freqs:
        s = 1j * f / freq_hz
        if shape == "peaking":
            h = (s * s + s * a / q + 1) / (s * s + s / (a * q) + 1)
        elif shape == "low_shelf":
            h = a * (s * s + sa / q * s + a) / (a * s * s + sa / q * s + 1)
        elif shape == "high_shelf":
            h = a * (a * s * s + sa / q * s + 1) / (s * s + sa / q * s + a)
        else:
            raise ValueError(f"Unknown band shape {shape!r}")
        out.append(20 * math.log10(max(abs(h), 1e-12)))
    return out


def q_to_octaves(q: float) -> float:
    """Bandwidth in octaves of a bell with quality ``q``."""
    return 2 / math.log(2) * math.asinh(1 / (2 * q))


def q_to_eq2_width(q: float) -> float:
    """Convert RBJ Q-factor to Fruity Parametric EQ 2 normalized ``Band N width`` (0.0..1.0).

    Higher Q (narrower bell/steeper shelf) maps to smaller normalized width:
    ``Q = 16.0 -> 0.0``, ``Q = 4.0 -> 0.25``, ``Q = 1.0 -> 0.5``,
    ``Q = 0.7071 -> 0.5625``, ``Q = 0.5 -> 0.625``, ``Q = 0.0625 -> 1.0``.
    Exact analytical inverse of :func:`eq2_width_to_q` on ``[0.0625, 16.0]``.
    """
    qv = _finite(q, "q")
    if qv <= 0.0:
        raise ValueError("q must be > 0")
    clamped_q = min(EQ2_WIDTH_MAX_Q, max(EQ2_WIDTH_MIN_Q, qv))
    return min(1.0, max(0.0, 0.5 - math.log2(clamped_q) / 8.0))


def eq2_width_to_q(norm: float) -> float:
    """Convert Fruity Parametric EQ 2 normalized ``Band N width`` (0.0..1.0) to RBJ Q-factor.

    Clamps ``norm`` to ``[0.0, 1.0]`` and returns ``2 ** (8 * (0.5 - norm))`` in
    ``[0.0625, 16.0]``. Exact inverse of :func:`q_to_eq2_width`.
    """
    nv = _finite(norm, "norm")
    clamped = min(1.0, max(0.0, nv))
    return 2.0 ** (8.0 * (0.5 - clamped))


def _weighted_rms(values: Sequence[float], weights: Sequence[float]) -> float:
    """Level-independent RMS: weighted RMS of ``values`` after removing their weighted mean."""
    total = sum(weights)
    mean = sum(v * w for v, w in zip(values, weights)) / total
    return math.sqrt(sum(w * (v - mean) ** 2 for v, w in zip(values, weights)) / total)


def _golden(fn, lo: float, hi: float, iters: int = 28) -> float:
    if hi - lo < 1e-6:
        return lo
    g = (math.sqrt(5) - 1) / 2
    a, b = lo, hi
    c, d = b - g * (b - a), a + g * (b - a)
    fc, fd = fn(c), fn(d)
    for _ in range(iters):
        if fc < fd:
            b, d, fd = d, c, fc
            c = b - g * (b - a)
            fc = fn(c)
        else:
            a, c, fc = c, d, fd
            d = a + g * (b - a)
            fd = fn(d)
    return (a + b) / 2


# ---------------------------------------------------------------------------
# Limiter ceiling from true peak
# ---------------------------------------------------------------------------


def limiter_ceiling_plan(true_peak_dbtp: float | None, sample_peak_dbfs: float | None, *,
                         ceiling_dbtp: float = -1.0, current_ceiling_db: float | None = None,
                         max_step_db: float = 2.5, margin_db: float = 0.1) -> dict[str, Any]:
    """Fruity Limiter sample-peak ceiling (dBFS) that keeps true peak <= ``ceiling_dbtp``.

    The limiter caps sample peaks, so the ceiling sits below the true-peak target
    by the measured inter-sample overshoot (``true peak - sample peak``) plus
    ``margin_db``. Lowering happens at once; raising is limited to
    ``max_step_db`` per iteration and never happens while the true peak is
    over ``ceiling_dbtp``. Fruity Limiter's default ceiling is 0 dB.
    """
    ceiling_dbtp = _finite(ceiling_dbtp, "ceiling_dbtp")
    if not -6.0 <= ceiling_dbtp <= 0.0:
        raise ValueError("ceiling_dbtp must be between -6.0 and 0.0")
    cur = 0.0 if current_ceiling_db is None else _finite(current_ceiling_db, "current_ceiling_db")
    if true_peak_dbtp is None or sample_peak_dbfs is None:
        return {"ceiling_db": round(cur, 2), "current_ceiling_db": round(cur, 2), "change_db": 0.0,
                "intersample_overshoot_db": None, "predicted_true_peak_max_dbtp": None,
                "true_peak_ok": True, "reason": "Audio is silent; leave the limiter as it is."}
    tp, sp = float(true_peak_dbtp), float(sample_peak_dbfs)
    overshoot = max(0.0, tp - sp)
    required = max(-12.0, min(0.0, ceiling_dbtp - overshoot - margin_db))
    if required < cur:
        new = required
        reason = (f"True peak {tp:+.2f} dBTP with {overshoot:.2f} dB inter-sample overshoot: "
                  f"lower the ceiling to keep true peak <= {ceiling_dbtp:+.1f} dBTP.")
    elif tp > ceiling_dbtp:
        # The limiter isn't what sets the peak (it may be bypassed or upstream clips).
        # `required >= cur` here: raising the ceiling would only let more through, so hold it.
        new = cur
        reason = ("True peak exceeds the ceiling although the limiter ceiling is already low: "
                  "holding the ceiling; check the chain order (EQ before the limiter, limiter enabled, "
                  "no clipping after it).")
    else:
        new = min(required, cur + max_step_db)
        reason = ("Ceiling has headroom to rise within the true-peak limit." if new > cur + 0.05
                  else "Ceiling already keeps true peak within the limit.")
    new = round(new, 2)
    return {"ceiling_db": new, "ceiling_linear": round(10 ** (new / 20), 4),
            "current_ceiling_db": round(cur, 2), "change_db": round(new - cur, 2),
            "true_peak_before_dbtp": round(tp, 2), "sample_peak_before_dbfs": round(sp, 2),
            "intersample_overshoot_db": round(overshoot, 2),
            "predicted_true_peak_max_dbtp": round(new + overshoot, 2),
            "true_peak_ok": tp <= ceiling_dbtp, "ceiling_dbtp": ceiling_dbtp, "reason": reason}


# ---------------------------------------------------------------------------
# Live bridge readback helpers
# ---------------------------------------------------------------------------


def _bridge_call(bridge: Any, action: str, **params: Any) -> dict[str, Any]:
    if hasattr(bridge, "call") and callable(bridge.call):
        return bridge.call(action, **params)
    if callable(bridge):
        return bridge(action, **params)
    raise TypeError("bridge must provide a `.call(action, **params)` method or be callable")


def _parse_plugin_display(text: Any, unit: str) -> float | None:
    if not isinstance(text, str):
        return None
    m = _DISPLAY_NUM.search(text)
    if not m or m.group(3).lower() != unit.lower():
        return None
    val = float(m.group(1).replace(",", "."))
    if m.group(2):
        val *= 1000.0
    return val if math.isfinite(val) else None


def _pick_eq2_limiter_slots(bridge: Any, track: int) -> dict[str, Any]:
    eq2_plugin = _attr("EQ2_PLUGIN", EQ2_PLUGIN)
    lim_plugin = _attr("LIMITER_PLUGIN", LIMITER_PLUGIN)
    rack = _eq2_read(bridge, "mixer.fxSlots", track=track, strict=True)
    slots = rack.get("slots")
    if not isinstance(slots, list) or rack.get("slot_count", len(slots)) != len(slots):
        raise ValueError("Incomplete FX slot list. Check the mixer before fitting the EQ.")
    if any(s.get("valid") not in (0, 1) or (s["valid"] and not str(s.get("name") or "").strip())
           for s in slots):
        raise ValueError("Unknown FX slot occupancy or missing effect name. Check the mixer.")

    def named(plugin: str) -> list[int]:
        return [int(s["slot"]) for s in slots
                if s.get("valid") and str(s.get("name") or "").casefold() == plugin.casefold()]

    limiter_slots = named(lim_plugin)
    limiter_slot = limiter_slots[-1] if limiter_slots else None
    eq_slots = named(eq2_plugin)
    eq_before = [slot for slot in eq_slots if limiter_slot is None or slot < limiter_slot]
    eq_slot = (eq_before or eq_slots)[-1] if eq_slots else None
    return {"eq_slot": eq_slot, "limiter_slot": limiter_slot, "eq_slots": eq_slots, "limiter_slots": limiter_slots}


class _SlotCheckFailed(ValueError):
    """The measured FX selection could not be confirmed before any edit."""


def _confirm_fit_slots(pick_slots, bridge, track, expected):
    # Older bridges can report an empty slot on read failure. The
    # existing second scan must agree before checkpoint or auto-load.
    try:
        picked = pick_slots(bridge, track)
    except Exception as exc:
        if expected is None:
            raise
        raise _SlotCheckFailed(f"Could not confirm EQ and limiter slots: {exc}") from exc
    if expected is not None and any(expected[key] != picked[key] for key in ("eq_slot", "limiter_slot")):
        raise _SlotCheckFailed("The EQ or limiter slot changed after planning. Check the mixer and retry.")
    return picked


def _eq2_read(bridge, action, **params):
    result = _attr("_bridge_call", _bridge_call)(bridge, action, **params)
    if result.get("ok") is False or result.get("warning") or result.get("error"):
        detail = result.get("error") or result.get("warning") or "unavailable"
        raise ValueError(f"Cannot read the live EQ or limiter. {detail}")
    return result


def _fit_controls(bridge, pages, track, slot, needle, wanted):
    """Keep both readers on the same addresses, including after a failed page."""
    if slot in pages:
        rows = pages[slot]
    else:
        loc = dict(location="mixer", index=track, slot=slot)
        found = _eq2_read(bridge, "plugins.findParam", **loc, name_contains=needle)
        rows = {}
        for match in found.get("matches") or ():
            name = str(match.get("name", "")).casefold()
            if name in wanted and name not in rows:
                rows[name] = _eq2_read(bridge, "plugins.getParam", **loc, param=match["idx"])
    # findParam can skip a control when its getter fails. A later write
    # could find it again, so a missing row cannot stand for a flat band.
    required = wanted - {key for key in wanted if key.endswith(" width")}
    if needle == "Gain":
        if not required.intersection(rows):
            raise ValueError("Cannot confirm limiter gain. Check the effect and retry.")
    elif missing := required - rows.keys():
        raise ValueError(f"Cannot confirm {min(missing)}. Check the effect and retry.")
    return rows


def _fit_reading(row, name, unit):
    text = row.get("value_string")
    value = _parse_plugin_display(text, unit)
    # Older adapters use None for an unset display. Only the stock
    # controls' verified 0 dB position can safely use that default.
    if text is None and unit == "db" and row.get("value") == .5:
        return None
    if value is None or (unit == "hz" and value <= 0):
        raise ValueError(f"Cannot confirm {name} in {unit}. Check the effect and retry.")
    return value


def _band_readings(shown, band):
    freq, level = f"band {band} freq", f"band {band} level"
    # Legacy adapters can omit both displays on an untouched, flat band.
    # A missing partner or a non-centred gain is never a default.
    if (not shown[freq].get("value_string") and not shown[level].get("value_string")
            and shown[level].get("value") == .5):
        return None, None
    hz = _fit_reading(shown[freq], freq, "hz")
    db = _fit_reading(shown[level], level, "db")
    if hz is None or db is None:
        raise ValueError(f"Cannot confirm band {band} frequency and gain. Check the effect and retry.")
    return hz, db


def _gain_reading(rows):
    return _fit_reading(rows.get("gain") or rows["limiter gain"], "limiter gain", "db")


def _live_limiter_gain(bridge, track, state):
    if state.get("current_limiter_gain_db") is not None:
        return _finite(state["current_limiter_gain_db"], "current_limiter_gain_db")
    slot = (state.get("readback") or {}).get("limiter_slot")
    if slot is None or "current_limiter_gain_db" in state:
        return None
    return _gain_reading(_fit_controls(bridge, {}, track, slot, "Gain", {"gain", "limiter gain"}))


def _fit_unit(name):
    if name in {"limiter ceiling", "limiter gain", "gain"} or name.endswith(" level"):
        return "db"
    if name.endswith(" freq"):
        return "hz"
    return None


def _eq2_page(row):
    page = row.get("result") or {}
    params = page.get("params") or []
    if (row.get("ok") and page.get("ok") is not False and len(params) == page.get("total")
            and all(p.get("idx") == i and "name" in p and "value" in p and "value_string" in p
                    and "error" not in p for i, p in enumerate(params))):
        return params
    return None


def _eq2_pages(bridge: Any, track: int, eq: int | None, limiter: int | None) -> dict:
    """Read both stock effects in one tick, falling back per incomplete slot."""
    slots = [slot for slot in (eq, limiter) if slot is not None]
    batch = getattr(bridge, "call_batch", None)
    if not slots or not callable(batch):
        return {}
    actions = [
        ("plugins.params", {"location": "mixer", "index": track, "slot": slot, "limit": 64})
        for slot in slots
    ]
    pages = {}
    for slot, row, action in zip(slots, batch(actions), actions, strict=True):
        params = _eq2_page(row)
        if params is None:
            continue
        # A normalized backup can use a row without its display. A physical
        # step limit cannot. Retry the affected slot once, before any edit.
        if any(p.get("warning") and _fit_unit(str(p["name"]).casefold()) for p in params):
            again, = batch([action])
            fresh = _eq2_page(again)
            if fresh is None or [p["name"] for p in fresh] != [p["name"] for p in params]:
                raise ValueError(f"Cannot confirm the EQ or limiter layout in slot {slot} after a display failure")
            for old, new in zip(params, fresh, strict=True):
                unit = _fit_unit(str(new["name"]).casefold())
                warning = new.get("warning") or old.get("warning")
                if unit and warning and (new.get("warning") or _parse_plugin_display(new["value_string"], unit) is None):
                    raise ValueError(f"Cannot confirm {new['name']} in {unit}. {warning}")
            params = fresh
        pages[slot] = {}
        for param in params:
            pages[slot].setdefault(str(param["name"]).casefold(), param)
    return pages


def read_eq2_limiter_state_live(bridge: Any, track: int = 0) -> dict[str, Any]:
    """Read live Parametric EQ 2 frequencies, levels, and calibrated widths plus Limiter ceiling."""
    if isinstance(track, bool) or not isinstance(track, int) or track < 0:
        raise ValueError("track must be a mixer track index >= 0")
    pick_slots = _attr("_pick_eq2_limiter_slots", _pick_eq2_limiter_slots)
    width_to_q = _attr("eq2_width_to_q", eq2_width_to_q)
    picked = pick_slots(bridge, track)
    eq_slot, limiter_slot = picked["eq_slot"], picked["limiter_slot"]
    pages = _eq2_pages(bridge, track, eq_slot, limiter_slot)

    bands: list[dict[str, Any]] = []
    widths_read = 0
    if eq_slot is not None:
        wanted = {f"band {b} {k}" for b in range(1, 8) for k in ("freq", "level", "width")}
        shown = _fit_controls(bridge, pages, track, eq_slot, "Band", wanted)
        for band in range(1, 8):
            row: dict[str, Any] = {"band": band}
            freq, gain = _band_readings(shown, band)
            w_info = shown.get(f"band {band} width") or {}
            w_val = w_info.get("value")
            if isinstance(w_val, (int, float)) and not isinstance(w_val, bool) and math.isfinite(w_val):
                w_norm = min(1.0, max(0.0, float(w_val)))
            else:
                pct = _parse_plugin_display(w_info.get("value_string"), "%")
                w_norm = min(1.0, max(0.0, pct / 100.0)) if pct is not None else None
            if freq is not None and freq > 0:
                row["freq_hz"] = freq
            if gain is not None:
                row["gain_db"] = gain
            if w_norm is not None:
                row["width_norm"] = round(w_norm, 4)
                row["bw_q"] = round(width_to_q(w_norm), 3)
                widths_read += 1
            if len(row) > 1:
                bands.append(row)

    ceiling = None
    if limiter_slot is not None:
        shown = _fit_controls(bridge, pages, track, limiter_slot, "Limiter ceiling", {"limiter ceiling"})
        ceiling = _fit_reading(shown["limiter ceiling"], "limiter ceiling", "db")

    return {
        "current_bands": bands or None,
        "current_limiter_ceiling_db": ceiling,
        "readback": {
            "eq_slot": eq_slot,
            "limiter_slot": limiter_slot,
            "bands_read": len(bands),
            "widths_read": widths_read,
            "limiter_ceiling_db": ceiling,
        },
    }
