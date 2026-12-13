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
import struct
import tempfile
import zlib
from pathlib import Path
from typing import Any, Sequence

from . import loudness
from .mix_converge import GENRE_PROFILES

log = logging.getLogger(__name__)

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
EQ2_PLUGIN = "Fruity Parametric EQ 2"
LIMITER_PLUGIN = "Fruity Limiter"
MAX_TOTAL_DB = 6.0
# Shortest clip `band_spectrum` measures: a blip gives a meaningless 1/3-octave spectrum.
MIN_SPECTRUM_SECONDS = 0.25
MAX_ANALYSIS_SECONDS = 1200.0
Q_RANGE = (0.5, 4.0)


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


# ---------------------------------------------------------------------------
# Spectra
# ---------------------------------------------------------------------------

def band_spectrum(path: str | os.PathLike) -> dict[str, Any]:
    """1/3-octave band levels of a mono-summed WAV, relative to total power (dB).

    Returns ``centers_hz``, ``relative_db`` (30 values), ``valid`` (False above
    Nyquist), ``sample_rate`` and ``seconds``. Raises ``ValueError`` on silence
    and on clips shorter than ``MIN_SPECTRUM_SECONDS``, whose spectrum is too
    coarse to fit an EQ to.
    """
    import numpy as np
    import soundfile as sf
    from scipy import signal

    with sf.SoundFile(str(path)) as src:
        rate, frames = src.samplerate, src.frames
        if not frames or rate < 8000:
            raise ValueError(f"Expected nonempty audio at 8 kHz or above: {path}")
        if frames < max(256, int(MIN_SPECTRUM_SECONDS * rate)):
            raise ValueError(f"Audio is too short for a spectral fit ({frames / rate:.3f} s; need at least "
                             f"{MIN_SPECTRUM_SECONDS:g} s): {path}")
        nper = min(32768, 2 ** int(math.ceil(math.log2(rate / 2))))
        if frames < nper:
            nper = max(256, 2 ** int(math.floor(math.log2(max(frames, 256)))))
        acc = None
        weight = 0
        freqs = None
        for x in src.blocks(blocksize=max(nper * 8, rate * 10), dtype="float64", always_2d=True):
            mono = np.nan_to_num(x.mean(axis=1), nan=0.0, posinf=0.0, neginf=0.0)
            if len(mono) < nper:
                if acc is not None:
                    continue
                mono = np.pad(mono, (0, nper - len(mono)))
            freqs, psd = signal.welch(mono, fs=rate, nperseg=nper, detrend=False)
            acc = psd * len(mono) if acc is None else acc + psd * len(mono)
            weight += len(mono)
    if acc is None or not weight:
        raise ValueError(f"No audio frames in {path}")
    psd = acc / weight
    df = float(freqs[1] - freqs[0])
    total = float(psd.sum() * df)
    if total <= 1e-20:
        raise ValueError(f"Audio is silent: {path}")
    nyquist = rate / 2
    rel, valid = [], []
    for (lo, hi), center in zip(BAND_EDGES, BAND_CENTERS):
        mask = (freqs >= lo) & (freqs < hi)
        if mask.any():
            power = float(psd[mask].sum() * df)
        else:
            power = float(np.interp(center, freqs, psd) * (hi - lo))
        rel.append(max(_FLOOR_DB, _db10(power / total)))
        valid.append(hi < nyquist * 0.98)
    return {"centers_hz": list(BAND_CENTERS), "relative_db": rel, "valid": valid,
            "sample_rate": rate, "seconds": frames / rate}


def six_band_db(relative_db: Sequence[float]) -> dict[str, float]:
    """Aggregate a 30-band relative spectrum into ``loudness.BANDS`` (Sub…Air)."""
    out = {}
    for name, lo, hi, _ in loudness.BANDS:
        power = sum(10 ** (v / 10) for c, v in zip(BAND_CENTERS, relative_db) if lo <= c < hi)
        out[name] = _db10(power)
    return out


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


def _as_spectrum(value: Any, name: str) -> dict[str, Any] | None:
    """Return a spectrum dict for a path / 30-value list / spectrum dict, else None."""
    if isinstance(value, dict) and "relative_db" in value:
        rel = [_finite(v, name) for v in value["relative_db"]]
        valid = list(value.get("valid") or [True] * len(rel))
    elif isinstance(value, (list, tuple)):
        rel = [_finite(v, name) for v in value]
        valid = [True] * len(rel)
    elif isinstance(value, (str, os.PathLike)) and Path(value).is_file():
        return band_spectrum(value)
    else:
        return None
    if len(rel) != N_BANDS:
        raise ValueError(f"{name} must have {N_BANDS} band values, got {len(rel)}")
    return {"relative_db": rel, "valid": valid,
            "sample_rate": value.get("sample_rate") if isinstance(value, dict) else None}


def _genre_bands(target: Any) -> tuple[str, dict[str, float]] | None:
    if isinstance(target, str):
        key = target.strip().lower()
        if key in GENRE_PROFILES:
            return f"profile:{key}", dict(GENRE_PROFILES[key]["bands_relative_db"])
        return None
    bands = getattr(target, "bands_relative_db", None)
    if bands is None and isinstance(target, dict):
        bands = target.get("bands_relative_db")
    if isinstance(bands, dict) and bands:
        label = getattr(target, "label", None) or (target.get("label") if isinstance(target, dict) else None)
        return str(label or "custom_bands"), {k: _finite(v, k) for k, v in bands.items()}
    return None


def spectral_delta_db(current: Any, target: Any) -> dict[str, Any]:
    """Level-matched 30-band difference ``current - target`` in dB.

    ``current`` is a WAV path, a 30-value relative spectrum or a ``band_spectrum``
    dict. ``target`` is any of those, a ``mix_converge`` genre name
    (``"modern_trap"``…), or an object/dict with ``bands_relative_db``. Genre
    targets only define six bands, so their delta is interpolated smoothly in
    log-frequency between the six band centres.
    """
    cur = _as_spectrum(current, "current")
    if cur is None:
        raise ValueError(f"current must be an existing audio file or a {N_BANDS}-band spectrum")
    weights = [1.0 if ok else 0.0 for ok in cur["valid"]]
    genre = _genre_bands(target)
    if genre is not None:
        label, bands = genre
        mix6 = six_band_db(cur["relative_db"])
        pts = []
        for name, lo, hi, _ in loudness.BANDS:
            if name in bands and mix6.get(name, _FLOOR_DB) > _FLOOR_DB + 1:
                pts.append((math.sqrt(lo * min(hi, MAX_HZ * 1.2)), mix6[name] - bands[name]))
        if not pts:
            raise ValueError("Target defines no bands that overlap the mix spectrum")
        delta = [_interp_log(pts, f) for f in BAND_CENTERS]
    else:
        tgt = _as_spectrum(target, "target")
        if tgt is None:
            raise ValueError(
                f"Unknown target {target!r}: pass a reference audio path, a {N_BANDS}-band spectrum "
                f"or a genre profile ({', '.join(sorted(GENRE_PROFILES))})")
        label = "reference" if isinstance(target, (str, os.PathLike)) else "spectrum"
        delta = [c - t for c, t in zip(cur["relative_db"], tgt["relative_db"])]
        weights = [w if ok else 0.0 for w, ok in zip(weights, tgt["valid"])]
    # Half weight at the extremes, where room modes and anti-alias filters dominate.
    weights = [w * (0.5 if c < 30 or c > 16000 else 1.0) for w, c in zip(weights, BAND_CENTERS)]
    if sum(weights) <= 0:
        raise ValueError("No valid analysis bands (sample rate too low?)")
    mean = sum(d * w for d, w in zip(delta, weights)) / sum(weights)
    delta = [(d - mean) if w > 0 else 0.0 for d, w in zip(delta, weights)]
    return {"centers_hz": list(BAND_CENTERS), "delta_db": delta, "weights": weights, "target": label,
            "sample_rate": cur.get("sample_rate")}


# ---------------------------------------------------------------------------
# EQ responses and the fitter
# ---------------------------------------------------------------------------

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


def _initial_bands(current_bands: Sequence[dict[str, Any]] | None, nyquist: float) -> list[dict[str, Any]]:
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
        out.append({
            "band": spec["band"], "shape": spec["shape"],
            "freq": freq,
            "gain": _finite(given.get("gain_db", 0.0), "gain_db"),
            "q": min(hi_q, max(lo_q, _finite(given.get("bw_q", given.get("q", spec["q"])), "bw_q"))),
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
        spec = spectral_delta_db(current, target)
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

    start = _initial_bands(current_bands, rate / 2)
    eq0 = [sum(col) for col in zip(*(band_response_db(b["shape"], b["freq"], b["gain"], b["q"])
                                   for b in start))]
    base = [d - e for d, e in zip(delta, eq0)]  # spectrum delta with the EQ removed
    bands = [dict(b) for b in start]
    for b, frange in zip(bands, eff_ranges):
        if frange is not None:
            lo_f, hi_f = frange
            b["freq"] = min(hi_f, max(lo_f, b["freq"]))
    resp = [band_response_db(b["shape"], b["freq"], b["gain"], b["q"]) for b in bands]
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
        r = band_response_db(bands[k]["shape"], freq, gain, q)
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
    rows, edits = [], []
    for b, b0, (lo, hi), frange in zip(bands, start, bounds, eff_ranges):
        if frange is None:
            b.update(gain=round(b0["gain"], 2), freq=round(b0["freq"], 1), q=round(b0["q"], 3))
            row = {"band": b["band"], "shape": b["shape"], "freq_hz": b["freq"], "gain_db": b["gain"],
                   "bw_q": b["q"], "bandwidth_octaves": round(q_to_octaves(b["q"]), 3),
                   "before": {"freq_hz": round(b0["freq"], 1), "gain_db": round(b0["gain"], 2),
                              "bw_q": round(b0["q"], 3)},
                   "delta_db": 0.0, "step_limited": False}
            rows.append(row)
            continue
        gain = min(hi, max(lo, round(b["gain"], 2)))
        lo_f, hi_f = frange
        freq = min(math.floor(hi_f * 10) / 10, max(math.ceil(lo_f * 10) / 10, round(b["freq"], 1)))
        b.update(gain=gain, freq=freq, q=round(b["q"], 3))
        row = {"band": b["band"], "shape": b["shape"], "freq_hz": b["freq"], "gain_db": gain,
               "bw_q": b["q"], "bandwidth_octaves": round(q_to_octaves(b["q"]), 3),
               "before": {"freq_hz": round(b0["freq"], 1), "gain_db": round(b0["gain"], 2),
                          "bw_q": round(b0["q"], 3)},
               "delta_db": round(gain - b0["gain"], 2),
               "step_limited": abs(abs(gain - b0["gain"]) - max_step_db) < 0.02}
        rows.append(row)
        if (not lo_f <= b0["freq"] <= hi_f or abs(row["delta_db"]) >= 0.05 or abs(b["freq"] - b0["freq"]) > 0.5
                or abs(b["q"] - b0["q"]) > 0.005):
            edits.append({k: row[k] for k in ("band", "freq_hz", "gain_db", "bw_q", "shape")})
    eq = [sum(col) for col in zip(*(band_response_db(b["shape"], b["freq"], b["gain"], b["q"]) for b in bands))]
    residual = [x + e for x, e in zip(base, eq)]
    after = _weighted_rms(residual, weights)
    return {
        "plugin": EQ2_PLUGIN, "target": label,
        "centers_hz": [round(c, 1) for c in BAND_CENTERS],
        "delta_db": [round(d, 2) for d in delta],
        "predicted_residual_db": [round(v, 2) for v in residual],
        "eq_curve_db": [round(v, 2) for v in eq],
        "bands": rows, "edits": edits,
        "rms_error_before_db": round(before, 3), "rms_error_after_db": round(after, 3),
        "history_db": [round(h, 4) for h in history],
        "converged": after <= tolerance_db,
        "step_limited": any(r["step_limited"] for r in rows),
        "guardrails": {"max_step_db": max_step_db, "max_total_db": max_total_db,
                       "q_range": list(Q_RANGE), "tolerance_db": tolerance_db},
    }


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


def plan_eq2_limiter_iteration(current_wav: str | os.PathLike, target_wav_or_genre: Any, *,
                               max_step_db: float = 2.5, ceiling_dbtp: float = -1.0,
                               owned_eq_tag: str = "fLMCP EQ2", owned_limiter_tag: str = "fLMCP Limiter",
                               current_bands: Sequence[dict[str, Any]] | None = None,
                               current_limiter_ceiling_db: float | None = None,
                               target_lufs: float | None = None, tolerance_db: float = 0.7,
                               margin_db: float = 0.1, report_fn=None) -> dict[str, Any]:
    """One closed-loop step: 7-band EQ 2 edits plus a Fruity Limiter ceiling.

    Apply ``eq.edits`` to the EQ 2 instance named ``owned_eq_tag`` and
    ``limiter.ceiling_db`` to the limiter named ``owned_limiter_tag`` (EQ before
    the limiter), re-render, and call again until ``converged``.
    """
    ceiling_dbtp = _finite(ceiling_dbtp, "ceiling_dbtp")
    if not -6.0 <= ceiling_dbtp <= 0.0:
        raise ValueError("ceiling_dbtp must be between -6.0 and 0.0")
    if not Path(current_wav).is_file():
        raise ValueError(f"current_wav not found: {current_wav}")
    fit = fit_eq2_bands(current_wav, target_wav_or_genre, current_bands=current_bands,
                        max_step_db=max_step_db, tolerance_db=tolerance_db)
    genre = _genre_bands(target_wav_or_genre) if isinstance(target_wav_or_genre, str) else None
    if target_lufs is None:
        target_lufs = (GENRE_PROFILES[target_wav_or_genre.strip().lower()]["integrated_lufs"]
                       if genre else -14.0)
    rep = (report_fn or loudness.report)(str(current_wav), target_lufs)
    lim = limiter_ceiling_plan(rep.get("true_peak_dbtp"), rep.get("sample_peak_dbfs"),
                               ceiling_dbtp=ceiling_dbtp, current_ceiling_db=current_limiter_ceiling_db,
                               max_step_db=max_step_db, margin_db=margin_db)
    lufs = rep.get("integrated_lufs")
    converged = fit["converged"] and lim["true_peak_ok"] and abs(lim["change_db"]) < 0.05
    steps = []
    if fit["edits"]:
        steps.append(f"Apply {len(fit['edits'])} band edit(s) to '{owned_eq_tag}'.")
    if abs(lim["change_db"]) >= 0.05:
        steps.append(f"Set '{owned_limiter_tag}' ceiling to {lim['ceiling_db']:+.2f} dB.")
    steps.append("Converged: stop iterating." if converged else "Re-render and plan again.")
    return {
        "eq": {"plugin": EQ2_PLUGIN, "owned_tag": owned_eq_tag, "edits": fit["edits"],
               "bands": fit["bands"], "rms_error_before_db": fit["rms_error_before_db"],
               "rms_error_after_db": fit["rms_error_after_db"], "history_db": fit["history_db"],
               "converged": fit["converged"], "step_limited": fit["step_limited"],
               "delta_db": fit["delta_db"], "centers_hz": fit["centers_hz"], "target": fit["target"]},
        "limiter": {"plugin": LIMITER_PLUGIN, "owned_tag": owned_limiter_tag, **lim},
        "loudness": {"integrated_lufs": _r(lufs), "target_lufs": target_lufs,
                     "gap_lu": _r(target_lufs - lufs) if lufs is not None else None,
                     "true_peak_dbtp": _r(rep.get("true_peak_dbtp")),
                     "sample_peak_dbfs": _r(rep.get("sample_peak_dbfs")), "flags": rep.get("flags", [])},
        "converged": converged, "next_steps": steps,
        "guardrails": {**fit["guardrails"], "ceiling_dbtp": ceiling_dbtp, "margin_db": margin_db},
    }


# ---------------------------------------------------------------------------
# Section-aware energy & dynamics
# ---------------------------------------------------------------------------

def _read_audio(path: str | os.PathLike):
    import numpy as np
    import soundfile as sf

    with sf.SoundFile(str(path)) as src:
        rate = src.samplerate
        if not src.frames or rate < 4000:
            raise ValueError(f"Expected nonempty audio at 4 kHz or above: {path}")
        if src.frames > MAX_ANALYSIS_SECONDS * rate:
            raise ValueError(f"Audio exceeds the {MAX_ANALYSIS_SECONDS:g} second analysis limit: {path}")
        data = np.empty((src.frames, min(2, src.channels)), dtype=np.float32)
        offset = 0
        for block in src.blocks(blocksize=65536, dtype="float32", always_2d=True):
            data[offset:offset + len(block)] = np.nan_to_num(
                block[:, :2], copy=False, nan=0.0, posinf=0.0, neginf=0.0)
            offset += len(block)
    return data[:offset], rate


def _marker_time(marker: Any) -> tuple[float, str | None]:
    if isinstance(marker, dict):
        for key in ("start_sec", "time", "seconds", "sec", "start"):
            if key in marker:
                return _finite(marker[key], "marker time"), marker.get("name") or marker.get("label")
        raise ValueError("Marker dicts need a 'start_sec' or 'time' field")
    return _finite(marker, "marker"), None


def section_bounds(duration: float, *, markers: Sequence[Any] | None = None, bpm: float | None = None,
                   bars_per_section: int = 8, beats_per_bar: int = 4,
                   labels: Sequence[str] | None = None) -> list[dict[str, Any]]:
    """Split ``duration`` seconds into sections by marker start times or by bars at ``bpm``."""
    if duration <= 0:
        raise ValueError("Audio has no duration")
    starts: list[tuple[float, str | None]] = []
    if markers:
        for m in markers:
            t, name = _marker_time(m)
            if 0 <= t < duration:
                starts.append((t, name))
        starts.sort(key=lambda s: s[0])
        dedup: list[tuple[float, str | None]] = []
        for t, name in starts:
            if dedup and t - dedup[-1][0] < 0.05:
                continue
            dedup.append((t, name))
        starts = dedup
        if not starts or starts[0][0] > 0.05:
            starts.insert(0, (0.0, "start"))
    elif bpm is not None:
        bpm = _finite(bpm, "bpm")
        if not 20 <= bpm <= 400:
            raise ValueError("bpm must be between 20 and 400")
        if int(bars_per_section) < 1 or int(beats_per_bar) < 1:
            raise ValueError("bars_per_section and beats_per_bar must be >= 1")
        length = int(bars_per_section) * int(beats_per_bar) * 60.0 / bpm
        count = max(1, int(math.ceil(duration / length - 1e-9)))
        if count > 1 and duration - (count - 1) * length < 0.25 * length:
            count -= 1  # fold a short tail into the last section
        starts = [(i * length, None) for i in range(count)]
    else:
        raise ValueError("Pass markers (start times in seconds) or bpm")
    out = []
    for i, (t, name) in enumerate(starts):
        end = starts[i + 1][0] if i + 1 < len(starts) else duration
        label = labels[i] if labels and i < len(labels) else (name or f"section_{i + 1}")
        out.append({"index": i, "label": str(label), "start_sec": t, "end_sec": end})
    return out


def _energy_score(lufs: float | None, centroid: float | None, crest: float | None,
                  width: float | None) -> float:
    if lufs is None:
        return 0.0
    loud = min(1.0, max(0.0, (lufs + 40) / 34))
    bright = min(1.0, max(0.0, math.log2(centroid / 250) / 5)) if centroid else 0.0
    dense = min(1.0, max(0.0, (18 - crest) / 12)) if crest is not None else 0.0
    wide = min(1.0, max(0.0, (width or 0.0) / 0.8))
    return round(100 * (0.6 * loud + 0.15 * bright + 0.15 * dense + 0.1 * wide), 1)


def _analyze_array(x, rate: int, bounds: list[dict[str, Any]], envelope_hop_sec: float) -> dict[str, Any]:
    import numpy as np
    from scipy import signal

    frames, channels = x.shape
    # Keep filter coefficients and running state in double precision. Only a
    # bounded block needs that precision, even across section boundaries.
    k_sos = np.asarray(loudness._k_filter(rate))
    low_sos = signal.butter(4, 200, fs=rate, output="sos")
    k_state = np.zeros((len(k_sos), 2, channels))
    low_state = np.zeros((len(low_sos), 2, channels))
    kpower = np.empty(frames, dtype=np.float32)
    low = np.empty_like(x)
    block_size = 65536
    for i in range(0, frames, block_size):
        sl = slice(i, i + block_size)
        block = x[sl].astype(np.float64)
        weighted, k_state = signal.sosfilt(k_sos, block, axis=0, zi=k_state)
        kpower[sl] = np.sum(weighted * weighted, axis=1)
        low[sl], low_state = signal.sosfilt(low_sos, block, axis=0, zi=low_state)
    hop = max(1, round(rate / 10))

    def lufs_of(a: int, b: int) -> float | None:
        n = (b - a) // hop
        if n < 4:
            return None
        energies = kpower[a:a + n * hop].reshape(n, hop).mean(axis=1, dtype=np.float64)
        gated = loudness._gated(loudness._windows(energies, 4), -10)
        if not len(gated):
            return None
        return 10 * math.log10(float(gated.mean())) - 0.691

    def corr(a, b) -> float | None:
        l, r = a - a.mean(), b - b.mean()
        den = math.sqrt(float(np.dot(l, l)) * float(np.dot(r, r)))
        return float(np.clip(np.dot(l, r) / den, -1, 1)) if den > 1e-20 else None

    sections = []
    for sec in bounds:
        a = max(0, int(round(sec["start_sec"] * rate)))
        b = min(frames, int(round(sec["end_sec"] * rate)))
        if a >= frames or b <= a:
            continue
        seg = x[a:b]
        power = float(np.mean(seg * seg))
        rms = 10 * math.log10(power) if power > 1e-20 else None
        peak = float(np.abs(seg).max())
        peak_db = 20 * math.log10(peak) if peak > 1e-10 else None
        ctx = x[max(0, a - 16):min(frames, b + 16)]
        tp = peak
        if len(ctx) >= 8:
            for i in range(0, len(ctx), block_size):
                # Overlap the FIR support to avoid artificial peaks at block edges.
                left = max(0, i - 16)
                up = signal.resample_poly(ctx[left:i + block_size + 16], 4, 1, axis=0)
                start = 4 * (i - left)
                tp = max(tp, float(np.abs(up[start:start + 4 * block_size]).max()))
        tp_db = 20 * math.log10(tp) if tp > 1e-10 else None
        crest = peak_db - rms if peak_db is not None and rms is not None else None
        left, right = seg[:, 0], seg[:, -1]
        lr = float(np.dot(left, right))
        ll_rr = float(np.dot(left, left) + np.dot(right, right))
        mid, side = max(0.0, ll_rr + 2 * lr), max(0.0, ll_rr - 2 * lr)
        width = math.sqrt(side / mid) if mid > 1e-20 else None
        low_corr = corr(low[a:b, 0], low[a:b, -1])
        mono = seg.mean(axis=1)
        centroid = None
        if len(mono) >= 64 and power > 1e-20:
            f, p = signal.welch(mono, fs=rate, nperseg=min(4096, len(mono)), detrend=False)
            if p.sum() > 0:
                centroid = float((f * p).sum() / p.sum())
        lufs = lufs_of(a, b)
        sections.append({
            **sec, "start_sec": round(sec["start_sec"], 3), "end_sec": round(sec["end_sec"], 3),
            "integrated_lufs": _r(lufs), "rms_dbfs": _r(rms), "true_peak_dbtp": _r(tp_db),
            "crest_db": _r(crest), "stereo_width": _r(width, 3), "low_end_correlation": _r(low_corr, 3),
            "spectral_centroid_hz": _r(centroid, 1),
            "energy_score": _energy_score(lufs, centroid, crest, width)})

    n = frames // hop
    envelope: list[float] = []
    if n >= 4:
        momentary = loudness._windows(kpower[:n * hop].reshape(n, hop).mean(axis=1, dtype=np.float64), 4)
        step = max(1, round(envelope_hop_sec / 0.1))
        for i in range(0, len(momentary), step):
            v = float(momentary[i])
            envelope.append(round(max(-70.0, 10 * math.log10(v) - 0.691), 2) if v > 0 else -70.0)
    return {"sections": sections, "seconds": round(frames / rate, 3), "sample_rate": rate,
            "channels": channels,
            "envelope": {"hop_sec": max(1, round(envelope_hop_sec / 0.1)) * 0.1, "start_sec": 0.4,
                         "lufs": envelope, "floor_lufs": -70.0}}


_DROP_WORDS = ("drop", "chorus", "hook", "climax")


def _contrast(sections: list[dict[str, Any]]) -> tuple[dict[str, Any], list[str]]:
    valid = [s for s in sections if s["integrated_lufs"] is not None]
    flags: list[str] = []
    if not valid:
        return {"drop_vs_intro_lufs_delta": None, "dynamic_range_health": {"status": "unknown"},
                "intro_index": None, "drop_index": None}, ["Every section is silent or too short to measure."]
    intro = next((s for s in valid if "intro" in s["label"].lower()), valid[0])
    drop = next((s for s in valid if any(w in s["label"].lower() for w in _DROP_WORDS)), None)
    if drop is None:
        drop = max(valid, key=lambda s: s["energy_score"])
    delta = drop["integrated_lufs"] - intro["integrated_lufs"]
    levels = [s["integrated_lufs"] for s in valid]
    spread = max(levels) - min(levels)
    loudest = max(valid, key=lambda s: s["integrated_lufs"])
    crests = [s["crest_db"] for s in valid if s["crest_db"] is not None]
    mean_crest = sum(crests) / len(crests) if crests else None
    energies = [s["energy_score"] for s in sections]
    if len(valid) < 2:
        status, summary = "unknown", "Only one measurable section."
    elif spread < 1.5:
        status, summary = "flat", "Sections sit within 1.5 LU of each other: little arrangement contrast."
    elif spread > 12:
        status, summary = "extreme", "Sections differ by more than 12 LU: quiet parts may get lost on playback."
    else:
        status, summary = "healthy", "Section loudness contrast is in a musical range."
    if loudest["crest_db"] is not None and loudest["crest_db"] < 6:
        status = "over_limited" if status in ("healthy", "flat") else status
        flags.append(f"'{loudest['label']}' has {loudest['crest_db']:.1f} dB crest factor: "
                     "the loudest part is heavily limited.")
    if drop is not intro:
        if delta < 0:
            flags.append(f"'{drop['label']}' is {-delta:.1f} LU quieter than '{intro['label']}'.")
        elif delta < 2:
            flags.append(f"'{drop['label']}' only lifts {delta:+.1f} LU over '{intro['label']}': "
                         "thin the intro or add weight to the drop.")
    for s in sections:
        if s["true_peak_dbtp"] is not None and s["true_peak_dbtp"] > -1:
            flags.append(f"'{s['label']}' true peak {s['true_peak_dbtp']:+.1f} dBTP exceeds -1 dBTP.")
        if s["low_end_correlation"] is not None and s["low_end_correlation"] < 0.3:
            flags.append(f"'{s['label']}' low-end correlation {s['low_end_correlation']:.2f}: check bass mono/phase.")
    if len(energies) >= 3 and max(energies) - min(energies) < 5:
        flags.append("Energy scores barely change across sections: the arrangement may feel static.")
    contrast = {
        "intro_index": intro["index"], "drop_index": drop["index"],
        "drop_vs_intro_lufs_delta": _r(delta),
        "loudest_index": loudest["index"],
        "quietest_index": min(valid, key=lambda s: s["integrated_lufs"])["index"],
        "section_lufs_range_lu": _r(spread),
        "energy_range": _r(max(energies) - min(energies), 1),
        "lufs_delta_vs_previous": [
            _r(s["integrated_lufs"] - p["integrated_lufs"])
            if s["integrated_lufs"] is not None and p["integrated_lufs"] is not None else None
            for p, s in zip(sections, sections[1:])],
        "dynamic_range_health": {"status": status, "summary": summary,
                                 "section_lufs_range_lu": _r(spread), "mean_crest_db": _r(mean_crest)},
    }
    return contrast, flags


def analyze_sections(path: str | os.PathLike, *, markers: Sequence[Any] | None = None,
                     bpm: float | None = None, bars_per_section: int = 8, beats_per_bar: int = 4,
                     labels: Sequence[str] | None = None, reference_path: str | os.PathLike | None = None,
                     reference_markers: Sequence[Any] | None = None, reference_bpm: float | None = None,
                     reference_labels: Sequence[str] | None = None,
                     envelope_hop_sec: float = 0.5) -> dict[str, Any]:
    """Per-section loudness, dynamics, width and brightness, plus section contrast.

    Sections start at ``markers`` (seconds, or dicts with ``start_sec``/``time``
    and ``name``) or every ``bars_per_section`` bars at ``bpm``. With
    ``reference_path`` the reference is cut the same way (its own markers/bpm
    when given) and compared section by section (mix minus reference).
    """
    x, rate = _read_audio(path)
    bounds = section_bounds(len(x) / rate, markers=markers, bpm=bpm, bars_per_section=bars_per_section,
                            beats_per_bar=beats_per_bar, labels=labels)
    result = _analyze_array(x, rate, bounds, envelope_hop_sec)
    del x
    contrast, flags = _contrast(result["sections"])
    out = {"path": str(path), **result, "contrast": contrast, "flags": flags,
           "reference": None, "comparison": None}
    if reference_path is None:
        return out
    rx, rrate = _read_audio(reference_path)
    if reference_markers is None and reference_bpm is None:
        reference_markers, reference_bpm = markers, bpm
    rbounds = section_bounds(len(rx) / rrate, markers=reference_markers, bpm=reference_bpm,
                             bars_per_section=bars_per_section, beats_per_bar=beats_per_bar,
                             labels=reference_labels or labels)
    ref = _analyze_array(rx, rrate, rbounds, envelope_hop_sec)
    rcontrast, rflags = _contrast(ref["sections"])
    out["reference"] = {"path": str(reference_path), **ref, "contrast": rcontrast, "flags": rflags}

    def diff(a, b):
        return _r(a - b) if a is not None and b is not None else None

    comparison = []
    for m, r in zip(result["sections"], ref["sections"]):
        comparison.append({
            "index": m["index"], "label": m["label"], "reference_label": r["label"],
            "lufs_delta": diff(m["integrated_lufs"], r["integrated_lufs"]),
            "energy_delta": diff(m["energy_score"], r["energy_score"]),
            "crest_delta_db": diff(m["crest_db"], r["crest_db"]),
            "width_delta": diff(m["stereo_width"], r["stereo_width"]),
            "centroid_ratio": _r(m["spectral_centroid_hz"] / r["spectral_centroid_hz"], 3)
            if m["spectral_centroid_hz"] and r["spectral_centroid_hz"] else None})
    out["comparison"] = comparison
    mdi, rdi = contrast["drop_vs_intro_lufs_delta"], rcontrast["drop_vs_intro_lufs_delta"]
    out["contrast"]["vs_reference"] = {
        "drop_vs_intro_lufs_delta_diff": diff(mdi, rdi),
        "section_lufs_range_diff": diff(contrast.get("section_lufs_range_lu"),
                                        rcontrast.get("section_lufs_range_lu"))}
    if mdi is not None and rdi is not None and rdi - mdi >= 2:
        flags.append(f"Reference drop lifts {rdi:+.1f} LU over its intro; yours lifts {mdi:+.1f} LU.")
    if len(result["sections"]) != len(ref["sections"]):
        flags.append(f"Section counts differ (mix {len(result['sections'])}, reference "
                     f"{len(ref['sections'])}); compared the first {len(comparison)}.")
    return out


# ---------------------------------------------------------------------------
# Pure-stdlib PNG encoding and drawing
# ---------------------------------------------------------------------------

PNG_SIGNATURE = b"\x89PNG\r\n\x1a\n"
MIN_DIM, MAX_W, MAX_H = 64, 4096, 2048


def _chunk(kind: bytes, data: bytes) -> bytes:
    return struct.pack(">I", len(data)) + kind + data + struct.pack(">I", zlib.crc32(kind + data) & 0xFFFFFFFF)


def encode_png(width: int, height: int, rgb: bytes | bytearray) -> bytes:
    """Encode 8-bit RGB rows (``width*height*3`` bytes) as a PNG."""
    stride = width * 3
    if len(rgb) != stride * height:
        raise ValueError("RGB buffer size does not match width*height*3")
    raw = b"".join(b"\x00" + bytes(rgb[y * stride:(y + 1) * stride]) for y in range(height))
    data = (PNG_SIGNATURE + _chunk(b"IHDR", struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0))
            + _chunk(b"IDAT", zlib.compress(raw, 6)) + _chunk(b"IEND", b""))
    png_dimensions(data)
    return data


def png_dimensions(data: bytes) -> tuple[int, int]:
    """Validate the PNG signature and IHDR; return ``(width, height)``."""
    if data[:8] != PNG_SIGNATURE or data[12:16] != b"IHDR":
        raise ValueError("Not a PNG")
    width, height = struct.unpack(">II", data[16:24])
    if not (1 <= width <= MAX_W and 1 <= height <= MAX_H):
        raise ValueError("PNG dimensions out of bounds")
    return width, height


def _atomic_write(path: str | os.PathLike, data: bytes) -> Path:
    target = Path(path).expanduser()
    target.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(prefix=f".{target.name}.", suffix=".tmp", dir=str(target.parent))
    try:
        with os.fdopen(fd, "wb") as fh:
            fh.write(data)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp, target)
    except BaseException:
        try:
            os.unlink(tmp)
        except OSError:
            pass
        raise
    return target


def _check_dims(width: int, height: int) -> tuple[int, int]:
    width, height = int(width), int(height)
    if not (MIN_DIM <= width <= MAX_W and MIN_DIM <= height <= MAX_H):
        raise ValueError(f"width must be {MIN_DIM}–{MAX_W} and height {MIN_DIM}–{MAX_H} pixels")
    return width, height


_MAGMA = ((0.0, (0, 0, 4)), (0.13, (28, 16, 68)), (0.25, (79, 18, 123)), (0.38, (129, 37, 129)),
          (0.5, (181, 54, 122)), (0.63, (229, 80, 100)), (0.75, (251, 135, 97)),
          (0.88, (254, 194, 135)), (1.0, (252, 253, 191)))


def colormap_lut() -> list[tuple[int, int, int]]:
    """256-entry magma-like perceptual colormap."""
    lut = []
    for i in range(256):
        t = i / 255
        for (t0, c0), (t1, c1) in zip(_MAGMA, _MAGMA[1:]):
            if t0 <= t <= t1:
                u = (t - t0) / (t1 - t0)
                lut.append(tuple(int(round(a + u * (b - a))) for a, b in zip(c0, c1)))
                break
    return lut


# 3x5 bitmap font, rows top to bottom.
_FONT_ROWS = {
    "0": "111101101101111", "1": "010110010010111", "2": "111001111100111", "3": "111001111001111",
    "4": "101101111001001", "5": "111100111001111", "6": "111100111101111", "7": "111001001010010",
    "8": "111101111101111", "9": "111101111001111", "A": "010101111101101", "B": "110101110101110",
    "C": "011100100100011", "D": "110101101101110", "E": "111100110100111", "F": "111100110100100",
    "G": "011100101101011", "H": "101101111101101", "I": "111010010010111", "J": "001001001101010",
    "K": "101101110101101", "L": "100100100100111", "M": "101111111101101", "N": "110101101101101",
    "O": "010101101101010", "P": "110101110100100", "Q": "010101101110011", "R": "110101110101101",
    "S": "011100111001110", "T": "111010010010010", "U": "101101101101111", "V": "101101101101010",
    "W": "101101111111101", "X": "101101010101101", "Y": "101101010010010", "Z": "111001010100111",
    " ": "000000000000000", ".": "000000000000010", "-": "000000111000000", "+": "000010111010000",
    ":": "000010000010000", "%": "101001010100101", "/": "001001010100100", "_": "000000000000111",
    "(": "010100100100010", ")": "010001001001010",
}


class _Canvas:
    """Minimal RGB raster with clipped, alpha-blended primitives."""

    def __init__(self, width: int, height: int, bg: tuple[int, int, int] = (0, 0, 0),
                 data: bytes | None = None):
        self.w, self.h = width, height
        self.buf = bytearray(data) if data is not None else bytearray(bytes(bg) * (width * height))

    def rect(self, x0: float, y0: float, x1: float, y1: float, color, alpha: float = 1.0) -> None:
        x0, x1 = max(0, int(round(min(x0, x1)))), min(self.w, int(round(max(x0, x1))))
        y0, y1 = max(0, int(round(min(y0, y1)))), min(self.h, int(round(max(y0, y1))))
        if x1 <= x0 or y1 <= y0:
            return
        if alpha >= 1.0:
            row = bytes(color) * (x1 - x0)
            for y in range(y0, y1):
                start = (y * self.w + x0) * 3
                self.buf[start:start + len(row)] = row
            return
        a, b = alpha, 1 - alpha
        buf = self.buf
        for y in range(y0, y1):
            for i in range((y * self.w + x0) * 3, (y * self.w + x1) * 3, 3):
                buf[i] = int(buf[i] * b + color[0] * a)
                buf[i + 1] = int(buf[i + 1] * b + color[1] * a)
                buf[i + 2] = int(buf[i + 2] * b + color[2] * a)

    def line(self, x0: float, y0: float, x1: float, y1: float, color, thick: int = 1, alpha: float = 1.0) -> None:
        steps = int(max(abs(x1 - x0), abs(y1 - y0))) + 1
        half = thick / 2
        for i in range(steps + 1):
            t = i / steps
            x, y = x0 + (x1 - x0) * t, y0 + (y1 - y0) * t
            self.rect(x - half, y - half, x + half, y + half, color, alpha)

    def text(self, x: float, y: float, s: str, color, scale: int = 2) -> None:
        cx = int(x)
        for ch in s.upper():
            rows = _FONT_ROWS.get(ch, _FONT_ROWS[" "])
            for r in range(5):
                for c in range(3):
                    if rows[r * 3 + c] == "1":
                        self.rect(cx + c * scale, y + r * scale, cx + (c + 1) * scale, y + (r + 1) * scale, color)
            cx += 4 * scale

    @staticmethod
    def text_width(s: str, scale: int = 2) -> int:
        return len(s) * 4 * scale - scale

    def png(self) -> bytes:
        return encode_png(self.w, self.h, self.buf)


def _finish(png: bytes, out_path: str | os.PathLike | None, return_base64: bool,
            extra: dict[str, Any]) -> dict[str, Any]:
    width, height = png_dimensions(png)
    out: dict[str, Any] = {"width": width, "height": height, "bytes": len(png), "mime_type": "image/png", **extra}
    if out_path is not None:
        out["path"] = str(_atomic_write(out_path, png))
    if return_base64 or out_path is None:
        out["base64"] = base64.b64encode(png).decode("ascii")
    return out


def _freq_label(f: float) -> str:
    return f"{f / 1000:g}K" if f >= 1000 else f"{f:g}"


def _time_label(t: float, step: float) -> str:
    if step < 1:
        return f"{t:.1f}"
    return f"{int(t // 60)}:{int(t % 60):02d}"


def _time_step(seconds: float) -> float:
    for step in (0.5, 1, 2, 5, 10, 15, 30, 60, 120, 300):
        if seconds / step <= 10:
            return step
    return 600.0


_LEFT, _BOTTOM = 36, 16
_BG = (14, 14, 20)
_GRID = (200, 200, 210)
_TEXT = (190, 190, 200)


def render_spectrogram_png(audio: str | os.PathLike, out_path: str | os.PathLike | None = None, *,
                           width: int = 1024, height: int = 384, min_hz: float = 25.0,
                           max_hz: float = 18000.0, db_range: float = 90.0,
                           markers: Sequence[Any] | None = None,
                           return_base64: bool = False) -> dict[str, Any]:
    """Log-frequency spectrogram of a WAV as a 24-bit PNG (magma-like colours).

    Gridlines mark 50 Hz…10 kHz and time; ``markers`` (seconds) draw cyan
    section lines. Writes ``out_path`` atomically when given; returns
    ``base64`` when asked or when there is no ``out_path``. Silent or very
    short audio renders black instead of failing.
    """
    import numpy as np

    width, height = _check_dims(width, height)
    min_hz, max_hz, db_range = (_finite(min_hz, "min_hz"), _finite(max_hz, "max_hz"),
                                _finite(db_range, "db_range"))
    if not 10 <= min_hz < max_hz:
        raise ValueError("Need 10 <= min_hz < max_hz")
    if not 20 <= db_range <= 160:
        raise ValueError("db_range must be 20–160 dB")
    x, rate = _read_audio(audio)
    mono = x.mean(axis=1)
    del x
    n = len(mono)
    seconds = n / rate
    max_hz = min(max_hz, rate / 2 * 0.999)
    if max_hz <= min_hz:
        raise ValueError("max_hz must exceed min_hz below Nyquist")
    pw, ph = width - _LEFT, height - _BOTTOM
    n_fft = 4096 if rate >= 32000 else 2048
    n_fft = min(n_fft, max(256, 2 ** int(math.floor(math.log2(max(n, 256))))))
    silent = max(float(mono.max()), -float(mono.min())) < 1e-9
    padded = np.pad(mono, (n_fft // 2, n_fft // 2))
    del mono
    starts = np.linspace(0, max(0, n - 1), pw).astype(np.int64)
    window = np.hanning(n_fft)
    freqs = np.fft.rfftfreq(n_fft, 1 / rate)
    edges = np.exp(np.linspace(math.log(max_hz), math.log(min_hz), ph + 1))  # top row first
    hi_e, lo_e = edges[:-1], edges[1:]
    lo_idx = np.searchsorted(freqs, lo_e)
    hi_idx = np.searchsorted(freqs, hi_e)
    counts = hi_idx - lo_idx
    nearest = np.clip(np.round(np.sqrt(lo_e * hi_e) / (rate / n_fft)).astype(np.int64), 0, len(freqs) - 1)
    image = np.zeros((ph, pw))
    for c0 in range(0, pw, 256):
        idx = starts[c0:c0 + 256, None] + np.arange(n_fft)[None, :]
        spec = np.abs(np.fft.rfft(padded[idx] * window, axis=1)) ** 2
        cs = np.concatenate([np.zeros((spec.shape[0], 1)), np.cumsum(spec, axis=1)], axis=1)
        mean = (cs[:, hi_idx] - cs[:, lo_idx]) / np.maximum(counts, 1)
        mean = np.where(counts > 0, mean, spec[:, nearest])
        image[:, c0:c0 + 256] = mean.T
    if silent:
        norm = np.zeros_like(image)
    else:
        db = 10 * np.log10(np.maximum(image, 1e-30))
        top = float(db.max())
        norm = np.clip((db - (top - db_range)) / db_range, 0.0, 1.0)
    norm = np.nan_to_num(norm, nan=0.0)
    lut = np.array(colormap_lut(), dtype=np.uint8)
    rgb = np.empty((height, width, 3), dtype=np.uint8)
    rgb[:] = _BG
    rgb[:ph, _LEFT:] = lut[(norm * 255).astype(np.uint8)]
    canvas = _Canvas(width, height, data=rgb.tobytes())

    span = math.log(max_hz / min_hz)
    for f in (50, 100, 200, 500, 1000, 2000, 5000, 10000):
        if min_hz < f < max_hz:
            y = (math.log(max_hz / f) / span) * ph
            canvas.rect(_LEFT, y, width, y + 1, _GRID, 0.28)
            label = _freq_label(f)
            canvas.text(_LEFT - 3 - _Canvas.text_width(label), max(0, min(ph - 10, y - 5)), label, _TEXT)
    if seconds > 0:
        step = _time_step(seconds)
        t = 0.0
        while t <= seconds + 1e-9:
            xpix = _LEFT + t / seconds * (pw - 1)
            canvas.rect(xpix, 0, xpix + 1, ph, _GRID, 0.18)
            label = _time_label(t, step)
            lx = min(width - _Canvas.text_width(label), max(0, xpix - _Canvas.text_width(label) / 2))
            canvas.text(lx, ph + 3, label, _TEXT)
            t += step
        for m in markers or ():
            mt, _ = _marker_time(m)
            if 0 <= mt <= seconds:
                xpix = _LEFT + mt / seconds * (pw - 1)
                canvas.rect(xpix, 0, xpix + 2, ph, (90, 220, 255), 0.85)
    return _finish(canvas.png(), out_path, return_base64,
                   {"seconds": round(seconds, 3), "sample_rate": rate, "min_hz": min_hz,
                    "max_hz": round(max_hz, 1), "db_range": db_range, "silent": silent})


def render_section_comparison_png(analysis: dict[str, Any] | str | os.PathLike,
                                  out_path: str | os.PathLike | None = None, *, width: int = 1024,
                                  height: int = 400, return_base64: bool = False,
                                  **analyze_kwargs: Any) -> dict[str, Any]:
    """Section energy bars, loudness envelopes and per-section deltas as a PNG.

    ``analysis`` is the result of :func:`analyze_sections` (or a WAV path, then
    ``analyze_kwargs`` go to it). Orange is the mix, cyan the reference. The
    bottom strip shows mix-minus-reference energy per section (green up, red
    down), or each section against the mix's mean energy when there is no
    reference. Grid lines sit at energy 25/50/75/100.
    """
    width, height = _check_dims(width, height)
    if not isinstance(analysis, dict):
        analysis = analyze_sections(analysis, **analyze_kwargs)
    sections = analysis.get("sections") or []
    if not sections:
        raise ValueError("analysis has no sections")
    ref = analysis.get("reference") or None
    ref_sections = (ref or {}).get("sections") or []
    seconds = max(float(analysis.get("seconds") or 0), float((ref or {}).get("seconds") or 0),
                  float(sections[-1]["end_sec"]))
    seconds = seconds or 1.0
    canvas = _Canvas(width, height, _BG)
    pw = width - _LEFT - 4
    plot_h = height - _BOTTOM
    top_h = int(plot_h * 0.68)
    strip_y0 = top_h + 6
    strip_h = plot_h - strip_y0
    mix_col, ref_col = (255, 150, 60), (80, 210, 255)

    def xpix(t: float) -> float:
        return _LEFT + max(0.0, min(1.0, t / seconds)) * pw

    def ypix(score: float) -> float:
        return 4 + (1 - max(0.0, min(100.0, score)) / 100) * (top_h - 4)

    for g in (25, 50, 75, 100):
        y = ypix(g)
        canvas.rect(_LEFT, y, _LEFT + pw, y + 1, _GRID, 0.15)
        canvas.text(_LEFT - 3 - _Canvas.text_width(str(g)), max(0, y - 5), str(g), _TEXT)
    for s in ref_sections:
        canvas.rect(xpix(s["start_sec"]), ypix(s["energy_score"]), xpix(s["end_sec"]), top_h, ref_col, 0.18)
        canvas.rect(xpix(s["start_sec"]), ypix(s["energy_score"]), xpix(s["end_sec"]),
                    ypix(s["energy_score"]) + 2, ref_col, 0.9)
    for s in sections:
        x0, x1 = xpix(s["start_sec"]), xpix(s["end_sec"])
        canvas.rect(x0 + 1, ypix(s["energy_score"]), x1 - 1, top_h, mix_col, 0.38)
        canvas.rect(x0, 0, x0 + 1, plot_h, _GRID, 0.35)
        label = str(s.get("label", ""))[:14]
        if _Canvas.text_width(label) < (x1 - x0) - 6:
            canvas.text(x0 + 4, 6, label, (235, 235, 240))

    def envelope(info: dict[str, Any] | None, color) -> None:
        env = (info or {}).get("envelope") or {}
        values = env.get("lufs") or []
        hop, start = float(env.get("hop_sec") or 0.5), float(env.get("start_sec") or 0.4)
        prev = None
        for i, v in enumerate(values):
            pt = (xpix(start + i * hop), ypix((float(v) + 50) * 2))  # -50 LUFS -> 0, 0 LUFS -> 100
            if prev is not None:
                canvas.line(prev[0], prev[1], pt[0], pt[1], color, 2)
            prev = pt

    envelope(ref, ref_col)
    envelope(analysis, mix_col)

    # Delta strip.
    zero = strip_y0 + strip_h / 2
    canvas.rect(_LEFT, strip_y0, _LEFT + pw, strip_y0 + strip_h, (24, 24, 32))
    canvas.rect(_LEFT, zero, _LEFT + pw, zero + 1, _GRID, 0.5)
    if ref_sections:
        deltas = [(s, s["energy_score"] - r["energy_score"]) for s, r in zip(sections, ref_sections)]
        canvas.text(_LEFT + 4, strip_y0 + 3, "MIX - REF", _TEXT)
    else:
        mean = sum(s["energy_score"] for s in sections) / len(sections)
        deltas = [(s, s["energy_score"] - mean) for s in sections]
        canvas.text(_LEFT + 4, strip_y0 + 3, "VS MEAN", _TEXT)
    for s, d in deltas:
        h = max(-1.0, min(1.0, d / 30)) * (strip_h / 2 - 2)
        x0, x1 = xpix(s["start_sec"]) + 3, xpix(s["end_sec"]) - 3
        color = (90, 220, 120) if d >= 0 else (240, 80, 80)
        canvas.rect(x0, zero - max(h, 0), x1, zero - min(h, 0) + 1, color, 0.9)

    step = _time_step(seconds)
    t = 0.0
    while t <= seconds + 1e-9:
        label = _time_label(t, step)
        lx = min(width - _Canvas.text_width(label), max(0, xpix(t) - _Canvas.text_width(label) / 2))
        canvas.text(lx, plot_h + 3, label, _TEXT)
        t += step
    return _finish(canvas.png(), out_path, return_base64,
                   {"sections": len(sections), "reference_sections": len(ref_sections),
                    "seconds": round(seconds, 3)})
