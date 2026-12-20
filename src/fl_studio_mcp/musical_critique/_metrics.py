"""Headroom / digital clipping honesty and reference tonal/width deficit metrics.

Heavy optional audio dependencies (``numpy``) are imported strictly lazily inside
functions so importing ``fl_studio_mcp.musical_critique`` stays dependency-free.
"""

from __future__ import annotations

import math
from typing import Any

from ._phase_groove import _clamp, _rf

_BAND_EDGES_HZ: tuple[tuple[str, float, float], ...] = (
    ("sub", 20.0, 80.0),
    ("bass", 80.0, 200.0),
    ("low_mid", 200.0, 600.0),
    ("mid", 600.0, 2500.0),
    ("high_mid", 2500.0, 6000.0),
    ("air", 6000.0, 16000.0),
)


def _count_clip_runs(abs_channel: Any, threshold: float = 0.999, min_run: int = 3) -> tuple[int, int]:
    """Count consecutive sample runs at or above ``threshold`` (flat-top PCM rail clipping)."""
    import numpy as np

    clipped = abs_channel >= threshold
    if not np.any(clipped):
        return 0, 0
    padded = np.concatenate(([False], clipped, [False]))
    changes = np.flatnonzero(padded[1:] != padded[:-1])
    starts = changes[0::2]
    ends = changes[1::2]
    lengths = ends - starts
    qual = lengths[lengths >= min_run]
    return int(qual.size), int(np.sum(qual)) if qual.size else 0


def _measure_true_peak_linear(arr: Any, sr: int) -> float:
    """Compute 4x oversampled BS.1770 true-peak linear magnitude in bounded blocks."""
    import numpy as np

    n_frames = int(arr.shape[0])
    if n_frames < 4 or sr < 4000:
        return float(np.max(np.abs(arr))) if arr.size else 0.0
    try:
        from scipy import signal
    except ImportError:
        return float(np.max(np.abs(arr))) if arr.size else 0.0

    safe = np.where(np.abs(arr) < 1e-30, 0.0, arr)
    blocksize = max(4096, min(n_frames, int(sr * 2)))
    if n_frames <= blocksize:
        with np.errstate(divide="ignore", over="ignore", invalid="ignore"):
            up = signal.resample_poly(safe, 4, 1, axis=0)
        return float(np.max(np.abs(up))) if up.size else 0.0

    tp = 0.0
    tail = np.empty((0, safe.shape[1]), dtype=np.float64)
    for start in range(0, n_frames, blocksize):
        chunk = safe[start : start + blocksize]
        joined = np.concatenate([tail, chunk], axis=0) if tail.size else chunk
        with np.errstate(divide="ignore", over="ignore", invalid="ignore"):
            up = signal.resample_poly(joined, 4, 1, axis=0)
        left = max(0, len(tail) - 32) * 4
        is_last = (start + len(chunk)) >= n_frames
        right = len(up) if is_last else len(up) - 32 * 4
        if right > left:
            tp = max(tp, float(np.max(np.abs(up[left:right]))))
        tail = joined[-64:]
    return tp


def measure_clipping_and_headroom(raw_audio: Any, sr: int) -> dict[str, Any]:
    """Measure raw sample peak, 4x true peak (dBTP), float overs (> 0 dBFS), and hard-clipped PCM rails.

    Returns calibrated ``score_penalty``, hard ``score_cap`` (guaranteeing +0.5 dBFS / dBTP or
    higher clipping cannot score above 75/100 and catching inter-sample overs > -0.1 dBTP),
    and actionable issues.
    """
    import numpy as np

    arr = np.asarray(raw_audio, dtype=np.float64)
    if arr.size == 0:
        return {
            "peak_linear": 0.0,
            "peak_dbfs": -120.0,
            "true_peak_dbtp": -120.0,
            "rms_dbfs": -120.0,
            "crest_db": 0.0,
            "overs_samples": 0,
            "overs_ratio": 0.0,
            "clipped_runs": 0,
            "clipped_samples": 0,
            "is_clipping": False,
            "score_penalty": 0.0,
            "score_cap": 100.0,
            "issues": [],
        }

    if arr.ndim == 1:
        arr = arr[:, None]
    elif arr.ndim == 2:
        arr = arr[:, :2]
    arr = np.nan_to_num(arr, nan=0.0, posinf=0.0, neginf=0.0)

    abs_arr = np.abs(arr)
    peak_linear = float(np.max(abs_arr)) if abs_arr.size else 0.0
    true_peak_linear = max(peak_linear, _measure_true_peak_linear(arr, sr)) if peak_linear > 1e-12 else 0.0
    rms_linear = float(np.sqrt(np.mean(arr * arr))) if arr.size else 0.0
    peak_dbfs = 20.0 * math.log10(peak_linear) if peak_linear > 1e-12 else -120.0
    true_peak_dbtp = 20.0 * math.log10(true_peak_linear) if true_peak_linear > 1e-12 else -120.0
    rms_dbfs = 20.0 * math.log10(rms_linear) if rms_linear > 1e-12 else -120.0
    crest_db = max(0.0, peak_dbfs - rms_dbfs) if peak_linear > 1e-12 and rms_linear > 1e-12 else 0.0

    total_samples = max(1, int(abs_arr.size))
    overs_samples = int(np.sum(abs_arr > 1.0))
    overs_ratio = overs_samples / float(total_samples)

    clipped_runs = 0
    clipped_samples = 0
    for ch in range(arr.shape[1]):
        runs, samps = _count_clip_runs(abs_arr[:, ch], threshold=0.999, min_run=3)
        clipped_runs += runs
        clipped_samples += samps
    clipped_ratio = clipped_samples / float(total_samples)

    is_clipping = False
    score_penalty = 0.0
    score_cap = 100.0
    issues: list[dict[str, Any]] = []
    eff_peak_db = max(peak_dbfs, true_peak_dbtp)

    if peak_dbfs > 0.0 or overs_samples > 0 or true_peak_dbtp > 0.0:
        is_clipping = True
        intersample_only = (peak_dbfs <= 0.0 and overs_samples == 0 and true_peak_dbtp > 0.0)
        severity = "high" if (eff_peak_db >= 0.3 or overs_ratio >= 0.001) else "medium"
        score_penalty = min(45.0, 12.0 + 4.5 * max(0.0, eff_peak_db) + min(15.0, overs_ratio * 200.0))
        if eff_peak_db >= 3.0:
            score_cap = max(55.0, 75.0 - (eff_peak_db - 3.0) * 3.0)
        elif eff_peak_db >= 0.5:
            score_cap = 75.0
        else:
            score_cap = 80.0
        if intersample_only:
            msg = (
                f"Inter-sample true-peak clipping detected: true peak reaches {true_peak_dbtp:+.2f} dBTP "
                f"(sample peak {peak_dbfs:+.2f} dBFS). Pull down master/bus gain or "
                f"insert a true-peak limiter with ceiling <= -1.0 dBTP."
            )
        else:
            msg = (
                f"Digital clipping detected: peak reaches {peak_dbfs:+.2f} dBFS "
                f"(true peak {true_peak_dbtp:+.2f} dBTP, {overs_samples} sample(s) over 0 dBFS). "
                f"Pull down master/bus gain or insert a true-peak limiter with ceiling <= -1.0 dBTP."
            )
        issues.append({
            "severity": severity,
            "category": "digital_clipping",
            "message": msg,
            "bar": None,
            "time_sec": 0.0,
            "metric": {
                "peak_dbfs": _rf(peak_dbfs, 2),
                "true_peak_dbtp": _rf(true_peak_dbtp, 2),
                "overs_samples": overs_samples,
                "overs_ratio": _rf(overs_ratio, 5),
                "clipped_runs": clipped_runs,
                "intersample_overs": bool(intersample_only),
            },
        })
    elif clipped_runs >= 5:
        is_clipping = True
        score_penalty = min(35.0, 15.0 + min(20.0, clipped_ratio * 300.0))
        score_cap = 74.0
        issues.append({
            "severity": "high",
            "category": "digital_clipping",
            "message": (
                f"Hard PCM rail clipping detected: peak {peak_dbfs:+.2f} dBFS "
                f"(true peak {true_peak_dbtp:+.2f} dBTP) with {clipped_runs} flat-top clipped runs "
                f"({clipped_samples} samples at >= -0.01 dBFS). "
                f"Back off limiter drive/bus gain and leave >= 1.0 dB true-peak headroom."
            ),
            "bar": None,
            "time_sec": 0.0,
            "metric": {
                "peak_dbfs": _rf(peak_dbfs, 2),
                "true_peak_dbtp": _rf(true_peak_dbtp, 2),
                "overs_samples": overs_samples,
                "clipped_runs": clipped_runs,
                "clipped_samples": clipped_samples,
            },
        })
    elif peak_dbfs > -0.1 or true_peak_dbtp > -0.1:
        is_clipping = eff_peak_db >= -0.02 or clipped_runs >= 3
        score_penalty = _clamp(6.0 + 40.0 * max(0.0, eff_peak_db + 0.1), 6.0, 12.0)
        score_cap = 88.0 if not is_clipping else 80.0
        issues.append({
            "severity": "medium",
            "category": "digital_clipping",
            "message": (
                f"Insufficient peak headroom: true peak is {true_peak_dbtp:+.2f} dBTP "
                f"(sample peak {peak_dbfs:+.2f} dBFS, > -0.10 dB ceiling), "
                f"risking inter-sample clipping on streaming codecs. Set master ceiling to -1.0 dBTP."
            ),
            "bar": None,
            "time_sec": 0.0,
            "metric": {
                "peak_dbfs": _rf(peak_dbfs, 2),
                "true_peak_dbtp": _rf(true_peak_dbtp, 2),
                "overs_samples": overs_samples,
                "clipped_runs": clipped_runs,
            },
        })

    return {
        "peak_linear": _rf(peak_linear, 5),
        "peak_dbfs": _rf(peak_dbfs, 2),
        "true_peak_dbtp": _rf(true_peak_dbtp, 2),
        "rms_dbfs": _rf(rms_dbfs, 2),
        "crest_db": _rf(crest_db, 2),
        "overs_samples": overs_samples,
        "overs_ratio": _rf(overs_ratio, 5),
        "clipped_runs": clipped_runs,
        "clipped_samples": clipped_samples,
        "is_clipping": bool(is_clipping),
        "score_penalty": _rf(score_penalty, 2),
        "score_cap": _rf(score_cap, 1),
        "issues": issues,
    }


def measure_tonal_and_width_profile(arr: Any, sr: int) -> dict[str, Any]:
    """Compute relative 6-band spectral energy (dB vs broadband) and stereo side/mid width."""
    import numpy as np

    arr_2d = np.asarray(arr, dtype=np.float64)
    if arr_2d.ndim == 1:
        arr_2d = arr_2d[:, None]
    n = arr_2d.shape[0]
    is_stereo = arr_2d.shape[1] >= 2
    if n < 64:
        return {
            "bands_db": {name: -90.0 for name, _lo, _hi in _BAND_EDGES_HZ},
            "width_ratio": 0.0,
            "side_energy_ratio": 0.0,
            "is_stereo": bool(is_stereo),
        }

    mono = 0.5 * (arr_2d[:, 0] + arr_2d[:, 1]) if is_stereo else arr_2d[:, 0]

    # Overlapped Hann-windowed power spectrum (sub-sample long files so runtime stays < 10 ms).
    n_fft = min(4096, 2 ** int(math.floor(math.log2(n))))
    n_fft = max(256, n_fft) if n >= 256 else max(64, n_fft)
    max_frames = 128
    avail = max(1, n - n_fft + 1)
    hop = max(n_fft // 2, avail // max_frames)
    win = np.hanning(n_fft)
    freqs = np.fft.rfftfreq(n_fft, 1.0 / float(sr))
    power_acc = np.zeros(len(freqs), dtype=np.float64)

    for start in range(0, max(1, n - n_fft + 1), hop):
        seg = mono[start : start + n_fft]
        if len(seg) < n_fft:
            seg = np.pad(seg, (0, n_fft - len(seg)))
        spec = np.fft.rfft(seg * win)
        power_acc += (spec.real * spec.real + spec.imag * spec.imag)

    nyq = 0.49 * float(sr)
    broad_mask = (freqs >= 20.0) & (freqs <= min(16000.0, nyq))
    total_p = float(np.sum(power_acc[broad_mask])) if np.any(broad_mask) else float(np.sum(power_acc))
    total_p = max(total_p, 1e-24)

    bands_db: dict[str, float] = {}
    for name, f_lo, f_hi in _BAND_EDGES_HZ:
        hi = min(f_hi, nyq)
        if hi <= f_lo:
            bands_db[name] = -90.0
            continue
        mask = (freqs >= f_lo) & (freqs < hi)
        bp = float(np.sum(power_acc[mask])) if np.any(mask) else 0.0
        rel_db = 10.0 * math.log10(max(bp / total_p, 1e-9))
        bands_db[name] = _rf(_clamp(rel_db, -90.0, 0.0), 2)

    width_ratio = 0.0
    side_energy_ratio = 0.0
    if is_stereo:
        mid_sig = 0.5 * (arr_2d[:, 0] + arr_2d[:, 1])
        side_sig = 0.5 * (arr_2d[:, 0] - arr_2d[:, 1])
        # Compute spectral mid/side above 150 Hz so mono sub doesn't mask stereo width,
        # falling back to broadband if all energy is below 150 Hz.
        mid_p_acc = np.zeros(len(freqs), dtype=np.float64)
        side_p_acc = np.zeros(len(freqs), dtype=np.float64)
        for start in range(0, max(1, n - n_fft + 1), hop):
            m_seg = mid_sig[start : start + n_fft]
            s_seg = side_sig[start : start + n_fft]
            if len(m_seg) < n_fft:
                m_seg = np.pad(m_seg, (0, n_fft - len(m_seg)))
                s_seg = np.pad(s_seg, (0, n_fft - len(s_seg)))
            ms = np.fft.rfft(m_seg * win)
            ss = np.fft.rfft(s_seg * win)
            mid_p_acc += ms.real * ms.real + ms.imag * ms.imag
            side_p_acc += ss.real * ss.real + ss.imag * ss.imag
        upper_mask = (freqs >= 150.0) & (freqs <= min(16000.0, nyq))
        m_hi = float(np.sum(mid_p_acc[upper_mask])) if np.any(upper_mask) else 0.0
        s_hi = float(np.sum(side_p_acc[upper_mask])) if np.any(upper_mask) else 0.0
        if m_hi + s_hi > 1e-18:
            m_p, s_p = m_hi, s_hi
        else:
            m_p = float(np.sum(mid_p_acc))
            s_p = float(np.sum(side_p_acc))
        if m_p + s_p > 1e-24:
            width_ratio = math.sqrt(s_p / max(m_p, 1e-18)) if m_p > 1e-18 else 2.0
            width_ratio = _clamp(width_ratio, 0.0, 2.0)
            side_energy_ratio = _clamp(s_p / (m_p + s_p), 0.0, 1.0)

    return {
        "bands_db": bands_db,
        "width_ratio": _rf(width_ratio, 3),
        "side_energy_ratio": _rf(side_energy_ratio, 3),
        "is_stereo": bool(is_stereo),
    }


def evaluate_reference_deficits(
    mix_profile: dict[str, Any],
    ref_profile: dict[str, Any],
) -> dict[str, Any]:
    """Compare mix tonal balance and stereo width against a reference to catch dullness & mono collapse."""
    mix_bands = mix_profile.get("bands_db") or {}
    ref_bands = ref_profile.get("bands_db") or {}
    band_deltas_db: dict[str, float] = {}
    for name, _lo, _hi in _BAND_EDGES_HZ:
        band_deltas_db[name] = _rf(float(mix_bands.get(name, -90.0)) - float(ref_bands.get(name, -90.0)), 2)

    air_delta_db = band_deltas_db.get("air", 0.0)
    high_mid_delta_db = band_deltas_db.get("high_mid", 0.0)
    sub_delta_db = band_deltas_db.get("sub", 0.0)
    ref_air = float(ref_bands.get("air", -90.0))
    ref_high_mid = float(ref_bands.get("high_mid", -90.0))
    ref_sub = float(ref_bands.get("sub", -90.0))

    mix_width = float(mix_profile.get("width_ratio", 0.0))
    ref_width = float(ref_profile.get("width_ratio", 0.0))
    width_delta = _rf(mix_width - ref_width, 3)

    issues: list[dict[str, Any]] = []
    score_penalty = 0.0
    score_cap = 100.0
    dull_flagged = False
    mono_flagged = False

    # 1. Severe top-end Air / High-Mid dullness compared to reference.
    if ref_air > -45.0 and air_delta_db <= -5.0:
        dull_flagged = True
        sev = "high" if air_delta_db <= -7.0 else "medium"
        pen = min(22.0, max(6.0, (-air_delta_db - 3.5) * 2.5))
        if ref_high_mid > -40.0 and high_mid_delta_db <= -5.0:
            pen += min(8.0, (-high_mid_delta_db - 4.0) * 1.5)
        score_penalty += pen
        if sev == "high":
            score_cap = min(score_cap, 82.0)
        issues.append({
            "severity": sev,
            "category": "dull_top_end",
            "message": (
                f"Top-end Air (6–16 kHz) is {air_delta_db:+.1f} dB below the reference "
                f"(high-mid {high_mid_delta_db:+.1f} dB): mix sounds dull and lacks sheen/clarity."
            ),
            "bar": None,
            "time_sec": 0.0,
            "metric": {
                "air_delta_db": air_delta_db,
                "high_mid_delta_db": high_mid_delta_db,
                "mix_air_db": _rf(float(mix_bands.get("air", -90.0)), 2),
                "reference_air_db": _rf(ref_air, 2),
            },
        })

    # 2. Severe stereo width / mono collapse compared to a wide stereo reference.
    if ref_width >= 0.22 and (mix_width <= 0.06 or width_delta <= -0.25):
        mono_flagged = True
        sev = "high" if (mix_width <= 0.05 and ref_width >= 0.25) else "medium"
        pen = min(18.0, 10.0 + max(0.0, ref_width - mix_width) * 16.0)
        score_penalty += pen
        if sev == "high":
            score_cap = min(score_cap, 82.0)
        issues.append({
            "severity": sev,
            "category": "mono_collapse",
            "message": (
                f"Stereo width collapsed relative to reference (side/mid width {mix_width:.2f} "
                f"vs reference {ref_width:.2f}, delta {width_delta:+.2f}): widen melodic/pad/FX buses."
            ),
            "bar": None,
            "time_sec": 0.0,
            "metric": {
                "mix_width_ratio": _rf(mix_width, 3),
                "reference_width_ratio": _rf(ref_width, 3),
                "width_delta": width_delta,
            },
        })

    # 3. Severe sub-bass deficit vs reference with strong sub.
    if ref_sub > -35.0 and sub_delta_db <= -8.0:
        pen = min(10.0, (-sub_delta_db - 6.0) * 1.2)
        score_penalty += pen
        issues.append({
            "severity": "medium",
            "category": "thin_low_end",
            "message": (
                f"Sub-bass (20–80 Hz) is {sub_delta_db:+.1f} dB below the reference: "
                f"mix lacks low-end weight compared to target."
            ),
            "bar": None,
            "time_sec": 0.0,
            "metric": {
                "sub_delta_db": sub_delta_db,
                "mix_sub_db": _rf(float(mix_bands.get("sub", -90.0)), 2),
                "reference_sub_db": _rf(ref_sub, 2),
            },
        })

    if (dull_flagged and mono_flagged) or score_penalty >= 18.0:
        score_cap = min(score_cap, 74.0)

    return {
        "band_deltas_db": band_deltas_db,
        "air_delta_db": air_delta_db,
        "high_mid_delta_db": high_mid_delta_db,
        "sub_delta_db": sub_delta_db,
        "width_ratio": _rf(mix_width, 3),
        "reference_width_ratio": _rf(ref_width, 3),
        "width_delta": width_delta,
        "score_penalty": _rf(score_penalty, 2),
        "score_cap": _rf(score_cap, 1),
        "issues": issues,
    }
