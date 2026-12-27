"""File-based BS.1770 loudness and stereo measurements. Audio extras load on demand."""

from __future__ import annotations

import math
import os
from pathlib import Path
from typing import Any

BANDS = (("Sub", 20, 60, 40), ("Bass", 60, 250, 120), ("Low-Mid", 250, 500, 350),
         ("Mid", 500, 2000, 1000), ("High-Mid", 2000, 6000, 3500), ("Air", 6000, 20000, 10000))

# Industry streaming, club, and broadcast delivery specifications.
DELIVERY_TARGETS: dict[str, dict[str, Any]] = {
    "spotify": {
        "label": "Spotify",
        "kind": "streaming",
        "target_lufs": -14.0,
        "max_true_peak_dbtp": -1.0,
        "lra_range": (3.0, 14.0),
    },
    "apple_music": {
        "label": "Apple Music (Sound Check)",
        "kind": "streaming",
        "target_lufs": -16.0,
        "max_true_peak_dbtp": -1.0,
        "lra_range": (4.0, 15.0),
    },
    "youtube": {
        "label": "YouTube",
        "kind": "streaming",
        "target_lufs": -14.0,
        "max_true_peak_dbtp": -1.0,
        "lra_range": (3.0, 15.0),
    },
    "tidal_amazon": {
        "label": "Tidal / Amazon Music",
        "kind": "streaming",
        "target_lufs": -14.0,
        "max_true_peak_dbtp": -1.0,
        "lra_range": (3.0, 15.0),
    },
    "club_dj": {
        "label": "Club / DJ Master",
        "kind": "club",
        "target_lufs": -8.0,
        "max_true_peak_dbtp": -0.5,
        "lra_range": (2.0, 9.0),
    },
    "broadcast_sync": {
        "label": "Broadcast / TV Sync (EBU R128 / ATSC A/85)",
        "kind": "broadcast",
        "target_lufs": -24.0,
        "max_true_peak_dbtp": -2.0,
        "lra_range": (4.0, 18.0),
    },
    "vinyl": {
        "label": "Vinyl Master (Lathe Cutting)",
        "kind": "vinyl",
        "target_lufs": -14.0,
        "lufs_range": (-16.0, -12.0),
        "max_true_peak_dbtp": -1.5,
        "lra_range": (5.0, 18.0),
    },
}


def _db(power):
    return 10 * math.log10(power) if power > 0 else None


def _k_filter(rate):
    # BS.1770 shelf and RLB high-pass. The RLB numerator is unity at 48 kHz
    # before denominator normalization, as in the ITU reference coefficients.
    k = math.tan(math.pi * 1681.974450955533 / rate)
    q = 0.7071752369554196
    vh = 10 ** (3.999843853973347 / 20)
    vb = vh ** 0.4996667741545416
    a = 1 + k/q + k*k
    shelf = [(vh + vb*k/q + k*k)/a, 2*(k*k-vh)/a, (vh-vb*k/q+k*k)/a,
             1, 2*(k*k-1)/a, (1-k/q+k*k)/a]
    k = math.tan(math.pi * 38.13547087602444 / rate)
    q = 0.5003270373238773
    a = 1 + k/q + k*k
    return [shelf, [1, -2, 1, 1, 2*(k*k-1)/a, (1-k/q+k*k)/a]]


def _windows(energies, count):
    import numpy as np
    if len(energies) < count:
        return np.empty(0)
    return np.convolve(energies, np.ones(count) / count, mode="valid")


def _gated(power, relative_lu):
    import numpy as np
    absolute = power[power >= 10 ** ((-70 + 0.691)/10)]
    if not len(absolute):
        return absolute
    return absolute[absolute >= np.mean(absolute) * 10 ** (relative_lu/10)]


def downmix_to_stereo(data: Any, *, keep_mono: bool = False, normalize: str = "constant") -> Any:
    """Fold multichannel audio to stereo without dropping Center/LFE/Surround channels.

    * Mono (1D or `(N, 1)`): returned as `(N, 1)` when ``keep_mono=True`` else duplicated to `(N, 2)`.
    * Stereo (`(N, 2)`): returned unchanged.
    * 5.1 Surround (`(N, 6)` in standard `[L, R, C, LFE, Ls, Rs]` order): gain-normalized
      ITU-R BS.775 fold-down (`L' = L + 0.7071*C + 0.5*LFE + 0.7071*Ls`,
      `R' = R + 0.7071*C + 0.5*LFE + 0.7071*Rs`).
    * Arbitrary `> 2` channels: gain-normalized even/odd fold-down (with any final unpaired
      odd channel folded symmetrically into both L and R at `-3 dB` / `0.7071`).
    * ``normalize="constant"`` (default, safe for block streaming) divides by the L1 weight sum;
      ``normalize="peak"`` preserves unity L/R gain when peak `<= 1.0` and scales down only if clipping.
    """
    import numpy as np

    if normalize not in ("constant", "peak"):
        raise ValueError(f"normalize must be 'constant' or 'peak', got {normalize!r}")
    arr = np.asarray(data)
    out_dtype = arr.dtype if np.issubdtype(arr.dtype, np.floating) else np.float64
    if arr.ndim == 1:
        if keep_mono:
            return arr[:, None]
        return np.column_stack((arr, arr)).astype(out_dtype, copy=False)
    if arr.ndim != 2:
        raise ValueError(f"Expected 1D or 2D audio array, got shape {arr.shape}")
    ch = int(arr.shape[1])
    if ch < 1:
        raise ValueError("Audio array must have at least 1 channel")
    if ch == 1:
        return arr if keep_mono else np.repeat(arr, 2, axis=1)
    if ch == 2:
        return arr

    work = arr.astype(np.float64, copy=False)
    c_w = 1.0 / math.sqrt(2.0)  # 0.70710678... (-3.01 dB)
    if ch == 6:
        # ITU-R BS.775 5.1 fold-down: [L, R, C, LFE, Ls, Rs]
        lfe_w = 0.5
        s_w = c_w
        left = work[:, 0] + c_w * work[:, 2] + lfe_w * work[:, 3] + s_w * work[:, 4]
        right = work[:, 1] + c_w * work[:, 2] + lfe_w * work[:, 3] + s_w * work[:, 5]
        norm = 1.0 + c_w + lfe_w + s_w
    elif ch % 2 == 0:
        left = work[:, 0::2].sum(axis=1)
        right = work[:, 1::2].sum(axis=1)
        norm = float(ch // 2)
    else:
        n_pairs = ch // 2
        left = work[:, 0 : ch - 1 : 2].sum(axis=1) + c_w * work[:, -1]
        right = work[:, 1 : ch - 1 : 2].sum(axis=1) + c_w * work[:, -1]
        norm = float(n_pairs) + c_w

    stereo = np.column_stack((left, right))
    if normalize == "constant":
        stereo /= norm
    elif stereo.size:
        peak = float(np.max(np.abs(stereo)))
        if peak > 1.0:
            stereo /= peak
    return stereo.astype(out_dtype, copy=False)


def measure(path: str) -> dict:
    """Measure mono, stereo, or multichannel programme audio in bounded blocks. Undefined values are JSON null."""
    return _measure(path, full=True, stereo=True)


def preview_levels(path: str, *, stereo: bool) -> dict:
    """Read the entire written file, computing only the meters displayed by a preview."""
    return _measure(path, full=False, stereo=stereo)


def _measure(path: str, *, full: bool, stereo: bool) -> dict:
    import numpy as np
    import soundfile as sf
    from scipy import signal

    p = Path(path)
    if p.is_file() and p.stat().st_size == 0:
        raise ValueError(f"Audio file is empty: {path}")

    try:
        with sf.SoundFile(path) as source:
            rate, source_channels, frames = source.samplerate, source.channels, source.frames
            if source_channels < 1 or not frames or rate < 4000:
                raise ValueError("Expected nonempty audio at 4 kHz or above")
            channels = 2 if source_channels > 2 else source_channels
            hop = round(rate / 10)
            k_filter = np.asarray(_k_filter(rate))
            low_filter = signal.butter(4, 200, fs=rate, output="sos")
            sub_filter = signal.butter(4, [20, 150], btype="bandpass", fs=rate, output="sos")
            k_state = np.zeros((2, 2, channels))
            low_state = np.zeros((len(low_filter), 2, channels))
            sub_state = np.zeros((len(sub_filter), 2, channels))
            sums = np.zeros((3, 2))
            squares = np.zeros((3, 2))
            products = np.zeros(3)
            mid_sq = 0.0
            side_sq = 0.0
            energy = []
            bands = np.zeros(len(BANDS))
            sample_peak = true_peak = total_power = 0.0
            total_frames = 0
            tail = np.empty((0, channels))
            blocksize = hop * 20
            for x in source.blocks(blocksize=blocksize, dtype="float64", always_2d=True):
                if not np.isfinite(x).all():
                    raise ValueError("Audio contains non-finite samples")
                if source_channels > 2:
                    x = downmix_to_stereo(x, keep_mono=True)
                total_frames += len(x)
                sample_peak = max(sample_peak, float(np.abs(x).max()))
                if full:
                    total_power += np.sum(x*x)
                weighted, k_state = signal.sosfilt(k_filter, x, axis=0, zi=k_state)
                # There are at most two channels here, including after downmix.
                np.square(weighted, out=weighted)
                power = weighted[:, 0]
                if channels == 2:
                    power = power + weighted[:, 1]
                complete = len(power) // hop * hop
                energy.extend(power[:complete].reshape(-1, hop).mean(axis=1))
                if stereo:
                    low, low_state = signal.sosfilt(low_filter, x, axis=0, zi=low_state)
                    series = [x, low]
                    if full:
                        sub, sub_state = signal.sosfilt(sub_filter, x, axis=0, zi=sub_state)
                        series.append(sub)
                    with np.errstate(divide="ignore", over="ignore", invalid="ignore"):
                        for i, values in enumerate(series):
                            lr = values[:, [0, -1]]
                            lr_safe = np.where(np.abs(lr) < 1e-30, 0.0, lr)
                            sums[i] += lr_safe.sum(axis=0)
                            squares[i] += (lr_safe * lr_safe).sum(axis=0)
                            products[i] += float(np.dot(lr_safe[:, 0], lr_safe[:, 1]))
                            if full and i == 0:
                                mid_sq += float(np.sum((lr_safe[:, 0] + lr_safe[:, 1]) ** 2))
                                side_sq += float(np.sum((lr_safe[:, 0] - lr_safe[:, 1]) ** 2))

                # Include filter context on both sides of each internal block boundary.
                is_first = len(tail) == 0
                joined = np.concatenate([tail, x])
                up = signal.resample_poly(np.ascontiguousarray(joined.T), 4, 1, axis=-1, padtype="edge").T
                # At true file boundaries only (not internal overlapping blocks), compare edge-
                # padded and zero-padded 16-sample margins so neither DC/loop step jumps (+1.09 dB)
                # nor DC-to-Nyquist/2 transitions (+0.38 dB) create false boundary Gibbs peaks.
                margin_in = min(len(joined), 64)
                margin_up = min(len(up), 16 * 4)
                if is_first and margin_in > 0 and margin_up > 0:
                    up_l = signal.resample_poly(joined[:margin_in], 4, 1, axis=0, padtype="constant")
                    n_m = min(margin_up, len(up_l))
                    up[:n_m] = np.where(np.abs(up_l[:n_m]) < np.abs(up[:n_m]), up_l[:n_m], up[:n_m])
                left = max(0, len(tail) - 32)*4
                is_last = len(x) < blocksize or source.tell() >= frames
                if is_last and margin_in > 0 and margin_up > 0:
                    up_r = signal.resample_poly(joined[-margin_in:], 4, 1, axis=0, padtype="constant")
                    n_m = min(margin_up, len(up_r))
                    up[-n_m:] = np.where(np.abs(up_r[-n_m:]) < np.abs(up[-n_m:]), up_r[-n_m:], up[-n_m:])
                right = len(up) if is_last else len(up) - 32 * 4
                if right > left:
                    window = up[left:right]
                    np.abs(window, out=window)
                    true_peak = max(true_peak, float(window.max()))
                tail = joined[-64:].copy()
                if not full:
                    continue
                size = min(16384, len(x))
                freq, density = signal.welch(x, fs=rate, nperseg=size, axis=0, detrend=False)
                ps = density.mean(axis=1) * (rate/size) * len(x)
                for i, (_, lo, hi, _) in enumerate(BANDS):
                    bands[i] += ps[(freq >= lo) & (freq < hi)].sum()
    except sf.LibsndfileError as exc:
        raise ValueError(f"Could not decode audio file '{path}': {exc}") from exc
    if not total_frames:
        raise ValueError("Expected nonempty audio at 4 kHz or above")
    frames = total_frames

    def lufs(power):
        db = _db(power)
        return None if db is None else db - 0.691

    def correlation(index):
        var = squares[index] - sums[index]**2/frames
        if min(var) <= 0:
            return None
        covariance = products[index] - np.prod(sums[index])/frames
        return float(np.clip(covariance / math.sqrt(np.prod(var)), -1, 1))

    def mono_loss(index, *, min_avg_power=0.0):
        raw_sq_sum = float(squares[index].sum())
        if raw_sq_sum <= 0.0:
            return None
        if channels != 2:
            if (raw_sq_sum / (2.0 * frames)) < min_avg_power:
                return None
            return 0.0
        ac_sq = np.maximum(0.0, squares[index] - (sums[index] ** 2) / frames)
        stereo_avg = 0.5 * float(ac_sq.sum())
        if stereo_avg <= 1e-18:
            stereo_avg = 0.5 * raw_sq_sum
            if stereo_avg <= 1e-18 or (stereo_avg / frames) < min_avg_power:
                return None
            mono_energy = max(0.0, 0.25 * (raw_sq_sum + 2.0 * float(products[index])))
        else:
            if (stereo_avg / frames) < min_avg_power:
                return None
            ac_prod = float(products[index] - (sums[index, 0] * sums[index, 1]) / frames)
            mono_energy = max(0.0, 0.25 * (float(ac_sq.sum()) + 2.0 * ac_prod))
        if mono_energy <= 1e-18:
            return -60.0
        return round(max(-60.0, min(0.0, 10.0 * math.log10(mono_energy / stereo_avg))), 3) + 0.0

    dc_offset = round(float(np.max(np.abs(sums[0] / frames))), 6)
    mono_loss_db = mono_loss(0)
    low_end_mono_loss_db = mono_loss(2, min_avg_power=1e-10)

    momentary = _windows(energy, 4)
    short = _windows(energy, 30)
    gated = _gated(momentary, -10)
    lra = None
    if len(short):
        distribution = _gated(_windows([*energy, *([0]*15)], 30), -20)
        if len(distribution):
            levels = np.percentile(10*np.log10(distribution), [10, 95], method="nearest")
            lra = float(levels[1] - levels[0])
    levels = {
        "integrated_lufs": lufs(gated.mean()) if len(gated) else None,
        "true_peak_dbtp": _db(max(true_peak, sample_peak)**2),
        "lra_lu": lra,
    }
    if stereo:
        levels.update(correlation=correlation(0), low_end_correlation=correlation(1))
    if not full:
        return levels

    rms = _db(total_power / (frames*channels))
    peak = _db(sample_peak**2)
    width_side_mid = math.sqrt(side_sq / mid_sq) if mid_sq > 1e-12 * max(side_sq, 1.0) else None
    band_report = {}
    for (name, lo, hi, _), power in zip(BANDS, bands):
        value = _db(power/frames) if rate/2 > lo else None
        band_report[name] = {"hz": [lo, hi], "rms_dbfs": value,
                             "relative_db": value-rms if value is not None and rms is not None else None}
    result = {
        "integrated_lufs": levels["integrated_lufs"],
        "momentary_max_lufs": lufs(momentary.max()) if len(momentary) else None,
        "short_term_max_lufs": lufs(short.max()) if len(short) else None,
        "lra_lu": lra,
        "sample_peak_dbfs": peak,
        "true_peak_dbtp": levels["true_peak_dbtp"],
        "rms_dbfs": rms,
        "crest_db": peak-rms if peak is not None and rms is not None else None,
        "correlation": levels["correlation"],
        "low_end_correlation": levels["low_end_correlation"],
        "width_side_mid": width_side_mid,
        "dc_offset": dc_offset,
        "mono_loss_db": mono_loss_db,
        "low_end_mono_loss_db": low_end_mono_loss_db,
        "bands": band_report,
        "seconds": frames/rate,
        "sample_rate": rate,
        "channels": source_channels,
    }
    compliance = delivery_compliance_check(result)
    result["delivery_compliance"] = {
        "overall_ready_for": compliance["overall_ready_for"],
        "platforms": {
            plat: {
                "status": info["status"],
                "loudness_penalty_db": info["loudness_penalty_db"],
                "true_peak_ok": info["true_peak_ok"],
                "lra_ok": info["lra_ok"],
            }
            for plat, info in compliance["platforms"].items()
        },
        "issues": compliance["issues"],
    }
    return result


def _finite_opt(value: Any) -> float | None:
    if isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(float(value)):
        return float(value)
    return None


def delivery_compliance_check(
    report_or_path: dict[str, Any] | str | os.PathLike[str],
    *,
    mono_loss_db: float | None = None,
    dc_offset: float | None = None,
) -> dict[str, Any]:
    """Evaluate a BS.1770 loudness report (or audio path) against streaming, club, broadcast, and vinyl delivery specs.

    Checks `spotify` (-14 LUFS / -1.0 dBTP), `apple_music` (-16 LUFS / -1.0 dBTP),
    `youtube` (-14 LUFS / -1.0 dBTP), `tidal_amazon` (-14 LUFS / -1.0 dBTP),
    `club_dj` (-8 LUFS / -0.5 dBTP), `broadcast_sync` (-24 LUFS / -2.0 dBTP),
    and `vinyl` (-16..-12 LUFS / -1.5 dBTP, strict <150 Hz mono & sibilance check).
    Pure stdlib math when passed a report dict; loads audio lazily only when passed a file path.
    """
    if isinstance(report_or_path, (str, os.PathLike)):
        rep = measure(os.fspath(report_or_path))
    elif isinstance(report_or_path, dict):
        rep = report_or_path
    else:
        raise TypeError(f"Expected a loudness report dict or audio path, got {type(report_or_path).__name__}")

    lufs = _finite_opt(rep.get("integrated_lufs"))
    tp = _finite_opt(rep.get("true_peak_dbtp"))
    lra = _finite_opt(rep.get("lra_lu"))
    low_corr = _finite_opt(rep.get("low_end_correlation"))
    corr = _finite_opt(rep.get("correlation"))
    eff_mono_loss = _finite_opt(mono_loss_db if mono_loss_db is not None else rep.get("mono_loss_db"))
    eff_low_mono_loss = _finite_opt(rep.get("low_end_mono_loss_db"))
    eff_dc = _finite_opt(dc_offset if dc_offset is not None else rep.get("dc_offset"))

    issues: list[str] = []
    if lufs is None or tp is None:
        issues.append("Audio is silent or too short to compute gated BS.1770 loudness and true peak.")
    else:
        if tp > 0.0:
            issues.append(f"Digital/inter-sample clipping detected ({tp:+.2f} dBTP > 0.0 dBTP): fails all delivery ceilings.")
        elif tp > -1.0:
            issues.append(f"True peak {tp:+.2f} dBTP exceeds the -1.0 dBTP streaming ceiling.")
        if lufs > -10.0:
            issues.append(
                f"Hot master ({lufs:+.1f} LUFS) will receive {-14.0 - lufs:+.1f} dB turn-down on Spotify/YouTube/Tidal "
                f"and {-16.0 - lufs:+.1f} dB on Apple Music."
            )
        elif lufs < -20.0:
            issues.append(f"Quiet master ({lufs:+.1f} LUFS) is well below commercial streaming (-14 LUFS) and club (-8 LUFS) targets.")
    if eff_mono_loss is not None and eff_mono_loss < -3.0:
        issues.append(f"Severe mono-sum loss ({eff_mono_loss:.1f} dB): check low-end/stereo phase translation.")
    if eff_low_mono_loss is not None and eff_low_mono_loss < -3.0:
        issues.append(f"Severe low-end (<150 Hz) mono-sum loss ({eff_low_mono_loss:.1f} dB): bass cancels in mono club PAs.")
    if low_corr is not None and low_corr < 0.0:
        issues.append(f"Negative low-end correlation ({low_corr:+.2f}): sub/bass cancels in mono club PAs.")
    elif corr is not None and corr < 0.0:
        issues.append(f"Negative overall stereo correlation ({corr:+.2f}): check polarity.")
    if eff_dc is not None and abs(eff_dc) > 0.01:
        issues.append(f"Measurable DC offset ({eff_dc:.4f}): apply a 20–30 Hz high-pass filter before delivery.")

    platforms: dict[str, dict[str, Any]] = {}
    overall_ready_for: list[str] = []

    for plat_key, spec in DELIVERY_TARGETS.items():
        tgt_lufs = float(spec["target_lufs"])
        max_tp = float(spec["max_true_peak_dbtp"])
        lra_lo, lra_hi = spec["lra_range"]
        kind = spec["kind"]
        plat_notes: list[str] = []

        if lufs is None or tp is None:
            platforms[plat_key] = {
                "label": spec["label"],
                "target_lufs": tgt_lufs,
                "max_true_peak_dbtp": max_tp,
                "status": "fail",
                "loudness_penalty_db": None,
                "lufs_delta_db": None,
                "true_peak_ok": False,
                "lra_ok": False,
                "notes": ["Silent or unmeasurable programme loudness."],
            }
            continue

        lufs_delta = round(lufs - tgt_lufs, 2)
        # Exact turn-down penalty applied by loudness normalization (<= 0.0 dB; 0.0 when not turned down).
        penalty_db = round(min(0.0, tgt_lufs - lufs), 2)
        tp_ok = tp <= max_tp + 1e-6
        lra_ok = True if lra is None else (lra_lo <= lra <= lra_hi)

        if not tp_ok:
            plat_notes.append(f"True peak {tp:+.2f} dBTP exceeds {max_tp:+.1f} dBTP ceiling.")
        if not lra_ok and lra is not None:
            plat_notes.append(f"LRA {lra:.1f} LU outside recommended {lra_lo:g}–{lra_hi:g} LU range.")
        if kind != "vinyl" and penalty_db < -0.5:
            plat_notes.append(f"Platform loudness turn-down penalty: {penalty_db:+.2f} dB.")

        if not tp_ok:
            status = "fail"
        elif kind == "broadcast":
            if abs(lufs_delta) <= 1.0:
                status = "pass" if lra_ok else "warn"
            elif abs(lufs_delta) <= 2.0:
                status = "warn"
                plat_notes.append(f"Loudness {lufs:+.1f} LUFS drifts {lufs_delta:+.1f} LU from broadcast {tgt_lufs:+.1f} LUFS.")
            else:
                status = "fail"
                plat_notes.append(f"Loudness {lufs:+.1f} LUFS violates broadcast {tgt_lufs:+.1f} LUFS (±1 LU spec).")
        elif kind == "club":
            if -11.0 <= lufs <= -5.5:
                status = "pass" if lra_ok else "warn"
            elif -14.0 <= lufs < -11.0 or lufs > -5.5:
                status = "warn"
                plat_notes.append(f"Loudness {lufs:+.1f} LUFS sits outside ideal club window (-11 to -5.5 LUFS).")
            else:
                status = "fail"
                plat_notes.append(f"Loudness {lufs:+.1f} LUFS is too quiet for club PA playback (target {tgt_lufs:+.1f} LUFS).")
        elif kind == "vinyl":
            v_lo, v_hi = spec.get("lufs_range", (-16.0, -12.0))
            if v_lo <= lufs <= v_hi:
                status = "pass" if lra_ok else "warn"
            elif (v_lo - 2.0) <= lufs < v_lo or v_hi < lufs <= (v_hi + 2.0):
                status = "warn"
                plat_notes.append(
                    f"Loudness {lufs:+.1f} LUFS sits outside ideal vinyl cutting window ({v_lo:+.1f} to {v_hi:+.1f} LUFS)."
                )
            else:
                status = "fail"
                plat_notes.append(
                    f"Loudness {lufs:+.1f} LUFS is unsuitable for vinyl lacquer cutting (target {v_lo:+.1f} to {v_hi:+.1f} LUFS)."
                )
        else:
            # Streaming delivery (Spotify / Apple Music / YouTube / Tidal-Amazon)
            if tgt_lufs - 3.0 <= lufs <= tgt_lufs + 2.5:
                status = "pass" if lra_ok else "warn"
            elif lufs < tgt_lufs - 7.0:
                status = "fail"
                plat_notes.append(f"Loudness {lufs:+.1f} LUFS is far below streaming target ({tgt_lufs:+.1f} LUFS).")
            else:
                status = "warn"
                if lufs > tgt_lufs + 2.5:
                    plat_notes.append(f"Louder than {tgt_lufs:+.1f} LUFS target; will be attenuated by {penalty_db:+.2f} dB.")
                else:
                    plat_notes.append(f"Quieter than {tgt_lufs:+.1f} LUFS target ({lufs_delta:+.1f} LU).")

        # Phase / mono / DC sanity checks
        severe_low_phase = (
            (eff_low_mono_loss is not None and eff_low_mono_loss <= -12.0)
            or (low_corr is not None and low_corr <= -0.5)
        )
        mono_bad = (
            (eff_mono_loss is not None and eff_mono_loss < -3.0)
            or (eff_low_mono_loss is not None and eff_low_mono_loss < -3.0)
            or (low_corr is not None and low_corr < 0.0)
        )
        if kind == "vinyl":
            if severe_low_phase or mono_bad:
                status = "fail"
                plat_notes.append(
                    "Vinyl lathe low-end (<150 Hz) mono failure: phase-canceling bass risks stylus jump/groove overcut."
                )
            elif (eff_low_mono_loss is not None and eff_low_mono_loss < -1.0) or (
                low_corr is not None and low_corr < 0.5
            ):
                if status == "pass":
                    status = "warn"
                plat_notes.append("Wide stereo low end (<150 Hz): mono-sum bass below 150 Hz before vinyl cutting.")
            bands_info = rep.get("bands") if isinstance(rep.get("bands"), dict) else {}
            air_rel = _finite_opt((bands_info.get("Air") or {}).get("relative_db")) if isinstance(bands_info.get("Air"), dict) else None
            hm_rel = _finite_opt((bands_info.get("High-Mid") or {}).get("relative_db")) if isinstance(bands_info.get("High-Mid"), dict) else None
            if (air_rel is not None and air_rel > -8.0) or (hm_rel is not None and hm_rel > -5.0):
                plat_notes.append(
                    "Vinyl sibilance warning: elevated High-Mid/Air energy — de-ess 5–10 kHz and tame bright transients to avoid inner-groove distortion."
                )
                if status == "pass" and (air_rel is not None and air_rel > -4.0):
                    status = "warn"
            else:
                plat_notes.append(
                    "Vinyl sibilance check: keep 5–10 kHz sibilance and bright transients controlled for clean inner-groove tracking."
                )
        elif mono_bad:
            if kind == "club":
                status = "fail"
                plat_notes.append("Mono club PA translation failure (sub phase cancellation / mono loss).")
            elif kind == "streaming" and severe_low_phase:
                status = "fail"
                plat_notes.append(
                    "Severe low-end (<150 Hz) phase cancellation: mono playback/smart speakers will lose bass."
                )
            elif status == "pass":
                status = "warn"
                plat_notes.append("Mono compatibility warning (check low-end phase).")
        if eff_dc is not None and abs(eff_dc) > 0.05:
            status = "fail"
            plat_notes.append(f"Severe DC offset ({eff_dc:.4f}).")
        elif eff_dc is not None and abs(eff_dc) > 0.01 and status == "pass":
            status = "warn"
            plat_notes.append(f"DC offset ({eff_dc:.4f}) should be high-passed before release.")

        if status == "pass":
            overall_ready_for.append(plat_key)

        platforms[plat_key] = {
            "label": spec["label"],
            "target_lufs": tgt_lufs,
            "max_true_peak_dbtp": max_tp,
            "status": status,
            "loudness_penalty_db": penalty_db,
            "lufs_delta_db": lufs_delta,
            "true_peak_ok": tp_ok,
            "lra_ok": lra_ok,
            "notes": plat_notes,
        }

    return {
        "ok": True,
        "integrated_lufs": round(lufs, 2) if lufs is not None else None,
        "true_peak_dbtp": round(tp, 2) if tp is not None else None,
        "lra_lu": round(lra, 2) if lra is not None else None,
        "mono_loss_db": round(eff_mono_loss, 2) if eff_mono_loss is not None else None,
        "low_end_mono_loss_db": round(eff_low_mono_loss, 2) if eff_low_mono_loss is not None else None,
        "dc_offset": round(eff_dc, 5) if eff_dc is not None else None,
        "platforms": platforms,
        "overall_ready_for": overall_ready_for,
        "issues": issues,
    }


def analyze_audio(path: str, target_lufs: float = -14.0) -> dict[str, Any]:
    """Alias for `report(path, target_lufs)` including BS.1770 metrics and `delivery_compliance`."""
    return report(path, target_lufs=target_lufs)


def report(path, target_lufs=-14.0):
    if not math.isfinite(target_lufs):
        raise ValueError("target_lufs must be finite")
    data = measure(path)
    flags = []
    if data["true_peak_dbtp"] is not None and data["true_peak_dbtp"] > -1:
        flags.append("True peak exceeds -1 dBTP. Lower the limiter ceiling or output gain.")
    if data["integrated_lufs"] is not None:
        offset = target_lufs - data["integrated_lufs"]
        if abs(offset) >= 1:
            flags.append(f"Target loudness calls for {offset:+.1f} dB of gain. Check peak headroom first.")
    for key, area in (("correlation", "stereo mix"), ("low_end_correlation", "bass below 200 Hz")):
        if data[key] is not None and data[key] < 0:
            flags.append(f"Check polarity and mono compatibility in the {area}.")
    if data["crest_db"] is not None and data["crest_db"] < 6:
        flags.append("Crest factor is below 6 dB. Audition less limiting or compression.")
    if data.get("dc_offset") is not None and abs(data["dc_offset"]) > 0.01:
        flags.append(f"DC offset ({data['dc_offset']:.4f}) detected. Apply a 20–30 Hz high-pass filter.")
    for name, band in data["bands"].items():
        if band["relative_db"] is not None and band["relative_db"] > -2:
            flags.append(f"{name} contains most of the energy. Compare that band with a reference.")
    return {**data, "target_lufs": target_lufs, "flags": flags}


def compare(mix_path, reference_path):
    mix, ref = measure(mix_path), measure(reference_path)

    def difference(a, b):
        return a-b if a is not None and b is not None else None

    fields = ("integrated_lufs", "true_peak_dbtp", "lra_lu", "crest_db", "width_side_mid",
              "correlation", "low_end_correlation")
    deltas = {key: difference(mix[key], ref[key]) for key in fields}
    tonal = {}
    suggestions = []
    for name, lo, hi, center in BANDS:
        m, r = mix["bands"][name], ref["bands"][name]
        delta = difference(m["relative_db"], r["relative_db"])
        tonal[name] = {"relative_db": delta, "rms_dbfs": difference(m["rms_dbfs"], r["rms_dbfs"])}
        if delta is not None and abs(delta) >= 2 and max(m["relative_db"], r["relative_db"]) > -45:
            suggestions.append((abs(delta), f"{name} ({lo}–{hi} Hz) differs by {delta:+.1f} dB after level matching. "
                                f"Try a gentle {'cut' if delta > 0 else 'boost'} around {center} Hz."))
    ordered = [message for _, message in sorted(suggestions, reverse=True)]
    if mix["low_end_correlation"] is not None and mix["low_end_correlation"] < 0:
        ordered.insert(0, "Check bass polarity in mono before adjusting EQ.")
    if mix["true_peak_dbtp"] is not None and mix["true_peak_dbtp"] > -1:
        ordered.insert(0, "Reduce the output ceiling to leave at least 1 dB of true-peak headroom.")
    if deltas["integrated_lufs"] is not None and abs(deltas["integrated_lufs"]) >= 1:
        ordered.append(f"Audition {-deltas['integrated_lufs']:+.1f} dB of output gain to match reference loudness.")
    if deltas["crest_db"] is not None and deltas["crest_db"] < -3:
        ordered.append("Back off bus compression to recover transient contrast.")
    if deltas["lra_lu"] is not None and abs(deltas["lra_lu"]) > 3:
        direction = "increase" if deltas["lra_lu"] < 0 else "reduce"
        ordered.append(f"Audition section-level automation to {direction} the verse-to-chorus loudness contrast.")
    if deltas["width_side_mid"] is not None and abs(deltas["width_side_mid"]) > .2:
        direction = "narrower" if deltas["width_side_mid"] > 0 else "wider"
        ordered.append(f"Audition a {direction} stereo image and check the result in mono.")
    return {"delta_convention": "mix minus reference", "deltas": deltas, "bands": tonal,
            "suggestions": ordered}
