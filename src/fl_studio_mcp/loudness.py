"""File-based BS.1770 loudness and stereo measurements. Audio extras load on demand."""

from __future__ import annotations

import math

BANDS = (("Sub", 20, 60, 40), ("Bass", 60, 250, 120), ("Low-Mid", 250, 500, 350),
         ("Mid", 500, 2000, 1000), ("High-Mid", 2000, 6000, 3500), ("Air", 6000, 20000, 10000))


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


def measure(path: str) -> dict:
    """Measure mono/stereo programme audio in bounded blocks. Undefined values are JSON null."""
    import numpy as np
    import soundfile as sf
    from scipy import signal

    with sf.SoundFile(path) as source:
        rate, channels, frames = source.samplerate, source.channels, source.frames
        if channels not in (1, 2) or not frames or rate < 4000:
            raise ValueError("Expected nonempty mono or stereo audio at 4 kHz or above")
        hop = round(rate / 10)
        k_filter = np.asarray(_k_filter(rate))
        low_filter = signal.butter(4, 200, fs=rate, output="sos")
        k_state = np.zeros((2, 2, channels))
        low_state = np.zeros((len(low_filter), 2, channels))
        sums = np.zeros((2, 2))
        squares = np.zeros((2, 2))
        products = np.zeros(2)
        energy = []
        bands = np.zeros(len(BANDS))
        sample_peak = true_peak = total_power = 0.0
        total_frames = 0
        tail = np.empty((0, channels))
        blocksize = hop * 20
        for x in source.blocks(blocksize=blocksize, dtype="float64", always_2d=True):
            if not np.isfinite(x).all():
                raise ValueError("Audio contains non-finite samples")
            total_frames += len(x)
            sample_peak = max(sample_peak, float(np.abs(x).max()))
            total_power += np.sum(x*x)
            weighted, k_state = signal.sosfilt(k_filter, x, axis=0, zi=k_state)
            power = np.sum(weighted*weighted, axis=1)
            full = len(power) // hop * hop
            energy.extend(power[:full].reshape(-1, hop).mean(axis=1))
            low, low_state = signal.sosfilt(low_filter, x, axis=0, zi=low_state)
            for i, values in enumerate((x, low)):
                lr = values[:, [0, -1]]
                sums[i] += lr.sum(axis=0)
                squares[i] += (lr*lr).sum(axis=0)
                products[i] += np.dot(lr[:, 0], lr[:, 1])

            # Include filter context on both sides of each internal block boundary.
            joined = np.concatenate([tail, x])
            up = signal.resample_poly(joined, 4, 1, axis=0)
            left = max(0, len(tail) - 32)*4
            is_last = len(x) < blocksize or source.tell() >= frames
            right = len(up) if is_last else len(up) - 32 * 4
            if right > left:
                true_peak = max(true_peak, float(np.abs(up[left:right]).max()))
            tail = joined[-64:]
            size = min(16384, len(x))
            freq, density = signal.welch(x, fs=rate, nperseg=size, axis=0, detrend=False)
            ps = density.mean(axis=1) * (rate/size) * len(x)
            for i, (_, lo, hi, _) in enumerate(BANDS):
                bands[i] += ps[(freq >= lo) & (freq < hi)].sum()
    if not total_frames:
        raise ValueError("Expected nonempty mono or stereo audio at 4 kHz or above")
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

    momentary = _windows(energy, 4)
    short = _windows(energy, 30)
    gated = _gated(momentary, -10)
    lra = None
    if len(short):
        distribution = _gated(_windows([*energy, *([0]*15)], 30), -20)
        if len(distribution):
            levels = np.percentile(10*np.log10(distribution), [10, 95], method="nearest")
            lra = float(levels[1] - levels[0])
    rms = _db(total_power / (frames*channels))
    peak = _db(sample_peak**2)
    mid = max(0.0, squares[0].sum() + 2*products[0])
    side = max(0.0, squares[0].sum() - 2*products[0])
    band_report = {}
    for (name, lo, hi, _), power in zip(BANDS, bands):
        value = _db(power/frames) if rate/2 > lo else None
        band_report[name] = {"hz": [lo, hi], "rms_dbfs": value,
                             "relative_db": value-rms if value is not None and rms is not None else None}
    return {"integrated_lufs": lufs(gated.mean()) if len(gated) else None,
            "momentary_max_lufs": lufs(momentary.max()) if len(momentary) else None,
            "short_term_max_lufs": lufs(short.max()) if len(short) else None, "lra_lu": lra,
            "sample_peak_dbfs": peak, "true_peak_dbtp": _db(max(true_peak, sample_peak)**2),
            "rms_dbfs": rms, "crest_db": peak-rms if peak is not None and rms is not None else None,
            "correlation": correlation(0), "low_end_correlation": correlation(1),
            "width_side_mid": math.sqrt(side/mid) if mid > 0 else None,
            "bands": band_report, "seconds": frames/rate, "sample_rate": rate, "channels": channels}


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
