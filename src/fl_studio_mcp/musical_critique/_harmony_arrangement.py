"""STFT chroma tonal clash, low-mid harmonic mud, and bar-level arrangement dynamics analysis.

Heavy optional audio dependencies (``numpy``, ``scipy``) are imported strictly lazily
inside functions. Preserves the Apple Accelerate BLAS subnormal flush and
``np.errstate`` guard for arm64 matmul stability.
"""

from __future__ import annotations

import math
import re
from typing import Any

from ._phase_groove import (
    _clamp,
    _pkg,
    _r,
    _rf,
)

_NOTE_NAMES: tuple[str, ...] = ("C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B")
_NOTE_TO_PC: dict[str, int] = {
    "c": 0, "b#": 0, "c#": 1, "db": 1, "d": 2, "d#": 3, "eb": 3,
    "e": 4, "fb": 4, "f": 5, "e#": 5, "f#": 6, "gb": 6, "g": 7,
    "g#": 8, "ab": 8, "a": 9, "a#": 10, "bb": 10, "b": 11, "cb": 11,
}

# Krumhansl-Schmuckler key profiles (plain tuples -> zero numpy import at load time).
_KS_MAJOR: tuple[float, ...] = (6.35, 2.23, 3.48, 2.33, 4.38, 4.09, 2.52, 5.19, 2.39, 3.66, 2.29, 2.88)
_KS_MINOR: tuple[float, ...] = (6.33, 2.68, 3.52, 5.38, 2.60, 3.53, 2.54, 4.75, 3.98, 2.69, 3.34, 3.17)

_SCALE_INTERVALS: dict[str, tuple[int, ...]] = {
    "major": (0, 2, 4, 5, 7, 9, 11),
    "minor": (0, 2, 3, 5, 7, 8, 10),
    "dorian": (0, 2, 3, 5, 7, 9, 10),
    "phrygian": (0, 1, 3, 5, 7, 8, 10),
    "lydian": (0, 2, 4, 6, 7, 9, 11),
    "mixolydian": (0, 2, 4, 5, 7, 9, 10),
    "harmonic_minor": (0, 2, 3, 5, 7, 8, 11),
    "melodic_minor": (0, 2, 3, 5, 7, 9, 11),
    "pentatonic_major": (0, 2, 4, 7, 9),
    "pentatonic_minor": (0, 3, 5, 7, 10),
}

_SCALE_ALIASES: dict[str, str] = {
    "": "major", "maj": "major", "major": "major", "ionian": "major",
    "m": "minor", "min": "minor", "minor": "minor", "aeolian": "minor",
    "nat_minor": "minor", "natural_minor": "minor", "dorian": "dorian",
    "phrygian": "phrygian", "lydian": "lydian", "mixolydian": "mixolydian",
    "harmonic_minor": "harmonic_minor", "melodic_minor": "melodic_minor",
    "pentatonic_major": "pentatonic_major", "pentatonic_minor": "pentatonic_minor",
}

_KEY_RE = re.compile(r"^\s*([A-Ga-g])([#b]?)\s*([A-Za-z_ -]*)\s*$")


def _parse_key(text: str) -> tuple[int, str, str]:
    """Parse key strings like 'C major', 'Am', 'F# minor', 'Bb' -> (root_pc, scale, canonical_name)."""
    if not isinstance(text, str) or not text.strip():
        raise ValueError(f"expected_key must be a non-empty string, got {text!r}")
    m = _KEY_RE.match(text)
    if not m:
        raise ValueError(f"Could not parse musical key {text!r} (examples: 'C major', 'Am', 'F# minor')")
    note_key = (m.group(1) + m.group(2)).lower()
    if note_key not in _NOTE_TO_PC:
        raise ValueError(f"Unknown pitch class in key {text!r}")
    root_pc = _NOTE_TO_PC[note_key]
    tail = m.group(3).strip().lower()
    raw_scale = re.sub(r"[\s_-]+", "_", tail).strip("_")
    if tail and not raw_scale:
        raise ValueError(f"Could not parse musical key {text!r} (examples: 'C major', 'Am', 'F# minor')")
    scale = _SCALE_ALIASES.get(raw_scale)
    if scale is None:
        raise ValueError(
            f"Unknown scale {m.group(3).strip()!r} in key {text!r}; "
            f"choose from {', '.join(sorted(_SCALE_INTERVALS))}"
        )
    return root_pc, scale, f"{_NOTE_NAMES[root_pc]} {scale}"


# ---------------------------------------------------------------------------
# 3. Tonal & harmonic clash analysis (pure numpy STFT chroma)
# ---------------------------------------------------------------------------


def _build_chroma_filterbank(freqs: Any, f_min: float, f_max: float) -> Any:
    """Build a (12, n_bins) Gaussian pitch-class projection matrix for STFT power spectra."""
    import numpy as np

    fb = np.zeros((12, len(freqs)), dtype=np.float64)
    valid_idx = np.nonzero((freqs >= f_min) & (freqs <= f_max))[0]
    if len(valid_idx) == 0:
        return fb
    midi = 69.0 + 12.0 * np.log2(freqs[valid_idx] / 440.0)
    nearest = np.round(midi)
    dist = np.abs(midi - nearest)
    pc = nearest.astype(np.int64) % 12
    weights = np.where(dist <= 0.45, np.exp(-0.5 * (dist / 0.22) ** 2), 0.0)
    for k, bin_idx in enumerate(valid_idx):
        w = float(weights[k])
        if w > 0.0:
            fb[int(pc[k]), int(bin_idx)] += w
    return fb


def _infer_key_ks(chroma_12: Any) -> tuple[int, str, float]:
    """Krumhansl-Schmuckler major/minor key inference from a 12-bin chroma vector."""
    import numpy as np

    vec = np.asarray(chroma_12, dtype=np.float64)
    vec = np.where(np.abs(vec) < 1e-15, 0.0, vec)
    if float(np.std(vec)) <= 1e-12:
        return 0, "major", 0.0
    v_norm = vec - float(np.mean(vec))
    v_norm = np.where(np.abs(v_norm) < 1e-15, 0.0, v_norm)
    v_den = float(np.linalg.norm(v_norm))
    if v_den <= 1e-12:
        return 0, "major", 0.0

    best_corr, best_root, best_scale = -2.0, 0, "major"
    with np.errstate(divide="ignore", over="ignore", invalid="ignore"):
        for scale_name, prof_tuple in (("major", _KS_MAJOR), ("minor", _KS_MINOR)):
            prof = np.asarray(prof_tuple, dtype=np.float64)
            p_norm = prof - float(np.mean(prof))
            p_den = float(np.linalg.norm(p_norm))
            for root in range(12):
                corr = float(np.dot(v_norm, np.roll(p_norm, root))) / (v_den * p_den)
                if corr > best_corr:
                    best_corr, best_root, best_scale = corr, root, scale_name
    return best_root, best_scale, _clamp((best_corr + 1.0) * 0.5, 0.0, 1.0)


def _compute_hires_bass_chroma(
    mono_chroma: Any,
    eff_rate: float,
    *,
    f_min: float = 55.0,
    f_max: float = 180.0,
) -> tuple[Any, Any]:
    """High-resolution Blackman-windowed peak-picked chroma for 55–180 Hz bass notes.

    Decimates to ~1.5–2.2 kHz and zero-pads to 4096 bins (~0.35–0.55 Hz/bin, >10 bins per
    semitone at C2 = 65.41 Hz) with parabolic peak interpolation so an in-key C2 bass never
    smears sidelobe energy into adjacent C#, while sustained out-of-key 808s stay razor-sharp.
    """
    import numpy as np
    from scipy import signal

    d_bass = max(1, int(eff_rate // 1500.0))
    if d_bass > 1 and len(mono_chroma) >= d_bass * 16:
        bass_sig = signal.resample_poly(mono_chroma, 1, d_bass)
        bass_rate = float(eff_rate) / float(d_bass)
    else:
        bass_sig = mono_chroma
        bass_rate = float(eff_rate)

    n_sig = len(bass_sig)
    if n_sig < 32 or bass_rate <= 2.2 * f_max:
        return np.zeros((0, 12), dtype=np.float64), np.zeros(0, dtype=np.float64)

    win_len = min(n_sig, max(128, int(round(bass_rate * 0.45))))
    n_fft_bass = 4096
    while n_fft_bass < win_len:
        n_fft_bass *= 2
    hop_bass = max(32, int(round(bass_rate * 0.06)))
    window = np.blackman(win_len)

    starts = list(range(0, max(1, n_sig - win_len + 1), hop_bass))
    if not starts:
        starts = [0]
    n_frames = len(starts)
    bass_chroma = np.zeros((n_frames, 12), dtype=np.float64)
    times = np.empty(n_frames, dtype=np.float64)
    df = bass_rate / float(n_fft_bass)
    k_lo = max(1, int(math.floor(f_min / df)))
    k_hi = min(n_fft_bass // 2 - 1, int(math.ceil(f_max / df)))

    for fi, s0 in enumerate(starts):
        seg = bass_sig[s0 : s0 + win_len]
        if len(seg) < win_len:
            seg = np.pad(seg, (0, win_len - len(seg)))
        times[fi] = (s0 + 0.5 * win_len) / bass_rate
        spec = np.fft.rfft(seg * window, n=n_fft_bass)
        pwr = spec.real * spec.real + spec.imag * spec.imag
        if k_hi <= k_lo:
            continue
        band_p = pwr[k_lo : k_hi + 1]
        max_p = float(np.max(band_p)) if band_p.size else 0.0
        if max_p <= 1e-24:
            continue
        thresh = 0.04 * max_p
        # Parabolic refinement in log-magnitude around local spectral peaks in [f_min, f_max].
        for k in range(k_lo, k_hi + 1):
            pk = float(pwr[k])
            if pk < thresh or pk <= float(pwr[k - 1]) or pk < float(pwr[k + 1]):
                continue
            lm0 = 0.5 * math.log(max(float(pwr[k - 1]), 1e-30))
            lm1 = 0.5 * math.log(max(pk, 1e-30))
            lm2 = 0.5 * math.log(max(float(pwr[k + 1]), 1e-30))
            denom = lm0 - 2.0 * lm1 + lm2
            delta = (0.5 * (lm0 - lm2) / denom) if abs(denom) > 1e-12 else 0.0
            delta = _clamp(delta, -0.5, 0.5)
            f_peak = (k + delta) * df
            if not (f_min <= f_peak <= f_max):
                continue
            midi = 69.0 + 12.0 * math.log2(f_peak / 440.0)
            nearest = int(round(midi))
            dist = abs(midi - nearest)
            if dist <= 0.35:
                w = math.exp(-0.5 * (dist / 0.16) ** 2)
                bass_chroma[fi, nearest % 12] += pk * w

    return bass_chroma, times


def _tolerated_modal_pcs(root: int, scale: str) -> set[int]:
    """Return standard modal-interchange pitch classes allowed without false-positive clashes.

    In major keys, tolerates standard Pop/R&B modal interchange: ``b6`` / ``#5`` (interval 8,
    used in borrowed ``iv`` and secondary dominant ``V/vi``, e.g. ``Fm`` and ``E7`` in C major)
    and ``b7`` (interval 10, used in borrowed ``bVII`` / ``I7`` when consonant with the bar's
    chord). In minor keys, tolerates the harmonic minor raised leading tone (interval 11).
    Phrygian and harmonic_minor similarly tolerate their standard natural/leading-tone interchange.
    """
    if scale == "major":
        return {(root + 8) % 12, (root + 10) % 12}
    if scale == "minor":
        return {(root + 11) % 12}
    if scale == "harmonic_minor":
        return {(root + 10) % 12}
    if scale == "phrygian":
        return {(root + 11) % 12, (root + 2) % 12}
    return set()


def _empty_tonal_result(
    *,
    is_silent: bool,
    too_short: bool,
    duration_sec: float,
    parsed_expected: tuple[int, str, str] | None,
    score: float,
) -> dict[str, Any]:
    key_name = parsed_expected[2] if parsed_expected else None
    return {
        "silent": is_silent, "too_short": too_short, "duration_sec": _rf(duration_sec, 3),
        "detected_key": key_name, "expected_key": key_name, "key_used": key_name,
        "key_confidence": 0.0, "overall_in_scale_ratio": 1.0, "overall_out_of_scale_ratio": 0.0,
        "low_mid_chroma_entropy": 0.0, "clash_windows": [],
        "chroma_profile": {name: 0.0 for name in _NOTE_NAMES},
        "score": score, "issues": [],
    }


def analyze_tonal_and_harmonic_clash(
    audio: Any,
    sr: int | float,
    *,
    expected_key: str | None = None,
    bpm: float | None = None,
) -> dict[str, Any]:
    """Pure-numpy 12-bin chroma key inference, per-window melodic & sustained-bass clash detection, and 180-450 Hz mud entropy."""
    import numpy as np

    pkg = _pkg()
    bpm_val = pkg._validate_bpm(bpm)
    parsed_expected = pkg._parse_key(expected_key) if expected_key is not None else None
    _arr, mono, rate, _is_stereo, duration_sec, is_silent = pkg._prepare_audio(audio, sr)
    min_sec = pkg.MIN_CRITIQUE_SECONDS

    if is_silent or duration_sec < min_sec or len(mono) < 256:
        return _empty_tonal_result(
            is_silent=is_silent, too_short=duration_sec < min_sec,
            duration_sec=duration_sec, parsed_expected=parsed_expected,
            score=0.0 if is_silent else 50.0,
        )

    from scipy import signal

    # Decimate to <= 11025 Hz so n_fft=8192 gives df <= 1.35 Hz across 11-192 kHz,
    # resolving low-octave semitones cleanly down to C2 (~65.4 Hz).
    if rate > 11025:
        decim = int(math.ceil(rate / 11025.0))
        mono_chroma = signal.resample_poly(mono, 1, decim)
        eff_rate = float(rate) / float(decim)
    else:
        mono_chroma, eff_rate = mono, float(rate)

    n_fft = 8192 if eff_rate >= 4000.0 else 2048
    hop = max(256, n_fft // 16)
    mag, freqs, frame_times = pkg._stft_magnitude(mono_chroma, eff_rate, n_fft, hop)
    power = mag * mag
    power = np.where(power < 1e-30, 0.0, power)

    nyq = eff_rate / 2.0
    f_min, f_max = 60.0, min(4200.0, nyq * 0.90)
    fb_main = pkg._build_chroma_filterbank(freqs, f_min, f_max)
    fb_harmonic = pkg._build_chroma_filterbank(freqs, 175.0, f_max)
    fb_bass = pkg._build_chroma_filterbank(freqs, f_min, min(175.0, nyq * 0.90))
    fb_lowmid = pkg._build_chroma_filterbank(freqs, 180.0, min(450.0, nyq * 0.90))

    # Guard against spurious Apple Accelerate BLAS FP-flag warnings on numpy 2.2 arm64.
    with np.errstate(divide="ignore", over="ignore", invalid="ignore"):
        chroma_frames = np.nan_to_num(power @ fb_main.T, nan=0.0, posinf=0.0, neginf=0.0)
        harmonic_frames = np.nan_to_num(power @ fb_harmonic.T, nan=0.0, posinf=0.0, neginf=0.0)
        bass_frames = np.nan_to_num(power @ fb_bass.T, nan=0.0, posinf=0.0, neginf=0.0)
        lowmid_frames = np.nan_to_num(power @ fb_lowmid.T, nan=0.0, posinf=0.0, neginf=0.0)

    # High-resolution 55-180 Hz Blackman peak-picked chroma prevents C2 -> C# spectral leakage.
    bass_hires_frames, bass_hires_times = _compute_hires_bass_chroma(
        mono_chroma, eff_rate, f_min=55.0, f_max=min(180.0, nyq * 0.90),
    )

    band_mask = (freqs >= f_min) & (freqs <= f_max)
    lm_mask = (freqs >= 180.0) & (freqs <= min(450.0, nyq * 0.90))
    band_power = power[:, band_mask] if band_mask.any() else power

    mean_bp = np.mean(band_power, axis=1)
    geo_bp = np.exp(np.mean(np.log(np.maximum(band_power, 1e-24)), axis=1))
    tonality = np.clip(1.0 - np.where(mean_bp > 1e-18, geo_bp / np.maximum(mean_bp, 1e-24), 1.0), 0.0, 1.0)

    # Short-window (~46 ms) STFT for impulsive/percussive vs sustained tonal discrimination.
    n_fft_s = max(128, min(512, 2 ** int(round(math.log2(max(128.0, eff_rate * 0.046))))))
    hop_s = max(64, n_fft_s // 2)
    mag_s, freqs_s, frame_times_s = pkg._stft_magnitude(mono_chroma, eff_rate, n_fft_s, hop_s)
    bmask_s = (freqs_s >= f_min) & (freqs_s <= f_max)
    bm_s = mag_s[:, bmask_s] if bmask_s.any() else mag_s
    bp_s = bm_s * bm_s
    e_s = np.sum(bp_s, axis=1)
    rms_s = np.sqrt(e_s)
    mean_s = np.mean(bp_s, axis=1)
    geo_s = np.exp(np.mean(np.log(np.maximum(bp_s, 1e-24)), axis=1))
    ton_s = np.clip(1.0 - np.where(mean_s > 1e-18, geo_s / np.maximum(mean_s, 1e-24), 1.0), 0.0, 1.0)
    norms_s = np.linalg.norm(bm_s, axis=1)
    if len(norms_s) >= 2:
        dots_s = np.sum(bm_s[:-1] * bm_s[1:], axis=1)
        denom_s = norms_s[:-1] * norms_s[1:]
        cos_s = np.concatenate(([0.0], np.where(denom_s > 1e-18, dots_s / np.maximum(denom_s, 1e-18), 0.0)))
    else:
        cos_s = np.zeros(len(norms_s), dtype=np.float64)

    # Dedicated low-band (55-185 Hz) short-window steadiness separates sustained out-of-key 808s
    # from brief pitch-sweeping kicks without an extra FFT.
    bmask_low_s = (freqs_s >= 55.0) & (freqs_s <= min(185.0, nyq * 0.90))
    bm_low_s = mag_s[:, bmask_low_s] if bmask_low_s.any() else bm_s
    e_low_s = np.sum(bm_low_s * bm_low_s, axis=1)
    rms_low_s = np.sqrt(e_low_s)
    norms_low_s = np.linalg.norm(bm_low_s, axis=1)
    if len(norms_low_s) >= 2:
        dots_low_s = np.sum(bm_low_s[:-1] * bm_low_s[1:], axis=1)
        denom_low_s = norms_low_s[:-1] * norms_low_s[1:]
        cos_low_s = np.concatenate(([0.0], np.where(denom_low_s > 1e-18, dots_low_s / np.maximum(denom_low_s, 1e-18), 0.0)))
    else:
        cos_low_s = np.zeros(len(norms_low_s), dtype=np.float64)
    hop_s_sec = hop_s / float(eff_rate)

    frame_chroma_sum = np.sum(chroma_frames, axis=1)
    max_frame_c = float(np.max(frame_chroma_sum)) if len(frame_chroma_sum) else 0.0
    active_mask = frame_chroma_sum > max(1e-16, 0.02 * max_frame_c)
    if not np.any(active_mask):
        return _empty_tonal_result(
            is_silent=False, too_short=False, duration_sec=duration_sec,
            parsed_expected=parsed_expected, score=100.0,
        )

    mean_chroma_amp = np.mean(np.sqrt(np.maximum(chroma_frames[active_mask], 0.0)), axis=0)
    det_root, det_scale, det_conf = pkg._infer_key_ks(mean_chroma_amp)
    detected_key = f"{_NOTE_NAMES[det_root]} {det_scale}"
    use_root, use_scale, key_used = parsed_expected if parsed_expected is not None else (det_root, det_scale, detected_key)

    scale_pcs = {(use_root + iv) % 12 for iv in _SCALE_INTERVALS[use_scale]}
    tolerated_pcs = _tolerated_modal_pcs(use_root, use_scale)
    clash_scale_pcs = scale_pcs | tolerated_pcs

    total_harm_sum = float(np.sum(harmonic_frames[active_mask]))
    total_chroma_raw = np.sum(chroma_frames[active_mask], axis=0)
    total_chroma_raw_sum = float(np.sum(total_chroma_raw))
    hires_total_vec = np.sum(bass_hires_frames, axis=0) if len(bass_hires_frames) else np.zeros(12, dtype=np.float64)
    if total_harm_sum < 0.03 * max(total_chroma_raw_sum, 1e-18) and float(np.sum(hires_total_vec)) > 1e-24:
        total_chroma_vec = hires_total_vec
    else:
        total_chroma_vec = total_chroma_raw
    total_chroma_sum = float(np.sum(total_chroma_vec))
    overall_in = float(sum(total_chroma_vec[pc] for pc in clash_scale_pcs)) / max(total_chroma_sum, 1e-18)
    overall_out = _clamp(1.0 - overall_in, 0.0, 1.0)
    overall_tonality = float(np.mean(tonality[active_mask]))

    win_sec = (4.0 * 60.0 / bpm_val) if bpm_val is not None else 1.0
    n_windows = max(1, int(math.ceil(duration_sec / win_sec - 1e-9)))
    if n_windows > 1 and duration_sec - (n_windows - 1) * win_sec < 0.25 * win_sec:
        n_windows -= 1

    def _longest_run_sec(mask_flags: Any) -> float:
        max_run = cur_run = 0
        for flag in mask_flags:
            cur_run = cur_run + 1 if flag else 0
            if cur_run > max_run:
                max_run = cur_run
        return max_run * hop_s_sec

    win_energies: list[float] = []
    win_records: list[tuple[Any, ...]] = []
    for w_idx in range(n_windows):
        t_start = w_idx * win_sec
        t_end = duration_sec if w_idx == n_windows - 1 else min(duration_sec, (w_idx + 1) * win_sec)
        w_mask = (frame_times >= t_start) & (frame_times < t_end + 1e-9)
        if not np.any(w_mask):
            continue
        c_vec = np.sum(chroma_frames[w_mask], axis=0)
        h_vec = np.sum(harmonic_frames[w_mask], axis=0)
        b_vec = np.sum(bass_frames[w_mask], axis=0)
        if len(bass_hires_times):
            bh_mask = (bass_hires_times >= t_start) & (bass_hires_times < t_end + 1e-9)
            b_hires_vec = np.sum(bass_hires_frames[bh_mask], axis=0) if np.any(bh_mask) else np.zeros(12, dtype=np.float64)
        else:
            b_hires_vec = np.zeros(12, dtype=np.float64)
        lm_w_vec = np.sum(lowmid_frames[w_mask], axis=0)
        c_sum = float(np.sum(c_vec))
        w_ton = float(np.mean(tonality[w_mask]))

        ws_mask = (frame_times_s >= t_start) & (frame_times_s < t_end + 1e-9)
        if np.any(ws_mask):
            w_rms_s, w_e_s = rms_s[ws_mask], e_s[ws_mask]
            p95_s = float(np.percentile(w_rms_s, 95))
            sustained = (w_rms_s >= 0.25 * p95_s) & (ton_s[ws_mask] > 0.55) & (cos_s[ws_mask] > 0.72)
            sustained_duty = float(np.mean(sustained))
            sustained_run_sec = _longest_run_sec(sustained)
            e_tot_s = float(np.sum(w_e_s))
            ew_steadiness = float(np.sum(w_e_s * cos_s[ws_mask]) / max(e_tot_s, 1e-18)) if e_tot_s > 1e-18 else 0.0

            w_rms_b, w_e_b = rms_low_s[ws_mask], e_low_s[ws_mask]
            p95_b = float(np.percentile(w_rms_b, 95))
            if p95_b > 1e-12:
                sust_b = (w_rms_b >= 0.25 * p95_b) & (cos_low_s[ws_mask] > 0.82)
                bass_duty = float(np.mean(sust_b))
                bass_run_sec = _longest_run_sec(sust_b)
                e_tot_b = float(np.sum(w_e_b))
                bass_ew_steadiness = float(np.sum(w_e_b * cos_low_s[ws_mask]) / max(e_tot_b, 1e-18)) if e_tot_b > 1e-18 else 0.0
            else:
                bass_duty = bass_run_sec = bass_ew_steadiness = 0.0
        else:
            sustained_duty = sustained_run_sec = ew_steadiness = 0.0
            bass_duty = bass_run_sec = bass_ew_steadiness = 0.0

        win_energies.append(c_sum)
        win_records.append((
            w_idx, t_start, t_end, c_vec, h_vec, lm_w_vec, w_ton,
            sustained_duty, sustained_run_sec, ew_steadiness,
            b_vec, b_hires_vec, bass_duty, bass_run_sec, bass_ew_steadiness,
        ))

    active_win_energies = [e for e in win_energies if e > 1e-16]
    med_win_e = float(np.median(active_win_energies)) if active_win_energies else 0.0
    allow_clash_scan = (parsed_expected is not None) or (det_conf >= 0.65)

    issues: list[dict[str, Any]] = []
    clash_windows: list[dict[str, Any]] = []
    score = 100.0
    b2_pc = (use_root + 1) % 12
    iv_pc = (use_root + 5) % 12
    b6_pc = (use_root + 8) % 12
    b7_pc = (use_root + 10) % 12
    maj7_pc = (use_root + 11) % 12

    for (
        w_idx, t_start, t_end, c_vec, h_vec, _lm_w_vec, w_ton,
        sustained_duty, sustained_run_sec, ew_steadiness,
        b_vec, b_hires_vec, bass_duty, bass_run_sec, bass_ew_steadiness,
    ) in win_records:
        if not allow_clash_scan:
            continue
        c_sum = float(np.sum(c_vec))
        if c_sum <= max(1e-16, 0.05 * med_win_e):
            continue

        # 1. Melodic/harmonic clash check (>= 175 Hz when present; high-res bass chroma when bass-only).
        h_sum = float(np.sum(h_vec))
        b_hires_sum = float(np.sum(b_hires_vec))
        if h_sum >= 0.03 * c_sum:
            eval_vec, eval_sum = h_vec, h_sum
        elif b_hires_sum > 1e-24:
            eval_vec, eval_sum = b_hires_vec, b_hires_sum
        else:
            eval_vec, eval_sum = c_vec, c_sum
        # In major keys, tolerate b7 (e.g. bVII / I7) only when it does not rub a simultaneous
        # minor-2nd clash against the major 7th (scale degree 7) inside the same bar.
        win_clash_pcs = clash_scale_pcs
        if use_scale == "major" and eval_sum > 1e-18:
            if (float(eval_vec[b7_pc]) / eval_sum) >= 0.15 and (float(eval_vec[maj7_pc]) / eval_sum) >= 0.15:
                win_clash_pcs = clash_scale_pcs - {b7_pc}
        peakiness = float(np.max(eval_vec)) / max(eval_sum / 12.0, 1e-18)
        clash_vec: Any = None
        clash_sum = 0.0
        clash_out_ratio = 0.0
        clash_band = "harmonic"
        if not (
            w_ton < 0.35 or peakiness < 1.8 or sustained_run_sec < 0.15
            or ew_steadiness < 0.72 or (sustained_duty < 0.25 and sustained_run_sec < 0.25)
        ):
            out_ratio = _clamp(1.0 - (float(sum(eval_vec[pc] for pc in win_clash_pcs)) / eval_sum), 0.0, 1.0)
            if out_ratio > 0.28:
                clash_vec, clash_sum, clash_out_ratio = eval_vec, eval_sum, out_ratio

        # 2. Dedicated sustained-bass tonal clash check (55-180 Hz): uses high-res Blackman
        # peak-picked bass chroma so in-key C2 (65.4 Hz) never bleeds into C#, while sustained
        # out-of-key 808s/sub-bass still flag cleanly.
        if clash_vec is None:
            b_raw_sum = float(np.sum(b_vec))
            if b_raw_sum >= 0.12 * c_sum and b_raw_sum > max(1e-16, 0.05 * med_win_e):
                b_eval, b_eval_sum = (b_hires_vec, b_hires_sum) if b_hires_sum > 1e-24 else (b_vec, b_raw_sum)
                b_conc = float(np.max(b_eval)) / max(b_eval_sum, 1e-24)
                b_out_ratio = _clamp(1.0 - (float(sum(b_eval[pc] for pc in win_clash_pcs)) / max(b_eval_sum, 1e-24)), 0.0, 1.0)
                b_top_out_share = max((float(b_eval[pc]) / max(b_eval_sum, 1e-24) for pc in range(12) if pc not in win_clash_pcs), default=0.0)
                if (
                    b_conc >= 0.45 and b_out_ratio > 0.35 and b_top_out_share >= 0.30
                    and bass_ew_steadiness >= 0.80 and bass_run_sec >= 0.18
                    and (bass_duty >= 0.25 or bass_run_sec >= 0.25)
                ):
                    clash_vec, clash_sum, clash_out_ratio, clash_band = b_eval, b_eval_sum, b_out_ratio, "bass"

        if clash_vec is not None:
            out_pcs = sorted(
                ((float(clash_vec[pc]) / clash_sum, pc) for pc in range(12) if pc not in win_clash_pcs),
                reverse=True,
            )
            b2_only_phrygian = False
            if use_scale == "minor" and out_pcs:
                b2_share = float(clash_vec[b2_pc]) / clash_sum
                if b2_share >= 0.75 * max(clash_out_ratio, 1e-12):
                    tonic_share = float(clash_vec[use_root]) / clash_sum
                    iv_share = float(clash_vec[iv_pc]) / clash_sum
                    b6_share = float(clash_vec[b6_pc]) / clash_sum
                    # Genuine Phrygian bII chord (e.g. Gb-Bb-Db in F minor) or clean non-clashing
                    # Phrygian bII bass note -> fully tolerated without false clash.
                    if tonic_share < 0.12 and (
                        (iv_share >= 0.08 and b6_share >= 0.08)
                        or (clash_band == "bass" and clash_out_ratio <= 0.55)
                    ):
                        continue
                    # Even when bII rubs against tonic in minor, treat as Phrygian modal borrowing
                    # rather than a false-positive "high" severity clash.
                    b2_only_phrygian = True

            clashing = [_NOTE_NAMES[pc] for share, pc in out_pcs if share >= 0.08][:3]
            if not clashing and out_pcs:
                clashing = [_NOTE_NAMES[out_pcs[0][1]]]
            bar_num = (w_idx + 1) if bpm_val is not None else None
            sev = "medium" if b2_only_phrygian else ("high" if clash_out_ratio > 0.45 else "medium")
            clash_windows.append({
                "bar": bar_num, "window": w_idx + 1, "start_sec": _rf(t_start, 2), "end_sec": _rf(t_end, 2),
                "in_scale_ratio": _rf(1.0 - clash_out_ratio, 3), "out_of_scale_ratio": _rf(clash_out_ratio, 3),
                "clashing_notes": clashing, "band": clash_band, "severity": sev,
            })
            loc_str = f"{t_start:.1f}s (bar {bar_num})" if bar_num is not None else f"{t_start:.1f}s–{t_end:.1f}s"
            band_label = "bass (55–180 Hz) tonal clash" if clash_band == "bass" else "tonal clash"
            phrygian_note = " (possible Phrygian bII borrowing)" if b2_only_phrygian else ""
            issues.append({
                "severity": sev, "category": "tonal_clash",
                "message": (
                    f"Out-of-key {band_label} at {loc_str} vs {key_used}: "
                    f"{clash_out_ratio * 100:.0f}% out-of-scale energy "
                    f"(prominent non-scale note(s): {', '.join(clashing)}){phrygian_note}."
                ),
                "bar": bar_num, "time_sec": _rf(t_start, 2),
                "metric": {
                    "out_of_scale_ratio": _rf(clash_out_ratio, 3), "in_scale_ratio": _rf(1.0 - clash_out_ratio, 3),
                    "clashing_notes": clashing, "key_used": key_used, "band": clash_band,
                },
            })

    if clash_windows:
        high_clashes = sum(1 for c in clash_windows if c.get("severity") == "high")
        med_clashes = len(clash_windows) - high_clashes
        score -= min(55.0, high_clashes * 22.0 + med_clashes * 10.0)

    # Low-mid harmonic mud: measure simultaneous per-window chroma entropy in 180-450 Hz
    # so normal multi-bar diatonic chord progressions don't accumulate false whole-song entropy.
    win_lm_sums = [float(np.sum(rec[5])) for rec in win_records]
    pos_lm_sums = [s for s in win_lm_sums if s > 1e-18]
    med_lm_sum = float(np.median(pos_lm_sums)) if pos_lm_sums else 0.0
    win_lm_ents: list[float] = []
    win_lm_pcs: list[int] = []
    for rec, w_lm_sum in zip(win_records, win_lm_sums):
        if w_lm_sum <= max(1e-18, 0.15 * med_lm_sum):
            continue
        wp = rec[5] / w_lm_sum
        nz = wp[wp > 1e-12]
        win_lm_ents.append(_clamp(float(-np.sum(nz * np.log2(nz))) / math.log2(12.0), 0.0, 1.0))
        win_lm_pcs.append(int(np.sum(wp >= 0.05)))
    lm_entropy = float(np.median(win_lm_ents)) if win_lm_ents else 0.0
    lm_active_pcs = int(round(float(np.median(win_lm_pcs)))) if win_lm_pcs else 0
    total_spec_power = float(np.sum(power))
    lm_power_share = float(np.sum(power[:, lm_mask])) / max(total_spec_power, 1e-18) if lm_mask.any() else 0.0

    if lm_entropy > 0.78 and lm_active_pcs >= 5 and lm_power_share > 0.20 and overall_tonality > 0.35:
        score -= 16.0
        issues.append({
            "severity": "medium", "category": "low_mid_harmonic_mud",
            "message": (
                f"Dense low-mid harmonic clustering in 180–450 Hz (chroma entropy {lm_entropy:.2f} "
                f"across {lm_active_pcs} pitch classes): thin chord voicings or high-pass non-bass layers."
            ),
            "bar": None, "time_sec": 0.0,
            "metric": {
                "low_mid_chroma_entropy": _rf(lm_entropy, 3),
                "active_pitch_classes": lm_active_pcs,
                "low_mid_power_share": _rf(lm_power_share, 3),
            },
        })

    chroma_profile = {
        _NOTE_NAMES[i]: _rf(float(total_chroma_vec[i]) / max(total_chroma_sum, 1e-18), 4) for i in range(12)
    }
    return {
        "silent": False, "too_short": False, "duration_sec": _rf(duration_sec, 3),
        "detected_key": detected_key, "expected_key": parsed_expected[2] if parsed_expected else None,
        "key_used": key_used, "key_confidence": _rf(det_conf, 3),
        "tolerated_borrowed_notes": sorted(_NOTE_NAMES[pc] for pc in tolerated_pcs),
        "overall_in_scale_ratio": _rf(overall_in, 3), "overall_out_of_scale_ratio": _rf(overall_out, 3),
        "overall_tonality": _rf(overall_tonality, 3), "low_mid_chroma_entropy": _rf(lm_entropy, 3),
        "clash_windows": clash_windows, "chroma_profile": chroma_profile,
        "score": _rf(_clamp(score, 0.0, 100.0), 1), "issues": issues,
    }


# ---------------------------------------------------------------------------
# 4. Arrangement & impact dynamics analysis
# ---------------------------------------------------------------------------


def analyze_arrangement_and_impact(
    audio: Any,
    sr: int | float,
    *,
    bpm: float | None = None,
) -> dict[str, Any]:
    """Compute bar-level energy, sub-energy, pre-drop cutout, and centroid trajectories for honest drop & dynamics scoring."""
    import numpy as np

    pkg = _pkg()
    bpm_val = pkg._validate_bpm(bpm)
    _arr, mono, rate, _is_stereo, duration_sec, is_silent = pkg._prepare_audio(audio, sr)
    min_sec = pkg.MIN_CRITIQUE_SECONDS
    if is_silent or duration_sec < min_sec or len(mono) < 64:
        return {
            "silent": is_silent, "too_short": duration_sec < min_sec,
            "duration_sec": _rf(duration_sec, 3), "bar_sec": _rf(4.0 * 60.0 / bpm_val, 3) if bpm_val else 2.0,
            "bar_count": 0, "bars": [], "dynamic_range_db": 0.0,
            "drop_impact_db": 0.0, "drop_bar": None, "drop_time_sec": None,
            "drop_sub_entry_db": 0.0, "drop_cutout_db": 0.0,
            "drop_fused_impact_db": 0.0, "drop_brightness_change_hz": 0.0,
            "drop_quieter_than_build": False,
            "has_strong_drop": False, "static_run_bars": 0,
            "score": 0.0 if is_silent else 50.0, "issues": [],
        }

    bar_sec = (4.0 * 60.0 / bpm_val) if bpm_val is not None else 2.0
    sub_mono = pkg._bandpass(mono, rate, 20.0, 120.0, order=4)
    n_bars = max(1, int(math.floor(duration_sec / bar_sec + 1e-6)))
    if duration_sec - n_bars * bar_sec >= 0.35 * bar_sec:
        n_bars += 1

    bars: list[dict[str, Any]] = []
    bar_meta: list[dict[str, float]] = []
    cut_win = max(16, int(round(0.12 * rate)))
    cut_hop = max(8, int(round(0.04 * rate)))

    for idx in range(n_bars):
        t0, t1 = idx * bar_sec, min(duration_sec, (idx + 1) * bar_sec)
        s0, s1 = max(0, int(round(t0 * rate))), min(len(mono), int(round(t1 * rate)))
        if s1 <= s0:
            continue
        seg, sub_seg = mono[s0:s1], sub_mono[s0:s1]
        p, sub_p = float(np.mean(seg * seg)), float(np.mean(sub_seg * sub_seg))
        rms_db = _clamp(10.0 * math.log10(max(p, 1e-18)), -90.0, 6.0)
        sub_db = _clamp(10.0 * math.log10(max(sub_p, 1e-18)), -90.0, 6.0)

        # Sub-bar envelope metrics for pre-drop silence cutout detection (e.g. 1-beat or 1/2-beat drop-out).
        n_seg = len(seg)
        body_end = max(1, int(round(0.65 * n_seg)))
        body_p = float(np.mean(seg[:body_end] ** 2))
        body_rms_db = _clamp(10.0 * math.log10(max(body_p, 1e-18)), -90.0, 6.0)
        tail_start = max(0, int(round(0.60 * n_seg)))
        tail_seg = seg[tail_start:]
        if len(tail_seg) >= cut_win:
            min_tail_p = min(
                float(np.mean(tail_seg[k : k + cut_win] ** 2))
                for k in range(0, len(tail_seg) - cut_win + 1, cut_hop)
            )
            tail_min_rms_db = _clamp(10.0 * math.log10(max(min_tail_p, 1e-18)), -90.0, 6.0)
        elif len(tail_seg) > 0:
            tail_min_rms_db = _clamp(10.0 * math.log10(max(float(np.mean(tail_seg ** 2)), 1e-18)), -90.0, 6.0)
        else:
            tail_min_rms_db = rms_db
        cutout_dip_db = max(0.0, max(body_rms_db, -60.0) - max(tail_min_rms_db, -90.0)) if body_rms_db > -50.0 else 0.0

        centroid_hz = 0.0
        if p > 1e-16 and len(seg) >= 32:
            n_fft = min(4096, 2 ** int(math.floor(math.log2(len(seg)))))
            step = max(n_fft // 2, 1)
            n_win = max(1, 1 + (len(seg) - n_fft) // step)
            win = np.hanning(n_fft)
            freqs = np.fft.rfftfreq(n_fft, 1.0 / rate)
            acc = np.zeros(len(freqs), dtype=np.float64)
            for k in range(n_win):
                acc += np.abs(np.fft.rfft(seg[k * step : k * step + n_fft] * win)) ** 2
            tot = float(np.sum(acc))
            if tot > 1e-24:
                centroid_hz = float(np.sum(freqs * acc) / tot)

        bars.append({
            "bar": idx + 1, "start_sec": _rf(t0, 2), "end_sec": _rf(t1, 2),
            "rms_db": _rf(rms_db, 2), "sub_db": _rf(sub_db, 2),
            "centroid_hz": _rf(centroid_hz, 1), "cutout_dip_db": _rf(cutout_dip_db, 2),
        })
        bar_meta.append({"body_rms_db": body_rms_db, "cutout_dip_db": cutout_dip_db})

    active_bars = [b for b in bars if b["rms_db"] > -65.0]
    dynamic_range_db = (max(b["rms_db"] for b in active_bars) - min(b["rms_db"] for b in active_bars)) if active_bars else 0.0

    # Fused drop detection: combines broadband RMS jump + audible sub-band entry + pre-drop silence cutout.
    drop_impact_db, drop_bar, drop_time_sec = 0.0, None, None
    drop_sub_entry_db = drop_cutout_db = drop_fused_impact_db = drop_brightness_change_hz = 0.0
    best_fused = -1e9
    for idx_t, (prev_b, next_b) in enumerate(zip(bars, bars[1:])):
        if next_b["rms_db"] <= -55.0:
            continue
        prev_meta = bar_meta[idx_t]
        rms_jump = max(next_b["rms_db"], -60.0) - max(prev_b["rms_db"], -60.0)
        sub_jump = max(next_b["sub_db"], -60.0) - max(prev_b["sub_db"], -60.0)
        cutout_db = prev_meta["cutout_dip_db"]

        audible_sub = next_b["sub_db"] > -42.0 and next_b["sub_db"] >= next_b["rms_db"] - 20.0
        sub_contrib = (0.60 * max(0.0, sub_jump)) if audible_sub else 0.0
        cutout_contrib = (
            0.35 * max(0.0, cutout_db - 6.0)
            if (cutout_db >= 10.0 and next_b["rms_db"] >= prev_meta["body_rms_db"] - 4.0)
            else 0.0
        )
        if rms_jump >= -2.5:
            fused = rms_jump + sub_contrib + cutout_contrib
        else:
            fused = rms_jump + 0.20 * sub_contrib + 0.15 * cutout_contrib

        if fused > best_fused and fused > 0.0:
            best_fused = fused
            drop_fused_impact_db = fused
            drop_impact_db = rms_jump
            drop_bar = int(next_b["bar"])
            drop_time_sec = float(next_b["start_sec"])
            drop_sub_entry_db = sub_jump
            drop_cutout_db = cutout_db
            drop_brightness_change_hz = next_b["centroid_hz"] - prev_b["centroid_hz"]

    # Detect anti-climactic drops where the post-build section is noticeably quieter than the build-up.
    drop_quieter_than_build = False
    build_to_drop_delta_db = 0.0
    if len(active_bars) >= 4:
        peak_idx = max(range(len(bars)), key=lambda i: bars[i]["rms_db"])
        after_peak = [b for b in bars[peak_idx + 1 :] if b["rms_db"] > -45.0]
        if len(after_peak) >= 2:
            post_median = float(np.median([b["rms_db"] for b in after_peak]))
            post_max = max(b["rms_db"] for b in after_peak)
            deficit = bars[peak_idx]["rms_db"] - post_median
            if deficit >= 2.0 and post_max <= bars[peak_idx]["rms_db"] - 1.5:
                drop_quieter_than_build = True
                build_to_drop_delta_db = -deficit

    if not drop_quieter_than_build and drop_bar is not None and drop_bar >= 2:
        d_idx = drop_bar - 1
        prev_body = bar_meta[d_idx - 1]["body_rms_db"]
        if bars[d_idx]["rms_db"] < prev_body - 2.0:
            drop_quieter_than_build = True
            build_to_drop_delta_db = bars[d_idx]["rms_db"] - prev_body

    has_strong_drop = (not drop_quieter_than_build) and (
        drop_impact_db >= 4.0
        or (drop_impact_db >= 2.0 and drop_sub_entry_db >= 4.0)
        or (drop_sub_entry_db >= 8.0 and drop_impact_db >= -1.5)
        or (drop_cutout_db >= 12.0 and drop_sub_entry_db >= 4.0 and drop_impact_db >= -1.5)
        or (drop_cutout_db >= 18.0 and drop_impact_db >= 0.5)
    )

    best_run_len = best_run_start = 0
    best_run_dr = best_run_cv = 0.0
    m = len(bars)
    for i in range(m):
        if bars[i]["rms_db"] <= -65.0:
            continue
        min_r = max_r = bars[i]["rms_db"]
        min_c = max_c = sum_c = bars[i]["centroid_hz"]
        for j in range(i, m):
            if bars[j]["rms_db"] <= -65.0:
                break
            r_val, c_val = bars[j]["rms_db"], bars[j]["centroid_hz"]
            min_r, max_r = min(min_r, r_val), max(max_r, r_val)
            min_c, max_c = min(min_c, c_val), max(max_c, c_val)
            if j > i:
                sum_c += c_val
            run_len = j - i + 1
            dr = max_r - min_r
            cv = (max_c - min_c) / max(sum_c / float(run_len), 1.0)
            if dr < 1.0 and cv < 0.12:
                if run_len > best_run_len:
                    best_run_len, best_run_start, best_run_dr, best_run_cv = run_len, i, dr, cv
            else:
                break

    issues: list[dict[str, Any]] = []
    score = 100.0
    if best_run_len >= 8:
        sev = "high" if best_run_len >= 12 else "medium"
        score -= 36.0 if sev == "high" else 22.0
        start_b = bars[best_run_start]
        issues.append({
            "severity": sev, "category": "arrangement_fatigue",
            "message": (
                f"Static arrangement loop from bar {start_b['bar']} ({start_b['start_sec']:.1f}s) "
                f"for {best_run_len} consecutive bars (< 1.0 dB level swing, "
                f"{best_run_cv * 100:.1f}% brightness change): add fills, filter sweeps, or drops."
            ),
            "bar": int(start_b["bar"]), "time_sec": _rf(start_b["start_sec"], 2),
            "metric": {
                "static_run_bars": int(best_run_len),
                "dynamic_range_db": _rf(best_run_dr, 2),
                "centroid_variation_ratio": _rf(best_run_cv, 3),
            },
        })

    if drop_quieter_than_build:
        sev = "high" if abs(build_to_drop_delta_db) >= 4.0 else "medium"
        score -= min(32.0, 16.0 + abs(build_to_drop_delta_db) * 3.0)
        issues.append({
            "severity": sev, "category": "weak_drop_impact",
            "message": (
                f"Drop lands quieter than the build-up ({build_to_drop_delta_db:+.1f} dB energy shift): "
                f"automate build-up volume/high-pass down by 2–4 dB so the drop hits harder."
            ),
            "bar": drop_bar, "time_sec": _rf(drop_time_sec or 0.0, 2),
            "metric": {
                "build_to_drop_delta_db": _rf(build_to_drop_delta_db, 2),
                "drop_impact_db": _rf(drop_impact_db, 2),
                "drop_sub_entry_db": _rf(drop_sub_entry_db, 2),
            },
        })
    elif len(bars) >= 4 and not has_strong_drop:
        score -= 14.0 if dynamic_range_db < 2.5 else 10.0

    return {
        "silent": False, "too_short": False, "duration_sec": _rf(duration_sec, 3),
        "bar_sec": _rf(bar_sec, 3), "bar_count": len(bars), "bars": bars,
        "dynamic_range_db": _rf(dynamic_range_db, 2), "drop_impact_db": _rf(drop_impact_db, 2),
        "drop_bar": drop_bar, "drop_time_sec": _r(drop_time_sec, 2),
        "drop_sub_entry_db": _rf(drop_sub_entry_db, 2),
        "drop_cutout_db": _rf(drop_cutout_db, 2),
        "drop_fused_impact_db": _rf(drop_fused_impact_db, 2),
        "drop_brightness_change_hz": _rf(drop_brightness_change_hz, 1),
        "drop_quieter_than_build": bool(drop_quieter_than_build),
        "has_strong_drop": bool(has_strong_drop), "static_run_bars": int(best_run_len),
        "score": _rf(_clamp(score, 0.0, 100.0), 1), "issues": issues,
    }
