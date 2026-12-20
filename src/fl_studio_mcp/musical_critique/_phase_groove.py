"""Audio loading, validation, 20-120 Hz sub-phase analysis, and onset groove pocket analysis.

Heavy optional audio dependencies (``numpy``, ``scipy``, ``soundfile``) are imported
strictly lazily inside functions so importing this module keeps server startup fast.
"""

from __future__ import annotations

import logging
import math
import os
import struct
import sys
import wave
from pathlib import Path
from typing import Any

log = logging.getLogger(__name__)


def _pkg() -> Any:
    """Resolve the package façade dynamically so monkeypatching `musical_critique.*` always works."""
    return sys.modules[__package__]

MAX_CRITIQUE_SECONDS = 300.0
MIN_CRITIQUE_SECONDS = 0.3


def _r(value: float | None, digits: int = 2) -> float | None:
    if value is None:
        return None
    f = float(value)
    return round(f, digits) if math.isfinite(f) else None


def _rf(value: float, digits: int = 2, default: float = 0.0) -> float:
    f = float(value)
    return round(f, digits) if math.isfinite(f) else default


def _clamp(value: float, lo: float, hi: float) -> float:
    return lo if not math.isfinite(value) else max(lo, min(hi, float(value)))


def _validate_sr(sr: int | float) -> int:
    if isinstance(sr, bool) or not isinstance(sr, (int, float)):
        raise ValueError(f"sr must be a positive number, got {sr!r}")
    val = float(sr)
    if not math.isfinite(val) or val < 1000.0:
        raise ValueError(f"sr must be a finite sample rate >= 1000 Hz, got {sr!r}")
    return int(round(val))


def _validate_bpm(bpm: float | None) -> float | None:
    if bpm is None:
        return None
    if isinstance(bpm, bool) or not isinstance(bpm, (int, float)):
        raise ValueError(f"bpm must be a number, got {bpm!r}")
    val = float(bpm)
    if not math.isfinite(val) or not 20.0 <= val <= 400.0:
        raise ValueError(f"bpm must be finite and between 20 and 400, got {bpm!r}")
    return val


def _issue(severity: str, category: str, message: str, metric: dict[str, Any], *, bar: int | None = None, time_sec: float = 0.0) -> dict[str, Any]:
    return {"severity": severity, "category": category, "message": message, "bar": bar, "time_sec": time_sec, "metric": metric}


def _prepare_audio_with_dc(audio: Any, sr: int | float) -> tuple[Any, Any, int, bool, float, bool, float]:
    """Normalize input array, subtract per-channel DC mean, and measure silence + dc_offset."""
    import numpy as np

    from ..loudness import downmix_to_stereo

    rate = _pkg()._validate_sr(sr)
    arr = np.asarray(audio, dtype=np.float64)
    if arr.size == 0:
        return np.zeros((0, 1), dtype=np.float64), np.zeros(0, dtype=np.float64), rate, False, 0.0, True, 0.0
    if arr.ndim == 1:
        arr = arr[:, None]
    elif arr.ndim == 2:
        if arr.shape[1] > 2:
            arr = downmix_to_stereo(arr, keep_mono=True)
    else:
        raise ValueError(f"audio must be 1D (frames,) or 2D (frames, channels), got shape {arr.shape}")

    arr = np.nan_to_num(arr, nan=0.0, posinf=0.0, neginf=0.0)
    dc_mean = np.mean(arr, axis=0, keepdims=True)
    dc_offset = float(np.max(np.abs(dc_mean))) if dc_mean.size else 0.0
    arr = arr - dc_mean
    is_stereo = arr.shape[1] >= 2
    mono = arr.mean(axis=1) if is_stereo else arr[:, 0]
    duration_sec = len(mono) / float(rate)
    peak = float(np.max(np.abs(arr))) if arr.size else 0.0
    rms = float(np.sqrt(np.mean(arr * arr))) if arr.size else 0.0
    return arr, mono, rate, is_stereo, duration_sec, (peak < 1e-8 or rms < 1e-9), dc_offset


def _prepare_audio(audio: Any, sr: int | float) -> tuple[Any, Any, int, bool, float, bool]:
    arr, mono, rate, is_stereo, duration_sec, is_silent, _dc = _pkg()._prepare_audio_with_dc(audio, sr)
    return arr, mono, rate, is_stereo, duration_sec, is_silent


def _read_wav_stdlib(path: Path, max_seconds: float) -> tuple[Any, int]:
    """Stdlib WAV fallback supporting PCM 8/16/24/32-bit and IEEE float32."""
    import numpy as np

    from ..loudness import downmix_to_stereo

    if path.is_file() and path.stat().st_size == 0:
        raise ValueError(f"Audio file is empty: {path}")

    try:
        with wave.open(str(path), "rb") as wf:
            ch, width, sr = wf.getnchannels(), wf.getsampwidth(), wf.getframerate()
            if sr <= 0 or ch < 1:
                raise ValueError(f"Invalid WAV header in {path}")
            raw = wf.readframes(min(wf.getnframes(), int(sr * max_seconds)))
    except (wave.Error, EOFError, OSError):
        try:
            data_bytes = path.read_bytes()
        except OSError as exc:
            raise ValueError(f"Could not decode audio file '{path}': {exc}") from exc
        if len(data_bytes) < 44 or data_bytes[:4] != b"RIFF" or data_bytes[8:12] != b"WAVE":
            raise ValueError(f"Could not decode audio file '{path}': invalid RIFF/WAVE header") from None
        fmt_tag = channels = sr = bits = 0
        payload = b""
        pos = 12
        while pos + 8 <= len(data_bytes):
            cid = data_bytes[pos : pos + 4]
            (csz,) = struct.unpack_from("<I", data_bytes, pos + 4)
            start, end = pos + 8, min(len(data_bytes), pos + 8 + csz)
            if cid == b"fmt " and end - start >= 16:
                fmt_tag, channels, sr, _avg, _align, bits = struct.unpack_from("<HHIIHH", data_bytes, start)
            elif cid == b"data":
                payload = data_bytes[start:end]
            pos = start + csz + (csz & 1)
        if fmt_tag != 3 or bits != 32 or channels < 1 or sr <= 0:
            raise ValueError(f"Could not decode audio file '{path}': unsupported WAV format") from None
        n_frames = min(len(payload) // (channels * 4), int(sr * max_seconds))
        arr_f = np.frombuffer(payload[: n_frames * channels * 4], dtype="<f4").astype(np.float64).reshape(n_frames, channels)
        if not np.isfinite(arr_f).all():
            raise ValueError("Audio contains non-finite (NaN/Inf) samples")
        if channels > 2:
            arr_f = downmix_to_stereo(arr_f, keep_mono=True)
        return arr_f, sr

    if width == 1:
        arr = (np.frombuffer(raw, dtype=np.uint8).astype(np.float64) - 128.0) / 128.0
    elif width == 2:
        arr = np.frombuffer(raw, dtype="<i2").astype(np.float64) / 32768.0
    elif width == 3:
        b = np.frombuffer(raw, dtype=np.uint8)
        b = b[: len(b) - len(b) % 3].reshape(-1, 3).astype(np.int32)
        ints = b[:, 0] | (b[:, 1] << 8) | (b[:, 2] << 16)
        arr = np.where(ints >= (1 << 23), ints - (1 << 24), ints).astype(np.float64) / float(1 << 23)
    elif width == 4:
        arr = np.frombuffer(raw, dtype="<i4").astype(np.float64) / float(1 << 31)
    else:
        raise ValueError(f"Unsupported WAV sample width ({width} bytes) in {path}")
    n_frames = len(arr) // ch
    out = arr[: n_frames * ch].reshape(n_frames, ch)
    if ch > 2:
        out = downmix_to_stereo(out, keep_mono=True)
    return out, sr


def load_audio_samples(path: str | os.PathLike[str], *, max_seconds: float = MAX_CRITIQUE_SECONDS) -> tuple[Any, int]:
    """Load an audio file into ``(samples_2d_float64, sample_rate)`` lazily."""
    import numpy as np

    from ..loudness import downmix_to_stereo

    p = Path(path).expanduser()
    if not p.is_file():
        raise FileNotFoundError(f"Audio file not found: {p}")
    if p.stat().st_size == 0:
        raise ValueError(f"Audio file is empty: {p}")
    try:
        import soundfile as sf
    except (ImportError, OSError):
        sf = None
    if sf is not None:
        try:
            with sf.SoundFile(str(p)) as src:
                sr = int(src.samplerate)
                if sr <= 0:
                    raise ValueError(f"Invalid sample rate in {p}")
                limit = min(src.frames, int(sr * max_seconds)) if src.frames > 0 else int(sr * max_seconds)
                data = src.read(frames=limit, dtype="float64", always_2d=True)
        except Exception as exc:
            if p.suffix.lower() != ".wav":
                if isinstance(exc, ValueError):
                    raise
                raise ValueError(f"Could not decode audio file '{p}': {exc}") from exc
        else:
            if not np.isfinite(data).all():
                raise ValueError("Audio contains non-finite (NaN/Inf) samples")
            if data.shape[1] > 2:
                data = downmix_to_stereo(data, keep_mono=True)
            return data, sr
    return _pkg()._read_wav_stdlib(p, max_seconds)


def _bandpass(x: Any, sr: int, lo_hz: float, hi_hz: float, order: int = 4) -> Any:
    """Zero-phase (when long enough) Butterworth bandpass filter with Nyquist guards."""
    import numpy as np
    from scipy import signal

    nyq = sr / 2.0
    lo, hi = max(1.0, min(lo_hz, nyq * 0.85)), min(hi_hz, nyq * 0.92)
    if len(x) < 16 or hi <= lo * 1.05:
        return np.zeros_like(x)
    sos = signal.butter(order, [lo, hi], btype="bandpass", fs=sr, output="sos")
    return signal.sosfiltfilt(sos, x, axis=0) if len(x) > 3 * (2 * len(sos) + 1) else signal.sosfilt(sos, x, axis=0)


def _stft_magnitude(mono: Any, sr: int | float, n_fft: int, hop: int) -> tuple[Any, Any, Any]:
    """Compute magnitude STFT `(n_frames, n_bins)`, `freqs`, and `frame_times` with numpy."""
    import numpy as np

    pad = n_fft // 2
    padded = np.pad(mono, (pad, pad))
    n_frames = max(1, 1 + (len(padded) - n_fft) // hop)
    win = np.hanning(n_fft + 1)[:-1]
    freqs = np.fft.rfftfreq(n_fft, 1.0 / sr)
    mag = np.empty((n_frames, n_fft // 2 + 1), dtype=np.float64)
    for s in range(0, n_frames, 1024):
        e = min(n_frames, s + 1024)
        idx = np.arange(n_fft)[None, :] + hop * np.arange(s, e)[:, None]
        mag[s:e] = np.abs(np.fft.rfft(padded[idx] * win, axis=1))
    return mag, freqs, (np.arange(n_frames) * hop) / float(sr)


# ---------------------------------------------------------------------------
# 1. Sub phase & low-end analysis
# ---------------------------------------------------------------------------


def _stereo_band_phase(band: Any) -> tuple[float, float, float]:
    """Return `(lr_correlation, mono_loss_db, avg_channel_energy)` with subnormal/BLAS FP guards."""
    import numpy as np

    if band.shape[1] < 2:
        return 1.0, 0.0, float(np.mean(band[:, 0] ** 2))
    left, right = band[:, 0], band[:, 1]
    e_avg = 0.5 * (float(np.mean(left * left)) + float(np.mean(right * right)))
    if e_avg <= 1e-18:
        return 1.0, 0.0, 0.0
    mid = 0.5 * (left + right)
    loss_db = _clamp(10.0 * math.log10(max(float(np.mean(mid * mid)), 1e-18) / max(e_avg, 1e-18)), -60.0, 0.0)
    lc = left - float(np.mean(left))
    rc = right - float(np.mean(right))
    lc = np.where(np.abs(lc) < 1e-15, 0.0, lc)
    rc = np.where(np.abs(rc) < 1e-15, 0.0, rc)
    with np.errstate(divide="ignore", over="ignore", invalid="ignore"):
        denom = math.sqrt(float(np.dot(lc, lc)) * float(np.dot(rc, rc)))
        dot_lr = float(np.dot(lc, rc))
    return (_clamp(dot_lr / denom, -1.0, 1.0) if denom > 1e-20 else 1.0), loss_db, e_avg


def analyze_sub_phase_and_low_end(audio: Any, sr: int | float) -> dict[str, Any]:
    """Analyze 20-120 Hz mono-cancellation loss/phase, low-end sustain crowding, and 200-450 Hz mud."""
    import numpy as np

    pkg = _pkg()
    arr, mono, rate, is_stereo, duration_sec, is_silent = pkg._prepare_audio(audio, sr)
    min_sec = pkg.MIN_CRITIQUE_SECONDS
    base = {
        "silent": is_silent, "too_short": duration_sec < min_sec,
        "is_stereo": is_stereo, "duration_sec": _rf(duration_sec, 3),
        "sub_correlation": 1.0, "mono_loss_db": 0.0, "low_mid_correlation": 1.0, "low_mid_mono_loss_db": 0.0,
        "sub_rms_dbfs": -90.0, "sub_energy_ratio": 0.0, "sub_onset_count": 0, "sub_onset_density_per_sec": 0.0,
        "sub_sustain_ratio": 0.0, "sub_crest_db": 0.0, "mud_to_midhigh_db": 0.0, "mud_energy_ratio": 0.0,
        "low_mid_energy_ratio": 0.0, "score": 0.0 if is_silent else 50.0, "issues": [],
    }
    if is_silent or duration_sec < min_sec or len(mono) < 32:
        return base

    sub = pkg._bandpass(arr, rate, 20.0, 120.0, order=4)
    low_mid = pkg._bandpass(arr, rate, 120.0, 300.0, order=4)
    mud = pkg._bandpass(mono, rate, 200.0, 450.0, order=4)
    mid_high = pkg._bandpass(mono, rate, 500.0, min(8000.0, rate * 0.45), order=4)

    total_energy = float(np.mean(arr * arr))
    sub_corr, mono_loss_db, sub_e_avg = _stereo_band_phase(sub)
    lm_corr, lm_loss_db, lm_e_avg = _stereo_band_phase(low_mid)
    sub_rms_db = _clamp(10.0 * math.log10(max(sub_e_avg, 1e-18)), -90.0, 6.0)
    sub_energy_ratio = _clamp(sub_e_avg / max(total_energy, 1e-18), 0.0, 1.0)
    lm_energy_ratio = _clamp(lm_e_avg / max(total_energy, 1e-18), 0.0, 1.0)
    has_sub_energy = (sub_rms_db > -55.0) and (sub_energy_ratio > 1e-4)

    # Sub-band envelope (20 ms RMS, 10 ms hop) for kick/808 onset density & sustain crowding.
    win_n, hop_n = max(16, int(round(rate * 0.020))), max(8, int(round(rate * 0.010)))
    sub_inst_power = np.mean(sub * sub, axis=1)
    if len(sub_inst_power) >= win_n:
        starts = np.arange(1 + (len(sub_inst_power) - win_n) // hop_n) * hop_n
        cs = np.concatenate(([0.0], np.cumsum(sub_inst_power)))
        sub_env = np.sqrt(np.maximum(0.0, (cs[starts + win_n] - cs[starts]) / float(win_n)))
    else:
        sub_env = np.array([math.sqrt(max(sub_e_avg, 0.0))], dtype=np.float64)

    p95_env = float(np.percentile(sub_env, 95)) if len(sub_env) else 0.0
    med_env = float(np.median(sub_env)) if len(sub_env) else 0.0
    sub_sustain_ratio = _clamp(med_env / max(p95_env, 1e-12), 0.0, 1.0) if p95_env > 1e-8 else 0.0
    sub_peak = float(np.max(np.abs(sub))) if sub.size else 0.0
    sub_crest_db = (
        _clamp(20.0 * math.log10(max(sub_peak, 1e-12) / max(math.sqrt(sub_e_avg), 1e-12)), 0.0, 40.0)
        if sub_e_avg > 1e-18 else 0.0
    )

    sub_onset_count = 0
    if len(sub_env) >= 5 and p95_env > 1e-6:
        diff_env = np.maximum(0.0, np.diff(sub_env, prepend=sub_env[:1]))
        thresh = max(0.18 * float(np.max(diff_env)), 0.08 * p95_env)
        refrac = max(1, int(round(0.080 / (hop_n / float(rate)))))
        last_idx = -refrac
        for i in range(1, len(diff_env) - 1):
            if i - last_idx >= refrac and diff_env[i] >= thresh and diff_env[i] >= diff_env[i - 1] and diff_env[i] > diff_env[i + 1]:
                sub_onset_count += 1
                last_idx = i
    sub_onset_density = sub_onset_count / max(duration_sec, 1e-3)

    mud_energy, mid_high_energy, mono_total = float(np.mean(mud * mud)), float(np.mean(mid_high * mid_high)), float(np.mean(mono * mono))
    mud_ratio = _clamp(mud_energy / max(mono_total, 1e-18), 0.0, 1.0)
    mid_high_ratio = _clamp(mid_high_energy / max(mono_total, 1e-18), 0.0, 1.0)
    mud_to_midhigh_db = (
        _clamp(10.0 * math.log10(max(mud_energy, 1e-18) / max(mid_high_energy, 1e-18)), -60.0, 60.0)
        if (mud_energy > 1e-18 or mid_high_energy > 1e-18) else 0.0
    )

    issues: list[dict[str, Any]] = []
    score = 100.0
    if is_stereo and has_sub_energy and (sub_corr < 0.5 or mono_loss_db < -3.0):
        sev = "high" if (sub_corr < 0.2 or mono_loss_db < -3.0) else "medium"
        score -= 45.0 if sev == "high" else 22.0
        issues.append(_issue(
            sev, "sub_phase_cancellation",
            f"Sub-bass (20–120 Hz) loses {abs(mono_loss_db):.1f} dB in mono (L/R correlation {sub_corr:+.2f}); low end will collapse on club/mono systems.",
            {"mono_loss_db": _rf(mono_loss_db, 2), "sub_correlation": _rf(sub_corr, 3), "sub_rms_dbfs": _rf(sub_rms_db, 2)},
        ))

    if has_sub_energy and sub_onset_count >= 3 and sub_onset_density >= 1.2 and sub_sustain_ratio > 0.65:
        sev = "high" if sub_sustain_ratio > 0.80 else "medium"
        score -= 22.0 if sev == "high" else 14.0
        issues.append(_issue(
            sev, "low_end_crowding",
            f"Low-end sustain crowding detected (sustain ratio {sub_sustain_ratio:.2f} with {sub_onset_density:.1f} sub hits/s): kick and 808/bass likely overlap without sidechain space.",
            {"sub_sustain_ratio": _rf(sub_sustain_ratio, 3), "sub_onset_density_per_sec": _rf(sub_onset_density, 2), "sub_crest_db": _rf(sub_crest_db, 2)},
        ))

    if (
        (mud_ratio > 0.25 and mid_high_ratio > 0.02 and mud_to_midhigh_db > 6.0)
        or (mud_ratio > 0.34 and mid_high_ratio > 0.02 and mud_to_midhigh_db > 4.2)
        or (mud_ratio > 0.45 and sub_energy_ratio > 0.10 and mud_to_midhigh_db > 6.0)
    ):
        sev = "high" if mud_to_midhigh_db > 10.0 else "medium"
        score -= 24.0 if sev == "high" else 14.0
        issues.append(_issue(
            sev, "low_mid_mud",
            f"Muddy 200–450 Hz buildup ({mud_to_midhigh_db:+.1f} dB over 500–8000 Hz, {mud_ratio * 100:.0f}% of mix energy) is masking upper-mid clarity.",
            {"mud_to_midhigh_db": _rf(mud_to_midhigh_db, 2), "mud_energy_ratio": _rf(mud_ratio, 3)},
        ))

    base.update({
        "silent": False, "too_short": False,
        "sub_correlation": _rf(sub_corr, 3), "mono_loss_db": _rf(mono_loss_db, 2),
        "low_mid_correlation": _rf(lm_corr, 3), "low_mid_mono_loss_db": _rf(lm_loss_db, 2),
        "sub_rms_dbfs": _rf(sub_rms_db, 2), "sub_energy_ratio": _rf(sub_energy_ratio, 4),
        "sub_onset_count": int(sub_onset_count), "sub_onset_density_per_sec": _rf(sub_onset_density, 2),
        "sub_sustain_ratio": _rf(sub_sustain_ratio, 3), "sub_crest_db": _rf(sub_crest_db, 2),
        "mud_to_midhigh_db": _rf(mud_to_midhigh_db, 2), "mud_energy_ratio": _rf(mud_ratio, 4),
        "low_mid_energy_ratio": _rf(lm_energy_ratio, 4),
        "score": _rf(_clamp(score, 0.0, 100.0), 1), "issues": issues,
    })
    return base


# ---------------------------------------------------------------------------
# 2. Groove & micro-timing pocket analysis
# ---------------------------------------------------------------------------


def _detect_onsets_and_envelope(mono: Any, sr: int) -> tuple[Any, Any, float, float]:
    """Return `(onset_times_sec, odf_net, frame_rate, pulse_strength)`."""
    import numpy as np

    hop = max(64, int(round(sr * 0.004)))
    n_fft = min(max(256, 2 ** int(round(math.log2(max(256, sr * 0.023))))), max(256, 2 ** int(math.floor(math.log2(max(len(mono), 256))))))
    mag, freqs, frame_times = _pkg()._stft_magnitude(mono, sr, n_fft, hop)
    frame_rate = sr / float(hop)

    peak_mag = float(np.max(mag))
    if peak_mag <= 1e-12 or len(frame_times) < 6:
        return np.zeros(0, dtype=np.float64), np.zeros(len(frame_times), dtype=np.float64), frame_rate, 0.0

    log_mag = np.log1p(120.0 * (mag / peak_mag))
    flux_all = np.maximum(0.0, np.diff(log_mag, axis=0, prepend=log_mag[:1]))
    broad_mask, hf_mask = freqs >= 40.0, freqs >= 1500.0
    odf_broad = flux_all[:, broad_mask].mean(axis=1) if broad_mask.any() else flux_all.mean(axis=1)
    if hf_mask.any() and float(flux_all[:, hf_mask].max()) > 1e-6:
        odf_hf = flux_all[:, hf_mask].mean(axis=1)
        odf = 0.5 * (odf_broad / max(float(odf_broad.max()), 1e-12)) + 0.5 * (odf_hf / max(float(odf_hf.max()), 1e-12))
    else:
        odf = odf_broad / max(float(odf_broad.max()), 1e-12)
    odf = np.convolve(odf, np.array([0.2, 0.6, 0.2]), mode="same")

    med_rad, n = max(3, int(round(0.10 * frame_rate))), len(odf)
    local_med = np.array([float(np.median(odf[max(0, i - med_rad) : min(n, i + med_rad + 1)])) for i in range(n)])
    odf_net = np.maximum(0.0, odf - local_med)

    interior = odf[2 : max(3, n - 2)]
    med_int = float(np.median(interior)) if len(interior) else 0.0
    p99_int = float(np.percentile(interior, 99)) if len(interior) else 0.0
    pulse_strength = 0.0 if p99_int <= 1e-4 else (1.0 if med_int <= 1e-4 else _clamp((p99_int / med_int - 2.0) / 6.0, 0.0, 1.0))

    max_net = float(np.max(odf_net))
    if max_net <= 1e-4 or pulse_strength < 0.12:
        return np.zeros(0, dtype=np.float64), odf_net, frame_rate, pulse_strength

    peak_rad, refrac, thresh = max(2, int(round(0.018 * frame_rate))), max(2, int(round(0.045 * frame_rate))), max(0.16 * max_net, 0.06)
    peaks: list[int] = []
    last_p = -refrac
    for i in range(1, n - 1):
        val = odf_net[i]
        if val < thresh or val < float(np.max(odf_net[max(0, i - peak_rad) : min(n, i + peak_rad + 1)])) - 1e-12:
            continue
        if i - last_p < refrac:
            if peaks and val > odf_net[peaks[-1]]:
                peaks[-1], last_p = i, i
            continue
        peaks.append(i)
        last_p = i

    times: list[float] = []
    for p in peaks:
        y0, y1, y2 = float(odf[p - 1]), float(odf[p]), float(odf[p + 1])
        denom = y0 - 2.0 * y1 + y2
        delta = _clamp(0.5 * (y0 - y2) / denom, -0.5, 0.5) if abs(denom) > 1e-12 else 0.0
        times.append(max(0.0, (p + delta) / frame_rate))
    return np.asarray(times, dtype=np.float64), odf_net, frame_rate, pulse_strength


def _estimate_tempo(odf_net: Any, onsets: Any, frame_rate: float) -> float | None:
    """Estimate tempo in BPM (65..195) using autocorrelation + IOI cross-check."""
    import numpy as np

    n = len(odf_net)
    if n < 16 or float(np.max(odf_net)) <= 1e-6:
        return None
    centered = odf_net - float(np.mean(odf_net))
    fft_n = 1 << int(math.ceil(math.log2(max(2 * n, 32))))
    spec = np.fft.rfft(centered, n=fft_n)
    acf = np.fft.irfft(spec * np.conj(spec), n=fft_n)[:n]
    if acf[0] <= 1e-12:
        return None
    acf = acf / float(acf[0])

    min_lag, max_lag = max(1, int(math.floor(frame_rate * 60.0 / 195.0))), min(n - 2, int(math.ceil(frame_rate * 60.0 / 65.0)))
    if max_lag <= min_lag + 2:
        return None

    best_score, best_lag = -1e9, min_lag
    for lag in range(min_lag, max_lag + 1):
        prior = math.exp(-0.5 * (math.log2((60.0 * frame_rate / float(lag)) / 120.0) / 0.65) ** 2)
        h2 = float(acf[2 * lag]) if 2 * lag < n else 0.0
        hh = float(acf[lag // 2]) if lag // 2 >= 1 else 0.0
        sc = (float(acf[lag]) + 0.45 * max(0.0, h2) + 0.20 * max(0.0, hh)) * (0.7 + 0.3 * prior)
        if sc > best_score:
            best_score, best_lag = sc, lag

    best_lag_f = float(best_lag)
    if min_lag < best_lag < max_lag:
        y0, y1, y2 = float(acf[best_lag - 1]), float(acf[best_lag]), float(acf[best_lag + 1])
        denom = y0 - 2.0 * y1 + y2
        if abs(denom) > 1e-12:
            best_lag_f += _clamp(0.5 * (y0 - y2) / denom, -0.5, 0.5)

    bpm_est = 60.0 * frame_rate / max(best_lag_f, 1.0)
    if len(onsets) >= 4:
        iois = np.diff(onsets)
        iois = iois[(iois > 0.04) & (iois < 2.0)]
        if len(iois) >= 3:
            med_ioi = float(np.median(iois))
            for mult in (0.25, 0.5, 1.0, 2.0, 4.0):
                ioi_bpm = (60.0 / med_ioi) * mult
                if 65.0 <= ioi_bpm <= 195.0 and abs(ioi_bpm - bpm_est) / max(bpm_est, 1.0) < 0.04:
                    bpm_est = ioi_bpm
                    break
    return _clamp(bpm_est, 40.0, 240.0)


def _fit_pair_grid(onsets: Any, pair_sec: float) -> dict[str, Any]:
    import numpy as np

    def _res(phi: float, swing_ratio: float) -> Any:
        u = ((onsets - phi) % pair_sec) / pair_sec
        d_even = np.minimum(u, 1.0 - u)
        s_even = np.where(u <= 0.5, u, u - 1.0)
        s_odd = u - swing_ratio
        return np.where(d_even <= np.abs(s_odd), s_even, s_odd) * pair_sec

    phi_grid = np.linspace(0.0, pair_sec, 96, endpoint=False)
    t0_mod = float(onsets[0] % pair_sec)
    best_s0_phi, best_s0_cost = t0_mod, 1e9
    for phi in phi_grid:
        rv = _res(float(phi), 0.50)
        cost = float(np.sqrt(np.mean(rv * rv))) + 1e-4 * min(abs(phi - t0_mod), pair_sec - abs(phi - t0_mod)) / pair_sec
        if cost < best_s0_cost:
            best_s0_cost, best_s0_phi = cost, float(phi)

    straight_phi = (best_s0_phi + float(np.median(_res(best_s0_phi, 0.50)))) % pair_sec
    straight_res = _res(straight_phi, 0.50)
    straight_rms = float(np.sqrt(np.mean(straight_res * straight_res)))

    best_sw_phi, best_sw_ratio, best_sw_rms = straight_phi, 0.50, straight_rms
    for phi in phi_grid:
        u = ((onsets - float(phi)) % pair_sec) / pair_sec
        d_even = np.minimum(u, 1.0 - u)
        for s_val in np.linspace(0.50, 0.72, 45):
            d_min = np.minimum(d_even, np.abs(u - float(s_val))) * pair_sec
            rms_v = float(np.sqrt(np.mean(d_min * d_min)))
            if rms_v < best_sw_rms - 1e-6:
                best_sw_rms, best_sw_phi, best_sw_ratio = rms_v, float(phi), float(s_val)

    u_sw = ((onsets - best_sw_phi) % pair_sec) / pair_sec
    odd_positions = u_sw[np.abs(u_sw - best_sw_ratio) < np.minimum(u_sw, 1.0 - u_sw)]
    valid_swing, swing_ratio = False, 0.50
    if len(odd_positions) >= 2 and best_sw_ratio > 0.52:
        odd_med, odd_std = float(np.median(odd_positions)), float(np.std(odd_positions))
        if 0.525 <= odd_med <= 0.72 and odd_std < 0.065 and best_sw_rms < straight_rms * 0.78:
            valid_swing, swing_ratio = True, odd_med

    fitted_res = _res(best_sw_phi, swing_ratio) if valid_swing else straight_res
    fitted_rms = float(np.sqrt(np.mean(fitted_res * fitted_res))) if valid_swing else straight_rms
    anchor_res = _res(t0_mod, swing_ratio if valid_swing else 0.50)
    return {
        "pair_sec": pair_sec, "valid_swing": valid_swing, "swing_ratio": swing_ratio,
        "phi": best_sw_phi if valid_swing else straight_phi, "straight_phi": straight_phi,
        "fitted_rms": fitted_rms, "straight_rms": straight_rms,
        "fitted_res_ms": fitted_res * 1000.0, "anchor_res_ms": anchor_res * 1000.0,
    }


def analyze_groove_and_pocket(audio: Any, sr: int | float, *, bpm: float | None = None) -> dict[str, Any]:
    """Measure rhythmic onset envelope, micro-timing pocket tightness, and swing percentage."""
    import numpy as np

    pkg = _pkg()
    bpm_given = pkg._validate_bpm(bpm)
    _arr, mono, rate, _is_stereo, duration_sec, is_silent = pkg._prepare_audio(audio, sr)
    min_sec = pkg.MIN_CRITIQUE_SECONDS
    base: dict[str, Any] = {
        "silent": is_silent, "too_short": duration_sec < min_sec,
        "duration_sec": _rf(duration_sec, 3), "bpm_estimated": _r(bpm_given, 1), "bpm_used": _r(bpm_given, 1),
        "onset_count": 0, "mean_abs_offset_ms": 0.0, "std_offset_ms": 0.0, "rushed_vs_dragged_bias_ms": 0.0,
        "swing_percent": 50.0, "swing_feel": "straight", "rhythmic_pulse_strength": 0.0,
        "score": 0.0 if is_silent else 50.0, "issues": [],
    }
    if is_silent or duration_sec < min_sec:
        return base

    onsets, odf_net, frame_rate, pulse_strength = pkg._detect_onsets_and_envelope(mono, rate)
    bpm_est = pkg._estimate_tempo(odf_net, onsets, frame_rate)
    bpm_used = bpm_given if bpm_given is not None else bpm_est
    issues: list[dict[str, Any]] = []

    if len(onsets) < 3 or bpm_used is None or pulse_strength < 0.15:
        issues.append(_issue(
            "medium", "weak_rhythmic_pulse",
            f"Weak or ambiguous rhythmic pulse ({len(onsets)} clear transient(s), pulse strength {pulse_strength:.2f}); drums/percussion may lack transient definition.",
            {"onset_count": int(len(onsets)), "rhythmic_pulse_strength": _rf(pulse_strength, 3)},
        ))
        base.update({
            "silent": False, "too_short": False, "bpm_estimated": _r(bpm_est, 1), "bpm_used": _r(bpm_used, 1),
            "onset_count": int(len(onsets)), "rhythmic_pulse_strength": _rf(pulse_strength, 3),
            "score": 68.0, "issues": issues,
        })
        return base

    beat_sec = 60.0 / bpm_used
    step8_sec, step16_sec = beat_sec / 2.0, beat_sec / 4.0
    fit_16, fit_8 = _fit_pair_grid(onsets, step8_sec), _fit_pair_grid(onsets, beat_sec)

    chosen: dict[str, Any] | None = None
    if fit_16["valid_swing"] and fit_8["valid_swing"]:
        chosen = fit_16 if fit_16["fitted_rms"] <= fit_8["fitted_rms"] * 1.15 else fit_8
    elif fit_16["valid_swing"] and fit_16["fitted_rms"] <= fit_8["straight_rms"] * 0.90:
        chosen = fit_16
    elif fit_8["valid_swing"] and fit_8["fitted_rms"] <= fit_16["straight_rms"] * 0.90:
        chosen = fit_8

    if chosen is not None:
        swing_ratio_final = float(chosen["swing_ratio"])
        grid_step_sec = float(chosen["pair_sec"]) / 2.0
        centered_res_ms, anchor_res_ms = chosen["fitted_res_ms"], chosen["anchor_res_ms"]
    else:
        swing_ratio_final, grid_step_sec = 0.50, step16_sec
        u16 = ((onsets - float(fit_16["straight_phi"])) % step16_sec) / step16_sec
        centered_res_ms = np.where(u16 <= 0.5, u16, u16 - 1.0) * step16_sec * 1000.0
        u16_a = ((onsets - float(onsets[0] % step16_sec)) % step16_sec) / step16_sec
        anchor_res_ms = np.where(u16_a <= 0.5, u16_a, u16_a - 1.0) * step16_sec * 1000.0

    mean_abs_offset_ms, std_offset_ms = float(np.mean(np.abs(centered_res_ms))), float(np.std(centered_res_ms))
    rushed_vs_dragged_ms = float(np.mean(anchor_res_ms))
    swing_percent = _clamp(swing_ratio_final * 100.0, 50.0, 75.0)
    swing_feel = (
        "straight" if swing_percent < 53.0
        else ("light_swing" if swing_percent < 58.5 else ("shuffle" if swing_percent < 68.5 else "heavy_swing"))
    )

    score = 100.0
    if len(onsets) >= 4 and std_offset_ms > 22.0:
        sev = "high" if std_offset_ms > 32.0 else "medium"
        score -= 38.0 if sev == "high" else 22.0
        issues.append(_issue(
            sev, "sloppy_timing",
            f"Off-pocket micro-timing detected (std offset {std_offset_ms:.1f} ms, mean abs {mean_abs_offset_ms:.1f} ms at {bpm_used:.1f} BPM; tight pocket is <= 15 ms).",
            {
                "std_offset_ms": _rf(std_offset_ms, 2), "mean_abs_offset_ms": _rf(mean_abs_offset_ms, 2),
                "rushed_vs_dragged_bias_ms": _rf(rushed_vs_dragged_ms, 2), "bpm_used": _rf(bpm_used, 1),
            },
        ))
    elif std_offset_ms > 12.0:
        score -= (std_offset_ms - 12.0) * 1.2

    base.update({
        "silent": False, "too_short": False, "bpm_estimated": _r(bpm_est, 1), "bpm_used": _rf(bpm_used, 1),
        "onset_count": int(len(onsets)), "grid_step_ms": _rf(grid_step_sec * 1000.0, 2),
        "mean_abs_offset_ms": _rf(mean_abs_offset_ms, 2), "std_offset_ms": _rf(std_offset_ms, 2),
        "rushed_vs_dragged_bias_ms": _rf(rushed_vs_dragged_ms, 2), "swing_percent": _rf(swing_percent, 1),
        "swing_feel": swing_feel, "rhythmic_pulse_strength": _rf(pulse_strength, 3),
        "score": _rf(_clamp(score, 0.0, 100.0), 1), "issues": issues,
    })
    return base
