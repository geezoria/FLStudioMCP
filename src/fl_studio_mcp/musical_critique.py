"""Musical & Rhythmic Ears 2.0: sub-phase, groove pocket, tonal clash, and arrangement critique.

Goes beyond raw LUFS and 7-band spectral tilt meters to deliver genuine musical and
rhythmic mix critique using only lazily imported ``numpy`` and ``scipy`` (plus
``soundfile`` with a stdlib ``wave`` fallback for file loading — zero new pip deps):

* :func:`analyze_sub_phase_and_low_end`: 20–120 Hz mono-cancellation loss & phase
  correlation, sub-band onset density / kick-808 sustain crowding, and 200–450 Hz mud.
* :func:`analyze_groove_and_pocket`: broadband/HF spectral-flux onset envelope, tempo
  estimation, 16th-note grid micro-timing pocket tightness, swing percentage, and
  sloppy/weak-pulse flags.
* :func:`analyze_tonal_and_harmonic_clash`: pure-numpy STFT 12-bin chroma,
  Krumhansl-Schmuckler key inference/validation, per-bar out-of-key tonal clash
  timestamps, and 180–450 Hz low-mid harmonic mud entropy.
* :func:`analyze_arrangement_and_impact`: bar-level energy, sub-energy, and spectral
  centroid trajectories detecting drop impact and static-loop arrangement fatigue.
* :func:`critique_samples` / :func:`critique_audio`: unified 0–100 musical score,
  sub-scores, bar/timestamped issues, and actionable fLMCP tool recommendations.

Nothing here prints to stdout (the MCP channel) or imports heavy dependencies at
module import time.
"""

from __future__ import annotations

import logging
import math
import os
import re
import struct
import wave
from pathlib import Path
from typing import Any

log = logging.getLogger(__name__)

MAX_CRITIQUE_SECONDS = 300.0
MIN_CRITIQUE_SECONDS = 0.3

_NOTE_NAMES: tuple[str, ...] = ("C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B")
_NOTE_TO_PC: dict[str, int] = {
    "c": 0, "b#": 0,
    "c#": 1, "db": 1,
    "d": 2,
    "d#": 3, "eb": 3,
    "e": 4, "fb": 4,
    "f": 5, "e#": 5,
    "f#": 6, "gb": 6,
    "g": 7,
    "g#": 8, "ab": 8,
    "a": 9,
    "a#": 10, "bb": 10,
    "b": 11, "cb": 11,
}

# Krumhansl-Schmuckler key profiles (plain tuples -> zero numpy import at load time).
_KS_MAJOR: tuple[float, ...] = (
    6.35, 2.23, 3.48, 2.33, 4.38, 4.09, 2.52, 5.19, 2.39, 3.66, 2.29, 2.88,
)
_KS_MINOR: tuple[float, ...] = (
    6.33, 2.68, 3.52, 5.38, 2.60, 3.53, 2.54, 4.75, 3.98, 2.69, 3.34, 3.17,
)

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
    "": "major",
    "maj": "major",
    "major": "major",
    "ionian": "major",
    "m": "minor",
    "min": "minor",
    "minor": "minor",
    "aeolian": "minor",
    "nat_minor": "minor",
    "natural_minor": "minor",
    "dorian": "dorian",
    "phrygian": "phrygian",
    "lydian": "lydian",
    "mixolydian": "mixolydian",
    "harmonic_minor": "harmonic_minor",
    "melodic_minor": "melodic_minor",
    "pentatonic_major": "pentatonic_major",
    "pentatonic_minor": "pentatonic_minor",
}

_KEY_RE = re.compile(r"^\s*([A-Ga-g])([#b]?)\s*([A-Za-z_ -]*)\s*$")


# ---------------------------------------------------------------------------
# Numeric & audio loading helpers
# ---------------------------------------------------------------------------


def _r(value: float | None, digits: int = 2) -> float | None:
    if value is None:
        return None
    f = float(value)
    if not math.isfinite(f):
        return None
    return round(f, digits)


def _rf(value: float, digits: int = 2, default: float = 0.0) -> float:
    f = float(value)
    if not math.isfinite(f):
        return default
    return round(f, digits)


def _clamp(value: float, lo: float, hi: float) -> float:
    if not math.isfinite(value):
        return lo
    return max(lo, min(hi, float(value)))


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


def _prepare_audio_with_dc(audio: Any, sr: int | float) -> tuple[Any, Any, int, bool, float, bool, float]:
    """Normalize input array, subtract per-channel DC mean, and measure silence + dc_offset."""
    import numpy as np

    rate = _validate_sr(sr)
    arr = np.asarray(audio, dtype=np.float64)
    if arr.size == 0:
        empty_2d = np.zeros((0, 1), dtype=np.float64)
        return empty_2d, np.zeros(0, dtype=np.float64), rate, False, 0.0, True, 0.0
    if arr.ndim == 1:
        arr = arr[:, None]
    elif arr.ndim == 2:
        # Handle standard (frames, channels) shape; cap to first 2 channels.
        arr = arr[:, :2]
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
    is_silent = peak < 1e-8 or rms < 1e-9
    return arr, mono, rate, is_stereo, duration_sec, is_silent, dc_offset


def _prepare_audio(audio: Any, sr: int | float) -> tuple[Any, Any, int, bool, float, bool]:
    """Normalize input array to (stereo_2d_f64, mono_1d_f64, sr_int, is_stereo, duration_sec, is_silent)."""
    arr, mono, rate, is_stereo, duration_sec, is_silent, _dc = _prepare_audio_with_dc(audio, sr)
    return arr, mono, rate, is_stereo, duration_sec, is_silent


def _read_wav_stdlib(path: Path, max_seconds: float) -> tuple[Any, int]:
    """Stdlib WAV fallback supporting PCM 8/16/24/32-bit and IEEE float32."""
    import numpy as np

    try:
        with wave.open(str(path), "rb") as wf:
            ch = wf.getnchannels()
            width = wf.getsampwidth()
            sr = wf.getframerate()
            if sr <= 0 or ch < 1:
                raise ValueError(f"Invalid WAV header in {path}")
            n = min(wf.getnframes(), int(sr * max_seconds))
            raw = wf.readframes(n)
    except wave.Error:
        # Try minimal IEEE float32 WAV parser.
        data_bytes = path.read_bytes()
        if len(data_bytes) < 44 or data_bytes[:4] != b"RIFF" or data_bytes[8:12] != b"WAVE":
            raise ValueError(f"Could not decode audio file: {path}") from None
        fmt_tag = channels = sr = bits = 0
        payload = b""
        pos = 12
        while pos + 8 <= len(data_bytes):
            cid = data_bytes[pos : pos + 4]
            (csz,) = struct.unpack_from("<I", data_bytes, pos + 4)
            start = pos + 8
            end = min(len(data_bytes), start + csz)
            if cid == b"fmt " and end - start >= 16:
                fmt_tag, channels, sr, _avg, _align, bits = struct.unpack_from("<HHIIHH", data_bytes, start)
            elif cid == b"data":
                payload = data_bytes[start:end]
            pos = start + csz + (csz & 1)
        if fmt_tag != 3 or bits != 32 or channels < 1 or sr <= 0:
            raise ValueError(f"Could not decode audio file: {path}") from None
        n_frames = min(len(payload) // (channels * 4), int(sr * max_seconds))
        arr = np.frombuffer(payload[: n_frames * channels * 4], dtype="<f4").astype(np.float64)
        return arr.reshape(n_frames, channels)[:, :2], sr

    if width == 1:
        arr = (np.frombuffer(raw, dtype=np.uint8).astype(np.float64) - 128.0) / 128.0
    elif width == 2:
        arr = np.frombuffer(raw, dtype="<i2").astype(np.float64) / 32768.0
    elif width == 3:
        b = np.frombuffer(raw, dtype=np.uint8)
        b = b[: len(b) - len(b) % 3].reshape(-1, 3).astype(np.int32)
        ints = b[:, 0] | (b[:, 1] << 8) | (b[:, 2] << 16)
        ints = np.where(ints >= (1 << 23), ints - (1 << 24), ints)
        arr = ints.astype(np.float64) / float(1 << 23)
    elif width == 4:
        arr = np.frombuffer(raw, dtype="<i4").astype(np.float64) / float(1 << 31)
    else:
        raise ValueError(f"Unsupported WAV sample width ({width} bytes) in {path}")
    n_frames = len(arr) // ch
    return arr[: n_frames * ch].reshape(n_frames, ch)[:, :2], sr


def load_audio_samples(
    path: str | os.PathLike[str],
    *,
    max_seconds: float = MAX_CRITIQUE_SECONDS,
) -> tuple[Any, int]:
    """Load an audio file into ``(samples_2d_float64, sample_rate)`` lazily."""
    import numpy as np

    p = Path(path).expanduser()
    if not p.is_file():
        raise FileNotFoundError(f"Audio file not found: {p}")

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
            data = np.nan_to_num(data[:, :2], nan=0.0, posinf=0.0, neginf=0.0)
            return data, sr
        except Exception:
            if p.suffix.lower() != ".wav":
                raise
    return _read_wav_stdlib(p, max_seconds)


def _bandpass(x: Any, sr: int, lo_hz: float, hi_hz: float, order: int = 4) -> Any:
    """Zero-phase (when long enough) Butterworth bandpass filter with Nyquist guards."""
    import numpy as np
    from scipy import signal

    nyq = sr / 2.0
    lo = max(1.0, min(lo_hz, nyq * 0.85))
    hi = min(hi_hz, nyq * 0.92)
    if len(x) < 16 or hi <= lo * 1.05:
        return np.zeros_like(x)
    sos = signal.butter(order, [lo, hi], btype="bandpass", fs=sr, output="sos")
    padlen = 3 * (2 * len(sos) + 1)
    if len(x) > padlen:
        return signal.sosfiltfilt(sos, x, axis=0)
    return signal.sosfilt(sos, x, axis=0)


def _sanitize_json(obj: Any) -> Any:
    """Recursively guarantee no NaN or Inf floats exist in the returned structure."""
    if isinstance(obj, float):
        return obj if math.isfinite(obj) else 0.0
    if isinstance(obj, dict):
        return {k: _sanitize_json(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_sanitize_json(v) for v in obj]
    if isinstance(obj, tuple):
        return [_sanitize_json(v) for v in obj]
    return obj


# ---------------------------------------------------------------------------
# 1. Sub phase & low-end analysis
# ---------------------------------------------------------------------------


def analyze_sub_phase_and_low_end(audio: Any, sr: int | float) -> dict[str, Any]:
    """Analyze 20–120 Hz mono-cancellation loss/phase, low-end sustain crowding, and 200–450 Hz mud."""
    import numpy as np

    arr, mono, rate, is_stereo, duration_sec, is_silent = _prepare_audio(audio, sr)
    if is_silent or duration_sec < MIN_CRITIQUE_SECONDS or len(mono) < 32:
        return {
            "silent": is_silent,
            "too_short": duration_sec < MIN_CRITIQUE_SECONDS,
            "is_stereo": is_stereo,
            "duration_sec": _rf(duration_sec, 3),
            "sub_correlation": 1.0,
            "mono_loss_db": 0.0,
            "low_mid_correlation": 1.0,
            "low_mid_mono_loss_db": 0.0,
            "sub_rms_dbfs": -90.0,
            "sub_energy_ratio": 0.0,
            "sub_onset_count": 0,
            "sub_onset_density_per_sec": 0.0,
            "sub_sustain_ratio": 0.0,
            "sub_crest_db": 0.0,
            "mud_to_midhigh_db": 0.0,
            "mud_energy_ratio": 0.0,
            "low_mid_energy_ratio": 0.0,
            "score": 0.0 if is_silent else 50.0,
            "issues": [],
        }

    sub = _bandpass(arr, rate, 20.0, 120.0, order=4)
    low_mid = _bandpass(arr, rate, 120.0, 300.0, order=4)
    mud = _bandpass(mono, rate, 200.0, 450.0, order=4)
    mid_high = _bandpass(mono, rate, 500.0, min(8000.0, rate * 0.45), order=4)

    total_energy = float(np.mean(arr * arr))

    def _stereo_phase(band: Any) -> tuple[float, float, float]:
        if band.shape[1] < 2:
            e = float(np.mean(band[:, 0] ** 2))
            return 1.0, 0.0, e
        left, right = band[:, 0], band[:, 1]
        e_l = float(np.mean(left * left))
        e_r = float(np.mean(right * right))
        e_avg = 0.5 * (e_l + e_r)
        if e_avg <= 1e-18:
            return 1.0, 0.0, 0.0
        mid = 0.5 * (left + right)
        e_mid = float(np.mean(mid * mid))
        loss_db = _clamp(10.0 * math.log10(max(e_mid, 1e-18) / max(e_avg, 1e-18)), -60.0, 0.0)
        lc = left - float(np.mean(left))
        rc = right - float(np.mean(right))
        denom = math.sqrt(float(np.dot(lc, lc)) * float(np.dot(rc, rc)))
        corr = _clamp(float(np.dot(lc, rc)) / denom, -1.0, 1.0) if denom > 1e-20 else 1.0
        return corr, loss_db, e_avg

    sub_corr, mono_loss_db, sub_e_avg = _stereo_phase(sub)
    lm_corr, lm_loss_db, lm_e_avg = _stereo_phase(low_mid)

    sub_rms_db = _clamp(10.0 * math.log10(max(sub_e_avg, 1e-18)), -90.0, 6.0)
    sub_energy_ratio = _clamp(sub_e_avg / max(total_energy, 1e-18), 0.0, 1.0)
    lm_energy_ratio = _clamp(lm_e_avg / max(total_energy, 1e-18), 0.0, 1.0)
    has_sub_energy = (sub_rms_db > -55.0) and (sub_energy_ratio > 1e-4)

    # Sub-band envelope (20 ms RMS, 10 ms hop) for kick/808 onset density & sustain crowding.
    win_n = max(16, int(round(rate * 0.020)))
    hop_n = max(8, int(round(rate * 0.010)))
    sub_inst_power = np.mean(sub * sub, axis=1)
    if len(sub_inst_power) >= win_n:
        n_env = 1 + (len(sub_inst_power) - win_n) // hop_n
        cs = np.concatenate(([0.0], np.cumsum(sub_inst_power)))
        starts = np.arange(n_env) * hop_n
        sub_env = np.sqrt(np.maximum(0.0, (cs[starts + win_n] - cs[starts]) / float(win_n)))
    else:
        sub_env = np.array([math.sqrt(max(sub_e_avg, 0.0))], dtype=np.float64)

    p95_env = float(np.percentile(sub_env, 95)) if len(sub_env) else 0.0
    med_env = float(np.median(sub_env)) if len(sub_env) else 0.0
    sub_sustain_ratio = _clamp(med_env / max(p95_env, 1e-12), 0.0, 1.0) if p95_env > 1e-8 else 0.0
    sub_peak = float(np.max(np.abs(sub))) if sub.size else 0.0
    sub_crest_db = (
        _clamp(20.0 * math.log10(max(sub_peak, 1e-12) / max(math.sqrt(sub_e_avg), 1e-12)), 0.0, 40.0)
        if sub_e_avg > 1e-18
        else 0.0
    )

    # Sub onset counting (positive rise peaks with 80 ms refractory).
    sub_onset_count = 0
    if len(sub_env) >= 5 and p95_env > 1e-6:
        diff_env = np.maximum(0.0, np.diff(sub_env, prepend=sub_env[:1]))
        peak_diff = float(np.max(diff_env))
        thresh = max(0.18 * peak_diff, 0.08 * p95_env)
        refrac = max(1, int(round(0.080 / (hop_n / float(rate)))))
        last_idx = -refrac
        for i in range(1, len(diff_env) - 1):
            if (
                i - last_idx >= refrac
                and diff_env[i] >= thresh
                and diff_env[i] >= diff_env[i - 1]
                and diff_env[i] > diff_env[i + 1]
            ):
                sub_onset_count += 1
                last_idx = i
    sub_onset_density = sub_onset_count / max(duration_sec, 1e-3)

    # Muddy 200-450 Hz buildup relative to 500-8000 Hz mid/high energy.
    mud_energy = float(np.mean(mud * mud))
    mid_high_energy = float(np.mean(mid_high * mid_high))
    mono_total = float(np.mean(mono * mono))
    mud_ratio = _clamp(mud_energy / max(mono_total, 1e-18), 0.0, 1.0)
    mid_high_ratio = _clamp(mid_high_energy / max(mono_total, 1e-18), 0.0, 1.0)
    mud_to_midhigh_db = (
        _clamp(10.0 * math.log10(max(mud_energy, 1e-18) / max(mid_high_energy, 1e-18)), -60.0, 60.0)
        if (mud_energy > 1e-18 or mid_high_energy > 1e-18)
        else 0.0
    )

    issues: list[dict[str, Any]] = []
    score = 100.0

    if is_stereo and has_sub_energy and (sub_corr < 0.5 or mono_loss_db < -3.0):
        sev = "high" if (sub_corr < 0.2 or mono_loss_db < -3.0) else "medium"
        penalty = 45.0 if sev == "high" else 22.0
        score -= penalty
        issues.append({
            "severity": sev,
            "category": "sub_phase_cancellation",
            "message": (
                f"Sub-bass (20–120 Hz) loses {abs(mono_loss_db):.1f} dB in mono "
                f"(L/R correlation {sub_corr:+.2f}); low end will collapse on club/mono systems."
            ),
            "bar": None,
            "time_sec": 0.0,
            "metric": {
                "mono_loss_db": _rf(mono_loss_db, 2),
                "sub_correlation": _rf(sub_corr, 3),
                "sub_rms_dbfs": _rf(sub_rms_db, 2),
            },
        })

    if has_sub_energy and sub_onset_count >= 3 and sub_onset_density >= 1.2 and sub_sustain_ratio > 0.65:
        sev = "high" if sub_sustain_ratio > 0.80 else "medium"
        score -= 22.0 if sev == "high" else 14.0
        issues.append({
            "severity": sev,
            "category": "low_end_crowding",
            "message": (
                f"Low-end sustain crowding detected (sustain ratio {sub_sustain_ratio:.2f} with "
                f"{sub_onset_density:.1f} sub hits/s): kick and 808/bass likely overlap without sidechain space."
            ),
            "bar": None,
            "time_sec": 0.0,
            "metric": {
                "sub_sustain_ratio": _rf(sub_sustain_ratio, 3),
                "sub_onset_density_per_sec": _rf(sub_onset_density, 2),
                "sub_crest_db": _rf(sub_crest_db, 2),
            },
        })

    has_mud_buildup = (
        (mud_ratio > 0.25 and mid_high_ratio > 0.02 and mud_to_midhigh_db > 6.0)
        or (mud_ratio > 0.45 and sub_energy_ratio > 0.10 and mud_to_midhigh_db > 6.0)
    )
    if has_mud_buildup:
        sev = "high" if mud_to_midhigh_db > 10.0 else "medium"
        score -= 24.0 if sev == "high" else 14.0
        issues.append({
            "severity": sev,
            "category": "low_mid_mud",
            "message": (
                f"Muddy 200–450 Hz buildup ({mud_to_midhigh_db:+.1f} dB over 500–8000 Hz, "
                f"{mud_ratio * 100:.0f}% of mix energy) is masking upper-mid clarity."
            ),
            "bar": None,
            "time_sec": 0.0,
            "metric": {
                "mud_to_midhigh_db": _rf(mud_to_midhigh_db, 2),
                "mud_energy_ratio": _rf(mud_ratio, 3),
            },
        })

    return {
        "silent": False,
        "too_short": False,
        "is_stereo": is_stereo,
        "duration_sec": _rf(duration_sec, 3),
        "sub_correlation": _rf(sub_corr, 3),
        "mono_loss_db": _rf(mono_loss_db, 2),
        "low_mid_correlation": _rf(lm_corr, 3),
        "low_mid_mono_loss_db": _rf(lm_loss_db, 2),
        "sub_rms_dbfs": _rf(sub_rms_db, 2),
        "sub_energy_ratio": _rf(sub_energy_ratio, 4),
        "sub_onset_count": int(sub_onset_count),
        "sub_onset_density_per_sec": _rf(sub_onset_density, 2),
        "sub_sustain_ratio": _rf(sub_sustain_ratio, 3),
        "sub_crest_db": _rf(sub_crest_db, 2),
        "mud_to_midhigh_db": _rf(mud_to_midhigh_db, 2),
        "mud_energy_ratio": _rf(mud_ratio, 4),
        "low_mid_energy_ratio": _rf(lm_energy_ratio, 4),
        "score": _rf(_clamp(score, 0.0, 100.0), 1),
        "issues": issues,
    }


# ---------------------------------------------------------------------------
# 2. Groove & micro-timing pocket analysis
# ---------------------------------------------------------------------------


def _stft_magnitude(mono: Any, sr: int | float, n_fft: int, hop: int) -> tuple[Any, Any, Any]:
    """Compute magnitude STFT `(n_frames, n_bins)`, `freqs`, and `frame_times` with numpy."""
    import numpy as np

    pad = n_fft // 2
    padded = np.pad(mono, (pad, pad))
    n_frames = max(1, 1 + (len(padded) - n_fft) // hop)
    win = np.hanning(n_fft + 1)[:-1]
    freqs = np.fft.rfftfreq(n_fft, 1.0 / sr)
    mag = np.empty((n_frames, n_fft // 2 + 1), dtype=np.float64)
    chunk = 1024
    for s in range(0, n_frames, chunk):
        e = min(n_frames, s + chunk)
        idx = np.arange(n_fft)[None, :] + hop * np.arange(s, e)[:, None]
        spec = np.fft.rfft(padded[idx] * win, axis=1)
        mag[s:e] = np.abs(spec)
    frame_times = (np.arange(n_frames) * hop) / float(sr)
    return mag, freqs, frame_times


def _detect_onsets_and_envelope(mono: Any, sr: int) -> tuple[Any, Any, float, float]:
    """Return `(onset_times_sec, odf_net, frame_rate, pulse_strength)`."""
    import numpy as np

    hop = max(64, int(round(sr * 0.004)))
    n_fft = max(256, 2 ** int(round(math.log2(max(256, sr * 0.023)))))
    n_fft = min(n_fft, max(256, 2 ** int(math.floor(math.log2(max(len(mono), 256))))))
    mag, freqs, frame_times = _stft_magnitude(mono, sr, n_fft, hop)
    frame_rate = sr / float(hop)

    peak_mag = float(np.max(mag))
    if peak_mag <= 1e-12 or len(frame_times) < 6:
        return np.zeros(0, dtype=np.float64), np.zeros(len(frame_times), dtype=np.float64), frame_rate, 0.0

    norm_mag = mag / peak_mag
    log_mag = np.log1p(120.0 * norm_mag)
    flux_all = np.maximum(0.0, np.diff(log_mag, axis=0, prepend=log_mag[:1]))

    broad_mask = freqs >= 40.0
    hf_mask = freqs >= 1500.0
    odf_broad = flux_all[:, broad_mask].mean(axis=1) if broad_mask.any() else flux_all.mean(axis=1)
    if hf_mask.any() and float(flux_all[:, hf_mask].max()) > 1e-6:
        odf_hf = flux_all[:, hf_mask].mean(axis=1)
        odf = 0.5 * (odf_broad / max(float(odf_broad.max()), 1e-12)) + 0.5 * (
            odf_hf / max(float(odf_hf.max()), 1e-12)
        )
    else:
        odf = odf_broad / max(float(odf_broad.max()), 1e-12)

    odf = np.convolve(odf, np.array([0.2, 0.6, 0.2]), mode="same")

    # Local adaptive baseline subtraction via sliding window median (approx 200 ms).
    med_rad = max(3, int(round(0.10 * frame_rate)))
    n = len(odf)
    local_med = np.empty(n, dtype=np.float64)
    for i in range(n):
        lo = max(0, i - med_rad)
        hi = min(n, i + med_rad + 1)
        local_med[i] = float(np.median(odf[lo:hi]))
    odf_net = np.maximum(0.0, odf - local_med)

    # Pulse strength: contrast between top transients and background floor.
    # Ignore edge frames (first/last 2 frames) where zero-padding causes a startup transient.
    interior = odf[2 : max(3, n - 2)]
    med_int = float(np.median(interior)) if len(interior) else 0.0
    p99_int = float(np.percentile(interior, 99)) if len(interior) else 0.0
    if p99_int <= 1e-4:
        pulse_strength = 0.0
    elif med_int <= 1e-4:
        pulse_strength = 1.0
    else:
        contrast = p99_int / med_int
        # Stationary white noise sits around contrast ~1.6-2.2; rhythmic drums/clicks > 3.5.
        pulse_strength = _clamp((contrast - 2.0) / 6.0, 0.0, 1.0)

    max_net = float(np.max(odf_net))
    if max_net <= 1e-4 or pulse_strength < 0.12:
        return np.zeros(0, dtype=np.float64), odf_net, frame_rate, pulse_strength

    # Peak picker with parabolic sub-frame refinement.
    peak_rad = max(2, int(round(0.018 * frame_rate)))
    refrac = max(2, int(round(0.045 * frame_rate)))
    thresh = max(0.16 * max_net, 0.06)
    peaks: list[int] = []
    last_p = -refrac
    for i in range(1, n - 1):
        val = odf_net[i]
        if val < thresh:
            continue
        lo = max(0, i - peak_rad)
        hi = min(n, i + peak_rad + 1)
        if val < float(np.max(odf_net[lo:hi])) - 1e-12:
            continue
        if i - last_p < refrac:
            if peaks and val > odf_net[peaks[-1]]:
                peaks[-1] = i
                last_p = i
            continue
        peaks.append(i)
        last_p = i

    times: list[float] = []
    for p in peaks:
        # Sub-frame parabolic interpolation on `odf` around peak `p`.
        y0 = float(odf[p - 1])
        y1 = float(odf[p])
        y2 = float(odf[p + 1])
        denom = y0 - 2.0 * y1 + y2
        delta = 0.5 * (y0 - y2) / denom if abs(denom) > 1e-12 else 0.0
        delta = _clamp(delta, -0.5, 0.5)
        t_sec = max(0.0, (p + delta) / frame_rate)
        times.append(t_sec)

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

    min_lag = max(1, int(math.floor(frame_rate * 60.0 / 195.0)))
    max_lag = min(n - 2, int(math.ceil(frame_rate * 60.0 / 65.0)))
    if max_lag <= min_lag + 2:
        return None

    best_score = -1e9
    best_lag = min_lag
    for lag in range(min_lag, max_lag + 1):
        cand_bpm = 60.0 * frame_rate / float(lag)
        prior = math.exp(-0.5 * (math.log2(cand_bpm / 120.0) / 0.65) ** 2)
        h2 = float(acf[2 * lag]) if 2 * lag < n else 0.0
        hh = float(acf[lag // 2]) if lag // 2 >= 1 else 0.0
        sc = (float(acf[lag]) + 0.45 * max(0.0, h2) + 0.20 * max(0.0, hh)) * (0.7 + 0.3 * prior)
        if sc > best_score:
            best_score = sc
            best_lag = lag

    if min_lag < best_lag < max_lag:
        y0, y1, y2 = float(acf[best_lag - 1]), float(acf[best_lag]), float(acf[best_lag + 1])
        denom = y0 - 2.0 * y1 + y2
        delta = _clamp(0.5 * (y0 - y2) / denom, -0.5, 0.5) if abs(denom) > 1e-12 else 0.0
        best_lag_f = best_lag + delta
    else:
        best_lag_f = float(best_lag)

    bpm_est = 60.0 * frame_rate / max(best_lag_f, 1.0)

    # Refine against clean IOI multiples when we have >= 4 sharp onsets.
    if len(onsets) >= 4:
        iois = np.diff(onsets)
        iois = iois[(iois > 0.04) & (iois < 2.0)]
        if len(iois) >= 3:
            med_ioi = float(np.median(iois))
            # Check if a power-of-2 multiple of med_ioi is very close to bpm_est (within 4%).
            for mult in (0.25, 0.5, 1.0, 2.0, 4.0):
                ioi_bpm = (60.0 / med_ioi) * mult
                if 65.0 <= ioi_bpm <= 195.0 and abs(ioi_bpm - bpm_est) / max(bpm_est, 1.0) < 0.04:
                    bpm_est = ioi_bpm
                    break
    return _clamp(bpm_est, 40.0, 240.0)


def analyze_groove_and_pocket(audio: Any, sr: int | float, *, bpm: float | None = None) -> dict[str, Any]:
    """Measure rhythmic onset envelope, micro-timing pocket tightness, and swing percentage."""
    import numpy as np

    bpm_given = _validate_bpm(bpm)
    _arr, mono, rate, _is_stereo, duration_sec, is_silent = _prepare_audio(audio, sr)
    if is_silent or duration_sec < MIN_CRITIQUE_SECONDS:
        return {
            "silent": is_silent,
            "too_short": duration_sec < MIN_CRITIQUE_SECONDS,
            "duration_sec": _rf(duration_sec, 3),
            "bpm_estimated": _r(bpm_given, 1),
            "bpm_used": _r(bpm_given, 1),
            "onset_count": 0,
            "mean_abs_offset_ms": 0.0,
            "std_offset_ms": 0.0,
            "rushed_vs_dragged_bias_ms": 0.0,
            "swing_percent": 50.0,
            "swing_feel": "straight",
            "rhythmic_pulse_strength": 0.0,
            "score": 0.0 if is_silent else 50.0,
            "issues": [],
        }

    onsets, odf_net, frame_rate, pulse_strength = _detect_onsets_and_envelope(mono, rate)
    bpm_est = _estimate_tempo(odf_net, onsets, frame_rate)
    bpm_used = bpm_given if bpm_given is not None else bpm_est

    issues: list[dict[str, Any]] = []
    if len(onsets) < 3 or bpm_used is None or pulse_strength < 0.15:
        issues.append({
            "severity": "medium",
            "category": "weak_rhythmic_pulse",
            "message": (
                f"Weak or ambiguous rhythmic pulse ({len(onsets)} clear transient(s), "
                f"pulse strength {pulse_strength:.2f}); drums/percussion may lack transient definition."
            ),
            "bar": None,
            "time_sec": 0.0,
            "metric": {
                "onset_count": int(len(onsets)),
                "rhythmic_pulse_strength": _rf(pulse_strength, 3),
            },
        })
        return {
            "silent": False,
            "too_short": False,
            "duration_sec": _rf(duration_sec, 3),
            "bpm_estimated": _r(bpm_est, 1),
            "bpm_used": _r(bpm_used, 1),
            "onset_count": int(len(onsets)),
            "mean_abs_offset_ms": 0.0,
            "std_offset_ms": 0.0,
            "rushed_vs_dragged_bias_ms": 0.0,
            "swing_percent": 50.0,
            "swing_feel": "straight",
            "rhythmic_pulse_strength": _rf(pulse_strength, 3),
            "score": 68.0,
            "issues": issues,
        }

    beat_sec = 60.0 / bpm_used
    step8_sec = beat_sec / 2.0
    step16_sec = beat_sec / 4.0

    def _fit_pair_grid(pair_sec: float) -> dict[str, Any]:
        def _res(phi: float, swing_ratio: float) -> Any:
            u = ((onsets - phi) % pair_sec) / pair_sec
            d_even = np.minimum(u, 1.0 - u)
            s_even = np.where(u <= 0.5, u, u - 1.0)
            s_odd = u - swing_ratio
            d_odd = np.abs(s_odd)
            return np.where(d_even <= d_odd, s_even, s_odd) * pair_sec

        n_phi = 96
        phi_grid = np.linspace(0.0, pair_sec, n_phi, endpoint=False)
        t0_mod = float(onsets[0] % pair_sec)

        best_s0_phi = t0_mod
        best_s0_cost = 1e9
        for phi in phi_grid:
            rv = _res(float(phi), 0.50)
            rms_v = float(np.sqrt(np.mean(rv * rv)))
            d_t0 = min(abs(phi - t0_mod), pair_sec - abs(phi - t0_mod)) / pair_sec
            cost = rms_v + 1e-4 * d_t0
            if cost < best_s0_cost:
                best_s0_cost = cost
                best_s0_phi = float(phi)

        res_s0 = _res(best_s0_phi, 0.50)
        straight_phi = (best_s0_phi + float(np.median(res_s0))) % pair_sec
        straight_res = _res(straight_phi, 0.50)
        straight_rms = float(np.sqrt(np.mean(straight_res * straight_res)))

        best_sw_phi = straight_phi
        best_sw_ratio = 0.50
        best_sw_rms = straight_rms
        for phi in phi_grid:
            u = ((onsets - float(phi)) % pair_sec) / pair_sec
            d_even = np.minimum(u, 1.0 - u)
            for s_val in np.linspace(0.50, 0.72, 45):
                d_odd = np.abs(u - float(s_val))
                d_min = np.minimum(d_even, d_odd) * pair_sec
                rms_v = float(np.sqrt(np.mean(d_min * d_min)))
                if rms_v < best_sw_rms - 1e-6:
                    best_sw_rms = rms_v
                    best_sw_phi = float(phi)
                    best_sw_ratio = float(s_val)

        u_sw = ((onsets - best_sw_phi) % pair_sec) / pair_sec
        d_even_sw = np.minimum(u_sw, 1.0 - u_sw)
        d_odd_sw = np.abs(u_sw - best_sw_ratio)
        odd_positions = u_sw[d_odd_sw < d_even_sw]

        valid_swing = False
        swing_ratio = 0.50
        if len(odd_positions) >= 2 and best_sw_ratio > 0.52:
            odd_med = float(np.median(odd_positions))
            odd_std = float(np.std(odd_positions))
            if 0.525 <= odd_med <= 0.72 and odd_std < 0.065 and best_sw_rms < straight_rms * 0.78:
                valid_swing = True
                swing_ratio = odd_med

        if valid_swing:
            fitted_res = _res(best_sw_phi, swing_ratio)
            fitted_rms = float(np.sqrt(np.mean(fitted_res * fitted_res)))
            anchor_res = _res(t0_mod, swing_ratio)
        else:
            fitted_res = straight_res
            fitted_rms = straight_rms
            anchor_res = _res(t0_mod, 0.50)

        return {
            "pair_sec": pair_sec,
            "valid_swing": valid_swing,
            "swing_ratio": swing_ratio,
            "phi": best_sw_phi if valid_swing else straight_phi,
            "straight_phi": straight_phi,
            "fitted_rms": fitted_rms,
            "straight_rms": straight_rms,
            "fitted_res_ms": fitted_res * 1000.0,
            "anchor_res_ms": anchor_res * 1000.0,
        }

    # Evaluate both 16th-note swing (`pair = 8th`) and 8th-note swing (`pair = beat`).
    fit_16 = _fit_pair_grid(step8_sec)
    fit_8 = _fit_pair_grid(beat_sec)

    # Prefer whichever grid yields a valid swing with lower residual; otherwise straight 16th grid.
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
        centered_res_ms = chosen["fitted_res_ms"]
        anchor_res_ms = chosen["anchor_res_ms"]
    else:
        swing_ratio_final = 0.50
        grid_step_sec = step16_sec
        active_phi = float(fit_16["straight_phi"])
        u16 = ((onsets - active_phi) % step16_sec) / step16_sec
        centered_res_ms = np.where(u16 <= 0.5, u16, u16 - 1.0) * step16_sec * 1000.0
        u16_anchor = ((onsets - float(onsets[0] % step16_sec)) % step16_sec) / step16_sec
        anchor_res_ms = np.where(u16_anchor <= 0.5, u16_anchor, u16_anchor - 1.0) * step16_sec * 1000.0

    mean_abs_offset_ms = float(np.mean(np.abs(centered_res_ms)))
    std_offset_ms = float(np.std(centered_res_ms))
    rushed_vs_dragged_ms = float(np.mean(anchor_res_ms))
    swing_percent = _clamp(swing_ratio_final * 100.0, 50.0, 75.0)

    if swing_percent < 53.0:
        swing_feel = "straight"
    elif swing_percent < 58.5:
        swing_feel = "light_swing"
    elif swing_percent < 68.5:
        swing_feel = "shuffle"
    else:
        swing_feel = "heavy_swing"

    score = 100.0
    if len(onsets) >= 4 and std_offset_ms > 22.0:
        sev = "high" if std_offset_ms > 32.0 else "medium"
        score -= 38.0 if sev == "high" else 22.0
        issues.append({
            "severity": sev,
            "category": "sloppy_timing",
            "message": (
                f"Off-pocket micro-timing detected (std offset {std_offset_ms:.1f} ms, "
                f"mean abs {mean_abs_offset_ms:.1f} ms at {bpm_used:.1f} BPM; tight pocket is <= 15 ms)."
            ),
            "bar": None,
            "time_sec": 0.0,
            "metric": {
                "std_offset_ms": _rf(std_offset_ms, 2),
                "mean_abs_offset_ms": _rf(mean_abs_offset_ms, 2),
                "rushed_vs_dragged_bias_ms": _rf(rushed_vs_dragged_ms, 2),
                "bpm_used": _rf(bpm_used, 1),
            },
        })
    elif std_offset_ms > 12.0:
        score -= (std_offset_ms - 12.0) * 1.2

    return {
        "silent": False,
        "too_short": False,
        "duration_sec": _rf(duration_sec, 3),
        "bpm_estimated": _r(bpm_est, 1),
        "bpm_used": _rf(bpm_used, 1),
        "onset_count": int(len(onsets)),
        "grid_step_ms": _rf(grid_step_sec * 1000.0, 2),
        "mean_abs_offset_ms": _rf(mean_abs_offset_ms, 2),
        "std_offset_ms": _rf(std_offset_ms, 2),
        "rushed_vs_dragged_bias_ms": _rf(rushed_vs_dragged_ms, 2),
        "swing_percent": _rf(swing_percent, 1),
        "swing_feel": swing_feel,
        "rhythmic_pulse_strength": _rf(pulse_strength, 3),
        "score": _rf(_clamp(score, 0.0, 100.0), 1),
        "issues": issues,
    }


# ---------------------------------------------------------------------------
# 3. Tonal & harmonic clash analysis (pure numpy STFT chroma)
# ---------------------------------------------------------------------------


def _build_chroma_filterbank(freqs: Any, f_min: float, f_max: float) -> Any:
    """Build a (12, n_bins) Gaussian pitch-class projection matrix for STFT power spectra."""
    import numpy as np

    fb = np.zeros((12, len(freqs)), dtype=np.float64)
    mask = (freqs >= f_min) & (freqs <= f_max)
    valid_idx = np.nonzero(mask)[0]
    if len(valid_idx) == 0:
        return fb
    f_sel = freqs[valid_idx]
    midi = 69.0 + 12.0 * np.log2(f_sel / 440.0)
    nearest = np.round(midi)
    dist = np.abs(midi - nearest)
    pc = (nearest.astype(np.int64)) % 12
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
    if float(np.std(vec)) <= 1e-12:
        return 0, "major", 0.0
    v_norm = vec - float(np.mean(vec))
    v_den = float(np.linalg.norm(v_norm))
    if v_den <= 1e-12:
        return 0, "major", 0.0

    best_corr = -2.0
    best_root = 0
    best_scale = "major"
    for scale_name, prof_tuple in (("major", _KS_MAJOR), ("minor", _KS_MINOR)):
        prof = np.asarray(prof_tuple, dtype=np.float64)
        p_norm = prof - float(np.mean(prof))
        p_den = float(np.linalg.norm(p_norm))
        for root in range(12):
            shifted = np.roll(p_norm, root)
            corr = float(np.dot(v_norm, shifted)) / (v_den * p_den)
            if corr > best_corr:
                best_corr = corr
                best_root = root
                best_scale = scale_name
    return best_root, best_scale, _clamp((best_corr + 1.0) * 0.5, 0.0, 1.0)


def analyze_tonal_and_harmonic_clash(
    audio: Any,
    sr: int | float,
    *,
    expected_key: str | None = None,
    bpm: float | None = None,
) -> dict[str, Any]:
    """Pure-numpy 12-bin chroma key inference, per-window out-of-key clash detection, and 180–450 Hz mud entropy."""
    import numpy as np

    bpm_val = _validate_bpm(bpm)
    parsed_expected = _parse_key(expected_key) if expected_key is not None else None
    _arr, mono, rate, _is_stereo, duration_sec, is_silent = _prepare_audio(audio, sr)

    if is_silent or duration_sec < MIN_CRITIQUE_SECONDS or len(mono) < 256:
        return {
            "silent": is_silent,
            "too_short": duration_sec < MIN_CRITIQUE_SECONDS,
            "duration_sec": _rf(duration_sec, 3),
            "detected_key": parsed_expected[2] if parsed_expected else None,
            "expected_key": parsed_expected[2] if parsed_expected else None,
            "key_used": parsed_expected[2] if parsed_expected else None,
            "key_confidence": 0.0,
            "overall_in_scale_ratio": 1.0,
            "overall_out_of_scale_ratio": 0.0,
            "low_mid_chroma_entropy": 0.0,
            "clash_windows": [],
            "chroma_profile": {name: 0.0 for name in _NOTE_NAMES},
            "score": 0.0 if is_silent else 50.0,
            "issues": [],
        }

    from scipy import signal

    # Decimate to <= 11025 Hz so n_fft=8192 gives df <= 1.35 Hz across 11-192 kHz,
    # resolving low-octave semitones cleanly down to C2 (~65.4 Hz).
    if rate > 11025:
        decim = int(math.ceil(rate / 11025.0))
        mono_chroma = signal.resample_poly(mono, 1, decim)
        eff_rate = float(rate) / float(decim)
    else:
        mono_chroma = mono
        eff_rate = float(rate)

    n_fft = 8192 if eff_rate >= 4000.0 else 2048
    hop = max(256, n_fft // 16)

    mag, freqs, frame_times = _stft_magnitude(mono_chroma, eff_rate, n_fft, hop)
    power = mag * mag

    power = np.where(power < 1e-30, 0.0, power)

    nyq = eff_rate / 2.0
    f_min = 60.0
    f_max = min(4200.0, nyq * 0.90)
    fb_main = _build_chroma_filterbank(freqs, f_min, f_max)
    fb_lowmid = _build_chroma_filterbank(freqs, 180.0, min(450.0, nyq * 0.90))

    # Guard against spurious Apple Accelerate BLAS FP-flag warnings on numpy 2.2 arm64.
    with np.errstate(divide="ignore", over="ignore", invalid="ignore"):
        chroma_frames = np.nan_to_num(power @ fb_main.T, nan=0.0, posinf=0.0, neginf=0.0)  # (n_frames, 12)
        lowmid_frames = np.nan_to_num(power @ fb_lowmid.T, nan=0.0, posinf=0.0, neginf=0.0)  # (n_frames, 12)

    band_mask = (freqs >= f_min) & (freqs <= f_max)
    lm_mask = (freqs >= 180.0) & (freqs <= min(450.0, nyq * 0.90))
    band_power = power[:, band_mask] if band_mask.any() else power

    # Per-frame spectral flatness -> tonality = 1 - flatness.
    mean_bp = np.mean(band_power, axis=1)
    geo_bp = np.exp(np.mean(np.log(np.maximum(band_power, 1e-24)), axis=1))
    flatness = np.where(mean_bp > 1e-18, geo_bp / np.maximum(mean_bp, 1e-24), 1.0)
    tonality = np.clip(1.0 - flatness, 0.0, 1.0)

    # Short-window (~46 ms) STFT for impulsive/percussive vs sustained tonal discrimination.
    n_fft_s = max(128, min(512, 2 ** int(round(math.log2(max(128.0, eff_rate * 0.046))))))
    hop_s = max(64, n_fft_s // 2)
    mag_s, freqs_s, frame_times_s = _stft_magnitude(mono_chroma, eff_rate, n_fft_s, hop_s)
    bmask_s = (freqs_s >= f_min) & (freqs_s <= f_max)
    bm_s = mag_s[:, bmask_s] if bmask_s.any() else mag_s
    bp_s = bm_s * bm_s
    e_s = np.sum(bp_s, axis=1)
    rms_s = np.sqrt(e_s)
    mean_s = np.mean(bp_s, axis=1)
    geo_s = np.exp(np.mean(np.log(np.maximum(bp_s, 1e-24)), axis=1))
    flat_s = np.where(mean_s > 1e-18, geo_s / np.maximum(mean_s, 1e-24), 1.0)
    ton_s = np.clip(1.0 - flat_s, 0.0, 1.0)
    norms_s = np.linalg.norm(bm_s, axis=1)
    if len(norms_s) >= 2:
        dots_s = np.sum(bm_s[:-1] * bm_s[1:], axis=1)
        denom_s = norms_s[:-1] * norms_s[1:]
        cos_s = np.concatenate(
            ([0.0], np.where(denom_s > 1e-18, dots_s / np.maximum(denom_s, 1e-18), 0.0))
        )
    else:
        cos_s = np.zeros(len(norms_s), dtype=np.float64)
    hop_s_sec = hop_s / float(eff_rate)

    frame_chroma_sum = np.sum(chroma_frames, axis=1)
    max_frame_c = float(np.max(frame_chroma_sum)) if len(frame_chroma_sum) else 0.0
    active_mask = frame_chroma_sum > max(1e-16, 0.02 * max_frame_c)

    if not np.any(active_mask):
        return {
            "silent": False,
            "too_short": False,
            "duration_sec": _rf(duration_sec, 3),
            "detected_key": parsed_expected[2] if parsed_expected else None,
            "expected_key": parsed_expected[2] if parsed_expected else None,
            "key_used": parsed_expected[2] if parsed_expected else None,
            "key_confidence": 0.0,
            "overall_in_scale_ratio": 1.0,
            "overall_out_of_scale_ratio": 0.0,
            "low_mid_chroma_entropy": 0.0,
            "clash_windows": [],
            "chroma_profile": {name: 0.0 for name in _NOTE_NAMES},
            "score": 100.0,
            "issues": [],
        }

    mean_chroma_amp = np.mean(np.sqrt(np.maximum(chroma_frames[active_mask], 0.0)), axis=0)
    det_root, det_scale, det_conf = _infer_key_ks(mean_chroma_amp)
    detected_key = f"{_NOTE_NAMES[det_root]} {det_scale}"

    if parsed_expected is not None:
        use_root, use_scale, key_used = parsed_expected
    else:
        use_root, use_scale, key_used = det_root, det_scale, detected_key

    scale_pcs = {(use_root + iv) % 12 for iv in _SCALE_INTERVALS[use_scale]}
    total_chroma_vec = np.sum(chroma_frames[active_mask], axis=0)
    total_chroma_sum = float(np.sum(total_chroma_vec))
    overall_in = float(sum(total_chroma_vec[pc] for pc in scale_pcs)) / max(total_chroma_sum, 1e-18)
    overall_out = _clamp(1.0 - overall_in, 0.0, 1.0)
    overall_tonality = float(np.mean(tonality[active_mask]))

    # Windowed clash scan: 1 bar if BPM is known, else 1.0 s windows.
    win_sec = (4.0 * 60.0 / bpm_val) if bpm_val is not None else 1.0
    n_windows = max(1, int(math.ceil(duration_sec / win_sec - 1e-9)))
    if n_windows > 1 and duration_sec - (n_windows - 1) * win_sec < 0.25 * win_sec:
        n_windows -= 1

    win_energies: list[float] = []
    win_records: list[tuple[int, float, float, Any, float, float, float, float]] = []
    for w_idx in range(n_windows):
        t_start = w_idx * win_sec
        t_end = duration_sec if w_idx == n_windows - 1 else min(duration_sec, (w_idx + 1) * win_sec)
        w_mask = (frame_times >= t_start) & (frame_times < t_end + 1e-9)
        if not np.any(w_mask):
            continue
        c_vec = np.sum(chroma_frames[w_mask], axis=0)
        c_sum = float(np.sum(c_vec))
        w_ton = float(np.mean(tonality[w_mask]))

        ws_mask = (frame_times_s >= t_start) & (frame_times_s < t_end + 1e-9)
        if np.any(ws_mask):
            w_rms_s = rms_s[ws_mask]
            w_e_s = e_s[ws_mask]
            p95_s = float(np.percentile(w_rms_s, 95))
            sustained = (
                (w_rms_s >= 0.25 * p95_s)
                & (ton_s[ws_mask] > 0.55)
                & (cos_s[ws_mask] > 0.72)
            )
            sustained_duty = float(np.mean(sustained))
            max_run = cur_run = 0
            for flag in sustained:
                if flag:
                    cur_run += 1
                    if cur_run > max_run:
                        max_run = cur_run
                else:
                    cur_run = 0
            sustained_run_sec = max_run * hop_s_sec
            e_tot_s = float(np.sum(w_e_s))
            ew_steadiness = (
                float(np.sum(w_e_s * cos_s[ws_mask]) / max(e_tot_s, 1e-18))
                if e_tot_s > 1e-18
                else 0.0
            )
        else:
            sustained_duty = 0.0
            sustained_run_sec = 0.0
            ew_steadiness = 0.0

        win_energies.append(c_sum)
        win_records.append(
            (w_idx, t_start, t_end, c_vec, w_ton, sustained_duty, sustained_run_sec, ew_steadiness)
        )

    active_win_energies = [e for e in win_energies if e > 1e-16]
    med_win_e = float(np.median(active_win_energies)) if active_win_energies else 0.0

    # When expected_key is inferred automatically, require sufficient key confidence
    # before flagging out-of-key clashes.
    allow_clash_scan = (parsed_expected is not None) or (det_conf >= 0.65)

    issues: list[dict[str, Any]] = []
    clash_windows: list[dict[str, Any]] = []
    score = 100.0

    for (
        w_idx,
        t_start,
        t_end,
        c_vec,
        w_ton,
        sustained_duty,
        sustained_run_sec,
        ew_steadiness,
    ) in win_records:
        if not allow_clash_scan:
            continue
        c_sum = float(np.sum(c_vec))
        if c_sum <= max(1e-16, 0.05 * med_win_e):
            continue
        peakiness = float(np.max(c_vec)) / max(c_sum / 12.0, 1e-18)
        # Skip percussive / broadband / impulsive non-sustained windows (drum hits, noise bursts).
        if (
            w_ton < 0.35
            or peakiness < 1.8
            or sustained_run_sec < 0.15
            or ew_steadiness < 0.72
            or (sustained_duty < 0.25 and sustained_run_sec < 0.25)
        ):
            continue
        in_e = float(sum(c_vec[pc] for pc in scale_pcs))
        out_ratio = _clamp(1.0 - (in_e / c_sum), 0.0, 1.0)
        if out_ratio > 0.28:
            out_pcs = sorted(
                ((float(c_vec[pc]) / c_sum, pc) for pc in range(12) if pc not in scale_pcs),
                reverse=True,
            )
            clashing = [_NOTE_NAMES[pc] for share, pc in out_pcs if share >= 0.08][:3]
            if not clashing and out_pcs:
                clashing = [_NOTE_NAMES[out_pcs[0][1]]]
            bar_num = (w_idx + 1) if bpm_val is not None else None
            entry = {
                "bar": bar_num,
                "window": w_idx + 1,
                "start_sec": _rf(t_start, 2),
                "end_sec": _rf(t_end, 2),
                "in_scale_ratio": _rf(1.0 - out_ratio, 3),
                "out_of_scale_ratio": _rf(out_ratio, 3),
                "clashing_notes": clashing,
            }
            clash_windows.append(entry)
            sev = "high" if out_ratio > 0.45 else "medium"
            loc_str = f"{t_start:.1f}s (bar {bar_num})" if bar_num is not None else f"{t_start:.1f}s–{t_end:.1f}s"
            issues.append({
                "severity": sev,
                "category": "tonal_clash",
                "message": (
                    f"Out-of-key tonal clash at {loc_str} vs {key_used}: "
                    f"{out_ratio * 100:.0f}% out-of-scale energy (prominent non-scale note(s): {', '.join(clashing)})."
                ),
                "bar": bar_num,
                "time_sec": _rf(t_start, 2),
                "metric": {
                    "out_of_scale_ratio": _rf(out_ratio, 3),
                    "in_scale_ratio": _rf(1.0 - out_ratio, 3),
                    "clashing_notes": clashing,
                    "key_used": key_used,
                },
            })

    if clash_windows:
        high_clashes = sum(1 for c in clash_windows if c["out_of_scale_ratio"] > 0.45)
        med_clashes = len(clash_windows) - high_clashes
        score -= min(55.0, high_clashes * 22.0 + med_clashes * 12.0)

    # Low-mid harmonic mud (dense chroma entropy in 180-450 Hz).
    lm_vec = np.sum(lowmid_frames[active_mask], axis=0)
    lm_sum = float(np.sum(lm_vec))
    lm_entropy = 0.0
    lm_active_pcs = 0
    if lm_sum > 1e-18:
        p = lm_vec / lm_sum
        nz = p[p > 1e-12]
        lm_entropy = _clamp(float(-np.sum(nz * np.log2(nz))) / math.log2(12.0), 0.0, 1.0)
        lm_active_pcs = int(np.sum(p >= 0.05))
    lm_power_share = (
        float(np.sum(power[:, lm_mask])) / max(float(np.sum(band_power)), 1e-18)
        if lm_mask.any()
        else 0.0
    )

    if lm_entropy > 0.78 and lm_active_pcs >= 5 and lm_power_share > 0.20 and overall_tonality > 0.35:
        score -= 16.0
        issues.append({
            "severity": "medium",
            "category": "low_mid_harmonic_mud",
            "message": (
                f"Dense low-mid harmonic clustering in 180–450 Hz (chroma entropy {lm_entropy:.2f} "
                f"across {lm_active_pcs} pitch classes): thin chord voicings or high-pass non-bass layers."
            ),
            "bar": None,
            "time_sec": 0.0,
            "metric": {
                "low_mid_chroma_entropy": _rf(lm_entropy, 3),
                "active_pitch_classes": lm_active_pcs,
                "low_mid_power_share": _rf(lm_power_share, 3),
            },
        })

    chroma_profile = {
        _NOTE_NAMES[i]: _rf(float(total_chroma_vec[i]) / max(total_chroma_sum, 1e-18), 4)
        for i in range(12)
    }

    return {
        "silent": False,
        "too_short": False,
        "duration_sec": _rf(duration_sec, 3),
        "detected_key": detected_key,
        "expected_key": parsed_expected[2] if parsed_expected else None,
        "key_used": key_used,
        "key_confidence": _rf(det_conf, 3),
        "overall_in_scale_ratio": _rf(overall_in, 3),
        "overall_out_of_scale_ratio": _rf(overall_out, 3),
        "overall_tonality": _rf(overall_tonality, 3),
        "low_mid_chroma_entropy": _rf(lm_entropy, 3),
        "clash_windows": clash_windows,
        "chroma_profile": chroma_profile,
        "score": _rf(_clamp(score, 0.0, 100.0), 1),
        "issues": issues,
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
    """Compute bar-level energy, sub-energy, and centroid trajectories for drop impact & static-loop fatigue."""
    import numpy as np

    bpm_val = _validate_bpm(bpm)
    _arr, mono, rate, _is_stereo, duration_sec, is_silent = _prepare_audio(audio, sr)
    if is_silent or duration_sec < MIN_CRITIQUE_SECONDS or len(mono) < 64:
        return {
            "silent": is_silent,
            "too_short": duration_sec < MIN_CRITIQUE_SECONDS,
            "duration_sec": _rf(duration_sec, 3),
            "bar_sec": _rf(4.0 * 60.0 / bpm_val, 3) if bpm_val else 2.0,
            "bar_count": 0,
            "bars": [],
            "dynamic_range_db": 0.0,
            "drop_impact_db": 0.0,
            "drop_bar": None,
            "drop_time_sec": None,
            "drop_sub_entry_db": 0.0,
            "drop_brightness_change_hz": 0.0,
            "has_strong_drop": False,
            "static_run_bars": 0,
            "score": 0.0 if is_silent else 50.0,
            "issues": [],
        }

    bar_sec = (4.0 * 60.0 / bpm_val) if bpm_val is not None else 2.0
    sub_mono = _bandpass(mono, rate, 20.0, 120.0, order=4)

    n_bars = max(1, int(math.floor(duration_sec / bar_sec + 1e-6)))
    if duration_sec - n_bars * bar_sec >= 0.35 * bar_sec:
        n_bars += 1

    bars: list[dict[str, Any]] = []
    for idx in range(n_bars):
        t0 = idx * bar_sec
        t1 = min(duration_sec, (idx + 1) * bar_sec)
        s0 = max(0, int(round(t0 * rate)))
        s1 = min(len(mono), int(round(t1 * rate)))
        if s1 <= s0:
            continue
        seg = mono[s0:s1]
        sub_seg = sub_mono[s0:s1]
        p = float(np.mean(seg * seg))
        sub_p = float(np.mean(sub_seg * sub_seg))
        rms_db = _clamp(10.0 * math.log10(max(p, 1e-18)), -90.0, 6.0)
        sub_db = _clamp(10.0 * math.log10(max(sub_p, 1e-18)), -90.0, 6.0)

        centroid_hz = 0.0
        if p > 1e-16 and len(seg) >= 32:
            # Average power spectrum across chunks of up to 4096 samples for clean centroid.
            n_fft = min(4096, 2 ** int(math.floor(math.log2(len(seg)))))
            step = max(n_fft // 2, 1)
            n_win = max(1, 1 + (len(seg) - n_fft) // step)
            win = np.hanning(n_fft)
            freqs = np.fft.rfftfreq(n_fft, 1.0 / rate)
            acc = np.zeros(len(freqs), dtype=np.float64)
            for k in range(n_win):
                chunk = seg[k * step : k * step + n_fft]
                acc += np.abs(np.fft.rfft(chunk * win)) ** 2
            tot = float(np.sum(acc))
            if tot > 1e-24:
                centroid_hz = float(np.sum(freqs * acc) / tot)

        bars.append({
            "bar": idx + 1,
            "start_sec": _rf(t0, 2),
            "end_sec": _rf(t1, 2),
            "rms_db": _rf(rms_db, 2),
            "sub_db": _rf(sub_db, 2),
            "centroid_hz": _rf(centroid_hz, 1),
        })

    active_bars = [b for b in bars if b["rms_db"] > -65.0]
    if active_bars:
        rms_vals = [b["rms_db"] for b in active_bars]
        dynamic_range_db = max(rms_vals) - min(rms_vals)
    else:
        dynamic_range_db = 0.0

    # Detect strongest drop / section transition impact.
    drop_impact_db = 0.0
    drop_bar: int | None = None
    drop_time_sec: float | None = None
    drop_sub_entry_db = 0.0
    drop_brightness_change_hz = 0.0

    for prev_b, next_b in zip(bars, bars[1:]):
        if next_b["rms_db"] <= -55.0:
            continue
        prev_eff = max(prev_b["rms_db"], -60.0)
        next_eff = max(next_b["rms_db"], -60.0)
        jump = next_eff - prev_eff
        if jump > drop_impact_db:
            drop_impact_db = jump
            drop_bar = int(next_b["bar"])
            drop_time_sec = float(next_b["start_sec"])
            drop_sub_entry_db = max(next_b["sub_db"], -60.0) - max(prev_b["sub_db"], -60.0)
            drop_brightness_change_hz = next_b["centroid_hz"] - prev_b["centroid_hz"]

    has_strong_drop = drop_impact_db >= 4.0 or (drop_impact_db >= 3.0 and drop_sub_entry_db >= 4.0)

    # Detect longest contiguous static run (< 1.0 dB dynamic range & < 12% centroid movement).
    best_run_len = 0
    best_run_start = 0
    best_run_dr = 0.0
    best_run_cv = 0.0
    m = len(bars)
    for i in range(m):
        if bars[i]["rms_db"] <= -65.0:
            continue
        min_r = max_r = bars[i]["rms_db"]
        min_c = max_c = bars[i]["centroid_hz"]
        sum_c = bars[i]["centroid_hz"]
        for j in range(i, m):
            if bars[j]["rms_db"] <= -65.0:
                break
            r_val = bars[j]["rms_db"]
            c_val = bars[j]["centroid_hz"]
            min_r, max_r = min(min_r, r_val), max(max_r, r_val)
            min_c, max_c = min(min_c, c_val), max(max_c, c_val)
            sum_c += c_val if j > i else 0.0
            run_len = j - i + 1
            mean_c = sum_c / float(run_len)
            dr = max_r - min_r
            cv = (max_c - min_c) / max(mean_c, 1.0)
            if dr < 1.0 and cv < 0.12:
                if run_len > best_run_len:
                    best_run_len = run_len
                    best_run_start = i
                    best_run_dr = dr
                    best_run_cv = cv
            else:
                break

    issues: list[dict[str, Any]] = []
    score = 100.0
    if best_run_len >= 8:
        sev = "high" if best_run_len >= 12 else "medium"
        score -= 36.0 if sev == "high" else 22.0
        start_b = bars[best_run_start]
        issues.append({
            "severity": sev,
            "category": "arrangement_fatigue",
            "message": (
                f"Static arrangement loop from bar {start_b['bar']} ({start_b['start_sec']:.1f}s) "
                f"for {best_run_len} consecutive bars (< 1.0 dB level swing, "
                f"{best_run_cv * 100:.1f}% brightness change): add fills, filter sweeps, or drops."
            ),
            "bar": int(start_b["bar"]),
            "time_sec": _rf(start_b["start_sec"], 2),
            "metric": {
                "static_run_bars": int(best_run_len),
                "dynamic_range_db": _rf(best_run_dr, 2),
                "centroid_variation_ratio": _rf(best_run_cv, 3),
            },
        })
    elif len(bars) >= 6 and dynamic_range_db < 1.5 and not has_strong_drop:
        score -= 12.0

    return {
        "silent": False,
        "too_short": False,
        "duration_sec": _rf(duration_sec, 3),
        "bar_sec": _rf(bar_sec, 3),
        "bar_count": len(bars),
        "bars": bars,
        "dynamic_range_db": _rf(dynamic_range_db, 2),
        "drop_impact_db": _rf(drop_impact_db, 2),
        "drop_bar": drop_bar,
        "drop_time_sec": _r(drop_time_sec, 2),
        "drop_sub_entry_db": _rf(drop_sub_entry_db, 2),
        "drop_brightness_change_hz": _rf(drop_brightness_change_hz, 1),
        "has_strong_drop": bool(has_strong_drop),
        "static_run_bars": int(best_run_len),
        "score": _rf(_clamp(score, 0.0, 100.0), 1),
        "issues": issues,
    }


# ---------------------------------------------------------------------------
# Recommendations builder & unified critique entrypoints
# ---------------------------------------------------------------------------


def _build_recommendations(
    issues: list[dict[str, Any]],
    *,
    genre: str | None = None,
    bpm_used: float | None = None,
    key_used: str | None = None,
    audio_path: str | None = None,
) -> list[dict[str, Any]]:
    recs: list[dict[str, Any]] = []
    seen_cats: set[str] = set()

    for issue in issues:
        cat = str(issue.get("category") or "")
        if cat in seen_cats:
            continue
        seen_cats.add(cat)

        if cat == "sub_phase_cancellation":
            recs.append({
                "tool": "mixer_apply_intent",
                "router": "fl_mixer",
                "action": "apply_intent",
                "args": {"track": 0, "intent": "mono_bass", "dry_run": True},
                "why": "Mono-sum sub frequencies (< 120 Hz) to eliminate stereo phase cancellation on club and mono playback.",
            })
            recs.append({
                "tool": "mixer_set_stereo_separation",
                "router": "fl_mixer",
                "action": "set_stereo_separation",
                "args": {"track": 1, "separation": 1.0},
                "why": "Merge the sub/bass insert to mono (+1.0) so left and right channels reinforce instead of cancelling.",
            })
        elif cat == "low_end_crowding":
            recs.append({
                "tool": "mixer_setup_sidechain",
                "router": "fl_mixer",
                "action": "setup_sidechain",
                "args": {"source_track": 1, "target_track": 2, "style": "duck", "dry_run": True},
                "why": "Duck the 808/bass insert under the kick transient to clear sustained 20–120 Hz overlap.",
            })
        elif cat in ("low_mid_mud", "low_mid_harmonic_mud"):
            recs.append({
                "tool": "mixer_apply_intent",
                "router": "fl_mixer",
                "action": "apply_intent",
                "args": {"track": 0, "intent": "de_mud", "freq_hz": 280.0, "dry_run": True},
                "why": "Carve 200–450 Hz low-mid buildup to restore separation and midrange clarity.",
            })
        elif cat == "sloppy_timing":
            recs.append({
                "tool": "piano_roll_quantize",
                "router": "fl_piano_roll",
                "action": "quantize",
                "args": {"grid_bars": 0.0625, "strength": 0.75},
                "why": "Pull off-pocket transients closer to the 16th-note grid while preserving natural human feel.",
            })
        elif cat == "weak_rhythmic_pulse":
            recs.append({
                "tool": "mixer_apply_intent",
                "router": "fl_mixer",
                "action": "apply_intent",
                "args": {"track": 1, "intent": "compress_punchy", "dry_run": True},
                "why": "Add slow-attack punchy compression on the drum bus to sharpen transient attack.",
            })
        elif cat == "tonal_clash":
            metric = issue.get("metric") or {}
            notes = ", ".join(metric.get("clashing_notes") or []) or "out-of-scale tones"
            bar_val = issue.get("bar")
            loc = (
                f"bar {bar_val} ({issue.get('time_sec')}s)"
                if bar_val is not None
                else f"{issue.get('time_sec')}s"
            )
            recs.append({
                "tool": "piano_roll_read",
                "router": "fl_piano_roll",
                "action": "read",
                "args": {},
                "why": (
                    f"Inspect notes around {loc} to fix "
                    f"{notes} clashing against {key_used or 'the song key'}."
                ),
            })
        elif cat == "arrangement_fatigue":
            sec_args: dict[str, Any] = {"bars_per_section": 8}
            if audio_path:
                sec_args["audio_path"] = audio_path
            if bpm_used:
                sec_args["bpm"] = round(float(bpm_used), 1)
            recs.append({
                "tool": "mixer_analyze_sections",
                "router": "fl_mixer",
                "action": "analyze_sections",
                "args": sec_args,
                "why": "Inspect section-by-section loudness and energy curves to carve contrast and build a stronger drop.",
            })
            recs.append({
                "tool": "audio_synthesize_oneshot",
                "router": "fl_audio",
                "action": "synthesize_oneshot",
                "args": {"kind": "riser", "duration_bars": 4.0, "bpm": round(float(bpm_used or 128.0), 1)},
                "why": "Synthesize a tempo-synced transition riser to break up the static loop before the next section.",
            })
        elif cat in ("silent_audio", "short_clip"):
            recs.append({
                "tool": "mixer_listen",
                "router": "fl_mixer",
                "action": "listen",
                "args": {"seconds": 8.0},
                "why": "Capture at least 4–8 seconds of active playback to evaluate groove, harmony, and low-end phase.",
            })

    if genre and audio_path:
        from .mix_converge import GENRE_PROFILES

        g_key = genre.strip().lower()
        if g_key in GENRE_PROFILES:
            recs.append({
                "tool": "mixer_fit_eq2_master",
                "router": "fl_mixer",
                "action": "fit_eq2_master",
                "args": {"audio_path": audio_path, "target": g_key, "apply": False},
                "why": f"Plan a closed-loop 7-band EQ 2 + limiter pass matched to the '{g_key}' target profile.",
            })

    return recs


def critique_samples(
    audio: Any,
    sr: int | float,
    *,
    reference_audio: Any = None,
    reference_sr: int | float | None = None,
    reference_path: str | os.PathLike[str] | None = None,
    bpm: float | None = None,
    expected_key: str | None = None,
    genre: str | None = None,
    audio_path: str | None = None,
) -> dict[str, Any]:
    """Run all 4 musical/rhythmic analyzers on in-memory samples and synthesize a scored critique."""
    bpm_val = _validate_bpm(bpm)
    if expected_key is not None:
        _parse_key(expected_key)
    if reference_path is not None:
        ref_p = Path(reference_path).expanduser()
        if not ref_p.is_file():
            raise FileNotFoundError(f"Reference audio file not found: {ref_p}")

    arr, _mono, rate, is_stereo, duration_sec, is_silent, dc_offset = _prepare_audio_with_dc(audio, sr)

    if is_silent or duration_sec < MIN_CRITIQUE_SECONDS:
        low_end = analyze_sub_phase_and_low_end(arr, rate)
        groove = analyze_groove_and_pocket(arr, rate, bpm=bpm_val)
        tonal = analyze_tonal_and_harmonic_clash(arr, rate, expected_key=expected_key, bpm=bpm_val)
        arrangement = analyze_arrangement_and_impact(arr, rate, bpm=bpm_val)
        edge_cat = "silent_audio" if is_silent else "short_clip"
        edge_msg = (
            "Audio is silent; no musical or rhythmic content could be critiqued."
            if is_silent
            else f"Audio clip is very short ({duration_sec:.2f} s < {MIN_CRITIQUE_SECONDS:g} s); need a longer phrase for reliable musical critique."
        )
        issues = [{
            "severity": "low",
            "category": edge_cat,
            "message": edge_msg,
            "bar": None,
            "time_sec": 0.0,
            "metric": {"duration_sec": _rf(duration_sec, 3), "silent": is_silent},
        }]
        sub_scores = {
            "low_end_phase": _rf(low_end["score"], 1),
            "groove_pocket": _rf(groove["score"], 1),
            "tonal_clarity": _rf(tonal["score"], 1),
            "arrangement_dynamics": _rf(arrangement["score"], 1),
        }
        return _sanitize_json({
            "ok": True,
            "silent": is_silent,
            "too_short": duration_sec < MIN_CRITIQUE_SECONDS,
            "duration_sec": _rf(duration_sec, 3),
            "sample_rate": rate,
            "channels": int(arr.shape[1]),
            "dc_offset": _rf(dc_offset, 5),
            "genre": genre,
            "overall_score": 0.0 if is_silent else 50.0,
            "sub_scores": sub_scores,
            "low_end": low_end,
            "groove": groove,
            "tonal": tonal,
            "arrangement": arrangement,
            "issues": issues,
            "recommendations": _build_recommendations(issues, genre=genre, bpm_used=bpm_val, audio_path=audio_path),
            "reference_comparison": None,
        })

    low_end = analyze_sub_phase_and_low_end(arr, rate)
    groove = analyze_groove_and_pocket(arr, rate, bpm=bpm_val)
    effective_bpm = bpm_val if bpm_val is not None else groove.get("bpm_used")
    tonal = analyze_tonal_and_harmonic_clash(arr, rate, expected_key=expected_key, bpm=effective_bpm)
    arrangement = analyze_arrangement_and_impact(arr, rate, bpm=bpm_val if bpm_val is not None else effective_bpm)

    # Optional genre target check (e.g., stricter low-end mono correlation for club/trap/DnB).
    genre_issues: list[dict[str, Any]] = []
    genre_key = genre.strip().lower() if isinstance(genre, str) and genre.strip() else None
    if genre_key is not None:
        from .mix_converge import GENRE_PROFILES

        profile = GENRE_PROFILES.get(genre_key)
        if profile is not None:
            min_corr = float(profile.get("low_end_min_correlation", 0.5))
            already_phase = any(i["category"] == "sub_phase_cancellation" for i in low_end["issues"])
            if (
                is_stereo
                and low_end["sub_rms_dbfs"] > -55.0
                and low_end["sub_energy_ratio"] > 1e-4
                and not already_phase
                and low_end["sub_correlation"] < min_corr
            ):
                low_end["score"] = _rf(max(0.0, low_end["score"] - 12.0), 1)
                genre_issues.append({
                    "severity": "medium",
                    "category": "sub_phase_cancellation",
                    "message": (
                        f"Sub-bass correlation ({low_end['sub_correlation']:+.2f}) is below the "
                        f"'{genre_key}' target ({min_corr:+.2f})."
                    ),
                    "bar": None,
                    "time_sec": 0.0,
                    "metric": {
                        "sub_correlation": low_end["sub_correlation"],
                        "genre_min_correlation": min_corr,
                        "genre": genre_key,
                    },
                })

    all_issues = [
        *low_end["issues"],
        *genre_issues,
        *groove["issues"],
        *tonal["issues"],
        *arrangement["issues"],
    ]
    sev_order = {"high": 0, "medium": 1, "low": 2}
    all_issues.sort(key=lambda x: (sev_order.get(x.get("severity", "low"), 3), x.get("time_sec") or 0.0))

    sub_scores = {
        "low_end_phase": _rf(low_end["score"], 1),
        "groove_pocket": _rf(groove["score"], 1),
        "tonal_clarity": _rf(tonal["score"], 1),
        "arrangement_dynamics": _rf(arrangement["score"], 1),
    }
    overall_score = _rf(
        _clamp(
            0.30 * sub_scores["low_end_phase"]
            + 0.25 * sub_scores["groove_pocket"]
            + 0.25 * sub_scores["tonal_clarity"]
            + 0.20 * sub_scores["arrangement_dynamics"],
            0.0,
            100.0,
        ),
        1,
    )

    ref_cmp: dict[str, Any] | None = None
    if reference_audio is not None and reference_sr is not None:
        ref_res = critique_samples(
            reference_audio,
            reference_sr,
            bpm=bpm_val,
            expected_key=expected_key,
            genre=genre,
        )
    elif reference_path is not None:
        ref_res = critique_audio(
            reference_path,
            bpm=bpm_val,
            expected_key=expected_key,
            genre=genre,
        )
    else:
        ref_res = None

    if ref_res is not None:
        ref_cmp = {
            "reference_overall_score": ref_res["overall_score"],
            "overall_score_delta": _rf(overall_score - ref_res["overall_score"], 1),
            "sub_correlation_delta": _rf(low_end["sub_correlation"] - ref_res["low_end"]["sub_correlation"], 3),
            "mono_loss_db_delta": _rf(low_end["mono_loss_db"] - ref_res["low_end"]["mono_loss_db"], 2),
            "swing_percent_delta": _rf(groove["swing_percent"] - ref_res["groove"]["swing_percent"], 1),
            "std_offset_ms_delta": _rf(groove["std_offset_ms"] - ref_res["groove"]["std_offset_ms"], 2),
            "drop_impact_db_delta": _rf(arrangement["drop_impact_db"] - ref_res["arrangement"]["drop_impact_db"], 2),
            "dynamic_range_db_delta": _rf(arrangement["dynamic_range_db"] - ref_res["arrangement"]["dynamic_range_db"], 2),
            "reference_key": ref_res["tonal"].get("detected_key"),
            "reference_bpm": ref_res["groove"].get("bpm_used"),
        }

    recs = _build_recommendations(
        all_issues,
        genre=genre_key,
        bpm_used=effective_bpm,
        key_used=tonal.get("key_used"),
        audio_path=audio_path,
    )

    return _sanitize_json({
        "ok": True,
        "silent": False,
        "too_short": False,
        "duration_sec": _rf(duration_sec, 3),
        "sample_rate": rate,
        "channels": int(arr.shape[1]),
        "dc_offset": _rf(dc_offset, 5),
        "genre": genre_key,
        "overall_score": overall_score,
        "sub_scores": sub_scores,
        "low_end": low_end,
        "groove": groove,
        "tonal": tonal,
        "arrangement": arrangement,
        "issues": all_issues,
        "recommendations": recs,
        "reference_comparison": ref_cmp,
    })


def critique_audio(
    audio_path: str | os.PathLike[str],
    *,
    reference_path: str | os.PathLike[str] | None = None,
    bpm: float | None = None,
    expected_key: str | None = None,
    genre: str | None = None,
) -> dict[str, Any]:
    """Load an audio file and run full musical & rhythmic critique."""
    _validate_bpm(bpm)
    if expected_key is not None:
        _parse_key(expected_key)
    if reference_path is not None:
        ref_p = Path(reference_path).expanduser()
        if not ref_p.is_file():
            raise FileNotFoundError(f"Reference audio file not found: {ref_p}")
    samples, sr = load_audio_samples(audio_path)
    result = critique_samples(
        samples,
        sr,
        reference_path=reference_path,
        bpm=bpm,
        expected_key=expected_key,
        genre=genre,
        audio_path=str(audio_path),
    )
    result["path"] = str(audio_path)
    return result
