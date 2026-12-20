"""Drum-stem transcription to kick / snare / hi-hat / open-hat notes (numpy only, no librosa).

`transcribe_drum_stem` decodes a drum stem (WAV, FLAC, OGG and FL Studio's
Ogg-in-WAV container), computes a log-magnitude STFT (`n_fft=1024`, `hop=256`
at 44.1 kHz, scaled up for higher sample rates) and detects onsets with
half-wave-rectified spectral flux in three bands:

* kick 30–160 Hz → MIDI 36,
* snare/clap 200–2500 Hz plus the 2500–5500 Hz crack → MIDI 38,
* hi-hat 6–16 kHz → MIDI 42, or MIDI 46 (open hat) when the top band rings
  longer than 120 ms.

Each band has its own adaptive peak picker and a 45 ms refractory window, so a
kick and a hat (or a snare and a hat) struck together both come out. Each
candidate then passes a spectral gate that rejects bleed from the other
instruments (a kick's click in the snare band, a snare's sizzle in the hat band).

MIDI numbers follow General MIDI and FL's FPC layout. FL's piano roll names
MIDI 36 "C3" and MIDI 38 "D3".

numpy, scipy and soundfile are imported lazily. Only numpy is required:
without soundfile, plain PCM WAV files are read with the stdlib `wave` module.
"""

from __future__ import annotations

import io
import logging
import math
import numbers
import os
import wave
from pathlib import Path
from typing import Any

log = logging.getLogger(__name__)

DRUM_MIDI = {"kick": 36, "snare": 38, "hihat": 42, "open_hat": 46}
CLASSES = ("kick", "snare", "hihat", "open_hat")
MIN_BPM = 70.0
MAX_BPM = 185.0
MAX_ANALYSIS_SEC = 240.0
OPEN_HAT_DECAY_MS = 120.0
REFRACTORY_MS = 45.0
SHORT_CLIP_FRAMES = 2048
MIN_DETECT_FRAMES = 512  # below this an onset analysis means nothing: detection is skipped
# Noise-floor guard: a class's onset flux must stand out from its own median (99.5th
# percentile over median). Stationary white noise sits near 3.5 (kick: few FFT bins)
# and 1.3 (snare, hat); a drum loop under noise at -15 dB SNR still reaches 6 and 1.9.
FLUX_CONTRAST_MIN = {"kick": 4.5, "snare": 1.5, "hihat": 1.5}
NOISE_GUARD_MIN_FRAMES = 32

# Bands in Hz.
_KICK_BAND = (30.0, 160.0)
_SNARE_BAND = (200.0, 2500.0)
_CRACK_BAND = (2500.0, 5500.0)
_HAT_BAND = (6000.0, 16000.0)
_NOISE_MID_BAND = (1000.0, 5500.0)  # snare body noise, used by the gates
_AIR_BAND = (9000.0, 16000.0)  # hat "air", used by the hat gate
_DECAY_BAND = (12500.0, 16000.0)  # open/closed hat decay (above most snare sizzle)


def _np():
    try:
        import numpy as np
    except ImportError as exc:  # pragma: no cover - exercised only without numpy
        raise RuntimeError(
            "Drum transcription needs numpy. Install with: pip install \"flmcp-studio[audio]\""
        ) from exc
    return np


def _num(name: str, value: Any, lo: float, hi: float) -> float:
    if isinstance(value, bool) or not isinstance(value, numbers.Real):
        raise ValueError(f"{name} must be a number, got {value!r}")
    v = float(value)
    if not math.isfinite(v) or v < lo or v > hi:
        raise ValueError(f"{name} must be a finite number between {lo:g} and {hi:g}, got {value!r}")
    return v


# ---------------------------------------------------------------------------
# Decoding
# ---------------------------------------------------------------------------


def _read_wav_stdlib(path: Path) -> tuple[Any, int]:
    np = _np()
    try:
        with wave.open(str(path), "rb") as wf:
            ch = wf.getnchannels()
            width = wf.getsampwidth()
            sr = wf.getframerate()
            n = min(wf.getnframes(), int(sr * MAX_ANALYSIS_SEC) if sr > 0 else 0)
            raw = wf.readframes(n)
    except (wave.Error, EOFError) as exc:
        raise ValueError(
            f"could not decode {path.name}: {exc}. Without the optional `soundfile` package only "
            "PCM WAV files can be read (pip install \"flmcp-studio[audio]\")"
        ) from exc
    if width == 1:
        data = (np.frombuffer(raw, dtype=np.uint8).astype(np.float64) - 128.0) / 128.0
    elif width == 2:
        data = np.frombuffer(raw, dtype="<i2").astype(np.float64) / 32768.0
    elif width == 3:
        b = np.frombuffer(raw, dtype=np.uint8)
        b = b[: len(b) - len(b) % 3].reshape(-1, 3).astype(np.int32)
        ints = b[:, 0] | (b[:, 1] << 8) | (b[:, 2] << 16)
        ints = np.where(ints >= 1 << 23, ints - (1 << 24), ints)
        data = ints.astype(np.float64) / float(1 << 23)
    elif width == 4:
        data = np.frombuffer(raw, dtype="<i4").astype(np.float64) / float(1 << 31)
    else:
        raise ValueError(f"unsupported WAV sample width: {width} bytes")
    if ch > 1:
        data = data[: len(data) - len(data) % ch].reshape(-1, ch).mean(axis=1)
    return data, sr


def _load_mono(path: Path) -> tuple[Any, int, bool]:
    """Return `(mono float64 samples, sample_rate, truncated)`."""
    np = _np()
    try:
        import soundfile as sf
    except (ImportError, OSError):
        sf = None

    if sf is not None:
        source: Any = str(path)
        try:
            info = sf.info(source)
        except Exception:  # noqa: BLE001 - soundfile raises several types for bad input
            from .sample_library import _extract_embedded_ogg

            ogg = _extract_embedded_ogg(path)
            if ogg is None:
                if path.suffix.lower() == ".wav":
                    try:
                        data, sr = _read_wav_stdlib(path)
                    except ValueError:
                        pass
                    else:
                        return data, sr, False
                raise ValueError(f"could not decode {path.name}: not a readable audio file")
            source = io.BytesIO(ogg)
            try:
                info = sf.info(source)
            except Exception as exc:  # noqa: BLE001
                raise ValueError(f"could not decode FL Ogg-in-WAV data in {path.name}") from exc
            source.seek(0)
        sr = int(info.samplerate)
        if sr <= 0:
            raise ValueError(f"{path.name} has an invalid sample rate")
        limit = int(sr * MAX_ANALYSIS_SEC)
        try:
            with sf.SoundFile(source) as fh:
                arr = fh.read(min(fh.frames, limit) if fh.frames > 0 else limit,
                              dtype="float64", always_2d=True)
        except Exception as exc:  # noqa: BLE001
            raise ValueError(f"could not decode {path.name}: {exc}") from exc
        truncated = info.frames > limit
        mono = arr.mean(axis=1) if arr.size else np.zeros(0)
        return mono, sr, truncated

    if path.suffix.lower() != ".wav":
        raise RuntimeError(
            f"reading {path.suffix} files needs the optional `soundfile` package "
            "(pip install \"flmcp-studio[audio]\"); PCM WAV works without it"
        )
    data, sr = _read_wav_stdlib(path)
    return data, sr, False


# ---------------------------------------------------------------------------
# Analysis helpers
# ---------------------------------------------------------------------------


def _band_slice(freqs: Any, band: tuple[float, float], sr: int) -> slice:
    np = _np()
    lo, hi = band
    hi = min(hi, 0.49 * sr)
    lo = min(lo, 0.8 * hi)
    i0 = int(np.searchsorted(freqs, lo, side="left"))
    i1 = int(np.searchsorted(freqs, hi, side="right"))
    return slice(i0, max(i0 + 1, i1))


def _moving_mean(x: Any, radius: int) -> Any:
    np = _np()
    if radius <= 0:
        return x.copy()
    c = np.concatenate([[0.0], np.cumsum(x)])
    n = len(x)
    lo = np.clip(np.arange(n) - radius, 0, n)
    hi = np.clip(np.arange(n) + radius + 1, 0, n)
    return (c[hi] - c[lo]) / np.maximum(hi - lo, 1)


def _pick_peaks(odf: Any, *, delta: float, radius: int, refractory: int) -> list[int]:
    """Adaptive local-maximum peak picking with a refractory window (frames)."""
    np = _np()
    peak = float(np.max(odf)) if len(odf) else 0.0
    if peak <= 1e-12:
        return []
    x = odf / peak
    thresh = _moving_mean(x, radius) + delta
    picks: list[int] = []
    last = -10**9
    n = len(x)
    for i in range(n):
        if x[i] < thresh[i] or x[i] <= 0:
            continue
        lo, hi = max(0, i - 2), min(n, i + 3)
        if x[i] < np.max(x[lo:hi]) or (i > lo and x[i] == np.max(x[lo:i])):
            continue
        if i - last < refractory:
            if picks and x[i] > x[picks[-1]]:
                picks[-1] = i
                last = i
            continue
        picks.append(i)
        last = i
    return picks


def _backtrack(x: Any, i: int, max_back: int, floor_frac: float = 0.3) -> int:
    """Walk back from an ODF peak to where its rise starts."""
    floor = floor_frac * float(x[i])
    j = i
    # Stop at the floor or where the ODF turns up again (the tail of an earlier hit).
    while j > 0 and i - j < max_back and floor <= float(x[j - 1]) <= 1.05 * float(x[j]):
        j -= 1
    return j


def _estimate_bpm(env: Any, frame_rate: float) -> float | None:
    """Tempo from the onset-envelope autocorrelation (70–185 BPM), or None if unclear."""
    np = _np()
    if len(env) < 8:
        return None
    x = env - env.mean()
    if float(np.max(np.abs(x))) <= 1e-12:
        return None
    n = len(x)
    nfft = 1 << (2 * n - 1).bit_length()
    spec = np.fft.rfft(x, nfft)
    ac = np.fft.irfft(spec * np.conj(spec), nfft)[:n]
    if ac[0] <= 0:
        return None
    # Unbiased autocorrelation, so bar-length lags in a short loop still count.
    ac = ac / (n - np.arange(n))
    ac = ac / ac[0]
    lag_lo = int(math.floor(60.0 * frame_rate / MAX_BPM))
    lag_hi = int(math.ceil(60.0 * frame_rate / MIN_BPM))
    lag_hi = min(lag_hi, int(0.75 * n) - 1)
    if lag_hi <= lag_lo + 1:
        return None

    def at(lag: float) -> float | None:
        i = int(round(lag))
        if i < 1 or i + 1 >= int(0.75 * n):
            return None
        return float(np.max(ac[i - 1:i + 2]))

    best_lag, best_score = 0, -1e9
    for lag in range(max(2, lag_lo), lag_hi + 1):
        # Comb over the metrical levels: beat, half bar, bar, and the 8th-note subdivision.
        score = ac[lag]
        for mult, weight in ((2, 0.6), (4, 0.6), (0.5, 0.3)):
            v = at(lag * mult)
            if v is not None:
                score += weight * v
        bpm = 60.0 * frame_rate / lag
        score *= math.exp(-0.5 * (math.log2(bpm / 120.0) / 1.5) ** 2)
        if score > best_score:
            best_lag, best_score = lag, score
    if best_lag <= 0 or best_score <= 0:
        return None
    lag = float(best_lag)
    if 1 <= best_lag < n - 1:
        a, b, c = ac[best_lag - 1], ac[best_lag], ac[best_lag + 1]
        denom = a - 2 * b + c
        if abs(denom) > 1e-12:
            lag += max(-0.5, min(0.5, 0.5 * (a - c) / denom))
    return 60.0 * frame_rate / lag


def _robust_ref(values: list[float]) -> float:
    """Upper-quartile level of a class's candidates: one huge hit can't mute the rest."""
    if not values:
        return 0.0
    return float(_np().percentile(values, 75))


def _velocity(strength: float, ref: float) -> float:
    if ref <= 0 or strength <= 0:
        return 0.25
    db = 10.0 * math.log10(strength / ref)
    return round(max(0.25, min(1.0, 1.0 + db / 36.0)), 3)


def _analyse(x: Any, sr: int, warnings: list[str]) -> dict[str, Any]:
    """Log-magnitude STFT, per-band power, onset functions and the noise-floor check."""
    np = _np()
    scale = 2 ** max(0, int(round(math.log2(max(1.0, sr / 44100.0)))))
    n_fft = 1024 * scale
    hop = 256 * scale
    pad = n_fft
    xp = np.concatenate([np.zeros(pad), x, np.zeros(pad + n_fft)])
    n_frames = 1 + (len(xp) - n_fft) // hop
    win = np.hanning(n_fft + 1)[:-1].astype(np.float32)
    freqs = np.fft.rfftfreq(n_fft, 1.0 / sr)
    power = np.empty((n_frames, n_fft // 2 + 1), dtype=np.float32)
    chunk = 2048
    for s in range(0, n_frames, chunk):
        e = min(n_frames, s + chunk)
        idx = np.arange(n_fft)[None, :] + hop * np.arange(s, e)[:, None]
        spec = np.fft.rfft(xp[idx].astype(np.float32) * win, axis=1)
        power[s:e] = (spec.real ** 2 + spec.imag ** 2).astype(np.float32)
    frame_rate = sr / hop
    frame_times = (np.arange(n_frames) * hop + n_fft / 2 - pad) / sr

    peak_power = float(power.max())
    if peak_power <= 1e-14:
        warnings.append("the clip is silent")
    mag = np.sqrt(power / max(peak_power, 1e-30))
    logmag = np.log1p(1000.0 * mag)
    flux = np.maximum(0.0, np.diff(logmag, axis=0, prepend=logmag[:1]))
    # Linear-magnitude flux too: log flux is tiny for a hit over a still-ringing tail
    # (a kick 1/16 after another kick), linear flux is not.
    lin_flux = np.maximum(0.0, np.diff(mag, axis=0, prepend=mag[:1]))

    bands = {
        "kick": _band_slice(freqs, _KICK_BAND, sr),
        "snare": _band_slice(freqs, _SNARE_BAND, sr),
        "crack": _band_slice(freqs, _CRACK_BAND, sr),
        "hat": _band_slice(freqs, _HAT_BAND, sr),
        "noise": _band_slice(freqs, _NOISE_MID_BAND, sr),
        "air": _band_slice(freqs, _AIR_BAND, sr),
        "decay": _band_slice(freqs, _DECAY_BAND, sr),
    }
    smooth = np.array([0.25, 0.5, 0.25])
    parts = {"kick": (("kick", 1.0),), "snare": (("snare", 0.6), ("crack", 0.4)), "hihat": (("hat", 1.0),)}
    odf: dict[str, Any] = {}
    raw_flux: dict[str, Any] = {}
    for cls, weights in parts.items():
        lg = sum(w * flux[:, bands[k]].mean(axis=1) for k, w in weights)
        ln = sum(w * lin_flux[:, bands[k]].mean(axis=1) for k, w in weights)
        odf[cls] = np.convolve((lg / (float(np.max(lg)) + 1e-12)) + (ln / (float(np.max(ln)) + 1e-12)),
                               smooth, mode="same")
        raw_flux[cls] = np.convolve(lg, smooth, mode="same")
    band_power = {k: power[:, sl].sum(axis=1).astype(np.float64) for k, sl in bands.items()}

    # A smoothed flux sample uses STFT frames i-2 through i+1. Exclude
    # windows touching padding: a cut through brown noise looks like a hit.
    inside = ((frame_times >= (n_fft / 2 + 2 * hop) / sr)
              & (frame_times <= (len(x) - n_fft / 2 - hop) / sr))
    floors: dict[str, float] = {}
    contrast: dict[str, float] = {}
    suppressed: list[str] = []
    if int(inside.sum()) >= NOISE_GUARD_MIN_FRAMES and peak_power > 1e-14:
        for cls, raw in raw_flux.items():
            body = raw[inside]
            med = float(np.median(body))
            if med <= 1e-12:
                continue  # silence between hits: nothing to guard against
            floors[cls] = med
            contrast[cls] = float(np.percentile(body, 99.5)) / med
            if contrast[cls] < FLUX_CONTRAST_MIN[cls]:
                suppressed.append(cls)
    return {
        "n_fft": n_fft, "hop": hop, "frame_rate": frame_rate, "frame_times": frame_times,
        "bands": bands, "odf": odf, "raw_flux": raw_flux, "band_power": band_power,
        "floors": floors, "contrast": contrast, "suppressed": suppressed,
    }


def _noise_guard_warning(suppressed: list[str], warnings: list[str]) -> list[str]:
    if suppressed:
        what = "any band" if len(suppressed) == 3 else "the " + "/".join(suppressed) + " band"
        warnings.append(
            f"no onsets stand out from the noise floor in {what} (stationary noise or a pad?); "
            "skipped " + ("detection" if len(suppressed) == 3 else "those hits")
        )
    return suppressed


def _double_time(a: dict[str, Any], bpm: float, duration: float) -> bool:
    """Resolve an octave ambiguity from fast hats and the snare backbeat."""
    if "hihat" in a["suppressed"]:
        return False
    np = _np()
    fps = a["frame_rate"]
    beat = 60.0 * fps / bpm
    radius = max(2, round(0.10 * fps))
    hats = _pick_peaks(a["odf"]["hihat"], delta=0.12, radius=radius, refractory=math.ceil(0.045 * fps))
    # Fast eighths give four hats per slow beat. Require a sustained pulse,
    # so a short fill alone cannot double the tempo.
    if len(hats) < max(6, 3.25 * duration * bpm / 60) or np.median(np.diff(hats)) > 0.30 * beat:
        return False
    # A slow backbeat can also have sixteenth-note hats. Test the snare's
    # mid-band energy separately from high-band clicks and kick bleed.
    snares = _pick_peaks(a["band_power"]["noise"], delta=0.20, radius=radius, refractory=round(0.1 * fps))
    return len(snares) < 3 or not 1.8 <= np.median(np.diff(snares)) / beat <= 2.2


def _tempo_from_odfs(
    a: dict[str, Any], duration: float, bpb: float,
) -> tuple[float | None, str | None, list[float]]:
    """Tempo from the usable classes' onset functions, snapped to the loop length when close."""
    usable = [o for cls, o in a["odf"].items() if cls not in a["suppressed"]]
    if not usable:
        return None, None, []
    env = sum(o / (float(o.max()) + 1e-12) for o in usable)
    est = _estimate_bpm(env, a["frame_rate"])
    if est is None:
        return None, None, []
    beats = duration * est / 60.0
    whole_bars = max(1, int(round(beats / bpb)))
    snapped = whole_bars * bpb * 60.0 / duration
    source = "estimated"
    if abs(snapped - est) / est <= 0.03 and MIN_BPM <= snapped <= MAX_BPM:
        est, source = snapped, "estimated_loop_length"
    est = min(MAX_BPM, max(MIN_BPM, round(float(est), 2)))
    candidates = [est]
    if 160 <= 2 * est <= MAX_BPM:
        candidates.append(round(2 * est, 2))
        if _double_time(a, est, duration):
            candidates.reverse()
    elif est / 2 >= MIN_BPM:
        candidates.append(round(est / 2, 2))
    return candidates[0], source, candidates


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------


def estimate_tempo(audio_path: str | os.PathLike[str], *, beats_per_bar: float = 4.0) -> dict[str, Any]:
    """Tempo of a full mix or drum stem from its onset envelope (70–185 BPM), numpy only.

    Returns `bpm` (None when unclear), `bpm_source` (`estimated`,
    `estimated_loop_length` or None), `bpm_candidates` (selected tempo first,
    then a plausible octave alternative) and `warnings`. Uses the same band onset
    functions and noise-floor guard as `transcribe_drum_stem`, so sustained
    harmonic parts and stationary noise don't produce a tempo.
    """
    np = _np()
    path = Path(audio_path).expanduser()
    if not path.is_file():
        raise FileNotFoundError(f"audio file not found: {path}")
    bpb = _num("beats_per_bar", beats_per_bar, 1.0, 16.0)
    x, sr, truncated = _load_mono(path)
    warnings: list[str] = []
    if truncated:
        warnings.append(f"only the first {MAX_ANALYSIS_SEC:g} s were analysed")
    if x.size < MIN_DETECT_FRAMES or not np.all(np.isfinite(x)):
        return {"bpm": None, "bpm_source": None, "bpm_candidates": [],
                "warnings": warnings + ["clip too short or invalid for tempo"]}
    a = _analyse(x, sr, warnings)
    _noise_guard_warning(a["suppressed"], warnings)
    bpm, source, candidates = _tempo_from_odfs(a, len(x) / sr, bpb)
    return {"bpm": bpm, "bpm_source": source, "bpm_candidates": candidates, "warnings": warnings}


def transcribe_drum_stem(
    audio_path: str | os.PathLike[str],
    *,
    bpm: float | None = None,
    bars: int | None = None,
    quantize_grid: int = 16,
    sensitivity: float = 0.5,
    beats_per_bar: float = 4.0,
) -> dict[str, Any]:
    """Transcribe a drum stem into kick (36), snare (38), closed hat (42) and open hat (46) hits.

    `bpm` (40–300) is estimated from the onset envelope (70–185 BPM) when None.
    `bars` defaults to the clip length in bars. The clip is assumed to start on
    the downbeat. `quantize_grid` is 16 or 32 per whole note, with
    `beats_per_bar` in quarter notes (3 for both 3/4 and 6/8). `sensitivity`
    (0–1, default 0.5) lowers the detection thresholds as it rises.

    Returns `notes` (`time_bars`/`duration_bars` are 0-based bar positions,
    `micro_offset_ms` is the hit's offset from its grid slot, `velocity` is
    0.25–1.0), `step_grids` (per class, four steps per quarter note),
    `bpm_candidates` (estimated tempos, preferred first),
    `hit_counts`, `density_per_bar` and `estimated_groove_swing` (MPC-style
    percent: 50 straight, ~66 triplet feel).
    """
    np = _np()
    if not isinstance(audio_path, (str, os.PathLike)) or not str(audio_path).strip():
        raise ValueError("audio_path must be a file path")
    path = Path(audio_path).expanduser()
    if not path.is_file():
        raise FileNotFoundError(f"audio file not found: {path}")
    if bpm is not None:
        bpm = _num("bpm", bpm, 40.0, 300.0)
    if bars is not None:
        if isinstance(bars, bool) or not isinstance(bars, numbers.Integral) or not 1 <= bars <= 512:
            raise ValueError(f"bars must be an integer between 1 and 512, got {bars!r}")
        bars = int(bars)
    if isinstance(quantize_grid, bool) or quantize_grid not in (16, 32):
        raise ValueError(f"quantize_grid must be 16 or 32, got {quantize_grid!r}")
    sens = _num("sensitivity", sensitivity, 0.0, 1.0)
    bpb = _num("beats_per_bar", beats_per_bar, 1.0, 16.0)
    steps_per_bar = round(4 * bpb)
    grid = steps_per_bar * (int(quantize_grid) // 16)
    if path.stat().st_size == 0:
        raise ValueError(f"{path.name} is empty")

    x, sr, truncated = _load_mono(path)
    warnings: list[str] = []
    if truncated:
        warnings.append(f"only the first {MAX_ANALYSIS_SEC:g} s were analysed")
    if x.size == 0:
        raise ValueError(f"{path.name} contains no audio frames")
    if not np.all(np.isfinite(x)):
        raise ValueError(f"{path.name} contains non-finite samples (NaN/Inf)")
    n_samples = len(x)
    duration = n_samples / sr
    if n_samples < SHORT_CLIP_FRAMES:
        warnings.append(f"short clip ({n_samples} frames); results may be incomplete")

    detect = n_samples >= MIN_DETECT_FRAMES
    if not detect:
        warnings.append(
            f"clip too short for onset analysis ({n_samples} frames < {MIN_DETECT_FRAMES}); no hits detected"
        )
    a = _analyse(x, sr, warnings)
    n_fft, hop, frame_rate = a["n_fft"], a["hop"], a["frame_rate"]
    frame_times, odf = a["frame_times"], a["odf"]
    raw_flux, floors = a["raw_flux"], a["floors"]
    band_power = a["band_power"]
    has_hat_band = _HAT_BAND[0] < 0.49 * sr
    suppressed = _noise_guard_warning(a["suppressed"], warnings) if detect else []

    # Peak picking ---------------------------------------------------------
    delta = 0.20 - 0.16 * sens
    radius = max(2, int(round(0.10 * frame_rate)))
    refractory = max(1, int(math.ceil(REFRACTORY_MS / 1000.0 * frame_rate)))
    # Onset frames are where the flux starts to rise, i.e. while the hit is near the
    # leading edge of the window. "Attack" energy is the peak over the next full
    # window, "sustain" the mean 12–45 ms after the hit, both above the level 12 ms
    # before the onset frame.
    pre = max(2, int(round(0.012 * frame_rate)))
    half = max(1, int(round(0.5 * n_fft / hop)))
    on_len = int(round(n_fft / hop)) + 1
    sus0 = half + max(2, int(round(0.012 * frame_rate)))
    sus1 = half + max(4, int(round(0.045 * frame_rate)))

    def window_stat(key: str, i: int, a: int, b: int, fn: Any) -> float:
        arr = band_power[key]
        lo, hi = max(0, i + a), min(len(arr), i + b)
        return float(fn(arr[lo:hi])) if hi > lo else 0.0

    # A kick's sweep reaches full low-band energy 30-50 ms in: give it a longer window.
    kick_len = max(on_len, int(round(0.07 * frame_rate)) + half)

    def increments(i: int, peak: int) -> dict[str, float]:
        # `i` is where the rise starts, `peak` the ODF peak: the attack window spans both,
        # so a backtrack that overshoots (through a ringing tail) can't miss the hit.
        out = {}
        span = peak - i
        for k in band_power:
            ref = float(band_power[k][max(0, i - pre)])
            length = (kick_len if k == "kick" else on_len) + span
            out[k] = max(0.0, window_stat(k, i, 0, length, np.max) - ref)
            out[k + "_sus"] = max(0.0, window_stat(k, peak, sus0, sus1, np.mean) - ref)
        out["peak_frame"] = float(peak)
        return out

    gate_frac = 0.25 - 0.2 * sens
    max_back = max(2, int(round(0.035 * frame_rate)))
    candidates: dict[str, list[tuple[int, dict[str, float]]]] = {}
    for cls in ("kick", "snare", "hihat"):
        if not detect or cls in suppressed or (cls == "hihat" and not has_hat_band):
            candidates[cls] = []
            continue
        picks = _pick_peaks(odf[cls], delta=delta, radius=radius, refractory=refractory)
        if cls in floors:
            # A pick that doesn't clear the class's noise floor is a fluctuation, not a hit.
            picks = [i for i in picks if raw_flux[cls][i] >= FLUX_CONTRAST_MIN[cls] * floors[cls]]
        # A sweeping kick or a hit over a ringing tail peaks late in the ODF: measure
        # (and time) each hit from where its rise starts.
        starts = [_backtrack(odf[cls], i, max_back) for i in picks]
        candidates[cls] = [(j, increments(j, i)) for j, i in zip(starts, picks)]

    hits: list[dict[str, Any]] = []

    # Kick gate: the new low-band energy must outweigh the new 1–5.5 kHz noise (a
    # snare's shell leaks into 30–160 Hz, but its noise is far stronger).
    kick_c = [(i, f) for i, f in candidates["kick"]
              if f["kick"] > 0 and f["kick"] >= (1.0 - 0.5 * sens) * f["noise"]]
    kick_ref = _robust_ref([f["kick"] for _, f in kick_c])
    for i, f in kick_c:
        if f["kick"] >= gate_frac * kick_ref:
            hits.append({"cls": "kick", "frame": i, "peak": int(f["peak_frame"]),
                         "strength": f["kick"]})

    # Snare gate: broadband mid noise must sustain past the click and outweigh hat air.
    snare_c = []
    for i, f in candidates["snare"]:
        sus = f["noise_sus"]
        air = f["air_sus"] + f["air"] * 0.25
        if sus <= 0 or sus < (0.30 - 0.15 * sens) * air:
            continue
        snare_c.append((i, f, sus))
    snare_ref = _robust_ref([s for _, _, s in snare_c])
    for i, f, sus in snare_c:
        if sus >= gate_frac * snare_ref:
            hits.append({"cls": "snare", "frame": i, "peak": int(f["peak_frame"]),
                         "strength": f["snare"] + f["crack"]})

    # Hat gate: the onset must carry 9–16 kHz air beyond what a snare's sizzle explains.
    # When a simultaneous snare inflates the 1–5.5 kHz mid-noise denominator, relax the
    # air/noise ratio (provided non-snare hats exist in the clip) so snare-coincident
    # closed hats are kept while bare snares in hatless clips remain rejected.
    snare_frames = [h["frame"] for h in hits if h["cls"] == "snare"]
    base_air_ratio = 0.45 - 0.25 * sens
    snare_air_ratio = 0.20 - 0.10 * sens
    solo_hat_c = [
        (i, f)
        for i, f in candidates["hihat"]
        if not any(abs(i - k) <= refractory // 2 for k in snare_frames)
        and f["air"] >= base_air_ratio * f["noise"]
    ]
    solo_hat_ref = _robust_ref([f["air"] for _, f in solo_hat_c])
    hat_c = []
    for i, f in candidates["hihat"]:
        with_snare = any(abs(i - k) <= refractory // 2 for k in snare_frames)
        min_ratio = snare_air_ratio if (with_snare and solo_hat_ref > 0) else base_air_ratio
        if f["air"] < min_ratio * f["noise"]:
            continue
        hat_c.append((i, f))
    hat_ref = _robust_ref([f["air"] for _, f in hat_c])
    # Only high-band (hat/snare) onsets can interfere with the 12.5–16 kHz decay tail;
    # kicks carry negligible energy above 12.5 kHz and must not truncate open-hat ring.
    hi_onset_frames = sorted(set(snare_frames) | {i for i, _ in hat_c})
    for i, f in hat_c:
        if f["air"] < gate_frac * hat_ref:
            continue
        # Open/closed classification via 12.5–16 kHz tail energy ratio at 70–110 ms
        # relative to hit peak (measured above pre-onset baseline so an earlier open
        # hat's decaying tail doesn't make a subsequent closed hat look open).
        arr = band_power["decay"]
        base = float(arr[max(0, i - pre)])
        lo = i
        hi = min(len(arr), i + max(3, int(round(0.03 * frame_rate))))
        pk_i = lo + int(np.argmax(arr[lo:hi])) if hi > lo else i
        pk = float(arr[pk_i])
        pk_excess = max(0.0, pk - base)
        nxt_hi = next((j for j in hi_onset_frames if j > pk_i + refractory // 2), len(arr))

        target = base + pk_excess * 10 ** (-15.0 / 10.0)
        j = pk_i
        while j < nxt_hi and j < len(arr) and arr[j] > target:
            j += 1
        decay_ms = (j - i) * 1000.0 / frame_rate

        # A snare struck with the hat adds its own sizzle tail: ask for a stronger tail ratio.
        with_snare = any(abs(i - k) <= refractory // 2 for k in snare_frames)
        t_lo = pk_i + max(2, int(round(0.070 * frame_rate)))
        t_hi = pk_i + max(4, int(round(0.110 * frame_rate)))
        safe_hi = min(len(arr), t_hi, max(t_lo + 1, nxt_hi - pre))
        if pk_excess > 1e-12 and t_lo < safe_hi:
            tail_level = float(np.percentile(arr[t_lo:safe_hi], 35))
            tail_ratio = max(0.0, tail_level - base) / pk_excess
            is_open = tail_ratio >= (0.18 if with_snare else 0.10)
        else:
            is_open = decay_ms > OPEN_HAT_DECAY_MS * (1.5 if with_snare else 1.0)
        hits.append({
            "cls": "open_hat" if is_open else "hihat",
            "frame": i,
            "peak": int(f["peak_frame"]),
            "strength": f["hat"] + f["air"],
            "decay_ms": round(decay_ms, 1),
        })

    # Tempo and bars -------------------------------------------------------
    bpm_source = "given"
    bpm_candidates = []
    if bpm is None:
        est, est_source, bpm_candidates = _tempo_from_odfs(a, duration, bpb) if detect else (None, None, [])
        if est is None:
            bpm = 120.0
            bpm_source = "default"
            warnings.append("could not estimate the tempo; assumed 120 BPM")
        else:
            bpm, bpm_source = est, est_source
        bpm = round(float(bpm), 2)
    bar_sec = bpb * 60.0 / bpm
    step_sec = bar_sec / grid
    bars_given = bars is not None
    if bars is None:
        bars = max(1, int(round(duration / bar_sec)))

    # Timing: the flux starts rising while the hit is still near the leading edge of
    # the analysis window, so snap to the strongest rise of a time-domain envelope
    # just after the onset frame: the raw signal for kicks, a pre-emphasized one
    # (first difference, highs only) for snares and hats.
    env_hop = max(1, sr // 2000)

    def block_env(sig: Any) -> Any:
        a = np.abs(sig)
        m = len(a) // env_hop
        return a[: m * env_hop].reshape(m, env_hop).max(axis=1) if m else np.zeros(0)

    hp = np.diff(x, n=2, prepend=x[:1], append=x[-1:])  # +12 dB/oct pre-emphasis
    envs = {"low": block_env(x), "high": block_env(hp)}

    def hit_time(frame: int, peak: int, cls: str) -> float:
        t0 = float(frame_times[frame])
        t1 = float(frame_times[max(frame, peak)])
        env_td = envs["low" if cls == "kick" else "high"]
        n_env = len(env_td)
        if n_env < 3:
            return max(0.0, t0)
        c = max(0, int(t0 * sr / env_hop))
        if cls == "kick":
            # A kick over its own ringing tail can peak late in the low-band flux.
            a = max(0, c - int(0.040 * sr / env_hop))
        else:
            # The hit sits within half a window of the flux peak (plus the smoothing).
            earliest = max(t0 - 0.010, t1 - 0.5 * n_fft / sr - 0.010)
            a = max(0, int(earliest * sr / env_hop))
        b = min(n_env, max(0, int(t1 * sr / env_hop)) + int((0.5 * n_fft / sr + 0.012) * sr / env_hop))
        if b - a < 2:
            return max(0.0, t0)
        # Rise of each block above the loudest of the previous 2 ms (silence before the
        # clip start, so a hit at 0 s lands at 0): a noisy tail doesn't read as an onset.
        lb = 4
        padded = np.concatenate([np.zeros(lb), env_td[:b]])
        cur = padded[a + lb:b + lb]
        recent = np.max(np.stack([padded[a + j:b + j] for j in range(lb)]), axis=0)
        rise = cur - recent
        top = float(np.max(rise))
        if top <= 0:
            return max(0.0, t0)
        # The first strong rise, not the strongest: a later hit or a kick's body
        # inside the window must not pull the time late.
        k = int(np.argmax(rise >= 0.6 * top))
        return max(0.0, (a + k) * env_hop / sr)

    total_steps = bars * grid
    by_slot: dict[tuple[str, int], dict[str, Any]] = {}
    dropped = 0
    # Upper-quartile reference: one accented hit mustn't flatten every other velocity.
    refs = {cls: _robust_ref([h["strength"] for h in hits if h["cls"] == cls]) for cls in CLASSES}
    for h in hits:
        t = hit_time(h["frame"], h["peak"], h["cls"])
        slot = int(round(t / step_sec))
        if slot >= total_steps:
            if not bars_given and slot < total_steps + grid * 64:
                bars = slot // grid + 1
                total_steps = bars * grid
            else:
                dropped += 1
                continue
        key = (h["cls"], slot)
        prev = by_slot.get(key)
        if prev is None or h["strength"] > prev["strength"]:
            by_slot[key] = {**h, "time_sec": t, "slot": slot}

    notes = []
    note_slots: list[tuple[str, int]] = []
    for (cls, slot), h in sorted(by_slot.items(), key=lambda kv: (kv[0][1], DRUM_MIDI[kv[0][0]])):
        dur_steps = 2 if cls == "open_hat" else 1
        note = {
            "midi": DRUM_MIDI[cls],
            "drum": cls,
            "time_bars": round(slot / grid, 6),
            "duration_bars": round(dur_steps / grid, 6),
            "velocity": _velocity(h["strength"], refs[cls]),
            "micro_offset_ms": round((h["time_sec"] - slot * step_sec) * 1000.0, 2),
            "time_sec": round(h["time_sec"], 4),
        }
        if "decay_ms" in h:
            note["decay_ms"] = h["decay_ms"]
        notes.append(note)
        note_slots.append((cls, slot))

    hit_counts = {cls: sum(1 for n in notes if n["drum"] == cls) for cls in CLASSES}
    step_grids = {cls: [0] * (steps_per_bar * bars) for cls in CLASSES}
    density = [0] * bars
    slot_div = max(1, grid // steps_per_bar)
    for cls, slot in note_slots:
        slot16 = slot // slot_div
        if 0 <= slot16 < steps_per_bar * bars:
            step_grids[cls][slot16] = 1
        b = slot // grid
        if 0 <= b < bars:
            density[b] += 1

    # Swing: average delay of hits on off-beat 16ths, in 16th-note units.
    step16 = bar_sec / steps_per_bar
    offsets = []
    for n in notes:
        pos = n["time_sec"] / step16
        k = int(round(pos))
        if k % 2 == 1 and abs(pos - k) < 0.5:
            offsets.append(pos - k)
    swing_fraction = float(np.median(offsets)) if len(offsets) >= 2 else 0.0
    swing_fraction = max(-0.5, min(1.0, swing_fraction))
    # On a 2-sixteenth pair, straight off-beat sits at 1/2 (50%), triplet at 2/3 (+1/3 step = 66.7%).
    swing_percent = round(50.0 + 50.0 * swing_fraction, 1)

    if dropped:
        warnings.append(f"{dropped} hit(s) after bar {bars} were dropped")

    return {
        "ok": True,
        "path": str(path),
        "sample_rate": sr,
        "duration_sec": round(duration, 4),
        "bpm": bpm,
        "bpm_source": bpm_source,
        "bpm_candidates": bpm_candidates,
        "bars": bars,
        "beats_per_bar": bpb,
        "quantize_grid": int(quantize_grid),
        "hit_counts": hit_counts,
        "notes": notes,
        "step_grids": step_grids,
        "steps_per_bar": steps_per_bar,
        "density_per_bar": density,
        "estimated_groove_swing": swing_percent,
        "swing_fraction": round(swing_fraction, 3),
        "analysis": {"n_fft": n_fft, "hop": hop, "sensitivity": sens},
        "warnings": warnings,
    }
