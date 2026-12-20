"""Studio-grade one-shot drum and FX synthesizer (808s, kicks, snares, hats, risers, impacts).

Every generator renders a stereo float buffer with numpy, removes DC, applies
click-free raised-cosine fades, normalizes the peak to -1.0 dBFS and writes a
WAV file atomically (temp file in the target folder, then publish without
replacement unless explicitly requested).
`soundfile` writes 24-bit PCM when it is installed. Otherwise the stdlib `wave`
module writes 16-bit PCM.

The heavy dependencies (numpy, scipy, soundfile) are imported lazily inside the
functions so importing this module never pulls them in
(`tests/test_lazy_imports.py`). scipy is optional: the DC blocker falls back to
a numpy loop, and every other filter is a zero-phase FFT-domain Butterworth
magnitude response or a short-time spectral mask.

Note names use scientific pitch notation (C4 = MIDI 60 = 261.63 Hz), so the
default 808 root `"C2"` is 65.41 Hz. FL Studio labels the same MIDI note 36 as
"C3" in the piano roll.
"""

from __future__ import annotations

import inspect
import logging
import math
import numbers
import os
import re
import struct
import tempfile
import wave
from pathlib import Path
from typing import Any

log = logging.getLogger(__name__)

TARGET_PEAK_DBFS = -1.0
MIN_SAMPLE_RATE = 22050
MAX_SAMPLE_RATE = 96000
MAX_DURATION_SEC = 60.0
# Hard ceiling on rendered frames per call (60 s at 96 kHz), so no argument mix can
# ask numpy for a multi-gigabyte buffer.
MAX_FRAMES = int(MAX_DURATION_SEC * MAX_SAMPLE_RATE)

KINDS: tuple[str, ...] = (
    "808", "kick", "snare", "clap", "hihat", "open_hat", "crash", "riser", "downlifter", "impact",
    "log_drum", "shaker", "cowbell", "rimshot",
)
ONE_SHOT_KINDS: tuple[str, ...] = KINDS
KICK_STYLES: tuple[str, ...] = (
    "trap", "house", "dnb", "boom_bap", "amapiano", "uk_garage", "melodic_techno", "phonk",
)
SNARE_STYLES: tuple[str, ...] = (
    "trap", "house", "dnb", "boom_bap", "rim", "phonk",
)
RISER_STYLES: tuple[str, ...] = ("noise_sweep", "pitch_up", "sub_swell")
DOWNLIFTER_STYLES: tuple[str, ...] = ("noise_sweep", "pitch_down", "sub_drop")

_KIND_ALIASES = {
    "bass_808": "808",
    "sub_808": "808",
    "handclap": "clap",
    "hat": "hihat",
    "hi_hat": "hihat",
    "closed_hat": "hihat",
    "closed_hihat": "hihat",
    "ch": "hihat",
    "oh": "open_hat",
    "openhat": "open_hat",
    "open_hihat": "open_hat",
    "cymbal": "crash",
    "crash_cymbal": "crash",
    "uplifter": "riser",
    "downsweep": "downlifter",
    "fall": "downlifter",
    "boom": "impact",
    "logdrum": "log_drum",
    "amapiano_log_drum": "log_drum",
    "amapiano_log": "log_drum",
    "cabasa": "shaker",
    "maraca": "shaker",
    "amapiano_shaker": "shaker",
    "808_cowbell": "cowbell",
    "phonk_cowbell": "cowbell",
    "memphis_cowbell": "cowbell",
    "rim": "rimshot",
    "rim_shot": "rimshot",
    "cross_stick": "rimshot",
    "sidestick": "rimshot",
    "side_stick": "rimshot",
    "wood_rim": "rimshot",
}

# Kick styles: pitch sweep start multiple, sweep time constant (s), body decay as a
# fraction of the duration, click level, click band top (Hz), saturation drive.
_KICK_PRESETS: dict[str, dict[str, float]] = {
    "trap": {"sweep_mult": 5.0, "sweep_tau": 0.030, "body_frac": 0.36, "click": 0.45,
             "click_lp": 6000.0, "drive": 1.6},
    "house": {"sweep_mult": 4.0, "sweep_tau": 0.018, "body_frac": 0.26, "click": 0.60,
              "click_lp": 7000.0, "drive": 2.2},
    "dnb": {"sweep_mult": 6.0, "sweep_tau": 0.012, "body_frac": 0.20, "click": 0.80,
            "click_lp": 8000.0, "drive": 2.0},
    "boom_bap": {"sweep_mult": 3.5, "sweep_tau": 0.026, "body_frac": 0.30, "click": 0.35,
                 "click_lp": 4000.0, "drive": 3.0},
    "amapiano": {"sweep_mult": 3.2, "sweep_tau": 0.022, "body_frac": 0.34, "click": 0.25,
                 "click_lp": 3200.0, "drive": 1.4},
    "uk_garage": {"sweep_mult": 4.6, "sweep_tau": 0.014, "body_frac": 0.22, "click": 0.68,
                  "click_lp": 7200.0, "drive": 2.0},
    "melodic_techno": {"sweep_mult": 4.8, "sweep_tau": 0.020, "body_frac": 0.32, "click": 0.65,
                       "click_lp": 6500.0, "drive": 2.6},
    "phonk": {"sweep_mult": 5.5, "sweep_tau": 0.024, "body_frac": 0.30, "click": 0.55,
              "click_lp": 5200.0, "drive": 4.2},
}

# Snare styles: noise band (Hz), noise decay (s at 0.25 s length), shell decay (s),
# noise / shell mix, shell pitch drop (semitones).
_SNARE_PRESETS: dict[str, dict[str, Any]] = {
    "trap": {"band": (1800.0, 7500.0), "noise_tau": 0.075, "shell_tau": 0.045,
             "noise_mix": 0.70, "shell_mix": 0.45, "drop_st": 4.0},
    "house": {"band": (1200.0, 8000.0), "noise_tau": 0.065, "shell_tau": 0.040,
              "noise_mix": 0.65, "shell_mix": 0.40, "drop_st": 3.0},
    "dnb": {"band": (2000.0, 9500.0), "noise_tau": 0.050, "shell_tau": 0.035,
            "noise_mix": 0.60, "shell_mix": 0.55, "drop_st": 5.0},
    "boom_bap": {"band": (900.0, 6000.0), "noise_tau": 0.090, "shell_tau": 0.060,
                 "noise_mix": 0.60, "shell_mix": 0.55, "drop_st": 2.5},
    "rim": {"band": (1600.0, 6200.0), "noise_tau": 0.022, "shell_tau": 0.018,
            "noise_mix": 0.35, "shell_mix": 0.85, "drop_st": 6.0},
    "phonk": {"band": (1100.0, 6500.0), "noise_tau": 0.068, "shell_tau": 0.042,
              "noise_mix": 0.75, "shell_mix": 0.50, "drop_st": 4.5},
}

# The TR-808 cymbal/hat oscillator bank (Hz), before the brightness shift.
_HAT_OSC_HZ = (205.3, 304.4, 369.6, 522.7, 540.0, 800.0)

_PITCH_CLASSES = {"C": 0, "D": 2, "E": 4, "F": 5, "G": 7, "A": 9, "B": 11}
_NOTE_RE = re.compile(r"^\s*([A-Ga-g])\s*([#♯b♭]{0,2})\s*(-?\d{1,2})\s*$")
_HZ_RE = re.compile(r"^\s*(\d+(?:\.\d+)?)\s*hz\s*$", re.IGNORECASE)
_NUM_RE = re.compile(r"^\s*\d+(?:\.\d+)?\s*$")


# ---------------------------------------------------------------------------
# Validation helpers
# ---------------------------------------------------------------------------


def _np():
    try:
        import numpy as np
    except ImportError as exc:  # pragma: no cover - exercised only without numpy
        raise RuntimeError(
            "One-shot synthesis needs numpy. Install with: pip install \"flmcp-studio[audio]\""
        ) from exc
    return np


def _num(name: str, value: Any, lo: float, hi: float) -> float:
    """Return `value` as a finite float in `[lo, hi]` or raise `ValueError`."""
    if isinstance(value, bool) or not isinstance(value, numbers.Real):
        raise ValueError(f"{name} must be a number, got {value!r}")
    v = float(value)
    if not math.isfinite(v):
        raise ValueError(f"{name} must be finite, got {value!r}")
    if v < lo or v > hi:
        raise ValueError(f"{name} must be between {lo:g} and {hi:g}, got {v:g}")
    return v


def _unit(name: str, value: Any) -> float:
    return _num(name, value, 0.0, 1.0)


def _sample_rate(value: Any) -> int:
    if isinstance(value, bool) or not isinstance(value, numbers.Real):
        raise ValueError(f"sample_rate must be an integer, got {value!r}")
    v = float(value)
    if not math.isfinite(v) or v != int(v):
        raise ValueError(f"sample_rate must be an integer, got {value!r}")
    sr = int(v)
    if sr < MIN_SAMPLE_RATE or sr > MAX_SAMPLE_RATE:
        raise ValueError(
            f"sample_rate must be between {MIN_SAMPLE_RATE} and {MAX_SAMPLE_RATE} Hz, got {sr}"
        )
    return sr


def _choice(name: str, value: Any, options: tuple[str, ...]) -> str:
    key = str(value).strip().lower().replace("-", "_").replace(" ", "_")
    if key not in options:
        raise ValueError(f"{name} must be one of {', '.join(options)}; got {value!r}")
    return key


def note_to_hz(note: str | int | float) -> float:
    """Convert a note to Hz.

    * `int` → MIDI note number (0–127, 69 = A4 = 440 Hz).
    * `float` → a frequency in Hz (8–20000).
    * `str` → a note name in scientific pitch (`"C2"`, `"F#1"`, `"Bb1"`, `"Eb-1"`),
      a MIDI number (`"36"`), or a frequency (`"43.65"`, `"43.65 Hz"`).
    """
    if isinstance(note, bool):
        raise ValueError(f"note must be a MIDI number, note name or Hz, got {note!r}")
    if isinstance(note, numbers.Integral):
        midi = int(note)
        if midi < 0 or midi > 127:
            raise ValueError(f"MIDI note must be between 0 and 127, got {midi}")
        return 440.0 * 2.0 ** ((midi - 69) / 12.0)
    if isinstance(note, numbers.Real):
        return _num("frequency", note, 8.0, 20000.0)
    if isinstance(note, str):
        text = note.strip()
        m = _HZ_RE.match(text)
        if m:
            return _num("frequency", float(m.group(1)), 8.0, 20000.0)
        if _NUM_RE.match(text):
            if "." in text:
                return _num("frequency", float(text), 8.0, 20000.0)
            return note_to_hz(int(text))
        m = _NOTE_RE.match(text)
        if m:
            letter, accidentals, octave = m.groups()
            semis = _PITCH_CLASSES[letter.upper()]
            for ch in accidentals:
                semis += 1 if ch in "#♯" else -1
            midi = 12 * (int(octave) + 1) + semis
            if midi < 0 or midi > 127:
                raise ValueError(f"note {note!r} is outside the MIDI range")
            return 440.0 * 2.0 ** ((midi - 69) / 12.0)
    raise ValueError(
        f"could not parse note {note!r}: use a MIDI number (36), a note name ('C2', 'F#1', 'Bb1') "
        "or a frequency in Hz (43.65)"
    )


def _prepare_output(output_path: Any, overwrite: bool) -> Path:
    if not isinstance(output_path, (str, os.PathLike)) or not str(output_path).strip():
        raise ValueError("output_path must be a non-empty file path")
    path = Path(output_path).expanduser()
    if path.suffix.lower() != ".wav":
        raise ValueError(f"output_path must end in .wav, got {str(path)!r}")
    if path.exists() and path.is_dir():
        raise ValueError(f"output_path is a directory: {str(path)!r}")
    if path.exists() and not overwrite:
        raise FileExistsError(f"{path} already exists; pass overwrite=True to replace it")
    path.parent.mkdir(parents=True, exist_ok=True)
    return path


# ---------------------------------------------------------------------------
# DSP helpers (numpy; scipy optional)
# ---------------------------------------------------------------------------


def _dc_block(x: Any, sr: int, fc: float) -> Any:
    """First-order DC blocker `y[n] = x[n] - x[n-1] + r*y[n-1]` along axis 0."""
    np = _np()
    r = math.exp(-2.0 * math.pi * fc / sr)
    try:
        from scipy.signal import lfilter
    except ImportError:
        y = np.empty_like(x)
        px = np.zeros(x.shape[1:], dtype=x.dtype)
        py = np.zeros(x.shape[1:], dtype=x.dtype)
        for i in range(x.shape[0]):
            py = x[i] - px + r * py
            px = x[i]
            y[i] = py
        return y
    return lfilter([1.0, -1.0], [1.0, -r], x, axis=0)


def _butter_gain(freqs: Any, *, hp: float | None = None, lp: float | None = None,
                 order: int = 2) -> Any:
    np = _np()
    g = np.ones_like(freqs, dtype=np.float64)
    if hp is not None and hp > 0:
        with np.errstate(divide="ignore", over="ignore"):
            g = g / np.sqrt(1.0 + (hp / np.maximum(freqs, 1e-6)) ** (2 * order))
    if lp is not None and lp > 0:
        g = g / np.sqrt(1.0 + (freqs / lp) ** (2 * order))
    return g


def _fft_filter(x: Any, sr: int, *, hp: float | None = None, lp: float | None = None,
                order: int = 2) -> Any:
    """Zero-phase Butterworth-magnitude filter along axis 0 (for stationary noise/tones)."""
    np = _np()
    nyq_cap = 0.45 * sr
    if lp is not None:
        lp = min(lp, nyq_cap)
    if hp is not None:
        hp = min(hp, nyq_cap * 0.9)
    n = x.shape[0]
    nfft = 1 << max(1, (2 * n - 1).bit_length())
    spec = np.fft.rfft(x, n=nfft, axis=0)
    freqs = np.fft.rfftfreq(nfft, 1.0 / sr)
    gain = _butter_gain(freqs, hp=hp, lp=lp, order=order)
    if spec.ndim == 2:
        gain = gain[:, None]
    return np.fft.irfft(spec * gain, n=nfft, axis=0)[:n]


def _phase_from_freq(freq: Any, sr: int) -> Any:
    np = _np()
    phase = 2.0 * math.pi * np.cumsum(freq) / sr
    return phase - phase[0]


def _bl_square(t: Any, f: float, sr: int) -> Any:
    """Band-limited square wave (odd harmonics below 0.45·sr)."""
    np = _np()
    out = np.zeros_like(t)
    k = 1
    while k * f < 0.45 * sr:
        out += np.sin(2.0 * math.pi * k * f * t) / k
        k += 2
    return out * (4.0 / math.pi)


def _bl_triangle(phase: Any, freq: Any, sr: int) -> Any:
    """Band-limited triangle from a phase track (harmonics 1, 3, 5, 7 below Nyquist)."""
    np = _np()
    out = np.zeros_like(phase)
    sign = 1.0
    for k in (1, 3, 5, 7):
        mask = (k * freq < 0.45 * sr).astype(np.float64)
        out += sign * mask * np.sin(k * phase) / (k * k)
        sign = -sign
    return out * (8.0 / (math.pi ** 2))


def _soft_clip(x: Any, drive: float) -> Any:
    np = _np()
    if drive <= 1e-6:
        return x
    return np.tanh(drive * x) / math.tanh(drive)


def _stft_mask_filter(noise: Any, sr: int, mask_fn: Any, *, n_fft: int = 2048) -> Any:
    """Time-varying filter of a stationary signal by weighted overlap-add of masked frames.

    `mask_fn(frame_times_sec, freqs_hz)` returns a `(frames, bins)` gain matrix.
    """
    np = _np()
    hop = n_fft // 4
    n = noise.shape[0]
    pad = n_fft
    xp = np.concatenate([np.zeros(pad), noise, np.zeros(pad + n_fft)])
    n_frames = 1 + (len(xp) - n_fft) // hop
    win = np.hanning(n_fft + 1)[:-1]
    idx = np.arange(n_fft)[None, :] + hop * np.arange(n_frames)[:, None]
    frames = xp[idx] * win
    spec = np.fft.rfft(frames, axis=1)
    freqs = np.fft.rfftfreq(n_fft, 1.0 / sr)
    times = (np.arange(n_frames) * hop + n_fft / 2 - pad) / sr
    spec *= mask_fn(times, freqs)
    out_frames = np.fft.irfft(spec, n=n_fft, axis=1) * win
    y = np.zeros(len(xp))
    norm = np.zeros(len(xp))
    np.add.at(y, idx.ravel(), out_frames.ravel())
    np.add.at(norm, idx.ravel(), np.broadcast_to(win * win, out_frames.shape).ravel())
    y = y / np.maximum(norm, 1e-8)
    return y[pad:pad + n]


def _finalize(x: Any, sr: int, *, dc_hz: float, fade_in_ms: float, fade_out_ms: float) -> Any:
    """DC-block, raised-cosine fade in/out and normalize the peak to -1 dBFS. Returns (n, 2)."""
    np = _np()
    x = np.asarray(x, dtype=np.float64)
    if x.ndim == 1:
        x = np.stack([x, x], axis=1)
    if x.shape[0] < 16:
        raise RuntimeError("synthesis produced too few samples")
    if not np.all(np.isfinite(x)):
        raise RuntimeError("synthesis produced non-finite samples")
    x = _dc_block(x, sr, dc_hz)
    n = x.shape[0]
    fi = min(n // 4, max(1, int(round(sr * fade_in_ms / 1000.0))))
    fo = min(n // 2, max(1, int(round(sr * fade_out_ms / 1000.0))))
    x[:fi] *= (0.5 - 0.5 * np.cos(math.pi * np.arange(fi) / fi))[:, None]
    x[n - fo:] *= (0.5 + 0.5 * np.cos(math.pi * (np.arange(fo) + 1) / fo))[:, None]
    peak = float(np.max(np.abs(x)))
    if peak < 1e-9:
        raise RuntimeError("synthesis produced silence")
    return x * (10.0 ** (TARGET_PEAK_DBFS / 20.0) / peak)


def _hz_to_midi_float(hz: float) -> float:
    return 69.0 + 12.0 * math.log2(max(1e-6, float(hz)) / 440.0)


def _build_riff_smpl_chunk(sr: int, midi_unity_note: float) -> tuple[bytes, int]:
    """Build a standard 68-byte RIFF `smpl` chunk (0 loops) storing `dwMIDIUnityNote`."""
    clamped = max(0.0, min(127.0, float(midi_unity_note)))
    nearest = round(clamped)
    if abs(clamped - nearest) < 1e-4:
        midi_int = int(nearest)
        pitch_frac = 0
    else:
        midi_int = int(math.floor(clamped))
        pitch_frac = int(round((clamped - midi_int) * (1 << 32))) & 0xFFFFFFFF
    sample_period_ns = max(1, int(round(1_000_000_000.0 / float(sr))))
    # 8-byte RIFF chunk header + 36-byte fixed smpl fields + 24-byte zero cbSamplerData = 68 bytes.
    payload = struct.pack(
        "<9I",
        0,                  # dwManufacturer
        0,                  # dwProduct
        sample_period_ns,   # dwSamplePeriod (ns)
        midi_int,           # dwMIDIUnityNote (0..127)
        pitch_frac,         # dwMIDIPitchFraction
        0,                  # dwSMPTEFormat
        0,                  # dwSMPTEOffset
        0,                  # cSampleLoops (0 = one-shot, never auto-looped by FL Sampler)
        24,                 # cbSamplerData
    ) + (b"\x00" * 24)
    return b"smpl" + struct.pack("<I", len(payload)) + payload, midi_int


def _append_riff_smpl_chunk(wav_path: Path, sr: int, midi_unity_note: float) -> int:
    """Append a 68-byte RIFF `smpl` chunk to a WAV file in place and update its RIFF header size."""
    raw = wav_path.read_bytes()
    if len(raw) < 12 or raw[:4] != b"RIFF" or raw[8:12] != b"WAVE":
        raise ValueError(f"Expected RIFF/WAVE data in {wav_path}")
    chunk, midi_int = _build_riff_smpl_chunk(sr, midi_unity_note)
    pad = b"\x00" if (len(raw) & 1) else b""
    new_raw = raw[:4] + struct.pack("<I", len(raw) + len(pad) + len(chunk) - 8) + raw[8:] + pad + chunk
    wav_path.write_bytes(new_raw)
    return midi_int


def _write_wav(
    path: Path,
    data: Any,
    sr: int,
    overwrite: bool,
    *,
    midi_unity_note: float | None = None,
) -> tuple[str, int, int | None]:
    """Write `data` (n, channels) atomically. Returns `(subtype, bit_depth, midi_unity_note_int)`."""
    np = _np()
    fd, name = tempfile.mkstemp(dir=path.parent, prefix=f".{path.stem}.", suffix=".tmp.wav")
    tmp = Path(name)
    midi_int: int | None = None
    try:
        os.close(fd)
        try:
            import soundfile as sf
        except (ImportError, OSError):
            sf = None
        if sf is not None:
            sf.write(str(tmp), data.astype(np.float64), sr, subtype="PCM_24", format="WAV")
            subtype, bits = "PCM_24", 24
        else:
            pcm = np.round(np.clip(data, -1.0, 1.0) * 32767.0).astype("<i2")
            with wave.open(str(tmp), "wb") as wf:
                wf.setnchannels(int(data.shape[1]))
                wf.setsampwidth(2)
                wf.setframerate(sr)
                wf.writeframes(pcm.tobytes())
            subtype, bits = "PCM_16", 16
        if midi_unity_note is not None:
            midi_int = _append_riff_smpl_chunk(tmp, sr, midi_unity_note)
        if overwrite:
            os.replace(tmp, path)
        elif os.name == "nt":
            os.rename(tmp, path)  # Windows rename fails if the destination exists.
        else:
            # POSIX rename replaces the destination. Linking publishes the complete
            # file exclusively, or fails safely on filesystems without hard links.
            os.link(tmp, path)
    finally:
        if tmp.exists():
            try:
                tmp.unlink()
            except OSError:  # pragma: no cover - best effort cleanup
                log.warning("could not remove temp file %s", tmp)
    return subtype, bits, midi_int


def _db(v: float) -> float:
    return round(20.0 * math.log10(v), 2) if v > 1e-12 else -240.0


def _render(kind: str, path: Path, x: Any, sr: int, overwrite: bool, *, dc_hz: float,
            fade_in_ms: float, fade_out_ms: float, extra: dict[str, Any] | None = None,
            midi_unity_note: float | None = None,
            ) -> dict[str, Any]:
    np = _np()
    data = _finalize(x, sr, dc_hz=dc_hz, fade_in_ms=fade_in_ms, fade_out_ms=fade_out_ms)
    subtype, bits, midi_int = _write_wav(path, data, sr, overwrite, midi_unity_note=midi_unity_note)
    peak = float(np.max(np.abs(data)))
    rms = float(np.sqrt(np.mean(data * data)))
    result: dict[str, Any] = {
        "ok": True,
        "kind": kind,
        "path": str(path),
        "sample_rate": sr,
        "channels": int(data.shape[1]),
        "bit_depth": bits,
        "subtype": subtype,
        "frames": int(data.shape[0]),
        "duration_sec": round(data.shape[0] / sr, 4),
        "peak_dbfs": _db(peak),
        "rms_dbfs": _db(rms),
        "fundamental_hz": None,
    }
    if midi_int is not None:
        result["midi_unity_note"] = midi_int
    if extra:
        result.update(extra)
    return result


def _time_axis(duration: float, sr: int) -> Any:
    np = _np()
    if not math.isfinite(duration) or duration <= 0.0:
        raise ValueError(f"duration must be a positive finite number of seconds, got {duration!r}")
    n = max(16, int(round(duration * sr)))
    if n > MAX_FRAMES:
        raise ValueError(
            f"render would need {n} frames; keep duration × sample_rate ≤ {MAX_FRAMES} "
            f"({MAX_DURATION_SEC:g} s at {MAX_SAMPLE_RATE} Hz)"
        )
    return np.arange(n, dtype=np.float64) / sr


# ---------------------------------------------------------------------------
# Generators
# ---------------------------------------------------------------------------


def synthesize_808(
    output_path: str | os.PathLike[str],
    *,
    root_note: str | int | float = "C2",
    duration_sec: float = 1.2,
    punch: float = 0.7,
    grit: float = 0.35,
    glide_semitones: float = 0.0,
    decay_ms: float = 800.0,
    sample_rate: int = 44100,
    overwrite: bool = False,
) -> dict[str, Any]:
    """Render a tuned 808 bass one-shot.

    A +24…+36 semitone pitch drop (gone in about 25–45 ms, deeper with more
    `punch`) lands on a sine/triangle body at exactly `root_note`, which can then
    glide smoothly by `glide_semitones`. `grit` (0–1) blends in `tanh` saturation
    so the 808 reads on small speakers while the sub stays clean. `decay_ms` is
    the time for the body to fall 40 dB. A 25 Hz DC blocker and click-free fades
    finish it.
    """
    np = _np()
    sr = _sample_rate(sample_rate)
    f0 = note_to_hz(root_note)
    if f0 < 16.0 or f0 > 500.0:
        raise ValueError(f"808 root_note must be between 16 and 500 Hz, got {f0:.2f} Hz")
    duration = _num("duration_sec", duration_sec, 0.1, 10.0)
    punch = _unit("punch", punch)
    grit = _unit("grit", grit)
    glide = _num("glide_semitones", glide_semitones, -24.0, 24.0)
    decay_s = _num("decay_ms", decay_ms, 30.0, 20000.0) / 1000.0
    path = _prepare_output(output_path, overwrite)

    t = _time_axis(duration, sr)
    drop_st = 24.0 + 12.0 * punch
    drop_tau = 0.007 + 0.004 * (1.0 - punch)
    semis = drop_st * np.exp(-t / drop_tau)
    if glide:
        g0 = min(0.12, 0.3 * duration)
        g1 = max(g0 + 0.05, 0.7 * duration)
        s = np.clip((t - g0) / (g1 - g0), 0.0, 1.0)
        semis = semis + glide * s * s * (3.0 - 2.0 * s)
    freq = f0 * 2.0 ** (semis / 12.0)
    phase = _phase_from_freq(freq, sr)
    body = 0.82 * np.sin(phase) + 0.18 * _bl_triangle(phase, freq, sr)

    amp = np.exp(-t * math.log(100.0) / decay_s)
    x = body * amp
    rng = np.random.default_rng(808)
    click = _fft_filter(rng.standard_normal(len(t)), sr, hp=900.0, lp=7000.0)
    click /= max(1e-9, float(np.max(np.abs(click[: int(0.01 * sr) + 1]))))
    x = x + 0.10 * punch * click * np.exp(-t / 0.0015)
    if grit > 0:
        mix = 0.85 * grit
        x = (1.0 - mix) * x + mix * _soft_clip(x, 1.0 + 7.0 * grit)

    return _render(
        "808", path, x, sr, overwrite, dc_hz=25.0, fade_in_ms=0.5,
        fade_out_ms=min(30.0, 100.0 * duration),
        midi_unity_note=_hz_to_midi_float(f0),
        extra={
            "fundamental_hz": round(f0, 3),
            "end_hz": round(f0 * 2.0 ** (glide / 12.0), 3),
            "root_note": root_note,
            "glide_semitones": glide,
        },
    )


def synthesize_kick(
    output_path: str | os.PathLike[str],
    *,
    pitch_hz: float = 52.0,
    punch: float = 0.8,
    duration_sec: float = 0.35,
    style: str = "trap",
    sample_rate: int = 44100,
    overwrite: bool = False,
) -> dict[str, Any]:
    """Render a kick: crisp click transient + fast pitch sweep down to `pitch_hz` + body.

    `style` is one of trap (long round body), house (tight, punchy), dnb (short,
    clicky) or boom_bap (dusty, saturated, soft click).
    """
    np = _np()
    sr = _sample_rate(sample_rate)
    pitch = _num("pitch_hz", pitch_hz, 25.0, 200.0)
    punch = _unit("punch", punch)
    duration = _num("duration_sec", duration_sec, 0.05, 3.0)
    style = _choice("style", style, KICK_STYLES)
    preset = _KICK_PRESETS[style]
    path = _prepare_output(output_path, overwrite)

    t = _time_axis(duration, sr)
    start = pitch * (1.0 + (preset["sweep_mult"] - 1.0) * (0.4 + 0.6 * punch))
    freq = pitch + (start - pitch) * np.exp(-t / preset["sweep_tau"])
    body = np.sin(_phase_from_freq(freq, sr))
    body_tau = preset["body_frac"] * duration
    amp = np.exp(-t / body_tau) * (1.0 - np.exp(-t / 0.0004))
    x = _soft_clip(body * amp, preset["drive"])

    rng = np.random.default_rng(0xC1C)
    click = _fft_filter(rng.standard_normal(len(t)), sr, hp=1500.0, lp=preset["click_lp"])
    click /= max(1e-9, float(np.max(np.abs(click))))
    x = x + preset["click"] * (0.35 + 0.65 * punch) * 0.5 * click * np.exp(-t / 0.0018)

    return _render(
        "kick", path, x, sr, overwrite, dc_hz=15.0, fade_in_ms=0.3,
        fade_out_ms=min(15.0, 100.0 * duration),
        extra={"fundamental_hz": round(pitch, 3), "style": style, "start_hz": round(start, 2)},
    )


def synthesize_snare(
    output_path: str | os.PathLike[str],
    *,
    tone_hz: float = 190.0,
    snap: float = 0.75,
    duration_sec: float = 0.25,
    style: str = "trap",
    sample_rate: int = 44100,
    overwrite: bool = False,
) -> dict[str, Any]:
    """Render a snare: pitched drum shell + band-passed noise burst + transient snap.

    `tone_hz` tunes the shell's first mode, `snap` (0–1) scales the crack and the
    noise. `style`: trap (crisp), house (wide), dnb (tight, bright), boom_bap (dark).
    """
    np = _np()
    sr = _sample_rate(sample_rate)
    tone = _num("tone_hz", tone_hz, 80.0, 600.0)
    snap = _unit("snap", snap)
    duration = _num("duration_sec", duration_sec, 0.05, 3.0)
    style = _choice("style", style, SNARE_STYLES)
    preset = _SNARE_PRESETS[style]
    path = _prepare_output(output_path, overwrite)

    t = _time_axis(duration, sr)
    n = len(t)
    scale = min(3.0, duration / 0.25)
    drop = 2.0 ** (preset["drop_st"] * np.exp(-t / 0.012) / 12.0)
    shell = np.zeros(n)
    for ratio, level in ((1.0, 1.0), (1.59, 0.5), (2.14, 0.25)):
        shell += level * np.sin(_phase_from_freq(tone * ratio * drop, sr))
    shell *= np.exp(-t / (preset["shell_tau"] * scale))

    rng = np.random.default_rng(0x5A4E)
    lo, hi = preset["band"]
    common = rng.standard_normal(n)
    noise = np.stack([common + 0.45 * rng.standard_normal(n),
                      common + 0.45 * rng.standard_normal(n)], axis=1)
    noise = _fft_filter(noise, sr, hp=lo, lp=hi, order=2)
    noise /= max(1e-9, float(np.max(np.abs(noise))))
    noise_env = np.exp(-t / (preset["noise_tau"] * scale)) * (1.0 - np.exp(-t / 0.0006))
    crack = _fft_filter(rng.standard_normal(n), sr, hp=3000.0, lp=9000.0)
    crack /= max(1e-9, float(np.max(np.abs(crack))))

    mono = preset["shell_mix"] * shell / 1.75 + (0.3 + 0.7 * snap) * 0.6 * crack * np.exp(-t / 0.0012)
    noise_level = preset["noise_mix"] * (0.6 + 0.4 * snap)
    x = mono[:, None] + noise_level * noise * noise_env[:, None]
    x = _soft_clip(x, 3.0)

    return _render(
        "snare", path, x, sr, overwrite, dc_hz=20.0, fade_in_ms=0.3,
        fade_out_ms=min(20.0, 100.0 * duration),
        extra={"fundamental_hz": round(tone, 3), "style": style},
    )


def synthesize_hihat(
    output_path: str | os.PathLike[str],
    *,
    open_hat: bool = False,
    brightness: float = 0.7,
    duration_sec: float | None = None,
    sample_rate: int = 44100,
    overwrite: bool = False,
) -> dict[str, Any]:
    """Render a closed or open hi-hat from a metallic 6-oscillator cluster + high-passed noise.

    `brightness` (0–1) raises the oscillators and the high-pass. `duration_sec`
    defaults to 0.15 s (closed) or 0.8 s (open). Closed hats decay in about 60 ms
    (-15 dB), open hats ring for 200 ms or more.
    """
    np = _np()
    sr = _sample_rate(sample_rate)
    if not isinstance(open_hat, bool):
        raise ValueError(f"open_hat must be true or false, got {open_hat!r}")
    brightness = _unit("brightness", brightness)
    if duration_sec is None:
        duration = 0.8 if open_hat else 0.15
    else:
        duration = _num("duration_sec", duration_sec, 0.03, 5.0)
    path = _prepare_output(output_path, overwrite)

    t = _time_axis(duration, sr)
    n = len(t)
    shift = 1.0 + 0.6 * brightness
    metal = np.zeros(n)
    for f in _HAT_OSC_HZ:
        metal += _bl_square(t, f * shift, sr)
    hp = 5000.0 + 3000.0 * brightness
    metal = _fft_filter(metal, sr, hp=hp, order=4)
    metal /= max(1e-9, float(np.max(np.abs(metal))))

    rng = np.random.default_rng(0x4A7 + int(open_hat))
    common = rng.standard_normal(n)
    noise = np.stack([common + 0.6 * rng.standard_normal(n),
                      common + 0.6 * rng.standard_normal(n)], axis=1)
    noise = _fft_filter(noise, sr, hp=hp + 1000.0, lp=17000.0, order=4)
    noise /= max(1e-9, float(np.max(np.abs(noise))))

    tau = max(0.12, 0.3 * duration) if open_hat else min(0.035, 0.25 * duration)
    env = np.exp(-t / tau) * (1.0 - np.exp(-t / 0.0003))
    x = _soft_clip((0.55 * metal[:, None] + 0.45 * noise) * env[:, None], 1.8)

    return _render(
        "open_hat" if open_hat else "hihat", path, x, sr, overwrite, dc_hz=30.0,
        fade_in_ms=0.2, fade_out_ms=min(25.0 if open_hat else 8.0, 100.0 * duration),
        extra={"open_hat": open_hat, "brightness": brightness, "decay_tau_sec": round(tau, 4)},
    )


def synthesize_clap(
    output_path: str | os.PathLike[str],
    *,
    duration_sec: float = 0.28,
    spread_ms: float = 11.0,
    brightness: float = 0.7,
    sample_rate: int = 44100,
    overwrite: bool = False,
) -> dict[str, Any]:
    """Render a layered studio handclap: staggered multi-tap noise bursts + stereo room tail."""
    np = _np()
    sr = _sample_rate(sample_rate)
    duration = _num("duration_sec", duration_sec, 0.06, 3.0)
    spread_s = _num("spread_ms", spread_ms, 2.0, 35.0) / 1000.0
    brightness = _unit("brightness", brightness)
    path = _prepare_output(output_path, overwrite)

    t = _time_axis(duration, sr)
    n = len(t)
    rng = np.random.default_rng(0xC1A9)
    lo = 700.0 + 450.0 * brightness
    hi = min(0.44 * sr, 4200.0 + 5000.0 * brightness)

    common = rng.standard_normal(n)
    noise = np.stack([
        common + 0.55 * rng.standard_normal(n),
        common + 0.55 * rng.standard_normal(n),
    ], axis=1)
    band = _fft_filter(noise, sr, hp=lo, lp=hi, order=2)
    band /= max(1e-9, float(np.max(np.abs(band))))

    # Four micro-staggered hand strikes followed by diffuse stereo tail.
    env = np.zeros(n, dtype=np.float64)
    for k, amp in ((0, 0.72), (1, 0.80), (2, 0.90), (3, 1.00)):
        t_off = k * spread_s
        dt = np.maximum(0.0, t - t_off)
        active = (t >= t_off).astype(np.float64)
        tau = 0.0065 if k < 3 else max(0.035, 0.22 * duration)
        env += amp * active * np.exp(-dt / tau) * (1.0 - np.exp(-dt / 0.0004))

    body = _fft_filter(rng.standard_normal(n), sr, hp=900.0, lp=2200.0, order=2)
    body /= max(1e-9, float(np.max(np.abs(body))))
    body_env = np.exp(-np.maximum(0.0, t - 2.5 * spread_s) / 0.022) * (t >= 2.5 * spread_s)

    x = _soft_clip(band * env[:, None] + 0.22 * body[:, None] * body_env[:, None], 2.4)
    return _render(
        "clap", path, x, sr, overwrite, dc_hz=30.0, fade_in_ms=0.2,
        fade_out_ms=min(25.0, 100.0 * duration),
        extra={"spread_ms": round(spread_s * 1000.0, 2), "brightness": brightness},
    )


def synthesize_crash(
    output_path: str | os.PathLike[str],
    *,
    duration_sec: float = 2.2,
    brightness: float = 0.75,
    shimmer: float = 0.6,
    sample_rate: int = 44100,
    overwrite: bool = False,
) -> dict[str, Any]:
    """Render a wide stereo crash cymbal: inharmonic metallic partials + shimmering noise tail."""
    np = _np()
    sr = _sample_rate(sample_rate)
    duration = _num("duration_sec", duration_sec, 0.25, 10.0)
    brightness = _unit("brightness", brightness)
    shimmer = _unit("shimmer", shimmer)
    path = _prepare_output(output_path, overwrite)

    t = _time_axis(duration, sr)
    n = len(t)
    shift = 0.88 + 0.52 * brightness
    partials = (212.7, 317.4, 389.1, 533.8, 611.2, 829.5, 1173.4, 1618.0)
    metal_l = np.zeros(n)
    metal_r = np.zeros(n)
    for idx, f in enumerate(partials):
        f_l = f * shift * (1.0 + 0.004 * (idx % 3 - 1))
        f_r = f * shift * (1.0 - 0.004 * (idx % 3 - 1))
        metal_l += _bl_square(t, f_l, sr)
        metal_r += _bl_square(t, f_r, sr)
    hp = 2400.0 + 2600.0 * brightness
    metal = _fft_filter(np.stack([metal_l, metal_r], axis=1), sr, hp=hp, lp=min(0.45 * sr, 17000.0), order=3)
    metal /= max(1e-9, float(np.max(np.abs(metal))))

    rng = np.random.default_rng(0xC8A5)
    common = rng.standard_normal(n)
    noise = np.stack([
        common + 0.85 * rng.standard_normal(n),
        common + 0.85 * rng.standard_normal(n),
    ], axis=1)
    noise = _fft_filter(noise, sr, hp=hp * 0.85, lp=min(0.45 * sr, 16500.0), order=3)
    noise /= max(1e-9, float(np.max(np.abs(noise))))

    tau_fast = 0.06
    tau_tail = max(0.25, 0.34 * duration)
    env = (0.45 * np.exp(-t / tau_fast) + 0.75 * np.exp(-t / tau_tail)) * (1.0 - np.exp(-t / 0.001))
    lfo = 1.0 + 0.14 * shimmer * np.sin(2.0 * math.pi * 5.2 * t)
    x = (0.42 * metal + 0.58 * noise) * (env * lfo)[:, None]
    return _render(
        "crash", path, x, sr, overwrite, dc_hz=30.0, fade_in_ms=0.5,
        fade_out_ms=min(80.0, 50.0 * duration),
        extra={"brightness": brightness, "shimmer": shimmer},
    )


def synthesize_riser(
    output_path: str | os.PathLike[str],
    *,
    duration_bars: float = 4.0,
    bpm: float = 128.0,
    style: str = "noise_sweep",
    root_note: str | int | float | None = None,
    sample_rate: int = 44100,
    overwrite: bool = False,
) -> dict[str, Any]:
    """Render a riser lasting exactly `duration_bars` bars of 4/4 at `bpm`.

    * `noise_sweep`: stereo noise through a resonant band-pass sweeping 250 Hz → 9 kHz.
    * `pitch_up`: detuned saw stack rising two octaves (`root_hz → 4*root_hz`, default A2 → A4).
    * `sub_swell`: sub sine swelling up an octave (`root_hz → 2*root_hz`, default E1 → E2).
    """
    np = _np()
    sr = _sample_rate(sample_rate)
    bars = _num("duration_bars", duration_bars, 0.25, 64.0)
    tempo = _num("bpm", bpm, 40.0, 300.0)
    style = _choice("style", style, RISER_STYLES)
    duration = bars * 4.0 * 60.0 / tempo
    if duration > MAX_DURATION_SEC:
        raise ValueError(
            f"riser would last {duration:.1f} s; keep duration_bars × 240 / bpm ≤ {MAX_DURATION_SEC:g} s"
        )
    root_hz: float | None = None
    if root_note is not None:
        root_hz = note_to_hz(root_note)
        if style == "sub_swell" and (root_hz < 16.0 or root_hz > 500.0):
            raise ValueError(f"sub_swell root_note must be between 16 and 500 Hz, got {root_hz:.2f} Hz")
        if style == "pitch_up" and (root_hz < 20.0 or root_hz > 2500.0):
            raise ValueError(f"pitch_up root_note must be between 20 and 2500 Hz, got {root_hz:.2f} Hz")
    path = _prepare_output(output_path, overwrite)

    t = _time_axis(duration, sr)
    n = len(t)
    p = t / duration
    rng = np.random.default_rng(0x815E)
    start_hz: float
    end_hz: float
    fundamental: float | None = None

    if style == "noise_sweep":
        f_lo = 250.0 if root_hz is None else max(80.0, min(1200.0, root_hz * 2.0))
        f_hi = min(9000.0, 0.4 * sr)
        start_hz, end_hz = f_lo, f_hi

        def mask(times: Any, freqs: Any) -> Any:
            q = np.clip(times / duration, 0.0, 1.0)[:, None]
            fc = f_lo * (f_hi / f_lo) ** (q ** 1.15)
            lowpass = 1.0 / np.sqrt(1.0 + (freqs[None, :] / fc) ** 4)
            octaves = np.log2(np.maximum(freqs[None, :], 1.0) / fc)
            peak = 1.6 * np.exp(-0.5 * (octaves / 0.35) ** 2)
            return 0.35 * lowpass + peak

        chans = []
        common = rng.standard_normal(n)
        for _ in range(2):
            chans.append(_stft_mask_filter(common + 0.8 * rng.standard_normal(n), sr, mask))
        x = np.stack(chans, axis=1) * (p ** 1.6)[:, None]
    elif style == "pitch_up":
        start_hz = 110.0 if root_hz is None else root_hz
        end_hz = start_hz * 4.0
        fundamental = start_hz
        # Anchor initial 12% dead-on root_hz so key lock starts within +-1 Hz before sweeping +2 octaves.
        curve = np.maximum(0.0, (p - 0.12) / 0.88) ** 1.8
        fc = np.minimum(0.44 * sr, max(600.0, start_hz * 4.0) * (18.0 ** curve))
        x = np.zeros((n, 2))
        for cents, pan, weight in ((-9.0, 0.15, 0.48), (0.0, 0.5, 1.0), (9.0, 0.85, 0.48)):
            freq = start_hz * (2.0 ** (2.0 * curve + cents / 1200.0))
            phase = _phase_from_freq(freq, sr)
            voice = np.zeros(n)
            for k in range(1, 25):
                fk = k * freq
                gain = (fk < 0.45 * sr) / np.sqrt(1.0 + (fk / fc) ** 4) / k
                voice += gain * np.sin(k * phase)
            x[:, 0] += weight * math.cos(pan * math.pi / 2) * voice
            x[:, 1] += weight * math.sin(pan * math.pi / 2) * voice
        hiss = _fft_filter(rng.standard_normal((n, 2)), sr, hp=4000.0)
        hiss /= max(1e-9, float(np.max(np.abs(hiss))))
        x = x / max(1e-9, float(np.max(np.abs(x)))) + 0.22 * hiss * (p ** 2.2)[:, None]
        x = x * (0.12 + 0.88 * p ** 1.4)[:, None]
    else:  # sub_swell
        start_hz = note_to_hz("E1") if root_hz is None else root_hz
        end_hz = start_hz * 2.0
        fundamental = start_hz
        curve = np.maximum(0.0, (p - 0.12) / 0.88) ** 1.9
        freq = start_hz * (2.0 ** curve)
        phase = _phase_from_freq(freq, sr)
        sub = np.sin(phase) + 0.14 * np.sin(2.0 * phase)
        rumble = _fft_filter(rng.standard_normal((n, 2)), sr, hp=40.0, lp=400.0)
        rumble /= max(1e-9, float(np.max(np.abs(rumble))))
        x = _soft_clip(sub, 1.4)[:, None] + 0.15 * rumble * (p ** 1.8)[:, None]
        x = x * (0.15 + 0.85 * p ** 1.7)[:, None]

    smpl_hz = fundamental if fundamental is not None else root_hz
    return _render(
        "riser", path, x, sr, overwrite, dc_hz=20.0, fade_in_ms=10.0, fade_out_ms=6.0,
        midi_unity_note=_hz_to_midi_float(smpl_hz) if smpl_hz is not None else None,
        extra={
            "fundamental_hz": round(fundamental, 3) if fundamental else None,
            "root_note": root_note,
            "style": style,
            "bpm": tempo,
            "duration_bars": bars,
            "start_hz": round(start_hz, 2),
            "end_hz": round(end_hz, 2),
        },
    )


def synthesize_downlifter(
    output_path: str | os.PathLike[str],
    *,
    duration_bars: float = 2.0,
    bpm: float = 128.0,
    style: str = "noise_sweep",
    root_note: str | int | float | None = None,
    sample_rate: int = 44100,
    overwrite: bool = False,
) -> dict[str, Any]:
    """Render a transition downlifter lasting `duration_bars` bars of 4/4 at `bpm`.

    * `noise_sweep`: stereo noise sweeping downward 9 kHz → 200 Hz with smooth decay.
    * `pitch_down`: detuned saw stack falling two octaves (`4*root_hz → root_hz`).
    * `sub_drop`: sub sine falling one octave (`2*root_hz → root_hz`) with low tail.
    """
    np = _np()
    sr = _sample_rate(sample_rate)
    bars = _num("duration_bars", duration_bars, 0.25, 64.0)
    tempo = _num("bpm", bpm, 40.0, 300.0)
    style = _choice("style", style, DOWNLIFTER_STYLES)
    duration = bars * 4.0 * 60.0 / tempo
    if duration > MAX_DURATION_SEC:
        raise ValueError(
            f"downlifter would last {duration:.1f} s; keep duration_bars × 240 / bpm ≤ {MAX_DURATION_SEC:g} s"
        )
    root_hz: float | None = None
    if root_note is not None:
        root_hz = note_to_hz(root_note)
        if style == "sub_drop" and (root_hz < 16.0 or root_hz > 500.0):
            raise ValueError(f"sub_drop root_note must be between 16 and 500 Hz, got {root_hz:.2f} Hz")
        if style == "pitch_down" and (root_hz < 20.0 or root_hz > 2500.0):
            raise ValueError(f"pitch_down root_note must be between 20 and 2500 Hz, got {root_hz:.2f} Hz")
    path = _prepare_output(output_path, overwrite)

    t = _time_axis(duration, sr)
    n = len(t)
    p = t / duration
    rng = np.random.default_rng(0xD042)
    start_hz: float
    end_hz: float
    fundamental: float | None = None

    if style == "noise_sweep":
        f_hi = min(9000.0, 0.4 * sr)
        f_lo = 200.0
        start_hz, end_hz = f_hi, f_lo

        def mask(times: Any, freqs: Any) -> Any:
            q = np.clip(times / duration, 0.0, 1.0)[:, None]
            fc = f_hi * (f_lo / f_hi) ** (q ** 0.85)
            lowpass = 1.0 / np.sqrt(1.0 + (freqs[None, :] / fc) ** 4)
            octaves = np.log2(np.maximum(freqs[None, :], 1.0) / fc)
            peak = 1.4 * np.exp(-0.5 * (octaves / 0.4) ** 2)
            return 0.4 * lowpass + peak

        common = rng.standard_normal(n)
        chans = [_stft_mask_filter(common + 0.8 * rng.standard_normal(n), sr, mask) for _ in range(2)]
        x = np.stack(chans, axis=1) * np.exp(-2.6 * p)[:, None]
    elif style == "pitch_down":
        end_hz = 110.0 if root_hz is None else root_hz
        start_hz = end_hz * 4.0
        fundamental = end_hz
        # Settle smoothly onto exact root_hz by 80% so the tail locks dead-on pitch within +-15 cents.
        curve = np.maximum(0.0, (0.80 - p) / 0.80) ** 1.65
        fc = np.minimum(0.44 * sr, max(450.0, end_hz * 3.0) * (16.0 ** curve))
        x = np.zeros((n, 2))
        for cents, pan, weight in ((-9.0, 0.15, 0.5), (0.0, 0.5, 1.0), (9.0, 0.85, 0.5)):
            freq = end_hz * (2.0 ** (2.0 * curve + cents / 1200.0))
            phase = _phase_from_freq(freq, sr)
            voice = np.zeros(n)
            for k in range(1, 20):
                fk = k * freq
                gain = (fk < 0.45 * sr) / np.sqrt(1.0 + (fk / fc) ** 4) / k
                voice += gain * np.sin(k * phase)
            x[:, 0] += weight * math.cos(pan * math.pi / 2) * voice
            x[:, 1] += weight * math.sin(pan * math.pi / 2) * voice
        x = (x / max(1e-9, float(np.max(np.abs(x))))) * np.exp(-1.9 * p)[:, None]
    else:  # sub_drop
        end_hz = note_to_hz("E1") if root_hz is None else root_hz
        start_hz = end_hz * 2.0
        fundamental = end_hz
        # Settle smoothly onto exact root_hz by 80% so the sub tail locks within +-15 cents.
        curve = np.maximum(0.0, (0.80 - p) / 0.80) ** 1.8
        freq = end_hz * (2.0 ** curve)
        phase = _phase_from_freq(freq, sr)
        sub = np.sin(phase) + 0.14 * np.sin(2.0 * phase)
        mono_sub = _soft_clip(sub, 1.4) * np.exp(-1.8 * p)
        x = np.stack([mono_sub, mono_sub], axis=1)

    smpl_hz = fundamental if fundamental is not None else root_hz
    return _render(
        "downlifter", path, x, sr, overwrite, dc_hz=18.0, fade_in_ms=2.0,
        fade_out_ms=min(60.0, 50.0 * duration),
        midi_unity_note=_hz_to_midi_float(smpl_hz) if smpl_hz is not None else None,
        extra={
            "fundamental_hz": round(fundamental, 3) if fundamental else None,
            "root_note": root_note,
            "style": style,
            "bpm": tempo,
            "duration_bars": bars,
            "start_hz": round(start_hz, 2),
            "end_hz": round(end_hz, 2),
        },
    )


def synthesize_impact(
    output_path: str | os.PathLike[str],
    *,
    root_note: str | int | float = "C1",
    duration_sec: float = 2.5,
    sample_rate: int = 44100,
    overwrite: bool = False,
) -> dict[str, Any]:
    """Render a cinematic impact: sub boom dropping onto `root_note`, a crack and a diffuse tail."""
    np = _np()
    sr = _sample_rate(sample_rate)
    f0 = note_to_hz(root_note)
    if f0 < 16.0 or f0 > 200.0:
        raise ValueError(f"impact root_note must be between 16 and 200 Hz, got {f0:.2f} Hz")
    duration = _num("duration_sec", duration_sec, 0.3, 20.0)
    path = _prepare_output(output_path, overwrite)

    t = _time_axis(duration, sr)
    n = len(t)
    p = t / duration
    freq = f0 * (1.0 + 3.0 * np.exp(-t / 0.035)) * 2.0 ** (-1.5 * p / 12.0)
    boom = np.sin(_phase_from_freq(freq, sr))
    boom = _soft_clip(boom * np.exp(-t / (0.36 * duration)), 2.0)

    rng = np.random.default_rng(0x1A9AC7)
    crack = _fft_filter(rng.standard_normal((n, 2)), sr, hp=400.0, lp=6000.0)
    crack /= max(1e-9, float(np.max(np.abs(crack))))
    tail = _fft_filter(rng.standard_normal((n, 2)), sr, hp=80.0, lp=2500.0)
    tail /= max(1e-9, float(np.max(np.abs(tail))))
    tail_env = np.exp(-t / (0.3 * duration)) * (1.0 - np.exp(-t / 0.03))

    x = (boom[:, None]
         + 0.45 * crack * np.exp(-t / 0.02)[:, None]
         + 0.3 * tail * tail_env[:, None])

    return _render(
        "impact", path, x, sr, overwrite, dc_hz=12.0, fade_in_ms=0.5,
        fade_out_ms=min(60.0, 50.0 * duration),
        midi_unity_note=_hz_to_midi_float(f0) if root_note is not None else None,
        extra={"fundamental_hz": round(f0, 3), "root_note": root_note},
    )


def synthesize_pad_oneshot(
    output_path: str | os.PathLike[str],
    *,
    root_note: str | int | float = "F4",
    duration_sec: float = 2.4,
    brightness: float = 0.58,
    sample_rate: int = 44100,
    overwrite: bool = False,
) -> dict[str, Any]:
    """Render a key-tuned warm stereo chorus pad Sampler one-shot with RIFF `smpl` unity note."""
    np = _np()
    sr = _sample_rate(sample_rate)
    f0 = note_to_hz(root_note)
    if f0 < 50.0 or f0 > 4000.0:
        raise ValueError(f"pad root_note must be between 50 and 4000 Hz, got {f0:.2f} Hz")
    duration = _num("duration_sec", duration_sec, 0.25, 12.0)
    bright = _unit("brightness", brightness)
    path = _prepare_output(output_path, overwrite)

    t = _time_axis(duration, sr)
    n = len(t)
    nyq = 0.45 * sr
    left = np.zeros(n, dtype=np.float64)
    right = np.zeros(n, dtype=np.float64)
    lfo = 0.0020 * np.sin(2.0 * math.pi * 0.45 * t)
    for idx_v, (cents, pan_v, w, ph0) in enumerate((
        (-16.0, 0.12, 0.55, 0.2),
        (-6.0, 0.72, 0.65, 1.1),
        (0.0, 0.50, 0.55, 0.0),
        (6.0, 0.28, 0.65, 2.3),
        (16.0, 0.88, 0.55, 3.7),
    )):
        ratio = 2.0 ** (cents / 1200.0)
        sign = 1.0 if (idx_v % 2 == 0) else -1.0
        freq = f0 * ratio * (1.0 + sign * lfo)
        ph = _phase_from_freq(freq, sr) + ph0
        voice = 0.52 * np.sin(ph)
        for k in range(2, 10):
            if f0 * ratio * k >= nyq:
                break
            voice += (0.48 * bright / k) * np.sin(k * ph)
        left += w * math.cos(pan_v * math.pi / 2.0) * voice
        right += w * math.sin(pan_v * math.pi / 2.0) * voice

    stereo = _fft_filter(np.stack([left, right], axis=1), sr, hp=90.0, lp=min(nyq, 1400.0 + 2200.0 * bright), order=2)
    atk = 1.0 - np.exp(-t / 0.045)
    rel = np.exp(-np.maximum(0.0, t - 0.15 * duration) / max(0.35, 0.65 * duration))
    x = stereo * (atk * rel)[:, None]
    return _render(
        "pad", path, x, sr, overwrite, dc_hz=25.0, fade_in_ms=6.0,
        fade_out_ms=min(80.0, 80.0 * duration),
        midi_unity_note=_hz_to_midi_float(f0),
        extra={"fundamental_hz": round(f0, 3), "root_note": root_note, "brightness": bright},
    )


def synthesize_bell_oneshot(
    output_path: str | os.PathLike[str],
    *,
    root_note: str | int | float = "F5",
    duration_sec: float = 1.3,
    brightness: float = 0.68,
    sample_rate: int = 44100,
    overwrite: bool = False,
) -> dict[str, Any]:
    """Render a key-tuned stereo FM bell/pluck Sampler one-shot with RIFF `smpl` unity note."""
    np = _np()
    sr = _sample_rate(sample_rate)
    f0 = note_to_hz(root_note)
    if f0 < 80.0 or f0 > 6000.0:
        raise ValueError(f"bell root_note must be between 80 and 6000 Hz, got {f0:.2f} Hz")
    duration = _num("duration_sec", duration_sec, 0.15, 8.0)
    bright = _unit("brightness", brightness)
    path = _prepare_output(output_path, overwrite)

    t = _time_axis(duration, sr)
    nyq = 0.45 * sr
    ph = 2.0 * math.pi * f0 * t
    fm_env = (0.85 * bright) * np.exp(-t / 0.065)
    mod_ratio = 2.0 if f0 * 3.0 < nyq else 1.0
    carrier = np.sin(ph + fm_env * np.sin(mod_ratio * ph))
    overtone = (0.20 * bright * np.exp(-t / 0.11) * np.sin(2.0 * ph)) if (2.0 * f0 < nyq) else 0.0
    det = 2.0 ** (5.0 / 1200.0)
    shimmer_l = 0.16 * np.sin(ph * det + 0.3) * np.exp(-t / 0.24)
    shimmer_r = 0.16 * np.sin(ph / det + 1.1) * np.exp(-t / 0.24)
    env = (1.0 - np.exp(-t / 0.0025)) * np.exp(-t / max(0.18, 0.36 * duration))
    x = np.stack([(carrier + overtone + shimmer_l) * env, (carrier + overtone + shimmer_r) * env], axis=1)
    return _render(
        "bell", path, x, sr, overwrite, dc_hz=30.0, fade_in_ms=0.5,
        fade_out_ms=min(40.0, 80.0 * duration),
        midi_unity_note=_hz_to_midi_float(f0),
        extra={"fundamental_hz": round(f0, 3), "root_note": root_note, "brightness": bright},
    )


def synthesize_reese_oneshot(
    output_path: str | os.PathLike[str],
    *,
    root_note: str | int | float = "E1",
    duration_sec: float = 1.6,
    grit: float = 0.45,
    sample_rate: int = 44100,
    overwrite: bool = False,
) -> dict[str, Any]:
    """Render a DnB Reese/sub Sampler one-shot (mono <120 Hz sub + phased stereo mid saws + RIFF `smpl`)."""
    np = _np()
    sr = _sample_rate(sample_rate)
    f0 = note_to_hz(root_note)
    if f0 < 20.0 or f0 > 400.0:
        raise ValueError(f"reese root_note must be between 20 and 400 Hz, got {f0:.2f} Hz")
    duration = _num("duration_sec", duration_sec, 0.2, 10.0)
    grit_v = _unit("grit", grit)
    path = _prepare_output(output_path, overwrite)

    t = _time_axis(duration, sr)
    nyq = 0.45 * sr
    ph = 2.0 * math.pi * f0 * t
    sub = 0.70 * np.sin(ph)
    det = 2.0 ** (14.0 / 1200.0)
    lfo = 0.003 * np.sin(2.0 * math.pi * 0.85 * t)
    ph_a = _phase_from_freq(f0 * det * (1.0 + lfo), sr) + 0.4
    ph_b = _phase_from_freq(f0 / det * (1.0 - lfo), sr) + 1.9
    saw_a = np.zeros_like(t)
    saw_b = np.zeros_like(t)
    for k in range(1, 14):
        if f0 * det * k >= min(nyq, 2400.0):
            break
        saw_a += np.sin(k * ph_a) / k
        saw_b += np.sin(k * ph_b) / k
    mid_harm = _fft_filter(0.28 * (saw_a + saw_b), sr, hp=75.0, lp=min(nyq, 1800.0), order=2)
    side_harm = _fft_filter(0.26 * (saw_a - saw_b), sr, hp=220.0, lp=min(nyq, 2000.0), order=2)
    mono_core = _soft_clip(sub + mid_harm, 1.0 + 2.5 * grit_v)
    env = (1.0 - np.exp(-t / 0.004)) * np.exp(-t / max(0.45, 0.85 * duration))
    x = np.stack([(mono_core + 0.70 * side_harm) * env, (mono_core - 0.70 * side_harm) * env], axis=1)
    return _render(
        "reese", path, x, sr, overwrite, dc_hz=20.0, fade_in_ms=1.0,
        fade_out_ms=min(40.0, 80.0 * duration),
        midi_unity_note=_hz_to_midi_float(f0),
        extra={"fundamental_hz": round(f0, 3), "root_note": root_note, "grit": grit_v},
    )


def synthesize_log_drum(
    output_path: str | os.PathLike[str],
    *,
    root_note: str | int | float = "C2",
    note: str | int | float | None = None,
    pitch_hz: float | None = None,
    duration_sec: float = 0.55,
    knock: float = 0.75,
    warmth: float = 0.55,
    decay_ms: float = 340.0,
    sample_rate: int = 44100,
    overwrite: bool = False,
) -> dict[str, Any]:
    """Render an authentic Amapiano Log Drum one-shot: woody FM knock attack + warm sub decay.

    Tuned cleanly by `pitch_hz`, `note`, or `root_note` (default `"C2"` = 65.41 Hz).
    Combines a fast pitch-drop + hollow 2:1 / 3:1 FM wooden knock transient with a warm
    saturated sub fundamental and embeds a RIFF `smpl` unity note for chromatic FL Sampler use.
    """
    np = _np()
    sr = _sample_rate(sample_rate)
    if pitch_hz is not None:
        f0 = _num("pitch_hz", pitch_hz, 24.0, 500.0)
        eff_label: Any = f"{f0:.2f} Hz"
    else:
        chosen_note = note if note is not None else root_note
        f0 = note_to_hz(chosen_note)
        if f0 < 24.0 or f0 > 500.0:
            raise ValueError(f"log_drum note must be between 24 and 500 Hz, got {f0:.2f} Hz")
        eff_label = chosen_note
    duration = _num("duration_sec", duration_sec, 0.08, 6.0)
    knock = _unit("knock", knock)
    warmth = _unit("warmth", warmth)
    decay_s = _num("decay_ms", decay_ms, 25.0, 6000.0) / 1000.0
    path = _prepare_output(output_path, overwrite)

    t = _time_axis(duration, sr)
    n = len(t)
    # Fast hollow-log pitch knock (+14..+22 semitones collapsing in ~9 ms onto exact f0)
    drop_st = 12.0 + 10.0 * knock
    freq = f0 * (2.0 ** (drop_st * np.exp(-t / 0.0085) / 12.0))
    carrier_phase = _phase_from_freq(freq, sr)

    # Classic DX10-style woody FM modulation (2x + 3x harmonic modulators decaying quickly in ~26 ms)
    fm_idx_2 = (1.1 + 2.4 * knock) * np.exp(-t / 0.024)
    fm_idx_3 = (0.45 + 1.25 * knock) * np.exp(-t / 0.014)
    fm_wave = np.sin(
        carrier_phase
        + fm_idx_2 * np.sin(2.0 * carrier_phase)
        + fm_idx_3 * np.sin(3.0 * carrier_phase)
    )

    # Warm sub body reinforcing exact fundamental pitch
    sub_body = 0.78 * np.sin(carrier_phase) + 0.22 * _bl_triangle(carrier_phase, freq, sr)
    atk = 1.0 - np.exp(-t / 0.0007)
    amp_body = atk * np.exp(-t * math.log(40.0) / decay_s)
    amp_fm = atk * np.exp(-t / max(0.035, 0.35 * decay_s))

    x = (0.58 * sub_body * amp_body) + (0.55 * fm_wave * amp_fm)

    # Short woody mallet click transient (550-2800 Hz)
    rng = np.random.default_rng(0x106D)
    wood_click = _fft_filter(rng.standard_normal(n), sr, hp=550.0, lp=2800.0, order=2)
    wood_click /= max(1e-9, float(np.max(np.abs(wood_click[: int(0.015 * sr) + 1]))))
    x = x + (0.18 * knock) * wood_click * np.exp(-t / 0.0032)

    # Warm harmonic drive + low-pass polish to keep the knock woody rather than buzzy
    if warmth > 0.0:
        drive = 1.0 + 3.2 * warmth
        x = (1.0 - 0.55 * warmth) * x + (0.55 * warmth) * _soft_clip(x, drive)
    x = _fft_filter(x, sr, hp=22.0, lp=min(0.42 * sr, 1800.0 + 2600.0 * knock), order=2)

    return _render(
        "log_drum", path, x, sr, overwrite, dc_hz=20.0, fade_in_ms=0.4,
        fade_out_ms=min(25.0, 100.0 * duration),
        midi_unity_note=_hz_to_midi_float(f0),
        extra={
            "fundamental_hz": round(f0, 3),
            "root_note": eff_label,
            "knock": knock,
            "warmth": warmth,
            "decay_ms": round(decay_s * 1000.0, 1),
        },
    )


def synthesize_shaker(
    output_path: str | os.PathLike[str],
    *,
    duration_sec: float = 0.14,
    brightness: float = 0.75,
    tightness: float = 0.65,
    sample_rate: int = 44100,
    overwrite: bool = False,
) -> dict[str, Any]:
    """Render a crisp stereo brushed/beaded shaker one-shot (Amapiano / Afrobeats pocket)."""
    np = _np()
    sr = _sample_rate(sample_rate)
    duration = _num("duration_sec", duration_sec, 0.03, 2.0)
    brightness = _unit("brightness", brightness)
    tightness = _unit("tightness", tightness)
    path = _prepare_output(output_path, overwrite)

    t = _time_axis(duration, sr)
    n = len(t)
    rng = np.random.default_rng(0x54A4)
    common = rng.standard_normal(n)
    noise = np.stack([
        common + 0.75 * rng.standard_normal(n),
        common + 0.75 * rng.standard_normal(n),
    ], axis=1)

    hp = 3600.0 + 2800.0 * brightness
    lp = min(0.45 * sr, 12500.0 + 3500.0 * brightness)
    band = _fft_filter(noise, sr, hp=hp, lp=lp, order=3)
    band /= max(1e-9, float(np.max(np.abs(band))))

    # Characteristic soft-attack bead swell + subtle double-grain micro-modulation
    atk_s = max(0.004, (0.022 - 0.015 * tightness) * min(1.5, duration / 0.14))
    dec_s = max(0.012, (0.048 - 0.024 * tightness) * (duration / 0.14))
    peak_t = min(0.35 * duration, atk_s * 1.4)
    rise = np.clip(t / max(peak_t, 1e-4), 0.0, 1.0) ** 1.4
    fall = np.exp(-np.maximum(0.0, t - peak_t) / dec_s)
    grains = 0.78 + 0.22 * np.sin(2.0 * math.pi * (42.0 + 35.0 * tightness) * t)
    env = rise * fall * grains
    x = band * env[:, None]

    return _render(
        "shaker", path, x, sr, overwrite, dc_hz=40.0, fade_in_ms=0.5,
        fade_out_ms=min(12.0, 100.0 * duration),
        extra={"brightness": brightness, "tightness": tightness},
    )


def synthesize_cowbell(
    output_path: str | os.PathLike[str],
    *,
    root_note: str | int | float | None = None,
    note: str | int | float | None = None,
    pitch_hz: float | None = None,
    duration_sec: float = 0.35,
    decay_ms: float = 220.0,
    grit: float = 0.45,
    sample_rate: int = 44100,
    overwrite: bool = False,
) -> dict[str, Any]:
    """Render a classic TR-808 / Memphis Phonk Cowbell: dual detuned 540/800 Hz square waves + metallic bandpass.

    Defaults to the iconic Roland TR-808 pair (`540.0 Hz` and `800.0 Hz`). Supplying `note`,
    `root_note`, or `pitch_hz` shifts both oscillators proportionally (preserving the classic
    `800/540` metallic interval) for chromatic Phonk cowbell melodies.
    """
    np = _np()
    sr = _sample_rate(sample_rate)
    if pitch_hz is not None:
        f1 = _num("pitch_hz", pitch_hz, 120.0, 4000.0)
        eff_label: Any = f"{f1:.2f} Hz"
    elif note is not None or root_note is not None:
        chosen = note if note is not None else root_note
        assert chosen is not None
        f1 = note_to_hz(chosen)
        if f1 < 120.0 or f1 > 4000.0:
            raise ValueError(f"cowbell note must be between 120 and 4000 Hz, got {f1:.2f} Hz")
        eff_label = chosen
    else:
        f1 = 540.0
        eff_label = "540 Hz (TR-808)"
    f2 = f1 * (800.0 / 540.0)

    duration = _num("duration_sec", duration_sec, 0.05, 4.0)
    decay_s = _num("decay_ms", decay_ms, 20.0, 4000.0) / 1000.0
    grit = _unit("grit", grit)
    path = _prepare_output(output_path, overwrite)

    t = _time_axis(duration, sr)
    # Dual detuned band-limited square oscillators (classic 808 cowbell 540 / 800 Hz ratio)
    sq_l = _bl_square(t, f1, sr) + 0.92 * _bl_square(t, f2, sr)
    sq_r = _bl_square(t, f1 * 1.0018, sr) + 0.92 * _bl_square(t, f2 * 0.9982, sr)
    raw = np.stack([sq_l, sq_r], axis=1)

    # Metallic resonant bandpass filter centered around the iconic 808 clang band
    bp_lo = max(160.0, min(0.38 * sr, f1 * 0.85))
    bp_hi = max(bp_lo + 400.0, min(0.44 * sr, f2 * 3.8))
    metallic = _fft_filter(raw, sr, hp=bp_lo, lp=bp_hi, order=3)
    # Accentuate upper-mid resonant clang around ~2.6 * f1
    res_lo = max(200.0, min(0.36 * sr, f1 * 2.1))
    res_hi = max(res_lo + 250.0, min(0.43 * sr, f1 * 3.5))
    clang = _fft_filter(raw, sr, hp=res_lo, lp=res_hi, order=2)
    bell = 0.65 * metallic + 0.55 * clang

    # Classic TR-808 dual-stage VCA envelope: sharp metallic strike + ringing body tail
    atk = 1.0 - np.exp(-t / 0.0005)
    env_fast = np.exp(-t / 0.015)
    env_tail = np.exp(-t * math.log(25.0) / decay_s)
    env = atk * (0.55 * env_fast + 0.60 * env_tail)
    x = bell * env[:, None]

    if grit > 0.0:
        x = _soft_clip(x, 1.0 + 4.5 * grit)

    return _render(
        "cowbell", path, x, sr, overwrite, dc_hz=35.0, fade_in_ms=0.2,
        fade_out_ms=min(18.0, 100.0 * duration),
        midi_unity_note=_hz_to_midi_float(f1),
        extra={
            "fundamental_hz": round(f1, 3),
            "osc_hz": [round(f1, 2), round(f2, 2)],
            "root_note": eff_label,
            "grit": grit,
            "decay_ms": round(decay_s * 1000.0, 1),
        },
    )


def synthesize_rimshot(
    output_path: str | os.PathLike[str],
    *,
    duration_sec: float = 0.14,
    brightness: float = 0.70,
    tone_hz: float = 1250.0,
    sample_rate: int = 44100,
    overwrite: bool = False,
) -> dict[str, Any]:
    """Render an authentic woody rimshot one-shot: crisp rim-click transient + resonant 900–1800 Hz shell body.

    Mono-tight and phase-clean for Amapiano, Afrobeats, UKG, and acoustic pocket percussion.
    """
    np = _np()
    sr = _sample_rate(sample_rate)
    duration = _num("duration_sec", duration_sec, 0.03, 2.0)
    brightness = _unit("brightness", brightness)
    tone = _num("tone_hz", tone_hz, 400.0, 3000.0)
    path = _prepare_output(output_path, overwrite)

    t = _time_axis(duration, sr)
    n = len(t)
    tau_scale = min(1.8, max(0.5, duration / 0.14))

    # Resonant wooden rim & shell modes centered cleanly in the 900-1800 Hz pocket
    f_rim = max(600.0, min(2600.0, tone * (0.86 + 0.28 * brightness)))
    f_rim2 = min(0.42 * sr, f_rim * 1.36)
    f_shell = max(180.0, f_rim * 0.34)
    rim_drop = 2.0 ** (2.5 * np.exp(-t / 0.004) / 12.0)

    rim_body = (
        1.00 * np.sin(_phase_from_freq(f_rim * rim_drop, sr)) * np.exp(-t / (0.015 * tau_scale))
        + 0.55 * np.sin(_phase_from_freq(f_rim2 * rim_drop, sr)) * np.exp(-t / (0.011 * tau_scale))
        + 0.35 * np.sin(_phase_from_freq(f_shell * rim_drop, sr)) * np.exp(-t / (0.019 * tau_scale))
    )

    # Crisp woody stick-on-rim click transient (1-4 ms)
    rng = np.random.default_rng(0x8135)
    click_lo = 1800.0 + 900.0 * brightness
    click_hi = min(0.44 * sr, 5200.0 + 3800.0 * brightness)
    click = _fft_filter(rng.standard_normal(n), sr, hp=click_lo, lp=click_hi, order=2)
    click /= max(1e-9, float(np.max(np.abs(click[: int(0.01 * sr) + 1]))))
    click_sig = (0.70 + 0.35 * brightness) * click * np.exp(-t / 0.0022)

    # Tight dry woody shell resonance air (no splashy wide snare tail)
    air = _fft_filter(
        rng.standard_normal(n),
        sr,
        hp=950.0,
        lp=min(0.43 * sr, 2400.0 + 2600.0 * brightness),
        order=2,
    )
    air /= max(1e-9, float(np.max(np.abs(air))))
    air_sig = 0.22 * air * np.exp(-t / (0.018 * tau_scale))

    atk = 1.0 - np.exp(-t / 0.00025)
    x = _soft_clip((0.62 * (rim_body / 1.9) + click_sig + air_sig) * atk, 2.2)

    return _render(
        "rimshot", path, x, sr, overwrite, dc_hz=45.0, fade_in_ms=0.2,
        fade_out_ms=min(10.0, 100.0 * duration),
        extra={"fundamental_hz": round(f_rim, 3), "brightness": brightness, "tone_hz": tone},
    )


_GENERATORS: dict[str, Any] = {
    "808": synthesize_808,
    "kick": synthesize_kick,
    "snare": synthesize_snare,
    "clap": synthesize_clap,
    "hihat": synthesize_hihat,
    "open_hat": synthesize_hihat,
    "crash": synthesize_crash,
    "riser": synthesize_riser,
    "downlifter": synthesize_downlifter,
    "impact": synthesize_impact,
    "log_drum": synthesize_log_drum,
    "shaker": synthesize_shaker,
    "cowbell": synthesize_cowbell,
    "rimshot": synthesize_rimshot,
}


def synthesize_one_shot(kind: str, output_path: str | os.PathLike[str], **kwargs: Any
                        ) -> dict[str, Any]:
    """Render one one-shot (`808`, `kick`, `snare`, `clap`, `hihat`, `open_hat`, `crash`, `riser`, `downlifter`, `impact`, `log_drum`, `shaker`, `cowbell`, `rimshot`).

    Keyword arguments go to the matching `synthesize_*` function.
    """
    key = str(kind).strip().lower().replace("-", "_").replace(" ", "_")
    key = _KIND_ALIASES.get(key, key)
    if key not in _GENERATORS:
        raise ValueError(f"kind must be one of {', '.join(KINDS)}; got {kind!r}")
    fn = _GENERATORS[key]
    allowed = set(inspect.signature(fn).parameters) - {"output_path"}
    if key == "open_hat":
        if "open_hat" in kwargs and kwargs["open_hat"] is not True:
            raise ValueError("kind='open_hat' cannot be combined with open_hat=False")
        kwargs = {**kwargs, "open_hat": True}
    unknown = sorted(set(kwargs) - allowed)
    if unknown:
        raise ValueError(
            f"unknown parameter(s) for {key}: {', '.join(unknown)}; "
            f"allowed: {', '.join(sorted(allowed))}"
        )
    return fn(output_path, **kwargs)
