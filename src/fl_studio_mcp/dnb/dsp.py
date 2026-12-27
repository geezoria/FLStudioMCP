"""Signal building blocks for the drum & bass sound engine. Pure numpy + scipy.

Everything here works on float arrays at `SR`. The central idea is the `Contour`: a loudness
map over time and frequency. A contour can be written by hand, assembled from vowel formants or
measured from a recording, and then drives either a bank of harmonics (`harmonics`, talking
basses, shouts) or a bank of noise bands (`noise`, snares, hats, impacts).
"""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

try:
    import numpy as np
    from scipy import fft, signal
except ImportError as exc:  # pragma: no cover - depends on the install
    raise RuntimeError(
        "The drum & bass engine needs numpy and scipy. Install with: pip install \"flmcp-studio[audio]\""
    ) from exc

SR = 44100
SILENCE_DB = -90.0


def db(value: float) -> float:
    """Decibels to a linear gain."""
    return 10.0 ** (value / 20.0)


def to_db(value: Any) -> Any:
    return 20.0 * np.log10(np.maximum(np.abs(value), 1e-9))


def samples(seconds: float) -> int:
    return max(1, round(seconds * SR))


def seconds_axis(length: float) -> Any:
    return np.arange(samples(length)) / SR


def curve(points: Sequence[tuple[float, float]], t: Any, *, log: bool = False) -> Any:
    """Breakpoints `(seconds, value)` sampled at `t`; `log` interpolates ratios (pitch, Hz)."""
    xs = np.array([p[0] for p in points], dtype=float)
    ys = np.array([p[1] for p in points], dtype=float)
    if log:
        return np.exp(np.interp(t, xs, np.log(np.maximum(ys, 1e-6))))
    return np.interp(t, xs, ys)


def phase_of(freq: Any) -> Any:
    """Phase (radians) of an oscillator whose frequency is given per sample."""
    return 2.0 * math.pi * (np.cumsum(freq) - freq[0]) / SR


def fade(x: Any, in_ms: float = 0.0, out_ms: float = 0.0) -> Any:
    """Raised-cosine fades, so no sample starts or ends with a click."""
    out = np.array(x, dtype=float)
    shape = (-1,) + (1,) * (out.ndim - 1)
    for ms, tail in ((in_ms, False), (out_ms, True)):
        n = min(len(out), round(ms * SR / 1000.0))
        if n <= 0:
            continue
        ramp = (0.5 - 0.5 * np.cos(np.pi * np.arange(n) / n)).reshape(shape)
        if tail:
            out[len(out) - n:] *= ramp[::-1]
        else:
            out[:n] *= ramp
    return out


def stereo(x: Any) -> Any:
    if x.ndim == 1:
        return np.stack([x, x], axis=1)
    if x.ndim == 2 and x.shape[1] == 1:
        return np.repeat(x, 2, axis=1)
    return x[:, :2] if x.ndim == 2 and x.shape[1] > 2 else x


def width(x: Any, amount: float) -> Any:
    """Scale the side signal (0 = mono, 1 = unchanged)."""
    mid = (x[:, 0] + x[:, 1]) * 0.5
    side = (x[:, 0] - x[:, 1]) * 0.5 * amount
    return np.stack([mid + side, mid - side], axis=1)


def spread(x: Any, amount: float, low_hz: float = 250.0) -> Any:
    """Add a side signal made of the middle one, smeared over a few milliseconds.

    What is added left is taken away right, so the mono sum doesn't change.
    """
    rng = np.random.default_rng(11)
    n = round(0.012 * SR)
    smear = rng.choice((-1.0, 1.0), n) * (rng.random(n) < 0.04) * np.exp(-np.arange(n) / (0.35 * n))
    smear /= math.sqrt(float(np.sum(smear**2)))
    mid = (x[:, 0] + x[:, 1]) * 0.5
    side = low_cut(signal.fftconvolve(mid, smear)[:len(x)], low_hz) * 0.8 * amount
    return x + np.stack([side, -side], axis=1)


def mono_below(x: Any, hz: float) -> Any:
    """Remove the side signal below `hz`, so the low end stays in the centre."""
    mid = (x[:, 0] + x[:, 1]) * 0.5
    side = low_cut((x[:, 0] - x[:, 1]) * 0.5, hz)
    return np.stack([mid + side, mid - side], axis=1)


def peak_to(x: Any, level_db: float) -> Any:
    peak = float(np.max(np.abs(x))) if len(x) else 0.0
    return x if peak < 1e-9 else x * (db(level_db) / peak)


def read_audio(path: Any, start_s: float = 0.0, length_s: float | None = None, *, min_rate: int = 1) -> Any:
    """Load a stretch of any audio file as `(samples, 2)` float at `SR`."""
    import io

    import soundfile as sf

    from ..sample_library import _extract_embedded_ogg

    if isinstance(start_s, bool) or not isinstance(start_s, (int, float)) or not math.isfinite(start_s):
        raise ValueError(f"start_s must be a finite number, got {start_s!r}")
    if length_s is not None and (
        isinstance(length_s, bool) or not isinstance(length_s, (int, float)) or not math.isfinite(length_s) or length_s <= 0.0
    ):
        raise ValueError(f"length_s must be a positive finite number, got {length_s!r}")
    # FL Studio's library keeps Ogg Vorbis inside .wav files, which libsndfile doesn't open.
    packed = _extract_embedded_ogg(Path(path)) if str(path).lower().endswith(".wav") else None
    try:
        with sf.SoundFile(io.BytesIO(packed) if packed else str(path)) as src:
            rate = src.samplerate
            if rate < min_rate:
                raise ValueError(f"cannot read audio from {path}: invalid sample rate {rate}")
            src.seek(min(src.frames, max(0, round(start_s * rate))))
            want = -1 if length_s is None else max(1, round(length_s * rate))
            x = src.read(want, always_2d=True)
    except (OSError, sf.SoundFileError) as exc:
        raise ValueError(f"cannot read audio from {path}: {exc} (WAV, FLAC, OGG and MP3 work)") from exc
    if not len(x) or x.shape[1] == 0:
        raise ValueError(f"{path} has no usable audio at {start_s:g} s")
    if not np.all(np.isfinite(x)):
        raise ValueError(f"{path} has non-finite audio at {start_s:g} s")
    x = x[:, [0, 0]] if x.shape[1] == 1 else x[:, :2]
    if rate != SR:
        factor = math.gcd(rate, SR)
        x = signal.resample_poly(x, SR // factor, rate // factor, axis=0)
    return x


# --- filters -----------------------------------------------------------------------------------


def low_cut(x: Any, hz: float, order: int = 2) -> Any:
    if hz <= 0.0:
        return x
    if hz >= SR * 0.495:
        return np.zeros_like(x)
    return signal.sosfilt(signal.butter(order, hz, "hp", fs=SR, output="sos"), x, axis=0)


def high_cut(x: Any, hz: float, order: int = 2) -> Any:
    if hz >= SR * 0.49:
        return x
    if hz <= 0.0:
        return np.zeros_like(x)
    return signal.sosfilt(signal.butter(order, hz, "lp", fs=SR, output="sos"), x, axis=0)


def bell(x: Any, hz: float, gain_db: float, q: float = 1.0) -> Any:
    """Peaking EQ band."""
    if gain_db == 0.0 or hz <= 0.0 or hz >= SR * 0.495:
        return x
    a = 10.0 ** (gain_db / 40.0)
    w = 2.0 * math.pi * hz / SR
    alpha = math.sin(w) / (2.0 * max(float(q), 1e-3))
    b = [1.0 + alpha * a, -2.0 * math.cos(w), 1.0 - alpha * a]
    d = [1.0 + alpha / a, -2.0 * math.cos(w), 1.0 - alpha / a]
    return signal.lfilter(np.array(b) / d[0], np.array(d) / d[0], x, axis=0)


def moving(x: Any, kind: str, hz: Sequence[float], q: float) -> Any:
    """A resonant `band` or `low` pass whose frequency glides through `hz`, evenly spaced over the sound."""
    if not len(hz) or not len(x):
        return x
    out = np.zeros_like(x)
    at = np.arange(len(x))
    stops = np.linspace(0.0, max(1, len(x) - 1), len(hz))
    q_safe = max(float(q), 1e-3)
    weight_shape = (-1,) + (1,) * (x.ndim - 1)
    for i, centre in enumerate(hz):
        w = 2.0 * math.pi * min(max(float(centre), 1.0), SR * 0.45) / SR
        c, alpha = math.cos(w), math.sin(w) / (2.0 * q_safe)
        d = np.array([1.0 + alpha, -2.0 * c, 1.0 - alpha])
        if kind == "band":
            y = signal.lfilter(np.array([alpha, 0.0, -alpha]) / d[0], d / d[0], x, axis=0)
        else:
            y = x
            for _ in range(2):
                y = signal.lfilter(np.array([0.5, 1.0, 0.5]) * (1.0 - c) / d[0], d / d[0], y, axis=0)
        # Fixed filters fading into each other: no zipper noise, and each one stays fast.
        out += y * np.interp(at, stops, np.eye(len(hz))[i]).reshape(weight_shape)
    return out


def shelf(x: Any, hz: float, gain_db: float, *, high: bool) -> Any:
    """Low or high shelf with a gentle slope."""
    if gain_db == 0.0:
        return x
    a = 10.0 ** (gain_db / 40.0)
    w = 2.0 * math.pi * min(max(float(hz), 1.0), SR * 0.495) / SR
    side = 1.0 if high else -1.0
    c = math.cos(w) * side
    root = math.sqrt(2.0 * a) * math.sin(w)
    b = [a * ((a + 1) + (a - 1) * c + root), -2 * side * a * ((a - 1) + (a + 1) * c), a * ((a + 1) + (a - 1) * c - root)]
    d = [(a + 1) - (a - 1) * c + root, 2 * side * ((a - 1) - (a + 1) * c), (a + 1) - (a - 1) * c - root]
    return signal.lfilter(np.array(b) / d[0], np.array(d) / d[0], x, axis=0)


# --- distortion --------------------------------------------------------------------------------

_SHAPES: dict[str, Callable[[Any], Any]] = {
    "soft": np.tanh,
    "hard": lambda x: np.clip(x, -1.0, 1.0),
    "fold": np.sin,
    "tube": lambda x: np.tanh(x + 0.35) - math.tanh(0.35),
}
SHAPE_NAMES = tuple(_SHAPES)


def shape(x: Any, drive_db: float, kind: str = "soft", oversample: int = 4) -> Any:
    """Waveshape `x` after `drive_db` of gain, oversampled so the new harmonics don't alias."""
    up = signal.resample_poly(x, oversample, 1, axis=0) * db(drive_db)
    return signal.resample_poly(_SHAPES[kind](up), 1, oversample, axis=0)[: len(x)]


# --- time/frequency contours ---------------------------------------------------------------------


@dataclass(frozen=True)
class Contour:
    """Loudness in dB over time (rows, seconds) and frequency (columns, Hz, rising)."""

    times: Any
    freqs: Any
    level_db: Any

    @classmethod
    def of(cls, freqs: Sequence[float], rows: Sequence[tuple[float, Sequence[float]]]) -> Contour:
        """Write a contour by hand: one row of levels per point in time."""
        return cls(
            np.array([r[0] for r in rows], dtype=float),
            np.array(freqs, dtype=float),
            np.array([r[1] for r in rows], dtype=float),
        )

    def over(self, t: Any) -> Any:
        """Levels at the times `t`, still per contour frequency: `(len(t), len(freqs))`."""
        if len(self.times) == 1:
            return np.repeat(self.level_db, len(t), axis=0)
        pos = np.interp(t, self.times, np.arange(len(self.times)))
        low = np.minimum(pos.astype(int), len(self.times) - 2)
        part = (pos - low)[:, None]
        return self.level_db[low] * (1.0 - part) + self.level_db[low + 1] * part

    def stretched(self, factor: float) -> Contour:
        return Contour(self.times * factor, self.freqs, self.level_db)

    def shifted(self, semitones: float) -> Contour:
        """Move the whole spectrum, like a bigger or smaller throat."""
        return Contour(self.times, self.freqs * 2.0 ** (semitones / 12.0), self.level_db)

    def as_dict(self) -> dict[str, Any]:
        return {
            "times_s": [round(float(v), 4) for v in self.times],
            "freqs_hz": [round(float(v), 1) for v in self.freqs],
            "level_db": [[round(float(v), 1) for v in row] for row in self.level_db],
        }

    @classmethod
    def from_dict(cls, data: Any) -> Contour:
        try:
            out = cls(*(np.array(data[k], dtype=float) for k in ("times_s", "freqs_hz", "level_db")))
        except (KeyError, TypeError, ValueError) as exc:
            raise ValueError("a contour needs times_s, freqs_hz and level_db number lists") from exc
        if out.level_db.shape != (len(out.times), len(out.freqs)) or len(out.freqs) < 2 or not len(out.times):
            raise ValueError("contour level_db must have one row per time and one column per frequency")
        if not all(np.all(np.isfinite(a)) for a in (out.times, out.freqs, out.level_db)):
            raise ValueError("contour values must be finite")
        if np.any(np.diff(out.freqs) <= 0) or np.any(np.diff(out.times) <= 0) or out.freqs[0] <= 0:
            raise ValueError("contour times and frequencies must rise")
        return out


def _at_freq(levels: Any, freqs: Any, hz: Any) -> Any:
    """Read contour rows at one frequency track (Hz per row), interpolating over log frequency."""
    pos = np.interp(np.log(np.maximum(hz, 1.0)), np.log(freqs), np.arange(len(freqs)))
    low = np.minimum(pos.astype(int), len(freqs) - 2)
    part = pos - low
    rows = np.arange(len(levels))
    return levels[rows, low] * (1.0 - part) + levels[rows, low + 1] * part


def harmonics(freq: Any, contour: Contour, *, top_hz: float = 16000.0, detune_cents: float = 0.0,
              phase: float = 0.0, odd: float = 1.0) -> Any:
    """A bank of sines on the multiples of `freq` (Hz per sample), as loud as `contour` says.

    Nothing above `top_hz` is made, so it can't alias. `odd` < 1 weakens the even harmonics
    (hollow, square-like); `phase` scatters the partials for a softer, wider sound.
    """
    n = len(freq)
    if not n:
        return np.zeros(0)
    top_hz = min(float(top_hz), SR * 0.46)
    freq = freq * 2.0 ** (detune_cents / 1200.0)
    ph = phase_of(freq)
    step = 64
    grid = np.arange(0, n + step, step)
    f_grid = np.interp(grid, np.arange(n), freq)
    levels = contour.over(grid / SR)
    at = np.arange(n)
    out = np.zeros(n)
    count = int(top_hz / max(8.0, float(freq.min())))
    scatter = np.random.default_rng(17).uniform(-np.pi, np.pi, count + 1) * phase
    for k in range(1, count + 1):
        hz = f_grid * k
        if hz.min() > top_hz:
            break
        amp = 10.0 ** (_at_freq(levels, contour.freqs, hz) / 20.0)
        amp *= np.clip((top_hz * 1.06 - hz) / (top_hz * 0.06), 0.0, 1.0)
        if k % 2 == 0:
            amp *= odd
        if amp.max() < 3e-5:
            continue
        out += np.interp(at, grid, amp) * np.sin(k * ph + scatter[k])
    return out


def noise(length: float, contour: Contour, *, seed: int = 1, spread: float = 0.6) -> Any:
    """Stereo noise as loud as `contour` says, band by band (levels are RMS per contour band).

    Bands overlap by half a contour step and follow their envelopes sample by sample, so
    transients stay sharp. `spread` is how different left and right are (0 = mono).
    """
    n = samples(length)
    size = fft.next_fast_len(n + 4096)
    rng = np.random.default_rng(seed)
    mid = fft.rfft(rng.standard_normal(size))
    side = fft.rfft(rng.standard_normal(size))
    axis = np.log(np.maximum(fft.rfftfreq(size, 1.0 / SR), 1.0))
    centres = np.log(contour.freqs)
    levels = 10.0 ** (contour.over(np.arange(n) / SR) / 20.0)
    out = np.zeros((n, 2))
    for i, centre in enumerate(centres):
        below = centre - centres[i - 1] if i else centres[1] - centres[0]
        above = centres[i + 1] - centre if i + 1 < len(centres) else below
        dist = np.where(axis < centre, (centre - axis) / below, (axis - centre) / above)
        window = np.cos(0.5 * np.pi * np.clip(dist, 0.0, 1.0))
        power = float(np.sum(window ** 2)) * 2.0 / size
        if power <= 0 or levels[:, i].max() < 3e-5:
            continue
        gain = levels[:, i] / math.sqrt(power)
        m = fft.irfft(mid * window, size)[2048:2048 + n]
        s = fft.irfft(side * window, size)[2048:2048 + n] * spread
        out[:, 0] += gain * (m + s)
        out[:, 1] += gain * (m - s)
    return out / math.sqrt(1.0 + spread ** 2)


# --- spectral envelopes ------------------------------------------------------------------------

GRID = np.geomspace(60.0, 14000.0, 72)
_FRAME = 1024


def _to_grid(size: int) -> Any:
    """Matrix that averages FFT power bins over about a third of an octave around each `GRID` step."""
    hz = np.fft.rfftfreq(size, 1.0 / SR)
    distance = np.log2(GRID)[:, None] - np.log2(np.maximum(hz, 1.0))
    weights = np.exp(-0.5 * (distance / 0.13) ** 2) + 1e-3 * np.exp(-0.5 * ((GRID[:, None] - hz) / 25.0) ** 2)
    return (weights / weights.sum(axis=1, keepdims=True)).T


def envelope_db(spectra: Any, size: int) -> Any:
    """Smooth spectral envelope in dB on `GRID`, one row per spectrum."""
    return 10.0 * np.log10(np.abs(spectra) ** 2 @ _to_grid(size) + 1e-14)


def impose(x: Any, contour: Contour, *, whiten: float = 1.0) -> Any:
    """Give audio the moving spectrum of `contour`.

    With `whiten` = 1 the sound's own envelope is flattened first, so the result has exactly the
    levels of the contour and keeps only the texture of `x`; 0 filters `x` with the contour.
    """
    hop = _FRAME // 4
    window = np.sqrt(np.hanning(_FRAME + 1)[:-1])
    padded = np.pad(stereo(x), ((_FRAME, 2 * _FRAME), (0, 0)))
    count = 1 + (len(padded) - _FRAME) // hop
    index = np.arange(_FRAME) + hop * np.arange(count)[:, None]
    spectra = np.fft.rfft(padded[index] * window[:, None], axis=1)
    times = (np.arange(count) * hop - _FRAME / 2) / SR
    hz = np.log(np.maximum(np.fft.rfftfreq(_FRAME, 1.0 / SR), 1.0))
    want = contour.over(np.clip(times, 0.0, None))
    at = np.log(contour.freqs)
    target = np.stack([np.interp(hz, at, row) for row in want]) - float(want.max())
    if whiten:
        own = 10.0 * np.log10(np.mean(10.0 ** (np.stack(
            [envelope_db(spectra[:, :, c], _FRAME) for c in range(2)]) / 10.0), axis=0))
        own = np.maximum(own, own.max() - 60.0)
        grid = np.log(GRID)
        target = target - whiten * np.stack([np.interp(hz, grid, row) for row in own])
    spectra *= 10.0 ** (target / 20.0)[:, :, None]
    frames = np.fft.irfft(spectra, n=_FRAME, axis=1) * window[:, None]
    out = np.zeros_like(padded)
    np.add.at(out, index, frames)
    return out[_FRAME:_FRAME + len(x)] * 0.5
