"""Talking basses: spelled words, or a recording of a mouth, turned into spectral contours."""

from __future__ import annotations

import math
from typing import Any

from .dsp import GRID, SR, Contour, envelope_db, np, signal

# Formant centres in Hz (adult male averages) for the sounds a growl can "say".
_MOUTH: dict[str, tuple[float, float, float, float]] = {
    "a": (740.0, 1180.0, 2500.0, 3500.0),
    "e": (560.0, 1800.0, 2550.0, 3600.0),
    "i": (300.0, 2250.0, 2950.0, 3600.0),
    "o": (520.0, 880.0, 2450.0, 3400.0),
    "u": (320.0, 780.0, 2250.0, 3300.0),
    "r": (460.0, 1250.0, 1650.0, 3200.0),
    "y": (400.0, 1950.0, 2850.0, 3600.0),
    "w": (430.0, 700.0, 2200.0, 3300.0),
}
_GLIDES = frozenset("yw")
_PEAK_DB = (0.0, -7.0, -17.0, -25.0)
LETTERS = "".join(sorted(_MOUTH))
# The nearest thing a bass can do for a consonant; the others are only clicks and hiss.
_NEAREST = str.maketrans({**dict.fromkeys("bfmnpv", "w"), "l": "r", "j": "y"})


def _respelled(word: str) -> str:
    """`word` with only the sounds a growl has: 'come' -> 'owe'."""
    return "".join(c for c in word.translate(_NEAREST) if c in _MOUTH)


def _mouth_levels(formants: Any, sharpness: float) -> Any:
    """Vocal-tract response on `GRID`: four resonances, falling fast outside of them."""
    octaves = np.log2(GRID[:, None] / formants)
    tightness = 0.6 + 1.4 * sharpness
    # Each resonance is steep on its low side and falls gently towards the next one.
    shape = np.where(octaves < 0, 24.0, 15.0) * np.abs(octaves) ** 0.85 * tightness * 0.7
    power = (10.0 ** ((np.array(_PEAK_DB) - np.minimum(shape, 70.0)) / 10.0)).sum(axis=1)
    treble = np.maximum(np.log2(GRID / 3000.0), 0.0)
    return 10.0 * np.log10(power + 1e-6) - 9.0 * treble


def say(word: str, length: float, *, sharpness: float = 1.0, throat: float = 0.0) -> Contour:
    """A contour that pronounces `word` in `length` seconds.

    Letters: a e i o u r (held) and y w (quick glides); repeat a letter to stay on it longer.
    `throat` moves all formants in semitones, `sharpness` 0..1.5 is how clearly it speaks.
    """
    if not isinstance(word, str):
        raise ValueError(f"a growl word uses the letters {' '.join(LETTERS)} (e.g. 'yo', 'yaow', 'wai'), got {word!r}")
    if isinstance(length, bool) or not isinstance(length, (int, float)) or not math.isfinite(length) or length <= 0.0:
        raise ValueError(f"word length must be a positive finite number, got {length!r}")
    letters = word.strip().lower()
    if not letters or set(letters) - set(LETTERS):
        near = _respelled(letters)
        raise ValueError(f"a growl word uses the letters {' '.join(LETTERS)} (e.g. 'yo', 'yaow', 'wai'), got {word!r}"
                         + (f"; try {near!r}" if near else ""))
    spans = [0.25 if c in _GLIDES else 1.0 for c in letters]
    total = sum(spans)
    rows: list[tuple[float, Any]] = []
    at = 0.0
    for letter, span in zip(letters, spans, strict=True):
        levels = _mouth_levels(np.array(_MOUTH[letter]), sharpness)
        # Hold the middle of each sound and let the mouth move in between.
        for part in (0.35, 0.65):
            rows.append(((at + span * part) / total * length, levels))
        at += span
    contour = Contour(np.array([r[0] for r in rows]), GRID, np.array([r[1] for r in rows]))
    return contour.shifted(throat) if throat else contour


def voice_hz(mouth: Contour, t: Any) -> Any:
    """Frequency of the strongest resonance of the mouth (its first formant) at the times `t`."""
    span = (mouth.freqs >= 250.0) & (mouth.freqs <= 1500.0)
    if not np.any(span):
        span = np.ones(len(mouth.freqs), dtype=bool)
    level = mouth.level_db[:, span]
    weight = 10.0 ** ((level - level.max(axis=1, keepdims=True)) / 4.0)
    centre = (weight * np.log(mouth.freqs[span])).sum(axis=1) / weight.sum(axis=1)
    return np.exp(np.interp(t, mouth.times, centre))


def listen(audio: Any, length: float | None = None, *, frames: int = 24, semitones: float = 0.0) -> Contour:
    """Measure the moving spectrum of a recording (voice, bass, anything) as a `Contour`.

    Pitch is discarded: each frame is smoothed over about a third of an octave, so what remains
    is the mouth or filter movement. `length` stretches the movement to that many seconds.
    """
    if frames < 1:
        raise ValueError(f"frames must be >= 1, got {frames!r}")
    raw = np.asarray(audio, dtype=float)
    if not np.all(np.isfinite(raw)):
        raise ValueError("the recording contains non-finite values")
    mono = raw.mean(axis=1) if raw.ndim == 2 else raw
    size = 2048
    if len(mono) < size // 2 or float(np.max(np.abs(mono))) < 1e-5:
        raise ValueError("the recording is too short or silent (needs at least 25 ms of sound)")
    seconds = len(mono) / SR
    padded = np.pad(mono, size // 2)
    centres = np.linspace(0, len(mono) - 1, frames).astype(int)
    window = np.hanning(size)
    spectra = np.fft.rfft(padded[centres[:, None] + np.arange(size)] * window, axis=1)
    level = envelope_db(spectra, size)
    level = signal.savgol_filter(level, 5, 2, axis=0) if frames >= 5 else level
    level = np.maximum(level - level.max(), -60.0)
    contour = Contour(np.linspace(0.0, length or seconds, frames), GRID, level)
    return contour.shifted(semitones) if semitones else contour
