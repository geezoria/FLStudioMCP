"""Read a finished drum & bass track: tempo, bar grid, drums, sub line, growls, chords, levels.

Works on the mixed audio. The genre makes that possible: the tempo is constant, everything sits
on sixteenths, drums repeat the same samples and the bass leaves room for them.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

from .dsp import SR, np, signal, stereo

STEPS = 16
# Frames of the fast spectrum: 5.8 ms apart, 23 ms long.
_HOP, _FRAME = 256, 1024
_EDGES = (40, 70, 100, 150, 220, 320, 480, 700, 1000, 1500, 2200, 3300, 5000, 7500, 11000, 16000)
# The octave-wide bands of the balance tables.
BALANCE = {"sub": (20, 60), "bass": (60, 120), "low_mid": (120, 300), "mid": (300, 1000), "presence": (1000, 3000),
           "treble": (3000, 8000), "air": (8000, 16000)}
_SLOW = 36  # decimation for the sub, 1225 Hz
_SLOW_SR = SR / _SLOW
_FLOOR = 1e-9


def _band(low: float, high: float) -> slice:
    return slice(_EDGES.index(int(low)), _EDGES.index(int(high)))


_BODY, _LOW_MID, _TALK, _HISS = _band(100, 320), _band(220, 480), _band(480, 1500), _band(5000, 16000)
_THUMP, _SIZZLE = _band(40, 100), _band(3300, 16000)


def _db(power: Any) -> Any:
    return 10.0 * np.log10(np.maximum(power, _FLOOR))


@dataclass(frozen=True)
class Grid:
    """Where the bars are: bar `n` (from 0) starts at `start_s + n * bar_s`."""

    bpm: float
    start_s: float
    bars: int
    confidence: float = 1.0

    @property
    def step_s(self) -> float:
        return 15.0 / self.bpm

    @property
    def bar_s(self) -> float:
        return 240.0 / self.bpm

    def steps(self) -> Any:
        """Start time of every sixteenth."""
        return self.start_s + np.arange(self.bars * STEPS) * self.step_s


@dataclass(frozen=True)
class Reading:
    """What was heard. Step arrays have one value per sixteenth of the grid; levels are dB."""

    grid: Grid
    kick: Any       # level against a normal kick, -inf where there is none
    snare: Any
    top: Any
    sub: Any        # MIDI note, 0 for silence
    sub_onset: Any  # True where a note starts
    sub_cents: float
    growl: Any      # level per eighth against a kick, -inf where there is none
    balance: Any    # (bars, bands of BALANCE)
    loudness: Any   # RMS per bar
    width: Any      # side/mid per bar
    gaps: Any       # how far the mids fall between hits, per bar
    punch: Any      # (bars, 2) how loud the snares are and the moment before them, against the bar; NaN without one


# --- spectrum ------------------------------------------------------------------------------------


def _bands(x: Any) -> Any:
    """Power per frame in the bands between `_EDGES`."""
    mono = np.pad(x.mean(axis=1), _FRAME // 2)
    frames = np.lib.stride_tricks.sliding_window_view(mono, _FRAME)[::_HOP]
    window = np.hanning(_FRAME)
    hz = np.fft.rfftfreq(_FRAME, 1.0 / SR)
    member = np.stack([(hz >= a) & (hz < b) for a, b in zip(_EDGES[:-1], _EDGES[1:], strict=True)], axis=1).astype(float)
    parts = [np.abs(np.fft.rfft(frames[i:i + 4096] * window, axis=1)) ** 2 @ member for i in range(0, len(frames), 4096)]
    return np.concatenate(parts) / (window.sum() / 2.0) ** 2


def _means(power: Any, starts_s: Any, from_s: float, to_s: float) -> Any:
    """Mean power per band in a window around each start time."""
    rate = SR / _HOP
    total = np.concatenate([np.zeros((1, power.shape[1])), power.cumsum(axis=0)])
    low = np.clip(np.round((starts_s + from_s) * rate).astype(int), 0, len(power) - 1)
    high = np.clip(np.round((starts_s + to_s) * rate).astype(int), low + 1, len(power))
    return (total[high] - total[low]) / (high - low)[:, None]


# --- tempo and bars ------------------------------------------------------------------------------


def _flux(power: Any) -> Any:
    level = np.log10(power + 1e-7)
    rise = np.maximum(np.diff(level, axis=0, prepend=level[:1]), 0.0).sum(axis=1)
    return rise - signal.fftconvolve(rise, np.ones(173) / 173.0, "same")


def _tempo(flux: Any, low: float, high: float) -> tuple[float, float]:
    """Constant tempo from the pulse of the whole track, and how clear that pulse is."""
    if not (math.isfinite(low) and math.isfinite(high) and 0.0 < low < high):
        raise ValueError(f"tempo_range must be (low, high) with 0 < low < high, got {(low, high)!r}")
    size = 2 ** 21
    spectrum = np.abs(np.fft.rfft(flux, size))
    hz = np.arange(len(spectrum)) * SR / _HOP / size
    bpm = np.arange(low, high, 0.01)
    score = sum(np.interp(bpm * rate / 60.0, hz, spectrum) for rate in (0.5, 1.0, 2.0, 4.0))
    best = float(bpm[score.argmax()])
    med = float(np.median(score))
    clarity = float(score.max() / med) if med > 1e-12 else 0.0
    # Producers use round tempos; a short file can't tell 173.99 from 174.
    return (round(best) if abs(best - round(best)) < 0.06 else best), clarity


def _hits(power: Any, starts: Any) -> tuple[Any, Any, Any, float]:
    """Kick, snare and top levels (dB, -inf = none) at each start time, and how loud a full hit is."""
    before, attack = _means(power, starts, -0.028, -0.008), _means(power, starts, 0.004, 0.024)
    after = _means(power, starts, 0.050, 0.080)

    def level(bands: slice, part: Any) -> Any:
        return _db(part[:, bands].sum(axis=1))

    body, hiss = level(_BODY, attack), level(_HISS, attack)
    loud = float(np.percentile(body, 97))
    struck = (body - level(_BODY, before) >= 6.0) & (body >= loud - 14.0)
    strong = struck & (body >= loud - 9.0)
    # A snare keeps hissing and has more body between 220 and 480 Hz. Neither depends on the sub under it.
    snareness = (level(_SIZZLE, after) - body) + (level(_LOW_MID, attack) - level(_band(100, 220), attack))
    split = -17.0
    if strong.any():
        low, high = snareness[strong & (snareness < split)], snareness[strong & (snareness >= split)]
        if min(len(low), len(high)) >= 8:
            split = float(np.clip((np.median(low) + np.median(high)) / 2.0, split - 1.5, split + 2.0))
    none = np.full(len(starts), -np.inf)
    out = []
    for mine in (struck & (snareness < split), struck & (snareness >= split)):
        usual = float(np.median(body[mine & strong])) if (mine & strong).any() else loud
        out.append(np.where(mine, body - usual, none))
    ticks = (hiss - level(_HISS, before) >= 7.0) & ~strong
    usual = float(np.percentile(hiss[ticks], 80)) if ticks.any() else 0.0
    ticks &= hiss >= usual - 16.0
    return out[0], out[1], np.where(ticks, hiss - usual, none), loud


def _downbeat(kick: Any, snare: Any) -> tuple[int, float]:
    """Which sixteenth is the first of a bar: snares belong on 2 and 4, kicks on 1 and the off-beat."""
    k, s = np.isfinite(kick) & (kick > -6), np.isfinite(snare) & (snare > -6)
    count = len(k) // STEPS * STEPS
    if not count or not (k.any() or s.any()):
        return 0, 0.0
    k, s = (v[:count].reshape(-1, STEPS).mean(axis=0) for v in (k, s))
    want_kick = {0: 1.0, 10: 0.5, 4: -1.0, 12: -1.0, 2: -0.5, 8: -0.3}
    want_snare = {4: 1.0, 12: 1.0, 0: -1.0, 8: -1.0}
    scores = np.array([sum(w * k[(shift + at) % STEPS] for at, w in want_kick.items())
                       + sum(w * s[(shift + at) % STEPS] for at, w in want_snare.items()) for shift in range(STEPS)])
    best = int(scores.argmax())
    return best, float(scores[best] - np.partition(scores, -2)[-2])


def _find_grid(x: Any, power: Any, bpm: float | None, first_bar_s: float | None, tempo_range: tuple[float, float]) -> Grid:
    flux = _flux(power)
    clear = 99.0
    if bpm is None:
        bpm, clear = _tempo(flux, *tempo_range)
    step = 15.0 / bpm
    if first_bar_s is None:
        t = np.arange(len(flux)) * _HOP / SR
        phase = -np.angle((flux * np.exp(-2j * np.pi * t / step)).sum()) / (2.0 * np.pi) * step
        phase = float(phase % step)
        # A tiny negative offset is a track that starts exactly on its first beat.
        phase = phase - step if phase > step - 0.012 else phase
        starts = np.arange(phase, len(x) / SR - step, step)
        kick, snare, _, _ = _hits(power, starts)
        shift, _ = _downbeat(kick, snare)
        first_bar_s = phase + shift * step
        loud = _db(power.sum(axis=1))
        heard = float(np.argmax(loud > np.percentile(loud, 90) - 45.0)) * _HOP / SR
        bar = STEPS * step
        first_bar_s += math.floor((heard + 0.03 - first_bar_s) / bar) * bar
        if first_bar_s < -0.012:
            # The file starts in the middle of a bar.
            first_bar_s += bar
        first_bar_s = 0.0 if abs(first_bar_s) < 0.004 else first_bar_s
    loud = _db(power.sum(axis=1))
    end = float(len(loud) - np.argmax(loud[::-1] > np.percentile(loud, 90) - 45.0)) * _HOP / SR
    bars = max(1, math.ceil((end - first_bar_s) / (STEPS * step) - 0.2))
    return Grid(round(float(bpm), 3), round(float(first_bar_s), 4), bars, round(float(clear), 1))


# --- basses --------------------------------------------------------------------------------------


def _sub_line(x: Any, grid: Grid, struck: Any) -> tuple[Any, Any, float]:
    """MIDI note per sixteenth (0 = silence), where notes start, and the tuning in cents."""
    slow = signal.resample_poly(signal.resample_poly(x.mean(axis=1), 1, 6), 1, 6)
    starts, step = grid.steps(), grid.step_s
    envelope = np.abs(signal.hilbert(signal.sosfiltfilt(
        signal.butter(3, [28, 85], "bp", fs=_SLOW_SR, output="sos"), slow)))

    def part(from_step: float, to_step: float, pick: Any = np.mean) -> Any:
        low = np.clip(np.round((starts + from_step * step) * _SLOW_SR).astype(int), 0, len(envelope) - 1)
        high = np.clip(np.round((starts + to_step * step) * _SLOW_SR).astype(int), low + 1, len(envelope))
        return np.array([pick(envelope[a:b]) for a, b in zip(low, high, strict=True)])

    # Pitch: the strongest harmonic series in the two sixteenths after each step.
    count = int(1.5 * step * _SLOW_SR)
    window = np.hanning(count + 2)[1:-1]
    first = np.round((starts + 0.5 * step) * _SLOW_SR).astype(int)
    chunk = slow[np.clip(first[:, None] + np.arange(count), 0, len(slow) - 1)] * window
    notes = np.arange(26.0, 51.0, 0.1)
    hz = 440.0 * 2.0 ** ((notes - 69.0) / 12.0)
    t = np.arange(count) / _SLOW_SR
    salience = sum(weight * np.abs(chunk @ np.exp(-2j * np.pi * np.outer(t, hz * k))) for k, weight in ((1, 1.0), (2, 0.6), (3, 0.3)))
    pitch = notes[salience.argmax(axis=1)]

    level = 20.0 * np.log10(part(1.2, 1.95) + 1e-9)
    early = 20.0 * np.log10(part(0.35, 0.95) + 1e-9)
    even = np.arange(len(starts)) % 2 == 0
    usual = float(np.percentile(level[even], 80))
    calm = even & (level > usual - 3.0) & ~struck
    offset = (pitch - np.round(pitch))[calm]
    cents = float(np.angle(np.exp(2j * np.pi * offset).mean()) / (2.0 * np.pi)) if calm.sum() > 4 else 0.0
    midi = np.round(pitch - cents).astype(int)

    # One eighth at a time; a pitch change or a gap inside it splits it into sixteenths.
    note = np.zeros(len(starts), dtype=int)
    onset = np.zeros(len(starts), dtype=bool)
    dip = 20.0 * np.log10((part(-0.22, 0.25, np.min) + 1e-9) / (np.minimum(part(-0.8, -0.3), part(0.4, 1.0)) + 1e-9))
    open_db = usual - 5.5
    for i in np.flatnonzero(even):
        late = level[i] > open_db
        if late:
            note[i] = note[i + 1] = midi[i]
            if early[i] < open_db - 6.0 and not struck[i]:
                note[i] = note[i - 1] if i and dip[i] > -2.0 else 0
        elif early[i] > open_db and not struck[i]:
            note[i] = midi[i - 1] if i else midi[i]
    for i in np.flatnonzero(note):
        onset[i] = i == 0 or note[i] != note[i - 1] or (even[i] and (struck[i] or dip[i] < -2.0))
    return note, onset, cents * 100.0


def _growls(power: Any, grid: Grid, snare: Any, loud: float) -> Any:
    """Level of the talking bass per eighth against a kick, -inf where it is silent."""
    starts, step = grid.steps(), grid.step_s
    level = _db(_means(power, starts, 0.9 * step, 1.9 * step)[:, _TALK].sum(axis=1)) - loud
    # A snare's tail reaches into this window. The echo of a stab is quieter than the stab.
    level[level < np.where(np.isfinite(snare), -20.5, -21.5)] = -np.inf
    level[1::2] = -np.inf
    bars = level.reshape(-1, STEPS)
    bars[bars < bars.max(axis=1, keepdims=True) - 10.0] = -np.inf
    return level


# --- balance -------------------------------------------------------------------------------------


def balance(x: Any, from_s: float, to_s: float) -> tuple[dict[str, float], float, float]:
    """RMS per band, overall RMS and side/mid ratio of a stretch of audio, in dB."""
    span = slice(max(0, round(from_s * SR)), max(1, round(to_s * SR)))
    part = stereo(np.asarray(x)[span].astype(float, copy=False))
    if len(part) < 256:
        return dict.fromkeys(BALANCE, -90.0), -90.0, -60.0
    spectrum = (np.abs(np.fft.rfft(part, axis=0)) ** 2).sum(axis=1) / len(part) ** 2
    hz = np.fft.rfftfreq(len(part), 1.0 / SR)
    edges = np.searchsorted(hz, [f for pair in BALANCE.values() for f in pair])
    total = np.concatenate([[0.0], spectrum.cumsum()])
    levels = {name: float(_db(total[edges[2 * i + 1]] - total[edges[2 * i]])) for i, name in enumerate(BALANCE)}
    mid, side = (part[:, 0] + part[:, 1]) / 2.0, (part[:, 0] - part[:, 1]) / 2.0
    ratio = float(_db((side ** 2).mean() + _FLOOR) - _db((mid ** 2).mean() + _FLOOR))
    return levels, float(_db((part ** 2).mean())), ratio


def beat_gaps(x: Any, starts_s: Any, beat_s: float) -> Any:
    """How far the mids fall between the hits inside each beat, in dB.

    This is what makes a drop hit. Finished drops have 16 to 25 dB; around 10 the basses run into each
    other and the drums drown, however good the balance of the whole looks.
    """
    starts = np.asarray(starts_s, dtype=float)
    if not len(starts):
        return np.zeros(0)
    raw = np.asarray(x)
    size = round(0.008 * SR)
    lo_idx = (max(0, round((float(np.min(starts)) - 0.25) * SR)) // size) * size
    hi_idx = min(len(raw), round((float(np.max(starts)) + max(0.0, beat_s) + 0.05) * SR))
    if hi_idx <= lo_idx:
        return np.zeros(len(starts))
    segment = np.asarray(raw[lo_idx:hi_idx], dtype=float)
    if segment.ndim == 2:
        segment = segment.mean(axis=1)
    shifted = starts - lo_idx / SR
    found = []
    for band in ((300.0, 1000.0), (1000.0, 8000.0)):
        part = signal.sosfilt(signal.butter(3, band, "band", output="sos", fs=SR), segment)
        count = len(part) // size
        level = _db((part[:count * size].reshape(count, size) ** 2).mean(axis=1) + 1e-3 * _FLOOR)
        edges = np.round(np.stack([shifted, shifted + beat_s]) * SR / size).astype(int)
        beats = [level[max(0, a):max(0, b)] for a, b in edges.T]
        found.append([float(np.subtract(*np.percentile(beat, (95, 8)))) if len(beat) else 0.0 for beat in beats])
    return np.mean(found, axis=0)


def ear_power(x: Any) -> Any:
    """Power of stereo audio sample by sample, weighted like LUFS."""
    from ..loudness import _k_filter

    return (signal.sosfilt(np.asarray(_k_filter(SR)), x, axis=0) ** 2).sum(axis=1)


def strikes(power: Any, hits_s: Any, *, seek_s: float = 0.0) -> tuple[Any, Any]:
    """How loud the first 50 ms of every hit are and the 40 ms before it, in LUFS; NaN outside the audio.

    `power` comes from `ear_power`. `seek_s` lets a hit start that much earlier or later, for times read
    off a grid. The snares of a loud finished drop are 4 to 5 LU above it, and the moment before them
    is at least 10 LU below it: that silence is what makes them land.
    """
    total = np.concatenate([[0.0], np.cumsum(power, dtype=float)])
    hits = np.asarray(hits_s, dtype=float)

    def level(at_s: Any, from_s: float, to_s: float) -> Any:
        a, b = (np.round((at_s + d) * SR).astype(int) for d in (from_s, to_s))
        inside = (a >= 0) & (b < len(total))
        mean = (total[np.where(inside, b, 0)] - total[np.where(inside, a, 0)]) / (round((to_s - from_s) * SR))
        return np.where(inside, _db(mean) - 0.691, np.nan)

    if seek_s > 0.0 and len(hits):
        shifts = np.arange(-seek_s, seek_s + 1e-9, 0.002)
        rises = np.nan_to_num(np.stack([level(hits + s, 0.0, 0.008) - level(hits + s, -0.008, 0.0) for s in shifts]), nan=-99.0)
        hits = hits + shifts[rises.argmax(axis=0)]
    return level(hits, 0.0, 0.05), level(hits, -0.045, -0.005)


def _punch(x: Any, grid: Grid, snare: Any) -> Any:
    power = ear_power(x)
    at = np.flatnonzero(snare > -6.0)
    heard = np.stack(strikes(power, grid.steps()[at], seek_s=0.02), axis=1)
    out = np.full((grid.bars, 2), np.nan)
    for bar in np.unique(at // STEPS):
        a, b = (max(0, round((grid.start_s + n * grid.bar_s) * SR)) for n in (bar, bar + 1))
        rows = heard[(at // STEPS == bar) & np.isfinite(heard).all(axis=1)]
        if b > a and len(rows):
            out[bar] = np.median(rows, axis=0) - (float(_db(power[a:b].mean())) - 0.691)
    return out


def read(x: Any, *, bpm: float | None = None, first_bar_s: float | None = None,
         tempo_range: tuple[float, float] = (155.0, 185.0)) -> Reading:
    """Listen to a whole track (`(samples, 2)` at `SR`)."""
    x = stereo(np.asarray(x, dtype=float))
    if len(x) < 4 * SR:
        raise ValueError("the audio is shorter than 4 seconds")
    if not np.all(np.isfinite(x)):
        raise ValueError("the audio contains non-finite values")
    if float(np.max(np.abs(x))) < 1e-4:
        raise ValueError("the audio is silent")
    if bpm is not None and (isinstance(bpm, bool) or not isinstance(bpm, (int, float)) or not math.isfinite(bpm) or not 20.0 <= bpm <= 400.0):
        raise ValueError(f"bpm must be a number 20..400, got {bpm!r}")
    if first_bar_s is not None and (
        isinstance(first_bar_s, bool) or not isinstance(first_bar_s, (int, float)) or not math.isfinite(first_bar_s) or first_bar_s >= len(x) / SR
    ):
        raise ValueError(f"first_bar_s must be inside the audio, got {first_bar_s!r}")
    power = _bands(x)
    grid = _find_grid(x, power, bpm, first_bar_s, tempo_range)
    kick, snare, top, loud = _hits(power, grid.steps())
    struck = (kick > -9.0) | (snare > -9.0)
    sub, onset, cents = _sub_line(x, grid, struck)
    rows = [balance(x, grid.start_s + b * grid.bar_s, grid.start_s + (b + 1) * grid.bar_s) for b in range(grid.bars)]
    gaps = np.median(beat_gaps(x, grid.steps()[::4], grid.bar_s / 4).reshape(grid.bars, 4), axis=1)
    return Reading(grid, kick, snare, top, sub, onset, cents, _growls(power, grid, snare, loud),
                   np.array([list(r[0].values()) for r in rows]), np.array([r[1] for r in rows]), np.array([r[2] for r in rows]), gaps, _punch(x, grid, snare))
