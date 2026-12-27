"""Turn a hum, a whistle or a mouth-drum take into notes and hits.

One voice at a time. The pitch comes from YIN; notes come from a shortest path through "which note
is held now", where every change of note costs something and costs less at an audible new attack.
That keeps vibrato and scoops inside a note and still splits "da da da" on one pitch.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Any

from .dsp import SR, fft, np, read_audio, signal

RATE = SR // 2
HOP = 256
FRAME_S = HOP / RATE
_WINDOW = 1024
_YIN_BLOCK = 128
_LOW_HZ, _HIGH_HZ = 60.0, 1900.0


@dataclass(frozen=True)
class Sung:
    """A sung note in seconds; `midi` keeps the cents, `sure` is 0-1."""

    start: float
    end: float
    midi: float
    sure: float = 1.0
    level: float = 0.0


def mono(path: str | Path, start_s: float = 0.0, length_s: float | None = None) -> Any:
    """The recording at `RATE`, mixed to one channel."""
    return signal.resample_poly(read_audio(path, start_s, length_s).mean(axis=1), 1, 2)


# --- pitch --------------------------------------------------------------------------------------


def _frames(x: Any, size: int, hop: int = HOP) -> Any:
    """Windows of `size` samples centred on every `hop`."""
    count = 1 + len(x) // hop
    return np.lib.stride_tricks.sliding_window_view(np.pad(x, (size // 2, size)), size)[::hop][:count]


def _yin(x: Any) -> Any:
    """Cumulative mean normalised difference, one row per frame and one column per lag."""
    lags = math.ceil(RATE / _LOW_HZ) + 2
    frames = _frames(x, _WINDOW + lags)
    size = fft.next_fast_len(_WINDOW + 2 * lags)
    # Each row is independent. Bound the scratch space for the two spectra
    # and cumulative power instead of retaining a full take's worth of each.
    block = _YIN_BLOCK
    if len(frames) <= block:
        return _yin_frames(frames, size, lags)
    first = _yin_frames(frames[:block], size, lags)
    out = np.empty((len(frames), lags), dtype=first.dtype)
    out[:block] = first
    for i in range(block, len(frames), block):
        out[i:i + block] = _yin_frames(frames[i:i + block], size, lags)
    return out


def _yin_frames(frames: Any, size: int, lags: int) -> Any:
    power = np.cumsum(np.pad(frames ** 2, ((0, 0), (1, 0))), axis=1)
    both = fft.irfft(fft.rfft(frames, size) * np.conj(fft.rfft(frames[:, :_WINDOW], size)), size)[:, :lags]
    energy = power[:, _WINDOW:_WINDOW + lags] - power[:, :lags]
    gap = np.maximum(energy[:, :1] + energy - 2.0 * both, 0.0)
    total = np.cumsum(gap[:, 1:], axis=1)
    out = np.ones_like(gap)
    out[:, 1:] = gap[:, 1:] * np.arange(1, lags) / np.maximum(total, 1e-9)
    return out


@dataclass(frozen=True)
class Track:
    """What the ear follows, frame by frame: pitch (MIDI), how voiced it is, loudness and fresh attacks."""

    pitch: Any
    voiced: Any
    level_db: Any
    attack: Any


_STEPS = 5  # pitch bins per semitone
_JUMP, _GLIDE = 0.35, 0.04


def _path(cost: Any) -> Any:
    """Cheapest path through `cost[frame, bin]`: gliding costs by distance, a jump anywhere costs `_JUMP`."""
    count, bins = cost.shape
    reach = int(_JUMP / _GLIDE)
    came = np.zeros((count, bins), dtype=np.int32)
    total = cost[0].copy()
    index = np.arange(bins)
    # Each destination has the same neighbours in every frame. Keep shifts
    # in ascending order so argmin picks the same origin for tied glides.
    shifts = np.arange(-reach, reach + 1)
    source = np.clip(index[:, None] + shifts, 0, bins - 1)
    # Match the scalar promotion of total[source] + Python float, including
    # float32 ties. Production paths through follow() use float64.
    fees = (np.abs(shifts) * _GLIDE).astype(np.result_type(total, _GLIDE), copy=False)
    for t in range(1, count):
        best = int(total.argmin())
        jump = total[best] + _JUMP
        glide = total[source] + fees
        choice = glide.argmin(axis=1)
        local = glide[index, choice]
        better = local < jump  # Equal cost favours the jump.
        came[t] = np.where(better, source[index, choice], best)
        total = np.where(better, local, jump) + cost[t]
    out = np.empty(count, dtype=np.int32)
    out[-1] = int(total.argmin())
    for t in range(count - 1, 0, -1):
        out[t - 1] = came[t, out[t]]
    return out


def follow(x: Any) -> Track:
    """Pitch, voicing, level and attacks of a mono signal at `RATE`."""
    x = np.asarray(x)
    if not len(x) or not np.all(np.isfinite(x)):
        raise ValueError("audio contains non-finite or empty samples")
    x = signal.sosfilt(signal.butter(2, 50.0, "hp", fs=RATE, output="sos"), x)
    yin = _yin(x)
    low, high = 12.0 * math.log2(_LOW_HZ / 440.0) + 69.0, 12.0 * math.log2(_HIGH_HZ / 440.0) + 69.0
    grid = np.arange(low, high, 1.0 / _STEPS)
    lag = RATE / (440.0 * 2.0 ** ((grid - 69.0) / 12.0))
    first = lag.astype(int)
    part = lag - first
    # Short lags are coarser than the grid, so read between them; long ones are finer, so look around.
    dips = np.minimum(yin[:, first] * (1.0 - part) + yin[:, first + 1] * part, yin[:, np.round(lag).astype(int)])
    dips = np.minimum(dips, 1.0)
    path = _path(dips + 0.012 * (grid[-1] - grid) / 12.0)
    at = np.arange(len(yin))
    best = np.round(lag[path]).astype(int)
    around = best[:, None] + np.arange(-3, 4)
    around = np.clip(around, 1, yin.shape[1] - 2)
    best = around[at, yin[at[:, None], around].argmin(axis=1)]
    a, b, c = yin[at, best - 1], yin[at, best], yin[at, best + 1]
    bend = a - 2.0 * b + c
    fine = best + np.where(np.abs(bend) > 1e-9, 0.5 * (a - c) / np.where(np.abs(bend) > 1e-9, bend, 1.0), 0.0).clip(-0.5, 0.5)
    pitch = 69.0 + 12.0 * np.log2(RATE / fine / 440.0)
    size = 512
    power = (_frames(x, size) ** 2).mean(axis=1)
    level = 10.0 * np.log10(np.maximum(power, 1e-10))
    loud = np.percentile(level, 95)
    voiced = np.clip((0.45 - b) / 0.3, 0.0, 1.0) * np.clip((level - loud + 38.0) / 10.0, 0.0, 1.0)
    return Track(pitch, voiced, level, _attacks(x))


def _weights(count: int, low_hz: float, high_hz: float, size: int = 1024) -> Any:
    """`count` triangular bands evenly spaced to the ear, as columns over the bins of a spectrum."""
    mel = np.linspace(2595.0 * math.log10(1.0 + low_hz / 700.0), 2595.0 * math.log10(1.0 + high_hz / 700.0), count + 2)
    edges = 700.0 * (10.0 ** (mel / 2595.0) - 1.0) * size / RATE
    return np.stack([np.interp(np.arange(size // 2 + 1), edges[i:i + 3], [0.0, 1.0, 0.0]) for i in range(count)], axis=1)


def _attacks(x: Any) -> Any:
    """How much louder the spectrum gets at the peaks of its rise, in dB; 0 between them."""
    bands = np.abs(fft.rfft(_frames(x, 1024) * np.hanning(1024), axis=1)) @ _weights(40, 80.0, 9000.0)
    bands = 20.0 * np.log10(bands / max(1e-9, np.percentile(bands, 98)) + 0.004)
    before = np.pad(bands, ((3, 0), (0, 0)), mode="edge")[:-3]
    # The loudest neighbour before counts, so a glide or vibrato is no attack.
    before = np.max(np.stack([np.roll(before, k, axis=1) for k in (-1, 0, 1)]), axis=0)
    rise = np.maximum(bands - before, 0.0).mean(axis=1)
    rise = np.pad(rise, (0, 1))[1:]
    around = signal.windows.hann(5)
    rise = np.convolve(rise, around / around.sum(), "same")
    peaks = rise >= np.max(np.stack([np.roll(rise, k) for k in range(-4, 5)]), axis=0)
    return np.where(peaks, rise, 0.0)


# --- notes --------------------------------------------------------------------------------------


@dataclass(frozen=True)
class Taste:
    """How easily a pitch track falls apart into notes; fitted to 80 sung and hummed takes with known notes."""

    change: float = 2.6  # cost of starting a new note with no audible attack
    attack: float = 3.0  # how much of that a full attack takes away
    full_attack_db: float = 6.0
    spread: float = 1.9  # semitones off the note that count as fully wrong
    most: float = 1.0  # cost of a frame that is fully wrong
    silent: float = 0.7  # cost of calling a voiced frame silence
    held: float = 0.9  # cost of holding a note through an unvoiced frame
    stop: float = 0.6  # cost of falling silent
    shortest_s: float = 0.06


_CLEAR = 0.3
_EARLY_S = 0.021  # the analysis window hears a note this much after it starts


def _segments(track: Track, taste: Taste) -> list[tuple[int, int, int]]:
    """Runs of frames `(first, last + 1, state)`; two copies of every pitch let one follow itself."""
    if not len(track.pitch):
        return []
    low, high = math.floor(np.min(track.pitch)) - 1, math.ceil(np.max(track.pitch)) + 1
    grid = np.arange(low, high, 1.0 / 3.0)
    size = len(grid)
    off = np.minimum(np.abs(track.pitch[:, None] - grid) / taste.spread, 1.0) ** 2 * taste.most
    voiced = track.voiced[:, None]
    note = voiced * off + (1.0 - voiced) * taste.held
    cost = np.concatenate([note, note, voiced * taste.silent], axis=1)
    fee = taste.change - taste.attack * np.minimum(track.attack / taste.full_attack_db, 1.0)
    count, states = cost.shape
    came = np.zeros((count, states), dtype=np.int32)
    total = cost[0].copy()
    stay = np.arange(states)
    for t in range(1, count):
        order = total.argmin()
        fresh = total[order] + fee[t]
        jump = np.full(states, fresh)
        jump[-1] = total[order] + taste.stop
        moved = jump < total
        came[t] = np.where(moved, order, stay)
        total = np.where(moved, jump, total) + cost[t]
    state = int(total.argmin())
    out, last = [], count
    for t in range(count - 1, -1, -1):
        origin = int(came[t, state]) if t else -1
        if origin != state:
            out.append((t, last, state % size if state < 2 * size else -1))
            last, state = t, origin
    return [run for run in reversed(out) if run[2] >= 0]


def sung_notes(x: Any, taste: Taste | None = None) -> list[Sung]:
    """The notes of a hummed, sung or whistled mono signal at `RATE`."""
    x = np.asarray(x)
    if not np.all(np.isfinite(x)):
        raise ValueError("audio contains non-finite samples")
    return notes_of(follow(x), taste) if len(x) >= RATE // 5 and float(np.abs(x).max()) > 1e-4 else []


def notes_of(track: Track, taste: Taste | None = None) -> list[Sung]:
    taste = taste or Taste()
    loud = float(np.percentile(track.level_db, 95))
    out = []
    for first, last, _state in _segments(track, taste):
        clear = np.flatnonzero(track.voiced[first:last] > _CLEAR) + first
        if len(clear) * FRAME_S < taste.shortest_s:
            continue
        first, last = int(clear[0]), int(clear[-1]) + 1
        # People scoop into a note and fall out of it; its middle says what they meant.
        inside = clear[len(clear) // 10: max(len(clear) // 10 + 1, len(clear) - len(clear) // 8)]
        out.append(Sung(round(max(0.0, first * FRAME_S - _EARLY_S), 4), round(last * FRAME_S, 4), round(float(np.median(track.pitch[inside])), 3),
                        round(float(track.voiced[first:last].mean()), 3),
                        round(float(np.percentile(track.level_db[first:last], 80)) - loud, 1)))
    return out


# --- mouth drums --------------------------------------------------------------------------------


@dataclass(frozen=True)
class Tap:
    """A drum made with the mouth, a tap on the table: `drum` is kick, snare or hat, `level` is in dB below the loudest."""

    start: float
    drum: str
    sure: float = 1.0
    level: float = 0.0


_FINE = 128
_RISE_DB, _APART_S, _QUIET_DB = 6.0, 0.075, 30.0


def _power(x: Any, size: int) -> Any:
    return np.abs(fft.rfft(_frames(x, size, _FINE) * np.hanning(size), axis=1)) ** 2


def _starts(x: Any, level: Any) -> list[int]:
    """Frames where the sound jumps up in most of the spectrum."""
    bands = np.sqrt(_power(x, 1024) @ _weights(32, 30.0, 10500.0))
    bands = 20.0 * np.log10(bands / max(1e-9, np.percentile(bands, 99)) + 0.003)
    rise = np.maximum(bands - np.pad(bands, ((4, 0), (0, 0)), mode="edge")[:-4], 0.0).mean(axis=1)
    apart, quiet = round(_APART_S * RATE / _FINE), np.percentile(level, 98) - _QUIET_DB
    out: list[int] = []
    for i in np.flatnonzero(rise > _RISE_DB):
        if i < len(level) and rise[i] >= rise[max(0, i - apart): i + apart + 1].max() and level[i:i + 12].max() > quiet and (not out or i - out[-1] >= apart):
            out.append(int(i))
    return out


@lru_cache(maxsize=1)
def _drum_model() -> dict[str, Any]:
    raw = json.loads(Path(__file__).with_name("mouth_drums.json").read_text(encoding="utf-8"))
    names = sorted(raw["weights"])
    return {"names": names, "edges": raw["bands_hz"], "spread": np.array(raw["spread"]),
            "weights": np.array([raw["weights"][name] for name in names]), "bias": np.array([raw["bias"][name] for name in names])}


def _drum_shapes(x: Any, starts: list[int], edges: list[float]) -> Any:
    """Each hit as the spectrum of its first 50 ms, of what follows, and how long it rings."""
    power, hz = _power(x, 512), np.arange(257) * RATE / 512
    bands = np.stack([power[:, (hz >= low) & (hz < high)].sum(axis=1) for low, high in zip(edges, edges[1:], strict=False)], axis=1) + 1e-9
    out = []
    for i, after in zip(starts, [*(s - 2 for s in starts[1:]), starts[-1] + 70], strict=True):
        early, late = bands[i:i + 9].sum(axis=0), bands[i + 9:max(i + 12, min(after, i + 35))]
        late = late.mean(axis=0) if len(late) else bands[-1]
        total = bands[i:max(i + 12, min(after, i + 60))].sum(axis=1)
        ring = 10.0 * np.log10(total / total.max() + 1e-6)[int(total.argmax()):] < -18.0
        length = int(ring.argmax()) if ring.any() else len(ring)
        out.append([*10.0 * np.log10(early / early.sum() + 1e-4), *10.0 * np.log10(late / early.max() * 9.0 + 1e-4), length / 10.0])
    return np.array(out)


def drum_hits(x: Any) -> list[Tap]:
    """The hits of a beatboxed or tapped mono signal at `RATE`, each as a kick, a snare or a hat."""
    x = np.asarray(x)
    if not np.all(np.isfinite(x)):
        raise ValueError("audio contains non-finite samples")
    if len(x) < RATE // 10 or float(np.abs(x).max()) < 1e-4:
        return []
    level = 10.0 * np.log10(np.convolve(x ** 2, np.ones(256) / 256, "same")[::_FINE] + 1e-10)
    starts = [i for i in _starts(x, level) if i * _FINE < len(x) - 0.03 * RATE]
    if not starts:
        return []
    model = _drum_model()
    shapes = _drum_shapes(x, starts, model["edges"])
    # A mouth has its own kick, so every hit is also measured against the rest of the take...
    chance = np.concatenate([shapes, shapes - np.median(shapes, axis=0)], axis=1) @ model["weights"].T + model["bias"]
    chance -= np.logaddexp.reduce(chance, axis=1, keepdims=True)
    # ...and hits that sound alike are the same drum.
    scaled = shapes / model["spread"]
    alike = np.exp(-((scaled[:, None] - scaled[None]) ** 2).mean(axis=2) / 0.1)
    alike /= alike.sum(axis=1, keepdims=True)
    chance = np.exp(np.linalg.matrix_power(alike, 3) @ chance)
    chance /= chance.sum(axis=1, keepdims=True)
    peaks = np.array([level[i:i + 12].max() for i in starts])
    return [Tap(round(i * _FINE / RATE, 4), model["names"][int(row.argmax())], round(float(row.max()), 3), round(float(peak - peaks.max()), 1))
            for i, row, peak in zip(starts, chance, peaks, strict=True)]
