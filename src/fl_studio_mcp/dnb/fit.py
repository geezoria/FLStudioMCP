"""Put what was hummed, tapped or heard on the grid: tempo, positions, tuning, key and chords.

People don't hum on the grid. Positions come from a shortest path that weighs how far a note is from
a grid line against how unusual that line is: beats are cheap, sixteenths between them are not.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

from .dsp import np
from .spec import STEPS, midi_of


@dataclass(frozen=True)
class Feel:
    """How precisely someone keeps time and which places of the beat they like."""

    spread_s: float  # how far off an attack usually is
    eighth: float  # cost of a note between two beats
    sixteenth: float  # cost of a note between two eighths
    beats: tuple[float, float, float, float] = (0.0, 0.3, 0.15, 0.3)

    def costs(self, beats: int = 4) -> Any:
        """Cost of every sixteenth of a bar."""
        strong = self.beats if beats == 4 else (0.0, *[0.3] * (beats - 1))
        return np.array([strong[i // 4] + (0.0, self.sixteenth, self.eighth, self.sixteenth)[i % 4] for i in range(4 * beats)])


SUNG, TAPPED = Feel(0.045, 0.7, 1.0), Feel(0.025, 0.25, 0.6)


# --- positions ----------------------------------------------------------------------------------


@dataclass(frozen=True)
class Pulse:
    """`steps[i]` is the sixteenth of note `i` counted from the first bar line; `beat_s` is what one beat lasted."""

    steps: tuple[int, ...]
    beat_s: float
    beats: int  # per bar
    cost: float  # per note: how badly the notes fit


_BEATS_S = (0.29, 1.0)
_USUAL_BEAT_S, _BEAT_SPREAD = 0.56, 0.4
_FASTER = 3.5  # cost of a tempo step of 2.5 % between two notes
_LOOSE, _FAR = 0.025, 0.16  # how much of a gap may be wrong; what a gap costs each time it doubles


def free(starts: Sequence[float], lengths: Sequence[float], feel: Feel = SUNG, beats: int = 4, homes: Any = None) -> Pulse:
    """Tempo and positions of notes nobody counted in. The tempo may drift.

    `homes[i][n]` is what it costs note `i` to be on the nth sixteenth of the bar, on top of the feel.
    """
    if len(starts) < 2:
        return Pulse(tuple(0 for _ in starts), 60.0 / 87.0, beats, 0.0)
    period = np.geomspace(*_BEATS_S, 51) / 4.0
    cycle, longest = 4 * beats, 48
    places = feel.costs(beats)
    back = (np.arange(cycle)[:, None] - np.arange(1, longest + 1)) % cycle
    count = np.arange(1, longest + 1)
    likely = (np.log2(4.0 * period / _USUAL_BEAT_S) / _BEAT_SPREAD) ** 2 / 2.0
    # A long note wants a strong place.
    weight = _emphasis(lengths)
    costs = weight[:, None] * places + (0.0 if homes is None else np.asarray(homes))
    total = likely[:, None] + costs[0]
    came: list[tuple[Any, Any]] = []
    for i in range(1, len(starts)):
        off = starts[i] - starts[i - 1] - count * period[:, None]
        apart = off ** 2 / (2.0 * (2.0 * feel.spread_s ** 2 + (_LOOSE * count * period[:, None]) ** 2)) + _FAR * np.log2(count)
        options = []
        for turn in (0, -1, 1):
            before = np.full_like(total, np.inf)
            before[max(0, -turn):len(period) - max(0, turn)] = total[max(0, turn):len(period) + min(0, turn)]
            options.append(before[:, back] + apart[:, None, :] + _FASTER * abs(turn))
        every = np.concatenate(options, axis=2)
        pick = every.argmin(axis=2)
        came.append((pick % longest + 1, np.array((0, -1, 1))[pick // longest]))
        total = np.take_along_axis(every, pick[:, :, None], axis=2)[:, :, 0] + costs[i]
    at, place = np.unravel_index(int(total.argmin()), total.shape)
    cost = float(total.min()) / len(starts)
    back_steps, used = [int(place)], [float(period[at])]
    for counts, turns in reversed(came):
        step, turn = int(counts[at, place]), int(turns[at, place])
        at, place = at + turn, (place - step) % cycle
        back_steps.append(back_steps[-1] - step)
        used.append(float(period[at]))
    steps = [step - back_steps[-1] + int(place) for step in reversed(back_steps)]
    return Pulse(tuple(steps), 4.0 * float(np.median(used)), beats, cost)


_CLEARLY = 0.013  # how much better per note a tune must fit three beats to be a waltz


def pulse(starts: Sequence[float], lengths: Sequence[float], feel: Feel = SUNG) -> Pulse:
    """`free` in 4/4, or in 3/4 if that explains the notes better."""
    four, three = (free(starts, lengths, feel, beats) for beats in (4, 3))
    return three if len(starts) > 5 and three.cost < four.cost - _CLEARLY else four


def _emphasis(lengths: Sequence[float]) -> Any:
    size = np.asarray(lengths, dtype=float)
    return 0.6 + 0.8 * np.clip(size / max(1e-6, 2.0 * float(np.median(size))), 0.0, 1.0)


def counted(starts: Sequence[float], step_s: float, feel: Feel = SUNG, *, finest: int = 1, lengths: Sequence[float] | None = None,
            late_s: tuple[float, float] = (-0.12, 0.2)) -> tuple[list[int], float]:
    """Positions of notes that were played to a click or a loop, and how late the whole take was.

    `starts` count from the bar line, `step_s` is a sixteenth, `finest` keeps to every nth of them.
    """
    if not len(starts):
        return [], 0.0
    at = np.asarray(starts, dtype=float)
    weight = _emphasis(lengths if lengths is not None else [1.0] * len(at))[:, None]
    places, best = feel.costs(), (math.inf, 0.0, np.zeros(len(at), int))
    for late in np.arange(late_s[0], late_s[1] + 1e-9, 0.004):
        near = finest * (np.floor((at - late) / (step_s * finest)).astype(int)[:, None] + np.arange(-1, 3))
        cost = (at[:, None] - late - near * step_s) ** 2 / (2.0 * feel.spread_s ** 2) + weight * places[near % STEPS]
        pick = cost.argmin(axis=1)
        total = float(cost.min(axis=1).sum()) + (late / 0.08) ** 2 / 2.0
        if total < best[0]:
            best = (total, float(late), near[np.arange(len(at)), pick])
    return [int(step) for step in best[2]], round(best[1], 4)


# --- pitch --------------------------------------------------------------------------------------

_MAJOR_STEPS = (0, 2, 4, 5, 7, 9, 11)
LETTERS = ("C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B")
# Krumhansl and Kessler: how much each note of the scale belongs, major and minor.
_PROFILES = {"major": (6.35, 2.23, 3.48, 2.33, 4.38, 4.09, 2.52, 5.19, 2.39, 3.66, 2.29, 2.88),
             "minor": (6.33, 2.68, 3.52, 5.38, 2.60, 3.53, 2.54, 4.75, 3.98, 2.69, 3.34, 3.17)}
# Semitones a sung note is usually off, cost of a note outside the key, of a semitone of drift between two notes, of being out of tune.
_WOBBLE, _FOREIGN, _DRIFT, _FLAT = 0.35, 2.6, 6.0, 0.8


def scale_of(key: str) -> frozenset[int]:
    """The pitch classes of 'E minor' or 'C major'."""
    parts = str(key).split()
    if not parts:
        raise ValueError(f"key must be like 'E minor', got {key!r}")
    root = midi_of(parts[0][:2].strip().capitalize() + "4", "key") % 12
    return frozenset((root + (0 if "maj" in key.lower() else 3) + n) % 12 for n in _MAJOR_STEPS)


def relative(key: str) -> str:
    """The minor key with the same notes: 'C major' is 'A minor'."""
    parts = str(key).split()
    if not parts:
        raise ValueError(f"key must be like 'C major', got {key!r}")
    if "maj" not in key.lower():
        return key
    return f"{LETTERS[(midi_of(parts[0][:2].strip().capitalize() + '4', 'key') - 3) % 12]} minor"


@dataclass(frozen=True)
class Tuned:
    notes: tuple[int, ...]
    cents: int  # how far from concert pitch the singer was
    key: str
    sure: float  # how clearly the key beats the next one


def tuned(pitches: Sequence[float], lengths: Sequence[float], key: str | None = None) -> Tuned:
    """Round sung pitches to notes. Singers without a backing drift, so the tuning may move from note to note.

    With `key` the singer heard the track, so the tuning is taken as given.
    """
    midi, size = np.asarray(pitches, dtype=float), np.asarray(lengths, dtype=float)
    if not len(midi):
        return Tuned((), 0, key or "C minor", 0.0)
    weight = np.clip(size / max(1e-6, float(np.median(size))), 0.3, 2.0)
    offsets = np.arange(-0.6, 0.61, 0.05) if key is None else np.arange(-0.35, 0.36, 0.05)
    drift = np.abs(offsets[:, None] - offsets) * _DRIFT
    results = []
    for tonic in range(12) if key is None else (None,):
        scale = scale_of(key) if key is not None else frozenset((tonic + n) % 12 for n in _MAJOR_STEPS)
        inside = np.array([i % 12 in scale for i in range(128)])
        total, came, notes = np.abs(offsets) * (_FLAT if key is None else 4.0), [], []
        for pitch, much in zip(midi, weight, strict=True):
            near = np.clip(np.floor(pitch - offsets).astype(int)[:, None] + np.arange(-1, 3), 0, 127)
            cost = much * (((pitch - offsets)[:, None] - near) / _WOBBLE) ** 2 / 2.0 + _FOREIGN * ~inside[near]
            pick = cost.argmin(axis=1)
            notes.append(near[np.arange(len(offsets)), pick])
            step = total[None, :] + drift
            came.append(step.argmin(axis=1))
            total = step.min(axis=1) + cost.min(axis=1)
        at, path = int(total.argmin()), []
        for origin, row in zip(reversed(came), reversed(notes), strict=True):
            path.append((int(row[at]), float(offsets[at])))
            at = int(origin[at])
        results.append((float(total.min()), path[::-1]))
    cost, path = min(results, key=lambda item: item[0])
    found = [note for note, _ in path]
    named, sure = (key, 1.0) if key is not None else key_of(found, lengths)
    return Tuned(tuple(found), round(100 * float(np.median([offset for _, offset in path]))), named, sure)


def key_of(notes: Sequence[int], lengths: Sequence[float]) -> tuple[str, float]:
    """The key of a melody: which notes it holds, where it starts and, above all, where it ends."""
    if not notes:
        return "C minor", 0.0
    held = np.zeros(12)
    for note, size in zip(notes, lengths, strict=True):
        held[note % 12] += size
    held /= max(1e-9, held.sum())
    held[notes[-1] % 12] += 0.15
    held[notes[0] % 12] += 0.05
    return key_of_chroma(held)


def key_of_chroma(held: Any) -> tuple[str, float]:
    arr = np.asarray(held, dtype=float)
    if arr.shape != (12,) or not np.all(np.isfinite(arr)) or float(np.std(arr)) < 1e-12:
        return "C minor", 0.0
    scores = sorted(((float(np.corrcoef(np.roll(profile, tonic), arr)[0, 1]), f"{LETTERS[tonic]} {mode}")
                     for mode, profile in _PROFILES.items() for tonic in range(12)), reverse=True)
    return scores[0][1], round(scores[0][0] - scores[1][0], 3)
