"""What a track can use of a recorded voice: the phrases of a hook, a shout before the drop, syllables to play.

Everything it finds has one form, `{"length": 16ths, "warp": [[16th, second], ...], "db": level}`: a stretch
of the recording pinned to the grid of the track, which `singing` plays at any tempo and in any key.
"""

from __future__ import annotations

import bisect
import math
import statistics
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from . import listen, singing
from .dsp import SR, np, read_audio
from .spec import STEPS
from .theme import EVEN
from .voices import PEAK_DB

CHOPS = 3

_FRAME_S = 0.01
_BREATH_S, _WORD_S = 0.25, 0.09  # a rest that ends a phrase, and one that ends a word
_SAID_DB, _FAINT_DB, _TAIL_DB = 24.0, 16.0, 36.0  # under the loud words: still a word, too faint to matter, gone
_LONGEST_TAIL_S, _EARLY_S = 0.3, 0.03
_PICKUP = 8  # 16ths before the first bar a phrase may start and still belong to it
_TRACES_DB = 26.0  # this much under its song is no voice, it is what a separator leaves over
_SHOUT = (2, 16)  # 16ths
_CHOP_S = (0.1, 0.36)
_LOUD_DB = -13.0  # what a phrase measures while somebody sings


@dataclass(frozen=True)
class Clock:
    """Where a recording is in the track: the 16ths and the seconds they are heard at. It goes on at both ends."""

    steps: tuple[float, ...]
    seconds: tuple[float, ...]
    rests: tuple[float, ...] = ()  # moments where the track waits for the recording to go on

    @staticmethod
    def even(step_s: float, start_s: float = 0.0) -> Clock:
        return Clock((0.0, 1.0), (start_s, start_s + step_s))

    @staticmethod
    def of_bars(bar_s: Sequence[float], first: int, wide: int = 1, short: Sequence[tuple[int, float]] = ()) -> Clock:
        """Bars that start at `bar_s`, counted from bar `first`; each one is `wide` bars of the track.

        `short` are bars the song cuts off and which share of them it plays; the track rests for the rest.
        """
        long = statistics.median(b - a for a, b in zip(bar_s, bar_s[1:], strict=False)) if len(bar_s) > 1 else 2.0
        starts = [*bar_s, bar_s[-1] + long]
        cut = [(bar + share, starts[bar + 1]) for bar, share in short]
        pins = sorted([*enumerate(starts), *cut])
        return Clock(tuple((bar - first) * wide * STEPS for bar, _ in pins), tuple(second for _, second in pins), tuple(second for _, second in cut))

    def step(self, second: float) -> float:
        return _along(second, self.seconds, self.steps)

    def second(self, step: float) -> float:
        return _along(step, self.steps, self.seconds)

    def cut(self, runs: Sequence[tuple[float, float]]) -> list[tuple[float, float]]:
        """Stretches in seconds, in two wherever the track rests."""
        out = []
        for a, b in runs:
            edges = [a, *(rest for rest in self.rests if a < rest < b), b]
            # Just after a rest is the next bar, the moment itself is the end of this one.
            out += [(start + 1e-6 * (start in self.rests), end) for start, end in zip(edges, edges[1:], strict=False)]
        return out


def _along(at: float, xs: Sequence[float], ys: Sequence[float]) -> float:
    i = min(max(1, bisect.bisect_left(xs, at)), len(xs) - 1)
    return ys[i - 1] + (at - xs[i - 1]) * (ys[i] - ys[i - 1]) / (xs[i] - xs[i - 1])


def pick(file: str | Path, clock: Clock, bars: int) -> dict[str, Any]:
    """The voice of `bars` bars of the track from step 0 of `clock` on: `{"lines", "shout", "chops"}`.

    The shout may come from anywhere in the recording. Chops say which note they are, `midi`.
    """
    x = listen.mono(file)
    if not len(x) or np.abs(x).max() < 1e-3:
        return {}
    level = _levels(x)
    words = clock.cut(_runs(level, _WORD_S))
    if not words:
        return {}
    phrases = clock.cut(_joined(words, _BREATH_S))
    size = bars * STEPS
    hook = [part for phrase in phrases if (part := _inside(phrase, words, clock, size))]
    out: dict[str, Any] = {"lines": [_piece(file, clock, a, b) for a, b in hook]}
    for (a, _), line in zip(hook, out["lines"], strict=True):
        line["at"] = _first(clock, a)
    if shout := _shout(level, words, clock, hook):
        out["shout"] = _piece(file, clock, *shout)
    # Syllables come from the hook, or from where the voice is strongest when the part has no words.
    around = hook or [max(phrases, key=lambda p: float(level[_frame(p[0]):_frame(p[1])].mean()) * 0.1 + min(4.0, p[1] - p[0]))]
    out["chops"] = [_syllable(file, clock, *note) for note in _syllables(x, around)]
    return {name: found for name, found in out.items() if found}


def sings(voice: str | Path, song: str | Path) -> bool:
    """Whether there is a voice in what was separated from `song`; an instrumental leaves some traces too."""
    loud = [float(np.percentile(_power(listen.mono(file)), 99)) for file in (voice, song)]
    return loud[0] > loud[1] - _TRACES_DB


def words(x: Any) -> list[tuple[float, float]]:
    """Where words start and end, in seconds of a mono signal at `listen.RATE`."""
    return _runs(_levels(x), _WORD_S)


# --- where somebody sings -----------------------------------------------------------------------


def _frame(second: float) -> int:
    return round(second / _FRAME_S)


def _power(x: Any) -> Any:
    """Level every 10 ms in dB."""
    hop, size = round(_FRAME_S * listen.RATE), round(0.03 * listen.RATE)
    power = np.cumsum(np.pad(x, (1, 0)) ** 2)
    starts = np.clip(np.arange(0, len(x), hop)[:, None] + np.array([-size // 2, size // 2]), 0, len(x))
    return 10.0 * np.log10((power[starts[:, 1]] - power[starts[:, 0]]) / size + 1e-10)


def _levels(x: Any) -> Any:
    """Loudness every 10 ms in dB, 0 = the loud words."""
    level = _power(x)
    heard = level[level > level.max() - 45.0]
    return level - float(np.percentile(heard, 90))


def _runs(level: Any, rest_s: float) -> list[tuple[float, float]]:
    """Stretches of singing in seconds, apart by at least `rest_s`, with their tails."""
    edges = np.flatnonzero(np.diff(np.concatenate([[0], (level > -_SAID_DB).astype(int), [0]]))).tolist()
    runs = _joined([(a * _FRAME_S, b * _FRAME_S) for a, b in zip(edges[::2], edges[1::2], strict=True)], rest_s)
    out = []
    for i, (a, b) in enumerate(runs):
        if b - a < 0.06 or level[_frame(a):_frame(b)].max() < -_FAINT_DB:
            continue
        free = runs[i + 1][0] if i + 1 < len(runs) else math.inf
        end = _frame(b)
        while end < len(level) and level[end] > -_TAIL_DB and end * _FRAME_S < min(b + _LONGEST_TAIL_S, free - _EARLY_S):
            end += 1
        out.append((max(0.0, a - _EARLY_S), end * _FRAME_S))
    return out


def _joined(runs: Sequence[tuple[float, float]], rest_s: float) -> list[tuple[float, float]]:
    out: list[tuple[float, float]] = []
    for a, b in runs:
        if out and a - out[-1][1] < rest_s:
            out[-1] = (out[-1][0], b)
        else:
            out.append((a, b))
    return out


def _inside(phrase: tuple[float, float], words: Sequence[tuple[float, float]], clock: Clock, size: int) -> tuple[float, float] | None:
    """The part of a phrase that belongs to steps 0 to `size`: whole words, and the last one may ring on."""
    a, b = phrase
    first, last = clock.step(a), clock.step(b)
    if first < -_PICKUP:
        # It began in the part before. What it says in this one is kept from the first new word on.
        later = [start for start, end in words if a < start < b and clock.step(start) >= -2 and clock.step(end) > 0]
        if not later:
            return None
        a, first = later[0], clock.step(later[0])
    if first >= size - 1 or (last > size and size - first < min(_PICKUP, 0.5 * (last - first))):
        return None  # The last words lead into the part after this one.
    b = min(b, clock.second(size + _PICKUP))
    return (a, b) if b - a >= 0.12 else None


def _shout(level: Any, words: Sequence[tuple[float, float]], clock: Clock, hook: Sequence[tuple[float, float]]) -> tuple[float, float] | None:
    """A loud word or a few with air around them, best from the hook itself, or else the last words of a line."""
    groups = clock.cut(_joined(words, 0.14))
    known = [(a, b, a - groups[i - 1][1] if i else 1.0, groups[i + 1][0] - b if i + 1 < len(groups) else 1.0) for i, (a, b) in enumerate(groups)]
    known += [(cut, b, 0.0, 1.0) for a, b in hook if (cut := _last_words(level, a, b, clock)) is not None]
    best, found = -12.0, None
    for a, b, before, after in known:
        length = clock.step(b) - clock.step(a)
        if not _SHOUT[0] <= length <= _SHOUT[1]:
            continue
        score = float(np.percentile(level[_frame(a):_frame(b)], 75)) + 3.0 * min(1.0, before) + 1.5 * min(1.0, after) \
            - 1.5 * abs(math.log2(length / 6.0)) + 1.5 * any(start - 0.01 <= a < end for start, end in hook)
        if score > best:
            best, found = score, (a, b)
    return found


def _last_words(level: Any, a: float, b: float, clock: Clock) -> float | None:
    """Where to cut the end off a line sung in one breath: at the deepest dip between two syllables."""
    end = clock.step(b)
    first, last = (_frame(max(a, clock.second(end - steps))) for steps in (12, 4))
    best, found = 3.0, None
    for at in range(first, last):
        before, after = level[max(0, at - 15):at], level[at + 1:at + 16]
        depth = min(before.max(initial=-90.0), after.max(initial=-90.0)) - level[at]
        if depth > best:
            best, found = depth, at * _FRAME_S - _EARLY_S
    return found


def _syllables(x: Any, around: Sequence[tuple[float, float]]) -> list[tuple[float, float, float]]:
    """Up to `CHOPS` notes that start clearly and stand still, `(start, end, midi)`, each at another pitch."""
    start, end = around[0][0], around[-1][1]
    mine = x[int(start * listen.RATE):int(end * listen.RATE) + 1]
    track = listen.follow(mine)
    rows = []
    for note in listen.notes_of(track):
        a, b = (int(at / listen.FRAME_S) for at in (note.start, note.end))
        if note.end - note.start < _CHOP_S[0]:
            continue
        still = float(np.std(track.pitch[a + (b - a) // 4:b - (b - a) // 8 + 1]))
        score = note.sure + 0.06 * max(-12.0, note.level) + 0.08 * min(8.0, float(track.attack[max(0, a - 2):a + 5].max())) \
            + min(0.4, note.end - note.start) - 0.4 * min(1.0, still)
        rows.append((score, float(start + note.start), float(start + min(note.end, note.start + _CHOP_S[1])), float(note.midi)))
    out: list[tuple[float, float, float]] = []
    for _, a, b, midi in sorted(rows, reverse=True):
        if len(out) < CHOPS and all(round(midi) != round(other[2]) for other in out):
            out.append((a, b, midi))
    return out


# --- as part of a track -------------------------------------------------------------------------


def _first(clock: Clock, second: float) -> int:
    """The 16th a sound starts in, for a stretch that begins `_EARLY_S` before the sound."""
    return math.floor(clock.step(second + 1.5 * _EARLY_S) + 0.1)


def _piece(file: str | Path, clock: Clock, a: float, b: float) -> dict[str, Any]:
    """A stretch of the recording from the 16th it starts in, in time with every beat."""
    at, end = _first(clock, a), math.ceil(clock.step(b) - 0.2)
    start, stop = max(clock.second(at), 0.0), clock.second(end)
    pins = [[step - at, second] for step, second in zip(clock.steps, clock.seconds, strict=True) if at < step < end and start < second < stop]
    warp = [[0, start], *pins, [end - at, stop]]
    return {"length": end - at, "warp": [[round(step, 3), round(second, 4)] for step, second in warp], "db": _db(file, a, b)}


def _syllable(file: str | Path, clock: Clock, a: float, b: float, midi: float) -> dict[str, Any]:
    """A note cut out as it was sung."""
    a, b = max(clock.cut([(a, b)]), key=lambda run: run[1] - run[0])
    a = max(0.0, a - 0.015)
    length = round(float(clock.step(b) - clock.step(a)), 3)
    return {"length": max(1, round(length)), "warp": [[0, round(a, 4)], [length, round(b, 4)]], "db": _db(file, a, b), "midi": round(midi, 2)}


def _db(file: str | Path, a: float, b: float) -> float:
    """What makes a stretch as loud as all others once it is evened out and its peak is where every sample's is."""
    x = singing.evened(read_audio(file, a, b - a), EVEN)
    size = SR // 20
    count = max(1, len(x) // size)
    power = (x[:count * size] ** 2).mean(axis=1).reshape(count, -1).mean(axis=1) if len(x) >= size else (x ** 2).mean(keepdims=True)
    said = power[power > power.max() * 0.03]
    loud = 10.0 * math.log10(float(said.mean()) + 1e-10) - 20.0 * math.log10(float(np.abs(x).max()) + 1e-9) + PEAK_DB
    return round(min(12.0, max(-12.0, _LOUD_DB - loud)), 1)
