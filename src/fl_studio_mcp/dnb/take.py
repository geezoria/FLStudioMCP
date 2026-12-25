"""A take: something hummed, tapped, growled into a microphone, as notes on the grid of a track.

`hear` listens to a recording and gives plain data that can be shown, edited and saved; `theme.of_take`
turns that into the part of a theme a track is written from.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

from . import fit, listen, vocals
from .dsp import np
from .spec import STEPS, bass_root
from .theme import SIZES, Line, Note, in_bass, in_lead, key_name, whole

KINDS = {
    "melody": "a hummed, sung or whistled tune",
    "bass": "a hummed bass line, in any octave",
    "drums": "a beat made with the mouth or tapped on the table: b/p = kick, k/p-sh = snare, ts = hat",
    "growl": "noises for the bass to copy: 'wob', 'yoi', 'rrao'",
    "voice": "a sung, rapped or shouted line that is heard in the track itself",
}
_DRUM_BARS, _GROWL_BARS, _GROWL_PARTS = 4, 2, 8
_LONGEST_S = 90.0
# Hums at drum & bass tempo move in eighths; slower counts leave room for sixteenths.
_EIGHTHS_ABOVE_BPM = 130.0
# A rest up to this many 16ths belongs to the note before it.
_HELD = {"melody": 2, "bass": 1}
_DRUM = {"kick": "kick", "snare": "snare", "hat": "top"}
# Where a kick and a snare are at home in a bar, and where they are not.
_HOMES = {"kick": {0: 1.0, 4: -0.6, 12: -0.6}, "snare": {4: 1.0, 12: 1.0, 8: 0.6, 0: -0.6}, "hat": {}}
# How much of the way a sung note moves to its 16th, and how much its neighbours may stretch for it.
_TIGHT, _STRETCH = 0.6, 0.25
# Notes are held: how many seconds the average moment of a voice belongs to one note. Talking has 0.06-0.15.
_SUNG_S = 0.16
_TUNED = 0.5  # how far a voice without a producer is pulled into tune
_STARTS = 0.8  # most people start on the first beat of a bar


@dataclass(frozen=True)
class Click:
    """What someone played along to: `at_s` is where a bar line falls in the recording, `bars` how long it was."""

    bpm: float
    at_s: float = 0.0
    bars: int | None = None

    def __post_init__(self) -> None:
        if isinstance(self.bpm, bool) or not isinstance(self.bpm, (int, float)) or not math.isfinite(self.bpm) or self.bpm <= 0:
            raise ValueError(f"click.bpm must be a positive number, got {self.bpm!r}")
        if isinstance(self.at_s, bool) or not isinstance(self.at_s, (int, float)) or not math.isfinite(self.at_s):
            raise ValueError(f"click.at_s must be a finite number, got {self.at_s!r}")
        if self.bars is not None and (isinstance(self.bars, bool) or not isinstance(self.bars, int) or self.bars < 1):
            raise ValueError(f"click.bars must be a positive whole number, got {self.bars!r}")


def hear(path: str | Path, kind: str, *, bpm: float = 174.0, key: str | None = None, click: Click | None = None,
         over_track: bool = False, start_s: float = 0.0, length_s: float | None = None) -> dict[str, Any]:
    """The notes, hits, noises or words of a recording, in 16ths of a track at `bpm`.

    Without `click` the tempo is taken from the recording. `key` is the key of the track: with
    `over_track` it played while they sang, otherwise the tune is moved into it. Without `key` the
    tune brings its own.
    """
    if kind not in KINDS:
        raise ValueError(f"kind must be one of {', '.join(KINDS)}, got {kind!r}")
    if isinstance(bpm, bool) or not isinstance(bpm, (int, float)) or not math.isfinite(bpm) or bpm <= 0:
        raise ValueError(f"bpm must be a positive number, got {bpm!r}")
    if isinstance(start_s, bool) or not isinstance(start_s, (int, float)) or not math.isfinite(start_s) or start_s < 0:
        raise ValueError(f"start_s must be a non-negative number, got {start_s!r}")
    if length_s is not None and (isinstance(length_s, bool) or not isinstance(length_s, (int, float)) or not math.isfinite(length_s) or length_s <= 0):
        raise ValueError(f"length_s must be a positive number, got {length_s!r}")
    span = min(float(length_s), _LONGEST_S) if length_s is not None else _LONGEST_S
    x = listen.mono(path, start_s, span)
    if len(x) < listen.RATE // 5 or not np.all(np.isfinite(x)) or float(np.abs(x).max()) < 1e-3:
        raise ValueError("the recording is silent; check which microphone is chosen and its level")
    if kind == "drums":
        return _beat(x, bpm, click)
    if kind == "growl":
        return _noises(x, bpm, click, start_s)
    if kind == "voice":
        return _voice(path, x, bpm, key, click, over_track, start_s)
    return _tune(x, kind, bpm, key, click, over_track)


# --- time ---------------------------------------------------------------------------------------


@dataclass(frozen=True)
class _Placed:
    steps: list[int]  # 16ths of the track from its bar line, the first one in the first bar
    step_s: float  # how long one of them was in the recording
    facts: dict[str, Any]
    bars: int | None = None


def _place(starts: Sequence[float], lengths: Sequence[float], bpm: float, click: Click | None, feel: fit.Feel,
           homes: Any = None) -> _Placed:
    placed = _along(starts, lengths, bpm, click, feel, homes)
    if click and click.bars:
        # Whatever comes before the bar line leads into the next round.
        size = click.bars * STEPS
        return replace(placed, steps=[step % size if step < size else -1 for step in placed.steps])
    return placed


def _along(starts: Sequence[float], lengths: Sequence[float], bpm: float, click: Click | None, feel: fit.Feel, homes: Any = None) -> _Placed:
    if click:
        step_s = 15.0 / click.bpm
        finest = 2 if feel is fit.SUNG and click.bpm >= _EIGHTHS_ABOVE_BPM else 1
        steps, late = fit.counted([s - click.at_s for s in starts], step_s, feel, finest=finest, lengths=lengths)
        return _Placed(steps, step_s, {"late_ms": round(1000 * late)}, click.bars)
    # Beats made with the mouth are in 4/4; three beats would only be a misreading.
    pulse = fit.pulse(starts, lengths, feel) if feel is fit.SUNG else fit.free(starts, lengths, feel, homes=homes)
    # A beat of the recording is a beat of the track or two, whichever changes the tempo less.
    beat = 60.0 / bpm
    wide = 2 if abs(math.log2(2.0 * beat / pulse.beat_s)) < abs(math.log2(beat / pulse.beat_s)) else 1
    steps = [_straight(step, pulse.beats) * wide for step in pulse.steps]
    first = steps[0] // STEPS * STEPS
    facts = {"heard_bpm": round(60.0 / pulse.beat_s, 1), "beats_per_bar": pulse.beats}
    return _Placed([step - first for step in steps], pulse.beat_s / 4 / wide, facts)


def _straight(step: int, beats: int) -> int:
    """A position in 3/4 as one in 4/4: the first beat of the bar lasts twice as long."""
    if beats != 3:
        return step
    bar, at = divmod(step, 12)
    return bar * STEPS + (2 * at if at < 4 else at + 4)


def _round(steps: Sequence[int], bars: int | None) -> tuple[int, int]:
    """How many bars notes need, and where to cut a pickup that makes them one bar too long.

    A last note on the bar line after the end closes a tune that is sung once. A loop goes on with its first note there."""
    if bars:
        return whole(bars), 0
    need = max(steps) // STEPS + 1
    if need - 1 in SIZES and steps[0] >= STEPS // 2 and any(step >= STEPS for step in steps):
        return need - 1, STEPS
    after = [step for step in steps if step >= (need - 1) * STEPS]
    if need - 1 in SIZES and len(after) == 1 and after[0] % STEPS < 4:
        return need - 1, 0
    return whole(need), 0


# --- tunes --------------------------------------------------------------------------------------


def _tune(x: Any, kind: str, bpm: float, key: str | None, click: Click | None, over_track: bool) -> dict[str, Any]:
    sung = listen.sung_notes(x)
    if not sung:
        raise ValueError("no notes heard; hum on 'da' or 'du', close to the microphone, one voice at a time")
    lengths = [n.end - n.start for n in sung]
    placed = _place([n.start for n in sung], lengths, bpm, click, fit.SUNG)
    known = key_name(key) if key else None
    tuned = fit.tuned([n.midi for n in sung], lengths, known if over_track else None)
    home, moved = fit.relative(tuned.key), 0
    if known:
        if not over_track:
            own = home if known.endswith("minor") else _major(tuned.key)
            moved = (bass_root(known) - bass_root(own) + 5) % 12 - 5
        home = known
    bars, cut = _round([step for step in placed.steps if step >= 0] or [0], placed.bars)
    size = bars * STEPS
    found: dict[int, dict[str, Any]] = {}
    for note, midi, step, seconds in zip(sung, tuned.notes, placed.steps, lengths, strict=True):
        if not 0 <= step < cut + size:
            continue
        step = (step - cut) % size
        one = {"step": step, "length": max(1, round(seconds / placed.step_s)), "midi": midi + moved, "sure": round(note.sure, 2)}
        # Two notes on one place: the longer one is what they meant.
        if step not in found or found[step]["length"] < one["length"]:
            found[step] = one
    if not found:
        raise ValueError("no notes heard inside the loop; start singing when it starts")
    notes = [found[step] for step in sorted(found)]
    for i, note in enumerate(notes):
        room = (notes[i + 1]["step"] if i + 1 < len(notes) else size) - note["step"]
        rest = room - note["length"]
        note["length"] = room if rest <= _HELD[kind] else note["length"]
    line = _octave(kind, Line(bars, tuple(Note(n["step"], n["length"], n["midi"]) for n in notes)))
    for note, put in zip(notes, line.notes, strict=True):
        note["midi"] = put.midi
    return {"kind": kind, "bars": bars, "key": home, "notes": notes,
            "heard": {**placed.facts, "key": tuned.key, "key_sure": tuned.sure, "cents_off": tuned.cents, **({"moved": moved} if moved else {})}}


def _major(key: str) -> str:
    """The major key with the same notes: 'A minor' is 'C major'."""
    return key if "maj" in key else f"{fit.LETTERS[(bass_root(key) + 3) % 12]} major"


def _octave(kind: str, line: Line) -> Line:
    return in_bass(line) if kind == "bass" else in_lead(line)


# --- a voice for the track itself ---------------------------------------------------------------


def _voice(path: str | Path, x: Any, bpm: float, key: str | None, click: Click | None, over_track: bool, start_s: float) -> dict[str, Any]:
    words = vocals.words(x)
    if not words:
        raise ValueError("no voice heard; sing, rap or shout close to the microphone")
    notes = listen.sung_notes(x)
    lengths = [n.end - n.start for n in notes]
    sung = sum(length ** 2 for length in lengths) > _SUNG_S * sum(b - a for a, b in words)
    marks = [(n.start, n.end) for n in notes] if sung else words
    starts = [a for a, _ in marks]
    if click or (sung and len(marks) >= 4):
        placed = _along(starts, [b - a for a, b in marks], bpm, click, fit.SUNG)
    else:
        # Nobody counts while they talk: it stays as fast as they said it.
        step_s = 15.0 / bpm
        placed = _Placed([round((a - starts[0]) / step_s) for a in starts], step_s, {})
    clock = _clock(starts, placed, start_s)
    bars, cut = _round([step for step in placed.steps if step >= 0] or [0], placed.bars)
    found = vocals.pick(path, replace(clock, steps=tuple(step - cut for step in clock.steps)), bars)
    if not found:
        raise ValueError("no voice heard inside the loop; start when it starts")
    out: dict[str, Any] = {"kind": "voice", "bars": bars, "voice": found, "heard": {**placed.facts, "sung": sung}}
    if sung:
        known = key_name(key) if key else None
        tuned = fit.tuned([n.midi for n in notes], lengths, known if over_track else None)
        out["key"] = known if known and over_track else _major(tuned.key) if known and known.endswith("major") else fit.relative(tuned.key)
        out["voice"] |= {"semitones": round(-tuned.cents / 100, 2), "tune": _TUNED}
        out["heard"] |= {"key": tuned.key, "key_sure": tuned.sure, "cents_off": tuned.cents}
    return out


def _clock(starts: Sequence[float], placed: _Placed, start_s: float) -> vocals.Clock:
    """Where a recording is in the track. Notes move most of the way to their 16ths, and what is between them goes along."""
    at = np.asarray(starts, dtype=float)
    late = np.asarray(placed.steps) * placed.step_s - at
    usual = np.array([np.median(late[max(0, i - 4):i + 5]) for i in range(len(late))])
    goal = (usual + _TIGHT * (late - usual)).tolist()
    for i in range(1, len(goal)):
        most = _STRETCH * float(at[i] - at[i - 1])
        goal[i] = min(max(goal[i], goal[i - 1] - most), goal[i - 1] + most)
    # Before the first note and after the last one it runs as it was sung.
    seconds = [float(at[0]) - 1.0, *at.tolist(), float(at[-1]) + 1.0]
    moved = [goal[0], *goal, goal[-1]]
    return vocals.Clock(tuple((a + by) / placed.step_s for a, by in zip(seconds, moved, strict=True)), tuple(start_s + a for a in seconds))


# --- drums --------------------------------------------------------------------------------------


def _beat(x: Any, bpm: float, click: Click | None) -> dict[str, Any]:
    taps = listen.drum_hits(x)
    if len(taps) < 2:
        raise ValueError("no beat heard; make short, clear sounds: b = kick, k = snare, ts = hat")
    # The kick and the snare carry the beat.
    placed = _place([t.start for t in taps], [1.0 if t.drum != "hat" else 0.4 for t in taps], bpm, click, fit.TAPPED, _homes(taps))
    steps = placed.steps
    bars, cut = _round([step for step in steps if step >= 0] or [0], placed.bars)
    size = min(bars, _DRUM_BARS) * STEPS
    found: dict[tuple[int, str], dict[str, Any]] = {}
    for tap, step in zip(taps, steps, strict=True):
        if step < 0 or not 0 <= step - cut < size:
            continue
        at = (step - cut, _DRUM[tap.drum])
        if at not in found or found[at]["db"] < tap.level:
            found[at] = {"step": at[0], "drum": at[1], "db": round(tap.level, 1), "sure": round(tap.sure, 2)}
    if not found:
        raise ValueError("no beat heard inside the loop; start when it starts")
    hits = [found[at] for at in sorted(found)]
    for drum in {hit["drum"] for hit in hits}:
        # Every drum has its own loudest hit: a hat from the mouth is never as loud as a kick.
        same = [hit for hit in hits if hit["drum"] == drum]
        top = max(hit["db"] for hit in same)
        for hit in same:
            hit["db"] = round(hit["db"] - top, 1)
    return {"kind": "drums", "bars": size // STEPS, "hits": hits, "heard": placed.facts}


def _homes(taps: Sequence[listen.Tap]) -> list[list[float]]:
    """What every place of the bar costs each hit; nobody counted, so this finds the bar line."""
    costs = [[-_HOMES[tap.drum].get(place, 0.0) for place in range(STEPS)] for tap in taps]
    costs[0][0] -= _STARTS
    return costs


# --- noises -------------------------------------------------------------------------------------


def _noises(x: Any, bpm: float, click: Click | None, start_s: float) -> dict[str, Any]:
    spans = _spans(x)
    placed = _place([a for a, _ in spans], [b - a for a, b in spans], bpm, click, fit.TAPPED)
    bars, cut = _round([step for step in placed.steps if step >= 0] or [0], placed.bars)
    size = min(bars, _GROWL_BARS) * STEPS
    parts: list[dict[str, Any]] = []
    for (a, b), step in zip(spans, placed.steps, strict=True):
        step -= cut
        if 0 <= step < size and not (parts and parts[-1]["step"] >= step):
            parts.append({"step": step, "length": max(1, round((b - a) / placed.step_s)), "start_s": round(start_s + a, 3), "length_s": round(b - a, 3)})
    parts = parts[:_GROWL_PARTS] or [{"step": 0, "length": 8, "start_s": round(start_s + spans[0][0], 3), "length_s": round(spans[0][1] - spans[0][0], 3)}]
    for i, part in enumerate(parts):
        part["length"] = min(part["length"], (parts[i + 1]["step"] if i + 1 < len(parts) else size) - part["step"])
    return {"kind": "growl", "bars": size // STEPS, "parts": parts, "heard": placed.facts}


def _spans(x: Any) -> list[tuple[float, float]]:
    """Where there is sound: runs within 26 dB of the loudest moment, split at short dips."""
    hop = listen.RATE // 100
    count = len(x) // hop
    level = np.sqrt((x[:count * hop].reshape(count, hop) ** 2).mean(axis=1) + 1e-12)
    level = np.convolve(level, np.hanning(5) / np.hanning(5).sum(), mode="same")
    loud = level > max(0.05 * float(level.max()), 3.0 * float(np.percentile(level, 5)) if count > 40 else 0.0)
    edges = np.flatnonzero(np.diff(np.concatenate([[0], loud.astype(int), [0]])))
    runs = [[int(a), int(b)] for a, b in zip(edges[::2], edges[1::2], strict=True)]
    joined: list[list[int]] = []
    for run in runs:
        if joined and run[0] - joined[-1][1] < 4:
            joined[-1][1] = run[1]
        else:
            joined.append(run)
    spans = [(a / 100.0, b / 100.0) for a, b in joined if b - a >= 6]
    return spans or [(0.0, len(x) / listen.RATE)]
