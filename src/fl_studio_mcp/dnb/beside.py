"""A finished track next to one of ours: the bars where it does the same, as a loop that takes the place of ours.

Switching between the two is only worth something when nothing else changes. So the loop has as many
bars as ours and starts on the same beat, and it runs at our tempo when that is near its own.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from itertools import groupby
from pathlib import Path
from typing import Any, NamedTuple

from .dsp import SR, np, read_audio, signal
from .spec import Song

# As far as a deck's pitch fader goes. Beyond that the track would no longer sound like itself.
_NEAR = 0.08
_JOIN_S = 0.01
_KINDS = {"intro": "intro", "drums": "drums", "build": "build", "drop": "drop", "break": "breakdown", "breakdown": "breakdown",
          "outro": "outro", "ending": "outro"}
_CALM = ("intro", "breakdown", "outro")


class _Run(NamedTuple):
    """Sections of one kind that follow each other, in bars from 0."""

    kind: str
    start: int
    bars: int


def facts(file: str | Path) -> dict[str, Any]:
    """What is worth keeping of a finished track: where its bars are, how loud it is and what its parts are."""
    from .compare import heard
    from .reference import sections_of

    reading, loudness = heard(file)
    grid = reading.grid
    return {"bpm": round(grid.bpm, 3), "start_s": round(grid.start_s, 4), "bars": grid.bars, "lufs": round(loudness["integrated_lufs"], 1),
            "parts": [{"name": s.name, "kind": s.kind, "start": s.start, "bars": s.bars} for s in sections_of(reading)]}


def _kind(song: Song, i: int) -> str:
    section = song.sections[i]
    if named := _KINDS.get(section.name.split(" ")[0].lower()):
        return named
    drums, sub = (any(cell is not None for cell in section.layers.get(layer, ())) for layer in ("drums", "sub"))
    return "drop" if drums and sub else "drums" if drums else "breakdown"


def _runs(parts: Sequence[tuple[str, int, int]]) -> list[_Run]:
    out = []
    for kind, group in groupby((p for p in parts if p[2] > 0), key=lambda part: part[0]):
        them = list(group)
        out.append(_Run(kind, them[0][1], sum(bars for _, _, bars in them)))
    return out


def _alike(kind: str, runs: Sequence[_Run]) -> list[_Run]:
    """The runs of this kind; or else those that come closest to it."""
    near = _CALM if kind in _CALM else ("drums", "build") if kind in ("drums", "build") else (kind,)
    return [run for run in runs if run.kind == kind] or [run for run in runs if run.kind in near]


def bars_for(song: Song, names: Sequence[str] | None, track: Mapping[str, Any], first: int | None = None) -> list[int]:
    """For every bar of ours in the sections `names` (None: all), the bar of `track` to hear in its place.

    The second drop is held against the second drop. `first`: from this bar on instead, whatever is there.
    """
    if int(track["bars"]) <= 0:
        raise ValueError(f"track must have at least 1 bar, got {track['bars']!r}")
    chosen = [i for i, section in enumerate(song.sections) if names is None or section.name in names]
    if first is not None:
        count = sum(song.sections[i].bars for i in chosen)
        first = max(0, min(first, track["bars"] - count))
        return [(first + n) % track["bars"] for n in range(count)]
    kinds = [_kind(song, i) for i in range(len(song.sections))]
    ours = _runs([(kind, s.start, s.bars) for kind, s in zip(kinds, song.sections, strict=True)])
    theirs = _runs([(part["kind"], part["start"], part["bars"]) for part in track["parts"]])
    out: list[int] = []
    for i in chosen:
        section, kind = song.sections[i], kinds[i]
        same = [run for run in ours if run.kind == kind]
        turn = next(n for n, run in enumerate(same) if run.start <= section.start < run.start + run.bars)
        if found := _alike(kind, theirs):
            there, here = found[min(turn, len(found) - 1)], same[turn]
            offset = section.start - here.start
            if kind == "build":
                offset += there.bars - here.bars  # Both have to end in the drop.
            out += [there.start + (offset + n) % there.bars for n in range(section.bars)]
        else:
            start = round(section.start / song.bars * track["bars"] / 4) * 4
            out += [(start + n) % track["bars"] for n in range(section.bars)]
    return out


def stretches(bars: Sequence[int]) -> list[dict[str, int]]:
    """Bars in a row, as `{"first", "bars"}`."""
    out: list[dict[str, int]] = []
    for bar in bars:
        if out and bar == out[-1]["first"] + out[-1]["bars"]:
            out[-1]["bars"] += 1
        else:
            out.append({"first": bar, "bars": 1})
    return out


def loop(file: str | Path, track: Mapping[str, Any], bars: Sequence[int], bpm: float) -> tuple[Any, float]:
    """These bars of the track one after the other, and how long they are in seconds. Its end goes on in its start."""
    if track["bpm"] <= 0 or bpm <= 0:
        raise ValueError("bpm must be positive")
    if not bars:
        return np.zeros((0, 2)), 0.0
    bar_s = 240.0 / track["bpm"]
    size = round(len(bars) * bar_s * SR)
    join = min(round(_JOIN_S * SR), size // 2)
    out, at = np.zeros((size, 2)), 0
    for stretch in stretches(bars):
        start = round((track["start_s"] + stretch["first"] * bar_s) * SR) - join
        stop = round((at + stretch["bars"]) * bar_s * SR)
        there = round(at * bar_s * SR) - join
        piece = _cut(file, start, stop - there)
        # Every piece comes in over the end of the one before; the first over the end of the last.
        if join:
            piece[:join] *= np.linspace(0.0, 1.0, join)[:, None]
            piece[-join:] *= np.linspace(1.0, 0.0, join)[:, None]
        if there < 0:
            # Split the wrap-around so a single-stretch loop accumulates both fade-in and fade-out at the seam.
            out[size + there:size] += piece[:-there]
            out[0:stop] += piece[-there:]
        else:
            out[there:stop] += piece
        at += stretch["bars"]
    if abs(bpm / track["bpm"] - 1.0) > _NEAR:
        return out, size / SR
    length_s = len(bars) * 240.0 / bpm
    wanted = round(length_s * SR)
    # In the frequency domain a stretch of sound is a loop already, so nothing is lost at its seam.
    return (out if wanted == size else signal.resample(out, wanted, axis=0)), length_s


def _cut(file: str | Path, start: int, count: int) -> Any:
    """Samples of a file from `start`, with silence where it has none."""
    out = np.zeros((count, 2))
    skip = max(0, -start)
    if skip < count:
        try:
            found = read_audio(file, (start + skip) / SR, (count - skip) / SR)[:count - skip]
        except ValueError as exc:
            if "has no usable audio" in str(exc):
                return out  # It ends before that.
            raise
        out[skip:skip + len(found)] = found
    return out
