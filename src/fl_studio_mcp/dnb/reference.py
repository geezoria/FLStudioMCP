"""Turn a finished track into a track spec.

`analysis` hears what happens on every sixteenth. This module finds the form in it: bars that
repeat become patterns, stretches that behave alike become sections.
"""

from __future__ import annotations

import math
import re
from collections import Counter
from collections.abc import Callable, Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from . import analysis, voices
from .analysis import BALANCE, STEPS, Reading
from .dsp import SR, low_cut, np, read_audio
from .formants import listen
from .formants import say as mouth
from .kit import LIKE_DEFAULTS
from .spec import bass_root, load, note_name, shorten, tidy, token_line

_NAMES = "abcdefghijklmnopqrstuvwxyz"
_MAX_SECTION = 16


@dataclass(frozen=True)
class Span:
    """A section of the reference, in bars from 0."""

    name: str
    kind: str  # intro, drums, build, drop, breakdown or outro
    start: int
    bars: int

    @property
    def stop(self) -> int:
        return self.start + self.bars


# --- form ----------------------------------------------------------------------------------------


def per_bar(values: Any) -> Any:
    return np.asarray(values).reshape(-1, STEPS)


def character(r: Reading) -> dict[str, Any]:
    """Per bar: how drum-like, bass-heavy and talkative it is."""
    kick, snare = per_bar(r.kick) > -9.0, per_bar(r.snare) > -9.0
    return {
        "backbeat": (snare[:, 4] & snare[:, 12]).astype(float),
        "kicks": kick.sum(axis=1).astype(float),
        "sub": (per_bar(r.sub)[:, ::2] > 0).mean(axis=1),
        "growl": np.isfinite(per_bar(r.growl)[:, ::2]).mean(axis=1),
        "tops": (per_bar(r.top) > -9.5).sum(axis=1).astype(float),
    }


def kind_of(f: Mapping[str, Any], start: int, stop: int) -> str:
    """drop, drums or calm: what a stretch of bars is, from its `character`."""
    if f["backbeat"][start:stop].mean() >= 0.5:
        return "drop"
    return "drums" if f["kicks"][start:stop].mean() >= 0.6 or f["tops"][start:stop].mean() >= 4.0 else "calm"


def _boundary_cost(bar: int) -> float:
    for size, cost in ((16, 5.0), (8, 6.0), (4, 10.0), (2, 13.0)):
        if bar % size == 0:
            return cost
    return 40.0


def _segments(r: Reading, f: Mapping[str, Any]) -> list[tuple[int, int]]:
    """Cut the track where its character changes, preferably every 8 or 16 bars."""
    level = np.maximum(r.balance, -36.0)
    table = np.column_stack([level / 9.0, f["backbeat"] * 1.5, np.minimum(f["kicks"], 4) / 2.0, f["sub"], f["growl"], f["tops"] / 8.0])
    bars = len(table)
    total = np.concatenate([np.zeros((1, table.shape[1])), table.cumsum(axis=0)])
    square = np.concatenate([[0.0], (table ** 2).sum(axis=1).cumsum()])
    best, back = np.full(bars + 1, np.inf), np.zeros(bars + 1, dtype=int)
    best[0] = 0.0
    for stop in range(1, bars + 1):
        starts = np.arange(stop)
        spread = square[stop] - square[starts] - ((total[stop] - total[starts]) ** 2).sum(axis=1) / (stop - starts)
        cost = best[starts] + spread + (_boundary_cost(stop) if stop < bars else 0.0)
        back[stop] = int(cost.argmin())
        best[stop] = cost[back[stop]]
    cuts = [bars]
    while cuts[-1]:
        cuts.append(int(back[cuts[-1]]))
    cuts.reverse()
    return list(zip(cuts[:-1], cuts[1:], strict=True))


def sections_of(r: Reading) -> list[Span]:
    """The form of the track: intro, drums in, build, drops of up to 16 bars, breakdown, outro."""
    f = character(r)
    kinds: list[tuple[str, int, int]] = []
    for start, stop in _segments(r, f):
        kind = kind_of(f, start, stop)
        if kinds and kinds[-1][0] == kind == "drop":
            kinds[-1] = (kind, kinds[-1][1], stop)
        else:
            kinds.append((kind, start, stop))
    # A few bars without the beat inside a drop are a call or a stop, not a new section.
    for i in range(len(kinds) - 2, 0, -1):
        if kinds[i - 1][0] == kinds[i + 1][0] == "drop" and kinds[i][2] - kinds[i][1] <= 4:
            kinds[i - 1:i + 2] = [("drop", kinds[i - 1][1], kinds[i + 1][2])]
    drops = [i for i, (kind, _, _) in enumerate(kinds) if kind == "drop"]
    out: list[Span] = []
    count: Counter[str] = Counter()
    for i, (kind, start, stop) in enumerate(kinds):
        before_drop = i + 1 < len(kinds) and kinds[i + 1][0] == "drop"
        if kind != "drop":
            if before_drop and stop - start <= 8:
                kind = "build"
            elif kind == "calm":
                kind = "intro" if not drops or i < drops[0] else "outro" if i > drops[-1] else "breakdown"
        size = stop - start
        title = {"intro": "Intro", "drums": "Drums in", "build": "Build", "drop": "Drop", "breakdown": "Breakdown", "outro": "Outro"}[kind]
        count[kind] += 1
        title += f" {count[kind]}" if kind == "drop" or count[kind] > 1 else ""
        parts = range(start, stop, _MAX_SECTION) if size > _MAX_SECTION else (start,)
        for part, at in enumerate(parts):
            out.append(Span(title + (_label(part).upper() if len(parts) > 1 else ""), kind, at, min(stop - at, _MAX_SECTION)))
    return out


# --- patterns ------------------------------------------------------------------------------------

Distance = Callable[[Any, Any], float]


class _Phrases:
    """Bars of one layer: bars that sound alike share a pattern, and the pattern is their consensus."""

    def __init__(self, rows: Mapping[int, Any], text: Callable[[Any], Any], distance: Distance, near: float) -> None:
        # The most repeated bars found the groups, so one misheard bar can't become the model for others.
        same: dict[bytes, list[int]] = {}
        for bar, row in rows.items():
            same.setdefault(row.tobytes(), []).append(bar)
        groups: list[list[int]] = []
        for bars in sorted(same.values(), key=lambda bars: (-len(bars), bars[0])):
            apart = [distance(rows[bars[0]], rows[group[0]]) for group in groups]
            if apart and min(apart) <= near:
                groups[int(np.argmin(apart))].extend(bars)
            else:
                groups.append(bars)
        texts = [text(_consensus([rows[bar] for bar in group])) for group in groups]
        uses: Counter[str] = Counter()
        for group, found in zip(groups, texts, strict=True):
            if found:
                uses[repr(found)] += len(group)
        names = {key: _label(n) for n, (key, _) in enumerate(uses.most_common())}
        self._of = {bar: names[repr(found)] for group, found in zip(groups, texts, strict=True) if found for bar in group}
        found_by_name = {names[repr(found)]: found for found in texts if found}
        self.patterns = {name: found_by_name[name] for name in names.values()}

    def spell(self, span: Span) -> str:
        return _repeat([self._of.get(bar, "-") for bar in range(span.start, span.stop)])


def _consensus(rows: Sequence[Any]) -> Any:
    return np.array([Counter(column.tolist()).most_common(1)[0][0] for column in np.array(rows).T])


def _label(n: int) -> str:
    return _NAMES[n] if n < 26 else _label(n // 26 - 1) + _NAMES[n % 26]


def _repeat(cells: Sequence[str]) -> str:
    """Sections repeat their sequence, so `a b a b a b a b` is just `a b`."""
    for size in (1, 2, 4, 8):
        if len(cells) % size == 0 and all(c == cells[i % size] for i, c in enumerate(cells)):
            return shorten(" ".join(cells[:size]))
    return shorten(" ".join(cells))


_DRUM_MARKS = {"kick": ((-9.0, "x"), (-np.inf, "o")), "snare": ((-9.0, "x"), (-np.inf, "o")),
               "top": ((-3.5, "x"), (-6.5, "8"), (-9.5, "7"), (-np.inf, "o"))}


def _drums(r: Reading, bars: Sequence[int]) -> _Phrases:
    """Bars as kick, snare and top marks, 16 each."""
    rows = []
    for name, marks in _DRUM_MARKS.items():
        values = getattr(r, name)
        text = np.full(len(values), ".", dtype="<U1")
        for limit, mark in reversed(marks):
            text[np.isfinite(values) & (values > limit)] = mark
        rows.append(per_bar(text))
    table = np.concatenate(rows, axis=1)

    def distance(row: Any, model: Any) -> float:
        out = 0.35 * float((row[2 * STEPS:] != model[2 * STEPS:]).sum())
        hits, wanted = (v[:2 * STEPS].reshape(2, STEPS).T for v in (row, model))
        for (kick, snare), (want_kick, want_snare) in zip(hits, wanted, strict=True):
            loud, want = "x" in (kick, snare), "x" in (want_kick, want_snare)
            if loud and want:
                out += 1.0 * ((kick, snare) != (want_kick, want_snare))
            elif want:
                out += 0.8  # masked by something loud before it
            elif loud:
                out += 1.8
            else:
                out += 0.3 * ((kick, snare) != (want_kick, want_snare))
        return out

    def text(row: Any) -> dict[str, str] | None:
        lines = {name: "".join(row[i * STEPS:(i + 1) * STEPS]) for i, name in enumerate(_DRUM_MARKS)}
        return {name: line for name, line in lines.items() if line.strip(".")} or None

    return _Phrases({bar: table[bar] for bar in bars}, text, distance, near=1.7)


def _bass_rows(r: Reading, bars: Sequence[int]) -> dict[int, Any]:
    """Bars as 16 notes; the start of a note is stored as note + 1000."""
    notes, onsets = per_bar(r.sub), per_bar(r.sub_onset)
    # A single stray eighth is a kick or a tom, not a bass line.
    return {bar: (notes[bar] + 1000 * (onsets[bar] & (notes[bar] > 0))) * int((notes[bar] > 0).sum() > 2) for bar in bars}


def _bass_text(row: Any) -> str | None:
    events: list[tuple[int, str, int]] = []
    for step, value in enumerate(row):
        note = int(value) % 1000
        if note and (value >= 1000 or not step or not row[step - 1]):
            events.append((step, note_name(note), 1))
        elif note and events:
            events[-1] = (events[-1][0], events[-1][1], step + 1 - events[-1][0])
    return token_line(events) if events else None


def bass_line(r: Reading, bars: Sequence[int]) -> dict[int, tuple[Any, str | None]]:
    """Per bar: the MIDI note of every 16th, and the bar as pattern tokens."""
    return {bar: (row % 1000, _bass_text(row)) for bar, row in _bass_rows(r, bars).items()}


def _sub(r: Reading, bars: Sequence[int]) -> _Phrases:
    def distance(row: Any, model: Any) -> float:
        return float((row % 1000 != model % 1000).sum() + 0.5 * ((row >= 1000) != (model >= 1000)).sum())

    return _Phrases(_bass_rows(r, bars), _bass_text, distance, near=1.1)


def _booms(r: Reading, bars: Sequence[int]) -> tuple[_Phrases, dict[str, Any]]:
    """Bass hits outside of the drops glide, so each becomes one `boom` through its notes."""
    sounds: dict[str, Any] = {}

    def text(row: Any) -> str | None:
        held = np.flatnonzero(row)
        if not len(held):
            return None
        notes = [int(v) % 1000 for v in row[held]]
        path = " ".join(note_name(n) for i, n in enumerate(notes) if i == 0 or n != notes[i - 1])
        name = next((k for k, v in sounds.items() if v["notes"] == path), f"boom_{_label(len(sounds))}")
        sounds[name] = {"voice": "boom", "notes": path}
        first, last = held[0] // 2 * 2, min(held[-1] // 2 * 2 + 2, STEPS)
        return token_line([(int(first), name, int(last - first))])

    def distance(row: Any, model: Any) -> float:
        return float((row % 1000 != model % 1000).sum())

    return _Phrases(_bass_rows(r, bars), text, distance, near=5.0), sounds


_WORDS = ("a", "o", "u", "e", "ao", "ou", "uo", "ae", "wa", "wo", "ya", "yo", "yao", "oi", "wai")


def _words(x: Any, r: Reading) -> tuple[Any, dict[str, Any]]:
    """What each growl note seems to say: an index into the most common words (0 = silent), and their sounds."""
    heard = np.isfinite(r.growl)
    out = heard.astype(int)
    # The spectrum says little under a kick or a snare; those notes follow their pattern.
    clean = np.flatnonzero(heard & ~np.isfinite(r.kick) & ~np.isfinite(r.snare))
    if not len(clean):
        return out, {"growl_a": {"voice": "growl", "say": "yao"}}
    # Below 480 Hz the overtones of the sub cover the growl.
    grid, frames = np.geomspace(480.0, 3000.0, 30), 6

    def shape(contour: Any, times: Any) -> Any:
        level = np.array([np.interp(grid, contour.freqs, row) for row in contour.over(times)])
        level = np.maximum(level, level.max() - 30.0)
        return level - level.mean(axis=1, keepdims=True)

    models = np.array([shape(mouth(word, 1.0), np.linspace(0.1, 0.9, frames)) for word in _WORDS])
    models /= np.sqrt((models ** 2).sum(axis=(1, 2), keepdims=True))
    votes = {}
    for i in clean:
        start = r.grid.start_s + (i + 0.15) * r.grid.step_s
        try:
            part = listen(x[max(0, round(start * SR)):round((start + 1.6 * r.grid.step_s) * SR)], frames=frames)
        except ValueError:
            continue
        votes[int(i)] = int((models * shape(part, part.times)).sum(axis=(1, 2)).argmax())
    if not votes:
        return out, {"growl_a": {"voice": "growl", "say": "yao"}}
    ranked = Counter(votes.values()).most_common(3)
    common = [w for w, n in ranked if n >= 0.08 * len(votes)] or [ranked[0][0]]
    for i, vote in votes.items():
        out[i] = common.index(vote) + 1 if vote in common else 1
    return out, {f"growl_{_NAMES[n]}": {"voice": "growl", "say": _WORDS[w]} for n, w in enumerate(common)}


def _growl(r: Reading, words: Any, bars: Sequence[int]) -> _Phrases:
    rows = {}
    for bar in bars:
        row = per_bar(words)[bar, ::2]
        # A single eighth in a bar is a tom or an echo.
        rows[bar] = row * int((row > 0).sum() > 1)

    def distance(row: Any, model: Any) -> float:
        return float(((row > 0) != (model > 0)).sum()) + 0.1 * float((row != model).sum())

    def text(row: Any) -> str | None:
        return " ".join(f"growl_{_NAMES[int(w) - 1]}" if w else "." for w in row) if any(row) else None

    return _Phrases(rows, text, distance, near=1.75)


# --- voices copied from stems --------------------------------------------------------------------

STEMS = ("growl", "vocal")
_MOST_COPIES = 20
# Level of a growl in a finished build against its sound, plus the loudness of that build.
_COPY_DB = -3.3


def _loudness(x: Any) -> float:
    """RMS in dB of what a small speaker plays: the sub and what leaks from the kick don't count."""
    return 10.0 * math.log10(float(np.mean(low_cut(x, 300.0, 4) ** 2)) + 1e-9)


def _copies(path: Path, layer: str, r: Reading, bars: Sequence[int], note: int,
            lufs: float) -> tuple[_Phrases, dict[str, Any]]:
    """Every eighth that sounds in a stem as a growl that moves like it. Eighths that sound alike share one.

    `lufs` is how loud the whole track is: the builder masters to about -4.
    """
    x = read_audio(path)
    if abs(len(x) / SR - (r.grid.start_s + r.grid.bars * r.grid.bar_s)) > 4.0 * r.grid.bar_s:
        raise ValueError(f"stems.{layer}: {path.name} is {len(x) / SR:.0f} s long, so it is not a stem of the same file")
    eighth_s = 2.0 * r.grid.step_s
    size = round(eighth_s * SR)
    starts = [r.grid.start_s + i * eighth_s for i in range(r.grid.bars * STEPS // 2)]
    bar_set = set(bars)
    cuts = {i: x[at:at + size] for i, s in enumerate(starts)
            if i // 8 in bar_set and (at := round(s * SR)) >= 0 and at + size <= len(x)}
    level = {i: _loudness(cut) for i, cut in cuts.items()}
    heard = sorted((i for i in cuts if level[i] > -60.0), key=lambda i: -level[i])
    # A vocal may shout only a few times, so the loudest bar sets the level, not the average.
    heard = [i for i in heard if level[i] > level[heard[:8][-1]] - 14.0]
    if not heard:
        return _Phrases({}, lambda row: None, lambda a, b: 0.0, 0.0), {}
    grid = np.geomspace(250.0, 8000.0, 30)

    def shape(cut: Any) -> Any:
        contour = listen(cut, frames=8)
        rows = np.array([np.interp(grid, contour.freqs, row) for row in contour.level_db])
        rows = np.maximum(rows, rows.max() - 40.0)
        return rows - rows.mean()

    shapes: dict[int, Any] = {}
    for i in heard:
        try:
            shapes[i] = shape(cuts[i])
        except ValueError:
            continue
    heard = [i for i in heard if i in shapes]
    if not heard:
        return _Phrases({}, lambda row: None, lambda a, b: 0.0, 0.0), {}
    near = 3.5
    while True:
        # The loudest eighths come first: they are the cleanest, so the others copy them.
        models: list[int] = []
        like: dict[int, int] = {}
        for i in heard:
            apart = np.abs(np.array([shapes[m] for m in models]) - shapes[i]).mean(axis=(1, 2)) if models else np.array([np.inf])
            if apart.min() > near:
                models.append(i)
                like[i] = len(models) - 1
            else:
                like[i] = int(apart.argmin())
        if len(models) <= _MOST_COPIES:
            break
        near *= 1.15

    sounds: dict[str, Any] = {}
    prefix = "growl" if layer == "growl" else "voice"
    for n, i in enumerate(models):
        made = voices.render("growl", length_s=eighth_s, note=note, like=listen(cuts[i]), **LIKE_DEFAULTS)
        gain = level[i] - _loudness(made) + _COPY_DB - lufs
        sounds[f"{prefix}_{_label(n)}"] = {
            "voice": "growl", **({} if layer == "growl" else {"note": note_name(note), "bus": layer}),
            "like": {"file": str(path), "start_s": round(starts[i], 4), "length_s": round(eighth_s, 4)},
            "db": round(min(max(gain, -24.0), 12.0), 1)}

    # One number per eighth: which sound, and how many 3 dB steps below its loudest use.
    rows = {bar: np.zeros(8, dtype=int) for bar in bars}
    for i in heard:
        rows[i // 8][i % 8] = 1 + like[i] * 8 + min(7, round((level[models[like[i]]] - level[i]) / 3.0))

    def distance(row: Any, model: Any) -> float:
        out = 0.0
        for a, b in zip(row.tolist(), model.tolist(), strict=True):
            if a and b:
                (sound, soft), (other, other_soft) = divmod(a - 1, 8), divmod(b - 1, 8)
                out += 0.03 * float(np.abs(shapes[models[sound]] - shapes[models[other]]).mean()) + 0.03 * abs(soft - other_soft)
            elif a or b:
                out += 0.6 if (a or b) - 1 & 7 < 4 else 0.3  # an echo matters less than a note
        return out

    def text(row: Any) -> str | None:
        names = list(sounds)
        cells = [(names[(v - 1) // 8], (v - 1) % 8) if v else None for v in row.tolist()]
        return " ".join("." if c is None else c[0] + (f"@-{3 * c[1]}" if c[1] else "") for c in cells) if any(cells) else None

    return _Phrases(rows, text, distance, near=1.0), sounds


# --- harmony -------------------------------------------------------------------------------------


def _chord(x: Any, from_s: float, to_s: float) -> tuple[int, ...]:
    """The strongest notes of a stretch of audio, C2..C6."""
    mono = x[max(0, round(from_s * SR)):round(to_s * SR)].mean(axis=1)
    if len(mono) < SR // 2:
        return ()
    spectrum = np.abs(np.fft.rfft(mono * np.hanning(len(mono)), 2 ** 18)) ** 2
    notes = np.arange(36, 85)
    hz = 440.0 * 2.0 ** ((notes - 69) / 12.0)
    edges = np.round(np.stack([hz * 2.0 ** (-0.4 / 12.0), hz * 2.0 ** (0.4 / 12.0)]) * 2 ** 18 / SR).astype(int)
    power = np.array([spectrum[a:b + 1].max() for a, b in edges.T])
    # What the overtones of lower notes explain is not a note of its own.
    left = power.copy()
    for i in range(len(notes)):
        for overtone, share in ((12, 0.35), (19, 0.25), (24, 0.15), (28, 0.1)):
            if i + overtone < len(notes):
                left[i + overtone] = max(left[i + overtone] - share * left[i], 0.0)
    peak = left.max()
    if peak <= 0.0:
        return ()
    peaks = [i for i in range(len(notes)) if left[i] >= max(left[max(0, i - 1)], left[min(len(notes) - 1, i + 1)]) and left[i] > peak * 10 ** -1.6]
    best = sorted(sorted(peaks, key=lambda i: -left[i])[:6])
    return tuple(int(notes[i]) for i in best)


def _harmony(x: Any, r: Reading, spans: Sequence[Span]) -> dict[int, tuple[int, ...]]:
    return {bar: chord for span in spans if span.kind != "drop" for bar in range(span.start, span.stop)
            if (chord := _chord(x, r.grid.start_s + bar * r.grid.bar_s, r.grid.start_s + (bar + 1) * r.grid.bar_s))}


_MAJOR = np.array([6.35, 2.23, 3.48, 2.33, 4.38, 4.09, 2.52, 5.19, 2.39, 3.66, 2.29, 2.88])
_MINOR = np.array([6.33, 2.68, 3.52, 5.38, 2.60, 3.53, 2.54, 4.75, 3.98, 2.69, 3.34, 3.17])


def _key(r: Reading, chords: Mapping[int, tuple[int, ...]]) -> str:
    """The bass decides the root, the chords decide minor or major."""
    weight = np.bincount(r.sub[r.sub > 0] % 12, minlength=12).astype(float)
    weight /= max(weight.sum(), 1.0)
    pads = np.bincount([n % 12 for chord in chords.values() for n in chord], minlength=12).astype(float)
    pads /= max(pads.sum(), 1.0)
    scores = {}
    for root in range(12):
        for mode, profile in (("minor", _MINOR), ("major", _MAJOR)):
            turned = np.roll(profile - profile.mean(), root)
            # Drum & bass is nearly always minor.
            scores[root, mode] = 12.0 * weight[root] + float(turned @ (pads + 0.5 * weight)) + (0.6 if mode == "minor" else 0.0)
    root, mode = max(scores, key=scores.__getitem__)
    return f"{note_name(24 + root)[:-1]} {mode}"


# --- the whole thing -----------------------------------------------------------------------------


_CALM = ("intro", "breakdown", "outro")


def _power(r: Reading, *bands: str) -> Any:
    """Level per bar of some bands together, dB."""
    return 10.0 * np.log10((10.0 ** (r.balance[:, [list(BALANCE).index(b) for b in bands]] / 10.0)).sum(axis=1) + 1e-9)


def _pad_tone(r: Reading, spans: Sequence[Span], notes: str) -> dict[str, float]:
    """The filter, breath and drive that bring a pad closest to the calm sections."""
    bars = [bar for span in spans if span.kind in _CALM for bar in range(span.start, span.stop) if r.loudness[bar] > -35.0]
    if not bars:
        return {}
    wanted = np.median(r.balance[bars], axis=0)[2:]

    def miss(choice: dict[str, float]) -> float:
        made = voices.render("pad", notes=notes, length_s=0.5, **choice)
        off = np.array(list(analysis.balance(made, 0.0, 0.5)[0].values()))[2:] - wanted
        return float(np.abs(off - np.median(off)).mean())

    best = {"bright": 0.6, "air": 0.4, "drive_db": 18.0}
    with ThreadPoolExecutor(max_workers=6) as pool:
        for knob, values in (("bright", (0.2, 0.4, 0.6, 0.8, 1.0)), ("drive_db", (6.0, 12.0, 18.0, 24.0, 30.0)),
                             ("air", (0.0, 0.2, 0.4, 0.7, 1.0)), ("bright", (0.2, 0.4, 0.6, 0.8, 1.0))):
            choices = [{**best, knob: value} for value in values]
            best = choices[int(np.argmin(list(pool.map(miss, choices))))]
    return best


def _music_level(r: Reading, spans: Sequence[Span], span: Span) -> float | list[float] | None:
    """How far the music of a section stays below the loudest calm one, in dB; a pair for a fade."""
    # Under drums and growls only the low mids still tell how loud the pad is.
    level = _power(r, "low_mid", "mid") if span.kind in _CALM else _power(r, "low_mid")
    calm = [level[s.start:s.stop].mean() for s in spans if s.kind in _CALM]
    if not calm:
        return None
    here = np.clip(level[span.start:span.stop] - max(calm), -60.0, 0.0)
    if here[0] - here[-1] > 12.0:
        return [round(float(here[0])), round(float(here[-1]))]
    return round(float(here.mean())) if here.mean() < -1.5 else None


def _music(chords: Mapping[int, tuple[int, ...]], spans: Sequence[Span],
           tone: Callable[[str], dict[str, float]]) -> tuple[dict[str, Any], dict[str, str], Callable[[Span], str]]:
    """One pad per chord. Bars whose notes mostly agree share it."""
    groups: list[list[tuple[int, ...]]] = []
    of: dict[int, int] = {}
    for bar, chord in chords.items():
        for i, group in enumerate(groups):
            if len(set(chord) & set(group[0])) >= 0.6 * max(len(chord), len(group[0])):
                group.append(chord)
                of[bar] = i
                break
        else:
            of[bar] = len(groups)
            groups.append([chord])
    order = [i for i, _ in Counter(of.values()).most_common(6)]
    for bar, chord in chords.items():
        if of[bar] not in order:
            of[bar] = max(order, key=lambda i: len(set(chord) & set(groups[i][0])))
    sounds: dict[str, Any] = {}
    patterns: dict[str, str] = {}
    timbre: dict[str, float] | None = None
    for n, i in enumerate(order):
        votes = Counter(note for chord in groups[i] for note in chord)
        notes = sorted(sorted(votes, key=lambda note: (-votes[note], note))[:6])
        named = " ".join(note_name(n) for n in notes)
        timbre = tone(named) if timbre is None else timbre
        sounds[f"pad_{_NAMES[n]}"] = {"voice": "pad", "notes": named, **timbre}
        patterns[_NAMES[n]] = f"pad_{_NAMES[n]} - - - - - - -"

    def spell(span: Span) -> str:
        return _repeat([_NAMES[order.index(of[bar])] if of.get(bar) in order else "-" for bar in range(span.start, span.stop)])

    return sounds, patterns, spell


def _round(value: float) -> float:
    return round(float(value), 1)


def levels(r: Reading, bars: Sequence[int]) -> dict[str, Any]:
    """Mean level of some bars: overall, per band, and side against mid."""
    at = list(bars)
    if not at:
        return {"rms_db": -90.0, "side_db": -60.0, "bands_db": dict.fromkeys(BALANCE, -90.0)}

    def mean(values: Any) -> Any:
        return 10.0 * np.log10(np.maximum((10.0 ** (values[at] / 10.0)).mean(axis=0), 1e-9))

    return {"rms_db": _round(mean(r.loudness)), "side_db": _round(np.median(r.width[at])),
            "bands_db": {name: _round(v) for name, v in zip(BALANCE, mean(r.balance), strict=True)}}


def _remarks(r: Reading, spans: Sequence[Span]) -> list[str]:
    """Bars worth listening to: what the detectors can't name."""
    f = character(r)
    out = []
    for span in spans:
        if span.kind != "drop":
            continue
        quiet = [bar for bar in range(span.start, span.stop) if f["sub"][bar] < 0.15]
        lone = [bar for bar in quiet if f["growl"][bar] < 0.3 and r.balance[bar, 3] > np.median(r.balance[span.start:span.stop, 3]) - 2.0]
        if quiet:
            out.append(f"{span.name}: no sub in bar{'s' if len(quiet) > 1 else ''} {bar_ranges(quiet)}")
        if lone:
            out.append(f"{span.name}: something else leads in bar{'s' if len(lone) > 1 else ''} {bar_ranges(lone)}, probably a vocal, siren or fill; add it by ear")
    return out


def bar_ranges(bars: Sequence[int]) -> str:
    """Bars from 0 as people count them: `33-40, 57`."""
    runs: list[list[int]] = []
    for bar in bars:
        if runs and runs[-1][1] == bar:
            runs[-1][1] = bar + 1
        else:
            runs.append([bar, bar + 1])
    return ", ".join(f"{a + 1}" if b - a == 1 else f"{a + 1}-{b}" for a, b in runs)


def analyze(path: str | Path, *, bpm: float | None = None, first_bar_s: float | None = None, key: str | None = None,
            title: str | None = None, stems: Mapping[str, str | Path] | None = None) -> dict[str, Any]:
    """Listen to a drum & bass track and write it down: `{"spec": ..., "facts": ...}`.

    `bpm`, `first_bar_s` and `key` override what is heard. Drums, sub line, form and levels are
    measured; growl words, chords and the sounds themselves are the nearest match of the engine.
    `stems` {"growl": file, "vocal": file} of the same song let the growls and vocals copy theirs.
    """
    stems = {layer: Path(file) for layer, file in (stems or {}).items()}
    if unknown := sorted(set(stems) - set(STEMS)):
        raise ValueError(f"stems takes {' and '.join(STEMS)}, not {unknown[0]!r}")
    from ..loudness import measure

    loud = measure(path)
    x = read_audio(path)
    r = analysis.read(x, bpm=bpm, first_bar_s=first_bar_s)
    spans = sections_of(r)
    chords = _harmony(x, r, spans)

    def bars_of(*kinds: str) -> list[int]:
        return [bar for span in spans if span.kind in kinds for bar in range(span.start, span.stop)]

    drums = _drums(r, bars_of("drums", "build", "drop"))
    sub = _sub(r, bars_of("drop"))
    booms, boom_sounds = _booms(r, bars_of("intro", "drums", "build", "breakdown", "outro"))
    pads, music, spell_music = _music(chords, spans, lambda notes: _pad_tone(r, spans, notes))
    key = key or _key(r, chords)
    talk = bars_of("build", "drop")
    if "growl" in stems:
        growl, sounds = _copies(stems["growl"], "growl", r, talk, bass_root(key), loud["integrated_lufs"])
    else:
        words, sounds = _words(x, r)
        growl = _growl(r, words, talk)
    vocal = None
    if "vocal" in stems:
        vocal, voiced = _copies(stems["vocal"], "vocal", r, range(r.grid.bars), bass_root(key) + 12, loud["integrated_lufs"])
        sounds |= voiced

    sections: list[dict[str, Any]] = []
    for i, span in enumerate(spans):
        row: dict[str, Any] = {"name": span.name, "bars": span.bars, "drums": drums.spell(span), "growl": growl.spell(span)}
        if vocal:
            row["vocal"] = vocal.spell(span)
        if span.kind == "drop":
            row["sub"] = sub.spell(span)
        else:
            row["sub"] = re.sub(r"\b[a-z]+", lambda m: f"boom_{m[0]}", booms.spell(span))
            row["music"] = spell_music(span)
            if (level := _music_level(r, spans, span)) is not None:
                row["level"] = {"music": level}
        if i + 1 < len(spans) and spans[i + 1].kind == "drop" != span.kind and span.bars >= 2:
            size = min(4, span.bars)
            row["fx"] = " ".join(["-"] * (span.bars - size) + [f"up{size}"])
        sections.append(row)
    rises = {f"up{n}": " | ".join(["riser - - -"] + ["- - - -"] * (n - 1)) for n in (2, 3, 4)}
    cents = round(r.sub_cents)
    spec = tidy({
        "title": title or f"{Path(path).stem} study", "bpm": r.grid.bpm, "key": key,
        "sounds": {**({"sub": {"voice": "sub", "detune_cents": cents}} if abs(cents) >= 5 else {}),
                   **sounds, **boom_sounds, **pads},
        "patterns": {"drums": drums.patterns, "sub": {**sub.patterns, **{f"boom_{k}": v for k, v in booms.patterns.items()}},
                     "growl": growl.patterns, "vocal": vocal.patterns if vocal else {}, "music": music, "fx": rises},
        "sections": sections, "master": {"drive_db": 3},
        "notes": {"reference": str(path), "first_bar_s": r.grid.start_s},
    })
    load(spec)
    return {"spec": spec, "facts": {
        "bpm": r.grid.bpm, "key": key, "bars": r.grid.bars, "first_bar_s": r.grid.start_s, "bass_tuning_cents": cents,
        "pulse_clarity": r.grid.confidence,
        "loudness": {k: round(loud[k], 1) for k in ("integrated_lufs", "lra_lu", "true_peak_dbtp")},
        "sections": [{"name": s.name, "from_bar": s.start + 1, "bars": s.bars, **levels(r, range(s.start, s.stop))} for s in spans],
        "remarks": _remarks(r, spans),
    }}
