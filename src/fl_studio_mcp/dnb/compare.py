"""Hold a render against a reference: levels per section, what plays when, and what to change."""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from functools import lru_cache
from pathlib import Path
from typing import Any

from . import analysis, edit
from .analysis import BALANCE, Reading
from .dsp import np, read_audio
from .reference import Span, bar_ranges, bass_line, character, kind_of, levels, per_bar, sections_of
from .spec import LAYERS, Song, load, merge

_SMALL_DB = 1.5  # nobody hears less in a full mix
_MAX_STEP_DB = 4.0
# The bus that mostly decides how loud these bands are in a drop.
OWNERS = (("sub", ("sub",)), ("kick", ("bass",)), ("growl", ("mid",)), ("tops", ("treble", "air")))
_MAX_NOTES = 14
_WEAK_DB, _BUSY_DB = 1.0, 4.0  # snares against the drop, and the moment before them
_BREATH_MS, _SIDE_DB, _CALM_DB = 50, 3.0, 2.0
_GAPS_DB = 4.0  # A drop this much denser than the reference sounds like another kind of music.


def _bars(spans: Sequence[Span], kind: str) -> list[int]:
    return [bar for span in spans if span.kind == kind for bar in range(span.start, span.stop)]


def _simple(kind: str) -> str:
    return {"intro": "calm", "breakdown": "calm", "outro": "calm", "build": "drums"}.get(kind, kind)


def _same_form(ours: Mapping[str, Any], theirs: Mapping[str, Any], bars: tuple[int, int]) -> bool:
    """Whether bar n of one track is the same moment as bar n of the other."""
    shared = min(bars)
    if shared < 0.9 * max(bars):
        return False
    blocks = range(0, shared, 4)
    same = sum(kind_of(ours, b, min(b + 4, shared)) == kind_of(theirs, b, min(b + 4, shared)) for b in blocks)
    return same >= 0.85 * len(blocks)


def _our_spans(r: Reading, song: Song | None) -> list[Span]:
    if song is None:
        return sections_of(r)
    f = character(r)
    return [Span(s.name, kind_of(f, s.start, min(s.start + s.bars, r.grid.bars)), s.start, min(s.bars, r.grid.bars - s.start))
            for s in song.sections if s.start < r.grid.bars]


def _levels(r: Reading, bars: Sequence[int]) -> dict[str, float]:
    """Mean band levels, overall level and width of some bars."""
    row, struck = levels(r, bars), r.punch[list(bars)]
    struck = struck[np.isfinite(struck).all(axis=1)]
    hits = dict(zip(("snare", "before_snare"), np.median(struck, axis=0).tolist(), strict=True)) if len(struck) else {}
    return {**row["bands_db"], "all": row["rms_db"], "side": row["side_db"], "gaps": float(np.median(r.gaps[list(bars)])), **hits}


# --- what plays ----------------------------------------------------------------------------------


def _grid_text(row: Any) -> str:
    return "".join("x" if v > -9.0 else "o" if np.isfinite(v) else "." for v in row)


def _pattern_notes(ours: Reading, theirs: Reading, bars: Sequence[int]) -> list[str]:
    """Bars that play something else than the reference, as patterns ready for the spec."""
    sub_a, sub_b = bass_line(ours, bars), bass_line(theirs, bars)

    def eighths(row: Any) -> str:
        return " ".join("x" if np.isfinite(v) else "." for v in row[::2])

    found: dict[tuple[str, str, str], list[int]] = {}
    for bar in bars:
        kicks, snares = ((per_bar(getattr(ours, name))[bar], per_bar(getattr(theirs, name))[bar]) for name in ("kick", "snare"))
        # Under a loud bass a kick can pass for a snare, so one swapped hit says nothing.
        missing = ((kicks[0] > -9.0) | (snares[0] > -9.0)) != ((kicks[1] > -9.0) | (snares[1] > -9.0))
        for name, (a, b) in (("kick", kicks), ("snare", snares)):
            other = (a > -9.0) != (b > -9.0)
            if (other & missing).any() or other.sum() >= 2:
                found.setdefault((name, _grid_text(b), _grid_text(a)), []).append(bar)
        a, b = per_bar(ours.top)[bar], per_bar(theirs.top)[bar]
        if (np.isfinite(a) != np.isfinite(b)).sum() >= 3:
            found.setdefault(("top", _grid_text(b), _grid_text(a)), []).append(bar)
        if (sub_a[bar][0][::2] != sub_b[bar][0][::2]).sum() >= 2:
            found.setdefault(("sub", sub_b[bar][1] or "silent", sub_a[bar][1] or "silent"), []).append(bar)
        a, b = eighths(per_bar(ours.growl)[bar]), eighths(per_bar(theirs.growl)[bar])
        if sum(x != y for x, y in zip(a, b, strict=True)) >= 2:
            found.setdefault(("growl", b, a), []).append(bar)
    order = sorted(found.items(), key=lambda item: (-len(item[1]), item[1][0]))
    notes = [f"{name}, bar{'s' if len(at) > 1 else ''} {bar_ranges(at)}: `{theirs_text}` in the reference, `{our_text}` in yours"
             for (name, theirs_text, our_text), at in order[:_MAX_NOTES]]
    if len(order) > _MAX_NOTES:
        notes.append(f"...and {len(order) - _MAX_NOTES} smaller differences")
    return notes


# --- what to change ------------------------------------------------------------------------------


def step_against(diff: float, share: float = 0.8) -> float:
    """How far to move against a difference, in steps of half a dB. Less than all of it: buses overlap."""
    return round(float(np.clip(-diff * share, -_MAX_STEP_DB, _MAX_STEP_DB)) * 2.0) / 2.0


def _advice(song: Song | None, drop: Mapping[str, float] | None, loudness: float, rows: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    """What would bring the track closer: `do` and `why` in words, and what `follow` needs to do it.

    Everything counts from where the track is, so an item stays right whatever else changes: `mix`, `drive_db` and
    `music` (by section) are steps in dB, `breath_ms` is a value, `off` has the sections to take a layer out of.
    """
    out: list[dict[str, Any]] = []
    if drop is not None and drop["gaps"] <= -_GAPS_DB:
        extra = _extras(song) if song else {}
        out.append({"do": f"{' and '.join(extra)} out of the drops" if extra else "less at once in the drops",
                    "why": f"between the hits the mids fall {-drop['gaps']:.0f} dB less than in the reference. That matters more than any level: "
                           "drums, sub and one short bass, and rests between them",
                    **({"off": extra} if extra else {})})
    if abs(loudness) >= 0.7:
        # The clipper eats part of any extra drive.
        by = step_against(loudness, 1.2)
        out.append({"do": f"everything {by:+g} dB into the limiter", "drive_db": by,
                    "why": f"the track is {abs(loudness):.1f} LU {'louder' if loudness > 0 else 'quieter'} than the reference"})
    if drop is not None:
        for bus, bands in OWNERS:
            if song and bus in LAYERS and not any(_plays(song, s.name, bus) for s in song.sections):
                continue  # Whatever is heard there is not its doing.
            tilt = float(np.mean([drop[band] for band in bands])) - drop["all"]
            if bus == "kick":
                tilt -= 0.5 * (drop["sub"] - drop["all"])
            if abs(tilt) >= _SMALL_DB:
                low, high = BALANCE[bands[0]][0], BALANCE[bands[-1]][1]
                out.append({"do": f"{bus} {step_against(tilt):+g} dB", "mix": {bus: step_against(tilt)},
                            "why": f"{low}-{high} Hz is {abs(tilt):.1f} dB {'above' if tilt > 0 else 'below'} the reference in the drops"})
        if drop.get("snare", 0.0) <= -_WEAK_DB:
            by = step_against(drop["snare"], 1.5)
            out.append({"do": f"drums {by:+g} dB", "mix": {"drums": by},
                        "why": f"the snares stand out {-drop['snare']:.1f} dB less than in the reference"})
        if drop.get("before_snare", 0.0) >= _BUSY_DB:
            out.append({"do": f"basses out of the way {_BREATH_MS} ms before each hit",
                        "why": f"right before the snares the drops are {drop['before_snare']:.0f} dB fuller than the reference",
                        **({"breath_ms": _BREATH_MS} if song and song.breath_ms < _BREATH_MS else {})})
        if abs(drop["side"]) >= _SIDE_DB:
            out.append({"do": f"{'narrower' if drop['side'] > 0 else 'wider'} drops",
                        "why": f"side against mid is {abs(drop['side']):.0f} dB {'above' if drop['side'] > 0 else 'below'} the reference; "
                               "the width of the growls and the echo decide that"})
    base = drop["all"] if drop else 0.0
    offs = {row["name"]: row["diff_db"]["all"] - base for row in rows if row["kind"] == "calm" and row["bars"] >= 8}
    return out + _quiet_parts(song, {name: off for name, off in offs.items() if abs(off) >= _CALM_DB})


def _quiet_parts(song: Song | None, offs: Mapping[str, float]) -> list[dict[str, Any]]:
    """Advice on intros and breaks that are off by this many dB against the drops: one piece for all that go the same way."""
    groups: dict[tuple[bool, bool], dict[str, float]] = {}
    for name, off in offs.items():
        groups.setdefault((off > 0, song is None or _plays(song, name, "music")), {})[name] = off
    out = []
    for (loud, pads), them in groups.items():
        steps = {name: step_against(off, 1.0) for name, off in them.items()}
        out.append({"do": f"{'pads' if pads else 'everything'} {_span(steps.values(), '+g')} dB in {' and '.join(', '.join(them).rsplit(', ', 1))}",
                    "why": f"{_span(map(abs, them.values()), '.1f')} dB too {'loud' if loud else 'quiet'} against the drops",
                    **({"music": steps} if song and pads else {})})
    return out


def _span(values: Iterable[float], form: str) -> str:
    ordered = sorted(values, key=abs)
    low, high = format(ordered[0], form), format(ordered[-1], form)
    return low if low == high else f"{low} to {high}"


def _plays(song: Song, section: str, layer: str) -> bool:
    return any(cell is not None for s in song.sections if s.name == section for cell in s.layers.get(layer, ()))


def _extras(song: Song) -> dict[str, list[str]]:
    """Layers besides drums, sub and growl that play in the drops, and where."""
    found = {layer: [s.name for s in song.sections if s.name.lower().startswith("drop") and _plays(song, s.name, layer)] for layer in ("music", "lead")}
    return {layer: where for layer, where in found.items() if where}


_STEPS = ("mix", "drive_db", "music", "breath_ms", "off")


def can_follow(item: Mapping[str, Any]) -> bool:
    """Whether a piece of advice says how; the rest is for people."""
    return any(item.get(step) for step in _STEPS)


def follow(spec: Mapping[str, Any], item: Mapping[str, Any]) -> dict[str, Any]:
    """The track with one piece of advice taken."""
    out = merge(spec, changes_of(load(spec), [item]))
    for layer, where in item.get("off", {}).items():
        if where := [name for name in where if name in edit.names(out)]:
            out = edit.switch(out, layer, False, where)
    return out


def changes_of(song: Song, advice: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """The levels and times in some advice as `changes` for the song as it is."""
    out: dict[str, Any] = {}
    for item in advice:
        for bus, by in item.get("mix", {}).items():
            cur = out.get("mix", {}).get(bus, song.mix.get(bus, 0.0))
            out.setdefault("mix", {})[bus] = round(max(-60.0, min(12.0, cur + by)), 1)
        if by := item.get("drive_db"):
            cur = out.get("master", {}).get("drive_db", song.master["drive_db"])
            out["master"] = {"drive_db": round(max(-24.0, min(24.0, cur + by)), 1)}
        if item.get("breath_ms"):
            out["breath_ms"] = item["breath_ms"]
        for name, by in item.get("music", {}).items():
            for section in (s for s in song.sections if s.name == name):
                prev = out.get("sections", {}).get(name, {}).get("level", {}).get("music")
                pair = (tuple(prev) if isinstance(prev, list) else (prev, prev)) if prev is not None else section.level.get("music", (0.0, 0.0))
                first, last = (round(max(-60.0, min(12.0, level + by)), 1) for level in pair)
                out.setdefault("sections", {})[name] = {"level": {"music": first if first == last else [first, last]}}
    return out


@lru_cache(maxsize=4)
def _heard(path: str, _changed: int, _size: int, bpm: float | None, first_bar_s: float | None) -> tuple[Reading, dict[str, Any]]:
    from ..loudness import measure

    return analysis.read(read_audio(path), bpm=bpm, first_bar_s=first_bar_s), measure(path)


def heard(path: str | Path, bpm: float | None = None, first_bar_s: float | None = None) -> tuple[Reading, dict[str, Any]]:
    """A finished track as `analysis` reads it, and its loudness. Asking for the same file again is free."""
    try:
        resolved = Path(path).expanduser().resolve()
        st = resolved.stat()
    except OSError as exc:
        raise ValueError(f"cannot read audio from {path}: {exc}") from exc
    return _heard(str(resolved), st.st_mtime_ns, st.st_size, bpm, first_bar_s)


def compare(render: str | Path, reference: str | Path, *, spec: Mapping[str, Any] | None = None, bpm: float | None = None,
            first_bar_s: float | None = None) -> dict[str, Any]:
    """Compare a render with a reference; `spec` is what the render was built from.

    When both tracks have the same form, bars are compared one to one. Otherwise each section is
    held against all bars of its kind (drops with drops, calm parts with calm parts).
    """
    song = load(spec) if spec is not None else None
    (ours, loud), (theirs, wanted) = heard(render, song.bpm if song else None, 0.0 if song else None), heard(reference, bpm, first_bar_s)
    our_spans, their_spans = _our_spans(ours, song), sections_of(theirs)
    ours_f, theirs_f = character(ours), character(theirs)
    aligned = _same_form(ours_f, theirs_f, (ours.grid.bars, theirs.grid.bars))
    shared = min(ours.grid.bars, theirs.grid.bars)
    by_kind: dict[str, list[int]] = {}
    for span in their_spans:
        by_kind.setdefault(_simple(span.kind), []).extend(range(span.start, span.stop))

    def difference(mine: Sequence[int], other: Sequence[int]) -> dict[str, float]:
        a, b = _levels(ours, mine), _levels(theirs, other)
        return {name: round(a[name] - b[name], 1) for name in a if name in b}

    rows: list[dict[str, Any]] = []
    for span in our_spans:
        mine, kind = list(range(span.start, span.stop)), _simple(span.kind)
        other = [bar for bar in mine if bar < shared] if aligned else by_kind.get(kind, [])
        if other:
            rows.append({"name": span.name, "from_bar": span.start + 1, "bars": span.bars, "kind": kind,
                         "diff_db": difference(mine, other)})
    drops = _bars(our_spans, "drop")
    their_drops = [bar for bar in drops if bar < shared] if aligned else by_kind.get("drop", [])
    drop = difference(drops, their_drops) if drops and their_drops else None
    advice = _advice(song, drop, loud["integrated_lufs"] - wanted["integrated_lufs"], rows)
    return {
        "same_form": aligned,
        "loudness": {"render_lufs": round(loud["integrated_lufs"], 1), "reference_lufs": round(wanted["integrated_lufs"], 1),
                     "render_lra_lu": round(loud["lra_lu"], 1), "reference_lra_lu": round(wanted["lra_lu"], 1)},
        "tempo": {"render_bpm": ours.grid.bpm, "reference_bpm": theirs.grid.bpm},
        "drops_diff_db": drop,
        "sections": rows,
        "patterns": _pattern_notes(ours, theirs, [bar for bar in drops if bar < shared]) if aligned else [],
        "advice": advice,
        "changes": changes_of(song, advice) if song else {},
    }
