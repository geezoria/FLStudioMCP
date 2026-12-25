"""Change one part of a track and leave the rest alone: other takes of it, a hummed one, louder, off.

A track written by `compose.idea` keeps the arguments it came from in `notes`. `rewrite` writes it
once more with other arguments and moves over only what that changed, so edits elsewhere survive.
Every function gives a new spec. Pure Python.
"""

from __future__ import annotations

import copy
import json
import math
import random
import re
from collections.abc import Iterable, Mapping, Sequence
from typing import Any

from . import band, compose, tones
from . import theme as themes
from .spec import _LAYER_VOICE, LAYERS, load, tidy

_ARGUMENTS = ("style", "seed", "form", "second", "reroll", "words", "sounds", "theme")
_NAME = re.compile(r"(?<![\w#:@.])[a-z][a-z0-9_]*")
_BARE = re.compile(r"(?<![\w#:])[A-G][#b]?-?\d")
# What a layer is rolled with, and what to call it: another line, another sound, both.
_ROLLS: Mapping[str, tuple[tuple[str, tuple[str, ...]], ...]] = {
    "drums": (("other beat", ("beat",)), ("other kit", ("drums",)), ("other beat and kit", ("beat", "drums"))),
    "sub": (("other riff", ("sub",)),) * 3,
    "growl": (("other lines", ("growl",)), ("other voice", ("sound",)), ("other lines and voice", ("growl", "sound"))),
    "vocal": (("other shouts", ("vocal",)),) * 3,
    "music": (("other chords", ("music",)),) * 3,
}


# --- where things are ---------------------------------------------------------------------------


def names(spec: Mapping[str, Any]) -> list[str]:
    return [str(section.get("name") or "").strip() or f"Section {i}" for i, section in enumerate(spec["sections"], 1)]


def pick(spec: Mapping[str, Any], wanted: Sequence[str] | None) -> list[int]:
    """Which sections `wanted` means: exact names, or all whose name starts with it (`Drop 1`, `Drop`)."""
    known = names(spec)
    if not wanted:
        return list(range(len(known)))
    out: set[int] = set()
    for text in wanted:
        low = str(text).strip().lower()
        found = [i for i, name in enumerate(known) if name.lower() == low] or [i for i, name in enumerate(known) if low and name.lower().startswith(low)]
        if not found:
            raise ValueError(f"no section {text!r}; there are {', '.join(known)}")
        out |= set(found)
    return sorted(out)


def _same_place(spec: Mapping[str, Any], other: Mapping[str, Any]) -> list[int | None]:
    """For every section the one of `other` that stands in its place: by name, else the nth drop for the nth drop."""
    theirs = names(other)
    kinds = [name.split()[0].lower() for name in theirs]
    seen: dict[str, int] = {}
    out: list[int | None] = []
    for name in names(spec):
        kind = name.split()[0].lower()
        turn = seen[kind] = seen.get(kind, -1) + 1
        alike = [i for i, k in enumerate(kinds) if k == kind]
        out.append(theirs.index(name) if name in theirs else alike[turn % len(alike)] if alike else None)
    return out


def _layer(layer: str) -> str:
    if layer not in LAYERS:
        raise ValueError(f"layer must be one of {', '.join(LAYERS)}, got {layer!r}")
    return layer


# --- moving parts -------------------------------------------------------------------------------


def _clean(spec: dict[str, Any]) -> dict[str, Any]:
    """`tidy`, but what is only switched off stays."""
    notes = spec.get("notes") if isinstance(spec.get("notes"), Mapping) else {}
    raw_off = notes.get("off") if isinstance(notes.get("off"), Mapping) else {}
    off = [entry | {"name": name} for name, entry in raw_off.items() if isinstance(entry, Mapping)]
    kept = {**spec, "sounds": spec.get("sounds") or {}, "patterns": spec.get("patterns") or {}}
    out = tidy({**kept, "sections": [*spec["sections"], *({k: v for k, v in lanes.items() if isinstance(v, str)} for lanes in off)]})
    out["sections"] = out["sections"][:len(spec["sections"])]
    return out


class _Mover:
    """Copies lanes of `other` into `spec`, with the patterns and sounds they need under names that are free."""

    def __init__(self, spec: dict[str, Any], other: Mapping[str, Any]) -> None:
        self.spec, self.other = spec, other
        self.moved: dict[tuple[str, str], str] = {}
        # Names a pattern uses count too: `kick` or a bare note's layer voice needs no entry to be a sound.
        self.taken = set(spec.get("sounds") or ()) | {
            name for layer, patterns in (spec.get("patterns") or {}).items()
            for raw in patterns.values() for name in _sounds_in(raw, layer)
        }

    def lane(self, layer: str, text: str) -> str:
        out = []
        for token in text.split():
            name, star, count = token.partition("*")
            out.append((name if name == "-" else self.pattern(layer, name)) + star + count)
        return " ".join(out)

    def pattern(self, layer: str, name: str) -> str:
        if (layer, name) not in self.moved:
            raw = self._with_my_sounds(layer, (self.other.get("patterns") or {})[layer][name])
            mine = self.spec.setdefault("patterns", {}).setdefault(layer, {})
            self.moved[layer, name] = new = _free(name, lambda n: n in mine and mine[n] != raw)
            mine[new] = raw
        return self.moved[layer, name]

    def _with_my_sounds(self, layer: str, raw: Any) -> Any:
        if not isinstance(raw, str):
            return {self.sound(name): line if layer == "drums" else self._line(line) for name, line in raw.items()}
        own = _LAYER_VOICE.get(layer)
        line = self._line(raw)
        if own and _BARE.search(raw) and (new := self.sound(own)) != own:
            return {new: line}
        return line

    def _line(self, line: str) -> str:
        return _NAME.sub(lambda match: self.sound(match[0]), line)

    def sound(self, name: str) -> str:
        if ("sound", name) not in self.moved:
            raw = (self.other.get("sounds") or {}).get(name)
            if isinstance(raw, Mapping) and "base" in raw:
                raw = {**raw, "base": self.sound(raw["base"])}
            mine = self.spec.setdefault("sounds", {})
            self.moved["sound", name] = new = _free(name, lambda n: n in self.taken and mine.get(n) != raw)
            if raw is not None or new != name:
                mine[new] = copy.deepcopy(raw) if raw is not None else {"voice": name}
                if new != name and not set(mine[new]) & {"voice", "sample", "instrument", "layers", "base"}:
                    mine[new] = {"voice": name, **mine[new]}
            self.taken.add(new)
        return self.moved["sound", name]


def _sounds_in(raw: Any, layer: str = "") -> set[str]:
    if isinstance(raw, str):
        found = set(_NAME.findall(raw))
        if layer in _LAYER_VOICE and _BARE.search(raw):
            found.add(_LAYER_VOICE[layer])
        return found
    if not isinstance(raw, Mapping):
        return set()
    if layer == "drums":
        return {str(name) for name in raw}
    return {str(name) for name in raw} | {name for line in raw.values() for name in _NAME.findall(str(line))}


def _free(name: str, taken: Any) -> str:
    """`name`, or `name_2`, `name_3`... if something else has it."""
    stem, turn = re.sub(r"_\d+$", "", name), 1
    while taken(name):
        turn += 1
        name = f"{stem}_{turn}"
    return name


def graft(spec: Mapping[str, Any], other: Mapping[str, Any], picks: Iterable[tuple[int, str]], origin: Mapping[str, Any] | None = None) -> dict[str, Any]:
    """Put parts of `other` into `spec`; a pick is (index of the section, layer).

    `origin` is what the parts looked like before anyone changed them: levels set by hand since then stay.
    """
    out = copy.deepcopy(dict(spec))
    places, before = _same_place(spec, other), _same_place(spec, origin) if origin else []
    wanted = [(i, layer) for i, layer in picks if places[i] is not None]
    for i, layer in wanted:
        # They leave first, so the new ones can have their names.
        out["sections"][i].pop(layer, None)
        notes = out.get("notes")
        if isinstance(notes, Mapping) and isinstance(notes.get("off"), Mapping):
            off_lane = notes["off"].get(names(spec)[i])
            if isinstance(off_lane, dict):
                off_lane.pop(layer, None)
    out = _clean(out)
    mover = _Mover(out, other)
    for i, layer in wanted:
        section, theirs = out["sections"][i], other["sections"][places[i]]  # type: ignore[index]
        if theirs.get(layer):
            section[layer] = mover.lane(layer, theirs[layer])
        was = origin["sections"][before[i]] if origin and before[i] is not None else {}
        _shape(section, theirs, was, layer)
    return _clean(out)


def _pair(value: Any) -> tuple[float, float]:
    return tuple(value) if isinstance(value, (list, tuple)) else (value or 0.0, value or 0.0)  # type: ignore[return-value]


def _shape(section: dict[str, Any], theirs: Mapping[str, Any], was: Mapping[str, Any], layer: str) -> None:
    """Level and filter of a moved lane: its own, plus what was set by hand before."""
    level, sweep = dict(section.get("level") or {}), dict(section.get("filter") or {})
    mine, old, new = (_pair((part.get("level") or {}).get(layer)) for part in (section, was, theirs))
    both = [round(max(-60.0, min(12.0, n + m - o)), 2) for n, m, o in zip(new, mine, old, strict=True)]
    _keep(level, layer, (both[0] if both[0] == both[1] else both) if any(both) else None)
    if sweep.get(layer) == (was.get("filter") or {}).get(layer):
        _keep(sweep, layer, copy.deepcopy((theirs.get("filter") or {}).get(layer)))
    _keep(section, "level", level or None)
    _keep(section, "filter", sweep or None)


def _keep(where: dict[str, Any], key: str, value: Any) -> None:
    if value is None:
        where.pop(key, None)
    else:
        where[key] = value


# --- writing it again ---------------------------------------------------------------------------


def arguments(spec: Mapping[str, Any]) -> dict[str, Any]:
    """The arguments of `compose.idea` a track came from; a track from elsewhere gets usual ones."""
    notes = spec.get("notes") if isinstance(spec.get("notes"), Mapping) else {}
    # A track from before there were other ways through the second drop has the plain one.
    known = {"second": "same"} | {name: copy.deepcopy(notes[name]) for name in _ARGUMENTS if name in notes} if "style" in notes else {}
    return {**known, "key": themes.key_name(_plain_key(spec)), "bpm": spec.get("bpm", 174)}


def _plain_key(spec: Mapping[str, Any]) -> str:
    match = re.match(r"\s*[A-Ga-g][#b]?\s*(?:minor|major|min|maj|m)?", str(spec.get("key") or "F minor"))
    return match[0] if match else "F minor"


def _changed(args: Mapping[str, Any], change: Mapping[str, Any]) -> dict[str, Any]:
    out = {**args, **{name: value for name, value in change.items() if name not in ("reroll", "theme")}}
    if change.get("reroll"):
        out["reroll"] = {**(args.get("reroll") or {}), **change["reroll"]}
    if "theme" in change:
        given = change["theme"] or {}
        base = args.get("theme") or {}
        if given.get("key") and base:
            # The parts it had come along into the key of the new one.
            base = themes.moved(base, given["key"])
        theme = {**base, **given}
        out["theme"] = {name: value for name, value in theme.items() if value is not None} or None
        if not set(out["theme"] or ()) & set(themes.PARTS):
            out["theme"] = None
    return out


def rewrite(spec: Mapping[str, Any], change: Mapping[str, Any], sections: Sequence[str] | None = None,
            layers: Sequence[str] | None = None) -> dict[str, Any]:
    """The track as if it had been written with `change`, arguments of `compose.idea`: `{"reroll": {"growl": 4}}`, `{"theme": {...}}`.

    `reroll` and `theme` add to what the track has. Only what the change makes different is replaced,
    in `sections` and `layers` if given.
    """
    if layers is not None:
        for layer in layers:
            _layer(layer)
    args = arguments(spec)
    into = _changed(args, change)
    own = isinstance(spec.get("notes"), Mapping) and "style" in spec["notes"]
    origin = compose.idea(**args) if own else None
    other = compose.idea(**into)
    places = _same_place(spec, other)
    chosen = pick(spec, sections)
    picks = []
    for i in chosen:
        if places[i] is None:
            continue
        for layer in layers or LAYERS:
            if not origin:
                differs = layer in (layers or _touched(change))
            else:
                was = _same_place(spec, origin)[i]
                differs = was is None or _meaning(origin, was, layer) != _meaning(other, places[i], layer)
            if differs:
                picks.append((i, layer))
    out = graft(spec, other, picks, origin)
    if not sections and not layers:
        # Sounds without a note of their own play the key's.
        out |= {part: other[part] for part in ("key", "bpm") if part in other}
        if own:
            out["notes"] = {**{name: value for name, value in out["notes"].items() if name not in _ARGUMENTS}, **other["notes"]}
    return out


def _touched(change: Mapping[str, Any]) -> set[str]:
    """The layers a change is about, for a track that `compose` didn't write."""
    theme, parts = change.get("theme") or {}, set(change.get("reroll") or ())
    out = {"sound": {"growl"}}.get(next(iter(parts & {"sound"}), ""), set()) | (parts & set(LAYERS))
    return out | ({"lead", "music"} if theme.get("melody") else set()) | ({"music"} if theme.get("chords") else set()) \
        | {layer for part, layer in (("bass", "sub"), ("drums", "drums"), ("growl", "growl"), ("voice", "vocal")) if theme.get(part)}


def _meaning(spec: Mapping[str, Any], i: int, layer: str) -> str:
    """What a lane plays, names spelled out, so two lanes can be compared."""
    section = spec["sections"][i]
    lane = str(section.get(layer) or "")
    patterns = {name: (spec.get("patterns") or {}).get(layer, {}).get(name) for name in re.findall(r"[a-z]\w*", lane)}
    used = {name for raw in patterns.values() if raw is not None for name in _sounds_in(raw, layer)}
    used |= {_LAYER_VOICE.get(layer, "")} if patterns else set()
    raw_sounds = spec.get("sounds") or {}
    sounds = {}
    while used:
        name = used.pop()
        if name in raw_sounds and name not in sounds:
            sounds[name] = raw_sounds[name]
            if isinstance(sounds[name], Mapping) and "base" in sounds[name]:
                used.add(sounds[name]["base"])
    return json.dumps([lane, patterns, sounds, (section.get("level") or {}).get(layer), (section.get("filter") or {}).get(layer)], sort_keys=True)


def differing(spec: Mapping[str, Any], other: Mapping[str, Any]) -> list[str]:
    """The sections that play something else in `other`, a later version of `spec`."""
    known, places = names(other), _same_place(other, spec)
    if any(spec.get(part) != other.get(part) for part in set(spec) | set(other) if part not in ("title", "notes", "sounds", "patterns", "sections")):
        return known
    return [name for i, name in enumerate(known) if places[i] is None
            or spec["sections"][places[i]].get("bars", 16) != other["sections"][i].get("bars", 16)
            or any(_meaning(spec, places[i], layer) != _meaning(other, i, layer) for layer in LAYERS)]


def takes(spec: Mapping[str, Any], layer: str, sections: Sequence[str] | None = None, *, turn: int = 0, count: int = 3) -> list[dict[str, Any]]:
    """Other takes of one layer: `[{"name", "spec"}]`. `turn` counts how often they were asked for.

    The layer `form` is the way the track goes: the second drop, the fills and which bass answers when.
    """
    args = arguments(spec)
    if layer == "form":
        return _other_ways(spec, args, sections, turn, count)
    _layer(layer)
    if layer == "lead":
        return _other_leads(spec, args, sections, turn, count)
    if layer not in _ROLLS:
        return []
    theme = args.get("theme") or {}
    fresh = _fresh(args, turn, count)
    changes: list[tuple[str, dict[str, Any]]] = []
    beats = [grids for grids in compose.BEATS.values() if grids != theme.get("drums")]
    for i in range(3 * count):
        name, rolled = _ROLLS[layer][i % len(_ROLLS[layer])]
        change: dict[str, Any] = {"reroll": {part: fresh + i + 1 for part in rolled if part != "beat"}}
        if "beat" in rolled:
            if theme.get("drums") and theme["drums"] not in compose.BEATS.values():
                # The beat is theirs: only its sounds change.
                name, change = "other kit", {"reroll": {"drums": fresh + i + 1}}
            else:
                change["theme"] = {"drums": beats[(turn * count + i) % len(beats)]}
        changes.append((name, change))
    return _different(spec, changes, sections, count)


def _fresh(args: Mapping[str, Any], turn: int, count: int) -> int:
    return turn * count + int(args.get("seed", 1)) * 1000


def _other_ways(spec: Mapping[str, Any], args: Mapping[str, Any], sections: Sequence[str] | None, turn: int, count: int) -> list[dict[str, Any]]:
    if "style" not in args:
        return []
    ways: list[tuple[str, dict[str, Any]]] = []
    if any(names(spec)[i].startswith("Drop 2") for i in pick(spec, sections)):
        ways = [(f"second drop {'like the first' if way == 'same' else way}", {"second": way}) for way in compose.SECONDS if way != args.get("second")]
    fills = [("other fills and answers", {"reroll": {"form": _fresh(args, turn, count) + i + 1}}) for i in range(2 * count)]
    return _different(spec, ways[turn * count:] + fills, sections, count)


def _different(spec: Mapping[str, Any], changes: Iterable[tuple[str, Mapping[str, Any]]], sections: Sequence[str] | None, count: int) -> list[dict[str, Any]]:
    """The first `count` of some changes that make a difference, to the track and to each other."""
    out: list[dict[str, Any]] = []
    for name, change in changes:
        made = rewrite(spec, change, sections)
        if not any(_alike(made, other) for other in (spec, *(one["spec"] for one in out))):
            out.append({"name": name, "spec": made})
        if len(out) == count:
            break
    return out


def _alike(a: Mapping[str, Any], b: Mapping[str, Any]) -> bool:
    return all((a.get(part) or {}) == (b.get(part) or {}) for part in ("sections", "patterns", "sounds"))


def _other_leads(spec: Mapping[str, Any], args: Mapping[str, Any], sections: Sequence[str] | None, turn: int, count: int) -> list[dict[str, Any]]:
    if not (args.get("theme") or {}).get("melody"):
        return []
    now = args["theme"].get("sound") or compose.STYLE_LEADS[args.get("style", "jump_up")]
    rest = [name for name in band.LEADS if name != now]
    return [{"name": name.replace("_", " "), "spec": rewrite(spec, {"theme": {"sound": name}}, sections)}
            for name in (rest[(turn * count + i) % len(rest)] for i in range(min(count, len(rest))))]


# --- by hand ------------------------------------------------------------------------------------


def only(spec: Mapping[str, Any], sections: Iterable[int], times: int = 1) -> dict[str, Any]:
    """The track with just these sections, `times` times in a row."""
    known, chosen = names(spec), list(sections)
    rounds = [{**spec["sections"][i], "name": known[i] + f" ({turn + 1})" * bool(turn)} for turn in range(times) for i in chosen]
    return _clean(copy.deepcopy({**spec, "sections": rounds}))


def _carry_part(cur: Any, old: Any, new: Any) -> Any:
    """Apply only the keys that changed from `old` to `new` on top of `cur`."""
    if isinstance(cur, Mapping) and isinstance(old, Mapping) and isinstance(new, Mapping):
        out = copy.deepcopy(dict(cur))
        for key in set(old) | set(new):
            if old.get(key) != new.get(key):
                if key not in new:
                    out.pop(key, None)
                else:
                    out[key] = _carry_part(out.get(key), old.get(key), new[key])
        return out
    return copy.deepcopy(new)


def carry(spec: Mapping[str, Any], before: Mapping[str, Any], after: Mapping[str, Any]) -> dict[str, Any]:
    """Do to `spec` what was done to `before` to get `after`; whatever else `spec` has by now stays."""
    was, then = _same_place(spec, before), _same_place(spec, after)
    picks = [(i, layer) for i in range(len(spec["sections"])) for layer in LAYERS
             if was[i] is not None and then[i] is not None and _meaning(before, was[i], layer) != _meaning(after, then[i], layer)]
    out = graft(spec, after, picks, before)
    for part in set(before) | set(after):
        if part not in ("sections", "patterns", "sounds", "title") and before.get(part) != after.get(part):
            if part not in after:
                out.pop(part, None)
            else:
                _keep(out, part, _carry_part(out.get(part), before.get(part), after.get(part)))
    return out


def sounds(spec: Mapping[str, Any], layer: str, sections: Sequence[str] | None = None, part: str | None = None) -> list[str]:
    """The sounds a layer plays in some sections; `part` of the drums is one of `tones.DRUMS`."""
    if part is not None and (layer != "drums" or part not in tones.DRUMS):
        raise ValueError(f"only the drums have parts: {', '.join(tones.DRUMS)}")
    return _played(spec, _layer(layer), pick(spec, sections), tones.DRUMS[part] if part else None)


def _played(spec: Mapping[str, Any], layer: str, chosen: Sequence[int], buses: Sequence[str] | None = None) -> list[str]:
    if not chosen:
        return []
    song = load(only(spec, chosen))
    return [name for name in dict.fromkeys(hit.sound for hit in song.hits(layer)) if buses is None or song.sounds[name].bus in buses]


def tone(spec: Mapping[str, Any], layer: str, steps: Mapping[str, float], sections: Sequence[str] | None = None, part: str | None = None) -> dict[str, Any]:
    """The sounds of a layer moved along `tones.AXES`: `{"bright": -0.5}` is darker. What it plays stays."""
    mine = sounds(spec, layer, sections, part)
    if not mine:
        raise ValueError(f"the {part or layer} plays nothing there")
    out = tones.moved(spec, mine, steps, pitched=layer != "drums")
    chosen, everywhere = pick(spec, sections), range(len(spec["sections"]))
    elsewhere = {name for other in LAYERS for name in _played(spec, other, [i for i in everywhere if other != layer or i not in chosen])}
    # A sound that is played elsewhere too stays what it is there.
    return graft(spec, out, [(i, layer) for i in chosen], origin=spec) if elsewhere & set(mine) else out


def louder(spec: Mapping[str, Any], layer: str, db: float, sections: Sequence[str] | None = None) -> dict[str, Any]:
    """`db` more (or less) of a layer, in some sections or in the whole mix."""
    _layer(layer)
    if isinstance(db, bool) or not isinstance(db, (int, float)) or not math.isfinite(db):
        raise ValueError(f"db must be a finite number, got {db!r}")
    out = copy.deepcopy(dict(spec))
    if not sections:
        mix = dict(out.get("mix") or {})
        out["mix"] = mix
        mix[layer] = round(max(-60.0, min(12.0, mix.get(layer, 0.0) + db)), 2)
        return out
    for i in pick(spec, sections):
        level = dict(out["sections"][i].get("level") or {})
        out["sections"][i]["level"] = level
        first, last = (round(max(-60.0, min(12.0, value + db)), 2) for value in _pair(level.get(layer)))
        level[layer] = first if first == last else [first, last]
    return out


def switch(spec: Mapping[str, Any], layer: str, on: bool, sections: Sequence[str] | None = None) -> dict[str, Any]:
    """Switch a layer off or on again in some sections. What is off waits in `notes`."""
    _layer(layer)
    out = copy.deepcopy(dict(spec))
    notes = out.get("notes") if isinstance(out.get("notes"), dict) else {}
    out["notes"] = notes
    off = notes.get("off") if isinstance(notes.get("off"), dict) else {}
    notes["off"] = off
    for i in pick(spec, sections):
        section, name = out["sections"][i], names(spec)[i]
        if on and layer in off.get(name, {}):
            section[layer] = off[name].pop(layer)
        elif not on and section.get(layer):
            off.setdefault(name, {})[layer] = section.pop(layer)
    notes["off"] = {name: lanes for name, lanes in off.items() if lanes}
    if not notes["off"]:
        del notes["off"]
    return out


def in_key(spec: Mapping[str, Any], theme: Mapping[str, Any]) -> dict[str, Any]:
    """A theme in the key of the track."""
    return themes.moved(theme, _plain_key(spec)) if "key" in theme else dict(theme)


def place(spec: Mapping[str, Any], theme: Mapping[str, Any], sections: Sequence[str]) -> dict[str, Any]:
    """Play a line somebody brought along as it is, in just these sections, whatever they were made of."""
    brought = themes.read(in_key(spec, theme))
    bar_s = 240.0 / float(spec.get("bpm", 174))
    lanes: dict[str, str] = {}
    other: dict[str, Any] = {"title": "", "sounds": {}, "patterns": {}, "sections": []}
    if brought.melody:
        lanes["lead"], other["patterns"]["lead"] = "tune", {"tune": themes.in_lead(brought.melody).text()}
        other["sounds"]["lead"] = (spec.get("sounds") or {}).get("lead") or band.lead(brought.sound or compose.STYLE_LEADS[arguments(spec).get("style", "jump_up")])
    if brought.bass:
        lanes["sub"], other["patterns"]["sub"] = "hum", {"hum": themes.in_bass(brought.bass).text()}
        if "sub" in (spec.get("sounds") or {}):
            other["sounds"]["sub"] = spec["sounds"]["sub"]
    if brought.drums:
        bars = compose.beats(brought.drums)
        lanes["drums"] = " ".join(f"mine{i}" for i in range(1, len(bars) + 1))
        other["patterns"]["drums"] = {f"mine{i}": grids for i, grids in enumerate(bars, 1)}
        other["sounds"] |= {name: sound for name, sound in (spec.get("sounds") or {}).items() if any(name in grids for grids in bars)}
    if brought.growl:
        sounds, said = compose.mouths(brought.growl, bar_s)
        lanes["growl"], other["patterns"]["growl"] = "said", {"said": " | ".join(said)}
        other["sounds"] |= sounds
    if brought.voice:
        sounds, said = compose.sung(brought.voice, _plain_key(spec), random.Random(0))
        lanes["vocal"] = " ".join(name for name in ("sing", "sing2") if name in said) or ("-*7 launch" if "launch" in said else "-*3 call1 -*3 call2")
        other["patterns"]["vocal"] = said
        other["sounds"] |= sounds
    chosen = pick(spec, sections)
    other["sections"] = [{"name": name, "bars": 8, **lanes} for name in names(spec)]
    return graft(spec, other, [(i, layer) for i in chosen for layer in lanes])
