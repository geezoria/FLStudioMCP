"""Sounds in words: which controls make one darker, rougher or longer, as positions from -1 to 1.

0 is what the generator usually writes. `edit.tone` moves the sounds of a layer along these axes,
the gallery (`hunt`) searches on them and `taste` remembers where on them the picks were. Pure Python.
"""

from __future__ import annotations

import copy
import math
from collections.abc import Iterable, Mapping
from typing import Any

from .spec import VOICE_BUS, merge

# Axis: what less of it is called, and more.
AXES: Mapping[str, tuple[str, str]] = {
    "bright": ("darker", "brighter"), "rough": ("smoother", "rougher"), "hard": ("rounder", "harder"), "pitch": ("deeper", "higher"),
    "length": ("shorter", "longer"), "punch": ("softer", "punchier"), "body": ("thinner", "fuller"), "noise": ("cleaner", "noisier"),
    "ring": ("plainer", "more ringing"), "motion": ("more closing", "more opening"), "fall": ("more falling", "more rising"), "width": ("tighter", "thicker"),
    "space": ("closer", "roomier"), "sway": ("steadier", "more swaying"),
}
# A parameter and its values at -1 and 1, the usual one in the middle; frequencies and times go by ratio. A sound stops at the limits of its voice.
_Control = tuple[str, float, float]
_AXES: Mapping[str, Mapping[str, tuple[_Control, ...]]] = {
    "kick": {"pitch": (("tone_hz", 40, 60), ("punch_hz", 125, 320)), "length": (("length_ms", 75, 200),), "punch": (("click", 0.5, 1.1),),
             "noise": (("trail", 0, 1),), "hard": (("drive_db", -2, 6),)},
    "snare": {"pitch": (("tone_hz", 165, 245), ("ping_hz", 470, 900)), "length": (("length_ms", 70, 225),), "punch": (("crack", 0.05, 0.95),),
              "body": (("body", 0.3, 0.9),), "noise": (("noise", 0.25, 0.9),), "hard": (("drive_db", -1, 7),)},
    "top": {"bright": (("bright", 0.05, 0.95),), "length": (("length_ms", 50, 180),), "body": (("body", 0.0, 0.8),), "pitch": (("body_hz", 230, 520),)},
    "hat": {"bright": (("bright", 0.05, 0.95),), "length": (("length_ms", 24, 85),)},
    "crash": {"bright": (("bright", 0.05, 0.95),), "length": (("length_s", 1.0, 3.2),)},
    "tom": {"pitch": (("tone_hz", 55, 105),), "length": (("length_ms", 90, 260),), "hard": (("drive_db", 0, 12),)},
    "sub": {"rough": (("rasp", -0.2, 0.6), ("dirt", 0, 0.5), ("rasp_hz", 350, 1100)), "hard": (("drive_db", 4, 20),), "punch": (("attack_harmonics", 0, 1),)},
    "growl": {"bright": (("throat", -6, 6), ("bright_db", -9, 9)), "rough": (("bite_db", 2, 28), ("grit", 0, 0.9)), "length": (("gate", 0.5, 1.0),),
              "ring": (("ring", 0, 0.75), ("sharpness", 0.3, 1.1)), "fall": (("bend", 8, -5),)},
    "bark": {"bright": (("open_from", 700, 6000), ("open_to", 2200, 13000), ("bright_db", -7, 12)), "rough": (("bite_db", 22, 40), ("grit", 0.5, 1.0)),
             "pitch": (("tone_hz", 330, 1050),), "length": (("gate", 0.4, 0.95),), "ring": (("tone_db", 0, 18), ("focus", 5, 22)),
             "motion": (("open_from", 6000, 700), ("open_to", 2200, 13000)), "fall": (("fall", -6, 7),), "width": (("swarm", 0, 60),)},
    "horn": {"bright": (("bright", 0.05, 0.65),), "rough": (("fm", 0, 0.6), ("drive_db", 0, 16)), "motion": (("open_s", 0.5, 0.04),), "space": (("room", 0.15, 0.9),)},
    "shout": {"rough": (("rasp", 0, 1),), "width": (("crowd", 0, 0.8),), "space": (("room", 0, 0.7),)},
    "pad": {"bright": (("bright", 0.5, 1.0),), "noise": (("air", 0.3, 1.2),), "hard": (("drive_db", 10, 34),), "sway": (("movement", 0, 1),),
            "space": (("room", 0, 0.8), ("width", 0.4, 1.0))},
    "lead": {"bright": (("bright", 0.05, 0.75),), "ring": (("hollow", 0, 1),), "width": (("detune", 0, 1),), "sway": (("vibrato", 0, 0.8),),
             "noise": (("breath", 0, 0.8),), "punch": (("attack_ms", 90, 0.8),), "hard": (("drive_db", 0, 16),)},
    "siren": {"bright": (("bright", 0.1, 0.9),), "hard": (("drive_db", 0, 12),)},
    # Recordings and what is stacked from them.
    "sample": {"bright": (("air_db", -10, 10),), "pitch": (("semis", -5, 5),), "punch": (("punch", -8, 8),), "hard": (("drive_db", -9, 9),),
               "space": (("room", -0.45, 0.45),)},
}
_BY_RATIO = ("_hz", "_ms", "_s", "open_from", "open_to")
# The drums are three instruments, every other layer is one.
DRUMS = {"kick": ("kick",), "snare": ("snare",), "hats": ("tops", "perc")}
LEAST = 0.12  # A smaller step isn't worth a word.


def described(spec: Mapping[str, Any], name: str, _seen: frozenset[str] = frozenset()) -> dict[str, Any]:
    """A sound with everything it takes from the one it is based on, `voice` filled in."""
    if name in _seen:
        raise ValueError(f"sounds.{name}.base forms a cycle")
    raw = dict((spec.get("sounds") or {}).get(name) or {})
    base = raw.pop("base", None)
    out = merge(described(spec, base, _seen | {name}), raw) if base else raw
    if not any(source in out for source in ("voice", "sample", "instrument", "layers")) and name in VOICE_BUS:
        out["voice"] = name
    return out


def _axes(sound: Mapping[str, Any], *, pitched: bool) -> dict[str, tuple[_Control, ...]]:
    voice = sound.get("voice") or ("sample" if any(source in sound for source in ("sample", "layers", "instrument")) else "")
    # A recording that is in tune has to stay in tune.
    return {axis: controls for axis, controls in _AXES.get(voice, {}).items() if not (voice == "sample" and axis == "pitch" and pitched)}


def _value(sound: Mapping[str, Any], param: str) -> float:
    if param in sound:
        return float(sound[param])
    from .samples import SHAPE
    from .voices import VOICES

    return float((VOICES[sound["voice"]].params if sound.get("voice") else SHAPE)[param].default or 0.0)


def _limits(sound: Mapping[str, Any], param: str) -> tuple[float, float]:
    from .samples import SHAPE
    from .voices import VOICES

    limits = (VOICES[sound["voice"]].params if sound.get("voice") else SHAPE)[param]
    return (0.0 if limits.lo is None else float(limits.lo)), (0.0 if limits.hi is None else float(limits.hi))


def _place(value: float, control: _Control) -> float:
    param, lo, hi = control
    if param.endswith(_BY_RATIO):
        value, lo, hi = math.log(max(value, 1e-3)), math.log(lo), math.log(hi)
    return 2.0 * (value - lo) / (hi - lo) - 1.0


def _at(place: float, control: _Control) -> float:
    param, lo, hi = control
    share = (place + 1.0) / 2.0
    if param.endswith(_BY_RATIO):
        return lo * math.exp(max(-700.0, min(700.0, share * math.log(hi / lo))))
    return lo + (hi - lo) * share


def positions(spec: Mapping[str, Any], names: Iterable[str], *, pitched: bool = True) -> dict[str, float]:
    """Where the sounds are on each of their axes, on average."""
    found: dict[str, list[float]] = {}
    for name in names:
        sound = described(spec, name)
        for axis, controls in _axes(sound, pitched=pitched).items():
            places = [max(-1.5, min(1.5, _place(_value(sound, control[0]), control))) for control in controls]
            found.setdefault(axis, []).append(sum(places) / len(places))
    return {axis: sum(places) / len(places) for axis, places in found.items()}


def room(spec: Mapping[str, Any], names: Iterable[str], *, pitched: bool = True) -> dict[str, tuple[float, float]]:
    """How far the sounds can go on each axis before their voices stop them, within -1 to 1."""
    found: dict[str, list[tuple[float, float]]] = {}
    for name in names:
        sound = described(spec, name)
        for axis, controls in _axes(sound, pitched=pitched).items():
            for control in controls:
                lo, hi = _limits(sound, control[0])
                found.setdefault(axis, []).append((_place(min(hi, max(lo, _at(-1.0, control))), control), _place(min(hi, max(lo, _at(1.0, control))), control)))
    return {axis: (sum(low for low, _ in ends) / len(ends), sum(high for _, high in ends) / len(ends)) for axis, ends in found.items()}


def moved(spec: Mapping[str, Any], names: Iterable[str], steps: Mapping[str, float], *, pitched: bool = True) -> dict[str, Any]:
    """The track with its sounds moved along the axes, by 1 from the usual to the far end. An axis a sound hasn't is ignored."""
    if unknown := sorted(set(steps) - set(AXES)):
        raise ValueError(f"there is no {unknown[0]!r}; a sound can be {', '.join(f'{axis} ({less} / {more})' for axis, (less, more) in AXES.items())}")
    for axis, amount in steps.items():
        if isinstance(amount, bool) or not isinstance(amount, (int, float)) or not math.isfinite(amount):
            raise ValueError(f"{axis} step must be a finite number, got {amount!r}")
    out = copy.deepcopy(dict(spec))
    sounds = out.setdefault("sounds", {})
    chosen = list(dict.fromkeys(names))
    chosen_set = set(chosen)
    after: dict[str, dict[str, Any]] = {}

    def new(name: str) -> dict[str, Any]:
        if name not in after:
            sound = described(spec, name)
            if name in chosen_set:
                wanted: dict[str, float] = {}
                for axis, controls in _axes(sound, pitched=pitched).items():
                    for control in controls if steps.get(axis) else ():
                        # Two axes can share a control: both have their say.
                        place = _place(wanted.get(control[0], _value(sound, control[0])), control)
                        wanted[control[0]] = _at(place + steps[axis], control)
                for param, value in wanted.items():
                    lo, hi = _limits(sound, param)
                    sound[param] = float(f"{min(hi, max(lo, value)):.4g}")
            after[name] = sound
        return after[name]

    for name in chosen:
        mine = dict(sounds.get(name) or {})
        inherited = new(mine["base"]) if "base" in mine else {}
        was = described(spec, name)
        for param, value in new(name).items():
            if param in inherited and inherited[param] == value:
                mine.pop(param, None)
            elif param in inherited or value != was.get(param):
                mine[param] = value
        if mine:
            sounds[name] = mine
    return out


def words(steps: Mapping[str, float], most: int = 3, named: Mapping[str, tuple[str, str]] = AXES) -> str:
    """`{"bright": -0.6, "length": 0.2}` -> `darker, a bit longer`."""
    told = sorted((axis for axis in steps if abs(steps[axis]) >= LEAST), key=lambda axis: -abs(steps[axis]))[:most]
    return ", ".join(("a bit " if abs(steps[axis]) < 0.3 else "much " if abs(steps[axis]) > 0.9 else "") + named[axis][steps[axis] > 0] for axis in told) or "about the same"
