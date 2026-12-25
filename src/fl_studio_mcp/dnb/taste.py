"""What somebody tends to pick by ear, across all their tracks: kept in `taste.json` next to these, readable and easy to correct.

Every pick says "this one rather than those". The model asks for the place on the axes of `tones` that
explains the picks best, and starts in the middle, with what is usual. It ranks takes, tells the
search for a sound (`hunt`) where to look and turns the sounds of a new track a little; one offer
always comes from somewhere else, so that a taste can change.
"""

from __future__ import annotations

import json
import math
import time
from collections.abc import Iterator, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from ..state_store import atomic_write_text, state_lock
from . import edit, tones
from .spec import LAYERS, STEPS, load

Pick = tuple[Sequence[Mapping[str, float]], int]  # The traits of everything that was on offer, and which of it was picked.

# Where a sound is heard: a layer, or an instrument of the drums.
PLACES: Mapping[str, tuple[str, str | None]] = {**{part: ("drums", part) for part in tones.DRUMS}, **{layer: (layer, None) for layer in LAYERS}}
_CALLED = {"music": "pads", "vocal": "voice", "fx": "effects"}
# What a line can be, besides the sounds that play it.
_LINE = {"busy": ("sparser", "busier"), "held": ("choppier", "more held")}
WORDS: Mapping[str, tuple[str, str]] = {**tones.AXES, **_LINE}
# Usual hits per bar and steps per hit of a layer.
_USUAL = {"drums": (7.0, 1.0), "sub": (3.0, 3.5), "growl": (2.0, 2.2), "vocal": (0.2, 11.0), "music": (0.65, 24.0), "lead": (4.0, 3.0), "fx": (0.4, 18.0)}

_SHARP = 3.0  # How much worse a sound gets away from the best place; higher trusts every single pick more.
_WIDE = 0.8  # How far from the usual somebody's taste may well be.
_OLD = 0.5  # A pick made in another search counts this much.
_KEPT = 500
_PULL = 0.7  # A new track goes this much of the way.
_TOLD, _SURE = 0.15, 1.3  # Worth saying: this far from the usual, and this many standard deviations (with `_OLD` about one claim in fifteen is chance).


def traits(spec: Mapping[str, Any], sections: Sequence[str] | None = None) -> dict[str, float]:
    """What some sections sound like, as `{"snare.bright": 0.4, "growl.busy": -0.2}`, 0 being usual."""
    song = load(edit.only(spec, edit.pick(spec, sections)))
    out: dict[str, float] = {}
    for layer in LAYERS:
        hits = list(song.hits(layer))
        if not hits:
            continue
        names = list(dict.fromkeys(hit.sound for hit in hits))
        parts = {part: [name for name in names if song.sounds[name].bus in buses] for part, buses in tones.DRUMS.items()} if layer == "drums" else {layer: names}
        for place, mine in parts.items():
            out |= {f"{place}.{axis}": at for axis, at in tones.positions(spec, mine, pitched=layer != "drums").items()}
        bars = sum(one.bars for one in song.sections if any(one.start * STEPS <= hit.step < (one.start + one.bars) * STEPS for hit in hits))
        often, long = _USUAL[layer]
        out[f"{layer}.busy"] = _beyond(len(hits) / bars, often)
        if layer != "drums":
            out[f"{layer}.held"] = _beyond(sum(hit.length for hit in hits) / len(hits), long)
    return {name: round(at, 3) for name, at in out.items()}


def _beyond(value: float, usual: float) -> float:
    return max(-1.5, min(1.5, math.log2(value / usual) / 1.5))


def compared(options: Sequence[Mapping[str, float]]) -> list[dict[str, float]]:
    """Only the traits that all options have and that tell them apart."""
    shared = [name for name in options[0] if all(name in one for one in options) and max(one[name] for one in options) - min(one[name] for one in options) >= 0.05]
    return [{name: one[name] for name in shared} for one in options]


def called(place: str) -> str:
    return _CALLED.get(place, place)


@dataclass(frozen=True)
class Leaning:
    """Where the picks point: the best place on every trait that ever told options apart, and how unsure that is."""

    ideal: Mapping[str, float]
    unsure: Mapping[str, float]

    def at(self, place: str) -> dict[str, float]:
        return {name.partition(".")[2]: value for name, value in self.ideal.items() if name.startswith(f"{place}.")}

    def told(self) -> dict[str, float]:
        """What is clear enough to be said, the clearest first."""
        clear = {name: abs(value) / self.unsure[name] for name, value in self.ideal.items() if abs(value) >= _TOLD}
        return {name: self.ideal[name] for name in sorted(clear, key=lambda name: -clear[name]) if clear[name] >= _SURE}

    def far(self, found: Mapping[str, float]) -> float:
        """How far something is from the best place, as far as that is known."""
        return sum(max(0.0, 1 - self.unsure[name] / _WIDE) * (found[name] - best) ** 2 for name, best in self.ideal.items() if name in found)


def lean(picks: Sequence[Pick], weights: Sequence[float]) -> Leaning:
    """Fit the best place to the picks: a multinomial logit with `-_SHARP / 2 * distance ** 2` as the liking."""
    names = sorted({name for options, _ in picks for name in options[0]})
    if not names:
        return Leaning({}, {})
    import numpy as np

    most, column = max(len(options) for options, _ in picks), {name: i for i, name in enumerate(names)}
    x = np.zeros((len(picks), most, len(names)))
    missing = np.ones((len(picks), most), bool)
    for n, (options, _) in enumerate(picks):
        missing[n, :len(options)] = False
        for i, option in enumerate(options):
            for name, at in option.items():
                x[n, i, column[name]] = at
    weight = np.asarray(weights, float)
    picked = x[np.arange(len(picks)), [i for _, i in picks]]
    prior = np.eye(len(names)) / (_SHARP * _WIDE) ** 2
    pull, curve = np.zeros(len(names)), prior
    for _ in range(25):
        liking = x @ pull - _SHARP / 2 * (x ** 2).sum(-1)
        liking[missing] = -np.inf
        chance = np.exp(liking - liking.max(1, keepdims=True))
        chance *= (weight / chance.sum(1))[:, None]
        mean = np.einsum("ni,nid->nd", chance, x)
        curve = prior + np.einsum("ni,nid,nie->de", chance, x, x) - np.einsum("n,nd,ne->de", 1 / weight, mean, mean)
        step = np.linalg.solve(curve, weight @ picked - mean.sum(0) - prior @ pull)
        pull = pull + step * min(1.0, 3.0 / (float(np.abs(step).max()) + 1e-9))
        if np.abs(step).max() < 1e-3:
            break
    unsure = np.sqrt(np.diag(np.linalg.inv(curve))) / _SHARP
    # Beyond the ends of an axis there is nothing to hear.
    return Leaning({name: max(-1.0, min(1.0, float(pull[i] / _SHARP))) for name, i in column.items()}, {name: float(unsure[i]) for name, i in column.items()})


class Taste:
    """The taste of whoever works in a folder of tracks."""

    def __init__(self, folder: Path) -> None:
        self.file = Path(folder) / "taste.json"

    def read(self) -> dict[str, Any]:
        try:
            found = json.loads(self.file.read_text(encoding="utf-8"))
        except (FileNotFoundError, ValueError):
            found = {}
        return {"on": True, "picks": [], "said": [], **(found if isinstance(found, dict) else {})}

    @contextmanager
    def _change(self) -> Iterator[dict[str, Any]]:
        with state_lock("taste", base_dir=self.file.parent, always_lock=True, timeout=15.0):
            state = self.read()
            yield state
            atomic_write_text(self.file, json.dumps(state, ensure_ascii=False, indent=1))

    def learn(self, options: Sequence[Mapping[str, float]], picked: int, search: str) -> None:
        """Remember that of these `traits` number `picked` was chosen by ear. `search` names what the pick was a part of."""
        if not options[0] or not self.read()["on"]:
            return
        with self._change() as state:
            state["picks"] = [*state["picks"], {"at": round(time.time(), 1), "search": search, "options": [dict(one) for one in options], "picked": picked}][-_KEPT:]

    def leaning(self, own: Sequence[Pick] = (), search: str | None = None) -> Leaning:
        """What the picks say so far. `own` are those of the search going on, which count fully, also when the memory is off."""
        state = self.read()
        old = [(pick["options"], pick["picked"]) for pick in state["picks"] if pick["search"] != search] if state["on"] else []
        return lean([*own, *old], [1.0] * len(own) + [_OLD] * len(old))

    def told(self) -> dict[str, Any]:
        """All of it in words: `leans` one by one, so that each can be taken back, and what was `said`."""
        state = self.read()
        leans = [{"trait": name, "text": text(name, best)} for name, best in self.leaning().told().items()]
        return {"on": state["on"], "picks": len(state["picks"]), "leans": leans, "said": state["said"]}

    def towards(self, spec: Mapping[str, Any]) -> tuple[dict[str, Any], str]:
        """A track with its sounds turned to what was clearly liked before, and that in words."""
        out, said = dict(spec), []
        liked = {name: best for name, best in self.leaning().told().items() if name.partition(".")[2] in tones.AXES}
        now = traits(spec) if liked else {}
        for place, (layer, part) in PLACES.items():
            wanted = {name.partition(".")[2]: _PULL * (best - now[name]) for name, best in liked.items() if name in now and name.startswith(f"{place}.")}
            # A step nobody hears would only be one more thing changed.
            if steps := {axis: round(step, 2) for axis, step in wanted.items() if abs(step) >= tones.LEAST}:
                out = edit.tone(out, layer, steps, part=part)
                said.append(f"{tones.words(steps)} {called(place)}")
        return out, ", ".join(said)

    # --- by hand -------------------------------------------------------------------------------

    def correct(self, said: Mapping[str, Any], by: str = "you") -> None:
        """Any of `say` (words to keep), `forget` (a trait, the id of a note, or 'all') and `on`."""
        if unknown := sorted(set(said) - {"say", "forget", "on"}):
            raise ValueError(f"a taste can be told to say, forget or be on, not {unknown[0]!r}")
        if said.get("forget") is not None:
            self.forget(None if said["forget"] == "all" else said["forget"])
        if said.get("say"):
            self.say(said["say"], by)
        if said.get("on") is not None:
            self.switch(said["on"] is True)

    def forget(self, what: str | int | None = None) -> None:
        """Take back one trait (`growl.bright`), one of the notes by its id, or everything learned (None)."""
        with self._change() as state:
            if what is None:
                state["picks"] = []
            elif isinstance(what, int):
                if not any(one["id"] == what for one in state["said"]):
                    raise ValueError(f"there is no note {what} on the taste")
                state["said"] = [one for one in state["said"] if one["id"] != what]
            else:
                place, _, axis = what.partition(".")
                if place not in PLACES or axis not in WORDS:
                    raise ValueError(f"there is nothing called {what!r} to forget; it is a place and what it is like, such as 'growl.bright'")
                # Only what was picked up to now: a taste can still change to it.
                for pick in state["picks"]:
                    pick["options"] = [{name: at for name, at in one.items() if name != what} for one in pick["options"]]
                state["picks"] = [pick for pick in state["picks"] if pick["options"][0]]

    def say(self, words: str, by: str) -> None:
        """Keep something about the taste that no axis can say: 'loves ragga shouts, hates risers'."""
        words = str(words).strip()[:400]
        if not words:
            raise ValueError("the note is empty")
        with self._change() as state:
            state["said"].append({"id": 1 + max((one["id"] for one in state["said"]), default=0), "text": words, "by": by, "at": round(time.time(), 1)})

    def switch(self, on: bool) -> None:
        """Off: nothing is learned and nothing learned is used."""
        with self._change() as state:
            state["on"] = bool(on)


def text(trait: str, at: float) -> str:
    """`growl.bright` at -0.4 -> `darker growl`."""
    place, _, axis = trait.partition(".")
    return f"{tones.words({axis: at}, named=WORDS)} {called(place)}"
