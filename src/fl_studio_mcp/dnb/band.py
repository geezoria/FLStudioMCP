"""The sounds generated tracks are played with, as entries for a spec's `sounds`.

The engine makes all of them. Only the voices of real people come from the library FL Studio
installs; without it a track has none.
"""

from __future__ import annotations

import random
from collections.abc import Mapping, Sequence
from typing import Any

from .library import FACTORY
from .theory import Chord, names, near

Sounds = dict[str, dict[str, Any]]

# What a tune can be played on: the lead synth in four tempers and instruments of FL Studio's library.
LEADS: dict[str, dict[str, Any]] = {
    "hollow": {"hollow": 0.9, "bright": 0.3, "breath": 0.5, "vibrato": 0.4, "detune": 0.35, "attack_ms": 14, "db": 3},
    "pluck": {"hollow": 0.35, "bright": 0.5, "decay_s": 0.9, "detune": 0.6, "vibrato": 0, "breath": 0.1, "attack_ms": 1, "db": 7},
    "saw": {"hollow": 0, "bright": 0.45, "detune": 0.9, "vibrato": 0.25, "breath": 0.15, "drive_db": 11, "width": 0.8, "db": 1.5},
    "whistle": {"hollow": 1, "bright": 0.12, "breath": 0.8, "vibrato": 0.8, "detune": 0, "attack_ms": 30, "drive_db": 2, "db": 2},
    **{name: {"instrument": name, "notes": "A4", "bus": "lead", "db": db} for name, db in
       (("piano", -3.0), ("rhodes", -7.5), ("strings", 5.5), ("choir", -5.0), ("clean_guitar", -3.0), ("brass", -7.0))},
}

# Voices by what they are good for: a call while the drums rest, the last word before a drop. With their loudness.
CALLS = (("Laurie Webb Jump Up", -13.8), ("Laurie Webb Dont Stop", -12.5), ("Laurie Webb Dance", -13.6), ("Laurie Webb Come On A", -8.9),
         ("VOC Respect", -13.9), ("VOC Thats Right", -11.6), ("VOC Push It", -13.8), ("VOC Need Beat", -12.4), ("VOC Yeah", -9.0))
LAUNCHES = (("VOC Lets Go", -11.8), ("Laurie Webb Come On B", -8.3), ("VOC Push It", -13.8))

# The basses, fitted to finished drops: `a`-`d` are short, `l`-`o` long. They are close to noise on
# purpose: a bass with a clear tone sings, and singing basses are what makes a drop sound like a toy.
_BARKS: dict[str, tuple[str, dict[str, Any]]] = {
    "a": ("snap", {"tone_hz": 680, "tone_db": 9.5, "second_db": 6, "focus": 11, "open_from": 2300, "open_to": 7600, "fm_from": 3.2, "fm_to": 3.2,
                   "swarm": 42, "bite_db": 34, "grit": 0.48, "fall": 1.3, "bright_db": 9.5, "low_cut": 320, "clash": "seventh"}),
    "b": ("bite", {"tone_hz": 370, "tone_db": 12, "second_db": 11, "focus": 14.5, "open_from": 1650, "open_to": 2700, "fm_from": 0.4, "fm_to": 2.3,
                   "swarm": 54, "bite_db": 31, "grit": 0.95, "fall": -1.2, "bright_db": 2.8, "low_cut": 250, "clash": "octave"}),
    "c": ("spit", {"tone_hz": 675, "tone_db": 4.6, "second_db": 4.7, "focus": 10, "open_from": 1630, "open_to": 9300, "fm_from": 1.3, "fm_to": 4.8,
                   "swarm": 21, "bite_db": 33, "grit": 0.93, "fall": 2.6, "bright_db": -4, "low_cut": 320, "clash": "twelfth"}),
    "d": ("gnaw", {"tone_hz": 430, "tone_db": 5.7, "second_db": 5.2, "focus": 16, "open_from": 1350, "open_to": 5400, "fm_from": 8.3, "fm_to": 3,
                   "swarm": 3, "bite_db": 21, "grit": 0.95, "fall": 2.4, "bright_db": 5, "low_cut": 260, "clash": "seventh"}),
}
# The long ones: like a short one, but they open or close while they last.
_LONG = (
    ("a", {"tone_hz": 560, "open_from": 900, "open_to": 8000, "fall": 5, "gate": 0.8}),
    ("c", {"tone_hz": 820, "open_from": 7000, "open_to": 1400, "fall": -5, "gate": 0.8}),
    ("a", {"tone_hz": 470, "open_from": 700, "open_to": 7000, "fm_from": 2, "fm_to": 4.5, "fall": 7, "gate": 0.85}),
)
_LAST_LONG = ("b", {"tone_hz": 300, "open_from": 5200, "open_to": 900, "fm_from": 2.6, "fm_to": 0.6, "fall": -6, "gate": 0.8})
# Two ways to talk, for tracks whose growls say words.
_TALKERS = ({"throat": 2.4, "bite_db": 14, "grit": 0.42, "sharpness": 0.77, "body_db": 5.5},
            {"throat": 4.7, "bite_db": 12, "grit": 0.55, "sharpness": 0.86, "body_db": 5})


def samples() -> list[str]:
    """Every file of the library a track may use."""
    return [f"{FACTORY}Vocals/{name}" for name in dict.fromkeys(name for name, _ in (*CALLS, *LAUNCHES))]


def drums(rng: random.Random) -> Sounds:
    """Kick, snare and tops, and quiet ones for the intro."""
    return {
        "kick": {"tone_hz": rng.choice((46, 48, 48, 50))}, "kick2": {"base": "kick", "length_ms": 105, "sweep": 1.3, "trail": 0.4},
        "snare": {"body": 0.8, "noise": 0.58, "tone_hz": rng.choice((196, 202, 202, 210))},
        "top": {"seed": rng.randint(1, 9)}, "top_long": {"voice": "top", "open": 1, "seed": rng.randint(1, 9)},
        "tick": {"voice": "top", "body": 0.2, "db": -9}, "hat": {"db": 1}, "roll": {"voice": "snare", "length_ms": 90, "body": 0.4, "db": -3},
        "crash": {}, "impact": {},
    }


def barks(rng: random.Random) -> tuple[Sounds, dict[str, str]]:
    """The basses of a drop and the letter each has in a line. Every track bends them a little."""

    def bent(look: dict[str, Any]) -> dict[str, Any]:
        out = dict(look)
        for key, spread in (("tone_hz", 0.1), ("open_from", 0.15), ("open_to", 0.15), ("fm_from", 0.2), ("fm_to", 0.2)):
            if key in out:
                value = out[key] * (1 + rng.uniform(-spread, spread))
                out[key] = round(value, 1) if key.startswith("fm") else round(value / 10) * 10
        out["fall"] = round(out["fall"] + rng.uniform(-0.5, 0.5), 1)
        return out

    sounds: Sounds = {name: {"voice": "bark", **bent(look)} for name, look in _BARKS.values()}
    letters = {letter: name for letter, (name, _) in _BARKS.items()}
    long = rng.sample(_LONG, 2)
    # Two of the long ones wait for the second drop.
    for (letter, name), (base, look) in zip({"l": "yawn", "m": "howl", "n": "moan", "o": "snore"}.items(),
                                            (*long, *(look for look in _LONG if look not in long), _LAST_LONG), strict=True):
        sounds[name] = {"base": letters[base], **bent(look)}
        letters[letter] = name
    return sounds, letters


def talkers(words: Sequence[str], taken: Sequence[str], rng: random.Random) -> tuple[Sounds, dict[str, str]]:
    """The same letters for growls that say `words`: two mouths take turns."""
    sounds: Sounds = {}
    letters: dict[str, str] = {}
    looks = [{**look, "throat": round(look["throat"] + rng.uniform(-0.8, 0.8), 1), "bite_db": round(look["bite_db"] + rng.uniform(-2, 3)),
              "grit": round(look["grit"] + rng.uniform(-0.07, 0.07), 2)} for look in _TALKERS]
    for i, letter in enumerate("abcdlm"):
        word, mouth = words[i % len(words)], int(letter in "cdm")
        name = word
        while name in sounds or name in taken:
            name += "2"
        look = {**looks[mouth], "throat": round(looks[mouth]["throat"] + (0, 0.7, -0.6)[i // 2], 1)}
        sounds[name] = {"voice": "growl", "say": word, **look, "width": 0.9, "db": -4}
        letters[letter] = name
    return sounds, {**letters, "n": letters["m"], "o": letters["l"]}


def music(used: Sequence[Chord], tonic: Chord, seventh: bool, skank: bool, bar_s: float, rng: random.Random) -> Sounds:
    """Two bars of pad per chord, off-beat chops, the wall of a build and the horns that call over the intro."""
    tone = {"drive_db": rng.choice((20, 23, 26)), "bright": round(rng.uniform(0.7, 0.85), 2), "air": round(rng.uniform(0.8, 1.0), 2), "width": 0.6,
            "db": -3.5}
    chop = {"voice": "pad", "stab_s": 0.2, "movement": 0, "air": 0.1, "width": 0.9, "bright": 0.6, "drive_db": 8, "room": 0.3, "db": -7}
    out: Sounds = {}
    for chord in used:
        first = f"pad_{used[0].name}"
        out[f"pad_{chord.name}"] = {"notes": names(chord.deep(seventh)),
                                    **({"voice": "pad", "length_s": round(2 * bar_s, 2), **tone} if chord == used[0] else {"base": first})}
        if skank:
            out[f"chop_{chord.name}"] = {"notes": names(chord.close(61.5)), **(chop if chord == used[0] else {"base": f"chop_{used[0].name}"})}
    low = near(tonic.root, 41)
    out["wall"] = {"voice": "pad", "notes": names([low, low + 7, low + 12, low + 12 + tonic.third, low + 19, low + 24]), "length_s": round(bar_s, 2),
                   "drive_db": 30, "bright": 0.9, "air": 1, "room": 0.1, "width": 0.6}
    # Where the horn slides, in semitones above the root under middle C: it falls and climbs back.
    root = near(tonic.root, 53)
    call, reply = rng.sample(((19, 3, 10, 15), (15, 7, 10, 12), (12, 0, 7, 15), (10, 3, 7, 12), (19, 12, 15, 10)), 2)
    out["horn"] = {"voice": "horn", "notes": names([root + tonic.above(n) for n in call]), "glide": 0.5, "length_s": 1.3, "open_s": 0.1, "bright": 0.3,
                   "fm": 0.2, "drive_db": 6, "room": 0.6, "bus": "fx", "db": -8}
    out["horn2"] = {"base": "horn", "notes": names([root + tonic.above(n) for n in reply])}
    return out


def basses(tonic: Chord, root: int) -> Sounds:
    """The sub, a clean one to play under growls, a boom for intros and two low tones that move under a stomp."""
    top = near(tonic.root, 53)
    return {
        "sub": {}, "clean": {"voice": "sub", "rasp": 0.2}, "boom": {"notes": names([root, root + 1, root, root - 1]), "db": -5},
        "slide": {"voice": "boom", "notes": names([top, top - 5]), "length_s": 1.35, "glide": 0.35, "drive_db": 7, "db": -16},
        "slide2": {"base": "slide", "notes": names([top - 5, top - 12 + tonic.above(10)])},
    }


def lead(sound: str | Mapping[str, Any]) -> dict[str, Any]:
    """The sound a tune is played on: one of `LEADS` or a definition of its own."""
    if isinstance(sound, Mapping):
        return dict(sound)
    if not isinstance(sound, str) or sound not in LEADS:
        raise ValueError(f"theme.sound must be one of {', '.join(LEADS)} or a sound such as {{'voice': 'lead', 'bright': 0.5}}, got {sound!r}")
    return dict(LEADS[sound])


def vocals(rng: random.Random) -> Sounds:
    """`call1`-`call3` and the `launch` before a drop."""

    def shot(name: str, loudness: float, level: float) -> dict[str, Any]:
        return {"sample": f"{FACTORY}Vocals/{name}", "bus": "vocal", "db": round(level + 0.5 * (-12.0 - loudness), 1), "low_cut": 250}

    launch = rng.choice(LAUNCHES)
    calls = rng.sample([call for call in CALLS if call[0] != launch[0]], 3)
    return {**{f"call{i + 1}": shot(*call, -5.0) for i, call in enumerate(calls)}, "launch": shot(*launch, -4.0)}


def effects(tonic: Chord, bar_s: float) -> Sounds:
    """An eight-bar riser, a downlifter for the end of a drop and a dub siren."""
    note = near(tonic.root, 67)
    return {
        "rise": {"voice": "riser", "length_s": min(24.0, round(8 * bar_s, 2)), "tone": 0.3, "db": -8},
        "fall": {"voice": "downlifter", "length_s": round(2 * bar_s, 2), "db": -12},
        "siren": {"notes": names([note, note + 7]), "length_s": round(bar_s, 2), "rate_hz": round(4 / bar_s, 2), "db": -15},
    }
