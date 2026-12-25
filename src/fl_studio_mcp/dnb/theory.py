"""Harmony for generated tracks: keys, chords and how to voice them, riffs over chords. Pure Python."""

from __future__ import annotations

import re
from collections.abc import Sequence
from dataclasses import dataclass

from .spec import bass_root, note_name

_LETTERS = ("c", "db", "d", "eb", "e", "f", "gb", "g", "ab", "a", "bb", "b")
_NAMED = re.compile(r"([A-Ga-g])([#b]?)(m|min|-)?(?:(?:maj|M|sus|add|dim|aug|[0-9b#+()])*)(?:/[A-Ga-g][#b]?)?")
_MINOR, _MAJOR = (0, 2, 3, 5, 7, 8, 10), (0, 2, 4, 5, 7, 9, 11)
# Semitones of the root above the key note, semitones of the third above that root.
_CHORDS = {
    True: {"i": (0, 3), "bII": (1, 4), "III": (3, 4), "iv": (5, 3), "v": (7, 3), "V": (7, 4), "VI": (8, 4), "VII": (10, 4)},
    False: {"I": (0, 4), "ii": (2, 3), "iii": (4, 3), "IV": (5, 4), "V": (7, 4), "vi": (9, 3), "bVII": (10, 4)},
}
# Chords from outside the scale bend it while they sound: this note becomes that one.
_BENDS = {(True, "V"): (10, 11), (True, "bII"): (2, 1), (False, "bVII"): (11, 10)}


def near(pitch_class: int, centre: float) -> int:
    """The note of a pitch class that lies nearest to `centre`, the lower one of two."""
    return min((midi for midi in range(int(centre) - 12, int(centre) + 13) if midi % 12 == pitch_class % 12),
               key=lambda midi: (abs(midi - centre), midi))


def names(notes: Sequence[int]) -> str:
    return " ".join(note_name(midi) for midi in notes)


@dataclass(frozen=True)
class Chord:
    """A triad with the scale that fits over it, as pitch classes."""

    name: str
    root: int
    third: int
    scale: frozenset[int]
    tonic: bool

    @property
    def title(self) -> str:
        """The chord as people write it: `Em`, `C`."""
        return self.name[0].upper() + self.name[1:]

    def moved(self, semitones: int) -> Chord:
        root = (self.root + semitones) % 12
        return Chord(_LETTERS[root] + "m" * (self.third == 3), root, self.third, frozenset((n + semitones) % 12 for n in self.scale), self.tonic)

    @property
    def seventh(self) -> int:
        return 10 if (self.root + 10) % 12 in self.scale else 11

    def tones(self) -> tuple[int, ...]:
        return tuple((self.root + n) % 12 for n in (0, self.third, 7))

    def close(self, centre: float) -> list[int]:
        """The inversion that lies nearest to `centre`."""
        tones = self.tones()
        stacks = []
        for low in range(int(centre) - 14, int(centre) + 3):
            if low % 12 in tones:
                stacks.append([midi for midi in range(low, low + 12) if midi % 12 in tones])
        return min(stacks, key=lambda notes: (abs(sum(notes) / len(notes) - centre), notes))

    def deep(self, seventh: bool = False) -> list[int]:
        """Root and fifth in the low octave, the whole chord above them."""
        low = 38 + (self.root - 38) % 12
        return [low, low + 7, low + 12, low + 12 + self.third, low + 19, *([low + 12 + self.seventh] if seventh else [])]

    def above(self, offset: int) -> int:
        """Where a riff note that was written over the key note (minor, dark) goes over this chord."""
        octave, step = divmod(offset, 12)
        if step == 1 and not (self.tonic and self.third == 3):
            step = next((n for n in (1, 2) if (self.root + n) % 12 in self.scale), 2)
        return 12 * octave + {3: self.third, 10: self.seventh}.get(step, step)


class Key:
    """A key that names its chords and moves riffs onto them."""

    def __init__(self, key: str) -> None:
        self.bass = bass_root(key)
        self.minor = "maj" not in key.lower()
        self._scale = _MINOR if self.minor else _MAJOR

    def chord(self, numeral: str) -> Chord:
        root, third = _CHORDS[self.minor][numeral]
        out, into = _BENDS.get((self.minor, numeral), (None, None))
        scale = frozenset((self.bass + (into if n == out else n)) % 12 for n in self._scale)  # type: ignore[operator]
        at = (self.bass + root) % 12
        return Chord(_LETTERS[at] + "m" * (third == 3), at, third, scale, root == 0)

    def named(self, name: str) -> Chord:
        """A chord by its numeral (`iv`) or its name (`Am7`, `F#m`, `C/E`): anything beyond the triad is left out."""
        if not isinstance(name, str):
            raise ValueError(f"cannot read the chord {name!r}; write Em, C, F#m or a numeral ({', '.join(_CHORDS[self.minor])})")
        if name in _CHORDS[self.minor]:
            return self.chord(name)
        match = _NAMED.fullmatch(name)
        if not match:
            raise ValueError(f"cannot read the chord {name!r}; write Em, C, F#m or a numeral ({', '.join(_CHORDS[self.minor])})")
        root = (_LETTERS.index(match[1].lower()) + {"#": 1, "b": -1, "": 0}[match[2]]) % 12
        third = 3 if match[3] else 4
        scale = {(self.bass + n) % 12 for n in self._scale}
        tonic = self.bass % 12
        for tone in ((root + n) % 12 for n in (0, third, 7)):
            if tone not in scale:
                # The neighbour makes way, but neither the key note nor another note of the chord.
                spare = [n % 12 for n in (tone + 1, tone - 1) if n % 12 in scale and n % 12 != tonic and (n - root) % 12 not in (0, third, 7)]
                scale = (scale - set(spare[:1])) | {tone}
        return Chord(_LETTERS[root] + "m" * (third == 3), root, third, frozenset(scale), root == tonic)

    def chords(self, numerals: str) -> list[Chord]:
        return [self.chord(numeral) for numeral in numerals.split()]

    @property
    def tonic(self) -> Chord:
        return self.chord("i" if self.minor else "I")

    def low(self, chord: Chord, lowest: int) -> int:
        """The root of a chord in the bass: the nearest one to the key note that isn't below `lowest`."""
        roots = [midi for midi in range(lowest, lowest + 24) if midi % 12 == chord.root]
        return min(roots, key=lambda midi: (abs(midi - self.bass), midi))


def play(line: str, chord: Chord, root: int) -> str:
    """A riff written in semitones above the root (`0 - 1 . ~3`) as notes over a chord.

    Two offsets change with the chord: 1 is the next note of its scale and 3 is its third.
    """
    return re.sub(r"\d+", lambda m: note_name(root + chord.above(int(m[0]))), line)
