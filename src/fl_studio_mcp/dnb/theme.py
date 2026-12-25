"""A theme: the tune, chords, bass line and beat somebody brought along, as text a track is written from.

`{"key": "E minor", "melody": "E5 - - G5 | ...", "chords": "Em C Am B", "bass": "E1 - . E1 | ...",
"drums": {"kick": "x.....x.", ...}}`. Lines are written like patterns of a track spec. A recorded voice is a part
like the others: `{"file": ..., "bars": 8, "lines": [...]}`, stretches of it that `vocals` found. Pure Python.
"""

from __future__ import annotations

import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any

from .spec import STEPS, bass_root, midi_of, note_name, token_line
from .theory import Chord, Key

SIZES = (1, 2, 4, 8, 16)  # bars a line may have; anything else gets silent bars at the end
PAGE = 8  # bars of a section
DROPS = {
    "none": "the drops leave the tune out: drums, sub and barks",
    "answer": "a snarling bass plays the start of the tune in the bars where the sub rests",
    "riff": "the sub plays the rhythm of the tune",
}
DRUMS = ("kick", "kick2", "snare", "top", "top_long")
_GROWL = ("file", "start_s", "length_s", "semitones", "step", "steps")
PARTS = ("melody", "chords", "bass", "drums", "growl", "voice")  # what a track can be built on
_KEYS = ("key", *PARTS, "sound", "drop", "source")
_VOICE = ("file", "bars", "lines", "shout", "chops", "semitones", "tune", "db")
EVEN = 0.7  # how much the level of a voice is evened out; a recorded one is never even enough for a loud track
_GHOST_DB = 8.0  # a tapped hit this much under the loudest one is a ghost
_KEY = re.compile(r"\s*([A-Ga-g][#b]?)\s*(m|min|minor|maj|major)?\s*")
_NOTE = re.compile(r"(~?)([A-G][#b]?-?\d)")


@dataclass(frozen=True)
class Note:
    """One note, in 16ths from the start of its line."""

    step: int
    length: int
    midi: int
    slide: bool = False


@dataclass(frozen=True)
class Line:
    bars: int
    notes: tuple[Note, ...]

    def text(self) -> str:
        """The line as pattern tokens."""
        return token_line([(n.step, "~" * n.slide + note_name(n.midi), n.length) for n in self.notes], self.bars)

    def moved(self, semitones: int) -> Line:
        return replace(self, notes=tuple(replace(n, midi=n.midi + semitones) for n in self.notes))

    def cut(self, first: int, bars: int) -> Line:
        """`bars` bars from bar `first` on; the line repeats when it is shorter."""
        out = []
        for turn in range(first // self.bars, (first + bars - 1) // self.bars + 1):
            for note in self.notes:
                step = note.step + (turn * self.bars - first) * STEPS
                if 0 <= step < bars * STEPS:
                    out.append(replace(note, step=step, length=min(note.length, bars * STEPS - step)))
        return Line(bars, tuple(sorted(out, key=lambda n: n.step)))


@dataclass(frozen=True)
class Voice:
    """Stretches of a recorded voice: `{"length": 16ths, "warp": [[16th, second], ...], "db": level}`."""

    file: str
    bars: int = 8
    lines: tuple[Mapping[str, Any], ...] = ()  # the hook; `at` is the 16th a line starts at, below 0 in the bar before
    shout: Mapping[str, Any] | None = None  # leads into a drop
    chops: tuple[Mapping[str, Any], ...] = ()  # syllables with their note, `midi`
    semitones: float = 0.0
    tune: float = 0.0
    db: float = 0.0


@dataclass(frozen=True)
class Theme:
    key: str
    melody: Line | None = None
    chords: tuple[Chord, ...] = ()
    bass: Line | None = None
    drums: Mapping[str, tuple[str, ...]] = field(default_factory=dict)  # one grid per bar
    growl: tuple[Mapping[str, Any], ...] = ()  # recordings a growl copies and where they stand: {file, start_s, length_s, step, steps}
    voice: Voice | None = None
    sound: str | None = None
    drop: str = "none"

    @property
    def pages(self) -> int:
        """How many sections of eight bars the tune fills before it repeats."""
        return 2 if self.melody is not None and self.melody.bars > PAGE else 1


def key_name(text: Any) -> str:
    """`Em`, `e minor` and `E` as `E minor`, `C major`."""
    match = _KEY.fullmatch(text) if isinstance(text, str) else None
    if not match:
        raise ValueError(f"key must look like 'E minor' or 'C major', got {text!r}")
    root = match[1][0].upper() + match[1][1:]
    return f"{root} {'major' if (match[2] or 'm').startswith('maj') else 'minor'}"


def read_line(text: Any, where: str) -> Line:
    if not isinstance(text, str) or not text.strip(" |"):
        raise ValueError(f"{where} must be text such as 'E5 - - G5 | A5 - . .', got {text!r}")
    notes: list[Note] = []
    parts = text.strip(" |").split("|")
    for bar, part in enumerate(parts):
        tokens = part.split()
        if not tokens or STEPS % len(tokens):
            raise ValueError(f"{where}: bar {bar + 1} has {len(tokens)} tokens; use 1, 2, 4, 8 or 16")
        size = STEPS // len(tokens)
        for i, token in enumerate(tokens):
            step = bar * STEPS + i * size
            if token == ".":
                continue
            held = notes and notes[-1].step + notes[-1].length == step
            if token == "-":
                if held:
                    notes[-1] = replace(notes[-1], length=notes[-1].length + size)
                continue
            match = _NOTE.fullmatch(token)
            if not match:
                raise ValueError(f"{where}: cannot read {token!r}; use a note (E5), '-' to hold, '.' to rest, '~G5' to slide")
            notes.append(Note(step, size, midi_of(match[2], where), bool(match[1] and held)))
    if not notes:
        raise ValueError(f"{where} has no notes")
    if len(parts) > SIZES[-1]:
        raise ValueError(f"{where} has {len(parts)} bars; the limit is {SIZES[-1]}")
    return Line(whole(len(parts)), tuple(notes))


def whole(bars: int) -> int:
    """The next length a line may have."""
    return next(size for size in SIZES if size >= min(bars, SIZES[-1]))


def read_chords(text: Any, key: Key) -> tuple[Chord, ...]:
    names = text.replace("|", " ").replace(",", " ").split() if isinstance(text, str) else text
    if not isinstance(names, (list, tuple)) or not names or len(names) > 32:
        raise ValueError(f"chords must be names such as 'Em C Am B' or numerals such as 'i VI iv V', got {text!r}")
    if len(names) not in (1, 2, 4, 8, 16, 32):
        raise ValueError(f"give 1, 2, 4, 8 or 16 chords, each as long as the others, got {len(names)}; repeat a chord to hold it longer")
    return tuple(key.named(str(name)) for name in names)


def _read_drums(raw: Any) -> dict[str, tuple[str, ...]]:
    if not isinstance(raw, Mapping) or not raw or set(raw) - set(DRUMS):
        raise ValueError(f"drums must map {', '.join(DRUMS)} to grids like 'x.....x.........', got {raw!r}")
    lines = {name: ["".join(part.split()) for part in str(text).strip(" |").split("|")] for name, text in raw.items()}
    for name, bars in lines.items():
        for bar in bars:
            if not re.fullmatch(r"[Xxo1-9.]+", bar) or STEPS % len(bar):
                raise ValueError(f"drums.{name}: a grid uses X x o 1-9 and '.', 16 cells a bar, got {bar!r}")
    size = whole(max(len(bars) for bars in lines.values()))
    if size > 4:
        raise ValueError("drums can have at most 4 bars")
    return {name: tuple(bars[i % len(bars)] for i in range(size)) for name, bars in lines.items()}


def _read_voice(raw: Any) -> Voice:
    if not isinstance(raw, Mapping) or not isinstance(raw.get("file"), str) or set(raw) - set(_VOICE):
        raise ValueError(f"theme.voice must be {{{', '.join(_VOICE)}}} with at least a file; a take of a voice has them all")
    lines, shout, chops = raw.get("lines") or (), raw.get("shout"), raw.get("chops") or ()
    if not lines and not shout and not chops:
        raise ValueError("theme.voice needs lines, a shout or chops")
    for part in (*lines, *([shout] if shout else ()), *chops):
        if not isinstance(part, Mapping) or not isinstance(part.get("length"), int) or part["length"] < 1 or not part.get("warp"):
            raise ValueError(f"every line, shout and chop of theme.voice needs a length in 16ths and a warp, got {part!r:.80}")
    bars = raw.get("bars", PAGE)
    if bars not in SIZES or any(not isinstance(line.get("at"), int) or not -STEPS <= line["at"] < bars * STEPS for line in lines):
        raise ValueError(f"theme.voice.bars must be one of {', '.join(map(str, SIZES))}, and each line needs `at`, the 16th in them it starts at")
    return Voice(raw["file"], bars, tuple(sorted(lines, key=lambda line: line["at"])), shout, tuple(chops),
                 *(float(raw.get(name) or 0.0) for name in ("semitones", "tune", "db")))


def read(raw: Any) -> Theme:
    """Check a theme and read its lines; errors say what is wrong."""
    if not isinstance(raw, Mapping):
        raise ValueError(f"a theme is an object with {', '.join(_KEYS)}, got {type(raw).__name__}")
    extra = sorted(set(raw) - set(_KEYS))
    if extra:
        raise ValueError(f"a theme has no {extra[0]!r}; it takes {', '.join(_KEYS)}")
    given = {name: value for name, value in raw.items() if value not in (None, "", {}, [])}
    if not set(given) & set(PARTS):
        raise ValueError("a theme needs a melody, chords, a bass line, drums, a growl or a voice")
    name = key_name(given.get("key", "F minor"))
    drop = given.get("drop", "none")
    if drop not in DROPS:
        raise ValueError(f"theme.drop must be one of {', '.join(DROPS)}, got {drop!r}")
    growl = given.get("growl", ())
    growl = (growl,) if isinstance(growl, Mapping) else growl
    if not isinstance(growl, (list, tuple)) or any(not isinstance(part, Mapping) or "file" not in part or set(part) - set(_GROWL) for part in growl):
        raise ValueError(f"theme.growl must be {{{', '.join(_GROWL)}}} with at least a file, or a list of them")
    return Theme(
        key=name,
        melody=read_line(given["melody"], "theme.melody") if "melody" in given else None,
        chords=read_chords(given["chords"], Key(name)) if "chords" in given else (),
        bass=read_line(given["bass"], "theme.bass") if "bass" in given else None,
        drums=_read_drums(given["drums"]) if "drums" in given else {},
        growl=tuple(growl), voice=_read_voice(given["voice"]) if "voice" in given else None, sound=given.get("sound"), drop=drop)


def moved(raw: Mapping[str, Any], key: str) -> dict[str, Any]:
    """The same theme in another key, by the shortest way. The mode stays: a tune can't change it without new notes."""
    theme = read(raw)
    into = f"{key_name(key).split()[0]} {theme.key.split()[1]}"
    way = (bass_root(into) - bass_root(theme.key) + 5) % 12 - 5
    out = {**raw, "key": into}
    if theme.melody:
        out["melody"] = theme.melody.moved(way).text()
    if theme.bass:
        out["bass"] = in_bass(theme.bass.moved(way)).text()
    if theme.chords:
        out["chords"] = " ".join(chord.moved(way).title for chord in theme.chords)
    if theme.voice and raw.get("key"):
        # Somebody who only talks has no key. An octave is no other key, but it is another voice.
        out["voice"] = {**raw["voice"], "semitones": round((theme.voice.semitones + way + 6.0) % 12.0 - 6.0, 2)}
    return out


def of_take(take: Mapping[str, Any], file: str | Path | None = None) -> dict[str, Any]:
    """The part of a theme a take stands for; `file` is its recording, which a growl copies and a voice plays."""
    kind = take["kind"]
    voice = {}
    if take.get("voice"):  # its `without` names what the track leaves out of it
        if not file:
            raise ValueError("a voice needs its recording")
        left_out = take["voice"].get("without", ())
        found = {name: value for name, value in take["voice"].items() if name in _VOICE and value and name not in left_out}
        voice = {"voice": {**found, "file": str(file), "bars": take["bars"]}}
    if kind == "voice":
        return {**({"key": take["key"]} if take.get("key") else {}), **voice}
    if kind == "growl":
        if not file:
            raise ValueError("a growl take needs its recording")
        return {"growl": [{"file": str(file), "start_s": p["start_s"], "length_s": p["length_s"], "step": p["step"], "steps": p["length"]}
                          for p in take["parts"]]}
    if kind == "drums":
        lines = {}
        for drum in dict.fromkeys(hit["drum"] for hit in take["hits"]):
            cells = ["."] * (take["bars"] * STEPS)
            for hit in take["hits"]:
                if hit["drum"] == drum and 0 <= hit["step"] < len(cells):
                    cells[hit["step"]] = "o" if hit.get("db", 0.0) <= -_GHOST_DB else "x"
            lines[drum] = " | ".join("".join(cells[i:i + STEPS]) for i in range(0, len(cells), STEPS))
        return {"drums": lines}
    if kind == "song":
        tune = {"melody": of_take({**take, "kind": "melody", "voice": None})["melody"]} if take["notes"] else {}
        return {"key": take["key"], "chords": " ".join(take["chords"]), **tune, **voice}
    size = take["bars"] * STEPS
    notes = sorted((n for n in take["notes"] if 0 <= n["step"] < size), key=lambda n: n["step"])
    if not notes:
        raise ValueError("the take has no notes left")
    line = []
    for i, note in enumerate(notes):
        room = (notes[i + 1]["step"] if i + 1 < len(notes) else size) - note["step"]
        if room > 0:
            line.append(Note(note["step"], max(1, min(note["length"], room)), note["midi"]))
    return {"key": take["key"], kind: Line(take["bars"], tuple(line)).text()}


def _middle(line: Line) -> float:
    return sum(n.midi * n.length for n in line.notes) / sum(n.length for n in line.notes)


def in_lead(line: Line) -> Line:
    """The octave a tune sounds best in, around B4."""
    return line.moved(12 * round((71 - _middle(line)) / 12))


def in_bass(line: Line) -> Line:
    """The octave of a sub: the lowest note between D1 and C#2."""
    return line.moved(-12 * ((min(n.midi for n in line.notes) - 26) // 12))


# --- what a track makes of a tune -----------------------------------------------------------------


def hook(tune: Line) -> Line:
    """Eight bars that build up: the start of the tune, then less and less of it faster and faster, then nothing."""
    parts = [(0, 32), (0, 32), (0, 16), (0, 16), (0, 8), (0, 8)]
    notes, at = [], 0
    for first, size in parts:
        notes += [replace(n, step=at + n.step - first, length=min(n.length, first + size - n.step, 3), slide=False)
                  for n in tune.cut(0, 2).notes if first <= n.step < first + size]
        at += size
    return Line(PAGE, tuple(notes))


def close(tune: Line, tones: Sequence[int]) -> Line | None:
    """The last two bars of a tune, if they end on one of `tones`: they can end the track too."""
    end = tune.cut(max(0, tune.bars - 2), 2)
    return end if end.notes and end.notes[-1].midi % 12 in tones else None


def _speaking(tune: Line) -> list[Line]:
    """The first bar of the tune that says something and the last one."""
    bars = [bar for bar in (tune.cut(i, 1) for i in range(tune.bars)) if len(bar.notes) >= min(2, len(tune.notes))]
    return [bars[0], bars[-1]] if bars else [tune.cut(0, 1)] * 2


def answers(tune: Line, root: int) -> list[list[tuple[int, str, int]]]:
    """Two bars of the tune as bass events: letters for the short and the long sounds, `:N` semitones above the root."""
    out = []
    for bar in _speaking(tune):
        out.append([(n.step, f"{'l' if n.length >= 6 else 'b' if n.step < 8 else 'c'}:{(n.midi - root) % 12}", min(n.length, 6)) for n in bar.notes])
    return out


def riffs(tune: Line, root: int) -> tuple[str, str]:
    """The rhythm of two bars of the tune for a sub: the root and the two other notes it holds longest, in 16ths."""
    held: dict[int, int] = {}
    for note in tune.notes:
        up = (note.midi - root) % 12
        held[up] = held.get(up, 0) + note.length
    kept = [0, *sorted((up for up in held if up), key=lambda up: (-held[up], up))[:2]]
    lines = []
    for bar in _speaking(tune):
        cells = ["."] * STEPS
        for i, note in enumerate(bar.notes):
            up = (note.midi - root) % 12
            cells[note.step] = str(min(kept, key=lambda k: (abs(k - up), k)) if i else 0)
            cells[note.step + 1:note.step + note.length] = "-" * (note.length - 1)
        lines.append(" ".join(cells))
    return lines[0], lines[1]


# --- harmony ------------------------------------------------------------------------------------

_ROOMS = {True: ("i", "iv", "v", "V", "VI", "VII", "III"), False: ("I", "ii", "IV", "V", "vi", "iii")}
# What a chord costs wherever it stands: the ones every tune uses are free.
_RARE = {"v": 0.25, "V": 0.35, "III": 0.2, "ii": 0.2, "iii": 0.4}
_HOME, _TURN = {"i", "I"}, {"V", "VII", "v", "iv", "IV"}


def harmonise(key: str, melody: Line, slots: int, *, instead_of: Sequence[Chord] = ()) -> tuple[Chord, ...]:
    """`slots` chords of equal length under a tune. `instead_of` are chords it already has: these will differ."""
    music = Key(key_name(key))
    names = _ROOMS[music.minor]
    chords = [music.chord(name) for name in names]
    span = melody.bars * STEPS / slots
    held: list[dict[int, float]] = [{} for _ in range(slots)]
    for note in melody.notes:
        for step in range(note.step, note.step + note.length):
            slot = int(step / span) % slots
            # The start of a chord, the beats and the start of a note say most about the harmony.
            weight = 1.0 + (step % span < 4) + 0.5 * (step % 4 == 0) + (step == note.step)
            held[slot][note.midi % 12] = held[slot].get(note.midi % 12, 0.0) + weight

    def clash(slot: int, chord: Chord) -> float:
        total = sum(held[slot].values())
        if not total:
            return 0.0
        tones = chord.tones()
        cost = sum(weight * (0.0 if pc in tones else 0.75 if pc in chord.scale else 2.0) for pc, weight in held[slot].items())
        return 3.0 * cost / total

    best: list[tuple[float, list[int]]] = []
    for slot in range(slots):
        row = []
        for i, chord in enumerate(chords):
            cost = clash(slot, chord) + _RARE.get(names[i], 0.0)
            cost += 0.0 if slot or names[i] in _HOME else 0.6
            cost += 0.25 if slot == slots - 1 and slots > 1 and names[i] not in _TURN else 0.0
            if instead_of and instead_of[slot * len(instead_of) // slots].name == chord.name:
                cost += 1.2 if slot or names[i] not in _HOME else 0.3
            if not slot:
                row.append((cost, [i]))
                continue
            before = min(((total + (0.7 if path[-1] == i else 0.0), path) for total, path in best), key=lambda item: item[0])
            row.append((before[0] + cost, [*before[1], i]))
        best = row
    return tuple(chords[i] for i in min(best, key=lambda item: item[0])[1])


def pages(theme: Theme, *, other: bool = False) -> list[list[Chord]]:
    """The chords of every eight bars, at least four a page: the theme's own or the ones that fit its tune.

    `other` asks for a second harmony of the same tune.
    """
    bars, tune = theme.pages * PAGE, theme.melody
    if theme.chords and not (other and tune):
        # They share the bars of the tune, or eight.
        size = (tune.bars if tune else PAGE) * STEPS / len(theme.chords)
        if size < 8:
            raise ValueError(f"theme.chords: {len(theme.chords)} chords in {tune.bars if tune else PAGE} bars change more than twice a bar")
        count = max(1, round(bars * STEPS / size))
        chords = [theme.chords[i % len(theme.chords)] for i in range(count)]
        chords = [chord for chord in chords for _ in range(max(1, theme.pages * 4 // count))]
    elif tune:
        whole_tune = tune.cut(0, bars)
        chords = list(theme.chords or harmonise(theme.key, whole_tune, 4 * theme.pages))
        if other:
            chords = list(harmonise(theme.key, whole_tune, 4 * theme.pages, instead_of=chords))
    else:
        return []
    size = len(chords) // theme.pages
    out = [chords[i * size:(i + 1) * size] for i in range(theme.pages)]
    # Pairs of the same chord are one chord that lasts longer.
    while all(len(page) > 4 and all(page[i] == page[i + 1] for i in range(0, len(page), 2)) for page in out):
        out = [page[::2] for page in out]
    return out
