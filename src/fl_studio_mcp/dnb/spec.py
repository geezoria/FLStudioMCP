"""The track spec: a whole drum & bass tune as one compact JSON object.

`load` checks a spec and turns it into a `Song`, which knows what plays in every bar.
`SPEC_DOC` is the reference the tools show to the model. Pure Python, no numpy.
"""

from __future__ import annotations

import copy
import re
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass, field, replace
from typing import Any

from ..fx_states import build_chain
from .library import INSTRUMENTS

STEPS = 16
LAYERS = ("drums", "sub", "growl", "vocal", "music", "lead", "fx")
BUSES = ("kick", "snare", "tops", "perc", "sub", "growl", "echo", "vocal", "music", "lead", "fx")
MAX_BARS = 512
_MAX_SOUNDS = 128
_MAX_PATTERNS = 256
_MAX_CELLS = 128
_RESERVED_NAMES = frozenset({"con", "prn", "aux", "nul", *(f"com{i}" for i in range(1, 10)), *(f"lpt{i}" for i in range(1, 10))})

SPEC_DOC = """\
A track spec is one JSON object:
{"title": "Ragga Test", "bpm": 174, "key": "F minor",
 "sounds": {
   "snare": {"voice": "snare", "crack": 0.7, "db": -1},          a synth voice with its parameters
   "snap":  {"voice": "bark", "tone_hz": 680, "fall": 1.3},      a short, noisy bass that answers the sub
   "yo":    {"voice": "growl", "say": "yo", "note": "F1"},       growls talk: any word of a e i o u r w y
   "me":    {"voice": "growl", "like": {"file": "C:/me.wav"}},   ...or copy how a recording moves (start_s, length_s)
   "clap":  {"sample": "C:/hits/clap.wav", "bus": "snare"},      your own one-shot, or one of FL Studio's:
   "ride":  {"sample": "factory:Drums/Cymbals/909 Ride", "bus": "tops", "low_cut": 400, "length_ms": 300},
   "crack": {"layers": [{"voice": "snare"}, {"sample": "factory:Drums/Snares/FPC Snare 3", "db": -3, "semis": 2}],
             "bus": "snare", "drive_db": 4},                     sounds stacked and shaped as one
   "skank": {"instrument": "muted_guitar", "notes": "G#3 C4 F4", "strum_ms": 8, "bus": "music"},   real instruments
   "sk_c":  {"base": "skank", "notes": "G3 C4 D#4"},              like another sound, except for what is given here
   "brk":   {"sample": "factory:Loops/DL Breaker", "bus": "tops", "loop_bars": 4, "low_cut": 220,
             "chop": "1 - 3 - 5 - 7 8 1 - 3 - 13 - 15 13"}},     a drum loop at the track's tempo, re-cut
 "patterns": {
   "drums": {"a": {"kick": "x.........x.....", "snare": "....x.......x...", "top": "..x.x.x.x...x.x."},
             "b": {"kick": "x.....x...x.....", "snare": "....x.......x..o", "brk": "x"}},
   "sub":   {"a": "F1 F1 F#1 F1 F1 G1 F1 F#1", "b": "F1 - . . F#1 ~G1 . ."},
   "growl": {"a": "snap . snap snap . . yo yo:G1@-3"},
   "music": {"a": "pad - - - | - - . ."},
   "lead":  {"a": "E5 - G5 - | ~F#5 - - ."},                      the tune, on the synth voice `lead`
   "fx":    {"up": "riser - - - | - - - -"}},
 "sections": [
   {"name": "Intro", "bars": 16, "music": "a", "fx": "- up", "filter": {"music": [300, 8000]}},
   {"name": "Drop", "bars": 16, "drums": "a a a b", "sub": "a b a -", "growl": "-*3 a", "level": {"growl": -2}}]}

What makes a drop hit: drums, the sub and one bass at a time, with silence between the hits. Let the bass answer
in bars where the sub rests, end its sounds early, and keep pads, chords and loops for the parts around the drop.
Loudness comes from the balance: more `master.drive_db` only flattens the drums.

Layers: drums, sub, growl, vocal, music, lead, fx. Every pattern is one bar; `|` adds more bars.
Drum patterns map a sound to a grid (any length, usually 16): `X` accent, `x` hit, `o` ghost,
9..1 quieter and quieter (3 dB steps), `.` nothing.
Other patterns are tokens of equal length that fill the bar (8 tokens = eighths):
`F1` note on the layer's own sound, `yo` a sound, `yo:G1` a sound at a pitch, `-` hold, `.` rest,
`~G1` slide the held note there, `@-6` quieter by 6 dB. To layer sounds, map each one to its own token line.
Notes are scientific (C4 = middle C); FL's piano roll shows them one octave higher.
Sections list patterns bar by bar and repeat them to fill the section: `a*3 b`, `-` is a silent bar.
Per section and layer: `level` in dB (or [from, to] for a fade), `filter` [from_hz, to_hz] low-pass
sweep, or {"high_pass": [from_hz, to_hz]}.
Sounds named after a voice (kick, snare, top, hat, sub, growl, ...) need no definition. Any sound takes
`db` (level), `bus` (kick snare tops perc sub growl echo vocal music lead fx) and, for samples and layers, `note` (its own
pitch). A sample that is shaped, stacked or from `factory:` is rendered at the level of the synth voices.
`instrument` plays `notes` on FL Studio's piano, guitar, strings, brass, choir... (`notes` next to `layers` are for every
layer that has none); `skank:C4` in a token line moves the chord so that its first note is C4. `dnb_sound` without arguments lists every instrument and parameter.
`loop_bars` plays a drum loop at the track's tempo, one `bar` of it per sound: place it with the one-cell grid "x".
Optional: `duck` {"kick": 0.32, "snare": 0.15} = how many 16ths basses and music stay silent after each hit, `breath_ms` = and
how long before it (15 is just out of the way, 50 makes the drums hit),
`swing` 0..0.5 (how late the off 16ths are), `mix` {bus: dB}, `sends` {bus: {"reverb": dB, "delay": dB}},
`effects` {bus: [{"plugin": "Fruity Reeverb 2", "params": {...}}]} (replaces that bus's chain),
`master` {"drive_db": 0, "ceiling_db": -0.3}. Extra buses for mix/effects: drums (all drums), bass (everything ducked: sub, growl, echo, music),
reverb, delay, master."""

# Where a voice goes, how loud it is by default (dB, set against a finished jump-up master) and
# how long it rings on after its note.
VOICE_BUS = {
    "kick": "kick", "snare": "snare", "top": "tops", "hat": "tops", "crash": "tops", "tom": "perc",
    "sub": "sub", "boom": "sub", "growl": "growl", "bark": "growl", "horn": "growl", "shout": "vocal", "pad": "music",
    "lead": "lead", "siren": "fx", "riser": "fx", "downlifter": "fx", "impact": "fx",
}
VOICE_DB = {
    "kick": 0.0, "snare": 0.0, "top": 4.0, "hat": -8.0, "crash": -8.0, "tom": -3.0, "sub": -4.5, "boom": -7.0,
    "growl": 1.0, "bark": 1.0, "horn": 0.0, "shout": 0.0, "pad": 1.0, "lead": -8.0,
    "siren": -14.0, "riser": -8.0, "downlifter": -10.0, "impact": -7.0,
}
# Voices that play the notes of a stacked sound; the others with a pitch take its first note.
_PLAYS_NOTES, _PLAYS_NOTE = ("boom", "horn", "shout", "pad", "siren"), ("sub", "growl", "bark", "lead")
_LEAD_NOTE = 69  # The lead is made at this pitch unless it says otherwise; the other voices with a note at the key's root.
_LAYER_VOICE = {"sub": "sub", "growl": "growl", "vocal": "shout", "music": "pad", "lead": "lead"}
_LAYER_BUS = {"drums": "perc", "sub": "sub", "growl": "growl", "vocal": "vocal", "music": "music", "lead": "lead", "fx": "fx"}
_MIX_BUSES = (*BUSES, "drums", "bass", "reverb", "delay", "master")
_DUCK = {"kick": 0.32, "snare": 0.15}
# FL smooths a jump of a mixer fader over about 22 ms, so the basses have to go at least this early.
_BREATH_MS = 15.0
_DRUM_DB = {"X": 0.0, "x": -2.0, "o": -12.0, **{str(n): -3.0 * (9 - n) - 2.0 for n in range(1, 10)}}

_NOTE = re.compile(r"[A-G][#b]?-?\d")
_SOUND_NAME = re.compile(r"[a-z][a-z0-9_]*")
_TOKEN = re.compile(r"(?P<slide>~)?(?:(?P<sound>[a-z][a-z0-9_]*)(?::(?P<at>[A-G][#b]?-?\d))?|(?P<note>[A-G][#b]?-?\d))"
                    r"(?:@(?P<db>-?\d+(?:\.\d+)?))?")
_PITCHES = {"C": 0, "D": 2, "E": 4, "F": 5, "G": 7, "A": 9, "B": 11}


def midi_of(note: Any, where: str = "note") -> int:
    """MIDI number of a scientific note name (`F1` = 29) or of a MIDI number."""
    if isinstance(note, int) and not isinstance(note, bool) and 0 <= note <= 127:
        return note
    if isinstance(note, str) and _NOTE.fullmatch(note):
        shift = {"#": 1, "b": -1}.get(note[1], 0)
        midi = _PITCHES[note[0]] + shift + 12 * (int(note[2 if shift else 1:]) + 1)
        if 0 <= midi <= 127:
            return midi
    raise ValueError(f"{where} must be a note such as F1 or C#2, got {note!r}")


def chord_notes(notes: Any, where: str) -> list[int]:
    """MIDI numbers of a chord written as text (`F3 C4 G#4`) or as a list."""
    given = notes.replace(",", " ").split() if isinstance(notes, str) else notes
    if not isinstance(given, (list, tuple)) or not 1 <= len(given) <= 8:
        raise ValueError(f"{where}.notes must be 1 to 8 notes such as 'F3 C4 G#4', got {notes!r}")
    return [midi_of(note, f"{where}.notes") for note in given]


@dataclass(frozen=True)
class Sound:
    """One entry of `sounds`, with everything decided except the audio."""

    name: str
    voice: str | None
    sample: str | None
    params: Mapping[str, Any]
    bus: str
    db: float
    midi: int


@dataclass(frozen=True)
class Hit:
    """One note, in 16ths from the start of its pattern."""

    sound: str
    step: float
    length: float
    midi: int
    db: float
    slide: bool = False


@dataclass(frozen=True)
class Pattern:
    name: str
    bars: int
    hits: tuple[Hit, ...]


@dataclass(frozen=True)
class Section:
    name: str
    start: int
    bars: int
    layers: Mapping[str, tuple[tuple[str, int] | None, ...]]
    level: Mapping[str, tuple[float, float]] = field(default_factory=dict)
    filters: Mapping[str, tuple[str, float, float]] = field(default_factory=dict)

    def offset_db(self, layer: str, bar: float) -> float:
        """Level change of a layer at `bar` (counted from the start of the section)."""
        first, last = self.level.get(layer, (0.0, 0.0))
        return first + (last - first) * min(1.0, bar / self.bars)


@dataclass(frozen=True)
class Song:
    title: str
    bpm: float
    key: str
    sounds: Mapping[str, Sound]
    patterns: Mapping[str, Mapping[str, Pattern]]
    sections: tuple[Section, ...]
    duck: Mapping[str, float]
    breath_ms: float
    swing: float
    mix: Mapping[str, float]
    sends: Mapping[str, Mapping[str, float]]
    effects: Mapping[str, Sequence[Mapping[str, Any]]]
    master: Mapping[str, float]

    @property
    def bars(self) -> int:
        return sum(s.bars for s in self.sections)

    @property
    def bar_s(self) -> float:
        return 240.0 / self.bpm

    @property
    def step_s(self) -> float:
        return 15.0 / self.bpm

    def hits(self, layer: str) -> Iterator[Hit]:
        """Every hit of a layer in the whole song, `step` counted from bar 0, levels included."""
        for section in self.sections:
            cells = section.layers.get(layer, ())
            for bar, cell in enumerate(cells):
                if cell is None:
                    continue
                name, inside = cell
                for hit in self.patterns[layer][name].hits:
                    if inside * STEPS <= hit.step < (inside + 1) * STEPS:
                        local = hit.step - inside * STEPS
                        yield replace(hit, step=(section.start + bar) * STEPS + local,
                                      length=min(hit.length, (section.bars - bar) * STEPS - local),
                                      db=hit.db + section.offset_db(layer, bar + local / STEPS))

    def used_sounds(self) -> list[str]:
        """Sounds that are played somewhere, in the order they were defined."""
        played = {hit.sound for layer in LAYERS for hit in self.hits(layer)}
        return [name for name in self.sounds if name in played]


def merge(spec: Mapping[str, Any], changes: Mapping[str, Any] | None) -> dict[str, Any]:
    """Apply a JSON merge patch: objects merge, everything else replaces, null removes.

    `sections` may be an object too, `{"Drop 1": {"level": {"growl": -2}}}`: it patches the sections of that name.
    """
    if changes is not None and not isinstance(changes, Mapping):
        raise ValueError(f"changes must be an object, got {type(changes).__name__}")
    out = copy.deepcopy(dict(spec))
    for key, value in (changes or {}).items():
        if key == "sections" and isinstance(value, Mapping) and isinstance(out.get(key), list):
            names = [str(s.get("name") or f"Section {i}") if isinstance(s, Mapping) else None for i, s in enumerate(out[key], 1)]
            for name, change in value.items():
                if name not in names:
                    raise ValueError(f"changes.sections: no section {name!r}; there are {', '.join(map(str, names))}")
                if not isinstance(change, Mapping):
                    raise ValueError(f"changes.sections.{name} must be an object, got {type(change).__name__}")
                out[key] = [merge(s, change) if s_name == name else s for s, s_name in zip(out[key], names, strict=True)]
        elif value is None:
            out.pop(key, None)
        elif isinstance(value, Mapping):
            base = out.get(key)
            out[key] = merge(base if isinstance(base, Mapping) else {}, value)
        else:
            out[key] = copy.deepcopy(value)
    return out


# --- writing -----------------------------------------------------------------------------------

_NOTE_NAMES = ("C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B")


def note_name(midi: int) -> str:
    return f"{_NOTE_NAMES[midi % 12]}{midi // 12 - 1}"


def token_line(events: Sequence[tuple[int, str, int]], bars: int = 1) -> str:
    """Write events as pattern tokens, in eighths when nothing falls between them."""
    size = 2 if all(step % 2 == 0 and length % 2 == 0 for step, _, length in events) else 1
    cells = ["."] * (bars * STEPS // size)
    for i, (step, token, length) in enumerate(events):
        end = min(step + length, events[i + 1][0] if i + 1 < len(events) else bars * STEPS)
        cells[step // size] = token
        for at in range(step // size + 1, max(step // size + 1, end // size)):
            cells[at] = "-"
    per_bar = STEPS // size
    return " | ".join(" ".join(cells[b * per_bar:(b + 1) * per_bar]) for b in range(bars))


def shorten(sequence: str) -> str:
    """`a a a - b` as `a*3 - b`."""
    runs: list[list[Any]] = []
    for token in sequence.split():
        name, _, count = token.partition("*")
        if runs and runs[-1][0] == name:
            runs[-1][1] += int(count or 1)
        else:
            runs.append([name, int(count or 1)])
    return " ".join(name if count == 1 else f"{name}*{count}" for name, count in runs)


def tidy(spec: dict[str, Any]) -> dict[str, Any]:
    """Drop patterns and sounds nothing uses and shorten the sequences, so the spec stays readable."""
    used: dict[str, set[str]] = {}
    sections = [dict(section) for section in spec["sections"]]
    for section in sections:
        for layer in spec["patterns"]:
            if layer in section:
                if section[layer] is None:
                    del section[layer]
                    continue
                section[layer] = shorten(section[layer])
                if not section[layer].strip("-*0123456789"):
                    del section[layer]
        for layer, patterns in spec["patterns"].items():
            for token in str(section.get(layer, "")).split():
                name = token.partition("*")[0]
                if name in patterns:
                    used.setdefault(layer, set()).add(name)
    patterns = {layer: {n: p for n, p in items.items() if n in used.get(layer, ())} for layer, items in spec["patterns"].items()}
    names: set[str] = set()
    for layer, items in patterns.items():
        for pattern in items.values():
            lines = [pattern] if isinstance(pattern, str) else list(pattern) if layer == "drums" else [*pattern, *pattern.values()]
            text = " ".join(lines)
            names |= set(re.findall(r"(?<![\w#])[a-z][a-z0-9_]*", text))
            if layer in _LAYER_VOICE and re.search(r"(?<![\w#:])[A-G][#b]?-?\d", text):
                names.add(_LAYER_VOICE[layer])
    raw_sounds = spec.get("sounds") or {}
    for name in list(names):
        seen = {name}
        while isinstance(entry := raw_sounds.get(name), Mapping) and isinstance(base := entry.get("base"), str) and base not in seen:
            seen.add(base)
            names.add(base)
            name = base
    sounds = {n: s for n, s in raw_sounds.items() if n in names}
    out = {**spec, "sections": sections, "sounds": sounds, "patterns": {k: v for k, v in patterns.items() if v}}
    if isinstance(spec.get("duck"), Mapping):
        out["duck"] = {n: v for n, v in spec["duck"].items() if n in names or n in sounds}
    return out


# --- reading -----------------------------------------------------------------------------------


def _number(value: Any, where: str, lo: float, hi: float) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not lo <= value <= hi:
        raise ValueError(f"{where} must be a number {lo:g}..{hi:g}, got {value!r}")
    return float(value)


def _object(value: Any, where: str, keys: Sequence[str] | None = None) -> Mapping[str, Any]:
    if value is None:
        return {}
    if not isinstance(value, Mapping):
        raise ValueError(f"{where} must be an object, got {type(value).__name__}")
    extra = sorted(set(value) - set(keys)) if keys is not None else []
    if extra:
        raise ValueError(f"{where} has unknown key {extra[0]!r}; it takes {', '.join(keys or ())}")
    return value


def _levels(value: Any, where: str, keys: Sequence[str]) -> dict[str, float]:
    return {k: _number(v, f"{where}.{k}", -60.0, 12.0) for k, v in _object(value, where, keys).items()}


def bass_root(key: str) -> int:
    """MIDI note of a key's root in the bass register, D1..C#2: a sub above 70 Hz has no weight left."""
    match = re.match(r"\s*([A-Ga-g])([#b]?)", key) if isinstance(key, str) else None
    if not match:
        raise ValueError(f"key must start with a note, e.g. 'F minor', got {key!r}")
    return 26 + (midi_of(f"{match.group(1).upper()}{match.group(2)}1", "key") - 26) % 12


def read_sound(name: str, raw: Any, bus: str | None = None, root: int = 29) -> Sound:
    """Check one entry of `sounds`; `bus` and `root` are used where it doesn't say."""
    where = f"sounds.{name}"
    if not isinstance(name, str) or not _SOUND_NAME.fullmatch(name) or len(name) > 64:
        raise ValueError(f"sound names use a-z, 0-9 and _ and start with a letter (max 64 chars), got {name!r}")
    if name in _RESERVED_NAMES:
        raise ValueError(f"sound name {name!r} is a reserved Windows file name; choose another name")
    params = dict(_object(raw, where))
    sources = [source for source in ("voice", "sample", "instrument", "layers") if params.get(source) is not None]
    if len(sources) > 1:
        raise ValueError(f"{where} needs one of voice, sample, instrument or layers, not {' and '.join(sources)}")
    if not sources and name not in VOICE_BUS:
        raise ValueError(f"{where} needs a voice ({', '.join(VOICE_BUS)}), a sample, an instrument or layers")
    raw_voice = params.pop("voice", None)
    voice = raw_voice if raw_voice is not None else (None if sources else name)
    sample = params.pop("sample", None)
    if voice is not None and (not isinstance(voice, str) or voice not in VOICE_BUS):
        raise ValueError(f"{where}.voice must be one of {', '.join(VOICE_BUS)}, got {voice!r}")
    if sample is not None and (not isinstance(sample, str) or not sample.strip()):
        raise ValueError(f"{where}.sample must be a file path or 'factory:...' name, got {sample!r}")
    level = _number(params.pop("db", 0.0), f"{where}.db", -60.0, 24.0)
    raw_bus = params.pop("bus", None)
    chosen = raw_bus if raw_bus is not None else (VOICE_BUS[voice] if voice else bus or "perc")
    if not isinstance(chosen, str) or chosen not in BUSES:
        raise ValueError(f"{where}.bus must be one of {', '.join(BUSES)}, got {chosen!r}")
    if voice is None:
        if "instrument" in sources:
            inst = params["instrument"]
            if not isinstance(inst, str) or inst not in INSTRUMENTS:
                raise ValueError(f"{where}.instrument must be one of {', '.join(INSTRUMENTS)}, got {inst!r}")
        if "layers" in sources:
            layers = params["layers"]
            if not isinstance(layers, (list, tuple)) or not 1 <= len(layers) <= 8 or not all(isinstance(item, Mapping) for item in layers):
                raise ValueError(f"{where}.layers must be a list of 1 to 8 sounds")
        # A chord is named by its first note, so a token line can move it like any other sound.
        own = chord_notes(params["notes"], where)[0] if "notes" in params and "sample" not in sources else "C4"
        if "layers" in sources and "notes" in params:
            params["layers"] = _with_notes(params["layers"], params.pop("notes"))
        midi = midi_of(params.pop("note", own), f"{where}.note")
        return Sound(name, None, sample, params, chosen, level, midi)
    if voice in _PLAYS_NOTE:
        midi = midi_of(params.pop("note", _LEAD_NOTE if voice == "lead" else root), f"{where}.note")
        params["note"] = midi
    else:
        midi = 60
    return Sound(name, voice, None, params, chosen, level + VOICE_DB[voice], midi)


def _with_notes(layers: Any, notes: Any) -> Any:
    """Give the notes of a stacked sound to every layer that can play them and has none."""
    if not isinstance(layers, (list, tuple)):
        return layers
    first = notes.replace(",", " ").split()[0] if isinstance(notes, str) else notes[0]
    return [layer if not isinstance(layer, Mapping)
            else {"notes": notes, **layer} if "instrument" in layer or layer.get("voice") in _PLAYS_NOTES
            else {"note": first, **layer} if layer.get("voice") in _PLAYS_NOTE else layer for layer in layers]


class _Reader:
    """Reads patterns and creates the sounds they mention on the way."""

    def __init__(self, spec: Mapping[str, Any], root: int) -> None:
        self.root = root
        self.raw = dict(_object(spec.get("sounds"), "sounds"))
        if len(self.raw) > _MAX_SOUNDS:
            raise ValueError(f"sounds has {len(self.raw)} entries; the limit is {_MAX_SOUNDS}")
        self.sounds: dict[str, Sound] = {}

    def _described(self, name: str, inside: tuple[str, ...] = ()) -> Any:
        """The entry of a sound, merged into the one it is based on."""
        raw = self.raw.get(name)
        if not isinstance(raw, Mapping) or "base" not in raw:
            return raw
        base = raw["base"]
        if not isinstance(base, str) or base not in self.raw or base in (*inside, name):
            raise ValueError(f"sounds.{name}.base must be another entry of sounds, got {base!r}")
        parent = self._described(base, (*inside, name))
        if base in VOICE_BUS and not any(source in (parent or {}) for source in ("voice", "sample", "instrument", "layers")):
            parent = {"voice": base, **(parent or {})}
        return merge(_object(parent, f"sounds.{base}"), {k: v for k, v in raw.items() if k != "base"})

    def sound(self, name: str, layer: str, where: str) -> Sound:
        if name not in self.sounds:
            if name not in self.raw and name not in VOICE_BUS:
                known = sorted({*self.raw, *VOICE_BUS})
                raise ValueError(f"{where}: no sound {name!r}; define it in sounds or use {', '.join(known)}")
            self.sounds[name] = read_sound(name, self._described(name), _LAYER_BUS[layer], self.root)
        return self.sounds[name]

    def pattern(self, layer: str, name: str, raw: Any) -> Pattern:
        where = f"patterns.{layer}.{name}"
        if not isinstance(name, str) or not _SOUND_NAME.fullmatch(name) or len(name) > 128:
            raise ValueError(f"{where}: pattern names use a-z, 0-9 and _ and start with a letter")
        if raw is None:
            raise ValueError(f"{where} must be text or an object, got None")
        if isinstance(raw, str):
            if layer == "drums":
                raise ValueError(f'{where} must map sounds to grids, e.g. {{"kick": "x.........x....."}}')
            lines = {None: raw}
        else:
            lines = _object(raw, where)
        read: list[tuple[int, list[Hit]]] = []
        for sound, line in lines.items():
            if not isinstance(line, str) or not line.strip(" |"):
                raise ValueError(f"{where} must be text, got {line!r}")
            parts = line.strip(" |").split("|")
            if len(parts) > MAX_BARS:
                raise ValueError(f"{where} has {len(parts)} bars; the limit is {MAX_BARS}")
            parse = self._grid if layer == "drums" else self._tokens
            read.append((len(parts), parse(layer, sound, parts, f"{where}.{sound}" if sound else where)))
        bars = max((size for size, _ in read), default=1)
        # Shorter lines repeat under the longest one.
        hits = [replace(h, step=h.step + start, length=min(h.length, bars * STEPS - (h.step + start))) for size, line in read
                for start in range(0, bars * STEPS, size * STEPS) for h in line if h.step + start < bars * STEPS]
        return Pattern(name, bars, tuple(sorted(hits, key=lambda h: (h.step, h.sound))))

    def _grid(self, layer: str, sound: str, bars: Sequence[str], where: str) -> list[Hit]:
        source = self.sound(sound, layer, where)
        hits = []
        for bar, text in enumerate(bars):
            cells = "".join(text.split())
            bad = sorted(set(cells) - set(_DRUM_DB) - {"."})
            if not cells or bad:
                raise ValueError(f"{where}: a grid uses X x o 1-9 and '.', got {text!r}")
            if len(cells) > _MAX_CELLS:
                raise ValueError(f"{where}: bar {bar + 1} has {len(cells)} cells; the limit is {_MAX_CELLS}")
            size = STEPS / len(cells)
            hits += [Hit(sound, bar * STEPS + i * size, size, source.midi, _DRUM_DB[c])
                     for i, c in enumerate(cells) if c != "."]
        return hits

    def _tokens(self, layer: str, line_sound: str | None, bars: Sequence[str], where: str) -> list[Hit]:
        own = line_sound or _LAYER_VOICE.get(layer)
        hits: list[Hit] = []
        for bar, text in enumerate(bars):
            tokens = text.split()
            if not tokens:
                raise ValueError(f"{where}: bar {bar + 1} is empty; write '.' for a silent bar")
            if len(tokens) > _MAX_CELLS:
                raise ValueError(f"{where}: bar {bar + 1} has {len(tokens)} tokens; the limit is {_MAX_CELLS}")
            size = STEPS / len(tokens)
            for i, token in enumerate(tokens):
                step = bar * STEPS + i * size
                if token == ".":
                    continue
                if token == "-":
                    self._extend(hits, step, size)
                    continue
                match = _TOKEN.fullmatch(token)
                if not match:
                    raise ValueError(f"{where}: cannot read {token!r}; use a note (F1), a sound (yo, yo:G1), "
                                     "'-' to hold, '.' to rest, '~G1' to slide, '@-6' for level")
                name = match["sound"] or own
                if match["slide"] and hits and match["sound"] is None:
                    name = hits[-1].sound
                if name is None:
                    raise ValueError(f"{where}: {token!r} needs a sound, e.g. 'riser' or 'pad:{token}'")
                source = self.sound(name, layer, where)
                pitch = match["at"] or match["note"]
                level = _number(float(match["db"] or 0.0), f"{where}: level of {token!r}", -60.0, 0.0)
                hit = Hit(name, step, size, midi_of(pitch) if pitch else source.midi, level, bool(match["slide"]))
                if hit.slide and not self._extend(hits, step, size, sound=name):
                    raise ValueError(f"{where}: {token!r} has nothing to slide from; hold a note of the same "
                                     "sound right before it")
                hits.append(hit)
        return hits

    @staticmethod
    def _extend(hits: list[Hit], step: float, size: float, sound: str | None = None) -> bool:
        """Lengthen the notes that end at `step`. Slides keep their length: it is their glide time."""
        found = False
        for i, hit in enumerate(hits):
            if not hit.slide and abs(hit.step + hit.length - step) < 1e-6 and sound in (None, hit.sound):
                hits[i] = replace(hit, length=hit.length + size)
                found = True
        return found


def _sequence(text: Any, where: str, patterns: Mapping[str, Pattern], bars: int) -> tuple[tuple[str, int] | None, ...]:
    if not isinstance(text, str) or not (tokens := text.split()):
        raise ValueError(f"{where} must list patterns, e.g. 'a a a b', got {text!r}")
    if len(tokens) > MAX_BARS:
        raise ValueError(f"{where} lists {len(tokens)} items; the limit is {MAX_BARS}")
    cells: list[tuple[str, int] | None] = []
    for token in tokens:
        name, star, count = token.partition("*")
        if star and not (count.isascii() and count.isdigit() and 1 <= int(count) <= MAX_BARS):
            raise ValueError(f"{where}: {token!r} should look like 'a*4'")
        if name != "-" and name not in patterns:
            raise ValueError(f"{where}: no pattern {name!r}; there are {', '.join(patterns) or 'none for this layer'}")
        if len(cells) < bars:
            once = [None] if name == "-" else [(name, i) for i in range(patterns[name].bars)]
            need = min(int(count or 1), (bars - len(cells) + len(once) - 1) // len(once))
            cells += (once * need)[:bars - len(cells)]
    return tuple(cells[i % len(cells)] for i in range(bars))


def _sweep(value: Any, where: str) -> tuple[str, float, float]:
    kind = "low_pass"
    if isinstance(value, Mapping):
        if len(value) != 1 or not set(value) <= {"low_pass", "high_pass"}:
            raise ValueError(f"{where} must be [from_hz, to_hz] or {{\"high_pass\": [from_hz, to_hz]}}")
        kind, value = next(iter(value.items()))
    if not isinstance(value, (list, tuple)) or len(value) != 2:
        raise ValueError(f"{where} must be [from_hz, to_hz], got {value!r}")
    first, last = (_number(v, where, 20.0, 20000.0) for v in value)
    return kind, first, last


def _sections(raw: Any, patterns: Mapping[str, Mapping[str, Pattern]]) -> tuple[Section, ...]:
    if not isinstance(raw, (list, tuple)) or not raw:
        raise ValueError("sections must be a non-empty list")
    if len(raw) > MAX_BARS:
        raise ValueError(f"the track has {len(raw)} sections; the limit is {MAX_BARS}")
    out: list[Section] = []
    start = 0
    for i, item in enumerate(raw):
        where = f"sections[{i}]"
        if not isinstance(item, Mapping):
            raise ValueError(f"{where} must be an object, got {type(item).__name__}")
        item = _object(item, where, ("name", "bars", "level", "filter", *LAYERS))
        bars = item.get("bars", 16)
        if isinstance(bars, bool) or not isinstance(bars, int) or not 1 <= bars <= MAX_BARS:
            raise ValueError(f"{where}.bars must be a whole number 1..{MAX_BARS}, got {bars!r}")
        level: dict[str, tuple[float, float]] = {}
        for layer, value in _object(item.get("level"), f"{where}.level", LAYERS).items():
            pair = value if isinstance(value, (list, tuple)) else (value, value)
            if len(pair) != 2:
                raise ValueError(f"{where}.level.{layer} must be dB or [from_db, to_db]")
            level[layer] = tuple(_number(v, f"{where}.level.{layer}", -60.0, 12.0) for v in pair)  # type: ignore[assignment]
        raw_name = item.get("name")
        if raw_name is not None and not isinstance(raw_name, str):
            raise ValueError(f"{where}.name must be text, got {type(raw_name).__name__}")
        out.append(Section(
            name=(raw_name or "").strip() or f"Section {i + 1}", start=start, bars=bars,
            layers={layer: _sequence(item[layer], f"{where}.{layer}", patterns[layer], bars)
                    for layer in LAYERS if item.get(layer) not in (None, "-")},
            level=level,
            filters={layer: _sweep(v, f"{where}.filter.{layer}")
                     for layer, v in _object(item.get("filter"), f"{where}.filter", LAYERS).items()},
        ))
        start += bars
    if start > MAX_BARS:
        raise ValueError(f"the track has {start} bars; the limit is {MAX_BARS}")
    return tuple(out)


_TOP_KEYS = ("title", "bpm", "key", "sounds", "patterns", "sections", "duck", "breath_ms", "swing", "mix", "sends",
             "effects", "master", "notes")


def load(spec: Any) -> Song:
    """Check a spec and resolve it into a `Song`; errors say where the problem is."""
    if not isinstance(spec, Mapping):
        raise ValueError(f"the spec must be an object, got {type(spec).__name__}")
    spec = _object(spec, "the spec", _TOP_KEYS)
    raw_title = spec.get("title")
    if raw_title is not None and not isinstance(raw_title, str):
        raise ValueError(f"title must be text, got {type(raw_title).__name__}")
    title = (raw_title or "").strip() or "Untitled"
    if len(title) > 200:
        raise ValueError(f"title is {len(title)} characters long; the limit is 200")
    raw_key = spec.get("key")
    if raw_key is not None and not isinstance(raw_key, str):
        raise ValueError(f"key must be text, got {type(raw_key).__name__}")
    key = raw_key or "F minor"
    root = bass_root(key)
    reader = _Reader(spec, root)
    raw_patterns = _object(spec.get("patterns"), "patterns", LAYERS)
    patterns: dict[str, dict[str, Pattern]] = {}
    for layer in LAYERS:
        layer_patterns = _object(raw_patterns.get(layer), f"patterns.{layer}")
        if len(layer_patterns) > _MAX_PATTERNS:
            raise ValueError(f"patterns.{layer} has {len(layer_patterns)} patterns; the limit is {_MAX_PATTERNS}")
        patterns[layer] = {name: reader.pattern(layer, name, raw) for name, raw in layer_patterns.items()}
    # Sounds nobody plays yet are still checked, so a typo shows up right away.
    for name in reader.raw:
        reader.sound(name, "drums", f"sounds.{name}")
    sounds = {name: reader.sounds[name] for name in (*reader.raw, *(n for n in reader.sounds if n not in reader.raw))}
    sections = _sections(spec.get("sections"), patterns)

    duck = {s.name: _DUCK[s.bus] for s in sounds.values() if s.bus in _DUCK}
    if spec.get("duck") is not None:
        allowed_duck = tuple(dict.fromkeys((*sounds, *VOICE_BUS)))
        duck = {k: _number(v, f"duck.{k}", 0.0, 8.0) for k, v in _object(spec["duck"], "duck", allowed_duck).items()}
    filtered_buses = {layer for s in sections for layer in s.filters}
    effects = _object(spec.get("effects"), "effects", _MIX_BUSES)
    for bus, chain in effects.items():
        if not isinstance(chain, (list, tuple)):
            raise ValueError(f"effects.{bus} must be a list of {{plugin, params}}")
        try:
            built = build_chain(0, chain) if chain else None
        except ValueError as exc:
            raise ValueError(f"effects.{bus}: {exc}") from None
        if built and bus in filtered_buses and any(slot["slot"] == 9 for slot in built["slots"]):
            raise ValueError(f"effects.{bus} uses slot 9, which is reserved for section filters; use slots 0..8")
    sends = {bus: _levels(v, f"sends.{bus}", ("reverb", "delay"))
             for bus, v in _object(spec.get("sends"), "sends", (*BUSES, "drums", "bass")).items()}
    master_bounds = {"drive_db": (-24.0, 24.0), "ceiling_db": (-24.0, 12.0)}
    return Song(
        title=title,
        bpm=_number(spec.get("bpm", 174), "bpm", 60.0, 240.0),
        key=key,
        sounds=sounds,
        patterns=patterns,
        sections=sections,
        duck=duck,
        breath_ms=_number(spec.get("breath_ms", _BREATH_MS), "breath_ms", 0.0, 120.0),
        swing=_number(spec.get("swing", 0.0), "swing", 0.0, 0.5),
        mix=_levels(spec.get("mix"), "mix", _MIX_BUSES),
        sends=sends,
        effects=effects,
        master={"drive_db": 0.0, "ceiling_db": -0.3} | {
            k: _number(v, f"master.{k}", *master_bounds[k])
            for k, v in _object(spec.get("master"), "master", ("drive_db", "ceiling_db")).items()},
    )
