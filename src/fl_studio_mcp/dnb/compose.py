"""Original drum & bass ideas: a style and a seed in, a complete track spec out.

A drop is drums, a sub riff and one bass that answers it, with silence between the hits: nothing
else plays there. Every part (form, drums, sub, growl, vocal, music, sound) has its own random
stream, so one part can be rolled again while the rest of the track stays the same. Pure Python.
"""

from __future__ import annotations

import math
import random
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

from . import band, library
from . import theme as themes
from .spec import STEPS, _number, note_name, tidy, token_line
from .theory import Chord, Key, names, play

_GROWL_LETTERS = frozenset("aeioruwy")

PARTS = ("form", "drums", "sub", "growl", "vocal", "music", "sound")
FORMS = {
    "full": "24-bar intro, build, 48-bar drop, 24-bar break, build, 48-bar drop, ending (about 4 minutes)",
    "short": "16-bar intro, build, 32-bar drop, 8-bar ending (about 1:30)",
    "drop": "only the 32-bar drop, for trying ideas quickly",
}
SOUND_SETS = {
    "auto": "with voices when FL Studio's library is there",
    "factory": "vocal shots from the library FL Studio installs",
    "synth": "no vocals, everything is made by the engine",
}
# What the second drop of the full form does differently from the first. In all but the first its bass has another voice.
SECONDS = {
    "same": "goes the way of the first with the riffs swapped",
    "bass first": "opens with sub and bass together, the riff comes later",
    "half time": "falls to half the tempo for its middle eight bars",
    "false start": "two bars of a slow beat with the bass alone, then it drops for real",
    "rolling": "ghost snares and running hats all the way through",
}


@dataclass(frozen=True)
class Style:
    doc: str
    riffs: tuple[str, ...]  # Keys of _RIFFS or _ROLLS.
    themes: tuple[str, ...]  # Harmony of the intro.
    breaks: tuple[str, ...]
    turns: tuple[str, ...]  # Where the riff goes in the third bar of a phrase in the last part of a drop.
    lead: str  # What plays a tune, one of `band.LEADS`.
    seventh: bool = False  # Softer chords.
    chops: bool = False  # Off-beat chords in the intro, a siren in the break.


_STYLES = {
    "jump_up": Style(
        "Jump-up: a hard two-step, a rolling sub riff in eighths and chopped, metallic basses that answer it.",
        ("roll", "wide", "creep", "stutter", "dip", "knock"),
        ("i VI iv v", "i VI III VII", "i bII VI V", "i iv VI V"), ("VI VII i v", "iv VI i V", "VI III iv V"), ("i", "VI", "bII"), "pluck"),
    "ragga": Style(
        "Ragga jump-up: the bass leads in a dancehall 3+3+2 with the sub under it; off-beat chords and a siren outside the drops.",
        ("skip", "dance", "yard", "sway"),
        ("i VII VI V", "i VI VII i", "i VII VI VII", "i iv VII i"), ("VI VII i V", "iv VI i V", "VI VII III V"), ("VI", "i", "VI"), "whistle", chops=True),
    "roller": Style(
        "Roller: long sub notes that slide, a two-step that never stops, a few barks, soft seventh chords. Hypnotic.",
        ("deep", "long", "slide", "tumble", "lean"),
        ("i VI iv VII", "i iv VI v", "i i VI VII", "i VII iv v"), ("VI VII i v", "iv VII III VI", "VI v i VII"), ("i",), "hollow", seventh=True),
    "foghorn": Style(
        "Foghorn: huge sliding horn notes with their own sub, answered by short barks, then a riff and a stomp.",
        ("wide", "skip", "knock", "yard"),
        ("i VI bII V", "i i VI bII", "i VI iv V"), ("VI VII i V", "VI bII i V", "iv VI i V"), ("i", "bII"), "saw"),
}
STYLES = {name: style.doc for name, style in _STYLES.items()}
STYLE_LEADS = {name: style.lead for name, style in _STYLES.items()}

# --- drums: every pattern is one bar ------------------------------------------------------------

_TWO_STEP = {"kick": "x...............", "kick2": "..........x.....", "snare": "....x.......x..."}
_OPEN = {"top_long": "........x......."}
_CRASH = {"crash": "x..............."}
_BEAT = {**_TWO_STEP, "top": "..x...x.......x.", **_OPEN}
# The last half bar of eight: the beat stops there and only this plays. A track has each of them once at most.
_FILLS: tuple[dict[str, str], ...] = (
    {"kick2": "..x.....", "snare": "....x..x", "top_long": "x......."}, {"kick2": "..x.....", "snare": "....x.x.", "top_long": "x......."},
    {"kick2": "..x.....", "snare": "....x.8x", "top_long": "x......."}, {"kick2": "......x.", "snare": "x...x..."}, {},
    {"kick2": "x..x..x."}, {"kick2": "x.......", "roll": "..6.7788"}, {"kick2": "x....x..", "snare": "...x..x."},
)
# Something small in the fourth bar, where the bass answers: from which step on a drum is out, and what comes in.
_TURNS: tuple[tuple[dict[str, int], dict[str, str]], ...] = (
    ({}, {"snare": ".......5.5......"}), ({"kick": 1}, {}), ({"top": 0}, {"top_long": "......x.......x."}), ({}, {"kick2": "...x............"}),
    ({}, {"kick2": "..............x."}),
)
_ROLLED = ({"top": 0}, {"snare": ".......3.3.....3", "top": "x.6.x.6.x.6.x.6."})
# Two bars at the end of a part that leave the bass alone, with a few hits that keep the time.
_STOPS = (
    ({"kick": "x...............", "top_long": "....8...8...8..."}, {"top_long": "8...8...8.......", "snare": "............7.8x"}),
    ({"kick": "x...............", "snare": "........x......."}, {"kick": "x...............", "roll": "........6.6.7788"}),
    ({"kick": "x.....x.........", "top": "..8...8...8...8."}, {"top": "..8...8.........", "snare": "........x...x.x."}),
)
_HALF = {"kick": "x...............", "kick2": "..........x.....", "snare": "........x.......", "top": "....x.......x.x."}
_DRUMS: dict[str, dict[str, str]] = {
    # At half the tempo, and the way back.
    "half": _HALF, "half_in": {**_HALF, **_CRASH}, "half2": {**_HALF, "kick2": "......x...x....."}, "half_out": {**_HALF, "snare": "........x...x.x."},
    "false1": {**_HALF, "kick2": "......x.........", **_CRASH, "impact": "8..............."}, "false2": {**_HALF, "kick2": "......x...x.....", "snare": "........x...x..x"},
    # The stomp: kicks on the beat, then faster, then nothing.
    "stomp": {"kick": "x...............", "kick2": "........x.......", "snare": "....x.......x...", "top": "..x...x...x...x."},
    "stomp_in": {"kick": "x...............", "kick2": "........x.......", "snare": "....x.......x...", "top": "..x...x...x...x.", **_CRASH},
    "four": {"kick": "x.......x.......", "kick2": "....x.......x...", "top": "..x...x...x...x."},
    "rush": {"kick": "x...............", "kick2": "..x.x.x.x.x.x...", "top": "......x.......x."},
    "stop": {"kick": "x...............", "snare": "....x..........."},
    "last": {"kick": "x...............", **_CRASH},
    # Outside the drops.
    "land": {"impact": "x...............", "tick": "......7...8.8..."}, "tick": {"tick": "......7...8.8..."},
    "hats": {"tick": "......7...8.8...", "hat": "6.4.6.4.6.4.6.4."},
    "pulse": {"kick": "8...8...8...8...", "hat": "..8...8...8...8."},
    "push": {"kick": "8...8...8...8...", "hat": "..8...8...8...8.", "roll": "5...5...5...5..."},
    "climb": {"kick": "8...8...8...8...", "hat": "..8...8...8...8.", "roll": "6.6.6.6.7.7.7.7."},
    "race": {"kick": "8.8.8.8.8.8.8.8.", "roll": "6.6.7.7.88889999"},
}

# Other beats for the drops, as the `drums` of a theme.
BEATS: dict[str, dict[str, str]] = {
    "skippy": {"kick": "x.....x...x.....", "snare": "....x.......x...", "top": "..x...x...x...x."},
    "rolling": {"kick": "x.........x.....", "snare": "....x..3.3..x..3", "top": "x.6.x.6.x.6.x.6."},
    "late": {"kick": "x..x......x.....", "snare": "....x.......x...", "top": "..x...x...x...x."},
    "break": {"kick": "x.x.......xx....", "snare": "....x..5.5..x..5", "top": "x.x.x.x.x.x.x.x."},
    "steppers": {"kick": "x...x...x...x...", "snare": "....x.......x...", "top": "..x...x...x...x."},
    "half": {"kick": "x.........x.....", "snare": "........x.......", "top": "..x.x...x...x.x."},
    "two bars": {"kick": "x.........x..... | x.....x...x...8.", "snare": "....x.......x... | ....x.......x..5", "top": "..x...x...x...x."},
}

# --- basses ------------------------------------------------------------------------------------

# Sub riffs in eighths, in semitones above the chord: the bar that repeats and the one that turns it.
_RIFFS = {
    "roll": ("0 0 3 0 . 0 1 0", "0 0 3 0 . 7 5 3"), "wide": ("0 0 . 0 3 . 0 0", "0 0 . 0 1 . 7 7"), "creep": ("0 1 0 . 0 0 3 1", "0 1 0 . 0 0 5 3"),
    "stutter": ("0 . 0 0 1 . 0 3", "0 . 0 0 1 3 1 ."), "dip": ("3 1 0 . 0 0 1 0", "3 1 0 . 0 0 5 3"), "knock": ("0 0 . 0 0 . 3 1", "0 0 . 0 5 . 3 1"),
    "skip": ("0 - - 0 - - 3 -", "0 - - 0 - - 1 -"), "dance": ("0 - . 0 - . 1 3", "0 - . 0 - . 3 1"), "yard": ("0 - - 3 - - 0 1", "0 - - 3 - - 5 3"),
    "sway": ("0 - . 0 - . 7 -", "0 - . 0 - . 5 3"),
}
_RISES = ("0 1 3 5 6 7 10 12", "0 0 3 3 5 5 6 7", "0 3 1 5 3 6 5 7")
# Two bars of a roller in 16ths.
_ROLLS = {
    "long": ("0 - - - - - 0 - 0 - 0 - ~3 - 1 -", "0 - - - - - 0 - 0 - 0 - ~5 - 3 -"),
    "slide": ("0 - - - ~3 - 0 - - - 0 - - - 1 -", "0 - - - ~3 - 0 - - - 7 - ~5 - 3 -"),
    "deep": ("0 - - - - - - - 0 - ~5 - 3 - 1 -", "0 - - - - - - - 0 - ~7 - 5 - 3 -"),
    "tumble": ("0 - . 0 - - 0 - 0 - . 3 - - 0 -", "0 - . 0 - - 0 - 1 - . 3 - - ~1 -"),
    "lean": ("0 - - - - - 3 - 1 - 0 - - - - -", "0 - - - - - 3 - 5 - ~3 - 0 - - -"),
}
# Horn phrases: semitones the horn slides through and how many 16ths it lasts.
_HORNS = (((0, 0, 0), 14), ((0, 0, -2), 14), ((1, 0, 0), 14), ((0, 0, 3, 1), 14), ((3, 1, 0), 10), ((-2, 0), 10), ((0, 1), 8),
          ((5, 3, 0), 12), ((0, 6, 5), 12), ((0, 0, 7), 10))

# What the bass does, in eighths: `a`-`d` are the short sounds, `l` and `m` the long ones, `c:3` is three semitones up.
# After one sub note it has the bar for itself.
_REPLIES = ("a . b b . c d .", "b b a:3 . c:1 . d d", "b . b . b c:1 d:1 .", "l - . b b . c:3 c:3", "a . b . m - d d", ". b b . c . d:3 d:1",
            "b b . b b . c:3 c:1")
# Together with the sub, each with a riff that leaves it room.
_PAIRS = (
    (("0 - - 0 - - 3 -", "0 - - 0 - - 1 -"), ("l - . b b . c .", "l - . m - . d d")),
    (("0 0 . 0 3 . 0 0", "0 0 . 0 1 . 0 0"), (". . l - . . . .", ". . l - . . c:3 c")),
    (("0 0 3 0 . 0 1 0", "0 0 3 0 . . . ."), ("a . b . . b c:1 .", "a . b . c c:3 . d")),
    (("0 - . 0 0 . 1 0", "0 - . 0 0 . 5 3"), (". b . l - . d d", ". b . b . c d:1 .")),
    (("0 . 0 . 0 - 3 -", "0 . 0 . 0 - 1 -"), ("b . b . l - c .", "b . b . m - d:1 .")),
)
# Alone over a stomp.
_STOMPS = (". b . c . b d:1 d", ". b . c b:3 b:3 d:1 d:1", "b . b . b:3 . c:1 .", ". b . b . c d d", ". b . b c:1 c:1 d d", "b b . b b . c c",
           "b . b . c . d .", "l - - . c:3 c:3 d:1 d:1", ". b . l - . b b")
# While the drums rest, in 16ths.
_RUNS = ("b . b . b . b b b b c:3 c:3 . d:1 d:1 .", "b b . b b . b b . b b . c . d .", "a a . b b . a:3 a:3 . b b . c c . d")
_ENDS = ("l - . . b . . .", "b b . . m - . .", "b . b . l - . .")
_TEASES = (". . . . b . b b", ". . b . . b b .", "l - . . b . c .")
# After the late snare of a beat at half the tempo, and the sub in front of it in 16ths.
_HEAVY = (". . . . . l - -", ". . . . . b . b", ". . . . . m - -", ". . . . . c . d", ". . . . . b b .")
_DRAGS = {"drag": "0 - - - - - - . . . . . . . . .", "drag2": "0 - - - - - ~3 - . . . . . . . .", "drag3": "0 - - - 0 - ~1 - . . . . . . . ."}
# Now and then, over a roller.
_CALLS = ("x . . x . . y -", ". . x . y . z .", "x x . y . . z .", ". . . x . x y -", "x - . y . z . .", ". x . x . y . z")
_SPARSE = (". . . . . . l -", ". . . b . . . .", ". . . . . b . c", ". . a - . . . .", ". . . . . . b b")
# The letters of the second drop: the short sounds trade places, the long ones are new.
_TWINS = str.maketrans("abcdlm", "cdabno")


class _Writer:
    """Collects sounds and patterns. Patterns are written when a section first asks for them."""

    def __init__(self, style: str, seed: int, reroll: Mapping[str, int], key: str, bpm: float, words: Sequence[str], voices: bool,
                 brought: themes.Theme | None = None, second: str | None = None) -> None:
        self.style, self.kind, self.voices, self.key, self.brought = _STYLES[style], style, voices, Key(key), brought
        self.tonic, self.bar_s = self.key.tonic, 240.0 / bpm
        self.rng = {part: random.Random(f"{style}/{part}/{reroll.get(part, seed)}") for part in PARTS}
        self.patterns: dict[str, dict[str, Any]] = {layer: {} for layer in ("drums", "sub", "growl", "vocal", "music", "lead", "fx")}
        rng, tone = self.rng, self.rng["sound"]
        self.sounds = {**band.drums(rng["drums"]), **band.basses(self.tonic, self.key.bass), **band.effects(self.tonic, self.bar_s)}
        self._drums(rng["drums"])
        self._music(rng["music"])
        self._subs(rng["sub"])
        if words:
            made, self.letters = band.talkers(words[:6], [*self.sounds, "sub"], tone)
        else:
            made, self.letters = band.barks(tone)
        self.sounds |= made
        self._lines(rng["growl"])
        if voices:
            self.sounds |= band.vocals(rng["vocal"])
            self.patterns["vocal"] |= {**{f"call{i}": f"call{i} - - - - - - -" for i in (1, 2, 3)}, "launch": ". . . . launch - - -"}
        self.sung: list[str] = []
        if brought and brought.voice:
            self._voice(brought.voice, key, rng["vocal"])
        way = random.Random(f"{style}/way/{reroll.get('form', seed)}")
        self.fills = [f"fill{i}" for i in way.sample(range(1, len(_FILLS) + 1), len(_FILLS))]
        self.second = second or way.choice(self._ways())
        whole = "- - - - - - -"
        self.patterns["fx"] |= {
            "horn": f". . horn {'- ' * 4}-", "horn2": f". . horn2 {'- ' * 4}-", "slide": f"slide {whole}", "slide2": f"slide2 {whole}",
            "rise": " | ".join(["rise - - -"] + ["- - - -"] * 7), "fall": "fall - - - | - - - -", "siren": ". . . . siren - - -",
        }

    # --- parts ---------------------------------------------------------------------------------

    def _drums(self, rng: random.Random) -> None:
        bars = beats(self.brought.drums) if self.brought and self.brought.drums else [_BEAT]
        self.beats, own = len(bars), self.patterns["drums"]
        own |= _DRUMS
        for name, played in (("beat", bars), ("rolled", [_over(bar, *_ROLLED) for bar in bars])):
            own |= {f"{name}{i if i > 1 else ''}": bar for i, bar in enumerate(played, 1)}
            own |= {f"{name}_in": {**played[0], **_CRASH}, f"{name}_first": {**played[0], **_CRASH, "impact": "8..............."}}
        own |= {f"turn{i}": _over(bars[3 % self.beats], *turn) for i, turn in enumerate(rng.sample(_TURNS, 4), 1)}
        last = {name: _sixteen(grid)[:8] for name, grid in bars[7 % self.beats].items()}
        for i, fill in enumerate(rng.sample(_FILLS, len(_FILLS)), 1):
            lines = {name: last.get(name, "." * 8) + fill.get(name, "." * 8) for name in {**last, **fill}}
            own[f"fill{i}"] = {name: line for name, line in lines.items() if line.strip(".")}
        for i, (one, two) in enumerate(rng.sample(_STOPS, len(_STOPS)), 1):
            own |= {f"break{i}": one, f"break{i}b": two}

    def _ways(self) -> list[str]:
        """What may happen to the second drop when nobody says. What somebody brought along keeps its place."""
        out, brought = [name for name in SECONDS if name != "same"], self.brought
        if self.kind == "roller" or brought and (brought.bass or brought.melody and brought.drop == "riff"):
            out.remove("bass first")
        if brought and brought.drums:
            out.remove("half time")
        return out

    def _music(self, rng: random.Random) -> None:
        style, brought = self.style, self.brought
        major = {"themes": ("I V vi IV", "I vi IV V", "I IV vi V"), "breaks": ("IV V vi V", "vi IV I V"), "turns": ("I", "vi", "IV")}
        first, lifts, turns = (getattr(style, part) if self.key.minor else major[part] for part in ("themes", "breaks", "turns"))
        # One or two pages of eight bars, each a list of chords that share it evenly.
        self.theme, self.lift = [self.key.chords(rng.choice(first))], [self.key.chords(rng.choice(lifts))]
        self.turn = self.key.chord(rng.choice(turns))
        self.lead: list[str] = []
        if brought:
            self.theme = themes.pages(brought) or self.theme
        if brought and brought.melody:
            self.lift = themes.pages(brought, other=True)
            self._lead(brought)
        used = list({chord.name: chord for page in ([self.tonic], *self.theme, *self.lift) for chord in page}.values())
        self.sounds |= band.music(used, self.tonic, style.seventh, style.chops, self.bar_s, rng)
        for name in (chord.name for chord in used):
            pad, chop = f"pad_{name} - - - - - - - | - - - - - - - -", f"chop_{name}"
            self.patterns["music"] |= {f"pad_{name}": pad, **({f"chops_{name}": {
                f"pad_{name}": pad, chop: f". . {chop} . . . {chop} {chop}@-4 | . . {chop} . . . {chop} ."}} if style.chops else {})}
        self.patterns["music"]["wall"] = "wall - - - - - - -"

    def _lead(self, brought: themes.Theme) -> None:
        """The tune itself, a build made of its start and an ending."""
        tune = themes.in_lead(brought.melody)
        lines = {"tune": tune.cut(0, min(tune.bars, themes.PAGE)), "hook": themes.hook(tune)}
        if tune.bars > themes.PAGE:
            lines["tune2"] = tune.cut(themes.PAGE, themes.PAGE)
        if end := themes.close(tune, self.tonic.tones()):
            lines["close"] = end
        self.lead = [name for name in ("tune", "tune2") if name in lines]
        self.patterns["lead"] = {name: line.text() for name, line in lines.items()}
        self.sounds["lead"] = band.lead(brought.sound or self.style.lead)

    def _voice(self, voice: themes.Voice, key: str, rng: random.Random) -> None:
        """A singer instead of shouts from the library: the hook, its syllables and a call before the drops."""
        sounds, lines = sung(voice, key, rng)
        for name in {"call1", "launch"} & set(lines):
            # Nobody else shouts where they do.
            for other in [other for other in self.sounds if other.startswith(name[:4])]:
                del self.sounds[other]
        self.sounds |= sounds
        self.patterns["vocal"] |= lines
        self.sung = [name for name in ("sing", "sing2") if name in lines]

    def _subs(self, rng: random.Random) -> None:
        bank = _ROLLS if self.kind == "roller" else _RIFFS
        self.riffs = {f"riff{i + 1}": bank[name] for i, name in enumerate(rng.sample(self.style.riffs, 3))}
        self.pairs = rng.sample(_PAIRS, 2)
        self.hummed: list[str] = []
        if self.brought and self.brought.melody and self.brought.drop == "riff":
            self.riffs["riff1"] = themes.riffs(self.brought.melody, self.key.bass)
        lines = {"hit": "0 - . . . . . .", "rise": rng.choice(_RISES)}
        self.patterns["sub"] = {name: play(line, self.tonic, self.key.bass) for name, line in lines.items()}
        self.patterns["sub"]["boom"] = "boom - - - - . . ."
        if self.brought and self.brought.bass:
            line = themes.in_bass(self.brought.bass)
            for i in range(line.bars):
                bar = line.cut(i, 1)
                self.hummed.append(f"hum{i + 1}" if bar.notes else "")
                self.patterns["sub"][f"hum{i + 1}"] = bar.text()
        self.patterns["sub"] |= {name: play(line, self.tonic, self.key.bass) for name, line in _DRAGS.items()}
        self.patterns["sub"]["drag4"] = play(_DRAGS["drag"], self.turn, self.key.low(self.turn, 26))
        for i, (sub, _) in enumerate(self.pairs, 1):
            for name, line in zip((f"under{i}", f"under{i}b"), sub, strict=True):
                played = play(line, self.tonic, self.key.bass)
                self.patterns["sub"][name] = " ".join(token if token in ".-" else f"clean:{token}" for token in played.split())
        if self.kind == "foghorn":
            for name, (slide, steps) in zip("abcd", rng.sample(_HORNS, 4), strict=True):
                midi = [self.key.bass + n for n in slide]
                shared = {"notes": names([m + 12 * (min(midi) < 26) for m in midi]), "glide": round(rng.uniform(0.5, 1.0), 2),
                          "length_s": round(steps * self.bar_s / 16, 3)}
                self.sounds["fog_" + name] = {"voice": "horn", **shared, "bright": round(rng.uniform(0.35, 0.65), 2),
                                              "fm": round(rng.uniform(0.3, 0.8), 2), "open_s": rng.choice((0.08, 0.2, 0.5)), "bus": "growl"}
                self.sounds["low_" + name] = {"voice": "boom", **shared, "drive_db": 8, "db": 2.5}
                self.patterns["growl"]["fog_" + name] = token_line([(0, "fog_" + name, steps)])
                self.patterns["sub"]["low_" + name] = token_line([(0, "low_" + name, steps)])

    def _lines(self, rng: random.Random) -> None:
        """The bars the growl can play, by name: which ones a drop uses is up to `_drop`."""
        banks = {"reply": (_REPLIES, 4), "stomp": (_STOMPS, 6), "run": (_RUNS, 2), "end": (_ENDS, 2), "tease": (_TEASES, 2), "sparse": (_SPARSE, 4)}
        lines = {f"{name}{i}": line for name, (bank, count) in banks.items() for i, line in enumerate(rng.sample(bank, count), 1)}
        lines |= {"open": ". b . b . b . b", **{f"heavy{i}": line for i, line in enumerate(_HEAVY, 1)}}
        for i, (_, (main, other)) in enumerate(self.pairs, 1):
            lines |= {f"with{i}": main, f"with{i}b": other}
        self.patterns["growl"] |= {name: self._said(line) for name, line in lines.items()}
        self.lines, brought = lines, self.brought
        # The tune or the voice somebody brought along takes the places where the bass answers.
        places = (("sparse1", "reply1", "reply3"), ("sparse2", "reply2", "reply4"))
        if brought and brought.melody and brought.drop == "answer":
            for names_, events in zip(places, themes.answers(brought.melody, self.key.bass), strict=True):
                line = token_line([(step, self._said(token), length) for step, token, length in events])
                self.patterns["growl"] |= dict.fromkeys(names_, line)
        if brought and brought.growl:
            sounds, said = mouths(brought.growl, self.bar_s)
            self.sounds |= sounds
            # What takes two bars answers in turns, the rest in every place but some.
            for names_, bar in zip(places, said, strict=False):
                self.patterns["growl"] |= dict.fromkeys(names_, bar)

    def _other(self, name: str) -> str:
        """The bar `name` of the growl in the voice of the second drop. What somebody brought along keeps its own."""
        if name not in self.lines or self.patterns["growl"][name] != self._said(self.lines[name]):
            return name
        self.patterns["growl"][f"other_{name}"] = self._said(self.lines[name].translate(_TWINS))
        return f"other_{name}"

    def _said(self, line: str) -> str:
        """A line of letters as sounds, some of them at a pitch."""
        out = []
        for token in line.split():
            letter, _, up = token.partition(":")
            name = self.letters.get(letter, letter)
            out.append(f"{name}:{note_name(self.key.bass + self.tonic.above(int(up)))}" if up else name)
        return " ".join(out)

    def _riff(self, name: str, form: str, turn: Chord | None = None, at: int = 0) -> str:
        """Bars of a riff: `a` its bar, `b` the bar that turns it (over `turn`), anything else by name.

        A bass line somebody brought along stands in for the two main riffs, bar by bar from bar `at` on.
        """
        if self.hummed and name != "riff3":
            return " ".join((self.hummed[(at + i) % len(self.hummed)] or "-") if cell in "ab" else cell for i, cell in enumerate(form.split()))
        main, other = self.riffs[name]
        turn = turn or self.tonic
        moved = f"{name}b" if turn == self.tonic else f"{name}b_{turn.name}"
        self.patterns["sub"] |= {name: play(main, self.tonic, self.key.bass), moved: play(other, turn, self.key.low(turn, 26))}
        return " ".join({"a": name, "b": moved}.get(cell, cell) for cell in form.split())

    # --- arrangement ---------------------------------------------------------------------------

    def _drop(self, second: bool) -> list[dict[str, Any]]:
        """Six eight-bar parts. A: the riff, answered every fourth bar. B: sub and bass together, then the stomp. C: A with another riff."""
        rng, n, way = self.rng["form"], 1 + second, self.second if second else "same"
        first, last = ("riff2", "riff1") if second else ("riff1", "riff2")
        turn, other = (f"turn{i + 2 * second}" for i in rng.sample((1, 2), 2))
        fills = [self.fills.pop() for _ in range(3)]
        stops = [f"break{(second + i) % len(_STOPS) + 1}" for i in range(3)]
        beat = f"beat*2 {turn} beat*3"
        phrase = rng.choice(("a a b", "a b a"))
        climb = rng.random() < 0.5  # The second phrase ends in a run of the sub or in an answer of the bass.
        replies = [f"reply{i}" for i in rng.sample((1, 2, 3, 4), 4)]
        stomps = [f"stomp{i}" for i in rng.sample((1, 2, 3, 4, 5, 6), 4)]
        under, along, run, end = f"under{n}", f"with{n}", f"run{n}", f"end{n}"

        def rest(bar: int, cell: str) -> str:
            """The bar the bass answers in, unless the line somebody brought along goes on there."""
            return (len(self.hummed) > 2 and self.hummed[bar % len(self.hummed)]) or cell

        def answered(riff: str, turn: Chord | None, one: str, two: str) -> dict[str, str]:
            half, last_bar = rest(3, "hit"), rest(7, "rise" if climb else "hit")
            return {"sub": f"{self._riff(riff, phrase, turn)} {half} {self._riff(riff, phrase, turn, 4)} {last_bar}",
                    "growl": f"-*3 {one if half == 'hit' else '-'} -*3 {two if last_bar == 'hit' else '-'}"}

        def rested(riff: str, turn: Chord | None, one: str, close: str) -> dict[str, str]:
            half = rest(3, "hit")
            return {"sub": f"{self._riff(riff, phrase, turn)} {half} {self._riff(riff, 'a b', turn, 4)} -*2",
                    "growl": f"-*3 {one if half == 'hit' else '-'} -*2 {run} {close}"}

        parts: list[dict[str, Any]] = [
            {"drums": f"beat_first {beat} {fills[0]}", **answered(first, None, replies[0], replies[1])},
            {"drums": f"beat*3 {other} beat*2 {stops[0]} {stops[0]}b", **rested(first, None, replies[1 if climb else 2], replies[3]), "vocal": f"-*6 call{n} -"},
            {"drums": f"beat_in {beat} {fills[1]}", "sub": f"{under} {under}b {under} hit {under} {under}b {under} {'hit' if climb else 'rise'}",
             "growl": f"{along} {along}b {along} {replies[2]} {along} {along}b {along} {replies[0] if climb else '-'}", "level": {"growl": -2.5}},
            {"drums": "stomp_in stomp*3 four*2 rush stop", "growl": " ".join((stomps[0], stomps[1], stomps[0], stomps[2], stomps[0], stomps[1], stomps[3], end)),
             "fx": "slide - slide2 - slide - slide2 -", "vocal": "-*7 launch"},
            {"drums": f"beat_in beat*2 {other} beat*3 {fills[2]}", **answered(last, self.turn, replies[2], replies[3])},
            {"drums": f"beat*3 {turn} beat*2 {stops[2]} last", **rested(last, self.turn, replies[0], end), "vocal": "-*6 call3 -"},
        ]
        if self.kind == "roller":
            parts = self._roll([part["drums"] for part in parts], first, last, stops[1], run, end)
        elif self.kind == "foghorn":
            cells = rng.choice(("a b a - a b a -", "a a b - a a b -")).translate(str.maketrans("ab", "cd" if second else "ab")).split()
            horns = {"sub": " ".join("hit" if cell == "-" else f"low_{cell}" for cell in cells)}
            for part, answers in ((0, replies[:2]), (4, replies[2:])):
                turns = iter(answers)
                parts[part] |= {**horns, "growl": " ".join(next(turns) if cell == "-" else f"fog_{cell}" for cell in cells)}
        self._change(parts, way, replies)
        if "cut1" in self.sounds:
            # Syllables of the voice answer where the bass did, never both at once. The second drop has more of them.
            for part, call in ((4, n % 3 + 1), *([(0, 1)] if second else [])):
                parts[part]["vocal"] = f"-*3 call{call} -*4"
            for part in parts:
                sings = [cell.startswith("call") for cell in _cells(part.get("vocal", "-"))]
                part["growl"] = " ".join("-" if i < len(sings) and sings[i] else cell for i, cell in enumerate(_cells(part["growl"])))
        if way != "same":
            for part in parts:
                part["growl"] = " ".join(self._other(cell) for cell in _cells(part["growl"]))
        return [{"name": f"Drop {n}{part}", "bars": 8, **lanes} for part, lanes in zip(("A", "A+", "B", "B+", "C", "C+"), parts, strict=True)]

    def _change(self, parts: list[dict[str, Any]], way: str, replies: Sequence[str]) -> None:
        """Turn the parts of a drop into one of `SECONDS`."""
        opening, middle = parts[0], parts[2]
        if way == "bass first":
            parts[0], parts[2] = {**middle, "drums": opening["drums"]}, {**opening, "drums": middle["drums"]}
        elif way == "half time":
            heavy = [f"heavy{i}" for i in self.rng["form"].sample(range(1, len(_HEAVY) + 1), 4)]
            said = [heavy[i] for i in (0, 1, 0, 2, 0, 1, 0, 3)]
            if self.kind == "roller":
                said[::2] = "----"
            parts[2] = {"drums": "half_in half*2 half2 half*3 half_out", "sub": "drag drag2 drag4 drag3 " * 2, "growl": " ".join(said)}
        elif way == "false start":
            drums, sub, growl = (_cells(opening[layer]) for layer in ("drums", "sub", "growl"))
            parts[0] = {**opening, "drums": " ".join(("false1", "false2", "beat_in", *drums[3:])), "sub": " ".join(("hit", "hit", *sub[2:])),
                        "growl": " ".join((*replies[2:4], *growl[2:]))}
        elif way == "rolling":
            for part in parts:
                part["drums"] = part["drums"].replace("beat", "rolled")

    def _roll(self, drums: Sequence[str], first: str, last: str, stop: str, run: str, end: str) -> list[dict[str, Any]]:
        """A roller keeps going: the sub never rests, the bass says little and most of it late."""
        def rolling(riff: str, close: str) -> str:
            return " ".join((*(self._riff(riff, "a b", at=at) for at in (0, 2, 4)), close))

        def full(riff: str) -> str:
            return rolling(riff, self._riff(riff, "a b", at=6))

        return [
            {"drums": drums[0], "sub": full(first), "growl": "-*3 sparse1 -*3 sparse2"},
            {"drums": " ".join((*_cells(drums[1])[:6], "beat", f"{stop}b")), "sub": rolling(first, self._riff(first, "a hit", at=6)),
             "growl": "- sparse1 - sparse2 - sparse1 - reply1", "vocal": "-*7 call1"},
            {"drums": drums[2], "sub": full("riff3"), "growl": "sparse3 -*2 sparse2 sparse3 -*2 sparse4"},
            {"drums": f"beat*6 {stop} {stop}b", "sub": rolling("riff3", "-*2"), "growl": f"sparse3 sparse1 sparse3 sparse2 sparse3 sparse1 {run} reply2",
             "vocal": "-*7 launch"},
            {"drums": drums[4], "sub": full(last), "growl": "- sparse1 - sparse4 - sparse1 - reply3"},
            {"drums": drums[5], "sub": rolling(last, "-*2"), "growl": f"- sparse1 - sparse2 - sparse1 {run} {end}", "vocal": "-*6 call3 -"},
        ]

    def _pads(self, chords: Sequence[Chord], kind: str = "pad") -> str:
        """Eight bars of chords that last equally long."""
        if len(chords) <= 4:
            return " ".join(f"{kind}_{chord.name}" for chord in chords)
        name = f"{kind}s_" + "_".join(chord.name for chord in chords)
        size = themes.PAGE * STEPS // len(chords)
        pads = [(i * size, f"pad_{chord.name}", size) for i, chord in enumerate(chords) if not i or chord != chords[i - 1]]
        pads = [(at, pad, (pads[i + 1][0] if i + 1 < len(pads) else themes.PAGE * STEPS) - at) for i, (at, pad, _) in enumerate(pads)]
        lines = {pads[0][1]: token_line(pads, themes.PAGE)}
        if kind == "chops":
            beats = [bar * STEPS + step for bar in range(themes.PAGE) for step in ((4, 12, 14) if bar % 2 == 0 else (4, 12))]
            lines[f"chop_{chords[0].name}"] = token_line([(at, f"chop_{chords[at // size].name}", 2) for at in beats], themes.PAGE)
        self.patterns["music"][name] = lines
        return name

    def _boom(self, chords: Sequence[Chord]) -> str:
        """A low boom on the key note under the first chord, where it fits."""
        return "boom -" if self.tonic.root in chords[0].tones() else "-"

    def _tune(self, page: int, fx: str) -> dict[str, str]:
        """The voice or the tune somebody brought along, one after the other, or a horn that calls."""
        if page < len(self.sung):
            return {"vocal": self.sung[page]}
        return {"lead": self.lead[(page - len(self.sung)) % len(self.lead)]} if self.lead else {"fx": fx}

    def _build(self, n: int) -> dict[str, Any]:
        roll = ("push push", "push push") if self.kind == "roller" else ("push climb", "climb climb")
        out = {
            "name": f"Build {n}", "bars": 8, "drums": f"pulse*2 push*2 {roll[1]} race -" if n == 2 else f"pulse*4 {roll[0]} race -", "music": "wall*7 -",
            "growl": f"-*3 open*4 tease{n}", "fx": "rise", "filter": {"music": {"high_pass": [120, 900]}, "growl": [250, 9000]},
            "level": {"music": [-5, -7], "drums": [-4, 0], "growl": [-8, -1]},
        }
        if "stutter" in self.patterns["vocal"]:
            out["vocal"] = "-*4 stutter launch"
            out["filter"]["vocal"], out["level"]["vocal"] = {"high_pass": [700, 100]}, [-7, 0]
        else:
            out["vocal"] = f"-*4 call{3 - n} -*2 launch"
            if self.lead:
                out["lead"] = "hook"
                out["filter"]["lead"], out["level"]["lead"] = [500, 9000], [-9, -1]
        return out

    def sections(self, form: str) -> list[dict[str, Any]]:
        out = self._sections(form)
        for section in out if self.beats > 1 else ():
            # A beat of several bars: every bar of a section plays its own.
            bars = enumerate(_cells(section.get("drums", "")))
            section["drums"] = " ".join(f"{name}{i % self.beats + 1}" if name in ("beat", "rolled") and i % self.beats else name for i, name in bars)
        for before, section in zip([{}, *out], out, strict=False):
            # The chords step back while the tune plays.
            if section.get("lead") in self.lead or section.get("vocal") in self.sung:
                level = section.get("level", {})
                pads = level.get("music", 0)
                section["level"] = {**level, "music": [db - 3 for db in pads] if isinstance(pads, list) else pads - 3}
            if section.get("vocal") == "sing" and "pickup" in self.patterns["vocal"] and before and "vocal" not in before:
                before["vocal"] = f"-*{before['bars'] - 1} pickup"
        for section in out:
            if "vocal" in section:
                # Without factory sounds nobody shouts, and a voice somebody brought along may have no shout either.
                cells = [cell if cell in self.patterns["vocal"] else "-" for cell in _cells(section["vocal"])]
                section["vocal"] = " ".join(cells)
                if set(cells) == {"-"}:
                    del section["vocal"]
        return out

    def _sections(self, form: str) -> list[dict[str, Any]]:
        if form == "drop":
            return self._drop(False)[:4]
        chords = "chops" if self.style.chops else "pad"
        theme, lift = self.theme, self.lift
        calling = {"name": "Intro 2", "bars": 8, "music": self._pads(theme[0]), "sub": self._boom(theme[0]), "drums": "land tick*3",
                   **self._tune(0, "horn - horn2 -")}
        coming = {"name": "Intro 3", "bars": 8, "music": self._pads(theme[-1], chords), "drums": f"beat*7 {self.fills.pop()}", **self._tune(1, "- horn - horn2 -*4"),
                  "filter": {"drums": {"high_pass": [900, 200]}}, "level": {"drums": [-9, -5]}}
        build = self._build(1)
        if form == "short":
            ending = {"name": "Outro", "bars": 8, "music": self._pads(theme[0] if self.lead or self.sung else [*theme[0][:3], self.tonic]),
                      "sub": self._boom(theme[0]), "drums": "land tick*5 -*2", "fx": "fall -*2 horn - horn2 -", "level": {"music": [-3, -8]}}
            if self.lead or self.sung:
                ending |= {**self._tune(0, ""), "fx": "fall", "level": {"music": [-3, -8], "vocal" if self.sung else "lead": [-2, -10]}}
            return [{**calling, "name": "Intro 1"}, {**coming, "name": "Intro 2"}, build, *self._drop(False)[:4], ending]
        return [
            {"name": "Intro 1", "bars": 8, "music": self._pads(theme[0]), "sub": self._boom(theme[0]), "drums": "-*4 tick*4", "filter": {"music": [700, 9000]}},
            calling, coming, build, *self._drop(False),
            {"name": "Break 1", "bars": 8, "music": self._pads(lift[0]), "sub": self._boom(lift[0]), "drums": "land -*7",
             "fx": f"fall -*2 {'siren' if self.style.chops else '-'} -*3", "filter": {"music": [600, 5000]}, "level": {"music": [-6, -2]}},
            {"name": "Break 2", "bars": 8, "music": self._pads(lift[0], chords), "sub": self._boom(lift[0]), "drums": "tick*4 hats*4",
             **self._tune(0, "horn - horn2 -")},
            {**coming, "name": "Break 3", "music": self._pads(lift[-1], chords), "drums": f"beat*7 {self.fills.pop()}"},
            self._build(2), *self._drop(True),
            {"name": "Ending", "bars": 4, "music": self._pads([self.tonic]), "drums": "land -*3", "fx": "fall -*2",
             **({"lead": "close -*2"} if "close" in self.patterns["lead"] else {}), "level": {"music": [-6, -18]}},
        ]


def beats(given: Mapping[str, Sequence[str]]) -> list[dict[str, str]]:
    """Every bar of a beat somebody brought along; what it has none of comes from the two-step."""
    kept = {name: grid for name, grid in _BEAT.items() if not any(other[:3] == name[:3] for other in given)}
    return [{**kept, **{name: grids[i] for name, grids in given.items()}} for i in range(max(map(len, given.values())))]


def mouths(parts: Sequence[Mapping[str, Any]], bar_s: float) -> tuple[band.Sounds, list[str]]:
    """Recorded noises as growls that copy them, and the one or two bars they play."""
    sounds: band.Sounds = {}
    bars: list[list[tuple[int, str, int]]] = [[], []]
    for i, part in enumerate(parts, 1):
        raw_step = part.get("step", 0)
        if isinstance(raw_step, bool) or not isinstance(raw_step, (int, float)) or not math.isfinite(raw_step):
            raise ValueError(f"theme.growl[{i - 1}].step must be a finite number, got {raw_step!r}")
        step = int(raw_step) % (2 * STEPS)
        raw_steps = part.get("steps")
        if raw_steps is not None:
            if isinstance(raw_steps, bool) or not isinstance(raw_steps, (int, float)) or not math.isfinite(raw_steps) or raw_steps < 1:
                raise ValueError(f"theme.growl[{i - 1}].steps must be a positive number, got {raw_steps!r}")
            steps = int(raw_steps)
        else:
            raw_len = part.get("length_s", 0.7)
            if isinstance(raw_len, bool) or not isinstance(raw_len, (int, float)) or not math.isfinite(raw_len) or raw_len <= 0:
                raise ValueError(f"theme.growl[{i - 1}].length_s must be a positive number, got {raw_len!r}")
            steps = max(2, round(float(raw_len) / bar_s * STEPS))
        like = {name: value for name, value in part.items() if name not in ("step", "steps")}
        sounds[f"mouth{i}"] = {"voice": "growl", "like": like, "bite_db": 14, "db": -2}
        bars[step // STEPS].append((step % STEPS, f"mouth{i}", min(steps, STEPS - step % STEPS)))
    return sounds, [token_line(sorted(bar)) for bar in bars if bar]


def sung(voice: themes.Voice, key: str, rng: random.Random) -> tuple[band.Sounds, dict[str, str]]:
    """A recorded voice as sounds and what they sing: the hook (`sing`, `sing2` and the `pickup` before it), its
    syllables as `call1`-`call3` and as a `stutter` that gets faster, and the `launch` that ends on the bar line."""
    sounds: band.Sounds = {}
    lines: dict[str, str] = {}

    def add(name: str, part: Mapping[str, Any], transpose: float, **more: Any) -> str:
        sounds[name] = {"sample": voice.file, "warp": part["warp"], "transpose": round(transpose, 2), "even": themes.EVEN, "low_cut": 120,
                        "bus": "vocal", "db": round(part.get("db", 0.0) + voice.db, 1), **more}
        return name

    tuned = {"tune": voice.tune, "scale": key} if voice.tune else {}
    hook = [(line["at"], add(f"line{i}", line, voice.semitones, **tuned), line["length"]) for i, line in enumerate(voice.lines, 1)]
    size = max(themes.PAGE, voice.bars) * STEPS
    every = max(4, voice.bars) * STEPS  # A short hook comes again, but not at once.
    events = sorted((start + at, name, length) for start in range(0, size, every) for at, name, length in hook)
    for name, start, bars in (("pickup", -STEPS, 1), *((f"sing{page or ''}", (page - 1 if page else 0) * themes.PAGE * STEPS, themes.PAGE)
                                                       for page in (0, *range(2, size // STEPS // themes.PAGE + 1)))):
        here = [(at - start, sound, length) for at, sound, length in events if start <= at < start + bars * STEPS]
        if here:
            lines[name] = token_line(here, bars)
    if voice.shout:
        length = min(STEPS, voice.shout["length"])
        lines["launch"] = token_line([(STEPS - length, add("launch", voice.shout, voice.semitones), length)])
    for i, chop in enumerate(voice.chops, 1):
        raw_midi = chop.get("midi")
        if isinstance(raw_midi, bool) or not isinstance(raw_midi, (int, float)) or not math.isfinite(raw_midi):
            raise ValueError(f"theme.voice.chops[{i - 1}] needs a numeric 'midi' pitch, got {raw_midi!r}")
        note = max(0, min(127, round(raw_midi + voice.semitones)))
        add(f"cut{i}", {**chop, "db": chop.get("db", 0.0) + 2.0}, note - raw_midi, note=note_name(note))  # A drop is loud.
    if voice.chops:
        letters = {letter: f"cut{i % len(voice.chops) + 1}" for i, letter in enumerate("xyz")}
        lines |= {f"call{i}": " ".join(letters.get(token, token) for token in line.split()) for i, line in enumerate(rng.sample(_CALLS, 3), 1)}
        warp = voice.chops[0]["warp"]
        if not isinstance(warp, Sequence) or len(warp) < 2 or any(not isinstance(pt, Sequence) or len(pt) != 2 for pt in (warp[0], warp[-1])):
            raise ValueError("theme.voice.chops[0].warp must have at least two [step, second] pairs")
        start_step, start = float(warp[0][0]), float(warp[0][1])
        end_step, end = float(warp[-1][0]), float(warp[-1][1])
        length = end_step - start_step
        for name, steps in (("stut", 2), ("snip", 1)):
            sounds[name] = {**sounds["cut1"], "warp": [[0, start], [steps, end]] if length <= steps else [[0, start], [steps, round(start + (end - start) * steps / length, 4)]]}
        lines["stutter"] = " | ".join(("cut1 . . . cut1 . . .", "cut1 . cut1 . cut1 . cut1 .", "stut . " * 4 + "snip " * 7 + "snip"))
    return sounds, lines


def _cells(sequence: str) -> list[str]:
    """`a*3 b` bar by bar."""
    return [name for token in sequence.split() for name, _, count in [token.partition("*")] for _ in range(int(count or 1))]


def _over(bar: Mapping[str, str], out: Mapping[str, int], more: Mapping[str, str]) -> dict[str, str]:
    """A bar of drums without what is `out` (name or start of it, from which step on), and with `more` where there is room."""
    lines = {name: _sixteen(grid) for name, grid in bar.items()}
    for start, step in out.items():
        lines |= {name: grid[:step] + "." * (STEPS - step) for name, grid in lines.items() if name.startswith(start)}
    for name, grid in more.items():
        lines[name] = "".join(new if new != "." and old == "." else old for old, new in zip(lines.get(name, "." * STEPS), grid, strict=True))
    return {name: grid for name, grid in lines.items() if grid.strip(".")}


def _sixteen(grid: str) -> str:
    """A drum grid with sixteen cells."""
    return "".join(cell + "." * (STEPS // len(grid) - 1) for cell in grid)


def idea(style: str = "jump_up", *, seed: int = 1, key: str | None = None, bpm: float = 174, form: str = "full", words: Sequence[str] | None = (),
         reroll: Mapping[str, int] | None = None, title: str | None = None, sounds: str = "auto",
         theme: Mapping[str, Any] | None = None, second: str | None = None) -> dict[str, Any]:
    """Write a whole track spec. The same arguments always give the same track.

    `reroll` gives single parts another seed: `{"growl": 4}` keeps everything but the growl.
    With `words` the bass talks instead of barking. `sounds` says whether it may use FL Studio's voices.
    `theme` is something to build it on (see `theme.py`); it brings its key, and `key` moves it to another one.
    `second` is one of `SECONDS`, how the second drop differs; without it the `form` stream decides.
    """
    for what, value, known in (("style", style, _STYLES), ("form", form, FORMS), ("sounds", sounds, SOUND_SETS)):
        if not isinstance(value, str) or value not in known:
            raise ValueError(f"{what} must be one of {', '.join(known)}, got {value!r}")
    if second is not None and (not isinstance(second, str) or second not in SECONDS):
        raise ValueError(f"second must be one of {', '.join(SECONDS)}, got {second!r}")
    if isinstance(seed, bool) or not isinstance(seed, int):
        raise ValueError(f"seed must be a whole number, got {seed!r}")
    bpm_value = _number(bpm, "bpm", 60.0, 240.0)
    if reroll is not None and not isinstance(reroll, Mapping):
        raise ValueError(f"reroll must be an object, got {type(reroll).__name__}")
    reroll = dict(reroll or {})
    if set(reroll) - set(PARTS):
        raise ValueError(f"reroll takes {', '.join(PARTS)}, got {sorted(set(reroll) - set(PARTS))[0]!r}")
    for part, value in reroll.items():
        if isinstance(value, bool) or not isinstance(value, int):
            raise ValueError(f"reroll.{part} must be a whole number, got {value!r}")
    if sounds == "auto":
        sounds = "factory" if library.has(band.samples()) else "synth"
    elif sounds == "factory" and not library.has(band.samples()):
        raise ValueError("sounds 'factory' needs the sample library of FL Studio 2024 or newer, and parts of it are missing here; "
                         "use sounds='synth'")
    if words is None:
        clean_words: list[str] = []
    elif isinstance(words, (str, bytes)) or not isinstance(words, Sequence):
        raise ValueError("words must be a list of growl words such as ['yo', 'wai']")
    else:
        clean_words = []
        for raw in words:
            if not isinstance(raw, str):
                raise ValueError(f"words must contain text, got {raw!r}")
            word = raw.strip().lower()
            if not word or len(word) > 24 or set(word) - _GROWL_LETTERS:
                raise ValueError(f"words must use only the letters a e i o u r w y (e.g. 'yo', 'wai', 'rao'), got {raw!r}")
            clean_words.append(word)
    brought = None
    if theme:
        theme = themes.moved(theme, key) if key and themes.key_name(key) != themes.read(theme).key else dict(theme)
        brought = themes.read(theme)
        key = brought.key
    key = key or "F minor"
    writer = _Writer(style, seed, reroll, key, bpm_value, clean_words, sounds == "factory", brought, second)
    return tidy({
        "title": title or f"{style.replace('_', ' ').title()} {seed}", "bpm": bpm, "key": key,
        "sounds": writer.sounds, "patterns": writer.patterns, "sections": writer.sections(form),
        "breath_ms": 50, "mix": {"drums": 3},
        "sends": {"music": {"reverb": -15, "delay": -14}, "fx": {"reverb": -12, "delay": -11}, "vocal": {"reverb": -12, "delay": -9}},
        "notes": {"style": style, "seed": seed, "form": form, "reroll": reroll, "words": clean_words, "sounds": sounds, "second": writer.second,
                  **({"theme": theme} if theme else {})},
    })
