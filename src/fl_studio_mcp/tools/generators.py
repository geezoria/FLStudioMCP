"""High-level compositional helpers: chord progressions, drum grooves, basslines, melodies, scales.

These are pure-Python (no bridge call) until the final emit, where they translate into
piano_roll / step sequencer operations via the bridge. Gives Claude a one-shot way to
drop in a full beat or progression without reasoning about MIDI numbers.
"""

from __future__ import annotations

import logging
import os
import random
import re
import tempfile
import time
from pathlib import Path
from typing import Annotated, Any, Literal

from pydantic import Field

from .. import path_guard
from ..bridge_client import RPCError, get_client
from ..file_bridge import stage_and_run
from ._meta import ToolRegistrar
from .piano_roll import _PRChannelDesc

log = logging.getLogger(__name__)

_GenChannelDesc = "0-based global Channel Rack index whose Piano Roll will receive the generated notes."
_GenPatternDesc = "Optional 1-based pattern index to select before writing; omit/None to write into the currently selected pattern."
_GenClearDesc = "If True (default), clear existing notes in the target Piano Roll before writing; set False to append."


def _guard_optional_path(
    raw: str | os.PathLike[str] | None,
    *,
    mode: Literal["read", "write"] = "read",
    purpose: str = "file",
) -> str | None:
    if raw is None or (isinstance(raw, str) and raw == ""):
        return None
    guarded = path_guard.guard_path(raw, mode=mode, purpose=purpose, allow_missing=True)
    return str(guarded)


def _ensure_pcm_wav(path: Path) -> Path:
    """Convert an IEEE-float WAV to 16-bit PCM in-place so stdlib `wave`, `mcp_ux`, and Session Console can inline it."""
    import array
    import os
    import sys
    import wave

    try:
        with wave.open(str(path), "rb") as wf:
            if wf.getcomptype() == "NONE" and wf.getsampwidth() in (1, 2, 3, 4):
                return path
    except (wave.Error, EOFError, OSError):
        log.debug("WAV %s is not standard PCM; converting to 16-bit PCM", path, exc_info=True)
    try:
        from ..kit_builder import _read_wav_frames

        left, right, rate = _read_wav_frames(path, max_sec=60.0)
        if not left:
            return path
        if left is right:
            pcm = array.array("h", (int(max(-32767, min(32767, round(v * 32767.0)))) for v in left))
            channels = 1
        else:
            pcm = array.array("h", [0] * (2 * len(left)))
            for i, (lv, rv) in enumerate(zip(left, right)):
                pcm[2 * i] = int(max(-32767, min(32767, round(lv * 32767.0))))
                pcm[2 * i + 1] = int(max(-32767, min(32767, round(rv * 32767.0))))
            channels = 2
        if sys.byteorder != "little":
            pcm.byteswap()
        tmp = path.with_name(f".{path.name}.pcm.tmp")
        with wave.open(str(tmp), "wb") as wf:
            wf.setnchannels(channels)
            wf.setsampwidth(2)
            wf.setframerate(int(rate))
            wf.writeframes(pcm.tobytes())
        os.replace(tmp, path)
    except Exception:
        log.debug("could not convert %s to 16-bit PCM WAV", path, exc_info=True)
    return path


def _emit_notes_to_piano_roll(notes_bars: list[dict], clear_first: bool = True,
                              channel: int | None = None,
                              pattern: int | None = None) -> dict:
    """Route notes (in bars) to the piano roll via the file bridge (no MIDI).

    When `channel` is given and the controller bridge is online, the target channel's
    piano roll is opened first so the notes land on it.
    """
    actions: list[dict] = []
    if clear_first:
        actions.append({"action": "clear"})
    notes = []
    for n in notes_bars:
        row: dict[str, Any] = {
            "midi": int(n["midi"]),
            "time_bars": float(n.get("time", n.get("time_bars", 0))),
            "duration_bars": float(n.get("duration", n.get("duration_bars", 1.0))),
            "velocity": float(n.get("velocity", 0.8)),
        }
        for opt in ("slide", "porta", "color", "pan", "muted", "release", "fcut", "fres", "pitchofs"):
            if opt in n and n[opt] is not None:
                row[opt] = n[opt]
        notes.append(row)
    actions.append({"action": "add_notes", "notes": notes})
    return stage_and_run(actions, channel=channel, pattern=pattern,
                         require_target=channel is not None or pattern is not None)

# ---------- music theory primitives ------------------------------------------

NOTE_NAMES = ["C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"]

SCALES: dict[str, list[int]] = {
    "major":          [0, 2, 4, 5, 7, 9, 11],
    "minor":          [0, 2, 3, 5, 7, 8, 10],
    "harmonic_minor": [0, 2, 3, 5, 7, 8, 11],
    "melodic_minor":  [0, 2, 3, 5, 7, 9, 11],
    "dorian":         [0, 2, 3, 5, 7, 9, 10],
    "phrygian":       [0, 1, 3, 5, 7, 8, 10],
    "lydian":         [0, 2, 4, 6, 7, 9, 11],
    "mixolydian":     [0, 2, 4, 5, 7, 9, 10],
    "locrian":        [0, 1, 3, 5, 6, 8, 10],
    "pentatonic":     [0, 2, 4, 7, 9],
    "minor_pent":     [0, 3, 5, 7, 10],
    "blues":          [0, 3, 5, 6, 7, 10],
    "chromatic":      list(range(12)),
}

# chord quality -> semitone intervals from root
CHORDS: dict[str, list[int]] = {
    "maj":   [0, 4, 7],
    "min":   [0, 3, 7],
    "dim":   [0, 3, 6],
    "aug":   [0, 4, 8],
    "sus2":  [0, 2, 7],
    "sus4":  [0, 5, 7],
    "maj7":  [0, 4, 7, 11],
    "min7":  [0, 3, 7, 10],
    "7":     [0, 4, 7, 10],
    "min9":  [0, 3, 7, 10, 14],
    "maj9":  [0, 4, 7, 11, 14],
    "add9":  [0, 4, 7, 14],
    "6":     [0, 4, 7, 9],
    "min6":  [0, 3, 7, 9],
}

# Roman-numeral progressions in a diatonic scale (0-indexed scale-degree + chord quality)
COMMON_PROGRESSIONS: dict[str, list[tuple[int, str]]] = {
    "I-V-vi-IV":       [(0, "maj"), (4, "maj"), (5, "min"), (3, "maj")],
    "vi-IV-I-V":       [(5, "min"), (3, "maj"), (0, "maj"), (4, "maj")],
    "ii-V-I":          [(1, "min7"), (4, "7"),  (0, "maj7")],
    "I-vi-IV-V":       [(0, "maj"), (5, "min"), (3, "maj"), (4, "maj")],
    "I-IV-V":          [(0, "maj"), (3, "maj"), (4, "maj")],
    "i-VI-III-VII":    [(0, "min"), (5, "maj"), (2, "maj"), (6, "maj")],
    "i-iv-v":          [(0, "min"), (3, "min"), (4, "min")],
    "i-VII-VI-V":      [(0, "min"), (6, "maj"), (5, "maj"), (4, "maj")],
    "12-bar-blues":    [(0, "7")] * 4 + [(3, "7")] * 2 + [(0, "7")] * 2 + [(4, "7"), (3, "7"), (0, "7"), (4, "7")],
}


def _parse_root(root: str) -> int:
    """Convert 'C4' or 'F#3' to MIDI number."""
    root = root.strip()
    if len(root) >= 2 and root[1] == "#":
        name, octave = root[:2], root[2:]
    elif len(root) >= 2 and root[1] == "b":
        name, octave = root[:2].replace("Db", "C#").replace("Eb", "D#").replace("Gb", "F#").replace("Ab", "G#").replace("Bb", "A#"), root[2:]
    else:
        name, octave = root[:1], root[1:]
    if name not in NOTE_NAMES:
        raise ValueError(f"bad root note: {root}")
    return NOTE_NAMES.index(name) + 12 * (int(octave) + 1)


def _chord_midi(root_midi: int, quality: str, inversion: int = 0) -> list[int]:
    iv = CHORDS[quality][:]
    for _ in range(inversion):
        iv.append(iv.pop(0) + 12)
    return [root_midi + x for x in iv]


# ---------- drum grooves (GM MIDI drum map, 9-channel-agnostic values) -------

# Standard FL Studio drum kit channel positions (0-based). Users can remap.
KICK, SNARE, CLHAT, OPHAT, CLAP, TOM, RIDE = 0, 1, 2, 3, 4, 5, 6

DRUM_PATTERNS: dict[str, dict[int, list[int]]] = {
    # 16-step grids
    "four_on_floor": {
        KICK:  [1,0,0,0, 1,0,0,0, 1,0,0,0, 1,0,0,0],
        SNARE: [0,0,0,0, 1,0,0,0, 0,0,0,0, 1,0,0,0],
        CLHAT: [0,0,1,0, 0,0,1,0, 0,0,1,0, 0,0,1,0],
    },
    "boom_bap": {
        KICK:  [1,0,0,0, 0,0,1,0, 0,0,1,0, 0,0,0,0],
        SNARE: [0,0,0,0, 1,0,0,0, 0,0,0,0, 1,0,0,0],
        CLHAT: [1,0,1,0, 1,0,1,0, 1,0,1,0, 1,0,1,0],
    },
    "trap": {
        KICK:  [1,0,0,0, 0,0,1,0, 0,0,0,0, 0,1,0,0],
        SNARE: [0,0,0,0, 1,0,0,0, 0,0,0,0, 1,0,0,0],
        CLHAT: [1,1,0,1, 1,0,1,1, 1,1,0,1, 1,1,1,1],
    },
    "drum_and_bass": {
        KICK:  [1,0,0,0, 0,0,0,0, 0,0,1,0, 0,0,0,0],
        SNARE: [0,0,0,0, 1,0,0,0, 0,0,0,0, 1,0,0,0],
        CLHAT: [1,0,1,0, 1,0,1,0, 1,0,1,0, 1,0,1,0],
    },
    "reggaeton": {
        KICK:  [1,0,0,0, 0,0,1,0, 1,0,0,0, 0,0,1,0],
        SNARE: [0,0,0,0, 1,0,0,0, 0,0,1,0, 1,0,0,0],
        CLHAT: [0,0,1,0, 0,0,1,0, 0,0,1,0, 0,0,1,0],
    },
    "house": {
        KICK:  [1,0,0,0, 1,0,0,0, 1,0,0,0, 1,0,0,0],
        SNARE: [0,0,0,0, 1,0,0,0, 0,0,0,0, 1,0,0,0],
        CLHAT: [0,0,1,0, 0,0,1,0, 0,0,1,0, 0,0,1,0],
        OPHAT: [0,0,0,0, 0,0,0,1, 0,0,0,0, 0,0,0,1],
    },
    "amen_break": {
        KICK:  [1,0,0,0, 0,0,1,0, 0,0,1,0, 0,0,0,0],
        SNARE: [0,0,0,0, 1,0,0,1, 0,1,0,0, 1,0,0,0],
        CLHAT: [1,0,1,0, 1,0,1,0, 1,0,1,0, 1,0,1,0],
        RIDE:  [0,0,0,1, 0,0,0,0, 0,0,0,1, 0,0,0,0],
    },
    "rock": {
        KICK:  [1,0,0,0, 0,0,0,0, 1,0,0,0, 0,0,0,0],
        SNARE: [0,0,0,0, 1,0,0,0, 0,0,0,0, 1,0,0,0],
        CLHAT: [1,0,1,0, 1,0,1,0, 1,0,1,0, 1,0,1,0],
    },
}


# ---------- registration -----------------------------------------------------

def register(tools: ToolRegistrar) -> None:
    @tools.read("List Scales")
    def gen_list_scales() -> dict[str, Any]:
        """List all built-in musical scale names supported by the generator and voice scale-snap tools.

        Call before `gen_scale_notes`, `gen_emit_melody`, `gen_emit_chord_progression`, or
        `voice_to_piano_roll` when you need a valid `scale` string. Pure Python; runs locally
        without connecting to FL Studio.
        """
        return {"scales": list(SCALES.keys())}

    @tools.read("List Chord Qualities")
    def gen_list_chord_qualities() -> dict[str, Any]:
        """List all supported chord quality names (e.g. `maj`, `min`, `maj7`, `min9`, `sus4`).

        Call before `gen_chord_notes` or `gen_emit_arpeggio` to pick a valid `quality`.
        Pure Python; runs locally without connecting to FL Studio.
        """
        return {"qualities": list(CHORDS.keys())}

    @tools.read("List Chord Progressions")
    def gen_list_progressions() -> dict[str, Any]:
        """List all built-in Roman-numeral chord progression templates (e.g. `I-V-vi-IV`, `ii-V-I`).

        Call before `gen_emit_chord_progression` or `gen_emit_bassline` to choose a valid
        `progression` key. Pure Python; runs locally without connecting to FL Studio.
        """
        return {"progressions": list(COMMON_PROGRESSIONS.keys())}

    @tools.read("List Drum Patterns")
    def gen_list_drum_patterns() -> dict[str, Any]:
        """List all built-in 16-step genre drum pattern style names (`trap`, `house`, `boom_bap`, etc.).

        Pass a returned style name to `gen_emit_drum_pattern_step_seq` (for Channel Rack
        step-sequencer grids) or `gen_emit_drum_pattern_notes` (for Piano Roll drum kits);
        call `gen_list_dnb_styles` instead for specialized 2-bar Drum & Bass breakbeats.
        """
        return {"patterns": list(DRUM_PATTERNS.keys())}

    @tools.read("Preview Chord Notes")
    def gen_chord_notes(
        root: Annotated[
            str,
            Field(description="Root pitch with octave using sharps or flats (e.g. 'C4', 'F#3', 'Bb4'; C4 = MIDI 60)."),
        ] = "C4",
        quality: Annotated[
            str,
            Field(description="Chord quality from `gen_list_chord_qualities` (e.g. 'maj', 'min', 'min7', 'maj9', 'sus2')."),
        ] = "maj",
        inversion: Annotated[
            int,
            Field(description="Chord inversion count (0 = root position, 1 = first inversion, 2 = second inversion)."),
        ] = 0,
    ) -> dict[str, Any]:
        """Compute MIDI note numbers for a single chord voicing without modifying FL Studio.

        Use to build custom voice-leading before calling `piano_roll_add_chord` or
        `piano_roll_add_notes`; use `gen_emit_chord_progression` to write a full progression
        directly. Pure Python; raises on invalid `root` or unknown `quality`.
        """
        root_midi = _parse_root(root)
        return {"notes": _chord_midi(root_midi, quality, inversion)}

    @tools.read("Preview Scale Notes")
    def gen_scale_notes(
        root: Annotated[
            str,
            Field(description="Starting root pitch with octave (e.g. 'A3', 'C4', 'F#4')."),
        ] = "C4",
        scale: Annotated[
            str,
            Field(description="Scale name from `gen_list_scales` (e.g. 'minor', 'major', 'dorian', 'minor_pent')."),
        ] = "minor",
        octaves: Annotated[
            int,
            Field(description="Number of ascending octaves to generate (>= 1; includes the closing octave root)."),
        ] = 1,
    ) -> dict[str, Any]:
        """Compute ascending MIDI note numbers for a named musical scale without modifying FL Studio.

        Use to inspect in-key pitches before composing custom note lists with
        `piano_roll_add_notes`; use `gen_emit_melody` to generate and write a melody
        directly. Pure Python; raises on invalid `root` or unknown `scale`.
        """
        root_midi = _parse_root(root)
        iv = SCALES[scale]
        notes: list[int] = []
        for o in range(octaves):
            for s in iv:
                notes.append(root_midi + s + 12 * o)
        notes.append(root_midi + 12 * octaves)
        return {"notes": notes}

    @tools.write("Write Chord Progression", destructive=True)
    def gen_emit_chord_progression(
        channel: Annotated[int, Field(description=_GenChannelDesc)],
        progression: Annotated[
            str,
            Field(description="Roman-numeral progression template from `gen_list_progressions` (e.g. 'I-V-vi-IV', 'i-VII-VI-V', 'ii-V-I')."),
        ] = "I-V-vi-IV",
        root: Annotated[
            str,
            Field(description="Key root pitch with octave (e.g. 'C4', 'A3', 'F#4')."),
        ] = "C4",
        scale: Annotated[
            str,
            Field(description="Scale name from `gen_list_scales` matching the progression (e.g. 'major' or 'minor')."),
        ] = "major",
        chord_length_bars: Annotated[
            float,
            Field(description="Duration of each chord in project bars (default 1.0 = one bar per chord)."),
        ] = 1.0,
        octave_shift: Annotated[
            int,
            Field(description="Optional whole-octave transpose applied to all chords (e.g. -1 or +1; default 0)."),
        ] = 0,
        pattern: Annotated[int | None, Field(description=_GenPatternDesc)] = None,
        clear_first: Annotated[bool, Field(description=_GenClearDesc)] = True,
    ) -> dict[str, Any]:
        """Generate a preset Roman-numeral chord progression and write it into a channel's Piano Roll.

        Use for quick diatonic progressions; use `piano_roll_add_notes` (with
        `gen_chord_notes`) for custom voicings, inversions, or non-diatonic harmony, and
        pair with `gen_emit_bassline` using the same `progression`/`root`/`scale`. Defaults
        to `clear_first=True` (replaces existing notes on `channel`); verify via `piano_roll_read`.
        """
        if progression not in COMMON_PROGRESSIONS:
            raise ValueError(f"unknown progression: {progression}; see gen_list_progressions")
        if scale not in SCALES:
            raise ValueError(f"unknown scale: {scale}")
        scale_deg = SCALES[scale]
        root_midi = _parse_root(root) + 12 * octave_shift

        notes: list[dict] = []
        t = 0.0
        for degree, quality in COMMON_PROGRESSIONS[progression]:
            degree_offset = scale_deg[degree % len(scale_deg)] + 12 * (degree // len(scale_deg))
            chord_root = root_midi + degree_offset
            for n in _chord_midi(chord_root, quality):
                notes.append({"midi": n, "time": t, "duration": chord_length_bars, "velocity": 0.78})
            t += chord_length_bars

        return _emit_notes_to_piano_roll(notes, clear_first=clear_first,
                                         channel=channel, pattern=pattern)

    @tools.write("Write Scale Melody", destructive=True)
    def gen_emit_melody(
        channel: Annotated[int, Field(description=_GenChannelDesc)],
        root: Annotated[
            str,
            Field(description="Scale root pitch with octave (e.g. 'A4', 'C4')."),
        ] = "C4",
        scale: Annotated[
            str,
            Field(description="Scale name from `gen_list_scales` (e.g. 'minor', 'minor_pent', 'dorian')."),
        ] = "minor",
        length_bars: Annotated[
            float,
            Field(description="Total melody length in project bars (default 4.0)."),
        ] = 4.0,
        note_duration_bars: Annotated[
            float,
            Field(description="Nominal rhythmic step / note spacing in project bars (e.g. 0.125 = 8th notes, 0.25 = quarter notes)."),
        ] = 0.25,
        octave_range: Annotated[
            int,
            Field(description="Number of octaves above `root` to draw melody notes from (default 2)."),
        ] = 2,
        seed: Annotated[
            int | None,
            Field(description="Optional integer random seed for reproducible melodic phrases; omit for a fresh variation each call."),
        ] = None,
        pattern: Annotated[int | None, Field(description=_GenPatternDesc)] = None,
        clear_first: Annotated[bool, Field(description=_GenClearDesc)] = True,
    ) -> dict[str, Any]:
        """Generate a stepwise in-key melody and write it into a channel's Piano Roll.

        Use to sketch an instant scale-locked melody idea (supply `seed` to reproduce);
        use `piano_roll_add_notes` for exact hand-crafted melodies, `voice_to_piano_roll`
        for hummed melodies, or `audio_melody_to_piano_roll` for melodies extracted from
        audio files. Defaults to `clear_first=True`; verify with `piano_roll_read`.
        """
        if scale not in SCALES:
            raise ValueError(f"unknown scale: {scale}")
        rnd = random.Random(seed)
        root_midi = _parse_root(root)
        scale_deg = SCALES[scale]
        pool = [root_midi + s + 12 * o for o in range(octave_range) for s in scale_deg]
        total_notes = max(1, int(length_bars / note_duration_bars))
        notes: list[dict] = []
        prev = rnd.choice(pool)
        for i in range(total_notes):
            # bias toward small steps
            candidates = sorted(pool, key=lambda p: abs(p - prev))[: max(5, len(pool) // 3)]
            prev = rnd.choice(candidates)
            notes.append({
                "midi": prev,
                "time": i * note_duration_bars,
                "duration": note_duration_bars * rnd.choice([0.8, 1.0, 1.0, 1.2]),
                "velocity": round(rnd.uniform(0.55, 0.95), 2),
            })
        return _emit_notes_to_piano_roll(notes, clear_first=clear_first,
                                         channel=channel, pattern=pattern)

    @tools.write("Write Bassline", destructive=True)
    def gen_emit_bassline(
        channel: Annotated[int, Field(description=_GenChannelDesc)],
        progression: Annotated[
            str,
            Field(description="Roman-numeral progression from `gen_list_progressions` whose roots the bass follows (e.g. 'i-VII-VI-V')."),
        ] = "i-VII-VI-V",
        root: Annotated[
            str,
            Field(description="Low-register root pitch with octave (e.g. 'C2', 'A1', 'F2')."),
        ] = "C2",
        scale: Annotated[
            str,
            Field(description="Scale name from `gen_list_scales` matching the harmonic progression (e.g. 'minor', 'major')."),
        ] = "minor",
        bar_length: Annotated[
            float,
            Field(description="Duration spent on each chord degree in project bars (default 1.0; match `chord_length_bars` used in `gen_emit_chord_progression`)."),
        ] = 1.0,
        pattern_style: Annotated[
            Literal["root", "octaves", "walking", "eighths"],
            Field(description="Bass rhythm style: 'root' (sustained roots), 'octaves' (half-bar root/octave pump), 'walking' (quarter-note passing run), or 'eighths' (driving 8th notes)."),
        ] = "octaves",
        pattern: Annotated[int | None, Field(description=_GenPatternDesc)] = None,
        clear_first: Annotated[bool, Field(description=_GenClearDesc)] = True,
    ) -> dict[str, Any]:
        """Generate a bassline following a progression's roots and write it into a channel's Piano Roll.

        Pair with `gen_emit_chord_progression` using matching `progression`, `scale`, and
        `bar_length`; use `piano_roll_add_notes` for custom 808 glides (`slide=True`) or
        syncopated bass rhythms. Defaults to `clear_first=True`; verify with `piano_roll_read`.
        """
        if progression not in COMMON_PROGRESSIONS:
            raise ValueError(f"unknown progression: {progression}")
        scale_deg = SCALES[scale]
        root_midi = _parse_root(root)
        notes: list[dict] = []
        t = 0.0
        for degree, _ in COMMON_PROGRESSIONS[progression]:
            degree_offset = scale_deg[degree % len(scale_deg)] + 12 * (degree // len(scale_deg))
            r = root_midi + degree_offset
            if pattern_style == "root":
                notes.append({"midi": r, "time": t, "duration": bar_length, "velocity": 0.85})
            elif pattern_style == "octaves":
                for i in range(2):
                    notes.append({"midi": r + (12 if i else 0), "time": t + i * bar_length / 2,
                                  "duration": bar_length / 2, "velocity": 0.8})
            elif pattern_style == "walking":
                for i, s in enumerate([0, 2, 4, 5]):
                    notes.append({"midi": r + s, "time": t + i * bar_length / 4,
                                  "duration": bar_length / 4, "velocity": 0.78})
            elif pattern_style == "eighths":
                for i in range(8):
                    notes.append({"midi": r, "time": t + i * bar_length / 8,
                                  "duration": bar_length / 8, "velocity": 0.72 + 0.2 * (i % 2)})
            t += bar_length
        return _emit_notes_to_piano_roll(notes, clear_first=clear_first,
                                         channel=channel, pattern=pattern)

    @tools.write("Write Drum Notes to Piano Roll", destructive=True)
    def gen_emit_drum_pattern_notes(
        style: Annotated[
            str,
            Field(description="16-step genre drum pattern from `gen_list_drum_patterns` (e.g. 'boom_bap', 'trap', 'house', 'four_on_floor', 'reggaeton', 'rock')."),
        ] = "boom_bap",
        midi_map: Annotated[
            dict[str, int] | None,
            Field(description="Optional drum-voice-to-MIDI-note overrides for keys {'kick','snare','clhat','ophat','clap','tom','ride'}; defaults to GM drum map (kick=36, snare=38, clhat=42, ophat=46, clap=39, tom=45, ride=51)."),
        ] = None,
        step_bars: Annotated[
            float,
            Field(description="Duration of each step in project bars (use 0.0625 for standard 16th-note 1-bar grooves in 4/4; default 0.25 spaces steps by quarter notes)."),
        ] = 0.25,
        repeats: Annotated[
            int,
            Field(description="Number of times to repeat the 16-step groove (>= 1, default 1)."),
        ] = 1,
        clear_first: Annotated[bool, Field(description=_GenClearDesc)] = True,
        channel: Annotated[int | None, Field(description=_PRChannelDesc)] = None,
        pattern: Annotated[int | None, Field(description=_GenPatternDesc)] = None,
    ) -> dict[str, Any]:
        """Write a 16-step drum groove as individual MIDI notes into a single-channel Piano Roll.

        Use this for single-channel multi-pad drum instruments (such as FPC—inspect pads
        with `plugin_fpc_pads` first—or when the MIDI bridge is offline). Prefer
        `gen_emit_drum_pattern_step_seq` when driving separate Kick/Snare/Hat Channel Rack
        samplers via the step sequencer, or `gen_emit_dnb_groove` for 2-bar 32-step Drum &
        Bass breakbeats. Pass the channel and pattern to select the destination, or use the
        currently open Piano Roll.
        """
        if style not in DRUM_PATTERNS:
            raise ValueError(f"unknown drum style: {style}; see gen_list_drum_patterns")
        default_map = {"kick": 36, "snare": 38, "clhat": 42, "ophat": 46,
                       "clap": 39, "tom": 45, "ride": 51}
        mm = {**default_map, **(midi_map or {})}
        sym = {"kick": KICK, "snare": SNARE, "clhat": CLHAT,
               "ophat": OPHAT, "clap": CLAP, "tom": TOM, "ride": RIDE}
        notes: list[dict] = []
        rep = max(1, int(repeats))
        for drum, pos_code in sym.items():
            hits = DRUM_PATTERNS[style].get(pos_code)
            if not hits:
                continue
            midi_num = mm.get(drum)
            if midi_num is None:
                continue
            for r in range(rep):
                for step_idx, bit in enumerate(hits):
                    if not bit:
                        continue
                    t_bars = (r * len(hits) + step_idx) * step_bars
                    notes.append({
                        "midi": midi_num,
                        "time": t_bars,
                        "duration": step_bars * 0.95,
                        "velocity": 0.9 if drum == "kick" else 0.78,
                    })
        return _emit_notes_to_piano_roll(notes, clear_first=clear_first, channel=channel, pattern=pattern)

    @tools.write("Write Drum Steps to Sequencer", destructive=True, idempotent=True)
    def gen_emit_drum_pattern_step_seq(
        channel_map: Annotated[
            dict[str, int],
            Field(description="Mapping of drum voice names from {'kick','snare','clhat','ophat','clap','tom','ride'} to 0-based global Channel Rack indices (resolve indices via `channel_all`)."),
        ],
        style: Annotated[
            str,
            Field(description="16-step genre drum pattern from `gen_list_drum_patterns` (e.g. 'trap', 'boom_bap', 'house', 'four_on_floor', 'reggaeton', 'rock')."),
        ] = "boom_bap",
        repeats: Annotated[
            int,
            Field(description="Number of 16-step (1-bar in 4/4) repetitions to write (>= 1, e.g. 4 for a 4-bar beat)."),
        ] = 1,
        pattern: Annotated[
            int | None,
            Field(description="Optional 1-based pattern index to write into; omit/None to write into the currently selected pattern."),
        ] = None,
    ) -> dict[str, Any]:
        """Write a 16-step genre drum groove into FL Studio's Channel Rack step sequencer across multiple drum channels.

        Preferred drum writer whenever the MIDI bridge is online and each drum voice has
        its own Channel Rack sampler (e.g. 808 Kick, Clap, HiHat, Snare); follow up with
        `channel_set_step_param` to add hi-hat rolls (`repeat`) or velocity accents. Use
        `gen_emit_drum_pattern_notes` instead for single-channel Piano Roll drum kits (FPC)
        or offline bridge fallback, and `gen_emit_dnb_groove` for 2-bar DnB breakbeats.
        """
        if style not in DRUM_PATTERNS:
            raise ValueError(f"unknown drum style: {style}; see gen_list_drum_patterns")
        sym = {"kick": KICK, "snare": SNARE, "clhat": CLHAT,
               "ophat": OPHAT, "clap": CLAP, "tom": TOM, "ride": RIDE}
        try:
            bridge = get_client()
            placed = 0
            for drum_name, channel in channel_map.items():
                dk = drum_name.lower()
                if dk not in sym:
                    continue
                hits = DRUM_PATTERNS[style].get(sym[dk])
                if not hits:
                    continue
                seq = hits * max(1, repeats)
                bridge.call("channels.setStepSequence", index=channel, steps=seq, pattern=pattern)
                placed += sum(seq)
            return {"placed_hits": placed, "style": style, "repeats": repeats, "via": "midi_bridge"}
        except RPCError as e:
            return {"ok": False, "error": str(e),
                    "hint": "MIDI bridge unavailable. Use gen_emit_drum_pattern_notes instead "
                            "(writes individual notes into the piano roll; no MIDI required)."}

    @tools.write("Write Chord Arpeggio", destructive=True)
    def gen_emit_arpeggio(
        channel: Annotated[int, Field(description=_GenChannelDesc)],
        root: Annotated[
            str,
            Field(description="Chord root pitch with octave (e.g. 'C4', 'A3', 'F#4')."),
        ] = "C4",
        quality: Annotated[
            str,
            Field(description="Chord quality from `gen_list_chord_qualities` (e.g. 'min', 'maj7', 'min9', 'sus2')."),
        ] = "min",
        direction: Annotated[
            Literal["up", "down", "updown", "random"],
            Field(description="Arpeggio note order: 'up', 'down', 'updown' (bounce), or 'random'."),
        ] = "up",
        step_bars: Annotated[
            float,
            Field(description="Spacing and duration of each arpeggio note in project bars (e.g. 0.0625 = 16th notes, 0.125 = 8th notes, 0.25 = quarter notes)."),
        ] = 0.25,
        length_bars: Annotated[
            float,
            Field(description="Total duration of the generated arpeggio phrase in project bars (default 4.0)."),
        ] = 4.0,
        velocity: Annotated[
            float,
            Field(description="Normalized velocity from 0.0 to 1.0 applied to every generated note (default 0.8)."),
        ] = 0.8,
        octaves: Annotated[
            int,
            Field(description="Number of ascending octaves to span across the chord tones (>= 1, default 1)."),
        ] = 1,
        pattern: Annotated[int | None, Field(description=_GenPatternDesc)] = None,
        clear_first: Annotated[bool, Field(description=_GenClearDesc)] = True,
    ) -> dict[str, Any]:
        """Generate a multi-octave arpeggio from a named root and chord quality and write it into a Piano Roll.

        Use when specifying a chord by music-theory name (`root`, `quality`, `octaves`);
        use `piano_roll_add_arpeggio` instead when you want to arpeggiate an arbitrary list
        of explicit MIDI note numbers without clearing existing notes. Defaults to
        `clear_first=True`; verify with `piano_roll_read`.
        """
        root_midi = _parse_root(root)
        chord = _chord_midi(root_midi, quality)
        notes_pool = []
        for o in range(octaves):
            for n in chord:
                notes_pool.append(n + 12 * o)
        if direction == "down":
            notes_pool.reverse()
        elif direction == "updown":
            notes_pool = notes_pool + notes_pool[-2:0:-1]
        elif direction == "random":
            random.shuffle(notes_pool)

        total_notes = max(1, int(length_bars / step_bars))
        notes: list[dict] = []
        for i in range(total_notes):
            notes.append({
                "midi": notes_pool[i % len(notes_pool)],
                "time": i * step_bars,
                "duration": step_bars,
                "velocity": velocity,
            })

        return _emit_notes_to_piano_roll(notes, clear_first=clear_first,
                                         channel=channel, pattern=pattern)

    @tools.read("Analyze Musical Context of Notes")
    def gen_analyze_musical_context(
        channel: Annotated[
            int | None,
            Field(description="Optional 0-based Channel Rack index to read live notes from FL Studio's Piano Roll when `notes` is omitted."),
        ] = None,
        pattern: Annotated[
            int | None,
            Field(description="Optional 1-based pattern index to read from when using live `channel`."),
        ] = None,
        notes: Annotated[
            list[dict[str, Any]] | None,
            Field(description="Optional explicit list of note objects (`midi`, `time_bars`, `duration_bars`, `velocity`) to analyze offline without calling FL Studio."),
        ] = None,
        bars: Annotated[
            int | None,
            Field(description="Optional explicit bar count to analyze (defaults to rounding up the last note's end bar)."),
        ] = None,
    ) -> dict[str, Any]:
        """Infer key/scale, bar-by-bar chord progression, melodic call-and-response gaps, and 16-slot micro-timing groove from Piano Roll notes.

        Reads either an explicit `notes` list offline or a live FL Studio channel's Piano Roll
        (`channel` / `pattern`). Use before `gen_compose_companion` or `gen_transfer_groove` so
        new musical parts harmonize and lock rhythmically with what already exists in the project.
        """
        from ..compose_context import analyze_musical_context

        src_notes = notes
        if src_notes is None:
            res = stage_and_run(
                [{"action": "export_only"}],
                channel=channel,
                pattern=pattern,
                require_target=channel is not None or pattern is not None,
            )
            if not res.get("ok"):
                return res
            src_notes = (res.get("state") or {}).get("notes") or []
        return analyze_musical_context(src_notes, bars=bars)

    @tools.write("Compose Project-Aware Companion Part", destructive=True)
    def gen_compose_companion(
        role: Annotated[
            Literal["bass_locked", "countermelody", "harmony_pad", "drum_variation"],
            Field(description="Musical companion part to generate: `'bass_locked'` (808/bass locked to kick + chords with FL native slides), `'countermelody'` (call-and-response in melodic gaps), `'harmony_pad'` (minimal voice-leading chords), or `'drum_variation'` (bar 4/8 fills, ghost snares, hi-hat rolls)."),
        ],
        target_channel: Annotated[
            int | None,
            Field(description="0-based destination Channel Rack index to write the generated companion notes into when `dry_run=False`."),
        ] = None,
        source_channel: Annotated[
            int | None,
            Field(description="Optional 0-based Channel Rack index to read harmonic/melodic context from FL's Piano Roll (when `source_notes` is omitted)."),
        ] = None,
        kick_channel: Annotated[
            int | None,
            Field(description="Optional 0-based Channel Rack index of a Kick/Drum track to lock `'bass_locked'` onsets against (or provide `kick_notes` offline)."),
        ] = None,
        source_notes: Annotated[
            list[dict[str, Any]] | None,
            Field(description="Optional explicit source chord/melody/drum note list to compose against offline without reading FL Studio."),
        ] = None,
        kick_notes: Annotated[
            list[dict[str, Any]] | None,
            Field(description="Optional explicit kick/drum note list for `'bass_locked'` rhythm locking."),
        ] = None,
        bars: Annotated[
            int | None,
            Field(description="Target length in project bars (defaults to source phrase length, or 4/8 for drum variations)."),
        ] = None,
        include_slides: Annotated[
            bool,
            Field(description="For `'bass_locked'`, insert FL Studio native `slide=True` pitch glides before bar transitions (default True)."),
        ] = True,
        density: Annotated[
            float,
            Field(description="Note density for `'countermelody'` between 0.1 and 1.0 (default 0.65)."),
        ] = 0.65,
        seed: Annotated[
            int,
            Field(description="Deterministic random seed for reproducible variations (default 42)."),
        ] = 42,
        pattern: Annotated[int | None, Field(description=_GenPatternDesc)] = None,
        clear_first: Annotated[bool, Field(description=_GenClearDesc)] = True,
        dry_run: Annotated[
            bool,
            Field(description="If True (default), return the analyzed musical context and generated notes without editing FL Studio; set False to emit into `target_channel`."),
        ] = True,
    ) -> dict[str, Any]:
        """Generate a harmony- and groove-aware companion part (`bass_locked`, `countermelody`, `harmony_pad`, `drum_variation`) matched to existing project notes.

        Reads existing notes from `source_channel` (and optional `kick_channel`) or offline
        `source_notes`, infers key, bar-by-bar chords, melodic gaps, and groove, then composes a
        tailored companion part. Preview with `dry_run=True` first; set `dry_run=False` with
        `target_channel` to write directly into FL Studio's Piano Roll (including native FL slides).
        """
        from ..compose_context import analyze_musical_context, compose_companion

        src = source_notes
        if src is None:
            res = stage_and_run(
                [{"action": "export_only"}],
                channel=source_channel,
                pattern=pattern,
                require_target=source_channel is not None or pattern is not None,
            )
            if not res.get("ok"):
                return res
            src = (res.get("state") or {}).get("notes") or []

        kicks = kick_notes
        if kicks is None and kick_channel is not None:
            kres = stage_and_run([{"action": "export_only"}], channel=kick_channel, pattern=pattern, require_target=True)
            if not kres.get("ok"):
                return kres
            kicks = (kres.get("state") or {}).get("notes") or []

        ctx = analyze_musical_context(src, bars=bars)
        built = compose_companion(
            ctx,
            role=role,
            kick_notes=kicks,
            drum_notes=src if role == "drum_variation" else None,
            bars=bars,
            include_slides=include_slides,
            density=density,
            seed=seed,
        )
        if dry_run:
            return {**built, "dry_run": True, "context": {"key": ctx["key"], "progression": ctx["progression_summary"]}}

        emit = _emit_notes_to_piano_roll(
            built["notes"],
            clear_first=clear_first,
            channel=target_channel,
            pattern=pattern,
        )
        return {**built, "ok": bool(emit.get("ok")), "dry_run": False, "emit": emit}

    @tools.write("Transfer Micro-Timing Groove Between Tracks", destructive=True)
    def gen_transfer_groove(
        source_channel: Annotated[
            int | None,
            Field(description="0-based source Channel Rack index whose Piano Roll timing & velocity pocket will be extracted (omit if passing `source_notes`)."),
        ] = None,
        target_channel: Annotated[
            int | None,
            Field(description="0-based target Channel Rack index whose Piano Roll notes will receive the extracted groove (omit if passing `target_notes`)."),
        ] = None,
        source_notes: Annotated[
            list[dict[str, Any]] | None,
            Field(description="Optional explicit source note list to extract the 16-slot groove from offline."),
        ] = None,
        target_notes: Annotated[
            list[dict[str, Any]] | None,
            Field(description="Optional explicit target note list to groove-shift offline."),
        ] = None,
        timing_strength: Annotated[
            float,
            Field(description="How strongly to apply the source's micro-timing push/pull offsets (0.0..1.5, default 0.75)."),
        ] = 0.75,
        velocity_strength: Annotated[
            float,
            Field(description="How strongly to blend note velocities toward the source's 16th accent contour (0.0..1.0, default 0.5)."),
        ] = 0.5,
        pattern: Annotated[int | None, Field(description=_GenPatternDesc)] = None,
        dry_run: Annotated[
            bool,
            Field(description="If True (default), preview the extracted groove profile and shifted notes without modifying FL Studio; set False to write back to `target_channel`."),
        ] = True,
    ) -> dict[str, Any]:
        """Extract a 16-slot micro-timing swing and velocity groove template from one channel and apply it to another channel's Piano Roll notes.

        Use to make rigid synth, bass, or hi-hat lines sit in the exact human pocket of a live
        drum groove or breakbeat. Supports offline note arrays or live FL Piano Roll channels;
        preview with `dry_run=True` before writing with `dry_run=False`.
        """
        from ..compose_context import transfer_groove

        src = source_notes
        if src is None:
            sres = stage_and_run(
                [{"action": "export_only"}],
                channel=source_channel,
                pattern=pattern,
                require_target=source_channel is not None or pattern is not None,
            )
            if not sres.get("ok"):
                return sres
            src = (sres.get("state") or {}).get("notes") or []

        tgt = target_notes
        if tgt is None:
            tres = stage_and_run(
                [{"action": "export_only"}],
                channel=target_channel,
                pattern=pattern,
                require_target=target_channel is not None or pattern is not None,
            )
            if not tres.get("ok"):
                return tres
            tgt = (tres.get("state") or {}).get("notes") or []

        res = transfer_groove(
            src,
            tgt,
            timing_strength=timing_strength,
            velocity_strength=velocity_strength,
        )
        if dry_run:
            return {**res, "dry_run": True}

        emit = _emit_notes_to_piano_roll(
            res["notes"],
            clear_first=True,
            channel=target_channel,
            pattern=pattern,
        )
        return {**res, "ok": bool(emit.get("ok")), "dry_run": False, "emit": emit}

    @tools.write("Generate Companion Takes and Variations", destructive=True)
    def gen_compose_variations(
        role: Annotated[
            Literal["bass_locked", "countermelody", "harmony_pad", "drum_variation"],
            Field(description="Musical companion part role to generate variations for: 'bass_locked', 'countermelody', 'harmony_pad', or 'drum_variation'."),
        ],
        count: Annotated[
            int,
            Field(description="Number of distinct takes to generate (2..6, default 3)."),
        ] = 3,
        target_channel: Annotated[
            int | None,
            Field(description="Optional 0-based destination Channel Rack index to stage each take into its own pattern (`<role>_v1..vN`) when `dry_run=False`. Omit to generate takes without staging into FL Studio."),
        ] = None,
        source_channel: Annotated[
            int | None,
            Field(description="Optional 0-based Channel Rack index to read harmonic/melodic/drum context from FL Studio's Piano Roll when `source_notes` is omitted."),
        ] = None,
        kick_channel: Annotated[
            int | None,
            Field(description="Optional 0-based Channel Rack index of a Kick/Drum track to lock `'bass_locked'` onsets against when `kick_notes` is omitted."),
        ] = None,
        source_notes: Annotated[
            list[dict[str, Any]] | None,
            Field(description="Optional explicit source chord/melody/drum note list (`midi`, `time_bars`, `duration_bars`, `velocity`) to compose against offline without reading FL Studio."),
        ] = None,
        kick_notes: Annotated[
            list[dict[str, Any]] | None,
            Field(description="Optional explicit kick/drum note list for `'bass_locked'` rhythm locking offline."),
        ] = None,
        bars: Annotated[
            int,
            Field(description="Target phrase length in project bars (1..64, default 4)."),
        ] = 4,
        density: Annotated[
            float,
            Field(description="Center note density between 0.05 and 1.0 (default 0.6; individual takes spread around this value)."),
        ] = 0.6,
        seed_base: Annotated[
            int,
            Field(description="Base integer random seed for deterministic variation generation (`seed_base + i` per take, default 100)."),
        ] = 100,
        pattern: Annotated[
            int | None,
            Field(description="Optional 1-based base pattern index to clone for each staged take (and to read `source_channel`/`kick_channel` from); omit to create fresh patterns."),
        ] = None,
        key: Annotated[
            str | None,
            Field(description="Optional fallback musical key root (e.g. 'A', 'F#', 'C') used when neither `source_notes` nor `source_channel` provides notes."),
        ] = None,
        scale: Annotated[
            str,
            Field(description="Fallback musical scale ('minor' default, or 'major') used when composing without source notes."),
        ] = "minor",
        audition: Annotated[
            bool,
            Field(description="If True and takes are staged (`dry_run=False` with `target_channel`), audition each take via FL Studio playback + live loopback capture and attach WAV previews in `_media` and Session Console (default False)."),
        ] = False,
        output_dir: Annotated[
            str | None,
            Field(description="Optional directory to write captured audition WAV files when `audition=True`; omit to write into `<tempdir>/fLMCP_takes`."),
        ] = None,
        dry_run: Annotated[
            bool,
            Field(description="If True, generate and register takes without creating FL patterns or staging notes; False (default) stages each take when `target_channel` is supplied."),
        ] = False,
    ) -> dict[str, Any]:
        """Generate 2–6 genuinely distinct companion part takes (`bass_locked`, `countermelody`, `harmony_pad`, `drum_variation`), optionally stage each into its own FL Studio pattern and audition via live capture.

        Reads harmonic/drum context from `source_notes` (offline) or `source_channel` (live FL Piano Roll),
        creates distinct takes with varied seeds, densities, and musical treatments, stages them via
        `file_bridge` when `dry_run=False` and `target_channel` is given, optionally records live audition
        clips (`_media`), and updates the Session Console Takes panel (`session_console.record_takes`).
        """
        from .. import session_console, variations

        output_dir = _guard_optional_path(output_dir, mode="write", purpose="variations output directory")
        src = source_notes
        if src is None and source_channel is not None:
            res = stage_and_run(
                [{"action": "export_only"}],
                channel=source_channel,
                pattern=pattern,
                require_target=True,
            )
            if not res.get("ok"):
                return res
            src = (res.get("state") or {}).get("notes") or []

        kicks = kick_notes
        if kicks is None and kick_channel is not None:
            kres = stage_and_run(
                [{"action": "export_only"}],
                channel=kick_channel,
                pattern=pattern,
                require_target=True,
            )
            if not kres.get("ok"):
                return kres
            kicks = (kres.get("state") or {}).get("notes") or []

        stage_live = (not dry_run) and (target_channel is not None)
        bridge = get_client() if stage_live else None

        def _stage_take(notes: list[dict[str, Any]], *, channel: int | None = None, pattern: int | None = None) -> dict[str, Any]:
            return _emit_notes_to_piano_roll(notes, clear_first=True, channel=channel, pattern=pattern)

        capture_fn = None
        # The takes store keeps only its own keys, so provenance is attached to the
        # returned takes afterwards, matched by (label, seed).
        take_provenance: dict[tuple[str, Any], dict[str, Any]] = {}
        if audition:
            def _capture_take(take: dict[str, Any], *, output_dir: Path | None = None) -> dict[str, Any]:
                from ..live_audio import capture_live

                assert bridge is not None
                dest_dir = Path(output_dir) if output_dir is not None else Path(tempfile.gettempdir()) / "fLMCP_takes"
                dest_dir.mkdir(parents=True, exist_ok=True)
                safe = re.sub(r"[^A-Za-z0-9._-]+", "_", str(take.get("label") or "take")).strip("_") or "take"
                wav_path = dest_dir / f"{safe}_s{take.get('seed', 0)}.wav"

                status: dict[str, Any] = {}
                try:
                    st = bridge.call("transport.status")
                    if isinstance(st, dict):
                        status = st
                except Exception:
                    log.debug("could not read transport.status before take audition", exc_info=True)
                # transport.status reports the tempo as "bpm"; "tempo" is the legacy key.
                tempo_val = status.get("bpm") or status.get("tempo") or 120.0
                tempo = (
                    float(tempo_val)
                    if isinstance(tempo_val, (int, float)) and not isinstance(tempo_val, bool) and float(tempo_val) >= 20.0
                    else 120.0
                )
                cap_sec = max(1.0, min(8.0, float(bars) * 4.0 * 60.0 / tempo))

                was_playing = bool(status.get("is_playing"))
                prev_loop_mode = status.get("loop_mode")
                prev_position = status.get("position_ticks")
                prev_pattern: int | None = None
                try:
                    cur = bridge.call("patterns.current")
                    if isinstance(cur, dict) and isinstance(cur.get("index"), int) and cur["index"] >= 1:
                        prev_pattern = int(cur["index"])
                except Exception:
                    prev_pattern = None
                changed_mode = False
                changed_pattern = False
                started = False
                try:
                    if was_playing:
                        bridge.call("transport.stop")
                    pat_idx = take.get("pattern_index")
                    if pat_idx is not None:
                        changed_pattern = True
                        bridge.call("patterns.select", index=int(pat_idx))
                    if prev_loop_mode != "pattern":
                        try:
                            bridge.call("transport.setLoopMode", mode="pattern")
                            changed_mode = True
                        except Exception:
                            log.debug("could not switch transport loop mode to pattern", exc_info=True)
                    try:
                        bridge.call("transport.setPosition", unit="ticks", position=0)
                    except Exception:
                        log.debug("could not reset transport position before take audition", exc_info=True)
                    bridge.call("transport.start")
                    started = True
                    time.sleep(0.08)
                    # Only FL Studio's own audio may become a take preview.
                    cap = capture_live(cap_sec, output_path=wav_path, strict_fl_only=True)
                finally:
                    if started:
                        try:
                            bridge.call("transport.stop")
                        except Exception:
                            log.debug("could not stop transport after take audition", exc_info=True)
                    if changed_mode and prev_loop_mode:
                        try:
                            bridge.call("transport.setLoopMode", mode=str(prev_loop_mode))
                        except Exception:
                            log.debug("could not restore transport loop mode after take audition", exc_info=True)
                    if changed_pattern and prev_pattern is not None:
                        try:
                            bridge.call("patterns.select", index=prev_pattern)
                        except Exception:
                            log.debug("could not restore previous pattern after take audition", exc_info=True)
                    if isinstance(prev_position, (int, float)) and not isinstance(prev_position, bool):
                        try:
                            bridge.call("transport.setPosition", unit="ticks", position=int(prev_position))
                        except Exception:
                            log.debug("could not restore transport position after take audition", exc_info=True)
                    if was_playing:
                        try:
                            bridge.call("transport.start")
                        except Exception:
                            log.debug("could not resume playback after take audition", exc_info=True)

                saved = Path(cap.get("path") or wav_path)
                if saved.is_file():
                    _ensure_pcm_wav(saved)
                prov = cap.get("capture_provenance")
                if isinstance(prov, dict):
                    take["capture_provenance"] = prov
                    take_provenance[(str(take.get("label") or ""), take.get("seed"))] = prov
                out_cap: dict[str, Any] = {"ok": True, "path": str(saved)}
                if isinstance(prov, dict):
                    out_cap["capture_provenance"] = prov
                return out_cap

            capture_fn = _capture_take

        result = variations.generate_compose_variations(
            role=role,
            count=count,
            source_notes=src,
            kick_notes=kicks,
            bars=bars,
            density=density,
            seed_base=seed_base,
            call_bridge=bridge,
            stage_notes_fn=_stage_take if stage_live else None,
            capture_fn=capture_fn,
            target_channel=target_channel,
            base_pattern=pattern,
            output_dir=output_dir,
            dry_run=dry_run,
            key=key,
            scale=scale,
        )
        if audition and not dry_run and target_channel is None:
            result.setdefault("warnings", []).append(
                "audition=True requires target_channel to stage patterns in FL Studio."
            )
        if take_provenance:
            for take in result.get("takes") or []:
                if isinstance(take, dict):
                    prov = take_provenance.get((str(take.get("label") or ""), take.get("seed")))
                    if prov is not None:
                        take["capture_provenance"] = prov
        if isinstance(result.get("console_takes"), list):
            session_console.record_takes(result["console_takes"])
        return result
