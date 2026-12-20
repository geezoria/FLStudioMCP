"""High-level compositional helpers: chord progressions, drum grooves, basslines, melodies, scales.

These are pure-Python (no bridge call) until the final emit, where they translate into
piano_roll / step sequencer operations via the bridge. Gives Claude a one-shot way to
drop in a full beat or progression without reasoning about MIDI numbers.
"""

from __future__ import annotations

import bisect
import logging
import math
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


_MAX_EMITTED_NOTES = 8192


def _finite_range(name: str, val: Any, lo: float, hi: float) -> float:
    """Validate that `val` is a finite non-bool number within `[lo, hi]`."""
    if isinstance(val, bool) or not isinstance(val, (int, float)) or not math.isfinite(float(val)):
        raise ValueError(f"{name} must be a finite number between {lo:g} and {hi:g}, got {val!r}")
    fval = float(val)
    if not (lo <= fval <= hi):
        raise ValueError(f"{name} must be between {lo:g} and {hi:g}, got {fval:g}")
    return fval


def _int_range(name: str, val: Any, lo: int, hi: int) -> int:
    """Validate that `val` is a non-bool integer within `[lo, hi]`."""
    if isinstance(val, bool) or not isinstance(val, int) or not (lo <= val <= hi):
        raise ValueError(f"{name} must be an integer between {lo} and {hi}, got {val!r}")
    return int(val)


def _check_note_cap(count: int, *, context: str = "generator") -> None:
    if count > _MAX_EMITTED_NOTES:
        raise ValueError(
            f"{context} would emit {count} notes, exceeding the safety cap of {_MAX_EMITTED_NOTES} notes"
        )


def _format_canonical_notes(notes_bars: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Normalize generator note dicts into canonical offline/FL-ready bar coordinates."""
    _check_note_cap(len(notes_bars), context="generator")
    out: list[dict[str, Any]] = []
    for n in notes_bars:
        t = round(max(0.0, float(n.get("time_bars", n.get("time", n.get("start_bar", 0.0))))), 5)
        d = round(max(0.015625, float(n.get("duration_bars", n.get("duration", n.get("length_bars", 0.25))))), 5)
        vel = round(max(0.05, min(1.0, float(n.get("velocity", 0.8)))), 3)
        midi = max(0, min(127, int(round(n["midi"]))))
        row: dict[str, Any] = {
            "midi": midi,
            "time_bars": t,
            "start_bar": t,
            "duration_bars": d,
            "velocity": vel,
        }
        for opt in ("slide", "porta", "color", "pan", "muted", "release", "fcut", "fres", "pitchofs", "pitch", "fine_pitch"):
            if opt in n and n[opt] is not None:
                row[opt] = n[opt]
        out.append(row)
    out.sort(key=lambda item: (item["time_bars"], item["midi"], 1 if item.get("slide") else 0))
    return out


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
            "time_bars": float(n.get("time", n.get("time_bars", n.get("start_bar", 0)))),
            "duration_bars": float(n.get("duration", n.get("duration_bars", n.get("length_bars", 1.0)))),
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

_PITCH_CLASS_MAP: dict[str, int] = {
    "C": 0, "C#": 1, "Db": 1, "D": 2, "D#": 3, "Eb": 3,
    "E": 4, "Fb": 4, "E#": 5, "F": 5, "F#": 6, "Gb": 6,
    "G": 7, "G#": 8, "Ab": 8, "A": 9, "A#": 10, "Bb": 10,
    "B": 11, "Cb": 11, "B#": 0,
}

SCALES: dict[str, list[int]] = {
    "major":             [0, 2, 4, 5, 7, 9, 11],
    "minor":             [0, 2, 3, 5, 7, 8, 10],
    "harmonic_minor":    [0, 2, 3, 5, 7, 8, 11],
    "melodic_minor":     [0, 2, 3, 5, 7, 9, 11],
    "dorian":            [0, 2, 3, 5, 7, 9, 10],
    "phrygian":          [0, 1, 3, 5, 7, 8, 10],
    "phrygian_dominant": [0, 1, 4, 5, 7, 8, 10],
    "lydian":            [0, 2, 4, 6, 7, 9, 11],
    "mixolydian":        [0, 2, 4, 5, 7, 9, 10],
    "locrian":           [0, 1, 3, 5, 6, 8, 10],
    "pentatonic":        [0, 2, 4, 7, 9],
    "minor_pent":        [0, 3, 5, 7, 10],
    "blues":             [0, 3, 5, 6, 7, 10],
    "chromatic":         list(range(12)),
}

# chord quality -> semitone intervals from root
CHORDS: dict[str, list[int]] = {
    "maj":     [0, 4, 7],
    "min":     [0, 3, 7],
    "dim":     [0, 3, 6],
    "dim7":    [0, 3, 6, 9],
    "m7b5":    [0, 3, 6, 10],
    "aug":     [0, 4, 8],
    "sus2":    [0, 2, 7],
    "sus4":    [0, 5, 7],
    "7sus4":   [0, 5, 7, 10],
    "9sus4":   [0, 5, 7, 10, 14],
    "maj7":    [0, 4, 7, 11],
    "min7":    [0, 3, 7, 10],
    "mMaj7":   [0, 3, 7, 11],
    "7":       [0, 4, 7, 10],
    "7alt":    [0, 4, 8, 10, 13],
    "7b9":     [0, 4, 7, 10, 13],
    "7#9":     [0, 4, 7, 10, 15],
    "7#5":     [0, 4, 8, 10],
    "7b5":     [0, 4, 6, 10],
    "7b13":    [0, 4, 7, 10, 20],
    "9":       [0, 4, 7, 10, 14],
    "min9":    [0, 3, 7, 10, 14],
    "maj9":    [0, 4, 7, 11, 14],
    "add9":    [0, 4, 7, 14],
    "madd9":   [0, 3, 7, 14],
    "6":       [0, 4, 7, 9],
    "min6":    [0, 3, 7, 9],
    "69":      [0, 4, 7, 9, 14],
    "min69":   [0, 3, 7, 9, 14],
    "11":      [0, 7, 10, 14, 17],
    "min11":   [0, 3, 7, 10, 14, 17],
    "13":      [0, 4, 7, 10, 14, 21],
    "13b9":    [0, 4, 10, 13, 21],
    "min13":   [0, 3, 7, 10, 14, 21],
    "maj13":   [0, 4, 7, 11, 14, 21],
    "maj7#11": [0, 4, 7, 11, 18],
    "5":       [0, 7],
}

_CHORD_QUALITY_ALIASES: dict[str, str] = {
    "": "maj", "maj": "maj", "M": "maj", "Δ": "maj",
    "m": "min", "min": "min", "-": "min",
    "dim": "dim", "°": "dim", "o": "dim",
    "dim7": "dim7", "°7": "dim7", "o7": "dim7",
    "m7b5": "m7b5", "min7b5": "m7b5", "ø": "m7b5", "ø7": "m7b5", "-7b5": "m7b5",
    "aug": "aug", "+": "aug",
    "sus2": "sus2", "2": "sus2",
    "sus4": "sus4", "sus": "sus4",
    "7sus4": "7sus4", "7sus": "7sus4",
    "9sus4": "9sus4", "9sus": "9sus4",
    "maj7": "maj7", "M7": "maj7", "Δ7": "maj7",
    "m7": "min7", "min7": "min7", "-7": "min7",
    "mMaj7": "mMaj7", "mmaj7": "mMaj7", "minmaj7": "mMaj7", "minMaj7": "mMaj7",
    "mM7": "mMaj7", "-maj7": "mMaj7", "mΔ7": "mMaj7",
    "7": "7", "dom7": "7",
    "7alt": "7alt", "alt": "7alt", "7#9b13": "7alt", "7b9#5": "7alt",
    "7b9": "7b9", "7#9": "7#9",
    "7#5": "7#5", "aug7": "7#5", "+7": "7#5",
    "7b5": "7b5",
    "7b13": "7b13",
    "9": "9", "dom9": "9",
    "m9": "min9", "min9": "min9", "-9": "min9",
    "maj9": "maj9", "M9": "maj9", "Δ9": "maj9",
    "add9": "add9", "add2": "add9",
    "madd9": "madd9", "minadd9": "madd9",
    "6": "6", "maj6": "6",
    "m6": "min6", "min6": "min6", "-6": "min6",
    "69": "69", "6/9": "69", "maj69": "69", "maj6/9": "69",
    "m69": "min69", "m6/9": "min69", "min69": "min69", "min6/9": "min69",
    "11": "11", "dom11": "11",
    "m11": "min11", "min11": "min11", "-11": "min11",
    "13": "13", "dom13": "13",
    "13b9": "13b9", "7b9add13": "13b9",
    "m13": "min13", "min13": "min13", "-13": "min13",
    "maj13": "maj13", "M13": "maj13", "Δ13": "maj13",
    "maj7#11": "maj7#11", "M7#11": "maj7#11", "Δ7#11": "maj7#11",
    "5": "5",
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
    # Dark trap, UK drill, and modern R&B / Pop progressions
    "i-VI":            [(0, "min"), (5, "maj")],
    "i-bII":           [(0, "min"), (1, "maj")],
    "i-VI-i-V":        [(0, "min"), (5, "maj"), (0, "min"), (4, "maj")],
    "i-iv-bVI-V":      [(0, "min"), (3, "min"), (5, "maj"), (4, "maj")],
    "i-bVII-bVI-V":    [(0, "min"), (6, "maj"), (5, "maj"), (4, "maj")],
    "i9-VI7-iv9-V7":   [(0, "min9"), (5, "maj7"), (3, "min9"), (4, "7")],
    "i-bVI-bIII-bVII": [(0, "min"), (5, "maj"), (2, "maj"), (6, "maj")],
    "i7-iv7-bVI7-V7":  [(0, "min7"), (3, "min7"), (5, "maj7"), (4, "7")],
}
PROGRESSIONS = COMMON_PROGRESSIONS

_MAJOR_DEGREES = (0, 2, 4, 5, 7, 9, 11)
_ROMAN_NUMERALS: dict[str, int] = {
    "i": 0, "ii": 1, "iii": 2, "iv": 3, "v": 4, "vi": 5, "vii": 6,
}
_ROMAN_TOKEN_RE = re.compile(
    r"^([b#♭♯]?)([IiVv]+)([^/\s]*)(?:/([b#♭♯]?)([IiVv]+))?$"
)
_CHORD_SYMBOL_RE = re.compile(
    r"^([A-Ga-g])([#b♯♭]?)((?:[^/\s]|/9)*)(?:/([A-Ga-g])([#b♯♭]?))?$"
)


def _parse_root(root: str) -> int:
    """Convert 'C4' or 'F#3' to MIDI number."""
    if not isinstance(root, str) or not root.strip():
        raise ValueError(f"bad root note: {root!r}; include a note name and octave like 'C4' or 'F#3'")
    raw = root.strip().replace("♯", "#").replace("♭", "b")
    m = re.fullmatch(r"([A-Ga-g])([#b]?)(-?\d+)?", raw)
    if not m:
        raise ValueError(f"bad root note: {root!r}; include a note name and octave like 'C4' or 'F#3'")
    letter, acc, octave_str = m.group(1).upper(), m.group(2), m.group(3)
    if octave_str is None:
        example = f"{letter}{acc}4"
        raise ValueError(
            f"Root note {root!r} is missing an octave. Include an octave like '{example}' "
            "(e.g. 'C4' = MIDI 60, 'C2' = bass)."
        )
    note_key = letter + acc
    if note_key not in _PITCH_CLASS_MAP:
        raise ValueError(f"bad root note: {root!r}")
    octave = int(octave_str)
    if not (-10 <= octave <= 20):
        raise ValueError(f"bad root note octave: {root!r}")
    return _PITCH_CLASS_MAP[note_key] + 12 * (octave + 1)


def _lookup_scale(scale: str) -> list[int]:
    if not isinstance(scale, str) or scale not in SCALES:
        raise ValueError(f"unknown scale: {scale!r}; valid scales: {', '.join(SCALES)}")
    return SCALES[scale]


def _lookup_chord(quality: str) -> list[int]:
    if not isinstance(quality, str) or not quality.strip():
        raise ValueError(f"unknown chord quality: {quality!r}; valid qualities: {', '.join(CHORDS)}")
    canon = _normalize_quality(quality)
    return CHORDS[canon][:]


def _chord_midi(root_midi: int, quality: str, inversion: int = 0) -> list[int]:
    inversion = _int_range("inversion", inversion, -4, 8)
    iv = _lookup_chord(quality)
    if inversion > 0:
        for _ in range(inversion):
            iv.append(iv.pop(0) + 12)
    elif inversion < 0:
        for _ in range(-inversion):
            iv.insert(0, iv.pop() - 12)
    return [max(0, min(127, root_midi + x)) for x in iv]


def _normalize_quality(raw_qual: str, *, default_minor: bool = False) -> str:
    cleaned = raw_qual.strip().replace("(", "").replace(")", "")
    if cleaned == "":
        return "min" if default_minor else "maj"
    if cleaned in CHORDS:
        return cleaned
    if cleaned in _CHORD_QUALITY_ALIASES:
        return _CHORD_QUALITY_ALIASES[cleaned]
    lower = cleaned.lower()
    if lower in CHORDS:
        return lower
    if lower in _CHORD_QUALITY_ALIASES:
        return _CHORD_QUALITY_ALIASES[lower]
    raise ValueError(f"unknown chord quality: {raw_qual!r}; valid qualities: {', '.join(CHORDS)}")


def _roman_semitone_offset(acc: str, numeral_lower: str, scale_deg: list[int]) -> int:
    deg = _ROMAN_NUMERALS[numeral_lower]
    if acc:
        shift = -1 if acc in ("b", "♭") else 1
        return (_MAJOR_DEGREES[deg] + shift) % 12
    if len(scale_deg) == 7:
        return scale_deg[deg]
    return _MAJOR_DEGREES[deg]


def _parse_roman_token(
    token: str,
    root_midi: int,
    scale_deg: list[int],
) -> dict[str, Any] | None:
    m = _ROMAN_TOKEN_RE.match(token.strip())
    if not m:
        return None
    acc, numeral, qual_raw, sec_acc, sec_numeral = m.groups()
    num_low = numeral.lower()
    if num_low not in _ROMAN_NUMERALS:
        return None
    if sec_numeral is not None and sec_numeral.lower() not in _ROMAN_NUMERALS:
        return None

    is_minor_case = numeral == num_low
    if sec_numeral is not None:
        # Secondary dominant / tonicization (e.g. V/vi, V7/V, ii/V)
        target_semi = _roman_semitone_offset(sec_acc or "", sec_numeral.lower(), scale_deg)
        rel_deg = _ROMAN_NUMERALS[num_low]
        rel_shift = -1 if acc in ("b", "♭") else (1 if acc in ("#", "♯") else 0)
        rel_semi = (_MAJOR_DEGREES[rel_deg] + rel_shift) % 12
        semitone = (target_semi + rel_semi) % 12
    else:
        semitone = _roman_semitone_offset(acc or "", num_low, scale_deg)

    q_clean = qual_raw.strip().replace("(", "").replace(")", "")
    if q_clean == "":
        quality = "min" if is_minor_case else "maj"
    elif q_clean == "7":
        if is_minor_case:
            quality = "min7"
        elif sec_numeral is not None or num_low == "v":
            quality = "7"
        elif num_low in ("i", "iv", "vi"):
            quality = "maj7"
        else:
            quality = "7"
    elif q_clean == "9":
        quality = "min9" if is_minor_case else ("9" if num_low == "v" else "maj9")
    else:
        quality = _normalize_quality(q_clean, default_minor=is_minor_case)

    chord_root = root_midi + semitone
    root_pc = chord_root % 12
    return {
        "symbol": token.strip(),
        "root_pc": root_pc,
        "root_midi": chord_root,
        "bass_pc": root_pc,
        "quality": quality,
        "intervals": CHORDS[quality][:],
    }


def _parse_chord_symbol(token: str, root_midi: int) -> dict[str, Any]:
    tok = token.strip()
    m = _CHORD_SYMBOL_RE.match(tok)
    if not m:
        raise ValueError(f"could not parse chord token: {token!r}")
    letter, acc, qual_raw, bass_letter, bass_acc = m.groups()
    acc_norm = acc.replace("♯", "#").replace("♭", "b")
    note_key = letter.upper() + acc_norm
    if note_key not in _PITCH_CLASS_MAP:
        raise ValueError(f"bad chord root in {token!r}")
    root_pc = _PITCH_CLASS_MAP[note_key]

    if bass_letter:
        b_acc = (bass_acc or "").replace("♯", "#").replace("♭", "b")
        bass_key = bass_letter.upper() + b_acc
        if bass_key not in _PITCH_CLASS_MAP:
            raise ValueError(f"bad slash bass in {token!r}")
        bass_pc = _PITCH_CLASS_MAP[bass_key]
    else:
        bass_pc = root_pc

    quality = _normalize_quality(qual_raw, default_minor=False)
    base_oct = (root_midi // 12) * 12
    chord_root = base_oct + root_pc
    if chord_root - root_midi > 6:
        chord_root -= 12
    elif root_midi - chord_root > 6:
        chord_root += 12
    return {
        "symbol": tok,
        "root_pc": root_pc,
        "root_midi": chord_root,
        "bass_pc": bass_pc,
        "quality": quality,
        "intervals": CHORDS[quality][:],
    }


def _split_progression_tokens(text: str) -> list[str]:
    s = text.strip()
    if not s:
        raise ValueError("progression cannot be empty")
    if any(sep in s for sep in ("|", ",", ";")):
        return [tok.strip() for tok in re.split(r"[|,;]+", s) if tok.strip()]
    if " - " in s or " – " in s or " — " in s:
        return [tok.strip() for tok in re.split(r"\s+[-–—]\s+", s) if tok.strip()]
    if re.search(r"\s+", s):
        return [tok.strip() for tok in re.split(r"\s+", s) if tok.strip()]
    return [tok.strip() for tok in s.split("-") if tok.strip()]


def _resolve_progression(
    progression: str | list[str] | tuple[str, ...],
    root_midi: int,
    scale: str,
) -> list[dict[str, Any]]:
    """Resolve a template name, Roman-numeral string, or custom chord symbol list/string."""
    scale_deg = _lookup_scale(scale)

    if isinstance(progression, str):
        key = progression.strip()
        if key in COMMON_PROGRESSIONS:
            # Respect explicit chromatic accidentals encoded in template names (e.g. bII, bVI, bVII)
            raw_tokens = key.split("-")
            resolved: list[dict[str, Any]] = []
            for idx, (degree, quality) in enumerate(COMMON_PROGRESSIONS[key]):
                tok = raw_tokens[idx] if idx < len(raw_tokens) else ""
                if tok.startswith(("b", "♭")):
                    degree_offset = (_MAJOR_DEGREES[degree % 7] - 1) % 12
                elif tok.startswith(("#", "♯")):
                    degree_offset = (_MAJOR_DEGREES[degree % 7] + 1) % 12
                else:
                    degree_offset = scale_deg[degree % len(scale_deg)] + 12 * (degree // len(scale_deg))
                chord_root = root_midi + degree_offset
                root_pc = chord_root % 12
                resolved.append({
                    "symbol": tok or f"{NOTE_NAMES[root_pc]}{quality}",
                    "root_pc": root_pc,
                    "root_midi": chord_root,
                    "bass_pc": root_pc,
                    "quality": quality,
                    "intervals": CHORDS[quality][:],
                })
            return resolved
        tokens = _split_progression_tokens(key)
    elif isinstance(progression, (list, tuple)):
        tokens = [str(tok).strip() for tok in progression if str(tok).strip()]
        if not tokens:
            raise ValueError("progression list cannot be empty")
    else:
        raise ValueError(f"progression must be a string or list of chord symbols, got {type(progression).__name__}")

    resolved = []
    for tok in tokens:
        roman = _parse_roman_token(tok, root_midi, scale_deg)
        if roman is not None:
            resolved.append(roman)
        else:
            resolved.append(_parse_chord_symbol(tok, root_midi))
    return resolved


def _voice_distance(prev: list[int], curr: list[int]) -> float:
    """Symmetric voice-leading distance (average semitone movement per voice)."""
    if not prev or not curr:
        return 0.0
    if len(prev) == len(curr):
        return sum(abs(a - b) for a, b in zip(prev, curr)) / len(curr)
    d1 = sum(min(abs(a - b) for b in prev) for a in curr) / len(curr)
    d2 = sum(min(abs(a - b) for a in curr) for b in prev) / len(prev)
    return 0.5 * (d1 + d2)


def _choose_bass_midi(bass_pc: int, prev_bass: int | None, bass_center: int) -> int:
    lo = max(33, bass_center - 7)
    hi = min(60, bass_center + 7)
    cands = [m for m in range(lo, hi + 1) if m % 12 == bass_pc]
    if not cands:
        base = (bass_center // 12) * 12 + bass_pc
        cands = [base - 12, base, base + 12]
        cands = [m for m in cands if 28 <= m <= 64] or [max(33, min(60, base))]
    if prev_bass is None:
        return min(cands, key=lambda m: abs(m - bass_center))
    return min(cands, key=lambda m: (abs(m - prev_bass) + 0.15 * abs(m - bass_center), m))


def _voice_lead_progression(
    chords: list[dict[str, Any]],
    *,
    center_midi: int = 60,
    voice_lead: bool = True,
) -> list[list[int]]:
    """Build smooth voice-led chord voicings (or root-position voicings when voice_lead=False)."""
    if not voice_lead:
        voicings: list[list[int]] = []
        for ch in chords:
            notes = sorted({ch["root_midi"] + iv for iv in ch["intervals"]})
            if ch["bass_pc"] != ch["root_pc"]:
                b_midi = ch["root_midi"] - ((ch["root_midi"] - ch["bass_pc"]) % 12)
                if b_midi >= notes[0]:
                    b_midi -= 12
                notes = [b_midi, *notes]
            voicings.append(notes)
        return voicings

    bass_center = max(38, min(54, center_midi - 10))
    upper_center = max(58, min(74, center_midi + 3))
    prev_bass: int | None = None
    prev_upper: list[int] | None = None
    voicings = []

    for ch in chords:
        bass_pc = int(ch["bass_pc"])
        root_pc = int(ch["root_pc"])
        all_pcs = list(dict.fromkeys((root_pc + iv) % 12 for iv in ch["intervals"]))
        bass_midi = _choose_bass_midi(bass_pc, prev_bass, bass_center)

        # For 4+ note chords (7ths, 9ths, 11ths, 13ths), place bass anchor in LH and remaining chord
        # tones in RH so every pitch class rings cleanly without mud. For 6-note chords (13, min13,
        # maj13, min11), omit the redundant perfect 5th in RH for classic R&B/jazz rootless voicings
        # that voice-lead smoothly (< 2.0 st avg movement).
        if len(all_pcs) >= 4 and bass_pc in all_pcs:
            upper_pcs = sorted(pc for pc in all_pcs if pc != bass_pc)
            fifth_pc = (root_pc + 7) % 12
            if len(upper_pcs) >= 5 and fifth_pc in upper_pcs:
                upper_pcs = [pc for pc in upper_pcs if pc != fifth_pc]
        else:
            upper_pcs = sorted(all_pcs)

        best_upper: list[int] | None = None
        best_cost = 1e9
        for start_oct in (36, 48, 60):
            for inv in range(len(upper_pcs)):
                rotated = upper_pcs[inv:] + upper_pcs[:inv]
                cand: list[int] = [start_oct + rotated[0]]
                for pc in rotated[1:]:
                    nxt = start_oct + pc
                    while nxt <= cand[-1]:
                        nxt += 12
                    cand.append(nxt)
                if cand[0] < bass_midi + 3 or cand[-1] > upper_center + 16:
                    continue
                centroid = sum(cand) / len(cand)
                # Penalize muddy low-register minor-2nd rubs below MIDI 55
                mud_pen = sum(
                    2.5 for a, b in zip(cand, cand[1:])
                    if (b - a) == 1 and a < 55
                )
                if prev_upper is None:
                    cost = abs(centroid - upper_center) + mud_pen
                else:
                    cost = _voice_distance(prev_upper, cand) + 0.14 * abs(centroid - upper_center) + mud_pen
                if cost < best_cost:
                    best_cost = cost
                    best_upper = cand

        if best_upper is None:
            # Fallback close voicing strictly above bass_midi
            best_upper = []
            cur_min = bass_midi + 3
            for pc in upper_pcs:
                m = ((cur_min // 12) * 12) + pc
                while m < cur_min:
                    m += 12
                best_upper.append(m)
                cur_min = m + 1
            best_upper.sort()

        prev_bass = bass_midi
        prev_upper = best_upper
        voicings.append([bass_midi, *best_upper])
    return voicings


# ---------- drum grooves (GM MIDI drum map, 9-channel-agnostic values) -------

# Standard FL Studio drum kit channel positions (0-based). Users can remap.
KICK, SNARE, CLHAT, OPHAT, CLAP, TOM, RIDE = 0, 1, 2, 3, 4, 5, 6

DRUM_PATTERNS: dict[str, dict[int, list[int]]] = {
    # 16-step binary grids (for step sequencer & compatibility)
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
    "boom_bap_swing": {
        KICK:  [1,0,0,0, 0,0,0,1, 0,0,1,0, 0,0,0,0],
        SNARE: [0,0,0,0, 1,0,0,0, 0,0,0,0, 1,0,0,0],
        CLHAT: [1,0,1,0, 1,0,1,0, 1,0,1,0, 1,0,1,1],
        OPHAT: [0,0,0,0, 0,0,0,0, 0,0,0,0, 0,0,1,0],
    },
    "trap": {
        KICK:  [1,0,0,0, 0,0,1,0, 0,0,0,0, 0,1,0,0],
        SNARE: [0,0,0,0, 0,0,0,0, 1,0,0,0, 0,0,0,0],
        CLAP:  [0,0,0,0, 0,0,0,0, 1,0,0,0, 0,0,0,0],
        CLHAT: [1,0,1,0, 1,0,1,0, 1,0,1,0, 1,0,1,0],
        OPHAT: [0,0,1,0, 0,0,1,0, 0,0,0,0, 0,0,1,0],
    },
    "trap_halftime": {
        KICK:  [1,0,0,0, 0,0,0,0, 0,0,1,0, 0,0,1,0],
        SNARE: [0,0,0,0, 0,0,0,0, 1,0,0,0, 0,0,0,0],
        CLAP:  [0,0,0,0, 0,0,0,0, 1,0,0,0, 0,0,0,0],
        CLHAT: [1,0,1,0, 1,0,1,1, 1,0,1,0, 1,0,1,1],
        OPHAT: [0,0,1,0, 0,0,1,0, 0,0,0,0, 0,0,1,0],
    },
    "dark_trap": {
        KICK:  [1,0,0,0, 0,0,0,1, 0,0,1,0, 0,0,0,0],
        SNARE: [0,0,0,0, 0,0,0,0, 1,0,0,0, 0,0,0,0],
        CLAP:  [0,0,0,0, 0,0,0,0, 1,0,0,0, 0,0,0,0],
        CLHAT: [1,0,1,0, 1,0,1,0, 1,0,1,0, 1,1,1,0],
        OPHAT: [0,0,0,0, 0,0,1,0, 0,0,0,0, 0,0,1,0],
    },
    "uk_drill": {
        KICK:  [1,0,0,0, 0,0,0,0, 0,0,1,0, 0,0,1,0],
        SNARE: [0,0,0,0, 0,0,0,0, 1,0,0,0, 0,0,0,0],
        CLAP:  [0,0,0,0, 0,0,0,0, 1,0,0,0, 0,0,0,0],
        CLHAT: [1,0,0,1, 0,0,1,0, 1,0,0,1, 0,0,1,0],
        OPHAT: [0,0,0,0, 0,0,1,0, 0,0,0,0, 0,0,1,0],
    },
    "atl_trap": {
        KICK:  [1,0,0,1, 0,0,0,0, 0,0,1,0, 0,0,1,0],
        SNARE: [0,0,0,0, 0,0,0,0, 1,0,0,0, 0,0,0,0],
        CLAP:  [0,0,0,0, 0,0,0,0, 1,0,0,0, 0,0,0,0],
        CLHAT: [1,0,1,0, 1,1,1,0, 1,0,1,0, 1,0,1,1],
        OPHAT: [0,0,0,0, 0,0,1,0, 0,0,0,0, 0,0,1,0],
    },
    "melodic_house": {
        KICK:  [1,0,0,0, 1,0,0,0, 1,0,0,0, 1,0,0,0],
        CLAP:  [0,0,0,0, 1,0,0,0, 0,0,0,0, 1,0,0,0],
        SNARE: [0,0,0,0, 1,0,0,0, 0,0,0,0, 1,0,0,0],
        CLHAT: [1,1,0,1, 1,1,0,1, 1,1,0,1, 1,1,0,1],
        OPHAT: [0,0,1,0, 0,0,1,0, 0,0,1,0, 0,0,1,0],
    },
    "techno": {
        KICK:  [1,0,0,0, 1,0,0,0, 1,0,0,0, 1,0,0,0],
        CLAP:  [0,0,0,0, 1,0,0,0, 0,0,0,0, 1,0,0,0],
        CLHAT: [1,1,1,1, 1,1,1,1, 1,1,1,1, 1,1,1,1],
        OPHAT: [0,0,1,0, 0,0,1,0, 0,0,1,0, 0,0,1,0],
        RIDE:  [0,0,1,0, 0,0,1,0, 0,0,1,0, 0,0,1,0],
        TOM:   [0,0,0,1, 0,0,0,0, 0,0,0,0, 0,0,1,0],
    },
    "ukg": {
        KICK:  [1,0,0,0, 0,0,0,0, 0,0,1,0, 0,0,0,0],
        SNARE: [0,0,0,0, 1,0,0,0, 0,0,0,0, 1,0,0,0],
        CLAP:  [0,0,0,0, 1,0,0,0, 0,0,0,0, 1,0,0,0],
        CLHAT: [1,0,0,1, 1,0,1,0, 1,0,0,1, 1,0,1,0],
        OPHAT: [0,0,1,0, 0,0,0,0, 0,0,1,0, 0,0,0,0],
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
        CLHAT: [1,0,0,0, 1,0,0,0, 1,0,0,0, 1,0,0,0],
        OPHAT: [0,0,1,0, 0,0,1,0, 0,0,1,0, 0,0,1,0],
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
    "lofi": {
        KICK:  [1,0,0,0, 0,0,0,1, 0,0,1,0, 0,0,0,0],
        SNARE: [0,0,0,0, 1,0,0,0, 0,0,0,0, 1,0,0,0],
        CLHAT: [1,0,1,0, 1,0,1,0, 1,0,1,0, 1,0,1,0],
        OPHAT: [0,0,0,0, 0,0,0,0, 0,0,0,0, 0,0,1,0],
    },
}

_DRUM_STYLE_ALIASES: dict[str, str] = {
    "dnb": "drum_and_bass",
    "drum_n_bass": "drum_and_bass",
    "jungle": "drum_and_bass",
    "drill": "uk_drill",
    "uk_drill": "uk_drill",
    "ukdrill": "uk_drill",
    "lo_fi": "lofi",
    "chillhop": "lofi",
    "boombap": "boom_bap",
    "hip_hop": "boom_bap",
    "hiphop": "boom_bap",
    "uk_garage": "ukg",
}


def _resolve_drum_style(style: str) -> str:
    """Resolve canonical drum style or common genre alias (e.g. 'dnb', 'drill', 'lo_fi', 'boombap')."""
    if not isinstance(style, str) or not style.strip():
        raise ValueError(f"unknown drum style: {style!r}; see gen_list_drum_patterns")
    norm = re.sub(r"[\s\-]+", "_", style.strip().lower()).strip("_")
    resolved = _DRUM_STYLE_ALIASES.get(norm, norm)
    if resolved not in DRUM_PATTERNS:
        raise ValueError(
            f"unknown drum style: {style!r}; valid styles: {', '.join(DRUM_PATTERNS)} "
            f"(aliases: {', '.join(sorted(_DRUM_STYLE_ALIASES))})"
        )
    return resolved


def _adapt_drum_hits_for_steps(hits: list[int], n_steps: int, *, drum: str) -> list[int]:
    """Adapt a 16-step drum voice grid to an odd-meter step count (`n_steps` 16ths per bar)."""
    if n_steps == len(hits):
        return list(hits)
    if n_steps < len(hits):
        adapted = list(hits[:n_steps])
        # Guarantee backbeat snare/clap survives truncation in shorter odd meters (e.g. 6/8 = 12, 7/8 = 14).
        if drum in ("snare", "clap") and any(hits) and not any(adapted):
            adapted[n_steps // 2] = 1
        return adapted
    return [hits[i % len(hits)] for i in range(n_steps)]


def _hat_pitch_drop(
    hat_midi: int,
    step_index: int,
    used_pitches: set[int],
    *,
    pitch_drop_rolls: bool = False,
) -> int:
    """Compute a descending hi-hat roll MIDI note without hitting other GM/FPC drum pads.

    Only subtracts MIDI semitones when `hat_midi >= 54` (single-channel Sampler C5 mode)
    or `pitch_drop_rolls=True`. On GM/FPC kits (`hat_midi == 42`), keeps roll notes
    strictly on `hat_midi` so rolls never misfire Floor Tom (41), Electric Snare (40),
    or Rimshot (37).
    """
    if step_index <= 0:
        return hat_midi
    if hat_midi < 54 and not pitch_drop_rolls:
        return hat_midi
    offsets = (0, -2, -4, -5) if hat_midi >= 54 else (0, -1, -2, -5)
    raw = max(24, hat_midi + offsets[min(step_index, len(offsets) - 1)])
    while raw in used_pitches and raw > 24:
        raw -= 1
    return raw


def _build_rich_drum_notes(
    style: str,
    mm: dict[str, int],
    step_bars: float,
    repeats: int,
    *,
    pitch_drop_rolls: bool = False,
    beats_per_bar: float = 4.0,
) -> tuple[list[dict[str, Any]], float]:
    """Generate expressive multi-velocity drum notes with rolls, pitch drops, swing & ghost snares."""
    is_odd_meter = abs(float(beats_per_bar) - 4.0) > 1e-6
    n_steps = max(4, int(round(float(beats_per_bar) * 4.0))) if is_odd_meter else 16
    bar_span = 16.0 * step_bars
    eff_step_bars = bar_span / float(n_steps)
    rep = max(1, int(repeats))
    sym = {"kick": KICK, "snare": SNARE, "clhat": CLHAT,
           "ophat": OPHAT, "clap": CLAP, "tom": TOM, "ride": RIDE}
    used_non_hat = {mm[k] for k in ("kick", "snare", "clap", "ophat", "tom", "ride") if mm.get(k) is not None}

    # Swing amount on odd 16ths (in 1-bar normalized units before scale)
    swing_map = {
        "boom_bap_swing": 0.014,
        "ukg": 0.016,
        "boom_bap": 0.008,
        "lofi": 0.015,
    }
    swing_16 = swing_map.get(style, 0.0)

    # Rich trap/drill roll specifications: list of (start_bar_norm, subdiv, count, pitch_drop)
    # subdiv: 24 -> 1/24 triplet roll, 32 -> 1/32 roll
    roll_specs: dict[str, list[tuple[float, int, int, bool]]] = {
        "trap":          [(0.375, 24, 3, True), (0.875, 32, 4, True)],
        "trap_halftime": [(0.375, 24, 3, True), (0.875, 32, 4, True)],
        "dark_trap":     [(0.625, 24, 3, True), (0.875, 32, 4, True)],
        "atl_trap":      [(0.25, 32, 4, True),  (0.625, 24, 3, True), (0.875, 32, 4, True)],
        "uk_drill":      [(0.625, 24, 3, True), (0.875, 32, 4, True)],
    }
    # Ghost snares: (bar_offset_norm, velocity)
    ghost_snares: dict[str, list[tuple[float, float]]] = {
        "trap":           [(0.4375, 0.36), (0.9375, 0.40)],
        "trap_halftime":  [(0.375, 0.35),  (0.9375, 0.42)],
        "dark_trap":      [(0.4375, 0.32), (0.75, 0.38)],
        "atl_trap":       [(0.4375, 0.38), (0.9375, 0.44)],
        "melodic_house":  [(0.9375, 0.36)],
        "ukg":            [(0.4375, 0.40), (0.5625, 0.36), (0.9375, 0.42)],
        "boom_bap_swing": [(0.5625, 0.36), (0.9375, 0.40)],
        "lofi":           [(0.5625, 0.34), (0.9375, 0.36)],
    }

    # UK Drill is natively a 2-bar bounce (Bar 1 snare on beat 3, Bar 2 delayed snare on beat 4)
    if style == "uk_drill":
        total_bars_count = rep * 2
    else:
        total_bars_count = rep

    notes: list[dict[str, Any]] = []
    raw_style_rolls = roll_specs.get(style, [])
    if is_odd_meter and raw_style_rolls:
        adapted_rolls: list[tuple[float, float, int, bool]] = []
        used_roll_steps: set[int] = set()
        for r_start, r_sub, r_cnt, do_drop in raw_style_rolls:
            if r_start >= 0.85:
                r_step = max(0, n_steps - 2)
            else:
                r_step = max(2, min(n_steps - 2, int(round((r_start * n_steps) / 2.0)) * 2))
            if r_step in used_roll_steps or r_step + 2 > n_steps:
                continue
            used_roll_steps.add(r_step)
            r_sub_eff = (float(n_steps) * float(r_sub)) / 16.0
            adapted_rolls.append((r_step / float(n_steps), r_sub_eff, r_cnt, do_drop))
        style_rolls: list[tuple[float, float, int, bool]] = adapted_rolls
    else:
        style_rolls = [(r_start, float(r_sub), r_cnt, do_drop) for r_start, r_sub, r_cnt, do_drop in raw_style_rolls]
    roll_windows = [(r_start, r_start + r_cnt / float(r_sub)) for r_start, r_sub, r_cnt, _ in style_rolls]

    def _in_roll_window(pos_norm: float) -> bool:
        return any(w0 - 1e-5 <= pos_norm < w1 - 1e-5 for w0, w1 in roll_windows)

    def _adapt_ghost_step(g_pos: float) -> int:
        if g_pos >= 0.90:
            return max(0, n_steps - 1)
        if g_pos >= 0.85:
            return max(0, n_steps - 2)
        return max(0, min(n_steps - 1, int(round(g_pos * n_steps))))

    for b in range(total_bars_count):
        bar_base = b * bar_span
        is_drill_bar2 = (style == "uk_drill" and (b % 2 == 1))

        for drum, pos_code in sym.items():
            hits = DRUM_PATTERNS[style].get(pos_code)
            if not hits:
                continue
            midi_num = mm.get(drum)
            if midi_num is None:
                continue

            # UK Drill Bar 2: delay primary snare/clap from beat 3 (step 8) to beat 4 (step 12)
            # and adjust kick for authentic 2-bar drill bounce!
            if is_drill_bar2 and drum in ("snare", "clap"):
                base_hits = [0,0,0,0, 0,0,0,0, 0,0,0,0, 1,0,0,0]
            elif is_drill_bar2 and drum == "kick":
                base_hits = [1,0,0,0, 0,0,1,0, 0,0,0,0, 0,0,0,1]
            else:
                base_hits = hits
            eff_hits = _adapt_drum_hits_for_steps(base_hits, n_steps, drum=drum)

            for step_idx, bit in enumerate(eff_hits):
                if not bit:
                    continue
                pos_norm = step_idx / float(n_steps)
                # Don't double regular closed hats inside roll windows, and suppress open hats
                # on any step where a closed-hat roll begins (avoid simultaneous choke clashes).
                if drum == "clhat" and _in_roll_window(pos_norm):
                    continue
                if drum == "ophat" and (
                    any(abs(pos_norm - r_start) < 1e-5 for r_start, _, _, _ in style_rolls)
                    or _in_roll_window(pos_norm)
                ):
                    continue
                swing_off = (swing_16 * (16.0 / float(n_steps))) if (step_idx % 2 == 1) else 0.0
                t_bars = bar_base + (pos_norm + swing_off) * bar_span
                if t_bars >= bar_base + bar_span - 1e-5:
                    continue

                # Expressive per-voice & per-beat velocity dynamics (>= 3 distinct velocities)
                if drum == "kick":
                    vel = 0.96 if step_idx == 0 else (0.90 if step_idx % 4 == 0 else 0.84)
                elif drum == "snare":
                    vel = 0.92 if step_idx % 4 == 0 else 0.78
                elif drum == "clap":
                    vel = 0.86
                elif drum == "ophat":
                    vel = 0.74
                elif drum == "ride":
                    vel = 0.72 if step_idx in (2, 10) else 0.62
                elif drum == "tom":
                    vel = 0.76
                else:  # clhat
                    if step_idx % 4 == 0:
                        vel = 0.78
                    elif step_idx % 2 == 0:
                        vel = 0.64
                    else:
                        vel = 0.48

                dur = min(eff_step_bars * (1.8 if drum == "ophat" else 0.9), max(0.015625, bar_base + bar_span - t_bars))
                notes.append({
                    "midi": midi_num,
                    "time_bars": round(t_bars, 5),
                    "duration_bars": round(dur, 5),
                    "velocity": round(vel, 3),
                })

        # Add 1/24 triplet & 1/32 hi-hat rolls with velocity ramps & safe pitch-drop feel
        hat_midi = mm.get("clhat")
        if hat_midi is not None and style_rolls:
            gm_kit_mode = (hat_midi < 54) and not pitch_drop_rolls
            fine_drop_cents = (0, -120, -240, -360)
            for r_start, r_sub, r_cnt, do_drop in style_rolls:
                sub_dur = (1.0 / float(r_sub)) * bar_span
                for k in range(r_cnt):
                    t_bars = bar_base + (r_start + k / float(r_sub)) * bar_span
                    # Smooth rising velocity ramp across roll hits
                    vel = 0.44 + (0.40 * k / max(1, r_cnt - 1))
                    pitch = (
                        _hat_pitch_drop(hat_midi, k, used_non_hat, pitch_drop_rolls=pitch_drop_rolls)
                        if do_drop
                        else hat_midi
                    )
                    note_row: dict[str, Any] = {
                        "midi": pitch,
                        "time_bars": round(t_bars, 5),
                        "duration_bars": round(sub_dur * 0.92, 5),
                        "velocity": round(vel, 3),
                    }
                    if do_drop and gm_kit_mode and k > 0:
                        cents = fine_drop_cents[min(k, len(fine_drop_cents) - 1)]
                        note_row["pitch"] = cents
                        note_row["pitchofs"] = cents // 10
                        note_row["fine_pitch"] = max(0, min(240, 120 + cents // 10))
                    notes.append(note_row)

        # Add ghost snares (and UK Drill counter-snare bounce!)
        snare_midi = mm.get("snare")
        if snare_midi is not None:
            if style == "uk_drill":
                # Signature UK Drill counter-snare ghosts on Bar 1 (0.375, 0.875) & Bar 2 (0.375, 0.625)
                drill_ghosts = [(0.375, 0.46), (0.625, 0.56)] if is_drill_bar2 else [(0.375, 0.42), (0.875, 0.48)]
                primary_snare_steps: set[int] = set()
                if is_odd_meter:
                    sn_base = [0,0,0,0, 0,0,0,0, 0,0,0,0, 1,0,0,0] if is_drill_bar2 else DRUM_PATTERNS[style].get(SNARE, [])
                    primary_snare_steps = {
                        i for i, b_hit in enumerate(_adapt_drum_hits_for_steps(sn_base, n_steps, drum="snare")) if b_hit
                    }
                used_g_steps: set[int] = set()
                for g_pos, g_vel in drill_ghosts:
                    if is_odd_meter:
                        g_step = _adapt_ghost_step(g_pos)
                        if g_step in primary_snare_steps and g_step >= 2:
                            g_step -= 2
                        if g_step in used_g_steps:
                            continue
                        used_g_steps.add(g_step)
                        eff_g_pos = g_step / float(n_steps)
                        g_dur = eff_step_bars * 0.85
                    else:
                        eff_g_pos = g_pos
                        g_dur = 0.0625 * bar_span * 0.85
                    notes.append({
                        "midi": snare_midi,
                        "time_bars": round(bar_base + eff_g_pos * bar_span, 5),
                        "duration_bars": round(g_dur, 5),
                        "velocity": g_vel,
                    })
            else:
                used_g_steps = set()
                for g_pos, g_vel in ghost_snares.get(style, []):
                    if is_odd_meter:
                        g_step = _adapt_ghost_step(g_pos)
                        if g_step in used_g_steps:
                            continue
                        used_g_steps.add(g_step)
                        eff_g_pos = g_step / float(n_steps)
                        swing_off = (swing_16 * (16.0 / float(n_steps))) if (g_step % 2 == 1) else 0.0
                        g_dur = eff_step_bars * 0.85
                    else:
                        eff_g_pos = g_pos
                        swing_off = swing_16 if int(round(g_pos * 16)) % 2 == 1 else 0.0
                        g_dur = 0.0625 * bar_span * 0.85
                    t_g = bar_base + (eff_g_pos + swing_off) * bar_span
                    if t_g >= bar_base + bar_span - 1e-5:
                        continue
                    notes.append({
                        "midi": snare_midi,
                        "time_bars": round(t_g, 5),
                        "duration_bars": round(min(g_dur, max(0.015625, bar_base + bar_span - t_g)), 5),
                        "velocity": g_vel,
                    })

    return _format_canonical_notes(notes), round(total_bars_count * bar_span, 5)


_MAX_OFFLINE_TAKE_CARRIERS = 256
_MAX_OFFLINE_TAKE_SLIDES = 128


def _finite_note_float(val: Any, field: str, default: float) -> float:
    if val is None:
        return default
    if isinstance(val, bool) or not isinstance(val, (int, float)):
        raise ValueError(f"take note {field} must be a finite number, got {val!r}")
    out = float(val)
    if not math.isfinite(out):
        raise ValueError(f"take note {field} must be finite, got {val!r}")
    return out


def _confine_wav_in_dir(dest_dir: Path | str, filename: str) -> tuple[Path, Path]:
    """Guard ``dest_dir`` via ``path_guard`` and enforce CodeQL-verifiable confinement for ``filename``."""
    guarded_dir = path_guard.guard_path(
        dest_dir,
        mode="write",
        purpose="variations output directory",
        allow_missing=True,
    )
    base_norm = os.path.normpath(str(guarded_dir))
    candidate = os.path.normpath(os.path.join(base_norm, filename))
    prefix = base_norm if base_norm.endswith(os.sep) else base_norm + os.sep
    if not candidate.startswith(prefix):
        raise ValueError(f"Audition WAV path escapes directory {base_norm!r}")
    guarded_wav = path_guard.guard_path(
        candidate,
        mode="write",
        purpose="variations audition WAV",
        allow_missing=True,
    )
    resolved_norm = os.path.normpath(str(guarded_wav))
    if not resolved_norm.startswith(prefix):
        raise ValueError(f"Resolved audition WAV path escapes directory {base_norm!r}")
    return guarded_dir, Path(resolved_norm)


def _synth_offline_take_wav(
    take: dict[str, Any],
    *,
    role: str,
    bars: int,
    dest_dir: Path,
    bpm: float = 124.0,
    beats_per_bar: float = 4.0,
    sample_rate: int = 44100,
) -> Path | None:
    """Synthesize a lightweight offline stereo 16-bit PCM WAV preview for a compose variation take."""
    notes = take.get("notes") or []
    if not notes:
        return None
    import numpy as np
    from .. import flp_preview

    role_map = {
        "bass_locked": "808",
        "countermelody": "lead",
        "harmony_pad": "pad",
        "drum_variation": "drums",
    }
    synth_role = role_map.get(role, "lead")
    eff_bpm = max(40.0, min(300.0, float(bpm)))
    sec_per_bar = float(beats_per_bar) * 60.0 / eff_bpm
    total_sec = min(12.0, max(1.0, float(bars) * sec_per_bar + 0.25))
    n_samples = max(sample_rate // 2, int(round(total_sec * sample_rate)))

    safe = re.sub(r"[^A-Za-z0-9._-]+", "_", str(take.get("label") or "take")).strip("._") or "take"
    tid = re.sub(r"[^A-Za-z0-9._-]+", "_", str(take.get("take_id") or "")).strip("._")
    seed_slug = re.sub(r"[^0-9A-Za-z_-]+", "_", str(take.get("seed", 0)))
    suffix = f"_{tid}" if tid else ""
    guarded_dir, wav_path = _confine_wav_in_dir(dest_dir, f"{safe}_s{seed_slug}{suffix}.wav")

    parsed_carriers: list[tuple[float, float, float, float, int]] = []
    parsed_slides: list[tuple[float, float, float]] = []
    for idx, n in enumerate(notes):
        if not isinstance(n, dict):
            continue
        t_bars = _finite_note_float(n.get("time_bars"), "time_bars", 0.0)
        d_bars = _finite_note_float(n.get("duration_bars"), "duration_bars", 0.25)
        midi_val = _finite_note_float(n.get("midi"), "midi", 60.0)
        vel_val = _finite_note_float(n.get("velocity"), "velocity", 0.8)
        t0 = max(0.0, t_bars) * sec_per_bar
        if t0 >= total_sec:
            continue
        if n.get("slide"):
            s_dur = max(0.015, min(total_sec, max(0.0, d_bars) * sec_per_bar))
            parsed_slides.append((t0, s_dur, midi_val))
        else:
            c_dur = max(0.03, min(total_sec, max(0.0, d_bars) * sec_per_bar))
            parsed_carriers.append((t0, c_dur, midi_val, vel_val, idx))

    if not parsed_carriers:
        return None

    parsed_carriers.sort(key=lambda item: item[0])
    carriers = parsed_carriers[:_MAX_OFFLINE_TAKE_CARRIERS]
    parsed_slides.sort(key=lambda item: item[0])
    slides_sorted = parsed_slides[:_MAX_OFFLINE_TAKE_SLIDES]
    slide_starts = [s[0] for s in slides_sorted]

    buf = np.zeros((n_samples, 2), dtype=np.float32)
    take_seed = int(take.get("seed") or 0)
    take_label = str(take.get("label") or role)
    for t0, dur_sec, midi_val, vel_val, idx in carriers:
        t1 = t0 + dur_sec
        attached_slides: list[dict[str, Any]] = []
        if slide_starts:
            lo = bisect.bisect_left(slide_starts, t0 - 1e-4)
            hi = bisect.bisect_left(slide_starts, t1)
            for s0, s_dur, s_midi in slides_sorted[lo:hi]:
                attached_slides.append({
                    "start_sec": s0,
                    "duration_sec": s_dur,
                    "target_midi": s_midi,
                })
        start_idx = max(0, int(round(t0 * sample_rate)))
        rem_samples = n_samples - start_idx
        if rem_samples <= 0:
            continue
        voice = flp_preview._synth_generator_voice(
            role=synth_role,
            midi=midi_val,
            duration_sec=dur_sec,
            velocity=vel_val,
            mod_x=128,
            release_byte=64,
            sr=sample_rate,
            note_start_sec=t0,
            slides=attached_slides,
            voice_seed=(take_seed * 1009 + idx) & 0x7FFFFFFF,
            channel_name=take_label,
            max_voice_samples=rem_samples,
        )
        copy_n = min(voice.shape[0], rem_samples)
        if copy_n > 0:
            buf[start_idx : start_idx + copy_n] += voice[:copy_n]

    # Consistent loudness normalization across roles (~-14 dBFS RMS, peak <= -3 dBFS, 0 clips).
    peak = float(np.max(np.abs(buf)))
    rms = float(np.sqrt(np.mean(buf.astype(np.float64) ** 2)))
    if peak > 1e-6 and rms > 1e-6:
        target_rms = 10.0 ** (-14.0 / 20.0)
        target_peak = 10.0 ** (-3.0 / 20.0)
        max_boost = 10.0 ** (32.0 / 20.0)
        peak_headroom = target_peak if synth_role == "drums" else (target_peak * 1.8)
        gain = min(target_rms / rms, peak_headroom / peak, max_boost)
        buf = (buf * np.float32(gain)).astype(np.float32)

    guarded_dir.mkdir(parents=True, exist_ok=True)
    ceiling_db = -1.5 if synth_role == "drums" else -3.0
    stereo = flp_preview._soft_clip_master(buf, ceiling_dbfs=ceiling_db, sr=sample_rate)
    flp_preview._write_stereo_wav_atomic(wav_path, stereo, sample_rate, overwrite=True)
    return wav_path.resolve()


def _snap_midi_to_pcs(midi: int, allowed_pcs: set[int]) -> int:
    """Snap a MIDI note to the nearest pitch whose pitch class lies inside `allowed_pcs`."""
    m = max(0, min(127, int(round(midi))))
    if not allowed_pcs or (m % 12) in allowed_pcs:
        return m
    for delta in (1, -1, 2, -2, 3, -3, 4, -4, 5, -5, 6, -6):
        cand = m + delta
        if 0 <= cand <= 127 and (cand % 12) in allowed_pcs:
            return cand
    return m


def _odd_meter_default_kicks(bars: int, beats_per_bar: float) -> list[dict[str, Any]]:
    """Build meter-aligned default kick onsets on exact 16th subdivisions for odd meters."""
    n_16 = max(4, int(round(float(beats_per_bar) * 4.0)))
    step_16 = 1.0 / float(n_16)
    s0 = 0
    s1 = max(2, min(n_16 - 4, int(round(n_16 * 0.375))))
    s2 = max(s1 + 2, min(n_16 - 2, int(round(n_16 * 0.625))))
    s3 = max(s2 + 1, n_16 - 2)
    slot_indices = sorted({s0, s1, s2, s3})
    out: list[dict[str, Any]] = []
    for b in range(max(1, int(bars))):
        for idx_s, s in enumerate(slot_indices):
            out.append({
                "midi": 36,
                "time_bars": round(b + s * step_16, 5),
                "duration_bars": round(step_16 * 0.9, 5),
                "velocity": 0.95 if idx_s == 0 else 0.86,
            })
    return out


def _reharmonize_chord_to_scale(
    ch: dict[str, Any],
    explicit_root_pc: int,
    scale_deg: list[int],
    scale_pcs: set[int],
) -> dict[str, Any]:
    """Project a detected bar chord onto the nearest strictly diatonic chord in the explicit key/scale."""
    ch_pcs = {int(pc) % 12 for pc in (ch.get("pcs") or ())}
    ch_root = int(ch.get("root_pc", explicit_root_pc)) % 12
    if ch_pcs and ch_pcs.issubset(scale_pcs) and ch_root in scale_pcs:
        return dict(ch)

    n_deg = len(scale_deg)
    best_score = -1e9
    best_chord: dict[str, Any] | None = None
    for d in range(n_deg):
        c_root = (explicit_root_pc + scale_deg[d]) % 12
        c_third = (explicit_root_pc + scale_deg[(d + 2) % n_deg]) % 12
        c_fifth = (explicit_root_pc + scale_deg[(d + 4) % n_deg]) % 12
        triad_pcs = list(dict.fromkeys((c_root, c_third, c_fifth)))
        iv3 = (c_third - c_root) % 12
        iv5 = (c_fifth - c_root) % 12
        if iv3 == 4 and iv5 == 7:
            qual, suf = "maj", ""
        elif iv3 == 3 and iv5 == 7:
            qual, suf = "min", "m"
        elif iv3 == 3 and iv5 == 6:
            qual, suf = "dim", "dim"
        elif iv3 == 4 and iv5 == 8:
            qual, suf = "aug", "aug"
        else:
            qual, suf = "min", "m"

        overlap = len(set(triad_pcs) & ch_pcs)
        root_dist = min((c_root - ch_root) % 12, (ch_root - c_root) % 12)
        score = (
            2.2 * overlap
            + (3.0 if c_root == ch_root else 0.0)
            - 0.25 * root_dist
            - (0.35 if qual == "dim" else 0.0)
        )
        if score > best_score:
            best_score = score
            best_chord = {
                "bar": int(ch.get("bar", 0)),
                "chord": f"{NOTE_NAMES[c_root]}{suf}",
                "root": NOTE_NAMES[c_root],
                "root_pc": c_root,
                "quality": qual,
                "pcs": sorted(triad_pcs),
                "score": round(float(ch.get("score", 0.0)), 3),
                "inferred": True,
            }
    assert best_chord is not None
    return best_chord


def _generate_compose_variations_explicit_key(
    *,
    role: str,
    count: int,
    source_notes: list[dict[str, Any]],
    kick_notes: list[dict[str, Any]] | None,
    bars: int,
    density: float,
    seed_base: int,
    call_bridge: Any,
    stage_notes_fn: Any,
    capture_fn: Any,
    target_channel: int | None,
    base_pattern: int | None,
    output_dir: str | Path | None,
    dry_run: bool,
    key: str | None,
    scale: str | None,
    beats_per_bar: float = 4.0,
) -> dict[str, Any]:
    """Generate compose variations honoring an explicit `key`/`scale` even when `source_notes` are given."""
    from .. import compose_context, variations

    if role not in variations.COMPOSE_ROLES:
        raise ValueError(f"role must be one of {', '.join(variations.COMPOSE_ROLES)}")
    count = variations._check_count(count)
    if isinstance(bars, bool) or not isinstance(bars, int) or not 1 <= bars <= 64:
        raise ValueError("bars must be an integer between 1 and 64")
    if isinstance(density, bool) or not isinstance(density, (int, float)) or not 0.05 <= float(density) <= 1.0:
        raise ValueError("density must be between 0.05 and 1.0")
    if base_pattern is not None and (isinstance(base_pattern, bool) or not isinstance(base_pattern, int) or base_pattern < 1):
        raise ValueError("base_pattern is a 1-based pattern number")
    max_input_notes = 8192
    if not isinstance(source_notes, (list, tuple)):
        raise ValueError("source_notes must be a list of note objects")
    if len(source_notes) > max_input_notes:
        raise ValueError(f"source_notes exceeds maximum of {max_input_notes} notes (got {len(source_notes)})")
    if kick_notes is not None:
        if not isinstance(kick_notes, (list, tuple)):
            raise ValueError("kick_notes must be a list of note objects")
        if len(kick_notes) > max_input_notes:
            raise ValueError(f"kick_notes exceeds maximum of {max_input_notes} notes (got {len(kick_notes)})")

    inferred_ctx = compose_context.analyze_musical_context(
        source_notes, bars=bars, beats_per_bar=beats_per_bar,
    )
    inferred_key = inferred_ctx.get("key") or {"root": "C", "root_pc": 0, "scale": "minor", "confidence": 0.0}
    inferred_label = f"{inferred_key.get('root', 'C')} {inferred_key.get('scale', 'minor')}"

    if key is not None and str(key).strip():
        eff_scale_hint = scale if (scale is not None and str(scale).strip()) else "minor"
        parsed = variations.default_context(key=key, scale=eff_scale_hint, bars=1)["key"]
        if scale is not None and str(scale).strip():
            # If caller explicitly passed both `key` (without mode) and `scale`, honor `scale` strictly.
            raw_s = str(scale).strip().lower()
            norm_s = raw_s if raw_s in SCALES else ("major" if raw_s.startswith("maj") else "minor")
            parsed = {**parsed, "scale": norm_s}
        explicit_key_info = {**parsed, "confidence": 1.0}
    else:
        raw_s = str(scale or "minor").strip().lower()
        norm_s = raw_s if raw_s in SCALES else ("major" if raw_s.startswith("maj") else "minor")
        explicit_key_info = {
            "root": inferred_key.get("root", "C"),
            "root_pc": int(inferred_key.get("root_pc", 0)),
            "scale": norm_s,
            "confidence": 1.0,
        }
    explicit_label = f"{explicit_key_info['root']} {explicit_key_info['scale']}"
    explicit_root_pc = int(explicit_key_info["root_pc"]) % 12
    explicit_scale_deg = SCALES.get(str(explicit_key_info["scale"]), SCALES["minor"])
    explicit_scale_pcs = {(explicit_root_pc + iv) % 12 for iv in explicit_scale_deg}

    norm_src = compose_context.normalize_notes(
        source_notes, beats_per_bar=beats_per_bar, include_slides=False,
    )
    inferred_root_pc = int(inferred_key.get("root_pc", 0)) % 12
    semitone_delta = ((explicit_root_pc - inferred_root_pc + 6) % 12) - 6
    transposed_src: list[dict[str, Any]] = []
    for n in norm_src:
        shifted = max(0, min(127, int(n["midi"]) + semitone_delta))
        snapped = _snap_midi_to_pcs(shifted, explicit_scale_pcs)
        transposed_src.append({**n, "midi": snapped})

    raw_chords = compose_context.detect_bar_chords(transposed_src, bars, explicit_key_info)
    chords = [
        _reharmonize_chord_to_scale(ch, explicit_root_pc, explicit_scale_deg, explicit_scale_pcs)
        for ch in raw_chords
    ]
    transposed_pitches = [n["midi"] for n in transposed_src]
    context: dict[str, Any] = {
        **inferred_ctx,
        "key": explicit_key_info,
        "chords": chords,
        "progression_summary": " | ".join(c["chord"] for c in chords),
        "pitch_range": {
            "min_midi": min(transposed_pitches) if transposed_pitches else None,
            "max_midi": max(transposed_pitches) if transposed_pitches else None,
            "median_midi": sorted(transposed_pitches)[len(transposed_pitches) // 2] if transposed_pitches else None,
        },
    }

    eff_kicks = kick_notes
    if eff_kicks is not None and abs(float(beats_per_bar) - 4.0) > 1e-6:
        eff_kicks = compose_context.normalize_notes(eff_kicks, beats_per_bar=beats_per_bar, include_slides=True)
    elif eff_kicks is None and role == "bass_locked" and abs(float(beats_per_bar) - 4.0) > 1e-6:
        eff_kicks = _odd_meter_default_kicks(bars, beats_per_bar)

    warnings: list[str] = []
    treatments = variations._ROLE_TREATMENTS[role]
    seen: set[tuple[tuple[int, int, int], ...]] = set()
    takes: list[dict[str, Any]] = []
    for i in range(count):
        seed = int(seed_base) + i
        dens = round(max(0.05, min(1.0, float(density) + variations._DENSITY_SPREAD[i])), 3)
        comp = compose_context.compose_companion(
            context,
            role=role,
            kick_notes=eff_kicks,
            drum_notes=source_notes if role == "drum_variation" else None,
            bars=bars,
            density=dens,
            seed=seed,
        )
        treatment = treatments[i % len(treatments)]
        rng = random.Random(seed * 7919)
        notes = variations._clean(variations._treat(comp["notes"], treatment, rng, bars), bars)
        if role != "drum_variation":
            notes = [{**n, "midi": _snap_midi_to_pcs(n["midi"], explicit_scale_pcs)} for n in notes]
        tries = 0
        while variations._fingerprint(notes) in seen and tries < 8:
            notes = variations._clean(variations._mutate(notes, rng), bars)
            if role != "drum_variation":
                notes = [{**n, "midi": _snap_midi_to_pcs(n["midi"], explicit_scale_pcs)} for n in notes]
            tries += 1
        seen.add(variations._fingerprint(notes))
        takes.append({
            "label": f"{role}_v{i + 1}",
            "seed": seed,
            "density": dens,
            "treatment": treatment,
            "notes": notes,
            "note_count": len(notes),
            "notes_preview": variations._notes_preview(notes),
            "channel": target_channel,
        })

    client = variations.as_client(call_bridge)
    staged = False
    out_dir = Path(output_dir).expanduser() if output_dir is not None else None
    if not dry_run and client is not None and stage_notes_fn is not None:
        staged = True
        created_patterns: list[int] = []
        seen_patterns: set[int] = set()
        try:
            for take in takes:
                name = take["label"]
                if base_pattern is not None:
                    res = client.call("patterns.clone", index=base_pattern, new_name=name)
                    pattern_index = res.get("new_index") if isinstance(res, dict) else None
                else:
                    res = client.call("patterns.create", name=name)
                    pattern_index = res.get("index") if isinstance(res, dict) else None
                if isinstance(res, dict) and res.get("ok") is False:
                    raise ValueError(f"FL failed to create pattern for {name}: {res.get('error') or res}")
                if isinstance(pattern_index, bool) or not isinstance(pattern_index, int) or pattern_index <= 0:
                    raise ValueError(f"FL didn't return a valid pattern index for {name}: {res}")
                if base_pattern is not None and pattern_index == base_pattern:
                    raise ValueError(f"FL returned base_pattern {base_pattern} for cloned take {name}: {res}")
                if pattern_index in seen_patterns:
                    raise ValueError(f"FL returned duplicate pattern index {pattern_index} for {name}: {res}")
                seen_patterns.add(pattern_index)
                created_patterns.append(pattern_index)
                take["pattern_index"] = pattern_index
                take["owned_pattern"] = True
                take["fl_cleared"] = False
                staged_res = stage_notes_fn(take["notes"], channel=target_channel, pattern=pattern_index)
                if isinstance(staged_res, dict) and staged_res.get("ok") is False:
                    warnings.append(f"Staging {name} failed: {staged_res.get('error')}")
                    continue
                take["audio_path"] = variations._capture(capture_fn, take, out_dir, warnings)
        except Exception:
            cleanup_errors: list[str] = []
            for p_idx in created_patterns:
                variations._safe_call(client, cleanup_errors, "patterns.clear", index=p_idx)
            raise
        first = takes[0].get("pattern_index")
        if first:
            variations._safe_call(client, warnings, "patterns.select", index=int(first))
    elif not dry_run and (client is None) != (stage_notes_fn is None):
        warnings.append("Staging needs both call_bridge and stage_notes_fn; takes were generated only.")
    elif dry_run and capture_fn is not None:
        warnings.append("dry_run: takes were not staged, so nothing was captured.")

    st = variations.get_takes_store()
    batch = st.register_batch(
        kind="compose",
        takes=takes,
        label=f"{role} x{count}",
        meta={
            "role": role,
            "bars": bars,
            "base_pattern": base_pattern,
            "target_channel": target_channel,
            "key": explicit_key_info["root"],
            "scale": explicit_key_info["scale"],
            "progression": context.get("progression_summary"),
        },
    )
    result: dict[str, Any] = {
        "ok": True,
        "batch_id": batch["batch_id"],
        "kind": "compose",
        "role": role,
        "count": count,
        "dry_run": dry_run,
        "staged": staged,
        "key": explicit_label,
        "key_source": "explicit",
        "progression": context.get("progression_summary"),
        "takes": batch["takes"],
        "console_takes": st.console_takes_payload(),
        "console": variations._console_meta(),
        "warnings": warnings,
        "next_steps": [
            f"Audition the takes, then keep one with fl_project(action='take_keep', args={{'take_id': '{batch['takes'][0]['take_id']}'}})."
        ],
    }
    if inferred_label != explicit_label:
        result["inferred_key_note"] = (
            f"Source notes suggest {inferred_label} (confidence {inferred_key.get('confidence', 0.0):.2f}); "
            f"honored explicit key {explicit_label}."
        )
    media = variations._media_for(batch["takes"], warnings)
    if media:
        result["_media"] = media
    return result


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
            Field(description="Chord quality from `gen_list_chord_qualities` or common alias (e.g. 'maj', 'min', 'm', 'm7', 'min7', 'maj7', 'maj9', 'sus2')."),
        ] = "maj",
        inversion: Annotated[
            int,
            Field(description="Chord inversion count bounded to -4..8 (0 = root position, 1 = first inversion, 2 = second inversion; negative drops top voices down)."),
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
        iv = _lookup_scale(scale)
        octaves = _int_range("octaves", octaves, 1, 10)
        notes: list[int] = []
        for o in range(octaves):
            for s in iv:
                notes.append(root_midi + s + 12 * o)
        notes.append(root_midi + 12 * octaves)
        return {"notes": notes}

    @tools.write("Write Chord Progression", destructive=True)
    def gen_emit_chord_progression(
        channel: Annotated[int | None, Field(description=_GenChannelDesc)] = 0,
        progression: Annotated[
            str | list[str],
            Field(description="Roman-numeral template from `gen_list_progressions` (e.g. 'I-V-vi-IV', 'i-bII', 'i9-VI7-iv9-V7'), a Roman numeral string with borrowed/secondary chords ('I-V/vi-vi-iv'), OR custom chord symbols as a list or delimited string (e.g. ['F#m9', 'Dmaj7', 'Bm9', 'C#7'], 'F#m9 - Dmaj7 - Bm9 - C#7', 'D/F#')."),
        ] = "I-V-vi-IV",
        root: Annotated[
            str,
            Field(description="Key root pitch with octave (e.g. 'C4', 'A3', 'F#3'). Also sets the register center for custom chord symbols."),
        ] = "C4",
        scale: Annotated[
            str,
            Field(description="Scale name from `gen_list_scales` matching the progression (e.g. 'major', 'minor', 'phrygian_dominant')."),
        ] = "major",
        chord_length_bars: Annotated[
            float,
            Field(description="Duration of each chord in project bars (default 1.0 = one bar per chord)."),
        ] = 1.0,
        octave_shift: Annotated[
            int,
            Field(description="Optional whole-octave transpose applied to all chords (e.g. -1 or +1; default 0)."),
        ] = 0,
        voice_lead: Annotated[
            bool,
            Field(description="If True (default), select smooth inversions minimizing average voice movement while keeping a clean bass anchor; set False for root-position voicings."),
        ] = True,
        comping: Annotated[
            Literal["block", "pop_pad", "rnb_syncopated", "arp_broken"],
            Field(description="Rhythmic comping style: 'block' (sustained chords), 'pop_pad' (lush breathing pad), 'rnb_syncopated' (syncopated Rhodes stabs), or 'arp_broken' (broken rolling chords)."),
        ] = "block",
        strum_ms: Annotated[
            float,
            Field(description="Optional upward strum spread between chord voices in milliseconds (0.0..120.0, default 0.0)."),
        ] = 0.0,
        humanize: Annotated[
            float,
            Field(description="Optional humanization amount (0.0..1.0, default 0.0) adding subtle timing and velocity variation."),
        ] = 0.0,
        bpm: Annotated[
            float,
            Field(description="Project tempo in BPM used to convert `strum_ms` into bar offsets (default 120.0)."),
        ] = 120.0,
        beats_per_bar: Annotated[
            float,
            Field(description="Quarter-note beats per bar for odd-meter bar alignment (4.0 = 4/4, 5.0 = 5/4, 3.5 = 7/8, 3.0 = 6/8 or 3/4; default 4.0)."),
        ] = 4.0,
        seed: Annotated[
            int | None,
            Field(description="Optional integer seed for reproducible `humanize` micro-timing/velocity variation."),
        ] = None,
        pattern: Annotated[int | None, Field(description=_GenPatternDesc)] = None,
        clear_first: Annotated[bool, Field(description=_GenClearDesc)] = True,
        dry_run: Annotated[
            bool,
            Field(description="If True, return the generated voice-led notes offline without connecting to FL Studio; False (default) writes to the Piano Roll."),
        ] = False,
    ) -> dict[str, Any]:
        """Generate a voice-led Roman-numeral or custom chord progression and write it into a Piano Roll (or preview offline with `dry_run=True`).

        Supports built-in templates, borrowed/secondary Roman numerals (`bII`, `bVI`, `iv`, `V/vi`),
        and custom chord symbol lists/strings (`F#m9`, `Dmaj7`, `Bm9`, `C#7`, `7alt`, `sus2`, `sus4`,
        `add9`, `dim`, slash chords `D/F#`), with minimal voice leading, comping styles, strumming,
        and humanization. Defaults to `clear_first=True`; verify via `piano_roll_read`.
        """
        chord_length_bars = _finite_range("chord_length_bars", chord_length_bars, 0.25, 32.0)
        strum_ms = _finite_range("strum_ms", strum_ms, 0.0, 250.0)
        humanize = _finite_range("humanize", humanize, 0.0, 1.0)
        eff_bpm = _finite_range("bpm", bpm, 20.0, 400.0)
        beats_per_bar = _finite_range("beats_per_bar", beats_per_bar, 1.0, 16.0)
        octave_shift = _int_range("octave_shift", octave_shift, -5, 5)

        root_midi = _parse_root(root) + 12 * octave_shift
        resolved = _resolve_progression(progression, root_midi, scale)
        voicings = _voice_lead_progression(resolved, center_midi=root_midi, voice_lead=voice_lead)

        sec_per_bar = beats_per_bar * 60.0 / eff_bpm
        strum_bars = (float(strum_ms) / 1000.0) / sec_per_bar if strum_ms > 0 else 0.0
        rnd = random.Random(seed)
        is_odd_meter = abs(beats_per_bar - 4.0) > 1e-6
        n_eighths_bar = max(2, int(round(beats_per_bar * 2.0)))

        notes: list[dict[str, Any]] = []
        t = 0.0

        def _emit_strike(voicing_notes: list[int], start_t: float, dur: float, base_vel: float) -> None:
            ordered = sorted(voicing_notes)
            n_voices = len(ordered)
            for v_idx, pitch in enumerate(ordered):
                # Subtle piano voicing contour: firm bass, balanced inner voices, singing top voice
                if v_idx == 0:
                    v_bias = 0.04
                elif v_idx == n_voices - 1:
                    v_bias = 0.03
                else:
                    v_bias = -0.03
                jitter_t = rnd.uniform(-0.006, 0.006) * humanize if humanize > 0 else 0.0
                jitter_v = rnd.uniform(-0.10, 0.10) * humanize if humanize > 0 else 0.0
                note_t = max(0.0, start_t + v_idx * strum_bars + jitter_t)
                note_d = max(0.03125, dur - v_idx * strum_bars * 0.5)
                notes.append({
                    "midi": pitch,
                    "time_bars": note_t,
                    "duration_bars": note_d,
                    "velocity": max(0.15, min(1.0, base_vel + v_bias + jitter_v)),
                })

        for voicing in voicings:
            bass = voicing[0]
            upper = voicing[1:] if len(voicing) > 1 else voicing
            if comping == "block":
                _emit_strike(voicing, t, chord_length_bars * 0.98, 0.78)
            elif comping == "pop_pad":
                # Warm sustained bass + gently breathing pad re-articulation on an integer 1/8 beat
                _emit_strike([bass], t, chord_length_bars * 0.98, 0.76)
                if is_odd_meter:
                    total_e = max(2, int(round(chord_length_bars * n_eighths_bar)))
                    split_e = (total_e + 1) // 2
                    split_frac = split_e / float(total_e)
                else:
                    split_frac = 0.5
                _emit_strike(upper, t, chord_length_bars * split_frac * 0.96, 0.70)
                if chord_length_bars >= 0.5 and split_frac < 1.0 - 1e-6:
                    _emit_strike(
                        upper,
                        t + chord_length_bars * split_frac,
                        chord_length_bars * (1.0 - split_frac) * 0.94,
                        0.64,
                    )
            elif comping == "rnb_syncopated":
                # Neo-soul / R&B syncopated Rhodes: downbeat + mid-bar push + late-bar pickup
                _emit_strike([bass], t, chord_length_bars * 0.96, 0.82)
                if not is_odd_meter:
                    hits = (
                        (0.0, 0.34, 0.80),
                        (0.375, 0.22, 0.68),
                        (0.75, 0.22, 0.74),
                    )
                else:
                    e = 1.0 / float(n_eighths_bar)
                    mid_idx = max(1, (n_eighths_bar - 1) // 2)
                    late_idx = max(mid_idx + 1, n_eighths_bar - 2) if n_eighths_bar >= 4 else mid_idx
                    hits_list = [(0.0, max(e, (mid_idx - 0.15) * e), 0.80)]
                    if mid_idx < n_eighths_bar:
                        dur_m = max(e * 0.8, ((late_idx - mid_idx) - 0.15) * e) if late_idx > mid_idx else max(e * 0.8, (1.0 - mid_idx * e) * 0.9)
                        hits_list.append((mid_idx * e, min(dur_m, max(0.05, 1.0 - mid_idx * e - 0.02)), 0.68))
                    if late_idx > mid_idx and late_idx < n_eighths_bar:
                        hits_list.append((late_idx * e, max(0.05, (1.0 - late_idx * e) * 0.9), 0.74))
                    hits = tuple(hits_list)
                for h_off, h_dur, h_vel in hits:
                    _emit_strike(upper, t + h_off * chord_length_bars, h_dur * chord_length_bars, h_vel)
            elif comping == "arp_broken":
                # Sustained bass anchor with broken rolling upper voices
                _emit_strike([bass], t, chord_length_bars * 0.96, 0.80)
                arp_pool = list(upper) + (list(reversed(upper[1:-1])) if len(upper) > 2 else [])
                steps = max(2, int(round(chord_length_bars * n_eighths_bar))) if is_odd_meter else max(4, int(round(chord_length_bars * 8)))
                step_d = chord_length_bars / steps
                for s_idx in range(steps):
                    pitch = arp_pool[s_idx % len(arp_pool)]
                    accent = 0.80 if s_idx % 2 == 0 else 0.66
                    jitter_t = rnd.uniform(-0.005, 0.005) * humanize if humanize > 0 else 0.0
                    jitter_v = rnd.uniform(-0.08, 0.08) * humanize if humanize > 0 else 0.0
                    notes.append({
                        "midi": pitch,
                        "time_bars": max(0.0, t + s_idx * step_d + jitter_t),
                        "duration_bars": step_d * 0.92,
                        "velocity": max(0.15, min(1.0, accent + jitter_v)),
                    })
            else:
                raise ValueError(f"unknown comping style: {comping!r}")
            t += chord_length_bars

        formatted = _format_canonical_notes(notes)
        moves = [
            _voice_distance(a, b)
            for a, b in zip(voicings, voicings[1:])
        ]
        avg_move = round(sum(moves) / len(moves), 3) if moves else 0.0

        if dry_run:
            return {
                "ok": True,
                "dry_run": True,
                "chords": [c["symbol"] for c in resolved],
                "voicings": voicings,
                "voice_lead": voice_lead,
                "comping": comping,
                "beats_per_bar": float(beats_per_bar),
                "avg_voice_movement_semitones": avg_move,
                "bars": round(t, 5),
                "note_count": len(formatted),
                "notes": formatted,
            }

        return _emit_notes_to_piano_roll(formatted, clear_first=clear_first,
                                         channel=channel, pattern=pattern)

    @tools.write("Write Scale Melody", destructive=True)
    def gen_emit_melody(
        channel: Annotated[int | None, Field(description=_GenChannelDesc)] = 0,
        root: Annotated[
            str,
            Field(description="Scale root pitch with octave (e.g. 'A4', 'C4')."),
        ] = "C4",
        scale: Annotated[
            str,
            Field(description="Scale name from `gen_list_scales` (e.g. 'minor', 'minor_pent', 'dorian', 'phrygian_dominant')."),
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
        form: Annotated[
            Literal["ABAC", "AAB", "ABAB"],
            Field(description="Phrase motif structure across 4-bar cycles: 'ABAC' (call/answer/return/cadence, default), 'AAB', or 'ABAB'."),
        ] = "ABAC",
        progression: Annotated[
            str | list[str] | None,
            Field(description="Optional chord progression (template or custom chord list) so strong beats target each bar's chord tones."),
        ] = None,
        beats_per_bar: Annotated[
            float,
            Field(description="Quarter-note beats per bar for odd-meter alignment (4.0 = 4/4, 5.0 = 5/4, 3.5 = 7/8, 3.0 = 6/8 or 3/4; default 4.0)."),
        ] = 4.0,
        pattern: Annotated[int | None, Field(description=_GenPatternDesc)] = None,
        clear_first: Annotated[bool, Field(description=_GenClearDesc)] = True,
        dry_run: Annotated[
            bool,
            Field(description="If True, return the generated motif melody offline without connecting to FL Studio; False (default) writes to the Piano Roll."),
        ] = False,
    ) -> dict[str, Any]:
        """Generate an ABAC/AAB motif-structured in-key melody with chord-tone anchors, rhythmic rests, and non-overlapping monophonic durations.

        Use to sketch an instant singable melody idea (supply `seed` to reproduce or `dry_run=True`
        for offline `.flp` workflows). Defaults to `clear_first=True`; verify with `piano_roll_read`.
        """
        scale_deg = _lookup_scale(scale)
        length_bars = _finite_range("length_bars", length_bars, 0.25, 256.0)
        note_duration_bars = _finite_range("note_duration_bars", note_duration_bars, 1.0 / 64.0, 4.0)
        eff_oct = _int_range("octave_range", octave_range, 1, 6)
        beats_per_bar = _finite_range("beats_per_bar", beats_per_bar, 1.0, 16.0)
        is_odd_meter = abs(beats_per_bar - 4.0) > 1e-6

        rnd = random.Random(seed)
        root_midi = _parse_root(root)
        pool = sorted({root_midi + s + 12 * o for o in range(eff_oct) for s in scale_deg})
        root_pc = root_midi % 12
        scale_pcs = {(root_pc + s) % 12 for s in scale_deg}
        pool_lo = pool[0]
        pool_hi = pool[-1]

        # Chord-tone pitch classes per bar (from explicit progression or tonic/subdominant/dominant triad cycles)
        bar_chord_pcs: list[set[int]] = []
        if progression is not None:
            resolved_chords = _resolve_progression(progression, root_midi, scale)
            for ch in resolved_chords:
                bar_chord_pcs.append({(ch["root_pc"] + iv) % 12 for iv in ch["intervals"][:4]})
        else:
            n_deg = len(scale_deg)
            for deg_idx in (0, min(5, n_deg - 1), min(3, n_deg - 1), min(4, n_deg - 1)):
                triad_pcs = {
                    (root_pc + scale_deg[(deg_idx + step) % n_deg]) % 12
                    for step in (0, 2, 4)
                }
                bar_chord_pcs.append(triad_pcs)

        def _bar_pitch_pool(chord_pcs: set[int]) -> list[int]:
            # Merge each bar's actual chord tones into that bar's pitch pool so secondary
            # dominants (e.g. C#7 over F#m9 | Dmaj7 | Bm9 | C#7) can sing their leading tone (E#).
            extra = {
                m for m in range(max(0, pool_lo), min(128, pool_hi + 1))
                if (m % 12) in chord_pcs
            }
            return sorted(set(pool) | extra)

        def _snap_idx(target_idx: int, chord_pcs: set[int], *, prefer_chord: bool) -> int:
            idx = max(0, min(len(pool) - 1, target_idx))
            if not prefer_chord or (pool[idx] % 12) in chord_pcs:
                return idx
            for delta in (1, -1, 2, -2, 3, -3):
                cand = idx + delta
                if 0 <= cand < len(pool) and (pool[cand] % 12) in chord_pcs:
                    return cand
            return idx

        def _snap_midi_in_bar(
            target_idx: int,
            chord_pcs: set[int],
            bar_pool: list[int],
            *,
            prefer_chord: bool,
            favor_chromatic: bool = False,
        ) -> int:
            idx = max(0, min(len(pool) - 1, target_idx))
            target_midi = pool[idx]
            chromatic_chord_pcs = chord_pcs - scale_pcs
            if favor_chromatic and chromatic_chord_pcs:
                chrom_cands = [m for m in bar_pool if (m % 12) in chromatic_chord_pcs]
                if chrom_cands:
                    best_chrom = min(chrom_cands, key=lambda m: (abs(m - target_midi), m))
                    if abs(best_chrom - target_midi) <= 5:
                        return best_chrom
            if not prefer_chord:
                return min(bar_pool, key=lambda m: (abs(m - target_midi), m))
            chord_cands = [m for m in bar_pool if (m % 12) in chord_pcs]
            if not chord_cands:
                return target_midi
            return min(
                chord_cands,
                key=lambda m: (
                    abs(m - target_midi) - (0.35 if (m % 12) in chromatic_chord_pcs else 0.0),
                    m,
                ),
            )

        # Rhythmic motif cells (onset, dur) inside a 1-bar frame, each leaving >= 30% rhythmic breathing room
        if is_odd_meter:
            n_eighths = max(2, int(round(beats_per_bar * 2.0)))
            e = 1.0 / float(n_eighths)

            def _cell_from_slots(slots: list[int]) -> list[tuple[float, float]]:
                out_cell: list[tuple[float, float]] = []
                uniq = sorted({s for s in slots if 0 <= s < n_eighths})
                if not uniq:
                    uniq = [0]
                for idx_s, s in enumerate(uniq):
                    nxt_s = uniq[idx_s + 1] if idx_s + 1 < len(uniq) else n_eighths
                    gap_e = max(1, nxt_s - s)
                    dur_e = min(gap_e * 0.78, 1.6) * e
                    out_cell.append((round(s * e, 5), round(min(dur_e, max(0.03125, 1.0 - s * e - 0.01)), 5)))
                return out_cell

            if n_eighths == 7:  # 7/8 (2+2+3 and 3+2+2)
                cells = [
                    _cell_from_slots([0, 2, 4, 5]),
                    _cell_from_slots([0, 1, 3, 5]),
                    _cell_from_slots([0, 2, 3, 5]),
                ]
            elif n_eighths == 10:  # 5/4 (3+2 and 2+3)
                cells = [
                    _cell_from_slots([0, 2, 4, 6, 8]),
                    _cell_from_slots([0, 1, 3, 6, 8]),
                    _cell_from_slots([0, 2, 5, 7]),
                ]
            elif n_eighths == 6:  # 6/8 or 3/4 (3+3)
                cells = [
                    _cell_from_slots([0, 2, 3, 5]),
                    _cell_from_slots([0, 1, 3, 4]),
                    _cell_from_slots([0, 3, 4]),
                ]
            else:
                step_stride = max(1, n_eighths // 4)
                cells = [
                    _cell_from_slots(list(range(0, n_eighths, step_stride))),
                    _cell_from_slots([0, *[i for i in range(1, n_eighths, step_stride)]]),
                ]
        elif note_duration_bars <= 0.15:
            cells = [
                [(0.0, 0.125), (0.125, 0.125), (0.25, 0.1875), (0.5, 0.125), (0.625, 0.125)],
                [(0.0, 0.1875), (0.25, 0.125), (0.375, 0.125), (0.625, 0.1875)],
                [(0.125, 0.125), (0.25, 0.125), (0.375, 0.1875), (0.625, 0.125)],
            ]
        elif note_duration_bars >= 0.4:
            cells = [
                [(0.0, 0.35), (0.5, 0.25)],
                [(0.0, 0.25), (0.375, 0.30)],
            ]
        else:
            cells = [
                [(0.0, 0.1875), (0.25, 0.125), (0.375, 0.22), (0.625, 0.15)],
                [(0.0, 0.22), (0.375, 0.125), (0.5, 0.20)],
                [(0.0, 0.125), (0.25, 0.22), (0.5, 0.125), (0.625, 0.18)],
                [(0.125, 0.125), (0.25, 0.22), (0.5, 0.22)],
            ]

        motif_rhythm_a = rnd.choice(cells)
        motif_rhythm_b = rnd.choice([c for c in cells if c != motif_rhythm_a] or cells)

        # Build an expressive Motif A contour in scale-index offsets
        contour_shapes = [
            [0, 1, 2, 1, 0],
            [0, 2, 1, 3, 2],
            [2, 1, 0, 2, 1],
            [0, 1, 3, 2, 1],
        ]
        contour_a = rnd.choice(contour_shapes)
        anchor_base = _snap_idx(min(len(pool) - 1, max(0, len(pool) // 3)), bar_chord_pcs[0], prefer_chord=True)

        form_map = {
            "ABAC": ("A", "B", "A", "C"),
            "AAB":  ("A", "A", "B", "C"),
            "ABAB": ("A", "B", "A", "B"),
        }
        phrase_slots = form_map[form]
        num_bars = max(1, int(math.ceil(length_bars)))
        raw_notes: list[dict[str, Any]] = []

        for b in range(num_bars):
            slot = phrase_slots[b % len(phrase_slots)]
            chord_pcs = bar_chord_pcs[b % len(bar_chord_pcs)]
            bar_pool = _bar_pitch_pool(chord_pcs)
            has_chromatic_chord = bool(chord_pcs - scale_pcs)
            if slot == "A":
                rhythm = motif_rhythm_a
                offsets = contour_a
                shift = 0
            elif slot == "B":
                rhythm = motif_rhythm_b
                offsets = [o + (1 if k % 2 == 0 else -1) for k, o in enumerate(contour_a)]
                shift = rnd.choice([-1, 1])
            else:  # C: melodic peak in first half then cadential resolution back to tonic/chord tone
                rhythm = motif_rhythm_a[:-1] + [(motif_rhythm_a[-1][0], min(0.22, motif_rhythm_a[-1][1]))]
                offsets = [o + 2 for o in contour_a[: max(1, len(contour_a) - 2)]] + [1, 0]
                shift = 0

            for k, (rel_t, rel_d) in enumerate(rhythm):
                abs_t = b + rel_t
                if abs_t >= length_bars - 1e-5:
                    break
                is_strong = (abs(rel_t % 0.5) < 0.02) or (k == 0) or (slot == "C" and k == len(rhythm) - 1)
                raw_idx = anchor_base + shift + offsets[k % len(offsets)]
                if slot == "C" and k == len(rhythm) - 1:
                    # Resolve cadence cleanly to tonic or bar chord tone (including leading tone on V7)
                    note_midi = _snap_midi_in_bar(
                        anchor_base,
                        chord_pcs if has_chromatic_chord else ({root_pc} | chord_pcs),
                        bar_pool,
                        prefer_chord=True,
                        favor_chromatic=has_chromatic_chord,
                    )
                else:
                    note_midi = _snap_midi_in_bar(
                        raw_idx,
                        chord_pcs,
                        bar_pool,
                        prefer_chord=is_strong,
                        favor_chromatic=has_chromatic_chord and (k == len(rhythm) - 2 or k == 0),
                    )

                vel = 0.86 if is_strong else round(rnd.uniform(0.66, 0.78), 3)
                if k == len(rhythm) - 1:
                    vel = round(max(0.58, vel - 0.06), 3)
                raw_notes.append({
                    "midi": note_midi,
                    "time_bars": round(abs_t, 5),
                    "duration_bars": round(min(rel_d, length_bars - abs_t), 5),
                    "velocity": vel,
                })

        # Strictly enforce non-overlapping monophonic durations
        raw_notes.sort(key=lambda item: item["time_bars"])
        for i in range(len(raw_notes)):
            t_cur = raw_notes[i]["time_bars"]
            max_end = raw_notes[i + 1]["time_bars"] - 0.015625 if i + 1 < len(raw_notes) else length_bars
            allowed_dur = max(0.03125, max_end - t_cur)
            raw_notes[i]["duration_bars"] = round(min(raw_notes[i]["duration_bars"], allowed_dur), 5)

        formatted = _format_canonical_notes(raw_notes)
        active_span = sum(n["duration_bars"] for n in formatted)
        rest_ratio = round(max(0.0, 1.0 - active_span / max(1e-6, float(length_bars))), 3)

        if dry_run:
            return {
                "ok": True,
                "dry_run": True,
                "scale": scale,
                "root": root,
                "form": form,
                "beats_per_bar": float(beats_per_bar),
                "bars": float(length_bars),
                "rest_ratio": rest_ratio,
                "note_count": len(formatted),
                "notes": formatted,
            }

        return _emit_notes_to_piano_roll(formatted, clear_first=clear_first,
                                         channel=channel, pattern=pattern)

    @tools.write("Write Bassline", destructive=True)
    def gen_emit_bassline(
        channel: Annotated[int | None, Field(description=_GenChannelDesc)] = 0,
        progression: Annotated[
            str | list[str],
            Field(description="Roman-numeral progression from `gen_list_progressions` or custom chord list/string (e.g. 'i-VII-VI-V', ['F#m9', 'Dmaj7', 'Bm9', 'C#7']) whose roots/slash-basses the bass follows."),
        ] = "i-VII-VI-V",
        root: Annotated[
            str,
            Field(description="Low-register root pitch with octave (e.g. 'C2', 'A1', 'F2')."),
        ] = "C2",
        scale: Annotated[
            str,
            Field(description="Scale name from `gen_list_scales` matching the harmonic progression (e.g. 'minor', 'major', 'phrygian_dominant')."),
        ] = "minor",
        bar_length: Annotated[
            float,
            Field(description="Duration spent on each chord degree in project bars (default 1.0; match `chord_length_bars` used in `gen_emit_chord_progression`)."),
        ] = 1.0,
        pattern_style: Annotated[
            Literal[
                "root", "octaves", "walking", "eighths",
                "808_trap", "808_uk_drill", "offbeat_house", "rolling_16th", "dnb_2step", "acid_303",
            ],
            Field(description="Bass style: 'root', 'octaves', 'walking' (100% in-key diatonic walk + approach), 'eighths', '808_trap', '808_uk_drill' (FL native slide=True octave/fifth glides), 'offbeat_house', 'rolling_16th', 'dnb_2step', or 'acid_303'."),
        ] = "octaves",
        seed: Annotated[
            int | None,
            Field(description="Optional integer random seed for reproducible acid/groove nuances."),
        ] = None,
        beats_per_bar: Annotated[
            float,
            Field(description="Quarter-note beats per bar for odd-meter alignment (4.0 = 4/4, 5.0 = 5/4, 3.5 = 7/8, 3.0 = 6/8 or 3/4; default 4.0)."),
        ] = 4.0,
        pattern: Annotated[int | None, Field(description=_GenPatternDesc)] = None,
        clear_first: Annotated[bool, Field(description=_GenClearDesc)] = True,
        dry_run: Annotated[
            bool,
            Field(description="If True, return the generated bass notes offline without connecting to FL Studio; False (default) writes to the Piano Roll."),
        ] = False,
    ) -> dict[str, Any]:
        """Generate an in-key genre-authentic bassline following a progression's roots/slash basses and write it into a Piano Roll (or preview offline with `dry_run=True`).

        Pair with `gen_emit_chord_progression` using matching `progression`, `scale`, and
        `bar_length`. Supports diatonic walking bass (0 out-of-key notes in every major/minor key),
        trap/UK Drill 808s with FL native `slide=True` glides, house/techno/DnB, and acid 303.
        Defaults to `clear_first=True`; verify with `piano_roll_read`.
        """
        scale_deg = _lookup_scale(scale)
        bar_length = _finite_range("bar_length", bar_length, 0.25, 32.0)
        beats_per_bar = _finite_range("beats_per_bar", beats_per_bar, 1.0, 16.0)
        is_odd_meter = abs(beats_per_bar - 4.0) > 1e-6
        n_eighths_bar = max(2, int(round(beats_per_bar * 2.0)))
        n_16ths_bar = max(4, int(round(beats_per_bar * 4.0)))

        root_midi = _parse_root(root)
        root_pc = root_midi % 12
        scale_pcs = {(root_pc + iv) % 12 for iv in scale_deg}
        scale_pitches = sorted({
            root_midi + s + 12 * o
            for o in (-1, 0, 1, 2)
            for s in scale_deg
            if 24 <= root_midi + s + 12 * o <= 64
        })
        resolved = _resolve_progression(progression, root_midi, scale)
        is_808_sub = pattern_style in ("808_uk_drill", "808_trap")

        def _bass_note_for(ch: dict[str, Any]) -> int:
            pc = int(ch["bass_pc"])
            if is_808_sub:
                # Fold 808 sub roots strictly into the sub sweet spot MIDI 28..40 (E1..E2, ~41–82 Hz).
                cands = [m for m in range(28, 41) if m % 12 == pc]
                target = max(28, min(40, root_midi))
                return min(cands, key=lambda m: (abs(m - target), m))
            base = (root_midi // 12) * 12 + pc
            # Fold comfortably around root_midi (sub/bass register)
            while base < max(28, root_midi - 4):
                base += 12
            while base > root_midi + 11:
                base -= 12
            return base

        def _musical_808_slide_target(
            carrier_midi: int,
            chord_spec: dict[str, Any],
            next_root: int,
            *,
            prefer_up: bool = True,
        ) -> int:
            """Choose a consonant 808 slide target (+12, +7, or chord tone; never dissonant +13st/+11st)."""
            chord_pcs = {(int(chord_spec["root_pc"]) + iv) % 12 for iv in chord_spec["intervals"][:4]}
            consonant_intervals = (12, 7, 5, 4, 3, -5, -7, -12)
            for cand in (next_root, next_root + 12, next_root - 12):
                diff = cand - carrier_midi
                if 28 <= cand <= 60 and diff in consonant_intervals and (
                    (diff > 0) == prefer_up or abs(diff) in (5, 7, 12)
                ):
                    return cand
            preferred_order = (12, 7, 5, 4, 3) if prefer_up else (-12, -5, -7, 7, 12)
            for iv in preferred_order:
                cand = carrier_midi + iv
                if 28 <= cand <= 60 and (iv in (12, -12, 7, -5) or (cand % 12) in chord_pcs):
                    return cand
            return min(60, carrier_midi + 12)

        def _in_scale_step(start_midi: int, step_delta: int) -> int:
            if not scale_pitches:
                return start_midi
            closest_i = min(range(len(scale_pitches)), key=lambda idx: abs(scale_pitches[idx] - start_midi))
            target_i = max(0, min(len(scale_pitches) - 1, closest_i + step_delta))
            return scale_pitches[target_i]

        def _approach_note(cur_midi: int, next_midi: int) -> int:
            # Prefer a half-step (chromatic) approach when it lies inside the scale (0 out-of-key notes!),
            # otherwise use the nearest diatonic scale neighbor to next_midi.
            direction = 1 if next_midi >= cur_midi else -1
            preferred = [next_midi - direction, next_midi + direction]
            for cand in preferred:
                if (cand % 12) in scale_pcs and cand != cur_midi and 24 <= cand <= 64:
                    return cand
            cands = [p for p in scale_pitches if p != next_midi and p != cur_midi]
            if not cands:
                return cur_midi
            return min(cands, key=lambda p: (abs(p - next_midi), 0 if (next_midi - p) * direction > 0 else 1))

        bass_roots = [_bass_note_for(ch) for ch in resolved]
        notes: list[dict[str, Any]] = []
        t = 0.0

        for idx, r in enumerate(bass_roots):
            next_r = bass_roots[(idx + 1) % len(bass_roots)]
            if pattern_style == "root":
                notes.append({"midi": r, "time_bars": t, "duration_bars": bar_length * 0.96, "velocity": 0.88})

            elif pattern_style == "octaves":
                if is_odd_meter:
                    mid_e = (n_eighths_bar + 1) // 2
                    mid_frac = mid_e / float(n_eighths_bar)
                    notes.append({
                        "midi": r,
                        "time_bars": t,
                        "duration_bars": bar_length * mid_frac * 0.94,
                        "velocity": 0.86,
                    })
                    notes.append({
                        "midi": r + 12,
                        "time_bars": t + bar_length * mid_frac,
                        "duration_bars": bar_length * (1.0 - mid_frac) * 0.94,
                        "velocity": 0.78,
                    })
                else:
                    for i in range(2):
                        notes.append({
                            "midi": r + (12 if i else 0),
                            "time_bars": t + i * bar_length / 2.0,
                            "duration_bars": (bar_length / 2.0) * 0.94,
                            "velocity": 0.86 if i == 0 else 0.78,
                        })

            elif pattern_style == "walking":
                # Strict diatonic walking bass (root -> diatonic steps -> approach to next root)
                b1 = r if (r % 12) in scale_pcs else _in_scale_step(r, 0)
                go_up = next_r >= b1
                if not is_odd_meter:
                    b2 = _in_scale_step(b1, 2 if go_up else -1)
                    b3 = _in_scale_step(b1, 4 if go_up else -2)
                    b4 = _approach_note(b3, next_r)
                    walk_pitches = [b1, b2, b3, b4]
                    step_span = bar_length / 4.0
                    for step_i, pitch in enumerate(walk_pitches):
                        notes.append({
                            "midi": pitch,
                            "time_bars": t + step_i * step_span,
                            "duration_bars": step_span * 0.92,
                            "velocity": 0.86 if step_i == 0 else (0.78 if step_i == 2 else 0.74),
                        })
                else:
                    # Place every walking beat strictly on an integer 1/8 subdivision of the bar
                    # (e.g. 7/8 -> eighths [0, 2, 4, 6] = 2+2+2+1; 5/4 -> [0, 2, 4, 6, 8]; 3/4 -> [0, 2, 4]).
                    eighth_slots = list(range(0, n_eighths_bar, 2))
                    n_walk = len(eighth_slots)
                    step_pattern = (0, 2, 4, 3, 5, 4, 2) if go_up else (0, -1, -2, -1, -3, -2, -1)
                    walk_pitches = [b1]
                    for w_i in range(1, max(1, n_walk - 1)):
                        walk_pitches.append(_in_scale_step(b1, step_pattern[w_i % len(step_pattern)]))
                    if n_walk >= 2:
                        walk_pitches.append(_approach_note(walk_pitches[-1], next_r))
                    for step_i, (e_slot, pitch) in enumerate(zip(eighth_slots, walk_pitches)):
                        next_slot = eighth_slots[step_i + 1] if step_i + 1 < n_walk else n_eighths_bar
                        onset = t + (e_slot / float(n_eighths_bar)) * bar_length
                        dur = ((next_slot - e_slot) / float(n_eighths_bar)) * bar_length * 0.92
                        notes.append({
                            "midi": pitch,
                            "time_bars": onset,
                            "duration_bars": dur,
                            "velocity": 0.86 if step_i == 0 else (0.78 if step_i == 2 else 0.74),
                        })

            elif pattern_style == "eighths":
                n_steps_8 = n_eighths_bar if is_odd_meter else 8
                step_8 = bar_length / float(n_steps_8)
                for i in range(n_steps_8):
                    notes.append({
                        "midi": r,
                        "time_bars": t + i * step_8,
                        "duration_bars": step_8 * 0.9,
                        "velocity": 0.86 if i % 2 == 0 else 0.70,
                    })

            elif pattern_style == "808_trap":
                # Half-time trap 808 locked to kick bounce with musical octave/fifth slide tail
                if not is_odd_meter:
                    hits = (
                        (0.0, 0.35, r, 0.95),
                        (0.375, 0.23, r, 0.85),
                        (0.8125, 0.175, r, 0.88),
                    )
                    for h_off, h_dur, pitch, vel in hits:
                        notes.append({
                            "midi": pitch,
                            "time_bars": t + h_off * bar_length,
                            "duration_bars": h_dur * bar_length,
                            "velocity": vel,
                        })
                    if idx % 2 == 1:
                        s_target = _musical_808_slide_target(r, resolved[idx], next_r, prefer_up=True)
                        notes.append({
                            "midi": s_target,
                            "time_bars": t + 0.875 * bar_length,
                            "duration_bars": 0.095 * bar_length,
                            "velocity": 0.84,
                            "slide": True,
                        })
                else:
                    step_16 = bar_length / float(n_16ths_bar)
                    s0 = 0
                    s1 = max(2, min(n_16ths_bar - 4, int(round(n_16ths_bar * 0.375))))
                    s2 = max(s1 + 2, min(n_16ths_bar - 2, int(round(n_16ths_bar * 0.8125))))
                    notes.append({"midi": r, "time_bars": t + s0 * step_16, "duration_bars": max(1, s1 - s0) * step_16 * 0.92, "velocity": 0.95})
                    notes.append({"midi": r, "time_bars": t + s1 * step_16, "duration_bars": max(1, s2 - s1) * step_16 * 0.65, "velocity": 0.85})
                    notes.append({"midi": r, "time_bars": t + s2 * step_16, "duration_bars": max(1, n_16ths_bar - s2) * step_16 * 0.94, "velocity": 0.88})
                    if idx % 2 == 1 and s2 + 1 < n_16ths_bar:
                        s_target = _musical_808_slide_target(r, resolved[idx], next_r, prefer_up=True)
                        sl_step = min(n_16ths_bar - 1, s2 + 1)
                        notes.append({
                            "midi": s_target,
                            "time_bars": t + sl_step * step_16,
                            "duration_bars": max(1, n_16ths_bar - sl_step) * step_16 * 0.80,
                            "velocity": 0.84,
                            "slide": True,
                        })

            elif pattern_style == "808_uk_drill":
                # Authentic UK Drill 808 with signature octave (+12), fifth (+7), and downward drop FL slides!
                if not is_odd_meter:
                    if idx % 2 == 0:
                        notes.append({"midi": r, "time_bars": t, "duration_bars": 0.35 * bar_length, "velocity": 0.96})
                        notes.append({"midi": r, "time_bars": t + 0.375 * bar_length, "duration_bars": 0.235 * bar_length, "velocity": 0.88})
                        notes.append({
                            "midi": min(60, r + 12),
                            "time_bars": t + 0.49 * bar_length,
                            "duration_bars": 0.105 * bar_length,
                            "velocity": 0.86,
                            "slide": True,
                        })
                        notes.append({"midi": r, "time_bars": t + 0.625 * bar_length, "duration_bars": 0.355 * bar_length, "velocity": 0.90})
                        notes.append({
                            "midi": min(60, r + 7),
                            "time_bars": t + 0.85 * bar_length,
                            "duration_bars": 0.115 * bar_length,
                            "velocity": 0.84,
                            "slide": True,
                        })
                    else:
                        notes.append({"midi": r, "time_bars": t, "duration_bars": 0.34 * bar_length, "velocity": 0.95})
                        notes.append({"midi": r + 12, "time_bars": t + 0.375 * bar_length, "duration_bars": 0.24 * bar_length, "velocity": 0.86})
                        notes.append({
                            "midi": r,
                            "time_bars": t + 0.49 * bar_length,
                            "duration_bars": 0.11 * bar_length,
                            "velocity": 0.84,
                            "slide": True,
                        })
                        notes.append({"midi": r, "time_bars": t + 0.75 * bar_length, "duration_bars": 0.23 * bar_length, "velocity": 0.90})
                        turn_target = _musical_808_slide_target(r, resolved[idx], next_r, prefer_up=True)
                        notes.append({
                            "midi": turn_target,
                            "time_bars": t + 0.865 * bar_length,
                            "duration_bars": 0.10 * bar_length,
                            "velocity": 0.84,
                            "slide": True,
                        })
                else:
                    step_16 = bar_length / float(n_16ths_bar)
                    s0 = 0
                    s1 = max(2, min(n_16ths_bar - 4, int(round(n_16ths_bar * 0.375))))
                    if idx % 2 == 0:
                        s2 = max(s1 + 2, min(n_16ths_bar - 2, int(round(n_16ths_bar * 0.625))))
                        sl1 = min(s2 - 1, s1 + max(1, (s2 - s1) // 2))
                        sl2 = min(n_16ths_bar - 1, s2 + max(1, (n_16ths_bar - s2) // 2))
                        notes.append({"midi": r, "time_bars": t + s0 * step_16, "duration_bars": (s1 - s0) * step_16 * 0.92, "velocity": 0.96})
                        notes.append({"midi": r, "time_bars": t + s1 * step_16, "duration_bars": (s2 - s1) * step_16 * 0.94, "velocity": 0.88})
                        if sl1 > s1:
                            notes.append({
                                "midi": min(60, r + 12),
                                "time_bars": t + sl1 * step_16,
                                "duration_bars": max(1, s2 - sl1) * step_16 * 0.82,
                                "velocity": 0.86,
                                "slide": True,
                            })
                        notes.append({"midi": r, "time_bars": t + s2 * step_16, "duration_bars": (n_16ths_bar - s2) * step_16 * 0.94, "velocity": 0.90})
                        if sl2 > s2:
                            notes.append({
                                "midi": min(60, r + 7),
                                "time_bars": t + sl2 * step_16,
                                "duration_bars": max(1, n_16ths_bar - sl2) * step_16 * 0.80,
                                "velocity": 0.84,
                                "slide": True,
                            })
                    else:
                        s2 = max(s1 + 2, min(n_16ths_bar - 2, int(round(n_16ths_bar * 0.75))))
                        sl1 = min(s2 - 1, s1 + max(1, (s2 - s1) // 2))
                        sl2 = min(n_16ths_bar - 1, s2 + max(1, (n_16ths_bar - s2) // 2))
                        notes.append({"midi": r, "time_bars": t + s0 * step_16, "duration_bars": (s1 - s0) * step_16 * 0.92, "velocity": 0.95})
                        notes.append({"midi": r + 12, "time_bars": t + s1 * step_16, "duration_bars": (s2 - s1) * step_16 * 0.92, "velocity": 0.86})
                        if sl1 > s1:
                            notes.append({
                                "midi": r,
                                "time_bars": t + sl1 * step_16,
                                "duration_bars": max(1, s2 - sl1) * step_16 * 0.80,
                                "velocity": 0.84,
                                "slide": True,
                            })
                        notes.append({"midi": r, "time_bars": t + s2 * step_16, "duration_bars": (n_16ths_bar - s2) * step_16 * 0.94, "velocity": 0.90})
                        if sl2 > s2:
                            turn_target = _musical_808_slide_target(r, resolved[idx], next_r, prefer_up=True)
                            notes.append({
                                "midi": turn_target,
                                "time_bars": t + sl2 * step_16,
                                "duration_bars": max(1, n_16ths_bar - sl2) * step_16 * 0.80,
                                "velocity": 0.84,
                                "slide": True,
                            })

            elif pattern_style == "offbeat_house":
                # Classic club house offbeat pumping bass leaving kick downbeats open
                fifth = _in_scale_step(r, 4)
                n_beats = max(1, int(math.floor(beats_per_bar))) if is_odd_meter else 4
                beat_span = bar_length / float(beats_per_bar) if is_odd_meter else bar_length * 0.25
                for beat_i in range(n_beats):
                    onset = t + (beat_i + 0.5) * beat_span
                    if onset >= t + bar_length - 1e-5:
                        break
                    pitch = fifth if (beat_i == n_beats - 1 and idx % 2 == 1) else r
                    notes.append({
                        "midi": pitch,
                        "time_bars": onset,
                        "duration_bars": min(beat_span * 0.42, max(0.015625, (t + bar_length) - onset)),
                        "velocity": 0.88 if beat_i % 2 == 0 else 0.82,
                    })

            elif pattern_style == "rolling_16th":
                # Driving melodic techno / trance rolling 16th bass pumping around kicks
                n_16 = n_16ths_bar if is_odd_meter else 16
                step_16 = bar_length / float(n_16)
                for step_i in range(n_16):
                    if step_i % 4 == 0:
                        continue  # duck kick transient
                    sub = step_i % 4
                    vel = 0.72 if sub == 1 else (0.90 if sub == 2 else 0.80)
                    pitch = r + (12 if step_i == n_16 - 1 else 0)
                    notes.append({
                        "midi": pitch,
                        "time_bars": t + step_i * step_16,
                        "duration_bars": step_16 * 0.88,
                        "velocity": vel,
                    })

            elif pattern_style == "dnb_2step":
                # Heavy 2-step Drum & Bass sub/Reese pocket locked to DnB kick & snare
                fifth = _in_scale_step(r, 4)
                if not is_odd_meter:
                    notes.append({"midi": r, "time_bars": t, "duration_bars": 0.34 * bar_length, "velocity": 0.95})
                    notes.append({"midi": r, "time_bars": t + 0.375 * bar_length, "duration_bars": 0.21 * bar_length, "velocity": 0.82})
                    notes.append({"midi": r, "time_bars": t + 0.625 * bar_length, "duration_bars": 0.22 * bar_length, "velocity": 0.92})
                    notes.append({"midi": fifth, "time_bars": t + 0.875 * bar_length, "duration_bars": 0.115 * bar_length, "velocity": 0.84})
                    notes.append({
                        "midi": next_r,
                        "time_bars": t + 0.93 * bar_length,
                        "duration_bars": 0.06 * bar_length,
                        "velocity": 0.82,
                        "slide": True,
                    })
                else:
                    step_16 = bar_length / float(n_16ths_bar)
                    s0 = 0
                    s1 = max(2, min(n_16ths_bar - 5, int(round(n_16ths_bar * 0.375))))
                    s2 = max(s1 + 2, min(n_16ths_bar - 3, int(round(n_16ths_bar * 0.625))))
                    s3 = max(s2 + 1, n_16ths_bar - 2)
                    sl = n_16ths_bar - 1
                    notes.append({"midi": r, "time_bars": t + s0 * step_16, "duration_bars": (s1 - s0) * step_16 * 0.90, "velocity": 0.95})
                    notes.append({"midi": r, "time_bars": t + s1 * step_16, "duration_bars": (s2 - s1) * step_16 * 0.84, "velocity": 0.82})
                    notes.append({"midi": r, "time_bars": t + s2 * step_16, "duration_bars": (s3 - s2) * step_16 * 0.88, "velocity": 0.92})
                    notes.append({"midi": fifth, "time_bars": t + s3 * step_16, "duration_bars": (n_16ths_bar - s3) * step_16 * 0.94, "velocity": 0.84})
                    if sl > s3:
                        notes.append({
                            "midi": next_r,
                            "time_bars": t + sl * step_16,
                            "duration_bars": step_16 * 0.78,
                            "velocity": 0.82,
                            "slide": True,
                        })

            elif pattern_style == "acid_303":
                # TB-303 squelchy 16-step sequence with rests, accents, octave jumps, and slide ties
                rnd = random.Random((seed if seed is not None else 303) + idx * 17)
                b7 = _in_scale_step(r, -1)
                fifth = _in_scale_step(r, 4)
                third = _in_scale_step(r, 2)
                # (step_idx, pitch, accent, tie_slide)
                acid_seq = [
                    (0,  r,       True,  False),
                    (2,  r,       False, False),
                    (3,  r + 12,  True,  True),
                    (4,  fifth,   False, False),
                    (6,  r,       False, False),
                    (7,  third,   True,  False),
                    (9,  r + 12,  False, True),
                    (10, b7,      True,  False),
                    (12, r,       False, False),
                    (14, fifth,   True,  True),
                    (15, r + 12 if rnd.random() < 0.5 else next_r, False, False),
                ]
                n_16 = n_16ths_bar if is_odd_meter else 16
                step_d = bar_length / float(n_16)
                eff_acid_seq = [row for row in acid_seq if row[0] < n_16]
                if n_16 > 16:
                    for extra_s in range(16, n_16, 2):
                        eff_acid_seq.append((extra_s, r if extra_s % 4 == 0 else fifth, extra_s == n_16 - 2, False))
                for step_i, pitch, accented, has_slide in eff_acid_seq:
                    s_t = t + step_i * step_d
                    dur = min(step_d * (1.25 if has_slide else 0.65), max(0.015625, (t + bar_length) - s_t))
                    notes.append({
                        "midi": max(24, min(64, pitch)),
                        "time_bars": s_t,
                        "duration_bars": dur,
                        "velocity": 0.95 if accented else 0.66,
                    })
                    if has_slide and s_t + step_d * 0.55 < (t + bar_length) - 0.01:
                        notes.append({
                            "midi": max(24, min(64, r + 12 if pitch <= r else r)),
                            "time_bars": s_t + step_d * 0.55,
                            "duration_bars": min(step_d * 0.65, max(0.015625, (t + bar_length) - (s_t + step_d * 0.55))),
                            "velocity": 0.85,
                            "slide": True,
                        })
            else:
                raise ValueError(f"unknown bass pattern_style: {pattern_style!r}")
            t += bar_length

        # Clamp every FL slide strictly inside its parent carrier and before the next carrier onset.
        if any(n.get("slide") for n in notes):
            carriers = sorted(
                (n for n in notes if not n.get("slide")),
                key=lambda item: float(item["time_bars"]),
            )
            eps = min(0.01, 0.005 * bar_length)
            clamped_notes: list[dict[str, Any]] = list(carriers)
            for n in notes:
                if not n.get("slide"):
                    continue
                s0 = float(n["time_bars"])
                s1 = s0 + float(n["duration_bars"])
                parent_idx: int | None = None
                for ci, c in enumerate(carriers):
                    c0 = float(c["time_bars"])
                    c1 = c0 + float(c["duration_bars"])
                    if c0 - 1e-6 <= s0 < c1 - 1e-6:
                        parent_idx = ci
                if parent_idx is None:
                    continue
                parent = carriers[parent_idx]
                p0 = float(parent["time_bars"])
                p1 = p0 + float(parent["duration_bars"])
                next_c0 = float(carriers[parent_idx + 1]["time_bars"]) if parent_idx + 1 < len(carriers) else float(t)
                max_end = min(p1, next_c0 - eps)
                new_s0 = max(p0 + 1e-4, s0)
                new_s1 = min(s1, max_end)
                if new_s1 > new_s0 + 0.015625:
                    row = dict(n)
                    row["time_bars"] = new_s0
                    row["duration_bars"] = new_s1 - new_s0
                    clamped_notes.append(row)
            notes = clamped_notes

        formatted = _format_canonical_notes(notes)
        if dry_run:
            return {
                "ok": True,
                "dry_run": True,
                "style": pattern_style,
                "scale": scale,
                "root": root,
                "beats_per_bar": float(beats_per_bar),
                "chords": [c["symbol"] for c in resolved],
                "bars": round(t, 5),
                "slide_count": sum(1 for n in formatted if n.get("slide")),
                "note_count": len(formatted),
                "notes": formatted,
            }

        return _emit_notes_to_piano_roll(formatted, clear_first=clear_first,
                                         channel=channel, pattern=pattern)

    @tools.write("Write Drum Notes to Piano Roll", destructive=True)
    def gen_emit_drum_pattern_notes(
        style: Annotated[
            str,
            Field(description="Genre drum pattern from `gen_list_drum_patterns` or alias ('lofi', 'lo_fi', 'trap', 'trap_halftime', 'dark_trap', 'drill', 'uk_drill', 'atl_trap', 'dnb', 'drum_and_bass', 'melodic_house', 'techno', 'ukg', 'boom_bap', 'boombap', 'hip_hop', 'boom_bap_swing', 'house', 'four_on_floor', 'reggaeton', 'rock')."),
        ] = "boom_bap",
        midi_map: Annotated[
            dict[str, int] | None,
            Field(description="Optional drum-voice-to-MIDI-note overrides for keys {'kick','snare','clhat','ophat','clap','tom','ride'}; defaults to GM drum map (kick=36, snare=38, clhat=42, ophat=46, clap=39, tom=45, ride=51)."),
        ] = None,
        step_bars: Annotated[
            float,
            Field(description="Duration of each 16th step in project bars (default 0.0625 = standard 16th-note 1-bar groove in 4/4; pass an explicit value to scale tempo/grid)."),
        ] = 0.0625,
        repeats: Annotated[
            int,
            Field(description="Number of pattern cycles to write (1..128, default 1; 'uk_drill' uses a 2-bar cycle per repeat for Bar-2 delayed snare)."),
        ] = 1,
        beats_per_bar: Annotated[
            float,
            Field(description="Quarter-note beats per bar for odd-meter alignment (4.0 = 4/4, 5.0 = 5/4, 3.5 = 7/8, 3.0 = 6/8 or 3/4; default 4.0)."),
        ] = 4.0,
        pitch_drop_rolls: Annotated[
            bool,
            Field(description="If True, subtract MIDI semitones on hi-hat roll hits even below MIDI 54; False (default) keeps GM/FPC kits strictly on `clhat` (42) using fine pitch + velocity ramps while descending MIDI only for single-channel samplers (`hat_midi >= 54`)."),
        ] = False,
        clear_first: Annotated[bool, Field(description=_GenClearDesc)] = True,
        channel: Annotated[int | None, Field(description=_PRChannelDesc)] = None,
        pattern: Annotated[int | None, Field(description=_GenPatternDesc)] = None,
        dry_run: Annotated[
            bool,
            Field(description="If True, return the generated drum notes offline without connecting to FL Studio; False (default) writes to the Piano Roll."),
        ] = False,
    ) -> dict[str, Any]:
        """Write an expressive genre-authentic drum groove (with velocity dynamics, 1/24 & 1/32 hi-hat rolls, ghost snares, and swing) as MIDI notes into a Piano Roll or offline via `dry_run=True`.

        Use for single-channel multi-pad drum instruments (FPC) or offline `.flp` workflows.
        Prefer `gen_emit_drum_pattern_step_seq` for live Channel Rack step-sequencer kits,
        or `gen_emit_dnb_groove` for 2-bar 32-step Drum & Bass breakbeats.
        """
        canon_style = _resolve_drum_style(style)
        step_bars = _finite_range("step_bars", step_bars, 1.0 / 64.0, 4.0)
        repeats = _int_range("repeats", repeats, 1, 128)
        beats_per_bar = _finite_range("beats_per_bar", beats_per_bar, 1.0, 16.0)
        default_map = {"kick": 36, "snare": 38, "clhat": 42, "ophat": 46,
                       "clap": 39, "tom": 45, "ride": 51}
        mm = {**default_map, **(midi_map or {})}
        formatted, total_bars = _build_rich_drum_notes(
            canon_style,
            mm,
            step_bars,
            repeats,
            pitch_drop_rolls=bool(pitch_drop_rolls),
            beats_per_bar=beats_per_bar,
        )

        if dry_run:
            return {
                "ok": True,
                "dry_run": True,
                "style": canon_style,
                "step_bars": float(step_bars),
                "beats_per_bar": float(beats_per_bar),
                "steps_per_bar": max(4, int(round(beats_per_bar * 4.0))) if abs(beats_per_bar - 4.0) > 1e-6 else 16,
                "bars": total_bars,
                "note_count": len(formatted),
                "notes": formatted,
            }

        return _emit_notes_to_piano_roll(formatted, clear_first=clear_first, channel=channel, pattern=pattern)

    @tools.write("Write Drum Steps to Sequencer", destructive=True, idempotent=True)
    def gen_emit_drum_pattern_step_seq(
        channel_map: Annotated[
            dict[str, int],
            Field(description="Mapping of drum voice names from {'kick','snare','clhat','ophat','clap','tom','ride'} to 0-based global Channel Rack indices (resolve indices via `channel_all`)."),
        ],
        style: Annotated[
            str,
            Field(description="16-step genre drum pattern from `gen_list_drum_patterns` or alias (e.g. 'lofi', 'trap', 'trap_halftime', 'drill', 'uk_drill', 'dnb', 'boom_bap', 'hip_hop', 'house', 'melodic_house', 'techno', 'ukg')."),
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
        canon_style = _resolve_drum_style(style)
        repeats = _int_range("repeats", repeats, 1, 128)
        sym = {"kick": KICK, "snare": SNARE, "clhat": CLHAT,
               "ophat": OPHAT, "clap": CLAP, "tom": TOM, "ride": RIDE}
        try:
            bridge = get_client()
            placed = 0
            for drum_name, channel in channel_map.items():
                dk = drum_name.lower()
                if dk not in sym:
                    continue
                hits = DRUM_PATTERNS[canon_style].get(sym[dk])
                if not hits:
                    continue
                seq = hits * max(1, repeats)
                bridge.call("channels.setStepSequence", index=channel, steps=seq, pattern=pattern)
                placed += sum(seq)
            return {"placed_hits": placed, "style": canon_style, "repeats": repeats, "via": "midi_bridge"}
        except RPCError as e:
            return {"ok": False, "error": str(e),
                    "hint": "MIDI bridge unavailable. Use gen_emit_drum_pattern_notes instead "
                            "(writes individual notes into the piano roll; no MIDI required)."}

    @tools.write("Write Chord Arpeggio", destructive=True)
    def gen_emit_arpeggio(
        channel: Annotated[int | None, Field(description=_GenChannelDesc)] = 0,
        root: Annotated[
            str,
            Field(description="Chord/key root pitch with octave (e.g. 'C4', 'A3', 'F#4')."),
        ] = "C4",
        quality: Annotated[
            str,
            Field(description="Chord quality from `gen_list_chord_qualities` (used when `progression`/`chords` is omitted; e.g. 'min', 'maj7', 'min9', 'sus2')."),
        ] = "min",
        direction: Annotated[
            Literal["up", "down", "updown", "random"],
            Field(description="Arpeggio note order: 'up', 'down', 'updown' (bounce), or 'random' (true per-step seeded variation)."),
        ] = "up",
        step_bars: Annotated[
            float,
            Field(description="Spacing of each arpeggio step in project bars (default 0.0625 = 16th notes; 0.125 = 8ths, 0.25 = quarters)."),
        ] = 0.0625,
        length_bars: Annotated[
            float,
            Field(description="Total duration of the generated arpeggio phrase in project bars (default 4.0)."),
        ] = 4.0,
        velocity: Annotated[
            float,
            Field(description="Base normalized velocity from 0.0 to 1.0 scaled by `accent_pattern` (default 0.8)."),
        ] = 0.8,
        octaves: Annotated[
            int,
            Field(description="Number of ascending octaves to span across the chord tones (>= 1, default 1)."),
        ] = 1,
        progression: Annotated[
            str | list[str] | None,
            Field(description="Optional multi-bar chord progression template or custom chord list (e.g. 'i-VI-III-VII' or ['F#m9', 'Dmaj7', 'Bm9', 'C#7']) to arpeggiate across bars."),
        ] = None,
        chords: Annotated[
            str | list[str] | None,
            Field(description="Optional alias for `progression`: custom chord symbol list or string to arpeggiate across bars."),
        ] = None,
        scale: Annotated[
            str,
            Field(description="Scale name from `gen_list_scales` used when `progression` is Roman numerals (default 'minor')."),
        ] = "minor",
        gate: Annotated[
            float,
            Field(description="Note gate fraction of `step_bars` between 0.1 and 1.0 (default 0.75 for crisp staccato/plucked articulation)."),
        ] = 0.75,
        accent_pattern: Annotated[
            list[float] | None,
            Field(description="Optional per-step velocity multiplier contour (e.g. [1.0, 0.65, 0.85, 0.60]); defaults to a dynamic 16th-note pulse."),
        ] = None,
        swing: Annotated[
            float,
            Field(description="Optional swing amount (0.0..1.0, default 0.0) pushing odd steps forward in the pocket."),
        ] = 0.0,
        seed: Annotated[
            int | None,
            Field(description="Optional integer random seed for reproducible `direction='random'` arpeggios."),
        ] = None,
        beats_per_bar: Annotated[
            float,
            Field(description="Quarter-note beats per bar for odd-meter alignment (4.0 = 4/4, 5.0 = 5/4, 3.5 = 7/8, 3.0 = 6/8 or 3/4; default 4.0)."),
        ] = 4.0,
        pattern: Annotated[int | None, Field(description=_GenPatternDesc)] = None,
        clear_first: Annotated[bool, Field(description=_GenClearDesc)] = True,
        dry_run: Annotated[
            bool,
            Field(description="If True, return the generated arpeggio notes offline without connecting to FL Studio; False (default) writes to the Piano Roll."),
        ] = False,
    ) -> dict[str, Any]:
        """Generate a dynamic multi-bar or single-chord arpeggio with gate, velocity accents, swing, and per-step random variation, writing into a Piano Roll or previewing offline with `dry_run=True`.

        Defaults to 16th notes (`step_bars=0.0625`), `gate=0.75`, and `clear_first=True`; verify with `piano_roll_read`.
        """
        step_bars = _finite_range("step_bars", step_bars, 1.0 / 64.0, 4.0)
        length_bars = _finite_range("length_bars", length_bars, 0.25, 256.0)
        velocity = _finite_range("velocity", velocity, 0.05, 1.0)
        gate = _finite_range("gate", gate, 0.1, 1.0)
        swing = _finite_range("swing", swing, 0.0, 1.0)
        eff_oct = _int_range("octaves", octaves, 1, 6)
        beats_per_bar = _finite_range("beats_per_bar", beats_per_bar, 1.0, 16.0)
        is_odd_meter = abs(beats_per_bar - 4.0) > 1e-6
        eff_step_bars = (step_bars * 4.0 / beats_per_bar) if is_odd_meter else step_bars

        steps_per_bar_f = 1.0 / eff_step_bars
        bar_aligned = abs(steps_per_bar_f - round(steps_per_bar_f)) < 1e-6
        if bar_aligned:
            total_steps = max(1, int(round(length_bars / eff_step_bars)))
            step_times = [i * eff_step_bars for i in range(total_steps) if i * eff_step_bars < length_bars - 1e-6]
        else:
            step_times = []
            num_bars_ceil = max(1, int(math.ceil(length_bars - 1e-9)))
            for b in range(num_bars_ceil):
                bar_limit = min(float(b + 1), float(length_bars))
                k = 0
                while True:
                    bt = b + k * eff_step_bars
                    if bt >= bar_limit - 1e-6:
                        break
                    step_times.append(bt)
                    k += 1
        _check_note_cap(len(step_times), context="gen_emit_arpeggio")

        root_midi = _parse_root(root)
        prog_spec = progression if progression is not None else chords

        def _build_midi_pool(base_notes: list[int]) -> list[int]:
            pool = sorted({n + 12 * o for o in range(eff_oct) for n in base_notes if 0 <= n + 12 * o <= 127})
            if not pool or (any(n > 127 for n in base_notes) and len(pool) < min(len(base_notes), 3)):
                folded_base: list[int] = []
                for n in base_notes:
                    m = int(n)
                    while m > 127:
                        m -= 12
                    while m < 0:
                        m += 12
                    folded_base.append(m)
                folded_pool: set[int] = set()
                for m in folded_base:
                    for o in range(eff_oct):
                        cand = m + 12 * o
                        if cand > 127:
                            cand = m - 12 * o
                        if 0 <= cand <= 127:
                            folded_pool.add(cand)
                pool = sorted(folded_pool) or [60]
            return pool

        chord_pools: list[list[int]] = []
        chord_labels: list[str] = []
        if prog_spec is not None:
            resolved = _resolve_progression(prog_spec, root_midi, scale)
            for ch in resolved:
                base_notes = [ch["root_midi"] + iv for iv in ch["intervals"]]
                chord_pools.append(_build_midi_pool(base_notes))
                chord_labels.append(ch["symbol"])
        else:
            base_notes = _chord_midi(root_midi, quality)
            chord_pools.append(_build_midi_pool(base_notes))
            chord_labels.append(f"{root}{quality}")

        def _ordered_pool(raw_pool: list[int]) -> list[int]:
            if direction == "down":
                return list(reversed(raw_pool))
            if direction == "updown":
                return raw_pool + raw_pool[-2:0:-1] if len(raw_pool) > 2 else list(raw_pool)
            return list(raw_pool)

        accents = (
            [max(0.15, min(1.5, _finite_range("accent_pattern[]", a, 0.0, 2.0))) for a in accent_pattern]
            if accent_pattern
            else [1.0, 0.72, 0.86, 0.68]
        )
        rnd = random.Random(seed)
        n_chords = len(chord_pools)
        bars_per_chord = (
            1.0 if n_chords == 1
            else (1.0 if n_chords <= length_bars and abs(length_bars % 1.0) < 1e-6 else length_bars / n_chords)
        )
        notes: list[dict[str, Any]] = []
        prev_random_pitch: int | None = None

        for i, base_t in enumerate(step_times):
            if base_t >= length_bars - 1e-6:
                break
            swing_off = (float(swing) * eff_step_bars * 0.33) if (i % 2 == 1) else 0.0
            t_bars = base_t + swing_off
            chord_idx = int(base_t / bars_per_chord) % n_chords
            pool = _ordered_pool(chord_pools[chord_idx])
            if direction == "random":
                choices = [p for p in pool if p != prev_random_pitch] if len(pool) > 1 else pool
                pitch = rnd.choice(choices)
                prev_random_pitch = pitch
            else:
                pitch = pool[i % len(pool)]

            step_vel = max(0.1, min(1.0, float(velocity) * accents[i % len(accents)]))
            next_t = step_times[i + 1] if i + 1 < len(step_times) else float(length_bars)
            span_avail = max(0.015625, min(eff_step_bars, next_t - base_t))
            dur = min(span_avail * float(gate), max(0.015625, length_bars - t_bars))
            notes.append({
                "midi": pitch,
                "time_bars": t_bars,
                "duration_bars": dur,
                "velocity": step_vel,
            })

        formatted = _format_canonical_notes(notes)
        if dry_run:
            return {
                "ok": True,
                "dry_run": True,
                "chords": chord_labels,
                "direction": direction,
                "step_bars": float(step_bars),
                "effective_step_bars": round(float(eff_step_bars), 6),
                "beats_per_bar": float(beats_per_bar),
                "gate": float(gate),
                "swing": float(swing),
                "bars": float(length_bars),
                "note_count": len(formatted),
                "notes": formatted,
            }

        return _emit_notes_to_piano_roll(formatted, clear_first=clear_first,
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
        beats_per_bar: Annotated[
            float,
            Field(description="Quarter-note beats per bar for odd-meter tick/beat conversion (4.0 = 4/4, 5.0 = 5/4, 3.5 = 7/8, 3.0 = 6/8 or 3/4; default 4.0)."),
        ] = 4.0,
    ) -> dict[str, Any]:
        """Infer key/scale, bar-by-bar chord progression, melodic call-and-response gaps, and 16-slot micro-timing groove from Piano Roll notes.

        Reads either an explicit `notes` list offline or a live FL Studio channel's Piano Roll
        (`channel` / `pattern`). Use before `gen_compose_companion` or `gen_transfer_groove` so
        new musical parts harmonize and lock rhythmically with what already exists in the project.
        """
        from ..compose_context import analyze_musical_context

        beats_per_bar = _finite_range("beats_per_bar", beats_per_bar, 1.0, 16.0)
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
        return analyze_musical_context(src_notes, bars=bars, beats_per_bar=beats_per_bar)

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
        lead_channel: Annotated[
            int | None,
            Field(description="Optional 0-based Channel Rack index of a Vocal/Lead track whose melodic gaps `'countermelody'` should weave around (when `lead_notes` is omitted)."),
        ] = None,
        source_notes: Annotated[
            list[dict[str, Any]] | None,
            Field(description="Optional explicit source chord/melody/drum note list to compose against offline without reading FL Studio."),
        ] = None,
        kick_notes: Annotated[
            list[dict[str, Any]] | None,
            Field(description="Optional explicit kick/drum note list for `'bass_locked'` rhythm locking."),
        ] = None,
        lead_notes: Annotated[
            list[dict[str, Any]] | None,
            Field(description="Optional explicit vocal/lead note list for `'countermelody'` so harmony comes from `source_notes` (chords) while gaps avoid colliding with the vocal/lead."),
        ] = None,
        style: Annotated[
            str,
            Field(description="Optional genre style hint for `'bass_locked'` / `'drum_variation'` (e.g. 'trap', 'uk_drill'; default 'trap')."),
        ] = "trap",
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
        beats_per_bar: Annotated[
            float,
            Field(description="Quarter-note beats per bar for odd-meter alignment and tick/beat conversion (4.0 = 4/4, 5.0 = 5/4, 3.5 = 7/8, 3.0 = 6/8 or 3/4; default 4.0)."),
        ] = 4.0,
        pattern: Annotated[int | None, Field(description=_GenPatternDesc)] = None,
        clear_first: Annotated[bool, Field(description=_GenClearDesc)] = True,
        dry_run: Annotated[
            bool,
            Field(description="If True (default), return the analyzed musical context and generated notes without editing FL Studio; set False to emit into `target_channel`."),
        ] = True,
    ) -> dict[str, Any]:
        """Generate a harmony- and groove-aware companion part (`bass_locked`, `countermelody`, `harmony_pad`, `drum_variation`) matched to existing project notes.

        Reads existing notes from `source_channel` (and optional `kick_channel` / `lead_channel`) or offline
        `source_notes` / `lead_notes`, infers key, bar-by-bar chords, melodic gaps, and groove, then composes a
        tailored companion part. Preview with `dry_run=True` first; set `dry_run=False` with
        `target_channel` to write directly into FL Studio's Piano Roll (including native FL slides).
        """
        from ..compose_context import analyze_musical_context, compose_companion, normalize_notes

        beats_per_bar = _finite_range("beats_per_bar", beats_per_bar, 1.0, 16.0)
        is_odd_meter = abs(beats_per_bar - 4.0) > 1e-6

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

        leads = lead_notes
        if leads is None and lead_channel is not None:
            lres = stage_and_run([{"action": "export_only"}], channel=lead_channel, pattern=pattern, require_target=True)
            if not lres.get("ok"):
                return lres
            leads = (lres.get("state") or {}).get("notes") or []

        ctx = analyze_musical_context(src, bars=bars, beats_per_bar=beats_per_bar, lead_notes=leads)
        eff_kicks = (
            normalize_notes(kicks, beats_per_bar=beats_per_bar, include_slides=True)
            if (is_odd_meter and kicks is not None)
            else kicks
        )
        if is_odd_meter and eff_kicks is None and role == "bass_locked":
            eff_kicks = _odd_meter_default_kicks(int(bars or ctx.get("bars") or 4), beats_per_bar)
        eff_drums = (
            normalize_notes(src, beats_per_bar=beats_per_bar, include_slides=True)
            if (is_odd_meter and role == "drum_variation")
            else (src if role == "drum_variation" else None)
        )
        eff_leads = (
            normalize_notes(leads, beats_per_bar=beats_per_bar, include_slides=False)
            if (is_odd_meter and leads is not None)
            else leads
        )
        built = compose_companion(
            ctx,
            role=role,
            kick_notes=eff_kicks,
            drum_notes=eff_drums,
            lead_notes=eff_leads,
            style=style,
            bars=bars,
            include_slides=include_slides,
            density=density,
            seed=seed,
        )
        if dry_run:
            return {
                **built,
                "dry_run": True,
                "beats_per_bar": float(beats_per_bar),
                "context": {"key": ctx["key"], "progression": ctx["progression_summary"]},
            }

        emit = _emit_notes_to_piano_roll(
            built["notes"],
            clear_first=clear_first,
            channel=target_channel,
            pattern=pattern,
        )
        out: dict[str, Any] = {
            **built,
            "ok": bool(emit.get("ok")),
            "dry_run": False,
            "beats_per_bar": float(beats_per_bar),
            "emit": emit,
        }
        if not emit.get("ok"):
            queued = (
                ((emit.get("staged_actions") or 0) > 0 and emit.get("trigger") is None)
                or "still queued" in str(emit.get("error") or "").lower()
            )
            out["queued_pending_fl"] = bool(queued)
            if queued:
                out["hint"] = (
                    "Edits are queued in fLMCP_request.json waiting for FL Studio. "
                    "To apply: open FL Studio's Piano Roll and run Tools > Scripts > ComposeWithLLM "
                    "(or press Ctrl+Alt+Y / Cmd+Opt+Y). To clear without applying: delete "
                    "fLMCP_request.json in the Piano Roll scripts folder (see fl_piano_roll(action='status')), "
                    "or call compose_companion with dry_run=True to generate notes offline."
                )
            else:
                out["hint"] = (
                    "FL Studio is offline or did not apply the Piano Roll edit. "
                    "Call compose_companion with dry_run=True to generate notes offline, or open FL Studio and retry."
                )
        return out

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
        beats_per_bar: Annotated[
            float,
            Field(description="Quarter-note beats per bar for odd-meter tick/beat conversion (4.0 = 4/4, 5.0 = 5/4, 3.5 = 7/8, 3.0 = 6/8 or 3/4; default 4.0)."),
        ] = 4.0,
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

        beats_per_bar = _finite_range("beats_per_bar", beats_per_bar, 1.0, 16.0)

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
            beats_per_bar=beats_per_bar,
        )
        if dry_run:
            return {**res, "dry_run": True, "beats_per_bar": float(beats_per_bar)}

        emit = _emit_notes_to_piano_roll(
            res["notes"],
            clear_first=True,
            channel=target_channel,
            pattern=pattern,
        )
        return {**res, "ok": bool(emit.get("ok")), "dry_run": False, "beats_per_bar": float(beats_per_bar), "emit": emit}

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
            Field(description="Optional explicit musical key root (e.g. 'A', 'F#', 'C', 'F# minor'). Honored even when `source_notes` are provided (sets `key_source='explicit'`)."),
        ] = None,
        scale: Annotated[
            str | None,
            Field(description="Optional explicit musical scale ('minor' or 'major'). Honored even when `source_notes` are provided; defaults to 'minor' when composing without source notes."),
        ] = None,
        audition: Annotated[
            bool,
            Field(description="Works 100% offline without FL Studio — synthesizes WAV previews for each take! When live FL Studio staging is active (`dry_run=False` with `target_channel`), captures FL loopback audio instead and attaches WAV previews in `_media` and Session Console (default False)."),
        ] = False,
        output_dir: Annotated[
            str | None,
            Field(description="Optional directory to write captured audition WAV files when `audition=True`; omit to write into `<tempdir>/fLMCP_takes`."),
        ] = None,
        beats_per_bar: Annotated[
            float,
            Field(description="Quarter-note beats per bar for odd-meter alignment, tick/beat conversion, and audition duration (4.0 = 4/4, 5.0 = 5/4, 3.5 = 7/8, 3.0 = 6/8 or 3/4; default 4.0)."),
        ] = 4.0,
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
        from .. import compose_context, session_console, variations

        beats_per_bar = _finite_range("beats_per_bar", beats_per_bar, 1.0, 16.0)
        is_odd_meter = abs(beats_per_bar - 4.0) > 1e-6

        output_dir = _guard_optional_path(output_dir, mode="write", purpose="variations output directory")
        if audition and not dry_run:
            # Enforce FLMCP_ALLOWED_DIRS even when output_dir=None so %TEMP%\fLMCP_takes cannot bypass it.
            raw_audition_dir = Path(output_dir) if output_dir is not None else Path(tempfile.gettempdir()) / "fLMCP_takes"
            path_guard.guard_path(
                raw_audition_dir,
                mode="write",
                purpose="variations output directory",
                allow_missing=True,
            )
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
                raw_dest = Path(output_dir) if output_dir is not None else Path(tempfile.gettempdir()) / "fLMCP_takes"
                safe = re.sub(r"[^A-Za-z0-9._-]+", "_", str(take.get("label") or "take")).strip("._") or "take"
                seed_slug = re.sub(r"[^0-9A-Za-z_-]+", "_", str(take.get("seed", 0)))
                dest_dir, wav_path = _confine_wav_in_dir(raw_dest, f"{safe}_s{seed_slug}.wav")
                dest_dir.mkdir(parents=True, exist_ok=True)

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
                cap_sec = max(1.0, min(8.0, float(bars) * float(beats_per_bar) * 60.0 / tempo))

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

        explicit_key_requested = (key is not None and bool(str(key).strip())) or (
            scale is not None and bool(str(scale).strip())
        )
        use_explicit_override = (
            bool(src)
            and explicit_key_requested
            and getattr(variations.generate_compose_variations, "__module__", None) == variations.__name__
        )
        eff_scale = scale if (scale is not None and str(scale).strip()) else "minor"

        eff_src = (
            compose_context.normalize_notes(src, beats_per_bar=beats_per_bar, include_slides=True)
            if (is_odd_meter and src is not None)
            else src
        )
        eff_kicks = (
            compose_context.normalize_notes(kicks, beats_per_bar=beats_per_bar, include_slides=True)
            if (is_odd_meter and kicks is not None)
            else kicks
        )
        if is_odd_meter and eff_kicks is None and role == "bass_locked":
            eff_kicks = _odd_meter_default_kicks(bars, beats_per_bar)

        def _invoke_variations(*, live: bool) -> dict[str, Any]:
            if use_explicit_override:
                assert src is not None
                return _generate_compose_variations_explicit_key(
                    role=role,
                    count=count,
                    source_notes=src,
                    kick_notes=kicks,
                    bars=bars,
                    density=density,
                    seed_base=seed_base,
                    call_bridge=bridge if live else None,
                    stage_notes_fn=_stage_take if live else None,
                    capture_fn=capture_fn if live else None,
                    target_channel=target_channel if live else None,
                    base_pattern=pattern,
                    output_dir=output_dir,
                    dry_run=dry_run,
                    key=key,
                    scale=scale,
                    beats_per_bar=beats_per_bar,
                )
            return variations.generate_compose_variations(
                role=role,
                count=count,
                source_notes=eff_src,
                kick_notes=eff_kicks,
                bars=bars,
                density=density,
                seed_base=seed_base,
                call_bridge=bridge if live else None,
                stage_notes_fn=_stage_take if live else None,
                capture_fn=capture_fn if live else None,
                target_channel=target_channel if live else None,
                base_pattern=pattern,
                output_dir=output_dir,
                dry_run=dry_run,
                key=key,
                scale=eff_scale,
            )

        offline_fallback = False
        try:
            result = _invoke_variations(live=stage_live)
        except RPCError as exc:
            if not audition:
                raise
            offline_fallback = True
            result = _invoke_variations(live=False)
            result.setdefault("warnings", []).append(
                f"FL bridge offline ({exc}); synthesized offline WAV previews for audition."
            )
        if isinstance(result, dict):
            result["beats_per_bar"] = float(beats_per_bar)
            if "key_source" not in result:
                if src:
                    result["key_source"] = "explicit" if explicit_key_requested else "inferred_from_source_notes"
                else:
                    result["key_source"] = "explicit" if explicit_key_requested else "default"
            if audition and dry_run:
                skip_reason = (
                    "dry_run=True skips writing WAV audition files; pass dry_run=False "
                    "(works offline without FL Studio) to synthesize take WAVs."
                )
                result["audition_skipped"] = True
                result["audition_skipped_reason"] = skip_reason
                warn_list = result.setdefault("warnings", [])
                if skip_reason not in warn_list:
                    warn_list.append(skip_reason)
                first_tid = (result.get("takes") or [{}])[0].get("take_id", "<take_id>")
                result["next_steps"] = [
                    "Re-run with dry_run=False and audition=True to synthesize offline WAV previews, "
                    f"or keep a take directly with fl_project(action='take_keep', args={{'take_id': '{first_tid}'}})."
                ]

        if audition and not dry_run and (not stage_live or offline_fallback):
            raw_dest = Path(output_dir) if output_dir is not None else Path(tempfile.gettempdir()) / "fLMCP_takes"
            dest_dir = path_guard.guard_path(
                raw_dest,
                mode="write",
                purpose="variations output directory",
                allow_missing=True,
            )
            synth_paths: dict[str, str] = {}
            synth_error: str | None = None
            for take in result.get("takes") or []:
                if not isinstance(take, dict) or take.get("audio_path"):
                    continue
                try:
                    wav_p = _synth_offline_take_wav(
                        take,
                        role=role,
                        bars=bars,
                        dest_dir=dest_dir,
                        beats_per_bar=beats_per_bar,
                    )
                except ValueError:
                    raise
                except Exception as exc:  # noqa: BLE001 - degrade gracefully if numpy unavailable
                    synth_error = str(exc)
                    break
                if wav_p is not None and wav_p.is_file():
                    take["audio_path"] = str(wav_p)
                    take["audio_uri"] = wav_p.as_uri()
                    if take.get("take_id"):
                        synth_paths[str(take["take_id"])] = str(wav_p)

            if synth_paths:
                result["audition_mode"] = "offline_synth"
                # Sync offline audio paths into TakesStore so console_takes & Takes panel render audio!
                try:
                    store = variations.get_takes_store()
                    batch_id = result.get("batch_id")
                    if batch_id:
                        with store._lock:
                            stored_batch = store._batches.get(str(batch_id))
                            if stored_batch is not None:
                                for st_take in stored_batch.get("takes") or ():
                                    ap = synth_paths.get(str(st_take.get("take_id")))
                                    if ap:
                                        st_take["audio_path"] = ap
                                store._persist_locked(touched_batch_id=str(batch_id))
                        result["console_takes"] = store.console_takes_payload()
                except Exception:
                    log.debug("could not sync offline audition paths to TakesStore", exc_info=True)
                try:
                    from .. import mcp_ux

                    media: list[dict[str, Any]] = []
                    for take in result.get("takes") or []:
                        ap = take.get("audio_path") if isinstance(take, dict) else None
                        if ap:
                            media.append(
                                mcp_ux.make_media_entry("audio", ap, label=str(take.get("label") or ""))
                            )
                    if media:
                        result["_media"] = media
                except Exception:
                    log.debug("could not attach offline audition _media entries", exc_info=True)
            elif synth_error:
                result.setdefault("warnings", []).append(
                    f"Offline audition synthesis unavailable: {synth_error}"
                )

        if take_provenance:
            for take in result.get("takes") or []:
                if isinstance(take, dict):
                    prov = take_provenance.get((str(take.get("label") or ""), take.get("seed")))
                    if prov is not None:
                        take["capture_provenance"] = prov
        if isinstance(result.get("console_takes"), list):
            session_console.record_takes(result["console_takes"])
            takes_by_id = {
                str(t.get("take_id")): t
                for t in (result.get("takes") or [])
                if isinstance(t, dict) and t.get("take_id")
            }
            cur_batch_id = result.get("batch_id")
            compact_ct: list[dict[str, Any]] = []
            for row in result["console_takes"]:
                if not isinstance(row, dict):
                    continue
                if cur_batch_id and row.get("batch_id") != cur_batch_id:
                    continue
                item = {k: v for k, v in row.items() if k not in ("notes", "notes_preview")}
                matched = takes_by_id.get(str(row.get("take_id") or ""))
                if matched is not None:
                    if "note_count" not in item and matched.get("note_count") is not None:
                        item["note_count"] = matched["note_count"]
                    if "audio_path" not in item and matched.get("audio_path") is not None:
                        item["audio_path"] = matched["audio_path"]
                    if "audio_uri" not in item and matched.get("audio_uri") is not None:
                        item["audio_uri"] = matched["audio_uri"]
                compact_ct.append(item)
            if not compact_ct:
                compact_ct = [
                    {k: v for k, v in row.items() if k not in ("notes", "notes_preview")}
                    for row in result["console_takes"]
                    if isinstance(row, dict)
                ]
            result["console_takes"] = compact_ct
        return result
