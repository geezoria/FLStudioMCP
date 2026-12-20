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

from .. import music_theory, path_guard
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

# ---------- music theory primitives (delegated to music_theory.py) -----------

NOTE_NAMES = music_theory.NOTE_NAMES
_PITCH_CLASS_MAP = music_theory.PITCH_CLASS_MAP
SCALES = music_theory.SCALES
CHORDS = music_theory.CHORDS
_CHORD_QUALITY_ALIASES = music_theory.CHORD_QUALITY_ALIASES
COMMON_PROGRESSIONS = music_theory.COMMON_PROGRESSIONS
PROGRESSIONS = music_theory.PROGRESSIONS

_parse_root = music_theory.parse_root
_lookup_scale = music_theory.lookup_scale
_lookup_chord = music_theory.lookup_chord
_normalize_quality = music_theory.normalize_quality
_parse_roman_token = music_theory.parse_roman_token
_split_progression_tokens = music_theory.split_progression_tokens
_resolve_progression = music_theory.resolve_progression
_voice_distance = music_theory.voice_distance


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


def _parse_chord_symbol(token: str, root_midi: int) -> dict[str, Any]:
    return music_theory.parse_chord(token, reference_midi=root_midi)


def _voice_lead_progression(
    chords: list[dict[str, Any]],
    *,
    center_midi: int = 60,
    voice_lead: bool = True,
    style: str = "standard",
) -> list[list[int]]:
    """Build smooth voice-led chord voicings (delegating to `music_theory.voice_lead_progression`)."""
    return music_theory.voice_lead_progression(
        chords,
        center_midi=center_midi,
        voice_lead=voice_lead,
        style=style,
    )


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
    "amapiano": {
        KICK:  [1,0,0,0, 1,0,0,0, 1,0,0,0, 1,0,0,0],
        SNARE: [0,0,0,0, 0,0,1,0, 0,0,0,0, 0,0,1,0],
        CLAP:  [0,0,0,0, 1,0,0,0, 0,0,0,0, 1,0,0,0],
        CLHAT: [1,1,1,1, 1,1,1,1, 1,1,1,1, 1,1,1,1],
        OPHAT: [0,0,0,0, 0,0,0,0, 0,0,0,0, 0,0,1,0],
        TOM:   [1,0,0,1, 0,0,0,1, 0,0,1,0, 0,1,0,0],
    },
    "afrobeats": {
        KICK:  [1,0,0,0, 0,0,1,0, 0,0,1,0, 0,0,0,0],
        SNARE: [0,0,0,1, 0,0,1,0, 0,0,0,1, 0,0,1,0],
        CLAP:  [0,0,0,0, 0,0,0,0, 0,0,0,1, 0,0,0,0],
        CLHAT: [1,1,1,1, 1,1,1,1, 1,1,1,1, 1,1,1,1],
        OPHAT: [0,0,0,0, 0,0,0,0, 0,0,0,0, 0,0,1,0],
    },
    "uk_garage": {
        KICK:  [1,0,0,0, 0,0,0,1, 0,0,1,0, 0,0,0,0],
        SNARE: [0,0,0,0, 1,0,0,0, 0,0,0,0, 1,0,0,0],
        CLAP:  [0,0,0,0, 1,0,0,0, 0,0,0,0, 1,0,0,0],
        CLHAT: [1,0,0,1, 1,0,1,0, 1,0,0,1, 1,0,1,0],
        OPHAT: [0,0,1,0, 0,0,0,0, 0,0,1,0, 0,0,0,0],
    },
    "melodic_techno": {
        KICK:  [1,0,0,0, 1,0,0,0, 1,0,0,0, 1,0,0,0],
        CLAP:  [0,0,0,0, 1,0,0,0, 0,0,0,0, 1,0,0,0],
        CLHAT: [1,1,0,1, 1,1,0,1, 1,1,0,1, 1,1,0,1],
        OPHAT: [0,0,1,0, 0,0,1,0, 0,0,1,0, 0,0,1,0],
        RIDE:  [0,0,1,0, 0,0,1,0, 0,0,1,0, 0,0,1,0],
    },
    "rnb_neosoul": {
        KICK:  [1,0,0,0, 0,0,1,0, 0,1,0,0, 0,0,0,0],
        SNARE: [0,0,0,0, 1,0,0,0, 0,0,0,0, 1,0,0,0],
        CLAP:  [0,0,0,0, 0,0,0,0, 0,0,0,0, 1,0,0,0],
        CLHAT: [1,0,1,0, 1,0,1,0, 1,0,1,0, 1,0,1,0],
        OPHAT: [0,0,0,0, 0,0,0,0, 0,0,0,0, 0,0,1,0],
    },
    "phonk": {
        KICK:  [1,0,0,0, 0,0,1,0, 0,0,1,0, 0,0,0,0],
        SNARE: [0,0,0,0, 0,0,0,0, 1,0,0,0, 0,0,0,0],
        CLAP:  [0,0,0,0, 0,0,0,0, 1,0,0,0, 0,0,0,0],
        CLHAT: [1,0,1,0, 1,0,1,0, 1,0,1,0, 1,0,1,0],
        OPHAT: [0,0,0,0, 0,0,1,0, 0,0,0,0, 0,0,0,0],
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
    "afrobeat": "afrobeats",
    "afro": "afrobeats",
    "2step": "uk_garage",
    "2_step": "uk_garage",
    "garage": "uk_garage",
    "ukg_2step": "uk_garage",
    "afterlife": "melodic_techno",
    "acid_techno": "melodic_techno",
    "melodic_tech": "melodic_techno",
    "neosoul": "rnb_neosoul",
    "neo_soul": "rnb_neosoul",
    "rnb": "rnb_neosoul",
    "r&b": "rnb_neosoul",
    "soul": "rnb_neosoul",
    "drift_phonk": "phonk",
    "memphis": "phonk",
    "memphis_phonk": "phonk",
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
        "uk_garage": 0.0165,  # ~63.2% classic 2-step swing (60-64% sweet spot)
        "boom_bap": 0.008,
        "lofi": 0.015,
        "rnb_neosoul": 0.015,
        "amapiano": 0.008,
        "afrobeats": 0.007,
    }
    swing_16 = swing_map.get(style, 0.0)

    # Rich trap/drill/phonk roll specifications: list of (start_bar_norm, subdiv, count, pitch_drop)
    # subdiv: 24 -> 1/24 triplet roll, 32 -> 1/32 roll
    roll_specs: dict[str, list[tuple[float, int, int, bool]]] = {
        "trap":          [(0.375, 24, 3, True), (0.875, 32, 4, True)],
        "trap_halftime": [(0.375, 24, 3, True), (0.875, 32, 4, True)],
        "dark_trap":     [(0.625, 24, 3, True), (0.875, 32, 4, True)],
        "atl_trap":      [(0.25, 32, 4, True),  (0.625, 24, 3, True), (0.875, 32, 4, True)],
        "uk_drill":      [(0.625, 24, 3, True), (0.875, 32, 4, True)],
        "phonk":         [(0.375, 24, 3, True), (0.875, 32, 4, True)],
    }
    # Ghost snares: (bar_offset_norm, velocity)
    ghost_snares: dict[str, list[tuple[float, float]]] = {
        "trap":           [(0.4375, 0.36), (0.9375, 0.40)],
        "trap_halftime":  [(0.375, 0.35),  (0.9375, 0.42)],
        "dark_trap":      [(0.4375, 0.32), (0.75, 0.38)],
        "atl_trap":       [(0.4375, 0.38), (0.9375, 0.44)],
        "melodic_house":  [(0.9375, 0.36)],
        "ukg":            [(0.4375, 0.40), (0.5625, 0.36), (0.9375, 0.42)],
        "uk_garage":      [(0.4375, 0.40), (0.5625, 0.36), (0.9375, 0.42)],
        "boom_bap_swing": [(0.5625, 0.36), (0.9375, 0.40)],
        "lofi":           [(0.5625, 0.34), (0.9375, 0.36)],
        "rnb_neosoul":    [(0.4375, 0.34), (0.9375, 0.38)],
        "afrobeats":      [(0.5625, 0.36)],
        "phonk":          [(0.4375, 0.36), (0.9375, 0.42)],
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
                # Neo-Soul Dilla pocket: gently drag backbeat snare behind the beat.
                dilla_drag = 0.008 if (style == "rnb_neosoul" and drum == "snare" and not is_odd_meter) else 0.0
                t_bars = bar_base + (pos_norm + swing_off + dilla_drag) * bar_span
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

        # Signature Memphis Phonk 808 cowbell rhythm (GM MIDI 56 by default)
        if style == "phonk":
            cowbell_midi = mm.get("cowbell", 56)
            if cowbell_midi is not None:
                cb_hits = _adapt_drum_hits_for_steps(
                    [1,0,0,1, 0,0,1,0, 1,0,0,1, 0,0,1,0], n_steps, drum="cowbell",
                )
                for step_idx, bit in enumerate(cb_hits):
                    if not bit:
                        continue
                    t_cb = bar_base + (step_idx / float(n_steps)) * bar_span
                    notes.append({
                        "midi": int(cowbell_midi),
                        "time_bars": round(t_cb, 5),
                        "duration_bars": round(min(eff_step_bars * 1.4, max(0.015625, bar_base + bar_span - t_cb)), 5),
                        "velocity": 0.86 if step_idx % 4 == 0 else 0.76,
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
    bass_notes: list[dict[str, Any]] | None = None,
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
        source_notes, bars=bars, beats_per_bar=beats_per_bar, bass_notes=bass_notes,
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
            beats_per_bar=beats_per_bar,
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


_BASS_STYLES: tuple[str, ...] = (
    "root", "octaves", "walking", "eighths",
    "808_trap", "808_uk_drill", "offbeat_house", "rolling_16th", "dnb_2step", "acid_303",
    "amapiano", "afrobeats", "uk_garage", "melodic_techno", "rnb_neosoul", "phonk",
)

_BASS_STYLE_ALIASES: dict[str, str] = {
    "amapiano_log": "amapiano",
    "log_drum": "amapiano",
    "afrobeat": "afrobeats",
    "afro": "afrobeats",
    "ukg": "uk_garage",
    "2step": "uk_garage",
    "2_step": "uk_garage",
    "garage": "uk_garage",
    "afterlife": "melodic_techno",
    "acid_techno": "melodic_techno",
    "melodic_tech": "melodic_techno",
    "neosoul": "rnb_neosoul",
    "neo_soul": "rnb_neosoul",
    "rnb": "rnb_neosoul",
    "r&b": "rnb_neosoul",
    "soul": "rnb_neosoul",
    "drift_phonk": "phonk",
    "memphis": "phonk",
    "memphis_phonk": "phonk",
}


def _resolve_bass_style(style: str) -> str:
    if not isinstance(style, str) or not style.strip():
        raise ValueError(f"unknown bass pattern_style: {style!r}; valid: {', '.join(_BASS_STYLES)}")
    norm = re.sub(r"[\s\-]+", "_", style.strip().lower()).strip("_")
    resolved = _BASS_STYLE_ALIASES.get(norm, norm)
    if resolved not in _BASS_STYLES:
        raise ValueError(
            f"unknown bass pattern_style: {style!r}; valid: {', '.join(_BASS_STYLES)} "
            f"(aliases: {', '.join(sorted(_BASS_STYLE_ALIASES))})"
        )
    return resolved


_COMPING_STYLES: tuple[str, ...] = (
    "block", "pop_pad", "rnb_syncopated", "arp_broken",
    "amapiano_rhodes", "afrobeats_pluck", "ukg_stabs", "melodic_techno_arp", "neosoul_rhodes", "phonk_dark",
)

_COMPING_ALIASES: dict[str, str] = {
    "amapiano": "amapiano_rhodes",
    "afrobeats": "afrobeats_pluck",
    "afrobeat": "afrobeats_pluck",
    "uk_garage": "ukg_stabs",
    "ukg": "ukg_stabs",
    "2step": "ukg_stabs",
    "2_step": "ukg_stabs",
    "melodic_techno": "melodic_techno_arp",
    "afterlife": "melodic_techno_arp",
    "acid_techno": "melodic_techno_arp",
    "rnb_neosoul": "neosoul_rhodes",
    "neosoul": "neosoul_rhodes",
    "neo_soul": "neosoul_rhodes",
    "rnb": "neosoul_rhodes",
    "phonk": "phonk_dark",
    "drift_phonk": "phonk_dark",
    "memphis": "phonk_dark",
}


def _resolve_comping(comping: str) -> str:
    if not isinstance(comping, str) or not comping.strip():
        raise ValueError(f"unknown comping style: {comping!r}; valid: {', '.join(_COMPING_STYLES)}")
    norm = re.sub(r"[\s\-]+", "_", comping.strip().lower()).strip("_")
    resolved = _COMPING_ALIASES.get(norm, norm)
    if resolved not in _COMPING_STYLES:
        raise ValueError(f"unknown comping style: {comping!r}; valid: {', '.join(_COMPING_STYLES)}")
    return resolved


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
            Field(description="Root pitch with octave (e.g. 'C4', 'F#3', 'Bb4'; C4 = MIDI 60) OR a full chord symbol including slash bass (e.g. 'Dm7/F', 'G13/B', 'C6/9', 'Dquartal') when `quality` is omitted."),
        ] = "C4",
        quality: Annotated[
            str | None,
            Field(description="Chord quality from `gen_list_chord_qualities` or alias (e.g. 'maj', 'min', 'm7', 'maj7', 'm9', '11', '13', '7#11', '6/9', 'quartal'); pass None when `root` is a full chord symbol like 'Dm7/F'."),
        ] = "maj",
        inversion: Annotated[
            int,
            Field(description="Chord inversion count bounded to -4..8 (0 = root position, 1 = first inversion, 2 = second inversion; negative drops top voices down)."),
        ] = 0,
        voicing: Annotated[
            str,
            Field(description="Voicing shape: 'close' (default), 'open', 'drop2', 'neo_soul', 'jazz', 'film', or 'quartal'."),
        ] = "close",
    ) -> dict[str, Any]:
        """Compute MIDI note numbers for a single chord voicing without modifying FL Studio.

        Supports `(root, quality)` pairs as well as full slash/extended chord symbols (`C/G`,
        `Dm7/F`, `Fmaj7/A`, `Am9/E`, `G13/B`, `7#11`, `6/9`, `quartal`). Pure Python.
        """
        raw_root = str(root).strip()
        pitch_m = re.fullmatch(r"([A-Ga-g])([#b♯♭]?)(-?\d+)?", raw_root)
        is_plain_pitch_with_oct = bool(
            pitch_m is not None and pitch_m.group(3) is not None and -1 <= int(pitch_m.group(3)) <= 9
        )
        is_bare_pitch = bool(pitch_m is not None and pitch_m.group(3) is None)
        if quality is None:
            try:
                return {"notes": music_theory.chord_notes(raw_root, None, inversion=inversion, voicing=voicing)}
            except ValueError:
                if is_plain_pitch_with_oct:
                    root_midi = _parse_root(raw_root)
                    if voicing == "close":
                        return {"notes": _chord_midi(root_midi, "maj", inversion)}
                    return {"notes": music_theory.chord_notes(raw_root, "maj", inversion=inversion, voicing=voicing)}
                raise
        if quality == "maj" and not is_plain_pitch_with_oct and not is_bare_pitch:
            return {"notes": music_theory.chord_notes(raw_root, None, inversion=inversion, voicing=voicing)}
        root_midi = _parse_root(raw_root)
        if voicing == "close":
            return {"notes": _chord_midi(root_midi, quality, inversion)}
        return {"notes": music_theory.chord_notes(raw_root, quality, inversion=inversion, voicing=voicing)}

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
        voicing_style: Annotated[
            Literal["standard", "neo_soul", "jazz", "film", "quartal", "drop2"],
            Field(description="Voicing aesthetic: 'standard' (default), 'neo_soul' (rich m9/maj9/13 Rhodes voicings), 'jazz' (smooth extended guide-tone voicings), 'film' (wide open cinematic spread), 'quartal' (stacked 4ths), or 'drop2'."),
        ] = "standard",
        comping: Annotated[
            str,
            Field(description="Rhythmic comping style: 'block', 'pop_pad', 'rnb_syncopated', 'arp_broken', 'amapiano_rhodes', 'afrobeats_pluck', 'ukg_stabs', 'melodic_techno_arp', 'neosoul_rhodes', or 'phonk_dark' (genre aliases accepted)."),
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

        Supports built-in templates (including `amapiano`, `afrobeats`, `uk_garage`, `melodic_techno`,
        `rnb_neosoul`, `phonk`), borrowed/secondary Roman numerals (`bII`, `bVI`, `iv`, `V/vi`),
        extended/altered/quartal symbols (`add9`, `sus2`, `sus4`, `7sus4`, `m9`, `maj9`, `m11`, `11`,
        `maj13`, `13`, `m13`, `7#9`, `7b9`, `7#11`, `6/9`, `quartal`), and slash chords (`C/G`, `Dm7/F`,
        `Fmaj7/A`, `Am9/E`, `G13/B`) with smooth common-tone voice leading, style voicings (`neo_soul`,
        `jazz`, `film`, `quartal`, `drop2`), comping rhythms, strumming, and humanization.
        """
        chord_length_bars = _finite_range("chord_length_bars", chord_length_bars, 0.25, 32.0)
        strum_ms = _finite_range("strum_ms", strum_ms, 0.0, 250.0)
        humanize = _finite_range("humanize", humanize, 0.0, 1.0)
        eff_bpm = _finite_range("bpm", bpm, 20.0, 400.0)
        beats_per_bar = _finite_range("beats_per_bar", beats_per_bar, 1.0, 16.0)
        octave_shift = _int_range("octave_shift", octave_shift, -5, 5)
        eff_comping = _resolve_comping(comping)

        root_midi = _parse_root(root) + 12 * octave_shift
        resolved = _resolve_progression(progression, root_midi, scale)
        voicings = _voice_lead_progression(
            resolved, center_midi=root_midi, voice_lead=voice_lead, style=voicing_style,
        )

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
            if eff_comping == "block":
                _emit_strike(voicing, t, chord_length_bars * 0.98, 0.78)
            elif eff_comping == "pop_pad":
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
            elif eff_comping == "rnb_syncopated":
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
            elif eff_comping == "arp_broken":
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
            elif eff_comping == "amapiano_rhodes":
                # Airy Amapiano Rhodes 9ths: gentle lush downbeat wash + soft syncopated float
                _emit_strike([bass], t, chord_length_bars * 0.94, 0.74)
                _emit_strike(upper, t, chord_length_bars * 0.58, 0.72)
                _emit_strike(upper, t + 0.625 * chord_length_bars, chord_length_bars * 0.34, 0.60)
            elif eff_comping == "afrobeats_pluck":
                # Bright tresillo/clave-synced Afrobeats marimba/pluck chord bounce
                _emit_strike([bass], t, chord_length_bars * 0.92, 0.78)
                for h_off, h_dur, h_vel in ((0.0, 0.14, 0.80), (0.1875, 0.12, 0.66), (0.375, 0.16, 0.76),
                                            (0.625, 0.14, 0.74), (0.875, 0.11, 0.68)):
                    _emit_strike(upper, t + h_off * chord_length_bars, h_dur * chord_length_bars, h_vel)
            elif eff_comping == "ukg_stabs":
                # Skippy 2-step swung UK Garage organ/EP chord stabs (~63% swing on off-16ths)
                _emit_strike([bass], t, chord_length_bars * 0.45, 0.80)
                for h_off, h_dur, h_vel in ((0.0, 0.14, 0.82), (0.204, 0.11, 0.68), (0.579, 0.12, 0.74), (0.75, 0.14, 0.76)):
                    _emit_strike(upper, t + h_off * chord_length_bars, h_dur * chord_length_bars, h_vel)
            elif eff_comping == "melodic_techno_arp":
                # Hypnotic melodic techno pad anchor + rolling 16th emotive upper arp
                _emit_strike([bass], t, chord_length_bars * 0.96, 0.78)
                arp_pool = list(upper) + (list(reversed(upper[1:-1])) if len(upper) > 2 else [])
                steps = max(4, int(round(chord_length_bars * (n_eighths_bar * 2 if is_odd_meter else 16))))
                step_d = chord_length_bars / steps
                for s_idx in range(steps):
                    pitch = arp_pool[s_idx % len(arp_pool)]
                    accent = 0.82 if s_idx % 4 == 0 else (0.72 if s_idx % 2 == 0 else 0.58)
                    notes.append({
                        "midi": pitch,
                        "time_bars": max(0.0, t + s_idx * step_d),
                        "duration_bars": step_d * 0.78,
                        "velocity": accent,
                    })
            elif eff_comping == "neosoul_rhodes":
                # Silky Dilla-pocket Neo-Soul Rhodes: lush sustained chord + laid-back pickup push
                _emit_strike([bass], t, chord_length_bars * 0.96, 0.80)
                _emit_strike(upper, t + 0.006 * chord_length_bars, chord_length_bars * 0.64, 0.76)
                _emit_strike(upper, t + 0.695 * chord_length_bars, chord_length_bars * 0.27, 0.66)
            elif eff_comping == "phonk_dark":
                # Ominous Memphis sustained dark chords + beat-4 tension hit
                _emit_strike(voicing, t, chord_length_bars * 0.72, 0.82)
                _emit_strike(upper, t + 0.75 * chord_length_bars, chord_length_bars * 0.22, 0.74)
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
                "voicing_style": voicing_style,
                "comping": eff_comping,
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
            str,
            Field(description="Bass style: 'root', 'octaves', 'walking' (in-key diatonic walk honoring slash bass), 'eighths', '808_trap', '808_uk_drill', 'offbeat_house', 'rolling_16th', 'dnb_2step', 'acid_303', 'amapiano' ('amapiano_log'), 'afrobeats', 'uk_garage' ('ukg'/'2step'), 'melodic_techno' ('afterlife'), 'rnb_neosoul' ('neosoul'/'rnb'), or 'phonk' ('drift_phonk'/'memphis')."),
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
        `bar_length`. Supports slash-chord bass lines (`C/G`, `Dm7/F`, `G13/B`), diatonic walking bass,
        trap/UK Drill/Phonk 808s with FL native `slide=True` glides, Amapiano log drum, Afrobeats,
        UK Garage, Melodic Techno, Neo-Soul, House, DnB, and Acid 303.
        """
        eff_style = _resolve_bass_style(pattern_style)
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
        is_808_sub = eff_style in ("808_uk_drill", "808_trap", "phonk")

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
            is_slash_chord = bool(resolved[idx].get("is_slash"))
            if eff_style == "root":
                notes.append({"midi": r, "time_bars": t, "duration_bars": bar_length * 0.96, "velocity": 0.88})

            elif eff_style == "octaves":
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

            elif eff_style == "walking":
                # Strict diatonic walking bass (honoring explicit slash bass on beat 1!)
                b1 = r if (is_slash_chord or (r % 12) in scale_pcs) else _in_scale_step(r, 0)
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

            elif eff_style == "eighths":
                n_steps_8 = n_eighths_bar if is_odd_meter else 8
                step_8 = bar_length / float(n_steps_8)
                for i in range(n_steps_8):
                    notes.append({
                        "midi": r,
                        "time_bars": t + i * step_8,
                        "duration_bars": step_8 * 0.9,
                        "velocity": 0.86 if i % 2 == 0 else 0.70,
                    })

            elif eff_style == "808_trap":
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

            elif eff_style == "808_uk_drill":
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

            elif eff_style == "offbeat_house":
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

            elif eff_style == "rolling_16th":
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

            elif eff_style == "dnb_2step":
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

            elif eff_style == "acid_303":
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

            elif eff_style == "amapiano":
                # Signature syncopated Amapiano log-drum bassline with rhythmic knock bounces & octave fills
                fifth = _in_scale_step(r, 4)
                n_16 = n_16ths_bar if is_odd_meter else 16
                step_16 = bar_length / float(n_16)
                log_seq = (
                    (0, 2.4, r, 0.95),
                    (3, 2.2, r, 0.86),
                    (7, 1.8, fifth, 0.88),
                    (10, 2.4, r, 0.92),
                    (13, 1.4, min(60, r + 12), 0.84),
                    (15, 0.9, fifth, 0.78),
                )
                for st_i, dur_s, pitch, vel in log_seq:
                    if st_i >= n_16:
                        continue
                    s_t = t + st_i * step_16
                    dur = min(dur_s * step_16, max(0.015625, (t + bar_length) - s_t))
                    notes.append({"midi": pitch, "time_bars": s_t, "duration_bars": dur, "velocity": vel})

            elif eff_style == "afrobeats":
                # Tresillo/clave-synced warm Afrobeats sub/log bass
                fifth = _in_scale_step(r, 4)
                n_16 = n_16ths_bar if is_odd_meter else 16
                step_16 = bar_length / float(n_16)
                afro_seq = (
                    (0, 5.2, r, 0.94),
                    (6, 3.4, r, 0.86),
                    (10, 3.6, r if idx % 2 == 0 else fifth, 0.90),
                    (14, 1.7, _approach_note(r, next_r), 0.80),
                )
                for st_i, dur_s, pitch, vel in afro_seq:
                    if st_i >= n_16:
                        continue
                    s_t = t + st_i * step_16
                    dur = min(dur_s * step_16, max(0.015625, (t + bar_length) - s_t))
                    notes.append({"midi": pitch, "time_bars": s_t, "duration_bars": dur, "velocity": vel})

            elif eff_style == "uk_garage":
                # Skippy bouncy 2-step UK Garage organ/sub bass (~63% swing on off-16ths)
                third = _in_scale_step(r, 2)
                fifth = _in_scale_step(r, 4)
                n_16 = n_16ths_bar if is_odd_meter else 16
                step_16 = bar_length / float(n_16)
                swing_off = 0.0165 * (16.0 / float(n_16)) * bar_length
                ukg_seq = (
                    (0, 2.2, r, 0.94),
                    (3, 2.0, third, 0.84),
                    (7, 2.2, r, 0.88),
                    (10, 2.6, fifth, 0.90),
                    (14, 1.6, min(60, r + 12) if idx % 2 == 1 else third, 0.82),
                )
                for st_i, dur_s, pitch, vel in ukg_seq:
                    if st_i >= n_16:
                        continue
                    s_t = t + st_i * step_16 + (swing_off if st_i % 2 == 1 else 0.0)
                    if s_t >= t + bar_length - 1e-5:
                        continue
                    dur = min(dur_s * step_16, max(0.015625, (t + bar_length) - s_t))
                    notes.append({"midi": pitch, "time_bars": s_t, "duration_bars": dur, "velocity": vel})

            elif eff_style == "melodic_techno":
                # Driving hypnotic rolling 16th minor bassline pumping around 4-on-floor kicks
                fifth = _in_scale_step(r, 4)
                b7 = _in_scale_step(r, -1)
                n_16 = n_16ths_bar if is_odd_meter else 16
                step_16 = bar_length / float(n_16)
                for step_i in range(n_16):
                    if step_i % 4 == 0:
                        continue  # duck 4-on-floor kick
                    sub = step_i % 4
                    vel = 0.74 if sub == 1 else (0.92 if sub == 2 else 0.82)
                    if step_i == n_16 - 1:
                        pitch = min(64, r + 12)
                    elif step_i == n_16 - 2 and idx % 2 == 1:
                        pitch = b7
                    elif step_i == 6:
                        pitch = fifth
                    else:
                        pitch = r
                    notes.append({
                        "midi": pitch,
                        "time_bars": t + step_i * step_16,
                        "duration_bars": step_16 * 0.86,
                        "velocity": vel,
                    })

            elif eff_style == "rnb_neosoul":
                # Silky melodic warm Neo-Soul bass with chord-tone pocket & laid-back push
                third = _in_scale_step(r, 2)
                fifth = _in_scale_step(r, 4)
                n_16 = n_16ths_bar if is_odd_meter else 16
                step_16 = bar_length / float(n_16)
                dilla_push = 0.008 * bar_length if not is_odd_meter else 0.0
                ns_seq = (
                    (0, 5.4, r, 0.90),
                    (6, 2.4, third, 0.76),
                    (9, 4.2, fifth, 0.82),
                    (14, 1.8, _approach_note(fifth, next_r), 0.74),
                )
                for st_i, dur_s, pitch, vel in ns_seq:
                    if st_i >= n_16:
                        continue
                    s_t = t + st_i * step_16 + (dilla_push if st_i > 0 else 0.0)
                    if s_t >= t + bar_length - 1e-5:
                        continue
                    dur = min(dur_s * step_16, max(0.015625, (t + bar_length) - s_t))
                    notes.append({"midi": pitch, "time_bars": s_t, "duration_bars": dur, "velocity": vel})

            elif eff_style == "phonk":
                # Distorted Memphis 808 half-time bounce with aggressive dark slides
                n_16 = n_16ths_bar if is_odd_meter else 16
                step_16 = bar_length / float(n_16)
                s0 = 0
                s1 = max(2, min(n_16 - 4, int(round(n_16 * 0.375))))
                s2 = max(s1 + 2, min(n_16 - 2, int(round(n_16 * 0.625))))
                notes.append({"midi": r, "time_bars": t + s0 * step_16, "duration_bars": max(1, s1 - s0) * step_16 * 0.92, "velocity": 0.98})
                notes.append({"midi": r, "time_bars": t + s1 * step_16, "duration_bars": max(1, s2 - s1) * step_16 * 0.90, "velocity": 0.90})
                notes.append({"midi": r, "time_bars": t + s2 * step_16, "duration_bars": max(1, n_16 - s2) * step_16 * 0.94, "velocity": 0.95})
                sl_step = min(n_16 - 1, s2 + max(1, (n_16 - s2) // 2))
                if sl_step > s2:
                    s_target = _musical_808_slide_target(r, resolved[idx], next_r, prefer_up=(idx % 2 == 0))
                    notes.append({
                        "midi": s_target,
                        "time_bars": t + sl_step * step_16,
                        "duration_bars": max(1, n_16 - sl_step) * step_16 * 0.78,
                        "velocity": 0.88,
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
                "style": eff_style,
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
            Field(description="Genre drum pattern from `gen_list_drum_patterns` or alias ('amapiano', 'afrobeats', 'uk_garage'/'ukg'/'2step', 'melodic_techno'/'afterlife', 'rnb_neosoul'/'neosoul'/'rnb', 'phonk'/'drift_phonk'/'memphis', 'lofi', 'trap', 'trap_halftime', 'dark_trap', 'uk_drill', 'atl_trap', 'dnb', 'melodic_house', 'techno', 'boom_bap', 'boom_bap_swing', 'house', 'four_on_floor', 'reggaeton', 'rock')."),
        ] = "boom_bap",
        midi_map: Annotated[
            dict[str, int] | None,
            Field(description="Optional drum-voice-to-MIDI-note overrides for keys {'kick','snare','clhat','ophat','clap','tom','ride','cowbell'}; defaults to GM drum map (kick=36, snare=38, clhat=42, ophat=46, clap=39, tom=45, ride=51, cowbell=56)."),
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
                       "clap": 39, "tom": 45, "ride": 51, "cowbell": 56}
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

    def _extract_flp_notes_for_tool(
        flp_path_val: str,
        *,
        pattern_index_val: int | None,
        pattern_val: int | None,
        source_channel_val: int | None,
        prefer_drums: bool = False,
    ) -> tuple[list[dict[str, Any]], float, float, dict[str, Any], list[dict[str, Any]]]:
        from ..compose_context import extract_flp_source_notes

        eff_pat = pattern_index_val if pattern_index_val is not None else pattern_val
        ext = extract_flp_source_notes(
            flp_path_val,
            pattern_index=eff_pat,
            channel=source_channel_val,
            prefer_drums=prefer_drums,
        )
        meta: dict[str, Any] = {
            "path": ext["path"],
            "pattern_index": ext["pattern_index"],
            "pattern_name": ext["pattern_name"],
            "channel": ext["channel"],
            "channel_name": ext["channel_name"],
            "role": ext["role"],
            "note_count": ext["note_count"],
            "total_source_notes": ext["total_source_notes"],
            "truncated": ext["truncated"],
            "beats_per_bar": ext["beats_per_bar"],
            "tempo": ext["tempo"],
            "ppq": ext["ppq"],
        }
        if ext.get("bass_channel") is not None:
            meta["bass_channel"] = ext["bass_channel"]
            meta["bass_channel_name"] = ext.get("bass_channel_name")
        return ext["notes"], float(ext["beats_per_bar"]), float(ext["tempo"]), meta, list(ext.get("bass_notes") or ())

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
            Field(description="Optional 0-based Channel Rack index to read harmonic/melodic context from `flp_path` or FL's Piano Roll (when `source_notes` is omitted)."),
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
            Field(description="Optional genre style hint for `'bass_locked'` / `'drum_variation'` (e.g. 'trap', 'uk_drill', 'amapiano', 'afrobeats', 'uk_garage', 'melodic_techno', 'rnb_neosoul', 'phonk'; default 'trap')."),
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
            float | None,
            Field(description="Quarter-note beats per bar for odd-meter alignment and tick/beat conversion (4.0 = 4/4, 5.0 = 5/4, 3.5 = 7/8, 3.0 = 6/8 or 3/4). Auto-derived when `flp_path` is provided; otherwise defaults to 4.0."),
        ] = None,
        pattern: Annotated[int | None, Field(description=_GenPatternDesc)] = None,
        flp_path: Annotated[
            str | None,
            Field(description="Optional saved `.flp` project path (e.g. from `flp_sketch_beat`). When `source_notes` is omitted, automatically extracts the best melodic/chord (or drum for `drum_variation`) notes and `beats_per_bar` offline in one call."),
        ] = None,
        pattern_index: Annotated[
            int | None,
            Field(description="Optional 1-based pattern index to extract from `flp_path` (overrides automatic best-pattern selection)."),
        ] = None,
        clear_first: Annotated[bool, Field(description=_GenClearDesc)] = True,
        dry_run: Annotated[
            bool,
            Field(description="If True (default), return the analyzed musical context and generated notes without editing FL Studio; set False to emit into `target_channel`."),
        ] = True,
    ) -> dict[str, Any]:
        """Generate a harmony- and groove-aware companion part (`bass_locked`, `countermelody`, `harmony_pad`, `drum_variation`) matched to existing project notes.

        Reads existing notes from `flp_path` (offline `.flp` 1-call handoff), `source_channel` (live FL Piano Roll),
        or offline `source_notes` / `lead_notes`, infers key, bar-by-bar chords, melodic gaps, and groove, then
        composes a tailored companion part. Preview with `dry_run=True` first; set `dry_run=False` with
        `target_channel` to write directly into FL Studio's Piano Roll (including native FL slides).
        """
        from ..compose_context import analyze_musical_context, compose_companion, normalize_notes

        extracted_from_flp: dict[str, Any] | None = None
        extracted_bpb: float | None = None
        extracted_bass_notes: list[dict[str, Any]] | None = None
        src = source_notes
        if src is None and flp_path is not None:
            src, extracted_bpb, _extracted_bpm, extracted_from_flp, raw_bass = _extract_flp_notes_for_tool(
                flp_path,
                pattern_index_val=pattern_index,
                pattern_val=pattern,
                source_channel_val=source_channel,
                prefer_drums=(role == "drum_variation" and source_channel is None),
            )
            extracted_bass_notes = raw_bass or None
        elif src is None:
            res = stage_and_run(
                [{"action": "export_only"}],
                channel=source_channel,
                pattern=pattern,
                require_target=source_channel is not None or pattern is not None,
            )
            if not res.get("ok"):
                return res
            src = (res.get("state") or {}).get("notes") or []

        eff_bpb = _finite_range(
            "beats_per_bar",
            beats_per_bar if beats_per_bar is not None else (extracted_bpb if extracted_bpb is not None else 4.0),
            1.0,
            16.0,
        )
        is_odd_meter = abs(eff_bpb - 4.0) > 1e-6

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

        ctx = analyze_musical_context(
            src,
            bars=bars,
            beats_per_bar=eff_bpb,
            lead_notes=leads,
            bass_notes=extracted_bass_notes,
        )
        eff_kicks = (
            normalize_notes(kicks, beats_per_bar=eff_bpb, include_slides=True)
            if (is_odd_meter and kicks is not None)
            else kicks
        )
        if is_odd_meter and eff_kicks is None and role == "bass_locked":
            eff_kicks = _odd_meter_default_kicks(int(bars or ctx.get("bars") or 4), eff_bpb)
        eff_drums = (
            normalize_notes(src, beats_per_bar=eff_bpb, include_slides=True)
            if (is_odd_meter and role == "drum_variation")
            else (src if role == "drum_variation" else None)
        )
        eff_leads = (
            normalize_notes(leads, beats_per_bar=eff_bpb, include_slides=False)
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
            beats_per_bar=eff_bpb,
        )
        if dry_run:
            out_dry: dict[str, Any] = {
                **built,
                "dry_run": True,
                "beats_per_bar": float(eff_bpb),
                "context": {"key": ctx["key"], "progression": ctx["progression_summary"]},
            }
            if extracted_from_flp is not None:
                out_dry["extracted_from_flp"] = extracted_from_flp
            return out_dry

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
            "beats_per_bar": float(eff_bpb),
            "emit": emit,
        }
        if extracted_from_flp is not None:
            out["extracted_from_flp"] = extracted_from_flp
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
            Field(description="0-based source Channel Rack index whose timing & velocity pocket will be extracted from `flp_path` or FL's Piano Roll (omit if passing `source_notes`)."),
        ] = None,
        target_channel: Annotated[
            int | None,
            Field(description="0-based target Channel Rack index whose Piano Roll notes will receive the extracted groove (omit if passing `target_notes`)."),
        ] = None,
        source_notes: Annotated[
            list[dict[str, Any]] | None,
            Field(description="Optional explicit source note list to extract the meter-aware groove from offline."),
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
            Field(description="How strongly to blend note velocities toward the source's accent contour (0.0..1.0, default 0.5)."),
        ] = 0.5,
        beats_per_bar: Annotated[
            float | None,
            Field(description="Quarter-note beats per bar for odd-meter tick/beat conversion (4.0 = 4/4, 5.0 = 5/4, 3.5 = 7/8, 3.0 = 6/8 or 3/4). Auto-derived when `flp_path` is provided; otherwise defaults to 4.0."),
        ] = None,
        pattern: Annotated[int | None, Field(description=_GenPatternDesc)] = None,
        flp_path: Annotated[
            str | None,
            Field(description="Optional saved `.flp` project path. When `source_notes` is omitted, extracts groove source notes and `beats_per_bar` directly from the `.flp` offline."),
        ] = None,
        pattern_index: Annotated[
            int | None,
            Field(description="Optional 1-based pattern index to extract from `flp_path`."),
        ] = None,
        dry_run: Annotated[
            bool,
            Field(description="If True (default), preview the extracted groove profile and shifted notes without modifying FL Studio; set False to write back to `target_channel`."),
        ] = True,
    ) -> dict[str, Any]:
        """Extract a meter-aware micro-timing swing and velocity groove template from one channel (or `.flp` file) and apply it to another channel's Piano Roll notes.

        Use to make rigid synth, bass, or hi-hat lines sit in the exact human pocket of a live
        drum groove or breakbeat. Supports offline `.flp` files, note arrays, or live FL Piano Roll
        channels; preview with `dry_run=True` before writing with `dry_run=False`.
        """
        from ..compose_context import transfer_groove

        extracted_from_flp: dict[str, Any] | None = None
        extracted_bpb: float | None = None
        src = source_notes
        if src is None and flp_path is not None:
            src, extracted_bpb, _extracted_bpm, extracted_from_flp, _raw_bass = _extract_flp_notes_for_tool(
                flp_path,
                pattern_index_val=pattern_index,
                pattern_val=pattern,
                source_channel_val=source_channel,
                prefer_drums=False,
            )
        elif src is None:
            sres = stage_and_run(
                [{"action": "export_only"}],
                channel=source_channel,
                pattern=pattern,
                require_target=source_channel is not None or pattern is not None,
            )
            if not sres.get("ok"):
                return sres
            src = (sres.get("state") or {}).get("notes") or []

        eff_bpb = _finite_range(
            "beats_per_bar",
            beats_per_bar if beats_per_bar is not None else (extracted_bpb if extracted_bpb is not None else 4.0),
            1.0,
            16.0,
        )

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
            beats_per_bar=eff_bpb,
        )
        if dry_run:
            out_dry: dict[str, Any] = {**res, "dry_run": True, "beats_per_bar": float(eff_bpb)}
            if extracted_from_flp is not None:
                out_dry["extracted_from_flp"] = extracted_from_flp
            return out_dry

        emit = _emit_notes_to_piano_roll(
            res["notes"],
            clear_first=True,
            channel=target_channel,
            pattern=pattern,
        )
        out: dict[str, Any] = {
            **res,
            "ok": bool(emit.get("ok")),
            "dry_run": False,
            "beats_per_bar": float(eff_bpb),
            "emit": emit,
        }
        if extracted_from_flp is not None:
            out["extracted_from_flp"] = extracted_from_flp
        return out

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
            Field(description="Optional 0-based Channel Rack index to read harmonic/melodic/drum context from `flp_path` or FL Studio's Piano Roll when `source_notes` is omitted."),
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
        flp_path: Annotated[
            str | None,
            Field(description="Optional saved `.flp` project path (e.g. from `flp_sketch_beat`). When `source_notes` is omitted, extracts the best melodic/chord (or drum for `drum_variation`) notes, `beats_per_bar`, and `tempo` automatically in one call."),
        ] = None,
        pattern_index: Annotated[
            int | None,
            Field(description="Optional 1-based pattern index to extract from `flp_path` (overrides automatic best-pattern selection)."),
        ] = None,
        key: Annotated[
            str | None,
            Field(description="Optional explicit musical key root (e.g. 'A', 'F#', 'C', 'F# minor'). Honored even when `source_notes` or `flp_path` are provided (sets `key_source='explicit'`)."),
        ] = None,
        scale: Annotated[
            str | None,
            Field(description="Optional explicit musical scale ('minor' or 'major'). Honored even when `source_notes` or `flp_path` are provided; defaults to 'minor' when composing without source notes."),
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
            float | None,
            Field(description="Quarter-note beats per bar for odd-meter alignment, tick/beat conversion, and audition duration (4.0 = 4/4, 5.0 = 5/4, 3.5 = 7/8, 3.0 = 6/8 or 3/4). Auto-derived when `flp_path` is provided; otherwise defaults to 4.0."),
        ] = None,
        dry_run: Annotated[
            bool,
            Field(description="If True, generate and register takes without creating FL patterns or staging notes; False (default) stages each take when `target_channel` is supplied."),
        ] = False,
    ) -> dict[str, Any]:
        """Generate 2–6 genuinely distinct companion part takes (`bass_locked`, `countermelody`, `harmony_pad`, `drum_variation`), optionally stage each into its own FL Studio pattern and audition via offline synthesis or live capture.

        Reads harmonic/drum context from `flp_path` (1-call offline `.flp` handoff), `source_notes` (offline),
        or `source_channel` (live FL Piano Roll), creates distinct takes with varied seeds, densities, and
        musical treatments, stages them via `file_bridge` when `dry_run=False` and `target_channel` is given,
        optionally synthesizes or records audition clips (`_media`), and updates the Session Console Takes panel.
        """
        from .. import compose_context, session_console, variations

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

        extracted_from_flp: dict[str, Any] | None = None
        extracted_bpb: float | None = None
        extracted_bpm: float | None = None
        extracted_bass_notes: list[dict[str, Any]] | None = None
        src = source_notes
        if src is None and flp_path is not None:
            src, extracted_bpb, extracted_bpm, extracted_from_flp, raw_bass = _extract_flp_notes_for_tool(
                flp_path,
                pattern_index_val=pattern_index,
                pattern_val=pattern,
                source_channel_val=source_channel,
                prefer_drums=(role == "drum_variation" and source_channel is None),
            )
            extracted_bass_notes = raw_bass or None
        elif src is None and source_channel is not None:
            res = stage_and_run(
                [{"action": "export_only"}],
                channel=source_channel,
                pattern=pattern,
                require_target=True,
            )
            if not res.get("ok"):
                return res
            src = (res.get("state") or {}).get("notes") or []

        eff_bpb = _finite_range(
            "beats_per_bar",
            beats_per_bar if beats_per_bar is not None else (extracted_bpb if extracted_bpb is not None else 4.0),
            1.0,
            16.0,
        )
        is_odd_meter = abs(eff_bpb - 4.0) > 1e-6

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
                cap_sec = max(1.0, min(8.0, float(bars) * float(eff_bpb) * 60.0 / tempo))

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
            compose_context.normalize_notes(src, beats_per_bar=eff_bpb, include_slides=True)
            if (is_odd_meter and src is not None)
            else src
        )
        eff_kicks = (
            compose_context.normalize_notes(kicks, beats_per_bar=eff_bpb, include_slides=True)
            if (is_odd_meter and kicks is not None)
            else kicks
        )
        if is_odd_meter and eff_kicks is None and role == "bass_locked":
            eff_kicks = _odd_meter_default_kicks(bars, eff_bpb)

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
                    beats_per_bar=eff_bpb,
                    bass_notes=extracted_bass_notes,
                )
            extra_kw: dict[str, Any] = {}
            if (
                extracted_bass_notes
                and getattr(variations.generate_compose_variations, "__module__", None) == variations.__name__
            ):
                extra_kw["bass_notes"] = extracted_bass_notes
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
                **extra_kw,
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
            result["beats_per_bar"] = float(eff_bpb)
            if extracted_from_flp is not None:
                result["extracted_from_flp"] = extracted_from_flp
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
            synth_bpm = float(extracted_bpm) if extracted_bpm is not None else 124.0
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
                        bpm=synth_bpm,
                        beats_per_bar=eff_bpb,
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
