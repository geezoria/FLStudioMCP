"""Read and write FL Studio Score files (`.fsc`), the Piano roll's note-only presets.

An `.fsc` is a tiny FLhd/FLdt file (header format 16, not 0 like a project). All
609 factory scores of FL Studio 2026 (`Data/Patches/Scores`) hold:

- `199` FL version string (ASCII, NUL-terminated),
- optionally `159` build, `28`, `37` (FL 11 and 20.9 saves),
- `65` the pattern number (always 0 in factory scores),
- `224` the notes.

FL 8.1 and later write the 24-byte `FL_PatternNotes` record that
`flp_builder.encode_pattern_note` produces. FL 3.0 to 4.5 wrote a 20-byte record:
the key is one byte and the group and release bytes are missing. When a payload
length is divisible by both sizes, the saving FL version decides.

Positions and lengths are ticks at the file's PPQ (96 for nearly all factory
scores; some use 384 or 768). Nothing here touches FL Studio itself.
"""

from __future__ import annotations

import math
import os
import re
import struct
import tempfile
from pathlib import Path
from typing import Any

from . import flp_builder, flp_parser, flp_writer, paths

FSC_FORMAT = 16
DEFAULT_FL_VERSION = flp_builder._DEFAULT_FL_VERSION  # "24.2.99.4720"
_MAX_FSC_BYTES = 16 * 1024 * 1024
_MAX_NOTES = 100_000
_LEGACY_VERSION_LIMIT = (8, 0)  # FL < 8 wrote 20-byte note records
_SAFE_NAME_RE = re.compile(r"[^A-Za-z0-9 _.\-()#&+]+")


def _version_tuple(text: str | None) -> tuple[int, ...]:
    if not text:
        return ()
    return tuple(int(v) for v in re.findall(r"\d+", text)[:3])


# --------------------------------------------------------------------------- decoding


def _decode_modern(raw: bytes, ppq: int, beats_per_bar: float) -> list[dict[str, Any]]:
    notes = []
    for pos in range(0, len(raw), 24):
        tick, flags, ch, length, key, group, fine, _u1, rel, mch, pan, vel, modx, mody = struct.unpack_from(
            "<IHHIHHBBBBBBBB", raw, pos
        )
        notes.append(_note_dict(tick, flags, ch, length, key, fine, mch, pan, vel, modx, mody, ppq, beats_per_bar,
                                group=group, release=rel))
    return notes


def _decode_legacy(raw: bytes, ppq: int, beats_per_bar: float) -> list[dict[str, Any]]:
    notes = []
    for pos in range(0, len(raw), 20):
        tick, flags, ch, length, key, fine, _u1, mch, pan, vel, modx, mody = struct.unpack_from(
            "<IHHIBBBBBBBB", raw, pos
        )
        notes.append(_note_dict(tick, flags, ch, length, key, fine, mch, pan, vel, modx, mody, ppq, beats_per_bar,
                                group=None, release=None))
    return notes


def _note_dict(tick, flags, ch, length, key, fine, mch, pan, vel, modx, mody, ppq, beats_per_bar, *, group, release):
    ticks_per_bar = ppq * beats_per_bar
    return {
        "midi": key,
        "position_ticks": tick,
        "length_ticks": length,
        "time_bars": round(tick / ticks_per_bar, 6),
        "duration_bars": round(length / ticks_per_bar, 6),
        "time": round(tick / ppq, 6),
        "duration": round(length / ppq, 6),
        "velocity": round(vel / 128.0, 4),
        "pan": round((pan - 64) / 64.0, 4),
        "channel": ch,
        "color": mch & 0x0F,
        "slide": bool(flags & 0x0008),
        "porta": bool(flags & 0x0010),
        "muted": bool(flags & 0x8000),
        "fine_pitch": fine,
        "release": release,
        "group": group,
        "mod_x": modx,
        "mod_y": mody,
    }


def _plausible(notes: list[dict[str, Any]], legacy: bool) -> bool:
    for n in notes:
        if n["midi"] > 131 or round(n["pan"] * 64 + 64) > 128 or round(n["velocity"] * 128) > 128:
            return False
        if not legacy and (n["release"] > 128 or n["fine_pitch"] > 240):
            return False
    return True


def decode_score_notes(raw: bytes, *, fl_version: str | None = None, ppq: int = 96,
                       beats_per_bar: float = 4.0, require_modern: bool = False) -> tuple[str, list[dict[str, Any]]]:
    """Decode an event-224 payload. Returns `(record_layout, notes)`, layout `"24"` or `"20"`."""
    if isinstance(ppq, bool) or not isinstance(ppq, int) or ppq <= 0:
        raise ValueError(f"ppq must be a positive integer, got {ppq!r}")
    bpb = _finite(beats_per_bar, "beats_per_bar")
    if bpb <= 0:
        raise ValueError(f"beats_per_bar must be > 0, got {beats_per_bar!r}")
    raw = bytes(raw)
    if not raw:
        return "24", []
    fits24, fits20 = len(raw) % 24 == 0, len(raw) % 20 == 0
    version = _version_tuple(fl_version)
    is_modern_evidence = require_modern or (bool(version) and version >= _LEGACY_VERSION_LIMIT)
    if is_modern_evidence:
        if not fits24:
            ver_label = f"FL {fl_version}" if fl_version else "modern FL header"
            raise ValueError(
                f"Corrupt modern score ({ver_label}): note payload of {len(raw)} bytes is not a multiple of 24 "
                "(refusing legacy 20-byte fallback)"
            )
        if len(raw) // 24 > _MAX_NOTES:
            raise ValueError("Score exceeds the 100000-note limit")
        notes = _decode_modern(raw, ppq, bpb)
        if not _plausible(notes, False):
            ver_label = f"FL {fl_version}" if fl_version else "modern FL header"
            raise ValueError(
                f"Corrupt modern score ({ver_label}): 24-byte note records failed validation "
                "(refusing legacy 20-byte fallback)"
            )
        return "24", notes

    if not (fits24 or fits20):
        raise ValueError(f"Score note payload of {len(raw)} bytes matches neither the 24- nor the 20-byte layout")
    prefer_legacy = fits20 and (not fits24 or (bool(version) and version < _LEGACY_VERSION_LIMIT))
    order = (True, False) if prefer_legacy else (False, True)
    exceeded_limit = False
    for legacy in order:
        if (legacy and not fits20) or (not legacy and not fits24):
            continue
        if len(raw) // (20 if legacy else 24) > _MAX_NOTES:
            exceeded_limit = True
            continue
        notes = (_decode_legacy if legacy else _decode_modern)(raw, ppq, bpb)
        if _plausible(notes, legacy):
            return ("20" if legacy else "24"), notes
    if exceeded_limit:
        raise ValueError("Score exceeds the 100000-note limit")
    raise ValueError("Score note records failed validation in both the 24- and 20-byte layouts")


def _parse_fsc_bytes(data: bytes, *, beats_per_bar: float = 4.0) -> dict[str, Any]:
    if len(data) < 22 or data[:4] != b"FLhd":
        raise ValueError("Expected an FLhd score header")
    size, fmt, channel_count, ppq = struct.unpack_from("<IHHH", data, 4)
    if size != 6 or data[14:18] != b"FLdt":
        raise ValueError("Unsupported score header or missing FLdt chunk")
    if fmt != FSC_FORMAT:
        raise ValueError(f"Not a Score file: FLhd format {fmt} (scores use {FSC_FORMAT})")
    if not ppq:
        raise ValueError("Score header has PPQ 0")
    if struct.unpack_from("<I", data, 18)[0] != len(data) - 22:
        raise ValueError("Incomplete or inconsistent FLdt chunk length")
    fl_version = None
    pattern = None
    raw_notes = b""
    events: list[int] = []
    extra: dict[str, int] = {}
    for key, payload in flp_parser._events(memoryview(data)[22:]):
        events.append(key)
        if key == 199:
            fl_version = bytes(payload).decode("ascii", "replace").rstrip("\0")
        elif key == 65:
            pattern = int.from_bytes(payload, "little")
        elif key == 224:
            raw_notes += bytes(payload)
        elif key < 192:
            extra[str(key)] = int.from_bytes(payload, "little")
    has_modern_header_events = any(k in extra for k in ("159", "28", "37"))
    layout, notes = decode_score_notes(
        raw_notes,
        fl_version=fl_version,
        ppq=ppq,
        beats_per_bar=beats_per_bar,
        require_modern=(fl_version is None and has_modern_header_events),
    )
    return {
        "ok": True,
        "format": fmt,
        "ppq": ppq,
        "channel_count": channel_count,
        "fl_version": fl_version,
        "pattern": pattern,
        "record_bytes": int(layout),
        "events": events,
        "extra_events": extra,
        "note_count": len(notes),
        "notes": notes,
    }


def read_fsc(path: str | Path, *, beats_per_bar: float = 4.0) -> dict[str, Any]:
    """Parse a `.fsc` Score (modern 24-byte or legacy 20-byte notes) into canonical note dicts.

    Notes carry `midi`, `position_ticks`, `length_ticks`, `time_bars`/`duration_bars`
    (bars of `beats_per_bar` quarter notes), `time`/`duration` (quarter notes),
    `velocity` (0..1), `pan` (-1..1), `slide`, `porta`, `muted`, `color` (0..15),
    `fine_pitch`, `release`, `group` (None for 20-byte records), `mod_x`, `mod_y`. Returns `{"ok": False, "error": ...}` on failure.
    """
    file = Path(path).expanduser()
    try:
        if not file.is_file():
            raise ValueError("Expected a regular .fsc file")
        if file.stat().st_size > _MAX_FSC_BYTES:
            raise ValueError("Score exceeds the 16 MiB limit")
        return {**_parse_fsc_bytes(file.read_bytes(), beats_per_bar=beats_per_bar), "path": str(file)}
    except (ValueError, OSError, struct.error) as exc:
        return {"ok": False, "path": str(file), "error": str(exc)}


# --------------------------------------------------------------------------- encoding


def _finite(value: Any, what: str) -> float:
    try:
        number = float(value)
    except (TypeError, ValueError):
        raise ValueError(f"{what} must be a number, got {value!r}") from None
    if not math.isfinite(number):
        raise ValueError(f"{what} must be finite, got {value!r}")
    return number


_POSITION_KEYS = frozenset({
    "position_ticks", "time_bars", "start_bar", "time", "start_sec", "time_sec",
})
_KNOWN_NON_TIMING_KEYS = frozenset({
    "midi", "velocity", "pan", "channel", "color", "slide", "porta", "muted",
    "fine_pitch", "release", "mod_x", "mod_y", "group", "confidence", "raw_midi",
})


def _note_ticks(
    note: dict[str, Any],
    *,
    ppq: int,
    beats_per_bar: float,
    index: int,
    bpm: float = 120.0,
    require_position: bool = True,
) -> tuple[int, int]:
    if isinstance(bpm, bool):
        raise ValueError(f"bpm must be a positive finite number, got {bpm!r}")
    bpm_val = _finite(bpm, "bpm")
    if bpm_val <= 0:
        raise ValueError(f"bpm must be > 0, got {bpm!r}")
    ticks_per_bar = ppq * beats_per_bar
    ticks_per_sec = (bpm_val / 60.0) * ppq
    if "position_ticks" in note:
        pos = _finite(note["position_ticks"], f"note {index} position_ticks")
    elif "time_bars" in note or "start_bar" in note:
        pos = _finite(note.get("time_bars", note.get("start_bar")), f"note {index} time_bars") * ticks_per_bar
    elif "time" in note:
        pos = _finite(note["time"], f"note {index} time") * ppq  # quarter notes
    elif "start_sec" in note or "time_sec" in note:
        raw_sec = note["start_sec"] if "start_sec" in note else note["time_sec"]
        pos = _finite(raw_sec, f"note {index} start_sec") * ticks_per_sec
    elif require_position:
        raise ValueError(
            f"note {index} has no recognized timing key; provide one of "
            "position_ticks, time_bars, start_bar, time, or start_sec"
        )
    else:
        pos = 0.0
    if "length_ticks" in note:
        length = _finite(note["length_ticks"], f"note {index} length_ticks")
    elif "duration_bars" in note or "length_bars" in note:
        length = _finite(note.get("duration_bars", note.get("length_bars")), f"note {index} duration_bars") * ticks_per_bar
    elif "duration" in note:
        length = _finite(note["duration"], f"note {index} duration") * ppq
    elif "duration_sec" in note or "length_sec" in note:
        raw_dur = note["duration_sec"] if "duration_sec" in note else note["length_sec"]
        length = _finite(raw_dur, f"note {index} duration_sec") * ticks_per_sec
    else:
        length = ppq  # one quarter note
    pos_i, len_i = int(round(pos)), int(round(length))
    if pos_i < 0:
        raise ValueError(f"note {index} starts before 0")
    if len_i <= 0:
        raise ValueError(f"note {index} has a non-positive length")
    return pos_i, len_i


def encode_score_notes(notes: list[dict[str, Any]], *, ppq: int = 96, beats_per_bar: float = 4.0,
                       channel: int = 0, bpm: float = 120.0) -> bytes:
    """Encode canonical notes into a sorted 24-byte-per-note event-224 payload."""
    if len(notes) > _MAX_NOTES:
        raise ValueError("Score exceeds the 100000-note limit")
    if isinstance(bpm, bool) or _finite(bpm, "bpm") <= 0:
        raise ValueError(f"bpm must be > 0, got {bpm!r}")
    pairs: list[tuple[int, int, int, bytes]] = []
    multi_note = len(notes) > 1
    for i, note in enumerate(notes):
        if not isinstance(note, dict):
            raise ValueError(f"note {i} must be an object")
        if note.get("midi") is None:
            raise ValueError(f"note {i} needs a `midi` key (0..127)")
        try:
            midi = int(note["midi"])
        except (TypeError, ValueError):
            raise ValueError(f"note {i} `midi` must be an integer 0..127, got {note['midi']!r}") from None
        velocity = _finite(note.get("velocity", 0.78), f"note {i} velocity")
        pan = _finite(note.get("pan", 0.0), f"note {i} pan")
        if not 0.0 <= velocity <= 1.0:
            raise ValueError(f"note {i} velocity must be 0..1, got {velocity}")
        if not -1.0 <= pan <= 1.0:
            raise ValueError(f"note {i} pan must be -1..1, got {pan}")
        group = note.get("group")
        if group is None:
            group = 0  # legacy 20-byte records have no group
        elif (isinstance(group, bool) or not isinstance(group, (int, float)) or not math.isfinite(group)
              or group != int(group)):
            raise ValueError(f"note {i} group must be an integer 0..65535, got {group!r}")
        group = int(group)
        if not 0 <= group <= 0xFFFF:
            raise ValueError(f"note {i} group must be an integer 0..65535, got {group!r}")
        extra_keys = set(note.keys()) - _KNOWN_NON_TIMING_KEYS - _POSITION_KEYS
        pos, length = _note_ticks(
            note,
            ppq=ppq,
            beats_per_bar=beats_per_bar,
            index=i,
            bpm=bpm,
            require_position=(multi_note or bool(extra_keys)),
        )
        record = flp_builder.encode_pattern_note(
            position_ticks=pos,
            length_ticks=length,
            channel=int(note.get("channel", channel)),
            midi=midi,
            velocity=velocity,
            pan=pan,
            color=int(note.get("color", 0)),
            slide=bool(note.get("slide", False)),
            porta=bool(note.get("porta", False)),
            muted=bool(note.get("muted", False)),
            fine_pitch=int(note.get("fine_pitch", 120)),
            release=int(note.get("release") if note.get("release") is not None else 64),
            mod_x=int(note.get("mod_x", 128)),
            mod_y=int(note.get("mod_y", 128)),
            group=group,
        )
        pairs.append((pos, midi, i, record))
    pairs.sort(key=lambda p: (p[0], p[1], p[2]))
    return b"".join(p[3] for p in pairs)


def build_fsc_bytes(notes: list[dict[str, Any]], *, ppq: int = 96, beats_per_bar: float = 4.0,
                    channel: int = 0, fl_version: str = DEFAULT_FL_VERSION, pattern: int = 0,
                    bpm: float = 120.0) -> bytes:
    """Return a complete `.fsc` file: FLhd (format 16) + FLdt [199 version, 65 pattern, 224 notes].

    Notes are always written as 24-byte records, so `fl_version` must be FL 8.0 or later:
    readers decode payloads that fit both sizes as 20-byte records for older versions.
    """
    if not isinstance(ppq, int) or isinstance(ppq, bool) or not 24 <= ppq <= 960:
        raise ValueError("ppq must be an integer between 24 and 960")
    if not math.isfinite(beats_per_bar) or not 0.25 <= beats_per_bar <= 32:
        raise ValueError("beats_per_bar must be between 0.25 and 32")
    if not 0 <= int(pattern) <= 999:
        raise ValueError("pattern must be 0..999")
    if not isinstance(fl_version, str) or not fl_version.isascii() or "\0" in fl_version:
        raise ValueError(f"fl_version must be an ASCII version string, got {fl_version!r}")
    parsed = _version_tuple(fl_version)
    if not parsed or parsed < _LEGACY_VERSION_LIMIT:
        raise ValueError(
            f"fl_version must be 8.0 or later, got {fl_version!r}: scores are written with 24-byte note records"
        )
    enc = flp_writer._encode_event
    body = b"".join((
        enc(199, (fl_version + "\0").encode("ascii")),
        enc(65, int(pattern)),
        enc(224, encode_score_notes(notes, ppq=ppq, beats_per_bar=beats_per_bar, channel=channel, bpm=bpm)),
    ))
    header = b"FLhd" + struct.pack("<IHHH", 6, FSC_FORMAT, 1, ppq)
    return header + b"FLdt" + struct.pack("<I", len(body)) + body


def write_fsc(
    output_path: str | Path,
    notes: list[dict[str, Any]],
    *,
    ppq: int = 96,
    beats_per_bar: float = 4.0,
    channel: int = 0,
    bpm: float = 120.0,
    overwrite: bool = True,
) -> dict[str, Any]:
    """Write `notes` to an `.fsc` Score atomically, after a round-trip parse of the bytes.

    Positions come from `position_ticks`, `time_bars`/`start_bar` (bars), `time`
    (quarter notes), or `start_sec` (seconds converted via `bpm`); lengths from
    `length_ticks`, `duration_bars`/`length_bars`, `duration` (quarter notes, default 1),
    or `duration_sec` (seconds converted via `bpm`). FL loads it from the Piano roll's
    *File > Load score* menu or the Browser.
    """
    out = Path(output_path).expanduser()
    if out.suffix.lower() != ".fsc":
        raise ValueError("output_path must end in .fsc")
    if out.exists() and not overwrite:
        raise ValueError(f"output_path already exists: {out} (pass overwrite=True to replace)")
    if out.exists() and not out.is_file():
        raise ValueError(f"output_path is not a regular file: {out}")
    data = build_fsc_bytes(notes, ppq=ppq, beats_per_bar=beats_per_bar, channel=channel, bpm=bpm)
    verified = _parse_fsc_bytes(data, beats_per_bar=beats_per_bar)
    if verified["note_count"] != len(notes) or verified["record_bytes"] != 24:
        raise ValueError("Round-trip Score verification failed")
    out.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=".flmcp-fsc-", suffix=".fsc", dir=str(out.parent))
    try:
        with os.fdopen(fd, "wb") as fh:
            fh.write(data)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp_name, out)
    except Exception:
        try:
            os.unlink(tmp_name)
        except OSError:
            pass
        raise
    notes_out = verified["notes"]
    return {
        "ok": True,
        "path": str(out),
        "bytes": len(data),
        "ppq": ppq,
        "fl_version": verified["fl_version"],
        "note_count": len(notes_out),
        "length_ticks": max((n["position_ticks"] + n["length_ticks"] for n in notes_out), default=0),
        "hint": "Load it in the Piano roll (File > Load score) or drag it from FL's Browser.",
    }


def staging_score_path(name: str = "fLMCP_Score") -> Path:
    """`<user data>/FL Studio/Presets/Scores/fLMCP/<name>.fsc`, with `name` reduced to a safe file name.

    FL's Browser lists `Presets/Scores`, so a score written here can be loaded
    without a file dialog. `FLMCP_USER_DATA_DIR` moves the root.
    """
    stem = str(name or "").strip()
    if stem.lower().endswith(".fsc"):
        stem = stem[:-4]
    stem = _SAFE_NAME_RE.sub("_", stem).strip(" ._")[:96].strip(" ._") or "fLMCP_Score"
    if stem.upper().split(".")[0] in {"CON", "PRN", "AUX", "NUL", *(f"COM{i}" for i in range(1, 10)),
                                       *(f"LPT{i}" for i in range(1, 10))}:
        stem = "_" + stem
    return paths.user_data_dir() / "FL Studio" / "Presets" / "Scores" / "fLMCP" / f"{stem}.fsc"
