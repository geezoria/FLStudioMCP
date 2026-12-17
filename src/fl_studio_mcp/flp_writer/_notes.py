"""Surgical pattern note decoding, replacement, and transposition for `.flp` files."""

from __future__ import annotations

import struct
from pathlib import Path
from typing import Any

from .. import flp_parser
from ._events import (
    _BIG,
    _PATTERN_CONTEXT_END,
    _encode_event,
    _encode_string,
    _int_param,
    _int_set_param,
    _rebuild,
    _verify,
    _version_of,
    _write_edit_file,
)


def decode_full_notes(raw: bytes | memoryview) -> list[dict[str, Any]]:
    """Every field of FL's 24-byte `ev 224` note records (the parser decodes a subset).

    `velocity` (0..1) and `pan` (-1..1) are exact (raw byte / 128 and (raw - 64) / 64);
    `fine_pitch` (0..240, 120 = centre), `release` (0..128), `mod_x`/`mod_y` (0..255,
    128 = centre) and `group` are FL's raw values; `flags` and `reserved` keep the rest.
    """
    if not raw or len(raw) % 24:
        return []
    notes = []
    for pos in range(0, len(raw), 24):
        tick, flags, ch, length, key, grp, fine, u1, rel, mch, pan, vel, modx, mody = struct.unpack_from(
            "<IHHIHHBBBBBBBB", raw, pos
        )
        notes.append({
            "position_ticks": tick, "length_ticks": length, "channel": ch, "midi": key,
            "velocity": vel / 128.0, "pan": (pan - 64) / 64.0, "color": mch & 0x0F,
            "slide": bool(flags & 0x0008), "porta": bool(flags & 0x0010), "muted": bool(flags & 0x8000),
            "fine_pitch": fine, "release": rel, "mod_x": modx, "mod_y": mody, "group": grp,
            "flags": flags, "reserved": [u1, mch >> 4],
        })
    return notes


def _norm_replace_notes(params: dict[str, Any]) -> dict[str, Any]:
    op = "replace_pattern_notes"
    out: dict[str, Any] = {"pattern": _int_param(op, "pattern", params.get("pattern"), 1, 999)}
    notes = params.get("notes")
    name = params.get("name")
    if notes is None and name is None:
        raise ValueError(f"{op}: give 'notes' (a list; [] clears the pattern) and/or 'name'")
    if notes is not None:
        if not isinstance(notes, list) or any(not isinstance(n, dict) for n in notes):
            raise ValueError(f"{op}: 'notes' must be a list of note objects")
        from .. import flp_builder  # lazy: flp_builder imports flp_writer

        # Encode once at the default PPQ so bad notes fail now, not at commit.
        flp_builder.encode_note_records(notes, ppq=96, beats_per_bar=4.0, where=f"{op}: pattern {out['pattern']}")
        out["notes"] = [dict(n) for n in notes]
    if name is not None:
        if not isinstance(name, str) or not name.strip():
            raise ValueError(f"{op}: 'name' must be a non-empty string")
        out["name"] = name
    return out


def _norm_transpose(params: dict[str, Any]) -> dict[str, Any]:
    op = "transpose_pattern"
    out: dict[str, Any] = {
        "pattern": _int_param(op, "pattern", params.get("pattern"), 1, 999),
        "semitones": _int_param(op, "semitones", params.get("semitones"), -127, 127),
    }
    if out["semitones"] == 0:
        raise ValueError(f"{op}: 'semitones' must be non-zero")
    if params.get("channel") is not None:
        out["channel"] = _int_set_param(op, "channel", params["channel"], 0, 0xFFFF)
    return out


def _replace_pattern_body(
    body: bytes,
    *,
    pattern: int,
    note_payload: bytes | None,
    name: str | None,
    unicode: bool,
) -> bytes:
    """Replace one pattern's `ev 224` notes and/or `ev 193` name inside an FLdt body.

    Every other event, including the pattern's other events and other patterns' runs,
    is copied verbatim. An empty `note_payload` removes the notes; a pattern without a
    name or notes gets them right after its first `ev 65`.
    """
    events = list(flp_parser._iter_raw_events(memoryview(body)))
    cur: int | None = None
    found = has_notes = has_name = False
    for key, payload, _raw in events:
        if key == 65:
            cur = int.from_bytes(payload, "little")
            found = found or cur == pattern
        elif key in _PATTERN_CONTEXT_END:
            cur = None
        elif cur == pattern:
            has_notes = has_notes or key == 224
            has_name = has_name or key == 193
    if not found:
        raise ValueError(f"Pattern {pattern} not found in the project")
    new_notes = _encode_event(224, note_payload) if note_payload else b""
    new_name = _encode_event(193, _encode_string(name, unicode)) if name is not None else b""
    out = bytearray()
    cur = None
    first_run = True
    notes_done = name_done = False
    for key, payload, raw in events:
        if key == 65:
            cur = int.from_bytes(payload, "little")
            out += raw
            if cur == pattern and first_run:
                first_run = False
                if name is not None and not has_name:
                    out += new_name
                    name_done = True
                if note_payload is not None and not has_notes:
                    out += new_notes
                    notes_done = True
            continue
        if key in _PATTERN_CONTEXT_END:
            cur = None
        elif cur == pattern:
            if key == 224 and note_payload is not None:
                if not notes_done:
                    out += new_notes
                    notes_done = True
                continue
            if key == 193 and name is not None:
                if not name_done:
                    out += new_name
                    name_done = True
                continue
        out += raw
    return bytes(out)


def _pattern_note_payloads(body: bytes | memoryview) -> dict[int, bytes]:
    """Every pattern's concatenated `ev 224` payload, keyed by 1-based pattern index."""
    found: dict[int, bytearray] = {}
    cur: int | None = None
    for key, payload, _raw in flp_parser._iter_raw_events(memoryview(body)):
        if key == 65:
            cur = int.from_bytes(payload, "little")
            found.setdefault(cur, bytearray())
        elif key in _PATTERN_CONTEXT_END:
            cur = None
        elif key == 224 and cur is not None:
            found[cur] += payload
    return {k: bytes(v) for k, v in found.items()}


def _find_pattern(info: dict[str, Any], pattern: int) -> dict[str, Any]:
    found = next((p for p in info["patterns"] if p["index"] == pattern), None)
    if found is None:
        raise ValueError(
            f"Pattern {pattern} not found; existing patterns: "
            f"{sorted(p['index'] for p in info['patterns'])}"
        )
    return found


def _replace_notes_bytes(data: bytes, params: dict[str, Any], beats_per_bar: float) -> tuple[bytes, dict[str, Any]]:
    before = flp_parser._inspect(data)
    unicode = _version_of(before) >= (11, 5)
    pattern = params["pattern"]
    pat_before = _find_pattern(before, pattern)
    payload = None
    if "notes" in params:
        from .. import flp_builder  # lazy: flp_builder imports flp_writer

        payload = flp_builder.encode_note_records(
            params["notes"], ppq=int(before["ppq"]), beats_per_bar=beats_per_bar, where=f"Pattern {pattern}",
        )
    body = _replace_pattern_body(
        bytes(data[22:]),
        pattern=pattern,
        note_payload=payload,
        name=params.get("name"),
        unicode=unicode,
    )
    rebuilt = _rebuild(data, body)
    after = _verify(rebuilt)
    pat_after = _find_pattern(after, pattern)
    if payload is not None:
        expected = flp_parser._decode_pattern_notes(payload, _BIG) if payload else []
        written = _pattern_note_payloads(memoryview(rebuilt)[22:]).get(pattern)
        if pat_after.get("notes", []) != expected or written != payload:
            raise ValueError(f"Round-trip verification: pattern {pattern} notes don't match what was written")
    if "name" in params and pat_after.get("name") != params["name"]:
        raise ValueError(f"Round-trip verification: pattern {pattern} name didn't stick")
    if (
        [p for p in before["patterns"] if p["index"] != pattern]
        != [p for p in after["patterns"] if p["index"] != pattern]
    ):
        raise ValueError("Round-trip verification: another pattern changed")
    return rebuilt, {
        "op": "replace_pattern_notes",
        "pattern": pattern,
        "name_before": pat_before.get("name"),
        "name_after": pat_after.get("name"),
        "notes_before": pat_before.get("note_count", 0),
        "notes_after": pat_after.get("note_count", 0),
    }


def _transpose_bytes(data: bytes, params: dict[str, Any], beats_per_bar: float) -> tuple[bytes, dict[str, Any]]:
    del beats_per_bar  # pitch only
    before = flp_parser._inspect(data)
    pattern = params["pattern"]
    semitones = params["semitones"]
    channels = set(params.get("channel") or ())
    _find_pattern(before, pattern)
    out = bytearray()
    cur: int | None = None
    total = moved = clamped = 0
    expected: list[int] = []
    for key, payload, raw in flp_parser._iter_raw_events(memoryview(data)[22:]):
        if key == 65:
            cur = int.from_bytes(payload, "little")
        elif key in _PATTERN_CONTEXT_END:
            cur = None
        elif key == 224 and cur == pattern:
            if len(payload) % 24:
                raise ValueError(f"Pattern {pattern} notes are not 24-byte records; refusing to transpose")
            buf = bytearray(payload)
            for pos in range(0, len(buf), 24):
                total += 1
                channel, = struct.unpack_from("<H", buf, pos + 6)
                key_now, = struct.unpack_from("<H", buf, pos + 12)
                if channels and channel not in channels:
                    expected.append(key_now)
                    continue
                target = key_now + semitones
                new_key = max(0, min(127, target))
                clamped += new_key != target
                moved += 1
                struct.pack_into("<H", buf, pos + 12, new_key)  # only the key; the other 22 bytes stay
                expected.append(new_key)
            out += _encode_event(224, bytes(buf))
            continue
        out += raw
    if moved == 0:
        raise ValueError("transpose_pattern: no notes matched the pattern/channel filter")
    rebuilt = _rebuild(data, bytes(out))
    after = _verify(rebuilt)
    if [n["midi"] for n in _find_pattern(after, pattern).get("notes", [])] != expected:
        raise ValueError(f"Round-trip verification: pattern {pattern} keys don't match the transposition")
    return rebuilt, {
        "op": "transpose_pattern",
        "pattern": pattern,
        "semitones": semitones,
        "channels": sorted(channels) or None,
        "notes_total": total,
        "notes_transposed": moved,
        "notes_clamped": clamped,
    }


def replace_pattern_notes(
    source_path: str | Path,
    output_path: str | Path | None = None,
    *,
    pattern: int,
    notes: list[dict[str, Any]] | None = None,
    name: str | None = None,
    beats_per_bar: float = 4.0,
    overwrite: bool = False,
    dry_run: bool = True,
) -> dict[str, Any]:
    """Replace an existing pattern's notes (`ev 224`) and/or name (`ev 193`), copy-on-write.

    `pattern` is 1-based. Notes take `flp_builder.encode_note_records` fields (`midi`,
    `position_ticks` or 0-based `start_bar`, `length_ticks` or `length_bars`, `channel`,
    `velocity`, `pan`, `color`, `slide`, `porta`, `muted`, `fine_pitch`, `release`,
    `mod_x`, `mod_y`, `group`); `[]` clears the pattern. The written notes are read back
    and compared before anything is saved.
    """
    params = {"pattern": pattern, "notes": notes, "name": name}
    clean = _norm_replace_notes({k: v for k, v in params.items() if v is not None})
    return _write_edit_file(
        source_path,
        output_path,
        lambda data: _replace_notes_bytes(data, clean, beats_per_bar),
        beats_per_bar=beats_per_bar,
        overwrite=overwrite,
        dry_run=dry_run,
    )


def transpose_pattern(
    source_path: str | Path,
    output_path: str | Path | None = None,
    *,
    pattern: int,
    semitones: int,
    channel: int | list[int] | None = None,
    overwrite: bool = False,
    dry_run: bool = True,
) -> dict[str, Any]:
    """Transpose a pattern's notes by `semitones` (clamped to MIDI 0..127), copy-on-write.

    `channel` (0-based) limits it to some channels' notes. Only each note's key changes:
    fine pitch, release, modulation, group, color and flags stay as they were.
    """
    params = {"pattern": pattern, "semitones": semitones, "channel": channel}
    clean = _norm_transpose({k: v for k, v in params.items() if v is not None})
    return _write_edit_file(
        source_path,
        output_path,
        lambda data: _transpose_bytes(data, clean, 4.0),
        beats_per_bar=4.0,
        overwrite=overwrite,
        dry_run=dry_run,
    )
