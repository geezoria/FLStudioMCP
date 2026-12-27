"""Read project metadata and Playlist placements from FLhd/FLdt files.

All positions and lengths are project ticks. Unknown event payloads are skipped
by length, including extended typed events used in FL 26. No plugin is loaded.
"""
from __future__ import annotations

import math
import re
import struct
from pathlib import Path

from ._bounded_io import read_bounded

_MAX_BYTES = 256 * 1024 * 1024
_MAX_RECORDS = 200_000


def _iter_raw_events(data):
    """Yield `(key, payload_view, raw_event_view)` preserving exact encoded event bytes."""
    pos = 0
    while pos < len(data):
        start = pos
        key = kind = data[pos]
        pos += 1
        if key == 172:  # FL 26 escape: low 24 bits = id, high byte = storage class
            if pos + 4 > len(data):
                raise ValueError("Truncated extended event")
            key = 256 + int.from_bytes(data[pos:pos + 3], "little")
            kind = data[pos + 3]
            pos += 4
        if kind < 192:
            size = 1 << (kind // 64)
        else:
            size = 0
            for shift in range(0, 35, 7):
                if pos == len(data):
                    raise ValueError("Truncated event length")
                byte = data[pos]
                pos += 1
                size |= (byte & 127) << shift
                if byte < 128:
                    break
            else:
                raise ValueError("Invalid event length")
        if size > len(data) - pos:
            raise ValueError(f"Truncated event {key}")
        end = pos + size
        yield key, data[pos:end], data[start:end]
        pos = end


def _events(data):
    for key, payload, _ in _iter_raw_events(data):
        yield key, payload


def _string(raw, unicode):
    if len(raw) > 64 * 1024:
        raise ValueError("Project name or path exceeds 64 KiB")
    return bytes(raw).decode("utf-16le" if unicode else "cp1252", "replace").rstrip("\0")


def _mixer_slot_index(value, track, header):
    # FL 20.8's bundled "Right Night feeling" writes 0x106 and 0x107 for
    # slots 6 and 7. Only strip the flag when ev 212 confirms both coordinates.
    if 0x100 <= value <= 0x109 and len(header) == 52:
        if struct.unpack_from("<II", header) == (track, value & 0xFF):
            return value & 0xFF
    return value


def _plugin_path(raw):
    if len(raw) < 4 or int.from_bytes(raw[:4], "little") not in (8, 10):
        return None
    pos = 4
    while pos + 12 <= len(raw):
        key, length = struct.unpack_from("<IQ", raw, pos)
        pos += 12
        if length > len(raw) - pos:
            break
        if key == 55 and length <= 65536:
            return bytes(raw[pos:pos + length]).decode("utf-8", "replace").rstrip("\0")
        pos += length
    return None


def _clips(raw, version, remaining):
    if not raw:
        return []
    # The common prefix identifies valid boundaries even when total length is
    # divisible by several record sizes. FL 25 uses 80 bytes; FL 26.1.7 writes 88.
    max_tracks = 500 if version >= (12, 9, 1) else 199
    for stride in (88, 80, 60, 32):
        if len(raw) % stride:
            continue
        count = len(raw) // stride
        if count > remaining:
            raise ValueError("Playlist exceeds inspection limit")
        rows = []
        for pos in range(0, len(raw), stride):
            start, base, item, length, reverse = struct.unpack_from("<IHHIH", raw, pos)
            if base != 20480 or reverse >= max_tracks:
                break
            row = {"track": max_tracks - reverse, "position_ticks": start, "length_ticks": length}
            clip_flags = struct.unpack_from("<H", raw, pos + 18)[0]
            if clip_flags & 0x2000:
                row["muted"] = True
            if item > base:
                row.update(kind="pattern", pattern=item - base)
                if stride >= 32:
                    s_off, _e_off = struct.unpack_from("<II", raw, pos + 24)
                    if 0 < s_off < 0x7FFFFFFF:
                        row["start_offset"] = int(s_off)
            else:
                row.update(kind="channel", channel=item)
                if stride >= 32:
                    s_off_f, _e_off_f = struct.unpack_from("<ff", raw, pos + 24)
                    if math.isfinite(s_off_f) and s_off_f > 0.0:
                        row["start_offset"] = float(s_off_f)
            rows.append(row)
        else:
            return rows
    raise ValueError("Unrecognized Playlist record layout")


def _decode_pattern_notes(raw, remaining):
    """Decode FL Studio's 24-byte `FL_PatternNotes` (event 224) records."""
    if not raw or len(raw) % 24:
        return []
    count = len(raw) // 24
    if count > remaining:
        raise ValueError("Pattern notes exceed inspection limit")
    notes = []
    for pos in range(0, len(raw), 24):
        tick, flags, ch, length, key, _grp, fine, _u1, rel, mch, pan, vel, modx, mody = struct.unpack_from(
            "<IHHIHHBBBBBBBB", raw, pos
        )
        notes.append({
            "position_ticks": tick,
            "length_ticks": length,
            "channel": ch,
            "midi": key,
            "velocity": round(vel / 128.0, 3),
            "pan": round((pan - 64) / 64.0, 3),
            "color": mch & 0x0F,
            "slide": bool(flags & 0x0008),
            "porta": bool(flags & 0x0010),
            "muted": bool(flags & 0x8000),
        })
    return notes


def _arrangement(index):
    return {"index": index, "name": None, "tracks": [], "clips": [], "markers": []}


def _resolve_header_time_signature(ts_num, ts_den, ts_mode):
    """Resolve FL header events 17 (num), 18 (den/steps), and 35 (time-sig mode)."""
    if ts_num is None and ts_den is None:
        return None
    raw_num = ts_num if (ts_num is not None and ts_num > 0) else 4
    raw_den = ts_den if (ts_den is not None and ts_den > 0) else 4
    if ts_mode == 1:
        # FL 20+ time-signature mode: ev 17 = numerator, ev 18 = denominator directly.
        return {"numerator": int(raw_num), "denominator": int(raw_den)}
    # Legacy FL bar/beat division mode (ev 35 == 0 or absent):
    # ev 17 = beats per bar, ev 18 = sixteenth-note steps per beat (default 4 -> /4).
    if raw_den in (1, 2, 4, 8, 16):
        return {"numerator": int(raw_num), "denominator": int(16 // raw_den)}
    total_sixteenths = int(raw_num) * int(raw_den)
    den = 16
    if total_sixteenths % 2 == 0:
        total_sixteenths //= 2
        den = 8
    return {"numerator": total_sixteenths, "denominator": den}


def _inspect(data):
    if len(data) < 22 or data[:4] != b"FLhd":
        raise ValueError("Expected an FLhd project header")
    size, fmt, channel_count, ppq = struct.unpack_from("<IHHH", data, 4)
    if size != 6 or fmt != 0 or not ppq or data[14:18] != b"FLdt":
        raise ValueError("Unsupported FLP header or missing FLdt chunk")
    if struct.unpack_from("<I", data, 18)[0] != len(data) - 22:
        raise ValueError("Incomplete or inconsistent FLdt chunk length")

    result = {"ok": True, "ppq": ppq, "channel_count": channel_count,
              "fl_version": None, "tempo": None, "time_signature": None,
              "title": None, "author": None, "genre": None,
              "channels": [], "patterns": [], "mixer_tracks": [], "arrangements": [],
              "warnings": [], "malformed_note_blocks": [], "malformed_playlist_blocks": []}
    version = ()
    channel = pattern = track = marker = None
    patterns = {}
    arrangement = _arrangement(0)
    mixer_name = mixer_track = fx_plugin = None
    fx_header = b""
    coarse = fine = 0
    in_project_header = True
    ts_num = ts_den = ts_mode = None
    records = 0
    for key, raw in _events(memoryview(data)[22:]):
        value = int.from_bytes(raw, "little") if key < 192 else None
        unicode = version >= (11, 5)
        if key in (64, 65, 99, 236):
            in_project_header = False
        if key == 199:
            result["fl_version"] = _string(raw, False)
            version = tuple(int(v) for v in re.findall(r"\d+", result["fl_version"])[:3])
        elif in_project_header and key == 17 and ts_num is None:
            ts_num = value
        elif in_project_header and key == 18 and ts_den is None:
            ts_den = value
        elif in_project_header and key == 35 and ts_mode is None:
            ts_mode = value
        elif key in (194, 206, 207):
            result[{194: "title", 206: "genre", 207: "author"}[key]] = _string(raw, unicode)
        elif key == 156:
            result["tempo"] = value / 1000
        elif key == 66:
            coarse = value
        elif key == 93:
            fine = value
        elif key == 65:
            if value not in patterns:
                records += 1
            pattern = patterns.setdefault(value, {"index": value, "name": None})
            channel = marker = None
        elif key == 193 and pattern is not None:
            pattern["name"] = _string(raw, unicode)
        elif key == 224 and pattern is not None:
            if raw and len(raw) % 24:
                warning = (
                    f"Pattern {pattern['index']} has malformed note block (ev 224) of "
                    f"{len(raw)} bytes (not a multiple of 24)"
                )
                if warning not in result["warnings"]:
                    result["warnings"].append(warning)
                result["malformed_note_blocks"].append({
                    "pattern": pattern["index"],
                    "byte_length": len(raw),
                })
            else:
                decoded = _decode_pattern_notes(raw, _MAX_RECORDS - records)
                if decoded:
                    pattern.setdefault("notes", []).extend(decoded)
                    pattern["note_count"] = len(pattern["notes"])
                    records += len(decoded)
        elif key == 64:
            channel = {"index": value, "name": None, "plugin": None, "sample_path": None,
                       "mixer_track": None}
            result["channels"].append(channel)
            records += 1
            pattern = marker = None
        elif key == 21 and channel is not None and value == 5:
            channel["kind"] = "automation_clip"
        elif key == 234 and channel is not None:
            channel["kind"] = "automation_clip"
        elif key == 132 and channel is not None and value:
            channel["cut_group"] = (value >> 16) & 0xFFFF
            channel["cut_by"] = value & 0xFFFF
        elif key == 135 and channel is not None and 0 <= value <= 127:
            channel["root_note"] = value
        elif key in (192, 203, 201, 196) and channel is not None:
            channel[{192: "name", 203: "name", 201: "plugin", 196: "sample_path"}[key]] = _string(raw, unicode)
        elif key in (22, 104) and channel is not None:
            channel["mixer_track"] = int.from_bytes(raw, "little", signed=True)
        elif key == 213 and channel is not None and (channel["plugin"] or "").lower() == "fruity wrapper":
            path = _plugin_path(raw)
            if path:
                channel["plugin_path"] = path
        elif key == 99:
            channel = pattern = track = marker = None
            arrangement = _arrangement(value)
            result["arrangements"].append(arrangement)
            records += 1
        elif key == 241:
            arrangement["name"] = _string(raw, unicode)
        elif key == 238 and len(raw) >= 4:
            track = {"index": struct.unpack_from("<I", raw)[0], "name": None}
            if len(raw) >= 13 and not bool(raw[12]):
                track["muted"] = True
            arrangement["tracks"].append(track)
            records += 1
        elif key == 239 and track is not None:
            track["name"] = _string(raw, unicode)
        elif key == 233:
            channel = pattern = None
            try:
                clips = _clips(raw, version, _MAX_RECORDS - records)
            except ValueError as exc:
                warning = (
                    f"Arrangement {arrangement['index']} has malformed playlist block (ev 233) "
                    f"of {len(raw)} bytes: {exc}"
                )
                if warning not in result["warnings"]:
                    result["warnings"].append(warning)
                result["malformed_playlist_blocks"].append({
                    "arrangement": arrangement["index"],
                    "byte_length": len(raw),
                    "error": str(exc),
                })
            else:
                arrangement["clips"].extend(clips)
                records += len(clips)
        elif key == 148:
            # High byte encodes marker action flags (e.g. 0x05 Start, 0x08 Time Signature); low 24 bits hold ticks.
            marker = {"position_ticks": value & 0x00FFFFFF, "name": None}
            records += 1
            if pattern is None:
                arrangement["markers"].append(marker)
            else:
                pattern.setdefault("markers", []).append(marker)
        elif key == 205 and marker is not None:
            marker["name"] = _string(raw, unicode)
        elif key in (33, 34) and marker is not None:
            marker["numerator" if key == 33 else "denominator"] = value
        elif key == 204:
            mixer_name = _string(raw, unicode)
        elif key == 236:
            channel = pattern = None
            mixer_track = {"index": len(result["mixer_tracks"]), "name": mixer_name}
            result["mixer_tracks"].append(mixer_track)
            records += 1
            mixer_name = fx_plugin = None
            fx_header = b""
        elif key == 225:
            mixer_track = fx_plugin = None
        elif mixer_track is not None:
            if key == 53:
                mixer_track["slot_count"] = max(mixer_track.get("slot_count", 0), value)
            elif key == 201:
                fx_plugin = _string(raw, unicode)
                fx_header = b""
            elif key == 212:
                fx_header = raw
            elif key == 98:
                # Each terminator closes either an occupied or an empty FX slot.
                value = _mixer_slot_index(value, mixer_track["index"], fx_header)
                mixer_track["slot_count"] = max(mixer_track.get("slot_count", 0), value + 1)
                slots = mixer_track.setdefault("slots", [])
                if fx_plugin:
                    slots.append({"slot": value, "plugin": fx_plugin})
                    records += 1
                fx_plugin = None
                fx_header = b""
        if records > _MAX_RECORDS:
            raise ValueError("Project exceeds inspection limit")
    result["time_signature"] = _resolve_header_time_signature(ts_num, ts_den, ts_mode)
    result["patterns"] = list(patterns.values())
    if not result["arrangements"] and any(arrangement[k] for k in ("clips", "tracks", "markers")):
        result["arrangements"].append(arrangement)
    if result["tempo"] is None and coarse:
        result["tempo"] = coarse + fine / 1000
    if channel_count and not result["channels"]:
        raise ValueError("Channel records unavailable; unsupported project encoding")
    return result


def _read(file: Path) -> bytes:
    if not file.is_file():
        raise ValueError("Expected a regular .flp file")
    with file.open("rb") as stream:
        size = file.stat().st_size
        if size > _MAX_BYTES:
            raise ValueError("FLP exceeds the 256 MiB inspection limit")
        data = read_bounded(stream, _MAX_BYTES, size)
    if len(data) > _MAX_BYTES:
        raise ValueError("FLP exceeds the 256 MiB inspection limit")
    return data


def song_title(path: str | Path) -> str | None:
    """The song title from FL's Project info, or None. Parses no further than that event.

    Raises ValueError or OSError when the file can't be read as a project.
    """
    data = _read(Path(path).expanduser())
    if len(data) < 22 or data[:4] != b"FLhd" or data[14:18] != b"FLdt":
        raise ValueError("Unsupported FLP header or missing FLdt chunk")
    size, fmt, _channel_count, ppq = struct.unpack_from("<IHHH", data, 4)
    if size != 6 or fmt != 0 or ppq == 0:
        raise ValueError("Unsupported FLP header or format")
    dt_len = struct.unpack_from("<I", data, 18)[0]
    unicode = False
    for key, raw in _events(memoryview(data)[22 : 22 + dt_len]):
        if key == 199:
            version = tuple(int(v) for v in re.findall(r"\d+", _string(raw, False))[:3])
            unicode = version >= (11, 5)
        elif key == 194:
            return _string(raw, unicode) or None
    if dt_len > len(data) - 22:
        raise ValueError("Incomplete or inconsistent FLdt chunk length")
    return None


def inspect_flp(path: str | Path) -> dict:
    file = Path(path).expanduser()
    try:
        return {**_inspect(_read(file)), "path": str(file)}
    except (ValueError, OSError, struct.error) as exc:
        return {"ok": False, "path": str(file), "error": str(exc)}
