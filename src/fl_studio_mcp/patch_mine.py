"""Patch Mine: harvest and graft FL Studio plugin states from `.fst` and `.flp` files.

FL Studio's `.fst` presets and `.flp` projects share the `FLhd`/`FLdt` event
stream. This module indexes the plugin states they hold and rebuilds valid FL
24.2–26 event blocks around them, so a later step can splice them into a project.

Event layouts (checked against FL Studio 2026 factory data):

* Generator `.fst`: `199 version, [28], 201 plugin, 212 (52 B), [203 name, 155, 128 color], 213 state`.
* Channel in an `.flp`: `64 index, 21 type, 201 plugin, 212, 203 name, 155, 128 color, 41,
  213 state, 0, 209, ...`. The channel ends at the next `64`, pattern or arrangement.
* Mixer track in an `.flp`: `[149 color] 42 [95] [204 name] 236 (12 B) [53 count]`, then for every
  FX slot the plugin events `201, 212, [203 display name], 155, 128, 41, 213` **followed
  by** `98 = slot index` (0..9, up to 0..24 in FL 2026.2+). An empty slot is only `98 = slot`.
* Mixer `.fst`: FL 12+ writes one track (`42, 236, ..., 98` per slot, then `225`). FL 3–5 presets
  list `201, 212, 213` per slot with no `98`, then `149`, `204` and `225`.
* Event `225` holds 12-byte records `(zero, param_id, value)`. `param_id >> 16` is
  `base + (track << 6) + slot` and the low 16 bits are the parameter offset. The base is
  `0x7000` in FL 2024+ projects, `0x2000` in mixer presets and `0x3000` in FL 3 presets.
  Offsets `0x1F00`/`0x1F01` are the slot's on/off and mix level. Offsets `0x1F40..0x21FF`
  are track parameters (volume, pan, EQ, sends) stored with slot 0. In a project, `225`
  is one event after the last mixer track.

Strings use UTF-16LE for files saved by FL 11.5 or later and cp1252 before that.

Nothing here ships presets: the index only reads local folders. It needs the
standard library only, and never writes to stdout.
"""

from __future__ import annotations

import functools
import hashlib
import json
import logging
import os
import re
import sqlite3
import struct
import time
from pathlib import Path
from typing import Any, Iterable

from . import flp_parser, flp_writer, path_guard, paths

log = logging.getLogger(__name__)

SCHEMA_VERSION = 1
DEFAULT_TARGET_VERSION = (26, 99, 99)
_UNICODE_SINCE = (11, 5)
_MAX_FILE_BYTES = flp_parser._MAX_BYTES
_MAX_STORED_BLOB = 256 * 1024  # larger channel states are re-read from the source file
_LEGACY_MAX_SLOTS = 10
_MAX_SLOTS = 25
_DYNAMIC_SLOTS_SINCE = (26, 1, 99)
_DYNAMIC_SLOTS_ERROR = "FX slots 10–24 require FL Studio 2026.2+"

# ev 225 (FL_InitFxParams) decoding.
_EV225_RECORD = 12
_PLUG_BASE_MODERN = 0x7000
_PLUG_BASE_LEGACY = 0x2000  # FL 12 .. 24.1 projects and mixer presets
_PLUG_BASE_LEGACY_SINCE = (12,)  # older files may use 0x3000 (FL 3 presets)
_PLUG_SPAN = 0x2000
_PLUG_SPAN_MODERN = 0x8000  # FL 24.2+ dynamic mixer: 512 tracks * 64 slots (0x7000..0xEFFF)
_TRACK_PARAM_FIRST = 0x1F40  # REC_Mixer_First: track-level params live on slot 0
_TRACK_PARAM_LAST = 0x21FF   # sends end at REC_Plug_First + 0x2000 + 0x1FF
_MAX_TRACKS = 127
_MAX_TRACKS_MODERN = 512
_FL_MACRO_PATH_RE = re.compile(r"^%(?:FLStudio[A-Za-z0-9_]*|Data)%(.*)$", re.IGNORECASE | re.DOTALL)

_CHANNEL_END_KEYS = frozenset({64, 65, 99, 103, 42, 236, 233, 238, 225})
_CHANNEL_TYPES = {0: "sampler", 2: "generator", 3: "layer", 4: "audio_clip", 5: "automation"}
_SLOT_DEFAULT_COLOR = 0x565148
_WRAPPER_NAMES = frozenset({"fruity wrapper"})
_SKIP_DIRS = frozenset({"backup", "effects"})

_ROLE_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = tuple(
    (role, re.compile(pattern))
    for role, pattern in (
        ("808", r"808"),
        ("bass", r"\b(?:bass\w*|sub|subs|reese|boobass|wobble)\b|bass"),
        ("lead", r"\b(?:lead|leads|ld|hook|solo)\b"),
        ("pad", r"\b(?:pad|pads|atmo\w*|ambien\w*|strings?|drone|texture)\b"),
        ("keys", r"\b(?:keys?|piano|rhodes|organ|e-?piano|ep|wurli\w*|clav\w*|fl keys)\b"),
        ("pluck", r"\b(?:pluck\w*|pizz\w*|harp|mallet|marimba|bell|bells)\b"),
        ("drums", r"\b(?:drums?|kick|kicks|snare|snares|hats?|hihat|hi-hat|clap|claps|perc\w*|"
                  r"tom|toms|cymbal|ride|crash|fpc|kit|drumaxx|drumpad|breaks?|shaker|rim)\b"),
        ("fx", r"\b(?:fx|sfx|riser|risers|impact|sweep|noise|uplifter|downlifter|transition|"
               r"whoosh|swell|reverse)\b"),
        ("vocal", r"\b(?:vocals?|vox|voice|choir|vocoder|vocodex|chop|chops|acapella)\b"),
        ("arp", r"\b(?:arp|arps|arpeggi\w*|sequence|seq)\b"),
        ("synth", r"\b(?:synth\w*|osc|saw|supersaw|square|sytrus|3x osc|flex|harmor|harmless|"
                  r"serum|vital|massive|poizone|toxic biohazard|morphine|sakura|transistor bass|"
                  r"gms|autogun|ogun|sawer|vengeance|spire|sylenth1?|nexus|omnisphere)\b"),
        ("master", r"\bmaster(?:ing|ed|s)?\b"),
        ("send", r"\b(?:send|sends|bus|re+verb\w*|delay|chorus|flanger|echo)\b"),
    )
)


# ---------------------------------------------------------------------------
# Low-level decoding
# ---------------------------------------------------------------------------

def _version_tuple(value: Any) -> tuple[int, int, int]:
    """`"21.1.0.3682"`, `(26, 1)` or `26` as a 3-tuple of ints."""
    if value is None:
        return (0, 0, 0)
    if isinstance(value, (tuple, list)):
        parts = [int(v) for v in value[:3]]
    elif isinstance(value, int) and not isinstance(value, bool):
        parts = [value]
    else:
        parts = [int(v) for v in re.findall(r"\d+", str(value))[:3]]
    parts += [0] * (3 - len(parts))
    return (parts[0], parts[1], parts[2])


def _looks_utf16(raw: bytes) -> bool:
    if len(raw) < 2 or len(raw) % 2:
        return False
    high = raw[1::2]
    return high.count(0) >= max(1, len(high) * 3 // 4)


def _decode_string(raw: bytes | memoryview, version: tuple[int, ...] | None) -> str:
    data = bytes(raw)
    if version:
        unicode = tuple(version[:2]) >= _UNICODE_SINCE
    else:
        unicode = _looks_utf16(data)
    return data.decode("utf-16-le" if unicode else "cp1252", "replace").rstrip("\0")


def _int(raw: bytes | memoryview, signed: bool = False) -> int:
    return int.from_bytes(bytes(raw), "little", signed=signed)


def _read_container(path: Path) -> tuple[dict[str, Any], list[tuple[int, memoryview]]]:
    """Read an FLhd/FLdt file into its header and `(key, payload)` events."""
    size = path.stat().st_size
    if size > _MAX_FILE_BYTES:
        raise ValueError(f"{path.name} exceeds the {_MAX_FILE_BYTES // (1024 * 1024)} MiB limit")
    data = path.read_bytes()
    return _parse_container(data)


def _parse_container(data: bytes) -> tuple[dict[str, Any], list[tuple[int, memoryview]]]:
    if len(data) < 22 or data[:4] != b"FLhd":
        raise ValueError("Not an FL Studio file (missing FLhd header)")
    hsize, fmt, channel_count, ppq = struct.unpack_from("<IHHH", data, 4)
    if hsize != 6 or data[14:18] != b"FLdt":
        raise ValueError("Unsupported FLhd header or missing FLdt chunk")
    length = struct.unpack_from("<I", data, 18)[0]
    if length > len(data) - 22:
        raise ValueError("Truncated FLdt chunk")
    body = memoryview(data)[22:22 + length]
    events = [(key, payload) for key, payload, _ in flp_parser._iter_raw_events(body)]
    version_text = ""
    for key, payload in events:
        if key == 199:
            version_text = bytes(payload).decode("cp1252", "replace").rstrip("\0")
            break
    header = {
        "format": fmt,
        "channel_count": channel_count,
        "ppq": ppq,
        "version_text": version_text,
        "version": _version_tuple(version_text) if version_text else None,
    }
    return header, events


def _sha256(*parts: bytes) -> str:
    digest = hashlib.sha256()
    for part in parts:
        digest.update(len(part).to_bytes(8, "little"))
        digest.update(part)
    return digest.hexdigest()


def _as_bytes(value: Any, field: str) -> bytes:
    if value is None:
        return b""
    if isinstance(value, (bytes, bytearray, memoryview)):
        return bytes(value)
    if isinstance(value, str):
        try:
            return bytes.fromhex(value)
        except ValueError as exc:
            raise ValueError(f"{field} must be bytes or a hex string") from exc
    raise ValueError(f"{field} must be bytes or a hex string, got {type(value).__name__}")


def infer_role_tags(*texts: str | None) -> list[str]:
    """Roles (`bass`, `808`, `lead`, `pad`, `keys`, `pluck`, `drums`, `fx`, `vocal`, `arp`,
    `synth`, plus `master`/`send` for mixer chains) suggested by names, folders and plugins."""
    haystack = " ".join(t for t in texts if t).lower().replace("_", " ")
    return [role for role, pattern in _ROLE_PATTERNS if pattern.search(haystack)]


# ---------------------------------------------------------------------------
# Reference validation
# ---------------------------------------------------------------------------

def _resolve_reference(raw: str, base_dir: Path) -> Path | None:
    """Expand `%FLStudioFactoryData%`, `%FLStudioUserData%`, `%Data%`... and find the file."""
    try:
        return flp_writer._resolve_asset_path(raw, base_dir, [])
    except (OSError, ValueError):
        return None


def _validate_refs(item: dict[str, Any], base_dir: Path, warnings: list[str]) -> None:
    sample = item.get("sample_path")
    if sample:
        try:
            _guard_graft_sample_path(sample, purpose="patch sample")
        except ValueError as exc:
            item["sample_path_resolved"] = None
            warnings.append(f"Sample path blocked by path_guard: {sample} ({exc})")
        else:
            found = _resolve_reference(sample, base_dir)
            item["sample_path_resolved"] = str(found) if found else None
            if found is None:
                warnings.append(f"Sample not found: {sample}")
    plugin = (item.get("plugin") or "").strip()
    state = item.get("ev213") or b""
    if plugin.lower() in _WRAPPER_NAMES and state:
        binary = flp_parser._plugin_path(memoryview(state))
        item["plugin_path"] = binary
        if binary:
            try:
                _guard_graft_sample_path(binary, purpose="plugin binary")
            except ValueError as exc:
                warnings.append(
                    f"Plugin binary path for {item.get('name') or plugin!r} blocked by path_guard: "
                    f"{binary} ({exc})"
                )
            else:
                if _resolve_reference(binary, base_dir) is None:
                    warnings.append(f"Plugin binary for {item.get('name') or plugin!r} not found: {binary}")


# ---------------------------------------------------------------------------
# Channel harvesting
# ---------------------------------------------------------------------------

def _channel_sha(plugin: str, ev212: bytes, ev213: bytes) -> str:
    return _sha256(plugin.encode("utf-8"), ev212, ev213)


def _finish_channel(item: dict[str, Any], tag_texts: Iterable[str | None]) -> dict[str, Any]:
    item["role_tags"] = infer_role_tags(item.get("name"), item.get("plugin"), *tag_texts)
    item["sha256"] = _channel_sha(item.get("plugin") or "", item["ev212"], item["ev213"])
    return item


def _fst_kind(path: Path, events: list[tuple[int, memoryview]]) -> str:
    """`"mixer"`, `"generator"` or `"effect"` for a `.fst`."""
    keys = {key for key, _ in events}
    if keys & {236, 98, 42} or (225 in keys and keys & {204, 149}):
        return "mixer"
    parts = [p.lower() for p in path.parts]
    for part in reversed(parts):
        if part == "generators":
            return "generator"
        if part == "effects":
            return "effect"
    if 28 in keys:
        return "generator"
    plugin = next((bytes(p) for k, p in events if k == 201), b"")
    header_version = next((_version_tuple(bytes(p).decode("cp1252", "replace")) for k, p in events if k == 199), None)
    kind = _plugin_kinds().get(_decode_string(plugin, header_version).lower())
    return kind or "generator"


@functools.lru_cache(maxsize=1)
def _plugin_kinds() -> dict[str, str]:
    try:
        from . import plugin_database
        return {entry.name.lower(): entry.kind for entry in plugin_database.list_plugins()}
    except Exception as exc:  # the Plugin database is optional
        log.debug("plugin database unavailable: %s", exc)
        return {}


def _fst_channel(path: Path, header: dict[str, Any], events: list[tuple[int, memoryview]]) -> dict[str, Any]:
    version = header["version"]
    item: dict[str, Any] = {
        "kind": "channel", "plugin": "", "name": None, "ch_type": 2, "color_bgr": None,
        "sample_path": None, "ev212": b"", "ev213": b"", "mixer_track": None,
        "source_version": header["version_text"], "source_path": str(path),
        "source_kind": "fst_generator", "channel_index": 0, "warnings": [],
    }
    for key, payload in events:
        if key == 201 and not item["plugin"]:
            item["plugin"] = _decode_string(payload, version)
        elif key == 212 and not item["ev212"]:
            item["ev212"] = bytes(payload)
        elif key in (203, 192) and item["name"] is None:
            item["name"] = _decode_string(payload, version)
        elif key == 128 and item["color_bgr"] is None:
            item["color_bgr"] = _int(payload)
        elif key == 196:
            item["sample_path"] = _decode_string(payload, version)
        elif key == 213 and not item["ev213"]:
            item["ev213"] = bytes(payload)
    if not item["ev213"]:
        raise ValueError(f"{path.name} holds no plugin state (event 213)")
    if not item["name"]:
        item["name"] = path.stem
    _validate_refs(item, path.parent, item["warnings"])
    return _finish_channel(item, (path.stem, path.parent.name, path.parent.parent.name))


def _flp_channels(path: Path, header: dict[str, Any], events: list[tuple[int, memoryview]]) -> list[dict[str, Any]]:
    version = header["version"]
    channels: list[dict[str, Any]] = []
    current: dict[str, Any] | None = None
    for key, payload in events:
        if key == 64:
            current = {
                "kind": "channel", "plugin": "", "name": None, "ch_type": None, "color_bgr": None,
                "sample_path": None, "ev212": b"", "ev213": b"", "mixer_track": None,
                "source_version": header["version_text"], "source_path": str(path),
                "source_kind": "flp_channel", "channel_index": _int(payload), "warnings": [],
            }
            channels.append(current)
            continue
        if current is None:
            continue
        if key in _CHANNEL_END_KEYS:
            current = None
        elif key == 21:
            current["ch_type"] = _int(payload)
        elif key == 201 and not current["plugin"]:
            current["plugin"] = _decode_string(payload, version)
        elif key == 212 and not current["ev212"]:
            current["ev212"] = bytes(payload)
        elif key == 203 or (key == 192 and current["name"] is None):
            current["name"] = _decode_string(payload, version)
        elif key == 128 and current["color_bgr"] is None:
            current["color_bgr"] = _int(payload)
        elif key == 196:
            current["sample_path"] = _decode_string(payload, version)
        elif key in (22, 104):
            current["mixer_track"] = _int(payload, signed=True)
        elif key == 213 and not current["ev213"]:
            current["ev213"] = bytes(payload)
    out = []
    for item in channels:
        if not item["ev213"] or not item["ev212"] or item["ch_type"] in (5,):
            continue
        item["name"] = item["name"] or item["plugin"] or f"Channel {item['channel_index'] + 1}"
        _validate_refs(item, path.parent, item["warnings"])
        out.append(_finish_channel(item, ()))
    return out


# ---------------------------------------------------------------------------
# Mixer harvesting
# ---------------------------------------------------------------------------

def _new_slot() -> dict[str, Any]:
    return {"slot": None, "plugin": "", "display_name": None, "color_bgr": None, "ev212": b"", "ev213": b""}


def _parse_mixer(events: list[tuple[int, memoryview]], version: tuple[int, int, int] | None,
                 *, implicit_track: bool) -> tuple[list[dict[str, Any]], bytes]:
    """Mixer tracks (with their occupied slots) and the raw `225` payload.

    A track opens at `236`; the `149`/`204` events just before it are its color and name.
    With `implicit_track` (a mixer `.fst`), track 0 exists from the start, so legacy presets
    whose slots come before any `236` still land on it, and the first `236` reuses it.
    Parsing stops at `225`, the end of the mixer region.
    """
    tracks: list[dict[str, Any]] = []
    track: dict[str, Any] | None = None
    slot: dict[str, Any] | None = None
    pending_name: str | None = None
    pending_color: int | None = None
    implicit_open = implicit_track
    ev225 = bytearray()

    def close_slot(index: int | None) -> None:
        nonlocal slot
        if track is not None and slot is not None and slot["plugin"]:
            slot["slot"] = len(track["slots"]) if index is None else index
            track["slots"].append(slot)
        slot = None

    if implicit_track:
        track = {"index": 0, "name": None, "color_bgr": None, "slots": []}
        tracks.append(track)
    for key, payload in events:
        if key == 236:
            close_slot(None)
            if implicit_open and track is not None:
                implicit_open = False  # an .fst's one explicit track is the implicit one
            else:
                track = {"index": len(tracks), "name": None, "color_bgr": None, "slots": []}
                tracks.append(track)
            if pending_name is not None:
                track["name"] = pending_name
            if pending_color is not None:
                track["color_bgr"] = pending_color
            pending_name = pending_color = None
        elif key == 204:
            pending_name = _decode_string(payload, version)
        elif key == 149:
            pending_color = _int(payload)
        elif key == 225:
            close_slot(None)
            ev225.extend(bytes(payload))
            if not implicit_track:
                break
        elif track is None:
            continue
        elif key == 201:
            close_slot(None)  # legacy presets list slots back to back with no `98`
            slot = _new_slot()
            slot["plugin"] = _decode_string(payload, version)
        elif key == 98:
            if slot is not None:
                close_slot(flp_parser._mixer_slot_index(_int(payload), track["index"], slot["ev212"]))
        elif slot is None:
            continue
        elif key == 212 and not slot["ev212"]:
            slot["ev212"] = bytes(payload)
        elif key == 203:
            slot["display_name"] = _decode_string(payload, version)
        elif key == 128:
            slot["color_bgr"] = _int(payload)
        elif key == 213 and not slot["ev213"]:
            slot["ev213"] = bytes(payload)
    close_slot(None)
    if implicit_track and tracks:
        # Legacy presets put the name and color after the slots.
        if pending_name is not None and not tracks[0]["name"]:
            tracks[0]["name"] = pending_name
        if pending_color is not None and tracks[0]["color_bgr"] is None:
            tracks[0]["color_bgr"] = pending_color
    return tracks, bytes(ev225)


def _chain_sha(slots: list[dict[str, Any]], ev225: bytes) -> str:
    parts: list[bytes] = []
    for s in sorted(slots, key=lambda s: s["slot"]):
        parts += [f"{s['slot']}:{s['plugin']}".encode("utf-8"), s["ev212"], s["ev213"]]
    parts.append(ev225)
    return _sha256(*parts)


_MASTER_NAME_RE = re.compile(r"\bmaster(?:ing|ed|s)?\b", re.IGNORECASE)


def _mixer_item(path: Path, header: dict[str, Any], track: dict[str, Any], ev225: bytes,
                source_kind: str) -> dict[str, Any]:
    name = track["name"] or (path.stem if source_kind == "fst_mixer" else
                             ("Master" if track["index"] == 0 else f"Insert {track['index']}"))
    warnings: list[str] = []
    slots = []
    for s in sorted(track["slots"], key=lambda s: s["slot"]):
        if not 0 <= s["slot"] < _MAX_SLOTS:
            warnings.append(f"Ignored FX slot {s['slot']} ({s['plugin']}): outside 0..{_MAX_SLOTS - 1}")
            continue
        if not s["ev212"] or not s["ev213"]:
            warnings.append(f"FX slot {s['slot']} ({s['plugin']}) has no saved state")
        _validate_refs(s, path.parent, warnings)
        slots.append(s)
    version = header["version"]
    if version and version < (12, 0, 0) and ev225:
        warnings.append(
            f"FL {header['version_text']} mixer parameters use a legacy layout; track volume, pan "
            "and EQ may not map onto FL 2024+"
        )
    plugin_names = [s["plugin"] for s in slots]
    item = {
        "kind": "mixer", "name": name, "color_bgr": track["color_bgr"], "slots": slots,
        "ev225_raw": ev225, "source_version": header["version_text"], "source_path": str(path),
        "source_kind": source_kind, "mixer_track": track["index"], "warnings": warnings,
    }
    tags = infer_role_tags(
        name,
        *plugin_names,
        *(s.get("display_name") for s in slots),
        path.parent.name if source_kind == "fst_mixer" else None,
    )
    # Restrict role="master" strictly to mixer_track == 0 (on .flp tracks) or track/preset names matching master.
    is_master_track = source_kind == "flp_mixer" and int(track["index"]) == 0
    name_is_master = bool(_MASTER_NAME_RE.search((name or "").replace("_", " ")))
    folder_is_master = source_kind == "fst_mixer" and bool(_MASTER_NAME_RE.search(path.parent.name.replace("_", " ")))
    if is_master_track or name_is_master or folder_is_master:
        if "master" not in tags:
            tags.append("master")
    else:
        tags = [t for t in tags if t != "master"]
    item["role_tags"] = tags
    item["sha256"] = _chain_sha(slots, ev225)
    return item


def _filter_ev225(raw: bytes, track_index: int, version: tuple[int, ...] | None = None) -> bytes:
    records = _ev225_records(raw)
    base = _ev225_base(records, version=version)
    if base is None:
        return b""
    out = bytearray()
    for zero, pid, value in records:
        decoded = _decode_pid(pid, base)
        if decoded is not None and decoded[0] == track_index:
            out += struct.pack("<III", zero, pid, value)
    return bytes(out)


def _fst_mixer(path: Path, header: dict[str, Any], events: list[tuple[int, memoryview]]) -> dict[str, Any]:
    tracks, ev225 = _parse_mixer(events, header["version"], implicit_track=True)
    track = tracks[0]
    item = _mixer_item(path, header, track, ev225, "fst_mixer")
    return item


def _flp_mixers(path: Path, header: dict[str, Any], events: list[tuple[int, memoryview]]) -> list[dict[str, Any]]:
    tracks, ev225 = _parse_mixer(events, header["version"], implicit_track=False)
    out = []
    for track in tracks:
        if not track["slots"]:
            continue
        out.append(_mixer_item(path, header, track, _filter_ev225(ev225, track["index"], header["version"]),
                               "flp_mixer"))
    return out


# ---------------------------------------------------------------------------
# ev 225 (FL_InitFxParams)
# ---------------------------------------------------------------------------

def _ev225_records(raw: bytes | memoryview) -> list[tuple[int, int, int]]:
    data = bytes(raw)
    if len(data) % _EV225_RECORD:
        raise ValueError(f"ev 225 payload must be a multiple of 12 bytes, got {len(data)}")
    return [struct.unpack_from("<III", data, pos) for pos in range(0, len(data), _EV225_RECORD)]


def _ev225_base(records: list[tuple[int, int, int]], *, version: Any = None) -> int | None:
    """The plugin-parameter base (`0x7000`, `0x2000` or legacy `0x3000`) used by the records.

    Legacy-range ids are ambiguous: base `0x2000` on tracks 64+ reads the same as base
    `0x3000` on tracks 0..63. A known project `version` of FL 12 or later settles it as
    `0x2000` (only FL 3-era presets use `0x3000`); without one the lowest id decides.
    """
    items = [pid >> 16 for _, pid, _ in records]
    if any(_PLUG_BASE_MODERN <= item < _PLUG_BASE_MODERN + _PLUG_SPAN_MODERN for item in items):
        return _PLUG_BASE_MODERN
    legacy = [item for item in items if _PLUG_BASE_LEGACY <= item < _PLUG_BASE_LEGACY + _PLUG_SPAN]
    if not legacy:
        return None
    if version and tuple(version) >= _PLUG_BASE_LEGACY_SINCE:
        return _PLUG_BASE_LEGACY
    return min(legacy) & 0xF000


def _decode_pid(pid: int, base: int) -> tuple[int, int, int] | None:
    """`(track, slot, offset)` for a plugin-range parameter id, else None (global params)."""
    item = pid >> 16
    span = _PLUG_SPAN_MODERN if base == _PLUG_BASE_MODERN else _PLUG_SPAN
    if not base <= item < base + span:
        return None
    local = item - base
    return local >> 6, local & 0x3F, pid & 0xFFFF


def _is_track_param(offset: int) -> bool:
    return _TRACK_PARAM_FIRST <= offset <= _TRACK_PARAM_LAST


def decode_ev225(raw: bytes | memoryview, *, version: Any = None) -> list[dict[str, Any]]:
    """Decode an `ev 225` payload into `{track, slot, offset, value, scope}` rows.

    `scope` is `"slot"` for per-plugin parameters, `"track"` for mixer-track parameters
    (volume, pan, EQ, sends) and `"global"` for anything outside the plugin range.
    Pass the project's FL `version` tuple when it is known: it settles the parameter base
    of legacy-range records (see `_ev225_base`).
    """
    records = _ev225_records(raw)
    base = _ev225_base(records, version=version)
    rows = []
    for zero, pid, value in records:
        decoded = _decode_pid(pid, base) if base is not None else None
        if decoded is None:
            rows.append({"param_id": pid, "track": None, "slot": None, "offset": pid & 0xFFFF,
                         "value": value, "scope": "global"})
        else:
            track, slot, offset = decoded
            rows.append({"param_id": pid, "track": track, "slot": slot, "offset": offset, "value": value,
                         "scope": "track" if _is_track_param(offset) else "slot"})
    return rows


def merge_ev225_records(existing_ev225: bytes, preset_ev225: bytes, *, target_insert: int,
                        slot_offset: int = 0, target_base: int | None = None,
                        max_slots: int = _MAX_SLOTS) -> bytes:
    """Merge a preset's `ev 225` records into a project's single `ev 225` payload.

    Every preset record moves to mixer track `target_insert`. Per-slot records shift by
    `slot_offset` (0..24). Drop records outside the target's `max_slots` (1..25,
    use 10 before FL 2026.2). Track-level records
    (volume, pan, EQ, sends) keep slot 0. Records use the project's parameter base
    (`0x7000` for FL 2024+, or explicit `target_base` for legacy projects). A preset
    record whose `(insert, slot, param)` already exists replaces its value in place, so
    the result has no duplicate keys from the preset. Global records (outside the plugin
    range) of the preset are ignored.
    """
    max_tracks = _MAX_TRACKS_MODERN if target_base == _PLUG_BASE_MODERN else _MAX_TRACKS
    if not 0 <= int(target_insert) <= max_tracks - 1:
        raise ValueError(f"target_insert must be 0..{max_tracks - 1}, got {target_insert}")
    if not 1 <= max_slots <= _MAX_SLOTS:
        raise ValueError(f"max_slots must be 1..{_MAX_SLOTS}, got {max_slots}")
    if not 0 <= int(slot_offset) < max_slots:
        raise ValueError(f"slot_offset must be 0..{max_slots - 1}, got {slot_offset}")
    existing = _ev225_records(existing_ev225 or b"")
    preset = _ev225_records(preset_ev225 or b"")
    eff_target_base = target_base if target_base is not None else (_ev225_base(existing) or _PLUG_BASE_MODERN)
    preset_base = _ev225_base(preset)
    out = [list(rec) for rec in existing]
    position = {rec[1]: i for i, rec in enumerate(existing)}
    if preset_base is None:
        return b"".join(struct.pack("<III", *rec) for rec in out)
    for zero, pid, value in preset:
        decoded = _decode_pid(pid, preset_base)
        if decoded is None:
            continue
        _track, slot, offset = decoded
        if _is_track_param(offset):
            slot = 0
        else:
            slot += int(slot_offset)
            if slot >= max_slots:
                continue
        new_pid = ((eff_target_base + (int(target_insert) << 6) + slot) << 16) | offset
        if new_pid in position:
            out[position[new_pid]][2] = value
        else:
            position[new_pid] = len(out)
            out.append([zero, new_pid, value])
    return b"".join(struct.pack("<III", *rec) for rec in out)


# ---------------------------------------------------------------------------
# File-level harvesting
# ---------------------------------------------------------------------------

def harvest_file(path: str | Path) -> dict[str, Any]:
    """Every channel and mixer-chain patch in one `.fst` or `.flp`.

    Returns `{"channels": [...], "mixers": [...], "skipped": reason | None, "version": str}`.
    """
    file = Path(path)
    header, events = _read_container(file)
    channels: list[dict[str, Any]] = []
    mixers: list[dict[str, Any]] = []
    skipped = None
    if file.suffix.lower() == ".fst":
        kind = _fst_kind(file, events)
        if kind == "mixer":
            item = _fst_mixer(file, header, events)
            if item["slots"]:
                mixers.append(item)
            else:
                skipped = "mixer preset with no FX plugins"
        elif kind == "generator":
            if any(key == 213 for key, _ in events):
                channels.append(_fst_channel(file, header, events))
            else:  # sampler, layer or automation presets: no plugin state to graft
                skipped = "channel preset with no plugin state (event 213)"
        else:
            skipped = "effect preset"
    else:
        channels = _flp_channels(file, header, events)
        mixers = _flp_mixers(file, header, events)
    return {"channels": channels, "mixers": mixers, "skipped": skipped, "version": header["version_text"]}


def _check_version(source_version: str, target_version: Any, allow_newer: bool) -> list[str]:
    source = _version_tuple(source_version)
    target = _version_tuple(target_version)
    if source > target:
        if not allow_newer:
            raise ValueError(
                f"Source was saved by FL {source_version}, newer than the target FL "
                f"{'.'.join(map(str, target))}; pass allow_newer=True to graft it anyway"
            )
        return [f"Grafting state from FL {source_version} into an older FL target "
                f"{'.'.join(map(str, target))}"]
    return []


def extract_channel_graft(source_path: str | Path, *, channel_index: int = 0,
                          target_version: Any = DEFAULT_TARGET_VERSION,
                          allow_newer: bool = False) -> dict[str, Any]:
    """A generator channel's plugin state from a generator `.fst` or an `.flp` channel.

    `channel_index` is the 0-based global channel index in an `.flp` (ignored for `.fst`).
    Raises `ValueError` when the file has no such plugin channel, or when it was saved by
    an FL newer than `target_version` and `allow_newer` is False.
    """
    file = Path(source_path).expanduser()
    if not file.is_file():
        raise ValueError(f"Source not found: {file}")
    header, events = _read_container(file)
    if file.suffix.lower() == ".fst":
        kind = _fst_kind(file, events)
        if kind == "mixer":
            raise ValueError(f"{file.name} is a mixer preset; use extract_mixer_chain_graft")
        if kind == "effect":
            raise ValueError(f"{file.name} is an effect preset, not a generator")
        item = _fst_channel(file, header, events)
    else:
        index = int(channel_index)
        found = [c for c in _flp_channels(file, header, events) if c["channel_index"] == index]
        if not found:
            raise ValueError(f"{file.name} has no plugin channel with index {index}")
        item = found[0]
    item["warnings"] = item["warnings"] + _check_version(item["source_version"], target_version, allow_newer)
    return {"ok": True, **item}


def extract_mixer_chain_graft(source_path: str | Path, *, mixer_track: int | None = None,
                              target_version: Any = DEFAULT_TARGET_VERSION,
                              allow_newer: bool = False) -> dict[str, Any]:
    """A mixer track's FX chain from a mixer `.fst` or an `.flp` mixer track.

    `mixer_track` (0 = Master) selects the `.flp` track; None picks the first track with an
    FX plugin. Mixer `.fst` presets hold one track and ignore it. `ev225_raw` keeps only the
    records of that track, in the source's own parameter base. FL 2026.2+ supports
    up to 25 FX slots (0..24).
    """
    file = Path(source_path).expanduser()
    if not file.is_file():
        raise ValueError(f"Source not found: {file}")
    header, events = _read_container(file)
    if file.suffix.lower() == ".fst":
        if _fst_kind(file, events) != "mixer":
            raise ValueError(f"{file.name} is not a mixer track preset")
        item = _fst_mixer(file, header, events)
        if not item["slots"]:
            raise ValueError(f"{file.name} has no FX plugins")
    else:
        chains = _flp_mixers(file, header, events)
        if mixer_track is not None:
            chains = [c for c in chains if c["mixer_track"] == int(mixer_track)]
        if not chains:
            where = "any mixer track" if mixer_track is None else f"mixer track {mixer_track}"
            raise ValueError(f"{file.name} has no FX plugins on {where}")
        item = chains[0]
    target = _version_tuple(target_version)
    if (not allow_newer and target < _DYNAMIC_SLOTS_SINCE and _version_tuple(item["source_version"]) > target
            and _required_slots(item["slots"]) > _LEGACY_MAX_SLOTS):
        raise ValueError(_DYNAMIC_SLOTS_ERROR)
    item["warnings"] = item["warnings"] + _check_version(item["source_version"], target_version, allow_newer)
    return {"ok": True, **item}


def graft_summary(graft: dict[str, Any]) -> dict[str, Any]:
    """A JSON-safe copy of a graft: byte payloads become their sizes."""
    def clean(value: Any) -> Any:
        if isinstance(value, (bytes, bytearray, memoryview)):
            return {"bytes": len(value)}
        if isinstance(value, dict):
            return {k: clean(v) for k, v in value.items()}
        if isinstance(value, list):
            return [clean(v) for v in value]
        return value
    return clean(graft)


# ---------------------------------------------------------------------------
# Event builders
# ---------------------------------------------------------------------------

def build_grafted_channel_events(index: int, graft: dict[str, Any], *, name: str | None = None,
                                 mixer_track: int | None = None, color: str | int | None = None,
                                 unicode: bool = True) -> bytes:
    """A full FL 24.2–26 channel event block carrying a grafted plugin state.

    The block is `flp_builder`'s standard channel layout with the plugin name (201) and
    channel name (203) re-encoded for the target, event 212 and event 213 copied verbatim,
    and 213 placed right after 41 (so after 212), as FL writes it. `color` takes `#RRGGBB`,
    an RGB int or a color name; None keeps the source color.
    """
    from . import flp_builder  # flp_builder may import this module

    if not graft or graft.get("ok") is False:
        raise ValueError("graft is not a successful extract_channel_graft result")
    ev212 = _as_bytes(graft.get("ev212"), "ev212")
    ev213 = _as_bytes(graft.get("ev213"), "ev213")
    plugin = str(graft.get("plugin") or "").strip()
    if not ev212 or not ev213 or not plugin:
        raise ValueError("graft needs plugin, ev212 and ev213")
    if not 0 <= int(index) <= 0xFFFF:
        raise ValueError(f"channel index must be 0..65535, got {index}")
    ch_type = graft.get("ch_type")
    kind = {0: "sampler", 4: "audio_clip"}.get(ch_type, "generator")
    spec = {
        "kind": kind,
        "name": name or graft.get("name") or plugin,
        "plugin": plugin,
        "mixer_track": mixer_track,
    }
    if kind != "generator" and graft.get("sample_path"):
        spec["sample_path"] = graft["sample_path"]
    if color is not None:
        color_bgr = flp_builder._color_to_fl_bgr(color)
    else:
        color_bgr = graft.get("color_bgr")
    base = flp_builder._encode_channel_events(int(index), spec, unicode=unicode)
    enc = flp_writer._encode_event
    out = bytearray()
    placed = False
    for key, payload, raw in flp_parser._iter_raw_events(memoryview(base)):
        if key == 21 and ch_type is not None and kind == "generator" and ch_type not in (0, 4):
            ct = int(ch_type)
            if not 0 <= ct <= 255:
                raise ValueError(f"ch_type must be 0..255, got {ch_type!r}")
            out += enc(21, ct)
        elif key == 212:
            out += enc(212, ev212)
        elif key == 128 and color_bgr is not None:
            out += enc(128, int(color_bgr) & 0xFFFFFFFF)
        elif key == 41:
            out += raw
            out += enc(213, ev213)
            placed = True
        else:
            out += raw
    if not placed:
        raise ValueError("channel template has no event 41 to anchor the plugin state")
    return bytes(out)


def _required_slots(slots: list[dict[str, Any]]) -> int:
    highest = max((int(s.get("slot", -1)) for s in slots), default=-1)
    if highest >= _MAX_SLOTS:
        raise ValueError(f"slot must be 0..{_MAX_SLOTS - 1}, got {highest}")
    return max(_LEGACY_MAX_SLOTS, highest + 1)


def build_mixer_slot_events(slots: list[dict[str, Any]], *, unicode: bool = True,
                            total_slots: int | None = None, target_track: int | None = None) -> bytes:
    """The FX-slot events of one mixer track: `98 = 0..total_slots-1`.

    Each occupied slot writes `201, 212, [203], 155, 128, 41, 213` *before* its closing
    `98 = slot`, the order FL 2024–2026 save. Empty slots are a bare `98`. Each slot dict
    needs `slot`, `plugin`, `ev212` and `ev213` (bytes or hex); `display_name` and
    `color_bgr` are optional. `total_slots` accepts 1..25 and defaults to ten or
    enough for the highest slot (0..24 on FL 2026.2+). Supply `target_track` to
    relocate the saved mixer coordinates in modern plugin headers.
    """
    if total_slots is None:
        total_slots = _required_slots(slots or [])
    if not 1 <= int(total_slots) <= _MAX_SLOTS:
        raise ValueError(f"total_slots must be 1..{_MAX_SLOTS}")
    by_slot: dict[int, dict[str, Any]] = {}
    for spec in slots or []:
        index = int(spec.get("slot", -1))
        if not 0 <= index < int(total_slots):
            raise ValueError(f"slot must be 0..{int(total_slots) - 1}, got {spec.get('slot')}")
        if index in by_slot:
            raise ValueError(f"slot {index} is given twice")
        by_slot[index] = spec
    enc = flp_writer._encode_event
    s_enc = flp_writer._encode_string
    out = bytearray()
    for index in range(int(total_slots)):
        spec = by_slot.get(index)
        if spec is not None:
            plugin = str(spec.get("plugin") or "").strip()
            ev212 = _as_bytes(spec.get("ev212"), "ev212")
            ev213 = _as_bytes(spec.get("ev213"), "ev213")
            if not plugin or not ev212 or not ev213:
                raise ValueError(f"slot {index} needs plugin, ev212 and ev213")
            if target_track is not None and len(ev212) == 52:
                ev212 = struct.pack("<II", target_track, index) + ev212[8:]
            color = spec.get("color_bgr")
            out += enc(201, s_enc(plugin, unicode))
            out += enc(212, ev212)
            if spec.get("display_name"):
                out += enc(203, s_enc(str(spec["display_name"]), unicode))
            out += enc(155, 0)
            out += enc(128, (_SLOT_DEFAULT_COLOR if color is None else int(color)) & 0xFFFFFFFF)
            out += enc(41, 0)
            out += enc(213, ev213)
        out += enc(98, index)
    return bytes(out)


# ---------------------------------------------------------------------------
# SQLite index
# ---------------------------------------------------------------------------

_PATCHES_TABLE_DDL = """
CREATE TABLE IF NOT EXISTS patches (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    path TEXT NOT NULL,
    kind TEXT NOT NULL,
    source_kind TEXT NOT NULL,
    origin TEXT,
    name TEXT,
    plugin TEXT,
    plugins TEXT,
    role_tags TEXT,
    source_version TEXT,
    channel_index INTEGER,
    mixer_track INTEGER,
    ch_type INTEGER,
    color_bgr INTEGER,
    sample_path TEXT,
    slot_count INTEGER,
    slots_json TEXT,
    warnings TEXT,
    sha256 TEXT NOT NULL,
    ev212 BLOB,
    ev213 BLOB,
    ev225 BLOB
);
CREATE INDEX IF NOT EXISTS patches_path ON patches(path);
CREATE INDEX IF NOT EXISTS patches_kind ON patches(kind);
CREATE INDEX IF NOT EXISTS patches_plugin ON patches(plugin COLLATE NOCASE);
"""

_PATCHES_COLUMNS = (
    "id, path, kind, source_kind, origin, name, plugin, plugins, role_tags, "
    "source_version, channel_index, mixer_track, ch_type, color_bgr, sample_path, "
    "slot_count, slots_json, warnings, sha256, ev212, ev213, ev225"
)

_SCHEMA = """
CREATE TABLE IF NOT EXISTS meta (key TEXT PRIMARY KEY, value TEXT);
CREATE TABLE IF NOT EXISTS files (
    path TEXT PRIMARY KEY, mtime_ns INTEGER NOT NULL, size INTEGER NOT NULL,
    origin TEXT, status TEXT NOT NULL, error TEXT, indexed_at REAL
);
""" + _PATCHES_TABLE_DDL


def _migrate_patches_autoincrement(conn: sqlite3.Connection) -> None:
    """Ensure existing `patches` tables use `INTEGER PRIMARY KEY AUTOINCREMENT` without recycling IDs."""
    row = conn.execute(
        "SELECT sql FROM sqlite_master WHERE type = 'table' AND name = 'patches'"
    ).fetchone()
    if row is None or not isinstance(row[0], str):
        return
    if "autoincrement" in row[0].lower():
        return
    max_id = int(conn.execute("SELECT COALESCE(MAX(id), 0) FROM patches").fetchone()[0] or 0)
    with conn:
        conn.execute("DROP TABLE IF EXISTS patches_legacy_noauto")
        conn.execute("ALTER TABLE patches RENAME TO patches_legacy_noauto")
        conn.executescript(_PATCHES_TABLE_DDL)
        conn.execute(
            f"INSERT INTO patches ({_PATCHES_COLUMNS}) "
            f"SELECT {_PATCHES_COLUMNS} FROM patches_legacy_noauto ORDER BY id"
        )
        conn.execute("DROP TABLE patches_legacy_noauto")
        if max_id > 0:
            cur = conn.execute(
                "UPDATE sqlite_sequence SET seq = MAX(seq, ?) WHERE name = 'patches'",
                (max_id,),
            )
            if cur.rowcount == 0:
                conn.execute(
                    "INSERT INTO sqlite_sequence(name, seq) VALUES ('patches', ?)",
                    (max_id,),
                )


def default_db_path() -> Path:
    """`FLMCP_PATCH_MINE_DB`, else `patch_mine.sqlite3` in the bridge folder."""
    override = os.environ.get("FLMCP_PATCH_MINE_DB")
    if override:
        return Path(os.path.expandvars(override)).expanduser()
    return paths.bridge_dir() / "patch_mine.sqlite3"


def _corrupt_index(db: Path, exc: BaseException) -> ValueError:
    return ValueError(f"patch index is corrupt; delete it and re-run index ({db}: {exc})")


def _is_corrupt(exc: sqlite3.DatabaseError) -> bool:
    """True for "not a database" / "malformed" errors, as opposed to locks or missing tables."""
    if not isinstance(exc, sqlite3.OperationalError):
        return True
    text = str(exc).lower()
    return "not a database" in text or "malformed" in text


def _connect_rw(db: Path) -> sqlite3.Connection:
    db.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(db), timeout=10)
    try:
        conn.execute("PRAGMA busy_timeout=10000")
        conn.execute("PRAGMA journal_mode=WAL")
        conn.executescript(_SCHEMA)
        _migrate_patches_autoincrement(conn)
        conn.execute("INSERT OR REPLACE INTO meta(key, value) VALUES ('schema', ?)", (str(SCHEMA_VERSION),))
        # Older indexes dropped high slots, or skipped a preset containing only high slots.
        # Revisit those files on their next scan, including roots outside this run.
        if conn.execute("INSERT OR IGNORE INTO meta VALUES ('fx_slots_25', '1')").rowcount:
            conn.execute(
                "UPDATE files SET status = 'stale' WHERE status = 'skipped' OR path IN "
                "(SELECT path FROM patches WHERE kind = 'mixer' AND warnings LIKE '%outside 0..9%')"
            )
        conn.commit()
    except sqlite3.DatabaseError as exc:
        conn.close()
        if _is_corrupt(exc):
            raise _corrupt_index(db, exc) from exc
        raise
    except BaseException:
        conn.close()
        raise
    return conn


def _connect_ro(db: Path) -> sqlite3.Connection | None:
    """A read-only connection to the patch index, or None when `db` has no `patches` table yet."""
    conn: sqlite3.Connection | None = None
    try:
        conn = sqlite3.connect(db.resolve().as_uri() + "?mode=ro", uri=True, timeout=10)
        conn.execute("PRAGMA busy_timeout=10000")
        conn.execute("SELECT 1 FROM patches LIMIT 1")
        return conn
    except sqlite3.DatabaseError as exc:  # OperationalError included
        if conn is not None:
            conn.close()
        if _is_corrupt(exc):
            raise _corrupt_index(db, exc) from exc
    except BaseException:
        if conn is not None:
            conn.close()
        raise
    # A WAL database without its -shm file can't always open read-only.
    conn = sqlite3.connect(str(db), timeout=10)
    try:
        conn.execute("PRAGMA busy_timeout=10000")
        conn.execute("PRAGMA query_only=1")
        conn.execute("SELECT 1 FROM patches LIMIT 1")
    except sqlite3.DatabaseError as exc:
        conn.close()
        if _is_corrupt(exc):
            raise _corrupt_index(db, exc) from exc
        if "no such table" in str(exc).lower():
            return None  # an empty or half-created file: same as no index at all
        raise
    except BaseException:
        conn.close()
        raise
    return conn


def _default_roots(include_factory: bool, include_user: bool, include_flps: bool) -> list[tuple[str, Path]]:
    wanted = {"user"} if include_user else set()
    if include_factory:
        wanted.add("factory")
    roots: list[tuple[str, Path]] = []
    # Mixer presets first: the folder is small and plugin presets can fill max_files.
    for origin, root in [*paths.mixer_preset_dirs(), *paths.plugin_preset_dirs()]:
        if origin in wanted:
            roots.append((origin, root))
    if include_flps:
        if include_user:
            roots.append(("user", paths.user_data_dir() / "FL Studio" / "Projects"))
        install = paths.fl_install_dir()
        if include_factory and install is not None:
            roots.append(("factory", install / "Data" / "Templates"))
            roots.append(("factory", install / "Data" / "Demo projects"))
    return roots


def _walk(root: Path, include_flps: bool) -> Iterable[Path]:
    if root.is_file():
        yield root
        return
    if not root.is_dir():
        return
    suffixes = {".fst", ".flp"} if include_flps else {".fst"}
    for dirpath, dirnames, filenames in os.walk(root):
        # Effect presets hold one plugin, not a channel or a mixer chain.
        dirnames[:] = sorted(d for d in dirnames if d.lower() not in _SKIP_DIRS)
        for filename in sorted(filenames):
            if Path(filename).suffix.lower() in suffixes:
                yield Path(dirpath) / filename


def _store(conn: sqlite3.Connection, path: str, origin: str, harvest: dict[str, Any]) -> int:
    rows = 0
    for ch in harvest["channels"]:
        small = len(ch["ev212"]) + len(ch["ev213"]) <= _MAX_STORED_BLOB
        conn.execute(
            "INSERT INTO patches(path, kind, source_kind, origin, name, plugin, plugins, role_tags,"
            " source_version, channel_index, mixer_track, ch_type, color_bgr, sample_path, slot_count,"
            " slots_json, warnings, sha256, ev212, ev213, ev225)"
            " VALUES (?, 'channel', ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 0, NULL, ?, ?, ?, ?, NULL)",
            (path, ch["source_kind"], origin, ch["name"], ch["plugin"], ch["plugin"],
             " " + " ".join(ch["role_tags"]) + " ", ch["source_version"], ch["channel_index"],
             ch["mixer_track"], ch["ch_type"], ch["color_bgr"], ch["sample_path"],
             json.dumps(ch["warnings"]), ch["sha256"],
             ch["ev212"] if small else None, ch["ev213"] if small else None),
        )
        rows += 1
    for mx in harvest["mixers"]:
        slots_meta = [
            {"slot": s["slot"], "plugin": s["plugin"], "display_name": s["display_name"],
             "color_bgr": s["color_bgr"], "state_bytes": len(s["ev213"])}
            for s in mx["slots"]
        ]
        conn.execute(
            "INSERT INTO patches(path, kind, source_kind, origin, name, plugin, plugins, role_tags,"
            " source_version, channel_index, mixer_track, ch_type, color_bgr, sample_path, slot_count,"
            " slots_json, warnings, sha256, ev212, ev213, ev225)"
            " VALUES (?, 'mixer', ?, ?, ?, ?, ?, ?, ?, NULL, ?, NULL, ?, NULL, ?, ?, ?, ?, NULL, NULL, ?)",
            (path, mx["source_kind"], origin, mx["name"],
             mx["slots"][0]["plugin"] if mx["slots"] else None,
             " | ".join(s["plugin"] for s in mx["slots"]),
             " " + " ".join(mx["role_tags"]) + " ", mx["source_version"], mx["mixer_track"],
             mx["color_bgr"], len(mx["slots"]), json.dumps(slots_meta), json.dumps(mx["warnings"]),
             mx["sha256"], mx["ev225_raw"]),
        )
        rows += 1
    return rows


def index_patches(roots: Iterable[str | Path] | None = None, *, include_factory: bool = True,
                  include_user: bool = True, include_flps: bool = True, max_files: int = 8000,
                  db_path: str | Path | None = None) -> dict[str, Any]:
    """Index channel and mixer-chain patches from local `.fst` / `.flp` files.

    Without `roots`, reads FL's user and factory plugin and mixer preset folders and, with
    `include_flps`, the user's Projects folder and FL's templates and demo projects.
    Unchanged files (same path, mtime and size) are skipped; files that no longer exist are
    pruned. `max_files` caps the files examined in one run.
    """
    started = time.monotonic()
    db = Path(db_path).expanduser() if db_path else default_db_path()
    if roots is not None:
        root_list = [("custom", Path(r).expanduser()) for r in roots]
    else:
        root_list = _default_roots(include_factory, include_user, include_flps)
    limit = max(1, int(max_files))

    conn = _connect_rw(db)
    stats = {"scanned": 0, "indexed": 0, "unchanged": 0, "skipped": 0, "errors": 0, "pruned": 0}
    errors: list[dict[str, str]] = []
    truncated = False
    seen: set[str] = set()
    try:
        known = {row[0]: (row[1], row[2], row[3]) for row in
                 conn.execute("SELECT path, mtime_ns, size, status FROM files")}
        for origin, root in root_list:
            if truncated:
                break
            for file in _walk(root, include_flps):
                key = str(file.resolve())
                if key in seen:
                    continue
                if stats["scanned"] >= limit:
                    truncated = True
                    break
                seen.add(key)
                stats["scanned"] += 1
                try:
                    st = file.stat()
                except OSError:
                    continue
                prior = known.get(key)
                if prior is not None and prior[:2] == (st.st_mtime_ns, st.st_size) and prior[2] != "stale":
                    stats["unchanged"] += 1
                    continue
                status, error, harvest = "ok", None, None
                transient_io_error = False
                try:
                    harvest = harvest_file(file)
                    if harvest["skipped"] and not harvest["channels"] and not harvest["mixers"]:
                        status = "skipped"
                except OSError as exc:
                    # Transient OS/permission error: do NOT stamp new mtime/size as scanned so
                    # the next healthy scan automatically retries and re-indexes this preset.
                    status, error = "stale", str(exc)
                    transient_io_error = True
                except (ValueError, struct.error) as exc:
                    status, error = "error", str(exc)
                with conn:
                    if transient_io_error:
                        stored_mtime = prior[0] if prior is not None else -1
                        stored_size = prior[1] if prior is not None else -1
                        conn.execute(
                            "INSERT OR REPLACE INTO files(path, mtime_ns, size, origin, status, error, indexed_at)"
                            " VALUES (?, ?, ?, ?, 'stale', ?, ?)",
                            (key, stored_mtime, stored_size, origin, error, time.time()),
                        )
                    else:
                        conn.execute("DELETE FROM patches WHERE path = ?", (key,))
                        if harvest is not None:
                            _store(conn, key, origin, harvest)
                        conn.execute(
                            "INSERT OR REPLACE INTO files(path, mtime_ns, size, origin, status, error, indexed_at)"
                            " VALUES (?, ?, ?, ?, ?, ?, ?)",
                            (key, st.st_mtime_ns, st.st_size, origin, status, error, time.time()),
                        )
                if status == "error" or transient_io_error:
                    stats["errors"] += 1
                    if len(errors) < 20:
                        errors.append({"path": key, "error": error or ""})
                elif status == "skipped":
                    stats["skipped"] += 1
                else:
                    stats["indexed"] += 1
        gone = [p for p in known if p not in seen and not Path(p).is_file()]
        with conn:
            for p in gone:
                conn.execute("DELETE FROM patches WHERE path = ?", (p,))
                conn.execute("DELETE FROM files WHERE path = ?", (p,))
        stats["pruned"] = len(gone)
        counts = dict(conn.execute("SELECT kind, COUNT(*) FROM patches GROUP BY kind").fetchall())
    finally:
        conn.close()
    return {
        "ok": True,
        "db_path": str(db),
        "roots": [{"origin": o, "path": str(r), "exists": r.exists()} for o, r in root_list],
        **stats,
        "truncated": truncated,
        "patches": {"channel": counts.get("channel", 0), "mixer": counts.get("mixer", 0)},
        "error_samples": errors,
        "seconds": round(time.monotonic() - started, 3),
    }


def _like(text: str) -> str:
    return "%" + text.replace("\\", "\\\\").replace("%", "\\%").replace("_", "\\_") + "%"


def _row_dict(row: sqlite3.Row) -> dict[str, Any]:
    return {
        "id": row["id"],
        "kind": row["kind"],
        "source_kind": row["source_kind"],
        "origin": row["origin"],
        "name": row["name"],
        "plugin": row["plugin"],
        "plugins": [p for p in (row["plugins"] or "").split(" | ") if p],
        "role_tags": (row["role_tags"] or "").split(),
        "source_version": row["source_version"],
        "source_path": row["path"],
        "channel_index": row["channel_index"],
        "mixer_track": row["mixer_track"],
        "ch_type": row["ch_type"],
        "color_bgr": row["color_bgr"],
        "sample_path": row["sample_path"],
        "slot_count": row["slot_count"],
        "slots": json.loads(row["slots_json"]) if row["slots_json"] else [],
        "warnings": json.loads(row["warnings"]) if row["warnings"] else [],
        "sha256": row["sha256"],
    }


_KIND_ALIASES = {
    "channel": ("kind", "channel"), "channels": ("kind", "channel"), "generator": ("kind", "channel"),
    "mixer": ("kind", "mixer"), "chain": ("kind", "mixer"), "fx": ("kind", "mixer"),
    "fst_generator": ("source_kind", "fst_generator"), "flp_channel": ("source_kind", "flp_channel"),
    "fst_mixer": ("source_kind", "fst_mixer"), "flp_mixer": ("source_kind", "flp_mixer"),
}


def search_patches(query: str = "", *, kind: str | None = None, plugin: str | None = None,
                   role: str | None = None, limit: int = 20,
                   db_path: str | Path | None = None) -> dict[str, Any]:
    """Search the patch index. Every word of `query` must appear in the name, plugin(s),
    role tags or path. `kind` is `channel` / `mixer` or a `source_kind`; `plugin` matches a
    plugin name by substring; `role` is one role tag. Results carry metadata, not states."""
    db = Path(db_path).expanduser() if db_path else default_db_path()
    no_index = {"ok": True, "db_path": str(db), "count": 0, "results": [],
                "hint": "No patch index yet; run index_patches first."}
    if not db.is_file():
        return no_index
    where: list[str] = []
    args: list[Any] = []
    if kind:
        alias = _KIND_ALIASES.get(kind.strip().lower())
        if alias is None:
            raise ValueError(f"Unknown kind {kind!r}; use channel, mixer or a source kind")
        where.append(f"{alias[0]} = ?")
        args.append(alias[1])
    if plugin:
        where.append("plugins LIKE ? ESCAPE '\\'")
        args.append(_like(plugin.strip()))
    if role:
        where.append("role_tags LIKE ? ESCAPE '\\'")
        args.append(_like(" " + role.strip().lower() + " "))
    words = query.lower().split()
    for word in words:
        where.append("(name || ' ' || IFNULL(plugins, '') || ' ' || IFNULL(role_tags, '') || ' ' || path)"
                     " LIKE ? ESCAPE '\\'")
        args.append(_like(word))
    sql = "SELECT * FROM patches"
    if where:
        sql += " WHERE " + " AND ".join(where)
    order_args: list[Any] = []
    if words:
        sql += " ORDER BY CASE WHEN name LIKE ? ESCAPE '\\' THEN 0 ELSE 1 END,"
        order_args.append(_like(words[0]))
    else:
        sql += " ORDER BY"
    sql += " CASE origin WHEN 'user' THEN 0 WHEN 'custom' THEN 1 ELSE 2 END, name COLLATE NOCASE, id LIMIT ?"
    cap = max(1, min(200, int(limit)))
    conn = _connect_ro(db)
    if conn is None:
        return no_index
    try:
        conn.row_factory = sqlite3.Row
        rows = conn.execute(sql, [*args, *order_args, cap]).fetchall()
        total = conn.execute("SELECT COUNT(*) FROM patches").fetchone()[0]
    finally:
        conn.close()
    results = [_row_dict(r) for r in rows]
    return {"ok": True, "db_path": str(db), "count": len(results), "indexed_total": total, "results": results}


def _guard_graft_sample_path(sample_path: Any, *, purpose: str = "patch sample") -> None:
    """Guard any non-macro concrete `sample_path` on a graft via `path_guard` (and reject unsafe FL macros)."""
    if sample_path is None:
        return
    if isinstance(sample_path, str):
        if "\x00" in sample_path:
            raise ValueError(f"{purpose} path must not contain NUL bytes")
        if any(ord(ch) < 0x20 for ch in sample_path):
            raise ValueError(f"{purpose} path must not contain ASCII control characters")
        stripped = sample_path.strip()
        if not stripped:
            return
        if stripped.casefold().startswith(("%flstudio", "%data%")):
            m = _FL_MACRO_PATH_RE.match(stripped)
            if not m:
                raise ValueError(f"Malformed FL Studio macro in {purpose} path: {sample_path!r}")
            rest = m.group(1)
            if rest.startswith(("\\\\", "//")) or "\\\\" in stripped or "//" in stripped:
                raise ValueError(f"{purpose} macro path must not contain UNC or double-slash prefixes: {sample_path!r}")
            if ":" in stripped:
                raise ValueError(f"{purpose} macro path must not contain ':' (drive or alternate data stream): {sample_path!r}")
            if any(seg == ".." or seg.strip() == ".." for seg in re.split(r"[/\\]+", stripped)):
                raise ValueError(f"{purpose} macro path must not contain parent-directory traversal ('..'): {sample_path!r}")
            return
    path_guard.guard_path(sample_path, mode="read", purpose=purpose, allow_missing=True)


def get_patch_graft(patch_id: int, *, target_version: Any = DEFAULT_TARGET_VERSION,
                    allow_newer: bool = False, db_path: str | Path | None = None) -> dict[str, Any]:
    """The graft for an indexed patch. Channel states stored in the index are used directly;
    everything else is re-read from the source file and checked against the indexed hash."""
    db = Path(db_path).expanduser() if db_path else default_db_path()
    if not db.is_file():
        raise ValueError("No patch index yet; run index_patches first")
    conn = _connect_ro(db)
    if conn is None:
        raise ValueError("No patch index yet; run index_patches first")
    try:
        conn.row_factory = sqlite3.Row
        row = conn.execute("SELECT * FROM patches WHERE id = ?", (int(patch_id),)).fetchone()
    finally:
        conn.close()
    if row is None:
        raise ValueError(f"No indexed patch with id {patch_id}")
    path_guard.guard_path(row["path"], mode="read", purpose="patch source", allow_missing=True)
    meta = _row_dict(row)
    if row["kind"] == "channel" and row["ev212"] is not None and row["ev213"] is not None:
        ev212, ev213 = bytes(row["ev212"]), bytes(row["ev213"])
        if _channel_sha(row["plugin"] or "", ev212, ev213) != row["sha256"]:
            raise ValueError(f"Indexed state of patch {patch_id} is corrupt; re-run index_patches")
        warnings = meta["warnings"] + _check_version(row["source_version"], target_version, allow_newer)
        graft = {k: meta[k] for k in ("plugin", "name", "ch_type", "color_bgr", "sample_path", "source_version",
                                       "source_path", "source_kind", "channel_index", "mixer_track",
                                       "role_tags", "sha256")}
        _guard_graft_sample_path(graft.get("sample_path"), purpose="patch sample")
        return {"ok": True, "kind": "channel", **graft, "ev212": ev212, "ev213": ev213, "warnings": warnings}
    if row["kind"] == "channel":
        graft = extract_channel_graft(row["path"], channel_index=row["channel_index"] or 0,
                                      target_version=target_version, allow_newer=allow_newer)
    else:
        graft = extract_mixer_chain_graft(row["path"], mixer_track=row["mixer_track"],
                                          target_version=target_version, allow_newer=allow_newer)
    if graft["sha256"] != row["sha256"]:
        raise ValueError(f"{row['path']} changed since it was indexed; re-run index_patches")
    _guard_graft_sample_path(graft.get("sample_path"), purpose="patch sample")
    return graft
