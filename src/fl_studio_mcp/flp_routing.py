"""Decode, modify, and build FL Studio offline mixer routing topology (`ev 235` + `ev 225`).

Binary layout verified across all 168 factory `.flp` files in FL Studio 2026
(`Data/**/*.flp`, FL 10.9 through FL 26.1.99; 16,996 `ev 235` routing arrays and
42,975 `ev 225` send-level records):

1. Event `235` (`FL_MixerRouting`, inside each mixer track block):
   - Sits immediately after the track's last FX slot terminator `ev 98` (or `ev 213` /
     `ev 236` on tracks without slot frames) and immediately before track tail `ev 165`
     (FL 24.2+) or `ev 154` (FL <= 24.1).
   - Byte array indexed by 0-based destination track `dst` (`0` = Master):
       * `0x01`: route enabled (`59,433` bytes across all 168 FLPs)
       * `0x00`: route disabled (`1,713,005` bytes across all 168 FLPs)
       * No other byte values ever appear.
   - Master (`track 0`) and hidden `Current` (`track N - 1`) never have outgoing routes;
     self-routes (`src == dst`) and routing cycles never occur (0 across all 168 FLPs).
   - Length convention by FL version:
       * FL <  24.2 (10.9–24.1): fixed `track_count` bytes (105 or 127) on every track.
       * FL >= 24.2 (24.2–26.1): trailing-zero trimmed to `max(dst) + 1` bytes when routed
         (e.g. `b"\\x01"` for Master-only); unrouted tracks write `b"\\x00"` (FL 24.2.99.4831–
         26.1.99) or omit `ev 235` (FL 24.2.99.4720 templates).

2. Event `225` (`FL_InitFxParams`, single project-wide event after the last mixer track):
   - Packed 12-byte `<III` records `(zero=0, param_id, value)`.
   - Send-level parameter ID (`slot` is always 0 across all 42,975 factory records):
       * FL >= 24.2 (1,685/1,685 records): `plug_base = 0x7000` (512 tracks),
         `send_base = 0x2000` (offsets `0x2000..0x21FF`):
         `param_id = ((0x7000 + (src << 6)) << 16) | (0x2000 + dst)`.
       * FL <  24.2 (41,290/41,290 records): `plug_base = 0x2000` (128 tracks),
         `send_base = 0x1F40` (offsets `0x1F40..0x1FBF`):
         `param_id = ((0x2000 + (src << 6)) << 16) | (0x1F40 + dst)`.
   - Send level integer range (matching FL's `mixer.getRouteToLevel`):
       * `0..16000` raw <-> `0.0..1.0` normalized (`level = raw / 16000.0`).
       * `0` (`0.0`): silent / sidechain send (`1,555` of `1,685` modern send records).
       * `12800` (`0.8`): 0 dB unity (100%) default — FL omits `ev 225` send records at
         unity (`0` occurrences of `12800` across all 168 FLPs; `1,982` modern enabled
         routes omit `ev 225` and use implicit unity `0.8`).
       * `16000` (`1.0`): +5.6 dB (125%) maximum send.
   - On FL >= 24.2, disabled routes never appear in `ev 225` (`0` orphan send records).
"""

from __future__ import annotations

import math
import re
import struct
from typing import Any

from . import flp_parser, flp_writer

SEND_LEVEL_MAX_RAW = 16000
SEND_LEVEL_DEFAULT_RAW = 12800
SEND_LEVEL_DEFAULT = 0.8

_MODERN_ROUTING_SINCE = (24, 2)
PLUG_BASE_MODERN = 0x7000
_PLUG_SPAN_MODERN = 0x8000  # 512 mixer tracks * 64 slots
PLUG_BASE_LEGACY = 0x2000
_PLUG_SPAN_LEGACY = 0x2000  # 128 mixer tracks * 64 slots
SEND_BASE_MODERN = 0x2000
_SEND_SPAN_MODERN = 0x200   # 512 destination tracks
SEND_BASE_LEGACY = 0x1F40
_SEND_SPAN_LEGACY = 0x80    # 128 destination tracks
_EV225_RECORD_SIZE = 12
_TAIL_KEYS = (133, 243, 47)


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------

def _split_flp_container(data: bytes) -> tuple[bytes | None, bytes]:
    """Return `(header_18_bytes, body_bytes)` for a full `.flp`, else `(None, raw_body)`."""
    raw = bytes(data)
    if (
        len(raw) >= 22
        and raw[:4] == b"FLhd"
        and struct.unpack_from("<I", raw, 4)[0] == 6
        and raw[14:18] == b"FLdt"
    ):
        dt_len = struct.unpack_from("<I", raw, 18)[0]
        if 22 + dt_len > len(raw):
            raise ValueError("Incomplete FLdt chunk")
        if 22 + dt_len == len(raw):
            return raw[:18], raw[22:]
    return None, raw


def _parse_version_tuple(version: Any) -> tuple[int, ...] | None:
    if version is None:
        return None
    if isinstance(version, (tuple, list)):
        if not version:
            return None
        parts = []
        for item in version[:3]:
            if isinstance(item, bool) or not isinstance(item, int) or item < 0:
                raise ValueError(f"version components must be non-negative integers, got {version!r}")
            parts.append(item)
        return tuple(parts)
    if isinstance(version, str):
        nums = tuple(int(v) for v in re.findall(r"\d+", version)[:3])
        return nums or None
    raise ValueError(f"Unsupported version specifier {version!r}")


def _detect_version(events: list[tuple[int, memoryview, memoryview]]) -> tuple[int, ...] | None:
    for key, payload, _ in events:
        if key == 199:
            ver_text = bytes(payload).decode("cp1252", "replace").rstrip("\0")
            nums = tuple(int(v) for v in re.findall(r"\d+", ver_text)[:3])
            return nums or None
    return None


def _require_int(value: Any, what: str, *, lo: int, hi: int) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f"{what} must be an integer in {lo}..{hi}, got {value!r}")
    if not lo <= value <= hi:
        raise ValueError(f"{what} must be in {lo}..{hi}, got {value}")
    return value


def _resolve_bases(
    version: tuple[int, ...] | None,
    ev225_raw: bytes,
) -> tuple[int, int, int]:
    """Return `(plug_base, send_base, max_tracks)` for `version` or existing `ev 225`."""
    if version is not None:
        if version >= _MODERN_ROUTING_SINCE:
            return PLUG_BASE_MODERN, SEND_BASE_MODERN, _SEND_SPAN_MODERN
        return PLUG_BASE_LEGACY, SEND_BASE_LEGACY, _SEND_SPAN_LEGACY
    if ev225_raw and len(ev225_raw) % _EV225_RECORD_SIZE == 0:
        has_modern = False
        has_legacy = False
        for pos in range(0, len(ev225_raw), _EV225_RECORD_SIZE):
            item = struct.unpack_from("<I", ev225_raw, pos + 4)[0] >> 16
            if PLUG_BASE_MODERN <= item < PLUG_BASE_MODERN + _PLUG_SPAN_MODERN:
                has_modern = True
                break
            if PLUG_BASE_LEGACY <= item < PLUG_BASE_LEGACY + _PLUG_SPAN_LEGACY:
                has_legacy = True
        if has_modern:
            return PLUG_BASE_MODERN, SEND_BASE_MODERN, _SEND_SPAN_MODERN
        if has_legacy:
            return PLUG_BASE_LEGACY, SEND_BASE_LEGACY, _SEND_SPAN_LEGACY
    return PLUG_BASE_MODERN, SEND_BASE_MODERN, _SEND_SPAN_MODERN


def _send_param_id(src: int, dst: int, plug_base: int, send_base: int) -> int:
    return ((plug_base + (src << 6)) << 16) | (send_base + dst)


def _decode_send_param_id(
    pid: int,
    plug_base: int,
    send_base: int,
    max_tracks: int,
) -> tuple[int, int] | None:
    """Return `(src, dst)` if `pid` is a mixer send-level record in the active base, else None."""
    item = (pid >> 16) & 0xFFFF
    offset = pid & 0xFFFF
    span = _PLUG_SPAN_MODERN if plug_base == PLUG_BASE_MODERN else _PLUG_SPAN_LEGACY
    if not plug_base <= item < plug_base + span:
        return None
    local = item - plug_base
    if (local & 0x3F) != 0:
        return None
    if not send_base <= offset < send_base + max_tracks:
        return None
    return local >> 6, offset - send_base


def _level_to_raw(level: Any, what: str) -> int:
    if isinstance(level, bool) or not isinstance(level, (int, float)):
        raise ValueError(f"{what} must be a number in 0.0..1.0, got {level!r}")
    val = float(level)
    if not math.isfinite(val) or not 0.0 <= val <= 1.0:
        raise ValueError(f"{what} must be finite and within 0.0..1.0, got {level!r}")
    return max(0, min(SEND_LEVEL_MAX_RAW, int(round(val * SEND_LEVEL_MAX_RAW))))


def _raw_to_level(raw: int) -> float:
    return raw / float(SEND_LEVEL_MAX_RAW)


def _normalize_route_spec(
    spec: dict[str, Any],
    idx: int,
    *,
    track_count: int,
    max_tracks: int,
) -> dict[str, Any]:
    if not isinstance(spec, dict):
        raise ValueError(f"routes[{idx}] must be a dict, got {type(spec).__name__}")
    has_current = track_count >= 3
    hi_track = min(track_count, max_tracks) - 1
    if track_count < 2 or hi_track < 1:
        raise ValueError(f"Mixer requires at least 2 tracks for routing, have {track_count}")

    src = _require_int(spec.get("src"), f"routes[{idx}].src", lo=0, hi=hi_track)
    dst = _require_int(spec.get("dst"), f"routes[{idx}].dst", lo=0, hi=hi_track)

    if src == 0:
        raise ValueError(f"routes[{idx}]: cannot route Master track (0) to another mixer track")
    if has_current and src == track_count - 1:
        raise ValueError(f"routes[{idx}]: cannot route from FL Studio's hidden Current track ({src})")
    if has_current and dst == track_count - 1:
        raise ValueError(f"routes[{idx}]: cannot route to FL Studio's hidden Current track ({dst})")
    if src == dst:
        raise ValueError(f"routes[{idx}]: cannot route mixer track {src} to itself (feedback loop)")

    sidechain_raw = spec.get("sidechain", False)
    if not isinstance(sidechain_raw, bool):
        raise ValueError(f"routes[{idx}].sidechain must be a bool, got {sidechain_raw!r}")
    enabled_raw = spec.get("enabled")
    if enabled_raw is not None and not isinstance(enabled_raw, bool):
        raise ValueError(f"routes[{idx}].enabled must be a bool, got {enabled_raw!r}")
    level_raw = spec.get("level")

    if sidechain_raw:
        if enabled_raw is False:
            raise ValueError(f"routes[{idx}]: sidechain=True cannot be combined with enabled=False")
        if level_raw is not None:
            raw_lvl = _level_to_raw(level_raw, f"routes[{idx}].level")
            if raw_lvl != 0:
                raise ValueError(
                    f"routes[{idx}]: sidechain=True requires level=0.0 (or omitted), got {level_raw!r}"
                )
        return {"src": src, "dst": dst, "enabled": True, "level": 0.0, "raw_level": 0, "sidechain": True}

    enabled = True if enabled_raw is None else enabled_raw
    raw_level: int | None = None
    norm_level: float | None = None
    if level_raw is not None:
        raw_level = _level_to_raw(level_raw, f"routes[{idx}].level")
        norm_level = _raw_to_level(raw_level)
    if not enabled:
        raw_level = None
        norm_level = None
    return {
        "src": src,
        "dst": dst,
        "enabled": enabled,
        "level": norm_level,
        "raw_level": raw_level,
        "sidechain": bool(enabled and raw_level == 0),
    }


def _check_acyclic(adjacency: dict[int, set[int]], track_count: int) -> None:
    """Raise `ValueError` with the exact cycle path if `adjacency` contains any directed cycle."""
    # 0 = unvisited, 1 = on current DFS stack, 2 = finished
    state: dict[int, int] = {}
    parent_path: list[int] = []
    pos_in_path: dict[int, int] = {}

    for start in range(track_count):
        if state.get(start, 0) != 0:
            continue
        state[start] = 1
        pos_in_path[start] = len(parent_path)
        parent_path.append(start)
        stack: list[tuple[int, Any]] = [(start, iter(sorted(adjacency.get(start, ()))))]
        while stack:
            node, it = stack[-1]
            try:
                nxt = next(it)
            except StopIteration:
                state[node] = 2
                parent_path.pop()
                pos_in_path.pop(node, None)
                stack.pop()
                continue
            nxt_state = state.get(nxt, 0)
            if nxt_state == 1:
                cycle = parent_path[pos_in_path[nxt]:] + [nxt]
                chain = " -> ".join(str(t) for t in cycle)
                raise ValueError(f"Mixer routing feedback cycle detected: {chain}")
            if nxt_state == 0:
                state[nxt] = 1
                pos_in_path[nxt] = len(parent_path)
                parent_path.append(nxt)
                stack.append((nxt, iter(sorted(adjacency.get(nxt, ())))))


def _encode_ev235_payload(destinations: set[int], track_count: int, *, trimmed: bool) -> bytes:
    if not destinations:
        return b"\x00" if trimmed else bytes(track_count)
    length = (max(destinations) + 1) if trimmed else track_count
    buf = bytearray(length)
    for dst in destinations:
        buf[dst] = 1
    return bytes(buf)


def _locate_mixer_structure(
    events: list[tuple[int, memoryview, memoryview]],
) -> tuple[list[int], int | None, int]:
    """Return `(track_header_indices, ev225_index_or_None, mixer_end_index)`."""
    track_pos = [i for i, (k, _, _) in enumerate(events) if k == 236]
    if not track_pos:
        return [], None, len(events)
    ev225_pos = next((i for i in range(track_pos[-1], len(events)) if events[i][0] == 225), None)
    mixer_end = ev225_pos if ev225_pos is not None else len(events)
    return track_pos, ev225_pos, mixer_end


def _parse_ev225_records(raw: bytes) -> list[tuple[int, int, int]]:
    if not raw:
        return []
    if len(raw) % _EV225_RECORD_SIZE != 0:
        raise ValueError(f"ev 225 payload must be a multiple of {_EV225_RECORD_SIZE} bytes, got {len(raw)}")
    return [struct.unpack_from("<III", raw, pos) for pos in range(0, len(raw), _EV225_RECORD_SIZE)]


# ---------------------------------------------------------------------------
# Public APIs
# ---------------------------------------------------------------------------

def decode_mixer_routing(
    body: bytes,
    *,
    version: tuple[int, ...] | None = None,
) -> dict[str, Any]:
    """Decode mixer track routing (`ev 235`) and send levels (`ev 225`) from an FLP body.

    Accepts either a raw `FLdt` event-stream body or a complete `.flp` container.
    Returns:
      - `track_count`: total mixer tracks (`ev 236` count, including Master and Current)
      - `insert_count`: usable insert tracks (`track_count - 2` when `track_count >= 3`)
      - `version`: detected or explicit FL version tuple
      - `plug_base`, `send_base`: resolved `ev 225` parameter base & send offset base
      - `routes`: sorted list of enabled routes
        `[{"src": int, "dst": int, "enabled": True, "level": float | None, "sidechain": bool}]`
        where `level` is `None` when FL uses its implicit unity default (`0.8` / 12800,
        omitted from `ev 225`), `0.0` for silent sidechain routes, or `raw / 16000.0`
        (`0.0..1.0`) when an explicit `ev 225` send record is present.
      - `by_track`: `{src_track: [route_dict, ...]}` for every mixer track `0..track_count-1`.
    """
    _, raw_body = _split_flp_container(body)
    events = list(flp_parser._iter_raw_events(memoryview(raw_body)))
    eff_ver = _parse_version_tuple(version)
    if eff_ver is None:
        eff_ver = _detect_version(events)

    track_pos, ev225_pos, mixer_end = _locate_mixer_structure(events)
    track_count = len(track_pos)
    ev225_raw = bytes(events[ev225_pos][1]) if ev225_pos is not None else b""
    plug_base, send_base, max_tracks = _resolve_bases(eff_ver, ev225_raw)

    sends_225: dict[tuple[int, int], int] = {}
    for _zero, pid, val in _parse_ev225_records(ev225_raw):
        decoded = _decode_send_param_id(pid, plug_base, send_base, max_tracks)
        if decoded is not None:
            sends_225[decoded] = val

    routes: list[dict[str, Any]] = []
    by_track: dict[int, list[dict[str, Any]]] = {t: [] for t in range(track_count)}

    for src, start in enumerate(track_pos):
        end = track_pos[src + 1] if src + 1 < track_count else mixer_end
        ev235_payload = next((bytes(events[i][1]) for i in range(start + 1, end) if events[i][0] == 235), None)
        if not ev235_payload:
            continue
        for dst, flag in enumerate(ev235_payload):
            if flag == 0:
                continue
            if dst >= track_count:
                continue
            raw_val = sends_225.get((src, dst))
            if raw_val is None:
                level: float | None = None
                sidechain = False
            else:
                level = _raw_to_level(raw_val)
                sidechain = raw_val == 0
            entry: dict[str, Any] = {
                "src": src,
                "dst": dst,
                "enabled": True,
                "level": level,
                "sidechain": sidechain,
            }
            routes.append(entry)
            by_track[src].append(entry)

    insert_count = max(0, track_count - 2) if track_count >= 3 else max(0, track_count - 1)
    return {
        "track_count": track_count,
        "insert_count": insert_count,
        "version": eff_ver,
        "plug_base": plug_base,
        "send_base": send_base,
        "routes": routes,
        "by_track": by_track,
    }


def build_ev235_routing(
    track_count: int,
    routes: list[dict[str, Any]],
    *,
    default_to_master: bool = True,
    trimmed: bool = True,
) -> list[bytes]:
    """Build per-track `ev 235` routing payload bytes for a fresh mixer of `track_count` tracks.

    Returns a list of `track_count` `bytes` payloads (index `0` = Master, `1..N-2` = inserts,
    `N-1` = hidden Current when `track_count >= 3`).
    When `default_to_master=True` (default), every insert starts routed to Master (`0`), and
    `routes` enables bus/send/sidechain edges or disconnects edges (`enabled=False`).
    When `trimmed=True` (default, FL 24.2–26.2), trailing zeros are trimmed (`b"\\x00"` for
    unrouted tracks); `trimmed=False` pads every track to `track_count` bytes (FL 12–24.1).
    Enforces bounds checks, Master/Current guards, self-route rejection, and cycle detection.
    """
    n_tracks = _require_int(track_count, "track_count", lo=2, hi=_SEND_SPAN_MODERN)
    if not isinstance(routes, list):
        raise ValueError("routes must be a list of route dicts")
    if not isinstance(default_to_master, bool):
        raise ValueError("default_to_master must be a bool")
    if not isinstance(trimmed, bool):
        raise ValueError("trimmed must be a bool")

    has_current = n_tracks >= 3
    adjacency: dict[int, set[int]] = {t: set() for t in range(n_tracks)}
    if default_to_master:
        last_insert = n_tracks - 2 if has_current else n_tracks - 1
        for src in range(1, last_insert + 1):
            adjacency[src].add(0)

    for idx, spec in enumerate(routes):
        norm = _normalize_route_spec(spec, idx, track_count=n_tracks, max_tracks=_SEND_SPAN_MODERN)
        if norm["enabled"]:
            adjacency[norm["src"]].add(norm["dst"])
        else:
            adjacency[norm["src"]].discard(norm["dst"])

    _check_acyclic(adjacency, n_tracks)
    return [_encode_ev235_payload(adjacency[t], n_tracks, trimmed=trimmed) for t in range(n_tracks)]


def build_ev225_sends(
    routes: list[dict[str, Any]],
    *,
    target_version: tuple[int, ...] | None = None,
    track_count: int | None = None,
) -> bytes:
    """Encode explicit `ev 225` send-level records for fresh FLP builds (companion to `build_ev235_routing`).

    Only enabled routes with an explicit `level` (including `sidechain=True` -> `0`) emit
    12-byte records; default unity routes (`level=None`) and disabled routes emit nothing.
    """
    if not isinstance(routes, list):
        raise ValueError("routes must be a list of route dicts")
    ver = _parse_version_tuple(target_version)
    plug_base, send_base, max_tracks = _resolve_bases(ver, b"")
    eff_tracks = max_tracks if track_count is None else _require_int(track_count, "track_count", lo=2, hi=max_tracks)

    final_levels: dict[tuple[int, int], int | None] = {}
    for idx, spec in enumerate(routes):
        norm = _normalize_route_spec(spec, idx, track_count=eff_tracks, max_tracks=max_tracks)
        pair = (norm["src"], norm["dst"])
        if norm["enabled"] and norm["raw_level"] is not None:
            final_levels[pair] = norm["raw_level"]
        else:
            final_levels.pop(pair, None)

    out = bytearray()
    for (src, dst), raw_val in sorted(final_levels.items()):
        if raw_val is not None:
            pid = _send_param_id(src, dst, plug_base, send_base)
            out.extend(struct.pack("<III", 0, pid, raw_val))
    return bytes(out)


def apply_mixer_routing(
    body: bytes,
    routes: list[dict[str, Any]],
    *,
    target_version: tuple[int, ...] | None = None,
) -> bytes:
    """Apply mixer bus, send, and sidechain route edits to an FLP `FLdt` body (or full `.flp`).

    Each entry in `routes` supports:
        `{"src": int, "dst": int, "enabled": bool = True, "level": float | None = None, "sidechain": bool = False}`
    With `sidechain=True`, sets `enabled=True, level=0.0` (raw `0` in `ev 225`).
    With `enabled=True, level=None`, omits any `ev 225` send override so FL uses default
    unity (`0.8` / 12800). With `enabled=False`, disables the route in `ev 235` and clears
    any `ev 225` send record for `(src, dst)`.

    Enforces track bounds, rejects Master (`0`) outgoing routes, hidden Current track
    routes, self-loops, and any feedback cycle in the resulting routing graph.
    Untouched mixer tracks, FX slot blocks, and non-touched `ev 225` records are preserved
    byte-for-byte. Round-trip verifies the rebuilt stream via `decode_mixer_routing`.
    """
    if not isinstance(routes, list):
        raise ValueError("routes must be a list of route dicts")
    header, raw_body = _split_flp_container(body)
    events = list(flp_parser._iter_raw_events(memoryview(raw_body)))
    track_pos, ev225_pos, mixer_end = _locate_mixer_structure(events)
    track_count = len(track_pos)
    if track_count == 0:
        raise ValueError("Project has no mixer tracks (ev 236)")
    if not routes:
        return bytes(body)

    explicit_ver = _parse_version_tuple(target_version)
    detected_ver = _detect_version(events)
    eff_ver = explicit_ver if explicit_ver is not None else detected_ver
    existing_ev225 = bytes(events[ev225_pos][1]) if ev225_pos is not None else b""
    plug_base, send_base, max_tracks = _resolve_bases(eff_ver, existing_ev225)

    # Read current ev 235 routing state per track and detect trimmed vs full legacy array style.
    orig_dsts: dict[int, set[int]] = {}
    ev235_event_idx: dict[int, int | None] = {}
    all_existing_full = True
    seen_any_ev235 = False
    for src, start in enumerate(track_pos):
        end = track_pos[src + 1] if src + 1 < track_count else mixer_end
        idx_235 = next((i for i in range(start + 1, end) if events[i][0] == 235), None)
        ev235_event_idx[src] = idx_235
        if idx_235 is not None:
            pay = bytes(events[idx_235][1])
            seen_any_ev235 = True
            if len(pay) != track_count:
                all_existing_full = False
            orig_dsts[src] = {d for d, b in enumerate(pay) if b != 0 and d < track_count}
        else:
            orig_dsts[src] = set()

    if eff_ver is not None:
        use_trimmed = eff_ver >= _MODERN_ROUTING_SINCE
    elif seen_any_ev235 and all_existing_full and plug_base == PLUG_BASE_LEGACY:
        use_trimmed = False
    else:
        use_trimmed = plug_base == PLUG_BASE_MODERN

    # Apply route edits onto a copy of adjacency and track desired ev 225 send updates.
    new_dsts: dict[int, set[int]] = {t: set(ds) for t, ds in orig_dsts.items()}
    send_updates: dict[tuple[int, int], int | None] = {}  # (src, dst) -> raw int or None (remove)
    touched_tracks: set[int] = set()

    for idx, spec in enumerate(routes):
        norm = _normalize_route_spec(spec, idx, track_count=track_count, max_tracks=max_tracks)
        src, dst = norm["src"], norm["dst"]
        pair = (src, dst)
        touched_tracks.add(src)
        if norm["enabled"]:
            new_dsts[src].add(dst)
            send_updates[pair] = norm["raw_level"]  # None omits ev 225 (default unity 0.8)
        else:
            new_dsts[src].discard(dst)
            send_updates[pair] = None

    # Validate acyclicity on the complete resulting routing graph!
    _check_acyclic(new_dsts, track_count)

    enc = flp_writer._encode_event

    # Plan per-track ev 235 replacements / insertions ONLY for tracks whose route set changed.
    replace_event: dict[int, bytes] = {}
    insert_after_event: dict[int, bytes] = {}
    for src in sorted(touched_tracks):
        if new_dsts[src] == orig_dsts[src]:
            continue  # preserve track's ev 235 byte-for-byte when destinations didn't change
        new_pay = _encode_ev235_payload(new_dsts[src], track_count, trimmed=use_trimmed)
        new_ev235 = enc(235, new_pay)
        idx_235 = ev235_event_idx[src]
        if idx_235 is not None:
            replace_event[idx_235] = new_ev235
        else:
            # Canonical position: immediately after the track's last ev 98 (or ev 213 / ev 236).
            start = track_pos[src]
            end = track_pos[src + 1] if src + 1 < track_count else mixer_end
            anchor = start
            for i in range(start + 1, end):
                if events[i][0] in (53, 98, 213):
                    anchor = i
            insert_after_event[anchor] = new_ev235

    # Patch ev 225 preserving all untouched records byte-for-byte in original order.
    orig_records = _parse_ev225_records(existing_ev225)
    pid_to_update: dict[int, int | None] = {
        _send_param_id(src, dst, plug_base, send_base): raw_val
        for (src, dst), raw_val in send_updates.items()
    }
    patched_ev225_chunks: list[bytes] = []
    updated_pids: set[int] = set()
    ev225_changed = False

    for pos_idx, (zero, pid, val) in enumerate(orig_records):
        if pid in pid_to_update:
            target_val = pid_to_update[pid]
            if target_val is None:
                ev225_changed = True
                continue  # remove send record
            if pid in updated_pids:
                ev225_changed = True
                continue  # drop duplicate record for same (src, dst)
            updated_pids.add(pid)
            if target_val != val:
                ev225_changed = True
                patched_ev225_chunks.append(struct.pack("<III", zero, pid, target_val))
            else:
                patched_ev225_chunks.append(
                    existing_ev225[pos_idx * _EV225_RECORD_SIZE:(pos_idx + 1) * _EV225_RECORD_SIZE]
                )
        else:
            patched_ev225_chunks.append(
                existing_ev225[pos_idx * _EV225_RECORD_SIZE:(pos_idx + 1) * _EV225_RECORD_SIZE]
            )

    for (src, dst), raw_val in sorted(send_updates.items()):
        if raw_val is None:
            continue
        pid = _send_param_id(src, dst, plug_base, send_base)
        if pid not in updated_pids:
            ev225_changed = True
            patched_ev225_chunks.append(struct.pack("<III", 0, pid, raw_val))
            updated_pids.add(pid)

    new_ev225_bytes = b"".join(patched_ev225_chunks)
    insert_ev225_at: int | None = None
    if ev225_pos is not None:
        if ev225_changed:
            replace_event[ev225_pos] = enc(225, new_ev225_bytes)
    elif new_ev225_bytes:
        insert_ev225_at = next(
            (i for i in range(track_pos[-1], len(events)) if events[i][0] in _TAIL_KEYS),
            len(events),
        )

    out = bytearray()
    for i, (_, _, raw_ev) in enumerate(events):
        if i == insert_ev225_at:
            out.extend(enc(225, new_ev225_bytes))
        out.extend(replace_event.get(i, raw_ev))
        if i in insert_after_event:
            out.extend(insert_after_event[i])
    if insert_ev225_at == len(events):
        out.extend(enc(225, new_ev225_bytes))

    new_body = bytes(out)

    # Mandatory round-trip verification via decode_mixer_routing.
    verified = decode_mixer_routing(new_body, version=eff_ver)
    verified_map = {(r["src"], r["dst"]): r for r in verified["routes"]}
    for (src, dst), expected_raw in send_updates.items():
        should_exist = dst in new_dsts[src]
        actual = verified_map.get((src, dst))
        if should_exist:
            if actual is None:
                raise ValueError(f"Round-trip verification failed: missing route {src} -> {dst}")
            expected_level = None if expected_raw is None else _raw_to_level(expected_raw)
            if actual["level"] != expected_level or actual["sidechain"] != (expected_raw == 0):
                raise ValueError(f"Round-trip verification failed for route {src} -> {dst}")
        elif actual is not None:
            raise ValueError(f"Round-trip verification failed: route {src} -> {dst} was not removed")

    if header is not None:
        return header + struct.pack("<I", len(new_body)) + new_body
    return new_body
