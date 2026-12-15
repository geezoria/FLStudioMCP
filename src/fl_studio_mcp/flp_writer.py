"""Offline copy-on-write `.flp` arrangement patcher, missing-asset auditor, and structural diff.

Preserves every untouched event (including plugin wrapper states and FL 26 extended `172`
events) byte-for-byte verbatim, refuses to overwrite the source `.flp` in place, and
re-parses the rebuilt buffer with `flp_parser._inspect()` before writing atomically.
"""

from __future__ import annotations

from collections import Counter
import hashlib
import math
import os
import re
import struct
import tempfile
from pathlib import Path
from typing import Any

from . import flp_parser, paths

_PATTERN_BASE = 20480  # 0x5000
_MARKER_BASE = 0x08000000
_MAX_MARKER_TICKS = 0x01000000  # low 24 bits; high byte holds FL marker action flags
_DEFAULT_TAIL_16_32 = bytes.fromhex("7800400040648080ffffffffffffffff")
_CHANNEL_CLIP_TAIL_16_24 = bytes.fromhex("7800400040648080")


def _encode_event(key: int, payload: bytes | int) -> bytes:
    if key < 192:
        size = 1 << (key // 64)
        val = int(payload)
        return bytes([key]) + val.to_bytes(size, "little", signed=val < 0)
    raw = bytes(payload)
    n = len(raw)
    prefix = bytearray([key])
    while n >= 128:
        prefix.append((n & 127) | 128)
        n >>= 7
    prefix.append(n)
    return bytes(prefix) + raw


def _encode_string(text: str, unicode: bool) -> bytes:
    return (text + "\0").encode("utf-16le" if unicode else "cp1252", "replace")


def _detect_stride(raw_clips: bytes, version: tuple[int, ...]) -> tuple[int, bytes | None]:
    """Return `(stride, template_pattern_row_or_None)` for an arrangement's event 233."""
    max_tracks = 500 if version >= (12, 9, 1) else 199
    if raw_clips:
        for stride in (88, 80, 60, 32):
            if len(raw_clips) % stride:
                continue
            template: bytes | None = None
            valid = True
            for pos in range(0, len(raw_clips), stride):
                _start, base, item, _length, rev = struct.unpack_from("<IHHIH", raw_clips, pos)
                if base != _PATTERN_BASE or rev >= max_tracks:
                    valid = False
                    break
                if template is None and item > _PATTERN_BASE:
                    template = bytes(raw_clips[pos : pos + stride])
            if valid:
                return stride, template
        raise ValueError("Unrecognized Playlist record layout; refusing to patch event 233 safely")
    if version >= (26, 0):
        return 88, None
    if version >= (24, 0):
        return 80, None
    if version >= (20, 0):
        return 60, None
    return 32, None


def _build_pattern_clip(
    stride: int,
    max_tracks: int,
    *,
    pattern: int,
    track: int,
    position_ticks: int,
    length_ticks: int,
    template: bytes | None = None,
) -> bytes:
    if not 1 <= pattern <= 999:
        raise ValueError(f"pattern index {pattern} must be 1–999")
    if not 1 <= track <= max_tracks:
        raise ValueError(f"playlist track {track} must be 1–{max_tracks}")
    if position_ticks < 0 or position_ticks > 0xFFFFFFFF:
        raise ValueError("position_ticks must be a non-negative 32-bit integer")
    if length_ticks <= 0 or length_ticks > 0xFFFFFFFF:
        raise ValueError("length_ticks must be a positive 32-bit integer")

    if template is not None and len(template) == stride:
        buf = bytearray(template)
    else:
        buf = bytearray(stride)
        if stride >= 32:
            buf[16:32] = _DEFAULT_TAIL_16_32
        if stride >= 72:
            struct.pack_into("<d", buf, 64, 1.0)

    struct.pack_into(
        "<IHHIHH",
        buf,
        0,
        position_ticks,
        _PATTERN_BASE,
        _PATTERN_BASE + pattern,
        length_ticks,
        max_tracks - track,
        0,  # ungrouped
    )
    if stride >= 32:
        # Ensure untrimmed start/end offsets on newly placed pattern clips.
        struct.pack_into("<II", buf, 24, 0xFFFFFFFF, 0xFFFFFFFF)
    if stride >= 36 and template is not None:
        # Avoid duplicating another clip's internal unique id.
        struct.pack_into("<I", buf, 32, 0)
    return bytes(buf)


def _build_channel_clip(
    stride: int,
    max_tracks: int,
    *,
    channel: int,
    track: int,
    position_ticks: int,
    length_ticks: int,
    ppq: int = 96,
) -> bytes:
    """Build an FL Playlist Audio/Channel Clip record (`item = channel < 20480`)."""
    if isinstance(channel, bool) or not 0 <= channel < _PATTERN_BASE:
        raise ValueError(f"channel index {channel} must be 0–{_PATTERN_BASE - 1}")
    if not 1 <= track <= max_tracks:
        raise ValueError(f"playlist track {track} must be 1–{max_tracks}")
    if position_ticks < 0 or position_ticks > 0xFFFFFFFF:
        raise ValueError("position_ticks must be a non-negative 32-bit integer")
    if length_ticks <= 0 or length_ticks > 0xFFFFFFFF:
        raise ValueError("length_ticks must be a positive 32-bit integer")

    buf = bytearray(stride)
    if stride >= 24:
        buf[16:24] = _CHANNEL_CLIP_TAIL_16_24
    if stride >= 32:
        # FL Studio encodes untrimmed Audio Clip start/end offsets as (-1.0, -1.0)
        # (0xBF800000, 0xBF800000); verified against FL 25/26 NewStuff.flp and live FL64 render.
        struct.pack_into("<ff", buf, 24, -1.0, -1.0)
    if stride >= 56:
        struct.pack_into("<f", buf, 52, 1.0)
    if stride >= 72:
        struct.pack_into("<d", buf, 64, 1.0)

    struct.pack_into(
        "<IHHIHH",
        buf,
        0,
        position_ticks,
        _PATTERN_BASE,
        channel,
        length_ticks,
        max_tracks - track,
        0,  # ungrouped
    )
    return bytes(buf)


def _expand_placements(
    placements: list[dict[str, Any]],
    ppq: int,
    beats_per_bar: float,
) -> list[dict[str, int]]:
    if not math.isfinite(beats_per_bar) or beats_per_bar <= 0:
        raise ValueError("beats_per_bar must be positive and finite")
    ticks_per_bar = ppq * beats_per_bar
    expanded: list[dict[str, int]] = []
    for idx, item in enumerate(placements):
        if not isinstance(item, dict):
            raise ValueError(f"placement[{idx}] must be an object")
        pattern = item.get("pattern")
        channel = item.get("channel")
        track = item.get("track", 1)
        is_channel_clip = channel is not None and pattern is None
        if is_channel_clip:
            if isinstance(channel, bool) or not isinstance(channel, int):
                raise ValueError(f"placement[{idx}] requires integer 'channel' (0-based)")
        elif isinstance(pattern, bool) or not isinstance(pattern, int):
            raise ValueError(f"placement[{idx}] requires integer 'pattern' (1-based)")
        if isinstance(track, bool) or not isinstance(track, int):
            raise ValueError(f"placement[{idx}] requires integer 'track' (1-based)")

        if "position_ticks" in item:
            start_tick = int(item["position_ticks"])
        elif "start_bar" in item:
            start_bar = float(item["start_bar"])
            if not math.isfinite(start_bar) or start_bar < 1.0:
                raise ValueError(f"placement[{idx}].start_bar must be >= 1.0 (1-based)")
            start_tick = round((start_bar - 1.0) * ticks_per_bar)
        else:
            raise ValueError(f"placement[{idx}] requires 'start_bar' (1-based) or 'position_ticks'")

        if "length_ticks" in item:
            length_tick = int(item["length_ticks"])
        elif "length_bars" in item:
            length_bars = float(item["length_bars"])
            if not math.isfinite(length_bars) or length_bars <= 0:
                raise ValueError(f"placement[{idx}].length_bars must be > 0")
            length_tick = max(1, round(length_bars * ticks_per_bar))
        else:
            raise ValueError(f"placement[{idx}] requires 'length_bars' or 'length_ticks'")

        repeat = int(item.get("repeat", 1))
        if repeat < 1 or repeat > 512:
            raise ValueError(f"placement[{idx}].repeat must be 1–512")
        if "step_ticks" in item:
            step_tick = int(item["step_ticks"])
        elif "step_bars" in item:
            step_bars = float(item["step_bars"])
            if not math.isfinite(step_bars) or step_bars <= 0:
                raise ValueError(f"placement[{idx}].step_bars must be > 0")
            step_tick = max(1, round(step_bars * ticks_per_bar))
        else:
            step_tick = length_tick
        if step_tick <= 0:
            raise ValueError(f"placement[{idx}] step must be positive")

        for r in range(repeat):
            entry: dict[str, int] = {
                "track": track,
                "position_ticks": start_tick + r * step_tick,
                "length_ticks": length_tick,
            }
            if is_channel_clip:
                entry["channel"] = channel
            else:
                entry["pattern"] = pattern
            expanded.append(entry)
    return expanded


def _expand_markers(
    markers: list[dict[str, Any]] | None,
    ppq: int,
    beats_per_bar: float,
) -> list[dict[str, Any]]:
    if not markers:
        return []
    ticks_per_bar = ppq * beats_per_bar
    out: list[dict[str, Any]] = []
    for idx, item in enumerate(markers):
        if not isinstance(item, dict):
            raise ValueError(f"marker[{idx}] must be an object")
        name = str(item.get("name", "")).strip()
        if not name:
            raise ValueError(f"marker[{idx}] requires a non-empty 'name'")
        if "position_ticks" in item:
            pos = int(item["position_ticks"])
        elif "bar" in item:
            bar = float(item["bar"])
            if not math.isfinite(bar) or bar < 1.0:
                raise ValueError(f"marker[{idx}].bar must be >= 1.0 (1-based)")
            pos = round((bar - 1.0) * ticks_per_bar)
        else:
            raise ValueError(f"marker[{idx}] requires 'bar' (1-based) or 'position_ticks'")
        if pos < 0 or pos >= _MAX_MARKER_TICKS:
            raise ValueError(f"marker[{idx}] position_ticks out of range")
        row: dict[str, Any] = {"name": name, "position_ticks": pos}
        if item.get("numerator") is not None:
            num = int(item["numerator"])
            if not 1 <= num <= 32:
                raise ValueError(f"marker[{idx}].numerator must be 1–32")
            row["numerator"] = num
        if item.get("denominator") is not None:
            den = int(item["denominator"])
            if den not in (1, 2, 4, 8, 16, 32):
                raise ValueError(f"marker[{idx}].denominator must be a power of 2 (1..32)")
            row["denominator"] = den
        out.append(row)
    return out


def _build_marker_events(markers: list[dict[str, Any]], unicode: bool) -> bytes:
    chunks: list[bytes] = []
    for m in markers:
        raw_pos = _MARKER_BASE + m["position_ticks"] if ("numerator" in m or "denominator" in m) else m["position_ticks"]
        chunks.append(_encode_event(148, raw_pos))
        if "numerator" in m:
            chunks.append(_encode_event(33, m["numerator"]))
        if "denominator" in m:
            chunks.append(_encode_event(34, m["denominator"]))
        chunks.append(_encode_event(205, _encode_string(m["name"], unicode)))
    return b"".join(chunks)


def arrange_flp(
    source_path: str | Path,
    output_path: str | Path | None = None,
    *,
    placements: list[dict[str, Any]] | None = None,
    markers: list[dict[str, Any]] | None = None,
    track_names: dict[str | int, str] | None = None,
    arrangement_index: int = 0,
    beats_per_bar: float = 4.0,
    replace_clips: bool = False,
    overwrite: bool = False,
    dry_run: bool = True,
) -> dict[str, Any]:
    """Copy-on-write offline `.flp` arrangement patcher.

    Adds (or replaces) pattern clips, timeline markers, and optional playlist track names
    inside a saved `.flp` project without disturbing any other FL event. Never overwrites
    `source_path` in place.
    """
    src = Path(source_path).expanduser().resolve()
    if src.suffix.lower() != ".flp" or not src.is_file():
        return {"ok": False, "error": f"Source .flp file not found: {src}"}
    dst = (
        Path(output_path).expanduser().resolve()
        if output_path is not None
        else src.with_name(f"{src.stem}_arranged.flp")
    )
    if dst.suffix.lower() != ".flp":
        raise ValueError("output_path must end with .flp")
    if dst == src:
        raise ValueError("output_path must differ from source_path (copy-on-write safety)")
    if not dry_run and dst.exists() and not overwrite:
        raise FileExistsError(f"Output file already exists: {dst}. Pass overwrite=True or pick a new output_path.")

    size = src.stat().st_size
    if size > flp_parser._MAX_BYTES:
        return {"ok": False, "error": "FLP exceeds the 256 MiB limit"}
    data = src.read_bytes()
    before = flp_parser._inspect(data)
    ppq = before["ppq"]
    ver_str = before.get("fl_version") or ""
    version = tuple(int(v) for v in re.findall(r"\d+", ver_str)[:3])
    unicode = version >= (11, 5)
    max_tracks = 500 if version >= (12, 9, 1) else 199

    expanded_clips = _expand_placements(placements or [], ppq, beats_per_bar)
    expanded_markers = _expand_markers(markers, ppq, beats_per_bar)
    norm_track_names: dict[int, str] = {}
    for k, v in (track_names or {}).items():
        t_idx = int(k)
        if not 1 <= t_idx <= max_tracks:
            raise ValueError(f"track_names key {t_idx} must be 1–{max_tracks}")
        norm_track_names[t_idx] = str(v)

    if not expanded_clips and not expanded_markers and not norm_track_names and not replace_clips:
        raise ValueError("Provide at least one placement, marker, track_name, or replace_clips=True")

    events = list(flp_parser._iter_raw_events(memoryview(data)[22:]))
    has_arr_events = any(k == 99 for k, _, _ in events)
    cur_arr: int | None = None if has_arr_events else 0
    arr_found = not has_arr_events and arrangement_index == 0
    clips_patched = False
    markers_inserted = False
    used_stride: int | None = None
    used_template = False
    cur_track_idx: int | None = None
    renamed_tracks: set[int] = set()
    out_chunks: list[bytes] = []

    def _emit_new_clips(existing_raw: bytes) -> bytes:
        nonlocal used_stride, used_template
        stride, template = _detect_stride(existing_raw, version)
        used_stride = stride
        used_template = template is not None
        built = b"".join(
            _build_channel_clip(
                stride, max_tracks,
                channel=c["channel"], track=c["track"],
                position_ticks=c["position_ticks"], length_ticks=c["length_ticks"],
                ppq=ppq,
            )
            if "channel" in c and "pattern" not in c
            else _build_pattern_clip(
                stride, max_tracks, template=template,
                pattern=c["pattern"], track=c["track"],
                position_ticks=c["position_ticks"], length_ticks=c["length_ticks"],
            )
            for c in expanded_clips
        )
        combined = built if replace_clips else existing_raw + built
        return _encode_event(233, combined)

    marker_blob = _build_marker_events(expanded_markers, unicode) if expanded_markers else b""

    for idx, (key, payload, raw_ev) in enumerate(events):
        if key == 99:
            # Leaving the target arrangement: insert markers/clips if still pending.
            if cur_arr == arrangement_index:
                if not clips_patched and (expanded_clips or replace_clips):
                    out_chunks.append(_emit_new_clips(b""))
                    clips_patched = True
                if marker_blob and not markers_inserted:
                    out_chunks.append(marker_blob)
                    markers_inserted = True
            cur_arr = int.from_bytes(payload, "little")
            cur_track_idx = None
            if cur_arr == arrangement_index:
                arr_found = True
            out_chunks.append(bytes(raw_ev))
            continue

        if cur_arr == arrangement_index and key == 233:
            if not clips_patched and (expanded_clips or replace_clips):
                out_chunks.append(_emit_new_clips(bytes(payload)))
                clips_patched = True
            else:
                out_chunks.append(bytes(raw_ev))
            if marker_blob and not markers_inserted:
                out_chunks.append(marker_blob)
                markers_inserted = True
            continue

        if cur_arr == arrangement_index and key in (103, 204, 236):
            # Entering Mixer tracks: flush any pending arrangement clips/markers before Mixer section.
            if not clips_patched and (expanded_clips or replace_clips):
                out_chunks.append(_emit_new_clips(b""))
                clips_patched = True
            if marker_blob and not markers_inserted:
                out_chunks.append(marker_blob)
                markers_inserted = True
            cur_arr = None
            cur_track_idx = None

        if cur_arr == arrangement_index and key == 238 and len(payload) >= 4:
            cur_track_idx = struct.unpack_from("<I", payload)[0]
            out_chunks.append(bytes(raw_ev))
            if cur_track_idx in norm_track_names:
                # Look ahead to next track/arrangement/clip/mixer event (FL 26 places key 43 between 238 and 239).
                has_name_event = False
                for nxt_k, _, _ in events[idx + 1:]:
                    if nxt_k == 239:
                        has_name_event = True
                        break
                    if nxt_k in (238, 99, 233, 103, 236, 204):
                        break
                if not has_name_event:
                    out_chunks.append(_encode_event(239, _encode_string(norm_track_names[cur_track_idx], unicode)))
                    renamed_tracks.add(cur_track_idx)
            continue

        if cur_arr == arrangement_index and key == 239 and cur_track_idx in norm_track_names:
            out_chunks.append(_encode_event(239, _encode_string(norm_track_names[cur_track_idx], unicode)))
            renamed_tracks.add(cur_track_idx)
            continue

        out_chunks.append(bytes(raw_ev))

    if not arr_found:
        return {
            "ok": False,
            "error": f"Arrangement index {arrangement_index} not found in {src.name}",
            "available_arrangements": [a["index"] for a in before.get("arrangements", [])],
        }

    if cur_arr == arrangement_index:
        if not clips_patched and (expanded_clips or replace_clips):
            out_chunks.append(_emit_new_clips(b""))
            clips_patched = True
        if marker_blob and not markers_inserted:
            if not has_arr_events and not clips_patched:
                out_chunks.append(_encode_event(233, b""))
            out_chunks.append(marker_blob)
            markers_inserted = True

    new_body = b"".join(out_chunks)
    if len(new_body) > flp_parser._MAX_BYTES:
        raise ValueError("Patched FLP exceeds the 256 MiB limit")
    rebuilt = data[:18] + struct.pack("<I", len(new_body)) + new_body
    # Mandatory round-trip parse check before touching disk.
    verified = flp_parser._inspect(rebuilt)
    if verified.get("warnings"):
        raise ValueError(f"Round-trip verification warnings: {verified['warnings']}")
    arr_after = next((a for a in verified["arrangements"] if a["index"] == arrangement_index), None)
    arr_before = next((a for a in before["arrangements"] if a["index"] == arrangement_index), None)

    summary = {
        "ok": True,
        "dry_run": dry_run,
        "source_path": str(src),
        "output_path": str(dst),
        "fl_version": ver_str or None,
        "ppq": ppq,
        "beats_per_bar": beats_per_bar,
        "arrangement_index": arrangement_index,
        "clip_stride_bytes": used_stride,
        "cloned_existing_clip_template": used_template,
        "replace_clips": replace_clips,
        "clips_before": len(arr_before["clips"]) if arr_before else 0,
        "clips_added": len(expanded_clips),
        "clips_after": len(arr_after["clips"]) if arr_after else 0,
        "markers_added": len(expanded_markers),
        "markers_after": len(arr_after["markers"]) if arr_after else 0,
        "tracks_renamed": sorted(renamed_tracks),
        "bytes_before": len(data),
        "bytes_after": len(rebuilt),
        "warnings": verified.get("warnings", []),
    }
    if expanded_clips and not used_template:
        summary["note"] = (
            "No existing pattern clip was present in this arrangement to clone as a template, so "
            "default FL Playlist item bytes were synthesized. Open and save once in FL Studio to inspect."
        )
    unmatched_names = sorted(set(norm_track_names) - renamed_tracks)
    if unmatched_names:
        summary["tracks_not_found"] = unmatched_names
    if dry_run:
        summary["planned_clips"] = expanded_clips[:64]
        if len(expanded_clips) > 64:
            summary["planned_clips_truncated"] = len(expanded_clips) - 64
        summary["planned_markers"] = expanded_markers
        return summary

    _atomic_write(dst, rebuilt)
    return summary


# ---------------------------------------------------------------------------
# Surgical edits of existing projects (clips, sections, pattern notes)
# ---------------------------------------------------------------------------

# Events that close a pattern's run of events, exactly as `flp_parser._inspect` reads them.
_PATTERN_CONTEXT_END = (64, 99, 233, 236)
# Structural events that terminate an `ev 148` arrangement marker group (so intervening
# marker-detail events like ev 33, 34, 45, 46, 101, 149, 168, 172/extended, 205 stay grouped).
_MARKER_GROUP_BOUNDARY = frozenset({148, 99, 233, 238, 239, 242, 100, 103, 204, 236, 64, 65})
_CLIP_UID_OFFSET = 32
_BIG = 1 << 62

SURGICAL_OPS: tuple[str, ...] = (
    "move_clips", "delete_clips", "duplicate_section", "replace_pattern_notes", "transpose_pattern",
)


def _version_of(info: dict[str, Any]) -> tuple[int, ...]:
    return tuple(int(v) for v in re.findall(r"\d+", info.get("fl_version") or "")[:3])


def _rebuild(data: bytes, body: bytes) -> bytes:
    if len(body) > flp_parser._MAX_BYTES:
        raise ValueError("Patched FLP exceeds the 256 MiB limit")
    return data[:18] + struct.pack("<I", len(body)) + body


def _verify(rebuilt: bytes) -> dict[str, Any]:
    info = flp_parser._inspect(rebuilt)
    if info.get("warnings"):
        raise ValueError(f"Round-trip verification warnings: {info['warnings']}")
    return info


def _atomic_write(dst: Path, payload: bytes) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(dir=str(dst.parent), prefix=".flmcp-flp-", suffix=".tmp")
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "wb") as tmp:
            tmp.write(payload)
        os.replace(tmp_path, dst)
    finally:
        tmp_path.unlink(missing_ok=True)


# -- parameter validation (shared with flp_transaction's queue-time checks) --

def _int_param(op: str, name: str, value: Any, lo: int, hi: int) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or not lo <= value <= hi:
        raise ValueError(f"{op}: '{name}' must be an integer {lo}..{hi}, got {value!r}")
    return int(value)


def _number_param(op: str, name: str, value: Any, *, minimum: float | None = None) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        raise ValueError(f"{op}: '{name}' must be a finite number, got {value!r}")
    if minimum is not None and value < minimum:
        raise ValueError(f"{op}: '{name}' must be >= {minimum:g}, got {value!r}")
    return float(value)


def _int_set_param(op: str, name: str, value: Any, lo: int, hi: int) -> list[int]:
    items = value if isinstance(value, (list, tuple)) else [value]
    if not items:
        raise ValueError(f"{op}: '{name}' must be an integer or a non-empty list of integers")
    return sorted({_int_param(op, name, v, lo, hi) for v in items})


_CLIP_FILTER_KEYS = ("pattern", "channel", "track", "start_bar_min", "start_bar_max", "clip_indices")


def _clip_filters(op: str, params: dict[str, Any]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    if params.get("pattern") is not None:
        out["pattern"] = _int_set_param(op, "pattern", params["pattern"], 1, 999)
    if params.get("channel") is not None:
        out["channel"] = _int_set_param(op, "channel", params["channel"], 0, _PATTERN_BASE - 1)
    if params.get("track") is not None:
        out["track"] = _int_set_param(op, "track", params["track"], 1, 500)
    if params.get("clip_indices") is not None:
        out["clip_indices"] = _int_set_param(op, "clip_indices", params["clip_indices"], 0, _BIG)
    for key in ("start_bar_min", "start_bar_max"):
        if params.get(key) is not None:
            out[key] = _number_param(op, key, params[key], minimum=1.0)
    if "start_bar_min" in out and "start_bar_max" in out and out["start_bar_min"] > out["start_bar_max"]:
        raise ValueError(f"{op}: 'start_bar_min' must be <= 'start_bar_max'")
    if not out:
        raise ValueError(
            f"{op}: give at least one filter ({', '.join(_CLIP_FILTER_KEYS)}); start_bar_min=1 selects every clip"
        )
    return out


def _arrangement_param(op: str, params: dict[str, Any]) -> int:
    return _int_param(op, "arrangement_index", params.get("arrangement_index", 0), 0, 0xFFFF)


def _norm_move(params: dict[str, Any]) -> dict[str, Any]:
    op = "move_clips"
    out = {"arrangement_index": _arrangement_param(op, params), **_clip_filters(op, params)}
    delta_bars = _number_param(op, "delta_bars", params.get("delta_bars", 0.0))
    target = params.get("target_track")
    delta_tracks = params.get("delta_tracks", 0)
    if target is not None and delta_tracks:
        raise ValueError(f"{op}: give 'target_track' or 'delta_tracks', not both")
    if target is not None:
        out["target_track"] = _int_param(op, "target_track", target, 1, 500)
    out["delta_tracks"] = _int_param(op, "delta_tracks", delta_tracks, -499, 499)
    out["delta_bars"] = delta_bars
    if not delta_bars and target is None and not out["delta_tracks"]:
        raise ValueError(f"{op}: nothing to do; give a non-zero 'delta_bars', 'target_track' or 'delta_tracks'")
    return out


def _norm_delete(params: dict[str, Any]) -> dict[str, Any]:
    op = "delete_clips"
    return {"arrangement_index": _arrangement_param(op, params), **_clip_filters(op, params)}


def _norm_duplicate(params: dict[str, Any]) -> dict[str, Any]:
    op = "duplicate_section"
    for key in ("start_bar", "end_bar", "dest_bar"):
        if params.get(key) is None:
            raise ValueError(f"{op}: '{key}' (1-based bar) is required")
    start = _number_param(op, "start_bar", params["start_bar"], minimum=1.0)
    end = _number_param(op, "end_bar", params["end_bar"], minimum=1.0)
    dest = _number_param(op, "dest_bar", params["dest_bar"], minimum=1.0)
    if end <= start:
        raise ValueError(f"{op}: 'end_bar' must be greater than 'start_bar' (the section is [start_bar, end_bar))")
    repeats = _int_param(op, "repeats", params.get("repeats", 1), 1, 256)
    if dest < end and dest + (end - start) * repeats > start:
        raise ValueError(f"{op}: the destination [{dest:g}, {dest + (end - start) * repeats:g}) overlaps "
                         f"the source section [{start:g}, {end:g})")
    include_markers = params.get("include_markers", True)
    if not isinstance(include_markers, bool):
        raise ValueError(f"{op}: 'include_markers' must be true or false")
    out = {"arrangement_index": _arrangement_param(op, params), "start_bar": start, "end_bar": end,
           "dest_bar": dest, "repeats": repeats, "include_markers": include_markers}
    if params.get("track") is not None:
        out["track"] = _int_set_param(op, "track", params["track"], 1, 500)
    return out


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
        from . import flp_builder  # lazy: flp_builder imports this module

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


_EDIT_PARAMS: dict[str, tuple[tuple[str, ...], Any]] = {
    "move_clips": (("arrangement_index", *_CLIP_FILTER_KEYS, "delta_bars", "target_track", "delta_tracks"),
                   _norm_move),
    "delete_clips": (("arrangement_index", *_CLIP_FILTER_KEYS), _norm_delete),
    "duplicate_section": (("arrangement_index", "start_bar", "end_bar", "dest_bar", "repeats",
                           "include_markers", "track"), _norm_duplicate),
    "replace_pattern_notes": (("pattern", "notes", "name"), _norm_replace_notes),
    "transpose_pattern": (("pattern", "semitones", "channel"), _norm_transpose),
}


def edit_param_names(op: str) -> tuple[str, ...]:
    """The parameters a surgical edit `op` accepts."""
    if op not in _EDIT_PARAMS:
        raise ValueError(f"Unknown surgical edit {op!r}. Supported: {', '.join(SURGICAL_OPS)}")
    return _EDIT_PARAMS[op][0]


def validate_edit_params(op: str, params: dict[str, Any]) -> dict[str, Any]:
    """Check a surgical edit's parameters and return them normalized (JSON types only)."""
    allowed = edit_param_names(op)
    unknown = sorted(set(params) - set(allowed))
    if unknown:
        raise ValueError(f"{op}: unexpected field(s) {unknown}; allowed: {list(allowed)}")
    return _EDIT_PARAMS[op][1]({k: v for k, v in params.items() if v is not None})


# -- pattern-level byte edits --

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
        raise ValueError(f"Pattern {pattern} not found; existing patterns: "
                         f"{sorted(p['index'] for p in info['patterns'])}")
    return found


def _replace_notes_bytes(data: bytes, params: dict[str, Any], beats_per_bar: float) -> tuple[bytes, dict[str, Any]]:
    before = flp_parser._inspect(data)
    unicode = _version_of(before) >= (11, 5)
    pattern = params["pattern"]
    pat_before = _find_pattern(before, pattern)
    payload = None
    if "notes" in params:
        from . import flp_builder  # lazy: flp_builder imports this module

        payload = flp_builder.encode_note_records(
            params["notes"], ppq=int(before["ppq"]), beats_per_bar=beats_per_bar, where=f"Pattern {pattern}",
        )
    body = _replace_pattern_body(bytes(data[22:]), pattern=pattern, note_payload=payload,
                                 name=params.get("name"), unicode=unicode)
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
    if [p for p in before["patterns"] if p["index"] != pattern] != \
            [p for p in after["patterns"] if p["index"] != pattern]:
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


# -- arrangement-level byte edits --

def _clip_view(rec: bytes, max_tracks: int) -> dict[str, int]:
    pos, _base, item, length, rev = struct.unpack_from("<IHHIH", rec)
    view = {"position_ticks": pos, "length_ticks": length, "track": max_tracks - rev}
    if item > _PATTERN_BASE:
        view["pattern"] = item - _PATTERN_BASE
    else:
        view["channel"] = item
    return view


def _clip_matches(index: int, rec: bytes, filters: dict[str, Any], *, max_tracks: int, ticks_per_bar: float) -> bool:
    clip = _clip_view(rec, max_tracks)
    if "clip_indices" in filters and index not in filters["clip_indices"]:
        return False
    if "pattern" in filters and clip.get("pattern") not in filters["pattern"]:
        return False
    if "channel" in filters and clip.get("channel") not in filters["channel"]:
        return False
    if "track" in filters and clip["track"] not in filters["track"]:
        return False
    if "start_bar_min" in filters and clip["position_ticks"] < round((filters["start_bar_min"] - 1) * ticks_per_bar):
        return False
    if "start_bar_max" in filters and clip["position_ticks"] > round((filters["start_bar_max"] - 1) * ticks_per_bar):
        return False
    return True


def _edit_arrangement(
    data: bytes,
    *,
    arrangement_index: int,
    clip_fn: Any,
    marker_fn: Any = None,
) -> tuple[bytes, dict[str, Any], dict[str, Any]]:
    """Rewrite one arrangement's clip records (and optionally add markers), keeping all else verbatim.

    `clip_fn(records, ctx)` returns the new list of raw clip records; `marker_fn(groups, ctx)`
    gets each arrangement marker as its list of raw events and returns bytes to insert
    after the last one. Returns `(rebuilt, before, after)`.
    """
    before = flp_parser._inspect(data)
    version = _version_of(before)
    max_tracks = 500 if version >= (12, 9, 1) else 199
    events = list(flp_parser._iter_raw_events(memoryview(data)[22:]))
    has_arr = any(k == 99 for k, _, _ in events)
    cur_arr: int | None = None if has_arr else 0
    found = not has_arr and arrangement_index == 0
    in_pattern = False
    clip_events: list[int] = []
    groups: list[tuple[int, int]] = []  # [start, end) event indices of each arrangement marker
    group_open = False
    for i, (key, payload, _raw) in enumerate(events):
        if group_open:
            if key not in _MARKER_GROUP_BOUNDARY:
                groups[-1] = (groups[-1][0], i + 1)
                continue
            group_open = False
        if key == 99:
            cur_arr = int.from_bytes(payload, "little")
            found = found or cur_arr == arrangement_index
            in_pattern = False
            continue
        if key == 65:
            in_pattern = True
        elif key in _PATTERN_CONTEXT_END:
            in_pattern = False
        if cur_arr == arrangement_index and key in (103, 204, 236):
            cur_arr = None
        if cur_arr != arrangement_index:
            continue
        if key == 233:
            clip_events.append(i)
        elif key == 148 and not in_pattern:
            groups.append((i, i + 1))
            group_open = True
    if not found:
        raise ValueError(f"Arrangement {arrangement_index} not found; available: "
                         f"{[a['index'] for a in before.get('arrangements', [])]}")
    stride: int | None = None
    records: list[bytes] = []
    for i in clip_events:
        raw = bytes(events[i][1])
        if not raw:
            continue
        this_stride, _template = _detect_stride(raw, version)
        if stride is not None and this_stride != stride:
            raise ValueError("Playlist clip records of one arrangement use two layouts; refusing to edit")
        stride = this_stride
        records.extend(raw[pos:pos + this_stride] for pos in range(0, len(raw), this_stride))
    ctx = {"version": version, "max_tracks": max_tracks, "stride": stride, "ppq": before["ppq"]}
    new_records = clip_fn(records, ctx)
    marker_blob = b""
    if marker_fn is not None and groups:
        marker_blob = marker_fn([[bytes(events[j][2]) for j in range(a, b)] for a, b in groups], ctx)
    if new_records and not clip_events:
        raise ValueError(f"Arrangement {arrangement_index} has no Playlist clip event to write to")
    insert_after = groups[-1][1] - 1 if groups else (clip_events[0] if clip_events else None)
    skip = set(clip_events[1:])
    out = bytearray()
    for i, (_key, _payload, raw) in enumerate(events):
        if clip_events and i == clip_events[0]:
            out += _encode_event(233, b"".join(new_records))
        elif i not in skip:  # later clip events of the arrangement merge into the first
            out += raw
        if marker_blob and i == insert_after:
            out += marker_blob
    rebuilt = _rebuild(data, bytes(out))
    after = _verify(rebuilt)
    want = flp_parser._clips(b"".join(new_records), version, _BIG) if new_records else []
    if _arr_clips(after, arrangement_index) != want:
        raise ValueError("Round-trip verification: the arrangement's clips don't match what was written")
    return rebuilt, before, after


def _ticks_per_bar(ctx: dict[str, Any], beats_per_bar: float) -> float:
    if isinstance(beats_per_bar, bool) or not math.isfinite(beats_per_bar) or beats_per_bar <= 0:
        raise ValueError("beats_per_bar must be finite and > 0")
    return ctx["ppq"] * float(beats_per_bar)


def _arr_clips(info: dict[str, Any], index: int) -> list[dict[str, Any]]:
    arr = next((a for a in info["arrangements"] if a["index"] == index), None)
    return arr["clips"] if arr else []


def _arr_markers(info: dict[str, Any], index: int) -> list[dict[str, Any]]:
    arr = next((a for a in info["arrangements"] if a["index"] == index), None)
    return arr["markers"] if arr else []


def _filter_sets(params: dict[str, Any]) -> dict[str, Any]:
    return {k: (set(v) if isinstance(v, list) else v) for k, v in params.items() if k in _CLIP_FILTER_KEYS}


def _move_clips_bytes(data: bytes, params: dict[str, Any], beats_per_bar: float) -> tuple[bytes, dict[str, Any]]:
    filters = _filter_sets(params)
    moved: list[dict[str, Any]] = []

    def clip_fn(records: list[bytes], ctx: dict[str, Any]) -> list[bytes]:
        tpb = _ticks_per_bar(ctx, beats_per_bar)
        delta_ticks = round(params["delta_bars"] * tpb)
        out = []
        for i, rec in enumerate(records):
            if not _clip_matches(i, rec, filters, max_tracks=ctx["max_tracks"], ticks_per_bar=tpb):
                out.append(rec)
                continue
            clip = _clip_view(rec, ctx["max_tracks"])
            new_pos = clip["position_ticks"] + delta_ticks
            if new_pos < 0 or new_pos > 0xFFFFFFFF:
                raise ValueError(f"move_clips: clip {i} would land before bar 1 (or past the 32-bit tick range)")
            new_track = params.get("target_track") or clip["track"] + params.get("delta_tracks", 0)
            if not 1 <= new_track <= ctx["max_tracks"]:
                raise ValueError(f"move_clips: clip {i} would land on track {new_track} (1..{ctx['max_tracks']})")
            buf = bytearray(rec)
            struct.pack_into("<I", buf, 0, new_pos)
            struct.pack_into("<H", buf, 12, ctx["max_tracks"] - new_track)
            out.append(bytes(buf))
            moved.append({"clip_index": i, "track_before": clip["track"], "track_after": new_track,
                          "position_ticks_before": clip["position_ticks"], "position_ticks_after": new_pos})
        if not moved:
            raise ValueError("move_clips: no clip matched the filters")
        return out

    index = params["arrangement_index"]
    rebuilt, before, after = _edit_arrangement(data, arrangement_index=index, clip_fn=clip_fn)
    left, right = _arr_clips(before, index), _arr_clips(after, index)
    moved_idx = {m["clip_index"] for m in moved}
    if [c for i, c in enumerate(left) if i not in moved_idx] != [c for i, c in enumerate(right) if i not in moved_idx]:
        raise ValueError("Round-trip verification: a clip outside the filter changed")
    return rebuilt, {"op": "move_clips", "arrangement_index": index, "clips_moved": len(moved), "moves": moved[:64]}


def _delete_clips_bytes(data: bytes, params: dict[str, Any], beats_per_bar: float) -> tuple[bytes, dict[str, Any]]:
    filters = _filter_sets(params)
    deleted: list[int] = []

    def clip_fn(records: list[bytes], ctx: dict[str, Any]) -> list[bytes]:
        tpb = _ticks_per_bar(ctx, beats_per_bar)
        out = []
        for i, rec in enumerate(records):
            if _clip_matches(i, rec, filters, max_tracks=ctx["max_tracks"], ticks_per_bar=tpb):
                deleted.append(i)
            else:
                out.append(rec)
        if not deleted:
            raise ValueError("delete_clips: no clip matched the filters")
        return out

    index = params["arrangement_index"]
    rebuilt, before, after = _edit_arrangement(data, arrangement_index=index, clip_fn=clip_fn)
    left = _arr_clips(before, index)
    gone = set(deleted)
    if [c for i, c in enumerate(left) if i not in gone] != _arr_clips(after, index):
        raise ValueError("Round-trip verification: a clip outside the filter changed")
    return rebuilt, {"op": "delete_clips", "arrangement_index": index, "clips_deleted": len(deleted),
                     "deleted_clips": [left[i] for i in deleted[:64]]}


def _duplicate_bytes(data: bytes, params: dict[str, Any], beats_per_bar: float) -> tuple[bytes, dict[str, Any]]:
    tracks = set(params.get("track") or ())
    stats = {"clips_copied": 0, "markers_copied": 0, "markers_skipped_overlap": 0}

    def offsets(ctx: dict[str, Any]) -> tuple[int, int, list[int]]:
        tpb = _ticks_per_bar(ctx, beats_per_bar)
        start = round((params["start_bar"] - 1) * tpb)
        end = round((params["end_bar"] - 1) * tpb)
        dest = round((params["dest_bar"] - 1) * tpb)
        if end <= start:
            raise ValueError("duplicate_section: the section is shorter than one tick")
        return start, end, [dest - start + r * (end - start) for r in range(params["repeats"])]

    def clip_fn(records: list[bytes], ctx: dict[str, Any]) -> list[bytes]:
        start, end, shifts = offsets(ctx)
        copies = []
        for shift in shifts:
            for rec in records:
                clip = _clip_view(rec, ctx["max_tracks"])
                if not start <= clip["position_ticks"] < end or (tracks and clip["track"] not in tracks):
                    continue
                new_pos = clip["position_ticks"] + shift
                if new_pos > 0xFFFFFFFF:
                    raise ValueError("duplicate_section: a copy lands past the 32-bit tick range")
                buf = bytearray(rec)  # pattern, audio and automation clips keep every other field
                struct.pack_into("<I", buf, 0, new_pos)
                if len(buf) >= _CLIP_UID_OFFSET + 4:
                    struct.pack_into("<I", buf, _CLIP_UID_OFFSET, 0)  # don't clone the clip's unique id
                copies.append(bytes(buf))
        stats["clips_copied"] = len(copies)
        return records + copies

    def marker_fn(groups: list[list[bytes]], ctx: dict[str, Any]) -> bytes:
        start, end, shifts = offsets(ctx)
        occupied_ticks = {
            int.from_bytes(group[0][1:5], "little") & 0x00FFFFFF
            for group in groups
        }
        blob = bytearray()
        for shift in shifts:
            for group in groups:
                value = int.from_bytes(group[0][1:5], "little")
                pos = value & 0x00FFFFFF
                if not start <= pos < end:
                    continue
                new_pos = pos + shift
                if new_pos >= _MAX_MARKER_TICKS:
                    raise ValueError("duplicate_section: a copied marker lands past FL's marker range")
                if new_pos in occupied_ticks:
                    stats["markers_skipped_overlap"] += 1
                    continue
                occupied_ticks.add(new_pos)
                blob += _encode_event(148, (value & 0xFF000000) | new_pos)  # keep the action flags
                for raw in group[1:]:
                    blob += raw
                stats["markers_copied"] += 1
        return bytes(blob)

    index = params["arrangement_index"]
    rebuilt, before, after = _edit_arrangement(
        data, arrangement_index=index, clip_fn=clip_fn,
        marker_fn=marker_fn if params.get("include_markers", True) else None,
    )
    if not stats["clips_copied"] and not stats["markers_copied"]:
        if stats["markers_skipped_overlap"]:
            raise ValueError("duplicate_section: no clips to copy and all destination markers overlap existing markers")
        raise ValueError("duplicate_section: the section holds no clips or markers to copy")
    left = _arr_clips(before, index)
    if _arr_clips(after, index)[:len(left)] != left:
        raise ValueError("Round-trip verification: an existing clip changed")
    left_markers = _arr_markers(before, index)
    after_markers = _arr_markers(after, index)
    if after_markers[:len(left_markers)] != left_markers:
        raise ValueError("Round-trip verification: an existing marker changed")
    if len(after_markers) != len(left_markers) + stats["markers_copied"]:
        raise ValueError("Round-trip verification: marker count does not match copied markers")
    return rebuilt, {"op": "duplicate_section", "arrangement_index": index, "start_bar": params["start_bar"],
                     "end_bar": params["end_bar"], "dest_bar": params["dest_bar"], "repeats": params["repeats"],
                     **stats}


_EDIT_APPLY = {
    "move_clips": _move_clips_bytes,
    "delete_clips": _delete_clips_bytes,
    "duplicate_section": _duplicate_bytes,
    "replace_pattern_notes": _replace_notes_bytes,
    "transpose_pattern": _transpose_bytes,
}


def apply_edit(
    data: bytes,
    op: str,
    params: dict[str, Any],
    *,
    beats_per_bar: float = 4.0,
) -> tuple[bytes, dict[str, Any]]:
    """Apply one surgical edit (`SURGICAL_OPS`) to FLP bytes in memory: `(new bytes, summary)`.

    The result is re-parsed and checked before it is returned, and every event the edit
    doesn't target is copied byte for byte. Raises ValueError on bad parameters or when
    the edit matches nothing.
    """
    clean = validate_edit_params(op, params)
    if len(data) > flp_parser._MAX_BYTES:
        raise ValueError("FLP exceeds the 256 MiB limit")
    return _EDIT_APPLY[op](bytes(data), clean, beats_per_bar)


def _edit_file(
    op: str,
    source_path: str | Path,
    output_path: str | Path | None,
    params: dict[str, Any],
    *,
    beats_per_bar: float,
    overwrite: bool,
    dry_run: bool,
) -> dict[str, Any]:
    src = Path(source_path).expanduser().resolve()
    if src.suffix.lower() != ".flp" or not src.is_file():
        return {"ok": False, "error": f"Source .flp file not found: {src}"}
    dst = (Path(output_path).expanduser().resolve() if output_path is not None
           else src.with_name(f"{src.stem}_edited.flp"))
    if dst.suffix.lower() != ".flp":
        raise ValueError("output_path must end with .flp")
    if dst == src:
        raise ValueError("output_path must differ from source_path (copy-on-write safety)")
    if not dry_run and dst.exists() and not overwrite:
        raise FileExistsError(f"Output file already exists: {dst}. Pass overwrite=True or pick a new output_path.")
    if src.stat().st_size > flp_parser._MAX_BYTES:
        return {"ok": False, "error": "FLP exceeds the 256 MiB limit"}
    data = src.read_bytes()
    rebuilt, summary = apply_edit(data, op, params, beats_per_bar=beats_per_bar)
    result = {"ok": True, "dry_run": dry_run, "source_path": str(src), "output_path": str(dst),
              "beats_per_bar": beats_per_bar, "bytes_before": len(data), "bytes_after": len(rebuilt), **summary}
    if not dry_run:
        _atomic_write(dst, rebuilt)
    return result


def move_clips(
    source_path: str | Path,
    output_path: str | Path | None = None,
    *,
    arrangement_index: int = 0,
    pattern: int | list[int] | None = None,
    channel: int | list[int] | None = None,
    track: int | list[int] | None = None,
    start_bar_min: float | None = None,
    start_bar_max: float | None = None,
    clip_indices: list[int] | None = None,
    delta_bars: float = 0.0,
    target_track: int | None = None,
    delta_tracks: int = 0,
    beats_per_bar: float = 4.0,
    overwrite: bool = False,
    dry_run: bool = True,
) -> dict[str, Any]:
    """Move matching Playlist clips by `delta_bars` and/or to another track, copy-on-write.

    Filters (combined with AND, at least one required): `pattern` (1-based), `channel`
    (0-based; audio and automation clips), `track` (1-based), a clip start between
    `start_bar_min` and `start_bar_max` (1-based bars, both inclusive) and `clip_indices`
    (0-based, in the order `inspect_flp` lists the arrangement's clips). Only each moved
    clip's position and track change; every other byte of every record stays.
    """
    params = {"arrangement_index": arrangement_index, "pattern": pattern, "channel": channel, "track": track,
              "start_bar_min": start_bar_min, "start_bar_max": start_bar_max, "clip_indices": clip_indices,
              "delta_bars": delta_bars, "target_track": target_track, "delta_tracks": delta_tracks}
    return _edit_file("move_clips", source_path, output_path, params, beats_per_bar=beats_per_bar,
                      overwrite=overwrite, dry_run=dry_run)


def delete_clips(
    source_path: str | Path,
    output_path: str | Path | None = None,
    *,
    arrangement_index: int = 0,
    pattern: int | list[int] | None = None,
    channel: int | list[int] | None = None,
    track: int | list[int] | None = None,
    start_bar_min: float | None = None,
    start_bar_max: float | None = None,
    clip_indices: list[int] | None = None,
    beats_per_bar: float = 4.0,
    overwrite: bool = False,
    dry_run: bool = True,
) -> dict[str, Any]:
    """Delete matching Playlist clips (the filters of `move_clips`), copy-on-write."""
    params = {"arrangement_index": arrangement_index, "pattern": pattern, "channel": channel, "track": track,
              "start_bar_min": start_bar_min, "start_bar_max": start_bar_max, "clip_indices": clip_indices}
    return _edit_file("delete_clips", source_path, output_path, params, beats_per_bar=beats_per_bar,
                      overwrite=overwrite, dry_run=dry_run)


def duplicate_section(
    source_path: str | Path,
    output_path: str | Path | None = None,
    *,
    start_bar: float,
    end_bar: float,
    dest_bar: float,
    repeats: int = 1,
    include_markers: bool = True,
    track: int | list[int] | None = None,
    arrangement_index: int = 0,
    beats_per_bar: float = 4.0,
    overwrite: bool = False,
    dry_run: bool = True,
) -> dict[str, Any]:
    """Copy every clip that starts in `[start_bar, end_bar)` (1-based bars) to `dest_bar`, `repeats` times.

    Pattern, audio and automation clips are copied record for record (only the position
    and the clip's unique id change), and with `include_markers` so are the section's
    markers. `track` limits the copy to some Playlist tracks. The destination may not
    overlap the source.
    """
    params = {"arrangement_index": arrangement_index, "start_bar": start_bar, "end_bar": end_bar,
              "dest_bar": dest_bar, "repeats": repeats, "include_markers": include_markers, "track": track}
    return _edit_file("duplicate_section", source_path, output_path, params, beats_per_bar=beats_per_bar,
                      overwrite=overwrite, dry_run=dry_run)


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
    return _edit_file("replace_pattern_notes", source_path, output_path, params, beats_per_bar=beats_per_bar,
                      overwrite=overwrite, dry_run=dry_run)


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
    return _edit_file("transpose_pattern", source_path, output_path, params, beats_per_bar=4.0,
                      overwrite=overwrite, dry_run=dry_run)


# ---------------------------------------------------------------------------
# Offline `.flp` asset audit & version diff
# ---------------------------------------------------------------------------

def _resolve_asset_path(raw: str, project_dir: Path, extra_dirs: list[Path]) -> Path | None:
    text = raw.strip()
    if not text:
        return None
    install = paths.fl_install_dir()
    udd = paths.user_data_dir()
    replacements = {
        "%FLStudioFactoryData%": str(install) if install else "",
        "%FLStudioData%": str(install / "Data") if install else "",
        "%FLStudioUserData%": str(udd),
        "%Data%": str(install / "Data" / "Patches") if install else "",
        "%UserData%": str(udd),
    }
    def _to_path(raw_path: str) -> Path:
        norm = raw_path.replace("\\", "/") if os.sep != "\\" else raw_path
        return Path(os.path.expandvars(norm)).expanduser()

    expanded = text
    for token, target in replacements.items():
        if token.casefold() in expanded.casefold() and target:
            expanded = re.sub(re.escape(token), lambda _: target, expanded, flags=re.IGNORECASE)
    cand = _to_path(expanded)
    if cand.is_file():
        return cand.resolve()
    if "%flstudiofactorydata%" in text.casefold() and install:
        alt_f = re.sub(
            re.escape("%FLStudioFactoryData%"),
            lambda _: str(install / "Data" / "Patches"),
            text,
            flags=re.IGNORECASE,
        )
        alt_fp = _to_path(alt_f)
        if alt_fp.is_file():
            return alt_fp.resolve()
    if "%flstudiouserdata%" in text.casefold():
        alt = re.sub(re.escape("%FLStudioUserData%"), lambda _: str(udd / "FL Studio"), text, flags=re.IGNORECASE)
        alt_p = _to_path(alt)
        if alt_p.is_file():
            return alt_p.resolve()
    if not cand.is_absolute():
        rel = project_dir / cand
        if rel.is_file():
            return rel.resolve()
    # Search optional user folders and sibling folder by filename.
    filename = Path(expanded.replace("\\", "/")).name
    if filename:
        search_roots = [project_dir, *extra_dirs]
        if install:
            search_roots.append(install / "Data" / "Patches")
        for root in search_roots:
            direct = root / filename
            if direct.is_file():
                return direct.resolve()
    return None


def audit_flp(path: str | Path, search_dirs: list[str] | None = None) -> dict[str, Any]:
    """Audit a saved `.flp` for missing samples/plugins, unrouted channels, and unused patterns."""
    info = flp_parser.inspect_flp(path)
    if not info.get("ok"):
        return info
    proj_path = Path(path).expanduser().resolve()
    proj_dir = proj_path.parent
    extra = [Path(d).expanduser().resolve() for d in (search_dirs or []) if Path(d).expanduser().is_dir()]

    found_samples: list[dict[str, Any]] = []
    missing_samples: list[dict[str, Any]] = []
    found_plugins: list[dict[str, Any]] = []
    missing_plugins: list[dict[str, Any]] = []
    unrouted_channels: list[dict[str, Any]] = []

    for ch in info.get("channels", []):
        sample = ch.get("sample_path")
        if sample:
            resolved = _resolve_asset_path(sample, proj_dir, extra)
            row = {"channel": ch["index"], "name": ch.get("name"), "stored_path": sample}
            if resolved:
                found_samples.append({**row, "resolved_path": str(resolved)})
            else:
                missing_samples.append(row)
        plug_path = ch.get("plugin_path")
        if plug_path:
            resolved = _resolve_asset_path(plug_path, proj_dir, extra)
            row = {"channel": ch["index"], "name": ch.get("name"), "stored_path": plug_path}
            if resolved:
                found_plugins.append({**row, "resolved_path": str(resolved)})
            else:
                missing_plugins.append(row)
        if ch.get("mixer_track") in (None, 0):
            unrouted_channels.append({"channel": ch["index"], "name": ch.get("name"), "mixer_track": ch.get("mixer_track")})

    placed_patterns = {
        clip["pattern"]
        for arr in info.get("arrangements", [])
        for clip in arr.get("clips", [])
        if clip.get("kind") == "pattern" and isinstance(clip.get("pattern"), int)
    }
    unused_patterns = [
        {"index": p["index"], "name": p.get("name")}
        for p in info.get("patterns", [])
        if p["index"] not in placed_patterns
    ]

    return {
        "ok": True,
        "path": str(proj_path),
        "fl_version": info.get("fl_version"),
        "tempo": info.get("tempo"),
        "ppq": info.get("ppq"),
        "counts": {
            "channels": len(info.get("channels", [])),
            "patterns": len(info.get("patterns", [])),
            "mixer_tracks": len(info.get("mixer_tracks", [])),
            "arrangements": len(info.get("arrangements", [])),
            "found_samples": len(found_samples),
            "missing_samples": len(missing_samples),
            "found_plugins": len(found_plugins),
            "missing_plugins": len(missing_plugins),
            "unrouted_channels": len(unrouted_channels),
            "unused_patterns": len(unused_patterns),
        },
        "missing_samples": missing_samples,
        "found_samples": found_samples,
        "missing_plugins": missing_plugins,
        "found_plugins": found_plugins,
        "unrouted_channels": unrouted_channels,
        "unused_patterns": unused_patterns,
        "warnings": info.get("warnings", []),
    }


_DIFF_LIST_CAP = 100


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


def _scan_project(data: bytes) -> dict[str, Any]:
    """One pass over the raw events for what `flp_parser._inspect` doesn't decode."""
    version: tuple[int, ...] = ()
    time_sig: dict[str, int | None] = {"numerator": None, "denominator": None}
    patterns: dict[int, bytearray] = {}
    cur_pattern: int | None = None
    mixer: list[list[dict[str, Any]]] = []
    in_mixer = False
    slot: dict[str, Any] | None = None
    ev225 = hashlib.sha256()
    has_ev225 = False
    events: Counter = Counter()
    def _flush_slot(explicit_index: int | None = None) -> None:
        nonlocal slot
        if slot is None or not mixer:
            slot = None
            return
        if slot["plugin"] or slot["state"]:
            track = len(mixer) - 1
            if explicit_index is not None:
                slot_idx = flp_parser._mixer_slot_index(explicit_index, track, slot["header"])
            elif len(slot["header"]) >= 8:
                hdr_track, hdr_slot = struct.unpack_from("<II", slot["header"])
                slot_idx = hdr_slot if hdr_track == track and hdr_slot < 64 else len(mixer[-1])
            else:
                slot_idx = len(mixer[-1])
            mixer[-1].append({
                "slot": slot_idx,
                "plugin": slot["plugin"],
                "state_sha256": hashlib.sha256(slot["state"]).hexdigest()[:16] if slot["state"] else None,
                "header_sha256": hashlib.sha256(slot["header"]).hexdigest()[:16] if slot["header"] else None,
            })
        slot = None

    for key, payload, raw in flp_parser._iter_raw_events(memoryview(data)[22:]):
        events[(key, hashlib.blake2b(raw, digest_size=12).digest())] += 1
        if key == 199 and not version:
            version = tuple(int(v) for v in re.findall(r"\d+", flp_parser._string(payload, False))[:3])
        elif key in (17, 18) and time_sig["numerator" if key == 17 else "denominator"] is None:
            time_sig["numerator" if key == 17 else "denominator"] = int.from_bytes(payload, "little")
        if key == 65:
            cur_pattern = int.from_bytes(payload, "little")
            patterns.setdefault(cur_pattern, bytearray())
        elif key in _PATTERN_CONTEXT_END:
            cur_pattern = None
        elif key == 224 and cur_pattern is not None:
            patterns[cur_pattern] += payload
        if key == 236:
            _flush_slot()
            in_mixer = True
            mixer.append([])
        elif key == 225:
            _flush_slot()
            in_mixer = False
            ev225.update(payload)
            has_ev225 = True
        elif in_mixer:
            if key == 201:
                _flush_slot()
                slot = {"plugin": flp_parser._string(payload, version >= (11, 5)), "header": b"", "state": b""}
            elif key == 212:
                slot = slot or {"plugin": None, "header": b"", "state": b""}
                slot["header"] = bytes(payload)
            elif key == 213 and slot is not None and not slot["state"]:
                slot["state"] = bytes(payload)
            elif key == 98:
                _flush_slot(int.from_bytes(payload, "little"))
    _flush_slot()
    return {"version": version, "time_signature": time_sig, "patterns": {k: bytes(v) for k, v in patterns.items()},
            "mixer": mixer, "mixer_params_sha256": ev225.hexdigest() if has_ev225 else None, "events": events}


def _note_key(note: dict[str, Any]) -> tuple:
    return tuple((k, tuple(v) if isinstance(v, list) else v) for k, v in sorted(note.items()))


def _diff_pattern_notes(left: dict[int, bytes], right: dict[int, bytes]) -> list[dict[str, Any]]:
    out = []
    for index in sorted(left.keys() | right.keys()):
        raw_l, raw_r = left.get(index, b""), right.get(index, b"")
        if raw_l == raw_r:
            continue
        notes_l, notes_r = decode_full_notes(raw_l), decode_full_notes(raw_r)
        count_l = Counter(_note_key(n) for n in notes_l)
        count_r = Counter(_note_key(n) for n in notes_r)
        removed = [dict(k) for k in (count_l - count_r).elements()]
        added = [dict(k) for k in (count_r - count_l).elements()]
        changed = []
        for old in list(removed):
            # Pair a removed note with an added one at the same tick and channel (same key first).
            same = [n for n in added if n["position_ticks"] == old["position_ticks"] and n["channel"] == old["channel"]]
            if not same:
                continue
            new = next((n for n in same if n["midi"] == old["midi"]), same[0])
            removed.remove(old)
            added.remove(new)
            changes = {f: {"before": old[f], "after": new[f]} for f in old if old[f] != new[f]}
            changed.append({"position_ticks": old["position_ticks"], "channel": old["channel"], "midi": old["midi"],
                            "changes": changes})
        if not (added or removed or changed) and len(raw_l) % 24 == 0 and len(raw_r) % 24 == 0:
            # Same notes in another order.
            changed_order = True
        else:
            changed_order = False
        out.append({
            "index": index,
            "notes_before": len(notes_l),
            "notes_after": len(notes_r),
            "added_count": len(added),
            "removed_count": len(removed),
            "changed_count": len(changed),
            "reordered": changed_order,
            "added": added[:_DIFF_LIST_CAP],
            "removed": removed[:_DIFF_LIST_CAP],
            "changed": changed[:_DIFF_LIST_CAP],
        })
    return out


def _diff_mixer_slots(left: list[list[dict]], right: list[list[dict]], names: dict[int, Any]) -> list[dict[str, Any]]:
    out = []
    for track in range(max(len(left), len(right))):
        slots_l = left[track] if track < len(left) else []
        slots_r = right[track] if track < len(right) else []
        if slots_l == slots_r:
            continue
        by_l = {s["slot"]: s for s in slots_l}
        by_r = {s["slot"]: s for s in slots_r}
        out.append({
            "index": track,
            "name": names.get(track),
            "before": slots_l,
            "after": slots_r,
            "slots_added": sorted(by_r.keys() - by_l.keys()),
            "slots_removed": sorted(by_l.keys() - by_r.keys()),
            "plugins_changed": sorted(k for k in by_l.keys() & by_r.keys() if by_l[k]["plugin"] != by_r[k]["plugin"]),
            "states_changed": sorted(k for k in by_l.keys() & by_r.keys()
                                     if by_l[k]["plugin"] == by_r[k]["plugin"] and by_l[k] != by_r[k]),
        })
    return out


def _automation_summary(data: bytes) -> dict[str, Any]:
    from . import flp_automation  # lazy: flp_automation imports this module

    found: dict[Any, dict[str, Any]] = {}
    for env in flp_automation.iter_automation_envelopes(data):
        try:
            dec = flp_automation.decode_automation_envelope(env["raw"])
        except ValueError as exc:
            entry: dict[str, Any] = {"channel": env["channel"], "name": env["name"], "error": str(exc)}
        else:
            entry = {
                "channel": env["channel"],
                "name": env["name"],
                "point_count": dec["point_count"],
                "length_beats": dec["length_beats"],
                "curve": [(p["mode_code"], p["tension"], p["tension_sign"]) for p in dec["points"]],
                "values": [(p["delta_beats"], p["value"]) for p in dec["points"]],
            }
        entry["sha256"] = hashlib.sha256(env["raw"]).hexdigest()[:16]
        found[env["channel"] if env["channel"] not in found else (env["channel"], len(found))] = entry
    return found


def _diff_automation(left: dict[Any, dict], right: dict[Any, dict]) -> dict[str, list]:
    def brief(e: dict[str, Any]) -> dict[str, Any]:
        return {k: e[k] for k in ("channel", "name", "point_count", "length_beats", "error") if k in e}

    keys_l, keys_r = set(left), set(right)
    changed = []
    for key in sorted(keys_l & keys_r, key=repr):
        a, b = left[key], right[key]
        if a["sha256"] == b["sha256"]:
            continue
        changed.append({
            "channel": a["channel"],
            "name_before": a["name"],
            "name_after": b["name"],
            "point_count": {"before": a.get("point_count"), "after": b.get("point_count")},
            "length_beats": {"before": a.get("length_beats"), "after": b.get("length_beats")},
            "curve_changed": a.get("curve") != b.get("curve"),
            "values_changed": a.get("values") != b.get("values"),
            "header_or_tail_changed": a.get("curve") == b.get("curve") and a.get("values") == b.get("values"),
        })
    return {
        "added": [brief(right[k]) for k in sorted(keys_r - keys_l, key=repr)],
        "removed": [brief(left[k]) for k in sorted(keys_l - keys_r, key=repr)],
        "changed": changed,
    }


def _link_key(link: dict[str, Any]) -> tuple[Any, ...]:
    return tuple((k, tuple(v) if isinstance(v, list) else v) for k, v in sorted(link.items()))


def _diff_automation_links(data_a: bytes, data_b: bytes) -> dict[str, Any]:
    from . import flp_automation  # lazy: flp_automation imports this module

    try:
        links_a = flp_automation.decode_automation_links(data_a)
        links_b = flp_automation.decode_automation_links(data_b)
    except ValueError as exc:
        return {
            "added": [], "removed": [], "changed": [],
            "added_count": 0, "removed_count": 0, "changed_count": 0,
            "error": str(exc),
        }
    buckets_a: dict[tuple[Any, ...], list[dict[str, Any]]] = {}
    buckets_b: dict[tuple[Any, ...], list[dict[str, Any]]] = {}
    for lk in links_a:
        buckets_a.setdefault(_link_key(lk), []).append(lk)
    for lk in links_b:
        buckets_b.setdefault(_link_key(lk), []).append(lk)
    removed: list[dict[str, Any]] = []
    added: list[dict[str, Any]] = []
    for k, items_a in buckets_a.items():
        extra = len(items_a) - len(buckets_b.get(k, ()))
        if extra > 0:
            removed.extend(dict(item) for item in items_a[-extra:])
    for k, items_b in buckets_b.items():
        extra = len(items_b) - len(buckets_a.get(k, ()))
        if extra > 0:
            added.extend(dict(item) for item in items_b[-extra:])
    changed: list[dict[str, Any]] = []
    for old in list(removed):
        match = next(
            (n for n in added if n.get("source_id") == old.get("source_id") and n.get("param_id") == old.get("param_id")),
            None,
        )
        if match is None:
            continue
        removed.remove(old)
        added.remove(match)
        diffs = {
            f: {"before": old.get(f), "after": match.get(f)}
            for f in (old.keys() | match.keys())
            if old.get(f) != match.get(f)
        }
        changed.append({
            "source_kind": match["source_kind"],
            "channel_index": match["channel_index"],
            "source_id": match["source_id"],
            "kind": match["kind"],
            "param_id": match["param_id"],
            "changes": diffs,
        })
    return {
        "added": added[:_DIFF_LIST_CAP],
        "removed": removed[:_DIFF_LIST_CAP],
        "changed": changed[:_DIFF_LIST_CAP],
        "added_count": len(added),
        "removed_count": len(removed),
        "changed_count": len(changed),
    }


def _diff_mixer_routing(data_a: bytes, data_b: bytes) -> dict[str, Any]:
    from . import flp_routing  # lazy: flp_routing imports this module

    try:
        routing_a = flp_routing.decode_mixer_routing(data_a)
        routing_b = flp_routing.decode_mixer_routing(data_b)
    except ValueError as exc:
        return {
            "added": [], "removed": [], "changed": [],
            "added_count": 0, "removed_count": 0, "changed_count": 0,
            "error": str(exc),
        }
    map_a = {(r["src"], r["dst"]): r for r in routing_a.get("routes", [])}
    map_b = {(r["src"], r["dst"]): r for r in routing_b.get("routes", [])}
    added = [dict(map_b[k]) for k in sorted(map_b.keys() - map_a.keys())]
    removed = [dict(map_a[k]) for k in sorted(map_a.keys() - map_b.keys())]
    changed: list[dict[str, Any]] = []
    for k in sorted(map_a.keys() & map_b.keys()):
        ra, rb = map_a[k], map_b[k]
        diffs = {
            f: {"before": ra.get(f), "after": rb.get(f)}
            for f in ("level", "sidechain")
            if ra.get(f) != rb.get(f)
        }
        if diffs:
            changed.append({
                "src": k[0],
                "dst": k[1],
                "before": dict(ra),
                "after": dict(rb),
                "changes": diffs,
            })
    return {
        "added": added[:_DIFF_LIST_CAP],
        "removed": removed[:_DIFF_LIST_CAP],
        "changed": changed[:_DIFF_LIST_CAP],
        "added_count": len(added),
        "removed_count": len(removed),
        "changed_count": len(changed),
    }


def _marker_signatures(info: dict[str, Any]) -> list[dict[str, Any]]:
    return [
        {"arrangement": arr["index"], "position_ticks": m["position_ticks"], "name": m.get("name"),
         "numerator": m.get("numerator"), "denominator": m.get("denominator")}
        for arr in info.get("arrangements", [])
        for m in arr.get("markers", [])
        if m.get("numerator") is not None or m.get("denominator") is not None
    ]


def diff_flp(path_a: str | Path, path_b: str | Path) -> dict[str, Any]:
    """Compare two `.flp` files: raw bytes, metadata, channels, patterns and every note field,
    mixer names, FX slots and routing/sends, automation envelopes and parameter links,
    time signatures and arrangements.

    `byte_identical` compares SHA-256 hashes; `musically_identical` means no structured
    field below differs; `identical` needs both. `unclassified_binary_changes` is True
    when the bytes differ but no structured field explains it (for example a plugin's
    channel state or an unknown event): `changed_event_ids` then lists the event ids that
    differ, so such a change is never reported as identical.
    """
    a = flp_parser.inspect_flp(path_a)
    if not a.get("ok"):
        return {"ok": False, "side": "path_a", "error": a.get("error"), "path": str(path_a)}
    b = flp_parser.inspect_flp(path_b)
    if not b.get("ok"):
        return {"ok": False, "side": "path_b", "error": b.get("error"), "path": str(path_b)}
    try:
        data_a = Path(path_a).expanduser().read_bytes()
        data_b = Path(path_b).expanduser().read_bytes()
    except OSError as exc:
        return {"ok": False, "error": f"Can't read the projects: {exc}"}
    sha_a = hashlib.sha256(data_a).hexdigest()
    sha_b = hashlib.sha256(data_b).hexdigest()
    byte_identical = sha_a == sha_b

    meta_changes = {}
    for field in ("fl_version", "tempo", "ppq", "title", "author", "genre"):
        if a.get(field) != b.get(field):
            meta_changes[field] = {"before": a.get(field), "after": b.get(field)}

    def _diff_indexed(items_a: list[dict], items_b: list[dict], fields: tuple[str, ...]) -> dict[str, list]:
        map_a = {r["index"]: r for r in items_a}
        map_b = {r["index"]: r for r in items_b}
        added = [map_b[k] for k in sorted(map_b.keys() - map_a.keys())]
        removed = [map_a[k] for k in sorted(map_a.keys() - map_b.keys())]
        changed = []
        for k in sorted(map_a.keys() & map_b.keys()):
            diffs = {f: {"before": map_a[k].get(f), "after": map_b[k].get(f)}
                     for f in fields if map_a[k].get(f) != map_b[k].get(f)}
            if diffs:
                changed.append({"index": k, "changes": diffs})
        return {"added": added, "removed": removed, "changed": changed}

    def _pat_summary(pats: list[dict[str, Any]]) -> list[dict[str, Any]]:
        return [{k: v for k, v in p.items() if k != "notes"} for p in pats]

    ch_diff = _diff_indexed(
        a.get("channels", []), b.get("channels", []),
        ("name", "plugin", "sample_path", "plugin_path", "mixer_track"),
    )
    pat_diff = _diff_indexed(
        _pat_summary(a.get("patterns", [])),
        _pat_summary(b.get("patterns", [])),
        ("name", "note_count", "markers"),
    )
    mix_diff = _diff_indexed(a.get("mixer_tracks", []), b.get("mixer_tracks", []), ("name",))

    arr_a = {r["index"]: r for r in a.get("arrangements", [])}
    arr_b = {r["index"]: r for r in b.get("arrangements", [])}
    arr_diffs = []
    for k in sorted(arr_a.keys() | arr_b.keys()):
        left, right = arr_a.get(k), arr_b.get(k)
        clips_l = len(left["clips"]) if left else 0
        clips_r = len(right["clips"]) if right else 0
        marks_l = left["markers"] if left else []
        marks_r = right["markers"] if right else []
        tracks_l = left["tracks"] if left else []
        tracks_r = right["tracks"] if right else []
        if (left is None or right is None or left.get("name") != right.get("name")
                or clips_l != clips_r or marks_l != marks_r or tracks_l != tracks_r
                or (left and right and left["clips"] != right["clips"])):
            cnt_l = Counter(tuple(sorted(c.items())) for c in (left["clips"] if left else []))
            cnt_r = Counter(tuple(sorted(c.items())) for c in (right["clips"] if right else []))
            added = [dict(c) for c in (cnt_r - cnt_l).elements()]
            removed = [dict(c) for c in (cnt_l - cnt_r).elements()]
            arr_diffs.append({
                "index": k,
                "name_before": left.get("name") if left else None,
                "name_after": right.get("name") if right else None,
                "clips_before": clips_l,
                "clips_after": clips_r,
                "clips_added_count": len(added),
                "clips_removed_count": len(removed),
                "clips_added": added[:_DIFF_LIST_CAP],
                "clips_removed": removed[:_DIFF_LIST_CAP],
                "markers_before": len(marks_l),
                "markers_after": len(marks_r),
                "markers_changed": marks_l != marks_r,
                "tracks_changed": tracks_l != tracks_r,
            })

    scan_a = _scan_project(data_a)
    scan_b = _scan_project(data_b)
    note_diffs = _diff_pattern_notes(scan_a["patterns"], scan_b["patterns"])
    mixer_names = {t["index"]: t.get("name") for t in b.get("mixer_tracks", [])}
    fx_diffs = _diff_mixer_slots(scan_a["mixer"], scan_b["mixer"], mixer_names)
    mixer_params_changed = scan_a["mixer_params_sha256"] != scan_b["mixer_params_sha256"]
    try:
        auto_diff: dict[str, Any] = _diff_automation(_automation_summary(data_a), _automation_summary(data_b))
    except ValueError as exc:
        auto_diff = {"added": [], "removed": [], "changed": [], "error": str(exc)}
    auto_links_diff = _diff_automation_links(data_a, data_b)
    routing_diff = _diff_mixer_routing(data_a, data_b)
    sig_markers_a, sig_markers_b = _marker_signatures(a), _marker_signatures(b)
    project_sig_changed = scan_a["time_signature"] != scan_b["time_signature"]
    time_sig = {
        "changed": project_sig_changed or sig_markers_a != sig_markers_b,
        "before": scan_a["time_signature"],
        "after": scan_b["time_signature"],
        "markers_before": sig_markers_a,
        "markers_after": sig_markers_b,
    }

    subsystem_error = bool(
        auto_diff.get("error") or auto_links_diff.get("error") or routing_diff.get("error")
    )
    musically_identical = not (
        meta_changes or arr_diffs or note_diffs or fx_diffs or mixer_params_changed or time_sig["changed"]
        or any(ch_diff.values()) or any(pat_diff.values()) or any(mix_diff.values())
        or any(auto_diff[k] for k in ("added", "removed", "changed"))
        or any(auto_links_diff[k] for k in ("added", "removed", "changed"))
        or any(routing_diff[k] for k in ("added", "removed", "changed"))
        or (not byte_identical and subsystem_error)
    )
    unclassified = not byte_identical and musically_identical
    changed_ids: list[int] = []
    if not byte_identical:
        ev_a, ev_b = scan_a["events"], scan_b["events"]
        changed_ids = sorted({key for key, _h in ((ev_a - ev_b) + (ev_b - ev_a))})
    return {
        "ok": True,
        "path_a": str(path_a),
        "path_b": str(path_b),
        "identical": byte_identical and musically_identical,
        "byte_identical": byte_identical,
        "musically_identical": musically_identical,
        "unclassified_binary_changes": unclassified,
        "sha256_before": sha_a,
        "sha256_after": sha_b,
        "changed_event_ids": changed_ids,
        "metadata": meta_changes,
        "time_signature": time_sig,
        "channels": ch_diff,
        "patterns": pat_diff,
        "pattern_notes": note_diffs,
        "mixer_tracks": mix_diff,
        "mixer_fx_slots": fx_diffs,
        "mixer_params_changed": mixer_params_changed,
        "mixer_routing": routing_diff,
        "automation_envelopes": auto_diff,
        "automation_links": auto_links_diff,
        "arrangements": arr_diffs,
    }
