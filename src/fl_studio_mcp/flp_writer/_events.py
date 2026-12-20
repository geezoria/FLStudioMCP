"""Low-level binary FLP event encoding, framing, record builders, and stream helpers."""

from __future__ import annotations

import errno
import inspect
import math
import os
import re
import struct
import sys
import tempfile
from pathlib import Path
from typing import Any, Callable

from .. import flp_parser

_PATTERN_BASE = 20480  # 0x5000
_MARKER_BASE = 0x08000000
_MAX_MARKER_TICKS = 0x01000000  # low 24 bits; high byte holds FL marker action flags
_DEFAULT_TAIL_16_32 = bytes.fromhex("7800400040648080ffffffffffffffff")
_CHANNEL_CLIP_TAIL_16_24 = bytes.fromhex("7800400040648080")

# Events that close a pattern's run of events, exactly as `flp_parser._inspect` reads them.
_PATTERN_CONTEXT_END = (64, 99, 233, 236)
# Structural events that terminate an `ev 148` arrangement marker group (so intervening
# marker-detail events like ev 33, 34, 45, 46, 101, 149, 168, 172/extended, 205 stay grouped).
_MARKER_GROUP_BOUNDARY = frozenset({148, 99, 233, 238, 239, 242, 100, 103, 204, 236, 64, 65})
_CLIP_UID_OFFSET = 32
_BIG = 1 << 62
_CLIP_FILTER_KEYS = ("pattern", "channel", "track", "start_bar_min", "start_bar_max", "clip_indices")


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


_FSYNC_IGNORABLE = frozenset(
    e for n in ("EINVAL", "EBADF", "ENOTSUP", "EOPNOTSUPP", "EROFS") if (e := getattr(errno, n, None)) is not None
)
_LINK_UNSUPPORTED = frozenset(
    e for n in ("EXDEV", "EPERM", "EACCES", "EINVAL", "ENOSYS", "ENOTSUP", "EOPNOTSUPP", "EMLINK")
    if (e := getattr(errno, n, None)) is not None
)
_WIN_LINK_UNSUPPORTED = frozenset({1, 5, 17, 50, 87})


def _paths_refer_to_same_file(src: str | os.PathLike[str], dst: str | os.PathLike[str]) -> bool:
    """True when `src` and `dst` identify the same file (case-, symlink-, and hardlink-safe)."""
    src_s, dst_s = str(Path(src).expanduser()), str(Path(dst).expanduser())
    try:
        if os.path.samefile(src_s, dst_s):
            return True
    except OSError:
        pass
    for norm_fn in (os.path.realpath, os.path.abspath):
        try:
            if os.path.normcase(os.path.abspath(norm_fn(src_s))) == os.path.normcase(os.path.abspath(norm_fn(dst_s))):
                return True
        except OSError:
            pass
    return False


def _fsync_fd(fd: int) -> None:
    try:
        os.fsync(fd)
    except OSError as exc:
        if exc.errno not in _FSYNC_IGNORABLE:
            raise


def _atomic_write(dst: Path, payload: bytes, *, overwrite: bool = True) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(dir=str(dst.parent), prefix=".flmcp-flp-", suffix=".tmp")
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "wb") as tmp:
            tmp.write(payload)
            tmp.flush()
            _fsync_fd(tmp.fileno())
        if overwrite:
            os.replace(tmp_path, dst)
            return
        try:
            os.link(tmp_path, dst)
        except FileExistsError:
            raise FileExistsError(f"Output file already exists: {dst}") from None
        except OSError as exc:
            if exc.errno not in _LINK_UNSUPPORTED and getattr(exc, "winerror", None) not in _WIN_LINK_UNSUPPORTED:
                raise
            out_fd = os.open(str(dst), os.O_CREAT | os.O_EXCL | os.O_WRONLY | getattr(os, "O_BINARY", 0), 0o666)
            try:
                with os.fdopen(out_fd, "wb") as out_fh:
                    out_fh.write(payload)
                    out_fh.flush()
                    _fsync_fd(out_fh.fileno())
            except Exception:
                try:
                    dst.unlink(missing_ok=True)
                except OSError:
                    pass
                raise
    finally:
        try:
            tmp_path.unlink(missing_ok=True)
        except OSError:
            pass


def _dispatch_atomic_write(dst: Path, payload: bytes, *, overwrite: bool = True) -> None:
    """Invoke `flp_writer._atomic_write` (preserving package-level monkeypatches)."""
    pkg = sys.modules.get(__package__)
    writer = getattr(pkg, "_atomic_write", _atomic_write) if pkg is not None else _atomic_write
    if writer is _atomic_write:
        _atomic_write(dst, payload, overwrite=overwrite)
        return
    try:
        params = inspect.signature(writer).parameters
    except (TypeError, ValueError):
        params = {}
    if "overwrite" in params or any(p.kind is inspect.Parameter.VAR_KEYWORD for p in params.values()):
        writer(dst, payload, overwrite=overwrite)
    else:
        if not overwrite and dst.exists():
            raise FileExistsError(f"Output file already exists: {dst}")
        writer(dst, payload)


# ---------------------------------------------------------------------------
# Binary playlist clip & marker record helpers
# ---------------------------------------------------------------------------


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
    stride: int, max_tracks: int, *, pattern: int, track: int, position_ticks: int, length_ticks: int,
    template: bytes | None = None, muted: bool = False,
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
    if stride >= 20:
        flags = struct.unpack_from("<H", buf, 18)[0]
        struct.pack_into("<H", buf, 18, (flags | 0x2000) if muted else (flags & ~0x2000))
    if stride >= 32:
        # Ensure untrimmed start/end offsets on newly placed pattern clips.
        struct.pack_into("<II", buf, 24, 0xFFFFFFFF, 0xFFFFFFFF)
    if stride >= 36 and template is not None:
        # Avoid duplicating another clip's internal unique id.
        struct.pack_into("<I", buf, 32, 0)
    return bytes(buf)


def _build_channel_clip(
    stride: int, max_tracks: int, *, channel: int, track: int, position_ticks: int, length_ticks: int,
    ppq: int = 96, muted: bool = False,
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
    if stride >= 20:
        flags = struct.unpack_from("<H", buf, 18)[0]
        struct.pack_into("<H", buf, 18, (flags | 0x2000) if muted else (flags & ~0x2000))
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

        muted_flag = item.get("muted", False)
        if not isinstance(muted_flag, bool):
            raise ValueError(f"placement[{idx}].muted must be true or false")

        for r in range(repeat):
            entry: dict[str, Any] = {
                "track": track,
                "position_ticks": start_tick + r * step_tick,
                "length_ticks": length_tick,
            }
            if is_channel_clip:
                entry["channel"] = channel
            else:
                entry["pattern"] = pattern
            if muted_flag:
                entry["muted"] = True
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


# ---------------------------------------------------------------------------
# Shared validation & arrangement stream manipulation helpers
# ---------------------------------------------------------------------------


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
        raise ValueError(
            f"Arrangement {arrangement_index} not found; available: "
            f"{[a['index'] for a in before.get('arrangements', [])]}"
        )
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
        records.extend(raw[pos : pos + this_stride] for pos in range(0, len(raw), this_stride))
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


def _write_edit_file(
    source_path: str | Path, output_path: str | Path | None, apply_fn: Callable[[bytes], tuple[bytes, dict[str, Any]]],
    *, beats_per_bar: float, overwrite: bool, dry_run: bool,
) -> dict[str, Any]:
    """Copy-on-write file wrapper shared by surgical clip and note edits."""
    src = Path(source_path).expanduser().resolve()
    if src.suffix.lower() != ".flp" or not src.is_file():
        return {"ok": False, "error": f"Source .flp file not found: {src}"}
    dst = Path(output_path).expanduser().resolve() if output_path is not None else src.with_name(f"{src.stem}_edited.flp")
    if dst.suffix.lower() != ".flp":
        raise ValueError("output_path must end with .flp")
    if _paths_refer_to_same_file(src, dst):
        raise ValueError("output_path must differ from source_path (copy-on-write safety)")
    if not dry_run and dst.exists() and not overwrite:
        raise FileExistsError(f"Output file already exists: {dst}. Pass overwrite=True or pick a new output_path.")
    if src.stat().st_size > flp_parser._MAX_BYTES:
        return {"ok": False, "error": "FLP exceeds the 256 MiB limit"}
    data = src.read_bytes()
    rebuilt, summary = apply_fn(data)
    result = {
        "ok": True, "dry_run": dry_run, "source_path": str(src), "output_path": str(dst),
        "beats_per_bar": beats_per_bar, "bytes_before": len(data), "bytes_after": len(rebuilt), **summary,
    }
    if not dry_run:
        _dispatch_atomic_write(dst, rebuilt, overwrite=overwrite)
    return result
