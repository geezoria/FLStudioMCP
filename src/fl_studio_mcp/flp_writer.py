"""Offline copy-on-write `.flp` arrangement patcher, missing-asset auditor, and structural diff.

Preserves every untouched event (including plugin wrapper states and FL 26 extended `172`
events) byte-for-byte verbatim, refuses to overwrite the source `.flp` in place, and
re-parses the rebuilt buffer with `flp_parser._inspect()` before writing atomically.
"""

from __future__ import annotations

from collections import Counter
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

    dst.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(dir=str(dst.parent), prefix=".flmcp-flp-", suffix=".tmp")
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "wb") as tmp:
            tmp.write(rebuilt)
        os.replace(tmp_path, dst)
    finally:
        tmp_path.unlink(missing_ok=True)
    return summary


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


def diff_flp(path_a: str | Path, path_b: str | Path) -> dict[str, Any]:
    """Compare metadata, channels, patterns, mixer names, and arrangements between two `.flp` files."""
    a = flp_parser.inspect_flp(path_a)
    if not a.get("ok"):
        return {"ok": False, "side": "path_a", "error": a.get("error"), "path": str(path_a)}
    b = flp_parser.inspect_flp(path_b)
    if not b.get("ok"):
        return {"ok": False, "side": "path_b", "error": b.get("error"), "path": str(path_b)}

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

    ch_diff = _diff_indexed(
        a.get("channels", []), b.get("channels", []),
        ("name", "plugin", "sample_path", "plugin_path", "mixer_track"),
    )
    pat_diff = _diff_indexed(
        a.get("patterns", []), b.get("patterns", []), ("name", "note_count", "notes", "markers"),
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
            arr_diffs.append({
                "index": k,
                "name_before": left.get("name") if left else None,
                "name_after": right.get("name") if right else None,
                "clips_before": clips_l,
                "clips_after": clips_r,
                "clips_added_count": sum((cnt_r - cnt_l).values()),
                "clips_removed_count": sum((cnt_l - cnt_r).values()),
                "markers_before": len(marks_l),
                "markers_after": len(marks_r),
                "tracks_changed": tracks_l != tracks_r,
            })

    has_changes = bool(
        meta_changes or arr_diffs
        or any(ch_diff.values()) or any(pat_diff.values()) or any(mix_diff.values())
    )
    return {
        "ok": True,
        "path_a": str(path_a),
        "path_b": str(path_b),
        "identical": not has_changes,
        "metadata": meta_changes,
        "channels": ch_diff,
        "patterns": pat_diff,
        "mixer_tracks": mix_diff,
        "arrangements": arr_diffs,
    }
