"""Playlist clip arrangement, timeline markers, track renaming, and surgical clip edits."""

from __future__ import annotations

import re
import struct
import sys
from pathlib import Path
from typing import Any

from .._bounded_io import read_bounded

from ._events import (
    _CLIP_UID_OFFSET,
    _MAX_MARKER_TICKS,
    _arr_clips,
    _arr_markers,
    _arrangement_param,
    _build_channel_clip,
    _build_marker_events,
    _build_pattern_clip,
    _clip_filters,
    _clip_matches,
    _clip_view,
    _detect_stride,
    _dispatch_atomic_write,
    _encode_event,
    _encode_string,
    _expand_markers,
    _expand_placements,
    _filter_sets,
    _int_param,
    _int_set_param,
    _number_param,
    _paths_refer_to_same_file,
    _ticks_per_bar,
)


def _pkg() -> Any:
    """Resolve the package façade dynamically so monkeypatching `flp_writer.*` works."""
    return sys.modules[__package__]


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
    if _paths_refer_to_same_file(src, dst):
        raise ValueError("output_path must differ from source_path (copy-on-write safety)")
    if not dry_run and dst.exists() and not overwrite:
        raise FileExistsError(f"Output file already exists: {dst}. Pass overwrite=True or pick a new output_path.")
    if not dry_run and overwrite and dst.exists():
        from .. import flp_builder as _fb

        if _fb.is_file_read_only(dst):
            raise PermissionError(_fb.read_only_hint(dst))

    pkg = _pkg()
    parser = pkg.flp_parser
    size = src.stat().st_size
    if size > parser._MAX_BYTES:
        return {"ok": False, "error": "FLP exceeds the 256 MiB limit"}
    with src.open("rb") as fh:
        data = read_bounded(fh, parser._MAX_BYTES, size)
    if len(data) > parser._MAX_BYTES:
        return {"ok": False, "error": "FLP exceeds the 256 MiB limit"}
    before = parser._inspect(data)
    ppq = before["ppq"]
    ver_str = before.get("fl_version") or ""
    version = tuple(int(v) for v in re.findall(r"\d+", ver_str)[:3])
    unicode = version >= (11, 5)
    max_tracks = 500 if version >= (12, 9, 1) else 199

    expanded_clips = _expand_placements(placements or [], ppq, beats_per_bar)
    known_patterns = {
        int(p["index"]) for p in before.get("patterns", [])
        if isinstance(p, dict) and isinstance(p.get("index"), int)
    }
    known_channels = {
        int(c["index"]) for c in before.get("channels", [])
        if isinstance(c, dict) and isinstance(c.get("index"), int)
    }
    ch_count = max(known_channels, default=-1) + 1
    for c in expanded_clips:
        if "pattern" in c:
            if known_patterns and c["pattern"] not in known_patterns:
                raise ValueError(
                    f"Placement references pattern {c['pattern']}, which does not exist in "
                    f"project patterns {sorted(known_patterns)}"
                )
        elif ch_count > 0 and not 0 <= c["channel"] < ch_count:
            raise ValueError(
                f"Placement references channel {c['channel']}, out of range for {ch_count} channel(s)"
            )
    expanded_markers = _expand_markers(markers, ppq, beats_per_bar)
    norm_track_names: dict[int, str] = {}
    for k, v in (track_names or {}).items():
        t_idx = int(k)
        if not 1 <= t_idx <= max_tracks:
            raise ValueError(f"track_names key {t_idx} must be 1–{max_tracks}")
        norm_track_names[t_idx] = str(v)

    if not expanded_clips and not expanded_markers and not norm_track_names and not replace_clips:
        raise ValueError("Provide at least one placement, marker, track_name, or replace_clips=True")

    events = list(parser._iter_raw_events(memoryview(data)[22:]))
    has_arr_events = any(k == 99 for k, _, _ in events)
    cur_arr: int | None = None if has_arr_events else 0
    arr_found = not has_arr_events and arrangement_index == 0
    # When replace_clips=True, pick the first non-empty ev 233 in the target arrangement for template/stride detection.
    replace_template_raw = b""
    if replace_clips:
        scan_arr: int | None = None if has_arr_events else 0
        for sk, sp, _ in events:
            if sk == 99:
                scan_arr = int.from_bytes(sp, "little")
            elif scan_arr == arrangement_index and sk in (103, 204, 236):
                scan_arr = None
            elif scan_arr == arrangement_index and sk == 233 and sp:
                replace_template_raw = bytes(sp)
                break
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
                stride, max_tracks, channel=c["channel"], track=c["track"],
                position_ticks=c["position_ticks"], length_ticks=c["length_ticks"],
                ppq=ppq, muted=bool(c.get("muted", False)),
            )
            if "channel" in c and "pattern" not in c
            else _build_pattern_clip(
                stride, max_tracks, template=template, pattern=c["pattern"], track=c["track"],
                position_ticks=c["position_ticks"], length_ticks=c["length_ticks"],
                muted=bool(c.get("muted", False)),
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
                src_raw = replace_template_raw if (replace_clips and not payload and replace_template_raw) else bytes(payload)
                out_chunks.append(_emit_new_clips(src_raw))
                clips_patched = True
            elif not replace_clips:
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
    if len(new_body) > parser._MAX_BYTES:
        raise ValueError("Patched FLP exceeds the 256 MiB limit")
    rebuilt = data[:18] + struct.pack("<I", len(new_body)) + new_body
    # Mandatory round-trip parse check before touching disk.
    verified = pkg._verify(rebuilt)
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

    _dispatch_atomic_write(dst, rebuilt, overwrite=overwrite)
    return summary


# ---------------------------------------------------------------------------
# Surgical clip edit normalization, byte transforms, and file wrappers
# ---------------------------------------------------------------------------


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
        raise ValueError(
            f"{op}: the destination [{dest:g}, {dest + (end - start) * repeats:g}) overlaps "
            f"the source section [{start:g}, {end:g})"
        )
    include_markers = params.get("include_markers", True)
    if not isinstance(include_markers, bool):
        raise ValueError(f"{op}: 'include_markers' must be true or false")
    out: dict[str, Any] = {
        "arrangement_index": _arrangement_param(op, params),
        "start_bar": start,
        "end_bar": end,
        "dest_bar": dest,
        "repeats": repeats,
        "include_markers": include_markers,
    }
    if params.get("track") is not None:
        out["track"] = _int_set_param(op, "track", params["track"], 1, 500)
    return out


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
            moved.append({
                "clip_index": i,
                "track_before": clip["track"],
                "track_after": new_track,
                "position_ticks_before": clip["position_ticks"],
                "position_ticks_after": new_pos,
            })
        if not moved:
            raise ValueError("move_clips: no clip matched the filters")
        return out

    index = params["arrangement_index"]
    rebuilt, before, after = _pkg()._edit_arrangement(data, arrangement_index=index, clip_fn=clip_fn)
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
    rebuilt, before, after = _pkg()._edit_arrangement(data, arrangement_index=index, clip_fn=clip_fn)
    left = _arr_clips(before, index)
    gone = set(deleted)
    if [c for i, c in enumerate(left) if i not in gone] != _arr_clips(after, index):
        raise ValueError("Round-trip verification: a clip outside the filter changed")
    return rebuilt, {
        "op": "delete_clips",
        "arrangement_index": index,
        "clips_deleted": len(deleted),
        "deleted_clips": [left[i] for i in deleted[:64]],
    }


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
    rebuilt, before, after = _pkg()._edit_arrangement(
        data,
        arrangement_index=index,
        clip_fn=clip_fn,
        marker_fn=marker_fn if params.get("include_markers", True) else None,
    )
    if not stats["clips_copied"] and not stats["markers_copied"]:
        if stats["markers_skipped_overlap"]:
            raise ValueError("duplicate_section: no clips to copy and all destination markers overlap existing markers")
        raise ValueError("duplicate_section: the section holds no clips or markers to copy")
    left = _arr_clips(before, index)
    if _arr_clips(after, index)[: len(left)] != left:
        raise ValueError("Round-trip verification: an existing clip changed")
    left_markers = _arr_markers(before, index)
    after_markers = _arr_markers(after, index)
    if after_markers[: len(left_markers)] != left_markers:
        raise ValueError("Round-trip verification: an existing marker changed")
    if len(after_markers) != len(left_markers) + stats["markers_copied"]:
        raise ValueError("Round-trip verification: marker count does not match copied markers")
    return rebuilt, {
        "op": "duplicate_section",
        "arrangement_index": index,
        "start_bar": params["start_bar"],
        "end_bar": params["end_bar"],
        "dest_bar": params["dest_bar"],
        "repeats": params["repeats"],
        **stats,
    }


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
    params = {
        "arrangement_index": arrangement_index, "pattern": pattern, "channel": channel, "track": track,
        "start_bar_min": start_bar_min, "start_bar_max": start_bar_max, "clip_indices": clip_indices,
        "delta_bars": delta_bars, "target_track": target_track, "delta_tracks": delta_tracks,
    }
    return _pkg()._edit_file(
        "move_clips",
        source_path,
        output_path,
        params,
        beats_per_bar=beats_per_bar,
        overwrite=overwrite,
        dry_run=dry_run,
    )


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
    params = {
        "arrangement_index": arrangement_index, "pattern": pattern, "channel": channel, "track": track,
        "start_bar_min": start_bar_min, "start_bar_max": start_bar_max, "clip_indices": clip_indices,
    }
    return _pkg()._edit_file(
        "delete_clips",
        source_path,
        output_path,
        params,
        beats_per_bar=beats_per_bar,
        overwrite=overwrite,
        dry_run=dry_run,
    )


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
    params = {
        "arrangement_index": arrangement_index, "start_bar": start_bar, "end_bar": end_bar,
        "dest_bar": dest_bar, "repeats": repeats, "include_markers": include_markers, "track": track,
    }
    return _pkg()._edit_file(
        "duplicate_section",
        source_path,
        output_path,
        params,
        beats_per_bar=beats_per_bar,
        overwrite=overwrite,
        dry_run=dry_run,
    )
