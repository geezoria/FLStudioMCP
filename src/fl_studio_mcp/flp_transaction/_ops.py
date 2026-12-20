"""Operation catalog, validation, conflict checks, and description helpers for
`fl_studio_mcp.flp_transaction`."""

from __future__ import annotations

import math
import os
import re
import struct
from collections.abc import Callable
from typing import Any

from .. import flp_writer
from ._persistence import _pkg

SUPPORTED_OPS: dict[str, tuple[str, ...]] = {
    "set_tempo": ("tempo",),
    "set_metadata": ("title", "author", "genre"),
    "add_channels": ("channels",),
    "add_patterns": ("patterns",),
    "add_placements": ("placements",),
    "replace_clips": ("placements",),
    "add_markers": ("markers",),
    "set_track_names": ("track_names",),
    "set_mixer_tracks": ("mixer_tracks",),
    # Patch Mine: a generator channel carrying a plugin state from a .fst/.flp (or indexed patch_id).
    "graft_channel": (
        "patch_path", "patch_graft", "patch_id", "patch_channel_index", "channel_index",
        "allow_newer", "name", "mixer_track", "color",
    ),
    # Patch Mine: replace one mixer track's FX slots (0 = Master) with a preset's chain.
    "graft_mixer_chain": ("mixer_track", "patch_path", "patch_graft", "source_mixer_track", "allow_newer"),
    # An Automation Clip channel (ev 234 envelope), optionally placed and linked (ev 227/230).
    "add_automation_clip": (
        "name", "points", "curve_preset", "curve_params", "bars", "length_bars",
        "color", "track", "start_bar", "target", "formula",
    ),
    # Surgical edits of what the project already holds (flp_writer.apply_edit).
    **{op: flp_writer.edit_param_names(op) for op in flp_writer.SURGICAL_OPS},
    # Rewire mixer sends/buses/sidechains via flp_routing (supports flat routes or per-track shape).
    "set_mixer_routing": ("mixer_track", "routes", "replace"),
    # Swap an existing Sampler/Audio Clip channel's ev 196 sample path cleanly in-place.
    "replace_sample": ("channel", "sample_path"),
}
VALID_OPS: frozenset[str] = frozenset(SUPPORTED_OPS)
SURGICAL_OPS: tuple[str, ...] = flp_writer.SURGICAL_OPS
# Ops applied to the built project bytes after the additive build, in queue order.
_POST_BUILD_OPS = frozenset((*SURGICAL_OPS, "set_mixer_routing", "replace_sample"))


def _require_list_of_dicts(op: str, key: str, value: Any) -> list[dict[str, Any]]:
    if not isinstance(value, list) or not value:
        raise ValueError(f"{op}: '{key}' must be a non-empty list")
    for i, item in enumerate(value):
        if not isinstance(item, dict):
            raise ValueError(f"{op}: {key}[{i}] must be an object")
    return [dict(item) for item in value]


def _optional_int(op: str, name: str, value: Any, lo: int, hi: int) -> int | None:
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, int) or not lo <= value <= hi:
        raise ValueError(f"{op}: '{name}' must be an integer {lo}..{hi}")
    return int(value)


def _validate_graft_op(op: str, payload: dict[str, Any]) -> dict[str, Any]:
    pkg = _pkg()
    path = payload.get("patch_path")
    graft = payload.get("patch_graft")
    patch_id = payload.get("patch_id") if op == "graft_channel" else None
    provided = sum(1 for v in (path, graft, patch_id) if v is not None)
    if provided != 1:
        if op == "graft_channel":
            raise ValueError(f"{op}: give exactly one of 'patch_path', 'patch_graft', or 'patch_id'")
        raise ValueError(f"{op}: give exactly one of 'patch_path' or 'patch_graft'")
    if path is not None and (not isinstance(path, (str, os.PathLike)) or not str(path).strip()):
        raise ValueError(f"{op}: 'patch_path' must be a path to a .fst or .flp file")
    if graft is not None and (not isinstance(graft, dict) or graft.get("ok") is False):
        raise ValueError(f"{op}: 'patch_graft' must be a successful Patch Mine graft object")
    if patch_id is not None and (isinstance(patch_id, bool) or not isinstance(patch_id, int) or patch_id < 1):
        raise ValueError(f"{op}: 'patch_id' must be a positive integer")
    allow_newer = payload.get("allow_newer", False)
    if not isinstance(allow_newer, bool):
        raise ValueError(f"{op}: 'allow_newer' must be true or false")
    out: dict[str, Any] = {"allow_newer": allow_newer}
    if path is not None:
        out["patch_path"] = str(path)
    elif patch_id is not None:
        out["patch_id"] = int(patch_id)
    else:
        out["patch_graft"] = dict(graft)
    if op == "graft_channel":
        if graft is not None and not graft.get("ev213"):
            raise ValueError("graft_channel: 'patch_graft' must come from extract_channel_graft")
        raw_pci = payload.get("patch_channel_index")
        raw_ci = payload.get("channel_index")
        if raw_pci is not None and raw_ci is not None and raw_pci != raw_ci:
            raise ValueError(
                f"graft_channel: conflicting 'patch_channel_index' ({raw_pci!r}) and 'channel_index' ({raw_ci!r})"
            )
        idx_raw = raw_pci if raw_pci is not None else raw_ci
        index = pkg._optional_int(op, "patch_channel_index", idx_raw, 0, 0xFFFF)
        if index is not None:
            out["patch_channel_index"] = index
        mixer_track = pkg._optional_int(op, "mixer_track", payload.get("mixer_track"), 0, 500)
        if mixer_track is not None:
            out["mixer_track"] = mixer_track
        for key in ("name", "color"):
            value = payload.get(key)
            if value is None:
                continue
            if key == "name" and not isinstance(value, str):
                raise ValueError("graft_channel: 'name' must be a string")
            if isinstance(value, bool) or not isinstance(value, (str, int)):
                raise ValueError("graft_channel: 'color' must be '#RRGGBB', a color name or an RGB int")
            out[key] = value
        return out
    if graft is not None and not isinstance(graft.get("slots"), list):
        raise ValueError("graft_mixer_chain: 'patch_graft' must come from extract_mixer_chain_graft")
    mixer_track = pkg._optional_int(op, "mixer_track", payload.get("mixer_track"), 0, 500)
    if mixer_track is None:
        raise ValueError("graft_mixer_chain: 'mixer_track' (0 = Master) is required")
    out["mixer_track"] = mixer_track
    source = pkg._optional_int(op, "source_mixer_track", payload.get("source_mixer_track"), 0, 500)
    if source is not None:
        out["source_mixer_track"] = source
    return out


def _validate_automation_op(
    payload: dict[str, Any],
    *,
    beats_per_bar: float = 4.0,
    target_version: tuple[int, ...] | None = None,
) -> dict[str, Any]:
    pkg = _pkg()
    op = "add_automation_clip"
    from .. import flp_automation

    if payload.get("curve_preset") is not None:
        if payload.get("points") is not None:
            raise ValueError(f"{op}: give either 'points' or 'curve_preset', not both")
        spec = dict(payload)
        if spec.get("bars") is None and spec.get("length_bars") is not None:
            spec["bars"] = spec["length_bars"]
        points = flp_automation.resolve_automation_points(spec, beats_per_bar=beats_per_bar)
    else:
        points = pkg._require_list_of_dicts(op, "points", payload.get("points"))
    out: dict[str, Any] = {"points": points}
    name = payload.get("name")
    if name is not None:
        if not isinstance(name, str):
            raise ValueError(f"{op}: 'name' must be a string")
        out["name"] = name
    color = payload.get("color")
    if color is not None:
        if isinstance(color, bool) or not isinstance(color, (str, int)):
            raise ValueError(f"{op}: 'color' must be '#RRGGBB', a color name or an RGB int")
        out["color"] = color
    track = pkg._optional_int(op, "track", payload.get("track"), 1, 500)
    start_bar = payload.get("start_bar")
    if start_bar is not None:
        if (
            isinstance(start_bar, bool)
            or not isinstance(start_bar, (int, float))
            or not math.isfinite(start_bar)
            or start_bar < 1.0
        ):
            raise ValueError(f"{op}: 'start_bar' must be a number >= 1 (1-based)")
        if track is None:
            raise ValueError(f"{op}: 'start_bar' needs a Playlist 'track'")
    if track is not None:
        out["track"] = track
        out["start_bar"] = float(start_bar) if start_bar is not None else 1.0
    target = payload.get("target")
    formula = payload.get("formula")
    if target is not None:
        if not isinstance(target, dict) or not target:
            raise ValueError(f"{op}: 'target' must be a non-empty object naming the automated parameter")
        if not pkg.flp_builder.automation_target_supported():
            raise ValueError(f"{op}: 'target' (linking the clip to a parameter) is not available in this build")
        out["target"] = dict(target)
    if formula is not None:
        if target is None:
            raise ValueError(f"{op}: 'formula' requires 'target'")
        if not isinstance(formula, str):
            raise ValueError(f"{op}: 'formula' must be a string")
        out["formula"] = formula
    # Encode once now so bad points or bad link targets fail at queue time, not at commit.
    flp_automation.encode_automation_envelope(points, beats_per_bar=beats_per_bar)
    if target is not None:
        link_target = dict(target)
        if formula is not None:
            link_target["formula"] = formula
        flp_automation.encode_automation_link(0, link_target, target_version=target_version)
    return out


def _is_unsafe_fl_macro(text: str) -> bool:
    """True if an FL symbolic macro sample path (`%FLStudio*`/`%Data%`) is malformed or traverses."""
    pkg = _pkg()
    if not pkg._FL_MACRO_PREFIX_RE.match(text) or ":" in text or "\\\\" in text or "//" in text:
        return True
    for seg in text.replace("\\", "/").split("/"):
        if not seg or seg == ".":
            continue
        if seg.strip() == ".." or seg.endswith((".", " ")):
            return True
    return False


def _validate_replace_sample_op(payload: dict[str, Any]) -> dict[str, Any]:
    pkg = _pkg()
    op = "replace_sample"
    channel = pkg._optional_int(op, "channel", payload.get("channel"), 0, 0xFFFF)
    if channel is None:
        raise ValueError(f"{op}: 'channel' (0-based global channel index) is required")
    raw_path = payload.get("sample_path")
    if not isinstance(raw_path, (str, os.PathLike)) or not str(raw_path).strip():
        raise ValueError(f"{op}: 'sample_path' must be a non-empty path string")
    text = str(raw_path).strip()
    if "\x00" in text or any(ord(ch) < 0x20 for ch in text):
        raise ValueError(f"{op}: 'sample_path' contains invalid control characters")
    lower = text.casefold()
    if lower.startswith("%flstudio") or lower.startswith("%data%"):
        if _is_unsafe_fl_macro(text):
            raise ValueError(f"{op}: unsafe FL macro sample_path {text!r}")
    else:
        guarded = pkg.path_guard.guard_path(text, mode="read", purpose="replace_sample", allow_missing=False)
        text = str(guarded)
    return {"channel": channel, "sample_path": text}


def _routing_backend() -> Callable[..., Any] | None:
    """`flp_routing.apply_mixer_routing` when this build ships it, else None."""
    try:
        from .. import flp_routing
    except ImportError:
        return None
    fn = getattr(flp_routing, "apply_mixer_routing", None)
    return fn if callable(fn) else None


def _validate_route_flags(
    op: str,
    idx: int,
    route: dict[str, Any],
) -> tuple[bool | None, float | None, bool | None]:
    enabled_raw = route.get("enabled")
    if enabled_raw is not None and not isinstance(enabled_raw, bool):
        raise ValueError(f"{op}: routes[{idx}].enabled must be true or false")
    sidechain_raw = route.get("sidechain")
    if sidechain_raw is not None and not isinstance(sidechain_raw, bool):
        raise ValueError(f"{op}: routes[{idx}].sidechain must be true or false")
    level_raw = route.get("level")
    level: float | None = None
    if level_raw is not None:
        if (
            isinstance(level_raw, bool)
            or not isinstance(level_raw, (int, float))
            or not math.isfinite(level_raw)
            or not 0.0 <= float(level_raw) <= 1.0
        ):
            raise ValueError(f"{op}: routes[{idx}].level must be a number 0..1")
        level = float(level_raw)
    if sidechain_raw is True:
        if enabled_raw is False:
            raise ValueError(f"{op}: routes[{idx}]: sidechain=True cannot be combined with enabled=False")
        if level is not None and level != 0.0:
            raise ValueError(f"{op}: routes[{idx}]: sidechain=True requires level=0.0 (or omitted)")
    return enabled_raw, level, sidechain_raw


def _validate_routing_op(payload: dict[str, Any]) -> dict[str, Any]:
    pkg = _pkg()
    op = "set_mixer_routing"
    has_track = payload.get("mixer_track") is not None
    if has_track:
        mixer_track = pkg._optional_int(op, "mixer_track", payload.get("mixer_track"), 0, 510)
        if mixer_track == 0:
            raise ValueError(f"{op}: cannot route Master track (0) to another mixer track")
        assert mixer_track is not None
        replace = payload.get("replace", False)
        if not isinstance(replace, bool):
            raise ValueError(f"{op}: 'replace' must be true or false")
        raw_routes = payload.get("routes")
        if replace and isinstance(raw_routes, list) and len(raw_routes) == 0:
            routes: list[dict[str, Any]] = []
        else:
            routes = pkg._require_list_of_dicts(op, "routes", raw_routes)
        clean_routes: list[dict[str, Any]] = []
        seen: set[int] = set()
        for i, route in enumerate(routes):
            unknown = sorted(set(route) - {"to", "dst", "enabled", "level", "sidechain"})
            if unknown:
                raise ValueError(
                    f"{op}: routes[{i}] has unexpected field(s) {unknown}; "
                    "allowed: ['to', 'dst', 'enabled', 'level', 'sidechain']"
                )
            has_to = route.get("to") is not None
            has_dst = route.get("dst") is not None
            if not has_to and not has_dst:
                raise ValueError(f"{op}: routes[{i}].to (or dst) destination mixer track (0 = Master) is required")
            to_val = pkg._optional_int(op, f"routes[{i}].to", route.get("to"), 0, 510) if has_to else None
            dst_val = pkg._optional_int(op, f"routes[{i}].dst", route.get("dst"), 0, 510) if has_dst else None
            if to_val is not None and dst_val is not None and to_val != dst_val:
                raise ValueError(f"{op}: routes[{i}] gives conflicting 'to' ({to_val}) and 'dst' ({dst_val})")
            dest = to_val if to_val is not None else dst_val
            assert dest is not None
            if dest == mixer_track:
                raise ValueError(f"{op}: routes[{i}] sends mixer track {mixer_track} to itself")
            if dest in seen:
                raise ValueError(f"{op}: routes[{i}] repeats destination {dest}")
            seen.add(dest)
            enabled_raw, level, sidechain_raw = pkg._validate_route_flags(op, i, route)
            entry: dict[str, Any] = {"to": dest} if has_to else {"dst": dest}
            if enabled_raw is not None:
                entry["enabled"] = enabled_raw
            if level is not None:
                entry["level"] = level
            if sidechain_raw is not None:
                entry["sidechain"] = sidechain_raw
            clean_routes.append(entry)
        if pkg._routing_backend() is None:
            raise ValueError(f"{op}: mixer routing edits are not available in this build")
        return {"mixer_track": mixer_track, "routes": clean_routes, "replace": replace}

    # Flat flp_routing shape: {"routes": [{"src", "dst", "enabled"?, "level"?, "sidechain"?}]}
    replace_raw = payload.get("replace")
    if replace_raw is not None:
        if not isinstance(replace_raw, bool):
            raise ValueError(f"{op}: 'replace' must be true or false")
        if replace_raw:
            raise ValueError(f"{op}: 'replace=True' requires 'mixer_track'")
    routes = pkg._require_list_of_dicts(op, "routes", payload.get("routes"))
    clean_flat: list[dict[str, Any]] = []
    for i, route in enumerate(routes):
        unknown = sorted(set(route) - {"src", "dst", "enabled", "level", "sidechain"})
        if unknown:
            raise ValueError(
                f"{op}: routes[{i}] has unexpected field(s) {unknown}; "
                "allowed: ['src', 'dst', 'enabled', 'level', 'sidechain']"
            )
        src = pkg._optional_int(op, f"routes[{i}].src", route.get("src"), 0, 510)
        if src is None:
            raise ValueError(f"{op}: routes[{i}].src is required (or pass top-level 'mixer_track')")
        if src == 0:
            raise ValueError(f"{op}: routes[{i}]: cannot route Master track (0) to another mixer track")
        dst = pkg._optional_int(op, f"routes[{i}].dst", route.get("dst"), 0, 510)
        if dst is None:
            raise ValueError(f"{op}: routes[{i}].dst (destination mixer track, 0 = Master) is required")
        if src == dst:
            raise ValueError(f"{op}: routes[{i}] sends mixer track {src} to itself")
        enabled_raw, level, sidechain_raw = pkg._validate_route_flags(op, i, route)
        entry = {"src": src, "dst": dst}
        if enabled_raw is not None:
            entry["enabled"] = enabled_raw
        if level is not None:
            entry["level"] = level
        if sidechain_raw is not None:
            entry["sidechain"] = sidechain_raw
        clean_flat.append(entry)
    if pkg._routing_backend() is None:
        raise ValueError(f"{op}: mixer routing edits are not available in this build")
    return {"routes": clean_flat}


_MIXER_TRACK_FIELDS = frozenset({"name", "volume", "volume_db", "pan", "stereo_sep", "mute"})


def _validate_mixer_tracks_op(payload: dict[str, Any]) -> dict[str, Any]:
    raw = payload.get("mixer_tracks")
    if not isinstance(raw, dict) or not raw:
        raise ValueError("set_mixer_tracks: 'mixer_tracks' must be a non-empty {track: name | {name?, volume?, volume_db?, pan?, stereo_sep?, mute?}} object")
    clean: dict[str, str | dict[str, Any]] = {}
    for k, v in raw.items():
        if isinstance(k, bool):
            raise ValueError(f"set_mixer_tracks: track {k!r} must be a 0-based integer")
        try:
            idx = int(k)
        except (TypeError, ValueError):
            raise ValueError(f"set_mixer_tracks: track {k!r} must be a 0-based integer") from None
        if not 0 <= idx <= 500:
            raise ValueError(f"set_mixer_tracks: track {idx} must be 0..500")
        key_str = str(idx)
        if key_str in clean:
            raise ValueError(f"set_mixer_tracks: track {idx} is specified twice")
        if isinstance(v, str):
            clean[key_str] = v
            continue
        if not isinstance(v, dict):
            raise ValueError(f"set_mixer_tracks: mixer_tracks[{k!r}] must be a string name or dict")
        unknown = sorted(set(v) - _MIXER_TRACK_FIELDS)
        if unknown:
            raise ValueError(f"set_mixer_tracks: mixer_tracks[{k!r}] unexpected field(s) {unknown}; allowed: {sorted(_MIXER_TRACK_FIELDS)}")
        entry = {fk: fv for fk, fv in v.items() if fv is not None}
        if not entry:
            raise ValueError(f"set_mixer_tracks: mixer_tracks[{k!r}] must set at least one of name, volume, volume_db, pan, stereo_sep, mute")
        if "name" in entry and not isinstance(entry["name"], str):
            raise ValueError(f"set_mixer_tracks: mixer_tracks[{k!r}].name must be a string")
        if "mute" in entry and not isinstance(entry["mute"], bool):
            raise ValueError(f"set_mixer_tracks: mixer_tracks[{k!r}].mute must be true or false")
        clean[key_str] = entry
    from .. import flp_builder as _fb

    _fb._parse_mixer_tracks_spec(clean)
    return {"mixer_tracks": clean}


def _validate_op(
    op: str,
    payload: dict[str, Any],
    *,
    beats_per_bar: float = 4.0,
    target_version: tuple[int, ...] | None = None,
) -> dict[str, Any]:
    pkg = _pkg()
    supported = pkg.SUPPORTED_OPS
    if op not in supported:
        raise ValueError(f"Unknown op {op!r}. Supported: {', '.join(supported)}")
    allowed = supported[op]
    unknown = sorted(set(payload) - set(allowed))
    if unknown:
        raise ValueError(f"{op}: unexpected field(s) {unknown}; allowed: {list(allowed)}")
    if op == "set_tempo":
        tempo = payload.get("tempo")
        if isinstance(tempo, bool) or not isinstance(tempo, (int, float)) or not 10.0 <= float(tempo) <= 999.0:
            raise ValueError("set_tempo: 'tempo' must be a number between 10 and 999 BPM")
        return {"tempo": float(tempo)}
    if op == "set_metadata":
        meta = {k: v for k, v in payload.items() if v is not None}
        if not meta:
            raise ValueError("set_metadata: give at least one of title, author, genre")
        for k, v in meta.items():
            if not isinstance(v, str):
                raise ValueError(f"set_metadata: '{k}' must be a string")
        return meta
    if op == "set_track_names":
        names = payload.get("track_names")
        if not isinstance(names, dict) or not names:
            raise ValueError("set_track_names: 'track_names' must be a non-empty {track: name} object")
        out: dict[str, str] = {}
        for k, v in names.items():
            try:
                track = int(k)
            except (TypeError, ValueError):
                raise ValueError(f"set_track_names: track {k!r} must be an integer (1-based)") from None
            if track < 1 or not isinstance(v, str):
                raise ValueError(f"set_track_names: track {k!r} must be >= 1 with a string name")
            out[str(track)] = v
        return {"track_names": out}
    if op == "set_mixer_tracks":
        return _validate_mixer_tracks_op(payload)
    if op in ("graft_channel", "graft_mixer_chain"):
        return pkg._validate_graft_op(op, payload)
    if op == "add_automation_clip":
        return pkg._validate_automation_op(payload, beats_per_bar=beats_per_bar, target_version=target_version)
    if op in pkg.SURGICAL_OPS:
        return pkg.flp_writer.validate_edit_params(op, payload)
    if op == "set_mixer_routing":
        return pkg._validate_routing_op(payload)
    if op == "replace_sample":
        return _validate_replace_sample_op(payload)
    key = allowed[0]
    items = pkg._require_list_of_dicts(op, key, payload.get(key))
    if op == "add_patterns":
        for i, pat in enumerate(items):
            idx = pat.get("index")
            if isinstance(idx, bool) or not isinstance(idx, int) or idx < 1:
                raise ValueError(f"add_patterns: patterns[{i}].index must be an integer >= 1")
    return {key: items}


def _check_pattern_conflicts(base_info: dict[str, Any], patterns: list[dict[str, Any]] | None) -> None:
    if not patterns:
        return
    existing = {int(p["index"]) for p in base_info.get("patterns", [])}
    seen: set[int] = set()
    for pat in patterns:
        idx = int(pat["index"])
        if idx in existing:
            raise ValueError(f"Pattern {idx} already exists in the project; queue new patterns with unused indices")
        if idx in seen:
            raise ValueError(f"Pattern {idx} is queued twice")
        seen.add(idx)


def _summarize_ops(ops: list[dict[str, Any]]) -> tuple[dict[str, int], list[str]]:
    """Return `(counts_by_op, ordered_op_names)` for a transaction's queued ops."""
    counts: dict[str, int] = {}
    op_names: list[str] = []
    for item in ops:
        name = str(item.get("op") or "?") if isinstance(item, dict) else "?"
        op_names.append(name)
        counts[name] = counts.get(name, 0) + 1
    return counts, op_names


def _rehydrate_ops(
    raw_ops: Any,
    *,
    beats_per_bar: float,
    base_version: tuple[int, ...] | None,
) -> tuple[str, list[dict[str, Any]]]:
    """Decode, validate, and asset-guard persisted transaction ops.

    Returns ``('ok', clean_ops)``, ``('defer', [])``, or ``('drop', [])``.
    """
    pkg = _pkg()
    if not isinstance(raw_ops, list) or len(raw_ops) > pkg.MAX_OPS_PER_TRANSACTION:
        return "drop", []
    clean_ops: list[dict[str, Any]] = []
    deferred_by_op = False
    for item in raw_ops:
        if not isinstance(item, dict):
            return "drop", []
        op = item.get("op")
        raw_payload = item.get("payload")
        if not isinstance(op, str) or not isinstance(raw_payload, dict):
            return "drop", []
        try:
            payload = pkg._decode_json_safe(raw_payload)
            validated = pkg._validate_op(
                op,
                payload,
                beats_per_bar=beats_per_bar,
                target_version=base_version,
            )
        except ValueError:
            return "drop", []
        asset_status = pkg._check_op_asset_paths(op, validated)
        if asset_status == "ok" and op == "replace_sample":
            asset_status = pkg._check_rehydrated_asset_path(
                validated.get("sample_path"),
                purpose="replace_sample sample_path",
            )
        if asset_status == "drop":
            return "drop", []
        if asset_status == "defer":
            deferred_by_op = True
        clean_ops.append({"op": op, "payload": validated})
    if deferred_by_op:
        return "defer", []
    return "ok", clean_ops


def _apply_replace_sample_op(
    data: bytes,
    payload: dict[str, Any],
) -> tuple[bytes, dict[str, Any]]:
    """Swap an existing Sampler/Audio Clip channel's `ev 196` sample path in-place."""
    pkg = _pkg()
    channel = int(payload["channel"])
    new_path = str(payload["sample_path"]).strip()
    if not new_path or "\x00" in new_path or any(ord(c) < 0x20 for c in new_path):
        raise ValueError("replace_sample: 'sample_path' must be a valid path string")
    lower = new_path.casefold()
    if lower.startswith("%flstudio") or lower.startswith("%data%"):
        if _is_unsafe_fl_macro(new_path):
            raise ValueError(f"replace_sample: unsafe FL macro sample_path {new_path!r}")
    else:
        guarded = pkg.path_guard.guard_path(new_path, mode="read", purpose="replace_sample", allow_missing=False)
        new_path = str(guarded)

    raw = bytes(data)
    if len(raw) < 22 or raw[:4] != b"FLhd" or raw[14:18] != b"FLdt":
        raise ValueError("replace_sample: expected a valid FLhd/FLdt project")
    dt_len = struct.unpack_from("<I", raw, 18)[0]
    if 22 + dt_len != len(raw):
        raise ValueError("replace_sample: incomplete or inconsistent FLdt chunk")

    events = list(pkg.flp_parser._iter_raw_events(memoryview(raw)[22:]))
    version: tuple[int, ...] = ()
    for k, pl, _ in events:
        if k == 199:
            ver_text = bytes(pl).decode("cp1252", "replace").rstrip("\0")
            version = tuple(int(v) for v in re.findall(r"\d+", ver_text)[:3])
            break
    unicode_str = True if not version else version >= (11, 5)

    start_idx: int | None = None
    end_idx: int = len(events)
    for i, (k, pl, _) in enumerate(events):
        if k == 64:
            ch_id = int.from_bytes(pl, "little")
            if start_idx is not None:
                end_idx = i
                break
            if ch_id == channel:
                start_idx = i
        elif start_idx is not None and k in (65, 99, 204, 236, 225, 133):
            end_idx = i
            break
    if start_idx is None:
        raise ValueError(f"replace_sample: channel {channel} not found in project")

    ch_type: int | None = None
    has_ev234 = False
    ev196_idx: int | None = None
    ev135_idx: int | None = None
    old_path: str | None = None
    for i in range(start_idx + 1, end_idx):
        k, pl, _ = events[i]
        if k == 21:
            ch_type = int.from_bytes(pl, "little")
        elif k == 234:
            has_ev234 = True
        elif k == 196:
            ev196_idx = i
            old_path = pkg.flp_parser._string(pl, unicode_str)
        elif k == 135 and ev135_idx is None:
            ev135_idx = i

    if ch_type == 5 or has_ev234:
        raise ValueError(f"replace_sample: channel {channel} is an automation_clip, not a Sampler/Audio Clip")
    if ch_type == 2 and ev196_idx is None:
        raise ValueError(f"replace_sample: channel {channel} is a generator without a sample path")

    enc = pkg.flp_writer._encode_event
    s_enc = pkg.flp_writer._encode_string
    new_ev196 = enc(196, s_enc(new_path, unicode_str))

    out_body = bytearray()
    if ev196_idx is not None:
        for i, (_, _, raw_ev) in enumerate(events):
            out_body.extend(new_ev196 if i == ev196_idx else raw_ev)
    else:
        insert_at = ev135_idx if ev135_idx is not None else end_idx
        for i, (_, _, raw_ev) in enumerate(events):
            if i == insert_at:
                out_body.extend(new_ev196)
            out_body.extend(raw_ev)
        if insert_at == len(events):
            out_body.extend(new_ev196)

    rebuilt = raw[:18] + struct.pack("<I", len(out_body)) + bytes(out_body)
    checked = pkg.flp_parser._inspect(rebuilt)
    if not checked.get("ok"):
        raise ValueError(f"replace_sample: rebuilt project failed verification: {checked.get('error')}")
    return rebuilt, {
        "op": "replace_sample",
        "channel": channel,
        "old_sample_path": old_path,
        "sample_path": new_path,
    }
