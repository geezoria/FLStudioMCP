"""Offline copy-on-write `.flp` arrangement patcher, missing-asset auditor, and structural diff.

Preserves every untouched event (including plugin wrapper states and FL 26 extended `172`
events) byte-for-byte verbatim, refuses to overwrite the source `.flp` in place, and
re-parses the rebuilt buffer with `flp_parser._inspect()` before writing atomically.
"""

from __future__ import annotations

import os
import re
import struct
from pathlib import Path
from typing import Any

from .. import flp_parser, path_guard, paths
from . import _clips, _diff, _events, _notes
from ._clips import (
    _delete_clips_bytes,
    _duplicate_bytes,
    _move_clips_bytes,
    _norm_delete,
    _norm_duplicate,
    _norm_move,
    arrange_flp,
    delete_clips,
    duplicate_section,
    move_clips,
)
from ._diff import (
    _DIFF_LIST_CAP,
    _automation_summary,
    _diff_automation,
    _diff_automation_links,
    _diff_mixer_routing,
    _diff_mixer_slots,
    _diff_pattern_notes,
    _link_key,
    _marker_signatures,
    _note_key,
    _scan_project,
    diff_flp,
)
from ._events import (
    _BIG,
    _CHANNEL_CLIP_TAIL_16_24,
    _CLIP_FILTER_KEYS,
    _CLIP_UID_OFFSET,
    _DEFAULT_TAIL_16_32,
    _MARKER_BASE,
    _MARKER_GROUP_BOUNDARY,
    _MAX_MARKER_TICKS,
    _PATTERN_BASE,
    _PATTERN_CONTEXT_END,
    _arr_clips,
    _arr_markers,
    _arrangement_param,
    _atomic_write,
    _build_channel_clip,
    _build_marker_events,
    _build_pattern_clip,
    _clip_filters,
    _clip_matches,
    _clip_view,
    _detect_stride,
    _edit_arrangement,
    _encode_event,
    _encode_string,
    _expand_markers,
    _expand_placements,
    _filter_sets,
    _int_param,
    _int_set_param,
    _number_param,
    _ticks_per_bar,
    _version_of,
    _write_edit_file,
)
from ._notes import (
    _find_pattern,
    _norm_replace_notes,
    _norm_transpose,
    _pattern_note_payloads,
    _replace_notes_bytes,
    _replace_pattern_body,
    _transpose_bytes,
    decode_full_notes,
    replace_pattern_notes,
    transpose_pattern,
)

def _rebuild(data: bytes, body: bytes) -> bytes:
    if len(body) > flp_parser._MAX_BYTES:
        raise ValueError("Patched FLP exceeds the 256 MiB limit")
    return data[:18] + struct.pack("<I", len(body)) + body


def _verify(rebuilt: bytes) -> dict[str, Any]:
    info = flp_parser._inspect(rebuilt)
    if info.get("warnings"):
        raise ValueError(f"Round-trip verification warnings: {info['warnings']}")
    return info


# ---------------------------------------------------------------------------
# Surgical edit dispatch & validation
# ---------------------------------------------------------------------------

SURGICAL_OPS: tuple[str, ...] = (
    "move_clips",
    "delete_clips",
    "duplicate_section",
    "replace_pattern_notes",
    "transpose_pattern",
)

_EDIT_PARAMS: dict[str, tuple[tuple[str, ...], Any]] = {
    "move_clips": (("arrangement_index", *_CLIP_FILTER_KEYS, "delta_bars", "target_track", "delta_tracks"), _norm_move),
    "delete_clips": (("arrangement_index", *_CLIP_FILTER_KEYS), _norm_delete),
    "duplicate_section": (
        ("arrangement_index", "start_bar", "end_bar", "dest_bar", "repeats", "include_markers", "track"),
        _norm_duplicate,
    ),
    "replace_pattern_notes": (("pattern", "notes", "name"), _norm_replace_notes),
    "transpose_pattern": (("pattern", "semitones", "channel"), _norm_transpose),
}

_EDIT_APPLY = {
    "move_clips": _move_clips_bytes,
    "delete_clips": _delete_clips_bytes,
    "duplicate_section": _duplicate_bytes,
    "replace_pattern_notes": _replace_notes_bytes,
    "transpose_pattern": _transpose_bytes,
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
    return _write_edit_file(
        source_path,
        output_path,
        lambda data: apply_edit(data, op, params, beats_per_bar=beats_per_bar),
        beats_per_bar=beats_per_bar,
        overwrite=overwrite,
        dry_run=dry_run,
    )


# ---------------------------------------------------------------------------
# Offline `.flp` asset audit
# ---------------------------------------------------------------------------


def _guarded_asset_file(candidate: str | Path) -> Path | None:
    """Resolve `candidate` to an existing file, or None when missing or refused by `path_guard`.

    `.flp`/`.fst` files are untrusted input, so the guard runs before any `stat()`: a
    refused path (UNC share, sensitive directory, outside ``FLMCP_ALLOWED_DIRS``) is
    reported as missing without touching the disk or the network.
    """
    text = os.fspath(candidate)
    if text.replace("/", "\\").startswith("\\??\\"):
        return None  # NT object-manager prefix: Windows opens `\??\UNC\host\share` over SMB
    if text.startswith("~"):
        return None  # `guard_path` would expand it to a home folder; FL Studio doesn't
    try:
        guarded = path_guard.guard_path(
            candidate, mode="read", purpose="embedded project asset", allow_missing=True
        )
        return guarded if guarded.is_file() else None
    except (OSError, RuntimeError, ValueError):
        return None


def _resolve_asset_path(raw: str, project_dir: Path, extra_dirs: list[Path]) -> Path | None:
    """Resolve an asset path stored in a project, expanding only FL Studio's own path macros.

    OS environment variables (``%API_KEY%``, ``$HOME``) stay literal.
    """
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
        return Path(raw_path.replace("\\", "/") if os.sep != "\\" else raw_path)

    expanded = text
    for token, target in replacements.items():
        if token.casefold() in expanded.casefold() and target:
            expanded = re.sub(re.escape(token), lambda _: target, expanded, flags=re.IGNORECASE)
    cand = _to_path(expanded)
    if (hit := _guarded_asset_file(cand)) is not None:
        return hit
    if "%flstudiofactorydata%" in text.casefold() and install:
        alt_f = re.sub(
            re.escape("%FLStudioFactoryData%"),
            lambda _: str(install / "Data" / "Patches"),
            text,
            flags=re.IGNORECASE,
        )
        if (hit := _guarded_asset_file(_to_path(alt_f))) is not None:
            return hit
    if "%flstudiouserdata%" in text.casefold():
        alt = re.sub(re.escape("%FLStudioUserData%"), lambda _: str(udd / "FL Studio"), text, flags=re.IGNORECASE)
        if (hit := _guarded_asset_file(_to_path(alt))) is not None:
            return hit
    if not cand.is_absolute():
        if (hit := _guarded_asset_file(project_dir / cand)) is not None:
            return hit
    # Search optional user folders and sibling folder by filename.
    filename = Path(expanded.replace("\\", "/")).name
    if filename:
        search_roots = [project_dir, *extra_dirs]
        if install:
            search_roots.append(install / "Data" / "Patches")
        for root in search_roots:
            if (hit := _guarded_asset_file(root / filename)) is not None:
                return hit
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
        if ch.get("kind") != "automation_clip" and ch.get("mixer_track") in (None, 0):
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


__all__ = [
    "SURGICAL_OPS",
    "_BIG",
    "_CHANNEL_CLIP_TAIL_16_24",
    "_CLIP_FILTER_KEYS",
    "_CLIP_UID_OFFSET",
    "_DEFAULT_TAIL_16_32",
    "_DIFF_LIST_CAP",
    "_EDIT_APPLY",
    "_EDIT_PARAMS",
    "_MARKER_BASE",
    "_MARKER_GROUP_BOUNDARY",
    "_MAX_MARKER_TICKS",
    "_PATTERN_BASE",
    "_PATTERN_CONTEXT_END",
    "_arr_clips",
    "_arr_markers",
    "_arrangement_param",
    "_atomic_write",
    "_automation_summary",
    "_build_channel_clip",
    "_build_marker_events",
    "_build_pattern_clip",
    "_clip_filters",
    "_clip_matches",
    "_clip_view",
    "_clips",
    "_delete_clips_bytes",
    "_detect_stride",
    "_diff",
    "_diff_automation",
    "_diff_automation_links",
    "_diff_mixer_routing",
    "_diff_mixer_slots",
    "_diff_pattern_notes",
    "_duplicate_bytes",
    "_edit_arrangement",
    "_edit_file",
    "_encode_event",
    "_encode_string",
    "_events",
    "_expand_markers",
    "_expand_placements",
    "_filter_sets",
    "_find_pattern",
    "_int_param",
    "_int_set_param",
    "_link_key",
    "_marker_signatures",
    "_move_clips_bytes",
    "_norm_delete",
    "_norm_duplicate",
    "_norm_move",
    "_norm_replace_notes",
    "_norm_transpose",
    "_note_key",
    "_notes",
    "_number_param",
    "_pattern_note_payloads",
    "_rebuild",
    "_replace_notes_bytes",
    "_replace_pattern_body",
    "_resolve_asset_path",
    "_scan_project",
    "_ticks_per_bar",
    "_transpose_bytes",
    "_verify",
    "_version_of",
    "apply_edit",
    "arrange_flp",
    "audit_flp",
    "decode_full_notes",
    "delete_clips",
    "diff_flp",
    "duplicate_section",
    "edit_param_names",
    "flp_parser",
    "move_clips",
    "paths",
    "replace_pattern_notes",
    "transpose_pattern",
    "validate_edit_params",
]
