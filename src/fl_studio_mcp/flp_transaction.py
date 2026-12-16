"""Batched `.flp` transactions and a per-project version store ("Git for Beats").

Two speeds:

* **Fast:** `queue()` only records structural operations in memory. Nothing touches
  disk.
* **Slow:** `preview()` compiles the queue against a snapshot of the project into a
  temporary folder and diffs it. Additive ops (channels, patterns, clips, markers...)
  are folded into one `flp_builder.build_flp` call; the surgical edits
  (`SURGICAL_OPS`: move, delete or duplicate clips, replace or transpose pattern
  notes) and mixer routing then apply to that result, in queue order. `commit()` compiles again, verifies the result by
  re-parsing it, archives the old and new versions, and replaces the project file
  atomically, unless the user changed the project in the meantime.

Versions live next to the project in `<project dir>/.flmcp/versions/<stem>/`:
`manifest.json` plus immutable `v0001_<sha>.flp`, `v0002_<sha>.flp`... files. A
rollback restores an archived version and records itself in the manifest, archiving
the current file first when no version holds it, so a rollback can be undone.

`resolve_live_project_path()` finds the file behind FL's window only when the title,
FL's recent-projects list and (optionally) the save time agree. It never guesses a
path for an unsaved project.

Pure stdlib plus the offline FLP modules. Never prints to stdout.
"""

from __future__ import annotations

import base64
import contextlib
import copy
import datetime as _dt
import hashlib
import inspect
import json
import logging
import math
import os
import re
import stat
import sys
import tempfile
import threading
import time
import uuid
from collections.abc import Callable, Iterator
from dataclasses import dataclass, field
from pathlib import Path, PureWindowsPath
from typing import Any

from . import flp_builder, flp_parser, flp_writer, path_guard, paths, state_store

log = logging.getLogger(__name__)

STORE_DIRNAME = ".flmcp"
MANIFEST_NAME = "manifest.json"
MANIFEST_SCHEMA = 1
MAX_PENDING_TRANSACTIONS = 16
MAX_OPS_PER_TRANSACTION = 500
PENDING_TX_TTL_SEC = 24 * 60 * 60
_TX_STATE_NAMESPACE = "transactions"
_BYTES_B64_KEY = "__flmcp_bytes_b64__"
_FL_MACRO_PREFIX_RE = re.compile(r"^%(?:FLStudio[A-Za-z0-9_]*|Data)%(?:[/\\]|$)", re.IGNORECASE)


def _encode_json_safe(value: Any) -> Any:
    """Recursively encode raw bytes into a tagged JSON-safe dict for state_store persistence."""
    if isinstance(value, (bytes, bytearray, memoryview)):
        return {_BYTES_B64_KEY: base64.b64encode(bytes(value)).decode("ascii")}
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, dict):
        return {k: _encode_json_safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_encode_json_safe(v) for v in value]
    return value


def _decode_json_safe(value: Any) -> Any:
    """Invert ``_encode_json_safe`` recursively, restoring exact ``bytes`` payloads."""
    if isinstance(value, dict):
        if len(value) == 1 and _BYTES_B64_KEY in value:
            raw = value[_BYTES_B64_KEY]
            if not isinstance(raw, str):
                raise ValueError("Invalid base64 bytes marker in persisted transaction")
            try:
                return base64.b64decode(raw.encode("ascii"), validate=True)
            except (ValueError, UnicodeEncodeError) as exc:
                raise ValueError(f"Invalid base64 bytes payload in persisted transaction: {exc}") from exc
        return {k: _decode_json_safe(v) for k, v in value.items()}
    if isinstance(value, list):
        return [_decode_json_safe(v) for v in value]
    return value


def _check_rehydrated_asset_path(raw: Any, *, purpose: str) -> str:
    """Validate an asset path inside a rehydrated op. Returns ``'ok' | 'defer' | 'drop'``."""
    if raw is None:
        return "ok"
    if not isinstance(raw, (str, os.PathLike)):
        return "drop"
    text = os.fspath(raw)
    if not text.strip():
        return "ok"
    stripped = text.strip()
    lower = stripped.casefold()
    if lower.startswith("%flstudio") or lower.startswith("%data%"):
        if "\x00" in text or any(ord(ch) < 0x20 for ch in text):
            return "drop"
        if not _FL_MACRO_PREFIX_RE.match(stripped):
            return "drop"
        if ":" in stripped or "\\\\" in stripped or "//" in stripped:
            return "drop"
        if any(seg == ".." for seg in re.split(r"[/\\]", stripped)):
            return "drop"
        return "ok"
    try:
        path_guard.guard_path(text, mode="read", purpose=purpose, allow_missing=True)
    except ValueError as exc:
        log.debug("Deferring persisted transaction op %s blocked by path_guard: %s", purpose, exc)
        return "defer"
    return "ok"


def _check_op_asset_paths(op: str, payload: dict[str, Any]) -> str:
    """Validate any ``patch_path``/``sample_path`` referenced by a rehydrated op."""
    outcomes: list[str] = []
    if op in ("graft_channel", "graft_mixer_chain"):
        if payload.get("patch_path") is not None:
            outcomes.append(_check_rehydrated_asset_path(payload["patch_path"], purpose=f"{op} patch_path"))
        graft = payload.get("patch_graft")
        if isinstance(graft, dict) and graft.get("sample_path") is not None:
            outcomes.append(_check_rehydrated_asset_path(graft["sample_path"], purpose=f"{op} sample_path"))
    elif op == "add_channels":
        for ch in payload.get("channels") or ():
            if not isinstance(ch, dict):
                continue
            if ch.get("patch_path") is not None:
                outcomes.append(_check_rehydrated_asset_path(ch["patch_path"], purpose="channel patch_path"))
            if ch.get("sample_path") is not None:
                outcomes.append(_check_rehydrated_asset_path(ch["sample_path"], purpose="channel sample_path"))
            graft = ch.get("patch_graft")
            if isinstance(graft, dict) and graft.get("sample_path") is not None:
                outcomes.append(_check_rehydrated_asset_path(graft["sample_path"], purpose="channel sample_path"))
    if "drop" in outcomes:
        return "drop"
    if "defer" in outcomes:
        return "defer"
    return "ok"

UNSAVED_HINT = (
    "Save the project once in FL Studio (Ctrl+S / Cmd+S) so it has a real .flp path on disk, then retry."
)
AMBIGUOUS_HINT = "Multiple recent .flp files share this filename; pass project_path explicitly."

SUPPORTED_OPS: dict[str, tuple[str, ...]] = {
    "set_tempo": ("tempo",),
    "set_metadata": ("title", "author", "genre"),
    "add_channels": ("channels",),
    "add_patterns": ("patterns",),
    "add_placements": ("placements",),
    "replace_clips": ("placements",),
    "add_markers": ("markers",),
    "set_track_names": ("track_names",),
    # Patch Mine: a generator channel carrying a plugin state from a .fst/.flp.
    "graft_channel": ("patch_path", "patch_graft", "patch_channel_index", "allow_newer",
                      "name", "mixer_track", "color"),
    # Patch Mine: replace one mixer track's FX slots (0 = Master) with a preset's chain.
    "graft_mixer_chain": ("mixer_track", "patch_path", "patch_graft", "source_mixer_track", "allow_newer"),
    # An Automation Clip channel (ev 234 envelope), optionally placed and linked (ev 227/230).
    "add_automation_clip": ("name", "points", "color", "track", "start_bar", "target", "formula"),
    # Surgical edits of what the project already holds (flp_writer.apply_edit).
    **{op: flp_writer.edit_param_names(op) for op in flp_writer.SURGICAL_OPS},
    # Rewire mixer sends/buses/sidechains via flp_routing (supports flat routes or per-track shape).
    "set_mixer_routing": ("mixer_track", "routes", "replace"),
}
SURGICAL_OPS: tuple[str, ...] = flp_writer.SURGICAL_OPS
# Ops applied to the built project bytes after the additive build, in queue order.
_POST_BUILD_OPS = frozenset((*SURGICAL_OPS, "set_mixer_routing"))

_FL_KEY_RE = re.compile(r"^FL Studio \d+$", re.IGNORECASE)
# Only the program segment of a window title ("FL Studio", "FL Studio 2026", "FL Studio 21.2.3").
_FL_TITLE_SEGMENT_RE = re.compile(r"^FL Studio(?:\s+\d+(?:\.\d+)*)?$", re.IGNORECASE)
# The only names `_archive()` ever writes: `v0001_<10 hex of the SHA-256>.flp`.
_ARCHIVE_NAME_RE = re.compile(r"^v\d{4,6}_[0-9a-f]{10}\.flp$")
_VERSION_ID_RE = re.compile(r"^v?(\d{1,6})$", re.IGNORECASE)


# ---------------------------------------------------------------------------
# Live project path resolution
# ---------------------------------------------------------------------------


def _case_insensitive_fs() -> bool:
    return sys.platform in ("win32", "darwin")


def _same_name(a: str, b: str) -> bool:
    return a.casefold() == b.casefold() if _case_insensitive_fs() else a == b


def parse_fl_window_title(title: str) -> str | None:
    """The `.flp` file name shown in FL's main window title, or None.

    Accepts `"MyBeat.flp - FL Studio 2026"` and `"FL Studio 2026 - MyBeat.flp"` (a
    trailing `*` modified marker is ignored). Returns None for empty titles,
    `Untitled` projects and titles without a `.flp` name.
    """
    if not isinstance(title, str):
        return None
    text = title.strip()
    if not text:
        return None
    parts = [p.strip() for p in text.split(" - ")]
    kept = [p for p in parts if p and not _FL_TITLE_SEGMENT_RE.match(p.strip("*").strip())]
    if not kept:
        return None
    name = " - ".join(kept).strip().strip("*").strip()
    name = PureWindowsPath(name).name if ("\\" in name or "/" in name) else name
    if not name.casefold().endswith(".flp") or len(name) <= 4:
        return None
    stem = name[:-4].strip()
    if not stem or stem.casefold() == "untitled":
        return None
    return name


def _mru_sort_key(value_name: str) -> tuple[int, int, str]:
    digits = re.sub(r"\D", "", value_name)
    if digits:
        return (0, int(digits), value_name.casefold())
    return (1, 0, value_name.casefold())


def _ordered_mru_paths(values: dict[str, str]) -> list[str]:
    """MRU values sorted newest first (FL numbers them 0 = most recent)."""
    out: list[str] = []
    for name in sorted(values, key=_mru_sort_key):
        raw = values[name]
        if isinstance(raw, str) and raw.strip().casefold().endswith(".flp"):
            out.append(os.path.expandvars(raw.strip()))
    return out


def _windows_mru_groups() -> list[tuple[int, list[str]]]:
    """`(FL version rank, MRU paths)` per FL Studio registry key, newest FL version first."""
    import winreg

    groups: list[tuple[tuple[int, str], list[str]]] = []
    try:
        root = winreg.OpenKey(winreg.HKEY_CURRENT_USER, r"Software\Image-Line")
    except OSError:
        return []
    with root:
        index = 0
        names: list[str] = []
        while True:
            try:
                names.append(winreg.EnumKey(root, index))
            except OSError:
                break
            index += 1
        for fl_name in names:
            if not _FL_KEY_RE.match(fl_name):
                continue
            for sub in ("MRU", "MRU List"):
                try:
                    key = winreg.OpenKey(root, f"{fl_name}\\{sub}")
                except OSError:
                    continue
                values: dict[str, str] = {}
                with key:
                    i = 0
                    while True:
                        try:
                            vname, vdata, _vtype = winreg.EnumValue(key, i)
                        except OSError:
                            break
                        if isinstance(vdata, str):
                            values[vname] = vdata
                        i += 1
                groups.append((paths.fl_version_sort_key(fl_name), _ordered_mru_paths(values)))
    groups.sort(key=lambda g: g[0], reverse=True)
    return [(key[0], mru) for key, mru in groups]


def _windows_mru_values() -> list[list[str]]:
    return [mru for _rank, mru in _windows_mru_groups()]


def _mac_mru_groups(reg_xml: Path) -> list[tuple[int, list[str]]]:
    """`(FL version rank, MRU paths)` per FL Studio key of a `reg.xml`, newest FL version first."""
    import xml.etree.ElementTree as ET

    from . import mac_reg

    if not reg_xml.is_file():
        return []
    try:
        tree = ET.parse(reg_xml)
    except (OSError, ET.ParseError):
        return []
    il_node = mac_reg._find_image_line_node(tree.getroot())
    if il_node is None:
        return []
    groups: list[tuple[int, list[str]]] = []
    for _ver, fl_name, fl_node in mac_reg._fl_version_nodes(il_node):  # newest first
        for sub in ("MRU", "MRU List"):
            key = mac_reg._find_child_key(fl_node, sub)
            if key is not None:
                groups.append((paths.fl_version_sort_key(fl_name)[0], _ordered_mru_paths(mac_reg._get_values(key))))
    return groups


def _mac_mru_values(reg_xml: Path) -> list[list[str]]:
    return [mru for _rank, mru in _mac_mru_groups(reg_xml)]


def _recent_mru_entries(*, reg_xml: str | Path | None = None) -> list[tuple[Path, frozenset[int]]]:
    """Every distinct recent `.flp`, with the FL version ranks whose MRU lists name it.

    Same order as `recent_flp_paths()`: newest FL version first, most recent entry first.
    """
    groups: list[tuple[int, list[str]]] = []
    try:
        if reg_xml is not None:
            groups = _mac_mru_groups(Path(reg_xml).expanduser())
        elif sys.platform == "win32":
            groups = _windows_mru_groups()
        elif sys.platform == "darwin":
            from .mac_reg import reg_xml_path

            groups = _mac_mru_groups(reg_xml_path())
    except Exception as exc:  # registry quirks must never break the caller
        log.debug("Reading FL's MRU list failed: %s", exc)
        return []
    order: list[str] = []
    found: dict[str, tuple[Path, set[int]]] = {}
    for rank, group in groups:
        for raw in group:
            key = os.path.normpath(raw).replace("\\", "/")
            if _case_insensitive_fs():
                key = key.casefold()
            if key not in found:
                found[key] = (Path(raw), set())
                order.append(key)
            found[key][1].add(rank)
    return [(found[key][0], frozenset(found[key][1])) for key in order]


def _title_fl_rank(window_title: str) -> int | None:
    """The FL version rank named in a window title (`"FL Studio 2026"` and `"FL Studio 26"` -> 2026)."""
    for part in str(window_title).split(" - "):
        text = part.strip().strip("*").strip()
        if re.fullmatch(r"FL Studio\s*\d+", text, re.IGNORECASE):
            return paths.fl_version_sort_key(text)[0]
    return None


def recent_flp_paths(*, reg_xml: str | Path | None = None) -> list[Path]:
    """FL Studio's recent-project list, newest FL version first, most recent entry first.

    Windows reads `HKCU\\Software\\Image-Line\\FL Studio <N>\\MRU` (FL 2026 writes
    values `0`, `1`... with `0` the newest; `MRU List` is accepted too). macOS reads
    the same keys from `reg.xml`. Pass `reg_xml` to read a specific `reg.xml` on any
    platform. Entries are not checked for existence.
    """
    return [path for path, _ranks in _recent_mru_entries(reg_xml=reg_xml)]


def _unsaved(reason: str, **extra: Any) -> dict[str, Any]:
    return {"ok": False, "error": "unsaved_project", "reason": reason, "hint": UNSAVED_HINT, **extra}


def resolve_live_project_path(
    *,
    window_title: str,
    recent_paths: list[Path] | None = None,
    expected_save_ts: float | None = None,
    max_mtime_skew_sec: float = 15.0,
) -> dict[str, Any]:
    """The saved `.flp` behind FL's window, only when every signal agrees.

    The title must name a `.flp`, and FL's recent-projects lists must hold exactly one
    existing file with that name (case-insensitive on Windows/macOS). When the title
    names an FL version ("FL Studio 2026") and that version's list has the name, only
    its entries count. `expected_save_ts` (epoch seconds) must be within
    `max_mtime_skew_sec` of the file's mtime, and it picks the file when several share
    the name. Returns `error="unsaved_project"` when nothing fits and
    `error="ambiguous_project"` (with `candidates`) when several files still do: this
    never guesses between same-named projects.
    """
    name = parse_fl_window_title(window_title)
    if name is None:
        return _unsaved("no_saved_project_in_window_title", window_title=window_title)
    if expected_save_ts is not None and (
        not isinstance(max_mtime_skew_sec, (int, float)) or max_mtime_skew_sec < 0
    ):
        raise ValueError("max_mtime_skew_sec must be >= 0")
    entries: list[tuple[Path, frozenset[int]]]
    if recent_paths is None:
        entries = _recent_mru_entries()
    else:
        entries = [(Path(p), frozenset()) for p in recent_paths]

    matches: list[tuple[int, Path, frozenset[int]]] = []
    for i, (candidate, ranks) in enumerate(entries):
        cand_name = PureWindowsPath(str(candidate)).name if sys.platform == "win32" else candidate.name
        if _same_name(cand_name, name):
            matches.append((i, candidate, ranks))
    if not matches:
        return _unsaved("not_in_recent_projects", window_title=window_title, project_name=name)
    title_rank = _title_fl_rank(window_title)
    if title_rank is not None:
        same_version = [m for m in matches if title_rank in m[2]]
        if same_version:  # the FL that shows this title wrote these entries
            matches = same_version

    # FL lists the newest first: matches[0] is the one FL last touched.
    existing: list[tuple[int, Path, float]] = []  # (mru rank, resolved path, mtime)
    seen: set[str] = set()
    newest_missing = False
    for pos, (rank, candidate, _ranks) in enumerate(matches):
        try:
            resolved = candidate.expanduser().resolve()
            st = resolved.stat()
            is_file = resolved.is_file()
        except (OSError, ValueError):  # ValueError: a NUL byte in a registry MRU entry
            is_file = False
        if not is_file:
            newest_missing = newest_missing or pos == 0
            continue
        key = str(resolved).casefold() if _case_insensitive_fs() else str(resolved)
        if key in seen:
            continue
        seen.add(key)
        existing.append((rank, resolved, st.st_mtime))
    if not existing:
        return _unsaved("recent_project_missing_on_disk", project_name=name, candidate=str(matches[0][1]))

    chosen: tuple[int, Path, float] | None = None
    if expected_save_ts is not None:
        want = float(expected_save_ts)
        near = [e for e in existing if abs(e[2] - want) <= max_mtime_skew_sec]
        if not near:
            _rank, resolved, mtime = existing[0]
            return _unsaved(
                "mtime_skew",
                project_name=name,
                candidate=str(resolved),
                mtime=mtime,
                expected_save_ts=want,
                skew_sec=round(abs(mtime - want), 3),
            )
        if len(near) == 1:
            chosen = near[0]
        else:
            existing = near
    elif newest_missing:
        # The entry FL touched last is gone; an older same-named file is not proof of anything.
        return _unsaved("recent_project_missing_on_disk", project_name=name, candidate=str(matches[0][1]))
    elif len(existing) == 1:
        chosen = existing[0]
    if chosen is None:
        return {
            "ok": False,
            "error": "ambiguous_project",
            "project_name": name,
            "window_title": window_title,
            "candidates": [str(e[1]) for e in existing],
            "hint": AMBIGUOUS_HINT,
        }
    rank, resolved, mtime = chosen
    return {
        "ok": True,
        "path": str(resolved),
        "project_name": name,
        "window_title": window_title,
        "mru_rank": rank,
        "mtime": mtime,
    }


# ---------------------------------------------------------------------------
# Small file helpers
# ---------------------------------------------------------------------------


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _atomic_write_bytes(path: Path, data: bytes) -> None:
    """Write via a temp file in the same folder, fsync, then `os.replace`.

    On POSIX a replaced file keeps its permission bits (`mkstemp` creates 0600 files).
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    mode: int | None = None
    if os.name != "nt":
        with contextlib.suppress(OSError):
            mode = stat.S_IMODE(os.stat(path).st_mode)
    fd, tmp = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".flmcp-tmp", dir=str(path.parent))
    try:
        with os.fdopen(fd, "wb") as fh:
            fh.write(data)
            fh.flush()
            os.fsync(fh.fileno())
        if mode is not None:
            os.chmod(tmp, mode)
        os.replace(tmp, path)
    except BaseException:
        with contextlib.suppress(OSError):
            os.unlink(tmp)
        raise


def _atomic_write_json(path: Path, obj: Any) -> None:
    _atomic_write_bytes(path, (json.dumps(obj, indent=2, ensure_ascii=False) + "\n").encode("utf-8"))


def _now_iso() -> str:
    return _dt.datetime.now(_dt.timezone.utc).isoformat(timespec="seconds")


def _safe_stem(stem: str) -> str:
    cleaned = re.sub(r"[^A-Za-z0-9._-]+", "_", stem).strip("._")
    return (cleaned or "project")[:64]


def _hide_on_windows(path: Path) -> None:
    if sys.platform != "win32":
        return
    try:
        import ctypes

        FILE_ATTRIBUTE_HIDDEN = 0x2
        ctypes.windll.kernel32.SetFileAttributesW(str(path), FILE_ATTRIBUTE_HIDDEN)  # type: ignore[attr-defined]
    except Exception:
        pass


def _project_file(project_path: str | Path) -> Path:
    p = Path(project_path).expanduser().resolve()
    if p.suffix.lower() != ".flp":
        raise ValueError(f"Expected a .flp project path, got {p}")
    return p


def store_dir(project_path: str | Path) -> Path:
    """`<project dir>/.flmcp/versions/<safe stem>_<hash12>/` for a project (collision-free)."""
    p = _project_file(project_path)
    digest = _sha256_bytes(p.name.casefold().encode("utf-8"))[:12]
    return p.parent / STORE_DIRNAME / "versions" / f"{_safe_stem(p.stem)[:48]}_{digest}"


# ---------------------------------------------------------------------------
# Transactions
# ---------------------------------------------------------------------------


@dataclass
class _Transaction:
    tx_id: str
    path: Path
    label: str
    base_sha256: str
    base_mtime_ns: int
    base_bytes: bytes
    beats_per_bar: float
    created: str
    created_at: float = field(default_factory=time.time)
    base_version: tuple[int, ...] | None = None
    ops: list[dict[str, Any]] = field(default_factory=list)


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
    path = payload.get("patch_path")
    graft = payload.get("patch_graft")
    if (path is None) == (graft is None):
        raise ValueError(f"{op}: give exactly one of 'patch_path' or 'patch_graft'")
    if path is not None and (not isinstance(path, (str, os.PathLike)) or not str(path).strip()):
        raise ValueError(f"{op}: 'patch_path' must be a path to a .fst or .flp file")
    if graft is not None and (not isinstance(graft, dict) or graft.get("ok") is False):
        raise ValueError(f"{op}: 'patch_graft' must be a successful Patch Mine graft object")
    allow_newer = payload.get("allow_newer", False)
    if not isinstance(allow_newer, bool):
        raise ValueError(f"{op}: 'allow_newer' must be true or false")
    out: dict[str, Any] = {"allow_newer": allow_newer}
    if path is not None:
        out["patch_path"] = str(path)
    else:
        out["patch_graft"] = dict(graft)
    if op == "graft_channel":
        if graft is not None and not graft.get("ev213"):
            raise ValueError("graft_channel: 'patch_graft' must come from extract_channel_graft")
        index = _optional_int(op, "patch_channel_index", payload.get("patch_channel_index"), 0, 0xFFFF)
        if index is not None:
            out["patch_channel_index"] = index
        mixer_track = _optional_int(op, "mixer_track", payload.get("mixer_track"), 0, 500)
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
    mixer_track = _optional_int(op, "mixer_track", payload.get("mixer_track"), 0, 125)
    if mixer_track is None:
        raise ValueError("graft_mixer_chain: 'mixer_track' (0 = Master) is required")
    out["mixer_track"] = mixer_track
    source = _optional_int(op, "source_mixer_track", payload.get("source_mixer_track"), 0, 126)
    if source is not None:
        out["source_mixer_track"] = source
    return out


def _validate_automation_op(
    payload: dict[str, Any],
    *,
    beats_per_bar: float = 4.0,
    target_version: tuple[int, ...] | None = None,
) -> dict[str, Any]:
    op = "add_automation_clip"
    points = _require_list_of_dicts(op, "points", payload.get("points"))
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
    track = _optional_int(op, "track", payload.get("track"), 1, 500)
    start_bar = payload.get("start_bar")
    if start_bar is not None:
        if isinstance(start_bar, bool) or not isinstance(start_bar, (int, float)) \
                or not math.isfinite(start_bar) or start_bar < 1.0:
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
        if not flp_builder.automation_target_supported():
            raise ValueError(f"{op}: 'target' (linking the clip to a parameter) is not available in this build")
        out["target"] = dict(target)
    if formula is not None:
        if target is None:
            raise ValueError(f"{op}: 'formula' requires 'target'")
        if not isinstance(formula, str):
            raise ValueError(f"{op}: 'formula' must be a string")
        out["formula"] = formula
    # Encode once now so bad points or bad link targets fail at queue time, not at commit.
    from . import flp_automation

    flp_automation.encode_automation_envelope(points, beats_per_bar=beats_per_bar)
    if target is not None:
        link_target = dict(target)
        if formula is not None:
            link_target["formula"] = formula
        flp_automation.encode_automation_link(0, link_target, target_version=target_version)
    return out


def _routing_backend() -> Callable[..., Any] | None:
    """`flp_routing.apply_mixer_routing` when this build ships it, else None."""
    try:
        from . import flp_routing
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
        if isinstance(level_raw, bool) or not isinstance(level_raw, (int, float)) \
                or not math.isfinite(level_raw) or not 0.0 <= float(level_raw) <= 1.0:
            raise ValueError(f"{op}: routes[{idx}].level must be a number 0..1")
        level = float(level_raw)
    if sidechain_raw is True:
        if enabled_raw is False:
            raise ValueError(f"{op}: routes[{idx}]: sidechain=True cannot be combined with enabled=False")
        if level is not None and level != 0.0:
            raise ValueError(f"{op}: routes[{idx}]: sidechain=True requires level=0.0 (or omitted)")
    return enabled_raw, level, sidechain_raw


def _validate_routing_op(payload: dict[str, Any]) -> dict[str, Any]:
    op = "set_mixer_routing"
    has_track = payload.get("mixer_track") is not None
    if has_track:
        mixer_track = _optional_int(op, "mixer_track", payload.get("mixer_track"), 0, 510)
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
            routes = _require_list_of_dicts(op, "routes", raw_routes)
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
            to_val = _optional_int(op, f"routes[{i}].to", route.get("to"), 0, 510) if has_to else None
            dst_val = _optional_int(op, f"routes[{i}].dst", route.get("dst"), 0, 510) if has_dst else None
            if to_val is not None and dst_val is not None and to_val != dst_val:
                raise ValueError(f"{op}: routes[{i}] gives conflicting 'to' ({to_val}) and 'dst' ({dst_val})")
            dest = to_val if to_val is not None else dst_val
            assert dest is not None
            if dest == mixer_track:
                raise ValueError(f"{op}: routes[{i}] sends mixer track {mixer_track} to itself")
            if dest in seen:
                raise ValueError(f"{op}: routes[{i}] repeats destination {dest}")
            seen.add(dest)
            enabled_raw, level, sidechain_raw = _validate_route_flags(op, i, route)
            entry: dict[str, Any] = {"to": dest} if has_to else {"dst": dest}
            if enabled_raw is not None:
                entry["enabled"] = enabled_raw
            if level is not None:
                entry["level"] = level
            if sidechain_raw is not None:
                entry["sidechain"] = sidechain_raw
            clean_routes.append(entry)
        if _routing_backend() is None:
            raise ValueError(f"{op}: mixer routing edits are not available in this build")
        return {"mixer_track": mixer_track, "routes": clean_routes, "replace": replace}

    # Flat flp_routing shape: {"routes": [{"src", "dst", "enabled"?, "level"?, "sidechain"?}]}
    replace_raw = payload.get("replace")
    if replace_raw is not None:
        if not isinstance(replace_raw, bool):
            raise ValueError(f"{op}: 'replace' must be true or false")
        if replace_raw:
            raise ValueError(f"{op}: 'replace=True' requires 'mixer_track'")
    routes = _require_list_of_dicts(op, "routes", payload.get("routes"))
    clean_flat: list[dict[str, Any]] = []
    for i, route in enumerate(routes):
        unknown = sorted(set(route) - {"src", "dst", "enabled", "level", "sidechain"})
        if unknown:
            raise ValueError(
                f"{op}: routes[{i}] has unexpected field(s) {unknown}; "
                "allowed: ['src', 'dst', 'enabled', 'level', 'sidechain']"
            )
        src = _optional_int(op, f"routes[{i}].src", route.get("src"), 0, 510)
        if src is None:
            raise ValueError(f"{op}: routes[{i}].src is required (or pass top-level 'mixer_track')")
        if src == 0:
            raise ValueError(f"{op}: routes[{i}]: cannot route Master track (0) to another mixer track")
        dst = _optional_int(op, f"routes[{i}].dst", route.get("dst"), 0, 510)
        if dst is None:
            raise ValueError(f"{op}: routes[{i}].dst (destination mixer track, 0 = Master) is required")
        if src == dst:
            raise ValueError(f"{op}: routes[{i}] sends mixer track {src} to itself")
        enabled_raw, level, sidechain_raw = _validate_route_flags(op, i, route)
        entry = {"src": src, "dst": dst}
        if enabled_raw is not None:
            entry["enabled"] = enabled_raw
        if level is not None:
            entry["level"] = level
        if sidechain_raw is not None:
            entry["sidechain"] = sidechain_raw
        clean_flat.append(entry)
    if _routing_backend() is None:
        raise ValueError(f"{op}: mixer routing edits are not available in this build")
    return {"routes": clean_flat}


def _validate_op(
    op: str,
    payload: dict[str, Any],
    *,
    beats_per_bar: float = 4.0,
    target_version: tuple[int, ...] | None = None,
) -> dict[str, Any]:
    if op not in SUPPORTED_OPS:
        raise ValueError(f"Unknown op {op!r}. Supported: {', '.join(SUPPORTED_OPS)}")
    allowed = SUPPORTED_OPS[op]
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
    if op in ("graft_channel", "graft_mixer_chain"):
        return _validate_graft_op(op, payload)
    if op == "add_automation_clip":
        return _validate_automation_op(payload, beats_per_bar=beats_per_bar, target_version=target_version)
    if op in SURGICAL_OPS:
        return flp_writer.validate_edit_params(op, payload)
    if op == "set_mixer_routing":
        return _validate_routing_op(payload)
    key = allowed[0]
    items = _require_list_of_dicts(op, key, payload.get(key))
    if op == "add_patterns":
        for i, pat in enumerate(items):
            idx = pat.get("index")
            if isinstance(idx, bool) or not isinstance(idx, int) or idx < 1:
                raise ValueError(f"add_patterns: patterns[{i}].index must be an integer >= 1")
    return {key: items}


def _compile_kwargs(ops: list[dict[str, Any]], *, base_channel_count: int = 0, ppq: int = 96,
                    beats_per_bar: float = 4.0) -> dict[str, Any]:
    """Fold queued ops into `flp_builder.build_flp` keyword arguments.

    `base_channel_count` is the number of channels already in the project, so a placed
    Automation Clip gets the global channel index the builder will give it.
    """
    kw: dict[str, Any] = {
        "tempo": None, "title": None, "author": None, "genre": None,
        "channels": [], "patterns": [], "placements": [], "markers": [],
        "track_names": {}, "replace_clips": False, "mixer_chains": {},
    }
    for entry in ops:
        op, data = entry["op"], entry["payload"]
        if op in _POST_BUILD_OPS:
            continue  # applied to the built bytes by _apply_post_build_ops
        if op == "set_tempo":
            kw["tempo"] = data["tempo"]
        elif op == "set_metadata":
            kw.update(data)
        elif op == "add_channels":
            kw["channels"].extend(data["channels"])
        elif op == "add_patterns":
            kw["patterns"].extend(data["patterns"])
        elif op == "add_placements":
            kw["placements"].extend(data["placements"])
        elif op == "replace_clips":
            # Clips queued before a replace are discarded with the project's own clips.
            kw["replace_clips"] = True
            kw["placements"] = list(data["placements"])
        elif op == "add_markers":
            kw["markers"].extend(data["markers"])
        elif op == "set_track_names":
            kw["track_names"].update(data["track_names"])
        elif op == "graft_channel":
            kw["channels"].append(dict(data))
        elif op == "graft_mixer_chain":
            chain = dict(data)
            track = chain.pop("mixer_track")
            if "patch_graft" in chain:
                kw["mixer_chains"][str(track)] = chain["patch_graft"]
            else:
                kw["mixer_chains"][str(track)] = chain  # {patch_path, source_mixer_track?, allow_newer}
        elif op == "add_automation_clip":
            from . import flp_automation

            channel_index = base_channel_count + len(kw["channels"])
            spec = {"kind": "automation_clip", "points": data["points"]}
            for key in ("name", "color", "target", "formula"):
                if key in data:
                    spec[key] = data[key]
            kw["channels"].append(spec)
            if "track" in data:
                length = flp_automation.automation_length_ticks(data["points"], ppq=ppq,
                                                                beats_per_bar=beats_per_bar)
                kw["placements"].append({
                    "channel": channel_index,
                    "track": data["track"],
                    "start_bar": data["start_bar"],
                    "length_ticks": max(1, length),
                })
    for key in ("channels", "patterns", "placements", "markers", "track_names", "mixer_chains"):
        if not kw[key]:
            kw[key] = None
    return kw


def _has_build_ops(kw: dict[str, Any]) -> bool:
    return any(v not in (None, False) for v in kw.values())


def _apply_routing_op(
    data: bytes,
    payload: dict[str, Any],
    backend: Callable[..., Any],
) -> tuple[bytes, dict[str, Any]]:
    """Run `set_mixer_routing` through `flp_routing.apply_mixer_routing` (or a custom backend)."""
    try:
        params = inspect.signature(backend).parameters
    except (TypeError, ValueError):
        params = {}
    if "mixer_track" in params and "mixer_track" in payload:
        result = backend(data, **payload)
        out_data, summary = result if isinstance(result, tuple) else (result, {})
        if not isinstance(out_data, (bytes, bytearray)):
            raise ValueError("the routing backend returned no FLP bytes")
        return bytes(out_data), summary or {"op": "set_mixer_routing"}

    if "mixer_track" in payload:
        src = int(payload["mixer_track"])
        replace = bool(payload.get("replace", False))
        converted: list[dict[str, Any]] = []
        for route in payload["routes"]:
            dst = route["dst"] if "dst" in route else route["to"]
            entry: dict[str, Any] = {"src": src, "dst": int(dst)}
            for key in ("enabled", "level", "sidechain"):
                if key in route:
                    entry[key] = route[key]
            converted.append(entry)
        effective_routes: list[dict[str, Any]] = []
        if replace:
            from . import flp_routing

            current = flp_routing.decode_mixer_routing(data)
            track_count = int(current["track_count"])
            if track_count == 0:
                raise ValueError("Project has no mixer tracks (ev 236)")
            if src >= track_count:
                raise ValueError(f"mixer_track {src} out of range (project has {track_count} mixer tracks)")
            if track_count >= 3 and src == track_count - 1:
                raise ValueError(f"cannot route from FL Studio's hidden Current track ({src})")
            existing_dsts = {int(r["dst"]) for r in current["by_track"].get(src, [])}
            keep_dsts = {
                int(r["dst"])
                for r in converted
                if r.get("enabled", True) or r.get("sidechain") is True
            }
            for old_dst in sorted(existing_dsts - keep_dsts):
                effective_routes.append({"src": src, "dst": old_dst, "enabled": False})
        effective_routes.extend(converted)
    else:
        effective_routes = list(payload["routes"])

    result = backend(data, effective_routes)
    out_data, summary = result if isinstance(result, tuple) else (result, {})
    if not isinstance(out_data, (bytes, bytearray)):
        raise ValueError("the routing backend returned no FLP bytes")
    default_summary: dict[str, Any] = {
        "op": "set_mixer_routing",
        "routes_applied": len(effective_routes),
    }
    if "mixer_track" in payload:
        default_summary["mixer_track"] = payload["mixer_track"]
        default_summary["replace"] = bool(payload.get("replace", False))
    return bytes(out_data), (summary or default_summary)


def _apply_post_build_ops(
    data: bytes,
    ops: list[dict[str, Any]],
    *,
    beats_per_bar: float,
    start_position: int = 0,
) -> tuple[bytes, list]:
    """Apply the surgical and routing ops to built FLP bytes, in queue order."""
    summaries: list[dict[str, Any]] = []
    for offset, entry in enumerate(ops):
        position = start_position + offset
        op, payload = entry["op"], entry["payload"]
        if op not in _POST_BUILD_OPS:
            continue
        try:
            if op == "set_mixer_routing":
                backend = _routing_backend()
                if backend is None:
                    raise ValueError("mixer routing edits are not available in this build")
                data, summary = _apply_routing_op(data, payload, backend)
            else:
                data, summary = flp_writer.apply_edit(data, op, payload, beats_per_bar=beats_per_bar)
        except ValueError as exc:
            raise ValueError(f"op #{position + 1} ({op}) failed: {exc}") from exc
        summaries.append({"position": position + 1, **(summary or {"op": op})})
    return data, summaries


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


class FlpTransactionManager:
    """Batched, race-guarded `.flp` edits with an append-only version history.

    Pending transactions are kept in memory (with a snapshot of the base file), so
    they last as long as the server process. Thread-safe within a process; a lock
    file guards each version store against other processes.
    """

    def __init__(
        self,
        *,
        lock_timeout_sec: float = 10.0,
        state_dir: Path | None = None,
        persist_pending: bool = False,
    ) -> None:
        self._txs: dict[str, _Transaction] = {}
        self._deferred_rows: dict[str, dict[str, Any]] = {}
        self._lock = threading.RLock()
        self._lock_timeout = lock_timeout_sec
        self._state_dir = Path(state_dir).expanduser() if state_dir is not None else None
        self._persist_pending = bool(persist_pending)
        self._load_failed = False
        if self._persist_pending and state_store.is_persistence_enabled():
            self._load_pending()

    # -- pending-transaction persistence -----------------------------------

    def _recover_failed_load_locked(self) -> bool:
        """Retry reading persisted transactions after a startup I/O error. Caller holds ``self._lock``."""
        status, data = state_store.load_state_status(
            _TX_STATE_NAMESPACE,
            base_dir=self._state_dir,
            max_age_sec=PENDING_TX_TTL_SEC,
        )
        if status == "io_error":
            return False
        self._load_failed = False
        if status == "ok" and isinstance(data, dict) and isinstance(data.get("transactions"), list):
            now = time.time()
            for row in data["transactions"]:
                if not isinstance(row, dict):
                    continue
                row_id = row.get("tx_id")
                if not isinstance(row_id, str) or not row_id.strip() or row_id in self._txs:
                    continue
                outcome, tx = self._rehydrate_pending_tx(row, now=now)
                if outcome == "ok" and tx is not None:
                    if len(self._txs) < MAX_PENDING_TRANSACTIONS:
                        self._txs[tx.tx_id] = tx
                elif outcome == "defer":
                    self._deferred_rows.setdefault(row_id, copy.deepcopy(row))
        return True

    def _persist_pending_locked(self) -> None:
        """Persist pending transaction metadata to `state_store`. Caller holds `self._lock`."""
        if not self._persist_pending or not state_store.is_persistence_enabled():
            return
        if self._load_failed and not self._recover_failed_load_locked():
            log.warning("Not saving transactions state: existing file still cannot be read; refusing to overwrite")
            return
        records: list[dict[str, Any]] = [
            {
                "tx_id": tx.tx_id,
                "path": str(tx.path),
                "label": tx.label,
                "ops": _encode_json_safe(list(tx.ops)),
                "base_sha256": tx.base_sha256,
                "base_mtime_ns": tx.base_mtime_ns,
                "beats_per_bar": tx.beats_per_bar,
                "created": tx.created,
                "created_at": tx.created_at,
                "base_version": list(tx.base_version) if tx.base_version is not None else None,
            }
            for tx in self._txs.values()
        ]
        for row_id, raw_row in self._deferred_rows.items():
            if row_id not in self._txs:
                records.append(copy.deepcopy(raw_row))
        state_store.save_state(_TX_STATE_NAMESPACE, {"transactions": records}, base_dir=self._state_dir)

    def _rehydrate_pending_tx(self, row: dict[str, Any], *, now: float) -> tuple[str, _Transaction | None]:
        """Rehydrate one persisted row. Returns ``('ok', tx)``, ``('defer', None)``, or ``('drop', None)``."""
        tx_id = row.get("tx_id")
        raw_path = row.get("path")
        base_sha256 = row.get("base_sha256")
        created_at = row.get("created_at")
        if (
            not isinstance(tx_id, str)
            or not tx_id.strip()
            or not isinstance(raw_path, str)
            or not raw_path.strip()
            or not isinstance(base_sha256, str)
            or not base_sha256.strip()
        ):
            return "drop", None
        if (
            isinstance(created_at, bool)
            or not isinstance(created_at, (int, float))
            or not math.isfinite(created_at)
        ):
            return "drop", None
        if now - float(created_at) > PENDING_TX_TTL_SEC:
            return "drop", None

        beats_raw = row.get("beats_per_bar", 4.0)
        if (
            isinstance(beats_raw, bool)
            or not isinstance(beats_raw, (int, float))
            or not math.isfinite(beats_raw)
            or not 0.25 <= float(beats_raw) <= 32.0
        ):
            return "drop", None
        beats_per_bar = float(beats_raw)

        try:
            guarded = path_guard.guard_path(
                raw_path,
                mode="write",
                purpose="FLP transaction",
                allow_missing=False,
            )
        except ValueError as exc:
            if str(exc).startswith("FLP transaction path not found:"):
                return "drop", None
            log.debug("Deferring persisted transaction %s blocked by path_guard: %s", tx_id, exc)
            return "defer", None
        except FileNotFoundError:
            return "drop", None
        except OSError as exc:
            log.debug("Deferring persisted transaction %s due to transient stat error on %s: %s", tx_id, raw_path, exc)
            return "defer", None

        try:
            p = _project_file(guarded)
        except ValueError:
            return "drop", None
        try:
            if not p.is_file():
                return "drop", None
            st = p.stat()
            if st.st_size > flp_parser._MAX_BYTES:
                return "drop", None
            data = p.read_bytes()
        except FileNotFoundError:
            return "drop", None
        except OSError as exc:
            log.debug("Deferring persisted transaction %s due to transient read error on %s: %s", tx_id, p, exc)
            return "defer", None
        if _sha256_bytes(data) != base_sha256:
            log.debug("Skipping persisted transaction %s: %s changed on disk", tx_id, p)
            return "drop", None

        bv_raw = row.get("base_version")
        base_version: tuple[int, ...] | None = None
        if isinstance(bv_raw, list) and all(isinstance(v, int) and not isinstance(v, bool) for v in bv_raw):
            base_version = tuple(bv_raw) or None

        raw_ops = row.get("ops")
        if not isinstance(raw_ops, list) or len(raw_ops) > MAX_OPS_PER_TRANSACTION:
            return "drop", None
        clean_ops: list[dict[str, Any]] = []
        deferred_by_op = False
        for item in raw_ops:
            if not isinstance(item, dict):
                return "drop", None
            op = item.get("op")
            raw_payload = item.get("payload")
            if not isinstance(op, str) or not isinstance(raw_payload, dict):
                return "drop", None
            try:
                payload = _decode_json_safe(raw_payload)
                validated = _validate_op(
                    op,
                    payload,
                    beats_per_bar=beats_per_bar,
                    target_version=base_version,
                )
            except ValueError:
                return "drop", None
            asset_status = _check_op_asset_paths(op, validated)
            if asset_status == "drop":
                return "drop", None
            if asset_status == "defer":
                deferred_by_op = True
            clean_ops.append({"op": op, "payload": validated})
        if deferred_by_op:
            return "defer", None

        created_raw = row.get("created")
        if isinstance(created_raw, str) and created_raw.strip():
            created = created_raw
        else:
            created = _dt.datetime.fromtimestamp(float(created_at), tz=_dt.timezone.utc).isoformat(timespec="seconds")
        mtime_raw = row.get("base_mtime_ns")
        base_mtime_ns = (
            int(mtime_raw)
            if isinstance(mtime_raw, int) and not isinstance(mtime_raw, bool)
            else st.st_mtime_ns
        )
        return "ok", _Transaction(
            tx_id=tx_id,
            path=p,
            label=str(row.get("label") or ""),
            base_sha256=base_sha256,
            base_mtime_ns=base_mtime_ns,
            base_bytes=data,
            beats_per_bar=beats_per_bar,
            created=created,
            created_at=float(created_at),
            base_version=base_version,
            ops=clean_ops,
        )

    def _load_pending(self) -> None:
        status, data = state_store.load_state_status(
            _TX_STATE_NAMESPACE,
            base_dir=self._state_dir,
            max_age_sec=PENDING_TX_TTL_SEC,
        )
        if status == "io_error":
            self._load_failed = True
            return
        self._load_failed = False
        if status != "ok" or not isinstance(data, dict):
            return
        raw_txs = data.get("transactions")
        if not isinstance(raw_txs, list):
            return
        now = time.time()
        loaded: dict[str, _Transaction] = {}
        deferred: dict[str, dict[str, Any]] = {}
        dropped = False
        for row in raw_txs:
            if not isinstance(row, dict):
                dropped = True
                continue
            outcome, tx = self._rehydrate_pending_tx(row, now=now)
            if outcome == "ok" and tx is not None:
                if len(loaded) < MAX_PENDING_TRANSACTIONS:
                    loaded[tx.tx_id] = tx
                else:
                    dropped = True
            elif outcome == "defer":
                row_id = row.get("tx_id")
                if isinstance(row_id, str) and row_id.strip():
                    deferred[row_id] = copy.deepcopy(row)
            else:
                dropped = True
        with self._lock:
            self._txs.update(loaded)
            self._deferred_rows.update(deferred)
            if dropped:
                self._persist_pending_locked()

    # -- store helpers -----------------------------------------------------

    @contextlib.contextmanager
    def _store_lock(self, root: Path) -> Iterator[None]:
        root.mkdir(parents=True, exist_ok=True)
        lock = root / ".lock"
        token = f"{os.getpid()}:{uuid.uuid4().hex}"
        deadline = time.monotonic() + self._lock_timeout
        while True:
            try:
                fd = os.open(str(lock), os.O_CREAT | os.O_EXCL | os.O_WRONLY)
                break
            except (FileExistsError, PermissionError) as exc:
                # Windows answers "access denied" while a just-unlinked lock is still delete-pending.
                if isinstance(exc, PermissionError) and not isinstance(exc, FileExistsError) and os.name != "nt":
                    raise
                try:
                    st = lock.stat()
                    if time.time() - st.st_mtime > 120:
                        # Re-verify mtime hasn't moved before clearing a stale lock.
                        if lock.stat().st_mtime == st.st_mtime:
                            lock.unlink(missing_ok=True)
                            continue
                except OSError:
                    pass
                if time.monotonic() > deadline:
                    raise TimeoutError(f"Version store is locked by another process: {lock}") from None
                time.sleep(0.05)
        try:
            try:
                os.write(fd, f"{token}\n".encode())
            finally:
                os.close(fd)
            yield
        finally:
            with contextlib.suppress(OSError):
                if lock.is_file() and lock.read_text(encoding="utf-8", errors="ignore").strip() == token:
                    lock.unlink()

    @staticmethod
    def _safe_archived_path(root: Path, filename: Any) -> Path:
        # Only names `_archive()` writes: a tampered manifest naming `.lock`, `manifest.json`,
        # `NUL` or `CON.flp` must never be read, healed or restored.
        if not isinstance(filename, str) or not _ARCHIVE_NAME_RE.fullmatch(filename):
            raise ValueError(f"Invalid archived version filename: {filename!r}")
        resolved_root = root.resolve()
        candidate = (resolved_root / filename).resolve()
        if candidate.parent != resolved_root:
            raise ValueError(f"Archived version path escapes version store: {filename!r}")
        return candidate

    @staticmethod
    def _load_manifest(root: Path, project: Path) -> dict[str, Any]:
        mpath = root / MANIFEST_NAME
        if not mpath.is_file():
            return {
                "schema": MANIFEST_SCHEMA,
                "project": str(project),
                "head": None,
                "versions": [],
                "events": [],
            }
        try:
            data = json.loads(mpath.read_text(encoding="utf-8"))
        except (OSError, ValueError) as exc:
            raise ValueError(f"Version manifest is unreadable ({exc}): {mpath}") from exc
        if not isinstance(data, dict) or not isinstance(data.get("versions"), list):
            raise ValueError(f"Version manifest has an unexpected shape: {mpath}")
        stored_project = data.get("project")
        if isinstance(stored_project, str) and stored_project:
            try:
                if Path(stored_project).name.casefold() != project.name.casefold():
                    raise ValueError(
                        f"Version store manifest belongs to {stored_project!r}, not {str(project)!r}"
                    )
            except OSError:
                pass
        data.setdefault("events", [])
        data.setdefault("head", None)
        return data

    @staticmethod
    def _save_manifest(root: Path, manifest: dict[str, Any]) -> None:
        _atomic_write_json(root / MANIFEST_NAME, manifest)

    @staticmethod
    def _find_by_sha(manifest: dict[str, Any], sha: str) -> dict[str, Any] | None:
        # Newest first, so a re-archived identical state maps to its latest entry.
        for v in reversed(manifest["versions"]):
            if v.get("sha256") == sha:
                return v
        return None

    @staticmethod
    def _find_version(manifest: dict[str, Any], version_id: str | int) -> dict[str, Any]:
        if isinstance(version_id, bool):
            raise ValueError(f"Invalid version id {version_id!r}")
        text = str(version_id).strip()
        if text.casefold() == "head":
            if not manifest.get("head"):
                raise ValueError("The version store has no head yet")
            text = manifest["head"]
        m = _VERSION_ID_RE.match(text)
        if not m:
            raise ValueError(f"Invalid version id {version_id!r}; use e.g. 'v0003', 3 or 'head'")
        want = f"v{int(m.group(1)):04d}"
        for v in manifest["versions"]:
            if v["id"] == want:
                return v
        raise ValueError(f"Unknown version {want}; see list_versions()")

    def _archive(
        self,
        root: Path,
        manifest: dict[str, Any],
        data: bytes,
        *,
        kind: str,
        parent: str | None,
        label: str = "",
        tx_id: str | None = None,
        ops: list[str] | None = None,
    ) -> dict[str, Any]:
        sha = _sha256_bytes(data)
        number = 1 + max((int(v["id"][1:]) for v in manifest["versions"]), default=0)
        vid = f"v{number:04d}"
        fname = f"{vid}_{sha[:10]}.flp"
        target = root / fname
        if target.exists():
            if _sha256_file(target) != sha:
                raise ValueError(f"Refusing to overwrite a different archived file: {target}")
        else:
            _atomic_write_bytes(target, data)
        entry = {
            "id": vid,
            "file": fname,
            "sha256": sha,
            "bytes": len(data),
            "created": _now_iso(),
            "kind": kind,
            "parent": parent,
            "label": label,
            "tx_id": tx_id,
            "ops": ops or [],
        }
        manifest["versions"].append(entry)
        return entry

    def _ensure_archived(self, root: Path, manifest: dict[str, Any], data: bytes, *, kind: str) -> dict[str, Any]:
        found = self._find_by_sha(manifest, _sha256_bytes(data))
        if found is not None and self._heal_archived(root, found, data):
            return found
        if not manifest["versions"]:
            kind = "base"
        return self._archive(root, manifest, data, kind=kind, parent=manifest.get("head"))

    @classmethod
    def _heal_archived(cls, root: Path, entry: dict[str, Any], data: bytes) -> bool:
        """Make sure `entry`'s archived file holds `data` (whose SHA-256 the entry records).

        A manifest entry alone proves nothing: the file may have been deleted or damaged.
        A missing or corrupt file is rewritten atomically from `data`. False means the
        entry's file name is unusable and the caller should archive `data` as a new version.
        """
        try:
            path = cls._safe_archived_path(root, entry.get("file"))
        except ValueError:
            log.warning("Version %s has an invalid archive file name; archiving the state again", entry.get("id"))
            return False
        try:
            intact = path.is_file() and _sha256_file(path) == entry["sha256"]
        except OSError:
            intact = False
        if not intact:
            log.warning("Archived version %s was missing or corrupt; restoring %s", entry.get("id"), path)
            _atomic_write_bytes(path, data)
        return True

    @classmethod
    def _read_archived(cls, root: Path, entry: dict[str, Any]) -> bytes:
        path = cls._safe_archived_path(root, entry.get("file"))
        try:
            data = path.read_bytes()
        except OSError as exc:
            raise ValueError(f"Archived version {entry['id']} is missing: {path}") from exc
        if _sha256_bytes(data) != entry["sha256"]:
            raise ValueError(f"Archived version {entry['id']} failed its SHA-256 check: {path}")
        return data

    @staticmethod
    def _run_reopen(reopen_fn: Callable[[str], Any] | None, path: Path) -> tuple[bool | None, str, bool]:
        """`(reloaded, note, requested)`.

        `reloaded` is True only when the reopen helper confirmed the load (FL's
        `OnProjectLoad` reported a successful load newer than the request:
        `load_confirmed=True`), False when nothing was requested, the request failed or FL
        reported a load error, and None when the reopen was only requested and FL has not
        confirmed it (e.g. macOS `open` exited 0, or a fresh FL is still starting).
        """
        if reopen_fn is None:
            return False, (
                "Reopen the project in FL Studio (File > Recent files) to load this version. Until then FL "
                "still holds the old one in memory, and saving from FL would overwrite this change."
            ), False
        try:
            result = reopen_fn(str(path))
        except Exception as exc:
            return False, f"Automatic reload failed ({exc}). Reopen {path} in FL Studio (File > Recent files).", False
        unconfirmed = (
            f"Asked FL Studio to reopen {path.name}, but FL has not confirmed the load yet. Check that FL shows "
            "this project before editing or saving in FL; otherwise reopen it via File > Recent files."
        )
        if isinstance(result, dict):
            if not result.get("ok"):  # the hint says what to do; the error is often a bare code
                note = result.get("hint") or result.get("note") or result.get("error")
                return False, str(note or f"Reopen {path} in FL Studio."), False
            confirmed = result.get("load_confirmed")
            if confirmed is True:
                return True, str(result.get("note") or "Reloaded in FL Studio (confirmed by FL's OnProjectLoad)."), True
            if confirmed is False:
                return False, str(
                    result.get("hint")
                    or f"FL Studio reported an error loading {path.name}. Reopen it via File > Recent files."
                ), True
            note = result.get("note") or result.get("hint")
            return None, (f"{note} {unconfirmed}" if note else unconfirmed), True
        if result is False:
            return False, f"Automatic reload was declined. Reopen {path} in FL Studio (File > Recent files).", False
        return None, unconfirmed, True

    @classmethod
    def _reconcile_pending(cls, root: Path, manifest: dict[str, Any], project: Path) -> list[dict[str, Any]]:
        """Settle commits that a crash left `pending` in the manifest. Returns what was settled.

        A commit records its new version as pending (head still on the base) before it
        writes the project. If the process died before that write finished, the project
        still holds the base and the entry is marked not applied. If it died after, the
        project holds the new bytes and the commit is finalized (head moves to it).
        """
        settled: list[dict[str, Any]] = []
        for entry in manifest.get("versions", []):
            if not isinstance(entry, dict) or not entry.get("pending"):
                continue
            entry.pop("pending", None)
            target = entry.pop("pending_output", None)
            inplace = not (isinstance(target, str) and target)
            out = project if inplace else Path(target)
            try:
                on_disk = out.is_file() and _sha256_file(out) == entry.get("sha256")
            except (OSError, ValueError):
                on_disk = False
            if on_disk and inplace:
                entry["applied"] = True
                manifest["head"] = entry.get("id")
                outcome = "commit_recovered"
            elif on_disk:
                entry["applied"] = False
                entry["output_path"] = str(out)
                outcome = "commit_recovered"
            else:
                entry["applied"] = False
                outcome = "commit_interrupted"
            event = {"type": outcome, "version_id": entry.get("id"), "tx_id": entry.get("tx_id"),
                     "ts": _now_iso(), "path": str(out)}
            manifest.setdefault("events", []).append(event)
            settled.append(event)
            log.warning("Settled a pending commit %s left by an interrupted process: %s", entry.get("id"), outcome)
        return settled

    @staticmethod
    def _fl_has_unsaved_changes(check_changed_fn: Callable[[], Any] | None) -> tuple[bool, str | None]:
        """(abort, reason). A failing check aborts: we can't prove FL holds no unsaved work."""
        if check_changed_fn is None:
            return False, None
        try:
            changed = check_changed_fn()
        except Exception as exc:
            return True, f"changed_flag_check_failed: {exc}"
        if isinstance(changed, dict):  # e.g. a bridge reply
            if changed.get("ok") is False:
                return True, f"changed_flag_check_failed: {changed.get('error')}"
            changed = changed.get("changed", changed.get("value"))
            if changed is None:
                return True, "changed_flag_unknown"
        return (True, "fl_has_unsaved_changes") if changed else (False, None)

    def _get_tx(self, tx_id: str) -> _Transaction:
        tx = self._txs.get(tx_id)
        if tx is None:
            raise ValueError(f"Unknown or finished transaction {tx_id!r}")
        return tx

    def _compile(self, tx: _Transaction, workdir: Path) -> tuple[bytes, dict[str, Any], Path, Path]:
        """Build the staged project from the base snapshot in true queue order.

        Contiguous runs of additive ops fold into a single `flp_builder.build_flp` call,
        interleaved with contiguous runs of post-build (surgical / routing) ops so queue
        order is always respected (e.g., `delete_clips` followed by `add_placements`).
        Returns (bytes, build info, base, staged).
        """
        if not tx.ops:
            raise ValueError("Nothing queued in this transaction")
        stem = _safe_stem(tx.path.stem)
        base = workdir / f"base_{stem}.flp"
        staged = workdir / f"staged_{stem}.flp"
        base.write_bytes(tx.base_bytes)
        base_info = flp_parser.inspect_flp(base)
        if not base_info.get("ok"):
            raise ValueError(f"Base project can't be parsed: {base_info.get('error')}")

        runs: list[tuple[bool, int, list[dict[str, Any]]]] = []
        for idx, entry in enumerate(tx.ops):
            is_post = entry["op"] in _POST_BUILD_OPS
            if runs and runs[-1][0] == is_post:
                runs[-1][2].append(entry)
            else:
                runs.append((is_post, idx, [entry]))

        current_data = tx.base_bytes
        built: dict[str, Any] = {}
        all_edits: list[dict[str, Any]] = []
        all_warnings: list[str] = []
        seen_warnings: set[str] = set()
        last_was_post = False

        for run_idx, (is_post, start_idx, run_ops) in enumerate(runs):
            if not is_post:
                cur_info = base_info if run_idx == 0 else flp_parser._inspect(current_data)
                cur_channels = max((int(c["index"]) for c in cur_info.get("channels", [])), default=-1) + 1
                kw = _compile_kwargs(
                    run_ops,
                    base_channel_count=cur_channels,
                    ppq=int(cur_info.get("ppq") or 96),
                    beats_per_bar=tx.beats_per_bar,
                )
                _check_pattern_conflicts(cur_info, kw["patterns"])
                if _has_build_ops(kw):
                    run_in = base if run_idx == 0 else (workdir / f"run_{run_idx}_in_{stem}.flp")
                    if run_idx > 0:
                        run_in.write_bytes(current_data)
                    run_out = workdir / f"run_{run_idx}_out_{stem}.flp"
                    built = flp_builder.build_flp(
                        run_out,
                        source_path=run_in,
                        beats_per_bar=tx.beats_per_bar,
                        overwrite=True,
                        dry_run=False,
                        **kw,
                    )
                    for w in built.get("warnings") or ():
                        if isinstance(w, str) and w and w not in seen_warnings:
                            seen_warnings.add(w)
                            all_warnings.append(w)
                    current_data = run_out.read_bytes()
                    last_was_post = False
            else:
                current_data, edits = _apply_post_build_ops(
                    current_data, run_ops, beats_per_bar=tx.beats_per_bar, start_position=start_idx,
                )
                all_edits.extend(edits)
                last_was_post = True

        staged.write_bytes(current_data)
        if last_was_post or not built:
            info = flp_parser._inspect(current_data)
            built = {**built, "bytes": len(current_data), "verified": flp_builder.verified_summary(info)}
        if all_edits:
            built = {**built, "edits": all_edits}
        built = {**built, "warnings": all_warnings}
        check = flp_parser.inspect_flp(staged)
        if not check.get("ok"):
            raise ValueError(f"Staged project failed verification: {check.get('error')}")
        if check.get("warnings"):
            raise ValueError(f"Staged project verification warnings: {check['warnings']}")
        return current_data, built, base, staged

    # -- public API --------------------------------------------------------

    def begin(self, project_path: str | Path, *, label: str = "", beats_per_bar: float = 4.0) -> dict[str, Any]:
        """Start a transaction on a saved project and snapshot its current bytes."""
        p = _project_file(project_path)
        if not p.is_file():
            raise ValueError(f"Project file not found: {p}")
        if (isinstance(beats_per_bar, bool) or not isinstance(beats_per_bar, (int, float))
                or not math.isfinite(beats_per_bar) or not 0.25 <= float(beats_per_bar) <= 32.0):
            raise ValueError("beats_per_bar must be between 0.25 and 32")
        st = p.stat()
        if st.st_size > flp_parser._MAX_BYTES:
            raise ValueError("Project exceeds the 256 MiB FLP limit")
        data = p.read_bytes()
        info = flp_parser._inspect(data)
        if not info.get("ok"):
            raise ValueError(f"Project can't be parsed as an FLP: {info.get('error')}")
        ver_nums = tuple(int(v) for v in re.findall(r"\d+", info.get("fl_version") or "")[:3])
        base_version = ver_nums or None
        with self._lock:
            if len(self._txs) >= MAX_PENDING_TRANSACTIONS:
                raise ValueError(
                    f"Too many open transactions ({MAX_PENDING_TRANSACTIONS}); commit or abort some first"
                )
            tx = _Transaction(
                tx_id=uuid.uuid4().hex[:12],
                path=p,
                label=str(label or ""),
                base_sha256=_sha256_bytes(data),
                base_mtime_ns=st.st_mtime_ns,
                base_bytes=data,
                beats_per_bar=float(beats_per_bar),
                created=_now_iso(),
                base_version=base_version,
            )
            self._txs[tx.tx_id] = tx
            self._persist_pending_locked()
        return {
            "ok": True,
            "tx_id": tx.tx_id,
            "path": str(p),
            "label": tx.label,
            "base_sha256": tx.base_sha256,
            "base_mtime_ns": tx.base_mtime_ns,
            "store": str(store_dir(p)),
            "supported_ops": list(SUPPORTED_OPS),
        }

    def queue(self, tx_id: str, op: str, **payload: Any) -> dict[str, Any]:
        """Record one structural op. Validates its shape; touches no file."""
        with self._lock:
            tx = self._get_tx(tx_id)
            if len(tx.ops) >= MAX_OPS_PER_TRANSACTION:
                raise ValueError(f"A transaction holds at most {MAX_OPS_PER_TRANSACTION} ops")
            clean = _validate_op(
                op,
                payload,
                beats_per_bar=tx.beats_per_bar,
                target_version=tx.base_version,
            )
            tx.ops.append({"op": op, "payload": clean})
            self._persist_pending_locked()
            return {"ok": True, "tx_id": tx_id, "op": op, "queued": len(tx.ops)}

    def summary(self, tx_id: str) -> dict[str, Any]:
        """Thread-safe snapshot of a pending transaction's metadata and queued op counts."""
        with self._lock:
            tx = self._get_tx(tx_id)
            counts: dict[str, int] = {}
            op_names: list[str] = []
            for item in tx.ops:
                name = str(item.get("op") or "?") if isinstance(item, dict) else "?"
                op_names.append(name)
                counts[name] = counts.get(name, 0) + 1
            path = tx.path
            out: dict[str, Any] = {
                "ok": True,
                "tx_id": tx.tx_id,
                "path": str(path),
                "project_path": str(path),
                "label": tx.label,
                "created": tx.created,
                "beats_per_bar": tx.beats_per_bar,
                "base_sha256": tx.base_sha256,
                "op_count": len(op_names),
                "ops": counts,
                "op_sequence": op_names,
            }
        try:
            out["current_head"] = self.list_versions(path).get("head")
        except Exception:  # noqa: BLE001 - version history is informational here
            pass
        return out

    def abort(self, tx_id: str) -> dict[str, Any]:
        """Drop a pending transaction without touching any file."""
        with self._lock:
            tx = self._txs.pop(tx_id, None)
            if tx is not None:
                self._persist_pending_locked()
        if tx is None:
            raise ValueError(f"Unknown or finished transaction {tx_id!r}")
        return {"ok": True, "tx_id": tx_id, "discarded_ops": len(tx.ops)}

    def pending(self) -> list[dict[str, Any]]:
        with self._lock:
            return [
                {"tx_id": t.tx_id, "path": str(t.path), "label": t.label, "ops": [o["op"] for o in t.ops],
                 "created": t.created}
                for t in self._txs.values()
            ]

    def preview(self, tx_id: str) -> dict[str, Any]:
        """Compile the queue in a temp folder, verify it and diff it. Never writes the project."""
        with self._lock:
            tx = self._get_tx(tx_id)
            with tempfile.TemporaryDirectory(prefix="flmcp-tx-preview-") as td:
                _data, built, base, staged = self._compile(tx, Path(td))
                diff = flp_writer.diff_flp(base, staged)
            diff["path_a"] = str(tx.path)
            diff["path_b"] = "(staged preview)"
            try:
                base_changed = _sha256_file(tx.path) != tx.base_sha256
            except OSError:
                base_changed = True
            return {
                "ok": True,
                "tx_id": tx_id,
                "path": str(tx.path),
                "ops": [o["op"] for o in tx.ops],
                "verified": built["verified"],
                "bytes": built["bytes"],
                "edits": built.get("edits", []),
                "warnings": list(built.get("warnings") or []),
                "diff": diff,
                "base_changed_on_disk": base_changed,
            }

    def commit(
        self,
        tx_id: str,
        *,
        check_changed_fn: Callable[[], Any] | None = None,
        reopen_fn: Callable[[str], Any] | None = None,
        allow_inplace_update: bool = True,
    ) -> dict[str, Any]:
        """Apply the transaction, archiving the old and new versions.

        Aborts with `error="concurrent_edit"` (and discards the transaction) when
        `check_changed_fn()` reports unsaved changes in FL, or when the project file
        no longer matches the snapshot taken by `begin()`.
        """
        with self._lock:
            tx = self._get_tx(tx_id)
            abort, reason = self._fl_has_unsaved_changes(check_changed_fn)
            if not abort:
                try:
                    current_sha = _sha256_file(tx.path)
                except OSError:
                    abort, reason = True, "project_missing"
                else:
                    if current_sha != tx.base_sha256:
                        abort, reason = True, "project_changed_on_disk"
            if abort:
                self._txs.pop(tx_id, None)
                self._persist_pending_locked()
                return {
                    "ok": False,
                    "error": "concurrent_edit",
                    "reason": reason,
                    "tx_id": tx_id,
                    "path": str(tx.path),
                    "hint": (
                        "The project changed after the transaction began, so nothing was written. Save your "
                        "work in FL Studio, then begin a new transaction and queue the edits again."
                    ),
                }

            with tempfile.TemporaryDirectory(prefix="flmcp-tx-commit-") as td:
                new_bytes, built, _base, _staged = self._compile(tx, Path(td))
            if flp_parser._inspect(new_bytes).get("ok") is not True:  # belt and braces
                raise ValueError("Staged project failed round-trip verification")

            root = store_dir(tx.path)
            created_store = not root.exists()
            with self._store_lock(root):
                if created_store:
                    _hide_on_windows(root.parent.parent)
                manifest = self._load_manifest(root, tx.path)
                recovered = self._reconcile_pending(root, manifest, tx.path)
                base_entry = self._ensure_archived(root, manifest, tx.base_bytes, kind="external")
                # Until the project file is replaced, it still holds the base.
                manifest["head"] = base_entry["id"]
                new_entry = self._archive(
                    root, manifest, new_bytes,
                    kind="commit", parent=base_entry["id"], label=tx.label, tx_id=tx_id,
                    ops=[o["op"] for o in tx.ops],
                )
                archive_path = self._safe_archived_path(root, new_entry["file"])

                def fail(error: str, out: Path, *, event: dict[str, Any] | None = None,
                         **extra: Any) -> dict[str, Any]:
                    new_entry.pop("pending", None)
                    new_entry.pop("pending_output", None)
                    new_entry["applied"] = False
                    if event is not None:
                        manifest["events"].append(event)
                    self._save_manifest(root, manifest)
                    self._txs.pop(tx_id, None)
                    self._persist_pending_locked()
                    return {"ok": False, "error": error, "path": str(out), "archive_path": str(archive_path),
                            **extra}

                if allow_inplace_update:
                    out_path = tx.path
                    # Narrow the race window: re-check both FL changed flag and disk SHA under the lock.
                    abort_now, reason_now = self._fl_has_unsaved_changes(check_changed_fn)
                    if not abort_now:
                        try:
                            if _sha256_file(tx.path) != tx.base_sha256:
                                abort_now, reason_now = True, "project_changed_on_disk"
                        except OSError:
                            abort_now, reason_now = True, "project_missing"
                    if abort_now:
                        return fail(
                            "concurrent_edit", tx.path,
                            event={"type": "commit_aborted", "version_id": new_entry["id"], "tx_id": tx_id,
                                   "ts": _now_iso(), "reason": reason_now},
                            reason=reason_now, tx_id=tx_id,
                            hint="The project changed while committing. Your edits are archived as "
                                 f"{new_entry['id']} but were not applied.",
                        )
                else:
                    out_path = tx.path.with_name(f"{tx.path.stem} (fLMCP {new_entry['id']}).flp")
                    n = 2
                    while out_path.exists():
                        out_path = tx.path.with_name(f"{tx.path.stem} (fLMCP {new_entry['id']}) {n}.flp")
                        n += 1
                    new_entry["pending_output"] = str(out_path)
                # Crash safety: record the base and the new version (pending, head still on the
                # base) before the project is touched, so a crash at any point leaves a manifest
                # that `_reconcile_pending()` can settle from what is on disk.
                new_entry["pending"] = True
                self._save_manifest(root, manifest)
                try:
                    _atomic_write_bytes(out_path, new_bytes)
                except OSError as exc:
                    if allow_inplace_update:
                        hint = ("The project file couldn't be replaced (is it locked?). The new version is "
                                "archived; roll back to it once the file is writable.")
                    else:
                        hint = "Could not write the versioned copy; the compiled version is still archived."
                    return fail("target_write_failed", out_path, detail=str(exc), version_id=new_entry["id"],
                                hint=hint)
                new_entry.pop("pending", None)
                new_entry.pop("pending_output", None)
                if allow_inplace_update:
                    manifest["head"] = new_entry["id"]
                    new_entry["applied"] = True
                else:
                    new_entry["applied"] = False
                    new_entry["output_path"] = str(out_path)
                manifest["events"].append({
                    "type": "commit",
                    "version_id": new_entry["id"],
                    "parent": base_entry["id"],
                    "tx_id": tx_id,
                    "label": tx.label,
                    "ts": _now_iso(),
                    "inplace": bool(allow_inplace_update),
                })
                self._save_manifest(root, manifest)
                # The commit is final: nothing below may fail it or leave the transaction open.
                self._txs.pop(tx_id, None)
                self._persist_pending_locked()
                warnings: list[str] = list(built.get("warnings") or [])
                try:
                    diff = flp_writer.diff_flp(self._safe_archived_path(root, base_entry.get("file")), archive_path)
                except Exception as exc:  # noqa: BLE001 - the replace already happened
                    log.warning("Post-commit diff of %s failed: %s", new_entry["id"], exc)
                    diff = {"ok": False, "error": f"{type(exc).__name__}: {exc}"}
                    diff_warn = f"diff_failed: {type(exc).__name__}: {exc}"
                    if diff_warn not in warnings:
                        warnings.append(diff_warn)

        reloaded, reload_note, reload_requested = self._run_reopen(reopen_fn, out_path)
        out: dict[str, Any] = {
            "ok": True,
            "tx_id": tx_id,
            "version_id": new_entry["id"],
            "parent_version_id": base_entry["id"],
            "path": str(out_path),
            "inplace": bool(allow_inplace_update),
            "archive_path": str(archive_path),
            "verified": built["verified"],
            "diff": diff,
            "reloaded": reloaded,
            "reload_requested": reload_requested,
            "reload_note": reload_note,
        }
        if warnings:
            out["warnings"] = warnings
        if recovered:
            out["recovered_pending"] = recovered
        return out

    def list_versions(self, project_path: str | Path) -> dict[str, Any]:
        """Every archived version (oldest first), the head, and which one the file matches now."""
        p = _project_file(project_path)
        root = store_dir(p)
        manifest = self._load_manifest(root, p)
        recovered: list[dict[str, Any]] = []
        if any(isinstance(v, dict) and v.get("pending") for v in manifest["versions"]):
            # A commit was interrupted (or is running in another process: the store lock
            # waits for it). Settle it from what is on disk before reporting.
            with self._lock, self._store_lock(root):
                manifest = self._load_manifest(root, p)
                recovered = self._reconcile_pending(root, manifest, p)
                if recovered:
                    self._save_manifest(root, manifest)
        current = None
        if p.is_file():
            found = self._find_by_sha(manifest, _sha256_file(p))
            current = found["id"] if found else None
        versions = [
            {**v, "path": str(self._safe_archived_path(root, v.get("file")))} for v in manifest["versions"]
        ]
        out = {
            "ok": True,
            "path": str(p),
            "store": str(root),
            "head": manifest.get("head"),
            "current_version_id": current,
            "current_is_unrecorded": p.is_file() and current is None and bool(versions),
            "versions": versions,
            "events": manifest.get("events", []),
        }
        if recovered:
            out["recovered_pending"] = recovered
        return out

    def diff_versions(self, project_path: str | Path, version_a: str | int, version_b: str | int) -> dict[str, Any]:
        """Structural diff between two archived versions (`'v0002'`, `2`, `'head'` or `'current'`)."""
        p = _project_file(project_path)
        root = store_dir(p)
        manifest = self._load_manifest(root, p)

        def resolve(ref: str | int) -> tuple[str, Path]:
            if isinstance(ref, str) and ref.strip().casefold() == "current":
                if not p.is_file():
                    raise ValueError(f"Project file not found: {p}")
                return "current", p
            entry = self._find_version(manifest, ref)
            self._read_archived(root, entry)  # integrity & path-containment check
            return entry["id"], self._safe_archived_path(root, entry.get("file"))

        id_a, path_a = resolve(version_a)
        id_b, path_b = resolve(version_b)
        diff = flp_writer.diff_flp(path_a, path_b)
        return {"version_a": id_a, "version_b": id_b, **diff}

    def rollback(
        self,
        project_path: str | Path,
        version_id: str | int,
        *,
        check_changed_fn: Callable[[], Any] | None = None,
        reopen_fn: Callable[[str], Any] | None = None,
    ) -> dict[str, Any]:
        """Restore an archived version. The current file is archived first if no version
        holds it, and the rollback is logged, so rolling back can itself be undone."""
        p = _project_file(project_path)
        if not p.is_file():
            raise ValueError(f"Project file not found: {p}")
        root = store_dir(p)
        if not (root / MANIFEST_NAME).is_file():
            raise ValueError(f"No version history for {p}")
        abort, reason = self._fl_has_unsaved_changes(check_changed_fn)
        if abort:
            return {
                "ok": False,
                "error": "concurrent_edit",
                "reason": reason,
                "path": str(p),
                "hint": "FL Studio has unsaved changes. Save (or discard) them first, then roll back.",
            }
        with self._lock, self._store_lock(root):
            manifest = self._load_manifest(root, p)
            recovered = self._reconcile_pending(root, manifest, p)
            if recovered:  # settle an interrupted commit first, so `current` is classified correctly
                self._save_manifest(root, manifest)
            target = self._find_version(manifest, version_id)
            restored = self._read_archived(root, target)
            current_bytes = p.read_bytes()
            current_sha = _sha256_bytes(current_bytes)
            existing = self._find_by_sha(manifest, current_sha)
            if existing is not None and not self._heal_archived(root, existing, current_bytes):
                existing = None  # its archive can't be trusted: keep the current state as a new version
            archived_current = None
            if existing is None:
                existing = self._archive(
                    root, manifest, current_bytes, kind="pre_rollback", parent=manifest.get("head"),
                    label=f"State before rollback to {target['id']}",
                )
                archived_current = existing["id"]
            previous = existing["id"]
            if current_sha != target["sha256"]:
                abort_now, reason_now = self._fl_has_unsaved_changes(check_changed_fn)
                if not abort_now:
                    try:
                        if _sha256_file(p) != current_sha:
                            abort_now, reason_now = True, "project_changed_on_disk"
                    except OSError:
                        abort_now, reason_now = True, "project_missing"
                if abort_now:
                    self._save_manifest(root, manifest)
                    return {
                        "ok": False,
                        "error": "concurrent_edit",
                        "reason": reason_now,
                        "path": str(p),
                        "hint": "The project changed during the rollback; nothing was restored.",
                    }
                try:
                    _atomic_write_bytes(p, restored)
                except OSError as exc:
                    self._save_manifest(root, manifest)
                    return {
                        "ok": False,
                        "error": "target_write_failed",
                        "detail": str(exc),
                        "path": str(p),
                        "version_id": target["id"],
                        "archived_current_as": archived_current,
                        "hint": "The project file couldn't be replaced (is it locked?). Retry once writable.",
                    }
            manifest["head"] = target["id"]
            manifest["events"].append({
                "type": "rollback",
                "from": previous,
                "to": target["id"],
                "ts": _now_iso(),
                "archived_current": archived_current,
            })
            self._save_manifest(root, manifest)
        reloaded, reload_note, reload_requested = self._run_reopen(reopen_fn, p)
        out = {
            "ok": True,
            "path": str(p),
            "version_id": target["id"],
            "previous_version_id": previous,
            "archived_current_as": archived_current,
            "archive_path": str(self._safe_archived_path(root, target.get("file"))),
            "reloaded": reloaded,
            "reload_requested": reload_requested,
            "reload_note": reload_note,
            "undo_hint": f"Roll back to {previous} to undo this rollback.",
        }
        if recovered:
            out["recovered_pending"] = recovered
        return out


def default_manager(
    *,
    state_dir: Path | None = None,
    persist_pending: bool | None = None,
    lock_timeout_sec: float = 10.0,
) -> FlpTransactionManager:
    """Create a transaction manager configured for durable pending-transaction persistence."""
    persist = state_store.is_persistence_enabled() if persist_pending is None else bool(persist_pending)
    return FlpTransactionManager(
        lock_timeout_sec=lock_timeout_sec,
        state_dir=state_dir,
        persist_pending=persist,
    )


__all__ = [
    "FlpTransactionManager",
    "PENDING_TX_TTL_SEC",
    "SUPPORTED_OPS",
    "default_manager",
    "parse_fl_window_title",
    "recent_flp_paths",
    "resolve_live_project_path",
    "store_dir",
]
