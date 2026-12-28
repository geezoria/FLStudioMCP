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

import contextlib
import logging
import os
import re
import sys
import time
from collections.abc import Callable, Iterator
from pathlib import Path, PureWindowsPath
from typing import Any

from .. import flp_builder, flp_parser, flp_writer, path_guard, paths, state_store
from . import _compiler, _manager, _ops, _persistence
from ._compiler import (
    _apply_post_build_ops,
    _apply_routing_op,
    _compile_kwargs,
    _fl_has_unsaved_changes,
    _has_build_ops,
    _run_reopen,
    compile_transaction,
    preview_transaction,
)
from ._manager import FlpTransactionManager, default_manager
from ._ops import (
    _POST_BUILD_OPS,
    SUPPORTED_OPS,
    SURGICAL_OPS,
    VALID_OPS,
    _check_pattern_conflicts,
    _optional_int,
    _rehydrate_ops,
    _require_list_of_dicts,
    _routing_backend,
    _summarize_ops,
    _validate_automation_op,
    _validate_graft_op,
    _validate_op,
    _validate_route_flags,
    _validate_routing_op,
)
from ._persistence import (
    _ARCHIVE_NAME_RE,
    _BYTES_B64_KEY,
    _FL_MACRO_PREFIX_RE,
    _TX_STATE_NAMESPACE,
    _VERSION_ID_RE,
    MANIFEST_NAME,
    MANIFEST_SCHEMA,
    MAX_OPS_PER_TRANSACTION,
    MAX_PENDING_TRANSACTIONS,
    PENDING_TX_TTL_SEC,
    STORE_DIRNAME,
    _atomic_write_bytes,
    _atomic_write_json,
    _check_op_asset_paths,
    _check_rehydrated_asset_path,
    _decode_json_safe,
    _encode_json_safe,
    _hide_on_windows,
    _is_tx_expired,
    _now_iso,
    _project_file,
    _safe_stem,
    _sha256_bytes,
    _sha256_file,
    _Transaction,
    store_dir,
)

log = logging.getLogger(__name__)

UNSAVED_HINT = (
    "Save the project once in FL Studio (Ctrl+S / Cmd+S) so it has a real .flp path on disk, then retry."
)
AMBIGUOUS_HINT = "Multiple recent .flp files share this filename; pass project_path explicitly."

_FL_KEY_RE = re.compile(r"^FL Studio \d+$", re.IGNORECASE)
# Only the program segment of a window title ("FL Studio", "FL Studio 2026", "FL Studio 21.2.3").
_FL_TITLE_SEGMENT_RE = re.compile(r"^FL Studio(?:\s+\d+(?:\.\d+)*)?$", re.IGNORECASE)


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

    from .. import mac_reg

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
            from ..mac_reg import reg_xml_path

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


def _tx_summary(tx: _Transaction) -> dict[str, Any]:
    """Describe the synchronized queue without reading or updating version history."""
    counts, op_names = _summarize_ops(tx.ops)
    out: dict[str, Any] = {
        "ok": True, "tx_id": tx.tx_id, "path": str(tx.path), "project_path": str(tx.path),
        "label": tx.label, "created": tx.created, "beats_per_bar": tx.beats_per_bar,
        "base_sha256": tx.base_sha256, "op_count": len(op_names),
        "ops": counts, "op_sequence": op_names, "clock_schema_version": tx.clock_schema_version,
    }
    if tx.asset_missing:
        out["asset_missing"], out["missing_assets"] = True, list(tx.missing_assets)
    if tx.needs_repreview:
        out["needs_repreview"] = True
    return out


def _tx_op_ids(ops: Any) -> tuple[str, ...]:
    return tuple(_ops._op_identity(o, i) for i, o in enumerate(ops or ()) if isinstance(o, dict))


def _check_persisted_tx_unchanged(
    tx_id: str, expected_op_ids: tuple[str, ...], *, state_dir: Path | None,
) -> str | None:
    """Return None if ``tx_id`` is active on disk with exact ``expected_op_ids``, else
    ``'aborted'``, ``'modified'``, or ``'io_error'``."""
    status, data = _persistence._load_pending_state_status(state_dir)
    if status == "io_error":
        return "io_error"
    if status != "ok" or not isinstance(data, dict):
        return "aborted"
    deleted = {tid for tid in (data.get("deleted_ids") or ()) if isinstance(tid, str)}
    if tx_id in deleted:
        return "aborted"
    for row in (data.get("transactions") if isinstance(data.get("transactions"), list) else ()):
        if isinstance(row, dict) and row.get("tx_id") == tx_id:
            return None if _tx_op_ids(row.get("ops")) == expected_op_ids else "modified"
    return "aborted"


def _tx_modified_response(tx_id: str, path: Path, reason: str) -> dict[str, Any]:
    return {
        "ok": False, "error": "concurrent_edit", "reason": reason,
        "tx_id": tx_id, "tx_open": True, "path": str(path),
        "hint": (
            "Another client queued edits onto this transaction while committing (or transaction state "
            "could not be verified). Nothing was written and the transaction remains open with all "
            "queued ops; preview or retry commit()."
        ),
    }


@contextlib.contextmanager
def _atomic_tx_claim(
    mgr: Any, tx_id: str, compiled_op_ids: tuple[str, ...], *, enabled: bool,
) -> Iterator[tuple[bool, str | None]]:
    """Hold the cross-process transactions lock across final tx check, replace, and tombstone."""
    if not enabled:
        yield True, None
        return
    with state_store.state_lock(_TX_STATE_NAMESPACE, base_dir=mgr._state_dir, always_lock=True):
        tx_state = _check_persisted_tx_unchanged(tx_id, compiled_op_ids, state_dir=mgr._state_dir)
        if tx_state is not None:
            yield False, f"transaction_{tx_state}"
            return
        yield True, None


def _replace_with_precheck(
    path: Path, data: bytes, *,
    check_concurrent: Callable[[], tuple[bool, str | None]] | None = None,
    before_replace: Callable[[], None] | None = None,
    claim_tx: Callable[[], Any] | None = None,
    on_replaced: Callable[[], None] | None = None,
) -> tuple[bool, str | None]:
    """Stage & flush ``data``, run ``check_concurrent``, persist pending intent, re-check, claim tx, then replace."""
    use_staged = _atomic_write_bytes is _persistence._atomic_write_bytes
    tmp: str | None = None
    try:
        if use_staged:
            tmp = _persistence._stage_temp_bytes(path, data)
        if check_concurrent is not None:
            abort, reason = check_concurrent()
            if abort:
                return False, reason
        if before_replace is not None:
            before_replace()
        if use_staged and tmp is not None and check_concurrent is not None:
            abort, reason = check_concurrent()
            if abort:
                return False, reason
        cm = claim_tx() if claim_tx is not None else contextlib.nullcontext((True, None))
        with cm as (ok_claim, claim_reason):
            if not ok_claim:
                return False, claim_reason
            if use_staged and tmp is not None:
                os.replace(tmp, path)
                tmp = None
            else:
                _atomic_write_bytes(path, data)
            if on_replaced is not None:
                on_replaced()
        return True, None
    finally:
        if tmp is not None:
            with contextlib.suppress(OSError):
                os.unlink(tmp)


__all__ = [
    "AMBIGUOUS_HINT",
    "FlpTransactionManager",
    "MANIFEST_NAME",
    "MANIFEST_SCHEMA",
    "MAX_OPS_PER_TRANSACTION",
    "MAX_PENDING_TRANSACTIONS",
    "PENDING_TX_TTL_SEC",
    "STORE_DIRNAME",
    "SUPPORTED_OPS",
    "SURGICAL_OPS",
    "UNSAVED_HINT",
    "VALID_OPS",
    "_ARCHIVE_NAME_RE",
    "_BYTES_B64_KEY",
    "_FL_KEY_RE",
    "_FL_MACRO_PREFIX_RE",
    "_FL_TITLE_SEGMENT_RE",
    "_POST_BUILD_OPS",
    "_TX_STATE_NAMESPACE",
    "_Transaction",
    "_VERSION_ID_RE",
    "_apply_post_build_ops",
    "_apply_routing_op",
    "_atomic_write_bytes",
    "_atomic_write_json",
    "_case_insensitive_fs",
    "_check_op_asset_paths",
    "_check_pattern_conflicts",
    "_check_rehydrated_asset_path",
    "_compile_kwargs",
    "_compiler",
    "_decode_json_safe",
    "_encode_json_safe",
    "_fl_has_unsaved_changes",
    "_has_build_ops",
    "_hide_on_windows",
    "_is_tx_expired",
    "_mac_mru_groups",
    "_mac_mru_values",
    "_manager",
    "_mru_sort_key",
    "_now_iso",
    "_ops",
    "_optional_int",
    "_ordered_mru_paths",
    "_persistence",
    "_project_file",
    "_recent_mru_entries",
    "_rehydrate_ops",
    "_require_list_of_dicts",
    "_routing_backend",
    "_run_reopen",
    "_safe_stem",
    "_same_name",
    "_sha256_bytes",
    "_sha256_file",
    "_summarize_ops",
    "_title_fl_rank",
    "_unsaved",
    "_validate_automation_op",
    "_validate_graft_op",
    "_validate_op",
    "_validate_route_flags",
    "_validate_routing_op",
    "_windows_mru_groups",
    "_windows_mru_values",
    "compile_transaction",
    "default_manager",
    "flp_builder",
    "flp_parser",
    "flp_writer",
    "log",
    "parse_fl_window_title",
    "path_guard",
    "paths",
    "preview_transaction",
    "recent_flp_paths",
    "resolve_live_project_path",
    "state_store",
    "store_dir",
    "time",
]
