"""Two-Worlds Live <-> Offline Project Sync Engine for FL Studio `.flp` files.

Tracks the boundary between the `.flp` project loaded in interactive FL Studio's
memory ("Live World") and the `.flp` revision on disk written by offline tools
(`fl_flp`: `tx_commit`, `version_rollback`, `flp_build`, `arrange_song`,
`midi_to_flp`) ("Offline World").

Sync baselines live in memory by default (so tests never leak files into
`~/.flmcp/state/`) and persist durably via `state_store` (`"project_sync"`)
only when explicitly enabled (`state_store.env_requests_persistence()`,
`persist=True`, or an explicit `state_dir`).

Pure standard library plus fLMCP's light modules (`state_store`, `fl_windows`,
`flp_transaction`, `path_guard`). Never prints to stdout.
"""

from __future__ import annotations

import copy
import datetime as _dt
import hashlib
import inspect
import json
import logging
import math
import ntpath
import os
import re
import struct
import sys
import threading
import time
from collections import OrderedDict
from collections.abc import Callable
from functools import lru_cache
from pathlib import Path, PurePath, PureWindowsPath
from typing import Any

from . import fl_windows, flp_parser, flp_transaction, path_guard, state_store

log = logging.getLogger(__name__)

SYNC_STATE_NAMESPACE = "project_sync"
SYNC_STATES: tuple[str, ...] = (
    "missing",
    "fl_closed",
    "different_project",
    "fl_dirty",
    "disk_ahead",
    "diverged",
    "in_sync",
)
DEFAULT_MAX_PROJECTS = 128
MAX_SAVE_WAIT_SEC = 60.0
DEFAULT_MACOS_REOPEN_CONFIRM_SEC = 3.0
# A clean restart would refuse for the same reason as the hand-off, so don't suggest it.
_UNSAFE_TO_RESTART = frozenset(
    {"unsaved_changes", "unsaved_state_unknown", "recording", "dialog_open", "multiple_fl_instances"}
)
_CHUNK_SIZE = 1 << 20
_MAX_TOMBSTONES = 512

_FL_TITLE_SEGMENT_RE = re.compile(r"^FL Studio(?:\s+\d+(?:\.\d+)*)?$", re.IGNORECASE)
_DIRTY_TAG_RE = re.compile(r"(?:\s*[\(\[]\s*(?:unsaved|modified)\s*[\)\]])+\s*$", re.IGNORECASE)


def _now_iso() -> str:
    return _dt.datetime.now(_dt.timezone.utc).isoformat(timespec="seconds")


def _guard_project_path(flp_path: str | Path) -> Path:
    return path_guard.guard_path(flp_path, mode="read", purpose="project", allow_missing=True)


def _pure_path(path: str | Path) -> PurePath:
    """Return a PurePath honoring Windows separators when win32 is simulated on POSIX."""
    if sys.platform == "win32" and os.name != "nt":
        return PureWindowsPath(str(path))
    return path if isinstance(path, PurePath) else Path(path)


def _project_key(path: str | Path) -> str:
    if sys.platform == "win32" and os.name != "nt":
        norm = ntpath.normpath(str(path).replace("/", "\\")).replace("\\", "/")
        return norm.casefold()
    return state_store.canonical_path_key(path).replace("\\", "/")


def _is_fl_running() -> bool:
    try:
        from . import fl_render

        return int(fl_render._check_fl_instance_count(fresh=True)) > 0
    except Exception:  # noqa: BLE001 - best-effort process check
        log.debug("Could not query running FL Studio instances", exc_info=True)
        return False


def _read_fl_title() -> str | None:
    try:
        title = fl_windows.fl_main_window_title()
        return str(title) if isinstance(title, str) and title.strip() else None
    except Exception:  # noqa: BLE001 - best-effort window inspection
        log.debug("Could not read FL Studio main window title", exc_info=True)
        return None


def _parse_title_info(fl_title: str | None) -> tuple[str | None, bool]:
    """Return ``(project_stem_or_empty_or_None, is_dirty)`` from an FL window caption.

    * Returns ``(None, False)`` when ``fl_title`` is None or blank (title unavailable).
    * Returns ``("", is_dirty)`` when FL's title names only FL Studio itself (blank/new
      project with no filename).
    * Otherwise returns ``(stem, is_dirty)`` for the open project name, detecting
      trailing ``*`` markers or ``(unsaved)`` / ``[modified]`` indicators.
    """
    if not isinstance(fl_title, str):
        return None, False
    raw = fl_title.strip()
    if not raw:
        return None, False

    parts = [p.strip() for p in raw.split(" - ") if p.strip()]
    is_dirty = (
        raw.endswith("*")
        or any(p.endswith("*") for p in parts)
        or bool(_DIRTY_TAG_RE.search(raw))
        or any(bool(_DIRTY_TAG_RE.search(p)) for p in parts)
    )

    kept: list[str] = []
    for part in parts:
        cleaned_seg = _DIRTY_TAG_RE.sub("", part.rstrip("*").strip()).strip()
        if not cleaned_seg or _FL_TITLE_SEGMENT_RE.match(cleaned_seg):
            continue
        kept.append(cleaned_seg)

    if not kept:
        return "", is_dirty

    joined = " - ".join(kept).strip().rstrip("*").strip()
    joined = _DIRTY_TAG_RE.sub("", joined).strip()
    if not joined:
        return "", is_dirty

    basename = PureWindowsPath(joined).name if ("\\" in joined or "/" in joined) else joined
    if basename.casefold().endswith(".flp") and len(basename) > 4:
        stem = basename[:-4].strip()
    else:
        stem = basename.strip()
    return stem, is_dirty


def _read_manifest_version_id(path: Path, disk_sha256: str | None) -> str | None:
    """Read-only lookup of the archived version id matching ``disk_sha256``, if any."""
    if not disk_sha256 or _pure_path(path).suffix.lower() != ".flp":
        return None
    try:
        manifest_path = flp_transaction.store_dir(path) / flp_transaction.MANIFEST_NAME
        if not manifest_path.is_file():
            return None
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    if not isinstance(manifest, dict):
        return None
    versions = manifest.get("versions")
    if not isinstance(versions, list):
        return None
    for entry in reversed(versions):
        if isinstance(entry, dict) and entry.get("sha256") == disk_sha256 and isinstance(entry.get("id"), str):
            return entry["id"]
    return None


def _build_reload_guidance(path: Path, *, fl_running: bool) -> dict[str, Any]:
    """Return platform-accurate reload guidance reconciled with ``fl_running``."""
    base: dict[str, Any] = {}
    try:
        raw = fl_windows.reload_project_guidance(path)
        if isinstance(raw, dict):
            base = copy.deepcopy(raw)
    except Exception:  # noqa: BLE001 - guidance must never fail status queries
        log.debug("reload_project_guidance failed for %s", path, exc_info=True)

    if base and ("fl_running" not in base or bool(base["fl_running"]) == fl_running) and base.get("platform", sys.platform) == sys.platform:
        return base

    filename = _pure_path(path).name
    mru = base.get("mru") if isinstance(base.get("mru"), dict) else {
        "in_mru": False,
        "index": None,
        "position": None,
        "is_most_recent": False,
        "recent_count": 0,
        "filename_match": False,
    }
    in_mru = bool(mru.get("in_mru"))
    pos = mru.get("position")

    if sys.platform == "darwin":
        can_trigger_directly = True
        requires_manual = False
        method = "open_apple_event"
        guidance = (
            f"Live reload can be triggered directly on macOS via reopen_project_in_fl() for '{filename}'."
        )
    elif sys.platform == "win32":
        if fl_running:
            can_trigger_directly = True
            requires_manual = False
            method = "hand_to_running_fl"
            manual_step = (
                f"File > Recent files (item #{pos} in FL's MRU list)" if in_mru and pos is not None
                else f"File > Recent files -> {filename} (or File > Open '{path}')"
            )
            guidance = (
                f"reopen_project_in_fl() can open '{filename}' in the running FL Studio while FL has no unsaved "
                f"changes. Otherwise reopen it via {manual_step}, then call sync_handoff(mode='mark_reloaded') "
                f"or click 'Mark Reloaded' in Session Console."
            )
        else:
            can_trigger_directly = True
            requires_manual = False
            method = "launch_fl64"
            guidance = (
                f"FL Studio is closed on Windows; reopen_project_in_fl() can launch FL64.exe "
                f"directly with '{filename}'."
            )
    else:
        can_trigger_directly = False
        requires_manual = True
        method = "unsupported"
        guidance = (
            f"Automatic project reload is not supported on {sys.platform}. "
            f"Open '{filename}' manually in FL Studio."
        )

    return {
        **base,
        "platform": sys.platform,
        "path": str(path),
        "filename": filename,
        "exists": path.is_file(),
        "fl_running": fl_running,
        "fl_running_instances": max(1, int(base.get("fl_running_instances") or 0)) if fl_running else 0,
        "can_trigger_directly": can_trigger_directly,
        "requires_manual_recent_files": requires_manual,
        "method": method,
        "mru": mru,
        "guidance": guidance,
    }


def validate_flp_framing(data: bytes) -> tuple[bool, str | None]:
    """Validate complete ``FLhd`` + ``FLdt`` container framing for an `.flp` byte buffer.

    Returns ``(True, None)`` when ``data`` has a valid 6-byte ``FLhd`` header
    (format 0, non-zero PPQ) followed by an ``FLdt`` chunk whose declared length
    matches ``len(data) - 22``; otherwise returns ``(False, reason)``.
    """
    return _validate_flp_header_and_size(data[:22], len(data))


def _validate_flp_header_and_size(head: bytes, total_size: int) -> tuple[bool, str | None]:
    if total_size < 22 or len(head) < 22 or head[:4] != b"FLhd":
        return False, "truncated_or_missing_flhd"
    hsize, fmt, _channel_count, ppq = struct.unpack_from("<IHHH", head, 4)
    if hsize != 6:
        return False, f"invalid_flhd_size:{hsize}"
    if fmt != 0 or ppq <= 0:
        return False, "invalid_flhd_fields"
    if head[14:18] != b"FLdt":
        return False, "missing_fldt"
    dt_len = struct.unpack_from("<I", head, 18)[0]
    if 22 + dt_len != total_size:
        return False, f"incomplete_fldt:{total_size - 22}/{dt_len}"
    return True, None


def _looks_like_partial_flp(head: bytes, total_size: int, flp_valid: bool) -> bool:
    if flp_valid:
        return False
    if total_size <= 0:
        return True
    if total_size <= 4 and b"FLhd".startswith(head):
        return True
    if head[:4] == b"FLhd":
        rest = head[4:min(22, total_size)]
        return (b"FLdt" in head[:22]) or any(b < 0x20 or b >= 0x7F for b in rest)
    return False


def _archive_disk_preimage(path: Path, *, label: str) -> dict[str, Any]:
    """Archive current disk `.flp` bytes in the project's version store before a forced save."""
    if not path.is_file():
        return {"ok": True, "version_id": None, "archive_path": None, "sha256": None}
    if _pure_path(path).suffix.lower() != ".flp":
        return {"ok": True, "version_id": None, "archive_path": None, "sha256": None}
    from .flp_transaction import _persistence as _txp

    disk_bytes = path.read_bytes()
    sha = _txp._sha256_bytes(disk_bytes)
    root = flp_transaction.store_dir(path)
    created_store = not root.exists()
    with _txp._store_lock(root, 10.0):
        if created_store:
            _txp._hide_on_windows(root.parent.parent)
        manifest = _txp._load_manifest(root, path)
        existing = _txp._find_by_sha(manifest, sha)
        if existing is not None and not _txp._heal_archived(root, existing, disk_bytes):
            existing = None
        if existing is None:
            existing = _txp._archive_version(
                root,
                manifest,
                disk_bytes,
                kind="pre_force_save",
                parent=manifest.get("head"),
                label=label,
            )
            manifest.setdefault("events", []).append({
                "type": "pre_force_save",
                "version_id": existing["id"],
                "ts": _now_iso(),
                "path": str(path),
            })
            _txp._save_manifest(root, manifest)
        archive_path = _txp._safe_archived_path(root, existing.get("file"))
    return {
        "ok": True,
        "version_id": existing["id"],
        "archive_path": str(archive_path),
        "sha256": sha,
    }


@lru_cache(maxsize=32)
def _song_title(path: str, sha256: str) -> str | None:  # `sha256` keys the cache: a new save is read again
    """The title from File > Project info saved in an `.flp`, or None."""
    try:
        return flp_parser.song_title(path)
    except (OSError, ValueError) as exc:
        log.debug("Could not read the song title of %s: %s", path, exc)
        return None


def _title_names_project(fl_title: str | None, path: Path, sha256: str | None) -> bool:
    """Whether FL's window title can belong to `path`; True when it names no project at all.

    FL shows the song title in place of the file name when the project has one.
    """
    stem, _ = _parse_title_info(fl_title)
    if stem is None or stem.casefold() == _pure_path(path).stem.casefold():
        return True
    if not stem or sha256 is None or ".flp" in str(fl_title).casefold():
        return False
    song = _song_title(str(path), sha256)
    # The same clean-up as FL's title, so a song called "Mix *" still matches itself.
    return bool(song) and (_parse_title_info(song)[0] or "").casefold() == stem.casefold()


def file_fingerprint(flp_path: str | Path) -> dict[str, Any]:
    """Compute a deterministic content + metadata fingerprint for ``flp_path``.

    Returns a plain JSON dict with ``exists``, ``sha256``, ``size``, and
    ``mtime_ns`` (plus resolved ``path`` and ``FLhd``/``FLdt`` framing checks).
    Raises ``ValueError`` if ``flp_path`` fails :func:`path_guard.guard_path`.
    """
    path = _guard_project_path(flp_path)
    try:
        st = path.stat()
        if not path.is_file():
            return {
                "exists": False,
                "path": str(path),
                "sha256": None,
                "size": None,
                "mtime_ns": None,
                "flp_valid": False,
                "flp_partial": False,
                "flp_error": "missing",
            }
        digest = hashlib.sha256()
        head = bytearray()
        total_size = 0
        with path.open("rb") as fh:
            for chunk in iter(lambda: fh.read(_CHUNK_SIZE), b""):
                if len(head) < 22:
                    head.extend(chunk[: 22 - len(head)])
                total_size += len(chunk)
                digest.update(chunk)
        flp_valid, flp_error = _validate_flp_header_and_size(bytes(head), total_size)
        flp_partial = _looks_like_partial_flp(bytes(head), total_size, flp_valid)
        return {
            "exists": True,
            "path": str(path),
            "sha256": digest.hexdigest(),
            "size": int(total_size),
            "mtime_ns": int(st.st_mtime_ns),
            "flp_valid": flp_valid,
            "flp_partial": flp_partial,
            "flp_error": flp_error,
        }
    except OSError:
        return {
            "exists": False,
            "path": str(path),
            "sha256": None,
            "size": None,
            "mtime_ns": None,
            "flp_valid": False,
            "flp_partial": False,
            "flp_error": "io_error",
        }


def _clean_opt_str(value: Any) -> str | None:
    if value is None:
        return None
    text = str(value).strip()
    return text or None


def _clean_opt_int(value: Any) -> int | None:
    if isinstance(value, bool) or not isinstance(value, int):
        return None
    return int(value)


def _classify_persisted_record(raw: Any) -> tuple[str, dict[str, Any] | None, str | None]:
    """Classify a persisted project_sync row as ``'ok'``, ``'defer'``, or ``'drop'``."""
    if not isinstance(raw, dict):
        return "drop", None, None
    raw_path = raw.get("project_path")
    if not isinstance(raw_path, str) or not raw_path.strip():
        return "drop", None, None
    if "\x00" in raw_path or any(ord(ch) < 0x20 for ch in raw_path):
        return "drop", None, None
    try:
        guarded = _guard_project_path(raw_path)
    except ValueError as exc:
        log.debug("Deferring persisted project_sync record blocked by path_guard: %s", exc)
        return "defer", copy.deepcopy(raw), _project_key(raw_path)

    updated_raw = raw.get("updated_at")
    updated_at = (
        float(updated_raw)
        if not isinstance(updated_raw, bool)
        and isinstance(updated_raw, (int, float))
        and math.isfinite(updated_raw)
        else time.time()
    )
    op_count_raw = raw.get("commit_op_count", 0)
    op_count = (
        max(0, int(op_count_raw))
        if not isinstance(op_count_raw, bool) and isinstance(op_count_raw, int)
        else 0
    )
    rec = {
        "project_path": str(guarded),
        "project_name": str(raw.get("project_name") or _pure_path(guarded).name),
        "live_sha256": _clean_opt_str(raw.get("live_sha256")),
        "live_mtime_ns": _clean_opt_int(raw.get("live_mtime_ns")),
        "live_size": _clean_opt_int(raw.get("live_size")),
        "live_version_id": _clean_opt_str(raw.get("live_version_id")),
        "live_source": _clean_opt_str(raw.get("live_source")),
        "live_recorded_at": _clean_opt_str(raw.get("live_recorded_at")),
        "reloaded_at": _clean_opt_str(raw.get("reloaded_at")),
        "fl_title": _clean_opt_str(raw.get("fl_title")),
        "disk_ahead": bool(raw.get("disk_ahead", False)),
        "disk_sha256": _clean_opt_str(raw.get("disk_sha256")),
        "disk_mtime_ns": _clean_opt_int(raw.get("disk_mtime_ns")),
        "disk_version_id": _clean_opt_str(raw.get("disk_version_id")),
        "commit_summary": str(raw.get("commit_summary") or ""),
        "commit_op_count": op_count,
        "commit_source": _clean_opt_str(raw.get("commit_source")),
        "commit_at": _clean_opt_str(raw.get("commit_at")),
        "updated_at": updated_at,
    }
    return "ok", rec, _project_key(guarded)


def _normalize_persisted_record(raw: Any) -> dict[str, Any] | None:
    status, rec, _key = _classify_persisted_record(raw)
    return rec if status == "ok" else None


class ProjectSyncTracker:
    """Thread-safe tracker of Live FL Studio vs. Offline Disk `.flp` revisions.

    By default runs purely in memory (``persist=False``) so unit tests never
    touch ``~/.flmcp/state/``. Pass ``persist=True`` or an explicit ``state_dir``
    to persist baselines durably in ``state_store`` under ``"project_sync"``.
    """

    def __init__(
        self,
        *,
        persist: bool | None = None,
        state_dir: Path | str | None = None,
        max_projects: int = DEFAULT_MAX_PROJECTS,
    ) -> None:
        if isinstance(max_projects, bool) or not isinstance(max_projects, int) or max_projects < 1:
            raise ValueError("max_projects must be an integer >= 1")
        self._lock = threading.RLock()
        self._projects: OrderedDict[str, dict[str, Any]] = OrderedDict()
        self._deferred_rows: dict[str, dict[str, Any]] = {}
        self._deleted_keys: set[str] = set()
        self._dirty_keys: set[str] = set()
        self._max_projects = int(max_projects)
        self._state_dir: Path | None = Path(state_dir).expanduser() if state_dir is not None else None
        if persist is None:
            self._persist = self._state_dir is not None
        else:
            self._persist = bool(persist)
        self._load_failed = False
        if self._persist and state_store.is_persistence_enabled():
            self._load_persisted()

    @property
    def persist(self) -> bool:
        return self._persist

    @property
    def state_dir(self) -> Path | None:
        return self._state_dir

    @staticmethod
    def file_fingerprint(flp_path: str | Path) -> dict[str, Any]:
        return file_fingerprint(flp_path)

    # -- persistence ---------------------------------------------------------

    def _parse_persisted(self, data: Any) -> tuple[list[dict[str, Any]], dict[str, dict[str, Any]]]:
        if not isinstance(data, dict):
            return [], {}
        raw_list = data.get("projects")
        if not isinstance(raw_list, list):
            return [], {}
        out: list[dict[str, Any]] = []
        deferred: dict[str, dict[str, Any]] = {}
        for row in raw_list:
            status, rec, key = _classify_persisted_record(row)
            if status == "ok" and rec is not None:
                out.append(rec)
            elif status == "defer" and rec is not None and key is not None:
                deferred[key] = rec
        out.sort(key=lambda r: float(r.get("updated_at") or 0.0))
        return out[-self._max_projects:], deferred

    def _load_persisted(self) -> None:
        status, data = state_store.load_state_status(SYNC_STATE_NAMESPACE, base_dir=self._state_dir)
        if status == "io_error":
            with self._lock:
                self._load_failed = True
            return
        with self._lock:
            self._load_failed = False
            if status != "ok":
                return
            records, deferred = self._parse_persisted(data)
            for rec in records:
                key = _project_key(rec["project_path"])
                self._projects[key] = rec
            for key, raw_row in deferred.items():
                if key not in self._projects:
                    self._deferred_rows[key] = raw_row
            self._evict_locked()

    def _refresh_from_disk_locked(self) -> bool:
        """Reload fresher peer updates and tombstones from persisted ``project_sync`` state.

        Caller holds ``self._lock``. Ensures a stale tracker always observes newer
        peer ``record_disk_commit`` / ``record_live_baseline`` / ``clear`` transitions
        before computing sync status or authorizing ``prepare_save_handoff``.
        """
        if not self._persist or not state_store.is_persistence_enabled():
            return not self._load_failed
        status, data = state_store.load_state_status(SYNC_STATE_NAMESPACE, base_dir=self._state_dir)
        if status == "io_error":
            self._load_failed = True
            return False
        self._load_failed = False
        if status != "ok":
            return True
        disk_records, disk_deferred = self._parse_persisted(data)
        disk_deleted = self._parse_deleted_tombstones(data)
        disk_cleared_raw = data.get("cleared_at") if isinstance(data, dict) else None
        disk_cleared_at = (
            float(disk_cleared_raw)
            if isinstance(disk_cleared_raw, (int, float))
            and not isinstance(disk_cleared_raw, bool)
            and math.isfinite(disk_cleared_raw)
            else None
        )
        case_insensitive = sys.platform in ("win32", "darwin")
        local_deleted_folded = {k.casefold() for k in self._deleted_keys} if case_insensitive else set()
        local_dirty_folded = {k.casefold() for k in self._dirty_keys} if case_insensitive else set()
        disk_deleted_folded = {k.casefold(): ts for k, ts in disk_deleted.items()} if case_insensitive else {}

        def _is_local_deleted(k: str) -> bool:
            return (k.casefold() in local_deleted_folded) if case_insensitive else (k in self._deleted_keys)

        def _is_local_dirty(k: str) -> bool:
            return (k.casefold() in local_dirty_folded) if case_insensitive else (k in self._dirty_keys)

        def _disk_tombstone_ts(k: str) -> float | None:
            return disk_deleted_folded.get(k.casefold()) if case_insensitive else disk_deleted.get(k)

        disk_active_keys: set[str] = set()
        for rec in disk_records:
            key = _project_key(rec["project_path"])
            if _is_local_deleted(key):
                continue
            existing_key = self._resolve_key_locked(key)
            disk_active_keys.add(existing_key)
            local = self._projects.get(existing_key)
            if local is None:
                self._projects[existing_key] = rec
            elif (
                not _is_local_dirty(existing_key)
                or float(rec.get("updated_at") or 0.0) >= float(local.get("updated_at") or 0.0)
            ):
                self._projects[existing_key] = rec
                self._projects.move_to_end(existing_key)

        for existing_key in list(self._projects):
            if existing_key in disk_active_keys or _is_local_dirty(existing_key):
                continue
            local_ts = float(self._projects[existing_key].get("updated_at") or 0.0)
            tomb_ts = _disk_tombstone_ts(existing_key)
            if (tomb_ts is not None and tomb_ts >= local_ts) or (
                disk_cleared_at is not None and disk_cleared_at >= local_ts
            ):
                del self._projects[existing_key]

        for dkey, raw_row in disk_deferred.items():
            if dkey not in self._projects and not _is_local_deleted(dkey):
                self._deferred_rows.setdefault(dkey, raw_row)
        self._evict_locked()
        return True

    def _recover_failed_load_locked(self) -> bool:
        if not self._load_failed:
            return True
        return self._refresh_from_disk_locked()

    def _evict_locked(self) -> None:
        while len(self._projects) > self._max_projects:
            self._projects.popitem(last=False)

    @staticmethod
    def _parse_deleted_tombstones(data: Any) -> dict[str, float]:
        if not isinstance(data, dict):
            return {}
        raw = data.get("deleted")
        if not isinstance(raw, dict):
            return {}
        out: dict[str, float] = {}
        for k, ts in raw.items():
            if not isinstance(k, str) or not k.strip():
                continue
            if isinstance(ts, bool) or not isinstance(ts, (int, float)) or not math.isfinite(ts):
                continue
            out[k] = float(ts)
        return out

    @staticmethod
    def _trim_tombstones(tombstones: dict[str, float]) -> dict[str, float]:
        if len(tombstones) <= _MAX_TOMBSTONES:
            return tombstones
        newest = sorted(tombstones.items(), key=lambda kv: kv[1])[-_MAX_TOMBSTONES:]
        return dict(newest)

    def _persist_locked(
        self,
        *,
        full_clear: bool = False,
        touched_key: str | None = None,
        delete_only: bool = False,
    ) -> bool:
        """Persist only locally touched records + durable deletion tombstones under lock.

        Returns True if disk contained any key deleted by this call.
        """
        if not self._persist or not state_store.is_persistence_enabled():
            return False
        if full_clear:
            now = time.time()

            def _clear_merge(disk: dict[str, Any] | None) -> dict[str, Any]:
                tombstones = self._parse_deleted_tombstones(disk)
                disk_records, disk_deferred = self._parse_persisted(disk)
                for rec in disk_records:
                    tombstones[_project_key(rec["project_path"])] = now
                for dkey in disk_deferred:
                    tombstones[dkey] = now
                tombstones = self._trim_tombstones(tombstones)
                out: dict[str, Any] = {"projects": [], "cleared_at": now}
                if tombstones:
                    out["deleted"] = tombstones
                return out

            try:
                state_store.update_state(
                    SYNC_STATE_NAMESPACE,
                    _clear_merge,
                    base_dir=self._state_dir,
                )
                self._dirty_keys.clear()
                self._deleted_keys.clear()
            except (TimeoutError, OSError) as exc:
                log.warning("Failed to clear persisted project_sync state: %s", exc)
            return False
        if self._load_failed and not self._recover_failed_load_locked():
            log.warning("Not saving project_sync state: existing file still cannot be read; refusing to overwrite")
            return False

        case_insensitive = sys.platform in ("win32", "darwin")
        now = time.time()
        deleted_keys = set(self._deleted_keys)
        dirty_keys = set(self._dirty_keys)
        if touched_key is not None:
            dirty_keys.add(touched_key)
        deleted_folded = {k.casefold() for k in deleted_keys} if case_insensitive else set()
        dirty_folded = {k.casefold() for k in dirty_keys} if case_insensitive else set()
        touched_folded = touched_key.casefold() if (case_insensitive and touched_key is not None) else None

        def _is_local_deleted(k: str) -> bool:
            return (k.casefold() in deleted_folded) if case_insensitive else (k in deleted_keys)

        def _is_dirty(k: str) -> bool:
            return (k.casefold() in dirty_folded) if case_insensitive else (k in dirty_keys)

        def _is_touched(k: str) -> bool:
            if touched_key is None:
                return False
            return (k.casefold() == touched_folded) if case_insensitive else (k == touched_key)

        local_projects = {
            _project_key(rec["project_path"]): copy.deepcopy(rec)
            for rec in self._projects.values()
        }
        local_deferred = {
            k: copy.deepcopy(raw_row)
            for k, raw_row in self._deferred_rows.items()
            if k not in local_projects and not _is_local_deleted(k)
        }
        disk_had_deleted = False
        merge_ran = False
        pruned_peer_deleted: set[str] = set()

        def _merge(disk: dict[str, Any] | None) -> dict[str, Any] | None:
            nonlocal disk_had_deleted, merge_ran
            merge_ran = True
            disk_records, disk_deferred = self._parse_persisted(disk)
            eff_deleted = self._parse_deleted_tombstones(disk)

            # Remove tombstones for any locally written/dirty key (explicit recreation wins).
            for dkey in list(eff_deleted):
                if _is_dirty(dkey) and not _is_local_deleted(dkey):
                    eff_deleted.pop(dkey, None)

            def _in_tombstones(k: str) -> bool:
                if case_insensitive:
                    folded = k.casefold()
                    return any(tk.casefold() == folded for tk in eff_deleted)
                return k in eff_deleted

            merged_active: dict[str, dict[str, Any]] = {}
            for rec in disk_records:
                key = _project_key(rec["project_path"])
                if _is_local_deleted(key):
                    disk_had_deleted = True
                    continue
                merged_active[key] = rec
            for key in disk_deferred:
                if _is_local_deleted(key):
                    disk_had_deleted = True

            if delete_only and not disk_had_deleted:
                return None

            # Record durable tombstones for local deletions.
            for dkey in deleted_keys:
                if case_insensitive:
                    folded = dkey.casefold()
                    for existing_tk in list(eff_deleted):
                        if existing_tk.casefold() == folded:
                            eff_deleted.pop(existing_tk, None)
                eff_deleted[dkey] = now
            eff_deleted = self._trim_tombstones(eff_deleted)

            # Merge ONLY locally dirty (mutated) records so untouched stale entries never
            # overwrite peer updates or resurrect baselines cleared by a peer.
            for key, rec in local_projects.items():
                if _is_local_deleted(key):
                    continue
                if not _is_dirty(key):
                    if _in_tombstones(key):
                        pruned_peer_deleted.add(key)
                    continue
                existing = merged_active.get(key)
                if existing is not None:
                    disk_ts = float(existing.get("updated_at") or 0.0)
                    local_ts = float(rec.get("updated_at") or 0.0)
                    if (local_ts >= disk_ts) if _is_touched(key) else (local_ts > disk_ts):
                        merged_active[key] = rec
                else:
                    merged_active[key] = rec

            active_rows = sorted(
                merged_active.values(),
                key=lambda r: float(r.get("updated_at") or 0.0),
            )[-self._max_projects:]
            active_keys = {_project_key(r["project_path"]) for r in active_rows}

            merged_deferred: dict[str, dict[str, Any]] = {}
            for key, raw_row in disk_deferred.items():
                if key not in active_keys and not _is_local_deleted(key):
                    merged_deferred[key] = copy.deepcopy(raw_row)
            for key, raw_row in local_deferred.items():
                if key not in active_keys and not _is_local_deleted(key) and not _in_tombstones(key):
                    if key in disk_deferred:
                        merged_deferred[key] = raw_row

            out: dict[str, Any] = {"projects": active_rows + list(merged_deferred.values())}
            if eff_deleted:
                out["deleted"] = eff_deleted
            return out

        try:
            updated = state_store.update_state(
                SYNC_STATE_NAMESPACE,
                _merge,
                base_dir=self._state_dir,
            )
            if updated is not None or (delete_only and merge_ran and not disk_had_deleted):
                self._deleted_keys.difference_update(deleted_keys)
                self._dirty_keys.difference_update(dirty_keys)
                for stale_key in pruned_peer_deleted:
                    self._projects.pop(self._resolve_key_locked(stale_key), None)
        except (TimeoutError, OSError) as exc:
            log.warning("Failed to persist project_sync state: %s", exc)
        return disk_had_deleted

    def _resolve_key_locked(self, key: str) -> str:
        """Return existing matching key in ``self._projects`` (case-insensitive on win32/darwin)."""
        if key in self._projects:
            return key
        if sys.platform in ("win32", "darwin"):
            folded = key.casefold()
            for existing in self._projects:
                if existing.casefold() == folded:
                    return existing
        return key

    def _discard_deleted_key_locked(self, key: str) -> None:
        if sys.platform in ("win32", "darwin"):
            folded = key.casefold()
            self._deleted_keys = {k for k in self._deleted_keys if k.casefold() != folded}
        else:
            self._deleted_keys.discard(key)

    def _put_record_locked(self, key: str, rec: dict[str, Any]) -> None:
        key = self._resolve_key_locked(key)
        self._discard_deleted_key_locked(key)
        self._deferred_rows.pop(key, None)
        if key in self._projects:
            self._projects.move_to_end(key)
        self._projects[key] = rec
        self._dirty_keys.add(key)
        self._evict_locked()
        self._persist_locked(touched_key=key)

    # -- inspection & maintenance --------------------------------------------

    def get_record(self, flp_path: str | Path) -> dict[str, Any] | None:
        path = _guard_project_path(flp_path)
        key = _project_key(path)
        with self._lock:
            self._recover_failed_load_locked()
            rec = self._projects.get(self._resolve_key_locked(key))
            return copy.deepcopy(rec) if rec is not None else None

    def list_tracked(self) -> list[dict[str, Any]]:
        with self._lock:
            self._refresh_from_disk_locked()
            return [copy.deepcopy(r) for r in reversed(self._projects.values())]

    def clear(self, flp_path: str | Path | None = None) -> int:
        with self._lock:
            if flp_path is None:
                removed = len(self._projects) + len(self._deferred_rows)
                self._projects.clear()
                self._deferred_rows.clear()
                self._deleted_keys.clear()
                self._dirty_keys.clear()
                self._load_failed = False
                self._persist_locked(full_clear=True)
                return removed
            path = _guard_project_path(flp_path)
            key = _project_key(path)
            self._recover_failed_load_locked()
            key = self._resolve_key_locked(key)
            self._dirty_keys.discard(key)
            if sys.platform in ("win32", "darwin"):
                folded = key.casefold()
                self._dirty_keys = {k for k in self._dirty_keys if k.casefold() != folded}
            removed = 0
            if key in self._projects:
                del self._projects[key]
                removed = 1
            if key in self._deferred_rows:
                del self._deferred_rows[key]
                removed = 1
            elif sys.platform in ("win32", "darwin"):
                folded = key.casefold()
                for dkey in list(self._deferred_rows):
                    if dkey.casefold() == folded:
                        del self._deferred_rows[dkey]
                        removed = 1
            if self._persist and state_store.is_persistence_enabled():
                self._deleted_keys.add(key)
                removed_on_disk = self._persist_locked(delete_only=(removed == 0))
                if removed_on_disk:
                    removed = 1
            return removed

    # -- core sync transitions -----------------------------------------------

    def record_live_baseline(
        self,
        flp_path: str | Path,
        *,
        version_id: str | None = None,
        fl_title: str | None = None,
        source: str = "live_save",
    ) -> dict[str, Any]:
        """Record the `.flp` hash currently known to be loaded in interactive FL Studio."""
        path = _guard_project_path(flp_path)
        pname = _pure_path(path).name
        fp = file_fingerprint(path)
        key = _project_key(path)
        now_iso = _now_iso()
        eff_version = _clean_opt_str(version_id) or _read_manifest_version_id(path, fp["sha256"])

        with self._lock:
            self._refresh_from_disk_locked()
            key = self._resolve_key_locked(key)
            prev = self._projects.get(key) or {}
            prev_ts = float(prev.get("updated_at") or 0.0)
            now_ts = max(time.time(), prev_ts + 1e-6) if prev_ts > 0.0 else time.time()
            rec: dict[str, Any] = {
                "project_path": str(path),
                "project_name": pname,
                "live_sha256": fp["sha256"],
                "live_mtime_ns": fp["mtime_ns"],
                "live_size": fp["size"],
                "live_version_id": eff_version,
                "live_source": str(source or "live_save"),
                "live_recorded_at": now_iso,
                "reloaded_at": prev.get("reloaded_at"),
                "fl_title": _clean_opt_str(fl_title) if fl_title is not None else prev.get("fl_title"),
                "disk_ahead": False,
                "disk_sha256": fp["sha256"],
                "disk_mtime_ns": fp["mtime_ns"],
                "disk_version_id": eff_version,
                "commit_summary": "",
                "commit_op_count": 0,
                "commit_source": None,
                "commit_at": None,
                "updated_at": now_ts,
            }
            self._put_record_locked(key, rec)

        return {
            "ok": True,
            "project_path": str(path),
            "project_name": pname,
            "exists": fp["exists"],
            "live_sha256": fp["sha256"],
            "disk_sha256": fp["sha256"],
            "live_version_id": eff_version,
            "fl_title": rec["fl_title"],
            "source": rec["live_source"],
            "recorded_at": now_iso,
            "disk_ahead": False,
        }

    def record_disk_commit(
        self,
        flp_path: str | Path,
        *,
        version_id: str | None = None,
        summary: str = "",
        op_count: int = 0,
        source: str = "offline_commit",
    ) -> dict[str, Any]:
        """Record that an offline FLP tool wrote a newer `.flp` revision to disk."""
        path = _guard_project_path(flp_path)
        pname = _pure_path(path).name
        fp = file_fingerprint(path)
        key = _project_key(path)
        now_iso = _now_iso()
        eff_version = _clean_opt_str(version_id) or _read_manifest_version_id(path, fp["sha256"])
        clean_ops = max(0, int(op_count)) if (not isinstance(op_count, bool) and isinstance(op_count, int)) else 0
        clean_summary = str(summary or "").strip()

        with self._lock:
            self._refresh_from_disk_locked()
            key = self._resolve_key_locked(key)
            prev = self._projects.get(key) or {}
            prev_ts = float(prev.get("updated_at") or 0.0)
            now_ts = max(time.time(), prev_ts + 1e-6) if prev_ts > 0.0 else time.time()
            rec: dict[str, Any] = {
                "project_path": str(path),
                "project_name": pname,
                "live_sha256": prev.get("live_sha256"),
                "live_mtime_ns": prev.get("live_mtime_ns"),
                "live_size": prev.get("live_size"),
                "live_version_id": prev.get("live_version_id"),
                "live_source": prev.get("live_source"),
                "live_recorded_at": prev.get("live_recorded_at"),
                "reloaded_at": prev.get("reloaded_at"),
                "fl_title": prev.get("fl_title"),
                "disk_ahead": True,
                "disk_sha256": fp["sha256"],
                "disk_mtime_ns": fp["mtime_ns"],
                "disk_version_id": eff_version,
                "commit_summary": clean_summary,
                "commit_op_count": clean_ops,
                "commit_source": str(source or "offline_commit"),
                "commit_at": now_iso,
                "updated_at": now_ts,
            }
            self._put_record_locked(key, rec)

        return {
            "ok": True,
            "project_path": str(path),
            "project_name": pname,
            "exists": fp["exists"],
            "disk_sha256": fp["sha256"],
            "live_sha256": rec["live_sha256"],
            "disk_version_id": eff_version,
            "live_version_id": rec["live_version_id"],
            "commit_summary": clean_summary,
            "op_count": clean_ops,
            "source": rec["commit_source"],
            "committed_at": now_iso,
            "disk_ahead": True,
        }

    def mark_reloaded(
        self,
        flp_path: str | Path,
        *,
        fl_title: str | None = None,
    ) -> dict[str, Any]:
        """Confirm FL Studio reloaded the disk `.flp`, syncing baseline and clearing ``disk_ahead``."""
        path = _guard_project_path(flp_path)
        pname = _pure_path(path).name
        fp = file_fingerprint(path)
        key = _project_key(path)
        now_iso = _now_iso()

        with self._lock:
            self._refresh_from_disk_locked()
            key = self._resolve_key_locked(key)
            prev = self._projects.get(key) or {}
            prev_ts = float(prev.get("updated_at") or 0.0)
            now_ts = max(time.time(), prev_ts + 1e-6) if prev_ts > 0.0 else time.time()
            manifest_ver = _read_manifest_version_id(path, fp["sha256"])
            synced_version = manifest_ver or prev.get("disk_version_id") or prev.get("live_version_id")
            rec: dict[str, Any] = {
                "project_path": str(path),
                "project_name": pname,
                "live_sha256": fp["sha256"],
                "live_mtime_ns": fp["mtime_ns"],
                "live_size": fp["size"],
                "live_version_id": synced_version,
                "live_source": "mark_reloaded",
                "live_recorded_at": now_iso,
                "reloaded_at": now_iso,
                "fl_title": _clean_opt_str(fl_title) if fl_title is not None else prev.get("fl_title"),
                "disk_ahead": False,
                "disk_sha256": fp["sha256"],
                "disk_mtime_ns": fp["mtime_ns"],
                "disk_version_id": synced_version,
                "commit_summary": "",
                "commit_op_count": 0,
                "commit_source": None,
                "commit_at": None,
                "updated_at": now_ts,
            }
            self._put_record_locked(key, rec)

        return {
            "ok": True,
            "reloaded": True,
            "project_path": str(path),
            "project_name": pname,
            "exists": fp["exists"],
            "live_sha256": fp["sha256"],
            "disk_sha256": fp["sha256"],
            "live_version_id": synced_version,
            "disk_version_id": synced_version,
            "fl_title": rec["fl_title"],
            "reloaded_at": now_iso,
            "disk_ahead": False,
        }

    def get_sync_status(
        self,
        flp_path: str | Path,
        *,
        fl_running: bool | None = None,
        fl_title: str | None = None,
        latest_version_id: str | None = None,
        has_unsaved_edits: bool | None = None,
        _fingerprint: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Compute the Live <-> Offline sync state for ``flp_path``."""
        path = _guard_project_path(flp_path)
        pure = _pure_path(path)
        pname = pure.name
        fp = dict(_fingerprint) if isinstance(_fingerprint, dict) else file_fingerprint(path)
        key = _project_key(path)

        with self._lock:
            self._refresh_from_disk_locked()
            rec = copy.deepcopy(self._projects.get(self._resolve_key_locked(key))) or {}

        running = _is_fl_running() if fl_running is None else bool(fl_running)
        if running:
            eff_title = _clean_opt_str(fl_title) if fl_title is not None else _read_fl_title()
        else:
            eff_title = None

        disk_sha = fp["sha256"]
        live_sha = _clean_opt_str(rec.get("live_sha256"))
        live_ver = _clean_opt_str(rec.get("live_version_id"))
        disk_ver = (
            _clean_opt_str(latest_version_id)
            or _clean_opt_str(rec.get("disk_version_id"))
            or _read_manifest_version_id(path, disk_sha)
        )
        commit_summary = str(rec.get("commit_summary") or "")

        _, title_dirty = _parse_title_info(eff_title) if running else (None, False)
        is_dirty = bool(title_dirty or has_unsaved_edits is True)
        different_project = running and not _title_names_project(eff_title, path, disk_sha)
        hash_differs = bool(fp["exists"] and live_sha is not None and disk_sha != live_sha)
        committed_ahead = bool(fp["exists"] and rec.get("disk_ahead"))
        is_disk_ahead = hash_differs or committed_ahead

        can_auto_reopen = bool(fp["exists"] and sys.platform in ("darwin", "win32"))
        reload_guidance: dict[str, Any] | None = None

        if not fp["exists"]:
            state = "missing"
            needs_reload = False
            safe_to_edit_offline = False
            safe_to_render_cli = False
            recommended_action = "save_new_project"
            hint = (
                f"Project file '{pname}' does not exist on disk yet. Save it in FL Studio "
                "(Ctrl+S / Cmd+S) or build it offline first."
            )
        elif not running:
            state = "fl_closed"
            needs_reload = False
            safe_to_edit_offline = True
            safe_to_render_cli = True
            recommended_action = "edit_offline_or_reopen"
            reload_guidance = _build_reload_guidance(path, fl_running=False)
            hint = (
                f"FL Studio is closed. Safe to edit '{pname}' offline, render via CLI, "
                "or reopen immediately in FL Studio."
            )
        elif different_project:
            state = "different_project"
            needs_reload = False
            safe_to_edit_offline = True
            safe_to_render_cli = False
            recommended_action = "switch_project"
            hint = (
                f"FL Studio is running with a different project ({eff_title!r}), not '{pname}'. "
                f"Safe to edit '{pname}' offline; close FL before CLI rendering or open '{pname}' in FL."
            )
        elif is_disk_ahead and is_dirty:
            state = "diverged"
            needs_reload = True
            safe_to_edit_offline = False
            safe_to_render_cli = False
            reload_guidance = _build_reload_guidance(path, fl_running=True)
            recommended_action = "resolve_conflict"
            hint = (
                f"DIVERGED: '{pname}' has BOTH a newer disk revision"
                + (f" ({commit_summary})" if commit_summary else "")
                + " AND unsaved edits in FL Studio. Reloading will discard unsaved FL edits, "
                "while saving in FL will overwrite the newer disk revision. Save a backup copy "
                "in FL Studio (File -> Save As) first if you want to keep your live edits, or "
                f"reopen '{pname}' from disk and click 'Mark Reloaded' in Session Console."
            )
        elif is_disk_ahead:
            state = "disk_ahead"
            needs_reload = True
            safe_to_edit_offline = False
            safe_to_render_cli = False
            reload_guidance = _build_reload_guidance(path, fl_running=True)
            if can_auto_reopen:
                recommended_action = "reload_after_edit"
                hint = (
                    f"Disk revision of '{pname}' is ahead of FL Studio"
                    + (f" ({commit_summary})" if commit_summary else "")
                    + ". Run sync_handoff(mode='reload_after_edit') to reopen it in FL Studio."
                )
            else:
                recommended_action = "manual_reload_in_fl"
                hint = (
                    f"Disk revision of '{pname}' is ahead of FL Studio"
                    + (f" ({commit_summary})" if commit_summary else "")
                    + f". Reopen '{pname}' in FL Studio, "
                    "then call sync_handoff(mode='mark_reloaded') or click 'Mark Reloaded' in Session Console."
                )
        elif is_dirty:
            state = "fl_dirty"
            needs_reload = False
            safe_to_edit_offline = False
            safe_to_render_cli = False
            recommended_action = "save_and_prepare"
            hint = (
                f"FL Studio has unsaved edits to '{pname}' in memory. Save in FL Studio "
                "(Ctrl+S / Cmd+S or sync_handoff(mode='save_and_prepare')) before running offline FLP edits."
            )
        else:
            state = "in_sync"
            needs_reload = False
            safe_to_edit_offline = True
            safe_to_render_cli = False
            recommended_action = "none"
            hint = (
                f"'{pname}' is in sync between FL Studio and disk. "
                "Safe to edit live or start an offline fl_flp transaction."
            )

        effective_fl_dirty = bool(fp["exists"] and running and not different_project and is_dirty)
        effective_disk_ahead = bool(fp["exists"] and is_disk_ahead)

        return {
            "ok": True,
            "state": state,
            "status": state,
            "fl_dirty": effective_fl_dirty,
            "disk_ahead": effective_disk_ahead,
            "project_path": str(path),
            "project_name": pname,
            "fl_running": running,
            "fl_title": eff_title,
            "disk_sha256": disk_sha,
            "live_sha256": live_sha,
            "disk_version_id": disk_ver,
            "live_version_id": live_ver,
            "commit_summary": commit_summary if state in ("disk_ahead", "diverged") else "",
            "can_auto_reopen": can_auto_reopen,
            "needs_reload": needs_reload,
            "safe_to_edit_offline": safe_to_edit_offline,
            "safe_to_render_cli": safe_to_render_cli,
            "recommended_action": recommended_action,
            "hint": hint,
            "reload_guidance": reload_guidance,
        }

    # -- handoffs ------------------------------------------------------------

    def prepare_save_handoff(
        self,
        flp_path: str | Path,
        *,
        save_fn: Callable[[], Any],
        wait_sec: float = 5.0,
        poll_interval: float = 0.1,
        version_id: str | None = None,
        fl_running: bool | None = None,
        fl_title: str | None = None,
        has_unsaved_edits: bool | None = None,
        force: bool = False,
    ) -> dict[str, Any]:
        """Trigger FL Studio save, wait for disk flush, and record the new live baseline."""
        if not callable(save_fn):
            raise ValueError("save_fn must be callable")
        if (
            isinstance(wait_sec, bool)
            or not isinstance(wait_sec, (int, float))
            or not math.isfinite(wait_sec)
            or float(wait_sec) < 0.0
        ):
            raise ValueError("wait_sec must be a non-negative finite number")
        if (
            isinstance(poll_interval, bool)
            or not isinstance(poll_interval, (int, float))
            or not math.isfinite(poll_interval)
            or float(poll_interval) <= 0.0
        ):
            raise ValueError("poll_interval must be a positive finite number")

        path = _guard_project_path(flp_path)
        pure = _pure_path(path)
        pname = pure.name
        eff_running = True if (fl_running is None and fl_title is not None) else fl_running
        before = file_fingerprint(path)
        before_key = (before["exists"], before["sha256"], before["mtime_ns"])
        require_valid_flp = bool(before.get("flp_valid"))

        pre_sync = self.get_sync_status(
            path,
            fl_running=eff_running,
            fl_title=fl_title,
            has_unsaved_edits=has_unsaved_edits,
            _fingerprint=before,
        )
        if self._persist and state_store.is_persistence_enabled() and self._load_failed and not force:
            return {
                "ok": False,
                "error": "sync_state_unreadable",
                "state": pre_sync["state"],
                "saved_to_disk": False,
                "changed": False,
                "project_path": str(path),
                "project_name": pname,
                "baseline_sha256": pre_sync.get("live_sha256"),
                "save_result": None,
                "sync": pre_sync,
                "hint": (
                    f"Could not read persisted project_sync state for '{pname}'; refusing to overwrite "
                    "disk without force=True."
                ),
            }
        if pre_sync["state"] == "different_project" or (
            pre_sync.get("fl_running")
            and _parse_title_info(pre_sync.get("fl_title"))[0]
            and not _title_names_project(pre_sync.get("fl_title"), path, before["sha256"])
        ):
            return {
                "ok": False,
                "saved_to_disk": False,
                "changed": False,
                "error": "different_project_open",
                "project_path": str(path),
                "project_name": pname,
                "baseline_sha256": pre_sync.get("live_sha256"),
                "save_result": None,
                "sync": pre_sync,
                "hint": (
                    f"Refused to save because FL Studio has a different project open "
                    f"({pre_sync.get('fl_title')!r}), not '{pname}'. Open '{pname}' in FL Studio first."
                ),
            }

        preimage_info: dict[str, Any] | None = None
        if pre_sync["state"] in ("disk_ahead", "diverged") or pre_sync.get("disk_ahead"):
            conflict_state = (
                pre_sync["state"]
                if pre_sync["state"] in ("disk_ahead", "diverged")
                else ("diverged" if pre_sync.get("fl_dirty") else "disk_ahead")
            )
            if not force:
                return {
                    "ok": False,
                    "error": "sync_conflict",
                    "state": conflict_state,
                    "saved_to_disk": False,
                    "changed": False,
                    "project_path": str(path),
                    "project_name": pname,
                    "baseline_sha256": pre_sync.get("live_sha256"),
                    "save_result": None,
                    "sync": pre_sync,
                    "hint": (
                        f"Refused to save '{pname}' while sync state is '{conflict_state}' because saving "
                        "in FL Studio would overwrite the newer offline disk revision. Reload the disk "
                        "revision in FL Studio (or File -> Save As a backup copy in FL), or explicitly pass "
                        "force=True to archive the current disk revision as a preimage first."
                    ),
                }
            try:
                preimage_info = _archive_disk_preimage(
                    path,
                    label=f"Preimage archived before forced save ({conflict_state})",
                )
            except (OSError, ValueError, TimeoutError) as exc:
                return {
                    "ok": False,
                    "error": "preimage_archive_failed",
                    "state": pre_sync["state"],
                    "saved_to_disk": False,
                    "changed": False,
                    "project_path": str(path),
                    "project_name": pname,
                    "baseline_sha256": pre_sync.get("live_sha256"),
                    "save_result": None,
                    "sync": pre_sync,
                    "detail": f"{type(exc).__name__}: {exc}",
                    "hint": (
                        f"Could not archive the current disk revision of '{pname}' before forced save; "
                        "aborted without overwriting disk."
                    ),
                }

        save_result = save_fn()
        if isinstance(save_result, dict) and save_result.get("ok") is False:
            sync = self.get_sync_status(path, fl_running=eff_running, fl_title=fl_title)
            return {
                "ok": False,
                "saved_to_disk": False,
                "changed": False,
                "project_path": str(path),
                "project_name": pname,
                "baseline_sha256": before["sha256"],
                "save_result": save_result,
                "sync": sync,
                "hint": str(save_result.get("hint") or save_result.get("error") or "FL Studio save failed."),
            }

        eff_wait = min(max(float(wait_sec), 0.0), MAX_SAVE_WAIT_SEC)
        eff_poll = max(0.005, float(poll_interval))
        deadline = time.monotonic() + eff_wait

        def _is_complete_fp(fp: dict[str, Any]) -> bool:
            if not fp.get("exists") or int(fp.get("size") or 0) <= 0:
                return False
            if fp.get("flp_partial"):
                return False
            if require_valid_flp and fp.get("flp_valid") is False:
                return False
            return True

        def _is_changed_complete(fp: dict[str, Any]) -> bool:
            return bool(
                _is_complete_fp(fp)
                and (fp["exists"], fp["sha256"], fp["mtime_ns"]) != before_key
            )

        after = file_fingerprint(path)
        changed = _is_changed_complete(after)

        while not changed and time.monotonic() < deadline:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                break
            time.sleep(min(eff_poll, remaining))
            after = file_fingerprint(path)
            changed = _is_changed_complete(after)

        # Wait one brief settle window when a change was detected so non-atomic
        # truncate+write flushes (e.g. FL Studio saving a large .flp on NTFS) finish
        # before we hash the baseline.
        if changed and eff_wait > 0.0:
            settle_step = min(eff_poll, 0.05)
            prev_fp = (after["size"], after["sha256"], after["mtime_ns"])
            while time.monotonic() < deadline:
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    break
                time.sleep(min(settle_step, remaining))
                probe = file_fingerprint(path)
                if not _is_complete_fp(probe):
                    continue
                cur_fp = (probe["size"], probe["sha256"], probe["mtime_ns"])
                after = probe
                if cur_fp == prev_fp:
                    break
                prev_fp = cur_fp

        if not after["exists"]:
            sync = self.get_sync_status(path, fl_running=eff_running, fl_title=fl_title)
            return {
                "ok": False,
                "saved_to_disk": False,
                "changed": False,
                "project_path": str(path),
                "project_name": pname,
                "baseline_sha256": None,
                "save_result": save_result if isinstance(save_result, dict) else {"ok": True},
                "sync": sync,
                "hint": (
                    f"'{pname}' was not found on disk after save. If this is an unsaved project, "
                    "use File -> Save As in FL Studio first."
                ),
            }

        if not _is_complete_fp(after):
            sync = self.get_sync_status(path, fl_running=eff_running, fl_title=fl_title, _fingerprint=after)
            return {
                "ok": False,
                "error": "incomplete_flp_save",
                "saved_to_disk": False,
                "changed": False,
                "project_path": str(path),
                "project_name": pname,
                "baseline_sha256": before["sha256"],
                "flp_error": after.get("flp_error") or "incomplete_or_truncated_flp",
                "save_result": save_result if isinstance(save_result, dict) else {"ok": True},
                "sync": sync,
                "hint": (
                    f"'{pname}' on disk has incomplete or invalid FLhd/FLdt framing "
                    f"({after.get('flp_error') or 'partial write'}); refused to record an in_sync "
                    "baseline. Wait for FL Studio to finish saving and retry."
                ),
            }

        if not changed:
            post_sync = self.get_sync_status(path, fl_running=eff_running, fl_title=fl_title)
            if has_unsaved_edits is True and post_sync["state"] == "in_sync":
                # Several files can share a song title, so FL may have saved another one.
                return {
                    "ok": False,
                    "saved_to_disk": False,
                    "changed": False,
                    "error": "save_not_detected",
                    "project_path": str(path),
                    "project_name": pname,
                    "baseline_sha256": post_sync.get("live_sha256"),
                    "save_result": save_result if isinstance(save_result, dict) else {"ok": True},
                    "sync": post_sync,
                    "hint": (
                        f"FL Studio had unsaved edits, but '{pname}' did not change on disk within {eff_wait:g}s. "
                        "FL may have saved another file (window title: "
                        f"{post_sync.get('fl_title')!r}). Check which project is open, or use File > Save as."
                    ),
                }
            if (
                post_sync["state"] in ("disk_ahead", "diverged", "fl_dirty", "different_project")
                or post_sync.get("fl_running") is False
            ):
                if post_sync["state"] == "diverged":
                    err_code = "diverged_unchanged"
                    hint = (
                        f"No disk change detected for '{pname}' within {eff_wait:g}s while disk is ahead "
                        "AND FL Studio has unsaved edits (diverged); preserved conflict state without "
                        "overwriting the live baseline. Save As a copy in FL or reload from disk."
                    )
                elif post_sync["state"] == "disk_ahead":
                    err_code = "disk_ahead_unchanged"
                    hint = (
                        f"No disk change detected for '{pname}' within {eff_wait:g}s while disk is already "
                        "ahead of FL Studio; preserved disk_ahead without overwriting the live baseline. "
                        "Reload the disk revision in FL Studio or save explicitly."
                    )
                elif post_sync["state"] == "fl_dirty":
                    err_code = "fl_still_dirty"
                    hint = (
                        f"No disk change detected for '{pname}' within {eff_wait:g}s and FL Studio still "
                        "reports unsaved edits; did not record a clean baseline. Save manually in FL Studio "
                        "(Ctrl+S / Cmd+S) and retry."
                    )
                elif post_sync["state"] == "different_project":
                    err_code = "different_project_open"
                    hint = (
                        f"No disk change detected for '{pname}' because FL Studio has a different project "
                        f"open ({post_sync.get('fl_title')!r}); preserved the existing sync baseline."
                    )
                else:
                    err_code = "fl_not_running"
                    hint = (
                        f"No disk change detected for '{pname}' within {eff_wait:g}s while FL Studio is not "
                        "running; preserved the existing sync baseline."
                    )
                return {
                    "ok": False,
                    "saved_to_disk": False,
                    "changed": False,
                    "error": err_code,
                    "project_path": str(path),
                    "project_name": pname,
                    "baseline_sha256": post_sync.get("live_sha256"),
                    "save_result": save_result if isinstance(save_result, dict) else {"ok": True},
                    "sync": post_sync,
                    "hint": hint,
                }

        baseline_rec = self.record_live_baseline(
            path,
            version_id=version_id,
            fl_title=fl_title,
            source="save_handoff",
        )
        baseline_sha = baseline_rec["live_sha256"]
        sync = self.get_sync_status(path, fl_running=eff_running, fl_title=fl_title)
        saved_to_disk = bool(changed)

        if saved_to_disk:
            hint = f"Saved '{pname}' to disk and recorded the live sync baseline."
        else:
            hint = (
                f"No disk change detected for '{pname}' within {eff_wait:g}s "
                "(normal if FL Studio already had no unsaved edits); recorded current disk baseline."
            )

        out: dict[str, Any] = {
            "ok": True,
            "saved_to_disk": saved_to_disk,
            "changed": changed,
            "project_path": str(path),
            "project_name": pname,
            "baseline_sha256": baseline_sha,
            "save_result": save_result if isinstance(save_result, dict) else {"ok": True},
            "sync": sync,
            "hint": hint,
        }
        if preimage_info is not None:
            out["forced"] = True
            out["preimage_version_id"] = preimage_info.get("version_id")
            out["preimage_archive_path"] = preimage_info.get("archive_path")
        return out

    def execute_reload_handoff(
        self,
        flp_path: str | Path,
        *,
        fl_running: bool | None = None,
        fl_title: str | None = None,
        reopen_fn: Callable[[Path], Any] | None = None,
        allow_restart: bool = False,
    ) -> dict[str, Any]:
        """Reopen ``flp_path`` in FL Studio when safe, or return manual reload steps."""
        path = _guard_project_path(flp_path)
        pname = _pure_path(path).name
        running = _is_fl_running() if fl_running is None else bool(fl_running)

        if not path.is_file():
            sync = self.get_sync_status(path, fl_running=running, fl_title=fl_title)
            return {
                "ok": False,
                "reloaded": False,
                "manual_reload_required": False,
                "error": "project_missing",
                "project_path": str(path),
                "project_name": pname,
                "sync": sync,
                "hint": f"Project file not found on disk: {path}",
            }

        # A running Windows FL takes the file itself, but only while it has no unsaved changes.
        live_handoff = sys.platform == "win32" and running and not allow_restart
        refusal: dict[str, Any] | None = None
        can_reopen = sys.platform == "darwin" or (sys.platform == "win32" and not running) or live_handoff
        if can_reopen:
            requested_confirm = live_handoff
            try:
                if reopen_fn is not None:
                    res = reopen_fn(path)
                elif running:
                    requested_confirm = True
                    fn = fl_windows.reopen_project_in_fl
                    try:
                        params = inspect.signature(fn).parameters
                        accepts_confirm = "confirm_load_sec" in params or any(
                            p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values()
                        )
                    except (TypeError, ValueError):
                        accepts_confirm = True
                    res = (
                        fn(path, confirm_load_sec=DEFAULT_MACOS_REOPEN_CONFIRM_SEC)
                        if accepts_confirm
                        else fn(path)
                    )
                else:
                    res = fl_windows.reopen_project_in_fl(path)
            except Exception as exc:  # noqa: BLE001 - report structured error
                res = {"ok": False, "error": f"{type(exc).__name__}: {exc}"}

            explicit_load_failure = isinstance(res, dict) and (
                res.get("load_confirmed") is False or res.get("loaded") is False
            )
            reopen_ok = (bool(res.get("ok")) if isinstance(res, dict) else bool(res)) and not explicit_load_failure
            if reopen_ok:
                if requested_confirm:
                    confirmed = isinstance(res, dict) and (
                        res.get("load_confirmed") is True or res.get("loaded") is True
                    )
                    if not confirmed:
                        guidance = _build_reload_guidance(path, fl_running=running)
                        sync = self.get_sync_status(path, fl_running=running, fl_title=fl_title)
                        return {
                            "ok": True,
                            "reloaded": False,
                            "reload_requested": True,
                            "load_confirmed": res.get("load_confirmed") if isinstance(res, dict) else None,
                            "manual_reload_required": True,
                            "project_path": str(path),
                            "project_name": pname,
                            "reopen_result": res if isinstance(res, dict) else {"ok": True},
                            "reload_guidance": guidance,
                            "sync": sync,
                            "hint": (
                                f"Requested FL Studio to reopen '{pname}', but FL has not confirmed the load "
                                "in time (it may still be loading or waiting on a dialog). "
                                f"Confirm '{pname}' is open in FL Studio, then call "
                                "sync_handoff(mode='mark_reloaded') or click 'Mark Reloaded' in Session Console."
                            ),
                        }

                self.mark_reloaded(path, fl_title=fl_title)
                post_title = fl_title if fl_title is not None else ("" if not running else None)
                sync = self.get_sync_status(path, fl_running=True, fl_title=post_title)
                return {
                    "ok": True,
                    "reloaded": True,
                    "manual_reload_required": False,
                    "project_path": str(path),
                    "project_name": pname,
                    "reopen_result": res if isinstance(res, dict) else {"ok": True},
                    "sync": sync,
                    "hint": f"Reopened '{pname}' in FL Studio and synced the live baseline.",
                }

            guidance = _build_reload_guidance(path, fl_running=running)
            sync = self.get_sync_status(path, fl_running=running, fl_title=fl_title)
            err = (
                (res.get("error") if isinstance(res, dict) else None)
                or ("load_failed" if explicit_load_failure else "reopen_failed")
            )
            hint = (
                (res.get("hint") if isinstance(res, dict) else None)
                or f"Could not automatically reopen '{pname}'. Open it via File -> Recent files -> "
                f"{pname}, then call sync_handoff(mode='mark_reloaded') or click 'Mark Reloaded' in Session Console."
            )
            if not live_handoff:
                return {
                    "ok": False,
                    "reloaded": False,
                    "manual_reload_required": True,
                    "error": str(err),
                    "project_path": str(path),
                    "project_name": pname,
                    "reopen_result": res if isinstance(res, dict) else {"ok": False},
                    "reload_guidance": guidance,
                    "sync": sync,
                    "hint": str(hint),
                }
            refusal = {**(res if isinstance(res, dict) else {}), "ok": False, "error": str(err)}

        # Opt-in Windows safe clean-restart path (refuses if FL has unsaved edits or modal dialogs).
        if sys.platform == "win32" and running and allow_restart:
            try:
                if reopen_fn is not None:
                    res = reopen_fn(path)
                else:
                    fn = fl_windows.relaunch_fl_project_safely
                    try:
                        params = inspect.signature(fn).parameters
                        accepts_confirm = "confirm_relaunch_sec" in params or any(
                            p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values()
                        )
                    except (TypeError, ValueError):
                        accepts_confirm = True
                    res = (
                        fn(path, allow_restart=True, confirm_relaunch_sec=DEFAULT_MACOS_REOPEN_CONFIRM_SEC)
                        if accepts_confirm
                        else fn(path, allow_restart=True)
                    )
            except Exception as exc:  # noqa: BLE001 - report structured error
                res = {"ok": False, "reloaded": False, "error": f"{type(exc).__name__}: {exc}"}
            if isinstance(res, dict) and res.get("ok"):
                if res.get("load_confirmed") is False:
                    guidance = _build_reload_guidance(path, fl_running=running)
                    sync = self.get_sync_status(path, fl_running=running, fl_title=fl_title)
                    return {
                        "ok": True,
                        "reloaded": False,
                        "restarted": bool(res.get("restarted", True)),
                        "restart_launched": True,
                        "load_confirmed": False,
                        "manual_reload_required": True,
                        "project_path": str(path),
                        "project_name": pname,
                        "reopen_result": res,
                        "reload_guidance": guidance,
                        "sync": sync,
                        "hint": str(
                            res.get("hint")
                            or (
                                f"Clean-restarted FL Studio for '{pname}', but FL has not confirmed loading the project "
                                f"within {DEFAULT_MACOS_REOPEN_CONFIRM_SEC:g}s. Confirm '{pname}' is open in FL Studio, "
                                "then call sync_handoff(mode='mark_reloaded') or click 'Mark Reloaded' in Session Console."
                            )
                        ),
                    }
                if res.get("reloaded"):
                    self.mark_reloaded(path, fl_title=fl_title)
                    sync = self.get_sync_status(path, fl_running=True, fl_title=fl_title)
                    return {
                        "ok": True,
                        "reloaded": True,
                        "restarted": bool(res.get("restarted", True)),
                        "load_confirmed": res.get("load_confirmed"),
                        "manual_reload_required": False,
                        "project_path": str(path),
                        "project_name": pname,
                        "reopen_result": res,
                        "sync": sync,
                        "hint": f"Clean-restarted FL Studio on '{pname}' and synced the live baseline.",
                    }
            guidance = _build_reload_guidance(path, fl_running=running)
            sync = self.get_sync_status(path, fl_running=running, fl_title=fl_title)
            return {
                "ok": False,
                "reloaded": False,
                "manual_reload_required": True,
                "error": str((res.get("error") if isinstance(res, dict) else None) or "restart_refused"),
                "project_path": str(path),
                "project_name": pname,
                "reopen_result": res if isinstance(res, dict) else {"ok": False},
                "reload_guidance": guidance,
                "sync": sync,
                "hint": str(
                    (res.get("hint") if isinstance(res, dict) else None)
                    or f"Clean restart was not performed for '{pname}'; reload manually via File -> Recent files."
                ),
            }

        # The running FL refused the file, or the platform has no way to reopen a project.
        guidance = _build_reload_guidance(path, fl_running=running)
        sync = self.get_sync_status(path, fl_running=running, fl_title=fl_title)
        _, title_dirty = _parse_title_info(sync.get("fl_title")) if running else (None, False)
        fl_dirty = sync.get("state") in ("fl_dirty", "diverged") or bool(sync.get("fl_dirty")) or title_dirty
        steps = [
            f"In FL Studio, choose File -> Recent files -> {pname} (or File -> Open '{path}').",
            "Reload the updated disk revision (confirming/discarding any prompt as appropriate).",
            "Call sync_handoff(mode='mark_reloaded') or click 'Mark Reloaded' in the Session Console.",
        ]
        if sys.platform == "win32":
            reason = str((refusal or {}).get("hint") or "").strip()
            hint = (
                f"{reason} " if reason else f"FL Studio didn't take '{pname}'. "
            ) + (
                f"If you reopen '{pname}' yourself via File -> Recent files -> {pname}, call "
                "sync_handoff(mode='mark_reloaded') or click 'Mark Reloaded' in Session Console afterwards."
            )
            if not fl_dirty and (refusal or {}).get("error") not in _UNSAFE_TO_RESTART:
                hint += (
                    " Alternatively, pass allow_restart=True for a clean automatic relaunch "
                    "while FL Studio has no unsaved edits."
                )
        else:
            hint = (
                f"Automatic project reload is not supported on {sys.platform}. "
                f"Open '{pname}' manually in FL Studio, then call "
                "sync_handoff(mode='mark_reloaded') or click 'Mark Reloaded' in Session Console."
            )
        return {
            "ok": True,
            "reloaded": False,
            "manual_reload_required": True,
            "project_path": str(path),
            "project_name": pname,
            "steps": steps,
            **({"reopen_result": refusal} if refusal else {}),
            "reload_guidance": guidance,
            "sync": sync,
            "hint": hint,
        }


# ---------------------------------------------------------------------------
# Process-wide singleton & module-level helpers
# ---------------------------------------------------------------------------

_default: ProjectSyncTracker | None = None
_default_lock = threading.Lock()


def get_sync_tracker() -> ProjectSyncTracker:
    """Return the process-wide :class:`ProjectSyncTracker`, created lazily on first use.

    Stays pure in-memory unless ``state_store.env_requests_persistence()`` is True,
    so tests never leak files into ``~/.flmcp/state/``.
    """
    global _default
    with _default_lock:
        if _default is None:
            _default = ProjectSyncTracker(persist=state_store.env_requests_persistence())
        return _default


def configure_sync_tracker(
    *,
    persist: bool | None = None,
    state_dir: Path | str | None = None,
    max_projects: int = DEFAULT_MAX_PROJECTS,
) -> ProjectSyncTracker:
    """Configure and replace the process-wide :class:`ProjectSyncTracker`."""
    global _default
    if persist is None:
        eff_persist = True if state_dir is not None else state_store.env_requests_persistence()
    else:
        eff_persist = bool(persist)
    with _default_lock:
        _default = ProjectSyncTracker(
            persist=eff_persist,
            state_dir=state_dir,
            max_projects=max_projects,
        )
        return _default


def reset_sync_tracker(*, clear_persisted: bool = False) -> None:
    """Clear the process-wide :class:`ProjectSyncTracker` (optionally removing persisted state)."""
    global _default
    prev_persisted = False
    prev_state_dir: Path | None = None
    with _default_lock:
        prev = _default
        _default = None
        if prev is not None:
            with prev._lock:
                prev_persisted = prev._persist
                prev_state_dir = prev._state_dir
                prev._persist = False
    if clear_persisted:
        if prev is not None and prev_persisted:
            state_store.clear_state(SYNC_STATE_NAMESPACE, base_dir=prev_state_dir)
        elif prev is None and state_store.env_requests_persistence():
            state_store.clear_state(SYNC_STATE_NAMESPACE)


def list_tracked() -> list[dict[str, Any]]:
    return get_sync_tracker().list_tracked()


def record_live_baseline(
    flp_path: str | Path,
    *,
    version_id: str | None = None,
    fl_title: str | None = None,
    source: str = "live_save",
) -> dict[str, Any]:
    return get_sync_tracker().record_live_baseline(
        flp_path, version_id=version_id, fl_title=fl_title, source=source,
    )


def record_disk_commit(
    flp_path: str | Path,
    *,
    version_id: str | None = None,
    summary: str = "",
    op_count: int = 0,
    source: str = "offline_commit",
) -> dict[str, Any]:
    return get_sync_tracker().record_disk_commit(
        flp_path, version_id=version_id, summary=summary, op_count=op_count, source=source,
    )


def mark_reloaded(flp_path: str | Path, *, fl_title: str | None = None) -> dict[str, Any]:
    return get_sync_tracker().mark_reloaded(flp_path, fl_title=fl_title)


def get_sync_status(
    flp_path: str | Path,
    *,
    fl_running: bool | None = None,
    fl_title: str | None = None,
    latest_version_id: str | None = None,
    has_unsaved_edits: bool | None = None,
) -> dict[str, Any]:
    return get_sync_tracker().get_sync_status(
        flp_path,
        fl_running=fl_running,
        fl_title=fl_title,
        latest_version_id=latest_version_id,
        has_unsaved_edits=has_unsaved_edits,
    )


def prepare_save_handoff(
    flp_path: str | Path,
    *,
    save_fn: Callable[[], Any],
    wait_sec: float = 5.0,
    poll_interval: float = 0.1,
    version_id: str | None = None,
    fl_running: bool | None = None,
    fl_title: str | None = None,
    has_unsaved_edits: bool | None = None,
    force: bool = False,
) -> dict[str, Any]:
    return get_sync_tracker().prepare_save_handoff(
        flp_path,
        save_fn=save_fn,
        wait_sec=wait_sec,
        poll_interval=poll_interval,
        version_id=version_id,
        fl_running=fl_running,
        fl_title=fl_title,
        has_unsaved_edits=has_unsaved_edits,
        force=force,
    )


def execute_reload_handoff(
    flp_path: str | Path,
    *,
    fl_running: bool | None = None,
    fl_title: str | None = None,
    reopen_fn: Callable[[Path], Any] | None = None,
    allow_restart: bool = False,
) -> dict[str, Any]:
    return get_sync_tracker().execute_reload_handoff(
        flp_path,
        fl_running=fl_running,
        fl_title=fl_title,
        reopen_fn=reopen_fn,
        allow_restart=allow_restart,
    )


__all__ = [
    "DEFAULT_MAX_PROJECTS",
    "ProjectSyncTracker",
    "SYNC_STATES",
    "SYNC_STATE_NAMESPACE",
    "configure_sync_tracker",
    "execute_reload_handoff",
    "file_fingerprint",
    "get_sync_status",
    "get_sync_tracker",
    "list_tracked",
    "mark_reloaded",
    "prepare_save_handoff",
    "record_disk_commit",
    "record_live_baseline",
    "reset_sync_tracker",
]
