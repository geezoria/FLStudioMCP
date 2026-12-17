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
import json
import logging
import math
import os
import re
import sys
import threading
import time
from collections import OrderedDict
from collections.abc import Callable
from pathlib import Path, PureWindowsPath
from typing import Any

from . import fl_windows, flp_transaction, path_guard, state_store

log = logging.getLogger(__name__)

SYNC_STATE_NAMESPACE = "project_sync"
SYNC_STATES: tuple[str, ...] = (
    "missing",
    "fl_closed",
    "different_project",
    "fl_dirty",
    "disk_ahead",
    "in_sync",
)
DEFAULT_MAX_PROJECTS = 128
_CHUNK_SIZE = 1 << 20

_FL_TITLE_SEGMENT_RE = re.compile(r"^FL Studio(?:\s+\d+(?:\.\d+)*)?$", re.IGNORECASE)
_DIRTY_TAG_RE = re.compile(r"(?:\s*[\(\[]\s*(?:unsaved|modified)\s*[\)\]])+\s*$", re.IGNORECASE)


def _now_iso() -> str:
    return _dt.datetime.now(_dt.timezone.utc).isoformat(timespec="seconds")


def _guard_project_path(flp_path: str | Path) -> Path:
    return path_guard.guard_path(flp_path, mode="read", purpose="project", allow_missing=True)


def _project_key(path: Path) -> str:
    norm = os.path.normpath(str(path)).replace("\\", "/")
    return norm.casefold() if sys.platform in ("win32", "darwin") else norm


def _is_fl_running() -> bool:
    try:
        from . import fl_render

        return int(fl_render.fl_instance_count()) > 0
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
    if not disk_sha256 or path.suffix.lower() != ".flp":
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

    filename = path.name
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
            can_trigger_directly = False
            requires_manual = True
            method = "manual_recent_files" if in_mru else "manual_file_open"
            if in_mru and pos is not None:
                guidance = (
                    f"FL Studio is running on Windows (CLI launch spawns a duplicate instance). "
                    f"Reopen '{filename}' via File > Recent files (item #{pos} in FL's MRU list)."
                )
            else:
                guidance = (
                    f"FL Studio is running on Windows (CLI launch spawns a duplicate instance). "
                    f"Reopen '{filename}' via File > Recent files -> {filename} (or File > Open '{path}'), "
                    f"then call sync_handoff(mode='mark_reloaded') or click 'Mark Reloaded' in Session Console."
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
        can_trigger_directly = not fl_running
        requires_manual = fl_running
        method = "manual_file_open" if fl_running else "unsupported"
        guidance = f"Open '{filename}' manually in FL Studio."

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


def file_fingerprint(flp_path: str | Path) -> dict[str, Any]:
    """Compute a deterministic content + metadata fingerprint for ``flp_path``.

    Returns a plain JSON dict with ``exists``, ``sha256``, ``size``, and
    ``mtime_ns`` (plus resolved ``path``). Raises ``ValueError`` if
    ``flp_path`` fails :func:`path_guard.guard_path`.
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
            }
        digest = hashlib.sha256()
        with path.open("rb") as fh:
            for chunk in iter(lambda: fh.read(_CHUNK_SIZE), b""):
                digest.update(chunk)
        return {
            "exists": True,
            "path": str(path),
            "sha256": digest.hexdigest(),
            "size": int(st.st_size),
            "mtime_ns": int(st.st_mtime_ns),
        }
    except OSError:
        return {
            "exists": False,
            "path": str(path),
            "sha256": None,
            "size": None,
            "mtime_ns": None,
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


def _normalize_persisted_record(raw: Any) -> dict[str, Any] | None:
    if not isinstance(raw, dict):
        return None
    raw_path = raw.get("project_path")
    if not isinstance(raw_path, str) or not raw_path.strip():
        return None
    try:
        guarded = _guard_project_path(raw_path)
    except ValueError:
        return None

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
    return {
        "project_path": str(guarded),
        "project_name": str(raw.get("project_name") or guarded.name),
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

    def _parse_persisted(self, data: Any) -> list[dict[str, Any]]:
        if not isinstance(data, dict):
            return []
        raw_list = data.get("projects")
        if not isinstance(raw_list, list):
            return []
        out: list[dict[str, Any]] = []
        for row in raw_list:
            rec = _normalize_persisted_record(row)
            if rec is not None:
                out.append(rec)
        out.sort(key=lambda r: float(r.get("updated_at") or 0.0))
        return out[-self._max_projects:]

    def _load_persisted(self) -> None:
        status, data = state_store.load_state_status(SYNC_STATE_NAMESPACE, base_dir=self._state_dir)
        if status == "io_error":
            self._load_failed = True
            return
        self._load_failed = False
        if status != "ok":
            return
        records = self._parse_persisted(data)
        with self._lock:
            for rec in records:
                key = _project_key(Path(rec["project_path"]))
                self._projects[key] = rec
            self._evict_locked()

    def _recover_failed_load_locked(self) -> bool:
        status, data = state_store.load_state_status(SYNC_STATE_NAMESPACE, base_dir=self._state_dir)
        if status == "io_error":
            return False
        self._load_failed = False
        if status == "ok":
            prior = self._parse_persisted(data)
            if prior:
                merged: OrderedDict[str, dict[str, Any]] = OrderedDict()
                for rec in prior:
                    key = _project_key(Path(rec["project_path"]))
                    if key not in self._projects:
                        merged[key] = rec
                for key, rec in self._projects.items():
                    merged[key] = rec
                self._projects = merged
                self._evict_locked()
        return True

    def _evict_locked(self) -> None:
        while len(self._projects) > self._max_projects:
            self._projects.popitem(last=False)

    def _persist_locked(self) -> None:
        if not self._persist or not state_store.is_persistence_enabled():
            return
        if self._load_failed and not self._recover_failed_load_locked():
            log.warning("Not saving project_sync state: existing file still cannot be read; refusing to overwrite")
            return
        state_store.save_state(
            SYNC_STATE_NAMESPACE,
            {"projects": list(self._projects.values())},
            base_dir=self._state_dir,
        )

    def _put_record_locked(self, key: str, rec: dict[str, Any]) -> None:
        if key in self._projects:
            self._projects.move_to_end(key)
        self._projects[key] = rec
        self._evict_locked()
        self._persist_locked()

    # -- inspection & maintenance --------------------------------------------

    def get_record(self, flp_path: str | Path) -> dict[str, Any] | None:
        path = _guard_project_path(flp_path)
        key = _project_key(path)
        with self._lock:
            rec = self._projects.get(key)
            return copy.deepcopy(rec) if rec is not None else None

    def list_tracked(self) -> list[dict[str, Any]]:
        with self._lock:
            return [copy.deepcopy(r) for r in reversed(self._projects.values())]

    def clear(self, flp_path: str | Path | None = None) -> int:
        with self._lock:
            if flp_path is None:
                removed = len(self._projects)
                self._projects.clear()
                self._persist_locked()
                return removed
            path = _guard_project_path(flp_path)
            key = _project_key(path)
            if key in self._projects:
                del self._projects[key]
                self._persist_locked()
                return 1
            return 0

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
        fp = file_fingerprint(path)
        key = _project_key(path)
        now_iso = _now_iso()
        eff_version = _clean_opt_str(version_id) or _read_manifest_version_id(path, fp["sha256"])

        with self._lock:
            prev = self._projects.get(key) or {}
            rec: dict[str, Any] = {
                "project_path": str(path),
                "project_name": path.name,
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
                "updated_at": time.time(),
            }
            self._put_record_locked(key, rec)

        return {
            "ok": True,
            "project_path": str(path),
            "project_name": path.name,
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
        fp = file_fingerprint(path)
        key = _project_key(path)
        now_iso = _now_iso()
        eff_version = _clean_opt_str(version_id) or _read_manifest_version_id(path, fp["sha256"])
        clean_ops = max(0, int(op_count)) if (not isinstance(op_count, bool) and isinstance(op_count, int)) else 0
        clean_summary = str(summary or "").strip()

        with self._lock:
            prev = self._projects.get(key) or {}
            rec: dict[str, Any] = {
                "project_path": str(path),
                "project_name": path.name,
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
                "updated_at": time.time(),
            }
            self._put_record_locked(key, rec)

        return {
            "ok": True,
            "project_path": str(path),
            "project_name": path.name,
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
        fp = file_fingerprint(path)
        key = _project_key(path)
        now_iso = _now_iso()

        with self._lock:
            prev = self._projects.get(key) or {}
            manifest_ver = _read_manifest_version_id(path, fp["sha256"])
            synced_version = manifest_ver or prev.get("disk_version_id") or prev.get("live_version_id")
            rec: dict[str, Any] = {
                "project_path": str(path),
                "project_name": path.name,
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
                "updated_at": time.time(),
            }
            self._put_record_locked(key, rec)

        return {
            "ok": True,
            "reloaded": True,
            "project_path": str(path),
            "project_name": path.name,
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
    ) -> dict[str, Any]:
        """Compute the Live <-> Offline sync state for ``flp_path``."""
        path = _guard_project_path(flp_path)
        fp = file_fingerprint(path)
        key = _project_key(path)

        with self._lock:
            rec = copy.deepcopy(self._projects.get(key)) or {}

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

        title_stem, title_dirty = _parse_title_info(eff_title) if running else (None, False)
        is_dirty = bool(title_dirty or has_unsaved_edits is True)
        different_project = bool(
            running and title_stem is not None and title_stem.casefold() != path.stem.casefold()
        )
        hash_differs = bool(fp["exists"] and live_sha is not None and disk_sha != live_sha)
        committed_ahead = bool(fp["exists"] and rec.get("disk_ahead"))
        is_disk_ahead = hash_differs or committed_ahead

        can_auto_reopen = bool(fp["exists"] and (sys.platform == "darwin" or not running))
        reload_guidance: dict[str, Any] | None = None

        if not fp["exists"]:
            state = "missing"
            needs_reload = False
            safe_to_edit_offline = False
            safe_to_render_cli = False
            recommended_action = "save_new_project"
            hint = (
                f"Project file '{path.name}' does not exist on disk yet. Save it in FL Studio "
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
                f"FL Studio is closed. Safe to edit '{path.name}' offline, render via CLI, "
                "or reopen immediately in FL Studio."
            )
        elif different_project:
            state = "different_project"
            needs_reload = False
            safe_to_edit_offline = True
            safe_to_render_cli = False
            recommended_action = "switch_project"
            hint = (
                f"FL Studio is running with a different project ({eff_title!r}), not '{path.name}'. "
                f"Safe to edit '{path.name}' offline; close FL before CLI rendering or open '{path.name}' in FL."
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
                    f"Disk revision of '{path.name}' is ahead of FL Studio"
                    + (f" ({commit_summary})" if commit_summary else "")
                    + ". Run sync_handoff(mode='reload_after_edit') to reopen it in FL Studio."
                )
            else:
                recommended_action = "manual_reload_in_fl"
                hint = (
                    f"Disk revision of '{path.name}' is ahead of FL Studio"
                    + (f" ({commit_summary})" if commit_summary else "")
                    + f". On Windows while FL is running, reopen via File -> Recent files -> {path.name}, "
                    "then call sync_handoff(mode='mark_reloaded') or click 'Mark Reloaded' in Session Console."
                )
            if is_dirty:
                hint += " Note: FL Studio also appears to have unsaved in-memory edits."
        elif is_dirty:
            state = "fl_dirty"
            needs_reload = False
            safe_to_edit_offline = False
            safe_to_render_cli = False
            recommended_action = "save_before_edit"
            hint = (
                f"FL Studio has unsaved edits to '{path.name}' in memory. Save in FL Studio "
                "(Ctrl+S / Cmd+S or sync_handoff(mode='save_before_edit')) before running offline FLP edits."
            )
        else:
            state = "in_sync"
            needs_reload = False
            safe_to_edit_offline = True
            safe_to_render_cli = False
            recommended_action = "none"
            hint = (
                f"'{path.name}' is in sync between FL Studio and disk. "
                "Safe to edit live or start an offline fl_flp transaction."
            )

        return {
            "ok": True,
            "state": state,
            "project_path": str(path),
            "project_name": path.name,
            "fl_running": running,
            "fl_title": eff_title,
            "disk_sha256": disk_sha,
            "live_sha256": live_sha,
            "disk_version_id": disk_ver,
            "live_version_id": live_ver,
            "commit_summary": commit_summary if state == "disk_ahead" else "",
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
        before = file_fingerprint(path)
        before_key = (before["exists"], before["sha256"], before["mtime_ns"])

        save_result = save_fn()
        if isinstance(save_result, dict) and save_result.get("ok") is False:
            sync = self.get_sync_status(path, fl_running=fl_running, fl_title=fl_title)
            return {
                "ok": False,
                "saved_to_disk": False,
                "changed": False,
                "project_path": str(path),
                "project_name": path.name,
                "baseline_sha256": before["sha256"],
                "save_result": save_result,
                "sync": sync,
                "hint": str(save_result.get("hint") or save_result.get("error") or "FL Studio save failed."),
            }

        eff_wait = float(wait_sec)
        eff_poll = max(0.005, float(poll_interval))
        deadline = time.monotonic() + eff_wait
        after = file_fingerprint(path)
        changed = bool(after["exists"] and (after["exists"], after["sha256"], after["mtime_ns"]) != before_key)

        while not changed and time.monotonic() < deadline:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                break
            time.sleep(min(eff_poll, remaining))
            after = file_fingerprint(path)
            changed = bool(after["exists"] and (after["exists"], after["sha256"], after["mtime_ns"]) != before_key)

        baseline_sha: str | None = None
        if after["exists"]:
            self.record_live_baseline(
                path,
                version_id=version_id,
                fl_title=fl_title,
                source="save_handoff",
            )
            baseline_sha = after["sha256"]

        eff_running = True if (fl_running is None and fl_title is not None) else fl_running
        sync = self.get_sync_status(path, fl_running=eff_running, fl_title=fl_title)
        saved_to_disk = bool(after["exists"] and changed)

        if saved_to_disk:
            hint = f"Saved '{path.name}' to disk and recorded the live sync baseline."
        elif after["exists"]:
            hint = (
                f"No disk change detected for '{path.name}' within {eff_wait:g}s "
                "(normal if FL Studio already had no unsaved edits); recorded current disk baseline."
            )
        else:
            hint = (
                f"'{path.name}' was not found on disk after save. If this is an unsaved project, "
                "use File -> Save As in FL Studio first."
            )

        return {
            "ok": bool(after["exists"]),
            "saved_to_disk": saved_to_disk,
            "changed": changed,
            "project_path": str(path),
            "project_name": path.name,
            "baseline_sha256": baseline_sha,
            "save_result": save_result if isinstance(save_result, dict) else {"ok": True},
            "sync": sync,
            "hint": hint,
        }

    def execute_reload_handoff(
        self,
        flp_path: str | Path,
        *,
        fl_running: bool | None = None,
        fl_title: str | None = None,
        reopen_fn: Callable[[Path], Any] | None = None,
    ) -> dict[str, Any]:
        """Reopen ``flp_path`` in FL Studio when safe, or return crisp Windows manual-reload steps."""
        path = _guard_project_path(flp_path)
        running = _is_fl_running() if fl_running is None else bool(fl_running)

        if not path.is_file():
            sync = self.get_sync_status(path, fl_running=running, fl_title=fl_title)
            return {
                "ok": False,
                "reloaded": False,
                "manual_reload_required": False,
                "error": "project_missing",
                "project_path": str(path),
                "project_name": path.name,
                "sync": sync,
                "hint": f"Project file not found on disk: {path}",
            }

        can_reopen = (not running) or (sys.platform == "darwin")
        if can_reopen:
            fn = reopen_fn if reopen_fn is not None else fl_windows.reopen_project_in_fl
            try:
                res = fn(path)
            except Exception as exc:  # noqa: BLE001 - report structured error
                res = {"ok": False, "error": f"{type(exc).__name__}: {exc}"}

            reopen_ok = bool(res.get("ok")) if isinstance(res, dict) else bool(res)
            if reopen_ok:
                self.mark_reloaded(path, fl_title=fl_title)
                sync = self.get_sync_status(path, fl_running=running, fl_title=fl_title)
                return {
                    "ok": True,
                    "reloaded": True,
                    "manual_reload_required": False,
                    "project_path": str(path),
                    "project_name": path.name,
                    "reopen_result": res if isinstance(res, dict) else {"ok": True},
                    "sync": sync,
                    "hint": f"Reopened '{path.name}' in FL Studio and synced the live baseline.",
                }

            guidance = _build_reload_guidance(path, fl_running=running)
            sync = self.get_sync_status(path, fl_running=running, fl_title=fl_title)
            err = (res.get("error") if isinstance(res, dict) else None) or "reopen_failed"
            hint = (
                (res.get("hint") if isinstance(res, dict) else None)
                or f"Could not automatically reopen '{path.name}'. Open it via File -> Recent files -> "
                f"{path.name}, then call sync_handoff(mode='mark_reloaded') or click 'Mark Reloaded' in Session Console."
            )
            return {
                "ok": False,
                "reloaded": False,
                "manual_reload_required": True,
                "error": str(err),
                "project_path": str(path),
                "project_name": path.name,
                "reopen_result": res if isinstance(res, dict) else {"ok": False},
                "reload_guidance": guidance,
                "sync": sync,
                "hint": str(hint),
            }

        # Windows (or other non-macOS) while FL Studio is running: never launch a duplicate instance.
        guidance = _build_reload_guidance(path, fl_running=True)
        sync = self.get_sync_status(path, fl_running=True, fl_title=fl_title)
        steps = [
            f"In FL Studio, choose File -> Recent files -> {path.name} (or File -> Open '{path}').",
            "Reload the updated disk revision (confirming/discarding any prompt as appropriate).",
            "Call sync_handoff(mode='mark_reloaded') or click 'Mark Reloaded' in the Session Console.",
        ]
        hint = (
            f"FL Studio is running on Windows (auto-launch would spawn a duplicate instance). "
            f"Reopen '{path.name}' via File -> Recent files -> {path.name}, then call "
            "sync_handoff(mode='mark_reloaded') or click 'Mark Reloaded' in Session Console."
        )
        return {
            "ok": True,
            "reloaded": False,
            "manual_reload_required": True,
            "project_path": str(path),
            "project_name": path.name,
            "steps": steps,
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
) -> dict[str, Any]:
    return get_sync_tracker().prepare_save_handoff(
        flp_path,
        save_fn=save_fn,
        wait_sec=wait_sec,
        poll_interval=poll_interval,
        version_id=version_id,
        fl_running=fl_running,
        fl_title=fl_title,
    )


def execute_reload_handoff(
    flp_path: str | Path,
    *,
    fl_running: bool | None = None,
    fl_title: str | None = None,
    reopen_fn: Callable[[Path], Any] | None = None,
) -> dict[str, Any]:
    return get_sync_tracker().execute_reload_handoff(
        flp_path,
        fl_running=fl_running,
        fl_title=fl_title,
        reopen_fn=reopen_fn,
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
    "mark_reloaded",
    "prepare_save_handoff",
    "record_disk_commit",
    "record_live_baseline",
    "reset_sync_tracker",
]
