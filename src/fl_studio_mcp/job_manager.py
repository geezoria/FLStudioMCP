"""Bounded background jobs for long tool work (renders, stem separation, analysis).

A tool submits a callable and returns the job id at once; the model polls
``status``/``result`` or cancels. Standard library only.

    def work(job: JobContext) -> dict:
        proc = subprocess.Popen(...)
        job.register_cancel_hook(proc.terminate)
        while proc.poll() is None:
            job.check_cancelled()
            job.report_progress(estimate(), "separating stems")
            job.wait_cancelled(0.5)
        return {"stems": [...]}

    info = get_job_manager().submit("stems", work, conflict_paths=[out_dir])

Jobs run on a ``ThreadPoolExecutor`` (default 3 workers). At most
``max_retained`` finished jobs are kept, oldest evicted first. Two active jobs
may not share a ``conflict_paths`` entry (same output file or folder).
"""

from __future__ import annotations

import atexit
import ctypes
import itertools
import logging
import math
import os
import threading
import time
import uuid
from collections import OrderedDict
from collections.abc import Callable
from concurrent.futures import Future, ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from . import state_store

log = logging.getLogger(__name__)

QUEUED = "queued"
RUNNING = "running"
COMPLETED = "completed"
FAILED = "failed"
CANCELLED = "cancelled"
INTERRUPTED = "interrupted"
INTERRUPTED_ERROR = "MCP server restarted while job was running"
ACTIVE_STATES = frozenset({QUEUED, RUNNING})
FINISHED_STATES = frozenset({COMPLETED, FAILED, CANCELLED, INTERRUPTED})
_JOBS_STATE_NAMESPACE = "jobs"

#: Longest ``result(wait_sec=...)`` honours, so a tool call can't hang forever.
MAX_WAIT_SEC = 600.0
_PROGRESS_FORWARD_INTERVAL = 0.25
_WIN_PROCESS_QUERY_LIMITED_INFORMATION = 0x1000
_WIN_STILL_ACTIVE = 259
_WIN_ERROR_ACCESS_DENIED = 5

_WIN_KERNEL32: Any | None = None
_WIN_KERNEL32_LOCK = threading.Lock()
_LIVE_MANAGER_IDS: set[str] = set()
_LIVE_MANAGERS_LOCK = threading.Lock()
_ALL_STATES = ACTIVE_STATES | FINISHED_STATES
_MIN_JOB_TS = 0.0
_MAX_JOB_TS = 4_102_444_800.0


def _is_valid_status(value: Any, allowed: frozenset[str] = _ALL_STATES) -> bool:
    return isinstance(value, str) and value in allowed


def _valid_timestamp(value: Any) -> float | None:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    if not math.isfinite(value):
        return None
    val = float(value)
    return val if _MIN_JOB_TS <= val <= _MAX_JOB_TS else None


def _parse_pid(raw: Any) -> int | None:
    if isinstance(raw, int) and not isinstance(raw, bool) and raw > 0:
        return int(raw)
    return None


def _parse_manager_id(raw: Any) -> str | None:
    return raw.strip() if isinstance(raw, str) and raw.strip() else None


def _register_live_manager(manager_id: str) -> None:
    with _LIVE_MANAGERS_LOCK:
        _LIVE_MANAGER_IDS.add(manager_id)


def _unregister_live_manager(manager_id: str) -> None:
    with _LIVE_MANAGERS_LOCK:
        _LIVE_MANAGER_IDS.discard(manager_id)


def _is_live_owner(
    owner_pid: int | None,
    owner_manager_id: str | None = None,
    *,
    self_manager_id: str | None = None,
    allow_same_pid_alive: bool = False,
) -> bool:
    if owner_pid is None:
        return False
    if owner_pid != os.getpid():
        return _pid_is_alive(owner_pid)
    if owner_manager_id is not None:
        if self_manager_id is not None and owner_manager_id == self_manager_id:
            return True
        with _LIVE_MANAGERS_LOCK:
            return owner_manager_id in _LIVE_MANAGER_IDS
    return allow_same_pid_alive and _pid_is_alive(owner_pid)


def _get_win_kernel32() -> Any:
    global _WIN_KERNEL32
    with _WIN_KERNEL32_LOCK:
        if _WIN_KERNEL32 is None:
            import ctypes.wintypes as wintypes

            k32 = ctypes.WinDLL("kernel32", use_last_error=True)
            k32.OpenProcess.argtypes = [wintypes.DWORD, wintypes.BOOL, wintypes.DWORD]
            k32.OpenProcess.restype = wintypes.HANDLE
            k32.GetExitCodeProcess.argtypes = [wintypes.HANDLE, ctypes.POINTER(wintypes.DWORD)]
            k32.GetExitCodeProcess.restype = wintypes.BOOL
            k32.CloseHandle.argtypes = [wintypes.HANDLE]
            k32.CloseHandle.restype = wintypes.BOOL
            _WIN_KERNEL32 = k32
        return _WIN_KERNEL32


def _pid_is_alive(pid: int) -> bool:
    """Return True iff OS process ``pid`` is currently running (cross-platform)."""
    if isinstance(pid, bool) or not isinstance(pid, int) or pid <= 0:
        return False
    if os.name == "nt":
        import ctypes.wintypes as wintypes

        try:
            k32 = _get_win_kernel32()
            handle = k32.OpenProcess(_WIN_PROCESS_QUERY_LIMITED_INFORMATION, False, pid)
        except (OSError, OverflowError):
            return False
        if not handle:
            return ctypes.get_last_error() == _WIN_ERROR_ACCESS_DENIED
        try:
            exit_code = wintypes.DWORD()
            if not k32.GetExitCodeProcess(handle, ctypes.byref(exit_code)):
                return False
            return exit_code.value == _WIN_STILL_ACTIVE
        finally:
            k32.CloseHandle(handle)
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    except OSError:
        return False
    return True


def _is_live_peer_pid(pid: int | None) -> bool:
    return pid is not None and pid != os.getpid() and _pid_is_alive(pid)


class JobCancelledError(Exception):
    """Raised by :meth:`JobContext.check_cancelled` once the job is cancelled."""


class JobConflictError(ValueError):
    """Another active job writes to the same output path."""


class UnknownJobError(ValueError):
    """No job with that id (never submitted, or evicted)."""


def _norm_path(p: str | os.PathLike[str]) -> str:
    return os.path.normcase(os.path.abspath(os.fspath(p)))


def _iso(ts: float) -> str:
    return datetime.fromtimestamp(ts, tz=timezone.utc).isoformat(timespec="seconds")


class _Job:
    __slots__ = (
        "job_id", "kind", "label", "fn", "status", "progress", "message",
        "created_at", "updated_at", "owner_pid", "owner_manager_id", "read_only",
        "created_mono", "started_mono", "finished_mono", "result", "error",
        "cancel_event", "done_event", "hooks", "conflict_paths", "future",
        "progress_callback", "last_forward", "seq",
    )

    def __init__(
        self,
        job_id: str,
        kind: str,
        label: str,
        fn: Callable[[JobContext], Any],
        conflict_paths: tuple[str, ...],
        progress_callback: Callable[[float, str], None] | None,
        seq: int,
        *,
        owner_manager_id: str | None = None,
    ) -> None:
        self.job_id = job_id
        self.kind = kind
        self.label = label
        self.fn = fn
        self.status = QUEUED
        self.progress = 0.0
        self.message = ""
        self.created_at = time.time()
        self.updated_at = self.created_at
        self.owner_pid: int | None = os.getpid()
        self.owner_manager_id: str | None = owner_manager_id
        self.read_only = False
        self.created_mono = time.monotonic()
        self.started_mono: float | None = None
        self.finished_mono: float | None = None
        self.result: Any = None
        self.error: str | None = None
        self.cancel_event = threading.Event()
        self.done_event = threading.Event()
        self.hooks: list[Callable[[], None]] = []
        self.conflict_paths = conflict_paths
        self.future: Future[Any] | None = None
        self.progress_callback = progress_callback
        self.last_forward = 0.0
        self.seq = seq

    def snapshot(self, *, with_result: bool = True) -> dict[str, Any]:
        now = time.monotonic()
        end = self.finished_mono if self.finished_mono is not None else now
        out: dict[str, Any] = {
            "job_id": self.job_id,
            "kind": self.kind,
            "label": self.label,
            "status": self.status,
            "progress": round(self.progress, 4),
            "message": self.message,
            "created_at": _iso(self.created_at),
            "elapsed_sec": round(end - self.created_mono, 3),
            "run_sec": round(end - self.started_mono, 3) if self.started_mono is not None else 0.0,
            "done": self.status in FINISHED_STATES,
            "cancel_requested": self.cancel_event.is_set(),
        }
        if self.owner_pid is not None:
            out["owner_pid"] = self.owner_pid
        if self.read_only:
            out["read_only"] = True
        if self.conflict_paths:
            out["conflict_paths"] = list(self.conflict_paths)
        if self.error is not None:
            out["error"] = self.error
        if with_result and self.status == COMPLETED:
            out["result"] = self.result
        return out

    def summary_record(self) -> dict[str, Any]:
        """Compact JSON-serializable metadata summary (no closures or large result payloads)."""
        now = time.monotonic()
        end = self.finished_mono if self.finished_mono is not None else now
        out: dict[str, Any] = {
            "job_id": self.job_id,
            "kind": self.kind,
            "label": self.label,
            "status": self.status,
            "progress": round(self.progress, 4),
            "message": self.message,
            "created_at": self.created_at,
            "updated_at": self.updated_at,
            "owner_pid": self.owner_pid if self.owner_pid is not None else os.getpid(),
            "elapsed_sec": round(max(0.0, end - self.created_mono), 3),
            "run_sec": round(max(0.0, end - self.started_mono), 3) if self.started_mono is not None else 0.0,
            "cancel_requested": self.cancel_event.is_set(),
        }
        if self.owner_manager_id is not None:
            out["owner_manager_id"] = self.owner_manager_id
        if self.conflict_paths:
            out["conflict_paths"] = list(self.conflict_paths)
        if self.error is not None:
            out["error"] = self.error
        return out

    @classmethod
    def from_record(
        cls,
        data: dict[str, Any],
        seq: int,
        *,
        allow_same_pid_alive: bool = False,
        self_manager_id: str | None = None,
    ) -> tuple[_Job, bool] | None:
        """Rebuild a job summary from persisted JSON, isolating malformed rows safely.

        Active jobs whose owning PID/manager is missing or no longer alive transition to
        ``interrupted``; active jobs owned by another live process or peer manager are
        preserved as read-only snapshots without mutating disk state.
        """
        if not isinstance(data, dict):
            return None
        job_id = data.get("job_id")
        kind = data.get("kind")
        status = data.get("status")
        if (
            not isinstance(job_id, str)
            or not job_id.strip()
            or not isinstance(kind, str)
            or not kind.strip()
            or not _is_valid_status(status)
        ):
            return None

        raw_paths = data.get("conflict_paths")
        conflict_paths = (
            tuple(_norm_path(p) for p in raw_paths if isinstance(p, str) and p.strip())
            if isinstance(raw_paths, list)
            else ()
        )
        owner_manager_id = _parse_manager_id(data.get("owner_manager_id"))
        job = cls(
            job_id=job_id,
            kind=kind,
            label=str(data.get("label") or ""),
            fn=None,  # type: ignore[arg-type]
            conflict_paths=conflict_paths,
            progress_callback=None,
            seq=seq,
            owner_manager_id=owner_manager_id,
        )
        created_ts = _valid_timestamp(data.get("created_at"))
        if created_ts is not None:
            job.created_at = created_ts
        updated_ts = _valid_timestamp(data.get("updated_at"))
        job.updated_at = updated_ts if updated_ts is not None else job.created_at

        owner_pid = _parse_pid(data.get("owner_pid"))
        job.owner_pid = owner_pid

        elapsed_raw = data.get("elapsed_sec", 0.0)
        elapsed = (
            max(0.0, float(elapsed_raw))
            if isinstance(elapsed_raw, (int, float)) and not isinstance(elapsed_raw, bool) and math.isfinite(elapsed_raw)
            else 0.0
        )
        run_raw = data.get("run_sec", 0.0)
        run_sec = (
            max(0.0, float(run_raw))
            if isinstance(run_raw, (int, float)) and not isinstance(run_raw, bool) and math.isfinite(run_raw)
            else 0.0
        )
        now_mono = time.monotonic()
        job.created_mono = now_mono - elapsed
        job.started_mono = (now_mono - run_sec) if run_sec > 0.0 else None

        prog_raw = data.get("progress", 0.0)
        if isinstance(prog_raw, (int, float)) and not isinstance(prog_raw, bool) and math.isfinite(prog_raw):
            job.progress = min(1.0, max(0.0, float(prog_raw)))
        job.message = str(data.get("message") or "")
        if data.get("cancel_requested"):
            job.cancel_event.set()

        was_interrupted = False
        if status in ACTIVE_STATES:
            owner_alive = _is_live_owner(
                owner_pid,
                owner_manager_id,
                self_manager_id=self_manager_id,
                allow_same_pid_alive=allow_same_pid_alive,
            )
            if owner_alive:
                job.status = status
                job.read_only = True
                job.finished_mono = None
            else:
                was_interrupted = True
                job.status = INTERRUPTED
                job.error = INTERRUPTED_ERROR
                job.updated_at = time.time()
                job.finished_mono = now_mono
                if not job.message:
                    job.message = "interrupted"
                job.done_event.set()
        else:
            job.status = status
            err = data.get("error")
            job.error = str(err) if isinstance(err, str) and err else None
            job.finished_mono = now_mono
            job.done_event.set()

        return job, was_interrupted


def _run_hooks(job_id: str, hooks: list[Callable[[], None]]) -> int:
    ran = 0
    for hook in hooks:
        try:
            hook()
            ran += 1
        except Exception:
            log.warning("cancel hook for job %s failed", job_id, exc_info=True)
    return ran


class JobContext:
    """What a job function sees: progress reporting and cooperative cancellation."""

    def __init__(self, manager: BackgroundJobManager, job: _Job) -> None:
        self._manager = manager
        self._job = job

    @property
    def job_id(self) -> str:
        return self._job.job_id

    @property
    def kind(self) -> str:
        return self._job.kind

    def report_progress(self, fraction: float, message: str = "") -> None:
        """Record progress (clamped to 0..1) and forward it to the MCP callback, throttled."""
        self._manager._set_progress(self._job, fraction, message)

    def is_cancelled(self) -> bool:
        return self._job.cancel_event.is_set()

    def check_cancelled(self) -> None:
        """Raise :class:`JobCancelledError` if the job was cancelled."""
        if self._job.cancel_event.is_set():
            raise JobCancelledError(f"job {self._job.job_id} cancelled")

    def wait_cancelled(self, timeout: float) -> bool:
        """Sleep up to ``timeout`` seconds, waking early on cancel. Returns ``is_cancelled()``."""
        return self._job.cancel_event.wait(max(0.0, float(timeout)))

    def register_cancel_hook(self, cb: Callable[[], None]) -> Callable[[], None]:
        """Run ``cb`` (e.g. ``proc.terminate``) when the job is cancelled.

        If the job is already cancelled, ``cb`` runs now. Returns a function
        that unregisters the hook (call it once the subprocess has exited).
        """
        return self._manager._add_hook(self._job, cb)


class BackgroundJobManager:
    """Thread-safe bounded job runner. See the module docstring."""

    def __init__(
        self,
        max_workers: int = 3,
        max_retained: int = 64,
        *,
        persist: bool = False,
        state_dir: Path | None = None,
    ) -> None:
        if max_workers < 1:
            raise ValueError("max_workers must be >= 1")
        self.max_workers = int(max_workers)
        self.max_retained = max(1, int(max_retained))
        self._executor = ThreadPoolExecutor(
            max_workers=self.max_workers, thread_name_prefix="flmcp-job",
        )
        self._lock = threading.RLock()
        self._jobs: OrderedDict[str, _Job] = OrderedDict()
        self._active_paths: dict[str, str] = {}
        self._evicted_ids: OrderedDict[str, None] = OrderedDict()
        self._cleared_ids: set[str] = set()
        self._seq = itertools.count(1)
        self._closed = False
        self._manager_id = uuid.uuid4().hex[:12]
        _register_live_manager(self._manager_id)
        self._persist = bool(persist)
        self._state_dir = Path(state_dir).expanduser() if state_dir is not None else None
        self._load_failed = False
        if self._persist and state_store.is_persistence_enabled():
            self._load_persisted()

    def _parse_persisted_jobs(self, data: Any) -> tuple[list[tuple[_Job, bool]], bool]:
        if not isinstance(data, dict):
            return [], False
        raw_jobs = data.get("jobs")
        if not isinstance(raw_jobs, list):
            return [], False
        rebuilt: list[tuple[_Job, bool]] = []
        dropped = False
        for row in raw_jobs:
            if not isinstance(row, dict):
                dropped = True
                continue
            item = _Job.from_record(row, next(self._seq), self_manager_id=self._manager_id)
            if item is None:
                dropped = True
                continue
            rebuilt.append(item)
        return rebuilt, dropped

    def _refresh_peer_jobs_locked(self) -> None:
        """Refresh read-only peer job snapshots from disk so finished/dead peer jobs never linger."""
        if not self._persist or not state_store.is_persistence_enabled() or self._load_failed:
            return
        status, data = state_store.load_state_status(_JOBS_STATE_NAMESPACE, base_dir=self._state_dir)
        if status != "ok" or not isinstance(data, dict):
            return
        raw_jobs = data.get("jobs")
        if not isinstance(raw_jobs, list):
            return
        seen_disk_ids: set[str] = set()
        for row in raw_jobs:
            if not isinstance(row, dict):
                continue
            jid = row.get("job_id")
            if not isinstance(jid, str) or not jid.strip():
                continue
            seen_disk_ids.add(jid)
            existing = self._jobs.get(jid)
            if existing is not None and not existing.read_only:
                continue
            if jid in self._evicted_ids or jid in self._cleared_ids:
                continue
            item = _Job.from_record(row, existing.seq if existing is not None else next(self._seq), self_manager_id=self._manager_id)
            if item is None:
                continue
            rebuilt, _was_int = item
            rebuilt.read_only = True
            if existing is not None:
                existing.status = rebuilt.status
                existing.progress = rebuilt.progress
                existing.message = rebuilt.message
                existing.updated_at = rebuilt.updated_at
                existing.error = rebuilt.error
                existing.conflict_paths = rebuilt.conflict_paths
                existing.owner_pid = rebuilt.owner_pid
                existing.owner_manager_id = rebuilt.owner_manager_id
                if rebuilt.cancel_event.is_set():
                    existing.cancel_event.set()
                if rebuilt.status in FINISHED_STATES:
                    if existing.finished_mono is None:
                        existing.finished_mono = time.monotonic()
                    existing.done_event.set()
            else:
                self._jobs[jid] = rebuilt

        for jid in list(self._jobs):
            job = self._jobs[jid]
            if not job.read_only:
                continue
            if jid not in seen_disk_ids:
                self._jobs.pop(jid, None)
            elif job.status in ACTIVE_STATES and not _is_live_owner(
                job.owner_pid, job.owner_manager_id, self_manager_id=self._manager_id,
            ):
                job.status = INTERRUPTED
                job.error = INTERRUPTED_ERROR
                job.updated_at = time.time()
                job.finished_mono = time.monotonic()
                if not job.message:
                    job.message = "interrupted"
                job.done_event.set()

    def _retain_rebuilt(self, rebuilt: list[tuple[_Job, bool]]) -> list[tuple[_Job, bool]]:
        active = [(j, w) for j, w in rebuilt if j.status in ACTIVE_STATES]
        finished = [(j, w) for j, w in rebuilt if j.status in FINISHED_STATES][-self.max_retained:]
        return sorted(active + finished, key=lambda item: item[0].seq)

    def _recover_failed_load_locked(self) -> bool:
        """Retry reading persisted jobs after a startup I/O error. Caller holds ``self._lock``."""
        status, data = state_store.load_state_status(_JOBS_STATE_NAMESPACE, base_dir=self._state_dir)
        if status == "io_error":
            return False
        self._load_failed = False
        if status == "ok":
            rebuilt, _dropped = self._parse_persisted_jobs(data)
            rebuilt = self._retain_rebuilt(rebuilt)
            prior_jobs = [job for job, _ in rebuilt if job.job_id not in self._jobs]
            if prior_jobs:
                current_jobs = sorted(self._jobs.values(), key=lambda j: j.seq)
                self._seq = itertools.count(1)
                merged: OrderedDict[str, _Job] = OrderedDict()
                for job in prior_jobs + current_jobs:
                    job.seq = next(self._seq)
                    merged[job.job_id] = job
                self._jobs = merged
                self._evict()
                log.info("Merged %d persisted jobs after an earlier read failure", len(prior_jobs))
        return True

    def _persist_locked(self, *, full_clear: bool = False) -> None:
        """Persist bounded job metadata summaries to `state_store`. Caller holds `self._lock`."""
        if not self._persist or not state_store.is_persistence_enabled():
            return
        if full_clear:
            local_active = [
                j.summary_record()
                for j in sorted(self._jobs.values(), key=lambda j: j.seq)
                if j.status in ACTIVE_STATES and not j.read_only
            ]
            local_active_ids = {row["job_id"] for row in local_active}

            def _merge_clear(disk: dict[str, Any] | None) -> dict[str, Any]:
                peer_active: list[dict[str, Any]] = []
                if isinstance(disk, dict) and isinstance(disk.get("jobs"), list):
                    for row in disk["jobs"]:
                        if not isinstance(row, dict):
                            continue
                        jid = row.get("job_id")
                        kind = row.get("kind")
                        status = row.get("status")
                        if (
                            not isinstance(jid, str)
                            or not jid.strip()
                            or not isinstance(kind, str)
                            or not kind.strip()
                            or not _is_valid_status(status, ACTIVE_STATES)
                            or jid in local_active_ids
                        ):
                            continue
                        if _is_live_owner(
                            _parse_pid(row.get("owner_pid")),
                            _parse_manager_id(row.get("owner_manager_id")),
                            self_manager_id=self._manager_id,
                        ):
                            peer_active.append(dict(row))
                return {"jobs": peer_active + local_active}

            try:
                state_store.update_state(
                    _JOBS_STATE_NAMESPACE,
                    _merge_clear,
                    base_dir=self._state_dir,
                )
            except OSError as exc:
                log.warning("Could not persist cleared jobs state: %s", exc)
            return
        if self._load_failed and not self._recover_failed_load_locked():
            log.warning("Not saving jobs state: existing file still cannot be read; refusing to overwrite")
            return

        ordered = [j for j in sorted(self._jobs.values(), key=lambda j: j.seq) if not j.read_only]
        local_active_jobs = [j for j in ordered if j.status in ACTIVE_STATES]
        local_finished_jobs = [j for j in ordered if j.status in FINISHED_STATES]
        local_active = [j.summary_record() for j in local_active_jobs]
        local_finished = [j.summary_record() for j in local_finished_jobs]
        local_ids = {j.job_id for j in ordered}
        ignored_ids = set(self._evicted_ids) | self._cleared_ids

        def _created_ts(row: dict[str, Any]) -> float:
            raw = row.get("created_at")
            if isinstance(raw, (int, float)) and not isinstance(raw, bool) and math.isfinite(raw):
                return float(raw)
            return 0.0

        def _merge(disk: dict[str, Any] | None) -> dict[str, Any]:
            disk_active: list[dict[str, Any]] = []
            disk_finished: list[dict[str, Any]] = []
            if isinstance(disk, dict) and isinstance(disk.get("jobs"), list):
                for row in disk["jobs"]:
                    if not isinstance(row, dict):
                        continue
                    jid = row.get("job_id")
                    kind = row.get("kind")
                    status = row.get("status")
                    if (
                        not isinstance(jid, str)
                        or not jid.strip()
                        or not isinstance(kind, str)
                        or not kind.strip()
                        or not _is_valid_status(status)
                    ):
                        continue
                    if jid in local_ids or jid in ignored_ids:
                        continue
                    if status in ACTIVE_STATES:
                        disk_active.append(dict(row))
                    else:
                        disk_finished.append(dict(row))

            if not disk_active and not disk_finished:
                kept = sorted(
                    local_active_jobs + local_finished_jobs[-self.max_retained:],
                    key=lambda j: j.seq,
                )
                return {"jobs": [j.summary_record() for j in kept]}

            merged_finished = disk_finished + local_finished
            merged_finished.sort(key=_created_ts)
            kept_finished = merged_finished[-self.max_retained:]
            return {"jobs": kept_finished + disk_active + local_active}

        try:
            state_store.update_state(
                _JOBS_STATE_NAMESPACE,
                _merge,
                base_dir=self._state_dir,
            )
        except OSError as exc:
            log.warning("Could not persist jobs state: %s", exc)

    def _load_persisted(self) -> None:
        status, data = state_store.load_state_status(_JOBS_STATE_NAMESPACE, base_dir=self._state_dir)
        if status == "io_error":
            self._load_failed = True
            return
        self._load_failed = False
        if status != "ok":
            return
        rebuilt, dropped = self._parse_persisted_jobs(data)
        rebuilt = self._retain_rebuilt(rebuilt)
        changed = dropped or any(was_int for _, was_int in rebuilt)
        with self._lock:
            for job, _ in rebuilt:
                self._jobs[job.job_id] = job
            if changed:
                self._persist_locked()

    def _reserve_and_persist_locked(self, candidate: _Job) -> None:
        """Atomically check live peer output-path conflicts and persist ``candidate`` under lock.

        Raises :class:`JobConflictError` when another live process or peer manager already
        holds an active job overlapping ``candidate.conflict_paths``. Caller holds ``self._lock``.
        """
        if not self._persist or not state_store.is_persistence_enabled():
            return
        if self._load_failed and not self._recover_failed_load_locked():
            log.warning("Not saving jobs state: existing file still cannot be read; refusing to overwrite")
            return

        ordered = [j for j in sorted(self._jobs.values(), key=lambda j: j.seq) if not j.read_only]
        local_active = [j.summary_record() for j in ordered if j.status in ACTIVE_STATES]
        local_finished = [j.summary_record() for j in ordered if j.status in FINISHED_STATES]
        local_ids = {j.job_id for j in ordered} | {candidate.job_id}
        ignored_ids = set(self._evicted_ids) | self._cleared_ids
        want_paths = set(candidate.conflict_paths)
        conflict: list[tuple[str, str, int | None]] = []

        def _created_ts(row: dict[str, Any]) -> float:
            ts = _valid_timestamp(row.get("created_at"))
            return ts if ts is not None else 0.0

        def _reserve_merge(disk: dict[str, Any] | None) -> dict[str, Any] | None:
            disk_active: list[dict[str, Any]] = []
            disk_finished: list[dict[str, Any]] = []
            now = time.time()
            if isinstance(disk, dict) and isinstance(disk.get("jobs"), list):
                for row in disk["jobs"]:
                    if not isinstance(row, dict):
                        continue
                    jid = row.get("job_id")
                    kind = row.get("kind")
                    status = row.get("status")
                    if (
                        not isinstance(jid, str)
                        or not jid.strip()
                        or not isinstance(kind, str)
                        or not kind.strip()
                        or not _is_valid_status(status)
                    ):
                        continue
                    if jid in local_ids or jid in ignored_ids:
                        continue
                    if status in ACTIVE_STATES:
                        owner_pid = _parse_pid(row.get("owner_pid"))
                        owner_mgr = _parse_manager_id(row.get("owner_manager_id"))
                        if not _is_live_owner(owner_pid, owner_mgr, self_manager_id=self._manager_id):
                            interrupted = dict(row)
                            interrupted["status"] = INTERRUPTED
                            interrupted["error"] = INTERRUPTED_ERROR
                            interrupted["updated_at"] = now
                            if not interrupted.get("message"):
                                interrupted["message"] = "interrupted"
                            disk_finished.append(interrupted)
                            continue
                        if want_paths:
                            raw_cp = row.get("conflict_paths")
                            if isinstance(raw_cp, list):
                                for p in raw_cp:
                                    if isinstance(p, str) and p.strip():
                                        np = _norm_path(p)
                                        if np in want_paths:
                                            conflict.append((jid, np, owner_pid))
                                            return None
                        disk_active.append(dict(row))
                    else:
                        disk_finished.append(dict(row))

            merged_finished = disk_finished + local_finished
            merged_finished.sort(key=_created_ts)
            kept_finished = merged_finished[-self.max_retained:]
            return {"jobs": kept_finished + disk_active + local_active + [candidate.summary_record()]}

        try:
            state_store.update_state(
                _JOBS_STATE_NAMESPACE,
                _reserve_merge,
                base_dir=self._state_dir,
            )
        except (OSError, TimeoutError) as exc:
            log.warning("Could not persist job reservation for %s: %s", candidate.job_id, exc)
            return

        if conflict:
            holder_id, path, holder_pid = conflict[0]
            pid_note = f" (pid {holder_pid})" if holder_pid is not None else ""
            raise JobConflictError(
                f"job {holder_id}{pid_note} is already writing {path}; wait for it, cancel it, "
                "or choose another output path"
            )

    # ----------------------------------------------------------------- submit
    def submit(
        self,
        kind: str,
        fn: Callable[[JobContext], Any],
        *,
        label: str = "",
        conflict_paths: list[str] | None = None,
        progress_callback: Callable[[float, str], None] | None = None,
    ) -> dict[str, Any]:
        """Queue ``fn(job_ctx)``. Returns the job snapshot (``job_id``, ``status``…).

        Atomically checks and reserves ``conflict_paths`` in persisted state across
        processes before accepting the job. Raises :class:`JobConflictError` when
        an active job already holds one of ``conflict_paths``, and ``RuntimeError``
        after :meth:`shutdown`.
        """
        if not callable(fn):
            raise ValueError("fn must be callable")
        paths = tuple(dict.fromkeys(_norm_path(p) for p in (conflict_paths or []) if p))
        with self._lock:
            if self._closed:
                raise RuntimeError("job manager is shut down")
            for p in paths:
                holder = self._active_paths.get(p)
                if holder is not None:
                    raise JobConflictError(
                        f"job {holder} is already writing {p}; wait for it, cancel it, "
                        "or choose another output path"
                    )
            job = _Job(
                uuid.uuid4().hex[:12], str(kind), str(label), fn, paths, progress_callback,
                next(self._seq),
                owner_manager_id=self._manager_id,
            )
            self._reserve_and_persist_locked(job)
            self._jobs[job.job_id] = job
            for p in paths:
                self._active_paths[p] = job.job_id
            try:
                job.future = self._executor.submit(self._run, job)
            except RuntimeError:
                self._jobs.pop(job.job_id, None)
                self._release_paths(job)
                self._cleared_ids.add(job.job_id)
                self._persist_locked()
                raise
            return job.snapshot()

    # -------------------------------------------------------------- execution
    def _run(self, job: _Job) -> None:
        with self._lock:
            if job.cancel_event.is_set():
                self._finish(job, CANCELLED)
                return
            job.status = RUNNING
            job.started_mono = time.monotonic()
            job.updated_at = time.time()
            self._persist_locked()
        ctx = JobContext(self, job)
        try:
            result = job.fn(ctx)
        except JobCancelledError:
            with self._lock:
                self._finish(job, CANCELLED)
        except BaseException as exc:
            with self._lock:
                if job.cancel_event.is_set():
                    self._finish(job, CANCELLED)
                else:
                    log.warning("job %s (%s) failed", job.job_id, job.kind, exc_info=True)
                    job.error = f"{type(exc).__name__}: {exc}"
                    self._finish(job, FAILED)
            if not isinstance(exc, Exception):
                raise
        else:
            with self._lock:
                if job.cancel_event.is_set():
                    self._finish(job, CANCELLED)
                else:
                    job.result = result
                    job.progress = 1.0
                    self._finish(job, COMPLETED)

    def _finish(self, job: _Job, status: str) -> None:
        """Mark a job finished. Caller holds the lock."""
        if job.status in FINISHED_STATES:
            return
        job.status = status
        job.finished_mono = time.monotonic()
        job.updated_at = time.time()
        if status == CANCELLED and job.message in ("", "cancelling"):
            job.message = "cancelled"
        job.hooks.clear()
        job.fn = None  # type: ignore[assignment]  # drop closures (big buffers) early
        self._release_paths(job)
        # The final 1.0 goes out before anyone waiting on done_event can return
        # (and close the forwarder), then the callback is dropped for good.
        if status == COMPLETED:
            self._forward(job, 1.0, job.message, force=True)
        cb = job.progress_callback
        job.progress_callback = None
        close = getattr(cb, "close", None)
        if callable(close):
            try:
                close()
            except Exception:
                log.debug("closing progress callback for job %s failed", job.job_id, exc_info=True)
        job.done_event.set()
        self._evict()
        self._persist_locked()

    def _release_paths(self, job: _Job) -> None:
        for p in job.conflict_paths:
            if self._active_paths.get(p) == job.job_id:
                del self._active_paths[p]

    def _evict(self) -> None:
        finished = [j for j in self._jobs.values() if j.status in FINISHED_STATES]
        excess = len(finished) - self.max_retained
        if excess <= 0:
            return
        finished.sort(key=lambda j: (j.finished_mono or 0.0, j.seq))
        for j in finished[:excess]:
            self._jobs.pop(j.job_id, None)
            self._evicted_ids[j.job_id] = None
            self._evicted_ids.move_to_end(j.job_id)
            while len(self._evicted_ids) > 512:
                self._evicted_ids.popitem(last=False)

    def _set_progress(self, job: _Job, fraction: float, message: str) -> None:
        try:
            value = float(fraction)
        except (TypeError, ValueError):
            return
        if value != value:  # NaN
            return
        value = min(1.0, max(0.0, value))
        with self._lock:
            if job.status in FINISHED_STATES:
                return
            job.progress = value
            job.updated_at = time.time()
            if message:
                job.message = str(message)
            msg = job.message
        self._forward(job, value, msg)

    def _forward(self, job: _Job, value: float, message: str, *, force: bool = False) -> None:
        cb = job.progress_callback
        if cb is None:
            return
        now = time.monotonic()
        if not force and value < 1.0 and now - job.last_forward < _PROGRESS_FORWARD_INTERVAL:
            return
        job.last_forward = now
        try:
            cb(value, message)
        except Exception:
            log.debug("progress callback for job %s failed", job.job_id, exc_info=True)

    def _add_hook(self, job: _Job, cb: Callable[[], None]) -> Callable[[], None]:
        if not callable(cb):
            raise ValueError("cancel hook must be callable")
        with self._lock:
            run_now = job.cancel_event.is_set()
            if not run_now and job.status not in FINISHED_STATES:
                job.hooks.append(cb)
        if run_now:
            _run_hooks(job.job_id, [cb])

        def unregister() -> None:
            with self._lock:
                try:
                    job.hooks.remove(cb)
                except ValueError:
                    pass

        return unregister

    # ---------------------------------------------------------------- queries
    def _get(self, job_id: str) -> _Job:
        job = self._jobs.get(str(job_id))
        if job is None:
            raise UnknownJobError(
                f"unknown job id {job_id!r} (never submitted, or evicted after finishing)"
            )
        return job

    def status(self, job_id: str) -> dict[str, Any]:
        """Snapshot: status, progress 0..1, message, elapsed_sec, result or error."""
        with self._lock:
            self._refresh_peer_jobs_locked()
            return self._get(job_id).snapshot()

    def list_jobs(self, include_finished: bool = True, limit: int = 20) -> list[dict[str, Any]]:
        """Newest first, without results (use :meth:`status`/:meth:`result` for those)."""
        with self._lock:
            self._refresh_peer_jobs_locked()
            jobs = sorted(self._jobs.values(), key=lambda j: j.seq, reverse=True)
            if not include_finished:
                jobs = [j for j in jobs if j.status in ACTIVE_STATES]
            return [j.snapshot(with_result=False) for j in jobs[: max(0, int(limit))]]

    def active_count(self) -> int:
        """How many jobs are queued or running (all of them, not a listing window)."""
        with self._lock:
            self._refresh_peer_jobs_locked()
            return sum(1 for j in self._jobs.values() if j.status in ACTIVE_STATES)

    def result(self, job_id: str, wait_sec: float = 0.0) -> dict[str, Any]:
        """Wait up to ``wait_sec`` (capped at 600 s) for the job, then return its snapshot.

        Blocks the calling thread: from async code run it via ``anyio.to_thread``.
        """
        with self._lock:
            self._refresh_peer_jobs_locked()
            job = self._get(job_id)
            is_peer = job.read_only
        wait = min(MAX_WAIT_SEC, max(0.0, float(wait_sec)))
        if wait > 0:
            if is_peer:
                deadline = time.monotonic() + wait
                while True:
                    with self._lock:
                        self._refresh_peer_jobs_locked()
                        cur = self._jobs.get(str(job_id))
                        if cur is None or cur.status in FINISHED_STATES:
                            break
                    remaining = deadline - time.monotonic()
                    if remaining <= 0:
                        break
                    time.sleep(min(0.05, remaining))
            else:
                job.done_event.wait(wait)
        with self._lock:
            if is_peer:
                self._refresh_peer_jobs_locked()
                cur = self._jobs.get(str(job_id))
                return (cur or job).snapshot()
            return job.snapshot()

    # ----------------------------------------------------------------- cancel
    def cancel(self, job_id: str) -> dict[str, Any]:
        """Request cancellation and run the job's cancel hooks (outside the lock)."""
        with self._lock:
            self._refresh_peer_jobs_locked()
            job = self._get(job_id)
            if job.status in FINISHED_STATES:
                snap = job.snapshot(with_result=False)
                return {**snap, "ok": False, "reason": f"job already {job.status}"}
            if job.read_only:
                snap = job.snapshot(with_result=False)
                return {
                    **snap,
                    "ok": False,
                    "reason": f"job is owned by another live process (pid {job.owner_pid})",
                }
            job.cancel_event.set()
            job.message = "cancelling"
            job.updated_at = time.time()
            hooks = list(job.hooks)
            job.hooks.clear()
            if job.status == QUEUED and job.future is not None and job.future.cancel():
                self._finish(job, CANCELLED)
            else:
                self._persist_locked()
        ran = _run_hooks(job.job_id, hooks)
        with self._lock:
            snap = job.snapshot(with_result=False)
        return {**snap, "ok": True, "hooks_run": ran}

    def clear(self) -> int:
        """Drop finished jobs and clear persisted finished history while active jobs keep running.

        Preserves active ``queued``/``running`` jobs owned by other live PIDs on disk.
        """
        with self._lock:
            self._refresh_peer_jobs_locked()
            finished_ids = [jid for jid, j in self._jobs.items() if j.status in FINISHED_STATES]
            for jid in finished_ids:
                self._jobs.pop(jid, None)
                self._cleared_ids.add(jid)
            stale_peer_ids = [
                jid for jid, j in self._jobs.items()
                if j.read_only and not _is_live_owner(
                    j.owner_pid, j.owner_manager_id, self_manager_id=self._manager_id,
                )
            ]
            for jid in stale_peer_ids:
                self._jobs.pop(jid, None)
            self._load_failed = False
            self._persist_locked(full_clear=True)
            return len(finished_ids)

    def shutdown(self, wait: bool = False) -> None:
        """Cancel every active job (running hooks) and stop the worker pool."""
        with self._lock:
            self._closed = True
            _unregister_live_manager(self._manager_id)
            active = [
                j.job_id for j in self._jobs.values()
                if j.status in ACTIVE_STATES and not j.read_only
            ]
        for job_id in active:
            try:
                self.cancel(job_id)
            except UnknownJobError:
                pass
        self._executor.shutdown(wait=wait, cancel_futures=True)


def read_persisted_jobs(
    *,
    state_dir: Path | None = None,
    include_finished: bool = True,
    limit: int | None = None,
) -> list[dict[str, Any]]:
    """Read persisted job snapshots from ``jobs.json`` without mutating disk.

    Pure read-only helper (safe for concurrent observers such as ``console_server``):
    reads through :func:`state_store.load_state`, never writes ``jobs.json``, and
    returns newest jobs first in the same snapshot shape as
    :meth:`BackgroundJobManager.list_jobs`.
    """
    base_dir = Path(state_dir).expanduser() if state_dir is not None else None
    data = state_store.load_state(_JOBS_STATE_NAMESPACE, base_dir=base_dir)
    if not isinstance(data, dict):
        return []
    raw_jobs = data.get("jobs")
    if not isinstance(raw_jobs, list):
        return []
    rebuilt: list[_Job] = []
    for seq, row in enumerate(raw_jobs, start=1):
        if not isinstance(row, dict):
            continue
        item = _Job.from_record(row, seq, allow_same_pid_alive=True)
        if item is None:
            continue
        job, _was_interrupted = item
        if not include_finished and job.status not in ACTIVE_STATES:
            continue
        rebuilt.append(job)
    rebuilt.reverse()
    if limit is not None:
        rebuilt = rebuilt[: max(0, int(limit))]
    return [j.snapshot(with_result=False) for j in rebuilt]


_default: BackgroundJobManager | None = None
_default_lock = threading.Lock()
_atexit_registered = False


def _shutdown_default() -> None:
    mgr = _default
    if mgr is not None:
        mgr.shutdown(wait=False)


def _ensure_atexit_registered() -> None:
    """Register `_shutdown_default` once. Caller holds `_default_lock`."""
    global _atexit_registered
    if _atexit_registered:
        return
    # threading's exit hooks run before atexit's and in reverse order, so
    # this cancels jobs before concurrent.futures joins the workers.
    register = getattr(threading, "_register_atexit", None)
    try:
        if register is None:
            raise RuntimeError
        register(_shutdown_default)
    except RuntimeError:
        atexit.register(_shutdown_default)
    _atexit_registered = True


def get_job_manager() -> BackgroundJobManager:
    """The process-wide manager, created on first use.

    At interpreter exit its active jobs are cancelled (hooks run, so
    subprocesses die) before the worker threads are joined.
    """
    global _default
    with _default_lock:
        if _default is None:
            _default = BackgroundJobManager(persist=state_store.env_requests_persistence())
            _ensure_atexit_registered()
        return _default


def configure_job_manager(
    *,
    max_workers: int = 3,
    max_retained: int = 64,
    persist: bool = True,
    state_dir: Path | None = None,
) -> BackgroundJobManager:
    """Configure and replace the process-wide job manager with explicit persistence settings."""
    global _default
    with _default_lock:
        prev = _default
        if prev is not None:
            with prev._lock:
                prev._persist = False
                _unregister_live_manager(prev._manager_id)
        _default = BackgroundJobManager(
            max_workers=max_workers,
            max_retained=max_retained,
            persist=persist,
            state_dir=state_dir,
        )
        _ensure_atexit_registered()
        new_mgr = _default
    if prev is not None:
        prev.shutdown(wait=False)
    return new_mgr


def reset_job_manager(*, wait: bool = False, clear_persisted: bool = False) -> None:
    """Shut down and clear the process-wide job manager (optionally removing persisted state)."""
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
                _unregister_live_manager(prev._manager_id)
    if prev is not None:
        prev.shutdown(wait=wait)
    if clear_persisted:
        if prev is not None and prev_persisted:
            state_store.clear_state(_JOBS_STATE_NAMESPACE, base_dir=prev_state_dir)
        elif prev is None and state_store.env_requests_persistence():
            state_store.clear_state(_JOBS_STATE_NAMESPACE)


__all__ = [
    "ACTIVE_STATES",
    "BackgroundJobManager",
    "CANCELLED",
    "COMPLETED",
    "FAILED",
    "FINISHED_STATES",
    "INTERRUPTED",
    "INTERRUPTED_ERROR",
    "JobCancelledError",
    "JobConflictError",
    "JobContext",
    "QUEUED",
    "RUNNING",
    "UnknownJobError",
    "configure_job_manager",
    "get_job_manager",
    "read_persisted_jobs",
    "reset_job_manager",
]
