"""Durable local JSON state store for fLMCP runtime managers.

Stores versioned JSON documents under ``~/.flmcp/state/<namespace>.json`` (or
``FLMCP_STATE_DIR``). Writes use temp-file + fsync + ``os.replace`` with
Windows ``PermissionError`` retries; corrupt files are quarantined aside to
``<namespace>.json.corrupt-<ns>`` so a damaged write never crashes startup.

Pure standard library. Python 3.10+ compatible. Never prints to stdout.
"""

from __future__ import annotations

import errno
import json
import logging
import math
import os
import re
import sys
import tempfile
import threading
import time
import weakref
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any

log = logging.getLogger(__name__)

STATE_DIR_ENV = "FLMCP_STATE_DIR"
PERSIST_STATE_ENV = "FLMCP_PERSIST_STATE"

_FALSY = frozenset({"0", "false", "no", "off"})
_TRUTHY = frozenset({"1", "true", "yes", "on"})
_NAMESPACE_RE = re.compile(r"^[a-z0-9_-]{1,64}$")

_REPLACE_ATTEMPTS = 5
_REPLACE_BACKOFF_SEC = 0.02
_LOCK_MIN_BACKOFF_SEC = 0.005
_LOCK_MAX_BACKOFF_SEC = 0.02


class _LockSlot:
    __slots__ = ("rlock", "depth", "__weakref__")

    def __init__(self) -> None:
        self.rlock = threading.RLock()
        self.depth = 0


_INPROC_LOCKS_GUARD = threading.Lock()
_INPROC_LOCKS: weakref.WeakValueDictionary[str, _LockSlot] = weakref.WeakValueDictionary()


def state_dir() -> Path:
    """Directory for durable local state (``FLMCP_STATE_DIR`` or ``~/.flmcp/state``)."""
    raw = os.environ.get(STATE_DIR_ENV, "").strip()
    if raw:
        return Path(os.path.expandvars(raw)).expanduser()
    return Path.home() / ".flmcp" / "state"


def is_persistence_enabled() -> bool:
    """True by default; returns False when ``FLMCP_PERSIST_STATE`` is ``0``/``false``/``no``/``off``."""
    raw = os.environ.get(PERSIST_STATE_ENV, "").strip().lower()
    return raw not in _FALSY


def env_requests_persistence() -> bool:
    """True when persistence is enabled AND the user explicitly configured ``FLMCP_STATE_DIR``
    or opted in with ``FLMCP_PERSIST_STATE=1`` (used by lazy singletons outside server startup)."""
    if not is_persistence_enabled():
        return False
    if os.environ.get(STATE_DIR_ENV, "").strip():
        return True
    raw = os.environ.get(PERSIST_STATE_ENV, "").strip().lower()
    return raw in _TRUTHY


def _validate_namespace(namespace: str) -> str:
    if not isinstance(namespace, str) or not _NAMESPACE_RE.fullmatch(namespace):
        raise ValueError(
            f"Invalid state namespace {namespace!r}: expected 1..64 chars matching ^[a-z0-9_-]{{1,64}}$"
        )
    return namespace


def state_path(namespace: str, *, base_dir: Path | None = None) -> Path:
    """Resolved path ``<dir>/<namespace>.json`` for a validated state namespace."""
    ns = _validate_namespace(namespace)
    root = Path(base_dir).expanduser() if base_dir is not None else state_dir()
    return root / f"{ns}.json"


def _validate_timeout(timeout: float) -> float:
    if (
        isinstance(timeout, bool)
        or not isinstance(timeout, (int, float))
        or not math.isfinite(timeout)
        or float(timeout) < 0.0
    ):
        raise ValueError("timeout must be a non-negative finite number")
    return float(timeout)


def _validate_max_age(max_age_sec: float | None) -> float | None:
    if max_age_sec is None:
        return None
    if (
        isinstance(max_age_sec, bool)
        or not isinstance(max_age_sec, (int, float))
        or not math.isfinite(max_age_sec)
        or float(max_age_sec) < 0.0
    ):
        raise ValueError("max_age_sec must be a non-negative finite number")
    return float(max_age_sec)


_CASE_INSENSITIVE_DEV_CACHE: dict[int, bool] = {}
_CASE_INSENSITIVE_DEV_LOCK = threading.Lock()


def _strip_win_verbatim_prefix(path_str: str) -> str:
    """Strip Windows ``\\\\?\\`` / ``\\\\?\\UNC\\`` verbatim prefixes from resolved paths."""
    if path_str.startswith("\\\\?\\UNC\\"):
        return "\\\\" + path_str[8:]
    if path_str.startswith("\\\\?\\") and len(path_str) >= 6 and path_str[5] == ":":
        return path_str[4:]
    return path_str


def _probe_case_insensitive_dir(anc: Path, target_dev: int) -> bool:
    """Detect whether the volume ``target_dev`` hosting ``anc`` folds filename case (APFS/HFS+/NTFS).

    Looks at directories first. A state file can be replaced by another process between
    the two lookups of a comparison, which makes one file look like two. The answer is
    cached and part of the lock name, so a wrong one would leave this process holding a
    different lock from its peers.
    """
    top = anc if anc.is_dir() else anc.parent
    cur: Path | None = top
    while cur is not None and cur.name:
        try:
            if os.stat(cur).st_dev != target_dev:
                break
            swapped = cur.name.swapcase()
            if swapped != cur.name:
                alt = cur.with_name(swapped)
                return alt.exists() and os.path.samefile(cur, alt)
        except OSError:
            break
        parent = cur.parent
        cur = None if parent == cur else parent
    try:
        with os.scandir(top) as it:
            for entry in it:
                swapped = entry.name.swapcase()
                if swapped == entry.name:
                    continue
                alt = top / swapped
                try:
                    if not alt.exists():
                        if os.path.lexists(entry.path):
                            return False
                    elif os.path.samefile(entry.path, alt):
                        return True
                    # Otherwise the entry was removed or replaced meanwhile: ask the next one.
                except OSError:
                    continue
    except OSError:
        pass
    return sys.platform in ("darwin", "win32")


def _is_case_insensitive_path(path: Path) -> bool:
    """Return True if ``path`` resides on a case-insensitive filesystem (Windows or macOS APFS/HFS+)."""
    if os.name == "nt" or sys.platform == "win32":
        return True
    if sys.platform != "darwin":
        return False
    cur = path
    while True:
        try:
            st = os.stat(cur)
            dev = st.st_dev
            with _CASE_INSENSITIVE_DEV_LOCK:
                cached = _CASE_INSENSITIVE_DEV_CACHE.get(dev)
            if cached is not None:
                return cached
            result = _probe_case_insensitive_dir(cur, dev)
            with _CASE_INSENSITIVE_DEV_LOCK:
                _CASE_INSENSITIVE_DEV_CACHE[dev] = result
            return result
        except OSError:
            parent = cur.parent
            if parent == cur:
                return True
            cur = parent


def _canonical_lock_path_str(path: Path) -> str:
    """Return a stable canonical path string for cross-process lock keys and reservations.

    Resolves symlinks (e.g. ``/var`` -> ``/private/var`` on macOS), strips Windows
    ``\\\\?\\`` verbatim prefixes (which can appear transiently during ``os.replace``),
    and folds case on case-insensitive filesystems (NTFS and case-insensitive APFS/HFS+)
    so case-aliased paths like ``JOURNAL.json`` and ``journal.json`` hash identically.
    """
    expanded = path.expanduser()
    try:
        if os.name == "nt" and not expanded.is_symlink():
            parent_str = _strip_win_verbatim_prefix(str(expanded.parent.resolve()))
            raw = os.path.normpath(os.path.join(parent_str, expanded.name))
        else:
            raw = _strip_win_verbatim_prefix(str(expanded.resolve()))
    except OSError:
        raw = _strip_win_verbatim_prefix(os.path.abspath(str(expanded)))
    norm = os.path.normcase(raw)
    if _is_case_insensitive_path(Path(raw)):
        return norm.casefold()
    return norm


def canonical_path_key(path: str | os.PathLike[str]) -> str:
    """Public canonical path identity key shared across lock targets and reservations."""
    return _canonical_lock_path_str(Path(os.fspath(path)))


def _lock_key(lock_path: Path) -> str:
    return _canonical_lock_path_str(lock_path)


@contextmanager
def state_lock(
    namespace: str,
    *,
    base_dir: Path | None = None,
    timeout: float = 5.0,
    always_lock: bool = False,
) -> Iterator[None]:
    """Acquire an exclusive in-process + cross-process lock for ``namespace``.

    Acquires an in-process per-lock-path :class:`threading.RLock` first so
    reentrant or multi-threaded calls within one process serialize without
    self-deadlocking on Windows ``msvcrt.locking`` or POSIX ``fcntl.flock``,
    then acquires a cross-process exclusive lock on ``<dir>/.<namespace>.lock``.
    Never deletes the lock file on release. Yields immediately without touching
    disk when ``always_lock`` is False and :func:`is_persistence_enabled` is False;
    pass ``always_lock=True`` when locking an explicitly configured persistence
    path independent of ``FLMCP_PERSIST_STATE``.
    """
    path = state_path(namespace, base_dir=base_dir)
    eff_timeout = _validate_timeout(timeout)
    if not always_lock and not is_persistence_enabled():
        yield
        return

    lock_path = path.parent / f".{path.stem}.lock"
    key = _lock_key(lock_path)
    with _INPROC_LOCKS_GUARD:
        slot = _INPROC_LOCKS.get(key)
        if slot is None:
            slot = _LockSlot()
            _INPROC_LOCKS[key] = slot

    deadline = time.monotonic() + eff_timeout
    if eff_timeout <= 0.0:
        got_inproc = slot.rlock.acquire(blocking=False)
    else:
        got_inproc = slot.rlock.acquire(timeout=eff_timeout)
    if not got_inproc:
        raise TimeoutError(f"Timed out after {eff_timeout:g}s waiting for state lock {lock_path}")

    try:
        if slot.depth > 0:
            slot.depth += 1
            try:
                yield
            finally:
                slot.depth -= 1
            return

        lock_path.parent.mkdir(parents=True, exist_ok=True)
        # Never delete the lock file: waiters must lock the same inode/file even
        # while a holder exits. Windows permits byte-range locking past EOF.
        with lock_path.open("a+b") as lock_file:
            fd = lock_file.fileno()
            if os.name == "nt":
                import msvcrt

                def acquire() -> None:
                    lock_file.seek(0)
                    msvcrt.locking(fd, msvcrt.LK_NBLCK, 1)

                def release() -> None:
                    lock_file.seek(0)
                    msvcrt.locking(fd, msvcrt.LK_UNLCK, 1)
            else:
                import fcntl

                def acquire() -> None:
                    fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)

                def release() -> None:
                    fcntl.flock(fd, fcntl.LOCK_UN)

            delay = _LOCK_MIN_BACKOFF_SEC
            while True:
                try:
                    acquire()
                    break
                except OSError as exc:
                    if exc.errno not in (errno.EACCES, errno.EAGAIN, errno.EDEADLK):
                        raise
                    remaining = deadline - time.monotonic()
                    if remaining <= 0.0:
                        raise TimeoutError(
                            f"Timed out after {eff_timeout:g}s waiting for state lock {lock_path}"
                        ) from exc
                    time.sleep(min(delay, remaining))
                    delay = min(delay * 1.5, _LOCK_MAX_BACKOFF_SEC)

            slot.depth = 1
            try:
                yield
            finally:
                slot.depth = 0
                try:
                    release()
                except OSError:
                    log.debug("Could not unlock state lock %s before closing", lock_path, exc_info=True)
    finally:
        slot.rlock.release()


def _json_safe(value: Any) -> Any:
    """Replace non-finite floats (NaN, Infinity) with None so output is strict JSON."""
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    if isinstance(value, dict):
        return {k: _json_safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(v) for v in value]
    return value


def _replace_with_retry(src: str | os.PathLike[str], dst: str | os.PathLike[str]) -> None:
    """``os.replace`` with retries for transient Windows sharing locks (5 attempts, 20ms backoff)."""
    for attempt in range(_REPLACE_ATTEMPTS):
        try:
            os.replace(src, dst)
            return
        except PermissionError:
            if attempt + 1 >= _REPLACE_ATTEMPTS:
                raise
            delay = _REPLACE_BACKOFF_SEC * (attempt + 1)
            log.debug("os.replace(%s) hit PermissionError (attempt %d/%d); retrying in %.3fs",
                      dst, attempt + 1, _REPLACE_ATTEMPTS, delay)
            time.sleep(delay)


def atomic_write_text(target: Path, text: str) -> None:
    """Write ``text`` atomically via a same-directory temp file, fsync, and retried ``os.replace``."""
    target.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=f".{target.name}.", suffix=".tmp", dir=str(target.parent))
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as fh:
            fh.write(text)
            fh.flush()
            os.fsync(fh.fileno())
        _replace_with_retry(tmp_name, target)
    except BaseException:
        try:
            os.unlink(tmp_name)
        except OSError:
            pass
        raise


def quarantine_file(
    path: Path,
    reason: str = "corrupt",
    *,
    expected_bytes: bytes | None = None,
) -> Path | None:
    """Move an unreadable/corrupt file aside to ``<name>.corrupt-<ns>``; never raises.

    When ``expected_bytes`` is provided, re-reads ``path`` right before moving and
    skips quarantine if another writer already replaced the file with different bytes.
    """
    if expected_bytes is not None:
        try:
            if path.read_bytes() != expected_bytes:
                log.debug("Skipping quarantine of %s: file bytes changed before rename", path)
                return None
        except FileNotFoundError:
            return None
        except OSError as exc:
            log.warning("State file %s could not be re-read before quarantine (%s); leaving intact", path, exc)
            return None
    aside = path.with_name(f"{path.name}.corrupt-{time.time_ns()}")
    try:
        _replace_with_retry(path, aside)
    except OSError as exc:
        log.warning("State file %s is unreadable (%s) and could not be quarantined: %s", path, reason, exc)
        return None
    log.warning("State file %s is unreadable (%s); quarantined to %s", path, reason, aside)
    return aside


def _validate_record_bytes(
    raw: bytes,
    *,
    eff_max_age: float | None,
) -> tuple[str, dict[str, Any] | None, str | None]:
    """Validate raw state-file bytes without mutating disk.

    Returns ``('ok', record, None)``, ``('expired', None, None)``, or ``('corrupt', None, reason)``.
    """
    try:
        text = raw.decode("utf-8")
        record = json.loads(text)
    except (UnicodeDecodeError, ValueError) as exc:
        return "corrupt", None, f"invalid JSON: {exc}"

    if not isinstance(record, dict) or not isinstance(record.get("data"), dict):
        return "corrupt", None, "invalid state record envelope"

    gen_raw = record.get("generation")
    if gen_raw is None:
        record = {**record, "generation": 0}
    elif isinstance(gen_raw, bool) or not isinstance(gen_raw, int) or gen_raw < 0:
        return "corrupt", None, "invalid generation counter"

    saved_at = record.get("saved_at")
    if saved_at is not None and (
        isinstance(saved_at, bool) or not isinstance(saved_at, (int, float)) or not math.isfinite(saved_at)
    ):
        return "corrupt", None, "invalid saved_at timestamp"

    if eff_max_age is not None:
        if saved_at is None:
            return "corrupt", None, "missing saved_at timestamp"
        if time.time() - float(saved_at) > eff_max_age:
            return "expired", None, None

    return "ok", record, None


def _load_state_record_status(
    namespace: str,
    *,
    base_dir: Path | None = None,
    max_age_sec: float | None = None,
) -> tuple[str, dict[str, Any] | None]:
    """Load the state record along with a status: ``'ok' | 'missing' | 'corrupt' | 'io_error'``."""
    path = state_path(namespace, base_dir=base_dir)
    eff_max_age = _validate_max_age(max_age_sec)
    if not is_persistence_enabled():
        return "missing", None
    try:
        raw = path.read_bytes()
    except FileNotFoundError:
        return "missing", None
    except OSError as exc:
        log.warning("State file %s could not be read (%s); ignoring without overwriting", path, exc)
        return "io_error", None

    vstatus, record, reason = _validate_record_bytes(raw, eff_max_age=eff_max_age)
    if vstatus == "ok":
        return "ok", record
    if vstatus == "expired":
        return "missing", None

    # Acquire the writer lock and re-read before quarantining so we never move aside
    # a healthy state file freshly replaced by a concurrent peer writer.
    try:
        with state_lock(namespace, base_dir=base_dir):
            try:
                current_raw = path.read_bytes()
            except FileNotFoundError:
                return "missing", None
            except OSError as exc:
                log.warning("State file %s could not be re-read under lock (%s); leaving intact", path, exc)
                return "io_error", None
            cur_status, cur_record, cur_reason = _validate_record_bytes(current_raw, eff_max_age=eff_max_age)
            if cur_status == "ok":
                return "ok", cur_record
            if cur_status == "expired":
                return "missing", None
            quarantine_file(path, cur_reason or reason or "corrupt", expected_bytes=current_raw)
            return "corrupt", None
    except OSError as exc:
        log.warning("Could not acquire state lock for %s to verify corruption (%s); leaving intact", path, exc)
        return "io_error", None


def load_state_status(
    namespace: str,
    *,
    base_dir: Path | None = None,
    state_dir: Path | None = None,
    max_age_sec: float | None = None,
    default: Any = None,
) -> tuple[str, Any]:
    """Load persisted payload for ``namespace`` with explicit read status.

    Returns ``(status, data)`` where ``status`` is one of:
    * ``"ok"`` — valid payload dict loaded into ``data``
    * ``"missing"`` — file absent, expired, or persistence disabled (``data`` is ``default``)
    * ``"corrupt"`` — invalid UTF-8/JSON/envelope was quarantined aside (``data`` is ``default``)
    * ``"io_error"`` — transient OS read error (e.g. sharing lock); callers must NOT overwrite
      the on-disk state file until a subsequent read succeeds (``data`` is ``default``)
    """
    if base_dir is not None and state_dir is not None and Path(base_dir) != Path(state_dir):
        raise ValueError("Pass either base_dir or state_dir, not conflicting values")
    eff_dir = base_dir if base_dir is not None else state_dir
    status, record = _load_state_record_status(namespace, base_dir=eff_dir, max_age_sec=max_age_sec)
    if status == "ok" and record is not None:
        return "ok", record["data"]
    return status, default


def load_state_record(
    namespace: str,
    *,
    base_dir: Path | None = None,
    max_age_sec: float | None = None,
) -> dict[str, Any] | None:
    """Load the full envelope ``{"schema_version", "generation", "saved_at", "data"}`` for ``namespace``, or None.

    * Validates ``namespace`` (raises ``ValueError`` if invalid).
    * Returns ``None`` when persistence is disabled or the file does not exist.
    * Quarantines corrupt JSON or invalid envelopes to ``<namespace>.json.corrupt-<ns>``.
    * Returns ``None`` (without quarantining) if ``max_age_sec`` is set and the record expired.
    """
    status, record = _load_state_record_status(namespace, base_dir=base_dir, max_age_sec=max_age_sec)
    return record if status == "ok" else None


def load_state(
    namespace: str,
    *,
    base_dir: Path | None = None,
    max_age_sec: float | None = None,
) -> dict[str, Any] | None:
    """Load the persisted payload dict for ``namespace``, or None when absent/expired/corrupt."""
    record = load_state_record(namespace, base_dir=base_dir, max_age_sec=max_age_sec)
    if record is None:
        return None
    return record["data"]


def _peek_generation(path: Path) -> int:
    """Best-effort read of the current ``generation`` counter from ``path`` (0 if absent/legacy)."""
    try:
        raw = path.read_bytes()
        record = json.loads(raw.decode("utf-8"))
    except (OSError, UnicodeDecodeError, ValueError):
        return 0
    if not isinstance(record, dict):
        return 0
    gen = record.get("generation")
    if isinstance(gen, int) and not isinstance(gen, bool) and gen >= 0:
        return gen
    return 0


def save_state(
    namespace: str,
    payload: dict[str, Any],
    *,
    base_dir: Path | None = None,
    schema_version: int = 1,
    generation: int | None = None,
    timeout: float = 5.0,
) -> Path | None:
    """Atomically persist ``payload`` under ``namespace`` while holding :func:`state_lock`.

    Returns the written ``Path``, or ``None`` when persistence is disabled or an I/O
    error prevented saving (warnings are logged; callers are never crashed).
    """
    path = state_path(namespace, base_dir=base_dir)
    if not isinstance(payload, dict):
        raise ValueError("State payload must be a dict")
    if isinstance(schema_version, bool) or not isinstance(schema_version, int) or schema_version < 1:
        raise ValueError("schema_version must be an integer >= 1")
    if generation is not None and (isinstance(generation, bool) or not isinstance(generation, int) or generation < 0):
        raise ValueError("generation must be a non-negative integer")
    eff_timeout = _validate_timeout(timeout)
    if not is_persistence_enabled():
        return None

    try:
        with state_lock(namespace, base_dir=base_dir, timeout=eff_timeout):
            eff_gen = (_peek_generation(path) + 1) if generation is None else generation
            envelope = {
                "schema_version": schema_version,
                "generation": eff_gen,
                "saved_at": time.time(),
                "data": _json_safe(payload),
            }
            body = json.dumps(envelope, indent=2, ensure_ascii=False, allow_nan=False) + "\n"
            atomic_write_text(path, body)
    except (OSError, TypeError, ValueError) as exc:
        log.warning("Could not persist state namespace %r to %s: %s", namespace, path, exc)
        return None
    return path


def update_state(
    namespace: str,
    updater: Callable[[dict[str, Any] | None], dict[str, Any] | None],
    *,
    base_dir: Path | None = None,
    schema_version: int = 1,
    max_age_sec: float | None = None,
    timeout: float = 5.0,
) -> dict[str, Any] | None:
    """Atomically read-modify-write ``namespace`` under :func:`state_lock`.

    Returns ``None`` without touching disk when persistence is disabled, when the
    existing file hits a transient ``io_error`` (preventing blind overwrites), when
    lock acquisition or persistence raises an ``OSError`` (including ``TimeoutError``,
    ``PermissionError``, or read-only filesystem errors), or when ``updater`` returns
    ``None``. Otherwise writes the updated dict with a monotonically incremented
    ``generation`` counter and returns it.
    """
    path = state_path(namespace, base_dir=base_dir)
    if not callable(updater):
        raise ValueError("updater must be callable")
    if isinstance(schema_version, bool) or not isinstance(schema_version, int) or schema_version < 1:
        raise ValueError("schema_version must be an integer >= 1")
    eff_max_age = _validate_max_age(max_age_sec)
    eff_timeout = _validate_timeout(timeout)
    if not is_persistence_enabled():
        return None

    try:
        with state_lock(namespace, base_dir=base_dir, timeout=eff_timeout):
            status, record = _load_state_record_status(namespace, base_dir=base_dir, max_age_sec=eff_max_age)
            if status == "io_error":
                log.warning(
                    "Could not read state namespace %r at %s for update; skipping write without overwriting",
                    namespace,
                    path,
                )
                return None
            current_data = record["data"] if (status == "ok" and record is not None) else None
            raw_gen = record.get("generation", 0) if (status == "ok" and record is not None) else 0
            prev_gen = raw_gen if (isinstance(raw_gen, int) and not isinstance(raw_gen, bool) and raw_gen >= 0) else 0

            new_data = updater(current_data)
            if new_data is None:
                return None
            if not isinstance(new_data, dict):
                raise ValueError("State updater must return a dict or None")

            envelope = {
                "schema_version": schema_version,
                "generation": prev_gen + 1,
                "saved_at": time.time(),
                "data": _json_safe(new_data),
            }
            try:
                body = json.dumps(envelope, indent=2, ensure_ascii=False, allow_nan=False) + "\n"
                atomic_write_text(path, body)
            except (OSError, TypeError, ValueError) as exc:
                log.warning("Could not persist state namespace %r to %s: %s", namespace, path, exc)
                return None
            return new_data
    except OSError as exc:
        log.warning("Could not persist state namespace %r to %s: %s", namespace, path, exc)
        return None


def clear_state(namespace: str, *, base_dir: Path | None = None) -> bool:
    """Remove ``<dir>/<namespace>.json`` if present. Returns True if a file was removed."""
    path = state_path(namespace, base_dir=base_dir)
    if not is_persistence_enabled():
        return False
    if not path.parent.exists() or not os.path.lexists(path):
        return False
    try:
        with state_lock(namespace, base_dir=base_dir):
            path.unlink()
            return True
    except FileNotFoundError:
        return False
    except OSError as exc:
        log.warning("Could not remove state file %s: %s", path, exc)
        return False


__all__ = [
    "PERSIST_STATE_ENV",
    "STATE_DIR_ENV",
    "atomic_write_text",
    "clear_state",
    "env_requests_persistence",
    "is_persistence_enabled",
    "load_state",
    "load_state_record",
    "load_state_status",
    "quarantine_file",
    "save_state",
    "state_dir",
    "state_lock",
    "state_path",
    "update_state",
]
