"""Durable local JSON state store for fLMCP runtime managers.

Stores versioned JSON documents under ``~/.flmcp/state/<namespace>.json`` (or
``FLMCP_STATE_DIR``). Writes use temp-file + fsync + ``os.replace`` with
Windows ``PermissionError`` retries; corrupt files are quarantined aside to
``<namespace>.json.corrupt-<ns>`` so a damaged write never crashes startup.

Pure standard library. Python 3.10+ compatible. Never prints to stdout.
"""

from __future__ import annotations

import json
import logging
import math
import os
import re
import tempfile
import time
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


def quarantine_file(path: Path, reason: str = "corrupt") -> Path | None:
    """Move an unreadable/corrupt file aside to ``<name>.corrupt-<ns>``; never raises."""
    aside = path.with_name(f"{path.name}.corrupt-{time.time_ns()}")
    try:
        _replace_with_retry(path, aside)
    except OSError as exc:
        log.warning("State file %s is unreadable (%s) and could not be quarantined: %s", path, reason, exc)
        return None
    log.warning("State file %s is unreadable (%s); quarantined to %s", path, reason, aside)
    return aside


def _load_state_record_status(
    namespace: str,
    *,
    base_dir: Path | None = None,
    max_age_sec: float | None = None,
) -> tuple[str, dict[str, Any] | None]:
    """Load the state record along with a status: ``'ok' | 'missing' | 'corrupt' | 'io_error'``."""
    path = state_path(namespace, base_dir=base_dir)
    if max_age_sec is not None:
        if (isinstance(max_age_sec, bool) or not isinstance(max_age_sec, (int, float))
                or not math.isfinite(max_age_sec) or float(max_age_sec) < 0.0):
            raise ValueError("max_age_sec must be a non-negative finite number")
    if not is_persistence_enabled():
        return "missing", None
    try:
        raw = path.read_bytes()
    except FileNotFoundError:
        return "missing", None
    except OSError as exc:
        log.warning("State file %s could not be read (%s); ignoring without overwriting", path, exc)
        return "io_error", None

    try:
        text = raw.decode("utf-8")
        record = json.loads(text)
    except (UnicodeDecodeError, ValueError) as exc:
        quarantine_file(path, f"invalid JSON: {exc}")
        return "corrupt", None

    if not isinstance(record, dict) or not isinstance(record.get("data"), dict):
        quarantine_file(path, "invalid state record envelope")
        return "corrupt", None

    saved_at = record.get("saved_at")
    if saved_at is not None and (
        isinstance(saved_at, bool) or not isinstance(saved_at, (int, float)) or not math.isfinite(saved_at)
    ):
        quarantine_file(path, "invalid saved_at timestamp")
        return "corrupt", None

    if max_age_sec is not None:
        if saved_at is None:
            quarantine_file(path, "missing saved_at timestamp")
            return "corrupt", None
        if time.time() - float(saved_at) > float(max_age_sec):
            return "missing", None

    return "ok", record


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
    """Load the full envelope ``{"schema_version", "saved_at", "data"}`` for ``namespace``, or None.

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


def save_state(
    namespace: str,
    payload: dict[str, Any],
    *,
    base_dir: Path | None = None,
    schema_version: int = 1,
) -> Path | None:
    """Atomically persist ``payload`` under ``namespace``.

    Returns the written ``Path``, or ``None`` when persistence is disabled or an I/O
    error prevented saving (warnings are logged; callers are never crashed).
    """
    path = state_path(namespace, base_dir=base_dir)
    if not isinstance(payload, dict):
        raise ValueError("State payload must be a dict")
    if isinstance(schema_version, bool) or not isinstance(schema_version, int) or schema_version < 1:
        raise ValueError("schema_version must be an integer >= 1")
    if not is_persistence_enabled():
        return None

    envelope = {
        "schema_version": schema_version,
        "saved_at": time.time(),
        "data": _json_safe(payload),
    }
    try:
        body = json.dumps(envelope, indent=2, ensure_ascii=False, allow_nan=False) + "\n"
        atomic_write_text(path, body)
    except (OSError, TypeError, ValueError) as exc:
        log.warning("Could not persist state namespace %r to %s: %s", namespace, path, exc)
        return None
    return path


def clear_state(namespace: str, *, base_dir: Path | None = None) -> bool:
    """Remove ``<dir>/<namespace>.json`` if present. Returns True if a file was removed."""
    path = state_path(namespace, base_dir=base_dir)
    try:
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
    "state_path",
]
