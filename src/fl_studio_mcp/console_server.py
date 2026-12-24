"""Standalone loopback HTTP server for the fLMCP Session Console 4.0.

Serves the interactive Session Console (A/B audio audition, Takes Keep/Discard,
Musical Diff, Background Jobs strip, Live <-> Offline Sync Banner, Action Journal)
to any local browser so terminal/CLI MCP hosts without MCP Apps iframe support
(Codex CLI, Cursor, Claude Code, etc.) get the full interactive UI.

Security model (strict by default):
- Binds strictly to IPv4 loopback ``127.0.0.1`` (non-loopback hosts raise ``ValueError``).
- Generates a per-server cryptographic session token (``secrets.token_urlsafe(24)``).
- Validates ``Host`` (DNS-rebinding defense) on every request and ``Origin`` (CSRF
  defense) whenever present.
- Requires ``X-FLMCP-Token`` (validated via ``hmac.compare_digest``) on ``/api/state``
  and ``POST /api/action``.
- Caps ``POST /api/action`` request bodies at 1 MiB (HTTP 413).
- Restricts ``POST /api/action`` to a strict allowlist of Session Console tools
  (never arbitrary shell, raw bridge, or FLP build calls).

Pure standard library at import time (Python 3.10+). ``ConsoleServer`` never
prints to stdout.
"""

from __future__ import annotations

import copy
import hmac
import http.server
import json
import logging
import math
import os
import queue
import re
import secrets
import select
import socket
import socketserver
import sys
import tempfile
import threading
import time
import urllib.parse
import webbrowser
from collections.abc import Callable
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Literal

from . import path_guard, session_console

log = logging.getLogger(__name__)

DEFAULT_HOST = "127.0.0.1"
DEFAULT_POLL_MS = 2500
SSE_EVENTS_PATH = "/api/events"
SSE_TOKEN_COOKIE = "flmcp_console_token"
MAX_SSE_SUBSCRIBERS = 16
SSE_HEARTBEAT_SEC = 15.0
SSE_EOF_POLL_SEC = 0.5
_DEFAULT_SSE_WATCH_POLL_SEC = 0.5
SSE_WATCH_POLL_SEC = _DEFAULT_SSE_WATCH_POLL_SEC
SSE_WATCH_PLAYING_POLL_SEC = 0.2
SSE_WATCH_IDLE_POLL_SEC = 1.0
MAX_BODY_BYTES = 1_048_576  # 1 MiB
MAX_FLP_FILE_BYTES = 256 * 1024 * 1024  # 256 MiB
_DRAIN_CAP_BYTES = 4 * MAX_BODY_BYTES
_DRAIN_DEADLINE_SEC = 1.0
_HANDLER_TIMEOUT_SEC = 10.0
_LIVE_BRIDGE_PROBE_TIMEOUT_SEC = 0.4
_MAX_ROLLBACK_STEPS = 10
_MAX_LOCK_GROUPS = 32
TOKEN_HEADER = "X-FLMCP-Token"

_FL_ROLLBACK_ALLOWED_KEYS: frozenset[str] = frozenset({
    "steps",
    "dry_run",
    "allow_fl_undo",
    "allow_global_undo",
    "allow_prior_session",
    "skip_blocked",
    "entry_id",
})
_JOURNALED_DIRECT_TOOLS: frozenset[str] = frozenset({
    "plugin_patch_morph",
    "project_version_rollback",
    "fl_take_keep",
    "fl_take_discard",
    "mixer_mute",
    "mixer_solo",
    "mixer_set_volume_db",
})
_LIVE_PROBE_LOCK = threading.Lock()
_LIVE_PROBE_IN_FLIGHT = False

_FLP_FP_CACHE_LOCK = threading.Lock()
_FLP_FP_CACHE: dict[str, tuple[int, int, dict[str, Any]]] = {}
_FLP_FP_CACHE_MAX = 64
_FINGERPRINT_SPLIT = "\x1f"


def _cached_file_fingerprint(flp_path: str | Path) -> dict[str, Any]:
    """Return ``project_sync.file_fingerprint(flp_path)`` cached by ``(mtime_ns, size)``.

    Avoids re-hashing multi-megabyte `.flp` files on repeated state reads while
    immediately re-hashing whenever file size or modification timestamp changes.
    """
    from . import project_sync

    path = project_sync._guard_project_path(flp_path)
    key = _normalize_path_key(path)
    try:
        st = path.stat()
        if not path.is_file():
            with _FLP_FP_CACHE_LOCK:
                _FLP_FP_CACHE.pop(key, None)
            return {
                "exists": False,
                "path": str(path),
                "sha256": None,
                "size": None,
                "mtime_ns": None,
            }
        mtime_ns = int(st.st_mtime_ns)
        size = int(st.st_size)
    except OSError:
        with _FLP_FP_CACHE_LOCK:
            _FLP_FP_CACHE.pop(key, None)
        return {
            "exists": False,
            "path": str(path),
            "sha256": None,
            "size": None,
            "mtime_ns": None,
        }

    with _FLP_FP_CACHE_LOCK:
        cached = _FLP_FP_CACHE.get(key)
        if cached is not None and cached[0] == mtime_ns and cached[1] == size:
            return dict(cached[2])

    fp = project_sync.file_fingerprint(path)
    if fp.get("exists"):
        c_mtime = fp.get("mtime_ns")
        c_size = fp.get("size")
        if isinstance(c_mtime, int) and isinstance(c_size, int):
            with _FLP_FP_CACHE_LOCK:
                if len(_FLP_FP_CACHE) >= _FLP_FP_CACHE_MAX and key not in _FLP_FP_CACHE:
                    _FLP_FP_CACHE.pop(next(iter(_FLP_FP_CACHE)), None)
                _FLP_FP_CACHE[key] = (c_mtime, c_size, dict(fp))
    else:
        with _FLP_FP_CACHE_LOCK:
            _FLP_FP_CACHE.pop(key, None)
    return fp


def _invalidate_flp_fingerprint_cache(flp_path: str | Path | None = None) -> None:
    """Drop cached `.flp` SHA-256 fingerprint(s) after a mutating console action."""
    with _FLP_FP_CACHE_LOCK:
        if flp_path is None:
            _FLP_FP_CACHE.clear()
        else:
            _FLP_FP_CACHE.pop(_normalize_path_key(flp_path), None)


class _ReusableBridgeProber:
    """Single reusable daemon thread for bounded-timeout live FL bridge metadata probes.

    Eliminates 5-threads/sec spawning during 5 Hz playback monitoring.
    """

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._wake = threading.Event()
        self._done = threading.Event()
        self._thread: threading.Thread | None = None
        self._client: Any = None
        self._result: dict[str, Any] | None = None
        self._busy = False

    def _ensure_worker_locked(self) -> None:
        if self._thread is not None and self._thread.is_alive():
            return
        self._thread = threading.Thread(
            target=self._worker_loop,
            name="flmcp-console-bridge-probe",
            daemon=True,
        )
        self._thread.start()

    def _worker_loop(self) -> None:
        global _LIVE_PROBE_IN_FLIGHT
        while True:
            self._wake.wait()
            self._wake.clear()
            with self._lock:
                client = self._client
            reply: dict[str, Any] | None = None
            if client is not None:
                try:
                    raw = client.call("project.metadata")
                    if isinstance(raw, dict):
                        reply = raw
                except Exception:  # noqa: BLE001
                    log.debug("console state: bounded project.metadata failed", exc_info=True)
            with self._lock:
                self._result = reply
                self._client = None
                self._busy = False
            with _LIVE_PROBE_LOCK:
                _LIVE_PROBE_IN_FLIGHT = False
            self._done.set()

    def probe(self, client: Any, timeout: float) -> dict[str, Any] | None:
        global _LIVE_PROBE_IN_FLIGHT
        with self._lock:
            if self._busy:
                return None
            self._busy = True
            self._client = client
            self._result = None
            self._done.clear()
            self._ensure_worker_locked()
        with _LIVE_PROBE_LOCK:
            _LIVE_PROBE_IN_FLIGHT = True
        self._wake.set()
        if not self._done.wait(max(0.05, float(timeout))):
            return None
        with self._lock:
            return self._result


_BRIDGE_PROBER = _ReusableBridgeProber()


def _tokens_equal(supplied: str, expected: str) -> bool:
    """Constant-time token comparison that tolerates non-ASCII input (str operands would raise)."""
    return hmac.compare_digest(
        supplied.encode("utf-8", "surrogatepass"),
        expected.encode("utf-8", "surrogatepass"),
    )


_TOKEN_LOG_RE = re.compile(r"(?i)token=[^&\s\"']+")
_CTRL_LOG_RE = re.compile(r"[\x00-\x1f\x7f]+")

_ALLOWED_BIND_HOSTS: frozenset[str] = frozenset({"127.0.0.1", "localhost"})
_ALLOWED_FETCH_SITES: frozenset[str] = frozenset({"none", "same-origin"})
_ALLOWED_SYNC_HANDOFF_MODES: frozenset[str] = frozenset({"status", "reload_after_edit", "mark_reloaded"})
_PROJECT_SCOPED_TOOLS: frozenset[str] = frozenset({
    "project_sync_status",
    "project_sync_handoff",
    "project_version_diff",
    "project_version_rollback",
})
_PROJECT_REQUIRED_TOOLS: frozenset[str] = frozenset({
    "project_version_diff",
    "project_version_rollback",
})
_PROJECT_WRITE_TOOLS: frozenset[str] = frozenset({
    "project_version_rollback",
})
_PATH_ALIAS_KEYS: tuple[str, ...] = ("project_path", "flp_path", "path", "source_path")

_ALLOWED_KEYS_BY_TOOL: dict[str, frozenset[str]] = {
    "transport_play": frozenset(),
    "transport_stop": frozenset(),
    "project_save": frozenset(),
    "mixer_mute": frozenset({"track", "muted"}),
    "mixer_solo": frozenset({"track", "solo"}),
    "mixer_set_volume_db": frozenset({"track", "db"}),
    "fl_setup": frozenset({"action", "test_audio_loopback"}),
    "project_sync_status": frozenset(_PATH_ALIAS_KEYS),
    "project_sync_handoff": frozenset({"mode", "allow_restart", *_PATH_ALIAS_KEYS}),
    "project_version_diff": frozenset({"version_a", "version_b", *_PATH_ALIAS_KEYS}),
    "project_version_rollback": frozenset({"version_id", "reopen", *_PATH_ALIAS_KEYS}),
    "plugin_patch_morph": frozenset({
        "action",
        "snapshot_a",
        "snapshot_b",
        "t",
        "alpha",
        "index",
        "slot",
        "location",
        "lock_groups",
        "dry_run",
    }),
    "fl_take_keep": frozenset({"take_id", "discard_others", "flp_path"}),
    "fl_take_discard": frozenset({"take_id"}),
    "fl_take_list": frozenset({"batch_id", "include_resolved"}),
    "fl_job_cancel": frozenset({"job_id"}),
    "fl_job_list": frozenset({"include_finished", "limit"}),
    "fl_history": frozenset({"limit", "include_failed", "include_rolled_back", "tool_prefix"}),
    "fl_rollback": _FL_ROLLBACK_ALLOWED_KEYS,
}

# Strict allowlist of Session Console actions dispatchable through POST /api/action.
ALLOWED_FLAT_TOOLS: frozenset[str] = frozenset({
    "transport_play",
    "transport_stop",
    "project_save",
    "mixer_mute",
    "mixer_solo",
    "mixer_set_volume_db",
    "fl_setup",
    "project_sync_status",
    "project_sync_handoff",
    "project_version_diff",
    "project_version_rollback",
    "plugin_patch_morph",
    "fl_take_keep",
    "fl_take_discard",
    "fl_take_list",
    "fl_job_cancel",
    "fl_job_list",
    "fl_history",
    "fl_rollback",
})

ALLOWED_COMPACT_ACTIONS: dict[str, frozenset[str]] = {
    "fl_transport": frozenset({
        "play",
        "stop",
    }),
    "fl_mixer": frozenset({
        "mute",
        "solo",
        "set_volume_db",
    }),
    "fl_flp": frozenset({
        "sync_status",
        "sync_handoff",
        "version_diff",
        "version_rollback",
    }),
    "fl_plugins": frozenset({
        "patch_morph",
    }),
    "fl_project": frozenset({
        "save",
        "setup",
        "history",
        "rollback",
        "take_keep",
        "take_discard",
        "take_list",
        "job_cancel",
        "job_list",
    }),
}

_COMPACT_TO_FLAT: dict[tuple[str, str], str] = {
    ("fl_transport", "play"): "transport_play",
    ("fl_transport", "stop"): "transport_stop",
    ("fl_mixer", "mute"): "mixer_mute",
    ("fl_mixer", "solo"): "mixer_solo",
    ("fl_mixer", "set_volume_db"): "mixer_set_volume_db",
    ("fl_flp", "sync_status"): "project_sync_status",
    ("fl_flp", "sync_handoff"): "project_sync_handoff",
    ("fl_flp", "version_diff"): "project_version_diff",
    ("fl_flp", "version_rollback"): "project_version_rollback",
    ("fl_plugins", "patch_morph"): "plugin_patch_morph",
    ("fl_project", "save"): "project_save",
    ("fl_project", "setup"): "fl_setup",
    ("fl_project", "history"): "fl_history",
    ("fl_project", "rollback"): "fl_rollback",
    ("fl_project", "take_keep"): "fl_take_keep",
    ("fl_project", "take_discard"): "fl_take_discard",
    ("fl_project", "take_list"): "fl_take_list",
    ("fl_project", "job_cancel"): "fl_job_cancel",
    ("fl_project", "job_list"): "fl_job_list",
}

_SECURITY_HEADERS: tuple[tuple[str, str], ...] = (
    ("X-Content-Type-Options", "nosniff"),
    ("X-Frame-Options", "DENY"),
    ("Referrer-Policy", "no-referrer"),
    ("Cache-Control", "no-store"),
)


def _validate_bind_host(host: str) -> str:
    """Validate that ``host`` is strictly loopback; always bind to ``127.0.0.1``."""
    if not isinstance(host, str):
        raise ValueError(f"ConsoleServer host must be a string, got {type(host).__name__}")
    cleaned = host.strip().casefold()
    if cleaned not in _ALLOWED_BIND_HOSTS:
        raise ValueError(
            f"ConsoleServer only binds to loopback 127.0.0.1; refusing non-loopback host {host!r}"
        )
    return DEFAULT_HOST


def _validate_port(port: int) -> int:
    if isinstance(port, bool) or not isinstance(port, int) or not (0 <= port <= 65535):
        raise ValueError(f"port must be an integer 0..65535, got {port!r}")
    return port


def _console_allowed_roots(pinned_project_path: str | Path | None = None) -> tuple[str, ...]:
    """Return normalized trusted server-side root directories for HTTP console project paths.

    Honors ``FLMCP_ALLOWED_DIRS`` strictly when set; otherwise allows the pinned
    ``--project`` parent directory, directories of projects already tracked in
    ``project_sync`` state, FL Studio's user data / factory Projects directories,
    and the OS temporary directory.
    """
    candidates: list[Path] = []
    explicit_roots = path_guard.allowed_roots()
    if explicit_roots:
        candidates.extend(explicit_roots)
    else:
        if pinned_project_path is not None and str(pinned_project_path).strip():
            try:
                candidates.append(Path(pinned_project_path).expanduser().resolve(strict=False).parent)
            except (OSError, ValueError):
                pass
        try:
            from . import paths as fl_paths

            candidates.append(fl_paths.user_data_dir())
            install = fl_paths.fl_install_dir()
            if install is not None:
                candidates.append(install / "Data" / "Projects")
        except Exception:  # noqa: BLE001
            log.debug("console_http: could not inspect FL Studio roots", exc_info=True)
        try:
            from . import project_sync, state_store

            if state_store.env_requests_persistence():
                disk = state_store.load_state(project_sync.SYNC_STATE_NAMESPACE)
                if isinstance(disk, dict):
                    for rec in disk.get("projects") or []:
                        if isinstance(rec, dict) and isinstance(rec.get("project_path"), str) and rec["project_path"]:
                            candidates.append(Path(rec["project_path"]).parent)
            existing = project_sync._default
            if existing is not None:
                with existing._lock:
                    for rec in existing._projects.values():
                        pp = rec.get("project_path")
                        if isinstance(pp, str) and pp:
                            candidates.append(Path(pp).parent)
        except Exception:  # noqa: BLE001
            log.debug("console_http: could not inspect project_sync roots", exc_info=True)
        candidates.append(Path(tempfile.gettempdir()))

    out: list[str] = []
    seen: set[str] = set()
    for root in candidates:
        variants: list[str] = [os.path.abspath(str(root)), os.path.realpath(str(root))]
        try:
            variants.append(str(root.expanduser().resolve(strict=False)))
        except (OSError, ValueError):
            pass
        for variant in variants:
            norm = os.path.normpath(variant)
            if not explicit_roots and norm == os.path.dirname(norm):
                continue
            key = os.path.normcase(norm)
            if key not in seen:
                seen.add(key)
                out.append(norm)
    return tuple(out)


def _match_confined_root(candidate: str, roots: tuple[str, ...]) -> str | None:
    """Return a normalized path confined inside one of ``roots``, or ``None``.

    Enforces ``os.path.normpath`` + ``startswith(prefix)`` directly on every
    return path before any filesystem operation.
    """
    norm = os.path.normpath(candidate)
    for root in roots:
        base = os.path.normpath(os.path.abspath(root))
        prefix = base if base.endswith(os.sep) else base + os.sep
        if norm.startswith(prefix):
            return norm
        if os.name == "nt":
            try:
                rel = os.path.relpath(norm, base)
            except ValueError:
                continue
            rebuilt = os.path.normpath(os.path.join(base, rel))
            if rebuilt.startswith(prefix):
                return rebuilt
    return None


def _confine_http_project_path(
    raw: str,
    *,
    pinned_project_path: str | Path | None = None,
    require_flp: bool = True,
    roots: tuple[str, ...] | None = None,
) -> str:
    """Validate and lexically confine an HTTP-supplied ``project_path`` to trusted roots."""
    if not isinstance(raw, str) or not raw or raw != raw.strip():
        raise ValueError("project_path must be a non-empty string without leading/trailing whitespace")
    if "\x00" in raw or any(ord(c) < 0x20 for c in raw):
        raise ValueError("project_path contains invalid control characters")
    if require_flp and not raw.lower().endswith(".flp"):
        raise ValueError("project_path must end with .flp")

    norm = os.path.normpath(os.path.abspath(os.path.expanduser(raw)))
    if pinned_project_path is not None and str(pinned_project_path).strip():
        pinned_norm = os.path.normpath(os.path.abspath(os.path.expanduser(str(pinned_project_path))))
        if os.path.normcase(norm) == os.path.normcase(pinned_norm):
            return pinned_norm

    allowed = _console_allowed_roots(pinned_project_path) if roots is None else roots
    confined = _match_confined_root(norm, allowed)
    if confined is None:
        raise ValueError(
            "project_path is outside allowed console project directories "
            "(pass --project, open the project in FL Studio, or set FLMCP_ALLOWED_DIRS)"
        )
    return confined


def _guard_http_project_path(
    raw: str | None,
    *,
    pinned_project_path: str | Path | None = None,
    require_flp: bool = True,
    mode: Literal["read", "write"] = "read",
    max_bytes: int | None = MAX_FLP_FILE_BYTES,
) -> str | None:
    """Confine and validate an HTTP-supplied project path (lexical + symlink + size)."""
    if raw is None or raw == "":
        return None
    roots = _console_allowed_roots(pinned_project_path)
    confined = _confine_http_project_path(
        raw,
        pinned_project_path=pinned_project_path,
        require_flp=require_flp,
        roots=roots,
    )
    guarded = path_guard.guard_path(confined, mode=mode, purpose="project", allow_missing=True)
    if require_flp and guarded.suffix.lower() != ".flp":
        raise ValueError("project_path must end with .flp")
    resolved_str = os.path.normpath(str(guarded))
    is_pinned = False
    if pinned_project_path is not None and str(pinned_project_path).strip():
        try:
            pinned_resolved = os.path.normpath(str(path_guard.guard_path(
                pinned_project_path, mode="read", purpose="project", allow_missing=True,
            )))
            is_pinned = os.path.normcase(resolved_str) == os.path.normcase(pinned_resolved)
        except ValueError:
            is_pinned = False
    if not is_pinned and _match_confined_root(resolved_str, roots) is None:
        raise ValueError("project_path resolves outside allowed console project directories")
    if max_bytes is not None:
        try:
            if guarded.is_file() and guarded.stat().st_size > max_bytes:
                raise ValueError(
                    f"project_path exceeds maximum supported size ({max_bytes // (1024 * 1024)} MiB)"
                )
        except OSError:
            pass
    return str(guarded)


def _guard_optional_project_path(
    raw: str | Path | None,
    *,
    require_flp: bool = False,
    mode: Literal["read", "write"] = "read",
    max_bytes: int | None = None,
) -> str | None:
    if raw is None:
        return None
    if isinstance(raw, str) and raw == "":
        return None
    guarded = path_guard.guard_path(raw, mode=mode, purpose="project", allow_missing=True)
    if require_flp and guarded.suffix.lower() != ".flp":
        raise ValueError("project_path must end with .flp")
    if max_bytes is not None:
        try:
            if guarded.is_file() and guarded.stat().st_size > max_bytes:
                raise ValueError(
                    f"project_path exceeds maximum supported size ({max_bytes // (1024 * 1024)} MiB)"
                )
        except OSError:
            pass
    return str(guarded)


def _guard_take_memory_sidecar(
    guarded_flp: str,
    *,
    pinned_project_path: str | Path | None = None,
) -> None:
    """Validate that the derived project-memory sidecar for ``guarded_flp`` is writable and confined."""
    from . import project_memory

    mem_path = project_memory.memory_path(guarded_flp)
    guarded_mem = path_guard.guard_path(
        mem_path,
        mode="write",
        purpose="project memory",
        allow_missing=True,
    )
    resolved_mem = os.path.normpath(str(guarded_mem))
    roots = _console_allowed_roots(pinned_project_path)
    same_parent = os.path.normcase(os.path.dirname(resolved_mem)) == os.path.normcase(
        os.path.dirname(os.path.normpath(guarded_flp))
    )
    if not same_parent and _match_confined_root(resolved_mem, roots) is None:
        raise ValueError("project memory sidecar resolves outside allowed console project directories")


def _is_nonempty_clean_str(val: Any) -> bool:
    return (
        isinstance(val, str)
        and bool(val.strip())
        and "\x00" not in val
        and not any(ord(c) < 0x20 for c in val)
    )


def _is_opt_clean_str(val: Any) -> bool:
    return val is None or (
        isinstance(val, str)
        and "\x00" not in val
        and not any(ord(c) < 0x20 for c in val)
    )


_SAFE_SNAPSHOT_ID_RE = re.compile(r"\A[A-Za-z0-9._-]{1,128}\Z")


def _is_opt_safe_snapshot_id(val: Any) -> bool:
    if val is None:
        return True
    if not isinstance(val, str):
        return False
    if val in (".", "..") or ".." in val or "/" in val or "\\" in val:
        return False
    return bool(_SAFE_SNAPSHOT_ID_RE.fullmatch(val))


def _is_strict_int(val: Any) -> bool:
    return isinstance(val, int) and not isinstance(val, bool)


def _safe_finite_float(val: Any) -> float | None:
    if isinstance(val, bool) or not isinstance(val, (int, float)):
        return None
    try:
        out = float(val)
    except (OverflowError, TypeError, ValueError):
        return None
    return out if math.isfinite(out) else None


def _normalize_path_key(path: str | Path) -> str:
    return os.path.normcase(os.path.normpath(str(path)))


def _canonicalize_action(name: str, arguments: dict[str, Any] | None) -> tuple[str, dict[str, Any]] | None:
    """Validate tool/router membership and return canonical ``(flat_name, flat_args)`` or None."""
    if not isinstance(name, str) or not name or name != name.strip():
        return None
    args = {} if arguments is None else arguments
    if not isinstance(args, dict):
        return None
    if name in ALLOWED_FLAT_TOOLS:
        return name, dict(args)
    allowed_actions = ALLOWED_COMPACT_ACTIONS.get(name)
    if allowed_actions is None:
        return None
    if not set(args).issubset({"action", "args"}):
        return None
    raw_action = args.get("action")
    if not isinstance(raw_action, str) or not raw_action or raw_action != raw_action.strip():
        return None
    if raw_action not in allowed_actions:
        return None
    inner_args = args.get("args")
    if inner_args is not None and not isinstance(inner_args, dict):
        return None
    flat_name = _COMPACT_TO_FLAT[(name, raw_action)]
    return flat_name, dict(inner_args) if isinstance(inner_args, dict) else {}


def _validate_and_sanitize_action(
    name: str,
    arguments: dict[str, Any] | None = None,
    *,
    pinned_project_path: str | Path | None = None,
) -> tuple[dict[str, Any], str | None] | None:
    """Validate ``(name, arguments)`` and return ``(sanitized_arguments, action_project_path)`` or None."""
    canonical = _canonicalize_action(name, arguments)
    if canonical is None:
        return None
    flat_name, flat_args = canonical

    allowed_keys = _ALLOWED_KEYS_BY_TOOL.get(flat_name)
    if allowed_keys is None or not set(flat_args).issubset(allowed_keys):
        return None

    if flat_name in ("transport_play", "transport_stop", "project_save"):
        if flat_args:
            return None

    if flat_name == "mixer_mute":
        if not _is_strict_int(flat_args.get("track")) or not (0 <= flat_args["track"] <= 500):
            return None
        if not isinstance(flat_args.get("muted"), bool):
            return None

    if flat_name == "mixer_solo":
        if not _is_strict_int(flat_args.get("track")) or not (0 <= flat_args["track"] <= 500):
            return None
        if not isinstance(flat_args.get("solo"), bool):
            return None

    if flat_name == "mixer_set_volume_db":
        if not _is_strict_int(flat_args.get("track")) or not (0 <= flat_args["track"] <= 500):
            return None
        db_f = _safe_finite_float(flat_args.get("db"))
        if db_f is None or not (-60.0 <= db_f <= 5.6):
            return None

    if flat_name == "fl_setup":
        raw_setup_action = flat_args.get("action")
        if not isinstance(raw_setup_action, str) or raw_setup_action != "self_test":
            return None
        if "test_audio_loopback" in flat_args and not isinstance(flat_args["test_audio_loopback"], bool):
            return None

    if flat_name == "project_sync_handoff":
        raw_mode = flat_args.get("mode", "status")
        if not isinstance(raw_mode, str) or raw_mode.strip().lower() not in _ALLOWED_SYNC_HANDOFF_MODES:
            return None
        if "allow_restart" in flat_args and flat_args["allow_restart"] is not False:
            return None

    if flat_name == "project_version_diff":
        if not _is_nonempty_clean_str(flat_args.get("version_a")):
            return None
        if not _is_nonempty_clean_str(flat_args.get("version_b")):
            return None

    if flat_name == "project_version_rollback":
        if not _is_nonempty_clean_str(flat_args.get("version_id")):
            return None
        # Never allow HTTP console requests to spawn/reopen FL Studio processes.
        if "reopen" in flat_args and flat_args["reopen"] is not False:
            return None

    if flat_name == "fl_rollback":
        if "entry_id" in flat_args and flat_args["entry_id"] is not None:
            return None
        raw_steps = flat_args.get("steps", 1)
        if not _is_strict_int(raw_steps):
            return None
        if not (1 <= raw_steps <= _MAX_ROLLBACK_STEPS):
            return None
        for bool_key in ("dry_run", "allow_fl_undo", "allow_global_undo", "allow_prior_session", "skip_blocked"):
            if bool_key in flat_args and not isinstance(flat_args[bool_key], bool):
                return None
        # Global FL Undo is only permitted as a single-step confirmed execution
        # (`steps == 1, dry_run is False, allow_global_undo is True`) from the two-click
        # armed FL Undo button; unconfirmed/dry-run or multi-step global undo is rejected.
        if flat_args.get("allow_global_undo") is True:
            if flat_args.get("dry_run") is not False or raw_steps != 1:
                return None

    if flat_name == "fl_history":
        if "limit" in flat_args:
            raw_lim = flat_args["limit"]
            if not _is_strict_int(raw_lim) or not (1 <= raw_lim <= 200):
                return None
        for bool_key in ("include_failed", "include_rolled_back"):
            if bool_key in flat_args and not isinstance(flat_args[bool_key], bool):
                return None
        if "tool_prefix" in flat_args and not _is_opt_clean_str(flat_args["tool_prefix"]):
            return None

    if flat_name == "fl_job_list":
        if "include_finished" in flat_args and not isinstance(flat_args["include_finished"], bool):
            return None
        if "limit" in flat_args:
            raw_lim = flat_args["limit"]
            if not _is_strict_int(raw_lim) or not (1 <= raw_lim <= 200):
                return None

    if flat_name == "fl_job_cancel":
        if not _is_nonempty_clean_str(flat_args.get("job_id")):
            return None

    if flat_name == "fl_take_list":
        if "batch_id" in flat_args and not _is_opt_clean_str(flat_args["batch_id"]):
            return None
        if "include_resolved" in flat_args and not isinstance(flat_args["include_resolved"], bool):
            return None

    if flat_name == "fl_take_discard":
        if not _is_nonempty_clean_str(flat_args.get("take_id")):
            return None

    if flat_name == "fl_take_keep":
        if not _is_nonempty_clean_str(flat_args.get("take_id")):
            return None
        if "discard_others" in flat_args and not isinstance(flat_args["discard_others"], bool):
            return None
        if "flp_path" in flat_args and flat_args["flp_path"] is not None:
            if not isinstance(flat_args["flp_path"], str):
                return None

    if flat_name == "plugin_patch_morph":
        raw_pm_action = flat_args.get("action")
        if not isinstance(raw_pm_action, str) or raw_pm_action != "morph":
            return None
        if "dry_run" in flat_args and not isinstance(flat_args["dry_run"], bool):
            return None
        for blend_key in ("t", "alpha"):
            if blend_key in flat_args:
                val_f = _safe_finite_float(flat_args[blend_key])
                if val_f is None or not (0.0 <= val_f <= 1.0):
                    return None
        if "location" in flat_args and flat_args["location"] not in ("channel", "mixer"):
            return None
        for int_key in ("index", "slot"):
            if int_key in flat_args and not _is_strict_int(flat_args[int_key]):
                return None
        for snap_key in ("snapshot_a", "snapshot_b"):
            if snap_key in flat_args and not _is_opt_safe_snapshot_id(flat_args[snap_key]):
                return None
        if "lock_groups" in flat_args and flat_args["lock_groups"] is not None:
            lg = flat_args["lock_groups"]
            if (
                not isinstance(lg, list)
                or len(lg) > _MAX_LOCK_GROUPS
                or not all(_is_nonempty_clean_str(item) for item in lg)
            ):
                return None

    pinned_key: str | None = None
    if pinned_project_path is not None and str(pinned_project_path) != "":
        try:
            pinned_guarded = _guard_optional_project_path(pinned_project_path, mode="read")
        except ValueError:
            return None
        if pinned_guarded is not None:
            pinned_key = _normalize_path_key(pinned_guarded)

    action_project_path: str | None = None
    sanitized_flat = dict(flat_args)

    if flat_name == "fl_take_keep" and "flp_path" in flat_args:
        raw_flp = flat_args["flp_path"]
        if raw_flp is not None and raw_flp != "":
            if not isinstance(raw_flp, str) or not raw_flp.strip():
                return None
            try:
                guarded_flp = _guard_http_project_path(
                    raw_flp,
                    pinned_project_path=pinned_project_path,
                    require_flp=True,
                    mode="write",
                    max_bytes=MAX_FLP_FILE_BYTES,
                )
            except ValueError:
                return None
            if guarded_flp is None:
                return None
            if pinned_key is not None and _normalize_path_key(guarded_flp) != pinned_key:
                return None
            try:
                _guard_take_memory_sidecar(guarded_flp, pinned_project_path=pinned_project_path)
            except ValueError:
                return None
            sanitized_flat["flp_path"] = guarded_flp
            action_project_path = guarded_flp

    if flat_name in _PROJECT_SCOPED_TOOLS:
        path_mode: Literal["read", "write"] = "write" if flat_name in _PROJECT_WRITE_TOOLS else "read"
        found_path = False
        for path_key in _PATH_ALIAS_KEYS:
            if path_key not in flat_args:
                continue
            raw_p = flat_args[path_key]
            if raw_p is None or (flat_name not in _PROJECT_REQUIRED_TOOLS and raw_p == ""):
                continue
            if not isinstance(raw_p, str) or not raw_p.strip():
                return None
            try:
                guarded = _guard_http_project_path(
                    raw_p,
                    pinned_project_path=pinned_project_path,
                    require_flp=True,
                    mode=path_mode,
                    max_bytes=MAX_FLP_FILE_BYTES,
                )
            except ValueError:
                return None
            if guarded is None:
                return None
            if pinned_key is not None and _normalize_path_key(guarded) != pinned_key:
                return None
            sanitized_flat[path_key] = guarded
            if action_project_path is None:
                action_project_path = guarded
            found_path = True

        if flat_name in _PROJECT_REQUIRED_TOOLS and not found_path:
            return None

    if name in ALLOWED_COMPACT_ACTIONS:
        raw_args = arguments if isinstance(arguments, dict) else {}
        sanitized_arguments: dict[str, Any] = {"action": raw_args["action"]}
        if "args" in raw_args or sanitized_flat:
            sanitized_arguments["args"] = sanitized_flat
    else:
        sanitized_arguments = sanitized_flat
    return sanitized_arguments, action_project_path


def is_action_allowed(
    name: str,
    arguments: dict[str, Any] | None = None,
    *,
    pinned_project_path: str | Path | None = None,
) -> bool:
    """Return True iff ``(name, arguments)`` passes the strict Session Console allowlist and argument guards."""
    return (
        _validate_and_sanitize_action(
            name,
            arguments,
            pinned_project_path=pinned_project_path,
        )
        is not None
    )


def _resolve_flat_call(name: str, arguments: dict[str, Any]) -> tuple[str, dict[str, Any]]:
    """Map an allowlisted flat or compact router call to its canonical flat tool call."""
    if name in ALLOWED_COMPACT_ACTIONS:
        action = str(arguments["action"])
        flat_name = _COMPACT_TO_FLAT[(name, action)]
        inner = arguments.get("args")
        flat_args = dict(inner) if isinstance(inner, dict) else {}
    else:
        flat_name, flat_args = name, dict(arguments)
    if flat_name == "plugin_patch_morph" and "alpha" in flat_args and "t" not in flat_args:
        flat_args["t"] = flat_args.pop("alpha")
    return flat_name, flat_args


def _ops_summary(ops: Any) -> tuple[int, str]:
    names = [str(op) for op in ops if op] if isinstance(ops, (list, tuple)) else []
    counts: dict[str, int] = {}
    for item in names:
        counts[item] = counts.get(item, 0) + 1
    parts = [k.replace("_", " ") + (f" ×{n}" if n > 1 else "") for k, n in counts.items()]
    return len(names), ", ".join(parts)


def _format_versions(listing: dict[str, Any] | None) -> list[dict[str, Any]]:
    if not listing or not listing.get("ok"):
        return []
    current = listing.get("current_version_id")
    rows: list[dict[str, Any]] = []
    for v in listing.get("versions") or []:
        if not isinstance(v, dict):
            continue
        ops, summary = _ops_summary(v.get("ops"))
        rows.append({
            "id": v.get("id"),
            "label": v.get("label") or v.get("kind") or "",
            "created": v.get("created"),
            "parent": v.get("parent"),
            "kind": v.get("kind"),
            "current": v.get("id") == current,
            "ops": ops,
            "ops_summary": summary,
        })
    return rows


def _resolve_console_journal_path() -> tuple[Path | None, float | None]:
    """Return ``(persist_path, max_age_sec)`` for persisted console journal access, or ``(None, None)``."""
    from . import action_journal, state_store

    raw_persist = (os.environ.get("FLMCP_JOURNAL_PERSIST") or "").strip().lower()
    explicit = (os.environ.get("FLMCP_JOURNAL_PATH") or "").strip()
    if raw_persist in {"0", "false", "no", "off"} and not explicit:
        return None, None
    if explicit:
        return Path(os.path.expandvars(explicit)).expanduser(), None
    if state_store.env_requests_persistence():
        return action_journal.default_state_journal_path(), action_journal.DEFAULT_JOURNAL_TTL_SEC
    if raw_persist in {"1", "true", "yes", "on"}:
        return action_journal.default_journal_path(), None
    return None, None


def _read_console_history(limit: int = 25) -> dict[str, Any]:
    """Read recent journal entries, honoring durable state persistence and state-dir TTL."""
    from . import action_journal

    path, max_age_sec = _resolve_console_journal_path()
    if path is not None:
        return action_journal.ActionJournal(persist_path=path, max_age_sec=max_age_sec).history(limit=limit)
    return action_journal.get_journal().history(limit=limit)


def _format_journal(history: dict[str, Any] | None) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for entry in (history or {}).get("entries") or []:
        if not isinstance(entry, dict):
            continue
        summary = entry.get("note") or entry.get("error") or entry.get("strategy") or ""
        if entry.get("rolled_back"):
            summary = f"{summary} (rolled back)".strip()
        rows.append({
            "id": entry.get("id"),
            "time": entry.get("timestamp"),
            "tool": entry.get("tool"),
            "summary": summary,
            "ok": bool(entry.get("ok")),
            "strategy": entry.get("strategy"),
            "rolled_back": bool(entry.get("rolled_back", False)),
        })
    return rows


def _normalize_console_takes_readonly(takes: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Normalize take dicts for console rendering without mutating global telemetry."""
    out: list[dict[str, Any]] = []
    seen: set[str] = set()
    for raw in takes:
        take = session_console._norm_take(raw)
        if take is None or take["take_id"] in seen:
            continue
        seen.add(take["take_id"])
        out.append(take)
        if len(out) >= session_console.MAX_TAKES:
            break
    return out


def _collect_takes(telemetry_takes: Any) -> list[dict[str, Any]]:
    """Read-only snapshot of takes from disk (or an already-live in-memory store), never mutating telemetry."""
    cached = [t for t in telemetry_takes if isinstance(t, dict)] if isinstance(telemetry_takes, list) else []
    rows: list[dict[str, Any]] = []
    known: set[str] = set()
    try:
        from . import state_store, variations

        if state_store.env_requests_persistence():
            disk = state_store.load_state(variations._TAKES_STATE_NAMESPACE)
            batches = variations.TakesStore._parse_persisted_batches(disk) if isinstance(disk, dict) else []
            for batch in reversed(batches):
                for take in batch["takes"]:
                    known.add(str(take["take_id"]))
                    if len(rows) < 24:
                        row: dict[str, Any] = {
                            "take_id": take["take_id"],
                            "batch_id": batch["batch_id"],
                            "kind": batch["kind"],
                            "batch_label": batch["label"],
                            "label": take.get("label"),
                            "index": take["index"],
                            "status": take["status"],
                            "seed": take.get("seed"),
                            "summary": variations._take_summary(batch["kind"], take),
                            "created_at": batch["created_at"],
                        }
                        for key in ("pattern_index", "snapshot_name", "audio_path"):
                            if take.get(key) is not None:
                                row[key] = take[key]
                        rows.append(row)
        if not rows and variations._STORE is not None:
            store = variations._STORE
            rows = store.console_takes_payload()
            known.update(str(t.get("take_id")) for t in store.list_takes(include_resolved=True))
    except Exception:  # noqa: BLE001
        log.debug("console state: takes snapshot unavailable", exc_info=True)
        return copy.deepcopy(cached)
    if not rows:
        return copy.deepcopy(cached)
    known.update(str(r.get("take_id")) for r in rows)
    extras = [t for t in cached if str(t.get("take_id")) not in known]
    return _normalize_console_takes_readonly([*rows, *extras])


def _collect_jobs(limit: int = 15) -> list[dict[str, Any]]:
    """Read-only snapshot of background jobs from disk (or existing in-process manager).

    NEVER calls ``job_manager.get_job_manager()`` on a poll (which would rewrite active
    peer jobs in ``jobs.json`` as ``interrupted``).
    """
    from . import job_manager, state_store

    jobs_by_id: dict[str, dict[str, Any]] = {}
    ordered_ids: list[str] = []

    if state_store.env_requests_persistence():
        disk = state_store.load_state(job_manager._JOBS_STATE_NAMESPACE)
        raw_jobs = disk.get("jobs") if isinstance(disk, dict) else None
        if isinstance(raw_jobs, list):
            for row in reversed(raw_jobs):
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
                    or not isinstance(status, str)
                ):
                    continue
                created_raw = row.get("created_at")
                if (
                    isinstance(created_raw, (int, float))
                    and not isinstance(created_raw, bool)
                    and math.isfinite(created_raw)
                ):
                    created_at: Any = datetime.fromtimestamp(float(created_raw), tz=timezone.utc).isoformat(
                        timespec="seconds"
                    )
                else:
                    created_at = created_raw
                prog_raw = row.get("progress", 0.0)
                progress = (
                    round(min(1.0, max(0.0, float(prog_raw))), 4)
                    if isinstance(prog_raw, (int, float)) and not isinstance(prog_raw, bool) and math.isfinite(prog_raw)
                    else 0.0
                )
                entry: dict[str, Any] = {
                    "job_id": jid,
                    "kind": kind,
                    "label": str(row.get("label") or ""),
                    "status": status,
                    "progress": progress,
                    "message": str(row.get("message") or ""),
                    "created_at": created_at,
                    "elapsed_sec": row.get("elapsed_sec", 0.0),
                    "run_sec": row.get("run_sec", 0.0),
                    "done": status in job_manager.FINISHED_STATES,
                    "cancel_requested": bool(row.get("cancel_requested", False)),
                }
                if isinstance(row.get("conflict_paths"), list):
                    entry["conflict_paths"] = list(row["conflict_paths"])
                if row.get("error") is not None:
                    entry["error"] = str(row["error"])
                if jid not in jobs_by_id:
                    ordered_ids.append(jid)
                jobs_by_id[jid] = entry

    existing_mgr = job_manager._default
    if existing_mgr is not None and not bool(getattr(existing_mgr, "_closed", False)):
        for live_job in existing_mgr.list_jobs(include_finished=True, limit=limit):
            jid = str(live_job.get("job_id") or "")
            if not jid:
                continue
            if jid not in jobs_by_id:
                ordered_ids.insert(0, jid)
            jobs_by_id[jid] = live_job

    return [jobs_by_id[jid] for jid in ordered_ids[:limit]]


def _read_console_sync_status(
    guarded_path: str,
    *,
    fl_running: bool | None,
    has_unsaved_edits: bool | None,
) -> dict[str, Any]:
    """Read-only Live <-> Offline sync snapshot without mutating global `_SYNC_STATE` or disk."""
    from . import project_sync, state_store

    tracker = project_sync.ProjectSyncTracker(persist=False)
    if state_store.env_requests_persistence():
        disk = state_store.load_state(project_sync.SYNC_STATE_NAMESPACE)
        if isinstance(disk, dict):
            records, _deferred = tracker._parse_persisted(disk)
            for rec in records:
                tracker._projects[project_sync._project_key(rec["project_path"])] = rec

    existing = project_sync._default
    if existing is not None:
        with existing._lock:
            local_rows = [copy.deepcopy(r) for r in existing._projects.values()]
        for rec in local_rows:
            key = tracker._resolve_key_locked(project_sync._project_key(rec["project_path"]))
            disk_rec = tracker._projects.get(key)
            if disk_rec is None or float(rec.get("updated_at") or 0.0) > float(disk_rec.get("updated_at") or 0.0):
                tracker._projects[key] = rec

    return tracker.get_sync_status(
        guarded_path,
        fl_running=fl_running,
        has_unsaved_edits=has_unsaved_edits,
        _fingerprint=_cached_file_fingerprint(guarded_path),
    )


def _collect_morph() -> dict[str, Any] | None:
    try:
        from . import sound_design

        def saved_at(snap: dict[str, Any]) -> float:
            val = snap.get("saved_at")
            return float(val) if isinstance(val, (int, float)) and not isinstance(val, bool) else 0.0

        snaps = [
            s for s in (sound_design.list_patch_snapshots() or {}).get("snapshots") or []
            if isinstance(s, dict) and s.get("name") and s.get("plugin")
        ]
        snaps.sort(key=saved_at, reverse=True)
        for pos, newer in enumerate(snaps):
            older = next((s for s in snaps[pos + 1:] if s["plugin"] == newer["plugin"]), None)
            if older is None:
                continue
            morph: dict[str, Any] = {
                "from": older["name"],
                "to": newer["name"],
                "amount": 0.0,
                "plugin": newer["plugin"],
            }
            try:
                target = sound_design.load_patch_snapshot(str(newer["name"]))
            except (OSError, ValueError):
                target = {}
            for key in ("index", "slot"):
                val = target.get(key) if isinstance(target, dict) else None
                if isinstance(val, int) and not isinstance(val, bool):
                    morph[key] = val
            if isinstance(target, dict) and target.get("location") in ("channel", "mixer"):
                morph["location"] = target["location"]
            return morph
    except Exception:  # noqa: BLE001
        log.debug("console state: patch snapshots unavailable", exc_info=True)
    return None


def _linear_peak_to_dbfs(value: Any, *, allow_silent_floor: bool = False) -> float | None:
    """Convert FL Studio's linear Master peak (`0.0..1.0+`) into dBFS (`-60.0..+dB`)."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    v = float(value)
    if not math.isfinite(v):
        return None
    if v < 0.0:
        return round(max(-60.0, v), 2)
    if v == 0.0:
        return -60.0 if allow_silent_floor else None
    return round(max(-60.0, 20.0 * math.log10(v)), 2)


def _probe_live_bridge_metadata(
    timeout: float = _LIVE_BRIDGE_PROBE_TIMEOUT_SEC,
) -> tuple[bool, dict[str, Any] | None]:
    """Non-blocking, bounded-timeout probe of live FL Studio bridge connectivity & metadata."""
    try:
        from . import bridge_client

        client = bridge_client.get_client()
        connected = bool(client.is_connected())
        if not connected:
            return False, None
        if not isinstance(client, bridge_client.BridgeClient):
            try:
                reply = client.call("project.metadata")
                return True, reply if isinstance(reply, dict) else None
            except Exception:  # noqa: BLE001
                log.debug("console state: project.metadata failed", exc_info=True)
                return True, None
        return True, _BRIDGE_PROBER.probe(client, timeout)
    except Exception:  # noqa: BLE001
        log.debug("console state: bridge client unavailable", exc_info=True)
        return False, None


_MIXER_CACHE_LOCK = threading.Lock()
_MIXER_CACHE: tuple[float, int, list[dict[str, Any]]] | None = None
_MIXER_CACHE_TTL_SEC = 2.0

_HEALTH_CACHE_LOCK = threading.Lock()
_HEALTH_CACHE: tuple[float, bool, float, dict[str, Any]] | None = None
_HEALTH_CACHE_TTL_SEC = 5.0
_HEALTH_SELFTEST_TTL_SEC = 30.0


class _ReusableMixerProber:
    """Single reusable daemon thread for bounded-timeout `mixer.allTracks` reads."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._wake = threading.Event()
        self._done = threading.Event()
        self._thread: threading.Thread | None = None
        self._client: Any = None
        self._result: dict[str, Any] | None = None
        self._busy = False

    def _ensure_worker_locked(self) -> None:
        if self._thread is not None and self._thread.is_alive():
            return
        self._thread = threading.Thread(
            target=self._worker_loop,
            name="flmcp-console-mixer-probe",
            daemon=True,
        )
        self._thread.start()

    def _worker_loop(self) -> None:
        while True:
            self._wake.wait()
            self._wake.clear()
            with self._lock:
                client = self._client
            reply: dict[str, Any] | None = None
            if client is not None:
                try:
                    raw = client.call("mixer.allTracks", include_empty=False, layout=False)
                    if isinstance(raw, dict):
                        reply = raw
                except Exception:  # noqa: BLE001
                    log.debug("console state: bounded mixer.allTracks failed", exc_info=True)
            with self._lock:
                self._result = reply
                self._client = None
                self._busy = False
            self._done.set()

    def probe(self, client: Any, timeout: float) -> dict[str, Any] | None:
        with self._lock:
            if self._busy:
                return None
            self._busy = True
            self._client = client
            self._result = None
            self._done.clear()
            self._ensure_worker_locked()
        self._wake.set()
        if not self._done.wait(max(0.05, float(timeout))):
            return None
        with self._lock:
            return self._result


_MIXER_PROBER = _ReusableMixerProber()


_MIXER_CACHE_TOTAL: int | None = None


def _invalidate_mixer_cache() -> None:
    global _MIXER_CACHE, _MIXER_CACHE_TOTAL
    with _MIXER_CACHE_LOCK:
        _MIXER_CACHE = None
        _MIXER_CACHE_TOTAL = None


def _invalidate_health_cache() -> None:
    global _HEALTH_CACHE
    with _HEALTH_CACHE_LOCK:
        _HEALTH_CACHE = None


def _collect_mixer_tracks(
    connected: bool,
    *,
    timeout: float = 0.5,
) -> list[dict[str, Any]]:
    """Collect up to 16 active/named inserts + Master from live FL bridge with short TTL caching.

    NEVER called on the 5 Hz `event: meters` fast path.
    """
    global _MIXER_CACHE, _MIXER_CACHE_TOTAL
    if not connected:
        _invalidate_mixer_cache()
        return []
    try:
        from . import bridge_client

        client = bridge_client.get_client()
        now = time.monotonic()
        cid = id(client)
        with _MIXER_CACHE_LOCK:
            if _MIXER_CACHE is not None and _MIXER_CACHE[1] == cid and (now - _MIXER_CACHE[0]) < _MIXER_CACHE_TTL_SEC:
                return copy.deepcopy(_MIXER_CACHE[2])
        if isinstance(client, bridge_client.BridgeClient):
            raw = _MIXER_PROBER.probe(client, timeout)
        else:
            raw = client.call("mixer.allTracks", include_empty=False, layout=False)
        if not isinstance(raw, dict) or raw.get("ok") is False or not isinstance(raw.get("tracks"), (list, tuple)):
            # A bridge failure is not an empty mixer: don't cache it, so the next poll retries.
            reason = raw.get("error") if isinstance(raw, dict) else "no reply"
            log.debug("console state: mixer.allTracks failed (%s)", reason or "reply has no track list")
            return []
        raw_tracks = raw["tracks"]
        cleaned = session_console._sanitize_mixer_tracks(raw_tracks)
        total = len(raw_tracks) if isinstance(raw_tracks, (list, tuple)) else len(cleaned)
        with _MIXER_CACHE_LOCK:
            _MIXER_CACHE = (now, cid, copy.deepcopy(cleaned))
            _MIXER_CACHE_TOTAL = total
        return cleaned
    except Exception:  # noqa: BLE001
        log.debug("console state: live mixer tracks unavailable", exc_info=True)
        return []


_SELFTEST_STEP_LABELS: dict[str, str] = {
    "bridge_files": "Bridge & Piano Roll Scripts",
    "midi_wake": "MIDI Wake Port",
    "bridge_ping": "FL Studio Bridge",
    "capture_backend": "FL-Only Audio Loopback",
    "patch_mine": "Patch Mine Index",
    "piano_roll_diagnostics": "Piano Roll Automation",
    "audio_loopback": "Live Audio Loopback",
}


def _health_from_self_test(
    report: dict[str, Any],
    *,
    connected: bool | None = None,
) -> dict[str, Any]:
    """Convert `setup_service.setup_self_test()` output into compact Session Console `health`."""
    steps = report.get("steps") if isinstance(report.get("steps"), list) else []
    checks: list[dict[str, Any]] = []
    fl_version: str | None = None
    api_version: Any = None
    midi_port: str | None = None
    capture_backend: str | None = None
    patch_mine_count: int | None = None
    open_dialogs: list[str] = []
    bridge_online = bool(connected) if connected is not None else False

    for step in steps:
        if not isinstance(step, dict):
            continue
        sid = str(step.get("name") or step.get("step") or step.get("id") or "").strip()
        details = step.get("details") if isinstance(step.get("details"), dict) else {}
        if sid == "bridge_ping":
            if isinstance(details.get("online"), bool):
                bridge_online = details["online"]
            if details.get("fl_version"):
                fl_version = str(details["fl_version"])
            if details.get("api_version") is not None:
                api_version = details["api_version"]
            if details.get("welcome_modal_open") is True and not any(
                "welcome" in d.lower() for d in open_dialogs
            ):
                open_dialogs.append("Welcome to FL Studio")
        elif sid == "midi_wake":
            midi_port = details.get("wake_port") or details.get("virtual_source")
        elif sid == "capture_backend":
            if isinstance(details.get("wasapi_process"), dict) and details["wasapi_process"].get("available"):
                capture_backend = "WASAPI Process Loopback"
            elif isinstance(details.get("coreaudio_tap"), dict) and details["coreaudio_tap"].get("available"):
                capture_backend = "CoreAudio Process Tap"
            else:
                capture_backend = str(details.get("platform") or sys.platform)
        elif sid == "patch_mine":
            pm_cnt = details.get("patches")
            if isinstance(pm_cnt, int) and not isinstance(pm_cnt, bool):
                patch_mine_count = pm_cnt
        elif sid == "piano_roll_diagnostics":
            diag = details.get("diagnostics") if isinstance(details.get("diagnostics"), dict) else {}
            raw_dlgs = diag.get("open_dialogs")
            if isinstance(raw_dlgs, list):
                open_dialogs = [str(d) for d in raw_dlgs if d]

        checks.append({
            "id": sid or "check",
            "label": _SELFTEST_STEP_LABELS.get(sid, sid.replace("_", " ").title() or "Check"),
            "status": str(step.get("status") or "warn"),
            "summary": str(step.get("summary") or ""),
            "hint": step.get("hint"),
        })

    welcome_open = any("welcome" in d.lower() for d in open_dialogs)
    if open_dialogs:
        checks.append({
            "id": "welcome_modal",
            "label": "FL Studio Modal Dialogs",
            "status": "warn",
            "summary": f"Open dialog(s) detected: {', '.join(open_dialogs[:4])}",
            "hint": "Dismiss Welcome or modal dialogs in FL Studio so live controls and Piano Roll triggers work cleanly.",
        })

    raw_health = {
        "ok": bool(report.get("ok", False)),
        "bridge_online": bridge_online,
        "fl_version": fl_version,
        "api_version": api_version,
        "midi_port": midi_port,
        "capture_backend": capture_backend,
        "patch_mine_count": patch_mine_count,
        "welcome_modal_open": welcome_open,
        "open_dialogs": open_dialogs,
        "checks": checks,
        "checked_at": round(time.time(), 3),
        "source": "self_test",
    }
    return session_console._sanitize_health(raw_health) or raw_health


def _collect_studio_health(
    connected: bool,
    live: dict[str, Any] | None,
) -> dict[str, Any]:
    """Collect compact Studio Health status with a 5 s cache so `/api/state` stays blazing fast."""
    global _HEALTH_CACHE
    now = time.monotonic()
    with _HEALTH_CACHE_LOCK:
        if (
            _HEALTH_CACHE is not None
            and _HEALTH_CACHE[1] == connected
            and (now - _HEALTH_CACHE[0]) < _HEALTH_CACHE[2]
        ):
            return copy.deepcopy(_HEALTH_CACHE[3])

    from . import __version__, cli, paths, setup_service

    checks: list[dict[str, Any]] = []
    hb: dict[str, Any] = {}
    try:
        raw_hb = cli._read_heartbeat(paths.bridge_dir() / "mcp_heartbeat.json")
        if isinstance(raw_hb, dict):
            hb = raw_hb
    except Exception:  # noqa: BLE001
        pass

    fl_version = (
        (live.get("fl_version") if isinstance(live, dict) else None)
        or hb.get("fl_version")
    )
    api_version = (
        (live.get("api_version") if isinstance(live, dict) else None)
        if isinstance(live, dict) and live.get("api_version") is not None
        else hb.get("api_version")
    )
    bridge_ver = hb.get("bridge_version")

    # 1. FL Studio Bridge
    if connected:
        ver_note = f"FL {fl_version}" if fl_version else "FL Studio connected"
        if bridge_ver and bridge_ver != __version__:
            checks.append({
                "id": "bridge",
                "label": "FL Studio Bridge",
                "status": "warn",
                "summary": f"{ver_note} · bridge {bridge_ver} (server {__version__})",
                "hint": "Run `flmcp install` and restart FL Studio to update the bridge script.",
            })
        else:
            checks.append({
                "id": "bridge",
                "label": "FL Studio Bridge",
                "status": "pass",
                "summary": f"Online ({ver_note})",
            })
    else:
        checks.append({
            "id": "bridge",
            "label": "FL Studio Bridge",
            "status": "fail",
            "summary": "Offline — FL Studio bridge not responding",
            "hint": "Open FL Studio with the fLMCP Bridge MIDI controller enabled, then click Run Self-Test.",
        })

    # 2. MIDI Wake Port
    midi_port: str | None = None
    try:
        wake, _outs = setup_service._wake_port()
        if wake:
            midi_port = str(wake)
            checks.append({
                "id": "midi_wake",
                "label": "MIDI Wake Port",
                "status": "pass",
                "summary": f"Active port '{midi_port}'",
            })
        elif sys.platform == "darwin" and cli.virtual_wake_available():
            midi_port = str(cli.virtual_wake_port_name())
            checks.append({
                "id": "midi_wake",
                "label": "MIDI Wake Port",
                "status": "pass",
                "summary": f"CoreMIDI virtual source '{midi_port}'",
            })
        elif sys.platform in ("win32", "darwin"):
            checks.append({
                "id": "midi_wake",
                "label": "MIDI Wake Port",
                "status": "fail",
                "summary": "No fLMCP MIDI wake port detected",
                "hint": "Start loopMIDI with an 'fLMCP' port (Windows) or enable IAC/CoreMIDI (macOS).",
            })
        else:
            checks.append({
                "id": "midi_wake",
                "label": "MIDI Wake Port",
                "status": "skipped",
                "summary": f"Not applicable on {sys.platform}",
            })
    except Exception:  # noqa: BLE001
        checks.append({
            "id": "midi_wake",
            "label": "MIDI Wake Port",
            "status": "warn",
            "summary": "MIDI port probe unavailable",
        })

    # 3. FL-Only Audio Loopback
    capture_backend: str | None = None
    try:
        backends = setup_service.capture_backends()
        wp = backends.get("wasapi_process") if isinstance(backends, dict) else None
        tap = backends.get("coreaudio_tap") if isinstance(backends, dict) else None
        if isinstance(wp, dict) and wp.get("available"):
            capture_backend = "WASAPI Process Loopback"
            checks.append({
                "id": "capture_backend",
                "label": "FL-Only Audio Loopback",
                "status": "pass",
                "summary": "WASAPI Process Loopback available",
            })
        elif isinstance(tap, dict) and tap.get("available"):
            capture_backend = "CoreAudio Process Tap"
            checks.append({
                "id": "capture_backend",
                "label": "FL-Only Audio Loopback",
                "status": "pass",
                "summary": "CoreAudio Process Tap available",
            })
        elif sys.platform in ("win32", "darwin"):
            capture_backend = "Fallback only"
            checks.append({
                "id": "capture_backend",
                "label": "FL-Only Audio Loopback",
                "status": "warn",
                "summary": "FL-only process loopback unavailable (endpoint fallback only)",
            })
        else:
            capture_backend = sys.platform
            checks.append({
                "id": "capture_backend",
                "label": "FL-Only Audio Loopback",
                "status": "skipped",
                "summary": f"Not supported on {sys.platform}",
            })
    except Exception:  # noqa: BLE001
        pass

    # 4. Piano Roll Script
    try:
        _bridge_s, piano_s = setup_service._script_pairs()
        p_state = piano_s.get("state")
        if p_state == "up_to_date":
            checks.append({
                "id": "piano_roll",
                "label": "Piano Roll Script",
                "status": "pass",
                "summary": "ComposeWithLLM.pyscript installed and up to date",
            })
        else:
            checks.append({
                "id": "piano_roll",
                "label": "Piano Roll Script",
                "status": "warn",
                "summary": f"ComposeWithLLM.pyscript is {p_state or 'missing'}",
                "hint": "Run `flmcp doctor --fix` to install or refresh the Piano Roll script.",
            })
    except Exception:  # noqa: BLE001
        pass

    # 5. Patch Mine Index
    patch_mine_count: int | None = None
    try:
        pm = cli.patch_mine_status()
        cnt = pm.get("patches") if isinstance(pm, dict) else None
        if isinstance(cnt, int) and not isinstance(cnt, bool) and cnt > 0:
            patch_mine_count = cnt
            checks.append({
                "id": "patch_mine",
                "label": "Patch Mine Index",
                "status": "pass",
                "summary": f"{cnt:,} preset(s) indexed",
            })
        else:
            patch_mine_count = 0 if (isinstance(pm, dict) and pm.get("exists")) else None
            checks.append({
                "id": "patch_mine",
                "label": "Patch Mine Index",
                "status": "warn",
                "summary": "Patch Mine index not built yet",
                "hint": "Run `flmcp install --index-patches` to index factory presets.",
            })
    except Exception:  # noqa: BLE001
        pass

    # 6. Welcome Modal / Open Dialogs check (both connected and offline when FL is open)
    open_dialogs: list[str] = []
    welcome_open = False
    try:
        from . import fl_windows

        if connected:
            raw_dlgs = fl_windows.open_dialogs()
            if isinstance(raw_dlgs, list):
                open_dialogs = [str(d) for d in raw_dlgs if d]
            welcome_open = any("welcome" in d.lower() for d in open_dialogs)
        elif sys.platform in ("win32", "darwin") and cli.fl_instance_count() > 0:
            welcome_open = bool(fl_windows.fl_welcome_wizard_open(bridge_offline=True))
            if welcome_open:
                open_dialogs = ["Welcome to FL Studio"]
    except Exception:  # noqa: BLE001
        pass

    if welcome_open and not connected:
        checks.append({
            "id": "welcome_modal",
            "label": "FL Studio Welcome Dialog",
            "status": "warn",
            "summary": "Startup Welcome dialog is open and blocking the MIDI bridge",
            "hint": "Press Esc or open/create a project in FL Studio, then click Run Self-Test.",
        })
    elif open_dialogs:
        checks.append({
            "id": "welcome_modal",
            "label": "FL Studio Modal Dialogs",
            "status": "warn",
            "summary": f"Modal dialog open: {', '.join(open_dialogs[:4])}",
            "hint": "Close the Welcome or modal dialog inside FL Studio so live editing works smoothly.",
        })

    sanitized = session_console._sanitize_health({
        "bridge_online": connected,
        "fl_version": fl_version,
        "api_version": api_version,
        "midi_port": midi_port,
        "capture_backend": capture_backend,
        "patch_mine_count": patch_mine_count,
        "welcome_modal_open": welcome_open,
        "open_dialogs": open_dialogs,
        "checks": checks,
        "checked_at": round(time.time(), 3),
        "source": "cached",
    }) or {
        "ok": connected,
        "issue_count": 0 if connected else 1,
        "warn_count": 0,
        "bridge_online": connected,
        "fl_version": None,
        "api_version": None,
        "midi_port": None,
        "capture_backend": None,
        "patch_mine_count": None,
        "welcome_modal_open": False,
        "open_dialogs": [],
        "checks": [],
        "checked_at": round(time.time(), 3),
        "source": "cached",
    }
    with _HEALTH_CACHE_LOCK:
        _HEALTH_CACHE = (now, connected, _HEALTH_CACHE_TTL_SEC, copy.deepcopy(sanitized))
    return sanitized


def _in_memory_telemetry_sig() -> str:
    """Compute a zero-copy signature of in-memory console telemetry (never reads disk or copies base64 audio)."""
    lock = getattr(session_console, "_TELEMETRY_LOCK", None)
    tel = getattr(session_console, "_TELEMETRY", None)
    ts_map = getattr(session_console, "_TELEMETRY_TS", None)
    if lock is None or not isinstance(tel, dict) or not isinstance(ts_map, dict):
        return ""
    with lock:
        items: list[str] = []
        for k in sorted(tel.keys()):
            v = tel.get(k)
            ts = ts_map.get(k)
            if v is None:
                continue
            if k == "ab_audio" and isinstance(v, dict):
                b_uri = v.get("before_uri")
                a_uri = v.get("after_uri")
                items.append(
                    f"ab:{ts}:{id(v)}:{v.get('label', '')}:"
                    f"{len(b_uri) if isinstance(b_uri, str) else 0}:"
                    f"{len(a_uri) if isinstance(a_uri, str) else 0}"
                )
            elif k == "meters" and isinstance(v, dict):
                items.append(
                    f"m:{ts}:{v.get('lufs_integrated')}:{v.get('true_peak_db')}:"
                    f"{v.get('correlation')}:{v.get('peak_l')}:{v.get('peak_r')}"
                )
            elif k == "energy" and isinstance(v, dict):
                items.append(
                    f"e:{ts}:{id(v)}:{len(v.get('sections') or [])}:{len(v.get('current') or [])}"
                )
            elif k == "takes" and isinstance(v, list):
                items.append(f"t:{ts}:{id(v)}:{len(v)}")
            elif k == "reference_match" and isinstance(v, dict):
                items.append(
                    f"rm:{ts}:{id(v)}:{v.get('match_score')}:{len(v.get('bands') or [])}"
                )
            elif k == "delivery_compliance" and isinstance(v, dict):
                items.append(
                    f"dc:{ts}:{id(v)}:{v.get('integrated_lufs')}:{len(v.get('platforms') or {})}"
                )
            elif k == "sync" and isinstance(v, dict):
                items.append(
                    f"s:{ts}:{v.get('state')}:{v.get('disk_sha256')}:{v.get('fl_dirty')}:{v.get('disk_ahead')}"
                )
            else:
                items.append(f"{k}:{ts}:{id(v)}")
        return "|".join(items)


def _build_live_meters_delta(
    live_probe: tuple[bool, dict[str, Any] | None] | None,
) -> dict[str, Any]:
    """Build a lightweight (~150 B) delta payload carrying ONLY live transport + meter peaks."""
    connected = bool(live_probe[0]) if live_probe is not None else False
    live = live_probe[1] if (live_probe is not None and isinstance(live_probe[1], dict)) else {}
    is_playing = bool(connected and live.get("is_playing", False))
    is_recording = bool(connected and live.get("is_recording", False))
    transport: dict[str, Any] = {
        "playing": is_playing,
        "recording": is_recording,
    }
    bpm = live.get("tempo") if live.get("tempo") is not None else live.get("bpm")
    if bpm is not None:
        transport["bpm"] = round(float(bpm), 2) if isinstance(bpm, float) else bpm
    bar_val = live.get("bar")
    if bar_val is None:
        bar_val = live.get("song_pos_bars")
    if bar_val is not None:
        transport["bar"] = round(float(bar_val), 2) if isinstance(bar_val, float) else bar_val
    raw_time = live.get("time_str")
    if isinstance(raw_time, str) and raw_time.strip():
        transport["time_str"] = raw_time.strip()[:16]
    elif bar_val is None:
        for k in ("song_pos", "position"):
            val = live.get(k)
            if val is not None:
                transport[k] = round(float(val), 3) if isinstance(val, float) else val
                break

    live_pl = _linear_peak_to_dbfs(live.get("peak_l"), allow_silent_floor=is_playing) if connected else None
    live_pr = _linear_peak_to_dbfs(live.get("peak_r"), allow_silent_floor=is_playing) if connected else None
    return {
        "transport": transport,
        "meters": {
            "peak_l": live_pl,
            "peak_r": live_pr,
        },
    }


def collect_console_state(
    project_path: str | None = None,
    *,
    _live_probe: tuple[bool, dict[str, Any] | None] | None = None,
) -> dict[str, Any]:
    """Collect a fresh JSON-safe Session Console snapshot for standalone browser mode.

    Validates ``project_path`` via ``path_guard.guard_path`` when supplied. Never
    raises when FL Studio is offline or optional runtime stores are empty.
    """
    guarded_path = _guard_optional_project_path(project_path, max_bytes=MAX_FLP_FILE_BYTES)

    if _live_probe is not None:
        connected, live = _live_probe
    else:
        connected, live = _probe_live_bridge_metadata()

    if guarded_path is None and connected:
        try:
            from . import fl_windows, flp_transaction

            title_fn = getattr(fl_windows, "fl_main_window_title", None)
            title = title_fn() if callable(title_fn) else None
            if title:
                resolved = flp_transaction.resolve_live_project_path(window_title=str(title))
                if resolved.get("ok") and resolved.get("path"):
                    guarded_path = _guard_optional_project_path(resolved["path"])
        except Exception:  # noqa: BLE001
            log.debug("console state: live project path lookup failed", exc_info=True)

    memory: dict[str, Any] | None = None
    try:
        from . import project_memory

        memory = project_memory.load_memory(guarded_path)
    except Exception:  # noqa: BLE001
        log.debug("console state: project memory unavailable", exc_info=True)

    listing: dict[str, Any] | None = None
    if guarded_path:
        try:
            from . import flp_transaction

            listing = flp_transaction.FlpTransactionManager(persist_pending=False).list_versions(guarded_path)
        except Exception:  # noqa: BLE001
            log.debug("console state: version listing unavailable", exc_info=True)

    sync_info: dict[str, Any] | None = None
    if guarded_path:
        try:
            raw_unsaved = live.get("has_unsaved_changes") if isinstance(live, dict) else None
            sync_info = _read_console_sync_status(
                guarded_path,
                fl_running=True if connected else None,
                has_unsaved_edits=raw_unsaved if isinstance(raw_unsaved, bool) else None,
            )
        except Exception:  # noqa: BLE001
            log.debug("console state: project sync status unavailable", exc_info=True)

    history: dict[str, Any] = {}
    try:
        history = _read_console_history(limit=25)
    except Exception:  # noqa: BLE001
        log.debug("console state: action journal unavailable", exc_info=True)

    jobs: list[dict[str, Any]] = []
    try:
        jobs = _collect_jobs(limit=15)
    except Exception:  # noqa: BLE001
        log.debug("console state: background jobs unavailable", exc_info=True)

    telemetry = session_console.latest_telemetry()
    takes = _collect_takes(telemetry.get("takes"))
    morph = _collect_morph()

    context = (memory or {}).get("musical_context") or {}
    proj_name = Path(guarded_path).stem if guarded_path else None
    if not proj_name and live:
        proj_name = live.get("title") or None
    bpm = context.get("bpm")
    if bpm is None and live:
        bpm = live.get("tempo") or live.get("bpm")

    is_playing = bool(live.get("is_playing", False)) if isinstance(live, dict) else False
    is_recording = bool(live.get("is_recording", False)) if isinstance(live, dict) else False
    transport_state: dict[str, Any] = {
        "playing": is_playing,
        "recording": is_recording,
        "bpm": bpm,
    }
    if isinstance(live, dict):
        bar_val = live.get("bar")
        if bar_val is None:
            bar_val = live.get("song_pos_bars")
        if bar_val is not None:
            transport_state["bar"] = bar_val
        if live.get("song_pos_bars") is not None:
            transport_state["song_pos_bars"] = live["song_pos_bars"]
        for k in ("song_pos", "position"):
            if live.get(k) is not None:
                transport_state[k] = live[k]
        raw_time = live.get("time_str")
        if isinstance(raw_time, str) and raw_time.strip():
            transport_state["time_str"] = raw_time.strip()

    state: dict[str, Any] = {
        "ok": True,
        "resource_uri": session_console.CONSOLE_RESOURCE_URI,
        "mode": "flat",
        "project": {
            "name": proj_name or "Untitled",
            "path": guarded_path,
            "bpm": bpm,
            "key": context.get("key"),
            "scale": context.get("scale"),
        },
        "bridge": {
            "connected": connected,
            "status": "online" if connected else "offline",
        },
        "transport": transport_state,
        "versions": _format_versions(listing),
        "head": (listing or {}).get("head"),
        "journal": _format_journal(history),
        "takes": takes,
        "jobs": jobs,
        "tools": dict(session_console.ALL_DEFAULT_TOOLS),
        "tool_actions": {},
    }
    if morph is not None:
        state["morph"] = morph
    for key in ("energy", "ab_audio", "reference_match", "delivery_compliance"):
        if telemetry.get(key):
            state[key] = telemetry[key]
    state["mixer_tracks"] = _collect_mixer_tracks(connected)
    with _MIXER_CACHE_LOCK:
        total_tracks = _MIXER_CACHE_TOTAL
    if isinstance(total_tracks, int) and total_tracks > len(state["mixer_tracks"]):
        state["mixer_tracks_total"] = total_tracks
    state["health"] = _collect_studio_health(connected, live)
    raw_meters = telemetry.get("meters")
    if isinstance(raw_meters, dict):
        meters_copy = dict(raw_meters)
    else:
        meters_copy = {
            "lufs_integrated": None,
            "true_peak_db": None,
            "correlation": None,
        }
    live_pl = _linear_peak_to_dbfs(live.get("peak_l"), allow_silent_floor=is_playing) if isinstance(live, dict) else None
    live_pr = _linear_peak_to_dbfs(live.get("peak_r"), allow_silent_floor=is_playing) if isinstance(live, dict) else None
    if live_pl is not None:
        meters_copy["peak_l"] = live_pl
    if live_pr is not None:
        meters_copy["peak_r"] = live_pr
    tp = meters_copy.get("true_peak_db")
    if meters_copy.get("peak_l") is None:
        meters_copy["peak_l"] = tp
    if meters_copy.get("peak_r") is None:
        meters_copy["peak_r"] = tp
    state["meters"] = meters_copy
    if sync_info is not None:
        state["sync"] = sync_info
    elif telemetry.get("sync"):
        state["sync"] = telemetry["sync"]
    return state


def _extract_mcp_result(result: Any) -> dict[str, Any]:
    """Convert an MCP ``CallToolResult`` into a plain dict; raise ``ValueError`` on tool errors."""
    if getattr(result, "is_error", False):
        content = getattr(result, "content", None) or []
        err_text = next(
            (
                getattr(block, "text")
                for block in content
                if isinstance(getattr(block, "text", None), str) and getattr(block, "text")
            ),
            "Tool call failed",
        )
        raise ValueError(str(err_text))
    structured = getattr(result, "structured_content", None)
    if isinstance(structured, dict):
        return structured
    content = getattr(result, "content", None) or []
    for block in content:
        text = getattr(block, "text", None)
        if isinstance(text, str) and text.strip():
            try:
                parsed = json.loads(text)
            except ValueError:
                return {"ok": True, "text": text}
            return parsed if isinstance(parsed, dict) else {"ok": True, "value": parsed}
    return {"ok": True}


def _scrub_http_log_message(message: str) -> str:
    """Redact query tokens and strip control chars so HTTP debug logs never leak secrets."""
    redacted = _TOKEN_LOG_RE.sub("token=[REDACTED]", message)
    return _CTRL_LOG_RE.sub(" ", redacted)


def _is_socket_closed(sock: socket.socket) -> bool:
    """Return True if peer has closed or reset ``sock`` (non-blocking select + MSG_PEEK)."""
    try:
        readable, _, errored = select.select([sock], [], [sock], 0.0)
        if errored:
            return True
        if readable:
            peek = sock.recv(1, socket.MSG_PEEK)
            if not peek:
                return True
    except (OSError, ValueError):
        return True
    return False


def _payload_matches_project(state: dict[str, Any] | None, target_proj_path: str | None) -> bool:
    """Return True iff broadcast ``state`` belongs to ``target_proj_path`` (prevents cross-project leaks)."""
    if not isinstance(state, dict):
        return False
    proj = state.get("project")
    p_path = proj.get("path") if isinstance(proj, dict) else None
    if target_proj_path is None:
        return p_path is None or p_path == ""
    if not isinstance(p_path, str) or not p_path:
        return False
    return _normalize_path_key(p_path) == _normalize_path_key(target_proj_path)


class _LoopbackHTTPServer(http.server.ThreadingHTTPServer):
    daemon_threads = True
    allow_reuse_address = True

    def __init__(
        self,
        server_address: tuple[str, int],
        handler_class: type[http.server.BaseHTTPRequestHandler],
        console_server: ConsoleServer,
    ) -> None:
        self.console_server = console_server
        super().__init__(server_address, handler_class)

    def server_bind(self) -> None:
        # HTTPServer.server_bind also looks up the host's full name, which can take 35 s on macOS
        # and is never used here.
        socketserver.TCPServer.server_bind(self)
        self.server_name, self.server_port = self.server_address[:2]

    def handle_error(self, request: Any, client_address: Any) -> None:
        _, exc, _ = sys.exc_info()
        if isinstance(exc, (ConnectionResetError, BrokenPipeError, ConnectionAbortedError, TimeoutError)):
            log.debug("console_http: benign client disconnect from %s: %s", client_address, exc)
            return
        if isinstance(exc, OSError) and getattr(exc, "winerror", None) in (10053, 10054):
            log.debug("console_http: benign socket close from %s: %s", client_address, exc)
            return
        super().handle_error(request, client_address)


class _ConsoleRequestHandler(http.server.BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    timeout = _HANDLER_TIMEOUT_SEC
    server: _LoopbackHTTPServer

    def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
        try:
            rendered = format % args if args else str(format)
        except Exception:  # noqa: BLE001
            rendered = f"{format} {args!r}"
        log.debug("console_http: %s", _scrub_http_log_message(rendered))

    def _allowed_hosts(self) -> set[str]:
        port = self.server.console_server.port
        allowed = {f"127.0.0.1:{port}", f"localhost:{port}"}
        if port == 80:
            allowed.update({"127.0.0.1", "localhost"})
        return allowed

    def _allowed_origins(self) -> set[str]:
        port = self.server.console_server.port
        allowed = {f"http://127.0.0.1:{port}", f"http://localhost:{port}"}
        if port == 80:
            allowed.update({"http://127.0.0.1", "http://localhost"})
        return allowed

    def _send_bytes(
        self,
        status: int,
        body: bytes,
        *,
        content_type: str,
        extra_headers: tuple[tuple[str, str], ...] = (),
        close_after: bool = False,
        head_only: bool = False,
    ) -> None:
        if close_after:
            self.close_connection = True
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        if close_after:
            self.send_header("Connection", "close")
        for key, value in _SECURITY_HEADERS:
            self.send_header(key, value)
        for key, value in extra_headers:
            self.send_header(key, value)
        self.end_headers()
        if not head_only:
            self.wfile.write(body)
        self.wfile.flush()
        if close_after and status >= 400 and status != 413 and not getattr(self, "_body_consumed", False):
            try:
                raw_cl = self.headers.get("Content-Length") if self.headers else None
                cl = int(raw_cl.strip()) if isinstance(raw_cl, str) and raw_cl.strip().isdigit() else 0
                if 0 < cl <= 65536:
                    self.connection.settimeout(0.05)
                    self.rfile.read(cl)
                    self._body_consumed = True
            except OSError:
                pass

    def _send_json(
        self,
        status: int,
        payload: dict[str, Any],
        *,
        close_after: bool = False,
        head_only: bool = False,
    ) -> None:
        raw = json.dumps(payload, ensure_ascii=False, default=str, allow_nan=False).encode("utf-8")
        self._send_bytes(
            status,
            raw,
            content_type="application/json; charset=utf-8",
            close_after=close_after,
            head_only=head_only,
        )

    def _validate_host_and_origin(self, *, head_only: bool = False) -> bool:
        hosts = self.headers.get_all("Host") or []
        if len(hosts) != 1 or not isinstance(hosts[0], str) or hosts[0].strip().casefold() not in self._allowed_hosts():
            self._send_json(403, {"ok": False, "error": "forbidden_host"}, close_after=True, head_only=head_only)
            return False
        origins = self.headers.get_all("Origin") or []
        if len(origins) > 1:
            self._send_json(403, {"ok": False, "error": "forbidden_origin"}, close_after=True, head_only=head_only)
            return False
        if len(origins) == 1:
            origin = origins[0]
            if not isinstance(origin, str) or origin.strip().casefold() not in self._allowed_origins():
                self._send_json(403, {"ok": False, "error": "forbidden_origin"}, close_after=True, head_only=head_only)
                return False
        return True

    def _validate_fetch_site(self, *, head_only: bool = False) -> bool:
        sites = self.headers.get_all("Sec-Fetch-Site") or []
        if len(sites) > 1:
            self._send_json(403, {"ok": False, "error": "forbidden_fetch_site"}, close_after=True, head_only=head_only)
            return False
        if len(sites) == 1:
            site = sites[0]
            if not isinstance(site, str) or site.strip().casefold() not in _ALLOWED_FETCH_SITES:
                self._send_json(
                    403,
                    {"ok": False, "error": "forbidden_fetch_site"},
                    close_after=True,
                    head_only=head_only,
                )
                return False
        return True

    def _validate_token(self) -> bool:
        tokens = self.headers.get_all(TOKEN_HEADER) or []
        expected = self.server.console_server.token
        if (
            len(tokens) != 1
            or not isinstance(tokens[0], str)
            or not tokens[0]
            or not _tokens_equal(tokens[0], expected)
        ):
            self._send_json(403, {"ok": False, "error": "invalid_token"}, close_after=True)
            return False
        return True

    def _extract_sse_cookie_tokens(self) -> list[str]:
        found: list[str] = []
        for raw_hdr in self.headers.get_all("Cookie") or []:
            if not isinstance(raw_hdr, str):
                continue
            for part in raw_hdr.split(";"):
                name, sep, val = part.partition("=")
                if not sep:
                    continue
                if name.strip() == SSE_TOKEN_COOKIE:
                    cleaned = val.strip()
                    if len(cleaned) >= 2 and cleaned[0] == '"' and cleaned[-1] == '"':
                        cleaned = cleaned[1:-1]
                    found.append(urllib.parse.unquote(cleaned))
        return found

    def _validate_sse_token(self, query: str) -> bool:
        """Validate SSE auth via ``X-FLMCP-Token`` header, ``HttpOnly`` cookie, or ``?token=`` fallback.

        Precedence (fail-closed if a higher-priority credential is present):
        1. ``X-FLMCP-Token`` header (authoritative when present).
        2. ``flmcp_console_token`` ``HttpOnly; SameSite=Strict; Path=/api/events`` cookie.
        3. ``?token=`` query parameter fallback.
        """
        expected = self.server.console_server.token
        hdr_tokens = self.headers.get_all(TOKEN_HEADER) or []
        if hdr_tokens:
            if (
                len(hdr_tokens) == 1
                and isinstance(hdr_tokens[0], str)
                and hdr_tokens[0]
                and _tokens_equal(hdr_tokens[0], expected)
            ):
                return True
            self._send_json(403, {"ok": False, "error": "invalid_token"}, close_after=True)
            return False

        cookie_tokens = self._extract_sse_cookie_tokens()
        if cookie_tokens:
            if (
                len(cookie_tokens) == 1
                and isinstance(cookie_tokens[0], str)
                and cookie_tokens[0]
                and _tokens_equal(cookie_tokens[0], expected)
            ):
                return True
            self._send_json(403, {"ok": False, "error": "invalid_token"}, close_after=True)
            return False

        params = urllib.parse.parse_qs(query, keep_blank_values=True)
        q_tokens = params.get("token") or []
        if (
            len(q_tokens) == 1
            and isinstance(q_tokens[0], str)
            and q_tokens[0]
            and _tokens_equal(q_tokens[0], expected)
        ):
            return True
        self._send_json(403, {"ok": False, "error": "invalid_token"}, close_after=True)
        return False

    def _encode_sse_frame(self, event_name: str, payload: dict[str, Any], *, retry_ms: int | None = None) -> bytes:
        data_json = json.dumps(
            payload,
            ensure_ascii=False,
            default=str,
            allow_nan=False,
            separators=(",", ":"),
        )
        lines: list[str] = []
        if retry_ms is not None:
            lines.append(f"retry: {int(retry_ms)}")
        lines.append(f"event: {event_name}")
        lines.append(f"data: {data_json}")
        return ("\n".join(lines) + "\n\n").encode("utf-8")

    def _handle_sse_events(self, query: str) -> None:
        if not self._validate_fetch_site():
            return
        if not self._validate_sse_token(query):
            return
        ok, proj_path = self._parse_project_query(query)
        if not ok:
            return
        cs = self.server.console_server
        sub_queue = cs._subscribe_sse(proj_path, conn=self.connection)
        if sub_queue is None:
            self._send_json(503, {"ok": False, "error": "too_many_subscribers"}, close_after=True)
            return
        try:
            initial_state = cs.get_state(proj_path)
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream; charset=utf-8")
            self.send_header("Cache-Control", "no-cache, no-store")
            self.send_header("Connection", "keep-alive")
            self.send_header("X-Accel-Buffering", "no")
            self.send_header("X-Content-Type-Options", "nosniff")
            self.send_header("X-Frame-Options", "DENY")
            self.send_header("Referrer-Policy", "no-referrer")
            self.end_headers()
            # BaseHTTPRequestHandler.send_header("Connection", "keep-alive") clears
            # self.close_connection; restore True after headers so ending the stream
            # never loops back into handle_one_request() on a closed socket.
            self.close_connection = True

            self.connection.settimeout(_HANDLER_TIMEOUT_SEC)
            self.wfile.write(self._encode_sse_frame("state", initial_state, retry_ms=1500))
            self.wfile.flush()

            heartbeat = cs._sse_heartbeat_sec
            poll_sec = min(SSE_EOF_POLL_SEC, heartbeat)
            last_write = time.monotonic()
            while not cs._stop_event.is_set():
                remaining_hb = heartbeat - (time.monotonic() - last_write)
                wait_sec = min(poll_sec, max(0.05, remaining_hb))
                try:
                    item = sub_queue.get(timeout=wait_sec)
                except queue.Empty:
                    if cs._stop_event.is_set():
                        break
                    if _is_socket_closed(self.connection):
                        break
                    now = time.monotonic()
                    if now - last_write >= heartbeat:
                        self.wfile.write(b": heartbeat\n\n")
                        self.wfile.flush()
                        last_write = now
                    continue
                if item is None:
                    break
                ev_name = str(item.get("event") or "state")
                ev_state = item.get("state")
                if not isinstance(ev_state, dict):
                    ev_state = cs.get_state(proj_path)
                self.wfile.write(self._encode_sse_frame(ev_name, ev_state))
                self.wfile.flush()
                last_write = time.monotonic()
        except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError, TimeoutError, OSError):
            log.debug("console_sse: client disconnected", exc_info=True)
        finally:
            self.close_connection = True
            cs._unsubscribe_sse(sub_queue)

    def _parse_project_query(self, query: str) -> tuple[bool, str | None]:
        pinned = self.server.console_server.project_path
        params = urllib.parse.parse_qs(query, keep_blank_values=True)
        if "project_path" not in params:
            return True, pinned
        values = params["project_path"]
        if len(values) != 1:
            self._send_json(400, {"ok": False, "error": "duplicate_project_path"})
            return False, None
        raw_val = values[0]
        if raw_val == "":
            if pinned is not None:
                self._send_json(403, {"ok": False, "error": "project_path_pinned"})
                return False, None
            return True, None
        try:
            guarded = _guard_http_project_path(
                raw_val,
                pinned_project_path=pinned,
                require_flp=True,
                max_bytes=MAX_FLP_FILE_BYTES,
            )
        except ValueError as exc:
            self._send_json(400, {"ok": False, "error": str(exc)})
            return False, None
        if pinned is not None:
            if guarded is None or _normalize_path_key(guarded) != _normalize_path_key(pinned):
                self._send_json(403, {"ok": False, "error": "project_path_pinned"})
                return False, None
        return True, guarded

    def _drain_oversized_body(self, remaining: int) -> None:
        """Discard a modest unread oversized body within a 1s monotonic deadline so Windows reads HTTP 413 cleanly."""
        to_drain = min(remaining, _DRAIN_CAP_BYTES)
        deadline = time.monotonic() + _DRAIN_DEADLINE_SEC
        try:
            while to_drain > 0:
                left = deadline - time.monotonic()
                if left <= 0:
                    break
                self.connection.settimeout(min(0.25, left))
                chunk = self.rfile.read(min(65536, to_drain))
                if not chunk:
                    break
                to_drain -= len(chunk)
        except OSError:
            log.debug("console_http: oversized body drain ended early", exc_info=True)
        try:
            self.connection.shutdown(socket.SHUT_WR)
        except OSError:
            log.debug("console_http: shutdown(SHUT_WR) after 413 ignored", exc_info=True)

    def send_error(self, code: int, message: str | None = None, explain: str | None = None) -> None:
        self.log_error("code %d, message %s", code, message or "")
        head_only = getattr(self, "command", None) == "HEAD"
        if code == 501 and getattr(self, "headers", None) is not None:
            if not self._validate_host_and_origin(head_only=head_only):
                return
        err = "method_not_allowed" if code == 405 else (
            "not_implemented" if code == 501 else (message or f"http_{code}")
        )
        self._send_json(int(code), {"ok": False, "error": str(err)}, close_after=True, head_only=head_only)

    def _split_request_target(self) -> tuple[str, str]:
        """Split an HTTP origin-form request target into ``(path, query)`` safely.

        Avoids ``urlsplit('//api/events')`` misparsing a leading double slash
        (e.g. ``f"{srv.url}/api/events"``) as a scheme-relative netloc.
        """
        target = self.path.split("#", 1)[0]
        raw_path, _, raw_query = target.partition("?")
        if raw_path.startswith("//"):
            raw_path = "/" + raw_path.lstrip("/")
        return raw_path, raw_query

    def do_GET(self) -> None:  # noqa: N802
        if not self._validate_host_and_origin():
            return
        req_path, req_query = self._split_request_target()
        if req_path == "/":
            if not self._validate_fetch_site():
                return
            cs = self.server.console_server
            # Ignore any unauthenticated `?project_path=` override on GET /.
            state = cs.get_state(cs.project_path)
            html = session_console.build_console_html(
                state,
                standalone_api={
                    "baseUrl": "",
                    "token": cs.token,
                    "pollMs": cs.poll_ms,
                    "eventsPath": SSE_EVENTS_PATH,
                    "sseCookieAuth": True,
                },
            )
            cookie_val = urllib.parse.quote(cs.token, safe="-_~.")
            set_cookie = f"{SSE_TOKEN_COOKIE}={cookie_val}; HttpOnly; SameSite=Strict; Path={SSE_EVENTS_PATH}"
            self._send_bytes(
                200,
                html.encode("utf-8"),
                content_type="text/html; charset=utf-8",
                extra_headers=(
                    ("Content-Security-Policy", session_console.CONSOLE_STANDALONE_HTTP_CSP),
                    ("Set-Cookie", set_cookie),
                ),
            )
            return
        if req_path == "/api/state":
            if not self._validate_token():
                return
            ok, proj_path = self._parse_project_query(req_query)
            if not ok:
                return
            state = self.server.console_server.get_state(proj_path)
            self._send_json(200, state)
            return
        if req_path == SSE_EVENTS_PATH:
            self._handle_sse_events(req_query)
            return
        if req_path == "/api/action":
            self._send_json(405, {"ok": False, "error": "method_not_allowed"})
            return
        self._send_json(404, {"ok": False, "error": "not_found"})

    def do_POST(self) -> None:  # noqa: N802
        if not self._validate_host_and_origin():
            return
        req_path, _ = self._split_request_target()
        if req_path in ("/", "/api/state", SSE_EVENTS_PATH):
            self._send_json(405, {"ok": False, "error": "method_not_allowed"})
            return
        if req_path != "/api/action":
            self._send_json(404, {"ok": False, "error": "not_found"})
            return
        if not self._validate_token():
            return

        te_headers = self.headers.get_all("Transfer-Encoding") or []
        if len(te_headers) > 1:
            self._send_json(400, {"ok": False, "error": "chunked_encoding_not_supported"}, close_after=True)
            return
        if te_headers:
            te_tokens = [tok.strip().casefold() for tok in te_headers[0].split(",")]
            if any(tok and tok != "identity" for tok in te_tokens):
                self._send_json(400, {"ok": False, "error": "chunked_encoding_not_supported"}, close_after=True)
                return

        raw_lengths = self.headers.get_all("Content-Length") or []
        if not raw_lengths:
            self._send_json(411, {"ok": False, "error": "content_length_required"}, close_after=True)
            return
        if len(raw_lengths) != 1:
            self._send_json(400, {"ok": False, "error": "invalid_content_length"}, close_after=True)
            return
        try:
            content_length = int(raw_lengths[0].strip())
        except ValueError:
            self._send_json(400, {"ok": False, "error": "invalid_content_length"}, close_after=True)
            return
        if content_length < 0:
            self._send_json(400, {"ok": False, "error": "invalid_content_length"}, close_after=True)
            return
        if content_length > MAX_BODY_BYTES:
            self._send_json(413, {"ok": False, "error": "payload_too_large"}, close_after=True)
            self._drain_oversized_body(content_length)
            return

        body = self.rfile.read(content_length) if content_length else b""
        self._body_consumed = True
        if len(body) > MAX_BODY_BYTES:
            self._send_json(413, {"ok": False, "error": "payload_too_large"}, close_after=True)
            return

        try:
            payload = json.loads(body.decode("utf-8"))
        except (UnicodeDecodeError, ValueError, RecursionError):
            self._send_json(400, {"ok": False, "error": "invalid_json"})
            return
        if not isinstance(payload, dict):
            self._send_json(400, {"ok": False, "error": "invalid_request"})
            return

        name = payload.get("name")
        arguments = payload.get("arguments")
        if not isinstance(name, str) or not name:
            self._send_json(400, {"ok": False, "error": "invalid_request"})
            return
        if arguments is None:
            arguments = {}
        if not isinstance(arguments, dict):
            self._send_json(400, {"ok": False, "error": "invalid_request"})
            return

        cs = self.server.console_server
        validated = _validate_and_sanitize_action(name, arguments, pinned_project_path=cs.project_path)
        if validated is None:
            self._send_json(403, {"ok": False, "error": "action_not_allowed"})
            return
        sanitized_arguments, action_project_path = validated

        try:
            result = cs.dispatch(name, sanitized_arguments)
        except ValueError as exc:
            self._send_json(400, {"ok": False, "error": str(exc)})
            return
        except Exception as exc:  # noqa: BLE001
            log.debug("console action %s failed", name, exc_info=True)
            self._send_json(500, {"ok": False, "error": str(exc) or "action_failed"})
            return

        refresh_path = action_project_path or cs.project_path
        _invalidate_flp_fingerprint_cache(refresh_path)

        try:
            refreshed_state = cs.get_state(refresh_path)
        except Exception:  # noqa: BLE001
            log.debug("console state refresh after %s failed", name, exc_info=True)
            refreshed_state = {}

        if isinstance(refreshed_state, dict) and refreshed_state:
            cs.notify_state_changed(reason=f"action:{name}", payload=refreshed_state)

        self._send_json(200, {"ok": True, "result": result, "state": refreshed_state})

    def _reject_unsupported_method(self, *, head_only: bool = False) -> None:
        if not self._validate_host_and_origin(head_only=head_only):
            return
        self._send_json(405, {"ok": False, "error": "method_not_allowed"}, head_only=head_only)

    def do_OPTIONS(self) -> None:  # noqa: N802
        self._reject_unsupported_method()

    def do_HEAD(self) -> None:  # noqa: N802
        self._reject_unsupported_method(head_only=True)

    def do_PUT(self) -> None:  # noqa: N802
        self._reject_unsupported_method()

    def do_DELETE(self) -> None:  # noqa: N802
        self._reject_unsupported_method()

    def do_PATCH(self) -> None:  # noqa: N802
        self._reject_unsupported_method()


class ConsoleServer:
    """Loopback-only HTTP server exposing Session Console 4.0 to a local browser."""

    def __init__(
        self,
        *,
        host: str = DEFAULT_HOST,
        port: int = 0,
        project_path: str | None = None,
        token: str | None = None,
        poll_ms: int = DEFAULT_POLL_MS,
        dispatcher: Callable[[str, dict[str, Any]], Any] | None = None,
        state_provider: Callable[[str | None], dict[str, Any]] | None = None,
        sse_heartbeat_sec: float = SSE_HEARTBEAT_SEC,
        max_sse_subscribers: int = MAX_SSE_SUBSCRIBERS,
    ) -> None:
        self._host = _validate_bind_host(host)
        self._requested_port = _validate_port(port)
        self._port = self._requested_port
        self._project_path = _guard_optional_project_path(project_path)
        if token is None:
            self._token = secrets.token_urlsafe(24)
        else:
            if not isinstance(token, str) or not token.strip() or any(ord(c) < 0x20 for c in token):
                raise ValueError("token must be a non-empty string without control characters")
            self._token = token
        if isinstance(poll_ms, bool) or not isinstance(poll_ms, int) or poll_ms < 0:
            raise ValueError(f"poll_ms must be a non-negative integer, got {poll_ms!r}")
        if (
            isinstance(sse_heartbeat_sec, bool)
            or not isinstance(sse_heartbeat_sec, (int, float))
            or not math.isfinite(float(sse_heartbeat_sec))
            or float(sse_heartbeat_sec) <= 0.0
        ):
            raise ValueError(f"sse_heartbeat_sec must be a positive number, got {sse_heartbeat_sec!r}")
        if isinstance(max_sse_subscribers, bool) or not isinstance(max_sse_subscribers, int) or max_sse_subscribers < 1:
            raise ValueError(f"max_sse_subscribers must be an integer >= 1, got {max_sse_subscribers!r}")
        self._poll_ms = poll_ms
        self._sse_heartbeat_sec = float(sse_heartbeat_sec)
        self._max_sse_subscribers = max_sse_subscribers
        self._dispatcher = dispatcher
        self._state_provider = state_provider
        self._httpd: _LoopbackHTTPServer | None = None
        self._thread: threading.Thread | None = None
        self._watcher_thread: threading.Thread | None = None
        self._lifecycle_lock = threading.Lock()
        self._mcp_lock = threading.Lock()
        self._mcp_app: Any = None
        self._sse_lock = threading.Lock()
        self._sse_subscribers: dict[queue.Queue[dict[str, Any] | None], str | None] = {}
        self._sse_sockets: dict[queue.Queue[dict[str, Any] | None], socket.socket] = {}
        self._stop_event = threading.Event()
        self._last_fingerprint: str | None = None
        self._last_state_fp: str | None = None
        self._last_meters_fp: str | None = None
        self._watch_playing = False
        self._session_journal_ids: set[int] = set()

    @property
    def host(self) -> str:
        return self._host

    @property
    def port(self) -> int:
        return self._port

    @property
    def token(self) -> str:
        return self._token

    @property
    def poll_ms(self) -> int:
        return self._poll_ms

    @property
    def project_path(self) -> str | None:
        return self._project_path

    @property
    def url(self) -> str:
        return f"http://{self._host}:{self._port}/"

    @property
    def subscriber_count(self) -> int:
        with self._sse_lock:
            return len(self._sse_subscribers)

    @staticmethod
    def _split_fingerprint(fp: str) -> tuple[str, str]:
        if _FINGERPRINT_SPLIT in fp:
            s_fp, m_fp = fp.split(_FINGERPRINT_SPLIT, 1)
            return s_fp, m_fp
        return fp, ""

    def _sweep_dead_sse_subscribers_locked(self) -> int:
        """Remove SSE subscribers whose underlying peer sockets have already closed.

        Caller holds ``self._sse_lock``.
        """
        dead: list[queue.Queue[dict[str, Any] | None]] = []
        for q in list(self._sse_subscribers.keys()):
            sock = self._sse_sockets.get(q)
            if sock is not None and _is_socket_closed(sock):
                dead.append(q)
        for q in dead:
            self._sse_subscribers.pop(q, None)
            self._sse_sockets.pop(q, None)
            self._enqueue_subscriber(q, None)
        return len(dead)

    def _subscribe_sse(
        self,
        proj_path: str | None = None,
        *,
        conn: socket.socket | None = None,
    ) -> queue.Queue[dict[str, Any] | None] | None:
        with self._sse_lock:
            self._sweep_dead_sse_subscribers_locked()
            if self._stop_event.is_set() or len(self._sse_subscribers) >= self._max_sse_subscribers:
                return None
            need_fp = not self._sse_subscribers or self._last_fingerprint is None
        if need_fp:
            fp, live_probe = self._compute_state_fingerprint(probe_bridge=(self._state_provider is None))
            s_fp, m_fp = self._split_fingerprint(fp)
            with self._sse_lock:
                self._sweep_dead_sse_subscribers_locked()
                if self._stop_event.is_set() or len(self._sse_subscribers) >= self._max_sse_subscribers:
                    return None
                if not self._sse_subscribers or self._last_fingerprint is None:
                    self._last_fingerprint = fp
                    self._last_state_fp = s_fp
                    self._last_meters_fp = m_fp
                if live_probe is not None:
                    self._watch_playing = bool(
                        live_probe[0] and isinstance(live_probe[1], dict) and live_probe[1].get("is_playing")
                    )
                q: queue.Queue[dict[str, Any] | None] = queue.Queue(maxsize=32)
                self._sse_subscribers[q] = proj_path
                if conn is not None:
                    self._sse_sockets[q] = conn
                return q
        with self._sse_lock:
            self._sweep_dead_sse_subscribers_locked()
            if self._stop_event.is_set() or len(self._sse_subscribers) >= self._max_sse_subscribers:
                return None
            q = queue.Queue(maxsize=32)
            self._sse_subscribers[q] = proj_path
            if conn is not None:
                self._sse_sockets[q] = conn
            return q

    def _unsubscribe_sse(self, q: queue.Queue[dict[str, Any] | None]) -> None:
        with self._sse_lock:
            self._sse_subscribers.pop(q, None)
            self._sse_sockets.pop(q, None)

    def _enqueue_subscriber(
        self,
        q: queue.Queue[dict[str, Any] | None],
        item: dict[str, Any] | None,
    ) -> None:
        try:
            q.put_nowait(item)
        except queue.Full:
            try:
                q.get_nowait()
            except queue.Empty:
                pass
            try:
                q.put_nowait(item)
            except queue.Full:
                pass

    def notify_state_changed(
        self,
        reason: str = "update",
        payload: dict[str, Any] | None = None,
        *,
        _live_probe: tuple[bool, dict[str, Any] | None] | None = None,
    ) -> int:
        """Push a real-time SSE ``state`` update to all connected subscribers (<10 ms)."""
        with self._sse_lock:
            if isinstance(payload, dict) and isinstance(payload.get("transport"), dict) and "playing" in payload["transport"]:
                self._watch_playing = bool(payload["transport"]["playing"])
            subscribers = list(self._sse_subscribers.items())
        if not subscribers:
            return 0
        cached_by_key: dict[str | None, dict[str, Any]] = {}
        for q, sub_proj_path in subscribers:
            sub_key = _normalize_path_key(sub_proj_path) if sub_proj_path is not None else None
            if sub_key in cached_by_key:
                sub_state = cached_by_key[sub_key]
            elif isinstance(payload, dict) and _payload_matches_project(payload, sub_proj_path):
                sub_state = dict(payload)
                cached_by_key[sub_key] = sub_state
            else:
                try:
                    sub_state = (
                        collect_console_state(sub_proj_path, _live_probe=_live_probe)
                        if (self._state_provider is None and _live_probe is not None)
                        else self.get_state(sub_proj_path)
                    )
                except Exception:  # noqa: BLE001
                    log.debug("console_sse: get_state failed during notify", exc_info=True)
                    sub_state = {
                        "ok": True,
                        "resource_uri": session_console.CONSOLE_RESOURCE_URI,
                    }
                cached_by_key[sub_key] = sub_state
            event_item: dict[str, Any] = {
                "event": "state",
                "reason": str(reason or "update"),
                "state": sub_state,
            }
            self._enqueue_subscriber(q, event_item)
        return len(subscribers)

    def notify_meters_changed(
        self,
        live_probe: tuple[bool, dict[str, Any] | None] | None,
    ) -> int:
        """Push a lightweight ``event: meters`` delta frame (ONLY transport + peaks).

        Performs zero `.flp` hashing, zero disk state file re-reads, and zero
        base64 `ab_audio` re-transmission.
        """
        with self._sse_lock:
            subscribers = list(self._sse_subscribers.keys())
        if not subscribers:
            return 0
        delta = _build_live_meters_delta(live_probe)
        event_item: dict[str, Any] = {
            "event": "meters",
            "reason": "meters",
            "state": delta,
        }
        for q in subscribers:
            self._enqueue_subscriber(q, event_item)
        return len(subscribers)

    def _compute_state_fingerprint(
        self,
        *,
        probe_bridge: bool = False,
    ) -> tuple[str, tuple[bool, dict[str, Any] | None] | None]:
        """Lightweight split ``state_fp \\x1f meters_fp`` fingerprint without disk reads or SHA-256."""
        state_parts: list[str] = [_in_memory_telemetry_sig()]
        try:
            from . import state_store

            if state_store.env_requests_persistence():
                sdir = state_store.state_dir().expanduser()
                if sdir.is_dir():
                    stats: list[str] = []
                    with os.scandir(sdir) as it:
                        for entry in it:
                            if entry.is_file(follow_symlinks=False):
                                st = entry.stat(follow_symlinks=False)
                                stats.append(f"{entry.name}:{st.st_mtime_ns}:{st.st_size}")
                    stats.sort()
                    state_parts.append("|".join(stats))
        except Exception:  # noqa: BLE001
            pass

        # Stat subscribed `.flp` files + version manifests (zero SHA-256 hashing).
        with self._sse_lock:
            proj_paths = {p for p in self._sse_subscribers.values() if isinstance(p, str) and p}
        if self._project_path:
            proj_paths.add(self._project_path)
        if proj_paths:
            proj_stats: list[str] = []
            for pp in sorted(proj_paths):
                try:
                    st_p = os.stat(pp)
                    proj_stats.append(f"p:{pp}:{st_p.st_mtime_ns}:{st_p.st_size}")
                except OSError:
                    proj_stats.append(f"p:{pp}:missing")
                try:
                    p_obj = Path(pp)
                    manifest = p_obj.parent / ".flmcp" / "versions" / p_obj.stem / "manifest.json"
                    st_m = os.stat(manifest)
                    proj_stats.append(f"m:{st_m.st_mtime_ns}:{st_m.st_size}")
                except OSError:
                    pass
            state_parts.append("|".join(proj_stats))

        meters_fp = ""
        live_probe: tuple[bool, dict[str, Any] | None] | None = None
        if probe_bridge:
            connected, live = _probe_live_bridge_metadata(timeout=min(0.35, _LIVE_BRIDGE_PROBE_TIMEOUT_SEC))
            live_probe = (connected, live)
            if connected and isinstance(live, dict):
                state_parts.append(
                    f"b:1:{live.get('title') or ''}:{live.get('has_unsaved_changes')}"
                )
                is_playing = bool(live.get("is_playing", False))
                pl = _linear_peak_to_dbfs(live.get("peak_l"), allow_silent_floor=is_playing)
                pr = _linear_peak_to_dbfs(live.get("peak_r"), allow_silent_floor=is_playing)
                bar_val = live.get("bar") if live.get("bar") is not None else live.get("song_pos_bars")
                meters_sig = {
                    "p": is_playing,
                    "r": bool(live.get("is_recording", False)),
                    "b": bar_val,
                    "sb": live.get("song_pos_bars"),
                    "sp": live.get("song_pos"),
                    "pos": live.get("position"),
                    "t": live.get("time_str") or "",
                    "bpm": live.get("tempo") if live.get("tempo") is not None else live.get("bpm"),
                    "pl": round(pl, 1) if pl is not None else None,
                    "pr": round(pr, 1) if pr is not None else None,
                }
                meters_fp = json.dumps(meters_sig, sort_keys=True, default=str, separators=(",", ":"))
            else:
                state_parts.append(f"b:0:{connected}")
        state_fp = "#".join(state_parts)
        return f"{state_fp}{_FINGERPRINT_SPLIT}{meters_fp}", live_probe

    def _next_watch_interval(self, *, playing: bool, probe_bridge: bool) -> float:
        """Adaptive poll interval: ~200 ms while FL transport plays, 1000 ms while idle/disconnected."""
        if not probe_bridge:
            return SSE_WATCH_POLL_SEC
        target = SSE_WATCH_PLAYING_POLL_SEC if playing else SSE_WATCH_IDLE_POLL_SEC
        if SSE_WATCH_POLL_SEC != _DEFAULT_SSE_WATCH_POLL_SEC:
            return min(SSE_WATCH_POLL_SEC, target)
        return target

    def _watch_state_loop(self) -> None:
        while True:
            with self._sse_lock:
                has_subs = bool(self._sse_subscribers)
                playing = self._watch_playing and has_subs
            interval = self._next_watch_interval(
                playing=playing,
                probe_bridge=(self._state_provider is None),
            )
            if self._stop_event.wait(interval):
                break
            with self._sse_lock:
                has_subs = bool(self._sse_subscribers)
            if not has_subs:
                with self._sse_lock:
                    self._watch_playing = False
                continue
            probe_bridge = self._state_provider is None
            fp, live_probe = self._compute_state_fingerprint(probe_bridge=probe_bridge)
            s_fp, m_fp = self._split_fingerprint(fp)
            next_playing = bool(
                probe_bridge
                and live_probe is not None
                and live_probe[0]
                and isinstance(live_probe[1], dict)
                and live_probe[1].get("is_playing")
            )
            state_changed = False
            meters_changed = False
            with self._sse_lock:
                self._watch_playing = next_playing
                if self._last_fingerprint is None:
                    self._last_fingerprint = fp
                    self._last_state_fp = s_fp
                    self._last_meters_fp = m_fp
                else:
                    if self._last_state_fp is None:
                        self._last_state_fp, self._last_meters_fp = self._split_fingerprint(self._last_fingerprint)
                    if s_fp != self._last_state_fp:
                        self._last_fingerprint = fp
                        self._last_state_fp = s_fp
                        self._last_meters_fp = m_fp
                        state_changed = True
                    elif m_fp != self._last_meters_fp:
                        self._last_fingerprint = fp
                        self._last_meters_fp = m_fp
                        meters_changed = True
            if state_changed:
                self.notify_state_changed("state_changed", _live_probe=live_probe)
            elif meters_changed:
                self.notify_meters_changed(live_probe)

    def start(self) -> None:
        with self._lifecycle_lock:
            if self._httpd is not None:
                return
            self._stop_event.clear()
            initial_fp, _ = self._compute_state_fingerprint(probe_bridge=False)
            s_fp, m_fp = self._split_fingerprint(initial_fp)
            with self._sse_lock:
                self._last_fingerprint = initial_fp
                self._last_state_fp = s_fp
                self._last_meters_fp = m_fp
            httpd = _LoopbackHTTPServer((self._host, self._requested_port), _ConsoleRequestHandler, self)
            self._port = int(httpd.server_address[1])
            thread = threading.Thread(
                target=httpd.serve_forever,
                kwargs={"poll_interval": 0.1},
                name=f"flmcp-console-{self._port}",
                daemon=True,
            )
            watcher = threading.Thread(
                target=self._watch_state_loop,
                name=f"flmcp-console-watch-{self._port}",
                daemon=True,
            )
            self._httpd = httpd
            self._thread = thread
            self._watcher_thread = watcher
            thread.start()
            watcher.start()
            log.info("fLMCP Session Console listening on %s", self.url)

    def stop(self) -> None:
        with self._lifecycle_lock:
            httpd = self._httpd
            thread = self._thread
            watcher = self._watcher_thread
            self._httpd = None
            self._thread = None
            self._watcher_thread = None
            self._stop_event.set()
        with self._sse_lock:
            for q in list(self._sse_subscribers.keys()):
                self._enqueue_subscriber(q, None)
            self._sse_sockets.clear()
        if watcher is not None and watcher.is_alive():
            watcher.join(timeout=1.0)
        if httpd is not None:
            try:
                httpd.shutdown()
            finally:
                httpd.server_close()
        if thread is not None and thread.is_alive():
            thread.join(timeout=5.0)

    def __enter__(self) -> ConsoleServer:
        self.start()
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.stop()

    def get_state(self, project_path: str | None = None) -> dict[str, Any]:
        provider = self._state_provider or collect_console_state
        state = provider(project_path)
        if not isinstance(state, dict):
            return {"ok": True, "resource_uri": session_console.CONSOLE_RESOURCE_URI, "mode": "flat"}
        return state

    def _get_mcp_app(self) -> Any:
        if self._mcp_app is not None:
            return self._mcp_app
        from . import server as server_mod

        self._mcp_app = server_mod.build_app(toolsets="all")
        return self._mcp_app

    def _resolve_console_journal(self) -> Any:
        from . import action_journal

        path, max_age_sec = _resolve_console_journal_path()
        if path is not None:
            journal = action_journal.ActionJournal(persist_path=path, max_age_sec=max_age_sec)
            if self._session_journal_ids:
                with journal._lock:
                    for entry in journal._entries:
                        if entry.id in self._session_journal_ids:
                            entry.from_prior_session = False
            return journal
        return action_journal.get_journal()

    def _record_console_action(
        self,
        tool: str,
        args: dict[str, Any],
        *,
        result: Any = None,
        ok: bool = True,
        error: str | None = None,
    ) -> None:
        if tool not in _JOURNALED_DIRECT_TOOLS:
            return
        try:
            journal = self._resolve_console_journal()
            entry = journal.record(tool, args, result=result, ok=ok, error=error)
            if entry is not None:
                self._session_journal_ids.add(entry.id)
        except Exception:  # noqa: BLE001
            log.debug("console journal record failed for %s", tool, exc_info=True)

    def _dispatch_journal_direct(self, flat_name: str, flat_args: dict[str, Any]) -> dict[str, Any]:
        """Dispatch `fl_history` / `fl_rollback` directly (persisted cross-process journal or in-memory)."""
        journal = self._resolve_console_journal()
        if flat_name == "fl_history":
            limit = flat_args.get("limit", 25)
            if isinstance(limit, bool) or not isinstance(limit, int) or limit < 1:
                raise ValueError("limit must be an integer >= 1")
            return journal.history(
                limit=limit,
                include_failed=bool(flat_args.get("include_failed", True)),
                include_rolled_back=bool(flat_args.get("include_rolled_back", True)),
                tool_prefix=flat_args.get("tool_prefix"),
            )

        steps = flat_args.get("steps", 1)
        allow_global = flat_args.get("allow_global_undo") is True
        if "allow_prior_session" in flat_args:
            allow_prior = bool(flat_args["allow_prior_session"])
        else:
            # NEVER silently auto-elevate allow_prior_session=True when allow_global_undo=True;
            # prior-session global FL Undo requires explicit caller opt-in.
            # Only auto-elevate non-global-undo (scoped checkpoint / exact inverse) entries
            # for single-step Undo.
            allow_prior = False
            if steps == 1 and not allow_global:
                with journal._lock:
                    journal._prune_expired_locked()
                    top = next(
                        (
                            entry
                            for entry in reversed(journal._entries)
                            if not entry.rolled_back
                            and entry.strategy != "noop"
                            and (entry.ok or entry.strategy == "checkpoint")
                        ),
                        None,
                    )
                if top is not None and top.from_prior_session and top.strategy in {"checkpoint", "inverse"}:
                    allow_prior = True

        is_dry_run = bool(flat_args.get("dry_run", True))
        res = journal.rollback(
            steps=steps,
            dry_run=is_dry_run,
            allow_fl_undo=bool(flat_args.get("allow_fl_undo", True)),
            allow_global_undo=allow_global,
            allow_prior_session=allow_prior,
            skip_blocked=bool(flat_args.get("skip_blocked", False)),
        )
        if not is_dry_run:
            _invalidate_mixer_cache()
        return res

    def _resolve_direct_project_path(
        self,
        flat_args: dict[str, Any],
        *,
        mode: Literal["read", "write"] = "read",
    ) -> tuple[str | None, dict[str, Any] | None]:
        raw_path = next(
            (flat_args[k] for k in _PATH_ALIAS_KEYS if isinstance(flat_args.get(k), str) and flat_args[k].strip()),
            None,
        )
        if raw_path is None:
            raw_path = self._project_path
        if raw_path is not None:
            guarded = _guard_optional_project_path(
                raw_path, require_flp=True, mode=mode, max_bytes=MAX_FLP_FILE_BYTES,
            )
            return guarded, None
        from . import fl_windows, flp_transaction, project_sync

        title_fn = getattr(fl_windows, "fl_main_window_title", None)
        try:
            title = title_fn() if callable(title_fn) else None
        except Exception:  # noqa: BLE001
            title = None
        resolved = flp_transaction.resolve_live_project_path(window_title=str(title or ""))
        if resolved.get("ok") and resolved.get("path"):
            guarded = _guard_optional_project_path(
                resolved["path"], require_flp=True, mode=mode, max_bytes=MAX_FLP_FILE_BYTES,
            )
            return guarded, None
        running = bool(project_sync._is_fl_running()) if hasattr(project_sync, "_is_fl_running") else False
        return None, {
            "ok": False,
            "state": "fl_closed" if not running else "missing",
            "project_path": None,
            "fl_running": running,
            "needs_reload": False,
            "safe_to_edit_offline": False,
            "safe_to_render_cli": False,
            "error": resolved.get("error") or ("fl_closed" if not running else "unsaved_project"),
            "hint": resolved.get("hint")
            or "Pass `project_path` explicitly (path to the saved `.flp`) or save the project in FL Studio first.",
        }

    def _cancel_job_safe(self, job_id: str) -> dict[str, Any]:
        """Cancel an active job without ever instantiating `job_manager.get_job_manager()`.

        For an active in-process job owned by an existing manager, runs its cancel hooks;
        otherwise writes a targeted ``cancel_requested: True`` flag on ``job_id`` inside
        ``jobs.json`` via ``state_store.update_state`` without touching any peer job status.
        """
        from . import job_manager, state_store

        existing_mgr = job_manager._default
        if existing_mgr is not None and not bool(getattr(existing_mgr, "_closed", False)):
            owned_local = False
            with existing_mgr._lock:
                local_job = existing_mgr._jobs.get(job_id)
                if local_job is not None and not local_job.read_only:
                    owned_local = True
            if owned_local:
                job = existing_mgr.cancel(job_id)
                out: dict[str, Any] = {
                    "ok": bool(job.get("ok")),
                    "job_id": job_id,
                    "status": "cancelling" if (job.get("ok") and not job.get("done")) else str(job.get("status") or ""),
                    "cancel_requested": bool(job.get("cancel_requested", False)),
                    "job": job,
                    "jobs": _collect_jobs(limit=15),
                }
                if not job.get("ok") and job.get("reason"):
                    out["reason"] = job["reason"]
                return out

        if state_store.env_requests_persistence():
            outcome: dict[str, Any] = {"state": "not_found", "row": None}

            def _mark_cancel(disk: dict[str, Any] | None) -> dict[str, Any] | None:
                if not isinstance(disk, dict) or not isinstance(disk.get("jobs"), list):
                    outcome["state"] = "not_found"
                    return None
                rows = [copy.deepcopy(r) if isinstance(r, dict) else r for r in disk["jobs"]]
                for row in rows:
                    if not isinstance(row, dict) or row.get("job_id") != job_id:
                        continue
                    status = str(row.get("status") or "")
                    if status in job_manager.FINISHED_STATES:
                        outcome["state"] = "finished"
                        outcome["row"] = dict(row)
                        return None
                    row["cancel_requested"] = True
                    row["message"] = "cancelling"
                    row["updated_at"] = time.time()
                    outcome["state"] = "cancelling"
                    outcome["row"] = dict(row)
                    updated_doc = dict(disk)
                    updated_doc["jobs"] = rows
                    return updated_doc
                outcome["state"] = "not_found"
                return None

            state_store.update_state(job_manager._JOBS_STATE_NAMESPACE, _mark_cancel)
            jobs_list = _collect_jobs(limit=15)
            matched = next((j for j in jobs_list if j.get("job_id") == job_id), None)

            if outcome["state"] == "cancelling":
                job_snap = dict(matched) if isinstance(matched, dict) else {
                    "job_id": job_id,
                    "status": str((outcome["row"] or {}).get("status") or job_manager.RUNNING),
                    "cancel_requested": True,
                    "message": "cancelling",
                }
                job_snap["ok"] = True
                job_snap["cancel_requested"] = True
                return {
                    "ok": True,
                    "job_id": job_id,
                    "status": "cancelling",
                    "cancel_requested": True,
                    "job": job_snap,
                    "jobs": jobs_list,
                }
            if outcome["state"] == "finished":
                fin_status = str((outcome["row"] or {}).get("status") or "")
                job_snap = dict(matched) if isinstance(matched, dict) else {
                    "job_id": job_id,
                    "status": fin_status,
                    "done": True,
                }
                job_snap["ok"] = False
                return {
                    "ok": False,
                    "job_id": job_id,
                    "status": fin_status,
                    "reason": f"job already {fin_status}",
                    "job": job_snap,
                    "jobs": jobs_list,
                }

        return {
            "ok": False,
            "job_id": job_id,
            "error": "job_not_found",
            "reason": f"unknown job id {job_id!r}",
            "jobs": _collect_jobs(limit=15),
        }

    def _dispatch_direct(self, flat_name: str, flat_args: dict[str, Any]) -> dict[str, Any]:
        """Fast direct dispatch for allowlisted Session Console actions without `build_app(toolsets='all')`."""
        from .protocol import RPCError

        try:
            if flat_name == "transport_play":
                from .bridge_client import get_client

                res = get_client().call("transport.start")
                return res if isinstance(res, dict) else {"ok": True, "result": res}

            if flat_name == "transport_stop":
                from .bridge_client import get_client

                res = get_client().call("transport.stop")
                return res if isinstance(res, dict) else {"ok": True, "result": res}

            if flat_name == "project_save":
                from .bridge_client import get_client

                res = get_client().call("project.save")
                out = res if isinstance(res, dict) else {"ok": True, "result": res}
                if out.get("ok") is not False:
                    saved_path = out.get("path") or out.get("project_path") or self._project_path
                    if isinstance(saved_path, str) and saved_path.lower().endswith(".flp"):
                        try:
                            from . import project_sync

                            project_sync.record_live_baseline(saved_path, source="project_save")
                            session_console.record_sync_state(project_sync.get_sync_status(saved_path))
                        except Exception:  # noqa: BLE001
                            log.debug("console direct save: sync baseline update skipped", exc_info=True)
                return out

            if flat_name == "mixer_mute":
                from .bridge_client import get_client

                client = get_client()
                tr = int(flat_args["track"])
                prev_muted: bool | None = None
                try:
                    pre = client.call("mixer.trackInfo", track=tr)
                    if isinstance(pre, dict) and isinstance(pre.get("is_muted"), bool):
                        prev_muted = pre["is_muted"]
                except Exception:  # noqa: BLE001
                    log.debug("console mixer_mute: pre-edit trackInfo skipped", exc_info=True)
                res = client.call("mixer.mute", track=tr, muted=bool(flat_args["muted"]))
                _invalidate_mixer_cache()
                out = dict(res) if isinstance(res, dict) else {"ok": True, "result": res}
                if prev_muted is not None and "previous_muted" not in out:
                    out["previous_muted"] = prev_muted
                self._record_console_action(flat_name, flat_args, result=out, ok=out.get("ok") is not False)
                return out

            if flat_name == "mixer_solo":
                from .bridge_client import get_client

                client = get_client()
                tr = int(flat_args["track"])
                prev_solo: bool | None = None
                try:
                    pre = client.call("mixer.trackInfo", track=tr)
                    if isinstance(pre, dict) and isinstance(pre.get("is_solo"), bool):
                        prev_solo = pre["is_solo"]
                except Exception:  # noqa: BLE001
                    log.debug("console mixer_solo: pre-edit trackInfo skipped", exc_info=True)
                res = client.call("mixer.solo", track=tr, solo=bool(flat_args["solo"]))
                _invalidate_mixer_cache()
                out = dict(res) if isinstance(res, dict) else {"ok": True, "result": res}
                if prev_solo is not None and "previous_solo" not in out:
                    out["previous_solo"] = prev_solo
                self._record_console_action(flat_name, flat_args, result=out, ok=out.get("ok") is not False)
                return out

            if flat_name == "mixer_set_volume_db":
                from .bridge_client import get_client

                client = get_client()
                tr = int(flat_args["track"])
                db_val = float(flat_args["db"])
                prev_db: float | None = None
                try:
                    pre = client.call("mixer.trackInfo", track=tr)
                    if isinstance(pre, dict):
                        prev_db = _safe_finite_float(pre.get("volume_db"))
                except Exception:  # noqa: BLE001
                    log.debug("console mixer_set_volume_db: pre-edit trackInfo skipped", exc_info=True)
                res = client.call("mixer.setVolumeDb", track=tr, db=db_val)
                _invalidate_mixer_cache()
                out: dict[str, Any] = dict(res) if isinstance(res, dict) else {"ok": True, "track": tr, "db": db_val}
                if isinstance(res, dict):
                    try:
                        info = client.call("mixer.trackInfo", track=int(res.get("track", tr)))
                        if isinstance(info, dict) and info:
                            out = dict(info)
                            out["clamped"] = bool(res.get("clamped", False))
                    except Exception:  # noqa: BLE001
                        log.debug("console mixer_set_volume_db: trackInfo readback skipped", exc_info=True)
                if prev_db is not None and "previous_db" not in out:
                    out["previous_db"] = prev_db
                self._record_console_action(flat_name, flat_args, result=out, ok=out.get("ok") is not False)
                return out

            if flat_name == "fl_setup":
                from . import setup_service

                if flat_args.get("action") != "self_test":
                    raise ValueError("Only action='self_test' is allowed from Session Console")
                st_res = setup_service.setup_self_test(
                    test_audio_loopback=bool(flat_args.get("test_audio_loopback", False)),
                )
                if isinstance(st_res, dict):
                    health_snap = _health_from_self_test(st_res)
                    with _HEALTH_CACHE_LOCK:
                        global _HEALTH_CACHE
                        _HEALTH_CACHE = (
                            time.monotonic(),
                            bool(health_snap.get("bridge_online")),
                            _HEALTH_SELFTEST_TTL_SEC,
                            copy.deepcopy(health_snap),
                        )
                    return {**st_res, "health": health_snap}
                return {"ok": True, "result": st_res}

            if flat_name in ("fl_history", "fl_rollback"):
                return self._dispatch_journal_direct(flat_name, flat_args)

            if flat_name == "fl_job_list":
                include_finished = bool(flat_args.get("include_finished", True))
                raw_limit = flat_args.get("limit", 20)
                if isinstance(raw_limit, bool) or not isinstance(raw_limit, int) or not (1 <= raw_limit <= 200):
                    raise ValueError("limit must be an integer between 1 and 200")
                all_jobs = _collect_jobs(limit=200)
                active_count = sum(1 for j in all_jobs if not j.get("done"))
                filtered = all_jobs if include_finished else [j for j in all_jobs if not j.get("done")]
                jobs = filtered[:raw_limit]
                return {"ok": True, "count": len(jobs), "active_count": active_count, "jobs": jobs}

            if flat_name == "fl_job_cancel":
                job_id = flat_args.get("job_id")
                if not isinstance(job_id, str) or not job_id.strip():
                    raise ValueError("job_id must be a non-empty string")
                return self._cancel_job_safe(job_id.strip())

            if flat_name in ("fl_take_list", "fl_take_keep", "fl_take_discard"):
                from . import state_store, variations

                store = (
                    variations.TakesStore(persist=True)
                    if state_store.env_requests_persistence()
                    else variations.get_takes_store()
                )
                if flat_name == "fl_take_list":
                    batch_id = flat_args.get("batch_id")
                    if batch_id is not None and not isinstance(batch_id, str):
                        raise ValueError("batch_id must be a string or None")
                    include_resolved = bool(flat_args.get("include_resolved", False))
                    takes = store.list_takes(batch_id=batch_id, include_resolved=include_resolved)
                    return {"ok": True, "count": len(takes), "takes": takes}

                take_id = flat_args.get("take_id")
                if not isinstance(take_id, str) or not take_id.strip():
                    raise ValueError("take_id must be a non-empty string")
                try:
                    from .bridge_client import get_client

                    cand = get_client()
                    is_conn = getattr(cand, "is_connected", None)
                    bridge: Any = (
                        cand
                        if callable(getattr(cand, "call", None)) and (not callable(is_conn) or bool(is_conn()))
                        else None
                    )
                except Exception:  # noqa: BLE001
                    bridge = None

                if flat_name == "fl_take_keep":
                    discard_others = bool(flat_args.get("discard_others", True))
                    raw_flp = flat_args.get("flp_path")
                    flp_path = _guard_optional_project_path(
                        raw_flp, require_flp=True, mode="write", max_bytes=MAX_FLP_FILE_BYTES,
                    )
                    if flp_path is not None:
                        _guard_take_memory_sidecar(flp_path, pinned_project_path=self._project_path)
                    res = store.keep_take(
                        take_id,
                        call_bridge=bridge,
                        discard_others=discard_others,
                        flp_path=flp_path,
                    )
                    bridge_errors = list(res.get("bridge_errors") or [])
                    fl_applied = bool(res.get("applied")) and not bridge_errors
                    out = {**res, "ok": True, "fl_applied": fl_applied, "bridge_errors": bridge_errors}
                    if bridge is None:
                        if not bridge_errors:
                            bridge_errors.append("FL Studio bridge offline")
                            out["bridge_errors"] = bridge_errors
                        out["hint"] = (
                            "The take is resolved in the takes store, but FL Studio's bridge isn't available, so "
                            "nothing changed in FL."
                        )
                    elif bridge_errors:
                        out["hint"] = (
                            "The take is kept, but FL Studio did not apply it. Check fl_ping, then "
                            "select the pattern or restore the snapshot by hand."
                        )
                    elif not fl_applied:
                        out["hint"] = (
                            "The take is kept in the takes store, but had no live FL pattern/snapshot target to apply."
                        )
                    out["takes"] = _normalize_console_takes_readonly(store.console_takes_payload())
                    self._record_console_action(flat_name, flat_args, result=out, ok=True)
                    return out

                res = store.discard_take(take_id, call_bridge=bridge)
                bridge_errors = list(res.get("bridge_errors") or [])
                fl_applied = (res.get("cleared_pattern") is not None) and not bridge_errors
                out = {**res, "ok": True, "fl_applied": fl_applied, "bridge_errors": bridge_errors}
                if bridge is None:
                    if not bridge_errors:
                        bridge_errors.append("FL Studio bridge offline")
                        out["bridge_errors"] = bridge_errors
                    out["hint"] = (
                        "The take is resolved in the takes store, but FL Studio's bridge isn't available, so "
                        "nothing changed in FL."
                    )
                elif bridge_errors:
                    out["hint"] = (
                        "The take is discarded, but FL Studio did not clear its pattern. Check "
                        "fl_ping, then clear the pattern by hand."
                    )
                elif not fl_applied:
                    out["hint"] = (
                        "The take is discarded in the takes store, but had no live FL pattern to clear."
                    )
                out["takes"] = _normalize_console_takes_readonly(store.console_takes_payload())
                self._record_console_action(flat_name, flat_args, result=out, ok=True)
                return out

            if flat_name == "project_sync_status":
                from . import project_sync

                resolved, err = self._resolve_direct_project_path(flat_args, mode="read")
                if err is not None:
                    return err
                assert resolved is not None
                status = project_sync.get_sync_status(resolved)
                session_console.record_sync_state(status)
                return status

            if flat_name == "project_sync_handoff":
                from . import project_sync

                norm_mode = str(flat_args.get("mode") or "status").strip().lower()
                resolved, err = self._resolve_direct_project_path(flat_args, mode="read")
                if err is not None:
                    return err
                assert resolved is not None
                if norm_mode == "status":
                    status = project_sync.get_sync_status(resolved)
                    session_console.record_sync_state(status)
                    return status
                if norm_mode == "reload_after_edit":
                    res = project_sync.execute_reload_handoff(resolved, allow_restart=False)
                    if isinstance(res.get("sync"), dict):
                        session_console.record_sync_state(res["sync"])
                    return res
                project_sync.mark_reloaded(resolved)
                status = project_sync.get_sync_status(resolved)
                session_console.record_sync_state(status)
                return {"ok": True, "reloaded": True, "sync": status}

            if flat_name == "project_version_diff":
                from . import flp_transaction

                resolved, err = self._resolve_direct_project_path(flat_args, mode="read")
                if err is not None:
                    return err
                assert resolved is not None
                version_a = flat_args.get("version_a")
                version_b = flat_args.get("version_b")
                if not isinstance(version_a, str) or not version_a.strip():
                    raise ValueError("version_a must be a non-empty string")
                if not isinstance(version_b, str) or not version_b.strip():
                    raise ValueError("version_b must be a non-empty string")
                return flp_transaction.FlpTransactionManager(persist_pending=False).diff_versions(
                    resolved, version_a, version_b,
                )

            if flat_name == "project_version_rollback":
                from . import flp_transaction, project_sync
                from .tools import project as project_tools

                if flat_args.get("reopen"):
                    raise ValueError("reopen=True is not permitted from Session Console HTTP actions")
                resolved, err = self._resolve_direct_project_path(flat_args, mode="write")
                if err is not None:
                    return err
                assert resolved is not None
                version_id = flat_args.get("version_id")
                if not isinstance(version_id, str) or not version_id.strip():
                    raise ValueError("version_id must be a non-empty string")
                mgr = flp_transaction.FlpTransactionManager(persist_pending=False)
                res = mgr.rollback(
                    resolved,
                    version_id,
                    check_changed_fn=project_tools._changed_flag_check(),
                    reopen_fn=None,
                )
                if isinstance(res, dict) and res.get("ok"):
                    rb_path = res.get("path") or resolved
                    ver_label = res.get("version_id") or version_id
                    project_sync.record_disk_commit(
                        rb_path,
                        version_id=res.get("version_id"),
                        summary=f"Rolled back to {ver_label}",
                        source="version_rollback",
                    )
                    session_console.record_sync_state(project_sync.get_sync_status(rb_path))
                self._record_console_action(
                    flat_name,
                    flat_args,
                    result=res,
                    ok=bool(isinstance(res, dict) and res.get("ok")),
                )
                return res

            if flat_name == "plugin_patch_morph":
                from . import sound_design
                from .bridge_client import get_client

                snapshot_a = flat_args.get("snapshot_a")
                snapshot_b = flat_args.get("snapshot_b")
                if not snapshot_a or not snapshot_b:
                    raise ValueError("Provide both `snapshot_a` and `snapshot_b` when action='morph'")
                index = int(flat_args.get("index", 0))
                slot = int(flat_args.get("slot", -1))
                location = str(flat_args.get("location", "channel"))
                t_val = float(flat_args.get("t", flat_args.get("alpha", 0.5)))
                dry_run = bool(flat_args.get("dry_run", True))
                lock_groups = flat_args.get("lock_groups")

                sa = sound_design.load_patch_snapshot(str(snapshot_a))
                sb = sound_design.load_patch_snapshot(str(snapshot_b))
                client = get_client()
                live_resp = client.call("plugins.name", index=index, slot=slot, location=location)
                live_name = str(live_resp.get("name") or "").strip() if isinstance(live_resp, dict) else ""
                if (isinstance(live_resp, dict) and live_resp.get("ok") is False) or not live_name:
                    err_msg = live_resp.get("error") if isinstance(live_resp, dict) else None
                    raise ValueError(err_msg or f"No plugin loaded at {location} index={index} slot={slot}")
                if sa.get("plugin") and live_name.casefold() != str(sa["plugin"]).casefold():
                    raise ValueError(
                        f"Target plugin mismatch: snapshots are for {sa['plugin']!r}, "
                        f"but {location} index={index} slot={slot} hosts {live_name!r}."
                    )
                plan = sound_design.plan_morph_patches(sa, sb, t=t_val, lock_groups=lock_groups)
                if dry_run or not plan["changes"]:
                    return {**plan, "dry_run": dry_run, "action": "morph"}
                client.call("project.saveUndo", name=f"fLMCP morph {snapshot_a}->{snapshot_b} ({t_val:.2f})")
                applied = sound_design.apply_param_changes(
                    client, index=index, slot=slot, location=location, changes=plan["changes"],
                )
                out = {
                    **plan,
                    "ok": all(r["ok"] for r in applied),
                    "dry_run": False,
                    "action": "morph",
                    "applied_count": len(applied),
                    "applied": applied,
                }
                self._record_console_action(flat_name, flat_args, result=out, ok=bool(out["ok"]))
                return out
        except RPCError as exc:
            if not (flat_name == "plugin_patch_morph" and flat_args.get("dry_run", True) is True):
                self._record_console_action(flat_name, flat_args, ok=False, error=str(exc))
            raise ValueError(str(exc)) from exc
        except Exception as exc:
            if flat_name in _JOURNALED_DIRECT_TOOLS and not (
                flat_name == "plugin_patch_morph" and flat_args.get("dry_run", True) is True
            ):
                self._record_console_action(flat_name, flat_args, ok=False, error=str(exc))
            raise

        raise ValueError(f"Unsupported direct console action {flat_name!r}")

    def _default_dispatch(self, name: str, arguments: dict[str, Any]) -> Any:
        flat_name, flat_args = _resolve_flat_call(name, arguments)
        if self._project_path is not None and flat_name in _PROJECT_SCOPED_TOOLS:
            has_any_path = any(
                isinstance(flat_args.get(k), str) and str(flat_args.get(k)).strip()
                for k in _PATH_ALIAS_KEYS
            )
            if not has_any_path:
                flat_args["project_path"] = self._project_path

        with self._mcp_lock:
            return self._dispatch_direct(flat_name, flat_args)

    def dispatch(self, name: str, arguments: dict[str, Any]) -> Any:
        """Dispatch an allowlisted Session Console action."""
        validated = _validate_and_sanitize_action(name, arguments, pinned_project_path=self._project_path)
        if validated is None:
            raise ValueError(f"Action {name!r} is not allowed in Session Console")
        sanitized_arguments, _action_project_path = validated
        if self._dispatcher is not None:
            return self._dispatcher(name, sanitized_arguments)
        return self._default_dispatch(name, sanitized_arguments)


def serve_console(
    *,
    port: int = 0,
    project_path: str | None = None,
    open_browser: bool = True,
    stop_event: threading.Event | None = None,
) -> None:
    """Run the standalone loopback Session Console until interrupted (or ``stop_event`` is set)."""
    from . import state_store

    set_default_persist = state_store.PERSIST_STATE_ENV not in os.environ
    if set_default_persist:
        os.environ[state_store.PERSIST_STATE_ENV] = "1"
    waiter = stop_event if stop_event is not None else threading.Event()
    try:
        with ConsoleServer(port=port, project_path=project_path) as srv:
            print(f"fLMCP Session Console running at {srv.url}", flush=True)
            print("Press Ctrl+C to stop.", flush=True)
            if open_browser:
                try:
                    webbrowser.open(srv.url)
                except Exception:  # noqa: BLE001
                    log.debug("Could not open browser for %s", srv.url, exc_info=True)
            try:
                while not waiter.wait(0.25):
                    pass
            except KeyboardInterrupt:
                pass
    finally:
        if set_default_persist:
            os.environ.pop(state_store.PERSIST_STATE_ENV, None)


__all__ = [
    "ALLOWED_COMPACT_ACTIONS",
    "ALLOWED_FLAT_TOOLS",
    "ConsoleServer",
    "DEFAULT_HOST",
    "DEFAULT_POLL_MS",
    "MAX_BODY_BYTES",
    "MAX_SSE_SUBSCRIBERS",
    "SSE_EVENTS_PATH",
    "SSE_TOKEN_COOKIE",
    "TOKEN_HEADER",
    "collect_console_state",
    "is_action_allowed",
    "serve_console",
]
