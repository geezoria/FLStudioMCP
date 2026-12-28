"""Synchronous file client for the fLMCP controller."""

from __future__ import annotations

import errno
import json
import logging
import math
import os
import threading
import time
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import Any

from . import paths
from .file_bridge import guard_piano_roll_actions
from .midi_wake import CoreMidiVirtualSource, _WinMMWakeSender, find_wake_sender
from .protocol import (
    COMMAND_NAME,
    HEARTBEAT_NAME,
    LOCK_NAME,
    MAX_BATCH_ACTIONS,
    PROTOCOL,
    RESPONSE_NAME,
    CommandNotRun,
    RPCError,
    encode_command,
)

log = logging.getLogger("fl_studio_mcp.bridge")

POLL_INITIAL = 0.002
POLL_MID = 0.005
POLL_INTERVAL = 0.008
POLL_FAST_WINDOW = 0.050
POLL_MID_WINDOW = 0.200
HEARTBEAT_MAX_AGE = 5.0
WAKE_PROBE_TIMEOUT = 0.20
WAKE_RETRY_INTERVAL = 0.10
AUTOMATION_WAKE_INTERVAL = 0.02
AUTOMATION_START_GRACE = 1.0  # arming settle time plus one heartbeat interval
IDLE_OBSERVATION_WINDOW = 1.25
# A dialog that stays open this long is not one FL closes by itself.
DIALOG_GRACE_SEC = 1.0
UNAVAILABLE = (
    "bridge unavailable: FL Studio not running or fLMCP Bridge script not enabled"
    " — see fl_ping / docs"
)

DEFAULT_TIMEOUT = 10.0

_request_lock = threading.Lock()
_wake_send_lock = threading.Lock()
_UNSET = object()


def _parse_env_timeout(raw: str | None) -> float:
    """Parse FLMCP_TIMEOUT safely, falling back to DEFAULT_TIMEOUT on empty/placeholder/bad values."""
    if raw is None:
        return DEFAULT_TIMEOUT
    text = raw.strip()
    if not text or (text.startswith("${") and text.endswith("}")) or "${" in text:
        log.warning(
            "FLMCP_TIMEOUT=%r is empty or an uninterpolated bundle placeholder; falling back to %.1fs",
            raw,
            DEFAULT_TIMEOUT,
        )
        return DEFAULT_TIMEOUT
    try:
        parsed = float(text)
    except ValueError:
        log.warning("Invalid FLMCP_TIMEOUT=%r; falling back to %.1fs", raw, DEFAULT_TIMEOUT)
        return DEFAULT_TIMEOUT
    if not math.isfinite(parsed) or parsed <= 0:
        log.warning(
            "FLMCP_TIMEOUT=%r must be positive and finite; falling back to %.1fs",
            raw,
            DEFAULT_TIMEOUT,
        )
        return DEFAULT_TIMEOUT
    return parsed


def _pid_is_alive(pid: int) -> bool | None:
    """Return True if process `pid` exists, False if it definitely exited, or None if unknown."""
    if isinstance(pid, bool) or not isinstance(pid, int) or pid <= 0:
        return None
    if os.name == "nt":
        try:
            import ctypes
            from ctypes import wintypes

            kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
            kernel32.OpenProcess.argtypes = [wintypes.DWORD, wintypes.BOOL, wintypes.DWORD]
            kernel32.OpenProcess.restype = wintypes.HANDLE
            kernel32.GetExitCodeProcess.argtypes = [wintypes.HANDLE, ctypes.POINTER(wintypes.DWORD)]
            kernel32.GetExitCodeProcess.restype = wintypes.BOOL
            kernel32.CloseHandle.argtypes = [wintypes.HANDLE]
            kernel32.CloseHandle.restype = wintypes.BOOL

            PROCESS_QUERY_LIMITED_INFORMATION = 0x1000
            STILL_ACTIVE = 259
            ERROR_ACCESS_DENIED = 5
            ERROR_INVALID_PARAMETER = 87

            handle = kernel32.OpenProcess(PROCESS_QUERY_LIMITED_INFORMATION, False, pid)
            if not handle:
                err = ctypes.get_last_error()
                if err == ERROR_INVALID_PARAMETER:
                    return False
                if err == ERROR_ACCESS_DENIED:
                    return True
                return None
            try:
                exit_code = wintypes.DWORD(0)
                if kernel32.GetExitCodeProcess(handle, ctypes.byref(exit_code)):
                    return exit_code.value == STILL_ACTIVE
                return None
            finally:
                kernel32.CloseHandle(handle)
        except Exception:
            return None
    try:
        os.kill(pid, 0)
        return True
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    except OSError:
        return None


def _same_wake_target(a: Callable[[], bool] | None, b: Callable[[], bool] | None) -> bool:
    if a is b:
        return True
    if isinstance(a, _WinMMWakeSender) and isinstance(b, _WinMMWakeSender):
        return a.port_name.casefold() == b.port_name.casefold() and a.output_id == b.output_id
    return False


def _read_object(path: Path) -> dict[str, Any]:
    try:
        raw = path.read_bytes()
    except OSError:
        return {}
    if not raw:
        return {}
    has_newline = raw.endswith(b"\n")
    trimmed = raw.rstrip()
    # Fast truncated-write guard before JSON decode: complete bridge payloads are
    # JSON objects ending in '}' (and modern bridges append a trailing '\n').
    if not trimmed.startswith(b"{") or not trimmed.endswith(b"}"):
        if not has_newline:
            log.debug("ignoring truncated bridge file %s (no delimiter/closing brace)", path.name)
        return {}
    try:
        value = json.loads(trimmed.decode("utf-8"))
    except (ValueError, RecursionError):
        if not has_newline:
            log.debug("ignoring incomplete bridge JSON in %s; will retry", path.name)
        return {}
    return value if isinstance(value, dict) else {}


def _dialog_names() -> str:
    from .fl_windows import open_dialogs

    return ", ".join(f"'{title}'" for title in open_dialogs())


def _explain(error: str) -> str:
    """Add the likely cause to FL's terse "Operation unsafe at current time"."""
    if "unsafe" not in error.lower():
        return error
    dialogs = _dialog_names()
    if dialogs:
        return f"{error} (FL is showing a dialog: {dialogs}. Answer or close it in FL, then retry.)"
    return f"{error} (FL is busy, e.g. a dialog is open or a plugin is loading. Retry shortly.)"


def _finite_non_negative(value: Any) -> bool:
    return type(value) in (int, float) and math.isfinite(value) and value >= 0


def _adaptive_poll_interval(elapsed: float) -> float:
    """Return adaptive poll sleep (2 ms -> 5 ms -> 8 ms) based on elapsed wait time."""
    if elapsed < POLL_FAST_WINDOW:
        return POLL_INITIAL
    if elapsed < POLL_MID_WINDOW:
        return POLL_MID
    return POLL_INTERVAL


def _sleep_until(deadline: float, interval: float = POLL_INTERVAL) -> None:
    time.sleep(max(0.0, min(interval, deadline - time.monotonic())))


@contextmanager
def _process_lock(path: Path, deadline: float) -> Iterator[None]:
    # Never delete the lock file: waiters must lock the same file even if a
    # holder exits. Windows permits byte-range locking past end of file.
    with path.open("a+b") as lock_file:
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

        while True:
            try:
                acquire()
                break
            except OSError as error:
                if error.errno not in (errno.EACCES, errno.EAGAIN, errno.EDEADLK):
                    raise
                if time.monotonic() >= deadline:
                    raise TimeoutError("timed out waiting for the bridge lock") from error
                _sleep_until(deadline)
        try:
            yield
        finally:
            release()


def _try_wake(sender: Callable[[], bool] | None) -> bool:
    if sender is None:
        return False
    with _wake_send_lock:
        try:
            return bool(sender())
        except OSError:
            log.debug("MIDI wake failed", exc_info=True)
            return False


class BridgeClient:
    def __init__(self, timeout: float | None = None, *, bridge_dir: str | Path | None = None):
        if timeout is None:
            self.timeout = _parse_env_timeout(os.environ.get("FLMCP_TIMEOUT"))
        else:
            self.timeout = float(timeout)
            if not math.isfinite(self.timeout) or self.timeout <= 0:
                raise ValueError("FLMCP_TIMEOUT must be a positive, finite number of seconds")
        self.bridge_dir = Path(bridge_dir) if bridge_dir is not None else paths.bridge_dir()
        self.command_file = self.bridge_dir / COMMAND_NAME
        self.response_file = self.bridge_dir / RESPONSE_NAME
        self.heartbeat_file = self.bridge_dir / HEARTBEAT_NAME
        self._last_id = 0
        self._last_heartbeat: dict[str, Any] = {}
        self._wake_lock = threading.Lock()
        self._wake_sender_cache: Any = _UNSET
        self._wake_sender_overridden = False
        self._pump_lock = threading.Lock()
        self._pump_until = 0.0
        self._pump_limit = 0.0
        self._pumping = False

    @property
    def _wake_sender(self) -> Callable[[], bool] | None:
        with self._wake_lock:
            if self._wake_sender_overridden:
                return self._wake_sender_cache
            # Never permanently cache None: retry discovery so late-started loopMIDI
            # or newly attached MIDI ports recover automatically.
            if self._wake_sender_cache is _UNSET or self._wake_sender_cache is None:
                self._wake_sender_cache = find_wake_sender()
            return self._wake_sender_cache

    @_wake_sender.setter
    def _wake_sender(self, sender: Callable[[], bool] | None) -> None:
        with self._wake_lock:
            self._wake_sender_cache = sender
            self._wake_sender_overridden = True

    @_wake_sender.deleter
    def _wake_sender(self) -> None:
        with self._wake_lock:
            self._wake_sender_cache = _UNSET
            self._wake_sender_overridden = False

    def _rediscover_wake_sender(self) -> Callable[[], bool] | None:
        with self._wake_lock:
            if self._wake_sender_overridden:
                return self._wake_sender_cache
            current = self._wake_sender_cache
            if isinstance(current, CoreMidiVirtualSource):
                return current
            found = find_wake_sender()
            self._wake_sender_cache = found
            return found

    def _send_wake(
        self,
        sender: Callable[[], bool] | None,
    ) -> tuple[bool, Callable[[], bool] | None]:
        if sender is None:
            sender = self._wake_sender
        if sender is None:
            return False, None
        if _try_wake(sender):
            return True, sender
        refreshed = self._rediscover_wake_sender()
        if refreshed is not None and not _same_wake_target(refreshed, sender):
            return _try_wake(refreshed), refreshed
        return False, refreshed

    def prepare_wake(self) -> None:
        """Publish the virtual MIDI source before FL receives any tool calls."""
        _ = self._wake_sender

    def close(self) -> None:
        """Release any virtual source, stop automation wake pump, and reset MIDI discovery."""
        with self._pump_lock:
            self._pump_until = 0.0
            self._pump_limit = 0.0
        with _request_lock:
            with self._wake_lock:
                sender = self._wake_sender_cache
                self._wake_sender_cache = _UNSET
                self._wake_sender_overridden = False
            if isinstance(sender, CoreMidiVirtualSource):
                sender.close()

    def reconnect(self) -> None:
        """Rediscover external ports without dropping FL's virtual MIDI input."""
        with _request_lock:
            with self._wake_lock:
                self._wake_sender_overridden = False
                if not isinstance(self._wake_sender_cache, CoreMidiVirtualSource):
                    self._wake_sender_cache = _UNSET
            # Keep the request high-water mark. Health is read fresh on the next ping.

    def _fresh_heartbeat(self) -> dict[str, Any]:
        heartbeat = _read_object(self.heartbeat_file)
        ts = heartbeat.get("ts")
        now = time.time()
        if (
            heartbeat.get("protocol") == PROTOCOL
            and type(ts) in (int, float)
            and ts > 0
            and now - HEARTBEAT_MAX_AGE <= ts <= now + HEARTBEAT_MAX_AGE
        ):
            self._last_heartbeat = dict(heartbeat)
            return heartbeat
        return {}

    def last_heartbeat_metadata(self, *, include_stale: bool = False) -> dict[str, Any]:
        """Return the latest parsed heartbeat dict (including optional `changed_flag`
        and `project_title` sync telemetry when present).

        Returns ``{}`` when no fresh heartbeat is available unless ``include_stale=True``
        (in which case the last cached valid heartbeat is returned with ``"stale": True``).
        Fresh heartbeats include ``"stale": False``.
        """
        fresh = self._fresh_heartbeat()
        if fresh:
            meta = dict(fresh)
            meta["stale"] = False
            return meta
        if include_stale and self._last_heartbeat:
            meta = dict(self._last_heartbeat)
            meta["stale"] = True
            return meta
        return {}

    def is_connected(self) -> bool:
        return bool(self._fresh_heartbeat())

    def can_wake(self) -> bool:
        """A sender is available. Only the normal RPC probe can establish readiness."""
        return self._wake_sender is not None

    def _probe_heartbeat(
        self,
        sender: Callable[[], bool],
        deadline: float,
    ) -> tuple[dict[str, Any], Callable[[], bool] | None]:
        probe_start = time.monotonic()
        probe_deadline = min(deadline, probe_start + WAKE_PROBE_TIMEOUT)
        next_wake = 0.0
        current_sender: Callable[[], bool] | None = sender
        while time.monotonic() < probe_deadline:
            now = time.monotonic()
            if now >= next_wake:
                _, current_sender = self._send_wake(current_sender)
                if current_sender is None:
                    break
                next_wake = now + WAKE_RETRY_INTERVAL
            heartbeat = self._fresh_heartbeat()
            if heartbeat:
                return heartbeat, current_sender
            _sleep_until(probe_deadline, _adaptive_poll_interval(now - probe_start))
        return self._fresh_heartbeat(), current_sender

    def _require_heartbeat(self, action: str, deadline: float) -> dict[str, Any]:
        heartbeat = self._fresh_heartbeat()
        if heartbeat:
            return heartbeat

        # A wake-only controller cannot refresh its heartbeat between calls.
        # Probe before writing anything so a dead controller leaves no queued edit.
        sender = self._wake_sender
        if sender is not None:
            heartbeat, used_sender = self._probe_heartbeat(sender, deadline)
            if heartbeat:
                return heartbeat
            # Probe timed out: WinMM/CoreMIDI output IDs may have shifted after
            # USB MIDI hot-plug or loopMIDI restart. Re-resolve once and retry.
            if time.monotonic() < deadline:
                refreshed = self._rediscover_wake_sender()
                if refreshed is not None and not _same_wake_target(refreshed, used_sender):
                    heartbeat, _ = self._probe_heartbeat(refreshed, deadline)
                    if heartbeat:
                        return heartbeat
        raise RPCError(action, UNAVAILABLE)

    def _next_id(self, heartbeat: dict[str, Any]) -> int:
        # Read the shared high-water marks under the cross-process lock. This
        # also handles clock rollback between calls or MCP process restarts.
        seen_ids = (
            heartbeat.get("last_id"),
            _read_object(self.command_file).get("id"),
            _read_object(self.response_file).get("id"),
            self._last_id,
        )
        self._last_id = max(time.time_ns(), max(i for i in seen_ids if type(i) is int) + 1)
        return self._last_id

    def _write_command(self, body: bytes, deadline: float) -> None:
        deadline = min(deadline, time.monotonic() + 0.25)
        temporary = None
        try:
            with NamedTemporaryFile(dir=self.bridge_dir, prefix="mcp_command.", suffix=".tmp",
                                    delete=False) as output:
                temporary = Path(output.name)
                output.write(body)
            while True:
                try:
                    os.replace(temporary, self.command_file)
                    return
                except PermissionError:
                    # Windows can deny replace while the controller has the file open.
                    if time.monotonic() >= deadline:
                        raise
                    _sleep_until(deadline)
        finally:
            if temporary is not None:
                try:
                    temporary.unlink(missing_ok=True)
                except OSError:
                    log.debug("could not remove bridge temporary file", exc_info=True)

    def _cancel_waiting(
        self,
        request_id: int,
        cancel_body: bytes | None,
        sender: Callable[[], bool] | None,
    ) -> tuple[bool, dict[str, Any] | None]:
        """Replace a held-back command with an empty-batch no-op and confirm consumption.

        Returns ``(cancelled, late_response)``:
        - ``(False, response)`` when the original command beat cancellation and answered.
        - ``(True, None)`` when the bridge consumed the no-op for ``request_id`` (proven not run).
        - ``(False, None)`` when cancellation could not be written or confirmed (status unknown).
        """
        response = _read_object(self.response_file)
        response_id = response.get("id")
        if type(response_id) is int and response_id == request_id and type(response.get("ok")) is bool:
            return False, response
        if cancel_body is None:
            return False, None
        try:
            self._write_command(cancel_body, time.monotonic() + 0.25)
        except OSError:
            log.warning("could not clear held-back bridge command %s", request_id)
            return False, None
        cancel_start = time.monotonic()
        cancel_deadline = cancel_start + 0.50
        next_wake = 0.0
        current_sender = sender
        while True:
            now = time.monotonic()
            if now >= next_wake:
                _, current_sender = self._send_wake(current_sender)
                next_wake = now + WAKE_RETRY_INTERVAL
            response = _read_object(self.response_file)
            response_id = response.get("id")
            if type(response_id) is int and response_id == request_id and type(response.get("ok")) is bool:
                if response["ok"] is True and response.get("results") == []:
                    return True, None
                return False, response
            if now >= cancel_deadline:
                return False, None
            _sleep_until(cancel_deadline, _adaptive_poll_interval(now - cancel_start))

    def _wait_for_response(
        self,
        action: str,
        request_id: int,
        deadline: float,
        *,
        fl_pid: int | None = None,
        cancel_body: bytes | None = None,
    ) -> dict[str, Any]:
        sender = self._wake_sender
        if fl_pid is None:
            cached_pid = self._last_heartbeat.get("pid")
            if type(cached_pid) is int and cached_pid > 0:
                fl_pid = cached_pid
        start = time.monotonic()
        next_wake = 0.0
        next_health_check = start + 0.25
        waiting = False  # the bridge holds the command back while FL is busy
        dialog_since: float | None = None
        while time.monotonic() < deadline:
            now = time.monotonic()
            if now >= next_wake:
                _, sender = self._send_wake(sender)
                next_wake = now + WAKE_RETRY_INTERVAL
            response = _read_object(self.response_file)
            response_id = response.get("id")
            if type(response_id) is int and response_id == request_id and type(response.get("ok")) is bool:
                return response
            if now >= next_health_check:
                # Never enforce HEARTBEAT_MAX_AGE while an already-dispatched synchronous
                # command is executing in FL (it blocks heartbeats while running).
                # Only abort early on an explicit clean shutdown (ts == 0) or FL process exit.
                hb = _read_object(self.heartbeat_file)
                hb_ts = hb.get("ts")
                stopped = (
                    hb.get("protocol") == PROTOCOL
                    and type(hb_ts) in (int, float)
                    and hb_ts == 0
                )
                pid_to_check = fl_pid
                if pid_to_check is None and hb.get("protocol") == PROTOCOL:
                    hb_pid = hb.get("pid")
                    if type(hb_pid) is int and hb_pid > 0:
                        pid_to_check = hb_pid
                pid_exited = pid_to_check is not None and _pid_is_alive(pid_to_check) is False
                if stopped or pid_exited:
                    # Final check in case the response landed right before OnDeInit / exit.
                    response = _read_object(self.response_file)
                    response_id = response.get("id")
                    if type(response_id) is int and response_id == request_id and type(response.get("ok")) is bool:
                        return response
                    reason = (
                        "FL Studio bridge stopped (OnDeInit)"
                        if stopped
                        else f"FL Studio process (PID {pid_to_check}) exited"
                    )
                    raise RPCError(action, f"{UNAVAILABLE}: {reason}; execution status unknown")
                waiting = hb.get("waiting_id") == request_id
                dialogs = _dialog_names() if waiting else ""
                dialog_since = (dialog_since or now) if dialogs else None
                if dialog_since is not None and now - dialog_since >= DIALOG_GRACE_SEC:
                    cancelled, late = self._cancel_waiting(request_id, cancel_body, sender)
                    if late is not None:
                        return late
                    if cancelled:
                        raise CommandNotRun(
                            action, f"not run, because FL is showing a dialog: {dialogs}. "
                                    "Answer or close it in FL, then retry.")
                    raise RPCError(
                        action, f"FL is showing a dialog: {dialogs}; could not confirm cancellation; "
                                "execution status unknown")
                next_health_check = now + 0.25
            _sleep_until(deadline, _adaptive_poll_interval(now - start))
        response = _read_object(self.response_file)
        response_id = response.get("id")
        if type(response_id) is int and response_id == request_id and type(response.get("ok")) is bool:
            return response
        hb = _read_object(self.heartbeat_file)
        if hb.get("protocol") == PROTOCOL:
            waiting = hb.get("waiting_id") == request_id
        if waiting:
            cancelled, late = self._cancel_waiting(request_id, cancel_body, sender)
            if late is not None:
                return late
            if cancelled:
                raise CommandNotRun(action, f"not run, because FL was busy for {self.timeout:g}s "
                                            "(loading a project or a plugin). Retry shortly.")
            raise RPCError(action, f"FL was busy for {self.timeout:g}s (loading a project or a plugin); "
                                   "could not confirm cancellation; execution status unknown")
        raise RPCError(action, f"no response within {self.timeout:g}s; execution status unknown")

    def _start_async_wake_pump(self, results: list[Any], idle_calls: int) -> None:
        sender = self._wake_sender
        if sender is None:
            return
        durations, limits = [], []
        for result in results:
            if not isinstance(result, dict) or result.get("mode") != "async":
                continue
            duration = result.get("approx_duration_sec")
            if _finite_non_negative(duration):
                durations.append(duration)
                start_timeout = result.get("start_timeout_sec")
                limits.append(duration + (start_timeout if _finite_non_negative(start_timeout) else 0))
        if not durations:
            return

        with self._pump_lock:
            now = time.monotonic()
            self._pump_until = max(self._pump_until, now + max(durations) + AUTOMATION_START_GRACE)
            # Keep waking past that while the bridge reports a recording in progress
            # (e.g. waiting for FL's record prompt), up to the bridge's start timeout.
            self._pump_limit = max(self._pump_limit, now + max(limits) + AUTOMATION_START_GRACE)
            if self._pumping:
                return
            self._pumping = True
            pump = threading.Thread(target=self._pump_wakes, args=(sender, idle_calls),
                                    name="flmcp-automation-wake", daemon=True)
            try:
                pump.start()
            except RuntimeError:
                self._pumping = False
                log.warning("could not start automation wake pump", exc_info=True)

    def _pump_wakes(self, sender: Callable[[], bool] | None, idle_calls: int) -> None:
        idle_active_until = 0.0
        current_sender: Callable[[], bool] | None = sender
        try:
            while True:
                now = time.monotonic()
                heartbeat = self._fresh_heartbeat()
                with self._pump_lock:
                    recording = bool(heartbeat.get("automation")) and now < self._pump_limit
                    if now >= self._pump_until and not recording:
                        self._pumping = False
                        return
                observed = heartbeat.get("idle_calls", idle_calls)
                if type(observed) is int and observed != idle_calls:
                    if observed > idle_calls:
                        idle_active_until = now + IDLE_OBSERVATION_WINDOW
                    else:
                        idle_active_until = 0.0  # Controller reloaded since the previous sample.
                    idle_calls = observed
                if now >= idle_active_until:
                    _, current_sender = self._send_wake(current_sender)
                time.sleep(AUTOMATION_WAKE_INTERVAL)
        finally:
            with self._pump_lock:
                self._pumping = False

    def _exchange(self, action: str, payload: dict[str, Any]) -> dict[str, Any]:
        deadline = time.monotonic() + self.timeout
        published = False
        if not _request_lock.acquire(timeout=self.timeout):
            raise CommandNotRun(action, "timed out waiting for the in-process bridge lock")
        try:
            with _process_lock(self.bridge_dir / LOCK_NAME, deadline):
                heartbeat = self._require_heartbeat(action, deadline)
                if time.monotonic() >= deadline:
                    raise TimeoutError("timed out before dispatch")
                request_id = self._next_id(heartbeat)
                # Bind the command to the controller instance that wrote this heartbeat, so a
                # restarted FL (new nonce) ignores it instead of running it late.
                nonce = heartbeat.get("session_nonce")
                bound: dict[str, Any] = (
                    {"target_nonce": nonce} if isinstance(nonce, str) and nonce else {}
                )
                self._write_command(encode_command(request_id, {**payload, **bound}), deadline)
                published = True
                raw_pid = heartbeat.get("pid")
                fl_pid = raw_pid if type(raw_pid) is int and raw_pid > 0 else None
                cancel_body = encode_command(request_id, {"batch": [], **bound})
                try:
                    response = self._wait_for_response(
                        action, request_id, deadline, fl_pid=fl_pid, cancel_body=cancel_body,
                    )
                except RPCError:
                    # Replace any unread command with a no-op while preserving the ID.
                    # A handler that already started may still finish.
                    try:
                        self._write_command(cancel_body, time.monotonic() + 0.05)
                    except OSError:
                        log.warning("could not clear timed-out bridge command %s", request_id)
                    raise
                if not response["ok"]:
                    raise RPCError(action, _explain(str(response.get("error") or "unknown error")))

                if "batch" in payload:
                    records = response.get("results")
                    if (
                        not isinstance(records, list)
                        or len(records) != len(payload["batch"])
                        or any(not isinstance(item, dict) for item in records)
                    ):
                        raise RPCError(action, "invalid batch response")
                    results = [item.get("result") for item in records if item.get("ok")]
                else:
                    if "result" not in response:
                        raise RPCError(action, "missing result in response")
                    results = [response["result"]]

                idle_calls = heartbeat.get("idle_calls")
                self._start_async_wake_pump(results, idle_calls if type(idle_calls) is int else 0)
                return response
        except OSError as error:
            message = str(error) if isinstance(error, TimeoutError) else f"{UNAVAILABLE} ({error})"
            failure = RPCError if published else CommandNotRun
            raise failure(action, message) from error
        except Exception as error:
            # An invalid reply or a failed cancellation is not proof of
            # non-execution. Only the acknowledged no-op above proves that.
            if published:
                raise
            message = error.message if isinstance(error, RPCError) else str(error)
            raise CommandNotRun(action, message) from error
        finally:
            _request_lock.release()

    def call(self, action: str, **params: Any) -> Any:
        with guard_piano_roll_actions(((action, params),)):
            return self._exchange(action, {"action": action, "params": params}).get("result")

    def call_batch(self, actions: list[tuple[str, dict]]) -> list[dict[str, Any]]:
        """Run up to 32 actions in order, returning one success/error record per action."""
        if len(actions) > MAX_BATCH_ACTIONS:
            raise CommandNotRun("batch", f"expected at most {MAX_BATCH_ACTIONS} actions")
        payload = {"batch": [{"action": action, "params": params} for action, params in actions]}
        with guard_piano_roll_actions(actions):
            return self._exchange("batch", payload)["results"]

    def ping(self) -> dict:
        return self.call("meta.ping")


_singleton: BridgeClient | None = None
_singleton_lock = threading.Lock()


def get_client() -> BridgeClient:
    global _singleton
    with _singleton_lock:
        if _singleton is None:
            _singleton = BridgeClient()
        return _singleton
