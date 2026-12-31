"""Hand files to the FL Studio that is already running (Windows).

`FL64.exe <file>` doesn't start a second FL while one is open: the new process
passes the file to the running FL and exits with code 0. FL then loads a
generator `.fst` as a new Channel Rack channel and opens an `.flp` in place of
the current project. FL's scripting API can do neither, so this is the only
route to both. Checked live on FL Studio 26.2.3.

The helper process says nothing about the outcome, so both functions confirm it
through the bridge: a new channel, or an undo history that FL has just reset.
"""

from __future__ import annotations

import logging
import subprocess
import sys
import time
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from . import bridge_client, fl_windows

log = logging.getLogger(__name__)

# Loads took 0.5-10 s live; a sampler library or a busy disk needs longer.
LOAD_TIMEOUT_SEC = 25.0
_POLL_SEC = 0.2
# A dialog that stays open this long is not one FL closes by itself.
_DIALOG_GRACE_SEC = 2.0
# The helper process outlived the confirmed load by at most 2 s live.
_HELPER_EXIT_SEC = 5.0
# A preset's own name replaced the plugin's up to 0.15 s after everything else was done.
_STABLE_SEC = 0.5
# When one of the signs of a finished load is missing, FL must be idle this long.
_STABLE_ALONE_SEC = 3.0
_SW_SHOWMINNOACTIVE = 7
_UNDO_MARKER = "fLMCP project reload"
# A plain save could overwrite a newer version of the project on disk, and undo doesn't clear FL's changed flag.
_KEEP_CHANGES = (
    "To keep them, use File > Save as with a new name, then try again. To drop them, open the project from "
    "File > Recent files and answer No."
)


class HandoffError(Exception):
    """The file didn't reach FL, or FL didn't load it. `code` is stable; `hint` says what to do."""

    def __init__(self, code: str, hint: str, **details: Any):
        super().__init__(hint)
        self.code = code
        self.hint = hint
        self.details = details

    def as_dict(self) -> dict[str, Any]:
        return {"ok": False, "error": self.code, "hint": self.hint, **self.details}


@dataclass(frozen=True)
class RunningFL:
    pid: int
    exe: Path


def is_supported() -> bool:
    return sys.platform == "win32"


def find_running_fl() -> RunningFL:
    """The one FL Studio that can take a file right now, else a HandoffError."""
    from . import fl_render

    user32 = fl_windows._user32() if is_supported() else None
    if user32 is None:
        raise HandoffError("unsupported_platform", "Handing a file to a running FL Studio only works on Windows.")
    windows = fl_windows._windows(user32)
    pids = {pid for _, cls, _, pid in windows if cls == fl_windows.MAIN_FORM_CLASS}
    instances = max(len(pids), int(fl_render._check_fl_instance_count(fresh=True)))
    if instances == 0:
        raise HandoffError("fl_not_running", "Start FL Studio first.")
    if instances > 1:
        raise HandoffError(
            "multiple_fl_instances",
            f"{instances} FL Studio processes are running, so the file could land in the wrong one. "
            "Close all but one.",
        )
    if not pids:
        raise HandoffError("fl_not_ready", "FL Studio is still starting. Try again when its main window is open.")
    pid = next(iter(pids))
    dialogs = fl_windows._fl_blocking_dialogs({pid}, user32=user32, windows=windows)
    if dialogs:
        raise HandoffError(
            "dialog_open",
            f"FL Studio is showing a dialog ({', '.join(dialogs)}). Answer it, then try again.",
            open_dialogs=dialogs,
        )
    exe = fl_windows._process_image_path(pid)
    if exe is None:
        raise HandoffError("fl_executable_unknown", "Could not find the program file of the running FL Studio.")
    return RunningFL(pid, exe)


def _spawn_helper(exe: Path, path: Path) -> subprocess.Popen[bytes]:
    startup = subprocess.STARTUPINFO()
    startup.dwFlags |= subprocess.STARTF_USESHOWWINDOW
    startup.wShowWindow = _SW_SHOWMINNOACTIVE
    # stdout is the MCP channel, so the helper must not inherit it.
    return subprocess.Popen(
        [str(exe), str(path)],
        stdin=subprocess.DEVNULL,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        startupinfo=startup,
    )


def _end_helper(proc: subprocess.Popen[bytes], wait_sec: float) -> bool:
    """Wait for our helper process to exit; end it if it doesn't. True when it exited by itself."""
    try:
        proc.wait(timeout=wait_sec)
        return True
    except subprocess.TimeoutExpired:
        log.warning("the FL helper process %s did not exit; ending it", proc.pid)
        if sys.platform == "win32" and isinstance(proc, subprocess.Popen):
            pid = getattr(proc, "pid", None)
            if isinstance(pid, int) and not isinstance(pid, bool) and pid > 0:
                from . import fl_render

                fl_render._taskkill_tree(pid, force=True)
        try:
            proc.kill()
        except OSError:
            log.debug("could not kill FL helper process %s", proc.pid, exc_info=True)
        try:
            proc.wait(timeout=2.0)
        except (subprocess.TimeoutExpired, OSError):
            log.warning("the FL helper process %s is still running", proc.pid)
        return False


@dataclass(frozen=True)
class _Delivery:
    result: Any  # what `confirm` returned, or None when nothing confirmed the load
    dialogs: list[tuple[int, str]]  # FL dialogs open at the end: (hwnd, title)


def _deliver(fl: RunningFL, path: Path, confirm: Callable[[], Any], timeout: float) -> _Delivery:
    """Hand `path` to `fl` and poll `confirm` until it returns something other than None."""
    user32 = fl_windows._user32()
    started = time.monotonic()
    try:
        proc = _spawn_helper(fl.exe, path)
    except OSError as exc:
        raise HandoffError("handoff_failed", f"Could not start {fl.exe.name}: {exc}") from exc
    dialogs: list[tuple[int, str]] = []
    dialog_since: float | None = None
    result = None
    wait_for_helper = 0.0
    try:
        while True:
            windows = fl_windows._windows(user32)
            if any(cls == fl_windows.MAIN_FORM_CLASS and pid == proc.pid for _, cls, _, pid in windows):
                raise HandoffError(
                    "second_instance_started",
                    "FL Studio started a second instance instead of passing the file to the open one, so fLMCP "
                    "closed it again. This happens when the open FL runs as administrator; restart FL normally.",
                )
            dialogs = [
                (hwnd, title.strip() or cls) for hwnd, cls, title, pid in windows
                if pid == fl.pid and cls in (*fl_windows.MESSAGE_CLASSES, fl_windows.FILE_DIALOG_CLASS)
            ]
            result = confirm()
            now = time.monotonic()
            if result is not None:
                wait_for_helper = _HELPER_EXIT_SEC
                break
            dialog_since = (dialog_since or now) if dialogs else None
            if dialog_since is not None and now - dialog_since >= _DIALOG_GRACE_SEC:
                wait_for_helper = _HELPER_EXIT_SEC
                break
            if now - started >= timeout:
                break
            time.sleep(_POLL_SEC)
    finally:
        _end_helper(proc, wait_for_helper)
    return _Delivery(result, dialogs)


def _refuse_while_recording(client: Any) -> None:
    if client.call("transport.status").get("is_recording"):
        raise HandoffError("recording", "FL Studio is recording. Stop it first.")


@dataclass(frozen=True)
class _LoadState:
    """What the bridge can tell about a load without reading a channel, which could crash FL meanwhile."""

    busy: bool
    changed: bool | None
    undo: tuple[Any, ...]  # entries, position, last
    channels: int


def _load_state(client: Any, fl: RunningFL, path: Path) -> _LoadState | None:
    """How far FL is, or None when it didn't answer. Raises HandoffError when FL is gone."""
    try:
        reply = client.call("project.loadStatus")
    except Exception as exc:
        if bridge_client._pid_is_alive(fl.pid) is False:
            raise HandoffError(
                "fl_exited",
                f"FL Studio closed or crashed while it was loading {path.name}. Start it again, then check the project.",
            ) from exc
        log.debug("no load status: %s", exc)
        return None
    if not isinstance(reply, dict) or "undo" not in reply:
        raise HandoffError(
            "bridge_outdated",
            "The fLMCP bridge in FL Studio is older than this server. Run `flmcp install`, then restart FL Studio.",
        )
    undo = reply.get("undo")
    count = reply.get("channel_count")
    if (
        not isinstance(undo, (list, tuple))
        or len(undo) < 1
        or type(undo[0]) is not int
        or type(count) is not int
    ):
        return None
    changed = reply.get("changed")
    return _LoadState(
        bool(reply.get("busy")),
        changed if isinstance(changed, bool) else None,
        tuple(undo),
        count,
    )


def _wait_until_loaded(read: Callable[[], _LoadState | None], finished: Callable[[_LoadState], bool],
                       deadline: float) -> bool:
    """Wait until FL is idle and its state holds. False when it was still loading at `deadline`.

    A state that isn't `finished` counts too when it holds longer: a full undo history
    doesn't grow, and FL can mark a project from an older version as changed.
    """
    state = None
    since = time.monotonic()
    while True:
        current = read()
        now = time.monotonic()
        if current != state:
            state, since = current, now
        if state is not None and not state.busy:
            if now - since >= (_STABLE_SEC if finished(state) else _STABLE_ALONE_SEC):
                return True
        if now >= deadline:
            return False
        time.sleep(_POLL_SEC / 2)


def _state_before(client: Any, fl: RunningFL, path: Path) -> _LoadState:
    state = _load_state(client, fl, path)
    if state is None:
        raise HandoffError("bridge_not_answering", "The fLMCP bridge didn't answer. Run `flmcp doctor`.")
    return state


def load_instrument(path: Path, client: Any, *, timeout: float = LOAD_TIMEOUT_SEC) -> dict[str, Any]:
    """Load a generator `.fst` as a new channel of the open project.

    The caller must have checked that `path` is an instrument: FL puts an effect
    into the selected mixer track instead. Returns the new channel's `index` and
    `name`. The load is one step in FL's undo history.
    """
    started = time.monotonic()
    fl = find_running_fl()
    _refuse_while_recording(client)
    before = _state_before(client, fl, path)

    def read() -> _LoadState | None:
        return _load_state(client, fl, path)

    def channel_added() -> bool | None:
        state = read()
        return True if state is not None and state.channels > before.channels else None

    delivery = _deliver(fl, path, channel_added, timeout)
    dialogs = [title for _, title in delivery.dialogs]
    if delivery.result is None:
        if dialogs:
            raise HandoffError(
                "dialog_open",
                f"FL Studio opened a dialog ({', '.join(dialogs)}) instead of adding a channel. Answer it, then "
                "check channel_all before you load the instrument again.",
                open_dialogs=dialogs,
            )
        raise HandoffError(
            "load_not_confirmed",
            f"No new channel appeared within {timeout:g} s. FL Studio may still be loading {path.name}, so check "
            "channel_all before you load it again.",
        )
    index = before.channels  # FL appends the channel
    # The channel shows up before its plugin has loaded. The undo step comes at the end,
    # and a rename before it is lost.
    loaded = _wait_until_loaded(read, lambda state: state.undo != before.undo, started + timeout)
    out: dict[str, Any] = {"ok": True, "index": index, "name": None, "channel_count": index + 1}

    def only_ours(count: int) -> None:
        if count > index + 1:
            raise HandoffError(
                "ambiguous_channel",
                f"FL Studio now has {count - index} new channels, so {path.name} can be any of them: something else "
                "added a channel during the load. Find it with channel_all, and don't load it again.",
                first_new_index=index,
                channel_count=count,
            )

    if loaded:
        channels = client.call("channels.all").get("channels") or []
        if index >= len(channels):
            raise HandoffError("load_not_confirmed", "The new channel disappeared again. Check channel_all.")
        only_ours(len(channels))
        ch = channels[index]
        out.update(name=ch.get("name"), channel_count=len(channels))
        fx_track = ch.get("fx_track")
        if type(fx_track) is int and fx_track >= 0:
            out["mixer_track"] = fx_track
    else:
        state = read()
        if state is not None:
            only_ours(state.channels)
        out["still_loading"] = True
        for title in fl_windows._fl_blocking_dialogs({fl.pid}):
            if title not in dialogs:
                dialogs.append(title)
    out["load_sec"] = round(time.monotonic() - started, 2)
    if dialogs:
        out["open_dialogs"] = dialogs
    return out


def _cancel_save_prompt(dialogs: list[tuple[int, str]], fl_pid: int) -> bool:
    """Cancel FL's "Save changes?" question. Never answer Yes: it would overwrite the file we just handed over."""
    user32 = fl_windows._user32()
    if user32 is None:
        return False
    live = {
        (hwnd, pid): (cls, title.strip())
        for hwnd, cls, title, pid in fl_windows._windows(user32)
    }
    cancelled = False
    for hwnd, title in dialogs:
        if title != "Confirm":
            continue
        live_info = live.get((hwnd, fl_pid))
        if live_info is None:
            continue
        live_cls, live_title = live_info
        if live_cls not in fl_windows.MESSAGE_CLASSES or live_title != "Confirm":
            continue
        buttons = [cls for _, cls, _, _ in fl_windows._windows(user32, hwnd) if cls == fl_windows.BUTTON_CLASS]
        if len(buttons) == 3:  # Yes / No / Cancel
            cancelled = bool(user32.PostMessageW(hwnd, fl_windows.WM_CLOSE, 0, 0)) or cancelled
    return cancelled


def open_project(path: Path, client: Any, *, timeout: float = LOAD_TIMEOUT_SEC) -> dict[str, Any]:
    """Open an `.flp` in the running FL in place of the current project.

    Refuses while FL holds unsaved changes. `load_confirmed` is True once FL has
    reset its undo history, which it does when a project loads. FL doesn't call
    `OnProjectLoad` on Windows, and its title shows the song title, not the file.
    """
    started = time.monotonic()
    fl = find_running_fl()
    _refuse_while_recording(client)
    state, _raw = fl_windows._query_fl_clean_state(lambda: client.call("project.changedFlag"))
    if state == "dirty":
        raise HandoffError(
            "unsaved_changes",
            f"FL Studio has unsaved changes that opening {path.name} would discard. {_KEEP_CHANGES}",
        )
    if state != "clean":
        raise HandoffError(
            "unsaved_state_unknown",
            "Could not find out whether FL Studio has unsaved changes. Check that the bridge answers (flmcp doctor).",
        )
    before = _state_before(client, fl, path)
    if before.undo[0] <= 1:
        # A fresh history looks the same before and after a load, so add a step that
        # the load removes. It doesn't mark the project as changed.
        client.call("project.saveUndo", name=_UNDO_MARKER, flags=0)
        before = _state_before(client, fl, path)
    if before.changed is True:
        raise HandoffError(
            "unsaved_changes",
            f"FL Studio has unsaved changes that opening {path.name} would discard. {_KEEP_CHANGES}",
        )
    if before.changed is None:
        raise HandoffError(
            "unsaved_state_unknown",
            "Could not confirm that FL Studio still has no unsaved changes before opening the project.",
        )

    def read() -> _LoadState | None:
        return _load_state(client, fl, path)

    def history_reset() -> bool | None:
        state = read()
        # An edit after an undo also shortens the history, but never down to one entry.
        return True if state is not None and state.undo[0] <= 1 < before.undo[0] else None

    delivery = _deliver(fl, path, history_reset, timeout)
    dialogs = [title for _, title in delivery.dialogs]
    if delivery.result is None and _cancel_save_prompt(delivery.dialogs, fl.pid):
        raise HandoffError(
            "unsaved_changes",
            f"FL Studio asked to save changes, so fLMCP cancelled and left its project as it was. {_KEEP_CHANGES}",
        )
    # A dialog blocks the load, so there is nothing to wait for behind one.
    # A project counts as changed until its plugins are in.
    loaded = delivery.result is None or bool(dialogs) or _wait_until_loaded(
        read, lambda state: state.changed is False, started + timeout)
    out: dict[str, Any] = {
        "ok": True,
        "load_confirmed": True if delivery.result else None,
        "load_sec": round(time.monotonic() - started, 2),
    }
    if not loaded:
        out["still_loading"] = True
        for title in fl_windows._fl_blocking_dialogs({fl.pid}):
            if title not in dialogs:
                dialogs.append(title)
    if dialogs:
        out["open_dialogs"] = dialogs
    return out


__all__ = ["HandoffError", "LOAD_TIMEOUT_SEC", "RunningFL", "find_running_fl", "is_supported",
           "load_instrument", "open_project"]
