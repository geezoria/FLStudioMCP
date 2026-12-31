"""
File-based bridge for piano roll operations.

Works without loopMIDI / any MIDI device — the MCP server writes a request
file that the `ComposeWithLLM.pyscript` (piano roll pyscript) picks up when
it runs. On Windows the server runs the pyscript from the piano roll's Tools
menu with posted window messages (`fl_windows.run_piano_roll_script`), and falls
back to synthesising Ctrl+Alt+Y ("Run last script again"). The pyscript then
writes a state file we read back.

This complements `bridge_client.py` (commands to the MIDI controller script).
"""

from __future__ import annotations

import json
import logging
import os
import sys
import time
from contextlib import contextmanager
from contextvars import ContextVar
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import Any
from uuid import uuid4

from .paths import piano_roll_dir

log = logging.getLogger("fl_studio_mcp.file_bridge")

_PATH_NAMES = {"PR_DIR": "", "REQUEST_FILE": "fLMCP_request.json",
               "STATE_FILE": "fLMCP_state.json", "RESPONSE_FILE": "fLMCP_response.json"}


def __getattr__(name: str) -> Path:
    """Resolve legacy module attributes against the current FL user folder."""
    if name not in _PATH_NAMES:
        raise AttributeError(name)
    root = globals().get("PR_DIR") or piano_roll_dir()
    return root / _PATH_NAMES[name]


def _path(name: str) -> Path:
    # Preserve explicit module attribute overrides used by older integrations.
    return globals()[name] if name in globals() else __getattr__(name)

SCRIPT_NAME = "ComposeWithLLM"
# Monotonic time of the last run that the named Tools-menu trigger confirmed with a state
# file; while it is recent, FL's "repeat last script" shortcut is known to repeat our script.
_LAST_NAMED_RUN: float | None = None
_LAST_NAMED_RUN_TTL_SEC = 60.0
_PENDING_HINT = f"Run {SCRIPT_NAME} on the original Piano Roll or clear the request queue first."
_LOCKED_QUEUE = ContextVar("piano_roll_locked_queue", default=None)
_TARGET_ACTIONS = {
    "patterns.select", "patterns.create", "patterns.clone", "patterns.move",
    "patterns.jumpNext", "patterns.jumpPrev",
    "channels.select", "channels.quickQuantize",
    "ui.openPianoRoll", "ui.showWindow", "ui.scrollToChannel",
    "project.undo", "project.redo",
}
_TEMPORARY_TARGET_ACTIONS = {
    "channels.getStepSequence", "channels.setStepSequence", "channels.clearStepSequence",
}


def is_installed() -> bool:
    """True if the ComposeWithLLM pyscript is present on disk."""
    return (_path("PR_DIR") / f"{SCRIPT_NAME}.pyscript").exists()


def _read_json(path: Path) -> Any | None:
    if not path.exists():
        return None
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return None


_REPLACE_RETRY_DEADLINE_SEC = 0.25
_REPLACE_RETRY_SLEEP_SEC = 0.01


def _write_json(path: Path, data: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = None
    try:
        with NamedTemporaryFile(dir=path.parent, mode="w", encoding="utf-8", delete=False) as stream:
            temporary = Path(stream.name)
            json.dump(data, stream, ensure_ascii=False, indent=2)
        deadline = time.monotonic() + _REPLACE_RETRY_DEADLINE_SEC
        while True:
            try:
                os.replace(temporary, path)
                temporary = None
                return
            except PermissionError:
                # Windows can briefly deny replace while FL's pyscript or AV holds the file open.
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    raise
                time.sleep(min(_REPLACE_RETRY_SLEEP_SEC, remaining))
    finally:
        if temporary is not None:
            try:
                temporary.unlink(missing_ok=True)
            except OSError:
                log.debug("could not remove temporary file %s", temporary, exc_info=True)


def clear_request_queue() -> None:
    request_path = _path("REQUEST_FILE")
    request_path.parent.mkdir(parents=True, exist_ok=True)
    with _queue_lock(request_path):
        _write_json(request_path, [])


@contextmanager
def _queue_lock(request_path, timeout=15):
    from .bridge_client import _process_lock

    if _LOCKED_QUEUE.get() == request_path:
        yield
        return
    with _process_lock(request_path.with_suffix(".lock"), time.monotonic() + timeout):
        token = _LOCKED_QUEUE.set(request_path)
        try:
            yield
        finally:
            _LOCKED_QUEUE.reset(token)


def _clear_corrupt_request(path: Path, reason: str) -> None:
    log.warning("Clearing corrupt Piano Roll request file %s (%s) back to []", path, reason)
    try:
        _write_json(path, [])
    except OSError:
        log.warning("Could not clear corrupt Piano Roll request file %s", path, exc_info=True)


def _is_valid_action_item(item: Any) -> bool:
    if not isinstance(item, dict):
        return False
    action = item.get("action")
    return isinstance(action, str) and bool(action.strip())


def _has_pending_request(path: Path) -> bool:
    if not path.exists():
        return False
    try:
        raw = path.read_text(encoding="utf-8")
    except UnicodeDecodeError as exc:
        _clear_corrupt_request(path, f"invalid UTF-8: {exc}")
        return False
    except OSError as exc:
        log.warning("Could not read Piano Roll request file %s (%s); treating as pending", path, exc)
        return True
    if not raw.strip():
        _clear_corrupt_request(path, "0-byte or whitespace-only")
        return False
    try:
        data = json.loads(raw)
    except (ValueError, RecursionError) as exc:
        _clear_corrupt_request(path, f"invalid JSON: {exc}")
        return False
    if isinstance(data, list):
        if not data:
            return False
        if not all(_is_valid_action_item(item) for item in data):
            _clear_corrupt_request(
                path,
                "corrupt request list (every item must be a dict with a non-empty string 'action')",
            )
            return False
        return True
    if isinstance(data, dict):
        if "actions" in data:
            actions = data["actions"]
            if not isinstance(actions, list):
                _clear_corrupt_request(
                    path,
                    f"corrupt request envelope ('actions' must be a list, got {type(actions).__name__})",
                )
                return False
            if actions and not all(_is_valid_action_item(item) for item in actions):
                _clear_corrupt_request(
                    path,
                    "corrupt request envelope ('actions' items must be dicts with a non-empty string 'action')",
                )
                return False
            if not actions and data.get("request_id") is None:
                return False
            return True
        if _is_valid_action_item(data):
            return True
        _clear_corrupt_request(
            path,
            "corrupt request dict (missing list 'actions' and non-empty string 'action')",
        )
        return False
    _clear_corrupt_request(path, f"unexpected JSON root type {type(data).__name__}")
    return False


@contextmanager
def guard_piano_roll_actions(actions):
    """Keep direct controller calls from switching away from a queued edit."""
    actions = tuple((item, {}) if isinstance(item, str) else item for item in actions)
    stages_request = any(action.startswith("pianoroll.") for action, _ in actions)
    if stages_request and len(actions) > 1:
        raise ValueError(f"Run legacy Piano Roll actions individually. {_PENDING_HINT}")
    switches_target = any(action in _TARGET_ACTIONS or
                          (action in _TEMPORARY_TARGET_ACTIONS and params.get("pattern") is not None)
                          for action, params in actions)
    if not stages_request and not switches_target:
        yield
        return
    path = _path("REQUEST_FILE")
    if not path.parent.is_dir():
        yield
        return
    with _queue_lock(path):
        if _has_pending_request(path):
            raise ValueError(_PENDING_HINT)
        yield


def clear_state() -> None:
    try:
        if _path("STATE_FILE").exists():
            _path("STATE_FILE").unlink()
    except Exception:
        pass


def wait_for_state(deadline_sec: float = 3.0, expected_request_id: str | None = None) -> dict | None:
    end = time.monotonic() + deadline_sec
    while time.monotonic() < end:
        data = _read_json(_path("STATE_FILE"))
        if isinstance(data, dict) and (expected_request_id is None or
                                      data.get("request_id") == expected_request_id):
            return data
        time.sleep(max(0.0, min(0.05, end - time.monotonic())))
    return None


def open_piano_roll(channel: int | None = None, pattern: int | None = None) -> dict:
    """Open an explicit target before staging. Pattern alone uses the selected channel."""
    if channel is None and pattern is None:
        return {"opened": False, "reason": "no channel specified — using the currently-open piano roll"}
    try:
        from .bridge_client import get_client
        result = get_client().call("ui.openPianoRoll", channel=channel, pattern=pattern)
        if not result.get("ok"):
            return {"opened": False, "reason": result.get("error", "Could not select piano roll")}
        return {"opened": True, "channel": result["channel"], "pattern": pattern}
    except Exception as e:
        return {"opened": False,
                "reason": f"Could not select the requested piano roll ({e})."}


def stage_and_run(
    actions: list[dict],
    wait_sec: float = 3.0,
    channel: int | None = None,
    pattern: int | None = None,
    *,
    require_target: bool = False,
    clear_on_trigger_failure: bool = False,
    allow_hotkey_fallback: bool = True,
) -> dict:
    """Queue one or more piano-roll actions, run the pyscript, wait for state.

    Explicit channel or pattern selection must succeed before queueing.
    The require_target keyword remains accepted for existing callers.

    When the server triggered the script but no state came back, the queue is
    emptied, so the edits can't run later by surprise (on the next script run).
    With `clear_on_trigger_failure=True`, the queue is also cleared whenever
    triggering fails or raises so diagnostic probes never wedge subsequent
    controller calls. With `allow_hotkey_fallback=False`, menu trigger failures
    do not fall back to Ctrl+Alt+Y / Cmd+Opt+Y.

    Replacing the notes with none is refused: a transcription or a filter that
    found nothing must not empty the pattern. A clear on its own still does.
    """
    if len(actions) == 2 and actions[0] == {"action": "clear"} and actions[1] == {"action": "add_notes", "notes": []}:
        return {
            "ok": False,
            "error": "There are no notes to write, so the Piano Roll was left as it is.",
            "hint": "To empty it, call piano_roll_clear.",
            "staged_actions": 0,
        }
    if not is_installed():
        return {
            "ok": False,
            "error": (
                "ComposeWithLLM.pyscript is not installed. Run the installer "
                "or copy fl_bridge/piano_roll/ComposeWithLLM.pyscript into "
                + str(_path("PR_DIR"))
            ),
        }

    request_path = _path("REQUEST_FILE")
    with _queue_lock(request_path, wait_sec + 15):
        return _stage_locked(
            actions,
            wait_sec,
            channel,
            pattern,
            request_path,
            clear_on_trigger_failure=clear_on_trigger_failure,
            allow_hotkey_fallback=allow_hotkey_fallback,
        )


def _stage_locked(
    actions,
    wait_sec,
    channel,
    pattern,
    request_path,
    *,
    clear_on_trigger_failure: bool = False,
    allow_hotkey_fallback: bool = True,
):
    global _LAST_NAMED_RUN
    from . import fl_windows
    from .keystroke import send_hotkey_windows

    # A legacy queue may have no target metadata. Keep it tied to its original
    # score by refusing any new selection, append or script trigger while it exists.
    if _has_pending_request(request_path):
        return {"ok": False, "error": "A Piano Roll request is still queued.", "staged_actions": 0,
                "hint": _PENDING_HINT}

    open_status = open_piano_roll(channel, pattern) if channel is not None or pattern is not None else None
    if open_status is not None and not open_status["opened"]:
        return {"ok": False, "error": open_status["reason"], "staged_actions": 0}

    request_id = uuid4().hex
    clear_state()
    # A generated replacement is logically one operation. import_notes builds
    # every note before clearing, then restores native clones on insert failure.
    # Keep the caller's action count and leave other queues in their given order.
    queued = actions
    if (len(actions) == 2 and actions[0] == {"action": "clear"}
            and isinstance(actions[1], dict) and actions[1].get("action") == "add_notes"):
        queued = [{**actions[1], "action": "import_notes", "clear_first": True}]
    _write_json(request_path, {"request_id": request_id, "actions": queued})

    mac_repeat_blocked = False
    if allow_hotkey_fallback and sys.platform == "darwin":
        verified = (
            _LAST_NAMED_RUN is not None
            and time.monotonic() - _LAST_NAMED_RUN < _LAST_NAMED_RUN_TTL_SEC
        )
        if not fl_windows.mac_repeat_fallback_allowed(verified):
            # Blind Cmd+Opt+Y could run an unrelated script; only the named menu is allowed.
            allow_hotkey_fallback = False
            mac_repeat_blocked = True

    try:
        if allow_hotkey_fallback:
            run = fl_windows.run_piano_roll_script(SCRIPT_NAME, _path("PR_DIR"))
        else:
            try:
                run = fl_windows.run_piano_roll_script(
                    SCRIPT_NAME,
                    _path("PR_DIR"),
                    allow_hotkey_fallback=False,
                )
            except TypeError:
                run = fl_windows.run_piano_roll_script(SCRIPT_NAME, _path("PR_DIR"))

        if run["ok"]:
            cand_trigger = run.get("trigger", "tools_menu")
            if not allow_hotkey_fallback and cand_trigger == "hotkey":
                trigger = None
            else:
                trigger = cand_trigger
        elif allow_hotkey_fallback and not run.get("ambiguous") and send_hotkey_windows():
            trigger = "hotkey"
        else:
            trigger = None
        state = wait_for_state(wait_sec, expected_request_id=request_id) if trigger else None
        if state is not None and trigger not in (None, "hotkey"):
            _LAST_NAMED_RUN = time.monotonic()
    except Exception:
        if clear_on_trigger_failure:
            _write_json(request_path, [])
        raise

    # A blind macOS "repeat last script" can fire without ComposeWithLLM running. With no
    # acknowledgement for this request_id the request stays staged for a manual run, unless
    # the caller asked for a clean queue.
    keep_for_manual = (
        trigger == "hotkey" and state is None and sys.platform == "darwin"
        and not clear_on_trigger_failure
    )
    if not keep_for_manual and (
        (trigger and state is None) or (
            clear_on_trigger_failure and (trigger is None or state is None or state.get("errors"))
        )
    ):
        _write_json(request_path, [])

    result = {
        "ok": state is not None and not state.get("errors"),
        "request_id": request_id,
        "trigger": trigger,
        "hotkey_sent": trigger == "hotkey",
        "staged_actions": len(actions),
        "state": state,
        "note": None,
    }
    if state and state.get("errors"):
        result["error"] = state["errors"][0]["error"]
    if keep_for_manual:
        result["note"] = (
            f"Sent Cmd+Opt+Y, but {SCRIPT_NAME} did not acknowledge request {request_id} within "
            f"{wait_sec:g} s. The request is still queued: run Tools > Scripts > {SCRIPT_NAME} in "
            "the original Piano Roll to apply it."
        )
    elif trigger is None:
        reason = run.get("reason") or "hotkey fallback disabled"
        if mac_repeat_blocked:
            reason += (" Set FLMCP_MAC_REPEAT_FALLBACK=1 to allow the Cmd+Opt+Y repeat-last-script"
                       " shortcut")
        if clear_on_trigger_failure:
            result["note"] = (
                f"Could not run {SCRIPT_NAME} ({reason}). The request queue was cleared."
            )
        else:
            result["note"] = (
                f"Could not run {SCRIPT_NAME} ({reason}). Keep the original Piano Roll open and "
                f"run Tools > Scripts > {SCRIPT_NAME}, or press Ctrl+Alt+Y (Cmd+Opt+Y) "
                "if it was the last script run. The edits are queued until then."
            )
    elif state is None and not keep_for_manual:
        result["note"] = (
            f"No state received from {SCRIPT_NAME} within {wait_sec:g} s. The queue was emptied. "
            f"Check the piano roll before retrying. Menu: {run.get('reason') or 'opened'}."
        )
    if open_status is not None:
        result["open_status"] = open_status
    return result


def read_state() -> dict | None:
    """Return the most recent state file without running anything."""
    return _read_json(_path("STATE_FILE"))
