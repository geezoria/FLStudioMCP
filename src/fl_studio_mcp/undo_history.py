"""Step FL Studio's undo history and find out whether it moved."""

from __future__ import annotations

import time
from typing import Any

# FL finished a step 0.1-0.4 s after the command on FL 26.2.3; bigger projects take longer.
_CONFIRM_SEC = 2.0
_POLL_SEC = 0.1


def _place(history: Any) -> tuple[Any, ...] | None:
    if not isinstance(history, dict) or "count" not in history or history.get("error"):
        return None
    return history["count"], history.get("position"), history.get("last")


def step_undo_history(client: Any, action: str) -> Any:
    """Call `project.undo` or `project.redo` and add `history_moved` to the reply.

    FL's API returns nothing and does nothing at the end of the history, so compare
    the history before and after. An older bridge doesn't send the history before
    the step; its reply comes back unchanged.
    """
    reply = client.call(action)
    if not isinstance(reply, dict) or reply.get("ok") is False or "history_before" not in reply:
        return reply
    reply = dict(reply)
    before = _place(reply.pop("history_before"))
    if before is None:
        return reply
    deadline = time.monotonic() + _CONFIRM_SEC
    while True:
        try:
            after = _place(client.call("project.undoHistory"))
        except Exception:  # FL is still busy with the step
            after = None
        if after is not None and after != before:
            reply["history_moved"] = True
            return reply
        if time.monotonic() >= deadline:
            if after is not None:  # without an answer the outcome is unknown
                reply["history_moved"] = False
            return reply
        time.sleep(_POLL_SEC)
