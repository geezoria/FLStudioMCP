"""In-session write journal and rollback planning for MCP tool calls.

Records mutating tool calls executed by an MCPServer instance without issuing
extra bridge reads during normal calls. Supports rollback via:
  1. ``checkpoint`` — restores an automatic mix checkpoint created by the tool.
  2. ``inverse`` — executes an exact deterministic inverse tool/bridge action
     when the call outcome carried sufficient before-state.
  3. ``fl_undo`` — steps FL Studio's native undo stack (`project.undo`).
  4. ``manual`` — marks non-reversible actions (saves, renders, file exports).
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from datetime import datetime, timezone
from threading import Lock
from typing import Any

from . import mix_session
from .bridge_client import get_client

DEFAULT_MAX_ENTRIES = 200

# Tools that mutate external files, connection handles, or undo/journal state itself.
_NON_JOURNALED_TOOLS = frozenset({
    "fl_history",
    "fl_rollback",
    "fl_reconnect",
    "fl_enable_toolsets",
    "mix_checkpoint_save",
    "mix_checkpoint_delete",
    "mix_checkpoint_restore",
    "project_undo",
    "project_redo",
    "project_save_undo",
})

_MANUAL_TOOLS = frozenset({
    "project_save",
    "project_save_as",
    "project_render",
    "project_flp_arrange",
    "project_flp_build",
    "piano_roll_export_midi",
    "piano_roll_set_timeline_selection",
    "audio_slice",
    "audio_capture_live",
    "audio_index_samples",
    "audio_separate_stems",
    "audio_remix_to_flp",
    "voice_record_and_transcribe",
    "voice_open_gui",
    "transport_play",
    "transport_stop",
    "transport_record",
    "transport_tap_tempo",
    "transport_jog",
    "transport_set_position",
    "transport_set_loop_mode",
    "transport_set_playback_speed",
    "transport_toggle_metronome",
    "transport_toggle_countdown_before_recording",
    "transport_set_recording_options",
    "ui_show_window",
    "ui_hide_window",
    "ui_scroll_to_channel",
    "ui_open_piano_roll_for_channel",
    "ui_show_picker",
    "ui_hint",
    "plugin_show_editor",
    "channel_trigger_note",
    "playlist_select_tool",
    "playlist_refresh",
    "arrangement_jump_marker",
    "arrangement_set_selection",
    "arrangement_clear_selection",
    "mixer_select",
    "channel_select",
    "pattern_select",
    "pattern_jump_to_next",
    "pattern_jump_to_previous",
    "mixer_listen",
    "mixer_compare_masking",
    "mixer_peak_watch",
    "fl_call_raw",
    "fl_batch",
})


@dataclass
class JournalEntry:
    id: int
    timestamp: str
    tool: str
    args: dict[str, Any]
    ok: bool
    strategy: str  # "checkpoint" | "inverse" | "fl_undo" | "manual" | "noop"
    checkpoint: str | None = None
    inverse: tuple[str, dict[str, Any]] | None = None
    error: str | None = None
    rolled_back: bool = False
    note: str | None = None

    def as_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {
            "id": self.id,
            "timestamp": self.timestamp,
            "tool": self.tool,
            "args": self.args,
            "ok": self.ok,
            "strategy": self.strategy,
            "rolled_back": self.rolled_back,
        }
        if self.checkpoint:
            out["checkpoint"] = self.checkpoint
        if self.inverse:
            out["inverse"] = {"action": self.inverse[0], "params": self.inverse[1]}
        if self.error:
            out["error"] = self.error
        if self.note:
            out["note"] = self.note
        return out


def _summarize_args(args: dict[str, Any]) -> dict[str, Any]:
    """Keep journal memory bounded when large note lists are passed."""
    compact: dict[str, Any] = {}
    for key, value in args.items():
        if isinstance(value, list) and len(value) > 20:
            compact[key] = {"_summary": f"list({len(value)} items)"}
        elif isinstance(value, str) and len(value) > 500:
            compact[key] = value[:500] + f"...({len(value)} chars)"
        else:
            compact[key] = value
    return compact


def _extract_strategy(
    tool: str,
    args: dict[str, Any],
    result: Any,
    ok: bool,
) -> tuple[str, str | None, tuple[str, dict[str, Any]] | None, str | None]:
    checkpoint = result.get("checkpoint") if isinstance(result, dict) else None
    has_checkpoint = isinstance(checkpoint, str) and bool(checkpoint)
    if not ok:
        if has_checkpoint:
            return (
                "checkpoint",
                checkpoint,
                None,
                "Call failed after saving a checkpoint; rollback restores the pre-call state.",
            )
        return "noop", None, None, "Call failed; nothing to roll back."
    if tool == "plugin_patch_morph" and isinstance(args, dict):
        pm_action = str(args.get("action") or "").strip().lower()
        if pm_action == "list":
            return "noop", None, None, "Listing saved patch snapshots made no edits."
        if pm_action == "snapshot":
            return "manual", None, None, "Saved a local patch snapshot file; FL Studio state was not modified."
    if isinstance(args, dict) and args.get("dry_run") is True:
        return "noop", None, None, "Dry-run preview made no edits."
    if isinstance(result, dict):
        if result.get("dry_run") is True:
            return "noop", None, None, "Dry-run preview made no edits."
        if tool == "mixer_auto_match_reference" and (
            not result.get("iterations")
            or (result.get("rolled_back") and result.get("best_checkpoint") == checkpoint)
        ):
            return "noop", None, None, "No net master mix changes were retained."
        if has_checkpoint:
            return "checkpoint", checkpoint, None, None
        if tool in {"mixer_auto_fix", "mixer_gain_stage", "mixer_organize"} and not (
            result.get("applied") or result.get("plan") or result.get("planned")
        ):
            return "noop", None, None, "No changes were required."
        if tool == "mixer_auto_unmask" and not (result.get("applied_eq_cuts") or result.get("sidechain")):
            return "noop", None, None, "No masking adjustments were required."
        if tool == "mixer_bulk" and not result.get("results"):
            return "noop", None, None, "No matching mixer tracks were modified."
        if tool in {"plugin_shape_sound", "plugin_patch_morph"} and not (
            result.get("applied") or result.get("applied_count")
        ):
            return "noop", None, None, "No plugin parameters were modified."
        # Exact paired preset navigation inverses.
        if tool == "plugin_next_preset":
            return "inverse", None, ("plugins.prevPreset", _plugin_loc(args)), None
        if tool == "plugin_prev_preset":
            return "inverse", None, ("plugins.nextPreset", _plugin_loc(args)), None
        # When a tool explicitly reports its prior value, capture an exact inverse.
        if tool == "transport_set_tempo" and isinstance(result.get("previous_bpm"), (int, float)):
            return "inverse", None, ("transport.setTempo", {"bpm": result["previous_bpm"]}), None
        if (
            tool == "mixer_set_volume_db"
            and isinstance(result.get("previous_db"), (int, float))
            and isinstance(args.get("track"), int)
        ):
            return "inverse", None, ("mixer.setVolumeDb", {"track": args["track"], "db": result["previous_db"]}), None
        if tool == "pattern_move" and isinstance(args.get("direction"), int) and args["direction"] in (-1, 1):
            return "inverse", None, ("patterns.move", {"direction": -args["direction"]}), None
    if tool in _MANUAL_TOOLS:
        return "manual", None, None, "Navigation, playback, or file output requires manual handling."
    if tool == "mixer_load_effect":
        slot = _first_loaded_slot(result)
        track = args.get("track") if isinstance(args, dict) else None
        if slot is not None and isinstance(track, int):
            return (
                "inverse",
                None,
                ("mixer.setSlot", {"track": track, "slot": slot, "enabled": False}),
                "FL's API cannot unload plugins; rollback bypasses the added slot.",
            )
    return "fl_undo", None, None, "Reverts via FL Studio's native undo stack (`project.undo`)."


def _plugin_loc(args: dict[str, Any]) -> dict[str, Any]:
    return {
        "index": args.get("index", 0),
        "slot": args.get("slot", -1),
        "location": args.get("location", "channel"),
    }


def _first_loaded_slot(result: Any) -> int | None:
    if not isinstance(result, dict):
        return None
    loaded = result.get("loaded")
    if isinstance(loaded, list) and len(loaded) == 1 and isinstance(loaded[0], dict):
        slot = loaded[0].get("slot")
        if isinstance(slot, int):
            return slot
    return None


class ActionJournal:
    """Thread-safe bounded in-memory log of mutating tool calls."""

    def __init__(self, max_entries: int = DEFAULT_MAX_ENTRIES) -> None:
        self._lock = Lock()
        self._entries: deque[JournalEntry] = deque(maxlen=max(1, max_entries))
        self._next_id = 1
        self._read_only_tools: set[str] = set()

    def mark_read_only(self, tool_name: str) -> None:
        with self._lock:
            self._read_only_tools.add(tool_name)

    def should_record(self, tool_name: str) -> bool:
        if tool_name in _NON_JOURNALED_TOOLS:
            return False
        with self._lock:
            return tool_name not in self._read_only_tools

    def record(
        self,
        tool: str,
        args: dict[str, Any] | None,
        *,
        result: Any = None,
        ok: bool = True,
        error: str | None = None,
    ) -> JournalEntry | None:
        if not self.should_record(tool):
            return None
        safe_args = dict(args) if isinstance(args, dict) else {}
        effective_ok = bool(ok) and not (isinstance(result, dict) and result.get("ok") is False)
        effective_err = error
        if not effective_err and isinstance(result, dict) and result.get("ok") is False:
            err_val = result.get("error")
            effective_err = str(err_val) if err_val is not None else "Tool returned ok=False"
        strategy, checkpoint, inverse, note = _extract_strategy(tool, safe_args, result, effective_ok)
        with self._lock:
            entry = JournalEntry(
                id=self._next_id,
                timestamp=datetime.now(timezone.utc).isoformat(),
                tool=tool,
                args=_summarize_args(safe_args),
                ok=effective_ok,
                strategy=strategy,
                checkpoint=checkpoint,
                inverse=inverse,
                error=effective_err,
                note=note,
            )
            self._next_id += 1
            self._entries.append(entry)
            return entry

    def history(
        self,
        *,
        limit: int = 25,
        include_failed: bool = True,
        include_rolled_back: bool = True,
        tool_prefix: str | None = None,
    ) -> dict[str, Any]:
        if limit < 1:
            raise ValueError("limit must be at least 1")
        prefix = (tool_prefix or "").strip().lower()
        with self._lock:
            rows = list(reversed(self._entries))
            total = len(self._entries)
        filtered = []
        for entry in rows:
            if not include_failed and not entry.ok:
                continue
            if not include_rolled_back and entry.rolled_back:
                continue
            if prefix and not entry.tool.lower().startswith(prefix):
                continue
            filtered.append(entry.as_dict())
            if len(filtered) >= limit:
                break
        rollbackable = sum(
            1 for entry in rows
            if not entry.rolled_back and (
                (entry.ok and entry.strategy in {"checkpoint", "inverse", "fl_undo"})
                or (not entry.ok and entry.strategy == "checkpoint")
            )
        )
        return {
            "total_recorded": total,
            "rollbackable_count": rollbackable,
            "returned": len(filtered),
            "entries": filtered,
        }

    def clear(self) -> int:
        with self._lock:
            count = len(self._entries)
            self._entries.clear()
            return count

    def rollback(
        self,
        *,
        steps: int | None = None,
        entry_id: int | None = None,
        dry_run: bool = True,
        allow_fl_undo: bool = True,
    ) -> dict[str, Any]:
        if steps is not None and entry_id is not None:
            raise ValueError("Specify either steps or entry_id, not both")
        if entry_id is None:
            steps = 1 if steps is None else steps
            if steps < 1:
                raise ValueError("steps must be at least 1")
        with self._lock:
            candidates = [
                e for e in reversed(self._entries)
                if not e.rolled_back and e.strategy != "noop" and (e.ok or e.strategy == "checkpoint")
            ]
        if entry_id is not None:
            targets: list[JournalEntry] = []
            found = False
            for entry in candidates:
                targets.append(entry)
                if entry.id == entry_id:
                    found = True
                    break
            if not found:
                raise ValueError(f"Active journal entry {entry_id} not found")
        else:
            targets = candidates[:steps]

        plan = []
        for entry in targets:
            actionable = entry.strategy in {"checkpoint", "inverse"} or (
                entry.strategy == "fl_undo" and allow_fl_undo
            )
            step_info: dict[str, Any] = {
                "id": entry.id,
                "tool": entry.tool,
                "strategy": entry.strategy,
                "actionable": actionable,
            }
            if entry.checkpoint:
                step_info["checkpoint"] = entry.checkpoint
            if entry.inverse:
                step_info["inverse"] = {"action": entry.inverse[0], "params": entry.inverse[1]}
            if entry.note:
                step_info["note"] = entry.note
            plan.append(step_info)

        if dry_run or not targets:
            return {
                "ok": True,
                "dry_run": dry_run,
                "count": len(plan),
                "plan": plan,
            }

        client = None
        results: list[dict[str, Any]] = []
        all_ok = True
        for entry, step_info in zip(targets, plan):
            if not step_info["actionable"]:
                skipped = {**step_info, "ok": False, "skipped": True,
                           "reason": "Requires manual revert or allow_fl_undo=True."}
                results.append(skipped)
                all_ok = False
                continue
            try:
                if entry.strategy == "checkpoint" and entry.checkpoint:
                    outcome = mix_session.restore(entry.checkpoint, dry_run=False)
                    step_ok = bool(outcome.get("ok"))
                elif entry.strategy == "inverse" and entry.inverse:
                    client = client or get_client()
                    act, params = entry.inverse
                    outcome = client.call(act, **params)
                    step_ok = not (isinstance(outcome, dict) and outcome.get("ok") is False)
                else:
                    client = client or get_client()
                    outcome = client.call("project.undo")
                    step_ok = not (isinstance(outcome, dict) and outcome.get("ok") is False)
                if step_ok:
                    with self._lock:
                        entry.rolled_back = True
                else:
                    all_ok = False
                results.append({**step_info, "ok": step_ok, "result": outcome})
            except Exception as exc:
                all_ok = False
                results.append({**step_info, "ok": False, "error": str(exc)})
                break
        return {
            "ok": all_ok,
            "dry_run": False,
            "count": len(results),
            "results": results,
        }


_DEFAULT_JOURNAL = ActionJournal()


def get_journal() -> ActionJournal:
    return _DEFAULT_JOURNAL
