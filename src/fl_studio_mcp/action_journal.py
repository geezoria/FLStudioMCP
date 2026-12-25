"""In-session write journal and rollback planning for MCP tool calls.

Records mutating tool calls executed by an MCPServer instance without issuing
extra bridge reads during normal calls. Supports rollback via:
  1. ``checkpoint`` — restores an automatic mix checkpoint created by the tool.
  2. ``inverse`` — executes an exact deterministic inverse tool/bridge action
     when the call outcome carried sufficient before-state.
  3. ``fl_undo`` — steps FL Studio's native undo stack (`project.undo`). FL's undo
     is global and unscoped: it also reverts manual edits the user made in FL after
     the journaled call, so rollback only fires it with ``allow_global_undo=True``.
  4. ``manual`` — marks non-reversible actions (saves, renders, file exports).

The journal lives in memory unless a ``persist_path`` is given or
``FLMCP_JOURNAL_PATH`` is set; then it is reloaded on start and saved atomically
after every change, so it survives server restarts.
"""

from __future__ import annotations

import hashlib
import json
import logging
import math
import os
import stat
import tempfile
import time
import uuid
from collections import deque
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from threading import Lock
from typing import Any

from . import mix_session, state_store
from .bridge_client import get_client
from .undo_history import step_undo_history

log = logging.getLogger(__name__)

DEFAULT_MAX_ENTRIES = 200
DEFAULT_JOURNAL_TTL_SEC = 7 * 24 * 60 * 60
MAX_ERROR_CHARS = 180
_MAX_UNDO_STEPS = 10
JOURNAL_PATH_ENV = "FLMCP_JOURNAL_PATH"
JOURNAL_FILE_VERSION = 1
_STRATEGIES = frozenset({"checkpoint", "inverse", "fl_undo", "manual", "noop"})
GLOBAL_UNDO_REASON = "global_undo_requires_opt_in"
GLOBAL_UNDO_HINT = (
    "Pass allow_global_undo=True to invoke FL Studio's global Undo "
    "(warning: may undo manual edits made in FL after this call)."
)
PRIOR_SESSION_REASON = "prior_session_requires_opt_in"
PRIOR_SESSION_HINT = (
    "Entry was loaded from a prior server session and may target a different FL project; "
    "verify the same project is open and pass allow_prior_session=True to roll it back."
)

# Tools that mutate external files, connection handles, or undo/journal state itself.
_NON_JOURNALED_TOOLS = frozenset({
    "fl_history",
    "fl_rollback",
    "fl_reconnect",
    "fl_enable_toolsets",
    "fl_job_cancel",
    "mix_checkpoint_save",
    "mix_checkpoint_delete",
    "mix_checkpoint_restore",
    "project_undo",
    "project_redo",
    "project_save_undo",
    # A jam keeps every version of its track itself.
    "dnb_jam",
    "dnb_jam_change",
})

_MANUAL_TOOLS = frozenset({
    "project_save",
    "project_save_as",
    "project_render",
    "project_flp_arrange",
    "project_flp_build",
    "project_flp_add_automation",
    "project_flp_sketch_beat",
    "project_tx_begin",
    "project_tx_queue",
    "project_tx_abort",
    "project_tx_commit",
    "project_version_rollback",
    "project_memory_update",
    "piano_roll_export_midi",
    "piano_roll_export_fsc",
    "piano_roll_import_fsc",
    "piano_roll_set_timeline_selection",
    "audio_slice",
    "audio_capture_live",
    "audio_index_samples",
    "audio_separate_stems",
    "audio_remix_to_flp",
    "audio_synthesize_oneshot",
    "dnb_build",
    "dnb_preview",
    "dnb_analyze",
    "dnb_release",
    "dnb_sound",
    "dnb_listen",
    "plugin_patch_mine_index",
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
    "transport_step_edit",
    "ui_show_window",
    "ui_hide_window",
    "ui_scroll_to_channel",
    "ui_open_piano_roll_for_channel",
    "ui_show_picker",
    "ui_hint",
    "ui_browser_navigate",
    "ui_browser_select",
    "ui_snap_mode",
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
    "mixer_analyze_sections",
    "fl_call_raw",
    "fl_batch",
    # v1.1 tools that write files, the registry or the producer profile, never FL's undo stack.
    "fl_setup",
    "project_midi_to_flp",
    "project_arrange_song",
    "project_style_dna",
    "project_sync_handoff",
    "audio_build_kit",
    "mixer_bounce_stems",
    # v2.0 offline file writers that never touch FL Studio's live undo stack.
    "fl_script_install",
    "project_flp_preview",
})


def _legacy_entry_uid(
    entry_id: int,
    timestamp: str,
    tool: str,
    strategy: str,
    args: dict[str, Any],
    checkpoint: str | None,
    inverse: tuple[str, dict[str, Any]] | None,
) -> str:
    """Deterministic fallback UID for legacy journal entries written without a `uid`."""
    blob = json.dumps(
        [entry_id, timestamp, tool, strategy, args, checkpoint, list(inverse) if inverse else None],
        sort_keys=True,
        separators=(",", ":"),
        default=str,
    ).encode("utf-8")
    return f"legacy-{hashlib.sha256(blob).hexdigest()[:24]}"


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
    from_prior_session: bool = False
    uid: str = field(default_factory=lambda: uuid.uuid4().hex)
    rollback_in_progress: bool = False
    rollback_claim: str | None = None
    undo_steps: int = 1  # how many FL undo steps the call made ("fl_undo" only)

    def as_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {
            "id": self.id,
            "uid": self.uid,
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
        if self.from_prior_session:
            out["from_prior_session"] = True
        if self.rollback_in_progress:
            out["rollback_in_progress"] = True
        if self.undo_steps > 1:
            out["undo_steps"] = self.undo_steps
        return out

    def to_json(self) -> dict[str, Any]:
        out = self.as_dict()
        out["checkpoint"] = self.checkpoint
        out["error"] = self.error
        out["note"] = self.note
        out["inverse"] = [self.inverse[0], self.inverse[1]] if self.inverse else None
        if self.rollback_in_progress:
            out["rollback_in_progress"] = True
            if self.rollback_claim:
                out["rollback_claim"] = self.rollback_claim
        return out

    @classmethod
    def from_json(cls, data: Any) -> JournalEntry | None:
        """Rebuild an entry from `to_json` output, or None when it isn't valid."""
        if not isinstance(data, dict):
            return None
        entry_id, tool, strategy = data.get("id"), data.get("tool"), data.get("strategy")
        if isinstance(entry_id, bool) or not isinstance(entry_id, int) or entry_id < 1:
            return None
        if not isinstance(tool, str) or not tool or not isinstance(strategy, str) or strategy not in _STRATEGIES:
            return None
        args = data.get("args")
        inverse = data.get("inverse")
        parsed_inverse: tuple[str, dict[str, Any]] | None = None
        if inverse is not None:
            if isinstance(inverse, dict):
                inverse = [inverse.get("action"), inverse.get("params")]
            if (not isinstance(inverse, (list, tuple)) or len(inverse) != 2
                    or not isinstance(inverse[0], str) or not isinstance(inverse[1], dict)):
                return None
            parsed_inverse = (inverse[0], dict(inverse[1]))
        if strategy == "inverse" and parsed_inverse is None:
            return None

        def _opt_str(key: str) -> str | None:
            value = data.get(key)
            return value if isinstance(value, str) and value else None

        checkpoint = _opt_str("checkpoint")
        if strategy == "checkpoint" and checkpoint is None:
            return None
        clean_args = args if isinstance(args, dict) else {}
        ts_str = str(data.get("timestamp") or "")
        uid = _opt_str("uid") or _legacy_entry_uid(
            entry_id, ts_str, tool, strategy, clean_args, checkpoint, parsed_inverse,
        )
        rb_in_progress = bool(data.get("rollback_in_progress", False))
        rb_claim = _opt_str("rollback_claim") if rb_in_progress else None
        return cls(
            id=entry_id,
            timestamp=ts_str,
            tool=tool,
            args=clean_args,
            ok=bool(data.get("ok", True)),
            strategy=strategy,
            checkpoint=checkpoint,
            inverse=parsed_inverse,
            error=_truncate_error(_opt_str("error")),
            rolled_back=bool(data.get("rolled_back", False)),
            note=_opt_str("note"),
            uid=uid,
            rollback_in_progress=rb_in_progress,
            rollback_claim=rb_claim,
            undo_steps=_undo_steps(data.get("undo_steps")),
        )


def _truncate_error(error: str | None, *, limit: int = MAX_ERROR_CHARS) -> str | None:
    """Keep stored journal error messages concise (<= `limit` chars) for compact `fl_history` output."""
    if error is None:
        return None
    text = " ".join(str(error).split())
    if not text:
        return None
    if len(text) <= limit:
        return text
    return text[: max(1, limit - 1)].rstrip() + "…"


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


def _undo_steps(value: Any) -> int:
    """A tool's reported `undo_steps`, or 1 when it is missing or implausible."""
    return value if type(value) is int and 1 <= value <= _MAX_UNDO_STEPS else 1


class _PartialUndoError(RuntimeError):
    """Raised when a multi-step FL undo stopped partway through."""

    def __init__(self, done: int, total: int, message: str):
        super().__init__(message)
        self.done = done
        self.total = total


def _undo_in_fl(client: Any, steps: int) -> Any:
    """Step FL's undo stack back `steps` times and return the last reply."""
    outcome: Any = None
    for done in range(steps):
        problem = None
        try:
            outcome = step_undo_history(client, "project.undo")
            if isinstance(outcome, dict) and outcome.get("ok") is False:
                problem = outcome.get("error") or "ok=False"
            elif isinstance(outcome, dict) and outcome.get("history_moved") is False:
                problem = "FL's undo history did not move"
                outcome = {**outcome, "ok": False, "error": problem}
        except Exception as exc:
            if not done:
                raise
            problem = exc
        if problem is not None:
            if not done:
                return outcome
            # Repeating the rollback would undo older edits too, so say how far it got.
            raise _PartialUndoError(
                done,
                steps,
                f"FL undid {done} of {steps} steps, then failed ({problem}). "
                "Undo the rest in FL; don't repeat this rollback.",
            )
    return outcome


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
    preview_note = _v11_preview_note(tool, args if isinstance(args, dict) else {}, result)
    if preview_note is not None:
        return "noop", None, None, preview_note
    if tool == "mixer_fit_eq2_master" and not has_checkpoint and (
        not (isinstance(args, dict) and args.get("apply") is True)
        or (isinstance(result, dict) and not result.get("applied"))
    ):
        return "noop", None, None, "Plan-only EQ2/Limiter fit made no edits."
    if isinstance(result, dict):
        if result.get("dry_run") is True:
            return "noop", None, None, "Dry-run preview made no edits."
        if (
            tool == "plugin_design_to_target"
            and result.get("iterations_used") == 0
            and not isinstance(result.get("iterations_used"), bool)
        ):
            return "noop", None, None, "Closed-loop sound design ran 0 iterations; no plugin parameters were modified."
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
        if (
            tool == "mixer_mute"
            and isinstance(result.get("previous_muted"), bool)
            and isinstance(args.get("track"), int)
        ):
            return "inverse", None, ("mixer.mute", {"track": args["track"], "muted": result["previous_muted"]}), None
        if (
            tool == "mixer_solo"
            and isinstance(result.get("previous_solo"), bool)
            and isinstance(args.get("track"), int)
        ):
            return "inverse", None, ("mixer.solo", {"track": args["track"], "solo": result["previous_solo"]}), None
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


def _v11_preview_note(tool: str, args: dict[str, Any], result: Any) -> str | None:
    """Why a v1.1 file/profile tool call made no edit worth journaling, or None if it did."""
    res = result if isinstance(result, dict) else {}
    if tool == "fl_setup":
        action = str(args.get("action") or "check").strip().lower()
        if action in ("check", "self_test"):
            return f"Setup {action} is read-only."
        if res.get("dry_run") is True or res.get("cancelled") is True:
            return "Setup preview or declined confirmation changed nothing."
        return None
    if tool == "project_style_dna":
        action = str(args.get("action") or "profile_get").strip().lower()
        if action in ("profile_get", "mine") and not res.get("saved"):
            return "Read the producer profile or mined Style DNA without saving."
        return None
    if tool == "project_arrange_song":
        if args.get("commit") is not True or not res.get("committed"):
            return "Arrangement preview: no transaction was committed to the project."
        return None
    if tool == "project_sync_handoff":
        mode = str(args.get("mode") or "status").strip().lower()
        if mode in ("status", "mark_reloaded"):
            return f"Project sync handoff ({mode}) made no FL Studio or file edits."
        if mode == "reload_after_edit" and res.get("reloaded") is False and res.get("manual_reload_required") is True:
            return (
                "Project sync handoff (reload_after_edit) returned manual reload guidance "
                "without modifying FL Studio or disk."
            )
        return None
    if tool == "audio_build_kit":
        if args.get("commit") is not True:
            return "Kit preview: no project transaction was committed (generated kit files stay on disk)."
        return None
    return None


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


def default_journal_path() -> Path:
    """Where the MCP server keeps its persistent journal: `<bridge dir>/action_journal.json`."""
    from .paths import bridge_dir

    return bridge_dir() / "action_journal.json"


def default_state_journal_path() -> Path:
    """Where durable local state keeps the journal: `<state dir>/action_journal.json`."""
    return state_store.state_dir() / "action_journal.json"


def _resolve_persist_path(persist_path: str | Path | None) -> Path | None:
    if persist_path is not None and str(persist_path).strip():
        return Path(persist_path).expanduser()
    env = os.environ.get(JOURNAL_PATH_ENV, "").strip()
    if env:
        return Path(os.path.expandvars(env)).expanduser()
    return None


def _quarantine(path: Path, reason: str, *, expected_bytes: bytes | None = None) -> Path | None:
    return state_store.quarantine_file(path, reason, expected_bytes=expected_bytes)


def _ensure_private_lock_dir(
    lock_dir: Path,
    *,
    check_parent: bool = False,
    allow_chmod: bool = True,
) -> bool:
    """Create (when needed) and verify ``lock_dir`` is a private user-owned directory.

    On POSIX verifies via ``os.lstat`` that neither the checked parent nor ``lock_dir``
    is a symlink, that ``st_uid == os.getuid()``, and that ``lock_dir`` has mode
    ``0o700`` (tightening it when ``allow_chmod`` is True) and is writable.
    """
    uid_fn = getattr(os, "getuid", None)
    is_posix = os.name != "nt" and callable(uid_fn)
    my_uid = uid_fn() if is_posix else None

    try:
        if check_parent:
            parent = lock_dir.parent
            try:
                pst = os.lstat(parent)
            except FileNotFoundError:
                parent.mkdir(parents=True, exist_ok=True)
                pst = os.lstat(parent)
            if stat.S_ISLNK(pst.st_mode) or not stat.S_ISDIR(pst.st_mode):
                return False
            if is_posix and pst.st_uid != my_uid:
                return False

        try:
            st = os.lstat(lock_dir)
        except FileNotFoundError:
            if not allow_chmod:
                return False
            if is_posix:
                lock_dir.mkdir(mode=0o700, parents=True, exist_ok=True)
            else:
                lock_dir.mkdir(parents=True, exist_ok=True)
            st = os.lstat(lock_dir)

        if stat.S_ISLNK(st.st_mode) or not stat.S_ISDIR(st.st_mode):
            return False

        if is_posix:
            if st.st_uid != my_uid:
                return False
            if stat.S_IMODE(st.st_mode) & 0o077:
                if not allow_chmod:
                    return False
                os.chmod(lock_dir, 0o700)
                st = os.lstat(lock_dir)
                if (
                    stat.S_ISLNK(st.st_mode)
                    or not stat.S_ISDIR(st.st_mode)
                    or st.st_uid != my_uid
                    or (stat.S_IMODE(st.st_mode) & 0o077) != 0
                ):
                    return False
            if not os.access(lock_dir, os.W_OK | os.X_OK):
                return False
        else:
            if not os.access(lock_dir, os.W_OK):
                return False
    except OSError:
        return False
    return True


def _path_is_within(path: Path, root: Path) -> bool:
    """Return True when ``path`` resolves inside ``root`` (or equals ``root``)."""
    try:
        resolved_path = Path(state_store.canonical_path_key(path))
        resolved_root = Path(state_store.canonical_path_key(root))
        resolved_path.relative_to(resolved_root)
        return True
    except (OSError, ValueError):
        return False


def _journal_lock_target(path: Path) -> tuple[str, Path]:
    """Return ``(namespace, lock_base_dir)`` for cross-process locking of ``path``.

    Routes lock sentinels to ``state_store.state_dir() / ".locks"`` only when
    ``path`` resides within ``state_store.state_dir()``. External/scratch journal
    paths outside ``state_store.state_dir()`` keep their `.lock` sentinel inside
    ``path.parent / ".locks"`` (even when ``FLMCP_STATE_DIR`` is explicitly set)
    so external journals never leak lock files into the shared state directory.
    Raises ``OSError`` if no safe writable lock directory is available.
    """
    norm = state_store._canonical_lock_path_str(path)
    digest = hashlib.sha256(norm.encode("utf-8")).hexdigest()[:16]
    ns = f"journal_{digest}"

    state_root = state_store.state_dir()
    in_state_dir = _path_is_within(path, state_root)

    if in_state_dir:
        candidates = (
            (state_root / ".locks", True, True),
            (path.parent / ".locks", True, True),
            (path.parent, False, False),
        )
    else:
        candidates = (
            (path.parent / ".locks", True, True),
            (path.parent, False, False),
            (state_root / ".locks", True, True),
        )

    for lock_dir, check_parent, allow_chmod in candidates:
        if _ensure_private_lock_dir(lock_dir, check_parent=check_parent, allow_chmod=allow_chmod):
            return ns, lock_dir

    raise OSError(f"No safe writable private lock directory available for action journal {path}")


def _write_journal_atomic(path: Path, payload: dict[str, Any]) -> bool:
    tmp_name: str | None = None
    try:
        body = json.dumps(payload, ensure_ascii=False, default=str, separators=(",", ":"))
        path.parent.mkdir(parents=True, exist_ok=True)
        fd, tmp_name = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=str(path.parent))
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            handle.write(body)
            handle.flush()
            os.fsync(handle.fileno())
        state_store._replace_with_retry(tmp_name, path)
        tmp_name = None
        return True
    except (OSError, TypeError, ValueError) as exc:
        log.warning("Could not save action journal to %s: %s", path, exc)
        return False
    finally:
        if tmp_name is not None:
            try:
                os.unlink(tmp_name)
            except OSError:
                pass


def _entry_timestamp(entry: JournalEntry) -> float | None:
    raw = str(entry.timestamp or "").strip()
    if not raw:
        return None
    if raw.endswith(("Z", "z")):
        raw = raw[:-1] + "+00:00"
    try:
        dt = datetime.fromisoformat(raw)
    except ValueError:
        return None
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    return dt.timestamp()


def _parse_cleared_at(data: Any) -> float | None:
    if not isinstance(data, dict):
        return None
    raw = data.get("cleared_at")
    if isinstance(raw, (int, float)) and not isinstance(raw, bool) and math.isfinite(raw):
        return float(raw)
    return None


def _entry_before_clear(entry: JournalEntry, cleared_at: float | None) -> bool:
    if cleared_at is None:
        return False
    ts = _entry_timestamp(entry)
    return ts is None or ts < cleared_at


def _entry_is_expired(entry: JournalEntry, *, now_ts: float, max_age_sec: float) -> bool:
    ts = _entry_timestamp(entry)
    if ts is None:
        return True
    return (now_ts - ts) > max_age_sec


class ActionJournal:
    """Thread-safe bounded log of mutating tool calls, optionally persisted to disk.

    `persist_path` (or the `FLMCP_JOURNAL_PATH` environment variable) turns on
    persistence; without either the journal stays in memory. The server passes
    `default_journal_path()` or `default_state_journal_path()`.
    """

    def __init__(
        self,
        max_entries: int = DEFAULT_MAX_ENTRIES,
        *,
        persist_path: str | Path | None = None,
        persist: bool = True,
        max_age_sec: float | None = None,
    ) -> None:
        if max_age_sec is not None and (
            isinstance(max_age_sec, bool)
            or not isinstance(max_age_sec, (int, float))
            or not math.isfinite(max_age_sec)
            or float(max_age_sec) < 0.0
        ):
            raise ValueError("max_age_sec must be a non-negative finite number")
        self._lock = Lock()
        self._max_entries = max(1, max_entries)
        self._entries: deque[JournalEntry] = deque(maxlen=self._max_entries)
        self._next_id = 1
        self._persisted_ids: set[int] = set()
        self._persisted_uids: set[str] = set()
        self._cleared_at: float | None = None
        self._read_only_tools: set[str] = set()
        self._persist_path = _resolve_persist_path(persist_path) if persist else None
        self._max_age_sec = float(max_age_sec) if max_age_sec is not None else None
        self.quarantined_path: Path | None = None
        # Set when the persisted file exists but couldn't be read (AV scan, sharing lock):
        # saving would replace the earlier sessions' history, so saves wait for a re-read.
        self._load_failed = False
        self._load_error: str | None = None
        if self._persist_path is not None:
            self._load()

    @property
    def persist_path(self) -> Path | None:
        return self._persist_path

    # -- persistence -------------------------------------------------------

    @staticmethod
    def _parse_raw_journal(raw: str) -> tuple[bool, Any, list[Any] | None, str | None]:
        try:
            data = json.loads(raw)
        except ValueError as exc:
            return False, None, None, f"invalid JSON: {exc}"
        rows = data.get("entries") if isinstance(data, dict) else data
        if not isinstance(rows, list):
            return False, None, None, "no entries list"
        return True, data, rows, None

    def _hydrate_parsed(
        self, path: Path, data: Any, rows: list[Any],
    ) -> tuple[list[JournalEntry], int, float | None]:
        cleared_at = _parse_cleared_at(data)
        entries = [e for e in (JournalEntry.from_json(row) for row in rows) if e is not None]
        for entry in entries:
            entry.from_prior_session = True
        if len(entries) != len(rows):
            log.warning("Skipped %d invalid entries in action journal %s", len(rows) - len(entries), path)
        entries.sort(key=lambda e: e.id)
        stored_next = data.get("next_id") if isinstance(data, dict) else None
        next_id = max((e.id for e in entries), default=0) + 1
        if isinstance(stored_next, int) and not isinstance(stored_next, bool) and stored_next > next_id:
            next_id = stored_next
        if cleared_at is not None:
            entries = [e for e in entries if not _entry_before_clear(e, cleared_at)]
        if self._max_age_sec is not None:
            now_ts = time.time()
            entries = [e for e in entries if not _entry_is_expired(e, now_ts=now_ts, max_age_sec=self._max_age_sec)]
        return entries, next_id, cleared_at

    def _read_persisted(self, *, _locked: bool = False) -> tuple[list[JournalEntry], int, float | None] | None:
        """Entries, next id, and cleared_at from the persisted file; None when absent or quarantined.

        Verifies supposed corruption under the journal writer lock before quarantining
        so a healthy file newly written by a peer is never quarantined. Raises `OSError`
        when the file exists but can't be read right now.
        """
        path = self._persist_path
        if path is None:
            return None
        corrupt_reason: str | None = None
        try:
            raw = path.read_text(encoding="utf-8")
        except FileNotFoundError:
            return None
        except UnicodeDecodeError:
            corrupt_reason = "not UTF-8"
            raw = ""
        if corrupt_reason is None:
            ok, data, rows, reason = self._parse_raw_journal(raw)
            if ok and rows is not None:
                return self._hydrate_parsed(path, data, rows)
            corrupt_reason = reason or "invalid JSON"

        if _locked:
            self.quarantined_path = _quarantine(path, corrupt_reason)
            return None
        try:
            lock_ns, lock_dir = _journal_lock_target(path)
            with state_store.state_lock(lock_ns, base_dir=lock_dir, always_lock=True):
                re_reason: str | None = None
                try:
                    raw2 = path.read_text(encoding="utf-8")
                except FileNotFoundError:
                    return None
                except UnicodeDecodeError:
                    re_reason = "not UTF-8"
                    raw2 = ""
                if re_reason is None:
                    ok2, data2, rows2, reason2 = self._parse_raw_journal(raw2)
                    if ok2 and rows2 is not None:
                        return self._hydrate_parsed(path, data2, rows2)
                    re_reason = reason2 or corrupt_reason
                self.quarantined_path = _quarantine(path, re_reason)
                return None
        except (OSError, TimeoutError) as exc:
            raise OSError(f"Could not lock action journal {path} to verify corruption: {exc}") from exc

    def _prune_expired_locked(self) -> int:
        """Drop TTL-expired entries while keeping insertion order and `maxlen`. Caller holds `self._lock`."""
        if self._max_age_sec is None or not self._entries:
            return 0
        now_ts = time.time()
        before = len(self._entries)
        kept = [e for e in self._entries if not _entry_is_expired(e, now_ts=now_ts, max_age_sec=self._max_age_sec)]
        dropped = before - len(kept)
        if dropped:
            self._entries.clear()
            self._entries.extend(kept)
        return dropped

    def _load(self) -> None:
        try:
            loaded = self._read_persisted()
        except OSError as exc:
            log.warning("Could not read action journal %s (%s); it will not be overwritten until it can be read",
                        self._persist_path, exc)
            self._load_failed = True
            self._load_error = str(exc) or type(exc).__name__
            return
        if loaded is None:
            return
        entries, next_id, cleared_at = loaded
        with self._lock:
            self._entries.extend(entries)
            self._next_id = next_id
            self._cleared_at = cleared_at
            self._persisted_ids = {e.id for e in self._entries}
            self._persisted_uids = {e.uid for e in self._entries}

    def _recover_failed_load_locked(self, *, _locked: bool = False) -> bool:
        """After a failed initial read, merge the persisted history back in. True when saving is safe.

        Call with `self._lock` held. This session's entries keep their order and are
        renumbered after the persisted ones, so ids stay unique across sessions.
        """
        try:
            loaded = self._read_persisted(_locked=_locked)
        except OSError as exc:
            self._load_error = str(exc) or type(exc).__name__
            return False
        self._load_failed = False
        self._load_error = None
        if loaded is None:
            return True
        prior, prior_next, prior_cleared_at = loaded
        if prior_cleared_at is not None:
            self._cleared_at = (
                prior_cleared_at
                if self._cleared_at is None
                else max(self._cleared_at, prior_cleared_at)
            )
        prior_uids = {e.uid for e in prior}
        current = [
            e for e in self._entries
            if e.uid not in prior_uids and not _entry_before_clear(e, self._cleared_at)
        ]
        offset = max(0, prior_next - min((e.id for e in current), default=prior_next))
        for entry in current:
            entry.id += offset
        self._next_id = max(self._next_id + offset, prior_next)
        self._entries.clear()
        self._entries.extend(prior + current)
        self._persisted_ids.update(e.id for e in prior)
        self._persisted_uids.update(prior_uids)
        log.info("Merged %d persisted action journal entries after an earlier read failure", len(prior))
        return True

    def _merge_and_save_locked(
        self,
        *,
        new_entry: JournalEntry | None = None,
        rolled_back_id: int | None = None,
        rolled_back_uid: str | None = None,
        claim_uid: str | None = None,
        claim_token: str | None = None,
        release_uid: str | None = None,
        downgrade_manual_note: str | None = None,
        full_clear: bool = False,
        _claim_result: list[str] | None = None,
    ) -> bool:
        """Atomically read-modify-write the journal under a cross-process lock.

        Matches entries by stable ``uid`` so concurrent ID=1 collisions never merge
        or roll back an unrelated peer entry. Caller holds ``self._lock``. Never raises.
        """
        path = self._persist_path
        if path is None:
            if new_entry is not None:
                new_entry.id = self._next_id
                self._next_id += 1
                self._entries.append(new_entry)
            if claim_uid is not None and claim_token is not None and _claim_result is not None:
                target = next((e for e in self._entries if e.uid == claim_uid), None)
                if target is None:
                    _claim_result.append("missing")
                elif target.rolled_back:
                    _claim_result.append("already_rolled_back")
                elif target.rollback_in_progress and target.rollback_claim != claim_token:
                    _claim_result.append("already_claimed")
                else:
                    target.rollback_in_progress = True
                    target.rollback_claim = claim_token
                    _claim_result.append("claimed")
            if release_uid is not None:
                for e in self._entries:
                    if e.uid == release_uid and (claim_token is None or e.rollback_claim == claim_token):
                        e.rollback_in_progress = False
                        e.rollback_claim = None
                        if downgrade_manual_note is not None:
                            e.strategy = "manual"
                            e.undo_steps = 1
                            e.note = downgrade_manual_note
            if rolled_back_uid is not None:
                for e in self._entries:
                    if e.uid == rolled_back_uid:
                        e.rolled_back = True
                        e.rollback_in_progress = False
                        e.rollback_claim = None
            elif rolled_back_id is not None:
                for e in self._entries:
                    if e.id == rolled_back_id:
                        e.rolled_back = True
                        e.rollback_in_progress = False
                        e.rollback_claim = None
            return True

        try:
            lock_ns, lock_dir = _journal_lock_target(path)
            with state_store.state_lock(lock_ns, base_dir=lock_dir, always_lock=True):
                if full_clear:
                    try:
                        loaded = self._read_persisted(_locked=True)
                    except OSError:
                        loaded = None
                    next_id = self._next_id
                    prev_cleared_at = self._cleared_at
                    max_entry_ts = max(
                        (ts for ts in (_entry_timestamp(e) for e in self._entries) if ts is not None),
                        default=0.0,
                    )
                    if loaded is not None:
                        disk_entries, disk_next, disk_cleared_at = loaded
                        next_id = max(next_id, disk_next)
                        disk_max_ts = max(
                            (ts for ts in (_entry_timestamp(e) for e in disk_entries) if ts is not None),
                            default=0.0,
                        )
                        max_entry_ts = max(max_entry_ts, disk_max_ts)
                        if disk_cleared_at is not None:
                            prev_cleared_at = (
                                disk_cleared_at
                                if prev_cleared_at is None
                                else max(prev_cleared_at, disk_cleared_at)
                            )
                    cleared_at = time.time()
                    floor_ts = max(max_entry_ts, prev_cleared_at or 0.0)
                    if floor_ts > 0.0 and cleared_at <= floor_ts:
                        cleared_at = floor_ts + 1e-6
                    payload = {
                        "version": JOURNAL_FILE_VERSION,
                        "next_id": next_id,
                        "cleared_at": cleared_at,
                        "entries": [],
                    }
                    if not _write_journal_atomic(path, payload):
                        return False
                    self._next_id = next_id
                    self._cleared_at = cleared_at
                    self._entries.clear()
                    self._persisted_ids.clear()
                    self._persisted_uids.clear()
                    self._load_failed = False
                    self._load_error = None
                    return True

                just_recovered = False
                if self._load_failed:
                    if not self._recover_failed_load_locked(_locked=True):
                        if new_entry is not None:
                            new_entry.id = self._next_id
                            self._next_id += 1
                            self._entries.append(new_entry)
                        if _claim_result is not None:
                            _claim_result.append("io_error")
                        log.warning(
                            "Not saving action journal %s: the existing file still can't be read (%s), "
                            "and writing now would replace its history",
                            path,
                            self._load_error,
                        )
                        return False
                    just_recovered = True

                disk_entries: list[JournalEntry] = []
                disk_next_id = 1
                disk_cleared_at: float | None = None
                if not just_recovered:
                    try:
                        loaded = self._read_persisted(_locked=True)
                    except OSError as exc:
                        if new_entry is not None:
                            new_entry.id = self._next_id
                            self._next_id += 1
                            self._entries.append(new_entry)
                        if _claim_result is not None:
                            _claim_result.append("io_error")
                        log.warning(
                            "Not saving action journal %s: existing file could not be read (%s)",
                            path,
                            exc,
                        )
                        return False
                    if loaded is not None:
                        disk_entries, disk_next_id, disk_cleared_at = loaded

                eff_cleared_at = self._cleared_at
                if disk_cleared_at is not None:
                    eff_cleared_at = (
                        disk_cleared_at
                        if eff_cleared_at is None
                        else max(eff_cleared_at, disk_cleared_at)
                    )

                disk_by_uid = {e.uid: e for e in disk_entries}
                used_ids = {e.id for e in disk_entries}
                local_entries = [
                    e for e in self._entries
                    if e.uid in disk_by_uid or not _entry_before_clear(e, eff_cleared_at)
                ]
                next_free_id = max(self._next_id, disk_next_id, max(used_ids, default=0) + 1)

                # Merge by stable UID; renumber any unsynced local entry whose display id collides.
                merged_by_uid: dict[str, JournalEntry] = dict(disk_by_uid)
                for local_entry in local_entries:
                    existing = disk_by_uid.get(local_entry.uid)
                    if existing is not None:
                        local_entry.id = existing.id
                        if existing.rolled_back:
                            local_entry.rolled_back = True
                        if existing.strategy == "manual" and local_entry.strategy == "fl_undo":
                            local_entry.strategy = "manual"
                            local_entry.undo_steps = 1
                            if existing.note:
                                local_entry.note = existing.note
                        if existing.rollback_in_progress and not local_entry.rolled_back:
                            local_entry.rollback_in_progress = True
                            if existing.rollback_claim:
                                local_entry.rollback_claim = existing.rollback_claim
                        merged_by_uid[local_entry.uid] = local_entry
                    else:
                        if local_entry.id in used_ids or local_entry.id <= 0:
                            local_entry.id = next_free_id
                            next_free_id += 1
                        used_ids.add(local_entry.id)
                        merged_by_uid[local_entry.uid] = local_entry

                if new_entry is not None:
                    if eff_cleared_at is not None:
                        new_ts = _entry_timestamp(new_entry)
                        if new_ts is None or new_ts <= eff_cleared_at:
                            bumped = max(time.time(), eff_cleared_at + 1e-6)
                            new_entry.timestamp = datetime.fromtimestamp(bumped, tz=timezone.utc).isoformat()
                    new_entry.id = next_free_id
                    next_free_id += 1
                    used_ids.add(new_entry.id)
                    merged_by_uid[new_entry.uid] = new_entry

                # Atomic rollback claim / release / finalization matched by UID under lock.
                if claim_uid is not None and claim_token is not None and _claim_result is not None:
                    target = merged_by_uid.get(claim_uid)
                    if target is None:
                        _claim_result.append("missing")
                    elif target.rolled_back:
                        _claim_result.append("already_rolled_back")
                    elif target.rollback_in_progress and target.rollback_claim != claim_token:
                        _claim_result.append("already_claimed")
                    else:
                        target.rollback_in_progress = True
                        target.rollback_claim = claim_token
                        _claim_result.append("claimed")

                if release_uid is not None and release_uid in merged_by_uid:
                    rel = merged_by_uid[release_uid]
                    if claim_token is None or rel.rollback_claim == claim_token:
                        rel.rollback_in_progress = False
                        rel.rollback_claim = None
                        if downgrade_manual_note is not None:
                            rel.strategy = "manual"
                            rel.undo_steps = 1
                            rel.note = downgrade_manual_note

                if rolled_back_uid is not None and rolled_back_uid in merged_by_uid:
                    rb = merged_by_uid[rolled_back_uid]
                    rb.rolled_back = True
                    rb.rollback_in_progress = False
                    rb.rollback_claim = None
                elif rolled_back_id is not None:
                    for e in merged_by_uid.values():
                        if e.id == rolled_back_id:
                            e.rolled_back = True
                            e.rollback_in_progress = False
                            e.rollback_claim = None
                            break

                merged = sorted(merged_by_uid.values(), key=lambda e: (e.id, e.uid))
                if self._max_age_sec is not None:
                    now_ts = time.time()
                    merged = [
                        e for e in merged
                        if not _entry_is_expired(e, now_ts=now_ts, max_age_sec=self._max_age_sec)
                    ]
                merged = merged[-self._max_entries:]

                self._next_id = max(next_free_id, max((e.id for e in merged), default=0) + 1)
                self._cleared_at = eff_cleared_at
                self._entries.clear()
                self._entries.extend(merged)

                payload = {
                    "version": JOURNAL_FILE_VERSION,
                    "next_id": self._next_id,
                    "entries": [e.to_json() for e in self._entries],
                }
                if eff_cleared_at is not None:
                    payload["cleared_at"] = eff_cleared_at
                if _write_journal_atomic(path, payload):
                    self._persisted_ids = {e.id for e in self._entries}
                    self._persisted_uids = {e.uid for e in self._entries}
                    return True
                if claim_uid is not None and _claim_result and _claim_result[-1] == "claimed":
                    if claim_uid in merged_by_uid:
                        merged_by_uid[claim_uid].rollback_in_progress = False
                        merged_by_uid[claim_uid].rollback_claim = None
                    _claim_result[-1] = "io_error"
                return False
        except (OSError, TimeoutError) as exc:
            if new_entry is not None and new_entry.id <= 0:
                new_entry.id = self._next_id
                self._next_id += 1
                self._entries.append(new_entry)
            if _claim_result is not None:
                _claim_result.append("io_error")
            log.warning("Could not lock or save action journal %s: %s", path, exc)
            return False

    def _save_locked(self) -> None:
        """Write the journal atomically. Call with `self._lock` held; never raises."""
        self._merge_and_save_locked()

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
        effective_err = _truncate_error(effective_err)
        strategy, checkpoint, inverse, note = _extract_strategy(tool, safe_args, result, effective_ok)
        with self._lock:
            entry = JournalEntry(
                id=0,
                timestamp=datetime.now(timezone.utc).isoformat(),
                tool=tool,
                args=_summarize_args(safe_args),
                ok=effective_ok,
                strategy=strategy,
                checkpoint=checkpoint,
                inverse=inverse,
                error=effective_err,
                note=note,
                undo_steps=_undo_steps(result.get("undo_steps")) if (
                    strategy == "fl_undo" and isinstance(result, dict)) else 1,
            )
            self._merge_and_save_locked(new_entry=entry)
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
            self._prune_expired_locked()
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
        """Drop every entry, including the persisted history (even one that couldn't be read).

        Returns the number of in-memory entries cleared, or ``0`` if persistence
        locking or writing failed and nothing was cleared.
        """
        with self._lock:
            count = len(self._entries)
            if self._persist_path is None:
                self._entries.clear()
                self._persisted_ids.clear()
                self._persisted_uids.clear()
                self._cleared_at = time.time()
                self._load_failed = False
                self._load_error = None
                return count
            if self._merge_and_save_locked(full_clear=True):
                return count
            return 0

    def mark_rolled_back(self, entry_id: int, *, entry_uid: str | None = None) -> bool:
        """Flag one entry as rolled back (persisted). False when the id/uid isn't journaled."""
        with self._lock:
            target = None
            if entry_uid is not None:
                target = next((e for e in self._entries if e.uid == entry_uid), None)
            if target is None:
                target = next((e for e in self._entries if e.id == entry_id), None)
            if target is not None:
                target.rolled_back = True
                target.rollback_in_progress = False
                target.rollback_claim = None
                self._merge_and_save_locked(rolled_back_uid=target.uid)
                return True
        return False

    def _claim_rollback_entry(self, entry_uid: str, claim_token: str) -> str:
        """Atomically claim ``entry_uid`` as rollback_in_progress under lock before bridge execution."""
        outcome: list[str] = []
        with self._lock:
            self._merge_and_save_locked(
                claim_uid=entry_uid,
                claim_token=claim_token,
                _claim_result=outcome,
            )
        return outcome[-1] if outcome else "io_error"

    def _release_rollback_claim(
        self,
        entry_uid: str,
        claim_token: str,
        *,
        downgrade_manual_note: str | None = None,
    ) -> None:
        with self._lock:
            if downgrade_manual_note is not None:
                for e in self._entries:
                    if e.uid == entry_uid:
                        e.strategy = "manual"
                        e.undo_steps = 1
                        e.note = downgrade_manual_note
                        break
            self._merge_and_save_locked(
                release_uid=entry_uid,
                claim_token=claim_token,
                downgrade_manual_note=downgrade_manual_note,
            )

    def rollback(
        self,
        *,
        steps: int | None = None,
        entry_id: int | None = None,
        dry_run: bool = True,
        allow_fl_undo: bool = True,
        allow_global_undo: bool = False,
        allow_prior_session: bool = False,
        skip_blocked: bool = False,
    ) -> dict[str, Any]:
        """Plan or execute a rollback of the newest active entries.

        Executing stops at the first entry it can't revert (an `fl_undo` entry
        without the global-undo opt-in, a prior-session entry without
        `allow_prior_session`, a `manual` entry): reverting older entries
        underneath a newer edit that stays in place can leave the project in a
        state that never existed. `skip_blocked=True` skips such entries and
        keeps going instead.

        `fl_undo` entries step FL's global undo stack, which also reverts manual
        edits made in FL since the call. They only run when both `allow_fl_undo`
        and `allow_global_undo` are True; otherwise they are skipped with
        `reason="global_undo_requires_opt_in"` and a hint. Entries loaded from a
        prior server session (persisted journal) also require `allow_prior_session=True`
        so restarting the server and opening a different FL project cannot silently
        apply track-indexed inverses or checkpoints to the wrong project.
        """
        if steps is not None and entry_id is not None:
            raise ValueError("Specify either steps or entry_id, not both")
        if entry_id is None:
            steps = 1 if steps is None else steps
            if steps < 1:
                raise ValueError("steps must be at least 1")
        with self._lock:
            self._prune_expired_locked()
            candidates = [
                e for e in reversed(self._entries)
                if not e.rolled_back and not e.rollback_in_progress and e.strategy != "noop"
                and (e.ok or e.strategy == "checkpoint")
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

        global_undo_ok = allow_fl_undo and allow_global_undo
        plan = []
        needs_opt_in = False
        needs_prior_opt_in = False
        for entry in targets:
            strategy_ok = entry.strategy in {"checkpoint", "inverse"} or (
                entry.strategy == "fl_undo" and global_undo_ok
            )
            prior_blocked = bool(entry.from_prior_session) and not allow_prior_session and entry.strategy != "manual"
            actionable = strategy_ok and not prior_blocked
            step_info: dict[str, Any] = {
                "id": entry.id,
                "tool": entry.tool,
                "strategy": entry.strategy,
                "actionable": actionable,
            }
            if entry.undo_steps > 1:
                step_info["undo_steps"] = entry.undo_steps
            if entry.from_prior_session:
                step_info["from_prior_session"] = True
            if entry.checkpoint:
                step_info["checkpoint"] = entry.checkpoint
            if entry.inverse:
                step_info["inverse"] = {"action": entry.inverse[0], "params": entry.inverse[1]}
            if entry.note:
                step_info["note"] = entry.note
            if prior_blocked:
                step_info["requires_opt_in"] = True
                step_info["reason"] = PRIOR_SESSION_REASON
                needs_prior_opt_in = True
            elif entry.strategy == "fl_undo" and allow_fl_undo and not allow_global_undo:
                step_info["requires_opt_in"] = True
                step_info["reason"] = GLOBAL_UNDO_REASON
                needs_opt_in = True
            plan.append(step_info)

        hints = [h for flag, h in ((needs_prior_opt_in, PRIOR_SESSION_HINT), (needs_opt_in, GLOBAL_UNDO_HINT)) if flag]
        combined_hint = " ".join(hints) if hints else None

        if dry_run or not targets:
            preview: dict[str, Any] = {
                "ok": True,
                "dry_run": dry_run,
                "count": len(plan),
                "plan": plan,
            }
            if combined_hint:
                preview["hint"] = combined_hint
            return preview

        client = None
        results: list[dict[str, Any]] = []
        skipped_ids: list[int] = []
        all_ok = True
        stopped_at: int | None = None
        claim_token = f"{os.getpid()}:{uuid.uuid4().hex[:12]}"
        for entry, step_info in zip(targets, plan):
            if not step_info["actionable"]:
                skipped = {**step_info, "ok": False, "skipped": True}
                if step_info.get("reason") == PRIOR_SESSION_REASON:
                    skipped["hint"] = PRIOR_SESSION_HINT
                elif step_info.get("reason") == GLOBAL_UNDO_REASON:
                    skipped["hint"] = GLOBAL_UNDO_HINT
                else:
                    skipped["reason"] = "Requires manual revert or allow_fl_undo=True."
                results.append(skipped)
                skipped_ids.append(entry.id)
                all_ok = False
                if not skip_blocked:
                    stopped_at = entry.id
                    break
                continue
            claim_status = self._claim_rollback_entry(entry.uid, claim_token)
            if claim_status != "claimed":
                reason_map = {
                    "already_rolled_back": "Entry was already rolled back by a concurrent call.",
                    "already_claimed": "Entry rollback is already in progress in another call.",
                    "missing": "Entry is no longer present in the journal.",
                    "io_error": "Could not lock or persist rollback claim before executing.",
                }
                skipped = {
                    **step_info,
                    "ok": False,
                    "skipped": True,
                    "reason": claim_status,
                    "hint": reason_map.get(claim_status, "Rollback claim could not be acquired."),
                }
                results.append(skipped)
                skipped_ids.append(entry.id)
                all_ok = False
                if not skip_blocked:
                    stopped_at = entry.id
                    break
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
                elif entry.strategy == "fl_undo" and global_undo_ok:
                    client = client or get_client()
                    outcome = _undo_in_fl(client, entry.undo_steps)
                    step_ok = not (isinstance(outcome, dict) and outcome.get("ok") is False)
                else:
                    raise RuntimeError(f"Entry {entry.id} has no usable {entry.strategy} data")
                if step_ok:
                    self.mark_rolled_back(entry.id, entry_uid=entry.uid)
                else:
                    self._release_rollback_claim(entry.uid, claim_token)
                    all_ok = False
                results.append({**step_info, "ok": step_ok, "result": outcome})
                if not step_ok and not skip_blocked:
                    stopped_at = entry.id
                    break
            except _PartialUndoError as exc:
                self._release_rollback_claim(
                    entry.uid,
                    claim_token,
                    downgrade_manual_note=(
                        f"Partially rolled back ({exc.done} of {exc.total} FL undo steps ran); "
                        f"undo the remaining {exc.total - exc.done} step(s) in FL."
                    ),
                )
                all_ok = False
                results.append({**step_info, "ok": False, "error": str(exc)})
                if not skip_blocked:
                    stopped_at = entry.id
                    break
            except Exception as exc:
                self._release_rollback_claim(entry.uid, claim_token)
                all_ok = False
                results.append({**step_info, "ok": False, "error": str(exc)})
                if not skip_blocked:
                    stopped_at = entry.id
                    break
        out: dict[str, Any] = {
            "ok": all_ok,
            "dry_run": False,
            "count": len(results),
            "results": results,
            "skipped": skipped_ids,
        }
        remaining = [e.id for e in targets[len(results):]] if stopped_at is not None else []
        if remaining:  # stopped early: older entries were left alone
            out["stopped_at"] = stopped_at
            out["not_attempted"] = remaining
            stop_hint = (
                f"Rollback stopped at entry {stopped_at}, which failed or can't be reverted with these options, "
                "so older entries were left alone rather than reverted underneath it. Revert it by hand, pass "
                "the opt-in it needs, or pass skip_blocked=True to skip blocked/failed entries and keep going."
            )
            combined_hint = f"{combined_hint} {stop_hint}" if combined_hint else stop_hint
        if combined_hint:
            out["hint"] = combined_hint
        return out


_DEFAULT_JOURNAL: ActionJournal | None = None
_DEFAULT_LOCK = Lock()


def get_journal() -> ActionJournal:
    """The process-wide fallback journal (created on first use)."""
    global _DEFAULT_JOURNAL
    with _DEFAULT_LOCK:
        if _DEFAULT_JOURNAL is None:
            _DEFAULT_JOURNAL = ActionJournal()
        return _DEFAULT_JOURNAL
