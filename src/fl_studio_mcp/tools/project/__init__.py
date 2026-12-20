"""Project-level: new / open / save / render / undo / metadata."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any, Callable

from ... import (
    action_journal,
    fl_render,
    fl_windows,
    flp_automation,
    flp_builder,
    flp_parser,
    flp_preview,
    flp_transaction,
    flp_writer,
    job_manager,
    mcp_ux,
    midi_to_flp,
    path_guard,
    project_memory,
    project_sync,
    session_console,
    song_arranger,
    state_store,
)
from ...bridge_client import get_client
from ...protocol import RPCError
from .._meta import ToolRegistrar
from . import _flp_ops, _helpers, _live, _memory_dna, _sync, _tx_versions
from ._helpers import (
    _FL_MACRO_PATH_RE,
    REOPEN_CONFIRM_SEC,
    _add_automation_clip,
    _bridge_unavailable,
    _changed_flag_check,
    _DeferredRegistrar,
    _fl_closed,
    _guard_channel_specs,
    _guard_fl_macro_or_path,
    _guard_mixer_chains,
    _guard_optional_path,
    _guard_path_list,
    _guard_tx_paths,
    _journal_entries,
    _record_planned_energy,
    _reopen_fn,
    _resolve_project_path,
    get_tx_manager,
)
from ._live import _CLI_RENDER_LOCK, _RENDER_LOCK_POLL_SEC, _plan_background_render
from ._memory_dna import _auto_populate_memory, _live_snapshot_for_memory, _same_file
from ._tx_versions import _confirm, _not_confirmed, _tx_is_open, _tx_summary

log = logging.getLogger(__name__)

# One manager per server process: pending transactions live in memory between tool calls,
# and persist to `~/.flmcp/state/transactions.json` when explicitly enabled via
# `FLMCP_PERSIST_STATE=1` or `FLMCP_STATE_DIR`.
_TX_MANAGER = flp_transaction.default_manager(
    persist_pending=state_store.env_requests_persistence(),
)

# Canonical 37-tool registration order matching the modularized tools/project package.
_TOOL_ORDER: tuple[str, ...] = (
    "project_inspect_flp",
    "project_audit_flp",
    "project_diff_flp",
    "project_flp_arrange",
    "project_flp_build",
    "project_snapshot",
    "project_metadata",
    "project_new",
    "project_open",
    "project_save",
    "project_save_as",
    "project_undo",
    "project_redo",
    "project_undo_history",
    "project_save_undo",
    "project_render",
    "project_version",
    "project_load_status",
    "project_changed_flag",
    "project_tx_begin",
    "project_tx_queue",
    "project_tx_preview",
    "project_tx_commit",
    "project_tx_abort",
    "project_versions",
    "project_version_diff",
    "project_version_rollback",
    "project_memory_get",
    "project_memory_update",
    "project_flp_add_automation",
    "project_midi_to_flp",
    "project_arrange_song",
    "project_style_dna",
    "project_sync_status",
    "project_sync_handoff",
    "project_flp_preview",
    "project_flp_sketch_beat",
    "project_export_delivery_pack",
)


def _safe_record_console_sync(status: Any) -> None:
    """Push a sync status dict into the Session Console cache without ever failing callers."""
    if not isinstance(status, dict):
        return
    try:
        _helpers._mod("session_console").record_sync_state(status)
    except Exception:  # noqa: BLE001 - console telemetry must never break project ops
        log.debug("could not record sync state to session console", exc_info=True)


def _safe_record_disk_commit(
    out_path: Any,
    *,
    version_id: str | None = None,
    summary: str = "",
    op_count: int = 0,
    source: str = "offline_commit",
) -> None:
    """Record an offline disk write in `project_sync` and refresh Session Console sync state."""
    if not out_path:
        return
    try:
        ps = _helpers._mod("project_sync")
        ps.record_disk_commit(
            out_path,
            version_id=version_id,
            summary=summary,
            op_count=op_count,
            source=source,
        )
        _safe_record_console_sync(ps.get_sync_status(out_path))
    except Exception:  # noqa: BLE001 - sync tracking must never break offline project ops
        log.debug("could not record disk commit sync state for %s", out_path, exc_info=True)


def _safe_record_reloaded(out_path: Any, *, fl_title: str | None = None) -> None:
    """Record a confirmed FL reload in `project_sync` and refresh Session Console sync state."""
    if not out_path:
        return
    try:
        ps = _helpers._mod("project_sync")
        ps.mark_reloaded(out_path, fl_title=fl_title)
        _safe_record_console_sync(ps.get_sync_status(out_path))
    except Exception:  # noqa: BLE001 - sync tracking must never break project ops
        log.debug("could not record reloaded sync state for %s", out_path, exc_info=True)


def _safe_record_live_baseline(
    flp_path: Any,
    *,
    version_id: str | None = None,
    fl_title: str | None = None,
    source: str = "live_save",
) -> None:
    """Record a live FL save baseline in `project_sync` and refresh Session Console sync state."""
    if not flp_path:
        return
    try:
        ps = _helpers._mod("project_sync")
        ps.record_live_baseline(flp_path, version_id=version_id, fl_title=fl_title, source=source)
        _safe_record_console_sync(ps.get_sync_status(flp_path))
    except Exception:  # noqa: BLE001 - sync tracking must never break live save ops
        log.debug("could not record live baseline sync state for %s", flp_path, exc_info=True)


def _resolve_sync_path(
    project_path: str | None,
    *,
    mode: str = "read",
) -> tuple[str | None, dict[str, Any] | None]:
    """Guard an explicit `project_path` or gracefully resolve FL Studio's open project path."""
    guarded = _guard_optional_path(project_path, mode=mode, purpose="project")  # type: ignore[arg-type]
    if guarded is not None:
        if Path(guarded).suffix.lower() != ".flp":
            raise ValueError(f"Expected a .flp project path for sync, got {guarded!r}")
        return guarded, None
    try:
        resolved, err = _resolve_project_path(None)
    except Exception as exc:  # noqa: BLE001 - best-effort live resolution
        log.debug("live project path resolution failed for sync: %s", exc)
        resolved, err = None, {"ok": False, "error": "project_path_unresolved", "detail": str(exc)}
    if resolved:
        path_guard.guard_path(resolved, mode=mode, purpose="project", allow_missing=True)  # type: ignore[arg-type]
        if Path(resolved).suffix.lower() != ".flp":
            raise ValueError(f"Expected a .flp project path for sync, got {resolved!r}")
        return resolved, None
    ps = _helpers._mod("project_sync")
    running = bool(ps._is_fl_running()) if hasattr(ps, "_is_fl_running") else False
    err_dict = err if isinstance(err, dict) else {}
    return None, {
        "ok": False,
        "state": "fl_closed" if not running else "missing",
        "project_path": None,
        "fl_running": running,
        "needs_reload": False,
        "safe_to_edit_offline": False,
        "safe_to_render_cli": False,
        "error": err_dict.get("error") or ("fl_closed" if not running else "unsaved_project"),
        "hint": err_dict.get("hint")
        or "Pass `project_path` explicitly (path to the saved `.flp`) or save the project in FL Studio first.",
    }


def register(tools: ToolRegistrar, journal: Any = None) -> None:
    """Register the project tools. `journal` is the server's live Action Journal
    (what `project_style_dna(action='learn_journal')` learns from)."""
    refs: dict[str, Callable[..., Any]] = {}
    collector = _DeferredRegistrar(refs=refs)
    _live.register(collector)
    _flp_ops.register(collector)
    _sync.register(collector)
    _tx_versions.register(collector)
    _memory_dna.register(collector, journal=journal)

    collected = collector.entries
    expected = set(_TOOL_ORDER)
    actual = set(collected)
    if actual != expected:
        missing = sorted(expected - actual)
        extra = sorted(actual - expected)
        raise RuntimeError(f"Project tool registration mismatch: missing={missing!r}, extra={extra!r}")

    for name in _TOOL_ORDER:
        kind, args, kwargs, fn = collected[name]
        getattr(tools, kind)(*args, **kwargs)(fn)


__all__ = [
    "REOPEN_CONFIRM_SEC",
    "RPCError",
    "_CLI_RENDER_LOCK",
    "_DeferredRegistrar",
    "_FL_MACRO_PATH_RE",
    "_RENDER_LOCK_POLL_SEC",
    "_TOOL_ORDER",
    "_TX_MANAGER",
    "_add_automation_clip",
    "_auto_populate_memory",
    "_bridge_unavailable",
    "_changed_flag_check",
    "_confirm",
    "_fl_closed",
    "_flp_ops",
    "_guard_channel_specs",
    "_guard_fl_macro_or_path",
    "_guard_mixer_chains",
    "_guard_optional_path",
    "_guard_path_list",
    "_guard_tx_paths",
    "_helpers",
    "_journal_entries",
    "_live",
    "_live_snapshot_for_memory",
    "_memory_dna",
    "_not_confirmed",
    "_plan_background_render",
    "_record_planned_energy",
    "_reopen_fn",
    "_resolve_project_path",
    "_resolve_sync_path",
    "_safe_record_console_sync",
    "_safe_record_disk_commit",
    "_safe_record_live_baseline",
    "_safe_record_reloaded",
    "_same_file",
    "_sync",
    "_tx_is_open",
    "_tx_summary",
    "_tx_versions",
    "action_journal",
    "fl_render",
    "fl_windows",
    "flp_automation",
    "flp_builder",
    "flp_parser",
    "flp_preview",
    "flp_transaction",
    "flp_writer",
    "get_client",
    "get_tx_manager",
    "job_manager",
    "log",
    "mcp_ux",
    "midi_to_flp",
    "path_guard",
    "project_memory",
    "project_sync",
    "register",
    "session_console",
    "song_arranger",
    "state_store",
]
