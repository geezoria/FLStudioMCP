"""Project-level: new / open / save / render / undo / metadata."""

from __future__ import annotations

import logging
from typing import Any, Callable

from ... import (
    action_journal,
    fl_render,
    fl_windows,
    flp_automation,
    flp_builder,
    flp_parser,
    flp_transaction,
    flp_writer,
    job_manager,
    mcp_ux,
    midi_to_flp,
    path_guard,
    project_memory,
    session_console,
    song_arranger,
    state_store,
)
from ...bridge_client import get_client
from ...protocol import RPCError
from .._meta import ToolRegistrar
from . import _flp_ops, _helpers, _live, _memory_dna, _tx_versions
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

# Canonical 33-tool registration order matching the original monolithic tools/project.py.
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
)


def register(tools: ToolRegistrar, journal: Any = None) -> None:
    """Register the project tools. `journal` is the server's live Action Journal
    (what `project_style_dna(action='learn_journal')` learns from)."""
    refs: dict[str, Callable[..., Any]] = {}
    collector = _DeferredRegistrar(refs=refs)
    _live.register(collector)
    _flp_ops.register(collector)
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
    "_same_file",
    "_tx_is_open",
    "_tx_summary",
    "_tx_versions",
    "action_journal",
    "fl_render",
    "fl_windows",
    "flp_automation",
    "flp_builder",
    "flp_parser",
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
    "register",
    "session_console",
    "song_arranger",
    "state_store",
]
