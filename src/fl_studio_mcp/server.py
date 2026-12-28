"""fLMCP MCP server.

Run with:
    python -m fl_studio_mcp
or:
    flmcp
"""

from __future__ import annotations

import contextvars
import copy
import functools
import inspect
import json
import logging
import math
import os
import socket
import sys
import threading
from pathlib import Path
from typing import Any

from anyio import Lock
from mcp.server.context import CallNext, HandlerResult, ServerRequestContext
from mcp.server.mcpserver import MCPServer
from mcp.types import CallToolResult, TextContent
from pydantic_core import to_json

from . import __version__, action_journal, http_auth, prompts, session_console, state_store
from .action_journal import ActionJournal
from .resources import project as r_project
from .tools import _toolsets, meta
from .tools._compact import COMPACT_ROUTER_NAMES, ROUTER_DEFS, resolve_router_action_candidates
from .tools.mixer import _PREFLIGHT_BULK_PATTERN, _compile_bulk_pattern

LOG_LEVEL = os.environ.get("FL_MCP_LOG_LEVEL", "INFO").upper()
logging.basicConfig(
    level=LOG_LEVEL,
    format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    stream=sys.stderr,
)

log = logging.getLogger("fl_studio_mcp")


# Pure-offline / local-only tools that never touch live FL Studio state,
# Piano Roll IPC files, or shared window focus, so they bypass `fl_state_lock`.
OFFLINE_NON_BLOCKING_TOOLS: frozenset[str] = frozenset({
    # Offline audio DSP, stems, sample library & structure extraction
    "audio_separate_stems",
    "audio_remix_to_flp",
    "audio_index_samples",
    "audio_search_samples",
    "audio_loudness_report",
    "audio_delivery_check",
    "audio_compare_reference",
    "audio_analyze",
    "audio_slice",
    "audio_synthesize_oneshot",
    "audio_transcribe_drums",
    "audio_transcribe_bass",
    "audio_transcribe_chords",
    "audio_extract_groove",
    "audio_extract_structure",
    "audio_musical_critique",
    "voice_transcribe_file",
    # DnB specs, analysis, sounds and jams (`dnb_build` and `dnb_release` may render through FL)
    "dnb_idea",
    "dnb_preview",
    "dnb_analyze",
    "dnb_compare",
    "dnb_sound",
    "dnb_listen",
    "dnb_jam",
    "dnb_jam_change",
    # Local Patch Mine SQLite / preset disk indexing & search
    "plugin_patch_mine_index",
    "plugin_patch_mine_search",
    # Offline FLP inspection, preview, diffing, compilation, versions, sync status, memory & Style DNA
    "project_inspect_flp",
    "project_audit_flp",
    "project_diff_flp",
    "project_flp_arrange",
    "project_flp_build",
    "project_flp_add_automation",
    "project_flp_preview",
    "project_flp_sketch_beat",
    # `project_export_delivery_pack` is non-blocking only for dry runs or `renderer='preview'`
    # (see `_is_non_blocking_delivery_pack`); live `auto`/`fl` renders may invoke FL Studio CLI.
    "project_midi_to_flp",
    # `project_arrange_song` is non-blocking only when `commit` is falsy
    # (see `_is_non_blocking_arrange_song`); `commit=True` probes live FL `project.changedFlag`.
    "project_tx_begin",
    "project_tx_queue",
    "project_tx_preview",
    # `project_tx_commit` probes FL Studio's live `project.changedFlag` (and may reopen FL),
    # so it stays serialized behind `fl_state_lock` like `project_version_rollback`.
    "project_tx_abort",
    "project_tx_status",
    "project_versions",
    "project_version_diff",
    "project_sync_status",
    # `project_memory_get` is non-blocking only with `auto_populate=False`: its default
    # auto-population reads the live FL project (see `_is_non_blocking_memory_get`).
    "project_memory_update",
    "project_style_dna",
    # Offline .fsc score I/O & FL 2026 script studio tools
    "piano_roll_export_fsc",
    "piano_roll_import_fsc",
    "fl_script_list",
    "fl_script_generate",
    "fl_script_install",
    # Local server discovery, benchmark, journal, background jobs & the takes store.
    # `fl_setup` is non-blocking only for `action='check'` (see `_is_non_blocking_setup`);
    # `fl_take_keep`/`fl_take_discard` drive the live bridge and stay serialized.
    "fl_list_toolsets",
    "fl_search_tools",
    "fl_run_benchmark",
    "fl_history",
    "fl_job_status",
    "fl_job_list",
    "fl_job_cancel",
    "fl_job_result",
    "fl_take_list",
})

# Only live FL Studio bridge resources acquire `fl_state_lock`. Local resources
# (`fl://profile`, `fl://telemetry`, `ui://flmcp/session-console`) stay non-blocking.
LIVE_FL_RESOURCES: frozenset[str] = frozenset({
    "fl://status",
    "fl://project",
    "fl://transport",
    "fl://channels",
    "fl://mixer",
    "fl://patterns",
    "fl://playlist",
})

_ROUTER_PREFIXES: dict[str, tuple[str, ...]] = {r.name: r.prefixes for r in ROUTER_DEFS}


def _is_non_blocking_setup(args: Any) -> bool:
    """Only read-only offline `fl_setup(action='check')` skips `fl_state_lock`.

    `self_test` pings the live bridge (and optionally tests the Piano Roll), and
    mutating setup actions write scripts/registry, so all of them stay serialized.
    """
    args = _readable_args(args)
    if args is None:
        return True
    if not isinstance(args, dict):
        return False
    action = args.get("action")
    if action is None:
        return True
    return str(action).strip().lower() == "check"


def _is_non_blocking_memory_get(args: Any) -> bool:
    """`project_memory_get` skips the FL lock only when it can't touch FL (`auto_populate=False`)."""
    args = _readable_args(args)
    return isinstance(args, dict) and args.get("auto_populate") is False


def _is_non_blocking_match_reference(args: Any) -> bool:
    """`mixer_match_reference` skips the FL lock when comparing offline `mix_path` or `flp_path`."""
    args = _readable_args(args)
    if not isinstance(args, dict):
        return False
    # MCP 2 turns the string "null" into None for optional parameters, which means a live capture.
    return any(
        isinstance(value, str) and value.strip() not in ("", "null")
        for value in (args.get("mix_path"), args.get("flp_path"))
    )


# The strings Pydantic v2 accepts for a `bool` field: the lock must read a flag as the tool will.
_PYDANTIC_TRUE: frozenset[str] = frozenset({"1", "true", "t", "yes", "y", "on"})
_PYDANTIC_FALSE: frozenset[str] = frozenset({"0", "false", "f", "no", "n", "off"})

# Stands in for arguments that can't be read. It isn't a dict, so each classifier fails closed.
_UNREADABLE_ARGS = object()


def _is_truthy_flag(raw: Any) -> bool:
    """True when Pydantic v2 could validate `raw` as `True`."""
    if isinstance(raw, bool):
        return raw
    if isinstance(raw, str):
        return raw.strip().lower() in _PYDANTIC_TRUE
    if isinstance(raw, float):
        return math.isfinite(raw) and raw != 0.0
    return isinstance(raw, int) and raw != 0


def _is_falsy_flag(raw: Any) -> bool:
    """True when `raw` is certainly off. Values that are neither truthy nor falsy are ambiguous."""
    if raw is None:
        return True
    if isinstance(raw, str):
        return raw.strip().lower() in _PYDANTIC_FALSE
    return isinstance(raw, (bool, int, float)) and raw == 0


def _readable_args(raw: Any) -> Any:
    """Arguments as the tool will see them: a dict, None when absent, or `_UNREADABLE_ARGS`.

    MCP 2 decodes a JSON string passed for a dict parameter after this middleware runs, so
    `args='{"commit": true}'` has to be decoded here too.
    """
    if raw is None or isinstance(raw, dict):
        return raw
    if isinstance(raw, str):
        try:
            parsed = json.loads(raw)
        except (ValueError, RecursionError):
            return _UNREADABLE_ARGS
        if isinstance(parsed, dict):
            return parsed
    return _UNREADABLE_ARGS


_FL_RENDERER_VALUES: frozenset[str] = frozenset({"fl", "fl_studio", "fl64", "osxfl"})


def _is_non_blocking_delivery_pack(args: Any) -> bool:
    """`project_export_delivery_pack` skips the FL lock only for dry runs or pure-preview renders."""
    args = _readable_args(args)
    if args is None:
        return True
    if not isinstance(args, dict):
        return False
    if "dry_run" in args:
        if _is_truthy_flag(args.get("dry_run")):
            return True
    else:
        # Compact router aliases (`apply=True` / `execute=True`) invert into `dry_run=False`.
        if _is_falsy_flag(args.get("apply")) and _is_falsy_flag(args.get("execute")):
            return True
    stems_r = str(args.get("stems_renderer") or "auto").strip().lower()
    if stems_r in _FL_RENDERER_VALUES:
        return False
    return str(args.get("renderer") or "auto").strip().lower() == "preview"


def _is_non_blocking_arrange_song(args: Any) -> bool:
    """`project_arrange_song` skips the FL lock only when `commit` is falsy (preview only)."""
    args = _readable_args(args)
    if args is None:
        return True
    return isinstance(args, dict) and _is_falsy_flag(args.get("commit"))


def _is_non_blocking_tool_call(tool_name: str | None, tool_args: Any) -> bool:
    """True when a flat tool or compact router call is purely offline and needs no FL lock."""
    if not isinstance(tool_name, str):
        return False
    name = tool_name.strip().lower()
    if name in OFFLINE_NON_BLOCKING_TOOLS:
        return True
    if name == "fl_setup":
        return _is_non_blocking_setup(tool_args)
    if name == "project_memory_get":
        return _is_non_blocking_memory_get(tool_args)
    if name == "mixer_match_reference":
        return _is_non_blocking_match_reference(tool_args)
    if name == "project_export_delivery_pack":
        return _is_non_blocking_delivery_pack(tool_args)
    if name == "project_arrange_song":
        return _is_non_blocking_arrange_song(tool_args)
    if name in _ROUTER_PREFIXES:
        tool_args = _readable_args(tool_args)
        if not isinstance(tool_args, dict):
            return False
        raw_action = tool_args.get("action")
        if not isinstance(raw_action, str):
            return False
        act = raw_action.strip().lower()
        if not act or act == "help":
            return True
        candidates = resolve_router_action_candidates(name, act)
        if any(cand in OFFLINE_NON_BLOCKING_TOOLS for cand in candidates):
            return True
        if "fl_setup" in candidates:
            return _is_non_blocking_setup(tool_args.get("args"))
        if "project_memory_get" in candidates:
            return _is_non_blocking_memory_get(tool_args.get("args"))
        if "mixer_match_reference" in candidates:
            return _is_non_blocking_match_reference(tool_args.get("args"))
        if "project_export_delivery_pack" in candidates or (
            name in ("fl_flp", "fl_project") and act == "delivery_pack"
        ):
            return _is_non_blocking_delivery_pack(tool_args.get("args"))
        if "project_arrange_song" in candidates:
            return _is_non_blocking_arrange_song(tool_args.get("args"))
    return False


def _is_live_fl_resource(params: Any) -> bool:
    raw_uri = params.get("uri") if isinstance(params, dict) else getattr(params, "uri", None)
    if raw_uri is None:
        return False
    return str(raw_uri).strip() in LIVE_FL_RESOURCES


def _extract_result_payload(inner: Any) -> Any:
    """Extract a JSON-safe summary from a `CallToolResult` without duplicating base64 media."""
    structured = getattr(inner, "structured_content", None)
    if structured is not None:
        return structured
    structured = getattr(inner, "structuredContent", None)
    if structured is not None:
        return structured
    content = getattr(inner, "content", None) or []
    for block in content:
        text = getattr(block, "text", None)
        if isinstance(text, str) and text.strip():
            try:
                parsed = json.loads(text)
            except ValueError:
                return None
            return parsed if isinstance(parsed, dict) else None
    return None


def _compact_json_text(outcome: Any) -> None:
    """Keep both MCP representations, removing only the SDK's duplicate indentation."""
    result = getattr(outcome, "root", outcome)
    if not isinstance(result, dict) or result.get("isError") or result.get("is_error"):
        return
    blocks = result.get("content")
    data = result.get("structuredContent")
    if data is None or not isinstance(blocks, list) or len(blocks) != 1:
        return
    block = blocks[0]
    if not isinstance(block, dict) or block.get("type") != "text":
        return
    text = block.get("text")
    if not isinstance(text, str) or not 512 <= len(text) <= 2_000_000:
        return
    # SDK versions and tools may supply their own summaries or richer text.
    # Require the exact generated representation before touching a single byte.
    if text.startswith("{\n") and to_json(data, indent=2, fallback=str).decode() == text:
        block["text"] = to_json(data, fallback=str).decode()


def _record_call_outcome(journal: ActionJournal, name: str, args: Any, outcome: Any) -> None:
    if name in COMPACT_ROUTER_NAMES or not journal.should_record(name):
        return
    safe_args = dict(args) if isinstance(args, dict) else {}
    inner = getattr(outcome, "root", outcome)
    if isinstance(inner, CallToolResult) or hasattr(inner, "is_error"):
        if getattr(inner, "is_error", False):
            content = getattr(inner, "content", None) or []
            err_text = next(
                (
                    getattr(block, "text")
                    for block in content
                    if isinstance(getattr(block, "text", None), str) and getattr(block, "text")
                ),
                "Tool error",
            )
            journal.record(name, safe_args, ok=False, error=str(err_text))
        else:
            journal.record(name, safe_args, result=_extract_result_payload(inner), ok=True)
    elif isinstance(inner, dict):
        if inner.get("isError") or inner.get("is_error"):
            content = inner.get("content") or []
            err_text = next(
                (
                    block.get("text")
                    for block in content
                    if isinstance(block, dict) and isinstance(block.get("text"), str) and block.get("text")
                ),
                "Tool error",
            )
            journal.record(name, safe_args, ok=False, error=str(err_text))
        else:
            payload = inner.get("structuredContent", inner.get("structured_content", inner))
            journal.record(name, safe_args, result=payload, ok=True)
    else:
        journal.record(name, safe_args, result=inner, ok=True)


_TRUTHY = {"1", "true", "yes", "on"}
_FALSY = {"0", "false", "no", "off"}

_DURABLE_STATE_LOCK = threading.Lock()
_DURABLE_STATE_CONFIG: tuple[bool, Path | None] | None = None

_TOOLSETS_OVERRIDE: contextvars.ContextVar[str | None] = contextvars.ContextVar(
    "_flmcp_toolsets_override",
    default=None,
)
_TOOLSETS_HOOK_LOCK = threading.Lock()


def _install_toolsets_env_hook() -> None:
    """Wrap `_toolsets._env_names` once so `build_app(toolsets=...)` never mutates `os.environ`."""
    with _TOOLSETS_HOOK_LOCK:
        current = _toolsets._env_names
        if getattr(current, "_flmcp_toolsets_override_hook", False):
            return

        def _env_names_with_override(key: str) -> set[str]:
            if key == "FLMCP_TOOLSETS":
                override = _TOOLSETS_OVERRIDE.get()
                if override is not None:
                    out: set[str] = set()
                    for raw_part in override.split(","):
                        token = raw_part.strip()
                        if not token or _toolsets._MCPB_PLACEHOLDER_RE.fullmatch(token):
                            continue
                        out.add(token.lower())
                    return out
            return current(key)

        _env_names_with_override._flmcp_toolsets_override_hook = True  # type: ignore[attr-defined]
        _toolsets._env_names = _env_names_with_override


def _configure_durable_state() -> bool:
    """Configure durable on-disk state managers when requested via `FLMCP_STATE_DIR` or `FLMCP_PERSIST_STATE`.

    Idempotent for repeated `build_app()` calls with the same configuration (never
    tears down active background jobs or replaces live managers), and tears down
    persistence back to in-memory singletons whenever persistence is turned off.
    """
    global _DURABLE_STATE_CONFIG
    with _DURABLE_STATE_LOCK:
        from . import flp_transaction, job_manager, project_sync, variations
        from .tools import project as project_tools

        if not state_store.env_requests_persistence():
            if bool(getattr(variations._STORE, "_persist", False)):
                variations.configure_takes_store(persist=False)
            if bool(getattr(job_manager._default, "_persist", False)):
                job_manager.configure_job_manager(persist=False)
            if bool(getattr(project_tools._TX_MANAGER, "_persist_pending", False)):
                project_tools._TX_MANAGER = flp_transaction.default_manager(persist_pending=False)
            if bool(getattr(project_sync._default, "_persist", False)):
                project_sync.configure_sync_tracker(persist=False)
            _DURABLE_STATE_CONFIG = (False, None)
            return False

        target_dir = state_store.state_dir().expanduser()
        takes_store = variations._STORE
        jobs_mgr = job_manager._default
        tx_mgr = project_tools._TX_MANAGER
        sync_tracker = project_sync._default

        if not (
            takes_store is not None
            and bool(getattr(takes_store, "_persist", False))
            and getattr(takes_store, "_state_dir", None) == target_dir
        ):
            variations.configure_takes_store(persist=True, state_dir=target_dir)

        if not (
            jobs_mgr is not None
            and not bool(getattr(jobs_mgr, "_closed", False))
            and bool(getattr(jobs_mgr, "_persist", False))
            and getattr(jobs_mgr, "_state_dir", None) == target_dir
        ):
            job_manager.configure_job_manager(persist=True, state_dir=target_dir)

        if not (
            tx_mgr is not None
            and bool(getattr(tx_mgr, "_persist_pending", False))
            and getattr(tx_mgr, "_state_dir", None) == target_dir
        ):
            project_tools._TX_MANAGER = flp_transaction.default_manager(
                persist_pending=True,
                state_dir=target_dir,
            )

        if not (
            sync_tracker is not None
            and bool(getattr(sync_tracker, "_persist", False))
            and getattr(sync_tracker, "_state_dir", None) == target_dir
        ):
            project_sync.configure_sync_tracker(persist=True, state_dir=target_dir)

        _DURABLE_STATE_CONFIG = (True, target_dir)
        return True


def _make_journal() -> ActionJournal:
    """In-memory journal by default; persisted when durable state or journal env opts in."""
    raw_persist = os.environ.get("FLMCP_JOURNAL_PERSIST", "").strip().lower()
    explicit = os.environ.get("FLMCP_JOURNAL_PATH", "").strip()
    jp_disabled = raw_persist in _FALSY
    jp_enabled = raw_persist in _TRUTHY
    state_persist = state_store.env_requests_persistence()

    if jp_disabled and not explicit:
        return ActionJournal(persist=False)

    use_state_path = False
    if explicit:
        path: Any = explicit
    elif state_persist:
        path_fn = getattr(action_journal, "default_state_journal_path", None) or getattr(
            action_journal, "default_journal_path", None,
        )
        if path_fn is None:
            return ActionJournal(persist=False)
        path = path_fn()
        use_state_path = True
    elif jp_enabled:
        default_path_fn = getattr(action_journal, "default_journal_path", None)
        if default_path_fn is None:
            return ActionJournal(persist=False)
        path = default_path_fn()
    else:
        return ActionJournal(persist=False)

    try:
        params = inspect.signature(ActionJournal).parameters
        key = next((k for k in ("path", "persist_path", "journal_path") if k in params), None)
        if key is None:
            log.warning("ActionJournal has no path parameter; journal stays in memory")
            return ActionJournal(persist=False)
        kwargs: dict[str, Any] = {key: path}
        if use_state_path and "max_age_sec" in params:
            ttl = getattr(action_journal, "DEFAULT_JOURNAL_TTL_SEC", None)
            if ttl is not None:
                kwargs["max_age_sec"] = ttl
        return ActionJournal(**kwargs)
    except Exception as exc:  # never let a bad journal path stop the server
        log.warning("journal persistence disabled: %s", exc)
        return ActionJournal(persist=False)


def _register_session_console(mcp: MCPServer) -> None:
    @mcp.resource(
        session_console.CONSOLE_RESOURCE_URI,
        name="session_console",
        title="fLMCP Session Console",
        description=(
            "Interactive FL Studio session console (version timeline, energy curve, "
            "A/B audio player, takes, background jobs, patch morph & rollback)."
        ),
        mime_type=session_console.CONSOLE_MIME_TYPE,
        meta=copy.deepcopy(session_console.CONSOLE_RESOURCE_META),
    )
    async def session_console_resource() -> str:
        names = {t.name for t in await mcp.list_tools()}
        active_routers = names & COMPACT_ROUTER_NAMES
        compact = bool(active_routers & {"fl_project", "fl_flp", "fl_plugins", "fl_transport"})
        initial_state: dict[str, Any] = {
            "tools": meta.console_tool_names(compact, active_routers=active_routers),
            "tool_actions": meta.console_tool_actions(compact, active_routers=active_routers),
        }
        initial_state.update(_latest_console_telemetry())
        return session_console.build_console_html(initial_state)


def _latest_console_telemetry() -> dict[str, Any]:
    """Latest energy/meter telemetry for the console, when `session_console` provides it."""
    fn = getattr(session_console, "latest_telemetry", None)
    if not callable(fn):
        return {}
    try:
        telemetry = fn()
    except Exception as exc:  # telemetry is a nicety; never break the resource over it
        log.debug("session console telemetry unavailable: %s", exc)
        return {}
    if not isinstance(telemetry, dict):
        return {}
    # Never let telemetry override the console's tool wiring.
    return {k: v for k, v in telemetry.items() if k not in {"tools", "tool_actions"}}


def _register_live_resources(mcp: MCPServer) -> None:
    @mcp.resource(
        "fl://profile",
        name="producer_profile",
        title="Producer Style DNA Profile",
        description="Global Producer Style DNA profile: defaults, preferred plugins, FX chains and loudness targets.",
        mime_type="application/json",
    )
    def producer_profile_resource() -> str:
        """Global Producer Style DNA profile as JSON."""
        try:
            from . import project_memory

            return json.dumps(project_memory.load_producer_profile(), indent=2, ensure_ascii=False)
        except Exception as exc:
            log.debug("producer profile resource failed: %s", exc)
            return json.dumps({"ok": False, "error": str(exc)}, indent=2)

    @mcp.resource(
        "fl://telemetry",
        name="session_telemetry",
        title="fLMCP Live Telemetry and Jobs",
        description="Latest session loudness/energy telemetry combined with active and recent background jobs.",
        mime_type="application/json",
    )
    def telemetry_resource() -> str:
        """Latest session telemetry and background job status as JSON."""
        try:
            from . import job_manager

            telemetry = _latest_console_telemetry()
            jobs = job_manager.get_job_manager().list_jobs(include_finished=True, limit=15)
            active_jobs = [job for job in jobs if not job.get("done")]
            payload: dict[str, Any] = {
                **telemetry,
                "jobs": jobs,
                "active_job_count": len(active_jobs),
            }
            return json.dumps(payload, indent=2, ensure_ascii=False)
        except Exception as exc:
            log.debug("telemetry resource failed: %s", exc)
            return json.dumps({"ok": False, "error": str(exc)}, indent=2)


def build_app(
    *,
    toolsets: str | None = None,
    token_verifier: Any = None,
    auth_settings: Any = None,
    transport_security: Any = None,
) -> MCPServer:
    if toolsets is not None and not isinstance(toolsets, str):
        raise ValueError(f"toolsets must be a string or None, got {type(toolsets).__name__}")
    if (token_verifier is None) != (auth_settings is None):
        raise ValueError("token_verifier and auth_settings must both be provided or both be None")
    _configure_durable_state()
    fl_state_lock = Lock()
    journal = _make_journal()

    async def serialize_fl_calls(ctx: ServerRequestContext, call_next: CallNext) -> HandlerResult:
        params = ctx.params or {}
        tool_name = params.get("name") if ctx.method == "tools/call" else None
        tool_args = params.get("arguments") if ctx.method == "tools/call" else None
        # MCP 2's flat argument models silently drop unknown keys. A misspelled
        # filter can otherwise turn a scoped edit into an edit of every note.
        # Resolve at call time since clients can enable flat tools mid-session.
        if isinstance(tool_args, dict) and isinstance(tool_name, str) and tool_name not in COMPACT_ROUTER_NAMES:
            tool = mcp._tool_manager.get_tool(tool_name)
            if tool is not None:
                valid = tool.parameters.get("properties", {})
                unknown = sorted(tool_args.keys() - valid.keys())
                if unknown:
                    message = (f"Unknown argument(s) for {tool_name}: {', '.join(unknown)}. "
                               f"Valid parameters: {', '.join(sorted(valid)) or '(none)'}. Nothing ran.")
                    failure = CallToolResult(is_error=True, content=[TextContent(type="text", text=message)])
                    _record_call_outcome(journal, tool_name, tool_args, failure)
                    return failure
        pattern = None
        bulk_args: Any = None
        if tool_name == "mixer_bulk":
            bulk_args = _readable_args(tool_args)
        elif tool_name == "fl_mixer" and isinstance(tool_args, dict):
            act = str(tool_args.get("action") or "").strip().lower()
            if act in {"bulk", "mixer_bulk"}:
                bulk_args = _readable_args(tool_args.get("args"))
        if isinstance(bulk_args, dict):
            pattern = bulk_args.get("name_pattern")
        if isinstance(pattern, str):
            try:
                compiled = _compile_bulk_pattern(pattern)
            except ValueError as exc:
                err = f"ValueError: {exc}"
                rec_name = "mixer_bulk" if tool_name == "fl_mixer" else tool_name
                journal.record(rec_name, bulk_args, ok=False, error=err)
                return CallToolResult(is_error=True, content=[TextContent(type="text", text=err)])
            token = _PREFLIGHT_BULK_PATTERN.set((pattern, compiled))
            try:
                async with fl_state_lock:
                    outcome = await call_next(ctx)
            finally:
                _PREFLIGHT_BULK_PATTERN.reset(token)
            if isinstance(tool_name, str):
                _record_call_outcome(journal, tool_name, tool_args, outcome)
            _compact_json_text(outcome)
            return outcome
        # MCP 2 runs sync handlers in worker threads. Only live FL bridge / Piano Roll /
        # window-focus calls share mutable FL state and need `fl_state_lock`; pure offline
        # DSP/FLP/job/profile/telemetry calls run concurrently without blocking on FL.
        if ctx.method == "tools/call":
            if _is_non_blocking_tool_call(tool_name, tool_args):
                outcome = await call_next(ctx)
            else:
                async with fl_state_lock:
                    outcome = await call_next(ctx)
            if isinstance(tool_name, str):
                _record_call_outcome(journal, tool_name, tool_args, outcome)
            _compact_json_text(outcome)
            return outcome
        if ctx.method == "resources/read":
            if _is_live_fl_resource(params):
                async with fl_state_lock:
                    return await call_next(ctx)
            return await call_next(ctx)
        return await call_next(ctx)

    mcp = MCPServer(
        "flmcp",
        title="fLMCP — FL Studio MCP",
        description="Compose, edit, mix and inspect FL Studio projects through MCP.",
        website_url="https://github.com/geezoria/FLStudioMCP",
        version=__version__,
        instructions=(
            "Start with `fl_ping` (include_notes=False) to verify bridge health, capabilities, and piano-roll availability. "
            "Default `compact` mode exposes 15 tools: 4 discovery (`fl_ping`, `fl_list_toolsets`, "
            "`fl_search_tools`, `fl_enable_toolsets`) and 11 domain routers (`fl_transport`, "
            "`fl_patterns`, `fl_channels`, `fl_mixer`, `fl_plugins`, `fl_piano_roll`, `fl_playlist`, "
            "`fl_compose`, `fl_audio`, `fl_flp`, `fl_project`). Use `fl_search_tools` (pass "
            "`full_schema=True` for `param_descriptions`) or `<router>(action='help', args={'action': ...})` "
            "for exact arg shapes, or `fl_enable_toolsets` for flat typed tools.\n\n"
            "Indices: channels 0-based; patterns 1-based; mixer 0=Master, inserts 1..N; FX slots "
            "0-based; Playlist lanes 1-based. Start with `fl_project(action='snapshot')` and "
            "`fl_flp(action='memory_get')` (save decisions via `memory_update`). Prefer real-unit "
            "setters (`set_volume_db`, Hz/dB `set_eq_band`, `set_param_value`). Save mixer snapshots "
            "with `fl_mixer(action='checkpoint_save')`, audit history/undo via `fl_project(action='history'/'rollback')`, "
            "and verify writes by reading back.\n\n"
            "Offline `.flp` & API boundaries: live tools cannot place/delete Playlist clips. "
            "`fl_channels(action='load_instrument')` adds an instrument (Windows only). Use `fl_flp` offline for 1-call beat sketching (`flp_sketch_beat`), "
            "headless audio audition (`flp_preview`), compilation (`flp_build`, `flp_arrange`, "
            "`flp_add_automation` with rhythmic `curve_preset`, `project_midi_to_flp`, `arrange_song`), "
            "versioned transactions (`tx_begin` -> `tx_queue` -> `tx_preview` -> `tx_commit`; confirm "
            "first; `versions`/`version_diff`/`version_rollback`), and Live <-> Disk coordination via "
            "`fl_flp(action='sync_status'/'sync_handoff')`.\n\n"
            "Mixing, audio & sound design: measure live BS.1770 loudness (`fl_mixer(action='listen')`), "
            "streaming/club compliance (`fl_audio(action='delivery_check')`), musical critiques "
            "(`mixer_critique_mix` / `audio_musical_critique`), section balance (`analyze_sections`, "
            "`mixer_balance`, `fit_eq2_master`, `converge_mix`), kits/stems (`audio_build_kit`, "
            "`separate_stems`, `remix_to_flp`), and semantic synth sculpting (`plugin_semantic_map` / "
            "`plugin_shape_sound`, `patch_mine_search`).\n\n"
            f"{_toolsets.extension_guides(toolsets)}"
            "Session & diagnostics: repair or live self-test via "
            "`fl_project(action='setup', args={'action': 'self_test', 'test_audio_loopback': True})` "
            "(flat: `fl_setup(action='self_test', test_audio_loopback=True)`); manage background jobs "
            "(`fl_job_result`), variation takes (`fl_take_keep` supports `commit_to_flp=True`), "
            "Session Console (`fl_project(action='session_console')` / `flmcp console`), and "
            "resources `fl://profile` (Style DNA) & `fl://telemetry`."
        ),
        middleware=[serialize_fl_calls],
        token_verifier=token_verifier,
        auth=auth_settings,
    )

    if transport_security is not None:
        orig_streamable_http_app = mcp.streamable_http_app

        @functools.wraps(orig_streamable_http_app)
        def _streamable_http_app_with_security(*args: Any, **kwargs: Any) -> Any:
            if kwargs.get("transport_security") is None:
                kwargs["transport_security"] = transport_security
            return orig_streamable_http_app(*args, **kwargs)

        mcp.streamable_http_app = _streamable_http_app_with_security  # type: ignore[method-assign]

    if toolsets is not None:
        reg_params = inspect.signature(_toolsets.register).parameters
        if "toolsets" in reg_params:
            _toolsets.register(mcp, journal=journal, toolsets=toolsets)  # type: ignore[call-arg]
        else:
            _install_toolsets_env_hook()
            token = _TOOLSETS_OVERRIDE.set(toolsets)
            try:
                _toolsets.register(mcp, journal=journal)
            finally:
                _TOOLSETS_OVERRIDE.reset(token)
    else:
        _toolsets.register(mcp, journal=journal)
    r_project.register(mcp)
    _register_live_resources(mcp)
    _register_session_console(mcp)
    prompts.register(mcp)

    log.info("flmcp %s initialised", __version__)
    return mcp


DEFAULT_HTTP_HOST = "127.0.0.1"
DEFAULT_HTTP_PORT = 8765
LOOPBACK_HOSTS: frozenset[str] = frozenset({"127.0.0.1", "localhost", "::1"})


def _normalize_http_host(host: str) -> str:
    if not isinstance(host, str) or not host.strip():
        raise ValueError("HTTP host must be a non-empty string")
    cleaned = host.strip()
    if cleaned.startswith("[") and cleaned.endswith("]"):
        cleaned = cleaned[1:-1].strip()
    if cleaned.casefold() == "localhost":
        return "localhost"
    return cleaned


def _validate_http_binding(host: str, port: int, *, allow_remote: bool) -> tuple[str, int]:
    clean_host = _normalize_http_host(host)
    if not allow_remote and clean_host.casefold() not in LOOPBACK_HOSTS:
        raise ValueError(
            f"Refusing to bind Streamable HTTP transport to non-loopback host {host!r} "
            "without allow_remote=True. Use 127.0.0.1, localhost, or ::1, or pass --allow-remote."
        )
    if isinstance(port, bool) or not isinstance(port, int) or not (0 <= port <= 65535):
        raise ValueError(f"HTTP port must be an integer 0..65535, got {port!r}")
    return clean_host, port


def _resolve_ephemeral_http_port(host: str) -> int:
    """Resolve an available local TCP port when ``port == 0`` is requested."""
    family = socket.AF_INET6 if ":" in host else socket.AF_INET
    bind_host = "127.0.0.1" if host == "localhost" else host
    with socket.socket(family, socket.SOCK_STREAM) as sock:
        sock.bind((bind_host, 0))
        return int(sock.getsockname()[1])


def main(
    *,
    transport: str = "stdio",
    host: str = DEFAULT_HTTP_HOST,
    port: int = DEFAULT_HTTP_PORT,
    allow_remote: bool = False,
    token: str | None = None,
    allow_insecure_no_auth: bool = False,
) -> None:
    if not isinstance(transport, str):
        raise ValueError(f"Unsupported transport {transport!r}; expected 'stdio' or 'streamable-http'")
    norm_transport = transport.strip().lower()
    if norm_transport == "http":
        norm_transport = "streamable-http"
    if norm_transport not in {"stdio", "streamable-http"}:
        raise ValueError(f"Unsupported transport {transport!r}; expected 'stdio' or 'streamable-http'")

    clean_host = DEFAULT_HTTP_HOST
    clean_port = DEFAULT_HTTP_PORT
    fmt_host = DEFAULT_HTTP_HOST
    auth_cfg: dict[str, Any] | None = None
    ephemeral_token_path: Path | None = None
    if norm_transport == "streamable-http":
        clean_host, clean_port = _validate_http_binding(host, port, allow_remote=allow_remote)
        if clean_port == 0:
            clean_port = _resolve_ephemeral_http_port(clean_host)
        auth_cfg = http_auth.resolve_http_auth(
            host=clean_host,
            port=clean_port,
            token=token,
            allow_remote=allow_remote,
            allow_insecure_no_auth=allow_insecure_no_auth,
        )
        fmt_host = http_auth.format_host_for_url(clean_host)
        if allow_remote and clean_host.casefold() not in LOOPBACK_HOSTS:
            log.warning(
                "Binding Streamable HTTP MCP server to non-loopback host %s:%d (--allow-remote)",
                fmt_host,
                clean_port,
            )
        if auth_cfg["auto_generated"]:
            fp = auth_cfg["token_sha256_prefix"]
            log.warning(
                "Remote Streamable HTTP bearer auth auto-enabled "
                "(token_sha256_prefix=%s; set %s for a persistent token)",
                fp,
                http_auth.HTTP_TOKEN_ENV,
            )
            if sys.stderr.isatty():
                sys.stderr.write(
                    f"fLMCP ephemeral Streamable HTTP bearer token (sha256:{fp}): "
                    f"{auth_cfg['token']}\n"
                )
                sys.stderr.flush()
            else:
                ephemeral_token_path = http_auth.write_ephemeral_token_file(str(auth_cfg["token"]))
                auth_cfg["token_file"] = str(ephemeral_token_path)
                log.info(
                    "Ephemeral Streamable HTTP bearer token written to %s (mode 0600, sha256=%s)",
                    ephemeral_token_path,
                    fp,
                )
        elif auth_cfg["auth_enabled"]:
            log.info(
                "Streamable HTTP bearer authentication enabled (source=%s, token_sha256_prefix=%s)",
                auth_cfg["token_source"],
                auth_cfg["token_sha256_prefix"],
            )
        elif allow_remote and allow_insecure_no_auth:
            log.warning(
                "Streamable HTTP authentication explicitly disabled via allow_insecure_no_auth=True on %s:%d",
                fmt_host,
                clean_port,
            )

    set_default_persist = state_store.PERSIST_STATE_ENV not in os.environ
    if set_default_persist:
        os.environ[state_store.PERSIST_STATE_ENV] = "1"
    try:
        build_kwargs: dict[str, Any] = {}
        if auth_cfg is not None:
            build_params = inspect.signature(build_app).parameters
            if "token_verifier" in build_params and "auth_settings" in build_params:
                build_kwargs["token_verifier"] = auth_cfg["token_verifier"]
                build_kwargs["auth_settings"] = auth_cfg["auth_settings"]
            if "transport_security" in build_params:
                build_kwargs["transport_security"] = auth_cfg["transport_security"]
        app = build_app(**build_kwargs) if build_kwargs else build_app()

        def _run_app() -> None:
            if norm_transport == "streamable-http":
                log.info("Starting fLMCP Streamable HTTP server on http://%s:%d/mcp", fmt_host, clean_port)
                app.run(transport="streamable-http", host=clean_host, port=clean_port)
            else:
                app.run()

        if sys.platform == "darwin":
            from .bridge_client import get_client

            client = get_client()
            client.prepare_wake()
            try:
                _run_app()
            finally:
                client.close()
        else:
            _run_app()
    finally:
        if ephemeral_token_path is not None:
            try:
                ephemeral_token_path.unlink(missing_ok=True)
            except OSError:
                log.debug("Could not unlink ephemeral token file %s", ephemeral_token_path, exc_info=True)
        if set_default_persist:
            os.environ.pop(state_store.PERSIST_STATE_ENV, None)


if __name__ == "__main__":
    main()
