"""fLMCP MCP server.

Run with:
    python -m fl_studio_mcp
or:
    flmcp
"""

from __future__ import annotations

import inspect
import logging
import os
import sys
from typing import Any

from anyio import Lock
from mcp.server.context import CallNext, HandlerResult, ServerRequestContext
from mcp.server.mcpserver import MCPServer
from mcp.types import CallToolResult, TextContent

from . import __version__, action_journal, prompts, session_console
from .action_journal import ActionJournal
from .resources import project as r_project
from .tools import _toolsets, meta
from .tools._compact import COMPACT_ROUTER_NAMES
from .tools.mixer import _PREFLIGHT_BULK_PATTERN, _compile_bulk_pattern

LOG_LEVEL = os.environ.get("FL_MCP_LOG_LEVEL", "INFO").upper()
logging.basicConfig(
    level=LOG_LEVEL,
    format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    stream=sys.stderr,
)

log = logging.getLogger("fl_studio_mcp")


def _record_call_outcome(journal: ActionJournal, name: str, args: Any, outcome: Any) -> None:
    if name in COMPACT_ROUTER_NAMES or not journal.should_record(name):
        return
    safe_args = dict(args) if isinstance(args, dict) else {}
    inner = getattr(outcome, "root", outcome)
    if isinstance(inner, CallToolResult) or hasattr(inner, "is_error"):
        if getattr(inner, "is_error", False):
            content = getattr(inner, "content", None) or []
            err_text = content[0].text if content and hasattr(content[0], "text") else "Tool error"
            journal.record(name, safe_args, ok=False, error=str(err_text))
        else:
            journal.record(name, safe_args, result=getattr(inner, "structured_content", None), ok=True)
    elif isinstance(inner, dict):
        if inner.get("isError") or inner.get("is_error"):
            content = inner.get("content") or []
            err_text = content[0].get("text", "Tool error") if content and isinstance(content[0], dict) else "Tool error"
            journal.record(name, safe_args, ok=False, error=str(err_text))
        else:
            payload = inner.get("structuredContent", inner.get("structured_content", inner))
            journal.record(name, safe_args, result=payload, ok=True)
    else:
        journal.record(name, safe_args, result=inner, ok=True)


_TRUTHY = {"1", "true", "yes", "on"}


def _make_journal() -> ActionJournal:
    """In-memory journal by default; persisted when the env asks and the API allows it."""
    persist = os.environ.get("FLMCP_JOURNAL_PERSIST", "").strip().lower() in _TRUTHY
    explicit = os.environ.get("FLMCP_JOURNAL_PATH", "").strip()
    default_path_fn = getattr(action_journal, "default_journal_path", None)
    if not (persist or explicit) or default_path_fn is None:
        return ActionJournal(persist=False)
    try:
        path = explicit or default_path_fn()
        params = inspect.signature(ActionJournal).parameters
        key = next((k for k in ("path", "persist_path", "journal_path") if k in params), None)
        if key is None:
            log.warning("ActionJournal has no path parameter; journal stays in memory")
            return ActionJournal(persist=False)
        return ActionJournal(**{key: path})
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
            "patch morph & rollback)."
        ),
        mime_type=session_console.CONSOLE_MIME_TYPE,
        meta={"ui": {"prefersBorder": True, "csp": {"connectDomains": [], "resourceDomains": []}}},
    )
    async def session_console_resource() -> str:
        names = {t.name for t in await mcp.list_tools()}
        compact = "fl_project" in names
        initial_state: dict[str, Any] = {
            "tools": meta.console_tool_names(compact),
            "tool_actions": meta.console_tool_actions(compact),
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


def build_app() -> MCPServer:
    fl_state_lock = Lock()
    journal = _make_journal()

    async def serialize_fl_calls(ctx: ServerRequestContext, call_next: CallNext) -> HandlerResult:
        params = ctx.params or {}
        tool_name = params.get("name") if ctx.method == "tools/call" else None
        tool_args = params.get("arguments") if ctx.method == "tools/call" else None
        pattern = None
        if tool_name == "mixer_bulk" and isinstance(tool_args, dict):
            pattern = tool_args.get("name_pattern")
        elif tool_name == "fl_mixer" and isinstance(tool_args, dict):
            act = str(tool_args.get("action") or "").strip().lower()
            inner_args = tool_args.get("args")
            if act in {"bulk", "mixer_bulk"} and isinstance(inner_args, dict):
                pattern = inner_args.get("name_pattern")
        if isinstance(pattern, str):
            try:
                compiled = _compile_bulk_pattern(pattern)
            except ValueError as exc:
                err = f"ValueError: {exc}"
                rec_name = "mixer_bulk" if tool_name == "fl_mixer" else tool_name
                rec_args = tool_args.get("args") if tool_name == "fl_mixer" and isinstance(tool_args, dict) else tool_args
                journal.record(rec_name, rec_args if isinstance(rec_args, dict) else {}, ok=False, error=err)
                return CallToolResult(is_error=True, content=[TextContent(type="text", text=err)])
            token = _PREFLIGHT_BULK_PATTERN.set((pattern, compiled))
            try:
                async with fl_state_lock:
                    outcome = await call_next(ctx)
            finally:
                _PREFLIGHT_BULK_PATTERN.reset(token)
            if isinstance(tool_name, str):
                _record_call_outcome(journal, tool_name, tool_args, outcome)
            return outcome
        # MCP 2 runs sync handlers in worker threads. The piano-roll request and
        # state files, selected channel/pattern and FL window focus are shared.
        if ctx.method in {"tools/call", "resources/read"}:
            async with fl_state_lock:
                outcome = await call_next(ctx)
            if isinstance(tool_name, str):
                _record_call_outcome(journal, tool_name, tool_args, outcome)
            return outcome
        return await call_next(ctx)

    mcp = MCPServer(
        "flmcp",
        title="fLMCP — FL Studio MCP",
        description="Compose, edit, mix and inspect FL Studio projects through MCP.",
        website_url="https://github.com/geezoria/FLStudioMCP",
        version=__version__,
        instructions=(
            "Call fl_ping first to verify bridge health and piano-roll script availability. "
            "The fLMCP Bridge controller script must be enabled in FL Studio (Options > MIDI Settings, "
            "controller type 'fLMCP Bridge'). By default (`FLMCP_TOOLSETS=compact`), fLMCP exposes "
            "14 tools: 4 discovery tools (`fl_ping`, `fl_list_toolsets`, `fl_search_tools`, "
            "`fl_enable_toolsets`) and 10 domain routers (`fl_transport`, `fl_patterns`, `fl_channels`, "
            "`fl_mixer`, `fl_plugins`, `fl_piano_roll`, `fl_playlist`, `fl_compose`, `fl_audio`, "
            "`fl_project`) covering all 253 capabilities. Call any router with `action='help'` for "
            "exact parameter signatures, use `fl_search_tools` to find actions + router targets across "
            "all 253 capabilities, or call `fl_enable_toolsets` to load individual flat typed tools "
            "(or set `FLMCP_TOOLSETS=all`, `mix`, `lean`, or `core`).\n\n"
            "Index conventions: Channel Rack indices are global and 0-based; Pattern numbers are 1-based; "
            "Mixer track 0 is Master and inserts start at 1; FX slots are 0-based (0..N-1 per track: 10 on FL <2026.2, dynamic up to 25 on FL 2026.2+); Playlist track "
            "lanes are 1-based. Start with `fl_project(action='snapshot')` (or `project_snapshot` in flat mode) "
            "to map names to indices.\n\n"
            "Tool selection guidance: prefer real-unit setters (`set_volume_db`, `set_eq_band` with "
            "`gain_db`/`freq_hz`, `set_param_value`) over normalized 0..1 setters. For drums, use "
            "`fl_compose` `emit_drum_pattern_step_seq` for multi-channel step-sequencer kits, "
            "`emit_drum_pattern_notes` for single-channel piano-roll kits (FPC), and `fl_audio` "
            "`emit_dnb_groove` for 2-bar 32-step DnB breakbeats. For piano-roll notes, use "
            "`fl_piano_roll` (`add_notes`, `edit_notes`) for explicit notes, `fl_compose` for theory "
            "generators, and `fl_audio` for mic/audio transcription. Save fast reversible mixer "
            "snapshots with `fl_mixer` `checkpoint_save` (supports scoped `tracks=[...]`; prune with "
            "`checkpoint_delete`) before multi-step mixing, inspect edits with `fl_project` `history`, "
            "and revert via `fl_project` `rollback` or `undo`. Measure live BS.1770 loudness without "
            "closing FL using `fl_mixer` `listen` (and two-track overlap via `compare_masking`). "
            "Read back target state after writes.\n\n"
            "Known FL Studio scripting API boundaries: live scripts cannot place/delete Playlist clips, "
            "read live marker bar coordinates, load Channel Rack instruments, or force pattern-only/stem "
            "CLI exports. Use `fl_project` `inspect_flp`, `audit_flp`, `diff_flp`, `flp_arrange`, and "
            "`flp_build` offline on `.flp` files for clips/markers/channels, `fl_audio` `separate_stems` / "
            "`remix_to_flp` for 4-stem separation and offline remix compilation, `fl_project` "
            "`show_picker(mode='plugin')` for live instrument loading, and FL's Export dialog for live stems.\n\n"
            "v1.0 workflows: at session start read `fl_project(action='memory_get')` and save track roles, "
            "preferences and decisions with `memory_update`. Batch structural offline `.flp` edits (clips, "
            "grafted synths/FX chains, automation clips) as `tx_begin` -> `tx_queue` -> `tx_preview` -> "
            "`tx_commit` (confirm with the user before committing), and use `versions` / `version_diff` / "
            "`version_rollback` to compare or undo commits. For real instrument/FX sounds offline, index once "
            "with `fl_plugins(action='patch_mine_index')`, find presets with `patch_mine_search`, and graft "
            "them in `flp_build` or `tx_queue`. For closed-loop mastering and section checks use `fl_mixer` "
            "`fit_eq2_master` and `analyze_sections`; for royalty-free drums/808s use `fl_audio` "
            "`synthesize_oneshot` and `transcribe_drums`; for `.fsc` scores use `fl_piano_roll` `export_fsc` / "
            "`import_fsc`. On Windows 10 2004+/11, live capture isolates FL Studio's audio via `wasapi_process` "
            "loopback. Inspect the Session Console state with `fl_project(action='session_console')` (or open "
            "`ui://flmcp/session-console`)."
        ),
        middleware=[serialize_fl_calls],
    )

    _toolsets.register(mcp, journal=journal)
    r_project.register(mcp)
    _register_session_console(mcp)
    prompts.register(mcp)

    log.info("flmcp %s initialised", __version__)
    return mcp


def main() -> None:
    app = build_app()
    if sys.platform == "darwin":
        from .bridge_client import get_client

        client = get_client()
        client.prepare_wake()
        try:
            app.run()
        finally:
            client.close()
    else:
        app.run()


if __name__ == "__main__":
    main()
