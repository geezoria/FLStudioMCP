"""Health, tool discovery and low-level bridge access."""

from __future__ import annotations

from collections.abc import Callable
from typing import Annotated, Any

from mcp.server.mcpserver import Context
from pydantic import Field

from .. import __version__, session_console
from ..action_journal import ActionJournal, get_journal
from ..bridge_client import get_client
from ..file_bridge import is_installed as pr_installed, read_state as pr_state
from ..paths import piano_roll_dir
from ._meta import ToolRegistrar


def _midi_status() -> dict:
    try:
        info = get_client().ping()
    except Exception as e:
        return {
            "online": False,
            "error": str(e),
            "hint": (
                "Enable the fLMCP Bridge controller script in FL Studio "
                "(Options > MIDI Settings, controller type 'fLMCP Bridge'). "
                "Run `flmcp doctor` in a terminal for a full diagnosis."
            ),
        }
    status = {"online": True, **info}
    bridge_version = info.get("bridge_version")
    if bridge_version and bridge_version != __version__:
        status["update_hint"] = (
            f"FL is running bridge script {bridge_version} but the server is {__version__}. "
            "Run `flmcp install`, then restart FL Studio (or MIDI Settings > Update scripts)."
        )
    return status


def _piano_roll_status() -> dict:
    return {
        "installed": pr_installed(),
        "pyscript_dir": str(piano_roll_dir()),
        "last_state": pr_state(),
        "hint": (
            "No setup on Windows: the tools run ComposeWithLLM from the open "
            "piano roll's Tools menu. Pass a channel to open its piano roll. "
            "On macOS grant Accessibility for hands-free triggering, or run Tools > Scripts > ComposeWithLLM."
        ),
    }


# Tools the Session Console's buttons call: router names in compact mode, flat tools otherwise.
COMPACT_CONSOLE_TOOLS: dict[str, str] = {
    "refresh": "fl_project",
    "diff": "fl_project",
    "rollback": "fl_project",
    "morph": "fl_plugins",
    "checkpoint_rollback": "fl_project",
}
FLAT_CONSOLE_TOOLS: dict[str, str] = {
    "refresh": "fl_session_console",
    "diff": "project_version_diff",
    "rollback": "project_version_rollback",
    "morph": "plugin_patch_morph",
    "checkpoint_rollback": "fl_rollback",
}


COMPACT_CONSOLE_TOOL_ACTIONS: dict[str, str] = {
    "refresh": "session_console",
    "diff": "version_diff",
    "rollback": "version_rollback",
    "morph": "patch_morph",
    "checkpoint_rollback": "rollback",
}


def console_tool_names(compact: bool) -> dict[str, str]:
    """Tool names for the Session Console buttons (`fl_rollback` is routed through `fl_project` when compact)."""
    return dict(COMPACT_CONSOLE_TOOLS if compact else FLAT_CONSOLE_TOOLS)


def console_tool_actions(compact: bool) -> dict[str, str]:
    """Compact router `action` names paired with `console_tool_names(compact)` (empty in flat mode)."""
    return dict(COMPACT_CONSOLE_TOOL_ACTIONS) if compact else {}


def _console_project(project_path: str | None, project_name: str | None, memory: dict[str, Any] | None,
                     live: dict[str, Any] | None) -> dict[str, Any]:
    from pathlib import Path

    context = (memory or {}).get("musical_context") or {}
    name = project_name or (Path(project_path).stem if project_path else None)
    if not name and live:
        name = live.get("title") or None
    bpm = context.get("bpm")
    if bpm is None and live:
        bpm = live.get("tempo") or live.get("bpm")
    return {
        "name": name or "Untitled",
        "path": project_path,
        "bpm": bpm,
        "key": context.get("key"),
        "scale": context.get("scale"),
    }


def _ops_summary(ops: Any) -> tuple[int, str]:
    """Count a version's transaction ops and name them, e.g. `(3, "set tempo, add channels ×2")`."""
    names = [str(op) for op in ops if op] if isinstance(ops, (list, tuple)) else []
    counts: dict[str, int] = {}
    for name in names:
        counts[name] = counts.get(name, 0) + 1
    parts = [name.replace("_", " ") + (f" ×{n}" if n > 1 else "") for name, n in counts.items()]
    return len(names), ", ".join(parts)


def _console_versions(listing: dict[str, Any] | None) -> list[dict[str, Any]]:
    if not listing or not listing.get("ok"):
        return []
    current = listing.get("current_version_id")
    rows = []
    for v in listing.get("versions") or []:
        ops, summary = _ops_summary(v.get("ops"))
        rows.append({
            "id": v.get("id"),
            "label": v.get("label") or v.get("kind") or "",
            "created": v.get("created"),
            "parent": v.get("parent"),
            "kind": v.get("kind"),
            "current": v.get("id") == current,
            "ops": ops,
            "ops_summary": summary,
        })
    return rows


def _console_morph() -> dict[str, Any] | None:
    """The two most recent patch snapshots of one plugin, with where that plugin lives.

    The snapshot list has no coordinates, so the pair's files are read for `index`, `slot`
    and `location`: the console sends them with the morph, which would otherwise go to
    the morph tool's default (channel 0).
    """
    from .. import sound_design

    def saved_at(snap: dict[str, Any]) -> float:
        value = snap.get("saved_at")
        return float(value) if isinstance(value, (int, float)) and not isinstance(value, bool) else 0.0

    snaps = [
        s for s in (sound_design.list_patch_snapshots() or {}).get("snapshots") or []
        if isinstance(s, dict) and s.get("name") and s.get("plugin")
    ]
    snaps.sort(key=saved_at, reverse=True)
    for pos, newer in enumerate(snaps):
        older = next((s for s in snaps[pos + 1:] if s["plugin"] == newer["plugin"]), None)
        if older is None:
            continue
        morph: dict[str, Any] = {
            "from": older["name"],
            "to": newer["name"],
            "amount": 0.0,
            "plugin": newer["plugin"],
        }
        try:
            target = sound_design.load_patch_snapshot(str(newer["name"]))
        except (OSError, ValueError):
            target = {}
        for key in ("index", "slot"):
            value = target.get(key) if isinstance(target, dict) else None
            if isinstance(value, int) and not isinstance(value, bool):
                morph[key] = value
        if isinstance(target, dict) and target.get("location") in ("channel", "mixer"):
            morph["location"] = target["location"]
        return morph
    return None


def _console_journal(history: dict[str, Any]) -> list[dict[str, Any]]:
    rows = []
    for entry in history.get("entries") or []:
        summary = entry.get("note") or entry.get("error") or entry.get("strategy") or ""
        if entry.get("rolled_back"):
            summary = f"{summary} (rolled back)".strip()
        rows.append({
            "id": entry.get("id"),
            "time": entry.get("timestamp"),
            "tool": entry.get("tool"),
            "summary": summary,
            "ok": bool(entry.get("ok")),
        })
    return rows


def register(
    tools: ToolRegistrar,
    describe_toolsets: Callable[[], dict[str, Any]],
    *,
    search_tools: Callable[..., dict[str, Any]] | None = None,
    manage_toolsets: Callable[..., dict[str, Any]] | None = None,
    journal: ActionJournal | None = None,
) -> None:
    active_journal = journal or get_journal()
    @tools.read("Check FL Studio Bridge Health")
    def fl_ping() -> dict[str, Any]:
        """Check FL Studio MIDI bridge connectivity and piano-roll script availability.

        Call this first at the start of a session to verify that FL Studio is running,
        detect bridge version mismatches, and list available capability groups. Use
        `fl_project` (`action='bridge_info'` or `action='reconnect'`, or the flat
        `fl_bridge_info` / `fl_reconnect` tools when enabled) for low-level runtime
        details or resetting a stale MIDI wake handle.

        Read-only; never modifies FL Studio state and never raises when FL Studio is
        offline. Returns `{midi_bridge, piano_roll, available_capabilities}`.
        """
        midi = _midi_status()
        pr = _piano_roll_status()
        caps = []
        if midi.get("online"):
            caps.extend(["transport", "mixer", "channels", "patterns",
                         "plugins", "playlist", "arrangement", "automation",
                         "project", "ui"])
        if pr.get("installed"):
            caps.extend(["piano_roll", "generators(piano-roll emit)"])
        return {
            "midi_bridge": midi,
            "piano_roll": pr,
            "available_capabilities": sorted(set(caps)),
        }

    @tools.write("Reconnect FL Studio Bridge", idempotent=True)
    def fl_reconnect() -> dict[str, Any]:
        """Reset the controller bridge client connection and return the refreshed health status.

        Use after restarting FL Studio, reloading MIDI scripts, or recovering from a bridge
        timeout; prefer `fl_ping` for a read-only connectivity check without resetting handles.
        Rediscovers external MIDI destinations, keeps the macOS virtual input connected, and re-pings FL Studio.
        returns `online=False` with a setup hint if FL Studio is still unreachable.
        """
        get_client().reconnect()
        return _midi_status()

    @tools.read("Get FL Studio Bridge Details")
    def fl_bridge_info() -> dict[str, Any]:
        """Retrieve detailed runtime metadata from the live FL Studio MIDI bridge.

        Returns bridge version, FL Studio version, API version, protocol revision, and
        supported bridge action names. Use `fl_ping` for a quick health check including
        piano-roll script status, or `fl_introspect` to query FL's Python scripting modules.
        Returns `ok=False` with a hint if the MIDI bridge is offline.
        """
        try:
            return get_client().call("meta.info")
        except Exception as e:
            return {"ok": False, "error": str(e),
                    "hint": "MIDI bridge offline. fl_ping shows piano-roll fallback status."}

    @tools.write("Call FL Studio Bridge Action", destructive=True)
    def fl_call_raw(
        action: Annotated[
            str,
            Field(description="Exact dot-separated bridge action name (e.g. 'transport.status', 'mixer.trackInfo')."),
        ],
        params: Annotated[
            dict | None,
            Field(description="Optional JSON object of keyword arguments passed directly to the bridge handler."),
        ] = None,
    ) -> dict[str, Any]:
        """Invoke any low-level FL Studio MIDI bridge action directly with arbitrary parameters.

        Escape hatch for bridge actions not exposed by a dedicated tool or when debugging;
        always prefer typed domain tools (`transport_*`, `mixer_*`, `channel_*`, `plugin_*`)
        for normal workflows and use `fl_batch` to combine multiple actions in one tick.
        Side effects, validation, and undoability depend on the target action; unknown actions
        or offline bridge state raise a tool error.
        """
        return get_client().call(action, **(params or {}))

    @tools.write("Run Bridge Actions in Order", destructive=True)
    def fl_batch(
        actions: Annotated[
            list[dict[str, Any]],
            Field(description="Ordered list of 1 to 32 bridge actions; each object needs a non-empty 'action' string and optional 'params' dict."),
        ],
    ) -> dict[str, Any]:
        """Execute 1 to 32 ordered FL Studio bridge actions in a single MIDI wake tick.

        Use to group bulk mixer, channel, or pattern edits for much lower latency than
        sequential tool calls; prefer single typed tools for one-off reads or writes, and
        save a checkpoint with `mix_checkpoint_save` or `project_save_undo` before large
        write batches. Actions are validated before dispatch; execution is not transactional,
        so earlier writes stay applied if a later action fails—inspect every item in `results`.
        """
        from ..protocol import MAX_BATCH_ACTIONS
        if not 1 <= len(actions) <= MAX_BATCH_ACTIONS:
            raise ValueError("Expected 1–32 actions")
        batch = []
        for item in actions:
            action, params = item.get("action"), item.get("params", {})
            if not isinstance(action, str) or not action or not isinstance(params, dict):
                raise ValueError("Each item requires an action name and an optional params object")
            batch.append((action, params))
        return {"results": get_client().call_batch(batch)}

    @tools.read("Inspect FL Studio Scripting API")
    def fl_introspect(
        module: Annotated[
            str | None,
            Field(description="Optional single FL Python module name to inspect (e.g. 'patterns', 'mixer', 'plugins', 'general'). Omit to inspect all modules."),
        ] = None,
        search: Annotated[
            str | None,
            Field(description="Optional case-insensitive substring filter applied to callable function names."),
        ] = None,
        include_docs: Annotated[
            bool,
            Field(description="Include FL Studio's built-in Python docstrings for each callable (significantly larger output). Defaults to False."),
        ] = False,
    ) -> dict[str, Any]:
        """List the Python scripting functions exposed by the currently running FL Studio build.

        Use when checking whether the user's FL Studio version (2024, 2025, or 2026) supports
        a specific scripting API; prefer `fl_bridge_info` to check fLMCP bridge actions.
        Read-only; raises a tool error if the MIDI bridge is offline.
        """
        params: dict[str, Any] = {}
        if module:
            params["modules"] = [module]
        data = get_client().call("meta.introspect", **params)
        needle = (search or "").casefold()
        modules: dict[str, Any] = {}
        for name, info in (data.get("modules") or {}).items():
            items = [c for c in info.get("callables", []) if needle in c["name"].casefold()]
            if needle and not items:
                continue
            modules[name] = ([{"name": c["name"], "doc": c.get("doc", "")} for c in items]
                             if include_docs else [c["name"] for c in items])
        return {
            "fl_version": data.get("fl_version"),
            "api_version": data.get("api_version"),
            "python_version": (data.get("python_version") or "").split(" ")[0],
            "modules": modules,
        }

    @tools.read("List fLMCP Toolsets")
    def fl_list_toolsets() -> dict[str, Any]:
        """List enabled fLMCP toolsets, presets, compact router status, disabled tools, and startup configuration.

        Use to inspect which toolsets or compact domain routers are active before changing
        the exposed surface. Use `fl_search_tools` to find specific action names and parameter
        lists across the full 253-tool catalog, or `fl_enable_toolsets` to load/unload groups
        dynamically at runtime.

        Read-only; runs locally in memory with no FL Studio connection required and never
        mutates project or server state. Returns `{selection, presets, groups, disabled_tools,
        unsupported_tools, enabled_tool_count, configuration}`.
        """
        return describe_toolsets()

    @tools.read("Search fLMCP Tool Catalog")
    def fl_search_tools(
        query: Annotated[
            str,
            Field(description="Case-insensitive keywords matched against tool names, groups, titles, and descriptions across the full catalog (even currently unloaded groups). Empty string lists all tools matching `group`."),
        ] = "",
        group: Annotated[
            str | None,
            Field(description="Optional single tool group filter (one of: meta, transport, patterns, channels, mixer, plugins, playlist, arrangement, automation, project, ui, piano_roll, generators, voice, audio). Omit to search all 15 groups."),
        ] = None,
        include_params: Annotated[
            bool,
            Field(description="If True (default), include each matching tool's concise parameter names (`name` required, `name?` optional)."),
        ] = True,
        limit: Annotated[
            int,
            Field(description="Maximum number of matching tools to return (default 25, must be >= 1)."),
        ] = 25,
    ) -> dict[str, Any]:
        """Search all fLMCP tools (including unloaded groups) by keyword or group without expanding full schemas into context.

        Use in `compact` (default) or focused presets (`core`, `lean`, `mix`) to find the exact
        action name, parameter list, and compact `router`/`router_action` target before invoking
        a domain router or activating full typed tools via `fl_enable_toolsets`. Use
        `fl_list_toolsets` instead to inspect active presets and group counts.

        Read-only; runs locally in memory with FL Studio closed and never modifies state. Raises
        a tool error if `limit < 1` or `group` is unrecognized. Returns `{total_matches,
        returned, compact_active, tools}` where each item includes `name`, `group`, `title`,
        `enabled`, `read_only`, `destructive`, `summary`, optional `params`, and (when compact
        is active) `router` + `router_action`.
        """
        if search_tools is None:
            return {"ok": False, "error": "Tool catalog search is unavailable in this registration context"}
        return search_tools(query=query, group=group, include_params=include_params, limit=limit)

    @tools.write("Enable or Disable Toolsets Dynamically", idempotent=True)
    async def fl_enable_toolsets(
        ctx: Context,
        enable: Annotated[
            list[str] | None,
            Field(description="Optional list of tool group names (e.g. `['mixer', 'piano_roll']`), presets (`'compact'`, `'mix'`, `'lean'`, `'core'`, `'all'`), or exact tool names to register on this live session."),
        ] = None,
        disable: Annotated[
            list[str] | None,
            Field(description="Optional list of tool group names, presets (including `'compact'`), or exact tool names to unregister from this session. Core discovery tools (`fl_ping`, `fl_list_toolsets`, `fl_search_tools`, `fl_enable_toolsets`) always remain enabled."),
        ] = None,
    ) -> dict[str, Any]:
        """Add or remove fLMCP tool groups, presets, or individual tools dynamically on the live session and emit `tools/list_changed`.

        Use when you want full individually-typed tool schemas for a specific domain instead of
        calling the default compact routers (`fl_mixer`, `fl_piano_roll`, etc.), or to unload
        groups to save context tokens. Use `fl_list_toolsets` to inspect active groups and
        `fl_search_tools` to look up exact tool names first.

        Mutates only this MCP server session's registered tool surface (idempotent for already
        enabled/disabled targets; never alters FL Studio project state or files). Respects
        `FLMCP_DISABLE_TOOLS` exclusions and protects core discovery tools from removal. Raises
        a tool error if both `enable` and `disable` are empty or contain an unknown name; returns
        `{ok, added, removed, changed, enabled_tool_count, notified}`.
        """
        if manage_toolsets is None:
            return {"ok": False, "error": "Dynamic toolset management is unavailable in this registration context"}
        outcome = manage_toolsets(enable=enable, disable=disable)
        if outcome.get("changed"):
            try:
                await ctx.notify_tools_changed()
                outcome["notified"] = True
            except Exception:
                outcome["notified"] = False
        else:
            outcome["notified"] = False
        return outcome

    @tools.read("Read Session Action History")
    def fl_history(
        limit: Annotated[
            int,
            Field(description="Maximum number of recent mutating tool calls to return, newest first (default 25, >= 1)."),
        ] = 25,
        include_failed: Annotated[
            bool,
            Field(description="If True (default), include failed write calls alongside successful edits."),
        ] = True,
        include_rolled_back: Annotated[
            bool,
            Field(description="If True (default), include entries already reverted via `fl_rollback`."),
        ] = True,
        tool_prefix: Annotated[
            str | None,
            Field(description="Optional case-insensitive tool name prefix filter (e.g. 'mixer_', 'channel_', 'piano_roll_')."),
        ] = None,
    ) -> dict[str, Any]:
        """List recent mutating fLMCP tool calls in the current server session with their rollback strategy (`checkpoint`, `inverse`, `fl_undo`, or `manual`).

        Complements FL Studio's opaque native `project_undo_history` (which does not expose
        per-step entry names). Use before `fl_rollback` to inspect exact `id` numbers,
        arguments, automatic checkpoint names, and failure details. Runs locally in memory.
        """
        return active_journal.history(
            limit=limit,
            include_failed=include_failed,
            include_rolled_back=include_rolled_back,
            tool_prefix=tool_prefix,
        )

    @tools.write("Roll Back Recent Session Actions", destructive=True)
    def fl_rollback(
        steps: Annotated[
            int | None,
            Field(description="Number of most recent active successful mutating actions to roll back (default 1 when `entry_id` is omitted; >= 1)."),
        ] = None,
        entry_id: Annotated[
            int | None,
            Field(description="Optional journal entry `id` from `fl_history` to roll back down to (inclusive). Mutually exclusive with `steps`."),
        ] = None,
        allow_fl_undo: Annotated[
            bool,
            Field(description="If True (default), allow stepping FL Studio's native `project.undo` for `fl_undo` entries once `allow_global_undo=True` is also set; False always skips `fl_undo` entries."),
        ] = True,
        allow_global_undo: Annotated[
            bool,
            Field(description="Explicit opt-in required before invoking FL Studio's unscoped global `project.undo` (default False, because global Undo can also revert manual edits you made in FL after the tool call). Scoped mix checkpoints and deterministic inverse actions run without this flag."),
        ] = False,
        allow_prior_session: Annotated[
            bool,
            Field(description="Explicit opt-in required before rolling back persisted journal entries loaded from an earlier server session (default False, preventing accidental edits if a different FL project is now open)."),
        ] = False,
        skip_blocked: Annotated[
            bool,
            Field(description="If False (default), stop at the first blocked/non-actionable entry so older rollbacks never run underneath a newer un-reverted edit; True skips blocked entries and continues."),
        ] = False,
        dry_run: Annotated[
            bool,
            Field(description="If True (default), preview the rollback plan and strategy per entry without touching FL Studio; set False to execute."),
        ] = True,
    ) -> dict[str, Any]:
        """Preview or undo recent mutating fLMCP tool calls in reverse order using saved mix checkpoints, exact inverse actions, or FL Studio's native undo stack.

        Always inspect the `dry_run=True` preview first (or call `fl_history`). Entries with an
        automatic mix checkpoint restore via verified `mix_checkpoint_restore`; added FX effects
        bypass their slot; other FL edits invoke `project.undo` only when `allow_global_undo=True`
        is passed (protecting manual FL edits). Persisted entries from a prior server session
        require `allow_prior_session=True`. By default rollback stops at the first blocked entry
        (`skip_blocked=False`) to avoid out-of-order state restoration. Manual/external actions
        (file exports, saves, playback) are flagged rather than guessed.
        """
        return active_journal.rollback(
            steps=steps,
            entry_id=entry_id,
            dry_run=dry_run,
            allow_fl_undo=allow_fl_undo,
            allow_global_undo=allow_global_undo,
            allow_prior_session=allow_prior_session,
            skip_blocked=skip_blocked,
        )

    @tools.read("Session Console State", meta=session_console.console_tool_meta())
    def fl_session_console(
        project_path: Annotated[
            str | None,
            Field(description="Saved `.flp` path to show (version timeline + sidecar memory). None uses the live FL project when it can be resolved, otherwise only bridge and journal state."),
        ] = None,
        project_name: Annotated[
            str | None,
            Field(description="Project name for an unsaved project's memory (stored in the bridge folder). Ignored when `project_path` resolves memory."),
        ] = None,
        include_html: Annotated[
            bool,
            Field(description="If True, also return the self-contained Session Console HTML page (about 30 KB) prefilled with this state. Default False."),
        ] = False,
    ) -> dict[str, Any]:
        """Collect the state the fLMCP Session Console (MCP App `ui://flmcp/session-console`) renders: project, version timeline, project memory, recent tool journal and console tool names.

        Read-only and never raises when FL Studio is offline (`bridge.connected=False`). Hosts
        with MCP Apps support render this state in the console; others can read the JSON.
        `energy` (section loudness curve) and `meters` (integrated LUFS, true peak dBTP,
        stereo correlation) appear once `mixer_analyze_sections`, `mixer_listen`,
        `audio_loudness_report` or `audio_capture_live` has measured audio in this server
        session. `morph` names the two newest patch snapshots of one plugin and that
        plugin's `index`/`slot`/`location`.
        """
        from .. import project_memory
        from .project import get_tx_manager

        notes: list[str] = []
        client = get_client()
        try:
            connected = bool(client.is_connected())
        except Exception:  # noqa: BLE001 - offline is a normal state here
            connected = False
        live: dict[str, Any] | None = None
        if connected:
            try:
                reply = client.call("project.metadata")
                live = reply if isinstance(reply, dict) else None
            except Exception as exc:  # noqa: BLE001
                notes.append(f"project.metadata failed: {exc}")
        if project_path is None and connected:
            try:
                from .. import fl_windows, flp_transaction

                title_fn = getattr(fl_windows, "fl_main_window_title", None)
                title = title_fn() if callable(title_fn) else None
                if title:
                    resolved = flp_transaction.resolve_live_project_path(window_title=str(title))
                    if resolved.get("ok"):
                        project_path = resolved["path"]
            except Exception as exc:  # noqa: BLE001
                notes.append(f"live project path lookup failed: {exc}")

        memory: dict[str, Any] | None = None
        try:
            memory = project_memory.load_memory(project_path, project_name=project_name)
        except Exception as exc:  # noqa: BLE001
            notes.append(f"project memory unavailable: {exc}")

        listing: dict[str, Any] | None = None
        if project_path:
            try:
                listing = get_tx_manager().list_versions(project_path)
            except Exception as exc:  # noqa: BLE001
                notes.append(f"version history unavailable: {exc}")

        history = active_journal.history(limit=25)
        try:
            compact = "compact" in (describe_toolsets().get("groups") or {})
        except Exception:  # noqa: BLE001
            compact = True
        morph: dict[str, Any] | None = None
        try:
            morph = _console_morph()
        except Exception as exc:  # noqa: BLE001 - the console still works without the morph pair
            notes.append(f"patch snapshots unavailable: {exc}")

        tool_names = console_tool_names(compact)
        tool_actions = console_tool_actions(compact)
        state: dict[str, Any] = {
            "ok": True,
            "resource_uri": session_console.CONSOLE_RESOURCE_URI,
            "project": _console_project(project_path, project_name, memory, live),
            "bridge": {"connected": connected, "status": "online" if connected else "offline"},
            "memory": memory,
            "versions": _console_versions(listing),
            "head": (listing or {}).get("head"),
            "journal": _console_journal(history),
            "tools": tool_names,
            "tool_actions": tool_actions,
        }
        if morph is not None:
            state["morph"] = morph
        # Readings the analysis tools cached this session: the energy curve and the three gauges.
        telemetry = session_console.latest_telemetry()
        for key in ("energy", "meters"):
            if telemetry.get(key):
                state[key] = telemetry[key]
        if notes:
            state["notes"] = notes
        if include_html:
            state["html"] = session_console.build_console_html(state)
        return state

    @tools.read("Run FLBench Suite")
    def fl_run_benchmark(
        categories: Annotated[
            list[str] | None,
            Field(description="Optional FLBench categories to run: 'discovery', 'composition', 'flp_compiler', 'stems_remix', 'mixing_audio', 'sound_design', 'sample_library', 'reliability', 'v1_compiler', 'v1_production'. None runs all."),
        ] = None,
        task_ids: Annotated[
            list[str] | None,
            Field(description="Optional exact task ids to run (e.g. 'discovery.compact_budget'); when `categories` is also given a task must match both."),
        ] = None,
        include_markdown: Annotated[
            bool,
            Field(description="If True, also return a README-ready Markdown scorecard under `markdown`. Default False."),
        ] = False,
    ) -> dict[str, Any]:
        """Run the offline FLBench producer benchmark (50 tasks across 10 categories: discovery, composition, FLP compiling, stems, mixing, sound design, samples, reliability, v1_compiler, v1_production) and return a pass/fail scorecard.

        Needs no FL Studio and writes only to temporary folders. Takes a few seconds to a
        minute depending on the selection. Returns `{ok, passed, total, pass_rate, by_category, results}`.
        """
        from .. import flbench

        return _run_flbench_isolated(flbench, categories, task_ids, include_markdown)


def _run_flbench_isolated(
    flbench: Any,
    categories: list[str] | None,
    task_ids: list[str] | None,
    include_markdown: bool,
) -> dict[str, Any]:
    """Run FLBench in a child process and return its JSON report.

    FLBench sandboxes itself by overriding `FLMCP_*` variables and patching module globals
    (`get_client`, `mix_session.restore`...). A child process keeps all of that out of the
    live server, even while another tool call runs on a worker thread.
    """
    import json
    import os
    import subprocess
    import sys
    from pathlib import Path

    # Fail fast on bad filters, before spawning anything.
    if categories:
        unknown = sorted(set(categories) - set(flbench.CATEGORIES))
        if unknown:
            raise ValueError(f"Unknown categories {unknown}; choose from {list(flbench.CATEGORIES)}")
    if task_ids:
        unknown = sorted(set(task_ids) - {t.id for t in flbench.BENCHMARK_TASKS})
        if unknown:
            raise ValueError(f"Unknown task ids {unknown}")

    cmd = [sys.executable, "-m", "fl_studio_mcp.flbench", "--json"]
    for cat in categories or ():
        cmd += ["--category", cat]
    for tid in task_ids or ():
        cmd += ["--task", tid]
    env = dict(os.environ)
    src = str(Path(flbench.__file__).resolve().parents[1])  # make the same package importable
    env["PYTHONPATH"] = os.pathsep.join(p for p in (src, env.get("PYTHONPATH", "")) if p)
    env["PYTHONIOENCODING"] = "utf-8"
    try:
        proc = subprocess.run(
            cmd, capture_output=True, text=True, encoding="utf-8", errors="replace",
            timeout=300, env=env, stdin=subprocess.DEVNULL,
        )
    except subprocess.TimeoutExpired:
        return {"ok": False, "error": "FLBench timed out after 300 s",
                "hint": "Run fewer `categories` or `task_ids`."}
    lines = [ln for ln in proc.stdout.splitlines() if ln.strip()]
    report: dict[str, Any] | None = None
    if lines:
        try:
            report = json.loads(lines[-1])
        except ValueError:
            report = None
    if proc.returncode != 0 or not isinstance(report, dict):
        err = [ln for ln in proc.stderr.splitlines() if ln.strip()]
        message = err[-1].removeprefix("error: ") if err else f"exit status {proc.returncode}"
        if proc.returncode == 2:
            raise ValueError(message)
        raise RuntimeError(f"FLBench child process failed: {message}")
    if include_markdown:
        report = {**report, "markdown": flbench.format_markdown_report(report)}
    return report
