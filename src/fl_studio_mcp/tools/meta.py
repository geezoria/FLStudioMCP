"""Health, tool discovery and low-level bridge access."""

from __future__ import annotations

from collections.abc import Callable
from typing import Annotated, Any

from mcp.server.mcpserver import Context
from pydantic import Field

from .. import __version__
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
            "On macOS run Tools > Scripts > ComposeWithLLM when edits are queued."
        ),
    }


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
        check for bridge version mismatches, and list available capability groups.
        Use `fl_bridge_info` for low-level runtime details once online, or `fl_reconnect`
        to reset a stale transport handle; never raises when the bridge is offline.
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
        """Report enabled fLMCP tool groups, presets, disabled tools, and startup configuration.

        Use when a workflow needs tools that may be filtered out by `FLMCP_TOOLSETS` or
        `FLMCP_DISABLE_TOOLS`, or to guide users toward smaller presets (`compact`, `lean`, `core`, `mix`).
        Runs locally on the MCP server without requiring FL Studio to be running.
        """
        return describe_toolsets()

    @tools.read("Search fLMCP Tool Catalog")
    def fl_search_tools(
        query: Annotated[
            str,
            Field(description="Case-insensitive keywords matched against tool names, groups, titles, and descriptions across the full catalog (even currently unloaded groups). Empty returns all matching `group`."),
        ] = "",
        group: Annotated[
            str | None,
            Field(description="Optional single tool group filter (e.g. 'mixer', 'piano_roll', 'audio', 'project'). Omit to search all 15 groups."),
        ] = None,
        include_params: Annotated[
            bool,
            Field(description="If True (default), include each matching tool's concise parameter names (`name` required, `name?` optional)."),
        ] = True,
        limit: Annotated[
            int,
            Field(description="Maximum number of matching tools to return (default 25, >= 1)."),
        ] = 25,
    ) -> dict[str, Any]:
        """Search all fLMCP tools (including unloaded groups) by keyword or group without expanding full JSON schemas into context.

        Ideal when running in `compact`, `core`, `lean`, or `mix` presets: find the exact tool
        name and parameter list first, then either invoke it through a `compact` domain router
        or activate its group dynamically via `fl_enable_toolsets`. Runs locally with FL closed.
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
            Field(description="Optional list of tool group names, presets (including `'compact'`), or exact tool names to unregister from this session. Core discovery tools always remain enabled."),
        ] = None,
    ) -> dict[str, Any]:
        """Dynamically add or remove fLMCP tool groups, presets, or individual tools at runtime and notify the MCP client (`tools/list_changed`).

        Lets you start with a tiny token footprint (`FLMCP_TOOLSETS=compact` or `core`) and
        pull in full typed tool schemas only when a task needs them, without restarting the MCP
        server. Always respects `FLMCP_DISABLE_TOOLS` environment exclusions.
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
            Field(description="If True (default), step FL Studio's native `project.undo` for entries without a dedicated checkpoint or exact inverse action; False skips `fl_undo` entries."),
        ] = True,
        dry_run: Annotated[
            bool,
            Field(description="If True (default), preview the rollback plan and strategy per entry without touching FL Studio; set False to execute."),
        ] = True,
    ) -> dict[str, Any]:
        """Preview or undo recent mutating fLMCP tool calls in reverse order using saved mix checkpoints, exact inverse actions, or FL Studio's native undo stack.

        Always inspect the `dry_run=True` preview first (or call `fl_history`). Entries with an
        automatic mix checkpoint restore via verified `mix_checkpoint_restore`; added FX effects
        bypass their slot; other FL edits invoke `project.undo`. Manual/external actions (file
        exports, saves, playback) are flagged rather than guessed.
        """
        return active_journal.rollback(
            steps=steps,
            entry_id=entry_id,
            dry_run=dry_run,
            allow_fl_undo=allow_fl_undo,
        )
