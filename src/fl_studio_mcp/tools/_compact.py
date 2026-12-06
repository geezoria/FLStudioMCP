"""Compact domain router tools (`FLMCP_TOOLSETS=compact`).

Collapses the full 200+ flat tool catalog into 12 domain router tools plus the
core discovery tools (~4–5k tokens total instead of ~65k+), while preserving
full Pydantic argument validation, ToolError reporting, and journal recording.
"""

from __future__ import annotations

import inspect
from collections.abc import Callable
from typing import Annotated, Any

from anyio import to_thread
from mcp.server.mcpserver import Context, MCPServer
from mcp.server.mcpserver.exceptions import ToolError
from mcp.server.mcpserver.tools.base import Tool
from mcp.types import ToolAnnotations
from pydantic import Field

from ..action_journal import ActionJournal
from ._meta import ToolSpec

_MIX_WORKFLOW_TOOLS = frozenset({
    "mixer_diagnose",
    "mixer_auto_fix",
    "mixer_listen",
    "mixer_compare_masking",
    "mixer_gain_stage",
    "mixer_bulk",
    "mixer_organize",
    "mixer_list_intents",
    "mixer_apply_intent",
    "mixer_list_chains",
    "mixer_apply_chain",
    "mixer_setup_sidechain",
    "mixer_setup_send",
    "mix_checkpoint_save",
    "mix_checkpoint_list",
    "mix_checkpoint_diff",
    "mix_checkpoint_restore",
    "mix_checkpoint_delete",
})

# (router_name, title, summary, prefixes_to_strip, selector)
ROUTER_DEFS: tuple[tuple[str, str, str, tuple[str, ...], Callable[[ToolSpec], bool]], ...] = (
    (
        "fl_session",
        "Session, Bridge and UI Router",
        "Bridge info, reconnect, raw/batch actions, API introspection, session history/rollback, and FL Studio UI windows/picker.",
        ("fl_", "ui_"),
        lambda s: s.group in {"meta", "ui"} and s.name not in {"fl_ping", "fl_list_toolsets", "fl_search_tools", "fl_enable_toolsets"},
    ),
    (
        "fl_transport",
        "Transport Router",
        "Playback, stop, record, tempo, time signature, loop mode, position, metronome, count-in, and recording options.",
        ("transport_",),
        lambda s: s.group == "transport",
    ),
    (
        "fl_patterns",
        "Patterns Router",
        "Create, select, rename, color, clone, clear, move, duplicate, resize, and find patterns.",
        ("pattern_",),
        lambda s: s.group == "patterns",
    ),
    (
        "fl_channels",
        "Channels and Step Sequencer Router",
        "Channel Rack inspection, volume/pan/pitch/swing, mute/solo, mixer routing, audition notes, step grid, per-step graph params, and loop starter.",
        ("channel_",),
        lambda s: s.group == "channels",
    ),
    (
        "fl_mixer",
        "Mixer Core Router",
        "Mixer track info, dB/normalized faders, pan, mute/solo/arm, stereo separation, EQ in Hz/dB, sends/routing, FX slots, loading effects/presets, and peak meters.",
        ("mixer_",),
        lambda s: s.group == "mixer" and s.name not in _MIX_WORKFLOW_TOOLS,
    ),
    (
        "fl_mix_workflow",
        "Mixing Workflows Router",
        "High-level mixing: Mix Doctor diagnose & auto-fix, live loopback listen & spectral masking, gain staging, bulk/organize, intents, FX chains, sidechain, sends, and checkpoints.",
        ("mixer_", "mix_"),
        lambda s: s.group == "mixer" and s.name in _MIX_WORKFLOW_TOOLS,
    ),
    (
        "fl_plugins",
        "Plugins and Presets Router",
        "Search installed plugins and factory/user `.fst` presets, inspect/find/get/set parameters in normalized or real units, presets next/prev, FPC pads, and editors.",
        ("plugin_",),
        lambda s: s.group == "plugins",
    ),
    (
        "fl_piano_roll",
        "Piano Roll Router",
        "Read, add, filter-edit, delete, clear, quantize, transpose, humanize, duplicate notes, timeline selection, and pure-Python `.mid` import/export.",
        ("piano_roll_",),
        lambda s: s.group == "piano_roll",
    ),
    (
        "fl_playlist",
        "Playlist and Arrangement Router",
        "Playlist track controls, markers, tool selection, arrangement loop sections, and marker jumps.",
        ("playlist_", "arrangement_"),
        lambda s: s.group in {"playlist", "arrangement"},
    ),
    (
        "fl_project",
        "Project, FLP and Automation Router",
        "Project snapshot/metadata, save, undo/redo, offline CLI render, offline `.flp` inspect/audit/diff/arrange, and live parameter automation recording.",
        ("project_", "automation_"),
        lambda s: s.group in {"project", "automation"},
    ),
    (
        "fl_compose",
        "Music Theory and Generators Router",
        "Scales, chords, progressions, arpeggios, basslines, melodies, and drum groove generators for step sequencer or Piano Roll.",
        ("gen_",),
        lambda s: s.group == "generators",
    ),
    (
        "fl_audio",
        "Audio Analysis and Voice Router",
        "Live loopback audio capture, BS.1770 loudness & reference comparison, file analysis, onset slicing, DnB flip, and microphone hum-to-MIDI transcription.",
        ("audio_", "voice_", "gen_", "song_"),
        lambda s: s.group in {"audio", "voice"},
    ),
)

COMPACT_ROUTER_NAMES: frozenset[str] = frozenset(row[0] for row in ROUTER_DEFS)


def compact_params(spec: ToolSpec) -> list[str]:
    """Return a concise parameter signature list (`name` or `name?`) for help/search output."""
    sig = inspect.signature(spec.fn)
    out: list[str] = []
    for pname, param in sig.parameters.items():
        if pname == "ctx" or param.annotation is Context or str(param.annotation).endswith("Context"):
            continue
        optional = param.default is not inspect.Parameter.empty
        out.append(f"{pname}?" if optional else pname)
    return out


def _build_alias_map(specs: list[ToolSpec], prefixes: tuple[str, ...]) -> tuple[dict[str, ToolSpec], dict[str, str]]:
    """Map both exact tool names and unambiguous stripped short aliases to `ToolSpec`."""
    mapping: dict[str, ToolSpec] = {s.name: s for s in specs}
    short_counts: dict[str, int] = {}
    short_for: dict[str, str] = {}
    for s in specs:
        short = s.name
        for pref in prefixes:
            if s.name.startswith(pref):
                short = s.name[len(pref):]
                break
        short_for[s.name] = short
        short_counts[short] = short_counts.get(short, 0) + 1
    for s in specs:
        short = short_for[s.name]
        if short_counts.get(short) == 1 and short not in mapping:
            mapping[short] = s
    return mapping, {s.name: (short_for[s.name] if short_counts[short_for[s.name]] == 1 else s.name) for s in specs}


def _make_router(
    router_name: str,
    title: str,
    summary: str,
    specs: list[ToolSpec],
    prefixes: tuple[str, ...],
    journal: ActionJournal | None,
) -> tuple[Callable[..., Any], str, ToolAnnotations]:
    alias_map, display_alias = _build_alias_map(specs, prefixes)
    tool_cache: dict[str, Tool] = {}
    short_list = ", ".join(display_alias[s.name] for s in specs)
    description = (
        f"Compact router for {title.lower().replace(' router', '')}: {summary} "
        f"Pass `action='help'` for parameter lists, or call any action with optional `args` dict. "
        f"Actions: {short_list}. "
        f"Use `fl_search_tools` for full schemas or `fl_enable_toolsets` to load individual typed tools."
    )

    async def router(action, ctx, args=None):  # type: ignore[no-untyped-def]
        key = action.strip()
        if not key or key.lower() == "help":
            return {
                "router": router_name,
                "action_count": len(specs),
                "actions": [
                    {
                        "action": display_alias[s.name],
                        "tool": s.name,
                        "read_only": bool(s.annotations.read_only_hint),
                        "params": compact_params(s),
                        "summary": s.summary,
                    }
                    for s in specs
                ],
            }
        spec = alias_map.get(key) or alias_map.get(key.lower())
        if spec is None:
            raise ToolError(
                f"Unknown {router_name} action {action!r}. Valid actions: {short_list} (or 'help')."
            )
        call_args = dict(args) if args is not None else {}
        if spec.name not in tool_cache:
            tool_cache[spec.name] = Tool.from_function(
                spec.wrapped,
                name=spec.name,
                title=spec.title,
                description=spec.description,
                annotations=spec.annotations,
            )
        tool_obj = tool_cache[spec.name]
        valid_params = set(tool_obj.fn_metadata.arg_model.model_fields)
        unknown = sorted(set(call_args) - valid_params)
        if unknown:
            valid_list = ", ".join(sorted(valid_params)) or "(none)"
            err_msg = (
                f"Unknown argument(s) for {spec.name}: {', '.join(unknown)}. "
                f"Valid parameters: {valid_list}."
            )
            if journal is not None:
                journal.record(spec.name, call_args, ok=False, error=err_msg)
            raise ToolError(err_msg)
        try:
            if tool_obj.is_async:
                result = await tool_obj.run(call_args, context=ctx, convert_result=False)  # type: ignore[arg-type]
            else:
                result = await to_thread.run_sync(
                    lambda: _run_sync_tool(tool_obj, call_args, ctx)
                )
        except ToolError as exc:
            if journal is not None:
                journal.record(spec.name, call_args, ok=False, error=str(exc))
            raise
        except Exception as exc:
            if journal is not None:
                journal.record(spec.name, call_args, ok=False, error=str(exc))
            raise ToolError(f"{type(exc).__name__}: {exc}") from exc

        if journal is not None:
            journal.record(spec.name, call_args, result=result, ok=True)
        if isinstance(result, dict):
            return result
        return {"result": result}

    router.__name__ = router_name
    router.__doc__ = description
    router.__annotations__ = {
        "action": Annotated[
            str,
            Field(description="Action name (full tool name or short alias) to run, or 'help' to list actions and parameters."),
        ],
        "args": Annotated[
            dict[str, Any] | None,
            Field(description="Optional JSON object of keyword arguments matching the target action's parameters."),
        ],
        "ctx": Context,
        "return": dict[str, Any],
    }
    annotations = ToolAnnotations(
        read_only_hint=False,
        destructive_hint=True,
        idempotent_hint=False,
        open_world_hint=False,
    )
    return router, description, annotations


def _run_sync_tool(tool_obj: Tool, call_args: dict[str, Any], ctx: Context | None) -> Any:
    """Validate arguments via the Tool's Pydantic metadata and call the underlying sync function."""
    parsed = tool_obj.fn_metadata.arg_model.model_validate(call_args)
    kwargs = parsed.model_dump_one_level()
    if tool_obj.context_kwarg and ctx is not None:
        kwargs[tool_obj.context_kwarg] = ctx
    return tool_obj.fn(**kwargs)


def register_compact_routers(
    mcp: MCPServer,
    catalog: dict[str, ToolSpec],
    *,
    disabled: set[str],
    unsupported: set[str],
    include_unsupported: bool,
    journal: ActionJournal | None,
) -> list[str]:
    """Register compact domain router tools on `mcp` and return their names."""
    available = [
        spec for spec in catalog.values()
        if spec.name not in disabled and (include_unsupported or spec.name not in unsupported)
    ]
    enabled_routers: list[str] = []
    for router_name, title, summary, prefixes, selector in ROUTER_DEFS:
        if router_name in disabled:
            continue
        members = [s for s in available if selector(s)]
        if not members:
            continue
        fn, description, annotations = _make_router(router_name, title, summary, members, prefixes, journal)
        mcp.add_tool(fn, name=router_name, title=title, description=description, annotations=annotations)
        enabled_routers.append(router_name)
    return enabled_routers
