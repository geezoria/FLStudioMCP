"""Compact domain router tools (default `FLMCP_TOOLSETS=compact`).

Collapses the full 273-tool catalog into 10 domain router tools plus the 4 core
discovery tools (14 tools total, ~7.6k tokens instead of ~85k — 90% smaller), while preserving
strict Pydantic argument validation, JSON Schema `enum` discovery, accurate MCP
annotations, `ToolError` reporting, rich MCP media attachments, and session action journaling.
"""

from __future__ import annotations

import inspect
import logging
from collections.abc import Callable
from dataclasses import dataclass
from typing import Annotated, Any

from anyio import to_thread
from mcp.server.mcpserver import Context, MCPServer
from mcp.server.mcpserver.exceptions import ToolError
from mcp.server.mcpserver.tools.base import Tool
from mcp.types import CallToolResult, ToolAnnotations
from pydantic import Field

from .. import mcp_ux
from ..action_journal import ActionJournal
from ._meta import ToolSpec

log = logging.getLogger(__name__)


@dataclass(frozen=True)
class RouterDef:
    name: str
    title: str
    purpose: str
    when_to_use: str
    behavior: str
    args_hint: str
    groups: tuple[str, ...]
    prefixes: tuple[str, ...]
    selector: Callable[[ToolSpec], bool]


_DISCOVERY_NAMES = frozenset({
    "fl_ping",
    "fl_list_toolsets",
    "fl_search_tools",
    "fl_enable_toolsets",
})


ROUTER_DEFS: tuple[RouterDef, ...] = (
    RouterDef(
        name="fl_transport",
        title="Control FL Studio Transport",
        purpose=(
            "Control FL Studio playback, recording, tempo, time signature, song position, "
            "loop mode, metronome, count-in, and recording options."
        ),
        when_to_use=(
            "Use for transport state, tempo/meter changes, playback navigation, and recording switches. "
            "Use `fl_playlist` for Playlist loop ranges and marker jumps, or `fl_project` for live "
            "parameter/tempo automation recording and project snapshots."
        ),
        behavior=(
            "Requires a live FL Studio MIDI bridge (`fl_ping`). Read-only actions (`status`, "
            "`song_length`, `recording_options`) never alter state; write actions are non-destructive "
            "transport adjustments recorded in `fl_project` (`history`). Unknown actions or invalid "
            "`args` fail validation before touching FL Studio."
        ),
        args_hint=(
            "JSON args for `action` (e.g. `bpm`, `position`, `numerator`/`denominator`, `mode`). "
            "Use `action='help'` for schemas."
        ),
        groups=("transport",),
        prefixes=("transport_",),
        selector=lambda s: s.group == "transport",
    ),
    RouterDef(
        name="fl_patterns",
        title="Manage FL Studio Patterns",
        purpose=(
            "Inspect, create, select, rename, color, clone, clear, resize, move, duplicate, "
            "and find FL Studio patterns."
        ),
        when_to_use=(
            "Use for pattern-level management and pattern selection. Use `fl_channels` to edit "
            "step-sequencer grids inside a pattern, `fl_piano_roll` to edit notes, and "
            "`fl_playlist` to work with Playlist lanes and markers."
        ),
        behavior=(
            "Requires a live FL Studio MIDI bridge (`fl_ping`). Read actions (`count`, `current`, "
            "`list`, `find_by_name`) never mutate state; destructive actions (`clear`, `delete`, "
            "`move`, `duplicate_data`) modify pattern data and are logged in `fl_project` (`history`/`rollback`)."
        ),
        args_hint=(
            "JSON args for `action`; pattern indices are 1-based (Pattern 1 = `1`). "
            "Use `action='help'` for schemas."
        ),
        groups=("patterns",),
        prefixes=("pattern_",),
        selector=lambda s: s.group == "patterns",
    ),
    RouterDef(
        name="fl_channels",
        title="Control Channels and Step Sequencer",
        purpose=(
            "Inspect and edit Channel Rack instruments, volume/pan/pitch/swing, mute/solo, "
            "mixer routing, note auditioning, step-sequencer grids, per-step graph parameters, "
            "and FL 2026 Loop Starter rerolls."
        ),
        when_to_use=(
            "Use for Channel Rack settings, mixer routing, and step-sequencer grids. "
            "Use `fl_piano_roll` for melodic/polyphonic note editing, `fl_compose` to generate "
            "drum grooves or basslines, and `fl_plugins` to edit generator plugin parameters."
        ),
        behavior=(
            "Requires a live FL Studio MIDI bridge (`fl_ping`). Read actions (`count`, `info`, `all`, "
            "`selected`, `get_*`) are side-effect-free; destructive actions (`set_step_sequence`, "
            "`clear_step_sequence`, `fill_steps`, `reroll_loop_starter`) overwrite step data and "
            "are logged in `fl_project` (`history`/`rollback`)."
        ),
        args_hint=(
            "JSON args for `action`; Channel Rack & step indices are 0-based; mixer target tracks "
            "use 0 = Master, 1..N = inserts."
        ),
        groups=("channels",),
        prefixes=("channel_",),
        selector=lambda s: s.group == "channels",
    ),
    RouterDef(
        name="fl_mixer",
        title="Mix Tracks, EQ, FX and Checkpoints",
        purpose=(
            "Inspect and control FL Studio Mixer tracks, dB/normalized faders, pan, mute/solo/arm, "
            "stereo separation, 3-band EQ in Hz/dB, routing/sends, FX slots and `.fst` loading, "
            "peak meters, Mix Doctor diagnosis/auto-fix, live loopback listen, closed-loop reference "
            "matching (`auto_match_reference`), auto-unmasking (`auto_unmask`), role-based multi-track "
            "balancing (`balance`), live multi-track stem bounce (`bounce_stems`), vocal production "
            "chain/balance (`vocal_chain`, `vocal_balance`), gain staging, bulk/organize, FX intents/chains, "
            "sidechain/sends, EQ 2 master fits (`fit_eq2_master`), section analysis, and rollback checkpoints."
        ),
        when_to_use=(
            "Use for every Mixer-track edit, mixing workflow, live mix loudness/masking check, and "
            "checkpoint restore. Use `fl_plugins` to search/edit individual plugin parameters in real units, "
            "`fl_channels` to route channels onto inserts, and `fl_audio` for standalone audio-file "
            "analysis or raw loopback capture."
        ),
        behavior=(
            "Requires a live FL Studio MIDI bridge (`fl_ping`); `listen`, `compare_masking`, "
            "`auto_match_reference`, and `auto_unmask` also capture live audio. Preview-by-default "
            "macros (`auto_fix`, `auto_match_reference`, `auto_unmask`, `gain_stage`, `organize`, "
            "`apply_intent`, `apply_chain`, `setup_sidechain`, `setup_send`) default to `dry_run=true` "
            "and save scoped rollback checkpoints when applied; `bulk` and `checkpoint_restore` "
            "default to `dry_run=false` (pass `dry_run=true` to preview)."
        ),
        args_hint=(
            "JSON args for `action`; Mixer track `0` = Master, inserts start at `1`, FX slots are "
            "0-based. Prefer `set_volume_db` and Hz/dB EQ."
        ),
        groups=("mixer",),
        prefixes=("mixer_", "mix_"),
        selector=lambda s: s.group == "mixer",
    ),
    RouterDef(
        name="fl_plugins",
        title="Inspect and Edit Plugins and Presets",
        purpose=(
            "Search installed plugins and `.fst` presets, map any synth/FX into canonical controls "
            "(`map_controls`), shape sound by musical intent (`shape_sound`), snapshot/mutate/morph "
            "patches (`patch_morph`, `variations`), read or set parameters in normalized or real units, navigate "
            "presets, mine saved patches (`patch_mine_search`), inspect FPC pads, and show plugin editors."
        ),
        when_to_use=(
            "Use to query or tweak loaded generator/effect plugins and search `.fst` presets. "
            "Use `fl_mixer` (`load_effect`, `fx_slots`, `set_slot`, `apply_intent`, `apply_chain`) "
            "to load effects onto Mixer tracks or manage FX slot bypass/mix levels."
        ),
        behavior=(
            "Preset and plugin-database searches (`search`, `search_presets`) run locally from disk; "
            "live parameter, FPC pad, mapping, and editor actions require the FL bridge (`fl_ping`). "
            "`shape_sound` and `patch_morph` (`restore`/`mutate`/`morph`) default to `dry_run=true` "
            "and `shape_sound` saves an automatic backup snapshot before applying; preset stepping "
            "(`next_preset`, `prev_preset`) overwrites unsaved patch tweaks."
        ),
        args_hint=(
            "JSON args for `action`; target a Channel generator (`index` 0-based, `slot=-1`) "
            "or Mixer FX (`index` track, `slot` 0-based)."
        ),
        groups=("plugins",),
        prefixes=("plugin_",),
        selector=lambda s: s.group == "plugins",
    ),
    RouterDef(
        name="fl_piano_roll",
        title="Edit Piano Roll Notes and MIDI Files",
        purpose=(
            "Read, add, filter-edit, delete, clear, quantize, transpose, humanize, and duplicate "
            "Piano Roll notes (including native FL slide/portamento/color/per-note props), set "
            "timeline selections, and import/export Standard MIDI (`.mid`) and `.fsc` score files."
        ),
        when_to_use=(
            "Use for direct note-level Piano Roll inspection, editing, and `.mid` file I/O. "
            "Use `fl_compose` to generate scales, chords, progressions, basslines, melodies, or drum "
            "grooves from music theory, `fl_channels` for step-sequencer grids, and `fl_audio` for "
            "microphone or audio-file transcription into notes."
        ),
        behavior=(
            "Operates via FL Studio's `ComposeWithLLM` Piano Roll script (auto-triggered on Windows "
            "without stealing focus; best-effort shortcut/manual queue on macOS). Read actions "
            "(`status`, `read`) are non-mutating; note edits (`add_notes`, `edit_notes`, `delete_notes`, "
            "`clear`, `import_midi`) overwrite or remove notes in the target pattern and support "
            "explicit `channel` (0-based) and `pattern` (1-based) targeting."
        ),
        args_hint=(
            "JSON args for `action`; times/durations use bars, pitches MIDI 0..127, "
            "`channel` 0-based, `pattern` 1-based."
        ),
        groups=("piano_roll",),
        prefixes=("piano_roll_",),
        selector=lambda s: s.group == "piano_roll",
    ),
    RouterDef(
        name="fl_playlist",
        title="Manage Playlist Tracks and Markers",
        purpose=(
            "Inspect and control Playlist track names, colors, mute/solo states, editing tool "
            "selection, timeline markers, arrangement loop selections, and marker navigation."
        ),
        when_to_use=(
            "Use for live Playlist track controls, markers, editing tools, and loop bar ranges. "
            "FL's live API cannot place or delete Playlist clips—use `fl_project` (`inspect_flp`, "
            "`flp_arrange`) for offline copy-on-write clip inspection and arrangement patching."
        ),
        behavior=(
            "Requires a live FL Studio MIDI bridge (`fl_ping`). Read actions (`track_count`, "
            "`track_info`, `all_tracks`, `list_markers`, `current`, `play_time`) never mutate state; "
            "write actions are non-destructive track/marker/selection updates recorded in `fl_project` (`history`)."
        ),
        args_hint=(
            "JSON args for `action`; Playlist track lanes and `start_bar`/`end_bar` ranges are 1-based."
        ),
        groups=("playlist", "arrangement"),
        prefixes=("playlist_", "arrangement_"),
        selector=lambda s: s.group in {"playlist", "arrangement"},
    ),
    RouterDef(
        name="fl_compose",
        title="Compose Scales, Chords and Generators",
        purpose=(
            "Query music theory primitives, analyze existing Piano Roll key/chords/gaps/groove "
            "(`analyze_musical_context`), compose harmony- and kick-locked companion parts "
            "(`compose_companion`, `compose_variations`), transfer micro-timing grooves (`transfer_groove`), and emit "
            "chord progressions, melodies, basslines, arpeggios, and drum grooves."
        ),
        when_to_use=(
            "Use for theory lookups and one-shot musical pattern generation. Use `fl_piano_roll` "
            "to inspect or finely edit individual notes and `.mid` files, `fl_channels` for raw "
            "step-sequencer bit edits, and `fl_audio` for DnB break flips or audio-to-MIDI workflows."
        ),
        behavior=(
            "Pure theory queries (`list_*`, `scale_notes`, `chord_notes`) and offline note analysis "
            "(`analyze_musical_context`) run with zero side effects. `compose_companion` and "
            "`transfer_groove` default to `dry_run=true`; generator `emit_*` actions write into FL "
            "Studio's Piano Roll or Step Sequencer (often `clear_first=true`) via the bridge / `ComposeWithLLM`."
        ),
        args_hint=(
            "JSON args for `action` (e.g. `root='C4'`, `scale='minor'`, `style`, `channel` 0-based, "
            "`pattern` 1-based, `clear_first`)."
        ),
        groups=("generators",),
        prefixes=("gen_",),
        selector=lambda s: s.group == "generators",
    ),
    RouterDef(
        name="fl_audio",
        title="Analyze Live Audio, Stems and Voice",
        purpose=(
            "Capture live loopback audio (Windows WASAPI / macOS 14.2+ CoreAudio Process Tap), "
            "compute BS.1770 loudness and reference diffs, separate 4 stems (`separate_stems`) or "
            "compile remix FLPs (`remix_to_flp`), build key-matched kits (`build_kit`), extract song "
            "section structure (`extract_structure`), match acapellas (`acapella_match`), analyze/slice "
            "files, index/search local samples by key/BPM/similarity (`index_samples`, `search_samples`), "
            "synthesize one-shots, transcribe drum stems, run DnB flips, and transcribe voice."
        ),
        when_to_use=(
            "Use for standalone audio files, 4-stem separation, offline remix FLPs, loudness/reference "
            "diffs, raw loopback capture, sample indexing, DnB flips, and mic hum-to-MIDI. Use "
            "`fl_mixer` (`listen`, `compare_masking`) for transport-synced live mix auditioning."
        ),
        behavior=(
            "Loudness, Windows WASAPI, and macOS CoreAudio Process Tap work without virtual drivers; "
            "DSP stems/analysis use `[audio]` (`demucs` optional for MPS/GPU neural stems; `[polyphonic]` "
            "for Basic Pitch). File/note writers (`separate_stems`, `remix_to_flp`, `slice`, "
            "`melody_to_piano_roll`, `to_dnb_flip`) can write files or notes (`remix_to_flp` defaults "
            "to `dry_run=true`)."
        ),
        args_hint=(
            "JSON args for `action` (e.g. `path`/`audio_path`, `output_flp`, `seconds`, `backend`, "
            "`target_bpm`, `channel` 0-based, `pattern` 1-based)."
        ),
        groups=("audio", "voice"),
        prefixes=("audio_", "voice_", "gen_", "song_"),
        selector=lambda s: s.group in {"audio", "voice"},
    ),
    RouterDef(
        name="fl_project",
        title="Manage Project, FLP, UI and Session",
        purpose=(
            "Inspect project snapshots and metadata, save/undo/redo, CLI render, inspect/audit/diff/"
            "arrange or compile full `.flp` songs offline (`flp_build`, `midi_to_flp`, `arrange_song`), "
            "record live automation, control FL UI windows/pickers, run setup/repair (`setup`), manage "
            "background jobs (`job_*`) and takes (`take_*`), run batched/raw bridge calls, introspect "
            "FL's API, review/roll back session history, FLP transactions/versions (`tx_*`), project "
            "memory/Style DNA (`style_dna`), and the Session Console."
        ),
        when_to_use=(
            "Use for project-wide state, saving/undo/rollback, offline `.flp` files, live automation "
            "recording, FL UI windows, bridge reconnect/introspection, and batched actions. Use "
            "`fl_ping` for quick health checks, `fl_mixer` for mix checkpoints, and dedicated domain "
            "routers (`fl_transport`, `fl_patterns`, `fl_channels`, `fl_mixer`, `fl_plugins`, "
            "`fl_piano_roll`, `fl_playlist`) for normal domain edits."
        ),
        behavior=(
            "Offline `.flp` tools (`inspect_flp`, `audit_flp`, `diff_flp`, `flp_arrange`, `flp_build`) "
            "and `history` run without FL open (`flp_arrange`/`flp_build` are copy-on-write and default "
            "to `dry_run=true`); `render` requires interactive FL closed. Destructive actions (`save`, "
            "`save_as`, `undo`, `redo`, `rollback`, `render`, `call_raw`, `batch`, `flp_arrange`, "
            "`flp_build`) mutate project or file state (`rollback` defaults to `dry_run=true`)."
        ),
        args_hint=(
            "JSON args for `action` (e.g. `path`, `output_path`, `actions`, `steps`/`dry_run`, "
            "`window`). Use `action='help'` for schemas."
        ),
        groups=("project", "automation", "meta", "ui"),
        prefixes=("project_", "automation_", "fl_", "ui_"),
        selector=lambda s: (
            s.group in {"project", "automation", "meta", "ui"}
            and s.name not in _DISCOVERY_NAMES
        ),
    ),
)

COMPACT_ROUTER_NAMES: frozenset[str] = frozenset(r.name for r in ROUTER_DEFS)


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


def build_router_lookup(
    catalog: dict[str, ToolSpec],
    *,
    disabled: set[str],
    unsupported: set[str],
    include_unsupported: bool,
) -> dict[str, tuple[str, str]]:
    """Map each compact-routable tool name to `(router_name, short_action)`."""
    available = [
        spec for spec in catalog.values()
        if spec.name not in disabled and (include_unsupported or spec.name not in unsupported)
    ]
    lookup: dict[str, tuple[str, str]] = {}
    for rdef in ROUTER_DEFS:
        if rdef.name in disabled:
            continue
        members = [s for s in available if rdef.selector(s)]
        if not members:
            continue
        _, display_alias = _build_alias_map(members, rdef.prefixes)
        for s in members:
            lookup[s.name] = (rdef.name, display_alias[s.name])
    return lookup


def _make_router(
    rdef: RouterDef,
    specs: list[ToolSpec],
    journal: ActionJournal | None,
    owners: dict[str, list[tuple[str, str]]] | None = None,
) -> tuple[Callable[..., Any], str, ToolAnnotations]:
    alias_map, display_alias = _build_alias_map(specs, rdef.prefixes)
    tool_cache: dict[str, Tool] = {}
    short_aliases = [display_alias[s.name] for s in specs]
    enum_values = ["help", *short_aliases]
    short_list = ", ".join(short_aliases)
    group_list = ", ".join(f"'{g}'" for g in rdef.groups)

    description = (
        f"{rdef.purpose}\n\n"
        f"{rdef.when_to_use} Call `action='help'` for all {len(specs)} action signatures, or "
        f"`fl_enable_toolsets(enable=[{group_list}])` for flat typed tools.\n\n"
        f"{rdef.behavior}"
    )

    async def router(action, ctx, args=None):  # type: ignore[no-untyped-def]
        key = action.strip()
        if not key or key.lower() == "help":
            return {
                "router": rdef.name,
                "action_count": len(specs),
                "actions": [
                    {
                        "action": display_alias[s.name],
                        "tool": s.name,
                        "read_only": bool(s.annotations.read_only_hint),
                        "destructive": bool(s.annotations.destructive_hint),
                        "params": compact_params(s),
                        "summary": s.summary,
                    }
                    for s in specs
                ],
            }
        spec = alias_map.get(key) or alias_map.get(key.lower())
        if spec is None:
            hint = ""
            known = owners or {}
            elsewhere = [
                (r, a) for r, a in known.get(key) or known.get(key.lower()) or [] if r != rdef.name
            ]
            if elsewhere:
                calls = " or ".join(f"{r}(action={a!r})" for r, a in elsewhere)
                hint = f" {action!r} belongs to another router: call {calls}."
            raise ToolError(
                f"Unknown {rdef.name} action {action!r}.{hint} Valid actions: {short_list} (or 'help')."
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
        is_async = (
            tool_obj.is_async
            or inspect.iscoroutinefunction(spec.wrapped)
            or inspect.iscoroutinefunction(spec.fn)
        )
        try:
            if is_async:
                if (
                    tool_obj.context_kwarg is None
                    and ctx is not None
                    and _accepts_ctx_kwarg(tool_obj.fn)
                    and "ctx" not in call_args
                ):
                    result = await _run_async_tool_with_ctx(tool_obj, call_args, ctx)
                else:
                    result = await tool_obj.run(call_args, context=ctx, convert_result=False)  # type: ignore[arg-type]
            else:
                result = await to_thread.run_sync(
                    lambda: _run_sync_tool(tool_obj, call_args, ctx)
                )
            if inspect.isawaitable(result):
                result = await result
        except ToolError as exc:
            if journal is not None:
                journal.record(spec.name, call_args, ok=False, error=str(exc))
            raise
        except Exception as exc:
            if journal is not None:
                journal.record(spec.name, call_args, ok=False, error=str(exc))
            raise ToolError(f"{type(exc).__name__}: {exc}") from exc

        if isinstance(result, CallToolResult):
            if journal is not None:
                journal.record(
                    spec.name,
                    call_args,
                    result=result.structured_content,
                    ok=not result.is_error,
                )
            return result
        if mcp_ux.has_media(result):
            try:
                rich = mcp_ux.build_rich_call_result(result)
            except Exception:
                log.warning("%s: could not build media result; returning JSON", spec.name, exc_info=True)
            else:
                if journal is not None:
                    journal.record(spec.name, call_args, result=rich.structured_content, ok=True)
                return rich
        if journal is not None:
            journal.record(spec.name, call_args, result=result, ok=True)
        if isinstance(result, dict):
            return result
        return {"result": result}

    router.__name__ = rdef.name
    router.__doc__ = description
    router.__annotations__ = {
        "action": Annotated[
            str,
            Field(
                description=(
                    f"Action for `{rdef.name}` (pick from `enum`), or `'help'` to list parameter signatures."
                ),
                json_schema_extra={"enum": enum_values},
            ),
        ],
        "args": Annotated[
            dict[str, Any] | None,
            Field(description=rdef.args_hint),
        ],
        "ctx": Context,
        "return": dict[str, Any],
    }
    annotations = ToolAnnotations(
        read_only_hint=all(bool(s.annotations.read_only_hint) for s in specs),
        destructive_hint=any(bool(s.annotations.destructive_hint) for s in specs),
        idempotent_hint=all(bool(s.annotations.idempotent_hint) for s in specs),
        open_world_hint=any(bool(s.annotations.open_world_hint) for s in specs),
    )
    return router, description, annotations


def _router_owners(
    catalog: dict[str, ToolSpec],
    *,
    disabled: set[str],
    unsupported: set[str],
    include_unsupported: bool,
) -> dict[str, list[tuple[str, str]]]:
    """Map every tool name and short alias to the routers (and actions) that own it."""
    owners: dict[str, list[tuple[str, str]]] = {}
    for name, (router, action) in build_router_lookup(
        catalog, disabled=disabled, unsupported=unsupported, include_unsupported=include_unsupported,
    ).items():
        for key in {name, action}:
            owners.setdefault(key, []).append((router, action))
    return owners


def _accepts_ctx_kwarg(fn: Callable[..., Any]) -> bool:
    try:
        return "ctx" in inspect.signature(fn).parameters
    except (TypeError, ValueError):
        return False


async def _run_async_tool_with_ctx(tool_obj: Tool, call_args: dict[str, Any], ctx: Context) -> Any:
    """Validate arguments and await an async tool whose `ctx` param wasn't annotated as `Context`."""
    parsed = tool_obj.fn_metadata.arg_model.model_validate(call_args)
    kwargs = parsed.model_dump_one_level()
    kwargs["ctx"] = ctx
    return await tool_obj.fn(**kwargs)


def _run_sync_tool(tool_obj: Tool, call_args: dict[str, Any], ctx: Context | None) -> Any:
    """Validate arguments via the Tool's Pydantic metadata and call the underlying sync function."""
    parsed = tool_obj.fn_metadata.arg_model.model_validate(call_args)
    kwargs = parsed.model_dump_one_level()
    if ctx is not None:
        if tool_obj.context_kwarg:
            kwargs[tool_obj.context_kwarg] = ctx
        elif _accepts_ctx_kwarg(tool_obj.fn) and "ctx" not in kwargs:
            kwargs["ctx"] = ctx
    return tool_obj.fn(**kwargs)


def register_compact_routers(
    mcp: MCPServer,
    catalog: dict[str, ToolSpec],
    *,
    disabled: set[str],
    unsupported: set[str],
    include_unsupported: bool,
    journal: ActionJournal | None,
    only: set[str] | None = None,
) -> list[str]:
    """Register compact domain router tools on `mcp` and return their names.

    `only` limits registration to those router names (used to re-enable single routers).
    """
    available = [
        spec for spec in catalog.values()
        if spec.name not in disabled and (include_unsupported or spec.name not in unsupported)
    ]
    enabled_routers: list[str] = []
    routed: list[tuple[RouterDef, list[ToolSpec]]] = []
    for rdef in ROUTER_DEFS:
        if rdef.name in disabled or (only is not None and rdef.name not in only):
            continue
        members = [s for s in available if rdef.selector(s)]
        if members:
            routed.append((rdef, members))
    owners = _router_owners(catalog, disabled=disabled, unsupported=unsupported,
                            include_unsupported=include_unsupported)
    for rdef, members in routed:
        fn, description, annotations = _make_router(rdef, members, journal, owners)
        # A router never inherits a member's `_meta`: `fl_session_console`'s UI resource on
        # the whole `fl_project` router would open the console on every save or undo.
        mcp.add_tool(
            fn, name=rdef.name, title=rdef.title, description=description,
            annotations=annotations,
        )
        enabled_routers.append(rdef.name)
    return enabled_routers
