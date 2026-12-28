"""Compact domain router tools (default `FLMCP_TOOLSETS=compact`).

Collapses the full 292-tool catalog into 11 domain router tools plus the 4 core
discovery tools (15 tools total, ~7k tokens instead of ~115k — >93% smaller), while preserving
strict Pydantic argument validation, canonical parameter aliasing, self-healing error messages,
JSON Schema `enum` discovery, accurate MCP annotations, `ToolError` reporting, rich MCP media
attachments, and session action journaling.
"""

from __future__ import annotations

import difflib
import inspect
import json
import logging
from collections.abc import Callable, Collection
from dataclasses import dataclass
from types import UnionType
from typing import Annotated, Any, Literal, Union, get_args, get_origin, get_type_hints

from anyio import to_thread
from mcp.server.mcpserver import Context, MCPServer
from mcp.server.mcpserver.exceptions import ToolError
from mcp.server.mcpserver.tools.base import Tool
from mcp.server.mcpserver.utilities.func_metadata import FuncMetadata
from mcp.types import CallToolResult, TextContent, ToolAnnotations
from pydantic import Field, ValidationError
from pydantic.fields import FieldInfo

from .. import bridge_client, mcp_ux, project_memory
from ..action_journal import ActionJournal
from ._meta import ToolSpec

_UNEXPECTED_TOP_LEVEL_KEYS = "__flmcp_unexpected_top_level_keys__"
_VALID_MEMORY_ROLES_ENUM = ", ".join(repr(r) for r in project_memory.ROLES)


class _RouterFuncMetadata(FuncMetadata):
    """Router metadata that catches top-level extra keys passed outside `args={...}`."""

    router_name: str
    extra_keys_handler: Any = None

    def validate_arguments(self, arguments_to_validate: dict[str, Any]) -> dict[str, Any]:
        extra_keys = (
            sorted(k for k in arguments_to_validate if k not in ("action", "args"))
            if isinstance(arguments_to_validate, dict)
            else []
        )
        validated = super().validate_arguments(arguments_to_validate)
        if extra_keys:
            validated[_UNEXPECTED_TOP_LEVEL_KEYS] = (
                extra_keys,
                {k: arguments_to_validate[k] for k in extra_keys},
            )
        return validated

    async def call_fn(
        self,
        fn: Callable[..., Any],
        fn_is_async: bool,
        arguments: dict[str, Any],
        arguments_to_pass_directly: dict[str, Any] | None = None,
    ) -> Any:
        extra_info = arguments.pop(_UNEXPECTED_TOP_LEVEL_KEYS, None)
        if extra_info is not None:
            extra_keys, extra_map = extra_info
            action_val = str(arguments.get("action") or "")
            if callable(self.extra_keys_handler):
                msg = self.extra_keys_handler(action_val, extra_keys, extra_map)
            else:
                msg = (
                    f"Parameters for {self.router_name}(action={action_val!r}) must be nested "
                    f"inside args={{...}}; you passed top-level: {', '.join(extra_keys)}."
                )
            raise ToolError(msg)
        return await super().call_fn(fn, fn_is_async, arguments, arguments_to_pass_directly)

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
    passthrough_selector: Callable[[ToolSpec], bool] | None = None
    passthrough_router: str | None = None


_DISCOVERY_NAMES = frozenset({
    "fl_ping",
    "fl_list_toolsets",
    "fl_search_tools",
    "fl_enable_toolsets",
})

_FLP_TOOL_NAMES = frozenset({
    "project_inspect_flp",
    "project_audit_flp",
    "project_diff_flp",
    "project_flp_arrange",
    "project_flp_build",
    "project_flp_add_automation",
    "project_flp_preview",
    "project_flp_sketch_beat",
    "project_export_delivery_pack",
    "project_midi_to_flp",
    "project_arrange_song",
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
    "project_style_dna",
    "project_sync_status",
    "project_sync_handoff",
})

_SCRIPT_STUDIO_TOOL_NAMES = frozenset({
    "fl_script_list",
    "fl_script_generate",
    "fl_script_install",
})

_SCRIPT_STUDIO_ACTION_ALIASES: dict[str, str] = {
    "script_list": "fl_script_list",
    "vfx_script_list": "fl_script_list",
    "fl_script_list": "fl_script_list",
    "pr_script_list": "fl_script_list",
    "script_generate": "fl_script_generate",
    "vfx_script_generate": "fl_script_generate",
    "fl_script_generate": "fl_script_generate",
    "pr_script_generate": "fl_script_generate",
    "script_validate": "fl_script_generate",
    "vfx_script_validate": "fl_script_generate",
    "fl_script_validate": "fl_script_generate",
    "pr_script_validate": "fl_script_generate",
    "script_simulate": "fl_script_generate",
    "vfx_script_simulate": "fl_script_generate",
    "fl_script_simulate": "fl_script_generate",
    "pr_script_simulate": "fl_script_generate",
    "script_install": "fl_script_install",
    "vfx_script_install": "fl_script_install",
    "fl_script_install": "fl_script_install",
    "pr_script_install": "fl_script_install",
}

_SCRIPT_VALIDATE_ALIASES = frozenset({
    "script_validate",
    "vfx_script_validate",
    "fl_script_validate",
    "pr_script_validate",
})


# Scoped, unambiguous canonical argument aliasing.
# An alias is rewritten ONLY when the supplied key is not itself a valid parameter of the target
# tool, the alias is semantically valid for the target tool, it maps unambiguously to a single
# valid target parameter, and that canonical parameter was not already supplied.
_PATH_ALIAS_TARGETS = frozenset({"flp_path", "project_path", "source_path", "path"})
_AUDIO_INPUT_PATH_ALIASES = frozenset({"audio_path", "acapella_path"})
_ALL_PATH_ALIAS_KEYS = _PATH_ALIAS_TARGETS | _AUDIO_INPUT_PATH_ALIASES
_DESTINATION_ONLY_PATH_TOOLS = frozenset({"project_save_as"})
_TRACK_ALIAS_TARGETS = frozenset({"mixer_track", "track"})

_DIRECT_ALIAS_GROUPS: tuple[tuple[frozenset[str], frozenset[str]], ...] = (
    (
        frozenset({"channel"}),
        frozenset({"channel", "channel_index"}),
    ),
    (
        frozenset({"pattern"}),
        frozenset({"pattern", "pattern_index"}),
    ),
    (
        frozenset({"tempo", "bpm"}),
        frozenset({"tempo", "bpm"}),
    ),
    (
        frozenset({"bars", "length_bars"}),
        frozenset({"bars", "length_bars"}),
    ),
    (
        frozenset({"key", "root"}),
        frozenset({"key", "root"}),
    ),
    (
        frozenset({"genre", "style", "pattern_style"}),
        frozenset({"genre", "style", "pattern_style"}),
    ),
    (
        frozenset({"max_seconds"}),
        frozenset({"max_seconds", "max_duration_sec"}),
    ),
)

_COMMIT_ALIAS_TOOLS = frozenset({"audio_build_kit"})

_MIXER_TRACK_PARAM_NAMES = frozenset({
    "track",
    "mixer_track",
    "source_track",
    "target_track",
    "primary_track",
    "secondary_track",
    "src_track",
    "dst_track",
    "return_track",
    "vocal_track",
    "kick_track",
    "bass_track",
    "master_track",
})

_CHANNEL_PARAM_NAMES = frozenset({
    "channel",
    "target_channel",
    "source_channel",
    "kick_channel",
    "drum_channel",
    "bass_channel",
    "melody_channel",
})

_NOTE_LIST_PARAM_NAMES = frozenset({
    "notes",
    "source_notes",
    "kick_notes",
    "target_notes",
})

_BOOL_CONTROL_PARAMS = frozenset({"apply", "dry_run", "commit"})
_INVERTED_BOOL_ALIASES: tuple[tuple[str, str], ...] = (
    ("apply", "dry_run"),
    ("execute", "dry_run"),
    ("dry_run", "apply"),
)


_MIXER_TRACK_PLUGIN_TOOLS = frozenset({
    "plugin_list_mixer_track",
    "plugin_design_to_target",
    "plugin_semantic_map",
    "plugin_shape_sound",
})


def _is_mixer_track_tool(tool_name: str | None) -> bool:
    """True when a tool's `track` parameter refers to a Mixer track (never Playlist or MIDI track)."""
    if not tool_name:
        return False
    name = tool_name.casefold()
    return (
        name.startswith(("mixer_", "mix_"))
        or (name.startswith(("auto_", "automation_")) and "mixer" in name)
        or name in _MIXER_TRACK_PLUGIN_TOOLS
    )


def _is_flp_project_tool(tool_name: str | None) -> bool:
    """True when a tool's `path` parameter refers to an `.flp` / FL Studio project path."""
    if not tool_name:
        return False
    name = tool_name.casefold()
    return name.startswith("project_") or "flp" in name


def _is_destination_only_path_tool(tool_name: str | None) -> bool:
    """True when a tool's `path` parameter is a write destination, never a source input."""
    if not tool_name:
        return False
    name = tool_name.casefold()
    return name in _DESTINATION_ONLY_PATH_TOOLS or name.endswith("_save_as")


def _is_audio_or_flp_tool(tool_name: str | None) -> bool:
    """True when `audio_path` / `acapella_path` -> `path` aliasing is semantically valid."""
    if not tool_name:
        return False
    name = tool_name.casefold()
    return name.startswith(("audio_", "voice_", "song_", "mixer_")) or _is_flp_project_tool(name)


ROUTER_DEFS: tuple[RouterDef, ...] = (
    RouterDef(
        name="fl_transport",
        title="Control FL Studio Transport",
        purpose=(
            "Playback, recording, tempo/BPM, time signature, song position, loop mode, "
            "metronome, count-in, and recording options."
        ),
        when_to_use=(
            "Use for transport, tempo/meter, and recording switches; use `fl_playlist` for loop ranges/markers."
        ),
        behavior=(
            "Needs live bridge (`fl_ping`). Reads are side-effect-free; writes are non-destructive and journaled."
        ),
        args_hint="Args (e.g. `bpm`, `position`, `numerator`/`denominator`, `mode`).",
        groups=("transport",),
        prefixes=("transport_",),
        selector=lambda s: s.group == "transport",
    ),
    RouterDef(
        name="fl_patterns",
        title="Manage FL Studio Patterns",
        purpose="Create, select, rename, color, clone, clear, resize, move, duplicate, and find patterns.",
        when_to_use=(
            "Use for pattern management; use `fl_channels` for steps, `fl_piano_roll` for notes, `fl_playlist` for lanes."
        ),
        behavior=(
            "Needs live bridge (`fl_ping`). Destructive edits (`clear`, `delete`, `move`, `duplicate_data`) are journaled."
        ),
        args_hint="Args; pattern indices are 1-based (Pattern 1 = `1`).",
        groups=("patterns",),
        prefixes=("pattern_",),
        selector=lambda s: s.group == "patterns",
    ),
    RouterDef(
        name="fl_channels",
        title="Control Channels and Step Sequencer",
        purpose=(
            "Loading Channel Rack instruments, volume/pan/pitch/swing, mute/solo, mixer routing, "
            "note audition, step-sequencer grids, per-step params, and Loop Starter rerolls."
        ),
        when_to_use=(
            "Use for Channel Rack and step grids; use `fl_piano_roll` for notes, `fl_compose` for generators, `fl_plugins` for params."
        ),
        behavior=(
            "Needs live bridge (`fl_ping`). Step overwrites (`set_step_sequence`, `clear_step_sequence`, `fill_steps`) are journaled."
        ),
        args_hint="Args; channels & steps 0-based; mixer target 0 = Master, 1..N = inserts.",
        groups=("channels",),
        prefixes=("channel_",),
        selector=lambda s: s.group == "channels",
    ),
    RouterDef(
        name="fl_mixer",
        title="Mix Tracks, EQ, FX and Checkpoints",
        purpose=(
            "Mixer faders (dB/norm), pan, mute/solo/arm, stereo, 3-band EQ (Hz/dB), routing/sends, "
            "FX slots/`.fst` loading, meters, Mix Doctor, live loopback (`listen`, `compare_masking`), "
            "closed-loop mixing (`converge_mix`, `auto_match_reference`, `auto_unmask`, `fit_eq2_master`), "
            "`balance`, `bounce_stems`, `vocal_chain`/`vocal_balance`, gain staging, FX intents/chains, "
            "sidechain, sections, and checkpoints."
        ),
        when_to_use="Use for Mixer edits, live loudness/masking, and checkpoints; use `fl_plugins` for params, `fl_audio` offline.",
        behavior=(
            "Needs live bridge (`fl_ping`). Macros default `dry_run=true` with auto rollback checkpoints; "
            "`bulk` and `checkpoint_restore` default `dry_run=false`."
        ),
        args_hint="Args; track `0` = Master, inserts `1..N`, FX slots 0-based. Prefer dB/Hz setters.",
        groups=("mixer",),
        prefixes=("mixer_", "mix_"),
        selector=lambda s: s.group == "mixer",
    ),
    RouterDef(
        name="fl_plugins",
        title="Inspect and Edit Plugins and Presets",
        purpose=(
            "Search plugins/`.fst` presets, map controls, shape/design sound (`shape_sound`, "
            "`design_to_target`), morph/mutate patches (`patch_morph`, `variations`), read/set params, "
            "step presets, mine patches (`patch_mine_*`), FPC pads, editors, and Patcher VFX scripts "
            "(`script_*`/`vfx_script_*`)."
        ),
        when_to_use="Use for generator/FX params, presets & VFX scripts; use `fl_mixer` (`load_effect`, `set_slot`, `apply_chain`) for Mixer FX.",
        behavior=(
            "Searches, `patch_mine_*` & VFX scripts run offline; live params need `fl_ping`. "
            "`shape_sound`, `patch_morph` & `script_install` default `dry_run=true`."
        ),
        args_hint="Args; generator (`index` 0-based, `slot=-1`) or Mixer FX (`index` track, `slot` 0-based).",
        groups=("plugins",),
        prefixes=("plugin_",),
        selector=lambda s: s.group == "plugins",
        passthrough_selector=lambda s: s.name in _SCRIPT_STUDIO_TOOL_NAMES,
        passthrough_router="fl_piano_roll",
    ),
    RouterDef(
        name="fl_piano_roll",
        title="Edit Piano Roll Notes and MIDI Files",
        purpose=(
            "Read, add, filter-edit, delete, clear, quantize, transpose, humanize, and duplicate "
            "Piano Roll notes (slide/porta/color), timeline selections, `.mid`/`.fsc` scores, and "
            "FL 2026 VFX/Piano Roll scripts (`script_*`)."
        ),
        when_to_use="Use for note I/O, `.mid`/`.fsc`, and scripts; use `fl_compose` for generators, `fl_audio` for transcription.",
        behavior=(
            "Runs via `ComposeWithLLM` (auto-triggered on Windows; shortcut/queue on macOS). "
            "`script_install` defaults `dry_run=true`."
        ),
        args_hint="Args; times/durations in bars, MIDI 0..127, `channel` 0-based, `pattern` 1-based.",
        groups=("piano_roll",),
        prefixes=("piano_roll_", "fl_"),
        selector=lambda s: s.group == "piano_roll",
    ),
    RouterDef(
        name="fl_playlist",
        title="Manage Playlist Tracks and Markers",
        purpose="Playlist track names, colors, mute/solo, editing tools, markers, loop selections, and marker jumps.",
        when_to_use=(
            "Use for live Playlist tracks/markers/loops. Live API cannot place/delete clips—use `fl_flp` offline."
        ),
        behavior="Needs live bridge (`fl_ping`). Reads are side-effect-free; writes are non-destructive.",
        args_hint="Args; Playlist lanes and `start_bar`/`end_bar` are 1-based.",
        groups=("playlist", "arrangement"),
        prefixes=("playlist_", "arrangement_"),
        selector=lambda s: s.group in {"playlist", "arrangement"},
    ),
    RouterDef(
        name="fl_compose",
        title="Compose Scales, Chords and Generators",
        purpose=(
            "Music theory, Piano Roll context analysis (`analyze_musical_context`), companions/variations "
            "(`compose_companion`, `compose_variations`), groove transfer (`transfer_groove`), "
            "progressions, melodies, basslines, arps, and drum patterns."
        ),
        when_to_use="Use for theory & generators; use `fl_piano_roll` for direct notes, `fl_audio` for DnB flips or transcription.",
        behavior="`compose_companion`/`transfer_groove` default `dry_run=true`; `emit_*` write to Piano Roll or steps.",
        args_hint="Args (e.g. `root='C4'`, `scale='minor'`, `style`, `channel`, `pattern`).",
        groups=("generators",),
        prefixes=("gen_",),
        selector=lambda s: s.group == "generators",
    ),
    RouterDef(
        name="fl_audio",
        title="Analyze Live Audio, Stems and Voice",
        purpose=(
            "Live loopback (WASAPI/CoreAudio), BS.1770 loudness, `delivery_check`, reference diffs, "
            "4-stem separation (`separate_stems`), `remix_to_flp`, `build_kit`, structure/groove, "
            "acapella match, sample search, one-shot synth, drum/bass/chord/voice transcription, and DnB flips."
        ),
        when_to_use="Use for audio files, stems, kits, sample search, DnB flips & voice; use `fl_mixer` (`listen`) for synced mix checks.",
        behavior="Loudness & loopback need no virtual drivers; DSP/stems use `[audio]`. `remix_to_flp` defaults `dry_run=true`.",
        args_hint="Args (e.g. `path`/`audio_path`, `output_flp`, `seconds`, `target_bpm`, `channel`).",
        groups=("audio", "voice"),
        prefixes=("audio_", "voice_", "gen_", "song_"),
        selector=lambda s: s.group in {"audio", "voice"},
    ),
    RouterDef(
        name="fl_flp",
        title="Compile, Edit, Version & Inspect .flp Files",
        purpose=(
            "Inspect, audit, diff, preview (`flp_preview`), sketch full beats (`flp_sketch_beat`), "
            "arrange, and compile `.flp` files offline (`flp_arrange`, `flp_build`, `flp_add_automation`, "
            "`midi_to_flp`, `arrange_song`), versioned transactions (`tx_*`), `versions`/`version_*`, "
            "Live/Disk `sync_*`, `memory_*`, and `style_dna`."
        ),
        when_to_use="Use for offline `.flp` compile/inspect/tx/versions/sync/memory/Style DNA; use `fl_project` for live session/UI/setup.",
        behavior=(
            "Runs offline (commits check live unsaved edits). Copy-on-write builders default `dry_run=true`; "
            "`tx_commit`/`version_rollback` archive prior versions."
        ),
        args_hint="Args (e.g. `path`/`project_path`/`flp_path`, `output_path`, `tx_id`, `version_id`, `dry_run`).",
        groups=("project",),
        prefixes=("project_",),
        selector=lambda s: s.name in _FLP_TOOL_NAMES,
    ),
    RouterDef(
        name="fl_project",
        title="Manage Project, Automation, UI and Session",
        purpose=(
            "Live project snapshot/metadata/version/load/changed state, save/undo/redo, CLI render, "
            "live automation (`record_*`), UI windows/browser/pickers, `setup`, `job_*`, `take_*`, "
            "batch/raw bridge calls, API introspect, history/rollback, and `session_console`."
        ),
        when_to_use="Use for live project, save/undo/rollback, automation, UI, setup, jobs/takes; use `fl_flp` offline.",
        behavior=(
            "`history`, `job_*`, `take_list`, `run_benchmark`, `setup(action='check')` run offline; "
            "`render` needs FL closed; `rollback` defaults `dry_run=true`."
        ),
        args_hint="Args (e.g. `flp_path`, `actions`, `steps`/`dry_run`, `window`, `job_id`, `take_id`).",
        groups=("project", "automation", "meta", "ui"),
        prefixes=("project_", "automation_", "fl_", "ui_"),
        selector=lambda s: (
            s.group in {"project", "automation", "meta", "ui"}
            and s.name not in _DISCOVERY_NAMES
            and s.name not in _FLP_TOOL_NAMES
        ),
        passthrough_selector=lambda s: s.name in _FLP_TOOL_NAMES,
        passthrough_router="fl_flp",
    ),
)

COMPACT_ROUTER_NAMES: frozenset[str] = frozenset(r.name for r in ROUTER_DEFS)
_ROUTER_DEFS_BY_NAME: dict[str, RouterDef] = {r.name: r for r in ROUTER_DEFS}


def resolve_router_action_candidates(router_name: str, action: str) -> list[str]:
    """Normalize a compact router action (including stripped/symmetric `fl_flp` aliases
    and `fl_plugins`/`fl_piano_roll` VFX Script Studio aliases) into candidate flat tool names."""
    rname = router_name.strip().lower()
    act = action.strip().lower()
    if not act or act == "help":
        return []
    rdef = _ROUTER_DEFS_BY_NAME.get(rname)
    if rdef is None:
        return []
    candidates: list[str] = []
    seen: set[str] = set()

    def _add(name: str) -> None:
        if name and name not in seen:
            seen.add(name)
            candidates.append(name)

    for pref in rdef.prefixes:
        _add(f"{pref}{act}")
        if act.startswith(pref):
            _add(act)
    if rname in ("fl_flp", "fl_project") and not act.startswith(("flp_", "project_")):
        _add(f"project_flp_{act}")
        if act.endswith("_flp") and len(act) > 4:
            _add(f"project_flp_{act[:-4]}")
    if rname in ("fl_plugins", "fl_piano_roll"):
        mapped = _SCRIPT_STUDIO_ACTION_ALIASES.get(act)
        if mapped is not None:
            _add(mapped)
    elif rname == "fl_compose":
        if act == "variations":
            _add("gen_compose_variations")
        elif act == "companion":
            _add("gen_compose_companion")
    return candidates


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


def _concise_params(spec: ToolSpec, *, max_items: int = 6) -> list[str]:
    all_params = compact_params(spec)
    if len(all_params) <= max_items:
        return all_params
    return [*all_params[:max_items], f"+{len(all_params) - max_items}"]


def _trim_summary(text: str, max_len: int = 100) -> str:
    clean = " ".join((text or "").split())
    if len(clean) <= max_len:
        return clean
    return clean[: max(1, max_len - 1)].rstrip(" ,;:-") + "…"


def _extract_annotated_field_desc(ann: Any) -> str | None:
    """Extract Pydantic `Field(description=...)` from `Annotated` (including Python 3.10 `Optional[Annotated[...]]`)."""
    origin = get_origin(ann)
    if origin is Annotated:
        args = get_args(ann)
        for item in args[1:]:
            if isinstance(item, FieldInfo) and isinstance(item.description, str) and item.description.strip():
                return item.description.strip()
        return _extract_annotated_field_desc(args[0]) if args else None
    if origin in (Union, UnionType):
        for sub in get_args(ann):
            if sub is type(None):
                continue
            found = _extract_annotated_field_desc(sub)
            if found:
                return found
    return None


def extract_param_descriptions(spec: ToolSpec) -> dict[str, str]:
    """Extract `{param_name: description}` from Pydantic `Field(description=...)` metadata."""
    try:
        sig = inspect.signature(spec.fn)
    except (TypeError, ValueError):
        return {}
    try:
        hints = get_type_hints(spec.fn, include_extras=True)
    except Exception:
        hints = {}
    out: dict[str, str] = {}
    for pname, param in sig.parameters.items():
        if pname == "ctx" or param.annotation is Context or str(param.annotation).endswith("Context"):
            continue
        ann = hints.get(pname, param.annotation)
        desc = _extract_annotated_field_desc(ann)
        if desc:
            out[pname] = desc
    if spec.name == "project_memory_update":
        for role_param in ("channel_roles", "mixer_roles"):
            desc = out.get(role_param)
            if desc and "Valid roles:" not in desc:
                out[role_param] = f"{desc} Valid roles: {_VALID_MEMORY_ROLES_ENUM}."
    elif spec.name in {"project_tx_queue", "project_tx_preview", "project_tx_commit", "project_tx_abort"}:
        tx_desc = out.get("tx_id")
        if (
            tx_desc
            and "`project_tx_begin`" in tx_desc
            and "action='tx_begin'" not in tx_desc
            and "`tx_begin`" not in tx_desc
        ):
            out["tx_id"] = tx_desc.replace(
                "`project_tx_begin`",
                "`fl_flp(action='tx_begin')` (flat: `project_tx_begin`)",
            )
    return out


def _format_type(ann: Any, *, drop_none: bool = False, max_literals: int | None = 5) -> str:
    """Format a Python type annotation into a concise, LLM-readable type string."""
    if ann is inspect.Parameter.empty or ann is Any:
        return "any"
    if isinstance(ann, str):
        return ann
    origin = get_origin(ann)
    if origin is Annotated:
        args = get_args(ann)
        return _format_type(args[0], drop_none=drop_none, max_literals=max_literals) if args else "any"
    if origin is Literal:
        vals = get_args(ann)
        if max_literals is None or len(vals) <= max_literals:
            return "|".join(repr(v) for v in vals)
        keep = max(1, max_literals - 1)
        head = "|".join(repr(v) for v in vals[:keep])
        return f"{head}|...(+{len(vals) - keep})"
    if origin in (Union, UnionType):
        args = get_args(ann)
        if drop_none:
            non_none = [a for a in args if a is not type(None)]
            if len(non_none) == 1:
                return _format_type(non_none[0], drop_none=False, max_literals=max_literals)
            if non_none:
                args = tuple(non_none)
        return "|".join(_format_type(a, drop_none=False, max_literals=max_literals) for a in args)
    if origin in (list, tuple, set, frozenset):
        args = get_args(ann)
        base = origin.__name__
        if not args or args == (Any,):
            return base
        if origin is tuple and len(args) == 2 and args[1] is Ellipsis:
            if args[0] is Any:
                return base
            return f"tuple[{_format_type(args[0], max_literals=max_literals)}, ...]"
        inner = ", ".join(_format_type(a, max_literals=max_literals) for a in args)
        return f"{base}[{inner}]"
    if origin is dict:
        args = get_args(ann)
        if len(args) == 2 and args[0] is str and args[1] is Any:
            return "dict"
        if len(args) == 2 and args != (Any, Any):
            return (
                f"dict[{_format_type(args[0], max_literals=max_literals)}, "
                f"{_format_type(args[1], max_literals=max_literals)}]"
            )
        return "dict"
    if ann is type(None):
        return "null"
    if isinstance(ann, type):
        return ann.__name__
    return str(ann).replace("typing.", "")


def _format_default(value: Any, *, max_len: int | None = 28) -> str:
    rendered = repr(value)
    if max_len is not None and len(rendered) > max_len:
        return rendered[: max(1, max_len - 3)] + "..."
    return rendered


def compact_args_schema(
    spec: ToolSpec,
    *,
    max_optional: int | None = None,
    full_literals: bool = False,
    include_descriptions: bool = False,
) -> dict[str, Any]:
    """Return a concise zero-round-trip argument schema (`{required, optional}`) for search/errors."""
    sig = inspect.signature(spec.fn)
    try:
        hints = get_type_hints(spec.fn, include_extras=False)
    except Exception:
        hints = {}
    max_lit = None if full_literals else 5
    max_def = None if full_literals else 28
    required: list[str] = []
    optional_items: list[tuple[str, str]] = []
    for pname, param in sig.parameters.items():
        if pname == "ctx" or param.annotation is Context or str(param.annotation).endswith("Context"):
            continue
        ann = hints.get(pname, param.annotation)
        if param.default is inspect.Parameter.empty:
            required.append(f"{pname}: {_format_type(ann, drop_none=False, max_literals=max_lit)}")
        else:
            tname = _format_type(ann, drop_none=True, max_literals=max_lit)
            optional_items.append((pname, f"{tname}={_format_default(param.default, max_len=max_def)}"))
    omitted = 0
    if max_optional is not None and len(optional_items) > max_optional:
        omitted = len(optional_items) - max_optional
        optional_items = optional_items[:max_optional]
    out: dict[str, Any] = {
        "required": required,
        "optional": dict(optional_items),
    }
    if omitted:
        out["optional_omitted"] = omitted
    if include_descriptions:
        descs = extract_param_descriptions(spec)
        if descs:
            out["param_descriptions"] = descs
    return out


def format_expected_args(
    router_name: str,
    action: str,
    spec: ToolSpec,
    *,
    max_optional: int = 16,
) -> str:
    """Single-line signature hint appended to compact router validation errors."""
    schema = compact_args_schema(spec, max_optional=max_optional)
    req_text = ", ".join(schema["required"])
    opt_parts = [f"{k}: {v}" for k, v in schema["optional"].items()]
    omitted = schema.get("optional_omitted", 0)
    if omitted:
        opt_parts.append(f"...(+{omitted} more)")
    opt_text = ", ".join(opt_parts)
    return (
        f"Expected args for {router_name}(action={action!r}): "
        f"required=[{req_text}], optional=[{opt_text}]"
    )


def _normalize_note_dict(
    note: Any,
    *,
    bar_key: str,
    len_key: str | None = None,
) -> Any:
    if not isinstance(note, dict):
        return note
    d = dict(note)
    if "pitch" in d and "midi" not in d:
        d["midi"] = d.pop("pitch")
    if bar_key == "time_bars":
        if "start_bar" in d and "time_bars" not in d:
            d["time_bars"] = d.pop("start_bar")
    elif bar_key == "start_bar":
        if "time_bars" in d and "start_bar" not in d:
            d["start_bar"] = d.pop("time_bars")
    if len_key == "duration_bars":
        if "length_bars" in d and "duration_bars" not in d:
            d["duration_bars"] = d.pop("length_bars")
    elif len_key == "length_bars":
        if "duration_bars" in d and "length_bars" not in d:
            d["length_bars"] = d.pop("duration_bars")
    return d


def apply_canonical_aliases(
    call_args: dict[str, Any],
    valid_params: set[str],
    *,
    tool_name: str | None = None,
    mapped_aliases: dict[str, str] | None = None,
) -> dict[str, Any]:
    """Rewrite safe, semantically-scoped alias parameter names into the target tool's canonical names.

    Guards:
    - Never touches a key that is already a valid parameter of the target tool.
    - Never overwrites an explicitly provided canonical target key.
    - Never aliases ambiguously when the target tool accepts multiple parameters in the same
      alias group, or when the caller supplied multiple conflicting alias keys for one target.
    - Scopes `mixer_track` -> `track` strictly to mixer / mixer-automation tools (never
      Playlist lanes, FLP automation lanes, or MIDI file tracks).
    - Scopes `flp_path`/`project_path` -> `path` strictly to FLP/project tools, blocks
      `path` -> `source_path` whenever `output_path` or `midi_path` is also valid, and
      blocks `source_path` -> `path` on destination-only write tools such as `project_save_as`.
    - Scopes `audio_path`/`acapella_path` -> `path` to audio/FLP tools that accept `path`
      (never destination-only write tools); scopes `channel`/`channel_index` -> `index` to
      `channel_*` tools, `pattern`/`pattern_index` -> `index` to `pattern_*` tools,
      `volume_db` -> `db` on `mixer_set_volume_db`, and `freq` -> `freq_hz` on mixer EQ/intent tools.
    - Normalizes `pitch` -> `midi` and `start_bar` <-> `time_bars` inside note-dict lists.
    - Boolean-inverted aliases (`apply`/`execute` -> `dry_run`, `dry_run` -> `apply`) fire
      only for real `bool` values and only when the target tool has a single bool-control
      parameter; `dry_run` is never silently mapped to `commit`.
    """
    if not call_args:
        return {}
    out = dict(call_args)
    tool_low = tool_name.casefold() if tool_name else ""

    def _record_alias(src_key: str, dst_key: str) -> None:
        if mapped_aliases is not None:
            mapped_aliases[src_key] = dst_key

    # Scoped path aliases
    path_targets = [k for k in _PATH_ALIAS_TARGETS if k in valid_params]
    if len(path_targets) == 1:
        target = path_targets[0]
        if target not in out:
            if target == "path":
                allowed_path_aliases: set[str] = set()
                if _is_flp_project_tool(tool_name):
                    allowed_path_aliases.update({"flp_path", "project_path"})
                if not _is_destination_only_path_tool(tool_name):
                    allowed_path_aliases.add("source_path")
                    if (
                        _is_audio_or_flp_tool(tool_name)
                        and "audio_path" not in valid_params
                        and "acapella_path" not in valid_params
                    ):
                        allowed_path_aliases.update(_AUDIO_INPUT_PATH_ALIASES)
            elif target == "source_path":
                allowed_path_aliases = {"flp_path", "project_path"}
                if "output_path" not in valid_params and "midi_path" not in valid_params:
                    allowed_path_aliases.add("path")
            elif target == "flp_path":
                allowed_path_aliases = {"project_path", "path"}
            else:  # target == "project_path"
                allowed_path_aliases = {"flp_path", "path"}
            supplied_paths = [k for k in _ALL_PATH_ALIAS_KEYS if k in out and k not in valid_params]
            if len(supplied_paths) == 1 and supplied_paths[0] in allowed_path_aliases:
                src_key = supplied_paths[0]
                out[target] = out.pop(src_key)
                _record_alias(src_key, target)
    elif not path_targets and _is_audio_or_flp_tool(tool_name):
        # Tools accepting `audio_path` or `acapella_path` (without `path`/`output_path`) accept `path`.
        audio_targets = [k for k in _AUDIO_INPUT_PATH_ALIASES if k in valid_params]
        if len(audio_targets) == 1:
            target = audio_targets[0]
            if target not in out and "output_path" not in valid_params:
                allowed = {"path"} | (_AUDIO_INPUT_PATH_ALIASES - {target})
                supplied = [k for k in _ALL_PATH_ALIAS_KEYS if k in out and k not in valid_params]
                if len(supplied) == 1 and supplied[0] in allowed:
                    src_key = supplied[0]
                    out[target] = out.pop(src_key)
                    _record_alias(src_key, target)

    # Scoped track aliases
    track_targets = [k for k in _TRACK_ALIAS_TARGETS if k in valid_params]
    if len(track_targets) == 1:
        target = track_targets[0]
        if target not in out:
            if target == "mixer_track":
                allowed_track_aliases = {"track", "track_index"}
            elif _is_mixer_track_tool(tool_name):
                allowed_track_aliases = {"mixer_track", "track_index"}
            else:
                allowed_track_aliases = set()
            if allowed_track_aliases:
                supplied_tracks = [
                    k for k in ("mixer_track", "track", "track_index")
                    if k in out and k not in valid_params
                ]
                if len(supplied_tracks) == 1 and supplied_tracks[0] in allowed_track_aliases:
                    src_key = supplied_tracks[0]
                    out[target] = out.pop(src_key)
                    _record_alias(src_key, target)

    # Scoped channel/pattern -> `index` aliases (fl_channels & fl_patterns)
    if "index" in valid_params and "index" not in out:
        if tool_low.startswith("channel_") and "channel" not in valid_params:
            supplied_ch = [k for k in ("channel", "channel_index") if k in out and k not in valid_params]
            if len(supplied_ch) == 1:
                src_key = supplied_ch[0]
                out["index"] = out.pop(src_key)
                _record_alias(src_key, "index")
        elif tool_low.startswith("pattern_") and "pattern" not in valid_params:
            supplied_pat = [k for k in ("pattern", "pattern_index") if k in out and k not in valid_params]
            if len(supplied_pat) == 1:
                src_key = supplied_pat[0]
                out["index"] = out.pop(src_key)
                _record_alias(src_key, "index")

    # Scoped mixer unit aliases: volume_db -> db, freq -> freq_hz
    if (
        tool_low == "mixer_set_volume_db"
        and "db" in valid_params
        and "db" not in out
        and "volume_db" in out
        and "volume_db" not in valid_params
    ):
        out["db"] = out.pop("volume_db")
        _record_alias("volume_db", "db")

    if (
        tool_low in {"mixer_set_eq_band", "mixer_apply_intent"}
        and "freq_hz" in valid_params
        and "freq_hz" not in out
        and "freq" in out
        and "freq" not in valid_params
    ):
        out["freq_hz"] = out.pop("freq")
        _record_alias("freq", "freq_hz")

    for target_candidates, group_keys in _DIRECT_ALIAS_GROUPS:
        matching_targets = [k for k in target_candidates if k in valid_params]
        if len(matching_targets) != 1:
            continue
        target = matching_targets[0]
        if target in out:
            continue
        supplied_aliases = [k for k in group_keys if k in out and k not in valid_params]
        if len(supplied_aliases) == 1:
            src_key = supplied_aliases[0]
            out[target] = out.pop(src_key)
            _record_alias(src_key, target)

    bool_targets = [k for k in _BOOL_CONTROL_PARAMS if k in valid_params]
    if len(bool_targets) == 1:
        target = bool_targets[0]
        if target not in out:
            if (
                target == "commit"
                and tool_low in _COMMIT_ALIAS_TOOLS
                and "dry_run" in out
                and "dry_run" not in valid_params
                and isinstance(out["dry_run"], bool)
            ):
                out["commit"] = not out.pop("dry_run")
                _record_alias("dry_run", "commit")
            else:
                matching_rules = [
                    src for src, dst in _INVERTED_BOOL_ALIASES
                    if dst == target and src in out and src not in valid_params and isinstance(out[src], bool)
                ]
                if len(matching_rules) == 1:
                    src = matching_rules[0]
                    out[target] = not out.pop(src)
                    _record_alias(src, target)

    # Normalize note dicts inside note lists (`pitch` -> `midi`, `start_bar` <-> `time_bars`)
    for nkey in _NOTE_LIST_PARAM_NAMES:
        if nkey in valid_params and isinstance(out.get(nkey), list):
            if tool_low == "piano_roll_delete_notes":
                bar_key, len_key = "time_bars", None
            elif tool_low.startswith("project_flp_"):
                bar_key, len_key = "start_bar", "length_bars"
            else:
                bar_key, len_key = "time_bars", "duration_bars"
            out[nkey] = [
                _normalize_note_dict(item, bar_key=bar_key, len_key=len_key)
                for item in out[nkey]
            ]

    if tool_low == "project_flp_build" and "patterns" in valid_params and isinstance(out.get("patterns"), list):
        norm_patterns = []
        for pat in out["patterns"]:
            if isinstance(pat, dict) and isinstance(pat.get("notes"), list):
                pat_copy = dict(pat)
                pat_copy["notes"] = [
                    _normalize_note_dict(item, bar_key="start_bar", len_key="length_bars")
                    for item in pat["notes"]
                ]
                norm_patterns.append(pat_copy)
            else:
                norm_patterns.append(pat)
        out["patterns"] = norm_patterns

    return out


def _annotation_accepts_int_only(ann: Any) -> bool:
    """True when `ann` expects an `int` (or `int | None`), never `str`."""
    if ann is inspect.Parameter.empty or ann is Any or isinstance(ann, str):
        return False
    origin = get_origin(ann)
    if origin is Annotated:
        args = get_args(ann)
        return _annotation_accepts_int_only(args[0]) if args else False
    if origin in (Union, UnionType):
        non_none = [a for a in get_args(ann) if a is not type(None)]
        return bool(non_none) and all(_annotation_accepts_int_only(a) for a in non_none)
    return ann is int


def _int_only_params(spec: ToolSpec) -> set[str]:
    sig = inspect.signature(spec.fn)
    try:
        hints = get_type_hints(spec.fn, include_extras=False)
    except Exception:
        hints = {}
    out: set[str] = set()
    for pname, param in sig.parameters.items():
        if pname == "ctx":
            continue
        ann = hints.get(pname, param.annotation)
        if _annotation_accepts_int_only(ann):
            out.add(pname)
    return out


def _is_int_string(value: str) -> bool:
    if not value:
        return False
    if value[0] in ("+", "-"):
        return len(value) > 1 and value[1:].isdigit()
    return value.isdigit()


def _is_non_negative_slot(value: Any) -> bool:
    if isinstance(value, int) and not isinstance(value, bool):
        return value >= 0
    if isinstance(value, str) and _is_int_string(value.strip()):
        return int(value.strip()) >= 0
    return False


def _param_default_int(spec: ToolSpec, param_name: str) -> int | None:
    try:
        param = inspect.signature(spec.fn).parameters.get(param_name)
    except (TypeError, ValueError):
        return None
    if param is None:
        return None
    default = param.default
    if isinstance(default, int) and not isinstance(default, bool):
        return default
    return None


def _resolve_live_name_index(kind: str, needle: str, lists: dict[str, list]) -> int | None:
    """Resolve exact names from one fresh inventory per kind for this call only."""
    if not needle:
        return None
    try:
        target = needle.strip().casefold()
        if kind not in lists:
            client = bridge_client.get_client()
            if not client.is_connected() and not client.can_wake():
                return None
            if kind == "mixer":
                # The filtered list also hides custom names starting with "Insert ".
                rows = client.call("mixer.allTracks", include_empty=True).get("tracks")
            else:
                rows = client.call("channels.all").get("channels")
            if not isinstance(rows, list):
                return None
            lists[kind] = rows
        matches = [
            int(row["index"])
            for row in lists[kind]
            if isinstance(row, dict)
            and isinstance(row.get("name"), str)
            and row["name"].strip().casefold() == target
            and isinstance(row.get("index"), int)
            and not isinstance(row.get("index"), bool)
        ]
        return matches[0] if len(matches) == 1 else None
    except Exception:  # noqa: BLE001 - best-effort live resolution
        return None


def _resolve_friendly_names(
    spec: ToolSpec,
    call_args: dict[str, Any],
    int_params: set[str],
    valid_params: set[str] | None = None,
) -> dict[str, Any]:
    """Resolve friendly track/channel names ('Master' -> 0, or live exact match) or raise crisp ValueError."""
    if not call_args:
        return call_args
    tool_low = spec.name.casefold()
    is_mixer_tool = _is_mixer_track_tool(spec.name)
    is_channel_tool = tool_low.startswith("channel_")
    is_plugin_tool = tool_low.startswith("plugin_")
    plugin_loc = str(call_args.get("location") or "").strip().casefold() if is_plugin_tool else ""
    plugin_slot = call_args.get("slot") if is_plugin_tool else None
    has_mixer_slot = _is_non_negative_slot(plugin_slot) if is_plugin_tool else False
    if valid_params is None:
        try:
            eff_valid_params: set[str] = set(inspect.signature(spec.fn).parameters)
        except (TypeError, ValueError):
            eff_valid_params = set()
    else:
        eff_valid_params = valid_params
    can_auto_set_mixer_loc = (
        is_plugin_tool
        and not plugin_loc
        and "location" in eff_valid_params
        and call_args.get("channel") is None
    )
    out = dict(call_args)
    auto_set_mixer_loc = False
    inventories: dict[str, list] = {}
    for pname, raw_val in list(out.items()):
        if pname not in int_params or not isinstance(raw_val, str):
            continue
        plugin_idx_mixer = False
        plugin_idx_channel = False
        if is_plugin_tool and pname == "index":
            if plugin_loc == "mixer" or (not plugin_loc and has_mixer_slot):
                plugin_idx_mixer = True
            elif plugin_loc == "channel" or tool_low == "plugin_fpc_pads" or not plugin_loc:
                plugin_idx_channel = True
        is_mixer_param = (
            pname == "mixer_track"
            or (is_mixer_tool and pname in _MIXER_TRACK_PARAM_NAMES)
            or plugin_idx_mixer
        )
        is_channel_param = (
            pname in _CHANNEL_PARAM_NAMES
            or (is_channel_tool and pname == "index")
            or plugin_idx_channel
        )
        if not is_mixer_param and not is_channel_param:
            continue
        stripped = raw_val.strip()
        if _is_int_string(stripped):
            if plugin_idx_mixer and can_auto_set_mixer_loc:
                auto_set_mixer_loc = True
            continue
        if is_mixer_param and stripped.casefold() == "master":
            out[pname] = 0
            if plugin_idx_mixer and can_auto_set_mixer_loc:
                auto_set_mixer_loc = True
            continue
        kind = "mixer" if is_mixer_param else "channel"
        resolved = _resolve_live_name_index(kind, stripped, inventories)
        if resolved is not None:
            out[pname] = resolved
            if plugin_idx_mixer and can_auto_set_mixer_loc:
                auto_set_mixer_loc = True
            continue
        if is_mixer_param:
            raise ValueError(
                f"{pname} {raw_val!r} must be an integer mixer track index (0=Master, 1..N=Inserts); "
                "call fl_project(action='snapshot') to see track indices."
            )
        raise ValueError(
            f"{pname} {raw_val!r} must be an integer channel index (0-based); "
            "call fl_channels(action='all') or fl_project(action='snapshot') to see channel indices."
        )
    default_plugin_idx = _param_default_int(spec, "index") if can_auto_set_mixer_loc else None
    if can_auto_set_mixer_loc and (
        auto_set_mixer_loc
        or (
            has_mixer_slot
            and (
                ("index" in out and out["index"] is not None)
                or ("index" not in out and default_plugin_idx is not None)
            )
        )
    ):
        out["location"] = "mixer"
        if "index" not in out and default_plugin_idx is not None:
            out["index"] = default_plugin_idx
    return out


def _format_validation_error(exc: ValidationError) -> str:
    """Format a Pydantic ValidationError into a crisp 1-2 line error without errors.pydantic.dev noise."""
    parts: list[str] = []
    for err in exc.errors(include_url=False):
        loc = ".".join(str(p) for p in err.get("loc") or ())
        msg = str(err.get("msg") or "invalid value").strip()
        parts.append(f"{loc}: {msg}" if loc else msg)
    summary = "; ".join(parts[:4])
    if len(parts) > 4:
        summary += f" (+{len(parts) - 4} more)"
    return f"ValidationError: {summary}" if summary else "ValidationError: invalid arguments"


def _strip_pydantic_noise(message: str) -> str:
    """Remove trailing `For further information visit https://errors.pydantic.dev/...` lines."""
    lines = [
        ln for ln in message.splitlines()
        if "errors.pydantic.dev" not in ln
    ]
    return "\n".join(lines).strip() or message


_ACTION_SYNONYMS: dict[str, tuple[str, ...]] = {
    "bpm": ("tempo",),
    "speed": ("tempo", "playback_speed"),
    "vol": ("volume",),
    "gain": ("volume", "gain_stage"),
    "change": ("set", "edit"),
    "update": ("set", "edit"),
    "modify": ("set", "edit"),
    "rename": ("set_name", "set_track_name", "name"),
    "recolor": ("set_color", "set_track_color", "color"),
    "reverb": ("setup_send", "apply_intent", "load_effect", "send", "intent", "effect"),
    "delay": ("setup_send", "apply_intent", "load_effect", "send", "intent", "effect"),
    "sidechain": ("setup_sidechain", "auto_unmask", "sidechain"),
    "effect": ("load_effect", "apply_intent", "apply_chain", "effect"),
    "remove": ("delete", "clear"),
    "del": ("delete",),
    "make": ("create", "build", "emit", "generate"),
    "new": ("create", "new"),
    "find": ("search", "find_by_name", "find_param"),
    "check": ("status", "diagnose", "audit", "delivery_check"),
    "export": ("render", "export_midi", "export_fsc", "bounce_stems"),
}

_LOCAL_ACTION_SYNONYMS: dict[str, tuple[str, ...]] = {
    "rename": ("set_name", "set_track_name"),
    "recolor": ("set_color", "set_track_color"),
    "color": ("set_color", "set_track_color"),
}

_PLAYLIST_CLIP_UNSUPPORTED_ACTIONS = frozenset({
    "place_clip",
    "add_clip",
    "delete_clip",
    "remove_clip",
    "insert_clip",
    "place_pattern",
})


def _suggest_actions(
    raw_action: str,
    valid_actions: list[str],
    prefixes: tuple[str, ...],
) -> list[str]:
    needle = raw_action.strip().casefold()
    if not needle:
        return []
    candidates = difflib.get_close_matches(needle, valid_actions, n=3, cutoff=0.55)
    if not candidates:
        for pref in prefixes:
            if needle.startswith(pref):
                stripped = needle[len(pref):]
                candidates = difflib.get_close_matches(stripped, valid_actions, n=3, cutoff=0.55)
                if candidates:
                    break
    if not candidates:
        raw_toks = [t for t in needle.replace("-", "_").split("_") if t]
        expanded: set[str] = set(raw_toks)
        direct_targets: set[str] = set()
        syn_keys = list(_ACTION_SYNONYMS)
        for tok in raw_toks:
            syns = _ACTION_SYNONYMS.get(tok)
            if syns is None and len(tok) >= 4:
                close_keys = difflib.get_close_matches(tok, syn_keys, n=2, cutoff=0.72)
                for ck in close_keys:
                    for val in _ACTION_SYNONYMS[ck]:
                        expanded.add(val)
                        if "_" in val:
                            direct_targets.add(val)
                            expanded.update(val.split("_"))
            elif syns is not None:
                for val in syns:
                    expanded.add(val)
                    if "_" in val:
                        direct_targets.add(val)
                        expanded.update(val.split("_"))
        scored: list[tuple[int, int, str]] = []
        for act in valid_actions:
            act_low = act.casefold()
            act_toks = set(act_low.split("_"))
            score = (3 if act_low in direct_targets else 0) + len(expanded & act_toks)
            if score > 0:
                scored.append((score, -len(act_toks), act))
        if scored:
            scored.sort(key=lambda item: (-item[0], -item[1], item[2]))
            candidates = [act for _, _, act in scored[:3]]
    return candidates


def _add_flp_stripped_aliases(
    mapping: dict[str, ToolSpec],
    display_alias: dict[str, str],
) -> None:
    """Allow intuitive `flp_`-stripped and symmetric `<verb>_flp` aliases
    (`sketch_beat`, `preview`/`preview_flp`, `build`/`build_flp`,
    `arrange`/`arrange_flp`, `add_automation`) on `fl_flp` without changing
    the canonical enum."""
    for spec in list(mapping.values()):
        short = display_alias.get(spec.name, "")
        if short.startswith("flp_"):
            stripped = short[4:]
            if stripped and stripped not in mapping:
                mapping[stripped] = spec
            symmetric = f"{stripped}_flp"
            if stripped and symmetric not in mapping:
                mapping[symmetric] = spec
        elif short == "export_delivery_pack" and "delivery_pack" not in mapping:
            mapping["delivery_pack"] = spec


def _add_script_studio_aliases(mapping: dict[str, ToolSpec]) -> None:
    """Register `vfx_script_*`, `pr_script_*`, `script_validate`, and `script_simulate`
    aliases onto a router alias or passthrough map containing FL 2026 Script Studio specs."""
    by_tool = {spec.name: spec for spec in mapping.values()}
    for alias, target_tool in _SCRIPT_STUDIO_ACTION_ALIASES.items():
        spec = by_tool.get(target_tool)
        if spec is not None and alias not in mapping:
            mapping[alias] = spec


def _rewrite_tx_help_text(text: str) -> str:
    """Clarify compact `fl_flp` action names alongside flat `project_tx_*` tool names in help."""
    replacements = (
        ("tx_begin", "`project_tx_begin`", "`fl_flp(action='tx_begin')` (`project_tx_begin`)"),
        ("tx_queue", "`project_tx_queue`", "`fl_flp(action='tx_queue')` (`project_tx_queue`)"),
        ("tx_preview", "`project_tx_preview`", "`fl_flp(action='tx_preview')` (`project_tx_preview`)"),
        ("tx_commit", "`project_tx_commit`", "`fl_flp(action='tx_commit')` (`project_tx_commit`)"),
        ("tx_abort", "`project_tx_abort`", "`fl_flp(action='tx_abort')` (`project_tx_abort`)"),
    )
    out = text
    for short, old, new in replacements:
        if old in out and f"action='{short}'" not in out and f"`{short}`" not in out:
            out = out.replace(old, new)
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
    active_routers: Collection[str] | None = None,
) -> dict[str, tuple[str, str]]:
    """Map each compact-routable tool name to `(router_name, short_action)`."""
    available = [
        spec for spec in catalog.values()
        if spec.name not in disabled and (include_unsupported or spec.name not in unsupported)
    ]
    active_set = set(active_routers) if active_routers is not None else None
    lookup: dict[str, tuple[str, str]] = {}
    for rdef in ROUTER_DEFS:
        if rdef.name in disabled or (active_set is not None and rdef.name not in active_set):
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
    passthrough_specs: list[ToolSpec] | None = None,
    passthrough_enabled: Callable[[], bool] | None = None,
    active_routers: Callable[[], Collection[str]] | None = None,
) -> tuple[Callable[..., Any], str, ToolAnnotations]:
    alias_map, display_alias = _build_alias_map(specs, rdef.prefixes)
    if rdef.name == "fl_flp":
        _add_flp_stripped_aliases(alias_map, display_alias)
    elif rdef.name == "fl_piano_roll":
        _add_script_studio_aliases(alias_map)
    elif rdef.name == "fl_compose":
        for _alias, _target in (("variations", "compose_variations"), ("companion", "compose_companion")):
            if _alias not in alias_map and _target in alias_map:
                alias_map[_alias] = alias_map[_target]
    passthrough_prefixes = (
        _ROUTER_DEFS_BY_NAME[rdef.passthrough_router].prefixes
        if rdef.passthrough_router and rdef.passthrough_router in _ROUTER_DEFS_BY_NAME
        else rdef.prefixes
    )
    passthrough_map, passthrough_display = (
        _build_alias_map(passthrough_specs, passthrough_prefixes) if passthrough_specs else ({}, {})
    )
    if passthrough_map and rdef.passthrough_router == "fl_flp":
        _add_flp_stripped_aliases(passthrough_map, passthrough_display)
    elif passthrough_map and rdef.passthrough_router == "fl_piano_roll":
        _add_script_studio_aliases(passthrough_map)
    tool_cache: dict[str, Tool] = {}
    int_params_cache: dict[str, set[str]] = {}
    short_aliases = [display_alias[s.name] for s in specs]
    enum_values = ["help", *short_aliases]
    group_list = ", ".join(f"'{g}'" for g in rdef.groups)

    description = (
        f"{rdef.purpose} {rdef.when_to_use} "
        f"`action='help'` lists {len(specs)} actions; `fl_enable_toolsets(enable=[{group_list}])` loads flat tools. "
        f"{rdef.behavior}"
    )

    def _unknown_action_error(bad_action: str) -> ToolError:
        key_low = bad_action.strip().lower()
        valid_choices = list(short_aliases)
        if passthrough_map and (passthrough_enabled is None or passthrough_enabled()):
            valid_choices.extend(passthrough_display.values())

        # 1. Explicit hint for unsupported live Playlist clip placement/deletion
        if rdef.name == "fl_playlist" and key_low in _PLAYLIST_CLIP_UNSUPPORTED_ACTIONS:
            return ToolError(
                f"Unknown {rdef.name} action {bad_action!r}. FL Studio's live scripting API cannot place "
                "or delete Playlist clips — use offline `fl_flp(action='flp_arrange')` or "
                "`fl_flp(action='tx_queue')` instead. Call fl_playlist(action='help') for live Playlist actions."
            )

        # 2. Local router verb synonyms take priority over unrelated cross-router matches (e.g. rename -> set_name)
        local_syns = [a for a in _LOCAL_ACTION_SYNONYMS.get(key_low, ()) if a in valid_choices]
        if local_syns:
            return ToolError(
                f"Unknown {rdef.name} action {bad_action!r}. Did you mean: {', '.join(local_syns)}? "
                f"Call {rdef.name}(action='help') for all actions."
            )

        # 3. Exact action match owned by another active router
        known = owners or {}
        live_routers = set(active_routers()) if callable(active_routers) else None
        elsewhere = [
            (r, a)
            for r, a in known.get(bad_action.strip()) or known.get(key_low) or []
            if r != rdef.name and (live_routers is None or r in live_routers)
        ]
        if elsewhere:
            calls = " or ".join(f"{r}(action={a!r})" for r, a in elsewhere)
            return ToolError(
                f"Unknown {rdef.name} action {bad_action!r}. {bad_action!r} belongs to another router: "
                f"call {calls}. Call {rdef.name}(action='help') for all actions."
            )

        # 4. Fuzzy and synonym-based local suggestions
        suggestions = _suggest_actions(bad_action, valid_choices, rdef.prefixes)
        if suggestions:
            return ToolError(
                f"Unknown {rdef.name} action {bad_action!r}. Did you mean: {', '.join(suggestions)}? "
                f"Call {rdef.name}(action='help') for all actions."
            )
        return ToolError(
            f"Unknown {rdef.name} action {bad_action!r}. "
            f"Call {rdef.name}(action='help') for all {len(specs)} actions (or use fl_search_tools)."
        )

    async def router(action, ctx, args=None):  # type: ignore[no-untyped-def]
        key = action.strip()
        if not key or key.lower() == "help":
            if isinstance(args, dict) and isinstance(args.get("action"), str) and args["action"].strip():
                target_key = args["action"].strip()
                target_spec = alias_map.get(target_key) or alias_map.get(target_key.lower())
                if target_spec is None and passthrough_map and (passthrough_enabled is None or passthrough_enabled()):
                    target_spec = passthrough_map.get(target_key) or passthrough_map.get(target_key.lower())
                if target_spec is None:
                    raise _unknown_action_error(target_key)
                resolved_name = (
                    display_alias.get(target_spec.name)
                    or passthrough_display.get(target_spec.name)
                    or target_key
                )
                summary_text = target_spec.summary
                desc_text = target_spec.description
                if target_spec.name.startswith("project_tx_"):
                    summary_text = _rewrite_tx_help_text(summary_text)
                    desc_text = _rewrite_tx_help_text(desc_text)
                help_out: dict[str, Any] = {
                    "router": rdef.name,
                    "action": resolved_name,
                    "tool": target_spec.name,
                    "title": target_spec.title,
                    "read_only": bool(target_spec.annotations.read_only_hint),
                    "destructive": bool(target_spec.annotations.destructive_hint),
                    "summary": summary_text,
                    "description": desc_text,
                    "params": compact_params(target_spec),
                    "args": compact_args_schema(target_spec, max_optional=None, full_literals=True),
                    "param_descriptions": extract_param_descriptions(target_spec),
                }
                if target_key.lower() not in (resolved_name.lower(), target_spec.name.lower()):
                    help_out["resolved_action"] = resolved_name
                    help_out["alias_note"] = (
                        f"Resolved alias: action {target_key!r} -> {resolved_name!r}."
                    )
                return help_out
            structured_help: dict[str, Any] = {
                "router": rdef.name,
                "action_count": len(specs),
                "actions": [
                    {
                        "action": display_alias[s.name],
                        "tool": s.name,
                        "read_only": bool(s.annotations.read_only_hint),
                        "destructive": bool(s.annotations.destructive_hint),
                        "params": _concise_params(s),
                        "summary": _trim_summary(s.summary, 100),
                    }
                    for s in specs
                ],
            }
            lean_actions: list[dict[str, Any]] = []
            for s in specs:
                act = display_alias[s.name]
                item: dict[str, Any] = {"action": act}
                if not any(s.name == f"{pref}{act}" for pref in rdef.prefixes):
                    item["tool"] = s.name
                if s.annotations.read_only_hint:
                    item["ro"] = True
                if s.annotations.destructive_hint:
                    item["destr"] = True
                p_list = _concise_params(s)
                if p_list:
                    item["params"] = ", ".join(p_list)
                item["summary"] = _trim_summary(s.summary, 90)
                lean_actions.append(item)
            lean_help: dict[str, Any] = {
                "router": rdef.name,
                "action_count": len(specs),
                "hint": f"Call {rdef.name}(action='help', args={{'action': '<name>'}}) for full schema & param_descriptions.",
                "actions": lean_actions,
            }
            if (
                rdef.passthrough_selector is not None
                and passthrough_specs
                and (passthrough_enabled is None or passthrough_enabled())
            ):
                active_pt_actions = [passthrough_display[s.name] for s in passthrough_specs]
                enabled_pt_tools = {s.name for s in passthrough_specs}
                target_name = rdef.passthrough_router or ""
                if target_name == "fl_piano_roll":
                    extra_hints: list[str] = []
                    if enabled_pt_tools & _SCRIPT_STUDIO_TOOL_NAMES:
                        extra_hints.append("vfx_script_*")
                    if "fl_script_generate" in enabled_pt_tools:
                        extra_hints.extend(("script_validate", "script_simulate"))
                    alias_part = f" (also accepts {', '.join(extra_hints)})" if extra_hints else ""
                    pt_note = (
                        f"Passthrough aliases to {target_name}{alias_part}; call "
                        f"{rdef.name}(action='help', args={{'action': '<name>'}}) for full schema."
                    )
                elif target_name == "fl_flp":
                    pt_note = (
                        f"Backwards-compatible passthrough aliases to {target_name}; prefer "
                        f"{target_name} directly or call {rdef.name}(action='help', args={{'action': '<name>'}}) for full schema."
                    )
                else:
                    pt_note = (
                        f"Passthrough aliases to {target_name}; call "
                        f"{rdef.name}(action='help', args={{'action': '<name>'}}) for full schema."
                    )
                pt_summary: dict[str, Any] = {
                    "target_router": target_name,
                    "actions": active_pt_actions,
                    "note": pt_note,
                }
                structured_help["passthrough_aliases"] = pt_summary
                lean_help["passthrough_aliases"] = pt_summary
            return CallToolResult(
                content=[TextContent(type="text", text=json.dumps(lean_help, ensure_ascii=False, separators=(",", ":")))],
                structured_content=structured_help,
            )
        spec = alias_map.get(key) or alias_map.get(key.lower())
        if spec is None and passthrough_map and (passthrough_enabled is None or passthrough_enabled()):
            spec = passthrough_map.get(key) or passthrough_map.get(key.lower())
        if spec is None:
            raise _unknown_action_error(action)
        resolved_action = display_alias.get(spec.name) or passthrough_display.get(spec.name) or key
        action_aliased = key.lower() not in (resolved_action.lower(), spec.name.lower())
        if spec.name not in tool_cache:
            tool_cache[spec.name] = Tool.from_function(
                spec.wrapped,
                name=spec.name,
                title=spec.title,
                description=spec.description,
                annotations=spec.annotations,
            )
            int_params_cache[spec.name] = _int_only_params(spec)
        tool_obj = tool_cache[spec.name]
        valid_params = set(tool_obj.fn_metadata.arg_model.model_fields)
        param_aliases: dict[str, str] = {}
        call_args = apply_canonical_aliases(
            dict(args) if args is not None else {},
            valid_params,
            tool_name=spec.name,
            mapped_aliases=param_aliases,
        )
        if spec.name in _SCRIPT_STUDIO_TOOL_NAMES:
            key_low = key.lower()
            if key_low in _SCRIPT_VALIDATE_ALIASES and "simulate" in valid_params and "simulate" not in call_args:
                call_args["simulate"] = False
            if (
                key_low.startswith("vfx_")
                and "kind" in valid_params
                and "kind" not in call_args
                and not call_args.get("template_id")
                and call_args.get("code") is not None
            ):
                call_args["kind"] = "vfx"
        unknown = sorted(set(call_args) - valid_params)
        if unknown:
            valid_list = ", ".join(sorted(valid_params)) or "(none)"
            expected_line = format_expected_args(rdef.name, resolved_action, spec)
            err_msg = (
                f"Unknown argument(s) for {spec.name}: {', '.join(unknown)}. "
                f"Valid parameters: {valid_list}.\n{expected_line}"
            )
            if journal is not None:
                journal.record(spec.name, call_args, ok=False, error=err_msg)
            raise ToolError(err_msg)
        int_params = int_params_cache[spec.name]
        needs_friendly_names = bool(int_params) and any(isinstance(call_args.get(p), str) for p in int_params)
        default_plugin_idx = _param_default_int(spec, "index") if spec.name.casefold().startswith("plugin_") else None
        needs_plugin_mixer_loc = (
            spec.name.casefold().startswith("plugin_")
            and "location" in valid_params
            and not str(call_args.get("location") or "").strip()
            and call_args.get("channel") is None
            and _is_non_negative_slot(call_args.get("slot"))
            and (
                ("index" in call_args and call_args.get("index") is not None)
                or ("index" not in call_args and default_plugin_idx is not None)
            )
        )
        if needs_friendly_names:
            try:
                call_args = await to_thread.run_sync(
                    lambda: _resolve_friendly_names(spec, call_args, int_params, valid_params=valid_params)
                )
            except ValueError as exc:
                expected_line = format_expected_args(rdef.name, resolved_action, spec)
                err_msg = f"{exc}\n{expected_line}"
                if journal is not None:
                    journal.record(spec.name, call_args, ok=False, error=err_msg)
                raise ToolError(err_msg) from exc
        elif needs_plugin_mixer_loc:
            call_args = {**call_args, "location": "mixer"}
            if "index" not in call_args and default_plugin_idx is not None:
                call_args["index"] = default_plugin_idx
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
        except ValidationError as exc:
            expected_line = format_expected_args(rdef.name, resolved_action, spec)
            err_msg = f"{_format_validation_error(exc)}\n{expected_line}"
            if journal is not None:
                journal.record(spec.name, call_args, ok=False, error=err_msg)
            raise ToolError(err_msg) from exc
        except ToolError as exc:
            if isinstance(exc.__cause__, ValidationError):
                expected_line = format_expected_args(rdef.name, resolved_action, spec)
                err_msg = f"{_format_validation_error(exc.__cause__)}\n{expected_line}"
                if journal is not None:
                    journal.record(spec.name, call_args, ok=False, error=err_msg)
                raise ToolError(err_msg) from exc.__cause__
            inner_prefix = f"Error executing tool {spec.name}: "
            clean_msg = _strip_pydantic_noise(str(exc).removeprefix(inner_prefix))
            if journal is not None:
                journal.record(spec.name, call_args, ok=False, error=clean_msg)
            if clean_msg != str(exc):
                raise ToolError(clean_msg) from (exc.__cause__ or exc)
            raise
        except Exception as exc:
            if journal is not None:
                journal.record(spec.name, call_args, ok=False, error=str(exc))
            raise ToolError(f"{type(exc).__name__}: {exc}") from exc

        if action_aliased or param_aliases:
            note_parts: list[str] = []
            if action_aliased:
                note_parts.append(f"action {key!r} -> {resolved_action!r}")
            if param_aliases:
                note_parts.append(
                    "param(s) " + ", ".join(f"{src!r} -> {dst!r}" for src, dst in param_aliases.items())
                )
            alias_note = f"Resolved alias: {'; '.join(note_parts)}."
            if isinstance(result, dict):
                result = dict(result)
                if action_aliased:
                    result.setdefault("resolved_action", resolved_action)
                if param_aliases:
                    result.setdefault("resolved_args", dict(param_aliases))
                existing_note = result.get("alias_note")
                result["alias_note"] = (
                    f"{existing_note} {alias_note}".strip()
                    if isinstance(existing_note, str) and existing_note.strip()
                    else alias_note
                )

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

    def _handle_extra_top_level_keys(
        raw_action: str,
        extra_keys: list[str],
        extra_map: dict[str, Any],
    ) -> str:
        act = raw_action.strip()
        target_spec = alias_map.get(act) or alias_map.get(act.lower())
        if target_spec is None and passthrough_map and (passthrough_enabled is None or passthrough_enabled()):
            target_spec = passthrough_map.get(act) or passthrough_map.get(act.lower())
        resolved_act = (
            display_alias.get(target_spec.name)
            or passthrough_display.get(target_spec.name)
            or act
        ) if target_spec is not None else act
        keys_text = ", ".join(extra_keys)
        example_args = ", ".join(f"{k!r}: ..." for k in extra_keys[:4])
        msg = (
            f"Parameters for {rdef.name}(action={resolved_act!r}) must be nested inside args={{...}}; "
            f"you passed top-level: {keys_text}. "
            f"Retry as: {rdef.name}(action={resolved_act!r}, args={{{example_args}}})."
        )
        if target_spec is not None:
            msg = f"{msg}\n{format_expected_args(rdef.name, resolved_act, target_spec)}"
            if journal is not None:
                journal.record(target_spec.name, extra_map, ok=False, error=msg)
        return msg

    router._flmcp_extra_keys_handler = _handle_extra_top_level_keys  # type: ignore[attr-defined]
    router.__name__ = rdef.name
    router.__doc__ = description
    router.__annotations__ = {
        "action": Annotated[
            str,
            Field(
                description="Action from `enum`, or `'help'` for signatures.",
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
    effective_specs = [*specs, *(passthrough_specs or ())]
    annotations = ToolAnnotations(
        read_only_hint=all(bool(s.annotations.read_only_hint) for s in effective_specs),
        destructive_hint=any(bool(s.annotations.destructive_hint) for s in effective_specs),
        idempotent_hint=all(bool(s.annotations.idempotent_hint) for s in effective_specs),
        open_world_hint=any(bool(s.annotations.open_world_hint) for s in effective_specs),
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
    """Validate arguments (with MCP JSON pre-parsing) and await an async tool with untyped `ctx`."""
    kwargs = tool_obj.fn_metadata.validate_arguments(call_args)
    kwargs["ctx"] = ctx
    return await tool_obj.fn(**kwargs)


def _run_sync_tool(tool_obj: Tool, call_args: dict[str, Any], ctx: Context | None) -> Any:
    """Validate arguments via the Tool's MCP metadata (including JSON pre-parsing) and call sync fn."""
    kwargs = tool_obj.fn_metadata.validate_arguments(call_args)
    if ctx is not None:
        if tool_obj.context_kwarg:
            kwargs[tool_obj.context_kwarg] = ctx
        elif _accepts_ctx_kwarg(tool_obj.fn) and "ctx" not in kwargs:
            kwargs["ctx"] = ctx
    return tool_obj.fn(**kwargs)


def _make_passthrough_predicate(
    target_router: str,
    active_routers: Callable[[], Collection[str]],
) -> Callable[[], bool]:
    def _is_enabled() -> bool:
        return target_router in active_routers()

    return _is_enabled


def register_compact_routers(
    mcp: MCPServer,
    catalog: dict[str, ToolSpec],
    *,
    disabled: set[str],
    unsupported: set[str],
    include_unsupported: bool,
    journal: ActionJournal | None,
    only: set[str] | None = None,
    active_routers: Callable[[], Collection[str]] | Collection[str] | None = None,
) -> list[str]:
    """Register compact domain router tools on `mcp` and return their names.

    `only` limits registration to those router names (used to re-enable single routers).
    `active_routers` supplies the live set (or callable returning it) of enabled compact
    routers so passthrough actions (e.g. `fl_project` -> `fl_flp`) stay disabled whenever
    their owning router is excluded or dynamically disabled.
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
    live_active_fn = active_routers if callable(active_routers) else None
    current_active = (
        set(live_active_fn()) if live_active_fn is not None
        else (set(active_routers) if active_routers is not None else set())
    )
    effective_active = current_active | {rdef.name for rdef, _ in routed}
    owners = _router_owners(catalog, disabled=disabled, unsupported=unsupported,
                            include_unsupported=include_unsupported)
    for rdef, members in routed:
        passthrough: list[ToolSpec] | None = None
        passthrough_gate: Callable[[], bool] | None = None
        if rdef.passthrough_selector is not None:
            target_router = rdef.passthrough_router
            if target_router is None or (target_router not in disabled and target_router in effective_active):
                passthrough = [s for s in available if rdef.passthrough_selector(s)]
                if target_router is not None and live_active_fn is not None:
                    passthrough_gate = _make_passthrough_predicate(target_router, live_active_fn)
        fn, description, annotations = _make_router(
            rdef,
            members,
            journal,
            owners,
            passthrough_specs=passthrough,
            passthrough_enabled=passthrough_gate,
            active_routers=live_active_fn,
        )
        # A router never inherits a member's `_meta`: `fl_session_console`'s UI resource on
        # the whole `fl_project` router would open the console on every save or undo.
        mcp.add_tool(
            fn, name=rdef.name, title=rdef.title, description=description,
            annotations=annotations,
        )
        tm = getattr(mcp, "_tool_manager", None)
        reg_tool = tm.get_tool(rdef.name) if tm is not None and hasattr(tm, "get_tool") else None
        if reg_tool is not None and isinstance(reg_tool.fn_metadata, FuncMetadata):
            orig_meta = reg_tool.fn_metadata
            reg_tool.fn_metadata = _RouterFuncMetadata(
                arg_model=orig_meta.arg_model,
                output_schema=orig_meta.output_schema,
                output_model=orig_meta.output_model,
                wrap_output=orig_meta.wrap_output,
                router_name=rdef.name,
                extra_keys_handler=getattr(fn, "_flmcp_extra_keys_handler", None),
            )
        enabled_routers.append(rdef.name)
    return enabled_routers
