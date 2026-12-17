"""Startup and dynamic selection and discovery of fLMCP tool groups."""

from __future__ import annotations

import logging
import os
from functools import partial
from typing import Any

from mcp.server.mcpserver import MCPServer

from ..action_journal import ActionJournal
from . import (
    arrangement, audio, automation, channels, generators, meta, mixer, patterns,
    piano_roll, playlist, plugins, project, transport, ui, voice,
)
from ._compact import (
    COMPACT_ROUTER_NAMES,
    ROUTER_DEFS,
    build_router_lookup,
    compact_args_schema,
    compact_params,
    register_compact_routers,
)
from ._meta import ToolRegistrar, ToolSpec

log = logging.getLogger(__name__)

GROUPS = (
    ("meta", "Bridge health, reconnection, raw access, rollback journal and tool discovery", meta),
    ("transport", "Playback, recording, tempo and time signature", transport),
    ("patterns", "Pattern selection and management", patterns),
    ("channels", "Channel Rack, channel settings and step sequencer", channels),
    ("mixer", "Mixer inserts, routing, EQ, FX slots, live listening and workflows", mixer),
    ("plugins", "Plugin parameters, factory/user presets and editors", plugins),
    ("playlist", "Playlist tracks, clip capabilities and timeline markers", playlist),
    ("arrangement", "Arrangement and timeline navigation", arrangement),
    ("automation", "Record parameter automation", automation),
    ("project", "Project metadata, offline FLP inspection/patching, saving, undo and rendering", project),
    ("ui", "FL Studio windows and Channel Rack focus", ui),
    ("piano_roll", "Read and edit notes using ComposeWithLLM", piano_roll),
    ("generators", "Scales, chords, melodies, basslines and drum patterns", generators),
    ("voice", "Microphone recording and audio-to-MIDI transcription", voice),
    ("audio", "Live loopback capture, 4-stem separation, offline remix FLPs, sample indexing, analysis and DnB workflows", audio),
)

PRESETS = {
    "compact": "11 domain router tools + 4 discovery tools = 15 tools (~7k tokens, >90% smaller; default)",
    "all": "Every supported flat tool group (278 individual typed tools)",
    "unsupported": "Opt in to legacy placeholders for actions the public API cannot perform",
    "mix": "Playback, mixer and plugin controls, live listening, checkpoints and reference mastering",
    "core": "Bridge tools, transport and essential project operations",
    "lean": "Bridge diagnostics and common tools for composing in patterns",
}
DISCOVERY_TOOLS = {"fl_ping", "fl_list_toolsets", "fl_search_tools", "fl_enable_toolsets"}
CORE_PROJECT_TOOLS = {
    "project_metadata", "project_inspect_flp", "project_audit_flp", "project_diff_flp",
    "project_save", "project_undo", "project_redo", "project_undo_history",
    # v1.0: project memory, batched FLP transactions and the version store.
    "project_memory_get", "project_memory_update",
    "project_tx_begin", "project_tx_queue", "project_tx_preview", "project_tx_commit", "project_tx_abort",
    "project_versions", "project_version_diff", "project_version_rollback",
}
LEAN_TOOLS = {
    "project_undo", "project_snapshot", "project_memory_get", "project_memory_update", "mixer_diagnose", "mixer_peak_watch", "mixer_listen",
    "mixer_set_volume_db", "mixer_load_effect", "mixer_fx_slots", "mixer_set_slot",
    "plugin_search", "plugin_search_presets", "plugin_set_param_value",
    "fl_bridge_info", "fl_reconnect", "fl_history", "fl_rollback",
    "transport_play", "transport_stop", "transport_status", "transport_set_position",
    "transport_set_tempo", "transport_set_loop_mode", "transport_set_time_signature",
    "pattern_current", "pattern_list", "pattern_create", "pattern_select",
    "channel_all", "channel_info", "channel_select", "channel_set_volume",
    "channel_get_step_sequence", "channel_set_step_sequence",
    "mixer_all_tracks", "mixer_track_info", "mixer_set_volume",
    "piano_roll_status", "piano_roll_read", "piano_roll_add_notes", "piano_roll_add_chord",
    "piano_roll_quantize", "piano_roll_edit_notes",
}


UNSUPPORTED = {
    "playlist_place_pattern", "playlist_delete_clip", "playlist_list_clips", "playlist_delete_marker",
    "arrangement_list", "arrangement_select", "project_new", "project_open", "plugin_set_preset",
}
MIX_TOOLS = {
    "fl_bridge_info", "fl_batch", "fl_history", "fl_rollback",
    "transport_play", "transport_stop", "transport_status",
    "transport_set_position", "arrangement_set_selection", "arrangement_clear_selection",
    "project_snapshot", "project_inspect_flp", "project_undo", "project_render",
    "project_memory_get", "project_memory_update",
    "audio_loudness_report", "audio_compare_reference", "audio_list_loopback_devices", "audio_capture_live",
    "plugin_search", "plugin_search_presets", "plugin_find_param", "plugin_params",
    "plugin_get_param", "plugin_set_param", "plugin_set_param_value",
}


_ROUTER_ORDER = [r.name for r in ROUTER_DEFS]


def _env_names(key: str) -> set[str]:
    return {name.strip().lower() for name in os.environ.get(key, "").split(",") if name.strip()}


def register(mcp: MCPServer, *, journal: ActionJournal | None = None) -> None:
    requested = _env_names("FLMCP_TOOLSETS") or {"compact"}
    disabled = _env_names("FLMCP_DISABLE_TOOLS")
    groups: dict[str, dict[str, Any]] = {
        name: {"description": description, "enabled_tools": [], "tool_count": 0}
        for name, description, _ in GROUPS
    }
    catalog: dict[str, ToolSpec] = {}
    enabled_set: set[str] = set()
    compact_routers: list[str] = []
    known_tools: set[str] = set()
    unknown_groups = requested.difference(groups, PRESETS)
    if unknown_groups:
        log.warning("Unknown FLMCP_TOOLSETS entries: %s", ", ".join(sorted(unknown_groups)))

    def _selection_includes(selection: set[str], group: str, name: str) -> bool:
        if name in disabled:
            return False
        if name in UNSUPPORTED:
            return "unsupported" in selection
        if name in DISCOVERY_TOOLS:
            return True
        full_groups = selection | ({"meta", "transport"} if "core" in selection else set())
        included = (
            "all" in selection
            or group in full_groups
            or ("core" in selection and name in CORE_PROJECT_TOOLS)
            or ("lean" in selection and (group == "generators" or name in LEAN_TOOLS))
        )
        if "mix" in selection and (group == "mixer" or name in MIX_TOOLS):
            included = True
        return included

    def include(group: str, name: str) -> bool:
        known_tools.add(name)
        details = groups[group]
        details["tool_count"] += 1
        enabled = _selection_includes(requested, group, name)
        if enabled:
            details["enabled_tools"].append(name)
            enabled_set.add(name)
        return enabled

    def on_spec(spec: ToolSpec, _enabled: bool) -> None:
        catalog[spec.name] = spec
        if journal is not None and spec.annotations.read_only_hint:
            journal.mark_read_only(spec.name)

    def describe() -> dict[str, Any]:
        group_map = {
            name: {**details, "enabled_tools": list(details["enabled_tools"]),
                   "enabled_count": len(details["enabled_tools"])}
            for name, details in groups.items()
        }
        if compact_routers:
            group_map["compact"] = {
                "description": "Compact domain router tools wrapping the full catalog",
                "tool_count": len(COMPACT_ROUTER_NAMES),
                "enabled_tools": list(compact_routers),
                "enabled_count": len(compact_routers),
            }
        return {
            "selection": sorted(requested),
            "unsupported_tools": sorted(UNSUPPORTED),
            "presets": PRESETS,
            "groups": group_map,
            "disabled_tools": sorted(disabled & (known_tools | set(COMPACT_ROUTER_NAMES))),
            "enabled_tool_count": sum(d["enabled_count"] for d in group_map.values()),
            "configuration": (
                "Defaults to 'compact' (11 domain routers + 4 discovery tools = 15 tools, ~7k tokens). "
                "Set FLMCP_TOOLSETS to a comma-separated list of groups or presets (e.g. 'all', 'mix', "
                "'lean', 'core', 'mixer,piano_roll'), or call fl_enable_toolsets at runtime. Selections "
                "combine. Use all,unsupported to include legacy placeholders. fl_ping, fl_list_toolsets, "
                "fl_search_tools and fl_enable_toolsets are included in every selection. "
                "FLMCP_DISABLE_TOOLS excludes comma-separated tool names from any selection."
            ),
        }

    def search_tools(
        query: str = "",
        group: str | None = None,
        include_params: bool = True,
        include_unsupported: bool = False,
        limit: int = 25,
    ) -> dict[str, Any]:
        if limit < 1:
            raise ValueError("limit must be at least 1")
        if group is not None and group not in groups:
            raise ValueError(f"Unknown tool group {group!r}. Choose from {', '.join(sorted(groups))}")
        q_norm = query.strip().casefold()
        words = q_norm.split()
        # Unsupported placeholders become searchable once the session enabled them.
        include_unsupported = include_unsupported or "unsupported" in requested
        router_map = (
            build_router_lookup(
                catalog,
                disabled=disabled,
                unsupported=UNSUPPORTED,
                include_unsupported=include_unsupported,
                active_routers=compact_routers,
            )
            if compact_routers
            else {}
        )
        ranked: list[tuple[int, str, dict[str, Any]]] = []
        for spec in catalog.values():
            if not include_unsupported and spec.name in UNSUPPORTED and spec.name not in enabled_set:
                continue
            if group is not None and spec.group != group:
                continue
            name_low = spec.name.casefold()
            haystack = f"{spec.name} {spec.group} {spec.title} {spec.description}".casefold()
            if all(w in haystack for w in words):
                row: dict[str, Any] = {
                    "name": spec.name,
                    "group": spec.group,
                    "title": spec.title,
                    "enabled": spec.name in enabled_set,
                    "read_only": bool(spec.annotations.read_only_hint),
                    "destructive": bool(spec.annotations.destructive_hint),
                    "summary": spec.summary,
                }
                if spec.name in router_map:
                    r_name, r_action = router_map[spec.name]
                    row["router"] = r_name
                    row["router_action"] = r_action
                if spec.name in disabled:
                    row["blocked_by_env"] = True
                if include_params:
                    row["params"] = compact_params(spec)
                    row["args"] = compact_args_schema(spec, max_optional=12)
                if not q_norm:
                    rank = 2
                elif name_low == q_norm:
                    rank = 0
                elif all(w in name_low for w in words):
                    rank = 1
                elif all(w in spec.title.casefold() for w in words):
                    rank = 2
                else:
                    rank = 3
                ranked.append((rank, spec.name, row))
        ranked.sort(key=lambda item: (item[0], item[1]))
        matches = [row for _, _, row in ranked]
        total = len(matches)
        return {
            "total_matches": total,
            "returned": min(total, limit),
            "compact_active": bool(compact_routers),
            "tools": matches[:limit],
        }

    def _expand_targets(names: list[str]) -> tuple[set[str], bool, set[str]]:
        """Resolve groups, presets, router names or tool names into (tools, compact flag, routers)."""
        target_tools: set[str] = set()
        target_routers: set[str] = set()
        want_compact = False
        valid_groups = set(groups)
        for raw in names:
            token = raw.strip().lower()
            if not token:
                continue
            if token == "compact":
                want_compact = True
                continue
            if token in COMPACT_ROUTER_NAMES:
                if token not in disabled:
                    target_routers.add(token)
                continue
            if token in PRESETS:
                for spec in catalog.values():
                    if token == "unsupported":
                        if spec.name in UNSUPPORTED and spec.name not in disabled:
                            target_tools.add(spec.name)
                    elif _selection_includes({token}, spec.group, spec.name):
                        target_tools.add(spec.name)
                continue
            if token in valid_groups:
                for spec in catalog.values():
                    if spec.group == token and spec.name not in UNSUPPORTED and spec.name not in disabled:
                        target_tools.add(spec.name)
                continue
            if token in catalog:
                if token in disabled:
                    continue
                target_tools.add(token)
                continue
            raise ValueError(
                f"Unknown tool, group, or preset {raw!r}. "
                f"Valid groups: {', '.join(sorted(valid_groups))}; presets: {', '.join(sorted(PRESETS))}; "
                f"routers: {', '.join(_ROUTER_ORDER)}."
            )
        return target_tools, want_compact, target_routers

    def manage_toolsets(
        enable: list[str] | None = None,
        disable: list[str] | None = None,
    ) -> dict[str, Any]:
        nonlocal compact_routers
        if not enable and not disable:
            raise ValueError("Specify at least one entry in `enable` or `disable`")

        # Validate both lists before mutating requested / registered tool state.
        to_add, add_compact, add_routers = _expand_targets(enable) if enable else (set(), False, set())
        to_remove, drop_compact, drop_routers = _expand_targets(disable) if disable else (set(), False, set())

        added: list[str] = []
        removed: list[str] = []

        if enable:
            enable_tokens = {t.strip().lower() for t in enable if t.strip()}
            requested.update(t for t in enable_tokens if t in groups or t in PRESETS)
            for name in sorted(to_add):
                if name in enabled_set or name in disabled:
                    continue
                spec = catalog[name]
                mcp.add_tool(
                    spec.server_fn,
                    title=spec.title,
                    description=spec.description,
                    annotations=spec.annotations,
                    meta=spec.meta,
                )
                enabled_set.add(name)
                groups[spec.group]["enabled_tools"].append(name)
                added.append(name)
            wanted = set(COMPACT_ROUTER_NAMES) if add_compact else set(add_routers)
            wanted -= set(compact_routers)
            if wanted:
                routers = register_compact_routers(
                    mcp, catalog, disabled=disabled, unsupported=UNSUPPORTED,
                    include_unsupported="unsupported" in requested, journal=journal, only=wanted,
                    active_routers=lambda: compact_routers,
                )
                compact_routers.extend(routers)
                compact_routers.sort(key=_ROUTER_ORDER.index)
                added.extend(routers)

        if disable:
            disable_tokens = {t.strip().lower() for t in disable if t.strip()}
            for name in sorted(to_remove):
                if name in DISCOVERY_TOOLS or name not in enabled_set:
                    continue
                spec = catalog[name]
                mcp.remove_tool(name)
                enabled_set.remove(name)
                if name in groups[spec.group]["enabled_tools"]:
                    groups[spec.group]["enabled_tools"].remove(name)
                removed.append(name)
            dropping = set(compact_routers) if drop_compact else drop_routers & set(compact_routers)
            for rname in [r for r in compact_routers if r in dropping]:
                mcp.remove_tool(rname)
                compact_routers.remove(rname)
                removed.append(rname)
            requested.difference_update(t for t in disable_tokens if t in groups or t in PRESETS)

        # Keep routers with passthrough actions (e.g. fl_project -> fl_flp) and their
        # ToolAnnotations in sync whenever their target router is enabled or disabled.
        changed_routers = {r for r in (*added, *removed) if r in COMPACT_ROUTER_NAMES}
        if changed_routers:
            to_rebuild = {
                rdef.name
                for rdef in ROUTER_DEFS
                if rdef.passthrough_router in changed_routers
                and rdef.name in compact_routers
                and rdef.name not in changed_routers
            }
            if to_rebuild:
                for dep in sorted(to_rebuild):
                    mcp.remove_tool(dep)
                register_compact_routers(
                    mcp,
                    catalog,
                    disabled=disabled,
                    unsupported=UNSUPPORTED,
                    include_unsupported="unsupported" in requested,
                    journal=journal,
                    only=to_rebuild,
                    active_routers=lambda: compact_routers,
                )

        return {
            "ok": True,
            "added": added,
            "removed": removed,
            "changed": bool(added or removed),
            "enabled_tool_count": len(enabled_set) + len(compact_routers),
        }

    for group, _, module in GROUPS:
        tools = ToolRegistrar(mcp, partial(include, group), group=group, on_spec=on_spec)
        if group == "meta":
            module.register(
                tools,
                describe,
                search_tools=search_tools,
                manage_toolsets=manage_toolsets,
                journal=journal,
            )
        elif group == "mixer":
            module.register(tools, describe)
        elif group == "project":
            # Style DNA's `learn_journal` reads this server's live Action Journal.
            module.register(tools, journal=journal)
        else:
            module.register(tools)

    if "compact" in requested:
        compact_routers.extend(
            register_compact_routers(
                mcp,
                catalog,
                disabled=disabled,
                unsupported=UNSUPPORTED,
                include_unsupported="unsupported" in requested,
                journal=journal,
                active_routers=lambda: compact_routers,
            )
        )

    unknown_tools = disabled - known_tools - set(COMPACT_ROUTER_NAMES)
    if unknown_tools:
        log.warning("Unknown FLMCP_DISABLE_TOOLS entries: %s", ", ".join(sorted(unknown_tools)))
