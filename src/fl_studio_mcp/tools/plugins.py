"""Plugin introspection + parameter control for both channel generators and mixer FX slots."""

from __future__ import annotations

from typing import Annotated, Any, Literal, Optional

from pydantic import Field

from ..bridge_client import get_client
from ._meta import ToolRegistrar

_IndexDesc = (
    "0-based global Channel Rack index when `location='channel'`, or Mixer track index "
    "(0 = Master, 1..N = insert) when `location='mixer'`."
)
_SlotDesc = (
    "0-based Mixer FX slot index (within the track's current capacity; see `mixer_fx_slots`) "
    "when `location='mixer'`; keep -1 (default) when `location='channel'`."
)
_LocationDesc = (
    "Where the plugin lives: 'channel' (Channel Rack instrument/generator, default) or "
    "'mixer' (Mixer FX slot, requires a valid 0-based `slot`)."
)


def register(tools: ToolRegistrar) -> None:
    @tools.read("Search Installed Plugins")
    def plugin_search(
        query: Annotated[
            str,
            Field(description="Case-insensitive substring or category keywords to match against FL's Plugin database (e.g. 'reverb', 'limiter', 'eq', 'fabfilter'; empty lists all)."),
        ] = "",
        kind: Annotated[
            Literal["effect", "generator", "any"],
            Field(description="Filter plugin type: 'effect' (default, loadable via `mixer_load_effect`), 'generator' (instruments), or 'any'."),
        ] = "effect",
        limit: Annotated[
            int,
            Field(description="Maximum number of matching plugins to return (clamped to >= 1; default 50)."),
        ] = 50,
    ) -> dict[str, Any]:
        """Search FL Studio's local Plugin database (stock plugins plus scanned VST/AU plugins) by name or category.

        Use to discover exact effect names before calling `mixer_load_effect`; use
        `plugin_list_mixer_track` or `mixer_fx_slots` to inspect plugins already loaded in
        the live project. Reads local `.fst` database files directly so FL Studio does not
        need to be running.
        """
        from ..plugin_database import search

        found = search(query, None if kind == "any" else kind)
        return {"count": len(found), "plugins": [e.as_dict() for e in found[:max(1, limit)]]}

    @tools.read("Search Plugin and Mixer Presets")
    def plugin_search_presets(
        query: Annotated[
            str,
            Field(description="Case-insensitive substring or keywords matching preset name, plugin folder, or category (e.g. 'cathedral', 'drum room', 'momentary', 'mastering'; empty lists all)."),
        ] = "",
        plugin: Annotated[
            str | None,
            Field(description="Optional plugin name substring to narrow results (e.g. 'Fruity Reeverb 2', 'Gross Beat'). Ignored when `kind='mixer'`."),
        ] = None,
        kind: Annotated[
            Literal["effect", "generator", "mixer", "any"],
            Field(description="Preset tree to search: 'effect' (default, loadable via `mixer_load_effect(plugin=..., preset=...)`), 'generator', 'mixer' (mixer track presets), or 'any'."),
        ] = "effect",
        limit: Annotated[
            int,
            Field(description="Maximum number of matching presets to return (clamped to >= 1; default 50)."),
        ] = 50,
    ) -> dict[str, Any]:
        """Search FL Studio's user and factory `.fst` plugin and mixer presets by name, plugin, or category.

        Scans both `<user data>/FL Studio/Presets/Plugin presets` (user presets take priority)
        and `<FL install>/Data/Patches/Plugin presets` (factory presets), plus `Mixer presets`.
        Pass a returned preset name or `.fst` path to `mixer_load_effect` to load a named effect
        preset directly instead of stepping with `plugin_next_preset`. Runs offline without FL Studio.
        """
        from ..plugin_database import search_presets

        found = search_presets(query=query, plugin=plugin, kind=None if kind == "any" else kind)
        return {"count": len(found), "presets": [e.as_dict() for e in found[:max(1, limit)]]}

    @tools.read("Check Plugin Slot")
    def plugin_is_valid(
        index: Annotated[int, Field(description=_IndexDesc)],
        slot: Annotated[int, Field(description=_SlotDesc)] = -1,
        location: Annotated[Literal["channel", "mixer"], Field(description=_LocationDesc)] = "channel",
    ) -> dict[str, Any]:
        """Verify whether a valid plugin is loaded at a specific Channel Rack channel or Mixer FX slot.

        Use before reading or modifying parameters when unsure if a slot is occupied; prefer
        `mixer_fx_slots` or `plugin_list_mixer_track` to inspect all FX slots of a Mixer
        track at once, or `plugin_name` to read the loaded plugin's display name. Returns
        `valid=False` for empty slots without raising; raises if `index` is out of range.
        """
        return get_client().call("plugins.isValid", index=index, slot=slot, location=location)

    @tools.read("Get Plugin Name")
    def plugin_name(
        index: Annotated[int, Field(description=_IndexDesc)],
        slot: Annotated[int, Field(description=_SlotDesc)] = -1,
        location: Annotated[Literal["channel", "mixer"], Field(description=_LocationDesc)] = "channel",
    ) -> dict[str, Any]:
        """Retrieve the display name of the plugin loaded at a Channel Rack index or Mixer FX slot.

        Pass `location='channel'` with a 0-based channel `index` (and `slot=-1`) for an
        instrument, or `location='mixer'` with a Mixer track `index` (0 = Master) and
        0-based `slot` for an effect. Use `plugin_list_mixer_track` to inspect every FX slot
        on a Mixer track in one call, or `plugin_search` to browse installed plugins not
        yet loaded. Returns an empty/null name or error if the slot is empty or `index` is invalid.
        """
        return get_client().call("plugins.name", index=index, slot=slot, location=location)

    @tools.read("Count Plugin Parameters")
    def plugin_param_count(
        index: Annotated[int, Field(description=_IndexDesc)],
        slot: Annotated[int, Field(description=_SlotDesc)] = -1,
        location: Annotated[Literal["channel", "mixer"], Field(description=_LocationDesc)] = "channel",
    ) -> dict[str, Any]:
        """Return the total count of automatable parameters exposed by a loaded channel or mixer plugin.

        Use to gauge parameter count before paginating with `plugin_params`; prefer
        `plugin_find_param` directly when you already know a keyword like 'wet', 'cutoff',
        or 'threshold'. Raises a tool error if the target slot is empty or out of range.
        """
        return get_client().call("plugins.paramCount", index=index, slot=slot, location=location)

    @tools.read("List Plugin Parameters")
    def plugin_params(
        index: Annotated[int, Field(description=_IndexDesc)],
        slot: Annotated[int, Field(description=_SlotDesc)] = -1,
        location: Annotated[Literal["channel", "mixer"], Field(description=_LocationDesc)] = "channel",
        limit: Annotated[
            int,
            Field(description="Page size — maximum number of parameters to return starting from `offset` (default 128)."),
        ] = 128,
        offset: Annotated[
            int,
            Field(description="0-based starting parameter index for pagination (default 0)."),
        ] = 0,
    ) -> dict[str, Any]:
        """List a plugin's automatable parameters with 0-based indices, names, normalized values, and display strings.

        Use to browse a plugin's full control surface (paginate with `offset`/`limit` on
        large synths); prefer `plugin_find_param` when searching for a specific control by
        name, or `plugin_get_param` to read back one known index. Raises if the slot is empty.
        """
        return get_client().call("plugins.params",
                                 index=index, slot=slot, location=location,
                                 limit=limit, offset=offset)

    @tools.read("Read Plugin Parameter")
    def plugin_get_param(
        index: Annotated[int, Field(description=_IndexDesc)],
        param: Annotated[
            int,
            Field(description="0-based automatable parameter index (discover indices with `plugin_find_param` or `plugin_params`)."),
        ],
        slot: Annotated[int, Field(description=_SlotDesc)] = -1,
        location: Annotated[Literal["channel", "mixer"], Field(description=_LocationDesc)] = "channel",
    ) -> dict[str, Any]:
        """Read one plugin parameter's current normalized value (0.0..1.0) and FL display string (e.g. '-6.0 dB').

        Use to inspect or verify a single parameter after calling `plugin_set_param` or
        `plugin_set_param_value`; use `plugin_params` to read many parameters at once.
        Raises a tool error if the plugin slot is empty or `param` is out of range.
        """
        return get_client().call("plugins.getParam",
                                 index=index, param=param, slot=slot, location=location)

    @tools.write("Set Plugin Parameter", idempotent=True)
    def plugin_set_param(
        index: Annotated[int, Field(description=_IndexDesc)],
        param: Annotated[
            int,
            Field(description="0-based automatable parameter index (discover via `plugin_find_param` or `plugin_params`)."),
        ],
        value: Annotated[
            float,
            Field(description="Normalized parameter value between 0.0 and 1.0 (clamped to 0.0..1.0)."),
        ],
        slot: Annotated[int, Field(description=_SlotDesc)] = -1,
        location: Annotated[Literal["channel", "mixer"], Field(description=_LocationDesc)] = "channel",
    ) -> dict[str, Any]:
        """Set a plugin parameter using a raw normalized float between 0.0 and 1.0.

        Prefer `plugin_set_param_value` whenever you want real-world units like '-3 dB',
        '120 Hz', or '35%'; use this tool for stepped switches, non-numeric modes, or exact
        normalized positions, and use `automation_record_plugin_param` to record time-varying
        ramps. Raises a tool error if the slot is empty or `param` is out of range.
        """
        return get_client().call("plugins.setParam",
                                 index=index, param=param, value=value,
                                 slot=slot, location=location)

    @tools.write("Set Plugin Parameter in Real Units", idempotent=True)
    def plugin_set_param_value(
        index: Annotated[int, Field(description=_IndexDesc)],
        param: Annotated[
            int,
            Field(description="0-based automatable parameter index (discover via `plugin_find_param` or `plugin_params`)."),
        ],
        target: Annotated[
            str,
            Field(description="Desired parameter value in FL Studio's displayed units (e.g. '-6 dB', '2.5 kHz', '120 ms', '35%', or a bare number)."),
        ],
        slot: Annotated[int, Field(description=_SlotDesc)] = -1,
        location: Annotated[Literal["channel", "mixer"], Field(description=_LocationDesc)] = "channel",
    ) -> dict[str, Any]:
        """Set a plugin parameter directly in its displayed real-world units (dB, Hz, ms, %) via binary search.

        Preferred over `plugin_set_param` for continuous musical parameters: the bridge
        bisects the normalized value against FL's live display string and returns
        `value_string`, `verified` (within 1%), and `clamped` (if outside `range`).
        Stepped or non-numeric parameters return `verified=False`—use `plugin_set_param` for those.
        """
        return get_client().call("plugins.setParamValue",
                                 index=index, param=param, target=target,
                                 slot=slot, location=location)

    @tools.read("Find Plugin Parameters by Name")
    def plugin_find_param(
        index: Annotated[int, Field(description=_IndexDesc)],
        name_contains: Annotated[
            str,
            Field(description="Case-insensitive substring to match against parameter names (e.g. 'wet', 'decay', 'cutoff', 'ceil', 'gain')."),
        ],
        slot: Annotated[int, Field(description=_SlotDesc)] = -1,
        location: Annotated[Literal["channel", "mixer"], Field(description=_LocationDesc)] = "channel",
    ) -> dict[str, Any]:
        """Search a loaded plugin's automatable parameters by case-insensitive name substring.

        Fastest way to find the 0-based `param` index needed for `plugin_set_param_value` or
        `plugin_set_param` without dumping hundreds of synth parameters via `plugin_params`.
        Returns an empty list if no parameter name matches; raises if the slot is empty.
        """
        return get_client().call("plugins.findParam",
                                 index=index, name_contains=name_contains,
                                 slot=slot, location=location)

    @tools.read("Count Plugin Presets")
    def plugin_preset_count(
        index: Annotated[int, Field(description=_IndexDesc)],
        slot: Annotated[int, Field(description=_SlotDesc)] = -1,
        location: Annotated[Literal["channel", "mixer"], Field(description=_LocationDesc)] = "channel",
    ) -> dict[str, Any]:
        """Return the number of built-in presets exposed by a loaded channel or mixer plugin.

        Use before cycling presets with `plugin_next_preset` or `plugin_prev_preset` (some
        third-party VSTs report 0 presets to FL's scripting API). Read-only; raises if the
        target slot is empty or out of range.
        """
        return get_client().call("plugins.presetCount", index=index, slot=slot, location=location)

    @tools.write("Load Next Plugin Preset", destructive=True)
    def plugin_next_preset(
        index: Annotated[int, Field(description=_IndexDesc)],
        slot: Annotated[int, Field(description=_SlotDesc)] = -1,
        location: Annotated[Literal["channel", "mixer"], Field(description=_LocationDesc)] = "channel",
    ) -> dict[str, Any]:
        """Advance a loaded channel or mixer plugin to its next built-in preset, overwriting current parameter tweaks.

        FL's public scripting API exposes only relative preset stepping (`plugin_next_preset`
        / `plugin_prev_preset`), not jumping to a named preset. Save a `mix_checkpoint_save`
        first for mixer FX so you can roll back if the preset sounds worse. Raises if empty.
        """
        return get_client().call("plugins.nextPreset", index=index, slot=slot, location=location)

    @tools.write("Load Previous Plugin Preset", destructive=True)
    def plugin_prev_preset(
        index: Annotated[int, Field(description=_IndexDesc)],
        slot: Annotated[int, Field(description=_SlotDesc)] = -1,
        location: Annotated[Literal["channel", "mixer"], Field(description=_LocationDesc)] = "channel",
    ) -> dict[str, Any]:
        """Step a loaded channel or mixer plugin back to its previous built-in preset, overwriting current parameters.

        Pair with `plugin_next_preset` and `plugin_preset_count`. Consider saving a
        `mix_checkpoint_save` first for mixer FX before changing presets. Raises if empty.
        """
        return get_client().call("plugins.prevPreset", index=index, slot=slot, location=location)

    @tools.write("Load Plugin Preset by Index", destructive=True, idempotent=True)
    def plugin_set_preset(
        index: Annotated[int, Field(description=_IndexDesc)],
        preset: Annotated[
            int,
            Field(description="0-based preset index (unsupported by FL's public API; use `plugin_next_preset`/`plugin_prev_preset`)."),
        ],
        slot: Annotated[int, Field(description=_SlotDesc)] = -1,
        location: Annotated[Literal["channel", "mixer"], Field(description=_LocationDesc)] = "channel",
    ) -> dict[str, Any]:
        """Request loading a plugin preset by numeric index (unsupported by FL's public scripting API).

        Hidden from default toolsets (`unsupported` preset only); returns a structured note
        directing you to `plugin_next_preset` or `plugin_prev_preset`.
        """
        return get_client().call("plugins.setPreset",
                                 index=index, preset=preset, slot=slot, location=location)

    @tools.write("Show or Hide Plugin Editor")
    def plugin_show_editor(
        index: Annotated[int, Field(description=_IndexDesc)],
        slot: Annotated[int, Field(description=_SlotDesc)] = -1,
        location: Annotated[Literal["channel", "mixer"], Field(description=_LocationDesc)] = "channel",
        show: Annotated[
            Optional[bool],
            Field(description="True to open the plugin GUI window, False to close it, or None/omit to toggle visibility."),
        ] = None,
    ) -> dict[str, Any]:
        """Open, close, or toggle the GUI editor window of a specific Channel Rack or Mixer FX plugin.

        Pass `show=True/False` for deterministic visibility or omit (`None`) to toggle. Use
        `ui_show_window` / `ui_hide_window` for FL's main panels (Mixer, Piano Roll,
        Playlist). Note: focusing a plugin with its own transport (like Edison) can capture
        spacebar playback until another window is focused.
        """
        return get_client().call("plugins.showEditor",
                                 index=index, slot=slot, location=location, show=show)

    @tools.read("List Mixer Track Plugins")
    def plugin_list_mixer_track(
        track: Annotated[
            int,
            Field(description="Mixer track index (0 = Master, 1..N = insert tracks)."),
        ],
    ) -> dict[str, Any]:
        """List every loaded plugin name and 0-based FX slot index on one Mixer track.

        Use as a compact lookup of what effects are loaded on a track; prefer
        `mixer_fx_slots` when you also need each slot's `enabled` bypass flag, wet/dry
        `mix` level, and the track-wide `slots_enabled` switch. Raises on invalid `track`.
        """
        return get_client().call("plugins.listMixerTrack", track=track)

    @tools.read("Read FPC Drum Pads")
    def plugin_fpc_pads(
        index: Annotated[
            int,
            Field(description="0-based global Channel Rack index hosting an Image-Line FPC drum pad instrument."),
        ],
    ) -> dict[str, Any]:
        """Read pad count, mapped MIDI note numbers, colors, empty flags, and mute states from an FPC drum channel.

        Use before writing piano-roll drum notes (`gen_emit_drum_pattern_notes` or
        `piano_roll_add_notes`) onto an FPC channel so every drum hit targets the exact
        populated pad MIDI notes. Returns a structured error if `index` does not host FPC.
        """
        return get_client().call("plugins.fpcPads", index=index)
