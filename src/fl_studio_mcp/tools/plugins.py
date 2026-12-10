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

    @tools.read("Map Plugin Controls Semantically")
    def plugin_map_controls(
        index: Annotated[int, Field(description=_IndexDesc)],
        slot: Annotated[int, Field(description=_SlotDesc)] = -1,
        location: Annotated[Literal["channel", "mixer"], Field(description=_LocationDesc)] = "channel",
        refresh: Annotated[
            bool,
            Field(description="If True, bypass the local plugin control-map cache and rescan all automatable parameters (default False)."),
        ] = False,
    ) -> dict[str, Any]:
        """Auto-classify any FL stock or 3rd-party synth/FX plugin's parameters into canonical musical controls (cutoff, resonance, ADSR, detune, drive, reverb, etc.).

        Solves the 500–2,000 raw-parameter problem on synths like Serum, Vital, Diva, FLEX,
        Sytrus, or FabFilter: scans once, caches the canonical semantic map locally, and returns
        each mapped control's index, label, group, current normalized value, and display string.
        Pair with `plugin_shape_sound` or `plugin_patch_morph`.
        """
        from ..sound_design import map_plugin_controls
        return map_plugin_controls(get_client(), index=index, slot=slot, location=location, refresh=refresh)

    @tools.write("Shape Plugin Sound by Musical Intent", destructive=True)
    def plugin_shape_sound(
        index: Annotated[int, Field(description=_IndexDesc)],
        intent: Annotated[
            Literal[
                "plucky_lead", "warm_pad", "reese_bass", "tight_808", "acid_303",
                "brighter", "darker", "snappier", "lush", "wider", "tighter", "gritty",
            ],
            Field(description="Musical sound-design archetype or sculpting intent (e.g. 'plucky_lead', 'warm_pad', 'reese_bass', 'tight_808', 'brighter', 'snappier', 'lush', 'gritty')."),
        ],
        amount: Annotated[
            float,
            Field(description="Intent intensity multiplier between 0.1 and 2.0 (default 1.0)."),
        ] = 1.0,
        lock_groups: Annotated[
            list[str] | None,
            Field(description="Optional semantic groups or control names to keep untouched (e.g. `['amp_env', 'pitch']`, `['reverb_mix']`)."),
        ] = None,
        slot: Annotated[int, Field(description=_SlotDesc)] = -1,
        location: Annotated[Literal["channel", "mixer"], Field(description=_LocationDesc)] = "channel",
        audition: Annotated[
            bool,
            Field(description="If True (for `location='channel'` and `dry_run=False`), trigger a test note before and after via live loopback audio to measure brightness, sub weight, and punch changes (default False)."),
        ] = False,
        audition_note: Annotated[
            int,
            Field(description="MIDI note number triggered when `audition=True` (default 48 = C3)."),
        ] = 48,
        dry_run: Annotated[
            bool,
            Field(description="If True (default), preview every planned parameter change without modifying the plugin; set False to save an automatic backup snapshot and apply."),
        ] = True,
    ) -> dict[str, Any]:
        """Sculpt any mapped FL stock or 3rd-party synth/FX plugin using a high-level musical sound-design intent with optional live audio audition.

        Automatically maps the target plugin's controls via `plugin_map_controls`, computes
        bounded normalized changes for the requested `intent`, saves an automatic backup patch
        snapshot (`pre-shape-...`) before applying when `dry_run=False`, and optionally auditions
        before/after spectral brightness, sub energy, and transient punch via live loopback capture.
        """
        from .. import sound_design

        client = get_client()
        mapped = sound_design.map_plugin_controls(client, index=index, slot=slot, location=location)
        plan = sound_design.plan_shape_sound(mapped, intent=intent, amount=amount, lock_groups=lock_groups)
        if dry_run or not plan["changes"]:
            return {**plan, "dry_run": dry_run}

        import secrets
        import time as _time

        backup = sound_design.save_patch_snapshot(
            client,
            f"pre-shape-{intent}-{int(_time.time())}-{secrets.token_hex(2)}",
            index=index,
            slot=slot,
            location=location,
            mapped_only=True,
        )
        before_audio = None
        if audition and location == "channel":
            before_audio = sound_design.audition_channel_sound(client, channel=index, note=audition_note)

        client.call("project.saveUndo", name=f"fLMCP shape {mapped['plugin']} ({intent})")
        applied = sound_design.apply_param_changes(
            client, index=index, slot=slot, location=location, changes=plan["changes"]
        )
        after_audio = None
        if audition and location == "channel":
            after_audio = sound_design.audition_channel_sound(client, channel=index, note=audition_note)

        return {
            **plan,
            "ok": all(r["ok"] for r in applied),
            "dry_run": False,
            "backup_snapshot": backup["name"],
            "applied": applied,
            "audition_before": before_audio,
            "audition_after": after_audio,
        }

    @tools.write("Snapshot, Mutate or Morph Plugin Patches", destructive=True)
    def plugin_patch_morph(
        action: Annotated[
            Literal["snapshot", "list", "restore", "mutate", "morph"],
            Field(description="Patch workflow action: `'snapshot'` (save current patch), `'list'` (list saved snapshots), `'restore'` (load a saved snapshot), `'mutate'` (controlled random variation with locked groups), or `'morph'` (interpolate between `snapshot_a` and `snapshot_b` at blend `t`)."),
        ],
        index: Annotated[int, Field(description=_IndexDesc)] = 0,
        slot: Annotated[int, Field(description=_SlotDesc)] = -1,
        location: Annotated[Literal["channel", "mixer"], Field(description=_LocationDesc)] = "channel",
        name: Annotated[
            str | None,
            Field(description="Snapshot name for `'snapshot'` or `'restore'` (e.g. 'lead_v1')."),
        ] = None,
        snapshot_a: Annotated[
            str | None,
            Field(description="First saved snapshot name for `'morph'` (`t=0.0`)."),
        ] = None,
        snapshot_b: Annotated[
            str | None,
            Field(description="Second saved snapshot name for `'morph'` (`t=1.0`)."),
        ] = None,
        t: Annotated[
            float,
            Field(description="Interpolation factor for `'morph'` between 0.0 (`snapshot_a`) and 1.0 (`snapshot_b`), default 0.5."),
        ] = 0.5,
        amount: Annotated[
            float,
            Field(description="Perturbation scale for `'mutate'` (0.01..0.6, default 0.15)."),
        ] = 0.15,
        seed: Annotated[
            int,
            Field(description="Deterministic random seed for `'mutate'` so variations are reproducible (default 42)."),
        ] = 42,
        lock_groups: Annotated[
            list[str] | None,
            Field(description="Semantic control groups to lock during `'mutate'` or `'morph'` (defaults to `['pitch', 'level']` for `'mutate'`)."),
        ] = None,
        plugin_filter: Annotated[
            str | None,
            Field(description="Optional plugin name filter when `action='list'`."),
        ] = None,
        dry_run: Annotated[
            bool,
            Field(description="If True (default) on `'restore'`, `'mutate'`, or `'morph'`, preview parameter changes without modifying FL Studio; set False to apply."),
        ] = True,
    ) -> dict[str, Any]:
        """Save named plugin patch snapshots, generate locked-group musical variations (`mutate`), or smoothly interpolate between two saved patches (`morph`).

        Works across FL stock generators/FX and 3rd-party VST synths (Serum, Vital, Diva, etc.).
        `'mutate'` locks `'pitch'` and `'level'` by default so variations stay in key and never
        spike volume. Always preview `'restore'`, `'mutate'`, and `'morph'` with `dry_run=True` first.
        """
        from .. import sound_design

        if action == "list":
            return sound_design.list_patch_snapshots(plugin=plugin_filter)

        client = get_client()
        if action == "snapshot":
            if not name:
                raise ValueError("Provide `name` when action='snapshot'")
            return sound_design.save_patch_snapshot(client, name, index=index, slot=slot, location=location)

        if action == "restore":
            if not name:
                raise ValueError("Provide `name` when action='restore'")
            snap = sound_design.load_patch_snapshot(name)
            live_resp = client.call("plugins.name", index=index, slot=slot, location=location)
            live_name = str(live_resp.get("name") or "").strip() if isinstance(live_resp, dict) else ""
            if (isinstance(live_resp, dict) and live_resp.get("ok") is False) or not live_name:
                err = live_resp.get("error") if isinstance(live_resp, dict) else None
                raise ValueError(err or f"No plugin loaded at {location} index={index} slot={slot}")
            if snap.get("plugin") and live_name.casefold() != str(snap["plugin"]).casefold():
                raise ValueError(
                    f"Target plugin mismatch: snapshot {snap['name']!r} is for {snap['plugin']!r}, "
                    f"but {location} index={index} slot={slot} hosts {live_name!r}."
                )
            changes = [{"param": int(k), "after": float(v)} for k, v in (snap.get("params") or {}).items()]
            if dry_run:
                return {"ok": True, "dry_run": True, "action": "restore", "name": snap["name"], "plugin": snap["plugin"], "param_count": len(changes)}
            client.call("project.saveUndo", name=f"fLMCP restore patch {snap['name']}")
            applied = sound_design.apply_param_changes(client, index=index, slot=slot, location=location, changes=changes)
            return {"ok": all(r["ok"] for r in applied), "dry_run": False, "action": "restore", "name": snap["name"], "applied_count": len(applied), "applied": applied}

        if action == "mutate":
            mapped = sound_design.map_plugin_controls(client, index=index, slot=slot, location=location)
            plan = sound_design.plan_mutate_patch(mapped, amount=amount, seed=seed, lock_groups=lock_groups)
            if dry_run or not plan["changes"]:
                return {**plan, "dry_run": dry_run, "action": "mutate"}
            client.call("project.saveUndo", name=f"fLMCP mutate {mapped['plugin']} (seed={seed})")
            applied = sound_design.apply_param_changes(client, index=index, slot=slot, location=location, changes=plan["changes"])
            return {**plan, "ok": all(r["ok"] for r in applied), "dry_run": False, "action": "mutate", "applied": applied}

        if action == "morph":
            if not snapshot_a or not snapshot_b:
                raise ValueError("Provide both `snapshot_a` and `snapshot_b` when action='morph'")
            sa = sound_design.load_patch_snapshot(snapshot_a)
            sb = sound_design.load_patch_snapshot(snapshot_b)
            live_resp = client.call("plugins.name", index=index, slot=slot, location=location)
            live_name = str(live_resp.get("name") or "").strip() if isinstance(live_resp, dict) else ""
            if (isinstance(live_resp, dict) and live_resp.get("ok") is False) or not live_name:
                err = live_resp.get("error") if isinstance(live_resp, dict) else None
                raise ValueError(err or f"No plugin loaded at {location} index={index} slot={slot}")
            if sa.get("plugin") and live_name.casefold() != str(sa["plugin"]).casefold():
                raise ValueError(
                    f"Target plugin mismatch: snapshots are for {sa['plugin']!r}, "
                    f"but {location} index={index} slot={slot} hosts {live_name!r}."
                )
            plan = sound_design.plan_morph_patches(sa, sb, t=t, lock_groups=lock_groups)
            if dry_run or not plan["changes"]:
                return {**plan, "dry_run": dry_run, "action": "morph"}
            client.call("project.saveUndo", name=f"fLMCP morph {snapshot_a}->{snapshot_b} ({t:.2f})")
            applied = sound_design.apply_param_changes(client, index=index, slot=slot, location=location, changes=plan["changes"])
            return {**plan, "ok": all(r["ok"] for r in applied), "dry_run": False, "action": "morph", "applied_count": len(applied), "applied": applied}

        raise ValueError(f"Unknown action {action!r}")

    @tools.write("Index Patch Mine Library", destructive=False)
    def plugin_patch_mine_index(
        roots: Annotated[
            Optional[list[str]],
            Field(description="Optional folders to scan recursively for `.fst` presets and `.flp` projects (absolute paths). When given, ONLY these roots are scanned: include_factory/include_user are ignored, but include_flps still decides whether `.flp` files in them are read. None scans FL's default user/factory locations."),
        ] = None,
        include_factory: Annotated[
            bool,
            Field(description="If True (default) and `roots` is None, scan FL Studio's factory plugin and mixer preset folders."),
        ] = True,
        include_user: Annotated[
            bool,
            Field(description="If True (default) and `roots` is None, scan the user data folder (Documents/Image-Line/FL Studio) for saved plugin and mixer presets."),
        ] = True,
        include_flps: Annotated[
            bool,
            Field(description="If True (default), also harvest channel and mixer-chain plugin states from `.flp` projects: the user's Projects folder plus FL's templates and demo projects when `roots` is None, or `.flp` files under `roots`. False reads only `.fst` presets."),
        ] = True,
        max_files: Annotated[
            int,
            Field(description="Maximum number of files examined in this pass (>= 1, default 8000); unchanged files (same path, mtime, size) are skipped and deleted files pruned."),
        ] = 8000,
    ) -> dict[str, Any]:
        """Scan `.fst` presets and `.flp` projects offline and (re)build the local Patch Mine index of plugin states, tagged by plugin, kind and sound role.

        Runs without FL Studio. Only writes the Patch Mine index database (never touches
        presets or projects). Run once, then use `plugin_patch_mine_search` to find
        harvested patches by keyword, plugin name or role (bass, lead, pad...).
        """
        from .. import patch_mine

        return patch_mine.index_patches(
            roots,
            include_factory=include_factory,
            include_user=include_user,
            include_flps=include_flps,
            max_files=max(1, int(max_files)),
        )

    @tools.read("Search Patch Mine Library")
    def plugin_patch_mine_search(
        query: Annotated[
            str,
            Field(description="Case-insensitive keywords; every word must appear in the patch name, plugin name(s), role tags or file path (e.g. 'reese', 'supersaw'; empty lists all)."),
        ] = "",
        kind: Annotated[
            Optional[str],
            Field(description="Optional filter: 'channel' or 'mixer' patch kind, or a source kind 'fst_generator', 'flp_channel', 'fst_mixer', 'flp_mixer'. None matches all."),
        ] = None,
        plugin: Annotated[
            Optional[str],
            Field(description="Optional case-insensitive plugin name filter (e.g. 'Serum', 'Sytrus', 'Fruity Reeverb 2')."),
        ] = None,
        role: Annotated[
            Optional[str],
            Field(description="Optional single role tag filter such as 'bass', 'lead', 'pad', 'pluck', 'keys' or 'fx' (lower-case)."),
        ] = None,
        limit: Annotated[
            int,
            Field(description="Maximum number of matches to return (clamped to 1..200, default 20)."),
        ] = 20,
    ) -> dict[str, Any]:
        """Search the offline Patch Mine index built by `plugin_patch_mine_index` for harvested plugin states (presets and project-embedded patches).

        Read-only and works without FL Studio. Returns `{ok, count, results}` with metadata (not raw states); an empty
        index returns `count=0` with a hint to run `plugin_patch_mine_index` first.
        """
        from .. import patch_mine

        return patch_mine.search_patches(query, kind=kind, plugin=plugin, role=role, limit=max(1, int(limit)))
