"""Channel Rack: CRUD + step sequencer grid."""

from __future__ import annotations

from typing import Annotated, Any, Literal, Optional

from pydantic import Field

from ..bridge_client import get_client
from ._meta import ToolRegistrar


def register(tools: ToolRegistrar) -> None:
    @tools.write("Reroll Loop Starter Content", destructive=True)
    def channel_reroll_loop_starter(
        index: Annotated[int, Field(description="0-based global Channel Rack index, or -1 (default) to reroll all applicable Loop Starter channels.")] = -1,
        target: Annotated[Literal["loop", "steps", "sample"], Field(description="Reroll the Loop Starter audio loop, step pattern, or sample respectively (default loop).")] = "loop",
    ) -> dict[str, Any]:
        """Randomize a Loop Starter loop, step pattern, or sample using FL Studio's native reroll.

        Use `channel_all` to find the global channel index, or use
        `channel_set_step_sequence` for deterministic edits to a regular Channel Rack grid.
        Each reroll requires the corresponding native API in the installed FL version.
        """
        return get_client().call("channels.rerollLoopStarter", index=index, target=target)

    @tools.write("Load Instrument into Channel Rack")
    def channel_load_instrument(
        plugin: Annotated[
            str,
            Field(description="Instrument name from FL's Plugin database (discover via `plugin_search(kind='generator')`, e.g. 'FLEX', '3x Osc', 'BooBass', or a scanned VST), or an absolute path to an instrument `.fst`."),
        ],
        preset: Annotated[
            str | None,
            Field(description="Optional factory or user `.fst` preset name (discover via `plugin_search_presets(kind='generator')`) or full `.fst` path to load instead of the plugin's default sound."),
        ] = None,
        name: Annotated[
            str | None,
            Field(min_length=1, max_length=128, description="Optional name for the new channel; omit/None to keep the one FL gives it."),
        ] = None,
        mixer_track: Annotated[
            int | None,
            Field(ge=0, description="Optional Mixer track to route the new channel to (0 = Master, 1..N = insert tracks); omit/None to leave it on Master."),
        ] = None,
    ) -> dict[str, Any]:
        """Load an instrument plugin or preset as a new Channel Rack channel of the open project (Windows only).

        Use to add a sound that isn't in the project yet, then write notes for the returned
        `index` with `piano_roll_add_notes` or `channel_set_step_sequence`; use
        `mixer_load_effect` for effects. FL needs 1-10 s to load it and opens the plugin
        window. On macOS, on an open FL dialog, or while recording it returns `ok=False`
        with a `hint`. If it reports `load_not_confirmed`, check `channel_all` before
        retrying, because the channel can still appear. Returns the new 0-based global
        `index` and `undo_steps`: how many `project_undo` calls remove it again.
        """
        from .. import fl_handoff
        from ..plugin_database import instrument_file
        from .mixer._helpers import _guard_preset_arg_if_path_like, _guard_resolved_preset_path

        if not fl_handoff.is_supported():
            return {
                "ok": False,
                "error": "unsupported_platform",
                "hint": "Loading an instrument into the open project only works on Windows. Ask the user to add "
                        "it in FL Studio (Add > More plugins), or build a new project with `flp_transaction`.",
            }
        plugin = _guard_preset_arg_if_path_like(plugin, purpose="instrument plugin") or ""
        preset = _guard_preset_arg_if_path_like(preset, purpose="instrument preset")
        found = instrument_file(plugin, preset)
        _guard_resolved_preset_path(found.path, purpose="instrument preset")
        client = get_client()
        if mixer_track is not None:
            client.call("mixer.trackInfo", track=mixer_track)  # raises for a track that doesn't exist

        try:
            result = fl_handoff.load_instrument(found.path, client)
        except fl_handoff.HandoffError as exc:
            return exc.as_dict()
        index = result["index"]
        result["plugin"] = found.plugin
        if preset:
            result["preset"] = found.name
        # The instrument is in the project now, so a failure below is a warning, not a failed call.
        warnings: list[str] = []
        undo_steps = 1

        def adjust(action: str, **params: Any) -> bool:
            try:
                reply = client.call(action, index=index, **params)
            except Exception as exc:  # noqa: BLE001 - reported to the caller as a warning
                warnings.append(f"{action} failed: {exc}")
                return False
            if isinstance(reply, dict) and reply.get("ok") is False:
                warnings.append(f"{action} failed: {reply.get('error') or 'ok=False'}")
                return False
            return True

        current_track = result.get("mixer_track", 0)
        result["mixer_track"] = current_track
        blocked = bool(result.get("still_loading") or result.get("open_dialogs"))
        if blocked:
            skipped: list[str] = []
            if name is not None:
                skipped.append(f"renaming to {name!r}")
            if mixer_track is not None:
                skipped.append(f"routing to mixer track {mixer_track}")
            if skipped:
                warnings.append(
                    f"Skipped {' and '.join(skipped)} because FL Studio was not ready for follow-up edits."
                )
        else:
            if name and name != result["name"] and adjust("channels.setName", name=name):
                result["name"] = name
                undo_steps += 1
            if mixer_track is not None and mixer_track != current_track and adjust(
                "channels.routeToMixer", mixer_track=mixer_track
            ):
                result["mixer_track"] = mixer_track
                undo_steps += 1
            adjust("channels.select")
        if result.get("still_loading"):
            warnings.append("FL Studio was still loading the plugin, so the channel's name can still change. "
                            "Check channel_all.")
        if result.get("open_dialogs"):
            warnings.append(f"FL Studio is showing a dialog: {', '.join(result['open_dialogs'])}. "
                            "It blocks further edits until the user answers it.")
        result["undo_steps"] = undo_steps
        if warnings:
            result["warnings"] = warnings
        return result

    @tools.read("Count Channels")
    def channel_count(
        global_count: Annotated[
            bool,
            Field(description="If True (default), count channels across all Channel Rack filter groups; if False, count only the active filter group."),
        ] = True,
    ) -> dict[str, Any]:
        """Count the number of channels in FL Studio's Channel Rack.

        Use `global_count=True` (default) to match the 0-based global indices expected by
        every `channel_*` tool; use `channel_all` when you also need names, volumes, and
        mixer routing. Read-only.
        """
        return get_client().call("channels.count", global_count=global_count)

    @tools.read("Get Channel Details")
    def channel_info(
        index: Annotated[
            int,
            Field(description="0-based global Channel Rack index (discover valid indices with `channel_all`)."),
        ],
    ) -> dict[str, Any]:
        """Read volume, pan, pitch, mute/solo state, color, and mixer routing for one Channel Rack channel.

        Use to inspect a single channel by 0-based global index; use `channel_all` or
        `project_snapshot` to fetch all channels at once, or `mixer_track_info` to inspect
        the destination mixer insert. Raises a tool error if `index` is out of range.
        """
        return get_client().call("channels.info", index=index)

    @tools.read("List Channels")
    def channel_all() -> dict[str, Any]:
        """List every Channel Rack channel with its 0-based global index, name, controls, and mixer insert.

        Use this or `project_snapshot` first to map instrument names (e.g. '808 Kick') to
        0-based channel indices before editing steps, notes, or routing. Read-only.
        """
        return get_client().call("channels.all")

    @tools.read("Get Channel Rack Swing")
    def channel_get_swing() -> dict[str, Any]:
        """Read FL Studio's global Channel Rack swing amount from 0.0 (straight) to 1.0 (maximum).

        Applies rack-wide to step-sequenced patterns; pair with `channel_set_swing` to
        adjust it. Requires FL Studio 2026+ (returns `ok=False` on FL 2024/2025).
        """
        return get_client().call("channels.getSwing")

    @tools.write("Set Channel Rack Swing", idempotent=True)
    def channel_set_swing(
        amount: Annotated[
            float,
            Field(description="Global Channel Rack swing amount from 0.0 (straight) to 1.0 (maximum swing); clamped if out of range."),
        ],
    ) -> dict[str, Any]:
        """Set FL Studio's global Channel Rack swing knob affecting all step-sequenced channels (FL Studio 2026+).

        Use for groove-wide swing across step-sequencer rhythms; use `piano_roll_humanize`
        for subtle timing variation on individual piano-roll instruments. Values outside
        0.0..1.0 are clamped; returns `ok=False` on FL 2024/2025.
        """
        return get_client().call("channels.setSwing", amount=amount)

    @tools.read("Get Selected Channel")
    def channel_selected() -> dict[str, Any]:
        """Return the 0-based global index and name of the currently selected Channel Rack channel.

        Returns null values if no channel is selected. Use `channel_select` to focus a
        specific channel or `channel_all` to inspect all channels in the rack. Read-only.
        """
        return get_client().call("channels.selected")

    @tools.write("Select Channel", idempotent=True)
    def channel_select(
        index: Annotated[
            int,
            Field(description="0-based global Channel Rack index to select."),
        ],
        exclusive: Annotated[
            bool,
            Field(description="If True (default), deselect all other channels first; if False, add this channel to the multi-selection."),
        ] = True,
    ) -> dict[str, Any]:
        """Select a Channel Rack channel by 0-based global index for editing or live MIDI input.

        Use `exclusive=True` for single-channel focus or `exclusive=False` to build a
        multi-selection; use `ui_scroll_to_channel` to scroll without changing selection or
        `ui_open_piano_roll_for_channel` to open its Piano Roll. Raises if `index` is invalid.
        """
        return get_client().call("channels.select", index=index, exclusive=exclusive)

    @tools.write("Set Channel Volume", idempotent=True)
    def channel_set_volume(
        index: Annotated[
            int,
            Field(description="0-based global Channel Rack index."),
        ],
        volume: Annotated[
            float,
            Field(description="Normalized Channel Rack volume knob from 0.0 (silent) to 1.0 (max); FL's default unity gain is ~0.78."),
        ],
    ) -> dict[str, Any]:
        """Set a Channel Rack channel's pre-mixer volume knob (0.0 to 1.0, where ~0.78 is default unity).

        Use for pre-FX gain trimming at the instrument source; prefer `mixer_set_volume_db`
        for calibrated mixing in decibels on the destination Mixer track. Values are clamped
        to 0.0..1.0 and undoable via `project_undo`; raises if `index` is invalid.
        """
        return get_client().call("channels.setVolume", index=index, volume=volume)

    @tools.write("Set Channel Pan", idempotent=True)
    def channel_set_pan(
        index: Annotated[
            int,
            Field(description="0-based global Channel Rack index."),
        ],
        pan: Annotated[
            float,
            Field(description="Stereo pan position from -1.0 (hard left) through 0.0 (center) to +1.0 (hard right); clamped."),
        ],
    ) -> dict[str, Any]:
        """Set a Channel Rack channel's stereo pan knob from -1.0 (left) to +1.0 (right).

        Use to pan an instrument before mixer effects; use `mixer_set_pan` to pan the
        channel's destination Mixer track instead. Values outside -1.0..1.0 are clamped;
        undoable via `project_undo`, raises on out-of-range `index`.
        """
        return get_client().call("channels.setPan", index=index, pan=pan)

    @tools.write("Set Channel Pitch", idempotent=True)
    def channel_set_pitch(
        index: Annotated[
            int,
            Field(description="0-based global Channel Rack index."),
        ],
        semitones: Annotated[
            float,
            Field(description="Pitch offset in semitones (positive = up, negative = down; clamped to the channel's configured pitch range, typically ±2 or ±12)."),
        ],
    ) -> dict[str, Any]:
        """Set a Channel Rack channel's live pitch knob offset in semitones.

        Adjusts the channel's pitch-bend offset via FL's cents mode; use `piano_roll_transpose`
        to permanently shift note pitches in the Piano Roll instead. Clamped to the
        channel's configured pitch range; raises on invalid `index`.
        """
        return get_client().call("channels.setPitch", index=index, semitones=semitones)

    @tools.write("Mute or Unmute Channel")
    def channel_mute(
        index: Annotated[
            int,
            Field(description="0-based global Channel Rack index (resolve via `channel_all`)."),
        ],
        muted: Annotated[
            Optional[bool],
            Field(description="True to mute, False to unmute, or None/omit to toggle the current mute state."),
        ] = None,
    ) -> dict[str, Any]:
        """Mute, unmute, or toggle an individual Channel Rack instrument by 0-based global index.

        Pass `muted=True/False` for deterministic state or omit (`None`) to toggle. Use
        `mixer_mute` to mute a Mixer insert track, `playlist_mute_track` to mute a Playlist
        lane, or `channel_solo` to isolate one channel. Raises a tool error if `index` is invalid.
        """
        return get_client().call("channels.mute", index=index, muted=muted)

    @tools.write("Solo or Unsolo Channel")
    def channel_solo(
        index: Annotated[
            int,
            Field(description="0-based global Channel Rack index (resolve via `channel_all`)."),
        ],
        solo: Annotated[
            Optional[bool],
            Field(description="True to solo this channel (muting others), False to unsolo, or None/omit to toggle solo state."),
        ] = None,
    ) -> dict[str, Any]:
        """Solo, unsolo, or toggle solo on a Channel Rack instrument by 0-based global index.

        Soloing mutes all other Channel Rack instruments until unsoloed. Use `channel_mute`
        to silence only one channel, `mixer_solo` to solo a Mixer insert track, or
        `playlist_solo_track` to solo a Playlist lane. Raises if `index` is out of range.
        """
        return get_client().call("channels.solo", index=index, solo=solo)

    @tools.write("Rename Channel", idempotent=True)
    def channel_set_name(
        index: Annotated[
            int,
            Field(description="0-based global Channel Rack index to rename."),
        ],
        name: Annotated[
            str,
            Field(description="New display name for the channel (e.g. 'Sub Bass', 'Lead Synth')."),
        ],
    ) -> dict[str, Any]:
        """Rename a Channel Rack instrument by its 0-based global index.

        Use `mixer_set_name` to rename a Mixer track, `pattern_rename` to rename a Pattern,
        or `playlist_set_track_name` to rename a Playlist lane. Raises a tool error if
        `index` is out of range.
        """
        return get_client().call("channels.setName", index=index, name=name)

    @tools.write("Set Channel Color", idempotent=True)
    def channel_set_color(
        index: Annotated[
            int,
            Field(description="0-based global Channel Rack index whose color will change."),
        ],
        color: Annotated[
            str,
            Field(description="Color string as '#RRGGBB' hex (e.g. '#FF595E') or 'rgb(r,g,b)'."),
        ],
    ) -> dict[str, Any]:
        """Set the display color of a Channel Rack instrument by its 0-based global index.

        Use `mixer_set_color`, `pattern_set_color`, or `playlist_set_track_color` to color
        tracks or patterns on other FL surfaces. Raises a tool error on invalid `index` or
        malformed color string.
        """
        return get_client().call("channels.setColor", index=index, color=color)

    @tools.write("Route Channel to Mixer", idempotent=True)
    def channel_route_to_mixer(
        index: Annotated[
            int,
            Field(description="0-based global Channel Rack index to route."),
        ],
        mixer_track: Annotated[
            int,
            Field(description="Destination Mixer track index (0 = Master, 1..N = insert tracks; verify max track via `mixer_count`)."),
        ],
    ) -> dict[str, Any]:
        """Assign a Channel Rack instrument's audio output to a target Mixer track index.

        Prefer this tool when routing a known 0-based channel directly to a Mixer insert;
        use `mixer_link_to_channel` to link via FL's Mixer linking action, or `mixer_route`
        to create Mixer-to-Mixer bus sends. Out-of-range `mixer_track` raises a tool error
        (validated before calling FL, which otherwise clamps silently).
        """
        return get_client().call("channels.routeToMixer", index=index, mixer_track=mixer_track)

    @tools.write("Audition Channel Note")
    def channel_trigger_note(
        index: Annotated[
            int,
            Field(description="0-based global Channel Rack index to audition."),
        ],
        note: Annotated[
            int,
            Field(description="MIDI note number 0..127 (60 = C4 / FL C5 depending on octave label)."),
        ],
        velocity: Annotated[
            int,
            Field(description="MIDI note velocity 0..127 (default 100; pass 0 to send note-off for a held note)."),
        ] = 100,
        duration_ms: Annotated[
            int,
            Field(description="Hold duration in milliseconds before sending automatic note-off (0..5000). Pass 0 to send only the immediate note event."),
        ] = 0,
    ) -> dict[str, Any]:
        """Trigger a live preview note on a 0-based Channel Rack instrument without editing patterns.

        Use to audition a sound or test a pitch; use `piano_roll_add_notes` to write
        permanent notes into a pattern. When `duration_ms > 0` and `velocity > 0`, the MCP
        server waits up to 5000 ms and guarantees a follow-up note-off even on interruption.
        """
        import time
        client = get_client()
        duration = min(5000, max(0, duration_ms))
        result = client.call("channels.triggerNote", index=index, note=note, velocity=velocity)
        if duration and velocity:
            try:
                time.sleep(duration / 1000)
            finally:
                client.call("channels.triggerNote", index=index, note=note, velocity=0)
            result["duration_ms"] = duration
            result["note_off_sent"] = True
        return result

    @tools.read("Read Step Parameters")
    def channel_get_step_params(
        index: Annotated[
            int,
            Field(description="0-based global Channel Rack index."),
        ],
        step: Annotated[
            int,
            Field(description="0-based 16th-note step index within the currently selected pattern (0..511)."),
        ],
    ) -> dict[str, Any]:
        """Read Graph Editor per-step parameters (velocity, pitch, pan, shift, repeat) for one step.

        Inspects a single 0-based step in the currently selected pattern; select the desired
        pattern with `pattern_select` first if needed. Pair with `channel_set_step_param` to
        edit values, or use `channel_get_step_sequence` to read only on/off hits. Read-only.
        """
        return get_client().call("channels.getStepParams", index=index, step=step)

    @tools.write("Set Step Parameter", destructive=True, idempotent=True)
    def channel_set_step_param(
        index: Annotated[
            int,
            Field(description="0-based global Channel Rack index."),
        ],
        step: Annotated[
            int,
            Field(description="0-based 16th-note step index in the currently selected pattern."),
        ],
        param: Annotated[
            Literal["pitch", "velocity", "release", "pan", "mod_x", "mod_y", "fine_pitch", "shift", "repeat"],
            Field(description="Graph Editor parameter name: 'pitch', 'velocity', 'release', 'pan', 'mod_x', 'mod_y' (0..127), 'fine_pitch' (0..240), 'shift' (ticks up to PPQ/4), or 'repeat' (FL repeat code 0..14)."),
        ],
        value: Annotated[
            int,
            Field(description="Integer value for `param` (0..127 for velocity/pitch/pan/mod; 0..240 for fine_pitch; 0..PPQ/4 for shift; 0..14 for repeat rolls)."),
        ],
    ) -> dict[str, Any]:
        """Set a Graph Editor parameter (velocity, pitch, pan, shift, or hi-hat repeat) on one sequencer step.

        Operates on the currently selected pattern; use `channel_set_grid_bit` or
        `channel_set_step_sequence` to turn steps on first, and `channel_get_step_params` to
        read back. Raises a tool error on unsupported `param`, out-of-range `index`, or invalid `value`.
        """
        return get_client().call("channels.setStepParam", index=index, step=step, param=param, value=value)

    @tools.write("Fill Sequencer Steps", destructive=True, idempotent=True)
    def channel_fill_steps(
        index: Annotated[
            int,
            Field(description="0-based global Channel Rack index."),
        ],
        interval: Annotated[
            int,
            Field(description="Step interval between hits (1..512): e.g. 2 = every 8th note, 4 = four-on-the-floor quarter notes."),
        ],
    ) -> dict[str, Any]:
        """Replace a channel's step sequence in the current pattern with evenly spaced hits every N steps.

        Starts at step 0 and overwrites existing hits on that channel in the selected pattern
        (e.g. `interval=4` for a 4-on-the-floor kick, `interval=2` for 8th-note hats). Use
        `channel_set_step_sequence` for custom rhythms or `gen_emit_drum_pattern_step_seq`
        for multi-channel genre grooves.
        """
        return get_client().call("channels.fillEachNSteps", index=index, interval=interval)

    @tools.read("Read Sequencer Step")
    def channel_get_grid_bit(
        index: Annotated[
            int,
            Field(description="0-based global Channel Rack index."),
        ],
        position: Annotated[
            int,
            Field(description="0-based 16th-note step position within the currently selected pattern."),
        ],
    ) -> dict[str, Any]:
        """Check whether a single 0-based step-sequencer slot is active on a channel in the current pattern.

        Use for a single-step lookup; prefer `channel_get_step_sequence` to read the whole
        pattern's step array in one call, or `channel_get_step_params` for velocity/repeat
        values. Read-only.
        """
        return get_client().call("channels.getGridBit", index=index, position=position)

    @tools.write("Set Sequencer Step", destructive=True, idempotent=True)
    def channel_set_grid_bit(
        index: Annotated[
            int,
            Field(description="0-based global Channel Rack index."),
        ],
        position: Annotated[
            int,
            Field(description="0-based 16th-note step position in the currently selected pattern."),
        ],
        value: Annotated[
            bool,
            Field(description="True to activate the step hit, False to clear it."),
        ],
    ) -> dict[str, Any]:
        """Enable or clear a single 0-based step-sequencer hit on a channel in the active pattern.

        Use for surgical single-step tweaks; prefer `channel_set_step_sequence` to write an
        entire rhythm in one call or `channel_fill_steps` for regular intervals. Raises a
        tool error if `index` or `position` is out of range.
        """
        return get_client().call("channels.setGridBit", index=index, position=position, value=value)

    @tools.read("Read Step Sequence")
    def channel_get_step_sequence(
        index: Annotated[
            int,
            Field(description="0-based global Channel Rack index."),
        ],
        pattern: Annotated[
            int | None,
            Field(description="Optional 1-based pattern index to inspect; omit/None to read the currently selected pattern."),
        ] = None,
    ) -> dict[str, Any]:
        """Read the full 0/1 step-sequencer array, step length, and 1-based pattern index for a channel.

        Use to inspect or verify drum patterns written via `channel_set_step_sequence` or
        `gen_emit_drum_pattern_step_seq`; use `piano_roll_read` instead if the channel holds
        Piano Roll notes rather than step-sequencer hits. Read-only.
        """
        return get_client().call("channels.getStepSequence", index=index, pattern=pattern)

    @tools.write("Overwrite Step Sequence", destructive=True, idempotent=True)
    def channel_set_step_sequence(
        index: Annotated[
            int,
            Field(description="0-based global Channel Rack index."),
        ],
        steps: Annotated[
            list[int],
            Field(description="Ordered list of 0 (off) and 1 (on) step flags starting from step 0 (e.g. 16 values for one 4/4 bar)."),
        ],
        pattern: Annotated[
            int | None,
            Field(description="Optional 1-based pattern index to switch to before writing; omit/None to write into the currently selected pattern."),
        ] = None,
    ) -> dict[str, Any]:
        """Overwrite a channel's step-sequencer grid from step 0 using a list of 0/1 values.

        Overwrites steps `0..len(steps)-1` while leaving any later steps intact—call
        `channel_clear_step_sequence` first if shortening an existing pattern. Use
        `gen_emit_drum_pattern_step_seq` for preset multi-channel drum grooves, or
        `piano_roll_add_notes` for pitched melodies and chords.
        """
        return get_client().call("channels.setStepSequence", index=index, steps=steps, pattern=pattern)

    @tools.write("Clear Step Sequence", destructive=True, idempotent=True)
    def channel_clear_step_sequence(
        index: Annotated[
            int,
            Field(description="0-based global Channel Rack index."),
        ],
        pattern: Annotated[
            int | None,
            Field(description="Optional 1-based pattern index to clear; omit/None to clear in the currently selected pattern."),
        ] = None,
    ) -> dict[str, Any]:
        """Clear every step-sequencer hit on one channel in the active or specified pattern.

        Use before replacing a rhythm with a shorter sequence; use `piano_roll_clear` to
        remove Piano Roll notes on a channel, or `pattern_clear` to wipe all channels in a
        pattern. Undoable via `project_undo`; raises if `index` or `pattern` is invalid.
        """
        return get_client().call("channels.clearStepSequence", index=index, pattern=pattern)

    @tools.write("Quantize Channel Note Starts", destructive=True, idempotent=True)
    def channel_quick_quantize(
        index: Annotated[
            int,
            Field(description="0-based global Channel Rack index whose current-pattern notes will be quantized."),
        ],
    ) -> dict[str, Any]:
        """Select a channel and snap its current-pattern note start times using FL Studio's Quick Quantize.

        Use for instant native grid alignment without opening the Piano Roll; use
        `piano_roll_quantize` when you need a specific grid subdivision (e.g. 1/16, 1/8T)
        or partial quantization strength. Undoable with `project_undo`.
        """
        return get_client().call("channels.quickQuantize", index=index)
