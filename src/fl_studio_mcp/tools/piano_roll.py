"""Piano roll tools — file-based bridge (NO MIDI required).

Pipeline:
  1. MCP tool stages one or more actions into `fLMCP_request.json` in FL's
     Piano roll scripts folder.
  2. On Windows the server runs the pyscript from the open piano roll's Tools
     menu with posted window messages (`fl_windows.run_piano_roll_script`),
     falling back to Ctrl+Alt+Y ("Run last script again").
  3. FL fires `ComposeWithLLM.pyscript` which drains the request queue via
     `flpianoroll` and writes `fLMCP_state.json`.
  4. MCP tool reads state file and returns it.

This works in FL Studio's piano-roll sub-interpreter context (where daemon
threads are prohibited) because the pyscript finishes quickly and doesn't
try to spawn any threads.

Requirements on user side:
  * `ComposeWithLLM.pyscript` must be installed (`flmcp install` does it).
  * A piano roll must be open. Tools given a `channel` open that channel's
    piano roll through the controller bridge first.
  * macOS can repeat the last script in frontmost FL with Accessibility permission.
"""

from __future__ import annotations

import math
from typing import Annotated, Any, Literal

from pydantic import BaseModel, ConfigDict, Field

from .. import midi_io, path_guard
from ..bridge_client import get_client
from ..file_bridge import stage_and_run
from ..protocol import RPCError
from ._meta import ToolRegistrar

_PRChannelDesc = (
    "Optional 0-based global Channel Rack index. An explicit channel or pattern must open "
    "successfully before the tool proceeds. Omit both to use the open Piano Roll."
)
_PRPatternDesc = (
    "Optional 1-based pattern index to select before opening the Piano Roll. "
    "When only pattern is supplied, use the selected Channel Rack channel."
)


class NoteFields(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)
    velocity: float | None = Field(default=None, description="Normalized note velocity from 0.0 to 1.0 (default ~0.8).")
    pan: float | None = Field(default=None, description="Per-note pan from 0.0 (left) through 0.5 (center) to 1.0 (right).")
    slide: bool | None = Field(default=None, description="Enable FL Studio native pitch-slide note flag.")
    porta: bool | None = Field(default=None, description="Enable FL Studio native portamento note flag.")
    color: int | None = Field(default=None, description="FL Studio Piano Roll note color / MIDI channel group 0..15.")
    fcut: float | None = Field(default=None, description="Per-note filter cutoff modifier (0.0..1.0, 0.5 = neutral).")
    fres: float | None = Field(default=None, description="Per-note filter resonance modifier (0.0..1.0, 0.5 = neutral).")
    pitchofs: int | None = Field(default=None, description="Fine pitch offset in tenths of a semitone (-120..+120).")
    release: float | None = Field(default=None, description="Per-note release velocity (0.0..1.0).")
    muted: bool | None = Field(default=None, description="Mute flag for the note (True = muted in Piano Roll).")


class NoteUpdates(NoteFields):
    velocity_delta: float | None = Field(default=None, description="Relative change added to each matching note's normalized velocity (applied after `velocity` if both are set).")
    duration_bars: float | None = Field(default=None, description="Replacement note duration in project bars (> 0).")
    time_delta_bars: float | None = Field(default=None, description="Relative timing shift in project bars (positive = later, negative = earlier).")
    transpose: int | None = Field(default=None, description="Relative pitch shift in semitones (positive = up, negative = down).")


class NoteMatch(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)
    midi: int = Field(description="Exact MIDI pitch number (0..127) to match.")
    time_bars: float = Field(description="0-based note start time in project bars (matched within a small tolerance).")


class NoteFilter(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)
    midi: int | None = Field(default=None, description="Match only notes with this exact MIDI pitch (0..127).")
    midi_min: int | None = Field(default=None, description="Match notes with MIDI pitch >= `midi_min` (0..127).")
    midi_max: int | None = Field(default=None, description="Match notes with MIDI pitch <= `midi_max` (0..127).")
    start_bars: float | None = Field(default=None, description="Inclusive start of bar range filter (0-based project bars).")
    end_bars: float | None = Field(default=None, description="Exclusive end of bar range filter (0-based project bars).")
    color: int | None = Field(default=None, description="Match only notes in this FL color group (0..15).")
    matches: list[NoteMatch] | None = Field(default=None, description="Explicit list of `{midi, time_bars}` targets to match.")


def register(tools: ToolRegistrar) -> None:
    @tools.read("Check Piano Roll Bridge")
    def piano_roll_status() -> dict[str, Any]:
        """Check whether the `ComposeWithLLM.pyscript` Piano Roll bridge is installed and inspect its last state.

        Use to diagnose Piano Roll script setup or check the last execution output without
        triggering FL Studio; use `fl_ping` to check both the MIDI bridge and Piano Roll
        script together. Read-only and runs locally.
        """
        from ..file_bridge import PR_DIR, STATE_FILE, is_installed, read_state
        return {
            "installed": is_installed(),
            "pyscript_dir": str(PR_DIR),
            "last_state_file": str(STATE_FILE),
            "last_state": read_state(),
        }

    @tools.write("Add Piano Roll Notes", destructive=True)
    def piano_roll_add_notes(
        notes: Annotated[
            list[dict],
            Field(description="List of note objects: required `midi` (0..127), `time_bars` (0-based project bars, default 0), `duration_bars` (default 1.0), plus optional `velocity` (0..1), `pan`, `release`, `fcut`, `fres`, `pitchofs` (-120..120), `color` (0..15), `slide`, `porta`, `muted`."),
        ],
        clear_first: Annotated[
            bool,
            Field(description="If True, erase all existing notes in the target Piano Roll before writing; False (default) appends."),
        ] = False,
        channel: Annotated[int | None, Field(description=_PRChannelDesc)] = None,
        pattern: Annotated[int | None, Field(description=_PRPatternDesc)] = None,
    ) -> dict[str, Any]:
        """Write an explicit list of custom MIDI notes directly into a channel's FL Studio Piano Roll.

        Use for bespoke melodies, custom chord voicings, or exact note arrays; prefer
        `piano_roll_add_chord` for a single chord, `gen_emit_*` for musical generators,
        `voice_to_piano_roll` / `voice_notes_to_piano_roll` for hummed melodies, or
        `audio_melody_to_piano_roll` for audio-file transcription. Pass `channel` (and
        `pattern`) so FL opens the target Piano Roll automatically; verify afterward with
        `piano_roll_read` and undo with `project_undo`.
        """
        actions: list[dict] = []
        if clear_first:
            actions.append({"action": "clear"})
        pyscript_notes = []
        for n in notes:
            pyscript_notes.append({
                "midi": int(n["midi"]),
                "time_bars": float(n.get("time_bars", n.get("time", 0))),
                "duration_bars": float(n.get("duration_bars", n.get("duration", 1.0))),
                **NoteFields(**{k: n[k] for k in NoteFields.model_fields if k in n}).model_dump(exclude_none=True),
            })
        actions.append({"action": "add_notes", "notes": pyscript_notes})
        return stage_and_run(actions, channel=channel, pattern=pattern)

    @tools.write("Add Piano Roll Chord")
    def piano_roll_add_chord(
        midi_notes: Annotated[
            list[int],
            Field(description="List of simultaneous MIDI note pitches 0..127 forming the chord (e.g. [60, 64, 67] for C major; preview voicings with `gen_chord_notes`)."),
        ],
        time_bars: Annotated[
            float,
            Field(description="0-based chord start position in project bars (e.g. 0.0 = bar 1 beat 1, 1.0 = bar 2 beat 1)."),
        ] = 0.0,
        duration_bars: Annotated[
            float,
            Field(description="Shared chord duration in project bars (default 1.0 = one full bar)."),
        ] = 1.0,
        velocity: Annotated[
            float,
            Field(description="Shared normalized note velocity from 0.0 to 1.0 (default 0.8)."),
        ] = 0.8,
        channel: Annotated[int | None, Field(description=_PRChannelDesc)] = None,
        pattern: Annotated[int | None, Field(description=_PRPatternDesc)] = None,
        attributes: Annotated[
            NoteFields | None,
            Field(description="Optional extra FL Studio native note properties (`pan`, `color`, `slide`, `porta`, `fcut`, `fres`, `pitchofs`, `release`, `muted`) applied to all notes in the chord."),
        ] = None,
    ) -> dict[str, Any]:
        """Append one simultaneous chord of MIDI pitches to a channel's Piano Roll at `time_bars`.

        Use to insert a single custom voicing; use `gen_emit_chord_progression` for a full
        multi-bar progression or `piano_roll_add_notes` to write multiple chords in one call.
        Appends without clearing existing notes; undoable via `project_undo`.
        """
        return stage_and_run([{
            "action": "add_chord",
            "time_bars": time_bars,
            "duration_bars": duration_bars,
            "velocity": velocity,
            **(attributes.model_dump(exclude_none=True) if attributes else {}),
            "notes": [{"midi": int(m)} for m in midi_notes],
        }], channel=channel, pattern=pattern)

    @tools.write("Add Piano Roll Arpeggio")
    def piano_roll_add_arpeggio(
        midi_notes: Annotated[
            list[int],
            Field(description="Ordered list of MIDI note pitches (0..127) to step through sequentially."),
        ],
        time_bars: Annotated[
            float,
            Field(description="0-based start offset in project bars (default 0.0)."),
        ] = 0.0,
        step_bars: Annotated[
            float,
            Field(description="Time spacing between consecutive arpeggio notes in project bars (e.g. 0.0625 = 16th notes in 4/4, 0.25 = quarter notes)."),
        ] = 0.25,
        note_duration_bars: Annotated[
            float,
            Field(description="Duration of each individual arpeggio note in project bars (default 0.25)."),
        ] = 0.25,
        velocity: Annotated[
            float,
            Field(description="Normalized velocity from 0.0 to 1.0 for every generated note (default 0.8)."),
        ] = 0.8,
        direction: Annotated[
            Literal["up", "down", "updown", "random"],
            Field(description="Arpeggio traversal order: 'up' (as given), 'down' (reversed), 'updown' (bounce without repeating peaks), or 'random'."),
        ] = "up",
        repeats: Annotated[
            int,
            Field(description="Number of cycles to repeat the arpeggio sequence (>= 1, default 1)."),
        ] = 1,
        channel: Annotated[int | None, Field(description=_PRChannelDesc)] = None,
        pattern: Annotated[int | None, Field(description=_PRPatternDesc)] = None,
    ) -> dict[str, Any]:
        """Append a sequenced arpeggio built from explicit MIDI pitches directly into a Piano Roll.

        Use when you already have exact MIDI pitches; prefer `gen_emit_arpeggio` to generate
        an arpeggio automatically across a named key, scale, and chord progression. Appends
        without clearing existing notes; verify with `piano_roll_read`.
        """
        import random
        seq = list(midi_notes)
        if direction == "down":
            seq.reverse()
        elif direction == "updown":
            seq = seq + seq[-2:0:-1]
        elif direction == "random":
            random.shuffle(seq)

        pyscript_notes = []
        total = len(seq) * max(1, int(repeats))
        for i in range(total):
            pyscript_notes.append({
                "midi": int(seq[i % len(seq)]),
                "time_bars": time_bars + i * step_bars,
                "duration_bars": note_duration_bars,
                "velocity": velocity,
            })
        return stage_and_run([{"action": "add_notes", "notes": pyscript_notes}],
                             channel=channel, pattern=pattern)

    @tools.write("Edit Matching Piano Roll Notes", destructive=True)
    def piano_roll_edit_notes(
        updates: Annotated[
            NoteUpdates,
            Field(description="Mutations to apply to each matching note (at least one field required: `velocity`, `velocity_delta`, `duration_bars`, `time_delta_bars`, `transpose`, `pan`, `slide`, `porta`, `color`, `fcut`, `fres`, `pitchofs`, `release`, `muted`)."),
        ],
        filters: Annotated[
            NoteFilter | None,
            Field(description="Optional filter selecting which notes to modify (`midi`, `midi_min`/`midi_max`, `start_bars`/`end_bars`, `color`, `matches`); omit/None to update every note in the Piano Roll."),
        ] = None,
        channel: Annotated[int | None, Field(description=_PRChannelDesc)] = None,
        pattern: Annotated[int | None, Field(description=_PRPatternDesc)] = None,
    ) -> dict[str, Any]:
        """Modify velocity, timing, duration, pitch, or native FL attributes on filtered Piano Roll notes in place.

        Preserves all untouched FL Studio note fields and requires an explicit target
        (`channel` or open Piano Roll); use `piano_roll_transpose` to shift all notes by
        semitones quickly, `piano_roll_quantize` for grid snapping, or
        `piano_roll_delete_notes` to remove notes. Raises if `updates` has no fields set.
        """
        changes = updates.model_dump(exclude_none=True)
        if not changes:
            raise ValueError("At least one note update is required")
        return stage_and_run([{"action": "edit_notes", "updates": changes,
                               "filters": filters.model_dump(exclude_none=True) if filters else {}}],
                             channel=channel, pattern=pattern, require_target=True)

    @tools.write("Delete Matching Piano Roll Notes", destructive=True, idempotent=True)
    def piano_roll_delete_notes(
        notes: Annotated[
            list[dict],
            Field(description="List of `{midi: int, time_bars: float}` descriptors identifying notes to delete (matches notes within 1/16 quarter note of `time_bars`)."),
        ],
        channel: Annotated[int | None, Field(description=_PRChannelDesc)] = None,
        pattern: Annotated[int | None, Field(description=_PRPatternDesc)] = None,
    ) -> dict[str, Any]:
        """Remove specific notes matching `{midi, time_bars}` from a channel's Piano Roll.

        Read exact pitches and `time_bars` with `piano_roll_read` first to target the right
        notes; use `piano_roll_clear` to erase every note in the channel's Piano Roll at
        once. Undoable via `project_undo`.
        """
        converted = [{"midi": int(n["midi"]),
                      "time_bars": float(n["time_bars"])}
                     for n in notes]
        return stage_and_run([{"action": "delete_notes", "notes": converted}],
                             channel=channel, pattern=pattern)

    @tools.write("Clear Piano Roll", destructive=True, idempotent=True)
    def piano_roll_clear(
        channel: Annotated[int | None, Field(description=_PRChannelDesc)] = None,
        pattern: Annotated[int | None, Field(description=_PRPatternDesc)] = None,
    ) -> dict[str, Any]:
        """Delete every note from a single channel's Piano Roll in the active or specified pattern.

        Always pass `channel` (and `pattern`) to avoid wiping the wrong instrument. Use
        `piano_roll_delete_notes` to remove individual notes, `channel_clear_step_sequence`
        for step-sequencer grids, or `pattern_clear` to wipe every channel in a pattern.
        Undoable via `project_undo`.
        """
        return stage_and_run([{"action": "clear"}], channel=channel, pattern=pattern)

    @tools.read("Read Piano Roll Notes")
    def piano_roll_read(
        channel: Annotated[int | None, Field(description=_PRChannelDesc)] = None,
        pattern: Annotated[int | None, Field(description=_PRPatternDesc)] = None,
    ) -> dict[str, Any]:
        """Read all notes currently in a channel's Piano Roll with pitches, bar/quarter timing, duration, and velocity.

        Call before appending or editing notes (to avoid collisions) and after any write to
        verify results; use `channel_get_step_sequence` instead for Channel Rack step
        sequencer grids. Runs `ComposeWithLLM.pyscript` in read-only export mode (5 s wait);
        if `ok=False`, inspect the returned `note` (on macOS without Accessibility
        permission, trigger Tools > Scripts > ComposeWithLLM once in FL).
        """
        return stage_and_run([{"action": "export_only"}], wait_sec=5.0,
                             channel=channel, pattern=pattern, require_target=True)

    @tools.write("Import MIDI File to Piano Roll", destructive=True)
    def piano_roll_import_midi(
        path: Annotated[str, Field(description="Local path to a Standard MIDI File (.mid), format 0 or 1.")],
        channel: Annotated[int | None, Field(description=_PRChannelDesc)] = None,
        pattern: Annotated[int | None, Field(description=_PRPatternDesc)] = None,
        track: Annotated[int | None, Field(description="Optional 0-based MIDI file track index; omit to combine all tracks.")] = None,
        channel_filter: Annotated[int | None, Field(description="Optional source MIDI channel 0..15; omit to import all source channels.")] = None,
        offset_bars: Annotated[float, Field(description="Signed offset in bars added to every note start; negative values shift notes earlier and clip at bar 0.")] = 0.0,
        max_bars: Annotated[float | None, Field(description="Optional positive end position in bars, measured from 0 after applying the offset. Notes crossing this point are shortened.")] = None,
        clear_first: Annotated[bool, Field(description="If true, replace the target Piano Roll notes; the default appends the imported notes.")] = False,
    ) -> dict[str, Any]:
        """Import notes from a local format 0 or format 1 MIDI file into one FL Studio Piano Roll.

        The file's first time signature defines source bar positions, which are mapped to
        bars in the target pattern. MIDI channels 0..15 map to FL note colors 0..15.
        Project tempo and meter remain as configured in FL.
        Use `piano_roll_add_notes` for inline note data or `piano_roll_export_midi` to save a
        Piano Roll as a MIDI file. Pass a channel and pattern to select the destination.
        """
        path_guard.guard_path(path, mode="read", purpose="MIDI file", allow_missing=True)
        source = midi_io.read_midi(path, track=track, channel_filter=channel_filter,
                                   offset_bars=offset_bars, max_bars=max_bars)
        notes = source.pop("notes")
        actions = [{"action": "import_notes", "notes": notes, "clear_first": clear_first}]
        result = stage_and_run(actions, channel=channel, pattern=pattern, require_target=True)
        state = result.get("state") or {}
        applied = state.get("applied_count")
        if result["ok"] and (state.get("errors") or applied != len(notes)):
            result = {**result, "ok": False,
                      "error": "ComposeWithLLM did not confirm the full MIDI import.",
                      "hint": "Check the Piano Roll and update ComposeWithLLM before retrying."}
        return {**result, "source": source, "import_note_count": applied if result["ok"] else 0}

    @tools.write("Export Piano Roll to MIDI File", destructive=True)
    def piano_roll_export_midi(
        output_path: Annotated[str, Field(description="Local destination .mid or .midi file path. Creates parent folders and replaces an existing MIDI file.")],
        channel: Annotated[int | None, Field(description=_PRChannelDesc)] = None,
        pattern: Annotated[int | None, Field(description=_PRPatternDesc)] = None,
        bpm: Annotated[float | None, Field(description="Optional tempo override in BPM; omit for the current FL project tempo, or 120 BPM with the controller offline.")] = None,
        track_name: Annotated[str | None, Field(description="Optional label embedded in the MIDI track, default 'fLMCP Export'.")] = None,
        include_muted: Annotated[bool, Field(description="Include muted FL notes in the file. By default muted notes are skipped.")] = False,
    ) -> dict[str, Any]:
        """Save the notes in one FL Studio Piano Roll to a local format 0 MIDI file.

        The file uses the score's PPQ when available and maps note colors to MIDI channels.
        The result counts exported notes, skipped muted notes, and notes whose durations
        change under MIDI FIFO pairing. Use `piano_roll_read` to inspect native FL fields
        or `piano_roll_import_midi` to load notes from a Standard MIDI File.
        """
        path_guard.guard_path(output_path, mode="write", purpose="MIDI export", allow_missing=True)
        path = midi_io.validate_output_path(output_path)
        result = stage_and_run([{"action": "export_only"}], wait_sec=5.0,
                               channel=channel, pattern=pattern, require_target=True)
        if not result["ok"]:
            return result
        state = result["state"]
        meter = state.get("time_signature")
        if not midi_io.valid_time_signature(meter):
            meter = None
        if bpm is None:
            try:
                client = get_client()
                bpm = client.call("transport.status").get("bpm")
            except RPCError:
                pass
        if bpm is None or meter is None:
            try:
                metadata = get_client().call("project.metadata")
                if bpm is None:
                    bpm = metadata.get("tempo")
                if meter is None and midi_io.valid_time_signature(metadata.get("time_signature")):
                    meter = metadata["time_signature"]
            except RPCError:
                pass
        bpm = 120.0 if bpm is None else bpm
        meter = meter or (4, 4)
        ppq = state.get("ppq")
        if type(ppq) is not int or not 1 <= ppq <= 32767:
            ppq = 480
        # Preserve quarter-note timing even when using fallback meter metadata.
        notes = []
        for note in state["notes"]:
            if note.get("muted") and not include_muted:
                continue
            if "time_quarters" in note and "duration_quarters" in note:
                note = {k: v for k, v in note.items() if k not in ("time_bars", "duration_bars")}
                note.update(time=note["time_quarters"], duration=note["duration_quarters"])
            notes.append(note)
        diagnostics = {}
        written = midi_io.write_midi(path, notes, bpm=bpm, time_signature=meter,
                                     ppq=ppq, diagnostics=diagnostics,
                                     track_name="fLMCP Export" if track_name is None else track_name)
        return {"ok": True, "output_path": str(path), "note_count": len(notes), "bpm": bpm,
                "skipped_muted_count": len(state["notes"]) - len(notes), "ppq": ppq,
                "time_signature": meter, "bytes_written": written, **diagnostics}

    @tools.write("Set Piano Roll Timeline Selection", idempotent=True)
    def piano_roll_set_timeline_selection(
        start_bars: Annotated[float, Field(description="Inclusive selection start in 0-based project bars (>= 0).")],
        end_bars: Annotated[float, Field(description="Selection end in 0-based project bars; must be greater than or equal to start_bars.")],
        channel: Annotated[int | None, Field(description=_PRChannelDesc)] = None,
        pattern: Annotated[int | None, Field(description=_PRPatternDesc)] = None,
    ) -> dict[str, Any]:
        """Set the selected range on the FL Studio Piano Roll timeline using project bars.

        This changes the editor timeline selection on FL versions that expose the setter.
        Use `arrangement_set_selection` for a Playlist playback range and
        `piano_roll_edit_notes` to change note data within a range.
        """
        if not (math.isfinite(start_bars) and math.isfinite(end_bars) and 0 <= start_bars <= end_bars):
            raise ValueError("Timeline selection requires finite bars with 0 <= start_bars <= end_bars")
        result = stage_and_run([{"action": "set_timeline_selection", "start_bars": start_bars,
                                 "end_bars": end_bars}],
                               channel=channel, pattern=pattern, require_target=True)
        if not result["ok"]:
            return result
        selection = result["state"].get("timeline_selection")
        if selection is None:
            selection = {"ok": False, "error": "The installed piano-roll script did not report a selection.",
                         "hint": "Run flmcp install to update ComposeWithLLM.pyscript, then retry."}
        return {**result, **selection}

    @tools.write("Quantize Piano Roll Notes", destructive=True)
    def piano_roll_quantize(
        grid_bars: Annotated[
            float,
            Field(description="Quantization grid spacing in project bars (e.g. 0.0625 = 1/16 note in 4/4, 0.125 = 1/8 note, 0.25 = quarter note)."),
        ] = 0.25,
        strength: Annotated[
            float,
            Field(description="Pull strength from 0.0 (no change) to 1.0 (hard snap onto grid; default 1.0)."),
        ] = 1.0,
        channel: Annotated[int | None, Field(description=_PRChannelDesc)] = None,
        pattern: Annotated[int | None, Field(description=_PRPatternDesc)] = None,
    ) -> dict[str, Any]:
        """Snap Piano Roll note start times toward a bar-based musical grid with configurable strength.

        Use when you need a specific grid subdivision or partial groove-preserving strength;
        use `channel_quick_quantize` for instant native FL quantize without opening the
        Piano Roll, or `piano_roll_humanize` to add subtle timing feel. Undoable via `project_undo`.
        """
        return stage_and_run([{
            "action": "quantize",
            "grid_bars": grid_bars,
            "strength": strength,
        }], channel=channel, pattern=pattern)

    @tools.write("Transpose Piano Roll Notes", destructive=True)
    def piano_roll_transpose(
        semitones: Annotated[
            int,
            Field(description="Signed pitch shift in semitones applied to every note (e.g. +12 = up one octave, -2 = down a whole step)."),
        ],
        channel: Annotated[int | None, Field(description=_PRChannelDesc)] = None,
        pattern: Annotated[int | None, Field(description=_PRPatternDesc)] = None,
    ) -> dict[str, Any]:
        """Transpose every note in a channel's Piano Roll up or down by an integer number of semitones.

        Use to shift an entire melodic or chord part to a new key or octave; use
        `piano_roll_edit_notes` with `filters` + `transpose` to shift only selected notes,
        or `channel_set_pitch` to adjust the live pitch knob without moving MIDI notes.
        Notes clamp to MIDI 0..127; undoable via `project_undo`.
        """
        return stage_and_run([{"action": "transpose", "semitones": int(semitones)}],
                             channel=channel, pattern=pattern)

    @tools.write("Humanize Piano Roll Notes", destructive=True)
    def piano_roll_humanize(
        timing_jitter_bars: Annotated[
            float,
            Field(description="Maximum random start-time offset in project bars (default 0.02; ~0.005–0.015 is subtle in 4/4)."),
        ] = 0.02,
        velocity_jitter: Annotated[
            float,
            Field(description="Maximum random normalized velocity variation in 0.0..1.0 (default 0.1)."),
        ] = 0.1,
        channel: Annotated[int | None, Field(description=_PRChannelDesc)] = None,
        pattern: Annotated[int | None, Field(description=_PRPatternDesc)] = None,
    ) -> dict[str, Any]:
        """Add controlled random timing and velocity micro-variations to Piano Roll notes for natural feel.

        Use after quantized note entry or generators to soften robotic phrasing; use
        `channel_set_swing` for rhythmic swing across step-sequenced patterns, or
        `piano_roll_quantize` to tighten timing back toward the grid. Undoable via `project_undo`.
        """
        return stage_and_run([{
            "action": "humanize",
            "timing_jitter_bars": timing_jitter_bars,
            "velocity_jitter": velocity_jitter,
        }], channel=channel, pattern=pattern)

    @tools.write("Duplicate Piano Roll Notes")
    def piano_roll_duplicate(
        source_time_bars: Annotated[
            float,
            Field(description="0-based start of the source bar window to copy from (inclusive)."),
        ],
        length_bars: Annotated[
            float,
            Field(description="Length of the source bar window in project bars (> 0, e.g. 2.0 copies 2 bars)."),
        ],
        dest_time_bars: Annotated[
            float,
            Field(description="0-based destination bar offset where the copied notes will be placed (e.g. 2.0)."),
        ],
        channel: Annotated[int | None, Field(description=_PRChannelDesc)] = None,
        pattern: Annotated[int | None, Field(description=_PRPatternDesc)] = None,
    ) -> dict[str, Any]:
        """Copy all Piano Roll notes starting within `[source_time_bars, source_time_bars + length_bars)` to `dest_time_bars`.

        Use to extend a phrase on one channel (e.g. copying bars 0–2 to bars 2–4 before
        adding a variation); use `pattern_duplicate_data` to double every channel in the
        entire pattern at once. Appends at `dest_time_bars` without clearing existing notes.
        """
        return stage_and_run([{
            "action": "duplicate",
            "source_time_bars": source_time_bars,
            "length_bars": length_bars,
            "dest_time_bars": dest_time_bars,
        }], channel=channel, pattern=pattern)

    @tools.write("Export Piano Roll Score (.fsc)", destructive=True)
    def piano_roll_export_fsc(
        output_path: Annotated[
            str,
            Field(description="Destination file path; must end in `.fsc`. Missing parent folders are created."),
        ],
        notes: Annotated[
            list[dict[str, Any]],
            Field(description="Notes: {midi 0..127, position via position_ticks | time_bars/start_bar (0-based bars) | time (quarter notes), length via length_ticks | duration_bars/length_bars | duration (quarter notes, default 1), optional velocity 0..1, pan -1..1, color 0..15}."),
        ],
        ppq: Annotated[
            int,
            Field(description="Ticks per quarter note written to the score header (default 96, FL's default)."),
        ] = 96,
        beats_per_bar: Annotated[
            float,
            Field(description="Quarter notes per bar for bar-based positions (default 4.0)."),
        ] = 4.0,
        channel: Annotated[
            int,
            Field(description="Default 0-based channel number stored in each note record when a note has no `channel` key (default 0)."),
        ] = 0,
        overwrite: Annotated[
            bool,
            Field(description="If True (default), replace an existing `.fsc` at `output_path`."),
        ] = True,
    ) -> dict[str, Any]:
        """Write notes to a native FL Studio Score file (`.fsc`) offline, verified by re-parsing the bytes before an atomic write.

        Works without FL Studio or the piano-roll script. Load the result in FL via the Piano
        roll's File > Load score menu or drag it from the Browser. Use `piano_roll_import_fsc`
        to read scores back.
        """
        from .. import fsc_scores

        path_guard.guard_path(output_path, mode="write", purpose="FL score export", allow_missing=True)
        return fsc_scores.write_fsc(
            output_path, notes, ppq=ppq, beats_per_bar=beats_per_bar, channel=channel, overwrite=overwrite,
        )

    @tools.read("Read FL Score (.fsc)")
    def piano_roll_import_fsc(
        path: Annotated[
            str,
            Field(description="Path to an existing FL Studio Score `.fsc` file (saved from the Piano roll or exported by `piano_roll_export_fsc`)."),
        ],
    ) -> dict[str, Any]:
        """Parse an FL Studio Score (`.fsc`) file offline into note dicts without touching FL Studio.

        Notes carry `midi`, `position_ticks`/`length_ticks`, 0-based `time_bars`/`duration_bars`
        (4/4), `time`/`duration` in quarter notes, `velocity` 0..1, `pan` -1..1 and FL's
        slide/porta/color fields. Feed them to `piano_roll_add_notes`. Returns ok=False on errors.
        """
        from .. import fsc_scores

        path_guard.guard_path(path, mode="read", purpose="FL score", allow_missing=True)
        return fsc_scores.read_fsc(path)
