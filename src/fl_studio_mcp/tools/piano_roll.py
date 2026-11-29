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

from typing import Any, Literal

from pydantic import BaseModel, ConfigDict

from ..file_bridge import stage_and_run
from ._meta import ToolRegistrar


class NoteFields(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)
    velocity: float | None = None
    pan: float | None = None
    slide: bool | None = None
    porta: bool | None = None
    color: int | None = None
    fcut: float | None = None
    fres: float | None = None
    pitchofs: int | None = None
    release: float | None = None
    muted: bool | None = None


class NoteUpdates(NoteFields):
    velocity_delta: float | None = None
    duration_bars: float | None = None
    time_delta_bars: float | None = None
    transpose: int | None = None


class NoteMatch(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)
    midi: int
    time_bars: float


class NoteFilter(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)
    midi: int | None = None
    midi_min: int | None = None
    midi_max: int | None = None
    start_bars: float | None = None
    end_bars: float | None = None
    color: int | None = None
    matches: list[NoteMatch] | None = None


def register(tools: ToolRegistrar) -> None:
    @tools.read("Check Piano Roll Bridge")
    def piano_roll_status() -> dict[str, Any]:
        """Report whether the file-based piano-roll bridge is installed/reachable.

        Use this to verify the pyscript is in place before issuing edits.
        """
        from ..file_bridge import PR_DIR, STATE_FILE, is_installed, read_state
        return {
            "installed": is_installed(),
            "pyscript_dir": str(PR_DIR),
            "last_state_file": str(STATE_FILE),
            "last_state": read_state(),
        }

    @tools.write("Add Piano Roll Notes", destructive=True)
    def piano_roll_add_notes(notes: list[dict],
                             clear_first: bool = False,
                             channel: int | None = None,
                             pattern: int | None = None) -> dict[str, Any]:
        """Add notes to a channel's piano roll (works WITHOUT MIDI).

        `notes`: list of {midi: int, time_bars: float, duration_bars: float,
                          velocity: 0..1}. MIDI pitches are 0..127. Optional native fields are
        pan, release, fcut and fres (0..1), pitchofs (-120..120 tenths of a
        semitone), color (0..15), slide, porta and muted.

        Set clear_first to replace notes. Pass a 0-based channel (and 1-based
        pattern) to open that piano roll first; otherwise the notes go into the
        piano roll that is open.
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
    def piano_roll_add_chord(midi_notes: list[int],
                             time_bars: float = 0.0,
                             duration_bars: float = 1.0,
                             velocity: float = 0.8,
                             channel: int | None = None,
                             pattern: int | None = None,
                             attributes: NoteFields | None = None) -> dict[str, Any]:
        """Append simultaneous MIDI pitches at a zero-based time in bars, with a shared duration in bars and velocity from 0 to 1."""
        return stage_and_run([{
            "action": "add_chord",
            "time_bars": time_bars,
            "duration_bars": duration_bars,
            "velocity": velocity,
            **(attributes.model_dump(exclude_none=True) if attributes else {}),
            "notes": [{"midi": int(m)} for m in midi_notes],
        }], channel=channel, pattern=pattern)

    @tools.write("Add Piano Roll Arpeggio")
    def piano_roll_add_arpeggio(midi_notes: list[int],
                                time_bars: float = 0.0,
                                step_bars: float = 0.25,
                                note_duration_bars: float = 0.25,
                                velocity: float = 0.8,
                                direction: Literal["up", "down", "updown", "random"] = "up",
                                repeats: int = 1,
                                channel: int | None = None,
                                pattern: int | None = None) -> dict[str, Any]:
        """Append the given MIDI pitches in sequence. Start, spacing and note duration use project bars."""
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
    def piano_roll_edit_notes(updates: NoteUpdates, filters: NoteFilter | None = None,
                              channel: int | None = None, pattern: int | None = None) -> dict[str, Any]:
        """Edit matching notes in place. Omit filters for all notes. Start is inclusive, end exclusive.
        Times use project bars, transpose uses semitones, pitchofs uses tenths of a semitone.
        Velocity, pan, release, fcut and fres use 0..1. Color is 0..15. Apply velocity_delta after velocity."""
        changes = updates.model_dump(exclude_none=True)
        if not changes:
            raise ValueError("At least one note update is required")
        return stage_and_run([{"action": "edit_notes", "updates": changes,
                               "filters": filters.model_dump(exclude_none=True) if filters else {}}],
                             channel=channel, pattern=pattern, require_target=True)

    @tools.write("Delete Matching Piano Roll Notes", destructive=True, idempotent=True)
    def piano_roll_delete_notes(notes: list[dict],
                                channel: int | None = None,
                                pattern: int | None = None) -> dict[str, Any]:
        """Delete all notes matching a MIDI pitch and a start within 1/16 quarter note of time_bars."""
        converted = [{"midi": int(n["midi"]),
                      "time_bars": float(n["time_bars"])}
                     for n in notes]
        return stage_and_run([{"action": "delete_notes", "notes": converted}],
                             channel=channel, pattern=pattern)

    @tools.write("Clear Piano Roll", destructive=True, idempotent=True)
    def piano_roll_clear(channel: int | None = None,
                         pattern: int | None = None) -> dict[str, Any]:
        """Remove every note in the (channel's) piano roll."""
        return stage_and_run([{"action": "clear"}], channel=channel, pattern=pattern)

    @tools.read("Read Piano Roll Notes")
    def piano_roll_read(channel: int | None = None,
                        pattern: int | None = None) -> dict[str, Any]:
        """Export piano-roll state with note count, pitches, timing in bars and quarters, and velocity."""
        return stage_and_run([{"action": "export_only"}], wait_sec=5.0,
                             channel=channel, pattern=pattern)

    @tools.write("Quantize Piano Roll Notes", destructive=True)
    def piano_roll_quantize(grid_bars: float = 0.25,
                            strength: float = 1.0,
                            channel: int | None = None,
                            pattern: int | None = None) -> dict[str, Any]:
        """Move note starts toward a grid spaced in bars. Strength 0 leaves notes unchanged and 1 snaps fully."""
        return stage_and_run([{
            "action": "quantize",
            "grid_bars": grid_bars,
            "strength": strength,
        }], channel=channel, pattern=pattern)

    @tools.write("Transpose Piano Roll Notes", destructive=True)
    def piano_roll_transpose(semitones: int,
                             channel: int | None = None,
                             pattern: int | None = None) -> dict[str, Any]:
        """Shift every note by N semitones."""
        return stage_and_run([{"action": "transpose", "semitones": int(semitones)}],
                             channel=channel, pattern=pattern)

    @tools.write("Humanize Piano Roll Notes", destructive=True)
    def piano_roll_humanize(timing_jitter_bars: float = 0.02,
                            velocity_jitter: float = 0.1,
                            channel: int | None = None,
                            pattern: int | None = None) -> dict[str, Any]:
        """Randomize note starts by timing_jitter_bars and normalized velocities by velocity_jitter."""
        return stage_and_run([{
            "action": "humanize",
            "timing_jitter_bars": timing_jitter_bars,
            "velocity_jitter": velocity_jitter,
        }], channel=channel, pattern=pattern)

    @tools.write("Duplicate Piano Roll Notes")
    def piano_roll_duplicate(source_time_bars: float,
                             length_bars: float,
                             dest_time_bars: float,
                             channel: int | None = None,
                             pattern: int | None = None) -> dict[str, Any]:
        """Append a copy of notes starting inside the source range. Source, length and destination are in bars."""
        return stage_and_run([{
            "action": "duplicate",
            "source_time_bars": source_time_bars,
            "length_bars": length_bars,
            "dest_time_bars": dest_time_bars,
        }], channel=channel, pattern=pattern)
