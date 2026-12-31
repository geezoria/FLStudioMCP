"""Voice-to-MIDI tools: hum a melody, transcribe it, send it to the piano roll.

Workflow:
    voice_list_devices()                 # optional — inspect mics
    voice_record_and_transcribe(8)       # 8-second capture -> MIDI notes
    voice_to_piano_roll(8, bpm=120, scale_root="C", scale="minor")
                                         # one-shot: capture + transcribe
                                         # + snap-to-scale + quantize +
                                         # write into the piano roll
"""

from __future__ import annotations

import math
from typing import Annotated, Any, Optional

from pydantic import Field

from .. import path_guard
from ..file_bridge import stage_and_run
from ..voice_to_midi import (
    Note,
    SCALE_INTERVALS,
    drop_low_confidence,
    ensure_audio_deps,
    ensure_polyphonic_deps,
    list_input_devices,
    notes_as_piano_roll,
    quantize,
    record_wav,
    snap_to_scale,
    transcribe_monophonic,
    transcribe_polyphonic,
    transpose,
)
from ._meta import ToolRegistrar
from .piano_roll import _PRChannelDesc, _PRPatternDesc


def _check_deps(polyphonic: bool, need_mic: bool = False) -> str | None:
    """Return a dep-missing message (or None). Recording always needs the audio
    extra; transcription needs basic-pitch when polyphonic, else the audio extra."""
    if need_mic:
        err = ensure_audio_deps(need_mic=True)
        if err:
            return err
    return ensure_polyphonic_deps() if polyphonic else ensure_audio_deps()


def _transcribe(path, polyphonic: bool, min_note_sec: float,
                fmin_hz: float, fmax_hz: float, min_confidence: float = 0.0) -> list[Note]:
    """Dispatch to the polyphonic (Basic Pitch) or monophonic (pyin) engine."""
    if polyphonic:
        return transcribe_polyphonic(
            path, min_note_sec=min_note_sec, min_confidence=min_confidence,
            fmin_hz=fmin_hz or None, fmax_hz=fmax_hz or None,
        )
    return transcribe_monophonic(
        path, fmin_hz=fmin_hz, fmax_hz=fmax_hz, min_note_sec=min_note_sec,
    )


def _notes_to_dicts(notes: list[Note], *, bpm: float | None = None) -> list[dict]:
    out: list[dict] = []
    for n in notes:
        entry: dict[str, Any] = {
            "midi": n.midi,
            "start_sec": n.start_sec,
            "duration_sec": n.duration_sec,
            "velocity": n.velocity,
            "confidence": n.confidence,
        }
        if bpm is not None:
            pr = n.as_piano_roll_note(bpm=bpm)
            entry["time_bars"] = pr["time_bars"]
            entry["duration_bars"] = pr["duration_bars"]
        out.append(entry)
    return out


def register(tools: ToolRegistrar) -> None:
    @tools.write("Open Voice Transcription Window")
    def voice_open_gui() -> dict[str, Any]:
        """Launch the standalone interactive Voice-to-MIDI desktop GUI window in a non-blocking subprocess.

        Use when the user wants visual live waveform/pitch feedback and interactive sliders
        (scale snap, quantize, transpose, confidence filter) before clicking 'Send to FL Studio'.
        Use `voice_record_and_transcribe` or `voice_to_piano_roll` for headless chat-driven
        capture. Requires the optional `[audio]` and `[gui]` extras; returns `ok=False` if missing.
        """
        err = ensure_audio_deps(need_mic=True)
        if err:
            return {"ok": False, "error": err}
        try:
            import dearpygui  # noqa: F401
        except Exception:
            return {"ok": False,
                    "error": "Dear PyGui not installed. Install with: "
                             "pip install \"flmcp-studio[gui]\"."}
        import subprocess
        import sys as _sys
        try:
            proc = subprocess.Popen(
                [_sys.executable, "-m", "fl_studio_mcp.gui_voice"],
                # The child must never write into the MCP stdio pipe.
                stdin=subprocess.DEVNULL,
                stdout=subprocess.DEVNULL,
                creationflags=subprocess.CREATE_NEW_PROCESS_GROUP
                if _sys.platform == "win32" else 0,
            )
            return {"ok": True, "pid": proc.pid,
                    "hint": "GUI window opened in a separate process."}
        except Exception as e:
            return {"ok": False, "error": str(e)}

    @tools.read("List Microphone Devices")
    def voice_list_devices() -> dict[str, Any]:
        """List available system audio input devices (indices, names, and default flag) for microphone capture.

        Call before `voice_record_and_transcribe` or `voice_to_piano_roll` to pick a specific
        `device` index when multiple microphones/interfaces exist. Requires the `[audio]`
        extra; returns `ok=False` with install guidance if missing.
        """
        err = ensure_audio_deps(need_mic=True)
        if err:
            return {"ok": False, "error": err, "devices": []}
        return {"devices": list_input_devices()}

    @tools.write("Record and Transcribe Microphone")
    def voice_record_and_transcribe(
        duration_sec: Annotated[
            float,
            Field(description="Microphone recording length in seconds (default 8.0)."),
        ] = 8.0,
        device: Annotated[
            int | None,
            Field(description="Optional audio input device index from `voice_list_devices`; omit/None to use the system default mic."),
        ] = None,
        min_note_sec: Annotated[
            float,
            Field(description="Minimum note duration in seconds; shorter pitch glitches are discarded (default 0.08)."),
        ] = 0.08,
        fmin_hz: Annotated[
            float,
            Field(description="Lowest pitch frequency to detect in Hz (default 65.0 ≈ C2)."),
        ] = 65.0,
        fmax_hz: Annotated[
            float,
            Field(description="Highest pitch frequency to detect in Hz (default 1200.0 ≈ D6)."),
        ] = 1200.0,
        polyphonic: Annotated[
            bool,
            Field(description="If False (default), use monophonic pyin (best for humming/singing); if True, use Spotify Basic Pitch for chords/polyphonic instruments (requires `[polyphonic]` extra)."),
        ] = False,
    ) -> dict[str, Any]:
        """Record live microphone audio and transcribe it to timestamped MIDI notes without editing FL Studio yet.

        First step of the safe two-step voice workflow: review note count, timing, and
        confidence first, then push cleaned notes into FL via `voice_notes_to_piano_roll`.
        Use `voice_to_piano_roll` for a single-call capture-and-write, or
        `voice_transcribe_file` for an existing audio file. Plays a countdown beep (3 short
        + 1 long) at start and 1 beep at stop; requires the `[audio]` extra.
        """
        err = _check_deps(polyphonic, need_mic=True)
        if err:
            return {"ok": False, "error": err}
        wav = record_wav(duration_sec, device=device)
        notes = _transcribe(wav, polyphonic, min_note_sec, fmin_hz, fmax_hz)
        return {
            "wav_path": str(wav),
            "notes": _notes_to_dicts(notes),
            "count": len(notes),
            "engine": "basic_pitch (polyphonic)" if polyphonic else "pyin (monophonic)",
        }

    @tools.read("Transcribe Audio File to Notes")
    def voice_transcribe_file(
        audio_path: Annotated[
            str,
            Field(description="Path to an existing WAV, FLAC, MP3, or OGG audio file (e.g. a recorded hum, hummed melody, or vocal take) to transcribe."),
        ],
        min_note_sec: Annotated[
            float,
            Field(description="Minimum note duration in seconds; shorter fragments are discarded (default 0.08)."),
        ] = 0.08,
        fmin_hz: Annotated[
            float,
            Field(description="Lowest pitch frequency to track in Hz (default 65.0 ≈ C2)."),
        ] = 65.0,
        fmax_hz: Annotated[
            float,
            Field(description="Highest pitch frequency to track in Hz (default 1200.0 ≈ D6)."),
        ] = 1200.0,
        polyphonic: Annotated[
            bool,
            Field(description="If False (default), extract a single monophonic line with pyin; if True, transcribe chords/full mixes with Spotify Basic Pitch (requires `[polyphonic]` extra)."),
        ] = False,
        bpm: Annotated[
            float | None,
            Field(description="Optional tempo in BPM (> 0) used to include bar-timed `time_bars` and `duration_bars` on every note alongside `start_sec`/`duration_sec`."),
        ] = None,
        scale_root: Annotated[
            str | None,
            Field(description="Optional key root pitch class without octave (e.g. 'C', 'A', 'F#'); paired with `scale` to snap transcribed notes into key using fractional pitch."),
        ] = None,
        scale: Annotated[
            str | None,
            Field(description="Optional scale name from `gen_list_scales` (e.g. 'minor', 'major', 'dorian'); applied when `scale_root` is also given."),
        ] = None,
        quantize_grid_sec: Annotated[
            float | None,
            Field(description="Optional quantization grid spacing in seconds (e.g. 0.125 = 16th note at 120 BPM); omit/None to keep original timing."),
        ] = None,
    ) -> dict[str, Any]:
        """Transcribe a hum, hummed melody, vocal take, or existing audio file into MIDI notes without modifying FL Studio.

        Ideal for turning a recorded hum or hummed melody file into inspectable MIDI notes.
        Pass `bpm` (plus optional `scale_root`, `scale`, and `quantize_grid_sec`) to receive
        ready-to-use `time_bars` and `duration_bars` alongside `start_sec` and `duration_sec`
        for direct use with `piano_roll_add_notes`, `piano_roll_export_fsc`, or
        `voice_notes_to_piano_roll`. Use `audio_melody_to_piano_roll` to transcribe and write
        directly into a Piano Roll in one call, or `audio_analyze` to also detect BPM, musical
        key, and onsets. Requires the `[audio]` extra (and `[polyphonic]` if `polyphonic=True`).
        """
        path_guard.guard_path(audio_path, mode="read", purpose="audio file", allow_missing=True)
        if bpm is not None:
            if isinstance(bpm, bool) or not math.isfinite(float(bpm)) or float(bpm) <= 0:
                raise ValueError(f"bpm must be a positive finite number, got {bpm!r}")
            bpm = float(bpm)
        if quantize_grid_sec is not None:
            if (
                isinstance(quantize_grid_sec, bool)
                or not math.isfinite(float(quantize_grid_sec))
                or float(quantize_grid_sec) <= 0
            ):
                raise ValueError(f"quantize_grid_sec must be a positive finite number, got {quantize_grid_sec!r}")
            quantize_grid_sec = float(quantize_grid_sec)
        if scale_root and scale and scale not in SCALE_INTERVALS:
            return {
                "ok": False,
                "error": f"unknown scale '{scale}'; choose from {list(SCALE_INTERVALS.keys())}",
            }
        err = _check_deps(polyphonic, need_mic=False)
        if err:
            return {"ok": False, "error": err}
        notes = _transcribe(audio_path, polyphonic, min_note_sec, fmin_hz, fmax_hz)
        if scale_root and scale:
            notes = snap_to_scale(notes, root=scale_root, scale=scale)
        if quantize_grid_sec is not None:
            notes = quantize(notes, grid_sec=quantize_grid_sec, strength=1.0)
        res: dict[str, Any] = {
            "audio_path": audio_path,
            "notes": _notes_to_dicts(notes, bpm=bpm),
            "count": len(notes),
            "engine": "basic_pitch (polyphonic)" if polyphonic else "pyin (monophonic)",
        }
        if bpm is not None:
            res["bpm"] = bpm
        if scale_root and scale:
            res["scale"] = f"{scale_root} {scale}"
        return res

    @tools.write("Record Melody to Piano Roll", destructive=True)
    def voice_to_piano_roll(
        duration_sec: Annotated[
            float,
            Field(description="Microphone capture duration in seconds (default 8.0)."),
        ] = 8.0,
        bpm: Annotated[
            float,
            Field(description="Tempo in BPM used to convert recorded seconds into Piano Roll bars (match FL's BPM from `transport_status`)."),
        ] = 120.0,
        device: Annotated[
            int | None,
            Field(description="Optional audio input device index from `voice_list_devices`; omit/None for system default mic."),
        ] = None,
        scale_root: Annotated[
            Optional[str],
            Field(description="Optional key root pitch class without octave (e.g. 'C', 'F#', 'Bb'); when paired with `scale`, snaps notes to key."),
        ] = None,
        scale: Annotated[
            Optional[str],
            Field(description="Optional scale name from `gen_list_scales` (e.g. 'minor', 'major', 'dorian'); applied only when `scale_root` is also given."),
        ] = None,
        transpose_semitones: Annotated[
            int,
            Field(description="Signed semitone shift applied to all transcribed notes before scale snapping (default 0)."),
        ] = 0,
        quantize_grid_sec: Annotated[
            Optional[float],
            Field(description="Optional quantization grid spacing in seconds (e.g. 0.125 = 16th note at 120 BPM, 0.25 = 8th note); omit/None to keep live timing."),
        ] = None,
        min_confidence: Annotated[
            float,
            Field(description="Confidence threshold 0.0..1.0 below which uncertain notes are dropped (default 0.35)."),
        ] = 0.35,
        min_note_sec: Annotated[
            float,
            Field(description="Minimum note duration in seconds; shorter artifacts are ignored (default 0.08)."),
        ] = 0.08,
        polyphonic: Annotated[
            bool,
            Field(description="If False (default), use monophonic pyin for humming; if True, use Spotify Basic Pitch for chords/polyphonic playing (requires `[polyphonic]` extra)."),
        ] = False,
        clear_first: Annotated[
            bool,
            Field(description="If True (default), clear the target Piano Roll before writing transcribed notes."),
        ] = True,
        channel: Annotated[int | None, Field(description=_PRChannelDesc)] = None,
        pattern: Annotated[int | None, Field(description=_PRPatternDesc)] = None,
    ) -> dict[str, Any]:
        """Record live microphone audio, transcribe it, snap/quantize, and write straight into FL's Piano Roll.

        One-shot live-mic alternative to `voice_record_and_transcribe` +
        `voice_notes_to_piano_roll` (use the two-step pair when you want to inspect the
        transcription before touching the Piano Roll; use `piano_roll_add_notes` for explicit
        note lists or `audio_melody_to_piano_roll` for audio files). Pass a channel and
        pattern to target the instrument, or open its Piano Roll first. Requires `[audio]`.
        """
        import time as _t

        if isinstance(bpm, bool) or not isinstance(bpm, (int, float)) or not math.isfinite(float(bpm)) or float(bpm) <= 0.0:
            raise ValueError(f"bpm must be a positive finite number, got {bpm!r}")
        bpm = float(bpm)
        if isinstance(duration_sec, bool) or not isinstance(duration_sec, (int, float)) or not math.isfinite(float(duration_sec)) or float(duration_sec) <= 0.0:
            raise ValueError(f"duration_sec must be a positive finite number, got {duration_sec!r}")
        duration_sec = float(duration_sec)
        if isinstance(min_note_sec, bool) or not isinstance(min_note_sec, (int, float)) or not math.isfinite(float(min_note_sec)) or float(min_note_sec) < 0.0:
            raise ValueError(f"min_note_sec must be a non-negative finite number, got {min_note_sec!r}")
        min_note_sec = float(min_note_sec)
        if isinstance(min_confidence, bool) or not isinstance(min_confidence, (int, float)) or not math.isfinite(float(min_confidence)):
            raise ValueError(f"min_confidence must be a finite number, got {min_confidence!r}")
        min_confidence = float(min_confidence)
        if quantize_grid_sec is not None:
            if (
                isinstance(quantize_grid_sec, bool)
                or not isinstance(quantize_grid_sec, (int, float))
                or not math.isfinite(float(quantize_grid_sec))
                or float(quantize_grid_sec) <= 0.0
            ):
                raise ValueError(f"quantize_grid_sec must be a positive finite number, got {quantize_grid_sec!r}")
            quantize_grid_sec = float(quantize_grid_sec)

        err = _check_deps(polyphonic, need_mic=True)
        if err:
            return {"ok": False, "error": err}
        t0 = _t.monotonic()
        wav = record_wav(duration_sec, device=device)
        t_rec = _t.monotonic() - t0

        t0 = _t.monotonic()
        notes = _transcribe(wav, polyphonic, min_note_sec, 65.0, 1200.0)
        t_trans = _t.monotonic() - t0

        notes = drop_low_confidence(notes, min_conf=min_confidence)

        if transpose_semitones:
            notes = transpose(notes, transpose_semitones)

        if scale_root and scale:
            if scale not in SCALE_INTERVALS:
                return {"ok": False,
                        "error": f"unknown scale '{scale}'; choose from "
                                 f"{list(SCALE_INTERVALS.keys())}"}
            notes = snap_to_scale(notes, root=scale_root, scale=scale)

        if quantize_grid_sec is not None and quantize_grid_sec > 0:
            notes = quantize(notes, grid_sec=quantize_grid_sec, strength=1.0)

        pr_notes = notes_as_piano_roll(notes, bpm=bpm)

        if not pr_notes:
            return {
                "ok": False,
                "notes_written": 0,
                "reason": "no valid notes transcribed — try humming louder / "
                          "check voice_list_devices, or lower min_confidence.",
                "wav_path": str(wav),
                "record_sec": round(t_rec, 2),
                "transcribe_sec": round(t_trans, 2),
            }

        actions = []
        if clear_first:
            actions.append({"action": "clear"})
        # Convert piano-roll bars to quarter notes (pyscript expects quarters)
        qn_notes = []
        for n in pr_notes:
            qn_notes.append({
                "midi": n["midi"],
                "time": n["time_bars"] * 4,
                "duration": n["duration_bars"] * 4,
                "velocity": n["velocity"],
            })
        actions.append({"action": "add_notes", "notes": qn_notes})

        result = stage_and_run(actions, wait_sec=8.0, channel=channel, pattern=pattern, require_target=True)
        return {
            "ok": result.get("ok", False),
            "notes_written": len(pr_notes) if result.get("ok") else 0,
            "transcription_count": len(notes),
            "wav_path": str(wav),
            "bpm": bpm,
            "scale": f"{scale_root} {scale}" if scale_root and scale else None,
            "piano_roll_state": result.get("state"),
            "record_sec": round(t_rec, 2),
            "transcribe_sec": round(t_trans, 2),
            "note_preview": pr_notes[:8],
            "hint": result.get("error") or result.get("note"),
        }

    @tools.write("Write Transcribed Notes to Piano Roll", destructive=True)
    def voice_notes_to_piano_roll(
        notes: Annotated[
            list[dict],
            Field(description="List of second-timed note objects `{midi: int, start_sec: float, duration_sec: float, velocity?: 0..1, confidence?: 0..1}` returned by `voice_record_and_transcribe` or `voice_transcribe_file`."),
        ],
        bpm: Annotated[
            float,
            Field(description="Project tempo in BPM used to convert `start_sec`/`duration_sec` into Piano Roll bars (default 120.0)."),
        ] = 120.0,
        scale_root: Annotated[
            Optional[str],
            Field(description="Optional key root pitch class (e.g. 'C', 'A', 'F#'); paired with `scale` to snap pitches into key."),
        ] = None,
        scale: Annotated[
            Optional[str],
            Field(description="Optional scale name from `gen_list_scales` (applied only when `scale_root` is also given)."),
        ] = None,
        transpose_semitones: Annotated[
            int,
            Field(description="Signed semitone offset applied before scale snapping (default 0)."),
        ] = 0,
        quantize_grid_sec: Annotated[
            Optional[float],
            Field(description="Optional grid spacing in seconds to snap note starts (omit/None to keep original timing)."),
        ] = None,
        clear_first: Annotated[
            bool,
            Field(description="If True (default), clear the target Piano Roll before writing; set False to append."),
        ] = True,
        channel: Annotated[int | None, Field(description=_PRChannelDesc)] = None,
        pattern: Annotated[int | None, Field(description=_PRPatternDesc)] = None,
    ) -> dict[str, Any]:
        """Convert an already-transcribed second-timed note list into musical timing and write it to FL's Piano Roll.

        Second step after `voice_record_and_transcribe` or `voice_transcribe_file` so you
        can inspect/filter raw notes before editing FL Studio; use `piano_roll_add_notes`
        instead when your notes are already timed in bars, or `voice_to_piano_roll` for a
        single-step mic capture. Pure Python (no `[audio]` extra required). Pass a channel
        and pattern to select the destination, or use the open Piano Roll.
        """
        if isinstance(bpm, bool) or not isinstance(bpm, (int, float)) or not math.isfinite(float(bpm)) or float(bpm) <= 0.0:
            raise ValueError(f"bpm must be a positive finite number, got {bpm!r}")
        bpm = float(bpm)
        if quantize_grid_sec is not None:
            if (
                isinstance(quantize_grid_sec, bool)
                or not isinstance(quantize_grid_sec, (int, float))
                or not math.isfinite(float(quantize_grid_sec))
                or float(quantize_grid_sec) <= 0.0
            ):
                raise ValueError(f"quantize_grid_sec must be a positive finite number, got {quantize_grid_sec!r}")
            quantize_grid_sec = float(quantize_grid_sec)
        if scale_root and scale and scale not in SCALE_INTERVALS:
            return {"ok": False,
                    "error": f"unknown scale '{scale}'; choose from "
                             f"{list(SCALE_INTERVALS.keys())}"}
        typed: list[Note] = []
        for idx, n in enumerate(notes):
            if not isinstance(n, dict):
                raise ValueError(f"notes[{idx}] must be a dict, got {type(n).__name__}")
            raw_midi = n.get("midi")
            if isinstance(raw_midi, bool) or not isinstance(raw_midi, (int, float)) or not math.isfinite(float(raw_midi)):
                raise ValueError(f"notes[{idx}].midi must be a finite integer, got {raw_midi!r}")
            raw_start = n.get("start_sec")
            raw_dur = n.get("duration_sec")
            raw_vel = n.get("velocity", 0.8)
            raw_conf = n.get("confidence", 1.0)
            for fname, fval in (("start_sec", raw_start), ("duration_sec", raw_dur), ("velocity", raw_vel), ("confidence", raw_conf)):
                if isinstance(fval, bool) or not isinstance(fval, (int, float)) or not math.isfinite(float(fval)):
                    raise ValueError(f"notes[{idx}].{fname} must be a finite number, got {fval!r}")
            typed.append(Note(
                midi=int(raw_midi),
                start_sec=float(raw_start),
                duration_sec=float(raw_dur),
                velocity=float(raw_vel),
                confidence=float(raw_conf),
            ))

        if transpose_semitones:
            typed = transpose(typed, transpose_semitones)
        if scale_root and scale:
            typed = snap_to_scale(typed, root=scale_root, scale=scale)
        if quantize_grid_sec is not None and quantize_grid_sec > 0:
            typed = quantize(typed, grid_sec=quantize_grid_sec, strength=1.0)

        pr_notes = notes_as_piano_roll(typed, bpm=bpm)
        if not pr_notes:
            return {"ok": False, "notes_written": 0, "reason": "no notes to write; the Piano Roll was left as it is"}
        qn_notes = [{"midi": n["midi"], "time": n["time_bars"] * 4,
                     "duration": n["duration_bars"] * 4, "velocity": n["velocity"]}
                    for n in pr_notes]
        actions = ([{"action": "clear"}] if clear_first else []) + \
                  [{"action": "add_notes", "notes": qn_notes}]
        result = stage_and_run(actions, wait_sec=8.0, channel=channel, pattern=pattern, require_target=True)
        return {
            "ok": result.get("ok", False),
            "notes_written": len(pr_notes) if result.get("ok") else 0,
            "piano_roll_state": result.get("state"),
            "hint": result.get("error") or result.get("note"),
        }
