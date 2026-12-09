"""Client-selectable workflows for composing and inspecting FL Studio projects."""

from __future__ import annotations

from textwrap import dedent
from typing import Annotated

from mcp.server.mcpserver import MCPServer
from pydantic import Field

_START = (
    "Start with fl_ping. In the default `compact` mode, call the matching domain router "
    "(e.g. fl_mixer, fl_piano_roll, fl_compose, fl_project) using the short action name from "
    "its `enum` (strip the domain prefix, e.g. `mixer_diagnose` -> `fl_mixer(action='diagnose')`), "
    "or use fl_search_tools / fl_enable_toolsets to inspect or load flat typed tools. "
    "If a required tool is unavailable, use fl_list_toolsets to inspect active groups. "
    "Follow the workflow using the available tools and report any step you could not verify.\n\n"
)


def register(mcp: MCPServer) -> None:
    @mcp.prompt(title="Make a Beat")
    def make_beat(
        genre: Annotated[str, Field(description="Target drum groove style or genre (e.g. 'trap', 'house', 'boom_bap', 'drum_and_bass').")],
        bpm: Annotated[str, Field(description="Target project tempo in beats per minute (e.g. '124', '140', '174').")],
        bars: Annotated[str, Field(description="Desired loop length in bars (e.g. '4', '8').")],
    ) -> str:
        """Build and verify a drum groove for a genre, tempo and loop length."""
        return _START + dedent(f"""\
            Make a {genre} beat at {bpm} BPM for {bars} bars.

            1. Read transport_status and call gen_list_drum_patterns. Choose the closest
               style and use channel_all to identify the kick, snare and hats by name.
               Ask for the intended drum channels if their mapping is ambiguous.
            2. If the controller bridge works, use pattern_create for a fresh named
               pattern and pattern_select with its returned index. Set the requested
               tempo with transport_set_tempo if appropriate for the current project.
               Use gen_emit_drum_pattern_step_seq with the actual channel_map, the
               chosen style, one repeat per bar in 4/4, and the new pattern index.
            3. Use channel_get_step_sequence for each written channel and
               transport_status to verify the steps and tempo. If using piano roll
               instead, open the piano roll of an empty drum instrument with a known
               MIDI map (ui_open_piano_roll_for_channel). Use gen_emit_drum_pattern_notes
               with step_bars=0.0625 for 16 steps per bar and clear_first=false.
               Read back with piano_roll_read and verify pitches and loop length.
            4. Report the pattern, style, tempo and verified drum parts. If the
               groove is ready to audition, offer to switch to Pattern mode.
            """)

    @mcp.prompt(title="Write a Chord Progression")
    def write_chord_progression(
        key: Annotated[str, Field(description="Musical key and scale (e.g. 'A minor', 'F# minor', 'C major').")],
        mood: Annotated[str, Field(description="Harmonic feel or mood to guide progression and voicing choices (e.g. 'dreamy', 'dark', 'uplifting').")],
    ) -> str:
        """Choose, voice and verify a chord progression in the requested key and mood."""
        return _START + dedent(f"""\
            Write a chord progression in {key} with a {mood} mood.

            1. Use gen_list_scales and gen_list_progressions to pick a scale and
               progression that fit. Use a root with an octave, such as C4. If the
               preset voicing suits the idea, use gen_emit_chord_progression. For
               custom voice leading, use gen_list_chord_qualities and gen_chord_notes
               to preview each voicing, then lay out a single piano_roll_add_notes call.
            2. Before writing, use channel_all and pattern_current to resolve the
               intended instrument and pattern where available, and pass them as
               channel and pattern. Read the target with piano_roll_read and use an empty destination or agree on an append
               position. Keep clear_first=false unless the user requests replacement.
            3. Write the selected chords in bars. Read back with piano_roll_read,
               checking actual pitches, starts and durations. Summarize the chords
               and voicings, including the target channel and pattern.
            """)

    @mcp.prompt(title="Hum to Melody")
    def hum_to_melody() -> str:
        """Record a hummed phrase, review its transcription and write it to the piano roll."""
        return _START + dedent("""\
            Turn my hummed phrase into editable piano-roll notes.

            1. Check piano_roll_status and transport_status. Use voice_list_devices
               to confirm the microphone and agree on duration and a start cue.
            2. Once I'm ready, call voice_record_and_transcribe in monophonic mode.
               Review note count, timing and confidence. If the capture is unusable,
               report the issue and ask for another take before editing.
            3. Open the intended piano roll (ui_open_piano_roll_for_channel) and
               check it with piano_roll_read. Use voice_notes_to_piano_roll with the current project BPM,
               the retained notes, and clear_first=false in an empty destination.
               Apply optional scale snapping or quantization only as agreed.
            4. Read piano_roll_read again. Compare note count, pitches and timing
               against the transcription and report the verified result.
            """)

    @mcp.prompt(title="Flip Audio to Drum & Bass")
    def flip_song_to_dnb(
        path: Annotated[str, Field(description="Filesystem path to the source audio file (WAV, MP3, FLAC, OGG) to remix.")],
    ) -> str:
        """Analyze an audio file and make a short Drum & Bass sketch in FL Studio."""
        return _START + dedent(f"""\
            Make a four-bar Drum & Bass sketch using this source audio file: `{path}`.

            1. Call audio_analyze on the source for tempo and key. Call
               gen_list_dnb_styles and choose a style that suits the source.
               Use 174 BPM unless I specify another target.
            2. Open a fresh piano roll (ui_open_piano_roll_for_channel on an unused
               pattern). Call piano_roll_read before editing. Call song_to_dnb_flip
               with the source as audio_path, the target BPM, style, dnb_bars=4 and
               clear_first=false. Pass drum_channel, bass_channel and melody_channel to separate the layers when desired.
            3. Use piano_roll_read to verify note count and timing. Read
               transport_status because the flip tool only uses BPM for timing
               conversion. If I want the whole project at that tempo, call
               transport_set_tempo and verify it with transport_status again.
            4. Report source key and BPM, target tempo, style, and the layers verified.
            """)

    @mcp.prompt(title="Review a Mix")
    def mix_check() -> str:
        """Diagnose levels, routing and effects before proposing any mix changes."""
        return _START + dedent("""\
            Review the current mix. Start with a read-only pass.

            1. Call mixer_diagnose with listen_seconds=8 and start_bar/end_bar for a specific section (it plays the song, holds
               each track's loudest peak and stops again). Its findings list
               clipping, headroom, routing, solo, bypass and fader problems, worst
               first, each with evidence and the tool call that fixes it.
            2. For context, use mixer_track_info and mixer_get_eq on the tracks
               involved and plugin_list_mixer_track for their effects. Ask about
               a rendered reference and use audio_compare_reference when both audio paths are available.
               Preview fader changes with mixer_gain_stage in dry_run mode.
            3. Present prioritized suggestions with exact tracks and values and get
               my agreement before changing anything. Apply approved fixes one at a
               time after mix_checkpoint_save (mixer_set_volume_db for levels in dB, plugin_set_param_value
               for effect settings in their own units), then run mixer_diagnose
               again to confirm the problem is gone.
            """)

    @mcp.prompt(title="Project Overview")
    def project_overview() -> str:
        """Summarize FL Studio's current project, routing and selection without edits."""
        return _START + dedent("""\
            Give me a read-only overview of the open FL Studio project.

            1. Use project_snapshot for metadata, transport, patterns, channels and active mixer tracks.
            2. Correlate channel routing, track activity and selection. Read fl://playlist for markers.
               If tools are filtered, use the corresponding fl:// resources.
            3. Report tempo, project size, selection and routing. Flag unavailable fields.
            """)
