"""Client-selectable workflows for composing and inspecting FL Studio projects."""

from __future__ import annotations

from textwrap import dedent
from typing import Annotated

from mcp.server.mcpserver import MCPServer
from mcp.types import Completion, CompletionArgument, CompletionContext, PromptReference, ResourceTemplateReference
from pydantic import Field

_START = (
    "Start with fl_ping. In the default `compact` mode, call the matching domain router "
    "(e.g. fl_mixer, fl_piano_roll, fl_compose, fl_flp, fl_project) using the short action name from "
    "its `enum` (strip the domain prefix, e.g. `mixer_diagnose` -> `fl_mixer(action='diagnose')`). "
    "Offline `.flp` inspection, compilation, transactions, versions, project memory and Style DNA "
    "route through `fl_flp` in compact mode (e.g. `fl_flp(action='inspect_flp')`, "
    "`fl_flp(action='tx_begin')`, `fl_flp(action='memory_get')`). "
    "Non-discovery `fl_*` meta tools (`fl_setup`, `fl_job_*`, `fl_take_*`, `fl_history`, "
    "`fl_rollback`, `fl_session_console`) route through `fl_project` in default compact mode "
    "(e.g. `fl_project(action='setup', args={'action': 'check'})`). "
    "Audio-side `gen_*` and `song_*` tools (DnB flips, melody transcription) route through "
    "fl_audio, not fl_compose: fl_search_tools reports each tool's `router`, `router_action` and `args`. "
    "Use fl_search_tools / fl_enable_toolsets to inspect or load flat typed tools. "
    "If a required tool is unavailable, use fl_list_toolsets to inspect active groups. "
    "Follow the workflow using the available tools and report any step you could not verify.\n\n"
)

# --- Argument completions -------------------------------------------------------------------

MAX_COMPLETIONS = 20

_NOTES = ("C", "C#", "D", "Eb", "E", "F", "F#", "G", "Ab", "A", "Bb", "B")
KEYS: tuple[str, ...] = tuple(f"{note} {mode}" for mode in ("minor", "major") for note in _NOTES)
MOODS = ("dark", "dreamy", "uplifting", "melancholic", "aggressive", "chill", "euphoric", "cinematic")
TEMPLATES = ("pop_standard", "trap_banger", "house_club", "dnb_roller", "edm_festival")
TARGET_LUFS = ("-14", "-11", "-9", "-8", "-6")
BPMS = ("90", "120", "124", "128", "140", "150", "174")
BARS = ("4", "8", "16", "32")
DRUM_GENRES = ("trap", "house", "boom_bap", "drum_and_bass", "techno", "drill", "lofi", "reggaeton",
               "afrobeats", "uk_garage", "dubstep", "breakbeat")
KIT_STYLES = ("trap", "dark_trap", "house", "dnb", "boom_bap", "rnb", "pop", "techno")
VOCAL_STYLES = ("modern_pop", "rap_dry", "airy_rnb", "radio_podcast", "aggressive_trap")

# Per-prompt choices for arguments whose meaning depends on the prompt ("style" is a vocal style
# in vocal_production but a kit style in build_kit_workflow). Everything else falls back to _COMMON.
_PER_PROMPT: dict[str, dict[str, tuple[str, ...]]] = {
    "make_beat": {"genre": DRUM_GENRES},
    "build_kit_workflow": {"style": KIT_STYLES},
    "vocal_production": {"style": VOCAL_STYLES},
}
_COMMON: dict[str, tuple[str, ...]] = {
    "genre": DRUM_GENRES,
    "style": KIT_STYLES,
    "key": KEYS,
    "mood": MOODS,
    "template": TEMPLATES,
    "target_lufs": TARGET_LUFS,
    "bpm": BPMS,
    "bars": BARS,
}


def complete_prompt_argument(prompt: str, argument: str, value: str) -> Completion:
    """Suggest values for one prompt argument, filtered by the partial ``value`` (case-insensitive).

    Prefix matches come first, then substring matches, in the order of the choice list. Unknown
    arguments (paths, free text) return no suggestions.
    """
    choices = _PER_PROMPT.get(prompt, {}).get(argument) or _COMMON.get(argument, ())
    needle = (value or "").strip().lower()
    if needle:
        prefix = [c for c in choices if c.lower().startswith(needle)]
        rest = [c for c in choices if needle in c.lower() and c not in prefix]
        matches = prefix + rest
    else:
        matches = list(choices)
    return Completion(
        values=matches[:MAX_COMPLETIONS],
        total=len(matches),
        has_more=len(matches) > MAX_COMPLETIONS,
    )


def register(mcp: MCPServer) -> None:
    @mcp.completion()
    async def _complete(
        ref: PromptReference | ResourceTemplateReference,
        argument: CompletionArgument,
        context: CompletionContext | None,
    ) -> Completion | None:
        if not isinstance(ref, PromptReference):
            return None
        return complete_prompt_argument(ref.name, argument.name, argument.value)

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
               user wants to sculpt a drum synth or FX tone semantically, inspect
               its controls with plugin_semantic_map and shape them with
               plugin_shape_sound. If the groove is ready to audition, offer to
               switch to Pattern mode.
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
               and voicings, including the target channel and pattern, and offer to
               sculpt the instrument tone semantically via plugin_semantic_map and
               plugin_shape_sound if desired.
            """)

    @mcp.prompt(title="Hum to Melody")
    def hum_to_melody() -> str:
        """Record a hummed phrase, review its transcription and write it to the piano roll."""
        return _START + dedent("""\
            Turn my hummed phrase into editable piano-roll notes.

            1. Check piano_roll_status and transport_status. Use voice_list_devices
               to confirm the microphone and agree on duration and a start cue.
            2. Once I'm ready, call voice_record_and_transcribe with polyphonic=false.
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
               with audio_path=<source>, target_bpm, dnb_style=<chosen style>, dnb_bars=4
               and clear_first=false. Pass drum_channel, bass_channel and melody_channel to separate the layers when desired.
            3. Use piano_roll_read to verify note count and timing. Read
               transport_status because the flip tool only uses BPM for timing
               conversion. If I want the whole project at that tempo, call
               transport_set_tempo and verify it with transport_status again.
            4. Report source key and BPM, target tempo, style, and the layers verified.

            Offline alternative: if I want a ready-to-render project instead of a live
            sketch, call audio_remix_to_flp on the source (4-stem separation, tempo-matched
            DnB layers) and give me the output `.flp` path to open and render in FL.
            """)

    @mcp.prompt(title="Review a Mix")
    def mix_check() -> str:
        """Diagnose levels, routing and effects before proposing any mix changes."""
        return _START + dedent("""\
            Review the current mix. Start with a read-only pass.

            0. Call project_memory_get first and respect any saved track roles,
               reference tracks, loudness targets or past mix decisions.
            1. Call mixer_diagnose with listen_seconds=8 and start_bar/end_bar for a specific section (it plays the song, holds
               each track's loudest peak and stops again). Its findings list
               clipping, headroom, routing, solo, bypass and fader problems, worst
               first, each with evidence and the tool call that fixes it.
            2. For context, use mixer_track_info and mixer_get_eq on the tracks
               involved and plugin_list_mixer_track for their effects. Run
               mixer_critique_mix (live or on a bounce) to flag sub-bass mono phase
               cancellation, groove pocket drift, tonal clashes, and arrangement
               dynamics. Ask about a rendered reference and use
               audio_compare_reference when both audio paths are available.
               Preview fader changes with mixer_gain_stage in dry_run mode. When a
               bounce of the mix exists, use mixer_analyze_sections on it to compare
               per-section loudness, dynamics and width and flag sections that sag or jump.
            3. Present prioritized suggestions with exact tracks and values and get
               my agreement before changing anything. Apply approved fixes one at a
               time after mix_checkpoint_save (mixer_set_volume_db for levels in dB,
               plugin_semantic_map + plugin_shape_sound or plugin_set_param_value
               for semantic/exact effect settings), then run mixer_diagnose
               again to confirm the problem is gone. For tonal balance on the master,
               plan a step with mixer_fit_eq2_master on a bounce (Fruity Parametric EQ 2
               gains plus a limiter ceiling towards a genre or reference curve) and
               apply it only after I agree.
            4. Save the agreed decisions and targets with project_memory_update.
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

    @mcp.prompt(title="Version-Safe Arrangement Edit")
    def version_safe_arrange(
        project_path: Annotated[str, Field(description="Filesystem path to the saved FL Studio project (`.flp`) to edit offline in a transaction.")],
        goal: Annotated[str, Field(description="Arrangement change to make (e.g. 'add drop variation and markers', 'extend the intro by 8 bars').")] = "add drop variation and markers",
    ) -> str:
        """Plan an offline arrangement edit as one previewed, versioned FLP transaction."""
        return _START + dedent(f"""\
            Edit the saved project `{project_path}` to {goal}, as one reversible transaction
            (in default compact mode, these offline `.flp` actions route through `fl_flp`).

            1. Call project_memory_get for this project and respect saved track roles,
               preferences and past decisions. Check Live <-> Disk sync first (use
               fl_flp(action="sync_handoff") with mode="save_and_prepare" if FL has
               unsaved edits), then call project_inspect_flp to map patterns,
               channels, playlist tracks, clips and markers before planning.
            2. Call project_tx_begin on the project. If the change needs real instrument
               or FX sounds, find them with plugin_patch_mine_search (run
               plugin_patch_mine_index once first if the index is missing) and graft
               the chosen presets in the queued operations.
            3. Queue each structural edit (clips, markers, grafted synths or FX chains,
               automation clips) with project_tx_queue. Keep the plan small and named.
            4. Call project_tx_preview and show me the planned diff: added/moved clips,
               markers, channels and any warnings. Wait for my explicit confirmation.
               If I decline, call project_tx_abort and stop.
            5. After I confirm, call project_tx_commit. Report the new version id and
               output path, coordinate reloading the updated `.flp` back into FL with
               fl_flp(action="sync_handoff") (mode="reload_after_edit", then
               mode="mark_reloaded" after manual File > Recent files reload on
               Windows), and mention project_versions, project_version_diff and
               project_version_rollback for comparing or undoing it.
            6. Save the goal, what changed and the version id with project_memory_update.
            """)

    @mcp.prompt(title="Master to a Reference")
    def master_to_reference(
        reference_path: Annotated[str, Field(description="Filesystem path to the reference audio file (WAV, MP3, FLAC, OGG) whose tonal balance and loudness to match.")],
        target_lufs: Annotated[str, Field(description="Target integrated loudness in LUFS for the master (e.g. '-14.0' for streaming, '-9.0' for club).")] = "-14.0",
    ) -> str:
        """Match the master bus to a reference track and verify loudness, one approved step at a time."""
        return _START + dedent(f"""\
            Master the current project towards the reference `{reference_path}` at
            {target_lufs} LUFS integrated.

            1. Call project_memory_get and respect any saved loudness targets,
               reference tracks or mastering decisions.
            2. Run mixer_diagnose first. Fix clipping, routing or headroom problems it
               reports (with my agreement) before touching the master chain.
            3. Measure the mix live with mixer_listen and audit sub phase, pocket,
               and tonal clashes with mixer_critique_mix. Render or bounce it, then
               compare song sections with mixer_analyze_sections (pass the reference
               as reference_path) so the drop and quieter parts are judged fairly.
            4. Call mix_checkpoint_save, then plan one closed-loop step with
               mixer_fit_eq2_master on the bounce, targeting the reference (or use
               mixer_auto_match_reference for EQ plus loudness). Present the proposed
               EQ bands and limiter ceiling and get my agreement before applying them.
               Repeat bounce -> fit -> apply in small steps until it converges.
            5. Verify with audio_loudness_report on a render (or mixer_listen live):
               integrated LUFS near {target_lufs}, true peak at or below -1 dBTP, and no
               new clipping. Roll back with mix_checkpoint_restore if it got worse.
            6. Save the target, reference and final settings with project_memory_update.
            """)

    @mcp.prompt(title="Vocal Production Pass")
    def vocal_production(
        track: Annotated[str, Field(description="Mixer track holding the lead vocal: its 1-based insert number (e.g. '3') or its name (e.g. 'Lead Vox').")],
        style: Annotated[str, Field(description="Vocal production style for the chain (e.g. 'modern_pop', 'rap_dry', 'airy_rnb', 'radio_podcast', 'aggressive_trap').")] = "modern_pop",
        key: Annotated[str, Field(description="Song key for pitch-aware processing such as tuning (e.g. 'A minor', 'F# minor'); empty to skip.")] = "",
    ) -> str:
        """Preview, apply and balance a vocal chain on one mixer track, with an A/B check."""
        key_line = f" The song is in {key}; pass it to any key-aware stage (tuning)." if key else ""
        key_arg = f", key={key!r}" if key else ""
        track_stripped = track.strip()
        track_arg = track_stripped if track_stripped.isdigit() and int(track_stripped) > 0 else "<int>"
        return _START + dedent(f"""\
            Run a {style} vocal production pass on mixer track `{track}`.{key_line}

            1. Call project_memory_get and respect saved track roles, vocal preferences
               and past mix decisions. If `{track}` is a track name rather than a 1-based
               integer insert index, resolve it to its integer 1-based insert index first
               via mixer_all_tracks or project_snapshot; then call mixer_track_info(track={track_arg})
               to confirm it is the vocal (ask me if the name or routing is ambiguous).
            2. Call mix_checkpoint_save. Then call mixer_vocal_chain(track={track_arg},
               style={style!r}{key_arg}, dry_run=true) using that integer insert index.
               Show me the planned stages (cleanup EQ, compression, de-essing, tone, space
               sends) with their exact settings and wait for my confirmation. If I decline,
               stop here.
            3. After I confirm, call mixer_vocal_chain(track={track_arg}, style={style!r}{key_arg},
               dry_run=false) to apply it, then read the slots back with
               plugin_list_mixer_track.
            4. Call mixer_vocal_balance (a read-only measurement tool; pass
               vocal_track={track_arg} for live capture or audio paths offline) to measure
               the vocal against the instrumental and report the recommended dB shift.
               Present the suggested move for approval, then apply the approved dB shift
               with mixer_set_volume_db.
            5. A/B the result with mixer_listen: one pass with the new chain and one after
               mix_checkpoint_restore (or with the chain bypassed), then report the
               loudness, peak and balance differences. Restore the version I prefer.
            6. Save the vocal style, chain, final level and my decisions with
               project_memory_update.
            """)

    @mcp.prompt(title="Build a Custom Drum & 808 Kit")
    def build_kit_workflow(
        style: Annotated[str, Field(description="Kit style that picks the drum and 808 sounds (e.g. 'trap', 'dark_trap', 'boom_bap', 'house', 'dnb').")] = "trap",
        key: Annotated[str, Field(description="Song key to tune the 808 and tonal hits to (e.g. 'F minor', 'C# minor'); empty to keep the default tuning.")] = "",
        project_path: Annotated[str, Field(description="Optional filesystem path to the saved FL Studio project (`.flp`) to stage the kit into; empty to resolve or ask for the open project's saved `.flp` path.")] = "",
    ) -> str:
        """Synthesize a drum and 808 kit, audition it, then commit it to the project as one transaction."""
        key_text = f" tuned to {key}" if key else ""
        key_arg = f", key={key!r}" if key else ""
        if project_path:
            target_text = f"for saved project `{project_path}`"
            step1_path = f"Use `{project_path}` as the target `.flp` path."
            proj_arg = f"project_path={project_path!r}"
        else:
            target_text = "for the open project"
            step1_path = "Identify the project's saved `.flp` path first (ask me to save the project if it has none yet) so you can pass it as `project_path`."
            proj_arg = "project_path=<saved .flp path>"
        return _START + dedent(f"""\
            Build a custom {style} drum and 808 kit{key_text} {target_text}.

            1. Call project_memory_get and respect saved sound preferences, key and tempo.
               {step1_path}
            2. Call audio_build_kit with style={style!r}{key_arg}, {proj_arg} and
               preview_wav=true (passing `project_path` is required so it stages an offline
               transaction with a real `tx_id` without writing the `.flp`). It synthesizes
               the one-shots, renders a preview WAV and returns the staged `tx_id` plus
               a planned mixer FX chain.
            3. Give me the preview WAV path to audition, and call project_tx_preview with
               the returned tx_id so I can see the channels, pattern and any warnings.
               Wait for my explicit approval. If I want changes, abort with
               project_tx_abort and rebuild with adjusted options; if I decline, abort.
            4. After I approve, call project_tx_commit with reopen=true so FL Studio loads
               the committed project (or use fl_flp(action="sync_handoff") to
               coordinate reload and mark_reloaded if FL is running on Windows).
               Report the version id and output path.
            5. Once FL has reopened the project, apply each entry of the `live_fx_plan`
               from Step 2's `audio_build_kit` result (mixer_apply_chain calls — not from
               `project_tx_commit`) and verify the slots with plugin_list_mixer_track.
               Optionally refine the 808 or drum bus tone semantically via
               plugin_semantic_map and plugin_shape_sound.
               Then save the kit style and key with project_memory_update.
            """)

    @mcp.prompt(title="Arrange Song from Reference")
    def arrange_from_reference(
        project_path: Annotated[str, Field(description="Filesystem path to the saved FL Studio project (`.flp`) to arrange offline in a transaction.")],
        reference_path: Annotated[str, Field(description="Optional filesystem path to a reference song (WAV, MP3, FLAC, OGG) whose section structure to follow; empty to use the template alone.")] = "",
        template: Annotated[str, Field(description="Arrangement blueprint to use when no reference is given, or to fill gaps (e.g. 'pop_standard', 'trap_banger', 'house_club', 'dnb_roller', 'edm_festival').")] = "pop_standard",
    ) -> str:
        """Lay out a full song arrangement from a reference or blueprint as one previewed FLP transaction."""
        if reference_path:
            step1 = dedent(f"""                1. Call audio_extract_structure on the reference `{reference_path}` for its
                   sections (intro, verse, build, drop...), bar lengths and energy curve.
                   Summarize them for me before arranging.""")
            source = f"the structure of `{reference_path}` (fall back to the {template} template for gaps)"
        else:
            step1 = dedent(f"""                1. No reference was given: use the {template} blueprint. Summarize its
                   sections and bar lengths for me before arranging.""")
            source = f"the {template} template"
        return _START + step1 + "\n" + dedent(f"""            2. Call project_memory_get for `{project_path}` and project_inspect_flp to map
               the existing patterns and playlist tracks (in compact mode, route offline `.flp`,
               transaction, version and memory actions through `fl_flp`). Then call project_arrange_song on
               `{project_path}` following {source}. It stages the arrangement as an offline
               transaction and returns its tx_id.
            3. Review the energy curve in the Session Console (fl_session_console) with me
               and call project_tx_preview with the tx_id to show the planned clips,
               markers and warnings. Wait for my explicit confirmation; if I decline,
               call project_tx_abort and stop.
            4. After I confirm, call project_tx_commit with reopen=true (and use
               fl_flp(action="sync_handoff") with mode="reload_after_edit" /
               "mark_reloaded" if manual reload is needed on Windows). Report the new
               version id and output path, and mention project_version_diff and
               project_version_rollback.
            5. Save the template, reference and section plan with project_memory_update.
            """)

    @mcp.prompt(title="Setup & Troubleshoot FL Studio")
    def first_run_setup() -> str:
        """Check and repair the FL Studio connection, then confirm which capabilities are available."""
        return _START + dedent("""\
            Set up fLMCP with FL Studio and fix anything that stops it working.

            1. Call fl_ping. Report the FL Studio version, bridge version and protocol,
               or the error and hint if the bridge does not answer.
            2. Call fl_setup with action='check' (in default compact mode:
               `fl_project(action='setup', args={'action': 'check'})`). Summarize each
               finding (bridge script installed, controller assigned, MIDI wake port,
               one FL running) in plain language.
            3. If anything fails, explain what fl_setup with action='fix' (in compact
               mode: `fl_project(action='setup', args={'action': 'fix'})`) will change,
               ask me first, then run it. Some fixes need FL Studio closed or restarted;
               tell me exactly when to close and start it again.
            4. Call fl_ping again (and optionally run `fl_setup` with `action='self_test'`,
               compact: `fl_project(action='setup', args={'action': 'self_test', 'test_audio_loopback': True})`,
               to verify the live end-to-end chain and audio loopback) and report the capabilities it lists. If audio tools
               (loudness, live listening, reference matching, stems) are unavailable,
               explain that they need the optional [audio] extra:
               `pip install "flmcp-studio[audio]"` (or `uvx --with "flmcp-studio[audio]" flmcp`,
               or the full-audio Claude Desktop bundle), then restart the MCP client.
            5. End with the next step I can try, such as the Make a Beat prompt.
            """)
