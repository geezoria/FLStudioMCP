"""Client-selectable workflows for composing and inspecting FL Studio projects."""

from __future__ import annotations

from textwrap import dedent
from typing import Annotated

from mcp.server.mcpserver import MCPServer
from mcp.types import Completion, CompletionArgument, CompletionContext, PromptReference, ResourceTemplateReference
from pydantic import Field

_START = (
    "Start with fl_ping. All workflows below use native compact domain router calls "
    "(the default `compact` mode: e.g. `fl_mixer(action='diagnose')`, `fl_flp(action='tx_begin')`, "
    "`fl_flp(action='inspect_flp')`, `fl_flp(action='memory_get')`, `fl_piano_roll(action='read')`, "
    "`fl_compose(action='emit_chord_progression')`, `fl_audio(action='build_kit')`, "
    "`fl_project(action='snapshot')`). Flat tool names shown in parentheses remain supported "
    "whenever `FLMCP_TOOLSETS=all` (or the relevant group is enabled via `fl_enable_toolsets`). "
    "Non-discovery `fl_*` meta tools (`fl_setup`, `fl_job_*`, `fl_take_*`, `fl_history`, "
    "`fl_rollback`, `fl_session_console`) route through `fl_project` in default compact mode "
    "(e.g. `fl_project(action='setup', args={'action': 'check'})`). "
    "Audio-side `gen_*` and `song_*` tools (DnB flips, melody transcription) route through "
    "`fl_audio`, not `fl_compose`. Use `fl_search_tools` to find any action's `router`, "
    "`router_action`, and typed `args` schema, or call `<router>(action='help', args={'action': ...})` "
    "for full single-action help. If a required tool is unavailable, use `fl_list_toolsets` to inspect "
    "active groups. Follow the workflow using the available tools and report any step you could not verify.\n\n"
)

# --- Argument completions -------------------------------------------------------------------

MAX_COMPLETIONS = 20

_NOTES = ("C", "C#", "D", "Eb", "E", "F", "F#", "G", "Ab", "A", "Bb", "B")
KEYS: tuple[str, ...] = tuple(f"{note} {mode}" for mode in ("minor", "major") for note in _NOTES)
MOODS = ("dark", "dreamy", "uplifting", "melancholic", "aggressive", "chill", "euphoric", "cinematic")
TEMPLATES = (
    "pop_standard",
    "trap_banger",
    "uk_drill_banger",
    "house_club",
    "dnb_roller",
    "edm_festival",
    "amapiano",
    "afrobeats",
    "uk_garage",
    "melodic_techno",
    "rnb_neosoul",
    "phonk",
)
TARGET_LUFS = ("-14", "-11", "-9", "-8", "-6")
BPMS = ("90", "120", "124", "128", "140", "150", "174")
BARS = ("4", "8", "16", "32")
DRUM_GENRES = (
    "trap",
    "dark_trap",
    "uk_drill",
    "boom_bap",
    "house",
    "dnb",
    "lofi",
    "amapiano",
    "afrobeats",
    "uk_garage",
    "melodic_techno",
    "rnb_neosoul",
    "phonk",
    "drum_and_bass",
    "techno",
    "drill",
    "reggaeton",
    "dubstep",
    "breakbeat",
)
KIT_STYLES = (
    "trap",
    "dark_trap",
    "uk_drill",
    "boom_bap",
    "house",
    "dnb",
    "lofi",
    "amapiano",
    "afrobeats",
    "uk_garage",
    "melodic_techno",
    "rnb_neosoul",
    "phonk",
    "rnb",
    "pop",
    "techno",
)
VOCAL_STYLES = ("modern_pop", "rap_dry", "airy_rnb", "intimate_acoustic", "rock", "radio_podcast", "aggressive_trap")
PLATFORMS = ("spotify", "apple_music", "youtube", "club", "broadcast", "soundcloud")
STEMS_MODES = ("fast", "fl", "none")
SCRIPT_KINDS = ("vfx", "piano_roll")

_SKETCH_STYLES: frozenset[str] = frozenset({
    "dark_trap",
    "uk_drill",
    "trap",
    "boom_bap",
    "house",
    "dnb",
    "lofi",
    "amapiano",
    "afrobeats",
    "uk_garage",
    "melodic_techno",
    "rnb_neosoul",
    "phonk",
})
_GENRE_TO_SKETCH_STYLE: dict[str, str] = {
    "dark_trap": "dark_trap",
    "darktrap": "dark_trap",
    "dark": "dark_trap",
    "dubstep": "dark_trap",
    "trap": "trap",
    "drill": "uk_drill",
    "uk_drill": "uk_drill",
    "ukdrill": "uk_drill",
    "boom_bap": "boom_bap",
    "boombap": "boom_bap",
    "hip_hop": "boom_bap",
    "hiphop": "boom_bap",
    "lofi": "lofi",
    "lo_fi": "lofi",
    "lofi_hip_hop": "lofi",
    "lo_fi_hip_hop": "lofi",
    "chillhop": "lofi",
    "chill_hop": "lofi",
    "study_beats": "lofi",
    "amapiano": "amapiano",
    "ama_piano": "amapiano",
    "piano_house": "amapiano",
    "sa_house": "amapiano",
    "afrobeats": "afrobeats",
    "afrobeat": "afrobeats",
    "afro_beats": "afrobeats",
    "afro": "afrobeats",
    "afropop": "afrobeats",
    "afro_pop": "afrobeats",
    "uk_garage": "uk_garage",
    "ukgarage": "uk_garage",
    "ukg": "uk_garage",
    "garage": "uk_garage",
    "2step": "uk_garage",
    "2_step": "uk_garage",
    "two_step": "uk_garage",
    "speed_garage": "uk_garage",
    "melodic_techno": "melodic_techno",
    "melodictechno": "melodic_techno",
    "techno": "melodic_techno",
    "afterlife": "melodic_techno",
    "acid_techno": "melodic_techno",
    "melodic_house": "melodic_techno",
    "rnb_neosoul": "rnb_neosoul",
    "rnb": "rnb_neosoul",
    "r_n_b": "rnb_neosoul",
    "r_and_b": "rnb_neosoul",
    "r&b": "rnb_neosoul",
    "r_&_b": "rnb_neosoul",
    "neosoul": "rnb_neosoul",
    "neo_soul": "rnb_neosoul",
    "soul": "rnb_neosoul",
    "phonk": "phonk",
    "drift_phonk": "phonk",
    "driftphonk": "phonk",
    "memphis": "phonk",
    "memphis_phonk": "phonk",
    "cowbell_phonk": "phonk",
    "house": "house",
    "deep_house": "house",
    "tech_house": "house",
    "pop": "house",
    "reggaeton": "house",
    "edm": "house",
    "dnb": "dnb",
    "drum_and_bass": "dnb",
    "drum_n_bass": "dnb",
    "drum_&_bass": "dnb",
    "jungle": "dnb",
    "breakbeat": "dnb",
    "liquid": "dnb",
    "neurofunk": "dnb",
}


def _sketch_style_for_genre(genre: str) -> str:
    """Map any `make_beat` genre or alias to a valid `flp_sketch_beat` style."""
    norm = "_".join(
        part for part in (genre or "").strip().lower().replace("-", "_").replace(" ", "_").split("_") if part
    )
    if norm in _GENRE_TO_SKETCH_STYLE:
        return _GENRE_TO_SKETCH_STYLE[norm]
    if norm in _SKETCH_STYLES:
        return norm
    return "dark_trap"

# Per-prompt choices for arguments whose meaning depends on the prompt ("style" is a vocal style
# in vocal_production but a kit style in build_kit_workflow). Everything else falls back to _COMMON.
_PER_PROMPT: dict[str, dict[str, tuple[str, ...]]] = {
    "make_beat": {"genre": DRUM_GENRES},
    "build_kit_workflow": {"style": KIT_STYLES},
    "vocal_production": {"style": VOCAL_STYLES},
    "match_reference_mix": {"platform": PLATFORMS},
    "export_release_pack": {"platform": PLATFORMS, "stems_mode": STEMS_MODES},
    "create_fl_script": {"kind": SCRIPT_KINDS},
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
    "platform": PLATFORMS,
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
        genre: Annotated[str, Field(description="Target drum groove style or genre (e.g. 'dark_trap', 'uk_drill', 'trap', 'boom_bap', 'house', 'dnb', 'lofi', 'amapiano', 'afrobeats', 'uk_garage', 'melodic_techno', 'rnb_neosoul', 'phonk').")],
        bpm: Annotated[str, Field(description="Target project tempo in beats per minute (e.g. '112', '124', '140', '174').")],
        bars: Annotated[str, Field(description="Desired loop length in bars (e.g. '4', '8').")],
    ) -> str:
        """Build and verify a drum groove for a genre, tempo and loop length."""
        sketch_style = _sketch_style_for_genre(genre)
        return _START + dedent(f"""\
            Make a {genre} beat at {bpm} BPM for {bars} bars.

            1. Call `fl_transport(action="status")` and `fl_compose(action="list_drum_patterns")`.
               Choose the closest style and call `fl_channels(action="all")` to identify the
               kick, snare and hats by name. Ask for the intended drum channels if their
               mapping is ambiguous.
            2. If the controller bridge works, call `fl_patterns(action="create")` for a fresh
               named pattern and `fl_patterns(action="select")` with its returned index. Set
               the requested tempo with `fl_transport(action="set_tempo", args={{"bpm": {bpm}}})`
               if appropriate for the current project. Call
               `fl_compose(action="emit_drum_pattern_step_seq")` (flat: `gen_emit_drum_pattern_step_seq`)
               with the actual `channel_map`, the chosen style, one repeat per bar in 4/4, and
               the new pattern index.
            3. Call `fl_channels(action="get_step_sequence")` (flat: `channel_get_step_sequence`)
               for each written channel and `fl_transport(action="status")` to verify the steps
               and tempo. If using piano roll instead, open the piano roll of an empty drum
               instrument with a known MIDI map via `fl_project(action="open_piano_roll_for_channel")`,
               then call `fl_compose(action="emit_drum_pattern_notes")` with `step_bars=0.0625`
               for 16 steps per bar and `clear_first=false`. Read back with
               `fl_piano_roll(action="read")` and verify pitches and loop length.
            4. Report the pattern, style, tempo and verified drum parts. If the user wants to
               sculpt a drum synth or FX tone semantically, inspect its controls with
               `fl_plugins(action="semantic_map")` (flat: `plugin_semantic_map`) and shape them
               with `fl_plugins(action="shape_sound")` (flat: `plugin_shape_sound`). If the
               groove is ready to audition, offer to switch to Pattern mode via
               `fl_transport(action="set_loop_mode", args={{"mode": "pattern"}})`.

            Fast 1-call offline alternative (works even while FL Studio is closed): call
            `fl_flp(action="flp_sketch_beat", args={{"output_path": "<path.flp>", "style": {sketch_style!r}, "bpm": {bpm}, "bars": {bars}, "dry_run": false}})`
            to compile a complete beat project with synthesized one-shots, then audition it
            without closing FL via `fl_flp(action="flp_preview", args={{"path": "<path.flp>"}})`.
            """)

    @mcp.prompt(title="Write a Chord Progression")
    def write_chord_progression(
        key: Annotated[str, Field(description="Musical key and scale (e.g. 'A minor', 'F# minor', 'C major').")],
        mood: Annotated[str, Field(description="Harmonic feel or mood to guide progression and voicing choices (e.g. 'dreamy', 'dark', 'uplifting').")],
    ) -> str:
        """Choose, voice and verify a chord progression in the requested key and mood."""
        return _START + dedent(f"""\
            Write a chord progression in {key} with a {mood} mood.

            1. Call `fl_compose(action="list_scales")` and `fl_compose(action="list_progressions")`
               to pick a scale and progression that fit. Use a root with an octave, such as C4.
               If the preset voicing suits the idea, call
               `fl_compose(action="emit_chord_progression")` (flat: `gen_emit_chord_progression`).
               For custom voice leading, call `fl_compose(action="list_chord_qualities")` and
               `fl_compose(action="chord_notes")` to preview each voicing, then lay out a single
               `fl_piano_roll(action="add_notes")` call.
            2. Before writing, call `fl_channels(action="all")` and `fl_patterns(action="current")`
               to resolve the intended instrument and pattern where available, and pass them as
               `channel` and `pattern`. Read the target with `fl_piano_roll(action="read")`
               (flat: `piano_roll_read`) and use an empty destination or agree on an append
               position. Keep `clear_first=false` unless the user requests replacement.
            3. Write the selected chords in bars. Read back with `fl_piano_roll(action="read")`,
               checking actual pitches, starts and durations. Summarize the chords and voicings,
               including the target channel and pattern, and offer to sculpt the instrument tone
               semantically via `fl_plugins(action="semantic_map")` and
               `fl_plugins(action="shape_sound")` if desired.
            """)

    @mcp.prompt(title="Hum to Melody")
    def hum_to_melody() -> str:
        """Record a hummed phrase, review its transcription and write it to the piano roll."""
        return _START + dedent("""\
            Turn my hummed phrase into editable piano-roll notes.

            1. Call `fl_piano_roll(action="status")` and `fl_transport(action="status")`. Call
               `fl_audio(action="list_devices")` to confirm the microphone and agree on duration
               and a start cue.
            2. Once I'm ready, call `fl_audio(action="record_and_transcribe", args={"polyphonic": false})`
               (flat: `voice_record_and_transcribe`). Review note count, timing and confidence.
               If the capture is unusable, report the issue and ask for another take before editing.
            3. Open the intended piano roll with `fl_project(action="open_piano_roll_for_channel")`
               and check it with `fl_piano_roll(action="read")` (flat: `piano_roll_read`). Call
               `fl_audio(action="notes_to_piano_roll")` (flat: `voice_notes_to_piano_roll`) with
               the current project BPM, the retained notes, and `clear_first=false` in an empty
               destination. Apply optional scale snapping or quantization only as agreed.
            4. Call `fl_piano_roll(action="read")` again. Compare note count, pitches and timing
               against the transcription and report the verified result.
            """)

    @mcp.prompt(title="Flip Audio to Drum & Bass")
    def flip_song_to_dnb(
        path: Annotated[str, Field(description="Filesystem path to the source audio file (WAV, MP3, FLAC, OGG) to remix.")],
    ) -> str:
        """Analyze an audio file and make a short Drum & Bass sketch in FL Studio."""
        return _START + dedent(f"""\
            Make a four-bar Drum & Bass sketch using this source audio file: `{path}`.

            1. Call `fl_audio(action="analyze", args={{"path": {path!r}}})` (flat: `audio_analyze`)
               on the source for tempo and key. Call `fl_audio(action="list_dnb_styles")` and
               choose a style that suits the source. Use 174 BPM unless I specify another target.
            2. Open a fresh piano roll via `fl_project(action="open_piano_roll_for_channel")` on
               an unused pattern. Call `fl_piano_roll(action="read")` (flat: `piano_roll_read`)
               before editing. Call `fl_audio(action="to_dnb_flip")` (flat: `song_to_dnb_flip`)
               with `audio_path=<source>`, `target_bpm`, `dnb_style=<chosen style>`, `dnb_bars=4`
               and `clear_first=false`. Pass `drum_channel`, `bass_channel` and `melody_channel`
               to separate the layers when desired.
            3. Call `fl_piano_roll(action="read")` to verify note count and timing. Read
               `fl_transport(action="status")` because the flip tool only uses BPM for timing
               conversion. If I want the whole project at that tempo, call
               `fl_transport(action="set_tempo")` and verify it with `fl_transport(action="status")`
               again.
            4. Report source key and BPM, target tempo, style, and the layers verified.

            Offline alternative: if I want a ready-to-render project instead of a live sketch,
            call `fl_audio(action="remix_to_flp")` (flat: `audio_remix_to_flp`) on the source
            (4-stem separation, tempo-matched DnB layers) and give me the output `.flp` path
            to open and render in FL.
            """)

    @mcp.prompt(title="Review a Mix")
    def mix_check() -> str:
        """Diagnose levels, routing and effects before proposing any mix changes."""
        return _START + dedent("""\
            Review the current mix. Start with a read-only pass.

            0. Call `fl_flp(action="memory_get")` (flat: `project_memory_get`) first and respect
               any saved track roles, reference tracks, loudness targets or past mix decisions.
            1. Call `fl_mixer(action="diagnose", args={"listen_seconds": 8})` (flat: `mixer_diagnose`,
               adding `start_bar`/`end_bar` for a specific section — it plays the song, holds each
               track's loudest peak and stops again). Its findings list clipping, headroom,
               routing, solo, bypass and fader problems, worst first, each with evidence and the
               tool call that fixes it.
            2. For context, call `fl_mixer(action="track_info")` and `fl_mixer(action="get_eq")`
               on the tracks involved and `fl_plugins(action="list_mixer_track")` for their
               effects. Run `fl_mixer(action="critique_mix")` (flat: `mixer_critique_mix`, live
               or on a bounce) to flag sub-bass mono phase cancellation, groove pocket drift,
               tonal clashes, and arrangement dynamics. Ask about a rendered reference and call
               `fl_audio(action="compare_reference")` when both audio paths are available.
               Preview fader changes with `fl_mixer(action="gain_stage", args={"dry_run": true})`.
               When a bounce of the mix exists, call `fl_mixer(action="analyze_sections")`
               (flat: `mixer_analyze_sections`) on it to compare per-section loudness, dynamics
               and width and flag sections that sag or jump, and run
               `fl_audio(action="delivery_check")` (flat: `audio_delivery_check`) to check
               streaming/club LUFS and true-peak delivery compliance.
            3. Present prioritized suggestions with exact tracks and values and get my
               agreement before changing anything. Apply approved fixes one at a time after
               `fl_mixer(action="checkpoint_save")` (`fl_mixer(action="set_volume_db")` for levels
               in dB, `fl_plugins(action="semantic_map")` + `fl_plugins(action="shape_sound")`
               (flat: `plugin_semantic_map` + `plugin_shape_sound`) or
               `fl_plugins(action="set_param_value")` for semantic/exact effect settings), then
               run `fl_mixer(action="diagnose")` again to confirm the problem is gone. For tonal
               balance on the master, plan a step with `fl_mixer(action="fit_eq2_master")`
               (flat: `mixer_fit_eq2_master`) on a bounce (Fruity Parametric EQ 2 gains plus a
               limiter ceiling towards a genre or reference curve) and apply it only after I agree.
            4. Save the agreed decisions and targets with `fl_flp(action="memory_update")`.
            """)

    @mcp.prompt(title="Project Overview")
    def project_overview() -> str:
        """Summarize FL Studio's current project, routing and selection without edits."""
        return _START + dedent("""\
            Give me a read-only overview of the open FL Studio project.

            1. Call `fl_project(action="snapshot")` (flat: `project_snapshot`) for metadata,
               transport, patterns, channels and active mixer tracks.
            2. Correlate channel routing, track activity and selection. Read `fl://playlist`
               for markers. If tools are filtered, use the corresponding `fl://` resources.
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
            using `fl_flp` (flat equivalents remain supported if `FLMCP_TOOLSETS=all`).

            1. Call `fl_flp(action="memory_get", args={{"flp_path": {project_path!r}}})`
               (flat: `project_memory_get`) for this project and respect saved track roles,
               preferences and past decisions. Check Live <-> Disk sync first (use
               `fl_flp(action="sync_handoff")` with `mode="save_and_prepare"` if FL has unsaved
               edits), then call `fl_flp(action="inspect_flp", args={{"path": {project_path!r}}})`
               to map patterns, channels, playlist tracks, clips and markers before planning.
            2. Call `fl_flp(action="tx_begin", args={{"project_path": {project_path!r}}})`
               (flat: `project_tx_begin`) on the project. If the change needs real instrument or
               FX sounds, find them with `fl_plugins(action="patch_mine_search")`
               (flat: `plugin_patch_mine_search`; run `fl_plugins(action="patch_mine_index")`
               once first if the index is missing) and graft the chosen presets in the queued
               operations.
            3. Queue each structural edit (clips, markers, grafted synths or FX chains,
               automation clips — including rhythmic `curve_preset` presets such as
               `sidechain_duck`, `buildup_sweep`, or `trance_gate`) with
               `fl_flp(action="tx_queue")` (flat: `project_tx_queue`).
               Keep the plan small and named.
            4. Call `fl_flp(action="tx_preview", args={{"tx_id": <tx_id>}})`
               (flat: `project_tx_preview`) and show me the planned diff: added/moved clips,
               markers, channels and any warnings. Wait for my explicit confirmation. If I
               decline, call `fl_flp(action="tx_abort", args={{"tx_id": <tx_id>}})` and stop.
            5. After I confirm, call `fl_flp(action="tx_commit", args={{"tx_id": <tx_id>}})`
               (flat: `project_tx_commit`). Optionally audition the updated file offline without
               closing FL via `fl_flp(action="flp_preview", args={{"path": {project_path!r}}})`.
               Report the new version id and output path, coordinate
               reloading the updated `.flp` back into FL with `fl_flp(action="sync_handoff")`
               (`mode="reload_after_edit"`, then `mode="mark_reloaded"` after manual File > Recent
               files reload on Windows), and mention `fl_flp(action="versions")`,
               `fl_flp(action="version_diff")` and `fl_flp(action="version_rollback")` for
               comparing or undoing it.
            6. Save the goal, what changed and the version id with
               `fl_flp(action="memory_update")` (flat: `project_memory_update`).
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

            1. Call `fl_flp(action="memory_get")` (flat: `project_memory_get`) and respect any
               saved loudness targets, reference tracks or mastering decisions.
            2. Run `fl_mixer(action="diagnose")` (flat: `mixer_diagnose`) first. Fix clipping,
               routing or headroom problems it reports (with my agreement) before touching the
               master chain.
            3. Measure the mix live with `fl_mixer(action="listen")` (flat: `mixer_listen`) and
               audit sub phase, pocket, and tonal clashes with `fl_mixer(action="critique_mix")`.
               Render or bounce it, then compare song sections with
               `fl_mixer(action="analyze_sections")` (flat: `mixer_analyze_sections`; pass the
               reference as `reference_path`) so the drop and quieter parts are judged fairly.
            4. Call `fl_mixer(action="checkpoint_save")`, then plan one closed-loop step with
               `fl_mixer(action="fit_eq2_master")` (flat: `mixer_fit_eq2_master`) on the bounce,
               targeting the reference (or use `fl_mixer(action="auto_match_reference")`,
               flat: `mixer_auto_match_reference`, for EQ plus loudness). Present the proposed EQ
               bands and limiter ceiling and get my agreement before applying them. Repeat
               bounce -> fit -> apply in small steps until it converges.
            5. Verify with `fl_audio(action="loudness_report")` (flat: `audio_loudness_report`)
               and `fl_audio(action="delivery_check")` (flat: `audio_delivery_check`) on a render
               (or `fl_mixer(action="listen")` live): integrated LUFS near {target_lufs}, true peak
               at or below -1 dBTP, platform delivery checks passing, and no new clipping. Roll back
               with `fl_mixer(action="checkpoint_restore")` if it got worse.
            6. Save the target, reference and final settings with
               `fl_flp(action="memory_update")` (flat: `project_memory_update`).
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
        key_json = f', "key": {key!r}' if key else ""
        track_stripped = track.strip()
        track_arg = track_stripped if track_stripped.isdigit() and int(track_stripped) > 0 else "<int>"
        return _START + dedent(f"""\
            Run a {style} vocal production pass on mixer track `{track}`.{key_line}

            1. Call `fl_flp(action="memory_get")` (flat: `project_memory_get`) and respect saved
               track roles, vocal preferences and past mix decisions. If `{track}` is a track name
               rather than a 1-based integer insert index, resolve it to its integer 1-based insert
               index first via `fl_mixer(action="all_tracks")` (flat: `mixer_all_tracks`) or
               `fl_project(action="snapshot")` (flat: `project_snapshot`); then call
               `fl_mixer(action="track_info", args={{"track": {track_arg}}})` (flat:
               `mixer_track_info(track={track_arg})`) to confirm it is the vocal (ask me if the
               name or routing is ambiguous).
            2. Call `fl_mixer(action="checkpoint_save")`. Then call
               `fl_mixer(action="vocal_chain", args={{"track": {track_arg}, "style": {style!r}{key_json}, "dry_run": true}})`
               (flat: `mixer_vocal_chain(track={track_arg}, style={style!r}{key_arg}, dry_run=true)`)
               using that integer insert index. Show me the planned stages (cleanup EQ,
               compression, de-essing, tone, space sends) with their exact settings and wait for
               my confirmation. If I decline, stop here.
            3. After I confirm, call
               `fl_mixer(action="vocal_chain", args={{"track": {track_arg}, "style": {style!r}{key_json}, "dry_run": false}})`
               (flat: `mixer_vocal_chain(track={track_arg}, style={style!r}{key_arg}, dry_run=false)`)
               to apply it, then read the slots back with `fl_plugins(action="list_mixer_track")`.
            4. Call `fl_mixer(action="vocal_balance", args={{"vocal_track": {track_arg}}})`
               (flat: `mixer_vocal_balance`, a read-only measurement tool; pass
               `vocal_track={track_arg}` for live capture or audio paths offline) to measure the
               vocal against the instrumental and report the recommended dB shift. Present the
               suggested move for approval, then apply the approved dB shift with
               `fl_mixer(action="set_volume_db")` (flat: `mixer_set_volume_db`).
            5. A/B the result with `fl_mixer(action="listen")` (flat: `mixer_listen`): one pass
               with the new chain and one after `fl_mixer(action="checkpoint_restore")` (or with
               the chain bypassed), then report the loudness, peak and balance differences.
               Restore the version I prefer.
            6. Save the vocal style, chain, final level and my decisions with
               `fl_flp(action="memory_update")` (flat: `project_memory_update`).
            """)

    @mcp.prompt(title="Build a Custom Drum & 808 Kit")
    def build_kit_workflow(
        style: Annotated[str, Field(description="Kit style that picks the drum and 808 sounds (e.g. 'trap', 'dark_trap', 'uk_drill', 'boom_bap', 'house', 'dnb', 'lofi', 'amapiano', 'afrobeats', 'uk_garage', 'melodic_techno', 'rnb_neosoul', 'phonk').")] = "trap",
        key: Annotated[str, Field(description="Song key to tune the 808 and tonal hits to (e.g. 'F minor', 'C# minor'); empty to keep the default tuning.")] = "",
        project_path: Annotated[str, Field(description="Optional filesystem path to the saved FL Studio project (`.flp`) to stage the kit into; empty to resolve or ask for the open project's saved `.flp` path.")] = "",
    ) -> str:
        """Synthesize a drum and 808 kit, audition it, then commit it to the project as one transaction."""
        key_text = f" tuned to {key}" if key else ""
        key_arg = f", key={key!r}" if key else ""
        key_json = f', "key": {key!r}' if key else ""
        if project_path:
            target_text = f"for saved project `{project_path}`"
            step1_path = f"Use `{project_path}` as the target `.flp` path."
            proj_arg = f"project_path={project_path!r}"
            proj_json = f'"project_path": {project_path!r}'
        else:
            target_text = "for the open project"
            step1_path = "Identify the project's saved `.flp` path first (ask me to save the project if it has none yet) so you can pass it as `project_path`."
            proj_arg = "project_path=<saved .flp path>"
            proj_json = '"project_path": "<saved .flp path>"'
        return _START + dedent(f"""\
            Build a custom {style} drum and 808 kit{key_text} {target_text}.

            1. Call `fl_flp(action="memory_get")` (flat: `project_memory_get`) and respect saved
               sound preferences, key and tempo. {step1_path}
            2. Call `fl_audio(action="build_kit", args={{"style": {style!r}{key_json}, {proj_json}, "preview_wav": true}})`
               (flat: `audio_build_kit` with `style={style!r}{key_arg}, {proj_arg}` and
               `preview_wav=true`; passing `project_path` is required so it stages an offline
               transaction with a real top-level `tx_id` without writing the `.flp`). It
               synthesizes the one-shots, renders a preview WAV and returns the staged top-level
               `tx_id` plus a planned mixer FX chain.
            3. Give me the preview WAV path to audition, and call
               `fl_flp(action="tx_preview", args={{"tx_id": <tx_id>}})` (flat: `project_tx_preview`)
               with the returned top-level `tx_id` so I can see the channels, pattern and any
               warnings. Wait for my explicit approval. If I want changes, abort with
               `fl_flp(action="tx_abort", args={{"tx_id": <tx_id>}})` and rebuild with adjusted
               options; if I decline, abort.
            4. After I approve, call `fl_flp(action="tx_commit", args={{"tx_id": <tx_id>, "reopen": true}})`
               (flat: `project_tx_commit with reopen=true`) so FL Studio loads the committed
               project (or use `fl_flp(action="sync_handoff")` to coordinate reload and
               `mark_reloaded` if FL is running on Windows). Report the version id and output path.
            5. Once FL has reopened the project, apply each entry of the `live_fx_plan` from
               `fl_audio(action="build_kit")` (flat: Step 2's `audio_build_kit` result, not from
               `fl_flp(action="tx_commit")` / `project_tx_commit`) via
               `fl_mixer(action="apply_chain")` and verify the slots with
               `fl_plugins(action="list_mixer_track")`. Optionally refine the 808 or drum bus
               tone semantically via `fl_plugins(action="semantic_map")` and
               `fl_plugins(action="shape_sound")`. Then save the kit style and key with
               `fl_flp(action="memory_update")`.
            """)

    @mcp.prompt(title="Arrange Song from Reference")
    def arrange_from_reference(
        project_path: Annotated[str, Field(description="Filesystem path to the saved FL Studio project (`.flp`) to arrange offline in a transaction.")],
        reference_path: Annotated[str, Field(description="Optional filesystem path to a reference song (WAV, MP3, FLAC, OGG) whose section structure to follow; empty to use the template alone.")] = "",
        template: Annotated[str, Field(description="Arrangement blueprint to use when no reference is given, or to fill gaps (e.g. 'pop_standard', 'trap_banger', 'uk_drill_banger', 'house_club', 'dnb_roller', 'edm_festival', 'amapiano', 'afrobeats', 'uk_garage', 'melodic_techno', 'rnb_neosoul', 'phonk').")] = "pop_standard",
    ) -> str:
        """Lay out a full song arrangement from a reference or blueprint as one previewed FLP transaction."""
        if reference_path:
            step1 = dedent(f"""                1. Call `fl_audio(action="extract_structure", args={{"audio_path": {reference_path!r}}})`
                   (flat: `audio_extract_structure`) on the reference `{reference_path}` for its
                   sections (intro, verse, build, drop...), bar lengths and energy curve.
                   Summarize them for me before arranging.""")
            source = f"the structure of `{reference_path}` (fall back to the {template} template for gaps)"
        else:
            step1 = dedent(f"""                1. No reference was given: use the {template} blueprint. Summarize its
                   sections and bar lengths for me before arranging.""")
            source = f"the {template} template"
        ref_json = f', "reference_path": {reference_path!r}' if reference_path else ""
        return _START + step1 + "\n" + dedent(f"""            2. Call `fl_flp(action="memory_get", args={{"flp_path": {project_path!r}}})` and
               `fl_flp(action="inspect_flp", args={{"path": {project_path!r}}})` to map the
               existing patterns and playlist tracks. Then call
               `fl_flp(action="arrange_song", args={{"project_path": {project_path!r}{ref_json}, "template": {template!r}}})`
               (flat: `project_arrange_song`) on `{project_path}` following {source}. It stages
               the arrangement as an offline transaction and returns its `tx_id`.
            3. Review the energy curve in the Session Console (`fl_project(action="session_console")`)
               with me and call `fl_flp(action="tx_preview", args={{"tx_id": <tx_id>}})`
               (flat: `project_tx_preview`) with the `tx_id` to show the planned clips, markers
               and warnings. Wait for my explicit confirmation; if I decline, call
               `fl_flp(action="tx_abort", args={{"tx_id": <tx_id>}})` and stop.
            4. After I confirm, call `fl_flp(action="tx_commit", args={{"tx_id": <tx_id>, "reopen": true}})`
               (flat: `project_tx_commit with reopen=true`) and use `fl_flp(action="sync_handoff")`
               with `mode="reload_after_edit"` / `"mark_reloaded"` if manual reload is needed on
               Windows. Report the new version id and output path, and mention
               `fl_flp(action="version_diff")` and `fl_flp(action="version_rollback")`.
            5. Save the template, reference and section plan with `fl_flp(action="memory_update")`.
            """)

    @mcp.prompt(title="Setup & Troubleshoot FL Studio")
    def first_run_setup() -> str:
        """Check and repair the FL Studio connection, then confirm which capabilities are available."""
        return _START + dedent("""\
            Set up fLMCP with FL Studio and fix anything that stops it working.

            1. Call `fl_ping`. Report the FL Studio version, bridge version and protocol,
               or the error and hint if the bridge does not answer.
            2. Call `fl_project(action='setup', args={'action': 'check'})` (flat: `fl_setup`
               with `action='check'`). Summarize each finding (bridge script installed,
               controller assigned, MIDI wake port, one FL running) in plain language.
            3. If anything fails, explain what `fl_project(action='setup', args={'action': 'fix'})`
               (flat: `fl_setup` with `action='fix'`) will change, ask me first, then run it.
               Some fixes need FL Studio closed or restarted; tell me exactly when to close and
               start it again.
            4. Call fl_ping again (and optionally run
               `fl_project(action="setup", args={"action": "self_test", "test_audio_loopback": true})`
               to verify the live end-to-end chain and audio loopback) and report the capabilities
               it lists. If audio tools (loudness, live listening, reference matching, stems) are
               unavailable, explain that they need the optional [audio] extra:
               `pip install "flmcp-studio[audio]"` (or `uvx --from "flmcp-studio[audio]" flmcp`,
               or the full-audio Claude Desktop bundle), then restart the MCP client.
            5. End with the next step I can try, such as the Make a Beat prompt or launching the
               standalone live Session Console with `flmcp console`.
            """)

    @mcp.prompt(title="Match Mix to a Reference")
    def match_reference_mix(
        reference_path: Annotated[str, Field(description="Filesystem path to the reference audio file (WAV, MP3, FLAC, OGG) whose tonal balance, stereo width and loudness to match.")],
        platform: Annotated[str, Field(description="Target streaming or delivery platform for compliance checks (e.g. 'spotify', 'apple_music', 'youtube', 'club', 'broadcast', 'soundcloud').")] = "spotify",
        project_path: Annotated[str, Field(description="Optional filesystem path to a saved `.flp` project to analyze offline; leave empty to capture the live FL Studio mix via loopback.")] = "",
    ) -> str:
        """Compare a live or offline mix against a reference, apply safe bounded EQ moves, and A/B in Session Console."""
        proj = project_path.strip()
        if proj:
            source_desc = f"saved project `{proj}` offline"
            match_args = f'{{"reference_path": {reference_path!r}, "flp_path": {proj!r}, "platform": {platform!r}}}'
            mem_call = f'`fl_flp(action="memory_get", args={{"flp_path": {proj!r}}})`'
            source_note = (
                "This runs 100% offline with track-aware recommendations (or omit `flp_path` "
                "to capture live FL Studio loopback audio when FL is open)."
            )
        else:
            source_desc = "the live FL Studio mix (via loopback capture)"
            match_args = f'{{"reference_path": {reference_path!r}, "platform": {platform!r}}}'
            mem_call = '`fl_flp(action="memory_get")`'
            source_note = (
                "Leave `flp_path`/`mix_path` omitted for live FL loopback capture, or pass "
                "`flp_path` for an offline `.flp` / `mix_path` for a rendered WAV."
            )
        return _START + dedent(f"""\
            Match {source_desc} against reference `{reference_path}` for `{platform}` delivery.

            1. Call {mem_call} (flat: `project_memory_get`) first and respect any saved track
               roles, loudness targets or reference decisions.
            2. Run 1-call `fl_mixer(action="match_reference", args={match_args})` (flat:
               `mixer_match_reference`). {source_note}
               Report the calibrated `match_score` (0..100), 7-band spectral and stereo-width
               deltas, mono sub safety, `{platform}` LUFS/true-peak compliance, and the
               prioritized EQ recommendations.
            3. Before editing FL's mixer, save a rollback checkpoint with
               `fl_mixer(action="checkpoint_save")`. Preview safe bounded Master Parametric EQ 2
               or 3-band Track EQ convergence with `dry_run=True` first:
               - Master EQ2 / limiter plan: `fl_mixer(action="fit_eq2_master", args={{"reference_path": {reference_path!r}, "dry_run": true}})`
                 or `fl_mixer(action="converge_mix", args={{"reference_path": {reference_path!r}, "dry_run": true}})`
               - Targeted per-track 3-band Track EQ: inspect with `fl_mixer(action="get_eq")`
                 and propose bounded `fl_mixer(action="set_eq_band")` moves (<= 4 dB per step).
               Present the exact proposed bands and dB deltas and wait for my explicit
               confirmation before applying (`dry_run=False`).
            4. After applying the approved moves, re-run `fl_mixer(action="match_reference")` to
               verify score convergence and zero clipping. Open the Session Console via
               `fl_project(action="session_console")` so I can A/B audition the processed mix
               against the saved checkpoint (`fl_mixer(action="checkpoint_restore")` rolls back
               instantly if the prior mix sounded better).
            5. Save the reference path, `{platform}` target, and final match score with
               `fl_flp(action="memory_update")`.
            """)

    @mcp.prompt(title="Export Release Delivery Pack")
    def export_release_pack(
        flp_path: Annotated[str, Field(description="Filesystem path to the saved FL Studio project (`.flp`) to package for release, label or beat-lease delivery.")],
        output_dir: Annotated[str, Field(description="Destination folder where Master WAV, Stems ZIP, Type-1 MIDI pack, JSON report and Markdown certificate will be written.")],
        platform: Annotated[str, Field(description="Primary target delivery platform for the 6-platform BS.1770 compliance certificate (e.g. 'spotify', 'apple_music', 'youtube', 'club', 'broadcast', 'soundcloud').")] = "spotify",
        stems_mode: Annotated[str, Field(description="Stem export mode: 'fast' (offline headless preview stems), 'fl' (1:1 FL Studio CLI trackout stems via stems_renderer='fl' while FL is closed), or 'none' (skip stems).")] = "fast",
    ) -> str:
        """Preview and export Master WAV, Stems ZIP, Type-1 MIDI pack and 6-platform BS.1770 delivery certificate."""
        mode = (stems_mode or "fast").strip().lower()
        if mode == "fl":
            stems_args = ', "include_stems": true, "stems_renderer": "fl", "renderer": "fl"'
            stems_note = (
                "Requested `stems_mode='fl'`: passes `stems_renderer=\"fl\"` (and `renderer=\"fl\"`) "
                "for 1:1 FL Studio CLI trackout stems with full plugin/FX fidelity. Ensure "
                "interactive FL Studio is closed before committing `dry_run=False`."
            )
        elif mode == "none":
            stems_args = ', "include_stems": false'
            stems_note = (
                "Requested `stems_mode='none'`: skips stem export (`include_stems=false`). "
                "If 1:1 FL Studio trackout stems are needed later, re-run with "
                "`include_stems=true` and `stems_renderer=\"fl\"` (with FL Studio closed)."
            )
        else:
            stems_args = ', "include_stems": true'
            stems_note = (
                "Using fast offline preview stems (`stems_mode='fast'`, works even while FL Studio "
                "is open). Whenever 1:1 FL Studio trackout stems (including third-party VSTs and "
                "full mixer FX chains) are required, pass `stems_renderer=\"fl\"` (with FL closed)."
            )
        preview_args = (
            f'{{"flp_path": {flp_path!r}, "output_dir": {output_dir!r}, '
            f'"platform": {platform!r}{stems_args}, "dry_run": true}}'
        )
        write_args = (
            f'{{"flp_path": {flp_path!r}, "output_dir": {output_dir!r}, '
            f'"platform": {platform!r}{stems_args}, "dry_run": false}}'
        )
        return _START + dedent(f"""\
            Export a release delivery pack for `{flp_path}` into `{output_dir}` targeting
            `{platform}` (`stems_mode={mode!r}`).

            1. Call `fl_flp(action="sync_status", args={{"flp_path": {flp_path!r}}})` and
               `fl_flp(action="inspect_flp", args={{"path": {flp_path!r}}})` to confirm the saved
               project is up to date on disk and verify its tempo, channels, and mixer tracks.
            2. Preview the complete bundle first with `dry_run=True` (never writes files):
               `fl_flp(action="delivery_pack", args={preview_args})`
               (canonical: `export_delivery_pack`, flat: `project_export_delivery_pack`).
               {stems_note}
               Show me the planned manifest (Master WAV, Stems ZIP, Type-1 MIDI pack,
               `DELIVERY_REPORT.json`, and 6-platform BS.1770 `DELIVERY_CERTIFICATE.md`) plus
               any warnings, and wait for my explicit confirmation before writing.
            3. After I confirm, execute the atomic export with `dry_run=False`:
               `fl_flp(action="delivery_pack", args={write_args})`.
               This writes the Master WAV (+ optional MP3), per-track Stems ZIP, Type-1 full
               arrangement + per-channel MIDI pack (`midi/*.mid`), `DELIVERY_REPORT.json`, and
               the 6-platform BS.1770 Certificate (Spotify, Apple Music, YouTube, Club, Broadcast,
               SoundCloud).
            4. Report the exported file paths, integrated LUFS, true peak (dBTP), and per-platform
               compliance status from the certificate, then log the release export in
               `fl_flp(action="memory_update")`.
            """)

    @mcp.prompt(title="Create FL Studio 2026 Script")
    def create_fl_script(
        goal: Annotated[str, Field(description="Musical or control behavior the FL Studio 2026 script should perform (e.g. 'Euclidean polyrhythm arp', '808 bass slide generator', 'sidechain LFO controller').")],
        kind: Annotated[str, Field(description="FL Studio script runtime: 'vfx' for Patcher VFX Script (`.fst` preset) or 'piano_roll' for Piano Roll script (`.pyscript`).")] = "vfx",
    ) -> str:
        """Design, AST-validate, offline-simulate and install an FL Studio 2026 VFX or Piano Roll script."""
        norm_kind = "piano_roll" if (kind or "").strip().lower() in ("piano_roll", "pr", "pyscript") else "vfx"
        if norm_kind == "vfx":
            artifact_desc = "binary Patcher VFX Script `.fst` preset (`Plugin presets/Effects/VFX Script`)"
            load_hint = "Load it in FL Studio 2026 via Patcher -> VFX Script -> preset browser."
            router_hint = "`fl_piano_roll` (or its convenient `fl_plugins` VFX passthrough alias)"
        else:
            artifact_desc = "Piano Roll `.pyscript` file (`Piano roll scripts`)"
            load_hint = "Run it in FL Studio 2026 via Piano Roll -> Tools -> Scripting."
            router_hint = "`fl_piano_roll` (or `fl_plugins` passthrough alias)"
        return _START + dedent(f"""\
            Build and verify an FL Studio 2026 `{norm_kind}` script for: {goal}.

            Use FL Studio 2026 Script Studio through {router_hint} (flat tools: `fl_script_list`,
            `fl_script_generate`, `fl_script_install`).

            1. Inspect available curated templates and already-installed scripts:
               `fl_piano_roll(action="script_list", args={{"kind": {norm_kind!r}}})`
               (or `fl_plugins(action="script_list", args={{"kind": {norm_kind!r}}})`).
               Pick a matching `template_id` to customize or plan clean custom Python code if no
               template fits.
            2. Generate, AST-sandbox-validate, and deterministically simulate offline:
               `fl_piano_roll(action="script_generate", args={{"kind": {norm_kind!r}, "simulate": true, ...}})`
               (or `fl_plugins(action="script_generate", args={{"kind": {norm_kind!r}, "simulate": true, ...}})`),
               passing either `template_id` + `params`/`custom_name` or custom `code`.
               Verify `validation.ok == true` (zero forbidden imports/calls) and
               `simulation.ok == true`, and summarize the simulated `ScriptDialog` controls and
               emitted voices/notes.
            3. Preview installation safely with `dry_run=True` first (no files written):
               `fl_piano_roll(action="script_install", args={{"name": "<ScriptName>", "kind": {norm_kind!r}, "dry_run": true, ...}})`
               (or `fl_plugins(action="script_install", ...)`).
               Show the planned {artifact_desc} destination path and byte size, and wait for my
               explicit confirmation before writing.
            4. After I confirm, re-run `script_install` with `dry_run=False` to write the
               {artifact_desc} atomically. {load_hint}
            """)
