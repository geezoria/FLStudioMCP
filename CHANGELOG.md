# Changelog

All notable changes to fLMCP are documented here. This project adheres to
[Semantic Versioning](https://semver.org/).

## [Unreleased]

## [2.1.0] — 2026-12-31

After updating, run `flmcp install` and restart FL Studio: this release has a new bridge.

### Added

- `fl_ping(include_notes=False)` keeps diagnostics and cached piano-roll metadata without sending the exported note list. Existing calls still include the notes.
- **Instruments load into the open project on Windows (`channel_load_instrument`, `fl_handoff.py`).** The tool takes an instrument or preset name from FL's Plugin database, or a path to an instrument `.fst`, and adds it to the Channel Rack as a new last channel. It can also name the channel and route it to a mixer track. FL's scripting API has no call for this. Running `FL64.exe <file>` while FL is open passes the file to the running FL, and fLMCP confirms the new channel through the bridge. Checked on FL 26.2.3 with stock plugins and presets. Effect presets are refused, because FL would put them on the selected mixer track.
- **Saved projects open in the running FL on Windows (`project_sync_handoff(mode="reload_after_edit")` and the `flp_*` reopen options).** Until now this needed FL closed or *File > Recent files* by hand. It refuses while FL has unsaved changes, records, shows a dialog or runs twice, and it never answers *Yes* to FL's "Save changes?" question.
- **Extensions: groups of tools that are off until you ask for them (`EXTENSIONS` in `tools/_toolsets.py`).** No preset turns one on, not even `all`, and while it is off its tools aren't listed or searched and none of its code runs. Turn one on with `flmcp install --with <name>`, `FLMCP_TOOLSETS=compact,<name>` or `fl_enable_toolsets`. The default surface stays at 15 tools.
- **The Jam: make a track together with your AI, part by part (`flmcp jam`, extension `dnb`).** A page on your own computer (`dnb/jam_server.py`, `dnb/ui/`) and the agent's tools work on the same track:
  - The page loops any section, turns layers up, down and off, compares versions and undoes every change. It records humming, mouth beats and growls from the microphone, shows and plays the notes it heard, and lets you correct them. A song dropped on it gives its tempo, key, chords and tune, and the parts worth building on.
  - Songs are read with two small open networks that run in numpy (`dnb/beats.py`, `dnb/chords.py`), downloaded with the first song and checked by their hash. They hear 4/4 and 3/4 and bars that are cut short. On 888 labelled GTZAN clips the bar lines are right in 80 % (50 % before), and chords on GuitarSet in 84 % of the time. Key, beats per bar, half or double time and the first beat can be corrected on the page or with `dnb_listen(correct=...)`. Without the networks it still works, less precisely.
  - A track can sing. A recorded voice, or the voice of a song, is pinned to the beat (`dnb/singing.py`) and becomes a hook, a shout and chops; the track takes its key. Taking a song apart uses `audio-separator` (extra `[stems]`, or one click on the page, about 3 GB), which is never installed unasked.
  - *Find the sound*, *More like this* and *Three other takes* look for a sound or a part by ear, in rounds. What you pick is kept in `taste.json` in the tracks' folder and steers later offers, with something different always among them. The page shows it, and you can edit it or switch it off.
  - A finished track can be the reference: both play the same moment equally loud, and the differences come with changes to apply.
  - `dnb_listen` turns a recording or a song into a `theme`: melody, chords, bass line, beat or growl in the track's tempo and key.
  - `dnb_jam` opens the page and tells the agent what is new: notes left on a part, takes, picks. With `wait_s` it listens for the next note.
  - `dnb_jam_change` changes the track, or offers up to six versions to choose from by ear. It measures what changed before and after.
  - `flmcp jam --wait` prints the next note as JSON, for agents that can run a command in the background.
- **Drum & bass track builder (`dnb/`, `tools/dnb.py`, extension `dnb`).** Seven tools around one JSON track spec:
  - `dnb_idea` writes an original track from a style (`jump_up`, `ragga`, `roller`, `foghorn`), a seed, a key and a form. Its drops are drums, a sub riff and one bass that answers it, with silence between the hits; pads, horn calls and voices play around them. `reroll` changes single parts, `words` makes the bass talk, `sounds` says whether vocal shots from the library FL Studio installs may play. `theme` builds the track on a melody, chords, a bass line, a beat or a voice you bring. `second` says what the second drop does (`bass first`, `half time`, `false start`, `rolling`, `same`), and fills and turns don't repeat within a track.
  - `dnb_preview` mixes a spec in about half a minute without FL Studio, measures every section and says what to change: balance, loudness, punch, and drops that never rest (`gaps_db`). A later build reuses its sounds.
  - `dnb_build` turns a spec into a finished FL project and opens it: drums, sub, basses, pads, voices and effects on Sampler channels (synthesized, or samples and instruments from FL's library), named patterns, playlist, sidechain and filter automation, buses, sends and a mastered mixer made of FL's own effects. Rebuilding renders only the changed sounds and keeps a copy of a project you edited in FL.
  - `dnb_analyze` writes a finished track down as a spec: tempo, key, sections, drum patterns, sub line, growl rhythm, chords and levels. With separated `stems` the growls and shouts copy the rhythm and the movement of the reference's voices.
  - `dnb_compare` measures a preview or a render against a reference by section and band and returns `changes` for the next build.
  - `dnb_sound` renders one sound. A growl can copy the movement of a recording or of the microphone.
  - `dnb_release` finishes a track: a club master, a quieter one for streaming, an MP3, an instrumental and stems. It measures the finished files and lists anything that would get them sent back.
- **Mixer chains in real units (`fx_states.py`, `mixer_chains` of `project_flp_build`).** A track can take a list such as `[{"plugin": "Fruity Limiter", "params": {"gain_db": 3}}]` instead of a preset file. Covers eleven stock effects.
- **Volume envelopes for offline Sampler channels (`envelope` in `channels`).** Attack, hold, decay and release in ms, sustain 0..1.
- **`project_undo` and `project_redo` report `history_moved`.** `False` means FL's history didn't move, usually because nothing was left to undo or redo.

### Changed

- **Faster monophonic voice and melody transcription (`pitch_tracking.py`, `voice_to_midi.py`).** The search for the most likely pitch path skips jumps that pYIN rules out. It uses about 8x less CPU, which makes pitch tracking as a whole about 5x cheaper, and finds the same notes.
- **Faster path checks (`path_guard.py`).** The resolved list of sensitive locations is reused until the home folder, the environment or any folder or link on the way to them changes, instead of being resolved from disk on every guarded path. A guarded path takes about 8-14x less CPU. What is blocked stays the same.
- **Faster factory preset lookups (`factory_patches.py`, `flp_builder.py`, `midi_to_flp.py`).** Ranked preset lists are cached until the plugin's preset folders change, and the new `list_factory_presets_multi` answers several queries about one plugin with a single check of the disk. The preset search behind beat sketches and MIDI-to-FLP uses about 8x less CPU once warm and picks the same presets.
- Browsing a group skips keyword indexing. Keyword searches reuse stems while building the index and skip scoring absent words.
- Large MCP replies keep structured data and the full JSON text, with less whitespace in the generated text copy.
- DnB mixdowns use smaller temporary buffers. Jam comparisons measure the requested sections and skip the unused whole-song report.
- Offline previews compute the meters they display while still reading the complete WAV. Synthesized saws use fractional cycles and stereo power reductions need less scratch space.
- Mixer checkpoints read up to four plugin parameter pages per wake and reject partial captures or changed plugin names.
- FLP and MIDI readers size their buffers to the file and still enforce the byte limit if the file grows.
- DnB mastering reduces true peaks across channels and oversampling phases in place, keeping the same filter and ceiling.
- The Jam transcribes pitched takes with bounded FFT scratch space and vectorized pitch transitions. The saved take format and pitch selection rules are unchanged.
- Tool search uses the requested Playlist, Mixer or Channel Rack when ranking similar actions such as muting, renaming or listing tracks.
- EQ 2 master fitting reads both stock effects in a single batch after finding their slots. Partial pages still use targeted reads, and writes and verification stay separate.

### Fixed

- **An older DnB project keeps its own sounds.** Building a track again rewrote `kit/sub.wav` and the others in place, so a project you had changed in FL and kept aside started to play the new sounds. Each rendered sound is now a file of its own (`sub-1a2b3c4d5e6f.wav`) that never changes, and the ones a project was built with are never cleaned up.
- **Notes that turn out empty no longer empty the pattern.** A transcription or a filter that left no notes still cleared the Piano Roll. Nothing is touched now and the tool says so. `piano_roll_clear` still empties a pattern on purpose.
- **Keeping a take throws the others away last (`fl_take_keep`).** Their patterns were cleared before FL had taken the winner. Now the winner is selected, restored or committed first. When that fails, the other takes stay, and keeping the take again finishes the job.
- **`project_save_as` no longer reports a save before you confirm it.** FL only opens its dialog, so the result says `awaiting_user`, and the suggested file isn't recorded as saved.
- **`mixer_auto_unmask` stops when it can't trust what it heard.** A silent track counted as no overlap, and a solo that FL didn't take back went unmentioned. It now names the silent track or the stuck solo and leaves the EQ alone. `mixer_converge_mix` stops at a stuck solo too.
- **`channel_load_instrument` doesn't guess between two new channels.** When something else adds a channel during the load, it asks you to check instead of renaming the wrong one.
- **Notes go to the channel you named while the Piano Roll is open.** Selecting a channel doesn't move an open Piano Roll in FL, so notes for a second channel landed in the first. The bridge now opens the Piano Roll for the channel itself.
- **Keeping a take reports where it was logged.** The decision was written to project memory, but the result warned that it couldn't be logged and left out `memory_path`.
- **A render that timed out says so.** When the stopped FL still held its file, `project_render` reported a Windows file error in place of the timeout.
- **Audio tools no longer fail at random with "The handle is invalid" on a busy Windows PC.** Python 3.12.0 to 3.13.3 has a bug in the WMI query behind `platform.machine()`, which `soundfile` calls when it loads. When WMI answered too late, Python closed a handle that Windows needs to load DLLs, and SciPy didn't import until the server restarted. fLMCP now keeps `platform` off WMI on these versions.
- **FL no longer crashes when a tool runs while a project or a plugin is loading (`_must_wait` in the bridge).** On Windows FL runs the bridge on its MIDI input thread, and reading a channel that the UI thread is still loading took FL down. Commands now wait until FL is ready. If that takes too long, or FL shows a dialog, the error says that the command did not run and names the dialog.
- **Undo works while a plugin window has the focus.** A plugin with its own undo history, such as Sytrus, took the undo meant for the project. The bridge now moves the focus out of the plugin first.
- **Rolling back an action undoes all of its steps (`action_journal.py`).** Tools that make several FL undo steps report `undo_steps`, and the rollback undoes that many. It reports a failure when FL's history didn't move, where it used to claim success.
- **Sync status recognizes projects that have a song title (`project_sync.py`).** FL's window title shows the title from Project info instead of the file name, so such a project was reported as `different_project`.
- **Channel `volume_db` in built projects and the preview's channel levels match FL.** Both treated channel volume as linear gain. Measured against FL's own render, channels follow an exponential curve.
- **Built projects no longer open FL's Song info window.**
- **`project_render` starts FL again when it crashes during a render.** FL 26.2.3 now and then crashes in its own audio engine on a project it renders fine the next time. The result's `note` says that it happened.
- **`project_render` no longer hangs on a message box.** The command-line FL waits for a click when it shows one, for example about a trial plugin. fLMCP now closes it and reports its text in `note`.
- **The save hand-off checks FL's real unsaved-changes flag and the file on disk.** It called a bridge action that doesn't exist. It now returns `save_not_detected` when the save didn't change the file.
- **Lost action journal entries on macOS (`state_store.py`).** When several fLMCP processes wrote to the journal at once, one could misjudge whether the disk ignores letter case, because another process replaced the file during the check. It then used a different lock from the others and could overwrite their entries. The check now looks at folders, which aren't replaced.
- **The Session Console starts at once on Macs with slow reverse DNS.** Its local web server looked up the computer's full name first, which could take 35 s.
- Returning to a better audition leaves later manual changes alone on knobs the next proposals did not touch. Refresh the bridge to protect changes on EQ bands that FL refused before writing during a full mix.
- Automatic sound design keeps the actual settings heard in FL, including stepped controls. Sound design and variations skip recovery writes for unpublished or confirmed cancelled commands. Refresh the bridge to also skip edits rejected inside FL before the setter runs and to recover when reading an untouched control throws. Recovery checks the full patch for linked changes and identifies the backup if verification fails.
- Patch snapshots preserve the normalized values FL supplied. Restoring a patch or morphing between identical settings no longer rounds down a step on controls such as Pitcher's Correction Speed. Existing snapshots retain their saved precision.
- Adapters with gaps in parameter numbering can save and restore mixer checkpoints and full patches, including unmapped controls. Semantic edits verify the right address and automatic recovery skips unrelated value getters. Direct-only readers can still scan and save patches. Both `idx` and `index` work with inline or separately reported counts, including on limiter pages beyond 512 controls.
- Adapters that report a page `count` can explicitly decline a separate count request, including through the protocol 2 bridge. Verified edits show the actual `display` text. FX names ending in spaces survive checkpoint capture and Master limiter checks.
- Full mix convergence checks the entire Master limiter layout before adjusting the ceiling, including unrelated labels beyond the semantic search window. It requires an exact match when restoring that ceiling and reports failed recovery.
- Automatic full-mix recovery leaves unrelated manual changes in place, including edits made while a limiter check fails. It restores only controls the run tried to change and reports any remaining differences from the checkpoint.
- Refresh the bridge to recover those controls even if a different effect becomes unreadable. A track rejected before a fader, pan or stereo edit no longer triggers an unintended write during recovery.
- The vocal chain checks Pitcher values on a second FL callback before enabling the stage. An ignored edit or a changed plugin no longer counts as verified. Refresh the bridge for the in-callback identity checks.
- Sound design checks the complete parameter order across the first audition, including controls that had no assigned role. A changed layout stops the edit before it creates a backup or an undo entry.
- Plugin edits and backups reject unreadable or out-of-range normalized values before changing controls. Restore checks saved patches and mixer checkpoints too. A changed parameter count after an acknowledged edit now prevents verification.
- Sound design compares the original unrounded values of mapped controls after the first audition. A small manual change now stops the edit before it can overwrite the adjustment.
- Display-unit edits check plugin identity and control labels before probing or restoring. A failed search attempts to restore the previous normalized value. If that fails, the error identifies both failures. Refresh the bridge for these safeguards.
- On FL 26.2, setting a built-in mixer EQ band in Hz no longer probes the frequency extremes. A delayed read could leave a band at 10 or 16,000 Hz. Refresh the bridge to pick up the fix.
- A locked audition file no longer masks an interrupted edit or its recovery snapshot. Missing recordings at note-off produce a warning for each failed capture.
- Semantic sound shaping reads back normalized controls after FL acknowledges a write. It reports quantization and display warnings separately and never retries a setter after an uncertain read.
- Mastering retries a flagged dB or Hz display failure once per affected plugin page. A missing EQ level, incomplete frequency and gain pair, or unreadable limiter display now stops the fit before a write. Older adapters may omit the displays on a flat band at the verified 0 dB position.
- Refresh the bridge for strict FX slot discovery during mastering. Both single and iterative fits stop if the EQ or limiter slot changes between measurement and application.
- Changing a display format no longer blocks shaping or generating variations. The backup check compares full-precision normalized values, and missing audition attachments now appear in warnings.
- A failed audition or plugin layout check after an edit now reports acknowledged writes and the recovery snapshot. The client can distinguish a rejected reset from a completed one.
- Plugin snapshots and rollback keep working when a control's numeric value is readable but its display text fails. If a failed variation cannot be rolled back, the error identifies the saved baseline and both failures.
- A normalized parameter write now keeps its acknowledgement if the plugin fails to format the display text. Patch restores report a warning and continue. Actual write or identity failures still stop later batches.
- Patch writes count only confirmed changes. Failed batches distinguish rejected, unconfirmed and unsent controls.
- Failed or interrupted variation recording cleans up its own temporary WAVs while preserving registered takes and explicit output destinations.
- Mixer checkpoints reject unlinked FX controls before they can be stored as a bypass or zero gain. Restore rejects out-of-range values in older snapshots.
- Long patch restores recheck controls between batches. The refreshed bridge also checks the intended FX slot or parameter just before writing. Auditions and variations reject a plugin change during the final capture.
- The updated FL bridge refuses to save a mixer checkpoint when it cannot read the FX rack reliably. A temporary slot read failure can no longer make an existing effect look like a new one to bypass on restore.
- Bridge installation keeps the file-copy receipt and reports incomplete MIDI setup with recovery steps when a port or controller assignment fails.
- Patch snapshots read values and control labels together. Cached mappings check live labels in pages of 128 and incomplete reads fail instead of substituting zero. Restore and morph require a plugin name and check the live parameter order against new snapshots. Existing named snapshots remain readable.
- Sound design and variations recheck control positions across auditions and before rollback. Failed sound shaping cleans its temporary recordings. A failed design backup now stops the edit.
- Compact named targets wake idle FL sessions and include inserts whose names start with "Insert ". Two names in one call share a single lookup.
- FLP commits refuse edits another client added during confirmation. A rollback to `head` uses the version shown in the confirmation.
- Declining an FLP commit or restricting its allowed folders leaves interrupted version history untouched. The confirmation shows the version that recovery would produce.
- Piano Roll replacements prepare the whole score before clearing and restore native notes if insertion fails.
- Direct MCP calls reject unknown argument names before running. A typo such as `filter` instead of `filters` can no longer broaden a Piano Roll edit to the entire score.

## [2.0.0] — 2026-12-20

Major Production Intelligence release delivering **291 flat capabilities** behind **15 compact tools** (`95.07%` schema reduction), **10 live resources**, **15 guided prompts**, **FLBench 100/100 (20 categories)**, and **AgentEval 30/30** — verified across **Windows 11 (`FL Studio 26.2 [build 5858]`, `183/183` live checks)** and **Apple Silicon macOS (`OsxFL 26.2.1`, `3,395/3,395` pytest with `0` warnings)**, plus a 3-provider multi-lens production hardening pass.

### Added

- **Instant Headless `.flp` Audio Preview Engine (`flp_preview.py`, `project_flp_preview`).** Streaming, chunked, topologically ordered offline `.flp` audio renderer with sample/WavPack (`.wv`) playback, `ev 234` automation & `ev 227` tempo-map evaluation (including `/8` and `/16` FL clock scaling), sidechain ducking, 4× oversampled true-peak limiter, per-track stems, optional Pedalboard VST3/AU hosting, and automated audio auditing — rendering 120-bar 19-track projects in `< 115 MB` heap with `0` folded tracks.
- **Closed-Loop Audio-Guided Sound Design & Multi-Track Mix Convergence (`closed_loop_sound.py`, `closed_loop_mix.py`, `plugin_design_to_target`, `mixer_converge_mix`).** Iterative acoustic convergence with 1/3-octave spectral peakiness, non-regression rollback, 6 EDM/DnB plugin profiles, and offline 7-D target plans when `dry_run=True` without a live FL bridge.
- **Neural Audio Intelligence 2.0 (`sample_library.py`, `stem_separation.py`, `stem_transcription.py`, `voice_to_midi.py`, `drum_transcribe.py`).** 40-D L2-normalized float32 BLOB Crate Digger 2.0 (`~20 ms` queries across 20,000 samples, `1.0` opaque recall@5/MRR/NDCG), BS-Roformer/Demucs/STFT sub-160 Hz kick-pass DSP stems (`+5.38 dB` mean SI-SDR), anti-aliased multi-stem bass/chord/groove transcription, dynamic-contrast & legato-aware voice-to-MIDI with exact `.fsc` tick export, offline `song_to_dnb_flip`, and full-span `audio_remix_to_flp`.
- **FL Studio 2026 VFX & Piano-Roll Script Studio, Remote HTTP Auth & Session Console 3.0 (`fl_script_studio.py`, `http_auth.py`, `console_server.py`, `assets/session_console.{html,css,js}`).** 18 curated FL 2026 `flvfx`/Piano Roll templates with bit-exact `.fst` binary builder (`89/89` factory VFX parity), isolated `-I` sandbox simulation, bearer/cookie/HMAC HTTP auth, `< 150 B` 5 Hz delta `event: meters` SSE, live DAW transport/save/undo controls, red `DIVERGED` sync banner with two-click confirmation, keyboard-accessible `#ab-waveform` slider, and `61/61` Node.js DOM tests.
- **Real-Musician Composition, Odd-Meter FL Clock Law & Offline Mixer Surgery (`flp_builder.py`, `midi_to_flp.py`, `flp_automation.py`, `tools/generators.py`, `song_arranger.py`).** Verified FL `ev 18` clock-scaling law (`FLhd.ppq = ppq * 4 // ts_den`, `<= 0.9 ms` exact on real Windows `FL64.exe` and Apple Silicon `OsxFL 26.2.1` across `5/4`, `7/8`, `6/8`, `12/8`, and `7/8` `ev 227` tempo changes), rhythmic automation curve presets (`sidechain_duck`, `trance_gate`, `lfo_pump`, `buildup_sweep`, `vocal_throw`), orchestral taxonomy/section buses/headroom, dynamic 500-insert FL 2026 mixers, offline `set_mixer_tracks` (rename/volume/pan/stereo/mute), and Studio Beat Sketch 2.0 (`project_flp_sketch_beat`).
- **FLBench 100/100 (20 Categories) & AgentEval 30/30 (`flbench/v20_nextgen.py`, `agent_eval/`, `bench_suite.py`).** Expanded to 291 flat capabilities behind 15 compact tools (`95.0%` schema reduction), Ranked Producer Search 4.0, and quantitative 5-pillar benchmark harness.
- **Harmony & Voicing 2.0, 6 Modern Production Genres & 1-Call Sketch→Variations (`music_theory.py`, `audio_synth.py`, `kit_builder.py`, `flp_builder.py`, `song_arranger.py`, `compose_context.py`, `tools/generators.py`).** Added slash chords (`C/G`, `Dm7/F`, `Fmaj7/A`), 9/11/13/add9/sus2/sus4/quartal voicings (including extended chord & slash-bass recognition in `stem_transcription.py`), 6 modern genres end-to-end (`amapiano` with synthesized log drum, `afrobeats`, `uk_garage`, `melodic_techno`, `rnb_neosoul`, `phonk` with TR-808 cowbell), direct `flp_path` extraction on `compose_variations` / `compose_companion` / `transfer_groove`, bar-based `motif_notes` in `project_flp_sketch_beat`, and VFX Script Studio alias pass-through on `fl_plugins`.
- **1-Call Reference Mix Match & Release / Beat-Lease Delivery Pack (`reference_mix_match.py`, `delivery_pack.py`, `mixer_match_reference`, `project_export_delivery_pack`).** Added 7-band spectral, per-band stereo width, dynamics, and BS.1770 LUFS/True-Peak matching against any reference track (offline WAV/`.flp` or live FL loopback) with concrete `fl_mixer` recommendations, plus 1-call client/label/BeatStars delivery bundle export (Master WAV, per-track Stems ZIP with optional `stems_renderer='fl'` 1:1 sample-aligned real FL Studio trackout stems, Type-1 MIDI pack, multi-platform compliance JSON report & Markdown certificate).
- **Session Console 4.0 Studio Companion & Creator Prompts 2.0 (`assets/session_console.{html,css,js}`, `session_console.py`, `console_server.py`, `prompts.py`).** Redesigned Session Console into a calm 3-tab DAW Studio Companion (`Studio` | `Mix & Master` | `Setup & Health`) with a full-width Studio Meter Bridge (peak-hold ticks + latching CLIP LED), live Mixer Strip (Mute/Solo/dB fader with exact-inverse Action Journal undo), 7-band Reference Mix Match SVG spectrum, 6-platform BS.1770 Delivery Compliance cards, humanized Activity/Undo labels, auto-collapsed Patch Morph, 1-click Self-Test checklist with offline Welcome dialog detection, cross-process telemetry wiring, and 15 guided MCP prompts covering all 13 genres plus Reference Match, Delivery Pack, and FL 2026 VFX Script Studio (`72/72` JS DOM tests).

### Fixed

- **Pre-2.0.0 Multi-Provider Production Hardening (`flp_writer`, `flp_builder`, `flp_transaction`, `delivery_pack`, `project_sync`, `action_journal`, `job_manager`, `patch_mine`, `loudness`, `fl_script_studio`, `server`, `cli`, `fl_bridge`, `prompts`).** Closed embedded `.flp`/`.fst` `expandvars`/UNC and `\??\` namespace leaks, mixer preset UNC pre-guard leaks, `<linebreak>` and non-UTF-8 `# coding:` VFX sandbox bypasses, Windows `-I` simulation memory/stdout bounds, JSON-string `fl_state_lock` bypasses, and release workflow test/changelog gates; hardened case-insensitive `samefile()` source protection, atomic exclusive `overwrite=False`, delivery MIDI fidelity (pitch `0`, trim/mute/arrangement parity, per-channel conductor meter maps, single-generation staging, strict `fsync`), transaction/rollback preimage safety, cross-process `state_store`/`project_memory`/`action_journal`/`job_manager` locking & startup corruption isolation, Patch Mine `AUTOINCREMENT` & transient retry, `loudness.measure` `padtype="edge"` true-peak accuracy, ITU-R BS.775 5.1 surround downmix, strict RFC 8259 finite JSON across DSP/protocol, `[audio]` install hints, $O((N+M)\log M)$ `ComposeWithLLM.pyscript` bulk edits, bounded `transport_jog`, controller `session_nonce` binding, CLI upgrade `env`/`--port`/`CODEX_HOME` preservation, and `match_reference_mix` prompt argument alignment.
- **Security, Sandbox & Packaging Hardening (`patch_mine.py`, `flp_builder.py`, `flp_preview.py`, `tools/audio.py`, `path_guard.py`, `paths.py`, `cli.py`, `codex_config.py`, `delivery_pack.py`, `reference_mix_match.py`, `server.py`, `tools/mixer/_ai_mix.py`).** Enforced `path_guard` before cached/disk `patch_id` grafts, before `audio_build_kit` existence checks, and around live `mixer_match_reference` capture; capped MIDI note expansion (`200k`), audio decode bytes/frames (`256 MiB` / 15 min), tempo-map knots, and WavPack decode resources; enforced fail-closed unexpanded `${VAR}` env checks alongside strict `.mcpb` `${user_config.*}` placeholder matching; serialized `project_export_delivery_pack` (`renderer='fl'/'auto'`) and `project_arrange_song(commit=True)` under `fl_state_lock`; hardened ZIP 64-char deduplication, `-protocol_whitelist file` on FFmpeg MP3 export, Windows PowerShell copy-paste quoting, UTF-8 BOM preservation in `codex_config.py`, and `cp1252` console stream output.
- **Real-FL64 Sonic Headroom, Harmony 2.0 Voice-Leading, Slides & Unicode VFX Simulation (`flp_builder.py`, `audio_synth.py`, `compose_context.py`, `music_theory.py`, `variations.py`, `project_memory.py`, `fl_script_studio.py`, `tools/_toolsets.py`).** Calibrated factory-grafted beat-sketch headroom so all 13 genres render at `-6.05..-2.11 dBTP` with `0` clipped samples on real `FL64.exe`; eliminated semitone mud clusters across all 312 genre/key progressions; fixed first-inversion `Db/F` chord inference, `#9`/`13` voice-leading clashes, slide-safe `staccato`, `Log Drum` bass/melodic classification, synthesized `rimshot`, deterministic binary UTF-8 `-I` VFX simulation for Czech/Unicode script names, and Search 4.0 ranking for musical variations and `.flp` diffs.
- **FL Studio Live Bridge, FL 2024 Compat & Real Render Fixes (`fl_bridge/device_FLStudioMCP.py`, `fl_bridge/piano_roll/ComposeWithLLM.pyscript`, `bridge_client.py`, `file_bridge.py`, `fl_windows.py`, `fl_render.py`).** Fixed FL 2024 API 33 `customized` detection and `getattr`-gated all 168 bridge handlers (`0` unhandled `AttributeError`s); fixed slow-command IPC waits, MIDI wake hot-plug recovery, non-UTF-8 poison-queue self-healing in `ComposeWithLLM.pyscript`, detached multi-monitor Piano Roll detection, and `fl_render.render()` on FL Studio's default `<Song>/<Song>.flp` Project Folders.

## [1.2.1] — 2026-12-18

Patch release fixing FL Studio custom user data folders & OneDrive Documents in the MIDI bridge and Piano Roll script (#24, #26), plus macOS FL Studio 26.2.1 (`OsxFL`) CoreGraphics window/dialog/startup-modal detection and `live_check.py` hardening (#17).

### Fixed

- **Custom FL Studio User Data Folders & OneDrive Documents (`fl_bridge/device_FLStudioMCP.py`, `fl_bridge/piano_roll/ComposeWithLLM.pyscript`, `src/fl_studio_mcp/cli.py`, `src/fl_studio_mcp/fl_windows.py`).**
  FL Studio's embedded Python MIDI subinterpreter executes controller scripts without setting `__file__` (`None`, `co_filename == "<string>"`), causing `_script_dir()` to fall back to hardcoded `~/Documents/Image-Line/...` and silently fail to write `mcp_heartbeat.json` or `fLMCP_log.txt` whenever FL Studio used a custom user data folder (e.g. `C:\FL Data\`, `C:\FlStudioData\`) or OneDrive-redirected Documents (#24, #26). `_script_dir()` in both `device_FLStudioMCP.py` and `ComposeWithLLM.pyscript` now resolves the active folder from `reversed(sys.path)` and `os.getcwd()` (which FL sets to the loaded script's directory) using sandbox-safe `open()` probes, plus `FLMCP_BRIDGE_DIR` / `FLMCP_PIANO_ROLL_DIR` / `FLMCP_USER_DATA_DIR` overrides; `flmcp doctor` also detects legacy-folder heartbeats and FL's modal `Welcome to FL Studio` startup dialog on both Windows and macOS.
- **macOS FL Studio 26.2.1 (`OsxFL`) CoreGraphics Window/Dialog Detection, Virtual CoreMIDI Settle & `live_check.py` Hardening (`src/fl_studio_mcp/fl_windows.py`, `src/fl_studio_mcp/setup_service.py`, `scripts/live_check.py`, `docs/LIMITATIONS.md`).**
  Verified live on Apple Silicon macOS (`OsxFL 26.2.1 [build 5725]`): `OsxFL` (`MacVclCocoa_x64`) exposes 0 `AXWindow` elements to System Events, so `_mac_main_window_title`, `_mac_open_dialogs`, `_mac_piano_roll_diagnostics`, and `fl_welcome_wizard_open` now augment Accessibility with CoreGraphics (`CGWindowListCopyWindowInfo`) and `CGSessionCopyCurrentDictionary` (`screen_locked`), fixing missed `Confirm` dialogs, empty main window titles, and contradictory `setup_self_test` summaries (#17). `scripts/live_check.py` also settles macOS virtual CoreMIDI hot-plug (`~0.8 s`) and handles FL 26.2.1 macOS's `pattern_clear` `Confirm` modal (`pending_confirmation`) without cascading timeouts.

## [1.2.0] — 2026-12-17

Production hardening, architectural modularization, security/durability, and Masterpiece capabilities covering **278 capabilities** behind **15 compact tools** (`-93.6%` schema footprint), **10 live resources**, **12 guided prompts**, **FLBench 75/75** (15 categories), and **20/20 agent trajectory evals** — verified live on Windows 11 **FL Studio 26.2 [build 5858]** and Apple Silicon macOS **OsxFL 26.2.1**.

### Added

- **Semantic Plugin Ontology & Character-Aware Factory Sound Design (`plugin_semantics.py`, `factory_patches.py`, `flp_builder.py`, `midi_to_flp.py`, `tools/plugins.py`).**
  Added curated semantic control profiles for 33+ FL stock and top 3rd-party VST plugins (Serum, Vital, Diva, Sylenth1, Massive X, Omnisphere, FabFilter Pro-Q/C/L, Valhalla, OTT, Decapitator, EchoBoy, Sytrus, FLEX, 3x Osc, etc.), wrapper `MIDI CC #` noise filtering, fuzzy auto-mapping, 12 musical macros, and `plugin_semantic_map` / upgraded `plugin_shape_sound` tools; upgraded `factory_patches.py` to rank FL Studio's 5,800+ installed factory generator `.fst` presets by musical character/role (`character=` on `flp_builder` & `midi_to_flp`) alongside version-safe `auto_graft_factory=True` defaults and `flmcp install --index-patches` / `fl_setup(action="fix", index_factory_patches=True)`.
- **Live ↔ Offline Project Sync Engine & Session Console Live Sync Banner (`project_sync.py`, `session_console.py`, `assets/session_console.{html,css,js}`, `tools/project/`).**
  Added `project_sync_status` and `project_sync_handoff` (`save_and_prepare`, `reload_after_edit`, `mark_reloaded`) on `fl_flp`, automatic disk-commit & live-save tracking across offline `.flp` commits/rollbacks and `project_save`, and a live accessible Sync Banner in Session Console 2.0 showing `disk_ahead` / `fl_dirty` / `in_sync` status with Reopen / Mark Reloaded actions.
- **Musical & Rhythmic Ears 2.0 (`musical_critique.py`, `tools/mixer/_diagnostics.py`, `tools/audio.py`).**
  Added `mixer_critique_mix` and `audio_musical_critique` delivering sub-band (`20–120 Hz`) stereo phase & mono-cancellation detection, onset groove pocket & swing measurement, STFT chroma tonal-clash & low-mid mud detection, bar-by-bar arrangement energy / drop-impact / static-loop fatigue scoring, and actionable fLMCP tool recommendations.
- **Compact Router Overhaul: `fl_flp` (15 Compact Tools), Zero-Round-Trip Search Schemas & Self-Healing Errors (`tools/_compact.py`, `tools/_toolsets.py`, `tools/meta.py`, `server.py`).**
  Split the 21 offline `.flp`/transaction/version/sync/memory/Style DNA actions out of `fl_project` into a dedicated `fl_flp` router (**15 compact tools**, **93.6% schema reduction**, covering **278 capabilities** with 100% backwards-compatible runtime pass-through aliases on `fl_project`); added compact typed `args` schemas directly to `fl_search_tools` hits; added domain-scoped canonical parameter aliasing and self-healing `ValidationError` messages listing expected args.
- **OS/GUI Hardening & 7-Step Live Self-Test with Active ASIO Loopback Probe (`fl_windows.py`, `setup_service.py`, `cli.py`, `tools/meta.py`).**
  Added DPI-aware Tools-icon scaling (`GetDpiForWindow`), hardened localized 5-button Recording modal fallback, structured `piano_roll_trigger_diagnostics()` and `reload_project_guidance()`, Windows `loopMIDI.exe` running-process checks, and non-destructive 7-step `fl_setup(action="self_test", test_audio_loopback=True)` / `flmcp doctor --self-test --audio` classifying exclusive ASIO silence (`silent_possible_asio`) vs audible FL loopback vs macOS capture permissions.
- **Filesystem Security Sandbox (`path_guard.py`) & Cross-Process Durable Local State (`state_store.py`).**
  Wired centralized `path_guard.guard_path` across all file-touching MCP tools (blocking sensitive OS/credential dirs including Ubuntu usr-merged symlinks, Windows `\\.\` devices, UNC/admin shares, NTFS ADS, trailing dots/spaces, whitespace paths, and `%FLStudio\..` macro traversals by default, plus opt-in `FLMCP_ALLOWED_DIRS` & `FLMCP_ALLOW_SETUP_WRITE=0`), and added cross-process file-locked (`msvcrt`/`fcntl`) atomic read-modify-write state persistence (`state_lock`, `update_state`, monotonic `generation` envelopes) under `~/.flmcp/state/` (`FLMCP_STATE_DIR` / `FLMCP_PERSIST_STATE`) across pending FLP transactions, variation takes, background jobs, project sync baselines, live-learned VST profiles, and the Action Journal.
- **Standalone Browser Session Console (`flmcp console`), Localhost Streamable HTTP Transport (`flmcp --http`), Topology-Aware Bus/Sidechain Solo, Live VST Profile Learning & Multi-Genre DSP Calibration (`console_server.py`, `mix_balance.py`, `plugin_semantics/`, `scripts/verify_vst_profiles.py`, `tests/test_dsp_calibration.py`).**
  Added `flmcp console` (loopback-only `127.0.0.1` web server with CSRF/Host/Origin/allowlist guards serving Session Console 2.0 for non-MCP-Apps clients like Codex CLI and Cursor) and `flmcp --http` (loopback Streamable HTTP transport); added cycle-safe topology-aware bus/send/sidechain soloing (`preserve_routing=True`) to `mixer_balance` & `mixer_bounce_stems`; added live VST profile learning (`learn_profile=True`, `profile_verification`, `scripts/verify_vst_profiles.py`) and safe opt-in Windows clean-restart handoff (`allow_restart=True` on `project_sync_handoff`, plus `live_alternative` hints on `project_render`); and calibrated `musical_critique` & `vocal_engine` across a 5-genre golden DSP benchmark (fixing inter-phrase vocal breath false-positive sibilance spikes and sub-175 Hz kick/bass false tonal clashes).
- **20-Scenario Agent Trajectory Eval Harness, Bridge AST Sandbox Audit, Real FL64/OsxFL Behavioral E2E Suite, Node.js Frontend Tests & Docs Sync Guard (`agent_eval/`, `scripts/eval_agent_trajectories.py`, `tests/test_bridge_audit.py`, `scripts/fl_smoke_e2e.py`, `scripts/live_check.py`, `scripts/check_docs_sync.py`, `tests/js/session_console.test.mjs`, `.github/workflows/ci.yml`).**
  Added 20 end-to-end multi-turn producer trajectories (offline contract runner + mocked Anthropic/OpenAI/Gemini multi-turn self-healing loop tests in CI, plus live provider runner), strict Python 3.12 AST sandbox audit of `fl_bridge/device_FLStudioMCP.py`, 7 audio-physics proofs verified on both real Windows `FL64.exe 26.2` and macOS `OsxFL 26.2.1`, `--v11` / `--audio` live check profiles, a 14-case zero-dependency Node.js DOM test suite for Session Console 2.0 (iframe + standalone HTTP), automated doc/manifest count sync verification, and expanded **FLBench** from 65 → **75 tasks** across 15 categories (`v12_hardening`, `v13_masterpiece`).

### Changed

- **Modularized 9 Server Monoliths & Upgraded Bridge IPC (`tools/mixer/`, `tools/project/`, `flp_transaction/`, `ears_pro/`, `flbench/`, `flp_writer/`, `musical_critique/`, `plugin_semantics/`, `agent_eval/`, `assets/session_console.{html,css,js}`, `bridge_client.py`, `device_FLStudioMCP.py`).**
  Split `tools/mixer.py` (4,527 LOC), `agent_eval.py` (2,923 LOC), `flbench.py` (2,616 LOC), `flp_transaction.py` (2,189 LOC), `ears_pro.py` (2,030 LOC), `flp_writer.py` (2,000 LOC), `tools/project.py` (1,993 LOC), `musical_critique.py` (1,870 LOC), and `plugin_semantics.py` (1,840 LOC) into focused `< 750 LOC` package submodules with 100% façade/monkeypatch parity; extracted Session Console 2.0 HTML/CSS/JS into `src/fl_studio_mcp/assets/`; upgraded bridge polling to adaptive 2 ms → 8 ms backoff with newline-delimited response framing and heartbeat sync telemetry; and replaced silent `except: pass` blocks across `fl_render`, `fl_windows`, `win_process_loopback`, `cli`, `tools/generators`, and `tools/plugins` with `log.debug(..., exc_info=True)`.

### Fixed

- **FL Studio 26.2 (`build 5858`) Lagged Mixer EQ Readback & `freq_hz` Targeting (`fl_bridge/device_FLStudioMCP.py`, `tools/mixer/_fx_eq.py`, `scripts/live_check.py`).**
  FL Studio 26.2 defers `mixer.getEqGain`/`getEqFrequency`/`getEqBandwidth` updates until after the MIDI callback returns; `h_mixer_set_eq_band` now detects lagged probes (`probe(0.0) == probe(1.0)`) and uses FL's verified analytical frequency law (`10 + 159.9 * (101**x - 1)`) instead of clamping `freq_hz` to 10/16000 Hz, and `mixer_set_eq_band` follows up with `mixer.getEQ` so callers receive the applied band state immediately. Also normalized inactive playlist selection comparison (`(0, -1)` vs `(-1, -1)`) and expanded `scripts/live_check.py` with live semantic/sync/critique/self-test proofs.

## [1.1.0] — 2026-12-15

Major feature release covering **273 capabilities** behind **14 compact tools**, **10 live resources**, **12 guided prompts with argument completions**, and **FLBench 65/65**: MCP 2.x rich media (`ImageContent` / `AudioContent` / `ResourceLink`), progress reporting, elicitation, and non-blocking background jobs; Session Console 2.0 (in-app A/B audio player, Takes Keep/Discard panel, rich musical diff, background jobs strip); chat-native `fl_setup` and opt-in `flmcp-audio` Claude Desktop `.mcpb` bundle; binary `.flp` verified linked automation clips (`ev 227`/`ev 230`), offline mixer bus/sidechain routing (`ev 235`/`ev 225`), surgical transaction ops (`move_clips`, `delete_clips`, `duplicate_section`, `replace_pattern_notes`, `transpose_pattern`), odd-meter headers, full 24-byte note fields, and trustworthy musical diffs; multitrack MIDI-to-FLP orchestrator and reference blueprint song arranger; one-click drum/beat kit builder and Takes/Variations engine; role-based mix balancing, live multi-track solo stem bounce, strict FL-only capture provenance, and calibrated EQ2 width; Vocal Production Suite, auto-populated project memory, and cross-project Producer "Style DNA"; plus queued multi-format and `/Z` ZIP rendering.

### Added

- **MCP 2.x Rich Media (`ImageContent` / `AudioContent` / `ResourceLink`), Progress, Elicitation & Non-Blocking Background Jobs (`mcp_ux.py`, `job_manager.py`, `server.py`, `tools/_meta.py`, `tools/_compact.py`, `tools/_toolsets.py`).**
  Tools returning `_media` attachments now transparently emit native MCP `ImageContent` (spectrograms, section curves), downsampled PCM16 `AudioContent` clips, and `ResourceLink` file links across both flat tools and compact routers; pure offline tools bypass FL's global live lock; long-running jobs (`audio_separate_stems`, `audio_remix_to_flp`, `audio_index_samples`, `plugin_patch_mine_index`, `project_render`) support `background=True` via `BackgroundJobManager` (`fl_job_list`, `fl_job_status`, `fl_job_cancel`, `fl_job_result`) with subprocess cancellation hooks and `ctx.report_progress`; destructive operations support interactive `ctx.elicit` confirmation with automatic `dry_run` fallback.
- **Session Console 2.0 & Live Resources (`session_console.py`, `server.py`, `tools/meta.py`).**
  Added an A/B audio audition player (`media-src data: blob:` CSP, zero external network access), interactive Takes Keep/Discard panel, Git-for-Beats 2.0 musical diff views, background job progress/cancel strip, and two new live resources: `fl://profile` and `fl://telemetry` (10 resources total).
- **Chat-Native Setup (`fl_setup`) & Opt-In Audio `.mcpb` Bundle (`setup_service.py`, `mcpb-audio/`, `.github/workflows/release.yml`).**
  Added `fl_setup` (`check`, `fix`, `install_bridge`, `update_bridge`) and enriched `fl_ping` with live capability discovery (`audio_extra`, capture backends, bridge version mismatch, FL 2026.2 security notice), plus an opt-in `flmcp-audio` `.mcpb` bundle pinning `flmcp-studio[audio]`.
- **Verified Linked Offline Automation Clips (`ev 227`/`ev 230`) & Offline Mixer Routing Topology (`ev 235`/`ev 225`) (`flp_automation.py`, `flp_routing.py`, `flp_builder.py`, `flp_transaction.py`).**
  Reverse-engineered and round-trip verified across all 168 FL Studio 2026 factory `.flp` projects: offline automation clips now link directly to mixer faders/pan/stereo separation/sends, FX slot mix/mute, channel volume/pan/pitch/cutoff, plugin parameters, and Master tempo with optional formulas; offline `.flp` builds and transactions now support validated mixer buses, send levels, and 0% sidechain routes with cycle rejection.
- **Git-for-Beats 2.0 Surgical FLP Edits & Trustworthy Musical Diff (`flp_writer.py`, `flp_builder.py`, `flp_transaction.py`).**
  Added surgical transaction ops `move_clips`, `delete_clips`, `duplicate_section`, `replace_pattern_notes`, and `transpose_pattern`; upgraded `diff_flp` with `byte_identical`, `musically_identical`, `unclassified_binary_changes`, FX slot inventories/state hashes, decoded automation envelopes/links, mixer routing, full note fields, and time signatures; preserved `fine_pitch`/`release`/`mod_x`/`mod_y`/`group` and explicit odd-meter `time_sig_num`/`time_sig_den` headers in `flp_builder`.
- **Role-Based Mix Balancing, Live Multi-Track Solo Stem Bounce, Strict FL Capture & Calibrated EQ2 Width (`mix_balance.py`, `live_audio.py`, `mac_audio_tap.py`, `ears_pro.py`, `tools/mixer.py`).**
  Added `mixer_balance` (short-term LUFS role balancing across Kick/808/Drums/Vocal/Synths with genre profiles or reference stems), `mixer_bounce_stems` (bar-aligned FL-only live solo WAV stems without closing FL), `strict_fl_only` capture provenance guards on Windows and macOS, and calibrated EQ2 Q↔width live application + multi-step best-checkpoint convergence.
- **Multitrack MIDI-to-FLP Orchestrator & Blueprint Song Arranger (`midi_io.py`, `midi_to_flp.py`, `song_arranger.py`, `tools/project.py`, `tools/audio.py`).**
  Added `project_midi_to_flp` (format-0/1 multitrack SMF compiler with tempo/meter maps and optional Patch Mine matching), `audio_extract_structure` (automatic section boundary & energy extraction), and `project_arrange_song` (full song arrangement transactions with section variations, drum fills, risers/impacts, and automation sweeps).
- **One-Click Kit Builder & Takes/Variations Engine (`kit_builder.py`, `variations.py`, `tools/audio.py`, `tools/generators.py`, `tools/plugins.py`, `tools/meta.py`).**
  Added `audio_build_kit` (key-matched sample search + 24-bit synth fallback + Patch Mine 808 + 1-bar preview WAV + transaction), `gen_compose_variations`, `plugin_variations`, and `fl_take_list` / `fl_take_keep` / `fl_take_discard`.
- **Vocal Production Suite, Auto-Populated Memory & Producer „Style DNA“ (`vocal_engine.py`, `project_memory.py`, `tools/mixer.py`, `tools/audio.py`, `tools/project.py`).**
  Added `mixer_vocal_chain` (Pitcher key/scale/speed, sibilance peak measurement + targeted de-essing, crest-calibrated compression), `mixer_vocal_balance`, `audio_acapella_match`, auto-populated initial project memory via `infer_channel_roles`, global `~/.flmcp/profile.json`, and `project_style_dna`.
- **Queued Multi-Format / `/Z` ZIP Rendering (`fl_render.py`, `tools/project.py`).**
  Upgraded `project_render` with `formats`, `export_zip` (`/Z`), `analyze_loudness`, `wait_for_fl_close_sec`, cancellation, and `background=True` execution.
- **4 New Guided Prompts, MCP Argument Completions & FLBench 65/65 (`prompts.py`, `flbench.py`).**
  Added `vocal_production`, `build_kit_workflow`, `arrange_from_reference`, and `first_run_setup` (12 prompts total) with `@mcp.completion()` argument suggestions, and expanded **FLBench** from 50 → **65 tasks** across 13 categories (65/65).

### Fixed

- **Deterministic macOS Piano Roll Trigger & Odd-Meter Live Markers (`fl_windows.py`, `fl_bridge/device_FLStudioMCP.py`).**
  macOS `_mac_piano_roll_script` now attempts named Accessibility menu lookup before falling back to `Cmd+Opt+Y` with explicit diagnostic metadata; live `playlist.addMarker` now computes bar-to-tick conversion using FL's active time signature (`getNumerator`/`getDenominator`) instead of assuming 4/4.

## [1.0.1] — 2026-12-13

Full **FL Studio 2026.2** 25-FX-slot support end-to-end (Patch Mine, binary `.flp` grafting verified live on `FL64.exe 26.2.0.5858`, and live bridge `mixer.slotCount`/`mixer.setSlotMix`), `flmcp doctor` FL Studio 2026.2 security notice (`ans=1020`), timeline-accurate WASAPI loopback silence preservation, Producer Ears 2.0 & drum transcriber precision/memory upgrades, Session Console keyboard/accessibility polish, safe Win32 Save-As dialog filtering, and serialized macOS CI with strict FLBench enforcement.

### Added

- **FL Studio 2026.2 25-FX-slot support end-to-end (`patch_mine.py`, `flp_builder.py`, `flp_parser.py`, `device_FLStudioMCP.py`, `scripts/live_check.py`).**
  Patch Mine and binary `.flp` grafting now harvest, merge (`ev 225`), and graft up to **25 mixer FX slots** per track (`0..24`) for FL 2026.2+ targets (with event 212 relocation and `ev 53` dynamic slot counts, verified live on `FL64.exe 26.2.0.5858`), while keeping pre-26.2 targets strictly 10-slot compatible; the live bridge exposes `mixer.slotCount` and `mixer.setSlotMix` across all 25 slots.
- **`flmcp doctor` FL Studio 2026.2 security notice (`cli.py`).**
  Detects installed FL Studio version read-only (Windows `FL64.exe` / macOS `Info.plist`) and shows an informational update notice for versions older than 2026.2 referencing Image-Line's security advisory (`ans=1020`).
- **Session Console keyboard & accessibility polish (`session_console.py`).**
  Added `Escape` handling to disarm pending two-click actions and close diffs, ARIA labels/live regions, and clear `reload_requested` vs confirmed `reloaded` feedback.

### Fixed

- **Producer Ears 2.0, Drum Transcriber & One-Shot Synth hardening (`ears_pro.py`, `drum_transcribe.py`, `audio_synth.py`).**
  Modeled out-of-range starting EQ frequencies accurately before clamping targets back into range and capped EQ edits to the input's Nyquist limit; reduced `analyze_sections` RAM via `float32` buffers with a 20-minute duration cap; added a DnB double-time BPM tie-breaker (`bpm_candidates`), non-4/4 meter-aware grids/swing (including odd meters like 7/8 with 32nd-note slots), brown-noise suppression, and atomic non-clobbering `overwrite=False` WAV writes.
- **WASAPI loopback silence-gap preservation & safe Save-As dialog matching (`win_process_loopback.py`, `live_audio.py`, `fl_windows.py`).**
  Preserved mid-capture silent gaps in place (including single-poll gaps and discontinuity backlogs) instead of shifting audio to `t=0`, and tightened `dismiss_save_as_dialog` so it only targets Save As/Export file dialogs.
- **CI reliability (`.github/workflows/ci.yml`).**
  Serialized `macos-latest` test jobs (`max-parallel: 1`) across Python 3.10/3.12/3.13 to prevent GitHub arm64 runner queue starvation, and added `scripts/run_flbench.py --strict` to Ubuntu CI.

## [1.0.0] — 2026-12-10

Production-stable 1.0 release: **Patch Mine** binary `.fst`/`.flp` state harvesting and synth/mixer-chain grafting, **Git-for-Beats** crash-safe batched `.flp` transactions with `.flmcp/versions/` history/diff/rollback, **Windows FL-only WASAPI Process Loopback** (matching macOS 14.2+ CoreAudio Process Tap parity), **Producer Ears 2.0** (7-band Fruity Parametric EQ 2 RBJ biquad optimizer + Fruity Limiter true-peak ceiling with live checkpointed apply, section contrast & stdlib PNG plots), **persistent per-project memory** (`<Song>.flmcp.json`), **native `.fsc` score I/O & `ev 234` Automation Clip compiler**, **offline 24-bit one-shot synth & 3-band HPSS drum transcriber** powering playable `audio_remix_to_flp`, interactive **MCP App Session Console** (`ui://flmcp/session-console`), **persistent Action Journal** with safe stop-on-blocked & `allow_global_undo` guards, **8 guided prompts**, **FLBench 50/50** offline engine self-test across 10 categories, and **14-tool compact default** (−92.4% schema footprint across all 253 capabilities) — verified on Windows 11 FL Studio 2026 and Apple Silicon macOS FL Studio 2026.

### Added

- **Patch Mine — binary `.fst` & `.flp` state harvester and grafting (`patch_mine.py`).**
  Added incremental SQLite indexing and semantic search over FL Studio's factory/user generator
  `.fst` presets, mixer chain presets, and `.flp` projects (`plugin_patch_mine_index`,
  `plugin_patch_mine_search`), plus real binary grafting of generator channels (`ev 201`/`212`/`213`)
  and multi-slot Mixer FX chains (including all three historical `ev 225` bases `0x7000`/`0x2000`/`0x3000`
  and exact `ev 98` slot framing) directly into `project_flp_build` (`patch_path`, `patch_graft`,
  `mixer_chains`) and batched `.flp` transactions.
- **Batched `.flp` Transactions & Git-for-Beats version store (`flp_transaction.py`).**
  Added `project_tx_begin`, `project_tx_queue`, `project_tx_preview`, `project_tx_commit`,
  `project_tx_abort`, `project_versions`, `project_version_diff`, and `project_version_rollback`
  with an immutable SHA-256 archived history under `.flmcp/versions/`, live project path resolution
  (window title + recent-files MRU cross-check), concurrent-edit abort guards via
  `general.getChangedFlag()`, and optional `reopen=True` reloading in FL Studio.
- **Windows FL-only WASAPI Process Loopback (`win_process_loopback.py`, `live_audio.py`).**
  Added pure-`ctypes` Windows 10 2004+ / Windows 11 `ActivateAudioInterfaceAsync` process-tree
  loopback (`backend="wasapi_process"`, auto-selected under `backend="auto"` when a single FL
  Studio instance is running, with graceful fallback to endpoint loopback), isolating FL Studio
  audio from desktop notifications and browsers — matching macOS CoreAudio Process Tap parity.
- **Real Playable Remixes, Offline One-Shot Synth & Drum Stem Transcriber (`audio_synth.py`, `drum_transcribe.py`, `stem_separation.py`).**
  Added `audio_synthesize_oneshot` (royalty-free 24-bit WAV synthesis for tuned 808s with pitch
  glide, kick, snare, closed/open hi-hat, tempo-synced risers, and impacts) and
  `audio_transcribe_drums` (3-band HPSS onset classifier with BPM & swing estimation). Upgraded
  `audio_remix_to_flp` to transcribe the separated drum stem and synthesize key-tuned 808 +
  Kick/Snare/Hi-Hat Sampler channels (or graft a Patch Mine `.fst` 808) with headroom-balanced
  velocities (`use_transcribed_drums`, `synthesize_oneshots`, `patch_mine_808`).
- **Native FL `.fsc` Score I/O & `ev 234` Automation Clip Compiler (`fsc_scores.py`, `flp_automation.py`).**
  Added `piano_roll_export_fsc` / `piano_roll_import_fsc` (verified against all 609 FL 2026
  factory `.fsc` scores, supporting both 20-byte legacy and 24-byte modern note records) and
  `project_flp_add_automation` plus `kind="automation_clip"` in `project_flp_build` / transactions
  (exact `ev 234` envelope codec supporting all 13 FL curve modes `0..12`, byte-for-byte
  round-tripped across all 1,114 envelopes in FL 2026's 168 factory `.flp` files).
- **Producer Ears 2.0 & Persistent Project Memory (`ears_pro.py`, `project_memory.py`).**
  Added `mixer_fit_eq2_master` (7-band Fruity Parametric EQ 2 RBJ biquad optimizer + Fruity
  Limiter inter-sample True Peak ceiling guard, with optional checkpointed live `apply=True`), `mixer_analyze_sections` (section loudness,
  crest/LRA/stereo/energy contrast, Intro vs Drop health flags), pure-stdlib PNG spectrogram &
  energy-curve plotting, and `project_memory_get` / `project_memory_update` (atomic per-project
  `<Song>.flmcp.json` sidecar storing roles, target loudness/ceiling, musical context, and decisions).
- **MCP App Session Console (`session_console.py`, `ui://flmcp/session-console`).**
  Added `fl_session_console` (with MCP Apps `_meta.ui.resourceUri`) and the `ui://flmcp/session-console`
  HTML resource (`text/html;profile=mcp-app`, strict `default-src 'none'` CSP, zero external CDNs,
  JSON-RPC 2.0 `postMessage` bridge supporting both compact routers and flat tools for Refresh,
  Version Diff, Version Rollback, Patch Morph, and Checkpoint Rollback).
- **FLBench offline engine self-test & benchmark (`flbench.py`, `scripts/run_flbench.py`).**
  Added `fl_run_benchmark` and `scripts/run_flbench.py`, which run 50 end-to-end producer tasks
  across 10 categories against the offline engines without FL Studio running (50/50). The suite
  grew from 40 tasks in 8 categories to cover the v1.0 engines (transactions, Patch Mine grafting,
  automation clips, `.fsc` scores, one-shot synthesis and drum transcription).
- **Two new guided MCP prompts (8 in total).** *Version-Safe Arrangement Edit*
  (`version_safe_arrange`) walks `project_memory_get` → `project_tx_begin` →
  `plugin_patch_mine_search` → `project_tx_queue` → `project_tx_preview` → user confirmation →
  `project_tx_commit` → `project_memory_update`. *Master to a Reference* (`master_to_reference`)
  walks `project_memory_get` → `mixer_diagnose` → `mixer_listen` / `mixer_analyze_sections` →
  `mixer_fit_eq2_master` / `mixer_auto_match_reference` → `audio_loudness_report` →
  `project_memory_update`. *Review a Mix* now reads project memory and uses section analysis and
  the EQ2 master fitter; *Flip Audio to Drum & Bass* offers `audio_remix_to_flp` as the offline,
  ready-to-render option.
- **`flmcp doctor` v1.0 diagnostics.** Informational, read-only lines for Windows FL-only WASAPI
  process loopback (build 19041+, else endpoint-loopback fallback), the optional `[audio]` extra
  (numpy, scipy, soundfile, librosa located with `find_spec`, never imported, with the exact
  `pip install "flmcp-studio[audio]"` hint), the Patch Mine index (patch count, or a
  `plugin_patch_mine_index` hint) and Action Journal persistence (`FLMCP_JOURNAL_PERSIST` /
  `FLMCP_JOURNAL_PATH`).
- **Session Console live telemetry, diff & morph upgrades.** The `ui://flmcp/session-console`
  resource boots with the latest energy/meter telemetry when `session_console` provides it,
  alongside the version-diff and patch-morph views.
- **`live_check.py` v1.0 bridge reads.** Read-only live checks for `project.loadStatus`,
  `project.changedFlag`, `ui.snapMode`, `ui.browserNavigate` (`direction=0`) and
  `transport.stepEdit`; structured "not available" answers from older FL builds count as N/A.
- **Live Bridge & Window Additions (`device_FLStudioMCP.py`, `fl_windows.py`, `tools/ui.py`, `tools/transport.py`, `tools/project.py`).**
  Added `OnProjectLoad` tracking (`project_load_status`), `project_changed_flag`, FL Browser
  navigation/preview/select (`ui_browser_navigate`, `ui_browser_select`), global snap mode
  (`ui_snap_mode`), Step Edit mode + MIDI note passthrough (`transport_step_edit`), and Win32/macOS
  main-window title detection, Save-As dialog dismissal, and single-instance `.flp` reopening.
- **Persistent Action Journal & Global Undo Safety Guard (`action_journal.py`).**
  Added optional atomic on-disk journal persistence (`FLMCP_JOURNAL_PERSIST=1` / `FLMCP_JOURNAL_PATH`)
  with corrupt-file quarantine, and required explicit `allow_global_undo=True` in `fl_rollback`
  before firing FL Studio's unscoped global `project.undo` (while scoped mix checkpoints and
  deterministic inverses run without it).

### Changed

- **v1.0 model guidance.** The server instructions now teach project memory at session start,
  batched `tx_*` transactions with `versions` / `version_diff` / `version_rollback`, Patch Mine
  indexing and grafting, closed-loop mastering (`fit_eq2_master`, `analyze_sections`), one-shot
  synthesis and drum transcription, `.fsc` score I/O, Windows process-loopback capture and the
  Session Console.
- **Flat presets include the v1.0 project tools.** `core` (48 tools) adds project memory, the
  `project_tx_*` transaction tools and the version store; `lean` (63) and `mix` (77) add
  `project_memory_get` / `project_memory_update`. `compact` stays at 14 and `all` at 253.
- **Release metadata.** PyPI classifier `Development Status :: 5 - Production/Stable`; `server.json`
  documents `FLMCP_JOURNAL_PERSIST`, `FLMCP_PATCH_MINE_DB` and `FLMCP_USER_DATA_DIR`; the Claude
  Desktop `.mcpb` bundle gains a *Keep session history* option (`FLMCP_JOURNAL_PERSIST`) and states
  that it ships the core package: audio analysis, stems and EQ2 fitting need the `[audio]` extra
  through a local Python or `uvx --from "flmcp-studio[audio]"`.
- **Compact 14-tool surface covers all 253 capabilities (−92.4% schema footprint).**
  All 27 new typed tools route cleanly through the existing 14-tool compact default (28,810 chars
  vs. 378,010 chars for `FLMCP_TOOLSETS=all`), keeping tool count fixed at 14 while adding 11 new
  power engines.

### Fixed

- **FL 2026 unsaved-changes guard & crash-safe `.flp` commits (`tools/project.py`, `flp_transaction.py`, `fl_windows.py`).**
  Stopped gating `project.changedFlag` on the 5 s heartbeat (which goes stale on FL 2026 without
  `OnIdle`), switched commits to two-phase pending/finalized manifest persistence before replacing
  the `.flp`, restricted archived filenames to a strict version regex, and separated
  `reload_requested` from confirmed `OnProjectLoad` `reloaded` state.
- **Isolated `fl_run_benchmark` execution (`flbench.py`, `tools/meta.py`).**
  Running `fl_run_benchmark` inside a live MCP server now executes `python -m fl_studio_mcp.flbench`
  in a child process so `os.environ` and `bridge_client.get_client()` are never mutated mid-session.
- **Real remix BPM detection, stem overwrite guard & isolated silent capture (`stem_separation.py`, `drum_transcribe.py`, `live_audio.py`, `win_process_loopback.py`).**
  `audio_remix_to_flp` now estimates tempo from the source mix or drum stem (reporting `bpm_source`)
  instead of falling back to the style default on DSP harmonic stems; `overwrite=False` protects the
  default `<flp>_stems` directory; `backend="auto"` keeps FL-only silent captures isolated instead
  of switching to the full desktop mix; activation timeout releases `op_ptr` immediately.
- **Transient-I/O clobber protection, safe rollback ordering & live EQ2 readback (`project_memory.py`, `action_journal.py`, `ears_pro.py`, `tools/mixer.py`).**
  Transient `OSError` reads in project memory and the persisted journal can no longer overwrite
  saved state with empty defaults; `fl_rollback` stops at the first blocked entry unless
  `skip_blocked=True`; `mixer_fit_eq2_master(apply=True)` reads current EQ2/limiter values when
  omitted, refuses writing EQ boosts after the limiter, and holds ceiling when true peak exceeds target.
- **FL 2026 UI/bridge accuracy, Session Console flat-switch & binary FLP edge cases (`device_FLStudioMCP.py`, `session_console.py`, `prompts.py`, `flp_builder.py`, `patch_mine.py`, `fsc_scores.py`, `cli.py`).**
  Aligned `ui_snap_mode` codes with FL 2026 `midi.py` (with named grid values), mapped
  `ui_browser_navigate(tab=...)` to `FPT_Left`/`FPT_Right`, wired `passthrough_notes=False` in
  Step Edit, cleared stale `tool_actions` when switching Session Console from compact to flat mode,
  preserved `.fsc` note `group`, enforced pre-FL 12 & `ev 225` base safety for tracks `>= 64`,
  fixed prompt parameter names, and added `sounddevice` + UTF-8-safe stdout handling to `flmcp doctor`.

## [0.9.0] — 2026-12-09

14-tool compact default (−90.8% schema overhead vs. 226 flat typed tools), native macOS 14.2+ CoreAudio Process Tap live loopback (zero drivers), zero-click macOS `reg.xml` install/doctor parity & Accessibility dialog support, factory Plugin Database / AU discovery, 4-stem separation (Demucs MPS/CUDA/CPU + built-in DSP) with one-shot playable `audio_remix_to_flp`, closed-loop reference matching & unmasking, standalone FL 24–26 `.flp` song compiler with live-rendered Audio Clips, local semantic sample library indexer/similarity search, project-aware musical co-composer, and universal VST semantic sound design & patch morphing (verified live on Windows FL Studio 2026 and Apple Silicon macOS FL Studio 2026).

### Added

- **Native macOS 14.2+ live audio loopback via CoreAudio Process Tap (`mac_audio_tap.py`).**
  Added zero-driver live audio capture on macOS using Apple's `AudioHardwareCreateProcessTap`
  (compiled on-demand via Xcode CLT `clang` and content-hash cached), automatically isolating
  FL Studio's `OsxFL` process when running (or global system output otherwise) with `backend="coreaudio_tap"`
  and preferred under `backend="auto"` for `audio_capture_live`, `mixer_listen`, `mixer_compare_masking`,
  `mixer_auto_match_reference`, and `mixer_auto_unmask`.
- **Zero-click macOS `reg.xml` install & doctor parity (`mac_reg.py`).** `flmcp install` and
  `flmcp doctor --fix` now read and atomically update FL Studio's macOS registry mirror
  (`~/Library/Preferences/Image-Line/reg.xml`, creating a one-time `.flmcp.bak` backup) to
  auto-assign and enable `fLMCP Bridge` on macOS, plus inspect macOS Accessibility permission
  (`AXIsProcessTrusted`) and CoreAudio Process Tap readiness in `flmcp doctor`.
- **Hands-free macOS Accessibility & modal dialog handling (`fl_windows.py`).** Added
  `macos_accessibility_trusted()`, macOS `open_dialogs()` detection (including sheets and
  custom-drawn modal titles), macOS `answer_record_prompt()` dismissal for FL's Recording modal
  dialog, and `Cmd+Opt+Y` piano-roll script triggering in `_mac_piano_roll_script`.
- **Factory Plugin Database & Audio Units (AU) discovery (`plugin_database.py`).** `plugin_search`
  now merges FL Studio's factory bundle (`Data/System/Plugin databases/...` and legacy
  `Data/Patches/Plugin database`) alongside the user's `Plugin database` (including
  `Installed/Effects/AU` and `Installed/Generators/AU` on macOS).
- **4-stem audio separation & one-shot remix-to-FLP pipeline (`stem_separation.py`).** Added
  `audio_separate_stems` (neural Demucs with automatic Apple Silicon MPS / CUDA / CPU selection
  when installed, plus built-in zero-download STFT HPSS + Mid/Side + LR4 DSP separation) and
  `audio_remix_to_flp` (separates 4 stems, analyzes key/BPM/harmony, composes kick-locked 808
  + drums, places all 4 stems directly on Playlist lanes 1–4 as playable Audio Clips, and
  compiles a verified ready-to-render `.flp` remix project offline, `dry_run=True` by default).
- **Closed-loop iterative mixing & mastering engine (`mix_converge.py`).** Added
  `mixer_auto_match_reference` (live loopback Measure -> Compute Delta -> Apply Master EQ /
  headroom / stereo -> Re-Measure loop against a reference WAV or 7 calibrated genre profiles
  with monotonic error checking and automatic best-checkpoint rollback on True Peak overshoot)
  and `mixer_auto_unmask` (live A/B spectral clash detection -> targeted EQ pocket carving on
  the secondary track + optional low-end sidechain + before/after overlap verification).
- **Offline `.flp` song & template compiler (`flp_builder.py`) + binary note decoding.** Added
  `project_flp_build` to compile brand-new standalone FL Studio 26 `.flp` projects or enrich
  existing `.flp` files copy-on-write with Sampler/Audio Clip channels (real local WAV paths),
  stock generators, exact 24-byte `FL_PatternNotes` (event 224) binary notes, Mixer track names,
  and multi-section Playlist arrangements (`sections` shorthand + clips/markers), round-trip
  verified before atomic write. Extended `flp_parser` to decode `event 224` notes.
- **Local semantic sample library indexer & audio-similarity search (`sample_library.py`).**
  Added `audio_index_samples` (incremental SQLite index scanning FL Studio's factory/user/Browser
  sample folders with pure-stdlib WAV DSP + optional `[audio]` support for FLAC/OGG/MP3) and
  `audio_search_samples` (search by category, enharmonic-aware root key, BPM with half/double-time,
  character tags like `dark`/`punchy`/`subby`, and 8-D acoustic cosine `similar_to` ranking).
- **Project-aware musical context engine & multi-track co-composer (`compose_context.py`).**
  Added `gen_analyze_musical_context` (Krumhansl-Schmuckler key/scale inference, bar-by-bar chord
  detection, call-and-response gap windows, 16-slot groove extraction), `gen_compose_companion`
  (`bass_locked` with FL native slide notes, `countermelody`, voice-led `harmony_pad`, and
  `drum_variation` with bar 4/8 fills and 32nd hi-hat rolls), and `gen_transfer_groove`.
- **Universal VST/Synth semantic sound design & patch morphing engine (`sound_design.py`).**
  Added `plugin_map_controls` (cached 24-control canonical ontology mapper for stock and 3rd-party
  VST synths/FX), `plugin_shape_sound` (12 musical sound-design intents with backup snapshots and
  optional live loopback audio audition), and `plugin_patch_morph` (snapshot, list, restore,
  locked-group seeded `mutate`, and smooth A/B `morph`).

### Fixed

- **macOS FL Studio install & `reg.xml` discovery (`paths.py`).** `fl_install_dir()` now locates
  `/Applications/FL Studio*.app/Contents/Resources/FL` (with `FLMCP_FL_INSTALL_DIR` override),
  unlocking all factory `.fst` plugin/mixer presets, factory `Packs/`, and `.flp` macro auditing
  on macOS. `user_data_dir()` and `sample_search_dirs()` also read FL Studio's macOS registry
  mirror (`~/Library/Preferences/Image-Line/reg.xml`).
- **macOS CLI rendering hang (`fl_render.py`).** `project_render` now monitors `OsxFL` output
  header/size stability on macOS and terminates `OsxFL` cleanly once the export finishes instead
  of timing out when `OsxFL` remains open after writing the rendered file.
- **FL Studio Ogg-in-WAV factory sample decoding (`sample_library.py`).** Added transparent
  extraction and decoding of Image-Line's Ogg-Vorbis-in-WAV container (`0x674F`/`0x6750`), which
  accounts for ~94% of FL Studio 2026's bundled factory `.wav` Packs on Windows and macOS.

### Changed

- **Compact 14-tool mode is now the default (`FLMCP_TOOLSETS=compact`).** Consolidated the compact
  router surface from 16 to **14 tools** (4 discovery tools + 10 zero-overlap domain routers:
  merged `fl_mix_workflow` into `fl_mixer` and `fl_session` into `fl_project`) and made `compact`
  the default preset across the server, `Dockerfile`, `server.json`, and `mcpb/manifest.json`
  (bringing default tool count cleanly into TDQS's 3–15 sweet spot and cutting default schema
  overhead by ~90%). Set `FLMCP_TOOLSETS=all` (or call `fl_enable_toolsets`) for all 226 flat
  typed tools.
- **Router schema, annotations, and compact discovery polish.** Added explicit JSON Schema `enum`
  lists for every compact router's `action` parameter, computed per-router `destructive_hint`
  truthfully from member tools (`fl_transport` and `fl_playlist` are non-destructive), enriched
  `fl_search_tools` and `mixer_diagnose` results with direct `router`/`router_action` targets when
  compact mode is active, extended `mixer_bulk` ReDoS preflight to compact `fl_mixer` calls, and
  tightened router + discovery descriptions for sibling disambiguation and behavioral transparency.

## [0.8.0] — 2026-12-06

Compact router preset (−92.5% schema tokens) & dynamic toolset loading, live Windows WASAPI loopback audio capture & spectral masking analysis without closing FL Studio, fast scoped checkpoints & per-action rollback journal, user/factory `.fst` presets, 19 calibrated FX intents, sidechain/send/auto-fix macros, and offline copy-on-write `.flp` Playlist arrangement patching (213 default tools; verified live on FL Studio 26.2.0.5858, API 45).

### Added

- **Compact router preset & dynamic toolset loading.** Added `FLMCP_TOOLSETS=compact`
  (12 domain router tools + 4 core discovery tools = 16 tools, ~5.3k tokens — a 92% schema
  reduction vs. `all`'s ~71k tokens) with full Pydantic argument validation, `action="help"`
  signatures, and unambiguous short action aliases. Added always-available `fl_search_tools`
  (search the full catalog including unloaded groups) and `fl_enable_toolsets` (dynamically
  add/remove groups, presets, or individual tools with MCP `tools/list_changed` notification).
- **Live audio capture without closing FL Studio & spectral masking analysis.** Added pure-stdlib
  Windows WASAPI shared-mode loopback capture (`ctypes` COM, zero extra packages) plus
  cross-platform `sounddevice` input/loopback device support (e.g. BlackHole on macOS). Added
  `audio_list_loopback_devices`, `audio_capture_live`, `mixer_listen` (live section audition +
  BS.1770 LUFS / True Peak / LRA / 6-band tonal balance / reference diff), and
  `mixer_compare_masking` (sequential A/B solo capture and 8-band spectral clash analysis with
  automatic solo/mute/transport restoration).
- **Scoped fast mix checkpoints, pruning, and per-action session rollback journal.** Added
  `tracks=[...]` scoping to `mix_checkpoint_save` (and switched automatic checkpoints in
  `mixer_organize`, `mixer_gain_stage`, `mixer_apply_intent`, and `mixer_apply_chain` to capture
  only affected tracks, skipping plugin parameter paging on fader/routing-only edits). Added
  `mix_checkpoint_delete` (single delete or prefix pruning via `prune_prefix`/`keep_latest`),
  plus zero-overhead in-session write journaling (`fl_history` and `fl_rollback` supporting
  `checkpoint`, exact `inverse`, and FL native `project.undo` strategies).
- **User & factory `.fst` preset loading, expanded FX intents, and mixing macros.** Added
  `plugin_search_presets` (deduplicating user presets over factory presets under FL's
  `Plugin presets` and `Mixer presets`) and optional `preset` parameter on `mixer_load_effect`.
  Expanded calibrated FX intents from 15 to 19 (`de_ess`, `saturate_warm`, `stereo_widen`,
  `mono_bass`). Added `mixer_setup_sidechain`, `mixer_setup_send`, and `mixer_auto_fix`
  (all `dry_run=True` by default with scoped rollback checkpoints).
- **Offline copy-on-write `.flp` arrangement patching, asset audit, and version diff.** Added
  `project_flp_arrange` (places/replaces pattern clips, timeline markers, and Playlist track
  names in a new `.flp` copy while preserving untouched FL events including FL 26 `172` escape
  chunks byte-for-byte, verified by round-trip parse before atomic write), `project_audit_flp`
  (resolves `%FLStudioFactoryData%` / `%FLStudioUserData%` / `%Data%` macros, reports missing
  samples/plugins, unrouted channels, and unused patterns), and `project_diff_flp`.

### Improved

- `voice_to_midi.Note.as_piano_roll_note` now accepts optional `quarters_per_bar` (default `4.0`)
  instead of hardcoding 4/4 timing.
- Updated `README.md` tool-group counts (213 default tools) and `mcpb/manifest.json` preset guidance.

## [0.7.1] — 2026-12-05

Support for dynamic mixer FX slot counts (up to 25 slots per track) in FL Studio 2026.2, verified live on FL Studio 26.2.0.5858 (API 45).

### Fixed

- **Dynamic mixer FX slot capacity (FL Studio 2026.2+).** The bridge now queries
  `mixer.getSlotCount(track)` through a single `_slot_count(track)` helper (with a 10-slot
  fallback on older FL builds without the API) across `mixer.fxSlots`, `mixer.trackInfo`,
  `plugins.listMixerTrack`, `mixer.setSlot`, `mixer.loadEffect`, mixer layout/snapshot,
  and checkpoints instead of hardcoding 10 slots. `fx_intents.resolve_target` now
  validates explicit `slot` indices against the live `mixer.fxSlots` response instead of
  rejecting indices above 9, and reports full-rack auto-load errors accurately. Updated
  MCP tool descriptions, server instructions, and `docs/FL_API_2026.md` accordingly.

## [0.7.0] — 2026-12-02

Calibrated musical FX intents, pure-Python `.mid` import/export, Mix Doctor v3, bulk mixer & auto-organize workflows, zero-config macOS virtual CoreMIDI wake, and FL Studio 2026 exclusives (197 default tools).

### Added

- **Calibrated musical FX intents & level-aware dynamics.** `mixer_list_intents` and
  `mixer_apply_intent` expose 15 musical FX intents with dry-run previews, optional stock
  effect loading, track-output peak-aware compression/limiting thresholds, checkpointed
  application, readback verification, and unit-aware third-party control matching (including
  bare `Ratio` controls).
- **Pure-Python Standard MIDI File (`.mid`) import & export.** `piano_roll_import_midi` and
  `piano_roll_export_midi` read SMF formats 0 and 1 and write format 0 using only the
  standard library — preserving native project PPQ, score meter (such as `7/8`), and MIDI
  channel ↔ FL note color mapping, skipping muted notes by default (`include_muted`),
  reporting same-pitch overlaps, bounding untrusted input size/event/note counts, and
  validating `.mid`/`.midi` export destinations (including Windows extended-length paths and
  ADS/device-name rejection).
- **Bulk Mixer edits, auto-organize & named colors.** `mixer_bulk` applies validated,
  linear-time regex/index edits (mute, unmute, solo, unsolo, color, route, reset solos,
  unmute all) with `dry_run` preview; `mixer_organize` plans and applies insert allocation
  and optional stem buses with channel-identity-verified checkpoint rollback and unreadable-route
  guards. Named colors (e.g. `orange`, `cyan`) work across mixer, channel, pattern, and
  playlist color setters with strict validation on writes.
- **Mix Doctor v3 & 11 stock FX chains.** Added EQ overlap clash, missing high-pass filter,
  post-final-limiter FX ordering, and ungrouped-stem bus diagnostics to `mixer_diagnose`
  (tagging suggestions unavailable in `lean` mode), and expanded the stock FX catalog from
  5 to 11 chains.
- **Zero-config macOS virtual CoreMIDI wake.** Automatically creates an `fLMCP` CoreMIDI
  virtual source (`MIDISourceCreate` / `MIDIReceived`) when no matching destination exists,
  preserves the live virtual endpoint across `fl_reconnect`, distinguishes unverified virtual
  delivery (`midi_wakes == 0`) in `flmcp doctor`, and translates macOS AppleScript focus,
  missing-FL, and permission errors cleanly.
- **FL Studio 2026 exclusives & targeting consistency.** Added capability-gated
  `channel_reroll_loop_starter`, `playlist_select_tool` (including official `interpolate` /
  `EETool_IP`), and `piano_roll_set_timeline_selection`, plus explicit `channel`/`pattern`
  targeting on `voice_to_piano_roll`, `voice_notes_to_piano_roll`, and
  `gen_emit_drum_pattern_notes`.

### Fixed

- **Piano Roll safety & correlation.** Require successful explicit target selection across
  direct Piano Roll edits and generators, block target-switching controller calls (including
  `pattern_select`) while a Piano Roll request is queued, correlate pyscript state files by
  unique `request_id`, preserve original notes on failed appends (`clear_first=False`), and
  restore legacy `tsnum * steps_per_beat / 4` timing for compound step divisions.
- **Channel Rack global indexing & Python 3.14 compatibility.** Pass `useGlobalIndex=True`
  in `channels.setTargetFxTrack` for filtered Channel Racks and replace deprecated
  `Path.is_reserved()` in checkpoint validation (zero deprecation warnings on Python 3.14).

## [0.6.1] — 2026-11-29

Tool schema quality, sibling disambiguation, Glama inspection readiness, and refreshed demo.

### Improved

- **100% JSON Schema parameter descriptions and tool disambiguation.** Added explicit
  `Field(description=...)` metadata to all 463 parameters (including nested Pydantic
  `$defs` models and prompt arguments), cleanly dedented every tool docstring with
  `inspect.cleandoc`, and expanded action/usage/sibling guidance across all 188 default
  tools and server instructions.
- **Registry container, docs, and demo.** Added a minimal stdio `Dockerfile` alongside
  `glama.json` for automated MCP registry inspection, refreshed `docs/demo.gif` on FL
  Studio 26.1.7, and documented live macOS CoreMIDI verification results in `README.md`.

## [0.6.0] — 2026-11-29

Safe mixing, real audio ears, FL-native piano roll & rhythm controls, offline `.flp`
inspection, and CoreMIDI wake on macOS.

### Added

- **Mix checkpoints and verified rollback.** `mix_checkpoint_save`, `mix_checkpoint_list`,
  `mix_checkpoint_diff` and `mix_checkpoint_restore` (with `dry_run`) capture mixer
  controls, routing, EQ, FX slots and plugin parameters outside FL's scanned folders and
  verify restores by readback.
- **Section auditioning, auto-gain-staging and stock FX chains.** `arrangement_set_selection`
  and `arrangement_clear_selection` let `mixer_peak_watch` and `mixer_diagnose` loop a
  specific bar range (`start_bar`/`end_bar`) and restore the transport afterwards.
  `mixer_gain_stage` previews (`dry_run=true`) and applies peak-based fader staging after
  saving a checkpoint. `mixer_list_chains` and `mixer_apply_chain` load and tune five
  stock FL effect chains (`vocal_clean`, `drum_bus`, `bass_control`, `master_gentle`,
  `parallel_reverb`).
- **CLI rendering and BS.1770 loudness / reference analysis.** `project_render` now
  renders saved `.flp` projects (`wav`, `mp3`, `flac`, `ogg`) through FL Studio's CLI
  while interactive FL is closed. `audio_loudness_report` measures ITU-R BS.1770-4 gated
  LUFS, LRA, True Peak (4× oversampled dBTP), crest factor, 6-band tonal balance and
  stereo/low-end correlation. `audio_compare_reference` diffs a mix against a reference
  track with prioritized EQ, level and stereo suggestions.
- **Offline `.flp` inspection.** `project_inspect_flp` parses saved `.flp` projects in
  pure Python (including FL 26 extended events and 88-byte playlist rows), reporting
  metadata, sample and wrapped plugin paths, channel routes, patterns, mixer names,
  arrangements, playlist tracks, clips and markers in project ticks.
- **FL-native piano roll and FL 2025/2026 rhythm APIs.** Piano-roll notes and generators
  follow the score's meter (`tsnum`/`tsden`). Added `piano_roll_edit_notes` (filtered
  in-place edits) and native `slide`, `porta`, `color`, `fcut`, `fres`, `pitchofs`,
  `release` and `muted` fields. Added `channel_get_step_params`, `channel_set_step_param`
  (including `repeat` for hi-hat rolls), `channel_fill_steps`, `plugin_fpc_pads`,
  `pattern_move`, `pattern_duplicate_data`, track EQ in Hz/dB (`mixer_set_eq_band`
  `gain_db`/`freq_hz`/`bandwidth`), and timed note-offs on `channel_trigger_note`.
- **macOS CoreMIDI wake & repeat trigger.** Native `ctypes` CoreMIDI wake backend and
  IAC diagnostics in `flmcp doctor`, plus a best-effort frontmost `Cmd+Opt+Y` piano-roll
  trigger with manual fallback.
- **One-call overview, batches and curated toolsets.** Added `project_snapshot`,
  `fl_batch` (up to 32 ordered actions), and the `mix` preset (54 tools). Expanded `lean`
  (52 tools) with mixing and undo essentials.
- **CLI improvements.** Added Codex CLI config registration/removal (`--client codex`),
  `flmcp doctor --fix`, and opt-in Windows loopMIDI installation (`--install-loopmidi`).

### Changed

- Legacy guaranteed-fail API placeholders (9 tools) are hidden from the default catalog
  (188 supported tools) and require explicit opt-in via `FLMCP_TOOLSETS=all,unsupported`.
- Updated the *Project Overview* and *Review a Mix* prompts and server instructions to use
  `project_snapshot`, mix checkpoints, section auditioning and project-meter bars.

### Fixed

- `ComposeWithLLM.pyscript` now resolves its directory from `__file__` (matching the
  controller bridge), fixing OneDrive-redirected Documents and relocated FL user data
  folders. `file_bridge.py` resolves `FLMCP_USER_DATA_DIR` dynamically.
- Piano-roll menu navigation accounts for promoted single-script subfolders and detects
  duplicate script names instead of selecting the wrong entry.
- `audio_melody_to_piano_roll`, `gen_emit_dnb_groove` and `song_to_dnb_flip` accept
  `channel`/`pattern` targets, with independent `drum_channel`/`bass_channel`/`melody_channel`
  routing on `song_to_dnb_flip`.
- Stabilized `test_partial_response_is_retried` under CPU load and detached `loopMIDI`
  stdio handles during `install` / `doctor --fix`.

## [0.5.0] — 2026-11-23

Mixing by measurement: a mix diagnosis, peaks held over playback, faders in dB
and plugin parameters in their own units.

### Added

- **`mixer_diagnose`** reviews the whole mix and lists problems worst first:
  Master clipping or short on headroom, hot inserts, inserts that send nowhere,
  solos left on, bypassed slots and switched-off FX chains, muted inserts that
  carry channels, silent tracks, faders pushed above +3 dB and channels playing
  straight into Master. Each finding carries its evidence, a fix and usually
  the tool call that applies it. With `listen_seconds` it plays the song first
  and judges the loudest moment, not one instant. The *Review a Mix* prompt
  starts with it.
- **`mixer_peak_watch`** plays for a few seconds (or listens to what's already
  playing) and holds each track's loudest peak, in linear and dBFS.
- **`plugin_set_param_value`** sets a plugin parameter to a value in its own
  units, such as "-6 dB", "2.5 kHz", "120 ms" or "30%". The bridge searches
  the normalized value whose display text matches, in one FL callback, and
  reports `verified`, `clamped` and the parameter's range. It leaves
  non-numeric parameters unchanged.
- **`mixer_set_volume_db`** sets a fader in dB through FL's fader law and
  checks what FL then shows (within 0.05 dB).
- **Load effects into the mixer.** `mixer_load_effect` puts any effect from
  FL's Plugin database (FL's own or any plugin the Plugin Manager scanned) into a track's next
  free FX slot, by name. `plugin_search` lists the database. The
  `ui.launchAudioEditor` trick comes from karl-andres/fl-studio-mcp#10.
- **FX slot control.** `mixer_set_slot` turns a slot on or off and sets its
  mix (dry/wet). `mixer_set_slots_enabled` toggles a track's whole FX chain.
  `mixer_fx_slots` now reports each slot's state and mix.
- **`mixer_peaks`** reads the meters of one or every mixer track (linear, dBFS
  and a clipping flag), so a model can check levels while FL plays.
- **Recording options.** `transport_recording_options` and
  `transport_set_recording_options` read and set the metronome, count-in,
  wait for input, loop record and step edit, and toggle overdub. Peaks and
  overdub/loop record were suggested in #5 by @marcostolosa.

### Fixed

- `mixer_load_effect` loads presets from another drive than FL's (it copies
  them to the temp folder first, because FL takes only relative paths), uses
  the folder of the FL that runs the bridge rather than the registry's (which
  every installed FL version shares), and resolves relative preset paths.
- Resolving an effect by name matches names only, so "fruity delay" no longer
  also matches "Fruity Reeverb 2" through its "Delay reverb" category. Only a
  real "x64" suffix is stripped from plugin names ("Max64" stays).
- `mixer_set_slot` and `mixer_set_slots_enabled` report the state they set,
  because FL's readback lags within a call.
- `transport_set_recording_options` is no longer marked idempotent: it can
  toggle overdub.
- A Windows API buffer is freed even when looking up the Documents folder fails.
- The FL user data folder follows a Documents folder moved to OneDrive and the
  path in FL's registry settings. `FLMCP_USER_DATA_DIR` overrides it.

### Changed

- GitHub Actions run on their Node 24 releases.

## [0.4.0] — 2026-11-22

Works on FL Studio 2025 and 2026 again, on MCP SDK 2.x, and installs with one
command.

### Breaking

- **The PyPI distribution is now `flmcp-studio`.** `fl-studio-mcp` on PyPI belongs
  to a different project, and PyPI rejects `flmcp` as too similar to `f1-mcp`.
  Install with `uvx flmcp-studio install`. The command is `flmcp` (plus a
  `flmcp-studio` alias for uvx). The import package (`fl_studio_mcp`) and the
  legacy `fl-studio-mcp` command stay. The MCP client entry is renamed to
  `flmcp`, and `flmcp install` removes the old `fl-studio-mcp` entries.
- **The TCP bridge is gone.** FL Studio 2025/2026 run controller scripts in a
  sandboxed sub-interpreter without threads or sockets (#1). The bridge now
  uses a file transport (protocol 2). Re-run `flmcp install` so FL gets the new
  `device_FLStudioMCP.py`.
- **Requires `mcp>=2.3,<3`.** The server moved from the removed
  `mcp.server.fastmcp` to `mcp.server.mcpserver` (#3).

### Added

- **Claude Desktop bundle (`mcpb/`).** `npx @anthropic-ai/mcpb pack mcpb`
  builds `flmcp-<version>.mcpb`, a one-click install for Claude Desktop that
  runs the PyPI package with uv and exposes the tool groups and the timeout as
  extension settings. CI validates and packs it on every push.
- **File + MIDI-wake transport (protocol 2).** Atomic command and response
  files, a once-a-second heartbeat with bridge/FL/API versions, a
  cross-process lock, `time_ns` ids that survive clock rollback, stale-command
  suppression on FL start, batched actions, and fail-fast "bridge unavailable"
  when FL isn't listening. An optional CC 119 / ch 16 wake through a loopMIDI
  port named `fLMCP` brings round-trips down to tens of milliseconds.
  Thanks to @cgradusov (#2) and @marcostolosa (#4, #5), whose PRs first proved
  a file-based transport inside FL 2025's sandbox.
- **`flmcp` CLI.**
  - `flmcp install` copies the FL scripts into FL's real user data folder,
    creates the loopMIDI port, assigns the controller, and registers the server
    with Claude Desktop, Claude Code, Cursor and VS Code, backing up configs
    first.
  - `flmcp doctor` checks files, outdated scripts, the MIDI port and controller
    assignment, FL process, heartbeat, live ping and version mismatch.
  - `flmcp config` prints per-client snippets, including Codex.
  - `flmcp uninstall` removes everything again.
  - Running `flmcp` with no arguments starts the server, so `uvx flmcp-studio` just
    works.
- **The FL scripts ship inside the wheel**, so installing from PyPI/uvx needs no
  git clone.
- **MCP 2 features.** Every tool has a title and read-only / destructive /
  idempotent annotations, and returns structured output.
- **6 guided prompts:** *Make a Beat*, *Write a Chord Progression*, *Hum to
  Melody*, *Flip Audio to Drum & Bass*, *Review a Mix*, *Project Overview*.
- **Toolsets:** `FLMCP_TOOLSETS` (`all`, `core`, `lean` or any group list) and
  `FLMCP_DISABLE_TOOLS`. The new `fl_list_toolsets` tool lists them.
- **FL Studio 2026 API support** (gated, so FL 2024/2025 keep working):
  - `pattern_set_length`, which really sets the length now (in bars, beats or
    steps; FL's unit turned out to be steps, not beats as documented).
  - New `pattern_clear` tool, which empties a pattern's notes and steps.
  - `pattern_clone` can copy into a chosen pattern (`dest_index`).
  - New `channel_get_swing` / `channel_set_swing` tools for the Channel rack swing.
  - New `ui_show_picker` tool, which opens the plugin or project picker.
  - `project_metadata` reports title, author and genre.
  - `mixer_count` reports `insert_count`.
- `fl_introspect` tool, backed by the new `meta.introspect` bridge action. It
  lists which scripting functions the running FL build exposes, with optional
  docstrings.
- `fl_ping` warns when the bridge script inside FL is older than the server and
  tells you how to update it.
- `server.json` for the official MCP Registry (`io.github.geezoria/flmcp`).
- CI on Windows/macOS/Linux × Python 3.10/3.12/3.13 with a wheel smoke test,
  issue and PR templates, `CONTRIBUTING.md`, `SECURITY.md`, `AGENTS.md`, and a
  generated `docs/TOOLS.md` (`scripts/gen_tools_doc.py`).
- `docs/FL_API_2026.md`: FL 2026 scripting API changes (API 45).
- `scripts/live_check.py` (replaces `smoke_test.py`) runs every read-only tool
  against a running FL through the real MCP server. With `--write` it also runs
  the edits, each one restored afterwards, a pattern lifecycle, and every
  piano-roll tool on a scratch pattern. 104 checks pass on FL 26.1.7.

### Changed

- `scripts/install_windows.ps1` / `uninstall_windows.ps1` are thin wrappers
  around `flmcp install` / `flmcp uninstall`.
- Bridge, CLI and FL user data folder detection honour FL's *Shared data*
  registry setting and `FLMCP_BRIDGE_DIR`.
- Rewrote README, ARCHITECTURE and LIMITATIONS for the new transport.
- **Piano-roll tools need no setup on Windows.** The server runs ComposeWithLLM
  from the piano roll's Tools menu with posted window messages, so it doesn't
  depend on the script being the selected one, on focus, or on Ctrl+Alt+Y. FL
  doesn't come to the front and the mouse and keyboard stay free. It falls
  back to the hotkey, and results report which one ran in `trigger`
  (`tools_menu` or `hotkey`).

### Fixed

- Tool errors reach the model. MCP 2 replaces any exception that isn't a
  `ToolError` with "Error executing tool X", so the model never learned that a
  bridge call failed with, say, a bad index, or that a call timed out. Every
  tool now passes its error text on.
- Mixer tools check the track against the project's inserts. FL 2026 projects
  can have fewer than 125. FL raised a bare "Index out of range" for most
  calls, and `channel_route_to_mixer` silently routed to the last insert
  instead.
- `channel_solo` can unsolo. On FL 26.1.7 a second `soloChannel()` call
  doesn't undo a solo, so the other channels stayed muted. The bridge now
  unmutes every channel, as FL's own Solo button does. Found by an end-to-end
  run through Claude Code.
- `transport_play` reports the state it switched to. FL's `isPlaying()` lags
  within a callback, so the tool used to answer `is_playing: false` right after
  starting playback.
- When ComposeWithLLM doesn't answer, the piano-roll tools empty the request
  queue. Queued edits used to run on the next unrelated script run.
- `pattern_clear` no longer returns `cleared: false` after a successful clear.
  FL 26.1.7 clears without asking for confirmation.
- Pattern tools no longer treat `patterns.patternCount()` as the highest
  pattern index. It is 0 in a fresh project even though *Pattern 1* exists,
  so `pattern_set_length` and friends rejected valid patterns, and
  `pattern_create` / `pattern_list` could miss or overwrite patterns after a
  gap. Indices are now checked against `patternMax()`, and "in use" means
  having content or a custom name.
- `pattern_clone` reports the index FL really cloned into.
- `flmcp doctor` no longer reports a working bridge as broken on FL 2026.
  There, FL never calls the script's `OnIdle`, so the heartbeat only refreshes
  on MIDI wakes. Doctor now pings through a wake, and it treats a missing
  loopMIDI port as a real problem.
- Transport tools now act on the song while a plugin window has focus. FL
  sends `transport.start/stop/record` to a focused plugin that has its own
  transport, such as Edison, so `transport_stop` could leave the song playing.
  The bridge first moves focus to the Playlist and reports `refocused_from`.
  The automation recorder does the same.
- Automation recording works on FL 2026. Arming Record opens FL's "What would
  you like to record?" prompt. The recorder used to start playback in the same
  callback, which closed the prompt and cancelled the arm. Its points then
  failed with "Operation unsafe at current time", and the end of the run could
  leave Record armed. The bridge now runs the recording as a state machine over
  ticks. It arms, waits for the prompt to be answered, starts playback, and
  counts point times from there. It retries a point that hits "unsafe", then
  stops and disarms without ever arming Record again. On Windows the server
  answers the prompt with *Notes and automation*, and the result says so.
  Verified on FL 26.1.7: a mixer-volume ramp recorded into the pattern and
  played back. The heartbeat reports the recorder's state, and the client
  keeps waking FL until the run ends.
- Plugin tools work on FL 2026. `plugins.getParamValueString` takes at most 4
  arguments there, not the 5 in the API stubs, so `plugin_get_param` and
  `plugin_set_param` failed with a `TypeError`. `plugin_params` swallowed the
  same error and returned an empty list. The bridge now handles both forms, and
  `plugin_params` reports a failing parameter instead of dropping it. On a
  sampler or an empty slot the tools return `no plugin at …` with a hint.
  `plugin_set_param` returns the value it set, because FL reports a mixer
  effect's old value until the next callback. Verified on FLEX and on
  Emphasizer.
- `playlist_list_markers` lists marker names through
  `arrangement.getMarkerName`. It used to return nothing. FL exposes no marker
  positions.
- "Operation unsafe at current time" errors now name the FL dialog that is in
  the way (Windows). `transport_record` reports when the record prompt opened,
  and `ui_focused_window` returns `focused_form_caption`.
- `flmcp doctor` reports when more than one FL Studio instance is running.
  They share the bridge folder, so they race for commands and a single call
  can run in both.
- `flmcp install` now really assigns the controller. It also writes the MIDI
  input's `Type="-3"`, which marks a script controller. Without it FL ignored
  `ScriptFolder`, and users had to pick *fLMCP Bridge* in MIDI Settings by
  hand. `flmcp doctor` warns when an input names the bridge with another Type.
  Verified end to end on FL 26.1.7: with FL closed, the registry was reset to a
  fresh state, then install ran and FL started. The bridge answered without
  any clicks.

## [0.3.0] — 2026-06-17

### Added — polyphonic transcription (Spotify Basic Pitch)

- **`polyphonic=True` flag** on `voice_record_and_transcribe`,
  `voice_transcribe_file`, `voice_to_piano_roll`, `audio_analyze`,
  `audio_melody_to_piano_roll` and `song_to_dnb_flip`. When set, transcription
  uses Spotify Basic Pitch (ML, polyphonic) instead of the default monophonic
  pyin engine — so chords, guitar strums, piano and full-mix melodic content
  come through with overlapping notes preserved. Default stays monophonic
  (lightweight, no extra deps). This finally makes `song_to_dnb_flip`'s melody
  extraction faithful to chordal sources.
- New engine functions `transcribe_polyphonic()` and the pure, unit-tested
  converter `_basic_pitch_to_notes()` in `voice_to_midi.py`; `analyze_audio()`
  gained a `polyphonic` parameter. Verified end-to-end against the real Basic
  Pitch library (a C-major triad transcribes to 3 simultaneous notes).
- New `[polyphonic]` extra with the Basic Pitch runtime deps, and a
  `-Polyphonic` switch on the Windows installer.
  - **Note:** `pip install basic-pitch` is broken on Python 3.12 (it pins
    `tensorflow<2.15.1`, which has no 3.12 build). fLMCP installs Basic Pitch
    with `--no-deps` and runs inference on the **ONNX** runtime instead (no
    TensorFlow). The installer's `-Polyphonic` switch does this automatically;
    manual users run `pip install "fl-studio-mcp[polyphonic]"` (now `flmcp-studio[polyphonic]`) then
    `pip install basic-pitch --no-deps`.
- Tools now report which `engine` produced the notes.

## [0.2.0] — 2026-06-17

A correctness, robustness and testability pass. Every change below was verified
against the official [FL Studio API stubs](https://pypi.org/project/fl-studio-api-stubs/)
where it touches the FL API, and the offline test suite grew from 15 to 63 tests.

### Fixed — correctness bugs

- **Colors were red/blue swapped.** FL Studio stores colors as `0xRRGGBB`
  (verified via `utils.RGBToColor(255,0,0) == 0xFF0000`), but the bridge encoded
  and decoded them as `0xBBGGRR`. Every color set through fLMCP showed up with
  red and blue swapped in FL. `_color_to_int` / `_int_to_color_hex` now use the
  correct byte order, accept `[r,g,b]` lists, and mask the high byte on read.
  Covered by `tests/test_bridge_helpers.py`.
- **`channel_set_pitch` set the wrong thing.** It used `setChannelPitch` mode 0,
  which is a *factor of the pitch-bend range* (`-1..1`), not semitones — so a
  request for "12 semitones" clamped to max bend. It now uses mode 1 (cents,
  `semitones × 100`), the only non-broken semitone path in FL's API, and reports
  `pitch_semitones` + `pitch_cents`.
- **`channel_solo` / `mixer_arm` ignored the requested state.** Both FL functions
  are toggle-only, so passing `solo=true` / `armed=false` did nothing meaningful.
  They now read the current state and toggle only when it differs.
- **`playlist_mute_track` / `playlist_solo_track` ignored the requested state.**
  Now use FL's value argument (`-1` toggle, `0/1` set) to honor `muted` / `solo`.
- **`channel_*_step_sequence(pattern=…)` ignored the pattern.** FL's grid-bit API
  only reaches the selected pattern; the bridge now jumps to the requested
  pattern and restores the previous selection afterwards.
- **`ui_focused_window` returned garbage.** It called `ui.getFocused(-1)`, but
  that function reports whether a *specific* widget is focused. It now scans the
  known windows and returns the focused window name + `focused_form_id`.
- **`channel_mute` used inconsistent index space.** Reads used the global channel
  index while the write used the local index; both now use the global index, and
  the write uses FL's direct value argument.
- **`song_to_dnb_flip` sub-bass octave** comment/code/hint disagreed; aligned to
  MIDI 24–35 (C1–B1).

  The next group were all the same class of error — FL functions have a
  `mode` / `pickupMode` argument *before* `useGlobalIndex`, and the bridge was
  passing `True` (intending "global index") into that earlier slot:

  - **`channel_info.volume` was wrong.** `getChannelVolume(i, True)` set
    `mode=True`, returning the value in **decibels** from the local index, not
    the normalized 0..1 global value. Now `getChannelVolume(i, False, True)`,
    with `volume_db` reported separately.
  - **`channel_set_volume` / `channel_set_pan` set `pickupMode=1`** instead of
    using the global index. Now pass `(…, 0, True)` (pickup off, global index).
    Same fix in the channel-volume / channel-pan automation paths.
  - **`plugin_set_param` and the value-string read set `pickupMode`** instead of
    `useGlobalIndex` — channel-plugin parameters were read/written against the
    wrong index space. Now pass the explicit `pickupMode=0` slot.
  - **`channel_*_grid_bit` / step-sequencer ops used the local index**; now use
    the global index to match the rest of the channel API.
  - **`channel_quick_quantize` called `quickQuantize()` with no arguments**, but
    `index` is required — it would have raised `TypeError` in FL. Now passes the
    channel index explicitly.
- **`plugin_set_preset` / `playlist_refresh` called non-existent FL functions**
  (`plugins.setPreset`, `playlist.refresh`) — they would have raised
  `AttributeError`. Both now degrade gracefully with a clear note.
- **`ui_show_window("plugin")` used a bogus window id.** `midi.widPlugin` does
  not exist; FL has `widPluginEffect` (6) and `widPluginGenerator` (7). The
  window map now uses the real constants and adds `plugin_generator` /
  `plugin_effect` names.

  Every FL API call the bridge makes (224 references; 105 distinct real calls)
  was cross-checked against the official API stubs as part of this pass.

### Fixed — robustness

- **The server no longer needs the audio extras to start.** `numpy` / `librosa` /
  `sounddevice` / `soundfile` were imported at module load, so a base install
  (without the — previously non-existent — `[audio]` extra) failed to boot the
  *entire* server, killing transport/mixer/everything. These are now imported
  lazily, only when a voice/audio tool actually runs. Guarded by
  `tests/test_lazy_imports.py`.
- **Missing `[audio]` extra.** The README told users to `pip install
  "fl-studio-mcp[audio]"`, but `pyproject.toml` defined no such group. Added
  `audio`, `gui` and `dev` optional-dependency groups; the Windows installer now
  installs `[audio,gui]` by default (`-SkipAudio` to opt out).
- **Friendly errors when audio deps are missing.** Voice/audio tools return a
  structured `{ok: false, error: "...pip install fl-studio-mcp[audio]..."}`
  instead of an `ImportError` traceback.
- **Automation no longer freezes FL.** `automation_record_*` previously slept
  between points *inside `OnIdle`*, blocking FL's main thread and freezing the UI
  for the whole clip. Rewritten as a non-blocking scheduler that applies points
  by monotonic deadline across idle ticks; tools return immediately with
  `{"mode": "async"}`.
- **The FL bridge is now importable offline.** Its FL-only imports are guarded,
  so the pure helpers (color, position mapping, the handler table) can be unit
  tested without FL Studio.

### Added — features

- **Generators honor `channel` / `pattern`.** `gen_emit_chord_progression`,
  `gen_emit_melody`, `gen_emit_bassline` and `gen_emit_arpeggio` accepted a
  `channel` argument that was silently ignored. When the TCP bridge is online,
  the target channel's piano roll is now opened automatically before the notes
  are written.
- **Piano-roll tools accept optional `channel` / `pattern`** for the same
  auto-routing, matching the documented signatures.
- **`voice_notes_to_piano_roll` gained `quantize_grid_sec`** and validates the
  scale name.

### Removed

- **`fl_bridge/piano_roll/fLMCP_bridge.pyscript`** — dead, never installed, and a
  footgun: it tried to bind a second TCP server on the same port (`9876`) as the
  device script. Nothing referenced it.

### Tests / tooling

- New: `test_voice_to_midi.py`, `test_audio_analysis.py`, `test_bridge_helpers.py`,
  `test_audio_dnb.py`, `test_file_bridge.py`, `test_lazy_imports.py`; expanded
  `test_generators.py` and `test_server_build.py`. 15 → 63 tests, all offline.
- `pyproject.toml`: project URLs, classifiers, keywords, `[tool.pytest.ini_options]`,
  version bumped to `0.2.0`. Added a top-level `LICENSE` file (MIT).

## [0.1.0] — 2026-04-22

- Initial release: 159 MCP tools + 7 resources covering transport, patterns,
  channels, mixer, plugins, piano roll, playlist, arrangement, automation,
  project, UI, high-level generators, voice-to-MIDI and audio-file analysis.
