# fLMCP — Known limitations

Most live editing limits come from FL Studio's public Python API
([FL Studio API Stubs reference](https://il-group.github.io/FL-Studio-API-Stubs/)).
Offline tools operate directly on saved `.flp` files and have different
capabilities and constraints — many operations that FL's live scripting API
cannot perform are now supported offline with round-trip verification.

## FL Studio 2026.2 compatibility and security

fLMCP is verified on **FL Studio 2026.2**. The live bridge reads each mixer
track’s current capacity with `mixer.getSlotCount` (up to **25 dynamic FX slots**),
and binary `.flp` grafting (`patch_mine`, `project_flp_build`, `.flp` transactions)
likewise harvests and grafts up to 25 FX slots (indices 0–24) on FL 2026.2+ targets
while keeping pre-26.2 targets strictly at 10 slots (indices 0–9).

**Update older versions to FL Studio 2026.2 or later immediately.** Opening a
malicious project in older versions can trigger arbitrary code execution through
the shared bitmap parser. See [Image-Line’s security advisory](https://support.image-line.com/action/knowledgebase?ans=1020).

`project_inspect_flp`, `project_audit_flp` and `project_diff_flp` parse binary
`.flp` files offline in pure Python without launching FL Studio or running plugin
parsers. These checks cannot establish that a project is safe to open.

## Supported offline vs. live API limits (summary)

| Capability | Live FL API (open project) | Offline `.flp` / CLI path |
| --- | --- | --- |
| Playlist clip placement, deletion, move & section duplication | ❌ Not exposed in FL's Python API | ✅ Full support via `project_flp_arrange`, `project_flp_build`, `project_arrange_song`, and surgical `project_tx_queue` ops (`move_clips`, `delete_clips`, `duplicate_section`) |
| Pattern note edits & odd time signatures (`7/8`, `5/4`, …) | ✅ Piano Roll script uses active score's base meter (no per-marker shifts) | ✅ `ev 17`/`ev 18` project meters, mid-song meter markers, full 24-byte `ev 224` notes (`fine_pitch`, `release`, `mod_x`, `mod_y`, `group`), surgical `replace_pattern_notes` / `transpose_pattern` |
| Automation clips & parameter links | ⚠️ Live transport recording only (`automation_record_*`, follows FL's recording filter) | ✅ Native `ev 234` envelopes **and** `ev 227`/`ev 230` parameter links + mapping formulas (e.g. `"1-Input"`) verified on FL 2026 |
| Mixer routing, bus sends & silent sidechains | ✅ `mixer_route` / `mixer_set_send_level` | ✅ `ev 235` routing bitmasks + `ev 225` send levels (`0.0` sidechain to `1.0`), cycle-checked, via `flp_build` and `set_mixer_routing` |
| Loading instruments (generators) | ✅ Windows: `channel_load_instrument` hands the `.fst` to the running FL · ❌ macOS: `ui_show_picker("plugin")` opens the picker | ✅ `project_flp_build` and `project_midi_to_flp` default to `auto_graft_factory=True`, automatically grafting installed FL Studio factory generator `.fst` presets (including character-matched presets from FL's factory library, e.g. `Sytrus`, `FLEX`, `3x Osc`, `FPC`) so generated tracks are immediately audible without manual Patch Mine setup — plus explicit `patch_path`/`patch_graft`/`patch_mine_match` grafting. Bare generator channels emit truthful warnings only when no matching `.fst` exists or `auto_graft_factory=False` (see [Plugins](#plugins)). |
| Project rendering | ❌ Requires interactive FL to be closed (live stem bounce via `mixer_bounce_stems` captures audio live; instant headless `.flp` audio preview via `project_flp_preview` renders in <1 s while FL stays open) | ✅ Multi-format (`wav`, `mp3`, `flac`, `ogg`), `/Z` zipped loop package export, `wait_for_fl_close_sec` queueing, cancellation, BS.1770 loudness analysis, and instant headless DSP/pedalboard preview (`project_flp_preview`) |
| Opening / creating projects | ⚠️ `project_sync_handoff(mode='reload_after_edit')` opens a saved `.flp` in the running FL. On Windows it refuses while FL has unsaved changes. ❌ A new project needs FL's UI | ✅ Compile standalone `.flp` files from scratch (`project_flp_build`, `project_midi_to_flp`, `audio_remix_to_flp`) |

## Tool verification status

Live tools are validated against the public API stubs and checked against a
running FL Studio 2026 instance. Legend:

- ✅ **verified** — function exists in the public stubs, signature matches,
  the bridge calls it correctly.
- ⚠️ **limited** — works, but only partially (e.g. toggle-only, no read-back).
- ❌ **not exposed** — the FL Python API does not provide this; the bridge
  returns a structured error explaining the workaround.

Legacy placeholders for unavailable operations can be enabled with `FLMCP_TOOLSETS=all,unsupported`.

## Per-area limits

### Patterns
- ✅ create (`setPatternName` on new index), rename, select, list, color,
  clone, find-by-name, next/prev
- ❌ `pattern_delete` — FL has no `deletePattern()`. Bridge soft-deletes by
  emptying the name; pattern remains in the pool.
- ✅ `pattern_set_length` (bars, beats or steps) and `pattern_clear` — **FL Studio 2026
  (26.1 / 26.1.3) or newer**, via `patterns.setPatternLength` /
  `patterns.clearPattern`. Older FL returns `ok: false` with a hint; there,
  length still follows the notes / step grid.
- ⚠️ `pattern_clear` cleared notes and steps at once on FL 26.1.7+. An earlier
  check saw FL show a **Confirm dialog** first. FL (and the bridge) then wait
  until the user answers it, and the tool reports `pending_confirmation`.
- ✅ `pattern_clone` into a chosen pattern (`dest_index`) — FL 2026.1.1+.
- ✅ **Offline surgical pattern edits** — `replace_pattern_notes` and
  `transpose_pattern` in `project_tx_queue` edit existing pattern `ev 224` notes
  on saved `.flp` files while preserving every other event byte-for-byte.

### Channels

- Per-step graph edits and fills address the selected pattern and a global channel. Repeat accepts 0–14. Timed auditions send a note-off after up to 5000 ms on the server. MIDI and bridge latency affect the audible duration.
- ✅ name / volume / pan / color / mute / solo / route-to-mixer / step grid.
- ⚠️ `channel_set_pitch` — FL's `setChannelPitch` mode 2 ("semitones") is
  **broken** in the public API, and mode 0 is a factor of the bend range, not
  semitones. fLMCP therefore sets pitch in **cents** (mode 1, `semitones × 100`)
  and reports back `pitch_semitones` + `pitch_cents`. The result is clamped to
  the channel's configured pitch range, so large offsets may not fully apply.
- ⚠️ `channel_solo` — FL's `soloChannel` has no value argument (toggle only);
  fLMCP honours an explicit `solo=true/false` by toggling only when the current
  state differs.
- ⚠️ Step-sequencer get/set/clear for a **non-current** pattern — FL's grid-bit
  API only reaches the selected pattern, so fLMCP briefly jumps to the requested
  `pattern` and restores the previous selection afterwards.

### Playlist
- ✅ track vol/pan/mute/solo/name/color, editing tool selection (`playlist_select_tool`).
- ❌ **Live** `playlist_place_pattern`, `playlist_delete_clip`, `playlist_list_clips`
  — FL's public API has no clip-level accessors. **Offline workaround:** use
  `project_inspect_flp` to read saved clip positions, and `project_flp_arrange`,
  `project_flp_build`, `project_arrange_song`, or versioned surgical transactions
  (`project_tx_queue`: `add_placements`, `move_clips`, `delete_clips`,
  `duplicate_section`) on saved `.flp` files.
- ❌ **Live** `playlist_delete_marker` — not exposed.
- ⚠️ `playlist_add_marker` — works live via `arrangement.addAutoTimeMarker`.
- ⚠️ `playlist_list_markers` — live API exposes names only (no bar/tick positions);
  use `arrangement_jump_marker(+1/-1)` to step through them live, or
  `project_inspect_flp` to read exact tick coordinates and meter markers offline.
- ⚠️ `playlist_refresh` — no general "repaint the playlist" function is exposed
  (FL repaints automatically); the tool is effectively a no-op that nudges
  performance-mode live clips where available.

### Arrangement
- ⚠️ `arrangement_jump_marker(direction)` — works (single function: `jumpToMarker`).
- ❌ `arrangement_select`, `arrangement_list`, `arrangement_current` —
  multi-arrangement switching is **not** exposed in the current stubs (offline
  `project_inspect_flp` and surgical edits accept an explicit `arrangement_index`).

### Project

- ✅ **Offline `.flp` inspection, compilation & versioned surgical edits** —
  `project_inspect_flp`, `project_audit_flp`, and `project_diff_flp` inspect and
  diff saved projects offline (including 24-byte pattern notes, clips, marker
  positions, odd meters, automation links, and mixer routing).
  `project_flp_build`, `project_flp_arrange`, `project_midi_to_flp`,
  `project_arrange_song`, and batched `project_tx_*` transactions compile and
  surgically edit `.flp` files with round-trip verification and immutable version
  archives under `.flmcp/versions/`. Use `project_sync_status` and
  `project_sync_handoff` for live ↔ offline coordination (detecting
  dirty/diverged state and guiding safe save/reopen handoffs between live FL
  Studio and offline `.flp` edits). Live in-place editing of an open project
  still goes through FL's controller/piano-roll bridge.
- ❌ `project_new` and `project_open` require FL's UI. Legacy placeholders are
  available with `FLMCP_TOOLSETS=all,unsupported`. To
  open a saved project in the running FL, use
  `project_sync_handoff(mode="reload_after_edit")`. On Windows it runs
  `FL64.exe <file>`, which passes the file to the open FL (checked on FL 26.2.3).
  It refuses while FL has unsaved changes, records, shows a dialog, or runs
  twice, and then returns the *File → Recent files* steps. On macOS, `open -a`
  sends an Apple Event to the running FL.
- ✅ / ⚠️ `project_render` exports a saved `.flp` through the FL executable with
  **multi-format** output (`formats=["wav", "mp3", "flac", "ogg"]` via `/E`),
  **`/Z` zipped project export** (`export_zip=True`), cancellable background
  jobs, `wait_for_fl_close_sec` queueing, and automatic **BS.1770 loudness
  analysis** (`analyze_loudness=True`). **Close the interactive FL instance
  first** (or pass `wait_for_fl_close_sec`): while interactive FL is running, a
  second invocation hands its arguments to the running process and exits 0
  without writing audio. FL's CLI has no documented switch to force pattern-only
  mode or split mixer tracks — the default export follows the saved project
  context (a pattern-mode project with an empty playlist renders pattern audio).
  Use FL's Export dialog for split-track CLI exports, or `mixer_bounce_stems` to
  capture live stems while FL is open.
  [Image-Line command-line export reference](https://www.image-line.com/fl-studio-learning-content/fl-studio-online-manual/html/fformats_save_export.htm#commandline_export).
- ✅ `project_save`, `project_save_as` — via `transport.globalTransport(FPT_Save)`.
- ✅ `project_undo` / `project_redo` via `general.undoUp/Down`. The bridge first
  moves the focus out of a plugin window, because plugins with their own undo
  history take the command otherwise. `history_moved` says whether FL's history
  moved.
- ⚠️ `project_undo_history` — returns `count / position / last / hint`
  (per-index entry names are not exposed by FL).
- ✅ `project_metadata`, `project_version` — version returned as both int and
  `major.minor.patch` string.

### Mix checkpoints and audition
- Checkpoints store values exposed by FL. A restore verifies the resulting values
  and reports remaining differences. An added FX can be bypassed. Removing or
  replacing a plugin, or restoring its private internal state, requires FL.
  Project titles can be empty. Restore into the same project.
- Section bars are 1-based, with an exclusive end, measured in the project's
  base time signature. With older FL versions peak watching seeks to the start.
  Gain staging and reports describe the audio heard during the measurement.
- Loudness analysis handles mono and stereo. A full 400 ms block is needed for
  integrated or momentary loudness and 3 s for short-term loudness or LRA.
  Silence and unavailable measurements return JSON null.
- ✅ **Live audio loopback & exclusive ASIO diagnostics** — On Windows 10 2004+
  (`wasapi_process`) and macOS 14.2+ (`coreaudio_tap`), live capture isolates FL
  Studio's own audio stream. On Windows, exclusive third-party ASIO drivers
  (Focusrite, UAD, ASIO4ALL) bypass Windows' audio engine so WASAPI process
  loopback captures silence — switch FL Studio's *Options → Audio Settings →
  Device* to **FL Studio ASIO**. Run
  `fl_setup(action="self_test", test_audio_loopback=True)` or
  `flmcp doctor --self-test --audio` while FL Studio is playing to actively
  verify live loopback capture and diagnose exclusive ASIO or macOS recording
  permission issues.

### Mixer EQ & routing
- ✅ `mixer_get_eq`, `mixer_set_eq_band` — use the real API (`getEqGain`,
  `setEqGain`, `getEqFrequency`, `setEqFrequency`, `getEqBandwidth`, `setEqBandwidth`). Hz and dB reads were checked on FL 26.1.7+. Normalized inputs retain their existing handling.
- ✅ **Live** `mixer_route`, `mixer_set_send_level` — use `setRouteTo`,
  `setRouteToLevel`, `getRouteToLevel`, `afterRoutingChanged`.
- ✅ **Offline mixer routing** — `project_flp_build(mixer_routes=...)` and
  `project_tx_queue(op="set_mixer_routing")` write `ev 235` routing bitmasks and
  `ev 225` send levels (including `0.0` silent sidechains and bus topologies)
  with full cycle detection and Master/Current guards.
- ✅ `mixer_select` — `setActiveTrack` (exclusive selection).

### Plugins

- `plugin_fpc_pads` enumerates the loaded FPC channel’s pads. Other generators return a structured response when they expose no pads.
- ✅ `plugin_is_valid / name / params / get_param / set_param / show_editor` —
  all map to the public API on already-loaded plugins. `setParamValue` takes
  `pickupMode` before `useGlobalIndex`. `getParamValueString` takes 5 arguments
  in the stubs but at most 4 on FL 26.1.7+, and the bridge handles both. On a
  sampler or an empty slot the tools return `no plugin at …` with a hint.
- ✅ **Semantic stock & 3rd-party VST control** — `plugin_semantic_map` and
  `plugin_shape_sound` map high-level musical descriptors onto both stock FL
  plugins and scanned third-party VST parameters.
- ✅ Preset navigation: `plugin_preset_count / next_preset / prev_preset`.
- ❌ `plugin_set_preset` (jump to a numeric preset) — `plugins.setPreset` is not
  exposed by FL's public Python API. The tool returns a structured error
  pointing at `plugin_next_preset` / `plugin_prev_preset`.
- ✅ **Loading effects into a mixer slot** — `mixer_load_effect` finds the
  plugin in FL's Plugin database (`plugin_search` lists it) and loads its `.fst`
  preset with `ui.launchAudioEditor`, which puts it in the track's next free
  slot. The Plugin Manager must have scanned third-party plugins first. Verified
  on FL 26.1.7+. `mixer_set_slot` turns a slot on or off and sets its mix.
- ✅ / ❌ **Loading instruments (generators) into the channel rack** — FL's Python
  API has no call for this. On Windows, `channel_load_instrument` hands the
  plugin's or preset's `.fst` to the running FL, which adds it as a new last
  channel (checked on FL 26.2.3 with stock plugins and presets). It can't choose
  the position, replace an existing channel, or load while FL records or shows a
  dialog. On macOS, `ui_show_picker("plugin")` (FL 2026) opens the plugin picker
  so the user can choose one.
- ✅ / ⚠️ **Offline generator grafting (`auto_graft_factory=True` by default)** —
  When compiling `.flp` files offline (`project_flp_build`, `project_midi_to_flp`),
  `auto_graft_factory=True` (default) automatically grafts installed FL Studio
  factory generator `.fst` presets (including character-matched presets from FL's
  factory library, e.g. `Sytrus`, `FLEX`, `3x Osc`, `FPC`) so generated tracks are
  immediately audible without manual Patch Mine setup. You can also supply an
  explicit `.fst` preset or Patch Mine graft (`patch_path`, `patch_graft`, or
  `patch_mine_match=True` after `plugin_patch_mine_index`), or use `sampler` /
  `audio_clip` channels backed by WAV files. Bare `kind="generator"` channels
  without a binary `ev 213` plugin state are silent in FL Studio 2026 and still
  emit truthful warnings only when no matching `.fst` exists or when
  `auto_graft_factory=False`.

### Piano roll
- ✅ add / delete / clear / read / quantize / transpose / humanize /
  duplicate — all via `flpianoroll.score` (verified live on FL 26.1.7+).
- ✅ **Windows**: the server runs `ComposeWithLLM` from the piano roll's *Tools*
  menu with posted window messages (`trigger="tools_menu"`): no setup, no focus
  change, and it doesn't touch the mouse or keyboard. A piano roll must be
  visible; tools given a `channel` open it. Falls back to `Ctrl+Alt+Y`
  (`trigger="hotkey"`) if menu navigation cannot run.
- Windows menu navigation accounts for promoted single-script subfolders. An
  ambiguous name requires selecting the intended script by hand.
- If a trigger succeeds but the script times out, inspect the piano roll before
  retrying. The server discards the pending queue and cannot confirm the edit.
- ✅ / ⚠️ **macOS**: with Accessibility permission (`AXIsProcessTrusted`), an unlocked desktop session, and FL
  Studio frontmost, fLMCP attempts a named Accessibility menu lookup
  (`method="ax_menu_named"`, `deterministic=True`) and falls back to `Cmd+Opt+Y`
  (`method="hotkey_last_script"`, `deterministic=False`), which repeats the last
  run script (run *Tools → Scripts → ComposeWithLLM* once if another script ran
  last). Note: on FL Studio 2026 macOS (`OsxFL` / `MacVclCocoa_x64`), FL exposes
  `0` `AXWindow` elements and only `Apple / FL Studio / Edit` in the macOS menu
  bar, so `Cmd+Opt+Y` is the active trigger path while window/dialog inspection
  uses CoreGraphics (`CGWindowListCopyWindowInfo`). When Accessibility permission,
  screen lock, or focus prevents triggering, the queue is preserved for a manual
  menu run.
- Live note and generator times follow the active score’s base meter. An
  individual note can carry FL’s slide, portamento, color, cutoff, resonance,
  fine pitch, release and mute flags. Per-marker mid-song meter changes are
  outside live score conversion (use offline `.flp` compilation /
  `project_midi_to_flp` when mid-song meter markers are needed).

### Transport constants
The bridge gracefully degrades if specific `midi.FPT_*` / `midi.REC_*`
constants are missing in your FL build. Affected tools return `{ok: false,
error: "...not available"}` rather than raising.

- `transport_tap_tempo` needs `FPT_TapTempo`
- `transport_toggle_metronome` needs `FPT_Metronome`
- `transport_toggle_countdown_before_recording` needs `FPT_CountDown*`
- `transport_jog` needs `FPT_Jog`
- `transport_set_time_signature` uses `general.setNumerator` and `general.setDenominator`, or legacy `REC_MainTimeSigNum/Den` on older versions
- `project_save` needs `FPT_Save` (FL 20+ has this)

### Automation
- ✅ **Offline linked automation clips** — `project_flp_build` and
  `project_tx_queue(op="add_automation_clip")` write native `ev 234` envelopes
  together with verified `ev 227` (`FL_RemoteCtrl_Int`) controller links and
  optional `ev 230` mapping formulas (such as `"1-Input"`) for channel, global,
  mixer track, send, FX slot, and plugin parameters. No transport recording or
  modal prompts are involved, and edits are verified end-to-end against FL
  Studio 2026.
- ⚠️ **Live automation recording** — `automation_record_*` record live
  automation clips: the bridge arms + plays the transport and writes values at
  the right musical times, counted from when playback starts. This is
  **asynchronous and non-blocking** — the tool returns immediately
  (`{"mode": "async", "scheduled": N}`) and the clip finishes on its own a few
  seconds later. FL's UI stays responsive throughout. Timing uses a tempo
  snapshot taken at call time; if you change tempo mid-clip the later points may
  drift slightly.

### Colors
- ✅ Set/read on patterns, channels, mixer and playlist tracks. FL stores colors
  as `0xRRGGBB`; fLMCP accepts `#RRGGBB` / `rgb(r,g,b)` / `[r,g,b]` / int and
  always returns `#RRGGBB`. (Versions ≤ 0.1.0 swapped red and blue — fixed.)

### Voice / audio transcription
- ✅ Monophonic (default): `librosa` pyin — light, no model, great for humming /
  single melodic lines.
- ✅ Polyphonic (`polyphonic=True`): Spotify Basic Pitch — chords, strums,
  full-mix content. Optional `polyphonic` extra.
- ⚠️ **Basic Pitch install on Python 3.12:** `pip install basic-pitch` fails —
  it pins `tensorflow<2.15.1`, which has no Python 3.12 build. fLMCP installs it
  with `--no-deps` and runs inference on the **ONNX** runtime (no TensorFlow).
  Use `install_windows.ps1 -Polyphonic`, or:
  `pip install "flmcp-studio[polyphonic]"` then `pip install basic-pitch --no-deps`.
  When Basic Pitch is absent, `polyphonic=True` returns a structured install
  hint and the monophonic engine still works.

### File transport
- One live FL command at a time. Live calls from every MCP client on the machine
  are serialized through `mcp_command.lock` (and `fl_state_lock` in the server),
  so FL never runs two at the same time. Pure-offline tools and local
  resources bypass `fl_state_lock` and run concurrently. Use batched actions (the
  server does this internally where it matters) rather than many tiny calls.
- While FL loads a project or a plugin, or shows a dialog, commands wait. FL can crash
  when a script reads a channel that is still loading. A command that waits too long
  fails with `not run, because …` and has changed nothing.
- On Windows, MCP clients built on the Python SDK end every process the server started
  when they disconnect. That includes an FL that fLMCP launched, with its unsaved work.
  Start FL yourself when you use one. Node-based clients leave FL running.
- If the bridge's heartbeat is older than 5 s the server refuses to queue a
  command and returns `bridge unavailable` — nothing is left waiting to fire when
  FL comes back.
- Large payloads (full channel rack / mixer dumps) are fine; commands are capped
  at 16 MiB.

### Latency
With the `fLMCP` loopMIDI wake port, a round-trip is typically a few tens of
milliseconds (FL 2026.1.7+: median 42 ms, p95 56 ms). FL 2026 does not call the
script's `OnIdle`, so without the wake port the bridge never sees commands.
Older FL versions that call `OnIdle` answer without it, at FL's idle rate.

### Modal dialogs
Some FL functions open a modal dialog (arming Record asks what to record, and
`pattern_clear` has been seen to ask for confirmation). While one is open
`general.safeToEdit()` is 0, so the bridge holds commands back instead of
running them against a busy UI thread; calls that wait too long fail with
`not run, because …` naming the open dialog until the user answers it in FL.

### Automation recording follows FL's recording filter
The `automation_record_*` tools arm Record and play the song, then send the
values live. FL records what its recording filter allows (right-click the
Record button). *Automation* must be on. If *Audio, into Edison* is also on, FL
opens Edison on the selected mixer track and records audio as well. The
Python API can't read or change the filter. In Song mode with an empty
playlist, FL loops the first bar ("Song jump") until the recording ends.
In Pattern mode the values go into the current pattern, which loops, so keep
the points within the pattern's length.

Arming Record makes FL ask "What would you like to record?" unless *Don't show
this in the future* was ticked. On Windows and macOS (with Accessibility permission
granted) the tools answer *Notes and automation* themselves; otherwise answer it in
FL within 20 s, or the recording is cancelled. Ticking that box removes the prompt for good.
