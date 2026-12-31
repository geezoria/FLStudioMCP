# AGENTS.md — working on fLMCP

Instructions for coding agents (Claude Code, Codex, Cursor, Copilot…) and humans
working in this repository. Keep this file current when the architecture
changes.

## What this is

An MCP server that lets AI clients control FL Studio 2024–2026. Three pieces run
in **three different Python environments**. Know which one you are editing:

| Path | Runs in | Constraints |
| --- | --- | --- |
| `src/fl_studio_mcp/` | The user's Python ≥ 3.10, as a stdio MCP server | Normal Python. Depends on `mcp>=2.3,<3`. **Never print to stdout** — stdout is the MCP channel; log with `logging`. |
| `fl_bridge/device_FLStudioMCP.py` | Inside FL Studio, as a MIDI controller script (Python 3.12, sandboxed) | Only the standard library plus FL modules. **No threads, sockets, subprocess or `os.remove/replace/stat/mkdir`.** Only `open()` I/O. Never block or sleep in a callback, and never read channels or plugins while FL loads (`_must_wait`). Must keep working on FL 2024 (API 3x) through FL 2026 (API 45). |
| `fl_bridge/piano_roll/ComposeWithLLM.pyscript` | FL's piano roll, when triggered | The only place `flpianoroll` exists. |
| `mcpb/` | Claude Desktop, as a `.mcpb` bundle run by uv | Only a manifest, an icon, a `pyproject.toml` that pins the PyPI `flmcp-studio` package (`flmcp-studio==X.Y.Z`), and a short `src/server.py` that runs its `fl_studio_mcp.cli` `serve` command. No code of its own. |

The server and the bridge talk through JSON files (protocol 2). See
`docs/ARCHITECTURE.md` before touching `bridge_client.py`, `protocol.py`,
`midi_wake.py` or the bridge's `_run_bridge_tick`/`OnInit`/`OnIdle`/`OnMidiMsg`.
If you change the wire format, bump `PROTOCOL` on **both** sides.

## Commands

```bash
pip install -e ".[dev]"                  # dev setup (.venv already exists on the maintainer's machine)
ruff check .                             # lint (pyflakes rules)
pytest                                   # offline, several minutes, no FL needed
pytest -n auto --dist loadfile -m "not timing"   # the same in parallel, as CI runs it; then `pytest -m timing`
python -m py_compile fl_bridge/device_FLStudioMCP.py
python scripts/gen_tools_doc.py          # regenerate docs/TOOLS.md after any tool change (CI checks it)
python -m fl_studio_mcp doctor           # diagnose a live install
python -m fl_studio_mcp doctor --fix     # repair the FL scripts and Windows MIDI setup
python scripts/live_check.py --write     # every tool against a running FL (scratch project; edits are restored)
python -m fl_studio_mcp install --command python --no-clients   # push the working-tree bridge into FL
```

On Windows use `.venv/Scripts/python.exe`. Run all of ruff, pytest and the TOOLS.md check
before calling work done. After a bridge or tool change, push the bridge into FL
and run `live_check.py --write` too: the stubs can't tell you what FL really does.

## Adding or changing a tool

1. **Bridge handler.** Write `h_<group>_<name>(params)` in `device_FLStudioMCP.py`
   and register `"<group>.<name>"` in `_HANDLERS`. Validate and clamp params
   and return plain JSON types. Gate APIs newer than FL 2024 with
   `hasattr(module, "fn")` or `general.getVersion()`, and return a structured
   `{"ok": False, "error": ..., "hint": ...}` when they are missing. Don't raise
   for that. Do raise `ValueError` with a clear message for bad arguments:
   `tools/_meta.py` turns every exception into a `ToolError`, the only kind
   whose text MCP 2 shows the model. Validate mixer tracks with `_mixer_track()`
   and patterns with `_check_pattern_index()`.
2. **MCP tool.** Add it in `src/fl_studio_mcp/tools/<group>.py` with
   `@tools.read("Title")` or `@tools.write("Title", destructive=...)` from
   `tools/_meta.py`. Every tool needs a Title-Case title and correct
   annotations. Return `dict[str, Any]`. The docstring is what the model reads,
   so state units, ranges and index bases.
3. **Toolsets.** New groups go in `GROUPS` in `tools/_toolsets.py`. Consider
   whether the tool belongs in `LEAN_TOOLS`. Tools for one kind of user (a genre, a
   workflow) go in an **extension** instead: `EXTENSIONS` in the same file, plus the name in
   `cli.EXTENSIONS`. It stays out of every preset and must cost others nothing: no
   import of heavy packages, no port and no thread before one of its tools runs.
4. **Tests.** Add bridge handler tests in `tests/test_bridge_handlers.py`. They
   import the bridge against `fl-studio-api-stubs`, which catches wrong arity
   and wrong argument order. Add server-side tests when the tool has its own
   logic. Mark a test that asserts a wall-clock budget with `@pytest.mark.timing`, and
   don't rely on state another test file left behind: CI runs the files in parallel.
5. Run `scripts/gen_tools_doc.py`, then add a `CHANGELOG.md` entry under *Unreleased*.

## FL API pitfalls (verified)

- **Index conventions:** channel indices are global and 0-based; pattern numbers
  are 1-based; mixer track 0 is Master; playlist tracks are 1-based.
- **Argument order:** many getters/setters take `pickupMode` *before*
  `useGlobalIndex` (`plugins.setParamValue(value, param, index, slot, pickupMode, useGlobalIndex)`).
  Check the stubs and don't guess. The stubs can also be wrong:
  `plugins.getParamValueString` takes at most 4 arguments on FL 26.1.7, not the
  stubs' 5. Tests against the stubs can't catch that, so check new plugin and
  mixer calls live.
- **Colors:** FL stores them as `0xRRGGBB`. Use the bridge's color helpers.
- **`channels.setChannelPitch` mode 2 is broken.** Use mode 1 (cents).
- **Edits should be undoable.** Prefer `general.processRECEvent(..., REC_UpdateValue | REC_UpdateControl ...)`
  or `general.saveUndo` around multi-step edits.
- **FL 2026 additions (API 45)** are listed in `docs/FL_API_2026.md`: pattern
  length/clear/duplicate/move/clone, channel swing, float tempo, project
  title/author/genre, mixer track count, plugin mute and more. FL 2024/2025
  lack them, so gate them.
- **Not scriptable at all:** placing or deleting playlist clips, and creating
  projects. Loading instruments and opening projects isn't in the scripting API
  either, but works from the server on Windows (next point). Saved projects can render
  through the separate FL executable while interactive FL is closed. See
  `docs/LIMITATIONS.md`. Don't promise these.
- **A second `FL64.exe <file>` hands the file to the running FL** (Windows,
  `fl_handoff.py`, checked on 26.2.3). It loads a generator `.fst` as a new last
  channel and opens an `.flp`, then exits 0 whatever happened, so confirm through
  the bridge. An effect `.fst` lands on the selected mixer track, so check
  `plugin_database.fst_content_kind` first. The channel appears as "Generator" before
  its plugin has loaded, and a rename before then is lost; FL adds the undo step at
  the end. FL resets the undo history when a project loads, before its plugins are in.
  With unsaved changes FL opens a "Confirm" dialog whose *Yes* overwrites the file, so
  `open_project` refuses first. `tests/conftest.py` keeps the tests away from a real FL: no FL process counts as
  running, and starting `FL64.exe` fails the test.
- **FL's title shows the song title.** With one set in Project info, the main window
  shows it in place of the file name, and several files can share it. The recent-files
  list in the registry doesn't name a project opened by a hand-off.
- **Effects load through `ui.launchAudioEditor`.** `launchAudioEditor(False, "",
  track, preset, "")` loads any .fst (a Plugin database entry) into the track's
  next free FX slot. `preset` is relative to `<FL>/Data/System` of the FL that
  runs the bridge (found from `midi.__file__`). FL ignores absolute paths, and
  no relative path reaches another drive, so the bridge answers `other_drive`
  and the server copies the preset to the temp folder on FL's drive and asks
  again. The bridge can't stat files, so the server resolves the preset
  (`plugin_database.py`) and the bridge diffs slot names to report what loaded.
- **Commands run on FL's MIDI input thread on Windows**, not on its UI thread (seen in
  crash dumps of 26.2.3). While the UI thread loads a project or a plugin,
  `channels.getChannelPitch` and similar reads crash FL. `general.safeToEdit()` is 0 for
  the whole load and while a modal dialog is open, and 1 during playback and behind an
  open menu. `_must_wait()` holds commands back while it is 0. Add an action to
  `_SAFE_WHILE_BUSY` only if it reads plain numbers. `getChangedFlag()` is 1 during a load.
- **FX slot switches are REC events.** `mixer.getTrackPluginId(track, slot) +
  midi.REC_Plug_Mute` (the slot's on/off, 1 = on) and `+ midi.REC_Plug_MixLevel`.
  FL's `midi.py` has these constants but the API stubs don't, so look them up
  with `getattr`.
- **Readbacks lag within a callback.** `mixer.getPluginMixLevel` and the
  recording-option getters (`ui.isMetronomeEnabled`, `isLoopRecEnabled`…)
  return the old value until the callback ends. Handlers report the requested
  state instead of reading it back. Overdub has no getter at all.
  `mixer.getTrackVolume(track, 1)` (dB) lags too, so `mixer.setVolumeDb` uses
  FL's fader law (`_fader_position`) and the server checks it with a second
  call. Plugin display strings are the exception: `plugins.getParamValueString`
  follows a set at once, so the bridge searches real-unit values
  (`_bisect_control`) within one call.
- **Meters hold their level.** `mixer.getTrackPeaks` is linear (1.0 = 0 dBFS)
  and keeps showing the last level for a moment after playback stops, so peak
  watching skips the first 0.3 s after it starts playback itself.
- **The user data folder moves, and FL runs MIDI scripts without `__file__`.** `paths.user_data_dir()` reads
  `HKCU\Software\Image-Line\Shared\Paths\Shared data`, then the real
  Documents folder (OneDrive), and `FLMCP_USER_DATA_DIR` overrides both.
  Inside FL Studio's embedded Python subinterpreter, `globals().get("__file__")` is
  `None` (`co_filename == "<string>"`) and `winreg`/`ctypes` fail, while FL appends
  the loaded script's folder to `sys.path` and sets `os.getcwd()` to it. Keep
  `_script_dir()` in `device_FLStudioMCP.py` and `ComposeWithLLM.pyscript` checking
  `reversed(sys.path)` and `os.getcwd()` via pure `open()` so custom user data
  folders and OneDrive Documents work reliably.
- **No background tick on FL 2026.** FL 26.1.7 calls neither `OnIdle` nor
  `OnUpdateMeters` for the bridge, so commands only run when the MIDI wake (CC 119,
  ch 16 on the `fLMCP` port) fires `OnMidiMsg`. Anything "async" (automation
  recording) advances on wakes, not on a timer.
- **Session nonce and bounded jog.** `OnInit` makes a new `session_nonce`; the
  heartbeat and every response carry it. `BridgeClient` copies it into each command
  as `target_nonce`, and the bridge ignores a command aimed at another session
  (a restarted FL can't run a stale queued call). `transport.jog` takes
  `abs(steps) <= 1000` and raises `ValueError` otherwise. Bridge JSON is strict
  (`allow_nan=False`; NaN/Inf become `null`).
- **macOS piano-roll repeat.** The Cmd+Opt+Y "repeat last script" fallback runs only
  with `FLMCP_MAC_REPEAT_FALLBACK=1` or right after a verified named run. When it
  can't answer, the staged request stays queued for a manual
  Tools > Scripts > ComposeWithLLM run. The piano-roll queue folder comes from
  `FLMCP_PIANO_ROLL_DIR`, then `FLMCP_USER_DATA_DIR`, then the script's own folder.
- **Focused plugins steal the transport.** `transport.start/stop/record` act on a
  focused plugin window that has its own transport (Edison). Call the bridge's
  `_song_transport()` before driving the song transport. The same goes for undo:
  a focused plugin with its own history (Sytrus) swallows `general.undoUp()`, so the
  bridge calls `_unfocus_plugin()` first. Undo takes effect 0.1-0.4 s after the
  callback, so the server checks `history_moved` with a second call (`undo_history.py`).
- **Arming Record opens a prompt.** Unless the user ticked "Don't show this in
  the future", `transport.record()` opens FL's modal "Recording" dialog ("What
  would you like to record?"). While it is open, `ui.getFocusedFormCaption()`
  returns `"Recording"`, `isRecording()` reports 1, and every edit raises
  "Operation unsafe at current time". `transport.start()` closes it **and cancels
  the arm**, and so does calling `start()` in the same callback that armed.
  `start()` toggles play/pause, and `isPlaying`/`isRecording` lag within a
  callback. The automation recorder is a state machine over ticks for this
  reason. The server answers the prompt on Windows (`fl_windows.py`).
- **Controller assignment lives in the registry** (Windows):
  `HKCU\Software\Image-Line\FL Studio <N>\Devices\MIDI input\<port>` needs
  `Type="-3"` (script), `ScriptFolder="fLMCP Bridge"`, `Enabled="1"`. With any other
  `Type`, FL ignores `ScriptFolder`.
- **Mixer size varies.** FL 2026 projects can have fewer than 125 inserts
  (the default template has 16). `mixer.trackCount()` counts Master, the
  inserts and a hidden "Current" track. Out-of-range indices raise "Index out
  of range" or, for `channels.setTargetFxTrack`, clamp silently.
- **Selecting a channel doesn't move an open piano roll.** `channels.selectOneChannel` plus
  `ui.showWindow` leave it on the old channel, and scripts then write there. Open it with
  `ui.openEventEditor(channels.getRecEventId(ch, True) + midi.REC_Chan_PianoRoll, midi.EE_PR)`.
  That call closes the window when it already shows the channel, and a closed piano roll hands
  the focus to an open plugin window, which selects its own channel. So `_show_piano_roll` hides
  the window, selects, calls the event editor and shows it, in one callback.
  `ui.getFocusedFormCaption()` doesn't name the channel, so check with notes while a plugin
  window is open.
- **Piano-roll scripts run from the Tools menu.** There is no API to run one.
  The server posts a click on the piano roll's caption icon, then Up × *n* and
  Enter to FL's `TQuickPopupMenuWindow` (`fl_windows.run_piano_roll_script`).
  The menu ignores posted mouse coordinates but takes posted keys, and lists
  the user's and FL's built-in scripts sorted together, so *n* is counted from
  the end of that list. FL 26.1.7's `patterns.clearPattern` doesn't ask for
  confirmation.
- **Offline level and envelope laws** (measured with the FL 26.2.3 command-line render).
  Channel volume follows `(e^(1.8733 v) - 1) / (e^1.8733 - 1)` with 1.0 = 100 % and at
  most +5.18 dB at 1.28; note velocity follows the same shape with 3.06. A Sampler at
  volume 1.0 and full velocity plays its file at -1.94 dB. The volume envelope (`ev 218`)
  stores times as `ms = 65.9 * (e^(1.0477e-4 x) - 1)`. Without an envelope FL plays the
  whole sample whatever the note length; with one the note length gates it. Slide notes
  bend Sampler channels too. FL smooths a jump in mixer-volume automation over about
  22 ms, so a duck must start about 15 ms before its hit, and the last automation value
  holds after the clip ends.
- **A command-line render can wait for a message box forever** (`TMsgForm`, for example
  "Undefined external error" or a trial notice). `fl_render` closes the boxes of its own
  FL process with `WM_CLOSE` and reports what they said in `note`.
- **`dnb_preview` stands in for the FL render.** `dnb/mixdown.py` copies FL's faders, sends, duck
  and limiter in numpy; on three finished tracks it came within 0.5 LU of the command-line render.
  It reads levels, sends and effect settings from `dnb/project.py`, so a new kind of effect there
  needs a counterpart in the mixdown (until then the preview lists it as skipped).
- **Don't tune DnB ideas with learned quality scores.** Audio aesthetics models preferred full,
  melodic drops that the maintainer found terrible. What matched their ear was `gaps_db` (at least
  16 in a drop), crest (7 dB or more) and leaving pads, loops and melodies out of the drops. A listening
  verdict from the maintainer beats every measurement.
- **A jam's files are the session.** `dnb/jam.py` is the only writer; the page (`dnb/jam_server.py`,
  `dnb/ui/`) and the tools (`tools/dnb_jam.py`) both go through it. Keep `flmcp jam` quick to
  start: it must not import `tools/` or `mcp`. A theme is the only thing humming, songs, voices and
  `dnb_idea` share, so new ways to bring music in should end in `theme.of_take`.
- **The track adapts to a voice, not the voice to the track.** `singing.py` pins a voice to the beat
  and leaves its pitch alone where it can; the track takes its key. Never install
  `audio-separator` from code without a click or a tool argument that asks for it (about 3 GB).
- **Measure song reading on labelled music** before changing `beats.py`, `chords.py` or `song.py`
  (GTZAN beats, GuitarSet chords). `tests/conftest.py` keeps the models away from the tests, so the
  offline suite only covers the reading without them and the decoders.
- **Transient Processor may be a trial** in the user's edition. Don't put it, or any other
  effect outside `fx_states.EFFECTS`, into generated projects.
- **"The handle is invalid" when a DLL loads** came from CPython 3.12.0-3.13.3 on a busy PC: the
  WMI query behind `platform.machine()` (called by `import soundfile`) can close a foreign handle.
  `fl_studio_mcp/__init__.py` keeps `platform` off WMI there; don't import `_wmi`.
- **One FL at a time.** Two FL processes share the bridge folder, race for
  commands and can both execute one call. `doctor` warns about it.
- `meta.introspect` (via `fl_call_raw`) dumps every callable and docstring the
  running FL exposes. Use it as ground truth when the stubs and reality
  disagree.

- **macOS wake and repeat.** CoreMIDI and doctor share destination selection in `midi_wake.py`. The stdio server owns a virtual source for its lifetime when no destination matches or the user requests `virtual`. Keep Core Foundation ownership and pointer-sized packet API types explicit. macOS piano-roll triggering uses System Events and the frontmost FL window. Preserve the manual queue when permission or focus prevents the trigger.
- **Piano-roll meter.** `score.tsden` counts sixteenths per beat in FL 26.1.7. Convert bars to ticks inside the pyscript so generators and notes use the same meter. Use native note clones to preserve FL fields and mutate filtered notes in place.
- **Step and EQ readbacks.** The global step getter is `getCurrentStepParam`. The setter is `setStepParameterByIndex`. Mode-1 track EQ getters updated synchronously on FL 26.1.7. On FL 26.2 they can lag or refresh midway through a callback, so never probe the extremes there. Use the verified curve `10 + 159.9 * (101**x - 1)` directly and read back via `mixer.getEQ` in the next callback. Both 26.1.7 and 26.2.0 report API 45. See `docs/FL_API_2026.md`.
- **Plugin restores.** Preserve strict FX slot reads in checkpoints. Use the operation's `PluginTarget` from `check_patch_target` for every write batch, including rollback. Refresh the installed bridge for in-callback name, count and label checks. Guard every real-unit probe and the restore after a failed search. A failed operation can have completed earlier batches.
- **Plugin inventory.** An adapter may page by position and write by parameter ID, including beyond the first 512 controls. Use `parameter_id` and `page_total` for the supported spellings and separate count reads. Keep mixer checkpoints and patch captures on the same verified inventory path. Translate `value_indices` along with IDs. Master fits use strict FX slot discovery. Check the measured slots again before every live step.
- **Recovery after an audition.** Track the controls in each dispatched batch, including an unconfirmed one. Reset this scope on accepting a best audition and retain a separate record for the original backup. A rejected preflight, a `CommandNotRun` transport error or an explicit `not_run` from the FL guard cannot authorize a compensating write. Never mark an exception from inside a setter as `not_run`, including older FL EQ probes. A recovery scan may request values only for reset targets but must check every label. Verify all saved readings after automatic sound-design or variation recovery. Full mix convergence checks the entire Master limiter layout against the checkpoint before probing the ceiling.
- **Full mix rollback.** Track writes relative to each accepted snapshot. Restore only dispatched faders, pans, stereo controls, EQ bands and the guarded ceiling. Cancellation of a readback does not cancel its setter. Verify the whole checkpoint and report any remaining differences, including unrelated manual changes. Keep explicit user-requested checkpoint restores complete.
- **Recovery reads.** Use `recovery_fields` on `mixer.checkpointTrack` only to plan automatic rollback. Check the target limiter separately from unrelated FX. Never save a partial read or use it for final verification. Report track-range refusals before entry to a mixer setter only when the caller requests `report_rejection`.
- **Saved FLP inspection.** `flp_parser.py` runs offline in the server. Preserve event boundaries for unknown events and keep saved clip placements in project ticks. Verify layout changes against bundled FL projects and a fresh scratch save.
- **Codex setup.** Preserve unrelated TOML when installing or removing `[mcp_servers.flmcp]`. Install loopMIDI itself only when `--install-loopmidi` is requested.

## Conventions

- Python 3.10 syntax on the server side (CI tests 3.10/3.12/3.13 on
  Windows/macOS/Linux). The bridge must compile on 3.12.
- Heavy dependencies (numpy, librosa, sounddevice, dearpygui, basic-pitch) are
  imported **lazily** inside the voice/audio modules. `tests/test_lazy_imports.py`
  enforces this.
- The PyPI distribution is named `flmcp-studio` (PyPI rejects `flmcp` as too similar to
  `f1-mcp`). Its main command is `flmcp`, with a `flmcp-studio` alias so `uvx flmcp-studio`
  works. The import package stays `fl_studio_mcp`, and the MCP client entry is `flmcp`.
  The `fl-studio-mcp` console script is a legacy alias.
- Keep `BRIDGE_VERSION` in the bridge equal to `__version__`. `test_cli.py`
  checks this.
- Don't commit runtime files (`mcp_*.json`, `fLMCP_*.json`, `fLMCP_log.txt`).

## Releasing

1. Bump the version everywhere `tests/test_release_metadata.py` checks:
   `version` in `pyproject.toml`, `__version__` in
   `src/fl_studio_mcp/__init__.py`, `BRIDGE_VERSION` in the bridge, both
   version fields in `server.json`, `version` in `mcpb/manifest.json`,
   `version` plus the `flmcp-studio==` pin in `mcpb/pyproject.toml`, and the
   same two files for the audio bundle: `mcpb-audio/manifest.json` and
   `mcpb-audio/pyproject.toml`.
2. Move *Unreleased* to a dated section in `CHANGELOG.md`.
3. Push the tag `vX.Y.Z`. `.github/workflows/release.yml` checks that it matches
   `pyproject.toml`, publishes to PyPI (trusted publishing, environment `pypi`),
   then to the MCP Registry (GitHub OIDC), and creates the GitHub release with
   the wheel, the sdist and `flmcp-X.Y.Z.mcpb`. Agents push a release tag only
   when the maintainer asks.

## Workspace & Worktree Hygiene

- **Clean up worktrees after merging or finishing a task.** Once a worktree's
  changes are merged into `main` (or pushed to remote and no longer needed) and
  `git status --porcelain` is clean, remove it with `git worktree remove <path>`
  and run `git worktree prune`. Avoid leaving idle worktrees or duplicate
  `.venv` folders in `.t3/worktrees/fLMCP`.
- **Never follow junctions or symlinks on Windows** when deleting directories.
  Prefer `git worktree remove`; if only gitignored files block removal on a
  verified-clean worktree, clear it with
  `robocopy <empty_dir> <target> /MIR /XJ /R:2 /W:1` before pruning.
- **Clean up temporary and runtime files** created during work or testing
  (`mcp_*.json`, `fLMCP_*.json`, `fLMCP_log.txt`, scratch WAVs/renders, stale
  `dist/` artifacts) and never commit them.
