# FL Studio 2025/2026 scripting API — what changed since the 37.0.1 stubs

The official `fl-studio-api-stubs` package stops at API **37** (v37.0.1) and the
IL-Group repo was marked unmaintained on 2026-05-13. This file collects what
newer FL releases added, so bridge handlers can target it. Sources: the FL
online manual (MIDI scripting + piano roll scripting pages), `WhatsNew.rtf` of
FL Studio 2026, the scripting name/docstring tables in `FLEngine_x64.dll`
(2026 vs 2025.2.5) and a diff of the bundled `Shared/Python/Lib/midi.py`.

Run the `meta.introspect` bridge action (`fl_introspect` tool) inside FL to get
the ground truth for *your* build — `general.getVersion()` is the API version.

Bundled Python: **3.12.1** in both FL 2025 and FL 2026. Highest documented API
version: **45** (FL 26.1.4). FL 26.2.3 (build 5893) reports **46**.

## Sandbox (FL 2025+)

Controller scripts run in a sandboxed sub-interpreter:

* `threading` cannot start threads (daemon → `RuntimeError`, non-daemon →
  `start_new_thread returned NULL`);
* `_socket` is unusable, so no TCP/UDP servers;
* `os.remove` / `os.replace` / `os.stat` / `os.mkdir` are unreliable;
* plain `open()` read / write / append works.

This is why fLMCP ≥ 0.4 talks to FL through JSON files polled from `OnIdle`
and `OnMidiMsg` (see [ARCHITECTURE.md](ARCHITECTURE.md)).

## Functions added after the stubs

"–" = the manual does not list it (names/docstrings come from the binary, so
the exact argument list is a best guess — verify with `meta.introspect`).

| function | module | signature | API | FL release / notes |
|---|---|---|---|---|
| getPluginMixLevel | mixer | `(index, plugIndex) -> float` | 37 | 24.2; 0..1 since 24.2.1 |
| setPluginMixLevel | mixer | `(index, plugIndex, value, pickupMode=PIM_None)` | 37 | 24.2 |
| getTrackCount | mixer | `() -> int` | 38 | 2025.1; excludes Master and "Current" |
| getProjectTitle / getProjectAuthor / getProjectGenre | general | `() -> str` | 38 | 2025.1 |
| setCurrentTempo | mixer | `(tempo: float, asInt=0)` | 38 | WhatsNew: 25.2.4 (float tempo) |
| setRecPPQ / setNumerator / setDenominator | general | `(int)` | 38 | WhatsNew: 25.2.4 |
| movePattern | patterns | `(direction=1)` | 39 | 25.2.2. Moves the selection one slot. On 26.1.7 +1 moved pattern 2 to 3 and −1 restored it. |
| setPatternLength | patterns | `(index, length_steps)` | 39 | 26.1 (fixed in b4). **Verified on 26.1.7: the unit is steps (16 = one 4/4 bar)**, matching `getPatternLength`, whose stub docs wrongly say beats |
| incrementPatternLength | patterns | `(index, offset)` | 39 | 26.1; presumably steps like `setPatternLength` (unverified) |
| rerollLoopStarterLoop | channels | `(index, useGlobalIndex=True)` | 39 | `channel_reroll_loop_starter(target="loop")`. Use -1 for all loops. |
| selectTool | playlist | `(index)` | 40 | 25.2.4; `EETool_*` constants (Pencil=0, Brush=1, Del=2, IP=3, Sel=4, Zoom=5, Cut=6, Play=7, Slip=8, Mute=9, Step=10) |
| showPicker | ui | `(mode, category=-1)` | 41 | 26.1; mode 0 plugin picker, 1 project picker |
| getSwing / setSwing | channels | `() -> float` / `(value)` | 42 | 26.1; the manual calls them getShuffle/setShuffle, the binary exports getSwing/setSwing. Verified: Channel rack global swing, no index, clamped to 0..1 |
| clonePattern | patterns | `(index=-1, destIndex=-1)` | 43 | `destIndex` added in 26.1.1. Verified: the copy goes to the next free pattern (or `destIndex`) and becomes the selected pattern |
| clearPattern | patterns | `(index=-1)` | 44 | 26.1.3. An earlier check saw it open a modal Confirm dialog that blocks the script until the user answers. On 26.1.7 it cleared notes and steps at once, with no dialog |
| duplicatePatternData | patterns | `(index)` | 45 | 26.1.4. Repeats content inside the pattern. A 16-step pattern became 32 steps on 26.1.7. |
| getSlotCount | mixer | `(index) -> int` | 45 | 26.2 (build 5858, change #23057; `general.getVersion()` stayed 45). **Verified live + binary (`METH_VARARGS`, `"i"`):** returns the current allocated FX slot count for mixer track `index` (10 by default, dynamically up to 25 per track; verified simultaneous `10 / 12 / 11`, `slot = 10` UI slot 11 with `REC_Plug_Mute` and `get/setPluginMixLevel`). `plugins.isValid(track, slot, False)` raises `RuntimeError: Index out of range` when `slot >= getSlotCount(track)`. |
| getPluginMuteState / setPluginMuteState | mixer | `(index, plugIndex)` / `(index, plugIndex, value)` | – | 2025.2; new `REC_Plug_Mute`. Arity verified; value semantics not yet (empty slots report 1, and setting 0 sticks) |
| getPlayingNotes | channels | ? | – | Seen on 26.2.3 (API 46). Docstring: "Get (note, velocity) pairs currently playing on channel". Not tried yet |
| setNoteFeedback | channels | ? | – | Seen on 26.2.3 (API 46). Docstring: "Enable/disable playing note feedback for channel". Not tried yet |
| getInputCount / getInputName / getTrackInput / setTrackInput | mixer | ? | – | Seen on 26.2.3 (API 46). Audio inputs of mixer tracks, by their docstrings. Not tried yet |
| releaseCC | device | ? | – | 2025.2; lets automation control a CC again |
| flrMidiNote / flrMidiCC | device | ? | – | 2025.2; FL Studio Remote |
| fillEachNSteps | channels | `(index, interval, useGlobalIndex=True)` | – | 2025.2. Interval 4 filled steps 0, 4, 8 and 12 in a 16-step pattern. |
| rerollLoopStarterSteps / rerollLoopStarterSample | channels | `(index, useGlobalIndex=True)` | – | `channel_reroll_loop_starter(target="steps" / "sample")`. Use -1 for all step channels. |
| setLoopStarterRootNote | patterns | ? | – | |
| selectionSet / selectionClear / selectionIsActive | arrangement | `selectionSet(selStart, …, selectNotes, updateSongLoop, scroll)` | – | 2025.1 |
| OnInitAll | event | `()` | – | 2025.1 |
| setTimelineSelection | flpianoroll.score | `(start_tick, end_tick)` | – | Via `piano_roll_set_timeline_selection`. Verified on 26.1.7 with `score.getTimelineSelection()`; equal endpoints collapse the range. |

`playlist_select_tool` uses the installed `midi.EETool_*` constants when available.
`interpolate` maps to Image-Line's `EETool_IP` (3).
Each reroll action, Playlist tool selection, and Piano Roll timeline selection checks
for its own API at runtime so FL builds without the function return an unsupported
result with a hint.

## New constants (2026 `midi.py`)

* `HW_Dirty_Undo = 131072` (API 42), `HW_Dirty_ChannelRack = 262144`,
  `HW_Dirty_GraphEditor = 524288` (API 44)
* `widPluginPicker = 8`
* `PAD_Count / PAD_Semitone / PAD_Color / PAD_Empty / PAD_Muted` = 0..4 — used
  with `plugins.getPadInfo(index, -1, option, padIndex, True)` for a global FPC channel. A bundled kit returned 32 pads, with pad 0 at semitone 37. Samplers and other generators can reject the query or return zero pads.
* already in 2025 but missing from the stubs: `EETool_*`, `SBN_*`,
  `SS_Stop / SS_StartStep / SS_Start`, `pRepeat = 8`, `widPlugin = 5`

## Behaviour changes worth knowing

* The mixer API was reworked for the dynamic mixer (24.2.99).
* The step graph on 26.1.7 exposes `channels.getCurrentStepParam(index, step, param, True)`
  and `channels.setStepParameterByIndex(index, pattern, step, param, value, True)`.
  `pPitch`, `pVelocity`, `pRelease`, `pFinePitch`, `pPan`, `pModX`, `pModY`,
  `pShift` and `pRepeat` are numbered 0 through 8. Repeat 7 and velocity 75
  round-tripped. The separate `getStepParam` accepts at most five arguments.
* The track EQ’s mode-1 gain and frequency getters reported dB and Hz during
  the same callback as a write on FL 26.1.7, whereas **FL 26.2.0 [build 5858]
  lags `mixer.getEqGain`, `mixer.getEqFrequency` and `mixer.getEqBandwidth`
  until the callback returns** (just like `mixer.setTrackVolume`). Normalized
  gain 0, 0.5 and 1 correspond to −18, 0 and +18 dB; frequency follows
  `f(x) = 10 + 159.9 * (101**x - 1)` over `[0, 1] -> [10 Hz, 16000 Hz]`
  (verified to within 0.0002 Hz on 26.2.0.5858). The bridge detects lagged
  probes (`probe(0.0) == probe(1.0)`) and uses the analytical inverse directly,
  and `mixer_set_eq_band` performs a follow-up `mixer.getEQ` readback.
* The piano-roll score’s `tsden` counts sixteenths per beat. Multiply
  `tsnum * tsden / 4` for quarters per bar. In 7/8, 6/8 and 3/4 a note at bar 1
  landed at 3.5, 3 and 3 quarters. Live round-trips covered slide, portamento,
  color, filter cutoff/resonance, fine pitch, release and mute.
* DisplayRect durations are capped at 2 s (26.1.5).
* Several crash fixes for scripts calling FL functions "at the wrong time"
  (26.1.3, 26.1.7) — the bridge only ever calls FL from FL's own callbacks.
* **No background tick for this script (26.1.7, verified).** FL never calls
  `OnIdle`. `OnUpdateMeters` doesn't fire either, not even during playback
  with `device.setHasMeters()` called in `OnInit`. The bridge runs only from
  `OnMidiMsg`, which makes the MIDI wake port mandatory.
* **Record prompt (26.1.7, verified).** Arming Record while stopped or playing
  opens the modal "Recording" dialog ("What would you like to record?") unless
  it was turned off. While it is open, `ui.getFocusedFormCaption()` is
  `"Recording"`, `ui.getFocusedFormID()` is -1, `transport.isRecording()` is 1,
  and edits raise "Operation unsafe at current time". `transport.start()`
  closes it and cancels the arm. `record()` followed by `start()` in one
  callback also cancels the arm. Disarming shows no prompt. No API reads or sets
  the recording filter.
* **A second FL passes its file on (Windows, 26.2.3, verified).** While FL is
  open, `FL64.exe <file>` hands the file to the running FL and exits with code 0,
  whatever comes of it. A generator `.fst` becomes a new last channel, an effect
  `.fst` lands on the selected mixer track, and an `.flp` replaces the open
  project. The new channel is called "Generator" until its plugin has loaded, and
  FL adds the undo step at the end. When a project loads, FL first resets the undo
  history to one entry and loads the plugins after that. `OnProjectLoad` isn't
  called. See `fl_handoff.py`.
* **Undo goes to the focused plugin (26.2.3, verified).** With a Sytrus window in
  front, `general.undoUp()` left the project's history alone. After the focus moved to
  an FL window it worked. The history moves 0.1–0.4 s after the callback ends.

## Saved mixer FX slots in FL 2026.2

In the bundled `Pressure.flp` and `PitchHiker.flp` (26.1.99.5772), each mixer
track header (event 236) is followed by a one-byte slot count (53). Each slot
ends with its zero-based index (98), including empty slots. The first two
little-endian 32-bit fields of a 52-byte mixer plugin header (212) identify
the destination track and slot. In event 225, the parameter ID is
`((base + (track << 6) + slot) << 16) | offset`. Six bits encode the slot,
but FL 2026.2 supports indices 0..24. Older projects normally have ten slots
and omit event 53.

On FL 26.2.0.5858, a patched copy of `Pressure.flp` and a fresh build both
rendered with Fruity Balance in slots 0, 10, 14 and 24. Changing only the
slot 24 bypass record (insert 1, ID `0x70581F00`) changed the rendered level
in both projects. Keep the coordinates in event 212 in sync with the graft.

## Still not scriptable

Live clip enumeration and placement, switching between arrangements, marker editing
beyond jump/add, mixer routing sends beyond what `mixer.setRouteTo` offers.
