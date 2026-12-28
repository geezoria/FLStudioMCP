# fLMCP — Architecture

## Components

| Component | Runs in | Role |
| --- | --- | --- |
| `flmcp` server (`src/fl_studio_mcp/`) | Your AI app, as a stdio subprocess | MCP SDK 2.x `MCPServer`: **15** default compact tools (11 domain routers including `fl_flp` + 4 discovery tools covering **292 capabilities**, or `FLMCP_TOOLSETS=all` for all **292** flat typed tools), **10 resources** (7 live `fl://*` views + `fl://profile` + `fl://telemetry` + the `ui://flmcp/session-console` MCP App), and **15 prompts** with `@mcp.completion()` argument completions. Serializes live FL calls via `fl_state_lock`, runs pure-offline work concurrently, enforces `path_guard`, persists server state under `state_store`, and talks to the bridge through files. |
| Controller bridge (`fl_bridge/device_FLStudioMCP.py`) | FL Studio, as a MIDI controller script | Reads commands, calls the FL API, writes responses and a heartbeat. |
| Piano-roll script (`fl_bridge/piano_roll/ComposeWithLLM.pyscript`) | FL Studio's piano roll | The only place `flpianoroll` (add / delete / edit notes) is importable. |
| CLI (`src/fl_studio_mcp/cli.py`) | Your terminal | `flmcp install / doctor / config / uninstall / console / jam`. With no arguments it starts the server. |

## Why a file transport

FL Studio 2025 and 2026 run controller scripts in a **sandboxed
sub-interpreter**. The earlier 0.3 bridge opened a TCP socket on a background
thread, which no longer works: `threading`, `socket` and most of `os`
(`remove`, `replace`, `stat`, `mkdir`) fail or are missing. Built-in `open()`
still works. FL runs one controller callback at a time. On Windows `OnMidiMsg`
runs on FL's MIDI input thread, not on its UI thread (see
[While FL is loading](#while-fl-is-loading)).

So the server and the bridge exchange small JSON files in the bridge's script
folder (`Settings/Hardware/fLMCP Bridge/`, override with `FLMCP_BRIDGE_DIR`):

| File | Written by | Purpose |
| --- | --- | --- |
| `mcp_command.json` | server (atomic temp-file + `os.replace`) | The pending command. |
| `mcp_response.json` | bridge | Result of the last command. |
| `mcp_heartbeat.json` | bridge, ≈ once per second | Liveness and versions. `ts: 0` means FL shut the script down cleanly. |
| `mcp_command.lock` | server | Cross-process lock (`msvcrt` / `fcntl`) so several MCP clients can share one FL. Never deleted. |
| `fLMCP_log.txt` | bridge | Rolling log, capped at 64 KiB. |

## Protocol 2

```jsonc
// mcp_command.json — single action
{"protocol": 2, "id": 1763835600123456789, "action": "mixer.setVolume", "params": {"index": 1, "value": 0.8}}
// or a batch (max 32 actions, executed in order on one tick)
{"protocol": 2, "id": 1763835600123456790, "batch": [{"action": "...", "params": {}}, ...]}

// mcp_response.json
{"id": 1763835600123456789, "ok": true, "result": {...}, "elapsed_ms": 0.4}
{"id": 1763835600123456789, "ok": false, "error": "…", "traceback": "…"}
{"id": 1763835600123456790, "ok": true, "results": [{"ok": true, "result": ...}, ...]}

// mcp_heartbeat.json
{"protocol": 2, "bridge_version": "1.1.0", "api_version": 45, "fl_version": "…",
 "pid": 1234, "last_id": 1763835600123456789, "idle_calls": 812, "midi_wakes": 40, "ts": 1763835601.2}
```

- **Ids** are `time_ns()`-based and strictly increasing: the client takes the
  maximum of the clock, the heartbeat's `last_id`, and the ids already in the
  command/response files, so clock rollback or a restarted MCP process can't
  produce a duplicate id.
- **Stale commands.** On `OnInit` the bridge marks whatever command is already
  on disk as seen, so an edit queued before FL restarted is never replayed.
- **Fail fast.** Before writing a command the client requires a heartbeat newer
  than 5 s (after one short MIDI-wake probe). A dead bridge returns
  `bridge unavailable` immediately instead of leaving a queued edit behind.
- **Timeout.** `FLMCP_TIMEOUT` (default 10 s) per call.
- **Size limit.** Commands are capped at 16 MiB.

## Request lifecycle & split `fl_state_lock`

```
MCP tools/call or resources/read
  └──► serialize_fl_calls middleware (`server.py`)
         ├──► Offline / local-only tools (`OFFLINE_NON_BLOCKING_TOOLS`, `fl_setup(check)`,
         │    `project_memory_get(auto_populate=False)`, compact `action='help'`) and local
         │    resources (`fl://profile`, `fl://telemetry`, `ui://flmcp/session-console`):
         │      bypass `fl_state_lock` → run concurrently without blocking on FL Studio
         │
         └──► Live FL tools & live resources (`LIVE_FL_RESOURCES`: the 7 `fl://*` live views):
                acquire `fl_state_lock` (anyio.Lock: one live FL call at a time)
                ──► BridgeClient.call(action, **params)
                      1. fresh heartbeat?          no → wake probe → RPCError "bridge unavailable"
                      2. take mcp_command.lock
                      3. write mcp_command.json   (temp file + os.replace, retried on Windows sharing errors)
                      4. MIDI wake: CC 119 / ch 16 → loopMIDI (Windows) or CoreMIDI (macOS)
                      5. poll mcp_response.json every 8 ms until id matches or timeout
                                      │
FL Studio ────────────────────────────┼───────────────────────────────────────────
   OnMidiMsg (wake CC) ─┐             ▼
   OnIdle ──────────────┴─► _run_bridge_tick (re-entrancy guarded)
                              read command → dispatch "group.name" to h_group_name(params)
                              → write mcp_response.json → refresh heartbeat
                              → step pending automation recordings
```

### While FL is loading

On Windows, bridge commands run on FL's MIDI input thread while the UI thread loads
a project or a plugin. Reading a channel or a plugin in that moment can hit an object
that isn't complete and crash FL. `general.safeToEdit()` is 0 for exactly that time,
and while a modal dialog is open, so the bridge then leaves every command unread
except `meta.ping`, `meta.info` and `project.loadStatus`. The client's next wakes run
it as soon as FL is ready.

Meanwhile the heartbeat carries `busy` and the `waiting_id` of the command. The client
uses them to say that the command did *not* run, and why: at once when a dialog is
open, else at its timeout. `project.loadStatus` returns only numbers and flags, so
`fl_handoff.py` can follow a load with it.

The split `fl_state_lock` keeps mutable FL Studio state (bridge IPC, Piano Roll
queue files, and window focus) strictly serialized while allowing heavy offline
work — `.flp` inspection/compilation, Patch Mine SQLite queries, loudness/DSP
analysis, stem separation, background job polling (`fl_job_*`), variation takes
listing (`fl_take_list`), Style DNA (`fl://profile`), telemetry
(`fl://telemetry`), and Session Console rendering — to run without waiting on an
in-flight FL operation.

The wake message is consumed (`event.handled = True`) and never reaches FL's
MIDI routing. The bridge also ticks from `OnIdle` where FL calls it, but FL
Studio 2026 (26.1.7+, verified) never calls `OnIdle` for this script:
`idle_calls` in the heartbeat stays 0 and everything runs on wakes.
`OnUpdateMeters` with `device.setHasMeters()` was tried as an alternative tick
source, and FL doesn't call it either, even during playback. As a
consequence the heartbeat only refreshes when a wake arrives. The client
therefore treats a stale heartbeat as "probe with a wake first", not as
"offline". Async automation recordings are driven the same way: while one
runs, the client sends wakes every 20 ms.

The server discovers Windows MIDI outputs through winmm and macOS destinations
through CoreMIDI. Both the sender and doctor use the same selection. An explicit
`FLMCP_MIDI_PORT` selects a destination by name. Otherwise they prefer a name
containing `fLMCP`, followed by `loopMIDI` on Windows or `IAC` on macOS.
On macOS, the stdio server publishes a virtual source at startup if no destination
matches, or whenever `FLMCP_MIDI_PORT=virtual`. The bridge client retains the source
across tool calls and reconnects, and releases its endpoint and client at shutdown. CoreMIDI builds
packet lists with its native functions and releases owned Core Foundation strings.
A timed channel audition sends a second bridge command at velocity zero after a server-side delay.

## Piano-roll path

`flpianoroll` is importable only inside piano-roll scripts, FL's API can't run
one, and "Run last script again" (`Ctrl+Alt+Y` / `Cmd+Opt+Y`) knows nothing
about scripts run in an earlier session:

1. A `piano_roll_*` or `gen_emit_*` tool opens any explicitly selected score and
   writes `fLMCP_request.json` into `Settings/Piano roll scripts/`. The request
   contains a unique `request_id` and an `actions` list.
2. **Triggering `ComposeWithLLM`**:
   - **Windows**: `fl_windows.run_piano_roll_script` posts a click on the Tools
     icon of the open piano roll's caption bar, then posts Up × *n* and Enter to
     the popup menu. The menu follows the real cursor, so posted mouse
     coordinates don't pick items, but posted keys do. Up from no selection wraps
     to the last item, and the Scripts column ends with FL's and the user's
     `.pyscript` files in name order, so *n* is the script's position from the
     end. FL 26.1.7+ promotes a folder containing a single direct script and
     shows larger categories above the alphabetic list. Duplicate file stems can
     appear more than once. Nothing takes the focus, the mouse or the keyboard.
     If that fails, `keystroke.py` focuses FL and sends `Ctrl+Alt+Y` via
     `SendInput`.
   - **macOS**: when Accessibility permission (`AXIsProcessTrusted`) is granted
     and FL Studio is frontmost, `_mac_piano_roll_script` first attempts a
     deterministic Accessibility menu traversal (`ax_menu_named`, bounded by a
     time and node budget) to click the named `ComposeWithLLM` script item
     directly. If FL's AX hierarchy does not expose the named menu item, it
     falls back to `Cmd+Opt+Y` (`hotkey_last_script`). If permission or focus
     prevents triggering, the queue stays intact for a manual Tools menu run on
     the original score.
3. `ComposeWithLLM.pyscript` reads and empties the queue before applying edits.
   It writes the full note list and request ID to `fLMCP_state.json`. The tool
   waits for its own request ID, so a delayed callback cannot acknowledge a
   later edit. The script also accepts legacy list-shaped queues.

If the server triggered the script and no state came back within the wait,
`stage_and_run` empties the queue, so stale edits can't run on a later script
run. The timeout leaves the result of the first attempt unconfirmed. When a
manual queue remains pending, the server refuses to select another score, append
edits, or trigger any new Piano Roll request until the pending batch runs or is
cleared.

Piano-roll tools and generators stage note times in project bars. The pyscript
reads the active score’s meter when it applies the request, including when the
controller is offline. Legacy request fields in quarters retain their units.
Filtered edits modify FL note objects directly, and duplication uses FL’s note clone.
MIDI file import maps the source meter's bar positions onto target bars and
rolls back native notes if insertion fails. MIDI file export uses native PPQ and
maps note colors to MIDI channels. The export can retain score meter metadata
when the bridge cannot supply tempo.

## Saved project inspection & binary `.flp` format

`project_inspect_flp` reads `FLhd` and `FLdt` from a local file through a pure
Python parser (`flp_parser.py`). It reports serialized channels, pattern notes
(24-byte `ev 224` records), pattern and mixer names, arrangements, playlist
tracks, clips, markers, and time signatures in project ticks. It skips unknown
framed events and reports unsupported clip layouts in `warnings`. The file size
limit is 256 MiB. This path runs entirely in the server and never loads a plugin
or starts FL. Unsaved edits are available only through the live bridge.

`FLhd` stores the channel count and PPQ. Key `FLdt` event numbers handled by the
parser, writer, builder, automation, routing, and Patch Mine engines are listed
below. Legacy layouts follow the [PyFLP format models](https://github.com/demberto/PyFLP).

| Data | Event numbers |
| --- | --- |
| Version, tempo, time signature, title, author, genre | 199, 156 (milli-BPM), 17 / 18, 194, 207, 206 |
| Channel start, type, name, plugin name, sample path | 64, 21, 192 or 203, 201, 196 |
| Mixer target, wrapped plugin state / binary path | 22 or 104, wrapper chunk 55 within 213 |
| Pattern number, name, 24-byte note records | 65, 193, 224 |
| Automation Clip envelope & controller links + formula | 234 (envelope), 227 (`FL_RemoteCtrl_Int`), 230 (`FL_RemoteCtrl_Formula`) |
| Mixer insert name, record, dynamic FX slot count & slots | 204, 236, 53 (FL 2026.2+, up to 25 slots), 98 |
| Mixer routing bitmask & initial parameter / send records | 235 (`FL_MixerRouting`), 225 (`FL_InitFxParams`) |
| Arrangement, track, clip list | 99/241, 238/239, 233 |
| Marker position, name, and time-signature marker fields | 148, 205 |

A fresh save from FL 26.1.7+ uses extended event `172`, a 16-bit channel mixer
target (`104`), and 88-byte playlist rows; FL 2026.2 adds dynamic mixer FX slot
counts (`ev 53`, up to 25 slots per track). The parser also handles 32-, 60-,
and 80-byte playlist rows.

## Server internals

- `server.py` — builds the `MCPServer`, installs the split `fl_state_lock`
  middleware (`serialize_fl_calls`), records mutating calls to the Action
  Journal, registers tools (`tools/`), all 10 resources (`resources/project.py`
  for the 7 live `fl://*` views plus `fl://profile`, `fl://telemetry`, and
  `ui://flmcp/session-console`), and 15 prompts (`prompts.py`), and supplies the
  model-facing `instructions`.
- `tools/_meta.py` — `ToolRegistrar.read(title)` / `.write(title, destructive=)`
  attach MCP tool annotations (`readOnlyHint`, `destructiveHint`,
  `idempotentHint`, `openWorldHint`) to every tool and wrap rich `_media`
  payloads via `mcp_ux.build_rich_call_result`.
- `tools/_toolsets.py` & `tools/_compact.py` — `FLMCP_TOOLSETS` /
  `FLMCP_DISABLE_TOOLS` selection. Default `compact` mode exposes **15 tools**
  (4 discovery tools `fl_ping`, `fl_list_toolsets`, `fl_search_tools`,
  `fl_enable_toolsets` + 11 domain routers covering all **292 capabilities**).
  Flat presets (`core` 56, `lean` 65, `mix` 85, `all` 292) or individual groups
  can be chosen at startup or loaded dynamically via `fl_enable_toolsets`
  (`tools/list_changed`).
- `prompts.py` — **15 guided prompts** (`make_beat`, `write_chord_progression`,
  `hum_to_melody`, `flip_song_to_dnb`, `mix_check`, `project_overview`,
  `version_safe_arrange`, `master_to_reference`, `vocal_production`,
  `build_kit_workflow`, `arrange_from_reference`, `first_run_setup`,
  `match_reference_mix`, `export_release_pack`, `create_fl_script`) with
  `@mcp.completion()` argument completions for genres, keys, moods, templates,
  vocal/kit styles, BPMs, bars, and target LUFS.
- `mcp_ux.py` — MCP 2.x rich-media and interaction layer: turns `_media` file
  descriptors into inline `ImageContent`, bounded WAV `AudioContent` previews,
  and `ResourceLink`s alongside JSON `TextContent` + `structured_content`,
  forwards `ctx.report_progress`, and provides `ctx.elicit` confirmations with
  graceful fallback for non-eliciting clients.
- `job_manager.py` — `BackgroundJobManager` backed by a bounded
  `ThreadPoolExecutor` (default 3 workers) for non-blocking long-running work
  (CLI renders, stem separation, analyses). Enforces `conflict_paths` so two
  active jobs never clobber the same output path, wires cancellation hooks and
  progress forwarding, evicts finished jobs past retention, and exposes
  `fl_job_list`, `fl_job_status`, `fl_job_result`, and `fl_job_cancel`.
- `codex_config.py` — updates the Codex MCP server table with a backup and
  atomic replacement. `setup_service.py` and `cli.py` compare installed FL
  scripts against bundled bytes before repairing them (`fl_setup` / `flmcp doctor`).
- `paths.py` — resolves FL's user data folder from
  `HKCU\Software\Image-Line\Shared\Paths\Shared data` (Windows) or
  `~/Library/Preferences/Image-Line/reg.xml` (macOS), falling back to
  `~/Documents/Image-Line/FL Studio/Settings`.
- Audio and voice modules import `numpy` / `scipy` / `librosa` / `soundfile` /
  `sounddevice` lazily, so the core server runs without them (enforced by
  `tests/test_lazy_imports.py`).

## Server-side engines

These engines run entirely in the server process (pure stdlib unless noted) and
never require new bridge handlers, so they work on FL Studio 2024 through 2026
and mostly with FL closed.

- **Project memory & Producer Style DNA** (`project_memory.py`) — a
  `<Song>.flmcp.json` sidecar next to the `.flp` (or
  `<bridge dir>/project_memory/` for unsaved projects) holding track roles,
  musical context, preferences and decisions (atomic writes; user-confirmed
  roles are `locked`), plus a global Producer Style DNA profile
  (`project_style_dna`, readable as `fl://profile`) mined from past `.flp`
  projects.
- **Batched FLP transactions & surgical FLP edits** (`flp_transaction.py`,
  `flp_writer.py`) — `tx_queue` records operations in memory; `tx_preview`
  compiles them against a snapshot in a temporary folder and diffs the result
  with full musical diffing (`diff_flp`: byte/musical identity, notes, FX slots,
  automation envelopes/links, mixer routing, time signature). Contiguous
  additive ops fold into `flp_builder.build_flp` interleaved in exact queue
  order with post-build **surgical edits** (`SURGICAL_OPS`: `move_clips`,
  `delete_clips`, `duplicate_section`, `replace_pattern_notes`,
  `transpose_pattern`) and `set_mixer_routing`. `tx_commit` compiles,
  re-parses to verify, archives old and new files under
  `<project dir>/.flmcp/versions/<stem>_<hash>/` (`vNNNN_<sha>.flp` +
  `manifest.json`) and replaces the project atomically unless it changed on disk
  meanwhile. `versions`, `version_diff` and `version_rollback` manage that
  immutable store.
- **Linked Automation Clips** (`flp_automation.py`) — encodes and decodes native
  `ev 234` envelope points (all 13 FL curve modes) and canonical `ev 227`
  (`FL_RemoteCtrl_Int`, 20-byte `<5I`) parameter links plus optional `ev 230`
  (`FL_RemoteCtrl_Formula`, e.g. `"1-Input"`) strings placed before the first
  `ev 64`. Supports channel, global (`tempo`, `master_volume`), mixer track
  (`mixer_volume`, `mixer_pan`, `mixer_stereo_sep`), `mixer_send`, FX slot
  (`slot_mute`, `slot_mix`), and channel/mixer `plugin_param` targets with
  FL-version-aware parameter bases (`0x7000` on FL ≥ 24.2, `0x2000` legacy).
- **Offline Mixer Routing** (`flp_routing.py`) — decodes, builds, and patches
  per-track `ev 235` routing bitmasks and project-wide `ev 225` 12-byte `<III`
  send-level records (`0` = silent sidechain, `12800` = 0 dB unity omitted,
  `16000` = +5.6 dB). Enforces track bounds, rejects Master/Current and
  self-routes, verifies full-graph acyclicity (no feedback loops), preserves
  untouched tracks and `ev 225` records byte-for-byte, and round-trip verifies
  every write.
- **Patch Mine** (`patch_mine.py`) — harvests binary plugin states and mixer FX
  chains (up to 25 slots on FL 2026.2+, strictly 10 slots on earlier targets)
  from `.fst` presets and saved `.flp` projects into a SQLite index
  (`patch_mine.sqlite3` in the bridge folder, `FLMCP_PATCH_MINE_DB` overrides).
  `flp_build`, `midi_to_flp`, and `tx_queue` graft stored binary states into
  projects so offline projects get real playable synths and FX chains.
- **Multitrack MIDI-to-FLP, Song Arranger, Kit Builder & Takes**
  (`midi_to_flp.py`, `song_arranger.py`, `kit_builder.py`, `variations.py`) —
  compiles format 0/1 `.mid` files with GM role mapping, odd meters, and Patch
  Mine auto-grafting; turns 4–8 bar `.flp` sketches into full blueprint or
  audio-reference arrangements while preserving existing Audio Clips and user
  Playlist tracks; assembles key-matched drum + 808 kits with inline audition
  previews; and manages compose/patch variation takes (`fl_take_list`,
  `fl_take_keep`, `fl_take_discard`).
- **Process-isolated live audio capture** (`win_process_loopback.py`,
  `mac_audio_tap.py`, `live_audio.py`) — on Windows 10 2004+ (build 19041)
  `ActivateAudioInterfaceAsync` on `VAD\Process_Loopback` yields an
  `IAudioClient` that hears only FL Studio's process tree; macOS 14.2+ uses a
  zero-driver CoreAudio Process Tap; older systems fall back to endpoint or
  input loopback. Every capture attaches structured `capture_provenance`
  (`backend`, `isolated_to_fl`, `fl_pid`, `fallback_used`, `signal_quality`),
  and `strict_fl_only=True` refuses non-isolated desktop fallback.
- **Session Console 4.0** (`session_console.py` + `console_server.py` + `assets/session_console.{html,css,js}`) — an MCP App served as
  `ui://flmcp/session-console` (`text/html;profile=mcp-app`, strict CSP with
  `media-src data: blob:` and zero network domains) and standalone loopback companion (`flmcp console`).
  Features a 2-row Studio Meter Bridge (transport + full-width L/R/LUFS/True-Peak bars with
  peak-hold ticks and latching CLIP LED), a 3-tab WAI-ARIA workspace (**Studio**, **Mix & Master**,
  **Setup & Health**), Live Mixer Strip (Mute/Solo/dB fader), 7-band Reference Mix Match SVG
  spectrum, 6-platform BS.1770 Delivery Compliance cards, 1-click Setup & Health self-test
  (with offline Welcome dialog detection), version timeline, musical `diff_flp` viewer,
  A/B audio audition player, Takes panel, Background Jobs strip, and humanized Action Journal.
  Merges `session_console.latest_telemetry()` (also exposed as JSON via `fl://telemetry`).
- **Durable Server State & Filesystem Sandbox** (`state_store.py`, `path_guard.py`, `action_journal.py`) — persists pending FLP transactions, variation takes, background job history (marking interrupted jobs after a restart), and the Action Journal under `~/.flmcp/state/` (`FLMCP_STATE_DIR` / `FLMCP_PERSIST_STATE`); `path_guard` blocks sensitive OS/credential directories by default and enforces opt-in `FLMCP_ALLOWED_DIRS` workspace boundaries across all file-touching tools.
- **Semantic Plugin Ontology & Character-Aware Factory Presets** (`plugin_semantics.py`, `factory_patches.py`) — maps 35 canonical sound-design controls and 12 musical macros across 33+ FL stock and top 3rd-party VST profiles (filtering wrapper `MIDI CC #` noise, exposed via `plugin_semantic_map` and `plugin_shape_sound`), and ranks FL Studio's installed factory `.fst` generator presets by musical character/role (`Sytrus`, `FLEX`, `3x Osc`, `FPC`, etc.) so `flp_build` and `midi_to_flp` graft real playable `ev 213` states out of the box (with explicit silence warnings when no `.fst` is available on disk).
- **Extensions** (`EXTENSIONS` in `tools/_toolsets.py`) — a tool group for one kind of
  user, off in every preset (`all` included) until `FLMCP_TOOLSETS` or `fl_enable_toolsets`
  names it. While it is off, its tools are missing from the listing, the search index and the
  routers; a search that matches it only gets a hint that it exists. The module's `GUIDE` is
  shown when it is turned on. An extension must not import heavy packages, open a port or
  start a thread before one of its tools runs (`tests/test_extensions.py`).
- **Drum & bass track builder** (extension `dnb`: `dnb/` package, `tools/dnb.py`) — everything
  revolves around one JSON track spec: `dnb_idea`/`dnb_analyze` → spec →
  `dnb_preview` → changes → `dnb_build` → `.flp` → `dnb_compare` → `dnb_release`. `spec.py` checks
  it and expands it into hits per bar (pure Python); `compose.py` writes original
  specs from a style and a seed (a drop is drums, a sub riff and one bass that answers it),
  with chords and riffs over them from `theory.py` and the sounds that play them from
  `band.py`; `library.py` finds the samples and
  multisampled instruments FL Studio installs (`factory:` names, never copied into the
  repository) and `samples.py` plays, pitches, stretches and chops them; `voices.py`, `formants.py` and `dsp.py`
  synthesize the sounds (growls are a harmonic source through moving vowel
  formants, so `say` and `like` can shape them); `kit.py` renders them to WAV and
  reuses the unchanged ones (`kit.json` holds their fingerprints); `project.py`
  maps the song onto Sampler channels, patterns, automation clips, mixer buses and
  native effects through `flp_builder`; `mixdown.py` computes the same mix without FL
  (measured within about 0.5 dB per band of FL's render) and `preview.py` measures it
  section by section, including how far the mids fall between the hits (`analysis.beat_gaps`:
  16-25 dB in the released drop it was tuned on, 10-14 dB in ones that sounded crowded); `reference.py` transcribes a finished
  track (from separated stems it makes one `like` growl per kind of eighth note);
  `compare.py` measures two renders against each other and turns the
  differences into spec changes; `release.py` renders the project (through FL when it can) and
  `master.py` brings it to the level and true peak of each release file. numpy and scipy are imported only when a sound is
  rendered or audio is read.
- **Jam** (extension `dnb`: `dnb/jam.py`, `dnb/jam_server.py`, `dnb/ui/`, `tools/dnb_jam.py`) —
  the user's page and the agent's tools edit one track through files in the track's folder:
  the spec, its versions, takes, songs, offers and notes. `Jam` is the only writer, `rev`
  counts the changes, and both sides wait on it, so the server, `flmcp jam` and several agents
  can share a session. `listen.py` hears pitch and hits, `fit.py` finds the tempo, bar line and
  scale and puts them on 16ths, `take.py` combines the two, `song.py` reads a finished song
  (tempo, bars, key, chords, tune, the parts that come back), `theme.py` turns any of these into the
  `theme` that `compose.py` writes from, and `edit.py` limits a rewrite to chosen
  sections and layers. `song.py` counts with `beats.py` (Beat This! small) and names chords with
  `chords.py` (BTC), both re-implemented in numpy; `models.py` downloads their weights once, checks
  the SHA-256 and unpickles only tensors. The user's corrections (`right` in a song's entry) go into the
  reading and are not patched onto its result. `vocals.py` finds the sung lines, hook, shout and chops
  of a voice, `singing.py` pins them to the grid and shifts them (WSOLA in numpy), and `unmix.py` runs
  `audio-separator` as a separate program, in a short temporary folder because its file names outgrow
  Windows paths. `hunt.py` offers sounds in rounds along the axes of `tones.py`,
  `taste.py` keeps what was picked in `taste.json` next to the tracks, and `beside.py` lines a
  reference up with the track. Long work runs in `Jam._job`, one job per thing, and the page polls it. The page is plain HTML, CSS and JavaScript without a build step. Its
  server listens on 127.0.0.1, checks the `Host` and `Origin` headers and hands the page a
  token that every other request must carry; it starts with `flmcp jam` or the first `dnb_jam` call.
- **Native effect states in real units** (`fx_states.py`) — encodes and decodes
  the `ev 213` state of eleven stock effects (EQ 2, Limiter, Soft Clipper,
  Compressor, Reeverb 2, Delay 3 and others), so `mixer_chains` can describe a
  chain as `[{plugin, params}]` instead of grafting a preset. The field positions
  and value laws were measured on FL 26.2.3.
- **Live ↔ Offline Project Sync & Musical Ears 2.0** (`project_sync.py`, `musical_critique.py`) — tracks live FL vs disk `.flp` fingerprints (`in_sync` / `disk_ahead` / `fl_dirty` / `fl_closed` / `different_project`) with `project_sync_status`, `project_sync_handoff`, and a live Sync Banner in Session Console 4.0; analyzes sub-band `20–120 Hz` mono phase cancellation, onset groove pocket & swing, chroma tonal clashes, and bar-level arrangement dynamics via `mixer_critique_mix` and `audio_musical_critique`.
- **FLBench, Agent Trajectory Evals & Bridge AST Audit** (`flbench/` package, `agent_eval.py`) — offline deterministic self-test & benchmark
  suite (**100/100** tasks across 20 categories, runnable via `fl_run_benchmark`
  or `scripts/run_flbench.py`), **30/30** end-to-end producer agent trajectories (`scripts/eval_agent_trajectories.py` offline contract + live Anthropic/OpenAI/Gemini runner), strict bridge AST sandbox audit (`tests/test_bridge_audit.py`), real `FL64.exe`/`OsxFL`
  behavioral E2E suite (`scripts/fl_smoke_e2e.py`), and Node.js Session Console
  DOM tests (`tests/js/session_console.test.mjs`).

`flmcp doctor` and `fl_setup(action="check")` report the state of these
components (process loopback / CoreAudio tap availability, the `[audio]` extra,
Patch Mine index, and journal persistence) as structured checks.

## Bridge internals

- Handlers are plain functions `h_<group>_<name>(params) -> JSON-able` in
  `device_FLStudioMCP.py`; the action name `group.name` maps to them.
- `meta.ping`, `meta.info` and `meta.introspect` report versions and, for
  `introspect`, every callable (with docstrings) the running FL exposes — the
  ground truth for API-version gating.
- FL API version is read from `general.getVersion()`; newer FL 2026 calls are
  guarded by version checks or `hasattr` so the same script runs on FL 2024
  (API 3x) through FL 2026 (API 45).

See [`FL_API_2026.md`](FL_API_2026.md) for the API changes between FL 2025 and
2026, and [`LIMITATIONS.md`](LIMITATIONS.md) for what FL's API cannot do.

## Server-side mixing and render

`mix_session.py` stores named mixer checkpoints in the user's cache,
configurable with `FLMCP_CHECKPOINT_DIR`. Capture batches track reads and pages
plugin parameters; organizer checkpoints also capture affected channel names and
insert assignments. A checkpoint requires a reliable FX slot inventory.
Unlike the display listing, a failed read of slot occupancy, identity, or an
available slot control aborts the checkpoint. An empty slot has a specific
meaning on restore, which may bypass an effect added since the checkpoint.
Restore verifies the resulting mixer and channel state.
The existing `plugins.setParam` and `mixer.setSlot` actions accept optional
expected plugin names. Parameter writes can also check the control count and
label inside the FL callback. The protocol 2 envelope is unchanged. Refresh
the installed bridge to enable these checks and strict checkpoint reads.
Master fits request the same strict rack scan with `mixer.fxSlots`.
When a single-step fit reads live settings, the two selected slots must
match on the existing second scan before any checkpoint or auto-load.
Older bridges ignore the strict option. Repeated identical omissions
can defeat the two-scan check on those versions.

Patch restores check the full layout once for new snapshots. For writes
beyond the first 32 controls the server reads the next target addresses again
before dispatch. On a mismatch, check the original instance and its undo
history before retrying. Previous batches can already have taken effect.
Two instances exposing the same name and layout cannot be distinguished
by these checks. Older snapshots have only the name to check.

Native FL uses consecutive parameter indices. Some adapters paginate by
position but address setters by a different ID. If the batch inventory is
empty or contains nonordinal IDs, the server verifies direct pages against
the reported plugin and any batch layout. These snapshots record the IDs
in the layout digest and preserve unmapped controls. Later write batches
recheck the positions of the affected IDs. Mixer checkpoints use the
same checks. Recovery passes the IDs to read in `value_indices` for each
page, using the full backup order to locate them. An adapter translating
IDs must translate this list as well as setters. Final verification reads
all values. Semantic edits use the position from the original scan and
verify the returned ID. Single-call clients can inspect and save via
direct pages. No failed batch is replayed as individual writes.
The inventory accepts integer IDs under `idx` or `index`. Without a
page `total` the server asks `plugins.paramCount` and also checks a
legacy page `count` if present. If the count method is explicitly
unsupported, a valid inline count and complete page suffice. This includes
the dispatcher's unknown-action response for `plugins.paramCount`, whether
received directly or wrapped by the protocol 2 client. Timeouts,
other errors, contradictions and short pages fail. Normalized edits
use the verified row's `value_string` or `display`. The checkpoint keeps
the exact FX slot name, including whitespace, on both read paths.
Master limiter discovery still searches 512 controls for the ceiling.
Full layout checks also compare the remaining IDs and labels with the
checkpoint, using page offsets only to locate rows.

Full mix convergence records each attempted write and saves a position in
that list with each checkpoint. Automatic rollback considers only the
faders, pans, stereo controls, complete EQ bands and limiter ceiling
dispatched since the selected checkpoint. A cancelled readback leaves the
write in the list. A verified rollback discards that suffix. The server
can restore earlier faders even if the ceiling's value or layout becomes
unreadable. It verifies all saved controls and reports residual differences
without writing to unrelated controls. Explicit checkpoint restores retain
their full scope. A manual edit to the very same dispatched control is
indistinguishable from an unconfirmed write.

Automatic recovery passes the dispatched `recovery_fields` and optional
limiter `recovery_slot` on the existing `mixer.checkpointTrack` read.
Unrelated FX getters cannot block the reset. A missing limiter identity
blocks the ceiling reset while allowing independent fader recovery.
Initial capture and final verification still read the complete checkpoint.
An older bridge ignores the options and can fail recovery on a broken FX
read. Updating both sides enables the narrower read and refusal reporting.

Automatic design and variation recovery tracks the controls in each published
batch. Accepting a better audition starts a new record for recovery to that
sound. The outer tool retains a separate record for exceptional recovery to
the initial patch. The server raises `CommandNotRun`, a local `RPCError` subtype, if it
could not publish the file or confirmed that FL acknowledged a replacement
no-op. A missing reply alone leaves execution uncertain. Recovery includes
those uncertain controls and excludes commands known never to have run.
For automated recovery the server also requests `report_rejection` on
`plugins.setParam` and the full mix's `plugins.setParamValue`, `mixer.setEQBand`,
`mixer.setVolumeDb`, `mixer.setPan` and `mixer.setStereoSep`.
The EQ preflight ends before the first setter, including a frequency
probe on older versions of FL. Ordinary EQ requests keep their error handling.
The bridge returns an application error with `not_run`
only if the read-only guard refused the edit before entering the setter.
Refusals never erase earlier writes to the same address. An exception in
the setter leaves execution uncertain, even if the message looks identical.
It checks every label and requires valid readings for all reset targets.
Unrelated values can be temporarily unreadable, including between targets
on the same page. During recovery only, `plugins.params` accepts
`value_indices` (up to 128 absolute addresses in the requested page).
It returns only the index and label for the other controls. A separate
unfiltered read verifies the entire saved state afterward. Both options
are action parameters within protocol 2. Refresh the installed bridge for
both safeguards. Older bridges ignore them and can still fail recovery.

Both master fit readers use the same physical controls. A targeted lookup
can skip a row if its getter fails. Verify the required labels before
planning, including all seven frequency and level pairs, even on fallback.
Legacy adapters can leave both displays unset for a flat band. The 0 dB
default requires the stock normalized centre of 0.5. The same restriction
applies to an absent display for the Limiter gain and ceiling.
The one-step fit and every iteration recheck both measured slot choices
before applying edits. An iterative fit that cannot confirm the slots
stops before writing and reports the last good checkpoint. Restoring it
automatically at that point could overwrite a manual adjustment.

Higher-level mixing engines (`mix_doctor.py`, `mix_balance.py`,
`mix_converge.py`, `vocal_engine.py`, `ears_pro.py`) build checkpointed
preview-then-apply workflows for diagnosis, role-based balancing, live stem
bouncing, vocal chains, and closed-loop 7-band EQ 2 + Limiter mastering.

`fl_render.py` launches the FL executable on a saved project while interactive
FL is closed (or queues via `wait_for_fl_close_sec` / `RenderQueue`), supports
multi-format exports (`/Ewav,mp3,flac,ogg` with per-format fallback), `/Z`
zipped project exports, cancellation, and post-render BS.1770 loudness analysis
(`loudness.py`, bounded block processing), publishing outputs atomically from a
fresh staging directory only after verification succeeds.
