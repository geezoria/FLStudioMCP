# fLMCP — Architecture

## Components

| Component | Runs in | Role |
| --- | --- | --- |
| `flmcp` server (`src/fl_studio_mcp/`) | Your AI app, as a stdio subprocess | MCP SDK 2.x `MCPServer`: 14 default compact tools (10 domain routers + 4 discovery tools covering 253 capabilities, or `FLMCP_TOOLSETS=all` for all 253 flat typed tools), 8 resources (7 `fl://` views + the `ui://flmcp/session-console` MCP App), 8 prompts. Serializes FL calls, talks to the bridge through files. |
| Controller bridge (`fl_bridge/device_FLStudioMCP.py`) | FL Studio, as a MIDI controller script | Reads commands, runs FL API calls on FL's main thread, writes responses and a heartbeat. |
| Piano-roll script (`fl_bridge/piano_roll/ComposeWithLLM.pyscript`) | FL Studio's piano roll | The only place `flpianoroll` (add / delete notes) is importable. |
| CLI (`src/fl_studio_mcp/cli.py`) | Your terminal | `flmcp install / doctor / config / uninstall`. With no arguments it starts the server. |

## Why a file transport

FL Studio 2025 and 2026 run controller scripts in a **sandboxed
sub-interpreter**. The earlier 0.3 bridge opened a TCP socket on a background
thread, which no longer works: `threading`, `socket` and most of `os`
(`remove`, `replace`, `stat`, `mkdir`) fail or are missing. Built-in `open()`
still works. Controller callbacks (`OnIdle`, `OnMidiMsg`, `OnRefresh`, …) all
run on FL's main thread, which is where FL API calls belong anyway.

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
{"protocol": 2, "bridge_version": "0.5.0", "api_version": 45, "fl_version": "…",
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

## Request lifecycle

```
MCP tools/call ──► serialize_fl_calls middleware (anyio lock: one FL call at a time)
               ──► BridgeClient.call(action, **params)
                     1. fresh heartbeat?          no → wake probe → RPCError "bridge unavailable"
                     2. take mcp_command.lock
                     3. write mcp_command.json   (temp file + os.replace, retried on Windows sharing errors)
                     4. MIDI wake: CC 119 / ch 16 → loopMIDI (Windows) or CoreMIDI (macOS)
                     5. poll mcp_response.json every 8 ms until id matches or timeout
                                     │
FL Studio main thread ───────────────┼───────────────────────────────────────────
   OnMidiMsg (wake CC) ─┐            ▼
   OnIdle ──────────────┴─► _run_bridge_tick (re-entrancy guarded)
                              read command → dispatch "group.name" to h_group_name(params)
                              → write mcp_response.json → refresh heartbeat
                              → step pending automation recordings
```

The wake message is consumed (`event.handled = True`) and never reaches FL's
MIDI routing. The bridge also ticks from `OnIdle` where FL calls it, but FL
Studio 2026 (26.1.7, verified) never calls `OnIdle` for this script:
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
A timed channel audition
sends a second bridge command at velocity zero after a server-side delay.

## Piano-roll path

`flpianoroll` is importable only inside piano-roll scripts, FL's API can't run
one, and "Run last script again" (`Ctrl+Alt+Y`) knows nothing about scripts
run in an earlier session:

1. A `piano_roll_*` or `gen_emit_*` tool opens any explicitly selected score and
   writes `fLMCP_request.json` into `Settings/Piano roll scripts/`. The request
   contains a unique `request_id` and an `actions` list.
2. `fl_windows.run_piano_roll_script` posts a click on the Tools icon of the
   open piano roll's caption bar, then posts Up × *n* and Enter to the popup
   menu. The menu follows the real cursor, so posted mouse coordinates don't
   pick items, but posted keys do. Up from no selection wraps to the last item,
   and the Scripts column ends with FL's and the user's `.pyscript` files in
   name order, so *n* is the script's position from the end. FL 26.1.7 promotes
   a folder containing a single direct script and shows larger categories above
   the alphabetic list. Duplicate file stems can appear more than once. Nothing takes the
   focus, the mouse or the keyboard. If that fails, `keystroke.py` focuses FL
   and sends `Ctrl+Alt+Y` via `SendInput`.
3. `ComposeWithLLM.pyscript` reads and empties the queue before applying edits.
   It writes the full note list and request ID to `fLMCP_state.json`. The tool
   waits for its own request ID, so a delayed callback cannot acknowledge a
   later edit. The script also accepts legacy list-shaped queues.

If the server triggered the script and no state came back within the wait,
`stage_and_run` empties the queue, so stale edits can't run on a later script
run. The timeout leaves the result of the first attempt unconfirmed. On macOS,
step 2 attempts `Cmd+Opt+Y` through System Events in frontmost FL. It requires
Accessibility permission and ComposeWithLLM as the last script. If the server
cannot trigger it, the queue remains available for a manual Tools menu run on the
original score. The server refuses to select another score, append edits, or trigger
any new Piano Roll request until the pending batch runs or is cleared.

Piano-roll tools and generators stage note times in project bars. The pyscript
reads the active score’s meter when it applies the request, including when the
controller is offline. Legacy request fields in quarters retain their units.
Filtered edits modify FL note objects directly, and duplication uses FL’s note clone.
MIDI file import maps the source meter's bar positions onto target bars and
rolls back native notes if insertion fails. MIDI file export uses native PPQ and
maps note colors to MIDI channels. The export can retain score meter metadata
when the bridge cannot supply tempo.

## Saved project inspection

`project_inspect_flp` reads FLhd and FLdt from a local file through a pure Python
parser. It reports serialized channels, pattern and mixer names, arrangements,
playlist tracks, clips and markers in project ticks. It skips unknown framed
events and reports unsupported clip layouts in `warnings`. The file size limit
is 256 MiB. This path runs entirely in the server and never loads a plugin or
starts FL. Unsaved edits are available only through the live bridge.

FLhd stores the channel count and PPQ. Selected FLdt event numbers are listed
below. Legacy layouts follow the [PyFLP format models](https://github.com/demberto/PyFLP).

| Data | Event numbers |
| --- | --- |
| Version, tempo, title, author, genre | 199, 156 (milli-BPM), 194, 207, 206 |
| Channel start, name, plugin name, sample path | 64, 192 or 203, 201, 196 |
| Mixer target, wrapped plugin path | 22 or 104, wrapper chunk 55 within 213 |
| Pattern number and name | 65, 193 |
| Mixer insert name and insert record | 204, 236 |
| Arrangement, track, clip list | 99/241, 238/239, 233 |
| Marker position and name | 148, 205 |

A fresh save from FL 26.1.7 used extended event 172, a 16-bit channel mixer
target (104), and 88-byte playlist rows. The parser also handles 32-, 60- and
80-byte playlist rows. A marker placed at tick 768 read back at that tick.

## Server internals

- `server.py` — builds the `MCPServer`, installs the serialization middleware,
  registers tools (`tools/`), resources (`resources/`) and prompts
  (`prompts.py`), and holds the model-facing `instructions` (index conventions,
  workflow hints).
- `tools/_meta.py` — `ToolRegistrar.read(title)` / `.write(title, destructive=)`
  attach MCP tool annotations (`readOnlyHint`, `destructiveHint`,
  `idempotentHint`, `openWorldHint`) to every tool.
- `tools/_toolsets.py` — `FLMCP_TOOLSETS` / `FLMCP_DISABLE_TOOLS` selection;
  `fl_ping`, `fl_list_toolsets`, `fl_search_tools`, and `fl_enable_toolsets` are always registered.
- `codex_config.py` updates the Codex MCP server table with a backup and an atomic replacement. Doctor compares installed FL scripts against the bundled bytes before repairing them.
- `paths.py` — resolves FL's user data folder from
  `HKCU\Software\Image-Line\Shared\Paths\Shared data`, falling back to
  `~/Documents/Image-Line/FL Studio/Settings`.
- Audio and voice modules import numpy / librosa / sounddevice lazily, so the
  core server runs without them.

## v1.0 server-side engines

These run entirely in the server process (pure stdlib unless noted) and never need
new bridge handlers, so they work on FL 2024 through 2026 and mostly with FL closed.

- **Project memory** (`project_memory.py`) — a `<Song>.flmcp.json` sidecar next to
  the `.flp` (or `<bridge dir>/project_memory/` for unsaved projects) holding track
  roles, musical context, preferences and decisions. Writes are atomic; roles the user
  confirmed are `locked`. The server instructions tell the model to read it at session
  start (`memory_get`) and record decisions (`memory_update`).
- **Batched FLP transactions** (`flp_transaction.py`) — `tx_queue` only records
  operations in memory; `tx_preview` compiles them against a snapshot in a temporary
  folder and diffs the result; `tx_commit` compiles again, re-parses to verify, archives
  old and new files under `<project dir>/.flmcp/versions/<stem>_<hash>/` (immutable
  `vNNNN_<sha>.flp` plus `manifest.json`) and replaces the project atomically unless it
  changed on disk meanwhile. `versions`, `version_diff` and `version_rollback` read that
  store; a rollback archives the current file first, so it can itself be undone.
- **Patch Mine** (`patch_mine.py`) — harvests binary plugin states and mixer FX chains
  from `.fst` presets and saved `.flp` projects into a SQLite index
  (`patch_mine.sqlite3` in the bridge folder, `FLMCP_PATCH_MINE_DB` overrides it).
  `flp_build` and `tx_queue` graft the stored events into new projects, so offline
  projects get real instruments and chains instead of empty placeholders.
- **Windows process loopback** (`win_process_loopback.py`) — on Windows 10 2004+
  (build 19041) `ActivateAudioInterfaceAsync` on `VAD\Process_Loopback` yields an
  `IAudioClient` that hears only FL Studio's process tree, so `mixer_listen` and live
  capture skip browser and notification audio. Older builds fall back to endpoint
  loopback (`live_audio.py`); macOS 14.2+ uses a CoreAudio Process Tap.
- **Session Console** (`session_console.py`) — an MCP App served as
  `ui://flmcp/session-console` (`text/html;profile=mcp-app`, strict CSP, no network
  domains). It renders the version timeline, energy curve, project memory and recent
  journal entries from `fl_session_console` state, and calls back into the diff,
  rollback and patch-morph tools through the host. The resource merges the latest
  telemetry (`session_console.latest_telemetry()`, when available) into its initial state.
- **Action Journal** (`action_journal.py`) — records every mutating tool call for
  `history` / `rollback`; in memory by default, persisted atomically to
  `action_journal.json` with `FLMCP_JOURNAL_PERSIST=1` or `FLMCP_JOURNAL_PATH`.

`flmcp doctor` reports the state of these (process loopback availability, the
`[audio]` extra, the Patch Mine index and journal persistence) as informational lines.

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

`mix_session.py` stores named mixer checkpoints in the user's cache, configurable
with `FLMCP_CHECKPOINT_DIR`. Capture batches track reads and pages plugin parameters.
Organizer checkpoints also capture the affected channel names and insert assignments.
Restore checks each saved channel's name at its original index and verifies the
result by reading the mixer and channel assignments again. `fl_render.py` launches the FL
executable on a saved project and publishes audio from a fresh staging directory
after process exit. The loudness tools analyze audio files in bounded blocks.
