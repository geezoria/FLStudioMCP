# fLMCP — FL Studio MCP server

<!-- mcp-name: io.github.geezoria/flmcp -->

[![CI](https://github.com/geezoria/FLStudioMCP/actions/workflows/ci.yml/badge.svg)](https://github.com/geezoria/FLStudioMCP/actions/workflows/ci.yml)
[![PyPI](https://img.shields.io/pypi/v/flmcp-studio.svg)](https://pypi.org/project/flmcp-studio/)
[![Python](https://img.shields.io/pypi/pyversions/flmcp-studio.svg)](https://pypi.org/project/flmcp-studio/)
[![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)
[![Glama](https://glama.ai/mcp/servers/geezoria/FLStudioMCP/badges/score.svg)](https://glama.ai/mcp/servers/geezoria/FLStudioMCP)

**Let Claude, Cursor, VS Code Copilot, Codex — any [MCP](https://modelcontextprotocol.io)
client — drive FL Studio 2024 / 2025 / 2026.** Transport, patterns, the channel
rack and step sequencer, mixer (including loading effects by name), plugin
parameters, native piano-roll note editing, offline inspection of saved `.flp` files,
playlist, arrangements, automation, undo, rendering — plus high-level music
generators, voice-to-MIDI humming and audio-file analysis.

![An AI client programs a 140 BPM trap beat with hi-hat rolls, writes an A-minor synth line into the piano roll, loads Fruity Reeverb 2, sets track EQ and Master Limiter in real units, runs live mix diagnosis, and renders a BS.1770 loudness report in FL Studio 2026](https://raw.githubusercontent.com/geezoria/FLStudioMCP/main/docs/demo.gif)

<sub>Recorded live on FL Studio 2026 (v26.1.7) with the tool calls shown below the
window — trap groove + hi-hat rolls, hands-free piano roll, stock FX/EQ/Limiter in
real units, live peak metering, and CLI render + BS.1770 loudness analysis; nothing
was clicked by hand.</sub>

- **15 focused tools by default (`compact` mode, ~7k tokens — 94%+ smaller schema footprint)**
  covering all **292 capabilities** across 11 domain routers (including dedicated `fl_flp`
  for offline `.flp` compiling/preview/transactions/sync) + 4 discovery tools, with zero-round-trip
  `args` schemas in `fl_search_tools`, canonical parameter aliasing + self-healing
  validation errors, MCP tool annotations, native `ImageContent`/`AudioContent`/`ResourceLink`
  media attachments, `ctx.report_progress`, `ctx.elicit`, non-blocking background jobs,
  and dynamic `fl_enable_toolsets` (or `FLMCP_TOOLSETS=all` for all 292 individual typed
  tools). Also ships **10 resources** (7 live `fl://*` views + `fl://profile` +
  `fl://telemetry` + **Session Console 4.0** `ui://flmcp/session-console`) and **15 guided
  prompts** with argument completions.
- **Works in FL Studio 2025 and 2026's sandboxed Python.** No sockets or threads
  inside FL — a file transport with an optional MIDI wake-up (see
  [Architecture](#architecture)).
- **One-command setup:** `uvx flmcp-studio install` copies the FL scripts, wires the
  MIDI port and registers the server with your AI apps. `flmcp doctor` tells
  you exactly what is wrong when something is.
- **Mix diagnosis & Producer Ears 2.0:** `mixer_diagnose` plays the song, holds every track's peak
  and lists clipping, headroom, routing, solo and bypass problems with exact fix calls;
  `mixer_fit_eq2_master` solves 7-band Fruity Parametric EQ 2 curves + Fruity Limiter true-peak
  ceilings, and `mixer_analyze_sections` profiles Intro/Drop loudness contrast.
- **Patch Mine & Git-for-Beats `.flp` Transactions:** harvest real binary `.fst` / `.flp` synth
  states and full Mixer FX chains (`plugin_patch_mine_index`, `plugin_patch_mine_search`), graft
  them with native `ev 234` Automation Clips in batched copy-on-write transactions
  (`project_tx_begin` → `queue` → `preview` → `commit`), diff and roll back archived versions
  under `.flmcp/versions/` (`project_versions`, `project_version_diff`, `project_version_rollback`),
  and track project roles/decisions in persistent `<Song>.flmcp.json` memory.
- **Toolsets, FLBench & Agent Evals:** `compact` stays at 15 tools (flat presets `core`, `lean`,
  `mix`, `all` 292), **FLBench** (`fl_run_benchmark` / `scripts/run_flbench.py`) passes
  **100/100** tasks across 20 categories without FL Studio running, and
  `scripts/eval_agent_trajectories.py` verifies **30/30** end-to-end producer trajectories.
- **Optional extension, off by default:** make whole drum & bass tracks with your AI. Hum a melody,
  beatbox a rhythm or bring a song, tune the track part by part on a shared page, and open it as
  an editable FL project. See [Drum & bass and the Jam](#extension-drum--bass-and-the-jam).

> fLMCP is an independent community project, not affiliated with or endorsed by
> Image-Line.

## Quickstart

Requirements: **Windows 10/11** (macOS works for most tools, see
[platform support](#platform-support)), **FL Studio 2024 or newer** (any
edition with MIDI scripting), and [**uv**](https://docs.astral.sh/uv/) *or*
Python 3.10+.

fLMCP is verified on **FL Studio 2026.2**. Both the live bridge and binary `.flp`
grafting support up to **25 dynamic FX slots per mixer track** (slots 0–24;
pre-26.2 projects remain strictly 10-slot compatible).

> **Using an older version? Update to FL Studio 2026.2 or later immediately.**
> [Image-Line’s security advisory](https://support.image-line.com/action/knowledgebase?ans=1020)
> describes a bitmap parser flaw that can allow arbitrary code execution when you
> open a malicious project. To inspect saved projects offline, `project_inspect_flp`,
> `project_audit_flp` and `project_diff_flp` parse `.flp` files in pure Python
> without launching FL Studio or running plugin parsers.

**1. Install** — close FL Studio first, then:

```powershell
uvx flmcp-studio install
```

This:

1. copies `device_FLStudioMCP.py` into
   `Documents\Image-Line\FL Studio\Settings\Hardware\fLMCP Bridge\` and
   `ComposeWithLLM.pyscript` into `...\Settings\Piano roll scripts\`
   (it reads FL's own *user data folder* setting, so relocated folders work);
2. creates a [loopMIDI](https://www.tobias-erichsen.de/software/loopmidi.html)
   port named `fLMCP` if loopMIDI is installed (recommended, and required on
   FL 2026: it gives the controller script a MIDI input to live on and wakes it
   for every command);
3. on Windows, **with FL closed**, assigns the *fLMCP Bridge* controller to that
   MIDI input in FL's settings and enables it, so there is nothing to click;
4. registers the `flmcp` server with **Claude Desktop, Claude Code, Cursor,
   VS Code and Codex CLI** where it finds them (existing configs are backed up to
   `*.flmcp.bak`). Select one with `--client codex` or skip registration with `--no-clients`.

On Windows, `flmcp install --install-loopmidi` can install loopMIDI through winget.
On macOS, **with FL Studio closed**, `flmcp install` automatically backs up and updates
`~/Library/Preferences/Image-Line/reg.xml` to assign **fLMCP Bridge** to the MIDI input
(`fLMCP` or your IAC bus). The server creates a virtual CoreMIDI source while it is running
if no matching destination exists; for a persistent port you can optionally enable an
**IAC Driver** bus in Audio MIDI Setup. Set `FLMCP_MIDI_PORT` to select an existing
destination by name or `virtual` to always publish **fLMCP**.

**2. Start FL Studio.** The bridge loads with FL; `uvx flmcp-studio doctor` should say
*All good*.

If FL was running during the install (FL rewrites its MIDI settings on exit, so
the installer leaves them alone then), either close FL and re-run the install,
or enable the bridge by hand once: `Options → MIDI Settings → Input` → select
the **fLMCP** row (or any MIDI input) → *Controller type* = **fLMCP Bridge** →
make sure the row is enabled.

Piano-roll writing needs no setup on Windows: the server runs the
**ComposeWithLLM** script from the piano roll's *Tools* menu itself, without
taking over the mouse, the keyboard or the window focus. On macOS, open the
piano roll and run *Tools → Scripts → ComposeWithLLM* once. Keep FL frontmost
and allow Accessibility for the calling app so it can repeat the script with
`Cmd+Opt+Y`. If auto-triggering fails, the tool reports how to run it manually.

`piano_roll_import_midi` reads Standard MIDI Files (format 0 or 1) and maps notes
into the target pattern's bars. Filter by MIDI track or channel, shift and trim the
import, or append to the target Piano Roll. `piano_roll_export_midi` saves one Piano Roll
as a format 0 `.mid` or `.midi` file with the score's PPQ, tempo, and meter. MIDI channels
map to and from FL note colors. Export skips muted notes by default and warns when
MIDI note-off pairing changes overlapping note durations. Both tools accept a target
channel and pattern and use the standard Python library for MIDI file I/O.

On FL builds that expose the native APIs, `channel_reroll_loop_starter` rerolls
loops, steps, or samples, `playlist_select_tool` switches editing tools, and
`piano_roll_set_timeline_selection` selects a bar range in the Piano Roll.

**3. Restart your AI app and say *"ping FL Studio"*.** If it can't connect:

```powershell
uvx flmcp-studio doctor
```

### Claude Desktop: one-click bundle

Each [release](https://github.com/geezoria/FLStudioMCP/releases) ships two
one-click bundles (install only one):

- **`flmcp-<version>.mcpb`** — **core** package: transport, mixer, plugins,
  piano roll, generators, offline `.flp` tools, transactions, Patch Mine and
  project memory (fast startup).
- **`flmcp-audio-<version>.mcpb`** — **full audio** companion bundle: adds the
  optional `[audio]` extra (loudness metering, live listening, reference
  matching, EQ2 master fitting, stem separation, drum transcription and
  one-shot synthesis; first launch downloads those packages).

Double-click your chosen bundle (or drag it onto *Settings → Extensions* in
Claude Desktop) to add the server without editing any config. Claude Desktop
runs it with uv and lets you configure tool groups, timeout, session history
persistence, FL Studio's user data folder (`FLMCP_USER_DATA_DIR`), and allowed
workspace directories (`FLMCP_ALLOWED_DIRS`) in the extension's settings. You
still need the FL side once: close FL Studio, run
`uvx flmcp-studio install --no-clients`, and start FL again. To build the
bundles yourself: `npx @anthropic-ai/mcpb pack mcpb` and
`npx @anthropic-ai/mcpb pack mcpb-audio`.

Prefer a local Python install instead of the bundle? Run `pip install
"flmcp-studio[audio]"`, then `flmcp install` (it registers that Python, extras
included), or point the client at `"command": "uvx", "args": ["--from",
"flmcp-studio[audio]", "flmcp"]`. `flmcp doctor` reports which `[audio]`
modules are missing.

### Other clients / manual config

`uvx flmcp-studio config` prints ready-to-paste snippets for every client. The
canonical entry is:

```json
{
  "mcpServers": {
    "flmcp": { "command": "uvx", "args": ["flmcp-studio"] }
  }
}
```

| Client | Where |
| --- | --- |
| Claude Desktop | `%APPDATA%\Claude\claude_desktop_config.json` → `mcpServers` |
| Claude Code | `claude mcp add --scope user flmcp -- uvx flmcp-studio` |
| Cursor | `~/.cursor/mcp.json` → `mcpServers` |
| VS Code | `%APPDATA%\Code\User\mcp.json` → `servers` (with `"type": "stdio"`) |
| Codex CLI | `~/.codex/config.toml` → `[mcp_servers.flmcp]` `command = "uvx"`, `args = ["flmcp-studio"]` |

Without uv: `pip install flmcp-studio`, then use `"command": "python", "args": ["-m", "fl_studio_mcp"]`
(`flmcp install --command python` writes that for you).

## What you can ask for

> *"Make a new pattern called Verse, put a boom-bap groove on channels 0–2, a
> C-minor octave bassline on channel 3 and an i–VII–VI–V progression on
> channel 4, then play it."*

> *"Give me an overview of the project and tell me which mixer tracks are
> clipping-prone or unrouted."*

> *"Put Fruity Limiter and a reverb on the vocal track, set the reverb to 30 %
> wet and tell me if the master clips while the drop plays."*

> *"I'll hum a riff for 8 seconds — snap it to C minor, quantize to 1/16 at
> 120 BPM and write it into the open piano roll."*

> *"Analyse `C:\samples\break.wav`, detect key and tempo, and flip it into a
> 174 BPM drum & bass loop with the track's own melody on top."*

The 15 built-in **prompts** (with `@mcp.completion()` argument suggestions: *Make a Beat*,
*Write a Chord Progression*, *Hum to Melody*, *Flip Audio to Drum & Bass*, *Review a Mix*,
*Project Overview*, *Version-Safe Arrangement Edit*, *Master to a Reference*,
*Vocal Production*, *Build Drum Kit*, *Arrange from Reference*, *First-Run Setup*,
*Match Reference Mix*, *Export Release Pack*, and *Create FL Script*)
appear in clients that support MCP prompts (e.g. the `/` menu in Claude).

## Tools

| Group | Tools | Highlights |
| --- | :-: | --- |
| `meta` | 21 | ping/health with live capability discovery, `fl_setup` (`check`/`fix`/`install_bridge`/`update_bridge`/`self_test` w/ active ASIO audio loopback), reconnect, bridge info, API introspection, raw action, **batch**, toolsets, **zero-round-trip `fl_search_tools` with arg schemas**, **persistent session history & scoped rollback**, **background jobs & takes management**, **Session Console 4.0 w/ Live Mixer, Reference Match & Setup Health**, **FLBench offline engine self-test & benchmark (100 tasks, 20 categories)** |
| `transport` | 17 | play / stop / record, position, tempo, time signature, metronome, count-in, loop record, overdub, **Step Edit mode + MIDI note passthrough** |
| `patterns` | 16 | create, rename, clone, clear, color, set length, move selected patterns, double pattern data, find by name |
| `channels` | 27 | **load instruments & `.fst` presets into the open project (Windows)**, channel rack, step fills and per-step velocity, pitch, pan, shift and repeats, routing, timed note audition, Loop Starter reroll |
| `mixer` | 53 | volume / pan / mute / solo / arm, faders in dB, sends, **EQ in Hz/dB**, **load effects & `.fst` presets**, FX slots (up to 25 on FL 2026.2+), peak meters, **live loopback listening, closed-loop multi-track convergence (`converge_mix`), 7-band reference matching (`match_reference`, `auto_match_reference`) & auto-unmasking (`auto_unmask`)**, **7-band Parametric EQ 2 + Limiter fitter (`fit_eq2_master`)**, **section dynamics & contrast (`analyze_sections`)**, **mix diagnosis & auto-fix**, scoped checkpoints + delete/prune, gain staging, **19 musical FX intents**, **11 stock FX chains**, **sidechain & parallel send macros**, bulk & auto-organize |
| `plugins` | 24 | FPC pad map, search installed plugins & **user/factory `.fst` presets**, **Patch Mine (`.fst`/`.flp` binary state index & search)**, **universal semantic synth/FX control mapping**, **closed-loop audio-guided sound design (`design_to_target`) & 12 sound-design intents with live audition**, **patch snapshot/mutate/morph**, parameters get / set / search, **set parameters in real units** ("-6 dB", "2.5 kHz"), presets, editor windows |
| `piano_roll` | 20 | add or filter-edit notes, native slide and portamento, chords, quantize, transpose, humanize, timeline selection, **pure-Python `.mid` and native FL `.fsc` score import/export**, **FL 2026 VFX & Piano Roll Script Studio (`fl_script_list`/`generate`/`install`)** |
| `playlist` | 11 | tracks, markers, editing tool selection |
| `arrangement` | 5 | select playlist sections, jump to markers |
| `automation` | 5 | record tempo, channel, mixer and plugin automation |
| `project` | 36 | snapshot, save, undo / redo, **unsaved-changes & `OnProjectLoad` status**, CLI render, **instant headless `.flp` audio preview & sanity audit (`project_flp_preview`)**, **1-call Release / Beat-Lease Delivery Pack (`export_delivery_pack`: Master WAV + Stems ZIP + Type-1 MIDI Pack + BS.1770 Certificate)**, offline `.flp` **inspection (incl. binary notes), asset audit, diff, arrangement patching, full `.flp` song/patch-graft compiler (`flp_build`), native `ev 234` Automation Clips**, **batched Git-for-Beats `.flp` transactions & version history/diff/rollback (`tx_*`, `versions`)**, **persistent per-project memory (`memory_get`/`update`) & Live/Disk sync** |
| `ui` | 11 | show / hide / focus windows, plugin picker (FL 2026), **Browser navigate/preview/select**, **global snap mode**, hints |
| `generators` | 16 | scales, chords, progressions, arpeggios, basslines, melodies, drum styles, **musical context analyzer (key/chords/gaps/groove)**, **project-aware companion co-composer (kick-locked 808 w/ slides, countermelody, voice-led pads, drum fills)**, **micro-timing groove transfer** |
| `voice` | 6 | record + transcribe humming (mono or polyphonic), GUI |
| `audio` | 24 | **live loopback audio capture** (**Windows FL-only WASAPI process loopback** / endpoint loopback / **macOS 14.2+ zero-driver CoreAudio Process Tap** / input device), **4-stem separation (BS-Roformer / Demucs MPS/CUDA/CPU + built-in DSP) & multi-stem `audio_remix_to_flp`**, **offline one-shot synthesizer (`synthesize_oneshot`)**, **drum, bass/808 slide, chord/melody transcription & groove extraction (`transcribe_drums`, `transcribe_bass`, `transcribe_chords`, `extract_groove`)**, **Crate Digger 2.0 40-D acoustic & optional CLAP sample search**, analyse tempo / key / onsets / melody, slice, DnB flip, loudness and reference comparison |

Full reference: [`docs/TOOLS.md`](docs/TOOLS.md).

**Resources** (read without a tool call): `fl://status`, `fl://project`,
`fl://transport`, `fl://channels`, `fl://mixer`, `fl://patterns`,
`fl://playlist`, `fl://profile` (Producer Style DNA), `fl://telemetry`, plus
the **MCP App** interactive view `ui://flmcp/session-console` (10 resources total).

**Index conventions** (the server also tells the model this): channel indices
are global and 0-based, pattern numbers are 1-based, mixer track 0 is Master.

### Toolsets

By default fLMCP starts in **`compact`** mode (11 domain router tools including `fl_flp` + 4 discovery tools =
**15 tools, ~7k tokens — 94.0% smaller** covering all 292 actions) so every MCP client stays fast and well
within tool/context limits. Choose flat groups or presets at startup with environment variables:

| Variable | Example | Effect |
| --- | --- | --- |
| `FLMCP_TOOLSETS` | `compact` · `all` · `lean` · `core` · `mix` · `transport,mixer,piano_roll` | Presets: `compact` (**default**, 15 tools, ~7k tokens), `core`, `lean`, `mix`, `all` (292 flat typed tools). Add the `dnb` extension to any of them (`compact,dnb`), or `unsupported` for legacy placeholders. |
| `FLMCP_DISABLE_TOOLS` | `fl_call_raw,project_render` | Remove individual tools or routers. |
| `FLMCP_ALLOWED_DIRS` | `D:\Projects;D:\Samples` | Optional filesystem workspace allowlist enforced by `path_guard` across file tools (`FLMCP_ALLOW_SETUP_WRITE=0` blocks setup disk/registry writes). |
| `FLMCP_STATE_DIR` | `~/.flmcp/state` | Durable state directory for pending transactions, takes, job history and action journal (`FLMCP_PERSIST_STATE=0` disables disk persistence). |
| `FLMCP_JOURNAL_PERSIST` | `1` / `0` | Persisted by default under `~/.flmcp/state/action_journal.json`; set to `0` to keep the action rollback journal in memory (`FLMCP_JOURNAL_PATH` sets a custom file). |
| `FLMCP_PATCH_MINE_DB` | `D:\fLMCP\patch_mine.sqlite3` | Where the Patch Mine preset index lives (default: `patch_mine.sqlite3` in the bridge folder). |
| `FLMCP_USER_DATA_DIR` | `D:\Image-Line` | FL's user data folder, when it isn't found automatically (registry, OneDrive Documents). |
| `FLMCP_BRIDGE_DIR` | | The bridge folder, when it isn't under the user data folder. |

`fl_ping`, `fl_list_toolsets`, `fl_search_tools` and `fl_enable_toolsets` are always available; `fl_list_toolsets` shows
what is enabled, and `fl_enable_toolsets` activates or removes groups dynamically (`tools/list_changed`).

```json
"flmcp": { "command": "uvx", "args": ["flmcp-studio"], "env": { "FLMCP_TOOLSETS": "all" } }
```

### Extension: drum & bass and the Jam

An extension is a group of tools that stays off until you ask for it. It adds nothing to the
default 15 tools, and none of its code runs before you turn it on. There is one so far, `dnb`:
it makes whole drum & bass tracks as editable FL projects, from your ideas, your voice or a song.

| Turn it on | How |
| --- | --- |
| For good | `uvx --from "flmcp-studio[audio]" flmcp install --with dnb`, then restart the AI app |
| For one session | *"enable the dnb extension"* (`fl_enable_toolsets(enable=["dnb"])`; the audio packages must be installed) |
| By hand | `"FLMCP_TOOLSETS": "compact,dnb"` in the client's `env` |

**The Jam** is where you and your AI work on a track together, part by part. *"Let's jam on
Low Harbour"* opens a page in your browser, or start it yourself with `flmcp jam`
(`uvx --from "flmcp-studio[audio]" flmcp jam`):

- Loop any section, turn layers up, down or off, and compare versions. Every change can be undone.
- Hum a melody, a bass line or growls into the microphone, or beatbox a rhythm, with or without a
  click. The page shows the notes it heard, plays them, and lets you correct them before they become part
  of the track.
- Drop a song on the page. It finds the tempo, bars, key, chords and tune, offers the parts that carry
  the song, and writes the track from the one you pick. If it counted wrong, one click on *half time*,
  *double time*, *3/4* or the right key fixes it.
- Let the track sing. Record your own voice, or take the voice out of a song with one click: it is
  pinned to the beat, the track takes its key, and it becomes a hook, a shout and chops.
- Look for a sound by ear. *Find the sound* plays variations of a growl, a drum or a pad, and you say
  which one is closer until it is right. *More like this* and *Three other takes* do the same for a whole part.
  The Jam remembers what you pick and leans that way in the next track. You can read and
  edit that memory, or switch it off.
- Hold the track against a finished one. You hear the same moment of both in turns, equally loud, with
  a list of what differs and a button that applies it.
- Leave a note on a part, such as *"the bass is too busy here"*, then tell your AI to look at the
  jam. It changes the track, or puts two or three versions on the page for you to choose from by ear.

The page and the AI work on the same files, and the page is served only on your own computer.
When it sounds right, *"build it"* writes the FL project, and *"release it"* makes the files to send
out: a loud master for clubs, a quieter one for streaming, an MP3, an instrumental and stems, all
measured before you get them.

You can also skip the page and ask in plain words:

| You say | What runs |
| --- | --- |
| "Make a dark roller" | `dnb_build(idea={"style": "roller", "seed": 3})` |
| "Let me hear it first" | `dnb_preview(idea={...})` mixes and measures it, FL can stay open; then `dnb_build(spec_path=...)` |
| "Make a track from this hummed melody" | `dnb_listen("hum.wav")`, then `dnb_idea(style="roller", theme=...)` |
| "Flip this song" | `dnb_listen("song.mp3", kind="song")`, then the same |
| "Make the second drop start in half time" | `dnb_idea(..., second="half time")`, or `dnb_jam_change` with the same argument |
| "Let the bass say *yo* and *wai*" | `dnb_build(idea={..., "words": ["yo", "wai"]})` |
| "Second drop without growl on the first bar, growl 2 dB down" | `dnb_build(spec_path=..., changes={...})` renders only what changed |
| "Study this tune" | `dnb_analyze(path="tune.wav")`, then `dnb_build(spec_path=...)` |
| "How close am I?" | `dnb_preview(spec_path=...)` or, with FL closed, `dnb_build(..., render=True)`; then `dnb_compare(spec_path=...)` |
| "Make it ready to send out" | `dnb_release("Low Harbour")` |

`dnb_idea(guide=True)` returns the whole format behind a track. Tracks land in
`FL Studio/Projects/fLMCP DnB/<title>/` with the project, the spec and the rendered
sounds. The tools need the `[audio]` extra and use no third-party plugins. The engine
makes every sound of an idea except the vocal shots, which come from the library FL Studio
installs; `sounds="synth"` leaves them out.

Expect a few wrong notes from humming, and more from a finished song; taking its voice out first
helps a lot. The first song you bring downloads two small open models (8 MB for beats, 12 MB for
chords). Taking a voice out of a song needs a separator, which is about 3 GB with its model: the page offers
to install it and never does so unasked. If you publish a track with somebody else's song or voice in it, you need
their permission. The preview measures balance, loudness,
punch and how much silence a drop leaves between its hits; whether a tune is good is for your ears.
Releasing a track built on someone else's song needs the rights to it.

## How it compares

There are several FL Studio MCP servers, and each takes a different approach.
This table is based on each project's README as of November 2026. Corrections
are welcome.

| | **fLMCP** | [karl-andres](https://github.com/karl-andres/fl-studio-mcp) | [rosasynthesiz](https://github.com/rosasynthesiz/flstudio-mcp) | [Rtur2003](https://github.com/Rtur2003/FL-MCP) |
| --- | --- | --- | --- | --- |
| Tools | 15 compact tools by default (~7k tokens) covering 292 actions in 15 groups (`all` 292) + zero-round-trip search schemas + dynamic loading + Session Console 4.0 | 61 | 90 | 14 multi-action tools (about 4k tokens) |
| Install | `uvx flmcp-studio install` from PyPI, the MCP Registry, a one-click `.mcpb` for Claude Desktop | from source | from git (the PyPI package is the older v1) | from source, `fl-mcp onboard` |
| Windows MIDI ports | one loopMIDI port, used only to wake the bridge; commands travel as files | loopMIDI | two loopMIDI ports | one loopMIDI port |
| Piano-roll notes | filtered edits, slide and portamento in project bars. Windows Tools menu and macOS repeat-script shortcut | hotkey, after one manual run | run `MCP_Apply` by hand once per session | opt-in desktop macro, or by hand |
| Load effects | by name, through FL's own API (`ui.launchAudioEditor`) | not possible, per its README | suggests; you load them | through UI automation |
| Patterns, playlist, arrangements | create, move or double patterns, step repeats, track/marker navigation, saved clip positions | notes and steps only (no pattern tools) | list, select, rename, length | as part of song generation |
| Mix analysis | `mixer_diagnose`, `mixer_auto_fix`, section peak watching, EQ in Hz/dB, 19 FX intents, 11 stock FX chains, gain staging, live loopback `mixer_listen` / `mixer_compare_masking`, closed-loop `mixer_auto_match_reference` & `mixer_auto_unmask`, 7-band Parametric EQ 2 + Limiter fitter, section contrast, BS.1770 loudness & reference diff | — | Mix Doctor, gain staging, reference match, processing intents | `fl_mix doctor` / `fix`, BS.1770 loudness, real units |
| Automation | ✅ live recording (tempo, channel, mixer, plugin) + offline native `ev 234` Automation Clip compiler | — | — | — |
| Undo / rollback | FL's undo history + scoped mix checkpoints + persistent per-action rollback journal (`allow_global_undo` guard) + Git-for-Beats `.flp` version store (`.flmcp/versions/`, diff & rollback) | — | every change reversible, with a rollback log | undo |
| Voice and audio | hum into the mic → MIDI, file analysis, BS.1770 LUFS / True Peak / stereo, 4-stem separation (Demucs MPS/CUDA/CPU + built-in DSP), playable `audio_remix_to_flp` (transcribed drums + 24-bit synthesized 808/Kick/Snare/Hat), `audio_synthesize_oneshot`, `audio_transcribe_drums`, semantic sample indexer/similarity search, slicing, DnB flip | — | melody, chords and drums to MIDI from audio files | transcription, loudness, spectrum |
| Project files and rendering | offline `.flp` inspection (incl. binary notes), asset audit, diff, copy-on-write Playlist arrangement (`project_flp_arrange`), full standalone `.flp` compiler with **Patch Mine `.fst`/`.flp` synth & mixer chain grafting** (`project_flp_build`), batched `.flp` transactions (`project_tx_*`), native `.fsc` score I/O, persistent project memory, CLI render | — | — | writes `.flp` projects, renders from the command line |
| FL versions | 2024, 2025, 2026 (checked live on 26.2) | 20.7+ | 2025+ (tested on 26.1) | 2024+ (checked live on 2025) |
| Tests & benchmark | 3,000+ offline tests + Node.js Session Console tests + **FLBench 100/100** across 20 categories + **30/30** agent trajectory evals + real `FL64.exe`/`OsxFL` behavioral E2E smoke suite; CI on Windows, macOS and Linux (Python 3.10–3.13) | — | test suite and CI | `fl-mcp selftest`, a fake FL |

For example, `project_inspect_flp(path)` reads a saved arrangement while FL is
closed. Clip positions and lengths are in project ticks. In an open project,
`piano_roll_edit_notes` can change only the hi-hats in a bar range, and
`channel_set_step_param` can set repeats on an individual step.

Where others go further:

- [giang17](https://github.com/giang17/fl-studio-mcp) runs on Linux under Wine.

### Mixer workflows

- `mixer_list_intents` lists 19 calibrated FX intents (including `de_ess`, `saturate_warm`,
  `stereo_widen`, and `mono_bass`). `mixer_apply_intent` previews
  stock plugin settings in real units and can use a track-output peak estimate to set
  dynamics thresholds. The mixer meter can include level changes from downstream
  effects and fader gain. Apply the preview with a scoped mixer checkpoint for fast rollback.
- Mix Doctor v3 (`mixer_diagnose`) checks EQ, effect order, and ungrouped stems alongside
  level and routing issues; `mixer_auto_fix` previews and applies safe fixes in one checkpointed batch.
- `mixer_listen` and `audio_capture_live` measure live BS.1770 LUFS, True Peak, LRA, tonal balance,
  and reference diffs **without closing FL Studio** (Windows WASAPI loopback with zero extra deps,
  native macOS 14.2+ CoreAudio Process Tap isolating FL Studio with zero virtual drivers, or a
  virtual/hardware loopback input such as BlackHole). `mixer_compare_masking` solos two tracks
  sequentially to detect real per-band spectral clashes (20 Hz–16 kHz); `mixer_auto_match_reference`
  and `mixer_auto_unmask` close the loop iteratively under automatic rollback checkpoints.
- `plugin_search_presets` searches user and factory `.fst` presets; `mixer_load_effect(plugin=..., preset=...)`
  loads named effect presets directly. `mixer_setup_sidechain` and `mixer_setup_send` wire silent
  sidechain ducking and parallel wet return buses in one checkpointed call.
- `project_flp_arrange`, `project_flp_build`, `project_audit_flp`, and `project_diff_flp` compile
  standalone `.flp` songs, arrange Playlist clips and markers copy-on-write, audit missing sample/plugin
  paths, and diff `.flp` versions offline.
- `mixer_bulk` selects tracks by name pattern or index list and can recolor matching
  tracks. `mixer_organize` previews track grouping, renaming, coloring, and optional
  stem buses before applying.

## Optional extras

Voice-to-MIDI and audio analysis need heavier libraries (numpy, librosa,
sounddevice…). The core server never imports them; the tools return an install
hint until they are present.

```powershell
pip install "flmcp-studio[audio,gui]"
flmcp install   # registers this Python, so the clients get the extras too
```

With uv, point the client config at
`"command": "uvx", "args": ["--from", "flmcp-studio[audio,gui]", "flmcp"]`: `uvx flmcp-studio
install` registers plain `uvx flmcp-studio`, without the extras.

**Polyphonic transcription** (`polyphonic=True`: chords, strums, full mixes via
Spotify Basic Pitch on the ONNX runtime):

```powershell
pip install "flmcp-studio[polyphonic]"
pip install basic-pitch --no-deps   # its metadata pins a TensorFlow that has no 3.12 build
```

MP3 decoding needs `ffmpeg` on `PATH`.

## Architecture

```
 AI app ──stdio──► flmcp server ──writes──► mcp_command.json ─┐
   ▲                   │                                       │  FL Studio
   │                   └─(optional) MIDI CC wake via loopMIDI / IAC ─┤  device_FLStudioMCP.py
   │                                                           │  OnIdle / OnMidiMsg
   └──────────── result ◄── mcp_response.json ◄── calls the FL API
                            mcp_heartbeat.json (≈1 s, liveness + versions)

 Piano roll:  server stages fLMCP_request.json → Tools menu → ComposeWithLLM.pyscript
              edits notes through flpianoroll → writes fLMCP_state.json
```

- **Why files?** FL Studio 2025+ runs controller scripts in a sandboxed
  interpreter: no sockets, no threads, unreliable `os` file operations — but
  `open()` works. The bridge reads a command file when FL calls it back and
  writes the response. Commands carry a protocol version and unique id,
  stale commands from an earlier session are ignored, and calls are serialized
  with a cross-process lock.
- **Why MIDI wake?** A CC 119 message on channel 16 sent to the `fLMCP`
  loopMIDI port, CoreMIDI virtual source, or macOS IAC bus triggers `OnMidiMsg` immediately, so round-trips stay in the
  tens of milliseconds (median ≈ 40 ms measured on FL 2026). FL 2026 does not
  call the script's `OnIdle` at all in our tests, so there **the wake port is
  required**, not just faster.
- **Why a piano-roll script?** `flpianoroll` (the only API that adds/removes
  notes) exists only inside piano-roll scripts, so the server stages a request
  and triggers the script with FL's script hotkey.

Details: [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md) · what FL's API can't do:
[`docs/LIMITATIONS.md`](docs/LIMITATIONS.md) · FL 2026 API changes:
[`docs/FL_API_2026.md`](docs/FL_API_2026.md).

## Platform support

| | Windows | macOS |
| --- | :-: | :-: |
| Controller bridge (transport, mixer, channels, plugins…) | ✅ | ✅ (auto-detects FL `.app` & `reg.xml`; `FLMCP_BRIDGE_DIR` overrides) |
| MIDI wake (required on FL 2026) | ✅ loopMIDI | ✅ CoreMIDI virtual source or an enabled IAC bus |
| `flmcp install` client registration | ✅ | ✅ |
| Automatic controller assignment | ✅ (Windows Registry) | ✅ (`~/Library/Preferences/Image-Line/reg.xml`, backed up) |
| Live audio loopback (`mixer_listen`, `auto_match_reference`, `auto_unmask`) | ✅ WASAPI **FL-only process loopback** (Win10 2004+/11) + endpoint loopback (zero drivers) | ✅ CoreAudio Process Tap on macOS 14.2+ (zero BlackHole, isolates FL Studio) or BlackHole |
| Piano-roll writing & modal record prompt | ✅ Win32 Tools menu & auto-dismiss | ✅ Accessibility (`AXIsProcessTrusted`) menu / `Cmd+Opt+Y` + modal record prompt dismissal |
| Offline `.flp` compiler, CLI render, sample indexer, 4-stem separation & voice/audio | ✅ | ✅ (Apple Silicon MPS / Demucs + built-in DSP) |

Windows controls were verified live on FL 26.2. macOS Apple Silicon (arm64) was verified natively across the full test suite, CoreAudio Process Tap compilation, FL 2026 `.app` factory sample/preset discovery, offline `.flp` compilation, `OsxFL` CLI rendering, and 4-stem remixing.

## Troubleshooting

Run `flmcp doctor` first — it checks the installed scripts (and whether they
are outdated), the MIDI port and controller assignment, whether FL is running,
the bridge heartbeat, a live ping and version mismatches. `flmcp doctor --fix` repairs missing or outdated scripts and sets up the Windows wake port. Close FL for automatic controller assignment. Add `--install-loopmidi` to request a winget installation.

| Symptom | Fix |
| --- | --- |
| `bridge offline` / no heartbeat | FL isn't running or the controller isn't enabled. Close FL and re-run `uvx flmcp-studio install`, or set it by hand: *Options → MIDI Settings → Input*, Controller type **fLMCP Bridge**. Check *View → Script output* for `[fLMCP]` lines. |
| Calls time out or run twice | Doctor warns about several FL instances: they share the bridge folder and race for commands. Close all but one. |
| `not run, because FL is showing a dialog` | A modal dialog (save prompt, plugin error, "Confirm") blocks edits. Answer or close it, then retry. |
| `not run, because FL was busy` | FL was still loading a project or a plugin. Retry in a moment. |
| Doctor says the script is outdated | `uvx flmcp-studio install`, then restart FL (or *MIDI Settings → Update scripts*). |
| Commands are slow (~0.5–1 s) | Install loopMIDI and re-run `flmcp install` so the MIDI wake port exists. |
| Piano-roll edits don't apply | Pass `channel` so the tool opens that piano roll, and close any FL dialog. The result's `note` says why the script didn't run. As a last resort run *Tools → Scripts → ComposeWithLLM* in the piano roll yourself. |
| `playlist_place_pattern` returns an error | FL's API doesn't expose clip placement — see [`docs/LIMITATIONS.md`](docs/LIMITATIONS.md). |
| `voice_*` / `audio_*` say a module is missing | Install the `[audio]` extra. |
| Upgrading from 0.3 (`fl-studio-mcp`) | `uvx flmcp-studio install` replaces the old `fl-studio-mcp` client entries and the old TCP bridge script. |

## Development

```bash
git clone https://github.com/geezoria/FLStudioMCP.git && cd FLStudioMCP
python -m venv .venv && .venv/Scripts/activate      # source .venv/bin/activate on macOS
pip install -e ".[dev]"
pytest && ruff check .
python -m fl_studio_mcp install --command python    # copy your working-tree bridge into FL
```

The test suite runs offline: the bridge transport is faked and the FL-side
script is imported against the official FL API stubs. See
[`CONTRIBUTING.md`](CONTRIBUTING.md) and [`AGENTS.md`](AGENTS.md).

## Credits

Earlier community projects that showed the way:
[karl-andres/fl-studio-mcp](https://github.com/karl-andres/fl-studio-mcp),
[ohhalim/flstudio-mcp](https://github.com/ohhalim/flstudio-mcp),
[veenastudio/flstudio-mcp](https://github.com/veenastudio/flstudio-mcp).
Contributors are listed in [`CHANGELOG.md`](CHANGELOG.md).

MIT licensed — see [`LICENSE`](LICENSE).
