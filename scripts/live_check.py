"""Live check: drive fLMCP's tools against a running FL Studio, through the real MCP server.

    python scripts/live_check.py            # read-only tools only
    python scripts/live_check.py --write    # also edits, each one restored afterwards
    python scripts/live_check.py --v11      # non-destructive v1.0 & v1.1 tool + resource checks
    python scripts/live_check.py --audio    # live audio capture + capture_provenance check

Run it on a scratch project. With --write it changes channel 0, mixer
insert 1 and the last two inserts, playlist track 1, the tempo and the swing, then puts
them back. It also adds an empty "fLMCP check" pattern, writes notes into it
through the piano roll of --channel (default: the first plugin channel, else
0), and soft-deletes it again. FL can't delete patterns, so the empty pattern
slot stays.

Exit status: 0 when every check passed, 1 on a failure, 2 when FL isn't reachable.
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import logging
import math
import os
import struct
import sys
import tempfile
import time
import wave
from typing import Any
from unittest.mock import patch

from anyio import run
from mcp.client import Client

from fl_studio_mcp.server import build_app

SKIP_PREFIXES = ("voice_", "audio_", "song_", "dnb_")  # need a microphone or audio files
SKIP_READS = {
    "piano_roll_read",  # needs a channel; checked in piano_roll()
    "mixer_peak_watch",  # plays for 8 s by default; checked with 1 s in reads()
    "mixer_vocal_balance",  # needs a vocal track + live loopback capture
    "mixer_critique_mix",  # live audio capture + critique; checked in audio_checks()
    "mixer_diagnose",  # listens for 8 s by default; checked with listen_seconds=1 in v11_checks()
    "fl_script_generate",  # generates script code/files; not a bare read-only probe
    "plugin_semantic_map",  # needs a channel, track+slot, or plugin_name; checked in plugins()
    "project_sync_status",  # needs a saved .flp on disk; checked in v11_checks()
    "project_versions",  # needs a saved .flp on disk; scratch projects are unsaved
    "fl_run_benchmark",  # offline 75-task suite; checked in v11_checks()
    "gen_analyze_musical_context",  # needs an open Piano Roll or explicit notes; checked offline in main()
    "fl_search_tools",  # checked explicitly with query in reads()
}
NOT_SUPPORTED = ("not exposed", "not available", "not supported", "requires fl studio",
                 "fl studio 2026", "unsupported")


class Check:
    def __init__(self, client: Client) -> None:
        self.client = client
        self.results: list[tuple[str, str, str]] = []

    async def call(self, tool: str, /, **args: Any) -> dict[str, Any]:
        """Call a tool; returns its result dict, or {"_error": text} when it raised."""
        res = await self.client.call_tool(tool, args)
        text = res.content[0].text if res.content else ""
        if res.is_error:
            return {"_error": text}
        data = res.structured_content
        if not isinstance(data, dict):
            try:
                data = json.loads(text)
            except ValueError:
                return {"_text": text}
        return data.get("result", data) if isinstance(data, dict) else {"_value": data}

    def record(self, name: str, ok: bool, detail: str = "", status: str | None = None) -> None:
        status = status or ("PASS" if ok else "FAIL")
        self.results.append((status, name, detail))
        print(f"{status:4}  {name:34} {detail}"[:160], flush=True)

    async def expect(self, tool: str, check=None, /, label: str | None = None, **args: Any) -> dict:
        """Call `tool`; it passes unless it raised, returned ok=false or failed `check`."""
        data = await self.call(tool, **args)
        label = label or tool
        if "_error" in data:
            self.record(label, False, data["_error"].splitlines()[0])
        elif isinstance(data, dict) and data.get("ok") is False:
            reason = str(data.get("error") or data.get("note") or data)
            unsupported = any(s in reason.lower() for s in NOT_SUPPORTED)
            self.record(label, False, reason, "N/A" if unsupported else None)
        elif check is not None and not check(data):
            self.record(label, False, "unexpected result: " + json.dumps(data)[:120])
        else:
            self.record(label, True)
        return data


def _notes(data: dict) -> list[tuple[int, float]]:
    state = data.get("state") or {}
    return sorted((n["midi"], round(n["time_bars"], 2)) for n in state.get("notes", []))


async def reads(c: Check) -> dict[str, dict]:
    tools = (await c.client.list_tools()).tools
    seen: dict[str, dict] = {}
    for tool in tools:
        hints = tool.annotations
        required = (tool.input_schema or {}).get("required") or []
        skipped = tool.name.startswith(SKIP_PREFIXES) or tool.name in SKIP_READS
        if not (hints and hints.read_only_hint) or required or skipped:
            continue
        seen[tool.name] = await c.expect(tool.name)
    for name, args in [
        ("fl_search_tools", {"query": "volume", "limit": 5}),
        ("audio_list_loopback_devices", {}),
        ("channel_info", {"index": 0}), ("channel_get_step_sequence", {"index": 0}),
        ("channel_get_grid_bit", {"index": 0, "position": 0}),
        ("mixer_peak_watch", {"seconds": 1}),
        ("mixer_track_info", {"track": 1}), ("mixer_get_eq", {"track": 1}),
        ("mixer_fx_slots", {"track": 0}), ("plugin_list_mixer_track", {"track": 0}),
        ("playlist_track_info", {"track": 1}), ("pattern_find_by_name", {"name": "Pattern 1"}),
    ]:
        seen[name] = await c.expect(name, **args)
    if sys.platform == "darwin":
        from fl_studio_mcp.fl_windows import macos_accessibility_trusted
        from fl_studio_mcp.mac_audio_tap import coreaudio_tap_available
        c.record("macOS Accessibility trusted", macos_accessibility_trusted(),
                 "" if macos_accessibility_trusted() else "grant in System Settings > Accessibility",
                 None if macos_accessibility_trusted() else "N/A")
        c.record("macOS CoreAudio Process Tap", coreaudio_tap_available(),
                 "" if coreaudio_tap_available() else "requires macOS 14.2+ and clang",
                 None if coreaudio_tap_available() else "N/A")
    return seen


# Read-only calls to v1.0 bridge handlers. Older FL builds answer a structured
# ok=False "not available" (recorded as N/A); an older bridge raises "unknown action".
V1_BRIDGE_READS: tuple[tuple[str, dict[str, Any], Any], ...] = (
    ("mixer.fxSlots", {"track": 1}, lambda d: isinstance(d.get("slot_count"), int)
     and isinstance(d.get("slots"), list) and 10 <= d["slot_count"] == len(d["slots"]) <= 25),
    ("project.loadStatus", {}, lambda d: "last_project_load" in d),
    ("project.changedFlag", {}, lambda d: d.get("flag") in (0, 1, 2) and isinstance(d.get("changed"), bool)),
    ("ui.snapMode", {}, lambda d: "mode" in d and "previous" not in d),
    ("ui.browserNavigate", {"direction": 0}, lambda d: d.get("direction") == 0 and "item" not in d),
    ("transport.stepEdit", {}, lambda d: d.get("changed") is False and "passthrough_notes" in d),
)


async def v1_bridge_reads(c: Check) -> None:
    """Read-only checks of the v1.0 bridge handlers through fl_call_raw (no state changes)."""
    for action, params, check in V1_BRIDGE_READS:
        label = f"bridge {action}"
        data = await c.call("fl_call_raw", action=action, params=params)
        if "_error" in data and "unknown action" in data["_error"].lower():
            c.record(label, False, "bridge predates this handler: run `flmcp install` and restart FL", "N/A")
            continue
        if "_error" in data:
            c.record(label, False, data["_error"].splitlines()[0])
        elif data.get("ok") is False:
            reason = str(data.get("error") or data.get("hint") or data)
            unsupported = any(s in reason.lower() for s in NOT_SUPPORTED)
            c.record(label, False, reason, "N/A" if unsupported else None)
        elif not check(data):
            c.record(label, False, "unexpected result: " + json.dumps(data)[:120])
        else:
            c.record(label, True)


async def mixing_roundtrip(c: Check) -> None:
    """Exercise section cleanup and real checkpoint rollback in the scratch project."""
    original = await c.call("fl_call_raw", action="arrangement.selectionStatus")
    await c.expect("mixer_peak_watch", lambda d: d["samples"] > 0, seconds=1, start_bar=1, end_bar=2)
    after = await c.call("fl_call_raw", action="arrangement.selectionStatus")
    # FL reports (start=0, end=-1) on a fresh project before any selection and (-1, -1) after
    # selectionClear(); both represent an inactive selection, so compare bounds only when active.
    sel_restored = (
        "_error" not in after
        and after.get("active") == original.get("active")
        and (
            not original.get("active")
            or (
                after.get("start_tick") == original.get("start_tick")
                and after.get("end_tick") == original.get("end_tick")
            )
        )
    )
    c.record("playlist selection restored", sel_restored, "" if sel_restored else f"before={original} after={after}")

    with tempfile.TemporaryDirectory(prefix="flmcp-live-") as folder, patch.dict(
            os.environ, FLMCP_CHECKPOINT_DIR=folder):
        saved = await c.expect("mix_checkpoint_save", name="scratch", notes="live check")
        if saved.get("name") != "scratch":
            return
        before = await c.call("mixer_track_info", track=1)
        try:
            await c.expect("mixer_set_pan", track=1, pan=.25 if before["pan"] < .1 else 0)
            await c.expect("mix_checkpoint_diff", lambda d: any(
                x["track"] == 1 and x["field"] == "pan" for x in d["changes"]), name="scratch")
            await c.expect("mix_checkpoint_restore", lambda d: bool(d["changes"]), name="scratch", dry_run=True)
        finally:
            await c.expect("mix_checkpoint_restore", lambda d: not d.get("remaining"), name="scratch")


async def restored(c: Check, tool: str, change: dict, restore: dict, verify=None) -> None:
    """Apply `change`, check it with `verify` (an async read returning bool), then restore."""
    data = await c.call(tool, **change)
    ok = "_error" not in data and data.get("ok") is not False
    back: dict[str, Any] = {}
    try:
        if ok and verify is not None:
            ok = bool(await verify())
    finally:
        back = await c.call(tool, **restore)
    ok = ok and "_error" not in back and back.get("ok") is not False
    c.record(tool, ok, "" if ok else json.dumps(data)[:120])


async def writes(c: Check, seen: dict[str, dict]) -> None:
    ch = seen["channel_info"]
    mx = seen["mixer_track_info"]
    top = seen["mixer_count"]["count"] - 2  # last insert; the count includes Master and "Current"
    pl = seen["playlist_track_info"]
    bpm = seen["transport_status"].get("bpm", 130.0)
    swing = (seen.get("channel_get_swing") or {}).get("swing")

    async def channel(field):
        return (await c.call("channel_info", index=0)).get(field)

    async def mixer(field):
        return (await c.call("mixer_track_info", track=1)).get(field)

    await restored(c, "transport_set_tempo", {"bpm": 128.5}, {"bpm": bpm},
                   lambda: _eq(c.call("transport_status"), "bpm", 128.5))
    await restored(c, "transport_set_position", {"position": 2, "unit": "bars"},
                   {"position": 0, "unit": "bars"})
    await restored(c, "channel_set_volume", {"index": 0, "volume": 0.5},
                   {"index": 0, "volume": ch["volume"]}, lambda: _near(channel("volume"), 0.5))
    await restored(c, "channel_set_pan", {"index": 0, "pan": 0.3}, {"index": 0, "pan": ch["pan"]},
                   lambda: _near(channel("pan"), 0.3))
    await restored(c, "channel_set_pitch", {"index": 0, "semitones": 2},
                   {"index": 0, "semitones": ch["pitch_semitones"]})
    await restored(c, "channel_set_name", {"index": 0, "name": "fLMCP check"},
                   {"index": 0, "name": ch["name"]}, lambda: _same(channel("name"), "fLMCP check"))
    await restored(c, "channel_set_color", {"index": 0, "color": "#FF8800"},
                   {"index": 0, "color": ch["color"]}, lambda: _color_near(channel("color"), "#FF8800"))
    await restored(c, "channel_mute", {"index": 0, "muted": not ch["is_muted"]},
                   {"index": 0, "muted": ch["is_muted"]}, lambda: _same(channel("is_muted"), not ch["is_muted"]))
    await restored(c, "channel_solo", {"index": 0, "solo": not ch["is_solo"]},
                   {"index": 0, "solo": ch["is_solo"]})
    mutes = [x["is_muted"] for x in seen["channel_all"]["channels"]]
    now = [x["is_muted"] for x in (await c.call("channel_all"))["channels"]]
    c.record("channel_solo (mutes restored)", now == mutes, f"before {mutes}, after {now}")
    await restored(c, "channel_route_to_mixer", {"index": 0, "mixer_track": top},
                   {"index": 0, "mixer_track": ch["fx_track"]}, lambda: _same(channel("fx_track"), top))
    out_of_range = await c.call("channel_route_to_mixer", index=0, mixer_track=top + 1)
    c.record("mixer track range check", "_error" in out_of_range, json.dumps(out_of_range)[:100])
    if swing is not None:
        await restored(c, "channel_set_swing", {"amount": 0.4}, {"amount": swing})
    steps = seen["channel_get_step_sequence"].get("steps")
    if steps is not None:
        await restored(c, "channel_set_step_sequence", {"index": 0, "steps": [1, 0] * 8},
                       {"index": 0, "steps": steps})

    # mixer_set_volume runs next and puts the fader back exactly.
    await restored(c, "mixer_set_volume_db", {"track": 1, "db": -6.0}, {"track": 1, "db": 0.0},
                   lambda: _near(mixer("volume_db"), -6.0, 0.05))
    await restored(c, "mixer_set_volume", {"track": 1, "volume": 0.6},
                   {"track": 1, "volume": mx["volume"]}, lambda: _near(mixer("volume"), 0.6))
    await restored(c, "mixer_set_pan", {"track": 1, "pan": -0.4}, {"track": 1, "pan": mx["pan"]})
    await restored(c, "mixer_set_name", {"track": 1, "name": "fLMCP check"}, {"track": 1, "name": mx["name"]})
    await restored(c, "mixer_set_color", {"track": 1, "color": "#3366FF"}, {"track": 1, "color": mx["color"]},
                   lambda: _same(mixer("color"), "#3366FF"))
    await restored(c, "mixer_mute", {"track": 1, "muted": not mx["is_muted"]}, {"track": 1, "muted": mx["is_muted"]},
                   lambda: _same(mixer("is_muted"), not mx["is_muted"]))
    await restored(c, "mixer_solo", {"track": 1, "solo": not mx["is_solo"]}, {"track": 1, "solo": mx["is_solo"]})
    await restored(c, "mixer_arm", {"track": 1, "armed": not mx["is_armed"]}, {"track": 1, "armed": mx["is_armed"]})
    await restored(c, "mixer_set_stereo_separation", {"track": 1, "separation": 0.5},
                   {"track": 1, "separation": mx["stereo_separation"]})
    await restored(c, "mixer_route", {"src_track": top - 1, "dst_track": top, "enabled": True},
                   {"src_track": top - 1, "dst_track": top, "enabled": False})
    await restored(c, "mixer_set_send_level", {"src_track": top - 1, "dst_track": top, "level": 0.5},
                   {"src_track": top - 1, "dst_track": top, "level": 0.0})
    # mixer.setSendLevel enables the route in FL; disconnect it again so no dangling 0% route remains.
    await c.call("mixer_route", src_track=top - 1, dst_track=top, enabled=False)
    band = (seen["mixer_get_eq"].get("bands") or [None])[0]
    if band:
        await restored(c, "mixer_set_eq_band", {"track": 1, "band": 0, "gain": 0.7, "frequency": 0.2},
                       {"track": 1, "band": 0, "gain": band["gain"], "frequency": band["frequency"]})

    await restored(c, "playlist_set_track_name", {"track": 1, "name": "fLMCP check"},
                   {"track": 1, "name": pl["name"]})
    await restored(c, "playlist_set_track_color", {"track": 1, "color": "#22AA44"},
                   {"track": 1, "color": pl["color"]})
    await restored(c, "playlist_mute_track", {"track": 1, "muted": not pl["is_muted"]},
                   {"track": 1, "muted": pl["is_muted"]})
    await restored(c, "playlist_solo_track", {"track": 1, "solo": not pl["is_solo"]},
                   {"track": 1, "solo": pl["is_solo"]})

    rec = seen.get("transport_recording_options", {}).get("options") or {}
    if rec.get("metronome") is not None:
        await restored(c, "transport_set_recording_options", {"metronome": not rec["metronome"]},
                       {"metronome": rec["metronome"]})
    slots = await c.call("mixer_fx_slots", track=1)
    if slots.get("slots_enabled") is not None:
        await restored(c, "mixer_set_slots_enabled", {"track": 1, "enabled": not slots["slots_enabled"]},
                       {"track": 1, "enabled": slots["slots_enabled"]})
    used = next((s for s in slots.get("slots", []) if s.get("enabled") is not None), None)
    if used is not None:
        await restored(c, "mixer_set_slot", {"track": 1, "slot": used["slot"], "enabled": not used["enabled"]},
                       {"track": 1, "slot": used["slot"], "enabled": used["enabled"]})

    if band:
        try:
            await c.expect("mixer_set_eq_band", lambda d: abs(d["bands"][0]["freq_hz"] - 880) < 1
                           and abs(d["bands"][0]["gain_db"] + 2.5) < .01
                           and abs(d["bands"][0]["bandwidth"] - .62) < .01,
                           track=1, band=0, gain_db=-2.5, freq_hz=880, bandwidth=.62)
        finally:
            await c.expect("mixer_set_eq_band", track=1, band=0, gain=band["gain"],
                           frequency=band["frequency"], bandwidth=band["bandwidth"])
    await c.expect("channel_trigger_note", lambda d: d.get("note_off_sent"),
                   index=0, note=60, velocity=30, duration_ms=80)
    for ch in seen["channel_all"]["channels"]:
        if ch.get("type") == 2:
            pads = await c.call("plugin_fpc_pads", index=ch["index"])
            if pads.get("count"):
                c.record("plugin_fpc_pads", len(pads["pads"]) == pads["count"])
                break
    await c.expect("project_save_undo", name="fLMCP live check")
    await c.expect("project_undo")
    await c.expect("project_redo")
    await instrument(c)
    await c.expect("ui_hint", message="fLMCP live check")
    await c.expect("ui_show_window", name="mixer")
    await plugins(c, seen)


async def instrument(c: Check) -> None:
    if sys.platform != "win32":
        c.record("channel_load_instrument", True, "skipped: Windows only", "N/A")
        return
    before = (await c.call("channel_all")).get("channels", [])
    loaded = await c.expect("channel_load_instrument", lambda d: d.get("index") == len(before)
                            and d.get("name") == "fLMCP check" and not d.get("warnings"),
                            plugin="3x Osc", name="fLMCP check")
    if loaded.get("ok") is not True:
        return
    for _ in range(loaded["undo_steps"]):
        await c.expect("project_undo", lambda d: d.get("history_moved") is True, label="project_undo (instrument)")
    after = (await c.call("channel_all")).get("channels", [])
    c.record("channel_load_instrument (removed again)",
             [ch.get("name") for ch in after] == [ch.get("name") for ch in before])


async def plugins(c: Check, seen: dict[str, dict]) -> None:
    plugin = next((x for x in seen["channel_all"].get("channels", []) if x.get("type") == 2), None)
    if plugin is None:
        c.record("plugin_*", True, "skipped: no plugin channel in this project", "N/A")
        return
    idx = plugin["index"]
    await c.expect("plugin_name", index=idx)
    params = await c.expect("plugin_params", index=idx, limit=5)
    await c.expect("plugin_find_param", index=idx, name_contains="a")
    with tempfile.TemporaryDirectory(prefix="flmcp-pmap-") as pmap_dir, patch.dict(
        os.environ, FLMCP_PLUGIN_MAP_CACHE=os.path.join(pmap_dir, "maps.json")
    ):
        await c.expect("plugin_map_controls", lambda d: "controls" in d, index=idx)
    await c.expect("plugin_semantic_map", lambda d: d.get("ok") is True and isinstance(d.get("controls"), dict), channel=idx)
    await c.expect(
        "plugin_shape_sound",
        lambda d: d.get("ok") is True and d.get("dry_run") is True,
        label="plugin_shape_sound(dry_run)",
        channel=idx,
        macro="brighter",
        dry_run=True,
    )
    await c.expect("plugin_preset_count", index=idx)
    first = (params.get("params") or [None])[0]
    if first:
        await restored(c, "plugin_set_param", {"index": idx, "param": first["idx"], "value": 0.25},
                       {"index": idx, "param": first["idx"], "value": first["value"]})


async def piano_roll(c: Check, channel: int) -> bool:
    before = await c.call("pattern_current")
    created = await c.expect("pattern_create", name="fLMCP check")
    pattern = created.get("index")
    if not pattern:
        return True
    await c.expect("pattern_set_color", index=pattern, color="#AA33CC")
    await c.expect("pattern_set_length", index=pattern, bars=2)
    pr = {"channel": channel, "pattern": pattern}
    original = await c.expect("piano_roll_add_notes", lambda d: _notes(d) == [(60, 0.0), (64, 0.27)],
                              notes=[{"midi": 60, "time_bars": 0, "duration_bars": 0.25},
                                     {"midi": 64, "time_bars": 0.27, "duration_bars": 0.25}],
                              clear_first=True, **pr)
    state = original.get("state") or {}
    if state and (await c.call("channel_count"))["count"] > 1:
        other = {"channel": 1 if channel == 0 else 0, "pattern": pattern}  # an open piano roll must follow
        for again in ("", ", again"):  # asking for the channel it already shows must not move it
            await c.expect("piano_roll_read", lambda d: _notes(d) == [],
                           label=f"piano_roll_read (another channel{again})", **other)
        for again in ("", ", again"):
            await c.expect("piano_roll_read", lambda d: _notes(d) == _notes(original),
                           label=f"piano_roll_read (and back{again})", **pr)
    if not state:
        # Clear any queued scratch request so non-Piano-Roll checks below aren't blocked.
        from fl_studio_mcp import file_bridge

        file_bridge.clear_request_queue()
        c.record("piano_roll (remaining script checks)", False, "skipped after trigger failure", "N/A")
    else:
        bar = state["ppq"] * state["quarters_per_bar"]
        await c.expect("piano_roll_set_timeline_selection",
                       lambda d: (d["start_tick"], d["end_tick"]) == (round(bar / 4), round(bar * 3 / 4)),
                       start_bars=.25, end_bars=.75, **pr)
        await c.expect("piano_roll_set_timeline_selection", start_bars=0, end_bars=0,
                       label="piano_roll collapse selection", **pr)
        with tempfile.TemporaryDirectory(prefix="flmcp-midi-") as folder:
            path = os.path.join(folder, "scratch.mid")
            await c.expect("piano_roll_export_midi",
                           lambda d: d["note_count"] == 2 and d["bytes_written"] == os.path.getsize(path),
                           output_path=path, **pr)
            if os.path.isfile(path):
                await c.expect("piano_roll_import_midi", lambda d: _notes(d) == _notes(original),
                               path=path, clear_first=True, **pr)
        await c.expect("piano_roll_edit_notes", lambda d: [n["midi"] for n in d["state"]["notes"] if n["slide"]] == [64],
                       updates={"slide": True, "release": .75}, filters={"midi": 64}, **pr)
        await c.expect("piano_roll_quantize", lambda d: (64, 0.25) in _notes(d), grid_bars=0.25, **pr)
        await c.expect("piano_roll_add_chord", lambda d: len(_notes(d)) == 5,
                       midi_notes=[48, 52, 55], time_bars=1, duration_bars=1, **pr)
        await c.expect("piano_roll_add_arpeggio", lambda d: len(_notes(d)) == 8,
                       midi_notes=[72, 76, 79], time_bars=1.5, step_bars=0.125, **pr)
        await c.expect("piano_roll_transpose", lambda d: _notes(d)[0][0] == 50, semitones=2, **pr)
        await c.expect("piano_roll_duplicate", lambda d: len(_notes(d)) == 11,
                       source_time_bars=1, length_bars=0.5, dest_time_bars=3, **pr)
        await c.expect("piano_roll_delete_notes", lambda d: len(_notes(d)) == 10,
                       notes=[{"midi": 50, "time_bars": 3}], **pr)
        await c.expect("piano_roll_humanize", lambda d: len(_notes(d)) == 10,
                       timing_jitter_bars=0.005, velocity_jitter=0.1, **pr)
        await c.expect("piano_roll_read", lambda d: len(_notes(d)) == 10, **pr)
        await c.expect("gen_emit_chord_progression", lambda d: len(_notes(d)) > 0,
                       channel=channel, pattern=pattern, clear_first=True)
        await c.expect("piano_roll_clear", lambda d: _notes(d) == [], **pr)
    await c.expect("channel_set_step_sequence", index=channel, steps=[1, 0, 0, 0] * 4, pattern=pattern)
    await c.expect("pattern_select", index=pattern)
    await c.expect("channel_fill_steps", lambda d: d["steps"][:8] == [1, 0, 0, 0] * 2,
                   index=channel, interval=4)
    await c.expect("channel_set_step_param", index=channel, step=0, param="repeat", value=7)
    await c.expect("channel_get_step_params", lambda d: d["params"]["repeat"] == 7, index=channel, step=0)
    await c.expect("pattern_duplicate_data", index=pattern)
    clear_res = await c.call("pattern_clear", index=pattern)
    if clear_res.get("pending_confirmation"):
        c.record("pattern_clear", False, "FL showed Confirm dialog (pending_confirmation)", "N/A")
        return False
    c.record("pattern_clear", bool(clear_res.get("ok") and "_error" not in clear_res), json.dumps(clear_res)[:100])
    steps = (await c.call("channel_get_step_sequence", index=channel, pattern=pattern)).get("steps") or []
    c.record("pattern_clear (steps gone)", not any(steps[:16]))
    clone = await c.expect("pattern_clone", index=pattern, new_name="fLMCP check copy")
    if clone.get("new_index") == pattern + 1:
        await c.expect("pattern_move", lambda d: d["index"] == pattern, direction=-1)
        await c.expect("pattern_move", lambda d: d["index"] == pattern + 1, direction=1)
    for index in (clone.get("new_index"), pattern):
        if index:  # FL can't delete patterns; the tool clears the name and says so
            gone = await c.call("pattern_delete", index=index)
            c.record("pattern_delete", gone.get("soft_deleted") == index, json.dumps(gone)[:100])
    if before.get("index"):
        await c.expect("pattern_select", index=before["index"])
    return True


async def _eq(coro, field, value) -> bool:
    return (await coro).get(field) == value


async def _near(coro, value, tol=0.02) -> bool:
    got = await coro
    return isinstance(got, (int, float)) and abs(got - value) <= tol


async def _color_near(coro, value: str, tol: int = 0x20) -> bool:
    got = await coro  # FL may adjust channel colors slightly (#FF8800 reads back as #FF8814)
    if not isinstance(got, str):
        return False
    a, b = int(got.lstrip("#"), 16), int(value.lstrip("#"), 16)
    return all(abs((a >> s & 0xFF) - (b >> s & 0xFF)) <= tol for s in (0, 8, 16))


async def _same(coro, value) -> bool:
    got = await coro
    return (got.upper() == value.upper()) if isinstance(got, str) and isinstance(value, str) else got == value


def _has_audio_extra() -> bool:
    return all(importlib.util.find_spec(pkg) is not None for pkg in ("numpy", "scipy", "soundfile"))


def _write_preview_wav(path: str, *, seconds: float = 0.6, sample_rate: int = 44100) -> str:
    """Write a short deterministic 16-bit stereo sine WAV using only the stdlib."""
    frames = max(1, int(round(seconds * sample_rate)))
    buf = bytearray()
    step = 2.0 * math.pi * 440.0 / float(sample_rate)
    for i in range(frames):
        pcm = int(round(12000.0 * math.sin(step * i)))
        buf.extend(struct.pack("<hh", pcm, pcm))
    with wave.open(path, "wb") as wf:
        wf.setnchannels(2)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(bytes(buf))
    return path


async def _expect_resource(c: Check, uri: str, check, /, label: str | None = None) -> None:
    """Read an MCP resource URI and verify its text/MIME payload."""
    name = label or f"resource {uri}"
    try:
        res = await c.client.read_resource(uri)
    except Exception as exc:  # noqa: BLE001
        c.record(name, False, f"{type(exc).__name__}: {exc}")
        return
    contents = getattr(res, "contents", None) or []
    if not contents:
        c.record(name, False, "empty resource response")
        return
    first = contents[0]
    text = getattr(first, "text", None) or ""
    mime = getattr(first, "mime_type", None) or getattr(first, "mimeType", None) or ""
    try:
        ok = bool(check(text, mime))
    except Exception as exc:  # noqa: BLE001
        c.record(name, False, f"validator raised {type(exc).__name__}: {exc}")
        return
    c.record(name, ok, "" if ok else f"unexpected resource content (mime={mime!r}, len={len(text)})")


def _valid_json_dict(text: str, required_keys: tuple[str, ...] = ()) -> bool:
    try:
        data = json.loads(text)
    except ValueError:
        return False
    return isinstance(data, dict) and all(k in data for k in required_keys)


async def v11_checks(c: Check) -> None:
    """Non-destructive live checks of v1.0 & v1.1 tools and MCP resources."""
    setup = await c.call("fl_setup", action="check")
    if "_error" in setup:
        c.record("v11 fl_setup(check)", False, setup["_error"].splitlines()[0])
    elif isinstance(setup.get("checks"), dict) and isinstance(setup.get("issues"), list):
        c.record(
            "v11 fl_setup(check)",
            True,
            f"{len(setup['checks'])} checks, {len(setup['issues'])} issues",
        )
    else:
        c.record("v11 fl_setup(check)", False, "unexpected result: " + json.dumps(setup)[:120])

    await c.expect(
        "fl_setup",
        lambda d: d.get("ok") is True and isinstance(d.get("steps"), list) and len(d["steps"]) == 7,
        label="v11 fl_setup(self_test)",
        action="self_test",
    )
    await c.expect(
        "fl_job_list",
        lambda d: d.get("ok") is True and isinstance(d.get("jobs"), list),
        label="v11 fl_job_list",
    )
    await c.expect(
        "fl_take_list",
        lambda d: d.get("ok") is True and isinstance(d.get("takes"), list),
        label="v11 fl_take_list",
    )
    await c.expect(
        "project_style_dna",
        lambda d: d.get("ok") is True and isinstance(d.get("profile"), dict),
        label="v11 project_style_dna(profile_get)",
        action="profile_get",
    )
    await c.expect(
        "project_memory_get",
        lambda d: d.get("ok") is True and isinstance(d.get("memory"), dict),
        label="v11 project_memory_get",
        auto_populate=False,
    )
    await c.expect(
        "mixer_diagnose",
        lambda d: isinstance(d.get("findings"), list),
        label="v11 mixer_diagnose",
        listen_seconds=1,
    )

    # Preview-only / dry-run checks for mixing & mastering chains.
    bal = await c.call("mixer_balance", dry_run=True, seconds=0.5, strict_fl_only=False)
    na_reasons = (
        *NOT_SUPPORTED,
        "missing optional audio",
        "no active mixer tracks with recognized",
        "no audible role measurements",
        "silent",
        "loopback",
        "asio",
        "[audio]",
    )
    if "_error" in bal:
        raw_err = str(bal["_error"])
        first_line = raw_err.splitlines()[0] if raw_err else ""
        c.record(
            "v11 mixer_balance(dry_run)",
            False,
            first_line,
            "N/A" if any(s in raw_err.lower() for s in na_reasons) else None,
        )
    elif bal.get("ok") is False:
        reason = str(bal.get("error") or bal.get("hint") or bal)
        low = reason.lower()
        c.record("v11 mixer_balance(dry_run)", False, reason, "N/A" if any(s in low for s in na_reasons) else None)
    elif bal.get("dry_run") is True and bal.get("applied") is False:
        c.record("v11 mixer_balance(dry_run)", True)
    else:
        c.record("v11 mixer_balance(dry_run)", False, "unexpected result: " + json.dumps(bal)[:120])

    await c.expect(
        "mixer_vocal_chain",
        lambda d: d.get("ok") is True and d.get("dry_run") is True and d.get("applied") is False
        and isinstance(d.get("chain"), list),
        label="v11 mixer_vocal_chain(dry_run)",
        track=1,
        dry_run=True,
    )

    with tempfile.TemporaryDirectory(prefix="flmcp-v11-") as td:
        wav_path = _write_preview_wav(os.path.join(td, "master_preview.wav"))
        eq2 = await c.call("mixer_fit_eq2_master", audio_path=wav_path, target="streaming_pop", apply=False)
        if "_error" in eq2:
            c.record("v11 mixer_fit_eq2_master(preview)", False, eq2["_error"].splitlines()[0])
        elif eq2.get("ok") is False:
            reason = str(eq2.get("error") or eq2)
            missing_audio = "audio" in reason.lower() or any(s in reason.lower() for s in NOT_SUPPORTED)
            c.record("v11 mixer_fit_eq2_master(preview)", False, reason, "N/A" if missing_audio else None)
        elif isinstance(eq2.get("eq"), dict) and isinstance(eq2.get("limiter"), dict):
            c.record("v11 mixer_fit_eq2_master(preview)", True)
        else:
            c.record("v11 mixer_fit_eq2_master(preview)", False, "unexpected result: " + json.dumps(eq2)[:120])

        if not _has_audio_extra():
            c.record(
                "v11 audio_build_kit(commit=False)",
                False,
                'skipped: [audio] extra not installed (pip install "flmcp-studio[audio]")',
                "N/A",
            )
        else:
            await c.expect(
                "audio_build_kit",
                lambda d: d.get("ok") is True and d.get("style") == "trap" and isinstance(d.get("slots"), list),
                label="v11 audio_build_kit(commit=False)",
                style="trap",
                prefer_local_samples=False,
                output_dir=os.path.join(td, "kit"),
                preview_wav=True,
                commit=False,
            )

    await c.expect(
        "fl_history",
        lambda d: isinstance(d.get("entries"), list) and isinstance(d.get("total_recorded"), int),
        label="v11 fl_history",
    )
    await c.expect(
        "fl_run_benchmark",
        lambda d: d.get("ok") is True and d.get("total", 0) > 0 and d.get("passed") == d.get("total"),
        label="v11 fl_run_benchmark(discovery)",
        categories=["discovery"],
    )

    await _expect_resource(
        c,
        "ui://flmcp/session-console",
        lambda text, mime: "<html" in text.lower() and mime.startswith("text/html"),
        label="v11 resource session-console",
    )
    await _expect_resource(
        c,
        "fl://profile",
        lambda text, _mime: _valid_json_dict(text),
        label="v11 resource fl://profile",
    )
    await _expect_resource(
        c,
        "fl://telemetry",
        lambda text, _mime: _valid_json_dict(text, ("jobs", "active_job_count")),
        label="v11 resource fl://telemetry",
    )


async def audio_checks(c: Check) -> None:
    """Exercise live audio loopback discovery and mixer_listen with capture_provenance validation."""
    await c.expect(
        "audio_list_loopback_devices",
        lambda d: d.get("ok") is True and "platform" in d,
        label="audio loopback devices",
    )
    if not _has_audio_extra():
        c.record(
            "audio mixer_listen",
            False,
            'skipped: [audio] extra not installed (pip install "flmcp-studio[audio]")',
            "N/A",
        )
        return

    res = await c.call("mixer_listen", seconds=1.0, include_media=False)
    if "_error" in res:
        c.record("audio mixer_listen", False, res["_error"].splitlines()[0])
        return
    if res.get("ok") is False:
        reason = str(res.get("error") or res.get("hint") or res)
        unsupported = any(s in reason.lower() for s in (*NOT_SUPPORTED, "missing optional audio", "[audio]"))
        c.record("audio mixer_listen", False, reason, "N/A" if unsupported else None)
        return

    loudness_ok = isinstance(res.get("loudness"), dict) and "sample_rate" in res["loudness"]
    c.record("audio mixer_listen", loudness_ok, "" if loudness_ok else "missing loudness report")

    prov = res.get("capture_provenance")
    if not isinstance(prov, dict):
        prov = (res.get("capture") or {}).get("capture_provenance")
    sig = prov.get("signal_quality") if isinstance(prov, dict) else None
    prov_ok = (
        isinstance(prov, dict)
        and isinstance(prov.get("backend"), str)
        and bool(prov["backend"])
        and isinstance(prov.get("isolated_to_fl"), bool)
        and isinstance(prov.get("fallback_used"), bool)
        and isinstance(sig, dict)
        and "silence_ratio" in sig
        and isinstance(sig.get("usable"), bool)
    )
    detail = (
        f"backend={prov.get('backend')} isolated={prov.get('isolated_to_fl')} "
        f"fallback={prov.get('fallback_used')} usable={sig.get('usable') if isinstance(sig, dict) else None}"
        if isinstance(prov, dict)
        else "capture_provenance missing"
    )
    c.record("audio capture_provenance", prov_ok, detail)

    crit = await c.call("mixer_critique_mix", duration_sec=1.5)
    if "_error" in crit:
        c.record("audio mixer_critique_mix", False, crit["_error"].splitlines()[0])
    elif crit.get("ok") is False:
        reason = str(crit.get("error") or crit.get("hint") or crit)
        unsupported = any(s in reason.lower() for s in (*NOT_SUPPORTED, "missing optional audio", "[audio]"))
        c.record("audio mixer_critique_mix", False, reason, "N/A" if unsupported else None)
    else:
        crit_ok = isinstance(crit.get("overall_score"), (int, float)) and isinstance(crit.get("issues"), list)
        c.record(
            "audio mixer_critique_mix",
            crit_ok,
            f"score={crit.get('overall_score')} silent={crit.get('silent')} issues={len(crit.get('issues') or [])}",
        )


async def main(args: argparse.Namespace) -> int:
    os.environ["FLMCP_TOOLSETS"] = "all"
    os.environ.pop("FLMCP_DISABLE_TOOLS", None)
    mac_bridge = None
    if sys.platform == "darwin":
        from fl_studio_mcp.bridge_client import get_client as _get_bridge
        from fl_studio_mcp.midi_wake import CoreMidiVirtualSource

        mac_bridge = _get_bridge()
        mac_bridge.prepare_wake()
        if isinstance(mac_bridge._wake_sender, CoreMidiVirtualSource):
            # FL Studio 26.2+ auto-attaches to a newly published virtual CoreMIDI source in ~0.3-0.6 s.
            time.sleep(0.8)
    try:
        async with Client(build_app(), mode="legacy") as client:
            c = Check(client)
            ping = await c.call("fl_ping")
            if sys.platform == "darwin" and ("_error" in ping or not ping.get("midi_bridge", {}).get("online")):
                time.sleep(0.8)
                ping = await c.call("fl_ping")
            if "_error" in ping or not ping.get("midi_bridge", {}).get("online"):
                print("FL Studio isn't reachable:", ping.get("_error") or ping)
                print("Start FL with the fLMCP Bridge enabled; `python -m fl_studio_mcp doctor` explains why.")
                return 2
            started = time.monotonic()
            await c.expect("fl_ping", lambda d: d["midi_bridge"]["online"] and
                           "notes" not in (d["piano_roll"]["last_state"] or {}), include_notes=False)
            if args.flp:
                await c.expect("project_inspect_flp", lambda d: d["ppq"] > 0 and not d["warnings"], path=args.flp)
                await c.expect(
                    "project_sync_status",
                    lambda d: d.get("ok") is True and d.get("state") in ("in_sync", "live_ahead", "disk_ahead", "diverged", "untracked"),
                    project_path=args.flp,
                )
            seen = await reads(c)
            await v1_bridge_reads(c)
            await c.expect("fl_batch", lambda d: len(d["results"]) == 2 and all(r["ok"] for r in d["results"]),
                           actions=[{"action": "transport.status"}, {"action": "project.metadata"}])
            await c.expect("mixer_apply_chain", lambda d: bool(d["plan"]), track=1, chain="vocal_clean")
            await c.expect("mixer_gain_stage", lambda d: d["dry_run"], listen_seconds=1)
            await c.expect(
                "gen_analyze_musical_context",
                lambda d: d.get("ok") and "key" in d,
                notes=[
                    {"midi": 57, "time_bars": 0.0, "duration_bars": 1.0},
                    {"midi": 60, "time_bars": 0.0, "duration_bars": 1.0},
                    {"midi": 64, "time_bars": 0.0, "duration_bars": 1.0},
                ],
                bars=2,
            )
            with tempfile.TemporaryDirectory(prefix="flmcp-flp-check-") as td:
                await c.expect(
                    "project_flp_build",
                    lambda d: d.get("ok") and d.get("dry_run") is True,
                    output_path=os.path.join(td, "smoke.flp"),
                    tempo=130.0,
                    channels=[{"name": "Lead", "kind": "generator", "plugin": "3x Osc"}],
                    patterns=[{"index": 1, "name": "Main", "notes": [{"midi": 60, "time_bars": 0.0, "duration_bars": 0.5}]}],
                    sections=[{"name": "A", "bars": 2, "patterns": [1]}],
                    dry_run=True,
                )
            if args.v11:
                await v11_checks(c)
            if args.audio:
                await audio_checks(c)
            if args.write:
                await mixing_roundtrip(c)
                await writes(c, seen)
                channel = args.channel
                if channel is None:
                    plugin = next((x for x in seen["channel_all"].get("channels", []) if x.get("type") == 2), None)
                    channel = plugin["index"] if plugin else 0
                pr_ok = await piano_roll(c, channel)
                if pr_ok:
                    await c.expect("playlist_select_tool", lambda d: d["tool_id"] == 1, tool="brush")
                    await c.expect("playlist_select_tool", lambda d: d["tool_id"] == 0,
                                   tool="pencil", label="playlist_select_tool (pencil)")
                else:
                    c.record("playlist_select_tool", False, "skipped while FL Confirm dialog is pending", "N/A")

        counts = {s: sum(1 for r in c.results if r[0] == s) for s in ("PASS", "FAIL", "N/A")}
        print(f"\n{counts['PASS']} passed, {counts['FAIL']} failed, {counts['N/A']} not supported by this FL "
              f"in {time.monotonic() - started:.0f} s")
        for status, name, detail in c.results:
            if status == "FAIL":
                print(f"  FAIL {name}: {detail}")
        return 1 if counts["FAIL"] else 0
    finally:
        if mac_bridge is not None:
            mac_bridge.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--write", action="store_true", help="also run edits (restored afterwards)")
    parser.add_argument("--v11", action="store_true", help="also run non-destructive v1.0 & v1.1 tool and resource checks")
    parser.add_argument("--audio", action="store_true", help="also run live loopback capture and capture_provenance checks")
    parser.add_argument("--flp", help="also inspect a saved .flp offline")
    parser.add_argument("--channel", type=int, help="0-based channel for the piano-roll checks")
    parser.add_argument("--verbose", action="store_true", help="show the server's log, tracebacks included")
    options = parser.parse_args()
    # One check provokes an error on purpose; keep its traceback out of the report.
    if not options.verbose:
        logging.disable(logging.ERROR)
    sys.exit(run(main, options))
