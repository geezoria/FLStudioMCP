"""Trajectory context, scenario dataclass, and core producer trajectories (1..7).

Pure standard library. Python 3.10+ compatible. Never imports heavy audio deps
eagerly and never prints to stdout.
"""

from __future__ import annotations

import contextlib
import importlib.util
import json
import struct
import time
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from ._mock_bridge import (
    _VALIDATION_ERROR_MARKERS,
    InMemoryMockBridge,
    _drill_chords_and_kicks,
    _make_factory_fst,
    _synth_kick_wav,
    _synth_snare_wav,
    _write_multitrack_midi,
)


class TrajectoryFailure(AssertionError):
    """Raised when an objective trajectory verification check fails."""


def _check(cond: Any, message: str) -> None:
    if not cond:
        raise TrajectoryFailure(message)


def _has_audio_extra() -> bool:
    return all(importlib.util.find_spec(mod) is not None for mod in ("numpy", "scipy", "soundfile"))


def _extract_result_text(res: Any) -> str:
    parts: list[str] = []
    for block in getattr(res, "content", None) or ():
        txt = getattr(block, "text", None)
        if isinstance(txt, str) and txt:
            parts.append(txt)
    return "\n".join(parts)


def _extract_result_payload(res: Any) -> Any:
    structured = getattr(res, "structured_content", None)
    if structured is not None:
        return structured
    txt = _extract_result_text(res)
    if txt.strip():
        try:
            return json.loads(txt)
        except ValueError:
            return txt
    return {}


def _is_validation_error_text(text: str) -> bool:
    low = text.casefold()
    return any(marker in low for marker in _VALIDATION_ERROR_MARKERS)


@dataclass
class TrajectoryContext:
    """Mutable per-scenario execution context and tool-call recorder."""

    scenario_id: str
    tmp: Path
    client: Any = None
    tools: list[Any] = field(default_factory=list)
    schema_chars: int = 0
    mock_bridge: InMemoryMockBridge | None = None
    state: dict[str, Any] = field(default_factory=dict)
    calls: list[dict[str, Any]] = field(default_factory=list)
    turns: int = 0
    prompt_chars: int = 0

    def next_turn(self) -> int:
        self.turns += 1
        return self.turns

    async def call(
        self,
        tool_name: str,
        arguments: dict[str, Any] | None = None,
        *,
        expected_error: bool = False,
        new_turn: bool = True,
    ) -> tuple[Any, Any]:
        if new_turn:
            self.next_turn()
        args = dict(arguments) if isinstance(arguments, dict) else {}
        t0 = time.perf_counter()
        res = await self.client.call_tool(tool_name, args)
        dur_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        is_error = bool(getattr(res, "is_error", False))
        text = _extract_result_text(res)
        payload = _extract_result_payload(res)
        content_types = [str(getattr(b, "type", "")) for b in (getattr(res, "content", None) or ())]
        is_val_err = is_error and _is_validation_error_text(text)
        self.calls.append({
            "turn": self.turns,
            "tool": tool_name,
            "arguments": args,
            "is_error": is_error,
            "is_validation_error": is_val_err,
            "expected_error": expected_error,
            "payload": payload,
            "text": text,
            "content_types": content_types,
            "duration_ms": dur_ms,
        })
        return res, payload

    def find_calls(self, tool_name: str, action: str | None = None) -> list[dict[str, Any]]:
        out = []
        for c in self.calls:
            if c["tool"] != tool_name:
                continue
            if action is not None:
                act = (c["arguments"] or {}).get("action")
                if str(act or "").strip().lower() != action.lower():
                    continue
            out.append(c)
        return out


@dataclass(frozen=True)
class TrajectoryScenario:
    """One end-to-end producer benchmark trajectory."""

    id: str
    category: str
    title: str
    prompt: Callable[[TrajectoryContext], str]
    offline_script: Callable[[TrajectoryContext], Awaitable[None]]
    verify: Callable[[TrajectoryContext], dict[str, Any]]
    setup: Callable[[TrajectoryContext], None] | None = None
    use_mock_bridge: bool = False
    env_overrides: Callable[[Path], dict[str, str | None]] | None = None
    extra_patches: Callable[[TrajectoryContext, contextlib.ExitStack], None] | None = None


# ---------------------------------------------------------------------------
# Core Trajectories 1..7 (Discovery, Compose, FLP Compilation/Automation/Routing)
# ---------------------------------------------------------------------------


# 1. discovery.search_and_schema_grounding
async def _off_01_discovery(ctx: TrajectoryContext) -> None:
    await ctx.call("fl_ping", {})
    await ctx.call("fl_list_toolsets", {})
    _, hits_chord = await ctx.call("fl_search_tools", {"query": "chord_notes"})
    await ctx.call("fl_search_tools", {"query": "inspect_flp"})
    row = next(r for r in hits_chord["tools"] if r["name"] == "gen_chord_notes")
    ctx.state["grounded_row"] = row
    await ctx.call(row["router"], {"action": row["router_action"], "args": {"root": "C4", "quality": "min7"}})


def _ver_01_discovery(ctx: TrajectoryContext) -> dict[str, Any]:
    pings = [c for c in ctx.find_calls("fl_ping") if not c["is_error"]]
    _check(pings and "capabilities" in pings[0]["payload"], "fl_ping failed or missing capabilities")
    lists = [c for c in ctx.find_calls("fl_list_toolsets") if not c["is_error"]]
    _check(lists and lists[0]["payload"].get("enabled_tool_count") == 15, f"expected 15 compact tools: {lists}")
    searches = [c for c in ctx.find_calls("fl_search_tools") if not c["is_error"]]
    _check(len(searches) >= 1, "fl_search_tools not called")
    all_rows = [r for s in searches for r in (s["payload"].get("tools") or [])]
    chord_row = next((r for r in all_rows if r.get("name") == "gen_chord_notes"), None)
    _check(
        chord_row is not None
        and chord_row.get("router") == "fl_compose"
        and chord_row.get("router_action") == "chord_notes"
        and isinstance(chord_row.get("args"), dict)
        and "root" in (chord_row["args"].get("optional") or {}),
        f"chord_notes schema grounding mismatch: {chord_row}",
    )
    compose_calls = [c for c in ctx.find_calls("fl_compose", "chord_notes") if not c["is_error"]]
    _check(compose_calls, "grounded fl_compose(action='chord_notes') was not executed")
    midi_notes = compose_calls[-1]["payload"].get("midi_notes") or compose_calls[-1]["payload"].get("notes")
    _check(midi_notes == [60, 63, 67, 70], f"unexpected Cm7 notes: {compose_calls[-1]['payload']}")
    return {"grounded_router": "fl_compose", "midi_notes": midi_notes}


# 2. compose.dark_uk_drill_progression_and_808
def _setup_02_drill(ctx: TrajectoryContext) -> None:
    chords, kicks, drums = _drill_chords_and_kicks()
    ctx.state["chords"] = chords
    ctx.state["kicks"] = kicks
    ctx.state["drums"] = drums


async def _off_02_drill(ctx: TrajectoryContext) -> None:
    await ctx.call("fl_compose", {
        "action": "analyze_musical_context",
        "args": {"notes": ctx.state["chords"], "bars": 4},
    })
    await ctx.call("fl_compose", {
        "action": "compose_companion",
        "args": {
            "role": "bass_locked",
            "source_notes": ctx.state["chords"],
            "kick_notes": ctx.state["kicks"],
            "bars": 4,
            "include_slides": True,
            "dry_run": True,
        },
    })
    await ctx.call("fl_compose", {
        "action": "compose_companion",
        "args": {
            "role": "countermelody",
            "source_notes": ctx.state["chords"],
            "bars": 4,
            "density": 0.65,
            "dry_run": True,
        },
    })
    await ctx.call("fl_compose", {
        "action": "compose_companion",
        "args": {
            "role": "drum_variation",
            "source_notes": ctx.state["drums"],
            "bars": 4,
            "dry_run": True,
        },
    })


def _ver_02_drill(ctx: TrajectoryContext) -> dict[str, Any]:
    an = [c for c in ctx.find_calls("fl_compose", "analyze_musical_context") if not c["is_error"]]
    _check(an and an[-1]["payload"].get("key"), f"musical context analysis missing: {an}")
    comps = [c for c in ctx.find_calls("fl_compose", "compose_companion") if not c["is_error"]]
    by_role = {(c["arguments"].get("args") or {}).get("role"): c["payload"] for c in comps}
    for role in ("bass_locked", "countermelody", "drum_variation"):
        _check(role in by_role and len(by_role[role].get("notes") or []) > 0, f"missing notes for role {role}")
    slides = [n for n in by_role["bass_locked"]["notes"] if n.get("slide")]
    _check(len(slides) >= 1, "expected at least one FL native 808 slide note")
    return {
        "key": an[-1]["payload"]["key"],
        "bass_notes": len(by_role["bass_locked"]["notes"]),
        "slides": len(slides),
        "countermelody_notes": len(by_role["countermelody"]["notes"]),
        "drum_variation_notes": len(by_role["drum_variation"]["notes"]),
    }


# 3. flp.compile_zero_silence_beat
def _env_03_zero_silence(tmp: Path) -> dict[str, str | None]:
    return {"FLMCP_FL_PRESET_DIR": str(tmp / "factory_presets")}


def _setup_03_zero_silence(ctx: TrajectoryContext) -> None:
    from .. import factory_patches

    samples_dir = ctx.tmp / "samples"
    kick_wav = _synth_kick_wav(samples_dir / "kick.wav")
    snare_wav = _synth_snare_wav(samples_dir / "snare.wav")
    preset_root = ctx.tmp / "factory_presets"
    _make_factory_fst(preset_root, "3x Osc", b"\x3A\x01\x02\x03" * 16)
    factory_patches.clear_cache()
    ctx.state["samples_dir"] = samples_dir
    ctx.state["kick_wav"] = kick_wav
    ctx.state["snare_wav"] = snare_wav
    ctx.state["out_flp"] = ctx.tmp / "zero_silence_beat.flp"


async def _off_03_zero_silence(ctx: TrajectoryContext) -> None:
    out_flp = str(ctx.state["out_flp"])
    await ctx.call("fl_flp", {
        "action": "flp_build",
        "args": {
            "output_path": out_flp,
            "tempo": 142.0,
            "title": "Zero Silence Beat",
            "channels": [
                {"name": "Kick", "kind": "sampler", "sample_path": str(ctx.state["kick_wav"]), "mixer_track": 1},
                {"name": "Snare", "kind": "sampler", "sample_path": str(ctx.state["snare_wav"]), "mixer_track": 2},
                {"name": "Lead", "kind": "generator", "plugin": "3x Osc", "mixer_track": 3},
            ],
            "patterns": [
                {
                    "index": 1,
                    "name": "Main Beat",
                    "notes": [
                        {"channel": 0, "midi": 60, "start_bar": 0.0, "length_bars": 0.25, "velocity": 0.95},
                        {"channel": 1, "midi": 60, "start_bar": 0.5, "length_bars": 0.25, "velocity": 0.88},
                        {"channel": 2, "midi": 60, "start_bar": 0.0, "length_bars": 0.5, "velocity": 0.82},
                        {"channel": 2, "midi": 63, "start_bar": 0.5, "length_bars": 0.5, "velocity": 0.82},
                    ],
                }
            ],
            "sections": [{"name": "Drop", "bars": 4, "patterns": [1]}],
            "auto_graft_factory": True,
            "dry_run": False,
        },
    })
    await ctx.call("fl_flp", {"action": "inspect_flp", "args": {"path": out_flp}})
    await ctx.call("fl_flp", {
        "action": "audit_flp",
        "args": {"path": out_flp, "search_dirs": [str(ctx.state["samples_dir"])]},
    })


def _ver_03_zero_silence(ctx: TrajectoryContext) -> dict[str, Any]:
    out_flp: Path = ctx.state["out_flp"]
    _check(out_flp.is_file(), f"compiled .flp missing: {out_flp}")
    builds = [c for c in ctx.find_calls("fl_flp", "flp_build") if not c["is_error"]]
    _check(builds and builds[-1]["payload"].get("ok") is True, "flp_build did not succeed")
    warnings = builds[-1]["payload"].get("warnings") or []
    _check(not any("ev 213" in str(w) for w in warnings), f"silent generator warning occurred: {warnings}")
    insps = [c for c in ctx.find_calls("fl_flp", "inspect_flp") if not c["is_error"]]
    _check(insps and abs(float(insps[-1]["payload"].get("tempo", 0)) - 142.0) < 0.1, "inspect tempo mismatch")
    _check(len(insps[-1]["payload"].get("channels") or []) >= 3, "expected >= 3 channels")
    audits = [c for c in ctx.find_calls("fl_flp", "audit_flp") if not c["is_error"]]
    _check(audits and audits[-1]["payload"].get("ok") is True, "audit_flp failed")
    _check(len(audits[-1]["payload"].get("missing_samples") or []) == 0, f"missing samples: {audits[-1]['payload']}")
    return {"channels": len(insps[-1]["payload"]["channels"]), "missing_samples": 0}


# 4. flp.linked_filter_sweep_automation
def _setup_04_linked_auto(ctx: TrajectoryContext) -> None:
    from .. import flp_builder

    proj = ctx.tmp / "filter_sweep.flp"
    flp_builder.build_flp(
        proj,
        tempo=130.0,
        title="Filter Sweep Base",
        channels=[{"name": "Lead", "kind": "generator", "plugin": "3x Osc", "mixer_track": 2}],
        patterns=[{
            "index": 1,
            "name": "Lead Riff",
            "notes": [{"channel": 0, "midi": 64, "start_bar": 0.0, "length_bars": 0.5, "velocity": 0.85}],
        }],
        placements=[{"pattern": 1, "track": 1, "start_bar": 1.0, "length_bars": 4.0}],
        dry_run=False,
    )
    ctx.state["proj"] = proj
    ctx.state["cow_out"] = ctx.tmp / "filter_sweep_cow.flp"


async def _off_04_linked_auto(ctx: TrajectoryContext) -> None:
    proj = str(ctx.state["proj"])
    points = [
        {"bar": 0.0, "value": 0.15, "mode": "single_curve"},
        {"bar": 4.0, "value": 0.95, "tension": -0.25, "mode": "smooth"},
    ]
    await ctx.call("fl_flp", {
        "action": "flp_add_automation",
        "args": {
            "source_path": proj,
            "output_path": str(ctx.state["cow_out"]),
            "name": "Filter Sweep",
            "points": points,
            "start_bar": 1.0,
            "track": 2,
            "target": {"kind": "mixer_volume", "track": 2},
            "formula": "1-Input",
            "dry_run": False,
        },
    })
    _, tx = await ctx.call("fl_flp", {"action": "tx_begin", "args": {"project_path": proj, "label": "inverted filter sweep"}})
    tx_id = tx["tx_id"]
    await ctx.call("fl_flp", {
        "action": "tx_queue",
        "args": {
            "tx_id": tx_id,
            "op": "add_automation_clip",
            "payload": {
                "name": "Filter Sweep",
                "points": points,
                "start_bar": 1.0,
                "track": 2,
                "target": {"kind": "mixer_volume", "track": 2},
                "formula": "1-Input",
            },
        },
    })
    await ctx.call("fl_flp", {"action": "tx_commit", "args": {"tx_id": tx_id}})
    await ctx.call("fl_flp", {"action": "inspect_flp", "args": {"path": proj}})
    await ctx.call("fl_flp", {
        "action": "version_diff",
        "args": {"project_path": proj, "version_a": "v0001", "version_b": "v0002"},
    })


def _ver_04_linked_auto(ctx: TrajectoryContext) -> dict[str, Any]:
    from .. import flp_automation

    proj: Path = ctx.state["proj"]
    raw = proj.read_bytes()
    pos = raw.index(b"FLdt")
    size = struct.unpack_from("<I", raw, pos + 4)[0]
    body = raw[pos + 8 : pos + 8 + size]
    links = flp_automation.decode_automation_links(body)
    _check(len(links) >= 1, f"expected >= 1 ev 227/230 link, got {links}")
    _check(links[0].get("formula") == "1-Input", f"expected inverted formula '1-Input', got {links[0]}")
    insps = [c for c in ctx.find_calls("fl_flp", "inspect_flp") if not c["is_error"]]
    _check(insps and any(ch.get("name") == "Filter Sweep" for ch in insps[-1]["payload"].get("channels") or []),
           "inspect_flp did not report Filter Sweep channel")
    vdiffs = [c for c in ctx.find_calls("fl_flp", "version_diff") if not c["is_error"]]
    _check(vdiffs, "version_diff was not called")
    added_links = (vdiffs[-1]["payload"].get("automation_links") or {}).get("added") or []
    _check(any(lk.get("formula") == "1-Input" for lk in added_links), f"version_diff missed inverted link: {added_links}")
    return {"links": len(links), "formula": links[0]["formula"]}


# 5. flp.bus_routing_and_sidechain
def _setup_05_routing(ctx: TrajectoryContext) -> None:
    from .. import flp_builder

    proj = ctx.tmp / "bus_routing.flp"
    flp_builder.build_flp(
        proj,
        tempo=140.0,
        title="Bus Routing Base",
        channels=[
            {"name": "Kick", "kind": "sampler", "mixer_track": 1},
            {"name": "808", "kind": "sampler", "mixer_track": 2},
            {"name": "Lead", "kind": "generator", "plugin": "3x Osc", "mixer_track": 3},
        ],
        dry_run=False,
    )
    ctx.state["proj"] = proj


async def _off_05_routing(ctx: TrajectoryContext) -> None:
    proj = str(ctx.state["proj"])
    _, tx = await ctx.call("fl_flp", {"action": "tx_begin", "args": {"project_path": proj, "label": "bus and sidechain"}})
    tx_id = tx["tx_id"]
    await ctx.call("fl_flp", {
        "action": "tx_queue",
        "args": {
            "tx_id": tx_id,
            "op": "set_mixer_routing",
            "payload": {
                "routes": [
                    {"src": 1, "dst": 0, "enabled": False},
                    {"src": 1, "dst": 5, "enabled": True, "level": 0.8},
                    {"src": 1, "dst": 2, "sidechain": True},
                    {"src": 5, "dst": 0, "enabled": True, "level": 0.8},
                ]
            },
        },
    })
    await ctx.call("fl_flp", {"action": "tx_preview", "args": {"tx_id": tx_id}})
    await ctx.call("fl_flp", {"action": "tx_commit", "args": {"tx_id": tx_id}})
    await ctx.call("fl_flp", {"action": "versions", "args": {"project_path": proj}})


def _ver_05_routing(ctx: TrajectoryContext) -> dict[str, Any]:
    from .. import flp_routing

    proj: Path = ctx.state["proj"]
    raw = proj.read_bytes()
    pos = raw.index(b"FLdt")
    size = struct.unpack_from("<I", raw, pos + 4)[0]
    graph = flp_routing.decode_mixer_routing(raw[pos + 8 : pos + 8 + size])
    by_pair = {(r["src"], r["dst"]): r for r in graph["routes"]}
    _check((1, 5) in by_pair and by_pair[(1, 5)]["enabled"] is True, f"bus route 1->5 missing: {by_pair}")
    _check(
        (1, 2) in by_pair and by_pair[(1, 2)]["sidechain"] is True and by_pair[(1, 2)]["level"] == 0.0,
        f"silent 0.0 sidechain 1->2 missing: {by_pair}",
    )
    _check((1, 0) not in by_pair, "direct route 1->0 should be disabled")
    vers = [c for c in ctx.find_calls("fl_flp", "versions") if not c["is_error"]]
    _check(vers and len(vers[-1]["payload"].get("versions") or []) >= 2, f"expected >= 2 versions: {vers}")
    return {"routes": len(by_pair), "versions": len(vers[-1]["payload"]["versions"])}


# 6. flp.odd_meter_7_8_and_surgical_edit
def _setup_06_odd_meter(ctx: TrajectoryContext) -> None:
    ctx.state["proj"] = ctx.tmp / "odd_7_8.flp"


async def _off_06_odd_meter(ctx: TrajectoryContext) -> None:
    proj = str(ctx.state["proj"])
    await ctx.call("fl_flp", {
        "action": "flp_build",
        "args": {
            "output_path": proj,
            "tempo": 122.0,
            "time_sig_num": 7,
            "time_sig_den": 8,
            "channels": [{"name": "Synth", "kind": "generator", "plugin": "3x Osc", "mixer_track": 1}],
            "patterns": [{
                "index": 1,
                "name": "OddRiff",
                "notes": [{
                    "channel": 0, "midi": 62, "start_bar": 0.0, "length_bars": 0.5,
                    "velocity": 0.85, "fine_pitch": 135, "release": 90, "mod_x": 180, "mod_y": 96, "group": 3,
                }],
            }],
            "placements": [{"pattern": 1, "track": 1, "start_bar": 1.0, "length_bars": 4.0}],
            "dry_run": False,
        },
    })
    _, tx = await ctx.call("fl_flp", {
        "action": "tx_begin",
        "args": {"project_path": proj, "label": "duplicate and transpose", "beats_per_bar": 3.5},
    })
    tx_id = tx["tx_id"]
    await ctx.call("fl_flp", {
        "action": "tx_queue",
        "args": {"tx_id": tx_id, "op": "duplicate_section", "payload": {"start_bar": 1.0, "end_bar": 5.0, "dest_bar": 5.0}},
    })
    await ctx.call("fl_flp", {
        "action": "tx_queue",
        "args": {"tx_id": tx_id, "op": "transpose_pattern", "payload": {"pattern": 1, "semitones": 3}},
    })
    await ctx.call("fl_flp", {"action": "tx_preview", "args": {"tx_id": tx_id}})
    await ctx.call("fl_flp", {"action": "tx_commit", "args": {"tx_id": tx_id}})
    await ctx.call("fl_flp", {
        "action": "version_diff",
        "args": {"project_path": proj, "version_a": "v0001", "version_b": "v0002"},
    })
    await ctx.call("fl_flp", {
        "action": "version_rollback",
        "args": {"project_path": proj, "version_id": "v0001"},
    })


def _ver_06_odd_meter(ctx: TrajectoryContext) -> dict[str, Any]:
    from .. import flp_parser, flp_writer

    proj: Path = ctx.state["proj"]
    _check(proj.is_file(), "7/8 project file missing")
    insp = flp_parser.inspect_flp(proj)
    _check(insp.get("time_signature") == {"numerator": 7, "denominator": 8}, f"wrong time sig: {insp.get('time_signature')}")
    raw = proj.read_bytes()
    pos = raw.index(b"FLdt")
    size = struct.unpack_from("<I", raw, pos + 4)[0]
    payloads = flp_writer._pattern_note_payloads(raw[pos + 8 : pos + 8 + size])
    note = flp_writer.decode_full_notes(payloads[1])[0]
    _check(
        note["midi"] == 62 and note["fine_pitch"] == 135 and note["release"] == 90
        and note["mod_x"] == 180 and note["mod_y"] == 96 and note["group"] == 3,
        f"24-byte note expressions or rollback pitch mismatch: {note}",
    )
    vdiffs = [c for c in ctx.find_calls("fl_flp", "version_diff") if not c["is_error"]]
    _check(vdiffs and not vdiffs[-1]["payload"].get("unclassified_binary_changes"), "unclassified binary diff")
    _check(bool(vdiffs[-1]["payload"].get("pattern_notes")), "musical diff missed transpose")
    rbs = [c for c in ctx.find_calls("fl_flp", "version_rollback") if not c["is_error"]]
    _check(rbs and rbs[-1]["payload"].get("ok") is True, "version_rollback failed")
    return {"time_signature": "7/8", "restored_midi": note["midi"], "group": note["group"]}


# 7. flp.multitrack_midi_to_flp_orchestration
def _setup_07_midi(ctx: TrajectoryContext) -> None:
    ctx.state["mid_path"] = _write_multitrack_midi(ctx.tmp / "orchestration.mid")
    ctx.state["out_flp"] = ctx.tmp / "orchestration.flp"


async def _off_07_midi(ctx: TrajectoryContext) -> None:
    out_flp = str(ctx.state["out_flp"])
    await ctx.call("fl_flp", {
        "action": "midi_to_flp",
        "args": {
            "midi_path": str(ctx.state["mid_path"]),
            "output_path": out_flp,
            "dry_run": False,
        },
    })
    await ctx.call("fl_flp", {"action": "inspect_flp", "args": {"path": out_flp}})


def _ver_07_midi(ctx: TrajectoryContext) -> dict[str, Any]:
    out_flp: Path = ctx.state["out_flp"]
    _check(out_flp.is_file(), "compiled MIDI->FLP output missing")
    insps = [c for c in ctx.find_calls("fl_flp", "inspect_flp") if not c["is_error"]]
    _check(insps, "inspect_flp not called")
    info = insps[-1]["payload"]
    ch_count = len(info.get("channels") or [])
    pat_count = len(info.get("patterns") or [])
    clips = (info.get("arrangements") or [{}])[0].get("clips") or []
    _check(ch_count >= 3 and pat_count >= 3 and len(clips) >= 3, f"expected >= 3 tracks/clips: ch={ch_count} pat={pat_count} clips={len(clips)}")
    return {"channels": ch_count, "patterns": pat_count, "clips": len(clips)}
