"""FLBench categories 11–13: v11_binary, v11_studio, v11_ux_platform."""

from __future__ import annotations

import json
import math
import struct
import wave
from pathlib import Path
from typing import Any

from .. import __version__
from ._common import (
    BenchmarkFailure,
    BenchmarkTask,
    _check,
    _flp_body,
    _repo_root,
    _task,
    _write_wav16,
)

# --------------------------------------------------------------------------- 11. v11_binary


def t_v11_linked_automation(tmp: Path) -> dict[str, Any]:
    """Build an .flp with a linked ev 227/230 automation clip, round-trip and diff it."""
    from .. import flp_automation, flp_builder, flp_writer

    unlinked = tmp / "unlinked.flp"
    linked = tmp / "linked.flp"
    points = [
        {"bar": 0.0, "value": 0.15, "mode": "single_curve"},
        {"bar": 4.0, "value": 0.95, "tension": -0.25, "mode": "smooth"},
    ]
    flp_builder.build_flp(
        output_path=unlinked,
        tempo=128.0,
        channels=[
            {"name": "Lead", "kind": "generator", "plugin": "3x Osc", "mixer_track": 2},
            {"name": "Filter Sweep", "kind": "automation_clip", "points": points},
        ],
        dry_run=False,
    )
    res = flp_builder.build_flp(
        output_path=linked,
        tempo=128.0,
        channels=[
            {"name": "Lead", "kind": "generator", "plugin": "3x Osc", "mixer_track": 2},
            {
                "name": "Filter Sweep",
                "kind": "automation_clip",
                "points": points,
                "target": {"kind": "mixer_volume", "track": 2},
                "formula": "1-Input",
            },
        ],
        dry_run=False,
    )
    _check(flp_builder.automation_target_supported() is True, "automation_target_supported must be True")
    _check(res["verified"]["automation_link_count"] >= 1, f"expected link count >= 1: {res['verified']}")
    body = _flp_body(linked.read_bytes())
    links = flp_automation.decode_automation_links(body)
    _check(len(links) == 1 and links[0]["kind"] == "mixer_volume", f"decoded links: {links}")
    _check(links[0]["track"] == 2 and links[0].get("formula") == "1-Input", f"link target: {links[0]}")
    diff = flp_writer.diff_flp(unlinked, linked)
    _check(not diff["musically_identical"] and diff["automation_links"]["added"], f"diff missed link: {diff}")
    return {"links": len(links), "formula": links[0].get("formula")}


def t_v11_mixer_routing_graph(tmp: Path) -> dict[str, Any]:
    """Offline mixer buses, sends and 0% sidechain routing + cycle rejection + diff."""
    from .. import flp_builder, flp_routing, flp_writer

    plain = tmp / "plain.flp"
    routed = tmp / "routed.flp"
    flp_builder.build_flp(output_path=plain, tempo=140.0, dry_run=False)
    flp_builder.build_flp(
        output_path=routed,
        tempo=140.0,
        mixer_routes=[
            {"src": 1, "dst": 0, "enabled": False},
            {"src": 1, "dst": 5, "enabled": True, "level": 0.8},
            {"src": 1, "dst": 2, "sidechain": True},
            {"src": 5, "dst": 0, "enabled": True, "level": 0.8},
        ],
        dry_run=False,
    )
    body = _flp_body(routed.read_bytes())
    graph = flp_routing.decode_mixer_routing(body)
    routes = {(r["src"], r["dst"]): r for r in graph["routes"]}
    _check((1, 5) in routes and routes[(1, 5)]["enabled"] is True, f"bus route missing: {routes}")
    _check((1, 2) in routes and routes[(1, 2)]["sidechain"] is True and routes[(1, 2)]["level"] == 0.0, f"sidechain: {routes}")
    _check((1, 0) not in routes, "disabled master route stayed enabled")
    diff = flp_writer.diff_flp(plain, routed)
    _check(not diff["musically_identical"] and diff["mixer_routing"]["added"], f"diff missed routing: {diff}")
    try:
        flp_routing.apply_mixer_routing(body, [{"src": 5, "dst": 1, "enabled": True}])
        raise BenchmarkFailure("cycle 1->5->1 was not rejected")
    except ValueError:
        pass
    return {"routes": len(routes), "sidechain_verified": True}


def t_v11_surgical_tx_and_diff(tmp: Path) -> dict[str, Any]:
    """Surgical FLP transaction ops (move/duplicate/transpose/replace) and trustworthy musical diff."""
    from .. import flp_builder, flp_transaction, flp_writer

    song = tmp / "song.flp"
    flp_builder.build_flp(
        output_path=song,
        tempo=130.0,
        channels=[{"name": "Lead", "kind": "generator", "plugin": "3x Osc"}],
        patterns=[{
            "index": 1,
            "name": "Hook",
            "notes": [
                {"channel": 0, "midi": 60, "start_bar": 0.0, "length_bars": 0.5, "velocity": 0.8},
                {"channel": 0, "midi": 64, "start_bar": 0.5, "length_bars": 0.5, "velocity": 0.8},
            ],
        }],
        placements=[{"pattern": 1, "track": 1, "start_bar": 1.0, "length_bars": 4.0}],
        dry_run=False,
    )
    before = tmp / "before.flp"
    before.write_bytes(song.read_bytes())
    mgr = flp_transaction.FlpTransactionManager()
    tx_id = mgr.begin(song, label="surgical")["tx_id"]
    mgr.queue(tx_id, "duplicate_section", start_bar=1.0, end_bar=5.0, dest_bar=5.0)
    mgr.queue(tx_id, "transpose_pattern", pattern=1, semitones=2)
    preview = mgr.preview(tx_id)
    _check(preview["ok"] and len(preview["edits"]) == 2, f"preview failed: {preview}")
    committed = mgr.commit(tx_id)
    _check(committed["ok"], f"commit failed: {committed}")
    diff = flp_writer.diff_flp(before, song)
    _check(not diff["byte_identical"] and not diff["musically_identical"], f"diff wrong: {diff}")
    _check(not diff["unclassified_binary_changes"], f"unclassified diff: {diff}")
    _check(bool(diff["pattern_notes"]), f"transpose not in pattern_notes diff: {diff['pattern_notes']}")
    return {"edits": len(preview["edits"]), "version": committed["version_id"]}


def t_v11_odd_meter_and_full_notes(tmp: Path) -> dict[str, Any]:
    """Odd-meter 7/8 header + full 24-byte note fields (fine_pitch/release/mod_x/mod_y/group)."""
    from .. import flp_builder, flp_writer

    plain44 = tmp / "plain44.flp"
    out = tmp / "odd78.flp"
    flp_builder.build_flp(output_path=plain44, tempo=118.0, dry_run=False)
    flp_builder.build_flp(
        output_path=out,
        tempo=118.0,
        time_sig_num=7,
        time_sig_den=8,
        beats_per_bar=None,
        channels=[{"name": "Synth", "kind": "generator", "plugin": "3x Osc"}],
        patterns=[{
            "index": 1,
            "name": "Riff",
            "notes": [{
                "channel": 0, "midi": 62, "start_bar": 0.0, "length_bars": 0.5,
                "velocity": 0.85, "fine_pitch": 135, "release": 90, "mod_x": 180, "mod_y": 96, "group": 3,
            }],
        }],
        dry_run=False,
    )
    ts_diff = flp_writer.diff_flp(plain44, out).get("time_signature") or {}
    _check(ts_diff.get("after") == {"numerator": 7, "denominator": 8}, f"odd meter diff wrong: {ts_diff}")
    payloads = flp_writer._pattern_note_payloads(_flp_body(out.read_bytes()))
    note = flp_writer.decode_full_notes(payloads[1])[0]
    _check(
        note["fine_pitch"] == 135 and note["release"] == 90
        and note["mod_x"] == 180 and note["mod_y"] == 96 and note["group"] == 3,
        f"full note fields dropped: {note}",
    )
    return {"time_signature": "7/8", "group": note["group"]}


def t_v11_multitrack_midi_to_flp(tmp: Path) -> dict[str, Any]:
    """Multitrack SMF with tempo/meter compiles into channels, patterns, lanes and markers."""
    from .. import flp_builder, flp_parser, flp_writer, midi_io, midi_to_flp

    # Build a minimal format-1 2-track MIDI file (tempo/meter + bass + lead) using stdlib bytes.
    def _vlq(n: int) -> bytes:
        out = bytearray([n & 0x7F])
        n >>= 7
        while n:
            out.append((n & 0x7F) | 0x80)
            n >>= 7
        return bytes(reversed(out))

    def _trk(events: list[tuple[int, bytes]]) -> bytes:
        body = bytearray()
        for dt, ev in events:
            body += _vlq(dt) + ev
        body += b"\x00\xFF\x2F\x00"
        return b"MTrk" + struct.pack(">I", len(body)) + bytes(body)

    meta_trk = _trk([
        (0, b"\xFF\x51\x03" + (468750).to_bytes(3, "big")),  # 128 BPM
        (0, b"\xFF\x58\x04\x03\x02\x18\x08"),               # 3/4 meter
    ])
    bass_trk = _trk([
        (0, b"\xFF\x03\x04Bass"),
        (0, b"\xC0\x26"),                                    # GM Synth Bass 1
        (0, b"\x90\x24\x64"),
        (480, b"\x80\x24\x00"),
    ])
    lead_trk = _trk([
        (0, b"\xFF\x03\x04Lead"),
        (0, b"\xC1\x50"),                                    # GM Square Lead
        (0, b"\x91\x48\x6E"),
        (480, b"\x81\x48\x00"),
    ])
    mid_path = tmp / "multi.mid"
    mid_path.write_bytes(b"MThd" + struct.pack(">IHHH", 6, 1, 3, 480) + meta_trk + bass_trk + lead_trk)
    parsed = midi_io.read_midi_multitrack(mid_path)
    _check(len(parsed["tracks"]) >= 2 and abs(parsed["initial_bpm"] - 128.0) < 0.2, f"midi parse: {parsed}")
    out_flp = tmp / "multi.flp"
    plain44 = tmp / "plain44_m.flp"
    flp_builder.build_flp(output_path=plain44, tempo=128.0, dry_run=False)
    res = midi_to_flp.compile_midi_to_flp(mid_path, out_flp, dry_run=False)
    _check(res["ok"] and out_flp.is_file(), f"compile failed: {res}")
    info = flp_parser.inspect_flp(out_flp)
    ts_diff = flp_writer.diff_flp(plain44, out_flp).get("time_signature") or {}
    _check(len(info["channels"]) >= 2 and ts_diff.get("after") == {"numerator": 3, "denominator": 4}, f"flp info: {ts_diff}")
    return {"tracks": len(parsed["tracks"]), "channels": len(info["channels"])}


# --------------------------------------------------------------------------- 12. v11_studio


def t_v11_blueprint_song_arranger(tmp: Path) -> dict[str, Any]:
    """Blueprint song arranger builds a previewed transaction with sections, fills and energy curve."""
    from .. import flp_builder, song_arranger

    song = tmp / "loop.flp"
    flp_builder.build_flp(
        output_path=song,
        tempo=128.0,
        channels=[
            {"name": "Kick", "kind": "sampler", "mixer_track": 1},
            {"name": "Lead", "kind": "generator", "plugin": "3x Osc", "mixer_track": 2},
        ],
        patterns=[{
            "index": 1,
            "name": "Main Loop",
            "notes": [
                {"channel": 0, "midi": 60, "start_bar": 0.0, "length_bars": 0.25},
                {"channel": 0, "midi": 60, "start_bar": 0.5, "length_bars": 0.25},
                {"channel": 1, "midi": 69, "start_bar": 0.0, "length_bars": 0.5},
            ],
        }],
        placements=[{"pattern": 1, "track": 1, "start_bar": 1.0, "length_bars": 4.0}],
        dry_run=False,
    )
    res = song_arranger.arrange_song_from_blueprint(
        song,
        template="trap_banger",
        include_fills=True,
        include_transitions=False,
        include_automation=True,
        commit=False,
    )
    _check(res["ok"] and res["tx_id"] and not res["committed"], f"arranger failed: {res}")
    _check(len(res["blueprint"]["sections"]) >= 4 and len(res["planned_energy_curve"]) >= 4, "missing sections/curve")
    _check(res["preview"]["ok"], f"preview failed: {res['preview']}")
    return {"sections": len(res["blueprint"]["sections"]), "tx_id": res["tx_id"]}


def t_v11_kit_builder_and_preview(tmp: Path) -> dict[str, Any]:
    """One-click kit builder synthesizes a key-matched kit, preview WAV, _media and previewed tx."""
    from .. import flp_builder, kit_builder

    song = tmp / "kit_song.flp"
    flp_builder.build_flp(output_path=song, tempo=140.0, dry_run=False)
    out_dir = tmp / "kit_out"
    res = kit_builder.build_kit(
        style="dark_trap",
        key="F minor",
        bpm=140.0,
        project_path=song,
        output_dir=out_dir,
        prefer_local_samples=False,
        synthesize_missing=True,
        use_patch_mine=False,
        preview_wav=True,
        commit=False,
    )
    filled_count = res["filled"] if isinstance(res["filled"], int) else len(res["filled"])
    _check(res["ok"] and filled_count >= 5, f"kit failed: {res}")
    _check(res.get("preview") and Path(res["preview"]["path"]).is_file(), f"preview missing: {res.get('preview')}")
    _check(bool(res.get("_media")), "missing _media attachment")
    _check(res["transaction"]["ok"] and res["transaction"]["tx_id"], f"tx missing: {res['transaction']}")
    return {"filled": filled_count, "media": len(res["_media"])}


def t_v11_takes_and_variations(tmp: Path) -> dict[str, Any]:
    """Generate 3 companion variations, keep winner, discard others and log decision to memory."""
    from .. import project_memory, variations

    store = variations.TakesStore()
    flp = tmp / "takes.flp"
    flp.write_bytes(b"FLhd")
    out = variations.generate_compose_variations(
        role="bass_locked",
        count=3,
        source_notes=[
            {"midi": 57, "time_bars": 0.0, "duration_bars": 1.0, "velocity": 0.8},
            {"midi": 60, "time_bars": 0.0, "duration_bars": 1.0, "velocity": 0.8},
            {"midi": 64, "time_bars": 0.0, "duration_bars": 1.0, "velocity": 0.8},
        ],
        bars=4,
        dry_run=True,
        store=store,
    )
    _check(out["ok"] and len(out["takes"]) == 3, f"variations failed: {out}")
    winner = out["takes"][1]["take_id"]
    kept = store.keep_take(winner, discard_others=True, log_memory=True, flp_path=flp)
    _check(kept["ok"] and kept["take"]["status"] == "kept" and len(kept["discarded"]) == 2, f"keep failed: {kept}")
    mem = project_memory.load_memory(flp_path=flp)
    _check(bool(mem["decisions"]), "keep decision not logged in memory")
    return {"takes": len(out["takes"]), "kept": winner}


def t_v11_vocal_engine_and_balance(tmp: Path) -> dict[str, Any]:
    """Vocal sibilance measurement, vocal chain planning and vocal-vs-beat balance."""
    import numpy as np

    from .. import vocal_engine

    sr = 44100
    t = np.linspace(0.0, 1.5, int(sr * 1.5), endpoint=False, dtype=np.float32)
    vocal = 0.25 * np.sin(2.0 * math.pi * 240.0 * t) + 0.18 * np.sin(2.0 * math.pi * 6800.0 * t)
    beat = 0.22 * np.sin(2.0 * math.pi * 110.0 * t) + 0.12 * np.sin(2.0 * math.pi * 1800.0 * t)
    v_path = tmp / "vocal.wav"
    b_path = tmp / "beat.wav"
    _write_wav16(v_path, vocal.tolist(), sr)
    _write_wav16(b_path, beat.tolist(), sr)

    sib = vocal_engine.measure_vocal_sibilance(v_path)
    _check(6000.0 <= sib["sibilance_peak_hz"] <= 7600.0, f"sibilance peak off: {sib}")
    plan = vocal_engine.plan_vocal_chain(
        style="modern_pop", key="A", scale="minor", pitch_correction=True, sibilance_metrics=sib,
    )
    _check(plan["ok"] and any(s["plugin"] == "Pitcher" for s in plan["chain"]), f"vocal plan: {plan}")
    bal = vocal_engine.measure_vocal_balance(v_path, b_path, style="modern_pop")
    _check(bal["ok"] and math.isfinite(bal["recommended_vocal_fader_shift_db"]), f"vocal balance: {bal}")
    return {"sibilance_peak_hz": round(sib["sibilance_peak_hz"], 1), "stages": len(plan["chain"])}


def t_v11_role_balance_and_eq2_width(tmp: Path) -> dict[str, Any]:
    """Role-based mix balance planner, calibrated EQ2 width mapping and strict capture guard."""
    from .. import ears_pro, live_audio, mix_balance

    w_mid = ears_pro.q_to_eq2_width(1.4)
    q_rt = ears_pro.eq2_width_to_q(w_mid)
    _check(0.0 <= w_mid <= 1.0 and abs(q_rt - 1.4) < 0.05, f"EQ2 width round-trip failed: {w_mid} -> {q_rt}")
    plan = mix_balance.plan_role_balance(
        {
            "kick": {"track": 1, "short_term_lufs": -12.0, "peak_db": -3.0},
            "bass_808": {"track": 2, "short_term_lufs": -8.0, "peak_db": -1.5},
            "vocal": {"track": 3, "short_term_lufs": -18.0, "peak_db": -9.0},
        },
        profile="trap",
        max_step_db=6.0,
    )
    _check(plan["ok"] and plan["adjustments"], f"role balance plan failed: {plan}")
    by_role = {a["role"]: a["delta_db"] for a in plan["adjustments"]}
    _check(by_role.get("bass_808", 0.0) < 0 and by_role.get("vocal", 0.0) > 0, f"wrong direction: {by_role}")
    qual = live_audio.measure_signal_quality(None, silent_hint=True)
    _check(qual["usable"] is False, f"silent quality should be unusable: {qual}")
    return {"eq2_width": round(w_mid, 3), "roles_planned": len(by_role)}


# --------------------------------------------------------------------------- 13. v11_ux_platform


def t_v11_mcp_rich_media_envelope(tmp: Path) -> dict[str, Any]:
    """MCP 2.x rich media envelope turns PNG + WAV paths into ImageContent, AudioContent & ResourceLink."""
    from .. import mcp_ux

    png = tmp / "chart.png"
    png.write_bytes(b"\x89PNG\r\n\x1a\n" + b"\x00" * 32)
    wav = tmp / "clip.wav"
    with wave.open(str(wav), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(22050)
        wf.writeframes(struct.pack("<100h", *([0] * 100)))
    payload = {
        "ok": True,
        mcp_ux.MEDIA_KEY: [
            mcp_ux.make_media_entry("image", png, label="Spectrum"),
            mcp_ux.make_media_entry("audio", wav, label="Preview"),
        ],
    }
    res = mcp_ux.build_rich_call_result(payload)
    types = [c.type for c in res.content]
    _check("text" in types and "image" in types and "audio" in types and "resource_link" in types, f"types: {types}")
    _check(mcp_ux.MEDIA_KEY not in (res.structured_content or {}), "_media not stripped from structured_content")
    return {"content_types": types}


def t_v11_background_jobs_cancel(tmp: Path) -> dict[str, Any]:
    """BackgroundJobManager runs progress, conflict locks and cancellation hooks cleanly."""
    import threading

    from .. import job_manager

    mgr = job_manager.BackgroundJobManager(max_workers=2)
    try:
        started = threading.Event()
        hooks: list[str] = []

        def slow(job: job_manager.JobContext) -> str:
            job.report_progress(0.25, "working")
            job.register_cancel_hook(lambda: hooks.append("stopped"))
            started.set()
            job.wait_cancelled(5.0)
            job.check_cancelled()
            return "done"

        target = str(tmp / "out.wav")
        jid = mgr.submit("stems", slow, label="test", conflict_paths=[target])["job_id"]
        _check(started.wait(5.0), "job did not start")
        try:
            mgr.submit("stems", lambda j: "dup", conflict_paths=[target])
            raise BenchmarkFailure("conflict path allowed")
        except job_manager.JobConflictError:
            pass
        mgr.cancel(jid)
        final = mgr.result(jid, wait_sec=5.0)
        _check(final["status"] == "cancelled" and hooks == ["stopped"], f"cancel failed: {final}, {hooks}")
        return {"status": final["status"], "hooks": hooks}
    finally:
        mgr.shutdown(wait=True)


def t_v11_console_v2_and_resources(tmp: Path) -> dict[str, Any]:
    """Session Console 2.0 A/B audio CSP, Takes panel, rich diff & live resources."""
    from .. import session_console

    wav = tmp / "ab.wav"
    with wave.open(str(wav), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(22050)
        wf.writeframes(struct.pack("<100h", *([0] * 100)))
    try:
        ab = session_console.record_ab_audio(wav, wav, label="EQ2 Pass", before_lufs=-14.0, after_lufs=-11.5)
        _check(ab is not None and ab["before_uri"].startswith("data:audio/wav;base64,"), f"ab audio failed: {ab}")
        html = session_console.build_console_html({
            "ab_audio": ab,
            "takes": [{"take_id": "t1", "label": "Take 1", "kind": "compose", "status": "pending"}],
            "jobs": [{"job_id": "j1", "kind": "stems", "label": "Stems", "status": "running", "progress": 0.5}],
        })
        _check("media-src data: blob:" in html and "default-src 'none'" in html, "console v2 CSP missing")
        _check("A / B" in html or "ab-audio" in html or "ab_audio" in html, "A/B UI missing")
        return {"html_bytes": len(html), "ab_recorded": True}
    finally:
        session_console.clear_telemetry()


def t_v11_setup_and_audio_bundle(tmp: Path) -> dict[str, Any]:
    """setup_service capability/check report & opt-in mcpb-audio bundle integrity."""
    from .. import setup_service

    cap = setup_service.capability_report()
    _check("server_version" in cap and "audio_extra" in cap and "capture_backends" in cap, f"cap keys: {cap}")
    chk = setup_service.setup_check()
    _check("checks" in chk and "issues" in chk and isinstance(chk["issues"], list), f"check keys: {chk}")
    root = _repo_root()
    audio_manifest = root / "mcpb-audio" / "manifest.json"
    audio_pyproj = root / "mcpb-audio" / "pyproject.toml"
    if audio_manifest.is_file() and audio_pyproj.is_file():
        data = json.loads(audio_manifest.read_text(encoding="utf-8"))
        _check(data["name"] == "flmcp-audio" and data["version"] == __version__, f"audio manifest: {data}")
        _check(f"flmcp-studio[audio]=={__version__}" in audio_pyproj.read_text(encoding="utf-8"), "audio pin mismatch")
    return {"issues": len(chk["issues"]), "audio_extra_ok": cap["audio_extra"].get("ok")}


def t_v11_style_dna_and_prompts(tmp: Path) -> dict[str, Any]:
    """Auto-populated project memory, Style DNA FLP mining, and 12 MCP prompts + completions."""
    from .. import flp_builder, project_memory, prompts

    sample_flp = tmp / "dna_track.flp"
    flp_builder.build_flp(
        output_path=sample_flp,
        tempo=142.0,
        channels=[{"name": "808 Bass", "kind": "generator", "plugin": "3x Osc", "mixer_track": 2}],
        dry_run=False,
    )
    mem, changed = project_memory.auto_populate_memory(
        project_memory.default_memory(),
        snapshot={"tempo": 142.0, "channels": [{"index": 0, "name": "808 Bass", "fx_track": 2}]},
    )
    _check(changed and mem["musical_context"]["bpm"] == 142.0, f"auto_populate failed: {mem}")
    dna = project_memory.mine_style_dna([sample_flp])
    _check(dna["ok"] and dna["files_parsed"] == 1 and dna["bpm"]["median"] == 142.0, f"dna failed: {dna}")
    comp = prompts.complete_prompt_argument("vocal_production", "style", "mod")
    _check("modern_pop" in comp.values, f"prompt completion failed: {comp}")
    return {"dna_median_bpm": dna["bpm"]["median"], "completion": comp.values}


TASKS: tuple[BenchmarkTask, ...] = (
    _task("v11_binary.linked_automation", "v11_binary", "Linked ev 227/230 automation clips build, decode and diff", t_v11_linked_automation),
    _task("v11_binary.mixer_routing_graph", "v11_binary", "Offline ev 235/225 mixer buses, sidechains, cycle guard and diff", t_v11_mixer_routing_graph),
    _task("v11_binary.surgical_tx_and_diff", "v11_binary", "Surgical FLP tx ops (duplicate/transpose) and trustworthy musical diff", t_v11_surgical_tx_and_diff),
    _task("v11_binary.odd_meter_and_full_notes", "v11_binary", "Odd-meter 7/8 header and full 24-byte note fields round-trip", t_v11_odd_meter_and_full_notes),
    _task("v11_binary.multitrack_midi_to_flp", "v11_binary", "Multitrack SMF with tempo/meter compiles into FLP channels & lanes", t_v11_multitrack_midi_to_flp),
    _task("v11_studio.blueprint_song_arranger", "v11_studio", "Blueprint song arranger queues sections, fills and energy curve", t_v11_blueprint_song_arranger),
    _task("v11_studio.kit_builder_and_preview", "v11_studio", "One-click kit builder synthesizes kit, preview WAV, _media and tx", t_v11_kit_builder_and_preview),
    _task("v11_studio.takes_and_variations", "v11_studio", "Takes & variations: generate 3 takes, keep winner, log memory", t_v11_takes_and_variations),
    _task("v11_studio.vocal_engine_and_balance", "v11_studio", "Vocal sibilance detection, Pitcher chain plan and vocal-vs-beat balance", t_v11_vocal_engine_and_balance),
    _task("v11_studio.role_balance_and_eq2_width", "v11_studio", "Role-based mix balance, calibrated EQ2 width and signal quality guard", t_v11_role_balance_and_eq2_width),
    _task("v11_ux_platform.mcp_rich_media_envelope", "v11_ux_platform", "MCP 2.x rich media emits ImageContent, AudioContent & ResourceLink", t_v11_mcp_rich_media_envelope),
    _task("v11_ux_platform.background_jobs_cancel", "v11_ux_platform", "BackgroundJobManager progress, conflict lock and cancel hooks", t_v11_background_jobs_cancel),
    _task("v11_ux_platform.console_v2_and_resources", "v11_ux_platform", "Session Console 2.0 A/B audio CSP, takes panel and jobs strip", t_v11_console_v2_and_resources),
    _task("v11_ux_platform.setup_and_audio_bundle", "v11_ux_platform", "setup_service diagnostics and opt-in mcpb-audio bundle parity", t_v11_setup_and_audio_bundle),
    _task("v11_ux_platform.style_dna_and_prompts", "v11_ux_platform", "Auto-memory, Style DNA FLP mining and prompt argument completions", t_v11_style_dna_and_prompts),
)
