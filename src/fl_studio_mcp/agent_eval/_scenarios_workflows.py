"""Workflow producer trajectories (8..16): arranger, audio, mixer, live mock, and UX console.

Pure standard library. Python 3.10+ compatible. Never imports heavy audio deps
eagerly and never prints to stdout.
"""

from __future__ import annotations

import math
import threading
from pathlib import Path
from typing import Any

from ._mock_bridge import (
    _drill_chords_and_kicks,
    _synth_kick_wav,
    _synth_sibilant_vocal_and_beat,
    _synth_stereo_mix_wav,
    _synth_three_section_pair,
)
from ._scenarios_core import TrajectoryContext, _check, _has_audio_extra


# 8. flp.blueprint_song_arranger_preserves_vocals
def _setup_08_arranger(ctx: TrajectoryContext) -> None:
    from .. import flp_builder

    vocal_wav = _synth_kick_wav(ctx.tmp / "lead_vocal.wav", dur=0.5)
    sketch = ctx.tmp / "vocal_sketch.flp"
    flp_builder.build_flp(
        sketch,
        tempo=128.0,
        title="Vocal Sketch",
        channels=[
            {"name": "Kick", "kind": "sampler", "mixer_track": 1},
            {"name": "Bass", "kind": "generator", "plugin": "3x Osc", "mixer_track": 2},
            {"name": "Lead", "kind": "generator", "plugin": "3x Osc", "mixer_track": 3},
            {"name": "Lead Vocal", "kind": "audio_clip", "sample_path": str(vocal_wav), "mixer_track": 4},
        ],
        patterns=[{
            "index": 1,
            "name": "4-Bar Sketch",
            "notes": [
                {"channel": 0, "midi": 60, "start_bar": 0.0, "length_bars": 0.25, "velocity": 0.9},
                {"channel": 0, "midi": 60, "start_bar": 0.5, "length_bars": 0.25, "velocity": 0.9},
                {"channel": 1, "midi": 45, "start_bar": 0.0, "length_bars": 1.0, "velocity": 0.85},
                {"channel": 2, "midi": 69, "start_bar": 0.0, "length_bars": 0.5, "velocity": 0.8},
                {"channel": 2, "midi": 72, "start_bar": 0.5, "length_bars": 0.5, "velocity": 0.8},
            ],
        }],
        placements=[
            {"pattern": 1, "track": 1, "start_bar": 1.0, "length_bars": 4.0},
            {"channel": 3, "track": 5, "start_bar": 1.0, "length_bars": 4.0},
        ],
        dry_run=False,
    )
    ctx.state["sketch"] = sketch
    ctx.state["vocal_channel"] = 3


async def _off_08_arranger(ctx: TrajectoryContext) -> None:
    sketch = str(ctx.state["sketch"])
    blueprint = {
        "sections": [
            {"name": "Intro", "bars": 4, "density": 0.35, "energy_target": 0.30, "active_roles": ["lead"], "filter_sweep": False},
            {"name": "Verse", "bars": 4, "density": 0.65, "energy_target": 0.60, "active_roles": ["kick", "bass", "lead"], "filter_sweep": True},
            {"name": "Drop", "bars": 8, "density": 1.0, "energy_target": 1.0, "active_roles": ["kick", "bass", "lead"], "transition_in": "fill", "filter_sweep": False},
        ]
    }
    await ctx.call("fl_flp", {
        "action": "arrange_song",
        "args": {
            "project_path": sketch,
            "blueprint": blueprint,
            "include_fills": True,
            "include_transitions": False,
            "include_automation": True,
            "commit": True,
        },
    })
    await ctx.call("fl_flp", {"action": "inspect_flp", "args": {"path": sketch}})


def _ver_08_arranger(ctx: TrajectoryContext) -> dict[str, Any]:
    insps = [c for c in ctx.find_calls("fl_flp", "inspect_flp") if not c["is_error"]]
    _check(insps, "inspect_flp not called after arrange_song")
    arr0 = (insps[-1]["payload"].get("arrangements") or [{}])[0]
    markers = [m.get("name") for m in arr0.get("markers") or []]
    _check(markers == ["Intro", "Verse", "Drop"], f"expected Intro/Verse/Drop markers, got {markers}")
    clips = arr0.get("clips") or []
    vocal_clips = [
        cl for cl in clips
        if cl.get("track") == 5 and cl.get("channel") == ctx.state["vocal_channel"]
    ]
    _check(len(vocal_clips) >= 1, f"vocal audio clip on track 5 was not preserved! clips={clips}")
    return {"markers": markers, "vocal_clips_on_track_5": len(vocal_clips), "total_clips": len(clips)}


# 9. audio.one_click_drum_kit_and_preview
def _setup_09_kit(ctx: TrajectoryContext) -> None:
    from .. import flp_builder

    proj = ctx.tmp / "kit_target.flp"
    flp_builder.build_flp(proj, tempo=140.0, dry_run=False)
    ctx.state["proj"] = proj
    ctx.state["kit_dir"] = ctx.tmp / "kit_out"


async def _off_09_kit(ctx: TrajectoryContext) -> None:
    await ctx.call("fl_audio", {
        "action": "build_kit",
        "args": {
            "style": "dark_trap",
            "key": "F minor",
            "bpm": 140.0,
            "project_path": str(ctx.state["proj"]),
            "output_dir": str(ctx.state["kit_dir"]),
            "prefer_local_samples": False,
            "synthesize_missing": True,
            "use_patch_mine": False,
            "preview_wav": True,
            "commit": False,
        },
    })


def _ver_09_kit(ctx: TrajectoryContext) -> dict[str, Any]:
    calls = [c for c in ctx.find_calls("fl_audio", "build_kit") if not c["is_error"]]
    _check(calls, "fl_audio(action='build_kit') did not succeed")
    res = calls[-1]
    payload = res["payload"]
    if not _has_audio_extra() and not payload.get("ok"):
        return {"skipped_audio_extra": True}
    _check(payload.get("ok") is True, f"build_kit failed: {payload}")
    filled = payload.get("filled")
    filled_count = filled if isinstance(filled, int) else len(filled or [])
    _check(filled_count >= 5, f"expected >= 5 kit slots, got {filled_count}")
    preview = payload.get("preview") or {}
    _check(preview.get("path") and Path(str(preview["path"])).is_file(), f"preview WAV missing: {preview}")
    has_rich_media = ("audio" in res["content_types"]) or bool(payload.get("_media"))
    _check(has_rich_media, f"expected MCP audio media block or _media: types={res['content_types']}")
    return {"filled": filled_count, "content_types": res["content_types"]}


# 10. audio.stem_separation_and_loudness
def _setup_10_stems(ctx: TrajectoryContext) -> None:
    ctx.state["mix_wav"] = _synth_stereo_mix_wav(ctx.tmp / "stereo_mix.wav", seconds=2.0)
    ctx.state["stems_dir"] = ctx.tmp / "stems_out"


async def _off_10_stems(ctx: TrajectoryContext) -> None:
    mix_wav = str(ctx.state["mix_wav"])
    await ctx.call("fl_audio", {"action": "loudness_report", "args": {"path": mix_wav, "target_lufs": -14.0}})
    if _has_audio_extra():
        await ctx.call("fl_audio", {
            "action": "separate_stems",
            "args": {"path": mix_wav, "output_dir": str(ctx.state["stems_dir"]), "backend": "dsp"},
        })


def _ver_10_stems(ctx: TrajectoryContext) -> dict[str, Any]:
    lcalls = [c for c in ctx.find_calls("fl_audio", "loudness_report") if not c["is_error"]]
    _check(lcalls, "loudness_report was not called")
    if not _has_audio_extra():
        return {"skipped_audio_extra": True}
    lpay = lcalls[-1]["payload"]
    _check(math.isfinite(float(lpay.get("integrated_lufs", float("nan")))), f"non-finite LUFS: {lpay}")
    scalls = [c for c in ctx.find_calls("fl_audio", "separate_stems") if not c["is_error"]]
    _check(scalls and scalls[-1]["payload"].get("ok") is True, f"separate_stems failed: {scalls}")
    stems_dir: Path = ctx.state["stems_dir"]
    stem_files = [stems_dir / f"{s}.wav" for s in ("vocals", "drums", "bass", "other")]
    _check(all(p.is_file() for p in stem_files), f"missing stem WAVs in {stems_dir}")
    return {"integrated_lufs": round(float(lpay["integrated_lufs"]), 2), "stems": 4}


# 11. audio.vocal_sibilance_and_chain_plan
def _setup_11_vocal(ctx: TrajectoryContext) -> None:
    v_path, b_path = _synth_sibilant_vocal_and_beat(ctx.tmp / "vocal.wav", ctx.tmp / "beat.wav")
    ctx.state["vocal_wav"] = v_path
    ctx.state["beat_wav"] = b_path


async def _off_11_vocal(ctx: TrajectoryContext) -> None:
    await ctx.call("fl_mixer", {
        "action": "vocal_chain",
        "args": {
            "track": 3,
            "style": "modern_pop",
            "key": "A",
            "scale": "minor",
            "pitch_correction": True,
            "audio_path": str(ctx.state["vocal_wav"]),
            "dry_run": True,
        },
    })
    await ctx.call("fl_mixer", {
        "action": "vocal_balance",
        "args": {
            "vocal_audio_path": str(ctx.state["vocal_wav"]),
            "beat_audio_path": str(ctx.state["beat_wav"]),
            "style": "modern_pop",
        },
    })


def _ver_11_vocal(ctx: TrajectoryContext) -> dict[str, Any]:
    vchains = [c for c in ctx.find_calls("fl_mixer", "vocal_chain") if not c["is_error"]]
    vbals = [c for c in ctx.find_calls("fl_mixer", "vocal_balance") if not c["is_error"]]
    _check(vchains and vbals, "expected both vocal_chain and vocal_balance calls")
    if not _has_audio_extra():
        return {"skipped_audio_extra": True}
    vc = vchains[-1]["payload"]
    vb = vbals[-1]["payload"]
    _check(vc.get("ok") is True and vc.get("dry_run") is True, f"vocal_chain failed: {vc}")
    sib_hz = float((vc.get("sibilance") or {}).get("sibilance_peak_hz", 0.0))
    _check(6000.0 <= sib_hz <= 7600.0, f"expected sibilance peak near 6.8 kHz, got {sib_hz}")
    _check(any(s.get("plugin") == "Pitcher" for s in vc.get("chain") or []), "vocal chain missing Pitcher")
    _check(
        vb.get("ok") is True and vb.get("mode") == "offline_files"
        and math.isfinite(float(vb.get("recommended_vocal_fader_shift_db", float("nan")))),
        f"vocal_balance failed: {vb}",
    )
    return {"sibilance_peak_hz": round(sib_hz, 1), "shift_db": round(float(vb["recommended_vocal_fader_shift_db"]), 2)}


# 12. mixer.ears_pro_section_analysis_and_eq2_fit
def _setup_12_ears(ctx: TrajectoryContext) -> None:
    mix_wav, ref_wav = _synth_three_section_pair(ctx.tmp / "mix_3sec.wav", ctx.tmp / "ref_3sec.wav")
    ctx.state["mix_wav"] = mix_wav
    ctx.state["ref_wav"] = ref_wav


async def _off_12_ears(ctx: TrajectoryContext) -> None:
    await ctx.call("fl_mixer", {
        "action": "analyze_sections",
        "args": {
            "audio_path": str(ctx.state["mix_wav"]),
            "reference_path": str(ctx.state["ref_wav"]),
            "markers": [
                {"start_sec": 0.0, "name": "Intro"},
                {"start_sec": 2.0, "name": "Verse"},
                {"start_sec": 4.0, "name": "Drop"},
            ],
        },
    })
    await ctx.call("fl_mixer", {
        "action": "fit_eq2_master",
        "args": {
            "audio_path": str(ctx.state["mix_wav"]),
            "target": str(ctx.state["ref_wav"]),
            "apply": False,
        },
    })


def _ver_12_ears(ctx: TrajectoryContext) -> dict[str, Any]:
    secs = [c for c in ctx.find_calls("fl_mixer", "analyze_sections") if not c["is_error"]]
    fits = [c for c in ctx.find_calls("fl_mixer", "fit_eq2_master") if not c["is_error"]]
    _check(secs and fits, "expected both analyze_sections and fit_eq2_master calls")
    if not _has_audio_extra():
        return {"skipped_audio_extra": True}
    sp = secs[-1]["payload"]
    fp = fits[-1]["payload"]
    _check(sp.get("ok") is not False and len(sp.get("sections") or []) == 3, f"expected 3 sections: {sp}")
    intro_lufs = float(sp["sections"][0]["integrated_lufs"])
    drop_lufs = float(sp["sections"][2]["integrated_lufs"])
    _check(drop_lufs > intro_lufs + 3.0, f"expected Drop ({drop_lufs}) louder than Intro ({intro_lufs})")
    _check(fp.get("ok") is not False and "eq" in fp and "limiter" in fp, f"fit_eq2_master plan invalid: {fp}")
    return {"sections": len(sp["sections"]), "drop_vs_intro_db": round(drop_lufs - intro_lufs, 2)}


# 13. mixer.bulk_redos_and_validation_recovery
async def _off_13_redos_recovery(ctx: TrajectoryContext) -> None:
    await ctx.call(
        "fl_mixer",
        {"action": "bulk", "args": {"action": "mute", "name_pattern": "(a+)+$"}},
        expected_error=True,
    )
    await ctx.call(
        "fl_mixer",
        {"action": "mute", "args": {"track": "not-an-int"}},
        expected_error=True,
    )
    await ctx.call("fl_mixer", {
        "action": "bulk",
        "args": {"action": "mute", "name_pattern": "^Drum", "enabled": True, "dry_run": True},
    })
    await ctx.call("fl_mixer", {
        "action": "mute",
        "args": {"track": 1, "muted": True},
    })


def _ver_13_redos_recovery(ctx: TrajectoryContext) -> dict[str, Any]:
    bulk_calls = ctx.find_calls("fl_mixer", "bulk")
    redos_blocked = [c for c in bulk_calls if c["is_error"] and "unsafe repetition" in c["text"].casefold()]
    bulk_ok = [c for c in bulk_calls if not c["is_error"] and c["payload"].get("ok") is True]
    _check(redos_blocked, "ReDoS pattern '(a+)+$' was not blocked")
    _check(bulk_ok, "recovered fl_mixer(action='bulk') call did not succeed")

    mute_calls = ctx.find_calls("fl_mixer", "mute")
    val_healed = [
        c for c in mute_calls
        if c["is_error"] and "Expected args for fl_mixer(action='mute'): required=[track: int]" in c["text"]
    ]
    mute_ok = [c for c in mute_calls if not c["is_error"] and c["payload"].get("is_muted") is True]
    _check(val_healed, "self-healing ValidationError hint missing on fl_mixer(action='mute')")
    _check(mute_ok, "recovered fl_mixer(action='mute') call did not succeed")
    return {"redos_blocked": True, "self_healed": True, "matched_bulk": len(bulk_ok[-1]["payload"].get("matched") or [])}


# 14. live_mock.transport_patterns_channels_workflow
async def _off_14_live_mock(ctx: TrajectoryContext) -> None:
    await ctx.call("fl_transport", {"action": "set_tempo", "args": {"bpm": 134.0}})
    await ctx.call("fl_transport", {"action": "status", "args": {}})
    _, created = await ctx.call("fl_patterns", {"action": "create", "args": {"name": "Drill Hook"}})
    new_idx = int(created["index"])
    await ctx.call("fl_patterns", {"action": "select", "args": {"index": new_idx}})
    await ctx.call("fl_patterns", {"action": "list", "args": {}})
    await ctx.call("fl_channels", {
        "action": "set_step_sequence",
        "args": {"index": 0, "steps": [1, 0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0]},
    })
    await ctx.call("fl_channels", {"action": "route_to_mixer", "args": {"index": 0, "mixer_track": 1}})
    await ctx.call("fl_channels", {"action": "all", "args": {}})
    await ctx.call("fl_playlist", {"action": "set_track_name", "args": {"track": 1, "name": "Drums"}})
    await ctx.call("fl_playlist", {"action": "add_marker", "args": {"position_bars": 1.0, "name": "Intro"}})
    await ctx.call("fl_playlist", {"action": "list_markers", "args": {}})


def _ver_14_live_mock(ctx: TrajectoryContext) -> dict[str, Any]:
    assert ctx.mock_bridge is not None
    _check(abs(ctx.mock_bridge.tempo - 134.0) < 0.01, f"tempo not updated: {ctx.mock_bridge.tempo}")
    _check(any(p["name"] == "Drill Hook" for p in ctx.mock_bridge.patterns.values()), "pattern 'Drill Hook' missing")
    _check(ctx.mock_bridge.channels[0]["fx_track"] == 1, "channel 0 not routed to mixer track 1")
    _check(ctx.mock_bridge.playlist_tracks[1]["name"] == "Drums", "playlist track 1 not named Drums")
    _check(any(m["name"] == "Intro" for m in ctx.mock_bridge.markers), "playlist marker 'Intro' missing")
    for r in ("fl_transport", "fl_patterns", "fl_channels", "fl_playlist"):
        _check(any(not c["is_error"] for c in ctx.find_calls(r)), f"router {r} was not exercised")
    return {"bpm": ctx.mock_bridge.tempo, "patterns": len(ctx.mock_bridge.patterns), "markers": len(ctx.mock_bridge.markers)}


# 15. live_mock.plugins_and_fsc_score_workflow
def _setup_15_plugins_fsc(ctx: TrajectoryContext) -> None:
    fx_fst = (
        ctx.tmp / "_user_data" / "FL Studio" / "Presets" / "Plugin database"
        / "Effects" / "Filter" / "Fruity Parametric EQ 2.fst"
    )
    fx_fst.parent.mkdir(parents=True, exist_ok=True)
    fx_fst.write_bytes(b"fst")
    ctx.state["fsc_path"] = ctx.tmp / "hook_riff.fsc"


async def _off_15_plugins_fsc(ctx: TrajectoryContext) -> None:
    await ctx.call("fl_plugins", {"action": "search", "args": {"query": "eq", "kind": "effect"}})
    await ctx.call("fl_plugins", {"action": "name", "args": {"index": 0}})
    _, found = await ctx.call("fl_plugins", {"action": "find_param", "args": {"index": 0, "name_contains": "Cutoff"}})
    pid = int(found["matches"][0]["idx"])
    await ctx.call("fl_plugins", {"action": "set_param", "args": {"index": 0, "param": pid, "value": 0.72}})
    await ctx.call("fl_plugins", {"action": "get_param", "args": {"index": 0, "param": pid}})
    fsc_path = str(ctx.state["fsc_path"])
    await ctx.call("fl_piano_roll", {
        "action": "export_fsc",
        "args": {
            "output_path": fsc_path,
            "notes": [
                {"midi": 60, "time_bars": 0.0, "duration_bars": 0.5, "velocity": 0.85},
                {"midi": 67, "time_bars": 0.5, "duration_bars": 0.5, "velocity": 0.90},
            ],
        },
    })
    await ctx.call("fl_piano_roll", {"action": "import_fsc", "args": {"path": fsc_path}})


def _ver_15_plugins_fsc(ctx: TrajectoryContext) -> dict[str, Any]:
    searches = [c for c in ctx.find_calls("fl_plugins", "search") if not c["is_error"]]
    _check(searches and searches[-1]["payload"].get("count", 0) >= 1, "fl_plugins search returned no results")
    gets = [c for c in ctx.find_calls("fl_plugins", "get_param") if not c["is_error"]]
    _check(gets and abs(float(gets[-1]["payload"].get("value", 0.0)) - 0.72) < 1e-3, f"plugin param readback mismatch: {gets}")
    fsc: Path = ctx.state["fsc_path"]
    _check(fsc.is_file(), ".fsc score file not written")
    imps = [c for c in ctx.find_calls("fl_piano_roll", "import_fsc") if not c["is_error"]]
    _check(imps and imps[-1]["payload"].get("ok") is True, "import_fsc failed")
    midis = [n["midi"] for n in imps[-1]["payload"].get("notes") or []]
    _check(midis == [60, 67], f"FSC roundtrip notes mismatch: {midis}")
    return {"plugin_cutoff": gets[-1]["payload"]["value"], "fsc_midis": midis}


# 16. ux.session_console_takes_and_jobs
def _setup_16_ux_console(ctx: TrajectoryContext) -> None:
    from .. import flp_builder, job_manager

    proj = ctx.tmp / "console_session.flp"
    flp_builder.build_flp(proj, tempo=132.0, title="Console Session", dry_run=False)
    ctx.state["proj"] = proj
    chords, _, _ = _drill_chords_and_kicks()
    ctx.state["chords"] = chords

    started = threading.Event()
    ctx.state["job_started"] = started

    def _slow_job(job: job_manager.JobContext) -> dict[str, Any]:
        job.report_progress(0.2, "analyzing stems")
        started.set()
        job.wait_cancelled(15.0)
        job.check_cancelled()
        return {"ok": True}

    mgr = job_manager.get_job_manager()
    snap = mgr.submit("stems", _slow_job, label="Background Stems Eval")
    started.wait(5.0)
    ctx.state["job_id"] = snap["job_id"]


async def _off_16_ux_console(ctx: TrajectoryContext) -> None:
    proj = str(ctx.state["proj"])
    _, var = await ctx.call("fl_compose", {
        "action": "compose_variations",
        "args": {
            "role": "bass_locked",
            "count": 3,
            "source_notes": ctx.state["chords"],
            "bars": 4,
            "dry_run": True,
        },
    })
    takes = var["takes"]
    await ctx.call("fl_project", {"action": "take_list", "args": {"include_resolved": False}})
    await ctx.call("fl_project", {"action": "take_discard", "args": {"take_id": takes[2]["take_id"]}})
    await ctx.call("fl_project", {
        "action": "take_keep",
        "args": {"take_id": takes[0]["take_id"], "discard_others": True, "flp_path": proj},
    })
    _, jlist = await ctx.call("fl_project", {"action": "job_list", "args": {"include_finished": True}})
    target_job = ctx.state.get("job_id") or (jlist["jobs"][0]["job_id"] if jlist.get("jobs") else "")
    await ctx.call("fl_project", {"action": "job_cancel", "args": {"job_id": target_job}})
    await ctx.call("fl_project", {
        "action": "session_console",
        "args": {"project_path": proj, "include_html": True},
    })


def _ver_16_ux_console(ctx: TrajectoryContext) -> dict[str, Any]:
    from .. import job_manager

    discards = [c for c in ctx.find_calls("fl_project", "take_discard") if not c["is_error"]]
    keeps = [c for c in ctx.find_calls("fl_project", "take_keep") if not c["is_error"]]
    _check(discards and discards[-1]["payload"].get("ok") is True, "take_discard failed")
    _check(keeps and keeps[-1]["payload"].get("ok") is True, "take_keep failed")
    cancels = [c for c in ctx.find_calls("fl_project", "job_cancel") if not c["is_error"]]
    _check(cancels and cancels[-1]["payload"].get("ok") is True, f"job_cancel failed: {cancels}")
    final_job = job_manager.get_job_manager().result(ctx.state["job_id"], wait_sec=5.0)
    _check(final_job.get("status") == job_manager.CANCELLED, f"job not cancelled: {final_job}")
    consoles = [c for c in ctx.find_calls("fl_project", "session_console") if not c["is_error"]]
    _check(consoles, "session_console not called")
    sc = consoles[-1]["payload"]
    _check(sc.get("ok") is True and sc.get("resource_uri") == "ui://flmcp/session-console", f"bad console state: {sc}")
    html = str(sc.get("html") or "")
    _check("default-src 'none'" in html and "flmcp-initial-state" in html, "console HTML missing CSP or state")
    return {"takes_kept": keeps[-1]["payload"]["take"]["take_id"], "job_status": final_job["status"], "html_bytes": len(html)}
