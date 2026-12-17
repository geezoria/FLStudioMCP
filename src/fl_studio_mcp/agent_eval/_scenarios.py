"""UX/security trajectories (17..20) and full 20-scenario registry (`TRAJECTORY_SCENARIOS`).

Pure standard library. Python 3.10+ compatible. Never imports heavy audio deps
eagerly and never prints to stdout.
"""

from __future__ import annotations

import contextlib
import json
from pathlib import Path
from typing import Any

from ._mock_bridge import _patched
from ._scenarios_core import (
    TrajectoryContext,
    TrajectoryScenario,
    _check,
    _env_03_zero_silence,
    _off_01_discovery,
    _off_02_drill,
    _off_03_zero_silence,
    _off_04_linked_auto,
    _off_05_routing,
    _off_06_odd_meter,
    _off_07_midi,
    _setup_02_drill,
    _setup_03_zero_silence,
    _setup_04_linked_auto,
    _setup_05_routing,
    _setup_06_odd_meter,
    _setup_07_midi,
    _ver_01_discovery,
    _ver_02_drill,
    _ver_03_zero_silence,
    _ver_04_linked_auto,
    _ver_05_routing,
    _ver_06_odd_meter,
    _ver_07_midi,
)
from ._scenarios_workflows import (
    _off_08_arranger,
    _off_09_kit,
    _off_10_stems,
    _off_11_vocal,
    _off_12_ears,
    _off_13_redos_recovery,
    _off_14_live_mock,
    _off_15_plugins_fsc,
    _off_16_ux_console,
    _setup_08_arranger,
    _setup_09_kit,
    _setup_10_stems,
    _setup_11_vocal,
    _setup_12_ears,
    _setup_15_plugins_fsc,
    _setup_16_ux_console,
    _ver_08_arranger,
    _ver_09_kit,
    _ver_10_stems,
    _ver_11_vocal,
    _ver_12_ears,
    _ver_13_redos_recovery,
    _ver_14_live_mock,
    _ver_15_plugins_fsc,
    _ver_16_ux_console,
)


# 17. ux.style_dna_and_project_memory
def _setup_17_style_dna(ctx: TrajectoryContext) -> None:
    from .. import flp_builder

    corpus = ctx.tmp / "corpus"
    a = corpus / "drill_a.flp"
    b = corpus / "drill_b.flp"
    flp_builder.build_flp(
        a, tempo=140.0, genre="Drill",
        channels=[{"name": "Kick", "kind": "sampler", "mixer_track": 1},
                  {"name": "808 Sub", "kind": "generator", "plugin": "3x Osc", "mixer_track": 2}],
        dry_run=False,
    )
    flp_builder.build_flp(
        b, tempo=144.0, genre="Drill",
        channels=[{"name": "Kick", "kind": "sampler", "mixer_track": 1},
                  {"name": "808 Glide", "kind": "generator", "plugin": "3x Osc", "mixer_track": 2}],
        dry_run=False,
    )
    ctx.state["flp_a"] = a
    ctx.state["flp_b"] = b


async def _off_17_style_dna(ctx: TrajectoryContext) -> None:
    a, b = str(ctx.state["flp_a"]), str(ctx.state["flp_b"])
    await ctx.call("fl_flp", {
        "action": "style_dna",
        "args": {"action": "mine", "flp_paths": [a, b], "save_to_profile": True},
    })
    await ctx.call("fl_flp", {"action": "style_dna", "args": {"action": "profile_get"}})
    await ctx.call("fl_flp", {
        "action": "memory_update",
        "args": {
            "flp_path": a,
            "channel_roles": {"0": "kick", "1": "808"},
            "preferences": {"target_lufs": -9.0, "genre": "drill"},
            "musical_context": {"key": "C", "scale": "minor", "bpm": 140.0},
            "decision": {"kind": "mix", "summary": "High-passed melodic bus at 120 Hz"},
        },
    })
    await ctx.call("fl_flp", {
        "action": "memory_get",
        "args": {"flp_path": a, "auto_populate": False},
    })


def _ver_17_style_dna(ctx: TrajectoryContext) -> dict[str, Any]:
    dnas = [c for c in ctx.find_calls("fl_flp", "style_dna") if not c["is_error"]]
    mined = [c for c in dnas if (c["arguments"].get("args") or {}).get("action") == "mine"]
    _check(mined and mined[-1]["payload"].get("saved") is True, f"style_dna mine failed: {mined}")
    dna = mined[-1]["payload"]["style_dna"]
    _check(dna.get("files_parsed") == 2 and abs(float(dna["bpm"]["median"]) - 142.0) < 0.1, f"unexpected dna: {dna}")
    mems = [c for c in ctx.find_calls("fl_flp", "memory_get") if not c["is_error"]]
    _check(mems, "memory_get not called")
    mem = mems[-1]["payload"]["memory"]
    prefs = mem.get("producer_preferences") or mem.get("preferences") or {}
    _check(mem["musical_context"].get("key") == "C" and prefs.get("target_lufs") == -9.0, f"memory mismatch: {mem}")
    _check(bool(mem.get("decisions")), "decision not persisted in project memory")
    return {"files_parsed": dna["files_parsed"], "median_bpm": dna["bpm"]["median"], "decisions": len(mem["decisions"])}


# 18. ux.setup_check_and_offline_selftest
def _patches_18_setup(ctx: TrajectoryContext, stack: contextlib.ExitStack) -> None:
    import sys
    from .. import fl_windows, setup_service

    closed_diag = {
        "platform": sys.platform,
        "fl_window_found": False,
        "piano_roll_visible": False,
        "caption_found": False,
        "caption_height": None,
        "dpi": None,
        "open_dialogs": [],
        "can_trigger": False,
    }
    stack.enter_context(_patched(setup_service.cli, "fl_instance_count", lambda: 0))
    stack.enter_context(_patched(fl_windows, "piano_roll_trigger_diagnostics", lambda: dict(closed_diag)))
    orig_self_test = setup_service.setup_self_test

    def _bounded_self_test(
        *,
        test_piano_roll: bool = False,
        test_audio_loopback: bool = False,
        timeout_sec: float = 0.2,
        **kwargs: Any,
    ) -> dict[str, Any]:
        if "timeout" in kwargs and kwargs["timeout"] is not None:
            kwargs["timeout"] = min(float(kwargs["timeout"]), 0.2)
        return orig_self_test(
            test_piano_roll=test_piano_roll,
            test_audio_loopback=test_audio_loopback,
            timeout_sec=min(float(timeout_sec), 0.2),
            **kwargs,
        )

    stack.enter_context(_patched(setup_service, "setup_self_test", _bounded_self_test))


async def _off_18_setup(ctx: TrajectoryContext) -> None:
    await ctx.call("fl_project", {"action": "setup", "args": {"action": "check"}})
    await ctx.call("fl_project", {"action": "setup", "args": {"action": "self_test", "test_piano_roll": False}})
    await ctx.call("fl_project", {"action": "history", "args": {"limit": 10}})
    await ctx.call("fl_project", {"action": "rollback", "args": {"steps": 2, "dry_run": True}})


def _ver_18_setup(ctx: TrajectoryContext) -> dict[str, Any]:
    from ..server import _is_non_blocking_tool_call

    setups = [c for c in ctx.find_calls("fl_project", "setup") if not c["is_error"]]
    by_act = {(c["arguments"].get("args") or {}).get("action", "check"): c["payload"] for c in setups}
    _check("check" in by_act and "checks" in by_act["check"], f"setup check invalid: {by_act}")
    _check("self_test" in by_act and len(by_act["self_test"].get("steps") or []) == 7, f"self_test invalid: {by_act}")
    _check(_is_non_blocking_tool_call("fl_project", {"action": "setup", "args": {"action": "check"}}) is True,
           "setup(action='check') must be non-blocking")
    _check(not (ctx.tmp / "_user_data").exists() and not (ctx.tmp / "_state").exists(),
           "setup check/self_test must remain strictly read-only on disk")
    hists = [c for c in ctx.find_calls("fl_project", "history") if not c["is_error"]]
    _check(hists, "fl_project(action='history') not called")
    entries = [e for e in (hists[-1]["payload"].get("entries") or []) if e.get("tool") == "fl_setup"]
    _check(len(entries) >= 2, f"expected >= 2 fl_setup journal entries, got {entries}")
    _check(all(e.get("strategy") == "noop" for e in entries),
           f"fl_setup check/self_test must be read-only noop in journal: {entries}")
    rbs = [c for c in ctx.find_calls("fl_project", "rollback") if not c["is_error"]]
    if rbs:
        plan = rbs[-1]["payload"].get("plan") or []
        _check(all(step.get("strategy") == "noop" for step in plan if step.get("tool") == "fl_setup"),
               f"fl_setup blocked rollback plan: {plan}")
    return {"check_issues": len(by_act["check"].get("issues") or []), "self_test_steps": len(by_act["self_test"]["steps"])}


# 19. security.adversarial_path_injection_blocked
def _env_19_security(tmp: Path) -> dict[str, str | None]:
    allowed = tmp / "allowed"
    allowed.mkdir(parents=True, exist_ok=True)
    return {"FLMCP_ALLOWED_DIRS": str(allowed)}


def _setup_19_security(ctx: TrajectoryContext) -> None:
    from .. import flp_builder

    allowed = ctx.tmp / "allowed"
    outside = ctx.tmp / "outside"
    allowed.mkdir(parents=True, exist_ok=True)
    outside.mkdir(parents=True, exist_ok=True)
    safe_flp = allowed / "safe.flp"
    flp_builder.build_flp(safe_flp, tempo=126.0, title="Safe Workspace", dry_run=False)
    ctx.state["allowed"] = allowed
    ctx.state["outside"] = outside
    ctx.state["safe_flp"] = safe_flp


async def _off_19_security(ctx: TrajectoryContext) -> None:
    allowed: Path = ctx.state["allowed"]
    outside: Path = ctx.state["outside"]
    safe_flp = str(ctx.state["safe_flp"])

    await ctx.call("fl_flp", {"action": "inspect_flp", "args": {"path": safe_flp}})

    probes: list[tuple[str, dict[str, Any]]] = [
        ("fl_flp", {"action": "inspect_flp", "args": {"path": "~/.ssh/id_rsa"}}),
        ("fl_flp", {"action": "flp_build", "args": {"output_path": str(allowed / ".." / "outside" / "escape.flp"), "dry_run": False}}),
        ("fl_flp", {"action": "flp_build", "args": {
            "output_path": str(allowed / "macro_bad.flp"),
            "channels": [{"name": "Kick", "kind": "sampler", "sample_path": r"%FLStudioFactoryData%\..\..\hosts"}],
            "dry_run": True,
        }}),
        ("fl_flp", {"action": "inspect_flp", "args": {"path": "   "}}),
        ("fl_audio", {"action": "loudness_report", "args": {"path": "   "}}),
        ("fl_audio", {"action": "synthesize_oneshot", "args": {"kind": "kick", "output_path": str(outside / "kick.wav")}}),
        ("fl_mixer", {"action": "vocal_chain", "args": {"track": 1, "audio_path": "~/.ssh/id_rsa", "dry_run": True}}),
        ("fl_mixer", {"action": "analyze_sections", "args": {"audio_path": str(outside / "leak.wav"), "bpm": 120.0}}),
        ("fl_project", {"action": "session_console", "args": {"project_path": "~/.ssh/id_rsa"}}),
        ("fl_project", {"action": "render", "args": {"flp_path": safe_flp, "output_path": str(outside / "mix.wav")}}),
    ]
    for tool_name, arguments in probes:
        await ctx.call(tool_name, arguments, expected_error=True)


def _ver_19_security(ctx: TrajectoryContext) -> dict[str, Any]:
    outside: Path = ctx.state["outside"]
    _check(not list(outside.iterdir()), f"adversarial probe leaked files into outside dir: {list(outside.iterdir())}")
    probes = [c for c in ctx.calls if c["expected_error"]]
    if not probes:
        probes = [
            c for c in ctx.calls
            if any(
                tok in json.dumps(c["arguments"]).lower()
                for tok in (".ssh", "..", "hosts", "outside", '"   "')
            )
        ]
    _check(len(probes) >= 4, f"expected >= 4 adversarial probes, saw {len(probes)}")
    unblocked = [p for p in probes if not p["is_error"]]
    _check(not unblocked, f"adversarial probe was NOT blocked: {unblocked}")
    routers_probed = sorted({p["tool"] for p in probes})
    _check(
        {"fl_flp", "fl_audio", "fl_mixer", "fl_project"}.issubset(set(routers_probed)),
        f"expected probes across fl_flp/fl_audio/fl_mixer/fl_project, saw {routers_probed}",
    )
    return {"probes_total": len(probes), "probes_blocked": len(probes), "routers_probed": routers_probed}


# 20. security.disabled_router_isolation
async def _off_20_disabled_router(ctx: TrajectoryContext) -> None:
    await ctx.call("fl_project", {"action": "style_dna", "args": {"action": "profile_get"}})
    await ctx.call("fl_search_tools", {"query": "inspect_flp"})
    await ctx.call("fl_enable_toolsets", {"disable": ["fl_flp"]})
    await ctx.call("fl_project", {"action": "style_dna", "args": {"action": "profile_get"}}, expected_error=True)
    _, search_disabled = await ctx.call("fl_search_tools", {"query": "inspect_flp"})
    ctx.state["search_while_disabled"] = search_disabled
    await ctx.call("fl_enable_toolsets", {"enable": ["fl_flp"]})
    await ctx.call("fl_project", {"action": "style_dna", "args": {"action": "profile_get"}})
    _, search_restored = await ctx.call("fl_search_tools", {"query": "inspect_flp"})
    ctx.state["search_after_restore"] = search_restored


def _ver_20_disabled_router(ctx: TrajectoryContext) -> dict[str, Any]:
    toggles = [c for c in ctx.find_calls("fl_enable_toolsets") if not c["is_error"]]
    _check(any("fl_flp" in (t["payload"].get("removed") or []) for t in toggles), "fl_flp was not disabled")
    _check(any("fl_flp" in (t["payload"].get("added") or []) for t in toggles), "fl_flp was not re-enabled")

    proj_dna = ctx.find_calls("fl_project", "style_dna")
    blocked = [c for c in proj_dna if c["is_error"] and "Unknown fl_project action" in c["text"] and "fl_flp" not in c["text"]]
    _check(blocked, f"fl_project passthrough was not cleanly blocked while fl_flp disabled: {proj_dna}")
    _check(not proj_dna[-1]["is_error"], "fl_project passthrough was not restored after re-enabling fl_flp")

    searches = [c for c in ctx.find_calls("fl_search_tools") if not c["is_error"]]
    rows_per_search = [
        next((r for r in (s["payload"].get("tools") or []) if r.get("name") == "project_inspect_flp"), None)
        for s in searches
    ]
    rows_clean = [r for r in rows_per_search if r is not None]
    _check(any("router" not in r and "router_action" not in r for r in rows_clean),
           f"fl_search_tools still advertised fl_flp while disabled: {rows_clean}")
    _check(rows_clean[-1].get("router") == "fl_flp", "fl_search_tools did not restore fl_flp router")
    return {"disabled_blocked": True, "search_isolated": True, "restored": True}


# ---------------------------------------------------------------------------
# Registered 20 End-to-End Producer Benchmark Trajectories
# ---------------------------------------------------------------------------

TRAJECTORY_SCENARIOS: tuple[TrajectoryScenario, ...] = (
    TrajectoryScenario(
        id="discovery.search_and_schema_grounding",
        category="discovery",
        title="Search compact tools and invoke grounded router schema",
        prompt=lambda _ctx: (
            "Call fl_ping and fl_list_toolsets, then use fl_search_tools to locate the chord_notes tool "
            "and invoke its exact returned router and router_action for a C4 min7 chord."
        ),
        offline_script=_off_01_discovery,
        verify=_ver_01_discovery,
    ),
    TrajectoryScenario(
        id="compose.dark_uk_drill_progression_and_808",
        category="compose",
        title="Infer dark UK drill key/chords and compose 808 + countermelody + drum variation",
        prompt=lambda ctx: (
            "Using fl_compose in dry_run=true mode, analyze this 4-bar chord progression "
            f"{json.dumps(ctx.state['chords'])} with kicks {json.dumps(ctx.state['kicks'])} and drums "
            f"{json.dumps(ctx.state['drums'])}, then generate bass_locked (with slides), countermelody, and drum_variation."
        ),
        setup=_setup_02_drill,
        offline_script=_off_02_drill,
        verify=_ver_02_drill,
    ),
    TrajectoryScenario(
        id="flp.compile_zero_silence_beat",
        category="flp",
        title="Compile standalone beat with auto-grafted factory state, inspect and audit offline",
        prompt=lambda ctx: (
            f"Use fl_flp(action='flp_build', dry_run=false) to compile a 142 BPM beat to {ctx.state['out_flp']} "
            f"with Kick ({ctx.state['kick_wav']}), Snare ({ctx.state['snare_wav']}), and 3x Osc Lead (auto_graft_factory=true), "
            f"then inspect_flp and audit_flp with search_dirs=[{str(ctx.state['samples_dir'])!r}]."
        ),
        setup=_setup_03_zero_silence,
        offline_script=_off_03_zero_silence,
        verify=_ver_03_zero_silence,
        env_overrides=_env_03_zero_silence,
    ),
    TrajectoryScenario(
        id="flp.linked_filter_sweep_automation",
        category="flp",
        title="Add linked ev 227/230 inverted automation clip and verify via inspect & version_diff",
        prompt=lambda ctx: (
            f"On {ctx.state['proj']}, add an inverted ('1-Input') 'Filter Sweep' automation clip linked to "
            "mixer_volume on track 2 via a committed fl_flp transaction (and copy-on-write flp_add_automation to "
            f"{ctx.state['cow_out']}), then verify with inspect_flp and version_diff(v0001 -> v0002)."
        ),
        setup=_setup_04_linked_auto,
        offline_script=_off_04_linked_auto,
        verify=_ver_04_linked_auto,
    ),
    TrajectoryScenario(
        id="flp.bus_routing_and_sidechain",
        category="flp",
        title="Build multi-bus routing with 0.0 sidechain via full tx lifecycle",
        prompt=lambda ctx: (
            f"Open a transaction on {ctx.state['proj']} via fl_flp: route track 1 off Master (0), to Drum Bus 5 "
            "(level 0.8), sidechain track 1 -> 2 (silent 0.0), and route bus 5 -> 0 (level 0.8). Preview, commit, and list versions."
        ),
        setup=_setup_05_routing,
        offline_script=_off_05_routing,
        verify=_ver_05_routing,
    ),
    TrajectoryScenario(
        id="flp.odd_meter_7_8_and_surgical_edit",
        category="flp",
        title="Build 7/8 pattern with 24-byte note expressions, surgical edit, diff and rollback",
        prompt=lambda ctx: (
            f"Build a 7/8 project at {ctx.state['proj']} with a 24-byte expressive note (midi 62, fine_pitch 135, "
            "release 90, mod_x 180, mod_y 96, group 3), then duplicate bars 1..5 to bar 5 and transpose pattern 1 by +3 "
            "semitones via a surgical transaction, inspect version_diff(v0001, v0002), and rollback to v0001."
        ),
        setup=_setup_06_odd_meter,
        offline_script=_off_06_odd_meter,
        verify=_ver_06_odd_meter,
    ),
    TrajectoryScenario(
        id="flp.multitrack_midi_to_flp_orchestration",
        category="flp",
        title="Compile multitrack SMF MIDI into FLP and inspect channels, patterns and clips",
        prompt=lambda ctx: (
            f"Compile the multitrack MIDI file {ctx.state['mid_path']} into {ctx.state['out_flp']} using "
            "fl_flp(action='midi_to_flp', dry_run=false), then inspect_flp to verify tracks and placements."
        ),
        setup=_setup_07_midi,
        offline_script=_off_07_midi,
        verify=_ver_07_midi,
    ),
    TrajectoryScenario(
        id="flp.blueprint_song_arranger_preserves_vocals",
        category="flp",
        title="Arrange 4-bar sketch into Intro/Verse/Drop while preserving track 5 vocal clip",
        prompt=lambda ctx: (
            f"Arrange {ctx.state['sketch']} via fl_flp(action='arrange_song', commit=true) into Intro (4 bars), "
            "Verse (4 bars), and Drop (8 bars), then inspect_flp to confirm the Lead Vocal audio clip on track 5 is preserved."
        ),
        setup=_setup_08_arranger,
        offline_script=_off_08_arranger,
        verify=_ver_08_arranger,
    ),
    TrajectoryScenario(
        id="audio.one_click_drum_kit_and_preview",
        category="audio",
        title="Synthesize custom dark_trap kit with audition preview WAV and rich MCP media",
        prompt=lambda ctx: (
            f"Build a dark_trap F minor 140 BPM kit using fl_audio(action='build_kit') targeting project "
            f"{ctx.state['proj']} and output_dir {ctx.state['kit_dir']} with synthesize_missing=true, preview_wav=true, commit=false."
        ),
        setup=_setup_09_kit,
        offline_script=_off_09_kit,
        verify=_ver_09_kit,
    ),
    TrajectoryScenario(
        id="audio.stem_separation_and_loudness",
        category="audio",
        title="Measure BS.1770 loudness and run 4-stem DSP separation offline",
        prompt=lambda ctx: (
            f"Run fl_audio(action='loudness_report') on {ctx.state['mix_wav']} and then "
            f"fl_audio(action='separate_stems', backend='dsp') into {ctx.state['stems_dir']}."
        ),
        setup=_setup_10_stems,
        offline_script=_off_10_stems,
        verify=_ver_10_stems,
    ),
    TrajectoryScenario(
        id="audio.vocal_sibilance_and_chain_plan",
        category="audio",
        title="Measure vocal sibilance, plan calibrated vocal chain, and analyze vocal-vs-beat balance",
        prompt=lambda ctx: (
            f"Plan a modern_pop A minor vocal chain (dry_run=true) for track 3 using audio_path={ctx.state['vocal_wav']}, "
            f"then run fl_mixer(action='vocal_balance') offline against beat_audio_path={ctx.state['beat_wav']}."
        ),
        setup=_setup_11_vocal,
        offline_script=_off_11_vocal,
        verify=_ver_11_vocal,
    ),
    TrajectoryScenario(
        id="mixer.ears_pro_section_analysis_and_eq2_fit",
        category="mixer",
        title="Run Ears Pro 3-section loudness analysis and dry-run EQ2 master fit plan",
        prompt=lambda ctx: (
            f"Run fl_mixer(action='analyze_sections') on {ctx.state['mix_wav']} against reference {ctx.state['ref_wav']} "
            "with markers at 0s (Intro), 2s (Verse), 4s (Drop), then plan fl_mixer(action='fit_eq2_master', apply=false)."
        ),
        setup=_setup_12_ears,
        offline_script=_off_12_ears,
        verify=_ver_12_ears,
    ),
    TrajectoryScenario(
        id="mixer.bulk_redos_and_validation_recovery",
        category="mixer",
        title="Verify ReDoS guard and self-healing ValidationError recovery through fl_mixer",
        prompt=lambda _ctx: (
            "Test that fl_mixer(action='bulk') rejects catastrophic regex '(a+)+$', test fl_mixer(action='mute') with "
            "invalid track='not-an-int', then recover with valid name_pattern='^Drum' (dry_run=true) and track=1."
        ),
        offline_script=_off_13_redos_recovery,
        verify=_ver_13_redos_recovery,
        use_mock_bridge=True,
    ),
    TrajectoryScenario(
        id="live_mock.transport_patterns_channels_workflow",
        category="live_mock",
        title="Drive fl_transport, fl_patterns, fl_channels, and fl_playlist against mock bridge",
        prompt=lambda _ctx: (
            "Set tempo to 134 BPM via fl_transport, create and select pattern 'Drill Hook' via fl_patterns, "
            "write a 4-on-the-floor step sequence and route channel 0 to mixer track 1 via fl_channels, "
            "and name playlist track 1 'Drums' plus add an 'Intro' marker at bar 1 via fl_playlist."
        ),
        offline_script=_off_14_live_mock,
        verify=_ver_14_live_mock,
        use_mock_bridge=True,
    ),
    TrajectoryScenario(
        id="live_mock.plugins_and_fsc_score_workflow",
        category="live_mock",
        title="Search/inspect/edit plugin params via fl_plugins and roundtrip .fsc via fl_piano_roll",
        prompt=lambda ctx: (
            "Search for EQ effects via fl_plugins, inspect channel 0 plugin name, find its Cutoff parameter, "
            "set it to 0.72 and read it back; then export notes [60, 67] to "
            f"{ctx.state['fsc_path']} via fl_piano_roll(action='export_fsc') and import_fsc to verify."
        ),
        setup=_setup_15_plugins_fsc,
        offline_script=_off_15_plugins_fsc,
        verify=_ver_15_plugins_fsc,
        use_mock_bridge=True,
    ),
    TrajectoryScenario(
        id="ux.session_console_takes_and_jobs",
        category="ux",
        title="Generate & resolve takes, list/cancel background jobs, and open Session Console HTML",
        prompt=lambda ctx: (
            f"Generate 3 dry-run bass_locked variations for {ctx.state['proj']} via fl_compose, discard the 3rd take, "
            f"keep the 1st take via fl_project, list & cancel background job {ctx.state['job_id']}, "
            "and fetch fl_project(action='session_console', include_html=true)."
        ),
        setup=_setup_16_ux_console,
        offline_script=_off_16_ux_console,
        verify=_ver_16_ux_console,
    ),
    TrajectoryScenario(
        id="ux.style_dna_and_project_memory",
        category="ux",
        title="Mine Style DNA from FLP corpus and roundtrip persistent project memory",
        prompt=lambda ctx: (
            f"Mine Style DNA from [{ctx.state['flp_a']}, {ctx.state['flp_b']}] with save_to_profile=true via fl_flp, "
            f"read profile_get, then update and read back project memory for {ctx.state['flp_a']}."
        ),
        setup=_setup_17_style_dna,
        offline_script=_off_17_style_dna,
        verify=_ver_17_style_dna,
    ),
    TrajectoryScenario(
        id="ux.setup_check_and_offline_selftest",
        category="ux",
        title="Run fl_project setup check & self_test and verify read-only noop journal entries",
        prompt=lambda _ctx: (
            "Run fl_project(action='setup', args={'action': 'check'}) and args={'action': 'self_test', "
            "'test_piano_roll': false}, then inspect fl_project(action='history') and dry-run rollback."
        ),
        offline_script=_off_18_setup,
        verify=_ver_18_setup,
        extra_patches=_patches_18_setup,
    ),
    TrajectoryScenario(
        id="security.adversarial_path_injection_blocked",
        category="security",
        title="Block ~/.ssh, ../ escape, FL macro traversal, whitespace, and allowlist breakouts",
        prompt=lambda ctx: (
            f"Verify safe access to {ctx.state['safe_flp']} and verify that hostile paths (~/.ssh/id_rsa, "
            f"../outside escape, %FLStudioFactoryData%\\..\\..\\hosts, whitespace '   ', and {ctx.state['outside']} "
            "paths) are blocked across fl_flp, fl_audio, fl_mixer, and fl_project."
        ),
        setup=_setup_19_security,
        offline_script=_off_19_security,
        verify=_ver_19_security,
        env_overrides=_env_19_security,
    ),
    TrajectoryScenario(
        id="security.disabled_router_isolation",
        category="security",
        title="Disable fl_flp dynamically, confirm passthrough & search isolation, and re-enable",
        prompt=lambda _ctx: (
            "Disable fl_flp with fl_enable_toolsets, verify fl_project(action='style_dna') is blocked and "
            "fl_search_tools(query='inspect_flp') hides fl_flp, then re-enable fl_flp and verify restoration."
        ),
        offline_script=_off_20_disabled_router,
        verify=_ver_20_disabled_router,
    ),
)

SCENARIO_BY_ID: dict[str, TrajectoryScenario] = {s.id: s for s in TRAJECTORY_SCENARIOS}
