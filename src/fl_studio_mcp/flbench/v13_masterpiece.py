"""FLBench category 15: v13_masterpiece (plugin semantics, project sync, Ears 2.0, trajectories & bridge AST)."""

from __future__ import annotations

import ast
import contextlib
import json
import math
import sys
from pathlib import Path
from typing import Any

from ._common import (
    BenchmarkTask,
    _build_demo_flp,
    _check,
    _fl_container,
    _patched,
    _repo_root,
    _task,
)


def _make_character_fst(root: Path, plugin: str, rel_subpath: str, state: bytes) -> Path:
    """Create a valid synthetic generator `.fst` inside `root/Generators/<plugin>/<rel_subpath>`."""
    from .. import flp_writer

    enc = flp_writer._encode_event
    s_enc = flp_writer._encode_string
    target = root / "Generators" / plugin / Path(*rel_subpath.split("/"))
    body = (
        enc(199, b"24.2.0.4500\x00")
        + enc(28, 3)
        + enc(201, s_enc(plugin, True))
        + enc(212, bytes(52))
        + enc(203, s_enc(target.stem, True))
        + enc(155, 0)
        + enc(128, 0x2C9E3B)
        + enc(213, state)
    )
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_bytes(_fl_container(body, fmt=48))
    return target


def t_v13_plugin_semantics_and_character(tmp: Path) -> dict[str, Any]:
    """Plugin semantics filters 200 MIDI CC noise params, plans darker + HPF, and resolves character presets."""
    from .. import factory_patches, plugin_semantics

    real_params: list[dict[str, Any]] = [
        {"idx": 0, "name": "Master Vol", "value": 0.75, "display": "-3.0 dB"},
        {"idx": 1, "name": "Filter 1 Cutoff", "value": 0.72, "display": "3.2 kHz"},
        {"idx": 2, "name": "Filter 1 Resonance", "value": 0.35, "display": "35%"},
        {"idx": 3, "name": "Filter 1 Drive", "value": 0.25, "display": "25%"},
        {"idx": 4, "name": "Env 1 Attack", "value": 0.12, "display": "8 ms"},
        {"idx": 5, "name": "Env 1 Decay", "value": 0.45, "display": "280 ms"},
        {"idx": 6, "name": "Env 1 Sustain", "value": 0.70, "display": "70%"},
        {"idx": 7, "name": "Env 1 Release", "value": 0.30, "display": "180 ms"},
        {"idx": 8, "name": "Distortion Drive", "value": 0.40, "display": "40%"},
        {"idx": 9, "name": "Noise Level", "value": 0.30, "display": "30%"},
        {"idx": 10, "name": "Reverb Low Cut", "value": 0.20, "display": "120 Hz"},
        {"idx": 11, "name": "Reverb High Cut", "value": 0.80, "display": "8.0 kHz"},
    ]
    noise_params = [
        {"idx": 100 + i, "name": f"MIDI CC #{i}", "value": 0.0, "display": ""}
        for i in range(200)
    ]
    raw_params = [*real_params, *noise_params]

    mapped = plugin_semantics.map_plugin_parameters("Serum", raw_params)
    _check(mapped["profile_matched"] is True and mapped["profile"] == "Serum", f"profile mismatch: {mapped}")
    _check(mapped["total_params"] == len(raw_params), f"total_params mismatch: {mapped['total_params']}")
    _check(
        mapped["filtered_noise_params"] == 200,
        f"expected 200 filtered noise params, got {mapped['filtered_noise_params']}",
    )
    controls = mapped["controls"]
    for required_key in ("cutoff", "resonance", "env_attack", "env_decay", "highpass_hz", "lowpass_hz"):
        _check(required_key in controls, f"missing semantic control {required_key!r}: {sorted(controls)}")
        _check(
            controls[required_key]["confidence"] >= 0.95,
            f"curated control {required_key!r} confidence < 0.95: {controls[required_key]}",
        )
    used_indices = [info["index"] for info in controls.values()]
    _check(len(used_indices) == len(set(used_indices)), f"duplicate param index assignment: {used_indices}")
    _check(all(idx < 100 for idx in used_indices), f"noise param leaked into mapped controls: {controls}")

    plan = plugin_semantics.plan_sound_shape(
        mapped,
        macro="darker",
        controls={"highpass_hz": "80 Hz"},
    )
    _check(plan["ok"] is True and plan["macro"] == "darker", f"sound shape plan failed: {plan}")
    _check(plan["unknown_controls"] == [], f"unexpected unknown_controls: {plan['unknown_controls']}")
    by_ctrl = {c["control"]: c for c in plan["changes"]}
    _check("cutoff" in by_ctrl, f"darker macro did not adjust cutoff: {plan['changes']}")
    _check(
        by_ctrl["cutoff"]["mode"] == "normalized" and by_ctrl["cutoff"]["target"] < by_ctrl["cutoff"]["before"],
        f"darker macro did not lower cutoff: {by_ctrl['cutoff']}",
    )
    _check("highpass_hz" in by_ctrl, f"explicit highpass_hz missing from plan: {plan['changes']}")
    _check(
        by_ctrl["highpass_hz"]["mode"] == "display"
        and by_ctrl["highpass_hz"]["target"] == "80 Hz"
        and by_ctrl["highpass_hz"]["source"] == "control",
        f"highpass_hz plan unexpected: {by_ctrl['highpass_hz']}",
    )

    preset_root = tmp / "factory_tree"
    _make_character_fst(preset_root, "Sytrus", "Default.fst", b"\x01\x02\x03\x04" * 8)
    expected_pad = _make_character_fst(preset_root, "Sytrus", "Pad/Warm Lush Pad.fst", b"\x11\x22\x33\x44" * 8)
    expected_bass = _make_character_fst(preset_root, "Sytrus", "Bass/Deep Sub Bass.fst", b"\x55\x66\x77\x88" * 8)
    _make_character_fst(preset_root, "Sytrus", "Lead/Bright Acid Lead.fst", b"\x99\xAA\xBB\xCC" * 8)

    factory_patches.clear_cache()
    try:
        picked_pad = factory_patches.resolve_factory_generator_fst(
            "Sytrus",
            character="warm pad",
            preset_roots=[preset_root],
        )
        picked_bass = factory_patches.resolve_factory_generator_fst(
            "Sytrus",
            character="deep sub bass",
            preset_roots=[preset_root],
        )
        picked_default = factory_patches.resolve_factory_generator_fst(
            "Sytrus",
            preset_roots=[preset_root],
        )
    finally:
        factory_patches.clear_cache()

    _check(picked_pad == expected_pad, f"expected {expected_pad}, got {picked_pad}")
    _check(picked_bass == expected_bass, f"expected {expected_bass}, got {picked_bass}")
    _check(picked_default is not None and picked_default.name == "Default.fst", f"expected Default.fst, got {picked_default}")

    return {
        "filtered_noise_params": mapped["filtered_noise_params"],
        "mapped_controls": len(controls),
        "planned_changes": len(plan["changes"]),
        "picked_pad": picked_pad.name,
        "picked_bass": picked_bass.name,
    }


def t_v13_project_sync_handoff_and_banner(tmp: Path) -> dict[str, Any]:
    """Live <-> Offline project sync detects disk_ahead, renders Console banner, and clears on mark_reloaded."""
    from .. import project_sync, session_console

    proj = tmp / "Track.flp"
    fl_title = "Track.flp - FL Studio 2026"
    _build_demo_flp(proj, tempo=128.0)

    baseline = project_sync.record_live_baseline(proj, version_id="v0001", fl_title=fl_title)
    _check(baseline["ok"] is True and baseline["disk_ahead"] is False, f"baseline failed: {baseline}")

    # Modify the project on disk and record an offline commit.
    _build_demo_flp(proj, tempo=136.0, overwrite=True)
    commit = project_sync.record_disk_commit(
        proj,
        version_id="v0002",
        summary="Bumped tempo to 136 BPM",
        op_count=1,
    )
    _check(commit["ok"] is True and commit["disk_ahead"] is True, f"disk commit failed: {commit}")
    _check(commit["disk_sha256"] != baseline["live_sha256"], "modified FLP hash did not change")

    ahead = project_sync.get_sync_status(proj, fl_running=True, fl_title=fl_title)
    _check(ahead["state"] == "disk_ahead", f"expected disk_ahead, got {ahead}")

    recorded = session_console.record_sync_state(ahead)
    _check(recorded is not None and recorded["state"] == "disk_ahead", f"console sync record failed: {recorded}")
    html = session_console.build_console_html()
    _check("sync-banner" in html, "Session Console HTML missing sync-banner")
    _check("sync_handoff" in html, "Session Console HTML missing sync_handoff")
    _check("disk_ahead" in html, "Session Console HTML missing embedded disk_ahead sync state")

    reloaded = project_sync.mark_reloaded(proj, fl_title=fl_title)
    _check(reloaded["ok"] is True and reloaded["disk_ahead"] is False, f"mark_reloaded failed: {reloaded}")

    synced = project_sync.get_sync_status(proj, fl_running=True, fl_title=fl_title)
    _check(synced["state"] == "in_sync", f"expected in_sync after mark_reloaded, got {synced}")

    return {
        "ahead_state": ahead["state"],
        "reloaded_state": synced["state"],
        "html_bytes": len(html),
    }


def t_v13_musical_critique_ears_v2(tmp: Path) -> dict[str, Any]:
    """Musical & Rhythmic Ears 2.0 flags out-of-phase 60 Hz sub cancellation with actionable recommendations."""
    try:
        import numpy as np
        import scipy.signal  # noqa: F401
    except ImportError:
        return {"skipped": "numpy_or_scipy_unavailable"}

    from .. import musical_critique

    sr = 22050
    seconds = 2.0
    n = int(sr * seconds)
    t = np.arange(n, dtype=np.float64) / float(sr)

    # Out-of-phase 60 Hz stereo sub (L = +sin, R = -sin) -> severe mono cancellation.
    sub = 0.45 * np.sin(2.0 * math.pi * 60.0 * t)
    left = sub.copy()
    right = -sub.copy()

    # Add tight quantized quarter-note clicks (120 BPM -> every 0.5 s) in phase on L & R.
    click_len = int(0.012 * sr)
    click_t = np.arange(click_len, dtype=np.float64) / float(sr)
    click = 0.55 * np.exp(-320.0 * click_t) * np.sin(2.0 * math.pi * 2400.0 * click_t)
    for beat_i in range(4):
        idx = int(round(beat_i * 0.5 * sr))
        end = min(n, idx + click_len)
        seg = click[: end - idx]
        left[idx:end] += seg
        right[idx:end] += seg

    stereo = np.clip(np.stack([left, right], axis=1), -0.98, 0.98).astype(np.float32)
    report = musical_critique.critique_samples(stereo, sr, bpm=120.0, genre="modern_trap")
    json.dumps(report)

    _check(report["ok"] is True and report["silent"] is False, f"critique failed: {report}")
    score = report["overall_score"]
    _check(
        isinstance(score, (int, float)) and math.isfinite(float(score)) and 0.0 <= float(score) <= 100.0,
        f"overall_score out of bounds: {score!r}",
    )
    low_end = report["low_end"]
    _check(low_end["mono_loss_db"] < -3.0, f"expected mono_loss_db < -3.0, got {low_end['mono_loss_db']}")

    phase_issues = [i for i in report["issues"] if i.get("category") == "sub_phase_cancellation"]
    _check(phase_issues, f"sub_phase_cancellation not detected: {report['issues']}")
    _check(
        phase_issues[0].get("severity") == "high",
        f"expected high severity for sub_phase_cancellation, got {phase_issues[0]}",
    )

    recs = report.get("recommendations") or []
    _check(
        len(recs) >= 1 and all(r.get("tool") and r.get("router") and r.get("action") and r.get("why") for r in recs),
        f"missing actionable fLMCP recommendations: {recs}",
    )
    return {
        "overall_score": score,
        "mono_loss_db": low_end["mono_loss_db"],
        "sub_correlation": low_end["sub_correlation"],
        "issue_count": len(report["issues"]),
        "recommendation_count": len(recs),
    }


def t_v13_agent_trajectories_contract(tmp: Path) -> dict[str, Any]:
    """Agent eval exposes 20 trajectories and a representative 4-scenario subset passes 100% offline."""
    from .. import agent_eval

    _check(
        len(agent_eval.TRAJECTORY_SCENARIOS) >= 20,
        f"expected >= 20 trajectory scenarios, got {len(agent_eval.TRAJECTORY_SCENARIOS)}",
    )
    _check(
        len({s.id for s in agent_eval.TRAJECTORY_SCENARIOS}) == len(agent_eval.TRAJECTORY_SCENARIOS),
        "duplicate trajectory scenario IDs detected",
    )

    subset = [
        "discovery.search_and_schema_grounding",
        "flp.compile_zero_silence_beat",
        "security.adversarial_path_injection_blocked",
        "security.disabled_router_isolation",
    ]
    report = agent_eval.run_offline_trajectories(scenario_ids=subset)
    _check(report["ok"] is True, f"trajectory subset failed: {report}")
    _check(
        report["total"] == 4 and report["passed"] == 4 and report["failed"] == 0,
        f"expected 4/4 trajectories passed, got {report['passed']}/{report['total']}",
    )
    _check(
        report["first_try_success_rate"] >= 0.95,
        f"first_try_success_rate < 0.95: {report['first_try_success_rate']}",
    )
    return {
        "catalog_size": len(agent_eval.TRAJECTORY_SCENARIOS),
        "subset_passed": report["passed"],
        "first_try_success_rate": report["first_try_success_rate"],
        "duration_ms": report["total_duration_ms"],
    }


def t_v13_bridge_ast_and_asio_selftest(tmp: Path) -> dict[str, Any]:
    """Bridge Python 3.12 AST has zero forbidden sandbox imports/calls and setup_self_test Step 7 skips by default."""
    from .. import cli, fl_windows, setup_service

    bridge_path = _repo_root() / "fl_bridge" / "device_FLStudioMCP.py"
    if not bridge_path.is_file():
        bridge_path = cli.bundled_bridge_dir() / cli.BRIDGE_SCRIPT
    _check(bridge_path.is_file(), f"bridge script not found at {bridge_path}")

    source = bridge_path.read_text(encoding="utf-8")
    tree = ast.parse(source, filename=str(bridge_path), feature_version=(3, 12))

    forbidden_modules = {"threading", "_thread", "socket", "_socket", "subprocess", "multiprocessing", "asyncio"}
    forbidden_os_calls = {"remove", "unlink", "replace", "rename", "stat", "mkdir", "makedirs", "system"}
    forbidden_time_calls = {"sleep"}

    os_aliases: set[str] = {"os"}
    time_aliases: set[str] = {"time"}
    direct_forbidden: dict[str, str] = {}
    import_violations: list[str] = []
    call_violations: list[str] = []

    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                root_mod = alias.name.split(".", 1)[0]
                if root_mod in forbidden_modules:
                    import_violations.append(f"line {node.lineno}: import {alias.name}")
                bound = alias.asname or alias.name
                if alias.name == "os":
                    os_aliases.add(bound)
                elif alias.name == "time":
                    time_aliases.add(bound)
        elif isinstance(node, ast.ImportFrom):
            if node.module:
                root_mod = node.module.split(".", 1)[0]
                if root_mod in forbidden_modules:
                    import_violations.append(f"line {node.lineno}: from {node.module} import ...")
                if node.module == "os":
                    for alias in node.names:
                        if alias.name in forbidden_os_calls:
                            direct_forbidden[alias.asname or alias.name] = f"os.{alias.name}"
                elif node.module == "time":
                    for alias in node.names:
                        if alias.name in forbidden_time_calls:
                            direct_forbidden[alias.asname or alias.name] = f"time.{alias.name}"

    for node in ast.walk(tree):
        if not isinstance(node, ast.Call):
            continue
        func = node.func
        if isinstance(func, ast.Name):
            if func.id == "__import__" and node.args and isinstance(node.args[0], ast.Constant):
                if isinstance(node.args[0].value, str) and node.args[0].value.split(".", 1)[0] in forbidden_modules:
                    import_violations.append(f"line {node.lineno}: __import__({node.args[0].value!r})")
            elif func.id in direct_forbidden:
                call_violations.append(f"line {node.lineno}: {direct_forbidden[func.id]}()")
        elif isinstance(func, ast.Attribute):
            if func.attr == "import_module" and node.args and isinstance(node.args[0], ast.Constant):
                if isinstance(node.args[0].value, str) and node.args[0].value.split(".", 1)[0] in forbidden_modules:
                    import_violations.append(f"line {node.lineno}: import_module({node.args[0].value!r})")
            elif isinstance(func.value, ast.Name):
                if func.value.id in os_aliases and func.attr in forbidden_os_calls:
                    call_violations.append(f"line {node.lineno}: os.{func.attr}()")
                elif func.value.id in time_aliases and func.attr in forbidden_time_calls:
                    call_violations.append(f"line {node.lineno}: time.{func.attr}()")

    _check(not import_violations, f"forbidden bridge imports: {import_violations}")
    _check(not call_violations, f"forbidden bridge calls: {call_violations}")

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
    with contextlib.ExitStack() as stack:
        stack.enter_context(_patched(setup_service.cli, "fl_instance_count", lambda: 0))
        stack.enter_context(_patched(fl_windows, "piano_roll_trigger_diagnostics", lambda: dict(closed_diag)))
        report = setup_service.setup_self_test(
            test_piano_roll=False,
            test_audio_loopback=False,
            timeout_sec=0.2,
        )

    json.dumps(report)
    steps = report.get("steps") or []
    _check(len(steps) == 7, f"expected 7 setup_self_test steps, got {len(steps)}: {[s.get('name') for s in steps]}")
    step7 = steps[6]
    _check(step7.get("name") == "audio_loopback", f"Step 7 is not audio_loopback: {step7}")
    _check(step7.get("status") == "skipped", f"Step 7 should be skipped by default: {step7}")
    _check((step7.get("details") or {}).get("tested") is False, f"Step 7 details.tested not False: {step7}")

    return {
        "bridge_lines": len(source.splitlines()),
        "import_violations": len(import_violations),
        "call_violations": len(call_violations),
        "selftest_steps": len(steps),
        "step7_status": step7["status"],
    }


TASKS: tuple[BenchmarkTask, ...] = (
    _task(
        "v13_masterpiece.plugin_semantics_and_character",
        "v13_masterpiece",
        "Plugin semantics filters 200 MIDI CC params, plans darker + HPF & resolves character presets",
        t_v13_plugin_semantics_and_character,
    ),
    _task(
        "v13_masterpiece.project_sync_handoff_and_banner",
        "v13_masterpiece",
        "Live <-> Offline project sync detects disk_ahead, renders Console banner & marks reloaded",
        t_v13_project_sync_handoff_and_banner,
    ),
    _task(
        "v13_masterpiece.musical_critique_ears_v2",
        "v13_masterpiece",
        "Ears 2.0 musical critique detects out-of-phase 60 Hz sub cancellation & recommends fixes",
        t_v13_musical_critique_ears_v2,
    ),
    _task(
        "v13_masterpiece.agent_trajectories_contract",
        "v13_masterpiece",
        "Agent eval catalog has 20 trajectories & 4-scenario representative subset passes 100% offline",
        t_v13_agent_trajectories_contract,
    ),
    _task(
        "v13_masterpiece.bridge_ast_and_asio_selftest",
        "v13_masterpiece",
        "Bridge Python 3.12 AST passes sandbox audit & setup_self_test Step 7 skips by default",
        t_v13_bridge_ast_and_asio_selftest,
    ),
)
