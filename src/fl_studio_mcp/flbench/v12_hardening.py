"""FLBench category 14: v12_hardening (factory grafting, sandbox, durable state, DPI & assets)."""

from __future__ import annotations

import contextlib
import importlib.util
import json
import re
import struct
import sys
from pathlib import Path
from typing import Any

from ._common import (
    BenchmarkFailure,
    BenchmarkTask,
    _check,
    _env,
    _fl_container,
    _flp_body,
    _patched,
    _repo_root,
    _task,
)


def _make_factory_fst(root: Path, plugin: str, state: bytes, filename: str = "Default.fst") -> Path:
    from .. import flp_writer

    enc = flp_writer._encode_event
    s_enc = flp_writer._encode_string
    body = (
        enc(199, b"24.2.0.4500\x00")
        + enc(28, 3)
        + enc(201, s_enc(plugin, True))
        + enc(212, bytes(52))
        + enc(203, s_enc(Path(filename).stem, True))
        + enc(155, 0)
        + enc(128, 0x2C9E3B)
        + enc(213, state)
    )
    target = root / "Generators" / plugin / filename
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_bytes(_fl_container(body, fmt=48))
    return target


def _write_two_track_midi(path: Path) -> Path:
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
        (0, b"\xFF\x58\x04\x04\x02\x18\x08"),               # 4/4 meter
    ])
    bass_trk = _trk([
        (0, b"\xFF\x03\x04Bass"),
        (0, b"\xC0\x26"),                                    # GM Synth Bass 1 -> 3x Osc
        (0, b"\x90\x24\x64"),
        (480, b"\x80\x24\x00"),
    ])
    drum_trk = _trk([
        (0, b"\xFF\x03\x05Drums"),
        (0, b"\x99\x24\x70"),                                # Ch 10 (index 9) -> FPC
        (240, b"\x89\x24\x00"),
    ])
    path.write_bytes(b"MThd" + struct.pack(">IHHH", 6, 1, 3, 480) + meta_trk + bass_trk + drum_trk)
    return path


def t_v12_factory_patch_autograft(tmp: Path) -> dict[str, Any]:
    """Factory .fst auto-grafting embeds ev 213 state and warns cleanly when presets are absent."""
    from .. import factory_patches, flp_parser, midi_to_flp

    preset_root = tmp / "factory_presets"
    osc_state = b"\x3A\x01\x02\x03" * 12
    fpc_state = b"\xF0\x0C\x08\x04" * 12
    _make_factory_fst(preset_root, "3x Osc", osc_state)
    _make_factory_fst(preset_root, "FPC", fpc_state)
    mid_path = _write_two_track_midi(tmp / "autograft.mid")

    grafted_flp = tmp / "grafted.flp"
    bare_flp = tmp / "bare.flp"

    factory_patches.clear_cache()
    try:
        with _env(FLMCP_FL_PRESET_DIR=str(preset_root)):
            res = midi_to_flp.compile_midi_to_flp(
                mid_path,
                grafted_flp,
                patch_mine_match=False,
                auto_graft_factory=True,
                dry_run=False,
            )
        _check(res["ok"] and grafted_flp.is_file(), f"compile failed: {res}")
        channels = res.get("channels") or []
        _check(len(channels) == 2, f"expected 2 channels, got {len(channels)}")
        _check(
            all(ch.get("factory_grafted") is True and ch.get("factory_preset_path") for ch in channels),
            f"channels not factory-grafted: {channels}",
        )
        evs = list(flp_parser._iter_raw_events(_flp_body(grafted_flp.read_bytes())))
        ev213_blobs = [payload for key, payload, _ in evs if key == 213]
        _check(osc_state in ev213_blobs and fpc_state in ev213_blobs, f"ev 213 states missing ({len(ev213_blobs)} blobs)")

        # Empty override simulates a host without installed FL Studio factory presets.
        factory_patches.clear_cache()
        with _env(FLMCP_FL_PRESET_DIR=""):
            res_empty = midi_to_flp.compile_midi_to_flp(
                mid_path,
                bare_flp,
                patch_mine_match=False,
                auto_graft_factory=True,
                dry_run=False,
            )
        _check(res_empty["ok"] and bare_flp.is_file(), f"bare compile failed: {res_empty}")
        _check(
            all(ch.get("factory_grafted") is False for ch in res_empty.get("channels") or []),
            f"unexpected factory_grafted without presets: {res_empty.get('channels')}",
        )
        warnings = res_empty.get("warnings") or []
        _check(
            any("ev 213" in w and "silent" in w.lower() for w in warnings),
            f"missing silent-generator warning when no presets exist: {warnings}",
        )
        return {
            "grafted_channels": len(channels),
            "ev213_blobs": len(ev213_blobs),
            "missing_preset_warnings": len(warnings),
        }
    finally:
        factory_patches.clear_cache()


def t_v12_path_guard_sandbox(tmp: Path) -> dict[str, Any]:
    """path_guard blocks sensitive dirs & NUL bytes and enforces FLMCP_ALLOWED_DIRS allowlist."""
    from .. import path_guard

    allowed_root = tmp / "allowed"
    allowed_root.mkdir()
    inside = allowed_root / "beat.wav"
    inside.write_bytes(b"RIFF")
    outside = tmp / "outside" / "leak.wav"
    outside.parent.mkdir()
    outside.write_bytes(b"RIFF")

    def _must_block(fn: Any, label: str, needle: str) -> None:
        try:
            fn()
        except ValueError as exc:
            _check(needle.lower() in str(exc).lower(), f"{label}: unexpected message {exc!r}")
            return
        raise BenchmarkFailure(f"{label} was not blocked")

    with _env(FLMCP_ALLOWED_DIRS=None, FLMCP_ALLOW_SETUP_WRITE=None):
        _must_block(lambda: path_guard.guard_path("~/.ssh/id_rsa", mode="read"), "~/.ssh/id_rsa", "sensitive")
        _must_block(lambda: path_guard.guard_path(str(inside) + "\x00.txt", mode="read"), "NUL byte", "nul")
        _must_block(lambda: path_guard.guard_path(str(allowed_root / "bad\nname.wav")), "control char", "control")
        ok_unrestricted = path_guard.guard_path(inside, mode="read", allow_missing=False)
        _check(ok_unrestricted == inside.resolve(), f"unexpected resolved path {ok_unrestricted}")

    with _env(FLMCP_ALLOWED_DIRS=str(allowed_root)):
        _check(path_guard.guard_path(inside, mode="read", allow_missing=False) == inside.resolve(), "allowed file blocked")
        new_target = path_guard.guard_path(allowed_root / "render.flp", mode="write", allow_missing=True)
        _check(new_target == (allowed_root / "render.flp").resolve(), "allowed write target blocked")
        _must_block(lambda: path_guard.guard_path(outside, mode="read"), "outside path", path_guard.ALLOWED_DIRS_ENV)
        _must_block(
            lambda: path_guard.guard_path(allowed_root / ".." / "outside" / "leak.wav", mode="read"),
            "traversal escape",
            path_guard.ALLOWED_DIRS_ENV,
        )
        _must_block(lambda: path_guard.guard_path("~/.ssh/id_rsa", mode="read"), "sensitive under allowlist", "sensitive")

    with _env(FLMCP_ALLOW_SETUP_WRITE="0"):
        _check(path_guard.setup_write_allowed() is False, "setup_write_allowed did not honor 0")
        _must_block(lambda: path_guard.require_setup_write_allowed("fix"), "setup write opt-out", "disabled")

    return {"sensitive_blocked": True, "nul_blocked": True, "allowlist_enforced": True, "setup_write_guarded": True}


def t_v12_durable_state_roundtrip(tmp: Path) -> dict[str, Any]:
    """state_store, FlpTransactionManager, TakesStore & BackgroundJobManager survive reload in tmp."""
    from .. import flp_builder, job_manager, state_store
    from ..flp_transaction import FlpTransactionManager
    from ..variations import TakesStore

    state_root = tmp / "durable_state"
    with _env(FLMCP_STATE_DIR=str(state_root), FLMCP_PERSIST_STATE="1"):
        _check(state_store.state_dir() == state_root, f"state_dir escaped sandbox: {state_store.state_dir()}")

        # 1. state_store roundtrip + NaN sanitization + corrupt JSON quarantine.
        saved = state_store.save_state("probe", {"n": 7, "bad": float("nan")}, base_dir=state_root)
        _check(saved is not None and saved.is_file(), "state_store.save_state failed")
        loaded = state_store.load_state("probe", base_dir=state_root)
        _check(loaded == {"n": 7, "bad": None}, f"state_store reload mismatch: {loaded}")

        corrupt_path = state_root / "corrupt_probe.json"
        corrupt_path.write_text("{not valid json", encoding="utf-8")
        _check(state_store.load_state("corrupt_probe", base_dir=state_root) is None, "corrupt JSON loaded")
        quarantined = list(state_root.glob("corrupt_probe.json.corrupt-*"))
        _check(not corrupt_path.exists() and len(quarantined) == 1, f"corrupt JSON not quarantined: {quarantined}")

        # 2. FlpTransactionManager pending transaction persistence.
        proj = tmp / "durable.flp"
        flp_builder.build_flp(proj, tempo=124.0, dry_run=False)
        tx_mgr1 = FlpTransactionManager(persist_pending=True, state_dir=state_root)
        tx_id = tx_mgr1.begin(proj, label="v12-durable")["tx_id"]
        tx_mgr1.queue(tx_id, "set_tempo", tempo=138.0)

        tx_mgr2 = FlpTransactionManager(persist_pending=True, state_dir=state_root)
        pv = tx_mgr2.preview(tx_id)
        _check(pv["ok"] and pv["diff"]["metadata"]["tempo"]["after"] == 138.0, f"reloaded tx preview failed: {pv}")

        # 3. TakesStore persistence across reload.
        takes1 = TakesStore(persist=True, state_dir=state_root)
        batch = takes1.register_batch(kind="compose", label="Hook", takes=[{"label": "Take 1"}, {"label": "Take 2"}])
        winner = batch["takes"][0]["take_id"]
        loser = batch["takes"][1]["take_id"]
        takes1.keep_take(winner, discard_others=True, log_memory=False)

        takes2 = TakesStore(persist=True, state_dir=state_root)
        by_id = {t["take_id"]: t["status"] for t in takes2.list_takes(include_resolved=True)}
        _check(by_id.get(winner) == "kept" and by_id.get(loser) == "discarded", f"reloaded takes mismatch: {by_id}")

        # 4. BackgroundJobManager persistence + running job marked interrupted on reload.
        jm1 = job_manager.BackgroundJobManager(max_workers=1, persist=True, state_dir=state_root)
        try:
            done_id = jm1.submit("analyze", lambda _j: {"ok": True}, label="done-job")["job_id"]
            done_snap = jm1.result(done_id, wait_sec=5.0)
            _check(done_snap["status"] == job_manager.COMPLETED, f"job did not complete: {done_snap}")
        finally:
            jm1.shutdown(wait=True)

        jobs_data = state_store.load_state("jobs", base_dir=state_root) or {"jobs": []}
        crashed_id = "crashedjob01"
        jobs_data["jobs"].append({
            "job_id": crashed_id,
            "kind": "stems",
            "label": "in-flight",
            "status": job_manager.RUNNING,
            "progress": 0.4,
            "message": "separating",
            "created_at": 1700000000.0,
            "elapsed_sec": 1.2,
            "run_sec": 1.1,
            "cancel_requested": False,
        })
        state_store.save_state("jobs", jobs_data, base_dir=state_root)

        jm2 = job_manager.BackgroundJobManager(max_workers=1, persist=True, state_dir=state_root)
        try:
            reloaded_done = jm2.status(done_id)
            reloaded_crashed = jm2.status(crashed_id)
            _check(reloaded_done["status"] == job_manager.COMPLETED, f"completed job lost: {reloaded_done}")
            _check(
                reloaded_crashed["status"] == job_manager.INTERRUPTED
                and reloaded_crashed.get("error") == job_manager.INTERRUPTED_ERROR,
                f"running job not marked interrupted: {reloaded_crashed}",
            )
        finally:
            jm2.shutdown(wait=True)

    return {
        "quarantined_file": quarantined[0].name,
        "tx_reloaded": tx_id,
        "takes_kept": winner,
        "job_interrupted": crashed_id,
    }


def t_v12_gui_dpi_and_selftest(tmp: Path) -> dict[str, Any]:
    """DPI scaling for Piano Roll Tools wrench (100/150/200%) + 6-step setup_self_test when FL is closed."""
    from .. import fl_windows, setup_service

    p100 = fl_windows.scaled_tools_icon_point(800, 23, dpi=96)
    p150 = fl_windows.scaled_tools_icon_point(1200, 35, dpi=144)
    p150_dpi = fl_windows.scaled_tools_icon_point(1200, 0, dpi=144)
    p200 = fl_windows.scaled_tools_icon_point(1600, 46, dpi=192)
    p200_dpi = fl_windows.scaled_tools_icon_point(1600, 0, dpi=192)
    clamped = fl_windows.scaled_tools_icon_point(20, 10, dpi=96)

    _check(p100 == fl_windows.TOOLS_ICON, f"100% DPI point {p100} != {fl_windows.TOOLS_ICON}")
    _check(p150 == (50, 17) and p150_dpi == (50, 16), f"150% DPI points {p150}, {p150_dpi}")
    _check(p200 == (66, 22) and p200_dpi == (66, 22), f"200% DPI points {p200}, {p200_dpi}")
    _check(p100[0] < p150[0] < p200[0] and p100[1] < p150[1] < p200[1], "DPI scaling not monotonic")
    _check(1 <= clamped[0] <= 19 and 1 <= clamped[1] <= 9, f"clamped point out of bounds: {clamped}")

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
        report = setup_service.setup_self_test(test_piano_roll=False, timeout_sec=0.2)

    json.dumps(report)  # must be strictly JSON-serializable
    steps = report.get("steps") or []
    expected_steps = [
        "bridge_files",
        "midi_wake",
        "bridge_ping",
        "capture_backend",
        "patch_mine",
        "piano_roll_diagnostics",
        "audio_loopback",
    ]
    names = [s.get("name") for s in steps]
    _check(names == expected_steps, f"unexpected self-test steps: {names}")
    valid_statuses = {"pass", "warn", "fail", "skipped"}
    _check(all(s.get("status") in valid_statuses and s.get("summary") for s in steps), f"malformed steps: {steps}")
    counts = report.get("counts") or {}
    _check(sum(counts.values()) == 7, f"step counts do not sum to 7: {counts}")
    by_name = {s["name"]: s for s in steps}
    _check(by_name["bridge_ping"]["status"] == "fail", f"bridge_ping should fail when FL closed: {by_name['bridge_ping']}")
    _check(
        by_name["piano_roll_diagnostics"]["status"] == "skipped",
        f"piano_roll_diagnostics should skip when FL closed: {by_name['piano_roll_diagnostics']}",
    )
    _check(
        by_name["audio_loopback"]["status"] == "skipped",
        f"audio_loopback should skip by default: {by_name['audio_loopback']}",
    )
    _check(report.get("ok") is False and bool(report.get("next_steps")), f"self-test summary unexpected: {report}")
    return {
        "dpi_points": {"100": list(p100), "150": list(p150), "200": list(p200)},
        "self_test_steps": len(steps),
        "counts": counts,
    }


def t_v12_console_assets_and_docs_sync(tmp: Path) -> dict[str, Any]:
    """Session Console extracted assets build CSP/XSS-safe HTML and check_docs_sync helpers catch drift."""
    from .. import session_console as sc

    sc._load_asset.cache_clear()
    try:
        tpl_html = sc._load_asset("session_console.html")
        tpl_css = sc._load_asset("session_console.css")
        tpl_js = sc._load_asset("session_console.js")
        _check("{{CSP_META}}" in tpl_html and "{{JS}}" in tpl_html, "template HTML missing placeholders")
        _check(":root{" in tpl_css, "template CSS missing :root")
        _check("window.parent.postMessage" in tpl_js, "template JS missing postMessage bridge")

        tricky = {
            "project": {
                "name": "</script><img src=x onerror=alert(1)>{{JS}}{{CSS}}{{CSP_META}}__PROTOCOL__ __V2_TOOLS__",
                "bpm": 128,
            }
        }
        html = sc.build_console_html(tricky)
        _check(sc.CONSOLE_CSP_META in html and "default-src 'none'" in html and "media-src data: blob:" in html,
               "console CSP missing")
        _check("<script src=" not in html and "<link " not in html and "<img" not in html, "unsafe HTML tag found")
        match = re.search(r'<script type="application/json" id="flmcp-initial-state">(.*?)</script>', html, re.S)
        _check(match is not None, "initial state script tag missing")
        decoded = json.loads(match.group(1))
        _check(decoded["project"]["name"] == tricky["project"]["name"], "state payload corrupted")
        outside = html[: match.start(1)] + html[match.end(1) :]
        for token in ("{{CSP_META}}", "{{CSS}}", "{{INITIAL_STATE}}", "{{JS}}", "__PROTOCOL__", "__CONSOLE_URI__", "__V2_TOOLS__"):
            _check(token not in outside, f"unexpanded template token outside state: {token}")
    finally:
        sc._load_asset.cache_clear()

    script = _repo_root() / "scripts" / "check_docs_sync.py"
    if not script.is_file():
        return {"html_bytes": len(html), "docs_sync": "skipped_no_checkout"}

    spec = importlib.util.spec_from_file_location("_flbench_check_docs_sync", script)
    _check(spec is not None and spec.loader is not None, f"could not load {script}")
    checker = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(checker)

    truth = {
        "compact_tools": 14,
        "flat_tools": 273,
        "resources": 10,
        "prompts": 12,
        "flbench_tasks": 70,
        "flbench_categories": 14,
    }
    good = tmp / "good_repo"
    (good / "docs").mkdir(parents=True)
    (good / "mcpb").mkdir(parents=True)
    (good / "docs" / "ARCHITECTURE.md").write_text(
        "**14** default compact tools covering all **273** capabilities, 10 resources, 12 prompts, FLBench 70/70.\n",
        encoding="utf-8",
    )
    (good / "README.md").write_text(
        "14 focused tools, 273 capabilities, 10 resources, 12 guided prompts, FLBench 70/70.\n",
        encoding="utf-8",
    )
    (good / "server.json").write_text(
        json.dumps({
            "description": "FL Studio: 14 tools covering 273 capabilities.",
            "packages": [{"environmentVariables": [{"name": "FLMCP_TOOLSETS", "description": "compact (14 tools)"}]}],
        }),
        encoding="utf-8",
    )
    (good / "mcpb" / "manifest.json").write_text(
        json.dumps({
            "long_description": "14 compact router tools covering 273 capabilities.",
            "user_config": {"toolsets": {"description": "compact (default: 14 tools), all (273 flat tools)"}},
        }),
        encoding="utf-8",
    )
    arch_errs = checker.check_architecture_md(good, truth)
    readme_errs = checker.check_readme_md(good, truth)
    server_errs = checker.check_server_json(good, truth)
    mcpb_errs = checker.check_mcpb_manifest(good, "mcpb/manifest.json", truth)
    _check(not arch_errs, f"good ARCHITECTURE.md failed: {arch_errs}")
    _check(not readme_errs, f"good README.md failed: {readme_errs}")
    _check(not server_errs, f"good server.json failed: {server_errs}")
    _check(not mcpb_errs, f"good manifest.json failed: {mcpb_errs}")

    stale = tmp / "stale_repo"
    (stale / "docs").mkdir(parents=True)
    (stale / "mcpb").mkdir(parents=True)
    (stale / "docs" / "ARCHITECTURE.md").write_text(
        "14 default compact tools covering 253 capabilities, 8 resources, 8 prompts, FLBench 50/50.\n",
        encoding="utf-8",
    )
    (stale / "README.md").write_text("14 focused tools, 253 capabilities, FLBench 65/65.\n", encoding="utf-8")
    (stale / "server.json").write_text(json.dumps({"description": "14 tools / 253 capabilities"}), encoding="utf-8")
    (stale / "mcpb" / "manifest.json").write_text(
        json.dumps({"long_description": "14 compact router tools covering 253 capabilities."}),
        encoding="utf-8",
    )
    stale_counts = {
        "architecture": len(checker.check_architecture_md(stale, truth)),
        "readme": len(checker.check_readme_md(stale, truth)),
        "server_json": len(checker.check_server_json(stale, truth)),
        "mcpb_manifest": len(checker.check_mcpb_manifest(stale, "mcpb/manifest.json", truth)),
    }
    _check(all(n >= 1 for n in stale_counts.values()), f"docs sync missed drift: {stale_counts}")
    return {"html_bytes": len(html), "stale_errors_detected": stale_counts}


TASKS: tuple[BenchmarkTask, ...] = (
    _task("v12_hardening.factory_patch_autograft", "v12_hardening", "Factory .fst auto-grafting embeds ev 213 state and warns when absent", t_v12_factory_patch_autograft),
    _task("v12_hardening.path_guard_sandbox", "v12_hardening", "path_guard blocks sensitive dirs, NUL bytes and enforces FLMCP_ALLOWED_DIRS", t_v12_path_guard_sandbox),
    _task("v12_hardening.durable_state_roundtrip", "v12_hardening", "Durable state_store, tx, takes & jobs reload cleanly with quarantine", t_v12_durable_state_roundtrip),
    _task("v12_hardening.gui_dpi_and_selftest", "v12_hardening", "DPI-scaled Piano Roll click point (100/150/200%) & 6-step self-test offline", t_v12_gui_dpi_and_selftest),
    _task("v12_hardening.console_assets_and_docs_sync", "v12_hardening", "Session Console extracted assets CSP/XSS safety & docs sync validation", t_v12_console_assets_and_docs_sync),
)
