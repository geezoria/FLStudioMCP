"""FLBench: registry shape, filtering, Markdown output and a full offline run."""

from __future__ import annotations

import collections
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

from fl_studio_mcp import flbench
from fl_studio_mcp.flbench import BENCHMARK_TASKS, CATEGORIES, format_markdown_report, run_flbench

ROOT = Path(__file__).resolve().parents[1]


def test_synth_fixture_returns_count_and_exact_page_for_batched_reads():
    from fl_studio_mcp.flbench._common import _FakeSynthClient

    client = _FakeSynthClient()
    rows = client.call_batch([("plugins.name", {}), ("plugins.params", {"offset": 1, "limit": 2})])
    assert rows == [
        {"ok": True, "result": {"name": "Serum"}},
        {"ok": True, "result": {"total": len(client.params), "params": client.params[1:3]}},
    ]


def test_registry_has_100_unique_tasks_in_20_categories() -> None:
    assert len(BENCHMARK_TASKS) == 100
    ids = [t.id for t in BENCHMARK_TASKS]
    assert len(set(ids)) == 100
    counts = collections.Counter(t.category for t in BENCHMARK_TASKS)
    assert set(counts) == set(CATEGORIES)
    assert len(CATEGORIES) == 20
    assert set(flbench.CATEGORY_TITLES) == set(CATEGORIES)
    assert flbench.CATEGORY_TITLES["v13_masterpiece"] == "v1.3 Masterpiece Capabilities"
    assert flbench.CATEGORY_TITLES["v20_preview"] == "v2.0 Headless FLP Preview"
    assert flbench.CATEGORY_TITLES["v20_convergence"] == "v2.0 Closed-Loop Sound & Mix Convergence"
    assert flbench.CATEGORY_TITLES["v20_audio_ai"] == "v2.0 Neural Audio Intelligence"
    assert flbench.CATEGORY_TITLES["v20_platform"] == "v2.0 Script Studio, HTTP Auth & Console SSE"
    assert flbench.CATEGORY_TITLES["v20_ux_bench"] == "v2.0 Benchmark Suite & Compact UX Budget"
    assert all(n == 5 for n in counts.values())
    for task in BENCHMARK_TASKS:
        assert task.id.startswith(task.category + ".")
        assert task.title and callable(task.run)
    # Backwards-compatible package aliases
    assert flbench.TASKS is BENCHMARK_TASKS
    assert flbench.run_benchmark is run_flbench
    assert flbench.format_report is format_markdown_report


def test_legacy_75_task_order_preserved() -> None:
    ids = [t.id for t in BENCHMARK_TASKS]
    assert ids[:5] == [
        "discovery.compact_budget",
        "discovery.router_dispatch",
        "discovery.search_tools",
        "discovery.enable_atomic",
        "discovery.bulk_redos",
    ]
    assert ids[60:65] == [
        "v11_ux_platform.mcp_rich_media_envelope",
        "v11_ux_platform.background_jobs_cancel",
        "v11_ux_platform.console_v2_and_resources",
        "v11_ux_platform.setup_and_audio_bundle",
        "v11_ux_platform.style_dna_and_prompts",
    ]
    assert ids[65:70] == [
        "v12_hardening.factory_patch_autograft",
        "v12_hardening.path_guard_sandbox",
        "v12_hardening.durable_state_roundtrip",
        "v12_hardening.gui_dpi_and_selftest",
        "v12_hardening.console_assets_and_docs_sync",
    ]
    assert ids[70:75] == [
        "v13_masterpiece.plugin_semantics_and_character",
        "v13_masterpiece.project_sync_handoff_and_banner",
        "v13_masterpiece.musical_critique_ears_v2",
        "v13_masterpiece.agent_trajectories_contract",
        "v13_masterpiece.bridge_ast_and_asio_selftest",
    ]
    assert ids[75:] == [
        "v20_preview.beat_render_speed_and_fidelity",
        "v20_preview.automation_volume_sweep",
        "v20_preview.muted_clip_and_track_honored",
        "v20_preview.broken_flp_audit_catches",
        "v20_preview.compact_fl_flp_preview_dispatch",
        "v20_convergence.synth_archetype_convergence",
        "v20_convergence.inverted_knob_adaptation_and_rollback",
        "v20_convergence.kick_bass_unmask_convergence",
        "v20_convergence.vocal_pocket_and_deess_convergence",
        "v20_convergence.multitrack_6_scenario_benchmark",
        "v20_audio_ai.crate_digger_opaque_semantic_ir",
        "v20_audio_ai.sqlite_v1_migration_and_40d_similarity",
        "v20_audio_ai.bass_stem_transcription_with_808_glide",
        "v20_audio_ai.harmonic_chord_transcription",
        "v20_audio_ai.groove_extraction_and_compact_dispatch",
        "v20_platform.script_studio_templates_and_simulation",
        "v20_platform.script_sandbox_blocks_escapes",
        "v20_platform.http_bearer_auth_and_transport_security",
        "v20_platform.console_sse_push_and_pin_isolation",
        "v20_platform.compact_script_generate_and_install_dryrun",
        "v20_ux_bench.compact_router_15_tools_under_30k",
        "v20_ux_bench.search_tools_finds_all_9_v20_tools",
        "v20_ux_bench.v20_path_guard_security",
        "v20_ux_bench.bench_suite_compare_engine",
        "v20_ux_bench.compile_preview_and_critique_e2e",
    ]


def test_v1_categories_cover_the_new_engines() -> None:
    ids = {t.id for t in BENCHMARK_TASKS}
    assert {
        "v1_compiler.patch_mine_index_search", "v1_compiler.flp_tx_lifecycle", "v1_compiler.fsc_roundtrip",
        "v1_compiler.ev234_automation", "v1_compiler.win_loopback_contract",
        "v1_production.oneshot_synth", "v1_production.drum_transcribe_swing", "v1_production.ears_pro_eq2_png",
        "v1_production.project_memory_sidecar", "v1_production.persistent_journal_and_console",
        "v11_binary.linked_automation", "v11_binary.mixer_routing_graph", "v11_binary.surgical_tx_and_diff",
        "v11_binary.odd_meter_and_full_notes", "v11_binary.multitrack_midi_to_flp",
        "v11_studio.blueprint_song_arranger", "v11_studio.kit_builder_and_preview",
        "v11_studio.takes_and_variations", "v11_studio.vocal_engine_and_balance",
        "v11_studio.role_balance_and_eq2_width",
        "v11_ux_platform.mcp_rich_media_envelope", "v11_ux_platform.background_jobs_cancel",
        "v11_ux_platform.console_v2_and_resources", "v11_ux_platform.setup_and_audio_bundle",
        "v11_ux_platform.style_dna_and_prompts",
        "v12_hardening.factory_patch_autograft", "v12_hardening.path_guard_sandbox",
        "v12_hardening.durable_state_roundtrip", "v12_hardening.gui_dpi_and_selftest",
        "v12_hardening.console_assets_and_docs_sync",
        "v13_masterpiece.plugin_semantics_and_character", "v13_masterpiece.project_sync_handoff_and_banner",
        "v13_masterpiece.musical_critique_ears_v2", "v13_masterpiece.agent_trajectories_contract",
        "v13_masterpiece.bridge_ast_and_asio_selftest",
        "v20_preview.beat_render_speed_and_fidelity", "v20_preview.automation_volume_sweep",
        "v20_preview.muted_clip_and_track_honored", "v20_preview.broken_flp_audit_catches",
        "v20_preview.compact_fl_flp_preview_dispatch",
        "v20_convergence.synth_archetype_convergence", "v20_convergence.inverted_knob_adaptation_and_rollback",
        "v20_convergence.kick_bass_unmask_convergence", "v20_convergence.vocal_pocket_and_deess_convergence",
        "v20_convergence.multitrack_6_scenario_benchmark",
        "v20_audio_ai.crate_digger_opaque_semantic_ir", "v20_audio_ai.sqlite_v1_migration_and_40d_similarity",
        "v20_audio_ai.bass_stem_transcription_with_808_glide", "v20_audio_ai.harmonic_chord_transcription",
        "v20_audio_ai.groove_extraction_and_compact_dispatch",
        "v20_platform.script_studio_templates_and_simulation", "v20_platform.script_sandbox_blocks_escapes",
        "v20_platform.http_bearer_auth_and_transport_security", "v20_platform.console_sse_push_and_pin_isolation",
        "v20_platform.compact_script_generate_and_install_dryrun",
        "v20_ux_bench.compact_router_15_tools_under_30k", "v20_ux_bench.search_tools_finds_all_9_v20_tools",
        "v20_ux_bench.v20_path_guard_security", "v20_ux_bench.bench_suite_compare_engine",
        "v20_ux_bench.compile_preview_and_critique_e2e",
    } <= ids


def test_tasks_see_sandboxed_patch_mine_and_checkpoint_paths(monkeypatch: pytest.MonkeyPatch) -> None:
    seen: dict[str, str | None] = {}

    def probe(tmp: Path) -> dict:
        for key in (
            "FLMCP_PATCH_MINE_DB",
            "FLMCP_CHECKPOINT_DIR",
            "FLMCP_JOURNAL_PATH",
            "FLMCP_STATE_DIR",
            "FLMCP_ALLOWED_DIRS",
            "FLMCP_FL_PRESET_DIR",
        ):
            seen[key] = os.environ.get(key)
        return {}

    fake = flbench.BenchmarkTask("v1_compiler.probe", "v1_compiler", "Probe", probe)
    monkeypatch.setattr(flbench, "BENCHMARK_TASKS", (fake,))
    monkeypatch.setenv("FLMCP_PATCH_MINE_DB", "C:/real/patch_mine.sqlite3")
    monkeypatch.setenv("FLMCP_ALLOWED_DIRS", "C:/real/only_here")
    report = run_flbench()
    assert report["passed"] == 1
    assert seen["FLMCP_PATCH_MINE_DB"].endswith("_patch_mine.sqlite3") and "flbench_" in seen["FLMCP_PATCH_MINE_DB"]
    assert seen["FLMCP_CHECKPOINT_DIR"].endswith("_checkpoints") and "flbench_" in seen["FLMCP_CHECKPOINT_DIR"]
    assert seen["FLMCP_STATE_DIR"].endswith("_state") and "flbench_" in seen["FLMCP_STATE_DIR"]
    assert seen["FLMCP_JOURNAL_PATH"] is None
    assert seen["FLMCP_ALLOWED_DIRS"] is None
    assert seen["FLMCP_FL_PRESET_DIR"] is None
    assert os.environ["FLMCP_PATCH_MINE_DB"] == "C:/real/patch_mine.sqlite3"
    assert os.environ["FLMCP_ALLOWED_DIRS"] == "C:/real/only_here"


def test_category_and_task_filters() -> None:
    report = run_flbench(categories=["composition"])
    assert report["total"] == 5
    assert set(report["by_category"]) == {"composition"}
    assert all(r["category"] == "composition" for r in report["results"])

    one = run_flbench(task_ids=["reliability.action_journal"])
    assert one["total"] == 1 and one["results"][0]["id"] == "reliability.action_journal"

    with pytest.raises(ValueError, match="Unknown categories"):
        run_flbench(categories=["nope"])
    with pytest.raises(ValueError, match="Unknown task ids"):
        run_flbench(task_ids=["nope.task"])


def test_failures_are_captured_not_raised(monkeypatch: pytest.MonkeyPatch) -> None:
    def boom(tmp: Path) -> dict:
        flbench._check(False, "deliberate")
        return {}

    fake = flbench.BenchmarkTask("composition.fake", "composition", "Fake", boom)
    monkeypatch.setattr(flbench, "BENCHMARK_TASKS", (fake,))
    report = run_flbench()
    assert report["ok"] is False and report["failed"] == 1 and report["pass_rate"] == 0.0
    row = report["results"][0]
    assert row["passed"] is False and "deliberate" in row["error"]
    md = format_markdown_report(report)
    assert "### Failures" in md and "deliberate" in md


def test_markdown_report_formats_cleanly() -> None:
    report = run_flbench(categories=["sound_design"])
    md = format_markdown_report(report)
    assert md.startswith("## FLBench")
    assert "5/5 tasks passed (100.0%)" in md
    assert "| Sound design | 5/5 | 100.0% |" in md
    assert md.count("✅") == 5 and "❌" not in md
    for line in md.splitlines():
        if line.startswith("|"):
            assert line.endswith("|")
    json.dumps(report)  # the report is JSON-serialisable


def test_v13_masterpiece_category_passes_5_of_5() -> None:
    report = run_flbench(categories=["v13_masterpiece"])
    failures = {r["id"]: r["error"] for r in report["results"] if not r["passed"]}
    assert not failures, failures
    assert report["ok"] is True
    assert report["total"] == 5 and report["passed"] == 5 and report["failed"] == 0
    assert report["pass_rate"] == 100.0
    md = format_markdown_report(report)
    assert "| v1.3 Masterpiece Capabilities | 5/5 | 100.0% |" in md


def test_v20_categories_pass_25_of_25() -> None:
    v20_cats = ["v20_preview", "v20_convergence", "v20_audio_ai", "v20_platform", "v20_ux_bench"]
    report = run_flbench(categories=v20_cats)
    failures = {r["id"]: r["error"] for r in report["results"] if not r["passed"]}
    assert not failures, failures
    assert report["ok"] is True
    assert report["total"] == 25 and report["passed"] == 25 and report["failed"] == 0
    assert report["pass_rate"] == 100.0
    assert set(report["by_category"]) == set(v20_cats)
    md = format_markdown_report(report)
    assert "| v2.0 Headless FLP Preview | 5/5 | 100.0% |" in md
    assert "| v2.0 Closed-Loop Sound & Mix Convergence | 5/5 | 100.0% |" in md
    assert "| v2.0 Neural Audio Intelligence | 5/5 | 100.0% |" in md
    assert "| v2.0 Script Studio, HTTP Auth & Console SSE | 5/5 | 100.0% |" in md
    assert "| v2.0 Benchmark Suite & Compact UX Budget | 5/5 | 100.0% |" in md


def test_full_run_is_100_of_100() -> None:
    report = run_flbench()
    failures = {r["id"]: r["error"] for r in report["results"] if not r["passed"]}
    assert not failures, failures
    assert report["ok"] is True
    assert report["total"] == 100 and report["passed"] == 100 and report["failed"] == 0
    assert report["pass_rate"] == 100.0
    assert set(report["by_category"]) == set(CATEGORIES)
    assert report["total_ms"] < 120_000


def test_cli_markdown_and_strict(tmp_path: Path) -> None:
    out = tmp_path / "report.json"
    proc = subprocess.run(
        [sys.executable, str(ROOT / "scripts" / "run_flbench.py"), "--category", "reliability",
         "--task", "reliability.action_journal", "--json", str(out), "--markdown", "--strict"],
        capture_output=True, text=True, encoding="utf-8", timeout=300,
    )
    assert proc.returncode == 0, proc.stderr
    assert "## FLBench" in proc.stdout
    data = json.loads(out.read_text(encoding="utf-8"))
    assert data["total"] == 1 and data["passed"] == 1


def test_strict_fails_when_filters_select_nothing(tmp_path: Path) -> None:
    # The category and the task don't overlap: 0/0 must not pass as green.
    proc = subprocess.run(
        [sys.executable, str(ROOT / "scripts" / "run_flbench.py"), "--category", "composition",
         "--task", "reliability.action_journal", "--strict"],
        capture_output=True, text=True, encoding="utf-8", timeout=300,
    )
    assert proc.returncode == 1, proc.stdout + proc.stderr
    assert "0/0 passed" in proc.stdout
    assert flbench.strict_exit_code({"failed": 0, "total": 0}) == 1
    assert flbench.strict_exit_code({"failed": 0, "total": 3}) == 0
    assert flbench.strict_exit_code({"failed": 1, "total": 3}) == 1


def test_module_entrypoint_prints_json_only() -> None:
    env = {**os.environ, "PYTHONPATH": str(ROOT / "src")}
    proc = subprocess.run(
        [sys.executable, "-m", "fl_studio_mcp.flbench", "--json", "--task",
         "v1_production.persistent_journal_and_console", "--strict"],
        capture_output=True, text=True, encoding="utf-8", timeout=300, env=env,
    )
    assert proc.returncode == 0, proc.stderr
    report = json.loads(proc.stdout)
    assert report["total"] == 1 and report["passed"] == 1
    assert report["results"][0]["id"] == "v1_production.persistent_journal_and_console"

    empty = subprocess.run(
        [sys.executable, "-m", "fl_studio_mcp.flbench", "--json", "--category", "composition",
         "--task", "reliability.action_journal", "--strict"],
        capture_output=True, text=True, encoding="utf-8", timeout=300, env=env,
    )
    assert empty.returncode == 1, empty.stdout + empty.stderr
    assert json.loads(empty.stdout)["total"] == 0

    bad = subprocess.run(
        [sys.executable, "-m", "fl_studio_mcp.flbench", "--json", "--category", "nope"],
        capture_output=True, text=True, encoding="utf-8", timeout=300, env=env,
    )
    assert bad.returncode == 2 and "Unknown categories" in bad.stderr and not bad.stdout.strip()


def test_fl_run_benchmark_runs_isolated_from_the_server(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    from anyio import run
    from mcp.client import Client

    from fl_studio_mcp import action_journal, bridge_client, mix_session
    from fl_studio_mcp.server import build_app

    monkeypatch.setenv("FLMCP_TOOLSETS", "all")
    monkeypatch.delenv("FLMCP_DISABLE_TOOLS", raising=False)
    monkeypatch.setenv("FLMCP_BRIDGE_DIR", str(tmp_path / "live_bridge"))
    monkeypatch.setattr(bridge_client, "_singleton", None)

    # Running FLBench inside the server process is exactly what must not happen.
    def in_process(**_kw: object) -> dict:
        raise AssertionError("FLBench ran inside the MCP server process")

    monkeypatch.setattr(flbench, "run_flbench", in_process)
    env_before = dict(os.environ)
    bridge_before = bridge_client.get_client().bridge_dir
    globals_before = (action_journal.get_client, mix_session.restore)

    async def exercise() -> tuple:
        async with Client(build_app()) as client:
            res = await client.call_tool("fl_run_benchmark", {"task_ids": ["reliability.action_journal"]})
            bad = await client.call_tool("fl_run_benchmark", {"categories": ["nope"]})
            return res, bad

    res, bad = run(exercise)
    assert not res.is_error, res.content[0].text
    assert res.structured_content["total"] == 1 and res.structured_content["passed"] == 1
    assert bad.is_error and "Unknown categories" in bad.content[0].text
    assert dict(os.environ) == env_before
    assert bridge_client.get_client().bridge_dir == bridge_before
    assert (action_journal.get_client, mix_session.restore) == globals_before


def test_run_flbench_does_not_leak_durable_singletons_or_user_state(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path,
) -> None:
    from fl_studio_mcp import job_manager, project_sync, server, session_console, state_store, variations
    from fl_studio_mcp.tools import project as project_tools

    fake_home = tmp_path / "home"
    fake_home.mkdir()
    monkeypatch.setenv("HOME", str(fake_home))
    monkeypatch.setenv("USERPROFILE", str(fake_home))
    monkeypatch.delenv(state_store.STATE_DIR_ENV, raising=False)
    monkeypatch.delenv(state_store.PERSIST_STATE_ENV, raising=False)

    prev_tx_mgr = project_tools._TX_MANAGER
    prev_takes_store = variations._STORE
    prev_job_mgr = job_manager._default
    prev_sync_tracker = project_sync._default
    with server._DURABLE_STATE_LOCK:
        prev_durable_cfg = server._DURABLE_STATE_CONFIG
    prev_sync_state = session_console.get_sync_state()
    assert prev_tx_mgr._persist_pending is False

    report = run_flbench(
        task_ids=[
            "discovery.compact_budget",
            "v12_hardening.durable_state_roundtrip",
            "v13_masterpiece.project_sync_handoff_and_banner",
            "v20_preview.compact_fl_flp_preview_dispatch",
            "v20_platform.console_sse_push_and_pin_isolation",
        ]
    )
    assert report["ok"] is True and report["passed"] == 5
    assert project_tools._TX_MANAGER is prev_tx_mgr
    assert project_tools._TX_MANAGER._persist_pending is False
    assert variations._STORE is prev_takes_store
    assert job_manager._default is prev_job_mgr
    assert project_sync._default is prev_sync_tracker
    with server._DURABLE_STATE_LOCK:
        assert server._DURABLE_STATE_CONFIG == prev_durable_cfg
    assert session_console.get_sync_state() == prev_sync_state
    assert not (fake_home / ".flmcp" / "state").exists()

    # Pre-existing sync tracker, durable state config, and console sync state must be preserved intact,
    # even when a task enables persistence and replaces all singletons.
    outer_tracker = project_sync.ProjectSyncTracker(persist=False)
    outer_sync_state = {"state": "in_sync", "project_name": "Outer.flp"}
    outer_durable_cfg = (True, tmp_path / "outer_host_state")
    with project_sync._default_lock:
        project_sync._default = outer_tracker
    with server._DURABLE_STATE_LOCK:
        server._DURABLE_STATE_CONFIG = outer_durable_cfg
    session_console.record_sync_state(outer_sync_state)
    replaced_job_mgr: list[job_manager.BackgroundJobManager] = []
    replaced_sync_tracker: list[project_sync.ProjectSyncTracker] = []
    seen_persist_env: list[str | None] = []

    def mutate_singletons(task_tmp: Path) -> dict:
        seen_persist_env.append(os.environ.get(state_store.PERSIST_STATE_ENV))
        with flbench._env(FLMCP_PERSIST_STATE="1", FLMCP_STATE_DIR=str(task_tmp / "mut_state")):
            assert server._configure_durable_state() is True
            jm = job_manager.get_job_manager()
            replaced_job_mgr.append(jm)
            snap = jm.submit("probe", lambda _j: {"ok": True}, label="mut-job")
            jm.result(snap["job_id"], wait_sec=5.0)
            st = project_sync.configure_sync_tracker(persist=True, state_dir=task_tmp / "mut_state")
            replaced_sync_tracker.append(st)
            session_console.record_sync_state({"state": "disk_ahead", "project_name": "Inner.flp"})
        return {}

    fake_task = flbench.BenchmarkTask("v12_hardening.mutate_probe", "v12_hardening", "Mutate probe", mutate_singletons)
    monkeypatch.setattr(flbench, "BENCHMARK_TASKS", (fake_task,))
    try:
        mut_report = run_flbench()
        assert mut_report["ok"] is True and mut_report["passed"] == 1
        assert seen_persist_env == ["0"]
        assert len(replaced_job_mgr) == 1
        assert replaced_job_mgr[0]._persist is False
        assert replaced_job_mgr[0]._closed is True
        assert len(replaced_sync_tracker) == 1
        assert replaced_sync_tracker[0]._persist is False
        assert project_tools._TX_MANAGER is prev_tx_mgr
        assert project_tools._TX_MANAGER._persist_pending is False
        assert variations._STORE is prev_takes_store
        assert job_manager._default is prev_job_mgr
        assert project_sync._default is outer_tracker
        assert outer_tracker._projects == {}
        with server._DURABLE_STATE_LOCK:
            assert server._DURABLE_STATE_CONFIG == outer_durable_cfg
        assert session_console.get_sync_state() == {"state": "in_sync", "project_name": "Outer.flp"}
        assert not (fake_home / ".flmcp" / "state").exists()
    finally:
        with project_sync._default_lock:
            project_sync._default = prev_sync_tracker
        with server._DURABLE_STATE_LOCK:
            server._DURABLE_STATE_CONFIG = prev_durable_cfg
        if prev_sync_state is None:
            session_console.reset_sync_state()
        else:
            session_console.record_sync_state(prev_sync_state)
