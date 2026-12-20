"""FLBench: fLMCP's offline engine self-test & benchmark suite.

100 deterministic tasks across 20 categories exercise the real engines (MCP
routing, composition, FLP compiler, stem separation, mixing, sound design,
sample library, reliability, v1.0 engines, v1.1 binary linking/routing,
surgical FLP edits, MIDI-to-FLP, blueprint arranger, kit builder, takes,
vocal engine, role balancing, MCP media/jobs, Session Console 2.0, setup,
Style DNA, v1.2 factory grafting, path sandbox, durable state, DPI &
console asset hardening, v1.3 Masterpiece semantic plugin ontology,
Live <-> Offline project sync, Ears 2.0 musical critique, 20-trajectory
agent eval, bridge AST/ASIO self-test, and v2.0 headless FLP preview,
closed-loop sound/mix convergence, Neural Audio Intelligence 2.0, Script
Studio / HTTP auth / Console SSE, and compact UX/benchmark suite) against
synthetic data, each inside its own temporary directory. No FL Studio is
needed.

Heavy dependencies (numpy, scipy, soundfile, librosa) are imported lazily inside
the tasks that need them, and this package never writes to stdout.
"""

from __future__ import annotations

import contextlib
import json
import logging
import tempfile
import time
from pathlib import Path
from typing import Any

from .. import __version__
from . import v0_core, v1_studio, v11_modern, v12_hardening, v13_masterpiece, v20_nextgen
from ._common import (
    CATEGORIES as _BASE_CATEGORIES,
    CATEGORY_TITLES as _BASE_CATEGORY_TITLES,
    _ISOLATED_ENV,
    BenchmarkFailure,
    BenchmarkTask,
    _am_f_c_g,
    _build_demo_flp,
    _check,
    _env,
    _fake_loudness,
    _FakeSynthClient,
    _fl_container,
    _flp_body,
    _mapped_serum,
    _noise_burst,
    _patched,
    _repo_root,
    _result_text,
    _run_mcp,
    _schema_chars,
    _serum_inventory,
    _sine,
    _src_dir,
    _task,
    _write_synthetic_mix,
    _write_wav16,
    strict_exit_code,
)
from .v0_core import (
    t_comp_bass_locked,
    t_comp_countermelody,
    t_comp_drum_variation,
    t_comp_key_chords,
    t_comp_transfer_groove,
    t_discovery_bulk_redos,
    t_discovery_compact_budget,
    t_discovery_enable_atomic,
    t_discovery_router_dispatch,
    t_discovery_search_tools,
    t_flp_arrange_cow,
    t_flp_audit,
    t_flp_binary_invariants,
    t_flp_diff,
    t_flp_roundtrip,
    t_mix_loudness_report,
    t_mix_master_iteration,
    t_mix_stereo_sign,
    t_mix_true_peak_rollback,
    t_mix_unmask_carve,
    t_sd_classifier,
    t_sd_morph,
    t_sd_mutate_locks,
    t_sd_shape_sound,
    t_sd_snapshot_roundtrip,
    t_stems_compact_router,
    t_stems_dsp_separation,
    t_stems_reject_nonfinite,
    t_stems_remix_lanes,
    t_stems_short_clips,
)
from .v1_studio import (
    _FX_STATE,
    _GEN_STATE,
    _MAC_REG_XML,
    _sample_pack,
    _write_patch_presets,
    _write_three_sections,
    t_lib_fade_in_pitch,
    t_lib_incremental,
    t_lib_key_bpm,
    t_lib_ogg_in_wav,
    t_lib_similarity,
    t_rel_journal,
    t_rel_lazy_imports,
    t_rel_mac_reg,
    t_rel_resolve_preset,
    t_rel_versions,
    t_v1_automation,
    t_v1_drum_swing,
    t_v1_ears_pro,
    t_v1_flp_tx,
    t_v1_fsc,
    t_v1_journal_console,
    t_v1_loopback,
    t_v1_oneshots,
    t_v1_patch_mine,
    t_v1_project_memory,
)
from .v11_modern import (
    t_v11_background_jobs_cancel,
    t_v11_blueprint_song_arranger,
    t_v11_console_v2_and_resources,
    t_v11_kit_builder_and_preview,
    t_v11_linked_automation,
    t_v11_mcp_rich_media_envelope,
    t_v11_mixer_routing_graph,
    t_v11_multitrack_midi_to_flp,
    t_v11_odd_meter_and_full_notes,
    t_v11_role_balance_and_eq2_width,
    t_v11_setup_and_audio_bundle,
    t_v11_style_dna_and_prompts,
    t_v11_surgical_tx_and_diff,
    t_v11_takes_and_variations,
    t_v11_vocal_engine_and_balance,
)
from .v12_hardening import (
    t_v12_console_assets_and_docs_sync,
    t_v12_durable_state_roundtrip,
    t_v12_factory_patch_autograft,
    t_v12_gui_dpi_and_selftest,
    t_v12_path_guard_sandbox,
)
from .v13_masterpiece import (
    t_v13_agent_trajectories_contract,
    t_v13_bridge_ast_and_asio_selftest,
    t_v13_musical_critique_ears_v2,
    t_v13_plugin_semantics_and_character,
    t_v13_project_sync_handoff_and_banner,
)
from .v20_nextgen import (
    V20_CATEGORIES,
    V20_CATEGORY_TITLES,
    t_v20_audio_ai_bass_stem_transcription_with_808_glide,
    t_v20_audio_ai_crate_digger_opaque_semantic_ir,
    t_v20_audio_ai_groove_extraction_and_compact_dispatch,
    t_v20_audio_ai_harmonic_chord_transcription,
    t_v20_audio_ai_sqlite_v1_migration_and_40d_similarity,
    t_v20_convergence_inverted_knob_adaptation_and_rollback,
    t_v20_convergence_kick_bass_unmask_convergence,
    t_v20_convergence_multitrack_6_scenario_benchmark,
    t_v20_convergence_synth_archetype_convergence,
    t_v20_convergence_vocal_pocket_and_deess_convergence,
    t_v20_platform_compact_script_generate_and_install_dryrun,
    t_v20_platform_console_sse_push_and_pin_isolation,
    t_v20_platform_http_bearer_auth_and_transport_security,
    t_v20_platform_script_sandbox_blocks_escapes,
    t_v20_platform_script_studio_templates_and_simulation,
    t_v20_preview_automation_volume_sweep,
    t_v20_preview_beat_render_speed_and_fidelity,
    t_v20_preview_broken_flp_audit_catches,
    t_v20_preview_compact_fl_flp_preview_dispatch,
    t_v20_preview_muted_clip_and_track_honored,
    t_v20_ux_bench_bench_suite_compare_engine,
    t_v20_ux_bench_compact_router_15_tools_under_30k,
    t_v20_ux_bench_compile_preview_and_critique_e2e,
    t_v20_ux_bench_search_tools_finds_all_9_v20_tools,
    t_v20_ux_bench_v20_path_guard_security,
)

log = logging.getLogger(__name__)

CATEGORIES: tuple[str, ...] = (*_BASE_CATEGORIES, "v13_masterpiece", *V20_CATEGORIES)
CATEGORY_TITLES: dict[str, str] = {
    **_BASE_CATEGORY_TITLES,
    "v13_masterpiece": "v1.3 Masterpiece Capabilities",
    **V20_CATEGORY_TITLES,
}

BENCHMARK_TASKS: tuple[BenchmarkTask, ...] = (
    *v0_core.TASKS,
    *v1_studio.TASKS,
    *v11_modern.TASKS,
    *v12_hardening.TASKS,
    *v13_masterpiece.TASKS,
    *v20_nextgen.TASKS,
)
TASKS: tuple[BenchmarkTask, ...] = BENCHMARK_TASKS


def _run_one(task: BenchmarkTask) -> dict[str, Any]:
    from .. import job_manager, project_sync, server as server_mod, session_console, variations
    from ..tools import project as project_tools

    start = time.perf_counter()
    details: dict[str, Any] = {}
    error: str | None = None
    passed = False
    with tempfile.TemporaryDirectory(prefix="flbench_", ignore_cleanup_errors=True) as raw_tmp:
        tmp = Path(raw_tmp).resolve()
        isolation = {k: None for k in _ISOLATED_ENV}
        isolation.update({
            "FLMCP_BRIDGE_DIR": str(tmp / "_bridge"),
            "FLMCP_PLUGIN_MAP_CACHE": str(tmp / "_plugin_maps.json"),
            "FLMCP_PATCH_STORE_DIR": str(tmp / "_patches"),
            "FLMCP_PATCH_MINE_DB": str(tmp / "_patch_mine.sqlite3"),
            "FLMCP_CHECKPOINT_DIR": str(tmp / "_checkpoints"),
            "FLMCP_SAMPLE_INDEX_DB": str(tmp / "_samples.sqlite3"),
            "FLMCP_MAC_REG_XML": str(tmp / "_reg.xml"),
            "FLMCP_USER_DATA_DIR": str(tmp / "_user_data"),
            "FLMCP_PROFILE_PATH": str(tmp / "_profile.json"),
            "FLMCP_STATE_DIR": str(tmp / "_state"),
            "FLMCP_PERSIST_STATE": "0",
        })
        prev_tx_mgr = project_tools._TX_MANAGER
        with variations._STORE_LOCK:
            prev_takes_store = variations._STORE
        with job_manager._default_lock:
            prev_job_mgr = job_manager._default
        with project_sync._default_lock:
            prev_sync_tracker = project_sync._default
        with server_mod._DURABLE_STATE_LOCK:
            prev_durable_cfg = server_mod._DURABLE_STATE_CONFIG
        prev_sync_state = session_console.get_sync_state()
        with _env(**isolation):
            try:
                with project_sync._default_lock:
                    project_sync._default = None
                with server_mod._DURABLE_STATE_LOCK:
                    server_mod._DURABLE_STATE_CONFIG = (False, None)
                session_console.reset_sync_state()
                details = task.run(tmp) or {}
                passed = True
            except Exception as exc:  # noqa: BLE001 - every failure becomes a result row
                error = f"{type(exc).__name__}: {exc}"
                log.debug("FLBench task %s failed", task.id, exc_info=True)
            finally:
                try:
                    with job_manager._default_lock:
                        cur_job_mgr = job_manager._default
                    if cur_job_mgr is not prev_job_mgr:
                        if cur_job_mgr is not None:
                            with cur_job_mgr._lock:
                                cur_job_mgr._persist = False
                            try:
                                cur_job_mgr.shutdown(wait=True)
                            finally:
                                with job_manager._default_lock:
                                    job_manager._default = prev_job_mgr
                        else:
                            with job_manager._default_lock:
                                job_manager._default = prev_job_mgr
                finally:
                    try:
                        with project_sync._default_lock:
                            cur_sync_tracker = project_sync._default
                            if cur_sync_tracker is not prev_sync_tracker and cur_sync_tracker is not None:
                                with cur_sync_tracker._lock:
                                    cur_sync_tracker._persist = False
                            project_sync._default = prev_sync_tracker
                    finally:
                        try:
                            if prev_sync_state is None:
                                session_console.reset_sync_state()
                            else:
                                session_console.record_sync_state(prev_sync_state)
                        finally:
                            with variations._STORE_LOCK:
                                variations._STORE = prev_takes_store
                            project_tools._TX_MANAGER = prev_tx_mgr
                            with server_mod._DURABLE_STATE_LOCK:
                                server_mod._DURABLE_STATE_CONFIG = prev_durable_cfg
    return {
        "id": task.id,
        "category": task.category,
        "title": task.title,
        "passed": passed,
        "elapsed_ms": round((time.perf_counter() - start) * 1000.0, 1),
        "details": details,
        "error": error,
    }


def run_flbench(*, categories: list[str] | None = None, task_ids: list[str] | None = None) -> dict[str, Any]:
    """Run the selected FLBench tasks (all 100 by default) and return a scorecard."""
    if categories:
        unknown = sorted(set(categories) - set(CATEGORIES))
        if unknown:
            raise ValueError(f"Unknown categories {unknown}; choose from {list(CATEGORIES)}")
    if task_ids:
        known = {t.id for t in BENCHMARK_TASKS}
        unknown = sorted(set(task_ids) - known)
        if unknown:
            raise ValueError(f"Unknown task ids {unknown}")
    selected = [
        t for t in BENCHMARK_TASKS
        if (not categories or t.category in categories) and (not task_ids or t.id in task_ids)
    ]
    start = time.perf_counter()
    results = [_run_one(t) for t in selected]
    total_ms = round((time.perf_counter() - start) * 1000.0, 1)
    passed = sum(1 for r in results if r["passed"])
    by_category: dict[str, dict[str, Any]] = {}
    for cat in CATEGORIES:
        rows = [r for r in results if r["category"] == cat]
        if not rows:
            continue
        ok = sum(1 for r in rows if r["passed"])
        by_category[cat] = {
            "total": len(rows),
            "passed": ok,
            "failed": len(rows) - ok,
            "pass_rate": round(100.0 * ok / len(rows), 1),
            "elapsed_ms": round(sum(r["elapsed_ms"] for r in rows), 1),
        }
    total = len(results)
    return {
        "ok": total > 0 and passed == total,
        "version": __version__,
        "total": total,
        "passed": passed,
        "failed": total - passed,
        "pass_rate": round(100.0 * passed / total, 1) if total else 0.0,
        "total_ms": total_ms,
        "by_category": by_category,
        "results": results,
    }


def format_markdown_report(report: dict[str, Any]) -> str:
    """Render a README-ready Markdown scorecard for an FLBench report."""
    lines = [
        f"## FLBench — fLMCP {report.get('version', '?')}",
        "",
        f"**{report['passed']}/{report['total']} tasks passed ({report['pass_rate']:.1f}%)** "
        f"in {report['total_ms'] / 1000.0:.1f} s, offline, with no FL Studio running.",
        "",
        "| Category | Passed | Pass rate | Time |",
        "| --- | ---: | ---: | ---: |",
    ]
    for cat, row in report.get("by_category", {}).items():
        lines.append(
            f"| {CATEGORY_TITLES.get(cat, cat)} | {row['passed']}/{row['total']} | "
            f"{row['pass_rate']:.1f}% | {row['elapsed_ms'] / 1000.0:.2f} s |"
        )
    lines += ["", "| Task | Result | Time |", "| --- | :---: | ---: |"]
    for r in report.get("results", []):
        mark = "✅" if r["passed"] else "❌"
        title = str(r["title"]).replace("|", "\\|")
        lines.append(f"| `{r['id']}` — {title} | {mark} | {r['elapsed_ms']:.0f} ms |")
    failures = [r for r in report.get("results", []) if not r["passed"]]
    if failures:
        lines += ["", "### Failures", ""]
        for r in failures:
            err = str(r.get("error") or "").replace("\n", " ")
            lines.append(f"- `{r['id']}`: {err}")
    return "\n".join(lines) + "\n"


# Backwards-compatible aliases
run_benchmark = run_flbench
format_report = format_markdown_report


def main(argv: list[str] | None = None) -> int:
    """`python -m fl_studio_mcp.flbench`: run FLBench in this process and print the report.

    `fl_run_benchmark` runs this in a child process, so the sandboxing below (environment
    overrides, patched module globals) never touches the live MCP server.
    """
    import argparse
    import sys

    parser = argparse.ArgumentParser(prog="python -m fl_studio_mcp.flbench", description="Run FLBench offline.")
    parser.add_argument("--category", action="append", help="Run only this category (repeatable).")
    parser.add_argument("--task", action="append", help="Run only this task id (repeatable).")
    out = parser.add_mutually_exclusive_group()
    out.add_argument("--json", action="store_true", help="Print the full JSON report.")
    out.add_argument("--markdown", action="store_true", help="Print a Markdown scorecard.")
    parser.add_argument("--strict", action="store_true", help="Exit 1 if any task fails or none ran.")
    args = parser.parse_args(argv)

    stdout = sys.stdout
    reconfigure = getattr(stdout, "reconfigure", None)
    if reconfigure is not None:  # Windows consoles default to cp1252, which lacks ✅/❌/≤
        reconfigure(encoding="utf-8", errors="replace")
    try:
        # Whatever a task prints goes to stderr: stdout carries only the report.
        with contextlib.redirect_stdout(sys.stderr):
            report = run_flbench(categories=args.category, task_ids=args.task)
    except ValueError as exc:
        sys.stderr.write(f"error: {exc}\n")
        return 2

    if args.json:
        stdout.write(json.dumps(report, default=str) + "\n")
    elif args.markdown:
        stdout.write(format_markdown_report(report))
    else:
        stdout.write(
            f"FLBench {report['version']}: {report['passed']}/{report['total']} passed "
            f"({report['pass_rate']:.1f}%) in {report['total_ms'] / 1000.0:.1f} s\n"
        )
    stdout.flush()
    return strict_exit_code(report) if args.strict else 0


__all__ = [
    "BENCHMARK_TASKS",
    "CATEGORIES",
    "CATEGORY_TITLES",
    "TASKS",
    "BenchmarkFailure",
    "BenchmarkTask",
    "format_markdown_report",
    "format_report",
    "main",
    "run_benchmark",
    "run_flbench",
    "strict_exit_code",
]

# Re-export helpers and task callables cleanly for external introspection/tests.
_REEXPORTS = (
    _FX_STATE,
    _GEN_STATE,
    _MAC_REG_XML,
    _FakeSynthClient,
    _am_f_c_g,
    _build_demo_flp,
    _check,
    _env,
    _fake_loudness,
    _fl_container,
    _flp_body,
    _mapped_serum,
    _noise_burst,
    _patched,
    _repo_root,
    _result_text,
    _run_mcp,
    _sample_pack,
    _schema_chars,
    _serum_inventory,
    _sine,
    _src_dir,
    _task,
    _write_patch_presets,
    _write_synthetic_mix,
    _write_three_sections,
    _write_wav16,
    t_comp_bass_locked,
    t_comp_countermelody,
    t_comp_drum_variation,
    t_comp_key_chords,
    t_comp_transfer_groove,
    t_discovery_bulk_redos,
    t_discovery_compact_budget,
    t_discovery_enable_atomic,
    t_discovery_router_dispatch,
    t_discovery_search_tools,
    t_flp_arrange_cow,
    t_flp_audit,
    t_flp_binary_invariants,
    t_flp_diff,
    t_flp_roundtrip,
    t_lib_fade_in_pitch,
    t_lib_incremental,
    t_lib_key_bpm,
    t_lib_ogg_in_wav,
    t_lib_similarity,
    t_mix_loudness_report,
    t_mix_master_iteration,
    t_mix_stereo_sign,
    t_mix_true_peak_rollback,
    t_mix_unmask_carve,
    t_rel_journal,
    t_rel_lazy_imports,
    t_rel_mac_reg,
    t_rel_resolve_preset,
    t_rel_versions,
    t_sd_classifier,
    t_sd_morph,
    t_sd_mutate_locks,
    t_sd_shape_sound,
    t_sd_snapshot_roundtrip,
    t_stems_compact_router,
    t_stems_dsp_separation,
    t_stems_reject_nonfinite,
    t_stems_remix_lanes,
    t_stems_short_clips,
    t_v1_automation,
    t_v1_drum_swing,
    t_v1_ears_pro,
    t_v1_flp_tx,
    t_v1_fsc,
    t_v1_journal_console,
    t_v1_loopback,
    t_v1_oneshots,
    t_v1_patch_mine,
    t_v1_project_memory,
    t_v11_background_jobs_cancel,
    t_v11_blueprint_song_arranger,
    t_v11_console_v2_and_resources,
    t_v11_kit_builder_and_preview,
    t_v11_linked_automation,
    t_v11_mcp_rich_media_envelope,
    t_v11_mixer_routing_graph,
    t_v11_multitrack_midi_to_flp,
    t_v11_odd_meter_and_full_notes,
    t_v11_role_balance_and_eq2_width,
    t_v11_setup_and_audio_bundle,
    t_v11_style_dna_and_prompts,
    t_v11_surgical_tx_and_diff,
    t_v11_takes_and_variations,
    t_v11_vocal_engine_and_balance,
    t_v12_console_assets_and_docs_sync,
    t_v12_durable_state_roundtrip,
    t_v12_factory_patch_autograft,
    t_v12_gui_dpi_and_selftest,
    t_v12_path_guard_sandbox,
    t_v13_agent_trajectories_contract,
    t_v13_bridge_ast_and_asio_selftest,
    t_v13_musical_critique_ears_v2,
    t_v13_plugin_semantics_and_character,
    t_v13_project_sync_handoff_and_banner,
    t_v20_audio_ai_bass_stem_transcription_with_808_glide,
    t_v20_audio_ai_crate_digger_opaque_semantic_ir,
    t_v20_audio_ai_groove_extraction_and_compact_dispatch,
    t_v20_audio_ai_harmonic_chord_transcription,
    t_v20_audio_ai_sqlite_v1_migration_and_40d_similarity,
    t_v20_convergence_inverted_knob_adaptation_and_rollback,
    t_v20_convergence_kick_bass_unmask_convergence,
    t_v20_convergence_multitrack_6_scenario_benchmark,
    t_v20_convergence_synth_archetype_convergence,
    t_v20_convergence_vocal_pocket_and_deess_convergence,
    t_v20_platform_compact_script_generate_and_install_dryrun,
    t_v20_platform_console_sse_push_and_pin_isolation,
    t_v20_platform_http_bearer_auth_and_transport_security,
    t_v20_platform_script_sandbox_blocks_escapes,
    t_v20_platform_script_studio_templates_and_simulation,
    t_v20_preview_automation_volume_sweep,
    t_v20_preview_beat_render_speed_and_fidelity,
    t_v20_preview_broken_flp_audit_catches,
    t_v20_preview_compact_fl_flp_preview_dispatch,
    t_v20_preview_muted_clip_and_track_honored,
    t_v20_ux_bench_bench_suite_compare_engine,
    t_v20_ux_bench_compact_router_15_tools_under_30k,
    t_v20_ux_bench_compile_preview_and_critique_e2e,
    t_v20_ux_bench_search_tools_finds_all_9_v20_tools,
    t_v20_ux_bench_v20_path_guard_security,
)
