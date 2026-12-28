"""Exercise the same safety assertions against archived main and the candidate (offline)."""
from __future__ import annotations

import argparse
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import xml.etree.ElementTree as ET

from measure_workflows import snapshot
from session_report import BASE

CASES = (
    "test_file_bridge.py::test_clear_then_add_is_one_reversible_replacement",
    "test_tools_project_v11.py::test_peer_cannot_append_unapproved_edits",
    "test_r3_server_ux_fixes.py::test_version_rollback_resolves_head_in_summary",
    "test_r3_server_ux_fixes.py::test_missing_head_cannot_approve_a_future_version",
    "test_sound_design.py::test_same_name_and_count_cannot_move_a_cutoff_plan_to_master_volume",
    "test_sound_design.py::test_bad_value_never_publishes_zero_in_a_patch",
    "test_setup_service.py::test_install_reports_unfinished_midi_steps",
    "test_setup_service.py::test_install_reports_each_failed_version_and_keeps_successes",
    "test_sound_design.py::test_warm_mapping_observes_new_roles_on_previously_unmapped_controls",
    "test_sound_design.py::test_full_patch_keeps_unnamed_rows_and_never_saves_a_prefix",
    "test_sound_design.py::test_shape_rejects_layout_change_between_plan_and_backup",
    "test_sound_design.py::test_changed_layout_cannot_retarget_a_saved_patch",
)
FOLLOWUP = (
    "test_sound_design.py::test_variations_reject_reassigned_controls",
    "test_sound_design.py::test_design_checks_layout_after_audition_even_on_rollback",
    "test_sound_design.py::test_failed_backup_cleans_only_its_own_audition",
)
BOUNDS = (
    "test_bridge_handlers.py::test_warm_map_bounds_actual_fl_reads",
    "test_sound_design.py::test_blank_plugin_cannot_publish_patch",
    "test_sound_design.py::test_patch_requires_identity_before_any_undo_or_write",
)
SLOTS = ("test_bridge_handlers.py::test_unreadable_slot_never_becomes_an_empty_checkpoint",)
RECOVERY = (
    "test_bridge_handlers.py::test_invalid_fx_read_cannot_become_a_restore_target",
    "test_mix_session.py::test_invalid_checkpoint_slot_rejected_before_writing",
    "test_sound_design.py::test_variation_recording_ownership",
    "test_bridge_handlers.py::test_guarded_patch_receipt_counts_only_accepted_writes",
    "test_sound_design.py::test_missing_setter_confirmations_are_not_retried",
)
WRITES = (
    "test_sound_design.py::test_swap_between_write_batches_stops_before_replacement",
    "test_sound_design.py::test_terminal_capture_cannot_claim_a_replacement_plugin",
    "test_bridge_handlers.py::test_last_moment_replacement_rejected_inside_callback",
)


def run(ref, folder, cases):
    tests = Path(__file__).resolve().parents[1] / "tests"
    source = snapshot(ref, folder / "tree")
    if source.parent == folder / "tree":
        # Bridge tests load the script relative to their own file. Run the
        # same tests beside each archived bridge, not the current checkout.
        local = source.parent / "tests"
        local.mkdir()
        # test_file_bridge imports its registrar from test_fl_windows.
        for name in {"conftest.py", "test_fl_windows.py", "test_bridge_handlers.py",
                     *(case.split("::")[0] for case in cases)}:
            shutil.copyfile(tests / name, local / name)
        shutil.copyfile(tests.parent / "conftest.py", local.parent / "conftest.py")
        tests = local
    report = folder / "result.xml"
    env = dict(os.environ, PYTHONPATH=str(source), PYTHONUTF8="1",
               FLMCP_STATE_DIR=str(folder / "state"), FLMCP_BRIDGE_DIR=str(folder / "bridge"),
               FLMCP_JOURNAL_PERSIST="0")
    # native_piano_roll places the script and the queue together in pytest's tmp_path.
    for key in ("FLMCP_PIANO_ROLL_DIR", "FLMCP_USER_DATA_DIR"):
        env.pop(key, None)
    # Verify the path even when another checkout is installed in editable mode.
    subprocess.run([sys.executable, "-c", "import fl_studio_mcp as m, pathlib, sys; "
                    "assert pathlib.Path(m.__file__).resolve().parents[1] == pathlib.Path(sys.argv[1])",
                    str(source)], cwd=folder, env=env, check=True)
    proc = subprocess.run([sys.executable, "-m", "pytest", "-qo", "pythonpath=", "--tb=short",
                           f"--junitxml={report}", *(str(tests / case) for case in cases)], cwd=folder, env=env)
    if proc.returncode not in (0, 1):
        proc.check_returncode()
    rows = ET.parse(report).findall(".//testcase")
    assert rows and not any(r.find("error") is not None or r.find("skipped") is not None for r in rows)
    return {r.get("name"): r.find("failure") is None for r in rows}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--head", default="HEAD")
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--followup", action="store_true", help="Include the second review and its intermediate commits")
    group.add_argument("--bounds", action="store_true", help="Check callback work and blank plugin identity")
    group.add_argument("--slots", action="store_true", help="Reject incomplete FX racks in the actual bridge")
    group.add_argument("--writes", action="store_true", help="Exercise mid-restore and final audition changes")
    group.add_argument("--recovery", action="store_true", help="Exercise unavailable controls and partial operations")
    group.add_argument("--display", action="store_true", help="Distinguish accepted writes from display failures")
    group.add_argument("--readback", action="store_true", help="Restore after display and variation failures")
    group.add_argument("--progress", action="store_true", help="Check post-edit receipts and recovery snapshots")
    group.add_argument("--presentation", action="store_true", help="Separate normalized edits from displays and media")
    group.add_argument("--units", action="store_true", help="Check EQ step limits through real read handlers")
    group.add_argument("--semantic", action="store_true", help="Verify actual normalized values after a shape edit")
    group.add_argument("--capture", action="store_true", help="Exercise locked and lost recordings during capture")
    group.add_argument("--builtin-eq", action="store_true", help="Exercise partially lagging mixer EQ readbacks")
    group.add_argument("--probes", action="store_true", help="Check real-unit target identity and failed probes")
    group.add_argument("--precision", action="store_true", help="Check manual edits during a design audition")
    group.add_argument("--normalized", action="store_true", help="Check invalid plugin values and changed counts")
    group.add_argument("--layout", action="store_true", help="Change unmapped plugin controls during audition")
    group.add_argument("--limiter", action="store_true", help="Check all full-mix restore paths")
    group.add_argument("--pitcher", action="store_true", help="Verify actual normalized vocal control values")
    group.add_argument("--speed", action="store_true", help="Check Pitcher readings against its observed steps")
    group.add_argument("--exact", action="store_true", help="Replay patch values at the original FL precision")
    group.add_argument("--design-rollback", action="store_true", help="Verify automatic rollback before cleanup")
    group.add_argument("--coupled", action="store_true", help="Check all controls after a coupled plugin rollback")
    group.add_argument("--ceiling", action="store_true", help="Require exact Master ceiling rollback")
    group.add_argument("--dispatch", action="store_true", help="Separate failed design checks from sent writes")
    group.add_argument("--master-layout", action="store_true", help="Check all limiter addresses before probing")
    group.add_argument("--publication", action="store_true", help="Distinguish unpublished commands from lost replies")
    group.add_argument("--variation-reset", action="store_true", help="Verify variation recovery with unreadable knobs")
    group.add_argument("--callback", action="store_true", help="Separate guard failures from potentially applied edits")
    group.add_argument("--getters", action="store_true", help="Separate label and value failures during reset")
    group.add_argument("--sparse", action="store_true", help="Preserve nonordinal plug-in addresses and siblings")
    group.add_argument("--eq-read", action="store_true", help="Bound EQ edits after incomplete physical readings")
    group.add_argument("--adapters", action="store_true", help="Exercise nonordinal and single-call readers across tools")
    group.add_argument("--fit-slots", action="store_true", help="Do not apply a fit to a slot missing from the plan")
    group.add_argument("--page-formats", action="store_true", help="Check ID aliases and separately reported counts")
    group.add_argument("--limiter-pages", action="store_true", help="Check Master addresses beyond the semantic window")
    group.add_argument("--iterations", action="store_true", help="Confirm FX slots in iterative EQ fits")
    group.add_argument("--adapter-contracts", action="store_true", help="Check inline counts, displays and FX names")
    group.add_argument("--count-rpc", action="store_true", help="Check declined count methods through protocol 2")
    group.add_argument("--mix-scope", action="store_true", help="Preserve manual changes across full mix recovery")
    group.add_argument("--best-scope", action="store_true", help="Scope sound recovery to the accepted audition")
    group.add_argument("--eq-refusal", action="store_true", help="Check real bridge EQ refusals before recovery")
    group.add_argument("--unrelated-fx", action="store_true", help="Recover with a broken unrelated FX getter")
    group.add_argument("--track-refusal", action="store_true", help="Distinguish track refusal from setter failure")
    group.add_argument("--tx-history", action="store_true", help="Check refused commits with pending version recovery")
    args = parser.parse_args()
    cases = CASES + FOLLOWUP if args.followup else CASES
    refs = [BASE, "3a85511", "64fb7f8", args.head] if args.followup else [BASE, args.head]
    if args.bounds:
        cases = BOUNDS
        refs = [BASE, "8c1fd97", args.head]
    if args.slots:
        cases = SLOTS
        refs = [BASE, "6af2de7", args.head]
    if args.writes:
        cases = WRITES
        refs = [BASE, "6af2de7", args.head]
    if args.recovery:
        cases = RECOVERY
        refs = [BASE, "18d2c03", "40254b2", args.head]
    if args.display:
        cases = ("test_bridge_handlers.py::test_post_set_display_failure",
                 "test_bridge_handlers.py::test_normalized_set_keeps_value_on_display_failure")
        refs = [BASE, "f2b4ca0", args.head]
    if args.readback:
        cases = ("test_bridge_handlers.py::test_restore_after_display_failure",
                 "test_bridge_handlers.py::test_optional_display_does_not_weaken_required_reads",
                 "test_bridge_handlers.py::test_variation_display_recovery",
                 "test_r4_render_kit_var_fixes.py::test_plugin_variations_dry_run_is_pure_and_real_run_tags_baseline_and_restores")
        refs = [BASE, "ecef5bc", "835c70c", args.head]
    if args.progress:
        cases = ("test_sound_design.py::test_post_edit_recovery_names_backup_and_writes",
                 "test_sound_design.py::test_interrupted_edit_recovery")
        refs = [BASE, "d4c0266", args.head]
    if args.presentation:
        cases = ("test_sound_design.py::test_optional_display_during_planning",
                 "test_sound_design.py::test_missing_shape_media_is_reported",
                 "test_sound_design.py::test_missing_variation_media_is_reported")
        refs = [BASE, "d4c0266", "f5db9b6", args.head]
    if args.units:
        cases = ("test_ears_pro.py::test_eq2_fit_observes_physical_limits_on_display_failure",)
        refs = [BASE, "37ed74a", args.head]
    if args.semantic:
        cases = ("test_bridge_handlers.py::test_semantic_control_checks_real_value_after_acknowledgement",)
        refs = [BASE, "37ed74a", "278f3cc", args.head]
    if args.capture:
        cases = ("test_sound_design.py::test_locked_audition_does_not_replace_failure",
                 "test_sound_design.py::test_audition_lost_at_note_off")
        refs = [BASE, "37ed74a", args.head]
    if args.builtin_eq:
        cases = ("test_bridge_handlers.py::test_eq_frequency_with_partial_readback",)
        refs = [BASE, "43edcc5", args.head]
    if args.probes:
        cases = ("test_bridge_handlers.py::test_semantic_probe_identity_and_recovery",
                 "test_bridge_handlers.py::test_display_probe_restores_original_on_failure",
                 "test_bridge_handlers.py::test_direct_probe_cannot_write_a_replacement")
        refs = [BASE, "cf6d47f", args.head]
    if args.precision:
        cases = ("test_sound_design.py::test_design_detects_small_manual_changes",)
        refs = [BASE, "cf6d47f", args.head]
    if args.normalized:
        cases = ("test_bridge_handlers.py::test_unreadable_normalized_control",
                 "test_bridge_handlers.py::test_semantic_readback_must_match_known_count",
                 "test_sound_design.py::test_bad_saved_patch_value_cannot_reach_undo",
                 "test_mix_session.py::test_invalid_checkpoint_plugin_value")
        refs = [BASE, "22e7d32", args.head]
    if args.layout:
        cases = ("test_bridge_handlers.py::test_design_pins_unmapped_labels_through_first_audition",
                 "test_sound_design.py::test_unmapped_change_after_semantic_limit",
                 "test_sound_design.py::test_design_reads_one_inventory_before_first_audition")
        refs = [BASE, "37ddc74", args.head]
    if args.limiter:
        cases = ("test_mix_plugin_recovery.py::test_full_mix_restore",)
        refs = [BASE, "1d4a237", args.head]
    if args.pitcher:
        cases = ("test_mix_plugin_recovery.py::test_vocal_readback",)
        refs = [BASE, "413b817", args.head]
    if args.speed:
        cases = ("test_mix_plugin_recovery.py::test_pitcher_speed_grid",)
        refs = [BASE, "4d10280", args.head]
    if args.exact:
        cases = ("test_mix_plugin_recovery.py::test_exact_patch_replay",)
        refs = [BASE, "5ab853e", args.head]
    if args.design_rollback:
        cases = ("test_mix_plugin_recovery.py::test_design_rollback",)
        refs = [BASE, "2ca3f1a", args.head]
    if args.coupled:
        cases = ("test_mix_plugin_recovery.py::test_coupled_design",)
        refs = [BASE, "77b125f", args.head]
    if args.ceiling:
        cases = ("test_mix_plugin_recovery.py::test_exact_ceiling",)
        refs = [BASE, "77b125f", args.head]
    if args.dispatch or args.master_layout:
        cases = (("test_mix_plugin_recovery.py::test_design_dispatch",
                  "test_sound_design.py::test_variations_only_reset_dispatched_batches")
                 if args.dispatch else ("test_mix_plugin_recovery.py::test_master_layout",))
        refs = [BASE, "6433d8e", *(["62ca03e"] if args.master_layout else []), args.head]
    if args.publication or args.variation_reset:
        cases = (("test_mix_plugin_recovery.py::test_setter_publication",)
                 if args.publication else ("test_mix_plugin_recovery.py::test_variation_reset",
                                           "test_mix_plugin_recovery.py::test_reset_second_batch"))
        refs = [BASE, "b3cc64a", *(["c069988"] if args.variation_reset else []), args.head]
    if args.callback or args.getters:
        cases = (("test_mix_plugin_recovery.py::test_callback_rejection",
                  "test_mix_plugin_recovery.py::test_partial_callback_rejection")
                 if args.callback else ("test_mix_plugin_recovery.py::test_recovery_getter",
                                        "test_mix_plugin_recovery.py::test_reset_getter_second_batch"))
        refs = [BASE, "1430680", *(["7a036e9"] if args.getters else []), args.head]
    if args.sparse or args.eq_read:
        cases = (("test_sound_design.py::test_sparse_plugin_backup",) if args.sparse
                 else ("test_ears_pro.py::test_eq2_incomplete_units",))
        refs = [BASE, "2ec9f5b", *(["32f9fa8"] if args.eq_read else []), args.head]
    if args.adapters:
        cases = tuple(f"test_inventory_adapters.py::test_{name}" for name in (
            "adapter_checkpoint", "adapter_disagreement", "direct_only_reader",
            "adapter_semantic_readback", "adapter_recovery", "adapter_second_batch",
        ))
        refs = [BASE, "231ee69", args.head]
    if args.fit_slots:
        cases = ("test_ears_pro.py::test_eq2_slot_discovery",)
        refs = [BASE, "231ee69", args.head]
    if args.page_formats:
        cases = ("test_inventory_adapters.py::TestPageFormats",
                 "test_variations.py::test_plugin_variations_dry_run_is_pure_in_memory",
                 "test_variations.py::test_plugin_variations_keep_restores_the_winner",
                 "test_mp3_ux_console_security.py::test_compact_plugins_auto_sets_mixer_location_for_master_name_and_slot")
        refs = [BASE, "2e62a72", args.head]
    if args.limiter_pages:
        cases = ("test_mix_plugin_recovery.py::test_limiter_page_addresses",)
        refs = [BASE, "2e62a72", args.head]
    if args.iterations:
        cases = ("test_ears_pro.py::test_iteration_slots",)
        refs = [BASE, "2e62a72", args.head]
    if args.adapter_contracts:
        cases = ("test_inventory_adapters.py::TestAdapterContracts",
                 "test_mix_plugin_recovery.py::test_limiter_slot_name")
        refs = [BASE, "0d75b85", args.head]
    if args.count_rpc:
        cases = ("test_inventory_adapters.py::test_missing_count_method",
                 "test_inventory_adapters.py::test_count_rpc_failure")
        refs = [BASE, "ea8c09a", args.head]
    if args.mix_scope:
        cases = ("test_mix_plugin_recovery.py::test_full_mix_preflight",
                 "test_mix_plugin_recovery.py::test_full_mix_scope")
        refs = [BASE, "205b68f", args.head]
    if args.best_scope:
        cases = ("test_mix_plugin_recovery.py::test_design_best_scope",)
        refs = [BASE, "8d08fcc", args.head]
    if args.eq_refusal:
        cases = ("test_mix_plugin_recovery.py::test_full_mix_eq_refusal", "test_bridge_handlers.py::test_eq_rejection")
        refs = [BASE, "8d08fcc", args.head]
    if args.unrelated_fx or args.track_refusal:
        case = "test_full_mix_unrelated_fx" if args.unrelated_fx else "test_mix_track_refusal"
        cases = ("test_mix_plugin_recovery.py::" + case,)
        refs = [BASE, "dbc124b", args.head]
    if args.tx_history:
        cases = ("test_tools_project_v11.py::test_tx_confirmation_preserves_pending_history",
                 "test_tools_project_v11.py::test_peer_cannot_append_unapproved_edits")
        refs = [BASE, "4c12c28", args.head]
    results = []
    for ref in refs:
        with tempfile.TemporaryDirectory() as folder:
            results.append(run(ref, Path(folder), cases))
    assert all(r.keys() == results[0].keys() for r in results)
    for name in results[0]:
        print(name, " -> ".join(str(r[name]) for r in results))
    for ref, row in zip(refs, results):
        print(ref, sum(row.values()), "/", len(row))
    assert all(results[-1].values())
