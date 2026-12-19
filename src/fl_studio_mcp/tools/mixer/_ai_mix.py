"""Automated AI mixing, gain staging, reference matching, unmasking, role balance, and stem bouncing."""

from __future__ import annotations

import logging
import math
from pathlib import Path
from typing import Annotated, Any, Callable, Literal

from mcp.server.mcpserver import Context
from pydantic import Field

from ... import path_guard
from ._helpers import _get_live_audio, _guard_optional_path, _pkg

log = logging.getLogger(__name__)


def register(tools: Any, *, refs: dict[str, Callable[..., Any]] | None = None) -> None:
    tool_refs = refs if refs is not None else {}

    @tools.write("Stage Mixer Gain", destructive=True)
    def mixer_gain_stage(
        listen_seconds: Annotated[
            float,
            Field(description="Duration in seconds (1.0..120.0, default 8.0) to measure held peaks per pass."),
        ] = 8.0,
        target_insert_db: Annotated[
            float,
            Field(description="Target maximum peak ceiling in dBFS for active insert tracks (default -12.0 dBFS)."),
        ] = -12.0,
        target_master_db: Annotated[
            float,
            Field(description="Target maximum peak ceiling in dBFS for the Master bus after inserts are staged (default -6.0 dBFS)."),
        ] = -6.0,
        start_bar: Annotated[
            float | None,
            Field(description="Optional 1-based inclusive Playlist start bar to audition the loudest section (restores transport afterward)."),
        ] = None,
        end_bar: Annotated[
            float | None,
            Field(description="Optional 1-based exclusive Playlist end bar to loop during metering (must exceed `start_bar`)."),
        ] = None,
        dry_run: Annotated[
            bool,
            Field(description="If True (default), measure peaks and return proposed dB adjustments without moving faders; set False to apply with an automatic checkpoint."),
        ] = True,
    ) -> dict[str, Any]:
        """Measure held peaks across active Mixer tracks and compute or apply peak-based gain staging to target dBFS headroom.

        Always preview with `dry_run=True` (default) first and get user approval before
        passing `dry_run=False`; applying automatically saves a `pre-gain-stage` mix
        checkpoint, adjusts inserts via `mixer_set_volume_db`, re-measures Master, adjusts
        Master, and verifies resulting peak headroom. Use `mixer_set_volume_db` instead for
        single-track fader adjustments.
        """
        pkg = _pkg()

        def measure():
            with pkg._section(start_bar, end_bar):
                held, _, _, _ = pkg._watch_peaks(listen_seconds, True)
            return held

        tracks = pkg.get_client().call("mixer.snapshot")["tracks"]
        peaks = measure()
        plan = pkg.mix_doctor.gain_plan(tracks, peaks, target_insert_db, target_master_db)
        result = {"ok": True, "dry_run": dry_run, "adjustments": plan, "applied": []}
        if dry_run or not plan:
            return result
        name = pkg.mix_session.automatic_name("pre-gain-stage")
        staged_tracks = sorted({0, *(row["track"] for row in plan)})
        pkg.mix_session.save(name, include_plugin_params=False, track_indices=staged_tracks)
        result["checkpoint"] = name

        def apply(row):
            info = tool_refs["mixer_set_volume_db"](row["track"], row["after_db"])
            result["applied"].append({**row, "verified": info["verified"], "actual_db": info["volume_db"]})
            result["ok"] = result["ok"] and info["verified"]

        try:
            for row in plan:
                if row["track"] != 0:
                    apply(row)
            peaks = measure()
            master = [t for t in tracks if t["index"] == 0]
            for row in pkg.mix_doctor.gain_plan(master, peaks, target_insert_db, target_master_db):
                apply(row)
                peaks = measure()
            result["insert_checks"] = [
                {"track": row["track"], "peak_dbfs": pkg.mix_doctor.to_db(peaks.get(row["track"])),
                 "target_dbfs": target_insert_db}
                for row in result["applied"] if row["track"] != 0]
            result["verified_peaks_dbfs"] = {i: pkg.mix_doctor.to_db(p) for i, p in peaks.items()}
            level = peaks.get(0)
            result["master_verified"] = bool(level and 20*math.log10(level) <= target_master_db + .05)
            result["ok"] = result["ok"] and result["master_verified"]
        except Exception as exc:
            result.update(ok=False, error=str(exc))
        return result

    @tools.write("Auto-Match Mix to Reference or Genre Profile", destructive=True)
    def mixer_auto_match_reference(
        reference_path: Annotated[
            str | None,
            Field(description="Optional path to a reference WAV/FLAC/MP3 audio file to match. Omit to use a built-in calibrated genre `profile`."),
        ] = None,
        profile: Annotated[
            Literal["modern_trap", "dnb", "streaming_pop", "house_club", "lofi_chill", "hiphop_boom_bap", "rock_master"] | None,
            Field(description="Built-in mastering target profile when `reference_path` is omitted (default `'streaming_pop'`)."),
        ] = None,
        target_lufs: Annotated[
            float | None,
            Field(description="Optional explicit integrated LUFS override (-30.0..-3.0); defaults to the reference file or genre profile LUFS."),
        ] = None,
        ceiling_dbtp: Annotated[
            float,
            Field(description="Maximum safe True Peak ceiling in dBTP (-6.0..0.0, default -1.0). Any iteration exceeding this triggers automatic trim or rollback."),
        ] = -1.0,
        seconds: Annotated[
            float,
            Field(description="Duration in seconds of each live loopback audition pass (0.5..30.0, default 4.0)."),
        ] = 4.0,
        start_bar: Annotated[
            float | None,
            Field(description="Optional 1-based inclusive Playlist start bar to loop (e.g. the loudest drop/chorus)."),
        ] = None,
        end_bar: Annotated[
            float | None,
            Field(description="Optional 1-based exclusive Playlist end bar to loop."),
        ] = None,
        max_iterations: Annotated[
            int,
            Field(description="Maximum closed-loop Measure -> Adjust -> Re-Measure passes when `dry_run=False` (1..4, default 2)."),
        ] = 2,
        adjust_eq: Annotated[
            bool,
            Field(description="If True (default), apply damped Master 3-band EQ corrections toward the target tonal curve."),
        ] = True,
        adjust_gain: Annotated[
            bool,
            Field(description="If True (default), trim/raise Master volume within safe True Peak headroom toward target LUFS."),
        ] = True,
        adjust_stereo: Annotated[
            bool,
            Field(description="If True (default), adjust Master stereo separation toward target stereo width and low-end mono correlation."),
        ] = True,
        backend: Annotated[
            Literal["auto", "wasapi_process", "wasapi", "coreaudio_tap", "input"],
            Field(description="Live audio capture backend: 'auto' (Windows WASAPI process/endpoint loopback / macOS CoreAudio Process Tap), 'wasapi_process', 'wasapi', 'coreaudio_tap', or 'input'."),
        ] = "auto",
        device: Annotated[
            str | None,
            Field(description="Optional case-insensitive loopback/input device name substring (see `audio_list_loopback_devices`)."),
        ] = None,
        dry_run: Annotated[
            bool,
            Field(description="If True (default), capture once, score against the target, and preview the exact planned Master adjustments without editing FL Studio; set False to run the closed-loop convergence engine."),
        ] = True,
        strict_fl_only: Annotated[
            bool,
            Field(description="If True, require process-isolated FL-only live audio capture and refuse desktop/browser fallback (default False)."),
        ] = False,
        ctx: Context | None = None,
    ) -> dict[str, Any]:
        """Run a closed-loop live Measure -> Adjust -> Re-Measure mastering pass on the Master track toward a reference audio file or genre profile.

        Captures live mix output via `mixer_listen`, computes damped Master EQ, gain/headroom,
        and stereo-separation deltas against either `reference_path` or one of 7 calibrated
        profiles (`modern_trap`, `dnb`, `streaming_pop`, `house_club`, `lofi_chill`,
        `hiphop_boom_bap`, `rock_master`), applies changes under a scoped Master checkpoint,
        and re-measures after each iteration. Automatically rolls back to the best-scoring
        checkpoint if True Peak exceeds `ceiling_dbtp` or composite error worsens. Records
        before/after A/B audio to the Session Console and MCP `_media` when captures exist.
        Always preview with `dry_run=True` first; requires `[audio]` extras for BS.1770 analysis.
        """
        pkg = _pkg()
        reference_path = _guard_optional_path(reference_path, mode="read", purpose="reference audio")
        if not 1 <= max_iterations <= 4:
            raise ValueError("max_iterations must be between 1 and 4")
        if reference_path is not None and not Path(reference_path).is_file():
            return {"ok": False, "error": f"reference_path not found: {reference_path}"}

        target = pkg.mix_converge.resolve_target(
            reference_path=reference_path,
            profile=profile,
            target_lufs=target_lufs,
            ceiling_dbtp=ceiling_dbtp,
        )
        client = pkg.get_client()
        forwarder = pkg.mcp_ux.make_progress_forwarder(ctx)

        def _prog(fraction: float, message: str) -> None:
            if forwarder is not None:
                forwarder(fraction, message)

        def _read_master_state() -> tuple[list[dict[str, Any]], float, float]:
            info = client.call("mixer.trackInfo", track=0)
            eq_resp = client.call("mixer.getEQ", track=0)
            eq_bands = eq_resp.get("bands") or []
            vol_db = float(info.get("volume_db") if info.get("volume_db") is not None else 0.0)
            stereo_sep = float(info.get("stereo_separation") if info.get("stereo_separation") is not None else 0.0)
            return eq_bands, vol_db, stereo_sep

        def _measure_now() -> dict[str, Any]:
            return tool_refs["mixer_listen"](
                seconds=seconds,
                start_bar=start_bar,
                end_bar=end_bar,
                target_lufs=target.integrated_lufs,
                backend=backend,
                device=device,
                strict_fl_only=strict_fl_only,
                include_media=True,
            )

        def _media_path(listen_res: dict[str, Any]) -> Path | None:
            entries = listen_res.get("_media") or []
            if entries and isinstance(entries[0], dict) and entries[0].get("path"):
                p = Path(str(entries[0]["path"]))
                return p if p.is_file() else None
            return None

        try:
            _prog(0.1, f"Capturing baseline mix for {target.label}")
            first_listen = _measure_now()
            if not first_listen.get("ok"):
                return first_listen
            measured = first_listen["loudness"]
            before_media = _media_path(first_listen)
            eq_bands, vol_db, stereo_sep = _read_master_state()
            first_plan = pkg.mix_converge.plan_master_iteration(
                measured, target, eq_bands, vol_db, stereo_sep,
                adjust_eq=adjust_eq, adjust_gain=adjust_gain, adjust_stereo=adjust_stereo,
            )
            if not first_plan.get("has_signal"):
                return {
                    "ok": False,
                    "dry_run": dry_run,
                    "error": "Captured silence — no measurable mix loudness or spectral energy.",
                    "hint": "Make sure FL Studio has audible tracks in the selected bar range and live loopback is active.",
                    "baseline_score": first_plan["scored"],
                }

            if dry_run or first_plan["converged"] or not first_plan["actions"]:
                _prog(1.0, "Reference match preview ready")
                preview_out: dict[str, Any] = {
                    "ok": True,
                    "dry_run": dry_run,
                    "target": {
                        "label": target.label,
                        "integrated_lufs": target.integrated_lufs,
                        "ceiling_dbtp": target.true_peak_ceiling_dbtp,
                        "width_side_mid": target.width_side_mid,
                        "bands_relative_db": target.bands_relative_db,
                    },
                    "baseline_score": first_plan["scored"],
                    "converged": first_plan["converged"],
                    "planned_actions": first_plan["actions"],
                    "available_profiles": sorted(pkg.mix_converge.GENRE_PROFILES),
                }
                if isinstance(first_listen.get("capture_provenance"), dict):
                    preview_out["capture_provenance"] = first_listen["capture_provenance"]
                return preview_out

            initial_cp = pkg.mix_session.automatic_name("pre-match-ref")
            pkg.mix_session.save(initial_cp, track_indices=[0], include_plugin_params=False)
            best_cp = initial_cp
            best_error = first_plan["scored"]["composite_error"]
            best_tp_excess = float(first_plan["scored"].get("true_peak_excess_db") or 0.0)
            best_after_media: Path | None = None
            best_after_loudness: dict[str, Any] | None = None
            iterations: list[dict[str, Any]] = []
            rolled_back = False
            cur_plan = first_plan

            try:
                client.call("project.saveUndo", name=f"fLMCP auto-match {target.label}")
                for step_num in range(1, max_iterations + 1):
                    actions = cur_plan["actions"]
                    if not actions:
                        break
                    _prog(
                        0.15 + 0.75 * ((step_num - 0.5) / max_iterations),
                        f"Iteration {step_num}/{max_iterations}: applying Master adjustments",
                    )
                    applied_log = []
                    for act in actions:
                        if act["kind"] == "eq_band":
                            res_a = tool_refs["mixer_set_eq_band"](track=0, band=act["band"], gain_db=act["after_db"], freq_hz=act["freq_hz"])
                        elif act["kind"] == "master_volume_db":
                            res_a = tool_refs["mixer_set_volume_db"](track=0, db=act["after_db"])
                        elif act["kind"] == "stereo_separation":
                            res_a = tool_refs["mixer_set_stereo_separation"](track=0, separation=act["after"])
                        else:
                            res_a = {"ok": True}
                        if isinstance(res_a, dict) and res_a.get("ok") is False:
                            raise RuntimeError(str(res_a.get("error") or f"Master edit failed: {act['kind']}"))
                        applied_log.append(act)

                    _prog(
                        0.15 + 0.75 * (step_num / max_iterations),
                        f"Iteration {step_num}/{max_iterations}: re-measuring live mix",
                    )
                    re_listen = _measure_now()
                    if not re_listen.get("ok"):
                        pkg.mix_session.restore(best_cp)
                        rolled_back = True
                        iterations.append({"iteration": step_num, "actions": applied_log, "error": re_listen.get("error"), "rolled_back": True})
                        break

                    after_measured = re_listen["loudness"]
                    eq_bands, vol_db, stereo_sep = _read_master_state()
                    next_plan = pkg.mix_converge.plan_master_iteration(
                        after_measured, target, eq_bands, vol_db, stereo_sep,
                        adjust_eq=adjust_eq, adjust_gain=adjust_gain, adjust_stereo=adjust_stereo,
                    )
                    after_err = next_plan["scored"]["composite_error"]
                    after_tp_excess = float(next_plan["scored"].get("true_peak_excess_db") or 0.0)
                    tp_violated = after_tp_excess > 0.15 and after_tp_excess > best_tp_excess
                    improved = bool(next_plan.get("has_signal")) and (after_err < best_error - 0.05) and not tp_violated
                    iter_entry: dict[str, Any] = {
                        "iteration": step_num,
                        "actions": applied_log,
                        "score_before": cur_plan["scored"],
                        "score_after": next_plan["scored"],
                        "improved": improved,
                    }
                    if tp_violated:
                        iter_entry["true_peak_rollback"] = True
                    if improved:
                        best_error = after_err
                        best_tp_excess = after_tp_excess
                        best_after_media = _media_path(re_listen)
                        best_after_loudness = after_measured
                        iter_cp = pkg.mix_session.automatic_name(f"match-iter-{step_num}")
                        pkg.mix_session.save(iter_cp, track_indices=[0], include_plugin_params=False)
                        best_cp = iter_cp
                        iterations.append(iter_entry)
                        cur_plan = next_plan
                        if next_plan["converged"]:
                            break
                    else:
                        pkg.mix_session.restore(best_cp)
                        rolled_back = True
                        iter_entry["rolled_back_to"] = best_cp
                        iterations.append(iter_entry)
                        break
            except Exception as exc:
                rollback_ok = False
                rollback_error: str | None = None
                try:
                    rb = pkg.mix_session.restore(best_cp)
                    rollback_ok = bool(rb.get("ok", True)) if isinstance(rb, dict) else True
                    if not rollback_ok and isinstance(rb, dict):
                        rollback_error = str(rb.get("error") or "checkpoint restore failed")
                except Exception as rb_exc:
                    rollback_error = str(rb_exc)
                out: dict[str, Any] = {
                    "ok": False,
                    "dry_run": False,
                    "checkpoint": initial_cp,
                    "best_checkpoint": best_cp,
                    "rolled_back": rollback_ok,
                    "error": str(exc),
                    "iterations": iterations,
                }
                if rollback_error is not None:
                    out["rollback_error"] = rollback_error
                return out

            _prog(1.0, "Reference match complete" if not rolled_back else "Rolled back to best checkpoint")
            final_out: dict[str, Any] = {
                "ok": True,
                "dry_run": False,
                "checkpoint": initial_cp,
                "best_checkpoint": best_cp,
                "rolled_back": rolled_back,
                "target": {
                    "label": target.label,
                    "integrated_lufs": target.integrated_lufs,
                    "ceiling_dbtp": target.true_peak_ceiling_dbtp,
                },
                "baseline_error": first_plan["scored"]["composite_error"],
                "final_error": best_error,
                "error_reduction": round(first_plan["scored"]["composite_error"] - best_error, 3),
                "converged": cur_plan["converged"] and not rolled_back,
                "iterations": iterations,
            }
            if before_media is not None and best_after_media is not None:
                ab = pkg.session_console.record_ab_audio(
                    before_media,
                    best_after_media,
                    label=f"Auto-Match ({target.label})",
                    before_lufs=measured.get("integrated_lufs"),
                    after_lufs=(best_after_loudness or {}).get("integrated_lufs"),
                    before_tp_db=measured.get("true_peak_dbtp"),
                    after_tp_db=(best_after_loudness or {}).get("true_peak_dbtp"),
                )
                if ab is not None:
                    final_out["ab_audio_recorded"] = True
                final_out["_media"] = [
                    pkg.mcp_ux.make_media_entry("audio", before_media, label="Before Auto-Match"),
                    pkg.mcp_ux.make_media_entry("audio", best_after_media, label="After Auto-Match"),
                ]
            return final_out
        finally:
            if forwarder is not None:
                forwarder.close()

    @tools.write("Auto-Unmask Two Clashing Tracks", destructive=True)
    def mixer_auto_unmask(
        primary_track: Annotated[
            int,
            Field(description="1-based Mixer insert track index to protect and keep forward (e.g. Kick or Lead Vocal)."),
        ],
        secondary_track: Annotated[
            int,
            Field(description="1-based Mixer insert track index to carve EQ pockets into (e.g. 808/Bass or Pad/Synth; must differ from `primary_track`)."),
        ],
        seconds: Annotated[
            float,
            Field(description="Live loopback capture duration per soloed track in seconds (0.5..30.0, default 3.0)."),
        ] = 3.0,
        start_bar: Annotated[
            float | None,
            Field(description="Optional 1-based inclusive Playlist start bar to audition for both tracks."),
        ] = None,
        end_bar: Annotated[
            float | None,
            Field(description="Optional 1-based exclusive Playlist end bar to loop."),
        ] = None,
        max_cut_db: Annotated[
            float,
            Field(description="Maximum per-band EQ cut depth in dB on `secondary_track` (0.5..9.0, default 4.5)."),
        ] = 4.5,
        apply_sidechain: Annotated[
            bool,
            Field(description="If True and a sub/bass clash (<= 250 Hz) is detected, also wire gentle sidechain ducking from `primary_track` -> `secondary_track` (default False)."),
        ] = False,
        verify: Annotated[
            bool,
            Field(description="If True (default) and `dry_run=False`, re-run `mixer_compare_masking` after applying cuts to report measured before/after overlap reduction."),
        ] = True,
        backend: Annotated[
            Literal["auto", "wasapi_process", "wasapi", "coreaudio_tap", "input"],
            Field(description="Live capture backend: 'auto' (Windows WASAPI process/endpoint loopback / macOS CoreAudio Process Tap), 'wasapi_process', 'wasapi', 'coreaudio_tap', or 'input'."),
        ] = "auto",
        device: Annotated[
            str | None,
            Field(description="Optional case-insensitive loopback/input device name substring."),
        ] = None,
        dry_run: Annotated[
            bool,
            Field(description="If True (default), measure spectral masking and preview the exact EQ cuts (and optional sidechain) without modifying FL Studio; set False to save a scoped checkpoint and apply."),
        ] = True,
        strict_fl_only: Annotated[
            bool,
            Field(description="If True, require process-isolated FL-only live audio capture and refuse desktop/browser fallback (default False)."),
        ] = False,
        ctx: Context | None = None,
    ) -> dict[str, Any]:
        """Detect spectral clashes between two Mixer tracks via live loopback capture and automatically carve complementary EQ pockets on `secondary_track`.

        Runs `mixer_compare_masking` on `primary_track` vs. `secondary_track`, maps the worst
        competing bands onto `secondary_track`'s 3-band track EQ (and optionally wires gentle
        low-end sidechain ducking when clashes fall below 250 Hz), applies changes under a
        scoped rollback checkpoint, and optionally re-measures to verify overlap reduction
        while recording before/after A/B audio to Session Console and MCP `_media`.
        Always preview with `dry_run=True` first.
        """
        pkg = _pkg()
        if not math.isfinite(max_cut_db) or not 0.5 <= max_cut_db <= 9.0:
            raise ValueError("max_cut_db must be finite and between 0.5 and 9.0")
        forwarder = pkg.mcp_ux.make_progress_forwarder(ctx)

        def _prog(fraction: float, message: str) -> None:
            if forwarder is not None:
                forwarder(fraction, message)

        try:
            _prog(0.1, f"Measuring spectral masking between tracks {primary_track} and {secondary_track}")
            masking_before, before_preview = pkg._compare_masking_impl(
                primary_track,
                secondary_track,
                seconds=seconds,
                start_bar=start_bar,
                end_bar=end_bar,
                backend=backend,
                device=device,
                strict_fl_only=strict_fl_only,
                retain_preview_slug=None if dry_run else f"unmask-before-{primary_track}-{secondary_track}",
            )
            if not masking_before.get("ok"):
                return masking_before

            client = pkg.get_client()
            sec_eq = (client.call("mixer.getEQ", track=secondary_track) or {}).get("bands") or []
            plan = pkg.mix_converge.plan_unmask_actions(
                masking_before,
                primary_track=primary_track,
                secondary_track=secondary_track,
                current_secondary_eq=sec_eq,
                max_cut_db=max_cut_db,
            )
            if dry_run or (not plan["eq_cuts"] and not (apply_sidechain and plan["recommend_sidechain"])):
                _prog(1.0, "Auto-unmask preview ready")
                return {
                    **plan,
                    "dry_run": dry_run,
                    "apply_sidechain": apply_sidechain and plan["recommend_sidechain"],
                    "masking_before": {
                        "overall_overlap": masking_before.get("overall_overlap"),
                        "clashes": masking_before.get("clashes"),
                    },
                }

            checkpoint = pkg.mix_session.automatic_name("pre-unmask")
            pkg.mix_session.save(
                checkpoint,
                track_indices=[primary_track, secondary_track],
                include_plugin_params=bool(apply_sidechain and plan["recommend_sidechain"]),
            )

            applied_cuts = []
            sidechain_result = None
            masking_after = None
            after_preview: Path | None = None
            overlap_reduction = None
            try:
                _prog(0.45, f"Applying {len(plan['eq_cuts'])} unmask EQ cut(s) on track {secondary_track}")
                client.call("project.saveUndo", name=f"fLMCP unmask {primary_track}/{secondary_track}")
                for cut in plan["eq_cuts"]:
                    res = tool_refs["mixer_set_eq_band"](
                        track=secondary_track,
                        band=cut["band"],
                        gain_db=cut["after_db"],
                        freq_hz=cut["freq_hz"],
                        bandwidth=cut["bandwidth"],
                    )
                    applied_cuts.append({**cut, "result": res})

                if apply_sidechain and plan["recommend_sidechain"]:
                    _prog(0.65, f"Setting up gentle sidechain {primary_track} -> {secondary_track}")
                    sc_plan = pkg.mix_macros.plan_sidechain(
                        client, primary_track, secondary_track, style="gentle",
                    )
                    if sc_plan.get("ok"):
                        sidechain_result = pkg.mix_macros.apply_sidechain(
                            client, sc_plan, tool_refs["mixer_load_effect"], tool_refs["mixer_set_slot"],
                        )
                    else:
                        sidechain_result = sc_plan

                if verify:
                    _prog(0.75, "Re-measuring masking to verify overlap reduction")
                    masking_after, after_preview = pkg._compare_masking_impl(
                        primary_track,
                        secondary_track,
                        seconds=seconds,
                        start_bar=start_bar,
                        end_bar=end_bar,
                        backend=backend,
                        device=device,
                        strict_fl_only=strict_fl_only,
                        retain_preview_slug=f"unmask-after-{primary_track}-{secondary_track}",
                    )
                    if masking_after.get("ok"):
                        before_ov = float(masking_before.get("overall_overlap") or 0.0)
                        after_ov = float(masking_after.get("overall_overlap") or 0.0)
                        overlap_reduction = round(before_ov - after_ov, 3)
            except Exception as exc:
                return {
                    "ok": False,
                    "dry_run": False,
                    "checkpoint": checkpoint,
                    "primary_track": primary_track,
                    "secondary_track": secondary_track,
                    "applied_eq_cuts": applied_cuts,
                    "sidechain": sidechain_result,
                    "error": str(exc),
                }

            _prog(1.0, "Auto-unmask complete")
            cuts_ok = all(not (isinstance(c.get("result"), dict) and c["result"].get("ok") is False) for c in applied_cuts)
            sc_ok = sidechain_result is None or bool(sidechain_result.get("ok", True))
            unmask_out: dict[str, Any] = {
                "ok": cuts_ok and sc_ok,
                "dry_run": False,
                "checkpoint": checkpoint,
                "primary_track": primary_track,
                "secondary_track": secondary_track,
                "applied_eq_cuts": applied_cuts,
                "sidechain": sidechain_result,
                "overall_overlap_before": masking_before.get("overall_overlap"),
                "overall_overlap_after": masking_after.get("overall_overlap") if masking_after else None,
                "overlap_reduction": overlap_reduction,
                "clashes_before": masking_before.get("clashes"),
                "clashes_after": masking_after.get("clashes") if masking_after else None,
            }
            if before_preview is not None and after_preview is not None:
                ab = pkg.session_console.record_ab_audio(
                    before_preview,
                    after_preview,
                    label=f"Auto-Unmask (Track {primary_track} / {secondary_track})",
                )
                if ab is not None:
                    unmask_out["ab_audio_recorded"] = True
                unmask_out["_media"] = [
                    pkg.mcp_ux.make_media_entry("audio", before_preview, label="Before Auto-Unmask"),
                    pkg.mcp_ux.make_media_entry("audio", after_preview, label="After Auto-Unmask"),
                ]
            return unmask_out
        finally:
            if forwarder is not None:
                forwarder.close()

    @tools.write("Balance Mix by Role", destructive=True)
    def mixer_balance(
        profile: Annotated[
            str,
            Field(description="Genre role-balance target profile ('trap', 'house', 'dnb', 'pop', 'hiphop', 'rock', 'electronic', or common aliases like 'modern_trap' / 'streaming_pop'). Default 'trap'."),
        ] = "trap",
        reference_path: Annotated[
            str | None,
            Field(description="Optional path to a reference audio file or directory of pre-split stem WAVs to derive target role loudness ratios from."),
        ] = None,
        tracks: Annotated[
            list[int] | None,
            Field(description="Optional list of 1-based Mixer insert track indices to balance; omit/None to balance all active unmuted inserts with recognized roles."),
        ] = None,
        seconds: Annotated[
            float,
            Field(description="Live capture duration in seconds per soloed role track (0.5..60.0, default 4.0)."),
        ] = 4.0,
        start_bar: Annotated[
            float | None,
            Field(description="Optional 1-based inclusive Playlist start bar to audition (e.g. the main chorus/drop)."),
        ] = None,
        end_bar: Annotated[
            float | None,
            Field(description="Optional 1-based exclusive Playlist end bar to loop during measurement."),
        ] = None,
        max_step_db: Annotated[
            float,
            Field(description="Maximum fader adjustment per track in dB (0.5..12.0, default 6.0)."),
        ] = 6.0,
        strict_fl_only: Annotated[
            bool,
            Field(description="If True (default), require process-isolated FL-only live audio capture and refuse desktop/browser fallback."),
        ] = True,
        preserve_routing: Annotated[
            bool,
            Field(description="If True (default), preserve downstream bus routing during solo capture by keeping non-Master destination buses unmuted and surfacing sidechain/shared-bus warnings."),
        ] = True,
        dry_run: Annotated[
            bool,
            Field(description="If True (default), solo-measure active role tracks and return bounded dB fader adjustments without editing FL; set False to checkpoint and apply."),
        ] = True,
        ctx: Context | None = None,
    ) -> dict[str, Any]:
        """Solo active Mixer tracks by musical role, measure short-term LUFS via FL-only live capture, and plan or apply bounded genre/reference fader balance.

        Uses persistent project memory roles (`project_memory_get`) when available and falls back
        to track/channel name heuristics across canonical roles (`kick`, `bass_808`, `drums`,
        `vocal`, `lead`, `chords_pad`, `fx_perc`). Enforces `max_step_db` bounds and Master
        anti-clipping headroom, flags the worst spectrally overlapping role pair for
        `mixer_auto_unmask` / sidechain, saves a scoped mix checkpoint before live moves
        (`dry_run=False`), forwards MCP progress, and records before/after A/B audio when master
        captures exist. Always preview with `dry_run=True` first; requires `[audio]` extra.
        """
        pkg = _pkg()
        reference_path = _guard_optional_path(reference_path, mode="read", purpose="reference audio")
        missing = pkg._audio_deps_error()
        if missing:
            return missing
        if isinstance(seconds, bool) or not math.isfinite(seconds) or not 0.5 <= seconds <= 60.0:
            raise ValueError("seconds must be finite and between 0.5 and 60.0")
        if isinstance(max_step_db, bool) or not math.isfinite(max_step_db) or not 0.5 <= max_step_db <= 12.0:
            raise ValueError("max_step_db must be finite and between 0.5 and 12.0")
        pkg.mix_balance._resolve_profile(profile)
        pkg.mix_balance._validate_bar_range(start_bar, end_bar)
        if reference_path is not None and not Path(reference_path).expanduser().exists():
            return {"ok": False, "error": f"reference_path not found: {reference_path}"}

        live_audio = _get_live_audio()

        client = pkg.get_client()
        memory_roles = pkg._load_live_memory_roles(client)
        progress_cb, forwarder = pkg._make_balance_progress_cb(ctx)

        def _capture(sec: float, output_path: str | Path | None = None, strict_fl_only: bool = True) -> dict[str, Any]:
            return live_audio.capture_live(
                sec, output_path=output_path, strict_fl_only=strict_fl_only,
            )

        checkpoint: str | None = None
        before_preview: Path | None = None
        after_preview: Path | None = None
        before_loudness: dict[str, Any] | None = None
        after_loudness: dict[str, Any] | None = None

        def _try_master_snapshot(slug: str) -> tuple[Path | None, dict[str, Any] | None]:
            cap: dict[str, Any] | None = None
            try:
                cap, _, _ = pkg._capture_live_section(
                    client,
                    min(float(seconds), 4.0),
                    start_bar=start_bar,
                    end_bar=end_bar,
                    strict_fl_only=strict_fl_only,
                )
                wav_p = Path(str(cap["path"]))
                rep: dict[str, Any] | None = None
                try:
                    from ... import loudness

                    rep = loudness.report(str(wav_p))
                except Exception:
                    rep = None
                prev = pkg._retain_audio_preview(wav_p, slug)
                return prev, rep
            except Exception:
                log.debug("Optional master A/B snapshot (%s) skipped", slug, exc_info=True)
                return None, None
            finally:
                if cap and cap.get("temporary") and cap.get("path"):
                    Path(str(cap["path"])).unlink(missing_ok=True)

        try:
            if tracks is not None:
                for raw_t in tracks:
                    if isinstance(raw_t, bool) or not isinstance(raw_t, int) or raw_t <= 0:
                        raise ValueError(f"tracks must contain positive insert indices (>= 1), got {raw_t!r}")

            if not dry_run:
                scoped_tracks: list[int] | None = None
                if tracks is not None:
                    if tracks:
                        scoped_tracks = sorted({0, *tracks})
                else:
                    try:
                        all_t = (client.call("mixer.allTracks", include_empty=True, layout=True) or {}).get("tracks") or []
                        all_c = (client.call("channels.all") or {}).get("channels") or []
                        inferred_t = pkg.mix_balance.infer_mixer_roles(all_t, all_c, memory_roles=memory_roles)
                        if inferred_t:
                            scoped_tracks = sorted({0, *inferred_t})
                    except Exception:
                        scoped_tracks = None
                checkpoint = pkg.mix_session.automatic_name("pre-balance")
                pkg.mix_session.save(checkpoint, include_plugin_params=False, track_indices=scoped_tracks)
                before_preview, before_loudness = _try_master_snapshot("balance-before")

            result = pkg.mix_balance.balance_mix_live(
                client,
                _capture,
                profile=profile,
                reference_path=reference_path,
                tracks=tracks,
                seconds=seconds,
                start_bar=start_bar,
                end_bar=end_bar,
                max_step_db=max_step_db,
                strict_fl_only=strict_fl_only,
                preserve_routing=preserve_routing,
                dry_run=dry_run,
                progress_cb=progress_cb,
                memory_roles=memory_roles,
            )

            if checkpoint is not None:
                result["checkpoint"] = checkpoint
                result["undo_hint"] = f"mix_checkpoint_restore('{checkpoint}')"
            if memory_roles is not None:
                result["memory_roles_used"] = True

            # Allow explicit before/after audio paths if supplied by engine or capture.
            if result.get("before_audio_path") and before_preview is None:
                before_preview = pkg._retain_audio_preview(result["before_audio_path"], "balance-before")
            if result.get("after_audio_path"):
                after_preview = pkg._retain_audio_preview(result["after_audio_path"], "balance-after")
            elif not dry_run and result.get("applied") and before_preview is not None:
                after_preview, after_loudness = _try_master_snapshot("balance-after")

            if after_loudness is not None:
                pkg.session_console.record_meters(after_loudness)

            if before_preview is not None and after_preview is not None:
                ab = pkg.session_console.record_ab_audio(
                    before_preview,
                    after_preview,
                    label=f"Mix Balance ({result.get('profile', profile)})",
                    before_lufs=(before_loudness or {}).get("integrated_lufs"),
                    after_lufs=(after_loudness or {}).get("integrated_lufs"),
                    before_tp_db=(before_loudness or {}).get("true_peak_dbtp"),
                    after_tp_db=(after_loudness or {}).get("true_peak_dbtp"),
                )
                if ab is not None:
                    result["ab_audio_recorded"] = True
                result["_media"] = [
                    pkg.mcp_ux.make_media_entry("audio", before_preview, label="Before Mix Balance"),
                    pkg.mcp_ux.make_media_entry("audio", after_preview, label="After Mix Balance"),
                ]

            if forwarder is not None:
                forwarder(1.0, "Mix balance complete")
            return result
        finally:
            if forwarder is not None:
                forwarder.close()

    @tools.write("Bounce Live Multi-Track Stems", destructive=False)
    def mixer_bounce_stems(
        output_dir: Annotated[
            str,
            Field(description="Destination directory where sanitized `<index>_<name>.wav` stem WAVs and `stems_manifest.json` will be written."),
        ],
        tracks: Annotated[
            list[int] | None,
            Field(description="Optional list of 0-based Mixer track indices to bounce (0 = Master, 1..N = inserts); omit/None to bounce Master (when `include_master=True`) plus all active unmuted inserts."),
        ] = None,
        include_master: Annotated[
            bool,
            Field(description="If True (default), bounce the full unsoloed Master mix as `0_Master.wav` before soloing individual insert tracks."),
        ] = True,
        seconds: Annotated[
            float,
            Field(description="Live capture duration in seconds per bounced stem (0.5..60.0, default 8.0)."),
        ] = 8.0,
        start_bar: Annotated[
            float | None,
            Field(description="Optional 1-based inclusive Playlist start bar to audition for every stem pass."),
        ] = None,
        end_bar: Annotated[
            float | None,
            Field(description="Optional 1-based exclusive Playlist end bar to loop during every stem pass."),
        ] = None,
        strict_fl_only: Annotated[
            bool,
            Field(description="If True (default), require process-isolated FL-only live audio capture and refuse desktop/browser fallback."),
        ] = True,
        preserve_routing: Annotated[
            bool,
            Field(description="If True (default), preserve downstream bus routing during solo capture by keeping non-Master destination buses unmuted and surfacing sidechain/shared-bus warnings."),
        ] = True,
        normalize_db: Annotated[
            float | None,
            Field(description="Optional per-stem peak normalization ceiling in dBFS (-24.0..0.0, e.g. -1.0); omit/None to preserve raw levels."),
        ] = None,
        ctx: Context | None = None,
    ) -> dict[str, Any]:
        """Solo active Mixer tracks one by one to record live FL-only multi-track WAV stems plus a BS.1770 `stems_manifest.json`.

        Bypasses FL Studio's interactive stem-export boundary while keeping FL open: captures
        the optional Master bus and each requested/active unmuted insert into sanitized
        `<index>_<name>.wav` files inside `output_dir`, optionally peak-normalizes each stem to
        `normalize_db`, unconditionally restores original solo/mute and transport state, forwards
        MCP progress, and attaches a playable preview of the Master (or first) stem via `_media`.
        Requires the `[audio]` extra.
        """
        pkg = _pkg()
        output_dir = str(
            path_guard.guard_path(output_dir, mode="write", purpose="stems output directory", allow_missing=True)
        )
        missing = pkg._audio_deps_error()
        if missing:
            return missing

        live_audio = _get_live_audio()

        client = pkg.get_client()
        progress_cb, forwarder = pkg._make_balance_progress_cb(ctx)

        def _capture(sec: float, output_path: str | Path | None = None, strict_fl_only: bool = True) -> dict[str, Any]:
            return live_audio.capture_live(
                sec, output_path=output_path, strict_fl_only=strict_fl_only,
            )

        try:
            result = pkg.mix_balance.bounce_live_stems(
                client,
                _capture,
                output_dir=output_dir,
                tracks=tracks,
                include_master=include_master,
                seconds=seconds,
                start_bar=start_bar,
                end_bar=end_bar,
                strict_fl_only=strict_fl_only,
                preserve_routing=preserve_routing,
                normalize_db=normalize_db,
                progress_cb=progress_cb,
            )
            stems = result.get("stems") or []
            if result.get("ok") and stems:
                chosen = next((s for s in stems if s.get("is_master")), stems[0])
                if isinstance(chosen.get("loudness"), dict):
                    pkg.session_console.record_meters(chosen["loudness"])
                stem_path = Path(str(chosen.get("path") or ""))
                if stem_path.is_file() and stem_path.stat().st_size > 0:
                    label = f"Stem Preview: {chosen.get('name') or stem_path.stem}"
                    # Stems are written as PCM_24; inline previews stay PCM16.
                    if pkg._is_pcm16_wav(stem_path) and pkg.mcp_ux.encode_audio_clip_wav(stem_path, max_sec=15.0) is not None:
                        result["_media"] = [pkg.mcp_ux.make_media_entry("audio", stem_path, label=label)]
                    else:
                        prev = pkg._retain_audio_preview(stem_path, f"stem-{chosen.get('track', 0)}")
                        media_path = prev if prev is not None else stem_path
                        result["_media"] = [pkg.mcp_ux.make_media_entry("audio", media_path, label=label)]
            if forwarder is not None:
                forwarder(1.0, f"Bounced {len(stems)} stem(s)")
            return result
        finally:
            if forwarder is not None:
                forwarder.close()

    @tools.write("Converge Multi-Track Mix Closed-Loop", destructive=True)
    def mixer_converge_mix(
        mode: Annotated[
            Literal["full", "kick_bass", "vocal_pocket"],
            Field(description="Closed-loop mix mode: `'full'` (all active role tracks + Master LUFS/True Peak), `'kick_bass'` (40–140 Hz kick/bass unmasking & mono correlation), or `'vocal_pocket'` (1.5–4 kHz instrumental pocket carving, 5–9 kHz de-essing, and vocal level balance)."),
        ] = "full",
        kick_track: Annotated[
            int | None,
            Field(description="Optional 1-based Mixer insert track index for Kick (auto-inferred from Mixer/Channel roles if omitted)."),
        ] = None,
        bass_track: Annotated[
            int | None,
            Field(description="Optional 1-based Mixer insert track index for 808/Bass (auto-inferred from Mixer/Channel roles if omitted)."),
        ] = None,
        vocal_track: Annotated[
            int | None,
            Field(description="Optional 1-based Mixer insert track index for Lead Vocal (auto-inferred from Mixer/Channel roles if omitted)."),
        ] = None,
        instrumental_tracks: Annotated[
            list[int] | None,
            Field(description="Optional list of 1-based Mixer insert track indices for instrumental/melodic tracks competing with vocals (auto-inferred if omitted)."),
        ] = None,
        target_lufs: Annotated[
            float,
            Field(description="Target Master integrated loudness in LUFS (-30.0..-3.0, default -14.0)."),
        ] = -14.0,
        ceiling_dbtp: Annotated[
            float,
            Field(description="Strict Master True Peak ceiling in dBTP (-6.0..0.0, default -1.0); exceeding this ceiling triggers automatic checkpoint rollback."),
        ] = -1.0,
        max_iterations: Annotated[
            int,
            Field(description="Maximum closed-loop Measure -> Adjust -> Verify iterations when `dry_run=False` (1..16, default 4)."),
        ] = 4,
        seconds: Annotated[
            float,
            Field(description="Live loopback capture duration in seconds per measurement pass (0.5..30.0, default 3.0)."),
        ] = 3.0,
        start_bar: Annotated[
            float | None,
            Field(description="Optional 1-based inclusive Playlist start bar to audition (e.g. main chorus/drop)."),
        ] = None,
        end_bar: Annotated[
            float | None,
            Field(description="Optional 1-based exclusive Playlist end bar to loop during capture."),
        ] = None,
        backend: Annotated[
            Literal["auto", "wasapi_process", "wasapi", "coreaudio_tap", "input"],
            Field(description="Live audio capture backend: `'auto'` (Windows WASAPI process/endpoint loopback / macOS CoreAudio Process Tap), `'wasapi_process'`, `'wasapi'`, `'coreaudio_tap'`, or `'input'`."),
        ] = "auto",
        device: Annotated[
            str | None,
            Field(description="Optional case-insensitive loopback/input device name substring (or PID for `'wasapi_process'`)."),
        ] = None,
        dry_run: Annotated[
            bool,
            Field(description="If True (default), measure baseline mix metrics and preview planned EQ/fader/stereo edits without changing FL Studio; set False to save mix checkpoints and run closed-loop convergence with guaranteed rollback."),
        ] = True,
    ) -> dict[str, Any]:
        """Run a closed-loop multi-track mix convergence pass (`full`, `kick_bass`, or `vocal_pocket`) with live audio feedback, mix checkpoints, and guaranteed non-regression rollback.

        Coordinates `closed_loop_mix` (`converge_multitrack_mix`, `converge_kick_bass_unmask`,
        or `converge_vocal_pocket`) over live FL Studio Mixer tracks via `mixer_listen`,
        `mixer_compare_masking`, `mixer_set_volume_db`, `mixer_set_eq_band`, `mixer_set_pan`,
        and `mixer_set_stereo_separation`. Saves scoped `mix_session` checkpoints before live
        edits and guarantees automatic rollback if Master True Peak exceeds `ceiling_dbtp` or
        the composite mix score worsens. Always preview with `dry_run=True` first; requires
        `[audio]` extra.
        """
        pkg = _pkg()
        if mode not in ("full", "kick_bass", "vocal_pocket"):
            raise ValueError(f"Unknown mode {mode!r}. Choose from: 'full', 'kick_bass', 'vocal_pocket'")
        if isinstance(max_iterations, bool) or not isinstance(max_iterations, int) or not 1 <= max_iterations <= 16:
            raise ValueError("max_iterations must be an integer between 1 and 16")
        if isinstance(seconds, bool) or not math.isfinite(seconds) or not 0.5 <= seconds <= 30.0:
            raise ValueError("seconds must be finite and between 0.5 and 30.0")
        if isinstance(target_lufs, bool) or not math.isfinite(target_lufs) or not -30.0 <= target_lufs <= -3.0:
            raise ValueError("target_lufs must be finite and between -30.0 and -3.0")
        if isinstance(ceiling_dbtp, bool) or not math.isfinite(ceiling_dbtp) or not -6.0 <= ceiling_dbtp <= 0.0:
            raise ValueError("ceiling_dbtp must be finite and between -6.0 and 0.0")
        for label, val in (("kick_track", kick_track), ("bass_track", bass_track), ("vocal_track", vocal_track)):
            if val is not None and (isinstance(val, bool) or not isinstance(val, int) or val < 1):
                raise ValueError(f"{label} must be a 1-based Mixer insert track index (>= 1), got {val!r}")
        if instrumental_tracks is not None:
            for item in instrumental_tracks:
                if isinstance(item, bool) or not isinstance(item, int) or item < 1:
                    raise ValueError(f"instrumental_tracks must contain 1-based insert indices (>= 1), got {item!r}")

        missing = pkg._audio_deps_error()
        if missing:
            return missing

        client = pkg.get_client()
        all_tracks = (client.call("mixer.allTracks", include_empty=True, layout=True) or {}).get("tracks") or []
        all_channels = (client.call("channels.all") or {}).get("channels") or []
        memory_roles = pkg._load_live_memory_roles(client)
        inferred = pkg.mix_balance.infer_mixer_roles(all_tracks, all_channels, memory_roles=memory_roles)

        def _first_role(target_role: str, exclude: set[int] | None = None) -> int | None:
            skip = exclude or set()
            for t_idx in sorted(inferred):
                if t_idx not in skip and inferred[t_idx] == target_role:
                    return t_idx
            return None

        def _read_track_eq_map(track_idx: int) -> dict[int, dict[str, float]]:
            eq_resp = client.call("mixer.getEQ", track=track_idx) or {}
            out_eq: dict[int, dict[str, float]] = {}
            for row in eq_resp.get("bands") or ():
                if not isinstance(row, dict) or row.get("band") is None:
                    continue
                b = int(row["band"])
                out_eq[b] = {
                    "gain_db": float(row.get("gain_db") or 0.0),
                    "freq_hz": float(row.get("freq_hz") or (80.0 if b == 0 else (1200.0 if b == 1 else 6800.0))),
                    "bandwidth": float(row.get("bandwidth") or 0.5),
                }
            return out_eq

        def _read_track_info(track_idx: int) -> dict[str, Any]:
            resp = client.call("mixer.trackInfo", track=track_idx)
            return resp if isinstance(resp, dict) else {}

        def _apply_eq(*, track: int, band: int, freq_hz: float, gain_db: float, bandwidth: float = 0.5) -> dict[str, Any]:
            return tool_refs["mixer_set_eq_band"](
                track=track, band=band, gain_db=gain_db, freq_hz=freq_hz, bandwidth=bandwidth,
            )

        def _apply_gain(*, track: int, gain_db: float) -> dict[str, Any]:
            return tool_refs["mixer_set_volume_db"](track=track, db=gain_db)

        def _listen_master() -> dict[str, Any]:
            return tool_refs["mixer_listen"](
                seconds=seconds,
                start_bar=start_bar,
                end_bar=end_bar,
                target_lufs=target_lufs,
                backend=backend,
                device=device,
                include_media=False,
            )

        clm = pkg.closed_loop_mix

        # ------------------------------------------------------------------
        # Mode 1: Kick / Bass low-end unmasking
        # ------------------------------------------------------------------
        if mode == "kick_bass":
            eff_kick = kick_track if kick_track is not None else _first_role("kick")
            eff_bass = bass_track if bass_track is not None else _first_role("bass_808", exclude={eff_kick} if eff_kick else set())
            if eff_kick is None or eff_bass is None:
                raise ValueError(
                    "Could not auto-infer both kick and bass tracks; pass explicit `kick_track` and `bass_track` (1-based inserts)."
                )
            scoped = sorted({0, eff_kick, eff_bass})
            init_cp: str | None = None
            if not dry_run:
                init_cp = pkg.mix_session.automatic_name("pre-converge-kb")
                pkg.mix_session.save(init_cp, include_plugin_params=False, track_indices=scoped)
                client.call("project.saveUndo", name=f"fLMCP converge kick/bass ({eff_kick}/{eff_bass})")

            last_tp: list[float | None] = [None]
            base_tp: list[float | None] = [None]

            def _measure_kb() -> dict[str, Any]:
                mask, _ = pkg._compare_masking_impl(
                    eff_kick,
                    eff_bass,
                    seconds=seconds,
                    start_bar=start_bar,
                    end_bar=end_bar,
                    backend=backend,
                    device=device,
                )
                if not isinstance(mask, dict) or not mask.get("ok") or mask.get("silent_a") or mask.get("silent_b"):
                    return {"ok": False, "silent": True}
                bands = mask.get("bands") or {}
                sub_b = bands.get("sub") or {}
                bass_b = bands.get("bass") or {}
                sub_m = (
                    clm._compute_band_masking_db(float(sub_b["a_dbfs"]), float(sub_b["b_dbfs"]))
                    if sub_b.get("a_dbfs") is not None and sub_b.get("b_dbfs") is not None
                    else 0.0
                )
                bass_m = (
                    clm._compute_band_masking_db(float(bass_b["a_dbfs"]), float(bass_b["b_dbfs"]))
                    if bass_b.get("a_dbfs") is not None and bass_b.get("b_dbfs") is not None
                    else 0.0
                )
                if sub_m >= bass_m and sub_m > 0.0:
                    mask_db, clash_hz = sub_m, 60.0
                    kick_low, bass_low = sub_b.get("a_dbfs"), sub_b.get("b_dbfs")
                elif bass_m > 0.0:
                    mask_db, clash_hz = bass_m, 105.0
                    kick_low, bass_low = bass_b.get("a_dbfs"), bass_b.get("b_dbfs")
                else:
                    mask_db = round(float(mask.get("overall_overlap") or 0.0) * 10.0, 3)
                    clash_hz = 75.0
                    kick_low, bass_low = mask.get("rms_a_dbfs"), mask.get("rms_b_dbfs")

                low_corr = 0.85
                try:
                    ml = _listen_master()
                    loud = ml.get("loudness") if isinstance(ml, dict) else None
                    if isinstance(loud, dict):
                        if loud.get("low_end_correlation") is not None:
                            low_corr = float(loud["low_end_correlation"])
                        if loud.get("true_peak_dbtp") is not None:
                            tp_val = float(loud["true_peak_dbtp"])
                            if base_tp[0] is None:
                                base_tp[0] = tp_val
                            last_tp[0] = tp_val
                except Exception:
                    log.debug("Optional master listen during kick_bass skipped", exc_info=True)

                bass_eq = _read_track_eq_map(eff_bass)
                kick_eq = _read_track_eq_map(eff_kick)
                bass_info = _read_track_info(eff_bass)
                return {
                    "ok": True,
                    "silent": False,
                    "masking_db": mask_db,
                    "clash_freq_hz": clash_hz,
                    "low_end_correlation": low_corr,
                    "kick_low_db": kick_low,
                    "bass_low_db": bass_low,
                    "bass_eq_db": float((bass_eq.get(0) or {}).get("gain_db", 0.0)),
                    "kick_eq_db": float((kick_eq.get(0) or {}).get("gain_db", 0.0)),
                    "bass_gain_db": float(bass_info.get("volume_db") if bass_info.get("volume_db") is not None else 0.0),
                }

            try:
                res = clm.converge_kick_bass_unmask(
                    kick_track=eff_kick,
                    bass_track=eff_bass,
                    measure_pair_fn=_measure_kb,
                    apply_eq_fn=_apply_eq,
                    apply_gain_fn=_apply_gain,
                    max_iterations=max_iterations,
                    dry_run=dry_run,
                )
            except Exception as exc:
                if init_cp is not None:
                    try:
                        pkg.mix_session.restore(init_cp)
                    except Exception:
                        log.debug("Rollback restore failed for %s", init_cp, exc_info=True)
                return {"ok": False, "mode": mode, "dry_run": dry_run, "checkpoint": init_cp, "rolled_back_to_best": init_cp is not None, "error": str(exc)}

            if (
                not dry_run
                and init_cp is not None
                and last_tp[0] is not None
                and last_tp[0] > ceiling_dbtp + 0.05
                and (base_tp[0] is None or last_tp[0] > base_tp[0] + 0.05)
            ):
                pkg.mix_session.restore(init_cp)
                res["rolled_back_to_best"] = True
                res["true_peak_rollback"] = True
            return {**res, "mode": mode, "checkpoint": init_cp}

        # ------------------------------------------------------------------
        # Mode 2: Vocal pocket carving & sibilance control
        # ------------------------------------------------------------------
        if mode == "vocal_pocket":
            eff_vocal = vocal_track if vocal_track is not None else _first_role("vocal")
            if eff_vocal is None:
                raise ValueError("Could not auto-infer vocal track; pass explicit `vocal_track` (1-based insert).")
            if instrumental_tracks is not None:
                eff_inst = [t for t in instrumental_tracks if t != eff_vocal]
            else:
                eff_inst = [
                    t for t, r in sorted(inferred.items())
                    if t != eff_vocal and r in ("lead", "chords_pad", "drums", "fx_perc")
                ]
            if not eff_inst:
                raise ValueError(
                    "Could not auto-infer competing instrumental tracks; pass explicit `instrumental_tracks` (1-based inserts)."
                )
            scoped = sorted({0, eff_vocal, *eff_inst})
            init_cp = None
            if not dry_run:
                init_cp = pkg.mix_session.automatic_name("pre-converge-vocal")
                pkg.mix_session.save(init_cp, include_plugin_params=False, track_indices=scoped)
                client.call("project.saveUndo", name=f"fLMCP converge vocal pocket (track {eff_vocal})")

            last_tp_v: list[float | None] = [None]
            base_tp_v: list[float | None] = [None]

            def _measure_vocal() -> dict[str, Any]:
                mask, _ = pkg._compare_masking_impl(
                    eff_vocal,
                    eff_inst[0],
                    seconds=seconds,
                    start_bar=start_bar,
                    end_bar=end_bar,
                    backend=backend,
                    device=device,
                )
                if not isinstance(mask, dict) or not mask.get("ok") or mask.get("silent_a") or mask.get("silent_b"):
                    return {"ok": False, "silent": True}
                bands = mask.get("bands") or {}
                pres = bands.get("presence") or bands.get("high_mid") or bands.get("mid") or {}
                air = bands.get("air") or bands.get("sibilance") or {}
                if pres.get("a_dbfs") is not None and pres.get("b_dbfs") is not None:
                    intel_db = float(pres["a_dbfs"]) - float(pres["b_dbfs"])
                elif mask.get("rms_a_dbfs") is not None and mask.get("rms_b_dbfs") is not None:
                    intel_db = float(mask["rms_a_dbfs"]) - float(mask["rms_b_dbfs"])
                else:
                    intel_db = 0.0
                vox_rms = float(mask.get("rms_a_dbfs") if mask.get("rms_a_dbfs") is not None else -18.0)
                inst_rms = float(mask.get("rms_b_dbfs") if mask.get("rms_b_dbfs") is not None else -18.0)
                sib_db = air.get("a_dbfs")
                if sib_db is not None:
                    sib_ratio = max(0.05, min(0.9, 10.0 ** ((float(sib_db) - vox_rms) / 20.0)))
                else:
                    sib_ratio = 0.20

                try:
                    ml = _listen_master()
                    loud = ml.get("loudness") if isinstance(ml, dict) else None
                    if isinstance(loud, dict) and loud.get("true_peak_dbtp") is not None:
                        tp_val = float(loud["true_peak_dbtp"])
                        if base_tp_v[0] is None:
                            base_tp_v[0] = tp_val
                        last_tp_v[0] = tp_val
                except Exception:
                    log.debug("Optional master listen during vocal_pocket skipped", exc_info=True)

                inst_eq_db = {t: float((_read_track_eq_map(t).get(1) or {}).get("gain_db", 0.0)) for t in eff_inst}
                vox_eq = _read_track_eq_map(eff_vocal)
                vox_info = _read_track_info(eff_vocal)
                return {
                    "ok": True,
                    "silent": False,
                    "intelligibility_db": round(intel_db, 3),
                    "sibilance_ratio": round(sib_ratio, 4),
                    "vocal_to_inst_db": round(vox_rms - inst_rms, 3),
                    "inst_eq_db": inst_eq_db,
                    "vocal_deess_db": float((vox_eq.get(2) or {}).get("gain_db", 0.0)),
                    "vocal_gain_db": float(vox_info.get("volume_db") if vox_info.get("volume_db") is not None else 0.0),
                }

            try:
                res = clm.converge_vocal_pocket(
                    vocal_track=eff_vocal,
                    instrumental_tracks=eff_inst,
                    measure_fn=_measure_vocal,
                    apply_eq_fn=_apply_eq,
                    apply_gain_fn=_apply_gain,
                    max_iterations=max_iterations,
                    dry_run=dry_run,
                )
            except Exception as exc:
                if init_cp is not None:
                    try:
                        pkg.mix_session.restore(init_cp)
                    except Exception:
                        log.debug("Rollback restore failed for %s", init_cp, exc_info=True)
                return {"ok": False, "mode": mode, "dry_run": dry_run, "checkpoint": init_cp, "rolled_back_to_best": init_cp is not None, "error": str(exc)}

            if (
                not dry_run
                and init_cp is not None
                and last_tp_v[0] is not None
                and last_tp_v[0] > ceiling_dbtp + 0.05
                and (base_tp_v[0] is None or last_tp_v[0] > base_tp_v[0] + 0.05)
            ):
                pkg.mix_session.restore(init_cp)
                res["rolled_back_to_best"] = True
                res["true_peak_rollback"] = True
            return {**res, "mode": mode, "checkpoint": init_cp}

        # ------------------------------------------------------------------
        # Mode 3: Full multi-track mix convergence
        # ------------------------------------------------------------------
        role_map = dict(inferred)
        if kick_track is not None:
            role_map[kick_track] = "kick"
        if bass_track is not None:
            role_map[bass_track] = "bass_808"
        if vocal_track is not None:
            role_map[vocal_track] = "vocal"
        if instrumental_tracks:
            for idx_i in instrumental_tracks:
                role_map.setdefault(idx_i, "lead")
        if not role_map:
            for row in all_tracks:
                if isinstance(row, dict) and isinstance(row.get("index"), int) and row["index"] >= 1:
                    if not row.get("is_muted") and (row.get("customized") or row.get("slots")):
                        role_map[row["index"]] = "other"

        tracks_spec = [{"track": t_idx, "role": role} for t_idx, role in sorted(role_map.items())]
        scoped_tracks = sorted({0, *(t["track"] for t in tracks_spec)})
        init_cp = None
        if not dry_run:
            init_cp = pkg.mix_session.automatic_name("pre-converge-mix")
            pkg.mix_session.save(init_cp, include_plugin_params=False, track_indices=scoped_tracks)
            client.call("project.saveUndo", name="fLMCP converge multi-track mix")

        snap_counter = [0]

        def _measure_full() -> dict[str, Any]:
            listen = _listen_master()
            if not isinstance(listen, dict) or not listen.get("ok"):
                return {"ok": False, "silent": True}
            loud = listen.get("loudness")
            if not isinstance(loud, dict) or loud.get("integrated_lufs") is None or loud.get("true_peak_dbtp") is None:
                return {"ok": False, "silent": True}

            bands = loud.get("bands") or {}
            hm_rel = (bands.get("High-Mid") or {}).get("relative_db")
            lm_rel = (bands.get("Low-Mid") or {}).get("relative_db")
            harsh_db = max(0.0, float(hm_rel) - (-10.0)) if hm_rel is not None else 0.0
            mud_db = max(0.0, float(lm_rel) - (-8.0)) if lm_rel is not None else 0.0

            master_info = _read_track_info(0)
            master_gain_db = float(master_info.get("volume_db") if master_info.get("volume_db") is not None else 0.0)
            per_track: dict[int, dict[str, Any]] = {}
            for spec in tracks_spec:
                t_idx = int(spec["track"])
                t_info = _read_track_info(t_idx)
                per_track[t_idx] = {
                    "track": t_idx,
                    "role": spec["role"],
                    "gain_db": float(t_info.get("volume_db") if t_info.get("volume_db") is not None else 0.0),
                    "pan": float(t_info.get("pan") if t_info.get("pan") is not None else 0.0),
                    "stereo_separation": float(t_info.get("stereo_separation") if t_info.get("stereo_separation") is not None else 0.0),
                    "eq": _read_track_eq_map(t_idx),
                }

            kb_mask_db = 0.0
            eff_k = kick_track if kick_track is not None else _first_role("kick")
            eff_b = bass_track if bass_track is not None else _first_role("bass_808", exclude={eff_k} if eff_k else set())
            if eff_k is not None and eff_b is not None:
                try:
                    mk, _ = pkg._compare_masking_impl(
                        eff_k, eff_b, seconds=min(seconds, 2.0), start_bar=start_bar, end_bar=end_bar,
                        backend=backend, device=device,
                    )
                    if isinstance(mk, dict) and mk.get("ok"):
                        b_map = mk.get("bands") or {}
                        vals = []
                        for bk in ("sub", "bass"):
                            bm = b_map.get(bk) or {}
                            if bm.get("a_dbfs") is not None and bm.get("b_dbfs") is not None:
                                vals.append(clm._compute_band_masking_db(float(bm["a_dbfs"]), float(bm["b_dbfs"])))
                        kb_mask_db = max(vals) if vals else round(float(mk.get("overall_overlap") or 0.0) * 10.0, 3)
                except Exception:
                    log.debug("Optional kick/bass masking check inside full converge skipped", exc_info=True)

            snap_tag: str | None = init_cp
            if not dry_run:
                idx_s = snap_counter[0]
                snap_counter[0] += 1
                if idx_s > 0:
                    snap_tag = pkg.mix_session.automatic_name(f"converge-iter-{idx_s}")
                    pkg.mix_session.save(snap_tag, include_plugin_params=False, track_indices=scoped_tracks)

            return {
                "ok": True,
                "silent": False,
                "integrated_lufs": float(loud["integrated_lufs"]),
                "true_peak_dbtp": float(loud["true_peak_dbtp"]),
                "low_end_correlation": float(loud["low_end_correlation"]) if loud.get("low_end_correlation") is not None else 0.85,
                "overall_correlation": float(loud["correlation"]) if loud.get("correlation") is not None else 0.75,
                "width_side_mid": float(loud["width_side_mid"]) if loud.get("width_side_mid") is not None else 0.45,
                "harshness_db": round(harsh_db, 3),
                "mud_db": round(mud_db, 3),
                "kick_bass_masking_db": round(kb_mask_db, 3),
                "overall_masking_db": round(kb_mask_db, 3),
                "master_gain_db": master_gain_db,
                "tracks": per_track,
                "snapshot": snap_tag,
            }

        def _apply_full(actions: list[dict[str, Any]]) -> dict[str, Any]:
            for act in actions:
                kind = act.get("kind")
                if kind == "eq_band":
                    r = _apply_eq(
                        track=int(act["track"]),
                        band=int(act["band"]),
                        freq_hz=float(act["freq_hz"]),
                        gain_db=float(act["after_db"]),
                        bandwidth=float(act.get("bandwidth", 0.5)),
                    )
                elif kind in ("gain_db", "master_volume_db"):
                    r = _apply_gain(track=int(act["track"]), gain_db=float(act["after_db"]))
                elif kind == "pan":
                    r = tool_refs["mixer_set_pan"](track=int(act["track"]), pan=float(act["after"]))
                elif kind == "stereo_separation":
                    r = tool_refs["mixer_set_stereo_separation"](track=int(act["track"]), separation=float(act["after"]))
                else:
                    r = {"ok": True}
                if isinstance(r, dict) and r.get("ok") is False:
                    return {"ok": False, "error": str(r.get("error") or f"Action {kind!r} failed")}
            return {"ok": True}

        def _restore_full(snapshot: Any) -> dict[str, Any]:
            target_cp = snapshot if isinstance(snapshot, str) and snapshot else init_cp
            if target_cp:
                return pkg.mix_session.restore(target_cp)
            return {"ok": True}

        try:
            res = clm.converge_multitrack_mix(
                tracks=tracks_spec,
                measure_fn=_measure_full,
                apply_fn=_apply_full,
                restore_fn=_restore_full,
                max_iterations=max_iterations,
                ceiling_dbtp=ceiling_dbtp,
                target_lufs=target_lufs,
                dry_run=dry_run,
            )
        except Exception as exc:
            if init_cp is not None:
                try:
                    pkg.mix_session.restore(init_cp)
                except Exception:
                    log.debug("Rollback restore failed for %s", init_cp, exc_info=True)
            return {
                "ok": False,
                "mode": mode,
                "dry_run": dry_run,
                "checkpoint": init_cp,
                "rolled_back_to_best": init_cp is not None,
                "error": str(exc),
            }

        # Guaranteed hard safety rollback if final state ever worsened or breached True Peak.
        if not dry_run and init_cp is not None and isinstance(res, dict):
            base_s = float(res.get("baseline_score") or 0.0)
            fin_s = float(res.get("final_score") or 0.0)
            fin_tp = res.get("final_true_peak_dbtp")
            base_tp_f = res.get("baseline_true_peak_dbtp")
            tp_breach = (
                fin_tp is not None
                and float(fin_tp) > ceiling_dbtp + 0.05
                and (base_tp_f is None or float(fin_tp) > float(base_tp_f) + 0.05)
            )
            if fin_s < base_s - 0.01 or tp_breach:
                pkg.mix_session.restore(init_cp)
                res["rolled_back_to_best"] = True
                res["final_score"] = base_s

        return {**res, "mode": mode, "checkpoint": init_cp, "tracks": tracks_spec}
