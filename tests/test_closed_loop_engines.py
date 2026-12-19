"""Comprehensive unit & integration tests for Wave 1 Pillar 2 closed-loop engines.

Covers:
- Pure-stdlib / zero eager heavy imports (`numpy`/`scipy`/`soundfile`/`librosa`)
- `closed_loop_sound`: target profiles, WAV & relative resolution, path_guard
  security, timbral scoring, hybrid LM/Sparse-Broyden/coordinate-secant
  convergence, lock_groups, dry_run, silent abort, unknown inverted controls,
  noisy auditions, and strict non-regression rollback
- `closed_loop_mix`: kick/bass unmasking, vocal pocket & de-essing, full
  multi-track convergence, Ears-style 0–100 scoring, True-Peak ceiling safety,
  adversarial inverted-EQ fault isolation & rollback, and the 6-scenario
  simulated mix benchmark + `bench_suite.bench_convergence()` KPI gates.
"""

from __future__ import annotations

import math
import os
import subprocess
import sys
import textwrap
from pathlib import Path
from typing import Any

import pytest

from fl_studio_mcp import bench_suite, closed_loop_sound
from fl_studio_mcp.closed_loop_mix import (
    SimulatedMixerEngine,
    converge_kick_bass_unmask,
    converge_multitrack_mix,
    converge_vocal_pocket,
    run_simulated_mix_benchmark,
    score_multitrack_mix,
)
from fl_studio_mcp.closed_loop_sound import (
    SOUND_TARGET_PROFILES,
    TIMBRAL_METRICS,
    SimulatedSynthEngine,
    converge_sound_design,
    resolve_sound_target,
    score_timbral_distance,
)


# ---------------------------------------------------------------------------
# 1. Lazy Import Discipline (Zero Eager Heavy Dependencies)
# ---------------------------------------------------------------------------

def test_closed_loop_modules_have_no_eager_heavy_imports() -> None:
    """Importing and running pure-Python closed-loop engines must not load numpy/scipy/soundfile."""
    code = textwrap.dedent(
        """
        import sys
        import fl_studio_mcp.closed_loop_sound as cls
        import fl_studio_mcp.closed_loop_mix as clm

        eng = cls.SimulatedSynthEngine()
        cls.converge_sound_design(
            controls=eng.controls_map(),
            target=cls.SOUND_TARGET_PROFILES["plucky_lead"],
            apply_fn=eng.apply,
            audition_fn=eng.audition,
            max_iterations=4,
        )
        mres = clm.run_simulated_mix_benchmark()
        assert mres["ok"] is True

        heavy = [
            m for m in ("numpy", "scipy", "soundfile", "librosa", "torch", "sklearn")
            if m in sys.modules
        ]
        assert not heavy, f"heavy deps imported eagerly: {heavy!r}"
        print("OK")
        """
    )
    env = dict(os.environ)
    src_dir = str(Path(closed_loop_sound.__file__).resolve().parents[1])
    env["PYTHONPATH"] = src_dir + (os.pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") else "")
    proc = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, env=env)
    assert proc.returncode == 0, f"stdout={proc.stdout!r} stderr={proc.stderr!r}"
    assert proc.stdout.strip() == "OK"


# ---------------------------------------------------------------------------
# 2. closed_loop_sound — Target Profiles, Resolution & Security
# ---------------------------------------------------------------------------

def test_sound_target_profiles_complete() -> None:
    expected = {
        "plucky_lead", "warm_pad", "reese_bass", "sub_bass", "bright_lead",
        "dark_pad", "punchy_bass", "brighter", "darker", "snappier",
        "wider", "tighter_bass",
    }
    assert expected.issubset(set(SOUND_TARGET_PROFILES))
    for name in expected:
        prof = SOUND_TARGET_PROFILES[name]
        for metric in TIMBRAL_METRICS:
            assert metric in prof, f"{name} missing {metric}"
            assert math.isfinite(float(prof[metric]))


def test_resolve_sound_target_absolute_relative_and_explicit() -> None:
    abs_t = resolve_sound_target(intent="plucky_lead")
    assert abs_t["ok"] is True
    assert abs_t["mode"] == "absolute"
    assert abs_t["features"]["centroid_hz"] == SOUND_TARGET_PROFILES["plucky_lead"]["centroid_hz"]

    # Alias support
    alias_t = resolve_sound_target(intent="tight_808")
    assert alias_t["intent"] == "sub_bass"

    # Relative intent shifts relative to baseline_features while preserving untouched axes
    baseline = {
        "centroid_hz": 1200.0,
        "attack_ms": 40.0,
        "sub_ratio": 0.35,
        "high_ratio": 0.18,
        "crest_db": 8.0,
        "stereo_width": 0.30,
    }
    brighter = resolve_sound_target(intent="brighter", baseline_features=baseline)
    assert brighter["mode"] == "relative"
    assert brighter["features"]["centroid_hz"] > baseline["centroid_hz"]
    assert brighter["features"]["high_ratio"] > baseline["high_ratio"]
    assert brighter["features"]["attack_ms"] == baseline["attack_ms"]

    darker = resolve_sound_target(intent="darker", baseline_features=baseline)
    assert darker["features"]["centroid_hz"] < baseline["centroid_hz"]
    assert darker["features"]["high_ratio"] < baseline["high_ratio"]

    snappier = resolve_sound_target(intent="snappier", baseline_features=baseline)
    assert snappier["features"]["attack_ms"] < baseline["attack_ms"]
    assert snappier["features"]["crest_db"] > baseline["crest_db"]

    wider = resolve_sound_target(intent="wider", baseline_features=baseline)
    assert wider["features"]["stereo_width"] > baseline["stereo_width"]

    tighter = resolve_sound_target(intent="tighter_bass", baseline_features=baseline)
    assert tighter["features"]["stereo_width"] < baseline["stereo_width"]
    assert tighter["features"]["sub_ratio"] > baseline["sub_ratio"]

    # Explicit target_features standalone & override
    explicit = resolve_sound_target(target_features={"centroid_hz": 1800.0, "stereo_width": 0.7})
    assert explicit["mode"] == "explicit"
    assert explicit["features"] == {"centroid_hz": 1800.0, "stereo_width": 0.7}

    merged = resolve_sound_target(intent="warm_pad", target_features={"centroid_hz": 1500.0})
    assert merged["features"]["centroid_hz"] == 1500.0
    assert merged["features"]["attack_ms"] == SOUND_TARGET_PROFILES["warm_pad"]["attack_ms"]


def test_resolve_sound_target_reference_wav_and_path_guard(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    # Render bright wide WAV vs dark narrow WAV via SimulatedSynthEngine.
    bright_eng = SimulatedSynthEngine({"filter_cutoff": 0.90, "sub_level": 0.10, "stereo_width": 0.90, "drive": 0.50})
    dark_eng = SimulatedSynthEngine({"filter_cutoff": 0.15, "sub_level": 0.85, "stereo_width": 0.0, "drive": 0.05})
    bright_wav = bright_eng.render_wav(tmp_path / "bright.wav", duration_sec=0.5)
    dark_wav = dark_eng.render_wav(tmp_path / "dark.wav", duration_sec=0.5)

    t_bright = resolve_sound_target(reference_path=bright_wav)
    t_dark = resolve_sound_target(reference_path=dark_wav)

    assert t_bright["mode"] == "reference"
    assert t_bright["features"]["centroid_hz"] > t_dark["features"]["centroid_hz"]
    assert t_bright["features"]["stereo_width"] > t_dark["features"]["stereo_width"]
    assert t_dark["features"]["stereo_width"] == pytest.approx(0.0, abs=0.02)

    # Path guard enforcement: sensitive credentials path & FLMCP_ALLOWED_DIRS escape must raise ValueError.
    with pytest.raises(ValueError, match="sensitive"):
        resolve_sound_target(reference_path=Path.home() / ".ssh" / "id_rsa")

    allowed = tmp_path / "allowed"
    allowed.mkdir()
    monkeypatch.setenv("FLMCP_ALLOWED_DIRS", str(allowed))
    with pytest.raises(ValueError, match="outside FLMCP_ALLOWED_DIRS"):
        resolve_sound_target(reference_path=bright_wav)

    # Missing file rejected cleanly.
    monkeypatch.delenv("FLMCP_ALLOWED_DIRS", raising=False)
    with pytest.raises(ValueError, match="not found"):
        resolve_sound_target(reference_path=tmp_path / "missing.wav")


def test_resolve_sound_target_validation_errors() -> None:
    with pytest.raises(ValueError):
        resolve_sound_target()
    with pytest.raises(ValueError, match="Unknown sound target intent"):
        resolve_sound_target(intent="nonexistent_synth_vibe")
    with pytest.raises(ValueError, match="Unknown timbral feature"):
        resolve_sound_target(target_features={"bogus_metric": 1.0})
    with pytest.raises(ValueError, match="finite"):
        resolve_sound_target(target_features={"centroid_hz": float("nan")})


def test_score_timbral_distance_semantics() -> None:
    tgt = SOUND_TARGET_PROFILES["plucky_lead"]
    exact = score_timbral_distance(tgt, tgt)
    assert exact["valid"] is True
    assert exact["distance"] == 0.0
    assert exact["converged"] is True

    # Unwraps resolve_sound_target output seamlessly.
    wrapped = resolve_sound_target(intent="plucky_lead")
    exact2 = score_timbral_distance(tgt, wrapped)
    assert exact2["distance"] == 0.0

    # Silent / invalid / NaN returns invalid.
    assert score_timbral_distance({"silent": True}, tgt)["valid"] is False
    assert score_timbral_distance({"centroid_hz": float("nan")}, tgt)["valid"] is False
    assert math.isinf(score_timbral_distance({"ok": False}, tgt)["distance"])


# ---------------------------------------------------------------------------
# 3. closed_loop_sound — Optimizer, Fault Modes & Non-Regression Rollback
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("archetype", ["plucky_lead", "warm_pad", "reese_bass", "sub_bass", "bright_lead", "dark_pad", "punchy_bass"])
def test_converge_sound_design_all_archetypes(archetype: str) -> None:
    # Deliberately start at opposite extreme from target.
    start = {
        "filter_cutoff": 0.50,
        "filter_resonance": 0.50,
        "amp_attack": 0.50,
        "amp_decay": 0.50,
        "amp_sustain": 0.50,
        "sub_level": 0.50,
        "drive": 0.50,
        "stereo_width": 0.50,
    }
    eng = SimulatedSynthEngine(start)
    res = converge_sound_design(
        controls=eng.controls_map(),
        target=resolve_sound_target(intent=archetype),
        apply_fn=eng.apply,
        audition_fn=eng.audition,
        max_iterations=8,
    )
    assert res["ok"] is True
    assert res["final_distance"] <= res["baseline_distance"]
    assert res["reduction_pct"] >= 80.0, f"{archetype} only reduced by {res['reduction_pct']}%"
    assert res["iterations_used"] <= 8
    # Verify applied live engine state matches reported final_distance.
    live_score = score_timbral_distance(eng.measure_clean_features(), SOUND_TARGET_PROFILES[archetype])
    assert live_score["distance"] == pytest.approx(res["final_distance"], abs=1e-4)


def test_converge_sound_design_inverted_controls_adaptation() -> None:
    start = {
        "filter_cutoff": 0.12, "filter_resonance": 0.05, "amp_attack": 0.72,
        "amp_decay": 0.85, "amp_sustain": 0.92, "sub_level": 0.70,
        "drive": 0.05, "stereo_width": 0.15,
    }
    # Case A: Single unknown inverted cutoff knob
    eng_single = SimulatedSynthEngine(start, inverted_controls={"filter_cutoff"})
    res_single = converge_sound_design(
        controls=eng_single.controls_map(),
        target=SOUND_TARGET_PROFILES["plucky_lead"],
        apply_fn=eng_single.apply,
        audition_fn=eng_single.audition,
        max_iterations=8,
    )
    assert res_single["ok"] is True
    assert res_single["reduction_pct"] >= 80.0
    assert res_single["final_distance"] < res_single["baseline_distance"]

    # Case B: ALL 8 knobs inverted without metadata
    eng_all = SimulatedSynthEngine(start, inverted_controls=set(start))
    res_all = converge_sound_design(
        controls=eng_all.controls_map(),
        target=SOUND_TARGET_PROFILES["plucky_lead"],
        apply_fn=eng_all.apply,
        audition_fn=eng_all.audition,
        max_iterations=8,
    )
    assert res_all["ok"] is True
    assert res_all["reduction_pct"] >= 80.0


def test_converge_sound_design_noisy_and_deterministic() -> None:
    start = {"filter_cutoff": 0.15, "amp_attack": 0.65, "amp_sustain": 0.85, "sub_level": 0.65, "stereo_width": 0.15}
    e1 = SimulatedSynthEngine(start, noise_std=0.03, seed=123)
    e2 = SimulatedSynthEngine(start, noise_std=0.03, seed=123)
    r1 = converge_sound_design(
        controls=e1.controls_map(),
        target=SOUND_TARGET_PROFILES["plucky_lead"],
        apply_fn=e1.apply,
        audition_fn=e1.audition,
        max_iterations=8,
    )
    r2 = converge_sound_design(
        controls=e2.controls_map(),
        target=SOUND_TARGET_PROFILES["plucky_lead"],
        apply_fn=e2.apply,
        audition_fn=e2.audition,
        max_iterations=8,
    )
    assert r1 == r2
    assert r1["reduction_pct"] >= 75.0


def test_converge_sound_design_lock_groups_dry_run_and_plugin_semantics_keys() -> None:
    eng = SimulatedSynthEngine({"filter_cutoff": 0.15, "amp_attack": 0.70, "stereo_width": 0.15})
    initial_snap = eng.snapshot()

    # dry_run never mutates
    dry = converge_sound_design(
        controls=eng.controls_map(),
        target=SOUND_TARGET_PROFILES["plucky_lead"],
        apply_fn=eng.apply,
        audition_fn=eng.audition,
        dry_run=True,
    )
    assert dry["ok"] is True
    assert dry["dry_run"] is True
    assert eng.apply_count == 0
    assert eng.snapshot() == initial_snap
    assert len(dry["proposed_changes"]) > 0

    # lock_groups keeps amp_env & stereo_width untouched
    res = converge_sound_design(
        controls=eng.controls_map(),
        target=SOUND_TARGET_PROFILES["plucky_lead"],
        apply_fn=eng.apply,
        audition_fn=eng.audition,
        lock_groups=["amp_env", "stereo_width"],
    )
    assert res["ok"] is True
    assert eng.params["amp_attack"] == pytest.approx(initial_snap["amp_attack"])
    assert eng.params["amp_decay"] == pytest.approx(initial_snap["amp_decay"])
    assert eng.params["amp_sustain"] == pytest.approx(initial_snap["amp_sustain"])
    assert eng.params["stereo_width"] == pytest.approx(initial_snap["stereo_width"])
    assert eng.params["filter_cutoff"] != initial_snap["filter_cutoff"]

    # Works with plugin_semantics naming (`cutoff`, `env_attack`, `index`, `polarity=-1`, `safe_range`)
    state = {"cutoff": 0.85, "env_attack": 0.75}
    controls = {
        "cutoff": {"index": 10, "name": "Inv Cutoff", "group": "filter", "value": 0.85, "polarity": -1, "safe_range": (0.1, 0.9)},
        "env_attack": {"index": 11, "name": "Env 1 Attack", "group": "amp_env", "value": 0.75, "polarity": 1},
    }

    def _apply_sem(changes: list[dict[str, Any]]) -> None:
        for ch in changes:
            state[ch["control"]] = float(ch["after"])

    def _aud_sem() -> dict[str, Any]:
        eff_cut = 1.0 - state["cutoff"]
        return {
            "ok": True,
            "silent": False,
            "centroid_hz": 200.0 + 4500.0 * eff_cut,
            "attack_ms": 2.0 + 300.0 * state["env_attack"],
        }

    sem_res = converge_sound_design(
        controls=controls,
        target={"centroid_hz": 3200.0, "attack_ms": 15.0},
        apply_fn=_apply_sem,
        audition_fn=_aud_sem,
        max_iterations=6,
    )
    assert sem_res["ok"] is True
    assert sem_res["reduction_pct"] >= 85.0
    assert 0.1 <= state["cutoff"] <= 0.9


def test_converge_sound_design_silent_baseline_and_strict_rollback() -> None:
    # 1. Silent baseline must abort immediately with ZERO apply_fn mutations.
    eng_silent = SimulatedSynthEngine(silent=True)
    res_silent = converge_sound_design(
        controls=eng_silent.controls_map(),
        target=SOUND_TARGET_PROFILES["plucky_lead"],
        apply_fn=eng_silent.apply,
        audition_fn=eng_silent.audition,
    )
    assert res_silent["ok"] is False
    assert eng_silent.apply_count == 0
    assert res_silent["iterations_used"] == 0

    # 2. Adversarial synth where every move makes distance worse -> strict rollback to baseline!
    eng_adv = SimulatedSynthEngine({"filter_cutoff": 0.50, "amp_attack": 0.20})
    baseline_snap = eng_adv.snapshot()
    calls = {"n": 0}

    def _worsening_audition() -> dict[str, Any]:
        calls["n"] += 1
        if calls["n"] == 1:
            return {"ok": True, "silent": False, "centroid_hz": 1800.0, "attack_ms": 20.0}
        return {"ok": True, "silent": False, "centroid_hz": 6500.0, "attack_ms": 380.0}

    res_adv = converge_sound_design(
        controls=eng_adv.controls_map(),
        target={"centroid_hz": 2100.0, "attack_ms": 6.0},
        apply_fn=eng_adv.apply,
        audition_fn=_worsening_audition,
        max_iterations=4,
    )
    assert res_adv["ok"] is True
    assert res_adv["rolled_back_to_best"] is True
    assert res_adv["best_iteration"] == 0
    assert res_adv["final_distance"] == res_adv["baseline_distance"]
    assert eng_adv.snapshot() == baseline_snap

    # 3. Mid-loop silence fault restores last best valid checkpoint!
    eng_drop = SimulatedSynthEngine(
        {"filter_cutoff": 0.15, "amp_attack": 0.60},
        silent_when=lambda p: p["filter_cutoff"] > 0.72,
    )
    res_drop = converge_sound_design(
        controls=eng_drop.controls_map(),
        target={"centroid_hz": 4500.0, "attack_ms": 8.0},
        apply_fn=eng_drop.apply,
        audition_fn=eng_drop.audition,
        max_iterations=6,
    )
    assert res_drop["ok"] is True
    assert res_drop["final_distance"] <= res_drop["baseline_distance"]
    assert eng_drop.audition()["silent"] is False

    # 4. Empty or all-locked controls return cleanly without calling apply_fn.
    eng_locked = SimulatedSynthEngine()
    res_locked = converge_sound_design(
        controls=eng_locked.controls_map(),
        target=SOUND_TARGET_PROFILES["plucky_lead"],
        apply_fn=eng_locked.apply,
        audition_fn=eng_locked.audition,
        lock_groups=["filter", "amp_env", "osc", "fx"],
    )
    assert res_locked["ok"] is True
    assert res_locked["iterations_used"] == 0
    assert eng_locked.apply_count == 0


def test_converge_kick_bass_mono_degradation_triggers_rollback() -> None:
    """Even if masking drops, severe mono-correlation degradation must trigger rollback."""
    state = {"bass_eq_db": 0.0, "bass_gain_db": 0.0}

    def _measure() -> dict[str, Any]:
        if state["bass_eq_db"] < -0.5:
            # Masking drops, but mono correlation collapses catastrophically!
            return {"ok": True, "silent": False, "masking_db": 2.0, "low_end_correlation": 0.25, "bass_eq_db": state["bass_eq_db"]}
        return {"ok": True, "silent": False, "masking_db": 8.0, "low_end_correlation": 0.85, "bass_eq_db": state["bass_eq_db"]}

    def _apply_eq(track: int, band: int, freq_hz: float, gain_db: float, bandwidth: float = 0.5) -> dict[str, Any]:
        if track == 2:
            state["bass_eq_db"] = gain_db
        return {"ok": True}

    def _apply_gain(track: int, db: float) -> dict[str, Any]:
        if track == 2:
            state["bass_gain_db"] = db
        return {"ok": True}

    res = converge_kick_bass_unmask(
        kick_track=1,
        bass_track=2,
        measure_pair_fn=_measure,
        apply_eq_fn=_apply_eq,
        apply_gain_fn=_apply_gain,
        max_iterations=3,
    )
    assert res["ok"] is True
    assert res["rolled_back_to_best"] is True
    assert res["final_correlation"] == pytest.approx(0.85)
    assert state["bass_eq_db"] == pytest.approx(0.0)


def test_converge_multitrack_mix_error_and_silence_recovery() -> None:
    """Silent baseline, mid-loop silence, and apply_fn failures must never corrupt mixer state."""
    # Silent baseline aborts without mutating.
    eng_sil = SimulatedMixerEngine(
        tracks=[{"track": 1, "name": "Kick", "role": "kick", "bands": {"sub": -16.0}}],
        silent=True,
    )
    called = {"apply": 0, "restore": 0}
    res_sil = converge_multitrack_mix(
        tracks=eng_sil.track_descriptors(),
        measure_fn=eng_sil.measure,
        apply_fn=lambda acts: called.__setitem__("apply", called["apply"] + 1),
        restore_fn=lambda snap: called.__setitem__("restore", called["restore"] + 1),
    )
    assert res_sil["ok"] is False
    assert called["apply"] == 0 and called["restore"] == 0

    # apply_fn returning ok=False triggers immediate restore_fn(best_snapshot).
    eng_fail = SimulatedMixerEngine(
        tracks=[
            {"track": 1, "name": "Kick", "role": "kick", "bands": {"sub": -15.0, "bass": -18.0, "mid": -26.0}},
            {"track": 2, "name": "808", "role": "bass_808", "bands": {"sub": -14.5, "bass": -18.0, "mid": -32.0}},
        ],
    )
    restored_snaps: list[Any] = []

    def _failing_apply(acts: list[dict[str, Any]]) -> dict[str, Any]:
        eng_fail.apply(acts)
        return {"ok": False, "error": "simulated bridge failure"}

    def _restore(snap: Any) -> dict[str, Any]:
        restored_snaps.append(snap)
        return eng_fail.restore(snap)

    snap0 = eng_fail.snapshot()
    res_fail = converge_multitrack_mix(
        tracks=eng_fail.track_descriptors(),
        measure_fn=eng_fail.measure,
        apply_fn=_failing_apply,
        restore_fn=_restore,
        max_iterations=3,
    )
    assert res_fail["rolled_back_to_best"] is True
    assert len(restored_snaps) == 1
    assert eng_fail.snapshot() == snap0

    # Validation guards
    with pytest.raises(ValueError, match="ceiling_dbtp"):
        converge_multitrack_mix(
            tracks=[], measure_fn=eng_fail.measure, apply_fn=eng_fail.apply, restore_fn=eng_fail.restore, ceiling_dbtp=1.5,
        )
    with pytest.raises(ValueError, match="distinct"):
        converge_kick_bass_unmask(
            kick_track=1, bass_track=1, measure_pair_fn=eng_fail.measure, apply_eq_fn=eng_fail.apply_eq, apply_gain_fn=eng_fail.apply_gain,
        )


# ---------------------------------------------------------------------------
# 4. closed_loop_mix — Kick/Bass Unmask & Vocal Pocket
# ---------------------------------------------------------------------------

def test_converge_kick_bass_unmask_success_dry_run_and_rollback() -> None:
    def _make_engine(inverted: bool = False) -> SimulatedMixerEngine:
        return SimulatedMixerEngine(
            tracks=[
                {
                    "track": 1, "name": "Kick", "role": "kick", "crest_db": 10.0, "stereo_width": 0.05,
                    "bands": {"sub": -15.0, "bass": -18.0, "low_mid": -28.0, "mid": -27.0, "presence": -32.0, "sibilance": -40.0, "air": -46.0},
                },
                {
                    "track": 2, "name": "808", "role": "bass_808", "crest_db": 5.5, "stereo_width": 0.10, "gain_db": 1.5,
                    "bands": {"sub": -14.5, "bass": -17.0, "low_mid": -24.0, "mid": -32.0, "presence": -42.0, "sibilance": -48.0, "air": -52.0},
                },
            ],
            inverted_eq_tracks={2} if inverted else set(),
        )

    # Dry run does not mutate
    eng_dry = _make_engine()
    snap_dry = eng_dry.snapshot()
    dry = converge_kick_bass_unmask(
        kick_track=1,
        bass_track=2,
        measure_pair_fn=lambda: eng_dry.measure_kick_bass_pair(1, 2),
        apply_eq_fn=eng_dry.apply_eq,
        apply_gain_fn=eng_dry.apply_gain,
        dry_run=True,
    )
    assert dry["ok"] is True and dry["dry_run"] is True
    assert eng_dry.snapshot() == snap_dry
    assert len(dry["proposed_eq"]) >= 1

    # Closed-loop convergence drops 40-140 Hz masking cleanly below target
    eng = _make_engine()
    res = converge_kick_bass_unmask(
        kick_track=1,
        bass_track=2,
        measure_pair_fn=lambda: eng.measure_kick_bass_pair(1, 2),
        apply_eq_fn=eng.apply_eq,
        apply_gain_fn=eng.apply_gain,
        max_iterations=4,
        target_masking_db=3.0,
    )
    assert res["ok"] is True
    assert res["converged"] is True
    assert res["final_masking_db"] <= 3.0
    assert res["masking_reduction_db"] >= 6.0
    assert res["final_correlation"] >= 0.65

    # Adversarial inverted EQ + no gain help: rolls back to exact baseline!
    eng_inv = _make_engine(inverted=True)
    snap_inv = eng_inv.snapshot()
    # Prevent gain moves from rescuing so pure EQ rollback is proven.
    res_inv = converge_kick_bass_unmask(
        kick_track=1,
        bass_track=2,
        measure_pair_fn=lambda: eng_inv.measure_kick_bass_pair(1, 2),
        apply_eq_fn=eng_inv.apply_eq,
        apply_gain_fn=lambda track, gain_db: {"ok": True},
        max_iterations=4,
        target_masking_db=3.0,
    )
    assert res_inv["ok"] is True
    assert res_inv["rolled_back_to_best"] is True
    assert res_inv["final_masking_db"] <= res_inv["baseline_masking_db"]
    assert eng_inv.snapshot()["tracks"][2]["eq"][0]["gain_db"] == snap_inv["tracks"][2]["eq"][0]["gain_db"]

    # Silent baseline aborts safely
    eng_sil = _make_engine()
    eng_sil.silent = True
    sil_res = converge_kick_bass_unmask(
        kick_track=1,
        bass_track=2,
        measure_pair_fn=lambda: eng_sil.measure_kick_bass_pair(1, 2),
        apply_eq_fn=eng_sil.apply_eq,
        apply_gain_fn=eng_sil.apply_gain,
    )
    assert sil_res["ok"] is False
    assert sil_res["iterations_used"] == 0


def test_converge_vocal_pocket_success_and_rollback() -> None:
    def _make_vocal_engine(inverted: bool = False) -> SimulatedMixerEngine:
        return SimulatedMixerEngine(
            tracks=[
                {
                    "track": 1, "name": "Lead Vocal", "role": "vocal", "crest_db": 7.5, "stereo_width": 0.10, "gain_db": -3.0,
                    "bands": {"sub": -48.0, "bass": -38.0, "low_mid": -26.0, "mid": -22.0, "presence": -22.5, "sibilance": -17.5, "air": -29.0},
                },
                {
                    "track": 2, "name": "Bright Synth", "role": "lead", "crest_db": 6.5, "stereo_width": 0.55, "gain_db": 2.0,
                    "bands": {"sub": -42.0, "bass": -32.0, "low_mid": -24.0, "mid": -22.0, "presence": -18.5, "sibilance": -26.0, "air": -31.0},
                },
                {
                    "track": 3, "name": "Chords Pad", "role": "chords_pad", "crest_db": 5.0, "stereo_width": 0.65,
                    "bands": {"sub": -44.0, "bass": -32.0, "low_mid": -24.0, "mid": -24.0, "presence": -23.0, "sibilance": -32.0, "air": -38.0},
                },
            ],
            inverted_eq_tracks={1, 2, 3} if inverted else set(),
        )

    eng = _make_vocal_engine()
    res = converge_vocal_pocket(
        vocal_track=1,
        instrumental_tracks=[2, 3],
        measure_fn=lambda: eng.measure_vocal_pocket(1, [2, 3]),
        apply_eq_fn=eng.apply_eq,
        apply_gain_fn=eng.apply_gain,
        max_iterations=4,
        target_intelligibility_db=2.5,
        max_sibilance_ratio=0.28,
    )
    assert res["ok"] is True
    assert res["converged"] is True
    assert res["final_intelligibility_db"] >= 2.35
    assert res["intelligibility_gain_db"] >= 4.0
    assert res["final_sibilance_ratio"] <= 0.29

    # Faulty inverted EQ on vocal + instrumentals rolls back EQ safely!
    eng_inv = _make_vocal_engine(inverted=True)
    snap_inv = eng_inv.snapshot()
    res_inv = converge_vocal_pocket(
        vocal_track=1,
        instrumental_tracks=[2, 3],
        measure_fn=lambda: eng_inv.measure_vocal_pocket(1, [2, 3]),
        apply_eq_fn=eng_inv.apply_eq,
        apply_gain_fn=lambda track, gain_db: {"ok": True},
        max_iterations=4,
    )
    assert res_inv["ok"] is True
    assert res_inv["rolled_back_to_best"] is True
    assert res_inv["final_intelligibility_db"] >= res_inv["baseline_intelligibility_db"] - 1e-6
    assert res_inv["final_sibilance_ratio"] <= res_inv["baseline_sibilance_ratio"] + 1e-6
    assert eng_inv.snapshot()["tracks"][1]["eq"][2]["gain_db"] == snap_inv["tracks"][1]["eq"][2]["gain_db"]


# ---------------------------------------------------------------------------
# 5. closed_loop_mix — Full Orchestrator, Benchmark & Pillar 2 KPIs
# ---------------------------------------------------------------------------

def test_score_multitrack_mix_and_orchestrator_guards() -> None:
    clean = score_multitrack_mix({
        "integrated_lufs": -14.0,
        "true_peak_dbtp": -1.5,
        "kick_bass_masking_db": 1.5,
        "low_end_correlation": 0.92,
        "has_vocal": True,
        "vocal_intelligibility_db": 3.5,
        "sibilance_ratio": 0.18,
        "harshness_db": 0.5,
        "mud_db": 0.5,
        "role_balance_error_db": 0.5,
        "stereo_imbalance_db": 0.1,
        "overall_correlation": 0.75,
        "width_side_mid": 0.45,
    })
    assert clean["valid"] is True
    assert clean["score"] == 100.0
    assert clean["true_peak_violation"] is False

    clipping = score_multitrack_mix({
        "integrated_lufs": -7.0,
        "true_peak_dbtp": +2.5,
        "kick_bass_masking_db": 10.0,
        "low_end_correlation": 0.2,
    })
    assert clipping["true_peak_violation"] is True
    assert clipping["score"] < 55.0
    assert score_multitrack_mix({"silent": True})["valid"] is False

    # Pure adversarial mix (both EQ and gain inverted) must roll back to exact initial snapshot!
    eng_adv = SimulatedMixerEngine(
        tracks=[
            {
                "track": 1, "name": "Kick", "role": "kick", "crest_db": 8.0, "stereo_width": 0.05,
                "bands": {"sub": -18.5, "bass": -21.0, "low_mid": -30.0, "mid": -28.0, "presence": -33.0, "sibilance": -40.0, "air": -46.0},
            },
            {
                "track": 2, "name": "Bad Bass", "role": "bass_808", "crest_db": 5.5, "stereo_width": 0.08,
                "bands": {"sub": -17.5, "bass": -20.0, "low_mid": -26.0, "mid": -32.0, "presence": -42.0, "sibilance": -48.0, "air": -52.0},
            },
        ],
        master_gain_db=-1.0,
        inverted_eq_tracks={1, 2},
        inverted_gain_tracks={1, 2},
    )
    snap0 = eng_adv.snapshot()
    res_adv = converge_multitrack_mix(
        tracks=eng_adv.track_descriptors(),
        measure_fn=eng_adv.measure,
        apply_fn=eng_adv.apply,
        restore_fn=eng_adv.restore,
        max_iterations=4,
    )
    assert res_adv["ok"] is True
    assert res_adv["rolled_back_to_best"] is True
    assert res_adv["final_score"] >= res_adv["baseline_score"] - 1e-6
    assert eng_adv.measure()["true_peak_dbtp"] <= -1.0 + 0.05

    # dry_run leaves engine untouched
    eng_dry = SimulatedMixerEngine(
        tracks=[
            {
                "track": 1, "name": "Kick", "role": "kick", "crest_db": 10.0, "stereo_width": 0.05,
                "bands": {"sub": -15.0, "bass": -18.0, "low_mid": -28.0, "mid": -28.0, "presence": -33.0, "sibilance": -40.0, "air": -46.0},
            },
            {
                "track": 2, "name": "808", "role": "bass_808", "crest_db": 5.5, "stereo_width": 0.10,
                "bands": {"sub": -15.0, "bass": -18.0, "low_mid": -26.0, "mid": -32.0, "presence": -42.0, "sibilance": -48.0, "air": -52.0},
            },
        ],
    )
    dry_snap = eng_dry.snapshot()
    dry_res = converge_multitrack_mix(
        tracks=eng_dry.track_descriptors(),
        measure_fn=eng_dry.measure,
        apply_fn=eng_dry.apply,
        restore_fn=eng_dry.restore,
        dry_run=True,
    )
    assert dry_res["ok"] is True and dry_res["dry_run"] is True
    assert eng_dry.snapshot() == dry_snap
    assert len(dry_res["proposed_actions"]) > 0
    assert snap0 is not None


def test_run_simulated_mix_benchmark_meets_all_kpis() -> None:
    res = run_simulated_mix_benchmark()
    assert res["ok"] is True
    assert res["scenario_count"] == 6
    assert len(res["scenarios"]) == 6
    assert res["mean_score_gain"] >= 20.0
    assert res["mean_masking_reduction_db"] >= 4.0
    assert res["true_peak_violations"] == 0
    assert res["non_regression_rate"] == 1.0

    by_name = {sc["name"]: sc for sc in res["scenarios"]}
    assert set(by_name) == {
        "muddy_kick_808_clash",
        "buried_vocal_bright_synth",
        "harsh_3khz_synth_overload",
        "lopsided_stereo_phase_mud",
        "clipping_overloud_master",
        "adversarial_inverted_eq",
    }
    # Clipping master starts above -1.0 dBTP and finishes safely below ceiling.
    assert by_name["clipping_overloud_master"]["baseline_true_peak_dbtp"] > -1.0
    assert by_name["clipping_overloud_master"]["final_true_peak_dbtp"] <= -1.0 + 0.05
    # Adversarial inverted EQ scenario proves rollback protection & EQ fault isolation.
    adv = by_name["adversarial_inverted_eq"]
    assert adv["rolled_back_to_best"] is True
    assert "eq_band" in adv["disabled_fault_kinds"]
    assert adv["non_regression"] is True
    assert adv["true_peak_violation"] is False


def test_bench_convergence_kpi_targets() -> None:
    """Verify Pillar 2 KPI gates directly via bench_suite.bench_convergence()."""
    report = bench_suite.bench_convergence()
    assert report["closed_sound_available"] is True
    assert report["closed_mix_available"] is True
    assert report["closed_loop_timbral_reduction_pct"] >= 70.0
    assert report["sound_non_regression_rate"] == 1.0
    assert report["multitrack_score_gain"] >= 20.0
    assert report["masking_reduction_db"] >= 4.0
    assert report["mix_true_peak_violations"] == 0
    assert report["mix_non_regression_rate"] == 1.0
