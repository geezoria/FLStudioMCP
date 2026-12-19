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
    assert res_fail["ok"] is False
    assert "simulated bridge failure" in res_fail["error"]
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


# ---------------------------------------------------------------------------
# 6. Wave 1 Audit Fix Pass WF-P2 Regression Tests
# ---------------------------------------------------------------------------

def test_dsp_c3_sound_audition_exception_rolls_back() -> None:
    """[DSP-C3] Exception in audition_fn restores best_vec and sets ok=False when best_iteration==0."""
    # Case A: audition raises on iteration 1 after apply_fn mutated live synth.
    eng0 = SimulatedSynthEngine({"filter_cutoff": 0.15, "amp_attack": 0.65, "stereo_width": 0.20})
    snap0 = eng0.snapshot()
    calls = {"n": 0}

    def _boom_on_iter1() -> dict[str, Any]:
        calls["n"] += 1
        if calls["n"] == 1:
            return eng0.audition()
        raise RuntimeError("audio bridge disconnected during audition")

    res0 = converge_sound_design(
        controls=eng0.controls_map(),
        target=SOUND_TARGET_PROFILES["plucky_lead"],
        apply_fn=eng0.apply,
        audition_fn=_boom_on_iter1,
        max_iterations=4,
    )
    assert res0["ok"] is False
    assert res0["best_iteration"] == 0
    assert res0["rolled_back_to_best"] is True
    assert "audio bridge disconnected" in res0["error"]
    assert "audio bridge disconnected" in res0["audition_error"]
    assert eng0.snapshot() == snap0
    assert res0["final_params"]["filter_cutoff"] == pytest.approx(snap0["filter_cutoff"])

    # Case B: audition improves on iteration 1, then raises on iteration 2 -> rolls back to iter 1!
    eng1 = SimulatedSynthEngine({"filter_cutoff": 0.15, "amp_attack": 0.65, "stereo_width": 0.20})
    iter1_snap: dict[str, float] = {}
    calls1 = {"n": 0}

    def _boom_on_iter2() -> dict[str, Any]:
        calls1["n"] += 1
        if calls1["n"] == 2:
            out = eng1.audition()
            iter1_snap.update(eng1.snapshot())
            return out
        if calls1["n"] == 3:
            raise RuntimeError("transient audition timeout")
        return eng1.audition()

    res1 = converge_sound_design(
        controls=eng1.controls_map(),
        target=SOUND_TARGET_PROFILES["plucky_lead"],
        apply_fn=eng1.apply,
        audition_fn=_boom_on_iter2,
        max_iterations=5,
        tolerance=0.001,
    )
    assert res1["best_iteration"] == 1
    assert res1["ok"] is True
    assert res1["rolled_back_to_best"] is True
    assert "transient audition timeout" in res1["audition_error"]
    assert eng1.snapshot() == iter1_snap

    # Case C: baseline audition raises -> zero mutations, ok=False.
    eng_base = SimulatedSynthEngine()
    res_base = converge_sound_design(
        controls=eng_base.controls_map(),
        target=SOUND_TARGET_PROFILES["plucky_lead"],
        apply_fn=eng_base.apply,
        audition_fn=lambda: (_ for _ in ()).throw(RuntimeError("baseline audio offline")),
    )
    assert res_base["ok"] is False
    assert res_base["rolled_back_to_best"] is False
    assert eng_base.apply_count == 0
    assert "baseline audio offline" in res_base["error"]


def test_dsp_c3_sound_partial_apply_failure_forces_full_rollback() -> None:
    """[DSP-C3] Partial apply_fn failure on iter 1 forces rollback even when current_vec == best_vec."""
    # Case A: apply_fn mutates first control then raises before finishing the batch.
    eng_exc = SimulatedSynthEngine({"filter_cutoff": 0.15, "amp_attack": 0.70, "stereo_width": 0.15})
    snap_exc = eng_exc.snapshot()
    state_exc = {"calls": 0}

    def _partial_raising_apply(changes: list[dict[str, Any]]) -> dict[str, Any]:
        state_exc["calls"] += 1
        if state_exc["calls"] == 1:
            assert len(changes) >= 2
            eng_exc.apply(changes[:1])  # Partial mutation before failure!
            raise RuntimeError("midi write interrupted")
        return eng_exc.apply(changes)

    res_exc = converge_sound_design(
        controls=eng_exc.controls_map(),
        target=SOUND_TARGET_PROFILES["plucky_lead"],
        apply_fn=_partial_raising_apply,
        audition_fn=eng_exc.audition,
        max_iterations=4,
    )
    assert state_exc["calls"] == 2  # Failed apply + forced rollback apply
    assert res_exc["ok"] is False
    assert res_exc["rolled_back_to_best"] is True
    assert "midi write interrupted" in res_exc["error"]
    assert "midi write interrupted" in res_exc["apply_error"]
    assert eng_exc.snapshot() == snap_exc

    # Case B: apply_fn mutates first control then returns {"ok": False}.
    eng_okf = SimulatedSynthEngine({"filter_cutoff": 0.15, "amp_attack": 0.70, "stereo_width": 0.15})
    snap_okf = eng_okf.snapshot()
    state_okf = {"calls": 0}

    def _partial_false_apply(changes: list[dict[str, Any]]) -> dict[str, Any]:
        state_okf["calls"] += 1
        if state_okf["calls"] == 1:
            eng_okf.apply(changes[:1])
            return {"ok": False, "error": "partial param rejection"}
        return eng_okf.apply(changes)

    res_okf = converge_sound_design(
        controls=eng_okf.controls_map(),
        target=SOUND_TARGET_PROFILES["plucky_lead"],
        apply_fn=_partial_false_apply,
        audition_fn=eng_okf.audition,
        max_iterations=4,
    )
    assert state_okf["calls"] == 2
    assert res_okf["ok"] is False
    assert res_okf["rolled_back_to_best"] is True
    assert "partial param rejection" in res_okf["error"]
    assert eng_okf.snapshot() == snap_okf


def test_dsp_c4_multitrack_mix_exception_rollback_and_ok_false() -> None:
    """[DSP-C4] converge_multitrack_mix rolls back on measure_fn/apply_fn exceptions and returns ok=False."""
    def _make_eng() -> SimulatedMixerEngine:
        return SimulatedMixerEngine(
            tracks=[
                {"track": 1, "name": "Kick", "role": "kick", "bands": {"sub": -15.0, "bass": -18.0, "mid": -26.0}},
                {"track": 2, "name": "808", "role": "bass_808", "gain_db": 2.0, "bands": {"sub": -14.0, "bass": -17.0, "mid": -32.0}},
            ],
        )

    # 1. apply_fn raises on iter 1 -> restore_fn called, ok=False + top-level error.
    eng_a = _make_eng()
    snap_a = eng_a.snapshot()
    restores_a: list[Any] = []

    def _raising_apply(acts: list[dict[str, Any]]) -> dict[str, Any]:
        eng_a.apply(acts[:1])
        raise RuntimeError("mixer bridge dropped")

    res_a = converge_multitrack_mix(
        tracks=eng_a.track_descriptors(),
        measure_fn=eng_a.measure,
        apply_fn=_raising_apply,
        restore_fn=lambda s: (restores_a.append(s), eng_a.restore(s))[1],
        max_iterations=3,
    )
    assert res_a["ok"] is False
    assert res_a["converged"] is False
    assert res_a["rolled_back_to_best"] is True
    assert "mixer bridge dropped" in res_a["error"]
    assert len(restores_a) == 1
    assert eng_a.snapshot() == snap_a

    # 2. measure_fn raises on iter 1 AFTER apply_fn mutated mixer -> restore_fn called, ok=False!
    eng_m = _make_eng()
    snap_m = eng_m.snapshot()
    restores_m: list[Any] = []
    m_calls = {"n": 0}

    def _raising_measure() -> dict[str, Any]:
        m_calls["n"] += 1
        if m_calls["n"] == 1:
            return eng_m.measure()
        raise RuntimeError("meter capture failed")

    res_m = converge_multitrack_mix(
        tracks=eng_m.track_descriptors(),
        measure_fn=_raising_measure,
        apply_fn=eng_m.apply,
        restore_fn=lambda s: (restores_m.append(s), eng_m.restore(s))[1],
        max_iterations=3,
    )
    assert res_m["ok"] is False
    assert res_m["rolled_back_to_best"] is True
    assert "meter capture failed" in res_m["error"]
    assert len(restores_m) == 1
    assert eng_m.snapshot() == snap_m

    # 3. measure_fn raises on iter 2 after iter 1 succeeded -> restores iter-1 snapshot, ok=True!
    eng_m2 = _make_eng()
    iter1_snap: dict[str, Any] = {}
    m2_calls = {"n": 0}

    def _raising_measure_iter2() -> dict[str, Any]:
        m2_calls["n"] += 1
        if m2_calls["n"] == 2:
            out = eng_m2.measure()
            iter1_snap.update(eng_m2.snapshot())
            return out
        if m2_calls["n"] == 3:
            raise RuntimeError("iter2 audio glitch")
        return eng_m2.measure()

    res_m2 = converge_multitrack_mix(
        tracks=eng_m2.track_descriptors(),
        measure_fn=_raising_measure_iter2,
        apply_fn=eng_m2.apply,
        restore_fn=eng_m2.restore,
        max_iterations=4,
    )
    assert res_m2["best_iteration"] == 1
    assert res_m2["ok"] is True
    assert res_m2["rolled_back_to_best"] is True
    assert "iter2 audio glitch" in res_m2["error"]
    assert eng_m2.snapshot() == iter1_snap


def test_dsp_c4_kick_bass_and_vocal_pocket_exception_and_partial_apply_rollback() -> None:
    """[DSP-C4] Partial apply / exception / ok=False rollback in kick/bass and vocal pocket controllers."""
    # --- Kick/Bass: partial EQ failure (edit #1 mutates bass, edit #2 kick raises) ---
    eng_kb = SimulatedMixerEngine(
        tracks=[
            {"track": 1, "name": "Kick", "role": "kick", "bands": {"sub": -15.0, "bass": -18.0, "mid": -28.0}},
            {"track": 2, "name": "808", "role": "bass_808", "gain_db": 2.0, "bands": {"sub": -14.0, "bass": -17.0, "mid": -32.0}},
        ],
    )
    kb_snap = eng_kb.snapshot()
    eq_seen = {"n": 0}

    def _partial_kb_eq(**kw: Any) -> dict[str, Any]:
        eq_seen["n"] += 1
        if eq_seen["n"] == 2:
            raise RuntimeError("kick EQ write fault")
        return eng_kb.apply_eq(**kw)

    res_kb_eq = converge_kick_bass_unmask(
        kick_track=1,
        bass_track=2,
        measure_pair_fn=lambda: eng_kb.measure_kick_bass_pair(1, 2),
        apply_eq_fn=_partial_kb_eq,
        apply_gain_fn=eng_kb.apply_gain,
        max_iterations=3,
    )
    assert res_kb_eq["ok"] is False
    assert res_kb_eq["rolled_back_to_best"] is True
    assert "kick EQ write fault" in res_kb_eq["error"]
    assert eng_kb.snapshot() == kb_snap

    # --- Kick/Bass: apply_gain_fn returns {"ok": False} after EQ applied ---
    eng_kbg = SimulatedMixerEngine(
        tracks=[
            {"track": 1, "name": "Kick", "role": "kick", "bands": {"sub": -15.0, "bass": -18.0, "mid": -28.0}},
            {"track": 2, "name": "808", "role": "bass_808", "gain_db": 2.5, "bands": {"sub": -13.0, "bass": -16.0, "mid": -32.0}},
        ],
    )
    kbg_snap = eng_kbg.snapshot()
    gain_calls = {"n": 0}

    def _fail_once_gain(track: int, gain_db: float) -> dict[str, Any]:
        gain_calls["n"] += 1
        if gain_calls["n"] == 1:
            eng_kbg.apply_gain(track=track, gain_db=gain_db)
            return {"ok": False, "error": "bass fader locked"}
        return eng_kbg.apply_gain(track=track, gain_db=gain_db)

    res_kbg = converge_kick_bass_unmask(
        kick_track=1,
        bass_track=2,
        measure_pair_fn=lambda: eng_kbg.measure_kick_bass_pair(1, 2),
        apply_eq_fn=eng_kbg.apply_eq,
        apply_gain_fn=_fail_once_gain,
        max_iterations=3,
    )
    assert res_kbg["ok"] is False
    assert res_kbg["rolled_back_to_best"] is True
    assert "bass fader locked" in res_kbg["error"]
    assert eng_kbg.snapshot() == kbg_snap

    # --- Kick/Bass: measure_pair_fn raises after edits applied ---
    eng_kbm = SimulatedMixerEngine(
        tracks=[
            {"track": 1, "name": "Kick", "role": "kick", "bands": {"sub": -15.0, "bass": -18.0, "mid": -28.0}},
            {"track": 2, "name": "808", "role": "bass_808", "gain_db": 2.0, "bands": {"sub": -14.0, "bass": -17.0, "mid": -32.0}},
        ],
    )
    kbm_snap = eng_kbm.snapshot()
    kbm_calls = {"n": 0}

    def _boom_kb_measure() -> dict[str, Any]:
        kbm_calls["n"] += 1
        if kbm_calls["n"] == 1:
            return eng_kbm.measure_kick_bass_pair(1, 2)
        raise RuntimeError("pair analyzer crashed")

    res_kbm = converge_kick_bass_unmask(
        kick_track=1,
        bass_track=2,
        measure_pair_fn=_boom_kb_measure,
        apply_eq_fn=eng_kbm.apply_eq,
        apply_gain_fn=eng_kbm.apply_gain,
        max_iterations=3,
    )
    assert res_kbm["ok"] is False
    assert res_kbm["rolled_back_to_best"] is True
    assert "pair analyzer crashed" in res_kbm["error"]
    assert eng_kbm.snapshot() == kbm_snap

    # --- Vocal Pocket: partial EQ ok=False + ValueError in gain + measure exception ---
    def _make_vp_eng() -> SimulatedMixerEngine:
        return SimulatedMixerEngine(
            tracks=[
                {"track": 1, "name": "Vocal", "role": "vocal", "gain_db": -3.0, "bands": {"mid": -22.0, "presence": -22.5, "sibilance": -17.5}},
                {"track": 2, "name": "Synth", "role": "lead", "gain_db": 2.0, "bands": {"mid": -22.0, "presence": -18.5, "sibilance": -26.0}},
                {"track": 3, "name": "Pad", "role": "chords_pad", "bands": {"mid": -24.0, "presence": -23.0, "sibilance": -32.0}},
            ],
        )

    eng_vp1 = _make_vp_eng()
    vp1_snap = eng_vp1.snapshot()
    vp_eq_calls = {"n": 0}

    def _partial_vp_eq(**kw: Any) -> dict[str, Any]:
        vp_eq_calls["n"] += 1
        if vp_eq_calls["n"] == 2:
            eng_vp1.apply_eq(**kw)
            return {"ok": False, "error": "pad EQ slot busy"}
        return eng_vp1.apply_eq(**kw)

    res_vp1 = converge_vocal_pocket(
        vocal_track=1,
        instrumental_tracks=[2, 3],
        measure_fn=lambda: eng_vp1.measure_vocal_pocket(1, [2, 3]),
        apply_eq_fn=_partial_vp_eq,
        apply_gain_fn=eng_vp1.apply_gain,
        max_iterations=3,
    )
    assert res_vp1["ok"] is False
    assert res_vp1["rolled_back_to_best"] is True
    assert "pad EQ slot busy" in res_vp1["error"]
    assert eng_vp1.snapshot()["tracks"][2]["eq"][1]["gain_db"] == vp1_snap["tracks"][2]["eq"][1]["gain_db"]
    assert eng_vp1.snapshot()["tracks"][3]["eq"][1]["gain_db"] == vp1_snap["tracks"][3]["eq"][1]["gain_db"]

    # ValueError in apply_gain_fn (must not double-invoke and must restore prior EQ edits!)
    eng_vp2 = _make_vp_eng()
    vp2_snap = eng_vp2.snapshot()
    vp_gain_calls = {"n": 0}

    def _vp_gain_value_error(track: int, gain_db: float) -> dict[str, Any]:
        vp_gain_calls["n"] += 1
        if vp_gain_calls["n"] == 1:
            raise ValueError("vocal gain out of range")
        return eng_vp2.apply_gain(track=track, gain_db=gain_db)

    res_vp2 = converge_vocal_pocket(
        vocal_track=1,
        instrumental_tracks=[2, 3],
        measure_fn=lambda: eng_vp2.measure_vocal_pocket(1, [2, 3]),
        apply_eq_fn=eng_vp2.apply_eq,
        apply_gain_fn=_vp_gain_value_error,
        max_iterations=3,
    )
    assert res_vp2["ok"] is False
    assert res_vp2["rolled_back_to_best"] is True
    assert "vocal gain out of range" in res_vp2["error"]
    assert vp_gain_calls["n"] == 2  # 1 failing call + 1 restore call (no double-invoke!)
    assert eng_vp2.snapshot()["tracks"][2]["eq"][1]["gain_db"] == vp2_snap["tracks"][2]["eq"][1]["gain_db"]
    assert eng_vp2.snapshot()["tracks"][1]["eq"][2]["gain_db"] == vp2_snap["tracks"][1]["eq"][2]["gain_db"]
    assert eng_vp2.snapshot()["tracks"][1]["gain_db"] == vp2_snap["tracks"][1]["gain_db"]

    # measure_fn raises after edits applied
    eng_vp3 = _make_vp_eng()
    vp3_snap = eng_vp3.snapshot()
    vp3_calls = {"n": 0}

    def _vp_measure_boom() -> dict[str, Any]:
        vp3_calls["n"] += 1
        if vp3_calls["n"] == 1:
            return eng_vp3.measure_vocal_pocket(1, [2, 3])
        raise RuntimeError("vocal bus meter lost")

    res_vp3 = converge_vocal_pocket(
        vocal_track=1,
        instrumental_tracks=[2, 3],
        measure_fn=_vp_measure_boom,
        apply_eq_fn=eng_vp3.apply_eq,
        apply_gain_fn=eng_vp3.apply_gain,
        max_iterations=3,
    )
    assert res_vp3["ok"] is False
    assert res_vp3["rolled_back_to_best"] is True
    assert "vocal bus meter lost" in res_vp3["error"]
    assert eng_vp3.snapshot()["tracks"][2]["eq"][1]["gain_db"] == vp3_snap["tracks"][2]["eq"][1]["gain_db"]
    assert eng_vp3.snapshot()["tracks"][1]["gain_db"] == vp3_snap["tracks"][1]["gain_db"]


def test_dsp_h10_plugin_semantics_compat_lock_groups_param_idx_and_float_polarity() -> None:
    """[DSP-H10] Group inference on map_plugin_parameters output, param_idx, and float polarity."""
    from fl_studio_mcp import plugin_semantics

    raw_params = [
        {"idx": 10, "name": "Filter 1 Cutoff", "value": 0.25},
        {"idx": 11, "name": "Filter 1 Reso", "value": 0.20},
        {"idx": 20, "name": "Env 1 Attack", "value": 0.65},
        {"idx": 21, "name": "Env 1 Sustain", "value": 0.80},
        {"idx": 30, "name": "Sub Osc Level", "value": 0.75},
        {"idx": 40, "name": "Reverb Width", "value": 0.15},
    ]
    mapped = plugin_semantics.map_plugin_parameters("Serum", raw_params, use_learned_cache=False)
    controls = mapped["controls"]
    assert "cutoff" in controls and "group" not in controls["cutoff"]
    assert "env_attack" in controls and "group" not in controls["env_attack"]

    state = {k: float(v["value"]) for k, v in controls.items()}

    def _apply(changes: list[dict[str, Any]]) -> dict[str, Any]:
        for ch in changes:
            state[ch["control"]] = float(ch["after"])
        return {"ok": True}

    def _aud() -> dict[str, Any]:
        return {
            "ok": True,
            "silent": False,
            "centroid_hz": 300.0 + 4000.0 * state["cutoff"],
            "attack_ms": 2.0 + 300.0 * state["env_attack"],
            "sub_ratio": 0.10 + 0.70 * state["sub_level"],
            "stereo_width": 0.05 + 0.90 * state["stereo_width"],
        }

    res = converge_sound_design(
        controls=controls,
        target={"centroid_hz": 3200.0, "attack_ms": 8.0, "sub_ratio": 0.18, "stereo_width": 0.75},
        apply_fn=_apply,
        audition_fn=_aud,
        lock_groups=["filter", "amp_env"],
        max_iterations=6,
    )
    assert res["ok"] is True
    # Filter & amp_env controls had no "group" key yet were inferred and locked!
    assert state["cutoff"] == pytest.approx(0.25)
    assert state["resonance"] == pytest.approx(0.20)
    assert state["env_attack"] == pytest.approx(0.65)
    assert state["env_sustain"] == pytest.approx(0.80)
    # Unlocked controls converged cleanly.
    assert state["sub_level"] < 0.30
    assert state["stereo_width"] > 0.65

    # param_idx + float polarity (-1.0 and -0.5 -> -1; bool / NaN -> +1)
    p_state = {"cutoff": 0.85, "stereo_width": 0.20}
    recorded_changes: list[dict[str, Any]] = []
    controls_float_pol = {
        "cutoff": {"param_idx": 77, "name": "Float Inv Cutoff", "value": 0.85, "polarity": -1.0},
        "stereo_width": {"param_idx": 88, "name": "Bool Pol Width", "value": 0.20, "polarity": False},
    }

    def _apply_fp(changes: list[dict[str, Any]]) -> dict[str, Any]:
        recorded_changes.extend(changes)
        for ch in changes:
            p_state[ch["control"]] = float(ch["after"])
        return {"ok": True}

    def _aud_fp() -> dict[str, Any]:
        return {
            "ok": True,
            "silent": False,
            "centroid_hz": 200.0 + 4500.0 * (1.0 - p_state["cutoff"]),
            "stereo_width": 0.05 + 0.90 * p_state["stereo_width"],
        }

    dry_fp = converge_sound_design(
        controls=controls_float_pol,
        target={"centroid_hz": 3200.0, "stereo_width": 0.75},
        apply_fn=_apply_fp,
        audition_fn=_aud_fp,
        dry_run=True,
    )
    by_ctrl = {c["control"]: c for c in dry_fp["proposed_changes"]}
    assert by_ctrl["cutoff"]["param"] == 77
    assert by_ctrl["cutoff"]["index"] == 77
    assert by_ctrl["cutoff"]["group"] == "filter"
    # Float polarity -1.0 makes Phase A move cutoff DOWNWARD to raise centroid!
    assert by_ctrl["cutoff"]["after"] < 0.85
    assert by_ctrl["stereo_width"]["param"] == 88
    # Bool polarity False must NOT become -1 -> moves UPWARD to increase stereo_width!
    assert by_ctrl["stereo_width"]["after"] > 0.20


def test_dsp_m12_kick_bass_rollback_preserves_eq_bandwidth() -> None:
    """[DSP-M12] converge_kick_bass_unmask preserves exact bass_eq_bw and kick_eq_bw on rollback."""
    # Case A: rollback to custom initial bandwidths on iteration 1 regression.
    eq_calls: list[dict[str, Any]] = []
    state = {"bass_eq_db": -1.0, "bass_eq_hz": 62.0, "bass_eq_bw": 0.72, "kick_eq_db": 0.5, "kick_eq_hz": 88.0, "kick_eq_bw": 0.64}
    meas_n = {"n": 0}

    def _meas_a() -> dict[str, Any]:
        meas_n["n"] += 1
        if meas_n["n"] == 1:
            return {
                "ok": True, "silent": False, "masking_db": 9.0, "clash_freq_hz": 62.0, "clash_bw": 0.82,
                "low_end_correlation": 0.85, **state, "bass_gain_db": 0.0,
            }
        # Always regress to force immediate rollback to init_state.
        return {
            "ok": True, "silent": False, "masking_db": 12.0, "clash_freq_hz": 62.0, "clash_bw": 0.82,
            "low_end_correlation": 0.85, **state, "bass_gain_db": 0.0,
        }

    def _apply_eq_a(track: int, band: int, freq_hz: float, gain_db: float, bandwidth: float = 0.5) -> dict[str, Any]:
        eq_calls.append({"track": track, "band": band, "freq_hz": freq_hz, "gain_db": gain_db, "bandwidth": bandwidth})
        if track == 2:
            state["bass_eq_db"], state["bass_eq_hz"], state["bass_eq_bw"] = gain_db, freq_hz, bandwidth
        elif track == 1:
            state["kick_eq_db"], state["kick_eq_hz"], state["kick_eq_bw"] = gain_db, freq_hz, bandwidth
        return {"ok": True}

    res_a = converge_kick_bass_unmask(
        kick_track=1,
        bass_track=2,
        measure_pair_fn=_meas_a,
        apply_eq_fn=_apply_eq_a,
        apply_gain_fn=lambda track, gain_db: {"ok": True},
        max_iterations=1,
    )
    assert res_a["rolled_back_to_best"] is True
    assert state["bass_eq_bw"] == pytest.approx(0.72)
    assert state["kick_eq_bw"] == pytest.approx(0.64)

    # Case B: iter 1 accepted with bass_eq_bw=0.78 & kick_eq_bw=0.60, iter 2 regresses -> restores 0.78 & 0.60!
    state_b = {"bass_eq_db": 0.0, "bass_eq_hz": 60.0, "bass_eq_bw": 0.50, "kick_eq_db": 0.0, "kick_eq_hz": 95.0, "kick_eq_bw": 0.50}
    meas_b_n = {"n": 0}

    def _meas_b() -> dict[str, Any]:
        meas_b_n["n"] += 1
        if meas_b_n["n"] == 1:
            return {
                "ok": True, "silent": False, "masking_db": 9.5, "clash_freq_hz": 60.0, "clash_bw": 0.78,
                "low_end_correlation": 0.85, **state_b, "bass_gain_db": 0.0,
            }
        if meas_b_n["n"] == 2:
            return {
                "ok": True, "silent": False, "masking_db": 5.5, "clash_freq_hz": 60.0, "clash_bw": 0.78,
                "low_end_correlation": 0.85, **state_b, "bass_gain_db": 0.0,
            }
        # Iteration 2 regresses -> roll back to iteration 1!
        return {
            "ok": True, "silent": False, "masking_db": 9.8, "clash_freq_hz": 60.0, "clash_bw": 0.78,
            "low_end_correlation": 0.85, **state_b, "bass_gain_db": 0.0,
        }

    def _apply_eq_b(track: int, band: int, freq_hz: float, gain_db: float, bandwidth: float = 0.5) -> dict[str, Any]:
        if track == 2:
            state_b["bass_eq_db"], state_b["bass_eq_hz"], state_b["bass_eq_bw"] = gain_db, freq_hz, bandwidth
        elif track == 1:
            state_b["kick_eq_db"], state_b["kick_eq_hz"], state_b["kick_eq_bw"] = gain_db, freq_hz, bandwidth
        return {"ok": True}

    res_b = converge_kick_bass_unmask(
        kick_track=1,
        bass_track=2,
        measure_pair_fn=_meas_b,
        apply_eq_fn=_apply_eq_b,
        apply_gain_fn=lambda track, gain_db: {"ok": True},
        max_iterations=2,
    )
    assert res_b["best_iteration"] == 1
    assert res_b["rolled_back_to_best"] is True
    assert state_b["bass_eq_bw"] == pytest.approx(0.78)
    assert state_b["kick_eq_bw"] == pytest.approx(0.60)


def test_dsp_m13_inverted_eq_gain_fallback_and_vocal_string_keys() -> None:
    """[DSP-M13] Gain fallback continues after inverted EQ AND vocal pocket honors JSON string keys."""
    # 1. Kick/Bass: bass_low <= kick_low + 1.2 so iter 1 proposes ONLY EQ (no gain_edits).
    # Inverted EQ fails on iter 1 -> disables EQ -> iter 2+ falls back to bass gain trim!
    eng_kb = SimulatedMixerEngine(
        tracks=[
            {
                "track": 1, "name": "Kick", "role": "kick", "crest_db": 10.0, "stereo_width": 0.05,
                "bands": {"sub": -15.0, "bass": -18.0, "low_mid": -28.0, "mid": -27.0, "presence": -32.0, "sibilance": -40.0, "air": -46.0},
            },
            {
                "track": 2, "name": "808", "role": "bass_808", "crest_db": 5.5, "stereo_width": 0.10, "gain_db": 0.0,
                "bands": {"sub": -15.5, "bass": -18.5, "low_mid": -26.0, "mid": -32.0, "presence": -42.0, "sibilance": -48.0, "air": -52.0},
            },
        ],
        inverted_eq_tracks={2},
    )
    res_kb = converge_kick_bass_unmask(
        kick_track=1,
        bass_track=2,
        measure_pair_fn=lambda: eng_kb.measure_kick_bass_pair(1, 2),
        apply_eq_fn=eng_kb.apply_eq,
        apply_gain_fn=eng_kb.apply_gain,
        max_iterations=4,
        target_masking_db=3.0,
    )
    assert res_kb["ok"] is True
    assert res_kb["rolled_back_to_best"] is True
    assert len(res_kb["history"]) >= 2
    assert res_kb["history"][0]["accepted"] is False
    assert res_kb["history"][0]["gain_edits"] == []  # Confirmed iter 1 had no gain edits
    assert len(res_kb["applied_gain"]) >= 1  # Gain fallback ran on subsequent iterations!
    assert res_kb["final_masking_db"] < res_kb["baseline_masking_db"] - 2.0
    assert eng_kb.snapshot()["tracks"][2]["eq"][0]["gain_db"] == pytest.approx(0.0)

    # 2. Vocal Pocket: v2i >= 1.8 so iter 1 proposes ONLY EQ (no gain_edits).
    # Inverted EQ fails on iter 1 -> disables EQ -> iter 2+ falls back to vocal gain boost!
    vp_state = {"inst_eq": 0.0, "vocal_gain": 0.0}

    def _vp_inv_meas() -> dict[str, Any]:
        # Inverted EQ makes inst_eq cut actually BOOST instrumental presence!
        eff_inst_pres = -18.0 - vp_state["inst_eq"]
        eff_vox_pres = -17.5 + vp_state["vocal_gain"]
        return {
            "ok": True,
            "silent": False,
            "intelligibility_db": round(eff_vox_pres - eff_inst_pres, 3),
            "sibilance_ratio": 0.18,
            "vocal_to_inst_db": round(2.0 + vp_state["vocal_gain"], 3),
            "inst_eq_db": {"2": vp_state["inst_eq"]},
            "vocal_deess_db": 0.0,
            "vocal_gain_db": vp_state["vocal_gain"],
        }

    def _vp_inv_eq(track: int, band: int, freq_hz: float, gain_db: float, bandwidth: float = 0.45) -> dict[str, Any]:
        if track == 2:
            vp_state["inst_eq"] = gain_db
        return {"ok": True}

    def _vp_inv_gain(track: int, gain_db: float) -> dict[str, Any]:
        if track == 1:
            vp_state["vocal_gain"] = gain_db
        return {"ok": True}

    res_vp = converge_vocal_pocket(
        vocal_track=1,
        instrumental_tracks=[2],
        measure_fn=_vp_inv_meas,
        apply_eq_fn=_vp_inv_eq,
        apply_gain_fn=_vp_inv_gain,
        max_iterations=4,
        target_intelligibility_db=2.5,
    )
    assert res_vp["ok"] is True
    assert res_vp["rolled_back_to_best"] is True
    assert len(res_vp["history"]) >= 2
    assert res_vp["history"][0]["accepted"] is False
    assert res_vp["history"][0]["gain_edits"] == []
    assert len(res_vp["applied_gain"]) >= 1
    assert res_vp["final_intelligibility_db"] > res_vp["baseline_intelligibility_db"] + 1.0
    assert vp_state["inst_eq"] == pytest.approx(0.0)

    # 3. Vocal Pocket: JSON string track keys in inst_eq_db and instrumental_clash_weights!
    str_state = {2: -3.0, 3: -1.0}
    str_calls = {"n": 0}

    def _str_key_meas() -> dict[str, Any]:
        str_calls["n"] += 1
        return {
            "ok": True,
            "silent": False,
            # Regress on iter 1 so rollback verifies initial string-keyed inst_eq_db values!
            "intelligibility_db": 0.5 if str_calls["n"] == 1 else -1.0,
            "sibilance_ratio": 0.18,
            "vocal_to_inst_db": 2.0,
            "inst_eq_db": {"2": str_state[2], "3": str_state[3]},
            "instrumental_clash_weights": {"2": 1.0, "3": 0.35},
            "vocal_deess_db": 0.0,
            "vocal_gain_db": 0.0,
        }

    dry_str = converge_vocal_pocket(
        vocal_track=1,
        instrumental_tracks=[2, 3],
        measure_fn=_str_key_meas,
        apply_eq_fn=lambda **kw: {"ok": True},
        apply_gain_fn=lambda **kw: {"ok": True},
        dry_run=True,
    )
    by_t = {e["track"]: e for e in dry_str["proposed_eq"]}
    assert by_t[2]["before_db"] == pytest.approx(-3.0)
    assert by_t[3]["before_db"] == pytest.approx(-1.0)
    # Weight 1.0 on "2" produces a deeper cut than weight 0.35 on "3".
    cut2 = by_t[2]["before_db"] - by_t[2]["after_db"]
    cut3 = by_t[3]["before_db"] - by_t[3]["after_db"]
    assert cut2 > cut3 * 2.0

    # Rollback preserves string-keyed baseline EQ (-3.0 and -1.0, not 0.0!).
    str_calls["n"] = 0

    def _str_apply_eq(track: int, band: int, freq_hz: float, gain_db: float, bandwidth: float = 0.45) -> dict[str, Any]:
        str_state[track] = gain_db
        return {"ok": True}

    res_str_rb = converge_vocal_pocket(
        vocal_track=1,
        instrumental_tracks=[2, 3],
        measure_fn=_str_key_meas,
        apply_eq_fn=_str_apply_eq,
        apply_gain_fn=lambda **kw: {"ok": True},
        max_iterations=1,
    )
    assert res_str_rb["rolled_back_to_best"] is True
    assert str_state[2] == pytest.approx(-3.0)
    assert str_state[3] == pytest.approx(-1.0)


def test_dsp_m17_ogg_in_wav_stereo_width_extraction(tmp_path: Path) -> None:
    """[DSP-M17] _measure_wav_stereo_width decodes FL Studio Ogg-in-WAV (0x674F / 0x6750)."""
    import io
    import struct

    np = pytest.importorskip("numpy")
    sf = pytest.importorskip("soundfile")

    def _write_ogg_in_wav(dest: Path, stereo: Any, sr: int, fmt_tag: int) -> Path:
        ogg_buf = io.BytesIO()
        sf.write(ogg_buf, stereo, sr, format="OGG", subtype="VORBIS")
        ogg_bytes = ogg_buf.getvalue()
        assert ogg_bytes.startswith(b"OggS")

        fmt_body = struct.pack("<HHIIHH", fmt_tag, 2, sr, sr * 4, 4, 16)
        fmt_chunk = b"fmt " + struct.pack("<I", len(fmt_body)) + fmt_body
        data_pad = b"\x00" if (len(ogg_bytes) & 1) else b""
        data_chunk = b"data" + struct.pack("<I", len(ogg_bytes)) + ogg_bytes + data_pad
        riff_body = b"WAVE" + fmt_chunk + data_chunk
        dest.write_bytes(b"RIFF" + struct.pack("<I", len(riff_body)) + riff_body)
        return dest

    sr = 22050
    t = np.linspace(0.0, 0.4, int(sr * 0.4), endpoint=False)
    left = 0.5 * np.sin(2.0 * math.pi * 220.0 * t)
    # Wide signal: R is 90-deg quadrature + counter-phase harmonic -> high Side/Mid ratio.
    right_wide = 0.5 * np.cos(2.0 * math.pi * 220.0 * t) - 0.35 * np.sin(2.0 * math.pi * 440.0 * t)
    stereo_wide = np.column_stack([left, right_wide]).astype(np.float32)
    stereo_mono = np.column_stack([left, left]).astype(np.float32)

    wide_674f = _write_ogg_in_wav(tmp_path / "fl_wide_674f.wav", stereo_wide, sr, 0x674F)
    mono_6750 = _write_ogg_in_wav(tmp_path / "fl_mono_6750.wav", stereo_mono, sr, 0x6750)

    # Confirm direct sf.SoundFile rejects the FL Ogg-in-WAV wrapper (proving fallback is exercised).
    with pytest.raises(Exception):
        with sf.SoundFile(str(wide_674f)):
            pass

    w_wide = closed_loop_sound._measure_wav_stereo_width(wide_674f)
    w_mono = closed_loop_sound._measure_wav_stereo_width(mono_6750)
    assert w_wide >= 0.55
    assert w_mono <= 0.05

    # End-to-end through resolve_sound_target(reference_path=...)
    ref_target = resolve_sound_target(reference_path=wide_674f)
    assert ref_target["ok"] is True
    assert ref_target["features"]["stereo_width"] >= 0.55


def test_dsp_l22_unclamped_baseline_outside_safe_range() -> None:
    """[DSP-L22] Live baseline outside safe_range is preserved when converged/dry-run/rolled back."""
    state = {"filter_cutoff": 0.98}
    controls = {
        "filter_cutoff": {
            "idx": 0,
            "name": "Cutoff",
            "group": "filter",
            "value": 0.98,
            "safe_range": (0.1, 0.9),
        },
    }
    apply_calls: list[list[dict[str, Any]]] = []

    def _apply(changes: list[dict[str, Any]]) -> dict[str, Any]:
        apply_calls.append(changes)
        for ch in changes:
            state[ch["control"]] = float(ch["after"])
        return {"ok": True}

    def _aud() -> dict[str, Any]:
        return {"ok": True, "silent": False, "centroid_hz": 400.0 + 4000.0 * state["filter_cutoff"]}

    # Case A: already converged at baseline -> final_params keeps 0.98 (NOT clamped 0.9), zero applies!
    conv_res = converge_sound_design(
        controls=controls,
        target={"centroid_hz": 400.0 + 4000.0 * 0.98},
        apply_fn=_apply,
        audition_fn=_aud,
    )
    assert conv_res["ok"] is True
    assert conv_res["converged"] is True
    assert conv_res["iterations_used"] == 0
    assert apply_calls == []
    assert conv_res["final_params"]["filter_cutoff"] == pytest.approx(0.98)

    # Case B: dry_run reports live baseline 0.98 while clamping proposed optimization step into [0.1, 0.9].
    dry_res = converge_sound_design(
        controls=controls,
        target={"centroid_hz": 1200.0},
        apply_fn=_apply,
        audition_fn=_aud,
        dry_run=True,
    )
    assert dry_res["final_params"]["filter_cutoff"] == pytest.approx(0.98)
    assert dry_res["proposed_changes"][0]["before"] == pytest.approx(0.98)
    assert 0.1 <= dry_res["proposed_changes"][0]["after"] <= 0.9

    # Case C: optimization improves -> proposed step is clamped inside [0.1, 0.9].
    opt_res = converge_sound_design(
        controls=controls,
        target={"centroid_hz": 3800.0},
        apply_fn=_apply,
        audition_fn=_aud,
        max_iterations=4,
    )
    assert opt_res["ok"] is True
    assert 0.1 <= state["filter_cutoff"] <= 0.9
    assert 0.1 <= opt_res["final_params"]["filter_cutoff"] <= 0.9

    # Case D: optimization worsens -> strict rollback restores exact unclamped baseline 0.98!
    state["filter_cutoff"] = 0.98
    w_calls = {"n": 0}

    def _worse_aud() -> dict[str, Any]:
        w_calls["n"] += 1
        return {"ok": True, "silent": False, "centroid_hz": 2000.0 if w_calls["n"] == 1 else 9000.0}

    rb_res = converge_sound_design(
        controls=controls,
        target={"centroid_hz": 1600.0},
        apply_fn=_apply,
        audition_fn=_worse_aud,
        max_iterations=2,
    )
    assert rb_res["rolled_back_to_best"] is True
    assert state["filter_cutoff"] == pytest.approx(0.98)
    assert rb_res["final_params"]["filter_cutoff"] == pytest.approx(0.98)
