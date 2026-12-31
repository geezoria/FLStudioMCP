"""Tests for the closed-loop iterative mixing & mastering convergence engine."""

from __future__ import annotations

import pytest
from anyio import run
from mcp.client import Client

from fl_studio_mcp import mix_converge
from fl_studio_mcp.server import build_app
from fl_studio_mcp.tools import mixer as mixer_tools


def _fake_loudness(
    lufs: float = -12.5,
    tp: float = -2.5,
    width: float = 0.48,
    low_corr: float = 0.8,
    sub: float = -4.0,
    bass: float = -3.0,
    low_mid: float = -10.5,
    mid: float = -10.0,
    high_mid: float = -11.0,
    air: float = -13.0,
) -> dict:
    return {
        "integrated_lufs": lufs,
        "true_peak_dbtp": tp,
        "width_side_mid": width,
        "low_end_correlation": low_corr,
        "bands": {
            "Sub": {"hz": [20, 60], "rms_dbfs": lufs + sub, "relative_db": sub},
            "Bass": {"hz": [60, 250], "rms_dbfs": lufs + bass, "relative_db": bass},
            "Low-Mid": {"hz": [250, 500], "rms_dbfs": lufs + low_mid, "relative_db": low_mid},
            "Mid": {"hz": [500, 2000], "rms_dbfs": lufs + mid, "relative_db": mid},
            "High-Mid": {"hz": [2000, 6000], "rms_dbfs": lufs + high_mid, "relative_db": high_mid},
            "Air": {"hz": [6000, 20000], "rms_dbfs": lufs + air, "relative_db": air},
        },
    }


def test_resolve_profile_and_plan_master_iteration():
    target = mix_converge.resolve_target(profile="modern_trap")
    assert target.integrated_lufs == -8.5
    assert target.true_peak_ceiling_dbtp == -1.0

    # Too quiet and too dark in highs, too muddy in mids -> plans EQ + Master gain boost.
    measured = _fake_loudness(lufs=-13.0, tp=-4.0, low_mid=-6.0, mid=-6.0, high_mid=-16.0, air=-18.0)
    plan = mix_converge.plan_master_iteration(
        measured, target,
        current_eq=[{"band": 0, "gain_db": 0.0}, {"band": 1, "gain_db": 0.0}, {"band": 2, "gain_db": 0.0}],
        current_volume_db=0.0,
        current_stereo_sep=0.0,
    )
    assert not plan["converged"]
    kinds = {a["kind"]: a for a in plan["actions"]}
    assert "master_volume_db" in kinds and kinds["master_volume_db"]["delta_db"] > 0
    eq_by_band = {a["band"]: a for a in plan["actions"] if a["kind"] == "eq_band"}
    assert eq_by_band[1]["delta_db"] < 0  # cut muddy mids
    assert eq_by_band[2]["delta_db"] > 0  # lift dark highs

    # True peak overshoot must force a trim down, never a boost (even if Master sits below -18 dB!).
    hot = _fake_loudness(lufs=-10.0, tp=+0.8)
    hot_plan = mix_converge.plan_master_iteration(hot, target, [], 0.0, 0.0)
    vol_acts = [a for a in hot_plan["actions"] if a["kind"] == "master_volume_db"]
    assert vol_acts and vol_acts[0]["delta_db"] < 0
    low_master_hot = mix_converge.plan_master_iteration(hot, target, [], -24.0, 0.0)
    assert not [a for a in low_master_hot["actions"] if a["kind"] == "master_volume_db"]

    # Digital silence must NEVER falsely converge!
    silent = {"integrated_lufs": None, "true_peak_dbtp": None, "width_side_mid": None, "low_end_correlation": None, "bands": {}}
    silent_plan = mix_converge.plan_master_iteration(silent, target, [], 0.0, 0.0)
    assert silent_plan["converged"] is False and silent_plan["has_signal"] is False

    # Poor low-end mono correlation must move FL stereo separation POSITIVE (+1.0 = merged/mono).
    wide_sub = _fake_loudness(lufs=-8.5, tp=-1.5, low_corr=0.2)
    sep_plan = mix_converge.plan_master_iteration(wide_sub, target, [], 0.0, 0.0)
    sep_acts = [a for a in sep_plan["actions"] if a["kind"] == "stereo_separation"]
    assert sep_acts and sep_acts[0]["delta"] > 0


def test_unknown_profile_raises():
    with pytest.raises(ValueError, match="Unknown genre profile"):
        mix_converge.resolve_target(profile="vapor_polka")


def test_auto_match_reference_converges_and_rolls_back_on_regression(monkeypatch):
    monkeypatch.setenv("FLMCP_TOOLSETS", "compact")

    class MasterStub:
        def __init__(self):
            self.eq = [{"band": 0, "gain_db": 0.0}, {"band": 1, "gain_db": 0.0}, {"band": 2, "gain_db": 0.0}]
            self.vol_db = 0.0
            self.sep = 0.0
            self.saved = []
            self.restored = []

        def call(self, action, **p):
            if action == "mixer.trackInfo":
                return {"track": 0, "volume_db": self.vol_db, "stereo_separation": self.sep}
            if action == "mixer.getEQ":
                return {"track": 0, "bands": list(self.eq)}
            if action == "mixer.setEQBand":
                self.eq[p["band"]]["gain_db"] = p["gain_db"]
                return {"ok": True}
            if action == "mixer.setVolumeDb":
                self.vol_db = p["db"]
                return {"ok": True, "track": p["track"], "expected_db": self.vol_db, "clamped": False}
            if action == "mixer.setStereoSep":
                self.sep = p["separation"]
                return {"ok": True}
            return {"ok": True}

    stub = MasterStub()
    monkeypatch.setattr(mixer_tools, "get_client", lambda: stub)
    monkeypatch.setattr(mixer_tools.mix_session, "save", lambda name, **kw: stub.saved.append((name, kw)) or {"ok": True})
    monkeypatch.setattr(mixer_tools.mix_session, "restore", lambda name, **kw: stub.restored.append(name) or {"ok": True})

    # Sequence 1: baseline -> improves -> converges.
    seq = iter([
        _fake_loudness(lufs=-12.5, tp=-4.5, high_mid=-16.0, air=-18.0),
        _fake_loudness(lufs=-9.8, tp=-2.2, high_mid=-12.5, air=-14.2),
        _fake_loudness(lufs=-8.6, tp=-1.3, high_mid=-11.2, air=-13.1),
    ])
    monkeypatch.setattr(
        mixer_tools,
        "live_audio",
        None,
        raising=False,
    )
    # Stub `loudness.report` + `live_audio.capture_live` cleanly by monkeypatching inside `mixer_tools` test harness via tmp wav.
    from fl_studio_mcp import live_audio, loudness

    def fake_capture(seconds, output_path=None, **kw):
        import tempfile
        f = tempfile.NamedTemporaryFile(suffix=".wav", delete=False)
        f.close()
        return {"ok": True, "path": f.name, "temporary": True, "silent_capture": False}

    monkeypatch.setattr(live_audio, "capture_live", fake_capture)
    monkeypatch.setattr(loudness, "report", lambda wav, tgt: next(seq))

    async def run_conv():
        async with Client(build_app()) as client:
            res = await client.call_tool("fl_mixer", {
                "action": "auto_match_reference",
                "args": {"profile": "modern_trap", "max_iterations": 2, "dry_run": False},
            })
            assert not res.is_error
            data = res.structured_content
            assert data["ok"] and not data["rolled_back"]
            assert data["error_reduction"] > 1.0
            assert len(data["iterations"]) == 2
            assert stub.saved and not stub.restored

    run(run_conv)

    # Sequence 2: iteration 1 makes True Peak clip badly -> must auto-rollback!
    stub.vol_db = 0.0
    stub.saved.clear()
    stub.restored.clear()
    seq_bad = iter([
        _fake_loudness(lufs=-11.5, tp=-3.0),
        _fake_loudness(lufs=-7.0, tp=+2.5),  # worse error due to TP overshoot!
    ])
    monkeypatch.setattr(loudness, "report", lambda wav, tgt: next(seq_bad))

    async def run_rb():
        async with Client(build_app()) as client:
            res = await client.call_tool("fl_mixer", {
                "action": "auto_match_reference",
                "args": {"profile": "modern_trap", "max_iterations": 2, "dry_run": False},
            })
            assert not res.is_error
            data = res.structured_content
            assert data["rolled_back"] is True
            assert len(stub.restored) == 1

    run(run_rb)


def test_plan_unmask_actions_carves_secondary_and_recommends_sidechain():
    report = {
        "overall_overlap": 0.82,
        "clashes": [
            {"band": "Low Bass", "hz": [60, 120], "center_hz": 85, "severity": "high", "overlap": 0.82},
            {"band": "Mid", "hz": [500, 1000], "center_hz": 700, "severity": "medium", "overlap": 0.50},
        ],
    }
    plan = mix_converge.plan_unmask_actions(
        report,
        primary_track=1,
        secondary_track=2,
        current_secondary_eq=[{"band": 0, "gain_db": 0.0}, {"band": 1, "gain_db": 1.0}, {"band": 2, "gain_db": 0.0}],
    )
    assert plan["recommend_sidechain"] is True
    assert len(plan["eq_cuts"]) == 2
    assert plan["eq_cuts"][0]["band"] == 0 and plan["eq_cuts"][0]["after_db"] < 0
    assert plan["eq_cuts"][1]["band"] == 1 and plan["eq_cuts"][1]["after_db"] < 1.0


CLASH = {"ok": True, "overall_overlap": 0.8,
         "clashes": [{"band": "Low Bass", "hz": [60, 120], "center_hz": 85, "severity": "high", "overlap": 0.8}]}
CLEAR = {"ok": True, "overall_overlap": 0.25, "clashes": []}


def _unmask(monkeypatch, *measured, dry_run=False):
    """Run auto_unmask against a Mixer that takes every edit, with these measurements: `(result, EQ writes)`."""
    monkeypatch.setenv("FLMCP_TOOLSETS", "compact")
    writes = []

    class Stub:
        def call(self, action, **p):
            if action == "mixer.setEQBand":
                writes.append(p)
            return {"ok": True, "bands": [{"band": b, "gain_db": 0.0} for b in range(3)]}

    monkeypatch.setattr(mixer_tools, "get_client", lambda: Stub())
    monkeypatch.setattr(mixer_tools.mix_session, "save", lambda name, **kw: {"ok": True})
    reports = iter(measured)
    monkeypatch.setattr(mixer_tools, "_compare_masking_impl", lambda *a, **kw: (dict(next(reports)), None))
    out = {}

    async def exercise():
        async with Client(build_app()) as client:
            res = await client.call_tool("fl_mixer", {
                "action": "auto_unmask",
                "args": {"primary_track": 1, "secondary_track": 2, "verify": True, "dry_run": dry_run},
            })
            out.update(res.structured_content)

    run(exercise)
    return out, writes


@pytest.mark.parametrize("dry_run", [True, False])
@pytest.mark.parametrize("trouble, says", [
    ({"restore_warnings": ["mixer.solo(track=2, solo=False) failed"]}, "solo"),
    ({"silent_a": True}, "track 1"),
    ({"silent_b": True, "overall_overlap": 0.0, "clashes": []}, "track 2"),
])
def test_auto_unmask_changes_nothing_after_a_measurement_it_cannot_trust(monkeypatch, trouble, says, dry_run):
    out, writes = _unmask(monkeypatch, {**CLASH, **trouble}, dry_run=dry_run)
    assert out["ok"] is False and says in out["error"] and writes == []
    assert out.get("restore_warnings") == trouble.get("restore_warnings")


@pytest.mark.parametrize("trouble", [{"restore_warnings": ["mixer.mute failed"]}, {"silent_b": True}])
def test_auto_unmask_does_not_claim_an_improvement_it_did_not_measure(monkeypatch, trouble):
    out, writes = _unmask(monkeypatch, CLASH, {**CLEAR, **trouble})
    assert out["ok"] is False and "not verified" in out["error"] and len(writes) == 1
    assert out["overlap_reduction"] is None and out["overall_overlap_after"] is None
    assert out.get("restore_warnings") == trouble.get("restore_warnings")


def test_a_failed_capture_still_says_that_a_solo_was_left_on(monkeypatch):
    class Stub:
        def call(self, action, **p):
            if action == "mixer.allTracks":
                return {"tracks": [{"index": i, "name": str(i), "is_muted": False, "is_solo": False} for i in range(3)]}
            if action == "mixer.solo" and not p["solo"]:
                raise RuntimeError("FL is busy")
            return {"ok": True}

        def call_batch(self, items):
            return [{"ok": True, "result": {}} for _ in items]

    def no_capture(*a, **kw):
        raise RuntimeError("no loopback device")

    monkeypatch.setattr(mixer_tools, "get_client", lambda: Stub())
    monkeypatch.setattr(mixer_tools, "_capture_live_section", no_capture)
    with pytest.raises(RuntimeError, match="no loopback device.*kept a solo.*FL is busy"):
        mixer_tools._compare_masking_impl(1, 2, seconds=1.0, start_bar=None, end_bar=None, backend="auto", device=None)


def test_auto_unmask_applies_cuts_and_verifies_overlap_reduction(monkeypatch):
    monkeypatch.setenv("FLMCP_TOOLSETS", "compact")

    class UnmaskStub:
        def __init__(self):
            self.eq_writes = []
            self.saved = []

        def call(self, action, **p):
            if action == "mixer.allTracks":
                return {"tracks": [
                    {"index": 0, "name": "Master", "is_muted": False, "is_solo": False},
                    {"index": 1, "name": "Kick", "is_muted": False, "is_solo": False},
                    {"index": 2, "name": "808", "is_muted": False, "is_solo": False},
                ]}
            if action == "mixer.getEQ":
                return {"track": p["track"], "bands": [{"band": 0, "gain_db": 0.0}, {"band": 1, "gain_db": 0.0}, {"band": 2, "gain_db": 0.0}]}
            if action == "mixer.setEQBand":
                self.eq_writes.append(p)
                return {"ok": True}
            return {"ok": True}

        def call_batch(self, items):
            return [{"ok": True, "result": {}} for _ in items]

    stub = UnmaskStub()
    monkeypatch.setattr(mixer_tools, "get_client", lambda: stub)
    monkeypatch.setattr(mixer_tools.mix_session, "save", lambda name, **kw: stub.saved.append((name, kw)) or {"ok": True})

    from fl_studio_mcp import live_audio

    def fake_capture(seconds, output_path=None, **kw):
        import tempfile
        f = tempfile.NamedTemporaryFile(suffix=".wav", delete=False)
        f.close()
        return {"ok": True, "path": f.name, "temporary": True, "silent_capture": False}

    reports = iter([
        {
            "ok": True,
            "overall_overlap": 0.80,
            "clashes": [{"band": "Low Bass", "hz": [60, 120], "center_hz": 85, "severity": "high", "overlap": 0.80}],
        },
        {
            "ok": True,
            "overall_overlap": 0.25,
            "clashes": [],
        },
    ])
    monkeypatch.setattr(live_audio, "capture_live", fake_capture)
    monkeypatch.setattr(live_audio, "analyze_masking", lambda *a, **kw: next(reports))

    async def exercise():
        async with Client(build_app()) as client:
            res = await client.call_tool("fl_mixer", {
                "action": "auto_unmask",
                "args": {"primary_track": 1, "secondary_track": 2, "verify": True, "dry_run": False},
            })
            assert not res.is_error
            data = res.structured_content
            assert data["ok"] and len(data["applied_eq_cuts"]) == 1
            assert data["overlap_reduction"] == 0.55
            assert stub.eq_writes and stub.eq_writes[0]["track"] == 2 and stub.eq_writes[0]["gain_db"] < 0
            assert stub.saved and stub.saved[0][1]["track_indices"] == [1, 2]

    run(exercise)
