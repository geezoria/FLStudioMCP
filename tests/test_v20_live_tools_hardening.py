"""Wave 2 Audit Fix Pass WF2-A regression tests for live FL closed-loop tools.

Covers verified findings R2-C1, R2-C2, R2-H3, R2-H4, R2-H5, R2-H6, and R2-M12
using real `live_audio.analyze_masking()` Title Case band keys, real stereo WAV
synthesis, real `loudness.report()` outputs, real `plugin_semantics` profiles,
and real `sound_design` snapshot restore round-trips.
"""

from __future__ import annotations

import math
import struct
import wave
from pathlib import Path
from typing import Any

import pytest

from fl_studio_mcp import (
    closed_loop_mix,
    closed_loop_sound,
    live_audio,
    loudness as loudness_mod,
    sound_design,
)
from fl_studio_mcp.tools import mixer as mixer_tools, plugins as plugin_tools
from fl_studio_mcp.tools.mixer._ai_mix import _lookup_masking_band


# ---------------------------------------------------------------------------
# Pure-stdlib WAV synthesis & minimal tool-registrar harness
# ---------------------------------------------------------------------------


def _write_stereo_wav(path: Path, samples_lr: list[tuple[float, float]], sr: int = 24000) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    buf = bytearray()
    for lv, rv in samples_lr:
        li = int(round(max(-1.0, min(1.0, lv)) * 32767.0))
        ri = int(round(max(-1.0, min(1.0, rv)) * 32767.0))
        buf.extend(struct.pack("<hh", li, ri))
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(2)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(bytes(buf))
    return path


def _synth_tones_wav(
    path: Path,
    tones: list[tuple[float, float]],
    *,
    seconds: float = 0.6,
    sr: int = 24000,
    left_gain: float = 1.0,
    right_gain: float = 1.0,
    phase_offset_r: float = 0.0,
) -> Path:
    n = int(sr * seconds)
    frames: list[tuple[float, float]] = []
    for i in range(n):
        t = i / sr
        l_val = 0.0
        r_val = 0.0
        for freq_hz, amp in tones:
            ang = 2.0 * math.pi * freq_hz * t
            l_val += amp * math.sin(ang)
            r_val += amp * math.sin(ang + phase_offset_r)
        frames.append((l_val * left_gain, r_val * right_gain))
    return _write_stereo_wav(path, frames, sr=sr)


class _ToolBag:
    def __init__(self) -> None:
        self.tools: dict[str, Any] = {}

    def read(self, _title: str, **_kw: Any):
        def _dec(fn: Any) -> Any:
            self.tools[fn.__name__] = fn
            return fn

        return _dec

    def write(self, _title: str, **_kw: Any):
        def _dec(fn: Any) -> Any:
            self.tools[fn.__name__] = fn
            return fn

        return _dec


def _mixer_tool(name: str):
    bag = _ToolBag()
    mixer_tools.register(bag)
    return bag.tools[name]


def _plugin_tool(name: str):
    bag = _ToolBag()
    plugin_tools.register(bag)
    return bag.tools[name]


# ---------------------------------------------------------------------------
# R2-C1: Real Title Case band keys from live_audio.analyze_masking()
# ---------------------------------------------------------------------------


def test_r2_c1_lookup_masking_band_matches_title_case_and_aliases():
    real_bands = {
        "Sub": {"center_hz": 40, "a_dbfs": -16.0, "b_dbfs": -15.0},
        "Low Bass": {"center_hz": 85, "a_dbfs": -14.0, "b_dbfs": -13.0},
        "Upper Bass": {"center_hz": 180, "a_dbfs": -24.0, "b_dbfs": -22.0},
        "Upper-Mid": {"center_hz": 1600, "a_dbfs": -20.0, "b_dbfs": -15.0},
        "Presence": {"center_hz": 3800, "a_dbfs": -19.0, "b_dbfs": -16.0},
        "Air": {"center_hz": 10000, "a_dbfs": -18.0, "b_dbfs": -30.0},
    }
    assert _lookup_masking_band(real_bands, "Sub", "sub")["center_hz"] == 40
    assert _lookup_masking_band(real_bands, "Low Bass", "low_bass", "bass")["center_hz"] == 85
    assert _lookup_masking_band(real_bands, "Upper Bass", "upper_bass")["center_hz"] == 180
    assert _lookup_masking_band(real_bands, "Upper-Mid", "upper_mid")["center_hz"] == 1600
    assert _lookup_masking_band(real_bands, "Presence", "presence")["center_hz"] == 3800
    assert _lookup_masking_band(real_bands, "Air", "air")["center_hz"] == 10000

    # Lowercase mock aliases still resolve cleanly.
    mock_bands = {"sub": {"a_dbfs": -15.0}, "bass": {"a_dbfs": -16.0}, "high_mid": {"a_dbfs": -17.0}}
    assert _lookup_masking_band(mock_bands, "Sub", "sub")["a_dbfs"] == -15.0
    assert _lookup_masking_band(mock_bands, "Low Bass", "low_bass", "bass")["a_dbfs"] == -16.0
    assert _lookup_masking_band(mock_bands, "Presence", "presence", "high_mid")["a_dbfs"] == -17.0


def test_r2_c1_kick_bass_real_analyze_masking_picks_peak_band_center_hz(monkeypatch, tmp_path: Path):
    """Real `live_audio.analyze_masking()` produces Title Case 'Sub'/'Low Bass'/'Upper Bass';
    an 85 Hz Low Bass clash must carve around 85 Hz (not hardcoded 60/105/75)."""
    eq_state: dict[tuple[int, int], dict[str, float]] = {}
    vol_state: dict[int, float] = {0: 0.0, 1: 0.0, 2: 0.0}
    checkpoints: dict[str, Any] = {}

    class _Client:
        def call(self, action: str, **p: Any) -> dict[str, Any]:
            if action == "mixer.allTracks":
                return {
                    "tracks": [
                        {"index": 0, "name": "Master", "sends": None},
                        {"index": 1, "name": "Kick", "sends": [0]},
                        {"index": 2, "name": "808 Bass", "sends": [0]},
                    ]
                }
            if action == "channels.all":
                return {"channels": []}
            if action == "mixer.trackInfo":
                t = int(p["track"])
                return {"index": t, "volume_db": vol_state.get(t, 0.0), "pan": 0.0, "stereo_separation": 0.0}
            if action == "mixer.getEQ":
                t = int(p["track"])
                bands = []
                for b in (0, 1, 2):
                    cfg = eq_state.get((t, b), {"gain_db": 0.0, "freq_hz": 80.0, "bandwidth": 0.5})
                    bands.append({"band": b, **cfg})
                return {"track": t, "bands": bands}
            if action == "mixer.setEQBand":
                t, b = int(p["track"]), int(p["band"])
                eq_state[(t, b)] = {
                    "gain_db": float(p.get("gain_db", 0.0)),
                    "freq_hz": float(p.get("freq_hz", 80.0)),
                    "bandwidth": float(p.get("bandwidth", 0.5)),
                }
                return {"ok": True}
            if action == "mixer.setVolumeDb":
                t, db = int(p["track"]), float(p["db"])
                vol_state[t] = db
                return {"ok": True, "track": t, "expected_db": db, "volume_db": db, "clamped": False}
            return {"ok": True}

    def _real_masking(track_a: int, track_b: int, **_kw: Any):
        assert (track_a, track_b) == (1, 2)
        bass_eq = eq_state.get((2, 0), {"gain_db": 0.0, "freq_hz": 85.0, "bandwidth": 0.65})
        gain_lin = 10.0 ** ((bass_eq["gain_db"] + vol_state[2]) / 20.0)
        kick_wav = _synth_tones_wav(tmp_path / "kick.wav", [(85.0, 0.35), (42.0, 0.03)])
        bass_wav = _synth_tones_wav(tmp_path / "bass.wav", [(85.0, 0.42 * gain_lin), (42.0, 0.02 * gain_lin)])
        rep = live_audio.analyze_masking(kick_wav, bass_wav, label_a="Kick", label_b="808 Bass")
        rep["silent_a"] = False
        rep["silent_b"] = False
        assert "Low Bass" in rep["bands"] and "low_bass" not in rep["bands"]
        return rep, None

    monkeypatch.setattr(mixer_tools, "get_client", lambda: _Client())
    monkeypatch.setattr(mixer_tools, "_audio_deps_error", lambda: None)
    monkeypatch.setattr(mixer_tools, "_load_live_memory_roles", lambda _c: None)
    monkeypatch.setattr(mixer_tools, "_compare_masking_impl", _real_masking)
    monkeypatch.setattr(
        mixer_tools,
        "_capture_live_section",
        lambda *_a, **_kw: ({"ok": True, "path": "stub.wav", "temporary": False}, {}, False),
    )
    monkeypatch.setattr(
        loudness_mod,
        "report",
        lambda *_a, **_kw: {"integrated_lufs": -14.0, "true_peak_dbtp": -1.5, "low_end_correlation": 0.92, "bands": {}},
    )
    monkeypatch.setattr(mixer_tools.session_console, "record_meters", lambda *_a, **_kw: None)
    monkeypatch.setattr(mixer_tools.mix_session, "save", lambda name, **_kw: checkpoints.setdefault(name, True) or {"ok": True})
    monkeypatch.setattr(mixer_tools.mix_session, "restore", lambda name, **_kw: {"ok": True})

    converge = _mixer_tool("mixer_converge_mix")
    dry = converge(mode="kick_bass", dry_run=True)
    assert dry["ok"] is True
    assert dry["proposed_eq"], "Expected EQ cut on real Title Case Low Bass clash"
    assert dry["proposed_eq"][0]["freq_hz"] == pytest.approx(85.0, abs=0.5)

    live = converge(mode="kick_bass", max_iterations=4, dry_run=False)
    assert live["ok"] is True
    assert live["final_masking_db"] < live["baseline_masking_db"]
    assert any(abs(e["freq_hz"] - 85.0) <= 1.0 and e["track"] == 2 for e in live["applied_eq"])


def test_r2_c1_vocal_pocket_real_analyze_masking_carves_pocket_and_deesses(monkeypatch, tmp_path: Path):
    """Real Title Case 'Upper-Mid'/'Presence'/'Air' bands from `live_audio.analyze_masking()` must
    drive both instrumental pocket carving and vocal Band-2 de-essing on a sibilant vocal."""
    eq_state: dict[tuple[int, int], float] = {}
    vol_state: dict[int, float] = {0: 0.0, 3: 0.0, 4: 0.0}

    class _Client:
        def call(self, action: str, **p: Any) -> dict[str, Any]:
            if action == "mixer.allTracks":
                return {
                    "tracks": [
                        {"index": 0, "name": "Master", "sends": None},
                        {"index": 3, "name": "Lead Vocal", "sends": [0]},
                        {"index": 4, "name": "Bright Synth", "sends": [0]},
                    ]
                }
            if action == "channels.all":
                return {"channels": []}
            if action == "mixer.trackInfo":
                t = int(p["track"])
                return {"index": t, "volume_db": vol_state.get(t, 0.0), "pan": 0.0, "stereo_separation": 0.0}
            if action == "mixer.getEQ":
                t = int(p["track"])
                return {
                    "track": t,
                    "bands": [
                        {"band": b, "gain_db": eq_state.get((t, b), 0.0), "freq_hz": 2700.0 if b == 1 else 6800.0, "bandwidth": 0.45}
                        for b in (0, 1, 2)
                    ],
                }
            if action == "mixer.setEQBand":
                eq_state[(int(p["track"]), int(p["band"]))] = float(p.get("gain_db", 0.0))
                return {"ok": True}
            if action == "mixer.setVolumeDb":
                t, db = int(p["track"]), float(p["db"])
                vol_state[t] = db
                return {"ok": True, "track": t, "expected_db": db, "volume_db": db, "clamped": False}
            return {"ok": True}

    def _real_vocal_masking(track_a: int, track_b: int, **_kw: Any):
        assert (track_a, track_b) == (3, 4)
        vox_gain = 10.0 ** (vol_state[3] / 20.0)
        deess_lin = 10.0 ** (eq_state.get((3, 2), 0.0) / 20.0)
        inst_cut_lin = 10.0 ** (eq_state.get((4, 1), 0.0) / 20.0)
        # Sibilant vocal: 700 Hz Mid + 3200 Hz Presence + harsh 7500 Hz Air sibilance!
        vox_wav = _synth_tones_wav(
            tmp_path / "vox.wav",
            [(700.0, 0.14 * vox_gain), (3200.0, 0.14 * vox_gain), (7500.0, 0.24 * vox_gain * deess_lin)],
        )
        # Bright synth masking vocal at 3200 Hz Presence!
        inst_wav = _synth_tones_wav(
            tmp_path / "inst.wav",
            [(700.0, 0.10), (3200.0, 0.28 * inst_cut_lin)],
        )
        rep = live_audio.analyze_masking(vox_wav, inst_wav, label_a="Lead Vocal", label_b="Bright Synth")
        rep["silent_a"] = False
        rep["silent_b"] = False
        assert "Presence" in rep["bands"] and "Air" in rep["bands"]
        return rep, None

    monkeypatch.setattr(mixer_tools, "get_client", lambda: _Client())
    monkeypatch.setattr(mixer_tools, "_audio_deps_error", lambda: None)
    monkeypatch.setattr(mixer_tools, "_load_live_memory_roles", lambda _c: None)
    monkeypatch.setattr(mixer_tools, "_compare_masking_impl", _real_vocal_masking)
    monkeypatch.setattr(
        mixer_tools,
        "_capture_live_section",
        lambda *_a, **_kw: ({"ok": True, "path": "stub.wav", "temporary": False}, {}, False),
    )
    monkeypatch.setattr(
        loudness_mod,
        "report",
        lambda *_a, **_kw: {"integrated_lufs": -14.0, "true_peak_dbtp": -1.5, "bands": {}},
    )
    monkeypatch.setattr(mixer_tools.session_console, "record_meters", lambda *_a, **_kw: None)
    monkeypatch.setattr(mixer_tools.mix_session, "save", lambda *_a, **_kw: {"ok": True})
    monkeypatch.setattr(mixer_tools.mix_session, "restore", lambda *_a, **_kw: {"ok": True})

    converge = _mixer_tool("mixer_converge_mix")
    res = converge(mode="vocal_pocket", max_iterations=4, dry_run=False)
    assert res["ok"] is True
    assert res["baseline_sibilance_ratio"] > 0.28, "Real Title Case 'Air' sibilance was not detected!"
    assert res["final_sibilance_ratio"] < res["baseline_sibilance_ratio"]
    assert res["final_intelligibility_db"] > res["baseline_intelligibility_db"]
    # Both vocal de-essing (track 3, band 2) AND instrumental pocket cut (track 4, band 1) applied!
    assert any(e["track"] == 3 and e["band"] == 2 and e["after_db"] < 0.0 for e in res["applied_eq"])
    assert any(e["track"] == 4 and e["band"] == 1 and e["after_db"] < 0.0 for e in res["applied_eq"])


# ---------------------------------------------------------------------------
# R2-C2: Full mode signals (stereo L/R balance, vocal pocket/sibilance,
# real kick_bass_clash_hz, per-track bands) & limiter_ceiling_db handling
# ---------------------------------------------------------------------------


def test_r2_c2_full_mode_measures_lr_balance_vocal_signals_and_real_clash_hz(monkeypatch, tmp_path: Path):
    captured_meas: list[dict[str, Any]] = []
    pan_state: dict[int, float] = {1: 0.0, 2: 0.0, 3: 0.0, 4: -0.85}

    class _Client:
        def call(self, action: str, **p: Any) -> dict[str, Any]:
            if action == "mixer.allTracks":
                return {
                    "tracks": [
                        {"index": 0, "name": "Master", "sends": None},
                        {"index": 1, "name": "Kick", "sends": [0]},
                        {"index": 2, "name": "808 Bass", "sends": [0]},
                        {"index": 3, "name": "Lead Vocal", "sends": [0]},
                        {"index": 4, "name": "Synth Lead", "sends": [0]},
                    ]
                }
            if action == "channels.all":
                return {"channels": []}
            if action == "mixer.trackInfo":
                t = int(p["track"])
                return {"index": t, "volume_db": 0.0, "pan": pan_state.get(t, 0.0), "stereo_separation": 0.0}
            if action == "mixer.getEQ":
                return {"track": int(p["track"]), "bands": [{"band": b, "gain_db": 0.0, "freq_hz": 80.0, "bandwidth": 0.5} for b in (0, 1, 2)]}
            if action == "mixer.fxSlots":
                return {"slots": []}
            return {"ok": True}

    # Left-heavy stereo Master WAV (+6 dB on L vs R).
    master_wav = _synth_tones_wav(
        tmp_path / "lopsided_master.wav",
        [(90.0, 0.25), (1000.0, 0.20)],
        left_gain=1.0,
        right_gain=0.5,
    )

    def _real_mask(track_a: int, track_b: int, **_kw: Any):
        if (track_a, track_b) == (1, 2):
            return {
                "ok": True,
                "silent_a": False,
                "silent_b": False,
                "overall_overlap": 0.72,
                "rms_a_dbfs": -14.0,
                "rms_b_dbfs": -13.5,
                "bands": {
                    "Sub": {"center_hz": 40, "a_dbfs": -32.0, "b_dbfs": -30.0},
                    "Low Bass": {"center_hz": 85, "a_dbfs": -15.0, "b_dbfs": -13.5},
                    "Upper Bass": {"center_hz": 180, "a_dbfs": -26.0, "b_dbfs": -28.0},
                    "Low-Mid": {"center_hz": 350, "a_dbfs": -24.0, "b_dbfs": -22.0},
                    "Presence": {"center_hz": 3800, "a_dbfs": -34.0, "b_dbfs": -40.0},
                },
            }, None
        # Vocal (3) vs Synth Lead (4) in Title Case
        return {
            "ok": True,
            "silent_a": False,
            "silent_b": False,
            "overall_overlap": 0.65,
            "rms_a_dbfs": -17.0,
            "rms_b_dbfs": -14.0,
            "bands": {
                "Low-Mid": {"center_hz": 350, "a_dbfs": -26.0, "b_dbfs": -20.0},
                "Mid": {"center_hz": 700, "a_dbfs": -20.0, "b_dbfs": -22.0},
                "Upper-Mid": {"center_hz": 1600, "a_dbfs": -21.0, "b_dbfs": -17.0},
                "Presence": {"center_hz": 3800, "a_dbfs": -22.0, "b_dbfs": -16.0},
                "Air": {"center_hz": 10000, "a_dbfs": -16.0, "b_dbfs": -28.0},
            },
        }, None

    orig_conv = closed_loop_mix.converge_multitrack_mix

    def _spy_conv(**kw: Any) -> dict[str, Any]:
        orig_measure = kw["measure_fn"]

        def _wrapped_measure():
            m = orig_measure()
            captured_meas.append(m)
            return m

        kw["measure_fn"] = _wrapped_measure
        return orig_conv(**kw)

    monkeypatch.setattr(mixer_tools, "get_client", lambda: _Client())
    monkeypatch.setattr(mixer_tools, "_audio_deps_error", lambda: None)
    monkeypatch.setattr(mixer_tools, "_load_live_memory_roles", lambda _c: None)
    monkeypatch.setattr(mixer_tools, "_compare_masking_impl", _real_mask)
    monkeypatch.setattr(
        mixer_tools,
        "_capture_live_section",
        lambda *_a, **_kw: ({"ok": True, "path": str(master_wav), "temporary": False}, {}, False),
    )
    monkeypatch.setattr(mixer_tools.session_console, "record_meters", lambda *_a, **_kw: None)
    monkeypatch.setattr(mixer_tools.closed_loop_mix, "converge_multitrack_mix", _spy_conv)

    converge = _mixer_tool("mixer_converge_mix")
    dry = converge(mode="full", dry_run=True)
    assert dry["ok"] is True
    assert captured_meas, "Expected _measure_full to run"
    m = captured_meas[0]

    # 1. Real stereo L/R balance extracted from Master WAV (~+6 dB left-heavy).
    assert m["stereo_imbalance_db"] == pytest.approx(6.02, abs=0.4)
    assert m["stereo_lr_bias_db"] == pytest.approx(6.02, abs=0.4)
    # 2. Real peak clash frequency from 'Low Bass' (85 Hz, NOT hardcoded 78.0 Hz).
    assert m["kick_bass_clash_hz"] == 85.0
    assert m["kick_bass_masking_db"] > 8.0
    # 3. Vocal pocket & sibilance signals populated in full mode!
    assert m["has_vocal"] is True
    assert m["vocal_intelligibility_db"] < 0.0
    assert m["sibilance_ratio"] > 0.28
    # 4. Per-track bands and lufs populated!
    assert "presence" in m["tracks"][4]["bands"]
    assert "low_mid" in m["tracks"][4]["bands"]
    assert "lufs" in m["tracks"][3]

    # Planned actions in full mode must include pan re-centering, 85 Hz bass cut, vocal pocket cut, AND vocal de-ess!
    proposed = dry["proposed_actions"]
    assert any(a["kind"] == "pan" and a["track"] == 4 for a in proposed)
    assert any(a["kind"] == "eq_band" and a["track"] == 2 and a["band"] == 0 and a["freq_hz"] == 85.0 for a in proposed)
    assert any(a["kind"] == "eq_band" and a["track"] == 4 and a["band"] == 1 for a in proposed)
    assert any(a["kind"] == "eq_band" and a["track"] == 3 and a["band"] == 2 for a in proposed)


def test_r2_c2_full_mode_limiter_ceiling_edits_real_master_limiter_and_rolls_back(monkeypatch):
    """When a Master limiter plugin (Fruity Limiter) is loaded on Track 0, `limiter_ceiling_db`
    must edit its semantic 'ceiling' control via `plugins.setParamValue` and restore it on rollback."""
    vol_state: dict[int, float] = {0: 0.0, 1: 0.0}
    limiter_state = {"value": 0.85, "display": "+0.5 dB", "ceiling_db": 0.5}
    set_param_value_calls: list[dict[str, Any]] = []
    set_param_calls: list[dict[str, Any]] = []
    checkpoints: dict[str, float] = {}

    class _Client:
        def call(self, action: str, **p: Any) -> dict[str, Any]:
            if action == "mixer.allTracks":
                return {"tracks": [{"index": 0, "name": "Master"}, {"index": 1, "name": "Kick", "sends": [0]}]}
            if action == "channels.all":
                return {"channels": []}
            if action == "mixer.trackInfo":
                t = int(p["track"])
                return {"index": t, "volume_db": vol_state.get(t, 0.0), "pan": 0.0, "stereo_separation": 0.0}
            if action == "mixer.getEQ":
                return {"track": int(p["track"]), "bands": []}
            if action == "mixer.setVolumeDb":
                t, db = int(p["track"]), float(p["db"])
                vol_state[t] = db
                return {"ok": True, "track": t, "expected_db": db, "volume_db": db, "clamped": False}
            if action == "mixer.fxSlots":
                return {
                    "slots": [
                        {"slot": 0, "valid": True, "name": "Fruity Parametric EQ 2", "enabled": True},
                        {"slot": 1, "valid": True, "name": "Fruity Limiter", "enabled": True},
                    ]
                }
            if action == "plugins.params":
                if int(p["slot"]) == 1:
                    return {
                        "total": 2,
                        "params": [
                            {"idx": 0, "name": "Gain", "value": 0.5, "display": "0.0 dB"},
                            {"idx": 4, "name": "Limiter ceiling", "value": limiter_state["value"], "display": limiter_state["display"]},
                        ],
                    }
                return {"total": 1, "params": [{"idx": 0, "name": "Band 1 level", "value": 0.5, "display": "0.0 dB"}]}
            if action == "plugins.setParamValue":
                set_param_value_calls.append(dict(p))
                target_str = str(p["target"])
                target_db = float(target_str.replace("dB", "").strip())
                limiter_state["ceiling_db"] = target_db
                limiter_state["display"] = f"{target_db:.1f} dB"
                limiter_state["value"] = 0.62
                return {"ok": True, "verified": True, "value": 0.62, "value_string": limiter_state["display"]}
            if action == "plugins.setParam":
                set_param_calls.append(dict(p))
                limiter_state["value"] = float(p["value"])
                return {"ok": True}
            return {"ok": True}

    monkeypatch.setattr(mixer_tools, "get_client", lambda: _Client())
    monkeypatch.setattr(mixer_tools, "_audio_deps_error", lambda: None)
    monkeypatch.setattr(mixer_tools, "_load_live_memory_roles", lambda _c: None)
    monkeypatch.setattr(
        mixer_tools,
        "_capture_live_section",
        lambda *_a, **_kw: ({"ok": True, "path": "stub.wav", "temporary": False}, {}, False),
    )
    monkeypatch.setattr(
        loudness_mod,
        "report",
        lambda *_a, **_kw: {
            "integrated_lufs": -11.5 + vol_state[0],
            "true_peak_dbtp": min(limiter_state["ceiling_db"], 1.4 + vol_state[0]),
            "low_end_correlation": 0.92,
            "correlation": 0.85,
            "width_side_mid": 0.45,
            "bands": {"Low-Mid": {"relative_db": -12.0}, "High-Mid": {"relative_db": -14.0}},
        },
    )
    monkeypatch.setattr(mixer_tools.session_console, "record_meters", lambda *_a, **_kw: None)
    monkeypatch.setattr(mixer_tools.mix_session, "save", lambda name, **_kw: checkpoints.update({name: vol_state[0]}) or {"ok": True})
    monkeypatch.setattr(mixer_tools.mix_session, "restore", lambda name, **_kw: vol_state.update({0: checkpoints[name]}) or {"ok": True})

    converge = _mixer_tool("mixer_converge_mix")
    res = converge(mode="full", ceiling_dbtp=-1.0, max_iterations=2, dry_run=False)
    assert res["ok"] is True
    assert set_param_value_calls, "Expected plugins.setParamValue to adjust Fruity Limiter ceiling"
    assert set_param_value_calls[0]["slot"] == 1
    assert set_param_value_calls[0]["param"] == 4
    assert set_param_value_calls[0]["target"] == "-1.00 dB"
    assert limiter_state["ceiling_db"] == pytest.approx(-1.0)
    assert "limiter_ceiling_fallback" not in res

    # Also verify rollback restores original Master limiter ceiling parameter via plugins.setParam!
    limiter_state.update({"value": 0.85, "display": "+0.5 dB", "ceiling_db": 0.5})
    vol_state[0] = 0.0
    set_param_calls.clear()
    orig_conv = closed_loop_mix.converge_multitrack_mix

    def _edit_then_fail(**kw: Any) -> dict[str, Any]:
        kw["measure_fn"]()
        kw["apply_fn"]([{"kind": "limiter_ceiling_db", "track": 0, "before_db": 0.5, "after_db": -1.0}])
        assert limiter_state["value"] == pytest.approx(0.62)
        kw["restore_fn"](None)
        return {
            "ok": True,
            "dry_run": False,
            "converged": False,
            "baseline_score": 80.0,
            "final_score": 80.0,
            "score_gain": 0.0,
            "rolled_back_to_best": True,
        }

    monkeypatch.setattr(mixer_tools.closed_loop_mix, "converge_multitrack_mix", _edit_then_fail)
    try:
        rb_res = converge(mode="full", ceiling_dbtp=-1.0, dry_run=False)
        assert rb_res["rolled_back_to_best"] is True
        assert set_param_calls and set_param_calls[-1]["slot"] == 1 and set_param_calls[-1]["param"] == 4
        assert limiter_state["value"] == pytest.approx(0.85)
    finally:
        monkeypatch.setattr(mixer_tools.closed_loop_mix, "converge_multitrack_mix", orig_conv)


def test_r2_c2_full_mode_limiter_ceiling_without_limiter_plugin_fallback_and_floor_error(monkeypatch):
    """Without a Master limiter plugin, `_apply_full` never silently no-ops `limiter_ceiling_db`:
    it either trims Master fader with explicit warning/fallback metadata or returns ok=False when floored."""
    vol_state: dict[int, float] = {0: 0.0, 1: 0.0}
    checkpoints: dict[str, float] = {}

    class _NoLimiterClient:
        def call(self, action: str, **p: Any) -> dict[str, Any]:
            if action == "mixer.allTracks":
                return {"tracks": [{"index": 0, "name": "Master"}, {"index": 1, "name": "Kick", "sends": [0]}]}
            if action == "channels.all":
                return {"channels": []}
            if action == "mixer.trackInfo":
                t = int(p["track"])
                return {"index": t, "volume_db": vol_state.get(t, 0.0), "pan": 0.0, "stereo_separation": 0.0}
            if action == "mixer.getEQ":
                return {"track": int(p["track"]), "bands": []}
            if action == "mixer.fxSlots":
                return {"slots": []}
            if action == "plugins.listMixerTrack":
                return {"slots": []}
            if action == "mixer.setVolumeDb":
                t, db = int(p["track"]), float(p["db"])
                vol_state[t] = db
                return {"ok": True, "track": t, "expected_db": db, "volume_db": db, "clamped": False}
            return {"ok": True}

    monkeypatch.setattr(mixer_tools, "get_client", lambda: _NoLimiterClient())
    monkeypatch.setattr(mixer_tools, "_audio_deps_error", lambda: None)
    monkeypatch.setattr(mixer_tools, "_load_live_memory_roles", lambda _c: None)
    monkeypatch.setattr(
        mixer_tools,
        "_capture_live_section",
        lambda *_a, **_kw: ({"ok": True, "path": "stub.wav", "temporary": False}, {}, False),
    )
    monkeypatch.setattr(
        loudness_mod,
        "report",
        lambda *_a, **_kw: {
            "integrated_lufs": -11.0 + vol_state[0],
            "true_peak_dbtp": 1.2 + vol_state[0],
            "low_end_correlation": 0.92,
            "correlation": 0.85,
            "width_side_mid": 0.45,
            "bands": {"Low-Mid": {"relative_db": -12.0}, "High-Mid": {"relative_db": -14.0}},
        },
    )
    monkeypatch.setattr(mixer_tools.session_console, "record_meters", lambda *_a, **_kw: None)
    monkeypatch.setattr(mixer_tools.mix_session, "save", lambda name, **_kw: checkpoints.update({name: vol_state[0]}) or {"ok": True})
    monkeypatch.setattr(mixer_tools.mix_session, "restore", lambda name, **_kw: vol_state.update({0: checkpoints[name]}) or {"ok": True})

    converge = _mixer_tool("mixer_converge_mix")
    # Case A: Master clipping with no limiter -> Master fader trims AND explicit fallback metadata/warning surfaced.
    res = converge(mode="full", ceiling_dbtp=-1.0, max_iterations=2, dry_run=False)
    assert res["ok"] is True
    assert vol_state[0] < -1.5
    assert res.get("limiter_ceiling_fallback") == "master_volume_db"
    assert res.get("warnings") and any("No Master limiter plugin" in w for w in res["warnings"])

    # Case B: Direct standalone limiter_ceiling_db when Master is already floored at -20 dB returns ok=False!
    vol_state[0] = -20.0
    orig_conv = closed_loop_mix.converge_multitrack_mix

    def _run_standalone_limiter_action(**kw: Any) -> dict[str, Any]:
        kw["measure_fn"]()
        apply_res = kw["apply_fn"]([{"kind": "limiter_ceiling_db", "track": 0, "before_db": 0.0, "after_db": -1.0}])
        return {
            "ok": bool(apply_res.get("ok")),
            "error": apply_res.get("error"),
            "baseline_score": 60.0,
            "final_score": 60.0,
            "score_gain": 0.0,
            "rolled_back_to_best": False,
        }

    monkeypatch.setattr(mixer_tools.closed_loop_mix, "converge_multitrack_mix", _run_standalone_limiter_action)
    try:
        res_floored = converge(mode="full", ceiling_dbtp=-1.0, dry_run=False)
        assert res_floored["ok"] is False
        assert "No Master limiter plugin" in str(res_floored.get("error", ""))
    finally:
        monkeypatch.setattr(mixer_tools.closed_loop_mix, "converge_multitrack_mix", orig_conv)


# ---------------------------------------------------------------------------
# R2-H3: sound_design.audition_channel_sound() computes stereo_width before unlink
# ---------------------------------------------------------------------------


def test_r2_h3_audition_channel_sound_computes_stereo_width_before_unlink(monkeypatch, tmp_path: Path):
    wide_wav = _synth_tones_wav(
        tmp_path / "temp_wide.wav",
        [(440.0, 0.45), (880.0, 0.25)],
        phase_offset_r=math.pi * 0.72,  # strong Side energy -> wide stereo image
    )
    mono_wav = _synth_tones_wav(
        tmp_path / "temp_mono.wav",
        [(440.0, 0.45)],
        phase_offset_r=0.0,
    )

    class _StubClient:
        def call(self, _action: str, **_p: Any) -> dict[str, Any]:
            return {"ok": True}

    # Wide temporary capture: stereo_width computed BEFORE unlink!
    monkeypatch.setattr(
        live_audio,
        "capture_live",
        lambda *_a, **_kw: {"ok": True, "path": str(wide_wav), "temporary": True, "silent_capture": False},
    )
    aud_wide = sound_design.audition_channel_sound(_StubClient(), channel=0, note=60)
    assert aud_wide["ok"] is True
    assert "stereo_width" in aud_wide
    assert aud_wide["stereo_width"] > 0.5
    assert not wide_wav.exists(), "Temporary audition WAV should be unlinked after measuring stereo_width"

    # Mono temporary capture: stereo_width == 0.0 and temp file unlinked.
    monkeypatch.setattr(
        live_audio,
        "capture_live",
        lambda *_a, **_kw: {"ok": True, "path": str(mono_wav), "temporary": True, "silent_capture": False},
    )
    aud_mono = sound_design.audition_channel_sound(_StubClient(), channel=0, note=60)
    assert aud_mono["ok"] is True
    assert aud_mono["stereo_width"] == pytest.approx(0.0, abs=1e-4)
    assert not mono_wav.exists()


def test_r2_h3_plugin_design_to_target_wider_optimizes_real_stereo_width(monkeypatch, tmp_path: Path):
    """End-to-end through REAL `sound_design.audition_channel_sound` + temp WAV rendering:
    `plugin_design_to_target(channel=0, intent='wider', dry_run=False)` sees real stereo_width and widens it."""
    synth = closed_loop_sound.SimulatedSynthEngine(
        initial_params={
            "filter_cutoff": 0.50,
            "amp_attack": 0.12,
            "amp_sustain": 0.65,
            "sub_level": 0.25,
            "drive": 0.15,
            "stereo_width": 0.10,
        }
    )
    counter = [0]

    class _StubClient:
        def call(self, action: str, **_p: Any) -> dict[str, Any]:
            if action == "plugins.name":
                return {"ok": True, "name": "SimulatedSynth"}
            if action == "plugins.paramCount":
                return {"ok": True, "count": len(synth.controls_map())}
            if action == "plugins.params":
                return {"ok": True, "total": 0, "params": []}
            return {"ok": True}

    def _capture_from_synth(*_a: Any, **_kw: Any) -> dict[str, Any]:
        counter[0] += 1
        wav = tmp_path / f"aud_{counter[0]}.wav"
        synth.render_wav(wav)
        return {"ok": True, "path": str(wav), "temporary": True, "silent_capture": False}

    monkeypatch.setattr(plugin_tools, "get_client", lambda: _StubClient())
    monkeypatch.setattr(live_audio, "capture_live", _capture_from_synth)
    monkeypatch.setattr(
        sound_design,
        "map_plugin_controls",
        lambda _c, **_kw: {"ok": True, "plugin": "SimulatedSynth", "controls": synth.controls_map()},
    )
    monkeypatch.setattr(
        sound_design,
        "apply_param_changes",
        lambda _c, *, changes, **_kw: (synth.apply(changes), [{"ok": True, **c} for c in changes])[1],
    )
    monkeypatch.setattr(
        sound_design,
        "save_patch_snapshot",
        lambda _c, name, **_kw: {"ok": True, "name": name},
    )

    design_tool = _plugin_tool("plugin_design_to_target")
    res = design_tool(channel=0, intent="wider", max_iterations=5, dry_run=False)
    assert res["ok"] is True
    assert "stereo_width" in res["baseline_features"]
    assert "stereo_width" in res["final_features"]
    assert res["final_features"]["stereo_width"] > res["baseline_features"]["stereo_width"] + 0.15
    assert res["final_params"]["stereo_width"] > 0.25


# ---------------------------------------------------------------------------
# R2-H4: _build_closed_loop_controls groups & full backup_snapshot restore
# ---------------------------------------------------------------------------


def test_r2_h4_build_closed_loop_controls_groups_and_lock_groups(monkeypatch):
    """Controls enriched from `plugin_semantics` (where 'group' is omitted) must receive canonical
    groups (NEVER 'other') so `lock_groups=['filter']`, `['amp_env']`, `['spatial']`, `['level']` work."""
    # Parameter names chosen so `plugin_semantics` Serum profile maps them (while sound_design misses them!).
    raw_params = [
        {"idx": 10, "name": "Fil Cutoff", "value": 0.30, "display": "600 Hz"},
        {"idx": 11, "name": "Env 1 Atk", "value": 0.40, "display": "80 ms"},
        {"idx": 12, "name": "Master Vol", "value": 0.70, "display": "-3.0 dB"},
        {"idx": 13, "name": "Rev Width", "value": 0.20, "display": "20%"},
        {"idx": 14, "name": "Sub Level", "value": 0.30, "display": "30%"},
    ]

    class _SerumClient:
        def call(self, action: str, **p: Any) -> dict[str, Any]:
            if action == "plugins.name":
                return {"ok": True, "name": "Serum"}
            if action == "plugins.paramCount":
                return {"ok": True, "count": len(raw_params)}
            if action == "plugins.params":
                off = int(p.get("offset", 0))
                lim = int(p.get("limit", 128))
                return {"ok": True, "total": len(raw_params), "params": raw_params[off : off + lim]}
            return {"ok": True}

    # Simulate sound_design returning zero controls so ALL controls come purely from plugin_semantics!
    monkeypatch.setattr(
        sound_design,
        "map_plugin_controls",
        lambda _c, **_kw: {"ok": True, "plugin": "Serum", "controls": {}},
    )
    monkeypatch.setattr(plugin_tools, "get_client", lambda: _SerumClient())

    plugin_name, controls = plugin_tools._build_closed_loop_controls(
        _SerumClient(), location="channel", index=0, slot=-1,
    )
    assert plugin_name == "Serum"
    assert controls["cutoff"]["group"] == "filter"
    assert controls["env_attack"]["group"] == "amp_env"
    assert controls["output_gain"]["group"] == "level"
    assert controls["stereo_width"]["group"] == "fx"
    assert controls["sub_level"]["group"] == "osc"
    assert all(c.get("group") != "other" for c in controls.values())

    # Verify lock_groups=['filter', 'amp_env'] locks cutoff & env_attack during plugin_design_to_target!
    monkeypatch.setattr(
        sound_design,
        "audition_channel_sound",
        lambda _c, **_kw: {
            "ok": True,
            "silent": False,
            "centroid_hz": 500.0,
            "attack_ms": 90.0,
            "sub_ratio": 0.35,
            "high_ratio": 0.12,
            "crest_db": 7.0,
            "stereo_width": 0.20,
        },
    )
    design_tool = _plugin_tool("plugin_design_to_target")
    dry = design_tool(channel=0, intent="plucky_lead", lock_groups=["filter", "amp_env"], dry_run=True)
    assert dry["ok"] is True
    proposed_keys = {c["control"] for c in dry.get("proposed_changes") or []}
    assert "cutoff" not in proposed_keys
    assert "env_attack" not in proposed_keys

    # Also verify raw plugin_semantics group name 'spatial' locks stereo_width!
    dry_sp = design_tool(channel=0, intent="wider", lock_groups=["spatial"], dry_run=True)
    assert dry_sp["ok"] is True
    proposed_sp = {c["control"] for c in dry_sp.get("proposed_changes") or []}
    assert "stereo_width" not in proposed_sp


def test_r2_h4_backup_snapshot_persists_and_restores_plugin_semantics_only_controls(monkeypatch, tmp_path: Path):
    """`plugin_design_to_target` must include `plugin_semantics`-only control param indices in its
    saved `backup_snapshot` so `plugin_patch_morph(action='restore')` reverts them cleanly."""
    monkeypatch.setenv("FLMCP_PATCH_STORE_DIR", str(tmp_path / "patches"))
    monkeypatch.setenv("FLMCP_PLUGIN_MAP_CACHE", str(tmp_path / "maps.json"))

    # Use parameter labels that `plugin_semantics` Serum profile recognizes ("Fil Cutoff", "Env 1 Atk")
    # AND keep `plugins.paramCount` small (or even missing/0!) to prove `extra_params` + `mapped_only=False` work.
    param_store: dict[int, dict[str, Any]] = {
        10: {"idx": 10, "name": "Fil Cutoff", "value": 0.22, "value_string": "400 Hz"},
        11: {"idx": 11, "name": "Env 1 Atk", "value": 0.45, "value_string": "95 ms"},
        12: {"idx": 12, "name": "Sub Level", "value": 0.50, "value_string": "50%"},
    }

    class _Client:
        def call(self, action: str, **p: Any) -> dict[str, Any]:
            if action == "plugins.name":
                return {"ok": True, "name": "Serum"}
            if action == "plugins.paramCount":
                return {"ok": True, "count": len(param_store)}
            if action == "plugins.params":
                off = int(p.get("offset", 0))
                lim = int(p.get("limit", 128))
                items = list(param_store.values())[off : off + lim]
                return {"ok": True, "total": len(param_store), "params": items}
            if action == "plugins.getParam":
                row = param_store[int(p["param"])]
                return {"value": row["value"], "value_string": row["value_string"]}
            return {"ok": True}

        def call_batch(self, actions: list[tuple[str, dict[str, Any]]]) -> list[dict[str, Any]]:
            out = []
            for act, p in actions:
                if act == "plugins.setParam":
                    param_store[int(p["param"])]["value"] = float(p["value"])
                    out.append({"ok": True, "result": {}})
                elif act == "plugins.name":
                    out.append({"ok": True, "result": self.call(act, **p)})
                elif act == "plugins.params":
                    # The semantic scan above has controls the ordinary patch
                    # inventory lacks. Saving them must still use extra_params.
                    out.append({"ok": True, "result": {"params": [], "total": 0}})
                elif act == "plugins.getParam":
                    row = param_store[int(p["param"])]
                    out.append({"ok": True, "result": {"value": row["value"], "value_string": row["value_string"]}})
                else:
                    out.append({"ok": True, "result": {}})
            return out

    client = _Client()
    monkeypatch.setattr(plugin_tools, "get_client", lambda: client)

    def _audition(_c: Any, **_kw: Any) -> dict[str, Any]:
        c = param_store[10]["value"]
        a = param_store[11]["value"]
        s = param_store[12]["value"]
        return {
            "ok": True,
            "silent": False,
            "centroid_hz": 300.0 + 4500.0 * c,
            "attack_ms": 2.0 + 220.0 * a,
            "sub_ratio": 0.1 + 0.7 * s * (1.0 - 0.3 * c),
            "high_ratio": 0.05 + 0.6 * c,
            "crest_db": 12.0 - 5.0 * a,
            "stereo_width": 0.40,
        }

    monkeypatch.setattr(sound_design, "audition_channel_sound", _audition)

    design_tool = _plugin_tool("plugin_design_to_target")
    morph_tool = _plugin_tool("plugin_patch_morph")

    res = design_tool(channel=0, intent="bright_lead", max_iterations=4, dry_run=False)
    assert res["ok"] is True
    snap_name = res["backup_snapshot"]
    assert not snap_name.startswith("in-memory-")

    # Confirm param 10 ("Fil Cutoff", plugin_semantics-only!) actually moved during optimization!
    assert param_store[10]["value"] > 0.35

    # Confirm snapshot file explicitly saved param 10 & 11 at their exact baseline values!
    snap_data = sound_design.load_patch_snapshot(snap_name)
    assert snap_data["params"]["10"] == pytest.approx(0.22, abs=1e-4)
    assert snap_data["params"]["11"] == pytest.approx(0.45, abs=1e-4)

    # Restore via plugin_patch_morph and verify param 10 & 11 return to exact baseline!
    rest = morph_tool(action="restore", name=snap_name, index=0, dry_run=False)
    assert rest["ok"] is True
    assert param_store[10]["value"] == pytest.approx(0.22, abs=1e-4)
    assert param_store[11]["value"] == pytest.approx(0.45, abs=1e-4)


# ---------------------------------------------------------------------------
# R2-H5: Mixer FX audition solos insert track (topology-aware) & rewinds playhead
# ---------------------------------------------------------------------------


def test_r2_h5_mixer_fx_design_solos_insert_rewinds_playhead_and_restores(monkeypatch, tmp_path: Path):
    events: list[tuple[str, dict[str, Any]]] = []
    playhead_ticks = [1536]
    is_playing = [False]
    tracks_state: dict[int, dict[str, Any]] = {
        0: {"index": 0, "name": "Master", "is_muted": False, "is_solo": False, "sends": None},
        1: {"index": 1, "name": "Kick", "is_muted": False, "is_solo": False, "sends": [0]},
        2: {"index": 2, "name": "Synth FX", "is_muted": False, "is_solo": False, "sends": [0]},
        3: {"index": 3, "name": "Muted Pad", "is_muted": True, "is_solo": False, "sends": [0]},
    }
    fx_cutoff = [0.25]
    captured_playheads: list[int] = []
    captured_solo_states: list[bool] = []

    class _FXClient:
        def call(self, action: str, **p: Any) -> dict[str, Any]:
            events.append((action, dict(p)))
            if action == "plugins.name":
                return {"ok": True, "name": "Fruity Love Philter"}
            if action == "plugins.paramCount":
                return {"ok": True, "count": 1}
            if action == "plugins.params":
                return {"ok": True, "total": 1, "params": [{"idx": 0, "name": "Filter 1 Cutoff", "value": fx_cutoff[0], "display": "500 Hz"}]}
            if action == "plugins.getParam":
                return {"value": fx_cutoff[0], "value_string": "500 Hz"}
            if action == "transport.status":
                return {"is_playing": is_playing[0], "position_ticks": playhead_ticks[0], "position_bars": playhead_ticks[0] / 384.0}
            if action == "transport.setPosition":
                if p.get("unit") == "ticks":
                    playhead_ticks[0] = int(p["position"])
                return {"ok": True}
            if action == "transport.start":
                is_playing[0] = True
                return {"ok": True}
            if action == "transport.stop":
                is_playing[0] = False
                return {"ok": True}
            if action == "mixer.allTracks":
                return {"tracks": [dict(t) for t in tracks_state.values()]}
            if action == "mixer.solo":
                tracks_state[int(p["track"])]["is_solo"] = bool(p["solo"])
                return {"ok": True}
            if action == "mixer.mute":
                tracks_state[int(p["track"])]["is_muted"] = bool(p["muted"])
                return {"ok": True}
            return {"ok": True}

        def call_batch(self, actions: list[tuple[str, dict[str, Any]]]) -> list[dict[str, Any]]:
            out = []
            for act, p in actions:
                if act == "plugins.setParam":
                    fx_cutoff[0] = float(p["value"])
                    out.append({"ok": True, "result": {}})
                else:
                    self.call(act, **p)
                    out.append({"ok": True, "result": {}})
            return out

    def _capture_live(*_a: Any, **_kw: Any) -> dict[str, Any]:
        # Record playhead & solo state AT THE MOMENT OF CAPTURE!
        captured_playheads.append(playhead_ticks[0])
        captured_solo_states.append(tracks_state[2]["is_solo"])
        # Advance playhead during playback!
        playhead_ticks[0] += 768
        freq = 350.0 + 4200.0 * fx_cutoff[0]
        wav = _synth_tones_wav(tmp_path / f"fx_{len(captured_playheads)}.wav", [(freq, 0.35)])
        return {"ok": True, "path": str(wav), "temporary": True, "silent_capture": False}

    monkeypatch.setattr(plugin_tools, "get_client", lambda: _FXClient())
    monkeypatch.setattr(live_audio, "capture_live", _capture_live)
    monkeypatch.setattr(plugin_tools.time, "sleep", lambda _s: None)
    monkeypatch.setattr(sound_design, "save_patch_snapshot", lambda _c, name, **_kw: {"ok": True, "name": name})

    design_tool = _plugin_tool("plugin_design_to_target")
    res = design_tool(track=2, slot=0, intent="brighter", max_iterations=3, dry_run=False)
    assert res["ok"] is True
    assert len(captured_playheads) >= 2
    # Every single iteration rewound to the exact same anchor tick (1536) and soloed Track 2!
    assert all(pos == 1536 for pos in captured_playheads)
    assert all(soloed is True for soloed in captured_solo_states)
    # After completion, playhead, playback, and mixer mute/solo states are completely restored!
    assert playhead_ticks[0] == 1536
    assert is_playing[0] is False
    assert tracks_state[2]["is_solo"] is False
    assert tracks_state[3]["is_muted"] is True
    assert tracks_state[1]["is_muted"] is False


def test_r2_h5_mixer_fx_topology_solo_and_master_never_soloed(monkeypatch, tmp_path: Path):
    """Downstream-bus insert uses topology-aware mute isolation and restores even on capture error;
    Master track (track=0) never calls mixer.solo(track=0, ...)."""
    tracks_state: dict[int, dict[str, Any]] = {
        0: {"index": 0, "name": "Master", "is_muted": False, "is_solo": False, "sends": None},
        2: {"index": 2, "name": "Snare", "is_muted": False, "is_solo": False, "sends": [10]},
        4: {"index": 4, "name": "Synth", "is_muted": False, "is_solo": False, "sends": [0]},
        10: {"index": 10, "name": "Drum Bus", "is_muted": False, "is_solo": False, "sends": [0]},
    }
    playhead = [960]
    solo_calls: list[dict[str, Any]] = []
    seen_during_capture: dict[int, bool] = {}

    class _BusClient:
        def call(self, action: str, **p: Any) -> dict[str, Any]:
            if action == "transport.status":
                return {"is_playing": False, "position_ticks": playhead[0]}
            if action == "transport.setPosition":
                playhead[0] = int(p["position"])
                return {"ok": True}
            if action == "mixer.allTracks":
                return {"tracks": [dict(t) for t in tracks_state.values()]}
            if action == "mixer.solo":
                solo_calls.append(dict(p))
                tracks_state[int(p["track"])]["is_solo"] = bool(p["solo"])
                return {"ok": True}
            if action == "mixer.mute":
                tracks_state[int(p["track"])]["is_muted"] = bool(p["muted"])
                return {"ok": True}
            return {"ok": True}

        def call_batch(self, actions: list[tuple[str, dict[str, Any]]]) -> list[dict[str, Any]]:
            for act, p in actions:
                self.call(act, **p)
            return [{"ok": True} for _ in actions]

    def _failing_capture(*_a: Any, **_kw: Any):
        seen_during_capture.update({idx: t["is_muted"] for idx, t in tracks_state.items()})
        playhead[0] += 384
        raise RuntimeError("simulated loopback failure")

    monkeypatch.setattr(live_audio, "capture_live", _failing_capture)
    monkeypatch.setattr(plugin_tools.time, "sleep", lambda _s: None)

    client = _BusClient()
    with pytest.raises(RuntimeError, match="simulated loopback failure"):
        plugin_tools._audition_mixer_fx_sound(client, seconds=0.5, backend="auto", device=None, track=2, anchor_ticks=960)

    # During capture: Track 2 AND its downstream Drum Bus (10) stayed unmuted; unrelated Track 4 was muted!
    assert seen_during_capture[2] is False
    assert seen_during_capture[10] is False
    assert seen_during_capture[4] is True
    # After failure: ALL mute states AND playhead cleanly restored!
    assert tracks_state[4]["is_muted"] is False
    assert tracks_state[2]["is_muted"] is False
    assert playhead[0] == 960

    # Master track (track=0): NEVER solos track 0, still rewinds/restores playhead!
    solo_calls.clear()
    wav_m = _synth_tones_wav(tmp_path / "master_fx.wav", [(1000.0, 0.3)])
    monkeypatch.setattr(
        live_audio,
        "capture_live",
        lambda *_a, **_kw: (
            playhead.__setitem__(0, playhead[0] + 384),
            {"ok": True, "path": str(wav_m), "temporary": True, "silent_capture": False},
        )[1],
    )
    out_m = plugin_tools._audition_mixer_fx_sound(client, seconds=0.5, backend="auto", device=None, track=0, anchor_ticks=960)
    assert out_m["ok"] is True
    assert solo_calls == []
    assert playhead[0] == 960


# ---------------------------------------------------------------------------
# R2-H6: True-Peak rollback truthfulness, Band-0 EQ freq/bw restore,
#        and multi-instrumental vocal measurement
# ---------------------------------------------------------------------------


def test_r2_h6_rejected_iteration_tp_spike_does_not_rollback_accepted_iteration(monkeypatch):
    """If Iter 1 is accepted (safe TP -1.5) and Iter 2 regresses with a TP spike (+1.2) and gets
    reverted by `converge_kick_bass_unmask`, post-convergence verification must see real TP (-1.5)
    and NOT falsely discard Iter 1!"""
    eq_state: dict[tuple[int, int], float] = {}
    restored: list[str] = []
    call_idx = [0]

    class _Client:
        def call(self, action: str, **p: Any) -> dict[str, Any]:
            if action == "mixer.allTracks":
                return {"tracks": [{"index": 0, "name": "Master"}, {"index": 1, "name": "Kick"}, {"index": 2, "name": "808 Bass"}]}
            if action == "channels.all":
                return {"channels": []}
            if action == "mixer.trackInfo":
                return {"index": int(p["track"]), "volume_db": 0.0, "pan": 0.0, "stereo_separation": 0.0}
            if action == "mixer.getEQ":
                t = int(p["track"])
                return {"track": t, "bands": [{"band": 0, "gain_db": eq_state.get((t, 0), 0.0), "freq_hz": 85.0, "bandwidth": 0.5}]}
            if action == "mixer.setEQBand":
                eq_state[(int(p["track"]), int(p["band"]))] = float(p["gain_db"])
                return {"ok": True}
            if action == "mixer.setVolumeDb":
                return {"ok": True, "track": int(p["track"]), "expected_db": float(p["db"]), "volume_db": float(p["db"]), "clamped": False}
            return {"ok": True}

    def _masking(_a: int, _b: int, **_kw: Any):
        call_idx[0] += 1
        # Call 1 (baseline): heavy clash (10 dB). Call 2 (iter 1): improves to 4.5 dB.
        # Call 3 (iter 2): regresses to 12 dB (so engine reverts to iter 1!).
        if call_idx[0] == 1:
            b_lvl = -15.0
        elif call_idx[0] == 2:
            b_lvl = -20.5
        else:
            b_lvl = -13.0
        return {
            "ok": True,
            "silent_a": False,
            "silent_b": False,
            "bands": {"Low Bass": {"center_hz": 85, "a_dbfs": -15.0, "b_dbfs": b_lvl}},
        }, None

    # Listen TP: spikes to +1.2 ONLY during rejected call 3; actual post-convergence listen sees safe -1.5!
    listen_calls = [0]

    def _loudness_report(*_a: Any, **_kw: Any):
        listen_calls[0] += 1
        tp = +1.2 if listen_calls[0] == 3 else -1.5
        return {"integrated_lufs": -14.0, "true_peak_dbtp": tp, "low_end_correlation": 0.90, "bands": {}}

    monkeypatch.setattr(mixer_tools, "get_client", lambda: _Client())
    monkeypatch.setattr(mixer_tools, "_audio_deps_error", lambda: None)
    monkeypatch.setattr(mixer_tools, "_load_live_memory_roles", lambda _c: None)
    monkeypatch.setattr(mixer_tools, "_compare_masking_impl", _masking)
    monkeypatch.setattr(
        mixer_tools,
        "_capture_live_section",
        lambda *_a, **_kw: ({"ok": True, "path": "stub.wav", "temporary": False}, {}, False),
    )
    monkeypatch.setattr(loudness_mod, "report", _loudness_report)
    monkeypatch.setattr(mixer_tools.session_console, "record_meters", lambda *_a, **_kw: None)
    monkeypatch.setattr(mixer_tools.mix_session, "save", lambda *_a, **_kw: {"ok": True})
    monkeypatch.setattr(mixer_tools.mix_session, "restore", lambda name, **_kw: restored.append(name) or {"ok": True})

    converge = _mixer_tool("mixer_converge_mix")
    res = converge(mode="kick_bass", max_iterations=2, ceiling_dbtp=-1.0, dry_run=False)
    assert res["ok"] is True
    assert res["best_iteration"] == 1
    assert not res.get("true_peak_rollback"), "Rejected iteration TP spike must NOT trigger false hard rollback!"
    assert restored == [], "init_cp must NOT be restored when post-convergence TP is safe!"
    assert res["final_masking_db"] < res["baseline_masking_db"]


def test_r2_h6_hard_tp_rollback_resets_all_summary_fields_truthfully_across_all_3_modes(monkeypatch):
    """Whenever hard rollback restores `init_cp`, ALL summary fields must reset truthfully
    across `kick_bass`, `vocal_pocket`, and `full` modes."""
    eq_state: dict[tuple[int, int], float] = {}
    vol_state: dict[int, float] = {0: 0.0, 1: 0.0, 2: 0.0, 3: 0.0, 4: 0.0}
    restored: list[str] = []

    class _Client:
        def call(self, action: str, **p: Any) -> dict[str, Any]:
            if action == "mixer.allTracks":
                return {
                    "tracks": [
                        {"index": 0, "name": "Master"},
                        {"index": 1, "name": "Kick"},
                        {"index": 2, "name": "808 Bass"},
                        {"index": 3, "name": "Lead Vocal"},
                        {"index": 4, "name": "Synth Lead"},
                    ]
                }
            if action == "channels.all":
                return {"channels": []}
            if action == "mixer.trackInfo":
                t = int(p["track"])
                return {"index": t, "volume_db": vol_state.get(t, 0.0), "pan": 0.0, "stereo_separation": 0.0}
            if action == "mixer.getEQ":
                t = int(p["track"])
                return {"track": t, "bands": [{"band": b, "gain_db": eq_state.get((t, b), 0.0), "freq_hz": 80.0, "bandwidth": 0.5} for b in (0, 1, 2)]}
            if action == "mixer.setEQBand":
                eq_state[(int(p["track"]), int(p["band"]))] = float(p["gain_db"])
                return {"ok": True}
            if action == "mixer.setVolumeDb":
                t, db = int(p["track"]), float(p["db"])
                vol_state[t] = db
                return {"ok": True, "track": t, "expected_db": db, "volume_db": db, "clamped": False}
            if action == "mixer.fxSlots":
                return {"slots": []}
            return {"ok": True}

    def _masking(a: int, b: int, **_kw: Any):
        if (a, b) == (1, 2):
            cut = eq_state.get((2, 0), 0.0)
            return {
                "ok": True,
                "silent_a": False,
                "silent_b": False,
                "bands": {"Low Bass": {"center_hz": 85, "a_dbfs": -15.0, "b_dbfs": -15.0 + cut}},
            }, None
        cut_i = eq_state.get((4, 1), 0.0)
        vox_g = vol_state.get(3, 0.0)
        return {
            "ok": True,
            "silent_a": False,
            "silent_b": False,
            "rms_a_dbfs": -16.0 + vox_g,
            "rms_b_dbfs": -14.0,
            "bands": {"Presence": {"center_hz": 3800, "a_dbfs": -18.0 + vox_g, "b_dbfs": -15.0 + cut_i}},
        }, None

    # Baseline TP is -1.6 dBTP; once any edit is applied, post-convergence Master TP breaches to +0.9 dBTP!
    def _loudness_breach(*_a: Any, **_kw: Any):
        edited = any(abs(v) > 0.05 for v in eq_state.values()) or any(abs(v) > 0.05 for v in vol_state.values())
        return {
            "integrated_lufs": -14.0,
            "true_peak_dbtp": +0.9 if edited else -1.6,
            "low_end_correlation": 0.90,
            "correlation": 0.85,
            "width_side_mid": 0.45,
            "bands": {},
        }

    monkeypatch.setattr(mixer_tools, "get_client", lambda: _Client())
    monkeypatch.setattr(mixer_tools, "_audio_deps_error", lambda: None)
    monkeypatch.setattr(mixer_tools, "_load_live_memory_roles", lambda _c: None)
    monkeypatch.setattr(mixer_tools, "_compare_masking_impl", _masking)
    monkeypatch.setattr(
        mixer_tools,
        "_capture_live_section",
        lambda *_a, **_kw: ({"ok": True, "path": "stub.wav", "temporary": False}, {}, False),
    )
    monkeypatch.setattr(loudness_mod, "report", _loudness_breach)
    monkeypatch.setattr(mixer_tools.session_console, "record_meters", lambda *_a, **_kw: None)
    monkeypatch.setattr(mixer_tools.mix_session, "save", lambda *_a, **_kw: {"ok": True})
    monkeypatch.setattr(mixer_tools.mix_session, "restore", lambda name, **_kw: restored.append(name) or {"ok": True})

    converge = _mixer_tool("mixer_converge_mix")

    # 1) kick_bass hard TP rollback
    eq_state.clear()
    restored.clear()
    kb = converge(mode="kick_bass", max_iterations=2, ceiling_dbtp=-1.0, dry_run=False)
    assert kb["true_peak_rollback"] is True
    assert kb["rolled_back_to_best"] is True
    assert kb["converged"] is False
    assert kb["best_iteration"] == 0
    assert kb["final_masking_db"] == kb["baseline_masking_db"]
    assert kb["masking_reduction_db"] == 0.0
    assert kb["applied_eq"] == [] and kb["applied_gain"] == []
    assert restored and restored[-1] == kb["checkpoint"]

    # 2) vocal_pocket hard TP rollback
    eq_state.clear()
    vol_state.update({0: 0.0, 1: 0.0, 2: 0.0, 3: 0.0, 4: 0.0})
    restored.clear()
    vp = converge(mode="vocal_pocket", max_iterations=2, ceiling_dbtp=-1.0, dry_run=False)
    assert vp["true_peak_rollback"] is True
    assert vp["rolled_back_to_best"] is True
    assert vp["converged"] is False
    assert vp["best_iteration"] == 0
    assert vp["final_intelligibility_db"] == vp["baseline_intelligibility_db"]
    assert vp["intelligibility_gain_db"] == 0.0
    assert vp["final_sibilance_ratio"] == vp["baseline_sibilance_ratio"]
    assert vp["applied_eq"] == [] and vp["applied_gain"] == []
    assert restored and restored[-1] == vp["checkpoint"]

    # 3) full mode hard TP rollback
    restored.clear()
    orig_conv = closed_loop_mix.converge_multitrack_mix
    monkeypatch.setattr(
        mixer_tools.closed_loop_mix,
        "converge_multitrack_mix",
        lambda **_kw: {
            "ok": True,
            "dry_run": False,
            "converged": True,
            "best_iteration": 2,
            "baseline_score": 76.0,
            "final_score": 84.0,
            "score_gain": 8.0,
            "baseline_masking_db": 9.5,
            "final_masking_db": 2.5,
            "masking_reduction_db": 7.0,
            "baseline_true_peak_dbtp": -1.4,
            "final_true_peak_dbtp": +0.6,
            "true_peak_violation": True,
            "rolled_back_to_best": False,
        },
    )
    try:
        full_rb = converge(mode="full", ceiling_dbtp=-1.0, dry_run=False)
        assert full_rb["true_peak_rollback"] is True
        assert full_rb["rolled_back_to_best"] is True
        assert full_rb["converged"] is False
        assert full_rb["best_iteration"] == 0
        assert full_rb["final_score"] == 76.0
        assert full_rb["score_gain"] == 0.0
        assert full_rb["final_masking_db"] == 9.5
        assert full_rb["masking_reduction_db"] == 0.0
        assert full_rb["final_true_peak_dbtp"] == -1.4
        assert full_rb["true_peak_violation"] is False
        assert restored and restored[-1] == full_rb["checkpoint"]
    finally:
        monkeypatch.setattr(mixer_tools.closed_loop_mix, "converge_multitrack_mix", orig_conv)


def test_r2_h6_kick_bass_rollback_preserves_band0_prior_freq_and_bandwidth(monkeypatch):
    """`_measure_kb` must pass `bass_eq_hz`, `bass_eq_bw`, `kick_eq_hz`, `kick_eq_bw` so rollback
    restores Track 2's pre-existing Band 0 frequency and bandwidth instead of clobbering them."""
    eq_state: dict[tuple[int, int], dict[str, float]] = {
        (1, 0): {"gain_db": 0.5, "freq_hz": 64.0, "bandwidth": 0.42},
        (2, 0): {"gain_db": -1.5, "freq_hz": 118.0, "bandwidth": 0.35},
    }

    class _Client:
        def call(self, action: str, **p: Any) -> dict[str, Any]:
            if action == "mixer.allTracks":
                return {"tracks": [{"index": 0, "name": "Master"}, {"index": 1, "name": "Kick"}, {"index": 2, "name": "808 Bass"}]}
            if action == "channels.all":
                return {"channels": []}
            if action == "mixer.trackInfo":
                return {"index": int(p["track"]), "volume_db": 0.0, "pan": 0.0, "stereo_separation": 0.0}
            if action == "mixer.getEQ":
                t = int(p["track"])
                return {"track": t, "bands": [{"band": 0, **eq_state[(t, 0)]}]}
            if action == "mixer.setEQBand":
                t, b = int(p["track"]), int(p["band"])
                eq_state[(t, b)] = {
                    "gain_db": float(p["gain_db"]),
                    "freq_hz": float(p["freq_hz"]),
                    "bandwidth": float(p["bandwidth"]),
                }
                return {"ok": True}
            if action == "mixer.setVolumeDb":
                return {"ok": True, "track": int(p["track"]), "expected_db": float(p["db"]), "volume_db": float(p["db"]), "clamped": False}
            return {"ok": True}

    # Simulate an inverted/faulty EQ response: cutting bass Band 0 makes masking WORSE -> forces rollback!
    def _faulty_eq_mask(_a: int, _b: int, **_kw: Any):
        delta_from_init = eq_state[(2, 0)]["gain_db"] - (-1.5)
        # Negative cut increases masking!
        b_lvl = -14.0 - delta_from_init * 1.5
        return {
            "ok": True,
            "silent_a": False,
            "silent_b": False,
            "bands": {"Sub": {"center_hz": 40, "a_dbfs": -15.0, "b_dbfs": b_lvl}},
        }, None

    monkeypatch.setattr(mixer_tools, "get_client", lambda: _Client())
    monkeypatch.setattr(mixer_tools, "_audio_deps_error", lambda: None)
    monkeypatch.setattr(mixer_tools, "_load_live_memory_roles", lambda _c: None)
    monkeypatch.setattr(mixer_tools, "_compare_masking_impl", _faulty_eq_mask)
    monkeypatch.setattr(
        mixer_tools,
        "_capture_live_section",
        lambda *_a, **_kw: ({"ok": True, "path": "stub.wav", "temporary": False}, {}, False),
    )
    monkeypatch.setattr(
        loudness_mod,
        "report",
        lambda *_a, **_kw: {"integrated_lufs": -14.0, "true_peak_dbtp": -1.8, "low_end_correlation": 0.90, "bands": {}},
    )
    monkeypatch.setattr(mixer_tools.session_console, "record_meters", lambda *_a, **_kw: None)
    monkeypatch.setattr(mixer_tools.mix_session, "save", lambda *_a, **_kw: {"ok": True})
    monkeypatch.setattr(mixer_tools.mix_session, "restore", lambda *_a, **_kw: {"ok": True})

    converge = _mixer_tool("mixer_converge_mix")
    res = converge(mode="kick_bass", max_iterations=1, dry_run=False)
    assert res["rolled_back_to_best"] is True
    assert eq_state[(2, 0)]["gain_db"] == pytest.approx(-1.5, abs=1e-3)
    assert eq_state[(2, 0)]["freq_hz"] == pytest.approx(118.0, abs=0.2)
    assert eq_state[(2, 0)]["bandwidth"] == pytest.approx(0.35, abs=1e-3)
    assert eq_state[(1, 0)]["freq_hz"] == pytest.approx(64.0, abs=0.2)
    assert eq_state[(1, 0)]["bandwidth"] == pytest.approx(0.42, abs=1e-3)


def test_r2_h6_vocal_pocket_measures_all_instrumental_tracks_not_only_first(monkeypatch):
    """When Track 4 (eff_inst[0]) is quiet/clean and Track 5 (eff_inst[1]) clashes strongly with
    the vocal, `_measure_vocal` must measure BOTH tracks and carve Track 5 strongly."""
    eq_state: dict[tuple[int, int], float] = {}
    vol_state: dict[int, float] = {0: 0.0, 3: 0.0, 4: 0.0, 5: 0.0}
    measured_pairs: list[tuple[int, int]] = []

    class _Client:
        def call(self, action: str, **p: Any) -> dict[str, Any]:
            if action == "mixer.allTracks":
                return {
                    "tracks": [
                        {"index": 0, "name": "Master"},
                        {"index": 3, "name": "Lead Vocal"},
                        {"index": 4, "name": "Quiet Arp"},
                        {"index": 5, "name": "Loud Pad"},
                    ]
                }
            if action == "channels.all":
                return {"channels": []}
            if action == "mixer.trackInfo":
                t = int(p["track"])
                return {"index": t, "volume_db": vol_state.get(t, 0.0), "pan": 0.0, "stereo_separation": 0.0}
            if action == "mixer.getEQ":
                t = int(p["track"])
                return {"track": t, "bands": [{"band": b, "gain_db": eq_state.get((t, b), 0.0), "freq_hz": 2700.0, "bandwidth": 0.45} for b in (0, 1, 2)]}
            if action == "mixer.setEQBand":
                eq_state[(int(p["track"]), int(p["band"]))] = float(p["gain_db"])
                return {"ok": True}
            if action == "mixer.setVolumeDb":
                t, db = int(p["track"]), float(p["db"])
                vol_state[t] = db
                return {"ok": True, "track": t, "expected_db": db, "volume_db": db, "clamped": False}
            return {"ok": True}

    def _multi_inst_mask(a: int, b: int, **_kw: Any):
        measured_pairs.append((a, b))
        vox_g = vol_state[3]
        if b == 4:
            # Track 4 is super quiet (NO clash on its own!)
            cut4 = eq_state.get((4, 1), 0.0)
            return {
                "ok": True,
                "silent_a": False,
                "silent_b": False,
                "rms_a_dbfs": -16.0 + vox_g,
                "rms_b_dbfs": -34.0,
                "bands": {
                    "Presence": {"center_hz": 3800, "a_dbfs": -19.0 + vox_g, "b_dbfs": -35.0 + cut4},
                    "Air": {"center_hz": 10000, "a_dbfs": -34.0 + vox_g},
                },
            }, None
        # Track 5 (eff_inst[1]) clashes severely in Presence!
        cut5 = eq_state.get((5, 1), 0.0)
        return {
            "ok": True,
            "silent_a": False,
            "silent_b": False,
            "rms_a_dbfs": -16.0 + vox_g,
            "rms_b_dbfs": -14.0,
            "bands": {
                "Presence": {"center_hz": 3800, "a_dbfs": -19.0 + vox_g, "b_dbfs": -14.0 + cut5},
                "Air": {"center_hz": 10000, "a_dbfs": -34.0 + vox_g},
            },
        }, None

    monkeypatch.setattr(mixer_tools, "get_client", lambda: _Client())
    monkeypatch.setattr(mixer_tools, "_audio_deps_error", lambda: None)
    monkeypatch.setattr(mixer_tools, "_load_live_memory_roles", lambda _c: None)
    monkeypatch.setattr(mixer_tools, "_compare_masking_impl", _multi_inst_mask)
    monkeypatch.setattr(
        mixer_tools,
        "_capture_live_section",
        lambda *_a, **_kw: ({"ok": True, "path": "stub.wav", "temporary": False}, {}, False),
    )
    monkeypatch.setattr(
        loudness_mod,
        "report",
        lambda *_a, **_kw: {"integrated_lufs": -14.0, "true_peak_dbtp": -1.8, "bands": {}},
    )
    monkeypatch.setattr(mixer_tools.session_console, "record_meters", lambda *_a, **_kw: None)
    monkeypatch.setattr(mixer_tools.mix_session, "save", lambda *_a, **_kw: {"ok": True})
    monkeypatch.setattr(mixer_tools.mix_session, "restore", lambda *_a, **_kw: {"ok": True})

    converge = _mixer_tool("mixer_converge_mix")
    res = converge(mode="vocal_pocket", vocal_track=3, instrumental_tracks=[4, 5], max_iterations=3, dry_run=False)
    assert res["ok"] is True
    assert (3, 4) in measured_pairs and (3, 5) in measured_pairs
    assert res["baseline_intelligibility_db"] < -3.0, "Clash from eff_inst[1] (Track 5) must be detected!"
    assert res["final_intelligibility_db"] > res["baseline_intelligibility_db"]
    # Track 5 (the clashing pad) must be carved substantially deeper than quiet Track 4!
    assert eq_state.get((5, 1), 0.0) < eq_state.get((4, 1), 0.0) - 1.5


# ---------------------------------------------------------------------------
# R2-M12: Reject bool and non-finite start_bar / end_bar BEFORE touching FL
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "start_bar,end_bar",
    [
        (True, 4),
        (False, 4),
        (1, True),
        (1, False),
        (float("nan"), 4),
        (1, float("nan")),
        (float("inf"), None),
        (1, float("inf")),
        (float("-inf"), 4),
        (0, 4),
        (5, 3),
        (4, 4),
    ],
)
def test_r2_m12_rejects_bool_and_non_finite_bars_before_touching_fl(monkeypatch, start_bar: Any, end_bar: Any):
    def _boom():
        raise AssertionError("FL Studio client must NEVER be called for invalid start_bar/end_bar")

    monkeypatch.setattr(mixer_tools, "get_client", _boom)
    monkeypatch.setattr(mixer_tools, "_audio_deps_error", lambda: None)

    with pytest.raises(ValueError):
        with mixer_tools._section(start_bar, end_bar):
            pass

    converge = _mixer_tool("mixer_converge_mix")
    with pytest.raises(ValueError):
        converge(mode="full", start_bar=start_bar, end_bar=end_bar, dry_run=True)
