"""Comprehensive tests for Producer Masterpiece Upgrade Wave MP1-5.

Covers:
1. Wired Studio Vocal Chain (`<= 4` slots, `Band 6 width`, `wire_sends=True`) & peak-safe `vocal_balance`.
2. Mastering Completion (reference WAV `integrated_lufs` inheritance, Fruity Limiter `Gain` drive, `apply_width=True` default).
3. Streaming & Club Delivery Compliance Matrix (`loudness.delivery_compliance_check` + auto-embed).
4. Full-length (up to 480 s) balance-preserving `normalize_mode="linked"` stems, `tail_seconds`, `group_by_bus`,
   and STFT sibilance detection in `mixer_converge_mix(mode="vocal_pocket")`.
5. Honest genre-aware `musical_critique` (clipping cap `<= 75`, reference Air/width deficits, fused sub+cutout
   drop detection, weak-drop honesty, harmonic minor `V` & Phrygian `bII` tolerance, `C2` bass resolution,
   and symbolic role recommendations with zero hardcoded insert indices).
6. Crate Digger FL factory drum classification precedence, one-shot BPM filter, category aliases, and genre descriptors.
"""

from __future__ import annotations

import inspect
import json
import math
import struct
import wave
from pathlib import Path
from typing import Any

import pytest

from fl_studio_mcp import ears_pro, loudness, mix_balance, sample_library, vocal_engine
from fl_studio_mcp import musical_critique as mc
from fl_studio_mcp.tools import mixer as mixer_tools


def _audio():
    np = pytest.importorskip("numpy")
    sf = pytest.importorskip("soundfile")
    pytest.importorskip("scipy")
    return np, sf


class _Registrar:
    def __init__(self) -> None:
        self.tools: dict[str, Any] = {}

    def _dec(self, *_a: Any, **_kw: Any):
        def wrap(fn: Any) -> Any:
            self.tools[fn.__name__] = fn
            return fn

        return wrap

    read = write = _dec


def _mixer_tools() -> dict[str, Any]:
    reg = _Registrar()
    mixer_tools.register(reg)
    return reg.tools


def _write_pcm16_wav(path: Path, samples: list[float], sr: int = 22050) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        raw = bytearray()
        for s in samples:
            v = max(-32767, min(32767, int(round(max(-1.0, min(1.0, s)) * 32767.0))))
            raw.extend(struct.pack("<h", v))
        wf.writeframes(bytes(raw))
    return path


def _write_stereo_float_wav(sf: Any, path: Path, arr: Any, sr: int) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    sf.write(str(path), arr.astype("float32"), sr, subtype="FLOAT")
    return path


# ---------------------------------------------------------------------------
# 1. Studio Vocal Chain & Safe Vocal Balance
# ---------------------------------------------------------------------------


def test_vocal_chain_consolidates_slots_writes_band6_width_and_wires_sends(tmp_path, monkeypatch):
    np, sf = _audio()
    from scipy import signal

    sr = 44100
    dur = 3.0
    t = np.arange(int(sr * dur), dtype=np.float64) / sr
    rng = np.random.default_rng(11)

    # Sibilant vocal around 7.4 kHz + 240 Hz voice body.
    body = 0.25 * np.sin(2.0 * math.pi * 240.0 * t) + 0.14 * np.sin(2.0 * math.pi * 480.0 * t)
    sos_sib = signal.butter(4, [6900.0, 7900.0], btype="bandpass", fs=sr, output="sos")
    sib = signal.sosfilt(sos_sib, rng.standard_normal(len(t)))
    sib = sib / max(float(np.sqrt(np.mean(sib * sib))), 1e-9) * 0.14
    sib_env = ((t >= 0.4) & (t < 0.7)) | ((t >= 1.4) & (t < 1.7)) | ((t >= 2.2) & (t < 2.5))
    vox = (body + sib * sib_env.astype(np.float64)).astype(np.float32)
    vox_wav = _write_stereo_float_wav(sf, tmp_path / "sib_vox.wav", np.column_stack([vox, vox]), sr)

    sib_metrics = vocal_engine.measure_vocal_sibilance(vox_wav)
    plan = vocal_engine.plan_vocal_chain(
        style="modern_pop", sibilance_metrics=sib_metrics, pitch_correction=True,
    )
    assert plan["ok"] is True
    assert len(plan["chain"]) <= 4, f"Expected <= 4 FX slots, got {len(plan['chain'])}"
    eq2_slots = [st for st in plan["chain"] if st["plugin"] == "Fruity Parametric EQ 2"]
    assert len(eq2_slots) <= 2, f"Expected <= 2 EQ2 slots, got {len(eq2_slots)}"

    # Band 6 width derived from deess_q must be written into eq2_deess_params!
    deess_stage = next(st for st in plan["chain"] if st["role"] == "de_esser")
    deess_params = (
        deess_stage["params"]
        if deess_stage["plugin"] == "Fruity Parametric EQ 2"
        else deess_stage["fallback_params"]
    )
    assert "Band 6 width" in deess_params
    b6w = deess_params["Band 6 width"]
    b6w_val = b6w["value"] if isinstance(b6w, dict) else b6w
    assert 0.15 <= float(b6w_val) <= 0.85

    plan_no_pitch = vocal_engine.plan_vocal_chain(
        style="modern_pop", sibilance_metrics=sib_metrics, pitch_correction=False,
    )
    assert len(plan_no_pitch["chain"]) <= 3

    # Wire sends live when dry_run=False and wire_sends=True.
    class _VocalBridge:
        def __init__(self) -> None:
            self.calls: list[tuple[str, dict[str, Any]]] = []
            self.slots: dict[int, list[str]] = {3: [], 10: [], 11: []}
            self.last_written: dict[tuple[int, int, int], str] = {}
            self.param_ids: dict[tuple[int, int, str], int] = {}
            self.id_to_name: dict[tuple[int, int, int], str] = {}

        def call(self, action: str, **params: Any) -> dict[str, Any]:
            self.calls.append((action, params))
            if action in ("mixer.list", "mixer.allTracks"):
                tracks = [{"index": 0, "name": "Master", "routing_count": 0}]
                for i in range(1, 14):
                    name = f"Insert {i}" if i >= 10 else ("Lead Vox" if i == 3 else f"Inst {i}")
                    tracks.append({"index": i, "name": name, "routing_count": 0 if i >= 10 else 1})
                return {"tracks": tracks}
            if action == "mixer.fxSlots":
                tr = int(params["track"])
                loaded = self.slots.get(tr, [])
                return {
                    "slots": [
                        {"slot": idx, "plugin_id": idx, "valid": True, "name": nm}
                        for idx, nm in enumerate(loaded)
                    ]
                }
            if action == "plugins.findParam":
                needle = params["name_contains"]
                pkey = (int(params["index"]), int(params["slot"]), needle.casefold())
                pid = self.param_ids.setdefault(pkey, len(self.param_ids))
                self.id_to_name[(int(params["index"]), int(params["slot"]), pid)] = needle
                return {"matches": [{"idx": pid, "name": needle, "value": 0.5}]}
            if action == "plugins.setParamValue":
                k = (int(params["index"]), int(params["slot"]), int(params["param"]))
                self.last_written[k] = str(params["target"])
                return {"ok": True, "value_string": str(params["target"])}
            if action == "plugins.setParam":
                k = (int(params["index"]), int(params["slot"]), int(params["param"]))
                val = float(params["value"])
                pname = self.id_to_name.get(k, "").casefold()
                if "order" in pname:
                    disp = "4" if val >= 0.7 else "2"
                elif "type" in pname:
                    disp = {
                        round(1 / 7, 3): "Low pass", round(3 / 7, 3): "High pass",
                        round(5 / 7, 3): "Low shelf", round(6 / 7, 3): "Peaking", 1.0: "High shelf",
                    }.get(round(val, 3), "Peaking")
                elif "tempo sync" in pname:
                    disp = "On" if val >= 0.5 else "Off"
                elif pname == "time":
                    disp = "4:0"
                elif "feedback level" in pname:
                    disp = f"{round(val * 125)}%"
                else:
                    disp = f"{round(val * 100)}%"
                self.last_written[k] = disp
                return {"ok": True, "value_string": disp}
            if action == "plugins.getParam":
                k = (int(params["index"]), int(params["slot"]), int(params["param"]))
                shown = self.last_written.get(k, params.get("target") or "0")
                target = params.get("target")
                return {
                    "value": 0.5,
                    "value_string": shown,
                    "verified": True if target is None else (str(target).casefold() == str(shown).casefold()),
                }
            if action in (
                "project.saveUndo", "mixer.setName", "mixer.setColor",
                "mixer.route", "mixer.setSendLevel", "mixer.setEQBand",
            ):
                return {"ok": True}
            return {"ok": True}

    bridge = _VocalBridge()

    def _fake_load_effect(track: int, plugin: str, preset: str | None = None) -> dict[str, Any]:
        slot_list = bridge.slots.setdefault(int(track), [])
        slot_idx = len(slot_list)
        slot_list.append(plugin)
        return {"ok": True, "track": track, "loaded": [{"slot": slot_idx, "name": plugin}]}

    tools = _mixer_tools()
    monkeypatch.setattr(mixer_tools, "get_client", lambda: bridge)
    monkeypatch.setattr(mixer_tools.mix_session, "save", lambda *_a, **_kw: {"ok": True})
    monkeypatch.setattr(mixer_tools.mix_session, "automatic_name", lambda p: f"{p}-test")
    monkeypatch.setattr(mixer_tools._fx_eq, "register", mixer_tools._fx_eq.register)

    # Patch the internal mixer_load_effect inside tools/mixer/_vocal via refs? Let's call via fake load_effect
    # by monkeypatching plugin_database + bridge mixer.loadEffect so real mixer_load_effect succeeds cleanly.
    fake_fst = tmp_path / "fake.fst"
    fake_fst.write_bytes(b"FLhd")

    class _Entry:
        def __init__(self, name: str) -> None:
            self.name = name
            self.path = fake_fst

    import fl_studio_mcp.plugin_database as plugin_db

    monkeypatch.setattr(plugin_db, "resolve", lambda name, kind="effect": _Entry(name))
    orig_call = bridge.call

    def _call_with_load(action: str, **params: Any) -> dict[str, Any]:
        if action == "mixer.loadEffect":
            tr = int(params["track"])
            sl = bridge.slots.setdefault(tr, [])
            idx = len(sl)
            sl.append("Effect")
            return {"ok": True, "track": tr, "loaded": [{"slot": idx, "name": "Effect"}]}
        return orig_call(action, **params)

    bridge.call = _call_with_load  # type: ignore[method-assign]

    res = tools["mixer_vocal_chain"](
        track=3,
        style="modern_pop",
        audio_path=str(vox_wav),
        pitch_correction=False,
        dry_run=False,
        wire_sends=True,
    )
    assert res["ok"] is True
    assert res["applied"] is True
    assert len(res["applied_stages"]) <= 3
    assert "wired_sends" in res and len(res["wired_sends"]) == 2
    route_calls = [p for a, p in bridge.calls if a == "mixer.route"]
    send_calls = [p for a, p in bridge.calls if a == "mixer.setSendLevel"]
    assert len(route_calls) == 2 and all(r["src_track"] == 3 for r in route_calls)
    assert len(send_calls) == 2 and all(s["src_track"] == 3 and 0.0 < s["level"] < 0.9 for s in send_calls)
    # Verify Band 6 width was written live via plugins.setParam!
    param_finds = [p["name_contains"] for a, p in bridge.calls if a == "plugins.findParam"]
    assert "Band 6 width" in param_finds


def test_vocal_balance_caps_headroom_and_emits_valid_router_eq_actions(tmp_path):
    np, sf = _audio()
    sr = 44100
    t = np.arange(int(sr * 3.0), dtype=np.float64) / sr

    # Construct a vocal whose peak is exactly ~ -7.74 dBFS (0.41 linear) but sparse/quiet RMS (~ -24 LUFS)
    # against a loud full beat (~ -11 LUFS) with heavy 2-4 kHz masking so raw LUFS deficit > +8 dB!
    vox_env = np.where((t % 0.75) < 0.18, 1.0, 0.04)
    vox_sig = 0.41 * vox_env * (
        0.75 * np.sin(2.0 * math.pi * 280.0 * t)
        + 0.30 * np.sin(2.0 * math.pi * 2400.0 * t)
    )
    # Normalize vocal peak to exactly -7.74 dBFS (~0.4102)
    vox_sig = vox_sig * (10.0 ** (-7.74 / 20.0) / max(float(np.max(np.abs(vox_sig))), 1e-9))

    beat_sig = (
        0.28 * np.sin(2.0 * math.pi * 70.0 * t)
        + 0.30 * np.sin(2.0 * math.pi * 300.0 * t)
        + 0.32 * np.sin(2.0 * math.pi * 2500.0 * t)
    )
    vox_wav = _write_stereo_float_wav(sf, tmp_path / "vox_peak.wav", np.column_stack([vox_sig, vox_sig]), sr)
    beat_wav = _write_stereo_float_wav(sf, tmp_path / "beat_loud.wav", np.column_stack([beat_sig, beat_sig]), sr)

    bal = vocal_engine.measure_vocal_balance(vox_wav, beat_wav, style="modern_pop")
    assert bal["ok"] is True
    assert bal["vocal_peak_dbfs"] == pytest.approx(-7.74, abs=0.15)
    # Must NEVER recommend pushing vocal peak above -1.0 dBFS!
    assert bal["projected_vocal_peak_dbfs"] <= -1.0 + 1e-6
    assert bal["recommended_vocal_fader_shift_db"] <= bal["available_vocal_headroom_db"] + 0.05
    if bal["headroom_capped"]:
        assert bal["recommended_beat_fader_shift_db"] < 0.0

    # Every recommended action must have valid router, router_action, and real mixer_set_eq_band params!
    assert bal["recommended_actions"]
    for act in bal["recommended_actions"]:
        assert act["router"] == "fl_mixer"
        assert act["router_action"]
        assert act["tool"] != "mixer_apply_intent", f"Should not emit ignored apply_intent args: {act}"
        if act["tool"] == "mixer_set_eq_band":
            assert "freq_hz" in act["args"] and "gain_db" in act["args"]


# ---------------------------------------------------------------------------
# 2. Mastering Completion (Reference LUFS + Limiter Gain Drive + apply_width=True)
# ---------------------------------------------------------------------------


def test_fit_eq2_master_inherits_reference_lufs_drives_limiter_gain_and_defaults_width(tmp_path, monkeypatch):
    np, sf = _audio()
    sr = 48000
    t = np.arange(int(sr * 2.5), dtype=np.float64) / sr
    base = (
        0.50 * np.sin(2.0 * math.pi * 70.0 * t)
        + 0.35 * np.sin(2.0 * math.pi * 400.0 * t)
        + 0.25 * np.sin(2.0 * math.pi * 2500.0 * t)
        + 0.15 * np.sin(2.0 * math.pi * 8000.0 * t)
    )
    base = base / max(float(np.max(np.abs(base))), 1e-9)

    # Quiet mix around -18 LUFS (duller tilt than ref so EQ bands + widths are fitted too) vs hot ref around -10 LUFS.
    mix_raw = (
        0.55 * np.sin(2.0 * math.pi * 70.0 * t)
        + 0.45 * np.sin(2.0 * math.pi * 400.0 * t)
        + 0.12 * np.sin(2.0 * math.pi * 2500.0 * t)
        + 0.04 * np.sin(2.0 * math.pi * 8000.0 * t)
    )
    mix_raw = mix_raw / max(float(np.max(np.abs(mix_raw))), 1e-9)
    quiet_mix = mix_raw * 0.24
    loud_ref = base * 0.65
    mix_wav = _write_stereo_float_wav(sf, tmp_path / "quiet_mix.wav", np.column_stack([quiet_mix, quiet_mix]), sr)
    ref_wav = _write_stereo_float_wav(sf, tmp_path / "loud_ref.wav", np.column_stack([loud_ref, loud_ref]), sr)

    ref_meas = loudness.measure(str(ref_wav))
    ref_lufs = float(ref_meas["integrated_lufs"])
    assert abs(ref_lufs - (-14.0)) > 1.5, f"Reference should differ clearly from -14 LUFS, got {ref_lufs}"

    # 1. Inherits reference WAV actual integrated_lufs automatically!
    plan = ears_pro.plan_eq2_limiter_iteration(mix_wav, ref_wav)
    assert plan["loudness"]["target_lufs_source"] == "reference_wav"
    assert plan["loudness"]["target_lufs"] == pytest.approx(ref_lufs, abs=0.15)
    # 2. Drives Fruity Limiter Gain upward for quiet mix while respecting ceiling!
    assert plan["limiter"]["gain_db"] > 1.0
    assert plan["limiter"]["gain_change_db"] > 1.0
    assert plan["limiter"]["gain_param"] == "Gain"
    assert plan["limiter"]["predicted_lufs"] > plan["loudness"]["integrated_lufs"]
    assert plan["limiter"]["predicted_true_peak_max_dbtp"] <= -1.0 + 0.05

    # Explicit target_lufs override still wins.
    plan_override = ears_pro.plan_eq2_limiter_iteration(mix_wav, ref_wav, target_lufs=-12.5)
    assert plan_override["loudness"]["target_lufs_source"] == "explicit"
    assert plan_override["loudness"]["target_lufs"] == -12.5

    # 3. mixer_fit_eq2_master defaults apply_width=True!
    tools = _mixer_tools()
    sig = inspect.signature(tools["mixer_fit_eq2_master"])
    assert sig.parameters["apply_width"].default is True

    # 4. Live apply writes Band N width AND Fruity Limiter Gain!
    class _FullMasterBridge:
        PARAMS = {
            "Fruity Parametric EQ 2": [f"Band {b} {k}" for b in range(1, 8) for k in ("level", "freq", "width", "type")],
            "Fruity Limiter": ["Limiter ceiling", "Gain"],
        }
        SHAPES = {round(5 / 7, 6): "Low shelf", round(6 / 7, 6): "Peaking", 1.0: "High shelf"}

        def __init__(self) -> None:
            self.slots = ["Fruity Parametric EQ 2", "Fruity Limiter"]
            self.norm: dict[tuple[int, int], float] = {}
            self.shown: dict[tuple[int, int], str] = {}
            self.written_params: list[str] = []

        def call(self, action: str, **p: Any) -> dict[str, Any]:
            if action == "mixer.fxSlots":
                return {"slots": [{"slot": i, "plugin_id": i, "valid": True, "name": n} for i, n in enumerate(self.slots)]}
            if action == "project.saveUndo":
                return {"ok": True}
            names = self.PARAMS[self.slots[p["slot"]]]
            if action == "plugins.findParam":
                needle = p["name_contains"].casefold()
                return {"matches": [{"idx": i, "name": n, "value": self.norm.get((p["slot"], i), 0.5)}
                                    for i, n in enumerate(names) if needle in n.casefold()]}
            key = (p["slot"], p["param"])
            pname = names[p["param"]]
            if action == "plugins.setParamValue":
                self.shown[key] = p["target"]
                self.written_params.append(pname)
                return {"ok": True, "value_string": p["target"]}
            if action == "plugins.setParam":
                val = float(p["value"])
                self.norm[key] = val
                self.shown[key] = self.SHAPES.get(round(val, 6), f"{round(val * 100)}%")
                self.written_params.append(pname)
                return {"ok": True, "value_string": self.shown[key]}
            if action == "plugins.getParam":
                shown = self.shown.get(key)
                return {"value": self.norm.get(key, 0.5), "value_string": shown, "verified": p.get("target") == shown}
            raise AssertionError(action)

    bridge = _FullMasterBridge()
    monkeypatch.setattr(mixer_tools, "get_client", lambda: bridge)
    monkeypatch.setattr(mixer_tools.mix_session, "save", lambda *_a, **_kw: {"ok": True})
    monkeypatch.setattr(mixer_tools.mix_session, "automatic_name", lambda p: f"{p}-test")

    applied = tools["mixer_fit_eq2_master"](audio_path=str(mix_wav), target=str(ref_wav), apply=True)
    assert applied["ok"] is True
    assert applied["width_applied"] is True
    assert "Gain" in bridge.written_params
    assert "Limiter ceiling" in bridge.written_params
    assert any(p.endswith("width") for p in bridge.written_params)


# ---------------------------------------------------------------------------
# 3. Streaming & Club Delivery Compliance Matrix
# ---------------------------------------------------------------------------


def test_delivery_compliance_check_all_six_platforms_and_auto_embed(tmp_path):
    np, sf = _audio()
    sr = 48000
    t = np.arange(int(sr * 3.0), dtype=np.float64) / sr
    tone = 0.5 * np.sin(2.0 * math.pi * 440.0 * t) + 0.3 * np.sin(2.0 * math.pi * 110.0 * t)
    tone = tone / max(float(np.max(np.abs(tone))), 1e-9)

    # 1. Club-loud master (~ -8 LUFS, -0.7 dBTP)
    club_rep = {"integrated_lufs": -8.0, "true_peak_dbtp": -0.7, "loudness_range_lu": 5.5}
    club_cmp = loudness.delivery_compliance_check(club_rep)
    assert set(club_cmp["platforms"]) == {
        "spotify", "apple_music", "youtube", "tidal_amazon", "club_dj", "broadcast_sync", "vinyl",
    }
    assert club_cmp["platforms"]["club_dj"]["status"] == "pass"
    assert club_cmp["platforms"]["club_dj"]["true_peak_ok"] is True
    assert club_cmp["platforms"]["club_dj"]["loudness_penalty_db"] == 0.0
    assert club_cmp["platforms"]["spotify"]["loudness_penalty_db"] == pytest.approx(-6.0, abs=0.05)
    assert club_cmp["platforms"]["apple_music"]["loudness_penalty_db"] == pytest.approx(-8.0, abs=0.05)
    assert club_cmp["platforms"]["spotify"]["true_peak_ok"] is False
    assert club_cmp["platforms"]["spotify"]["status"] == "fail"
    assert "club_dj" in club_cmp["overall_ready_for"]
    assert "spotify" not in club_cmp["overall_ready_for"]

    # 2. Streaming-ready master (-14.2 LUFS, -1.2 dBTP, LRA 7.5)
    stream_rep = {"integrated_lufs": -14.2, "true_peak_dbtp": -1.2, "loudness_range_lu": 7.5}
    stream_cmp = loudness.delivery_compliance_check(stream_rep)
    for plat in ("spotify", "youtube", "tidal_amazon"):
        assert stream_cmp["platforms"][plat]["status"] == "pass"
        assert stream_cmp["platforms"][plat]["loudness_penalty_db"] == 0.0
        assert plat in stream_cmp["overall_ready_for"]
    assert stream_cmp["platforms"]["apple_music"]["loudness_penalty_db"] == pytest.approx(-1.8, abs=0.05)

    # 3. Broadcast-ready master (-24.0 LUFS, -2.5 dBTP)
    bcast_cmp = loudness.delivery_compliance_check(
        {"integrated_lufs": -24.0, "true_peak_dbtp": -2.5, "loudness_range_lu": 9.0}
    )
    assert bcast_cmp["platforms"]["broadcast_sync"]["status"] == "pass"
    assert "broadcast_sync" in bcast_cmp["overall_ready_for"]

    # 4. Mono collapse & DC offset flags propagate cleanly
    dc_mono_cmp = loudness.delivery_compliance_check(stream_rep, mono_loss_db=-4.8, dc_offset=0.02)
    assert any("mono" in i.lower() for i in dc_mono_cmp["issues"])
    assert any("dc" in i.lower() for i in dc_mono_cmp["issues"])
    assert dc_mono_cmp["overall_ready_for"] == []

    # 5. Auto-embedded inside loudness.measure(...) and loudness.analyze_audio(...)
    wav = _write_stereo_float_wav(sf, tmp_path / "master.wav", np.column_stack([tone * 0.4, tone * 0.4]), sr)
    meas = loudness.measure(str(wav))
    assert "delivery_compliance" in meas
    assert set(meas["delivery_compliance"]["platforms"]) == set(loudness.DELIVERY_TARGETS)
    analyzed = loudness.analyze_audio(str(wav))
    assert "delivery_compliance" in analyzed
    json.dumps(analyzed, allow_nan=False)

    # Silence stays JSON-finite and passes nothing.
    sil_wav = _write_stereo_float_wav(sf, tmp_path / "silence.wav", np.zeros((sr, 2)), sr)
    sil_meas = loudness.measure(str(sil_wav))
    json.dumps(sil_meas, allow_nan=False)
    assert sil_meas["delivery_compliance"]["overall_ready_for"] == []


# ---------------------------------------------------------------------------
# 4. Full-Length Balance-Preserving Stems & Vocal Pocket STFT Sibilance
# ---------------------------------------------------------------------------


def test_bounce_stems_full_length_linked_normalization_tail_and_bus_grouping(tmp_path):
    np, sf = _audio()
    sr = 22050

    class _StemBridge:
        def __init__(self) -> None:
            self.soloed: set[int] = set()
            self.muted: set[int] = set()
            self.tracks = [
                {"index": 0, "name": "Master", "is_muted": False, "is_solo": False, "routes": []},
                {"index": 1, "name": "Kick", "is_muted": False, "is_solo": False, "routes": [5]},
                {"index": 2, "name": "Snare", "is_muted": False, "is_solo": False, "routes": [5]},
                {"index": 3, "name": "Pad", "is_muted": False, "is_solo": False, "routes": [0]},
                {"index": 5, "name": "Drum Bus", "is_muted": False, "is_solo": False, "routes": [0]},
            ]

        def call(self, action: str, **p: Any) -> dict[str, Any]:
            if action in ("mixer.list", "mixer.snapshot", "mixer.allTracks"):
                return {"tracks": [dict(t) for t in self.tracks]}
            if action == "channels.all":
                return {"channels": []}
            if action == "transport.state":
                return {"playing": False}
            if action == "mixer.solo":
                tr = int(p["track"])
                if p.get("solo"):
                    self.soloed = {tr}
                else:
                    self.soloed.discard(tr)
                return {"ok": True}
            if action == "mixer.mute":
                tr = int(p["track"])
                if p.get("muted"):
                    self.muted.add(tr)
                else:
                    self.muted.discard(tr)
                return {"ok": True}
            return {"ok": True}

    bridge = _StemBridge()
    capture_durations: list[float] = []

    def _chunked_capture(seconds: float, *, output_path: Path | str | None = None, **_kw: Any) -> dict[str, Any]:
        # Simulate a capture backend that enforces a 60 s single-shot cap so chunked stitching is tested!
        if seconds > 60.0:
            raise ValueError("capture limited to 60s")
        capture_durations.append(seconds)
        out_p = Path(output_path) if output_path is not None else (tmp_path / f"cap_{len(capture_durations)}.wav")
        # Write a fast compact 0.2 s representative tone with distinct amplitudes per active stem!
        n = int(sr * 0.2)
        t = np.arange(n, dtype=np.float64) / sr
        if bridge.soloed:
            active = next(iter(bridge.soloed))
        elif bridge.muted:
            # Topology-preserving mute isolation (e.g. Kick->Drum Bus): pick the unmuted leaf stem.
            unmuted = [i for i in (1, 2, 3, 5) if i not in bridge.muted]
            active = unmuted[0] if unmuted else 0
        else:
            active = 0
        amp = {0: 0.70, 1: 0.63, 2: 0.35, 3: 0.10, 5: 0.63}.get(active, 0.20)
        sig = (amp * np.sin(2.0 * math.pi * 220.0 * t)).astype(np.float32)
        sf.write(str(out_p), np.column_stack([sig, sig]), sr, subtype="PCM_16")
        return {
            "ok": True,
            "path": str(out_p),
            "capture_provenance": {"isolated_to_fl": True, "backend": "wasapi_process"},
        }

    # 1. Full-length 130 s + 5 s tail with normalize_mode="linked" preserves exact Kick-vs-Pad ratio!
    out_dir = tmp_path / "linked_stems"
    res = mix_balance.bounce_live_stems(
        bridge,
        _chunked_capture,
        tracks=[1, 3],
        output_dir=out_dir,
        seconds=130.0,
        tail_seconds=5.0,
        normalize_mode="linked",
        normalize_db=-1.0,
    )
    assert res["ok"] is True
    assert res["tail_seconds"] == 5.0
    assert res["capture_seconds"] == 135.0
    assert res["normalize_mode"] == "linked"
    assert res["linked_stem_gain_db"] is not None
    # 135 s split into 3 chunks (60 + 60 + 15) per stem!
    assert any(d == 60.0 for d in capture_durations) and any(d == 15.0 for d in capture_durations)

    by_tr = {s["track"]: s for s in res["stems"]}
    # Original amplitude ratio Kick (0.63) / Pad (0.10) = 20*log10(6.3) ≈ +15.99 dB.
    kick_pk = by_tr[1]["loudness"]["sample_peak_dbfs"]
    pad_pk = by_tr[3]["loudness"]["sample_peak_dbfs"]
    assert kick_pk == pytest.approx(-1.0, abs=0.15)
    assert (kick_pk - pad_pk) == pytest.approx(20.0 * math.log10(0.63 / 0.10), abs=0.25)

    # 2. normalize_mode="independent" normalizes each stem to -1 dBFS independently.
    res_ind = mix_balance.bounce_live_stems(
        bridge,
        _chunked_capture,
        tracks=[1, 3],
        output_dir=tmp_path / "ind_stems",
        seconds=4.0,
        normalize_mode="independent",
        normalize_db=-1.0,
    )
    ind_by = {s["track"]: s for s in res_ind["stems"]}
    assert ind_by[1]["loudness"]["sample_peak_dbfs"] == pytest.approx(-1.0, abs=0.15)
    assert ind_by[3]["loudness"]["sample_peak_dbfs"] == pytest.approx(-1.0, abs=0.15)

    # 3. group_by_bus=True collapses Kick (1) + Snare (2) -> Drum Bus (5) while keeping Pad (3)!
    res_bus = mix_balance.bounce_live_stems(
        bridge,
        _chunked_capture,
        tracks=[1, 2, 3],
        output_dir=tmp_path / "bus_stems",
        seconds=4.0,
        normalize_mode="none",
        group_by_bus=True,
        include_master=False,
    )
    assert res_bus["group_by_bus"] is True
    bounced_tracks = [s["track"] for s in res_bus["stems"]]
    assert bounced_tracks == [3, 5] or set(bounced_tracks) == {3, 5}
    assert res_bus["bus_groups"]

    # 4. Out-of-range duration (> 480 s) & tail (> 10 s) rejected cleanly.
    with pytest.raises(ValueError, match="480"):
        mix_balance.bounce_live_stems(bridge, _chunked_capture, tracks=[1], output_dir=tmp_path / "bad1", seconds=481.0)
    with pytest.raises(ValueError, match="tail_seconds"):
        mix_balance.bounce_live_stems(bridge, _chunked_capture, tracks=[1], output_dir=tmp_path / "bad2", seconds=4.0, tail_seconds=12.0)


def test_vocal_pocket_converge_uses_stft_sibilance_not_floor_clamp(tmp_path, monkeypatch):
    np, sf = _audio()
    from scipy import signal

    sr = 44100
    t = np.arange(int(sr * 3.0), dtype=np.float64) / sr
    rng = np.random.default_rng(77)

    # Strong 7.5 kHz sibilant vocal bursts so STFT peak ratio clearly detects sibilance (> 0.15).
    body = 0.24 * np.sin(2.0 * math.pi * 260.0 * t)
    sos_sib = signal.butter(4, [7000.0, 8000.0], btype="bandpass", fs=sr, output="sos")
    sib = signal.sosfilt(sos_sib, rng.standard_normal(len(t)))
    sib = sib / max(float(np.sqrt(np.mean(sib * sib))), 1e-9) * 0.22
    bursts = ((t >= 0.3) & (t < 0.6)) | ((t >= 1.3) & (t < 1.6)) | ((t >= 2.2) & (t < 2.5))
    vox = (body + sib * bursts.astype(np.float64)).astype(np.float32)
    vox_wav = _write_stereo_float_wav(sf, tmp_path / "harsh_vox.wav", np.column_stack([vox, vox]), sr)

    class _DummyClient:
        def call(self, action: str, **p: Any) -> dict[str, Any]:
            if action in ("mixer.list", "mixer.allTracks"):
                return {"tracks": [
                    {"index": 0, "name": "Master", "volume_db": 0.0, "is_muted": False, "is_solo": False},
                    {"index": 3, "name": "Lead Vocal", "volume_db": 0.0, "is_muted": False, "is_solo": False},
                    {"index": 4, "name": "Beat Bus", "volume_db": 0.0, "is_muted": False, "is_solo": False},
                ]}
            if action == "channels.all":
                return {"channels": []}
            if action == "mixer.getEQ":
                return {"bands": [{"band": i, "gain_db": 0.0, "freq_hz": 1000.0} for i in range(3)]}
            return {"ok": True}

    tools = _mixer_tools()
    monkeypatch.setattr(mixer_tools, "get_client", lambda: _DummyClient())
    monkeypatch.setattr(mixer_tools.mix_session, "save", lambda *_a, **_kw: {"ok": True})
    monkeypatch.setattr(mixer_tools.mix_session, "automatic_name", lambda p: f"{p}-test")
    monkeypatch.setattr(
        mixer_tools,
        "_compare_masking_impl",
        lambda *_a, **_kw: (
            {
                "ok": True,
                "vocal_audio_path": str(vox_wav),
                "overall_overlap": 0.45,
                "max_overlap_db": 6.0,
                "clashes": [{"band": "Presence", "center_hz": 3000.0, "overlap_db": 6.0}],
                "track_a_rms_db": -16.0,
                "track_b_rms_db": -12.0,
                "bands": [
                    {"band": "Presence", "track_a_db": -18.0, "track_b_db": -14.0},
                    {"band": "Air", "track_a_db": -36.0, "track_b_db": -20.0},
                    {"band": "Mid", "track_a_db": -16.0, "track_b_db": -15.0},
                    {"band": "Low-Mid", "track_a_db": -20.0, "track_b_db": -18.0},
                ],
            },
            None,
        ),
    )
    monkeypatch.setattr(mixer_tools, "_capture_live_section", lambda *_a, **_kw: ({"ok": True, "path": str(vox_wav)}, {}, False))

    res = tools["mixer_converge_mix"](
        mode="vocal_pocket",
        vocal_track=3,
        instrumental_tracks=[4],
        max_iterations=1,
        dry_run=True,
    )
    assert res["ok"] is True
    assert res["sibilance_source"] == "vocal_engine_stft"
    assert res["baseline_sibilance_ratio"] > 0.15
    assert 6500.0 <= res["sibilance_freq_hz"] <= 8500.0


# ---------------------------------------------------------------------------
# 5. Honest Genre-Aware `musical_critique` Calibration
# ---------------------------------------------------------------------------


def test_critique_clipping_mix_capped_and_reference_deficits_penalized():
    np, _sf = _audio()
    from scipy import signal

    sr = 44100
    bpm = 174.0  # DnB tempo
    beat = 60.0 / bpm
    bar = 4.0 * beat
    dur = 8.0 * bar
    n = int(round(dur * sr))
    t = np.arange(n, dtype=np.float64) / sr
    rng = np.random.default_rng(21)

    # Build clean DnB-style groove (quiet 4-bar intro -> loud 4-bar drop) with crisp hits.
    sig_l = np.zeros(n, dtype=np.float64)
    sig_r = np.zeros(n, dtype=np.float64)
    sos_air = signal.butter(3, [6500.0, 14000.0], btype="bandpass", fs=sr, output="sos")
    air_l = signal.sosfilt(sos_air, rng.standard_normal(n))
    air_r = signal.sosfilt(sos_air, rng.standard_normal(n))
    for b in range(8):
        s0 = int(round(b * bar * sr))
        s1 = min(n, int(round((b + 1) * bar * sr)))
        tb = t[s0:s1]
        gain = 0.15 if b < 4 else 0.45
        sub = gain * 0.55 * np.sin(2.0 * math.pi * 65.4064 * tb)
        pad_l = gain * 0.30 * np.sin(2.0 * math.pi * 261.63 * tb) + gain * 0.25 * np.sin(2.0 * math.pi * 329.63 * tb)
        pad_r = gain * 0.30 * np.sin(2.0 * math.pi * 261.63 * tb + 1.2) + gain * 0.25 * np.sin(2.0 * math.pi * 392.00 * tb)
        sig_l[s0:s1] += sub + pad_l + gain * 0.35 * air_l[s0:s1]
        sig_r[s0:s1] += sub + pad_r + gain * 0.35 * air_r[s0:s1]

    # Normalize clean reference to -1.5 dBFS.
    ref_stereo = np.column_stack([sig_l, sig_r])
    ref_stereo *= 10.0 ** (-1.5 / 20.0) / max(float(np.max(np.abs(ref_stereo))), 1e-9)

    # 1. Boost to +5.44 dBFS clipping -> MUST cap overall_score <= 75.0 and flag digital_clipping!
    clip_stereo = ref_stereo * (10.0 ** (5.44 / 20.0) / float(np.max(np.abs(ref_stereo))))
    res_clip = mc.critique_samples(clip_stereo, sr, bpm=bpm, expected_key="C major")
    assert res_clip["headroom"]["is_clipping"] is True
    assert res_clip["headroom"]["peak_dbfs"] == pytest.approx(5.44, abs=0.1)
    assert any(i["category"] == "digital_clipping" and i["severity"] == "high" for i in res_clip["issues"])
    assert res_clip["overall_score"] <= 75.0, f"Clipping mix scored too high: {res_clip['overall_score']}"

    # 2. Dull (-10 dB Air LPF) AND mono-collapsed mix compared against wide bright stereo reference!
    sos_dull = signal.butter(4, 3200.0, btype="lowpass", fs=sr, output="sos")
    mono_dull = signal.sosfiltfilt(sos_dull, 0.5 * (ref_stereo[:, 0] + ref_stereo[:, 1]))
    dull_stereo = np.column_stack([mono_dull, mono_dull])
    res_dull = mc.critique_samples(
        dull_stereo, sr, reference_audio=ref_stereo, reference_sr=sr, bpm=bpm, expected_key="C major",
    )
    assert res_dull["reference_comparison"] is not None
    assert res_dull["reference_comparison"]["air_delta_db"] <= -7.0
    assert res_dull["reference_comparison"]["width_delta"] <= -0.20
    cats = {i["category"] for i in res_dull["issues"]}
    assert "dull_top_end" in cats and "mono_collapse" in cats
    assert res_dull["overall_score"] <= 76.0


def test_critique_fused_sub_drop_with_cutout_and_weak_drop_honesty():
    np, _sf = _audio()
    from scipy import signal

    sr = 22050
    bpm = 128.0
    bar_sec = 4.0 * 60.0 / bpm
    bar_n = int(round(bar_sec * sr))
    rng = np.random.default_rng(55)

    # 1. Real EDM drop: bars 1-4 high-passed loud build (no sub!), 40 dB silence cutout at end of bar 4,
    #    bar 5 enters with massive +28 dB sub drop at similar broadband RMS!
    sos_hp = signal.butter(4, 350.0, btype="highpass", fs=sr, output="sos")
    song = np.zeros(8 * bar_n, dtype=np.float64)
    for b in range(4):
        seg = signal.sosfilt(sos_hp, rng.standard_normal(bar_n))
        seg = seg / max(float(np.sqrt(np.mean(seg * seg))), 1e-9) * 0.25
        if b == 3:
            # 40 dB pre-drop silence cutout on the final beat (last 25% of bar 4)!
            cut0 = int(round(0.75 * bar_n))
            seg[cut0:] *= 0.005
        song[b * bar_n : (b + 1) * bar_n] = seg
    for b in range(4, 8):
        tb = np.arange(bar_n, dtype=np.float64) / sr
        sub = 0.28 * np.sin(2.0 * math.pi * 55.0 * tb)
        top = signal.sosfilt(sos_hp, rng.standard_normal(bar_n))
        top = top / max(float(np.sqrt(np.mean(top * top))), 1e-9) * 0.14
        song[b * bar_n : (b + 1) * bar_n] = sub + top

    arr_edm = mc.analyze_arrangement_and_impact(np.column_stack([song, song]), sr, bpm=bpm)
    assert arr_edm["drop_bar"] == 5, f"Missed EDM drop bar: {arr_edm}"
    assert arr_edm["drop_sub_entry_db"] >= 20.0
    assert arr_edm["drop_cutout_db"] >= 20.0
    assert arr_edm["has_strong_drop"] is True
    assert arr_edm["drop_quieter_than_build"] is False

    # 2. Anti-climactic arrangement: loud rising build (bars 1-4) -> QUIETER drop (bars 5-8)!
    weak = np.zeros(8 * bar_n, dtype=np.float64)
    for b, amp in enumerate((0.18, 0.26, 0.36, 0.48, 0.22, 0.22, 0.22, 0.22)):
        tb = np.arange(bar_n, dtype=np.float64) / sr
        weak[b * bar_n : (b + 1) * bar_n] = amp * np.sin(2.0 * math.pi * 110.0 * tb)
    arr_weak = mc.analyze_arrangement_and_impact(np.column_stack([weak, weak]), sr, bpm=bpm)
    assert arr_weak["drop_quieter_than_build"] is True
    assert arr_weak["has_strong_drop"] is False
    assert any(i["category"] == "weak_drop_impact" for i in arr_weak["issues"])
    assert arr_weak["score"] < 85.0  # NEVER 100.0 when drop is quieter than build!

    # 3. 4-bar flat clip with no strong drop MUST NOT award 100.0!
    flat4 = np.tile(0.25 * np.sin(2.0 * math.pi * 220.0 * np.arange(bar_n) / sr), 4)
    arr_flat4 = mc.analyze_arrangement_and_impact(np.column_stack([flat4, flat4]), sr, bpm=bpm)
    assert arr_flat4["has_strong_drop"] is False
    assert arr_flat4["score"] < 100.0


def test_critique_harmonic_minor_phrygian_and_c2_bass_precision():
    np, _sf = _audio()
    sr = 44100
    bpm = 120.0
    bar_n = int(2.0 * sr)

    # 1. F minor with harmonic minor V chord (C-E-G, containing raised leading tone E!) in bar 3.
    t = np.arange(4 * bar_n, dtype=np.float64) / sr
    chords = np.zeros_like(t)
    # Bar 1: Fm (F4=349.23, Ab4=415.30, C5=523.25)
    # Bar 2: Bbm (Bb3=233.08, Db4=277.18, F4=349.23)
    # Bar 3: C major V chord (C4=261.63, E4=329.63, G4=392.00) -> E is harmonic minor leading tone!
    # Bar 4: Fm
    prog = [
        (349.228, 415.305, 523.251),
        (233.082, 277.183, 349.228),
        (261.626, 329.628, 391.995),
        (349.228, 415.305, 523.251),
    ]
    for b, freqs in enumerate(prog):
        s0, s1 = b * bar_n, (b + 1) * bar_n
        tb = t[s0:s1]
        for f in freqs:
            chords[s0:s1] += 0.22 * np.sin(2.0 * math.pi * f * tb)

    res_hm = mc.analyze_tonal_and_harmonic_clash(np.column_stack([chords, chords]), sr, expected_key="F minor", bpm=bpm)
    assert res_hm["clash_windows"] == [], f"Harmonic minor V (E in F minor) false-flagged: {res_hm}"
    assert "E" in res_hm["tolerated_borrowed_notes"]

    # 2. F minor with Phrygian bII chord (Gb-Bb-Db) in bar 3 -> ZERO high clashes!
    prog_phr = [
        (349.228, 415.305, 523.251),
        (349.228, 415.305, 523.251),
        (369.994, 466.164, 554.365),  # Gb4 - Bb4 - Db5 (bII in F minor)
        (349.228, 415.305, 523.251),
    ]
    phr = np.zeros_like(t)
    for b, freqs in enumerate(prog_phr):
        s0, s1 = b * bar_n, (b + 1) * bar_n
        tb = t[s0:s1]
        for f in freqs:
            phr[s0:s1] += 0.22 * np.sin(2.0 * math.pi * f * tb)
    res_phr = mc.analyze_tonal_and_harmonic_clash(np.column_stack([phr, phr]), sr, expected_key="F minor", bpm=bpm)
    assert not any(i["severity"] == "high" for i in res_phr["issues"]), res_phr["issues"]
    assert res_phr["clash_windows"] == []

    # 3. In-key C2 (65.41 Hz) decaying bass + Fm upper chords must NEVER false-trigger C#!
    c2_bass = np.zeros_like(t)
    for b in range(4):
        s0, s1 = b * bar_n, (b + 1) * bar_n
        tb = np.arange(s1 - s0, dtype=np.float64) / sr
        # Realistic decaying C2 808 with slight 2nd harmonic (C3=130.8 Hz)
        env = np.minimum(1.0, tb / 0.01) * np.exp(-tb * 0.9)
        c2_bass[s0:s1] = (0.55 * np.sin(2.0 * math.pi * 65.4064 * tb) + 0.18 * np.sin(2.0 * math.pi * 130.8128 * tb)) * env
    mix_c2 = chords * 0.35 + c2_bass
    res_c2 = mc.analyze_tonal_and_harmonic_clash(np.column_stack([mix_c2, mix_c2]), sr, expected_key="F minor", bpm=bpm)
    assert res_c2["clash_windows"] == [], f"In-key C2 bass false-triggered clash: {res_c2['clash_windows']}"


def test_critique_recommendations_never_hardcode_insert_track_indices():
    issues = [
        {"severity": "high", "category": "sub_phase_cancellation", "message": "oop", "bar": None, "time_sec": 0.0, "metric": {}},
        {"severity": "medium", "category": "low_end_crowding", "message": "crowd", "bar": None, "time_sec": 0.0, "metric": {}},
        {"severity": "medium", "category": "weak_rhythmic_pulse", "message": "weak", "bar": None, "time_sec": 0.0, "metric": {}},
    ]
    # Without live track_roles -> ZERO hardcoded track: 1 / source_track: 1 / target_track: 2!
    recs = mc._build_recommendations(issues)
    for r in recs:
        args = r.get("args") or {}
        assert args.get("track") != 1, f"Hardcoded track: 1 in {r}"
        assert "source_track" not in args and "target_track" not in args, f"Hardcoded sidechain indices in {r}"
        if r["tool"] in ("mixer_set_stereo_separation", "mixer_setup_sidechain") or (
            r["tool"] == "mixer_apply_intent" and args.get("intent") == "compress_punchy"
        ):
            assert r.get("role") in ("bass", "drums")
            assert "snapshot" in str(r.get("hint", "")).lower()

    # With explicit track_roles -> uses the exact resolved indices!
    recs_live = mc._build_recommendations(issues, track_roles={"kick": 5, "bass": 7, "drums": 10})
    sc_rec = next(r for r in recs_live if r["tool"] == "mixer_setup_sidechain")
    assert sc_rec["args"]["source_track"] == 5 and sc_rec["args"]["target_track"] == 7
    sep_rec = next(r for r in recs_live if r["tool"] == "mixer_set_stereo_separation")
    assert sep_rec["args"]["track"] == 7
    drums_rec = next(r for r in recs_live if r["tool"] == "mixer_apply_intent" and r["args"].get("intent") == "compress_punchy")
    assert drums_rec["args"]["track"] == 10


# ---------------------------------------------------------------------------
# 6. Crate Digger FL Factory Drum Classification & One-Shot BPM Filter
# ---------------------------------------------------------------------------


def test_crate_digger_fl_factory_drum_classification_and_oneshot_bpm_search(tmp_path):
    pack = tmp_path / "FLFactory"
    db = tmp_path / "crate.sqlite3"
    sr = 22050

    def _sine(freq: float, dur: float, decay: float = 1.5) -> list[float]:
        n = int(dur * sr)
        return [0.75 * math.exp(-decay * (i / sr)) * math.sin(2.0 * math.pi * freq * (i / sr)) for i in range(n)]

    def _metallic(dur: float = 0.14) -> list[float]:
        # Mid-rich clangy hit like FL's `Clank CH 1.wav` that fooled acoustic fallback into snare/kick.
        n = int(dur * sr)
        return [
            0.55 * math.exp(-18.0 * (i / sr)) * (
                math.sin(2.0 * math.pi * 820.0 * (i / sr))
                + 0.6 * math.sin(2.0 * math.pi * 1950.0 * (i / sr))
                + 0.4 * math.sin(2.0 * math.pi * 4300.0 * (i / sr))
            )
            for i in range(n)
        ]

    # Put FL factory-named drums inside an "808" / "Legacy" folder to verify stem precedence too!
    _write_pcm16_wav(pack / "808" / "808 CH.wav", _metallic(0.08))
    _write_pcm16_wav(pack / "808" / "808 OH.wav", _metallic(0.28))
    _write_pcm16_wav(pack / "808" / "808 Crash.wav", _metallic(0.45))
    _write_pcm16_wav(pack / "Vintage" / "Clank CH 1.wav", _metallic(0.14))
    _write_pcm16_wav(pack / "808" / "808 Snare.wav", _metallic(0.16))
    _write_pcm16_wav(pack / "808" / "808 Clap.wav", _metallic(0.16))
    _write_pcm16_wav(pack / "808" / "sub_808_Fm.wav", _sine(43.65, 0.9, decay=1.2))
    _write_pcm16_wav(pack / "Kicks" / "Punchy_Kick_01.wav", _sine(65.0, 0.22, decay=10.0))
    _write_pcm16_wav(pack / "Loops" / "Trap_Drum_Loop_140bpm.wav", _sine(110.0, 2.4, decay=0.2))

    idx = sample_library.index_samples(folders=[pack], db_path=db)
    assert idx["ok"] is True and idx["total_indexed"] == 9

    all_rows = sample_library.search_samples(limit=50, db_path=db)["results"]
    cats = {r["filename"]: r["category"] for r in all_rows}
    assert cats["808 CH.wav"] == "hat"
    assert cats["808 OH.wav"] == "hat"
    assert cats["808 Crash.wav"] == "hat"
    assert cats["Clank CH 1.wav"] == "hat"
    assert cats["808 Snare.wav"] == "snare"
    assert cats["808 Clap.wav"] == "clap"
    assert cats["sub_808_Fm.wav"] == "808"
    assert cats["Punchy_Kick_01.wav"] == "kick"
    assert cats["Trap_Drum_Loop_140bpm.wav"] == "loop"

    # Category alias normalization: "hihat" and "hi-hat" -> "hat"
    for alias in ("hihat", "hi-hat", "hi_hat"):
        found_hats = sample_library.search_samples(category=alias, db_path=db)
        hat_names = {r["filename"] for r in found_hats["results"]}
        assert {"808 CH.wav", "808 OH.wav", "808 Crash.wav", "Clank CH 1.wav"}.issubset(hat_names)

    # One-shot BPM filter footgun fixed: category="808", key="Fm", bpm=140 returns sub_808_Fm.wav!
    found_808 = sample_library.search_samples(category="808", key="Fm", bpm=140.0, db_path=db)
    assert [r["filename"] for r in found_808["results"]] == ["sub_808_Fm.wav"]

    # strict_bpm=True excludes untagged one-shots when caller explicitly demands BPM metadata.
    strict_808 = sample_library.search_samples(category="808", key="Fm", bpm=140.0, strict_bpm=True, db_path=db)
    assert strict_808["results"] == []

    # Loop category + BPM still filters strictly to matching BPM loops.
    found_loop = sample_library.search_samples(category="loop", bpm=140.0, db_path=db)
    assert [r["filename"] for r in found_loop["results"]] == ["Trap_Drum_Loop_140bpm.wav"]

    # Genre words in query ("punchy trap kick") return real kicks instead of 0 matches!
    trap_kicks = sample_library.search_samples(query="punchy trap kick", category="kick", bpm=140.0, db_path=db)
    assert [r["filename"] for r in trap_kicks["results"]] == ["Punchy_Kick_01.wav"]

    # Unknown literal pack names STILL return 0 matches (DSP-H9 precision preserved!).
    bogus = sample_library.search_samples(query="nonexistent_xyz_pack", db_path=db)
    assert bogus["returned"] == 0
    bogus_mix = sample_library.search_samples(query="nonexistent_xyz_pack punchy trap kick", db_path=db)
    assert bogus_mix["returned"] == 0
