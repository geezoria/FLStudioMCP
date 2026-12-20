"""Comprehensive tests for Producer Masterpiece Upgrade Wave MP2-5.

Covers:
1. Release-Grade Delivery Check (`loudness.py`): `dc_offset`, `mono_loss_db`, `low_end_mono_loss_db`,
   and strict delivery failure on `+0.12` DC offset and mono phase loss.
2. Peak-Safe Vocals & Clean Signal Flow (`vocal_engine.py`): pulling `+0.79 dBFS` clipping vocals to
   `-1.00 dBFS` with beat bus ratio preservation, strictly subtractive pre-comp cleanup + Band 6
   de-ess (no Maximus no-op slot), post-comp presence/air, calibrated Fruity Limiter `Gain` makeup
   (`+2.0..+4.5 dB`), valid `mixer_set_volume_db` action args, and compact router metadata on
   `plan_acapella_match`.
3. Parallel-Safe Stem Bouncing (`mix_balance.py` & `tools/mixer/_ai_mix.py`): `fx_return_mode`
   (`printed_with_source`, `isolated_wet`, `all`) preventing dry+wet double-print on parallel sends.
4. Mastering `target_lufs` Forwarding & Client-Side EQ Band Validation (`ears_pro`, `tools/mixer/_fx_eq.py`).
5. Honest Musical Critique (`musical_critique/_metrics.py`, `_report.py`, `_harmony_arrangement.py`):
   `+0.4 dBTP` inter-sample true-peak detection, tightened `+0.5..+1.0 dBFS` cap (`<= 75`),
   `-33 dB` mono sub cancellation hard cap (`<= 70`), `streaming_pop` default target & relative
   trim advice, and major-key Pop/R&B modal interchange (`C | E7 | Am | Fm`, `C | Bb | F | C`).
6. Audio AI 2.0 (`stem_transcription.py`, `sample_library.py`): `min9`/`maj9`/`dom9`/`m7b5` chords
   (`F#m9 | Dmaj7 | Bm9 | C#7`), melody-topped `Cmaj7 | Am7 | Dm7 | G7`, 43.65 Hz F1 808 pitch
   detection as `'F'`, and category-aware relevance-floored `search_samples(query="hihat")`.
"""

from __future__ import annotations

import inspect
import json
import math
import struct
import wave
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from fl_studio_mcp import (
    ears_pro,
    loudness,
    mix_balance,
    musical_critique as mc,
    sample_library,
    stem_transcription,
    vocal_engine,
)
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


def _write_stereo_float(sf: Any, path: Path, arr: Any, sr: int) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    sf.write(str(path), arr.astype("float32"), sr, subtype="FLOAT")
    return path


def _write_pcm16_mono(path: Path, samples: list[float], sr: int = 22050) -> Path:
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


def _scale_to_lufs(np: Any, sf: Any, tmp_path: Path, stereo: Any, sr: int, target_lufs: float) -> Any:
    probe = tmp_path / "_lufs_probe.wav"
    _write_stereo_float(sf, probe, stereo, sr)
    cur = float(loudness.measure(str(probe))["integrated_lufs"])
    probe.unlink(missing_ok=True)
    gain = 10.0 ** ((target_lufs - cur) / 20.0)
    return stereo * gain


# ---------------------------------------------------------------------------
# 1. Release-Grade Delivery Check (DC Offset & Mono Loss Enforcement)
# ---------------------------------------------------------------------------


def test_loudness_measure_dc_offset_and_mono_loss_fail_delivery_compliance(tmp_path):
    np, sf = _audio()
    sr = 48000
    # 6 s with verse/chorus dynamic contrast (LRA ~ 5 LU) so clean -14 LUFS master passes Spotify cleanly!
    t = np.arange(int(sr * 6.0), dtype=np.float64) / sr
    dyn_env = np.where(t < 3.0, 0.55, 1.0)
    base = dyn_env * (
        0.55 * np.sin(2.0 * math.pi * 60.0 * t)
        + 0.35 * np.sin(2.0 * math.pi * 440.0 * t)
        + 0.20 * np.sin(2.0 * math.pi * 2200.0 * t)
    )
    clean_stereo = _scale_to_lufs(np, sf, tmp_path, np.column_stack([base, base]), sr, -14.0)

    # 1. Clean -14 LUFS mono-safe zero-DC master passes Spotify/YouTube/Tidal.
    clean_wav = _write_stereo_float(sf, tmp_path / "clean_14.wav", clean_stereo, sr)
    clean_m = loudness.measure(str(clean_wav))
    assert clean_m["dc_offset"] == pytest.approx(0.0, abs=1e-4)
    assert clean_m["mono_loss_db"] == pytest.approx(0.0, abs=0.05)
    assert clean_m["low_end_mono_loss_db"] == pytest.approx(0.0, abs=0.05)
    assert "spotify" in clean_m["delivery_compliance"]["overall_ready_for"]

    # 2. Same -14 LUFS master with +0.12 DC offset MUST report dc_offset ~= 0.12, flag DC issue, and FAIL!
    dc_wav = _write_stereo_float(sf, tmp_path / "dc_14.wav", clean_stereo + 0.12, sr)
    dc_m = loudness.measure(str(dc_wav))
    assert dc_m["dc_offset"] == pytest.approx(0.12, abs=0.003)
    assert dc_m["delivery_compliance"]["overall_ready_for"] == []
    assert any("dc offset" in msg.lower() for msg in dc_m["delivery_compliance"]["issues"])
    for plat_info in dc_m["delivery_compliance"]["platforms"].values():
        assert plat_info["status"] == "fail"

    # Direct delivery_compliance_check(dc_wav) also fails cleanly.
    dc_check = loudness.delivery_compliance_check(str(dc_wav))
    assert dc_check["dc_offset"] == pytest.approx(0.12, abs=0.003)
    assert dc_check["overall_ready_for"] == []
    assert dc_check["platforms"]["spotify"]["status"] == "fail"

    # 3. Stereo mix with phase-inverted 60 Hz sub (<150 Hz) and mono upper mids catches low_end_mono_loss_db!
    sub = 0.45 * np.sin(2.0 * math.pi * 60.0 * t)
    mids = 0.25 * np.sin(2.0 * math.pi * 800.0 * t) + 0.15 * np.sin(2.0 * math.pi * 2400.0 * t)
    oop_sub = _scale_to_lufs(np, sf, tmp_path, np.column_stack([mids + sub, mids - sub]), sr, -14.0)
    oop_wav = _write_stereo_float(sf, tmp_path / "oop_sub.wav", oop_sub, sr)
    oop_m = loudness.measure(str(oop_wav))
    assert oop_m["mono_loss_db"] < -2.0
    assert oop_m["low_end_mono_loss_db"] < -20.0
    assert oop_m["delivery_compliance"]["platforms"]["club_dj"]["status"] == "fail"
    assert oop_m["delivery_compliance"]["overall_ready_for"] == []
    assert any("mono" in msg.lower() for msg in oop_m["delivery_compliance"]["issues"])

    # 4. Mono file and silent file stay clean and JSON-finite.
    mono_wav = _write_stereo_float(sf, tmp_path / "mono.wav", base, sr)
    mono_m = loudness.measure(str(mono_wav))
    assert mono_m["mono_loss_db"] == 0.0
    assert mono_m["dc_offset"] == pytest.approx(0.0, abs=1e-4)
    sil_wav = _write_stereo_float(sf, tmp_path / "sil.wav", np.zeros((sr, 2)), sr)
    sil_m = loudness.measure(str(sil_wav))
    assert sil_m["mono_loss_db"] is None
    assert sil_m["low_end_mono_loss_db"] is None
    json.dumps(sil_m, allow_nan=False)


# ---------------------------------------------------------------------------
# 2. Peak-Safe Vocal Balance, Clean Pre/Post Chain, Makeup Gain & Action Args
# ---------------------------------------------------------------------------


def test_vocal_balance_always_pulls_clipping_vocal_below_minus_1_dbfs_and_clean_args(tmp_path):
    np, sf = _audio()
    sr = 44100
    t = np.arange(int(sr * 3.0), dtype=np.float64) / sr

    # Build a vocal peaking at exactly +0.79 dBFS (1.0952 linear) with moderate RMS,
    # tested against BOTH a loud beat (raw_fader_shift_db > 0) AND a quieter beat (raw_fader_shift_db <= 0)!
    vox_raw = (
        0.55 * np.sin(2.0 * math.pi * 260.0 * t)
        + 0.35 * np.sin(2.0 * math.pi * 2400.0 * t)
        + 0.45 * np.where((t % 0.5) < 0.04, 1.0, 0.0) * np.sin(2.0 * math.pi * 520.0 * t)
    )
    target_peak_lin = 10.0 ** (0.79 / 20.0)
    vox_clip = vox_raw * (target_peak_lin / float(np.max(np.abs(vox_raw))))

    loud_beat = 0.65 * np.sin(2.0 * math.pi * 110.0 * t) + 0.55 * np.sin(2.0 * math.pi * 2400.0 * t)
    med_beat = 0.26 * np.sin(2.0 * math.pi * 110.0 * t) + 0.22 * np.sin(2.0 * math.pi * 2400.0 * t)

    vox_wav = _write_stereo_float(sf, tmp_path / "clip_vox.wav", np.column_stack([vox_clip, vox_clip]), sr)
    loud_beat_wav = _write_stereo_float(sf, tmp_path / "loud_beat.wav", np.column_stack([loud_beat, loud_beat]), sr)
    med_beat_wav = _write_stereo_float(sf, tmp_path / "med_beat.wav", np.column_stack([med_beat, med_beat]), sr)

    # Case A: vocal needs positive boost vs loud beat, yet is clipping at +0.79 dBFS.
    bal_a = vocal_engine.measure_vocal_balance(vox_wav, loud_beat_wav, style="modern_pop")
    assert bal_a["vocal_peak_dbfs"] == pytest.approx(0.79, abs=0.05)
    assert bal_a["available_vocal_headroom_db"] == pytest.approx(-1.79, abs=0.05)
    assert bal_a["recommended_vocal_fader_shift_db"] == pytest.approx(-1.79, abs=0.05)
    assert bal_a["projected_vocal_peak_dbfs"] == pytest.approx(-1.0, abs=0.02)
    assert bal_a["headroom_capped"] is True
    assert bal_a["recommended_beat_fader_shift_db"] < -1.0
    # Ratio preservation: vocal_shift - beat_shift == raw_fader_shift_db!
    net_a = bal_a["recommended_vocal_fader_shift_db"] - bal_a["recommended_beat_fader_shift_db"]
    assert net_a == pytest.approx(bal_a["uncapped_vocal_fader_shift_db"], abs=0.05)

    # Case B: vocal is already slightly louder than beat (raw_fader_shift_db <= 0, e.g. -0.5 dB),
    # STILL MUST pull vocal down by -1.79 dB to -1.00 dBFS (never leave it clipping at +0.29 dBFS)!
    bal_b = vocal_engine.measure_vocal_balance(vox_wav, med_beat_wav, style="modern_pop")
    assert bal_b["uncapped_vocal_fader_shift_db"] <= 0.0
    assert bal_b["projected_vocal_peak_dbfs"] <= -1.0 + 0.02
    assert bal_b["recommended_vocal_fader_shift_db"] <= bal_b["available_vocal_headroom_db"] + 0.02

    # P2 #9: NEVER emit invalid `"delta_db"` inside `args` of `mixer_set_volume_db`!
    vol_acts_unknown = [a for a in bal_a["recommended_actions"] if a["tool"] == "mixer_set_volume_db"]
    assert len(vol_acts_unknown) == 2
    for act in vol_acts_unknown:
        assert "delta_db" not in act["args"], f"Invalid delta_db inside args: {act}"
        assert "delta_db" in act and isinstance(act["delta_db"], float)
        assert "note" in act and "absolute" in act["note"].lower()

    # When current track dB is supplied, emit exact absolute `"db"` inside `args`!
    bal_abs = vocal_engine.measure_vocal_balance(
        vox_wav, loud_beat_wav, style="modern_pop", current_vocal_db=-2.0, current_beat_db=-1.0,
    )
    vox_act = next(a for a in bal_abs["recommended_actions"] if a["target"] == "vocal_track")
    beat_act = next(a for a in bal_abs["recommended_actions"] if a["target"] == "beat_bus" and a["tool"] == "mixer_set_volume_db")
    assert "delta_db" not in vox_act["args"]
    assert vox_act["args"]["db"] == pytest.approx(-2.0 + bal_abs["recommended_vocal_fader_shift_db"], abs=0.05)
    assert "delta_db" not in beat_act["args"]
    assert beat_act["args"]["db"] == pytest.approx(-1.0 + bal_abs["recommended_beat_fader_shift_db"], abs=0.05)


def test_vocal_chain_pre_comp_deess_post_comp_tone_no_maximus_slot_and_limiter_makeup():
    for label, metrics in (
        (
            "moderate",
            {
                "sibilance_peak_hz": 7450.0,
                "sibilance_severity": "moderate",
                "crest_db": 15.5,
                "de_esser": {"center_hz": 7450.0, "cut_db": -3.2, "q": 2.9},
                "compressor": {"threshold_db": -22.5, "ratio": 4.2, "attack_ms": 9.0, "release_ms": 80.0, "target_gain_reduction_db": 5.5},
            },
        ),
        (
            "severe",
            {
                "sibilance_peak_hz": 6850.0,
                "sibilance_severity": "severe",
                "crest_db": 17.0,
                "de_esser": {"center_hz": 6850.0, "cut_db": -5.8, "q": 3.2},
                "compressor": {"threshold_db": -24.0, "ratio": 5.0, "attack_ms": 7.0, "release_ms": 70.0, "target_gain_reduction_db": 7.5},
            },
        ),
    ):
        plan = vocal_engine.plan_vocal_chain(
            style="modern_pop", key="F#", scale="minor", pitch_correction=True, sibilance_metrics=metrics,
        )
        assert plan["ok"] is True
        assert plan["slot_count"] <= 4
        # NEVER emit an un-automatable Maximus slot in chain!
        assert all(st["plugin"] != "Maximus" for st in plan["chain"]), (label, plan["chain"])

        by_role = {st["role"]: st for st in plan["chain"]}
        cleanup = by_role["cleanup_eq"]
        comp = by_role["compressor"]
        post = by_role["de_esser"]

        # Exact signal-flow order: Pitcher -> Cleanup EQ (pre-comp) -> Compressor -> Post-Comp Tone/De-Ess EQ
        assert cleanup["order"] < comp["order"] < post["order"]

        # Stage 1 cleanup_eq is strictly subtractive (HPF + de-mud + surgical narrow Band 6 de-ess, NO presence/air!)
        assert cleanup["plugin"] == "Fruity Parametric EQ 2"
        assert "Band 1 freq" in cleanup["params"]
        assert "Band 3 level" in cleanup["params"]
        assert "Band 6 freq" in cleanup["params"] and "Band 6 width" in cleanup["params"]
        assert float(cleanup["params"]["Band 6 level"].split()[0]) < 0.0
        assert "Band 5 level" not in cleanup["params"]
        assert "Band 7 level" not in cleanup["params"]

        # Stage 2 Fruity Limiter sets calibrated Gain makeup (+2.0..+4.5 dB) into -1.0 dB ceiling!
        assert comp["plugin"] == "Fruity Limiter"
        assert "Gain" in comp["params"]
        gain_val = float(comp["params"]["Gain"].split()[0])
        assert 2.0 <= gain_val <= 4.5
        assert comp["settings"]["makeup_gain_db"] == pytest.approx(gain_val, abs=0.01)
        assert comp["params"]["Limiter ceiling"] == "-1 dB"

        # Stage 3 post-comp PEQ2 places Presence & Air AFTER compression + post-comp Band 6 polish!
        assert post["plugin"] == "Fruity Parametric EQ 2"
        assert post["best_effort"] is False
        assert "Band 5 level" in post["params"] and float(post["params"]["Band 5 level"].split()[0]) > 0.0
        assert "Band 7 level" in post["params"] and float(post["params"]["Band 7 level"].split()[0]) > 0.0
        assert "Band 6 width" in post["params"]
        pre_cut = float(cleanup["params"]["Band 6 level"].split()[0])
        post_cut = float(post["params"]["Band 6 level"].split()[0])
        assert (pre_cut + post_cut) == pytest.approx(metrics["de_esser"]["cut_db"], abs=0.05)

        if label == "severe":
            # Maximus surfaced ONLY as an optional manual advisory!
            assert post["optional_manual_advisory"]["plugin"] == "Maximus"
            assert post["optional_manual_advisory"]["manual_only"] is True
            assert plan.get("manual_advisories")

    # Higher GR yields higher makeup gain than gentle compression.
    gentle = vocal_engine.plan_vocal_chain(
        style="airy_rnb",
        pitch_correction=False,
        sibilance_metrics={"compressor": {"threshold_db": -16.0, "ratio": 2.2, "target_gain_reduction_db": 2.0}},
    )
    heavy = vocal_engine.plan_vocal_chain(
        style="aggressive_trap",
        pitch_correction=False,
        sibilance_metrics={"compressor": {"threshold_db": -26.0, "ratio": 5.5, "target_gain_reduction_db": 8.0}},
    )
    g_gain = next(s for s in gentle["chain"] if s["role"] == "compressor")["settings"]["makeup_gain_db"]
    h_gain = next(s for s in heavy["chain"] if s["role"] == "compressor")["settings"]["makeup_gain_db"]
    assert 2.0 <= g_gain < h_gain <= 4.5


def test_acapella_match_emits_compact_router_and_router_action(monkeypatch, tmp_path):
    from fl_studio_mcp import audio_analysis

    fake_path = tmp_path / "acap.wav"
    fake_path.write_bytes(b"")
    monkeypatch.setattr(
        audio_analysis,
        "analyze_audio",
        lambda *a, **kw: SimpleNamespace(
            tempo_bpm=142.0, key_root="F#", key_scale="minor", key_confidence=0.91, duration_sec=16.0, loudness_db=-13.0,
        ),
    )
    plan = vocal_engine.plan_acapella_match(fake_path, project_bpm=138.0, project_key="A", project_scale="minor")
    by_tool = {t["tool"]: t for t in plan["recommended_tools"]}
    assert by_tool["transport_set_tempo"]["router"] == "fl_transport"
    assert by_tool["transport_set_tempo"]["router_action"] == "set_tempo"
    assert by_tool["piano_roll_transpose"]["router"] == "fl_piano_roll"
    assert by_tool["piano_roll_transpose"]["router_action"] == "transpose"


# ---------------------------------------------------------------------------
# 3. Parallel-Safe Stem Bouncing (`fx_return_mode`)
# ---------------------------------------------------------------------------


def test_bounce_live_stems_parallel_fx_return_modes_and_tool_signature(tmp_path, monkeypatch):
    np, sf = _audio()
    monkeypatch.setattr(mix_balance, "_PLAY_SETTLE_SEC", 0.0)
    sr = 22050
    t = np.arange(int(sr * 0.4), dtype=np.float64) / sr

    # Realistic routing graph:
    #   Kick (1) & Snare (2) -> Drum Bus (5) -> Master (0)
    #   Lead Vocal (3) -> Master (0) AND parallel send to Vox Reverb (10)
    #   Vox Reverb (10) -> Master (0)
    class _ParallelMixBridge:
        def __init__(self) -> None:
            self.tracks: dict[int, dict[str, Any]] = {
                0: {"index": 0, "name": "Master", "is_muted": False, "is_solo": False, "sends": []},
                1: {"index": 1, "name": "Kick", "is_muted": False, "is_solo": False, "sends": [5], "master_send_level": 0.0},
                2: {"index": 2, "name": "Snare", "is_muted": False, "is_solo": False, "sends": [5], "master_send_level": 0.0},
                3: {"index": 3, "name": "Lead Vocal", "is_muted": False, "is_solo": False, "sends": [0, 10], "master_send_level": 0.8, "send_levels": {0: 0.8, 10: 0.35}},
                5: {"index": 5, "name": "Drum Bus", "is_muted": False, "is_solo": False, "sends": [0], "master_send_level": 0.8},
                10: {"index": 10, "name": "Vox Reverb", "is_muted": False, "is_solo": False, "sends": [0], "master_send_level": 0.8},
            }
            self.channels = [
                {"index": 0, "name": "Kick", "fx_track": 1},
                {"index": 1, "name": "Snare", "fx_track": 2},
                {"index": 2, "name": "Lead Vocal", "fx_track": 3},
            ]
            self.send_level_calls: list[dict[str, Any]] = []

        def call(self, action: str, **p: Any) -> dict[str, Any]:
            if action == "mixer.allTracks":
                return {"tracks": [dict(self.tracks[i]) for i in sorted(self.tracks)]}
            if action == "channels.all":
                return {"channels": list(self.channels)}
            if action == "mixer.mute":
                self.tracks[int(p["track"])]["is_muted"] = bool(p["muted"])
                return {"ok": True}
            if action == "mixer.solo":
                tr = int(p["track"])
                want = bool(p["solo"])
                self.tracks[tr]["is_solo"] = want
                if want:
                    for idx, row in self.tracks.items():
                        if idx != 0:
                            row["is_muted"] = idx != tr
                else:
                    for idx, row in self.tracks.items():
                        row["is_muted"] = False
                        row["is_solo"] = False
                return {"ok": True}
            if action == "mixer.setSendLevel":
                src = int(p["src_track"])
                dst = int(p["dst_track"])
                lvl = float(p["level"])
                self.send_level_calls.append({"src": src, "dst": dst, "level": lvl})
                self.tracks[src].setdefault("send_levels", {})[dst] = lvl
                if dst == 0:
                    self.tracks[src]["master_send_level"] = lvl
                return {"ok": True, "src": src, "dst": dst, "level": lvl}
            if action == "transport.status":
                return {"is_playing": False, "is_recording": False, "position_ticks": 0, "loop_mode": "song"}
            return {"ok": True}

    # Exact linear mixer simulation so we can SUM bounced WAVs and verify ZERO +6 dB double-print!
    sig_kick = 0.20 * np.sin(2.0 * math.pi * 70.0 * t)
    sig_snare = 0.14 * np.sin(2.0 * math.pi * 220.0 * t)
    sig_vox_dry = 0.30 * np.sin(2.0 * math.pi * 440.0 * t)
    sig_vox_wet = 0.12 * np.sin(2.0 * math.pi * 880.0 * t)  # distinct wet reverb frequency

    def _make_capture(bridge: _ParallelMixBridge):
        def _capture(seconds: float, *, output_path: Path | str | None = None, **_kw: Any) -> dict[str, Any]:
            out = np.zeros_like(t)
            # Drum bus (5) receives Kick (1) + Snare (2)
            if not bridge.tracks[5]["is_muted"]:
                if not bridge.tracks[1]["is_muted"]:
                    out += sig_kick
                if not bridge.tracks[2]["is_muted"]:
                    out += sig_snare
            # Lead Vocal (3) sends direct to Master scaled by master_send_level AND to Reverb (10)
            if not bridge.tracks[3]["is_muted"]:
                m_lvl = float(bridge.tracks[3].get("master_send_level", 0.8))
                if m_lvl > 1e-6:
                    out += sig_vox_dry * (m_lvl / 0.8)
                if not bridge.tracks[10]["is_muted"]:
                    out += sig_vox_wet
            p = Path(output_path) if output_path is not None else tmp_path / "cap.wav"
            sf.write(str(p), np.column_stack([out, out]).astype(np.float32), sr, subtype="FLOAT")
            return {
                "ok": True,
                "path": str(p),
                "sample_rate": sr,
                "channels": 2,
                "seconds": 0.4,
                "silent_capture": False,
                "capture_provenance": {"isolated_to_fl": True},
            }

        return _capture

    # 1. fx_return_mode="printed_with_source" (default): skips duplicate Vox Reverb (10), sum == exact Master!
    b1 = _ParallelMixBridge()
    r1 = mix_balance.bounce_live_stems(
        b1, _make_capture(b1), output_dir=tmp_path / "stems_pws",
        seconds=1.0, group_by_bus=True, include_master=True, normalize_mode="none",
    )
    assert r1["ok"] is True
    assert r1["fx_return_mode"] == "printed_with_source"
    assert [s["track"] for s in r1["stems"]] == [0, 3, 5]
    assert [sp["track"] for sp in r1["skipped_parallel_returns"]] == [10]
    manifest1 = json.loads(Path(r1["manifest_path"]).read_text(encoding="utf-8"))
    assert [sp["track"] for sp in manifest1["skipped_parallel_returns"]] == [10]

    master_arr, _ = sf.read(str(tmp_path / "stems_pws" / "0_Master.wav"), dtype="float64")
    vox_arr, _ = sf.read(str(tmp_path / "stems_pws" / "3_Lead_Vocal.wav"), dtype="float64")
    drum_arr, _ = sf.read(str(tmp_path / "stems_pws" / "5_Drum_Bus.wav"), dtype="float64")
    assert np.allclose(vox_arr + drum_arr, master_arr, atol=1e-4)

    # 2. fx_return_mode="isolated_wet": prints dry Vocal (3) + Drum Bus (5) + pure wet Reverb (10);
    #    sum of ALL 3 stems STILL equals exact Master, and 3->0 send is restored afterward!
    b2 = _ParallelMixBridge()
    r2 = mix_balance.bounce_live_stems(
        b2, _make_capture(b2), output_dir=tmp_path / "stems_wet",
        seconds=1.0, group_by_bus=True, fx_return_mode="isolated_wet", include_master=True, normalize_mode="none",
    )
    assert r2["ok"] is True
    assert [s["track"] for s in r2["stems"]] == [0, 3, 5, 10]
    assert b2.tracks[3]["master_send_level"] == pytest.approx(0.8)  # unconditionally restored!
    assert any(c["src"] == 3 and c["dst"] == 0 and c["level"] == 0.0 for c in b2.send_level_calls)
    assert any(c["src"] == 3 and c["dst"] == 0 and c["level"] == pytest.approx(0.8) for c in b2.send_level_calls)

    m2, _ = sf.read(str(tmp_path / "stems_wet" / "0_Master.wav"), dtype="float64")
    v2, _ = sf.read(str(tmp_path / "stems_wet" / "3_Lead_Vocal.wav"), dtype="float64")
    d2, _ = sf.read(str(tmp_path / "stems_wet" / "5_Drum_Bus.wav"), dtype="float64")
    w2, _ = sf.read(str(tmp_path / "stems_wet" / "10_Vox_Reverb.wav"), dtype="float64")
    assert np.allclose(v2[:, 0], sig_vox_dry, atol=1e-4)  # dry vocal only!
    assert np.allclose(w2[:, 0], sig_vox_wet, atol=1e-4)  # isolated wet reverb only!
    assert np.allclose(v2 + d2 + w2, m2, atol=1e-4)       # exact Master reconstruction!

    # Error during isolated_wet pass STILL restores feeder->Master direct send in finally!
    b_err = _ParallelMixBridge()
    def _boom_on_wet(*a: Any, **kw: Any) -> dict[str, Any]:
        if b_err.tracks[3]["master_send_level"] == 0.0:
            raise RuntimeError("capture crashed on wet pass")
        return _make_capture(b_err)(*a, **kw)

    with pytest.raises(RuntimeError, match="capture crashed on wet pass"):
        mix_balance.bounce_live_stems(
            b_err, _boom_on_wet, output_dir=tmp_path / "stems_err",
            seconds=1.0, group_by_bus=True, fx_return_mode="isolated_wet", include_master=False,
        )
    assert b_err.tracks[3]["master_send_level"] == pytest.approx(0.8)

    # 3. fx_return_mode="all": preserves legacy print-every-bus behavior.
    b3 = _ParallelMixBridge()
    r3 = mix_balance.bounce_live_stems(
        b3, _make_capture(b3), output_dir=tmp_path / "stems_all",
        seconds=1.0, group_by_bus=True, fx_return_mode="all", include_master=False, normalize_mode="none",
    )
    assert [s["track"] for s in r3["stems"]] == [3, 5, 10]
    assert b3.send_level_calls == []

    # 4. MCP tool `mixer_bounce_stems` exposes `fx_return_mode` defaulting to `"printed_with_source"`.
    tools = _mixer_tools()
    sig = inspect.signature(tools["mixer_bounce_stems"])
    assert sig.parameters["fx_return_mode"].default == "printed_with_source"

    with pytest.raises(ValueError, match="fx_return_mode"):
        mix_balance.bounce_live_stems(
            b3, _make_capture(b3), output_dir=tmp_path / "stems_bad_mode",
            seconds=1.0, group_by_bus=True, fx_return_mode="invalid",  # type: ignore[arg-type]
        )


# ---------------------------------------------------------------------------
# 4. EQ2 Mastering `target_lufs` Forwarding & Client-Side EQ `band` Validation
# ---------------------------------------------------------------------------


def test_converge_eq2_master_forwards_target_lufs_and_set_eq_band_validates_band(tmp_path, monkeypatch):
    np, sf = _audio()
    sr = 48000
    t = np.arange(int(sr * 2.0), dtype=np.float64) / sr
    mix = 0.25 * np.sin(2.0 * math.pi * 120.0 * t) + 0.15 * np.sin(2.0 * math.pi * 1200.0 * t)
    mix_wav = _write_stereo_float(sf, tmp_path / "mix.wav", np.column_stack([mix, mix]), sr)

    seen_lufs: list[float | None] = []
    orig_plan = ears_pro.plan_eq2_limiter_iteration

    def _spy_plan(*a: Any, **kw: Any) -> dict[str, Any]:
        seen_lufs.append(kw.get("target_lufs"))
        return orig_plan(*a, **kw)

    monkeypatch.setattr(ears_pro, "plan_eq2_limiter_iteration", _spy_plan)
    monkeypatch.setattr(
        ears_pro,
        "read_eq2_limiter_state_live",
        lambda _b, _t: {"current_bands": None, "current_limiter_ceiling_db": -1.0, "readback": {}},
    )
    monkeypatch.setattr(
        ears_pro,
        "apply_eq2_plan_live",
        lambda *a, **kw: {"ok": True, "applied": True, "applied_edits": [], "width_applied": True},
    )

    conv = ears_pro.converge_eq2_master(
        object(),
        lambda: str(mix_wav),
        "streaming_pop",
        max_iterations=2,
        target_lufs=-10.5,
        save_checkpoint_fn=lambda _n: None,
        restore_checkpoint_fn=lambda _n: {"ok": True},
    )
    assert conv["ok"] is True
    assert seen_lufs and all(v == -10.5 for v in seen_lufs)

    with pytest.raises(ValueError, match="target_lufs"):
        ears_pro.converge_eq2_master(object(), lambda: str(mix_wav), "streaming_pop", target_lufs=-50.0)

    # Also verify `mixer_fit_eq2_master(..., max_iterations=2, target_lufs=-11.2)` forwards `target_lufs`!
    forwarded: list[dict[str, Any]] = []
    monkeypatch.setattr(
        ears_pro,
        "converge_eq2_master",
        lambda *a, **kw: forwarded.append(dict(kw)) or {"ok": True, "best_iteration": 0, "iterations": []},
    )
    monkeypatch.setattr(mixer_tools, "get_client", lambda: object())
    tools = _mixer_tools()
    res_fit = tools["mixer_fit_eq2_master"](
        audio_path=str(mix_wav), target="streaming_pop", apply=True, max_iterations=2, target_lufs=-11.2,
    )
    assert res_fit["ok"] is True
    assert forwarded and forwarded[0]["target_lufs"] == -11.2

    # UX P1 #8: `mixer_set_eq_band` rejects band=99 and band=-1 client-side without touching FL!
    monkeypatch.setattr(mixer_tools, "get_client", lambda: pytest.fail("Bridge must not be called for invalid band"))
    for bad_band in (99, -1, 3):
        with pytest.raises(ValueError, match="band"):
            tools["mixer_set_eq_band"](track=0, band=bad_band, gain_db=2.0)

    # Verify Field(ge=0, le=2) metadata is present on `band` annotation for MCP/Pydantic schema validation.
    from typing import get_args, get_type_hints
    from pydantic import TypeAdapter, ValidationError

    hints = get_type_hints(tools["mixer_set_eq_band"], include_extras=True)
    band_ann = hints["band"]
    adapter = TypeAdapter(band_ann)
    assert adapter.validate_python(0) == 0
    assert adapter.validate_python(2) == 2
    with pytest.raises(ValidationError):
        adapter.validate_python(99)
    with pytest.raises(ValidationError):
        adapter.validate_python(-1)
    assert any(getattr(m, "metadata", None) for m in get_args(band_ann)[1:])


# ---------------------------------------------------------------------------
# 5. Honest Musical Critique (True-Peak Overs, Mono Sub Cap <= 70, Modal Interchange)
# ---------------------------------------------------------------------------


def test_musical_critique_intersample_true_peak_cap_mono_sub_cap_and_recommendations():
    np, _sf = _audio()
    sr = 48000

    # 1. +0.4 dBTP inter-sample true-peak over while sample peak is well below 0 dBFS (~ -2.6 dBFS)!
    #    fs/4 sine at 45° phase has sample peak = amp * 0.7071 and true peak = amp!
    from fl_studio_mcp.musical_critique._metrics import measure_clipping_and_headroom

    n = np.arange(sr * 2, dtype=np.float64)
    amp_04 = 10.0 ** (0.4 / 20.0)
    isp_sig = amp_04 * np.sin(2.0 * math.pi * n / 4.0 + math.pi / 4.0)
    isp_stereo = np.column_stack([isp_sig, isp_sig])
    hr = measure_clipping_and_headroom(isp_stereo, sr)
    assert hr["peak_dbfs"] < -2.0
    assert hr["true_peak_dbtp"] == pytest.approx(0.4, abs=0.15)
    assert hr["is_clipping"] is True
    assert any(i["category"] == "digital_clipping" and i["metric"].get("intersample_overs") for i in hr["issues"])
    res_isp = mc.critique_samples(isp_stereo, sr)
    assert res_isp["headroom"]["is_clipping"] is True
    assert res_isp["headroom"]["true_peak_dbtp"] == pytest.approx(0.4, abs=0.15)
    assert any(i["category"] == "digital_clipping" for i in res_isp["issues"])

    # 2. Tightened +0.5..+1.0 dBFS clipping cap: +0.75 dBFS caps <= 75.0 (down from old 82.0)!
    t = np.arange(sr * 2, dtype=np.float64) / sr
    hot = (10.0 ** (0.75 / 20.0)) * np.sin(2.0 * math.pi * 440.0 * t)
    hr_hot = measure_clipping_and_headroom(np.column_stack([hot, hot]), sr)
    assert hr_hot["score_cap"] <= 75.0
    res_hot = mc.critique_samples(np.column_stack([hot, hot]), sr, audio_path="mix.wav")
    assert res_hot["overall_score"] <= 75.0

    # Recommendations when genre=None: default mastering target is "streaming_pop" (NOT "modern_trap")
    # and NO hardcoded absolute `db: -3.0` on Master!
    recs = res_hot["recommendations"]
    eq_rec = next(r for r in recs if r["tool"] == "mixer_fit_eq2_master")
    assert eq_rec["args"]["target"] == "streaming_pop"
    assert not any(r["tool"] == "mixer_set_volume_db" and r["args"].get("db") == -3.0 for r in recs)
    gs_rec = next(r for r in recs if r["tool"] == "mixer_gain_stage")
    assert gs_rec["trim_db"] < -1.0

    # 3. Total mono sub cancellation (-33 dB+ mono loss) on an otherwise clean song MUST cap <= 70.0!
    dur = 8.0
    t8 = np.arange(int(sr * dur), dtype=np.float64) / sr
    sub_60 = 0.35 * np.sin(2.0 * math.pi * 60.0 * t8)
    # Clean C-major harmony + crisp quantized beat + dynamic intro->drop so all other sub-scores stay high!
    env_arr = np.where(t8 < 4.0, 0.35, 1.0)
    chords = env_arr * (
        0.18 * np.sin(2.0 * math.pi * 261.63 * t8)
        + 0.18 * np.sin(2.0 * math.pi * 329.63 * t8)
        + 0.18 * np.sin(2.0 * math.pi * 392.00 * t8)
    )
    oop_mix = np.column_stack([chords + env_arr * sub_60, chords - env_arr * sub_60])
    res_oop = mc.critique_samples(oop_mix, sr, bpm=120.0, expected_key="C major")
    assert res_oop["low_end"]["sub_correlation"] < -0.9
    assert res_oop["low_end"]["mono_loss_db"] < -30.0
    assert res_oop["overall_score"] <= 70.0, f"Mono sub cancellation scored too high: {res_oop['overall_score']}"


def test_musical_critique_major_modal_interchange_c_e7_am_fm_zero_false_clashes():
    np, _sf = _audio()
    sr = 44100
    bpm = 120.0
    bar_n = int(2.0 * sr)

    def _synth_prog(chords_hz: list[tuple[float, ...]]) -> Any:
        out = np.zeros(len(chords_hz) * bar_n, dtype=np.float64)
        for bi, freqs in enumerate(chords_hz):
            s0, s1 = bi * bar_n, (bi + 1) * bar_n
            tb = np.arange(s1 - s0, dtype=np.float64) / sr
            for f in freqs:
                out[s0:s1] += 0.18 * np.sin(2.0 * math.pi * f * tb)
        return np.column_stack([out, out])

    # C | E7 | Am | Fm in C major (E7 has G# = #5, Fm has Ab = b6) -> ZERO false tonal clashes!
    prog_c_e7_am_fm = [
        (261.626, 329.628, 391.995),          # C
        (164.814, 207.652, 246.942, 293.665), # E7 (G#3 = 207.65 Hz)
        (220.000, 261.626, 329.628),          # Am
        (174.614, 207.652, 261.626),          # Fm (Ab3 = 207.65 Hz)
    ]
    res = mc.analyze_tonal_and_harmonic_clash(_synth_prog(prog_c_e7_am_fm), sr, expected_key="C major", bpm=bpm)
    assert res["clash_windows"] == [], f"False tonal clash on C | E7 | Am | Fm: {res['clash_windows']}"
    assert not any(i["category"] == "tonal_clash" for i in res["issues"])

    # C | Bb | F | C (bVII modal interchange) -> ZERO false tonal clashes!
    prog_bvii = [
        (261.626, 329.628, 391.995), # C
        (233.082, 293.665, 349.228), # Bb (bVII)
        (174.614, 220.000, 261.626), # F
        (261.626, 329.628, 391.995), # C
    ]
    res_bvii = mc.analyze_tonal_and_harmonic_clash(_synth_prog(prog_bvii), sr, expected_key="C major", bpm=bpm)
    assert res_bvii["clash_windows"] == []


# ---------------------------------------------------------------------------
# 6. Stem Transcription 9th Chords & Melody-Topped Progression Accuracy
# ---------------------------------------------------------------------------


def test_transcribe_chords_9ths_and_melody_topped_progression(tmp_path):
    np, sf = _audio()
    sr = 22050
    bpm = 120.0
    bar_n = int(2.0 * sr)

    def _midi_hz(m: int) -> float:
        return 440.0 * (2.0 ** ((m - 69) / 12.0))

    # 1. Neo-soul / R&B 9th progression: F#m9 | Dmaj7 | Bm9 | C#7
    prog_9th = [
        (42, 57, 61, 64, 68),  # F#m9 (F#2 bass + A3, C#4, E4, G#4)
        (50, 57, 61, 66),      # Dmaj7 (D3 bass + A3, C#4, F#4)
        (47, 50, 54, 57, 61),  # Bm9 (B2 bass + D3, F#3, A3, C#4)
        (49, 53, 56, 59),      # C#7 (C#3 bass + F3, G#3, B3)
    ]
    sig9 = np.zeros(4 * bar_n, dtype=np.float64)
    for bi, midis in enumerate(prog_9th):
        s0, s1 = bi * bar_n, (bi + 1) * bar_n
        tb = np.arange(s1 - s0, dtype=np.float64) / sr
        for idx_m, m in enumerate(midis):
            amp = 0.24 if idx_m == 0 else 0.16
            f0 = _midi_hz(m)
            sig9[s0:s1] += amp * (np.sin(2.0 * math.pi * f0 * tb) + 0.15 * np.sin(4.0 * math.pi * f0 * tb))
    wav9 = _write_stereo_float(sf, tmp_path / "prog_9th.wav", np.column_stack([sig9, sig9]), sr)
    tx9 = stem_transcription.transcribe_harmonic_stem(wav9, bpm=bpm, beats_per_chord=4.0, extract_melody=False)
    assert tx9["ok"] is True
    assert [(c["root"], c["quality"]) for c in tx9["chords"]] == [
        ("F#", "min9"), ("D", "maj7"), ("B", "min9"), ("C#", "dom7"),
    ]
    assert tx9["progression_summary"] == "F#m9 | Dmaj7 | Bm9 | C#7"

    # 2. Cmaj7 | Am7 | Dm7 | G7 WITH a bright top vocal/lead melody (> 900 Hz, including non-chord tones!)
    prog_pop = [
        (48, 52, 55, 59),  # Cmaj7
        (45, 52, 55, 60),  # Am7
        (50, 53, 57, 60),  # Dm7
        (43, 50, 53, 59),  # G7
    ]
    # Top lead melody playing > 900 Hz (Bb5/C6/D6/E6/F6/G6 passing tones above the chords!)
    melody_by_bar = [
        (84, 86, 88, 89),  # C6, D6, E6, F6 over Cmaj7
        (88, 86, 84, 83),  # E6, D6, C6, B5 over Am7
        (86, 88, 89, 91),  # D6, E6, F6, G6 over Dm7
        (91, 89, 88, 86),  # G6, F6, E6, D6 over G7
    ]
    sig_mel = np.zeros(4 * bar_n, dtype=np.float64)
    beat_n = bar_n // 4
    for bi, (ch_midis, mel_midis) in enumerate(zip(prog_pop, melody_by_bar)):
        s0, s1 = bi * bar_n, (bi + 1) * bar_n
        tb = np.arange(s1 - s0, dtype=np.float64) / sr
        for idx_m, m in enumerate(ch_midis):
            amp = 0.22 if idx_m == 0 else 0.16
            sig_mel[s0:s1] += amp * np.sin(2.0 * math.pi * _midi_hz(m) * tb)
        for q, mm in enumerate(mel_midis):
            q0, q1 = s0 + q * beat_n, s0 + (q + 1) * beat_n
            tq = np.arange(q1 - q0, dtype=np.float64) / sr
            sig_mel[q0:q1] += 0.30 * np.sin(2.0 * math.pi * _midi_hz(mm) * tq)
    wav_mel = _write_stereo_float(sf, tmp_path / "melody_chords.wav", np.column_stack([sig_mel, sig_mel]), sr)
    tx_mel = stem_transcription.transcribe_harmonic_stem(wav_mel, bpm=bpm, beats_per_chord=4.0, extract_melody=False)
    assert tx_mel["ok"] is True
    assert [(c["root"], c["quality"]) for c in tx_mel["chords"]] == [
        ("C", "maj7"), ("A", "min7"), ("D", "min7"), ("G", "dom7"),
    ]
    assert tx_mel["progression_summary"] == "Cmaj7 | Am7 | Dm7 | G7"

    # 3. Also verify maj9, dom9, and m7b5 templates are present and recognized!
    extra = [
        (48, 52, 55, 59, 62),  # Cmaj9
        (43, 47, 50, 53, 57),  # G9
        (47, 50, 53, 57),      # Bm7b5
    ]
    sig_ext = np.zeros(3 * bar_n, dtype=np.float64)
    for bi, midis in enumerate(extra):
        s0, s1 = bi * bar_n, (bi + 1) * bar_n
        tb = np.arange(s1 - s0, dtype=np.float64) / sr
        for idx_m, m in enumerate(midis):
            sig_ext[s0:s1] += (0.22 if idx_m == 0 else 0.16) * np.sin(2.0 * math.pi * _midi_hz(m) * tb)
    wav_ext = _write_stereo_float(sf, tmp_path / "extra_chords.wav", np.column_stack([sig_ext, sig_ext]), sr)
    tx_ext = stem_transcription.transcribe_harmonic_stem(wav_ext, bpm=bpm, beats_per_chord=4.0, extract_melody=False)
    assert [(c["root"], c["quality"]) for c in tx_ext["chords"]] == [
        ("C", "maj9"), ("G", "dom9"), ("B", "m7b5"),
    ]


# ---------------------------------------------------------------------------
# 7. Sample Library: 43.65 Hz F1 808 Pitch Detection & Free-Text "hihat" Cutoff
# ---------------------------------------------------------------------------


def test_sample_library_f1_808_key_detection_and_hihat_query_cutoff(tmp_path):
    np, _sf = _audio()
    pack = tmp_path / "BeatmakerKit"
    db = tmp_path / "kit.sqlite3"
    sr = 44100

    # 1a. Pure F1 (43.65 Hz) 808 with NO key hint in filename -> MUST detect 'F' (NOT 'C#')!
    t_808 = np.arange(int(sr * 1.0), dtype=np.float64) / sr
    pure_f1 = 0.80 * np.exp(-1.2 * t_808) * np.sin(2.0 * math.pi * 43.6535 * t_808)
    _write_pcm16_mono(pack / "808s" / "Sub_808_Pure.wav", pure_f1.tolist(), sr=sr)

    # 1b. Realistic punchy F1 (43.65 Hz) 808 with a 40 ms 160 Hz -> 43.65 Hz pitch-drop attack transient!
    freq_env = 43.6535 + 116.0 * np.exp(-t_808 / 0.012)
    phase_f1 = 2.0 * math.pi * np.cumsum(freq_env) / sr
    punch_f1 = 0.85 * np.exp(-1.1 * t_808) * np.sin(phase_f1)
    _write_pcm16_mono(pack / "808s" / "Sub_808_Punch.wav", punch_f1.tolist(), sr=sr)

    # 2. Mixed kit: hi-hats + kicks + snares + loops for testing `query="hihat"` relevance cutoff!
    rng = np.random.default_rng(9)
    t_hat = np.arange(int(sr * 0.14), dtype=np.float64) / sr
    noise_hat = rng.standard_normal(len(t_hat))
    # High-pass emphasize hi-hat via first-difference (bright metallic tail)
    hp_hat = np.diff(noise_hat, prepend=0.0)
    hp_hat = (hp_hat / max(float(np.max(np.abs(hp_hat))), 1e-9)) * 0.70 * np.exp(-22.0 * t_hat)
    _write_pcm16_mono(pack / "Hats" / "Crisp_CH_01.wav", hp_hat.tolist(), sr=sr)
    _write_pcm16_mono(pack / "Hats" / "Trap_OH_02.wav", (hp_hat * 0.9).tolist(), sr=sr)

    t_kick = np.arange(int(sr * 0.25), dtype=np.float64) / sr
    ph_kick = 2.0 * math.pi * np.cumsum(52.0 + 140.0 * np.exp(-t_kick * 45.0)) / sr
    kick_sig = 0.85 * np.sin(ph_kick) * np.exp(-12.0 * t_kick)
    _write_pcm16_mono(pack / "Kicks" / "Hard_Kick_01.wav", kick_sig.tolist(), sr=sr)
    _write_pcm16_mono(pack / "Kicks" / "Boom_Kick_02.wav", kick_sig.tolist(), sr=sr)

    t_loop = np.arange(int(sr * 2.5), dtype=np.float64) / sr
    loop_sig = 0.40 * np.sin(2.0 * math.pi * 110.0 * t_loop) + 0.20 * np.sin(2.0 * math.pi * 220.0 * t_loop)
    _write_pcm16_mono(pack / "Loops" / "Melodic_Loop_140bpm.wav", loop_sig.tolist(), sr=sr)

    idx = sample_library.index_samples(folders=[pack], db_path=db)
    assert idx["ok"] is True and idx["total_indexed"] == 7

    all_rows = {r["filename"]: r for r in sample_library.search_samples(limit=20, db_path=db)["results"]}
    assert all_rows["Sub_808_Pure.wav"]["root_note"] == "F", all_rows["Sub_808_Pure.wav"]
    assert all_rows["Sub_808_Punch.wav"]["root_note"] == "F", all_rows["Sub_808_Punch.wav"]

    # Free-text single-word category alias `query="hihat"` MUST return ONLY hats (zero kicks/808s/loops!).
    hat_res = sample_library.search_samples(query="hihat", limit=20, db_path=db)
    assert hat_res["ok"] is True
    returned_names = {r["filename"] for r in hat_res["results"]}
    assert returned_names == {"Crisp_CH_01.wav", "Trap_OH_02.wav"}, hat_res["results"]
    assert all(r["category"] == "hat" for r in hat_res["results"])
