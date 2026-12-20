"""Offline unit tests for the Vocal Production Engine (`fl_studio_mcp.vocal_engine`)."""

from __future__ import annotations

import subprocess
import sys
import textwrap
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import soundfile as sf

from fl_studio_mcp import vocal_engine as ve


def _write_wav(path: Path, samples: np.ndarray, sr: int = 44100) -> Path:
    sf.write(str(path), samples.astype(np.float32), sr, subtype="PCM_16")
    return path


def test_vocal_engine_lazy_imports_only():
    """Importing `vocal_engine` and planning a chain must not load numpy/scipy/soundfile/librosa."""
    code = textwrap.dedent(
        """
        import sys
        import fl_studio_mcp.vocal_engine as ve
        plan = ve.plan_vocal_chain(style="modern_pop", key="F#", scale="minor", pitch_correction=True)
        assert plan["ok"] is True
        loaded = [m for m in ("numpy", "scipy", "soundfile", "librosa") if m in sys.modules]
        assert not loaded, f"heavy deps imported eagerly: {loaded}"
        print("LAZY_OK")
        """
    )
    res = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
    assert res.returncode == 0, f"stdout={res.stdout!r} stderr={res.stderr!r}"
    assert "LAZY_OK" in res.stdout


def test_measure_vocal_sibilance_detects_exact_peak_and_calibrates(tmp_path):
    sr = 44100
    t = np.arange(int(sr * 2.0)) / sr
    # Warm vocal body (220 Hz + 440 Hz + 880 Hz)
    body = 0.25 * np.sin(2 * np.pi * 220 * t) + 0.15 * np.sin(2 * np.pi * 440 * t) + 0.08 * np.sin(2 * np.pi * 880 * t)

    # Harsh sibilant vocal with intermittent 7200 Hz "S" bursts
    burst_env = np.where(((t >= 0.4) & (t < 0.65)) | ((t >= 1.2) & (t < 1.45)), 1.0, 0.05)
    harsh_vox = body + 0.30 * burst_env * np.sin(2 * np.pi * 7200 * t)

    harsh_path = _write_wav(tmp_path / "harsh_vox.wav", harsh_vox, sr)
    warm_path = _write_wav(tmp_path / "warm_vox.wav", body, sr)

    harsh = ve.measure_vocal_sibilance(harsh_path)
    warm = ve.measure_vocal_sibilance(warm_path)

    assert harsh["ok"] is True
    assert 7050.0 <= harsh["sibilance_peak_hz"] <= 7350.0
    assert harsh["sibilance_to_body_db"] > warm["sibilance_to_body_db"] + 15.0
    assert harsh["sibilance_severity"] in ("high", "severe")
    assert harsh["de_esser"]["needed"] is True
    assert 7050.0 <= harsh["de_esser"]["center_hz"] <= 7350.0
    assert harsh["de_esser"]["cut_db"] <= -2.5

    assert warm["sibilance_severity"] == "low"
    assert warm["de_esser"]["needed"] is False
    assert warm["de_esser"]["cut_db"] >= harsh["de_esser"]["cut_db"]


def test_measure_vocal_sibilance_crest_factor_drives_compressor(tmp_path):
    sr = 44100
    n = int(sr * 2.0)
    t = np.arange(n) / sr

    # Flat/dense vocal (low crest factor ~3 dB)
    flat = 0.3 * np.sin(2 * np.pi * 300 * t)
    # Spiky dynamic vocal (high crest factor > 14 dB)
    spiky = 0.04 * np.sin(2 * np.pi * 300 * t)
    for center in (0.25, 0.75, 1.25, 1.75):
        env = np.exp(-0.5 * ((t - center) / 0.012) ** 2)
        spiky = spiky + 0.75 * env * np.sin(2 * np.pi * 300 * t)

    flat_res = ve.measure_vocal_sibilance(_write_wav(tmp_path / "flat.wav", flat, sr))
    spiky_res = ve.measure_vocal_sibilance(_write_wav(tmp_path / "spiky.wav", spiky, sr))

    assert spiky_res["crest_db"] > flat_res["crest_db"] + 8.0
    assert spiky_res["dynamic_range_db"] > flat_res["dynamic_range_db"]
    assert spiky_res["compressor"]["ratio"] > flat_res["compressor"]["ratio"]
    assert spiky_res["compressor"]["attack_ms"] < flat_res["compressor"]["attack_ms"]
    assert -36.0 <= spiky_res["compressor"]["threshold_db"] <= -4.0


def test_measure_vocal_sibilance_errors(tmp_path):
    with pytest.raises(FileNotFoundError):
        ve.measure_vocal_sibilance(tmp_path / "missing.wav")
    silent = _write_wav(tmp_path / "silent.wav", np.zeros(44100), 44100)
    with pytest.raises(ValueError, match="silent"):
        ve.measure_vocal_sibilance(silent)
    low_sr = _write_wav(tmp_path / "low_sr.wav", 0.2 * np.sin(2 * np.pi * 300 * np.arange(8000) / 8000), 8000)
    with pytest.raises(ValueError, match="Sample rate"):
        ve.measure_vocal_sibilance(low_sr)


@pytest.mark.parametrize("style", ["modern_pop", "rap_dry", "airy_rnb", "radio_podcast", "aggressive_trap"])
def test_plan_vocal_chain_all_styles(style):
    plan = ve.plan_vocal_chain(style=style, key="Bb", scale="minor", pitch_correction=True, pitch_speed="tight")
    assert plan["ok"] is True
    assert plan["style"] == style
    assert plan["key"] == "A#" and plan["scale"] == "minor"
    roles = [s["role"] for s in plan["chain"]]
    assert roles[0] == "pitch_correction"
    assert "cleanup_eq" in roles
    assert "de_esser" in roles
    assert "compressor" in roles
    assert [s["order"] for s in plan["chain"]] == list(range(len(plan["chain"])))
    # Pitcher stage is explicitly marked best-effort with fuzzy find_param matching
    pitcher = plan["chain"][0]
    assert pitcher["plugin"] == "Pitcher"
    assert pitcher["best_effort"] is True
    assert pitcher["param_matching"] == "find_param_case_insensitive"
    assert any(t["logical_name"] == "speed" and t["best_effort"] for t in pitcher["param_targets"])

    if style == "radio_podcast":
        assert plan["sends"] == []
    else:
        assert len(plan["sends"]) >= 1


def test_plan_vocal_chain_calibration_and_pitch_toggle():
    no_pitch = ve.plan_vocal_chain(style="rap_dry", pitch_correction=False)
    assert all(s["plugin"] != "Pitcher" for s in no_pitch["chain"])
    assert no_pitch["pitch_speed"] is None

    # Moderate sibilance metrics -> EQ2 de-esser centered at exact peak + calibrated limiter
    moderate_metrics = {
        "sibilance_peak_hz": 7450.0,
        "sibilance_severity": "moderate",
        "crest_db": 15.5,
        "de_esser": {"center_hz": 7450.0, "cut_db": -3.2, "q": 2.9},
        "compressor": {"threshold_db": -22.5, "ratio": 4.2, "attack_ms": 9.0, "release_ms": 80.0},
    }
    cal = ve.plan_vocal_chain(style="modern_pop", pitch_correction=False, sibilance_metrics=moderate_metrics)
    assert cal["calibrated_from_measurement"] is True
    cleanup = next(s for s in cal["chain"] if s["role"] == "cleanup_eq")
    deess = next(s for s in cal["chain"] if s["role"] == "de_esser")
    assert deess["plugin"] == "Fruity Parametric EQ 2"
    assert deess["center_hz"] == 7450.0
    assert cleanup["params"]["Band 6 freq"] == "7450 Hz"
    assert deess["params"]["Band 6 freq"] == "7450 Hz"
    pre_cut = float(cleanup["params"]["Band 6 level"].replace(" dB", ""))
    post_cut = float(deess["params"]["Band 6 level"].replace(" dB", ""))
    assert pre_cut < 0.0 and post_cut < 0.0
    assert abs((pre_cut + post_cut) - (-3.2)) <= 0.15
    comp = next(s for s in cal["chain"] if s["role"] == "compressor")
    assert comp["plugin"] == "Fruity Limiter"
    assert comp["calibrated_from_crest_db"] == 15.5
    assert comp["settings"]["threshold_db"] == -22.5
    assert comp["settings"]["ratio"] == 4.2

    # Severe sibilance applies full verifiable split PEQ2 de-essing + surfaces Maximus as optional manual advisory
    severe_metrics = {
        "sibilance_peak_hz": 6850.0,
        "sibilance_severity": "severe",
        "crest_db": 9.0,
        "de_esser": {"center_hz": 6850.0, "cut_db": -5.8, "q": 3.2},
    }
    sev = ve.plan_vocal_chain(style="modern_pop", pitch_correction=False, sibilance_metrics=severe_metrics)
    deess_sev = next(s for s in sev["chain"] if s["role"] == "de_esser")
    assert deess_sev["plugin"] == "Fruity Parametric EQ 2"
    assert deess_sev["params"]["Band 6 freq"] == "6850 Hz"
    assert any(a.get("plugin") == "Maximus" for a in sev.get("manual_advisories") or ())

    with pytest.raises(ValueError, match="Unknown vocal style"):
        ve.plan_vocal_chain(style="opera")
    with pytest.raises(ValueError, match="Unknown pitch_speed"):
        ve.plan_vocal_chain(pitch_speed="ludicrous")
    with pytest.raises(ValueError, match="Unrecognized musical key"):
        ve.plan_vocal_chain(key="H#")


def test_measure_vocal_balance_fader_shift_and_pocket_carve(tmp_path):
    sr = 44100
    t = np.arange(int(sr * 1.5)) / sr  # short < 3s clip exercises momentary fallback too!

    # Beat has bass (120 Hz) + strong competing presence at 2400 Hz
    beat = 0.25 * np.sin(2 * np.pi * 120 * t) + 0.22 * np.sin(2 * np.pi * 2400 * t)
    # Quiet vocal with body (300 Hz) + strong presence formant at 2400 Hz
    quiet_vox = 0.04 * np.sin(2 * np.pi * 300 * t) + 0.05 * np.sin(2 * np.pi * 2400 * t)
    # Loud vocal well above beat
    loud_vox = 0.45 * np.sin(2 * np.pi * 300 * t) + 0.35 * np.sin(2 * np.pi * 2400 * t)

    beat_p = _write_wav(tmp_path / "beat.wav", beat, sr)
    quiet_p = _write_wav(tmp_path / "quiet_vox.wav", quiet_vox, sr)
    loud_p = _write_wav(tmp_path / "loud_vox.wav", loud_vox, sr)

    res_quiet = ve.measure_vocal_balance(quiet_p, beat_p, style="modern_pop")
    res_loud = ve.measure_vocal_balance(loud_p, beat_p, style="modern_pop")
    res_podcast = ve.measure_vocal_balance(loud_p, beat_p, style="radio_podcast")
    res_rnb = ve.measure_vocal_balance(loud_p, beat_p, style="airy_rnb")

    assert res_quiet["ok"] is True
    assert res_quiet["window_mode"]["vocal"] == "400ms_momentary"
    assert res_quiet["recommended_vocal_fader_shift_db"] > 5.0
    assert res_loud["recommended_vocal_fader_shift_db"] < 0.0
    # Overlap peak sits right on the shared 2400 Hz component
    assert 2000.0 <= res_quiet["pocket_carve_hz"] <= 2800.0
    assert res_podcast["recommended_vocal_fader_shift_db"] > res_rnb["recommended_vocal_fader_shift_db"]
    assert any(a["tool"] == "mixer_set_volume_db" for a in res_quiet["recommended_actions"])


def test_plan_acapella_match_bpm_candidates_and_shortest_transpose(monkeypatch, tmp_path):
    from fl_studio_mcp import audio_analysis

    fake_path = tmp_path / "acapella.wav"
    fake_path.write_bytes(b"")

    def _fake_analysis(bpm: float, root: str, scale: str):
        return SimpleNamespace(
            tempo_bpm=bpm,
            key_root=root,
            key_scale=scale,
            key_confidence=0.88,
            duration_sec=12.4,
            loudness_db=-14.2,
        )

    # Case 1: Half-time detected (70 BPM) vs 140 BPM project -> picks double_time 140.0 BPM,
    # D minor -> A minor shortest delta is -5 (not +7).
    monkeypatch.setattr(audio_analysis, "analyze_audio", lambda *a, **kw: _fake_analysis(70.0, "A", "minor"))
    r1 = ve.plan_acapella_match(fake_path, project_bpm=140.0, project_key="D", project_scale="minor")
    assert r1["ok"] is True
    assert r1["recommended_bpm"] == 140.0
    assert r1["best_bpm_candidate"]["relation"] == "double_time"
    assert r1["transpose_semitones"] == -5
    assert r1["transpose_acapella_to_beat_semitones"] == 5
    tools1 = {t["tool"]: t["args"] for t in r1["recommended_tools"]}
    assert "transport_set_tempo" not in tools1  # already aligned at 140.0
    assert tools1["piano_roll_transpose"] == {"semitones": -5}

    # Case 2: Relative major/minor alignment: C major acapella vs A minor project -> 0 semitones!
    monkeypatch.setattr(audio_analysis, "analyze_audio", lambda *a, **kw: _fake_analysis(128.0, "C", "major"))
    r2 = ve.plan_acapella_match(fake_path, project_bpm=124.0, project_key="A", project_scale="minor")
    assert r2["mode_alignment"] == "relative_minor_to_major"
    assert r2["transpose_semitones"] == 0
    tools2 = {t["tool"]: t["args"] for t in r2["recommended_tools"]}
    assert tools2["transport_set_tempo"] == {"bpm": 128.0}
    assert "piano_roll_transpose" not in tools2

    # Case 3: Double-time detected (150 BPM) vs 74 BPM project -> picks half_time 75.0 BPM,
    # B minor -> F# minor is -5 semitones.
    monkeypatch.setattr(audio_analysis, "analyze_audio", lambda *a, **kw: _fake_analysis(150.0, "F#", "minor"))
    r3 = ve.plan_acapella_match(fake_path, project_bpm=74.0, project_key="B", project_scale="minor")
    assert r3["recommended_bpm"] == 75.0
    assert r3["best_bpm_candidate"]["relation"] == "half_time"
    assert r3["transpose_semitones"] == -5
    tools3 = {t["tool"]: t["args"] for t in r3["recommended_tools"]}
    assert tools3["transport_set_tempo"] == {"bpm": 75.0}
    assert tools3["piano_roll_transpose"] == {"semitones": -5}

    # Exhaustive invariant: shortest semitone delta is always within [-6, +6]
    for src in range(12):
        for dst in range(12):
            delta = ve._shortest_semitones(src, dst)
            assert -6 <= delta <= 6
            assert (src + delta) % 12 == dst
