"""Tests for Musical & Rhythmic Ears 2.0 (`musical_critique.py`) and its MCP tools."""

from __future__ import annotations

import json
import math
import subprocess
import sys
from typing import Any

import pytest

from fl_studio_mcp import musical_critique as mc
from fl_studio_mcp import path_guard
from fl_studio_mcp.tools import audio as audio_tools
from fl_studio_mcp.tools import mixer as mixer_tools


def _audio_deps():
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


def _all_critique_tools() -> dict[str, Any]:
    reg = _Registrar()
    mixer_tools.register(reg)
    audio_tools.register(reg)
    return reg.tools


def _synth_click_track(np, sr: int, times_sec: list[float], duration_sec: float) -> Any:
    """Synthesize crisp deterministic percussive click impulses at exact timestamps."""
    n = int(round(duration_sec * sr))
    sig = np.zeros(n, dtype=np.float64)
    click_len = int(round(0.015 * sr))
    tc = np.arange(click_len, dtype=np.float64) / sr
    # High-frequency transient click + subtle low thump for broadband spectral flux.
    click = (
        0.75 * np.sin(2.0 * math.pi * 2400.0 * tc)
        + 0.35 * np.sin(2.0 * math.pi * 120.0 * tc)
    ) * np.exp(-tc * 320.0)
    for t_hit in times_sec:
        idx = int(round(t_hit * sr))
        if 0 <= idx < n:
            end = min(n, idx + click_len)
            sig[idx:end] += click[: end - idx]
    return np.column_stack([sig, sig])


# ---------------------------------------------------------------------------
# 1. Sub phase cancellation & low-end analysis
# ---------------------------------------------------------------------------


def test_sub_phase_cancellation_vs_mono_centered_sub(tmp_path):
    np, sf = _audio_deps()
    sr = 44100
    t = np.arange(sr * 3, dtype=np.float64) / sr
    sub = 0.45 * np.sin(2.0 * math.pi * 60.0 * t)

    # Out-of-phase 60 Hz stereo sub (180 deg inverted L/R) -> massive mono loss.
    out_of_phase = np.column_stack([sub, -sub])
    oop_wav = tmp_path / "oop_sub.wav"
    sf.write(str(oop_wav), out_of_phase, sr, subtype="FLOAT")

    res_oop = mc.critique_audio(oop_wav)
    json.dumps(res_oop, allow_nan=False)
    assert res_oop["low_end"]["mono_loss_db"] < -3.0
    assert res_oop["low_end"]["sub_correlation"] < -0.9
    phase_issues = [i for i in res_oop["issues"] if i["category"] == "sub_phase_cancellation"]
    assert phase_issues and phase_issues[0]["severity"] == "high"
    assert any(r["tool"] in ("mixer_apply_intent", "mixer_set_stereo_separation") for r in res_oop["recommendations"])

    # Mono-centered 60 Hz sub -> passes cleanly with ~0 dB mono loss and +1.0 correlation.
    mono_sub = np.column_stack([sub, sub])
    mono_wav = tmp_path / "mono_sub.wav"
    sf.write(str(mono_wav), mono_sub, sr, subtype="FLOAT")

    res_mono = mc.critique_audio(mono_wav)
    json.dumps(res_mono, allow_nan=False)
    assert res_mono["low_end"]["mono_loss_db"] > -0.5
    assert res_mono["low_end"]["sub_correlation"] > 0.99
    assert not any(i["category"] == "sub_phase_cancellation" for i in res_mono["issues"])
    assert res_mono["sub_scores"]["low_end_phase"] > res_oop["sub_scores"]["low_end_phase"] + 30.0


def test_low_mid_mud_and_low_end_crowding_detected():
    np, _sf = _audio_deps()
    sr = 44100
    dur = 4.0
    t = np.arange(int(dur * sr), dtype=np.float64) / sr

    # Heavy 300 Hz mud dominating over quiet 2 kHz mids.
    muddy = (
        0.55 * np.sin(2.0 * math.pi * 280.0 * t)
        + 0.35 * np.sin(2.0 * math.pi * 350.0 * t)
        + 0.12 * np.sin(2.0 * math.pi * 2200.0 * t)
    )
    res_mud = mc.analyze_sub_phase_and_low_end(np.column_stack([muddy, muddy]), sr)
    assert res_mud["mud_to_midhigh_db"] > 6.0
    assert any(i["category"] == "low_mid_mud" for i in res_mud["issues"])

    # Sustained loud 55 Hz 808 bed + repeated 80 Hz kick pulses on top -> crowding.
    sustained_808 = 0.35 * np.sin(2.0 * math.pi * 55.0 * t)
    kicks = np.zeros_like(t)
    for k in range(12):
        idx = int(k * 0.30 * sr)
        klen = int(0.08 * sr)
        tk = np.arange(klen, dtype=np.float64) / sr
        kicks[idx : idx + klen] += 0.25 * np.sin(2.0 * math.pi * 75.0 * tk) * np.exp(-tk * 35.0)
    crowded = sustained_808 + kicks
    res_crowd = mc.analyze_sub_phase_and_low_end(np.column_stack([crowded, crowded]), sr)
    assert res_crowd["sub_sustain_ratio"] > 0.65
    assert res_crowd["sub_onset_count"] >= 3
    assert any(i["category"] == "low_end_crowding" for i in res_crowd["issues"])


# ---------------------------------------------------------------------------
# 2. Groove & micro-timing pocket (straight, 62% swing, jittered)
# ---------------------------------------------------------------------------


def test_groove_pocket_tight_quantized_vs_swung_vs_jittered(tmp_path):
    np, sf = _audio_deps()
    sr = 44100
    bpm = 128.0
    beat_sec = 60.0 / bpm
    step8 = beat_sec / 2.0
    step16 = beat_sec / 4.0
    dur = 8.0

    # 1) Tight quantized 128 BPM 8th-note clicks -> tight pocket & ~50% straight swing.
    straight_times = [k * step8 for k in range(int(dur / step8))]
    straight_sig = _synth_click_track(np, sr, straight_times, dur)
    straight_wav = tmp_path / "tight_128.wav"
    sf.write(str(straight_wav), straight_sig, sr, subtype="FLOAT")

    g_tight = mc.analyze_groove_and_pocket(straight_sig, sr, bpm=bpm)
    assert g_tight["std_offset_ms"] < 8.0
    assert g_tight["mean_abs_offset_ms"] < 8.0
    assert 48.0 <= g_tight["swing_percent"] <= 52.5
    assert g_tight["swing_feel"] == "straight"
    assert not any(i["category"] == "sloppy_timing" for i in g_tight["issues"])

    # Tempo auto-estimation on clean 128 BPM clicks should land close to 128 BPM.
    g_auto = mc.analyze_groove_and_pocket(straight_sig, sr)
    assert g_auto["bpm_estimated"] is not None
    assert abs(g_auto["bpm_estimated"] - 128.0) < 3.0 or abs(g_auto["bpm_estimated"] - 64.0) < 3.0

    # 2a) 62% swung 8th-note clicks -> swing > 56%.
    swung8_times: list[float] = []
    for b in range(int(dur / beat_sec)):
        swung8_times.append(b * beat_sec)
        swung8_times.append((b + 0.62) * beat_sec)
    swung8_sig = _synth_click_track(np, sr, swung8_times, dur)
    g_sw8 = mc.analyze_groove_and_pocket(swung8_sig, sr, bpm=bpm)
    assert g_sw8["swing_percent"] > 56.0
    assert g_sw8["swing_percent"] == pytest.approx(62.0, abs=2.5)
    assert g_sw8["std_offset_ms"] < 8.0

    # 2b) 62% swung 16th-note clicks -> swing > 56%.
    swung16_times: list[float] = []
    for p in range(int(dur / step8)):
        swung16_times.append(p * step8)
        swung16_times.append((p + 0.62) * step8)
    swung16_sig = _synth_click_track(np, sr, swung16_times, dur)
    g_sw16 = mc.analyze_groove_and_pocket(swung16_sig, sr, bpm=bpm)
    assert g_sw16["swing_percent"] > 56.0
    assert g_sw16["swing_percent"] == pytest.approx(62.0, abs=2.5)

    # 3) Jittered clicks (+/- 35 ms deterministic scatter) -> sloppy timing flagged.
    rng = np.random.default_rng(42)
    jitter = rng.uniform(-0.042, 0.042, size=len(straight_times))
    # Alternate large +/- offsets so std is clearly > 22 ms even modulo 16th step (~117 ms).
    jitter_times = sorted(max(0.01, t0 + float(j)) for t0, j in zip(straight_times, jitter))
    jitter_sig = _synth_click_track(np, sr, jitter_times, dur)
    g_sloppy = mc.analyze_groove_and_pocket(jitter_sig, sr, bpm=bpm)
    assert g_sloppy["std_offset_ms"] > 22.0
    assert any(i["category"] == "sloppy_timing" for i in g_sloppy["issues"])

    # Also test full critique recommendations for sloppy timing.
    full_sloppy = mc.critique_samples(jitter_sig, sr, bpm=bpm)
    assert any(r["tool"] == "piano_roll_quantize" and r["router"] == "fl_piano_roll" for r in full_sloppy["recommendations"])
    assert step16 > 0


# ---------------------------------------------------------------------------
# 3. Tonal & harmonic clash analysis
# ---------------------------------------------------------------------------


def test_tonal_clean_c_major_vs_dissonant_f_sharp_clash():
    np, _sf = _audio_deps()
    sr = 44100
    bpm = 120.0  # 1 bar = 2.0 s
    dur = 8.0    # 4 bars
    t = np.arange(int(dur * sr), dtype=np.float64) / sr

    # Pure C-major chord (C4=261.63, E4=329.63, G4=392.00, C5=523.25).
    c_maj = (
        0.25 * np.sin(2.0 * math.pi * 261.6256 * t)
        + 0.25 * np.sin(2.0 * math.pi * 329.6276 * t)
        + 0.25 * np.sin(2.0 * math.pi * 391.9954 * t)
        + 0.18 * np.sin(2.0 * math.pi * 523.2511 * t)
    )
    clean_res = mc.analyze_tonal_and_harmonic_clash(np.column_stack([c_maj, c_maj]), sr, expected_key="C major", bpm=bpm)
    assert clean_res["detected_key"] == "C major"
    assert clean_res["overall_in_scale_ratio"] > 0.90
    assert clean_res["clash_windows"] == []
    assert not any(i["category"] == "tonal_clash" for i in clean_res["issues"])

    # Inject loud F#4 (369.99 Hz) + C#5 (554.37 Hz) during bar 3 (4.0s .. 6.0s).
    clashed = c_maj.copy()
    bar3_mask = (t >= 4.0) & (t < 6.0)
    clashed[bar3_mask] += (
        0.55 * np.sin(2.0 * math.pi * 369.9944 * t[bar3_mask])
        + 0.45 * np.sin(2.0 * math.pi * 554.3653 * t[bar3_mask])
    )
    clash_res = mc.analyze_tonal_and_harmonic_clash(
        np.column_stack([clashed, clashed]), sr, expected_key="C major", bpm=bpm,
    )
    clash_issues = [i for i in clash_res["issues"] if i["category"] == "tonal_clash"]
    assert clash_issues, f"Expected tonal_clash issue, got {clash_res}"
    bar3_issue = next((i for i in clash_issues if i["bar"] == 3), None)
    assert bar3_issue is not None
    assert bar3_issue["time_sec"] == pytest.approx(4.0, abs=0.2)
    assert bar3_issue["metric"]["out_of_scale_ratio"] > 0.28
    assert set(bar3_issue["metric"]["clashing_notes"]) & {"F#", "C#"}

    # Low-mid harmonic mud: dense 7-note chromatic cluster inside 180-450 Hz.
    dense = np.zeros_like(t)
    for freq in (196.0, 207.65, 220.0, 233.08, 246.94, 261.63, 277.18):
        dense += 0.14 * np.sin(2.0 * math.pi * freq * t)
    mud_tonal = mc.analyze_tonal_and_harmonic_clash(np.column_stack([dense, dense]), sr, bpm=bpm)
    assert mud_tonal["low_mid_chroma_entropy"] > 0.78
    assert any(i["category"] == "low_mid_harmonic_mud" for i in mud_tonal["issues"])


# ---------------------------------------------------------------------------
# 4. Arrangement fatigue (flat 16-bar loop) vs strong drop impact
# ---------------------------------------------------------------------------


def test_arrangement_static_16_bar_loop_vs_strong_drop():
    np, _sf = _audio_deps()
    sr = 22050
    bpm = 120.0  # 1 bar = 2.0 s
    bar_n = int(2.0 * sr)

    # 1) Flat 16-bar static loop (32 s, identical bars) -> flags arrangement fatigue.
    t_bar = np.arange(bar_n, dtype=np.float64) / sr
    one_bar = (
        0.25 * np.sin(2.0 * math.pi * 110.0 * t_bar)
        + 0.15 * np.sin(2.0 * math.pi * 440.0 * t_bar)
        + 0.08 * np.sin(2.0 * math.pi * 1760.0 * t_bar)
    )
    flat_16 = np.tile(one_bar, 16)
    arr_flat = mc.analyze_arrangement_and_impact(np.column_stack([flat_16, flat_16]), sr, bpm=bpm)
    assert arr_flat["bar_count"] == 16
    assert arr_flat["static_run_bars"] >= 12
    assert arr_flat["dynamic_range_db"] < 1.0
    fat_issues = [i for i in arr_flat["issues"] if i["category"] == "arrangement_fatigue"]
    assert fat_issues and fat_issues[0]["severity"] == "high"
    assert fat_issues[0]["bar"] == 1

    # 2) Quiet dark 4-bar intro -> loud full-spectrum 4-bar drop -> strong drop_impact_db!
    rng = np.random.default_rng(7)
    t_intro = np.arange(4 * bar_n, dtype=np.float64) / sr
    intro = 0.03 * np.sin(2.0 * math.pi * 220.0 * t_intro)
    t_drop = np.arange(4 * bar_n, dtype=np.float64) / sr
    drop = (
        0.35 * np.sin(2.0 * math.pi * 55.0 * t_drop)
        + 0.25 * np.sin(2.0 * math.pi * 440.0 * t_drop)
        + 0.18 * np.sin(2.0 * math.pi * 3500.0 * t_drop)
        + 0.08 * rng.standard_normal(len(t_drop))
    )
    song = np.concatenate([intro, drop])
    arr_drop = mc.analyze_arrangement_and_impact(np.column_stack([song, song]), sr, bpm=bpm)
    assert arr_drop["drop_impact_db"] > 10.0
    assert arr_drop["drop_bar"] == 5
    assert arr_drop["drop_sub_entry_db"] > 10.0
    assert arr_drop["has_strong_drop"] is True
    assert not any(i["category"] == "arrangement_fatigue" for i in arr_drop["issues"])
    assert arr_drop["score"] > arr_flat["score"] + 25.0


# ---------------------------------------------------------------------------
# 5. Edge cases: silence, tiny 0.1 s clip, non-finite samples, reference compare
# ---------------------------------------------------------------------------


def test_silence_and_tiny_clip_return_finite_json(tmp_path):
    np, sf = _audio_deps()
    sr = 44100

    # Pure silence (2 seconds).
    silent_wav = tmp_path / "silence.wav"
    sf.write(str(silent_wav), np.zeros((sr * 2, 2), dtype=np.float32), sr)
    res_sil = mc.critique_audio(silent_wav)
    dumped = json.dumps(res_sil, allow_nan=False)
    assert "NaN" not in dumped and "Infinity" not in dumped
    assert res_sil["ok"] is True
    assert res_sil["silent"] is True
    assert 0.0 <= res_sil["overall_score"] <= 100.0

    # Tiny 0.1 s clip.
    t_tiny = np.arange(int(0.1 * sr), dtype=np.float64) / sr
    tiny = 0.2 * np.sin(2.0 * math.pi * 440.0 * t_tiny)
    tiny_wav = tmp_path / "tiny.wav"
    sf.write(str(tiny_wav), np.column_stack([tiny, tiny]), sr)
    res_tiny = mc.critique_audio(tiny_wav)
    json.dumps(res_tiny, allow_nan=False)
    assert res_tiny["ok"] is True
    assert res_tiny["too_short"] is True
    assert all(math.isfinite(v) for v in res_tiny["sub_scores"].values())

    # Empty array & NaN/Inf sample injection also stay 100% finite.
    res_empty = mc.critique_samples(np.zeros((0, 2)), sr)
    json.dumps(res_empty, allow_nan=False)
    dirty = np.full((sr, 2), 0.1, dtype=np.float64)
    dirty[10, 0] = float("nan")
    dirty[20, 1] = float("inf")
    res_dirty = mc.critique_samples(dirty, sr)
    json.dumps(res_dirty, allow_nan=False)


def test_reference_comparison_and_genre_context(tmp_path):
    np, sf = _audio_deps()
    sr = 44100
    t = np.arange(sr * 2, dtype=np.float64) / sr
    sub = 0.4 * np.sin(2.0 * math.pi * 60.0 * t)
    mix_wav = tmp_path / "mix.wav"
    ref_wav = tmp_path / "ref.wav"
    sf.write(str(mix_wav), np.column_stack([sub, -sub]), sr, subtype="FLOAT")
    sf.write(str(ref_wav), np.column_stack([sub, sub]), sr, subtype="FLOAT")

    res = mc.critique_audio(mix_wav, reference_path=ref_wav, genre="modern_trap")
    json.dumps(res, allow_nan=False)
    assert res["reference_comparison"] is not None
    assert res["reference_comparison"]["mono_loss_db_delta"] < -3.0
    assert res["reference_comparison"]["sub_correlation_delta"] < -1.5
    assert any(r["tool"] == "mixer_fit_eq2_master" for r in res["recommendations"])


# ---------------------------------------------------------------------------
# 6. MCP tools: path_guard enforcement + offline & live capture workflows
# ---------------------------------------------------------------------------


def test_critique_tools_enforce_path_guard_and_whitespace(tmp_path, monkeypatch):
    np, sf = _audio_deps()
    tools = _all_critique_tools()
    allowed = tmp_path / "allowed"
    outside = tmp_path / "outside"
    allowed.mkdir()
    outside.mkdir()
    monkeypatch.setenv(path_guard.ALLOWED_DIRS_ENV, str(allowed))

    sr = 22050
    t = np.arange(sr * 2, dtype=np.float64) / sr
    sig = 0.3 * np.sin(2.0 * math.pi * 60.0 * t)
    in_wav = allowed / "in.wav"
    in_ref = allowed / "ref.wav"
    out_wav = outside / "out.wav"
    for p in (in_wav, in_ref, out_wav):
        sf.write(str(p), np.column_stack([sig, sig]), sr)

    # Inside allowed dir succeeds for both tools.
    res_audio = tools["audio_musical_critique"](path=str(in_wav), reference_path=str(in_ref))
    assert res_audio["ok"] is True
    assert res_audio["reference_comparison"] is not None

    res_mixer = tools["mixer_critique_mix"](audio_path=str(in_wav), reference_path=str(in_ref))
    assert res_mixer["ok"] is True and res_mixer["mode"] == "offline_file"

    # Outside FLMCP_ALLOWED_DIRS blocked before touching disk.
    for bad_call in (
        lambda: tools["audio_musical_critique"](path=str(out_wav)),
        lambda: tools["audio_musical_critique"](path=str(in_wav), reference_path=str(out_wav)),
        lambda: tools["mixer_critique_mix"](audio_path=str(out_wav)),
        lambda: tools["mixer_critique_mix"](audio_path=str(in_wav), reference_path=str(out_wav)),
    ):
        with pytest.raises(ValueError, match=path_guard.ALLOWED_DIRS_ENV):
            bad_call()

    # Whitespace-only paths rejected (never silently treated as omitted).
    for ws in ("   ", "\t", "\n"):
        for ws_call in (
            lambda w=ws: tools["audio_musical_critique"](path=w),
            lambda w=ws: tools["audio_musical_critique"](path=str(in_wav), reference_path=w),
            lambda w=ws: tools["mixer_critique_mix"](audio_path=w),
            lambda w=ws: tools["mixer_critique_mix"](audio_path=str(in_wav), reference_path=w),
        ):
            with pytest.raises(ValueError, match="empty|control"):
                ws_call()

    # Sensitive & NUL-byte paths blocked.
    for bad in ("~/.ssh/id_rsa", str(allowed / "bad\x00.wav")):
        with pytest.raises(ValueError):
            tools["audio_musical_critique"](path=bad)
        with pytest.raises(ValueError):
            tools["mixer_critique_mix"](audio_path=bad)


def test_mixer_critique_mix_live_capture_mode(tmp_path, monkeypatch):
    np, sf = _audio_deps()
    tools = _all_critique_tools()
    sr = 22050
    t = np.arange(sr * 2, dtype=np.float64) / sr
    sub = 0.4 * np.sin(2.0 * math.pi * 60.0 * t)
    cap_wav = tmp_path / "live_cap.wav"
    sf.write(str(cap_wav), np.column_stack([sub, -sub]), sr)

    seen: list[dict[str, Any]] = []

    def fake_capture(client, seconds, **kw):
        seen.append({"seconds": seconds, **kw})
        return (
            {
                "ok": True,
                "path": str(cap_wav),
                "temporary": True,
                "capture_provenance": {"isolated_to_fl": True, "backend": "wasapi_process"},
            },
            {},
            True,
        )

    monkeypatch.setattr(mixer_tools, "get_client", lambda: object())
    monkeypatch.setattr(mixer_tools, "_capture_live_section", fake_capture)

    res = tools["mixer_critique_mix"](duration_sec=4.0, strict_fl_audio=True)
    assert res["ok"] is True
    assert res["mode"] == "live_capture"
    assert res["started_playback"] is True
    assert res["capture_provenance"]["isolated_to_fl"] is True
    assert seen == [{"seconds": 4.0, "strict_fl_only": True}]
    assert any(i["category"] == "sub_phase_cancellation" for i in res["issues"])
    assert not cap_wav.exists()  # temporary capture cleaned up!


def test_musical_critique_imports_without_heavy_deps():
    code = (
        "import sys; import fl_studio_mcp.musical_critique; "
        "bad = [m for m in ('numpy', 'scipy', 'soundfile', 'librosa', 'matplotlib', 'PIL') if m in sys.modules]; "
        "assert not bad, bad"
    )
    r = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
    assert r.returncode == 0, f"stdout={r.stdout!r} stderr={r.stderr!r}"


# ---------------------------------------------------------------------------
# 7. MR3 regressions: H2, H4, M5, M6, M10, L13
# ---------------------------------------------------------------------------


def test_chroma_decimation_low_notes_and_high_sample_rates():
    """[H2] Pure C2/D2/F2/G2 at 44.1 kHz and chords at 96/192 kHz classify cleanly with zero false clashes."""
    np, _sf = _audio_deps()
    sr = 44100
    t = np.arange(int(4.0 * sr), dtype=np.float64) / sr

    # Pure low notes C2, D2, F2, G2 at 44.1 kHz must map to exact pitch classes with zero clashes in C major.
    for expected_pc, freq in (("C", 65.4064), ("D", 73.4162), ("F", 87.3071), ("G", 97.9989)):
        sig = 0.5 * np.sin(2.0 * math.pi * freq * t)
        res = mc.analyze_tonal_and_harmonic_clash(
            np.column_stack([sig, sig]), sr, expected_key="C major", bpm=120.0
        )
        top_pc = max(res["chroma_profile"], key=res["chroma_profile"].__getitem__)
        assert top_pc == expected_pc, (expected_pc, res["chroma_profile"])
        assert res["chroma_profile"][expected_pc] > 0.90
        assert res["overall_in_scale_ratio"] > 0.95
        assert res["clash_windows"] == []
        assert not any(i["category"] == "tonal_clash" for i in res["issues"])

    # Clean C major chords at 96 kHz and 192 kHz must infer C major with zero false clashes,
    # while injecting F#4 + C#5 in bar 2 still flags tonal_clash accurately.
    for high_sr in (96000, 192000):
        th = np.arange(int(4.0 * high_sr), dtype=np.float64) / high_sr
        chord = (
            0.25 * np.sin(2.0 * math.pi * 261.6256 * th)
            + 0.25 * np.sin(2.0 * math.pi * 329.6276 * th)
            + 0.25 * np.sin(2.0 * math.pi * 391.9954 * th)
        )
        clean = mc.analyze_tonal_and_harmonic_clash(
            np.column_stack([chord, chord]), high_sr, expected_key="C major", bpm=120.0
        )
        assert clean["detected_key"] == "C major"
        assert clean["overall_in_scale_ratio"] > 0.95
        assert clean["clash_windows"] == []

        clashed = chord.copy()
        bar2 = (th >= 2.0) & (th < 4.0)
        clashed[bar2] += 0.55 * np.sin(2.0 * math.pi * 369.9944 * th[bar2])
        res_clash = mc.analyze_tonal_and_harmonic_clash(
            np.column_stack([clashed, clashed]), high_sr, expected_key="C major", bpm=120.0
        )
        assert any(i["category"] == "tonal_clash" and i["bar"] == 2 for i in res_clash["issues"])


def test_dc_offset_treated_as_silent_and_removed_before_metrics():
    """[H4] Pure DC offset reports silent=True; DC bias on real audio does not corrupt RMS/centroid/mud."""
    np, _sf = _audio_deps()
    sr = 44100
    n = sr * 2

    # Pure constant DC offset -> silent=True with recorded dc_offset.
    pure_dc = np.column_stack([np.full(n, 0.5, dtype=np.float64), np.full(n, -0.35, dtype=np.float64)])
    res_dc = mc.critique_samples(pure_dc, sr, bpm=120.0)
    assert res_dc["silent"] is True
    assert res_dc["overall_score"] == 0.0
    assert res_dc["dc_offset"] == pytest.approx(0.5, abs=1e-4)
    assert res_dc["low_end"]["silent"] is True

    # Real audio + large asymmetric DC bias must match clean zero-DC metrics.
    t = np.arange(n, dtype=np.float64) / sr
    clean_tone = (
        0.25 * np.sin(2.0 * math.pi * 60.0 * t)
        + 0.20 * np.sin(2.0 * math.pi * 1000.0 * t)
    )
    clean_stereo = np.column_stack([clean_tone, clean_tone])
    biased_stereo = np.column_stack([clean_tone + 0.6, clean_tone - 0.4])

    res_clean = mc.critique_samples(clean_stereo, sr, bpm=120.0)
    res_biased = mc.critique_samples(biased_stereo, sr, bpm=120.0)
    assert res_biased["silent"] is False
    assert res_biased["dc_offset"] == pytest.approx(0.6, abs=1e-3)
    assert res_biased["low_end"]["mud_to_midhigh_db"] == pytest.approx(
        res_clean["low_end"]["mud_to_midhigh_db"], abs=0.1
    )
    assert res_biased["arrangement"]["bars"][0]["rms_db"] == pytest.approx(
        res_clean["arrangement"]["bars"][0]["rms_db"], abs=0.1
    )
    assert res_biased["arrangement"]["bars"][0]["centroid_hz"] == pytest.approx(
        res_clean["arrangement"]["bars"][0]["centroid_hz"], abs=5.0
    )


def test_percussion_guard_zero_false_clashes_on_clean_drums_only_loop():
    """[M10] Clean kick + 200Hz snare + hi-hat loop emits 0 tonal clashes; real dissonant notes still flag."""
    np, _sf = _audio_deps()
    from scipy import signal

    sr = 44100
    dur = 8.0
    t = np.arange(int(dur * sr), dtype=np.float64) / sr
    rng = np.random.default_rng(123)

    drums = np.zeros_like(t)
    sos_hat = signal.butter(4, 6000.0, btype="highpass", fs=sr, output="sos")
    for bar in range(4):
        for beat in (0, 2):
            idx = int((bar * 2.0 + beat * 0.5) * sr)
            kl = int(0.18 * sr)
            tk = np.arange(kl, dtype=np.float64) / sr
            ph = 2.0 * math.pi * (55.0 * tk + 120.0 * (1.0 - np.exp(-tk * 30.0)) / 30.0)
            drums[idx : idx + kl] += 0.80 * np.sin(ph) * np.exp(-tk * 16.0)
        for beat in (1, 3):
            idx = int((bar * 2.0 + beat * 0.5) * sr)
            sl = int(0.18 * sr)
            ts = np.arange(sl, dtype=np.float64) / sr
            drums[idx : idx + sl] += 0.50 * (
                0.50 * np.sin(2.0 * math.pi * 200.0 * ts) * np.exp(-ts * 20.0)
                + 0.50 * rng.standard_normal(sl) * np.exp(-ts * 22.0)
            )
        for step in range(8):
            idx = int((bar * 2.0 + step * 0.25) * sr)
            hl = int(0.05 * sr)
            th = np.arange(hl, dtype=np.float64) / sr
            hat = signal.sosfilt(sos_hat, rng.standard_normal(hl)) * np.exp(-th * 60.0) * 0.25
            drums[idx : idx + hl] += hat

    drums_stereo = np.column_stack([drums, drums])
    for ek in (None, "C major", "C# major"):
        res_drums = mc.analyze_tonal_and_harmonic_clash(drums_stereo, sr, expected_key=ek, bpm=120.0)
        assert not any(i["category"] == "tonal_clash" for i in res_drums["issues"]), (ek, res_drums["issues"])
        assert res_drums["clash_windows"] == []

    # Real dissonant F#4 note over C-major chords WITH drums on top must still trigger tonal_clash!
    chords = (
        0.22 * np.sin(2.0 * math.pi * 261.6256 * t)
        + 0.22 * np.sin(2.0 * math.pi * 329.6276 * t)
        + 0.22 * np.sin(2.0 * math.pi * 391.9954 * t)
    )
    mixed = drums * 0.5 + chords
    bar3 = (t >= 4.0) & (t < 6.0)
    mixed[bar3] += 0.50 * np.sin(2.0 * math.pi * 369.9944 * t[bar3])
    res_mix = mc.analyze_tonal_and_harmonic_clash(
        np.column_stack([mixed, mixed]), sr, expected_key="C major", bpm=120.0
    )
    assert any(i["category"] == "tonal_clash" and i["bar"] == 3 for i in res_mix["issues"])


def test_early_validation_before_live_capture_and_audio_load(tmp_path, monkeypatch):
    """[M5] Invalid bpm / expected_key raise before _capture_live_section or load_audio_samples."""
    _audio_deps()
    tools = _all_critique_tools()

    monkeypatch.setattr(
        mc,
        "load_audio_samples",
        lambda *_a, **_kw: pytest.fail("load_audio_samples must not run on invalid bpm/key"),
    )
    for bad_kw in (
        {"bpm": -120.0},
        {"bpm": 0.0},
        {"bpm": float("nan")},
        {"bpm": float("inf")},
        {"expected_key": "H# bogus"},
    ):
        with pytest.raises(ValueError):
            mc.critique_audio(tmp_path / "never_loaded.wav", **bad_kw)

    monkeypatch.setattr(mixer_tools, "get_client", lambda: pytest.fail("get_client must not run on invalid args"))
    monkeypatch.setattr(
        mixer_tools,
        "_capture_live_section",
        lambda *_a, **_kw: pytest.fail("_capture_live_section must not run on invalid args"),
    )
    for bad_kw in (
        {"bpm": -10.0},
        {"bpm": float("nan")},
        {"expected_key": "Z minor"},
    ):
        with pytest.raises(ValueError):
            tools["mixer_critique_mix"](duration_sec=2.0, **bad_kw)


def test_audio_musical_critique_tilde_expansion_parity(tmp_path, monkeypatch):
    """[M6] ~/file.wav works identically in audio_musical_critique and mixer_critique_mix."""
    np, sf = _audio_deps()
    tools = _all_critique_tools()
    fake_home = tmp_path / "fake_home"
    fake_home.mkdir()
    monkeypatch.setenv("HOME", str(fake_home))
    monkeypatch.setenv("USERPROFILE", str(fake_home))
    monkeypatch.setenv(path_guard.ALLOWED_DIRS_ENV, str(fake_home))

    sr = 22050
    t = np.arange(sr * 2, dtype=np.float64) / sr
    sig = 0.3 * np.sin(2.0 * math.pi * 261.63 * t)
    mix_wav = fake_home / "mix_tilde.wav"
    ref_wav = fake_home / "ref_tilde.wav"
    sf.write(str(mix_wav), np.column_stack([sig, sig]), sr)
    sf.write(str(ref_wav), np.column_stack([sig, sig]), sr)

    res_audio = tools["audio_musical_critique"](path="~/mix_tilde.wav", reference_path="~/ref_tilde.wav")
    res_mixer = tools["mixer_critique_mix"](audio_path="~/mix_tilde.wav", reference_path="~/ref_tilde.wav")
    assert res_audio["ok"] is True and res_audio["reference_comparison"] is not None
    assert res_mixer["ok"] is True and res_mixer["reference_comparison"] is not None
    assert res_audio["overall_score"] == res_mixer["overall_score"]


def test_edge_cases_hyphen_key_short_clip_consistency_and_no_dup_bar_labels(tmp_path):
    """[L13] C-minor parses, short-clip scores align + validate reference_path, and bpm=None avoids dup bar=1."""
    np, _sf = _audio_deps()

    # Hyphenated keys parse cleanly; pure punctuation rejects cleanly.
    assert mc._parse_key("C-minor") == (0, "minor", "C minor")
    assert mc._parse_key("F#-harmonic-minor") == (6, "harmonic_minor", "F# harmonic_minor")
    with pytest.raises(ValueError):
        mc._parse_key("C---")

    # Short clip (< MIN_CRITIQUE_SECONDS): all 4 sub-analyzers + overall_score agree on 50.0,
    # and missing reference_path still raises FileNotFoundError before early return!
    sr = 44100
    t_short = np.arange(int(0.1 * sr), dtype=np.float64) / sr
    short_sig = np.column_stack([0.3 * np.sin(2.0 * math.pi * 60.0 * t_short)] * 2)
    res_short = mc.critique_samples(short_sig, sr)
    assert res_short["too_short"] is True
    assert res_short["overall_score"] == 50.0
    assert all(v == 50.0 for v in res_short["sub_scores"].values())
    assert res_short["low_end"]["too_short"] is True and res_short["low_end"]["score"] == 50.0
    assert res_short["groove"]["too_short"] is True and res_short["groove"]["score"] == 50.0
    assert res_short["tonal"]["too_short"] is True and res_short["tonal"]["score"] == 50.0
    assert res_short["arrangement"]["too_short"] is True and res_short["arrangement"]["score"] == 50.0

    with pytest.raises(FileNotFoundError):
        mc.critique_samples(short_sig, sr, reference_path=tmp_path / "missing_ref.wav")
    with pytest.raises(FileNotFoundError):
        mc.critique_samples(np.zeros((sr, 2)), sr, reference_path=tmp_path / "missing_ref.wav")

    # bpm=None with clashes across 0..2s must NOT emit duplicate bar=1 labels.
    t3 = np.arange(int(3.0 * sr), dtype=np.float64) / sr
    clashing = (
        0.4 * np.sin(2.0 * math.pi * 369.9944 * t3)  # F#4
        + 0.3 * np.sin(2.0 * math.pi * 554.3653 * t3)  # C#5
    )
    res_nobpm = mc.analyze_tonal_and_harmonic_clash(
        np.column_stack([clashing, clashing]), sr, expected_key="C major", bpm=None
    )
    assert len(res_nobpm["clash_windows"]) >= 2
    assert all(w["bar"] is None for w in res_nobpm["clash_windows"])
    assert len({w["window"] for w in res_nobpm["clash_windows"]}) == len(res_nobpm["clash_windows"])
    full_nobpm = mc.critique_samples(
        np.column_stack([clashing, clashing]), sr, expected_key="C major", bpm=None
    )
    for rec in full_nobpm["recommendations"]:
        assert "bar None" not in rec["why"]


# ---------------------------------------------------------------------------
# 8. Review Fix Wave WF-3 regressions: WR2-C3, WR2-M1, WR2-L3
# ---------------------------------------------------------------------------


def test_sustained_bass_808_clash_detection_and_clean_sub_precision_wr2_c3():
    """[WR2-C3] Out-of-key 60-175 Hz 808 is caught even with quiet diatonic pads; in-key 808 stays clean."""
    np, _sf = _audio_deps()
    sr = 44100
    t = np.arange(int(8.0 * sr), dtype=np.float64) / sr
    pad = 0.09 * (
        np.sin(2.0 * math.pi * 220.0 * t)
        + np.sin(2.0 * math.pi * 261.6256 * t)
        + np.sin(2.0 * math.pi * 329.6276 * t)
    )
    # Bar 3 has sustained out-of-key C#2/C#3 808 while bars 1, 2, 4 play clean in-key A2 (110 Hz).
    bass = np.where(
        (t >= 4.0) & (t < 6.0),
        0.65 * np.sin(2.0 * math.pi * 69.2957 * t) + 0.30 * np.sin(2.0 * math.pi * 138.5913 * t),
        0.60 * np.sin(2.0 * math.pi * 110.0 * t),
    )
    mix = np.column_stack([pad + bass, pad + bass])
    res = mc.analyze_tonal_and_harmonic_clash(mix, sr, expected_key="A minor", bpm=120.0)
    assert [w["bar"] for w in res["clash_windows"]] == [3]
    assert "C#" in res["clash_windows"][0]["clashing_notes"]
    assert res["clash_windows"][0]["band"] == "bass"
    assert res["score"] < 100.0
    assert any(i["category"] == "tonal_clash" and i["bar"] == 3 for i in res["issues"])


def test_musical_critique_log_and_facade_monkeypatch_parity_wr2_m1(monkeypatch):
    """[WR2-M1] musical_critique.log exists and monkeypatching helpers on `musical_critique` takes effect."""
    np, _sf = _audio_deps()
    assert hasattr(mc, "log") and mc.log.name == "fl_studio_mcp.musical_critique"

    sr = 22050
    t = np.arange(int(2.0 * sr), dtype=np.float64) / sr
    sig = np.column_stack([0.3 * np.sin(2.0 * math.pi * 220.0 * t)] * 2)

    hits: dict[str, int] = {
        "bandpass": 0,
        "stft": 0,
        "infer_key": 0,
        "parse_key": 0,
        "sanitize": 0,
        "prepare_dc": 0,
    }
    orig_bp = mc._bandpass
    orig_stft = mc._stft_magnitude
    orig_ks = mc._infer_key_ks
    orig_pk = mc._parse_key
    orig_san = mc._sanitize_json
    orig_prep = mc._prepare_audio_with_dc

    def wrap_bp(*a, **kw):
        hits["bandpass"] += 1
        return orig_bp(*a, **kw)

    def wrap_stft(*a, **kw):
        hits["stft"] += 1
        return orig_stft(*a, **kw)

    def wrap_ks(*a, **kw):
        hits["infer_key"] += 1
        return orig_ks(*a, **kw)

    def wrap_pk(*a, **kw):
        hits["parse_key"] += 1
        return orig_pk(*a, **kw)

    def wrap_san(*a, **kw):
        hits["sanitize"] += 1
        return orig_san(*a, **kw)

    def wrap_prep(*a, **kw):
        hits["prepare_dc"] += 1
        return orig_prep(*a, **kw)

    monkeypatch.setattr(mc, "_bandpass", wrap_bp)
    monkeypatch.setattr(mc, "_stft_magnitude", wrap_stft)
    monkeypatch.setattr(mc, "_infer_key_ks", wrap_ks)
    monkeypatch.setattr(mc, "_parse_key", wrap_pk)
    monkeypatch.setattr(mc, "_sanitize_json", wrap_san)
    monkeypatch.setattr(mc, "_prepare_audio_with_dc", wrap_prep)

    res = mc.critique_samples(sig, sr, bpm=120.0, expected_key="A minor")
    assert res["ok"] is True
    assert all(v > 0 for v in hits.values()), hits


def test_infer_key_ks_subnormal_blas_safety_wr2_l3():
    """[WR2-L3] _infer_key_ks flushes subnormals and guards np.dot under strict FP errstate."""
    np, _sf = _audio_deps()
    subnormal_chroma = np.array([1e-320, 0.0, 1e-318, 0.0, 0.5, 0.0, 0.0, 0.8, 0.0, 0.0, 0.0, 1e-315], dtype=np.float64)
    root, scale, conf = mc._infer_key_ks(subnormal_chroma)
    assert 0 <= root <= 11
    assert scale in ("major", "minor")
    assert math.isfinite(conf) and 0.0 <= conf <= 1.0
