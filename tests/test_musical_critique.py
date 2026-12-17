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
