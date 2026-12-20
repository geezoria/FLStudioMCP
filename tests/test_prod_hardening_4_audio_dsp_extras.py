"""Wave PROD-4 regression & fuzz tests: Audio DSP accuracy, 5.1 downmix, strict JSON, and [audio] hints."""

from __future__ import annotations

import builtins
import json
import math
import os
import struct
import subprocess
import sys
import textwrap
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import soundfile as sf

from fl_studio_mcp import (
    audio_analysis,
    closed_loop_sound,
    compose_context,
    ears_pro,
    flp_builder,
    flp_preview,
    live_audio,
    loudness,
    mix_converge,
    music_theory,
    musical_critique,
    reference_mix_match,
    stem_separation,
    stem_transcription,
    vocal_engine,
    voice_to_midi,
)
from fl_studio_mcp.tools import voice as voice_tools


class _Registrar:
    def __init__(self) -> None:
        self.tools: dict[str, Any] = {}

    def _dec(self, *_a: Any, **_kw: Any):
        def wrap(fn: Any) -> Any:
            self.tools[fn.__name__] = fn
            return fn

        return wrap

    read = write = _dec


def _voice_tools_map() -> dict[str, Any]:
    reg = _Registrar()
    voice_tools.register(reg)
    return reg.tools


def _write_wav(path: Path, data: np.ndarray, sr: int = 48000, *, subtype: str = "FLOAT") -> Path:
    sf.write(str(path), data, sr, subtype=subtype)
    return path


def _make_5_1_center_lfe_wav(path: Path, sr: int = 48000, seconds: float = 1.5) -> Path:
    """Create a 6-channel 5.1 WAV with L=0, R=0, Ls=0, Rs=0 and real musical energy ONLY in C & LFE."""
    n = int(round(sr * seconds))
    t = np.arange(n, dtype=np.float64) / float(sr)
    arr = np.zeros((n, 6), dtype=np.float32)
    # Channel 2 = Center (440 Hz vocal/lead), Channel 3 = LFE (65 Hz sub)
    arr[:, 2] = (0.45 * np.sin(2.0 * math.pi * 440.0 * t)).astype(np.float32)
    arr[:, 3] = (0.40 * np.sin(2.0 * math.pi * 65.0 * t)).astype(np.float32)
    return _write_wav(path, arr, sr, subtype="PCM_24")


# ---------------------------------------------------------------------------
# [P0-1] True-Peak Accuracy: Zero +1.09 dBTP False Clipping on Clean Loops & DC
# ---------------------------------------------------------------------------


def test_p0_1_true_peak_no_false_clipping_on_clean_loops_and_dc(tmp_path: Path) -> None:
    sr = 48000
    amp = 10.0 ** (-1.0 / 20.0)  # Exact -1.0 dBFS
    n = np.arange(sr * 2, dtype=np.float64)

    # 1. Clean -1.0 dBFS cosine loop (starts & ends at non-zero peak, previously triggered +1.09 dBTP Gibbs spike).
    cos_sig = amp * np.cos(2.0 * math.pi * 440.0 * n / sr)
    cos_wav = _write_wav(tmp_path / "cos_loop.wav", np.column_stack((cos_sig, cos_sig)), sr)
    d_cos = loudness.measure(str(cos_wav))
    assert d_cos["sample_peak_dbfs"] == pytest.approx(-1.0, abs=0.01)
    assert d_cos["true_peak_dbtp"] <= -0.95
    assert d_cos["true_peak_dbtp"] - d_cos["sample_peak_dbfs"] < 0.05

    # Clean -1.1 dBFS cosine loop passes Spotify's strict -1.0 dBTP ceiling (previously failed at ~0.0 dBTP!).
    amp_safe = 10.0 ** (-1.1 / 20.0)
    safe_wav = _write_wav(tmp_path / "cos_loop_safe.wav", np.column_stack((amp_safe * np.cos(2.0 * math.pi * 440.0 * n / sr),) * 2), sr)
    d_safe = loudness.measure(str(safe_wav))
    assert d_safe["true_peak_dbtp"] <= -1.0
    assert d_safe["delivery_compliance"]["platforms"]["spotify"]["true_peak_ok"] is True

    # 2. Pure -1.0 dBFS DC (constant non-zero edges).
    dc_sig = np.full((sr, 2), amp, dtype=np.float64)
    dc_wav = _write_wav(tmp_path / "dc_minus1.wav", dc_sig, sr)
    d_dc = loudness.measure(str(dc_wav))
    assert d_dc["sample_peak_dbfs"] == pytest.approx(-1.0, abs=0.01)
    assert d_dc["true_peak_dbtp"] <= -0.95

    # 3. Real Nyquist/2 inter-sample peak (fs/4 sine at 45 deg) MUST still detect ~+3.0 dB ISP!
    isp = 0.99 * np.sin(2.0 * math.pi * n / 4.0 + math.pi / 4.0)
    isp_wav = _write_wav(tmp_path / "isp_fs4.wav", np.column_stack((isp, isp)), sr)
    d_isp = loudness.measure(str(isp_wav))
    overshoot = d_isp["true_peak_dbtp"] - d_isp["sample_peak_dbfs"]
    assert 2.8 <= overshoot <= 3.25
    assert d_isp["true_peak_dbtp"] > -0.2

    # 4. ears_pro section analysis also avoids false boundary clipping on clean -1.0 dBFS cosine loop.
    sec = ears_pro.analyze_sections(cos_wav, bpm=120.0, bars_per_section=1)
    assert all(s["true_peak_dbtp"] <= -0.95 for s in sec["sections"])


# ---------------------------------------------------------------------------
# [P0-2] Multichannel / 5.1 Surround Stereo Fold-Down (No Silent Center/LFE Drop)
# ---------------------------------------------------------------------------


def test_p0_2_downmix_to_stereo_itu_bs775_and_arbitrary_channels() -> None:
    c_w = 1.0 / math.sqrt(2.0)
    norm_51 = 1.0 + c_w + 0.5 + c_w

    # 6ch 5.1 [L, R, C, LFE, Ls, Rs]: check every individual channel survives with exact ITU BS.775 weights.
    probe = np.eye(6, dtype=np.float64)
    dm = loudness.downmix_to_stereo(probe)
    assert dm.shape == (6, 2)
    assert dm[0] == pytest.approx([1.0 / norm_51, 0.0])         # L
    assert dm[1] == pytest.approx([0.0, 1.0 / norm_51])         # R
    assert dm[2] == pytest.approx([c_w / norm_51, c_w / norm_51])  # C
    assert dm[3] == pytest.approx([0.5 / norm_51, 0.5 / norm_51])  # LFE
    assert dm[4] == pytest.approx([c_w / norm_51, 0.0])         # Ls
    assert dm[5] == pytest.approx([0.0, c_w / norm_51])         # Rs

    # Peak safety: all 6 channels at full scale +1.0 must never clip > 1.0!
    full = np.ones((16, 6), dtype=np.float32)
    dm_const = loudness.downmix_to_stereo(full)
    assert dm_const.dtype == np.float32
    assert float(np.max(np.abs(dm_const))) <= 1.0 + 1e-6
    dm_peak = loudness.downmix_to_stereo(full, normalize="peak")
    assert float(np.max(np.abs(dm_peak))) <= 1.0 + 1e-6

    # Arbitrary >2 channels (3ch, 4ch, 5ch, 8ch): every channel must contribute non-zero energy.
    for ch in (3, 4, 5, 8):
        eye = np.eye(ch, dtype=np.float64)
        out = loudness.downmix_to_stereo(eye)
        assert out.shape == (ch, 2)
        for idx in range(ch):
            assert float(np.sum(np.abs(out[idx]))) > 0.0, f"channel {idx}/{ch} dropped!"


def test_p0_2_5_1_center_lfe_only_wav_preserved_across_all_dsp_modules(tmp_path: Path) -> None:
    wav_51 = _make_5_1_center_lfe_wav(tmp_path / "surround_51.wav")

    # 1. loudness.measure accepts 5.1 and hears C + LFE (previously rejected >2ch!).
    loud = loudness.measure(str(wav_51))
    assert loud["channels"] == 6
    assert loud["integrated_lufs"] is not None and loud["integrated_lufs"] > -40.0
    json.dumps(loud, allow_nan=False)

    # 2. stem_separation._read_stereo_audio folds C + LFE instead of silent [:, :2].
    st_arr, st_sr = stem_separation._read_stereo_audio(wav_51)
    assert st_sr == 48000 and st_arr.shape[1] == 2
    assert float(np.max(np.abs(st_arr))) > 0.1

    # 3. musical_critique loads & critiques 5.1 non-silently (both soundfile & stdlib WAV paths).
    mc_res = musical_critique.critique_audio(wav_51)
    assert mc_res["silent"] is False
    std_arr, std_sr = musical_critique._phase_groove._read_wav_stdlib(wav_51, 5.0)
    assert std_sr == 48000 and std_arr.shape[1] == 2 and float(np.max(np.abs(std_arr))) > 0.1

    # 4. stem_transcription preserves C + LFE in both soundfile and stdlib readers.
    tx_arr, _ = stem_transcription._load_stereo_audio(wav_51)
    tx_std, _ = stem_transcription._read_wav_stdlib_stereo(wav_51)
    assert tx_arr.shape[1] == 2 and float(np.max(np.abs(tx_arr))) > 0.1
    assert tx_std.shape[1] == 2 and float(np.max(np.abs(tx_std))) > 0.1

    # 5. ears_pro._read_audio & band_spectrum preserve C + LFE.
    ep_arr, ep_sr = ears_pro._read_audio(wav_51)
    assert ep_sr == 48000 and ep_arr.shape[1] == 2 and float(np.max(np.abs(ep_arr))) > 0.1
    spec = ears_pro.band_spectrum(wav_51)
    assert max(spec["relative_db"]) > -30.0

    # 6. live_audio.analyze_masking accepts 5.1 & _convert_pcm_to_f32_stereo folds LFE/Ls/Rs.
    mask = live_audio.analyze_masking(wav_51, wav_51)
    assert mask["ok"] is True and mask["rms_a_dbfs"] is not None and mask["rms_a_dbfs"] > -40.0
    lfe_only = np.array([[0.0, 0.0, 0.0, 0.5, 0.0, 0.0]], dtype="<f4").tobytes()
    out_bytes, out_ch = live_audio._convert_pcm_to_f32_stereo(lfe_only, 6, 32, True)
    assert out_ch == 2
    out_lfe = np.frombuffer(out_bytes, dtype="<f4").reshape(1, 2)
    assert np.allclose(out_lfe[0], [0.25, 0.25], atol=1e-5)


# ---------------------------------------------------------------------------
# [P0-3] Strict RFC 8259 JSON Compliance — Zero NaN / Inf Leaked
# ---------------------------------------------------------------------------


def test_p0_3_strict_json_finite_guards_across_closed_loop_mix_and_voice() -> None:
    tgt_sound = closed_loop_sound.SOUND_TARGET_PROFILES["plucky_lead"]
    for bad_measured in (
        {"silent": True},
        {"ok": False},
        {"centroid_hz": float("nan")},
        {"centroid_hz": float("inf")},
        {},
    ):
        scored = closed_loop_sound.score_timbral_distance(bad_measured, tgt_sound)
        assert scored["valid"] is False
        assert scored["distance"] is None
        dumped = json.dumps(scored, allow_nan=False)
        assert "NaN" not in dumped and "Infinity" not in dumped

    tgt_mix = mix_converge.resolve_target(profile="modern_trap")
    corrupt_meas = {
        "integrated_lufs": float("nan"),
        "true_peak_dbtp": float("inf"),
        "width_side_mid": float("-inf"),
        "low_end_correlation": float("nan"),
        "bands": {
            "Sub": {"relative_db": float("nan")},
            "Bass": {"relative_db": float("inf")},
        },
    }
    mix_scored = mix_converge.score_measurement(corrupt_meas, tgt_mix)
    assert mix_scored["lufs_delta_db"] is None
    assert mix_scored["true_peak_dbtp"] is None
    assert mix_scored["width_delta"] is None
    assert mix_scored["low_end_correlation"] is None
    assert mix_scored["band_deltas_db"] == {}
    assert math.isfinite(mix_scored["composite_error"])
    json.dumps(mix_scored, allow_nan=False)

    # voice_to_midi.Note.as_piano_roll_note rejects invalid bpm / quarters_per_bar / non-finite times.
    valid_note = voice_to_midi.Note(60, 0.5, 0.25, velocity=0.8)
    for bad_bpm in (0, -120.0, float("nan"), float("inf"), True):
        with pytest.raises(ValueError):
            valid_note.as_piano_roll_note(bpm=bad_bpm)  # type: ignore[arg-type]
    for bad_qpb in (0, -4.0, float("nan"), float("inf"), False):
        with pytest.raises(ValueError):
            valid_note.as_piano_roll_note(quarters_per_bar=bad_qpb)  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        valid_note.as_piano_roll_note(time_offset_bars=float("nan"))
    with pytest.raises(ValueError):
        voice_to_midi.Note(60, float("nan"), 0.5).as_piano_roll_note()
    with pytest.raises(ValueError):
        voice_to_midi.Note(60, 0.0, float("inf")).as_piano_roll_note()

    # tools/voice.py voice_to_piano_roll & voice_notes_to_piano_roll reject bad bpm & non-finite times.
    vtools = _voice_tools_map()
    for bad_bpm in (0.0, -90.0, float("nan"), float("inf")):
        with pytest.raises(ValueError, match="bpm"):
            vtools["voice_to_piano_roll"](bpm=bad_bpm)
        with pytest.raises(ValueError, match="bpm"):
            vtools["voice_notes_to_piano_roll"](
                notes=[{"midi": 60, "start_sec": 0.0, "duration_sec": 0.5}],
                bpm=bad_bpm,
            )
    with pytest.raises(ValueError, match="start_sec"):
        vtools["voice_notes_to_piano_roll"](
            notes=[{"midi": 60, "start_sec": float("nan"), "duration_sec": 0.5}],
            bpm=120.0,
        )
    with pytest.raises(ValueError, match="duration_sec"):
        vtools["voice_notes_to_piano_roll"](
            notes=[{"midi": 60, "start_sec": 0.0, "duration_sec": float("inf")}],
            bpm=120.0,
        )


# ---------------------------------------------------------------------------
# [P0-4] Eliminate ZeroDivisionError, KeyError & Silent Bad-Root Parsing
# ---------------------------------------------------------------------------


def test_p0_4_zero_division_key_error_and_bad_root_guards() -> None:
    # compose_context: beats_per_bar validated cleanly (never ZeroDivisionError).
    note = {"midi": 60, "start_beats": 2.0, "duration_beats": 1.0}
    for bad_bpb in (0.0, -4.0, 0.5, 16.5, float("nan"), float("inf"), True):
        with pytest.raises(ValueError, match="beats_per_bar"):
            compose_context._extract_note_bar_coords(note, beats_per_bar=bad_bpb)  # type: ignore[arg-type]
        with pytest.raises(ValueError, match="beats_per_bar"):
            compose_context.normalize_notes([], beats_per_bar=bad_bpb)  # type: ignore[arg-type]

    # voice_to_midi.quantize rejects non-positive / non-finite grid_sec & non-finite strength.
    notes = [voice_to_midi.Note(60, 0.13, 0.25)]
    for bad_grid in (0.0, -0.25, float("nan"), float("inf"), True):
        with pytest.raises(ValueError, match="grid_sec"):
            voice_to_midi.quantize(notes, grid_sec=bad_grid)  # type: ignore[arg-type]
    for bad_str in (float("nan"), float("inf"), True):
        with pytest.raises(ValueError, match="strength"):
            voice_to_midi.quantize(notes, grid_sec=0.125, strength=bad_str)  # type: ignore[arg-type]

    # voice_to_midi._scale_pcs delegates to music_theory.lookup_scale (with pentatonic aliases) and raises ValueError.
    assert voice_to_midi._scale_pcs(0, "pentatonic_maj") == {0, 2, 4, 7, 9}
    assert voice_to_midi._scale_pcs(0, "pentatonic_min") == {0, 3, 5, 7, 10}
    assert voice_to_midi._scale_pcs(0, "lydian") == {0, 2, 4, 6, 7, 9, 11}
    assert voice_to_midi._scale_pcs(0, "phrygian") == {0, 1, 3, 5, 7, 8, 10}
    with pytest.raises(ValueError, match="unknown scale"):
        voice_to_midi._scale_pcs(0, "definitely_not_a_scale")

    # voice_to_midi._note_name_to_pc requires full match (never silently parses "Garbage" as "G").
    assert voice_to_midi._note_name_to_pc("c#4") == 1
    assert voice_to_midi._note_name_to_pc("Bb-1") == 10
    for bad_name in ("Garbage", "Apple", "C##", "H", "", "C4extra", "G major", 42):
        with pytest.raises(ValueError, match="unknown note name"):
            voice_to_midi._note_name_to_pc(bad_name)  # type: ignore[arg-type]


# ---------------------------------------------------------------------------
# [P1-1] Actionable pip install "flmcp-studio[audio]" Hints Without [audio]
# ---------------------------------------------------------------------------


def _block_audio_imports(monkeypatch: pytest.MonkeyPatch, blocked: set[str]) -> None:
    real_import = builtins.__import__

    def fake_import(name: str, globals=None, locals=None, fromlist=(), level=0):
        top = name.split(".")[0]
        if top in blocked:
            raise ModuleNotFoundError(f"No module named '{top}'", name=top)
        return real_import(name, globals, locals, fromlist, level)

    monkeypatch.setattr(builtins, "__import__", fake_import)


def test_p1_1_actionable_audio_extra_hints_when_deps_missing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Prepare minimal valid FLP and WAV BEFORE blocking audio imports.
    flp_path = tmp_path / "mini.flp"
    flp_builder.build_flp(
        flp_path,
        tempo=120.0,
        channels=[{"name": "Lead", "kind": "generator", "plugin": "Sytrus"}],
        patterns=[{"index": 1, "notes": [{"channel": 0, "midi": 60, "start_bar": 0.0, "length_bars": 0.5}]}],
        auto_graft_factory=False,
        overwrite=True,
        dry_run=False,
    )
    wav_path = _write_wav(tmp_path / "sample.wav", np.zeros((4800, 2), dtype=np.float32), 48000)

    _block_audio_imports(monkeypatch, {"numpy", "scipy", "soundfile", "librosa"})

    with pytest.raises(RuntimeError, match=r'pip install "flmcp-studio\[audio\]"'):
        flp_preview.render_flp_preview(flp_path, output_path=tmp_path / "out.wav", overwrite=True)

    with pytest.raises(RuntimeError, match=r'pip install "flmcp-studio\[audio\]"'):
        vocal_engine.plan_acapella_match(wav_path, project_bpm=120.0)

    with pytest.raises(RuntimeError, match=r'pip install "flmcp-studio\[audio\]"'):
        reference_mix_match.analyze_audio_mix_profile(wav_path)

    with pytest.raises(RuntimeError, match=r'pip install "flmcp-studio\[audio\]"'):
        mix_converge.resolve_target(reference_path=str(wav_path))


def test_p1_1_gui_voice_guards_top_level_numpy_import() -> None:
    src_dir = str(Path(loudness.__file__).resolve().parents[1])
    code = textwrap.dedent(
        f"""
        import builtins, sys
        sys.path.insert(0, {src_dir!r})
        real_import = builtins.__import__
        def fake_import(name, globals=None, locals=None, fromlist=(), level=0):
            if name.split(".")[0] == "numpy":
                raise ModuleNotFoundError("No module named 'numpy'", name="numpy")
            return real_import(name, globals, locals, fromlist, level)
        builtins.__import__ = fake_import
        import fl_studio_mcp.gui_voice
        """
    )
    env = {**os.environ, "FLMCP_PERSIST_STATE": "0"}
    proc = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, env=env)
    assert proc.returncode == 1
    assert 'pip install "flmcp-studio[audio]"' in proc.stderr
    assert "Traceback" not in proc.stderr


# ---------------------------------------------------------------------------
# [P1-2 / P2-2] Clean Corrupt / 0-Byte WAV Decoding & Zero Windows Handle Leaks
# ---------------------------------------------------------------------------


def test_p1_2_empty_and_corrupt_wav_clean_valueerror_and_zero_handle_leaks(tmp_path: Path) -> None:
    empty_wav = tmp_path / "empty.wav"
    empty_wav.write_bytes(b"")

    corrupt_wav = tmp_path / "corrupt.wav"
    corrupt_wav.write_bytes(b"RIFF\x24\x00\x00\x00WAVEfmt \x10\x00\x00\x00NOT_VALID_AUDIO_DATA")

    # 1. 0-byte WAV rejected upfront with ValueError("Audio file is empty: ...") everywhere.
    empty_callers = [
        lambda: loudness.measure(str(empty_wav)),
        lambda: stem_separation._read_stereo_audio(empty_wav),
        lambda: musical_critique.load_audio_samples(empty_wav),
        lambda: musical_critique._phase_groove._read_wav_stdlib(empty_wav, 5.0),
        lambda: ears_pro._read_audio(empty_wav),
        lambda: ears_pro.band_spectrum(empty_wav),
        lambda: live_audio._band_energies_db(empty_wav),
        lambda: stem_transcription._load_stereo_audio(empty_wav),
        lambda: reference_mix_match.analyze_audio_mix_profile(empty_wav),
        lambda: audio_analysis.load_audio(empty_wav),
        lambda: voice_to_midi.transcribe_monophonic(empty_wav),
    ]
    for fn in empty_callers:
        with pytest.raises(ValueError, match="Audio file is empty"):
            fn()

    # 2. Corrupt WAV raises clean ValueError everywhere (never LibsndfileError / EOFError / wave.Error).
    corrupt_callers = [
        lambda: loudness.measure(str(corrupt_wav)),
        lambda: stem_separation._read_stereo_audio(corrupt_wav),
        lambda: musical_critique.load_audio_samples(corrupt_wav),
        lambda: musical_critique._phase_groove._read_wav_stdlib(corrupt_wav, 5.0),
        lambda: ears_pro._read_audio(corrupt_wav),
        lambda: ears_pro.band_spectrum(corrupt_wav),
        lambda: live_audio._band_energies_db(corrupt_wav),
        lambda: stem_transcription._load_stereo_audio(corrupt_wav),
        lambda: audio_analysis.load_audio(corrupt_wav),
        lambda: voice_to_midi.transcribe_monophonic(corrupt_wav),
    ]
    for fn in corrupt_callers:
        with pytest.raises(ValueError, match="Could not decode audio file"):
            fn()

    # 3. Zero Windows OS file-handle leaks: corrupt_wav can be unlinked immediately!
    corrupt_wav.unlink()
    assert not corrupt_wav.exists()


# ---------------------------------------------------------------------------
# [P1-3] Reject Non-Finite (NaN/Inf) 32-Bit Float WAVs
# ---------------------------------------------------------------------------


def test_p1_3_rejects_non_finite_float32_wavs(tmp_path: Path) -> None:
    sr = 48000
    t = np.arange(sr, dtype=np.float32) / float(sr)
    sig = (0.3 * np.sin(2.0 * math.pi * 440.0 * t)).astype(np.float32)
    stereo = np.column_stack((sig, sig))
    stereo[1000, 0] = np.float32(np.nan)
    stereo[2000, 1] = np.float32(np.inf)
    nan_wav = _write_wav(tmp_path / "blown_vst.wav", stereo, sr, subtype="FLOAT")

    with pytest.raises(ValueError, match="non-finite"):
        musical_critique.critique_audio(nan_wav)
    with pytest.raises(ValueError, match="non-finite"):
        musical_critique.load_audio_samples(nan_wav)
    with pytest.raises(ValueError, match="non-finite"):
        musical_critique._phase_groove._read_wav_stdlib(nan_wav, 5.0)
    with pytest.raises(ValueError, match="non-finite"):
        ears_pro._read_audio(nan_wav)
    with pytest.raises(ValueError, match="non-finite"):
        ears_pro.analyze_sections(nan_wav, bpm=120.0)
    with pytest.raises(ValueError, match="non-finite"):
        ears_pro.band_spectrum(nan_wav)


# ---------------------------------------------------------------------------
# [P1-4] Cancellation-Free width_side_mid
# ---------------------------------------------------------------------------


def test_p1_4_cancellation_free_width_side_mid(tmp_path: Path) -> None:
    sr = 48000
    t = np.arange(sr, dtype=np.float64) / float(sr)
    s = 0.4 * np.sin(2.0 * math.pi * 440.0 * t)

    # Pure out-of-phase (L = -R): mid == 0 -> width_side_mid MUST be None (not 1e7 cancellation artifact).
    oop_wav = _write_wav(tmp_path / "pure_side.wav", np.column_stack((s, -s)), sr)
    d_oop = loudness.measure(str(oop_wav))
    assert d_oop["width_side_mid"] is None
    json.dumps(d_oop, allow_nan=False)

    # Pure dual-mono (L = R): side == 0 -> width_side_mid == 0.0 exactly.
    mono_wav = _write_wav(tmp_path / "pure_mid.wav", np.column_stack((s, s)), sr)
    d_mono = loudness.measure(str(mono_wav))
    assert d_mono["width_side_mid"] == 0.0

    # Hard-panned left (L = s, R = 0): side_sq == mid_sq -> width_side_mid == 1.0.
    pan_wav = _write_wav(tmp_path / "hard_left.wav", np.column_stack((s, np.zeros_like(s))), sr)
    d_pan = loudness.measure(str(pan_wav))
    assert d_pan["width_side_mid"] == pytest.approx(1.0, abs=1e-4)


# ---------------------------------------------------------------------------
# [P1-5] Reject Pure DC & Ultra-Short Audio as Good Mix Matches
# ---------------------------------------------------------------------------


def test_p1_5_reference_mix_match_rejects_pure_dc_and_ultra_short(tmp_path: Path) -> None:
    sr = 44100
    # 1. Pure DC audio (constant 0.5) must be flagged silent & never score 100!
    dc_wav = _write_wav(tmp_path / "pure_dc.wav", np.full((sr, 2), 0.5, dtype=np.float32), sr)
    prof_dc = reference_mix_match.analyze_audio_mix_profile(dc_wav)
    assert prof_dc["silent"] is True
    assert any("DC" in w for w in prof_dc["warnings"])
    cmp_dc = reference_mix_match.compare_mix_to_reference(dc_wav, dc_wav)
    assert cmp_dc["match_score"] == 0.0
    assert cmp_dc["sub_scores"]["tonal"] == 0.0

    # 2. Ultra-short audio (< 0.25 s) must be flagged too_short & never score 100!
    n_short = int(0.02 * sr)  # 20 ms
    t_s = np.arange(n_short, dtype=np.float32) / float(sr)
    tone_s = (0.4 * np.sin(2.0 * math.pi * 1000.0 * t_s)).astype(np.float32)
    short_wav = _write_wav(tmp_path / "short_20ms.wav", np.column_stack((tone_s, tone_s)), sr)
    prof_short = reference_mix_match.analyze_audio_mix_profile(short_wav)
    assert prof_short["too_short"] is True
    assert prof_short["warnings"]
    cmp_short = reference_mix_match.compare_mix_to_reference(short_wav, short_wav)
    assert cmp_short["too_short"] is True
    assert cmp_short["match_score"] == 0.0

    # 3. Sub-20 Hz rumble (AC energy present, but 0 active studio bands 20..16000 Hz) -> tonal=0 & match_score=0!
    t_long = np.arange(sr, dtype=np.float32) / float(sr)
    rumble = (0.4 * np.sin(2.0 * math.pi * 4.0 * t_long)).astype(np.float32)
    rumble_wav = _write_wav(tmp_path / "subsonic_4hz.wav", np.column_stack((rumble, rumble)), sr)
    cmp_rumble = reference_mix_match.compare_mix_to_reference(rumble_wav, rumble_wav)
    assert cmp_rumble["sub_scores"]["tonal"] == 0.0
    assert cmp_rumble["match_score"] == 0.0


# ---------------------------------------------------------------------------
# [P1-6] live_audio.measure_signal_quality Unusable Default
# ---------------------------------------------------------------------------


def test_p1_6_measure_signal_quality_unusable_default(tmp_path: Path) -> None:
    expected = {
        "rms_db": None,
        "peak_db": None,
        "silence_ratio": 1.0,
        "clipping_samples": 0,
        "usable": False,
    }
    assert live_audio.measure_signal_quality(None) == expected
    assert live_audio.measure_signal_quality(tmp_path / "missing.wav") == expected

    bad = tmp_path / "corrupt.wav"
    bad.write_bytes(b"not a wav")
    assert live_audio.measure_signal_quality(bad) == expected
    # Explicit silent_hint=False still honored for mocked tests.
    assert live_audio.measure_signal_quality(bad, silent_hint=False)["usable"] is True


# ---------------------------------------------------------------------------
# [P1-7 / P2-4] Streaming _read_audio & Odd-Meter Float beats_per_bar
# ---------------------------------------------------------------------------


def test_p1_7_read_audio_streaming_chunk_accumulation_no_header_oom_or_vbr_crash(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # 1. Crafted WAV header claiming 10M frames (~80 MB if pre-allocated) with only 128 real frames.
    sr = 48000
    real_frames = 128
    fake_frames = 10_000_000
    pcm = np.zeros((real_frames, 2), dtype="<i2").tobytes()
    fmt = struct.pack("<HHIIHH", 1, 2, sr, sr * 4, 4, 16)
    fake_data_bytes = fake_frames * 4
    crafted = tmp_path / "spoofed_header.wav"
    crafted.write_bytes(
        b"RIFF" + struct.pack("<I", 36 + fake_data_bytes) + b"WAVE"
        + b"fmt " + struct.pack("<I", len(fmt)) + fmt
        + b"data" + struct.pack("<I", fake_data_bytes) + pcm
    )
    arr, rate = ears_pro._read_audio(crafted)
    assert rate == sr
    assert arr.shape == (real_frames, 2)
    assert arr.dtype == np.float32

    # 2. VBR-style file where blocks() yields more frames than header src.frames (must not broadcast-crash!).
    dummy = _write_wav(tmp_path / "vbr_stub.wav", np.zeros((100, 2), dtype=np.float32), 48000)

    class _FakeVbrSoundFile:
        def __init__(self, *_a, **_kw):
            self.samplerate = 48000
            self.channels = 2
            self.frames = 100  # Under-reported header estimate

        def __enter__(self):
            return self

        def __exit__(self, *_a):
            return False

        def blocks(self, **_kw):
            yield np.full((120, 2), 0.25, dtype=np.float32)
            yield np.full((80, 2), 0.25, dtype=np.float32)

    monkeypatch.setattr(sf, "SoundFile", _FakeVbrSoundFile)
    vbr_arr, vbr_sr = ears_pro._read_audio(dummy)
    assert vbr_sr == 48000
    assert vbr_arr.shape == (200, 2)


def test_p2_4_section_bounds_odd_meter_float_beats_per_bar() -> None:
    # 7/8 time: 3.5 quarter-beats per bar -> 4 bars at 120 BPM = 7.0 s per section (NOT 6.0 s!).
    b_78 = ears_pro.section_bounds(21.0, bpm=120.0, bars_per_section=4, beats_per_bar=3.5)
    assert [b["start_sec"] for b in b_78] == pytest.approx([0.0, 7.0, 14.0])

    # 15/16 time: 3.75 quarter-beats per bar -> 4 bars at 120 BPM = 7.5 s per section (NOT 6.0 s!).
    b_1516 = ears_pro.section_bounds(15.0, bpm=120.0, bars_per_section=4, beats_per_bar=3.75)
    assert [b["start_sec"] for b in b_1516] == pytest.approx([0.0, 7.5])

    for bad_bpb in (0.0, 0.2, -3.5, float("nan"), float("inf"), True):
        with pytest.raises(ValueError, match="beats_per_bar"):
            ears_pro.section_bounds(10.0, bpm=120.0, beats_per_bar=bad_bpb)  # type: ignore[arg-type]


# ---------------------------------------------------------------------------
# [P2-1 / P2-3] Helpful Polyphonic/GUI Hints & music_theory Validation
# ---------------------------------------------------------------------------


def test_p2_1_polyphonic_and_gui_hints(monkeypatch: pytest.MonkeyPatch) -> None:
    _block_audio_imports(monkeypatch, {"basic_pitch", "dearpygui"})

    poly_hint = voice_to_midi.ensure_polyphonic_deps()
    assert poly_hint is not None
    assert 'pip install "flmcp-studio[polyphonic]"' in poly_hint
    assert "pip install basic-pitch --no-deps" in poly_hint

    vtools = _voice_tools_map()
    monkeypatch.setattr(voice_tools, "ensure_audio_deps", lambda need_mic=False: None)
    gui_res = vtools["voice_open_gui"]()
    assert gui_res["ok"] is False
    assert 'pip install "flmcp-studio[gui]"' in gui_res["error"]
    assert "(or [audio])" not in gui_res["error"]


def test_p2_3_voice_lead_progression_validates_chord_dict_keys() -> None:
    # Missing required keys must raise descriptive ValueError (never raw KeyError!).
    for bad_chord in (
        {"bass_pc": 0, "intervals": [0, 4, 7]},
        {"root_pc": 0, "intervals": [0, 4, 7]},
        {"root_pc": 0, "bass_pc": 0},
        {"root_pc": 0, "bass_pc": 0, "intervals": []},
        {"root_pc": True, "bass_pc": 0, "intervals": [0, 4, 7]},
        "not_a_dict_in_mixed",
    ):
        payload = [bad_chord] if isinstance(bad_chord, dict) else [{"root_pc": 0, "bass_pc": 0, "intervals": [0, 4, 7]}, bad_chord]
        with pytest.raises(ValueError):
            music_theory.voice_lead_progression(payload)  # type: ignore[arg-type]

    # Minimal valid chord dict (only required keys) works for voice_lead=True/False and rich styles.
    minimal = [{"root_pc": 0, "bass_pc": 0, "intervals": [0, 4, 7]}]
    vl_on = music_theory.voice_lead_progression(minimal, style="neo_soul", voice_lead=True)
    vl_off = music_theory.voice_lead_progression(minimal, style="standard", voice_lead=False)
    assert len(vl_on) == 1 and len(vl_on[0]) >= 3
    assert len(vl_off) == 1 and len(vl_off[0]) == 3
