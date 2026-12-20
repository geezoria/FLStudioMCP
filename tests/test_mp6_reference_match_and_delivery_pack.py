"""Comprehensive unit, DSP, MIDI round-trip, security, and warning-hygiene tests for Wave MP6-4.

Covers:
1. ``fl_studio_mcp.reference_mix_match`` — 7-band studio profiler, loudness invariance,
   stereo width, sub-120 Hz mono correlation, Ogg-in-WAV support, calibrated match_score,
   bounded master EQ curve, compact ``fl_mixer`` suggestions, and offline FLP-to-reference
   matching with track-aware recommendations & temp cleanup.
2. ``fl_studio_mcp.delivery_pack`` — pure-stdlib SMF Type 1 MIDI pack exporter (playlist
   placements, pattern fallback, odd meter, round-trip parseability), dry-run manifest,
   full preview & mocked FL CLI delivery pack, optional ffmpeg MP3 fallback, zip-slip
   defense on hostile track/channel names, multi-platform compliance, atomic
   ``DELIVERY_REPORT.json`` (``allow_nan=False``) and ``DELIVERY_CERTIFICATE.md``.
3. Security invariants — ``path_guard`` enforcement, ``FLMCP_ALLOWED_DIRS`` confinement,
   ``flp_parser._MAX_BYTES`` guard, ``overwrite=False`` guards, zero eager heavy imports,
   zero BLAS/NumPy/SciPy warnings, and zero ``~/.flmcp/state`` leakage.
"""

from __future__ import annotations

import io
import json
import math
import os
import struct
import subprocess
import sys
import textwrap
import warnings
import wave
import zipfile
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import soundfile as sf

from fl_studio_mcp import (
    delivery_pack,
    fl_render,
    flp_builder,
    flp_parser,
    midi_io,
    midi_to_flp,
    reference_mix_match,
)


# ---------------------------------------------------------------------------
# Synthetic audio & FLP helpers
# ---------------------------------------------------------------------------

def _write_stereo_wav(path: Path, stereo: np.ndarray, sr: int = 44100) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    arr = np.asarray(stereo, dtype=np.float32)
    if arr.ndim == 1:
        arr = np.stack([arr, arr], axis=1)
    sf.write(str(path), arr, sr, subtype="PCM_24")
    return path


def _make_balanced_mix(
    sr: int = 44100,
    duration: float = 2.0,
    *,
    seed: int = 42,
    band_gains_db: dict[str, float] | None = None,
    width: float = 0.35,
    sub_invert_phase: bool = False,
    gain_db: float = 0.0,
    compress_hard: bool = False,
) -> np.ndarray:
    """Synthesize a clean multi-band stereo signal with controllable EQ, width, phase, and crest."""
    rng = np.random.default_rng(seed)
    n = int(round(sr * duration))
    t = np.arange(n, dtype=np.float64) / float(sr)
    gains = band_gains_db or {}

    def _g(name: str) -> float:
        return 10.0 ** (float(gains.get(name, 0.0)) / 20.0)

    # Pulsing envelope so realistic dynamics / crest factor exist (~10-12 dB uncompressed).
    beat_env = 0.35 + 0.65 * (0.5 * (1.0 + np.sin(2.0 * math.pi * 2.0 * t))) ** 2

    # Sub + Low Bass (mono by default unless sub_invert_phase=True)
    sub_sig = 0.14 * _g("sub") * np.sin(2.0 * math.pi * 45.0 * t) * beat_env
    low_bass_sig = 0.14 * _g("low_bass") * np.sin(2.0 * math.pi * 90.0 * t) * beat_env
    low_mono = sub_sig + low_bass_sig

    # Upper bands with controllable Mid + Side content
    upper_bass = 0.10 * _g("upper_bass") * np.sin(2.0 * math.pi * 180.0 * t) * beat_env
    low_mid = 0.10 * _g("low_mid") * np.sin(2.0 * math.pi * 400.0 * t) * beat_env
    mid = 0.09 * _g("mid") * (
        0.6 * np.sin(2.0 * math.pi * 950.0 * t) + 0.4 * np.sin(2.0 * math.pi * 1500.0 * t)
    ) * beat_env
    presence = 0.07 * _g("presence") * (
        0.6 * np.sin(2.0 * math.pi * 3200.0 * t) + 0.4 * np.sin(2.0 * math.pi * 4800.0 * t)
    ) * beat_env
    air = 0.045 * _g("air") * (
        0.6 * np.sin(2.0 * math.pi * 9000.0 * t) + 0.4 * np.sin(2.0 * math.pi * 12500.0 * t)
    ) * beat_env

    upper_mid = upper_bass + low_mid + mid + presence + air

    # Orthogonal side signal for stereo width in mid/high bands
    side_base = (
        0.10 * _g("upper_bass") * np.cos(2.0 * math.pi * 185.0 * t)
        + 0.10 * _g("low_mid") * np.cos(2.0 * math.pi * 412.0 * t)
        + 0.09 * _g("mid") * np.cos(2.0 * math.pi * 1020.0 * t)
        + 0.07 * _g("presence") * np.cos(2.0 * math.pi * 3350.0 * t)
        + 0.045 * _g("air") * np.cos(2.0 * math.pi * 9400.0 * t)
    ) * beat_env
    # Tiny seeded dither noise so Welch PSD is smooth across bins
    dither_l = 0.002 * rng.standard_normal(n)
    dither_r = dither_l if width <= 0.0 else (0.002 * rng.standard_normal(n))

    w = max(0.0, min(0.95, float(width)))
    side_scale = (w / max(1e-6, 1.0 - w)) if w > 0.0 else 0.0
    side_sig = side_base * side_scale

    if sub_invert_phase:
        left = low_mono + upper_mid + side_sig + dither_l
        right = -low_mono + upper_mid - side_sig + dither_r
    else:
        left = low_mono + upper_mid + side_sig + dither_l
        right = low_mono + upper_mid - side_sig + dither_r

    stereo = np.stack([left, right], axis=1)
    if compress_hard:
        # Heavy brickwall tanh saturation flattens crest factor dramatically
        stereo = np.tanh(stereo * 8.0) * 0.55

    stereo *= 10.0 ** (float(gain_db) / 20.0)
    return stereo.astype(np.float32)


def _make_ogg_in_wav(path: Path, sr: int = 44100, duration: float = 1.0) -> Path:
    """Create a real FL Studio Ogg-Vorbis-in-WAV (format tag 0x674F) stereo audio file."""
    stereo = _make_balanced_mix(sr=sr, duration=duration, width=0.25)
    ogg_buf = io.BytesIO()
    sf.write(ogg_buf, stereo, sr, format="OGG", subtype="VORBIS")
    ogg_bytes = ogg_buf.getvalue()
    assert ogg_bytes.startswith(b"OggS")
    fmt_chunk = struct.pack("<HHIIHH", 0x674F, 2, sr, sr * 4, 4, 16)
    pad = b"\x00" if (len(ogg_bytes) % 2) else b""
    body = (
        b"WAVE"
        + b"fmt " + struct.pack("<I", len(fmt_chunk)) + fmt_chunk
        + b"data" + struct.pack("<I", len(ogg_bytes)) + ogg_bytes + pad
    )
    path.write_bytes(b"RIFF" + struct.pack("<I", len(body)) + body)
    return path


def _build_demo_flp(
    path: Path,
    *,
    tempo: float = 132.0,
    title: str = "Midnight Lease",
    author: str = "Producer X",
    genre: str = "Trap",
    with_placements: bool = True,
    time_sig_num: int | None = None,
    time_sig_den: int | None = None,
    hostile_names: bool = False,
) -> Path:
    """Build a verified multi-track .flp with Kick, 808 Bass, and Lead on separate mixer inserts."""
    ch0_name = "../../etc/passwd" if hostile_names else "Kick"
    ch1_name = "CON" if hostile_names else "808 Bass"
    ch2_name = "Lead\\..\\evil:stream" if hostile_names else "Synth Lead"

    mt1_name = "../../../etc/passwd" if hostile_names else "Kick Bus"
    mt2_name = "..\\..\\Windows\\System32\\evil" if hostile_names else "808 Sub"
    mt3_name = "C:\\evil.wav" if hostile_names else "Lead Synth"

    notes_p1 = [
        # Kick hits (channel 0)
        {"channel": 0, "midi": 36, "start_bar": 0.0, "length_bars": 0.125, "velocity": 0.95},
        {"channel": 0, "midi": 36, "start_bar": 0.5, "length_bars": 0.125, "velocity": 0.90},
        # 808 Bass (channel 1)
        {"channel": 1, "midi": 36, "start_bar": 0.0, "length_bars": 0.45, "velocity": 0.92},
        {"channel": 1, "midi": 41, "start_bar": 0.5, "length_bars": 0.45, "velocity": 0.88},
        # Lead melody (channel 2)
        {"channel": 2, "midi": 72, "start_bar": 0.0, "length_bars": 0.25, "velocity": 0.80},
        {"channel": 2, "midi": 75, "start_bar": 0.25, "length_bars": 0.25, "velocity": 0.78},
        {"channel": 2, "midi": 79, "start_bar": 0.5, "length_bars": 0.25, "velocity": 0.84},
        {"channel": 2, "midi": 77, "start_bar": 0.75, "length_bars": 0.25, "velocity": 0.76},
    ]

    placements = (
        [
            {"pattern": 1, "track": 1, "start_bar": 1.0, "length_bars": 1.0},
            {"pattern": 1, "track": 1, "start_bar": 2.0, "length_bars": 1.0},
        ]
        if with_placements
        else None
    )

    build_kwargs: dict[str, Any] = {
        "tempo": tempo,
        "title": title,
        "author": author,
        "genre": genre,
        "channels": [
            {"name": ch0_name, "kind": "generator", "plugin": "FPC", "mixer_track": 1},
            {"name": ch1_name, "kind": "generator", "plugin": "3x Osc", "mixer_track": 2},
            {"name": ch2_name, "kind": "generator", "plugin": "Sytrus", "mixer_track": 3},
        ],
        "patterns": [{"index": 1, "name": "Main Loop", "notes": notes_p1}],
        "placements": placements,
        "mixer_tracks": {
            "1": mt1_name,
            "2": mt2_name,
            "3": mt3_name,
        },
        "auto_graft_factory": False,
        "overwrite": True,
        "dry_run": False,
    }
    if time_sig_num is not None and time_sig_den is not None:
        build_kwargs["time_sig_num"] = time_sig_num
        build_kwargs["time_sig_den"] = time_sig_den
        build_kwargs["beats_per_bar"] = float(time_sig_num) * 4.0 / float(time_sig_den)

    res = flp_builder.build_flp(path, **build_kwargs)
    assert res["ok"] is True
    return path


# ---------------------------------------------------------------------------
# 1. Lazy import & zero-stdout hygiene
# ---------------------------------------------------------------------------

def test_lazy_imports_and_zero_stdout_in_subprocess(tmp_path: Path):
    flp_path = _build_demo_flp(tmp_path / "lazy_demo.flp")
    midi_out = tmp_path / "midi_lazy"
    pack_out = tmp_path / "pack_lazy"
    src_dir = str(Path(reference_mix_match.__file__).resolve().parents[1])

    code = textwrap.dedent(
        f"""
        import sys
        sys.path.insert(0, {src_dir!r})
        import fl_studio_mcp.reference_mix_match as rmm
        import fl_studio_mcp.delivery_pack as dp

        dry = dp.export_delivery_pack({str(flp_path)!r}, {str(pack_out)!r}, renderer="preview", dry_run=True)
        assert dry["ok"] is True and dry["dry_run"] is True
        midi_res = dp.export_flp_midi_pack({str(flp_path)!r}, {str(midi_out)!r})
        assert midi_res["ok"] is True and midi_res["note_count"] == 16

        heavy = [
            m for m in (
                "numpy", "scipy", "soundfile", "librosa", "sounddevice",
                "torch", "demucs", "dearpygui", "basic_pitch", "onnxruntime",
                "sklearn", "pretty_midi", "mir_eval", "mido", "pedalboard",
            )
            if m in sys.modules
        ]
        assert not heavy, f"heavy deps eagerly imported: {{heavy!r}}"
        """
    )
    env = dict(os.environ)
    env["PYTHONPATH"] = src_dir
    env["FLMCP_PERSIST_STATE"] = "0"
    res = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, env=env)
    assert res.returncode == 0, f"stdout={res.stdout!r}\nstderr={res.stderr!r}"
    assert res.stdout == "", f"unexpected stdout output: {res.stdout!r}"
    assert not pack_out.exists(), "dry_run=True must not create output directory"


# ---------------------------------------------------------------------------
# 2. Reference Mix Match — profiler, comparison & FLP-to-reference
# ---------------------------------------------------------------------------

def test_analyze_audio_mix_profile_bands_gain_invariance_and_ogg_in_wav(tmp_path: Path):
    base = _make_balanced_mix(sr=44100, duration=2.0, width=0.35, gain_db=0.0)
    quiet = _make_balanced_mix(sr=44100, duration=2.0, width=0.35, gain_db=-9.0)
    mono = _make_balanced_mix(sr=44100, duration=2.0, width=0.0)
    bad_sub = _make_balanced_mix(sr=44100, duration=2.0, width=0.30, sub_invert_phase=True)

    p_base = _write_stereo_wav(tmp_path / "base.wav", base)
    p_quiet = _write_stereo_wav(tmp_path / "quiet.wav", quiet)
    p_mono = _write_stereo_wav(tmp_path / "mono.wav", mono)
    p_bad = _write_stereo_wav(tmp_path / "bad_sub.wav", bad_sub)
    p_ogg = _make_ogg_in_wav(tmp_path / "fl_ogg.wav")

    # Capture warnings: zero BLAS/NumPy/SciPy RuntimeWarnings or UserWarnings allowed!
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        prof_base = reference_mix_match.analyze_audio_mix_profile(p_base)
        prof_quiet = reference_mix_match.analyze_audio_mix_profile(p_quiet)
        prof_mono = reference_mix_match.analyze_audio_mix_profile(p_mono)
        prof_bad = reference_mix_match.analyze_audio_mix_profile(p_bad)
        prof_ogg = reference_mix_match.analyze_audio_mix_profile(p_ogg)

    bad_warns = [w for w in caught if issubclass(w.category, (RuntimeWarning, UserWarning))]
    assert not bad_warns, f"unexpected DSP/BLAS warnings: {[str(w.message) for w in bad_warns]}"

    expected_bands = ("sub", "low_bass", "upper_bass", "low_mid", "mid", "presence", "air")
    assert tuple(prof_base["bands"].keys()) == expected_bands
    assert prof_base["ok"] is True
    assert prof_base["integrated_lufs"] is not None
    assert prof_base["true_peak_dbtp"] is not None
    assert prof_base["crest_db"] is not None and prof_base["crest_db"] > 3.0
    assert prof_base["sub_120_correlation"] is not None and prof_base["sub_120_correlation"] > 0.95

    # Gain invariance: -9 dB quieter file has identical RMS-normalized relative_db and stereo_width.
    assert prof_quiet["integrated_lufs"] == pytest.approx(prof_base["integrated_lufs"] - 9.0, abs=0.25)
    for b in expected_bands:
        assert prof_quiet["bands"][b]["relative_db"] == pytest.approx(
            prof_base["bands"][b]["relative_db"], abs=0.05
        )
        assert prof_quiet["bands"][b]["stereo_width"] == pytest.approx(
            prof_base["bands"][b]["stereo_width"], abs=0.005
        )

    # Pure mono -> stereo_width == 0.0 across all bands.
    assert prof_mono["overall_stereo_width"] == pytest.approx(0.0, abs=1e-4)
    for b in expected_bands:
        assert prof_mono["bands"][b]["stereo_width"] == pytest.approx(0.0, abs=1e-4)

    # True 1-channel mono WAV also profiles cleanly.
    mono_1ch_path = tmp_path / "mono_1ch.wav"
    sf.write(str(mono_1ch_path), mono[:, 0], 44100, subtype="PCM_24")
    prof_1ch = reference_mix_match.analyze_audio_mix_profile(mono_1ch_path)
    assert prof_1ch["ok"] is True
    assert prof_1ch["overall_stereo_width"] == pytest.approx(0.0, abs=1e-4)
    assert prof_1ch["sub_120_correlation"] == pytest.approx(1.0, abs=1e-3)

    # Phase-inverted sub -> strongly negative sub-120 Hz correlation and severe low-end mono loss.
    assert prof_bad["sub_120_correlation"] is not None and prof_bad["sub_120_correlation"] < -0.9
    assert prof_bad["low_end_mono_loss_db"] is not None and prof_bad["low_end_mono_loss_db"] < -10.0

    # FL Ogg-in-WAV decodes & measures cleanly.
    assert prof_ogg["ok"] is True and prof_ogg["integrated_lufs"] is not None
    json.dumps(prof_base, allow_nan=False)
    json.dumps(prof_ogg, allow_nan=False)


def test_compare_mix_to_reference_identical_vs_broken_and_clamped_eq(tmp_path: Path):
    ref_arr = _make_balanced_mix(sr=44100, duration=2.0, width=0.38, gain_db=-2.0)
    broken_arr = _make_balanced_mix(
        sr=44100,
        duration=2.0,
        band_gains_db={"sub": -8.0, "low_mid": +10.0, "presence": -9.0, "air": -10.0},
        width=0.0,
        compress_hard=True,
        gain_db=+2.5,
    )
    phase_bad_arr = _make_balanced_mix(sr=44100, duration=2.0, width=0.35, sub_invert_phase=True, gain_db=-2.0)

    p_ref = _write_stereo_wav(tmp_path / "ref.wav", ref_arr)
    p_broken = _write_stereo_wav(tmp_path / "broken.wav", broken_arr)
    p_phase = _write_stereo_wav(tmp_path / "phase_bad.wav", phase_bad_arr)

    # Identical audio must score >= 98.0 (including wide uncorrelated stereo audio).
    same = reference_mix_match.compare_mix_to_reference(p_ref, p_ref, platform="spotify", max_eq_move_db=3.0)
    assert same["ok"] is True
    assert same["match_score"] >= 98.0
    for bd in same["deltas"]["bands"].values():
        assert abs(bd["tonal_delta_db"]) < 0.05
        assert abs(bd["stereo_width_delta"]) < 0.005

    rng = np.random.default_rng(99)
    wide_noise = (0.12 * rng.standard_normal((44100, 2))).astype(np.float32)
    p_wide = _write_stereo_wav(tmp_path / "wide_noise.wav", wide_noise)
    same_wide = reference_mix_match.compare_mix_to_reference(p_wide, p_wide, platform="spotify")
    assert same_wide["ok"] is True and same_wide["match_score"] >= 98.0

    # Broken mix scores dramatically lower and gets bounded EQ + stereo + dynamics + loudness actions.
    broken = reference_mix_match.compare_mix_to_reference(
        p_broken, p_ref, platform="spotify", max_eq_move_db=2.5
    )
    assert broken["ok"] is True
    assert broken["match_score"] < 65.0
    assert broken["match_score"] < same["match_score"] - 30.0

    # Check bounded ±max_eq_move_db on BOTH 7-band EQ2 and 3-band Track EQ curves.
    eq2 = broken["master_eq_curve"]["parametric_eq2_7band"]
    assert len(eq2) == 7
    for band_rec in eq2:
        assert -2.5 <= band_rec["recommended_gain_db"] <= 2.5
    low_mid_rec = next(b for b in eq2 if b["name"] == "low_mid")
    assert low_mid_rec["delta_db"] > 3.0
    assert low_mid_rec["recommended_gain_db"] < 0.0  # recommends cutting mud!

    for tb in broken["master_eq_curve"]["fl_track_eq_3band"]:
        assert -2.5 <= tb["gain_db"] <= 2.5
        assert tb["fl_mixer_call"]["tool"] == "fl_mixer"
        assert tb["fl_mixer_call"]["action"] == "set_eq_band"

    # Actions include valid categories & fl_mixer calls.
    categories = {a["category"] for a in broken["actions"]}
    assert "eq" in categories
    assert "stereo" in categories
    for act in broken["actions"]:
        assert act["category"] in {"eq", "stereo", "dynamics", "loudness", "mono_safety"}
        assert act["priority"] in (1, 2, 3)
        assert act["fl_mixer_call"]["tool"] == "fl_mixer"
        assert isinstance(act["fl_mixer_call"]["action"], str)
        assert isinstance(act["fl_mixer_call"]["args"], dict)

    # Phase-inverted sub mix flags mono_safety priority 1!
    phase_cmp = reference_mix_match.compare_mix_to_reference(p_phase, p_ref, platform="club")
    assert phase_cmp["deltas"]["low_end_mono_safe"] is False
    mono_acts = [a for a in phase_cmp["actions"] if a["category"] == "mono_safety"]
    assert mono_acts and mono_acts[0]["priority"] == 1
    assert phase_cmp["delivery_compliance"]["target_platform"] == "club"

    # Strict allow_nan=False JSON serialization.
    json.dumps(same, allow_nan=False)
    json.dumps(broken, allow_nan=False)
    json.dumps(phase_cmp, allow_nan=False)


def test_compare_silent_and_subnormal_audio_zero_warnings(tmp_path: Path):
    silent = np.zeros((44100, 2), dtype=np.float32)
    subnormal = np.full((44100, 2), 1e-35, dtype=np.float32)
    p_sil = _write_stereo_wav(tmp_path / "silent.wav", silent)
    p_sub = _write_stereo_wav(tmp_path / "subnormal.wav", subnormal)
    p_ref = _write_stereo_wav(tmp_path / "ref.wav", _make_balanced_mix(duration=1.0))

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        res = reference_mix_match.compare_mix_to_reference(p_sil, p_ref)
        res_sub = reference_mix_match.analyze_audio_mix_profile(p_sub)

    bad_warns = [w for w in caught if issubclass(w.category, (RuntimeWarning, UserWarning))]
    assert not bad_warns, f"unexpected warnings on silent/subnormal: {[str(w.message) for w in bad_warns]}"
    assert res["ok"] is True and res["match_score"] == 0.0
    assert res_sub["ok"] is True and res_sub["silent"] is True
    json.dumps(res, allow_nan=False)
    json.dumps(res_sub, allow_nan=False)


def test_match_flp_to_reference_track_aware_and_temp_cleanup(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    flp_path = _build_demo_flp(tmp_path / "beat_mix.flp", tempo=130.0)
    ref_wav = _write_stereo_wav(
        tmp_path / "ref_master.wav",
        _make_balanced_mix(sr=44100, duration=2.0, width=0.35, gain_db=-3.0),
    )

    # Also test under FLMCP_ALLOWED_DIRS confinement to verify temp dir respects sandbox!
    monkeypatch.setenv("FLMCP_ALLOWED_DIRS", str(tmp_path))

    before_entries = set(tmp_path.iterdir())
    res = reference_mix_match.match_flp_to_reference(
        flp_path,
        ref_wav,
        platform="spotify",
        max_seconds=4.0,
        max_eq_move_db=3.5,
    )
    after_entries = set(tmp_path.iterdir())

    assert res["ok"] is True
    assert res["flp_path"] == str(flp_path.resolve())
    assert "flp_preview_audit" in res
    assert res["flp_preview_audit"]["silent"] is False
    assert "track_rms_dbfs" in res and "0" in res["track_rms_dbfs"]
    assert len(res["track_profiles"]) >= 2
    assert isinstance(res["track_recommendations"], list)
    if res["track_recommendations"]:
        tr = res["track_recommendations"][0]
        assert tr["track"] >= 1
        assert tr["fl_mixer_call"]["tool"] == "fl_mixer"
        assert tr["fl_mixer_call"]["args"]["track"] == tr["track"]
    # Zero leftover temp preview directories or WAV files!
    assert after_entries == before_entries, f"leaked temp files: {after_entries - before_entries}"
    json.dumps(res, allow_nan=False)

    # Also verify temp preview dir is cleaned up in finally: even if compare_mix_to_reference fails!
    def _boom(*_a: Any, **_kw: Any) -> dict[str, Any]:
        raise RuntimeError("injected compare failure")

    monkeypatch.setattr(reference_mix_match, "compare_mix_to_reference", _boom)
    with pytest.raises(RuntimeError, match="injected compare failure"):
        reference_mix_match.match_flp_to_reference(flp_path, ref_wav, max_seconds=2.0)
    assert set(tmp_path.iterdir()) == before_entries


def test_empty_flp_midi_and_delivery_pack_no_crash_and_strict_json(tmp_path: Path):
    empty_flp = tmp_path / "empty_project.flp"
    flp_builder.build_flp(
        empty_flp,
        tempo=120.0,
        title="Empty Sketch",
        channels=[{"name": "Blank", "kind": "generator", "plugin": "3x Osc", "mixer_track": 1}],
        auto_graft_factory=False,
        overwrite=True,
        dry_run=False,
    )
    midi_res = delivery_pack.export_flp_midi_pack(empty_flp, tmp_path / "empty_midi")
    assert midi_res["ok"] is True
    assert midi_res["note_count"] == 0
    assert midi_res["track_count"] == 0
    parsed = midi_io.read_midi_multitrack(midi_res["full_midi"])
    assert parsed["format"] == 1 and parsed["initial_bpm"] == pytest.approx(120.0, abs=0.05)

    pack_res = delivery_pack.export_delivery_pack(
        empty_flp,
        tmp_path / "empty_pack",
        renderer="preview",
        max_seconds=1.0,
        dry_run=False,
    )
    assert pack_res["ok"] is True
    assert pack_res["stems_zip"] is None
    json.dumps(pack_res, allow_nan=False)
    assert Path(pack_res["certificate_md"]).is_file()


# ---------------------------------------------------------------------------
# 3. Delivery Pack — SMF Type 1 MIDI Exporter
# ---------------------------------------------------------------------------

def test_export_flp_midi_pack_playlist_pattern_fallback_and_odd_meter(tmp_path: Path):
    # 3a. Playlist arrangement export + round-trip via midi_io and midi_to_flp!
    flp_playlist = _build_demo_flp(tmp_path / "club_banger.flp", tempo=132.0, with_placements=True)
    midi_dir = tmp_path / "midi_out"
    res = delivery_pack.export_flp_midi_pack(flp_playlist, midi_dir, overwrite=False)

    assert res["ok"] is True
    assert res["smf_format"] == 1
    assert res["source_mode"] == "playlist"
    assert res["track_count"] == 3
    assert res["note_count"] == 16  # 8 notes * 2 pattern placements
    assert len(res["channel_midis"]) == 3

    full_mid = Path(res["full_midi"])
    assert full_mid.is_file() and full_mid.name == "club_banger_full_arrangement.mid"

    # Round-trip parse full SMF Type 1 via midi_io.read_midi_multitrack & read_midi & midi_to_flp!
    parsed_multi = midi_io.read_midi_multitrack(full_mid)
    assert parsed_multi["format"] == 1
    assert parsed_multi["ppq"] == 480
    assert parsed_multi["initial_bpm"] == pytest.approx(132.0, abs=0.05)
    assert parsed_multi["time_signature_map"][0]["numerator"] == 4
    assert parsed_multi["time_signature_map"][0]["denominator"] == 4
    populated_tracks = [t for t in parsed_multi["tracks"] if t["note_count"] > 0]
    assert len(populated_tracks) == 3
    assert sum(t["note_count"] for t in populated_tracks) == 16
    # Drum track uses GM MIDI channel 9.
    kick_track = next(t for t in populated_tracks if "kick" in t["name"].lower())
    assert kick_track["is_drum"] is True and kick_track["channels"] == [9]

    # Also verify midi_io.read_midi and midi_to_flp dry-run compile parse cleanly!
    parsed_flat = midi_io.read_midi(full_mid)
    assert len(parsed_flat["notes"]) == 16
    recompiled = midi_to_flp.compile_midi_to_flp(
        full_mid, tmp_path / "recompiled.flp", dry_run=True, auto_graft_factory=False
    )
    assert recompiled["ok"] is True and len(recompiled["channels"]) == 3

    # Round-trip parse EVERY per-channel .mid file!
    for cm in res["channel_midis"]:
        ch_path = Path(cm["path"])
        assert ch_path.is_file()
        ch_parsed = midi_io.read_midi_multitrack(ch_path)
        assert ch_parsed["format"] == 1
        assert ch_parsed["initial_bpm"] == pytest.approx(132.0, abs=0.05)
        assert sum(t["note_count"] for t in ch_parsed["tracks"]) == cm["note_count"]

    # Overwrite guard rejects replacing existing .mid files unless overwrite=True.
    with pytest.raises(FileExistsError):
        delivery_pack.export_flp_midi_pack(flp_playlist, midi_dir, overwrite=False)
    res_over = delivery_pack.export_flp_midi_pack(flp_playlist, midi_dir, overwrite=True)
    assert res_over["ok"] is True

    # 3b. Pattern fallback mode when .flp has NO playlist placements.
    flp_no_clips = _build_demo_flp(tmp_path / "sketch_only.flp", tempo=118.5, with_placements=False)
    res_fb = delivery_pack.export_flp_midi_pack(flp_no_clips, tmp_path / "midi_fb")
    assert res_fb["ok"] is True
    assert res_fb["source_mode"] == "pattern_fallback"
    assert res_fb["note_count"] == 8
    parsed_fb = midi_io.read_midi_multitrack(res_fb["full_midi"])
    assert sum(t["note_count"] for t in parsed_fb["tracks"]) == 8
    assert parsed_fb["initial_bpm"] == pytest.approx(118.5, abs=0.05)

    # 3c. Odd-meter (7/8) FLP preserves 7/8 time signature and accurate tick scaling.
    flp_odd = _build_demo_flp(
        tmp_path / "odd_seven_eight.flp",
        tempo=140.0,
        with_placements=True,
        time_sig_num=7,
        time_sig_den=8,
    )
    res_odd = delivery_pack.export_flp_midi_pack(flp_odd, tmp_path / "midi_odd")
    assert res_odd["time_signature"] == [7, 8]
    parsed_odd = midi_io.read_midi_multitrack(res_odd["full_midi"])
    assert parsed_odd["time_signature_map"][0]["numerator"] == 7
    assert parsed_odd["time_signature_map"][0]["denominator"] == 8


# ---------------------------------------------------------------------------
# 4. Delivery Pack — Full Bundle, Dry-Run, Renderers, MP3 Fallback & Overwrite
# ---------------------------------------------------------------------------

def test_export_delivery_pack_dry_run_and_full_preview_bundle(tmp_path: Path):
    flp_path = _build_demo_flp(
        tmp_path / "Midnight_Lease.flp",
        tempo=132.0,
        title="Midnight Lease",
        author="Producer X",
        genre="Trap",
    )
    pack_dir = tmp_path / "release_pack"

    # Dry run must inspect metadata & plan manifest WITHOUT creating pack_dir or writing files.
    dry = delivery_pack.export_delivery_pack(
        flp_path,
        pack_dir,
        renderer="preview",
        platform="spotify",
        include_stems=True,
        include_midi=True,
        include_mp3=False,
        zip_stems=True,
        max_seconds=4.0,
        dry_run=True,
    )
    assert dry["ok"] is True
    assert dry["dry_run"] is True
    assert dry["renderer_selected"] == "preview"
    assert dry["platform"] == "spotify"
    assert dry["project"]["title"] == "Midnight Lease"
    assert dry["project"]["author"] == "Producer X"
    assert dry["project"]["tempo"] == pytest.approx(132.0, abs=0.01)
    assert dry["would_overwrite"] == []
    assert len(dry["planned_files"]) >= 5
    assert not pack_dir.exists()

    # Full run with preview renderer.
    res = delivery_pack.export_delivery_pack(
        flp_path,
        pack_dir,
        renderer="preview",
        platform="spotify",
        include_stems=True,
        include_midi=True,
        include_mp3=False,
        zip_stems=True,
        max_seconds=4.0,
        overwrite=False,
        dry_run=False,
    )
    assert res["ok"] is True
    assert res["dry_run"] is False
    assert res["renderer_used"] == "preview"

    master_wav = Path(res["master_wav"])
    assert master_wav.is_file() and master_wav.stat().st_size > 44
    with wave.open(str(master_wav), "rb") as wf:
        assert wf.getnchannels() == 2
        assert wf.getframerate() == 44100
        assert wf.getnframes() > 0

    # Stems + ZIP verified.
    assert len(res["stems"]) >= 2
    stems_zip = Path(res["stems_zip"])
    assert stems_zip.is_file() and zipfile.is_zipfile(stems_zip)
    with zipfile.ZipFile(stems_zip, "r") as zf:
        names = zf.namelist()
        assert len(names) == len(res["stems"])
        assert all(n.startswith("stems/") and n.endswith(".wav") for n in names)

    # MIDI pack verified inside midi/.
    assert res["midi_pack"] is not None
    assert Path(res["midi_pack"]["full_midi"]).is_file()
    assert res["midi_pack"]["note_count"] == 16

    # All 5 core streaming/club/broadcast platforms + soundcloud evaluated!
    platforms = res["delivery_compliance"]["platforms"]
    for plat in ("spotify", "apple_music", "youtube", "club", "broadcast", "soundcloud"):
        assert plat in platforms
        assert platforms[plat]["status"] in ("pass", "warn", "fail")

    # DELIVERY_REPORT.json is strict valid JSON (allow_nan=False).
    report_path = Path(res["report_json"])
    assert report_path.is_file()
    loaded_report = json.loads(report_path.read_text(encoding="utf-8"))
    assert loaded_report["ok"] is True
    assert loaded_report["project"]["title"] == "Midnight Lease"
    json.dumps(loaded_report, allow_nan=False)

    # DELIVERY_CERTIFICATE.md contains metadata, measurements, platform table, and inventory.
    cert_path = Path(res["certificate_md"])
    assert cert_path.is_file()
    cert_md = cert_path.read_text(encoding="utf-8")
    assert "Midnight Lease" in cert_md
    assert "Producer X" in cert_md
    assert "132.0 BPM" in cert_md
    assert "Spotify" in cert_md and "Apple Music" in cert_md and "Broadcast" in cert_md
    assert "Integrated Loudness" in cert_md and "True Peak" in cert_md
    assert "DELIVERY_REPORT.json" in cert_md
    assert master_wav.name in cert_md

    # Every artifact listed exists with non-zero bytes, and no staging temp dirs remain!
    for art in res["artifacts"]:
        ap = Path(art["path"])
        assert ap.is_file() and art["bytes"] > 0
    leaked_tmp = [p for p in pack_dir.iterdir() if p.name.startswith(".flmcp-")]
    assert not leaked_tmp, f"leaked staging files: {leaked_tmp}"

    # Overwrite=False refuses second export; dry_run reports conflicts; overwrite=True succeeds!
    dry2 = delivery_pack.export_delivery_pack(
        flp_path, pack_dir, renderer="preview", max_seconds=4.0, dry_run=True
    )
    assert len(dry2["would_overwrite"]) >= 3
    with pytest.raises(FileExistsError):
        delivery_pack.export_delivery_pack(
            flp_path, pack_dir, renderer="preview", max_seconds=4.0, overwrite=False, dry_run=False
        )
    res_over = delivery_pack.export_delivery_pack(
        flp_path, pack_dir, renderer="preview", max_seconds=4.0, overwrite=True, dry_run=False
    )
    assert res_over["ok"] is True


def test_export_delivery_pack_mp3_missing_ffmpeg_warns_gracefully(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    flp_path = _build_demo_flp(tmp_path / "mp3_fallback.flp")
    monkeypatch.setattr(delivery_pack.shutil, "which", lambda _name: None)

    res = delivery_pack.export_delivery_pack(
        flp_path,
        tmp_path / "pack_mp3",
        renderer="preview",
        include_stems=False,
        include_midi=False,
        include_mp3=True,
        max_seconds=2.0,
        dry_run=False,
    )
    assert res["ok"] is True
    assert res["master_mp3"] is None
    assert Path(res["master_wav"]).is_file()
    assert any("ffmpeg" in w.lower() for w in res["warnings"])


def test_export_delivery_pack_auto_and_fl_renderer_paths(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    flp_path = _build_demo_flp(tmp_path / "fl_cli_demo.flp")

    # 1. auto falls back to preview when FL executable is missing.
    monkeypatch.setattr(fl_render, "executable", lambda: None)
    dry_no_fl = delivery_pack.export_delivery_pack(flp_path, tmp_path / "p1", renderer="auto", dry_run=True)
    assert dry_no_fl["renderer_selected"] == "preview"

    # 2. auto falls back to preview when interactive FL is running.
    monkeypatch.setattr(fl_render, "executable", lambda: Path("/fake/FL64.exe"))
    monkeypatch.setattr(fl_render, "_check_fl_instance_count", lambda fresh=False: 1)
    dry_running = delivery_pack.export_delivery_pack(flp_path, tmp_path / "p2", renderer="auto", dry_run=True)
    assert dry_running["renderer_selected"] == "preview"

    # 3. explicit renderer="fl" raises clearly when fl_render.render fails.
    monkeypatch.setattr(
        fl_render,
        "render",
        lambda *_a, **_kw: {"ok": False, "error": "FL Studio is already running", "hint": "Close FL first."},
    )
    with pytest.raises(RuntimeError, match="FL Studio is already running"):
        delivery_pack.export_delivery_pack(
            flp_path, tmp_path / "p3", renderer="fl", include_stems=False, include_midi=False, dry_run=False
        )

    # 4. renderer="fl" succeeds when mocked fl_render.render writes WAV + MP3.
    monkeypatch.setattr(fl_render, "_check_fl_instance_count", lambda fresh=False: 0)

    def _fake_fl_render(src: str, output_path: str | None = None, formats: list[str] | None = None, **_kw: Any):
        assert output_path is not None
        base = Path(output_path)
        wav_p = base.with_name(base.name + ".wav")
        mp3_p = base.with_name(base.name + ".mp3")
        _write_stereo_wav(wav_p, _make_balanced_mix(sr=44100, duration=1.5, gain_db=-4.0))
        outputs: dict[str, Any] = {"wav": {"path": str(wav_p), "bytes": wav_p.stat().st_size}}
        if formats and "mp3" in formats:
            mp3_p.write_bytes(b"ID3" + b"\x00" * 256)
            outputs["mp3"] = {"path": str(mp3_p), "bytes": mp3_p.stat().st_size}
        return {"ok": True, "output_path": str(wav_p), "outputs": outputs}

    monkeypatch.setattr(fl_render, "render", _fake_fl_render)
    res_fl = delivery_pack.export_delivery_pack(
        flp_path,
        tmp_path / "p4",
        renderer="fl",
        platform="apple_music",
        include_stems=False,
        include_midi=True,
        include_mp3=True,
        dry_run=False,
    )
    assert res_fl["ok"] is True
    assert res_fl["renderer_used"] == "fl"
    assert Path(res_fl["master_wav"]).is_file()
    assert res_fl["master_mp3"] is not None and Path(res_fl["master_mp3"]).is_file()
    assert res_fl["delivery_compliance"]["target_platform"] == "apple_music"


# ---------------------------------------------------------------------------
# 5. Security, Zip-Slip, _MAX_BYTES, Parameter Validation & Zero State Leak
# ---------------------------------------------------------------------------

def test_security_zip_slip_hostile_names_path_guard_and_max_bytes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    # 5a. Hostile mixer track & channel names must NEVER escape stems/, midi/, or ZIP!
    hostile_flp = _build_demo_flp(tmp_path / "hostile.flp", hostile_names=True)
    out_dir = tmp_path / "safe_pack"
    res = delivery_pack.export_delivery_pack(
        hostile_flp,
        out_dir,
        renderer="preview",
        include_stems=True,
        include_midi=True,
        zip_stems=True,
        max_seconds=2.0,
        dry_run=False,
    )
    assert res["ok"] is True

    # Verify every stem stays strictly inside out_dir/stems
    stems_root = (out_dir / "stems").resolve()
    for st in res["stems"]:
        sp = Path(st["path"]).resolve()
        assert sp.parent == stems_root
        assert ".." not in sp.name

    # Verify every ZIP entry is strictly relative stems/<safe>.wav (ZERO zip-slip!)
    with zipfile.ZipFile(res["stems_zip"], "r") as zf:
        for zi in zf.infolist():
            fn = zi.filename
            assert fn.startswith("stems/"), f"unexpected zip prefix: {fn!r}"
            assert ".." not in fn, f"zip-slip '..' found: {fn!r}"
            assert "\\" not in fn, f"backslash in zip arcname: {fn!r}"
            assert ":" not in fn, f"drive colon in zip arcname: {fn!r}"
            assert not fn.startswith("/"), f"absolute zip arcname: {fn!r}"

    # Verify every MIDI file stays strictly inside out_dir/midi
    midi_root = (out_dir / "midi").resolve()
    for cm in res["midi_pack"]["channel_midis"]:
        mp = Path(cm["path"]).resolve()
        assert mp.parent == midi_root
        assert ".." not in mp.name

    # 5b. path_guard rejects sensitive paths (~/.ssh), NUL bytes, UNC paths, and paths outside FLMCP_ALLOWED_DIRS.
    ssh_target = Path.home() / ".ssh" / "id_rsa"
    with pytest.raises(ValueError, match="sensitive"):
        reference_mix_match.analyze_audio_mix_profile(ssh_target)
    with pytest.raises(ValueError, match="sensitive"):
        delivery_pack.export_delivery_pack(hostile_flp, Path.home() / ".ssh" / "pack", dry_run=True)
    with pytest.raises(ValueError, match="NUL"):
        reference_mix_match.analyze_audio_mix_profile("bad\x00path.wav")
    if sys.platform == "win32":
        with pytest.raises(ValueError, match="UNC|sensitive"):
            delivery_pack.export_delivery_pack(r"\\evil-host\share\beat.flp", tmp_path / "unc_out", dry_run=True)

    allowed_only = tmp_path / "sandbox_allowed"
    allowed_only.mkdir()
    monkeypatch.setenv("FLMCP_ALLOWED_DIRS", str(allowed_only))
    with pytest.raises(ValueError, match="FLMCP_ALLOWED_DIRS"):
        delivery_pack.export_delivery_pack(hostile_flp, allowed_only / "out", dry_run=True)
    with pytest.raises(ValueError, match="FLMCP_ALLOWED_DIRS"):
        delivery_pack.export_flp_midi_pack(hostile_flp, allowed_only / "midi")
    wav_outside = _write_stereo_wav(tmp_path / "outside.wav", _make_balanced_mix(duration=0.5))
    with pytest.raises(ValueError, match="FLMCP_ALLOWED_DIRS"):
        reference_mix_match.analyze_audio_mix_profile(wav_outside)
    monkeypatch.delenv("FLMCP_ALLOWED_DIRS", raising=False)

    # 5c. Enforce flp_parser._MAX_BYTES before reading oversized .flp files.
    monkeypatch.setattr(flp_parser, "_MAX_BYTES", 64)
    with pytest.raises(ValueError, match="limit"):
        delivery_pack.export_flp_midi_pack(hostile_flp, tmp_path / "m_over")
    with pytest.raises(ValueError, match="limit"):
        delivery_pack.export_delivery_pack(hostile_flp, tmp_path / "p_over", dry_run=True)
    with pytest.raises(ValueError, match="limit"):
        reference_mix_match.match_flp_to_reference(hostile_flp, wav_outside)

    # 5d. Parameter validation errors.
    with pytest.raises(ValueError, match="renderer"):
        delivery_pack.export_delivery_pack(hostile_flp, tmp_path / "bad_r", renderer="invalid")
    with pytest.raises(ValueError, match="platform"):
        delivery_pack.export_delivery_pack(hostile_flp, tmp_path / "bad_p", platform="tiktok")
    with pytest.raises(ValueError, match="platform"):
        reference_mix_match.compare_mix_to_reference(wav_outside, wav_outside, platform="tiktok")
    with pytest.raises(ValueError, match="max_eq_move_db"):
        reference_mix_match.compare_mix_to_reference(wav_outside, wav_outside, max_eq_move_db=float("nan"))


def test_zero_flmcp_state_leakage(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("FLMCP_PERSIST_STATE", "0")
    state_dir = Path.home() / ".flmcp" / "state"
    before = (
        {p.name: p.stat().st_mtime_ns for p in state_dir.iterdir()}
        if state_dir.is_dir()
        else None
    )

    flp_path = _build_demo_flp(tmp_path / "no_leak.flp")
    ref_wav = _write_stereo_wav(tmp_path / "ref.wav", _make_balanced_mix(duration=1.0))
    r1 = reference_mix_match.match_flp_to_reference(flp_path, ref_wav, max_seconds=2.0)
    r2 = delivery_pack.export_delivery_pack(
        flp_path, tmp_path / "pack", renderer="preview", max_seconds=2.0, dry_run=False
    )
    assert r1["ok"] is True and r2["ok"] is True

    after = (
        {p.name: p.stat().st_mtime_ns for p in state_dir.iterdir()}
        if state_dir.is_dir()
        else None
    )
    assert after == before, f"Leaked state files in {state_dir}: before={before} after={after}"


def test_compact_mcp_match_reference_and_delivery_pack_end_to_end(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
):
    """Verify wired compact MCP tools fl_mixer(match_reference) and fl_flp(export_delivery_pack / delivery_pack)."""
    from anyio import run
    from mcp.client import Client

    from fl_studio_mcp.server import build_app

    monkeypatch.setenv("FLMCP_PERSIST_STATE", "0")
    monkeypatch.setenv("FLMCP_TOOLSETS", "compact")
    monkeypatch.delenv("FLMCP_DISABLE_TOOLS", raising=False)
    monkeypatch.delenv("FLMCP_ALLOWED_DIRS", raising=False)

    flp_path = _build_demo_flp(tmp_path / "compact_song.flp")
    ref_wav = _write_stereo_wav(tmp_path / "compact_ref.wav", _make_balanced_mix(duration=1.2))
    out_dir = tmp_path / "compact_pack"

    async def exercise():
        async with Client(build_app()) as client:
            # 1) Search 4.0 discovers both newly wired killer tools at Top-2!
            s_ref = (await client.call_tool("fl_search_tools", {"query": "match my mix to reference track"})).structured_content
            ref_names = [t["name"] for t in s_ref["tools"][:2]]
            assert "mixer_match_reference" in ref_names, s_ref["tools"][:4]

            s_del = (await client.call_tool("fl_search_tools", {"query": "export beat lease delivery pack stems midi"})).structured_content
            del_names = [t["name"] for t in s_del["tools"][:2]]
            assert "project_export_delivery_pack" in del_names, s_del["tools"][:4]

            # 2) Compact fl_mixer(action='match_reference') on offline .flp + reference WAV
            m_res = (await client.call_tool(
                "fl_mixer",
                {
                    "action": "match_reference",
                    "args": {
                        "flp_path": str(flp_path),
                        "reference_path": str(ref_wav),
                        "platform": "spotify",
                        "max_seconds": 2.0,
                    },
                },
            )).structured_content
            assert m_res["ok"] is True
            assert 0.0 <= float(m_res["match_score"]) <= 100.0
            assert "deltas" in m_res and "bands" in m_res["deltas"]
            assert "master_eq_curve" in m_res and "actions" in m_res

            # 3) Compact fl_flp(action='delivery_pack') alias dry_run=True then export_delivery_pack dry_run=False
            d_dry = (await client.call_tool(
                "fl_flp",
                {
                    "action": "delivery_pack",
                    "args": {
                        "flp_path": str(flp_path),
                        "output_dir": str(out_dir),
                        "renderer": "preview",
                        "dry_run": True,
                    },
                },
            )).structured_content
            assert d_dry["ok"] is True and d_dry["dry_run"] is True
            assert d_dry.get("resolved_action") == "export_delivery_pack"
            assert not out_dir.exists()

            d_wet = (await client.call_tool(
                "fl_flp",
                {
                    "action": "export_delivery_pack",
                    "args": {
                        "flp_path": str(flp_path),
                        "output_dir": str(out_dir),
                        "renderer": "preview",
                        "max_seconds": 2.0,
                        "dry_run": False,
                    },
                },
            )).structured_content
            assert d_wet["ok"] is True and d_wet["dry_run"] is False
            assert (out_dir / "DELIVERY_REPORT.json").is_file()
            assert (out_dir / "DELIVERY_CERTIFICATE.md").is_file()

    run(exercise)
