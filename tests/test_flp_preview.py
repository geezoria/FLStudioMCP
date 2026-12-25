"""Comprehensive unit, DSP, security, and KPI tests for ``fl_studio_mcp.flp_preview``."""

from __future__ import annotations

import io
import logging
import math
import os
import struct
import subprocess
import sys
import tempfile
import textwrap
import types
import wave
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import soundfile as sf

from fl_studio_mcp import (
    audio_synth,
    flp_builder,
    flp_parser,
    flp_preview,
    flp_writer,
    path_guard,
)
from fl_studio_mcp.bench_suite import _compute_chroma_12, _detect_onsets_sec, _onset_f1


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _write_wav(path: Path, data: np.ndarray, sr: int = 22050) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    arr = np.asarray(data, dtype=np.float32)
    if arr.ndim == 1:
        arr = np.stack([arr, arr], axis=1)
    pcm = np.round(np.clip(arr, -1.0, 1.0) * 32767.0).astype("<i2")
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(arr.shape[1])
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(pcm.tobytes())
    return path


def _read_stereo(path: Path) -> tuple[np.ndarray, int]:
    data, sr = sf.read(str(path), dtype="float32", always_2d=True)
    return data, int(sr)


def _dominant_freq_hz(mono: np.ndarray, sr: int, fmin: float = 30.0, fmax: float = 4000.0) -> float:
    x = np.asarray(mono, dtype=np.float64)
    if x.size < 64:
        return 0.0
    win = np.hanning(x.size)
    spec = np.abs(np.fft.rfft(x * win))
    freqs = np.fft.rfftfreq(x.size, d=1.0 / sr)
    mask = (freqs >= fmin) & (freqs <= fmax)
    if not np.any(mask):
        return 0.0
    idx = int(np.argmax(spec[mask]))
    return float(freqs[mask][idx])


def _make_ogg_in_wav(path: Path, freq_hz: float = 440.0, duration: float = 0.25, sr: int = 22050) -> Path:
    """Create a real FL-style Ogg-Vorbis-in-WAV (format tag 0x674F) sample file."""
    t = np.arange(int(sr * duration), dtype=np.float32) / sr
    tone = (0.7 * np.sin(2.0 * math.pi * freq_hz * t)).astype(np.float32)
    ogg_buf = io.BytesIO()
    sf.write(ogg_buf, tone, sr, format="OGG", subtype="VORBIS")
    ogg_bytes = ogg_buf.getvalue()
    assert ogg_bytes.startswith(b"OggS")

    # Pack RIFF/WAVE with format tag 0x674F and Ogg Vorbis payload in the data chunk.
    fmt_chunk = struct.pack("<HHIIHH", 0x674F, 1, sr, sr * 2, 2, 16)
    data_pad = b"\x00" if (len(ogg_bytes) % 2) else b""
    body = (
        b"WAVE"
        + b"fmt " + struct.pack("<I", len(fmt_chunk)) + fmt_chunk
        + b"data" + struct.pack("<I", len(ogg_bytes)) + ogg_bytes + data_pad
    )
    path.write_bytes(b"RIFF" + struct.pack("<I", len(body)) + body)
    return path


# ---------------------------------------------------------------------------
# 1. Lazy import & zero-stdout hygiene
# ---------------------------------------------------------------------------

def test_flp_preview_lazy_imports_and_no_stdout(tmp_path: Path):
    flp_path = tmp_path / "lazy_check.flp"
    flp_builder.build_flp(
        flp_path,
        tempo=124.5,
        channels=[{"name": "Lead", "kind": "generator", "plugin": "Sytrus", "mixer_track": 1}],
        patterns=[{"index": 1, "name": "P1", "notes": [{"channel": 0, "midi": 60, "start_bar": 0.0, "length_bars": 0.5}]}],
        placements=[{"pattern": 1, "track": 1, "start_bar": 1.0, "length_bars": 1.0}],
        auto_graft_factory=False,
        overwrite=True,
        dry_run=False,
    )
    src_dir = str(Path(flp_preview.__file__).resolve().parents[1])
    code = textwrap.dedent(
        f"""
        import sys
        sys.path.insert(0, {src_dir!r})
        import fl_studio_mcp.flp_preview as fp
        _pb = fp.pedalboard_available()
        graph = fp.inspect_flp_render_graph({str(flp_path)!r})
        assert graph["ok"] is True
        assert abs(graph["tempo"] - 124.5) < 1e-6
        heavy = [
            m for m in (
                "numpy", "scipy", "soundfile", "librosa", "pedalboard",
                "sounddevice", "torch", "demucs", "basic_pitch", "sklearn",
            )
            if m in sys.modules
        ]
        assert not heavy, f"heavy deps eagerly imported: {{heavy!r}}"
        """
    )
    env = dict(os.environ)
    env["PYTHONPATH"] = src_dir
    res = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, env=env)
    assert res.returncode == 0, f"stdout={res.stdout!r} stderr={res.stderr!r}"
    # Neither importing nor inspecting may print anything to stdout (MCP channel).
    assert res.stdout == "", f"unexpected stdout output: {res.stdout!r}"


# ---------------------------------------------------------------------------
# 2. Binary FLhd/FLdt graph inspection (FL 2024-2026 + pattern fallback)
# ---------------------------------------------------------------------------

def test_inspect_flp_render_graph_full_fields_and_time_sig(tmp_path: Path):
    flp_path = tmp_path / "full_graph.flp"
    flp_builder.build_flp(
        flp_path,
        tempo=138.25,
        title="Graph Test",
        author="Agent",
        genre="Trap",
        time_sig_num=7,
        time_sig_den=8,
        beats_per_bar=3.5,
        channels=[
            {"name": "808", "kind": "generator", "plugin": "3x Osc", "mixer_track": 1},
            {
                "name": "Vol Auto",
                "kind": "automation_clip",
                "target": {"kind": "mixer_volume", "track": 1},
                "formula": "1-Input",
                "points": [
                    {"bar": 0.0, "value": 0.2, "tension": 0.0},
                    {"bar": 1.0, "value": 0.9, "tension": 0.5, "mode": "single_curve"},
                ],
            },
        ],
        patterns=[{
            "index": 1,
            "name": "Bassline",
            "notes": [
                {
                    "channel": 0, "midi": 36, "start_bar": 0.0, "length_bars": 0.5,
                    "velocity": 0.9, "pan": -0.25, "fine_pitch": 125, "release": 80,
                },
                {
                    "channel": 0, "midi": 48, "start_bar": 0.25, "length_bars": 0.25,
                    "slide": True,
                },
            ],
        }],
        placements=[
            {"pattern": 1, "track": 1, "start_bar": 1.0, "length_bars": 1.0},
            {"channel": 1, "track": 2, "start_bar": 1.0, "length_bars": 1.0},
        ],
        mixer_routes=[
            {"src": 1, "dst": 0, "enabled": False},
            {"src": 1, "dst": 4},
            {"src": 1, "dst": 2, "sidechain": True},
        ],
        auto_graft_factory=False,
        overwrite=True,
        dry_run=False,
    )
    graph = flp_preview.inspect_flp_render_graph(flp_path)
    assert graph["ok"] is True
    assert graph["tempo"] == pytest.approx(138.25)
    assert graph["time_signature"] == {"numerator": 7, "denominator": 8}
    assert graph["beats_per_bar"] == pytest.approx(3.5)
    assert graph["title"] == "Graph Test"
    assert graph["render_mode"] == "playlist"
    assert len(graph["channels"]) == 2
    assert graph["channels"][0]["role"] == "808"
    assert graph["channels"][1]["kind"] == "automation_clip"
    assert graph["channels"][1]["envelope"]["point_count"] == 2

    notes = graph["patterns"][0]["notes"]
    assert len(notes) == 2
    assert notes[0]["fine_pitch"] == 125
    assert notes[0]["release"] == 80
    assert notes[1]["slide"] is True

    assert len(graph["automation_links"]) == 1
    assert graph["automation_links"][0]["kind"] == "mixer_volume"
    assert graph["automation_links"][0]["formula"] == "1-Input"
    assert any(r["src"] == 1 and r["dst"] == 4 for r in graph["mixer_routing"]["routes"])
    assert any(r["src"] == 1 and r["dst"] == 2 and r["sidechain"] for r in graph["mixer_routing"]["routes"])


def test_inspect_legacy_coarse_fine_tempo_and_corrupt_header(tmp_path: Path):
    # Minimal FLhd/FLdt using legacy ev 66 (coarse BPM=112) + ev 93 (fine=500 -> 112.5 BPM).
    enc = flp_writer._encode_event
    body = b"".join([
        enc(199, b"11.0.4\0"),
        enc(66, 112),
        enc(93, 500),
        enc(64, 0),
        enc(21, 2),
        enc(203, b"Synth\0"),
    ])
    raw = b"FLhd" + struct.pack("<IHHH", 6, 0, 1, 96) + b"FLdt" + struct.pack("<I", len(body)) + body
    legacy_flp = tmp_path / "legacy.flp"
    legacy_flp.write_bytes(raw)
    graph = flp_preview.inspect_flp_render_graph(legacy_flp)
    assert graph["tempo"] == pytest.approx(112.5)
    assert graph["channels"][0]["name"] == "Synth"

    bad = tmp_path / "corrupt.flp"
    bad.write_bytes(b"NOT_AN_FLP_FILE")
    with pytest.raises(ValueError, match="FLhd"):
        flp_preview.inspect_flp_render_graph(bad)


def test_pattern_only_fallback_and_empty_flag(tmp_path: Path):
    pat_only = tmp_path / "pattern_only.flp"
    flp_builder.build_flp(
        pat_only,
        tempo=120.0,
        channels=[{"name": "Keys", "kind": "generator", "plugin": "FLEX", "mixer_track": 1}],
        patterns=[
            {"index": 1, "name": "Intro", "notes": [{"channel": 0, "midi": 60, "start_bar": 0.0, "length_bars": 0.5}]},
            {"index": 2, "name": "Hook", "notes": [{"channel": 0, "midi": 67, "start_bar": 0.0, "length_bars": 0.5}]},
        ],
        placements=[],
        auto_graft_factory=False,
        overwrite=True,
        dry_run=False,
    )
    g_fb = flp_preview.inspect_flp_render_graph(pat_only, fallback_pattern_mode=True)
    assert g_fb["render_mode"] == "pattern_fallback"
    assert len(g_fb["placements"]) == 2
    assert g_fb["placements"][1]["position_ticks"] > g_fb["placements"][0]["position_ticks"]

    g_nofb = flp_preview.inspect_flp_render_graph(pat_only, fallback_pattern_mode=False)
    assert g_nofb["render_mode"] == "empty"
    assert g_nofb["placements"] == []
    assert "no_playlist_placements" in g_nofb["warnings"]

    out_wav = tmp_path / "pattern_only.wav"
    res = flp_preview.render_flp_preview(pat_only, output_path=out_wav, max_seconds=6.0)
    assert res["ok"] is True
    assert res["render_mode"] == "pattern_fallback"
    assert res["audit"]["silent"] is False
    assert res["notes_rendered"] == 2


# ---------------------------------------------------------------------------
# 3. Audio clips, pitch-shifted sampler, and FL Ogg-in-WAV (0x674F)
# ---------------------------------------------------------------------------

def test_audio_clip_placement_and_sampler_pitch_shift(tmp_path: Path):
    sr = 22050
    t = np.arange(int(sr * 0.6), dtype=np.float32) / sr
    sine_261 = 0.75 * np.sin(2.0 * math.pi * 261.6256 * t)  # C4 = 261.63 Hz
    sample_wav = _write_wav(tmp_path / "c4_tone.wav", sine_261, sr=sr)

    # Audio clip placed at bar 2.0 (t = 2.0 s at 120 BPM) for 0.5 bars (1.0 s -> clipped to 0.6 s sample).
    ac_flp = tmp_path / "audio_clip.flp"
    flp_builder.build_flp(
        ac_flp,
        tempo=120.0,
        channels=[{"name": "Stem", "kind": "audio_clip", "sample_path": str(sample_wav), "mixer_track": 1}],
        patterns=[],
        placements=[{"channel": 0, "track": 1, "start_bar": 2.0, "length_bars": 0.5}],
        auto_graft_factory=False,
        overwrite=True,
        dry_run=False,
    )
    ac_out = tmp_path / "ac_out.wav"
    res = flp_preview.render_flp_preview(ac_flp, output_path=ac_out, sample_rate=sr, max_seconds=5.0)
    assert res["ok"] is True
    assert res["audio_clips_rendered"] == 1
    data, _ = _read_stereo(ac_out)
    bar1_rms = float(np.sqrt(np.mean(data[: int(sr * 1.8)] ** 2)))
    bar2_rms = float(np.sqrt(np.mean(data[int(sr * 2.05) : int(sr * 2.5)] ** 2)))
    assert bar1_rms < 1e-4
    assert bar2_rms > 0.25

    # Sampler channel: C5 (midi=60 -> 1x = 261.6 Hz) in bar 1, C6 (midi=72 -> 2x = 523.3 Hz) in bar 2.
    samp_flp = tmp_path / "sampler_pitch.flp"
    flp_builder.build_flp(
        samp_flp,
        tempo=120.0,
        channels=[{"name": "ToneSamp", "kind": "sampler", "sample_path": str(sample_wav), "mixer_track": 1}],
        patterns=[{
            "index": 1,
            "name": "PitchTest",
            "notes": [
                {"channel": 0, "midi": 60, "start_bar": 0.0, "length_bars": 0.4, "velocity": 0.9},
                {"channel": 0, "midi": 72, "start_bar": 1.0, "length_bars": 0.4, "velocity": 0.9},
            ],
        }],
        placements=[{"pattern": 1, "track": 1, "start_bar": 1.0, "length_bars": 2.0}],
        auto_graft_factory=False,
        overwrite=True,
        dry_run=False,
    )
    samp_out = tmp_path / "samp_out.wav"
    sres = flp_preview.render_flp_preview(samp_flp, output_path=samp_out, sample_rate=sr, max_seconds=5.0)
    assert sres["ok"] is True
    sdata, _ = _read_stereo(samp_out)
    mono = sdata.mean(axis=1)
    f_low = _dominant_freq_hz(mono[int(sr * 0.05) : int(sr * 0.55)], sr)
    f_high = _dominant_freq_hz(mono[int(sr * 2.05) : int(sr * 2.32)], sr)
    assert 250.0 <= f_low <= 275.0
    assert 505.0 <= f_high <= 545.0


def test_ogg_in_wav_sample_decodes_cleanly(tmp_path: Path):
    ogg_wav = _make_ogg_in_wav(tmp_path / "fl_factory_ogg.wav", freq_hz=330.0)
    flp_path = tmp_path / "ogg_samp.flp"
    flp_builder.build_flp(
        flp_path,
        tempo=120.0,
        channels=[{"name": "FactoryOgg", "kind": "sampler", "sample_path": str(ogg_wav), "mixer_track": 1}],
        patterns=[{"index": 1, "name": "Hit", "notes": [{"channel": 0, "midi": 60, "start_bar": 0.0, "length_bars": 0.25}]}],
        placements=[{"pattern": 1, "track": 1, "start_bar": 1.0, "length_bars": 1.0}],
        auto_graft_factory=False,
        overwrite=True,
        dry_run=False,
    )
    out = tmp_path / "ogg_out.wav"
    res = flp_preview.render_flp_preview(flp_path, output_path=out, max_seconds=3.0)
    assert res["ok"] is True
    assert res["audit"]["silent"] is False
    assert res["audit"]["missing_samples"] == []
    data, sr = _read_stereo(out)
    freq = _dominant_freq_hz(data[: int(sr * 0.25)].mean(axis=1), sr)
    assert 315.0 <= freq <= 345.0


# ---------------------------------------------------------------------------
# 4. Role-aware generator synths + FL slide notes
# ---------------------------------------------------------------------------

def test_all_generator_roles_and_fpc_gm_drums(tmp_path: Path):
    flp_path = tmp_path / "all_roles.flp"
    flp_builder.build_flp(
        flp_path,
        tempo=120.0,
        channels=[
            {"name": "Sub 808", "kind": "generator", "plugin": "3x Osc", "mixer_track": 1},
            {"name": "Reese Bass", "kind": "generator", "plugin": "Sytrus", "mixer_track": 2},
            {"name": "Warm Pad", "kind": "generator", "plugin": "FLEX", "mixer_track": 3},
            {"name": "Arp Pluck", "kind": "generator", "plugin": "Sakura", "mixer_track": 4},
            {"name": "Bright Lead", "kind": "generator", "plugin": "Harmor", "mixer_track": 5},
            {"name": "FPC Kit", "kind": "generator", "plugin": "FPC", "mixer_track": 6},
        ],
        patterns=[{
            "index": 1,
            "name": "Full",
            "notes": [
                {"channel": 0, "midi": 36, "start_bar": 0.0, "length_bars": 0.5, "velocity": 0.9},
                {"channel": 1, "midi": 40, "start_bar": 0.0, "length_bars": 0.5, "velocity": 0.8},
                {"channel": 2, "midi": 60, "start_bar": 0.0, "length_bars": 1.0, "velocity": 0.75},
                {"channel": 3, "midi": 72, "start_bar": 0.25, "length_bars": 0.25, "velocity": 0.85},
                {"channel": 4, "midi": 67, "start_bar": 0.5, "length_bars": 0.4, "velocity": 0.85},
                {"channel": 5, "midi": 36, "start_bar": 0.0, "length_bars": 0.125, "velocity": 0.95},
                {"channel": 5, "midi": 38, "start_bar": 0.25, "length_bars": 0.125, "velocity": 0.9},
                {"channel": 5, "midi": 39, "start_bar": 0.5, "length_bars": 0.125, "velocity": 0.85},
                {"channel": 5, "midi": 42, "start_bar": 0.125, "length_bars": 0.125, "velocity": 0.7},
                {"channel": 5, "midi": 46, "start_bar": 0.75, "length_bars": 0.125, "velocity": 0.75},
            ],
        }],
        placements=[{"pattern": 1, "track": 1, "start_bar": 1.0, "length_bars": 1.0}],
        auto_graft_factory=False,
        overwrite=True,
        dry_run=False,
    )
    graph = flp_preview.inspect_flp_render_graph(flp_path)
    assert [c["role"] for c in graph["channels"]] == ["808", "bass", "pad", "pluck", "lead", "drums"]

    out = tmp_path / "roles.wav"
    res = flp_preview.render_flp_preview(flp_path, output_path=out, max_seconds=4.0)
    assert res["ok"] is True
    assert res["audit"]["silent"] is False
    assert res["audit"]["silent_channels"] == []
    assert res["notes_rendered"] == 10
    for tr in ("1", "2", "3", "4", "5", "6", "0"):
        assert res["audit"]["track_rms_dbfs"][tr] > -60.0


def test_fl_slide_note_glides_pitch_and_respects_note_color(tmp_path: Path):
    sr = 22050
    flp_path = tmp_path / "slide_808.flp"
    flp_builder.build_flp(
        flp_path,
        tempo=120.0,
        channels=[{"name": "808", "kind": "generator", "plugin": "3x Osc", "mixer_track": 1}],
        patterns=[{
            "index": 1,
            "name": "Glide",
            "notes": [
                # Sustained C2 (65.41 Hz) across 2 bars (4 s), color 0.
                {"channel": 0, "midi": 36, "start_bar": 0.0, "length_bars": 2.0, "velocity": 0.9, "color": 0},
                # Different-color slide (color 1) should NOT affect color 0!
                {"channel": 0, "midi": 60, "start_bar": 0.1, "length_bars": 0.1, "slide": True, "color": 1},
                # Same-color slide (color 0) glides C2 -> C3 (130.81 Hz) between bar 0.75 and bar 1.0.
                {"channel": 0, "midi": 48, "start_bar": 0.75, "length_bars": 0.25, "slide": True, "color": 0},
            ],
        }],
        placements=[{"pattern": 1, "track": 1, "start_bar": 1.0, "length_bars": 2.0}],
        auto_graft_factory=False,
        overwrite=True,
        dry_run=False,
    )
    out = tmp_path / "slide_out.wav"
    res = flp_preview.render_flp_preview(flp_path, output_path=out, sample_rate=sr, max_seconds=5.0)
    assert res["ok"] is True
    data, _ = _read_stereo(out)
    mono = data.mean(axis=1)
    f_before = _dominant_freq_hz(mono[int(sr * 0.4) : int(sr * 1.3)], sr, fmin=35.0, fmax=400.0)
    f_after = _dominant_freq_hz(mono[int(sr * 2.2) : int(sr * 3.5)], sr, fmin=35.0, fmax=400.0)
    assert 60.0 <= f_before <= 72.0, f"expected ~65.4 Hz before slide, got {f_before}"
    assert 122.0 <= f_after <= 140.0, f"expected ~130.8 Hz after slide, got {f_after}"


# ---------------------------------------------------------------------------
# 5. Mixer automation, mapping formulas, lowpass sweeps, & bus routing
# ---------------------------------------------------------------------------

def test_automation_volume_pan_cutoff_and_formula(tmp_path: Path):
    sr = 22050
    flp_path = tmp_path / "auto_multi.flp"
    flp_builder.build_flp(
        flp_path,
        tempo=120.0,
        channels=[
            {"name": "Tone", "kind": "generator", "plugin": "Sytrus", "mixer_track": 1},
            {
                "name": "Inverted Vol",
                "kind": "automation_clip",
                "target": {"kind": "mixer_volume", "track": 1},
                "formula": "1-Input",
                "points": [
                    {"bar": 0.0, "value": 1.0, "tension": 0.0},   # 1-1.0 = 0.0 (silent bar 1)
                    {"bar": 1.0, "value": 1.0, "tension": 0.0, "mode": "hold"},
                    {"bar": 1.02, "value": 0.15, "tension": 0.0},  # 1-0.15 = 0.85 (loud bar 2)
                    {"bar": 2.0, "value": 0.15, "tension": 0.0},
                ],
            },
            {
                "name": "Pan Sweep",
                "kind": "automation_clip",
                "target": {"kind": "mixer_pan", "track": 1},
                "points": [
                    {"bar": 0.0, "value": 0.0, "tension": 0.0},   # hard left
                    {"bar": 1.5, "value": 0.0, "tension": 0.0, "mode": "hold"},
                    {"bar": 1.52, "value": 1.0, "tension": 0.0},  # hard right
                    {"bar": 2.0, "value": 1.0, "tension": 0.0},
                ],
            },
        ],
        patterns=[{
            "index": 1,
            "name": "Hold",
            "notes": [{"channel": 0, "midi": 60, "start_bar": 0.0, "length_bars": 2.0, "velocity": 0.9}],
        }],
        placements=[
            {"pattern": 1, "track": 1, "start_bar": 1.0, "length_bars": 2.0},
            {"channel": 1, "track": 2, "start_bar": 1.0, "length_bars": 2.0},
            {"channel": 2, "track": 3, "start_bar": 1.0, "length_bars": 2.0},
        ],
        auto_graft_factory=False,
        overwrite=True,
        dry_run=False,
    )
    out = tmp_path / "auto_multi.wav"
    res = flp_preview.render_flp_preview(flp_path, output_path=out, sample_rate=sr, max_seconds=5.0)
    assert res["ok"] is True
    assert res["automation_lanes_active"] == 2
    data, _ = _read_stereo(out)
    # Bar 1 (0.2..1.8s) is silent due to 1-Input formula; Bar 2 (2.2..3.8s) is loud.
    rms_bar1 = float(np.sqrt(np.mean(data[int(sr * 0.2) : int(sr * 1.8)] ** 2)))
    rms_bar2 = float(np.sqrt(np.mean(data[int(sr * 2.2) : int(sr * 3.8)] ** 2)))
    assert rms_bar1 < 1e-4
    assert rms_bar2 > 0.15

    # In bar 2.0..2.8s (bar 1.0..1.4 local -> t=2.2..2.8s), pan is hard left; t=3.2..3.8s is hard right.
    left_half = data[int(sr * 2.2) : int(sr * 2.8)]
    right_half = data[int(sr * 3.2) : int(sr * 3.8)]
    assert float(np.mean(left_half[:, 0] ** 2)) > 20.0 * (float(np.mean(left_half[:, 1] ** 2)) + 1e-12)
    assert float(np.mean(right_half[:, 1] ** 2)) > 20.0 * (float(np.mean(right_half[:, 0] ** 2)) + 1e-12)


def test_channel_cutoff_lowpass_sweep_changes_spectral_centroid(tmp_path: Path):
    sr = 22050
    flp_path = tmp_path / "cutoff_sweep.flp"
    flp_builder.build_flp(
        flp_path,
        tempo=120.0,
        channels=[
            {"name": "Reese Bass", "kind": "generator", "plugin": "Sytrus", "mixer_track": 1},
            {
                "name": "Cutoff",
                "kind": "automation_clip",
                "target": {"kind": "channel_cutoff", "channel": 0},
                "points": [
                    {"bar": 0.0, "value": 0.15, "tension": 0.0},
                    {"bar": 1.0, "value": 0.15, "tension": 0.0},
                    {"bar": 1.05, "value": 0.98, "tension": 0.0},
                    {"bar": 2.0, "value": 0.98, "tension": 0.0},
                ],
            },
        ],
        patterns=[{
            "index": 1,
            "name": "Hold",
            "notes": [{"channel": 0, "midi": 55, "start_bar": 0.0, "length_bars": 2.0, "velocity": 0.9}],
        }],
        placements=[
            {"pattern": 1, "track": 1, "start_bar": 1.0, "length_bars": 2.0},
            {"channel": 1, "track": 2, "start_bar": 1.0, "length_bars": 2.0},
        ],
        auto_graft_factory=False,
        overwrite=True,
        dry_run=False,
    )
    out = tmp_path / "cutoff.wav"
    res = flp_preview.render_flp_preview(flp_path, output_path=out, sample_rate=sr, max_seconds=5.0)
    assert res["ok"] is True
    data, _ = _read_stereo(out)
    mono = data.mean(axis=1)

    def _centroid(seg: np.ndarray) -> float:
        spec = np.abs(np.fft.rfft(seg * np.hanning(seg.size)))
        freqs = np.fft.rfftfreq(seg.size, d=1.0 / sr)
        return float(np.sum(freqs * spec) / max(float(np.sum(spec)), 1e-12))

    c_dark = _centroid(mono[int(sr * 0.25) : int(sr * 1.75)])
    c_bright = _centroid(mono[int(sr * 2.25) : int(sr * 3.75)])
    assert c_bright > c_dark * 1.25, f"expected cutoff open centroid ({c_bright:.1f}) > closed ({c_dark:.1f})"


def test_mixer_bus_routing_sidechain_exclusion_and_cycle_safety(tmp_path: Path):
    # Track 1 -> Bus 5 -> Master (0), Track 1 disconnected from Master, Track 1 sidechained to Track 2 (0.0).
    flp_bus = tmp_path / "bus_routing.flp"
    flp_builder.build_flp(
        flp_bus,
        tempo=120.0,
        channels=[{"name": "Lead", "kind": "generator", "plugin": "Sytrus", "mixer_track": 1}],
        patterns=[{"index": 1, "name": "Note", "notes": [{"channel": 0, "midi": 64, "start_bar": 0.0, "length_bars": 1.0}]}],
        placements=[{"pattern": 1, "track": 1, "start_bar": 1.0, "length_bars": 1.0}],
        mixer_routes=[
            {"src": 1, "dst": 0, "enabled": False},
            {"src": 1, "dst": 5, "level": 0.8},
            {"src": 1, "dst": 2, "sidechain": True},
        ],
        auto_graft_factory=False,
        overwrite=True,
        dry_run=False,
    )
    res = flp_preview.render_flp_preview(flp_bus, output_path=tmp_path / "bus.wav", max_seconds=3.0)
    assert res["ok"] is True
    assert res["audit"]["silent"] is False
    assert res["audit"]["track_rms_dbfs"]["1"] > -40.0
    assert res["audit"]["track_rms_dbfs"]["5"] > -40.0
    assert res["audit"]["track_rms_dbfs"]["0"] > -40.0
    # Sidechain destination track 2 received ZERO audio pass!
    assert res["audit"]["track_rms_dbfs"].get("2", -120.0) <= -85.0

    # Disconnected track with ONLY a 0.0 sidechain send must remain silent on Master.
    flp_sc_only = tmp_path / "sc_only.flp"
    flp_builder.build_flp(
        flp_sc_only,
        tempo=120.0,
        channels=[{"name": "SC", "kind": "generator", "plugin": "3x Osc", "mixer_track": 1}],
        patterns=[{"index": 1, "name": "Note", "notes": [{"channel": 0, "midi": 60, "start_bar": 0.0, "length_bars": 1.0}]}],
        placements=[{"pattern": 1, "track": 1, "start_bar": 1.0, "length_bars": 1.0}],
        mixer_routes=[
            {"src": 1, "dst": 0, "enabled": False},
            {"src": 1, "dst": 2, "sidechain": True},
        ],
        auto_graft_factory=False,
        overwrite=True,
        dry_run=False,
    )
    res_sc = flp_preview.render_flp_preview(flp_sc_only, output_path=tmp_path / "sc_only.wav", max_seconds=3.0)
    assert res_sc["audit"]["silent"] is True

    # Cycle-safe topological ordering unit check.
    warns: list[str] = []
    order = flp_preview._topological_mixer_order(
        {1, 2, 3, 0},
        {
            1: [(2, None, False)],
            2: [(3, None, False)],
            3: [(1, None, False), (0, None, False)],
        },
        warns,
    )
    assert order[-1] == 0
    assert set(order) == {0, 1, 2, 3}
    assert any("mixer_routing_cycle_detected" in w for w in warns)


# ---------------------------------------------------------------------------
# 6. Bar slicing, stem export, musical critique, clipping & phase audit
# ---------------------------------------------------------------------------

def test_bar_slicing_stems_and_critique(tmp_path: Path):
    flp_path = tmp_path / "bars_4.flp"
    flp_builder.build_flp(
        flp_path,
        tempo=120.0,
        channels=[
            {"name": "Lead", "kind": "generator", "plugin": "Sytrus", "mixer_track": 1},
            {"name": "808", "kind": "generator", "plugin": "3x Osc", "mixer_track": 2},
        ],
        patterns=[{
            "index": 1,
            "name": "Phrase",
            "notes": [
                {"channel": 0, "midi": 60, "start_bar": 0.0, "length_bars": 0.5},
                {"channel": 0, "midi": 67, "start_bar": 1.0, "length_bars": 0.5},
                {"channel": 1, "midi": 36, "start_bar": 0.0, "length_bars": 1.0},
                {"channel": 1, "midi": 43, "start_bar": 1.0, "length_bars": 1.0},
            ],
        }],
        placements=[
            {"pattern": 1, "track": 1, "start_bar": 1.0, "length_bars": 2.0},
            {"pattern": 1, "track": 1, "start_bar": 3.0, "length_bars": 2.0},
        ],
        auto_graft_factory=False,
        overwrite=True,
        dry_run=False,
    )
    out = tmp_path / "sliced.wav"
    res = flp_preview.render_flp_preview(
        flp_path,
        output_path=out,
        start_bar=2.0,
        end_bar=4.0,
        include_track_stems=True,
        run_critique=True,
    )
    assert res["ok"] is True
    assert res["duration_sec"] == pytest.approx(4.0, abs=0.05)  # 2 bars @ 120 BPM = 4.0 s
    assert "stems" in res and "1" in res["stems"] and "2" in res["stems"]
    assert Path(res["stems"]["1"]["path"]).is_file()
    assert Path(res["stems"]["2"]["path"]).is_file()
    assert "critique" in res and res["critique"]["ok"] is True
    assert isinstance(res["critique"]["overall_score"], (int, float))
    assert res["audit"]["integrated_lufs"] is not None


def test_clipping_soft_limit_and_phase_inversion_audit(tmp_path: Path):
    sr = 22050
    # 1. Clipping detection: 6 loud tracks hitting Master simultaneously -> raw_peak > 0 dBFS, output <= -0.25 dBFS.
    flp_hot = tmp_path / "hot.flp"
    flp_builder.build_flp(
        flp_hot,
        tempo=120.0,
        channels=[{"name": f"Lead{i}", "kind": "generator", "plugin": "Sytrus", "mixer_track": i + 1} for i in range(6)],
        patterns=[{
            "index": 1,
            "name": "Hot",
            "notes": [{"channel": i, "midi": 60, "start_bar": 0.0, "length_bars": 1.0, "velocity": 1.0} for i in range(6)],
        }],
        placements=[{"pattern": 1, "track": 1, "start_bar": 1.0, "length_bars": 1.0}],
        auto_graft_factory=False,
        overwrite=True,
        dry_run=False,
    )
    r_hot = flp_preview.render_flp_preview(flp_hot, output_path=tmp_path / "hot.wav", sample_rate=sr, max_seconds=3.0)
    assert r_hot["audit"]["clipping"] is True
    assert r_hot["audit"]["raw_peak_dbfs"] > 0.0
    assert r_hot["audit"]["peak_dbfs"] <= -0.25

    # 2. Out-of-phase audio clip (L = +sin, R = -sin) -> negative stereo correlation & phase warning.
    t = np.arange(int(sr * 1.5), dtype=np.float32) / sr
    s = 0.5 * np.sin(2.0 * math.pi * 110.0 * t)
    inv_wav = _write_wav(tmp_path / "inverted.wav", np.stack([s, -s], axis=1), sr=sr)
    flp_phase = tmp_path / "phase.flp"
    flp_builder.build_flp(
        flp_phase,
        tempo=120.0,
        channels=[{"name": "InvClip", "kind": "audio_clip", "sample_path": str(inv_wav), "mixer_track": 1}],
        patterns=[],
        placements=[{"channel": 0, "track": 1, "start_bar": 1.0, "length_bars": 1.0}],
        auto_graft_factory=False,
        overwrite=True,
        dry_run=False,
    )
    r_ph = flp_preview.render_flp_preview(flp_phase, output_path=tmp_path / "phase.wav", sample_rate=sr, max_seconds=3.0)
    assert r_ph["audit"]["stereo_correlation"] is not None
    assert r_ph["audit"]["stereo_correlation"] < -0.9
    assert len(r_ph["audit"]["phase_issues"]) >= 1


# ---------------------------------------------------------------------------
# 7. Tier 2 pedalboard fallback & mocked plugin execution
# ---------------------------------------------------------------------------

def test_pedalboard_graceful_fallback_and_mocked_plugin(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    flp_path = tmp_path / "pb_test.flp"
    flp_builder.build_flp(
        flp_path,
        tempo=120.0,
        channels=[{"name": "Lead", "kind": "generator", "plugin": "Sytrus", "mixer_track": 1}],
        patterns=[{"index": 1, "name": "Note", "notes": [{"channel": 0, "midi": 60, "start_bar": 0.0, "length_bars": 0.5}]}],
        placements=[{"pattern": 1, "track": 1, "start_bar": 1.0, "length_bars": 1.0}],
        auto_graft_factory=False,
        overwrite=True,
        dry_run=False,
    )

    # Force pedalboard unavailable -> graceful degradation to DSP with informative warning.
    monkeypatch.setattr(flp_preview, "pedalboard_available", lambda: False)
    r_fb = flp_preview.render_flp_preview(
        flp_path, output_path=tmp_path / "pb_fallback.wav", use_pedalboard=True, max_seconds=2.5
    )
    assert r_fb["ok"] is True
    assert r_fb["engine"] == "dsp"
    assert r_fb["audit"]["engine"] == "dsp"
    assert any("pedalboard" in w.lower() for w in r_fb["warnings"])

    # Mock pedalboard module + dummy VST3 file -> executes Tier 2 path cleanly.
    fake_vst = tmp_path / "TestComp.vst3"
    fake_vst.write_bytes(b"mock-vst3")
    calls: list[str] = []

    fake_pb = types.ModuleType("pedalboard")

    def _load_plugin(p: str) -> Any:
        calls.append(p)
        return ("plugin", p)

    class _FakePedalboard:
        def __init__(self, plugins: list[Any]) -> None:
            self.plugins = plugins

        def __call__(self, buf: np.ndarray, sr: float) -> np.ndarray:
            return (buf * np.float32(0.5)).astype(np.float32)

    fake_pb.load_plugin = _load_plugin  # type: ignore[attr-defined]
    fake_pb.Pedalboard = _FakePedalboard  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "pedalboard", fake_pb)
    monkeypatch.setattr(flp_preview, "pedalboard_available", lambda: True)

    r_pb = flp_preview.render_flp_preview(
        flp_path,
        output_path=tmp_path / "pb_active.wav",
        use_pedalboard=True,
        vst_plugins=[str(fake_vst)],
        max_seconds=2.5,
    )
    assert r_pb["ok"] is True
    assert r_pb["engine"] == "pedalboard"
    assert r_pb["audit"]["engine"] == "pedalboard"
    assert len(calls) == 1 and Path(calls[0]) == fake_vst.resolve()


# ---------------------------------------------------------------------------
# 8. Security & path_guard enforcement + zero ~/.flmcp/state leakage
# ---------------------------------------------------------------------------

def test_security_guards_and_macro_traversal_blocked(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    # Sensitive flp_path / output_path rejected by path_guard.
    ssh_target = Path.home() / ".ssh" / "evil.flp"
    with pytest.raises(ValueError, match="Refusing read access"):
        flp_preview.inspect_flp_render_graph(ssh_target)

    valid_flp = tmp_path / "valid.flp"
    flp_builder.build_flp(
        valid_flp,
        tempo=120.0,
        channels=[{"name": "Lead", "kind": "generator", "plugin": "3x Osc", "mixer_track": 1}],
        patterns=[{"index": 1, "name": "P1", "notes": [{"channel": 0, "midi": 60, "start_bar": 0.0, "length_bars": 0.5}]}],
        placements=[{"pattern": 1, "track": 1, "start_bar": 1.0, "length_bars": 1.0}],
        auto_graft_factory=False,
        overwrite=True,
        dry_run=False,
    )
    with pytest.raises(ValueError, match="Refusing write access"):
        flp_preview.render_flp_preview(valid_flp, output_path=Path.home() / ".ssh" / "out.wav")

    # FL macro '..' traversal attack must NEVER escape root and must be recorded in missing_samples.
    secret_outside = tmp_path / "outside_secret.wav"
    _write_wav(secret_outside, np.ones((4000, 2), dtype=np.float32) * 0.5)
    fake_fl_root = tmp_path / "fl_install"
    (fake_fl_root / "Data" / "Patches").mkdir(parents=True)
    monkeypatch.setenv("FLMCP_FL_INSTALL_DIR", str(fake_fl_root))

    trav_flp = tmp_path / "traversal.flp"
    flp_builder.build_flp(
        trav_flp,
        tempo=120.0,
        channels=[
            {
                "name": "MacroEscape",
                "kind": "sampler",
                "sample_path": r"%FLStudioFactoryData%\..\outside_secret.wav",
                "mixer_track": 1,
            },
            {
                "name": "RelEscape",
                "kind": "sampler",
                "sample_path": "../outside_secret.wav",
                "mixer_track": 2,
            },
        ],
        patterns=[{
            "index": 1,
            "name": "Hit",
            "notes": [
                {"channel": 0, "midi": 60, "start_bar": 0.0, "length_bars": 0.25},
                {"channel": 1, "midi": 60, "start_bar": 0.0, "length_bars": 0.25},
            ],
        }],
        placements=[{"pattern": 1, "track": 1, "start_bar": 1.0, "length_bars": 1.0}],
        auto_graft_factory=False,
        overwrite=True,
        dry_run=False,
    )
    r_trav = flp_preview.render_flp_preview(trav_flp, output_path=tmp_path / "trav.wav", max_seconds=2.0)
    assert r_trav["ok"] is True
    assert r_trav["audit"]["silent"] is True
    assert len(r_trav["audit"]["missing_samples"]) == 2
    assert any(".." in w or "traversal" in w.lower() for w in r_trav["warnings"])

    # FLMCP_ALLOWED_DIRS restricts reads/writes cleanly.
    allowed_dir = tmp_path / "allowed"
    allowed_dir.mkdir()
    monkeypatch.setenv(path_guard.ALLOWED_DIRS_ENV, str(allowed_dir))
    with pytest.raises(ValueError, match="outside FLMCP_ALLOWED_DIRS"):
        flp_preview.render_flp_preview(valid_flp, output_path=allowed_dir / "out.wav")


def test_default_temp_output_keeps_flmcp_state_clean(tmp_path: Path):
    state_dir = Path.home() / ".flmcp" / "state"
    before = set(state_dir.rglob("*")) if state_dir.exists() else set()

    flp_path = tmp_path / "temp_out.flp"
    flp_builder.build_flp(
        flp_path,
        tempo=120.0,
        channels=[{"name": "Lead", "kind": "generator", "plugin": "3x Osc", "mixer_track": 1}],
        patterns=[{"index": 1, "name": "P1", "notes": [{"channel": 0, "midi": 60, "start_bar": 0.0, "length_bars": 0.5}]}],
        placements=[{"pattern": 1, "track": 1, "start_bar": 1.0, "length_bars": 1.0}],
        auto_graft_factory=False,
        overwrite=True,
        dry_run=False,
    )
    res = flp_preview.render_flp_preview(flp_path, output_path=None, max_seconds=2.0)
    out_p = Path(res["output_path"])
    try:
        assert res["ok"] is True
        assert out_p.is_file()
        assert out_p.suffix == ".wav"
    finally:
        out_p.unlink(missing_ok=True)

    after = set(state_dir.rglob("*")) if state_dir.exists() else set()
    assert after == before


# ---------------------------------------------------------------------------
# 9. End-to-end Wave 1 Pillar 1 Quantitative KPI Verification
# ---------------------------------------------------------------------------

@pytest.mark.timing
def test_preview_benchmark_kpis_meet_all_targets(tmp_path: Path):
    kick_wav = tmp_path / "kick.wav"
    snare_wav = tmp_path / "snare.wav"
    audio_synth.synthesize_kick(kick_wav, style="trap", overwrite=True)
    audio_synth.synthesize_snare(snare_wav, style="trap", overwrite=True)

    # 1. 8-bar multi-track beat (sampler drums + C minor 7 Sytrus lead).
    beat_flp = tmp_path / "beat_8bar.flp"
    notes_drums = []
    notes_mel = []
    for b in range(2):
        notes_drums.append({"channel": 0, "midi": 60, "time_bars": float(b), "duration_bars": 0.125, "velocity": 0.95})
        notes_drums.append({"channel": 0, "midi": 60, "time_bars": b + 0.5, "duration_bars": 0.125, "velocity": 0.90})
        notes_drums.append({"channel": 1, "midi": 60, "time_bars": b + 0.25, "duration_bars": 0.125, "velocity": 0.85})
        notes_drums.append({"channel": 1, "midi": 60, "time_bars": b + 0.75, "duration_bars": 0.125, "velocity": 0.85})
        for step_idx, m in enumerate((60, 63, 67, 70)):
            notes_mel.append({
                "channel": 2, "midi": m, "time_bars": b + step_idx * 0.25,
                "duration_bars": 0.22, "velocity": 0.8,
            })

    flp_builder.build_flp(
        beat_flp,
        tempo=120.0,
        title="Bench 8-Bar Beat",
        channels=[
            {"name": "Kick", "kind": "sampler", "sample_path": str(kick_wav), "mixer_track": 1},
            {"name": "Snare", "kind": "sampler", "sample_path": str(snare_wav), "mixer_track": 2},
            {"name": "Lead", "kind": "generator", "plugin": "Sytrus", "mixer_track": 3},
        ],
        patterns=[
            {"index": 1, "name": "Drums", "notes": notes_drums},
            {"index": 2, "name": "Lead", "notes": notes_mel},
        ],
        placements=[
            {"pattern": 1, "track": 1, "start_bar": 1.0, "length_bars": 2.0},
            {"pattern": 1, "track": 1, "start_bar": 3.0, "length_bars": 2.0},
            {"pattern": 1, "track": 1, "start_bar": 5.0, "length_bars": 2.0},
            {"pattern": 1, "track": 1, "start_bar": 7.0, "length_bars": 2.0},
            {"pattern": 2, "track": 2, "start_bar": 1.0, "length_bars": 2.0},
            {"pattern": 2, "track": 2, "start_bar": 3.0, "length_bars": 2.0},
            {"pattern": 2, "track": 2, "start_bar": 5.0, "length_bars": 2.0},
            {"pattern": 2, "track": 2, "start_bar": 7.0, "length_bars": 2.0},
        ],
        auto_graft_factory=False,
        overwrite=True,
        dry_run=False,
    )
    out_wav = tmp_path / "beat_preview.wav"
    res = flp_preview.render_flp_preview(beat_flp, output_path=out_wav, max_seconds=20.0)
    assert res["ok"] is True
    assert res["render_ms"] < 2000.0

    stereo, sr = _read_stereo(out_wav)
    clip_4bar = stereo[: min(stereo.shape[0], int(sr * 8.0))].mean(axis=1)
    onset_f1 = _onset_f1([i * 0.5 for i in range(16)], _detect_onsets_sec(clip_4bar, sr), tol_sec=0.045)
    assert onset_f1 >= 0.95

    est_chroma = _compute_chroma_12(clip_4bar, sr)
    ref_chroma = np.zeros(12, dtype=np.float64)
    for pc in (0, 3, 7, 10):
        ref_chroma[pc] = 1.0
    ref_chroma /= np.linalg.norm(ref_chroma)
    chroma_cos = float(np.dot(est_chroma, ref_chroma))
    assert chroma_cos >= 0.90

    # 2. Automation volume sweep (0.85 -> 0.0).
    auto_flp = tmp_path / "auto_sweep.flp"
    flp_builder.build_flp(
        auto_flp,
        tempo=120.0,
        title="Auto Sweep",
        channels=[
            {"name": "Tone", "kind": "generator", "plugin": "3x Osc", "mixer_track": 1},
            {
                "name": "Track 1 Vol",
                "kind": "automation_clip",
                "target": {"kind": "mixer_volume", "track": 1},
                "points": [
                    {"bar": 0.0, "value": 0.85, "tension": 0.0},
                    {"bar": 1.0, "value": 0.85, "tension": 0.0},
                    {"bar": 1.05, "value": 0.0, "tension": 0.0},
                    {"bar": 2.0, "value": 0.0, "tension": 0.0},
                ],
            },
        ],
        patterns=[{
            "index": 1,
            "name": "Hold",
            "notes": [{"channel": 0, "midi": 60, "time_bars": 0.0, "duration_bars": 2.0, "velocity": 0.9}],
        }],
        placements=[
            {"pattern": 1, "track": 1, "start_bar": 1.0, "length_bars": 2.0},
            {"channel": 1, "track": 2, "start_bar": 1.0, "length_bars": 2.0},
        ],
        auto_graft_factory=False,
        overwrite=True,
        dry_run=False,
    )
    auto_wav = tmp_path / "auto_preview.wav"
    ares = flp_preview.render_flp_preview(auto_flp, output_path=auto_wav, max_seconds=6.0)
    assert ares["ok"] is True
    amono = _read_stereo(auto_wav)[0].mean(axis=1)
    bar_len = int(sr * 2.0)
    first = amono[int(sr * 0.2) : min(amono.size, bar_len - int(sr * 0.2))]
    second = amono[min(amono.size, bar_len + int(sr * 0.3)) : min(amono.size, 2 * bar_len - int(sr * 0.2))]
    rms1 = math.sqrt(float(np.mean(first ** 2)) + 1e-12)
    rms2 = math.sqrt(float(np.mean(second ** 2)) + 1e-12)
    auto_delta_db = 20.0 * math.log10(rms1 / max(rms2, 1e-6))
    assert auto_delta_db >= 15.0

    # 3. Broken FLP catches (missing sample + empty pattern/no audio).
    broken_missing = tmp_path / "broken_missing.flp"
    flp_builder.build_flp(
        broken_missing,
        tempo=120.0,
        channels=[{"name": "Ghost", "kind": "sampler", "sample_path": str(tmp_path / "does_not_exist.wav"), "mixer_track": 1}],
        patterns=[{"index": 1, "name": "Hit", "notes": [{"channel": 0, "midi": 60, "time_bars": 0.0, "duration_bars": 0.5}]}],
        placements=[{"pattern": 1, "track": 1, "start_bar": 1.0, "length_bars": 1.0}],
        auto_graft_factory=False,
        overwrite=True,
        dry_run=False,
    )
    r_m = flp_preview.render_flp_preview(broken_missing, output_path=tmp_path / "b1.wav", max_seconds=4.0)
    assert r_m["audit"]["silent"] is True
    assert len(r_m["audit"]["missing_samples"]) == 1

    broken_empty = tmp_path / "broken_empty.flp"
    flp_builder.build_flp(
        broken_empty,
        tempo=120.0,
        channels=[{"name": "Idle", "kind": "generator", "plugin": "3x Osc", "mixer_track": 1}],
        patterns=[{"index": 1, "name": "Empty", "notes": []}],
        placements=[],
        auto_graft_factory=False,
        overwrite=True,
        dry_run=False,
    )
    r_e = flp_preview.render_flp_preview(broken_empty, output_path=tmp_path / "b2.wav", max_seconds=4.0)
    assert r_e["audit"]["silent"] is True
    assert "no_playlist_placements" in r_e["audit"]["warnings"]


# ---------------------------------------------------------------------------
# 10. Curve modes, formula sandbox, valid FL macros, channel automation, & validation
# ---------------------------------------------------------------------------

def test_curve_modes_and_formula_ast_safety():
    # Curve shapes behave monotonically / accurately at u=0, 0.5, 1.
    assert flp_preview._eval_curve_segment(0.5, 0, 0.0) == pytest.approx(0.5)
    assert flp_preview._eval_curve_segment(0.5, 0, 0.5) < 0.5   # positive tension bows down
    assert flp_preview._eval_curve_segment(0.5, 0, -0.5) > 0.5  # negative tension bows up
    assert flp_preview._eval_curve_segment(0.5, 2, 0.0) == 0.0  # hold
    assert flp_preview._eval_curve_segment(1.0, 2, 0.0) == 1.0
    assert flp_preview._eval_curve_segment(0.5, 9, 0.0) == pytest.approx(0.5)   # half_sine
    assert flp_preview._eval_curve_segment(0.5, 10, 0.0) == pytest.approx(0.5)  # smooth
    for mode_code in range(13):
        val = flp_preview._eval_curve_segment(0.37, mode_code, 0.25)
        assert 0.0 <= val <= 1.0

    # Safe AST formula compilation & rejection of unsafe code injection.
    f_inv = flp_preview._compile_fl_formula("1-Input")
    assert f_inv is not None and f_inv(0.25) == pytest.approx(0.75)
    f_lin = flp_preview._compile_fl_formula("Input*0.5+0.25")
    assert f_lin is not None and f_lin(0.5) == pytest.approx(0.5)
    f_ten = flp_preview._compile_fl_formula("Tension(Input, 50)")
    assert f_ten is not None and 0.0 < f_ten(0.5) < 0.5
    assert flp_preview._compile_fl_formula("Input") is None
    assert flp_preview._compile_fl_formula("__import__('os').system('echo pwned')") is None
    assert flp_preview._compile_fl_formula("[x for x in range(10)]") is None


def test_valid_fl_macro_sample_resolution(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    fl_root = tmp_path / "fl_root"
    user_root = tmp_path / "user_root"
    factory_wav = _write_wav(
        fl_root / "Data" / "Patches" / "Packs" / "fact_kick.wav",
        0.7 * np.sin(2.0 * math.pi * 110.0 * np.arange(4410, dtype=np.float32) / 22050.0),
    )
    user_wav = _write_wav(
        user_root / "FL Studio" / "Audio" / "user_tone.wav",
        0.7 * np.sin(2.0 * math.pi * 220.0 * np.arange(4410, dtype=np.float32) / 22050.0),
    )
    assert factory_wav.is_file() and user_wav.is_file()
    monkeypatch.setenv("FLMCP_FL_INSTALL_DIR", str(fl_root))
    monkeypatch.setenv("FLMCP_USER_DATA_DIR", str(user_root))

    flp_path = tmp_path / "macros.flp"
    flp_builder.build_flp(
        flp_path,
        tempo=120.0,
        channels=[
            {"name": "Factory", "kind": "sampler", "sample_path": r"%FLStudioFactoryData%\Data\Patches\Packs\fact_kick.wav", "mixer_track": 1},
            {"name": "User", "kind": "sampler", "sample_path": r"%FLStudioUserData%\FL Studio\Audio\user_tone.wav", "mixer_track": 2},
        ],
        patterns=[{
            "index": 1,
            "name": "MacroHits",
            "notes": [
                {"channel": 0, "midi": 60, "start_bar": 0.0, "length_bars": 0.25},
                {"channel": 1, "midi": 60, "start_bar": 0.5, "length_bars": 0.25},
            ],
        }],
        placements=[{"pattern": 1, "track": 1, "start_bar": 1.0, "length_bars": 1.0}],
        auto_graft_factory=False,
        overwrite=True,
        dry_run=False,
    )
    res = flp_preview.render_flp_preview(flp_path, output_path=tmp_path / "macros.wav", max_seconds=3.0)
    assert res["ok"] is True
    assert res["audit"]["silent"] is False
    assert res["audit"]["missing_samples"] == []
    assert res["audit"]["track_rms_dbfs"]["1"] > -50.0
    assert res["audit"]["track_rms_dbfs"]["2"] > -50.0


def test_channel_automation_and_automated_mixer_send(tmp_path: Path):
    sr = 22050
    flp_path = tmp_path / "chan_and_send_auto.flp"
    flp_builder.build_flp(
        flp_path,
        tempo=120.0,
        channels=[
            {"name": "Synth", "kind": "generator", "plugin": "3x Osc", "mixer_track": 1},
            {
                "name": "Chan Vol",
                "kind": "automation_clip",
                "target": {"kind": "channel_volume", "channel": 0},
                "points": [
                    {"bar": 0.0, "value": 0.8, "tension": 0.0},
                    {"bar": 1.0, "value": 0.8, "tension": 0.0},
                    {"bar": 1.02, "value": 0.0, "tension": 0.0},
                    {"bar": 2.0, "value": 0.0, "tension": 0.0},
                ],
            },
            {
                "name": "Send 1->4",
                "kind": "automation_clip",
                "target": {"kind": "mixer_send", "track": 1, "dst": 4},
                "points": [
                    {"bar": 0.0, "value": 0.8, "tension": 0.0},
                    {"bar": 2.0, "value": 0.8, "tension": 0.0},
                ],
            },
        ],
        patterns=[{
            "index": 1,
            "name": "Hold",
            "notes": [{"channel": 0, "midi": 60, "start_bar": 0.0, "length_bars": 2.0, "velocity": 0.9}],
        }],
        placements=[
            {"pattern": 1, "track": 1, "start_bar": 1.0, "length_bars": 2.0},
            {"channel": 1, "track": 2, "start_bar": 1.0, "length_bars": 2.0},
            {"channel": 2, "track": 3, "start_bar": 1.0, "length_bars": 2.0},
        ],
        mixer_routes=[
            {"src": 1, "dst": 0, "enabled": False},
            {"src": 1, "dst": 4, "sidechain": True},  # static 0.0 overridden by mixer_send automation!
        ],
        auto_graft_factory=False,
        overwrite=True,
        dry_run=False,
    )
    out = tmp_path / "chan_send.wav"
    res = flp_preview.render_flp_preview(flp_path, output_path=out, sample_rate=sr, max_seconds=5.0)
    assert res["ok"] is True
    assert res["audit"]["silent"] is False
    # Audio reached Bus 4 via automated send despite static sidechain=True!
    assert res["audit"]["track_rms_dbfs"]["4"] > -40.0
    data, _ = _read_stereo(out)
    rms1 = float(np.sqrt(np.mean(data[int(sr * 0.2) : int(sr * 1.8)] ** 2)))
    rms2 = float(np.sqrt(np.mean(data[int(sr * 2.2) : int(sr * 3.8)] ** 2)))
    assert rms1 > 0.15 and rms2 < 1e-4


def test_muted_notes_and_parameter_validation(tmp_path: Path):
    flp_path = tmp_path / "muted.flp"
    flp_builder.build_flp(
        flp_path,
        tempo=120.0,
        channels=[{"name": "Lead", "kind": "generator", "plugin": "3x Osc", "mixer_track": 1}],
        patterns=[{
            "index": 1,
            "name": "MutedOnly",
            "notes": [{"channel": 0, "midi": 60, "start_bar": 0.0, "length_bars": 0.5, "muted": True}],
        }],
        placements=[{"pattern": 1, "track": 1, "start_bar": 1.0, "length_bars": 1.0}],
        auto_graft_factory=False,
        overwrite=True,
        dry_run=False,
    )
    res = flp_preview.render_flp_preview(flp_path, output_path=tmp_path / "muted.wav", max_seconds=2.0)
    assert res["notes_rendered"] == 0
    assert res["audit"]["silent"] is True

    with pytest.raises(ValueError, match="sample_rate"):
        flp_preview.render_flp_preview(flp_path, sample_rate=1000)
    with pytest.raises(ValueError, match="sample_rate"):
        flp_preview.render_flp_preview(flp_path, sample_rate=True)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="max_seconds"):
        flp_preview.render_flp_preview(flp_path, max_seconds=0.0)
    with pytest.raises(ValueError, match="start_bar"):
        flp_preview.render_flp_preview(flp_path, start_bar=0.5)
    with pytest.raises(ValueError, match="end_bar"):
        flp_preview.render_flp_preview(flp_path, start_bar=3.0, end_bar=2.0)
    with pytest.raises(ValueError, match=r"\.wav"):
        flp_preview.render_flp_preview(flp_path, output_path=tmp_path / "bad.mp3")


# ---------------------------------------------------------------------------
# 11. Wave 1 Audit Regression Tests (DSP-C1..M18 & SEC-C4..L3)
# ---------------------------------------------------------------------------

def _pack_raw_flp(body: bytes, *, ch_count: int = 1, ppq: int = 96) -> bytes:
    return (
        b"FLhd"
        + struct.pack("<IHHH", 6, 0, ch_count, ppq)
        + b"FLdt"
        + struct.pack("<I", len(body))
        + body
    )


def _pack_ev224_note(
    *,
    tick: int = 0,
    flags: int = 0x4000,
    channel: int = 0,
    length: int = 96,
    midi: int = 60,
    vel: int = 100,
    pan: int = 64,
    fine: int = 120,
    release: int = 64,
    color: int = 0,
    modx: int = 128,
    mody: int = 128,
) -> bytes:
    return struct.pack(
        "<IHHIHHBBBBBBBB",
        tick, flags, channel, length, midi, 0, fine, 0, release, color, pan, vel, modx, mody,
    )


def _pack_ev233_clip(
    *,
    start: int = 0,
    item: int = 20481,
    length: int = 384,
    track: int = 1,
    max_tracks: int = 500,
    clip_flags: int = 0x0040,
    offset_pair: tuple[float, float] | tuple[int, int] | None = None,
    stride: int = 80,
) -> bytes:
    buf = bytearray(stride)
    reverse = max_tracks - track
    struct.pack_into("<IHHIH", buf, 0, start, 20480, item, length, reverse)
    struct.pack_into("<H", buf, 18, clip_flags)
    if offset_pair is not None:
        if item > 20480:
            struct.pack_into("<II", buf, 24, int(offset_pair[0]), int(offset_pair[1]))
        else:
            struct.pack_into("<ff", buf, 24, float(offset_pair[0]), float(offset_pair[1]))
    else:
        struct.pack_into("<II", buf, 24, 0xFFFFFFFF, 0xFFFFFFFF)
    return bytes(buf)


def _pack_ev238_track(track_idx: int, *, enabled: bool = True, size: int = 70) -> bytes:
    buf = bytearray(size)
    struct.pack_into("<I", buf, 0, track_idx)
    buf[12] = 1 if enabled else 0
    return bytes(buf)


def test_dsp_c1_eight_byte_and_five_byte_ev236_no_crash(tmp_path: Path):
    """[DSP-C1] 8-byte (FL 12/25/26) and 5-byte (FL 10.9) ev 236 records parse cleanly."""
    enc = flp_writer._encode_event
    body = b"".join([
        enc(199, b"25.1.0\0"),
        enc(156, 120000),
        enc(64, 0),
        enc(21, 2),
        enc(203, "Lead\0".encode("utf-16le")),
        enc(22, 1),
        enc(65, 1),
        enc(224, _pack_ev224_note(tick=0, channel=0, length=192, midi=60, vel=110)),
        enc(236, struct.pack("<II", 0, 0x0C)),      # 8-byte Master (enabled)
        enc(236, struct.pack("<II", 0, 0x4C)),      # 8-byte Insert 1 (enabled)
        enc(235, b"\x01"),
        enc(236, b"\x00\x00\x00\x00\x01"),          # 5-byte legacy track (flags absent -> unmuted)
    ])
    flp_path = tmp_path / "ev236_8byte.flp"
    flp_path.write_bytes(_pack_raw_flp(body))

    graph = flp_preview.inspect_flp_render_graph(flp_path)
    assert graph["ok"] is True
    assert len(graph["mixer_tracks"]) == 3
    assert graph["mixer_tracks"][0]["flags"] == 0x0C
    assert graph["mixer_tracks"][0]["muted"] is False
    assert graph["mixer_tracks"][1]["flags"] == 0x4C
    assert graph["mixer_tracks"][1]["muted"] is False
    assert graph["mixer_tracks"][2]["flags"] is None
    assert graph["mixer_tracks"][2]["muted"] is False

    res = flp_preview.render_flp_preview(flp_path, output_path=tmp_path / "ev236_8byte.wav", max_seconds=2.0)
    assert res["ok"] is True
    assert res["audit"]["silent"] is False


def test_dsp_c2_trimmed_audio_clip_offset_ms_vs_automation_beats(tmp_path: Path):
    """[DSP-C2] Audio Clip ev 233 offset +24 is in milliseconds; Automation Clip is in beats."""
    sr = 22050
    half = int(sr * 0.5)
    t_half = np.arange(half, dtype=np.float32) / sr
    # First 500 ms = 220 Hz, second 500 ms = 880 Hz.
    wave_2part = np.concatenate([
        0.75 * np.sin(2.0 * math.pi * 220.0 * t_half),
        0.75 * np.sin(2.0 * math.pi * 880.0 * t_half),
    ])
    sample_wav = _write_wav(tmp_path / "two_part.wav", wave_2part, sr=sr)

    enc = flp_writer._encode_event
    body = b"".join([
        enc(199, b"25.1.0\0"),
        enc(156, 120000),
        enc(64, 0),
        enc(21, 4),  # audio_clip
        enc(203, "VocalTrim\0".encode("utf-16le")),
        enc(196, (str(sample_wav) + "\0").encode("utf-16le")),
        enc(22, 1),
        enc(99, 0),
        # Trimmed audio clip starting at 500.0 ms into source sample!
        enc(233, _pack_ev233_clip(start=0, item=0, length=96, track=1, offset_pair=(500.0, 1000.0))),
    ])
    ac_flp = tmp_path / "trimmed_audio.flp"
    ac_flp.write_bytes(_pack_raw_flp(body))

    g = flp_preview.inspect_flp_render_graph(ac_flp)
    assert g["placements"][0]["clip_type"] == "audio_clip"
    assert g["placements"][0]["start_offset_raw"] == pytest.approx(500.0)
    assert g["placements"][0]["start_offset_sec"] == pytest.approx(0.5)
    assert g["placements"][0]["start_offset_beats"] == 0.0

    ac_out = tmp_path / "trimmed_audio.wav"
    res = flp_preview.render_flp_preview(ac_flp, output_path=ac_out, sample_rate=sr, max_seconds=1.5)
    assert res["ok"] is True
    assert res["audio_clips_rendered"] == 1
    assert res["audit"]["silent"] is False
    data, _ = _read_stereo(ac_out)
    freq = _dominant_freq_hz(data[: int(sr * 0.45)].mean(axis=1), sr, fmin=100.0, fmax=2000.0)
    assert 850.0 <= freq <= 910.0, f"expected ~880 Hz from 500 ms offset, got {freq:.1f} Hz"

    # Automation clip trimmed at +2.0 beats (beats 0..2 silent, beats 2..4 loud).
    auto_flp = tmp_path / "trimmed_auto.flp"
    flp_builder.build_flp(
        auto_flp,
        tempo=120.0,
        channels=[
            {"name": "Tone", "kind": "generator", "plugin": "3x Osc", "mixer_track": 1},
            {
                "name": "TrimAuto",
                "kind": "automation_clip",
                "target": {"kind": "mixer_volume", "track": 1},
                "points": [
                    {"bar": 0.0, "value": 0.0, "tension": 0.0},
                    {"bar": 0.48, "value": 0.0, "tension": 0.0},
                    {"bar": 0.50, "value": 0.9, "tension": 0.0},  # beat 2.0
                    {"bar": 1.0, "value": 0.9, "tension": 0.0},
                ],
            },
        ],
        patterns=[{"index": 1, "name": "P1", "notes": [{"channel": 0, "midi": 60, "start_bar": 0.0, "length_bars": 0.5}]}],
        placements=[
            {"pattern": 1, "track": 1, "start_bar": 1.0, "length_bars": 0.5},
            {"channel": 1, "track": 2, "start_bar": 1.0, "length_bars": 0.5},
        ],
        auto_graft_factory=False,
        overwrite=True,
        dry_run=False,
    )
    # Patch the automation clip's ev 233 offset +24 to (2.0, 4.0) beats.
    raw_bytes = bytearray(auto_flp.read_bytes())
    new_events = bytearray()
    for key, payload, raw_ev in flp_parser._iter_raw_events(memoryview(raw_bytes)[22:]):
        if key == 233 and len(payload) == 160:
            patched = bytearray(payload)
            # Second 80-byte clip is channel 1 (automation clip).
            struct.pack_into("<ff", patched, 80 + 24, 2.0, 4.0)
            new_events.extend(flp_writer._encode_event(233, bytes(patched)))
        else:
            new_events.extend(raw_ev)
    auto_flp.write_bytes(bytes(raw_bytes[:18]) + struct.pack("<I", len(new_events)) + bytes(new_events))

    g_auto = flp_preview.inspect_flp_render_graph(auto_flp)
    aclip = [c for c in g_auto["placements"] if c["clip_type"] == "automation_clip"][0]
    assert aclip["start_offset_raw"] == pytest.approx(2.0)
    assert aclip["start_offset_beats"] == pytest.approx(2.0)
    assert aclip["start_offset_sec"] == 0.0
    r_auto = flp_preview.render_flp_preview(auto_flp, output_path=tmp_path / "trimmed_auto.wav", sample_rate=sr, max_seconds=2.0)
    assert r_auto["ok"] is True
    assert r_auto["audit"]["silent"] is False


def test_dsp_h6_lowpass_sweep_dc_no_transient_spikes(monkeypatch: pytest.MonkeyPatch):
    """[DSP-H6] Unit DC swept across abrupt cutoff jumps & bypass transitions stays <= 1.001."""
    sr = 22050
    block_size = 128
    n_blocks = 24
    dc = np.ones((n_blocks * block_size, 2), dtype=np.float32)
    # Abruptly alternate low, mid, high, and bypass cutoffs every block.
    cutoffs = np.array(
        [80.0, 9900.0, 120.0, 10200.0, 60.0, 5000.0, 10200.0, 90.0] * 3,
        dtype=np.float64,
    )

    out_scipy = flp_preview._apply_lowpass_sweep(dc, cutoffs, sr, block_size)
    assert float(np.max(out_scipy)) <= 1.001, f"DF2T transient spike detected: max={float(np.max(out_scipy))}"
    assert float(np.min(out_scipy)) >= -1e-6

    # Also verify pure-numpy fallback stays click-free <= 1.001.
    monkeypatch.setitem(sys.modules, "scipy", None)
    out_np = flp_preview._apply_lowpass_sweep(dc, cutoffs, sr, block_size)
    assert float(np.max(out_np)) <= 1.001
    assert float(np.min(out_np)) >= -1e-6


def test_dsp_h7_ev236_without_ev235_routes_to_master(tmp_path: Path):
    """[DSP-H7] FLPs with ev 236 mixer blocks but no ev 235 arrays still route inserts to Master."""
    enc = flp_writer._encode_event
    common = b"".join([
        enc(199, b"25.1.0\0"),
        enc(156, 120000),
        enc(64, 0),
        enc(21, 2),
        enc(203, "Lead\0".encode("utf-16le")),
        enc(22, 1),
        enc(65, 1),
        enc(224, _pack_ev224_note(tick=0, channel=0, length=192, midi=64, vel=110)),
        enc(99, 0),
        enc(233, _pack_ev233_clip(start=0, item=20481, length=384, track=1)),
    ])
    # Case 1: ev 236 present for Master + Insert 1, NO ev 235 anywhere -> must render audio!
    no_ev235_body = common + b"".join([
        enc(236, struct.pack("<III", 0, 0x0C, 0)),
        enc(236, struct.pack("<III", 0, 0x4C, 0)),
    ])
    flp_no235 = tmp_path / "no_ev235.flp"
    flp_no235.write_bytes(_pack_raw_flp(no_ev235_body))
    res = flp_preview.render_flp_preview(flp_no235, output_path=tmp_path / "no_ev235.wav", max_seconds=2.0)
    assert res["ok"] is True
    assert res["audit"]["silent"] is False
    assert res["audit"]["track_rms_dbfs"]["1"] > -40.0
    assert res["audit"]["track_rms_dbfs"]["0"] > -40.0

    # Case 2: Insert 1 explicitly writes ev 235 = b"\x00" -> disconnected from Master!
    explicit_off_body = common + b"".join([
        enc(236, struct.pack("<III", 0, 0x0C, 0)),
        enc(236, struct.pack("<III", 0, 0x4C, 0)),
        enc(235, b"\x00"),
    ])
    flp_off = tmp_path / "explicit_off_ev235.flp"
    flp_off.write_bytes(_pack_raw_flp(explicit_off_body))
    res_off = flp_preview.render_flp_preview(flp_off, output_path=tmp_path / "off_ev235.wav", max_seconds=2.0)
    assert res_off["ok"] is True
    assert res_off["audit"]["silent"] is True


def test_dsp_h11_muted_clips_playlist_tracks_and_mixer_tracks(tmp_path: Path):
    """[DSP-H11] Honor muted ev 233 clips, disabled ev 238 playlist lanes, and muted ev 236 mixer tracks."""
    enc = flp_writer._encode_event
    base_header = b"".join([
        enc(199, b"25.1.0\0"),
        enc(156, 120000),
        enc(64, 0),
        enc(21, 2),
        enc(203, "Lead\0".encode("utf-16le")),
        enc(22, 1),
        enc(65, 1),
        enc(224, _pack_ev224_note(tick=0, channel=0, length=192, midi=60, vel=110)),
    ])

    # 1. Muted ev 233 clip (u16@+18 & 0x2000).
    muted_clip_flp = tmp_path / "muted_clip.flp"
    muted_clip_flp.write_bytes(_pack_raw_flp(
        base_header
        + enc(99, 0)
        + enc(233, _pack_ev233_clip(start=0, item=20481, length=384, track=1, clip_flags=0x2040))
    ))
    g_mc = flp_preview.inspect_flp_render_graph(muted_clip_flp)
    assert g_mc["placements"][0]["muted"] is True
    r_mc = flp_preview.render_flp_preview(muted_clip_flp, output_path=tmp_path / "mc.wav", max_seconds=2.0)
    assert r_mc["notes_rendered"] == 0
    assert r_mc["audit"]["silent"] is True

    # 2. Disabled ev 238 playlist track (offset +12 == 0).
    muted_lane_flp = tmp_path / "muted_lane.flp"
    muted_lane_flp.write_bytes(_pack_raw_flp(
        base_header
        + enc(99, 0)
        + enc(233, _pack_ev233_clip(start=0, item=20481, length=384, track=1, clip_flags=0x0040))
        + enc(238, _pack_ev238_track(1, enabled=False))
        + enc(238, _pack_ev238_track(2, enabled=True))
    ))
    g_ml = flp_preview.inspect_flp_render_graph(muted_lane_flp)
    assert 1 in g_ml["muted_playlist_tracks"]
    assert g_ml["placements"][0]["track_muted"] is True
    r_ml = flp_preview.render_flp_preview(muted_lane_flp, output_path=tmp_path / "ml.wav", max_seconds=2.0)
    assert r_ml["notes_rendered"] == 0
    assert r_ml["audit"]["silent"] is True

    # 3. Muted ev 236 mixer track (flags present and (flags & 0x08) == 0).
    muted_mixer_flp = tmp_path / "muted_mixer.flp"
    muted_mixer_flp.write_bytes(_pack_raw_flp(
        base_header
        + enc(99, 0)
        + enc(233, _pack_ev233_clip(start=0, item=20481, length=384, track=1, clip_flags=0x0040))
        + enc(236, struct.pack("<III", 0, 0x0C, 0))   # Master enabled (0x08 + 0x04 set)
        + enc(236, struct.pack("<III", 0, 0x44, 0))   # Insert 1 MUTED (bit 0x08 cleared!)
        + enc(235, b"\x01")
    ))
    g_mm = flp_preview.inspect_flp_render_graph(muted_mixer_flp)
    assert g_mm["mixer_tracks"][1]["muted"] is True
    r_mm = flp_preview.render_flp_preview(muted_mixer_flp, output_path=tmp_path / "mm.wav", max_seconds=2.0)
    assert r_mm["audit"]["track_rms_dbfs"]["1"] <= -85.0
    assert r_mm["audit"]["silent"] is True

    # 4. Active FX-bypassed ev 236 mixer track (flags=0x48: bit 0x08 set, bit 0x04 cleared) MUST stay audible!
    fx_bypassed_flp = tmp_path / "fx_bypassed_mixer.flp"
    fx_bypassed_flp.write_bytes(_pack_raw_flp(
        base_header
        + enc(99, 0)
        + enc(233, _pack_ev233_clip(start=0, item=20481, length=384, track=1, clip_flags=0x0040))
        + enc(236, struct.pack("<III", 0, 0x0C, 0))   # Master enabled
        + enc(236, struct.pack("<III", 0, 0x48, 0))   # Insert 1 ACTIVE with FX bypassed (0x08 set, 0x04 cleared)
        + enc(235, b"\x01")
    ))
    g_fx = flp_preview.inspect_flp_render_graph(fx_bypassed_flp)
    assert g_fx["mixer_tracks"][1]["muted"] is False
    r_fx = flp_preview.render_flp_preview(fx_bypassed_flp, output_path=tmp_path / "fx_bypass.wav", max_seconds=2.0)
    assert r_fx["audit"]["track_rms_dbfs"]["1"] > -50.0
    assert r_fx["audit"]["silent"] is False


def test_sec_c4_malicious_tiny_tempo_and_huge_note_duration_no_oom(tmp_path: Path):
    """[SEC-C4] 70-byte malicious FLP with tiny tempo & 0xFFFFFFFF note duration renders safely."""
    enc = flp_writer._encode_event
    # Tiny ~65-byte FLP: ppq=1, ev 156 = 1 (0.001 BPM), 1 note with length_ticks=0xFFFFFFFF.
    mal_body = b"".join([
        enc(156, 1),
        enc(64, 0),
        enc(21, 2),
        enc(65, 1),
        enc(224, _pack_ev224_note(tick=0, channel=0, length=0xFFFFFFFF, midi=60, vel=100)),
    ])
    mal_raw = _pack_raw_flp(mal_body, ch_count=1, ppq=1)
    assert len(mal_raw) <= 80
    mal_flp = tmp_path / "oom_bomb.flp"
    mal_flp.write_bytes(mal_raw)

    g = flp_preview.inspect_flp_render_graph(mal_flp)
    assert g["tempo"] == pytest.approx(10.0)  # clamped to [10.0, 999.0]

    res = flp_preview.render_flp_preview(mal_flp, output_path=tmp_path / "oom_bomb.wav", max_seconds=1.5)
    assert res["ok"] is True
    assert res["duration_sec"] <= 1.6
    assert res["audit"]["silent"] is False

    # Tempo extremes: 0 -> 130.0 default, 5000 -> 999.0 clamp.
    flp_zero = tmp_path / "zero_tempo.flp"
    flp_zero.write_bytes(_pack_raw_flp(enc(156, 0) + enc(64, 0)))
    assert flp_preview.inspect_flp_render_graph(flp_zero)["tempo"] == pytest.approx(130.0)
    flp_fast = tmp_path / "fast_tempo.flp"
    flp_fast.write_bytes(_pack_raw_flp(enc(156, 5_000_000) + enc(64, 0)))
    assert flp_preview.inspect_flp_render_graph(flp_fast)["tempo"] == pytest.approx(999.0)

    # Hard max_voice_samples ceiling directly inside voice synths.
    gv = flp_preview._synth_generator_voice(
        "lead", 60.0, 1e9, 0.8, 128, 64, 22050, 0.0, [], 1, "Lead", max_voice_samples=4096
    )
    assert gv.shape[0] <= 4096
    samp = np.ones((22050, 2), dtype=np.float32) * 0.5
    sv = flp_preview._render_sampler_voice(
        samp, 0.0, 1e9, 960000, 0.8, 64, 22050, 0.0, [], max_voice_samples=4096
    )
    assert sv.shape[0] <= 4096


def test_sec_h4_sample_size_sr_frame_cap_and_cache_budget(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    """[SEC-H4] Enforce MAX_SAMPLE_FILE_BYTES, orig_sr bounds, frame caps, and sample cache cap."""
    # 1. File size cap.
    big_wav = _write_wav(tmp_path / "big.wav", np.zeros((2000, 2), dtype=np.float32), sr=22050)
    monkeypatch.setattr(flp_preview, "MAX_SAMPLE_FILE_BYTES", 512)
    with pytest.raises(ValueError, match="limit"):
        flp_preview._load_stereo_sample(big_wav, 22050)
    monkeypatch.setattr(flp_preview, "MAX_SAMPLE_FILE_BYTES", 64 * 1024 * 1024)

    # 2. Invalid low / high orig_sr rejected before resampling OOM.
    low_sr_wav = tmp_path / "low_sr.wav"
    with wave.open(str(low_sr_wav), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(1)
        wf.writeframes(b"\x00\x10" * 100)
    with pytest.raises(ValueError, match="sample rate"):
        flp_preview._load_stereo_sample(low_sr_wav, 22050)

    high_sr_wav = tmp_path / "high_sr.wav"
    with wave.open(str(high_sr_wav), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(500000)
        wf.writeframes(b"\x00\x10" * 100)
    with pytest.raises(ValueError, match="sample rate"):
        flp_preview._load_stereo_sample(high_sr_wav, 22050)

    # 3. Ogg-in-WAV decompression bomb capped to max_sample_sec frames.
    long_ogg_wav = _make_ogg_in_wav(tmp_path / "long_ogg.wav", freq_hz=440.0, duration=8.0, sr=22050)
    arr, orig_sr = flp_preview._load_stereo_sample(long_ogg_wav, 22050, max_sample_sec=1.5)
    assert orig_sr == 22050
    assert arr.shape[0] <= int(22050 * 1.6)

    # 4. Decoded sample cache memory cap across a render.
    sr = 22050
    t = np.arange(sr, dtype=np.float32) / sr  # 1s stereo float32 = ~176 KiB
    w1 = _write_wav(tmp_path / "c1.wav", 0.5 * np.sin(2.0 * math.pi * 220.0 * t), sr=sr)
    w2 = _write_wav(tmp_path / "c2.wav", 0.5 * np.sin(2.0 * math.pi * 440.0 * t), sr=sr)
    cache_flp = tmp_path / "cache_cap.flp"
    flp_builder.build_flp(
        cache_flp,
        tempo=120.0,
        channels=[
            {"name": "S1", "kind": "sampler", "sample_path": str(w1), "mixer_track": 1},
            {"name": "S2", "kind": "sampler", "sample_path": str(w2), "mixer_track": 2},
        ],
        patterns=[{
            "index": 1,
            "name": "Hits",
            "notes": [
                {"channel": 0, "midi": 60, "start_bar": 0.0, "length_bars": 0.25},
                {"channel": 1, "midi": 60, "start_bar": 0.25, "length_bars": 0.25},
            ],
        }],
        placements=[{"pattern": 1, "track": 1, "start_bar": 1.0, "length_bars": 1.0}],
        auto_graft_factory=False,
        overwrite=True,
        dry_run=False,
    )
    monkeypatch.setattr(flp_preview, "_MAX_SAMPLE_CACHE_BYTES", 200 * 1024)  # fits 1st (~176 KiB), skips 2nd
    res = flp_preview.render_flp_preview(cache_flp, output_path=tmp_path / "cache_cap.wav", sample_rate=sr, max_seconds=2.0)
    assert res["ok"] is True
    assert any("sample cache limit" in w.lower() for w in res["warnings"])


def test_sec_h5_ev224_precheck_expansion_caps_and_mixer_buffer_cap(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    """[SEC-H5] Pre-check ev 224 budget, cap expanded notes/clips, and bound mixer buffer RAM."""
    enc = flp_writer._encode_event

    # 1. ev 224 pre-check must fire BEFORE decode_full_notes allocates anything!
    monkeypatch.setattr(flp_parser, "_MAX_RECORDS", 10)
    called = False

    def _boom_decode(raw: bytes | memoryview) -> list[dict[str, Any]]:
        nonlocal called
        called = True
        return []

    monkeypatch.setattr(flp_writer, "decode_full_notes", _boom_decode)
    bomb_flp = tmp_path / "ev224_bomb.flp"
    bomb_flp.write_bytes(_pack_raw_flp(
        enc(64, 0) + enc(65, 1) + enc(224, _pack_ev224_note() * 20)
    ))
    with pytest.raises(ValueError, match="Pattern notes exceed inspection limit"):
        flp_preview.inspect_flp_render_graph(bomb_flp)
    assert called is False
    monkeypatch.undo()

    # 2. Expanded notes & audio clips caps + out-of-window pattern clip pre-skip.
    sample_wav = _write_wav(tmp_path / "tiny.wav", np.ones((2048, 2), dtype=np.float32) * 0.3, sr=22050)
    cap_flp = tmp_path / "exp_cap.flp"
    flp_builder.build_flp(
        cap_flp,
        tempo=120.0,
        channels=[
            {"name": "Lead", "kind": "generator", "plugin": "3x Osc", "mixer_track": 1},
            {"name": "Clip", "kind": "audio_clip", "sample_path": str(sample_wav), "mixer_track": 2},
        ],
        patterns=[{
            "index": 1,
            "name": "Dense",
            "notes": [
                {"channel": 0, "midi": 60, "start_bar": i * 0.02, "length_bars": 0.02}
                for i in range(40)
            ],
        }],
        placements=[
            {"pattern": 1, "track": 1, "start_bar": 1.0, "length_bars": 1.0},
            {"pattern": 1, "track": 1, "start_bar": 1.0, "length_bars": 1.0},
            # Far outside 2-second render window (bar 100) -> pre-skipped!
            {"pattern": 1, "track": 1, "start_bar": 100.0, "length_bars": 1.0},
            *[
                {"channel": 1, "track": 2, "start_bar": 1.0 + i * 0.05, "length_bars": 0.05}
                for i in range(10)
            ],
        ],
        auto_graft_factory=False,
        overwrite=True,
        dry_run=False,
    )
    monkeypatch.setattr(flp_preview, "_MAX_EXPANDED_NOTES", 15)
    monkeypatch.setattr(flp_preview, "_MAX_EXPANDED_AUDIO_CLIPS", 4)
    res_cap = flp_preview.render_flp_preview(cap_flp, output_path=tmp_path / "exp_cap.wav", max_seconds=2.0)
    assert res_cap["ok"] is True
    assert res_cap["notes_rendered"] <= 15
    assert res_cap["audio_clips_rendered"] <= 4
    assert any("note limit" in w.lower() for w in res_cap["warnings"])
    assert any("audio clip limit" in w.lower() for w in res_cap["warnings"])
    monkeypatch.undo()

    # 3. Mixer buffer memory cap: single track exceeding limit raises ValueError cleanly.
    monkeypatch.setattr(flp_preview, "_MAX_MIXER_BUFFER_BYTES", 1024)
    with pytest.raises(ValueError, match="mixer buffer memory limit"):
        flp_preview.render_flp_preview(cap_flp, output_path=tmp_path / "mb_err.wav", max_seconds=1.0)

    # Multi-track cap exceeding budget warns cleanly instead of OOMing.
    multi_flp = tmp_path / "multi_mix.flp"
    flp_builder.build_flp(
        multi_flp,
        tempo=120.0,
        channels=[
            {"name": f"Ch{i}", "kind": "generator", "plugin": "3x Osc", "mixer_track": i + 1}
            for i in range(4)
        ],
        patterns=[{
            "index": 1,
            "name": "All",
            "notes": [{"channel": i, "midi": 60 + i, "start_bar": 0.0, "length_bars": 0.25} for i in range(4)],
        }],
        placements=[{"pattern": 1, "track": 1, "start_bar": 1.0, "length_bars": 0.5}],
        auto_graft_factory=False,
        overwrite=True,
        dry_run=False,
    )
    # 1.25s @ 22050 Hz -> ~220 KiB per buffer; cap at 500 KiB fits Master + 1 insert, folds others.
    monkeypatch.setattr(flp_preview, "_MAX_MIXER_BUFFER_BYTES", 500 * 1024)
    res_mb = flp_preview.render_flp_preview(multi_flp, output_path=tmp_path / "mb_warn.wav", max_seconds=1.25)
    assert res_mb["ok"] is True
    assert res_mb["audit"]["silent"] is False
    assert any("mixer buffer memory limit" in w.lower() for w in res_mb["warnings"])


def test_sec_h6_sample_trusted_roots_oracle_and_extension_enforcement(tmp_path: Path):
    """[SEC-H6] Confine absolute sample paths to trusted roots & audio extensions; prevent existence oracle."""
    proj_dir = tmp_path / "project"
    outside_dir = tmp_path / "outside_untrusted"
    proj_dir.mkdir()
    outside_dir.mkdir()

    sr = 22050
    tone = 0.6 * np.sin(2.0 * math.pi * 440.0 * np.arange(4410, dtype=np.float32) / sr)
    outside_existing = _write_wav(outside_dir / "secret_exists.wav", tone, sr=sr)
    outside_missing = outside_dir / "secret_missing.wav"
    non_audio = proj_dir / "credentials.txt"
    non_audio.write_text("top-secret", encoding="utf-8")
    portable_wav = _write_wav(proj_dir / "portable_kick.wav", tone, sr=sr)
    sub_wav = _write_wav(proj_dir / "samples" / "sub_kick.wav", tone, sr=sr)
    assert outside_existing.is_file() and portable_wav.is_file() and sub_wav.is_file()

    def _build_and_render(name: str, sample_path: str) -> dict[str, Any]:
        flp = proj_dir / f"{name}.flp"
        flp_builder.build_flp(
            flp,
            tempo=120.0,
            channels=[{"name": "S", "kind": "sampler", "sample_path": sample_path, "mixer_track": 1}],
            patterns=[{"index": 1, "name": "P", "notes": [{"channel": 0, "midi": 60, "start_bar": 0.0, "length_bars": 0.25}]}],
            placements=[{"pattern": 1, "track": 1, "start_bar": 1.0, "length_bars": 0.5}],
            auto_graft_factory=False,
            overwrite=True,
            dry_run=False,
        )
        return flp_preview.render_flp_preview(flp, output_path=proj_dir / f"{name}.wav", sample_rate=sr, max_seconds=1.5)

    # 1. Existing vs missing file outside trusted roots produce identical blocked behavior (no oracle!).
    r_exists = _build_and_render("oracle_exists", str(outside_existing))
    r_missing = _build_and_render("oracle_missing", str(outside_missing))
    assert r_exists["audit"]["silent"] is True
    assert r_missing["audit"]["silent"] is True
    assert len(r_exists["audit"]["missing_samples"]) == 1
    assert len(r_missing["audit"]["missing_samples"]) == 1
    assert any("outside trusted audio roots" in w.lower() for w in r_exists["warnings"])
    assert any("outside trusted audio roots" in w.lower() for w in r_missing["warnings"])

    # 2. Non-audio file inside project_dir is still blocked by extension allowlist.
    r_txt = _build_and_render("non_audio", str(non_audio))
    assert r_txt["audit"]["silent"] is True
    assert any("non-audio extension" in w.lower() for w in r_txt["warnings"])

    # 3. Portable basename lookup (project_dir / basename) & subdirectory inside project_dir work.
    r_port = _build_and_render("portable", r"Z:\OtherStudio\Drums\portable_kick.wav")
    assert r_port["audit"]["silent"] is False
    assert r_port["audit"]["missing_samples"] == []

    r_sub = _build_and_render("subdir", str(sub_wav))
    assert r_sub["audit"]["silent"] is False
    assert r_sub["audit"]["missing_samples"] == []


def test_sec_m2_formula_ast_depth_nodes_length_and_log_truncation(caplog: pytest.LogCaptureFixture):
    """[SEC-M2] Guard ev 230 formulas against length/depth/node DoS & truncate logged formulas."""
    with caplog.at_level(logging.WARNING, logger="fl_studio_mcp.flp_preview"):
        # Over-length formula (> 512 chars).
        long_formula = "Input+" + "+".join(["0"] * 300)
        assert len(long_formula) > 512
        assert flp_preview._compile_fl_formula(long_formula) is None

        # Deeply nested formula (> 16 AST depth / RecursionError bomb).
        deep_sin = "sin(" * 25 + "Input" + ")" * 25
        assert flp_preview._compile_fl_formula(deep_sin) is None
        deep_parens = "(" * 500 + "Input" + ")" * 500
        assert flp_preview._compile_fl_formula(deep_parens) is None
        deep_unary = "-" * 25 + "Input"
        assert flp_preview._compile_fl_formula(deep_unary) is None

        # Too many AST nodes (> 64 nodes) while staying <= 512 chars.
        many_nodes = "+".join(["0"] * 40) + "+Input"
        assert len(many_nodes) <= 512
        assert flp_preview._compile_fl_formula(many_nodes) is None

    # Every logged formula message must be truncated (no 500-char formula dumped verbatim).
    for rec in caplog.records:
        assert len(rec.getMessage()) < 260


def test_sec_m3_out_of_range_midi_note_clamped_no_overflow(tmp_path: Path):
    """[SEC-M3] Out-of-range ev 224 MIDI note (u16 > 12350) clamps cleanly with zero OverflowError."""
    enc = flp_writer._encode_event
    flp_path = tmp_path / "huge_midi.flp"
    flp_path.write_bytes(_pack_raw_flp(b"".join([
        enc(199, b"25.1.0\0"),
        enc(156, 120000),
        enc(64, 0),
        enc(21, 2),
        enc(203, "Lead\0".encode("utf-16le")),
        enc(65, 1),
        enc(224, _pack_ev224_note(tick=0, channel=0, length=96, midi=65000, vel=100)),
        enc(99, 0),
        enc(233, _pack_ev233_clip(start=0, item=20481, length=192, track=1)),
    ])))
    res = flp_preview.render_flp_preview(flp_path, output_path=tmp_path / "huge_midi.wav", max_seconds=1.5)
    assert res["ok"] is True
    assert res["notes_rendered"] == 1

    # Direct voice synth calls with extreme MIDI values also stay finite with no OverflowError.
    g = flp_preview._synth_generator_voice("lead", 65000.0, 0.2, 0.8, 128, 64, 22050, 0.0, [], 1, "Lead")
    assert np.all(np.isfinite(g))
    d = flp_preview._synth_gm_drum_voice(65000, "perc", 22050, 0.8, 1)
    assert np.all(np.isfinite(d))
    s = flp_preview._render_sampler_voice(np.ones((1000, 2), dtype=np.float32) * 0.5, 65000.0, 0.2, 96, 0.8, 64, 22050, 0.0, [])
    assert np.all(np.isfinite(s))


def test_dsp_m16_flush_subnormals_after_iir_and_before_dot():
    """[DSP-M16] IIR lowpass sweep & stereo correlation flush subnormal magnitudes (< 1e-30)."""
    sr = 22050
    imp = np.zeros((4096, 2), dtype=np.float32)
    imp[0] = 1e-25  # decays rapidly below 1e-30 under low-cutoff IIR
    cutoffs = np.full(32, 40.0, dtype=np.float64)
    out = flp_preview._apply_lowpass_sweep(imp, cutoffs, sr, 128)
    nonzero = out[out != 0.0]
    assert np.all(np.abs(nonzero) >= 1e-30)

    subnormal_arr = np.full((64, 2), 1e-315, dtype=np.float64)
    assert flp_preview._stereo_correlation(subnormal_arr) is None


def test_dsp_m18_sec_l3_upfront_vst_guard_tempdir_guard_and_stem_slug_truncation(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
):
    """[DSP-M18 & SEC-L3] Validate vst_plugins upfront, guard temp_dir before mkdir, truncate stem slug[:64]."""
    long_name = "VeryLongTrackName_" + ("X" * 180)
    flp_path = tmp_path / "stem_and_vst.flp"
    flp_builder.build_flp(
        flp_path,
        tempo=120.0,
        channels=[{"name": "Lead", "kind": "generator", "plugin": "3x Osc", "mixer_track": 1}],
        patterns=[{"index": 1, "name": "P1", "notes": [{"channel": 0, "midi": 60, "start_bar": 0.0, "length_bars": 0.5}]}],
        placements=[{"pattern": 1, "track": 1, "start_bar": 1.0, "length_bars": 1.0}],
        auto_graft_factory=False,
        overwrite=True,
        dry_run=False,
    )

    # 1. Invalid vst_plugins fails UP FRONT before creating output WAV or writing any stems!
    out_wav = tmp_path / "should_not_exist.wav"
    stems_dir = tmp_path / "should_not_exist_stems"
    with pytest.raises(ValueError, match="VST plugin"):
        flp_preview.render_flp_preview(
            flp_path,
            output_path=out_wav,
            include_track_stems=True,
            vst_plugins=[str(tmp_path / "missing_plugin.vst3")],
        )
    assert not out_wav.exists()
    assert not stems_dir.exists()

    with pytest.raises(ValueError, match="Refusing read access"):
        flp_preview.render_flp_preview(
            flp_path,
            output_path=out_wav,
            include_track_stems=True,
            vst_plugins=[str(Path.home() / ".ssh" / "evil.vst3")],
        )
    assert not stems_dir.exists()

    # 2. guard_path runs BEFORE temp_dir.mkdir when output_path=None and FLMCP_ALLOWED_DIRS blocks temp dir.
    allowed_dir = tmp_path / "allowed_only"
    allowed_dir.mkdir()
    allowed_flp = allowed_dir / "ok.flp"
    allowed_flp.write_bytes(flp_path.read_bytes())
    blocked_tmp = tmp_path / "blocked_temp_root"
    monkeypatch.setattr(tempfile, "gettempdir", lambda: str(blocked_tmp))
    monkeypatch.setenv(path_guard.ALLOWED_DIRS_ENV, str(allowed_dir))
    with pytest.raises(ValueError, match="outside FLMCP_ALLOWED_DIRS"):
        flp_preview.render_flp_preview(allowed_flp, output_path=None)
    assert not (blocked_tmp / "flmcp_preview").exists()
    monkeypatch.undo()

    # 3. Stem filename slug truncated to <= 64 chars.
    enc = flp_writer._encode_event
    long_track_flp = tmp_path / "long_track.flp"
    long_track_flp.write_bytes(_pack_raw_flp(b"".join([
        enc(199, b"25.1.0\0"),
        enc(156, 120000),
        enc(64, 0),
        enc(21, 2),
        enc(203, "Lead\0".encode("utf-16le")),
        enc(22, 1),
        enc(65, 1),
        enc(224, _pack_ev224_note(tick=0, channel=0, length=192, midi=60, vel=110)),
        enc(99, 0),
        enc(233, _pack_ev233_clip(start=0, item=20481, length=384, track=1)),
        enc(204, "Master\0".encode("utf-16le")),
        enc(236, struct.pack("<III", 0, 0x0C, 0)),
        enc(204, (long_name + "\0").encode("utf-16le")),
        enc(236, struct.pack("<III", 0, 0x4C, 0)),
        enc(235, b"\x01"),
    ])))
    res_stem = flp_preview.render_flp_preview(
        long_track_flp,
        output_path=tmp_path / "long_stem.wav",
        include_track_stems=True,
        max_seconds=1.5,
    )
    assert res_stem["ok"] is True
    assert "1" in res_stem["stems"]
    stem_p = Path(res_stem["stems"]["1"]["path"])
    assert stem_p.is_file()
    assert len(stem_p.stem) <= len("track_01_") + 64

