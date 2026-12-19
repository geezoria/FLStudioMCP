"""Comprehensive unit, DSP, security, and KPI tests for ``fl_studio_mcp.flp_preview``."""

from __future__ import annotations

import io
import math
import os
import struct
import subprocess
import sys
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

