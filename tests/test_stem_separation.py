"""Unit and integration tests for 4-stem separation and one-shot remix-to-FLP compilation."""

from __future__ import annotations

import importlib.util
import math
from pathlib import Path

import pytest
from anyio import run
from mcp.client import Client

from fl_studio_mcp import flp_parser, stem_separation
from fl_studio_mcp.server import build_app

HAS_AUDIO_DSP = all(importlib.util.find_spec(p) is not None for p in ("numpy", "scipy", "soundfile"))


def _write_synthetic_mix(path: Path, *, sr: int = 22050, seconds: float = 2.0) -> Path:
    """Synthesize a stereo mix with distinct sub-bass (80 Hz), center vocal (880 Hz), wide pad (330/440 Hz), and transient clicks."""
    import numpy as np
    import soundfile as sf

    n = int(sr * seconds)
    t = np.arange(n, dtype=np.float32) / sr

    # Sub bass (80 Hz mono)
    bass = 0.35 * np.sin(2.0 * math.pi * 80.0 * t)
    # Center vocal-band tone (880 Hz mono)
    vocal = 0.28 * np.sin(2.0 * math.pi * 880.0 * t)
    # Stereo-wide pad (phase-inverted across L/R so it lives in Side)
    pad = 0.22 * np.sin(2.0 * math.pi * 330.0 * t)
    # Sharp percussive impulse bursts every 0.25 s
    drums = np.zeros(n, dtype=np.float32)
    rng = np.random.default_rng(7)
    for beat_i in range(int(seconds * 4)):
        idx = int(beat_i * 0.25 * sr)
        burst_len = min(int(0.015 * sr), n - idx)
        if burst_len > 0:
            env = np.exp(-np.linspace(0.0, 6.0, burst_len)).astype(np.float32)
            drums[idx : idx + burst_len] += 0.65 * env * rng.standard_normal(burst_len).astype(np.float32)

    left = bass + vocal + pad + drums
    right = bass + vocal - pad + drums
    stereo = np.clip(np.stack([left, right], axis=1), -0.95, 0.95).astype(np.float32)
    sf.write(str(path), stereo, sr, subtype="PCM_24")
    return path


def test_detect_stem_capabilities_shape():
    caps = stem_separation.detect_stem_capabilities()
    assert caps["recommended_backend"] in {"demucs", "dsp", "unavailable"}
    assert isinstance(caps["dsp_available"], bool)
    assert isinstance(caps["demucs_available"], bool)
    assert caps["torch_device"] in {"mps", "cuda", "cpu", "none"}


def test_separate_stems_rejects_missing_and_bad_backend(tmp_path):
    missing = stem_separation.separate_stems(tmp_path / "absent.wav")
    assert missing["ok"] is False and "not found" in missing["error"].lower()

    dummy = tmp_path / "dummy.wav"
    dummy.write_bytes(b"RIFF")
    with pytest.raises(ValueError, match="backend"):
        stem_separation.separate_stems(dummy, backend="bogus")


@pytest.mark.skipif(not HAS_AUDIO_DSP, reason="requires [audio] deps (numpy, scipy, soundfile)")
def test_dsp_stem_separation_isolates_bands_and_transients(tmp_path):
    import numpy as np
    import soundfile as sf

    mix_wav = _write_synthetic_mix(tmp_path / "mix.wav")
    out_dir = tmp_path / "stems"
    res = stem_separation.separate_stems(mix_wav, output_dir=out_dir, backend="dsp")
    assert res["ok"] is True
    assert res["backend"] == "dsp"
    assert res["sample_rate"] == 22050
    assert set(res["stems"].keys()) == {"vocals", "drums", "bass", "other"}

    loaded = {}
    for name in stem_separation.STEM_NAMES:
        wav_path = Path(res["stems"][name]["path"])
        assert wav_path.is_file()
        arr, sr = sf.read(str(wav_path), dtype="float32", always_2d=True)
        assert sr == 22050 and arr.shape[1] == 2
        assert res["stems"][name]["rms_dbfs"] > -50.0, f"{name} unexpectedly silent"
        loaded[name] = arr

    # Spectral sanity: bass stem should dominate low-frequency energy (< 200 Hz) over vocals stem.
    def band_energy(arr, lo, hi, sr=22050):
        mono = arr.mean(axis=1)
        spec = np.abs(np.fft.rfft(mono)) ** 2
        freqs = np.fft.rfftfreq(len(mono), 1.0 / sr)
        return float(spec[(freqs >= lo) & (freqs <= hi)].sum())

    assert band_energy(loaded["bass"], 40, 180) > band_energy(loaded["vocals"], 40, 180) * 10.0
    assert band_energy(loaded["vocals"], 750, 1000) > band_energy(loaded["bass"], 750, 1000) * 10.0
    # Stereo side energy (L - R) should live mostly in `other` rather than mono `vocals`.
    side_other = float(np.mean((loaded["other"][:, 0] - loaded["other"][:, 1]) ** 2))
    side_vocals = float(np.mean((loaded["vocals"][:, 0] - loaded["vocals"][:, 1]) ** 2))
    assert side_other > side_vocals * 50.0 + 1e-6


@pytest.mark.skipif(not HAS_AUDIO_DSP, reason="requires [audio] deps (numpy, scipy, soundfile)")
def test_remix_audio_to_flp_dry_run_and_write_roundtrip(tmp_path):
    mix_wav = _write_synthetic_mix(tmp_path / "song.wav")
    out_flp = tmp_path / "song_trap_remix.flp"
    stems_dir = tmp_path / "song_stems"

    # Dry run must validate end-to-end without leaving output_flp or stems_dir on disk.
    preview = stem_separation.remix_audio_to_flp(
        mix_wav,
        out_flp,
        stems_dir=stems_dir,
        style="trap",
        target_bpm=142.0,
        backend="dsp",
        bars=8,
        dry_run=True,
    )
    assert preview["ok"] is True
    assert preview["dry_run"] is True
    assert preview["musical_analysis"]["project_bpm"] == 142.0
    assert not out_flp.exists()
    assert not stems_dir.exists()

    # Apply writes all 4 stems and a round-trip valid .flp referencing them + 808 + drums.
    applied = stem_separation.remix_audio_to_flp(
        mix_wav,
        out_flp,
        stems_dir=stems_dir,
        style="trap",
        target_bpm=142.0,
        backend="dsp",
        bars=8,
        dry_run=False,
    )
    assert applied["ok"] is True
    assert applied["dry_run"] is False
    assert out_flp.is_file()
    for sname in stem_separation.STEM_NAMES:
        assert (stems_dir / f"{sname}.wav").is_file()

    parsed = flp_parser.inspect_flp(out_flp)
    assert parsed["tempo"] == 142.0
    assert len(parsed["channels"]) == 6  # 4 stems + Remix 808 + Remix Drums
    assert len(parsed["patterns"]) == 2
    arr = parsed["arrangements"][0]
    channel_clips = [c for c in arr["clips"] if c.get("kind") == "channel"]
    pattern_clips = [c for c in arr["clips"] if c.get("kind") == "pattern"]
    assert len(channel_clips) == 4  # All 4 stems placed directly on Playlist lanes 1..4!
    assert len(pattern_clips) >= 2
    assert len(arr["markers"]) == 2

    # Overwrite=False must fail fast BEFORE running separation or touching a fresh stems dir.
    fresh_stems = tmp_path / "must_not_exist_stems"
    with pytest.raises(ValueError, match="already exists"):
        stem_separation.remix_audio_to_flp(
            mix_wav, out_flp, stems_dir=fresh_stems, backend="dsp", overwrite=False, dry_run=False,
        )
    assert not fresh_stems.exists()


@pytest.mark.skipif(not HAS_AUDIO_DSP, reason="requires [audio] deps (numpy, scipy, soundfile)")
def test_dsp_stem_separation_handles_short_clips(tmp_path):
    import numpy as np
    import soundfile as sf

    for n_frames in (64, 1500):
        short_wav = tmp_path / f"short_{n_frames}.wav"
        arr = (0.2 * np.sin(np.linspace(0, 12.0, n_frames))).astype(np.float32)
        sf.write(str(short_wav), np.stack([arr, arr], axis=1), 22050, subtype="PCM_24")
        res = stem_separation.separate_stems(short_wav, output_dir=tmp_path / f"out_{n_frames}", backend="dsp")
        assert res["ok"] is True
        assert set(res["stems"].keys()) == set(stem_separation.STEM_NAMES)
        for info in res["stems"].values():
            data, _ = sf.read(info["path"], always_2d=True)
            assert data.shape == (n_frames, 2)


@pytest.mark.skipif(not HAS_AUDIO_DSP, reason="requires [audio] deps (numpy, scipy, soundfile)")
def test_compact_fl_audio_router_dispatches_stem_tools(tmp_path, monkeypatch):
    monkeypatch.delenv("FLMCP_TOOLSETS", raising=False)
    monkeypatch.delenv("FLMCP_DISABLE_TOOLS", raising=False)
    mix_wav = _write_synthetic_mix(tmp_path / "compact_mix.wav", seconds=1.0)
    out_dir = tmp_path / "compact_stems"
    out_flp = tmp_path / "compact_remix.flp"

    async def exercise():
        async with Client(build_app()) as client:
            sep_res = await client.call_tool("fl_audio", {
                "action": "separate_stems",
                "args": {"path": str(mix_wav), "output_dir": str(out_dir), "backend": "dsp"},
            })
            assert not sep_res.is_error
            assert sep_res.structured_content["ok"] is True
            assert set(sep_res.structured_content["stems"]) == set(stem_separation.STEM_NAMES)

            remix_res = await client.call_tool("fl_audio", {
                "action": "remix_to_flp",
                "args": {
                    "audio_path": str(mix_wav),
                    "output_flp": str(out_flp),
                    "style": "dnb",
                    "backend": "dsp",
                    "dry_run": True,
                },
            })
            assert not remix_res.is_error
            assert remix_res.structured_content["ok"] is True
            assert remix_res.structured_content["dry_run"] is True
            assert not out_flp.exists()

    run(exercise)
