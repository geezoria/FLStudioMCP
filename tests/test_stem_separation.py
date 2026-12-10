"""Unit and integration tests for 4-stem separation and one-shot remix-to-FLP compilation."""

from __future__ import annotations

import importlib.util
import math
import tempfile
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


def _preview_dirs() -> set[str]:
    return {p.name for p in Path(tempfile.gettempdir()).glob(f"{stem_separation.PREVIEW_PREFIX}*")}


@pytest.mark.skipif(not HAS_AUDIO_DSP, reason="requires [audio] deps (numpy, scipy, soundfile)")
def test_remix_audio_to_flp_dry_run_and_write_roundtrip(tmp_path):
    mix_wav = _write_synthetic_mix(tmp_path / "song.wav")
    out_flp = tmp_path / "song_trap_remix.flp"
    stems_dir = tmp_path / "song_stems"
    before = _preview_dirs()

    # Dry run must validate end-to-end without leaving output_flp, stems_dir or a temp folder behind.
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
    assert _preview_dirs() - before == set()
    assert set(preview["synthesized_oneshots"]) == {"808", "kick", "snare", "hihat"}
    assert all(info["written"] is False for info in preview["synthesized_oneshots"].values())

    # Apply writes all 4 stems, the one-shots and a round-trip valid .flp referencing them.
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

    shots = applied["synthesized_oneshots"]
    assert set(shots) == {"808", "kick", "snare", "hihat"}
    for kind, info in shots.items():
        assert Path(info["path"]).is_file(), kind
        assert Path(info["path"]).parent == (stems_dir / "oneshots").resolve()
        assert info["bit_depth"] == 24
    assert 36.0 <= shots["808"]["fundamental_hz"] <= 70.0
    assert applied["remix_808"] == "sampler"

    tx = applied["drum_transcription"]
    assert tx["source"] in ("transcribed", "style_grid")
    assert "hit_counts" in tx or "error" in tx

    parsed = flp_parser.inspect_flp(out_flp)
    assert parsed["warnings"] == []
    assert parsed["tempo"] == 142.0
    names = [c["name"] for c in parsed["channels"]]
    assert len(names) == 8  # 4 stems + Remix 808 + Kick / Snare / Hi-Hat samplers
    assert names[4:] == ["Remix 808", "Remix Kick", "Remix Snare", "Remix Hi-Hat"]
    sample_paths = {c["name"]: c.get("sample_path") for c in parsed["channels"]}
    assert Path(sample_paths["Remix 808"]).name == "808.wav"
    assert Path(sample_paths["Remix Kick"]).name == "kick.wav"
    assert len(parsed["patterns"]) == 2
    arr = parsed["arrangements"][0]
    channel_clips = [c for c in arr["clips"] if c.get("kind") == "channel"]
    pattern_clips = [c for c in arr["clips"] if c.get("kind") == "pattern"]
    assert len(channel_clips) == 4  # All 4 stems placed directly on Playlist lanes 1..4!
    assert sorted({c["track"] for c in channel_clips}) == [1, 2, 3, 4]
    assert {c["track"] for c in pattern_clips} == {5, 6}  # 808 on lane 5, drums on lane 6
    assert len(arr["markers"]) == 2

    # Overwrite=False must fail fast BEFORE running separation or touching a fresh stems dir.
    fresh_stems = tmp_path / "must_not_exist_stems"
    with pytest.raises(ValueError, match="already exists"):
        stem_separation.remix_audio_to_flp(
            mix_wav, out_flp, stems_dir=fresh_stems, backend="dsp", overwrite=False, dry_run=False,
        )
    assert not fresh_stems.exists()


@pytest.mark.skipif(not HAS_AUDIO_DSP, reason="requires [audio] deps (numpy, scipy, soundfile)")
def test_remix_transcribes_drum_stem_onto_sampler_channels(tmp_path, monkeypatch):
    from fl_studio_mcp import drum_transcribe

    calls = []

    def fake_transcribe(path, *, bpm=None, bars=None, **_):
        calls.append((Path(path).name, bpm, bars))
        notes = [
            {"midi": 36, "drum": "kick", "time_bars": 0.0, "duration_bars": 0.0625, "velocity": 1.0},
            {"midi": 38, "drum": "snare", "time_bars": 0.25, "duration_bars": 0.0625, "velocity": 0.8},
            {"midi": 42, "drum": "closed_hat", "time_bars": 0.125, "duration_bars": 0.0625, "velocity": 0.6},
            {"midi": 46, "drum": "open_hat", "time_bars": 0.375, "duration_bars": 0.0625, "velocity": 0.6},
            {"midi": 36, "drum": "kick", "time_bars": 1.5, "duration_bars": 0.0625, "velocity": 0.9},
        ]
        return {"notes": notes, "hit_counts": {"kick": 2, "snare": 1, "closed_hat": 1, "open_hat": 1},
                "bpm": bpm, "bars": bars, "warnings": []}

    monkeypatch.setattr(drum_transcribe, "transcribe_drum_stem", fake_transcribe)
    # The source plays at 98 BPM; the remix project runs at 124 BPM.
    monkeypatch.setattr(stem_separation, "_estimate_source_tempo", lambda *_a, **_k: 98.0)
    monkeypatch.setattr(stem_separation, "_extract_stem_harmony", lambda *_a, **_k: [])
    mix_wav = _write_synthetic_mix(tmp_path / "song.wav")
    out_flp = tmp_path / "remix.flp"
    res = stem_separation.remix_audio_to_flp(
        mix_wav, out_flp, stems_dir=tmp_path / "stems", style="house", target_bpm=124.0,
        backend="dsp", bars=2, dry_run=False,
    )
    # Hits are found against the source tempo, not the project's target tempo.
    assert calls == [("drums.wav", 98.0, 2)]
    assert res["musical_analysis"] == {**res["musical_analysis"], "detected_bpm": 98.0, "project_bpm": 124.0,
                                       "bpm_source": "source_mix"}
    assert res["drum_transcription"]["source"] == "transcribed"
    assert res["drum_transcription"]["hits"] == 5
    parsed = flp_parser.inspect_flp(out_flp)
    assert parsed["warnings"] == []
    by_name = {c["name"]: c["index"] for c in parsed["channels"]}
    drums = next(p for p in parsed["patterns"] if p["name"] == "HOUSE Drums")
    per_channel: dict[int, int] = {}
    for note in drums["notes"]:
        assert note["midi"] == 60  # FL Sampler plays its sample at its own pitch on C5
        per_channel[note["channel"]] = per_channel.get(note["channel"], 0) + 1
    assert per_channel == {by_name["Remix Kick"]: 2, by_name["Remix Snare"]: 1, by_name["Remix Hi-Hat"]: 2}


@pytest.mark.skipif(not HAS_AUDIO_DSP, reason="requires [audio] deps (numpy, scipy, soundfile)")
def test_remix_falls_back_to_style_grid_and_legacy_generators(tmp_path, monkeypatch):
    from fl_studio_mcp import drum_transcribe

    def boom(*_a, **_k):
        raise RuntimeError("no onsets")

    monkeypatch.setattr(drum_transcribe, "transcribe_drum_stem", boom)
    mix_wav = _write_synthetic_mix(tmp_path / "song.wav")
    out_flp = tmp_path / "legacy.flp"
    res = stem_separation.remix_audio_to_flp(
        mix_wav, out_flp, stems_dir=tmp_path / "stems", style="trap", target_bpm=140.0,
        backend="dsp", bars=4, dry_run=False, synthesize_oneshots=False,
    )
    assert res["drum_transcription"] == {"source": "style_grid", "used": False, "error": "no onsets"}
    assert res["synthesized_oneshots"] == {}
    assert res["remix_808"] == "3x_osc"
    assert not (tmp_path / "stems" / "oneshots").exists()
    parsed = flp_parser.inspect_flp(out_flp)
    assert parsed["warnings"] == []
    assert [c["name"] for c in parsed["channels"]][4:] == ["Remix 808", "Remix Drums"]


@pytest.mark.skipif(not HAS_AUDIO_DSP, reason="requires [audio] deps (numpy, scipy, soundfile)")
def test_remix_grafts_patch_mine_808(tmp_path, monkeypatch):
    from fl_studio_mcp import patch_mine

    graft = {"ev213": "00" * 8, "plugin": "Sytrus", "events": []}
    seen = []

    def fake_extract(path, *a, **k):
        seen.append(Path(path).name)
        return graft

    def fake_build(index, g, *, name=None, mixer_track=None, color=None, unicode=True):
        from fl_studio_mcp import flp_builder

        return flp_builder._encode_channel_events(
            index, {"name": name, "kind": "generator", "plugin": "Sytrus", "mixer_track": mixer_track,
                    "color": color}, unicode=unicode,
        )

    monkeypatch.setattr(patch_mine, "extract_channel_graft", fake_extract)
    monkeypatch.setattr(patch_mine, "build_grafted_channel_events", fake_build)
    mix_wav = _write_synthetic_mix(tmp_path / "song.wav")
    res = stem_separation.remix_audio_to_flp(
        mix_wav, tmp_path / "g.flp", stems_dir=tmp_path / "stems", backend="dsp", bars=2,
        dry_run=False, patch_mine_808=str(tmp_path / "my808.fst"),
    )
    assert seen == ["my808.fst"]
    assert res["remix_808"] == "patch_mine"
    assert "808" not in res["synthesized_oneshots"]
    parsed = flp_parser.inspect_flp(tmp_path / "g.flp")
    remix_808 = next(c for c in parsed["channels"] if c["name"] == "Remix 808")
    assert remix_808["plugin"] == "Sytrus"


@pytest.mark.skipif(not HAS_AUDIO_DSP, reason="requires [audio] deps (numpy, scipy, soundfile)")
@pytest.mark.parametrize("blank", ["", "   ", "\t\n"])
def test_remix_treats_blank_patch_mine_808_as_none(tmp_path, monkeypatch, blank):
    from fl_studio_mcp import patch_mine

    def never(*_a, **_k):  # pragma: no cover - must not be reached
        raise AssertionError("extract_channel_graft called for a blank patch_mine_808")

    monkeypatch.setattr(patch_mine, "extract_channel_graft", never)
    mix_wav = _write_synthetic_mix(tmp_path / "song.wav", seconds=1.0)
    res = stem_separation.remix_audio_to_flp(
        mix_wav, tmp_path / "blank.flp", backend="dsp", bars=2, dry_run=True,
        synthesize_oneshots=False, patch_mine_808=blank,
    )
    assert res["ok"] is True
    assert res["remix_808"] == "3x_osc"


@pytest.mark.skipif(not HAS_AUDIO_DSP, reason="requires [audio] deps (numpy, scipy, soundfile)")
def test_remix_refuses_to_overwrite_existing_stems_in_explicit_stems_dir(tmp_path, monkeypatch):
    mix_wav = _write_synthetic_mix(tmp_path / "song.wav", seconds=1.0)
    stems_dir = tmp_path / "stems"
    stems_dir.mkdir()
    (stems_dir / "drums.wav").write_bytes(b"keep me")
    called = []
    monkeypatch.setattr(stem_separation, "separate_stems", lambda *a, **k: called.append(a) or {"ok": False})

    with pytest.raises(ValueError, match=r"Existing stems .*drums\.wav"):
        stem_separation.remix_audio_to_flp(
            mix_wav, tmp_path / "new.flp", stems_dir=stems_dir, backend="dsp", bars=2,
            dry_run=False, overwrite=False,
        )
    assert called == []  # fails before separation
    assert (stems_dir / "drums.wav").read_bytes() == b"keep me"
    assert not (tmp_path / "new.flp").exists()

    # A dry run and overwrite=True are both allowed to proceed.
    preview = stem_separation.remix_audio_to_flp(
        mix_wav, tmp_path / "new.flp", stems_dir=stems_dir, backend="dsp", bars=2, dry_run=True,
    )
    assert preview == {"ok": False}
    assert called and (stems_dir / "drums.wav").read_bytes() == b"keep me"


@pytest.mark.skipif(not HAS_AUDIO_DSP, reason="requires [audio] deps (numpy, scipy, soundfile)")
def test_remix_refuses_to_overwrite_existing_stems_in_the_default_stems_dir(tmp_path, monkeypatch):
    # R3-M1: overwrite=False protects `<flp>_stems/` too, not only an explicit stems_dir.
    mix_wav = _write_synthetic_mix(tmp_path / "song.wav", seconds=1.0)
    default_stems = tmp_path / "new_stems"
    default_stems.mkdir()
    (default_stems / "drums.wav").write_bytes(b"keep me")
    called = []
    monkeypatch.setattr(stem_separation, "separate_stems", lambda *a, **k: called.append(a) or {"ok": False})

    with pytest.raises(ValueError, match=r"Existing stems .*drums\.wav"):
        stem_separation.remix_audio_to_flp(
            mix_wav, tmp_path / "new.flp", backend="dsp", bars=2, dry_run=False, overwrite=False,
        )
    assert called == []
    assert (default_stems / "drums.wav").read_bytes() == b"keep me"
    assert not (tmp_path / "new.flp").exists()


def _write_drum_loop_with_tone(path: Path, *, bpm: float, sr: int = 22050, bars: int = 4) -> Path:
    """Kick on 1/3, snare on 2/4, eighth hats, plus a sustained A-minor-ish chord."""
    import numpy as np
    import soundfile as sf

    rng = np.random.default_rng(3)
    beat = 60.0 / bpm
    n = int(sr * beat * 4 * bars)
    x = np.zeros(n)

    def add(t: float, sig) -> None:
        i = int(t * sr)
        m = min(len(sig), n - i)
        if m > 0:
            x[i : i + m] += sig[:m]

    tk = np.arange(int(0.25 * sr)) / sr
    kick = 0.9 * np.sin(2 * math.pi * np.cumsum(50 + 120 * np.exp(-tk * 30)) / sr) * np.exp(-tk * 12)
    ts = np.arange(int(0.18 * sr)) / sr
    snare = 0.5 * rng.standard_normal(len(ts)) * np.exp(-ts * 22) + 0.3 * np.sin(2 * math.pi * 190 * ts) * np.exp(-ts * 30)
    th = np.arange(int(0.05 * sr)) / sr
    hat = np.diff(np.diff(rng.standard_normal(len(th)), prepend=0), prepend=0) * 0.12 * np.exp(-th * 80)
    for b in range(bars * 4):
        t = b * beat
        add(t, kick if b % 4 in (0, 2) else snare)
        add(t, hat)
        add(t + beat / 2, hat)
    t = np.arange(n) / sr
    x += 0.15 * (np.sin(2 * math.pi * 220 * t) + 0.6 * np.sin(2 * math.pi * 330 * t) + 0.4 * np.sin(2 * math.pi * 440 * t))
    x = np.clip(x / max(1.0, float(np.max(np.abs(x))) / 0.9), -0.95, 0.95)
    sf.write(str(path), np.stack([x, x], axis=1).astype(np.float32), sr, subtype="PCM_24")
    return path


@pytest.mark.skipif(not HAS_AUDIO_DSP, reason="requires [audio] deps (numpy, scipy, soundfile)")
@pytest.mark.parametrize("bpm", [100.0, 128.0])
def test_remix_detects_the_source_tempo_instead_of_the_style_default(tmp_path, bpm):
    # R3-H1: the DSP "other" stem is harmonic-only, so tempo must come from the mix / drum stem.
    mix_wav = _write_drum_loop_with_tone(tmp_path / "loop.wav", bpm=bpm)
    res = stem_separation.remix_audio_to_flp(
        mix_wav, tmp_path / "remix.flp", style="trap", backend="dsp", bars=4, dry_run=True,
        synthesize_oneshots=False,
    )
    assert res["ok"] is True
    analysis = res["musical_analysis"]
    assert abs(analysis["detected_bpm"] - bpm) <= 2.0, analysis  # was the trap default, 140
    assert analysis["bpm_source"] != "style_default"
    assert analysis["bpm_source"] in {"source_mix", "drum_stem"}
    assert abs(analysis["project_bpm"] - bpm) <= 2.0, analysis  # no target_bpm: follows the source


@pytest.mark.skipif(not HAS_AUDIO_DSP, reason="requires [audio] deps (numpy, scipy, soundfile)")
def test_remix_uses_the_drum_stem_tempo_when_the_mix_has_none(tmp_path, monkeypatch):
    from fl_studio_mcp import drum_transcribe

    seen = []

    def fake_transcribe(path, *, bpm=None, bars=None, **_):
        seen.append(bpm)
        notes = [{"midi": 36, "drum": "kick", "time_bars": i / 4, "duration_bars": 0.0625, "velocity": 1.0}
                 for i in range(4)]
        return {"notes": notes, "hit_counts": {"kick": 4}, "bpm": 93.0, "bpm_source": "estimated",
                "bars": bars, "warnings": []}

    monkeypatch.setattr(stem_separation, "_estimate_source_tempo", lambda *_a, **_k: None)
    monkeypatch.setattr(drum_transcribe, "transcribe_drum_stem", fake_transcribe)
    res = stem_separation.remix_audio_to_flp(
        _write_synthetic_mix(tmp_path / "song.wav", seconds=1.0), tmp_path / "r.flp",
        style="trap", backend="dsp", bars=2, dry_run=True, synthesize_oneshots=False,
    )
    assert seen == [None]  # the drum stem estimates its own tempo
    assert res["musical_analysis"]["detected_bpm"] == 93.0
    assert res["musical_analysis"]["bpm_source"] == "drum_stem"


@pytest.mark.skipif(not HAS_AUDIO_DSP, reason="requires [audio] deps (numpy, scipy, soundfile)")
def test_remix_falls_back_to_the_style_default_tempo_last(tmp_path, monkeypatch):
    from fl_studio_mcp import drum_transcribe

    def boom(*_a, **_k):
        raise RuntimeError("no onsets")

    monkeypatch.setattr(stem_separation, "_estimate_source_tempo", lambda *_a, **_k: None)
    monkeypatch.setattr(drum_transcribe, "transcribe_drum_stem", boom)
    res = stem_separation.remix_audio_to_flp(
        _write_synthetic_mix(tmp_path / "song.wav", seconds=1.0), tmp_path / "r.flp",
        style="trap", backend="dsp", bars=2, dry_run=True, synthesize_oneshots=False,
    )
    assert res["musical_analysis"]["bpm_source"] == "style_default"
    assert res["drum_transcription"] == {"source": "style_grid", "used": False, "error": "no onsets"}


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
