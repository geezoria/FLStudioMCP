"""Tests for the one-shot synthesizer (`audio_synth`) and the drum-stem transcriber (`drum_transcribe`)."""

from __future__ import annotations

import importlib.util
import math
from pathlib import Path

import pytest

from fl_studio_mcp import audio_synth, drum_transcribe

HAS_AUDIO_DSP = all(importlib.util.find_spec(p) is not None for p in ("numpy", "scipy", "soundfile"))
needs_dsp = pytest.mark.skipif(not HAS_AUDIO_DSP, reason="needs numpy, scipy and soundfile")

if HAS_AUDIO_DSP:
    import numpy as np
    import soundfile as sf


def _read(path: Path):
    data, sr = sf.read(str(path), always_2d=True, dtype="float64")
    return data, sr


def _fundamental(mono, sr: int, lo: float = 20.0, hi: float = 200.0) -> float:
    seg = mono * np.hanning(len(mono))
    nfft = 1 << 20
    spec = np.abs(np.fft.rfft(seg, nfft))
    freqs = np.fft.rfftfreq(nfft, 1.0 / sr)
    band = (freqs >= lo) & (freqs <= hi)
    return float(freqs[band][int(np.argmax(spec[band]))])


# ---------------------------------------------------------------------------
# note_to_hz
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("note", "hz"),
    [
        ("A4", 440.0),
        ("C2", 65.406),
        ("F1", 43.654),
        ("A1", 55.0),
        ("F#1", 46.249),
        ("Bb1", 58.270),
        (36, 65.406),
        (69, 440.0),
        (43.65, 43.65),
        ("43.65 Hz", 43.65),
    ],
)
def test_note_to_hz(note, hz):
    assert audio_synth.note_to_hz(note) == pytest.approx(hz, abs=0.01)


@pytest.mark.parametrize("bad", ["H2", "", "C", 128, -1, True, float("nan"), float("inf"), 3.0, None])
def test_note_to_hz_rejects_bad_input(bad):
    with pytest.raises(ValueError):
        audio_synth.note_to_hz(bad)


# ---------------------------------------------------------------------------
# One-shots
# ---------------------------------------------------------------------------


@needs_dsp
@pytest.mark.parametrize(("note", "hz"), [("F1", 43.654), ("C2", 65.406), ("A1", 55.0)])
def test_808_fundamental_matches_root_note(tmp_path, note, hz):
    out = tmp_path / f"808_{note}.wav"
    res = audio_synth.synthesize_808(out, root_note=note, duration_sec=1.2)
    assert res["ok"] is True
    assert res["fundamental_hz"] == pytest.approx(hz, abs=0.01)
    data, sr = _read(out)
    # Skip the pitch drop at the start, then measure the sustained body.
    measured = _fundamental(data[int(0.15 * sr):].mean(axis=1), sr)
    assert measured == pytest.approx(hz, abs=2.0)


@needs_dsp
@pytest.mark.parametrize("kind", audio_synth.KINDS)
def test_every_kind_renders_a_clean_stereo_wav(tmp_path, kind):
    out = tmp_path / f"{kind}.wav"
    res = audio_synth.synthesize_one_shot(kind, out)
    assert res["ok"] is True
    assert res["kind"] == kind
    assert Path(res["path"]) == out.resolve() or Path(res["path"]) == out
    assert res["channels"] == 2
    assert res["sample_rate"] == 44100
    assert -1.2 <= res["peak_dbfs"] <= -0.5
    assert math.isfinite(res["rms_dbfs"]) and res["rms_dbfs"] < res["peak_dbfs"]

    data, sr = _read(out)
    info = sf.info(str(out))
    assert info.subtype == "PCM_24"
    assert sr == 44100 and data.shape[1] == 2
    assert np.all(np.isfinite(data))
    peak = float(np.max(np.abs(data)))
    assert 0.0 < peak <= 10 ** (-0.5 / 20)
    assert float(np.sqrt(np.mean(data ** 2))) > 1e-4
    assert abs(float(np.mean(data))) < 0.01  # DC blocked
    assert res["duration_sec"] == pytest.approx(len(data) / sr, abs=1e-3)
    # Click-free edges.
    assert float(np.max(np.abs(data[0]))) < 0.05
    assert float(np.max(np.abs(data[-1]))) < 0.01
    # No leftover temp files.
    assert [p.name for p in tmp_path.iterdir()] == [out.name]


@needs_dsp
@pytest.mark.parametrize("style", sorted(audio_synth.KICK_STYLES))
def test_kick_styles(tmp_path, style):
    res = audio_synth.synthesize_kick(tmp_path / "k.wav", style=style)
    assert res["ok"] and res["peak_dbfs"] <= -0.5


@needs_dsp
@pytest.mark.parametrize("style", sorted(audio_synth.RISER_STYLES))
def test_riser_styles_follow_tempo(tmp_path, style):
    res = audio_synth.synthesize_riser(tmp_path / "r.wav", duration_bars=2.0, bpm=120.0, style=style)
    assert res["duration_sec"] == pytest.approx(4.0, abs=0.01)


@needs_dsp
def test_open_hat_rings_longer_than_closed(tmp_path):
    closed = audio_synth.synthesize_one_shot("hihat", tmp_path / "c.wav")
    opened = audio_synth.synthesize_one_shot("open_hat", tmp_path / "o.wav")
    assert opened["duration_sec"] > closed["duration_sec"]


@needs_dsp
def test_overwrite_false_is_respected(tmp_path):
    out = tmp_path / "kick.wav"
    audio_synth.synthesize_kick(out)
    before = out.read_bytes()
    with pytest.raises(FileExistsError):
        audio_synth.synthesize_kick(out, pitch_hz=60.0)
    assert out.read_bytes() == before
    assert list(tmp_path.iterdir()) == [out]
    res = audio_synth.synthesize_kick(out, pitch_hz=60.0, overwrite=True)
    assert res["ok"] and out.read_bytes() != before


@needs_dsp
def test_overwrite_false_survives_a_concurrent_publish(tmp_path, monkeypatch):
    out = tmp_path / "kick.wav"
    exists = Path.exists

    def stale_exists(path):
        if path == out:
            # The other writer wins after our last observation of an empty slot.
            if not exists(out):
                out.write_bytes(b"other writer")
            return False
        return exists(path)

    monkeypatch.setattr(Path, "exists", stale_exists)
    with pytest.raises(FileExistsError):
        audio_synth.synthesize_kick(out, overwrite=False)
    assert out.read_bytes() == b"other writer"
    assert list(tmp_path.iterdir()) == [out]


@needs_dsp
@pytest.mark.parametrize(
    ("kind", "kwargs"),
    [
        ("808", {"punch": float("nan")}),
        ("808", {"punch": 1.5}),
        ("808", {"duration_sec": 0.0}),
        ("808", {"decay_ms": float("inf")}),
        ("808", {"root_note": "Q9"}),
        ("808", {"sample_rate": 1000}),
        ("808", {"sample_rate": 192000}),
        ("kick", {"sample_rate": float("nan")}),
        ("kick", {"sample_rate": float("inf")}),
        ("kick", {"sample_rate": 44100.5}),
        ("kick", {"sample_rate": True}),
        ("kick", {"sample_rate": "44100"}),
        ("808", {"duration_sec": 1e9}),
        ("snare", {"duration_sec": float("inf")}),
        ("riser", {"duration_bars": 64.0, "bpm": 40.0}),
        ("kick", {"style": "polka"}),
        ("kick", {"pitch_hz": -5.0}),
        ("snare", {"snap": "loud"}),
        ("hihat", {"brightness": True}),
        ("riser", {"bpm": 0.0}),
        ("riser", {"style": "laser"}),
        ("impact", {"duration_sec": 1e6}),
        ("kick", {"nonsense": 1}),
    ],
)
def test_invalid_arguments_are_rejected(tmp_path, kind, kwargs):
    with pytest.raises(ValueError):
        audio_synth.synthesize_one_shot(kind, tmp_path / "x.wav", **kwargs)
    assert not (tmp_path / "x.wav").exists()


def test_sample_rate_and_frame_limits_are_bounded():
    assert audio_synth.MAX_SAMPLE_RATE == 96000
    assert audio_synth.MAX_FRAMES == int(audio_synth.MAX_DURATION_SEC * audio_synth.MAX_SAMPLE_RATE)
    assert audio_synth._sample_rate(48000.0) == 48000
    assert audio_synth._sample_rate(96000) == 96000
    for bad in (96001, 192000, 8000, float("nan"), -44100, None):
        with pytest.raises(ValueError):
            audio_synth._sample_rate(bad)


@needs_dsp
def test_time_axis_refuses_huge_or_non_finite_renders():
    assert len(audio_synth._time_axis(0.01, 44100)) == 441
    for bad in (float("nan"), float("inf"), 0.0, -1.0):
        with pytest.raises(ValueError):
            audio_synth._time_axis(bad, 44100)
    with pytest.raises(ValueError, match="frames"):
        audio_synth._time_axis(audio_synth.MAX_DURATION_SEC + 1.0, audio_synth.MAX_SAMPLE_RATE)


@needs_dsp
def test_longest_riser_at_96k_stays_within_the_frame_cap(tmp_path, monkeypatch):
    seen = []
    real = audio_synth._time_axis

    def spy(duration, sr):
        t = real(duration, sr)
        seen.append(len(t))
        raise RuntimeError("stop before rendering")

    monkeypatch.setattr(audio_synth, "_time_axis", spy)
    with pytest.raises(RuntimeError, match="stop before rendering"):
        audio_synth.synthesize_riser(tmp_path / "r.wav", duration_bars=16.0, bpm=64.0, sample_rate=96000)
    assert seen == [audio_synth.MAX_FRAMES]


@needs_dsp
def test_invalid_kind_and_path_are_rejected(tmp_path):
    with pytest.raises(ValueError):
        audio_synth.synthesize_one_shot("cowbell", tmp_path / "x.wav")
    with pytest.raises(ValueError):
        audio_synth.synthesize_one_shot("kick", tmp_path / "x.mp3")
    with pytest.raises(ValueError):
        audio_synth.synthesize_one_shot("kick", tmp_path)


# ---------------------------------------------------------------------------
# Drum transcription
# ---------------------------------------------------------------------------

PATTERN = {
    "kick": [0, 6, 10, 16, 22, 26, 27],
    "snare": [4, 12, 20, 28],
    "hihat": [i for i in range(0, 32, 2) if i not in (14, 30)],
    "open_hat": [14, 30],
}
GAINS = {"kick": 0.9, "snare": 0.7, "hihat": 0.35, "open_hat": 0.3}


def _make_loop(directory: Path, style: str, bpm: float, sr: int = 44100) -> Path:
    """Two bars of synthesized drums (kick+hat on the downbeats, a kick 1/16 after another)."""
    directory.mkdir(parents=True, exist_ok=True)
    shots = {}
    for kind in PATTERN:
        kw = {"style": style} if kind in ("kick", "snare") else {}
        path = directory / f"{kind}.wav"
        audio_synth.synthesize_one_shot(kind, path, sample_rate=sr, overwrite=True, **kw)
        shots[kind] = _read(path)[0]
    step = 60.0 / bpm / 4.0
    n = int(round(32 * step * sr))
    mix = np.zeros((n, 2))
    for kind, steps in PATTERN.items():
        for s in steps:
            i = int(round(s * step * sr))
            seg = shots[kind][: n - i]
            mix[i:i + len(seg)] += GAINS[kind] * seg
    mix /= np.max(np.abs(mix)) * 1.12
    out = directory / "loop.wav"
    sf.write(str(out), mix, sr, subtype="PCM_24")
    return out


def _steps(result, drum: str) -> list[int]:
    return sorted(int(round(n["time_bars"] * 16)) for n in result["notes"] if n["drum"] == drum)


@needs_dsp
@pytest.mark.parametrize(
    ("style", "bpm", "sr"),
    [("trap", 140.0, 44100), ("trap", 90.0, 44100), ("house", 124.0, 44100), ("house", 128.0, 48000)],
)
def test_transcribe_recovers_synth_loop(tmp_path, style, bpm, sr):
    loop = _make_loop(tmp_path, style, bpm, sr)
    res = drum_transcribe.transcribe_drum_stem(loop)
    assert res["ok"] is True
    assert res["bpm"] == pytest.approx(bpm, abs=1.0)
    assert res["bars"] == 2
    assert res["quantize_grid"] == 16
    for drum in ("kick", "snare", "hihat", "open_hat"):
        assert _steps(res, drum) == PATTERN[drum], drum
    assert res["hit_counts"] == {k: len(v) for k, v in PATTERN.items()}

    # Simultaneous kick + hat on the downbeats both come out.
    for step in (0, 16):
        drums = {n["drum"] for n in res["notes"] if int(round(n["time_bars"] * 16)) == step}
        assert {"kick", "hihat"} <= drums

    for n in res["notes"]:
        assert n["midi"] == drum_transcribe.DRUM_MIDI[n["drum"]]
        assert 0.25 <= n["velocity"] <= 1.0
        assert abs(n["micro_offset_ms"]) < 12.0
        assert n["duration_bars"] > 0

    grids = res["step_grids"]
    assert set(grids) == {"kick", "snare", "hihat", "open_hat"}
    for drum, steps in PATTERN.items():
        assert len(grids[drum]) == 32
        assert [i for i, v in enumerate(grids[drum]) if v] == steps
    assert sum(res["density_per_bar"]) == len(res["notes"])
    assert len(res["density_per_bar"]) == 2
    assert 45.0 <= res["estimated_groove_swing"] <= 55.0


@needs_dsp
@pytest.mark.parametrize("beats_per_bar", [4, 3])
def test_transcribe_reports_triplet_swing(tmp_path, beats_per_bar):
    sr = 44100
    bpm = 120.0
    step16 = 60.0 / bpm / 4.0
    hat_path = tmp_path / "hat.wav"
    audio_synth.synthesize_hihat(hat_path, sample_rate=sr)
    hat, _ = _read(hat_path)
    steps = 2 * beats_per_bar * 4
    total = int(sr * (step16 * steps + 0.5))
    buf = np.zeros((total, 2), dtype=np.float64)
    # Place 16ths with odd steps delayed by 1/3 step (triplet swing = 66.7%).
    for step in range(steps):
        t = (step + (1.0 / 3.0 if step % 2 == 1 else 0.0)) * step16
        i0 = int(round(t * sr))
        n = min(len(hat), total - i0)
        if n > 0:
            buf[i0:i0 + n] += hat[:n] * 0.7
    swung = tmp_path / "swung.wav"
    sf.write(str(swung), buf, sr, subtype="PCM_24")
    res = drum_transcribe.transcribe_drum_stem(swung, bpm=bpm, bars=2, beats_per_bar=beats_per_bar)
    assert res["steps_per_bar"] == 4 * beats_per_bar
    assert res["step_grids"]["hihat"] == [1] * steps
    assert res["density_per_bar"] == [steps // 2] * 2
    assert res["notes"][steps // 2]["time_bars"] == 1.0
    assert res["notes"][0]["duration_bars"] == pytest.approx(1 / (4 * beats_per_bar), abs=1e-6)
    assert 62.0 <= res["estimated_groove_swing"] <= 71.0


@needs_dsp
def test_transcribe_with_given_tempo_and_32_grid(tmp_path):
    loop = _make_loop(tmp_path, "trap", 128.0)
    res = drum_transcribe.transcribe_drum_stem(loop, bpm=128.0, bars=2, quantize_grid=32)
    assert res["bpm"] == 128.0 and res["bpm_source"] == "given"
    assert res["quantize_grid"] == 32
    kicks = sorted(round(n["time_bars"] * 32) for n in res["notes"] if n["drum"] == "kick")
    assert kicks == [2 * s for s in PATTERN["kick"]]
    assert len(res["step_grids"]["kick"]) == 32  # step grids stay at 16 per bar


@needs_dsp
def test_transcribe_short_clip(tmp_path):
    kick = tmp_path / "kick.wav"
    audio_synth.synthesize_kick(kick)
    data, sr = _read(kick)
    short = tmp_path / "short.wav"
    sf.write(str(short), data[:1000], sr, subtype="PCM_16")
    res = drum_transcribe.transcribe_drum_stem(short, bpm=120.0)
    assert res["ok"] is True
    assert any("short clip" in w for w in res["warnings"])
    assert res["bars"] >= 1
    assert all(n["time_bars"] < 0.25 for n in res["notes"])


@needs_dsp
def test_transcribe_silence(tmp_path):
    silent = tmp_path / "silence.wav"
    sf.write(str(silent), np.zeros((44100, 2)), 44100, subtype="PCM_16")
    res = drum_transcribe.transcribe_drum_stem(silent)
    assert res["ok"] is True
    assert res["notes"] == []
    assert res["hit_counts"] == {"kick": 0, "snare": 0, "hihat": 0, "open_hat": 0}
    assert res["warnings"]


@needs_dsp
def test_transcribe_velocity_reference_ignores_one_huge_accent(tmp_path):
    # R3-L5: velocities scale against the class's upper quartile, so one +12 dB accent
    # doesn't flatten every other hit; quieter ghost notes still come out quieter.
    sr = 44100
    kick_path = tmp_path / "kick.wav"
    audio_synth.synthesize_kick(kick_path, sample_rate=sr)
    kick, _ = _read(kick_path)
    step = 60.0 / 120.0 / 4.0
    n = int(round(32 * step * sr))
    mix = np.zeros((n, 2))
    gains = {s: 0.25 for s in range(0, 32, 4)}
    gains[8] = 1.0  # accent
    gains[24] = 0.125  # ghost, -6 dB
    for s, g in gains.items():
        i = int(round(s * step * sr))
        seg = kick[: n - i]
        mix[i:i + len(seg)] += g * seg
    mix /= np.max(np.abs(mix)) * 1.1
    loop = tmp_path / "accent.wav"
    sf.write(str(loop), mix, sr, subtype="PCM_24")
    res = drum_transcribe.transcribe_drum_stem(loop, bpm=120.0, bars=2)
    vel = {int(round(n["time_bars"] * 16)): n["velocity"] for n in res["notes"] if n["drum"] == "kick"}
    assert set(vel) == set(gains)
    assert vel[8] == 1.0  # clamped, not above 1.0
    normal = [v for s, v in vel.items() if s not in (8, 24)]
    assert min(normal) >= 0.9, vel  # a max() reference would put these near 0.67
    assert 0.25 <= vel[24] < min(normal), vel


@needs_dsp
def test_transcribe_skips_detection_on_a_one_frame_clip(tmp_path):
    # R3-L8: below 512 frames there's no STFT frame to analyse; report it instead of guessing.
    one = tmp_path / "one.wav"
    sf.write(str(one), np.full((1, 2), 0.5), 44100, subtype="PCM_16")
    res = drum_transcribe.transcribe_drum_stem(one)
    assert res["ok"] is True
    assert res["notes"] == []
    assert res["hit_counts"] == {"kick": 0, "snare": 0, "hihat": 0, "open_hat": 0}
    assert res["bpm_source"] == "default"
    assert any("too short for onset analysis" in w for w in res["warnings"])
    assert res["estimated_groove_swing"] == 50.0  # neutral, no groove invented


@needs_dsp
@pytest.mark.parametrize("color", ["white", "brown"])
def test_transcribe_finds_no_grooves_in_stationary_noise(tmp_path, color):
    # R3-L8: adaptive peak picking alone turns noise into a dense "groove"; the noise-floor
    # guard must reject it, and no tempo may be estimated from it.
    noisy = tmp_path / "noise.wav"
    rng = np.random.default_rng(1)
    noise = 0.3 * rng.standard_normal((4 * 44100, 2))
    if color == "brown":
        noise = noise.cumsum(axis=0)
        noise *= 0.9 / np.max(np.abs(noise))
    sf.write(str(noisy), noise, 44100, subtype="PCM_24")
    res = drum_transcribe.transcribe_drum_stem(noisy)
    assert res["ok"] is True
    assert res["notes"] == []
    assert sum(res["density_per_bar"]) == 0
    assert res["bpm_source"] == "default"
    assert res["bpm_candidates"] == []
    assert any("noise floor" in w for w in res["warnings"])
    assert drum_transcribe.estimate_tempo(noisy)["bpm"] is None


@needs_dsp
@pytest.mark.parametrize(("style", "bpm", "hat_step"), [
    ("dnb", 174.0, 2), ("boom_bap", 90.0, 2), ("boom_bap", 90.0, 1),
])
def test_tempo_octave_with_fast_hats(tmp_path, monkeypatch, style, bpm, hat_step):
    # A repeating four-bar break gives the autocorrelation enough history
    # to strongly prefer the half-time lag, even with fast eighth-note hats.
    monkeypatch.setitem(PATTERN, "kick", [0, 10, 16, 26])
    monkeypatch.setitem(PATTERN, "hihat", list(range(0, 32, hat_step)))
    monkeypatch.setitem(PATTERN, "open_hat", [])
    loop = _make_loop(tmp_path, style, bpm)
    samples, sr = _read(loop)
    sf.write(str(loop), np.tile(samples, (2, 1)), sr, subtype="PCM_24")
    result = drum_transcribe.transcribe_drum_stem(loop)
    assert result["bars"] == 4
    assert result["bpm"] == pytest.approx(bpm, abs=1)
    assert result["bpm_candidates"] == pytest.approx([bpm, bpm / 2 if bpm > 100 else bpm * 2], abs=1)
    tempo = drum_transcribe.estimate_tempo(loop)
    assert tempo["bpm"] == result["bpm"]
    assert tempo["bpm_candidates"] == result["bpm_candidates"]


@needs_dsp
@pytest.mark.parametrize("bpm", [100.0, 128.0])
def test_estimate_tempo_reads_a_drum_loop(tmp_path, bpm):
    loop = _make_loop(tmp_path, "house", bpm)
    est = drum_transcribe.estimate_tempo(loop)
    assert est["bpm"] == pytest.approx(bpm, abs=1.0)
    assert est["bpm_source"].startswith("estimated")


@needs_dsp
def test_transcribe_rejects_invalid_files(tmp_path):
    with pytest.raises(FileNotFoundError):
        drum_transcribe.transcribe_drum_stem(tmp_path / "missing.wav")
    garbage = tmp_path / "garbage.wav"
    garbage.write_bytes(b"RIFF\x00\x00not really a wave file at all" * 10)
    with pytest.raises(ValueError):
        drum_transcribe.transcribe_drum_stem(garbage)
    empty = tmp_path / "empty.wav"
    empty.write_bytes(b"")
    with pytest.raises(ValueError):
        drum_transcribe.transcribe_drum_stem(empty)


@needs_dsp
@pytest.mark.parametrize(
    "kwargs",
    [
        {"quantize_grid": 12},
        {"sensitivity": 1.5},
        {"sensitivity": float("nan")},
        {"bpm": 0.0},
        {"bars": 0},
        {"bars": 2.5},
        {"beats_per_bar": 0.0},
    ],
)
def test_transcribe_rejects_invalid_arguments(tmp_path, kwargs):
    clip = tmp_path / "kick.wav"
    audio_synth.synthesize_kick(clip)
    with pytest.raises(ValueError):
        drum_transcribe.transcribe_drum_stem(clip, **kwargs)


@needs_dsp
def test_transcribe_7_8_final_32nd_slot_stays_in_step_grid(tmp_path):
    # 7/8 has 3.5 beats/bar -> 14 sixteenth steps/bar, 28 thirty-second slots/bar.
    # A hit on the final 32nd slot (27/28) must map to step 13 (not round up to 14 and vanish).
    sr = 44100
    bpm = 140.0
    beats_per_bar = 3.5
    bar_sec = beats_per_bar * 60.0 / bpm
    step32_sec = bar_sec / 28.0
    total = int(round(bar_sec * sr))
    mix = np.zeros((total, 2), dtype=np.float64)

    kick_p = tmp_path / "k.wav"
    snare_p = tmp_path / "s.wav"
    audio_synth.synthesize_kick(kick_p, sample_rate=sr)
    audio_synth.synthesize_snare(snare_p, sample_rate=sr)
    kick, _ = _read(kick_p)
    snare, _ = _read(snare_p)

    def place(src, t_sec):
        start = int(round(t_sec * sr))
        end = min(total, start + len(src))
        if end > start:
            mix[start:end] += src[: end - start]

    place(kick, 0.0)
    place(snare, 27 * step32_sec)
    peak = float(np.max(np.abs(mix)))
    if peak > 0.95:
        mix *= 0.95 / peak
    wav = tmp_path / "seven_eight.wav"
    sf.write(str(wav), mix, sr, subtype="PCM_24")

    res = drum_transcribe.transcribe_drum_stem(
        wav, bpm=bpm, bars=1, quantize_grid=32, beats_per_bar=beats_per_bar,
    )
    assert len(res["step_grids"]["snare"]) == 14
    assert res["step_grids"]["snare"][13] == 1
    assert res["density_per_bar"] == [2]


def test_modules_import_without_heavy_dependencies():
    import subprocess
    import sys

    code = (
        "import sys; import fl_studio_mcp.audio_synth, fl_studio_mcp.drum_transcribe; "
        "heavy = [m for m in ('numpy', 'scipy', 'soundfile') if m in sys.modules]; "
        "print(','.join(heavy))"
    )
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True)
    assert out.stdout.strip() == ""
