"""A recorded voice in a track: it lands on the beat, keeps its pitch and its mouth, and can be tuned."""

from __future__ import annotations

import pytest

np = pytest.importorskip("numpy")
pytest.importorskip("scipy")

from fl_studio_mcp.audio_synth import _write_wav  # noqa: E402
from fl_studio_mcp.dnb import kit, listen, samples, singing  # noqa: E402
from fl_studio_mcp.dnb.dsp import SR, signal  # noqa: E402

FORMANTS = ((700.0, 1.0), (1220.0, 0.6), (2600.0, 0.3))


def sung(midi, seconds, formants=FORMANTS):
    """A buzz through a mouth."""
    phase = np.cumsum(np.broadcast_to(440.0 * 2.0 ** ((np.asarray(midi, dtype=float) - 69.0) / 12.0), (round(seconds * SR),))) / SR
    buzz = signal.sosfilt(signal.butter(1, 200.0, fs=SR, output="sos"), 2.0 * (phase % 1.0) - 1.0)
    out = sum(gain * signal.lfilter(*signal.iirpeak(hz, 6.0, fs=SR), buzz) for hz, gain in formants)
    return out / np.abs(out).max() * 0.5


def pitch(x):
    track = listen.follow(signal.resample_poly(x.mean(axis=1) if x.ndim == 2 else x, 1, 2))
    return float(np.median(track.pitch[track.voiced > 0.5]))


def mouth(x):
    """How loud every third of an octave is, in dB."""
    freqs, power = signal.welch(x.mean(axis=1), SR, nperseg=8192)
    edges = 250.0 * 2.0 ** (np.arange(13) / 3.0)
    bands = np.array([power[(freqs >= low) & (freqs < high)].sum() for low, high in zip(edges, edges[1:], strict=False)])
    return 10.0 * np.log10(bands / bands.sum())


def write(path, x):
    _write_wav(path, np.stack([x, x], axis=1), SR, True)
    return str(path)


def made(file, bpm=174.0, **params):
    return samples.render_sample(file, samples.check(params, "sounds.x", loop=True), bpm)


def onsets(x):
    level = np.abs(x.mean(axis=1))
    loud = np.flatnonzero(level > 0.25 * level.max())
    return loud[np.insert(np.diff(loud) > SR // 20, 0, True)] / SR


def test_beats_of_a_recording_land_on_the_grid_at_any_tempo(tmp_path):
    beats = np.array([0.5, 1.13, 1.70, 2.41, 2.95])  # nobody sings to a click
    x = np.zeros(round(3.5 * SR))
    for at in beats:
        first = round(at * SR)
        x[first:first + 600] = np.random.default_rng(1).normal(size=600) * np.exp(-np.arange(600) / 120.0) * 0.3
    file = write(tmp_path / "claps.wav", x)
    warp = [[0, 0.3], *([4 * i + 2, float(at)] for i, at in enumerate(beats)), [20, 3.2]]
    for bpm in (160.0, 174.0):
        out = made(file, bpm, warp=warp)
        assert len(out) == round(20 * 15.0 / bpm * SR)
        assert onsets(out) == pytest.approx((np.arange(5) * 4 + 2) * 15.0 / bpm, abs=0.011)


def test_a_stretched_voice_keeps_its_pitch(tmp_path):
    file = write(tmp_path / "a.wav", sung(57.0, 2.0))
    for steps in (16, 26):  # 0.7 and 1.1 times as long
        assert pitch(made(file, warp=[[0, 0.0], [steps, 2.0]])) == pytest.approx(57.0, abs=0.08)


def test_a_transposed_voice_keeps_its_mouth_and_length(tmp_path):
    x = sung(45.0, 1.5)
    file = write(tmp_path / "a.wav", x)
    for semis in (-4.0, 5.0):
        real = sung(45.0 + semis, 1.5)
        moved, sampled, real = made(file, transpose=semis), made(file, semis=semis), np.stack([real, real], axis=1)
        assert len(moved) == len(x)
        assert pitch(moved) == pytest.approx(45.0 + semis, abs=0.1)
        # Played faster like a sampler does it, the mouth moves with the note.
        off, sampler = (float(np.abs(mouth(y) - mouth(real)).mean()) for y in (moved, sampled))
        assert off < 0.7 * sampler


def test_tune_moves_notes_to_the_scale_and_only_as_far_as_asked(tmp_path):
    file = write(tmp_path / "a.wav", np.concatenate([sung(57.35, 0.8), np.zeros(SR // 5), sung(60.3, 0.8)]))
    heard = [note.midi for note in listen.sung_notes(listen.mono(file))]
    assert heard == pytest.approx([57.35, 60.3], abs=0.05)
    tuned = made(file, tune=1.0, scale="A minor")
    notes = [note.midi for note in listen.sung_notes(signal.resample_poly(tuned.mean(axis=1), 1, 2))]
    # Both are sharp by about the same: that is how the singer is tuned, not a wrong note.
    assert notes == pytest.approx([57.0, 60.0], abs=0.1)
    half = made(file, tune=0.5, scale="A minor")
    assert pitch(half[:round(0.7 * SR)]) == pytest.approx(57.18, abs=0.1)


def test_even_brings_quiet_words_up(tmp_path):
    x = np.concatenate([sung(57.0, 0.8), np.zeros(SR // 4), 0.2 * sung(57.0, 0.8)])
    file = write(tmp_path / "a.wav", x)

    def gap(y):
        first, second = (float(np.sqrt((part ** 2).mean())) for part in (y[SR // 5:SR // 2], y[-SR // 2:-SR // 5]))
        return 20.0 * np.log10(first / second)

    assert gap(made(file, high_cut=19000.0)) == pytest.approx(14.0, abs=0.5)
    assert gap(made(file, even=1.0)) < 5.0


@pytest.mark.parametrize("params,why", [
    ({"warp": [[0, 1.0]]}, "at least two"),
    ({"warp": [[1, 0.0], [4, 1.0]]}, "start at step 0"),
    ({"warp": [[0, 1.0], [4, 0.5]]}, "must rise"),
    ({"warp": [[0, 0.0], [4, 1.0]], "loop_bars": 2}, "either a loop"),
    ({"tune": 0.5}, "needs a scale"),
    ({"transpose": 13}, "transpose must be a number"),
])
def test_wrong_values_are_explained(params, why):
    with pytest.raises(ValueError, match=why):
        samples.check(params, "sounds.x", loop=True)


def test_a_layer_of_a_stack_cannot_be_warped():
    with pytest.raises(ValueError, match="no parameter 'warp'"):
        samples.check({"warp": [[0, 0.0], [4, 1.0]]}, "sounds.x.layers[0]", loop=False)


def test_only_a_warped_voice_is_rendered_again_for_another_tempo(tmp_path):
    file = write(tmp_path / "a.wav", sung(57.0, 1.0))

    def mark(bpm, **params):
        return kit._sample_params(kit.read_sound("x", {"sample": file, "bus": "vocal", **params}), bpm)["bpm"]

    assert mark(170.0, warp=[[0, 0.0], [8, 1.0]]) == 170.0
    assert mark(170.0, transpose=2) == 0.0


def test_silence_stays_silence(tmp_path):
    file = write(tmp_path / "a.wav", np.zeros(SR))
    assert not singing.render(file, samples.check({"warp": [[0, 0.0], [8, 1.0]], "tune": 1.0, "scale": "A minor", "even": 1.0}, "x", loop=True), 174.0).any()


def test_close_consonant_bursts_do_not_crash_revoice():
    x = np.zeros((SR // 2, 2))
    rng = np.random.default_rng(0)
    # Two bursts 896 samples apart (< _WINDOW = 1024), stretched 4x slower so frames land between them.
    x[10000:10060] = rng.normal(size=(60, 2)) * 0.08
    x[10896:10956] = rng.normal(size=(60, 2)) * 0.8
    when = np.linspace(0.0, 0.5, SR * 2)
    out = singing.revoice(x, when, np.zeros(len(when)))
    assert out.shape == (len(when), 2) and np.all(np.isfinite(out))


@pytest.mark.parametrize("warp,why", [
    ([[0, 0.0], [float("nan"), 1.0]], "at least two"),
    ([[0, 0.0], [4.0, float("inf")]], "at least two"),
    ([[0, 0.0], [100000.0, 10.0]], "too long"),
])
def test_non_finite_and_oversized_warps_are_rejected(warp, why):
    with pytest.raises(ValueError, match=why):
        samples.check({"warp": warp}, "sounds.x", loop=True)


def test_revoice_and_evened_edge_inputs():
    x = np.zeros((100, 2))
    assert singing.revoice(x, np.array([]), np.array([])).shape == (0, 2)
    assert singing.evened(np.zeros((0, 2)), 0.7).shape == (0, 2)
    with pytest.raises(ValueError, match="finite"):
        singing.revoice(np.full((100, 2), np.nan), np.linspace(0, 0.01, 10), np.zeros(10))
    with pytest.raises(ValueError, match="non-finite"):
        singing.evened(np.full((100, 2), np.inf), 0.5)
