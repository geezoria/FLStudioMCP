"""Numerical references for preview optimizations, independent of render timing."""
import math

import pytest

from fl_studio_mcp import flp_preview, loudness

np = pytest.importorskip("numpy")
sf = pytest.importorskip("soundfile")
pytest.importorskip("scipy")


@pytest.mark.parametrize("channels", [1, 2, 6])
@pytest.mark.parametrize("size", [17, 32000, 64001])
def test_preview_preserves_the_full_written_file_meters(tmp_path, size, channels):
    path = tmp_path / "source.wav"
    samples = np.random.default_rng(channels).normal(0, .05, (size, channels))
    samples[size // 2, 0] = 1.0
    samples[-1] = -.8
    sf.write(path, samples, 16000, subtype="FLOAT")
    full = loudness.measure(str(path))
    for stereo in (True, False):
        levels = loudness.preview_levels(str(path), stereo=stereo)
        keys = {"integrated_lufs", "lra_lu", "true_peak_dbtp"}
        if stereo:
            keys.update(["correlation", "low_end_correlation"])
        assert levels == {k: full[k] for k in keys}


def test_preview_validates_the_last_sample_and_silence(tmp_path):
    path = tmp_path / "last.wav"
    samples = np.zeros(32101)
    sf.write(path, samples, 16000, subtype="FLOAT")
    assert all(v is None for v in loudness.preview_levels(str(path), stereo=True).values())
    samples[-1] = np.nan
    sf.write(path, samples, 16000, subtype="FLOAT")
    with pytest.raises(ValueError, match="non-finite"):
        loudness.preview_levels(str(path), stereo=False)


@pytest.mark.parametrize("glide", [False, True])
def test_polyblep_matches_modulo_reference(glide):
    phases = np.linspace(-15000, 30000, 11013)
    phases[:9] = np.arange(-4, 5) * 2 * math.pi
    original = phases.copy()
    dt = np.linspace(.001, .45, len(phases)) if glide else .03
    p = (phases * (1.0 / (2 * math.pi))) % 1.0
    y = 2 * p - 1
    t = p / dt
    y -= np.where(p < dt, t + t - t * t - 1.0, 0.0)
    t = (p - 1) / dt
    y -= np.where(p > 1 - dt, t * t + t + t + 1.0, 0.0)
    np.testing.assert_array_equal(flp_preview._polyblep_saw(phases, dt), y)
    np.testing.assert_array_equal(original, phases)


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
@pytest.mark.parametrize("length", [1, 128, 7919, 65539])
def test_mixdown_effects_against_dense_reference(dtype, length):
    from fl_studio_mcp.dnb import mixdown as mix

    x = np.random.default_rng(length).normal(0, .4, (length, 2)).astype(dtype)
    source = x.copy()
    for gap in (1, 113):
        for bounce in (True, False):
            params = {"time_steps": 1, "type": "ping pong" if bounce else "stereo"}
            echo = np.repeat(x.mean(axis=1, keepdims=True), 2, axis=1) if bounce else x
            expected = x * 100.0 / 100.0
            gain = .4
            for n in range(1, 12):
                if gain < .003 or n * gap >= len(x):
                    break
                side = np.array([1., 0.] if n % 2 else [0., 1.]) if bounce else 1.
                expected[n * gap:] += echo[:-n * gap] * gain * side
                gain *= .35
            np.testing.assert_array_equal(mix._delay(x, params, gap / mix.SR), expected)
    for threshold in (-30., -3., 0.):
        knee = mix.db(threshold)
        room = max(1e-6, 1 - knee)
        size = np.abs(x)
        bent = np.where(size > knee, knee + room * np.tanh((size - knee) / room), size)
        expected = np.sign(x) * bent * .942 * 80. / 80.
        np.testing.assert_array_equal(mix._soft_clip(x, {"threshold_db": threshold}), expected)
    hop = mix._BLOCK // 16
    padded = np.pad(x, ((0, -len(x) % hop), (0, 0)))
    expected = np.abs(padded).max(axis=1).reshape(-1, hop).max(axis=1)
    np.testing.assert_array_equal(mix._block_peaks(x, hop), expected)
    np.testing.assert_array_equal(x, source)
