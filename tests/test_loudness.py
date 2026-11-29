"""Synthetic reference signals with known channel power and phase."""
import json
import math

import numpy as np
import pytest

sf = pytest.importorskip("soundfile")
pytest.importorskip("scipy")
from fl_studio_mcp import loudness


def tone(tmp_path, hz=1000, seconds=4, rate=48000, level=-18, right=1, name="tone.wav"):
    time = np.arange(round(seconds*rate)) / rate
    x = 10**(level/20) * np.sin(2*math.pi*hz*time)
    signal = x if right is None else np.column_stack((x, right*x))
    path = tmp_path / name
    sf.write(path, signal, rate, subtype="FLOAT")
    return path


@pytest.mark.parametrize("rate", [44100, 48000, 96000])
def test_bs1770_reference_sine(tmp_path, rate):
    # A dual-mono sine's two channel powers cancel the -3.01 dB peak/RMS offset.
    data = loudness.measure(tone(tmp_path, rate=rate))
    for field in ("integrated_lufs", "short_term_max_lufs", "momentary_max_lufs"):
        assert data[field] == pytest.approx(-18, abs=0.12)
    assert data["crest_db"] == pytest.approx(3.01, abs=.02)
    assert data["correlation"] == pytest.approx(1)
    assert data["width_side_mid"] == pytest.approx(0, abs=1e-7)
    mono = loudness.measure(tone(tmp_path, rate=rate, right=None))
    assert data["integrated_lufs"] - mono["integrated_lufs"] == pytest.approx(3.0103, abs=.005)


@pytest.mark.parametrize("hz,band", [(40, "Sub"), (120, "Bass"), (370, "Low-Mid"),
                                      (1000, "Mid"), (3500, "High-Mid"), (10000, "Air")])
def test_spectrum_and_inverted_stereo(tmp_path, hz, band):
    d = loudness.measure(tone(tmp_path, hz=hz, right=-1))
    assert max(d["bands"], key=lambda k: d["bands"][k]["rms_dbfs"]) == band
    assert d["bands"][band]["relative_db"] == pytest.approx(0, abs=.05)
    assert d["correlation"] == pytest.approx(-1)
    assert d["low_end_correlation"] == pytest.approx(-1)
    assert "polarity" in " ".join(loudness.report(tone(tmp_path, hz=hz, right=-1))["flags"])


def test_true_peak_above_samples(tmp_path):
    t = np.arange(48000)
    path = tmp_path/"isp.wav"
    sf.write(path, .99*np.sin(np.pi*t/2 + np.pi/4), 48000, subtype="FLOAT")
    d = loudness.measure(path)
    assert d["true_peak_dbtp"] > d["sample_peak_dbfs"] + 2.8
    assert any("True peak" in f for f in loudness.report(path)["flags"])


def test_gates_lra_and_json_silence(tmp_path):
    path = tmp_path/"range.wav"
    data = np.sin(np.arange(48000*72)*(2*np.pi*1000/48000))
    for chunk, gain in zip(np.array_split(data, 3), [-90, -32, -15]):
        chunk *= 10**(gain/20)
    sf.write(path, data, 48000, subtype="FLOAT")
    d = loudness.measure(path)
    assert d["lra_lu"] == pytest.approx(17, abs=.15)
    # Both foreground levels survive the absolute gate; only the loud section
    # survives the relative integrated gate.
    assert d["integrated_lufs"] == pytest.approx(-18.01, abs=.2)
    sf.write(path, np.zeros(4000), 44100)
    silent = loudness.measure(path)
    assert silent["integrated_lufs"] is silent["short_term_max_lufs"] is silent["true_peak_dbtp"] is None
    json.dumps(silent, allow_nan=False)


def test_reference_uses_relative_tone_independent_of_level(tmp_path):
    mix = tone(tmp_path, level=-12)
    ref = tone(tmp_path, name="ref.wav", level=-18)
    result = loudness.compare(mix, ref)
    assert result["deltas"]["integrated_lufs"] == pytest.approx(6, abs=.02)
    assert result["bands"]["Mid"]["relative_db"] == pytest.approx(0, abs=.01)
    assert result["bands"]["Mid"]["rms_dbfs"] == pytest.approx(6, abs=.01)
    ref = tone(tmp_path, name="ref.wav", hz=350)
    result = loudness.compare(mix, ref)
    assert any("350 Hz" in msg for msg in result["suggestions"])


@pytest.mark.parametrize("fmt", ["FLAC", "OGG", "MP3"])
def test_decodes_compressed_formats(tmp_path, fmt):
    if fmt not in sf.available_formats():
        pytest.skip(f"libsndfile lacks {fmt}")
    path = tmp_path/("signal."+fmt.lower())
    sf.write(path, np.sin(np.arange(48000)*.1)*.1, 48000, format=fmt)
    assert loudness.measure(path)["integrated_lufs"] < -10


def test_short_trailing_block_handles_true_peak_slice(tmp_path):
    # 2 seconds (blocksize) + 10 trailing samples at 44.1 kHz
    rate = 44100
    n = round(rate / 10) * 20 + 10
    path = tmp_path / "trailing.wav"
    sf.write(path, 0.25 * np.sin(2 * math.pi * 1000 * np.arange(n) / rate), rate, subtype="FLOAT")
    d = loudness.measure(path)
    assert d["true_peak_dbtp"] is not None and d["seconds"] == pytest.approx(n / rate)
