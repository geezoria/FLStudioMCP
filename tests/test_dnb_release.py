"""From a track to the files that go out."""

from __future__ import annotations

from pathlib import Path

import pytest

np = pytest.importorskip("numpy")
pytest.importorskip("scipy")
sf = pytest.importorskip("soundfile")

from fl_studio_mcp import fl_render  # noqa: E402
from fl_studio_mcp.dnb import analysis, dsp, master, project, release  # noqa: E402
from fl_studio_mcp.dnb.spec import load  # noqa: E402

SR = dsp.SR
SPEC = {
    "title": "Out", "bpm": 174, "key": "F minor", "breath_ms": 50,
    "sounds": {"hey": {"voice": "shout"}},
    "patterns": {"drums": {"a": {"kick": "x.........x.....", "snare": "....X.......x..."}}, "sub": {"a": "F1 - - -"},
                 "vocal": {"a": "hey . . ."}},
    "sections": [{"name": "Drop", "bars": 2, "drums": "a", "sub": "a", "vocal": "a"}],
}


def loud_noise(seconds=1.0):
    """Clipped, so that its true peaks are above its samples."""
    return np.clip(np.random.default_rng(1).normal(0.0, 0.9, (round(seconds * SR), 2)), -1.0, 1.0)


def true_peak_db(x):
    return float(dsp.to_db(master.true_peaks(x).max()))


# --- the master ----------------------------------------------------------------------------------


def test_the_true_peaks_are_held_and_the_track_stays_loud():
    x = loud_noise()
    assert true_peak_db(x) > 1.0
    assert -1.3 <= true_peak_db(master.limit(x, -1.0)) <= -0.9


def test_a_single_peak_is_turned_down_and_nothing_else():
    x = np.full((SR, 2), 0.2)
    x[SR // 2] = 1.0
    held = master.limit(x, -6.0)
    assert np.allclose(held[: SR // 2 - 200], 0.2) and held[SR // 2, 0] < 0.55
    # The gain is back after 6 dB at 0.15 dB per millisecond.
    assert np.allclose(held[SR // 2 + round(0.06 * SR):], 0.2, atol=0.001)


def test_a_quiet_mix_comes_up_to_the_ceiling():
    assert true_peak_db(master.limit(loud_noise() * 0.05, -2.0)) == pytest.approx(-2.0, abs=0.01)
    assert not master.limit(np.zeros((1000, 2)), -1.0).any()


def test_the_end_is_trimmed_and_the_wave_centred():
    x = np.concatenate([loud_noise(0.5) * 0.3 + 0.02, np.zeros((3 * SR, 2))])
    done = master.trim(x)
    assert len(done) == pytest.approx(0.8 * SR, abs=10) and abs(float(done[SR // 4:SR // 2].mean())) < 0.01
    with pytest.raises(ValueError, match="silent"):
        master.trim(np.zeros((SR, 2)))


def test_a_file_that_would_come_back_says_why(tmp_path):
    centred = np.repeat(loud_noise(5.0)[:, :1], 2, axis=1)
    centred[-SR // 2:] *= 1e-3
    good = master.write(tmp_path / "good.wav", master.limit(master.trim(centred), -1.0), {"title": "Good"})
    assert master.check(good, -1.0)["wrong"] == []
    with sf.SoundFile(str(good)) as file:
        assert (file.subtype, file.title) == ("PCM_24", "Good")
    left = loud_noise(5.0)[:, 0]
    bad = np.concatenate([np.zeros((SR // 4, 2)), np.stack([left, -left], axis=1) + 0.01])
    wrong = " ".join(master.check(master.write(tmp_path / "bad.wav", np.clip(bad, -1, 1)), -1.0)["wrong"])
    for part in ("true peak", "DC", "in mono", "starts with silence", "cut off"):
        assert part in wrong


# --- hits ------------------------------------------------------------------------------------------


def test_strikes_measure_a_hit_and_the_silence_before_it():
    rng = np.random.default_rng(2)
    x = np.repeat(rng.normal(0.0, 0.02, (SR, 1)), 2, axis=1)
    at = round(0.5 * SR)
    x[at - round(0.05 * SR):at] = 0.0
    x[at:at + round(0.05 * SR)] *= 20.0
    power = analysis.ear_power(x)
    hit, before = analysis.strikes(power, [0.5, 0.99])
    assert hit[0] - before[0] > 40 and np.isnan(hit[1])
    # Times off a grid are a few milliseconds away from the hit.
    late, _ = analysis.strikes(power, [0.512], seek_s=0.02)
    assert late[0] == pytest.approx(hit[0], abs=1.0)


# --- the whole step ---------------------------------------------------------------------------------


@pytest.fixture(scope="module")
def home(tmp_path_factory):
    """A built track; its sounds are rendered once."""
    folder = tmp_path_factory.mktemp("release")
    project.build(load(SPEC), folder, spec=SPEC)
    return folder / "Out"


def names(found):
    return {Path(file["path"]).name for file in found["files"]}


def test_without_fl_every_file_is_there_and_passes(home):
    said = []
    found = release.release(SPEC, home, artist="Somebody", use_fl=False, say=said.append)
    assert names(found) >= {"Out (club).wav", "Out (streaming).wav", "Out (instrumental).wav", "Out - Drums.wav", "Out - Bass.wav", "Out - Vocals.wav"}
    assert "not by FL Studio" in found["note"] and any("stems" in text for text in said)
    facts = {Path(file["path"]).name: file["facts"] for file in found["files"]}
    club, streaming = facts["Out (club).wav"], facts["Out (streaming).wav"]
    assert club["true_peak_dbtp"] <= -0.9 and streaming["true_peak_dbtp"] <= -1.9
    assert club["integrated_lufs"] > streaming["integrated_lufs"] and club["crest_db"] < streaming["crest_db"]
    assert all(Path(file["path"]).is_file() for file in found["files"])
    with sf.SoundFile(str(home / "release" / "Out (club).wav")) as file:
        assert (file.artist, file.comment) == ("Somebody", "174 BPM, F minor")
    assert not list((home / "release").glob("*.flp"))


def test_fl_mixes_when_it_can(home, monkeypatch):
    rendered = []

    def render(flp, out, **_):
        rendered.append(Path(flp).name)
        sf.write(str(out), loud_noise(2.0), SR)
        return {"ok": True}

    monkeypatch.setattr(fl_render, "render", render)
    found = release.release(SPEC, home, stems=False)
    assert rendered == ["Out (club).flp", "Out (streaming).flp", "Out (instrumental).flp"] and "note" not in found
    assert {file["mixed_by"] for file in found["files"]} == {"FL Studio"}
    assert not list((home / "release").glob("*render*"))


def test_an_open_fl_is_not_waited_for(home, monkeypatch):
    calls = []
    monkeypatch.setattr(fl_render, "render", lambda *a, **k: calls.append(1) or {"ok": False, "error": "FL Studio is already running"})
    found = release.release(SPEC, home, stems=False)
    assert len(calls) == 1 and "already running" in found["note"]
    with pytest.raises(ValueError, match="already running"):
        release.release(SPEC, home, use_fl=True)


def test_a_project_changed_in_fl_is_released_as_it_is(tmp_path, monkeypatch):
    project.build(load(SPEC), tmp_path, spec=SPEC)
    flp = tmp_path / "Out" / "Out.flp"
    flp.write_bytes(flp.read_bytes() + b"\0")
    rendered = []

    def render(path, out, **_):
        rendered.append(Path(path))
        sf.write(str(out), loud_noise(2.0), SR)
        return {"ok": True}

    monkeypatch.setattr(fl_render, "render", render)
    found = release.release(SPEC, tmp_path / "Out")
    assert rendered == [flp] and names(found) == {"Out (club).wav", "Out (streaming).wav"} and "outside the spec" in found["note"]


def test_changes_made_in_fl_need_fl(tmp_path, monkeypatch):
    project.build(load(SPEC), tmp_path, spec=SPEC)
    flp = tmp_path / "Out" / "Out.flp"
    flp.write_bytes(flp.read_bytes() + b"\0")
    monkeypatch.setattr(fl_render, "render", lambda *a, **k: {"ok": False, "error": "FL Studio is already running"})
    with pytest.raises(ValueError, match="already running.*export the mix"):
        release.release(SPEC, tmp_path / "Out")


def test_a_mix_exported_from_fl_is_mastered(home, tmp_path):
    sf.write(str(tmp_path / "mine.wav"), loud_noise(2.0), 48000)
    found = release.release(SPEC, home, mix=tmp_path / "mine.wav")
    assert {file["mixed_by"] for file in found["files"]} == {"your export"} and found["files"][0]["facts"]["length_s"] == pytest.approx(1.8, abs=0.3)
