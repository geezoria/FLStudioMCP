"""From a track to the files that go out."""

from __future__ import annotations

import os
from pathlib import Path

import pytest

np = pytest.importorskip("numpy")
pytest.importorskip("scipy")
sf = pytest.importorskip("soundfile")

from fl_studio_mcp import fl_render  # noqa: E402
from fl_studio_mcp.dnb import analysis, dsp, master, project, release  # noqa: E402
from fl_studio_mcp.dnb.spec import load  # noqa: E402

@pytest.mark.parametrize("channels", [None, 1, 2, 6])
def test_true_peaks_match_unsplit_oversampling_at_chunk_edges(monkeypatch, channels):
    monkeypatch.setattr(master, "_CHUNK", 257)
    rng = np.random.default_rng(952)
    for size in (1, 257, 258, 1539):
        x = rng.standard_normal((size, channels or 1)).astype(np.float32)
        x[::257] = -3.0
        fine = dsp.signal.resample_poly(x, 4, 1, axis=0)
        expected = np.maximum(np.abs(x).max(axis=1), np.abs(fine).max(axis=1).reshape(-1, 4).max(axis=1))
        original = x.copy()
        actual = master.true_peaks(x if channels else x[:, 0])
        np.testing.assert_array_equal(actual, expected)
        np.testing.assert_array_equal(x, original)
        assert actual.dtype == np.float32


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


def test_master_handles_mono_silence_and_rejects_non_finite(tmp_path):
    # 1D mono works through true_peaks, limit, trim, write, check.
    t = np.arange(SR) / SR
    mono = (0.5 * np.sin(2 * np.pi * 220 * t) * np.minimum(1.0, (1.0 - t) * 5)).astype(float)
    trimmed = master.trim(mono)
    limited = master.limit(trimmed, -1.0)
    assert limited.ndim == 1 and true_peak_db(limited) <= -0.9
    mono_wav = master.write(tmp_path / "mono.wav", limited)
    assert master.check(mono_wav, -1.0)["facts"]["true_peak_dbtp"] <= -0.9

    # Silent WAV does not crash master.check with TypeError.
    silent = master.write(tmp_path / "silent.wav", np.zeros((SR, 2)))
    checked = master.check(silent, -1.0)
    assert "silent" in " ".join(checked["wrong"])

    # Non-finite audio and ceiling are rejected.
    bad = np.ones((100, 2))
    bad[10, 0] = np.nan
    with pytest.raises(ValueError, match="non-finite"):
        master.limit(bad, -1.0)
    with pytest.raises(ValueError, match="non-finite"):
        master.trim(bad)
    with pytest.raises(ValueError, match="finite number"):
        master.limit(np.ones((100, 2)) * 0.2, float("nan"))


def test_release_failed_run_leaves_existing_release_untouched(tmp_path, monkeypatch):
    folder = tmp_path / "Out"
    project.build(load(SPEC), tmp_path, spec=SPEC)
    first = release.release(SPEC, folder, stems=False, use_fl=False)
    sentinel = folder / "release" / "Out (club).wav"
    before = sentinel.read_bytes()

    calls = [0]
    real_write = master.write

    def fail_on_second(path, x, tags=None):
        calls[0] += 1
        if calls[0] == 2:
            raise OSError("disk full")
        return real_write(path, x, tags)

    monkeypatch.setattr(master, "write", fail_on_second)
    with pytest.raises(OSError, match="disk full"):
        release.release(SPEC, folder, stems=False, use_fl=False)
    assert sentinel.read_bytes() == before and first["ok"]
    assert not list(folder.glob(".release-*"))


def test_release_stems_never_clip_and_sum_to_mix(tmp_path, monkeypatch):
    from fl_studio_mcp.dnb.mixdown import Mixdown

    spec = {**SPEC, "title": "SumCheck", "master": {"drive_db": -23.0}}
    project.build(load(spec), tmp_path, spec=spec)
    found = release.release(spec, tmp_path / "SumCheck", stems=True, use_fl=False)
    stems = [dsp.read_audio(f["path"]) for f in found["files"] if "stem," in f["what"]]
    assert len(stems) >= 2
    assert all(float(np.abs(s).max()) <= dsp.db(-2.9) for s in stems)
    # Streaming at drive_db=-23 clamps to -24 instead of raising ValueError.
    assert any("(streaming).wav" in f["path"] for f in found["files"])

    # Phase-cancelling stems where each stem peaks higher than the summed mix must stay unclipped and sum back to the mix.
    t = np.arange(SR // 2) / SR
    wave = np.repeat(np.sin(2 * np.pi * 100 * t)[:, None], 2, axis=1)
    drums_a, bass_a = wave * 1.5, -wave * 1.4
    summed = drums_a + bass_a
    monkeypatch.setattr(release, "mixdown", lambda *_a, **_k: Mixdown(summed, {"Drums": drums_a, "Bass": bass_a}))
    maker = release._Maker(load(spec), spec, tmp_path / "SumCheck", tmp_path / "stems_out", False, lambda _: None, None)
    written = maker.stems("SumCheck")
    loaded = [dsp.read_audio(f["path"]) for f in written]
    assert len(loaded) == 2
    assert max(float(np.abs(x).max()) for x in loaded) <= dsp.db(-2.95)
    expected_gain = dsp.db(release._STEM_PEAK_DB) / 1.5
    assert np.allclose(loaded[0] + loaded[1], summed * expected_gain, atol=1e-4)


def test_release_vocal_only_skips_empty_instrumental_and_respects_cancel(tmp_path):
    import threading

    vocal_only = {
        "title": "VoxOnly", "bpm": 174, "key": "F minor",
        "sounds": {"hey": {"voice": "shout"}},
        "patterns": {"vocal": {"a": "hey . . ."}},
        "sections": [{"name": "Drop", "bars": 2, "vocal": "a"}],
    }
    home = tmp_path / "VoxOnly"
    found = release.release(vocal_only, home, stems=False, use_fl=False)
    assert not any("instrumental" in f["path"] for f in found["files"])

    stop = threading.Event()
    stop.set()
    with pytest.raises(RuntimeError, match="cancelled"):
        release.release(vocal_only, tmp_path / "Cancelled", stems=False, use_fl=False, cancel=stop)
    assert not (tmp_path / "Cancelled" / "release").exists()


def test_release_replaces_only_its_own_files(tmp_path, monkeypatch):
    home = tmp_path / "Out"
    folder = home / "release"
    (folder / "stems").mkdir(parents=True)
    for name in ("cover.jpg", "Out (instrumental).wav", "stems/Out - Vocals.wav", "stems/mine.wav", "Out (club).wav"):
        (folder / name).write_bytes(b"old")
    real = os.replace

    def busy(source, target):
        if Path(target) == folder / "Out (club).wav":
            raise PermissionError(13, "a player has it open", str(target))
        real(source, target)

    monkeypatch.setattr(os, "replace", busy)
    spec = {**SPEC, "sections": [{"name": "Drop", "bars": 2, "drums": "a", "sub": "a"}]}
    found = release.release(spec, home, stems=True, use_fl=False)
    assert (folder / "cover.jpg").read_bytes() == (folder / "stems" / "mine.wav").read_bytes() == b"old"
    assert not (folder / "Out (instrumental).wav").exists() and not (folder / "stems" / "Out - Vocals.wav").exists()
    paths = [Path(entry["path"]) for entry in found["files"]]
    assert folder / "Out (club) 2.wav" in paths and all(path.stat().st_size > 1000 for path in paths)
    assert not list(home.glob(".release-*"))


def test_release_cancelled_fl_render_never_falls_back_to_mixdown(tmp_path, monkeypatch):
    from fl_studio_mcp import fl_render
    from fl_studio_mcp.job_manager import JobCancelledError
    from fl_studio_mcp.tools.dnb import _CancelFlag

    cancelled = [False]
    mixed = []

    def check():
        if cancelled[0]:
            raise JobCancelledError("stopped")

    def fake_render(flp, wav, *, cancel_event=None, **_kw):
        cancelled[0] = True
        return {"ok": False, "cancelled": True, "error": "Render cancelled"}

    monkeypatch.setattr(fl_render, "render", fake_render)
    monkeypatch.setattr(release, "mixdown", lambda *_a, **_k: mixed.append(True))
    with pytest.raises(JobCancelledError, match="stopped"):
        release.release(SPEC, tmp_path / "Out", stems=False, cancel=_CancelFlag(check))
    assert not mixed and not (tmp_path / "Out" / "release").exists()
