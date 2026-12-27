"""What `dnb/song.py` makes of a finished song, and the beats, chords and weights under it (`beats`, `chords`, `models`)."""

from __future__ import annotations

import dataclasses
import hashlib
import io
import pickle
import zipfile

import pytest

np = pytest.importorskip("numpy")
signal = pytest.importorskip("scipy.signal")
sf = pytest.importorskip("soundfile")

from test_dnb_listen import RATE, hum  # noqa: E402

from fl_studio_mcp.dnb import beats, chords, listen, models, song, theme, unmix  # noqa: E402
from fl_studio_mcp.dnb.beats import Count  # noqa: E402

# Where this computer keeps the networks, before the tests are kept away from them.
REAL = unmix.models_dir()


CHORDS = {"Am": (57, 60, 64), "F": (53, 57, 60), "C": (48, 55, 64), "G": (55, 59, 62)}


@pytest.fixture(scope="module")
def pop():
    """Sixteen bars at 120 BPM: Am F C G over and over, a band with drums, a voice in the bars 5-12."""
    beat = 0.5
    x = np.zeros(round((16 * 4 * beat + 0.5) * listen.RATE))
    noise = np.random.default_rng(5)

    def put(at_s, sound):
        at = round(at_s * listen.RATE)
        x[at:at + len(sound)] += sound[:len(x) - at]

    def tone(midi, length_s, decay, partials=5):
        t = np.arange(round(length_s * listen.RATE)) / listen.RATE
        hz = 440 * 2 ** ((midi - 69) / 12)
        return sum(0.5 ** k * np.sin(2 * np.pi * hz * (k + 1) * t) for k in range(partials)) * np.exp(-t / decay) * np.minimum(1, t / 0.005)

    for bar in range(16):
        name = list(CHORDS)[bar % 4]
        for place in range(4):
            at = (bar * 4 + place) * beat
            put(at, 0.12 * tone(CHORDS[name][0] - 12, beat, 0.4))
            for midi in CHORDS[name]:
                put(at, 0.05 * tone(midi, beat, 0.5))
            t = np.arange(round(0.12 * listen.RATE)) / listen.RATE
            drum = np.sin(2 * np.pi * 55 * t) * np.exp(-t / 0.05) if place % 2 == 0 else 0.5 * noise.standard_normal(len(t)) * np.exp(-t / 0.03)
            put(at, 0.4 * drum)
            for half in (0, 0.5):
                put(at + half * beat, 0.04 * np.diff(noise.standard_normal(600), prepend=0) * np.exp(-np.arange(600) / 150))
    tune = [(0, 4, 69), (4, 4, 72), (8, 8, 76), (16, 4, 77), (20, 4, 76), (24, 8, 72), (32, 8, 67), (40, 8, 72), (48, 8, 71), (56, 8, 74)]
    voice = np.zeros_like(x)
    for turn in (1, 2):
        sung = hum(tune, beat / 4, before_s=0.0, after_s=0.0)
        sung = signal.resample_poly(sung, listen.RATE, RATE)
        at = round(turn * 8 * beat * 2 * listen.RATE)
        voice[at:at + len(sung)] += sung
    return x + voice, voice, tune


def test_a_song_is_written_down(pop):
    mix, voice, tune = pop
    sheet = song.written(song.listened(mix, {"vocals": voice}))
    assert sheet["beats"] == 4 and sheet["short"] == [] and sheet["bpm"] == pytest.approx(120, abs=0.5) and sheet["key"] in ("A minor", "C major") and 16 <= sheet["bars"] <= 17
    assert sheet["bar_s"][4] == pytest.approx(8.0, abs=0.05)
    assert sheet["chords"][16:32:4] == ["Am", "F", "C", "G"]
    part = song.part(sheet, 4, 4)
    assert part["kind"] == "song" and part["key"] == "A minor" and part["chords"] == ["Am", "F", "C", "G"]
    # A bar of a song at 120 is two bars of a track at 174, or one: whichever is closer to its tempo.
    wide = part["bars"] // 4
    want = {(step * wide, midi % 12) for step, _, midi in tune}
    got = {(note["step"], note["midi"] % 12) for note in part["notes"]}
    assert len(want & got) >= 9
    brought = theme.read(theme.of_take(part))
    assert [chord.title for chord in brought.chords] == ["Am", "F", "C", "G"] and brought.melody


def test_the_voice_is_found_in_the_mix_too(pop):
    mix, _, tune = pop
    sheet = song.written(song.listened(mix))
    got = {(note["step"] - 64, note["midi"] % 12) for note in sheet["notes"]}
    assert len({(step, midi % 12) for step, _, midi in tune} & got) >= 7


def test_the_strongest_part_of_a_song_comes_first():
    notes = [{"step": 16 * bar, "length": 12, "midi": 60 + bar % 8, "sure": 1.0} for bar in (*range(8, 16), *range(24, 32))]
    sheet = {"bpm": 174.0, "key": "C major", "key_sure": 1.0, "cents_off": 0, "bars": 32, "bar_s": [1.38 * i for i in range(32)],
             "level_db": [-20.0] * 8 + [-10.0] * 8 + [-20.0] * 8 + [-10.0] * 8, "chords": (["C"] * 4 + ["G"] * 4) * 16, "notes": notes}
    best = song.highlights(sheet)
    assert {best[0]["bar"], best[1]["bar"]} == {8, 24} and best[0]["times"] == 2
    assert song.sizes(sheet) == [1, 2, 4, 8, 16] and song.sizes({**sheet, "bpm": 87.0}) == [1, 2, 4, 8]
    with pytest.raises(ValueError, match="bars 1 to 32, got 41"):
        song.part(sheet, 40)
    with pytest.raises(ValueError, match="take 1, 2, 4, 8, 16 bars"):
        song.part(sheet, 0, 3)
    empty = song.part({**sheet, "notes": []}, 0, 8)
    assert empty["notes"] == [] and "melody" not in theme.of_take(empty)


def test_a_silent_song_is_refused(tmp_path):
    sf.write(tmp_path / "quiet.wav", np.zeros(6 * RATE), RATE)
    with pytest.raises(ValueError, match="silent or shorter"):
        song.read(tmp_path / "quiet.wav")


# --- beats and bars -----------------------------------------------------------------------------


def said(at_s, ones, length_s, sure=6.0):
    """What the beat model says of beats at `at_s`, of which those in `ones` start a bar."""
    frames = np.arange(round(length_s * beats.FPS) + 1)
    out = np.full((len(frames), 2), -8.0)
    for i, at in enumerate(at_s):
        peak = sure - 3.0 * (frames - at * beats.FPS) ** 2
        out[:, 0] = np.maximum(out[:, 0], peak)
        if i in ones:
            out[:, 1] = np.maximum(out[:, 1], peak)
    return out


@pytest.mark.parametrize("per", [3, 4])
def test_beats_and_bars_are_counted(per):
    at = 0.4 + 0.47 * np.arange(48)
    found = beats.count(said(at, range(1, 48, per), 24))
    assert found.beats == per and found.seconds == pytest.approx(at, abs=0.004)
    assert found.places.tolist() == [(i - 1) % per for i in range(48)]


def test_a_bar_that_is_cut_short_moves_the_ones_after_it():
    ones = [0, 4, 8, 12, 14, 18, 22, 26, 30, 34]
    found = beats.count(said(0.3 + 0.5 * np.arange(38), ones, 20))
    assert np.flatnonzero(found.places == 0).tolist() == ones


def test_beats_nobody_plays_are_filled_in():
    at = 0.5 * np.arange(40)
    found = beats.count(said([t for i, t in enumerate(at) if i not in (9, 10, 25)], [], 20))
    assert found.seconds == pytest.approx(at, abs=0.004)


@pytest.mark.parametrize("odd", ["double", "half"])
def test_a_song_goes_at_one_pace(odd):
    """The network may count some bars twice as fast as the rest, or half as fast."""
    at = 0.5 * np.arange(64)
    part = np.arange(8, 16, 0.25) if odd == "double" else np.arange(8, 16, 1.0)
    heard = np.concatenate([at[at < 8], part, at[at >= 16]])
    found = beats.count(said(heard, [], 32))
    assert found.seconds == pytest.approx(at, abs=0.03)


def test_a_wrong_count_is_corrected():
    at = 0.5 * np.arange(48)
    heard = said(at, range(0, 48, 4), 24)
    bpm = [60 / np.median(np.diff(beats.count(heard, Count(tempo=tempo)).seconds)) for tempo in (-1, 0, 1)]
    assert bpm == pytest.approx([60, 120, 240], rel=0.01)
    assert beats.count(heard, Count(tempo=-1)).places[0] % 2 == 0
    ones = {shift: int(np.flatnonzero(beats.count(heard, Count(shift=shift)).places == 0)[1]) % 4 for shift in (-1, 0, 1, 2, 5)}
    assert ones == {-1: 3, 0: 0, 1: 1, 2: 2, 5: 1}
    assert beats.count(heard, Count(beats=3)).beats == 3
    for wrong in ({"beats": 5}, {"tempo": 2}, {"shift": 0.5}):
        with pytest.raises(ValueError):
            Count(**wrong)


def test_silence_has_no_beat():
    with pytest.raises(ValueError, match="no steady beat"):
        beats.count(np.full((1000, 2), -9.0))


def test_a_song_in_three_with_a_short_bar(pop):
    """Beats at 0.5 s in 3/4; the bar from 9 s on has only one beat."""
    ones = [*range(0, 21, 3), *range(19, 64, 3)]
    heard = dataclasses.replace(song.listened(pop[0]), beats=said(0.5 * np.arange(64), ones, 32), sung=[listen.Sung(10.0, 10.4, 60.0, 0.9, 0.0)])
    sheet = song.written(heard)
    assert (sheet["beats"], sheet["bpm"], sheet["short"]) == (3, 120, [[6, 1]])
    assert sheet["bar_s"][5:9] == pytest.approx([7.5, 9.0, 9.5, 11.0], abs=0.02) and len(sheet["chords"]) == 3 * sheet["bars"]
    # The second beat of the eighth bar, whose 16 steps are three beats long.
    assert sheet["notes"][0]["step"] == 7 * 16 + 5
    # A bar of three beats at 120 is as long as one of four at 160: one bar of a track at 174.
    assert song.part(sheet, 0, 8)["bars"] == 8 and len(song.part(sheet, 0, 8)["chords"]) in (1, 2, 4, 8, 16)
    assert not any(best["bar"] <= 6 < best["bar"] + best["bars"] for best in song.highlights(sheet, 4)[:1])


def test_the_pieces_a_network_hears_meet_without_a_seam(monkeypatch):
    noise = np.random.default_rng(3).standard_normal(70 * listen.RATE)
    monkeypatch.setattr(beats.MODEL, "_net", lambda picture: picture[:, :2].copy())
    assert np.array_equal(beats.hear(noise), beats._picture(noise)[:, :2])
    assert len(beats.hear(noise[:2 * listen.RATE])) == 101
    monkeypatch.setattr(chords.MODEL, "_net", lambda pictures: pictures[..., :25])
    assert np.array_equal(chords.hear(noise), chords._picture(noise)[:, :25])


# --- chords and key -----------------------------------------------------------------------------


def test_every_quarter_tone_has_its_place_in_the_picture():
    t = np.arange(2 * listen.RATE) / listen.RATE
    for midi in (33, 57, 69, 88):
        picture = chords._picture(np.sin(2 * np.pi * 440 * 2 ** ((midi - 69) / 12) * t))
        assert picture[10].argmax() == 2 * (midi - 24)


def fifths(*roots):
    """Pitch classes of bare fifths, four beats each, which leave open whether a chord is major or minor."""
    out = np.full((4 * len(roots), 12), 0.02)
    for i, root in enumerate(roots):
        out[4 * i:4 * i + 4, [root, (root + 7) % 12]] = 1.0
    return out


def named(path):
    return [song.chord_name(chord) for chord in path[::4]]


def test_a_known_key_decides_what_the_notes_leave_open():
    chroma, change = fifths(9, 5, 0, 7), np.full(16, 0.5)
    assert (named(song._harmony(chroma, chroma, change, key="A minor")[0]), song._harmony(chroma, chroma, change, key="A minor")[1:]) == (["Am", "F", "C", "G"], ("A minor", 1.0))
    assert named(song._harmony(chroma, chroma, change, key="Bb major")[0])[1] == "F"
    assert named(song._harmony(chroma, chroma, change, key="F minor")[0])[1:3] == ["Fm", "Cm"]


def test_the_network_and_the_notes_decide_together():
    chroma, change = fifths(9, 5, 0, 7), np.full(16, 0.5)
    heard = np.full((16, 25), -9.0)
    for i, chord in enumerate((18, 11, 1, 14)):  # A, Fm, Cm, G
        heard[4 * i:4 * i + 4, chord] = -0.1
    path, key, sure = song._harmony(chroma, chroma, change, heard)
    assert named(path) == ["A", "Fm", "Cm", "G"] and key.split()[1] in ("major", "minor") and 0 < sure <= 1


def test_a_corrected_key_only_changes_the_chords(pop):
    heard = song.listened(pop[0])
    sheet, other = song.written(heard), song.written(heard, {"key": "Bbm"})
    assert (other["key"], other["key_sure"]) == ("A# minor", 1.0) and other["bar_s"] == sheet["bar_s"]
    moved = song.written(heard, {"key": None, "shift": 1})
    assert moved["key"] == sheet["key"] and (moved["bar_s"][1] - sheet["bar_s"][1]) % 2.0 == pytest.approx(0.5, abs=0.02)
    for wrong in ({"key": "H"}, {"beats": 7}):
        with pytest.raises(ValueError):
            song.written(heard, wrong)
    with pytest.raises(TypeError):
        song.written(heard, {"meter": 3})


# --- the weights --------------------------------------------------------------------------------

# A tensor of 2 x 2 from the second number of block 0 on, as torch pickles it.
TENSOR = b"ctorch._utils\n_rebuild_tensor_v2\n((S'storage'\nctorch\nFloatStorage\nS'0'\nS'cpu'\nI5\ntQI1\n(I2\nI2\nt(I2\nI1\ntI00\nNtR."
NUMBERS = np.arange(5, dtype="<f4")


def packed(pickled):
    """What torch saves today: a zip with a pickle and a file for every block of numbers."""
    file = io.BytesIO()
    with zipfile.ZipFile(file, "w") as out:
        # Expected and downloaded archives are built separately. ZipInfo uses a
        # fixed timestamp even when the two writes straddle a ZIP clock tick.
        out.writestr(zipfile.ZipInfo("small/data.pkl"), pickled)
        out.writestr(zipfile.ZipInfo("small/data/0"), NUMBERS.tobytes())
    return file.getvalue()


def test_packed_model_bytes_are_independent_of_wall_clock(monkeypatch):
    monkeypatch.setattr("time.time", lambda: 1_750_000_000)
    first = packed(TENSOR)
    monkeypatch.setattr("time.time", lambda: 1_750_000_002)
    assert packed(TENSOR) == first


def in_a_row(pickled):
    """What it saved before version 1.6."""
    head = b"".join(pickle.dumps(part, 2) for part in (119547037146038801333356, 1001, {"little_endian": True}))
    return head + pickled + pickle.dumps(["0"], 2) + (5).to_bytes(8, "little") + NUMBERS.tobytes()


class Harmful:
    def __reduce__(self):
        import os

        return os.system, ("echo harm",)


@pytest.mark.parametrize("saved", [packed, in_a_row])
def test_weights_are_read_without_torch_and_nothing_else_is(saved):
    assert models.read(saved(TENSOR)).tolist() == [[1, 2], [3, 4]]
    for harm in (pickle.dumps(Harmful(), 2), pickle.dumps(eval, 2), b"cposix\nsystem\n(S'echo harm'\ntR."):
        with pytest.raises(pickle.UnpicklingError, match="asks for"):
            models.read(saved(harm))


def test_a_model_is_fetched_once_and_only_as_it_was(tmp_path, monkeypatch):
    asked, stages = [], []
    monkeypatch.setattr(unmix, "models_dir", lambda: tmp_path / "models")
    monkeypatch.setattr(models.urllib.request.OpenerDirector, "open", lambda self, url, timeout: asked.append(url) or io.BytesIO(packed(TENSOR)))
    good = models.Model("the model, 1 kB", "https://example.org/a", hashlib.sha256(packed(TENSOR)).hexdigest(), "a.pt", lambda saved: saved.sum())
    assert good.net(stages.append) == 10 and good.net(stages.append) == 10 and stages == ["getting the model, 1 kB, once"] and len(asked) == 1
    again = dataclasses.replace(good, _net=None)
    assert again.net(stages.append) == 10 and len(asked) == 1
    other = models.Model("another", "https://example.org/b", "0" * 64, "b.pt", lambda saved: saved)
    assert other.net() is None and [file.name for file in (tmp_path / "models").iterdir()] == ["a.pt"]


def test_songs_are_read_without_the_models(tmp_path):
    assert beats.MODEL.net() is None and chords.MODEL.net() is None and beats.hear(np.zeros(listen.RATE)) is None


def test_cached_model_hash_is_verified_before_loading(tmp_path, monkeypatch):
    monkeypatch.setattr(unmix, "models_dir", lambda: tmp_path / "models")
    cached = tmp_path / "models" / "a.pt"
    cached.parent.mkdir(parents=True)
    cached.write_bytes(packed(TENSOR))
    built = []
    # Corrupt the cached file on disk: it must be rejected before read/build, with no network call.
    cached.write_bytes(packed(TENSOR) + b"tampered")
    called = []
    monkeypatch.setattr(models.urllib.request.OpenerDirector, "open", lambda self, url, timeout: called.append(url) or io.BytesIO(packed(TENSOR)))
    model = models.Model("tampered", "https://example.org/a", hashlib.sha256(packed(TENSOR)).hexdigest(), "a.pt", lambda saved: built.append(saved) or 1)
    assert model.net() is None and not built and not called


def test_model_download_requires_https_and_handles_stream_errors(tmp_path, monkeypatch):
    import http.client

    monkeypatch.setattr(unmix, "models_dir", lambda: tmp_path / "models")
    asked = []
    monkeypatch.setattr(models.urllib.request.OpenerDirector, "open", lambda self, url, timeout: asked.append(url) or io.BytesIO(packed(TENSOR)))
    for bad_url in ("http://example.org/a", "file:///etc/passwd", "ftp://example.org/a"):
        m = models.Model("bad", bad_url, hashlib.sha256(packed(TENSOR)).hexdigest(), "bad.pt", lambda s: s)
        assert m.net() is None
    assert not asked

    # Redirect to non-https is rejected too.
    with pytest.raises(ValueError, match="non-https"):
        models._HttpsOnlyRedirectHandler().redirect_request(None, None, 302, "Found", {}, "http://example.org/downgraded")

    # Mid-stream IncompleteRead is caught cleanly (it is not an OSError) and leaves no .part file.
    class Dropping:
        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

        def read(self, n=-1):
            raise http.client.IncompleteRead(b"partial")

    monkeypatch.setattr(models.urllib.request.OpenerDirector, "open", lambda self, url, timeout: Dropping())
    m2 = models.Model("drop", "https://example.org/b", "0" * 64, "d.pt", lambda s: s)
    assert m2.net() is None and not list((tmp_path / "models").glob("*"))


def test_concurrent_model_loads_fetch_once(tmp_path, monkeypatch):
    import threading
    from concurrent.futures import ThreadPoolExecutor

    monkeypatch.setattr(unmix, "models_dir", lambda: tmp_path / "models")
    data = packed(TENSOR)
    hits = []
    lock = threading.Lock()

    def fake_open(self, url, timeout):
        with lock:
            hits.append(url)
        return io.BytesIO(data)

    monkeypatch.setattr(models.urllib.request.OpenerDirector, "open", fake_open)
    sha = hashlib.sha256(data).hexdigest()
    # Two separate Model instances pointing at the same file simulate concurrent callers.
    instances = [models.Model("m", "https://example.org/m", sha, "shared.pt", lambda s: float(s.sum())) for _ in range(4)]
    with ThreadPoolExecutor(4) as pool:
        results = list(pool.map(lambda m: m.net(), instances))
    assert results == [10.0] * 4 and len(hits) == 1
    assert [p.name for p in (tmp_path / "models").iterdir()] == ["shared.pt"]


def test_models_read_rejects_unsafe_pickles_and_truncated_files():
    # Object dtype, arbitrary codecs, path-traversal persistent key, out-of-bounds tensor shape.
    bad_pickles = [
        b"cnumpy\ndtype\n(S'O'\ntR.",
        b"c_codecs\nencode\n(S'hello'\nS'rot_13'\ntR.",
        b"ctorch._utils\n_rebuild_tensor_v2\n((S'storage'\nctorch\nFloatStorage\nS'../0'\nS'cpu'\nI5\ntQI0\n(I2\nI2\nt(I2\nI1\ntI00\nNtR.",
        b"ctorch._utils\n_rebuild_tensor_v2\n((S'storage'\nctorch\nFloatStorage\nS'0'\nS'cpu'\nI5\ntQI4\n(I2\nI2\nt(I2\nI1\ntI00\nNtR.",
    ]
    for payload in bad_pickles:
        with pytest.raises(pickle.UnpicklingError):
            models.read(packed(payload))

    # Truncated old-format file with huge storage count fails with ValueError, not OverflowError/OOM.
    head = b"".join(pickle.dumps(part, 2) for part in (119547037146038801333356, 1001, {"little_endian": True}))
    huge = head + TENSOR + pickle.dumps(["0"], 2) + (10**15).to_bytes(8, "little")
    with pytest.raises(ValueError, match="truncated"):
        models.read(huge)


def test_beats_count_rejects_bools_and_silence_across_tempo_modes():
    for wrong in ({"beats": True}, {"tempo": True}, {"shift": False}):
        with pytest.raises(ValueError):
            Count(**wrong)
    silent = np.full((500, 2), -9.0)
    for tempo in (-1, 0, 1):
        with pytest.raises(ValueError, match="no steady beat"):
            beats.count(silent, Count(tempo=tempo))
    with pytest.raises(ValueError, match="no steady beat"):
        beats.count(np.empty((0, 2)))
    with pytest.raises(ValueError, match="no steady beat"):
        beats.count(np.full((100, 2), np.nan))


def test_beats_and_chords_hear_edge_inputs(monkeypatch):
    monkeypatch.setattr(beats.MODEL, "_net", lambda picture: picture[:, :2].copy())
    monkeypatch.setattr(chords.MODEL, "_net", lambda pictures: pictures[..., :25])
    assert beats.hear(np.array([], dtype=np.float32)).shape == (0, 2)
    assert chords.hear(np.array([], dtype=np.float32)).shape == (0, 25)
    with pytest.raises(ValueError, match="non-finite"):
        beats.hear(np.array([0.0, np.nan, 0.0]))
    with pytest.raises(ValueError, match="non-finite"):
        chords.hear(np.array([0.0, np.inf, 0.0]))


def test_song_listened_handles_bad_audio_and_mismatched_stems(pop):
    mix, voice, _ = pop
    with pytest.raises(ValueError, match="non-finite"):
        song.listened(np.array([np.nan] * (5 * listen.RATE)))
    # Mismatched bass/music lengths and silent vocal stem must not crash.
    heard = song.listened(mix, {"bass": mix[:-17], "music": mix[:-3], "vocals": np.zeros(100)})
    sheet = song.written(heard)
    assert sheet["bars"] >= 16 and sheet["notes"] == []
    # Notes outside MIDI range and right at the end of starts are handled safely.
    grid = song._on_grid(
        [listen.Sung(0.0, 0.2, 130.0, 0.9, 0.0), listen.Sung(1.9999999999999998, 2.1, -5.0, 0.9, 0.0)],
        np.array([0.0, 0.5, 1.0, 1.5, 2.0]), np.array([0, 1, 2, 3]), 4.0, 0.0,
    )
    assert all(0 <= n["midi"] <= 127 for n in grid)


@pytest.mark.skipif(not all((REAL / model.file).is_file() for model in (beats.MODEL, chords.MODEL)), reason="the models were never fetched here")
def test_the_real_networks_hear_the_song(pop, monkeypatch):
    monkeypatch.setattr(unmix, "models_dir", lambda: REAL)
    for module in (beats, chords):
        monkeypatch.setattr(module, "MODEL", dataclasses.replace(module.MODEL, _net=None))
    heard = song.listened(pop[0])
    assert heard.chords.shape[1] == 25 and len(heard.beats) == 1626
    sheet = song.written(heard)
    assert sheet["bpm"] == pytest.approx(120, abs=0.5) and sheet["beats"] == 4 and sheet["key"] in ("A minor", "C major")
    assert sheet["chords"][16:32:4] == ["Am", "F", "C", "G"]
