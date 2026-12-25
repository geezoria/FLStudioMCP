"""Sounds made from recordings (`dnb.library`, `dnb.samples`, `dnb.band`) and the harmony behind generated tracks."""

from __future__ import annotations

import random

import pytest

np = pytest.importorskip("numpy")
pytest.importorskip("scipy")
sf = pytest.importorskip("soundfile")

from fl_studio_mcp.dnb import band, dsp, kit, library, samples, theory, voices  # noqa: E402
from fl_studio_mcp.dnb.spec import load, midi_of  # noqa: E402

SR = dsp.SR
BPM = 174.0
CELL = 15.0 / BPM


def pitch_of(x):
    """The loudest frequency as a MIDI note."""
    mono = np.asarray(x).mean(axis=1)
    level = np.abs(np.fft.rfft(mono * np.hanning(len(mono)), 8 * len(mono)))
    return 69 + 12 * np.log2(np.argmax(level) * SR / (8 * len(mono)) / 440.0)


def notes_in(x, midis):
    """Which of these notes are among the loud ones."""
    mono = np.asarray(x).mean(axis=1)
    level = np.abs(np.fft.rfft(mono * np.hanning(len(mono)), 4 * len(mono)))
    hz = np.arange(len(level)) * SR / (4 * len(mono))
    peaks = {m: np.interp(440 * 2 ** ((m - 69) / 12), hz, level) for m in midis}
    return {m for m, peak in peaks.items() if peak > 0.2 * max(peaks.values())}


def rendered(tmp_path, definition, **kwargs):
    kit.render_sound("made", definition, tmp_path / "made.wav", **kwargs)
    return dsp.read_audio(tmp_path / "made.wav")


# --- FL Studio's library -----------------------------------------------------------------------


def test_factory_samples_are_found_by_name(factory_library):
    file = factory_library / "Drums" / "Snares" / "GM Snare.wav"
    assert library.locate("factory:Drums/Snares/GM Snare") == file == library.locate("factory:Drums/Snares/GM Snare.wav")
    assert library.has(band.samples()) and not library.has(["factory:Drums/Snares/None"])
    with pytest.raises(ValueError, match=r"has no 'Drums/Snares/GM Snar'; Drums/Snares has GM Snare"):
        library.locate("factory:Drums/Snares/GM Snar")


@pytest.mark.parametrize("name", ["", "../../secret", "C:/Windows/win.ini", "/etc/passwd", "Drums\\..\\..\\x"])
def test_factory_names_stay_inside_the_library(factory_library, name):
    with pytest.raises(ValueError, match="name a factory sample like"):
        library.locate(f"factory:{name}")


def test_without_the_library_a_factory_sample_says_so():
    assert not library.has(["factory:Drums/Snares/GM Snare"])
    with pytest.raises(ValueError, match="sample library was not found"):
        library.locate("factory:Drums/Snares/GM Snare")


def test_instruments_play_in_tune(factory_library, tmp_path):
    for name in library.INSTRUMENTS:
        made = rendered(tmp_path, {"instrument": name, "notes": "D4"})
        assert pitch_of(made) == pytest.approx(midi_of("D4"), abs=0.15), name


def test_a_chord_is_strummed_and_stacked(factory_library, tmp_path):
    chord = {"instrument": "clean_guitar", "notes": "F3 C4 G#4"}
    midis = [midi_of(n) for n in chord["notes"].split()]
    assert notes_in(rendered(tmp_path, chord), [*midis, 58, 63]) == set(midis)
    strummed = rendered(tmp_path, {**chord, "strum_ms": 90})
    assert notes_in(strummed[: round(0.085 * SR)], midis) == {midis[0]}
    both = rendered(tmp_path, {"layers": [{"instrument": "piano", "notes": "F3"}, {"instrument": "strings", "notes": "C5", "db": -3}]})
    assert notes_in(both, [midi_of("F3"), midi_of("C5"), 64]) == {midi_of("F3"), midi_of("C5")}


@pytest.mark.parametrize(("sound", "message"), [
    ({"instrument": "kazoo"}, "instrument must be one of piano"), ({"layers": []}, "a list of 1 to 8 sounds"),
    ({"layers": [{"voice": "kick", "instrument": "piano"}]}, r"layers\[0\] needs one of voice"),
    ({"layers": [{"instrument": "piano"}, {"voice": "kick", "boom": 1}]}, r"layers\[1\]"),
    ({"sample": "factory:Drums/Snares/GM Snare", "wobble": 1}, "no parameter 'wobble'"),
    ({"sample": "factory:Loops/DL Groover", "loop_bars": 4, "bar": 5}, r"1\.\.4, got 5"),
    ({"sample": "factory:Loops/DL Groover", "loop_bars": 4, "chop": "1 2 3"}, "16, 8 or 4 cells"),
    ({"sample": "factory:Loops/DL Groover", "loop_bars": 4, "chop": "1 2 3 40"}, "numbers 1-32"),
])
def test_mistakes_name_the_sound(factory_library, tmp_path, sound, message):
    with pytest.raises(ValueError, match=message) as caught:
        kit.render_sound("mine", sound, tmp_path / "mine.wav")
    assert "sounds.mine" in str(caught.value)


# --- shaping recordings ------------------------------------------------------------------------


@pytest.fixture
def loop(tmp_path):
    """Two bars at 120 BPM: every 16th plays its own note, 60 and up."""
    cell = round(SR * 0.125)
    t = np.arange(cell) / SR
    x = np.concatenate([0.5 * np.sin(2 * np.pi * 440 * 2 ** ((60 + n - 69) / 12) * t) * np.exp(-t * 12) for n in range(32)])
    sf.write(tmp_path / "loop.wav", x, SR)
    return str(tmp_path / "loop.wav")


def cells(x, *which):
    return [round(float(pitch_of(x[round(i * CELL * SR):round((i + 0.9) * CELL * SR)]))) for i in which]


def test_a_loop_follows_the_tempo_and_keeps_its_pitch(loop, tmp_path):
    first = rendered(tmp_path, {"sample": loop, "loop_bars": 2}, bpm=BPM)
    assert len(first) == pytest.approx(16 * CELL * SR, abs=2)
    assert cells(first, 0, 5, 15) == [60, 65, 75]
    assert cells(rendered(tmp_path, {"sample": loop, "loop_bars": 2, "bar": 2}, bpm=BPM), 0, 15) == [76, 91]
    assert cells(rendered(tmp_path, {"sample": loop, "loop_bars": 2, "semis": 2}, bpm=BPM), 0, 5) == [62, 67]


def test_a_loop_is_cut_up_in_a_new_order(loop, tmp_path):
    made = rendered(tmp_path, {"sample": loop, "loop_bars": 2, "chop": "5 - 1 . 17 - - 3 . . . . 16 16 16 16"}, bpm=BPM)
    assert cells(made, 0, 1, 2, 4, 5, 6, 7, 12, 15) == [64, 65, 60, 76, 77, 78, 62, 75, 75]
    quiet = made[round(3.2 * CELL * SR):round(3.8 * CELL * SR)]
    assert np.abs(quiet).max() < 1e-3


def test_a_swell_ends_exactly_after_its_length(tmp_path):
    t = np.arange(round(0.4 * SR)) / SR
    sf.write(tmp_path / "hit.wav", np.sin(2 * np.pi * 500 * t) * np.exp(-t * 15), SR)
    made = rendered(tmp_path, {"sample": str(tmp_path / "hit.wav"), "reverse": 1, "length_ms": 800})
    assert len(made) == pytest.approx(0.8 * SR, abs=2)
    level = [np.abs(part).max() for part in np.array_split(made, 8)]
    assert level[-1] > 0.8 and level[-3] < 0.2 and level[0] < 1e-3


def test_shaping_does_what_it_says(tmp_path):
    rng = np.random.default_rng(1)
    t = np.arange(round(0.5 * SR)) / SR
    sf.write(tmp_path / "hit.wav", 0.3 * rng.standard_normal(len(t)) * np.exp(-t * 6), SR)
    file = {"sample": str(tmp_path / "hit.wav")}
    plain = dsp.stereo(dsp.read_audio(file["sample"]))

    def tilt(x):
        """Level above 8 kHz against 500 Hz - 2 kHz."""
        level, hz = np.abs(np.fft.rfft(x.mean(axis=1))) ** 2, np.fft.rfftfreq(len(x), 1 / SR)
        return 10 * np.log10(level[hz > 8000].mean() / level[(hz > 500) & (hz < 2000)].mean())

    assert tilt(rendered(tmp_path, {**file, "air_db": 6})) - tilt(plain) == pytest.approx(5.5, abs=1.0)
    assert len(rendered(tmp_path, {**file, "length_ms": 120})) == pytest.approx(0.12 * SR, abs=2)
    wide = rendered(tmp_path, {**file, "spread": 0.8})
    side, mid = (wide[:, 0] - wide[:, 1]) / 2, wide.mean(axis=1)
    assert 0.2 < side.std() / mid.std() < 1.2
    # The mono sum of a spread sound is the sound itself.
    n = min(len(mid), len(plain))
    assert np.corrcoef(mid[:n], plain[:n].mean(axis=1))[0, 1] > 0.999


def test_a_sample_is_rendered_again_only_when_it_changes(factory_library, tmp_path):
    spec = {"title": "S", "bpm": 174, "key": "F minor", "sounds": {
        "snare": {"sample": "factory:Drums/Snares/GM Snare", "bus": "snare"},
        "brk": {"sample": "factory:Loops/DL Groover", "loop_bars": 4, "bus": "tops"}, "brk2": {"base": "brk", "bar": 2}},
        "patterns": {"drums": {"a": {"snare": "....x.......x...", "brk": "x"}, "b": {"brk2": "x"}}},
        "sections": [{"name": "Drop", "bars": 2, "drums": "a b"}]}

    def made(**extra):
        return [item.sound.name for item in kit.build_kit(load({**spec, **extra}), tmp_path) if item.rendered]

    assert sorted(made()) == ["brk", "brk2", "snare"] and made() == []
    assert sorted(made(bpm=170)) == ["brk", "brk2"], "only the loops know the tempo"
    assert not list(factory_library.rglob("*.fst")) and library.locate("factory:Drums/Snares/GM Snare").parent != tmp_path


def test_every_shape_parameter_is_documented():
    told = samples.describe()
    assert set(told["every_sample"]) == set(samples.SHAPE) and set(told["instruments"]) == set(library.INSTRUMENTS)


# --- sirens ------------------------------------------------------------------------------------


@pytest.mark.parametrize(("movement", "pitches"), [("rise", (56, 65)), ("fall", (65, 56)), ("two tone", (55, 67))])
def test_a_siren_moves_between_its_notes(movement, pitches):
    x = voices.render("siren", notes="G3 G4", length_s=2.0, rate_hz=0.5, movement=movement, wave=0.0, drive_db=0.0)
    heard = [pitch_of(x[round(at * SR):round((at + 0.1) * SR)]) for at in (0.2, 1.65)]
    assert heard == pytest.approx(pitches, abs=1.3)


# --- harmony -----------------------------------------------------------------------------------


def test_chords_belong_to_the_key():
    key = theory.Key("F minor")
    assert [c.name for c in key.chords("i VI III VII iv V")] == ["fm", "db", "ab", "eb", "bbm", "c"]
    assert key.tonic.tones() == (5, 8, 0) and key.chord("V").seventh == 10
    assert [c.name for c in theory.Key("G major").chords("I V vi IV")] == ["g", "d", "em", "c"]
    close = key.tonic.close(61.5)
    assert {n % 12 for n in close} == {5, 8, 0} and max(close) - min(close) < 12
    assert key.tonic.deep()[1] - key.tonic.deep()[0] == 7


def test_a_riff_moves_with_its_chord():
    key = theory.Key("F minor")
    assert theory.play("0 - 1 . ~3 7", key.tonic, 29) == "F1 - F#1 . ~G#1 C2"
    major = key.chord("VI")
    # Over a major chord the dark semitone becomes the next note of the scale and the third is major.
    assert theory.play("0 1 3", major, key.low(major, 26)) == "C#2 D#2 F2"


def test_a_track_bends_the_same_basses_a_little():
    first, second = (band.barks(random.Random(seed))[0] for seed in (1, 2))
    assert first == band.barks(random.Random(1))[0] != second
    for name, sound in first.items():
        assert name in ("yawn", "howl") or abs(sound["tone_hz"] / second[name]["tone_hz"] - 1) < 0.25
