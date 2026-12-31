"""The sound engine and the listening side of the DnB builder, checked by measuring audio."""

from __future__ import annotations

import json

import pytest

np = pytest.importorskip("numpy")
pytest.importorskip("scipy")
pytest.importorskip("soundfile")

from fl_studio_mcp.dnb import analysis, compare, compose, dsp, formants, kit, reference, shelf, voices  # noqa: E402
from fl_studio_mcp.dnb.spec import load, midi_of  # noqa: E402


def spectrum(x):
    """Level in dB per Hz bin, and the bins."""
    mono = np.asarray(x).mean(axis=1) if np.ndim(x) == 2 else np.asarray(x)
    return dsp.to_db(np.abs(np.fft.rfft(mono * np.hanning(len(mono))))), np.fft.rfftfreq(len(mono), 1 / dsp.SR)


def loudest_hz(x, low, high):
    level, hz = spectrum(x)
    inside = (hz >= low) & (hz <= high)
    return hz[inside][np.argmax(level[inside])]


def level_at(x, low, high):
    level, hz = spectrum(x)
    return level[(hz >= low) & (hz <= high)].max()


# --- signal tools ------------------------------------------------------------------------------


def test_harmonics_follow_the_contour():
    flat = dsp.Contour.of([100, 10000], [(0.0, [0, 0])])
    dull = dsp.Contour.of([100, 1000, 10000], [(0.0, [0, 0, -40])])
    freq = np.full(dsp.SR, 100.0)
    bright, dark = dsp.harmonics(freq, flat), dsp.harmonics(freq, dull)
    for hz, drop in ((500, 0), (3000, -19), (10000, -40)):
        fall = [level_at(x, hz - 20, hz + 20) - level_at(x, 80, 120) for x in (bright, dark)]
        assert fall[1] - fall[0] == pytest.approx(drop, abs=1.5)


def test_a_contour_survives_json():
    mouth = formants.say("yao", 0.4)
    again = dsp.Contour.from_dict(json.loads(json.dumps(mouth.as_dict())))
    t = np.linspace(0, 0.4, 9)
    assert np.allclose(mouth.over(t), again.over(t), atol=0.1)


def test_bells_and_shelves_have_the_gain_they_say():
    click = np.zeros(8192)
    click[4096] = 1.0
    gain = spectrum(dsp.bell(click, 1000, -6.0))[0] - spectrum(click)[0]
    high = spectrum(dsp.shelf(click, 2000, 5.0, high=True))[0] - spectrum(click)[0]
    hz = spectrum(click)[1]
    assert np.interp([100, 1000, 12000], hz, gain) == pytest.approx([0, -6, 0], abs=0.2)
    assert np.interp([100, 15000], hz, high) == pytest.approx([0, 5], abs=0.3)


def test_audio_is_read_at_the_engine_rate(tmp_path):
    import soundfile as sf

    t = np.arange(48000) / 48000
    sf.write(tmp_path / "tone.wav", 0.5 * np.sin(2 * np.pi * 440 * t), 48000)
    x = dsp.read_audio(tmp_path / "tone.wav", 0.25, 0.5)
    assert x.shape[0] == pytest.approx(dsp.SR / 2, abs=2)
    assert loudest_hz(x, 100, 5000) == pytest.approx(440, abs=3)


# --- the mouth ---------------------------------------------------------------------------------


def test_vowels_sound_different_and_glides_move():
    t = np.array([0.02, 0.38])
    first = {v: formants.say(v, 0.4).over(t)[0] for v in "aeiou"}
    pairs = [(a, b) for a in first for b in first if a < b]
    assert min(float(np.abs(first[a] - first[b]).max()) for a, b in pairs) > 6
    start, end = formants.say("wa", 0.4).over(t)
    assert float(np.abs(start - end).max()) > 6
    held = formants.say("a", 0.4).over(t)
    assert np.allclose(held[0], held[1], atol=0.5)


def test_words_are_checked():
    with pytest.raises(ValueError, match="x"):
        formants.say("xylo", 0.4)
    with pytest.raises(ValueError, match="got 'come'; try 'owe'"):
        formants.say("come", 0.4)


def test_a_growl_copies_the_movement_of_a_recording(tmp_path):
    source = voices.render("growl", note="F1", say="wai", length_s=0.5, say_s=0.5)
    heard = formants.listen(source)
    copied = voices.render("growl", note="F1", like=heard, length_s=0.5, say_s=0.5)
    other = voices.render("growl", note="F1", say="o", length_s=0.5, say_s=0.5)

    def movement(x):
        levels = formants.listen(x).over(np.linspace(0.05, 0.42, 12))
        return levels - levels.mean(axis=1, keepdims=True)

    wanted = movement(source)
    assert np.abs(movement(copied) - wanted).mean() < 0.7 * np.abs(movement(other) - wanted).mean()


# --- voices ------------------------------------------------------------------------------------


@pytest.mark.parametrize("kind", sorted(voices.VOICES))
def test_every_voice_renders_with_its_defaults(kind):
    x = voices.render(kind)
    assert x.ndim == 2 and x.shape[1] == 2 and np.isfinite(x).all()
    assert dsp.to_db(np.abs(x).max()) == pytest.approx(voices.PEAK_DB, abs=0.1)
    assert np.abs(x[-20:]).max() < 0.02, "ends with a click"
    assert np.allclose(x, voices.render(kind)), "is not repeatable"


@pytest.mark.parametrize("kind", ["sub", "growl"])
@pytest.mark.parametrize("note", ["F1", "C2"])
def test_basses_play_the_note_they_are_given(kind, note):
    x = voices.render(kind, note=note, length_s=1.5).mean(axis=1)
    again = np.fft.irfft(np.abs(np.fft.rfft(x, 2**18)) ** 2)  # how much the sound repeats after n samples
    lags = np.arange(dsp.SR // 140, dsp.SR // 30)
    heard = 69 + 12 * np.log2(dsp.SR / lags[np.argmax(again[lags])] / 440)
    assert heard == pytest.approx(midi_of(note), abs=0.4)


def test_basses_are_mono_down_low():
    for kind in ("sub", "growl", "kick"):
        x = voices.render(kind)
        side = dsp.high_cut(x[:, 0] - x[:, 1], 90, 4)
        mid = dsp.high_cut(x[:, 0] + x[:, 1], 90, 4)
        assert np.sqrt((side**2).mean()) < 0.05 * np.sqrt((mid**2).mean())


def test_voice_parameters_are_checked():
    assert voices.check_params("sub", {})["note"]
    for kind, params, message in (("drone", {}, "drone"), ("kick", {"colour": 1}, "colour"), ("kick", {"length_ms": 1e6}, "length_ms")):
        with pytest.raises(ValueError, match=message):
            voices.check_params(kind, params)


def test_the_voice_reference_covers_every_parameter():
    told = voices.describe()
    assert set(told) == set(voices.VOICES)
    text = json.dumps(voices.describe("growl"))
    assert all(name in text for name in (*voices.VOICES["growl"].params, "like"))


# --- kit ---------------------------------------------------------------------------------------

SPEC = {
    "title": "Kit", "bpm": 174, "key": "F minor",
    "sounds": {"yo": {"voice": "growl", "say": "yo"}},
    "patterns": {"drums": {"a": {"kick": "x.........x.....", "snare": "....X.......x...", "top": "..o.o.o.x.o.o.o."}},
                 "sub": {"a": "F1 F1 F#1 F1 F1 G1 F1 F#1"}, "growl": {"a": ". yo . yo"}},
    "sections": [{"name": "Drop", "bars": 1, "drums": "a", "sub": "a", "growl": "a"}],
}


def test_only_changed_sounds_are_rendered_again(tmp_path):
    first = kit.build_kit(load(SPEC), tmp_path)
    assert {k.sound.name for k in first if k.rendered} == {"kick", "snare", "top", "sub", "yo"}
    assert not any(k.rendered for k in kit.build_kit(load(SPEC), tmp_path))
    louder = {**SPEC, "sounds": {"yo": {"voice": "growl", "say": "wa", "db": -3}}}
    assert [k.sound.name for k in kit.build_kit(load(louder), tmp_path) if k.rendered] == ["yo"]
    next(k.path for k in first if k.sound.name == "sub").unlink()
    assert [k.sound.name for k in kit.build_kit(load(louder), tmp_path) if k.rendered] == ["sub"]


def test_one_sound_copied_from_a_recording(tmp_path):
    voice = tmp_path / "me.wav"
    kit.render_sound("me", {"voice": "growl", "say": "wai"}, voice)
    kit.render_sound("copy", {"voice": "growl", "like": str(voice)}, tmp_path / "new" / "copy.wav")
    assert (tmp_path / "new" / "copy.wav").stat().st_size > 10000
    song = load({**SPEC, "sounds": {"yo": {"voice": "growl", "like": str(voice)}, "wa": {"voice": "growl", "like": str(voice), "ring": 0.2}}})
    assert [kit.sound_params(song.sounds[n], 0.2, 0.2)["ring"] for n in ("yo", "wa")] == [0.0, 0.2]
    for definition, message in (({"voice": "growl", "like": "missing.wav"}, "no file"), ({"voice": "kick", "like": str(voice)}, "only a growl"),
                                ({"voice": "growl", "like": {"start_s": 1}}, "at least a file"), ({"sample": str(voice)}, "give a voice")):
        with pytest.raises(ValueError, match=message):
            kit.render_sound("bad", definition, tmp_path / "bad.wav")


def test_titles_become_folder_names():
    assert [shelf.folder_name(t) for t in ("Dub: Plate?", "../..", "Žluťoučký kůň")] == ["Dub Plate", "Untitled", "Žluťoučký kůň"]


# --- listening ---------------------------------------------------------------------------------


def mixdown(spec, folder, *, lead_s=0.0, gain=None):
    """What FL makes of a song, roughly: every hit at its level, basses ducked, the sum clipped."""
    from fl_studio_mcp.audio_synth import _write_wav

    song = load(spec)
    out = np.zeros((dsp.samples(lead_s + song.bars * song.bar_s + 0.2), 2))
    sounds = {k.sound.name: (k, dsp.read_audio(k.path)) for k in kit.build_kit(song, folder / "kit")}
    ducks = sorted((h.step, song.duck[h.sound]) for h in song.hits("drums") if h.sound in song.duck)
    for layer in ("drums", "sub", "growl"):
        for hit in song.hits(layer):
            item, audio = sounds[hit.sound]
            start = dsp.samples(lead_s + hit.step * song.step_s)
            x = audio[: len(out) - start]
            if layer != "drums":
                shift = 2 ** ((hit.midi - item.sound.midi) / 12)
                at = np.arange(0, len(x) - 1, shift)[: dsp.samples(hit.length * song.step_s)]
                x = np.stack([np.interp(at, np.arange(len(x)), side) for side in x.T], axis=1)
                x = dsp.fade(x, 1, 5)
                step = hit.step + np.arange(len(x)) / dsp.SR / song.step_s
                for when, hold in ducks:
                    if hit.step - 2 < when < hit.step + hit.length:
                        x[(step >= when) & (step < when + hold)] = 0
            out[start : start + len(x)] += x * dsp.db(item.sound.db + hit.db + (gain or {}).get(layer, 0.0))
    path = folder / f"{song.title}.wav"
    _write_wav(path, np.tanh(out), dsp.SR, True)
    return path


@pytest.fixture(scope="module")
def track(tmp_path_factory):
    """A known track: 8 bars of drums, then a 16-bar drop, starting 0.37 s into the file."""
    folder = tmp_path_factory.mktemp("track")
    # A bass that comes back late leaves the drums alone, which this rough mix has no other way to do.
    spec = {**SPEC, "title": "Known", "bpm": 172, "duck": {"kick": 0.6, "snare": 0.4}, "sections": [
        {"name": "Drums", "bars": 8, "drums": "a"}, {"name": "Drop", "bars": 16, "drums": "a", "sub": "a", "growl": "a -"}]}
    return spec, mixdown(spec, folder, lead_s=0.37), folder


def test_the_grid_and_the_hits_are_heard(track):
    spec, path, _ = track
    r = analysis.read(dsp.read_audio(path))
    assert r.grid.bpm == pytest.approx(172, abs=0.05)
    bar = r.grid.start_s % r.grid.bar_s
    assert min(abs(bar - 0.37), r.grid.bar_s - abs(bar - 0.37)) < 0.012
    first = round((0.37 - r.grid.start_s) / r.grid.bar_s)
    rows = slice((first + 10) * 16, (first + 18) * 16)
    for name, steps in (("kick", {0, 10}), ("snare", {4, 12})):
        heard = np.isfinite(getattr(r, name)[rows].reshape(-1, 16)).mean(axis=0)
        assert {i for i, share in enumerate(heard) if share > 0.5} == steps


def test_a_track_is_written_down_as_a_spec_that_builds(track):
    spec, path, _ = track
    heard = reference.analyze(path, first_bar_s=0.37)
    song = load(heard["spec"])
    assert heard["spec"]["key"].startswith("F")
    assert heard["facts"]["bpm"] == pytest.approx(172, abs=0.05)
    assert heard["spec"]["notes"]["first_bar_s"] == pytest.approx(0.37)
    truth = load(spec)
    drop = range(8 * 16, 24 * 16)
    line = {h.step: h.midi for h in song.hits("sub") if h.step in drop}
    wanted = {h.step: h.midi for h in truth.hits("sub")}
    right = sum(line.get(step) == note for step, note in wanted.items())
    assert right / len(wanted) > 0.75
    kicks = {h.step for h in song.hits("drums") if h.sound == "kick" and h.step in drop}
    assert len(kicks ^ {h.step for h in truth.hits("drums") if h.sound == "kick" and h.step in drop}) <= 2


def test_growls_copy_a_separated_stem(track):
    spec, path, folder = track
    stem = mixdown(spec | {"title": "Stem"}, folder, lead_s=0.37, gain={"drums": -200.0, "sub": -200.0})
    heard = reference.analyze(path, first_bar_s=0.37, stems={"growl": stem})["spec"]
    copies = [s for name, s in heard["sounds"].items() if name.startswith("growl_")]
    assert copies and all(s["voice"] == "growl" and s["like"]["file"] == str(stem) for s in copies)
    song = load(heard)
    # "yo" speaks for a quarter on beats 2 and 4 of every other bar, which is two eighths each time.
    assert {(h.step // 16 % 2, h.step % 16) for h in song.hits("growl")} == {(0, 4), (0, 6), (0, 12), (0, 14)}
    assert min(h.step for h in song.hits("growl")) >= 8 * 16
    for copy in copies:
        kit.sound_params(load({**SPEC, "sounds": {"yo": copy}}).sounds["yo"], 0.2, 0.2)
    with pytest.raises(ValueError, match="growl and vocal, not 'bass'"):
        reference.analyze(path, stems={"bass": stem})
    short = folder / "short.wav"
    kit.render_sound("short", {"voice": "growl"}, short)
    with pytest.raises(ValueError, match="not a stem of the same file"):
        reference.analyze(path, first_bar_s=0.37, stems={"vocal": short})


def test_a_wrong_balance_is_noticed_and_put_right(track):
    spec, path, folder = track
    wrong = {**spec, "title": "Wrong", "mix": {"tops": -6.0}}
    render = mixdown(spec | {"title": "Wrong"}, folder, gain={"drums": -6.0})
    same = compare.compare(path, path, spec=None)
    assert same["same_form"] and not same["changes"] and max(map(abs, same["drops_diff_db"].values())) <= 0.1
    told = compare.compare(render, path, spec=wrong, first_bar_s=0.37)
    assert told["same_form"] and told["drops_diff_db"]["treble"] < -2
    assert told["changes"]["mix"]["tops"] > -6.0
    assert any("tops" in one["do"] for one in told["advice"])


@pytest.mark.parametrize("style", list(compose.STYLES))
def test_ideas_use_sounds_the_engine_has(style):
    for bpm in (60.0, 174.0, 240.0):
        song = load(compose.idea(style, seed=3, bpm=bpm, sounds="synth"))
        for name in song.used_sounds():
            sound = song.sounds[name]
            assert not sound.sample, name
            assert kit.sound_params(sound, 0.5, 0.3) if sound.voice else kit._sample_params(sound, bpm), (style, bpm, name)


def test_edit_tone_does_not_double_section_levels():
    from fl_studio_mcp.dnb import edit

    spec = compose.idea("jump_up", seed=1, form="short", sounds="synth")
    before = next(s for s in spec["sections"] if s["name"] == "Drop 1B")["level"]["growl"]
    moved = edit.tone(spec, "growl", {"bright": 0.3}, ["Drop 1B"])
    after = next(s for s in moved["sections"] if s["name"] == "Drop 1B")["level"]["growl"]
    assert after == before
    build_before = next(s for s in spec["sections"] if s["name"] == "Build 1")["level"]["drums"]
    build_moved = edit.tone(spec, "drums", {"punch": 0.3}, ["Build 1"], "snare")
    assert next(s for s in build_moved["sections"] if s["name"] == "Build 1")["level"]["drums"] == build_before


def test_a_pad_can_be_a_short_stab():
    held = voices.render("pad", length_s=1.0, room=0.0)
    stab = voices.render("pad", length_s=1.0, room=0.0, stab_s=0.5)
    assert len(stab) < len(held)
    early, late = (np.abs(stab[round(at * dsp.SR):round((at + 0.05) * dsp.SR)]).max() for at in (0.02, 0.3))
    assert 25 < dsp.to_db(early) - dsp.to_db(late) < 45  # 60 dB in half a second


def test_gaps_tell_a_drop_with_silence_from_a_full_one():
    beat, t = dsp.samples(0.35), np.arange(dsp.samples(0.35)) / dsp.SR
    rng = np.random.default_rng(1)
    hits = np.tile(rng.standard_normal(beat) * np.exp(-t * 25), 8)
    full = hits + 0.1 * rng.standard_normal(len(hits))
    apart, together = (np.median(analysis.beat_gaps(np.stack([x, x], axis=1), np.arange(8) * 0.35, 0.35)) for x in (hits, full))
    assert apart > 35 and 12 < together < 22


def test_quiet_parts_get_one_piece_of_advice_each_way():
    song = load({**SPEC, "sections": [{"name": name, "bars": 8, "drums": "a*8", **({"music": "pad"} if pad else {})}
                                      for name, pad in (("Intro 1", True), ("Intro 2", True), ("Break", True), ("Outro", False))],
                 "patterns": {**SPEC["patterns"], "music": {"pad": "x - - - - - - -"}}, "sounds": {**SPEC["sounds"], "x": {"voice": "pad"}}})
    quiet, loud, bare = compare._quiet_parts(song, {"Intro 1": -2.0, "Intro 2": -2.8, "Break": 3.0, "Outro": -4.0})
    assert quiet == {"do": "pads +2 to +3 dB in Intro 1 and Intro 2", "why": "2.0 to 2.8 dB too quiet against the drops",
                     "music": {"Intro 1": 2.0, "Intro 2": 3.0}}
    assert loud["do"] == "pads -3 dB in Break" and loud["why"] == "3.0 dB too loud against the drops"
    assert bare["do"] == "everything +4 dB in Outro" and not compare.can_follow(bare)
