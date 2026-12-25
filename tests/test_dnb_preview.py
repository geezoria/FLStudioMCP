"""Mixing a song without FL Studio and what the preview says about it."""

from __future__ import annotations

import pytest

np = pytest.importorskip("numpy")
pytest.importorskip("scipy")
pytest.importorskip("soundfile")

from fl_studio_mcp.dnb import dsp, kit, preview  # noqa: E402
from fl_studio_mcp.dnb.mixdown import mixdown  # noqa: E402
from fl_studio_mcp.dnb.spec import load, merge  # noqa: E402

SR = dsp.SR
SPEC = {
    "title": "Mix", "bpm": 174, "key": "F minor",
    "patterns": {"drums": {"a": {"kick": "x.........x.....", "snare": "....X.......x...", "top": "..o.o.o.x.o.o.o."},
                           "low": {"kick": "x.........x....."}}, "sub": {"a": "F1 - - -"}},
    "sections": [{"name": "Intro", "bars": 2, "drums": "low"}, {"name": "Drop", "bars": 4, "drums": "a", "sub": "a"}],
}


@pytest.fixture(scope="module")
def folder(tmp_path_factory):
    return tmp_path_factory.mktemp("mix")


@pytest.fixture
def mix(folder):
    """Mix SPEC with changes; the sounds are shared."""
    def make(changes=None, **options):
        song = load(merge(SPEC, changes))
        return song, mixdown(song, kit.build_kit(song, folder / "kit"), **options)

    return make


def level(x):
    return float(dsp.to_db((np.asarray(x) ** 2).mean() ** 0.5))


# --- mixing ------------------------------------------------------------------------------------


def test_a_mix_is_as_long_as_the_song_and_stays_below_the_ceiling(mix):
    song, made = mix()
    assert song.bars * song.bar_s < len(made.audio) / SR < song.bars * song.bar_s + 6
    assert -1.5 < dsp.to_db(np.abs(made.audio).max()) <= -0.25 and made.skipped == []


def test_the_faders_of_the_spec_move_the_mix(mix):
    quiet, loud = (mix({"mix": {"sub": step}}, keep=("sub",), master=False)[1] for step in (-6, 0))
    assert level(loud.buses["sub"]) - level(quiet.buses["sub"]) == pytest.approx(6.0, abs=0.01)
    assert level(loud.audio) > level(quiet.audio)


def test_a_bass_that_ducks_leaves_room_for_the_drums(mix):
    song, free = mix({"duck": {"kick": 0, "snare": 0}}, keep=("bass",), master=False)
    _, ducked = mix({"duck": {"kick": 1.0, "snare": 1.0}}, keep=("bass",), master=False)

    def at(made, step):
        start = 2 * song.bar_s + step * song.step_s
        return level(made.buses["bass"][round((start + 0.1 * song.step_s) * SR):round((start + 0.6 * song.step_s) * SR)])

    assert at(free, 4) == pytest.approx(at(free, 7), abs=3)
    assert at(ducked, 4) < at(free, 4) - 20 and at(ducked, 7) == pytest.approx(at(free, 7), abs=1)


def test_stems_are_the_mix_before_the_master(mix):
    where = {"kick": "Drums", "snare": "Drums", "tops": "Drums", "sub": "Bass", "reverb": "Effects", "delay": "Effects"}
    _, made = mix(keep=where, master=False)
    assert set(made.buses) == {"Drums", "Bass", "Effects"}
    assert np.allclose(sum(made.buses.values()), made.audio, atol=1e-4)


def test_a_section_filter_opens_through_the_section(mix):
    song, made = mix({"sections": {"Intro": {"drums": "a", "bars": 4, "filter": {"drums": [200, 18000]}}}}, keep=("tops",), master=False)
    bars = [level(made.buses["tops"][round(bar * song.bar_s * SR):round((bar + 1) * song.bar_s * SR)]) for bar in range(4)]
    assert bars == sorted(bars) and bars[3] - bars[0] > 10


# --- the preview -------------------------------------------------------------------------------


def test_every_section_is_measured(folder):
    heard = preview.preview(load(SPEC), folder / "out")
    assert dsp.read_audio(heard["wav_path"]).shape[1] == 2 and heard["length_s"] == pytest.approx(8.3, abs=0.05)
    assert [(s["name"], s["from_bar"], s["bars"], s["kind"]) for s in heard["sections"]] == [("Intro", 1, 2, "other"), ("Drop", 3, 4, "drop")]
    assert set(preview._USUAL) <= set(heard["sections"][1]["bands_db"])
    assert set(heard["loudness"]) == {"integrated_lufs", "lra_lu", "true_peak_dbtp"}
    assert set(heard["rendered"]) == {"kick", "snare", "top", "sub"}
    assert preview.preview(load(SPEC), folder / "out")["rendered"] == []


def test_part_of_a_song_uses_the_sounds_of_the_whole_one(tmp_path):
    whole = load(SPEC)
    heard = preview.preview(whole, tmp_path, part=load({**SPEC, "sections": SPEC["sections"][:1]}))
    assert [s["name"] for s in heard["sections"]] == ["Intro"] and heard["length_s"] == pytest.approx(2.8, abs=0.05)
    assert set(heard["rendered"]) == {"kick", "snare", "top", "sub"}


def test_a_song_without_notes_cannot_be_heard(tmp_path):
    with pytest.raises(ValueError, match="nothing plays"):
        preview.preview(load({**SPEC, "sections": [{"name": "Empty", "bars": 2}]}), tmp_path)
    assert not (tmp_path / "Mix").exists()


def test_mix_bass_and_drums_faders_apply_and_stems_sum(mix):
    _, base = mix({"mix": {"bass": 0, "drums": 3}}, keep={"kick": "Drums", "snare": "Drums", "tops": "Drums", "sub": "Bass", "reverb": "Effects"}, master=False)
    _, quiet_bass = mix({"mix": {"bass": -6, "drums": 3}}, keep={"kick": "Drums", "snare": "Drums", "tops": "Drums", "sub": "Bass", "reverb": "Effects"}, master=False)
    assert level(base.buses["Bass"]) - level(quiet_bass.buses["Bass"]) == pytest.approx(6.0, abs=0.2)
    assert np.allclose(sum(base.buses.values()), base.audio, atol=1e-4)
    assert np.allclose(sum(quiet_bass.buses.values()), quiet_bass.audio, atol=1e-4)
    # Also works without ducking.
    _, unducked_hi = mix({"duck": {"kick": 0, "snare": 0}, "mix": {"bass": 0}}, keep=("sub",), master=False)
    _, unducked_lo = mix({"duck": {"kick": 0, "snare": 0}, "mix": {"bass": -6}}, keep=("sub",), master=False)
    assert level(unducked_hi.buses["sub"]) - level(unducked_lo.buses["sub"]) == pytest.approx(6.0, abs=0.05)


def test_drums_filter_does_not_filter_growl_echo_bus(folder):
    spec = {
        "title": "Echo", "bpm": 174, "key": "F minor",
        "sounds": {"e": {"voice": "growl", "say": "yo", "bus": "echo"}},
        "patterns": {"drums": {"a": {"kick": "x.........x....."}}, "growl": {"a": "e . e ."}},
        "sections": [{"name": "Intro", "bars": 2, "drums": "a", "growl": "a", "filter": {"drums": [200, 300]}}],
    }
    plain = {**spec, "sections": [{"name": "Intro", "bars": 2, "drums": "a", "growl": "a"}]}
    song_f, song_p = load(spec), load(plain)
    k = kit.build_kit(song_f, folder / "echo_kit")
    filtered = mixdown(song_f, k, keep=("echo",), master=False)
    unfiltered = mixdown(song_p, k, keep=("echo",), master=False)
    assert np.allclose(filtered.buses["echo"], unfiltered.buses["echo"], atol=1e-5)


def test_mixdown_handles_effect_aliases_and_underscore_choices(mix):
    _, made = mix({
        "effects": {
            "sub": [{"plugin": "eq", "params": {"bands": [{"type": "high_pass", "freq_hz": 30, "order": "steep_4"}]}}],
            "drums": [{"plugin": "compressor", "params": {"threshold_db": -6, "ratio": 2}},
                      {"plugin": "stereo enhancer", "params": {"phase_invert": "left"}}],
            "delay": [{"plugin": "delay", "params": {"type": "off"}}],
        },
    })
    assert made.skipped == [] and np.isfinite(made.audio).all()


def test_stomp_only_preview_is_classified_as_stomp(tmp_path):
    stomp = {**SPEC, "sections": [{"name": "Stomp", "bars": 4, "drums": "a"}]}
    heard = preview.preview(load(stomp), tmp_path)
    assert heard["sections"][0]["kind"] == "stomp"


def test_remarks_clamp_suggested_mix_and_drive_to_valid_spec_bounds():
    extreme = {**SPEC, "mix": {"sub": 11.5, "tops": -59.5}, "master": {"drive_db": -23.0}}
    drop = rows(("Drop", "drop", -5.0, {"sub": -20.0, "treble": 5.0}))
    drop[0]["crest_db"] = 3.0
    _, changes = remarks(drop, extreme)
    song = load(merge(extreme, changes))
    assert song.mix["sub"] <= 12.0 and song.mix["tops"] >= -60.0 and song.master["drive_db"] >= -24.0


def rows(*sections):
    """Measured sections `(name, kind, lufs, changes of the bands)` with an even balance."""
    usual = {band: (low + high) / 2 for band, (low, high) in preview._USUAL.items()}
    return [{"name": name, "kind": kind, "bars": 16, "lufs": lufs, "crest_db": 8.5, "gaps_db": 21.0, "bands_db": {**usual, **bands}}
            for name, kind, lufs, bands in sections]


def remarks(sections, spec=None):
    song = load(spec or SPEC)
    noise = np.full((round(song.bars * song.bar_s * SR), 2), 0.1)
    return preview._remarks(song, noise, sections)


def test_a_good_mix_gets_no_remarks():
    assert remarks(rows(("Intro", "other", -14.0, {}), ("Drop", "drop", -5.0, {}))) == ([], {})


def test_a_band_that_sticks_out_moves_its_fader():
    words, changes = remarks(rows(("Intro", "other", -14.0, {}), ("Drop", "drop", -5.0, {"treble": 0.0, "air": -4.0})))
    assert set(changes["mix"]) == {"tops"} and changes["mix"]["tops"] < -1 and "treble" in words[0] and "above" in words[0]
    words, changes = remarks(rows(("Drop", "drop", -5.0, {"sub": -14.0})), {**SPEC, "mix": {"sub": -4.0}})
    assert changes["mix"]["sub"] > -4.0 and "below" in words[0]
    # Only the drops have to be balanced.
    assert remarks(rows(("Break", "other", -14.0, {"sub": -60.0}))) == ([], {})


def test_flat_drops_and_drops_without_a_lift_are_named():
    flat = rows(("Build", "other", -5.2, {}), ("Drop", "drop", -5.0, {}))
    flat[1]["crest_db"] = 4.0
    words, changes = remarks(flat)
    assert changes["master"]["drive_db"] < load(SPEC).master["drive_db"]
    assert any("pressed flat" in w for w in words) and any("only 0.2 LU louder than 'Build'" in w for w in words)


def test_a_bass_that_leaves_no_air_before_the_snare_is_named():
    drop = rows(("Drop", "drop", -5.0, {}))
    drop[0] |= {"snare_lu": 4.0, "before_snare_lu": -3.0}
    words, changes = remarks(drop)
    assert changes == {"breath_ms": 50} and "right up to the snare" in words[0]
    assert remarks(drop, {**SPEC, "breath_ms": 50}) == ([], {})
    drop[0] |= {"snare_lu": 1.5, "before_snare_lu": -13.0}
    words, changes = remarks(drop)
    assert changes == {"mix": {"drums": 3.0}} and "only 1.5 LU" in words[0]


def test_a_drop_that_never_rests_is_named():
    parts = rows(("Intro", "other", -14.0, {}), ("Drop A", "drop", -5.0, {}), ("Drop B", "stomp", -5.5, {}))
    parts[0]["gaps_db"], parts[2]["gaps_db"] = 8.0, 11.0
    words, changes = remarks(parts)
    assert len(words) == 1 and "'Drop B': the mids fall only 11 dB" in words[0] and not changes


def test_a_stomp_is_a_drop_without_sub():
    song = load({**SPEC, "sections": [{"name": "Drop", "bars": 4, "drums": "a", "sub": "a"}, {"name": "Stomp", "bars": 4, "drums": "a"},
                                      {"name": "Break", "bars": 4, "sub": "a"}]})
    assert preview._parts_of_drops(song) == {"Drop": "drop", "Stomp": "stomp"}


def test_silent_bars_are_named():
    song = load(SPEC)
    audio = np.full((round(song.bars * song.bar_s * SR), 2), 0.1)
    audio[round(3 * song.bar_s * SR):round(5 * song.bar_s * SR)] = 0.0
    words, _ = preview._remarks(song, audio, rows(("Intro", "other", -14.0, {}), ("Drop", "drop", -5.0, {})))
    assert words == ["section 'Drop' is silent in its bars 2, 3"]
