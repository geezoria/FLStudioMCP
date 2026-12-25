"""The track spec and the idea generator. Pure Python: no audio libraries needed."""

from __future__ import annotations

import copy
import json
import re

import pytest

from fl_studio_mcp.dnb import compose, library
from fl_studio_mcp.dnb.spec import (
    SPEC_DOC,
    VOICE_BUS,
    bass_root,
    load,
    merge,
    midi_of,
    note_name,
    read_sound,
    shorten,
    tidy,
    token_line,
)


def track(**extra):
    spec = {
        "title": "Test", "bpm": 174, "key": "F minor",
        "sounds": {"yo": {"voice": "growl", "say": "yo"}},
        "patterns": {"drums": {"a": {"kick": "x.........x.....", "snare": "....X.......x..."}},
                     "sub": {"a": "F1 F1 F#1 F1 F1 G1 F1 F#1"}, "growl": {"a": ". . yo yo:G1@-3"}},
        "sections": [{"name": "Intro", "bars": 2}, {"name": "Drop", "bars": 4, "drums": "a", "sub": "a", "growl": "- a"}],
    }
    return {**spec, **extra}


def bar(text, layer="sub", **extra):
    """The notes of a one-bar pattern as (step, length, midi, slide)."""
    song = load(track(patterns={layer: {"a": text}}, sections=[{"bars": 1, layer: "a"}], **extra))
    return [(h.step, h.length, h.midi, h.slide) for h in song.hits(layer)]


# --- notes -------------------------------------------------------------------------------------


def test_note_names_are_scientific():
    assert [midi_of(n) for n in ("C4", "F1", "A0", "Bb1", "C-1", 60)] == [60, 29, 21, 34, 0, 60]
    assert [note_name(n) for n in (60, 29, 34)] == ["C4", "F1", "A#1"]


@pytest.mark.parametrize("bad", ["H1", "F", "f1", "C99", True, 200, None])
def test_bad_notes(bad):
    with pytest.raises(ValueError, match="must be a note such as F1"):
        midi_of(bad)


@pytest.mark.parametrize(("key", "root"), [("F minor", 29), ("E", 28), ("Eb minor", 27), ("c# minor", 37), ("D", 26), ("G", 31)])
def test_the_root_of_a_key_is_in_the_bass_register(key, root):
    assert bass_root(key) == root


# --- patterns ----------------------------------------------------------------------------------


def test_tokens_fill_the_bar_and_hold():
    assert bar("F1 - . G1") == [(0, 8, 29, False), (12, 4, 31, False)]


def test_a_slide_lengthens_its_note_and_keeps_its_own_glide_time():
    assert bar("F1 ~G1 - .") == [(0, 12, 29, False), (4, 4, 31, True)]


def test_layered_lines_repeat_under_the_longest():
    song = load(track(patterns={"music": {"a": {"pad": "F2 - | - - | - - | - -", "hat": "C4 ."}}},
                      sections=[{"bars": 4, "music": "a"}]))
    hits = list(song.hits("music"))
    assert [h.step for h in hits if h.sound == "hat"] == [0, 16, 32, 48]
    assert [(h.step, h.length) for h in hits if h.sound == "pad"] == [(0, 64)]


def test_drum_grids_have_any_resolution_and_levels():
    song = load(track(patterns={"drums": {"a": {"kick": "X..x|o...9..."}}}, sections=[{"bars": 2, "drums": "a"}]))
    assert [(h.step, h.db) for h in song.hits("drums")] == [(0, 0), (12, -2), (16, -12), (24, -2)]


def test_sections_repeat_their_sequence_and_fade():
    song = load(track(sections=[{"name": "Fade", "bars": 4, "sub": "a -", "level": {"sub": [-12, 0]}}]))
    firsts = [h for h in song.hits("sub") if h.step % 16 == 0]
    assert [(h.step, round(h.db, 1)) for h in firsts] == [(0, -12), (32, -6)]


def test_notes_never_ring_past_their_section():
    song = load(track(patterns={"sub": {"a": "F1 - | - -"}}, sections=[{"bars": 1, "sub": "a"}, {"bars": 1}]))
    assert [h.length for h in song.hits("sub")] == [16]


def test_the_song_knows_its_length_and_its_sounds():
    song = load(track())
    assert song.bars == 6
    assert song.bar_s == pytest.approx(1.3793, abs=1e-4)
    assert set(song.used_sounds()) == {"yo", "kick", "snare", "sub"}
    assert (song.duck, song.master) == ({"kick": 0.32, "snare": 0.15}, {"drive_db": 0.0, "ceiling_db": -0.3})


@pytest.mark.parametrize(("change", "message"), [
    ({"tempo": 174}, "unknown key 'tempo'"),
    ({"bpm": 400}, r"bpm must be a number 60\.\.240"),
    ({"sections": []}, "non-empty list"),
    ({"sections": [{"bars": 0}]}, "whole number 1"),
    ({"sections": [{"bars": 400}, {"bars": 400}]}, "the limit is 512"),
    ({"sections": [{"bars": 1, "sub": "z"}]}, "no pattern 'z'; there are a"),
    ({"sections": [{"bars": 1, "sub": "a*x"}]}, r"should look like 'a\*4'"),
    ({"sections": [{"bars": 1, "bass": "a"}]}, "unknown key 'bass'"),
    ({"sections": [{"bars": 1, "filter": {"sub": [5, 100]}}]}, r"20\.\.20000"),
    ({"patterns": {"sub": {"a": "F1 H1"}}}, "cannot read 'H1'"),
    ({"patterns": {"sub": {"a": ". ~G1"}}}, "nothing to slide from"),
    ({"patterns": {"fx": {"a": "F1"}}}, "needs a sound"),
    ({"patterns": {"growl": {"a": "wah"}}}, "no sound 'wah'"),
    ({"patterns": {"drums": {"a": "x..."}}}, "must map sounds to grids"),
    ({"patterns": {"drums": {"a": {"kick": "x.!."}}}}, "a grid uses"),
    ({"sounds": {"yo": {"voice": "growl"}, "Yo": {"voice": "growl"}}}, "sound names use a-z"),
    ({"sounds": {"yo": {"say": "yo"}}}, "needs a voice"),
    ({"sounds": {"yo": {"voice": "growl", "sample": "x.wav"}}}, "needs one of voice"),
    ({"sounds": {"yo": {"sample": "x.wav", "layers": []}}}, "needs one of voice"),
    ({"effects": {"master": [{"plugin": "Serum"}]}}, "effects.master: No offline state for effect 'Serum'"),
    ({"effects": {"sub": {"plugin": "eq"}}}, "effects.sub must be a list"),
    ({"mix": {"bus": 1}}, "unknown key 'bus'"),
    ({"sends": {"growl": {"chorus": 1}}}, "unknown key 'chorus'"),
])
def test_mistakes_say_where_they_are(change, message):
    with pytest.raises(ValueError, match=message):
        load(track(**change))


def test_sounds_get_the_bus_and_pitch_of_their_voice():
    assert (read_sound("a", {"voice": "growl"}).bus, read_sound("a", {"voice": "growl"}).midi) == ("growl", 29)
    assert read_sound("a", {"voice": "growl", "bus": "echo", "note": "G1"}).midi == 31
    assert read_sound("hit", {"sample": "x.wav", "db": -3}, "tops") == read_sound(
        "hit", {"sample": "x.wav", "db": -3, "bus": "tops", "note": "C4"})


# --- editing -----------------------------------------------------------------------------------


def test_merge_patches_objects_and_named_sections():
    spec = track(mix={"growl": 1})
    before = copy.deepcopy(spec)
    out = merge(spec, {"mix": {"kick": -1}, "bpm": 172, "sounds": {"yo": None},
                       "sections": {"Drop": {"level": {"growl": -2}, "growl": None}}})
    assert spec == before
    assert (out["mix"], out["bpm"], out["sounds"]) == ({"growl": 1, "kick": -1}, 172, {})
    assert out["sections"][0] == spec["sections"][0]
    assert out["sections"][1] == {"name": "Drop", "bars": 4, "drums": "a", "sub": "a", "level": {"growl": -2}}


def test_merge_names_the_sections_there_are():
    with pytest.raises(ValueError, match="no section 'Drop 9'; there are Intro, Drop"):
        merge(track(), {"sections": {"Drop 9": {"bars": 8}}})


def test_written_lines_read_back():
    line = token_line([(0, "F1", 2), (2, "G1", 6), (16, "F1", 16)], 2)
    assert line == "F1 G1 - - . . . . | F1 - - - - - - -"
    assert token_line([(3, "F1", 1)]) == ". . . F1 . . . . . . . . . . . ."
    assert shorten("a a a - b*2 b") == "a*3 - b*3"


def test_tidy_drops_what_nothing_plays():
    spec = track(sounds={"yo": {"voice": "growl"}, "old": {"voice": "growl"}})
    spec["patterns"]["sub"]["unused"] = "F1"
    spec["sections"][0]["growl"] = "- - -"
    out = tidy(spec)
    assert set(out["sounds"]) == {"yo"}
    assert set(out["patterns"]["sub"]) == {"a"}
    assert "growl" not in out["sections"][0]


def test_the_documented_example_is_a_valid_spec():
    example = SPEC_DOC.split("\n\nWhat makes")[0].partition("\n")[2]
    example = re.sub(r"(?<=[}\],]) {2,}\S.*", "", example)  # the remarks on the right
    song = load(json.loads(example))
    assert song.title == "Ragga Test"
    assert [s.name for s in song.sections] == ["Intro", "Drop"]


# --- ideas -------------------------------------------------------------------------------------


@pytest.mark.parametrize("sounds", ["synth", "factory"])
@pytest.mark.parametrize("style", compose.STYLES)
@pytest.mark.parametrize("form", compose.FORMS)
def test_every_idea_is_a_playable_track(style, form, sounds, factory_library):
    for seed in range(12):
        song = load(compose.idea(style, seed=seed, form=form, key=("F minor", "G major", "D# minor")[seed % 3], sounds=sounds))
        assert {hit.sound for hit in song.hits("drums")} >= {"kick", "snare"}
        assert any(song.hits("sub"))
        # "boom" brings its own pitches and sits on the unity note.
        assert all(22 <= hit.midi <= 55 for hit in song.hits("sub") if song.sounds[hit.sound].voice == "sub")
        assert song.bars % 4 == 0


def test_the_same_seed_is_the_same_track_and_another_seed_is_not():
    assert compose.idea("jump_up", seed=4) == compose.idea("jump_up", seed=4)
    assert compose.idea("jump_up", seed=4)["patterns"] != compose.idea("jump_up", seed=5)["patterns"]


def test_both_sound_sets_play_the_same_notes(factory_library, monkeypatch):
    real, own = (compose.idea("ragga", seed=4, sounds=sounds) for sounds in ("auto", "synth"))
    assert real["notes"]["sounds"] == "factory" and own["notes"]["sounds"] == "synth"
    assert all(real["patterns"][layer] == own["patterns"][layer] for layer in ("sub", "music"))
    monkeypatch.setattr(library, "packs", lambda: [])
    assert compose.idea("ragga", seed=4) == own
    with pytest.raises(ValueError, match="use sounds='synth'"):
        compose.idea("ragga", seed=4, sounds="factory")


def test_reroll_changes_only_its_part():
    a = compose.idea("jump_up", seed=4)
    others = [compose.idea("jump_up", seed=4, reroll={"growl": n}) for n in range(1, 6)]
    assert any(b["patterns"]["growl"] != a["patterns"]["growl"] or b["sounds"] != a["sounds"] for b in others)
    assert all(b["patterns"]["drums"] == a["patterns"]["drums"] for b in others)


@pytest.mark.parametrize("style", compose.STYLES)
def test_a_drop_is_drums_and_basses_with_room_between_them(style):
    """Chords and leads under a drop fill the silence between its hits, and then nothing hits any more."""
    for seed in range(6):
        song = load(compose.idea(style, seed=seed))
        drops = [s for s in song.sections if s.name.startswith("Drop")]
        assert [s.bars for s in drops] == [8] * 12
        inside = {bar for s in drops for bar in range(s.start, s.start + s.bars)}
        assert not any(hit.step // 16 in inside for hit in song.hits("music"))
        # The sub and the bass that answers it rarely play the same bar, and one bass sounds at a time.
        sub, growl = ({hit.step // 16 for hit in song.hits(layer) if hit.step // 16 in inside and song.sounds[hit.sound].voice in voices}
                      for layer, voices in (("sub", ("sub",)), ("growl", ("bark",))))
        assert len(sub & growl) <= 0.5 * len(inside)
        notes = sorted((hit.step, hit.length) for hit in song.hits("growl"))
        assert all(a[0] + a[1] <= b[0] for a, b in zip(notes, notes[1:], strict=False))


def drums_of(spec):
    """The bars of drums a track plays, section by section, and what is in each."""
    names = {s["name"]: [name for cell in s["drums"].split() for name in [cell.split("*")[0]] * int((cell.split("*") + [1])[1])]
             for s in spec["sections"] if "drums" in s}
    return names, {name: json.dumps(grids, sort_keys=True) for name, grids in spec["patterns"]["drums"].items()}


@pytest.mark.parametrize("style", compose.STYLES)
def test_no_fill_comes_twice_and_every_phrase_turns(style):
    for seed in range(4):
        names, bars = drums_of(compose.idea(style, seed=seed))
        fills = [name for section in names.values() for name in section if name.startswith("fill")]
        assert len(fills) == len(set(fills)) >= 7 and len({bars[name] for name in fills}) == len(fills)
        for drop in ("Drop 1", "Drop 2"):
            turns = {name for section, played in names.items() if section.startswith(drop) for name in played if name.startswith("turn")}
            assert len(turns) == 2
        assert not {name for s, played in names.items() if s.startswith("Drop 1") for name in played if name.startswith(("turn", "break"))} \
            & {name for s, played in names.items() if s.startswith("Drop 2") for name in played if name.startswith("turn")}


@pytest.mark.parametrize("style", compose.STYLES)
def test_the_second_drop_goes_another_way(style):
    ways = {way: compose.idea(style, seed=2, second=way) for way in compose.SECONDS}
    sections = {way: {s["name"]: {layer: lane for layer, lane in s.items() if layer != "name"} for s in spec["sections"]} for way, spec in ways.items()}
    assert len({json.dumps([s for name, s in parts.items() if name.startswith("Drop 2")]) for parts in sections.values()}) == len(ways)
    for way, spec in ways.items():
        load(spec)
        assert spec["notes"]["second"] == way
        assert all(sections[way][name] == part for name, part in sections["same"].items() if name.startswith("Drop 1"))
    # Its bass says the same with another voice.
    same, rolling = ([(hit.step, hit.sound) for hit in load(ways[way]).hits("growl")] for way in ("same", "rolling"))
    assert [step for step, _ in same] == [step for step, _ in rolling]
    there = next(s.start for s in load(ways["same"]).sections if s.name == "Drop 2A") * 16
    changed = [a[1] != b[1] for a, b in zip(same, rolling, strict=True) if a[0] >= there]
    assert not any(a[1] != b[1] for a, b in zip(same, rolling, strict=True) if a[0] < there) and sum(changed) >= (0.4 if style == "foghorn" else 0.9) * len(changed)


@pytest.mark.parametrize("style", compose.STYLES)
def test_an_idea_says_which_way_its_second_drop_goes(style):
    drawn = {seed: compose.idea(style, seed=seed) for seed in range(12)}
    assert "same" not in {spec["notes"]["second"] for spec in drawn.values()} and len({spec["notes"]["second"] for spec in drawn.values()}) >= 3
    for seed, spec in drawn.items():
        assert compose.idea(style, seed=seed, second=spec["notes"]["second"]) == spec


def test_what_somebody_brought_along_is_not_turned_around():
    beat = {"drums": {"kick": "x.........x.....", "snare": "....x.......x..."}}
    bass = {"key": "F minor", "bass": "F1 - . F1 | G#1 - - -"}
    assert "half time" not in {compose.idea("jump_up", seed=seed, theme=beat)["notes"]["second"] for seed in range(16)}
    assert "bass first" not in {compose.idea("jump_up", seed=seed, theme=bass)["notes"]["second"] for seed in range(16)}


def test_the_growl_says_what_it_is_told():
    spec = compose.idea("jump_up", seed=2, words=["Wai", "yo"])
    said = {s["say"] for s in spec["sounds"].values() if s.get("voice") == "growl" and "say" in s}
    assert said and said <= {"wai", "yo"}


@pytest.mark.parametrize(("kwargs", "message"), [
    ({"style": "techno"}, "style must be one of jump_up"), ({"form": "epic"}, "form must be one of full"),
    ({"reroll": {"piano": 1}}, "reroll takes .*'piano'"), ({"key": "X"}, "key must start with a note"), ({"sounds": "vinyl"}, "sounds must be one of auto"),
    ({"second": "backwards"}, "second must be one of same"),
])
def test_idea_mistakes(kwargs, message):
    with pytest.raises(ValueError, match=message):
        compose.idea(**kwargs)


def test_every_voice_has_a_bus():
    from fl_studio_mcp.dnb.spec import BUSES, VOICE_DB

    assert set(VOICE_BUS) == set(VOICE_DB)
    assert set(VOICE_BUS.values()) <= set(BUSES)


# --- hardening & edge cases --------------------------------------------------------------------


@pytest.mark.parametrize(("bad_spec", "message"), [
    (None, "must be an object"),
    (track(title="   " + "a" * 205), "limit is 200"),
    (track(title=123), "title must be text"),
    (track(key=123), "key must be text"),
    (track(sections=[None]), "sections\\[0\\] must be an object"),
    (track(sections=[{"bars": 1, "sub": "a*"}]), r"should look like 'a\*4'"),
    (track(sections=[{"bars": 1, "sub": "a " * 600}]), "limit is 512"),
    (track(patterns={"sub": {"a": None}}), "must be text or an object"),
    (track(patterns={"sub": {"a": " | ".join(["F1"] * 520)}}), "limit is 512"),
    (track(patterns={"sub": {"a": " ".join(["F1"] * 200)}}), "limit is 128"),
    (track(patterns={"drums": {"a": {"kick": "x" * 200}}}), "limit is 128"),
    (track(sounds={"yo": {"voice": ""}}), r"sounds\.yo\.voice"),
    (track(sounds={"yo": {"voice": False}}), r"sounds\.yo\.voice"),
    (track(sounds={"yo": {"sample": ""}}), r"sounds\.yo\.sample"),
    (track(sounds={"yo": {"sample": 123}}), r"sounds\.yo\.sample"),
    (track(sounds={"yo": {"voice": "growl", "bus": ""}}), r"sounds\.yo\.bus"),
    (track(sounds={"yo": {"voice": "growl", "bus": False}}), r"sounds\.yo\.bus"),
    (track(sounds={"yo": {"base": ["kick"]}}), r"sounds\.yo\.base"),
    (track(sounds={"yo": {"instrument": "kazoo"}}), r"sounds\.yo\.instrument"),
    (track(sounds={"yo": {"layers": []}}), r"sounds\.yo\.layers"),
    (track(sounds={"yo": {"voice": "growl"}, "con": {"voice": "growl"}}), "reserved Windows file name"),
    (track(sounds={"yo": {"voice": "growl"}, "nul": {"voice": "kick"}}), "reserved Windows file name"),
    (track(sounds={"yo": {"voice": "growl"}, "com1": {"voice": "snare"}}), "reserved Windows file name"),
    (track(sounds={"yo": {"voice": "growl"}, "a" * 65: {"voice": "kick"}}), "max 64 chars"),
    (track(bpm=float("nan")), r"60\.\.240"),
    (track(bpm=float("inf")), r"60\.\.240"),
    (track(master={"ceiling_db": 15}), r"-24\.\.12"),
    (track(effects={"drums": [{"plugin": "Fruity Balance"}] * 10},
           sections=[{"name": "Intro", "bars": 2, "drums": "a", "filter": {"drums": [300, 8000]}}]),
     "slot 9"),
])
def test_hostile_and_out_of_range_specs_are_rejected(bad_spec, message):
    with pytest.raises(ValueError, match=message):
        load(bad_spec)


def test_huge_repeat_sequence_does_not_explode_memory():
    song = load(track(patterns={"sub": {"a": "F1 | F1 | F1 | F1"}},
                      sections=[{"name": "Drop", "bars": 8, "sub": "a*512 " * 100}]))
    assert song.bars == 8 and len(list(song.hits("sub"))) == 8


def test_shorter_layered_pattern_line_does_not_bleed_past_pattern_end():
    spec = track(patterns={"sub": {"a": {"sub": "F1 - | - - | - -", "boom": "F1 - | - -"}}},
                 sections=[{"name": "Drop", "bars": 6, "sub": "a"}])
    booms = [h for h in load(spec).hits("sub") if h.sound == "boom"]
    assert [(h.step, h.length) for h in booms] == [(0, 32), (32, 16), (48, 32), (80, 16)]


def test_merge_validates_types_and_matches_unnamed_sections():
    with pytest.raises(ValueError, match="changes must be an object"):
        merge(track(), ["bad"])  # type: ignore[arg-type]
    with pytest.raises(ValueError, match=r"changes\.sections\.Drop must be an object"):
        merge(track(), {"sections": {"Drop": "bad"}})
    with pytest.raises(ValueError, match=r"changes\.sections\.Drop must be an object"):
        merge(track(), {"sections": {"Drop": None}})
    unnamed = track(sections=[{"bars": 2, "sub": "a"}])
    patched = merge(unnamed, {"sections": {"Section 1": {"bars": 4}}})
    assert patched["sections"][0]["bars"] == 4


def test_tidy_is_pure_handles_base_cycle_and_cleans_duck():
    spec = track(sounds={"yo": {"voice": "growl"}, "a": {"base": "b"}, "b": {"base": "a"}, "extra": {"voice": "kick"}},
                 duck={"kick": 0.4, "extra": 0.3})
    spec["sections"][0]["growl"] = "- - -"
    before = copy.deepcopy(spec)
    out = tidy(spec)
    assert spec == before
    assert out["duck"] == {"kick": 0.4}
    assert load(out).duck == {"kick": 0.4}


def test_borrowed_chord_above_does_not_crash():
    from fl_studio_mcp.dnb.theory import Key

    chord = Key("C major").named("C#m")
    assert isinstance(chord.above(1), int)
    with pytest.raises(ValueError, match="cannot read the chord"):
        Key("C major").named(123)  # type: ignore[arg-type]


def test_compose_idea_validates_bpm_second_seed_reroll_and_words():
    for kwargs, msg in (
        ({"bpm": 0}, r"60\.\.240"),
        ({"bpm": float("nan")}, r"60\.\.240"),
        ({"bpm": 300}, r"60\.\.240"),
        ({"second": ""}, "second must be one of"),
        ({"seed": True}, "seed must be a whole number"),
        ({"reroll": {"sub": True}}, r"reroll\.sub"),
        ({"words": "yo"}, "list of growl words"),
        ({"words": [""]}, "a e i o u r w y"),
        ({"words": ["hello"]}, "a e i o u r w y"),
        ({"style": []}, "style must be one of"),
    ):
        with pytest.raises(ValueError, match=msg):
            compose.idea(**kwargs)
    assert compose.idea("jump_up", seed=1, form="drop", words=None) == compose.idea("jump_up", seed=1, form="drop")
    slow = compose.idea("jump_up", seed=1, bpm=60, form="short", sounds="synth")
    assert load(slow).bpm == 60.0 and slow["sounds"]["rise"]["length_s"] <= 24.0


def test_compose_band_lead_sung_and_mouths_validation():
    from fl_studio_mcp.dnb import band, theme

    with pytest.raises(ValueError, match=r"theme\.sound"):
        band.lead(123)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="positive number"):
        compose.mouths([{"file": "x.wav", "steps": -2}], 1.4)
    # Multi-point warp on chops works; missing midi raises a clear ValueError.
    voice = theme.Voice("v.wav", 4, chops=({"length": 4, "midi": 60, "warp": [[0, 0.0], [2, 0.2], [4, 0.4]]},))
    sounds, lines = compose.sung(voice, "F minor", compose.random.Random(0))
    assert "stut" in sounds and "stutter" in lines
    bad_voice = theme.Voice("v.wav", 4, chops=({"length": 4, "warp": [[0, 0.0], [4, 0.4]]},))
    with pytest.raises(ValueError, match="numeric 'midi'"):
        compose.sung(bad_voice, "F minor", compose.random.Random(0))


def test_edit_preserves_implicit_voice_concurrent_carry_and_duck_only():
    from fl_studio_mcp.dnb import edit

    # Implicit layer voice in untouched section must not be overwritten when grafting another section.
    base = {
        "title": "Implicit", "bpm": 174, "key": "F minor", "sounds": {},
        "patterns": {"sub": {"a": "F1 - - -"}},
        "sections": [{"name": "Drop 1", "bars": 2, "sub": "a"}, {"name": "Drop 2", "bars": 2, "sub": "a"}],
    }
    other = {
        "title": "Other", "bpm": 174, "key": "F minor",
        "sounds": {"sub": {"rasp": 0.9}},
        "patterns": {"sub": {"b": "G1 - - -"}},
        "sections": [{"name": "Drop 1", "bars": 2, "sub": "b"}, {"name": "Drop 2", "bars": 2, "sub": "b"}],
    }
    grafted = edit.graft(base, other, [(1, "sub")])
    song = load(grafted)
    drop1_sound = next(h.sound for h in song.hits("sub") if h.step < 32)
    drop2_sound = next(h.sound for h in song.hits("sub") if h.step >= 32)
    assert drop1_sound != drop2_sound
    assert song.sounds[drop1_sound].params.get("rasp") is None
    assert song.sounds[drop2_sound].params.get("rasp") == 0.9

    # edit.only on a drumless section with duck stays valid for spec.load.
    with_duck = track(duck={"kick": 0.4, "snare": 0.2})
    intro_only = edit.only(with_duck, [0])
    assert load(intro_only).bars == 2

    # edit.carry preserves unrelated mix and notes.off / reroll edits made in the meantime.
    orig = compose.idea("roller", seed=3, form="short", sounds="synth")
    offered = edit.rewrite(orig, {"reroll": {"growl": 9}})
    meanwhile = edit.switch(edit.louder(edit.rewrite(orig, {"reroll": {"sub": 5}}), "drums", 2), "music", False, ["Intro 1"])
    carried = edit.carry(meanwhile, orig, offered)
    assert carried["mix"]["drums"] == orig["mix"]["drums"] + 2
    assert carried["notes"]["off"] == meanwhile["notes"]["off"]
    assert carried["notes"]["reroll"] == {"sub": 5, "growl": 9}

    # edit.louder rejects NaN/bool; edit.rewrite rejects unknown layers; edit.differing catches bars changes & missing sounds.
    with pytest.raises(ValueError, match="finite number"):
        edit.louder(orig, "sub", float("nan"))
    with pytest.raises(ValueError, match="layer must be one of"):
        edit.rewrite(orig, {"reroll": {"sub": 2}}, layers=["piano"])
    minimal = {"title": "Min", "bpm": 174, "key": "F minor", "patterns": {"sub": {"a": "F1 -"}},
               "sections": [{"name": "Drop", "bars": 4, "sub": "a"}]}
    longer = {**minimal, "sections": [{"name": "Drop", "bars": 8, "sub": "a"}]}
    assert edit.differing(minimal, longer) == ["Drop"]
