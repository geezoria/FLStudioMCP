"""A tune, chords or a beat somebody brought along: how it is written, what a track makes of it, and changing one part of a track (`dnb/theme.py`, `dnb/edit.py`)."""

from __future__ import annotations

import copy

import pytest

pytest.importorskip("numpy")

from fl_studio_mcp.dnb import compose, edit, theme  # noqa: E402
from fl_studio_mcp.dnb.spec import LAYERS, load  # noqa: E402

MELODY = "E5 - - G5 | A5 - B5 - | A5 - G5 F#5 | E5 - - -"
TUNE = {"key": "E minor", "melody": MELODY}


@pytest.fixture(scope="module")
def track():
    return compose.idea("roller", seed=3, form="short", key="E minor", sounds="synth", title="Track")


@pytest.fixture(scope="module")
def sung():
    return compose.idea("roller", seed=3, form="short", theme=TUNE, sounds="synth", title="Track")


def lanes(spec, layer):
    return {name: section.get(layer) for name, section in zip(edit.names(spec), spec["sections"], strict=True)}


def played(spec, layer, section):
    """What a layer really plays in a section: (step, length, note, dB)."""
    song = load(spec)
    where = next(s for s in song.sections if s.name == section)
    start, stop = where.start * 16, (where.start + where.bars) * 16
    return [(h.step - start, h.length, h.midi, h.sound if layer == "drums" else "") for h in song.hits(layer) if start <= h.step < stop]


# --- the text of a theme --------------------------------------------------------------------------


def test_a_line_reads_back_as_it_was_written():
    line = theme.read_line(MELODY, "melody")
    assert line.bars == 4 and [(n.step, n.length) for n in line.notes][:3] == [(0, 12), (12, 4), (16, 8)]
    assert theme.read_line(line.text(), "melody") == line
    slid = theme.read_line("E5 ~G5 . ~A5", "melody")
    assert [n.slide for n in slid.notes] == [False, True, False]  # there is nothing to slide from after a rest
    assert theme.read_line("E5 | . | G5", "melody").bars == 4


def test_a_theme_moves_by_the_shortest_way_and_keeps_its_mode():
    there = theme.moved({**TUNE, "chords": "Em C Am B", "bass": "E1 - . D1"}, "D")
    assert there["key"] == "D minor" and theme.read_line(there["melody"], "melody").notes[0].midi == 74
    assert there["chords"].split() == ["Dm", "Bb", "Gm", "A"]
    assert min(n.midi for n in theme.read(there).bass.notes) >= 26
    assert theme.moved(there, "E minor")["melody"].split()[0] == "E5"
    assert theme.moved({"key": "C major", "chords": "C G"}, "D minor")["key"] == "D major"


@pytest.mark.parametrize(("raw", "message"), [
    ([], "a theme is an object"), ({"tune": "E5"}, "no 'tune'"), ({"key": "E minor"}, "needs a melody"),
    ({"melody": "E5 - G5"}, "bar 1 has 3 tokens"), ({"melody": "E5 H5"}, "cannot read 'H5'"), ({"melody": ". . | -"}, "has no notes"),
    ({"melody": "E5 | " * 17}, "the limit is 16"), ({"melody": MELODY, "key": "H"}, "key must look like"),
    ({"chords": "Em C Am"}, "give 1, 2, 4"), ({"drums": {"cowbell": "x"}}, "drums must map"), ({"drums": {"kick": "x.."}}, "16 cells a bar"),
    ({"drums": {"kick": " | ".join(["x..."] * 5)}}, "at most 4 bars"), ({"melody": MELODY, "drop": "loud"}, "theme.drop must be one of none, answer, riff"),
    ({"growl": {"start_s": 1}}, "at least a file"),
])
def test_mistakes_in_a_theme_say_what_is_wrong(raw, message):
    with pytest.raises(ValueError, match=message.replace(".", r"\.")):
        theme.read(raw)


def test_the_chords_under_a_tune_fit_it():
    line = theme.read_line("C5 - E5 - | F5 - A5 - | G5 - B5 - | E5 - C5 -", "melody")
    assert [c.title for c in theme.harmonise("C major", line, 4)] == ["C", "F", "G", "C"]
    first = theme.pages(theme.read({"key": "C major", "melody": line.text()}))
    other = theme.pages(theme.read({"key": "C major", "melody": line.text()}), other=True)
    assert len(first) == len(other) == 1 and first != other


# --- a track written from it ------------------------------------------------------------------------


@pytest.mark.parametrize("style", compose.STYLES)
@pytest.mark.parametrize("drop", theme.DROPS)
def test_every_style_can_be_written_from_a_theme(style, drop):
    brought = {**TUNE, "chords": "Em C Am B", "bass": "E1 - . E1 | G1 - . .", "drop": drop,
               "drums": {"kick": "x.....x...x.....", "snare": "....x.......x...", "top": "x.x.x.x.x.x.x.x."}}
    spec = compose.idea(style, seed=2, form="short", theme=brought)
    song = load(spec)
    assert spec["key"].startswith("E minor") and spec["notes"]["theme"] == brought
    assert song.hits("lead") and not any(lane for name, lane in lanes(spec, "lead").items() if name.startswith("Drop"))
    assert not any(lane for name, lane in lanes(spec, "music").items() if name.startswith("Drop"))
    kicks = {(step % 16) for step, _, _, sound in played(spec, "drums", "Drop 1A") if sound.startswith("kick")}
    assert {0, 6, 10} <= kicks


def test_the_drops_stay_the_same_unless_the_tune_is_wanted_there(track, sung):
    plain = {layer: played(track, layer, "Drop 1A") for layer in ("drums", "sub", "growl")}
    assert {layer: played(sung, layer, "Drop 1A") for layer in plain} == plain
    riff = compose.idea("roller", seed=3, form="short", theme={**TUNE, "drop": "riff"})
    answer = compose.idea("roller", seed=3, form="short", theme={**TUNE, "drop": "answer"})
    assert played(riff, "sub", "Drop 1A") != plain["sub"] and played(answer, "growl", "Drop 1A+") != played(track, "growl", "Drop 1A+")


def test_a_theme_can_come_in_another_key():
    spec = compose.idea("roller", seed=3, form="short", key="G minor", theme=TUNE)
    assert spec["key"].startswith("G minor") and spec["notes"]["theme"]["melody"].startswith("G5")


# --- one part of a track ----------------------------------------------------------------------------


def test_sections_are_found_by_name_or_by_how_it_starts(track):
    assert [edit.names(track)[i] for i in edit.pick(track, ["drop 1a"])] == ["Drop 1A"]
    assert [edit.names(track)[i] for i in edit.pick(track, ["Drop 1"])] == ["Drop 1A", "Drop 1A+", "Drop 1B", "Drop 1B+"]
    assert edit.pick(track, None) == list(range(len(track["sections"])))
    with pytest.raises(ValueError, match="no section 'Bridge'; there are Intro 1"):
        edit.pick(track, ["Bridge"])


def test_a_new_take_of_a_layer_changes_nothing_else(track):
    made = edit.rewrite(track, {"reroll": {"growl": 9}}, ["Drop 1A"], ["growl"])
    assert played(made, "growl", "Drop 1A") != played(track, "growl", "Drop 1A")
    for name in edit.names(track):
        for layer in LAYERS:
            if (name, layer) != ("Drop 1A", "growl"):
                assert played(made, layer, name) == played(track, layer, name)
    assert edit.differing(track, made) == ["Drop 1A"]


def test_what_was_set_by_hand_survives_a_rewrite(track):
    mine = edit.louder(edit.louder(track, "growl", 3, ["Drop 1A"]), "drums", -2)
    mine["patterns"]["drums"]["beat"]["kick"] = "x.....x........."
    made = edit.rewrite(mine, {"reroll": {"growl": 9}})
    assert made["mix"]["drums"] == track["mix"]["drums"] - 2 and made["patterns"]["drums"]["beat"]["kick"] == "x.....x........."
    level = next(s for s in made["sections"] if s["name"] == "Drop 1A")["level"]["growl"]
    assert level == 3 or level == [3, 3]
    assert made["notes"]["reroll"] == {"growl": 9}
    again = edit.rewrite(made, {"reroll": {"sub": 4}})
    assert again["notes"]["reroll"] == {"growl": 9, "sub": 4} and played(again, "growl", "Drop 1B") == played(made, "growl", "Drop 1B")


def test_other_takes_are_all_different_and_new_ones_come_when_asked_again(track):
    assert edit.takes(track, "vocal") == edit.takes(track, "fx") == []  # a roller has no vocals, and effects follow the form
    for layer in ("drums", "sub", "growl", "music"):
        first, second = edit.takes(track, layer), edit.takes(track, layer, turn=1)
        assert first and all(load(one["spec"]) and one["name"] for one in first + second)
        heard = [str([played(one["spec"], layer, name) for name in edit.names(track)]) + str(one["spec"]["sounds"]) for one in first + second]
        assert len(set(heard)) >= len(heard) - 1, layer
        assert all(set(edit.differing(track, one["spec"])) for one in first)


def test_the_track_can_go_another_way():
    whole = compose.idea("jump_up", seed=3, second="rolling")
    first, again, last = (edit.takes(whole, "form", turn=turn) for turn in range(3))
    assert [one["name"] for one in first] == ["second drop like the first", "second drop bass first", "second drop half time"]
    assert [one["name"] for one in again] == ["second drop false start", *["other fills and answers"] * 2]
    assert {one["name"] for one in last} == {"other fills and answers"} and len({str(one["spec"]) for one in first + again + last}) == 9
    for one in first:
        assert all(name.startswith("Drop 2") for name in edit.differing(whole, one["spec"])), one["name"]
    # The first drop alone has only its fills and answers to change.
    here = edit.takes(whole, "form", ["Drop 1"])
    assert {one["name"] for one in here} == {"other fills and answers"}
    assert all(name.startswith("Drop 1") for one in here for name in edit.differing(whole, one["spec"]))
    assert edit.takes({part: value for part, value in whole.items() if part != "notes"}, "form") == []


def test_a_track_from_before_there_were_ways_keeps_its_second_drop():
    old = compose.idea("roller", seed=3, second="same")
    del old["notes"]["second"]
    made = edit.rewrite(old, {"reroll": {"growl": 9}})
    assert made["notes"]["second"] == "same" and lanes(made, "drums") == lanes(old, "drums")
    turned = edit.rewrite(old, {"second": "false start"}, ["Drop 2"])
    changed = edit.differing(old, turned)
    assert changed and all(name.startswith("Drop 2") for name in changed)


def test_the_tune_has_other_sounds_only_when_there_is_one(track, sung):
    assert edit.takes(track, "lead") == []
    made = edit.takes(sung, "lead")
    assert len({str(one["spec"]["sounds"]["lead"]) for one in made} | {str(sung["sounds"]["lead"])}) == 4
    with pytest.raises(ValueError, match="layer must be one of drums"):
        edit.takes(track, "piano")


def test_a_layer_is_switched_off_and_on_again(track):
    off = edit.switch(track, "growl", False, ["Drop 1"])
    assert not any(lane for name, lane in lanes(off, "growl").items() if name.startswith("Drop 1"))
    assert load(off) and edit.rewrite(off, {"reroll": {"sub": 2}})["notes"]["off"] == off["notes"]["off"]
    back = edit.switch(off, "growl", True)
    assert back["sections"] == track["sections"] and "off" not in back["notes"]


def test_levels_stay_in_range(track):
    assert edit.louder(edit.louder(track, "sub", 10), "sub", 10)["mix"]["sub"] == 12
    faded = edit.louder(track, "drums", -1.5, ["Build 1"])
    assert next(s for s in faded["sections"] if s["name"] == "Build 1")["level"]["drums"] == [-5.5, -1.5]


def test_a_hummed_line_is_placed_as_it_is(track):
    made = edit.place(track, {"key": "A minor", "bass": "A1 - . A1 - . C2 -"}, ["Drop 1A"])
    # In the key of the track, down where a sub plays.
    assert [midi for _, _, midi, _ in played(made, "sub", "Drop 1A")][:3] == [28, 28, 31]
    assert played(made, "sub", "Drop 1B") == played(track, "sub", "Drop 1B")
    beat = edit.place(track, {"drums": {"kick": "x..x..x.........", "snare": "....x.......x..."}}, ["Drop 1A"])
    assert {step for step, _, _, sound in played(beat, "drums", "Drop 1A") if sound == "kick" and step < 16} == {0, 3, 6}
    tune = edit.place(track, TUNE, ["Outro"])
    assert played(tune, "lead", "Outro") and not played(tune, "lead", "Intro 1") and load(tune)


def test_a_theme_is_added_and_taken_away_again(track):
    added = edit.rewrite(track, {"theme": TUNE})
    assert added["notes"]["theme"]["melody"] == MELODY and played(added, "lead", "Intro 1")
    # What comes in another key moves into the track's, and a new key takes everything along.
    more = edit.rewrite(added, {"theme": {"key": "G minor", "bass": "G1 - . G1"}})["notes"]["theme"]
    assert more["key"] == "E minor" and more["bass"].startswith("E1")
    assert theme.read_line(more["melody"], "melody") == theme.read_line(MELODY, "melody")
    moved = edit.rewrite(added, {"key": "G minor"})
    assert moved["key"].startswith("G minor") and moved["notes"]["theme"]["melody"].startswith("G5")
    gone = edit.rewrite(added, {"theme": {"melody": None}})
    assert not any(lanes(gone, "lead").values()) and not gone["notes"].get("theme")


def test_a_choice_keeps_what_happened_since_it_was_offered(track):
    offered = edit.rewrite(track, {"reroll": {"growl": 9}}, ["Drop 1A"])
    meanwhile = edit.louder(edit.rewrite(track, {"reroll": {"sub": 5}}, ["Drop 1A"]), "drums", 2)
    made = edit.carry(meanwhile, track, offered)
    assert played(made, "growl", "Drop 1A") == played(offered, "growl", "Drop 1A")
    assert played(made, "sub", "Drop 1A") == played(meanwhile, "sub", "Drop 1A") and made["mix"]["drums"] == track["mix"]["drums"] + 2


def test_a_loop_is_only_its_sections_twice(track):
    part = edit.only(track, edit.pick(track, ["Drop 1A"]), 2)
    assert edit.names(part) == ["Drop 1A", "Drop 1A (2)"] and load(part).bars == 16
    assert "lead" not in part["patterns"] and "music" not in part["patterns"]


def test_a_track_nobody_composed_can_be_rewritten_too():
    plain = {"title": "Mine", "bpm": 172, "key": "F minor", "patterns": {"drums": {"a": {"kick": "x.......", "snare": "....x..."}}, "sub": {"a": "F1 - . F1"}},
             "sections": [{"name": "Drop", "bars": 8, "drums": "a", "sub": "a"}]}
    kept = copy.deepcopy(plain)
    made = edit.rewrite(plain, {"reroll": {"sub": 3}}, layers=["sub"])
    assert played(made, "drums", "Drop") == played(plain, "drums", "Drop") and played(made, "sub", "Drop") != played(plain, "sub", "Drop")
    assert plain == kept


def test_midi_range_stays_valid_when_moving_extreme_notes():
    moved = theme.moved({"key": "E minor", "melody": "C-1 - G9 -"}, "A minor")
    parsed = theme.read(moved)
    assert all(0 <= n.midi <= 127 for n in parsed.melody.notes)
    moved_down = theme.moved({"key": "E minor", "melody": "C-1 - G9 -"}, "B minor")
    parsed_down = theme.read(moved_down)
    assert all(0 <= n.midi <= 127 for n in parsed_down.melody.notes)
    assert theme.in_lead(theme.Line(1, ())) == theme.Line(1, ())
    assert theme.in_bass(theme.Line(1, ())) == theme.Line(1, ())
    with pytest.raises(ValueError, match="midi"):
        theme.of_take({"kind": "melody", "bars": 1, "key": "E minor", "notes": [{"step": 0, "length": 4, "midi": 140}]})


def test_thirty_two_chords_without_melody_span_two_pages():
    t = theme.read({"key": "E minor", "chords": " ".join(["Em", "C"] * 16)})
    assert t.pages == 2
    pages = theme.pages(t)
    assert len(pages) == 2 and all(len(page) == 16 for page in pages)


def test_speaking_finds_notes_when_bar_zero_is_silent():
    line = theme.read_line(". | . | E5 - - - | G5 - - -", "melody")
    a, b = theme.riffs(line, 28)
    assert a.strip(". ") and b.strip(". ")


@pytest.mark.parametrize("raw", [
    {"drums": {"kick": 1234}},
    {"melody": MELODY, "sound": 42},
    {"growl": {"file": ""}},
    {"growl": {"file": "a.wav", "step": True}},
    {"growl": {"file": "a.wav", "length_s": 0}},
    {"voice": {"file": "", "bars": 4, "lines": [{"at": 0, "length": 4, "warp": [[0, 0], [4, 1]]}]}},
    {"voice": {"file": "a.wav", "bars": True, "lines": [{"at": 0, "length": 4, "warp": [[0, 0], [4, 1]]}]}},
    {"voice": {"file": "a.wav", "bars": 4, "lines": "not a list"}},
    {"voice": {"file": "a.wav", "bars": 4, "lines": [{"at": 0, "length": True, "warp": [[0, 0], [4, 1]]}]}},
    {"voice": {"file": "a.wav", "bars": 4, "lines": [{"at": 0, "length": 4, "warp": [[0, 0.0], [float("nan"), 1.0]]}]}},
    {"voice": {"file": "a.wav", "bars": 4, "lines": [{"at": 0, "length": 4, "warp": [[1, 0.0], [4, 1.0]]}]}},
    {"voice": {"file": "a.wav", "bars": 4, "lines": [{"at": 62, "length": 40, "warp": [[0, 0.0], [40, 1.0]]}]}},
    {"voice": {"file": "a.wav", "bars": 4, "lines": [
        {"at": 0, "length": 12, "warp": [[0, 0.0], [12, 1.0]]},
        {"at": 0, "length": 8, "warp": [[0, 1.0], [8, 2.0]]},
    ]}},
    {"voice": {"file": "a.wav", "bars": 4, "chops": [{"length": 2, "warp": [[0, 0.0], [2, 0.2]]}]}},
    {"voice": {"file": "a.wav", "bars": 4, "chops": [{"length": 2, "warp": [[0, 0.0], [2, 0.2]], "midi": 200}]}},
    {"voice": {"file": "a.wav", "bars": 4, "lines": [{"at": 0, "length": 4, "warp": [[0, 0], [4, 1]]}], "semitones": 20}},
    {"voice": {"file": "a.wav", "bars": 4, "lines": [{"at": 0, "length": 4, "warp": [[0, 0], [4, 1]]}], "tune": 2.0}},
])
def test_model_supplied_bad_theme_values_are_rejected(raw):
    with pytest.raises(ValueError):
        theme.read(raw)
