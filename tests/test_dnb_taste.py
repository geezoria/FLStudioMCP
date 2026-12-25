"""Sounds turned by ear: the axes (`dnb/tones.py`), the search (`dnb/hunt.py`), what is learned from the picks (`dnb/taste.py`), and all of it in a jam."""

from __future__ import annotations

import json
import math
import random
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pytest

np = pytest.importorskip("numpy")
pytest.importorskip("scipy")

from fl_studio_mcp.dnb import compose, edit, fit, hunt, jam_server, spec, taste, tones  # noqa: E402
from fl_studio_mcp.dnb.jam import Jam  # noqa: E402
from fl_studio_mcp.dnb.taste import Taste  # noqa: E402


@pytest.fixture(scope="module")
def track():
    return compose.idea("roller", seed=3, form="short", key="E minor", sounds="synth", title="Mine")


@pytest.fixture
def jam(tmp_path, monkeypatch, track):
    monkeypatch.setenv("FLMCP_STATE_DIR", str(tmp_path / "state"))
    return Jam.begin(json.loads(json.dumps(track)), tmp_path / "tracks")


def where(track, layer, part=None, sections=None):
    return tones.positions(track, edit.sounds(track, layer, sections, part), pitched=layer != "drums")


# --- the axes -------------------------------------------------------------------------------------


@pytest.mark.parametrize("style", sorted(compose.STYLES))
def test_what_the_generator_writes_is_the_middle_of_every_axis(style):
    found = [taste.traits(compose.idea(style, seed=seed, form="short")) for seed in (1, 2, 3)]
    for trait in found[0]:
        assert abs(sum(one.get(trait, 0) for one in found) / 3) < 0.95, trait
    assert {"kick.hard", "snare.bright" if "snare.bright" in found[0] else "snare.punch", "drums.busy", "sub.held"} <= set(found[0])


def test_a_sound_goes_where_it_is_turned_and_nothing_else_does(track):
    was, darker = where(track, "growl"), edit.tone(track, "growl", {"bright": -0.4})
    now = where(darker, "growl")
    assert now["bright"] == pytest.approx(was["bright"] - 0.4, abs=0.06)
    assert all(now[axis] == pytest.approx(was[axis], abs=0.05) for axis in was if axis != "bright")
    assert darker["patterns"] == track["patterns"] and where(darker, "sub") == where(track, "sub")
    spec.load(darker)
    assert where(edit.tone(darker, "growl", {"bright": 0.4}), "growl")["bright"] == pytest.approx(was["bright"], abs=0.05)


def test_one_drum_is_turned_in_one_section_only(track):
    out = edit.tone(track, "drums", {"length": 0.5}, ["Drop 1A"], "snare")
    assert edit.differing(track, out) == ["Drop 1A"]
    assert where(out, "drums", "snare", ["Drop 1A"])["length"] > where(track, "drums", "snare", ["Drop 1A"])["length"] + 0.3
    assert where(out, "drums", "kick", ["Drop 1A"]) == where(track, "drums", "kick", ["Drop 1A"])


def test_a_sound_stops_where_its_voice_does(track):
    far = edit.tone(track, "drums", {axis: 9 for axis in where(track, "drums", "kick")}, part="kick")
    spec.load(far)
    room = tones.room(track, edit.sounds(track, "drums", None, "kick"), pitched=False)
    assert all(low < high for low, high in room.values())
    assert all(at <= room[axis][1] + 0.6 for axis, at in where(far, "drums", "kick").items())


@pytest.mark.parametrize(("layer", "steps", "part", "message"), [
    ("growl", {"loud": 1}, None, "there is no 'loud'; a sound can be bright"), ("growl", {"bright": 1}, "kick", "only the drums have parts"),
    ("lead", {"bright": 1}, None, "the lead plays nothing there"),
])
def test_what_a_sound_cannot_be_is_said(track, layer, steps, part, message):
    with pytest.raises(ValueError, match=message):
        edit.tone(track, layer, steps, part=part)


def test_steps_have_words():
    assert tones.words({"bright": -0.5, "length": 0.2, "ring": 0.05}) == "darker, a bit longer"
    assert tones.words({"rough": 1.2}) == "much rougher" and tones.words({}) == "about the same"
    assert taste.text("music.space", 0.5) == "roomier pads" and taste.text("drums.busy", -0.2) == "a bit sparser drums"


# --- searching ------------------------------------------------------------------------------------


def test_a_round_is_spread_around_the_center_and_never_leaves_the_room():
    room = {"bright": (-1.0, 1.0), "rough": (-0.2, 0.4), "length": (0.0, 0.02)}
    found = hunt.around({"bright": 0.0, "rough": 0.1, "length": 0.0}, room, 0.9, seed=4)
    assert len(found) == 5 and all(one["length"] == 0 and -0.2 <= one["rough"] <= 0.4 and -1 <= one["bright"] <= 1 for one in found)
    assert min(math.dist(a.values(), b.values()) for a in found for b in found if a is not b) > 0.2
    assert found == hunt.around({"bright": 0.0, "rough": 0.1, "length": 0.0}, room, 0.9, seed=4)
    assert hunt.around({"length": 0.0}, {"length": (0.0, 0.02)}, 0.9) == []


def test_a_round_leans_to_what_is_liked_but_for_one():
    room = {axis: (-1.0, 1.0) for axis in ("bright", "rough", "length", "ring")}
    center = dict.fromkeys(room, 0.0)
    plain, leaning = (hunt.around(center, room, 0.9, seed=9, liked=liked) for liked in (None, {"bright": -0.8}))
    assert sum(one["bright"] for one in leaning[:4]) < sum(one["bright"] for one in plain[:4]) - 0.5


# --- learning -------------------------------------------------------------------------------------


def picks(ideal, count, seed=1, noise=0.5):
    """What somebody with this ideal would pick from five sounds each time."""
    rng, out = random.Random(seed), []
    for _ in range(count):
        options = [{name: rng.uniform(-1, 1) for name in ideal} for _ in range(5)]
        liking = [-3 * sum((one[name] - ideal[name]) ** 2 for name in ideal) + noise * rng.gauss(0, 1) for one in options]
        out.append((options, liking.index(max(liking))))
    return out


def test_picks_tell_what_is_liked():
    ideal = {"growl.bright": -0.6, "growl.rough": 0.5, "snare.length": 0.0}
    found = taste.lean(picks(ideal, 14), [1.0] * 14)
    assert found.ideal["growl.bright"] < -0.3 and found.ideal["growl.rough"] > 0.2 and abs(found.ideal["snare.length"]) < 0.25
    assert "growl.bright" in found.told() and "snare.length" not in found.told()
    assert found.at("growl").keys() == {"bright", "rough"}
    assert found.far({"growl.bright": -0.6}) < found.far({"growl.bright": 0.6}) and found.far({"kick.hard": 1}) == 0


def test_nothing_is_claimed_without_a_reason():
    assert taste.lean([], []) == taste.Leaning({}, {})
    rng, claimed = random.Random(2), 0
    for seed in range(20):
        random_picks = [(options, rng.randrange(5)) for options, _ in picks({"a": 0, "b": 0, "c": 0}, 10, seed)]
        claimed += len(taste.lean(random_picks, [taste._OLD] * 10).told())
    assert claimed <= 6  # of 60


def test_what_all_options_share_says_nothing():
    assert taste.compared([{"a.x": 0.1, "b.y": 0.3, "c.z": 1}, {"a.x": 0.12, "b.y": 0.5}]) == [{"b.y": 0.3}, {"b.y": 0.5}]


def learned(folder, count=8, trait="growl.bright", at=-0.7):
    mine = Taste(folder)
    for n in range(count):
        mine.learn([{trait: 0.0}, {trait: at}, {trait: -at}], 1, f"Other/o{n}")
    return mine


def test_a_taste_is_told_corrected_and_switched_off(tmp_path):
    mine = learned(tmp_path)
    assert mine.told() == {"on": True, "picks": 8, "leans": [{"trait": "growl.bright", "text": "much darker growl"}], "said": []}
    mine.correct({"say": " loves ragga shouts ", "forget": "growl.bright"}, by="agent")
    told = mine.told()
    assert told["leans"] == [] and told["said"][0] | {"at": 0} == {"id": 1, "text": "loves ragga shouts", "by": "agent", "at": 0}
    learned(tmp_path, 1)  # A pick after that counts again.
    assert mine.leaning().ideal["growl.bright"] < 0
    mine.correct({"on": False})
    learned(tmp_path, 3)
    assert len(mine.read()["picks"]) == 1 and mine.leaning().ideal == {}
    mine.correct({"on": True, "forget": 1})
    mine.correct({"forget": "all"})
    assert mine.told() == {"on": True, "picks": 0, "leans": [], "said": []}


@pytest.mark.parametrize(("said", "message"), [
    ({"say": "  "}, "empty"), ({"forget": 7}, "no note 7"), ({"forget": "growl.loud"}, "nothing called 'growl.loud'"), ({"learn": 1}, "not 'learn'"),
])
def test_a_wrong_correction_is_refused(tmp_path, said, message):
    with pytest.raises(ValueError, match=message):
        Taste(tmp_path).correct(said)


def test_a_broken_file_is_an_empty_taste(tmp_path):
    (tmp_path / "taste.json").write_text("{oops", encoding="utf-8")
    assert Taste(tmp_path).told()["picks"] == 0


def test_a_new_track_is_turned_part_of_the_way(tmp_path, track):
    assert Taste(tmp_path).towards(track) == (track, "")
    out, words = learned(tmp_path).towards(track)
    was, now = where(track, "growl")["bright"], where(out, "growl")["bright"]
    assert "growl" in words and now < was and out["patterns"] == track["patterns"]
    spec.load(out)


# --- in a jam -------------------------------------------------------------------------------------


def test_a_search_gets_closer_round_by_round(jam):
    first = jam.hunt("growl", ["Drop 1"])
    assert len(first["options"]) == 5 and first["search"]["id"] == "o1" and first["traits"][0].keys() <= {f"growl.{axis}" for axis in tones.AXES}
    second = jam.closer("o1", 2)
    assert second["options"][0] == "the one you liked" and len(second["options"]) == 6 and second["search"]["reach"] < first["search"]["reach"]
    assert jam.option("o2", 0)["sounds"] == jam.option("o1", 2)["sounds"]
    others = jam.closer("o2")
    assert others["search"]["center"] == second["search"]["center"] and others["search"]["reach"] == second["search"]["reach"]
    assert others["options"][1:] != second["options"][1:]
    back = jam.closer("o3", -1)
    assert back["search"] | {"steps": 0} == {"id": "o1", "part": None, "round": 4, "reach": hunt.nearer(second["search"]["reach"], False), "center": {}, "steps": 0}
    assert len(jam.state()["versions"]) == 1
    jam.pick("o4", 0)
    state = jam.state()
    assert [(one["picked"], one.get("then")) for one in state["offers"]] == [(2, "o2"), (-1, "o3"), (-1, "o4"), (0, None)]
    assert state["versions"][-1]["what"].startswith("growl: ") and state["versions"][-1]["what"].endswith(" in Drop 1")
    assert [(one["search"], one["picked"]) for one in jam.taste.read()["picks"]] == [("Mine/o1", 3), ("Mine/o1", 0), ("Mine/o1", 1)]
    with pytest.raises(ValueError, match="o4 is not a search that goes on"):
        jam.closer("o4", 1)


def test_work_goes_on_while_a_sound_is_looked_for(jam):
    jam.hunt("drums", part="kick")
    jam.louder("sub", -2)
    jam.closer("o1", 0)
    jam.pick("o2", 0)
    now = jam.spec()
    assert now["mix"]["sub"] == jam.spec(2)["mix"]["sub"] and where(now, "drums", "kick") != where(jam.spec(1), "drums", "kick")
    assert where(now, "drums", "snare") == where(jam.spec(1), "drums", "snare")


def test_a_search_needs_something_to_turn(jam):
    with pytest.raises(ValueError, match="nothing to turn"):
        jam.hunt("lead")
    with pytest.raises(ValueError, match="is not a search"):
        jam.offer([{"name": "a", "changes": {"mix": {"fx": -3}}}])
        jam.closer("o1", 0)
    assert jam.state()["offers"][0]["id"] == "o1"


def test_takes_are_ranked_by_taste_and_only_the_persons_picks_count(jam):
    plain = jam.others("growl", ["Drop 1"])
    jam.pick("o1", 1, by="agent")
    assert jam.taste.read()["picks"] == []
    learned(jam.home.parent, trait="growl.busy", at=-0.8)
    jam.go("undo")
    ranked = jam.others("growl", ["Drop 1"])
    assert len(plain["options"]) == len(ranked["options"]) == 3
    jam.pick(ranked["id"], None)
    assert jam.taste.read()["picks"][-1]["picked"] == 0


def test_a_tone_is_a_move_and_an_option(jam):
    jam.move({"tone": {"growl": {"bright": -0.5}, "snare": {"length": 0.4}}}, "darker", ["Drop 1A"])
    assert edit.differing(jam.spec(1), jam.spec()) == ["Drop 1A"]
    jam.offer([{"name": "rough", "tone": {"sub": {"rough": 0.5}}}])
    with pytest.raises(ValueError, match="no 'bass' to change the sound of"):
        jam.move({"tone": {"bass": {"bright": 1}}}, "x")


def test_the_start_of_a_track_is_turned_in_a_version_of_its_own(tmp_path, jam):
    assert jam.to_taste() == "" and len(jam.state()["versions"]) == 1
    learned(jam.home.parent)
    words = jam.to_taste()
    assert jam.state()["versions"][-1]["what"] == f"to your taste: {words}" and "growl" in words
    first = jam.spec(1)
    jam.go("undo")
    assert jam.spec() == first


def test_the_page_reads_and_corrects_the_taste(jam):
    learned(jam.home.parent)
    page = jam_server.JamServer(jam.home.parent, port=0)
    try:
        assert page.taste({})["leans"][0]["trait"] == "growl.bright"
        assert page.correct({"forget": "growl.bright"})["leans"] == []
        assert page.hunt({"track": "Mine", "layer": "drums", "part": "hats"})["search"]["part"] == "hats"
        assert page.closer({"track": "Mine", "offer": "o1", "i": 0})["search"]["round"] == 2
        assert page.closer({"track": "Mine", "offer": "o2"})["search"]["round"] == 3
    finally:
        page._httpd.server_close()


# --- hardening: tones, hunt, taste, fit -----------------------------------------------------------


def test_tones_handles_cycles_extreme_steps_and_deterministic_order():
    with pytest.raises(ValueError, match="cycle"):
        tones.described({"sounds": {"a": {"base": "b"}, "b": {"base": "a"}}}, "a")
    huge = tones.moved({"sounds": {"kick": {"voice": "kick"}}}, ["kick"], {"length": 5000})
    assert huge["sounds"]["kick"]["length_ms"] == 400.0
    with pytest.raises(ValueError, match="finite number"):
        tones.moved({"sounds": {"kick": {"voice": "kick"}}}, ["kick"], {"length": float("nan")})
    out = tones.moved({"sounds": {}}, ["snare", "kick"], {"hard": 0.4}, pitched=False)
    assert list(out["sounds"]) == ["snare", "kick"]


def test_hunt_at_boundary_with_strong_taste_still_offers_distinct_options():
    room = {"bright": (-1.0, 1.0)}
    center = {"bright": -1.0}
    found = hunt.around(center, room, 0.9, liked={"bright": -1.0}, seed=1)
    assert len(found) == 5
    assert all(abs(one["bright"] - center["bright"]) > 0.05 for one in found)
    assert min(abs(a["bright"] - b["bright"]) for i, a in enumerate(found) for j, b in enumerate(found) if i < j) > 0.01
    assert hunt.around(center, room, 0.9, count=0) == []
    assert len(hunt.around(center, room, 0.9, count=200)) <= 150
    # Missing axis in `tried` must not raise KeyError.
    assert len(hunt.around({"bright": 0.0, "rough": 0.0}, {"bright": (-1, 1), "rough": (-1, 1)}, 0.5, tried=[{"bright": 0.2}])) == 5


@pytest.mark.parametrize("payload", [
    {"on": True, "picks": [{"options": [{"growl.bright": -0.5}, {"growl.bright": 0.5}], "picked": 0}], "said": []},
    {"on": True, "picks": [{"search": "x", "options": [{"growl.bright": -0.5}], "picked": 5}], "said": []},
    {"on": True, "picks": [{"search": "x", "options": [{"growl.bright": -0.5}, {"growl.bright": 0.5, "growl.rough": 0.3}], "picked": 0}], "said": []},
    {"on": True, "picks": [{"search": "x", "options": [{"growl.bogus": -0.9}, {"growl.bogus": 0.9}], "picked": 0}] * 8, "said": []},
    {"on": True, "picks": [{"search": "x", "options": [{"growl.bright": 1e6}, {"growl.bright": -1e6}], "picked": 0}] * 4, "said": []},
    {"on": "notabool", "picks": "bad", "said": ["loves ragga", {"id": "bad", "text": "ok"}]},
])
def test_hand_edited_or_corrupt_taste_json_never_crashes(tmp_path, payload):
    (tmp_path / "taste.json").write_text(json.dumps(payload), encoding="utf-8")
    mine = Taste(tmp_path)
    told = mine.told()
    assert isinstance(told["leans"], list) and isinstance(told["said"], list)
    assert all(math.isfinite(v) for v in mine.leaning().ideal.values())
    mine.say("still works", "you")


def test_taste_forget_bool_correct_atomicity_and_concurrency(tmp_path):
    mine = learned(tmp_path, count=4)
    mine.say("keep me", "you")
    with pytest.raises(ValueError, match="cannot forget"):
        mine.forget(True)
    assert len(mine.read()["said"]) == 1
    # Atomic correct: invalid `say` must not apply `forget`.
    with pytest.raises(ValueError, match="empty"):
        mine.correct({"forget": "all", "say": "   "})
    assert len(mine.read()["picks"]) == 4
    # `lean` skips zero/negative weights without NaN.
    assert taste.lean([([{"a": -0.5}, {"a": 0.5}], 0)], [0.0]) == taste.Leaning({}, {})
    # Concurrent writers + switch(False) keep taste.json valid.
    with ThreadPoolExecutor(max_workers=4) as pool:
        futs = [pool.submit(mine.learn, [{"growl.bright": -0.5}, {"growl.bright": 0.5}], 0, f"s{i}") for i in range(6)]
        futs.append(pool.submit(mine.switch, False))
        for fut in futs:
            fut.result()
    assert json.loads((tmp_path / "taste.json").read_text(encoding="utf-8"))["on"] is False


def test_fit_chroma_silence_lowercase_relative_and_empty_inputs():
    key, sure = fit.key_of_chroma(np.zeros(12))
    assert key == "C minor" and sure == 0.0 and math.isfinite(sure)
    assert fit.relative("f# major") == "D# minor"
    assert fit.tuned([], []) == fit.Tuned((), 0, "C minor", 0.0)
    with pytest.raises(ValueError, match="key"):
        fit.scale_of("   ")
    with pytest.raises(ValueError, match="key"):
        fit.relative("")


def test_a_taste_that_cannot_be_read_is_never_written_over(tmp_path, monkeypatch):
    mine = Taste(tmp_path)
    mine.say("darker", "you")
    before = mine.file.read_bytes()

    def busy(self, *args, **kwargs):
        raise PermissionError(13, "busy", str(self))

    with monkeypatch.context() as patch:
        patch.setattr(Path, "read_text", busy)
        with pytest.raises(PermissionError):
            mine.say("brighter", "you")
        assert mine.told()["said"] == []
    assert mine.file.read_bytes() == before


def test_taste_degrades_cleanly_without_numpy(tmp_path, monkeypatch):
    import sys

    mine = learned(tmp_path, count=6)
    mine.say("loves ragga shouts", "agent")
    monkeypatch.setitem(sys.modules, "numpy", None)
    assert taste.lean([([{"growl.bright": -0.5}, {"growl.bright": 0.5}], 1)], [1.0]) == taste.Leaning({}, {})
    told = mine.told()
    assert told["on"] is True and told["picks"] == 6 and told["leans"] == []
    assert [one["text"] for one in told["said"]] == ["loves ragga shouts"]
