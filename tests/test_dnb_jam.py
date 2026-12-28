"""A jam: the session on disk (`dnb/jam.py`), the page's server (`dnb/jam_server.py`), `flmcp jam`, and the agent's tools (`tools/dnb_jam.py`)."""

from __future__ import annotations

import asyncio
import http.client
import io
import json
import os
import socket
import subprocess
import sys
import threading
import time
import urllib.parse
from pathlib import Path

import pytest

np = pytest.importorskip("numpy")
sf = pytest.importorskip("soundfile")
pytest.importorskip("scipy")

from mcp import Client  # noqa: E402
from mcp.types import Implementation  # noqa: E402

from fl_studio_mcp import cli, state_store  # noqa: E402
from fl_studio_mcp.dnb import beside, compose, edit, jam_server, release, shelf, unmix  # noqa: E402
from fl_studio_mcp.dnb.jam import Jam, arrangement  # noqa: E402
from fl_studio_mcp.dnb.spec import load  # noqa: E402
from fl_studio_mcp.server import build_app  # noqa: E402

TUNE = {"key": "E minor", "melody": "E5 - - G5 | A5 - B5 - | A5 - G5 F#5 | E5 - - -"}
HUMMED = {"kind": "melody", "bars": 1, "bpm": 174, "key": "E minor", "heard": {},
          "notes": [{"step": 0, "length": 4, "midi": 76, "sure": 0.9}, {"step": 8, "length": 8, "midi": 79, "sure": 0.8}]}
SMALL = {
    "title": "Small", "bpm": 174, "key": "F minor",
    "patterns": {"drums": {"a": {"kick": "x.........x.....", "snare": "....x.......x..."}}, "sub": {"a": "F1 F1 F#1 F1"}},
    "sections": [{"name": "Drop", "bars": 2, "drums": "a", "sub": "a"}, {"name": "Break", "bars": 1}],
}
FAST = {"timeout": 20}


@pytest.fixture(autouse=True)
def _private_state(tmp_path, monkeypatch):
    for name in ("FLMCP_STATE_DIR", "FLMCP_USER_DATA_DIR", "FLMCP_ALLOWED_DIR"):
        monkeypatch.setenv(name, str(tmp_path / "state") if name == "FLMCP_STATE_DIR" else str(tmp_path))
    monkeypatch.setenv("FLMCP_TOOLSETS", "compact,dnb")
    monkeypatch.setattr("webbrowser.open", lambda *_: pytest.fail("a test opened the browser"))


@pytest.fixture
def folder(tmp_path):
    return tmp_path / "FL Studio" / "Projects" / "fLMCP DnB"


@pytest.fixture
def jam(folder):
    return Jam.begin(compose.idea("roller", seed=3, form="short", key="E minor", sounds="synth", title="Mine"), folder)


@pytest.fixture
def small(folder):
    return Jam.begin(json.loads(json.dumps(SMALL)), folder)


def on_disk(jam):
    return json.loads(jam.track.read_text(encoding="utf-8"))


def whistle(path, seconds=1.4, hz=659.26):
    t = np.arange(int(44100 * seconds)) / 44100
    path.parent.mkdir(parents=True, exist_ok=True)
    sf.write(path, 0.3 * np.sin(2 * np.pi * hz * t) * np.minimum(1, np.minimum(t, seconds - t) * 40), 44100)
    return path


# --- versions -------------------------------------------------------------------------------------


def test_every_change_is_a_version_and_the_track_file_is_the_current_one(jam):
    first = jam.spec()
    jam.louder("sub", 2)
    jam.switch("growl", False, ["Drop 1A"])
    state = jam.rewrite({"reroll": {"drums": 8}}, "new drums", by="agent")
    assert [(v["what"], v["by"]) for v in state["versions"]] == [
        ("the start", "you"), ("sub +2 dB", "you"), ("growl off in Drop 1A", "you"), ("new drums", "agent")]
    assert on_disk(jam) == jam.spec() and jam.spec(1) == first and jam.spec()["mix"]["sub"] == first.get("mix", {}).get("sub", 0) + 2
    for _ in range(5):  # further than there is
        jam.go("undo")
    assert on_disk(jam) == first and jam.go("redo")["at"] == 2 and jam.go(4)["at"] == 4
    with pytest.raises(ValueError, match="no version 9"):
        jam.go(9)


def test_redo_follows_the_branch_worked_on_last(jam):
    jam.louder("sub", 1)
    jam.go("undo")
    jam.louder("sub", 2)
    jam.go("undo")
    assert jam.go("redo")["at"] == 3 and jam.go("redo")["at"] == 3


def test_nothing_changed_is_no_version(jam):
    assert len(jam.push(jam.spec(), "nothing")["versions"]) == 1
    assert len(jam.push({**jam.spec(), "title": "Other"}, "a title belongs to the folder")["versions"]) == 1


def test_an_edit_of_the_file_itself_becomes_a_version(jam):
    spec = edit.louder(jam.spec(), "drums", -3)
    jam.track.write_text(json.dumps(spec), encoding="utf-8")
    state = jam.state()
    assert state["versions"][-1]["what"] == "changed in its file" and jam.spec() == spec and jam.state()["rev"] == state["rev"]


def test_a_broken_file_never_loses_anything(jam):
    good = jam.spec()
    jam.track.write_text('{"title": "Mine", ', encoding="utf-8")
    assert "not valid JSON" in jam.state()["broken"] and jam.spec() == good
    jam.louder("sub", 1)
    assert "broken" not in jam.state() and on_disk(jam) == jam.spec()
    assert (jam.dir / "broken.json").read_text(encoding="utf-8") == '{"title": "Mine", '


def test_changes_from_several_sides_at_once_all_arrive(jam):
    def work(layer):
        for _ in range(4):
            Jam(jam.home).louder(layer, 1)

    threads = [threading.Thread(target=work, args=(layer,)) for layer in ("drums", "sub", "growl")]
    before = jam.spec().get("mix", {})
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    assert len(jam.state()["versions"]) == 13 and all(jam.spec()["mix"][layer] == before.get(layer, 0) + 4 for layer in ("drums", "sub", "growl"))


def test_two_tracks_of_one_name_get_two_folders(folder):
    a, b = (Jam.begin(compose.idea("roller", seed=seed, form="drop", sounds="synth", title="Same"), folder) for seed in (1, 2))
    assert (a.home.name, b.home.name, b.spec()["title"]) == ("Same", "Same 2", "Same 2")


# --- takes ----------------------------------------------------------------------------------------


def test_a_take_can_be_corrected_used_and_thrown_away(jam):
    one = jam.add_take(HUMMED, by="you")
    assert (one["id"], one["name"], jam.theme(one)["melody"]) == ("t1", "Melody 1", "E5 - . . G5 - - -")
    fixed = [{**HUMMED["notes"][0], "midi": 77}, HUMMED["notes"][1]]
    jam.edit_take("t1", {"notes": fixed, "kind": "drums"})
    assert jam.state()["takes"][0]["take"] == {**HUMMED, "notes": fixed}
    with pytest.raises(ValueError):
        jam.edit_take("t1", {"notes": [{"step": 0, "length": 4, "midi": 500, "sure": 1}]})
    jam.use("t1", ["Outro"])
    assert "in Outro" in jam.state()["versions"][-1]["what"] and "theme" not in jam.spec()["notes"]
    jam.use("t1")
    assert jam.spec()["notes"]["theme"]["melody"].startswith("F5")
    jam.edit_take("t1", None)
    assert jam.state()["takes"] == [] and jam.add_take(HUMMED)["id"] == "t2"  # t1 stays the one thrown away
    with pytest.raises(ValueError, match="no take 't1'"):
        jam.use("t1")


def test_a_recording_is_heard_in_the_key_of_the_track_and_named_from_its_folder(jam):
    one = jam.hear(whistle(jam.dir / "takes" / "a.wav"), "melody", over_track=True)
    assert one["file"] == "jam/takes/a.wav" and {n["midi"] % 12 for n in one["take"]["notes"]} == {4}
    assert jam.sound("t1") == jam.home / "jam/takes/a.wav"


# --- offers, talk, news ---------------------------------------------------------------------------


def test_other_takes_are_offered_and_one_is_picked(jam):
    first, second = jam.others("growl", ["Drop 1"]), jam.others("growl", ["Drop 1"])
    assert [jam.option(first["id"], i) for i in range(3)] != [jam.option(second["id"], i) for i in range(3)]
    want = jam.option("o1", 1)
    jam.pick("o1", 1)
    jam.pick("o2", None)
    state = jam.state()
    assert jam.spec() == want and [o["picked"] for o in state["offers"]] == [1, -1] and len(state["versions"]) == 2
    with pytest.raises(ValueError, match="options 0 to 2, not 3"):
        jam.pick("o1", 3)
    with pytest.raises(ValueError, match="hum one first"):
        jam.others("lead")
    with pytest.raises(ValueError, match="no other takes of vocal"):
        jam.others("vocal")


def test_the_track_can_be_sent_another_way(jam, small):
    one = jam.others("form")
    assert (one["layer"], one["options"]) == ("form", ["other fills and answers"] * 3)  # The short form has one drop.
    jam.pick(one["id"], 2)
    assert jam.spec()["notes"]["reroll"]["form"] and all(not name.startswith("Break") for name in edit.differing(jam.spec(1), jam.spec()))
    with pytest.raises(ValueError, match="only a track that was written here"):
        small.others("form")


def test_a_pick_keeps_the_work_done_since_the_offer(jam):
    jam.offer([{"name": "darker", "rewrite": {"reroll": {"growl": 9}}}, {"changes": {"mix": {"drums": 3}}}], sections=["Drop 1A"], text="Which?")
    jam.louder("sub", -2)
    level = jam.spec()["mix"]["sub"]
    jam.pick("o1", 0)
    assert jam.spec()["mix"]["sub"] == level and edit.differing(jam.spec(2), jam.spec()) == ["Drop 1A"]
    assert jam.state()["offers"][0]["options"] == ["darker", "option 2"]


@pytest.mark.parametrize(("options", "message"), [
    ([], "offer 1 to 6"), ([{"name": "same", "changes": {}}], "'same' changes nothing"), ([{"name": "x", "tempo": 3}], "no move 'tempo'"),
    ([{"name": "x", "take": "t7"}], "no take 't7'"), ([{"name": "x", "changes": {"bpm": "fast"}}], "bpm"),
])
def test_an_offer_with_a_mistake_is_not_made(jam, options, message):
    with pytest.raises(ValueError, match=message):
        jam.offer(options)
    assert jam.state()["offers"] == []


def test_news_come_once_and_only_from_the_other_side(jam):
    jam.say("  more air  ", layer="growl", sections=["Drop 1A"])
    jam.say("on it", by="agent", to=1)
    jam.louder("sub", 1)
    jam.louder("sub", 1, by="agent")
    jam.add_take(HUMMED)
    jam.offer([{"name": "a", "changes": {"mix": {"fx": -3}}}])
    jam.pick("o1", 0)
    peek = jam.news(mark=False)
    news = jam.news()
    assert peek == news and [(n["text"], n["layer"], n["sections"]) for n in news["notes"]] == [("more air", "growl", ["Drop 1A"])]
    assert [v["what"] for v in news["changes"]] == ["sub +1 dB", "take: a"] and [t["id"] for t in news["takes"]] == ["t1"]
    assert [o["id"] for o in news["picks"]] == ["o1"]
    assert not any(jam.news().values())
    with pytest.raises(ValueError, match="the note is empty"):
        jam.say("  ")


@pytest.mark.timing
def test_waiting_ends_with_the_note_and_shows_that_somebody_listens(jam):
    def person():
        page = Jam(jam.home)
        while page.state()["agent"].get("until", 0) < time.time():
            time.sleep(0.05)
        page.say("hi")

    threading.Thread(target=person, daemon=True).start()
    began = time.monotonic()
    assert jam.news(seconds=60)["notes"][0]["text"] == "hi" and time.monotonic() - began < 50
    assert jam.state()["agent"]["until"] == 0


# --- listening ------------------------------------------------------------------------------------


def test_a_loop_has_its_exact_length_and_is_mixed_once(small):
    made = small.loop(["Drop"])
    audio, rate = sf.read(small.sound(f"loop:{made['id']}"))
    assert len(audio) == round(2 * 240 / 174 * rate) and made["length_s"] == round(2 * 240 / 174, 4) and -30 < made["lufs"] < 0
    stamp = small.sound(f"loop:{made['id']}").stat().st_mtime_ns
    assert small.loop(["Drop"]) == made and small.sound(f"loop:{made['id']}").stat().st_mtime_ns == stamp
    assert small.loop(["Drop"], spec=edit.louder(small.spec(), "sub", -6))["id"] != made["id"]
    assert small.loop(["Break"]) == {"id": None, "length_s": round(240 / 174, 4), "lufs": None}
    row = small.measure(["Drop"])["sections"][0]
    assert row["name"] == "Drop" and row["crest_db"] > 3 and small.measure(["Break"])["remarks"] == ["nothing plays there"]


@pytest.mark.parametrize("name", ["loop:../../Small", "loop:", "loop:0123", "s1", "t1", "../Small.json", ""])
def test_only_sounds_of_the_jam_can_be_fetched(small, name):
    with pytest.raises(ValueError):
        small.sound(name)


def test_what_the_page_draws_covers_every_section_and_layer(jam):
    drawn = arrangement(edit.switch(jam.spec(), "growl", False, ["Drop 1A"]))
    assert [s["name"] for s in drawn["sections"]] == edit.names(jam.spec())
    growl = next(layer for layer in drawn["layers"] if layer["name"] == "growl")
    where = [s["name"] for s in drawn["sections"]].index("Drop 1A")
    assert growl["cells"][where]["off"] and growl["cells"][where]["hits"] == [] and growl["cells"][where + 1]["hits"]
    assert all(0 <= hit[2] <= 1 for layer in drawn["layers"] for cell in layer["cells"] for hit in cell["hits"])
    for style, expected in (("jump_up", "pluck"), ("ragga", "whistle"), ("roller", "hollow"), ("foghorn", "saw")):
        spec = compose.idea(style, form="drop", sounds="synth", theme={"key": "F minor", "melody": "F5 - G5 -"})
        assert arrangement(spec)["theme"]["sound"] == expected
    explicit = compose.idea("jump_up", form="drop", sounds="synth", theme={"key": "F minor", "melody": "F5 - G5 -", "sound": "hollow"})
    assert arrangement(explicit)["theme"]["sound"] == "hollow"
    explicit["notes"]["theme"]["sound"] = {"type": "synth"}
    assert arrangement(explicit)["theme"]["sound"] is None


# --- the reference ---------------------------------------------------------------------------------


def finished(jam, path, change):
    """A finished track: what this one would sound like with `change` made to its spec."""
    made = jam.loop(spec=change(jam.spec()))
    path.write_bytes((jam.dir / "loops" / f"{made['id']}.wav").read_bytes())
    return path


def pushed(spec):
    return {**edit.louder(spec, "sub", 6), "master": {"drive_db": 3}}


def test_a_track_is_held_against_a_finished_one_and_takes_its_advice(small, tmp_path):
    one = small.set_reference(finished(small, tmp_path / "Big tune.wav", pushed))
    assert (one["is"], one["name"], one["version"]) == ("ready", "Big tune", 1) and one["track"]["lufs"] > one["lufs"] + 2
    assert small.state()["reference"] == one
    drive = next(i for i, item in enumerate(one["advice"]) if "limiter" in item["do"])
    assert one["advice"][drive]["drive_db"] > 0 and one["advice"][drive]["can"] and not any("growl" in item["do"] for item in one["advice"])

    state = small.follow([drive])
    assert small.spec()["master"]["drive_db"] > load(SMALL).master["drive_db"] and state["versions"][-1]["what"].startswith("like the reference: everything")
    with pytest.raises(ValueError, match="nothing in it"):
        small.follow([drive])  # It is in the track already.
    small.go("undo")
    small.follow([drive])  # Now it isn't any more.
    small.follow()
    assert "mix" in small.spec() and len(small.state()["versions"]) == 4
    with pytest.raises(ValueError, match="nothing in it"):
        small.follow()
    with pytest.raises(ValueError, match="no advice 40"):
        small.follow([40])
    # What was wrong before is less wrong now.
    assert abs((now := small.compare())["lufs"] - now["track"]["lufs"]) < abs(one["lufs"] - one["track"]["lufs"]) and now["version"] == 4


def test_the_same_moment_of_both_can_be_heard_in_turns(small, tmp_path):
    small.set_reference(finished(small, tmp_path / "x.wav", pushed))
    ours, theirs = small.loop(["Drop"]), small.beside(["Drop"])
    assert theirs["length_s"] == pytest.approx(ours["length_s"], abs=1e-3) and theirs["plays"] == [{"first": 0, "bars": 2}]
    assert theirs["lufs"] > ours["lufs"] and small.sound(f"loop:{theirs['id']}").is_file()
    assert small.beside(["Drop"], first=1)["plays"] == [{"first": 0, "bars": 2}]  # as late as it can be
    with pytest.raises(ValueError, match="no section Nowhere"):
        small.beside(["Nowhere"])


def test_a_reference_that_was_taken_away_is_not_waited_for(small, tmp_path, monkeypatch):
    path, held, begun = finished(small, tmp_path / "x.wav", pushed), threading.Event(), threading.Event()
    listen = beside.facts

    def slow(file):
        begun.set()
        assert held.wait(20)
        return listen(file)

    monkeypatch.setattr(beside, "facts", slow)
    assert small.set_reference(path, "First", wait=False)["is"] == "working" and begun.wait(20)
    with pytest.raises(ValueError, match="still being listened to"):
        small.beside(["Drop"])
    with pytest.raises(ValueError, match="already"):
        small.compare()
    small.set_reference(None)
    assert small.state()["reference"] is None
    with pytest.raises(ValueError, match="no finished track"):
        small.compare()
    second = threading.Thread(target=small.set_reference, args=(path, "Second"))
    second.start()
    held.set()
    second.join(60)
    one = small.state()["reference"]
    assert (one["name"], one["is"]) == ("Second", "ready")
    time.sleep(0.3)  # The first one ends as well, and nobody notices.
    assert small.state()["reference"] == one


def test_a_reference_nobody_can_read_says_so(small, tmp_path):
    (tmp_path / "x.mp3").write_bytes(b"not music")
    one = small.set_reference(tmp_path / "x.mp3")
    assert one["is"] == "failed" and one["why"] and "track" not in one
    with small.change() as state:
        state["reference"] |= {"is": "working", "pid": 2**22 + 1}  # no such program
    assert small.state()["reference"]["is"] == "failed" and "closed" in small.state()["reference"]["why"]


# --- the page's server ----------------------------------------------------------------------------


@pytest.fixture
def served(small, folder):
    with jam_server.JamServer(folder, port=0, build=lambda jam: {"flp_path": jam.home.name}) as server:
        yield server


def ask(server, verb, said=None, *, query=None, body=None, method=None, headers=None, token=True):
    """One request as the page makes it: (status, reply)."""
    link = http.client.HTTPConnection("127.0.0.1", server.port, timeout=30)
    path = verb if verb.startswith("/") else f"/api/{verb}"
    path += "?" + urllib.parse.urlencode(query) if query else ""
    body = json.dumps(said).encode() if said is not None else body
    head = {jam_server.TOKEN_HEADER: server.token} if token else {}
    try:
        link.request(method or ("POST" if body is not None else "GET"), path, body, {**head, **(headers or {})})
        reply = link.getresponse()
        raw = reply.read()
        return reply.status, (json.loads(raw) if "json" in (reply.getheader("Content-Type") or "") else raw), reply
    finally:
        link.close()


def test_the_page_brings_its_token_and_may_load_nothing_from_elsewhere(served):
    status, html, reply = ask(served, "/", token=False)
    assert status == 200 and served.token.encode() in html and "default-src 'none'" in reply.getheader("Content-Security-Policy")
    assert b"http" not in html.replace(b"http://www.w3.org/2000/svg", b"")
    for file in (Path(jam_server.__file__).parent / "ui").iterdir():
        name = "/" if file.name == "index.html" else f"/{file.name}"
        assert ask(served, name, token=False)[0] == 200, name


@pytest.mark.parametrize(("verb", "more", "status"), [
    ("tracks", {"token": False}, 403), ("tracks", {"token": False, "headers": {jam_server.TOKEN_HEADER: "wrong"}}, 403),
    ("tracks", {"headers": {"Host": "evil.example"}}, 403), ("/", {"headers": {"Host": "evil.example"}}, 403),
    ("go", {"said": {"track": "Small", "where": "undo"}, "headers": {"Origin": "https://evil.example"}}, 403),
    ("go", {"said": {"track": "Small", "where": "undo"}, "token": False}, 403),
    ("/", {"token": False, "headers": {"Sec-Fetch-Site": "cross-site"}}, 403),
    ("nothing", {}, 404), ("nothing", {"said": {}}, 404), ("/ui/../jam.py", {}, 404), ("/index.html", {}, 404),
    ("sound", {"query": {"track": "Small", "name": "loop:../../Small"}}, 404), ("sound", {"query": {"track": "../Small", "name": "t1"}}, 404),
    ("state", {"query": {"track": "../fLMCP DnB/Small"}}, 400), ("state", {"query": {"track": "Other"}}, 400), ("state", {}, 400),
    ("go", {"said": {"track": "Small"}}, 400), ("go", {"said": [1]}, 400), ("go", {"body": b"{"}, 400),
    ("louder", {"said": {"track": "Small", "layer": "sub", "db": "loud"}}, 400), ("louder", {"said": {"track": "Small", "layer": "piano", "db": 1}}, 400),
    ("say", {"said": {"track": "Small", "text": ""}}, 400), ("take", {"query": {"track": "Small", "kind": "opera"}, "body": b"x"}, 400),
    ("go", {"body": b"", "headers": {"Content-Length": "x"}}, 411), ("go", {"body": b"", "headers": {"Content-Length": str(2 << 20)}}, 413),
])
def test_requests_that_are_refused(served, small, verb, more, status):
    before = small.state()
    got, reply, _ = ask(served, verb, **more)
    assert got == status, reply
    assert not reply["ok"] and reply["error"]
    assert small.state() == before


def test_a_session_through_the_page(served, small, folder):
    def do(verb, **said):
        status, reply, _ = ask(served, verb, {"track": "Small", **said})
        assert status == 200, reply
        return reply

    status, reply, _ = ask(served, "tracks")
    assert [t["name"] for t in reply["tracks"]] == ["Small"] and reply["folder"] == str(folder) and "roller" in reply["styles"]
    do("louder", layer="sub", db=-1.5, sections=["Drop"])
    do("switch", layer="sub", on=False)
    do("go", where="undo")
    offer = do("others", layer="sub", sections=["Drop"])
    made = do("loop", sections=["Drop"], offer=offer["id"], i=0)
    assert ask(served, "sound", query={"track": "Small", "name": f"loop:{made['id']}"})[1][:4] == b"RIFF"
    do("pick", offer=offer["id"], i=0)
    do("say", text="less", layer="sub")
    state = ask(served, "state", query={"track": "Small", "since": 0})[1]
    assert state["offers"][0]["picked"] == 0 and state["talk"][0]["text"] == "less" and not state["listening"]
    assert ask(served, "map", query={"track": "Small"})[1]["bars"] == 3
    assert do("build")["flp_path"] == "Small"
    name = do("new", style="roller", form="drop", title="Brand new", key="G minor")["track"]
    assert name == "Brand new" and (folder / name / f"{name}.json").is_file()


@pytest.mark.timing
def test_the_page_hears_of_a_change_at_once(served, small):
    threading.Timer(0.5, lambda: small.say("now", by="agent")).start()
    began = time.monotonic()
    state = ask(served, "state", query={"track": "Small", "since": small.state()["rev"]})[1]
    assert state["talk"][0]["text"] == "now" and time.monotonic() - began < 8


def test_a_recording_is_taken_and_a_useless_one_leaves_nothing(served, small, tmp_path):
    query = {"track": "Small", "kind": "melody"}
    status, one, _ = ask(served, "take", query=query, body=whistle(tmp_path / "w.wav").read_bytes())
    assert status == 200 and one["id"] == "t1" and one["file"].startswith("jam/takes/melody ")
    sound = io.BytesIO()
    sf.write(sound, np.zeros(44100), 44100, format="WAV")
    for body in (b"no sound at all", sound.getvalue()):
        status, reply, _ = ask(served, "take", query=query, body=body)
        assert status == 400 and reply["error"]
    assert len(list((small.dir / "takes").iterdir())) == 1 and len(small.state()["takes"]) == 1


def test_a_song_nobody_can_read_says_so_and_its_name_stays_in_the_folder(served, small):
    status, one, _ = ask(served, "song", query={"track": "Small", "name": "..\\..\\evil/../My song.mp3"}, body=b"not music")
    assert status == 200 and one["name"] == "My song" and (small.home / one["file"]).parent == small.dir / "songs"
    until = time.monotonic() + 20
    while (song := small.state()["songs"][0])["is"] == "reading" and time.monotonic() < until:
        time.sleep(0.1)
    assert song["is"] == "unreadable" and song["why"]
    assert ask(served, "song_part", {"track": "Small", "song": "s1", "first": 0})[0] == 400


def test_what_was_heard_wrong_in_a_song_is_corrected(served, small, tmp_path, monkeypatch):
    from fl_studio_mcp.dnb import song

    said, given = [], []

    def read(file, parts=None, right=None):
        said.append(dict(right or {}))
        given.append(sorted(parts or {}))
        return {"bpm": 120.0, "beats": 4, "key": said[-1].get("key") or "C major", "key_sure": 0.5, "cents_off": 0, "bars": 8, "short": [],
                "bar_s": [2.0 * i for i in range(8)], "level_db": [-12.0] * 8, "chords": ["C"] * 32, "notes": []}

    monkeypatch.setattr(song, "read", read)
    small.add_song(whistle(tmp_path / "x.wav"), "Song")
    small.read_song("s1")

    def correct(**right):
        return ask(served, "correct_song", {"track": "Small", "song": "s1", "right": right})

    assert correct(shift=1)[1]["right"] == {"shift": 1} and correct(key="D minor")[1]["key"] == "D minor"
    # Another tempo or meter finds its own ones, and the key stays.
    assert correct(tempo=-1)[1]["right"] == {"shift": 0, "key": "D minor", "tempo": -1}
    assert correct(shift=2, tempo=0)[1]["right"] == {"shift": 2, "key": "D minor", "tempo": 0} == said[-1]
    assert small.sheet("s1")["key"] == "D minor" and correct(key=None)[1]["key"] == "C major"
    # Reading it again keeps what somebody said about it.
    small.read_song("s1")
    assert said[-1] == {"shift": 2, "key": None, "tempo": 0} and small.state()["songs"][0]["stage"] is None
    # What the separator left is read with the voice, not lost to it.
    (small.dir / "songs" / "s1").mkdir()
    for name in ("bass", "music"):
        (small.dir / "songs" / "s1" / f"{name}.flac").touch()
    small.read_song("s1", small.home / "voice.wav")
    correct(shift=1)
    assert given[0] == [] and given[-2:] == [["bass", "music", "vocals"]] * 2
    monkeypatch.setattr(song, "read", lambda *_: (_ for _ in ()).throw(ValueError("no such key")))
    assert correct(key="H")[::1][0] == 400 and small.state()["songs"][0]["is"] == "ready"


def test_a_part_without_a_snare_is_measured_without_one():
    from fl_studio_mcp.tools import dnb_jam

    class Measured:
        def measure(self, sections, spec=None, *, include_loudness=True):
            assert not include_loudness
            return {"sections": [{"name": "Break", "lufs": -20.0, "crest_db": 9.0, "gaps_db": None}], "remarks": [], "changes": {}}

    assert dnb_jam._heard(Measured(), ["Break"]) == {"sections": [{"name": "Break", "lufs": -20.0, "crest_db": 9.0, "gaps_db": None}], "remarks": []}


def test_the_page_brings_a_reference_and_hears_it_in_place_of_the_track(served, small, tmp_path):
    body = finished(small, tmp_path / "x.wav", pushed).read_bytes()
    status, one, _ = ask(served, "reference", query={"track": "Small", "name": "../Big tune.wav"}, body=body)
    assert status == 200 and one["name"] == "Big tune" and (small.home / one["file"]).parent == small.dir / "reference"
    until = time.monotonic() + 30
    while small.state()["reference"]["is"] == "working" and time.monotonic() < until:
        time.sleep(0.05)
    advice = small.state()["reference"]["advice"]
    status, heard, _ = ask(served, "loop", {"track": "Small", "sections": ["Drop"], "reference": one["id"]})
    assert status == 200 and heard["plays"] == [{"first": 0, "bars": 2}]
    assert ask(served, "sound", query={"track": "Small", "name": f"loop:{heard['id']}"})[1][:4] == b"RIFF"
    assert ask(served, "loop", {"track": "Small", "sections": ["Drop"], "reference": one["id"], "first": 0})[1]["id"] == heard["id"]
    assert ask(served, "follow", {"track": "Small", "which": [0]})[1]["versions"][-1]["what"] == f"like the reference: {advice[0]['do']}"
    assert ask(served, "follow", {"track": "Small", "which": [0]})[0] == 400
    assert ask(served, "compare", {"track": "Small", "forget": True})[0] == 200 and small.state()["reference"] is None
    assert ask(served, "compare", {"track": "Small"})[0] == 400 and ask(served, "loop", {"track": "Small", "reference": one["id"]})[0] == 400


def test_the_files_that_go_out_are_made_while_the_page_watches(served, small, monkeypatch):
    seen = []

    def make(spec, home, *, say, stems, artist):
        say("mixing: club")
        seen.append((spec["title"], home, stems, artist, small.state()["release"]["stage"]))
        with pytest.raises(ValueError, match="already"):
            small.release()
        return {"ok": True, "folder": str(home / "release"), "files": []}

    monkeypatch.setattr(release, "release", make)
    assert ask(served, "release", {"track": "Small", "artist": "Me", "stems": False})[0] == 200
    until = time.monotonic() + 20
    while (made := small.state().get("release", {"is": "working"}))["is"] == "working" and time.monotonic() < until:
        time.sleep(0.05)
    assert seen == [("Small", small.home, False, "Me", "mixing: club")] and (made["is"], made["version"]) == ("ready", 1)


def test_a_release_that_fails_says_why_and_one_whose_program_ended_is_not_waited_for(small, monkeypatch):
    def fail(*_, **__):
        raise ValueError("no room on the disk")

    monkeypatch.setattr(release, "release", fail)
    with pytest.raises(ValueError, match="no room"):
        small.release()
    assert small.state()["release"]["why"] == "no room on the disk"
    with small.change() as state:
        state["release"] |= {"is": "working", "pid": 2**22 + 1}  # no such program
    assert small.state()["release"]["is"] == "failed" and "closed" in small.state()["release"]["why"]


def test_show_opens_the_folder_of_the_track(served, small, monkeypatch):
    shown = []
    monkeypatch.setattr(jam_server, "_show", shown.append)
    ask(served, "show", {"track": "Small"})
    (small.home / "release").mkdir()
    ask(served, "show", {"track": "Small"})
    assert shown == [small.home, small.home / "release"]


def test_one_server_serves_everybody(served, folder, tmp_path, capsys):
    assert jam_server.running(folder) == served.url == jam_server.page(folder) and jam_server.running(tmp_path) is None
    jam_server.serve(folder, browser=False)
    assert served.url in capsys.readouterr().out


# --- flmcp jam ------------------------------------------------------------------------------------


def test_the_command_waits_for_news_in_json(jam, capsys):
    jam.say("darker")
    assert cli.main(["jam", "--wait", "0"]) == 0
    out = json.loads(capsys.readouterr().out)
    assert out["track"] == "Mine" and out["notes"][0]["text"] == "darker"
    assert cli.main(["jam", "Mine", "--wait", "0"]) == 0 and json.loads(capsys.readouterr().out)["notes"]  # looking takes nothing away


def test_the_command_says_what_is_missing(tmp_path, monkeypatch, capsys):
    assert cli.main(["jam", "--wait", "0"]) == 2 and "there is no track in" in capsys.readouterr().err
    assert cli.main(["jam", "Nobody", "--wait", "0"]) == 2 and "Nobody" in capsys.readouterr().err
    monkeypatch.setattr(shelf, "missing_packages", lambda: "pip install this")
    assert cli.main(["jam", "--no-browser"]) == 2 and "pip install this" in capsys.readouterr().err


def test_the_command_serves_the_page(monkeypatch, folder):
    seen = {}
    monkeypatch.setattr(jam_server, "serve", lambda where, **more: seen.update(more, folder=where))
    assert cli.main(["jam", "Mine", "--no-browser"]) == 0
    assert seen == {"folder": folder.resolve(), "port": jam_server.PORT, "track": "Mine", "browser": False}


# --- the agent's tools ----------------------------------------------------------------------------


@pytest.fixture
def no_page(monkeypatch):
    monkeypatch.setattr(jam_server, "page", lambda folder: "http://127.0.0.1:1/")


def call(*steps, client_info=None):
    """Run `(tool, args)` calls; returns the replies, or the error text."""
    async def go():
        out = []
        async with Client(build_app(), client_info=client_info) as client:
            for step in steps:
                reply = await client.call_tool(*(step(out) if callable(step) else step))
                text = reply.content[0].text
                out.append(text if reply.is_error else json.loads(text))
        return out

    return asyncio.run(go())


def test_an_agent_starts_a_jam_hears_humming_and_changes_the_track(no_page, tmp_path):
    whistle(tmp_path / "hum.wav")
    begun, listed, heard, used, other, back = call(
        ("dnb_jam", {"idea": {"style": "roller", "form": "drop", "title": "Agent", "key": "E minor", "sounds": "synth"}}),
        ("dnb_jam", {}),
        ("dnb_listen", {"audio_path": str(tmp_path / "hum.wav"), "track": "agent"}),
        ("dnb_jam_change", {"track": "Agent", "take": "t1", "say": "your tune is in", "what": "the hummed tune"}),
        ("dnb_jam_change", {"track": "Agent", "rewrite": {"reroll": {"growl": 7}}, "layers": ["growl"], "sections": ["Drop"]}),
        ("dnb_jam_change", {"track": "Agent", "go": "undo"}),
    )
    assert begun["track"] == "Agent" and begun["page"].endswith("#Agent") and begun["made_from"]["style"] == "roller" and "spec" not in begun
    assert [t["name"] for t in listed["tracks"]] == ["Agent"]
    assert heard["take"] == "t1" and heard["theme"]["key"] == "E minor"
    assert used["version"] == 2 or "changes nothing" in used.get("error", "")
    assert other["changed"] and all(name.startswith("Drop") for name in other["changed"]) and set(other["measured"]) == {"before", "now"}
    assert back["changed"] == other["changed"]


@pytest.mark.parametrize(("info", "shown"), [
    ({"name": "claude-code", "title": "Claude Code"}, "Claude Code"), ({"name": "codex-mcp-client"}, "Codex"),
    ({"name": "Visual Studio Code"}, "Visual Studio Code"), ({"name": "mcp"}, None)])
def test_the_page_knows_the_agent_by_its_programs_name(no_page, jam, info, shown):
    call(("dnb_jam", {"track": "Mine"}), client_info=Implementation(version="1", **info))
    assert jam.state()["agent"].get("name") == shown


def test_an_agents_levels_stay_in_the_sections_it_names(no_page, jam):
    done, refused = call(
        ("dnb_jam_change", {"track": "Mine", "sections": ["Drop 1A"], "changes": {"mix": {"growl": -6}}}),
        ("dnb_jam_change", {"track": "Mine", "sections": ["Drop 1A"], "changes": {"bpm": 170}}))
    assert done["changed"] == ["Drop 1A"] and "growl" not in jam.spec()["mix"]
    assert "'bpm' can only change for the whole track, not in Drop 1A" in refused


def test_an_agent_offers_choices_and_learns_the_answer(no_page, jam):
    offered, = call(("dnb_jam_change", {"track": "Mine", "sections": ["Drop 1A"], "what": "Which bass?", "options": [
        {"name": "darker", "rewrite": {"reroll": {"growl": 5}}}, {"name": "quieter", "changes": {"mix": {"growl": -6}}}]}))
    assert offered["offer"] == "o1" and set(offered["measured"]) == {"now", "darker", "quieter"} and "changed" not in offered
    seen, = call(("dnb_jam", {"track": "Mine"}))
    assert seen["open_offers"] == [{"offer": "o1", "sections": ["Drop 1A"], "options": ["darker", "quieter"]}]
    jam.pick("o1", 1)
    jam.say("yes, that one", layer="growl")
    seen, again = call(("dnb_jam", {"track": "Mine", "show_spec": True}), ("dnb_jam", {"track": str(jam.track)}))
    assert seen["news"]["picks"][0]["picked"] == "quieter" and seen["news"]["notes"][0]["layer"] == "growl"
    assert seen["spec"] == jam.spec() and seen["open_offers"] == [] and not any(again["news"].values())


def test_the_tools_refuse_what_makes_no_sense(no_page, jam, tmp_path, monkeypatch):
    outside = tmp_path.parent / "outside.wav"
    replies = call(
        ("dnb_jam_change", {"track": "Mine"}),
        ("dnb_jam_change", {"track": "Mine", "go": "undo", "changes": {"bpm": 170}}),
        ("dnb_jam_change", {"track": "Nobody", "go": "undo"}),
        ("dnb_jam_change", {"track": "Mine", "rewrite": {"title": "x", "tempo": 3}}),
        ("dnb_jam_change", {"track": "Mine", "changes": {"bpm": 174}}),
        ("dnb_jam_change", {"track": "Mine", "theme": {"growl": {"file": str(outside)}}}),
        ("dnb_jam_change", {"track": "Mine", "options": [{"name": "x", "theme": {"growl": {"file": str(outside)}}}]}),
        ("dnb_listen", {"audio_path": str(outside)}),
        ("dnb_jam_change", {"track": str(tmp_path.parent / "Else" / "Else.json"), "go": "undo"}),
    )
    assert "Give a change, options, like_reference, go, say or taste" in replies[0] and "one at a time" in replies[1] and "there are Mine" in replies[2]
    assert "not 'tempo'" in replies[3] and replies[4]["ok"] is False and "changes nothing" in replies[4]["error"]
    assert all(isinstance(reply, str) for reply in replies[5:]), replies[5:]
    assert len(jam.state()["versions"]) == 1 and jam.state()["offers"] == []


def test_an_agent_holds_the_track_against_a_finished_one_and_takes_what_it_needs(no_page, small, tmp_path):
    finished(small, tmp_path / "Big tune.wav", pushed)
    outside = tmp_path.parent / "outside.wav"
    first, taken, again, both, wrong, trackless, secret = call(
        ("dnb_jam", {"track": "Small", "reference": str(tmp_path / "Big tune.wav")}),
        lambda out: ("dnb_jam_change", {"track": "Small", "like_reference": [one["n"] for one in out[0]["reference"]["differences"] if "limiter" in one["do"]]}),
        ("dnb_jam", {"track": "Small", "reference": str(tmp_path / "Big tune.wav")}),
        ("dnb_jam_change", {"track": "Small", "like_reference": [0], "go": "undo"}),
        ("dnb_jam_change", {"track": "Small", "like_reference": [40]}),
        ("dnb_jam", {"reference": str(tmp_path / "Big tune.wav")}),
        ("dnb_jam", {"track": "Small", "reference": str(outside)}),
    )
    held = first["reference"]
    assert held["name"] == "Big tune" and held["is"] == "ready" and held["lufs"] > held["your_lufs"] + 2 and "note" not in held
    before, now = (taken["measured"][when]["sections"][0]["lufs"] for when in ("before", "now"))
    assert taken["changed"] and now > before
    # Given again, it is about the version there is now.
    assert again["reference"]["your_lufs"] > held["your_lufs"] and small.state()["reference"]["version"] == 2 and small.state()["reference"]["id"] == "r1"
    assert "one at a time" in both and "no advice 40" in wrong and "needs the track" in trackless and isinstance(secret, str)


def test_an_agent_sees_what_is_done_and_what_is_out_of_date(no_page, small, tmp_path):
    small.set_reference(finished(small, tmp_path / "Big tune.wav", pushed))
    small.follow([0], by="agent")
    seen, = call(("dnb_jam", {"track": "Small"}))
    assert seen["reference"]["differences"][0]["done"] is True and "about version 1" in seen["reference"]["note"]


def test_an_agent_turns_a_sound_by_ear_only_where_it_is_asked_to(no_page, jam):
    done, wrong = call(
        ("dnb_jam_change", {"track": "Mine", "sections": ["Drop 1A"], "tone": {"growl": {"bright": -0.5}}}),
        ("dnb_jam_change", {"track": "Mine", "tone": {"growl": {"shiny": 1}}}))
    assert done["changed"] == ["Drop 1A"] and "darker" in jam.state()["versions"][-1]["what"]
    assert "shiny" in wrong and len(jam.state()["versions"]) == 2


def test_an_agent_reads_and_corrects_the_taste(no_page, jam):
    said, seen, off, told = call(
        ("dnb_jam_change", {"track": "Mine", "taste": {"say": "hates risers"}}),
        ("dnb_jam", {"track": "Mine"}),
        ("dnb_jam_change", {"track": "Mine", "taste": {"on": False}}),
        ("dnb_jam", {"track": "Mine"}))
    assert "changed" not in said and [one["text"] for one in seen["taste"]["said"]] == ["hates risers"]
    assert off["taste"]["on"] is False and told["taste"] == "The user switched it off"
    assert len(jam.state()["versions"]) == 1


# --- security, concurrency and lifecycle regressions ----------------------------------------------


def test_server_headers_csp_token_and_fetch_site_hardening(served, small, folder, tmp_path):
    status, html, reply = ask(served, "/", token=False)
    csp = reply.getheader("Content-Security-Policy")
    assert status == 200 and served.token.encode() in html
    assert "'unsafe-inline'" not in csp and "style-src 'self'" in csp
    assert reply.getheader("X-Content-Type-Options") == "nosniff"
    assert reply.getheader("Cache-Control") == "no-store"
    assert reply.getheader("X-Frame-Options") == "DENY"
    # Cross-site and same-site requests are refused even with a valid token.
    for site in ("cross-site", "same-site"):
        assert ask(served, "tracks", headers={"Sec-Fetch-Site": site})[0] == 403
        assert ask(served, "go", {"track": "Small", "where": "undo"}, headers={"Sec-Fetch-Site": site})[0] == 403
    assert ask(served, "split_song", {"track": "Small", "song": "s1", "install": True}, headers={"Origin": "null"})[0] == 403
    assert ask(served, "split_song", {"track": "Small", "song": "s1", "install": True}, headers={"Origin": "http://localhost:3000"})[0] == 403
    # Bad token or invalid port is rejected; a server for another folder gets its own token.
    with pytest.raises(ValueError, match="token"):
        jam_server.JamServer(folder, port=0, token='bad"><script>')
    with pytest.raises(ValueError, match="port"):
        jam_server.JamServer(folder, port=-1)
    other_folder = tmp_path / "other_tracks"
    other_folder.mkdir()
    other = jam_server._start(other_folder, 0)
    try:
        assert other.token != served.token
    finally:
        other._httpd.server_close()
    state_store.save_state(jam_server._STATE, {"port": served.port, "token": 'bad"><x>', "folder": str(folder)})
    fresh = jam_server._start(folder, 0)
    try:
        assert fresh.token != 'bad"><x>'
    finally:
        fresh._httpd.server_close()


def test_server_rejects_request_smuggling_and_truncated_json(served, small):
    # Duplicate Content-Length and Transfer-Encoding must be refused.
    raw_reqs = [
        (f"POST /api/go HTTP/1.1\r\nHost: 127.0.0.1:{served.port}\r\n{jam_server.TOKEN_HEADER}: {served.token}\r\n"
         "Content-Length: 2\r\nContent-Length: 2\r\nConnection: close\r\n\r\n{}").encode(),
        (f"POST /api/go HTTP/1.1\r\nHost: 127.0.0.1:{served.port}\r\n{jam_server.TOKEN_HEADER}: {served.token}\r\n"
         "Transfer-Encoding: chunked\r\nConnection: close\r\n\r\n0\r\n\r\n").encode(),
    ]
    for req in raw_reqs:
        with socket.create_connection(("127.0.0.1", served.port), timeout=5) as sock:
            sock.sendall(req)
            resp = sock.recv(4096)
        assert b" 411 " in resp.splitlines()[0], resp
    # Truncated body where EOF arrives early must return 400, never treat body as {}.
    trunc = (f"POST /api/go HTTP/1.1\r\nHost: 127.0.0.1:{served.port}\r\n{jam_server.TOKEN_HEADER}: {served.token}\r\n"
             "Content-Length: 40\r\nConnection: close\r\n\r\n").encode()
    with socket.create_connection(("127.0.0.1", served.port), timeout=5) as sock:
        sock.sendall(trunc)
        sock.shutdown(socket.SHUT_WR)
        resp = b"".join(iter(lambda: sock.recv(4096), b""))
    assert b" 400 " in resp.splitlines()[0] and b"cut off" in resp


def test_sound_endpoint_supports_range_requests_and_blocks_traversal(served, small, tmp_path):
    made = small.loop(["Drop"])
    name = f"loop:{made['id']}"
    status, full, reply = ask(served, "sound", query={"track": "Small", "name": name})
    assert status == 200 and reply.getheader("Accept-Ranges") == "bytes" and len(full) > 64

    status, part, reply = ask(served, "sound", query={"track": "Small", "name": name}, headers={"Range": "bytes=0-15"})
    assert status == 206 and part == full[:16] and reply.getheader("Content-Range") == f"bytes 0-15/{len(full)}"

    status, tail, reply = ask(served, "sound", query={"track": "Small", "name": name}, headers={"Range": "bytes=-16"})
    assert status == 206 and tail == full[-16:] and reply.getheader("Content-Range") == f"bytes {len(full) - 16}-{len(full) - 1}/{len(full)}"

    for bad_range in (f"bytes={len(full) + 10}-", "bytes=20-10", "bytes=-0", "bytes=0-1, 2-3"):
        status, _, reply = ask(served, "sound", query={"track": "Small", "name": name}, headers={"Range": bad_range})
        assert status == 416 and reply.getheader("Content-Range") == f"bytes */{len(full)}"

    # A song with an unknown suffix must never read a literal file named "no file".
    (small.home / "no file").write_bytes(b"secret")
    small.add_song(whistle(tmp_path / "song.wav"), "Song")
    assert ask(served, "sound", query={"track": "Small", "name": "s1:other"})[0] == 404

    # A tampered relative path escaping the track folder is refused.
    escape = tmp_path / "escape.wav"
    escape.write_bytes(b"secret")
    rel_escape = os.path.relpath(escape, small.home)
    with small.change() as state:
        state["takes"].append({"id": "t99", "name": "Evil", "by": "you", "at": 0, "file": rel_escape, "take": HUMMED})
    with pytest.raises(ValueError, match="no sound"):
        small.sound("t99")
    assert ask(served, "sound", query={"track": "Small", "name": "t99"})[0] == 404


def test_symlinks_outside_folder_are_refused(served, small, folder, tmp_path, monkeypatch):
    outside_dir = tmp_path / "outside_track"
    outside_dir.mkdir()
    (outside_dir / "Outside.json").write_text(json.dumps(SMALL), encoding="utf-8")
    outside_wav = tmp_path / "secret.wav"
    outside_wav.write_bytes(b"RIFFsecret")
    link_dir = folder / "Outside"
    link_loop = small.dir / "loops" / "deadbeef12345678.wav"
    link_loop.parent.mkdir(parents=True, exist_ok=True)
    try:
        os.symlink(outside_dir, link_dir, target_is_directory=True)
        os.symlink(outside_wav, link_loop)
    except OSError:
        # Unprivileged Windows cannot create OS symlinks; simulate them so the guards still execute.
        (folder / "Outside").mkdir()
        (folder / "Outside" / "Outside.json").write_text(json.dumps(SMALL), encoding="utf-8")
        link_loop.write_bytes(b"RIFFsecret")
        real_is_symlink = Path.is_symlink
        monkeypatch.setattr(Path, "is_symlink", lambda self: self in (link_dir, link_loop) or real_is_symlink(self))
    assert ask(served, "state", query={"track": "Outside"})[0] == 400
    assert ask(served, "sound", query={"track": "Small", "name": "loop:deadbeef12345678"})[0] == 404


def test_edit_take_cannot_inject_or_replace_voice_file(served, small, tmp_path):
    one = small.add_take(HUMMED)
    secret = tmp_path / "secret.wav"
    secret.write_bytes(b"secret")
    # Adding a voice object to a non-voice take is refused.
    assert ask(served, "edit_take", {"track": "Small", "take": one["id"], "change": {"voice": {"file": str(secret), "lines": []}}})[0] == 400
    # On a voice take, voice.file cannot be overridden even when valid edits (tune) succeed.
    orig = whistle(small.dir / "takes" / "v.wav")
    vtake = small.add_take({"kind": "voice", "bars": 1, "key": "F minor", "heard": {},
                            "voice": {"file": "jam/takes/v.wav", "lines": [{"at": 0, "length": 4, "warp": [[0, 0.0], [4, 0.5]]}], "tune": 0.0}}, orig)
    status, reply, _ = ask(served, "edit_take", {"track": "Small", "take": vtake["id"],
                                                 "change": {"voice": {"file": str(secret), "lines": vtake["take"]["voice"]["lines"], "tune": 0.5}}})
    assert status == 200, reply
    saved = next(t for t in small.state()["takes"] if t["id"] == vtake["id"])
    assert saved["take"]["voice"]["file"] == "jam/takes/v.wav" and saved["take"]["voice"]["tune"] == 0.5


def test_upload_sanitizes_unsafe_extensions_and_names(served, small):
    status, one, _ = ask(served, "song", query={"track": "Small", "name": "evil\x00\nname.exe"}, body=b"not audio")
    assert status == 200
    saved_path = small.home / one["file"]
    assert saved_path.suffix == "" and "\x00" not in one["name"] and "\n" not in one["name"]
    until = time.monotonic() + 20
    while small.state()["songs"][0]["is"] == "reading" and time.monotonic() < until:
        time.sleep(0.05)
    # Unreadable song cannot be split (never starts separator).
    assert ask(served, "split_song", {"track": "Small", "song": one["id"], "install": False})[0] == 400


@pytest.mark.parametrize(("verb", "said"), [
    ("louder", {"track": "Small", "layer": "sub", "db": True}),
    ("louder", {"track": "Small", "layer": "sub", "db": "nan"}),
    ("louder", {"track": "Small", "layer": "sub", "db": "inf"}),
    ("louder", {"track": "Small", "layer": "sub", "db": 1, "sections": "Drop"}),
    ("switch", {"track": "Small", "layer": "sub", "on": "false"}),
    ("go", {"track": "Small", "where": True}),
    ("tune", {"track": "Small", "what": "bogus"}),
    ("follow", {"track": "Small", "which": [True]}),
])
def test_server_validates_types_and_non_finite_numbers(served, small, verb, said):
    assert ask(served, verb, said)[0] == 400


def test_take_upload_validates_click_bounds(served, small):
    for bad in ({"bpm": "0"}, {"bpm": "nan"}, {"bpm": "174", "bars": "999"}, {"bpm": "174", "at_s": "inf"}):
        assert ask(served, "take", query={"track": "Small", "kind": "melody", **bad}, body=b"x")[0] == 400


def test_concurrent_begin_with_same_title_never_clobbers(folder):
    results, errors = [], []

    def create(seed):
        try:
            results.append(Jam.begin(compose.idea("roller", seed=seed, form="drop", sounds="synth", title="Race"), folder).home.name)
        except Exception as exc:  # noqa: BLE001
            errors.append(exc)

    threads = [threading.Thread(target=create, args=(seed,)) for seed in (1, 2, 3)]
    for t in threads:
        t.start()
    for t in threads:
        t.join(30)
    assert not errors and len(set(results)) == 3


def test_split_song_allows_only_one_concurrent_run_and_blocks_correct_song(small, tmp_path, monkeypatch):
    from fl_studio_mcp.dnb import song as song_mod

    def fake_read(*_):
        return {"bpm": 120.0, "beats": 4, "key": "C major", "key_sure": 0.5, "cents_off": 0, "bars": 8, "short": [],
                "bar_s": [2.0 * i for i in range(8)], "level_db": [-12.0] * 8, "chords": ["C"] * 32, "notes": []}

    monkeypatch.setattr(song_mod, "read", fake_read)
    monkeypatch.setattr(song_mod, "ready", lambda *_: None)
    monkeypatch.setattr(unmix, "status", lambda: {"ready": True, "installable": False})

    entered, release_job = threading.Event(), threading.Event()

    def slow_unmix(file, out_dir, *, say):
        entered.set()
        assert release_job.wait(20)
        raise RuntimeError("stopped for test")

    monkeypatch.setattr(unmix, "unmix", slow_unmix)
    p1 = whistle(tmp_path / "a.wav")
    p2 = whistle(tmp_path / "b.wav")
    small.add_song(p1, "One")
    small.read_song("s1")
    small.add_song(p2, "Two")
    small.read_song("s2")

    outcomes = []

    def start(sid):
        try:
            small.split_song(sid, wait=False)
            outcomes.append(("ok", sid))
        except ValueError as exc:
            outcomes.append(("err", str(exc)))

    t1, t2 = threading.Thread(target=start, args=("s1",)), threading.Thread(target=start, args=("s2",))
    t1.start()
    t2.start()
    t1.join(15)
    t2.join(15)
    assert entered.wait(15)
    assert sum(tag == "ok" for tag, _ in outcomes) == 1 and sum(tag == "err" and "one song at a time" in msg for tag, msg in outcomes) == 1
    running_id = next(sid for tag, sid in outcomes if tag == "ok")
    with pytest.raises(ValueError, match="taken apart"):
        small.correct_song(running_id, {"shift": 1})
    release_job.set()
    until = time.monotonic() + 15
    while (small.state()["songs"][int(running_id[1:]) - 1].get("parts") or {}).get("is") == "working" and time.monotonic() < until:
        time.sleep(0.05)


def test_orphaned_reading_song_and_interrupted_job_recover(small, tmp_path):
    small.add_song(whistle(tmp_path / "orphan.wav"), "Orphan")
    with small.change() as state:
        state["songs"][0]["pid"] = 2**22 + 1
    recovered = small.state()["songs"][0]
    assert recovered["is"] == "unreadable" and "closed" in recovered["why"] and recovered["pid"] is None

    # A BaseException (e.g. KeyboardInterrupt) inside _job clears the working state.
    with pytest.raises(KeyboardInterrupt):
        small._job(lambda s: s.setdefault("release", {}), lambda _say: (_ for _ in ()).throw(KeyboardInterrupt()), wait=True)
    assert small.state()["release"]["is"] == "failed" and small.state()["release"]["why"] == "cancelled"
    # Subsequent job is not locked out.
    done = small._job(lambda s: s.setdefault("release", {}), lambda _say: {"ok": True}, wait=True)
    assert done["is"] == "ready"


def test_others_preserves_concurrent_edits_when_picked(jam, monkeypatch):
    real_takes = edit.takes
    entered = threading.Event()
    proceed = threading.Event()

    def slow_takes(*args, **kwargs):
        entered.set()
        assert proceed.wait(15)
        return real_takes(*args, **kwargs)

    monkeypatch.setattr(edit, "takes", slow_takes)
    holder = {}

    def ask_others():
        holder["offer"] = jam.others("growl", ["Drop 1A"])

    t = threading.Thread(target=ask_others)
    t.start()
    assert entered.wait(15)
    jam.louder("sub", -3)
    want_sub = jam.spec()["mix"]["sub"]
    proceed.set()
    t.join(20)
    assert holder["offer"]["base"] == 1
    jam.pick(holder["offer"]["id"], 0)
    assert jam.spec()["mix"]["sub"] == want_sub


def test_news_validates_seconds_clears_listening_and_is_atomic(jam):
    for bad in (-1, float("nan"), float("inf"), True):
        with pytest.raises(ValueError):
            jam.news(seconds=bad)
        with pytest.raises(ValueError):
            jam.wait(0, bad)
    # mark=False must still clear agent.until when it finishes waiting.
    jam.news(mark=False, seconds=0.4)
    assert jam.state()["agent"].get("until", 0) == 0

    # Concurrent mark=True readers must not both receive the same note.
    jam.say("only once")
    got = []
    barrier = threading.Barrier(2)

    def reader():
        barrier.wait()
        got.append(Jam(jam.home).news(mark=True, seconds=0.0)["notes"])

    t1, t2 = threading.Thread(target=reader), threading.Thread(target=reader)
    t1.start()
    t2.start()
    t1.join(15)
    t2.join(15)
    assert sum(len(notes) for notes in got) == 1


@pytest.mark.timing
def test_server_shutdown_unblocks_long_poll_promptly(small, folder):
    done = threading.Event()
    with jam_server.JamServer(folder, port=0) as server:
        rev = small.state()["rev"]

        def poll():
            try:
                ask(server, "state", query={"track": "Small", "since": rev})
            except OSError:
                pass
            finally:
                done.set()

        t = threading.Thread(target=poll, daemon=True)
        t.start()
        time.sleep(0.2)
        began = time.monotonic()
    assert done.wait(5.0) and time.monotonic() - began < 5.0


def test_agent_tools_handle_empty_options_null_key_and_unguarded_idea_theme(no_page, jam, tmp_path, monkeypatch):
    from fl_studio_mcp.dnb import song as song_mod

    outside = tmp_path.parent / "outside.wav"
    empty_opt, empty_ref, bad_opt, bad_idea = call(
        ("dnb_jam_change", {"track": "Mine", "options": []}),
        ("dnb_jam_change", {"track": "Mine", "like_reference": []}),
        ("dnb_jam_change", {"track": "Mine", "options": [{"name": "a", "rewrite": "drums"}]}),
        ("dnb_jam", {"idea": {"style": "roller", "form": "drop", "sounds": "synth", "theme": {"growl": {"file": str(outside)}}}}),
    )
    assert "offer 1 to 6" in empty_opt
    assert isinstance(empty_ref, str) and "finished track" in empty_ref
    assert "rewrite must be an object" in bad_opt
    assert isinstance(bad_idea, str)

    # dnb_listen accepts correct={"key": None} to reset to the heard key and rejects bars=0.
    monkeypatch.setattr(song_mod, "read", lambda *_a, **_kw: {
        "bpm": 120.0, "beats": 4, "key": "C major", "key_sure": 0.8, "cents_off": 0, "bars": 8, "short": [],
        "bar_s": [2.0 * i for i in range(8)], "level_db": [-12.0] * 8, "chords": ["C"] * 32, "notes": []})
    wav = whistle(tmp_path / "song.wav")
    ok_reset, bad_bars = call(
        ("dnb_listen", {"audio_path": str(wav), "kind": "song", "correct": {"key": None}}),
        ("dnb_listen", {"audio_path": str(wav), "kind": "song", "bars": 0}),
    )
    assert ok_reset["ok"] is True and ok_reset["key"] == "C major"
    assert isinstance(bad_bars, str)


def test_section_only_meter_still_rejects_invalid_cached_audio(small):
    import soundfile as sf

    made = small.loop(["Drop"])
    path = small.sound(f"loop:{made['id']}")
    sf.write(path, [0.0] * 100, 2000)
    with pytest.raises(ValueError, match="sample rate"):
        small.measure(["Drop"], include_loudness=False)


def test_jam_server_starts_without_importing_tools_or_mcp():
    code = (
        "import sys; "
        "from fl_studio_mcp.dnb import jam, jam_server, shelf; "
        "bad = [m for m in sys.modules if m == 'mcp' or m.startswith('mcp.') "
        "or m.startswith('fl_studio_mcp.tools') or m in ('numpy', 'scipy', 'soundfile')]; "
        "assert not bad, bad; print('OK')"
    )
    res = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=60, check=True)
    assert res.stdout.strip() == "OK"


def test_jam_release_propagates_job_cancelled_error(small):
    from fl_studio_mcp.job_manager import JobCancelledError
    from fl_studio_mcp.tools.dnb import _CancelFlag

    def stop():
        raise JobCancelledError("stopped")

    with pytest.raises(JobCancelledError, match="stopped"):
        small.release(stems=False, use_fl=False, cancel=_CancelFlag(stop))
    assert small.state()["release"]["is"] == "failed" and small.state()["release"]["why"] == "cancelled"
