"""A voice in a drum & bass track: what is picked from it, how it gets out of a song, and its way through the jam."""

from __future__ import annotations

import json
import random
import sys
import time
from pathlib import Path

import pytest

np = pytest.importorskip("numpy")
sf = pytest.importorskip("soundfile")
pytest.importorskip("scipy")

from test_dnb_jam import _private_state, ask, call, folder, no_page  # noqa: E402, F401
from test_dnb_singing import sung  # noqa: E402

from fl_studio_mcp.dnb import compose, jam_server, song, theme, unmix, vocals  # noqa: E402
from fl_studio_mcp.dnb.jam import Jam  # noqa: E402
from fl_studio_mcp.dnb.spec import load  # noqa: E402

RATE, BEAT = 44100, 60 / 174
STEP = BEAT / 4
# A hook of four bars at 174 BPM: (16th, length, note in F minor). The last word stands alone and is loud.
WORDS = [(0, 5, 65), (6, 5, 68), (12, 8, 72), (32, 6, 70), (39, 7, 68), (56, 6, 65)]


@pytest.fixture(scope="session")
def singer(tmp_path_factory):
    """Half a second of nothing, then the hook."""
    x = np.zeros(round((0.5 + 64 * STEP + 0.5) * RATE))
    for i, (at, length, midi) in enumerate(WORDS):
        word = sung(midi, length * STEP * 0.92)
        t = np.arange(len(word)) / RATE
        word = word * np.minimum(1.0, np.minimum(t * 60, (t[-1] - t) * 25)) * (1.0 if i == len(WORDS) - 1 else 0.6)
        first = round((0.5 + at * STEP) * RATE)
        x[first:first + len(word)] += word
    file = tmp_path_factory.mktemp("voice") / "singer.wav"
    sf.write(file, x, RATE)
    return file


@pytest.fixture(scope="session")
def band(tmp_path_factory):
    """The same length without a voice."""
    file = tmp_path_factory.mktemp("band") / "band.wav"
    sf.write(file, np.random.default_rng(1).normal(size=round((1.0 + 64 * STEP) * RATE)) * 0.1, RATE)
    return file


@pytest.fixture
def jam(folder):  # noqa: F811
    return Jam.begin(compose.idea("roller", seed=3, form="short", key="E minor", sounds="synth", title="Mine"), folder)


@pytest.fixture
def served(jam, folder):  # noqa: F811
    with jam_server.JamServer(folder, port=0, build=lambda jam: {}) as server:
        yield server


def sheet(bars=8):
    """What `song.read` says about a song that goes at the tempo of the track."""
    return {"bpm": 174.0, "beats": 4, "short": [], "key": "F minor", "key_sure": 0.9, "bars": bars, "bar_s": [round(0.5 + i * 4 * BEAT, 4) for i in range(bars + 1)],
            "cents_off": 20, "chords": ["Fm"] * bars * 4, "level_db": [-12.0] * bars, "notes": [{"step": 0, "length": 4, "midi": 65, "sure": 0.9}]}


def until(jam, done, seconds=20.0):
    end = time.monotonic() + seconds
    while not done(state := jam.state()) and time.monotonic() < end:
        time.sleep(0.05)
    return state


# --- what is picked -------------------------------------------------------------------------------


def test_the_hook_keeps_its_words_where_they_were_sung(singer):
    found = vocals.pick(singer, vocals.Clock.even(STEP, 0.5), 4)
    starts = [line["at"] for line in found["lines"]]
    assert starts[0] == 0 and 32 in starts and set(starts) <= {at for at, _, _ in WORDS}
    for line in found["lines"]:
        assert line["warp"][0][1] == pytest.approx(0.5 + line["at"] * STEP, abs=0.02)
        assert line["warp"][-1][0] == line["length"]
    assert found["shout"]["length"] <= 16
    notes = {round(chop["midi"]) for chop in found["chops"]}
    assert len(notes) == len(found["chops"]) >= 2 and notes <= {midi for _, _, midi in WORDS}


def test_silence_has_nothing_to_pick(tmp_path):
    sf.write(tmp_path / "s.wav", np.zeros(RATE * 2), RATE)
    assert vocals.pick(tmp_path / "s.wav", vocals.Clock.even(STEP), 4) == {}


def test_what_a_separator_leaves_of_an_instrumental_is_no_voice(singer, band, tmp_path):
    x, _ = sf.read(band)
    sf.write(tmp_path / "traces.wav", x * 0.01, RATE)
    assert vocals.sings(singer, band) and not vocals.sings(tmp_path / "traces.wav", band)


def test_a_clock_goes_on_at_both_ends():
    clock = vocals.Clock.of_bars([1.0, 3.0, 5.5], 1)
    # The last bar is as long as bars usually are.
    assert [clock.step(at) for at in (1.0, 3.0, 5.5, 7.75, 10.0)] == [-16, 0, 16, 32, 48] and clock.second(-24) == 0.0


def test_the_track_rests_where_the_song_cuts_a_bar_short():
    """Half of the second bar is missing: the third one starts at 3 s."""
    clock = vocals.Clock.of_bars([0.0, 2.0, 3.0, 5.0], 0, short=[(1, 0.5)])
    assert [clock.step(at) for at in (1.0, 2.5, 3.0, 4.0)] == [8, 20, 24, 40] and clock.second(32) == 3.0
    before, after = clock.cut([(2.5, 4.0)])
    assert before == (2.5, 3.0) and after == pytest.approx((3.0, 4.0)) and [round(clock.step(at)) for at in (*before, *after)] == [20, 24, 32, 40]
    assert clock.cut([(0.5, 1.5)]) == [(0.5, 1.5)]


def test_words_after_a_short_bar_keep_their_place(singer):
    """The song drops the last quarter of its first bar, right after "da-da-daa" has begun its last note."""
    short = vocals.Clock.of_bars([0.5, 0.5 + 12 * STEP, 0.5 + 28 * STEP, 0.5 + 44 * STEP], 0, short=[(0, 0.75)])
    found = vocals.pick(singer, short, 4)
    # What was sung 32 steps into the recording is 36 steps into the track.
    assert {0, 16, 36} <= {line["at"] for line in found["lines"]}
    for line in found["lines"]:
        steps, seconds = zip(*line["warp"], strict=True)
        assert list(steps) == sorted(set(steps)) and list(seconds) == sorted(set(seconds))
        assert not line["at"] < 12 < line["at"] + line["length"] or line["at"] + line["length"] <= 16


# --- the separator --------------------------------------------------------------------------------

FAKE = '''
import pathlib, sys
import numpy as np, soundfile as sf
source, args = pathlib.Path(sys.argv[1]), sys.argv[2:]
model, out = args[args.index("--model_filename") + 1], pathlib.Path(args[args.index("--output_dir") + 1])
with open(pathlib.Path(__file__).with_name("runs.txt"), "a") as log: log.write(model + "\\n")
if model in {fails!r}:
    print("CUDA error: out of memory"); sys.exit(1)
for far in (10, 60): print(f"{{far}}%|####  | 1/2", end="\\r", flush=True)
x, rate = sf.read(source, always_2d=True)
for name in {names!r}: sf.write(out / f"{{source.stem}}_({{name}})_{{model.split('.')[0]}}.flac", x * 0.25, rate)
'''


@pytest.fixture
def separator(monkeypatch, tmp_path):
    """A stand-in for `audio-separator`: `separator(names, fails=...)` puts it in place and returns its log."""
    monkeypatch.setattr(unmix, "models_dir", lambda: tmp_path / "models")
    monkeypatch.setattr(unmix, "_has_card", lambda: True)
    real = unmix._run

    def put(names=("Vocals", "Drums", "Bass", "Guitar", "Other"), fails=()):
        script = tmp_path / "fake" / "fake.py"
        script.parent.mkdir(exist_ok=True)
        script.write_text(FAKE.format(names=names, fails=fails), encoding="utf-8")
        monkeypatch.setattr(unmix, "program", lambda: "audio-separator")
        monkeypatch.setattr(unmix, "_run", lambda command, *more: real([sys.executable, str(script), *command[1:]], *more))
        return script.with_name("runs.txt")

    return put


def test_a_song_comes_apart_into_four_files_once(separator, singer, tmp_path):
    log, said = separator(), []
    parts = unmix.unmix(singer, tmp_path / "out", say=said.append)
    assert list(parts) == list(unmix.STEMS) and sorted(p.name for p in (tmp_path / "out").iterdir()) == sorted(f"{n}.flac" for n in unmix.STEMS)
    voice, music = (np.abs(sf.read(parts[name])[0]).max() for name in ("vocals", "music"))
    assert music == pytest.approx(2 * voice, rel=0.01)  # the guitar and the rest
    assert "taking it apart, 60 %" in said
    unmix.unmix(singer, tmp_path / "out")
    assert len(log.read_text().split()) == 1


def test_a_long_name_deep_in_a_folder_is_no_trouble(separator, singer, tmp_path):
    # Windows ends a path at 260 characters, and the separator adds its own words to the song's name.
    separator()
    seen = []
    faked = unmix._run
    unmix._run = lambda command, *more: (seen.extend(command), faked(command, *more))  # the fixture puts the real one back
    song = tmp_path / f"{'l' * max(20, 225 - len(str(tmp_path)))}.wav"
    song.write_bytes(singer.read_bytes())
    out = tmp_path / "the parts of a song with a long name"
    assert unmix.unmix(song, out)["vocals"].is_file()
    assert not any(str(tmp_path / "l") in part or str(out) in part for part in seen)


def test_a_card_that_is_too_small_is_no_end(separator, singer, tmp_path):
    log = separator(fails=("BS-Roformer-SW.ckpt",))
    assert unmix.unmix(singer, tmp_path / "out")["vocals"].is_file()
    assert log.read_text().split() == ["BS-Roformer-SW.ckpt", "htdemucs.yaml"]


def test_a_separator_that_fails_leaves_no_half_files(separator, singer, tmp_path):
    separator(fails=("BS-Roformer-SW.ckpt", "htdemucs.yaml"))
    with pytest.raises(RuntimeError, match="out of memory"):
        unmix.unmix(singer, tmp_path / "out")
    separator(names=("Vocals", "Other"))
    with pytest.raises(RuntimeError, match="wrote no drums"):
        unmix.unmix(singer, tmp_path / "out")
    assert not list((tmp_path / "out").glob("*.flac"))


def test_without_a_separator_it_says_what_is_missing(monkeypatch, singer, tmp_path):
    monkeypatch.setattr(unmix, "program", lambda: None)
    monkeypatch.setattr(unmix.shutil, "which", lambda name, **_: None)
    assert unmix.status() == {"ready": False, "installable": False}
    for work in (lambda: unmix.unmix(singer, tmp_path), unmix.install):
        with pytest.raises(unmix.NotInstalled):
            work()


# --- in a track -----------------------------------------------------------------------------------


@pytest.fixture
def heard(jam, singer):
    """The hook, sung over the track."""
    return jam.hear(singer, "voice")


def vocal_sounds(spec):
    return {hit.sound for hit in load(spec).hits("vocal")}


def test_a_sung_take_is_heard_in_the_whole_track(jam, heard):
    what = heard["take"]
    assert what["kind"] == "voice" and what["heard"]["sung"] and what["key"].endswith("minor")
    before = jam.spec()
    tried, sections = jam.tried(heard["id"])
    assert jam.spec() == before and sections  # listening changes nothing
    jam.use(heard["id"])
    spec = jam.spec()
    assert spec == tried and spec["key"] == what["key"]  # the track goes where the voice is
    assert any(name.startswith("line") for name in vocal_sounds(spec)) and any(name.startswith("cut") for name in vocal_sounds(spec))


def test_parts_of_a_voice_can_stay_out(jam, heard):
    for left, prefix in (("chops", "cut"), ("shout", "launch"), ("lines", "line")):
        jam.edit_take(heard["id"], {"voice": {**heard["take"]["voice"], "without": [left]}})
        spec, _ = jam.tried(heard["id"])
        assert not any(name.startswith(prefix) for name in vocal_sounds(spec)), left
        assert vocal_sounds(spec)
    with pytest.raises(ValueError, match="voice"):
        theme.read({"voice": {"file": "x.wav", "bars": 4}})


def test_in_one_section_the_voice_moves_and_the_track_stays(jam, heard):
    jam.use(heard["id"], ["Intro"])
    spec = jam.spec()
    start = next(s.start for s in load(spec).sections if not s.name.startswith("Intro")) * 16
    assert spec["key"] == "E minor"
    mine = [hit.step for hit in load(spec).hits("vocal") if hit.sound.startswith("line") or hit.sound.startswith("sung")]
    assert mine and max(mine) < start
    way = {sound["transpose"] for name, sound in spec["sounds"].items() if "warp" in sound}
    assert way and all(abs(each) <= 6.5 for each in way)


def test_a_track_keeps_its_voice_when_another_part_is_rewritten(jam, heard):
    jam.use(heard["id"])
    before = vocal_sounds(jam.spec())
    jam.rewrite({"reroll": {"growl": 5}}, "other growls")
    assert vocal_sounds(jam.spec()) == before


# --- a song with a voice ---------------------------------------------------------------------------


@pytest.fixture
def known(jam, singer, monkeypatch):
    """A song in the jam that was read; its stand-in separator finds `singer` as the voice."""
    seen = []
    monkeypatch.setattr(song, "read", lambda file, parts=None, right=None: seen.append(sorted(parts or {})) or sheet())
    monkeypatch.setattr(unmix, "status", lambda: {"ready": True, "installable": False})
    jam.add_song(singer, "Song")
    jam.read_song("s1")
    return seen


def test_bars_of_a_song_bring_its_voice(jam, known, separator):
    assert "voice" not in jam.song_part("s1", 0, 4)["take"]
    separator()
    assert jam.split_song("s1")["is"] == "ready"
    one = jam.state()["songs"][0]
    assert one["parts"]["voice"] == "jam/songs/s1/vocals.flac" and known == [[], ["bass", "music", "vocals"]]
    assert jam.sound("s1:voice").name == "vocals.flac"
    take = jam.song_part("s1", 0, 4)
    voice = take["take"]["voice"]
    assert voice["file"] == one["parts"]["voice"] and voice["semitones"] == -0.2 and voice["lines"]
    jam.use(take["id"])
    files = {sound["sample"] for sound in jam.spec()["sounds"].values() if "warp" in sound}
    assert vocal_sounds(jam.spec()) and jam.spec()["key"] == "F minor" and all(Path(file).is_absolute() for file in files)


def test_an_instrumental_says_so(jam, known, separator, monkeypatch):
    separator()
    monkeypatch.setattr(vocals, "sings", lambda *_: False)
    assert jam.split_song("s1")["voice"] is None and known[-1] == ["bass", "music"]
    assert "voice" not in jam.song_part("s1", 0, 4)["take"]
    with pytest.raises(ValueError, match="no sound"):
        jam.sound("s1:voice")


def test_one_song_is_taken_apart_at_a_time(jam, known, singer, monkeypatch):
    jam.add_song(singer, "Other")
    jam.read_song("s2")
    refused = []

    def busy(*_, say):
        say("taking it apart, 5 %")
        for number in ("s1", "s2"):
            with pytest.raises(ValueError, match="already|one song"):
                jam.split_song(number)
            refused.append(jam.state()["songs"][0]["parts"]["stage"])
        raise RuntimeError("no room")

    monkeypatch.setattr(unmix, "unmix", busy)
    assert jam.split_song("s1")["why"] == "no room" and refused == ["taking it apart, 5 %"] * 2


def test_a_missing_separator_is_only_installed_when_asked(jam, known, separator, monkeypatch):
    got = []
    monkeypatch.setattr(unmix, "status", lambda: {"ready": False, "installable": True})
    monkeypatch.setattr(unmix, "install", lambda say: got.append("installed"))
    separator()
    with pytest.raises(unmix.NotInstalled):
        jam.split_song("s1")
    assert not got and "parts" not in jam.state()["songs"][0]
    assert jam.split_song("s1", install=True)["is"] == "ready" and got == ["installed"]


def test_a_song_left_halfway_can_be_taken_apart_again(jam, known, separator):
    with jam.change() as state:
        state["songs"][0]["parts"] = {"is": "working", "stage": "taking it apart, 5 %", "pid": 2**22 + 1}
    assert jam.state()["songs"][0]["parts"]["is"] == "failed"
    separator()
    assert jam.split_song("s1")["is"] == "ready"


# --- the page and the agent -----------------------------------------------------------------------


def test_the_page_takes_a_song_apart_and_tries_the_voice(served, jam, known, separator, singer):
    separator()
    assert ask(served, "state", query={"track": "Mine", "since": -1})[1]["separator"] == {"ready": True, "installable": False}
    assert ask(served, "split_song", {"track": "Mine", "song": "s1"})[0] == 200
    assert until(jam, lambda state: state["songs"][0]["parts"]["is"] != "working")["songs"][0]["parts"]["is"] == "ready"
    status, take, _ = ask(served, "take", query={"track": "Mine", "kind": "voice"}, body=singer.read_bytes())
    assert status == 200 and take["take"]["voice"]["lines"]
    status, made, _ = ask(served, "loop", {"track": "Mine", "take": take["id"]})
    assert status == 200 and made["id"] and len(jam.state()["versions"]) == 1


def test_an_agent_hears_a_voice_and_splits_a_song(no_page, jam, known, separator, singer, tmp_path, monkeypatch):  # noqa: F811
    voice = tmp_path / "me.wav"
    voice.write_bytes(singer.read_bytes())
    separator()
    heard, split = call(("dnb_listen", {"audio_path": str(voice), "kind": "voice", "track": "Mine"}),
                        ("dnb_listen", {"audio_path": str(jam.home / jam.state()["songs"][0]["file"]), "kind": "song", "track": "Mine", "split_voice": True}))
    assert heard["take"] == "t1" and "warp" not in json.dumps(heard) and heard["theme"]["voice"]["lines"] >= 2
    assert split["voice"]["is"] == "working"
    until(jam, lambda state: state["songs"][0]["parts"]["is"] != "working")
    seen, used = call(("dnb_jam", {"track": "Mine"}), ("dnb_jam_change", {"track": "Mine", "take": "t1"}))
    assert seen["songs"][0]["voice"]["is"] == "ready" and used["version"] == 2


def test_a_voice_from_outside_the_allowed_folders_is_refused(no_page, jam, tmp_path):  # noqa: F811
    voice = {"file": str(tmp_path.parent / "else.wav"), "bars": 4, "lines": [{"at": 0, "length": 4, "warp": [[0, 0], [4, 1]]}]}
    reply, = call(("dnb_jam_change", {"track": "Mine", "theme": {"voice": voice}}))
    assert isinstance(reply, str) and "else.wav" in reply and Path(voice["file"]).name in reply


def test_stale_unmix_output_is_not_reused_for_a_different_song(separator, singer, band, tmp_path):
    log = separator()
    out = tmp_path / "stems"
    parts1 = unmix.unmix(singer, out)
    first_len = len(sf.read(parts1["vocals"])[0])
    assert len(log.read_text().split()) == 1
    # Unmixing a different song into the same folder must re-run instead of returning stale stems.
    other = tmp_path / "other song (ünicode) --flag.wav"
    sf.write(other, np.zeros(RATE), RATE)
    parts2 = unmix.unmix(other, out)
    assert len(log.read_text().split()) == 2
    assert len(sf.read(parts2["vocals"])[0]) == RATE != first_len
    assert sorted(p.name for p in out.iterdir()) == sorted(f"{n}.flac" for n in unmix.STEMS)
    # Missing source raises ValueError cleanly without creating output dir.
    with pytest.raises(ValueError, match="no audio file"):
        unmix.unmix(tmp_path / "missing.wav", tmp_path / "never_created")
    assert not (tmp_path / "never_created").exists()


def test_unmix_run_times_out_and_kills_hung_subprocess():
    sleeper = [sys.executable, "-c", "import time; print('working', flush=True); time.sleep(30)"]
    with pytest.raises(RuntimeError, match="timed out"):
        unmix._run(sleeper, lambda _: None, "taking it apart", None, 0.3)
    # Single-line error without trailing newline is preserved in the error message.
    no_nl = [sys.executable, "-c", "import sys; sys.stdout.write('fatal error no newline'); sys.exit(2)"]
    with pytest.raises(RuntimeError, match="fatal error no newline"):
        unmix._run(no_nl, lambda _: None, "taking it apart", None, 10.0)


def test_clock_handles_short_last_bar_without_zero_division():
    clock = vocals.Clock.of_bars([0.0, 2.0, 4.0, 6.0], 0, short=[(3, 0.5)])
    assert clock.step(7.0) == pytest.approx(52.0)
    assert clock.step(8.0) == pytest.approx(56.0)
    assert clock.step(8.5) == pytest.approx(68.0)


def test_vocals_silence_and_phrase_boundaries(tmp_path):
    assert vocals.words(np.zeros(22050)) == []
    assert vocals.words(np.array([])) == []
    s1, s2 = tmp_path / "s1.wav", tmp_path / "s2.wav"
    sf.write(s1, np.zeros(RATE), RATE)
    sf.write(s2, np.zeros(RATE), RATE)
    assert not vocals.sings(s1, s2)
    assert vocals._db(s1, 0.0, 0.5) == 0.0
    assert vocals._piece(s1, vocals.Clock.even(0.5, 0.0), 1.91, 2.08) is None

    # Phrases don't overlap each other, and only the last word may ring on past the end.
    w = np.zeros(RATE * 6)
    t = np.arange(int(0.5 * RATE)) / RATE
    tone = 0.4 * np.sin(2 * np.pi * 440 * t)
    for start in (0.5, 1.3, 3.0):
        w[int(start * RATE):int(start * RATE) + len(tone)] = tone
    clip = tmp_path / "edges.wav"
    sf.write(clip, w, RATE)
    picked = vocals.pick(clip, vocals.Clock.even(STEP, 0.5), 2)
    lines = picked["lines"]
    assert lines
    for i, line in enumerate(lines):
        assert -16 <= line["at"] < 32
        assert line["at"] + line["length"] <= 40
        if i + 1 < len(lines):
            assert line["at"] + line["length"] <= lines[i + 1]["at"]
    assert theme.read({"voice": {**picked, "file": str(clip), "bars": 2}}).voice is not None


def test_the_last_word_of_a_take_may_ring_on_past_its_end():
    line = {"at": 225, "length": 38, "warp": [[0, 1.0], [38, 5.0]]}
    voice = theme.read({"voice": {"file": "v.wav", "bars": 16, "lines": [line]}}).voice
    sounds, lines = compose.sung(voice, "Am", random.Random(0))
    assert sounds["line1"]["warp"] == line["warp"]
    assert lines["sing2"].split(" | ")[6].split() == [".", "line1", *"-" * 14]
    with pytest.raises(ValueError, match="more than a bar past the end"):
        theme.read({"voice": {"file": "v.wav", "bars": 16, "lines": [{"at": 225, "length": 60, "warp": [[0, 1.0], [60, 7.0]]}]}})
    with pytest.raises(ValueError, match="two lines start at step 225"):
        theme.read({"voice": {"file": "v.wav", "bars": 16, "lines": [line, line]}})
