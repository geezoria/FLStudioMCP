"""A track spec becomes an FL project: patterns, playlist, sidechain, filters, mixer, levels."""

from __future__ import annotations

import json
import math

import pytest

np = pytest.importorskip("numpy")
pytest.importorskip("scipy")
sf = pytest.importorskip("soundfile")

from fl_studio_mcp import flp_builder, flp_parser, flp_preview  # noqa: E402
from fl_studio_mcp.dnb import kit, project  # noqa: E402
from fl_studio_mcp.dnb.spec import load  # noqa: E402

BAR = project.BAR_TICKS


def track(**extra):
    spec = {
        "title": "Test Track", "bpm": 174, "key": "F minor",
        "sounds": {"yo": {"voice": "growl", "say": "yo"}},
        "patterns": {"drums": {"a": {"kick": "x.........x.....", "snare": "....X.......x..."}},
                     "sub": {"a": "F1 F1 F#1 F1 F1 G1 F1 F#1"}, "growl": {"a": ". . yo yo:G1@-3"}},
        "sections": [{"name": "Intro", "bars": 2, "drums": "a", "filter": {"drums": [300, 20000]}},
                     {"name": "Drop", "bars": 4, "drums": "a", "sub": "a", "growl": "- a"}],
    }
    return {**spec, **extra}


@pytest.fixture(scope="module")
def built(tmp_path_factory):
    folder = tmp_path_factory.mktemp("dnb")
    result = project.build(load(track()), folder, spec=track())
    return result, flp_parser.inspect_flp(result["flp_path"]), flp_preview.inspect_flp_render_graph(result["flp_path"])


def volume_at(points, step):
    """Value of an automation clip `(bar, value)` at a 16th; the later one where it jumps."""
    before = [p for p in points if p[0] * 16 <= step + 1e-6]
    after = [p for p in points if p[0] * 16 > step + 1e-6]
    if not after:
        return before[-1][1]
    (x0, y0), (x1, y1) = before[-1], after[0]
    return y0 + (y1 - y0) * (step / 16 - x0) / (x1 - x0)


# --- the project file ----------------------------------------------------------------------------


def test_the_project_opens_in_song_mode_without_the_song_info_window(built):
    data = project.Path(built[0]["flp_path"]).read_bytes()
    events = {key: bytes(payload) for key, payload in flp_parser._events(data[data.index(b"FLdt") + 8:])}
    assert (events[9], events[10]) == (b"\1", b"\0")


def test_the_build_leaves_project_spec_and_sounds(built):
    result, info, _ = built
    folder = project.Path(result["flp_path"]).parent
    assert folder.name == "Test Track" and result["warnings"] == []
    assert json.loads(project.Path(result["spec_path"]).read_text(encoding="utf-8")) == track()
    assert {p.stem.split("-")[0] for p in (folder / "kit").glob("*.wav")} == {"kick", "snare", "sub", "yo"}
    assert (info["title"], info["tempo"], info["warnings"]) == ("Test Track", 174.0, [])
    assert result["bars"] == 6 and result["length_s"] == pytest.approx(6 * 4 * 60 / 174, abs=0.1)


def test_channels_go_to_named_mixer_tracks(built):
    _, info, graph = built
    names = {t["index"]: t["name"] for t in info["mixer_tracks"]}
    channels = {c["name"]: c for c in info["channels"] if c["sample_path"]}
    assert {name: names[c["mixer_track"]] for name, c in channels.items()} == {
        "Kick": "Kick", "Snare": "Snare", "Sub": "Sub", "Yo": "Growl"}
    # A new bass note cuts the old one, and drums don't cut each other.
    assert len({c["cut_group"] for c in channels.values()}) == 4
    assert all(c["cut_group"] == c["cut_by"] for c in channels.values())
    routes = {(r["src"], r["dst"]) for r in graph["mixer_routing"]["routes"] if r["enabled"]}
    buses = project.TRACK
    # The sub reaches the master only through the ducked bus.
    assert {dst for src, dst in routes if src == buses["sub"]} == {buses["bass"]}
    assert {(buses["kick"], buses["drums"]), (buses["drums"], 0), (buses["bass"], 0)} <= routes


def test_phrases_repeat_in_the_playlist(built):
    _, info, _ = built
    patterns = {p["index"]: p for p in info["patterns"]}
    clips = [(patterns[c["pattern"]]["name"], c["position_ticks"] // BAR, c["length_ticks"] // BAR)
             for c in info["arrangements"][0]["clips"] if c.get("pattern")]
    # Four-bar phrases where the section has room, and the growl answers in every second bar.
    drums = [c for c in clips if c[0].startswith("Drums")]
    assert drums == [("Drums: a", 0, 1), ("Drums: a", 1, 1), ("Drums: a*4", 2, 4)]
    growl = next(p for p in patterns.values() if p["name"].startswith("Growl"))
    assert {n["position_ticks"] // BAR for n in growl["notes"]} == {1, 3}
    assert [(n["position_ticks"] % BAR // 24, n["midi"]) for n in growl["notes"][:2]] == [(8, 29), (12, 31)]


# --- sidechain and filters -------------------------------------------------------------------------


def test_the_basses_make_way_for_the_drums():
    song = load(track())
    ducks = project._duck_clips(song, unity=0.8)
    # Bars 3-6 have a bass; the bar before them only prepares the kick on the first beat.
    assert [bar for _, bar in ducks] == [1, 2, 3, 4, 5]
    points = ducks[1][0]
    assert volume_at(points, 0.0) == 0.0 and volume_at(points, 4.0) == 0.0 and volume_at(points, 10.0) == 0.0
    for free in (2.0, 3.5, 7.0, 9.5, 14.0):
        assert volume_at(points, free) == pytest.approx(0.8)
    assert volume_at(points, 16.0) == 0.0, "the next bar starts with a kick"
    assert volume_at(ducks[-1][0], 16.0) == pytest.approx(0.8)
    assert all(a[0] <= b[0] for points, _ in ducks for a, b in zip(points, points[1:]))


def test_the_breath_before_a_hit_is_as_long_as_the_spec_says():
    step_ms = 15000 / 174
    points = project._duck_clips(load(track(breath_ms=60)), 0.8)[1][0]
    assert volume_at(points, 4 - 50 / step_ms) == 0.0 and volume_at(points, 4 - 70 / step_ms) == pytest.approx(0.8)
    usual = project._duck_clips(load(track()), 0.8)[1][0]
    assert volume_at(usual, 4 - 10 / step_ms) == 0.0 and volume_at(usual, 4 - 20 / step_ms) == pytest.approx(0.8)


def test_hits_that_nearly_touch_share_one_silence():
    roll = track(breath_ms=100, patterns={"drums": {"a": {"kick": "x" + "." * 31, "snare": "." * 24 + "xxxx" + "...."}}, "sub": {"a": "F1 F1"}},
                 sections=[{"name": "Drop", "bars": 2, "drums": "a", "sub": "a"}])
    for points, _ in project._duck_clips(load(roll), 0.8):
        assert all(a[0] <= b[0] for a, b in zip(points, points[1:]))
        assert volume_at(points, 12.6) == 0.0 and volume_at(points, 8.0) == pytest.approx(0.8)


def test_a_variant_leaves_the_track_alone(tmp_path):
    made = project.build(load(track()), tmp_path, spec=track())
    home = tmp_path / "Test Track"
    before = {p: p.read_bytes() for p in home.glob("*.*")}
    other = project.build(load(track(master={"drive_db": -3})), tmp_path, spec=track(), to=home / "other.flp")
    assert other["flp_path"] == str(home / "other.flp") and not other["rendered"] and other["spec_path"] is None
    assert {p: p.read_bytes() for p in before} == before
    assert not project.edited(home / "Test Track.flp")
    (home / "Test Track.flp").write_bytes(b"saved in FL")
    assert project.edited(home / "Test Track.flp") and made["ok"]


def test_no_ducking_without_duck_or_bass():
    drums_only = track(sections=[{"name": "Beat", "bars": 2, "drums": "a"}])
    assert project._duck_clips(load(drums_only), 0.8) == []
    assert project._duck_clips(load(track(duck={"kick": 0, "snare": 0})), 0.8) == []


def test_a_filter_sweep_opens_again_for_the_next_section(built):
    _, info, _ = built
    drums = next(t for t in info["mixer_tracks"] if t["index"] == project.TRACK["drums"])
    assert [s["plugin"] for s in drums["slots"] if s["slot"] == 9] == ["Fruity Parametric EQ 2"]
    clips, _ = project._automation(load(track()), 0, {})
    sweep = next(c for c in clips if c["target"]["kind"] == "plugin_param")
    values = [p["value"] for p in sweep["points"]]
    assert sweep["target"] == {"kind": "plugin_param", "track": project.TRACK["drums"], "slot": 9, "param": 13}
    assert values[0] < values[1] and values[-1] == pytest.approx(1.0, abs=1e-3)
    assert sweep["points"][-1]["bar"] == 2.0


# --- levels ----------------------------------------------------------------------------------------


def test_channel_volume_follows_the_measured_law():
    for db, volume in ((0.0, 1.0), (-11.0, 0.5), (-4.4, 0.78), (5.18, 1.28)):
        assert flp_builder._db_to_channel_volume(db) == pytest.approx(volume, abs=0.01)
        assert 20 * math.log10(flp_preview._fl_channel_gain(volume)) == pytest.approx(db, abs=0.1)
    assert flp_builder._db_to_channel_volume(40) == 1.28 and flp_builder._db_to_channel_volume(-200) == 0.0


def test_velocity_law_is_the_one_of_fl():
    for db, velocity in ((0.0, 1.0), (-6.3, 0.78), (-15.0, 0.5), (-25.0, 0.25)):
        assert project.velocity_for_db(db) == pytest.approx(velocity, abs=0.01)
    assert project.velocity_for_db(3.0) == 1.0


def test_the_master_drive_gives_back_what_the_channels_left(built):
    """Channel + headroom is the level the spec asks for, also for a sound a section pushes up."""
    loud = track(sections=[{"name": "Drop", "bars": 2, "sub": "a", "growl": "a", "level": {"sub": 6, "growl": [-4, 9]}}])
    for spec in (track(), loud):
        song = load(spec)
        lifts = project._lifts(song)
        headroom = project._headroom(song, lifts)
        drive = project._effects(song, headroom)["master"][0]["params"]["main_level_db"]
        assert drive == pytest.approx(song.master["drive_db"] + headroom)
        kit = [project.KitSound(song.sounds[n], project.Path("x.wav"), None, False) for n in song.used_sounds()]
        for item, channel in zip(kit, project._channels(kit, lifts, headroom)):
            assert channel["volume_db"] <= 5.18, "within the range of FL's channel volume"
            assert channel["volume_db"] - 1.94 + headroom == pytest.approx(item.sound.db + lifts[item.sound.name])


def test_envelope_is_written_in_fl_units():
    import struct

    raw = struct.unpack("<17i", flp_builder._encode_volume_envelope({"attack_ms": 100, "sustain": 0.5}, "x"))
    assert raw[1] == 1 and raw[6] == 64
    assert 65.9 * math.expm1(1.0477e-4 * raw[3]) == pytest.approx(100, abs=0.1)
    assert flp_builder._encode_volume_envelope(None, "x") == flp_builder._FL_CHAN_218_B
    for bad in ({"attack": 1}, {"sustain": 2}, {"release_ms": -1}, {"release_ms": True}, [5]):
        with pytest.raises(ValueError, match="envelope"):
            flp_builder._encode_volume_envelope(bad, "x")


# --- building again ----------------------------------------------------------------------------------


def test_a_rebuild_renders_only_what_changed_and_keeps_an_edited_project(tmp_path):
    first = project.build(load(track()), tmp_path)
    flp = project.Path(first["flp_path"])
    again = project.build(load(track(mix={"growl": -3})), tmp_path)
    assert first["rendered"] and again["rendered"] == [] and again["kept_edit"] is None

    edited = flp.read_bytes() + b"saved in FL"
    flp.write_bytes(edited)
    other = track(sounds={"yo": {"voice": "growl", "say": "wai"}})
    third = project.build(load(other), tmp_path)
    assert third["rendered"] == ["yo"]
    assert project.Path(third["kept_edit"]).name == "Test Track (edited).flp"
    assert project.Path(third["kept_edit"]).read_bytes() == edited and flp.read_bytes() != edited

    flp.write_bytes(edited)
    assert project.Path(project.build(load(other), tmp_path)["kept_edit"]).name == "Test Track (edited 2).flp"


def test_a_project_kept_aside_keeps_the_sounds_it_was_made_from(tmp_path):
    first = project.build(load(track()), tmp_path)
    flp = project.Path(first["flp_path"])
    before = {path: path.read_bytes() for path in flp.parent.rglob("*.wav")}
    flp.write_bytes(flp.read_bytes() + b"saved in FL")
    again = project.build(load(track(sounds={"yo": {"voice": "growl", "say": "wai"}})), tmp_path)
    assert again["kept_edit"] and again["rendered"] == ["yo"]
    assert before and all(path.read_bytes() == sound for path, sound in before.items())


def test_old_sounds_are_forgotten_unless_a_project_was_built_with_them(tmp_path, monkeypatch):
    monkeypatch.setattr(kit, "SOUNDS_KEPT", 1)
    flp = project.Path(project.build(load(track()), tmp_path)["flp_path"])
    built_with = set(flp.parent.rglob("*.wav"))
    folder = next(iter(built_with)).parent
    loose = [folder / f"loose-{n}.wav" for n in range(3)]
    for path in loose:
        path.write_bytes(b"RIFF")
    kit.forget_sounds(folder, [])
    assert built_with and all(path.is_file() for path in built_with)
    assert not all(path.is_file() for path in loose)


def test_a_song_without_notes_is_refused(tmp_path):
    with pytest.raises(ValueError, match="nothing plays"):
        project.build(load(track(sections=[{"name": "Empty", "bars": 4}])), tmp_path)
    assert not (tmp_path / "Test Track").exists()


def test_failed_build_restores_edited_project(tmp_path, monkeypatch):
    first = project.build(load(track()), tmp_path)
    flp = project.Path(first["flp_path"])
    edited_bytes = flp.read_bytes() + b"user edit"
    flp.write_bytes(edited_bytes)

    def boom(*_args, **_kwargs):
        raise RuntimeError("simulated build failure")

    monkeypatch.setattr(flp_builder, "build_flp", boom)
    with pytest.raises(RuntimeError, match="simulated build failure"):
        project.build(load(track(mix={"growl": -2})), tmp_path)
    assert flp.read_bytes() == edited_bytes
    assert not flp.with_name("Test Track (edited).flp").exists()


def test_bar_crossing_duck_returns_fader_to_unity_for_breakdown_and_end():
    spec = track(
        duck={"snare": 1.0},
        patterns={"drums": {"fill": {"snare": "." * 15 + "x"}}, "sub": {"a": "F1 - - -"}, "music": {"p": "pad - - -"}},
        sections=[{"name": "Drop", "bars": 1, "drums": "fill", "sub": "a"},
                  {"name": "Break", "bars": 2, "music": "p"}],
    )
    ducks = dict((bar, pts) for pts, bar in project._duck_clips(load(spec), unity=0.8))
    # Bar 0 ends at 0.0 during the snare hold, so Bar 1 MUST get a release clip back to unity.
    assert 1 in ducks
    assert volume_at(ducks[1], 0.0) == 0.0 and volume_at(ducks[1], 1.0) == pytest.approx(0.8)
    assert volume_at(ducks[1], 16.0) == pytest.approx(0.8)
    # On the last bar of the song, the fader must also end at unity instead of staying muted.
    end_spec = track(duck={"snare": 1.5}, patterns={"drums": {"fill": {"snare": "." * 15 + "x"}}, "sub": {"a": "F1 - - -"}},
                     sections=[{"name": "Drop", "bars": 1, "drums": "fill", "sub": "a"}])
    last_pts = project._duck_clips(load(end_spec), unity=0.8)[-1][0]
    assert last_pts[-1] == (1.0, 0.8)


def test_odd_length_sections_with_multibar_patterns_and_sweeps_build(tmp_path):
    spec = track(
        patterns={"drums": {"a": {"kick": "x.........x.....", "snare": "....x.......x..."}},
                  "sub": {"a": "F1 - | G1 -"}},
        sections=[{"name": "Intro", "bars": 1, "drums": "a", "filter": {"drums": [300, 12000]}},
                  {"name": "OddDrop", "bars": 5, "drums": "a", "sub": "a", "level": {"sub": [-6, 0]}},
                  {"name": "Outro", "bars": 3, "drums": "a"}],
    )
    res = project.build(load(spec), tmp_path)
    info = flp_parser.inspect_flp(res["flp_path"])
    assert res["bars"] == 9 and info["warnings"] == []
    assert [m["position_ticks"] // BAR for m in info["arrangements"][0]["markers"]] == [0, 1, 6]


def test_own_samples_are_used_in_place(tmp_path):
    clap = tmp_path / "clap.wav"
    sf.write(clap, np.random.default_rng(1).normal(0, 0.1, 4410), 44100)
    spec = track(sounds={"clap": {"sample": str(clap), "bus": "snare"}},
                 patterns={"drums": {"a": {"clap": "....x.......x..."}}}, sections=[{"bars": 2, "drums": "a"}])
    result = project.build(load(spec), tmp_path / "out")
    info = flp_parser.inspect_flp(result["flp_path"])
    assert [c["sample_path"] for c in info["channels"]] == [str(clap.resolve())]
    assert result["rendered"] == []
