"""The `dnb_*` tools of the `dnb` extension as a client calls them: idea, preview, build, adjust, analyze, compare, sound."""

from __future__ import annotations

import asyncio
import json
import os
import time
from pathlib import Path

import pytest

pytest.importorskip("numpy")
pytest.importorskip("scipy")
pytest.importorskip("soundfile")

from mcp import Client  # noqa: E402

from fl_studio_mcp import fl_render, fl_windows, voice_to_midi  # noqa: E402
from fl_studio_mcp.dnb import compare, reference  # noqa: E402
from fl_studio_mcp.job_manager import JobCancelledError  # noqa: E402
from fl_studio_mcp.server import build_app  # noqa: E402
from fl_studio_mcp.tools import dnb  # noqa: E402

SPEC = {
    "title": "Tool Test", "bpm": 174, "key": "F minor",
    "patterns": {"drums": {"a": {"kick": "x.........x.....", "snare": "....x.......x..."}}, "sub": {"a": "F1 F1 F#1 F1"}},
    "sections": [{"name": "Drop", "bars": 4, "drums": "a", "sub": "a"}],
}


@pytest.fixture(autouse=True)
def _private_state(tmp_path, monkeypatch):
    for name in ("FLMCP_STATE_DIR", "FLMCP_USER_DATA_DIR", "FLMCP_ALLOWED_DIR"):
        monkeypatch.setenv(name, str(tmp_path / "state") if name == "FLMCP_STATE_DIR" else str(tmp_path))
    monkeypatch.setenv("FLMCP_TOOLSETS", "compact,dnb")


def call(*steps):
    """Run `(tool, args)` calls; returns the replies, or the error text."""
    async def go():
        out = []
        async with Client(build_app()) as client:
            for step in steps:
                reply = await client.call_tool(*(step(out) if callable(step) else step))
                text = reply.content[0].text
                out.append(text if reply.is_error else json.loads(text))
        return out

    return asyncio.run(go())


def test_an_idea_can_be_built_as_it_is(tmp_path):
    idea = {"style": "ragga", "seed": 3, "form": "drop"}
    sketch, guide, built = call(("dnb_idea", idea), ("dnb_idea", {"guide": True}),
                                ("dnb_build", {"idea": idea, "output_dir": str(tmp_path), "open_in_fl": False}))
    assert json.loads(Path(built["spec_path"]).read_text(encoding="utf-8")) == sketch["spec"]
    assert built["bars"] == sketch["bars"] and built["warnings"] == [] and Path(built["flp_path"]).is_file()
    assert "sections" in guide["guide"] and "ragga" in guide["styles"] and "guide" not in sketch


def test_a_track_is_adjusted_in_place_or_saved_under_a_new_title(tmp_path):
    first, louder, copy = call(
        ("dnb_build", {"spec": SPEC, "output_dir": str(tmp_path), "open_in_fl": False}),
        lambda out: ("dnb_build", {"spec_path": out[0]["spec_path"], "open_in_fl": False,
                                   "changes": {"mix": {"kick": 1.5}, "sections": {"Drop": {"bars": 8}}}}),
        lambda out: ("dnb_build", {"spec_path": out[0]["spec_path"], "open_in_fl": False, "changes": {"title": "Second"}}))
    assert louder["flp_path"] == first["flp_path"] and louder["bars"] == 8 and louder["rendered"] == []
    assert louder["sections"] == ["Drop (8 bars)"] and louder["patterns"] == {"drums": ["a"], "sub": ["a"]}
    saved = json.loads(Path(copy["spec_path"]).read_text(encoding="utf-8"))
    assert Path(copy["flp_path"]) == tmp_path / "Second" / "Second.flp" and saved["mix"] == {"kick": 1.5}


def test_a_preview_is_adjusted_and_then_built(tmp_path):
    first, better, built = call(
        ("dnb_preview", {"spec": SPEC, "output_dir": str(tmp_path)}),
        lambda out: ("dnb_preview", {"spec_path": out[0]["spec_path"], "changes": {"mix": {"kick": 1.5}}}),
        lambda out: ("dnb_build", {"spec_path": out[0]["spec_path"], "open_in_fl": False}))
    assert Path(first["wav_path"]) == tmp_path / "Tool Test" / "Tool Test preview.wav" and Path(first["wav_path"]).is_file()
    assert first["rendered"] and not better["rendered"] and not built["rendered"], "the project uses the sounds that were heard"
    assert better["spec_path"] == first["spec_path"] == built["spec_path"] and better["wav_path"] == first["wav_path"]
    assert json.loads(Path(built["spec_path"]).read_text(encoding="utf-8"))["mix"] == {"kick": 1.5}


def test_a_preview_of_some_sections(tmp_path):
    spec = SPEC | {"sections": [{**SPEC["sections"][0], "name": name, "bars": 1} for name in ("Intro", "Drop 1", "Drop 1+", "Drop 2")]}
    ask = {"spec": spec, "output_dir": str(tmp_path)}
    one, several, none = call(*(("dnb_preview", {**ask, "sections": names}) for names in (["drop 1"], ["drop"], ["Bridge"])))
    assert [s["name"] for s in one["sections"]] == ["Drop 1"], "an exact name is that section alone"
    assert [s["name"] for s in several["sections"]] == ["Drop 1", "Drop 1+", "Drop 2"]
    assert "no section 'Bridge'; there are Intro, Drop 1" in none
    assert json.loads(Path(one["spec_path"]).read_text(encoding="utf-8")) == spec, "the saved track is whole"


def test_a_preview_never_overwrites_another_track(tmp_path):
    ask = {"spec": SPEC, "output_dir": str(tmp_path)}
    first, same, other = call(("dnb_preview", ask), ("dnb_preview", ask), ("dnb_preview", {**ask, "changes": {"bpm": 172}}))
    assert first["spec_path"] == same["spec_path"]
    assert Path(other["spec_path"]) == tmp_path / "Tool Test 2" / "Tool Test 2.json"
    assert json.loads(Path(other["spec_path"]).read_text(encoding="utf-8"))["title"] == "Tool Test 2"
    assert json.loads(Path(first["spec_path"]).read_text(encoding="utf-8")) == SPEC


def test_the_default_folder_is_fl_studios_projects_folder(tmp_path):
    (built,) = call(("dnb_build", {"spec": SPEC, "open_in_fl": False}))
    assert Path(built["flp_path"]) == tmp_path / "FL Studio" / "Projects" / "fLMCP DnB" / "Tool Test" / "Tool Test.flp"


@pytest.mark.parametrize("args, message", [
    ({}, "exactly one of"),
    ({"spec": SPEC, "idea": {}}, "exactly one of"),
    ({"idea": {"sed": 1}}, "not 'sed'"),
    ({"spec": SPEC, "changes": {"sounds": {"kick": {"voice": "nope"}}}}, "nope"),
    ({"spec": SPEC, "changes": {"sounds": {"kick": {"sample": "C:/no/such.wav"}}}}, "kick"),
    ({"spec_path": "missing.json"}, "missing.json"),
])
def test_mistakes_are_explained_and_write_nothing(tmp_path, args, message):
    (error,) = call(("dnb_build", {"output_dir": str(tmp_path / "out"), "open_in_fl": False, **args}))
    assert message in str(error) and not (tmp_path / "out").exists()


def test_build_opens_and_renders_the_project(tmp_path, monkeypatch):
    opened, rendered = [], []
    monkeypatch.setattr(fl_windows, "reopen_project_in_fl", lambda path, **_: opened.append(path) or {"ok": True})

    def render(flp, wav, **options):
        rendered.append((flp, wav, options["cancel_event"].is_set()))
        return {"ok": True, "output_path": str(wav),
                "loudness": {"integrated_lufs": -4.44, "lra_lu": 3.31, "true_peak_dbtp": 1.8, "rms_dbfs": -7.0}}

    monkeypatch.setattr(fl_render, "render", render)
    (built,) = call(("dnb_build", {"spec": SPEC, "output_dir": str(tmp_path), "render": True}))
    flp = Path(built["flp_path"])
    assert opened == [str(flp)] and built["opened"] == {"ok": True}
    assert rendered == [(flp, flp.with_suffix(".wav"), False)]
    assert built["render"]["loudness"] == {"integrated_lufs": -4.4, "lra_lu": 3.3, "true_peak_dbtp": 1.8}


def test_a_cancelled_job_stops_the_render():
    cancelled = []

    def check():
        if cancelled:
            raise JobCancelledError("stop")

    flag = dnb._CancelFlag(check)
    start = time.monotonic()
    assert not flag.is_set() and not flag.wait(0.05) and time.monotonic() - start >= 0.04
    cancelled.append(True)
    assert flag.is_set() and flag.wait(0.01)


def test_analysis_never_overwrites_another_study(tmp_path, monkeypatch):
    song = tmp_path / "Song.wav"
    song.write_bytes(b"RIFF")
    heard = {"spec": SPEC | {"title": "Song study"}, "facts": {"bpm": 174.0}}
    monkeypatch.setattr(reference, "analyze", lambda path, **options: json.loads(json.dumps(heard)))
    ask = ("dnb_analyze", {"path": str(song), "output_dir": str(tmp_path)})
    first, same = call(ask, ask)
    assert first["spec_path"] == same["spec_path"] == str(tmp_path / "Song study" / "Song study.json")
    heard["spec"]["bpm"] = 172
    (other,) = call(ask)
    assert other["spec_path"] == str(tmp_path / "Song study 2" / "Song study 2.json")
    assert json.loads(Path(other["spec_path"]).read_text(encoding="utf-8"))["title"] == "Song study 2"


def test_analysis_passes_the_stems_on(tmp_path, monkeypatch):
    asked = []
    monkeypatch.setattr(reference, "analyze", lambda path, **options: asked.append(options["stems"]) or {"spec": SPEC, "facts": {}})
    song, stem = tmp_path / "Song.wav", tmp_path / "other.wav"
    for file in (song, stem):
        file.write_bytes(b"RIFF")
    ask = {"path": str(song), "output_dir": str(tmp_path)}
    missing, study = call(("dnb_analyze", {**ask, "stems": {"vocal": str(tmp_path / "vocals.wav")}}),
                          ("dnb_analyze", {**ask, "stems": {"growl": str(stem)}}))
    assert "stems.vocal: there is no file" in missing
    assert study["ok"] and asked == [{"growl": stem}]


def test_compare_finds_the_render_and_the_reference_of_a_spec(tmp_path, monkeypatch):
    asked = []
    monkeypatch.setattr(compare, "compare", lambda ours, theirs, **options: asked.append((ours, theirs, options)) or {"changes": {}})
    song, folder = tmp_path / "Song.wav", tmp_path / "Study"
    song.write_bytes(b"RIFF")
    folder.mkdir()
    spec = SPEC | {"notes": {"reference": str(song), "first_bar_s": 0.25}}
    (folder / "Study.json").write_text(json.dumps(spec), encoding="utf-8")
    ask = ("dnb_compare", {"spec_path": str(folder / "Study.json")})
    (missing, nothing) = call(ask, ("dnb_compare", {"render_path": str(song)}))
    assert "render=True" in missing and "reference_path" in nothing and not asked
    (folder / "Study.wav").write_bytes(b"RIFF")
    (result,) = call(ask)
    assert result["ok"] and asked == [(folder / "Study.wav", song, {"spec": spec, "bpm": 174, "first_bar_s": 0.25})]
    newer = folder / "Study preview.wav"
    newer.write_bytes(b"RIFF")
    os.utime(newer, (time.time() + 60,) * 2)
    call(ask)
    assert asked[-1][0] == newer, "the newer one of the render and the preview counts"


def test_release_masters_an_export_and_a_jam_remembers_it(tmp_path, monkeypatch):
    import numpy as np
    import soundfile as sf

    from fl_studio_mcp.dnb import jam_server
    from fl_studio_mcp.dnb.jam import Jam

    monkeypatch.setattr(jam_server, "page", lambda folder: "http://127.0.0.1:1/")
    export = tmp_path / "export.wav"
    t = np.arange(44100 * 4) / 44100
    sf.write(export, 0.4 * np.sin(2 * np.pi * 220 * t) * np.minimum(1, (4 - t) * 2), 44100)
    _, made, missing, outside = call(
        ("dnb_jam", {"idea": {"style": "roller", "form": "drop", "title": "Out"}}),
        ("dnb_release", {"track": "out", "mix": str(export), "artist": "Somebody"}),
        ("dnb_release", {"track": "Nobody"}),
        ("dnb_release", {"track": "Out", "mix": str(tmp_path / "none.wav")}))
    assert [Path(one["path"]).name for one in made["files"]] == ["Out (club).wav", "Out (streaming).wav"] and "instrumental" in made["note"]
    assert all(one["facts"]["true_peak_dbtp"] <= -0.95 for one in made["files"])
    assert Jam(Path(made["folder"]).parent).state()["release"]["files"] == made["files"]
    assert "there is no track 'Nobody'" in missing and "none.wav" in outside


def test_sound_lists_voices_and_renders_one(tmp_path):
    voices, made, wrong = call(
        ("dnb_sound", {}),
        ("dnb_sound", {"sound": {"voice": "growl", "say": "yao", "note": "F1"}, "name": "yao", "output_dir": str(tmp_path)}),
        ("dnb_sound", {"sound": {"voice": "growl", "sayy": "yao"}, "name": "bad", "output_dir": str(tmp_path)}))
    assert {"kick", "growl", "horn"} <= set(voices["voices"])
    assert Path(made["wav_path"]).stat().st_size > 40_000 and made["sound"]["say"] == "yao"
    assert "sayy" in wrong and not (tmp_path / "bad.wav").exists()


def test_a_growl_can_copy_the_microphone(tmp_path, monkeypatch):
    import numpy as np
    import soundfile as sf

    def record(seconds, *, samplerate, device):
        t = np.arange(int(seconds * samplerate)) / samplerate
        taken = tmp_path / "taken.wav"
        sf.write(taken, 0.3 * np.sign(np.sin(2 * np.pi * 110 * t)), samplerate)
        return taken

    monkeypatch.setattr(voice_to_midi, "record_wav", record)
    monkeypatch.setattr(dnb, "missing_packages", lambda **_: None)  # the [dev] extra has no sounddevice
    ask = ("dnb_sound", {"name": "me", "record_sec": 0.5, "output_dir": str(tmp_path / "out")})
    first, second, wrong = call(ask, ask, ("dnb_sound", {**ask[1], "sound": {"voice": "kick"}}))
    assert Path(first["wav_path"]).is_file() and Path(first["sound"]["like"]["file"]).name == "me voice.wav"
    assert Path(second["sound"]["like"]["file"]).name == "me voice 2.wav", "an earlier take is never overwritten"
    assert "growl" in wrong


def test_searches_lead_to_the_dnb_tools():
    async def go():
        async with Client(build_app()) as client:
            found = {}
            for query in ("make a drum and bass track", "recreate a drum and bass song from audio", "talking growl bass",
                          "compare my dnb track with reference", "listen to a drum and bass track without fl studio", "finish my dnb track, master and stems"):
                reply = await client.call_tool("fl_search_tools", {"query": query})
                found[query] = reply.content[0].text
            return found

    found = asyncio.run(go())
    for query, tool in (("make a drum and bass track", "dnb_build"), ("talking growl bass", "dnb_sound"),
                        ("recreate a drum and bass song from audio", "dnb_analyze"),
                        ("compare my dnb track with reference", "dnb_compare"),
                        ("listen to a drum and bass track without fl studio", "dnb_preview"),
                        ("finish my dnb track, master and stems", "dnb_release")):
        assert tool in found[query], query


def test_tool_input_hardening_and_unnamed_sections(tmp_path):
    wav = tmp_path / "ref.wav"
    wav.write_bytes(b"RIFF")
    unnamed = SPEC | {"sections": [{"bars": 1, "drums": "a", "sub": "a"}]}
    bad_bpm, bad_start, bad_name, empty_sec, named_ok, null_words = call(
        ("dnb_analyze", {"path": str(wav), "bpm": 0}),
        ("dnb_compare", {"render_path": str(wav), "reference_path": str(wav), "first_bar_s": -1}),
        ("dnb_sound", {"sound": {"voice": "kick"}, "name": "con", "output_dir": str(tmp_path)}),
        ("dnb_preview", {"spec": unnamed, "sections": [""], "output_dir": str(tmp_path)}),
        ("dnb_preview", {"spec": unnamed, "sections": ["Section 1"], "output_dir": str(tmp_path)}),
        ("dnb_build", {"idea": {"style": "jump_up", "seed": 1, "form": "drop", "words": None},
                       "output_dir": str(tmp_path / "nullwords"), "open_in_fl": False}),
    )
    assert "60..240" in bad_bpm
    assert "non-negative" in bad_start
    assert "reserved Windows" in bad_name
    assert "no section ''" in empty_sec
    assert named_ok["ok"] and [s["name"] for s in named_ok["sections"]] == ["Section 1"]
    assert null_words["ok"] and Path(null_words["flp_path"]).is_file()
