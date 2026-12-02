"""Tests for the file-based piano-roll bridge fallbacks (no FL / no MIDI)."""

from __future__ import annotations

from fl_studio_mcp import file_bridge


def test_open_piano_roll_without_channel_is_noop():
    r = file_bridge.open_piano_roll(channel=None)
    assert r["opened"] is False
    assert "channel" in r["reason"].lower()


def test_stage_and_run_reports_missing_pyscript(monkeypatch, tmp_path):
    # Point the piano-roll dir at an empty temp dir so is_installed() is False.
    monkeypatch.setitem(file_bridge.__dict__, "PR_DIR", tmp_path)
    r = file_bridge.stage_and_run([{"action": "clear"}])
    assert r["ok"] is False
    assert "not installed" in r["error"].lower()


def test_clear_request_queue_writes_empty_list(monkeypatch, tmp_path):
    req = tmp_path / "fLMCP_request.json"
    monkeypatch.setitem(file_bridge.__dict__, "REQUEST_FILE", req)
    file_bridge.clear_request_queue()
    assert req.read_text(encoding="utf-8").strip() == "[]"


def test_append_request_accumulates(monkeypatch, tmp_path):
    import json
    req = tmp_path / "fLMCP_request.json"
    monkeypatch.setitem(file_bridge.__dict__, "REQUEST_FILE", req)
    file_bridge.clear_request_queue()
    file_bridge._append_request({"action": "clear"})
    file_bridge._append_request({"action": "add_notes", "notes": []})
    data = json.loads(req.read_text(encoding="utf-8"))
    assert [a["action"] for a in data] == ["clear", "add_notes"]


def test_keystroke_delegates_to_file_bridge():
    # keystroke.py should no longer own its own copy of the paths.
    from fl_studio_mcp import keystroke
    assert keystroke.state_file() == file_bridge.STATE_FILE
    assert keystroke.request_file() == file_bridge.REQUEST_FILE


def _staged(monkeypatch, tmp_path, *, menu_ok, hotkey, state):
    import json
    (tmp_path / "ComposeWithLLM.pyscript").write_text("")
    for name, value in (("PR_DIR", tmp_path), ("REQUEST_FILE", tmp_path / "fLMCP_request.json"),
                        ("STATE_FILE", tmp_path / "fLMCP_state.json")):
        monkeypatch.setitem(file_bridge.__dict__, name, value)
    from fl_studio_mcp import fl_windows, keystroke
    monkeypatch.setattr(fl_windows, "run_piano_roll_script",
                        lambda script, folder: {"ok": True, "steps": 5} if menu_ok
                        else {"ok": False, "reason": "no piano roll is open"})
    monkeypatch.setattr(keystroke, "send_hotkey_windows", lambda: hotkey)
    monkeypatch.setitem(file_bridge.__dict__, "wait_for_state", lambda wait: state)
    result = file_bridge.stage_and_run([{"action": "clear"}], wait_sec=0.1)
    return result, json.loads((tmp_path / "fLMCP_request.json").read_text(encoding="utf-8"))


def test_stage_and_run_prefers_the_tools_menu(monkeypatch, tmp_path):
    result, _ = _staged(monkeypatch, tmp_path, menu_ok=True, hotkey=True, state={"noteCount": 0})
    assert result["ok"] is True
    assert result["trigger"] == "tools_menu"
    assert result["hotkey_sent"] is False


def test_stage_and_run_empties_the_queue_when_the_script_did_not_answer(monkeypatch, tmp_path):
    result, queue = _staged(monkeypatch, tmp_path, menu_ok=False, hotkey=True, state=None)
    assert result["ok"] is False
    assert result["trigger"] == "hotkey"
    assert queue == []
    assert "Check the piano roll before retrying" in result["note"]


def test_stage_and_run_keeps_the_queue_for_a_manual_run(monkeypatch, tmp_path):
    result, queue = _staged(monkeypatch, tmp_path, menu_ok=False, hotkey=False, state=None)
    assert result["ok"] is False
    assert result["trigger"] is None
    assert queue == [{"action": "clear"}]
    assert "no piano roll is open" in result["note"]


def test_runtime_data_folder_override_and_script_location(tmp_path, monkeypatch):
    import runpy
    import sys
    from pathlib import Path
    from types import SimpleNamespace
    from fl_studio_mcp import paths
    from fl_studio_mcp.tools import meta
    for name in ("OneDrive", "Relocated"):
        monkeypatch.setenv("FLMCP_USER_DATA_DIR", str(tmp_path/name))
        assert file_bridge.PR_DIR == paths.piano_roll_dir()
        file_bridge.clear_request_queue()
        assert file_bridge.REQUEST_FILE.read_text() == "[]"
        assert file_bridge.STATE_FILE.parent == paths.piano_roll_dir()
        assert meta._piano_roll_status()["pyscript_dir"] == str(paths.piano_roll_dir())
    source = Path(__file__).parents[1]/"fl_bridge/piano_roll/ComposeWithLLM.pyscript"
    installed = file_bridge.PR_DIR/source.name
    installed.write_bytes(source.read_bytes())
    monkeypatch.setitem(sys.modules, "flpianoroll", SimpleNamespace())
    script = runpy.run_path(str(installed))
    assert Path(script["REQUEST"]) == file_bridge.REQUEST_FILE
    assert Path(script["STATE"]) == file_bridge.STATE_FILE


def test_explicit_audio_target_failure_does_not_queue_edit(tmp_path, monkeypatch):
    monkeypatch.setenv("FLMCP_USER_DATA_DIR", str(tmp_path))
    file_bridge.PR_DIR.mkdir(parents=True)
    (file_bridge.PR_DIR/"ComposeWithLLM.pyscript").touch()
    monkeypatch.setattr(file_bridge, "open_piano_roll", lambda *a: {"opened": False, "reason": "offline"})
    result = file_bridge.stage_and_run([{"action": "clear"}], channel=1, require_target=True)
    assert not result["ok"] and result["staged_actions"] == 0
    assert not file_bridge.REQUEST_FILE.exists()

def test_mac_manual_queue_mentions_accessibility(tmp_path, monkeypatch):
    monkeypatch.setattr(file_bridge.sys, "platform", "darwin")
    result, queue = _staged(monkeypatch, tmp_path, menu_ok=False, hotkey=False, state=None)
    assert "Accessibility" in result["note"] and queue == [{"action": "clear"}]


def test_native_note_edits_follow_project_meter_and_preserve_neighbors(tmp_path, monkeypatch):
    import copy
    import runpy
    import sys
    from pathlib import Path
    from types import SimpleNamespace

    class Note:
        velocity = release = fcut = fres = pan = .5
        slide = porta = muted = selected = False
        color = pitchofs = 0
        def clone(self):
            return copy.copy(self)
    notes = []
    class Score:
        PPQ, tsnum, tsden = 96, 7, 2  # FL's 7/8 meter
        noteCount = property(lambda self: len(notes))
        getNote = staticmethod(notes.__getitem__)
        addNote = staticmethod(notes.append)
    monkeypatch.setitem(sys.modules, "flpianoroll", SimpleNamespace(score=Score(), Note=Note))
    source = Path(__file__).parents[1]/"fl_bridge/piano_roll/ComposeWithLLM.pyscript"
    installed = tmp_path / source.name
    installed.write_bytes(source.read_bytes())
    script = runpy.run_path(str(installed))
    dispatch = script["_dispatch"]
    dispatch({"action": "add_chord", "time_bars": 1, "duration_bars": .5, "slide": True,
              "color": 99, "release": .7, "notes": [{"midi": 60}, {"midi": 62}]})
    dispatch({"action": "add_notes", "notes": [{"midi": 60, "time": 1, "duration": 1}]})
    assert [(n.time, n.length) for n in notes] == [(336, 168), (336, 168), (96, 96)]
    unchanged = [vars(n).copy() for n in notes[1:]]
    dispatch({"action": "edit_notes", "filters": {"midi_min": 60, "midi_max": 62,
              "start_bars": 1, "end_bars": 2, "color": 15, "matches": [{"midi": 60, "time_bars": 1}]},
              "updates": {"transpose": -1, "velocity_delta": 2, "time_delta_bars": .5,
                          "duration_bars": .25, "muted": True, "porta": True, "fcut": -1,
                          "fres": 2, "pan": .25, "pitchofs": 200}})
    assert [vars(n) for n in notes[1:]] == unchanged
    dispatch({"action": "duplicate", "source_time_bars": 1.5, "length_bars": .25, "dest_time_bars": 3})
    script["_export_state"]()
    import json
    state = json.loads((tmp_path/"fLMCP_state.json").read_text())
    first, _, _, clone = state["notes"]
    assert (first["midi"], first["time_bars"], first["duration_bars"]) == (59, 1.5, .25)
    for key, value in dict(muted=True, slide=True, porta=True, color=15, velocity=1, fcut=0,
                           fres=1, pitchofs=120, pan=.25, release=.7).items():
        assert first[key] == clone[key] == value
    dispatch({"action": "edit_notes", "filters": {"matches": []}, "updates": {"color": 9}})
    assert notes[0].color == 15
    # Rounded bar time within 1/16 quarter tolerance still matches.
    dispatch({"action": "edit_notes", "filters": {"matches": [{"midi": 59, "time_bars": 1.503}]},
              "updates": {"color": 7}})
    assert notes[0].color == 7
    dispatch({"action": "edit_notes", "updates": {"color": 2}})
    assert all(n.color == 2 for n in notes)


def test_generator_emits_project_bars_without_controller(monkeypatch):
    from fl_studio_mcp.tools import generators
    monkeypatch.setattr(generators, "stage_and_run", lambda actions, **kw: (actions, kw))
    actions, target = generators._emit_notes_to_piano_roll(
        [{"midi": 64, "time": 1.5, "duration": .5}], channel=3, pattern=2)
    assert actions == [{"action": "clear"}, {"action": "add_notes", "notes": [
        {"midi": 64, "time_bars": 1.5, "duration_bars": .5, "velocity": .8}]}]
    assert target == {"channel": 3, "pattern": 2}


def test_timeline_selection_roundtrip_and_missing_api(tmp_path, monkeypatch):
    import json
    import runpy
    import sys
    from pathlib import Path
    from types import SimpleNamespace
    from unittest.mock import Mock

    import pytest

    from fl_studio_mcp import fl_windows
    from fl_studio_mcp.tools import piano_roll

    source = Path(__file__).parents[1] / "fl_bridge/piano_roll/ComposeWithLLM.pyscript"
    installed = tmp_path / source.name
    installed.write_bytes(source.read_bytes())
    monkeypatch.setitem(file_bridge.__dict__, "PR_DIR", tmp_path)
    score = SimpleNamespace(PPQ=96, tsnum=7, tsden=2, noteCount=0)
    monkeypatch.setitem(sys.modules, "flpianoroll", SimpleNamespace(score=score))
    script = runpy.run_path(str(installed))

    def trigger(*_):
        script["apply"]()
        return {"ok": True, "steps": 4}

    monkeypatch.setattr(fl_windows, "run_piano_roll_script", trigger)
    open_target = Mock(return_value={"opened": True, "channel": 3, "pattern": 2})
    monkeypatch.setattr(file_bridge, "open_piano_roll", open_target)
    registered = {}
    registrar = SimpleNamespace(
        read=lambda *a, **k: lambda func: func,
        write=lambda *a, **k: lambda func: registered.setdefault(func.__name__, func),
    )
    piano_roll.register(registrar)
    select = registered["piano_roll_set_timeline_selection"]
    result = select(0.25, 1.5, channel=3, pattern=2)
    assert not result["ok"] and "not supported" in result["error"] and result["hint"]
    score.setTimelineSelection = Mock()
    score.getTimelineSelection = Mock(return_value=(84, 504))
    result = select(0.25, 1.5, channel=3, pattern=2)
    assert result["ok"] and (result["start_tick"], result["end_tick"]) == (84, 504)
    score.setTimelineSelection.assert_called_once_with(84, 504)
    open_target.assert_called_with(3, 2)
    assert result["state"]["time_signature"] == [7, 8]
    with pytest.raises(ValueError, match="finite bars"):
        select(1, .5)
    assert json.loads((tmp_path / "fLMCP_request.json").read_text()) == []


def test_drum_and_voice_tools_forward_explicit_piano_roll_routing(monkeypatch):
    from types import SimpleNamespace
    from unittest.mock import Mock

    from fl_studio_mcp.tools import generators, voice

    registered = {}
    registrar = SimpleNamespace(
        read=lambda *a, **k: lambda func: func,
        write=lambda *a, **k: lambda func: registered.setdefault(func.__name__, func),
    )
    voice.register(registrar)
    generators.register(registrar)
    stage = Mock(return_value={"ok": True})
    monkeypatch.setattr(voice, "stage_and_run", stage)
    monkeypatch.setattr(generators, "stage_and_run", stage)
    note = {"midi": 60, "start_sec": 0.5, "duration_sec": 0.25}
    monkeypatch.setattr(voice, "_check_deps", lambda *a, **k: None)
    monkeypatch.setattr(voice, "record_wav", lambda *a, **k: "mic.wav")
    monkeypatch.setattr(voice, "_transcribe", lambda *a, **k: [voice.Note(**note, velocity=1, confidence=1)])
    for name, args in (
        ("voice_to_piano_roll", {}), ("voice_notes_to_piano_roll", {"notes": [note]}),
        ("gen_emit_drum_pattern_notes", {}),
    ):
        assert registered[name](channel=4, pattern=3, **args)["ok"]
        _, kwargs = stage.call_args
        assert (kwargs["channel"], kwargs["pattern"]) == (4, 3)
