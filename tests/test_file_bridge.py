"""Tests for the file-based piano-roll bridge fallbacks (no FL / no MIDI)."""

from __future__ import annotations

import copy
import json
import runpy
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from fl_studio_mcp import file_bridge
from test_fl_windows import Registrar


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


def test_keystroke_delegates_to_file_bridge():
    # keystroke.py should no longer own its own copy of the paths.
    from fl_studio_mcp import keystroke
    assert keystroke.state_file() == file_bridge.STATE_FILE
    assert keystroke.request_file() == file_bridge.REQUEST_FILE


def _staged(monkeypatch, tmp_path, *, menu_ok, hotkey, state, reason="no piano roll is open"):
    import json
    (tmp_path / "ComposeWithLLM.pyscript").write_text("")
    for name, value in (("PR_DIR", tmp_path), ("REQUEST_FILE", tmp_path / "fLMCP_request.json"),
                        ("STATE_FILE", tmp_path / "fLMCP_state.json")):
        monkeypatch.setitem(file_bridge.__dict__, name, value)
    # `_staged` mocks `send_hotkey_windows` and exercises the Windows fallback contract;
    # macOS Cmd+Opt+Y repeat-fallback preservation is tested in test_prod_hardening_5_bridge_cli_ux.py.
    monkeypatch.setattr(file_bridge.sys, "platform", "win32")
    monkeypatch.setattr(file_bridge, "_LAST_NAMED_RUN", None)
    from fl_studio_mcp import fl_windows, keystroke
    monkeypatch.setattr(fl_windows, "run_piano_roll_script",
                        lambda script, folder: {"ok": True, "steps": 5} if menu_ok
                        else {"ok": False, "reason": reason})
    monkeypatch.setattr(keystroke, "send_hotkey_windows", lambda: hotkey)
    monkeypatch.setitem(file_bridge.__dict__, "wait_for_state", lambda wait, expected_request_id: state)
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
    assert queue == {"request_id": result["request_id"], "actions": [{"action": "clear"}]}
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


def test_compose_pyscript_resolves_custom_folder_without_dunder_file(tmp_path, monkeypatch):
    """Issues #24/#26: ComposeWithLLM.pyscript finds custom FL data folders even when __file__ is omitted."""
    import os
    import sys
    from pathlib import Path
    from types import SimpleNamespace

    pr_dir = tmp_path / "FlStudioData" / "FL Studio" / "Settings" / "Piano roll scripts"
    pr_dir.mkdir(parents=True)
    source = Path(__file__).parents[1] / "fl_bridge" / "piano_roll" / "ComposeWithLLM.pyscript"
    installed = pr_dir / source.name
    installed.write_bytes(source.read_bytes())

    monkeypatch.setitem(sys.modules, "flpianoroll", SimpleNamespace())
    monkeypatch.delenv("FLMCP_PIANO_ROLL_DIR", raising=False)
    monkeypatch.delenv("FLMCP_USER_DATA_DIR", raising=False)
    monkeypatch.setattr(sys, "path", [*sys.path, str(pr_dir) + os.sep])

    ns: dict[str, object] = {"__name__": "__main__"}
    exec(compile(installed.read_text(encoding="utf-8"), "<string>", "exec"), ns)
    assert Path(ns["REQUEST"]) == pr_dir / "fLMCP_request.json"
    assert Path(ns["STATE"]) == pr_dir / "fLMCP_state.json"

    # Without sys.path entry, cwd resolves cleanly too.
    monkeypatch.setattr(sys, "path", [p for p in sys.path if Path(p) != pr_dir])
    monkeypatch.chdir(pr_dir)
    assert Path(ns["_script_dir"]()) == pr_dir


def test_explicit_audio_target_failure_does_not_queue_edit(tmp_path, monkeypatch):
    monkeypatch.setenv("FLMCP_USER_DATA_DIR", str(tmp_path))
    file_bridge.PR_DIR.mkdir(parents=True)
    (file_bridge.PR_DIR/"ComposeWithLLM.pyscript").touch()
    monkeypatch.setattr(file_bridge, "open_piano_roll", lambda *a: {"opened": False, "reason": "offline"})
    result = file_bridge.stage_and_run([{"action": "clear"}], channel=1, require_target=True)
    assert not result["ok"] and result["staged_actions"] == 0
    assert not file_bridge.REQUEST_FILE.exists()

@pytest.mark.parametrize("reason", [
    "Allow Accessibility for the calling app.",
    "Open FL Studio and its Piano Roll, then retry the shortcut.",
])
def test_manual_queue_preserves_trigger_hint(tmp_path, monkeypatch, reason):
    result, queue = _staged(monkeypatch, tmp_path, menu_ok=False, hotkey=False, state=None, reason=reason)
    assert reason in result["note"] and queue["actions"] == [{"action": "clear"}]
    assert ("Accessibility" in result["note"]) == ("Accessibility" in reason)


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
    assert target == {"channel": 3, "pattern": 2, "require_target": True}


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
        assert kwargs["require_target"]
    stage.reset_mock()
    empty = registered["voice_notes_to_piano_roll"](notes=[], channel=4, pattern=3)
    assert not empty["ok"] and empty["notes_written"] == 0 and empty["reason"]
    stage.assert_not_called()


def test_replacing_with_no_notes_leaves_the_pattern_alone(monkeypatch, tmp_path):
    from unittest.mock import Mock

    from fl_studio_mcp import file_bridge

    monkeypatch.setitem(file_bridge.__dict__, "REQUEST_FILE", tmp_path / "fLMCP_request.json")
    staged = Mock(return_value={"ok": True})
    monkeypatch.setattr(file_bridge, "_stage_locked", staged)
    monkeypatch.setattr(file_bridge, "is_installed", lambda: True)
    result = file_bridge.stage_and_run([{"action": "clear"}, {"action": "add_notes", "notes": []}], channel=1, pattern=2)
    assert not result["ok"] and result["staged_actions"] == 0 and "piano_roll_clear" in result["hint"]
    staged.assert_not_called()
    assert file_bridge.stage_and_run([{"action": "clear"}])["ok"]


@pytest.fixture
def native_piano_roll(tmp_path, monkeypatch):
    class Note:
        velocity = release = pan = fcut = fres = .5
        muted = selected = porta = slide = False
        color = pitchofs = 0

        def clone(self):
            return copy.copy(self)

    class Score:
        PPQ, tsnum, tsden = 96, 4, 4
        noteCount = property(lambda self: len(self.notes))

        def __init__(self):
            original = Note()
            original.number, original.time, original.length, original.color = 55, 96, 24, 11
            original.muted, original.selected = True, True
            self.notes = [original]
            self.fail_pitch = None

        def getNote(self, index):
            return self.notes[index]

        def deleteNote(self, index):
            self.notes.pop(index)

        def addNote(self, note):
            if note.number == self.fail_pitch:
                raise RuntimeError("native insert failed")
            self.notes.append(note)

    score = Score()
    native = SimpleNamespace(score=score, Note=Note)
    monkeypatch.setitem(sys.modules, "flpianoroll", native)
    source = Path(__file__).parents[1] / "fl_bridge/piano_roll/ComposeWithLLM.pyscript"
    installed = tmp_path / source.name
    installed.write_bytes(source.read_bytes())
    monkeypatch.setitem(file_bridge.__dict__, "PR_DIR", tmp_path)
    script = runpy.run_path(str(installed))
    return native, script


def test_drum_failed_target_preserves_open_score(native_piano_roll, monkeypatch):
    from fl_studio_mcp import fl_windows
    from fl_studio_mcp.tools import generators

    native, script = native_piano_roll
    original = native.score.notes[:]
    trigger = Mock(side_effect=lambda *_: script["apply"]() or {"ok": True})
    monkeypatch.setattr(fl_windows, "run_piano_roll_script", trigger)
    select = Mock(return_value={"opened": False, "reason": "target unavailable"})
    monkeypatch.setattr(file_bridge, "open_piano_roll", select)
    registrar = Registrar()
    generators.register(registrar)
    result = registrar.tools["gen_emit_drum_pattern_notes"](channel=2, pattern=3, clear_first=True)
    assert not result["ok"] and result["staged_actions"] == 0
    select.assert_called_once_with(2, 3)
    trigger.assert_not_called()
    assert not file_bridge.REQUEST_FILE.exists() and native.score.notes == original


@pytest.mark.parametrize(("tool", "params", "target"), [
    ("piano_roll_clear", {"channel": 1}, (1, None)),
    ("piano_roll_delete_notes", {"pattern": 2, "notes": [{"midi": 55, "time_bars": .25}]}, (None, 2)),
])
def test_direct_edit_refuses_failed_explicit_target(native_piano_roll, monkeypatch, tool, params, target):
    from fl_studio_mcp import fl_windows
    from fl_studio_mcp.tools import piano_roll

    native, _ = native_piano_roll
    original = native.score.notes[0]
    trigger = Mock()
    select = Mock(return_value={"opened": False, "reason": "target unavailable"})
    monkeypatch.setattr(fl_windows, "run_piano_roll_script", trigger)
    monkeypatch.setattr(file_bridge, "open_piano_roll", select)
    registrar = Registrar()
    piano_roll.register(registrar)
    result = registrar.tools[tool](**params)
    assert result == {"ok": False, "error": "target unavailable", "staged_actions": 0}
    select.assert_called_once_with(*target)
    trigger.assert_not_called()
    assert native.score.notes == [original] and not file_bridge.REQUEST_FILE.exists()


def test_pending_import_refuses_export_and_write_to_another_score(native_piano_roll, tmp_path, monkeypatch):
    from fl_studio_mcp import bridge_client, fl_windows, keystroke, midi_io
    from fl_studio_mcp.tools import patterns, piano_roll

    native, script = native_piano_roll
    score_a = native.score
    score_b = type(score_a)()
    scores = {(0, 1): score_a, (1, 2): score_b}

    def select_target(channel, pattern):
        native.score = scores[channel, pattern]
        return {"opened": True, "channel": channel, "pattern": pattern}

    select = Mock(side_effect=select_target)
    monkeypatch.setattr(file_bridge, "open_piano_roll", select)
    trigger = Mock(return_value={"ok": False, "reason": "shortcut unavailable"})
    monkeypatch.setattr(fl_windows, "run_piano_roll_script", trigger)
    monkeypatch.setattr(keystroke, "send_hotkey_windows", lambda: False)
    input_path, output_path = tmp_path / "input.mid", tmp_path / "output.mid"
    midi_io.write_midi(input_path, [{"midi": 60, "color": 5}])
    output_path.write_bytes(b"existing destination")
    registrar = Registrar()
    piano_roll.register(registrar)
    load = registrar.tools["piano_roll_import_midi"]
    pending = load(str(input_path), channel=0, pattern=1, clear_first=True)
    assert not pending["ok"] and pending["staged_actions"] == 1
    queued = file_bridge.REQUEST_FILE.read_bytes()
    client = bridge_client.BridgeClient()
    exchange = Mock()
    monkeypatch.setattr(client, "_exchange", exchange)
    monkeypatch.setattr(patterns, "get_client", lambda: client)
    patterns.register(registrar)
    with pytest.raises(ValueError, match="Run ComposeWithLLM.*clear the request queue"):
        registrar.tools["pattern_select"](2)
    with pytest.raises(ValueError, match="Run ComposeWithLLM"):
        client.call_batch([("meta.ping", {}), ("channels.select", {"index": 1})])
    exchange.assert_not_called()
    export = registrar.tools["piano_roll_export_midi"]
    for rejected in (export(str(output_path), channel=1, pattern=2),
                     load(str(input_path), channel=1, pattern=2, clear_first=True)):
        assert not rejected["ok"] and rejected["staged_actions"] == 0
        assert "ComposeWithLLM" in rejected["hint"] and "clear" in rejected["hint"]
    with pytest.raises(ValueError, match="Run ComposeWithLLM"):
        with file_bridge.guard_piano_roll_actions(("ui.openPianoRoll",)):
            pytest.fail("A pending edit must block opening another Piano Roll")
    select.assert_called_once_with(0, 1)
    trigger.assert_called_once()
    assert file_bridge.REQUEST_FILE.read_bytes() == queued
    assert output_path.read_bytes() == b"existing destination"
    script["apply"]()
    assert [(n.number, n.color) for n in score_a.notes] == [(60, 5)]
    assert [(n.number, n.color) for n in score_b.notes] == [(55, 11)]


def test_legacy_piano_roll_actions_cannot_switch_scores_in_a_single_batch():
    with pytest.raises(ValueError, match="Run legacy Piano Roll actions individually"):
        with file_bridge.guard_piano_roll_actions(("pianoroll.clear", "ui.openPianoRoll")):
            pytest.fail("A legacy edit and a target change must not share a batch")


@pytest.mark.parametrize(("clear_first", "fail_pitch"), [(False, 60), (False, 62), (True, 62)])
def test_midi_import_rolls_back_native_insert_failure(
        native_piano_roll, tmp_path, monkeypatch, clear_first, fail_pitch):
    from fl_studio_mcp import fl_windows, midi_io
    from fl_studio_mcp.tools import piano_roll

    native, script = native_piano_roll
    original = native.score.notes[0]
    before = [vars(n).copy() for n in native.score.notes]
    native.score.fail_pitch = fail_pitch
    deletes = Mock(wraps=native.score.deleteNote)
    native.score.deleteNote = deletes
    monkeypatch.setattr(fl_windows, "run_piano_roll_script",
                        lambda *_: script["apply"]() or {"ok": True})
    path = tmp_path / "notes.mid"
    midi_io.write_midi(path, [{"midi": 60, "color": 4}, {"midi": 62, "time": 1}])
    registrar = Registrar()
    piano_roll.register(registrar)
    result = registrar.tools["piano_roll_import_midi"](str(path), clear_first=clear_first)
    assert not result["ok"] and result["import_note_count"] == 0
    assert "native insert failed" in result["error"]
    assert ("original notes restored" if clear_first else "original notes preserved") in result["error"]
    assert result["state"]["applied_count"] == 0
    assert result["state"]["errors"][0]["action"] == "import_notes"
    assert [vars(n) for n in native.score.notes] == before
    if not clear_first:
        assert native.score.notes[0] is original
        if fail_pitch == 60:
            deletes.assert_not_called()
        else:
            deletes.assert_called_once_with(1)
    assert json.loads(file_bridge.REQUEST_FILE.read_text()) == []


@pytest.mark.parametrize("failure", ["first", "second", "overflow", None])
def test_clear_then_add_is_one_reversible_replacement(native_piano_roll, monkeypatch, failure):
    from fl_studio_mcp import fl_windows

    native, script = native_piano_roll
    before = [vars(n).copy() for n in native.score.notes]
    monkeypatch.setattr(fl_windows, "run_piano_roll_script", lambda *_: script["apply"]() or {"ok": True})
    native.score.fail_pitch = {"first": 63, "second": 68}.get(failure)
    notes = [{"midi": 63}, {"midi": 68, "duration_bars": 1e308 if failure == "overflow" else 0.25}]
    result = file_bridge.stage_and_run([{"action": "clear"}, {"action": "add_notes", "notes": notes}])
    assert result["staged_actions"] == 2 and result["ok"] == (failure is None)
    assert json.loads(file_bridge.REQUEST_FILE.read_text()) == []
    assert result["state"]["applied_count"] == (0 if failure else 2)
    if failure:
        assert result["error"]
        assert [vars(n) for n in native.score.notes] == before
    else:
        assert [(n.number, n.length) for n in native.score.notes] == [(63, 96), (68, 96)]


def test_delayed_import_state_cannot_acknowledge_next_import(native_piano_roll, tmp_path, monkeypatch):
    from fl_studio_mcp import fl_windows, midi_io
    from fl_studio_mcp.tools import piano_roll

    _, script = native_piano_roll
    first_path, second_path = tmp_path / "first.mid", tmp_path / "second.mid"
    midi_io.write_midi(first_path, [{"midi": 64}])
    midi_io.write_midi(second_path, [{"midi": 70}])
    registrar = Registrar()
    piano_roll.register(registrar)
    load = registrar.tools["piano_roll_import_midi"]
    delayed = None

    def trigger(*_):
        nonlocal delayed
        if delayed is None:
            delayed = script["_process_queue"]()
        else:
            script["_export_state"](delayed)
            stale = file_bridge.read_state()
            assert (stale["request_id"], stale["applied_count"]) == (first["request_id"], 1)
            assert [note["midi"] for note in stale["notes"]] == [64]
        return {"ok": True}

    monkeypatch.setattr(fl_windows, "run_piano_roll_script", trigger)
    monkeypatch.setattr(piano_roll, "stage_and_run",
                        lambda actions, **kwargs: file_bridge.stage_and_run(actions, wait_sec=0, **kwargs))
    first = load(str(first_path), clear_first=True)
    assert not first["ok"] and first["state"] is None
    assert json.loads(file_bridge.REQUEST_FILE.read_text()) == []

    monkeypatch.setattr(piano_roll, "stage_and_run", file_bridge.stage_and_run)
    monkeypatch.setattr(file_bridge.time, "sleep", lambda _: script["apply"]())
    second = load(str(second_path), clear_first=True)
    assert second["ok"] and second["import_note_count"] == 1
    assert second["request_id"] == second["state"]["request_id"] != first["request_id"]
    assert [note["midi"] for note in second["state"]["notes"]] == [70]


def test_piano_roll_consumes_legacy_list_queue(native_piano_roll):
    _, script = native_piano_roll
    file_bridge.REQUEST_FILE.write_text(json.dumps([{"action": "add_notes", "notes": [{"midi": 70}]}]))
    script["apply"]()
    assert [note["midi"] for note in file_bridge.read_state()["notes"]] == [55, 70]
    assert "request_id" not in file_bridge.read_state()
    assert json.loads(file_bridge.REQUEST_FILE.read_text()) == []


def test_legacy_time_division_uses_sixteenth_steps_for_all_bar_operations(native_piano_roll):
    native, script = native_piano_roll
    native.score.tsden = 3  # Four beats of three sixteenth-note steps occupy 288 ticks.
    native.score.setTimelineSelection = Mock()
    dispatch = script["_dispatch"]
    dispatch({"action": "add_notes", "notes": [{"midi": 65, "time_bars": 1, "duration_bars": .5}]})
    added = native.score.notes[-1]
    assert (added.time, added.length) == (288, 144)
    dispatch({"action": "edit_notes", "filters": {"midi": 65}, "updates": {"time_delta_bars": .5}})
    assert added.time == 432
    assert dispatch({"action": "set_timeline_selection", "start_bars": 1, "end_bars": 2})[
        "timeline_selection"]["ok"]
    native.score.setTimelineSelection.assert_called_once_with(288, 576)
    script["_export_state"]()
    assert file_bridge.read_state()["quarters_per_bar"] == 3
