"""Handing files to a running FL Studio, against a fake FL with its own clock."""

from __future__ import annotations

import subprocess
from pathlib import Path
from types import SimpleNamespace

import pytest

from fl_studio_mcp import bridge_client, fl_handoff, fl_render, fl_windows, plugin_database, undo_history
from fl_studio_mcp.fl_handoff import HandoffError
from fl_studio_mcp.fl_handoff import _end_helper as real_end_helper
from fl_studio_mcp.fl_handoff import find_running_fl as real_find_running_fl
from fl_studio_mcp.tools import channels as channel_tools

FL_PID, HELPER_PID = 10, 20
MAIN, DIALOG, BUTTON = fl_windows.MAIN_FORM_CLASS, fl_windows.DIALOG_CLASS, fl_windows.BUTTON_CLASS
FST = Path("Bass.fst")
FLP = Path("Beat.flp")


class FakeFL:
    """The parts of FL and its bridge that `fl_handoff` uses. `later` runs after the hand-off."""

    def __init__(self):
        self.now = 100.0
        self.names = ["Kick", "Snare"]
        self.undo = [3, 1, 1]
        self.changed = False
        self.recording = False
        self.busy = False  # FL is loading or shows a dialog, so the bridge holds commands back
        self.windows = [(1, MAIN, "FL Studio 2026", FL_PID)]
        self.children: dict[int, list] = {}
        self.posted: list = []
        self.calls: list = []
        self.handed: list = []
        self.helper_waits: list = []
        self._timeline: list = []

    def later(self, delay, step):
        self._timeline.append((delay, step))

    def sleep(self, sec):
        self.now += sec
        self._run_due()

    def _run_due(self):
        if self.handed:
            start = self.handed[0][1]
            due = [item for item in self._timeline if start + item[0] <= self.now + 1e-9]
            self._timeline = [item for item in self._timeline if item not in due]
            for _, step in sorted(due, key=lambda item: item[0]):
                step()

    def spawn(self, exe, path):
        self.handed.append((path, self.now))
        self._run_due()
        return SimpleNamespace(pid=HELPER_PID)

    def list_windows(self, _user32, parent=None):
        return self.children.get(parent, []) if parent is not None else list(self.windows)

    def actions(self):
        return [action for action, _ in self.calls]

    def call(self, action, **params):
        self.calls.append((action, params))
        if action == "project.loadStatus":
            return {"ok": True, "busy": self.busy, "changed": self.changed, "undo": list(self.undo),
                    "channel_count": len(self.names)}
        if self.busy:
            raise TimeoutError("not run, because FL was busy")
        if action == "transport.status":
            return {"is_recording": self.recording}
        if action == "channels.all":
            return {"channels": [{"index": i, "name": n} for i, n in enumerate(self.names)]}
        if action == "project.changedFlag":
            return {"ok": True, "changed": self.changed, "flag": int(self.changed)}
        if action == "project.saveUndo":
            self.undo = [self.undo[0] + 1, 1, 2]
            return {"ok": True}
        if action == "mixer.trackInfo" and params["track"] > 16:
            raise ValueError("Mixer track out of range")
        if action == "channels.setName":
            self.names[params["index"]] = params["name"]
        return {"ok": True}

    # What FL does with an instrument: the channel, then the plugin, then the undo step.
    def loads_instrument(self, name="Sytrus", channel=0.3, plugin=1.0, undo=True):
        def finish():
            self.names[-1] = name
            self.busy = False
            if undo:
                self.undo = [self.undo[0] + 1, 1, 2]

        self.later(channel, lambda: self.names.append("Generator"))
        self.later(channel + 0.15, lambda: setattr(self, "busy", True))
        if plugin is not None:
            self.later(plugin, finish)


@pytest.fixture
def fl(monkeypatch):
    fake = FakeFL()
    user32 = SimpleNamespace(PostMessageW=lambda *args: fake.posted.append(args) or 1)
    monkeypatch.setattr(fl_handoff, "time", SimpleNamespace(monotonic=lambda: fake.now, sleep=fake.sleep))
    monkeypatch.setattr(fl_handoff, "find_running_fl", lambda: fl_handoff.RunningFL(FL_PID, Path("FL64.exe")))
    monkeypatch.setattr(fl_handoff, "_spawn_helper", fake.spawn)
    monkeypatch.setattr(fl_handoff, "_end_helper", lambda proc, wait: fake.helper_waits.append((proc.pid, wait)))
    monkeypatch.setattr(fl_windows, "_user32", lambda: user32)
    monkeypatch.setattr(fl_windows, "_windows", fake.list_windows)
    monkeypatch.setattr(bridge_client, "_pid_is_alive", lambda pid: True)
    return fake


def _refused(call) -> HandoffError:
    with pytest.raises(HandoffError) as info:
        call()
    return info.value


# --- find_running_fl -------------------------------------------------------------------------


def _running(monkeypatch, windows, instances=None, exe=Path("FL64.exe")):
    monkeypatch.setattr(fl_handoff.sys, "platform", "win32")
    monkeypatch.setattr(fl_windows, "_user32", lambda: object())
    monkeypatch.setattr(fl_windows, "_windows", lambda _u, parent=None: windows)
    monkeypatch.setattr(fl_windows, "_process_image_path", lambda pid: exe)
    count = len({w[3] for w in windows if w[1] == MAIN}) if instances is None else instances
    monkeypatch.setattr(fl_render, "_check_fl_instance_count", lambda *, fresh=False: count)


def test_find_running_fl_returns_the_only_instance(monkeypatch):
    _running(monkeypatch, [(1, MAIN, "FL", 10), (2, DIALOG, "Another app", 99)])
    assert real_find_running_fl() == fl_handoff.RunningFL(10, Path("FL64.exe"))


@pytest.mark.parametrize(("windows", "instances", "code"), [
    ([], 0, "fl_not_running"),
    ([], 1, "fl_not_ready"),  # the process is there, its main window isn't
    ([(1, MAIN, "FL", 10), (2, MAIN, "FL", 11)], None, "multiple_fl_instances"),
    ([(1, MAIN, "FL", 10)], 2, "multiple_fl_instances"),
    ([(1, MAIN, "FL", 10), (2, DIALOG, "Confirm", 10)], None, "dialog_open"),
    ([(1, MAIN, "FL", 10), (2, fl_windows.FILE_DIALOG_CLASS, "", 10)], None, "dialog_open"),
])
def test_find_running_fl_refusals(monkeypatch, windows, instances, code):
    _running(monkeypatch, windows, instances)
    error = _refused(real_find_running_fl)
    assert error.code == code
    assert error.as_dict()["ok"] is False and error.as_dict()["hint"]


def test_find_running_fl_needs_windows_and_a_readable_process(monkeypatch):
    _running(monkeypatch, [(1, MAIN, "FL", 10)], exe=None)
    assert _refused(real_find_running_fl).code == "fl_executable_unknown"
    monkeypatch.setattr(fl_handoff.sys, "platform", "darwin")
    assert _refused(real_find_running_fl).code == "unsupported_platform"


def test_end_helper_kills_only_a_helper_that_hangs():
    class Proc:
        pid = HELPER_PID

        def __init__(self, hangs):
            self.hangs, self.killed = hangs, False

        def wait(self, timeout):
            if self.hangs and not self.killed:
                raise subprocess.TimeoutExpired("FL64.exe", timeout)

        def kill(self):
            self.killed = True

    done, stuck = Proc(False), Proc(True)
    assert real_end_helper(done, 1) is True and not done.killed
    assert real_end_helper(stuck, 1) is False and stuck.killed

    class AccessDeniedProc(Proc):
        def kill(self):
            raise PermissionError("access denied")

    denied = AccessDeniedProc(True)
    assert real_end_helper(denied, 1) is False


# --- load_instrument -------------------------------------------------------------------------


def test_load_instrument_waits_for_the_plugin_behind_the_channel(fl):
    fl.loads_instrument()
    result = fl_handoff.load_instrument(FST, fl)
    assert (result["ok"], result["index"], result["name"], result["channel_count"]) == (True, 2, "Sytrus", 3)
    assert "still_loading" not in result and "open_dialogs" not in result
    # Not before the plugin (1.0 s) has held, and not much later.
    assert 1.0 + fl_handoff._STABLE_SEC <= result["load_sec"] < 2.0
    assert fl.handed[0][0] == FST
    assert fl.helper_waits == [(HELPER_PID, fl_handoff._HELPER_EXIT_SEC)]


def test_load_instrument_takes_the_late_preset_name(fl):
    fl.loads_instrument(name="FLEX")
    fl.later(1.15, lambda: fl.names.__setitem__(-1, "Warm Keys"))
    assert fl_handoff.load_instrument(FST, fl)["name"] == "Warm Keys"


def test_load_instrument_reads_no_channel_before_the_plugin_is_in(fl, monkeypatch):
    fl.loads_instrument()
    real_call, during_load = fl.call, []

    def call(action, **params):
        if len(fl.names) > 2 and fl.names[-1] == "Generator":
            during_load.append(action)
        return real_call(action, **params)

    monkeypatch.setattr(fl, "call", call)
    assert fl_handoff.load_instrument(FST, fl)["ok"] is True
    assert set(during_load) == {"project.loadStatus"}  # a channel read here can crash FL


def test_load_instrument_with_a_full_undo_history(fl):
    fl.loads_instrument(undo=False)  # the history can't grow any more
    result = fl_handoff.load_instrument(FST, fl)
    assert result["name"] == "Sytrus" and "still_loading" not in result
    assert result["load_sec"] >= 1.0 + fl_handoff._STABLE_ALONE_SEC


def test_load_instrument_reports_a_plugin_that_is_still_loading(fl):
    fl.loads_instrument(plugin=None)
    result = fl_handoff.load_instrument(FST, fl, timeout=5)
    assert (result["ok"], result["index"], result["name"], result["still_loading"]) == (True, 2, None, True)


@pytest.mark.parametrize("plugin", [1.0, None])
def test_load_instrument_does_not_guess_between_two_new_channels(fl, plugin):
    fl.loads_instrument(plugin=plugin)
    fl.later(0.35, lambda: fl.names.insert(2, "Added by hand"))
    refused = _refused(lambda: fl_handoff.load_instrument(FST, fl, timeout=5))
    assert refused.code == "ambiguous_channel" and "channel_all" in refused.hint
    assert refused.details == {"first_new_index": 2, "channel_count": 4}


def test_load_instrument_survives_a_bridge_that_misses_some_calls(fl, monkeypatch):
    fl.loads_instrument()
    real_call = fl.call

    def call(action, **params):
        if fl.handed and fl.now - fl.handed[0][1] < 0.8:
            raise TimeoutError("no response")
        return real_call(action, **params)

    monkeypatch.setattr(fl, "call", call)
    assert fl_handoff.load_instrument(FST, fl)["name"] == "Sytrus"


def test_load_instrument_that_never_shows_up(fl):
    error = _refused(lambda: fl_handoff.load_instrument(FST, fl, timeout=3))
    assert error.code == "load_not_confirmed" and "channel_all" in error.hint
    assert fl.helper_waits == [(HELPER_PID, 0.0)]


def test_load_instrument_gives_up_early_behind_a_dialog(fl):
    fl.later(0.2, lambda: fl.windows.append((5, DIALOG, "Plugin missing", FL_PID)))
    fl.windows.append((6, DIALOG, "Somebody else", 99))
    error = _refused(lambda: fl_handoff.load_instrument(FST, fl))
    assert error.code == "dialog_open" and error.details["open_dialogs"] == ["Plugin missing"]
    assert fl.now - 100 < 2 * fl_handoff._DIALOG_GRACE_SEC


def test_load_instrument_ignores_a_dialog_that_closes_by_itself(fl):
    fl.later(0.2, lambda: fl.windows.append((5, DIALOG, "Loading", FL_PID)))
    fl.later(1.5, lambda: fl.windows.pop())
    fl.loads_instrument(channel=3.0, plugin=3.4)
    assert "open_dialogs" not in fl_handoff.load_instrument(FST, fl)


def test_load_instrument_refuses_while_recording(fl):
    fl.recording = True
    assert _refused(lambda: fl_handoff.load_instrument(FST, fl)).code == "recording"
    assert fl.handed == []


@pytest.mark.parametrize(("load", "path"), [
    (fl_handoff.load_instrument, FST), (fl_handoff.open_project, FLP),
])
def test_an_fl_that_dies_while_loading_is_reported(fl, monkeypatch, load, path):
    real_call = fl.call

    def call(action, **params):
        if fl.handed:
            raise RuntimeError("bridge unavailable")
        return real_call(action, **params)

    monkeypatch.setattr(fl, "call", call)
    monkeypatch.setattr(bridge_client, "_pid_is_alive", lambda pid: not (pid == FL_PID and fl.handed))
    error = _refused(lambda: load(path, fl))
    assert error.code == "fl_exited" and path.name in error.hint
    assert fl.now - 100 < 1


def test_an_older_bridge_is_refused_before_anything_is_handed_over(fl, monkeypatch):
    real_call = fl.call
    monkeypatch.setattr(fl, "call", lambda action, **p: {"ok": True, "last_project_load": None}
                        if action == "project.loadStatus" else real_call(action, **p))
    assert _refused(lambda: fl_handoff.load_instrument(FST, fl)).code == "bridge_outdated"
    assert fl.handed == []


def test_a_second_instance_is_closed_again(fl):
    fl.later(0.2, lambda: fl.windows.append((9, MAIN, "FL Studio 2026", HELPER_PID)))
    error = _refused(lambda: fl_handoff.load_instrument(FST, fl))
    assert error.code == "second_instance_started" and "administrator" in error.hint
    assert fl.helper_waits == [(HELPER_PID, 0.0)]


def test_a_helper_that_cannot_start(fl, monkeypatch):
    def denied(exe, path):
        raise PermissionError("access denied")

    monkeypatch.setattr(fl_handoff, "_spawn_helper", denied)
    assert _refused(lambda: fl_handoff.load_instrument(FST, fl)).code == "handoff_failed"


# --- open_project ----------------------------------------------------------------------------


def _opens_project(fl, names=("Piano", "Bass"), reset=1.0, ready=2.0, changed_after=False):
    def start():
        fl.undo, fl.names, fl.changed = [1, 1, 0], ["Generator"] * len(names), True

    fl.later(reset - 0.1, lambda: setattr(fl, "busy", True))
    fl.later(reset, start)
    fl.later(ready, lambda: setattr(fl, "busy", False))
    fl.later(ready + 0.2, lambda: (setattr(fl, "names", list(names)), setattr(fl, "changed", changed_after)))


def test_open_project_waits_for_the_plugins(fl):
    _opens_project(fl)
    result = fl_handoff.open_project(FLP, fl)
    assert result["ok"] is True and result["load_confirmed"] is True and "still_loading" not in result
    assert fl.names == ["Piano", "Bass"] and result["load_sec"] >= 2.2 + fl_handoff._STABLE_SEC
    assert "project.saveUndo" not in fl.actions()  # the history was long enough to notice a reset
    assert "channels.all" not in fl.actions()


def test_open_project_marks_a_fresh_history(fl):
    fl.undo = [1, 1, 0]
    _opens_project(fl)
    assert fl_handoff.open_project(FLP, fl)["load_confirmed"] is True
    assert ("project.saveUndo", {"name": fl_handoff._UNDO_MARKER, "flags": 0}) in fl.calls


def test_open_project_does_not_take_another_edit_for_a_load(fl):
    fl.undo = [5, 1, 1]
    fl.later(0.5, lambda: setattr(fl, "undo", [3, 1, 2]))  # an edit after an undo
    result = fl_handoff.open_project(FLP, fl, timeout=3)
    assert result["ok"] is True and result["load_confirmed"] is None


def test_open_project_accepts_a_project_that_stays_changed(fl):
    _opens_project(fl, changed_after=True)
    result = fl_handoff.open_project(FLP, fl)
    assert result["load_confirmed"] is True and "still_loading" not in result


def test_open_project_refuses_unsaved_changes(fl):
    fl.changed = True
    error = _refused(lambda: fl_handoff.open_project(FLP, fl))
    assert error.code == "unsaved_changes" and "Save as" in error.hint
    assert fl.handed == [] and "project.saveUndo" not in fl.actions()


def test_open_project_refuses_when_the_state_is_unknown(fl, monkeypatch):
    real_call = fl.call
    monkeypatch.setattr(fl, "call", lambda action, **p: {"ok": False} if action == "project.changedFlag"
                        else real_call(action, **p))
    assert _refused(lambda: fl_handoff.open_project(FLP, fl)).code == "unsaved_state_unknown"
    assert fl.handed == []


@pytest.mark.parametrize(("title", "buttons", "cancelled"), [
    ("Confirm", 3, True), ("Confirm", 2, False), ("Missing files", 3, False),
])
def test_open_project_cancels_only_the_save_prompt(fl, title, buttons, cancelled):
    fl.children[5] = [(50 + i, BUTTON, "", FL_PID) for i in range(buttons)]
    fl.later(0.2, lambda: fl.windows.append((5, DIALOG, title, FL_PID)))
    if cancelled:
        assert _refused(lambda: fl_handoff.open_project(FLP, fl)).code == "unsaved_changes"
        assert fl.posted == [(5, fl_windows.WM_CLOSE, 0, 0)]
    else:
        result = fl_handoff.open_project(FLP, fl)
        assert result["load_confirmed"] is None and result["open_dialogs"] == [title]
        assert fl.posted == []


def test_cancel_save_prompt_verifies_live_window_and_pid(fl, monkeypatch):
    # Closed window (no longer present in live enumeration) must not receive WM_CLOSE.
    fl.children[5] = [(50 + i, BUTTON, "", FL_PID) for i in range(3)]
    assert fl_handoff._cancel_save_prompt([(5, "Confirm")], FL_PID) is False
    assert fl.posted == []

    # Same HWND owned by a different process must not receive WM_CLOSE.
    fl.windows.append((5, DIALOG, "Confirm", 999))
    assert fl_handoff._cancel_save_prompt([(5, "Confirm")], FL_PID) is False
    assert fl.posted == []

    # PostMessageW returning 0 (failure) reports False.
    fl.windows[-1] = (5, DIALOG, "Confirm", FL_PID)
    monkeypatch.setattr(fl_windows, "_user32", lambda: SimpleNamespace(PostMessageW=lambda *a: 0))
    assert fl_handoff._cancel_save_prompt([(5, "Confirm")], FL_PID) is False


def test_open_project_refuses_if_dirty_after_save_undo(fl, monkeypatch):
    fl.undo = [1, 1, 0]
    real_call = fl.call

    def call(action, **params):
        res = real_call(action, **params)
        if action == "project.saveUndo":
            fl.changed = True
        return res

    monkeypatch.setattr(fl, "call", call)
    assert _refused(lambda: fl_handoff.open_project(FLP, fl)).code == "unsaved_changes"
    assert fl.handed == []


def test_load_state_ignores_missing_or_non_int_counts(fl, monkeypatch):
    monkeypatch.setattr(fl, "call", lambda action, **p: {
        "ok": True, "busy": False, "changed": None, "undo": [None, None, None], "channel_count": None,
    })
    running = fl_handoff.RunningFL(FL_PID, Path("FL64.exe"))
    assert fl_handoff._load_state(fl, running, FST) is None


def test_undo_skips_polling_when_step_returns_ok_false(undo_clock):
    calls = []

    class FailClient:
        def call(self, action, **_params):
            calls.append(action)
            return {"ok": False, "error": "nope", "history_before": {"count": 3, "position": 1, "last": "Edit"}}

    reply = undo_history.step_undo_history(FailClient(), "project.undo")
    assert reply["ok"] is False and calls == ["project.undo"] and undo_clock[0] == 0.0


# --- the undo history ------------------------------------------------------------------------


class UndoClient:
    def __init__(self, histories, before=None, reply=None):
        self.histories = list(histories)
        self.reply = reply or {"ok": True, "history_before": before or {"count": 3, "position": 1, "last": "Edit"}}

    def call(self, action, **_params):
        if action in ("project.undo", "project.redo"):
            return self.reply
        value = self.histories.pop(0) if len(self.histories) > 1 else self.histories[0]
        if isinstance(value, Exception):
            raise value
        return dict(zip(("count", "position", "last"), value, strict=True))


@pytest.fixture
def undo_clock(monkeypatch):
    now = [0.0]
    monkeypatch.setattr(undo_history, "time", SimpleNamespace(
        monotonic=lambda: now[0], sleep=lambda sec: now.__setitem__(0, now[0] + sec)))
    return now


def test_undo_reports_whether_the_history_moved(undo_clock):
    step = undo_history.step_undo_history
    same, moved = (3, 1, "Edit"), (3, 2, "Edit")
    late = step(UndoClient([same, same, TimeoutError("busy"), moved]), "project.undo")
    assert late == {"ok": True, "history_moved": True} and undo_clock[0] < 1
    assert step(UndoClient([same]), "project.redo") == {"ok": True, "history_moved": False}


def test_undo_does_not_guess_the_outcome(undo_clock):
    step = undo_history.step_undo_history
    # FL never answered, the bridge couldn't read the history, or it is an older bridge.
    assert step(UndoClient([TimeoutError("busy")]), "project.undo") == {"ok": True}
    assert step(UndoClient([(1, 1, 0)], before={"error": "no history"}), "project.undo") == {"ok": True}
    old = UndoClient([(1, 1, 0)], reply={"ok": True})
    assert step(old, "project.undo") == {"ok": True}


# --- channel_load_instrument -----------------------------------------------------------------


class _Registrar:
    def __init__(self):
        self.tools = {}

    def read(self, *_args, **_kwargs):
        return lambda fn: self.tools.setdefault(fn.__name__, fn)

    write = read


@pytest.fixture
def load(fl, monkeypatch, tmp_path):
    registrar = _Registrar()
    channel_tools.register(registrar)
    found = plugin_database.PresetEntry("Lush Pad", "Sytrus", "generator", "factory", "", tmp_path / "Lush Pad.fst")
    monkeypatch.setattr(plugin_database, "instrument_file", lambda plugin, preset=None: found)
    monkeypatch.setattr(channel_tools, "get_client", lambda: fl)
    monkeypatch.setattr(fl_handoff, "is_supported", lambda: True)
    return registrar.tools["channel_load_instrument"]


def test_tool_loads_names_and_routes_the_channel(fl, load):
    fl.loads_instrument()
    result = load("Sytrus", preset="Lush Pad", name="Pad", mixer_track=4)
    assert (result["index"], result["name"], result["mixer_track"]) == (2, "Pad", 4)
    assert (result["plugin"], result["preset"], result["undo_steps"]) == ("Sytrus", "Lush Pad", 3)
    assert "warnings" not in result
    assert fl.calls[-3:] == [
        ("channels.setName", {"index": 2, "name": "Pad"}),
        ("channels.routeToMixer", {"index": 2, "mixer_track": 4}),
        ("channels.select", {"index": 2}),
    ]


def test_tool_without_extras_is_one_undo_step(fl, load):
    fl.loads_instrument()
    result = load("Sytrus")
    assert result["undo_steps"] == 1 and result["mixer_track"] == 0 and "preset" not in result
    assert "channels.setName" not in fl.actions() and "channels.routeToMixer" not in fl.actions()


def test_tool_keeps_a_loaded_instrument_when_a_later_step_fails(fl, load, monkeypatch):
    fl.loads_instrument()
    real_call = fl.call

    def call(action, **params):
        if action == "channels.setName":
            raise RuntimeError("Operation unsafe at current time")
        return real_call(action, **params)

    monkeypatch.setattr(fl, "call", call)
    result = load("Sytrus", name="Pad", mixer_track=4)
    assert result["ok"] is True and result["name"] == "Sytrus" and result["undo_steps"] == 2
    assert len(result["warnings"]) == 1 and "channels.setName failed" in result["warnings"][0]


def test_tool_warns_about_a_plugin_that_is_still_loading(fl, load, monkeypatch):
    monkeypatch.setattr(fl_handoff, "load_instrument", lambda path, client: {
        "ok": True, "index": 2, "name": "Generator", "channel_count": 3, "load_sec": 25.0,
        "still_loading": True, "open_dialogs": ["Authorize"]})
    result = load("Sytrus", name="Pad", mixer_track=4)
    assert any("still loading" in w for w in result["warnings"])
    assert any("Authorize" in w for w in result["warnings"])
    assert any("Skipped renaming" in w and "routing" in w for w in result["warnings"])
    assert result["undo_steps"] == 1
    assert "channels.setName" not in fl.actions()
    assert "channels.routeToMixer" not in fl.actions()
    assert "channels.select" not in fl.actions()


def test_tool_checks_ok_false_and_routes_to_master_when_preset_uses_insert(fl, load, monkeypatch):
    fl.loads_instrument()
    real_call = fl.call

    def call(action, **params):
        if action == "channels.all":
            return {"channels": [
                {"index": 0, "name": "Kick", "fx_track": 0},
                {"index": 1, "name": "Snare", "fx_track": 0},
                {"index": 2, "name": "Sytrus", "fx_track": 5},
            ]}
        if action == "channels.setName":
            return {"ok": False, "error": "rename refused"}
        return real_call(action, **params)

    monkeypatch.setattr(fl, "call", call)
    result = load("Sytrus", name="Pad", mixer_track=0)
    assert result["ok"] is True
    assert result["name"] == "Sytrus"  # rename failed cleanly
    assert result["mixer_track"] == 0  # routed from insert 5 back to Master (0)
    assert result["undo_steps"] == 2   # load + routeToMixer, not failed setName
    assert any("channels.setName failed: rename refused" in w for w in result["warnings"])
    assert ("channels.routeToMixer", {"index": 2, "mixer_track": 0}) in fl.calls


def test_tool_refuses_without_touching_fl(fl, load, monkeypatch):
    with pytest.raises(ValueError, match="out of range"):
        load("Sytrus", mixer_track=400)
    fl.recording = True
    refused = load("Sytrus")
    assert refused["ok"] is False and refused["error"] == "recording"
    assert fl.handed == []

    monkeypatch.setattr(fl_handoff, "is_supported", lambda: False)
    unsupported = load("Sytrus")
    assert unsupported["error"] == "unsupported_platform" and "flp_transaction" in unsupported["hint"]


def test_reopen_uses_the_running_fl_through_the_bridge(fl, monkeypatch, tmp_path):
    flp = tmp_path / "Beat.flp"
    flp.write_bytes(b"FLhd")
    monkeypatch.setattr(fl_windows.sys, "platform", "win32")
    monkeypatch.setattr(fl_render, "fl_instance_count", lambda: 1)
    monkeypatch.setattr(bridge_client, "get_client", lambda: fl)
    _opens_project(fl)
    result = fl_windows.reopen_project_in_fl(flp)
    assert result["ok"] is True and result["triggered"] is True and result["loaded"] is True
    assert fl.handed[0][0].name == "Beat.flp"
