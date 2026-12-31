"""Exercise the FL-side bridge handlers against the official API stubs.

When `fl-studio-api-stubs` is installed (it is part of the `dev` extra), the
bridge's FL-only imports resolve to the stub modules, so we can call its
handlers end-to-end offline. The stubs return default values, so this is a
*signature / arity* smoke test — it is exactly what catches mistakes like
`quickQuantize()` (missing required arg) or passing `useGlobalIndex` into a
`pickupMode` slot, which compile fine but fail at runtime in FL.

If the stubs are not installed, the whole module is skipped.
"""

from __future__ import annotations

import importlib.util
import pathlib
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

pytest.importorskip("channels", reason="fl-studio-api-stubs not installed")


def _load_bridge():
    p = pathlib.Path(__file__).resolve().parents[1] / "fl_bridge" / "device_FLStudioMCP.py"
    spec = importlib.util.spec_from_file_location("flmcp_device_bridge_handlers", p)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


bridge = _load_bridge()


@pytest.mark.parametrize(("target", "suffix", "index"), [
    ("loop", "Loop", -1), ("steps", "Steps", 2), ("sample", "Sample", 0),
])
def test_loop_starter_reroll_dispatch_and_version_gate(monkeypatch, target, suffix, index):
    channels = SimpleNamespace(channelCount=Mock(return_value=3))
    monkeypatch.setattr(bridge, "channels", channels)
    params = {"index": index, "target": target}
    action = "channels.rerollLoopStarter"
    result = bridge._execute(action, params)
    assert not result["ok"] and result["hint"] and suffix in result["hint"]
    reroll = Mock()
    setattr(channels, "rerollLoopStarter" + suffix, reroll)
    assert bridge._execute(action, params) == {"ok": True, **params}
    reroll.assert_called_once_with(index, True)
    with pytest.raises(ValueError, match="global channel"):
        bridge._execute(action, {**params, "index": 3})
    with pytest.raises(ValueError, match="target"):
        bridge._execute(action, {**params, "target": "other"})


def test_playlist_select_tool_ids_and_version_gate(monkeypatch):
    playlist = SimpleNamespace()
    monkeypatch.setattr(bridge, "playlist", playlist)
    action = "playlist.selectTool"
    result = bridge._execute(action, {"tool": "pencil"})
    assert not result["ok"] and "2025.2.4" in result["hint"]
    playlist.selectTool = Mock()
    for tool_id, name in enumerate(("pencil", "brush", "delete", "interpolate", "select",
                                    "zoom", "slice", "playback", "slip", "mute", "step")):
        assert bridge._execute(action, {"tool": name}) == {"ok": True, "tool": name, "tool_id": tool_id}
        playlist.selectTool.assert_called_with(tool_id)
    monkeypatch.setattr(bridge, "midi", SimpleNamespace(EETool_Pencil=50))
    assert bridge._execute(action, {"tool": "pencil"})["tool_id"] == 50
    with pytest.raises(ValueError, match="Unknown Playlist tool"):
        bridge._execute(action, {"tool": "select_notes"})


# (action, params) pairs covering every handler touched in the 0.2.0 fixes.
CASES = [
    ("meta.ping", {}),
    ("transport.status", {}),
    ("transport.setTempo", {"bpm": 128}),
    ("channels.setVolume", {"index": 0, "volume": 0.8}),
    ("channels.setPan", {"index": 0, "pan": 0.2}),
    ("channels.setPitch", {"index": 0, "semitones": 12}),
    ("channels.mute", {"index": 0, "muted": True}),
    ("channels.mute", {"index": 0}),                       # toggle path
    ("channels.solo", {"index": 0, "solo": True}),
    ("channels.solo", {"index": 0}),                       # toggle path
    ("channels.info", {"index": 0}),
    ("channels.all", {}),
    ("channels.getGridBit", {"index": 0, "position": 0}),
    ("channels.setGridBit", {"index": 0, "position": 0, "value": True}),
    ("channels.getStepSequence", {"index": 0}),
    ("channels.setStepSequence", {"index": 0, "steps": [1, 0, 1, 0]}),
    ("channels.clearStepSequence", {"index": 0}),
    ("channels.quickQuantize", {"index": 0}),
    ("mixer.arm", {"track": 1, "armed": True}),
    ("mixer.arm", {"track": 1}),                            # toggle path
    ("mixer.setVolume", {"track": 1, "volume": 0.8}),
    ("mixer.trackInfo", {"track": 1}),
    ("mixer.allTracks", {}),
    ("mixer.getEQ", {"track": 1}),
    ("mixer.setEQBand", {"track": 1, "band": 0, "gain": 0.5, "frequency": 0.3}),
    ("mixer.fxSlots", {"track": 1}),
    ("mixer.setSlotsEnabled", {"track": 1, "enabled": False}),
    ("mixer.peaks", {}),
    ("mixer.peaks", {"track": 0}),
    ("mixer.snapshot", {}),
    ("transport.recordingOptions", {}),
    ("transport.setRecordingOptions", {"metronome": True, "toggle_overdub": True}),
    ("playlist.muteTrack", {"track": 1, "muted": True}),
    ("playlist.soloTrack", {"track": 1, "solo": True}),
    ("playlist.trackInfo", {"track": 1}),
    ("playlist.allTracks", {}),
    ("playlist.refresh", {}),
    ("plugins.setParam", {"index": 0, "param": 0, "value": 0.5}),
    ("plugins.getParam", {"index": 0, "param": 0}),
    ("plugins.params", {"index": 0}),
    ("plugins.setPreset", {"index": 0, "preset": 1}),
    ("plugins.showEditor", {"index": 0, "show": True}),
    ("ui.focusedWindow", {}),
    ("project.metadata", {}),
    ("project.snapshot", {}),
    ("mixer.checkpointTrack", {"track": 1}),
    ("project.version", {}),
    ("automation.recordTempo", {"points": [{"time_bars": 0, "bpm": 120}]}),
    ("automation.recordChannelVolume", {"channel": 0, "points": [{"time_bars": 0, "value": 0.5}]}),
    ("automation.recordChannelPan", {"channel": 0, "points": [{"time_bars": 0, "value": 0.0}]}),
    ("automation.recordMixerVolume", {"track": 1, "points": [{"time_bars": 0, "value": 0.5}]}),
    ("automation.recordPluginParam", {"channel": 0, "param": 0, "points": [{"time_bars": 0, "value": 0.5}]}),
]


@pytest.mark.parametrize("action,params", CASES, ids=[c[0] for c in CASES])
def test_handler_runs_without_error(action, params):
    result = bridge._execute(action, params)
    assert isinstance(result, dict)


@pytest.mark.parametrize("open_it", [
    lambda: bridge.h_ui_open_piano_roll({"channel": 3}),
    lambda: bridge._prepare_piano_roll(3, None),
])
def test_an_open_piano_roll_is_moved_to_the_channel(monkeypatch, open_it):
    # Selecting the channel isn't enough: FL kept showing the old one, and its notes got the edit.
    # The event editor call closes a window that already shows the channel, so it is hidden first.
    calls = []
    monkeypatch.setattr(bridge.channels, "channelCount", lambda *a: 5)
    monkeypatch.setattr(bridge.channels, "getRecEventId", lambda ch, use_global: ch * 65536 if use_global else -1)
    monkeypatch.setattr(bridge.channels, "selectOneChannel", lambda *a: calls.append(("select", *a)))
    for name in ("hideWindow", "openEventEditor", "showWindow"):
        monkeypatch.setattr(bridge.ui, name, lambda *a, name=name: calls.append((name, *a)))
    open_it()
    window = bridge.midi.widPianoRoll
    assert calls == [
        ("hideWindow", window),
        ("select", 3, True),
        ("openEventEditor", 3 * 65536 + bridge.midi.REC_Chan_PianoRoll, bridge.midi.EE_PR),
        ("showWindow", window),
    ]


def test_channel_info_reports_normalized_volume_field():
    info = bridge._execute("channels.info", {"index": 0})
    # volume must be the normalized field (0..1), with dB reported separately.
    assert "volume" in info and "volume_db" in info
    assert "pitch_semitones" in info and "pitch_cents" in info


def test_set_preset_degrades_when_unavailable():
    # Stubs (and real FL) have no plugins.setPreset -> structured error, no crash.
    r = bridge._execute("plugins.setPreset", {"index": 0, "preset": 2})
    assert isinstance(r, dict)
    if not hasattr(bridge.plugins, "setPreset"):
        assert r.get("ok") is False


def test_automation_is_async_non_blocking():
    r = bridge._execute(
        "automation.recordTempo",
        {"points": [{"time_bars": 0, "bpm": 120}, {"time_bars": 4, "bpm": 130}]},
    )
    assert r.get("mode") == "async"
    assert r.get("scheduled") == 2
    # Draining the scheduler must not raise.
    bridge._process_automation()


class FakeTransport:
    """Record/play toggles that report their state, like FL's transport module."""

    def __init__(self):
        self.playing = 0
        self.recording = 0
        self.calls = []

    def isPlaying(self):
        return self.playing

    def isRecording(self):
        return self.recording

    def start(self):
        self.calls.append("start")
        self.playing ^= 1

    def stop(self):
        self.calls.append("stop")
        self.playing = 0

    def record(self):
        self.calls.append("record")
        self.recording ^= 1


@pytest.fixture
def fake_automation(monkeypatch, tmp_path):
    fake = FakeTransport()
    clock = {"t": 1000.0}
    applied = []
    prompt = {"open": False}
    monkeypatch.setattr(bridge, "LOG_FILE", tmp_path / "fLMCP_log.txt")
    monkeypatch.setattr(bridge, "transport", fake)
    monkeypatch.setattr(bridge.time, "monotonic", lambda: clock["t"])
    monkeypatch.setattr(bridge, "_rec_tempo", lambda bpm: applied.append(bpm))
    monkeypatch.setattr(bridge, "_song_transport", lambda: None)
    monkeypatch.setattr(bridge, "_record_prompt_open", lambda: prompt["open"])
    monkeypatch.setattr(bridge, "_seconds_per_bar", lambda: 2.0)
    bridge._auto_jobs.clear()
    bridge._set_auto_state(None)

    def tick(dt=0.0):
        clock["t"] += dt
        bridge._process_automation()

    yield fake, applied, prompt, tick
    bridge._auto_jobs.clear()
    bridge._set_auto_state(None)


def _record_tempo(points):
    r = bridge._execute("automation.recordTempo", {"points": points})
    bridge._process_automation()   # the command's own tick
    return r


def test_automation_starts_playback_after_arming_and_times_from_there(fake_automation):
    fake, applied, _, tick = fake_automation
    r = _record_tempo([{"time_bars": 0, "bpm": 100}, {"time_bars": 1, "bpm": 140}])
    assert r["mode"] == "async" and r["start_timeout_sec"] > 0
    # Armed, but starting in the same callback would cancel the arm in FL.
    assert fake.calls == ["record"] and applied == []
    tick(bridge.AUTO_ARM_SETTLE + 0.01)
    assert fake.calls == ["record", "start"]
    tick(0.02)                      # playback confirmed: time 0 starts here
    assert applied == [100]
    tick(1.0)
    assert applied == [100]
    tick(1.0)                       # 1 bar = 2 s
    assert applied == [100, 140]
    assert fake.calls == ["record", "start", "stop", "record"]
    assert (fake.playing, fake.recording) == (0, 0)
    assert bridge._auto_state is None


def test_automation_waits_for_record_prompt(fake_automation):
    fake, applied, prompt, tick = fake_automation
    _record_tempo([{"time_bars": 0, "bpm": 100}])
    prompt["open"] = True           # FL asks "What would you like to record?"
    tick(1.0)
    tick(1.0)
    assert fake.calls == ["record"]    # start() now would close the prompt and cancel
    prompt["open"] = False          # answered
    tick(0.02)
    tick(0.02)
    assert applied == [100]


def test_automation_aborts_when_prompt_is_cancelled(fake_automation):
    fake, applied, _, tick = fake_automation
    _record_tempo([{"time_bars": 0, "bpm": 100}])
    fake.recording = 0              # prompt closed with X: Record never armed
    tick(bridge.AUTO_ARM_SETTLE + 0.01)
    assert applied == [] and "start" not in fake.calls
    assert bridge._auto_state is None
    assert fake.calls == ["record"]    # never toggles Record back on


def test_automation_retries_unsafe_point(fake_automation, monkeypatch):
    fake, applied, _, tick = fake_automation
    busy = {"n": 2}

    def apply(bpm):
        if busy["n"]:
            busy["n"] -= 1
            raise RuntimeError("Operation unsafe at current time")
        applied.append(bpm)

    monkeypatch.setattr(bridge, "_rec_tempo", apply)
    _record_tempo([{"time_bars": 0, "bpm": 100}])
    tick(bridge.AUTO_ARM_SETTLE + 0.01)
    tick(0.02)
    tick(0.02)
    tick(0.02)
    assert applied == [100]


def test_automation_does_not_rearm_when_already_recording(fake_automation):
    fake, _, _, tick = fake_automation
    fake.recording = 1
    fake.playing = 1
    _record_tempo([{"time_bars": 0, "bpm": 100}])
    tick(bridge.AUTO_ARM_SETTLE + 0.01)
    tick(0.02)
    assert "record" not in fake.calls[:1] and "start" not in fake.calls


@pytest.mark.parametrize(("action", "general_name"), [("project.undo", "undoUp"), ("project.redo", "undoDown")])
def test_undo_leaves_a_focused_plugin_first(monkeypatch, action, general_name):
    """A focused plugin with its own undo (Sytrus) would take the command instead of FL."""
    focused = [True]
    calls = []
    plugin_wids = {getattr(bridge.midi, n) for n in ("widPlugin", "widPluginEffect", "widPluginGenerator")
                   if hasattr(bridge.midi, n)}
    monkeypatch.setattr(bridge.ui, "getFocused", lambda wid: int(focused[0] and wid in plugin_wids))
    monkeypatch.setattr(bridge.ui, "getFocusedPluginName", lambda: "Sytrus")
    monkeypatch.setattr(bridge.ui, "setFocused", lambda wid: (calls.append(("focus", wid)), focused.clear(),
                                                             focused.append(False)))
    monkeypatch.setattr(bridge.general, "getUndoHistoryCount", lambda: 4)
    monkeypatch.setattr(bridge.general, general_name, lambda: calls.append(general_name))
    r = bridge._execute(action, {})
    assert r["ok"] is True and r["refocused_from"] == "Sytrus" and r["history_before"]["count"] == 4
    assert calls == [("focus", bridge.midi.widPlaylist), general_name]
    calls.clear()
    assert "refocused_from" not in bridge._execute(action, {})
    assert calls == [general_name]


def test_transport_refocuses_song_when_plugin_has_focus(monkeypatch):
    focus = {"plugin": True}
    calls = []
    plugin_wids = {getattr(bridge.midi, n) for n in ("widPlugin", "widPluginEffect", "widPluginGenerator")
                   if hasattr(bridge.midi, n)}
    monkeypatch.setattr(bridge.ui, "getFocused", lambda wid: int(focus["plugin"] and wid in plugin_wids))
    monkeypatch.setattr(bridge.ui, "getFocusedPluginName", lambda: "Edison")

    def set_focused(wid):
        calls.append(("focus", wid))
        focus["plugin"] = False

    monkeypatch.setattr(bridge.ui, "setFocused", set_focused)
    monkeypatch.setattr(bridge.transport, "stop", lambda: calls.append("stop"))
    r = bridge._execute("transport.stop", {})
    assert r == {"stopped": True, "refocused_from": "Edison"}
    assert calls == [("focus", bridge.midi.widPlaylist), "stop"]
    # Nothing focused: no refocus, no extra key.
    calls.clear()
    assert bridge._execute("transport.stop", {}) == {"stopped": True}
    assert calls == ["stop"]


# ---- FL 2026 (API 39+) features: gated on hasattr, faked here ---------------

def _fake_patterns(monkeypatch, used, current=1, top=999):
    """Make `used` (1-based) the patterns with content; the stubs say all are default."""
    monkeypatch.setattr(bridge.patterns, "patternMax", lambda: top)
    monkeypatch.setattr(bridge.patterns, "patternCount", lambda: 0)  # FL's count is no index bound
    monkeypatch.setattr(bridge.patterns, "isPatternDefault", lambda i: i not in used)
    monkeypatch.setattr(bridge.patterns, "getPatternName", lambda i: "Pattern %d" % i)
    monkeypatch.setattr(bridge.patterns, "patternNumber", lambda: current)


def test_pattern_indices_use_pattern_max_not_count(monkeypatch):
    _fake_patterns(monkeypatch, used={1, 2, 5}, current=7, top=10)
    assert bridge._execute("patterns.count", {}) == {"count": 3, "last_index": 5}
    listed = [p["index"] for p in bridge._execute("patterns.list", {})["patterns"]]
    assert listed == [1, 2, 5, 7]
    named = []
    monkeypatch.setattr(bridge.patterns, "setPatternName", lambda i, n: named.append((i, n)))
    assert bridge._execute("patterns.create", {"name": "Drums"})["index"] == 6
    assert named == [(6, "Drums")]
    bridge._execute("patterns.rename", {"index": 9, "name": "x"})  # empty but valid
    with pytest.raises(ValueError):
        bridge._execute("patterns.select", {"index": 11})


def test_pattern_clone_reads_new_index_and_gates_destination(monkeypatch):
    _fake_patterns(monkeypatch, used={1, 2})
    state = {"current": 1}
    monkeypatch.setattr(bridge.patterns, "patternNumber", lambda: state["current"])
    calls = []

    def clone(*args):
        calls.append(args)
        state["current"] = args[1] if len(args) > 1 else 3

    monkeypatch.setattr(bridge.patterns, "clonePattern", clone)
    r = bridge._execute("patterns.clone", {"index": 1})
    assert calls == [(1,)] and r["new_index"] == 3
    monkeypatch.setattr(bridge.general, "getVersion", lambda: 40)
    assert bridge._execute("patterns.clone", {"index": 1, "dest_index": 8})["ok"] is False
    monkeypatch.setattr(bridge.general, "getVersion", lambda: 45)
    assert bridge._execute("patterns.clone", {"index": 1, "dest_index": 8})["new_index"] == 8
    assert calls[-1] == (1, 8)


def test_pattern_length_uses_steps_and_degrades(monkeypatch):
    _fake_patterns(monkeypatch, used={1})
    monkeypatch.delattr(bridge.patterns, "setPatternLength", raising=False)
    r = bridge._execute("patterns.setLength", {"index": 2, "bars": 2})
    assert r["ok"] is False and "2026" in r["hint"]

    calls = []
    monkeypatch.setattr(bridge.patterns, "setPatternLength",
                        lambda i, steps: calls.append((i, steps)), raising=False)
    monkeypatch.setattr(bridge.patterns, "getPatternLength", lambda i: 48, raising=False)
    monkeypatch.setattr(bridge.general, "getRecPPQ", lambda: 96)
    monkeypatch.setattr(bridge.general, "getRecPPB", lambda: 96 * 3, raising=False)  # 3/4
    r = bridge._execute("patterns.setLength", {"index": 2, "bars": 4})
    assert calls == [(2, 48)]
    assert r == {"ok": True, "index": 2, "requested_steps": 48, "length_steps": 48,
                 "length_beats": 12.0, "length_bars": 4.0, "steps_per_bar": 12}
    bridge._execute("patterns.setLength", {"index": 1, "beats": 7})
    assert calls[-1] == (1, 28)
    bridge._execute("patterns.setLength", {"index": 1, "steps": 5})
    assert calls[-1] == (1, 5)
    with pytest.raises(ValueError):
        bridge._execute("patterns.setLength", {"index": 1000, "bars": 1})


def test_pattern_clear_and_picker(monkeypatch):
    _fake_patterns(monkeypatch, used={1, 2})
    cleared, shown = [], []
    monkeypatch.setattr(bridge.patterns, "clearPattern", cleared.append, raising=False)
    monkeypatch.setattr(bridge.ui, "showPicker", lambda m, c: shown.append((m, c)), raising=False)
    assert bridge._execute("patterns.clear", {"index": 2})["ok"] is True
    assert cleared == [2]
    assert bridge._execute("ui.showPicker", {"mode": "project"})["shown"] == "project"
    assert shown == [(1, -1)]
    with pytest.raises(ValueError):
        bridge._execute("ui.showPicker", {"mode": "browser"})


def test_channel_rack_swing_clamps_and_degrades(monkeypatch):
    monkeypatch.delattr(bridge.channels, "getSwing", raising=False)
    monkeypatch.delattr(bridge.channels, "setSwing", raising=False)
    assert bridge._execute("channels.getSwing", {})["ok"] is False
    state = {"swing": 0.0}
    monkeypatch.setattr(bridge.channels, "getSwing", lambda: state["swing"], raising=False)
    monkeypatch.setattr(bridge.channels, "setSwing", lambda v: state.update(swing=v), raising=False)
    assert bridge._execute("channels.setSwing", {"amount": 1.7}) == {"ok": True, "swing": 1.0}
    assert bridge._execute("channels.getSwing", {}) == {"ok": True, "swing": 1.0}


def test_metadata_includes_project_info_when_available(monkeypatch):
    monkeypatch.setattr(bridge.general, "getProjectTitle", lambda: "Night Drive", raising=False)
    monkeypatch.setattr(bridge.mixer, "getTrackCount", lambda: 125, raising=False)
    assert bridge._execute("project.metadata", {})["title"] == "Night Drive"
    assert bridge._execute("mixer.count", {})["insert_count"] == 125


def _fl_2026_value_string(param, index, slot=-1, use_global=False):
    """FL 26.1.7's getParamValueString: at most 4 arguments, unlike the stubs."""
    return "%d/%d/%d/%s" % (param, index, slot, use_global)


def test_plugin_value_string_falls_back_to_four_arguments(monkeypatch):
    monkeypatch.setattr(bridge.plugins, "isValid", lambda *a: True)
    monkeypatch.setattr(bridge.plugins, "getParamCount", lambda *a: 2)
    monkeypatch.setattr(bridge.plugins, "getParamName", lambda i, *a: "p%d" % i)
    monkeypatch.setattr(bridge.plugins, "getParamValue", lambda *a: 0.5)
    monkeypatch.setattr(bridge.plugins, "getParamValueString", _fl_2026_value_string)
    r = bridge._execute("plugins.params", {"index": 4})
    assert [p["value_string"] for p in r["params"]] == ["0/4/-1/True", "1/4/-1/True"]
    r = bridge._execute("plugins.getParam", {"index": 0, "slot": 9, "location": "mixer", "param": 1})
    assert r["value_string"] == "1/0/9/False"


def test_plugin_params_reports_failing_parameter(monkeypatch):
    def broken(*_a):
        raise RuntimeError("boom")
    monkeypatch.setattr(bridge.plugins, "isValid", lambda *a: True)
    monkeypatch.setattr(bridge.plugins, "getParamCount", lambda *a: 1)
    monkeypatch.setattr(bridge.plugins, "getParamName", broken)
    r = bridge._execute("plugins.params", {"index": 4})
    assert r["params"] == [{"idx": 0, "error": "RuntimeError: boom"}]


def test_plugin_tools_explain_missing_plugin(monkeypatch):
    monkeypatch.setattr(bridge.plugins, "isValid", lambda *a: False)
    for action, params in [("plugins.name", {"index": 0}),
                           ("plugins.setParam", {"index": 0, "param": 0, "value": 0.5}),
                           ("plugins.params", {"index": 1, "slot": 3, "location": "mixer"})]:
        r = bridge._execute(action, params)
        assert r["ok"] is False and r["error"].startswith("no plugin at") and r["hint"]
    assert "mixer track 1 slot 3" in r["error"]


def test_list_markers_stops_at_first_empty_name(monkeypatch):
    names = ["Intro", "Drop", "Auto"]
    monkeypatch.setattr(bridge.arrangement, "getMarkerName",
                        lambda i: names[i] if i < len(names) else "")
    r = bridge._execute("playlist.listMarkers", {})
    assert r["ok"] is True
    assert r["markers"] == [{"index": i, "name": n} for i, n in enumerate(names)]


def test_mixer_handlers_reject_tracks_beyond_this_projects_inserts(monkeypatch):
    # An FL 2026 project with 16 inserts: trackCount() = Master + 16 + "Current".
    monkeypatch.setattr(bridge.mixer, "trackCount", lambda: 18)
    calls = []
    monkeypatch.setattr(bridge.channels, "setTargetFxTrack", lambda *a: calls.append(a))
    for action, params in [
        ("mixer.setVolume", {"track": 17, "volume": 0.5}),
        ("mixer.route", {"src_track": 1, "dst_track": 17}),
        ("channels.routeToMixer", {"index": 0, "mixer_track": 101}),
    ]:
        with pytest.raises(ValueError, match="1-16 are the inserts"):
            bridge._HANDLERS[action](params)
    assert calls == []  # FL would have clamped 101 to 16 silently
    bridge._HANDLERS["channels.routeToMixer"]({"index": 0, "mixer_track": 16})
    assert calls == [(0, 16, True)]


@pytest.mark.parametrize("old_arity", [False, True])
def test_channel_routing_uses_global_index_in_filtered_rack(monkeypatch, old_arity):
    group = [1, 3, 4]
    routes = {channel: 0 for channel in range(5)}
    calls = []

    def set_target(index, track, *args):
        if old_arity and args:
            raise TypeError("expected two arguments")
        calls.append((index, track, *args))
        global_index = index if args == (True,) else group[index]
        routes[global_index] = track

    monkeypatch.setattr(bridge.channels, "channelCount", lambda global_index=False: 5 if global_index else len(group))
    monkeypatch.setattr(bridge.channels, "getChannelIndex", group.__getitem__)
    monkeypatch.setattr(bridge.channels, "getTargetFxTrack", lambda idx, ug: routes[idx if ug else group[idx]])
    monkeypatch.setattr(bridge.channels, "setTargetFxTrack", set_target)
    result = bridge._execute("channels.routeToMixer", {"index": 1, "mixer_track": 2})
    assert result == {"index": 1, "mixer_track": 2}
    assert routes[3] == 0 and routes[1] == 2  # Relative channel 1 is global channel 3.
    assert calls == ([(0, 2)] if old_arity else [(1, 2, True)])
    if old_arity:
        with pytest.raises(ValueError, match="group containing the target"):
            bridge._execute("channels.routeToMixer", {"index": 2, "mixer_track": 3})


def test_named_color_reaches_fl_as_rrggbb(monkeypatch):
    calls = []
    monkeypatch.setattr(bridge.mixer, "setTrackColor", lambda *args: calls.append(args))
    bridge._execute("mixer.setColor", {"track": 1, "color": "CYAN"})
    assert calls == [(1, 0x00FFFF)]
    assert bridge._execute("mixer.colorValue", {"color": "cyan"}) == {"color": "#00FFFF"}


@pytest.mark.parametrize("action,module,setter,params", [
    ("channels.setColor", "channels", "setChannelColor", {"index": 0}),
    ("patterns.setColor", "patterns", "setPatternColor", {"index": 1}),
    ("mixer.setColor", "mixer", "setTrackColor", {"track": 1}),
    ("playlist.setTrackColor", "playlist", "setTrackColor", {"track": 1}),
])
def test_malformed_write_colors_never_call_fl_setter(monkeypatch, action, module, setter, params):
    calls = []
    monkeypatch.setattr(getattr(bridge, module), setter, lambda *args: calls.append(args))
    monkeypatch.setattr(bridge, "_check_pattern_index", lambda index: index)
    for color in ("unknown", "#-12345", "#0000X0", "rgb(0,0,256)", "rgb(1.1,2,3)",
                  [1, 2, 3, 4], -1, 0x1000000, True):
        with pytest.raises(ValueError, match="Invalid color"):
            bridge._execute(action, {**params, "color": color})
    assert calls == []


def test_mixer_layout_omits_current_and_flags_custom_eq(monkeypatch):
    monkeypatch.setattr(bridge.mixer, "trackCount", lambda: 4)
    monkeypatch.setattr(bridge.mixer, "getTrackName", lambda i: ["Master", "Insert 1", "Insert 2"][i])
    monkeypatch.setattr(bridge.mixer, "getTrackColor", lambda i: 0x636C71)
    monkeypatch.setattr(bridge.mixer, "getTrackVolume", lambda i, *args: 0.8 if not args else 0)
    monkeypatch.setattr(bridge.mixer, "getTrackPan", lambda i: 0)
    monkeypatch.setattr(bridge.mixer, "getTrackStereoSep", lambda i: 0)
    monkeypatch.setattr(bridge.mixer, "isTrackArmed", lambda i: False)
    monkeypatch.setattr(bridge.mixer, "isTrackSlotsEnabled", lambda i: True)
    monkeypatch.setattr(bridge, "_slot_names", lambda i: {})
    for fn in ("isTrackRevPolarity", "isTrackSwapChannels", "isTrackMuteLock"):
        monkeypatch.setattr(bridge.mixer, fn, lambda i: False, raising=False)
    monkeypatch.setattr(bridge.mixer, "getRouteSendActive", lambda src, dst: dst == 0)
    monkeypatch.setattr(bridge.mixer, "getRouteToLevel", lambda src, dst: 0.8)
    monkeypatch.setattr(bridge.mixer, "getEqBandCount", lambda: 3)
    monkeypatch.setattr(bridge.mixer, "getEqGain", lambda tr, b, mode=0: 0 if mode else .5)
    monkeypatch.setattr(bridge.mixer, "getEqBandwidth", lambda tr, b: .267)
    monkeypatch.setattr(bridge.mixer, "getEqFrequency",
                        lambda tr, b, mode=0: ((90, 1500, 8000)[b] + (tr == 2) * 90) if mode else .5)
    layout = bridge._execute("mixer.allTracks", {"include_empty": True, "layout": True})
    assert [t["index"] for t in layout["tracks"]] == [0, 1, 2]
    assert layout["tracks"][1]["master_send_level"] == .8
    assert layout["tracks"][1]["customized"] is False
    assert layout["tracks"][2]["customized"] is True
    assert layout["routing_known"] is True

    def unreadable_send(src, dst):
        if (src, dst) == (2, 1):
            raise RuntimeError("unreadable incoming send")
        return dst == 0

    monkeypatch.setattr(bridge.mixer, "getRouteSendActive", unreadable_send)
    layout = bridge._execute("mixer.allTracks", {"include_empty": True, "layout": True})
    assert layout["routing_known"] is False
    assert layout["tracks"][2]["sends"] is None
    assert layout["tracks"][1]["sends"] == [0] and not layout["tracks"][1]["customized"]
    from fl_studio_mcp.tools.mixer import _organize_plan

    channels = [{"index": 0, "name": "Kick", "fx_track": 0, "type": 0}]
    prep, connects, disconnects, assignments, buses, notes = _organize_plan(
        channels, layout, True, True, False, True)
    assert not (prep or connects or disconnects or assignments or buses)
    assert "cannot verify insert routing" in notes[0]


def test_snapshot_eq_summary_uses_real_units_and_tolerates_older_api(monkeypatch):
    monkeypatch.setattr(bridge.mixer, "trackCount", lambda: 4)
    monkeypatch.setattr(bridge.mixer, "getEqGain", lambda tr, b, mode: b + 0.5)
    monkeypatch.setattr(bridge.mixer, "getEqFrequency", lambda tr, b, mode: (90, 1500, 8000)[b])
    track = bridge._execute("mixer.snapshot", {})["tracks"][1]
    assert track["eq"] == [{"band": b, "gain_db": b + 0.5, "freq_hz": f}
                           for b, f in enumerate((90, 1500, 8000))]
    monkeypatch.delattr(bridge.mixer, "getEqFrequency")
    assert "eq" not in bridge._execute("mixer.snapshot", {})["tracks"][1]


def test_readback_verifies_fruity_limiter_compressor_ratio(monkeypatch):
    monkeypatch.setattr(bridge.plugins, "isValid", lambda *a: True)
    value = [0.5]
    monkeypatch.setattr(bridge.plugins, "setParamValue", lambda v, *a: value.__setitem__(0, v))
    monkeypatch.setattr(bridge.plugins, "getParamValue", lambda *a: value[0])

    def display(*args):
        return "1:2.0" if value[0] == 0 else f"{value[0] * 4:.1f}:1"

    monkeypatch.setattr(bridge, "_param_value_string", display)
    loc = {"index": 1, "slot": 0, "location": "mixer", "param": 9, "target": "2.5 ratio"}
    assert bridge._execute("plugins.setParamValue", loc)["verified"]
    assert bridge._execute("plugins.getParam", loc)["verified"]
    assert bridge._param_amount("1:2.0", "ratio") == .5


def test_channel_unsolo_unmutes_every_channel(monkeypatch):
    # FL 26.1.7's soloChannel() can solo but not unsolo; the bridge unmutes all.
    muted = {0: 0, 1: 1, 2: 1}
    monkeypatch.setattr(bridge.channels, "channelCount", lambda *a: 3)
    monkeypatch.setattr(bridge.channels, "isChannelMuted", lambda i, *a: muted[i])
    monkeypatch.setattr(bridge.channels, "isChannelSolo",
                        lambda i, *a: int(not muted[i] and all(muted[j] for j in muted if j != i)))
    monkeypatch.setattr(bridge.channels, "soloChannel", lambda *a: None)  # no-op, as in FL

    def mute(i, value=-1, use_global=False):
        assert use_global is True
        muted[i] = (1 - muted[i]) if value == -1 else value

    monkeypatch.setattr(bridge.channels, "muteChannel", mute)
    assert bridge._HANDLERS["channels.solo"]({"index": 0, "solo": False}) == {"index": 0, "is_solo": False}
    assert muted == {0: 0, 1: 0, 2: 0}


def test_mixer_set_slot_sets_mix_and_switch(monkeypatch):
    monkeypatch.setattr(bridge.plugins, "isValid", lambda *a: True)
    monkeypatch.setattr(bridge.mixer, "getTrackPluginId", lambda tr, slot: 1000 * tr + slot * 100)
    events = []
    monkeypatch.setattr(bridge.general, "processRECEvent", lambda *a: events.append(a))
    monkeypatch.delattr(bridge.mixer, "setPluginMixLevel", raising=False)
    monkeypatch.setattr(bridge.midi, "REC_Plug_Mute", 0x70001F00, raising=False)  # as in FL's midi.py
    monkeypatch.setattr(bridge.midi, "REC_Plug_MixLevel", 0x70001F01, raising=False)
    r = bridge._execute("mixer.setSlot", {"track": 2, "slot": 3, "enabled": False, "mix": 1.5})
    assert r["slot"] == 3
    mute_event = 2300 + 0x70001F00
    mix_event = 2300 + 0x70001F01
    assert [(e[0], e[1]) for e in events] == [(mute_event, 0), (mix_event, bridge.midi.FromMIDI_Max)]


def test_mixer_set_slot_rejects_empty_slots(monkeypatch):
    monkeypatch.setattr(bridge.plugins, "isValid", lambda *a: False)
    with pytest.raises(ValueError, match="is empty"):
        bridge._HANDLERS["mixer.setSlot"]({"track": 1, "slot": 0, "mix": 0.5})
    with pytest.raises(ValueError, match="slot must be 0-9"):
        bridge._HANDLERS["mixer.setSlot"]({"track": 1, "slot": 10})


def test_mixer_load_effect_uses_the_audio_editor_launcher(monkeypatch, tmp_path):
    monkeypatch.setattr(bridge.midi, "__file__", str(tmp_path / "stubs" / "midi.py"), raising=False)
    fl_dir = tmp_path / "FL Studio 2026"
    preset = tmp_path / "Plugin database" / "Effects" / "Fruity Limiter.fst"
    names = {}
    monkeypatch.setattr(bridge.plugins, "isValid", lambda tr, s, *a: s in names)
    monkeypatch.setattr(bridge.plugins, "getPluginName", lambda tr, s, *a: names[s])
    launched = []

    def launch(reuse, filename, index, rel, guid):
        launched.append((index, rel))
        names[len(names)] = "Fruity Limiter"
        return 1

    monkeypatch.setattr(bridge.ui, "launchAudioEditor", launch)
    r = bridge._execute("mixer.loadEffect", {"track": 1, "preset": str(preset), "fl_dir": str(fl_dir)})
    assert r["ok"] is True and r["loaded"] == [{"slot": 0, "name": "Fruity Limiter"}]
    import os
    assert launched == [(1, os.path.relpath(str(preset), str(fl_dir / "Data" / "System")))]
    with pytest.raises(ValueError, match="absolute path"):
        bridge._HANDLERS["mixer.loadEffect"]({"track": 1, "preset": "Fruity Limiter"})


def test_mixer_load_effect_reports_a_preset_fl_ignored(monkeypatch, tmp_path):
    monkeypatch.setattr(bridge.plugins, "isValid", lambda *a: False)
    monkeypatch.setattr(bridge.ui, "launchAudioEditor", lambda *a: 0)
    r = bridge._execute("mixer.loadEffect", {"track": 1, "preset": str(tmp_path / "x.fst"),
                                             "fl_dir": str(tmp_path)})
    assert r["ok"] is False


def test_fl_data_system_dir_from_midi_module_path(monkeypatch):
    monkeypatch.setattr(bridge.midi, "__file__",
                        r"C:\Program Files\Image-Line\FL Studio 2026\Shared\Python\Lib\midi.py", raising=False)
    got = bridge._fl_data_system_dir({}).replace("\\", "/")
    assert got.endswith("FL Studio 2026/Data/System")


def test_set_recording_options_only_toggles_what_differs(monkeypatch):
    state = {"isMetronomeEnabled": True, "isLoopRecEnabled": False}
    for name in ("isMetronomeEnabled", "isLoopRecEnabled"):
        monkeypatch.setattr(bridge.ui, name, lambda n=name: state[n])
    toggled = []
    monkeypatch.setattr(bridge.transport, "globalTransport", lambda cmd, value, *a: toggled.append(cmd))
    r = bridge._execute("transport.setRecordingOptions", {"metronome": True, "loop_record": True})
    assert r["changed"] == ["loop_record"]
    assert r["options"]["loop_record"] is True and r["options"]["metronome"] is True
    assert toggled == [bridge.midi.FPT_LoopRecord]


def test_mixer_load_effect_reports_another_drive(monkeypatch, tmp_path):
    monkeypatch.setattr(bridge.plugins, "isValid", lambda *a: False)
    monkeypatch.setattr(bridge.os.path, "relpath", lambda *a: (_ for _ in ()).throw(ValueError("drives")))
    launched = []
    monkeypatch.setattr(bridge.ui, "launchAudioEditor", lambda *a: launched.append(a))
    preset = str(tmp_path / "Fruity Limiter.fst")
    r = bridge._execute("mixer.loadEffect", {"track": 1, "preset": preset, "fl_dir": str(tmp_path)})
    assert r["ok"] is False and r["other_drive"] is True and launched == []


def test_fl_data_system_dir_prefers_the_running_fl(monkeypatch):
    monkeypatch.setattr(bridge.midi, "__file__",
                        r"D:\FL Studio 2026\Shared\Python\Lib\midi.py", raising=False)
    got = bridge._fl_data_system_dir({"fl_dir": r"C:\Program Files\Image-Line\FL Studio 2024"})
    assert got.replace("\\", "/").endswith("FL Studio 2026/Data/System")


def test_parse_amount_handles_units_and_infinity():
    parse = bridge._parse_amount
    assert parse("-6.0 dB") == (-6.0, "db")
    assert parse("2.5 kHz") == (2500.0, "hz")
    assert parse("440Hz") == (440.0, "hz")
    assert parse("120 ms")[1] == "s" and abs(parse("120 ms")[0] - 0.12) < 1e-9
    assert parse("30%") == (30.0, "%")
    assert parse("-inf dB") == (float("-inf"), "db")
    assert parse("Off") is None
    # MR1-M4: A:B ratios parse cleanly as (a / b, "ratio"), rejecting zero denominator.
    assert parse("1:4") == (0.25, "ratio")
    assert parse("4:1") == (4.0, "ratio")
    assert parse(" 1 : 4.0 ") == (0.25, "ratio")
    assert parse("2.5 : 1") == (2.5, "ratio")
    assert parse("1:0") is None
    assert parse("4:0.0") is None


def test_set_param_value_parses_ab_ratio_accurately_on_fruity_limiter(monkeypatch):
    # Simulates Fruity Limiter Comp Ratio: 0.0 -> "1:10.0", 0.5 -> "1:1.0", 1.0 -> "20.0:1".
    def display(v):
        if v < 0.5:
            denom = 10.0 - 18.0 * v  # 0.0 -> 10.0, 0.5 -> 1.0
            return f"1:{denom:.1f}"
        num = 1.0 + 38.0 * (v - 0.5)  # 0.5 -> 1.0, 1.0 -> 20.0
        return f"{num:.1f}:1"

    state = _fake_param(monkeypatch, display)
    monkeypatch.setattr(bridge.plugins, "getParamName", lambda *a: "Comp ratio")

    # Expansion target "1:4" must land on "1:4.0" (NOT "1:10.0"!).
    r_exp = bridge._execute("plugins.setParamValue", {
        "index": 1, "slot": 0, "location": "mixer", "param": 9, "target": "1:4",
    })
    assert r_exp["verified"] is True
    assert r_exp["clamped"] is False
    assert r_exp["value_string"] == "1:4.0"
    assert abs(state["v"] - (1.0 / 3.0)) < 0.01
    assert bridge._execute("plugins.getParam", {
        "index": 1, "slot": 0, "location": "mixer", "param": 9, "target": "1:4",
    })["verified"] is True

    # Compression target "4:1" must land on "4.0:1".
    r_comp = bridge._execute("plugins.setParamValue", {
        "index": 1, "slot": 0, "location": "mixer", "param": 9, "target": "4:1",
    })
    assert r_comp["verified"] is True
    assert r_comp["clamped"] is False
    assert r_comp["value_string"] == "4.0:1"
    assert bridge._execute("plugins.getParam", {
        "index": 1, "slot": 0, "location": "mixer", "param": 9, "target": "4:1",
    })["verified"] is True

    # Zero-denominator ratio "1:0" raises ValueError cleanly.
    with pytest.raises(ValueError, match="target must be a number"):
        bridge._HANDLERS["plugins.setParamValue"]({
            "index": 1, "slot": 0, "location": "mixer", "param": 9, "target": "1:0",
        })


def _fake_param(monkeypatch, display):
    state = {"v": 0.5}
    monkeypatch.setattr(bridge.plugins, "isValid", lambda *a: True)
    monkeypatch.setattr(bridge.plugins, "getParamValue", lambda *a: state["v"])
    monkeypatch.setattr(bridge.plugins, "setParamValue", lambda v, *a: state.update(v=v))
    monkeypatch.setattr(bridge, "_param_value_string", lambda *a: display(state["v"]))
    return state


def test_set_param_value_finds_the_display_value(monkeypatch):
    # A descending, non-linear dB curve with -inf at the bottom.
    def display(v):
        return "-inf dB" if v >= 0.999 else "%.2f dB" % (12 - 60 * v ** 2)
    state = _fake_param(monkeypatch, display)
    r = bridge._HANDLERS["plugins.setParamValue"]({"index": 0, "param": 3, "target": "-6 dB"})
    assert r["verified"] is True and r["clamped"] is False
    assert abs((12 - 60 * state["v"] ** 2) + 6) < 0.05
    r = bridge._HANDLERS["plugins.setParamValue"]({"index": 0, "param": 3, "target": "+20 dB"})
    assert r["clamped"] is True and state["v"] == 0.0


def test_set_param_value_restores_non_numeric_parameters(monkeypatch):
    state = _fake_param(monkeypatch, lambda v: "Sine" if v < 0.5 else "Saw")
    r = bridge._HANDLERS["plugins.setParamValue"]({"index": 0, "param": 1, "target": "50%"})
    assert r["ok"] is False and state["v"] == 0.5
    with pytest.raises(ValueError, match="target must be a number"):
        bridge._HANDLERS["plugins.setParamValue"]({"index": 0, "param": 1, "target": "loud"})


def test_set_param_value_rejects_other_units(monkeypatch):
    state = _fake_param(monkeypatch, lambda v: "%.0f Hz" % (20 + 19980 * v))
    r = bridge._HANDLERS["plugins.setParamValue"]({"index": 0, "param": 1, "target": "-3 dB"})
    assert r["ok"] is False and state["v"] == 0.5
    r = bridge._HANDLERS["plugins.setParamValue"]({"index": 0, "param": 1, "target": "1.2 kHz"})
    assert r["verified"] is True


@pytest.mark.parametrize(("name", "target", "display", "position"), [
    ("Attack (ms)", "12 ms", lambda v: f"{v * 24:g}", .5),
    ("Frequency (kHz)", "1500 Hz", lambda v: f"{v * 6:g}", .25),
    ("Ratio", "3 ratio", lambda v: f"{1 + v * 8:g}", .25),
])
def test_bare_display_uses_parameter_name_unit(monkeypatch, name, target, display, position):
    state = _fake_param(monkeypatch, display)
    monkeypatch.setattr(bridge.plugins, "getParamName", lambda *a: name)
    loc = {"index": 0, "param": 1, "target": target}
    assert bridge._execute("plugins.setParamValue", loc)["verified"]
    assert state["v"] == pytest.approx(position, abs=1e-5)
    assert bridge._execute("plugins.getParam", loc)["verified"]


@pytest.mark.parametrize(("name", "target"), [("Time", "12 ms"), ("Frequency", "12 Hz")])
def test_calibrated_write_declines_ambiguous_bare_display_before_probing(monkeypatch, name, target):
    _fake_param(monkeypatch, lambda v: f"{v * 24:g}")
    monkeypatch.setattr(bridge.plugins, "getParamName", lambda *a: name)
    calls = []
    monkeypatch.setattr(bridge.plugins, "setParamValue", lambda *a: calls.append(a))
    loc = {"index": 0, "param": 1, "target": target}
    result = bridge._execute("plugins.setParamValue", loc)
    assert not result["ok"] and "no compatible unit" in result["error"]
    assert not bridge._execute("plugins.getParam", loc)["verified"] and calls == []


def test_fader_law_matches_fl():
    # Measured on FL 26.1.7: position -> dB shown by FL.
    for v, db in [(0.05, -35.827), (0.25, -19.050), (0.5, -9.179), (0.8, 0.0), (1.0, 5.590)]:
        assert abs(bridge._fader_db(v) - db) < 0.002
        assert abs(bridge._fader_position(db) - v) < 1e-4


def test_mixer_set_volume_db_uses_the_fader_law(monkeypatch):
    set_to = []
    monkeypatch.setattr(bridge.mixer, "setTrackVolume", lambda tr, v, *a: set_to.append(v))
    r = bridge._HANDLERS["mixer.setVolumeDb"]({"track": 1, "db": -6})
    assert abs(r["expected_db"] + 6) < 0.01 and r["clamped"] is False
    r = bridge._HANDLERS["mixer.setVolumeDb"]({"track": 1, "db": 12})
    assert r["volume"] == 1.0 and r["clamped"] is True
    r = bridge._HANDLERS["mixer.setVolumeDb"]({"track": 1, "db": float("-inf")})
    assert r["volume"] == 0.0 and r["expected_db"] is None
    assert set_to[-1] == 0.0


def test_playlist_selection_units_and_version_gate(monkeypatch):
    from types import SimpleNamespace
    bounds = [-1, -1]
    def choose(start, end, select_notes, loop, scroll):
        assert (select_notes, loop, scroll) == (False, True, False)
        bounds[:] = [start, end]
    a = SimpleNamespace(selectionStart=lambda: bounds[0], selectionEnd=lambda: bounds[1],
                        selectionIsActive=lambda: bounds[0] >= 0, selectionSet=choose,
                        selectionClear=lambda: bounds.__setitem__(slice(None), [-1, -1]))
    monkeypatch.setattr(bridge, "arrangement", a)
    monkeypatch.setattr(bridge.general, "getRecPPB", lambda: 384)
    assert bridge._execute("arrangement.setSelection", {"start_bar": 1.5, "end_bar": 3})["active"]
    assert bounds == [192, 768]
    with pytest.raises(ValueError):
        bridge._execute("arrangement.setSelection", {"start_bar": 3, "end_bar": 2})
    assert not bridge._execute("arrangement.clearSelection", {})["active"]
    del a.selectionSet, a.selectionClear, a.selectionIsActive
    assert not bridge._execute("arrangement.selectionStatus", {})["can_set"]
    assert not bridge._execute("arrangement.setSelection", {})["ok"]
    assert not bridge._execute("arrangement.clearSelection", {})["ok"]


def test_project_snapshot_reports_active_default_named_inserts(monkeypatch):
    def track(i):
        return {"index": i, "name": f"Insert {i}", "volume": .8, "volume_db": 0,
                "pan": 0, "stereo_separation": 0, "is_muted": False, "is_solo": False,
                "is_armed": False, "peak": 0, "slots": [], "sends": [0]}
    tracks = [track(i) for i in range(5)]
    tracks[1]["sends"] = [2]
    tracks[4].update(volume=0, volume_db=float("-inf"))
    monkeypatch.setattr(bridge, "h_mixer_snapshot", lambda _: {"tracks": tracks, "channels": [{"fx_track": 1}]})
    snapshot = bridge._execute("project.snapshot", {})
    assert [t["index"] for t in snapshot["mixer_tracks"]] == [0, 1, 2, 4]
    assert snapshot["mixer_tracks"][-1]["volume_db"] is None
    assert {"transport", "patterns", "metadata", "channels"} <= snapshot.keys()


@pytest.mark.parametrize("action,module,attribute", [
    ("channels.getStepParams", bridge.channels, "getCurrentStepParam"),
    ("channels.setStepParam", bridge.channels, "setStepParameterByIndex"),
    ("channels.fillEachNSteps", bridge.channels, "fillEachNSteps"),
    ("patterns.move", bridge.patterns, "movePattern"),
    ("patterns.duplicateData", bridge.patterns, "duplicatePatternData"),
    ("plugins.fpcPads", bridge.plugins, "getPadInfo"),
    ("mixer.getEQ", bridge.mixer, "getEqFrequency"),
    ("mixer.setEQBand", bridge.mixer, "setEqBandwidth"),
])
def test_wave2_api_gates(monkeypatch, action, module, attribute):
    monkeypatch.delattr(module, attribute, raising=False)
    monkeypatch.setattr(bridge.channels, "channelCount", lambda _: 2)
    r = bridge._execute(action, {"index": 1, "track": 0, "band": 0, "bandwidth": .5})
    assert r["ok"] is False and r["hint"]


def test_step_graph_and_fill_use_global_channel_and_selected_pattern(monkeypatch):
    ch, pat = bridge.channels, bridge.patterns
    monkeypatch.setattr(ch, "channelCount", lambda use_global: 4 if use_global else 0)
    monkeypatch.setattr(pat, "getPatternLength", lambda p: 16 if p == 2 else 0)
    monkeypatch.setattr(pat, "patternNumber", lambda: 2)
    monkeypatch.setattr(bridge.general, "getRecPPQ", lambda: 96)
    saved = {}
    for number, attr in enumerate(bridge._STEP_PARAMS.values()):
        monkeypatch.setattr(bridge.midi, attr, number, raising=False)
    def put(index, pattern, step, param, value, use_global):
        assert (index, pattern, step, use_global) == (3, 2, 6, True)
        saved[param] = value
    monkeypatch.setattr(ch, "setStepParameterByIndex", put, raising=False)
    monkeypatch.setattr(ch, "getCurrentStepParam", lambda i, s, p, g: saved.get(p, 0),
                        raising=False)
    for key, value in (("repeat", 14), ("velocity", 75), ("shift", 24)):
        bridge._execute("channels.setStepParam", {"index": 3, "step": 6, "param": key, "value": value})
        assert bridge._execute("channels.getStepParams", {"index": 3, "step": 6})["params"][key] == value
    for params in ({"step": 16}, {"index": 4}, {"param": "repeat", "value": 15},
                   {"param": "shift", "value": 25}, {"param": "unknown"}):
        with pytest.raises(ValueError):
            bridge._execute("channels.setStepParam", {"index": 3, "step": 6, "param": "pan",
                                                      "value": 50, **params})
    calls = []
    monkeypatch.setattr(ch, "fillEachNSteps", lambda i, n, *, useGlobalIndex: calls.append((i, n, useGlobalIndex)),
                        raising=False)
    monkeypatch.setattr(ch, "getGridBit", lambda i, step, g: step % 4 == 0)
    assert bridge._execute("channels.fillEachNSteps", {"index": 3, "interval": 4})["steps"] == [1, 0, 0, 0] * 4
    assert calls == [(3, 4, True)]


def test_pattern_move_and_double(monkeypatch):
    calls = []
    monkeypatch.setattr(bridge.patterns, "movePattern", calls.append, raising=False)
    monkeypatch.setattr(bridge.patterns, "patternNumber", lambda: 3)
    monkeypatch.setattr(bridge.patterns, "getPatternName", lambda n: "Verse")
    monkeypatch.setattr(bridge.patterns, "duplicatePatternData", calls.append, raising=False)
    monkeypatch.setattr(bridge.patterns, "getPatternLength", lambda n: 32)
    assert bridge._execute("patterns.move", {"direction": -1}) == {"index": 3, "name": "Verse"}
    assert bridge._execute("patterns.duplicateData", {"index": 3})["length_steps"] == 32
    assert calls == [-1, 3]
    with pytest.raises(ValueError):
        bridge._execute("patterns.move", {"direction": 0})


def test_fpc_pads_and_non_fpc(monkeypatch):
    monkeypatch.setattr(bridge.channels, "channelCount", lambda _: 3)
    for i, name in enumerate(("Count", "Semitone", "Color", "Empty", "Muted")):
        monkeypatch.setattr(bridge.midi, "PAD_" + name, i, raising=False)
    monkeypatch.setattr(bridge.plugins, "isValid", lambda i, slot, g: i != 0)
    def read(index, slot, option, pad, use_global):
        assert index != 0 and slot == -1 and use_global
        if index == 1:
            raise RuntimeError("Plugin not valid")
        return (2, 36 + pad, 0x102030, pad, 0)[option]
    monkeypatch.setattr(bridge.plugins, "getPadInfo", read, raising=False)
    for index in (0, 1):
        assert bridge._execute("plugins.fpcPads", {"index": index})["ok"] is False
    r = bridge._execute("plugins.fpcPads", {"index": 2})
    assert r["count"] == 2 and r["pads"][1] == {
        "pad": 1, "semitone": 37, "color": "#102030", "empty": True, "muted": False}


def test_eq_real_units_readback_and_normalized_compatibility(monkeypatch):
    m = bridge.mixer
    state = {"gain": .5, "frequency": .5, "bandwidth": .5}
    for suffix, key in (("Gain", "gain"), ("Frequency", "frequency"), ("Bandwidth", "bandwidth")):
        monkeypatch.setattr(m, "setEq" + suffix, lambda t, b, v, key=key: state.update({key: v}),
                            raising=False)
    monkeypatch.setattr(m, "getEqBandCount", lambda: 3)
    monkeypatch.setattr(m, "getEqGain", lambda t, b, mode=0: state["gain"] * 36 - 18 if mode else state["gain"])
    monkeypatch.setattr(m, "getEqFrequency", lambda t, b, mode=0: 10 * 1600 ** state["frequency"]
                        if mode else state["frequency"])
    monkeypatch.setattr(m, "getEqBandwidth", lambda t, b: state["bandwidth"])
    def set_band(**changes):
        return bridge._execute("mixer.setEQBand", {"track": 0, "band": 2, **changes})["bands"][2]
    r = set_band(gain_db=-3, freq_hz=880, bandwidth=.62)
    assert r["gain_db"] == pytest.approx(-3)
    assert r["freq_hz"] == pytest.approx(880, abs=.1) and r["bandwidth"] == .62
    assert set_band(gain=-.2, frequency=.3)["gain"] == -.2
    before = dict(state)
    with pytest.raises(ValueError):
        set_band(gain_db=3, frequency=.5, freq_hz=123)
    with pytest.raises(ValueError):
        set_band(freq_hz=0)
    with pytest.raises(ValueError):
        set_band(gain_db=float("nan"))
    assert state == before
    # Older FL without mode-1 Hz readback restores the original frequency cleanly.
    monkeypatch.setattr(m, "getEqFrequency", lambda t, b: state["frequency"])
    r = bridge._execute("mixer.setEQBand", {"track": 0, "band": 2, "freq_hz": 440})
    assert r["ok"] is False and state == before


@pytest.mark.parametrize(("version", "api"), [
    ("Producer Edition v26.2.0 [build 5858]", 45),
    ("Producer Edition v26.2.3 [build 5893]", 46),
    (None, 46),
])
@pytest.mark.parametrize(("hz", "refresh"), [(50, 2), (880, 3), (620, 4)])
def test_eq_frequency_with_partial_readback(monkeypatch, version, api, hz, refresh):
    """A MIDI callback can straddle a refresh of the audio engine."""
    m = bridge.mixer
    written = []
    monkeypatch.setattr(bridge.ui, "getVersion", lambda: version)
    monkeypatch.setattr(bridge.general, "getVersion", lambda: api)
    monkeypatch.setattr(m, "getEqBandCount", lambda: 3)
    monkeypatch.setattr(m, "setEqFrequency", lambda t, b, x: written.append(x), raising=False)

    def read(t, b, mode=0):
        x = written[refresh - 1] if len(written) >= refresh else written[1] if len(written) >= 2 else .2
        return 10 + 159.9 * (101 ** x - 1) if mode else x

    monkeypatch.setattr(m, "getEqFrequency", read)
    bridge._execute("mixer.setEQBand", {"track": 1, "band": 0, "freq_hz": hz})
    assert 10 + 159.9 * (101 ** written[-1] - 1) == pytest.approx(hz)
    assert len(written) == 1


@pytest.mark.parametrize("case", ["reader", "setter", "initial", "probe", "lagged", "invalid", "partial"])
def test_eq_rejection(monkeypatch, case):
    m = bridge.mixer
    written = []
    legacy = case in ("initial", "probe")
    monkeypatch.setattr(bridge.general, "getVersion", lambda: 45)
    monkeypatch.setattr(bridge.ui, "getVersion", lambda: "26.1.7" if legacy else "26.2.3")
    monkeypatch.setattr(m, "getEqBandCount", lambda: 3)

    def read(t, b, mode=0):
        if case == "initial":
            raise RuntimeError("unreadable frequency")
        if mode and case in ("probe", "lagged"):
            raise TypeError("no Hz")
        return 1000. if mode else .4

    def write(t, b, v):
        written.append(v)
        if case == "partial":
            raise RuntimeError("partial")

    monkeypatch.setattr(m, "getEqFrequency", read)
    monkeypatch.setattr(m, "setEqFrequency", write, raising=False)
    if case == "reader":
        monkeypatch.delattr(m, "getEqGain")
    if case == "setter":
        monkeypatch.delattr(m, "setEqFrequency")
    p = dict(track=1, band=0, freq_hz=880, report_rejection=True)
    if case == "invalid":
        p["freq_hz"] = -1
        with pytest.raises(ValueError):
            bridge._execute("mixer.setEQBand", dict(p, report_rejection=False))
    if case == "partial":
        with pytest.raises(RuntimeError, match="partial"):
            bridge._execute("mixer.setEQBand", p)
        assert len(written) == 1
        return
    result = bridge._execute("mixer.setEQBand", p)
    assert result["ok"] is False and result.get("error")
    if case == "probe":
        assert not result.get("not_run") and written == [0., 1., .4]
    else:
        assert not written and result.get("not_run") is True


def test_set_eq_band_handles_fl262_lagged_readback(monkeypatch):
    """FL Studio 26.2 [build 5858] lags mixer.getEq* getters until the callback ends."""
    m = bridge.mixer
    committed = {"gain": 0.5, "frequency": 0.0881500244140625, "bandwidth": 0.26702880859375}
    pending = dict(committed)

    def freq_law(x):
        return 10.0 + 159.9 * (101.0 ** x - 1.0)

    monkeypatch.setattr(m, "getEqBandCount", lambda: 3)
    # Getters return `committed` (stale during the callback), setters stage into `pending`.
    monkeypatch.setattr(m, "setEqGain", lambda t, b, v: pending.__setitem__("gain", v), raising=False)
    monkeypatch.setattr(m, "setEqFrequency", lambda t, b, v: pending.__setitem__("frequency", v), raising=False)
    monkeypatch.setattr(m, "setEqBandwidth", lambda t, b, v: pending.__setitem__("bandwidth", v), raising=False)
    monkeypatch.setattr(m, "getEqGain", lambda t, b, mode=0: committed["gain"] * 36 - 18 if mode else committed["gain"])
    monkeypatch.setattr(m, "getEqFrequency", lambda t, b, mode=0: freq_law(committed["frequency"]) if mode else committed["frequency"])
    monkeypatch.setattr(m, "getEqBandwidth", lambda t, b: committed["bandwidth"])

    bridge._execute("mixer.setEQBand", {"track": 1, "band": 0, "gain_db": -2.5, "freq_hz": 880.0, "bandwidth": 0.62})
    # Callback finished -> FL commits the staged EQ values for the next callback.
    committed.update(pending)
    after = bridge._execute("mixer.getEQ", {"track": 1})["bands"][0]
    assert after["gain_db"] == pytest.approx(-2.5, abs=1e-4)
    assert after["freq_hz"] == pytest.approx(880.0, abs=0.05)
    assert after["bandwidth"] == pytest.approx(0.62, abs=1e-4)

    # Edge clamps (below 10 Hz / above 16000 Hz) stay cleanly within [0.0, 1.0].
    assert bridge._eq_freq_position(10.0) == pytest.approx(0.0, abs=1e-9)
    assert bridge._eq_freq_position(16000.0) == pytest.approx(1.0, abs=1e-9)
    assert bridge._eq_freq_position(5.0) == 0.0
    assert bridge._eq_freq_position(24000.0) == 1.0


def test_time_signature_uses_native_setters(monkeypatch):
    calls = []
    for key in ("setNumerator", "setDenominator"):
        monkeypatch.setattr(bridge.general, key, calls.append, raising=False)
    bridge._execute("transport.setTimeSignature", {"numerator": 7, "denominator": 8})
    assert calls == [7, 8]
    with pytest.raises(ValueError):
        bridge._execute("transport.setTimeSignature", {"denominator": 3})


def test_slot_count_falls_back_to_legacy_ten_without_api(monkeypatch, tmp_path):
    monkeypatch.delattr(bridge.mixer, "getSlotCount", raising=False)
    loaded = {i: f"FX {i}" for i in range(10)}
    loaded[10] = "Hidden Slot 10"
    monkeypatch.setattr(bridge.plugins, "isValid", lambda tr, s, *a: s in loaded)
    monkeypatch.setattr(bridge.plugins, "getPluginName", lambda tr, s, *a: loaded[s])
    monkeypatch.setattr(bridge.plugins, "getParamCount", lambda tr, s, *a: 4)
    monkeypatch.setattr(bridge.mixer, "getTrackPluginId", lambda tr, s: 100 * tr + s)
    monkeypatch.setattr(bridge.mixer, "isTrackSlotsEnabled", lambda tr: True)

    rack = bridge._execute("mixer.fxSlots", {"track": 1})
    assert rack["slot_count"] == len(rack["slots"]) == 10
    assert bridge._execute("mixer.slotCount", {"track": 1})["count"] == 10
    assert len(bridge._execute("mixer.trackInfo", {"track": 1})["fx_slots"]) == 10
    assert len(bridge._execute("plugins.listMixerTrack", {"track": 1})["slots"]) == 10

    assert bridge._execute("mixer.setSlot", {"track": 1, "slot": 9})["slot"] == 9
    with pytest.raises(ValueError, match="slot must be 0-9"):
        bridge._HANDLERS["mixer.setSlot"]({"track": 1, "slot": 10})
    with pytest.raises(ValueError, match="slot must be 0-9"):
        bridge._execute("plugins.getParam", {"location": "mixer", "index": 1, "slot": 10, "param": 0})
    with pytest.raises(ValueError, match="slot must be 0-9"):
        bridge._HANDLERS["mixer.setSlot"]({"track": 1, "slot": -1})

    launched = []
    monkeypatch.setattr(bridge.ui, "launchAudioEditor", lambda *a: launched.append(a))
    preset = str(tmp_path / "Limiter.fst")
    with pytest.raises(ValueError, match="all 10 FX slots of mixer track 1 are full"):
        bridge._HANDLERS["mixer.loadEffect"]({"track": 1, "preset": preset, "fl_dir": str(tmp_path)})
    assert launched == []


@pytest.mark.parametrize("slot", [14, 24])
def test_25_slot_rack_controls_and_plugin_parameters(monkeypatch, slot):
    monkeypatch.setattr(bridge.mixer, "getSlotCount", lambda tr: 25, raising=False)
    monkeypatch.setattr(bridge.mixer, "getTrackPluginId", lambda tr, s: 100 * tr + s)
    monkeypatch.setattr(bridge.midi, "REC_Plug_Mute", 1000, raising=False)
    event, set_mix, set_param = Mock(), Mock(), Mock()
    monkeypatch.setattr(bridge.general, "processRECEvent", event)
    monkeypatch.setattr(bridge.mixer, "setPluginMixLevel", set_mix, raising=False)
    monkeypatch.setattr(bridge.plugins, "isValid", lambda tr, s, ug: tr == 1 and s == slot and not ug)
    monkeypatch.setattr(bridge.plugins, "getPluginName", lambda tr, s, *a: f"FX {s}")
    monkeypatch.setattr(bridge.plugins, "setParamValue", set_param)
    get_param = Mock(return_value=0.75)
    monkeypatch.setattr(bridge.plugins, "getParamValue", get_param)
    monkeypatch.setattr(bridge.plugins, "getParamValueString", lambda *a: "75%")

    rack = bridge._execute("mixer.fxSlots", {"track": 1})
    assert rack["slot_count"] == len(rack["slots"]) == 25
    assert bridge._execute("mixer.slotCount", {"track": 1})["count"] == 25
    assert rack["slots"][slot]["name"] == f"FX {slot}"
    target = {"track": 1, "slot": slot}
    assert bridge._execute("mixer.setSlot", {**target, "enabled": False})["enabled"] is False
    assert event.call_args.args[:2] == (1100 + slot, 0)
    assert bridge._execute("mixer.setSlotMix", {**target, "mix": 0.4})["mix"] == 0.4
    set_mix.assert_called_once_with(1, slot, 0.4)
    loc = {"index": 1, "location": "mixer", "slot": slot, "param": 3}
    bridge._execute("plugins.setParam", {**loc, "value": 0.75})
    set_param.assert_called_once_with(0.75, 3, 1, slot, 0, False)
    assert bridge._execute("plugins.getParam", loc)["value"] == 0.75
    get_param.assert_called_once_with(3, 1, slot, False)
    with pytest.raises(ValueError, match="slot must be 0-24"):
        bridge._execute("mixer.setSlotMix", {"track": 1, "slot": 25, "mix": 1})


def test_slot_count_handles_zero_slots_and_invalid_values(monkeypatch, tmp_path):
    # Invalid return values or exceptions fall back to 10.
    for bad in (-1, True, False, None, "12"):
        monkeypatch.setattr(bridge.mixer, "getSlotCount", lambda tr, v=bad: v, raising=False)
        assert bridge._slot_count(1) == 10
    monkeypatch.setattr(
        bridge.mixer, "getSlotCount",
        lambda tr: (_ for _ in ()).throw(RuntimeError("api err")),
        raising=False,
    )
    assert bridge._slot_count(1) == 10
    # Wrong-arity TypeError also falls back safely to 10 rather than crashing.
    monkeypatch.setattr(bridge.mixer, "getSlotCount", lambda: 14, raising=False)
    assert bridge._slot_count(1) == 10

    # Track reporting zero allocated slots.
    monkeypatch.setattr(bridge.mixer, "getSlotCount", lambda tr: 0, raising=False)
    monkeypatch.setattr(bridge.mixer, "isTrackSlotsEnabled", lambda tr: True)
    assert bridge._execute("mixer.fxSlots", {"track": 1})["slots"] == []
    with pytest.raises(ValueError, match="no FX slots"):
        bridge._HANDLERS["mixer.setSlot"]({"track": 1, "slot": 0})
    with pytest.raises(ValueError, match="no FX slots"):
        bridge._HANDLERS["mixer.loadEffect"](
            {"track": 1, "preset": str(tmp_path / "x.fst"), "fl_dir": str(tmp_path)}
        )


def test_extended_fx_rack_per_track_capacity_and_slot_ten(monkeypatch):
    capacities = {0: 10, 1: 10, 2: 13}
    racks = {
        1: {0: "Fruity Balance"},
        2: {10: "Fruity Parametric EQ 2"},
    }
    monkeypatch.setattr(bridge.mixer, "trackCount", lambda: 5)
    monkeypatch.setattr(bridge.mixer, "getSlotCount", lambda tr: capacities.get(tr, 10), raising=False)
    monkeypatch.setattr(bridge.mixer, "getTrackName", lambda tr: "Master" if tr == 0 else f"Insert {tr}")
    monkeypatch.setattr(bridge.mixer, "getTrackColor", lambda tr: 0x636C71)
    monkeypatch.setattr(bridge.mixer, "getTrackVolume", lambda tr, *a: 0.8)
    monkeypatch.setattr(bridge.mixer, "getTrackPan", lambda tr: 0.0)
    monkeypatch.setattr(bridge.mixer, "getTrackStereoSep", lambda tr: 0.0)
    monkeypatch.setattr(bridge.mixer, "isTrackArmed", lambda tr: 0)
    monkeypatch.setattr(bridge.mixer, "isTrackSlotsEnabled", lambda tr: True)
    monkeypatch.setattr(bridge.mixer, "getTrackPluginId", lambda tr, s: 1000 * tr + s * 10)
    monkeypatch.setattr(bridge.mixer, "getPluginMixLevel", lambda tr, s: 0.75, raising=False)
    monkeypatch.setattr(bridge.mixer, "setPluginMixLevel", lambda tr, s, v: None, raising=False)
    monkeypatch.setattr(bridge.midi, "REC_Plug_Mute", 0x70001F00, raising=False)
    monkeypatch.setattr(bridge.device, "getLinkedValue", lambda ev: 1.0)
    monkeypatch.setattr(bridge.plugins, "isValid", lambda tr, s, *a: s in racks.get(tr, {}))
    monkeypatch.setattr(bridge.plugins, "getPluginName", lambda tr, s, *a: racks[tr][s])
    monkeypatch.setattr(bridge.plugins, "getParamCount", lambda tr, s, *a: 42 if s == 10 else 2)

    # Track 1 stays at 10 slots; track 2 exposes 13 slots with effect at index 10 and empty 11..12.
    t1_fx = bridge._execute("mixer.fxSlots", {"track": 1})["slots"]
    t2_fx = bridge._execute("mixer.fxSlots", {"track": 2})["slots"]
    assert [s["slot"] for s in t1_fx] == list(range(10))
    assert [s["slot"] for s in t2_fx] == list(range(13))
    assert t2_fx[10]["valid"] is True and t2_fx[10]["name"] == "Fruity Parametric EQ 2"
    assert t2_fx[10]["enabled"] is True and t2_fx[10]["mix"] == 0.75
    assert t2_fx[11]["valid"] is False and t2_fx[11]["name"] is None
    assert t2_fx[12]["valid"] is False and t2_fx[12]["name"] is None

    t1_info = bridge._execute("mixer.trackInfo", {"track": 1})["fx_slots"]
    t2_info = bridge._execute("mixer.trackInfo", {"track": 2})["fx_slots"]
    assert len(t1_info) == 10 and len(t2_info) == 13
    assert t2_info[10]["valid"] is True and t2_info[10]["name"] == "Fruity Parametric EQ 2"
    assert t2_info[11]["valid"] is False

    t1_plugs = bridge._execute("plugins.listMixerTrack", {"track": 1})["slots"]
    t2_plugs = bridge._execute("plugins.listMixerTrack", {"track": 2})["slots"]
    assert len(t1_plugs) == 10 and len(t2_plugs) == 13
    assert t2_plugs[10] == {"slot": 10, "valid": True, "name": "Fruity Parametric EQ 2", "param_count": 42}
    assert t2_plugs[12] == {"slot": 12, "valid": False, "name": None, "param_count": 0}

    # Layout, snapshot, and checkpoint pick up slot 10 via the same capacity source.
    layout_tracks = {
        t["index"]: t
        for t in bridge._execute("mixer.allTracks", {"include_empty": True, "layout": True})["tracks"]
    }
    assert layout_tracks[2]["slots"] == [{"slot": 10, "name": "Fruity Parametric EQ 2", "enabled": True}]
    assert layout_tracks[2]["customized"] is True
    snap = {t["index"]: t for t in bridge._execute("mixer.snapshot", {})["tracks"]}
    assert snap[2]["slots"] == [{"slot": 10, "name": "Fruity Parametric EQ 2", "enabled": True}]
    ckpt = bridge._execute("mixer.checkpointTrack", {"track": 2})
    assert ckpt["slots"] == {"10": {"name": "Fruity Parametric EQ 2", "enabled": True, "mix": 0.75}}

    # setSlot accepts slot 10 on track 2, rejects empty higher slots and exact boundary indices.
    events = []
    monkeypatch.setattr(bridge.general, "processRECEvent", lambda *a: events.append(a))
    res = bridge._execute("mixer.setSlot", {"track": 2, "slot": 10, "enabled": False, "mix": 0.4})
    assert res == {"track": 2, "slot": 10, "name": "Fruity Parametric EQ 2",
                   "enabled": False, "mix": 0.4}
    assert events and events[0][0] == 2100 + 0x70001F00 and events[0][1] == 0

    with pytest.raises(ValueError, match="FX slot 11 of mixer track 2 is empty"):
        bridge._HANDLERS["mixer.setSlot"]({"track": 2, "slot": 11, "enabled": True})
    with pytest.raises(ValueError, match="FX slot 12 of mixer track 2 is empty"):
        bridge._HANDLERS["mixer.setSlot"]({"track": 2, "slot": 12, "enabled": True})
    with pytest.raises(ValueError, match="slot must be 0-12"):
        bridge._HANDLERS["mixer.setSlot"]({"track": 2, "slot": 13, "enabled": True})
    with pytest.raises(ValueError, match="slot must be 0-9"):
        bridge._HANDLERS["mixer.setSlot"]({"track": 1, "slot": 10, "enabled": True})
    with pytest.raises(ValueError, match="slot must be an integer"):
        bridge._HANDLERS["mixer.setSlot"]({"track": 2, "slot": True, "enabled": True})


def test_mixer_load_effect_uses_higher_free_slot_and_rejects_full_extended_rack(monkeypatch, tmp_path):
    monkeypatch.setattr(bridge.midi, "__file__", str(tmp_path / "stubs" / "midi.py"), raising=False)
    fl_dir = tmp_path / "FL Studio 2026"
    preset = str(tmp_path / "Plugin database" / "Effects" / "Fruity Limiter.fst")
    capacity = {1: 10, 2: 12}
    racks = {
        1: {i: f"FX {i}" for i in range(10)},
        2: {i: f"FX {i}" for i in range(10)},
    }
    monkeypatch.setattr(bridge.mixer, "getSlotCount", lambda tr: capacity[tr], raising=False)
    monkeypatch.setattr(bridge.plugins, "isValid", lambda tr, s, *a: s in racks[tr])
    monkeypatch.setattr(bridge.plugins, "getPluginName", lambda tr, s, *a: racks[tr][s])

    launched = []

    def launch(reuse, filename, tr, rel, guid):
        launched.append(tr)
        free = next(s for s in range(capacity[tr]) if s not in racks[tr])
        racks[tr][free] = "Fruity Limiter"
        return 1

    monkeypatch.setattr(bridge.ui, "launchAudioEditor", launch)

    # Track 1 (10/10 full) is rejected without calling launchAudioEditor.
    with pytest.raises(ValueError, match="all 10 FX slots of mixer track 1 are full"):
        bridge._HANDLERS["mixer.loadEffect"]({"track": 1, "preset": preset, "fl_dir": str(fl_dir)})
    assert launched == []

    # Track 2 (first 10 occupied, capacity 12) loads into slot 10, then slot 11.
    r10 = bridge._execute("mixer.loadEffect", {"track": 2, "preset": preset, "fl_dir": str(fl_dir)})
    assert r10["ok"] is True and r10["loaded"] == [{"slot": 10, "name": "Fruity Limiter"}]
    r11 = bridge._execute("mixer.loadEffect", {"track": 2, "preset": preset, "fl_dir": str(fl_dir)})
    assert r11["ok"] is True and r11["loaded"] == [{"slot": 11, "name": "Fruity Limiter"}]
    assert launched == [2, 2]

    # Now all 12 slots on track 2 are full.
    with pytest.raises(ValueError, match="all 12 FX slots of mixer track 2 are full"):
        bridge._HANDLERS["mixer.loadEffect"]({"track": 2, "preset": preset, "fl_dir": str(fl_dir)})
    assert launched == [2, 2]

    # If FL dynamically grows capacity while loading, the post-load diff sees the new slot.
    capacity[3] = 11
    racks[3] = {i: f"FX {i}" for i in range(10)}

    def launch_and_grow(reuse, filename, tr, rel, guid):
        capacity[tr] = 12
        racks[tr][11] = "Fruity Reeverb 2"
        return 1

    monkeypatch.setattr(bridge.ui, "launchAudioEditor", launch_and_grow)
    rg = bridge._execute("mixer.loadEffect", {"track": 3, "preset": preset, "fl_dir": str(fl_dir)})
    assert rg["ok"] is True and rg["loaded"] == [{"slot": 11, "name": "Fruity Reeverb 2"}]


def test_fx_intent_resolve_target_end_to_end_with_bridge_slot_capacity(monkeypatch):
    from fl_studio_mcp import fx_intents

    capacities = {1: 10, 2: 12}
    racks = {2: {10: "Fruity Parametric EQ 2"}}
    eq_params = ("Band 1 type", "Band 1 freq", "Band 1 order")
    monkeypatch.setattr(bridge.mixer, "trackCount", lambda: 4)
    monkeypatch.setattr(bridge.mixer, "getSlotCount", lambda tr: capacities[tr], raising=False)
    monkeypatch.setattr(bridge.mixer, "isTrackSlotsEnabled", lambda tr: True)
    monkeypatch.setattr(bridge.mixer, "getTrackPluginId", lambda tr, s: 100 * tr + s)
    monkeypatch.setattr(bridge.mixer, "getPluginMixLevel", lambda tr, s: 1.0, raising=False)
    monkeypatch.setattr(bridge.midi, "REC_Plug_Mute", 0x70001F00, raising=False)
    monkeypatch.setattr(bridge.device, "getLinkedValue", lambda ev: 1.0)
    monkeypatch.setattr(bridge.plugins, "isValid", lambda tr, s, *a: s in racks.get(tr, {}))
    monkeypatch.setattr(bridge.plugins, "getPluginName", lambda tr, s, *a: racks[tr][s])
    monkeypatch.setattr(bridge.plugins, "getParamCount", lambda tr, s, *a: len(eq_params))
    monkeypatch.setattr(bridge.plugins, "getParamName", lambda i, tr, s, *a: eq_params[i])
    monkeypatch.setattr(bridge.plugins, "getParamValue", lambda i, tr, s, *a: 0.5)

    class BridgeClient:
        def call(self, action, **params):
            return bridge._execute(action, params)

    values, _, _ = fx_intents.settings("high_pass", 1.0, None, None)
    with pytest.raises(ValueError, match="slot must be 0–9"):
        fx_intents.resolve_target(BridgeClient(), 1, "high_pass", values, slot=10, auto_load=False)
    plan = fx_intents.resolve_target(BridgeClient(), 2, "high_pass", values, slot=10, auto_load=False)
    assert plan["target"] == "plugin" and plan["slot"] == 10 and plan["plugin"] == "Fruity Parametric EQ 2"
    with pytest.raises(ValueError, match="slot must be 0–11"):
        fx_intents.resolve_target(BridgeClient(), 2, "high_pass", values, slot=12, auto_load=False)


@pytest.mark.parametrize("initial,replacement", [(23, 23), (512, 512), (23, 2049), (23, 16385)])
def test_warm_map_bounds_actual_fl_reads(tmp_path, monkeypatch, initial, replacement):
    """Replace the plugin immediately before reading rows, even after a count probe."""
    from fl_studio_mcp import sound_design

    monkeypatch.setenv("FLMCP_PLUGIN_MAP_CACHE", str(tmp_path / "cache.json"))
    monkeypatch.setattr(bridge, "_plugin_target", lambda p: ((0, -1, True), None))
    count = initial
    reads = []
    warm = False

    def label(i, *args):
        reads[-1][0] += 1
        return "Cutoff" if i == 0 else f"Macro {i}"

    def value(i, *args):
        reads[-1][1] += 1
        return .25 if not warm else .75

    monkeypatch.setattr(bridge.plugins, "getPluginName", lambda *args: "Synth")
    monkeypatch.setattr(bridge.plugins, "getParamCount", lambda *args: count)
    monkeypatch.setattr(bridge.plugins, "getParamName", label)
    monkeypatch.setattr(bridge.plugins, "getParamValue", value)
    monkeypatch.setattr(bridge, "_param_value_string", lambda *args: "")

    class Client:
        def call(self, action, **params):
            return self.call_batch([(action, params)])[0]["result"]

        def call_batch(self, actions):
            nonlocal count
            reads.append([0, 0])
            if warm and any(a in ("plugins.params", "plugins.findParam", "plugins.getParam") for a, _ in actions):
                count = replacement
            return [{"ok": True, "result": bridge._HANDLERS[a](p)} for a, p in actions]

    client = Client()
    first = sound_design.map_plugin_controls(client, index=0)
    assert first["controls"]["filter_cutoff"]["value"] == .25
    warm = True
    reads.clear()
    if replacement > 16384:
        with pytest.raises(ValueError, match="16385"):
            sound_design.map_plugin_controls(client, index=0)
        assert reads == [[128, 128]]
    else:
        result = sound_design.map_plugin_controls(client, index=0)
        assert result["controls"]["filter_cutoff"]["value"] == .75
        assert result["from_cache"] == (initial == replacement)
        assert reads == [[min(128, replacement - i)] * 2 for i in range(0, replacement, 128)]


@pytest.mark.parametrize("failure", ["count", "valid", "name", "blank", "id", "mix", "enabled", "rack"])
def test_unreadable_slot_never_becomes_an_empty_checkpoint(tmp_path, monkeypatch, failure):
    _check_slot_recovery(tmp_path, monkeypatch, failure)


@pytest.mark.parametrize("source", ["enabled", "mix", "legacy_mix"])
@pytest.mark.parametrize("value", [-1., 1.1])
def test_invalid_fx_read_cannot_become_a_restore_target(tmp_path, monkeypatch, source, value):
    _check_slot_recovery(tmp_path, monkeypatch, source, value)


def _check_slot_recovery(tmp_path, monkeypatch, failure, bad_value=None):
    from fl_studio_mcp import mix_session

    def getter(field, result):
        def read(*args):
            if field == failure:
                if bad_value is not None:
                    return bad_value
                raise RuntimeError(f"failed {field}")
            if field == "name" and failure == "blank":
                return " "
            return result
        return read

    monkeypatch.setenv("FLMCP_CHECKPOINT_DIR", str(tmp_path))
    monkeypatch.setattr(bridge, "_log", lambda *args: None)
    monkeypatch.setattr(bridge.mixer, "getSlotCount", getter("count", 1), raising=False)
    monkeypatch.setattr(bridge.mixer, "isTrackSlotsEnabled", getter("rack", True), raising=False)
    monkeypatch.setattr(bridge.mixer, "getTrackPluginId", getter("id", 100))
    if failure == "legacy_mix":
        monkeypatch.delattr(bridge.mixer, "getPluginMixLevel", raising=False)
    else:
        monkeypatch.setattr(bridge.mixer, "getPluginMixLevel", getter("mix", .7), raising=False)
    monkeypatch.setattr(bridge.midi, "REC_Plug_Mute", 0x70001F00, raising=False)
    monkeypatch.setattr(bridge.midi, "REC_Plug_MixLevel", 0x70001F01, raising=False)
    def linked(event):
        return getter("enabled", 1.)() if event == 100 + 0x70001F00 else getter("legacy_mix", .7)()
    monkeypatch.setattr(bridge.device, "getLinkedValue", linked)
    monkeypatch.setattr(bridge.plugins, "isValid", getter("valid", True))
    monkeypatch.setattr(bridge.plugins, "getPluginName", getter("name", "EQ"))

    class Client:
        def call(self, action):
            assert action == "project.metadata"
            return {"mixer_tracks": 3}

        def call_batch(self, actions):
            assert all(a == "mixer.checkpointTrack" for a, _ in actions)
            return [bridge._action_response({"action": a, "params": p}) for a, p in actions]

    monkeypatch.setattr(mix_session, "get_client", Client)
    with pytest.raises(ValueError, match="checkpointTrack"):
        mix_session.save("Original", track_indices=[1], include_plugin_params=False)
    assert not (tmp_path / "Original.json").exists()
    failure = None
    mix_session.save("Original", track_indices=[1], include_plugin_params=False)
    slot = mix_session._load("Original")["tracks"]["1"]["slots"]["0"]
    assert slot["name"] == "EQ" and slot["enabled"] is True and slot["mix"] == .7
    assert mix_session.restore("Original")["changes"] == []


@pytest.mark.parametrize("mismatch", ["name", "count", "label", "slot"])
def test_last_moment_replacement_rejected_inside_callback(monkeypatch, mismatch):
    writes = []
    monkeypatch.setattr(bridge, "_plugin_target", lambda p: ((1, 0, False), None))
    monkeypatch.setattr(bridge.plugins, "isValid", lambda *args: True)
    monkeypatch.setattr(bridge.plugins, "getPluginName", lambda *args: "Synth")
    monkeypatch.setattr(bridge.plugins, "getParamCount", lambda *args: 33)
    monkeypatch.setattr(bridge.plugins, "getParamName", lambda *args: "Master Vol")
    monkeypatch.setattr(bridge.plugins, "setParamValue", lambda *args: writes.append(args))
    monkeypatch.setattr(bridge.midi, "REC_Plug_Mute", 0x70001F00, raising=False)
    monkeypatch.setattr(bridge.general, "processRECEvent", lambda *args: writes.append(args))
    params = dict(index=1, slot=0, param=32, value=.95, expected_name="Synth",
                  expected_count=33, expected_label="Master Vol")
    if mismatch == "slot":
        action, params = "mixer.setSlot", dict(track=1, slot=0, expected_name="EQ", enabled=False)
    else:
        action = "plugins.setParam"
        params["expected_" + mismatch] = {"name": "Other", "count": 34, "label": ""}[mismatch]
    with pytest.raises(ValueError, match="changed"):
        bridge._execute(action, params)
    assert writes == []


@pytest.mark.parametrize("operation", ["restore", "morph", "take", "console"])
@pytest.mark.parametrize("failure", ["swap", "one_failed", "second_batch"])
def test_guarded_patch_receipt_counts_only_accepted_writes(tmp_path, monkeypatch, operation, failure):
    _exercise_patch_receipt(tmp_path, monkeypatch, operation, failure)


@pytest.mark.parametrize("operation", ["restore", "morph", "take", "console"])
@pytest.mark.parametrize("failure", ["display", "display_and_setter"])
def test_post_set_display_failure(tmp_path, monkeypatch, operation, failure):
    _exercise_patch_receipt(tmp_path, monkeypatch, operation, failure)


@pytest.mark.parametrize("operation", ["restore", "morph", "take", "console"])
def test_restore_after_display_failure(tmp_path, monkeypatch, operation):
    _exercise_patch_receipt(tmp_path, monkeypatch, operation, "display_recovery")


@pytest.mark.parametrize("fault", ["display", "label", "value", "target"])
def test_optional_display_does_not_weaken_required_reads(monkeypatch, fault):
    def broken(*args):
        raise RuntimeError("unavailable")

    monkeypatch.setattr(bridge, "_plugin_target", lambda p: ((3, -1, True), None))
    monkeypatch.setattr(bridge.plugins, "getParamCount", lambda *_: 1)
    monkeypatch.setattr(bridge.plugins, "getParamName", broken if fault == "label" else lambda *_: "Gain")
    monkeypatch.setattr(bridge.plugins, "getParamValue", broken if fault == "value" else lambda *_: .8)
    monkeypatch.setattr(bridge.plugins, "getParamValueString", broken)
    if fault == "target":
        with pytest.raises(RuntimeError, match="unavailable"):
            bridge._execute("plugins.getParam", {"param": 0, "target": "1 dB"})
        return
    row, = bridge._execute("plugins.params", {})["params"]
    if fault != "display":
        assert row == {"idx": 0, "error": "RuntimeError: unavailable"}
        return
    assert row["name"] == "Gain" and row["idx"] == 0
    for read in (row, bridge._execute("plugins.getParam", {"param": 0})):
        assert read["value"] == .8 and read["value_string"] is None
        assert "unavailable" in read["warning"]


@pytest.mark.parametrize("fault", ["none", "save", "rollback_label", "rollback_write"])
def test_variation_display_recovery(tmp_path, monkeypatch, fault):
    from fl_studio_mcp import sound_design, variations

    values = [.2, .2]
    writes = []
    interrupted = False

    def label(i, *_):
        if interrupted and fault == "rollback_label":
            raise RuntimeError("lost label")
        return ("Filter 1 Cutoff", "Filter 1 Resonance")[i]

    def display(i, *_):
        if values[i] != .2:
            raise RuntimeError("no text for this value")
        return "20%"

    def write(value, i, *_):
        if interrupted and fault == "rollback_write":
            raise RuntimeError("rollback refused")
        values[i] = value
        writes.append((i, value))

    def save(client, name, **kwargs):
        nonlocal interrupted
        if fault != "none" and name.endswith("_v2"):
            interrupted = True
            raise RuntimeError("disk full")
        return snapshot(client, name, **kwargs)

    class Host:
        def call(self, action, **params):
            return {"ok": True} if action == "project.saveUndo" else bridge._execute(action, params)

        def call_batch(self, actions):
            return [bridge._action_response(dict(action=a, params=p), include_traceback=False) for a, p in actions]

    monkeypatch.setenv("FLMCP_PLUGIN_MAP_CACHE", str(tmp_path / "cache.json"))
    monkeypatch.setenv("FLMCP_PATCH_STORE_DIR", str(tmp_path / "patches"))
    monkeypatch.setattr(bridge, "_log", lambda *_: None)
    monkeypatch.setattr(bridge, "_plugin_target", lambda p: ((0, -1, True), None))
    monkeypatch.setattr(bridge.plugins, "getPluginName", lambda *_: "Synth")
    monkeypatch.setattr(bridge.plugins, "getParamCount", lambda *_: len(values))
    monkeypatch.setattr(bridge.plugins, "getParamName", label)
    monkeypatch.setattr(bridge.plugins, "getParamValue", lambda i, *_: values[i])
    monkeypatch.setattr(bridge.plugins, "getParamValueString", display)
    monkeypatch.setattr(bridge.plugins, "setParamValue", write)
    snapshot = sound_design.save_patch_snapshot
    monkeypatch.setattr(sound_design, "save_patch_snapshot", save)
    args = dict(call_bridge=Host(), index=0, count=2, store=variations.TakesStore())
    if fault == "none":
        result = variations.generate_plugin_variations(**args)
        assert result["ok"] and any("no text" in w for w in result["warnings"])
        last = sound_design.load_patch_snapshot(result["takes"][-1]["snapshot_name"])
        assert last["params"] == {str(i): round(v, 5) for i, v in enumerate(values)}
        assert values != [.2, .2]
    elif fault == "save":
        with pytest.raises(RuntimeError, match="disk full"):
            variations.generate_plugin_variations(**args)
        assert interrupted and any(v != .2 for _, v in writes) and values == [.2, .2]
    else:
        detail = "lost label" if fault == "rollback_label" else "rollback refused"
        with pytest.raises(RuntimeError, match=f"disk full.*_base.*{detail}"):
            variations.generate_plugin_variations(**args)
        assert interrupted and values != [.2, .2] and len(writes) == 4


@pytest.mark.parametrize("operation,value,display", [
    ("shape", float("nan"), False), ("shape", None, False), ("shape", True, True),
    ("shape", -1, True), ("shape", 1.01, False), ("shape", .72, False),
    ("shape", .72, True), ("preview", None, False), ("preview", -1, True),
    ("snapshot", -1, False), ("snapshot", -1, True), ("snapshot", 1.01, True),
    ("unnamed", -1, True), ("unnamed", .72, False),
    ("snapshot", 0, False), ("snapshot", 1, True),
])
def test_unreadable_normalized_control(tmp_path, monkeypatch, operation, value, display):
    from anyio import run
    from mcp.client import Client
    from fl_studio_mcp.server import build_app
    from fl_studio_mcp.tools import plugins

    undo, writes = [], []

    class Host:
        def call(self, action, **params):
            if action == "project.saveUndo":
                undo.append(params)
                return {"ok": True}
            return bridge._execute(action, params)

        def call_batch(self, actions):
            return [{"ok": True, "result": self.call(a, **p)} for a, p in actions]

    def format_value(*args):
        if not display:
            raise RuntimeError("no text")
        return "72 %"

    monkeypatch.setenv("FLMCP_PATCH_STORE_DIR", str(tmp_path / "patches"))
    monkeypatch.setenv("FLMCP_PLUGIN_MAP_CACHE", str(tmp_path / "cache.json"))
    monkeypatch.setattr(plugins, "get_client", Host)
    monkeypatch.setattr(bridge, "_plugin_target", lambda p: ((0, -1, True), None))
    monkeypatch.setattr(bridge.plugins, "getPluginName", lambda *_: "Serum")
    monkeypatch.setattr(bridge.plugins, "getParamCount", lambda *_: 1)
    monkeypatch.setattr(bridge.plugins, "getParamName", lambda *_: "" if operation == "unnamed" else "Fil Cutoff")
    monkeypatch.setattr(bridge.plugins, "getParamValue", lambda *_: writes[-1] if writes else value)
    monkeypatch.setattr(bridge.plugins, "getParamValueString", format_value)
    monkeypatch.setattr(bridge.plugins, "setParamValue", lambda v, *_: writes.append(v))
    if operation in ("shape", "preview"):
        action, args = "shape_sound", dict(channel=0, macro="brighter", intensity=.5, dry_run=operation == "preview")
    else:
        action, args = "patch_morph", dict(index=0, action="snapshot", name="Lead")

    async def exercise():
        async with Client(build_app(toolsets="compact")) as client:
            return await client.call_tool("fl_plugins", {"action": action, "args": args})

    reply = run(exercise)
    if type(value) not in (int, float) or not 0 <= value <= 1:
        assert not writes and not undo, (writes, undo)
        assert reply.is_error and "parameter 0" in reply.content[0].text.lower(), reply.content
        assert not list((tmp_path / "patches").glob("*.json"))
    elif action == "shape_sound":
        assert not reply.is_error and reply.structured_content["all_verified"]
        assert writes == pytest.approx([.86]) and len(undo) == 1
    else:
        assert not reply.is_error and reply.structured_content["param_count"] == 1


@pytest.mark.parametrize("source", ["both", "semantic", "sparse"])
@pytest.mark.parametrize("display", [True, False])
@pytest.mark.parametrize("change", ["rename", "append", "unmapped", "none"])
def test_design_pins_unmapped_labels_through_first_audition(tmp_path, monkeypatch, source, display, change):
    from anyio import run
    from mcp.client import Client
    from fl_studio_mcp import sound_design
    from fl_studio_mcp.server import build_app
    from fl_studio_mcp.tools import plugins

    labels = ["Cutoff" if source == "both" else "Fil Cutoff", "Macro 1"]
    values = [.20, .41]
    writes, undo, auditions, scans = [], [], [], []

    class Host:
        def call(self, action, **params):
            if action == "project.saveUndo":
                undo.append(params)
                return {"ok": True}
            result = bridge._execute(action, params)
            if action == "plugins.params":
                scans.append(len(auditions))
            return result

        def call_batch(self, actions):
            return [{"ok": True, "result": {"params": [], "total": 0}
                     if source == "sparse" and a == "plugins.params" else self.call(a, **p)}
                    for a, p in actions]

    def format_value(i, *_):
        if not display and i == 0:
            raise RuntimeError("no text")
        return "20 %"

    def write(value, i, *_):
        writes.append((i, value))
        values[i] = value

    def audition(*args, **kwargs):
        if not auditions:
            if change == "append":
                labels.append("Filter 1 Cutoff")
                values.append(.51)
            elif change != "none":
                labels[1] = "Filter 1 Cutoff" if change == "rename" else "Macro 2"
        auditions.append(True)
        return dict(ok=True, silent=False, centroid_hz=500., attack_ms=90.,
                    sub_ratio=.35, high_ratio=.12, crest_db=7., stereo_width=.2)

    monkeypatch.setenv("FLMCP_PATCH_STORE_DIR", str(tmp_path / "patches"))
    monkeypatch.setenv("FLMCP_PLUGIN_MAP_CACHE", str(tmp_path / "cache.json"))
    monkeypatch.setattr(plugins, "get_client", Host)
    monkeypatch.setattr(sound_design, "audition_channel_sound", audition)
    if source == "semantic":
        monkeypatch.setattr(sound_design, "map_plugin_controls", lambda *a, **kw: {"plugin": "Serum", "controls": {}})
    monkeypatch.setattr(bridge, "_plugin_target", lambda p: ((0, -1, True), None))
    monkeypatch.setattr(bridge.plugins, "getPluginName", lambda *_: "Serum")
    monkeypatch.setattr(bridge.plugins, "getParamCount", lambda *_: len(labels))
    monkeypatch.setattr(bridge.plugins, "getParamName", lambda i, *_: labels[i])
    monkeypatch.setattr(bridge.plugins, "getParamValue", lambda i, *_: values[i])
    monkeypatch.setattr(bridge.plugins, "getParamValueString", format_value)
    monkeypatch.setattr(bridge.plugins, "setParamValue", write)

    async def exercise():
        async with Client(build_app(toolsets="compact")) as client:
            return await client.call_tool("fl_plugins", {"action": "design_to_target", "args": {
                "channel": 0, "intent": "bright_lead", "max_iterations": 1, "dry_run": False}})

    reply = run(exercise)
    if change == "none":
        assert not reply.is_error and reply.structured_content["ok"], reply.content
        assert writes and len(undo) == 1 and reply.structured_content["backup_snapshot"]
    else:
        assert not writes and not undo, (writes, undo, scans)
        assert reply.is_error and "layout" in reply.content[0].text.lower(), reply.content
        assert len(auditions) == 1 and values[0] == .2
        assert not list((tmp_path / "patches").glob("*.json"))


@pytest.mark.parametrize("total", [2, None, True])
def test_semantic_readback_must_match_known_count(monkeypatch, total):
    from test_fl_windows import Registrar
    from fl_studio_mcp.tools import plugins

    writes = []

    class Host:
        def call(self, action, **params):
            if action == "project.saveUndo":
                return {"ok": True}
            return bridge._execute(action, params)

        def call_batch(self, actions):
            return [{"ok": True, "result": self.call(a, **p)} for a, p in actions]

    monkeypatch.setattr(plugins, "get_client", Host)
    monkeypatch.setattr(bridge, "_plugin_target", lambda p: ((0, -1, True), None))
    monkeypatch.setattr(bridge.plugins, "getPluginName", lambda *_: "Serum")
    monkeypatch.setattr(bridge.plugins, "getParamCount", lambda *_: total if writes else 1)
    monkeypatch.setattr(bridge.plugins, "getParamName", lambda *_: "Fil Cutoff")
    monkeypatch.setattr(bridge.plugins, "getParamValue", lambda *_: .86 if writes else .72)
    monkeypatch.setattr(bridge.plugins, "getParamValueString", lambda *_: "")
    monkeypatch.setattr(bridge.plugins, "setParamValue", lambda v, *_: writes.append(v))
    reg = Registrar()
    plugins.register(reg)
    result = reg.tools["plugin_shape_sound"](channel=0, controls={"cutoff": .86})
    row, = result["applied"]
    assert writes == [.86] and row["acknowledged"]
    assert row["after"] is None and not row["verified"] and not result["all_verified"] and not result["ok"]
    assert "acknowledged" in row["error"]


@pytest.mark.parametrize("fault", [
    "exact", "quantized", "display", "both", "lost", "swap", "relabel", "failed",
    "nearest_up", "nearest_down", "adjacent", "off_grid",
])
def test_semantic_control_checks_real_value_after_acknowledgement(monkeypatch, fault):
    from test_fl_windows import Registrar

    from fl_studio_mcp.tools import plugins

    writes, batches = [], []

    def value(*args):
        return writes[-1] if writes else .2

    def display(*args):
        if writes and fault in ("display", "both"):
            raise RuntimeError("no text")
        return f"{100 * value():g}%"

    def setter(v, *args):
        if fault == "failed":
            raise ValueError("setter rejected")
        writes.append({
            "quantized": .75, "both": .75, "nearest_up": 52429/65536, "nearest_down": 18204/65536,
            "adjacent": 52428/65536, "off_grid": .800006,
        }.get(fault, v))

    class Host:
        def call(self, action, **params):
            return {"ok": True} if action == "project.saveUndo" else bridge._execute(action, params)

        def call_batch(self, actions):
            batches.append(actions)
            if fault == "lost":
                raise TimeoutError("bridge lost")
            return [{"ok": True, "result": self.call(a, **p)} for a, p in actions]

    monkeypatch.setattr(plugins, "get_client", Host)
    monkeypatch.setattr(bridge, "_plugin_target", lambda p: ((0, -1, True), None))
    monkeypatch.setattr(bridge.plugins, "getPluginName", lambda *_: "Other" if writes and fault == "swap" else "Serum")
    monkeypatch.setattr(bridge.plugins, "getParamCount", lambda *_: 1)
    monkeypatch.setattr(bridge.plugins, "getParamName", lambda *_: "Vol" if writes and fault == "relabel" else "Fil Cutoff")
    monkeypatch.setattr(bridge.plugins, "getParamValue", value)
    monkeypatch.setattr(bridge.plugins, "getParamValueString", display)
    monkeypatch.setattr(bridge.plugins, "setParamValue", setter)
    reg = Registrar()
    plugins.register(reg)
    target = .277778 if fault == "nearest_down" else .8
    result = reg.tools["plugin_shape_sound"](channel=0, controls={"cutoff": target})
    row, = result["applied"]
    if fault == "failed":
        assert not result["all_verified"] and not writes and not batches
        assert "setter rejected" in row["error"]
        return
    expected = fault in ("exact", "display", "nearest_up", "nearest_down")
    assert result["ok"] is result["all_verified"] is expected
    if fault == "exact":
        assert row["after"] == .8 and writes == [.8]
        return
    assert len(batches) == 1 and len(writes) == 1 and row["acknowledged"]
    assert row["verified"] is result["changes"][0]["verified"] is expected
    assert row["after"] == (None if fault in ("lost", "swap", "relabel") else round(writes[0], 6))
    if not expected:
        assert "acknowledged" in result["errors"][0]["error"]
    if fault in ("display", "both"):
        assert any("no text" in msg for msg in result["warnings"])


@pytest.mark.parametrize("fault", [
    "swap", "relabel", "count", "mixed", "mixed_relabel", "mid_probe", "upper", "recovery", "valid",
])
def test_semantic_probe_identity_and_recovery(monkeypatch, fault):
    from anyio import run
    from mcp.client import Client
    from fl_studio_mcp.server import build_app
    from fl_studio_mcp.tools import plugins

    labels = ["Fil Cutoff", "Fil Reso"]
    values = [.3, .2]
    writes, sent = [], []
    name = "Serum"
    first = True

    def display(i, *_):
        nonlocal first, name
        if i == 1 and first:
            first = False
            raise RuntimeError("initial display unavailable")
        if writes and fault == "mid_probe":
            name = "Other"
        if values[i] == 1 and fault in ("upper", "recovery"):
            raise RuntimeError("lost upper reading")
        return f"{100 * values[i]:g} %"

    def setter(v, i, *_):
        writes.append((name, i, v))
        if v == .2 and fault == "recovery":
            raise RuntimeError("reset refused")
        values[i] = v

    class Host:
        def call(self, action, **params):
            nonlocal name
            if action == "project.saveUndo":
                if fault in ("swap", "mixed"):
                    name = "Other"
                if fault == "relabel":
                    labels[1] = "Master Volume"
                if fault == "mixed_relabel":
                    labels[0] = "Master Volume"
                if fault == "count":
                    labels.append("Other")
                return {"ok": True}
            if action.startswith("plugins.set"):
                sent.append(action)
            return bridge._execute(action, params)

        def call_batch(self, actions):
            return [{"ok": True, "result": self.call(a, **p)} for a, p in actions]

    monkeypatch.setattr(plugins, "get_client", Host)
    monkeypatch.setattr(bridge, "_plugin_target", lambda p: ((0, -1, True), None))
    monkeypatch.setattr(bridge.plugins, "getPluginName", lambda *_: name)
    monkeypatch.setattr(bridge.plugins, "getParamCount", lambda *_: len(labels))
    monkeypatch.setattr(bridge.plugins, "getParamName", lambda i, *_: labels[i])
    monkeypatch.setattr(bridge.plugins, "getParamValue", lambda i, *_: values[i])
    monkeypatch.setattr(bridge.plugins, "getParamValueString", display)
    monkeypatch.setattr(bridge.plugins, "setParamValue", setter)
    controls = {"cutoff": .7} if fault.startswith("mixed") else {}
    controls["resonance"] = "50 %"

    async def exercise():
        async with Client(build_app(toolsets="compact")) as mcp:
            result = await mcp.call_tool("fl_plugins", {"action": "shape_sound", "args": {
                "channel": 0, "controls": controls}})
            assert not result.is_error, result.content
            return result.structured_content

    data = run(exercise)
    if fault == "valid":
        assert data["ok"] and data["all_verified"] and values == pytest.approx([.3, .5], abs=1e-6)
        return
    assert not data["ok"] and not data["all_verified"], (len(writes), values)
    message = str(data["errors"])
    if fault in ("upper", "recovery"):
        assert "lost upper reading" in message and writes[-1] == ("Serum", 1, .2)
        if fault == "upper":
            assert values == [.3, .2]
        else:
            assert "reset refused" in message and "restore failed" in message.lower()
    elif fault == "mid_probe":
        assert writes == [("Serum", 1, 0.)] and "changed" in message
    else:
        assert "changed" in message and writes == [] and values == [.3, .2]
        assert len(sent) == 1
        if fault.startswith("mixed"):
            assert "not attempted" in data["changes"][1]["error"].lower()


@pytest.mark.parametrize("fault", ["low", "upper", "mid", "setter", "final", "none", "rollback", "bad_start"])
def test_display_probe_restores_original_on_failure(monkeypatch, fault):
    writes = []
    monkeypatch.setattr(bridge, "_log", lambda *_: None)
    state = _fake_param(monkeypatch, lambda v: f"{v * 100:g}%")
    args = {"param": 1, "index": 0, "target": "45%"}

    def setter(v, *_):
        writes.append(v)
        if fault == "rollback" and v == .2:
            raise ValueError("reset refused")
        state["v"] = v
        if fault == "setter" and len(writes) == 2:
            raise ValueError("setter interrupted")

    monkeypatch.setattr(bridge.plugins, "setParamValue", setter)
    if fault == "final":
        bridge._execute("plugins.setParamValue", args)
    final = len(writes)
    writes.clear()
    state["v"] = float("nan") if fault == "bad_start" else .2

    def read(*_):
        if fault == "none" and len(writes) == 3:
            return None
        if len(writes) == {"low": 1, "upper": 2, "mid": 3, "rollback": 2, "final": final}.get(fault, -1):
            raise RuntimeError("display interrupted")
        return f"{state['v'] * 100:g}%"

    monkeypatch.setattr(bridge, "_param_value_string", read)
    response = bridge._action_response(dict(action="plugins.setParamValue", params=args))
    result = response.get("result", response)
    assert result.get("ok") is False
    if fault == "bad_start":
        assert not writes
    elif fault == "rollback":
        assert "reset refused" in result["error"] and "display interrupted" in result["error"]
        assert writes == [0., 1., .2]
    else:
        assert writes[-1] == state["v"] == .2
        if fault != "none":
            assert "interrupted" in result["error"]


@pytest.mark.parametrize("fault", ["name", "count", "label", "during_reset", "last_read"])
def test_direct_probe_cannot_write_a_replacement(monkeypatch, fault):
    writes = []
    replaced = False

    def display(value):
        nonlocal replaced
        if writes and (fault != "last_read" or len(writes) == last):
            replaced = True
            if fault == "during_reset":
                raise RuntimeError("interrupted display")
        return f"{100 * value:g}%"

    state = _fake_param(monkeypatch, display)
    state["v"] = .2

    def write(v, *_):
        writes.append((replaced, v))
        state["v"] = v

    monkeypatch.setattr(bridge.plugins, "getPluginName", lambda *_: "Other" if replaced and fault != "count"
                        and fault != "label" else "Synth")
    monkeypatch.setattr(bridge.plugins, "getParamName", lambda *_: "Volume" if replaced and fault == "label" else "Mix")
    monkeypatch.setattr(bridge.plugins, "getParamCount", lambda *_: 3 if replaced and fault == "count" else 2)
    monkeypatch.setattr(bridge.plugins, "setParamValue", write)
    args = {"param": 1, "index": 0, "target": "45%"}
    last = -1
    if fault == "last_read":
        bridge._execute("plugins.setParamValue", args)
        last = len(writes)
        writes.clear()
        state["v"] = .2
    with pytest.raises(ValueError, match="changed"):
        bridge._execute("plugins.setParamValue", args)
    assert replaced and not any(late for late, _ in writes)


def test_recovery_page_requires_bounded_absolute_indices(monkeypatch):
    seen = []
    monkeypatch.setattr(bridge, "_plugin_target", lambda p: ((3, -1, True), None))
    monkeypatch.setattr(bridge.plugins, "getParamCount", lambda *_: 131)
    monkeypatch.setattr(bridge.plugins, "getParamName", lambda i, *_: f"Label {i}")
    monkeypatch.setattr(bridge.plugins, "getParamValue", lambda i, *_: seen.append(i) or .5)
    monkeypatch.setattr(bridge.plugins, "getParamValueString", lambda *_: "50%", raising=False)
    for bad in (False, [True], [128.], [127], [131], [128] * 129):
        with pytest.raises(ValueError, match="within this page"):
            bridge._execute("plugins.params", dict(offset=128, limit=3, value_indices=bad))
    assert not seen
    page = bridge._execute("plugins.params", dict(offset=128, limit=3, value_indices=[129]))
    assert seen == [129]
    assert page == {"total": 131, "params": [
        {"idx": 128, "name": "Label 128"},
        {"idx": 129, "name": "Label 129", "value": .5, "value_string": "50%"},
        {"idx": 130, "name": "Label 130"},
    ]}
    bridge._execute("plugins.params", dict(offset=128, limit=3))
    assert seen == [129, 128, 129, 130]


def test_normalized_set_keeps_value_on_display_failure(monkeypatch):
    writes = []
    monkeypatch.setattr(bridge, "_log", lambda *_: None)
    monkeypatch.setattr(bridge, "_plugin_target", lambda p: ((3, -1, True), None))
    monkeypatch.setattr(bridge.plugins, "setParamValue", lambda *args: writes.append(args))

    def broken_display(pid, channel, slot, global_index):
        raise RuntimeError("no text available")

    monkeypatch.setattr(bridge.plugins, "getParamValueString", broken_display)
    result = bridge._action_response(dict(action="plugins.setParam", params={"param": 7, "value": .8}))
    assert writes == [(.8, 7, 3, -1, 0, True)]
    assert result["ok"] and result["result"]["value"] == .8
    assert result["result"]["value_string"] is None
    assert "no text available" in result["result"]["warning"]


def _exercise_patch_receipt(tmp_path, monkeypatch, operation, failure):
    from anyio import run
    from mcp.client import Client
    from fl_studio_mcp import bridge_client, console_server, sound_design, variations
    from fl_studio_mcp.server import build_app
    from fl_studio_mcp.tools import plugins as plugin_tools

    written = []
    name = "Synth"
    reject_at = {"one_failed": 7, "second_batch": 54, "display_and_setter": 14}.get(failure)
    count = 33 if failure.startswith("display") else 65
    values = [.8] * count

    def display(index, *args):
        if (failure.startswith("display") and index == 7 and index in written
                and (failure != "display_recovery" or values[index] == .8)):
            raise RuntimeError("no display text")
        return str(values[index])

    def write(value, index, *args):
        if index == reject_at:
            raise RuntimeError("automation refused")
        values[index] = value
        written.append(index)

    monkeypatch.setenv("FLMCP_PLUGIN_MAP_CACHE", str(tmp_path / "cache.json"))
    monkeypatch.setenv("FLMCP_PATCH_STORE_DIR", str(tmp_path / "patches"))
    monkeypatch.setattr(bridge, "_log", lambda *_: None)
    monkeypatch.setattr(bridge, "_plugin_target", lambda p: ((0, -1, True), None))
    monkeypatch.setattr(bridge.plugins, "getPluginName", lambda *_: name)
    monkeypatch.setattr(bridge.plugins, "getParamCount", lambda *_: count)
    monkeypatch.setattr(bridge.plugins, "getParamName", lambda i, *_: f"Macro {i}")
    monkeypatch.setattr(bridge.plugins, "getParamValue", lambda index, *_: values[index])
    monkeypatch.setattr(bridge.plugins, "getParamValueString", display)
    monkeypatch.setattr(bridge.plugins, "setParamValue", write)

    class Host:
        def call(self, action, **params):
            nonlocal name
            if action == "project.saveUndo":
                if failure == "swap":
                    name = "Replacement"
                return {"ok": True}
            return bridge._execute(action, params)

        def call_batch(self, actions):
            return [bridge._action_response(dict(action=a, params=p), include_traceback=False) for a, p in actions]

    host = Host()
    monkeypatch.setattr(plugin_tools, "get_client", lambda: host)
    monkeypatch.setattr(bridge_client, "get_client", lambda: host)
    sound_design.save_patch_snapshot(host, "Saved", index=0)
    values[:] = [.2] * count
    if failure == "display_recovery":
        sound_design.save_patch_snapshot(host, "Original", index=0)
    args = (dict(action="restore", name="Saved") if operation == "restore"
            else dict(action="morph", snapshot_a="Saved", snapshot_b="Saved"))
    args.update(index=0, dry_run=False)

    async def exercise():
        async with Client(build_app(toolsets="compact")) as mcp:
            res = await mcp.call_tool("fl_plugins", {"action": "patch_morph", "args": args})
            assert not res.is_error, res.content
            return res.structured_content

    if operation == "take":
        receipt = variations.restore_snapshot(host, "Saved", index=0)
    elif operation == "console":
        console = console_server.ConsoleServer(port=0)
        monkeypatch.setattr(console, "_record_console_action", lambda *a, **kw: None)
        receipt = console.dispatch("plugin_patch_morph", args)
    else:
        receipt = run(exercise)
    if failure == "display_recovery":
        assert sorted(written) == list(range(count)) and values == [.8] * count
        restored = variations.restore_snapshot(host, "Original", index=0)
        assert restored["ok"] and values == [.2] * count
        assert sorted(written[count:]) == list(range(count))
        return
    if failure.startswith("display"):
        expected_indices = list(range(count)) if failure == "display" else [i for i in range(32) if i != reject_at]
        assert sorted(written) == expected_indices, (receipt["applied_count"], values)
        assert values == [.8 if i in expected_indices else .2 for i in range(count)]
        assert receipt["applied_count"] == len(written)
        assert len(receipt["warnings"]) == 1 and "no display text" in receipt["warnings"][0]
        if failure == "display":
            assert receipt["ok"]
            return
    expected = {"swap": (0, 32, 33), "one_failed": (31, 1, 33),
                "second_batch": (63, 1, 1), "display_and_setter": (31, 1, 1)}[failure]
    assert not receipt["ok"] and receipt["applied_count"] == len(written) == expected[0]
    assert (receipt["failed_count"], receipt["unattempted_count"]) == expected[1:]
    assert ("changed" if failure == "swap" else "automation refused") in receipt["error"]
    if operation == "take":
        assert receipt["failed"] == expected[1]


# ---- project load, changed flag, browser, snap and step edit ------------------

@pytest.mark.parametrize("action,params", [
    ("project.loadStatus", {}),
    ("project.changedFlag", {}),
    ("ui.browserNavigate", {"direction": 1}),
    ("ui.browserNavigate", {"tab": 1}),
    ("ui.browserSelect", {"action": "toggle"}),
    ("ui.browserSelect", {"action": "preview"}),
    ("ui.snapMode", {}),
    ("ui.snapMode", {"mode": 3}),
    ("transport.stepEdit", {"passthrough_notes": False}),
])
def test_new_handlers_run_against_stubs(monkeypatch, action, params):
    monkeypatch.setattr(bridge, "_STEP_EDIT_PASSTHROUGH", False)
    assert isinstance(bridge._execute(action, params), dict)


def test_on_project_load_is_reported_in_status_and_heartbeat(monkeypatch):
    beats = []
    monkeypatch.setattr(bridge, "_LAST_PROJECT_LOAD", None)
    monkeypatch.setattr(bridge, "_write_heartbeat", lambda **kw: beats.append(kw))
    assert bridge._execute("project.loadStatus", {})["last_project_load"] is None
    assert bridge._execute("meta.ping", {})["last_project_load"] is None
    assert "last_project_load" not in bridge._heartbeat_status()

    monkeypatch.setattr(bridge.time, "time", lambda: 1234.5)
    bridge.OnProjectLoad(bridge.midi.PL_Start)
    assert bridge._LAST_PROJECT_LOAD == {"status": 0, "state": "start", "ok": False, "ts": 1234.5}
    bridge.OnProjectLoad(bridge.midi.PL_LoadOk)
    loaded = {"status": 100, "state": "loaded", "ok": True, "ts": 1234.5}
    assert bridge._execute("project.loadStatus", {})["last_project_load"] == loaded
    assert bridge._execute("meta.ping", {})["last_project_load"] == loaded
    assert bridge._heartbeat_status()["last_project_load"] == loaded   # what the heartbeat writes
    assert beats == [{"force": True}, {"force": True}]
    bridge.OnProjectLoad(bridge.midi.PL_LoadError)
    assert bridge._LAST_PROJECT_LOAD["state"] == "error" and bridge._LAST_PROJECT_LOAD["ok"] is False
    bridge.OnProjectLoad("garbage")   # logged, never raised
    assert bridge._LAST_PROJECT_LOAD["state"] == "error"


def test_load_status_reads_no_channel_or_plugin(monkeypatch):
    monkeypatch.setattr(bridge, "channels", SimpleNamespace(channelCount=lambda global_count: 7))
    monkeypatch.setattr(bridge, "plugins", SimpleNamespace())
    monkeypatch.setattr(bridge.general, "getChangedFlag", lambda: 1)
    monkeypatch.setattr(bridge.general, "getUndoHistoryCount", lambda: 4)
    monkeypatch.setattr(bridge.general, "getUndoHistoryPos", lambda: 1)
    monkeypatch.setattr(bridge.general, "getUndoHistoryLast", lambda: 2)
    for safe, busy in ((0, True), (1, False)):
        monkeypatch.setattr(bridge.general, "safeToEdit", lambda safe=safe: safe)
        status = bridge._execute("project.loadStatus", {})
        assert (status["busy"], status["changed"], status["undo"], status["channel_count"]) == (busy, True, [4, 1, 2], 7)
        # A project that is still loading counts as changed, so the heartbeat doesn't say so.
        assert bridge._heartbeat_status()["changed_flag"] == (None if busy else 1)
    monkeypatch.delattr(bridge.general, "safeToEdit")
    assert bridge._execute("project.loadStatus", {})["busy"] is False


def test_load_status_degrades_when_apis_missing_or_raising(monkeypatch):
    monkeypatch.setattr(bridge, "general", SimpleNamespace())
    monkeypatch.setattr(bridge, "channels", SimpleNamespace())
    status = bridge._execute("project.loadStatus", {})
    assert status["ok"] is True
    assert status["busy"] is False
    assert status["changed"] is None
    assert status["undo"] == [None, None, None]
    assert status["channel_count"] is None

    def boom(*_a):
        raise RuntimeError("Operation unsafe at current time")

    monkeypatch.setattr(bridge, "general", SimpleNamespace(
        safeToEdit=lambda: 0,
        getChangedFlag=boom,
        getUndoHistoryCount=boom,
        getUndoHistoryPos=boom,
        getUndoHistoryLast=boom,
    ))
    monkeypatch.setattr(bridge, "channels", SimpleNamespace(channelCount=boom))
    status = bridge._execute("project.loadStatus", {})
    assert status["ok"] is True
    assert status["busy"] is True
    assert status["changed"] is None
    assert status["undo"] == [None, None, None]
    assert status["channel_count"] is None


def test_project_changed_flag_and_version_gate(monkeypatch):
    monkeypatch.setattr(bridge.general, "getChangedFlag", lambda: 2)
    assert bridge._execute("project.changedFlag", {}) == {"ok": True, "changed": True, "flag": 2}
    monkeypatch.setattr(bridge.general, "getChangedFlag", lambda: 0)
    assert bridge._execute("project.changedFlag", {}) == {"ok": True, "changed": False, "flag": 0}
    monkeypatch.delattr(bridge.general, "getChangedFlag")
    result = bridge._execute("project.changedFlag", {})
    assert result["ok"] is False and result["hint"]


def test_browser_navigate_tabs_and_items(monkeypatch):
    ui = SimpleNamespace(
        navigateBrowser=Mock(return_value="Drums"),
        navigateBrowserTabs=Mock(return_value="Plugin database"),
        getFocusedNodeCaption=Mock(return_value="Kick.wav"),
        getFocusedNodeFileType=Mock(return_value=7),
    )
    monkeypatch.setattr(bridge, "ui", ui)
    out = bridge._execute("ui.browserNavigate", {"direction": 1, "shift": True, "tab": 1})
    assert out == {"ok": True, "tab": "Plugin database", "item": "Drums", "direction": 1, "shift": True,
                   "caption": "Kick.wav", "file_type": 7}
    # navigateBrowserTabs takes FPT_Right / FPT_Left (43 / 42), not a signed step.
    ui.navigateBrowserTabs.assert_called_once_with(bridge.midi.FPT_Right)
    assert bridge.midi.FPT_Right == 43 and bridge.midi.FPT_Left == 42
    ui.navigateBrowser.assert_called_once_with(1, True)
    bridge._execute("ui.browserNavigate", {"direction": -3, "tab": -5})
    ui.navigateBrowser.assert_called_with(0, False)   # FL's "previous"
    ui.navigateBrowserTabs.assert_called_with(bridge.midi.FPT_Left)
    ui.navigateBrowserTabs.reset_mock()
    out = bridge._execute("ui.browserNavigate", {"tab": 0})   # 0 = stay on this tab
    ui.navigateBrowserTabs.assert_not_called()
    assert "tab" not in out
    ui.navigateBrowser.reset_mock()
    out = bridge._execute("ui.browserNavigate", {})
    assert out["caption"] == "Kick.wav" and "item" not in out
    ui.navigateBrowser.assert_not_called()
    with pytest.raises(ValueError, match="direction"):
        bridge._execute("ui.browserNavigate", {"direction": "up"})
    with pytest.raises(ValueError, match="tab"):
        bridge._execute("ui.browserNavigate", {"tab": 1.5})
    del ui.navigateBrowserTabs
    gated = bridge._execute("ui.browserNavigate", {"tab": 1})
    assert gated["ok"] is False and "navigateBrowserTabs" in gated["error"]
    assert bridge._execute("ui.browserNavigate", {"tab": 0})["ok"] is True   # no tab API needed


def test_browser_tabs_fall_back_to_fl_2026_fpt_values(monkeypatch):
    ui = SimpleNamespace(navigateBrowserTabs=Mock(return_value="Current project"),
                         getFocusedNodeCaption=Mock(return_value=None))
    monkeypatch.setattr(bridge, "ui", ui)
    monkeypatch.delattr(bridge.midi, "FPT_Left", raising=False)
    monkeypatch.delattr(bridge.midi, "FPT_Right", raising=False)
    bridge._execute("ui.browserNavigate", {"tab": -1})
    bridge._execute("ui.browserNavigate", {"tab": 2})
    assert [c.args for c in ui.navigateBrowserTabs.call_args_list] == [(42,), (43,)]


@pytest.mark.parametrize("action,fn", [
    ("select", "selectBrowserMenuItem"), ("preview", "previewBrowserMenuItem"), ("toggle", "toggleBrowserNode"),
])
def test_browser_select_dispatch_and_gate(monkeypatch, action, fn):
    ui = SimpleNamespace(getFocusedNodeCaption=lambda: "Pad", getFocusedNodeFileType=lambda: 3)
    setattr(ui, fn, Mock())
    monkeypatch.setattr(bridge, "ui", ui)
    assert bridge._execute("ui.browserSelect", {"action": action}) == {
        "ok": True, "action": action, "caption": "Pad", "file_type": 3}
    getattr(ui, fn).assert_called_once_with()
    delattr(ui, fn)
    assert bridge._execute("ui.browserSelect", {"action": action})["ok"] is False
    with pytest.raises(ValueError, match="action must be"):
        bridge._execute("ui.browserSelect", {"action": "delete"})


def test_browser_select_defaults_to_select_without_caption_api(monkeypatch):
    ui = SimpleNamespace(selectBrowserMenuItem=Mock())
    monkeypatch.setattr(bridge, "ui", ui)
    assert bridge._execute("ui.browserSelect", {}) == {
        "ok": True, "action": "select", "caption": None, "file_type": None}


def test_snap_mode_table_matches_fl_midi_constants():
    from fl_studio_mcp.tools.ui import SNAP_MODES

    expected = {
        "Snap_Line": 0, "Snap_Cell": 1, "Snap_None": 3, "Snap_SixthStep": 4, "Snap_FourthStep": 5,
        "Snap_ThirdStep": 6, "Snap_HalfStep": 7, "Snap_Step": 8, "Snap_SixthBeat": 9,
        "Snap_FourthBeat": 10, "Snap_ThirdBeat": 11, "Snap_HalfBeat": 12, "Snap_Beat": 13,
        "Snap_Bar": 14, "Snap_Events": 16, "Snap_Markers": 17,
    }
    assert {const: code for _name, const, code in bridge._SNAP_MODES} == expected
    assert [(name, code) for name, _const, code in bridge._SNAP_MODES] == list(SNAP_MODES.items())
    for const, code in expected.items():   # the stubs agree where they define the constant
        assert getattr(bridge.midi, const, code) == code


def test_snap_mode_server_names_and_validation():
    from fl_studio_mcp.tools.ui import snap_mode_code

    assert snap_mode_code("beat") == 13 and snap_mode_code("Half-Beat") == 12
    assert snap_mode_code("Snap_SixthStep") == 4 and snap_mode_code("  bar ") == 14
    assert snap_mode_code(0) == 0 and snap_mode_code("16") == 16
    for bad in (15, 2, -2, 99, True):
        with pytest.raises(ValueError):
            snap_mode_code(bad)
    with pytest.raises(ValueError, match="Unknown snap mode"):
        snap_mode_code("triplet")


def test_snap_mode_get_set_relative_fallback_and_gate(monkeypatch):
    ui = SimpleNamespace(getSnapMode=Mock(return_value=8), setSnapMode=Mock(), snapMode=Mock())
    monkeypatch.setattr(bridge, "ui", ui)
    assert bridge._execute("ui.snapMode", {}) == {"ok": True, "mode": 8, "name": "step"}
    assert bridge._execute("ui.snapMode", {"mode": 14}) == {
        "ok": True, "mode": 14, "name": "bar", "previous": 8, "method": "absolute"}
    ui.setSnapMode.assert_called_once_with(14)
    assert bridge._execute("ui.snapMode", {"mode": "Half Beat"})["mode"] == 12
    assert bridge._execute("ui.snapMode", {"mode": "fourth_step"})["mode"] == 5
    assert bridge._execute("ui.snapMode", {"mode": "13"})["name"] == "beat"
    del ui.setSnapMode
    assert bridge._execute("ui.snapMode", {"mode": 3})["method"] == "relative"
    ui.snapMode.assert_called_once_with(-5)
    ui.snapMode.reset_mock()
    ui.getSnapMode.return_value = 14
    bridge._execute("ui.snapMode", {"mode": 16})   # Bar -> Events skips the unused code 15
    ui.snapMode.assert_called_once_with(1)
    for bad in (5000, 15, 2, -2):
        with pytest.raises(ValueError, match="Snap"):
            bridge._execute("ui.snapMode", {"mode": bad})
    with pytest.raises(ValueError, match="Unknown snap mode"):
        bridge._execute("ui.snapMode", {"mode": "eighth"})
    with pytest.raises(ValueError, match="integer"):
        bridge._execute("ui.snapMode", {"mode": True})
    del ui.getSnapMode
    assert bridge._execute("ui.snapMode", {})["ok"] is False


def test_step_edit_toggles_only_when_needed_and_sets_passthrough(monkeypatch):
    monkeypatch.setattr(bridge, "_STEP_EDIT_PASSTHROUGH", None)
    state = {"on": False}
    toggled = []
    monkeypatch.setattr(bridge.ui, "getStepEditMode", lambda: state["on"], raising=False)
    monkeypatch.setattr(bridge.transport, "globalTransport", lambda cmd, value, *a: toggled.append((cmd, value)))
    out = bridge._execute("transport.stepEdit", {"enabled": True, "passthrough_notes": True})
    assert out == {"ok": True, "step_edit": True, "changed": True, "passthrough_notes": True}
    assert toggled == [(bridge.midi.FPT_StepEdit, 1)] and bridge._STEP_EDIT_PASSTHROUGH is True
    state["on"] = True
    out = bridge._execute("transport.stepEdit", {"enabled": True})
    assert out["changed"] is False and len(toggled) == 1 and out["passthrough_notes"] is True
    assert bridge._execute("transport.stepEdit", {}) == {
        "ok": True, "step_edit": True, "changed": False, "passthrough_notes": True}
    out = bridge._execute("transport.stepEdit", {"enabled": False, "passthrough_notes": False})
    assert out["step_edit"] is False and out["changed"] is True and bridge._STEP_EDIT_PASSTHROUGH is False
    monkeypatch.delattr(bridge.ui, "getStepEditMode")
    gated = bridge._execute("transport.stepEdit", {"enabled": True})
    assert gated["ok"] is False and len(toggled) == 2
    # Passthrough alone works without the getter.
    assert bridge._execute("transport.stepEdit", {"passthrough_notes": True})["passthrough_notes"] is True
    # ...and is still applied when the toggle itself is unsupported.
    gated = bridge._execute("transport.stepEdit", {"enabled": True, "passthrough_notes": False})
    assert gated["ok"] is False and gated["passthrough_notes"] is False
    assert bridge._STEP_EDIT_PASSTHROUGH is False and len(toggled) == 2


def _midi_event(status, data1=60, data2=100):
    return SimpleNamespace(status=status, data1=data1, data2=data2, handled=None)


def test_on_midi_msg_passes_notes_through_for_step_edit(monkeypatch):
    ticks = []
    monkeypatch.setattr(bridge, "_run_bridge_tick", lambda: ticks.append(1))
    monkeypatch.setattr(bridge, "_midi_wakes", 0)
    monkeypatch.setattr(bridge, "_STEP_EDIT_PASSTHROUGH", True)
    for status in (0x80, 0x90, 0x9F):
        note = _midi_event(status)
        bridge.OnMidiMsg(note)
        assert note.handled is False
    cc = _midi_event(0xB0, 1, 64)
    bridge.OnMidiMsg(cc)
    assert cc.handled is None     # untouched
    wake = _midi_event(bridge.WAKE_STATUS, bridge.WAKE_CONTROLLER, 127)
    bridge.OnMidiMsg(wake)
    assert wake.handled is True and ticks == [1] and bridge._midi_wakes == 1

    # Default (never configured): notes are left to FL untouched.
    monkeypatch.setattr(bridge, "_STEP_EDIT_PASSTHROUGH", None)
    note = _midi_event(0x90)
    bridge.OnMidiMsg(note)
    assert note.handled is None


def test_step_edit_passthrough_false_swallows_notes(monkeypatch):
    monkeypatch.setattr(bridge, "_run_bridge_tick", lambda: None)
    monkeypatch.setattr(bridge, "_STEP_EDIT_PASSTHROUGH", None)
    monkeypatch.delattr(bridge.ui, "getStepEditMode", raising=False)
    out = bridge._execute("transport.stepEdit", {"passthrough_notes": False})
    assert out["ok"] is True and out["passthrough_notes"] is False
    for status in (0x80, 0x85, 0x90, 0x9F):
        note = _midi_event(status)
        bridge.OnMidiMsg(note)
        assert note.handled is True   # swallowed: never reaches FL
    cc = _midi_event(0xB0, 1, 64)
    bridge.OnMidiMsg(cc)
    assert cc.handled is None          # only notes are swallowed
    bridge._execute("transport.stepEdit", {"passthrough_notes": True})
    note = _midi_event(0x90)
    bridge.OnMidiMsg(note)
    assert note.handled is False


@pytest.mark.parametrize(
    ("num", "den", "ppq", "pos_bars", "expected_ticks"),
    [
        (3, 4, 96, 4.0, 1152),   # 3/4: 3 quarters/bar = 288 ticks/bar
        (6, 8, 96, 4.0, 1152),   # 6/8: 3 quarters/bar = 288 ticks/bar
        (7, 8, 96, 4.0, 1344),   # 7/8: 3.5 quarters/bar = 336 ticks/bar
        (7, 8, 96, 2.5, 840),    # 7/8 fractional bar
        (5, 4, 192, 2.0, 1920),  # 5/4 at PPQ 192: 960 ticks/bar
        (4, 4, 96, 4.0, 1536),   # 4/4 baseline
    ],
)
def test_playlist_add_marker_respects_odd_meters_via_time_signature_getters(
    monkeypatch, num, den, ppq, pos_bars, expected_ticks
):
    added = []
    monkeypatch.setattr(bridge.general, "getRecPPQ", lambda: ppq)
    monkeypatch.setattr(bridge.general, "getNumerator", lambda: num, raising=False)
    monkeypatch.setattr(bridge.general, "getDenominator", lambda: den, raising=False)
    monkeypatch.setattr(bridge.arrangement, "addAutoTimeMarker", lambda t, n: added.append((t, n)), raising=False)

    res = bridge._execute("playlist.addMarker", {"position_bars": pos_bars, "name": "Bridge"})
    assert res["ok"] is True
    assert res["position_ticks"] == expected_ticks
    assert res["time_signature"] == f"{num}/{den}"
    assert added == [(expected_ticks, "Bridge")]


def test_playlist_add_marker_falls_back_to_rec_ppb_and_4_4_on_fl2024(monkeypatch):
    added = []
    monkeypatch.delattr(bridge.general, "getNumerator", raising=False)
    monkeypatch.delattr(bridge.general, "getDenominator", raising=False)
    monkeypatch.setattr(bridge.general, "getRecPPQ", lambda: 96)
    monkeypatch.setattr(bridge.arrangement, "addAutoTimeMarker", lambda t, n: added.append((t, n)), raising=False)

    # FL 2024 build exposing getRecPPB(): 7/8 has 336 ticks/bar
    monkeypatch.setattr(bridge.general, "getRecPPB", lambda: 336, raising=False)
    r_ppb = bridge._execute("playlist.addMarker", {"position_bars": 2, "name": "Drop"})
    assert r_ppb["ok"] is True and r_ppb["position_ticks"] == 672
    assert added[-1] == (672, "Drop")

    # Fallback to 4/4 when getRecPPB() returns 0 or is absent
    monkeypatch.setattr(bridge.general, "getRecPPB", lambda: 0, raising=False)
    r_44 = bridge._execute("playlist.addMarker", {"position_bars": 2, "name": "Outro"})
    assert r_44["ok"] is True and r_44["position_ticks"] == 768 and r_44["time_signature"] == "4/4"
    assert added[-1] == (768, "Outro")

    with pytest.raises(ValueError, match="position_bars"):
        bridge._execute("playlist.addMarker", {"position_bars": -1, "name": "Bad"})
    with pytest.raises(ValueError, match="position_bars"):
        bridge._execute("playlist.addMarker", {"position_bars": float("nan"), "name": "Bad"})


def test_mixer_all_tracks_layout_emits_send_levels_and_degrades_without_get_route_to_level(monkeypatch):
    """WR2-C1: Emit send_levels for active sends (0.0 sidechain vs >0 audio) and degrade cleanly on older FL."""
    from fl_studio_mcp import mix_balance

    names = ["Master", "Kick", "Bass", "Drum Bus"]
    active_routes = {
        (1, 0): 1,
        (1, 2): 1,  # 0% sidechain from Kick -> Bass
        (2, 0): 1,
        (2, 3): 1,  # audio send from Bass -> Bus
        (3, 0): 1,
    }
    route_levels = {
        (1, 0): 0.8,
        (1, 2): 0.0,
        (2, 0): 0.8,
        (2, 3): 0.55,
        (3, 0): 0.8,
    }

    monkeypatch.setattr(bridge.mixer, "trackCount", lambda: 5)  # Master + 3 inserts + Current
    monkeypatch.setattr(bridge.mixer, "getTrackName", lambda i: names[i])
    monkeypatch.setattr(bridge.mixer, "getTrackColor", lambda _i: 0x636C71)
    monkeypatch.setattr(bridge.mixer, "getTrackVolume", lambda _i, *a: 0.8 if not a else 0.0)
    monkeypatch.setattr(bridge.mixer, "getTrackPan", lambda _i: 0.0)
    monkeypatch.setattr(bridge.mixer, "getTrackStereoSep", lambda _i: 0.0)
    monkeypatch.setattr(bridge.mixer, "isTrackMuted", lambda _i: False)
    monkeypatch.setattr(bridge.mixer, "isTrackSolo", lambda _i: False)
    monkeypatch.setattr(bridge.mixer, "isTrackArmed", lambda _i: False)
    monkeypatch.setattr(bridge.mixer, "isTrackSlotsEnabled", lambda _i: True)
    monkeypatch.setattr(bridge.mixer, "getRouteSendActive", lambda src, dst: active_routes.get((src, dst), 0))
    monkeypatch.setattr(bridge.mixer, "getRouteToLevel", lambda src, dst: route_levels[(src, dst)], raising=False)
    monkeypatch.setattr(bridge.plugins, "isValid", lambda *_a: False)
    monkeypatch.setattr(bridge.mixer, "getEqBandCount", lambda: 3)
    monkeypatch.setattr(bridge.mixer, "getEqGain", lambda _tr, _b, mode=0: 0.0 if mode else 0.5)
    monkeypatch.setattr(bridge.mixer, "getEqBandwidth", lambda _tr, _b: 0.267)
    monkeypatch.setattr(bridge.mixer, "getEqFrequency", lambda _tr, b, mode=0: (90, 1500, 8000)[b] if mode else 0.5)

    layout = bridge._execute("mixer.allTracks", {"include_empty": True, "layout": True})
    by_idx = {t["index"]: t for t in layout["tracks"]}

    assert by_idx[0]["sends"] is None
    assert "send_levels" not in by_idx[0]
    assert by_idx[1]["sends"] == [0, 2]
    assert by_idx[1]["send_levels"] == {"0": 0.8, "2": 0.0}
    assert by_idx[1]["master_send_level"] == 0.8
    assert by_idx[2]["sends"] == [0, 3]
    assert by_idx[2]["send_levels"] == {"0": 0.8, "3": 0.55}

    # mix_balance distinguishes 0% sidechain sends from audio sends directly from bridge payload.
    audio_sends, sidechain_sends, has_routing = mix_balance._extract_track_routes(by_idx[1])
    assert has_routing is True
    assert audio_sends == [0]
    assert sidechain_sends == [2]

    # Degrade cleanly when getRouteToLevel is absent on older FL.
    monkeypatch.delattr(bridge.mixer, "getRouteToLevel", raising=False)
    layout_old = bridge._execute("mixer.allTracks", {"include_empty": True, "layout": True})
    old_by_idx = {t["index"]: t for t in layout_old["tracks"]}
    assert old_by_idx[1]["sends"] == [0, 2]
    assert "send_levels" not in old_by_idx[1]
    assert old_by_idx[1]["master_send_level"] is None
