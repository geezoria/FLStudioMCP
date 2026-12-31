"""Wave MP4-3 regression & compatibility tests:
- Resilient IPC (`bridge_client.py`) & self-healing WinMM wake (`midi_wake.py`)
- Self-healing Piano Roll queue (`ComposeWithLLM.pyscript` & `file_bridge.py`)
- Full FL 2024 (API 33) stub sweep across ALL bridge `_HANDLERS` + live FL 2024-2026 bug fixes
- Hardened OS/window/loopback automation (`keystroke.py`, `fl_windows.py`, `live_audio.py`,
  `tools/mixer/_core.py`, `tools/mixer/_ai_mix.py`, `scripts/live_check.py`)
"""

from __future__ import annotations

import asyncio
import copy
import ctypes
import importlib.util
import json
import os
import runpy
import sys
import threading
import time
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import Mock

import numpy as np
import pytest

from fl_studio_mcp import (
    bridge_client,
    file_bridge,
    fl_windows,
    keystroke,
    live_audio,
    midi_wake,
    protocol,
)
from fl_studio_mcp.bridge_client import BridgeClient, RPCError
from fl_studio_mcp.tools import mixer as mixer_tools
from test_fl_windows import Registrar

REPO_ROOT = Path(__file__).resolve().parents[1]
BRIDGE_PATH = REPO_ROOT / "fl_bridge" / "device_FLStudioMCP.py"
PYSCRIPT_PATH = REPO_ROOT / "fl_bridge" / "piano_roll" / "ComposeWithLLM.pyscript"
LIVE_CHECK_PATH = REPO_ROOT / "scripts" / "live_check.py"


def _load_bridge(name: str = "flmcp_mp4_bridge") -> Any:
    spec = importlib.util.spec_from_file_location(name, BRIDGE_PATH)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _load_live_check() -> Any:
    spec = importlib.util.spec_from_file_location("flmcp_mp4_live_check", LIVE_CHECK_PATH)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


# ===========================================================================
# 1. bridge_client.py & midi_wake.py (P0)
# ===========================================================================


@pytest.mark.parametrize(
    "raw_env",
    ["", "   ", "${user_config.timeout}", "  ${user_config.timeout} ", "abc", "0", "-5", "nan", "inf", "-inf"],
)
def test_flmcp_timeout_env_invalid_or_placeholder_falls_back_to_10s(monkeypatch, tmp_path, caplog, raw_env):
    monkeypatch.setenv("FLMCP_TIMEOUT", raw_env)
    with caplog.at_level("WARNING", logger="fl_studio_mcp.bridge"):
        client = BridgeClient(bridge_dir=tmp_path)
    assert client.timeout == 10.0
    assert caplog.records, f"expected warning log for FLMCP_TIMEOUT={raw_env!r}"


def test_flmcp_timeout_valid_env_and_invalid_explicit_arg(monkeypatch, tmp_path):
    monkeypatch.setenv("FLMCP_TIMEOUT", " 25.5 ")
    assert BridgeClient(bridge_dir=tmp_path).timeout == 25.5
    with pytest.raises(ValueError):
        BridgeClient(timeout=0, bridge_dir=tmp_path)
    with pytest.raises(ValueError):
        BridgeClient(timeout=float("nan"), bridge_dir=tmp_path)


def test_wait_for_response_does_not_abort_slow_command_after_5s_heartbeat_age(tmp_path, monkeypatch):
    client = BridgeClient(timeout=20.0, bridge_dir=tmp_path)
    monkeypatch.setattr(client, "_wake_sender", None)
    # Fail immediately if _require_heartbeat is ever called inside _wait_for_response.
    monkeypatch.setattr(
        client,
        "_require_heartbeat",
        lambda *_a, **_k: (_ for _ in ()).throw(AssertionError("_require_heartbeat must not run in _wait_for_response")),
    )
    # Stale heartbeat (> 5s old), ts != 0, and PID is alive.
    client.heartbeat_file.write_text(
        json.dumps({"protocol": protocol.PROTOCOL, "ts": time.time() - 30.0, "pid": os.getpid()}) + "\n",
        encoding="utf-8",
    )
    monkeypatch.setattr(bridge_client, "_pid_is_alive", lambda _pid: True)

    clock = [1000.0]

    def fake_monotonic() -> float:
        return clock[0]

    def fake_sleep(dt: float) -> None:
        clock[0] += max(dt, 0.25)
        # Deliver response at 12s (> 5s HEARTBEAT_MAX_AGE, < 20s timeout).
        if clock[0] >= 1012.0 and not client.response_file.exists():
            client.response_file.write_text(
                json.dumps({"id": 77, "ok": True, "result": {"slow": "ok"}}) + "\n",
                encoding="utf-8",
            )

    monkeypatch.setattr(bridge_client.time, "monotonic", fake_monotonic)
    monkeypatch.setattr(bridge_client.time, "sleep", fake_sleep)

    res = client._wait_for_response("mixer.loadEffect", 77, deadline=1020.0, fl_pid=os.getpid())
    assert res == {"id": 77, "ok": True, "result": {"slow": "ok"}}
    assert clock[0] >= 1012.0


def test_wait_for_response_aborts_early_on_deinit_ts_zero(tmp_path, monkeypatch):
    client = BridgeClient(timeout=30.0, bridge_dir=tmp_path)
    monkeypatch.setattr(client, "_wake_sender", None)
    client.heartbeat_file.write_text(
        json.dumps({"protocol": protocol.PROTOCOL, "ts": 0, "pid": os.getpid()}) + "\n",
        encoding="utf-8",
    )
    clock = [500.0]
    monkeypatch.setattr(bridge_client.time, "monotonic", lambda: clock[0])
    monkeypatch.setattr(bridge_client.time, "sleep", lambda dt: clock.__setitem__(0, clock[0] + max(dt, 0.05)))

    with pytest.raises(RPCError, match=r"OnDeInit.*execution status unknown"):
        client._wait_for_response("meta.ping", 11, deadline=530.0, fl_pid=os.getpid())
    assert clock[0] < 502.0


def test_wait_for_response_aborts_early_when_fl_pid_exits(tmp_path, monkeypatch):
    client = BridgeClient(timeout=30.0, bridge_dir=tmp_path)
    monkeypatch.setattr(client, "_wake_sender", None)
    client.heartbeat_file.write_text(
        json.dumps({"protocol": protocol.PROTOCOL, "ts": time.time(), "pid": 424242}) + "\n",
        encoding="utf-8",
    )
    monkeypatch.setattr(bridge_client, "_pid_is_alive", lambda pid: False if pid == 424242 else True)
    clock = [500.0]
    monkeypatch.setattr(bridge_client.time, "monotonic", lambda: clock[0])
    monkeypatch.setattr(bridge_client.time, "sleep", lambda dt: clock.__setitem__(0, clock[0] + max(dt, 0.05)))

    with pytest.raises(RPCError, match=r"PID 424242.*exited.*execution status unknown"):
        client._wait_for_response("meta.ping", 12, deadline=530.0, fl_pid=424242)
    assert clock[0] < 502.0


def test_wake_sender_retries_none_when_loopmidi_starts_late(tmp_path, monkeypatch):
    late_sender = Mock(return_value=True)
    discover = Mock(side_effect=[None, None, late_sender])
    monkeypatch.setattr(bridge_client, "find_wake_sender", discover)

    client = BridgeClient(bridge_dir=tmp_path)
    assert client._wake_sender is None
    assert client._wake_sender is None
    # Once loopMIDI starts, the next lookup recovers automatically and caches the real sender.
    assert client._wake_sender is late_sender
    assert client._wake_sender is late_sender
    assert discover.call_count == 3


def test_require_heartbeat_re_resolves_sender_after_probe_timeout(tmp_path, monkeypatch):
    stale_calls = []
    fresh_calls = []

    def stale_sender() -> bool:
        stale_calls.append(1)
        return True  # silently hits wrong port after USB MIDI hot-plug

    def fresh_sender() -> bool:
        fresh_calls.append(1)
        hb = tmp_path / protocol.HEARTBEAT_NAME
        hb.write_text(json.dumps({"protocol": protocol.PROTOCOL, "ts": time.time()}) + "\n", encoding="utf-8")
        return True

    discover = Mock(side_effect=[stale_sender, fresh_sender])
    monkeypatch.setattr(bridge_client, "find_wake_sender", discover)
    monkeypatch.setattr(bridge_client, "WAKE_PROBE_TIMEOUT", 0.03)
    monkeypatch.setattr(bridge_client, "WAKE_RETRY_INTERVAL", 0.01)

    client = BridgeClient(timeout=1.0, bridge_dir=tmp_path)
    hb = client._require_heartbeat("meta.ping", time.monotonic() + 1.0)
    assert hb["protocol"] == protocol.PROTOCOL
    assert stale_calls and fresh_calls
    assert discover.call_count == 2
    assert client._wake_sender is fresh_sender


def test_winmm_wake_sender_self_heals_after_hotplug_renumbering_and_serializes(monkeypatch):
    if sys.platform != "win32":
        pytest.skip("Windows WinMM test")

    port_list = ["USB Keyboard", "fLMCP Bridge"]
    opened_ids: list[int] = []
    in_flight = [0]
    overlap_detected = [False]
    fail_once = [False]

    def get_caps(output_id, caps, _size):
        caps._obj.szPname = port_list[output_id]
        return 0

    def open_port(_handle, output_id, *_):
        in_flight[0] += 1
        if in_flight[0] > 1:
            overlap_detected[0] = True
        opened_ids.append(output_id)
        if fail_once[0]:
            fail_once[0] = False
            in_flight[0] -= 1
            return 4  # MMSYSERR_ALLOCATED
        return 0

    def send_msg(_handle, _data):
        time.sleep(0.002)
        return 0

    def close_port(_handle):
        in_flight[0] -= 1
        return 0

    fake_winmm = SimpleNamespace(
        midiOutGetNumDevs=lambda: len(port_list),
        midiOutGetDevCapsW=get_caps,
        midiOutOpen=open_port,
        midiOutShortMsg=send_msg,
        midiOutClose=close_port,
    )
    monkeypatch.setattr(ctypes, "WinDLL", lambda _name: fake_winmm)
    monkeypatch.delenv("FLMCP_MIDI_PORT", raising=False)

    sender = midi_wake.find_wake_sender()
    assert isinstance(sender, midi_wake._WinMMWakeSender)
    assert sender.output_id == 1
    assert sender() is True
    assert opened_ids[-1] == 1

    # Simulate USB keyboard unplugged: fLMCP Bridge shifts to ID 0 and ID 1 becomes GS Synth.
    port_list[:] = ["fLMCP Bridge", "Microsoft GS Wavetable Synth"]
    assert sender() is True
    assert sender.output_id == 0
    assert opened_ids[-1] == 0  # never sent a stray wake to GS Synth at ID 1!

    # Simulate transient open failure + renumbering during retry.
    fail_once[0] = True
    port_list[:] = ["Other MIDI", "USB Controller", "fLMCP Bridge"]
    assert sender() is True
    assert sender.output_id == 2

    # Concurrent sends from 6 threads must serialize with zero overlap.
    results = []
    threads = [threading.Thread(target=lambda: results.append(sender())) for _ in range(6)]
    for t in threads:
        t.start()
    for t in threads:
        t.join(timeout=2.0)
    assert results == [True] * 6
    assert overlap_detected[0] is False


def test_bridge_client_close_clears_pump_limits_and_process_lock_seeks_zero(tmp_path, monkeypatch):
    client = BridgeClient(bridge_dir=tmp_path)
    client._pump_until = time.monotonic() + 30.0
    client._pump_limit = time.monotonic() + 60.0
    client.close()
    assert client._pump_until == 0.0
    assert client._pump_limit == 0.0

    # Verify _process_lock works cleanly even on a non-empty lock file (seek(0) before locking).
    lock_path = tmp_path / protocol.LOCK_NAME
    lock_path.write_bytes(b"existing-bytes-at-offset-zero")
    with bridge_client._process_lock(lock_path, time.monotonic() + 1.0):
        assert lock_path.exists()
    # Second acquisition after release must also succeed immediately.
    with bridge_client._process_lock(lock_path, time.monotonic() + 1.0):
        assert lock_path.exists()


# ===========================================================================
# 2. Self-Healing ComposeWithLLM.pyscript & file_bridge.py (P0)
# ===========================================================================


@pytest.fixture
def pyscript_env(tmp_path, monkeypatch):
    class Note:
        velocity = release = pan = fcut = fres = 0.5
        muted = selected = porta = slide = False
        color = pitchofs = 0

        def clone(self):
            return copy.copy(self)

    class Score:
        PPQ, tsnum, tsden = 96, 4, 4
        noteCount = property(lambda self: len(self.notes))

        def __init__(self):
            self.notes: list[Note] = []

        def getNote(self, idx):
            return self.notes[idx]

        def deleteNote(self, idx):
            self.notes.pop(idx)

        def addNote(self, note):
            self.notes.append(note)

    score = Score()
    monkeypatch.setitem(sys.modules, "flpianoroll", SimpleNamespace(score=score, Note=Note))
    installed = tmp_path / PYSCRIPT_PATH.name
    installed.write_bytes(PYSCRIPT_PATH.read_bytes())
    monkeypatch.setitem(file_bridge.__dict__, "PR_DIR", tmp_path)
    monkeypatch.setitem(file_bridge.__dict__, "REQUEST_FILE", tmp_path / "fLMCP_request.json")
    monkeypatch.setitem(file_bridge.__dict__, "STATE_FILE", tmp_path / "fLMCP_state.json")
    script = runpy.run_path(str(installed))
    return score, Note, script, tmp_path


@pytest.mark.parametrize("corrupt_payload", ["", "   \n", "{truncated", "12345", '{"actions": "bad"}'])
def test_pyscript_self_heals_corrupt_or_zero_byte_request_queue(pyscript_env, corrupt_payload):
    _score, _Note, script, tmp_path = pyscript_env
    req_path = tmp_path / "fLMCP_request.json"
    state_path = tmp_path / "fLMCP_state.json"
    req_path.write_text(corrupt_payload, encoding="utf-8")

    script["apply"]()

    # Queue must be reset back to "[]" so future calls are never wedged.
    assert json.loads(req_path.read_text(encoding="utf-8")) == []
    state = json.loads(state_path.read_text(encoding="utf-8"))
    assert state["applied_count"] == 0
    assert state["errors"] and isinstance(state["errors"][0]["error"], str)

    # Subsequent valid request executes cleanly.
    req_path.write_text(
        json.dumps({"request_id": "ok-1", "actions": [{"action": "add_notes", "notes": [{"midi": 60}]}]}),
        encoding="utf-8",
    )
    script["apply"]()
    state2 = json.loads(state_path.read_text(encoding="utf-8"))
    assert state2["request_id"] == "ok-1"
    assert state2["errors"] == []
    assert state2["applied_count"] == 1
    assert len(state2["notes"]) == 1


def test_pyscript_clamps_times_rounds_quantize_propagates_applied_count_and_handles_none_filters(pyscript_env):
    score, _Note, script, tmp_path = pyscript_env
    req_path = tmp_path / "fLMCP_request.json"
    state_path = tmp_path / "fLMCP_state.json"

    # 1. _add_chord clamps negative time/offset >= 0 and propagates applied_count.
    req_path.write_text(
        json.dumps({
            "request_id": "c1",
            "actions": [{
                "action": "add_chord",
                "time": 0.0,
                "duration": 1.0,
                "notes": [{"midi": 60, "offset": -5.0}, {"midi": 64, "offset": 0.25}],
            }],
        }),
        encoding="utf-8",
    )
    script["apply"]()
    s1 = json.loads(state_path.read_text(encoding="utf-8"))
    assert s1["applied_count"] == 2
    assert score.notes[0].time == 0
    assert score.notes[1].time == 24

    # 2. _duplicate clamps negative destination time >= 0 and propagates applied_count.
    req_path.write_text(
        json.dumps({
            "request_id": "c2",
            "actions": [{"action": "duplicate", "source_time": 0.0, "length": 1.0, "dest_time": -4.0}],
        }),
        encoding="utf-8",
    )
    script["apply"]()
    s2 = json.loads(state_path.read_text(encoding="utf-8"))
    assert s2["applied_count"] == 2
    assert all(n.time >= 0 for n in score.notes)

    # 3. _quantize uses round(ppq * grid_q) (e.g. 96 * (1/6) == 16, not int(15.999...)==15) & propagates count.
    score.notes[1].time = 18  # snaps to 16 on 1/6-quarter (16-tick) grid
    req_path.write_text(
        json.dumps({
            "request_id": "c3",
            "actions": [{"action": "quantize", "grid": 1.0 / 6.0, "strength": 1.0}],
        }),
        encoding="utf-8",
    )
    script["apply"]()
    s3 = json.loads(state_path.read_text(encoding="utf-8"))
    assert score.notes[1].time == 16
    assert s3["applied_count"] >= 1

    # 4. _edit_notes handles explicit None values in filters & updates cleanly and propagates applied_count.
    req_path.write_text(
        json.dumps({
            "request_id": "c4",
            "actions": [{
                "action": "edit_notes",
                "filters": {
                    "midi": None,
                    "midi_min": None,
                    "midi_max": None,
                    "color": None,
                    "start_bars": None,
                    "end_bars": None,
                    "matches": None,
                },
                "updates": {"color": 5, "velocity_delta": None, "transpose": None},
            }],
        }),
        encoding="utf-8",
    )
    script["apply"]()
    s4 = json.loads(state_path.read_text(encoding="utf-8"))
    assert s4["errors"] == []
    assert s4["applied_count"] == len(score.notes)
    assert all(n.color == 5 for n in score.notes)

    # 5. _delete_notes propagates applied_count.
    req_path.write_text(
        json.dumps({
            "request_id": "c5",
            "actions": [{"action": "delete_notes", "notes": [{"midi": 64, "time": 16 / 96.0}]}],
        }),
        encoding="utf-8",
    )
    script["apply"]()
    s5 = json.loads(state_path.read_text(encoding="utf-8"))
    assert s5["applied_count"] >= 1


def test_pyscript_script_dir_skips_oserror_in_sys_path(pyscript_env, monkeypatch):
    _score, _Note, script, tmp_path = pyscript_env
    monkeypatch.delenv("FLMCP_PIANO_ROLL_DIR", raising=False)
    monkeypatch.delenv("FLMCP_USER_DATA_DIR", raising=False)
    script.pop("__file__", None)

    real_abspath = os.path.abspath

    def flaky_abspath(entry):
        if entry == "BAD_PATH_ENTRY":
            raise OSError("bad path")
        return real_abspath(entry)

    monkeypatch.setattr(os.path, "abspath", flaky_abspath)
    monkeypatch.setattr(sys, "path", [str(tmp_path), "BAD_PATH_ENTRY"])
    assert Path(script["_script_dir"]()) == tmp_path


@pytest.mark.parametrize("raw_bytes", [b"", b"   ", b"{bad json", b"\xff\xfe", b"42"])
def test_file_bridge_has_pending_request_clears_corrupt_files(tmp_path, caplog, raw_bytes):
    req = tmp_path / "fLMCP_request.json"
    req.write_bytes(raw_bytes)
    with caplog.at_level("WARNING", logger="fl_studio_mcp.file_bridge"):
        assert file_bridge._has_pending_request(req) is False
    assert json.loads(req.read_text(encoding="utf-8")) == []
    assert caplog.records


# ===========================================================================
# 3. FL 2024 (API 33) Full Handler Sweep + Live Bridge Bug Fixes (P0/P1)
# ===========================================================================


def _build_fl2024_api33_env(tmp_path: Path) -> dict[str, Any]:
    """Build strict FL Studio 2024 (API 33) mock modules omitting ALL post-API-33 APIs
    plus trackCount / isTrackSlotsEnabled / enableTrackSlots / clonePattern /
    launchAudioEditor / getParamValueString / REC_Plug_* / focusEditor."""
    state = {
        "playing": 0,
        "recording": 0,
        "loop_mode": 0,
        "tempo": 130_000,
        "pattern": 1,
        "channel_names": {0: "Kick", 1: "Lead"},
        "channel_colors": {0: 0x112233, 1: 0x445566},
        "channel_fx": {0: 1, 1: 2},
        "mixer_names": {0: "Master", 1: "Insert 1", 2: "Insert 2"},
        "mixer_vols": {0: 0.8, 1: 0.8, 2: 0.8},
        "mixer_pans": {0: 0.0, 1: 0.0, 2: 0.0},
        "mixer_sep": {0: 0.0, 1: 0.0, 2: 0.0},
        "mixer_muted": {0: 0, 1: 0, 2: 0},
        "mixer_solo": {0: 0, 1: 0, 2: 0},
        "mixer_armed": {0: 0, 1: 0, 2: 0},
        "mixer_colors": {0: 0x636C71, 1: 0x636C71, 2: 0x636C71},
        "pl_names": {1: "Track 1", 2: "Track 2"},
        "pl_colors": {1: 0x112233, 2: 0x445566},
        "pl_muted": {1: 0, 2: 0},
        "pl_solo": {1: 0, 2: 0},
        "snap": 8,
    }

    fake_midi = SimpleNamespace(
        REC_Chan_PianoRoll=47,
        EE_PR=1,
        REC_Tempo=1,
        REC_Control=2,
        REC_UpdateValue=1,
        REC_UpdateControl=16,
        FromMIDI_Max=65536,
        PEAK_L=0,
        PEAK_R=1,
        widMixer=0,
        widChannelRack=1,
        widPlaylist=2,
        widPianoRoll=3,
        widBrowser=4,
        widPluginEffect=6,
        widPluginGenerator=7,
        FPT_TapTempo=106,
        FPT_Metronome=110,
        FPT_CountDown=115,
        FPT_Jog=48,
        FPT_Save=92,
        FPT_SaveNew=93,
        FPT_Left=42,
        FPT_Right=43,
        FPT_StepEdit=114,
        # Intentionally OMIT: REC_Plug_Mute, REC_Plug_MixLevel, FPT_Overdub, PAD_*, EETool_*
    )

    fake_general = SimpleNamespace(
        getVersion=lambda: 33,
        getRecPPQ=lambda: 96,
        getRecPPB=lambda: 384,
        processRECEvent=lambda *_a: 0,
        undoUp=lambda: None,
        undoDown=lambda: None,
        getUndoHistoryCount=lambda: 5,
        getUndoHistoryPos=lambda: 5,
        getUndoHistoryLast=lambda: 5,
        getUndoLevelHint=lambda: "Edit",
        saveUndo=lambda *_a: None,
        # Intentionally OMIT: getChangedFlag, getNumerator, getDenominator,
        # setNumerator, setDenominator, getProjectTitle/Author/Genre
    )

    fake_transport = SimpleNamespace(
        isPlaying=lambda: state["playing"],
        isRecording=lambda: state["recording"],
        start=lambda: state.__setitem__("playing", 1 - state["playing"]),
        stop=lambda: state.__setitem__("playing", 0),
        record=lambda: state.__setitem__("recording", 1 - state["recording"]),
        getSongPos=lambda mode=2: 0,
        setSongPos=lambda pos, mode=3: None,
        getSongLength=lambda mode=2: 1536,
        getLoopMode=lambda: state["loop_mode"],
        setLoopMode=lambda: state.__setitem__("loop_mode", 1 - state["loop_mode"]),
        setPlaybackSpeed=lambda speed: None,
        globalTransport=lambda cmd, val: None,
        getSongPosHint=lambda: "1:01:00",
    )

    fake_patterns = SimpleNamespace(
        patternMax=lambda: 999,
        patternCount=lambda: 2,
        patternNumber=lambda: state["pattern"],
        getPatternName=lambda i: f"Pattern {i}",
        setPatternName=lambda i, n: None,
        getPatternColor=lambda i: 0x334455,
        setPatternColor=lambda i, c: None,
        getPatternLength=lambda i: 16,
        isPatternDefault=lambda i: i > 2,
        jumpToPattern=lambda i: state.__setitem__("pattern", i),
        # Intentionally OMIT: clonePattern, setPatternLength, clearPattern, movePattern, duplicatePatternData
    )

    # Pre-API-33 2-arg setChannelName/setChannelColor/setTargetFxTrack to exercise fallback too!
    def _set_ch_name_2arg(idx, name):
        state["channel_names"][idx] = name

    def _set_ch_color_2arg(idx, col):
        state["channel_colors"][idx] = col

    def _set_target_fx_2arg(idx, tr):
        state["channel_fx"][idx] = tr

    fake_channels = SimpleNamespace(
        getRecEventId=lambda idx, use_global=False: idx << 16,
        channelCount=lambda global_count=False: 2,
        getChannelIndex=lambda i: i,
        selectedChannel=lambda canBeNone=False, offset=0, indexGlobal=False: 0,
        selectOneChannel=lambda idx, ug=False: None,
        selectChannel=lambda idx, val=1, ug=False: None,
        getChannelName=lambda i, ug=False: state["channel_names"].get(i, f"Ch {i}"),
        setChannelName=_set_ch_name_2arg,
        getChannelColor=lambda i, ug=False: state["channel_colors"].get(i, 0x112233),
        setChannelColor=_set_ch_color_2arg,
        getChannelVolume=lambda i, mode=False, ug=False: 0.0 if mode else 0.78,
        setChannelVolume=lambda i, v, pm=0, ug=False: None,
        getChannelPan=lambda i, ug=False: 0.0,
        setChannelPan=lambda i, v, pm=0, ug=False: None,
        getChannelPitch=lambda i, mode=0, ug=False: 0.0,
        setChannelPitch=lambda i, v, mode=0, pm=0, ug=False: None,
        isChannelMuted=lambda i, ug=False: 0,
        muteChannel=lambda i, v=-1, ug=False: None,
        isChannelSolo=lambda i, ug=False: 0,
        soloChannel=lambda i, ug=False: None,
        isChannelSelected=lambda i, ug=False: 1 if i == 0 else 0,
        getTargetFxTrack=lambda i, ug=False: state["channel_fx"].get(i, 0),
        setTargetFxTrack=_set_target_fx_2arg,
        getChannelType=lambda i, ug=False: 2,
        midiNoteOn=lambda idx, note, vel, ch=-1: None,
        getGridBit=lambda idx, pos, ug=False: 0,
        setGridBit=lambda idx, pos, val, ug=False: None,
        quickQuantize=lambda idx, start_only=1, ug=False: None,
        showEditor=lambda idx, val=-1, ug=False: None,
        # Intentionally OMIT: getSwing, setSwing, fillEachNSteps, getCurrentStepParam,
        # setStepParameterByIndex, rerollLoopStarter*
    )

    fake_mixer = SimpleNamespace(
        # Intentionally OMIT: trackCount, getTrackCount, isTrackSlotsEnabled, enableTrackSlots,
        # getSlotCount, getPluginMixLevel, setPluginMixLevel, getRouteToLevel, setRouteToLevel,
        # getEqBandCount, getEqGain, getEqFrequency, getEqBandwidth, setEq*, focusEditor
        getCurrentTempo=lambda: state["tempo"],
        getTrackName=lambda tr: state["mixer_names"].get(tr, f"Insert {tr}"),
        setTrackName=lambda tr, n: state["mixer_names"].__setitem__(tr, n),
        getTrackVolume=lambda tr, mode=0: 0.0 if mode else state["mixer_vols"].get(tr, 0.8),
        setTrackVolume=lambda tr, v: state["mixer_vols"].__setitem__(tr, v),
        getTrackPan=lambda tr: state["mixer_pans"].get(tr, 0.0),
        setTrackPan=lambda tr, v: state["mixer_pans"].__setitem__(tr, v),
        getTrackStereoSep=lambda tr: state["mixer_sep"].get(tr, 0.0),
        setTrackStereoSep=lambda tr, v: state["mixer_sep"].__setitem__(tr, v),
        isTrackMuted=lambda tr: state["mixer_muted"].get(tr, 0),
        muteTrack=lambda tr, v=-1: state["mixer_muted"].__setitem__(tr, 1 if v == 1 else 0),
        isTrackSolo=lambda tr: state["mixer_solo"].get(tr, 0),
        soloTrack=lambda tr, v=-1, m=3: state["mixer_solo"].__setitem__(tr, 1 if v == 1 else 0),
        isTrackArmed=lambda tr: state["mixer_armed"].get(tr, 0),
        armTrack=lambda tr: state["mixer_armed"].__setitem__(tr, 1 - state["mixer_armed"].get(tr, 0)),
        getTrackColor=lambda tr: state["mixer_colors"].get(tr, 0x636C71),
        setTrackColor=lambda tr, c: state["mixer_colors"].__setitem__(tr, c),
        getTrackPluginId=lambda tr, s: 1000 * tr + s,
        getTrackPeaks=lambda tr, m: 0.0,
        setRouteTo=lambda src, dst, en, upd=False: None,
        afterRoutingChanged=lambda: None,
        getRouteSendActive=lambda src, dst: 1 if (src > 0 and dst == 0) else 0,
        setActiveTrack=lambda tr: None,
    )

    fake_plugins = SimpleNamespace(
        isValid=lambda idx, slot=-1, ug=False: 1 if (idx in (0, 1) and slot in (-1, 0)) else 0,
        getPluginName=lambda idx, slot=-1, uf=0, ug=False: "3x Osc" if ug else "Fruity Limiter",
        getParamCount=lambda idx, slot=-1, ug=False: 4,
        getParamName=lambda pid, idx, slot=-1, ug=False: f"Param {pid}",
        getParamValue=lambda pid, idx, slot=-1, ug=False: 0.5,
        setParamValue=lambda val, pid, idx, slot=-1, pm=0, ug=False: None,
        getPresetCount=lambda idx, slot=-1, ug=False: 3,
        nextPreset=lambda idx, slot=-1, ug=False: None,
        prevPreset=lambda idx, slot=-1, ug=False: None,
        # Intentionally OMIT: getParamValueString, getPadInfo, setPreset
    )

    fake_playlist = SimpleNamespace(
        trackCount=lambda: 50,
        getTrackName=lambda i: state["pl_names"].get(i, ""),
        setTrackName=lambda i, n: state["pl_names"].__setitem__(i, n),
        getTrackColor=lambda i: state["pl_colors"].get(i, 0),
        setTrackColor=lambda i, c: state["pl_colors"].__setitem__(i, c),
        isTrackMuted=lambda i: state["pl_muted"].get(i, 0),
        muteTrack=lambda i, v=-1: state["pl_muted"].__setitem__(i, 1 if v == 1 else 0),
        isTrackSolo=lambda i: state["pl_solo"].get(i, 0),
        soloTrack=lambda i, v=-1: state["pl_solo"].__setitem__(i, 1 if v == 1 else 0),
        refreshLiveClips=lambda idx: None,
        # Intentionally OMIT: selectTool, getTrackHeight
    )

    fake_arrangement = SimpleNamespace(
        selectionStart=lambda: 0,
        selectionEnd=lambda: 0,
        getMarkerName=lambda i: "Intro" if i == 0 else "",
        addAutoTimeMarker=lambda ticks, name: None,
        jumpToMarker=lambda d, sel=False: None,
        # Intentionally OMIT: selectionSet, selectionClear, selectionIsActive
    )

    fake_ui = SimpleNamespace(
        getVersion=lambda: "FL Studio 24.1.2",
        getFocused=lambda wid: 1 if wid == 2 else 0,
        setFocused=lambda wid: None,
        showWindow=lambda wid: None,
        openEventEditor=lambda event_id, mode: None,
        hideWindow=lambda wid: None,
        setHintMsg=lambda msg: None,
        getFocusedFormID=lambda: 2,
        getFocusedFormCaption=lambda: "Playlist",
        isInPopupMenu=lambda: 0,
        getSnapMode=lambda: state["snap"],
        setSnapMode=lambda m: state.__setitem__("snap", m),
        navigateBrowser=lambda d, s=False: "Packs",
        navigateBrowserTabs=lambda d: "All",
        getFocusedNodeCaption=lambda: "Kick.wav",
        getFocusedNodeFileType=lambda: 7,
        selectBrowserMenuItem=lambda: None,
        previewBrowserMenuItem=lambda: None,
        # Intentionally OMIT: launchAudioEditor, showPicker, toggleBrowserNode,
        # isMetronomeEnabled, isPrecountEnabled, isStartOnInputEnabled, isLoopRecEnabled, getStepEditMode
    )

    fake_device = SimpleNamespace(getLinkedValue=lambda _ev: 1.0)

    return {
        "midi": fake_midi,
        "general": fake_general,
        "transport": fake_transport,
        "patterns": fake_patterns,
        "channels": fake_channels,
        "mixer": fake_mixer,
        "plugins": fake_plugins,
        "playlist": fake_playlist,
        "arrangement": fake_arrangement,
        "ui": fake_ui,
        "device": fake_device,
    }


def test_full_fl2024_api33_sweep_over_all_bridge_handlers_zero_exceptions(tmp_path, monkeypatch):
    """Execute EVERY SINGLE handler in `bridge._HANDLERS` against strict FL 2024 (API 33) fakes
    missing all FL 2025/2026 & optional attributes, asserting 0 unhandled exceptions."""
    bridge = _load_bridge("flmcp_mp4_fl2024_sweep")
    env = _build_fl2024_api33_env(tmp_path)
    for mod_name, fake in env.items():
        monkeypatch.setattr(bridge, mod_name, fake)
    pr_dir = tmp_path / "Piano roll scripts"
    pr_dir.mkdir(parents=True)
    monkeypatch.setattr(bridge, "PR_REQUEST", pr_dir / "fLMCP_request.json")
    monkeypatch.setattr(bridge, "PR_STATE", pr_dir / "fLMCP_state.json")
    monkeypatch.setattr(bridge, "LOG_FILE", tmp_path / "fLMCP_log.txt")
    monkeypatch.setattr(bridge, "HEARTBEAT_FILE", tmp_path / "mcp_heartbeat.json")

    sample_params: dict[str, dict[str, Any]] = {
        "meta.introspect": {"modules": ["general", "mixer"]},
        "transport.setPosition": {"position": 2, "unit": "bars"},
        "transport.setLoopMode": {"mode": "song"},
        "transport.setPlaybackSpeed": {"speed": 1.0},
        "transport.setTempo": {"bpm": 124.0},
        "transport.setTimeSignature": {"numerator": 4, "denominator": 4},
        "transport.setRecordingOptions": {"metronome": True, "toggle_overdub": True},
        "transport.jog": {"steps": 1},
        "transport.stepEdit": {"enabled": True, "passthrough_notes": True},
        "patterns.select": {"index": 1},
        "patterns.create": {"name": "Hook"},
        "patterns.rename": {"index": 1, "name": "Intro"},
        "patterns.setColor": {"index": 1, "color": "#FF4400"},
        "patterns.delete": {"index": 2},
        "patterns.clone": {"index": 1},
        "patterns.setLength": {"index": 1, "bars": 2},
        "patterns.move": {"direction": 1},
        "patterns.duplicateData": {"index": 1},
        "patterns.clear": {"index": 1},
        "patterns.findByName": {"name": "Pattern 1"},
        "channels.setSwing": {"amount": 0.3},
        "channels.rerollLoopStarter": {"index": 0, "target": "loop"},
        "channels.info": {"index": 0},
        "channels.select": {"index": 0},
        "channels.setVolume": {"index": 0, "volume": 0.75},
        "channels.setPan": {"index": 0, "pan": 0.1},
        "channels.setPitch": {"index": 0, "semitones": 2},
        "channels.mute": {"index": 0, "muted": False},
        "channels.solo": {"index": 0, "solo": False},
        "channels.setName": {"index": 0, "name": "Sub"},
        "channels.setColor": {"index": 0, "color": "#00AAFF"},
        "channels.routeToMixer": {"index": 0, "mixer_track": 1},
        "channels.triggerNote": {"index": 0, "note": 60, "velocity": 90},
        "channels.getStepParams": {"index": 0, "step": 0},
        "channels.setStepParam": {"index": 0, "step": 0, "param": "velocity", "value": 100},
        "channels.fillEachNSteps": {"index": 0, "interval": 4},
        "channels.getGridBit": {"index": 0, "position": 0},
        "channels.setGridBit": {"index": 0, "position": 0, "value": True},
        "channels.getStepSequence": {"index": 0},
        "channels.setStepSequence": {"index": 0, "steps": [1, 0, 1, 0]},
        "channels.clearStepSequence": {"index": 0},
        "channels.quickQuantize": {"index": 0},
        "mixer.trackInfo": {"track": 1},
        "mixer.allTracks": {"include_empty": False, "layout": True},
        "mixer.setVolume": {"track": 1, "volume": 0.75},
        "mixer.setPan": {"track": 1, "pan": 0.0},
        "mixer.mute": {"track": 1, "muted": False},
        "mixer.solo": {"track": 1, "solo": False},
        "mixer.arm": {"track": 1, "armed": False},
        "mixer.setName": {"track": 1, "name": "Drums"},
        "mixer.setColor": {"track": 1, "color": "cyan"},
        "mixer.colorValue": {"color": "cyan"},
        "mixer.setStereoSep": {"track": 1, "separation": 0.2},
        "mixer.setSendLevel": {"src_track": 1, "dst_track": 0, "level": 0.8},
        "mixer.route": {"src_track": 1, "dst_track": 0, "enabled": True},
        "mixer.slotCount": {"track": 1},
        "mixer.fxSlots": {"track": 1},
        "mixer.setSlot": {"track": 1, "slot": 0, "enabled": False},
        "mixer.setSlotMix": {"track": 1, "slot": 0, "mix": 0.5},
        "mixer.setSlotsEnabled": {"track": 1, "enabled": True},
        "mixer.loadEffect": {"track": 1, "preset": str(tmp_path / "Limiter.fst")},
        "mixer.peaks": {"track": 0},
        "mixer.checkpointTrack": {"track": 1},
        "mixer.setVolumeDb": {"track": 1, "db": -3.0},
        "mixer.select": {"track": 1},
        "mixer.getEQ": {"track": 1},
        "mixer.setEQBand": {"track": 1, "band": 0, "gain": 0.5},
        "mixer.linkChannelToTrack": {"channel": 0, "track": 2, "select": True, "mode": "replace"},
        "plugins.fpcPads": {"index": 0},
        "plugins.isValid": {"index": 0},
        "plugins.name": {"index": 0},
        "plugins.paramCount": {"index": 0},
        "plugins.params": {"index": 0},
        "plugins.getParam": {"index": 0, "param": 0},
        "plugins.setParam": {"index": 0, "param": 0, "value": 0.4},
        "plugins.setParamValue": {"index": 0, "param": 0, "target": "-6 dB"},
        "plugins.findParam": {"index": 0, "name_contains": "Param"},
        "plugins.presetCount": {"index": 0},
        "plugins.nextPreset": {"index": 0},
        "plugins.prevPreset": {"index": 0},
        "plugins.setPreset": {"index": 0, "preset": 1},
        "plugins.showEditor": {"index": 1, "slot": 0, "location": "mixer", "show": True},
        "plugins.listMixerTrack": {"track": 1},
        "playlist.selectTool": {"tool": "pencil"},
        "playlist.trackInfo": {"track": 1},
        "playlist.allTracks": {"include_empty": False},
        "playlist.setTrackName": {"track": 1, "name": "Verse"},
        "playlist.setTrackColor": {"track": 1, "color": "#22CC44"},
        "playlist.muteTrack": {"track": 1, "muted": False},
        "playlist.soloTrack": {"track": 1, "solo": False},
        "playlist.listClips": {"track": 1},
        "playlist.addMarker": {"position_bars": 2, "name": "Chorus"},
        "arrangement.jumpMarker": {"direction": 1},
        "arrangement.setSelection": {"start_bar": 1, "end_bar": 5},
        "automation.recordTempo": {"points": [{"time_bars": 0, "bpm": 120}]},
        "automation.recordChannelVolume": {"channel": 0, "points": [{"time_bars": 0, "value": 0.6}]},
        "automation.recordChannelPan": {"channel": 0, "points": [{"time_bars": 0, "value": 0.1}]},
        "automation.recordMixerVolume": {"track": 1, "points": [{"time_bars": 0, "value": 0.7}]},
        "automation.recordPluginParam": {"channel": 0, "param": 0, "points": [{"time_bars": 0, "value": 0.5}]},
        "project.saveUndo": {"name": "checkpoint"},
        "ui.showWindow": {"name": "mixer"},
        "ui.hideWindow": {"name": "mixer"},
        "ui.hint": {"message": "hello"},
        "ui.showPicker": {"mode": "plugin"},
        "ui.openPianoRoll": {"channel": 0, "pattern": 1},
        "ui.scrollToChannel": {"channel": 0},
        "ui.browserNavigate": {"direction": 1, "tab": 1},
        "ui.browserSelect": {"action": "toggle"},
        "ui.snapMode": {"mode": "beat"},
        "pianoroll.addNotes": {"channel": 0, "notes": [{"midi": 60, "time": 0, "duration": 1}]},
        "pianoroll.addChord": {"channel": 0, "midi_notes": [60, 64, 67]},
        "pianoroll.addArpeggio": {"channel": 0, "midi_notes": [60, 64, 67]},
        "pianoroll.deleteNotes": {"channel": 0, "notes": [{"midi": 60, "time_bars": 0}]},
        "pianoroll.clear": {"channel": 0},
        "pianoroll.read": {"channel": 0},
        "pianoroll.quantize": {"channel": 0, "grid_bars": 0.25},
        "pianoroll.transpose": {"channel": 0, "semitones": 2},
        "pianoroll.humanize": {"channel": 0},
        "pianoroll.duplicate": {"channel": 0, "source_time_bars": 0, "length_bars": 1, "dest_time_bars": 2},
    }

    failures: list[str] = []
    results: dict[str, dict[str, Any]] = {}
    for action in sorted(bridge._HANDLERS):
        params = sample_params.get(action, {})
        try:
            res = bridge._execute(action, params)
            assert isinstance(res, dict), f"{action} returned non-dict: {res!r}"
            json.dumps(res)  # Must be strictly JSON-serializable.
            results[action] = res
        except Exception as exc:
            failures.append(f"{action}: {type(exc).__name__}: {exc}")

    assert failures == [], "Unhandled FL 2024 API 33 exceptions:\n" + "\n".join(failures)
    assert len(results) == len(bridge._HANDLERS) and len(results) >= 150

    # Confirm specific missing APIs returned structured unsupported dicts (ok=False + hint).
    for gated_action in (
        "patterns.clone",
        "mixer.setSlotsEnabled",
        "mixer.loadEffect",
        "mixer.setSlot",
        "mixer.setSlotMix",
        "transport.setRecordingOptions",
        "plugins.setParamValue",
        "plugins.showEditor",
    ):
        assert results[gated_action].get("ok") is False, f"{gated_action} should degrade: {results[gated_action]}"
        assert results[gated_action].get("hint"), f"{gated_action} missing hint: {results[gated_action]}"

    # Fallback mixer count & slots_enabled.
    assert results["mixer.count"]["count"] == 127
    assert results["mixer.fxSlots"]["slots_enabled"] is None
    # project.version returns ui.getVersion() + integer api_version, NEVER "0.0.33".
    assert results["project.version"]["fl_version"] == "FL Studio 24.1.2"
    assert results["project.version"]["api_version"] == 33
    assert results["project.version"]["version"] == "FL Studio 24.1.2"


def test_bridge_live_bugs_channels_playlist_mixer_link_plugins_transport_automation(tmp_path, monkeypatch):
    bridge = _load_bridge("flmcp_mp4_live_bugs")
    env = _build_fl2024_api33_env(tmp_path)
    for mod_name, fake in env.items():
        monkeypatch.setattr(bridge, mod_name, fake)

    # 1. channels.setName & channels.setColor: pass useGlobalIndex=True and fallback in filtered groups.
    group = [1, 3]
    names = {i: f"Ch {i}" for i in range(5)}
    colors = {i: 0 for i in range(5)}
    name_calls = []
    color_calls = []

    def set_name_3arg(idx, name, use_global=False):
        name_calls.append((idx, name, use_global))
        names[idx if use_global else group[idx]] = name

    def set_color_3arg(idx, col, use_global=False):
        color_calls.append((idx, col, use_global))
        colors[idx if use_global else group[idx]] = col

    monkeypatch.setattr(bridge.channels, "channelCount", lambda g=False: 5 if g else len(group))
    monkeypatch.setattr(bridge.channels, "getChannelIndex", group.__getitem__)
    monkeypatch.setattr(bridge.channels, "getChannelName", lambda i, ug=False: names[i if ug else group[i]])
    monkeypatch.setattr(bridge.channels, "getChannelColor", lambda i, ug=False: colors[i if ug else group[i]])
    monkeypatch.setattr(bridge.channels, "setChannelName", set_name_3arg)
    monkeypatch.setattr(bridge.channels, "setChannelColor", set_color_3arg)

    bridge._execute("channels.setName", {"index": 1, "name": "Bass"})
    bridge._execute("channels.setColor", {"index": 1, "color": "#112233"})
    assert name_calls == [(1, "Bass", True)]
    assert color_calls == [(1, 0x112233, True)]
    assert names[1] == "Bass" and names[3] == "Ch 3"  # global index 1 mutated, NOT group-relative index 3!

    # Pre-API-33 2-arg fallback resolves global index 3 -> group-relative index 1 cleanly.
    old_name_calls = []
    monkeypatch.setattr(bridge.channels, "setChannelName", lambda i, n: old_name_calls.append((i, n)))
    bridge._execute("channels.setName", {"index": 3, "name": "Pad"})
    assert old_name_calls == [(1, "Pad")]
    with pytest.raises(ValueError, match="group containing the target"):
        bridge._execute("channels.setName", {"index": 2, "name": "Hidden"})

    # 2. playlist.allTracks is 1-based and playlist.trackInfo enforces 1..trackCount().
    seen_pl_indices = []
    monkeypatch.setattr(bridge.playlist, "trackCount", lambda: 3)
    monkeypatch.setattr(
        bridge.playlist,
        "getTrackName",
        lambda i: seen_pl_indices.append(i) or f"PL {i}",
    )
    all_pl = bridge._execute("playlist.allTracks", {"include_empty": True})
    assert [t["index"] for t in all_pl["tracks"]] == [1, 2, 3]
    assert 0 not in seen_pl_indices
    with pytest.raises(ValueError, match="1-3"):
        bridge._execute("playlist.trackInfo", {"track": 0})
    with pytest.raises(ValueError, match="1-3"):
        bridge._execute("playlist.trackInfo", {"track": 4})

    # 3. patterns.clone handles empty _used_patterns() without IndexError.
    monkeypatch.setattr(bridge.patterns, "clonePattern", lambda src: None, raising=False)
    monkeypatch.setattr(bridge.patterns, "isPatternDefault", lambda _i: True)
    cloned = bridge._execute("patterns.clone", {"index": 1})
    assert cloned["source_index"] == 1 and cloned["new_index"] == 1

    # 4. mixer.linkChannelToTrack validates bounds, routes globally (not group-relative linkChannelToTrack),
    # and accepts both select and mode.
    fx_calls = []
    selected_tracks = []
    monkeypatch.setattr(
        bridge.mixer,
        "linkChannelToTrack",
        lambda *_a: (_ for _ in ()).throw(AssertionError("group-relative mixer.linkChannelToTrack must not be used")),
        raising=False,
    )
    monkeypatch.setattr(bridge.channels, "setTargetFxTrack", lambda idx, tr, ug=False: fx_calls.append((idx, tr, ug)))
    monkeypatch.setattr(bridge.mixer, "setActiveTrack", selected_tracks.append)
    linked = bridge._execute("mixer.linkChannelToTrack", {"channel": 4, "track": 3, "select": True, "mode": "replace"})
    assert linked == {"channel": 4, "track": 3, "selected": True, "mode": "replace"}
    assert fx_calls == [(4, 3, True)]
    assert selected_tracks == [3]
    with pytest.raises(ValueError, match="channel index 5 out of range"):
        bridge._execute("mixer.linkChannelToTrack", {"channel": 5, "track": 1})

    # Verify tools/mixer/_core.py::mixer_link_to_channel forwards both mode and select cleanly.
    reg = Registrar()
    fake_client = SimpleNamespace(call=Mock(return_value={"channel": 1, "track": 2, "selected": True}))
    monkeypatch.setattr(mixer_tools, "get_client", lambda: fake_client)
    mixer_tools.register(reg)
    reg.tools["mixer_link_to_channel"](channel=1, track=2, mode="replace", select=True)
    fake_client.call.assert_called_once_with(
        "mixer.linkChannelToTrack", channel=1, track=2, mode="replace", select=True
    )

    # 5. plugins.showEditor handles location="mixer" via mixer.focusEditor and never calls channels.showEditor.
    ch_show = Mock()
    monkeypatch.setattr(bridge.channels, "showEditor", ch_show)
    focus_calls = []
    monkeypatch.setattr(bridge.mixer, "focusEditor", lambda tr, sl: focus_calls.append((tr, sl)), raising=False)
    monkeypatch.setattr(bridge.plugins, "isValid", lambda idx, sl=-1, ug=False: idx == 1 and sl == 0 and not ug)
    assert bridge._execute("plugins.showEditor", {"index": 1, "slot": 0, "location": "mixer", "show": True}) == {
        "ok": True,
        "location": "mixer",
        "track": 1,
        "slot": 0,
    }
    assert focus_calls == [(1, 0)]
    ch_show.assert_not_called()
    # Empty mixer slot returns ok=False.
    assert bridge._execute("plugins.showEditor", {"index": 1, "slot": 2, "location": "mixer"})["ok"] is False
    # Hiding a mixer FX editor returns structured unsupported.
    assert bridge._execute("plugins.showEditor", {"index": 1, "slot": 0, "location": "mixer", "show": False})["ok"] is False
    ch_show.assert_not_called()

    # 6. transport.record reports expected toggled state even when isRecording() lags in-callback.
    rec_calls = []
    monkeypatch.setattr(bridge.transport, "isRecording", lambda: 0)  # lags at 0 even after record()!
    monkeypatch.setattr(bridge.transport, "record", lambda: rec_calls.append(1))
    assert bridge._execute("transport.record", {})["is_recording"] is True
    monkeypatch.setattr(bridge.transport, "isRecording", lambda: 1)  # lags at 1 when disarming!
    assert bridge._execute("transport.record", {})["is_recording"] is False
    assert len(rec_calls) == 2

    # 7. transport.setPosition & setPlaybackSpeed clamp cleanly and reject NaN.
    pos_calls = []
    speed_calls = []
    monkeypatch.setattr(bridge.transport, "setSongPos", lambda pos, unit: pos_calls.append((pos, unit)))
    monkeypatch.setattr(bridge.transport, "setPlaybackSpeed", lambda sp: speed_calls.append(sp))
    bridge._execute("transport.setPosition", {"position": -10, "unit": "bars"})
    assert pos_calls == [(0.0, 3)]
    assert bridge._execute("transport.setPlaybackSpeed", {"speed": 0.01}) == {"speed": 0.25}
    assert bridge._execute("transport.setPlaybackSpeed", {"speed": 99.0}) == {"speed": 4.0}
    assert speed_calls == [0.25, 4.0]
    with pytest.raises(ValueError):
        bridge._execute("transport.setPosition", {"position": float("nan")})
    with pytest.raises(ValueError):
        bridge._execute("transport.setPlaybackSpeed", {"speed": float("inf")})

    # 8. _seconds_per_bar() and legacy h_pianoroll_* use _beats_per_bar() (e.g. 3/4 -> 3.0).
    monkeypatch.setattr(bridge.mixer, "getCurrentTempo", lambda: 120_000)  # 0.5 s / quarter
    monkeypatch.setattr(bridge.general, "getRecPPQ", lambda: 96)
    monkeypatch.setattr(bridge.general, "getRecPPB", lambda: 288)  # 3/4 meter -> 3 quarters/bar
    assert bridge._seconds_per_bar() == pytest.approx(1.5)
    pr_req = tmp_path / "pr_legacy_req.json"
    monkeypatch.setattr(bridge, "PR_REQUEST", pr_req)
    bridge._execute("pianoroll.addChord", {"channel": 0, "time_bars": 2.0, "duration_bars": 1.0, "midi_notes": [60]})
    bridge._execute("pianoroll.quantize", {"channel": 0, "grid_bars": 0.5})
    bridge._execute("pianoroll.duplicate", {"channel": 0, "source_time_bars": 1, "length_bars": 1, "dest_time_bars": 3})
    staged = json.loads(pr_req.read_text(encoding="utf-8"))
    assert staged[0]["time"] == 6.0 and staged[0]["duration"] == 3.0
    assert staged[1]["grid"] == 1.5
    assert (staged[2]["source_time"], staged[2]["length"], staged[2]["dest_time"]) == (3.0, 3.0, 9.0)

    # 9. _record_prompt_open detects localized modal captions AND form_id == -1 when recording armed.
    monkeypatch.setattr(bridge.ui, "getFocusedFormCaption", lambda: "Grabación")
    monkeypatch.setattr(bridge.ui, "getFocusedFormID", lambda: 2)
    monkeypatch.setattr(bridge.transport, "isRecording", lambda: 0)
    assert bridge._record_prompt_open() is True
    monkeypatch.setattr(bridge.ui, "getFocusedFormCaption", lambda: "UnseenLocaleTitle")
    monkeypatch.setattr(bridge.ui, "getFocusedFormID", lambda: -1)
    monkeypatch.setattr(bridge.transport, "isRecording", lambda: 1)
    assert bridge._record_prompt_open() is True
    monkeypatch.setattr(bridge.transport, "isRecording", lambda: 0)
    assert bridge._record_prompt_open() is False

    # 10. h_automation_record_* validates channel bounds & plugins.isValid BEFORE arming Record!
    armed = []
    monkeypatch.setattr(bridge.transport, "isRecording", lambda: 0)
    monkeypatch.setattr(bridge.transport, "record", lambda: armed.append(1))
    monkeypatch.setattr(bridge.channels, "channelCount", lambda _g=True: 2)
    monkeypatch.setattr(bridge.plugins, "isValid", lambda *_a: 0)

    assert bridge._execute("automation.recordChannelVolume", {"channel": 5, "points": [{"time_bars": 0, "value": 0.5}]})["ok"] is False
    assert bridge._execute("automation.recordChannelPan", {"channel": -1, "points": [{"time_bars": 0, "value": 0.0}]})["ok"] is False
    assert bridge._execute("automation.recordPluginParam", {"channel": 0, "param": 0, "points": [{"time_bars": 0, "value": 0.5}]})["ok"] is False
    assert armed == [], "Record must NOT be armed when channel/plugin validation fails"

    # 11. OnInit clears _auto_jobs/_auto_state; _write_heartbeat only advances _last_heartbeat on write success.
    bridge._auto_jobs.append({"sched": [], "idx": 0})
    bridge._auto_state = "roll"
    monkeypatch.setattr(bridge, "HEARTBEAT_FILE", tmp_path / "hb.json")
    monkeypatch.setattr(bridge, "COMMAND_FILE", tmp_path / "cmd.json")
    monkeypatch.setattr(bridge, "LOG_FILE", tmp_path / "log.txt")
    bridge.OnInit()
    assert bridge._auto_jobs == []
    assert bridge._auto_state is None

    bridge._last_heartbeat = float("-inf")
    fail_writes = [True]
    real_write_json = bridge._write_json

    def flaky_write(path, data):
        if fail_writes[0]:
            raise PermissionError("busy")
        real_write_json(path, data)

    monkeypatch.setattr(bridge, "_write_json", flaky_write)
    bridge._write_heartbeat()
    assert bridge._last_heartbeat == float("-inf"), "_last_heartbeat must not advance when _write_json fails"
    fail_writes[0] = False
    bridge._write_heartbeat()
    assert bridge._last_heartbeat > float("-inf")


# ===========================================================================
# 4. keystroke.py, fl_windows.py, live_audio.py, _ai_mix.py, live_check.py
# ===========================================================================


def test_keystroke_matches_only_main_form_class_checks_iconic_and_foreground(monkeypatch):
    if sys.platform != "win32":
        pytest.skip("Windows SendInput test")

    windows = [
        (100, "Chrome_WidgetWin_1", True),  # browser tab with "FL Studio" title — must NOT match!
        (200, "TFruityLoopsMainForm", False),  # invisible — must NOT match!
        (300, "TFruityLoopsMainForm", True),  # real FL Studio main window
    ]
    state = {"iconic": False, "fg": 300}
    calls: list[tuple[str, Any]] = []

    def enum_windows(proc, _lparam):
        for hwnd, _cls, _vis in windows:
            if not proc(hwnd, 0):
                break
        return 1

    def is_window_visible(hwnd):
        return int(next(v for h, _c, v in windows if h == hwnd))

    def get_class_name(hwnd, buf, size):
        cls = next(c for h, c, _v in windows if h == hwnd)
        buf.value = cls[: size - 1]
        return len(buf.value)

    def is_iconic(hwnd):
        calls.append(("IsIconic", hwnd))
        return int(state["iconic"])

    def show_window(hwnd, cmd):
        calls.append(("ShowWindow", (hwnd, cmd)))
        return 1

    def set_foreground(hwnd):
        calls.append(("SetForegroundWindow", hwnd))
        return 1

    def get_foreground():
        return state["fg"]

    def send_input(count, _arr, _size):
        calls.append(("SendInput", count))
        return count

    fake = SimpleNamespace(
        EnumWindows=enum_windows,
        IsWindowVisible=is_window_visible,
        GetClassNameW=get_class_name,
        IsIconic=is_iconic,
        ShowWindow=show_window,
        SetForegroundWindow=set_foreground,
        GetForegroundWindow=get_foreground,
        SendInput=send_input,
    )
    monkeypatch.setattr(ctypes, "WinDLL", lambda _name, **_kw: fake)
    monkeypatch.setattr(keystroke.time, "sleep", lambda _s: None)

    # Normal (non-iconic) window: ShowWindow is NOT called; SendInput delivers 6 events.
    assert keystroke.send_hotkey_windows() is True
    assert ("IsIconic", 300) in calls
    assert not any(c[0] == "ShowWindow" for c in calls)
    assert ("SendInput", 6) in calls
    # Explicit ctypes signatures set on all Win32 functions.
    assert fake.EnumWindows.restype is ctypes.wintypes.BOOL
    assert fake.GetForegroundWindow.restype is ctypes.wintypes.HWND
    assert fake.SendInput.restype is ctypes.wintypes.UINT

    # Iconic (minimized) window: ShowWindow(300, SW_RESTORE=9) IS called.
    calls.clear()
    state["iconic"] = True
    assert keystroke.send_hotkey_windows() is True
    assert ("ShowWindow", (300, 9)) in calls

    # Foreground verification fails: refuses to call SendInput!
    calls.clear()
    state["fg"] = 100  # Chrome stayed in foreground
    assert keystroke.send_hotkey_windows() is False
    assert not any(c[0] == "SendInput" for c in calls)

    # No TFruityLoopsMainForm present -> returns False without touching Chrome.
    calls.clear()
    windows[:] = [(100, "Chrome_WidgetWin_1", True)]
    assert keystroke.send_hotkey_windows() is False
    assert calls == []


def test_fl_windows_waits_for_stale_popup_dismissal_and_reuses_get_client(tmp_path, monkeypatch):
    # 1. _default_changed_flag uses get_client() instead of instantiating throwaway BridgeClient().
    singleton = SimpleNamespace(call=Mock(return_value={"ok": True, "flag": 0, "changed": False}))
    monkeypatch.setattr(bridge_client, "get_client", lambda: singleton)
    monkeypatch.setattr(
        bridge_client,
        "BridgeClient",
        lambda *_a, **_k: (_ for _ in ()).throw(AssertionError("must not instantiate throwaway BridgeClient")),
    )
    assert fl_windows._default_changed_flag() == {"ok": True, "flag": 0, "changed": False}
    singleton.call.assert_called_once_with("project.changedFlag")

    # 2. run_piano_roll_script waits for stale TQuickPopupMenuWindow to dismiss after VK_ESCAPE.
    user_scripts = tmp_path / "user"
    sys_scripts = tmp_path / "fl" / "System" / "Config" / "Piano roll scripts"
    user_scripts.mkdir(parents=True)
    sys_scripts.mkdir(parents=True)
    (user_scripts / "ComposeWithLLM.pyscript").write_text("", encoding="utf-8")

    posted = []

    class FakeUser32:
        def IsWindowVisible(self, _hwnd):
            return True

        def GetParent(self, hwnd):
            return 20 if hwnd == 30 else 0

        def PostMessageW(self, hwnd, msg, wparam, lparam):
            posted.append((hwnd, msg, wparam, lparam))
            return 1

    # Call sequence: initial stale={55}, still open during wait {55}, dismissed set(), before=set(), opened={99}.
    popup_seq = iter([{55}, {55}, set(), set(), {99}])
    sleeps = []
    monkeypatch.setattr(fl_windows.sys, "platform", "win32")
    monkeypatch.setattr(fl_windows, "_user32", lambda: FakeUser32())
    monkeypatch.setattr(fl_windows, "_process_dir", lambda _pid: tmp_path / "fl")
    monkeypatch.setattr(
        fl_windows,
        "_windows",
        lambda _u, parent=None: (
            [(10, fl_windows.MAIN_FORM_CLASS, "FL Studio", 42)]
            if parent is None
            else [(20, fl_windows.PIANO_ROLL_FORM_CLASS, "Piano roll", 42)]
            if parent == 10
            else [(30, fl_windows.CAPTION_CLASS, "", 42)]
        ),
    )
    monkeypatch.setattr(fl_windows, "_rect", lambda _u, _h: (0, 0, 500, 23))
    monkeypatch.setattr(fl_windows, "_popup_menus", lambda _u, _p: next(popup_seq, {99}))
    monkeypatch.setattr(fl_windows.time, "sleep", sleeps.append)

    res = fl_windows.run_piano_roll_script("ComposeWithLLM", user_scripts, wait=0.1)
    assert res == {"ok": True, "steps": 1}
    # VK_ESCAPE was posted to stale menu 55 and we waited before clicking Tools.
    assert any(h == 55 and wp == fl_windows.VK_ESCAPE for h, _m, wp, _lp in posted)
    assert 0.01 in sleeps


def test_live_audio_silence_atomic_write_input_timeout_and_no_double_decode(tmp_path, monkeypatch):
    # 1. _is_digital_silence & atomic write_float32_wav leave no leftover .part files.
    zeros = bytes(4800 * 2 * 4)
    assert live_audio._is_digital_silence(zeros) is True
    tone = (0.25 * np.sin(np.linspace(0, 20.0, 4800 * 2, dtype=np.float32))).astype("<f4").tobytes()
    assert live_audio._is_digital_silence(tone) is False

    out_wav = tmp_path / "atomic.wav"
    live_audio.write_float32_wav(out_wav, tone, 48000, 2)
    assert out_wav.is_file()
    assert not list(tmp_path.glob("*.part"))

    # Failed os.replace cleans up staged temp file cleanly.
    monkeypatch.setattr(live_audio.os, "replace", lambda *_a: (_ for _ in ()).throw(OSError("disk full")))
    with pytest.raises(OSError, match="disk full"):
        live_audio.write_float32_wav(tmp_path / "fail.wav", tone, 48000, 2)
    assert not list(tmp_path.glob("*.part"))
    monkeypatch.undo()

    # 2. capture_input_device enforces bounded timeout and calls sd.stop() on hang.
    stopped = []
    block_ev = threading.Event()
    fake_sd = SimpleNamespace(
        query_devices=lambda: [{"name": "BlackHole 2ch", "max_input_channels": 2, "default_samplerate": 48000}],
        default=SimpleNamespace(device=(0, 0)),
        rec=lambda frames, **kw: np.zeros((frames, kw["channels"]), dtype=np.float32),
        wait=lambda: block_ev.wait(timeout=5.0),
        stop=lambda: (stopped.append(True), block_ev.set()),
    )
    monkeypatch.setitem(sys.modules, "sounddevice", fake_sd)
    with pytest.raises(TimeoutError, match="timed out"):
        live_audio.capture_input_device(0.5, tmp_path / "hang.wav", timeout=0.04)
    assert stopped == [True]

    # 3. capture_input_device + capture_live never double-decode WAV from disk!
    decode_calls = []
    real_read_wav = live_audio._read_wav_samples_for_quality
    monkeypatch.setattr(
        live_audio,
        "_read_wav_samples_for_quality",
        lambda p: decode_calls.append(p) or real_read_wav(p),
    )
    fast_sd = SimpleNamespace(
        query_devices=lambda: [{"name": "BlackHole 2ch", "max_input_channels": 2, "default_samplerate": 48000}],
        default=SimpleNamespace(device=(0, 0)),
        rec=lambda frames, **kw: np.full((frames, kw["channels"]), 0.2, dtype=np.float32),
        wait=lambda: None,
        stop=lambda: None,
    )
    monkeypatch.setitem(sys.modules, "sounddevice", fast_sd)
    res = live_audio.capture_live(0.3, output_path=tmp_path / "fast.wav", backend="input")
    assert res["ok"] is True
    assert res["capture_provenance"]["signal_quality"]["usable"] is True
    assert decode_calls == [], f"Expected 0 disk WAV decodes for in-memory input capture, got {len(decode_calls)}"

    # 4. capture_wasapi_loopback detects digital silence via _is_digital_silence(raw) even when
    # non_silent_packets > 0, writes atomically, and avoids disk WAV re-decoding.
    if sys.platform == "win32":
        monkeypatch.setattr(live_audio, "_com_init", lambda: False)
        monkeypatch.setattr(live_audio, "_create_enumerator", lambda: 100)
        monkeypatch.setattr(live_audio, "_device_friendly_name", lambda _p: "Mock Speakers")
        monkeypatch.setattr(live_audio, "_parse_waveformat", lambda _p: (2, 48000, 32, True))
        monkeypatch.setattr(live_audio, "_release", lambda _p: None)

        def fake_vcall(ptr, index, restype, argtypes, *args):
            # Populate out-pointer args with non-zero handles where needed.
            for arg in args:
                obj = getattr(arg, "_obj", None)
                if isinstance(obj, ctypes.c_void_p) and not obj.value:
                    obj.value = 200 + index
            return 0

        monkeypatch.setattr(live_audio, "_vcall", fake_vcall)
        monkeypatch.setattr(
            live_audio,
            "_pump_wasapi_capture",
            lambda _cap, _sec, _sr, _fb, _vc: (zeros, 4800, 5),  # non_silent_packets=5 but all bytes 0!
        )
        monkeypatch.setattr(ctypes.windll.ole32, "CoTaskMemFree", lambda _p: None)
        decode_calls.clear()
        wasapi_res = live_audio.capture_wasapi_loopback(0.1, tmp_path / "silent_wasapi.wav")
        assert wasapi_res["ok"] is True
        assert wasapi_res["silent_capture"] is True
        assert wasapi_res["capture_provenance"]["signal_quality"]["usable"] is False
        assert decode_calls == []
        assert not list(tmp_path.glob("*.part"))


def test_ai_mix_fx_return_mode_docstring_and_live_check_fixes():
    # 1. mixer_bounce_stems fx_return_mode description applies to both group_by_bus=False and True.
    reg = Registrar()
    mixer_tools.register(reg)
    bounce_fn = reg.tools["mixer_bounce_stems"]
    fx_annotation = bounce_fn.__annotations__["fx_return_mode"]
    # Works whether annotations are postponed strings or resolved Annotated objects.
    text = str(fx_annotation)
    assert "group_by_bus=False" in text and "group_by_bus=True" in text
    assert "handled when `group_by_bus=True`" not in text

    # 2. scripts/live_check.py SKIP_READS & restored() try/finally guarantee.
    lc = _load_live_check()
    assert {"fl_script_generate", "mixer_critique_mix", "mixer_diagnose"} <= lc.SKIP_READS

    calls: list[tuple[str, dict[str, Any]]] = []

    class FakeCheck:
        def __init__(self):
            self.records = []

        async def call(self, tool, /, **args):
            calls.append((tool, args))
            return {"ok": True}

        def record(self, name, ok, detail=""):
            self.records.append((name, ok, detail))

    async def exploding_verify():
        raise RuntimeError("verify exploded")

    chk = FakeCheck()
    with pytest.raises(RuntimeError, match="verify exploded"):
        asyncio.run(lc.restored(chk, "mixer_set_pan", {"track": 1, "pan": 0.5}, {"track": 1, "pan": 0.0}, exploding_verify))
    # Restore call MUST have executed in finally even though verify() raised!
    assert calls == [
        ("mixer_set_pan", {"track": 1, "pan": 0.5}),
        ("mixer_set_pan", {"track": 1, "pan": 0.0}),
    ]
