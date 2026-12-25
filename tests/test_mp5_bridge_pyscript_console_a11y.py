"""Wave MP5-4 regression tests:

1. `[R6-5 P1]` `ComposeWithLLM.pyscript` non-UTF-8 poison file self-healing + FL sandbox AST audit.
2. `[R6-4 P1 #1]` FL 2024.0 API 33 `mixer.allTracks(layout=True)` pristine `customized=False`.
3. `[R6-4 P2 #1 + R6-5 P2 #5 & #6]` `device_FLStudioMCP.py` `getattr`-gated
   `patterns.getPatternLength` & `plugins.isValid`, legacy 2-arg `plugins.showEditor`
   group-index fallback, and 1-based `_check_playlist_track()`.
4. `[R6-5 P2 #1, #2, #3, #4, #7]` `file_bridge.py` corrupt dict envelope reset &
   Windows `PermissionError` retry in `_write_json()`, `bridge_client.py` lock-before-heartbeat
   and transient wake-port rediscovery in `_wait_for_response()`, and `fl_windows.py`
   detached multi-monitor `TEventEditForm` detection.
5. `[R6-6 P2 #4-#8]` Session Console 3.0 static A11y/CSS assertions and
   `action_journal.py` `in_state_dir`-only lock sentinel routing.
"""

from __future__ import annotations

import ast
import copy
import importlib.util
import json
import os
import runpy
import sys
import threading
import time
from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import Mock

import pytest

from fl_studio_mcp import (
    action_journal,
    bridge_client,
    file_bridge,
    fl_windows,
    protocol,
    state_store,
)
from fl_studio_mcp.bridge_client import BridgeClient

REPO_ROOT = Path(__file__).resolve().parents[1]
BRIDGE_PATH = REPO_ROOT / "fl_bridge" / "device_FLStudioMCP.py"
PYSCRIPT_PATH = REPO_ROOT / "fl_bridge" / "piano_roll" / "ComposeWithLLM.pyscript"
ASSETS_DIR = REPO_ROOT / "src" / "fl_studio_mcp" / "assets"


def _load_bridge(name: str = "flmcp_mp5_bridge") -> Any:
    spec = importlib.util.spec_from_file_location(name, BRIDGE_PATH)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


@pytest.fixture
def pyscript_env(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    class Note:
        velocity = release = pan = fcut = fres = 0.5
        muted = selected = porta = slide = False
        color = pitchofs = 0

        def clone(self):
            return copy.copy(self)

    class Score:
        PPQ, tsnum, tsden = 96, 4, 4
        noteCount = property(lambda self: len(self.notes))

        def __init__(self) -> None:
            self.notes: list[Note] = []

        def getNote(self, idx: int) -> Note:
            return self.notes[idx]

        def deleteNote(self, idx: int) -> None:
            self.notes.pop(idx)

        def addNote(self, note: Note) -> None:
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


# ===========================================================================
# 1. [R6-5 P1] ComposeWithLLM.pyscript non-UTF-8 poison file self-healing
# ===========================================================================


@pytest.mark.parametrize(
    "poison_bytes",
    [
        b"\xff\xfe\x80\x81\x00invalid",
        b"\x80\x81\xfe\xff",
        b"\xc3\x28not-utf8",
    ],
)
def test_pyscript_self_heals_non_utf8_poison_request_bytes(pyscript_env, poison_bytes: bytes) -> None:
    _score, _Note, script, tmp_path = pyscript_env
    req_path = tmp_path / "fLMCP_request.json"
    state_path = tmp_path / "fLMCP_state.json"

    req_path.write_bytes(poison_bytes)
    script["apply"]()

    # Poison file MUST be reset in-place to exact b"[]" immediately.
    assert req_path.read_bytes() == b"[]"
    state = json.loads(state_path.read_text(encoding="utf-8"))
    assert state["applied_count"] == 0
    assert state["errors"]
    assert "utf-8" in state["errors"][0]["error"].lower()
    assert "reset to []" in state["errors"][0]["error"].lower()

    # Subsequent valid request runs cleanly without wedging.
    req_path.write_text(
        json.dumps({"request_id": "after-poison", "actions": [{"action": "add_notes", "notes": [{"midi": 64}]}]}),
        encoding="utf-8",
    )
    script["apply"]()
    state2 = json.loads(state_path.read_text(encoding="utf-8"))
    assert state2["request_id"] == "after-poison"
    assert state2["errors"] == []
    assert state2["applied_count"] == 1
    assert len(state2["notes"]) == 1
    assert req_path.read_bytes() == b"[]"


def test_fl_bridge_files_stay_strictly_sandboxed() -> None:
    forbidden_imports = {"threading", "socket", "subprocess", "ctypes", "winreg"}
    forbidden_os_calls = {"remove", "replace", "stat", "mkdir", "makedirs", "unlink", "rename"}

    for path in (BRIDGE_PATH, PYSCRIPT_PATH):
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    root = alias.name.split(".", 1)[0]
                    assert root not in forbidden_imports, f"{path.name} imports forbidden {root}"
            elif isinstance(node, ast.ImportFrom) and node.module:
                root = node.module.split(".", 1)[0]
                assert root not in forbidden_imports, f"{path.name} imports forbidden {root}"
            elif isinstance(node, ast.Attribute) and isinstance(node.value, ast.Name):
                if node.value.id == "os":
                    assert node.attr not in forbidden_os_calls, f"{path.name} calls forbidden os.{node.attr}"


# ===========================================================================
# 2. [R6-4 P1 #1] FL 2024.0 API 33 mixer.allTracks(layout=True) customized flag
# ===========================================================================


def test_fl2024_api33_mixer_all_tracks_layout_reports_pristine_inserts_unmodified(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    bridge = _load_bridge("flmcp_mp5_eq_customized")
    names = {0: "Master", 1: "Insert 1", 2: "Bass"}
    vols = {0: 0.8, 1: 0.8, 2: 0.65}
    colors = {0: 0x636C71, 1: 0x636C71, 2: 0x636C71}

    # Strict FL 2024.0 API 33 mixer: NO getEqGain/getEqFrequency/getEqBandwidth/getEqBandCount!
    fake_mixer = SimpleNamespace(
        trackCount=lambda: 5,
        getTrackName=lambda tr: names.get(tr, f"Insert {tr}"),
        getTrackVolume=lambda tr, mode=0: 0.0 if mode else vols.get(tr, 0.8),
        getTrackPan=lambda _tr: 0.0,
        getTrackStereoSep=lambda _tr: 0.0,
        isTrackMuted=lambda _tr: 0,
        isTrackSolo=lambda _tr: 0,
        isTrackArmed=lambda _tr: 0,
        getTrackColor=lambda tr: colors.get(tr, 0x636C71),
        getTrackPluginId=lambda tr, s: tr * 100 + s,
        getRouteSendActive=lambda src, dst: 1 if (src > 0 and dst == 0) else 0,
    )
    fake_plugins = SimpleNamespace(isValid=lambda *_a: 0)
    monkeypatch.setattr(bridge, "mixer", fake_mixer)
    monkeypatch.setattr(bridge, "plugins", fake_plugins)

    res = bridge._execute("mixer.allTracks", {"include_empty": True, "layout": True})
    by_idx = {t["index"]: t for t in res["tracks"]}

    assert by_idx[0]["customized"] is False, "Pristine Master must be customized=False when EQ API is absent"
    assert by_idx[1]["customized"] is False, "Pristine Insert 1 must be customized=False when EQ API is absent"
    assert by_idx[2]["customized"] is True, "Insert 2 with non-default volume 0.65 must still be customized=True"

    # When EQ getters ARE present (FL 2025+) and a band is retuned, customized=True still triggers!
    monkeypatch.setattr(fake_mixer, "getEqBandCount", lambda: 3, raising=False)
    monkeypatch.setattr(fake_mixer, "getEqGain", lambda _tr, _b, mode=0: 0.0 if mode else 0.5, raising=False)
    monkeypatch.setattr(
        fake_mixer,
        "getEqFrequency",
        lambda tr, b, mode=0: ([120.0, 1500.0, 8000.0][b] if tr == 1 else [90.0, 1500.0, 8000.0][b]) if mode else 0.5,
        raising=False,
    )
    monkeypatch.setattr(fake_mixer, "getEqBandwidth", lambda _tr, _b: 0.267, raising=False)

    res_eq = bridge._execute("mixer.allTracks", {"include_empty": True, "layout": True})
    by_idx_eq = {t["index"]: t for t in res_eq["tracks"]}
    assert by_idx_eq[0]["customized"] is False
    assert by_idx_eq[1]["customized"] is True


# ===========================================================================
# 3. [R6-4 P2 #1 + R6-5 P2 #5 & #6] device_FLStudioMCP.py hardening
# ===========================================================================


def test_bridge_minimal_stripped_stubs_without_getPatternLength_or_isValid_zero_attribute_errors(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    bridge = _load_bridge("flmcp_mp5_stripped_stubs")

    # Stripped patterns module omitting getPatternLength completely!
    stripped_patterns = SimpleNamespace(
        patternMax=lambda: 10,
        patternCount=lambda: 1,
        patternNumber=lambda: 1,
        getPatternName=lambda i: f"Pattern {i}",
        getPatternColor=lambda _i: 0x112233,
        isPatternDefault=lambda i: i > 1,
        setPatternLength=lambda _i, _s: None,
        duplicatePatternData=lambda _i: None,
    )
    # Stripped plugins module omitting isValid completely!
    stripped_plugins = SimpleNamespace()
    fake_channels = SimpleNamespace(
        channelCount=lambda _ug=False: 2,
        getGridBit=lambda _idx, _pos, _ug=False: 0,
        setGridBit=lambda _idx, _pos, _val, _ug=False: None,
        getCurrentStepParam=lambda _idx, _step, _param, _ug=False: 64,
        setStepParameterByIndex=lambda *_a: None,
    )
    fake_mixer = SimpleNamespace(
        trackCount=lambda: 4,
        getTrackName=lambda tr: "Master" if tr == 0 else f"Insert {tr}",
        getTrackVolume=lambda _tr, mode=0: 0.0 if mode else 0.8,
        getTrackPan=lambda _tr: 0.0,
        getTrackStereoSep=lambda _tr: 0.0,
        isTrackMuted=lambda _tr: 0,
        isTrackSolo=lambda _tr: 0,
        isTrackArmed=lambda _tr: 0,
        getTrackColor=lambda _tr: 0x636C71,
        getTrackPluginId=lambda tr, s: tr * 100 + s,
        getRouteSendActive=lambda _s, _d: 0,
    )
    fake_midi = SimpleNamespace(
        pPitch=0, pVelocity=1, PAD_Count=0, PAD_Semitone=1, PAD_Color=2, PAD_Empty=3, PAD_Muted=4,
    )
    fake_general = SimpleNamespace(getVersion=lambda: 33, getRecPPQ=lambda: 96, getRecPPB=lambda: 384)

    monkeypatch.setattr(bridge, "patterns", stripped_patterns)
    monkeypatch.setattr(bridge, "plugins", stripped_plugins)
    monkeypatch.setattr(bridge, "channels", fake_channels)
    monkeypatch.setattr(bridge, "mixer", fake_mixer)
    monkeypatch.setattr(bridge, "midi", fake_midi)
    monkeypatch.setattr(bridge, "general", fake_general)

    # All pattern length sites degrade cleanly without AttributeError.
    plist = bridge._execute("patterns.list", {})
    assert plist["patterns"][0]["length_steps"] is None
    assert bridge._execute("patterns.setLength", {"index": 1, "steps": 32})["length_steps"] is None
    assert bridge._execute("patterns.duplicateData", {"index": 1})["length_steps"] is None
    assert bridge._execute("channels.getStepSequence", {"index": 0})["length"] == 16
    assert bridge._execute("channels.clearStepSequence", {"index": 0})["cleared"] == 16
    assert bridge._execute("channels.getStepParams", {"index": 0, "step": 15})["step"] == 15
    with pytest.raises(ValueError, match="Step outside the current pattern"):
        bridge._execute("channels.getStepParams", {"index": 0, "step": 16})

    # All plugins.isValid sites degrade cleanly without AttributeError.
    assert bridge._slot_names(1) == {}
    assert bridge._execute("plugins.isValid", {"index": 0}) == {"valid": False}
    assert bridge._execute("plugins.name", {"index": 0})["ok"] is False
    assert bridge._execute("plugins.showEditor", {"index": 1, "slot": 0, "location": "mixer"})["ok"] is False
    assert bridge._execute("mixer.trackInfo", {"track": 1})["fx_slots"][0]["valid"] is False
    assert bridge._execute("mixer.fxSlots", {"track": 1})["slots"][0]["valid"] is False
    assert bridge._execute("plugins.listMixerTrack", {"track": 1})["slots"][0]["valid"] is False
    with pytest.raises(ValueError, match="is empty"):
        bridge._execute("mixer.setSlot", {"track": 1, "slot": 0, "enabled": False})


def test_plugins_show_editor_legacy_2arg_fallback_uses_global_to_group_index(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    bridge = _load_bridge("flmcp_mp5_show_editor")
    group = [1, 3]
    calls: list[tuple[int, int]] = []

    def legacy_show_editor(index: int, value: int = -1) -> None:
        calls.append((index, value))

    fake_channels = SimpleNamespace(
        channelCount=lambda global_count=False: 5 if global_count else len(group),
        getChannelIndex=group.__getitem__,
        showEditor=legacy_show_editor,
    )
    monkeypatch.setattr(bridge, "channels", fake_channels)

    # Global index 3 maps to group-relative index 1!
    res = bridge._execute("plugins.showEditor", {"index": 3, "show": True})
    assert res == {"ok": True, "location": "channel", "index": 3}
    assert calls == [(1, 1)]

    # Global index 2 is hidden outside the active Channel Rack group -> clear ValueError.
    with pytest.raises(ValueError, match="Open the Channel Rack group containing the target channel"):
        bridge._execute("plugins.showEditor", {"index": 2, "show": False})


def test_check_playlist_track_rejects_zero_even_when_track_count_unavailable(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    bridge = _load_bridge("flmcp_mp5_playlist_track")
    monkeypatch.setattr(bridge, "playlist", SimpleNamespace(trackCount=lambda: 0))

    with pytest.raises(ValueError, match=r"must be >= 1, 1-based"):
        bridge._check_playlist_track(0)
    with pytest.raises(ValueError, match=r"must be >= 1, 1-based"):
        bridge._check_playlist_track(-3)
    assert bridge._check_playlist_track(1) == 1
    assert bridge._check_playlist_track(5) == 5


# ===========================================================================
# 4. [R6-5 P2 #1, #2, #3, #4, #7] file_bridge, bridge_client, fl_windows
# ===========================================================================


@pytest.mark.parametrize(
    "corrupt_dict",
    [
        {},
        {"request_id": "only-id"},
        {"request_id": "x", "actions": 123},
        {"actions": "not-a-list"},
        {"actions": None},
        {"action": 123},
        {"action": ""},
        {"action": "   "},
    ],
)
def test_file_bridge_has_pending_request_resets_corrupt_dict_envelopes(
    tmp_path: Path, caplog: pytest.LogCaptureFixture, corrupt_dict: dict[str, Any],
) -> None:
    req = tmp_path / "fLMCP_request.json"
    req.write_text(json.dumps(corrupt_dict), encoding="utf-8")

    with caplog.at_level("WARNING", logger="fl_studio_mcp.file_bridge"):
        assert file_bridge._has_pending_request(req) is False
    assert json.loads(req.read_text(encoding="utf-8")) == []
    assert caplog.records


@pytest.mark.parametrize(
    "valid_payload, expected_pending",
    [
        ([], False),
        ({"actions": []}, False),
        ([{"action": "clear"}], True),
        ({"request_id": "r1", "actions": [{"action": "clear"}]}, True),
        ({"request_id": "r1", "actions": []}, True),
        ({"action": "clear"}, True),
    ],
)
def test_file_bridge_has_pending_request_preserves_valid_envelopes(
    tmp_path: Path, valid_payload: Any, expected_pending: bool,
) -> None:
    req = tmp_path / "fLMCP_request.json"
    encoded = json.dumps(valid_payload)
    req.write_text(encoded, encoding="utf-8")

    assert file_bridge._has_pending_request(req) is expected_pending
    assert json.loads(req.read_text(encoding="utf-8")) == valid_payload


def test_file_bridge_write_json_retries_transient_permission_error_and_cleans_temp(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    target = tmp_path / "fLMCP_request.json"
    real_replace = os.replace
    attempts = [0]

    def flaky_replace(src, dst):
        attempts[0] += 1
        if attempts[0] < 3:
            raise PermissionError("sharing violation")
        return real_replace(src, dst)

    monkeypatch.setattr(file_bridge.os, "replace", flaky_replace)
    monkeypatch.setattr(file_bridge.time, "sleep", lambda _s: None)

    file_bridge._write_json(target, [{"action": "clear"}])
    assert attempts[0] == 3
    assert json.loads(target.read_text(encoding="utf-8")) == [{"action": "clear"}]
    assert [p.name for p in tmp_path.iterdir()] == ["fLMCP_request.json"]

    # Persistent PermissionError past deadline re-raises and cleans up temp file.
    clock = [0.0]

    def advancing_monotonic() -> float:
        clock[0] += 0.15
        return clock[0]

    monkeypatch.setattr(file_bridge.os, "replace", lambda *_a: (_ for _ in ()).throw(PermissionError("locked")))
    monkeypatch.setattr(file_bridge.time, "monotonic", advancing_monotonic)
    with pytest.raises(PermissionError, match="locked"):
        file_bridge._write_json(target, [])
    assert [p.name for p in tmp_path.iterdir()] == ["fLMCP_request.json"]


def test_bridge_client_exchange_acquires_process_lock_before_require_heartbeat(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    client = BridgeClient(timeout=2.0, bridge_dir=tmp_path)
    monkeypatch.setattr(client, "_wake_sender", None)

    # Simulate Process A holding the cross-process lock during a >5s handler while
    # the heartbeat is stale; when Process A finishes and releases the lock, FL writes
    # a fresh heartbeat. Process B MUST wait on _process_lock FIRST instead of failing
    # pre-lock _require_heartbeat() in 0.2s!
    client.heartbeat_file.write_text(
        json.dumps({"protocol": protocol.PROTOCOL, "ts": time.time() - 30.0, "last_id": 10}) + "\n",
        encoding="utf-8",
    )

    events: list[str] = []

    @contextmanager
    def tracked_lock(_path: Path, _deadline: float):
        events.append("lock_enter")
        # Process A finishes right as Process B acquires the lock -> fresh heartbeat lands!
        client.heartbeat_file.write_text(
            json.dumps({"protocol": protocol.PROTOCOL, "ts": time.time(), "last_id": 11, "pid": os.getpid()}) + "\n",
            encoding="utf-8",
        )
        try:
            yield
        finally:
            events.append("lock_exit")

    real_require = client._require_heartbeat

    def tracked_require(action: str, deadline: float):
        events.append("require_heartbeat")
        return real_require(action, deadline)

    monkeypatch.setattr(bridge_client, "_process_lock", tracked_lock)
    monkeypatch.setattr(client, "_require_heartbeat", tracked_require)
    monkeypatch.setattr(
        client,
        "_wait_for_response",
        lambda _a, req_id, _d, fl_pid=None, cancel_body=None: {"id": req_id, "ok": True, "result": {"ok": True}},
    )

    out = client._exchange("meta.ping", {"action": "meta.ping", "params": {}})
    assert out["ok"] is True
    assert events == ["lock_enter", "require_heartbeat", "lock_exit"]


def test_bridge_client_wait_for_response_rediscovers_wake_port_after_transient_none(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    client = BridgeClient(timeout=2.0, bridge_dir=tmp_path)

    bad_sender = Mock(return_value=False)
    delivered = threading.Event()

    def recovered_sender() -> bool:
        client.response_file.write_text(
            json.dumps({"id": 55, "ok": True, "result": {"recovered": True}}) + "\n",
            encoding="utf-8",
        )
        delivered.set()
        return True

    # Initial discovery returns bad_sender; 1st rediscovery (mid-hotplug) returns None;
    # 2nd rediscovery returns recovered_sender!
    discover = Mock(side_effect=[bad_sender, None, recovered_sender])
    monkeypatch.setattr(bridge_client, "find_wake_sender", discover)
    monkeypatch.setattr(bridge_client, "WAKE_RETRY_INTERVAL", 0.05)

    clock = [100.0]

    def fake_monotonic() -> float:
        return clock[0]

    def fake_sleep(dt: float) -> None:
        clock[0] += max(dt, 0.025)

    monkeypatch.setattr(bridge_client.time, "monotonic", fake_monotonic)
    monkeypatch.setattr(bridge_client.time, "sleep", fake_sleep)

    res = client._wait_for_response("meta.ping", 55, deadline=102.0)
    assert res == {"id": 55, "ok": True, "result": {"recovered": True}}
    assert delivered.is_set()
    assert discover.call_count == 3
    assert client._wake_sender is recovered_sender


def test_fl_windows_finds_detached_multi_monitor_piano_roll(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    user_scripts = tmp_path / "user"
    sys_scripts = tmp_path / "fl" / "System" / "Config" / "Piano roll scripts"
    user_scripts.mkdir(parents=True)
    sys_scripts.mkdir(parents=True)
    (user_scripts / "ComposeWithLLM.pyscript").write_text("", encoding="utf-8")

    # Top-level windows include:
    # - Main FL form (hwnd=10, pid=42) with NO child Piano Roll (because it is detached!)
    # - Another process's TEventEditForm (hwnd=19, pid=999) -> MUST be ignored!
    # - Hidden detached Piano Roll (hwnd=21, pid=42) -> MUST be ignored!
    # - Detached Event Editor (hwnd=22, pid=42, wrong title) -> MUST be ignored!
    # - Visible detached Piano Roll on monitor 2 (hwnd=25, pid=42) -> MUST be detected!
    top_level = [
        (10, fl_windows.MAIN_FORM_CLASS, "FL Studio 2026", 42),
        (19, fl_windows.PIANO_ROLL_FORM_CLASS, "Piano roll - OtherPID", 999),
        (21, fl_windows.PIANO_ROLL_FORM_CLASS, "Piano roll - Hidden", 42),
        (22, fl_windows.PIANO_ROLL_FORM_CLASS, "Events - Volume", 42),
        (25, fl_windows.PIANO_ROLL_FORM_CLASS, "Piano roll - Lead (Detached)", 42),
    ]
    posted: list[tuple[int, int, int, int]] = []

    class FakeUser32:
        def IsWindowVisible(self, hwnd: int) -> bool:
            return hwnd in {10, 19, 22, 25, 35}

        def GetParent(self, hwnd: int) -> int:
            return 25 if hwnd == 35 else 0

        def GetDpiForWindow(self, _hwnd: int) -> int:
            return 96

        def PostMessageW(self, hwnd: int, msg: int, wparam: int, lparam: int) -> int:
            posted.append((hwnd, msg, wparam, lparam))
            return 1

    def fake_windows(_u, parent=None):
        if parent is None:
            return top_level
        if parent == 10:
            return []  # Detached: not a child of TFruityLoopsMainForm!
        if parent == 25:
            return [(35, fl_windows.CAPTION_CLASS, "", 42)]
        return []

    u32 = FakeUser32()
    monkeypatch.setattr(fl_windows.sys, "platform", "win32")
    monkeypatch.setattr(fl_windows, "_user32", lambda: u32)
    monkeypatch.setattr(fl_windows, "_windows", fake_windows)
    monkeypatch.setattr(fl_windows, "_rect", lambda _u, h: (1920, 0, 2720, 23) if h == 35 else None)
    monkeypatch.setattr(fl_windows, "_process_dir", lambda _pid: tmp_path / "fl")
    monkeypatch.setattr(fl_windows, "open_dialogs", lambda: [])

    # Direct 2-arg call derives FL PID automatically and returns detached hwnd=25.
    assert fl_windows._find_piano_roll(u32, [10]) == 25
    # Direct 3-arg call with explicit pids also returns detached hwnd=25.
    assert fl_windows._find_piano_roll(u32, [10], pids={42}) == 25
    # Different PID does not match.
    assert fl_windows._find_piano_roll(u32, [], pids={777}) is None

    # Diagnostics detect the detached Piano Roll and caption cleanly.
    diag = fl_windows.piano_roll_trigger_diagnostics()
    assert diag["fl_window_found"] is True
    assert diag["piano_roll_visible"] is True
    assert diag["caption_found"] is True
    assert diag["can_trigger"] is True

    # run_piano_roll_script triggers the Tools menu on the detached Piano Roll caption!
    popup_seq = iter([set(), set(), {99}])
    monkeypatch.setattr(fl_windows, "_popup_menus", lambda _u, _p: next(popup_seq, {99}))
    res = fl_windows.run_piano_roll_script("ComposeWithLLM", user_scripts, wait=0.1)
    assert res == {"ok": True, "steps": 1}
    assert any(h == 35 and m == fl_windows.WM_LBUTTONDOWN for h, m, _wp, _lp in posted)


# ===========================================================================
# 5. [R6-6 P2 #4-#8] Console 3.0 A11y Assets & action_journal Lock Routing
# ===========================================================================


def test_session_console_static_assets_a11y_and_css_checks() -> None:
    html = (ASSETS_DIR / "session_console.html").read_text(encoding="utf-8")
    css = (ASSETS_DIR / "session_console.css").read_text(encoding="utf-8")
    js = (ASSETS_DIR / "session_console.js").read_text(encoding="utf-8")

    assert 'id="ab-waveform"' in html
    assert 'role="slider"' in html
    assert 'aria-valuemin="0"' in html
    assert 'role="img" aria-label="Interactive A and B audio waveform preview"' not in html
    assert "ul.journal .tool{font-family:var(--mono);color:var(--accent2);flex:0 1 auto;max-width:100%;" in css
    assert "sync_save_diverged" in js
    assert "dataset.jobKey" in js


def test_action_journal_lock_routing_uses_state_locks_only_when_inside_state_dir(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    state_root = tmp_path / "configured_state"
    monkeypatch.setenv(state_store.STATE_DIR_ENV, str(state_root))
    monkeypatch.setenv(state_store.PERSIST_STATE_ENV, "0")

    # 1) External scratch journal OUTSIDE FLMCP_STATE_DIR keeps its lock in path.parent/.locks!
    external_dir = tmp_path / "scratch_outside"
    external_journal = external_dir / "journal.json"
    ns_ext, lock_dir_ext = action_journal._journal_lock_target(external_journal)
    assert ns_ext.startswith("journal_")
    assert lock_dir_ext == external_dir / ".locks"
    assert lock_dir_ext.is_dir()
    assert not (state_root / ".locks").exists(), "External scratch journal must NOT touch FLMCP_STATE_DIR/.locks"

    j_ext = action_journal.ActionJournal(persist_path=external_journal)
    e1 = j_ext.record("pattern_rename", {"index": 1, "name": "Verse"}, result={"ok": True})
    assert e1 is not None and e1.id == 1
    assert list((external_dir / ".locks").glob(".journal_*.lock"))
    assert not state_root.exists(), "Recording external journal must not create files in FLMCP_STATE_DIR"

    # 2) Journal INSIDE FLMCP_STATE_DIR routes its lock to state_root/.locks!
    internal_journal = state_root / "action_journal.json"
    ns_int, lock_dir_int = action_journal._journal_lock_target(internal_journal)
    assert ns_int.startswith("journal_")
    assert lock_dir_int == state_root / ".locks"
    assert lock_dir_int.is_dir()

    j_int = action_journal.ActionJournal(persist_path=internal_journal)
    e2 = j_int.record("pattern_rename", {"index": 2, "name": "Hook"}, result={"ok": True})
    assert e2 is not None and e2.id == 1
    assert list((state_root / ".locks").glob(".journal_*.lock"))
