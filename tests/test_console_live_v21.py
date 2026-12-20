"""Tests for Producer Masterpiece Upgrade Wave MP1-6:
- Cross-process Session Console telemetry persistence (`session_console.py`)
- Live bridge transport & Master peak metadata (`fl_bridge/device_FLStudioMCP.py`)
- Controllable & snappy Console 3.0 (`console_server.py`: Play/Stop/Save, armed FL Undo, fast direct dispatch, SSE live polling, lean state)
- Authentic DnB groove dynamics, dry_run, new styles, and compact `audio_build_kit` (`tools/audio.py`)
"""

from __future__ import annotations

import array
import importlib.util
import json
import math
import os
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request
import wave
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from fl_studio_mcp import (
    action_journal,
    bridge_client,
    console_server,
    flp_builder,
    server,
    session_console,
    state_store,
)
from fl_studio_mcp.tools import audio as audio_tools


def _http_req(
    url: str,
    *,
    method: str = "GET",
    headers: dict[str, str] | None = None,
    body: bytes | None = None,
) -> tuple[int, dict[str, str], bytes]:
    req = urllib.request.Request(url, data=body, headers=headers or {}, method=method)
    try:
        with urllib.request.urlopen(req, timeout=5) as resp:
            return resp.status, {k.lower(): v for k, v in resp.headers.items()}, resp.read()
    except urllib.error.HTTPError as exc:
        return exc.code, {k.lower(): v for k, v in exc.headers.items()}, exc.read()


def _write_wav(path: Path, seconds: float = 0.25, *, rate: int = 22050, freq: float = 220.0) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    frames = int(seconds * rate)
    samples = array.array("h", (int(12000 * math.sin(2 * math.pi * freq * i / rate)) for i in range(frames)))
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(rate)
        wf.writeframes(samples.tobytes())
    return path


class _ToolCollector:
    def __init__(self) -> None:
        self.tools: dict[str, Any] = {}

    def read(self, _title: str, **_kw: Any) -> Any:
        def _dec(fn: Any) -> Any:
            self.tools[fn.__name__] = fn
            return fn

        return _dec

    def write(self, _title: str, **_kw: Any) -> Any:
        def _dec(fn: Any) -> Any:
            self.tools[fn.__name__] = fn
            return fn

        return _dec


# ---------------------------------------------------------------------------
# 1. Cross-process Session Console telemetry persistence
# ---------------------------------------------------------------------------


def test_cross_process_telemetry_persists_and_merges_without_leaks(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    state_dir = tmp_path / "state"

    # 1a. FLMCP_PERSIST_STATE=0 MUST perform 0 disk writes even if FLMCP_STATE_DIR is set.
    monkeypatch.setenv(state_store.STATE_DIR_ENV, str(state_dir))
    monkeypatch.setenv(state_store.PERSIST_STATE_ENV, "0")
    session_console.clear_telemetry()
    session_console.record_meters({"integrated_lufs": -12.0, "true_peak_dbtp": -1.0, "correlation": 0.8})
    session_console.record_energy({
        "sections": [{"name": "Drop", "start_bar": 0, "end_bar": 8}],
        "current": [{"bar": 0, "lufs": -10.0}, {"bar": 8, "lufs": -10.0}],
        "axis_unit": "bar",
    })
    assert not (state_dir / "console_telemetry.json").exists()
    session_console.clear_telemetry()

    # 1b. With persistence enabled, record_meters / record_energy / record_ab_audio persist to console_telemetry.json.
    monkeypatch.setenv(state_store.PERSIST_STATE_ENV, "1")
    before_wav = _write_wav(tmp_path / "before.wav", freq=220.0)
    after_wav = _write_wav(tmp_path / "after.wav", freq=440.0)

    # Spawn a real child Python process simulating the MCP stdio server writing telemetry!
    src_dir = str(Path(session_console.__file__).resolve().parents[1])
    child_code = (
        "from fl_studio_mcp import session_console as sc; "
        f"sc.record_meters({{'integrated_lufs': -9.2, 'true_peak_dbtp': -0.5, 'correlation': 0.77, 'target_lufs': -9.0}}); "
        "sc.record_energy({'sections': [{'name': 'Intro', 'start_bar': 0, 'end_bar': 4}, "
        "{'name': 'Drop', 'start_bar': 4, 'end_bar': 12}], "
        "'current': [{'bar': 0, 'lufs': -14.0}, {'bar': 4, 'lufs': -8.5}], 'axis_unit': 'bar'}); "
        f"sc.record_ab_audio({str(before_wav)!r}, {str(after_wav)!r}, label='Master Pass', before_lufs=-14.0, after_lufs=-9.2)"
    )
    env = dict(os.environ)
    env["PYTHONPATH"] = src_dir
    env[state_store.STATE_DIR_ENV] = str(state_dir)
    env[state_store.PERSIST_STATE_ENV] = "1"
    proc = subprocess.run([sys.executable, "-c", child_code], capture_output=True, text=True, env=env, timeout=30)
    assert proc.returncode == 0, proc.stderr

    tel_file = state_dir / "console_telemetry.json"
    assert tel_file.is_file()

    # Parent process (simulating standalone `flmcp console` with empty RAM cache) reads & merges cleanly!
    with session_console._TELEMETRY_LOCK:
        session_console._TELEMETRY.clear()
        session_console._TELEMETRY_TS.clear()

    merged = session_console.get_telemetry()
    assert merged["meters"] == {"lufs_integrated": -9.2, "true_peak_db": -0.5, "correlation": 0.77}
    assert merged["energy"]["target_lufs"] == -9.0
    assert [s["name"] for s in merged["energy"]["sections"]] == ["Intro", "Drop"]
    assert merged["ab_audio"]["label"] == "Master Pass"
    assert merged["ab_audio"]["before_uri"].startswith("data:audio/wav;base64,")
    assert merged["ab_audio"]["after_uri"].startswith("data:audio/wav;base64,")

    # build_console_state merges persisted telemetry into state cleanly
    built = session_console.build_console_state({"project": {"name": "CrossProc"}})
    assert built["meters"]["lufs_integrated"] == -9.2
    assert built["energy"]["sections"][0]["name"] == "Intro"
    assert built["ab_audio"]["label"] == "Master Pass"

    # Standalone GET /api/state immediately serves peer-recorded telemetry!
    monkeypatch.setattr(bridge_client, "get_client", lambda: SimpleNamespace(is_connected=lambda: False))
    with console_server.ConsoleServer(port=0) as srv:
        st, _, raw = _http_req(f"{srv.url}api/state", headers={console_server.TOKEN_HEADER: srv.token})
        assert st == 200
        payload = json.loads(raw)
        assert payload["meters"]["lufs_integrated"] == -9.2
        assert payload["energy"]["sections"][1]["name"] == "Drop"
        assert payload["ab_audio"]["label"] == "Master Pass"
        # Unused `memory` stripped from /api/state!
        assert "memory" not in payload

    session_console.clear_telemetry()
    assert not tel_file.exists()


def test_persisted_telemetry_caps_huge_ab_audio_uris(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    state_dir = tmp_path / "state_cap"
    monkeypatch.setenv(state_store.STATE_DIR_ENV, str(state_dir))
    monkeypatch.setenv(state_store.PERSIST_STATE_ENV, "1")
    session_console.clear_telemetry()

    huge_uri = "data:audio/wav;base64," + ("A" * (session_console.MAX_PERSISTED_AB_URI_CHARS + 100))
    capped = session_console._cap_persisted_ab_audio({
        "label": "Huge",
        "before_uri": huge_uri,
        "after_uri": "data:audio/wav;base64,AAAA",
    })
    assert capped["before_uri"] is None
    assert capped["before_preview_omitted"] is True
    assert capped["after_uri"] == "data:audio/wav;base64,AAAA"
    session_console.clear_telemetry()


# ---------------------------------------------------------------------------
# 2. Live bridge transport & Master peak metadata (`device_FLStudioMCP.py`)
# ---------------------------------------------------------------------------


def _load_bridge_mod(name: str = "flmcp_bridge_v21_test") -> Any:
    bridge_path = Path(__file__).resolve().parents[1] / "fl_bridge" / "device_FLStudioMCP.py"
    spec = importlib.util.spec_from_file_location(name, bridge_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_bridge_project_metadata_returns_live_transport_and_master_peaks(monkeypatch: pytest.MonkeyPatch):
    mod = _load_bridge_mod("flmcp_bridge_v21_live")
    monkeypatch.setattr(mod, "general", SimpleNamespace(
        getVersion=lambda: 45,
        getRecPPQ=lambda: 96,
        getRecPPB=lambda: 384,
        getUseMetronome=lambda: 0,
        getChangedFlag=lambda: 1,
        getProjectTitle=lambda: "DnB Roller",
    ))
    monkeypatch.setattr(mod, "mixer", SimpleNamespace(
        getCurrentTempo=lambda: 174000,
        trackCount=lambda: 64,
        getTrackPeaks=lambda tr, mode: 0.5 if (tr == 0 and mode == 0) else (0.75 if (tr == 0 and mode == 1) else 0.0),
    ))
    monkeypatch.setattr(mod, "channels", SimpleNamespace(
        channelCount=lambda _g=True: 6,
        selectedChannel=lambda canBeNone=True, indexGlobal=True: 1,
    ))
    monkeypatch.setattr(mod, "patterns", SimpleNamespace(patternCount=lambda: 4, patternNumber=lambda: 2))
    monkeypatch.setattr(mod, "transport", SimpleNamespace(
        isPlaying=lambda: 1,
        isRecording=lambda: 0,
        getLoopMode=lambda: 1,
        getSongPos=lambda mode: 17 if mode == 3 else 6528,
        getSongPosHint=lambda: "00:22.4",
    ))
    monkeypatch.setattr(mod, "midi", SimpleNamespace(SONGLENGTH_BARS=3, SONGLENGTH_ABSTICKS=2, PEAK_L=0, PEAK_R=1))

    meta = mod._execute("project.metadata", {})
    assert meta["is_playing"] is True
    assert meta["is_recording"] is False
    assert meta["song_pos_bars"] == 17
    assert meta["bar"] == 17
    assert meta["time_str"] == "00:22.4"
    assert meta["peak_l"] == pytest.approx(0.5)
    assert meta["peak_r"] == pytest.approx(0.75)

    # Graceful FL 2024 fallback when getSongPosHint / getTrackPeaks are absent
    monkeypatch.setattr(mod, "mixer", SimpleNamespace(getCurrentTempo=lambda: 128000, trackCount=lambda: 127))
    monkeypatch.setattr(mod, "transport", SimpleNamespace(
        isPlaying=lambda: 0,
        isRecording=lambda: 0,
        getLoopMode=lambda: 0,
        getSongPos=lambda mode: (_ for _ in ()).throw(RuntimeError("no bars")) if mode == 3 else 384,
    ))
    fallback_meta = mod._execute("project.metadata", {})
    assert fallback_meta["is_playing"] is False
    assert fallback_meta["song_pos_bars"] == pytest.approx(1.0)
    assert fallback_meta["bar"] == pytest.approx(1.0)
    assert fallback_meta["time_str"] is None
    assert fallback_meta["peak_l"] is None
    assert fallback_meta["peak_r"] is None


def test_collect_console_state_converts_linear_master_peaks_and_strips_memory(monkeypatch: pytest.MonkeyPatch):
    session_console.clear_telemetry()

    class _LiveBridge:
        def is_connected(self) -> bool:
            return True

        def call(self, action: str, **_kw: Any) -> dict[str, Any]:
            if action == "project.metadata":
                return {
                    "title": "Club Mix",
                    "tempo": 174.0,
                    "is_playing": True,
                    "is_recording": False,
                    "song_pos_bars": 9,
                    "bar": 9,
                    "time_str": "00:11.0",
                    "peak_l": 0.5,
                    "peak_r": 1.0,
                }
            return {}

    monkeypatch.setattr(bridge_client, "get_client", lambda: _LiveBridge())
    snap = console_server.collect_console_state()
    assert "memory" not in snap
    assert snap["transport"]["playing"] is True
    assert snap["transport"]["bar"] == 9
    assert snap["transport"]["time_str"] == "00:11.0"
    assert snap["meters"]["peak_l"] == pytest.approx(-6.02, abs=0.05)
    assert snap["meters"]["peak_r"] == pytest.approx(0.0, abs=0.05)


# ---------------------------------------------------------------------------
# 3. Controllable & snappy Console 3.0 (allowlist, direct dispatch, armed FL Undo, SSE polling)
# ---------------------------------------------------------------------------


def test_console_allowlist_permits_transport_save_and_armed_fl_undo_only():
    # Allowed flat and compact studio controls
    assert console_server.is_action_allowed("transport_play", {})
    assert console_server.is_action_allowed("transport_stop", {})
    assert console_server.is_action_allowed("project_save", {})
    assert console_server.is_action_allowed("fl_transport", {"action": "play", "args": {}})
    assert console_server.is_action_allowed("fl_transport", {"action": "stop", "args": {}})
    assert console_server.is_action_allowed("fl_project", {"action": "save", "args": {}})

    # Extra arguments on transport/save controls are rejected
    assert not console_server.is_action_allowed("transport_play", {"extra": 1})
    assert not console_server.is_action_allowed("project_save", {"path": "evil.flp"})

    # Unlisted transport/project tools remain strictly blocked (HTTP 403)
    assert not console_server.is_action_allowed("transport_record", {})
    assert not console_server.is_action_allowed("fl_transport", {"action": "record", "args": {}})
    assert not console_server.is_action_allowed("fl_transport", {"action": "set_tempo", "args": {"bpm": 200}})
    assert not console_server.is_action_allowed("project_save_as", {"path": "x.flp"})
    assert not console_server.is_action_allowed("fl_call_raw", {"action": "transport.start"})

    # Armed 1-step FL Undo allowed ONLY with explicit dry_run=False and steps=1
    assert console_server.is_action_allowed("fl_rollback", {"steps": 1, "dry_run": False, "allow_global_undo": True})
    assert console_server.is_action_allowed(
        "fl_project", {"action": "rollback", "args": {"steps": 1, "dry_run": False, "allow_global_undo": True}},
    )
    # Multi-step or dry-run/unconfirmed global undo remains blocked
    assert not console_server.is_action_allowed("fl_rollback", {"steps": 1, "allow_global_undo": True})
    assert not console_server.is_action_allowed("fl_rollback", {"steps": 1, "dry_run": True, "allow_global_undo": True})
    assert not console_server.is_action_allowed("fl_rollback", {"steps": 2, "dry_run": False, "allow_global_undo": True})
    assert not console_server.is_action_allowed("fl_rollback", {"steps": 1, "dry_run": False, "allow_global_undo": "yes"})


def test_fast_direct_dispatch_never_calls_build_app_and_executes_play_stop_save_and_fl_undo(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
):
    state_dir = tmp_path / "direct_state"
    monkeypatch.setenv(state_store.STATE_DIR_ENV, str(state_dir))
    monkeypatch.setenv(state_store.PERSIST_STATE_ENV, "1")
    monkeypatch.delenv("FLMCP_JOURNAL_PATH", raising=False)
    monkeypatch.delenv("FLMCP_JOURNAL_PERSIST", raising=False)

    # Fail loudly if `server.build_app` is ever invoked during Console action dispatch!
    monkeypatch.setattr(
        server,
        "build_app",
        lambda *a, **kw: pytest.fail("Console direct dispatch must NEVER instantiate build_app(toolsets='all')"),
    )

    bridge_calls: list[tuple[str, dict[str, Any]]] = []
    playing = [False]

    class _FakeBridge:
        def is_connected(self) -> bool:
            return True

        def call(self, action: str, **params: Any) -> dict[str, Any]:
            bridge_calls.append((action, params))
            if action == "transport.start":
                playing[0] = not playing[0]
                return {"is_playing": playing[0]}
            if action == "transport.stop":
                playing[0] = False
                return {"stopped": True}
            if action == "project.save":
                return {"ok": True}
            if action == "project.undo":
                return {"ok": True}
            if action == "project.metadata":
                return {"title": "Fast", "tempo": 174.0, "is_playing": playing[0], "is_recording": False, "bar": 4}
            return {"ok": True}

    fake = _FakeBridge()
    monkeypatch.setattr(bridge_client, "get_client", lambda: fake)
    monkeypatch.setattr(action_journal, "get_client", lambda: fake)

    # Seed a peer-session `fl_undo` entry into the persisted action journal.
    j_path = action_journal.default_state_journal_path()
    peer_j = action_journal.ActionJournal(persist_path=j_path, max_age_sec=action_journal.DEFAULT_JOURNAL_TTL_SEC)
    peer_j.record("piano_roll_add_notes", {"channel": 0}, result={"ok": True}, ok=True)

    with console_server.ConsoleServer(port=0) as srv:
        hdrs = {"Content-Type": "application/json", console_server.TOKEN_HEADER: srv.token}

        # Measure first-action latency (must be << 500 ms, typically < 20 ms vs 1.9 s before!)
        t0 = time.perf_counter()
        st, _, raw = _http_req(
            f"{srv.url}api/action",
            method="POST",
            headers=hdrs,
            body=json.dumps({"name": "transport_play", "arguments": {}}).encode("utf-8"),
        )
        first_action_ms = (time.perf_counter() - t0) * 1000.0
        assert st == 200, raw
        assert first_action_ms < 500.0, f"Direct console dispatch too slow: {first_action_ms:.1f} ms"
        body = json.loads(raw)
        assert body["result"]["is_playing"] is True
        assert body["state"]["transport"]["playing"] is True

        # Compact fl_transport stop
        st, _, raw = _http_req(
            f"{srv.url}api/action",
            method="POST",
            headers=hdrs,
            body=json.dumps({"name": "fl_transport", "arguments": {"action": "stop", "args": {}}}).encode("utf-8"),
        )
        assert st == 200
        assert json.loads(raw)["state"]["transport"]["playing"] is False

        # Compact fl_project save
        st, _, raw = _http_req(
            f"{srv.url}api/action",
            method="POST",
            headers=hdrs,
            body=json.dumps({"name": "fl_project", "arguments": {"action": "save", "args": {}}}).encode("utf-8"),
        )
        assert st == 200
        assert json.loads(raw)["result"]["ok"] is True

        # State journal exposes strategy='fl_undo' for armed UI detection
        st_s, _, raw_s = _http_req(f"{srv.url}api/state", headers={console_server.TOKEN_HEADER: srv.token})
        assert st_s == 200
        journal_rows = json.loads(raw_s)["journal"]
        assert journal_rows[0]["strategy"] == "fl_undo"
        assert journal_rows[0]["rolled_back"] is False

        # Two-click armed FL Undo (`allow_global_undo: True, dry_run: False, steps: 1`) executes project.undo!
        st_u, _, raw_u = _http_req(
            f"{srv.url}api/action",
            method="POST",
            headers=hdrs,
            body=json.dumps({
                "name": "fl_rollback",
                "arguments": {"steps": 1, "dry_run": False, "allow_global_undo": True},
            }).encode("utf-8"),
        )
        assert st_u == 200, raw_u
        u_body = json.loads(raw_u)
        assert u_body["result"]["ok"] is True
        assert u_body["result"]["count"] == 1
        assert ("project.undo", {}) in bridge_calls
        assert u_body["state"]["journal"][0]["rolled_back"] is True

        # Unlisted tool still returns HTTP 403
        st_bad, _, raw_bad = _http_req(
            f"{srv.url}api/action",
            method="POST",
            headers=hdrs,
            body=json.dumps({"name": "transport_record", "arguments": {}}).encode("utf-8"),
        )
        assert st_bad == 403 and json.loads(raw_bad)["error"] == "action_not_allowed"


def test_fast_direct_dispatch_takes_jobs_sync_and_versions(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    from fl_studio_mcp import flp_transaction, project_sync, variations

    state_dir = tmp_path / "direct_all_state"
    monkeypatch.setenv(state_store.STATE_DIR_ENV, str(state_dir))
    monkeypatch.setenv(state_store.PERSIST_STATE_ENV, "1")
    monkeypatch.setattr(
        server,
        "build_app",
        lambda *a, **kw: pytest.fail("Direct console dispatch must NEVER call build_app"),
    )
    monkeypatch.setattr(bridge_client, "get_client", lambda: SimpleNamespace(is_connected=lambda: False))
    monkeypatch.setattr(project_sync, "_is_fl_running", lambda: False)

    project_sync.reset_sync_tracker()
    variations.reset_takes_store()

    # Create a real versioned .flp with 2 archived versions
    flp = tmp_path / "DirectVersions.flp"
    flp_builder.build_flp(
        flp,
        tempo=128.0,
        title="V1",
        channels=[{"name": "Kick", "kind": "sampler", "mixer_track": 1}],
        auto_graft_factory=False,
        dry_run=False,
    )
    mgr = flp_transaction.FlpTransactionManager(persist_pending=False)
    tx = mgr.begin(flp, label="Bump tempo")
    mgr.queue(tx["tx_id"], "set_tempo", tempo=174.0)
    committed = mgr.commit(tx["tx_id"], check_changed_fn=lambda: False)
    assert committed["ok"] is True

    # Seed peer takes
    peer_takes = variations.TakesStore(persist=True, state_dir=state_dir)
    batch = peer_takes.register_batch(
        kind="compose",
        label="DnB Hats",
        takes=[{"label": "A", "note_count": 8}, {"label": "B", "note_count": 12}],
    )
    t0_id = batch["takes"][0]["take_id"]
    t1_id = batch["takes"][1]["take_id"]

    with console_server.ConsoleServer(port=0, project_path=str(flp)) as srv:
        hdrs = {"Content-Type": "application/json", console_server.TOKEN_HEADER: srv.token}

        # fl_take_list & fl_take_keep & fl_take_discard
        st, _, raw = _http_req(
            f"{srv.url}api/action",
            method="POST",
            headers=hdrs,
            body=json.dumps({"name": "fl_take_list", "arguments": {}}).encode("utf-8"),
        )
        assert st == 200 and json.loads(raw)["result"]["count"] == 2

        st, _, raw = _http_req(
            f"{srv.url}api/action",
            method="POST",
            headers=hdrs,
            body=json.dumps({"name": "fl_take_discard", "arguments": {"take_id": t1_id}}).encode("utf-8"),
        )
        assert st == 200 and json.loads(raw)["result"]["ok"] is True

        st, _, raw = _http_req(
            f"{srv.url}api/action",
            method="POST",
            headers=hdrs,
            body=json.dumps({"name": "fl_take_keep", "arguments": {"take_id": t0_id}}).encode("utf-8"),
        )
        assert st == 200 and json.loads(raw)["result"]["ok"] is True

        # fl_history & fl_job_list
        st, _, raw = _http_req(
            f"{srv.url}api/action",
            method="POST",
            headers=hdrs,
            body=json.dumps({"name": "fl_history", "arguments": {"limit": 5}}).encode("utf-8"),
        )
        assert st == 200 and "entries" in json.loads(raw)["result"]

        st, _, raw = _http_req(
            f"{srv.url}api/action",
            method="POST",
            headers=hdrs,
            body=json.dumps({"name": "fl_job_list", "arguments": {}}).encode("utf-8"),
        )
        assert st == 200 and isinstance(json.loads(raw)["result"]["jobs"], list)

        # project_sync_status & project_sync_handoff
        st, _, raw = _http_req(
            f"{srv.url}api/action",
            method="POST",
            headers=hdrs,
            body=json.dumps({"name": "project_sync_status", "arguments": {"project_path": str(flp)}}).encode("utf-8"),
        )
        assert st == 200 and json.loads(raw)["result"]["ok"] is True

        st, _, raw = _http_req(
            f"{srv.url}api/action",
            method="POST",
            headers=hdrs,
            body=json.dumps({
                "name": "project_sync_handoff",
                "arguments": {"mode": "mark_reloaded", "project_path": str(flp)},
            }).encode("utf-8"),
        )
        assert st == 200 and json.loads(raw)["result"]["reloaded"] is True

        # project_version_diff
        st, _, raw = _http_req(
            f"{srv.url}api/action",
            method="POST",
            headers=hdrs,
            body=json.dumps({
                "name": "project_version_diff",
                "arguments": {"project_path": str(flp), "version_a": "v0001", "version_b": "v0002"},
            }).encode("utf-8"),
        )
        assert st == 200
        diff_res = json.loads(raw)["result"]
        assert diff_res["ok"] is True
        assert diff_res["metadata"]["tempo"]["after"] == 174.0

    project_sync.reset_sync_tracker()
    variations.reset_takes_store()


def test_sse_watch_loop_pushes_live_bridge_and_persisted_telemetry_updates(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
):
    state_dir = tmp_path / "sse_watch_state"
    monkeypatch.setenv(state_store.STATE_DIR_ENV, str(state_dir))
    monkeypatch.setenv(state_store.PERSIST_STATE_ENV, "1")
    monkeypatch.setattr(console_server, "SSE_WATCH_POLL_SEC", 0.05)
    session_console.clear_telemetry()

    live_state = {"is_playing": False, "bar": 1, "peak_l": 0.0, "peak_r": 0.0}

    class _DynamicBridge:
        def is_connected(self) -> bool:
            return True

        def call(self, action: str, **_kw: Any) -> dict[str, Any]:
            if action == "project.metadata":
                return {"title": "SSE Live", "tempo": 174.0, "is_recording": False, **live_state}
            return {}

    monkeypatch.setattr(bridge_client, "get_client", lambda: _DynamicBridge())

    frames: list[dict[str, Any]] = []
    got_init = threading.Event()
    got_live_push = threading.Event()
    got_tel_push = threading.Event()

    with console_server.ConsoleServer(port=0, sse_heartbeat_sec=5.0) as srv:
        def _reader() -> None:
            req = urllib.request.Request(
                f"{srv.url}api/events",
                headers={console_server.TOKEN_HEADER: srv.token, "Accept": "text/event-stream"},
            )
            try:
                with urllib.request.urlopen(req, timeout=5.0) as resp:
                    for raw_line in resp:
                        line = raw_line.decode("utf-8", errors="replace").strip()
                        if line.startswith("data:"):
                            data = json.loads(line.split(":", 1)[1].strip())
                            frames.append(data)
                            if len(frames) == 1:
                                got_init.set()
                            elif data.get("transport", {}).get("playing") is True and not got_live_push.is_set():
                                got_live_push.set()
                            elif data.get("meters", {}).get("lufs_integrated") == -8.8:
                                got_tel_push.set()
                                break
            except Exception:  # noqa: BLE001
                got_init.set()
                got_live_push.set()
                got_tel_push.set()

        th = threading.Thread(target=_reader, daemon=True)
        th.start()
        assert got_init.wait(timeout=3.0)
        assert frames[0]["transport"]["playing"] is False

        # 1. Live bridge starts playing with active Master peaks -> _watch_state_loop pushes SSE frame!
        live_state.update({"is_playing": True, "bar": 5, "peak_l": 0.7079, "peak_r": 0.5})
        assert got_live_push.wait(timeout=3.0), f"Expected live bridge SSE push; frames={frames}"
        live_frame = next(f for f in frames if f.get("transport", {}).get("playing") is True)
        assert live_frame["transport"]["bar"] == 5
        assert live_frame["meters"]["peak_l"] == pytest.approx(-3.0, abs=0.1)
        assert live_frame["meters"]["peak_r"] == pytest.approx(-6.02, abs=0.1)

        # 2. Peer process writes console_telemetry.json directly to disk -> _watch_state_loop pushes SSE frame!
        state_store.save_state(
            session_console.TELEMETRY_STATE_NAMESPACE,
            {
                "meters": {"lufs_integrated": -8.8, "true_peak_db": -0.4, "correlation": 0.85},
                "updated_at": time.time() + 1.0,
                "field_updated_at": {"meters": time.time() + 1.0},
            },
            base_dir=state_dir,
        )
        assert got_tel_push.wait(timeout=3.0), f"Expected persisted telemetry SSE push; frames={frames}"
        tel_frame = next(f for f in frames if f.get("meters", {}).get("lufs_integrated") == -8.8)
        assert tel_frame["meters"]["true_peak_db"] == -0.4
        th.join(timeout=2.0)

    session_console.clear_telemetry()


# ---------------------------------------------------------------------------
# 4. Authentic DnB Groove Dynamics & Compact `audio_build_kit`
# ---------------------------------------------------------------------------


def test_dnb_styles_modern_kick_fix_dynamics_microswing_and_dry_run(monkeypatch: pytest.MonkeyPatch):
    reg = _ToolCollector()
    audio_tools.register(reg)

    # All 7 styles exposed in gen_list_dnb_styles and valid 32-step binary grids
    styles = reg.tools["gen_list_dnb_styles"]()["styles"]
    assert set(styles) == {"amen", "think", "modern", "halftime", "neuro", "liquid", "jump_up"}
    for style in styles:
        grid = audio_tools.DNB_STYLES[style]
        for midi_num, hits in grid.items():
            assert len(hits) == 32, (style, midi_num)
            assert all(h in (0, 1) for h in hits), (style, midi_num)

    # _MODERN_2BAR bar-2 beat-1 kick is fixed (step 16 == 1)
    assert audio_tools._MODERN_2BAR[audio_tools.KICK][16] == 1
    assert audio_tools._NEURO_2BAR[audio_tools.KICK][16] == 1
    assert audio_tools._LIQUID_2BAR[audio_tools.KICK][16] == 1
    assert audio_tools._JUMP_UP_2BAR[audio_tools.KICK][16] == 1

    # dry_run=True runs completely offline (never calls stage_and_run)
    monkeypatch.setattr(
        audio_tools,
        "stage_and_run",
        lambda *a, **kw: pytest.fail("dry_run=True must not call stage_and_run"),
    )

    for style in ("amen", "modern", "neuro", "liquid", "jump_up"):
        res = reg.tools["gen_emit_dnb_groove"](style=style, repeats=1, dry_run=True)
        assert res["ok"] is True
        assert res["dry_run"] is True
        assert res["style"] == style
        assert res["bars"] == 2
        notes = res["notes"]
        assert notes and max(n["time"] for n in notes) < 8.0

        snares = [n for n in notes if n["midi"] == audio_tools.SNARE]
        main_snares = [n for n in snares if n["time"] in (1.0, 3.0, 5.0, 7.0)]
        ghost_snares = [n for n in snares if n["time"] not in (1.0, 3.0, 5.0, 7.0)]
        assert len(main_snares) == 4, style
        assert len(ghost_snares) >= 2, style
        assert all(0.92 <= n["velocity"] <= 0.98 for n in main_snares), (style, main_snares)
        assert all(0.30 <= n["velocity"] <= 0.44 for n in ghost_snares), (style, ghost_snares)

        # Offbeat ghost snares carry subtle +0.008 bar (+0.032 quarter-note) micro-swing!
        offbeat_ghosts = [n for n in ghost_snares if abs((n["time"] / 0.25) - round(n["time"] / 0.25)) > 1e-4]
        assert offbeat_ghosts, f"{style} should include micro-swung offbeat ghost snares"
        for g in offbeat_ghosts:
            step_exact = round((g["time"] - 0.032) / 0.25)
            assert step_exact % 2 == 1
            assert g["time"] == pytest.approx(step_exact * 0.25 + 0.032, abs=1e-5)


def test_audio_build_kit_response_lifts_tx_id_and_stays_compact(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    from fl_studio_mcp import sample_library

    # Create a real saved scratch .flp project + 7 library WAV one-shots so build_kit stages a real transaction!
    flp_path = tmp_path / "KitTarget.flp"
    flp_builder.build_flp(
        flp_path,
        tempo=174.0,
        title="DnB Kit Target",
        channels=[{"name": "Existing Lead", "kind": "generator", "plugin": "3x Osc", "mixer_track": 1}],
        patterns=[{"index": 1, "name": "Lead", "notes": [{"channel": 0, "midi": 60, "start_bar": 0.0, "length_bars": 0.25}]}],
        auto_graft_factory=False,
        dry_run=False,
    )

    lib = tmp_path / "lib"
    files = {
        "kick": _write_wav(lib / "dnb_kick.wav", freq=58.0),
        "snare": _write_wav(lib / "dnb_snare.wav", freq=220.0),
        "clap": _write_wav(lib / "dnb_clap.wav", freq=850.0),
        "hat_closed": _write_wav(lib / "closed_hat.wav", freq=5500.0, seconds=0.06),
        "hat_open": _write_wav(lib / "open_hat.wav", freq=5200.0),
        "perc": _write_wav(lib / "perc.wav", freq=900.0),
        "808": _write_wav(lib / "808_E.wav", freq=41.2, seconds=0.45),
    }

    def fake_search(**kw: Any) -> dict[str, Any]:
        cat = kw["category"]
        mapping = {
            "kick": [files["kick"]],
            "snare": [files["snare"]],
            "clap": [files["clap"]],
            "hat": [files["hat_open"], files["hat_closed"]],
            "perc": [files["perc"]],
            "808": [files["808"]] if kw.get("key") in ("E", None) else [],
        }
        return {
            "ok": True,
            "results": [
                {"path": str(p), "filename": p.name, "folder": str(p.parent), "category": cat}
                for p in mapping.get(cat, [])
            ],
        }

    monkeypatch.setattr(sample_library, "search_samples", fake_search)

    reg = _ToolCollector()
    audio_tools.register(reg)
    res = reg.tools["audio_build_kit"](
        style="dnb",
        key="Em",
        bpm=174.0,
        project_path=str(flp_path),
        output_dir=str(tmp_path / "kit_out"),
        synthesize_missing=False,
        use_patch_mine=False,
        preview_wav=False,
        commit=False,
    )

    assert res["ok"] is True
    assert isinstance(res.get("tx_id"), str) and res["tx_id"]
    assert "transaction" not in res
    tx_summary = res["transaction_summary"]
    assert tx_summary["tx_id"] == res["tx_id"]
    assert tx_summary["ok"] is True
    assert tx_summary["committed"] is False
    assert tx_summary["channels_added"] == 7
    assert tx_summary["op_count"] >= 8
    assert tx_summary["verified"] is True

    tx_summary_bytes = len(json.dumps(tx_summary, ensure_ascii=False))
    assert tx_summary_bytes < 1024, f"transaction_summary exceeded 1 KB: {tx_summary_bytes} bytes"

    # Full MCP JSON payload (excluding binary _media) must remain < 4 KB!
    serializable = {k: v for k, v in res.items() if k != "_media"}
    total_bytes = len(json.dumps(serializable, ensure_ascii=False))
    assert total_bytes < 4096, f"audio_build_kit payload exceeded 4 KB: {total_bytes} bytes"
