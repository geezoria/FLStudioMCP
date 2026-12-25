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
    assert fallback_meta["song_pos_bars"] == pytest.approx(2.0)
    assert fallback_meta["bar"] == pytest.approx(2.0)
    assert fallback_meta["time_str"] is None
    assert fallback_meta["peak_l"] is None
    assert fallback_meta["peak_r"] is None

    # MP1-SEC-16: tick 0 must return 1-based Bar 1.0 (matching transport.getSongPos(SONGLENGTH_BARS))
    monkeypatch.setattr(mod, "transport", SimpleNamespace(
        isPlaying=lambda: 0,
        isRecording=lambda: 0,
        getLoopMode=lambda: 0,
        getSongPos=lambda mode: (_ for _ in ()).throw(RuntimeError("no bars")) if mode == 3 else 0,
    ))
    bar1_meta = mod._execute("project.metadata", {})
    assert bar1_meta["song_pos_bars"] == pytest.approx(1.0)
    assert bar1_meta["bar"] == pytest.approx(1.0)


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


@pytest.mark.timing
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

        srv.get_state()  # imports what a console page has loaded by the time anyone clicks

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

        # MP1-SEC-7: Global FL Undo on a prior-session entry MUST NOT silently auto-elevate
        # allow_prior_session=True — blocked until caller passes allow_prior_session=True explicitly!
        st_blk, _, raw_blk = _http_req(
            f"{srv.url}api/action",
            method="POST",
            headers=hdrs,
            body=json.dumps({
                "name": "fl_rollback",
                "arguments": {"steps": 1, "dry_run": False, "allow_global_undo": True},
            }).encode("utf-8"),
        )
        assert st_blk == 200, raw_blk
        blk_body = json.loads(raw_blk)
        assert blk_body["result"]["ok"] is False
        assert blk_body["result"]["results"][0]["reason"] == action_journal.PRIOR_SESSION_REASON
        assert ("project.undo", {}) not in bridge_calls

        # With explicit allow_prior_session=True + allow_global_undo=True, executes project.undo!
        st_u, _, raw_u = _http_req(
            f"{srv.url}api/action",
            method="POST",
            headers=hdrs,
            body=json.dumps({
                "name": "fl_rollback",
                "arguments": {
                    "steps": 1,
                    "dry_run": False,
                    "allow_global_undo": True,
                    "allow_prior_session": True,
                },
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
        assert notes and max(n["time_bars"] for n in notes) < 2.0
        assert all("time_bars" in n and "duration_bars" in n and "time" not in n for n in notes)

        snares = [n for n in notes if n["midi"] == audio_tools.SNARE]
        main_snares = [n for n in snares if n["time_bars"] in (0.25, 0.75, 1.25, 1.75)]
        ghost_snares = [n for n in snares if n["time_bars"] not in (0.25, 0.75, 1.25, 1.75)]
        assert len(main_snares) == 4, style
        assert len(ghost_snares) >= 2, style
        assert all(0.92 <= n["velocity"] <= 0.98 for n in main_snares), (style, main_snares)
        assert all(0.30 <= n["velocity"] <= 0.44 for n in ghost_snares), (style, ghost_snares)

        # Offbeat ghost snares carry subtle +0.008 bar micro-swing!
        offbeat_ghosts = [n for n in ghost_snares if abs((n["time_bars"] / 0.0625) - round(n["time_bars"] / 0.0625)) > 1e-4]
        assert offbeat_ghosts, f"{style} should include micro-swung offbeat ghost snares"
        for g in offbeat_ghosts:
            step_exact = round((g["time_bars"] - 0.008) / 0.0625)
            assert step_exact % 2 == 1
            assert g["time_bars"] == pytest.approx(step_exact * 0.0625 + 0.008, abs=1e-5)

    # EDM P1-4: Upgraded `halftime` groove has syncopated kick pickups, beat-3 main snares + ghost shuffles,
    # and dynamic 3-tier 16th hat pockets!
    ht = reg.tools["gen_emit_dnb_groove"](style="halftime", repeats=1, dry_run=True)
    assert ht["ok"] is True and ht["bars"] == 2
    ht_notes = ht["notes"]
    assert all("time_bars" in n and "duration_bars" in n for n in ht_notes)
    ht_kicks = [n for n in ht_notes if n["midi"] == audio_tools.KICK]
    assert len(ht_kicks) >= 5, "halftime should include syncopated kick pickups"
    ht_snares = [n for n in ht_notes if n["midi"] == audio_tools.SNARE]
    ht_main = [n for n in ht_snares if n["time_bars"] in (0.5, 1.5)]
    ht_ghosts = [n for n in ht_snares if n["time_bars"] not in (0.5, 1.5)]
    assert len(ht_main) == 2 and all(n["velocity"] >= 0.92 for n in ht_main)
    assert len(ht_ghosts) >= 5 and all(0.30 <= n["velocity"] <= 0.44 for n in ht_ghosts)
    ht_hats = [n for n in ht_notes if n["midi"] == audio_tools.CLHAT]
    assert len({round(n["velocity"], 2) for n in ht_hats}) >= 3, "halftime 16th hats should have 3 dynamic tiers"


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
                {"path": str(p), "filename": p.name, "folder": p.parent.name, "category": cat}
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


# ---------------------------------------------------------------------------
# 5. Wave MP2-6 Security Hardening Tests (MP1-SEC-1, SEC-2, SEC-7, SEC-11, SEC-13, Adaptive SSE)
# ---------------------------------------------------------------------------


def test_mp1_sec1_take_keep_confinement_pinning_and_sidecar_write_guard(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    from fl_studio_mcp import path_guard, project_memory

    allowed = tmp_path / "allowed"
    outside = tmp_path / "outside"
    allowed.mkdir()
    outside.mkdir()
    pinned_flp = allowed / "Pinned.flp"
    other_allowed_flp = allowed / "Other.flp"
    outside_flp = outside / "Outside.flp"
    pinned_flp.write_bytes(b"FLhd")
    other_allowed_flp.write_bytes(b"FLhd")
    outside_flp.write_bytes(b"FLhd")

    monkeypatch.setenv(path_guard.ALLOWED_DIRS_ENV, str(allowed))

    # Strict key & primitive type checks
    assert console_server.is_action_allowed("fl_take_keep", {"take_id": "t1", "discard_others": True})
    assert console_server.is_action_allowed(
        "fl_take_keep", {"take_id": "t1", "flp_path": str(pinned_flp)}, pinned_project_path=pinned_flp,
    )
    assert not console_server.is_action_allowed("fl_take_keep", {})
    assert not console_server.is_action_allowed("fl_take_keep", {"take_id": ""})
    assert not console_server.is_action_allowed("fl_take_keep", {"take_id": 123})
    assert not console_server.is_action_allowed("fl_take_keep", {"take_id": "t1", "discard_others": "yes"})
    assert not console_server.is_action_allowed("fl_take_keep", {"take_id": "t1", "extra": 1})
    assert not console_server.is_action_allowed("fl_take_keep", {"take_id": "t1", "flp_path": 99})

    # Outside allowed root or non-.flp rejected
    assert not console_server.is_action_allowed("fl_take_keep", {"take_id": "t1", "flp_path": str(outside_flp)})
    assert not console_server.is_action_allowed(
        "fl_take_keep", {"take_id": "t1", "flp_path": str(allowed / "not_a_proj.txt")},
    )
    # Pinned project mismatch rejected
    assert not console_server.is_action_allowed(
        "fl_take_keep", {"take_id": "t1", "flp_path": str(other_allowed_flp)}, pinned_project_path=pinned_flp,
    )

    # Derived project_memory sidecar path is validated with mode="write" and purpose="project memory"!
    guard_calls: list[tuple[str, str, str]] = []
    real_guard = path_guard.guard_path

    def _spy_guard(raw: Any, *, mode: str = "read", purpose: str = "file", allow_missing: bool = False) -> Path:
        guard_calls.append((str(raw), mode, purpose))
        return real_guard(raw, mode=mode, purpose=purpose, allow_missing=allow_missing)

    monkeypatch.setattr(path_guard, "guard_path", _spy_guard)
    assert console_server.is_action_allowed(
        "fl_take_keep", {"take_id": "t1", "flp_path": str(pinned_flp)}, pinned_project_path=pinned_flp,
    )
    expected_mem = str(project_memory.memory_path(pinned_flp))
    assert any(p == str(pinned_flp) and m == "write" for p, m, _ in guard_calls)
    assert any(p == expected_mem and m == "write" and pur == "project memory" for p, m, pur in guard_calls)

    # If sidecar guard raises (e.g. symlink escape or sensitive path), action is rejected!
    def _block_sidecar(raw: Any, *, mode: str = "read", purpose: str = "file", allow_missing: bool = False) -> Path:
        if purpose == "project memory":
            raise ValueError("blocked sidecar write")
        return real_guard(raw, mode=mode, purpose=purpose, allow_missing=allow_missing)

    monkeypatch.setattr(path_guard, "guard_path", _block_sidecar)
    assert not console_server.is_action_allowed(
        "fl_take_keep", {"take_id": "t1", "flp_path": str(pinned_flp)}, pinned_project_path=pinned_flp,
    )


def test_mp1_sec2_rollback_blocks_reopen_threads_mode_and_enforces_per_tool_allowlists(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
):
    from fl_studio_mcp import flp_transaction, path_guard, project_sync

    flp = tmp_path / "Sec2.flp"
    flp_builder.build_flp(
        flp, tempo=128.0, title="V1",
        channels=[{"name": "Kick", "kind": "sampler", "mixer_track": 1}],
        auto_graft_factory=False, dry_run=False,
    )
    mgr = flp_transaction.FlpTransactionManager(persist_pending=False)
    tx = mgr.begin(flp, label="V2")
    mgr.queue(tx["tx_id"], "set_tempo", tempo=140.0)
    assert mgr.commit(tx["tx_id"], check_changed_fn=lambda: False)["ok"] is True

    # 1. project_version_rollback rejects reopen=True (and non-bool) in flat & compact forms
    assert console_server.is_action_allowed(
        "project_version_rollback", {"project_path": str(flp), "version_id": "v0001", "reopen": False},
    )
    assert not console_server.is_action_allowed(
        "project_version_rollback", {"project_path": str(flp), "version_id": "v0001", "reopen": True},
    )
    assert not console_server.is_action_allowed(
        "fl_flp", {"action": "version_rollback", "args": {"project_path": str(flp), "version_id": "v0001", "reopen": True}},
    )
    assert not console_server.is_action_allowed(
        "project_version_rollback", {"project_path": str(flp), "version_id": "v0001", "reopen": "false"},
    )

    # 2. _dispatch_direct passes reopen_fn=None unconditionally
    seen_reopen_fns: list[Any] = []
    real_rb = flp_transaction.FlpTransactionManager.rollback

    def _spy_rb(self: Any, *args: Any, **kwargs: Any) -> dict[str, Any]:
        seen_reopen_fns.append(kwargs.get("reopen_fn"))
        return real_rb(self, *args, **kwargs)

    monkeypatch.setattr(flp_transaction.FlpTransactionManager, "rollback", _spy_rb)
    monkeypatch.setattr(bridge_client, "get_client", lambda: SimpleNamespace(is_connected=lambda: False))
    monkeypatch.setattr(project_sync, "_is_fl_running", lambda: False)
    with console_server.ConsoleServer(port=0, project_path=str(flp)) as srv:
        res = srv.dispatch("project_version_rollback", {"project_path": str(flp), "version_id": "v0001"})
        assert res["ok"] is True
        assert seen_reopen_fns == [None]
        hist = srv.dispatch("fl_history", {"limit": 5})
        assert any(e["tool"] == "project_version_rollback" for e in hist["entries"])

    # 3. mode="write" threaded into path_guard for rollback; mode="read" for diff
    seen_modes: list[tuple[str, str]] = []
    real_guard = path_guard.guard_path

    def _spy_mode(raw: Any, *, mode: str = "read", purpose: str = "file", allow_missing: bool = False) -> Path:
        seen_modes.append((mode, purpose))
        return real_guard(raw, mode=mode, purpose=purpose, allow_missing=allow_missing)

    monkeypatch.setattr(path_guard, "guard_path", _spy_mode)
    assert console_server.is_action_allowed(
        "project_version_diff", {"project_path": str(flp), "version_a": "v0001", "version_b": "v0002"},
    )
    assert ("read", "project") in seen_modes and ("write", "project") not in seen_modes
    seen_modes.clear()
    assert console_server.is_action_allowed(
        "project_version_rollback", {"project_path": str(flp), "version_id": "v0001"},
    )
    assert ("write", "project") in seen_modes
    monkeypatch.setattr(path_guard, "guard_path", real_guard)

    # 4. Full per-tool allowlists & strict primitive type checks across ALLOWED_FLAT_TOOLS
    assert console_server.is_action_allowed(
        "plugin_patch_morph",
        {"action": "morph", "snapshot_a": "a", "snapshot_b": "b", "t": 0.5, "lock_groups": ["pitch", "level"]},
    )
    assert not console_server.is_action_allowed(
        "plugin_patch_morph", {"action": "morph", "lock_groups": "pitch"},
    )
    assert not console_server.is_action_allowed(
        "plugin_patch_morph", {"action": "morph", "lock_groups": [123]},
    )
    assert not console_server.is_action_allowed(
        "plugin_patch_morph", {"action": "morph", "unknown_key": 1},
    )
    assert console_server.is_action_allowed(
        "fl_history", {"limit": 10, "include_failed": False, "include_rolled_back": True, "tool_prefix": "mixer_"},
    )
    assert not console_server.is_action_allowed("fl_history", {"limit": True})
    assert not console_server.is_action_allowed("fl_history", {"tool_prefix": 42})
    assert not console_server.is_action_allowed("fl_history", {"bogus": 1})
    assert not console_server.is_action_allowed("fl_take_discard", {"take_id": "t1", "extra": True})
    assert not console_server.is_action_allowed("fl_take_discard", {"take_id": ""})
    assert not console_server.is_action_allowed("fl_job_cancel", {"job_id": "j1", "extra": 1})
    assert not console_server.is_action_allowed("fl_job_cancel", {"job_id": ""})
    assert not console_server.is_action_allowed("fl_job_list", {"limit": 0})
    assert not console_server.is_action_allowed("fl_job_list", {"include_finished": "true"})
    assert not console_server.is_action_allowed("fl_take_list", {"include_resolved": 1})
    assert not console_server.is_action_allowed(
        "project_version_diff", {"project_path": str(flp), "version_a": "v1", "version_b": "v2", "extra": 1},
    )
    assert not console_server.is_action_allowed(
        "project_version_diff", {"project_path": str(flp), "version_a": "", "version_b": "v2"},
    )
    assert not console_server.is_action_allowed(
        "project_sync_status", {"project_path": str(flp), "extra": 1},
    )


def test_mp1_sec7_journal_recording_and_safe_job_cancel_preserves_peer_jobs(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
):
    from fl_studio_mcp import job_manager, sound_design, variations

    state_dir = tmp_path / "sec7_state"
    monkeypatch.setenv(state_store.STATE_DIR_ENV, str(state_dir))
    monkeypatch.setenv(state_store.PERSIST_STATE_ENV, "1")
    monkeypatch.delenv("FLMCP_JOURNAL_PATH", raising=False)
    monkeypatch.delenv("FLMCP_JOURNAL_PERSIST", raising=False)
    job_manager.reset_job_manager()

    # Fail loudly if console fl_job_cancel ever calls get_job_manager()!
    monkeypatch.setattr(
        job_manager,
        "get_job_manager",
        lambda *a, **kw: pytest.fail("Console fl_job_cancel must NEVER instantiate job_manager.get_job_manager()"),
    )

    # Seed jobs.json with two active peer jobs (dead fake PID 999999 would be marked 'interrupted' if get_job_manager ran!)
    state_store.save_state(
        job_manager._JOBS_STATE_NAMESPACE,
        {
            "jobs": [
                {
                    "job_id": "peer-active-1",
                    "kind": "stem_separation",
                    "label": "Stems A",
                    "status": "running",
                    "progress": 0.4,
                    "message": "running",
                    "owner_pid": 999999,
                    "created_at": time.time(),
                    "cancel_requested": False,
                },
                {
                    "job_id": "peer-active-2",
                    "kind": "render",
                    "label": "Render B",
                    "status": "running",
                    "progress": 0.2,
                    "message": "rendering",
                    "owner_pid": 999999,
                    "created_at": time.time(),
                    "cancel_requested": False,
                },
                {
                    "job_id": "peer-done-3",
                    "kind": "render",
                    "label": "Old",
                    "status": "completed",
                    "progress": 1.0,
                    "message": "done",
                    "owner_pid": 999999,
                    "created_at": time.time(),
                    "cancel_requested": False,
                },
            ]
        },
        base_dir=state_dir,
    )

    bridge_calls: list[tuple[str, dict[str, Any]]] = []

    class _MorphBridge:
        def is_connected(self) -> bool:
            return True

        def call(self, action: str, **params: Any) -> dict[str, Any]:
            bridge_calls.append((action, params))
            if action == "plugins.name":
                return {"ok": True, "name": "Sytrus"}
            if action == "plugins.setParam":
                return {"ok": True}
            return {"ok": True}

        def call_batch(self, edits: list[tuple[str, dict[str, Any]]]) -> list[dict[str, Any]]:
            return [self.call(action, **params) for action, params in edits]

    fake = _MorphBridge()
    monkeypatch.setattr(bridge_client, "get_client", lambda: fake)
    monkeypatch.setattr(action_journal, "get_client", lambda: fake)
    monkeypatch.setattr(
        sound_design,
        "load_patch_snapshot",
        lambda name: {
            "name": name,
            "plugin": "Sytrus",
            "params": {"0": 0.2 if name == "warm" else 0.8},
        },
    )

    peer_takes = variations.TakesStore(persist=True, state_dir=state_dir)
    batch = peer_takes.register_batch(
        kind="compose",
        label="Bass",
        takes=[{"label": "A", "note_count": 4}, {"label": "B", "note_count": 6}],
    )
    t0_id = batch["takes"][0]["take_id"]
    t1_id = batch["takes"][1]["take_id"]

    with console_server.ConsoleServer(port=0) as srv:
        # 1. Safe fl_job_cancel sets cancel_requested=True on peer-active-1 ONLY, leaving peer-active-2 untouched!
        c_ok = srv.dispatch("fl_job_cancel", {"job_id": "peer-active-1"})
        assert c_ok["ok"] is True
        assert c_ok["job_id"] == "peer-active-1"
        assert c_ok["status"] == "cancelling"
        assert c_ok["cancel_requested"] is True

        disk_jobs = {j["job_id"]: j for j in state_store.load_state("jobs", base_dir=state_dir)["jobs"]}
        assert disk_jobs["peer-active-1"]["cancel_requested"] is True
        assert disk_jobs["peer-active-1"]["status"] == "running"
        assert disk_jobs["peer-active-2"]["cancel_requested"] is False
        assert disk_jobs["peer-active-2"]["status"] == "running"  # NEVER marked interrupted!

        # Finished & missing jobs return clean structured errors
        c_fin = srv.dispatch("fl_job_cancel", {"job_id": "peer-done-3"})
        assert c_fin["ok"] is False and "completed" in c_fin["reason"]
        c_miss = srv.dispatch("fl_job_cancel", {"job_id": "no-such-job"})
        assert c_miss["ok"] is False and c_miss["error"] == "job_not_found"

        # 2. Mutating console actions (fl_take_discard, fl_take_keep, plugin_patch_morph) record into ActionJournal!
        assert srv.dispatch("fl_take_discard", {"take_id": t1_id})["ok"] is True
        assert srv.dispatch("fl_take_keep", {"take_id": t0_id})["ok"] is True
        morph_res = srv.dispatch(
            "plugin_patch_morph",
            {"action": "morph", "snapshot_a": "warm", "snapshot_b": "bright", "t": 0.5, "dry_run": False},
        )
        assert morph_res["ok"] is True and morph_res["applied_count"] == 1

        hist = srv.dispatch("fl_history", {"limit": 10})
        recorded_tools = [e["tool"] for e in hist["entries"]]
        assert recorded_tools[:3] == ["plugin_patch_morph", "fl_take_keep", "fl_take_discard"]

        # Clicking Undo (steps=1, dry_run=False, allow_global_undo=True) reverts THIS session's Console morph
        # without skipping it and without needing allow_prior_session=True!
        undo_res = srv.dispatch("fl_rollback", {"steps": 1, "dry_run": False, "allow_global_undo": True})
        assert undo_res["ok"] is True and undo_res["count"] == 1
        assert undo_res["results"][0]["tool"] == "plugin_patch_morph"
        assert ("project.undo", {}) in bridge_calls

    variations.reset_takes_store()
    job_manager.reset_job_manager()


def test_adaptive_sse_live_bridge_polling_intervals(monkeypatch: pytest.MonkeyPatch):
    srv = console_server.ConsoleServer(port=0)
    assert srv._next_watch_interval(playing=True, probe_bridge=True) == pytest.approx(0.2)
    assert srv._next_watch_interval(playing=False, probe_bridge=True) == pytest.approx(1.0)

    # Simulate _watch_state_loop transitions: idle -> playing -> stopped -> disconnected
    probes = iter([
        ("fp1", (True, {"is_playing": True})),
        ("fp2", (True, {"is_playing": True})),
        ("fp3", (True, {"is_playing": False})),
        ("fp4", (False, None)),
    ])
    waits: list[float] = []

    class _FakeStop:
        def wait(self, timeout: float) -> bool:
            waits.append(timeout)
            return len(waits) > 4

        def is_set(self) -> bool:
            return len(waits) > 4

    srv._stop_event = _FakeStop()  # type: ignore[assignment]
    srv._sse_subscribers[object()] = None  # type: ignore[index]
    monkeypatch.setattr(srv, "_compute_state_fingerprint", lambda probe_bridge=False: next(probes))
    monkeypatch.setattr(srv, "notify_state_changed", lambda *a, **kw: 1)

    srv._watch_state_loop()
    assert waits == [pytest.approx(1.0), pytest.approx(0.2), pytest.approx(0.2), pytest.approx(1.0), pytest.approx(1.0)]


def test_mp1_sec11_telemetry_monotonic_lww_and_disk_reload_caps(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    state_dir = tmp_path / "sec11_state"
    monkeypatch.setenv(state_store.STATE_DIR_ENV, str(state_dir))
    monkeypatch.setenv(state_store.PERSIST_STATE_ENV, "1")
    session_console.clear_telemetry()

    # 1. Monotonic per-field LWW merge: stale write MUST NOT overwrite newer field!
    session_console._persist_telemetry_fields(
        {"meters": {"lufs_integrated": -9.0, "true_peak_db": -0.5, "correlation": 0.8}},
        ts=200.0,
    )
    session_console._persist_telemetry_fields(
        {
            "meters": {"lufs_integrated": -18.0, "true_peak_db": -4.0, "correlation": 0.2},
            "energy": {
                "sections": [{"name": "Drop", "start_bar": 0, "end_bar": 8}],
                "current": [{"bar": 0, "lufs": -9.0}],
                "axis_unit": "bar",
            },
        },
        ts=150.0,
    )
    disk = state_store.load_state(session_console.TELEMETRY_STATE_NAMESPACE, base_dir=state_dir)
    assert disk["meters"]["lufs_integrated"] == -9.0
    assert disk["field_updated_at"]["meters"] == 200.0
    assert disk["energy"]["sections"][0]["name"] == "Drop"
    assert disk["field_updated_at"]["energy"] == 150.0

    # 2. Reload from disk re-enforces MAX_PERSISTED_AB_URI_CHARS and MAX_PERSISTED_ENERGY_POINTS!
    huge_uri = "data:audio/wav;base64," + ("A" * (session_console.MAX_PERSISTED_AB_URI_CHARS + 500))
    huge_points = [{"bar": i, "lufs": -12.0} for i in range(session_console.MAX_PERSISTED_ENERGY_POINTS + 100)]
    state_store.save_state(
        session_console.TELEMETRY_STATE_NAMESPACE,
        {
            "ab_audio": {
                "label": "Tampered",
                "before_uri": huge_uri,
                "after_uri": "data:audio/wav;base64,AAAA",
            },
            "energy": {
                "sections": [{"name": f"S{i}", "start_bar": i, "end_bar": i + 1} for i in range(600)],
                "current": huge_points,
                "reference": huge_points,
                "axis_unit": "bar",
            },
            "updated_at": 500.0,
            "field_updated_at": {"ab_audio": 500.0, "energy": 500.0},
        },
        base_dir=state_dir,
    )
    with session_console._TELEMETRY_LOCK:
        session_console._TELEMETRY.clear()
        session_console._TELEMETRY_TS.clear()

    loaded = session_console.get_telemetry()
    assert loaded["ab_audio"]["before_uri"] is None
    assert loaded["ab_audio"]["before_preview_omitted"] is True
    assert loaded["ab_audio"]["after_uri"] == "data:audio/wav;base64,AAAA"
    assert len(loaded["energy"]["sections"]) == session_console.MAX_PERSISTED_ENERGY_POINTS
    assert len(loaded["energy"]["current"]) == session_console.MAX_PERSISTED_ENERGY_POINTS
    assert len(loaded["energy"]["reference"]) == session_console.MAX_PERSISTED_ENERGY_POINTS
    session_console.clear_telemetry()


def test_edm_p0_1_audio_synthesize_oneshot_new_kinds_and_pitch_locked_riser(tmp_path: Path):
    import anyio
    from mcp.client import Client
    from fl_studio_mcp import audio_synth

    reg = _ToolCollector()
    audio_tools.register(reg)
    synth_fn = reg.tools["audio_synthesize_oneshot"]

    # 1. clap, crash, downlifter, and pitched riser work via audio_synthesize_oneshot
    clap_wav = tmp_path / "clap.wav"
    res_clap = synth_fn(kind="clap", output_path=str(clap_wav), spread_ms=14.0, brightness=0.8)
    assert res_clap["ok"] is True and res_clap["kind"] == "clap" and res_clap["spread_ms"] == pytest.approx(14.0)
    assert clap_wav.is_file()

    clap_snap_wav = tmp_path / "clap_snap.wav"
    res_clap_snap = synth_fn(kind="clap", output_path=str(clap_snap_wav), punch=1.0)
    assert res_clap_snap["ok"] is True and res_clap_snap["spread_ms"] == pytest.approx(6.0)

    crash_wav = tmp_path / "crash.wav"
    res_crash = synth_fn(kind="crash", output_path=str(crash_wav), brightness=0.9, duration_sec=1.0)
    assert res_crash["ok"] is True and res_crash["kind"] == "crash" and res_crash["brightness"] == pytest.approx(0.9)

    down_wav = tmp_path / "downlifter.wav"
    res_down = synth_fn(
        kind="downlifter", output_path=str(down_wav), style="pitch_down",
        root_note="F2", duration_bars=1.0, bpm=140.0,
    )
    f2_hz = audio_synth.note_to_hz("F2")
    assert res_down["ok"] is True and res_down["kind"] == "downlifter"
    assert res_down["fundamental_hz"] == pytest.approx(f2_hz, abs=0.05)

    # 2. Compact MCP router fl_audio(action='synthesize_oneshot', kind='riser', style='pitch_up', root_note='F2')
    # validates Literal kinds and pitch-locks within +-5 cents!
    riser_wav = tmp_path / "riser_f2.wav"
    app = server.build_app(toolsets="compact")

    async def _call_riser() -> Any:
        async with Client(app) as client:
            return await client.call_tool(
                "fl_audio",
                {
                    "action": "synthesize_oneshot",
                    "args": {
                        "kind": "riser",
                        "output_path": str(riser_wav),
                        "style": "pitch_up",
                        "root_note": "F2",
                        "duration_bars": 2.0,
                        "bpm": 140.0,
                    },
                },
            )

    mcp_res = anyio.run(_call_riser)
    assert not mcp_res.is_error, mcp_res.content
    sc = mcp_res.structured_content
    assert sc["ok"] is True
    assert sc["root_note"] == "F2"
    assert sc["fundamental_hz"] == pytest.approx(f2_hz, abs=0.05)
    assert sc["start_hz"] == pytest.approx(f2_hz, abs=0.05)

    # Measure actual rendered WAV fundamental in the initial 12% anchor -> within +-5 cents of F2!
    if importlib.util.find_spec("numpy") and importlib.util.find_spec("soundfile"):
        import numpy as np
        import soundfile as sf

        data, sr = sf.read(str(riser_wav), always_2d=True, dtype="float64")
        anchor = data[int(0.015 * sr) : int(0.11 * len(data))].mean(axis=1)
        seg = anchor * np.hanning(len(anchor))
        nfft = 1 << 20
        spec = np.abs(np.fft.rfft(seg, nfft))
        freqs = np.fft.rfftfreq(nfft, 1.0 / sr)
        band = (freqs >= 60.0) & (freqs <= 130.0)
        measured_hz = float(freqs[band][int(np.argmax(spec[band]))])
        cents_err = abs(1200.0 * math.log2(measured_hz / f2_hz))
        assert cents_err <= 5.0, f"riser pitch drifted {cents_err:.1f} cents from F2 ({f2_hz:.2f} Hz vs {measured_hz:.2f} Hz)"


def test_beatmaker_p1_9_search_samples_category_hihat_and_mp1_sec13_delivery_check(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
):
    import anyio
    from mcp.client import Client
    from fl_studio_mcp import loudness, sample_library

    # 1. Beatmaker P1 #9: fl_audio(action='search_samples', args={'category': 'hihat'}) normalizes to 'hat' with no ValidationError!
    seen_cats: list[Any] = []

    def _fake_search(**kw: Any) -> dict[str, Any]:
        seen_cats.append(kw.get("category"))
        return {"ok": True, "returned": 1, "results": [{"path": "hat01.wav", "category": kw.get("category")}]}

    monkeypatch.setattr(sample_library, "search_samples", _fake_search)
    app = server.build_app(toolsets="compact")

    async def _call_search() -> Any:
        async with Client(app) as client:
            return await client.call_tool(
                "fl_audio",
                {"action": "search_samples", "args": {"category": "hihat", "limit": 5}},
            )

    res = anyio.run(_call_search)
    assert not res.is_error, res.content
    assert seen_cats == ["hat"]
    assert res.structured_content["results"][0]["category"] == "hat"

    # 2. MP1-SEC-13: audio_delivery_check uses guarded Path for both is_file() and report(str(guarded), -14.0),
    # supporting `~` expansion cleanly and blocking sensitive paths!
    fake_home = tmp_path / "home"
    master_wav = _write_wav(fake_home / "master.wav", seconds=0.5)
    monkeypatch.setenv("HOME", str(fake_home))
    monkeypatch.setenv("USERPROFILE", str(fake_home))

    seen_report_paths: list[str] = []
    real_report = loudness.report

    def _spy_report(p: str, target_lufs: float = -14.0) -> dict[str, Any]:
        seen_report_paths.append(p)
        return real_report(p, target_lufs)

    monkeypatch.setattr(loudness, "report", _spy_report)
    reg = _ToolCollector()
    audio_tools.register(reg)
    chk = reg.tools["audio_delivery_check"]("~/master.wav")
    assert chk["ok"] is True
    assert seen_report_paths == [str(master_wav.resolve())]

    with pytest.raises(ValueError):
        reg.tools["audio_delivery_check"]("~/.ssh/id_rsa")
