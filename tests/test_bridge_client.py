"""Unit tests for adaptive bridge IPC polling, newline-delimited partial-write
safety, and heartbeat sync telemetry piggybacking."""

from __future__ import annotations

import importlib.util
import json
import time
from pathlib import Path
from types import SimpleNamespace

import pytest

from fl_studio_mcp import bridge_client, protocol
from fl_studio_mcp.bridge_client import (
    POLL_INITIAL,
    POLL_INTERVAL,
    POLL_MID,
    BridgeClient,
    _adaptive_poll_interval,
    _read_object,
)

BRIDGE_SCRIPT = Path(__file__).resolve().parents[1] / "fl_bridge" / "device_FLStudioMCP.py"


def _load_bridge(name: str = "flmcp_bridge_client_unit"):
    spec = importlib.util.spec_from_file_location(name, BRIDGE_SCRIPT)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_adaptive_poll_interval_schedule_and_compat_constant():
    assert POLL_INITIAL == 0.002
    assert POLL_MID == 0.005
    assert POLL_INTERVAL == 0.008

    assert _adaptive_poll_interval(0.0) == 0.002
    assert _adaptive_poll_interval(0.049) == 0.002
    assert _adaptive_poll_interval(0.050) == 0.005
    assert _adaptive_poll_interval(0.199) == 0.005
    assert _adaptive_poll_interval(0.200) == 0.008
    assert _adaptive_poll_interval(1.500) == 0.008


def test_wait_for_response_uses_adaptive_backoff(tmp_path, monkeypatch):
    client = BridgeClient(timeout=1.0, bridge_dir=tmp_path)
    monkeypatch.setattr(client, "_wake_sender", None)
    monkeypatch.setattr(client, "_require_heartbeat", lambda _a, _d: {"protocol": protocol.PROTOCOL, "ts": time.time()})

    clock = [100.0]
    sleeps: list[float] = []

    def fake_monotonic() -> float:
        return clock[0]

    def fake_sleep(dt: float) -> None:
        sleeps.append(round(dt, 6))
        clock[0] += dt
        # Deliver the response after we have crossed both 50 ms and 200 ms thresholds.
        if clock[0] - 100.0 >= 0.22:
            client.response_file.write_text(
                json.dumps({"id": 7, "ok": True, "result": {"fast": True}}) + "\n",
                encoding="utf-8",
            )

    monkeypatch.setattr(bridge_client.time, "monotonic", fake_monotonic)
    monkeypatch.setattr(bridge_client.time, "sleep", fake_sleep)

    res = client._wait_for_response("meta.ping", 7, deadline=101.0)
    assert res["ok"] is True and res["result"] == {"fast": True}

    # Verify all three backoff tiers appeared in ascending order: 2 ms -> 5 ms -> 8 ms.
    tiers = []
    for dt in sleeps:
        if not tiers or tiers[-1] != dt:
            tiers.append(dt)
    assert tiers == [0.002, 0.005, 0.008], f"Unexpected adaptive backoff tiers: {tiers}"


def test_partial_write_retry_and_legacy_no_newline_compatibility(tmp_path, monkeypatch):
    # Direct _read_object checks on truncated vs complete payloads.
    resp = tmp_path / protocol.RESPONSE_NAME
    resp.write_bytes(b'{"id": 42, "ok": tr')
    assert _read_object(resp) == {}

    # Nested-object truncation ending in '}' without outer closing brace or '\n'.
    resp.write_bytes(b'{"id": 42, "ok": true, "result": {"a": 1}')
    assert _read_object(resp) == {}

    # Backwards-compatible legacy bridge output omitting trailing '\n'.
    resp.write_bytes(b'{"id": 42, "ok": true, "result": {"legacy": true}}')
    assert _read_object(resp) == {"id": 42, "ok": True, "result": {"legacy": True}}

    # Modern bridge output with trailing '\n'.
    resp.write_bytes(b'{"id": 42, "ok": true, "result": {"modern": true}}\n')
    assert _read_object(resp) == {"id": 42, "ok": True, "result": {"modern": True}}

    # End-to-end _wait_for_response retries across mid-write truncations, then succeeds.
    client = BridgeClient(timeout=1.0, bridge_dir=tmp_path)
    monkeypatch.setattr(client, "_wake_sender", None)
    monkeypatch.setattr(client, "_require_heartbeat", lambda _a, _d: {"protocol": protocol.PROTOCOL, "ts": time.time()})

    stages = iter([
        b"",
        b'{"id":99,"ok":t',
        b'{"id":99,"ok":true,"result":{"x":1}',
        b'{"id":99,"ok":true,"result":{"x":1}}\n',
    ])
    polls = [0]
    real_read = bridge_client._read_object

    def staged_read(path: Path) -> dict:
        if path == client.response_file:
            polls[0] += 1
            chunk = next(stages, None)
            if chunk is not None:
                path.write_bytes(chunk)
        return real_read(path)

    monkeypatch.setattr(bridge_client, "_read_object", staged_read)
    monkeypatch.setattr(bridge_client.time, "sleep", lambda _dt: None)

    out = client._wait_for_response("test.partial", 99, deadline=time.monotonic() + 1.0)
    assert out == {"id": 99, "ok": True, "result": {"x": 1}}
    assert polls[0] == 4

    # Permanently truncated response never gets accepted and raises RPCError on timeout.
    resp.write_bytes(b'{"id": 100, "ok": true, "result": ')
    monkeypatch.setattr(bridge_client, "_read_object", real_read)
    with pytest.raises(protocol.RPCError, match="no response within"):
        client._wait_for_response("test.partial_timeout", 100, deadline=time.monotonic() + 0.02)


def test_last_heartbeat_metadata_returns_sync_telemetry_and_caches_last_valid(tmp_path):
    client = BridgeClient(bridge_dir=tmp_path)
    assert client.last_heartbeat_metadata() == {}
    assert client.last_heartbeat_metadata(include_stale=True) == {}

    hb_payload = {
        "protocol": protocol.PROTOCOL,
        "bridge_version": "1.2.0",
        "ts": time.time(),
        "last_id": 10,
        "changed_flag": 1,
        "project_title": "Midnight Groove",
    }
    client.heartbeat_file.write_text(json.dumps(hb_payload) + "\n", encoding="utf-8")

    meta = client.last_heartbeat_metadata()
    assert meta["changed_flag"] == 1
    assert meta["project_title"] == "Midnight Groove"
    assert meta["stale"] is False
    # Returned dict must be a defensive copy.
    meta["changed_flag"] = 999
    assert client.last_heartbeat_metadata()["changed_flag"] == 1

    # Updating on-disk heartbeat refreshes metadata immediately.
    hb_payload["changed_flag"] = 0
    hb_payload["project_title"] = "Midnight Groove v2"
    hb_payload["ts"] = time.time()
    client.heartbeat_file.write_text(json.dumps(hb_payload) + "\n", encoding="utf-8")
    updated = client.last_heartbeat_metadata()
    assert updated["changed_flag"] == 0
    assert updated["project_title"] == "Midnight Groove v2"
    assert updated["stale"] is False

    # WR1-L1: When heartbeat ages out, default call returns {}; include_stale=True returns cached with stale=True.
    client.heartbeat_file.write_text(json.dumps({"protocol": protocol.PROTOCOL, "ts": 1}) + "\n", encoding="utf-8")
    assert not client.is_connected()
    assert client.last_heartbeat_metadata() == {}

    cached = client.last_heartbeat_metadata(include_stale=True)
    assert cached["changed_flag"] == 0
    assert cached["project_title"] == "Midnight Groove v2"
    assert cached["stale"] is True
    # Returned stale copy must also be defensive.
    cached["project_title"] = "mutated"
    assert client.last_heartbeat_metadata(include_stale=True)["project_title"] == "Midnight Groove v2"


def test_bridge_writes_newline_delimiters_and_heartbeat_sync_telemetry(tmp_path, monkeypatch):
    bridge = _load_bridge("flmcp_bridge_telemetry_test")
    monkeypatch.setattr(bridge, "SCRIPT_DIR", tmp_path)
    monkeypatch.setattr(bridge, "COMMAND_FILE", tmp_path / protocol.COMMAND_NAME)
    monkeypatch.setattr(bridge, "RESPONSE_FILE", tmp_path / protocol.RESPONSE_NAME)
    monkeypatch.setattr(bridge, "HEARTBEAT_FILE", tmp_path / protocol.HEARTBEAT_NAME)
    monkeypatch.setattr(bridge, "LOG_FILE", tmp_path / "fLMCP_log.txt")
    monkeypatch.setattr(bridge, "ui", SimpleNamespace(getVersion=lambda: "FL Studio 26.2.0"))
    monkeypatch.setitem(bridge._HANDLERS, "test.ok", lambda _p: {"pong": True})

    # 1) Modern FL 2026: both getChangedFlag and getProjectTitle exist.
    monkeypatch.setattr(
        bridge,
        "general",
        SimpleNamespace(
            getVersion=lambda: 45,
            getChangedFlag=lambda: 1,
            getProjectTitle=lambda: "Neon Nights",
        ),
    )
    bridge._last_heartbeat = float("-inf")
    bridge._write_heartbeat(force=True)
    raw_hb = bridge.HEARTBEAT_FILE.read_bytes()
    assert raw_hb.endswith(b"\n")
    hb = json.loads(raw_hb.decode("utf-8"))
    assert hb["changed_flag"] == 1
    assert hb["project_title"] == "Neon Nights"

    # Response file also ends with trailing '\n'.
    bridge.COMMAND_FILE.write_bytes(protocol.encode_command(1234, {"action": "test.ok"}))
    bridge._run_bridge_tick()
    raw_resp = bridge.RESPONSE_FILE.read_bytes()
    assert raw_resp.endswith(b"\n")
    resp = json.loads(raw_resp.decode("utf-8"))
    assert resp["id"] == 1234 and resp["ok"] is True and resp["result"] == {"pong": True}

    # Client reads bridge-written heartbeat sync metadata seamlessly.
    client = BridgeClient(bridge_dir=tmp_path)
    meta = client.last_heartbeat_metadata()
    assert meta["changed_flag"] == 1
    assert meta["project_title"] == "Neon Nights"

    # 2) Older FL 2024: lacks getChangedFlag and getProjectTitle -> never fails!
    monkeypatch.setattr(bridge, "general", SimpleNamespace(getVersion=lambda: 35))
    bridge._last_heartbeat = float("-inf")
    bridge._write_heartbeat(force=True)
    hb_old = json.loads(bridge.HEARTBEAT_FILE.read_text(encoding="utf-8"))
    assert hb_old["changed_flag"] is None
    assert "project_title" not in hb_old

    # 3) Raising getChangedFlag / getProjectTitle never crashes heartbeat write.
    def _boom():
        raise RuntimeError("FL busy")

    monkeypatch.setattr(
        bridge,
        "general",
        SimpleNamespace(getVersion=lambda: 45, getChangedFlag=_boom, getProjectTitle=_boom),
    )
    bridge._last_heartbeat = float("-inf")
    bridge._write_heartbeat(force=True)
    hb_err = json.loads(bridge.HEARTBEAT_FILE.read_text(encoding="utf-8"))
    assert hb_err["changed_flag"] is None
    assert "project_title" not in hb_err
