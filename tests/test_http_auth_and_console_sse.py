"""Tests for Production Remote MCP 2.x Bearer Auth and Session Console 3.0 SSE."""

from __future__ import annotations

import asyncio
import http.client
import json
import socket
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Any

import httpx
import pytest
import uvicorn

from fl_studio_mcp import console_server, http_auth, server, session_console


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


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


# ---------------------------------------------------------------------------
# 1. http_auth unit tests
# ---------------------------------------------------------------------------


def test_static_bearer_token_verifier_validation_and_constant_time():
    verifier = http_auth.StaticBearerTokenVerifier(
        ["alpha-studio-secret-01", "beta-studio-secret-02"],
        client_id="remote-mac",
        scopes=["flmcp", "mix"],
        resource="http://127.0.0.1:8765/mcp",
    )
    assert verifier.token_count == 2

    tok_a = asyncio.run(verifier.verify_token("alpha-studio-secret-01"))
    tok_b = asyncio.run(verifier.verify_token("beta-studio-secret-02"))
    assert tok_a is not None and tok_a.client_id == "remote-mac"
    assert tok_a.scopes == ["flmcp", "mix"]
    assert tok_a.resource == "http://127.0.0.1:8765/mcp"
    assert tok_b is not None and tok_b.token == "beta-studio-secret-02"

    assert asyncio.run(verifier.verify_token("")) is None
    assert asyncio.run(verifier.verify_token("wrong-studio-secret-99")) is None
    assert asyncio.run(verifier.verify_token("alpha-studio-secret-01 ")) is None

    # Guard rails on invalid constructor arguments
    with pytest.raises(ValueError, match="iterable"):
        http_auth.StaticBearerTokenVerifier("bare-string-not-list")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="at least one"):
        http_auth.StaticBearerTokenVerifier([])
    with pytest.raises(ValueError, match="too short"):
        http_auth.StaticBearerTokenVerifier(["short"])
    with pytest.raises(ValueError, match="whitespace"):
        http_auth.StaticBearerTokenVerifier([" leading-space-token"])
    with pytest.raises(ValueError, match="printable"):
        http_auth.StaticBearerTokenVerifier(["bad\ntoken-123456"])


def test_build_transport_security_hosts_ipv6_and_env(monkeypatch):
    monkeypatch.setenv(http_auth.ALLOWED_HOSTS_ENV, "studio.ts.net, daw.local:9999")
    ts = http_auth.build_transport_security(
        "100.64.0.42",
        8765,
        extra_allowed_hosts=["mixing-mac.tailnet.ts.net"],
    )
    assert ts.enable_dns_rebinding_protection is True
    assert "127.0.0.1:8765" in ts.allowed_hosts
    assert "localhost:8765" in ts.allowed_hosts
    assert "[::1]:8765" in ts.allowed_hosts
    assert "100.64.0.42:8765" in ts.allowed_hosts
    assert "mixing-mac.tailnet.ts.net:8765" in ts.allowed_hosts
    assert "studio.ts.net:8765" in ts.allowed_hosts
    assert "daw.local:9999" in ts.allowed_hosts
    assert "http://100.64.0.42:8765" in ts.allowed_origins
    assert "https://studio.ts.net:8765" in ts.allowed_origins

    # Ephemeral port=0 uses wildcard port pattern supported by MCP TransportSecurityMiddleware
    ts0 = http_auth.build_transport_security("::1", 0)
    assert ts0.enable_dns_rebinding_protection is True
    assert "127.0.0.1:*" in ts0.allowed_hosts
    assert "[::1]:*" in ts0.allowed_hosts


def test_resolve_http_auth_precedence_and_fail_closed_remote(monkeypatch):
    monkeypatch.delenv(http_auth.HTTP_TOKEN_ENV, raising=False)

    # 1. Pure loopback without token -> optional auth, DNS rebinding still enabled
    loop = http_auth.resolve_http_auth(host="127.0.0.1", port=8765, allow_remote=False)
    assert loop["auth_enabled"] is False
    assert loop["token"] is None
    assert loop["token_verifier"] is None
    assert loop["auth_settings"] is None
    assert loop["transport_security"].enable_dns_rebinding_protection is True

    # 2. allow_remote=True without token -> FAIL-CLOSED auto-generated strong bearer token!
    remote_auto = http_auth.resolve_http_auth(host="0.0.0.0", port=8765, allow_remote=True)
    assert remote_auto["auth_enabled"] is True
    assert remote_auto["auto_generated"] is True
    assert remote_auto["token_source"] == "generated"
    assert isinstance(remote_auto["token"], str) and len(remote_auto["token"]) >= 32
    assert remote_auto["token_verifier"] is not None
    assert remote_auto["auth_settings"] is not None
    assert remote_auto["auth_settings"].validate_token_resource is True

    # 3. allow_remote=True with allow_insecure_no_auth=True -> explicitly unauthenticated
    remote_insecure = http_auth.resolve_http_auth(
        host="0.0.0.0", port=8765, allow_remote=True, allow_insecure_no_auth=True
    )
    assert remote_insecure["auth_enabled"] is False
    assert remote_insecure["auto_generated"] is False

    # 4. FLMCP_HTTP_TOKEN env var is honored and explicit token overrides env var
    monkeypatch.setenv(http_auth.HTTP_TOKEN_ENV, "env-secret-token-abcdef")
    from_env = http_auth.resolve_http_auth(host="127.0.0.1", port=8765, allow_remote=False)
    assert from_env["auth_enabled"] is True
    assert from_env["token_source"] == "env"
    assert from_env["token"] == "env-secret-token-abcdef"

    from_arg = http_auth.resolve_http_auth(
        host="0.0.0.0", port=8765, token="explicit-arg-token-987654", allow_remote=True
    )
    assert from_arg["auth_enabled"] is True
    assert from_arg["token_source"] == "argument"
    assert from_arg["auto_generated"] is False
    assert from_arg["token"] == "explicit-arg-token-987654"


# ---------------------------------------------------------------------------
# 2. Real Live Streamable HTTP MCP 2.x Bearer Auth E2E (httpx + real uvicorn)
# ---------------------------------------------------------------------------


def test_build_app_requires_matching_verifier_and_auth_settings():
    cfg = http_auth.resolve_http_auth(host="127.0.0.1", port=8765, token="valid-studio-token-1234")
    with pytest.raises(ValueError, match="both be provided"):
        server.build_app(token_verifier=cfg["token_verifier"])
    with pytest.raises(ValueError, match="both be provided"):
        server.build_app(auth_settings=cfg["auth_settings"])


def test_server_main_wires_remote_auth_into_build_app(monkeypatch):
    captured: dict[str, Any] = {}

    class _FakeApp:
        def run(self, *args: Any, **kwargs: Any) -> None:
            captured["run"] = (args, kwargs)

    def _spy_build_app(
        *,
        toolsets: str | None = None,
        token_verifier: Any = None,
        auth_settings: Any = None,
        transport_security: Any = None,
    ) -> _FakeApp:
        captured["token_verifier"] = token_verifier
        captured["auth_settings"] = auth_settings
        captured["transport_security"] = transport_security
        return _FakeApp()

    monkeypatch.delenv(http_auth.HTTP_TOKEN_ENV, raising=False)
    monkeypatch.setattr(server, "build_app", _spy_build_app)
    monkeypatch.setattr(server.sys, "platform", "linux")

    server.main(transport="streamable-http", host="0.0.0.0", port=8910, allow_remote=True)
    assert isinstance(captured["token_verifier"], http_auth.StaticBearerTokenVerifier)
    assert captured["auth_settings"] is not None
    assert captured["transport_security"].enable_dns_rebinding_protection is True
    assert captured["run"] == ((), {"transport": "streamable-http", "host": "0.0.0.0", "port": 8910})


def test_live_streamable_http_bearer_auth_e2e_real_tcp_server():
    """Spin up a real uvicorn Streamable HTTP server and verify 401/401/421/200 via httpx."""
    port = _free_port()
    secret = "live-tcp-studio-bearer-token-2026"
    cfg = http_auth.resolve_http_auth(host="127.0.0.1", port=port, token=secret, allow_remote=False)
    mcp_app = server.build_app(
        toolsets="compact",
        token_verifier=cfg["token_verifier"],
        auth_settings=cfg["auth_settings"],
        transport_security=cfg["transport_security"],
    )
    asgi_app = mcp_app.streamable_http_app(json_response=True, host="127.0.0.1")

    uv_config = uvicorn.Config(asgi_app, host="127.0.0.1", port=port, log_level="error")
    uv_server = uvicorn.Server(uv_config)
    uv_server.install_signal_handlers = lambda: None  # type: ignore[method-assign]
    thread = threading.Thread(target=uv_server.run, daemon=True)
    thread.start()

    deadline = time.monotonic() + 8.0
    while not uv_server.started and time.monotonic() < deadline:
        time.sleep(0.02)
    assert uv_server.started, "uvicorn failed to start in time"

    base_url = f"http://127.0.0.1:{port}"
    init_payload = {
        "jsonrpc": "2.0",
        "id": 1,
        "method": "initialize",
        "params": {
            "protocolVersion": "2025-03-26",
            "capabilities": {},
            "clientInfo": {"name": "flmcp-auth-test", "version": "2.0"},
        },
    }
    common_headers = {
        "Content-Type": "application/json",
        "Accept": "application/json, text/event-stream",
    }

    try:
        with httpx.Client(base_url=base_url, timeout=5.0) as client:
            # 1. Missing Authorization header -> 401 Unauthorized
            r_missing = client.post("/mcp", json=init_payload, headers=common_headers)
            assert r_missing.status_code == 401
            assert "Bearer" in (r_missing.headers.get("www-authenticate") or "")

            # 2. Wrong Bearer token -> 401 Unauthorized
            r_wrong = client.post(
                "/mcp",
                json=init_payload,
                headers={**common_headers, "Authorization": "Bearer totally-wrong-secret-token"},
            )
            assert r_wrong.status_code == 401

            # 3. Evil Host header (DNS rebinding) even with valid token -> 421 Misdirected Request
            r_host = client.post(
                "/mcp",
                json=init_payload,
                headers={
                    **common_headers,
                    "Host": f"attacker.invalid:{port}",
                    "Authorization": f"Bearer {secret}",
                },
            )
            assert r_host.status_code == 421

            # 4. Valid Bearer token -> 200 MCP initialize + tools/list!
            r_init = client.post(
                "/mcp",
                json=init_payload,
                headers={**common_headers, "Authorization": f"Bearer {secret}"},
            )
            assert r_init.status_code == 200, r_init.text
            init_data = r_init.json()
            assert init_data["result"]["serverInfo"]["name"] == "flmcp"
            session_id = r_init.headers.get("mcp-session-id")
            assert session_id

            r_tools = client.post(
                "/mcp",
                json={"jsonrpc": "2.0", "id": 2, "method": "tools/list", "params": {}},
                headers={
                    **common_headers,
                    "Authorization": f"Bearer {secret}",
                    "mcp-session-id": session_id,
                },
            )
            assert r_tools.status_code == 200, r_tools.text
            tools = r_tools.json()["result"]["tools"]
            assert len(tools) == 15
            assert any(t["name"] == "fl_ping" for t in tools)
    finally:
        uv_server.should_exit = True
        thread.join(timeout=5.0)


# ---------------------------------------------------------------------------
# 3. Session Console 3.0 Real-Time SSE Endpoint & Security Tests
# ---------------------------------------------------------------------------


def _make_state(bpm: float = 128.0, **extra: Any) -> dict[str, Any]:
    state: dict[str, Any] = {
        "ok": True,
        "resource_uri": session_console.CONSOLE_RESOURCE_URI,
        "mode": "flat",
        "project": {"name": "SSE Studio", "path": "/studio/SSE.flp", "bpm": bpm},
        "bridge": {"connected": True, "status": "online"},
        "transport": {"playing": True, "recording": False, "bpm": bpm, "bar": 4.0},
        "meters": {"lufs_integrated": -10.5, "true_peak_db": -1.2, "correlation": 0.84, "peak_l": -2.4, "peak_r": -2.1},
        "versions": [],
        "journal": [],
        "takes": [],
        "jobs": [],
        "tools": dict(session_console.ALL_DEFAULT_TOOLS),
        "tool_actions": {},
    }
    state.update(extra)
    return state


def test_console_sse_security_invariants_and_methods():
    with console_server.ConsoleServer(port=0, state_provider=lambda _pp: _make_state()) as srv:
        events_url = f"{srv.url}api/events"

        # 1. Missing token -> 403 invalid_token
        st, _, body = _http_req(events_url)
        assert st == 403 and json.loads(body)["error"] == "invalid_token"

        # 2. Wrong query token -> 403 invalid_token
        st, _, body = _http_req(f"{events_url}?token=wrong-secret")
        assert st == 403 and json.loads(body)["error"] == "invalid_token"

        # 3. Wrong X-FLMCP-Token header fails even when query ?token= is valid (header is authoritative)
        st, _, body = _http_req(
            f"{events_url}?token={urllib.parse.quote(srv.token)}",
            headers={console_server.TOKEN_HEADER: "wrong-header-token"},
        )
        assert st == 403 and json.loads(body)["error"] == "invalid_token"

        # 4. Bad Origin (CSRF) -> 403 forbidden_origin
        st, _, body = _http_req(
            f"{events_url}?token={urllib.parse.quote(srv.token)}",
            headers={"Origin": "https://evil.example"},
        )
        assert st == 403 and json.loads(body)["error"] == "forbidden_origin"

        # 5. Cross-site Sec-Fetch-Site -> 403 forbidden_fetch_site
        st, _, body = _http_req(
            f"{events_url}?token={urllib.parse.quote(srv.token)}",
            headers={"Sec-Fetch-Site": "cross-site"},
        )
        assert st == 403 and json.loads(body)["error"] == "forbidden_fetch_site"

        # 6. Bad Host (DNS rebinding) -> 403 forbidden_host
        conn = http.client.HTTPConnection("127.0.0.1", srv.port, timeout=5)
        try:
            conn.putrequest("GET", f"/api/events?token={urllib.parse.quote(srv.token)}", skip_host=True)
            conn.putheader("Host", f"evil.example:{srv.port}")
            conn.endheaders()
            resp = conn.getresponse()
            raw = resp.read()
            assert resp.status == 403 and json.loads(raw)["error"] == "forbidden_host"
        finally:
            conn.close()

        # 7. Sensitive ?project_path= rejected -> 400
        bad_pp = urllib.parse.urlencode({"token": srv.token, "project_path": str(Path.home() / ".ssh" / "id_rsa")})
        st, _, body = _http_req(f"{events_url}?{bad_pp}")
        assert st == 400 and json.loads(body)["ok"] is False

        # 8. POST /api/events -> 405 method_not_allowed
        st, _, body = _http_req(
            events_url,
            method="POST",
            headers={console_server.TOKEN_HEADER: srv.token, "Content-Type": "application/json"},
            body=b"{}",
        )
        assert st == 405 and json.loads(body)["error"] == "method_not_allowed"


def test_console_sse_realtime_push_latency_and_action_broadcast():
    current_bpm = [128.0]

    def provider(_pp: str | None) -> dict[str, Any]:
        return _make_state(bpm=current_bpm[0])

    def dispatcher(name: str, _args: dict[str, Any]) -> dict[str, Any]:
        current_bpm[0] = 142.0
        return {"ok": True, "action": name}

    with console_server.ConsoleServer(
        port=0,
        dispatcher=dispatcher,
        state_provider=provider,
        sse_heartbeat_sec=5.0,
    ) as srv:
        # Connect using ?token= query param (same path as browser EventSource) AND test double-slash normalization!
        sse_url = f"{srv.url}/api/events?token={urllib.parse.quote(srv.token)}"
        events: list[tuple[float, str, dict[str, Any]]] = []
        headers_seen: dict[str, str] = {}
        first_frame = threading.Event()
        second_frame = threading.Event()
        third_frame = threading.Event()
        err: list[str] = []

        def _reader() -> None:
            try:
                req = urllib.request.Request(sse_url, headers={"Accept": "text/event-stream"})
                with urllib.request.urlopen(req, timeout=5.0) as resp:
                    headers_seen.update({k.lower(): v for k, v in resp.headers.items()})
                    cur_event = "message"
                    for raw_line in resp:
                        line = raw_line.decode("utf-8", errors="replace").strip()
                        if line.startswith("event:"):
                            cur_event = line.split(":", 1)[1].strip()
                        elif line.startswith("data:"):
                            payload = json.loads(line.split(":", 1)[1].strip())
                            events.append((time.perf_counter(), cur_event, payload))
                            if len(events) == 1:
                                first_frame.set()
                            elif len(events) == 2:
                                second_frame.set()
                            elif len(events) >= 3:
                                third_frame.set()
                                break
            except Exception as exc:  # noqa: BLE001
                err.append(str(exc))
                first_frame.set()
                second_frame.set()
                third_frame.set()

        th = threading.Thread(target=_reader, daemon=True)
        th.start()
        assert first_frame.wait(timeout=3.0), f"initial SSE frame timed out: {err}"
        assert not err, err
        assert "text/event-stream" in headers_seen.get("content-type", "")
        assert "no-cache" in headers_seen.get("cache-control", "")
        assert headers_seen.get("x-accel-buffering") == "no"
        assert headers_seen.get("x-frame-options") == "DENY"
        assert events[0][1] == "state"
        assert events[0][2]["project"]["bpm"] == 128.0

        # Frame 2: notify_state_changed pushes in < 100 ms!
        current_bpm[0] = 135.0
        t_notify = time.perf_counter()
        notified = srv.notify_state_changed("tempo_update")
        assert notified == 1
        assert second_frame.wait(timeout=2.0), f"notify SSE frame timed out: {err}"
        push_latency_ms = (events[1][0] - t_notify) * 1000.0
        assert push_latency_ms < 100.0, f"SSE push too slow: {push_latency_ms:.2f} ms"
        assert events[1][2]["project"]["bpm"] == 135.0

        # Frame 3: POST /api/action broadcasts refreshed state automatically in < 100 ms!
        t_action = time.perf_counter()
        st, _, raw = _http_req(
            f"{srv.url}api/action",
            method="POST",
            headers={"Content-Type": "application/json", console_server.TOKEN_HEADER: srv.token},
            body=json.dumps({"name": "fl_take_list", "arguments": {}}).encode("utf-8"),
        )
        assert st == 200 and json.loads(raw)["ok"] is True
        assert third_frame.wait(timeout=2.0), f"action broadcast frame timed out: {err}"
        action_push_ms = (events[2][0] - t_action) * 1000.0
        assert action_push_ms < 250.0
        assert events[2][2]["project"]["bpm"] == 142.0

        th.join(timeout=2.0)


def test_console_sse_heartbeat_subscriber_cap_and_non_blocking_stop():
    srv = console_server.ConsoleServer(
        port=0,
        state_provider=lambda _pp: _make_state(),
        sse_heartbeat_sec=0.08,
        max_sse_subscribers=2,
    )
    srv.start()
    heartbeat_seen = threading.Event()
    conns_ready = [threading.Event(), threading.Event()]
    readers: list[threading.Thread] = []

    def _open_sub(idx: int) -> None:
        req = urllib.request.Request(
            f"{srv.url}api/events",
            headers={console_server.TOKEN_HEADER: srv.token, "Accept": "text/event-stream"},
        )
        try:
            with urllib.request.urlopen(req, timeout=5.0) as resp:
                for raw_line in resp:
                    line = raw_line.decode("utf-8", errors="replace").strip()
                    if line.startswith("data:"):
                        conns_ready[idx].set()
                    elif line == ": heartbeat":
                        heartbeat_seen.set()
        except Exception:  # noqa: BLE001
            conns_ready[idx].set()

    try:
        for i in range(2):
            t = threading.Thread(target=_open_sub, args=(i,), daemon=True)
            readers.append(t)
            t.start()
        assert conns_ready[0].wait(timeout=3.0) and conns_ready[1].wait(timeout=3.0)
        assert srv.subscriber_count == 2

        # 3rd concurrent subscriber exceeds cap -> HTTP 503 too_many_subscribers
        st_cap, _, body_cap = _http_req(
            f"{srv.url}api/events",
            headers={console_server.TOKEN_HEADER: srv.token},
        )
        assert st_cap == 503 and json.loads(body_cap)["error"] == "too_many_subscribers"

        # Idle heartbeat frame arrives cleanly
        assert heartbeat_seen.wait(timeout=1.5), "expected : heartbeat keepalive frame"
    finally:
        # srv.stop() MUST wake all active SSE connections and exit promptly without hanging!
        t_stop = time.perf_counter()
        srv.stop()
        stop_sec = time.perf_counter() - t_stop
        assert stop_sec < 2.0, f"ConsoleServer.stop() hung with active SSE subscribers: {stop_sec:.2f}s"
        for t in readers:
            t.join(timeout=2.0)


def test_collect_console_state_includes_meters_and_transport(monkeypatch):
    from fl_studio_mcp import bridge_client

    session_console.clear_telemetry()
    session_console.record_meters({"integrated_lufs": -11.4, "true_peak_dbtp": -0.8, "correlation": 0.72})

    class _FakeLiveBridge:
        def is_connected(self) -> bool:
            return True

        def call(self, action: str, **_kw: Any) -> dict[str, Any]:
            if action == "project.metadata":
                return {"title": "Live Demo", "tempo": 132.0, "is_playing": True, "is_recording": False, "bar": 5}
            return {}

    monkeypatch.setattr(bridge_client, "get_client", lambda: _FakeLiveBridge())
    try:
        snap = console_server.collect_console_state()
        assert snap["transport"]["playing"] is True
        assert snap["transport"]["recording"] is False
        assert snap["transport"]["bpm"] == 132.0
        assert snap["transport"]["bar"] == 5
        assert snap["meters"]["lufs_integrated"] == -11.4
        assert snap["meters"]["true_peak_db"] == -0.8
        assert snap["meters"]["peak_l"] == -0.8
        assert snap["meters"]["peak_r"] == -0.8
        assert snap["meters"]["correlation"] == 0.72
    finally:
        session_console.clear_telemetry()
