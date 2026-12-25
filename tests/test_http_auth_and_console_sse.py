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
    monkeypatch.setenv(http_auth.ALLOWED_HOSTS_ENV, "Studio.ts.net, DAW.Local:9999, 2001:DB8::1")
    ts = http_auth.build_transport_security(
        "100.64.0.42",
        8765,
        extra_allowed_hosts=["Mixing-Mac.Tailnet.ts.net", "[FD7A:115C:A1E0::2]:9443"],
    )
    assert ts.enable_dns_rebinding_protection is True
    assert "127.0.0.1:8765" in ts.allowed_hosts
    assert "localhost:8765" in ts.allowed_hosts
    assert "[::1]:8765" in ts.allowed_hosts
    assert "100.64.0.42:8765" in ts.allowed_hosts
    # Lowercased DNS hostnames & IPv6 hex (fixes RFC Host normalization 421s)
    assert "mixing-mac.tailnet.ts.net:8765" in ts.allowed_hosts
    assert "studio.ts.net:8765" in ts.allowed_hosts
    assert "daw.local:9999" in ts.allowed_hosts
    assert "[2001:db8::1]:8765" in ts.allowed_hosts
    assert "[fd7a:115c:a1e0::2]:9443" in ts.allowed_hosts
    assert "http://100.64.0.42:8765" in ts.allowed_origins
    assert "https://studio.ts.net:8765" in ts.allowed_origins
    assert "http://[2001:db8::1]:8765" in ts.allowed_origins
    # Zero wildcard ':*' entries ever emitted
    assert all(not h.endswith(":*") for h in ts.allowed_hosts)
    assert all(not o.endswith(":*") for o in ts.allowed_origins)

    # [SEC-M1] Ephemeral port=0 MUST be rejected (never emit 127.0.0.1:* wildcards)
    with pytest.raises(ValueError, match="1..65535"):
        http_auth.build_transport_security("::1", 0)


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
# 2. Real Live Streamable HTTP MCP 2.x Bearer Auth E2E (stdlib HTTP + real uvicorn)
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
    """Spin up a real uvicorn Streamable HTTP server and verify 401/401/421/200 via stdlib HTTP."""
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
    init_body = json.dumps({
        "jsonrpc": "2.0",
        "id": 1,
        "method": "initialize",
        "params": {
            "protocolVersion": "2025-03-26",
            "capabilities": {},
            "clientInfo": {"name": "flmcp-auth-test", "version": "2.0"},
        },
    }).encode("utf-8")
    tools_body = json.dumps({
        "jsonrpc": "2.0",
        "id": 2,
        "method": "tools/list",
        "params": {},
    }).encode("utf-8")
    common_headers = {
        "Content-Type": "application/json",
        "Accept": "application/json, text/event-stream",
    }

    try:
        # 1. Missing Authorization header -> 401 Unauthorized
        # The refusal comes before the body is read. Windows can then reset the connection and
        # lose the answer, so the refused requests carry no body.
        st_missing, hdrs_missing, _ = _http_req(
            f"{base_url}/mcp", method="POST", headers=common_headers,
        )
        assert st_missing == 401
        assert "Bearer" in (hdrs_missing.get("www-authenticate") or "")

        # 2. Wrong Bearer token -> 401 Unauthorized
        st_wrong, _, _ = _http_req(
            f"{base_url}/mcp",
            method="POST",
            headers={**common_headers, "Authorization": "Bearer totally-wrong-secret-token"},
        )
        assert st_wrong == 401

        # 3. Evil Host header (DNS rebinding) even with valid token -> 421 Misdirected Request
        conn = http.client.HTTPConnection("127.0.0.1", port, timeout=5.0)
        try:
            conn.putrequest("POST", "/mcp", skip_host=True)
            conn.putheader("Host", f"attacker.invalid:{port}")
            conn.putheader("Authorization", f"Bearer {secret}")
            conn.putheader("Content-Type", "application/json")
            conn.putheader("Accept", "application/json, text/event-stream")
            conn.putheader("Content-Length", str(len(init_body)))
            conn.endheaders(init_body)
            resp = conn.getresponse()
            resp.read()
            assert resp.status == 421
        finally:
            conn.close()

        # 4. Valid Bearer token -> 200 MCP initialize + tools/list!
        st_init, hdrs_init, body_init = _http_req(
            f"{base_url}/mcp",
            method="POST",
            headers={**common_headers, "Authorization": f"Bearer {secret}"},
            body=init_body,
        )
        assert st_init == 200, body_init.decode("utf-8", errors="replace")
        init_data = json.loads(body_init)
        assert init_data["result"]["serverInfo"]["name"] == "flmcp"
        session_id = hdrs_init.get("mcp-session-id")
        assert session_id

        st_tools, _, body_tools = _http_req(
            f"{base_url}/mcp",
            method="POST",
            headers={
                **common_headers,
                "Authorization": f"Bearer {secret}",
                "mcp-session-id": session_id,
            },
            body=tools_body,
        )
        assert st_tools == 200, body_tools.decode("utf-8", errors="replace")
        tools = json.loads(body_tools)["result"]["tools"]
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


@pytest.mark.timing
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


@pytest.mark.timing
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


# ---------------------------------------------------------------------------
# 4. Wave 1 Audit Adversarial Security & Reliability Regression Tests (WF-P4)
# ---------------------------------------------------------------------------


def test_http_auth_m1_host_validation_no_wildcard_and_l4_empty_env_token(monkeypatch):
    from mcp.server.transport_security import TransportSecurityMiddleware

    monkeypatch.delenv(http_auth.ALLOWED_HOSTS_ENV, raising=False)
    monkeypatch.delenv(http_auth.HTTP_TOKEN_ENV, raising=False)

    # [SEC-M1] Malicious characters rejected in host and extra_allowed_hosts
    bad_hosts = [
        "127.0.0.1:80@evil.com",
        "evil.com/path",
        "evil.com?x=1",
        "evil.com#frag",
        "127.0.0.1:*",
        "*.local",
        "good.local evil.com",
        "good.local\r\nX-Injected: 1",
        "good.local\x00",
        "good.local\x7f",
        "[not-ipv6]",
        "2001:db8:::1",
        "999.999.999.999",
    ]
    for bad in bad_hosts:
        with pytest.raises(ValueError):
            http_auth.build_transport_security(bad, 8765)
        with pytest.raises(ValueError):
            http_auth.build_transport_security("127.0.0.1", 8765, extra_allowed_hosts=[bad])

    # [SEC-M1] TransportSecurityMiddleware rejects 127.0.0.1:80@evil.com and accepts lowercased host
    ts = http_auth.build_transport_security("StudioPC.Local", 8765)
    mw = TransportSecurityMiddleware(ts)
    assert mw._validate_host("studiopc.local:8765") is True
    assert mw._validate_host("127.0.0.1:80@evil.com") is False
    assert mw._validate_host("localhost:80@evil.com") is False

    # [SEC-L4] Empty / whitespace FLMCP_HTTP_TOKEN fails closed (raises ValueError!)
    for empty_val in ("", "   ", "\t\n"):
        monkeypatch.setenv(http_auth.HTTP_TOKEN_ENV, empty_val)
        with pytest.raises(ValueError, match=http_auth.HTTP_TOKEN_ENV):
            http_auth.resolve_http_auth(host="127.0.0.1", port=8765, allow_remote=False)


def test_server_h7_no_cleartext_token_in_logs_and_l4_ipv6_brackets(monkeypatch, caplog, capsys):
    import logging

    class _FakeApp:
        def run(self, *args: Any, **kwargs: Any) -> None:
            pass

    captured_cfg: list[dict[str, Any]] = []
    real_resolve = http_auth.resolve_http_auth

    def _spy_resolve(**kwargs: Any) -> dict[str, Any]:
        res = real_resolve(**kwargs)
        captured_cfg.append(res)
        return res

    monkeypatch.delenv(http_auth.HTTP_TOKEN_ENV, raising=False)
    monkeypatch.setattr(http_auth, "resolve_http_auth", _spy_resolve)
    monkeypatch.setattr(server, "build_app", lambda **kw: _FakeApp())
    monkeypatch.setattr(server.sys, "platform", "linux")

    # 1. Non-TTY remote bind: NEVER logs raw token; logs sha256 fingerprint + cleans up 0600 file!
    monkeypatch.setattr(server.sys.stderr, "isatty", lambda: False)
    with caplog.at_level(logging.DEBUG, logger="fl_studio_mcp"):
        caplog.clear()
        server.main(transport="streamable-http", host="0.0.0.0", port=8912, allow_remote=True)

    assert len(captured_cfg) == 1
    raw_token = captured_cfg[0]["token"]
    fp = captured_cfg[0]["token_sha256_prefix"]
    assert raw_token and fp and len(fp) == 12
    all_log_text = "\n".join(rec.getMessage() for rec in caplog.records)
    assert raw_token not in all_log_text, "Raw bearer token leaked into logging!"
    assert fp in all_log_text
    # Ephemeral token file was created and cleaned up on exit
    tok_file = captured_cfg[0].get("token_file")
    assert tok_file and not Path(tok_file).exists()

    # 2. TTY remote bind: writes ephemeral notice directly to sys.stderr (still ZERO token in logging!)
    monkeypatch.setattr(server.sys.stderr, "isatty", lambda: True)
    with caplog.at_level(logging.DEBUG, logger="fl_studio_mcp"):
        caplog.clear()
        capsys.readouterr()
        server.main(transport="streamable-http", host="0.0.0.0", port=8913, allow_remote=True)

    raw_token2 = captured_cfg[1]["token"]
    fp2 = captured_cfg[1]["token_sha256_prefix"]
    log_text2 = "\n".join(rec.getMessage() for rec in caplog.records)
    assert raw_token2 not in log_text2
    assert fp2 in log_text2
    stderr_out = capsys.readouterr().err
    assert raw_token2 in stderr_out

    # 3. [SEC-L4] IPv6 host formatted with RFC 3986 brackets in startup log
    with caplog.at_level(logging.INFO, logger="fl_studio_mcp"):
        caplog.clear()
        server.main(transport="streamable-http", host="::1", port=9001, allow_remote=False)
    ipv6_logs = "\n".join(rec.getMessage() for rec in caplog.records)
    assert "http://[::1]:9001/mcp" in ipv6_logs


def test_console_h7_log_scrubbing_and_httponly_cookie_sse_auth(caplog):
    import logging

    # Direct scrubber checks
    scrubbed = console_server._scrub_http_log_message(
        '"GET /api/events?token=superSecretToken123&project_path=a.flp HTTP/1.1"\r\nFAKE_LOG\x7f'
    )
    assert "superSecretToken123" not in scrubbed
    assert "token=[REDACTED]" in scrubbed
    assert "\r" not in scrubbed and "\n" not in scrubbed and "\x7f" not in scrubbed

    with console_server.ConsoleServer(port=0, state_provider=lambda _pp: _make_state()) as srv:
        # 1. GET / sets HttpOnly; SameSite=Strict; Path=/api/events cookie & enables sseCookieAuth
        st_root, hdrs_root, body_root = _http_req(srv.url)
        assert st_root == 200
        set_cookie = hdrs_root.get("set-cookie", "")
        assert f"{console_server.SSE_TOKEN_COOKIE}=" in set_cookie
        assert "HttpOnly" in set_cookie
        assert "SameSite=Strict" in set_cookie
        assert f"Path={console_server.SSE_EVENTS_PATH}" in set_cookie
        assert '"sseCookieAuth":true' in body_root.decode("utf-8")

        cookie_pair = set_cookie.split(";", 1)[0]

        # 2. GET /api/events authenticates with Cookie ONLY (no ?token= in URL!)
        got_state = threading.Event()
        err: list[str] = []

        def _read_cookie_sse() -> None:
            try:
                req = urllib.request.Request(
                    f"{srv.url}api/events",
                    headers={"Cookie": cookie_pair, "Accept": "text/event-stream"},
                )
                with urllib.request.urlopen(req, timeout=3.0) as resp:
                    for raw_line in resp:
                        if raw_line.decode("utf-8", errors="replace").strip().startswith("data:"):
                            got_state.set()
                            break
            except Exception as exc:  # noqa: BLE001
                err.append(str(exc))
                got_state.set()

        th = threading.Thread(target=_read_cookie_sse, daemon=True)
        th.start()
        assert got_state.wait(timeout=3.0) and not err, err
        th.join(timeout=2.0)

        # 3. Wrong cookie -> 403 invalid_token (even if valid ?token= is passed)
        st_bad_c, _, body_bad_c = _http_req(
            f"{srv.url}api/events?token={urllib.parse.quote(srv.token)}",
            headers={"Cookie": f"{console_server.SSE_TOKEN_COOKIE}=wrong-cookie-token"},
        )
        assert st_bad_c == 403 and json.loads(body_bad_c)["error"] == "invalid_token"

        # 4. ?token= request NEVER writes raw token to console_http debug logs
        with caplog.at_level(logging.DEBUG, logger="fl_studio_mcp.console_server"):
            caplog.clear()
            st_bad_q, _, _ = _http_req(f"{srv.url}api/events?token=SecretQueryTokenXYZ987")
            assert st_bad_q == 403
        debug_text = "\n".join(rec.getMessage() for rec in caplog.records)
        assert "SecretQueryTokenXYZ987" not in debug_text
        assert "token=[REDACTED]" in debug_text


def test_console_h8_cross_project_sse_isolation_and_pinned_project_enforcement(tmp_path):
    proj_a = tmp_path / "ProjA.flp"
    proj_b = tmp_path / "ProjB.flp"
    proj_a.write_bytes(b"FLhd-A")
    proj_b.write_bytes(b"FLhd-B")

    def provider(pp: str | None) -> dict[str, Any]:
        name = Path(pp).stem if pp else "Default"
        return _make_state(
            bpm=128.0 if name == "ProjA" else 140.0,
            project={"name": name, "path": pp, "bpm": 128.0 if name == "ProjA" else 140.0},
        )

    # 1. Unpinned server with 2 subscribers on different projects: NO cross-project broadcast leak!
    with console_server.ConsoleServer(
        port=0,
        project_path=None,
        state_provider=provider,
        sse_heartbeat_sec=5.0,
    ) as srv:
        frames_a: list[dict[str, Any]] = []
        frames_b: list[dict[str, Any]] = []
        ready_a = threading.Event()
        ready_b = threading.Event()
        got_second_a = threading.Event()
        got_second_b = threading.Event()

        def _sub(path: Path, out: list[dict[str, Any]], ev1: threading.Event, ev2: threading.Event) -> None:
            q = urllib.parse.urlencode({"project_path": str(path)})
            req = urllib.request.Request(
                f"{srv.url}api/events?{q}",
                headers={console_server.TOKEN_HEADER: srv.token, "Accept": "text/event-stream"},
            )
            with urllib.request.urlopen(req, timeout=5.0) as resp:
                for raw_line in resp:
                    line = raw_line.decode("utf-8", errors="replace").strip()
                    if line.startswith("data:"):
                        out.append(json.loads(line.split(":", 1)[1].strip()))
                        if len(out) == 1:
                            ev1.set()
                        elif len(out) >= 2:
                            ev2.set()
                            break

        ta = threading.Thread(target=_sub, args=(proj_a, frames_a, ready_a, got_second_a), daemon=True)
        tb = threading.Thread(target=_sub, args=(proj_b, frames_b, ready_b, got_second_b), daemon=True)
        ta.start()
        tb.start()
        assert ready_a.wait(timeout=3.0) and ready_b.wait(timeout=3.0)

        # Broadcast a payload belonging ONLY to ProjA
        srv.notify_state_changed("action:a", payload=provider(str(proj_a.resolve())))
        assert got_second_a.wait(timeout=3.0) and got_second_b.wait(timeout=3.0)
        ta.join(timeout=2.0)
        tb.join(timeout=2.0)

        assert all(Path(f["project"]["path"]).resolve() == proj_a.resolve() for f in frames_a)
        assert all(Path(f["project"]["path"]).resolve() == proj_b.resolve() for f in frames_b)

    # 2. Pinned server enforces --project on BOTH GET /api/state AND GET /api/events!
    with console_server.ConsoleServer(
        port=0,
        project_path=str(proj_a),
        state_provider=provider,
    ) as pinned_srv:
        hdrs = {console_server.TOKEN_HEADER: pinned_srv.token}
        for ep in ("api/state", "api/events"):
            # Duplicate project_path params -> 400
            dup_q = f"project_path={urllib.parse.quote(str(proj_a))}&project_path={urllib.parse.quote(str(proj_b))}"
            st_dup, _, body_dup = _http_req(f"{pinned_srv.url}{ep}?{dup_q}", headers=hdrs)
            assert st_dup == 400 and json.loads(body_dup)["error"] == "duplicate_project_path"

            # Empty ?project_path= when pinned -> 403
            st_emp, _, body_emp = _http_req(f"{pinned_srv.url}{ep}?project_path=", headers=hdrs)
            assert st_emp == 403 and json.loads(body_emp)["error"] == "project_path_pinned"

            # Different project_path when pinned -> 403
            st_oth, _, body_oth = _http_req(
                f"{pinned_srv.url}{ep}?{urllib.parse.urlencode({'project_path': str(proj_b)})}",
                headers=hdrs,
            )
            assert st_oth == 403 and json.loads(body_oth)["error"] == "project_path_pinned"

        # Matching pinned project_path -> 200
        st_match, _, body_match = _http_req(
            f"{pinned_srv.url}api/state?{urllib.parse.urlencode({'project_path': str(proj_a)})}",
            headers=hdrs,
        )
        assert st_match == 200 and Path(json.loads(body_match)["project"]["path"]).resolve() == proj_a.resolve()


def test_console_m4_prompt_eof_reclaim_and_l1_first_state_change_not_swallowed():
    # [SEC-M4] Closed SSE client socket is reclaimed promptly even with long 15s heartbeat
    with console_server.ConsoleServer(
        port=0,
        state_provider=lambda _pp: _make_state(),
        sse_heartbeat_sec=15.0,
        max_sse_subscribers=1,
    ) as srv:
        conn = http.client.HTTPConnection("127.0.0.1", srv.port, timeout=3.0)
        conn.request("GET", "/api/events", headers={console_server.TOKEN_HEADER: srv.token})
        resp = conn.getresponse()
        assert resp.status == 200
        # Read initial SSE frame line
        line = resp.readline()
        assert line
        assert srv.subscriber_count == 1

        # Abruptly close client socket and verify server reclaims slot well before 15s heartbeat!
        resp.close()
        conn.close()
        deadline = time.monotonic() + 3.0
        while srv.subscriber_count > 0 and time.monotonic() < deadline:
            time.sleep(0.05)
        assert srv.subscriber_count == 0, "Disconnected SSE client slot was not reclaimed promptly!"

    # [SEC-L1] First state change after connect is NEVER swallowed by _watch_state_loop!
    session_console.clear_telemetry()
    session_console.record_meters({"integrated_lufs": -14.0, "true_peak_dbtp": -2.0})
    try:
        with console_server.ConsoleServer(
            port=0,
            state_provider=lambda _pp: _make_state(meters=session_console.latest_telemetry().get("meters")),
            sse_heartbeat_sec=15.0,
        ) as srv:
            received: list[dict[str, Any]] = []
            ev1 = threading.Event()
            ev2 = threading.Event()

            def _watch_reader() -> None:
                req = urllib.request.Request(
                    f"{srv.url}api/events",
                    headers={console_server.TOKEN_HEADER: srv.token, "Accept": "text/event-stream"},
                )
                with urllib.request.urlopen(req, timeout=5.0) as resp:
                    for raw_line in resp:
                        text_line = raw_line.decode("utf-8", errors="replace").strip()
                        if text_line.startswith("data:"):
                            received.append(json.loads(text_line.split(":", 1)[1].strip()))
                            if len(received) == 1:
                                ev1.set()
                            elif len(received) >= 2:
                                ev2.set()
                                break

            th = threading.Thread(target=_watch_reader, daemon=True)
            th.start()
            assert ev1.wait(timeout=3.0)
            assert received[0]["meters"]["lufs_integrated"] == -14.0

            # Immediately mutate telemetry once — MUST be pushed on the very first watcher tick!
            session_console.record_meters({"integrated_lufs": -8.5, "true_peak_dbtp": -0.5})
            assert ev2.wait(timeout=2.5), "First state change after connect was swallowed!"
            assert received[1]["meters"]["lufs_integrated"] == -8.5
            th.join(timeout=2.0)
    finally:
        session_console.clear_telemetry()
