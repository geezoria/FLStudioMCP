"""Tests for the standalone loopback Session Console server and Streamable HTTP transport."""

from __future__ import annotations

import http.client
import json
import re
import shutil
import subprocess
import threading
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Any

import pytest

from fl_studio_mcp import cli, console_server, server, session_console


def _http_request(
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


def _sample_state(project_path: str | None = None, **overrides: Any) -> dict[str, Any]:
    state: dict[str, Any] = {
        "ok": True,
        "resource_uri": session_console.CONSOLE_RESOURCE_URI,
        "mode": "flat",
        "project": {"name": "Loopback Demo", "path": project_path or "/studio/Demo.flp", "bpm": 128},
        "bridge": {"connected": False, "status": "offline"},
        "sync": {
            "ok": True,
            "state": "disk_ahead",
            "project_name": "Demo.flp",
            "project_path": project_path or "/studio/Demo.flp",
            "live_version_id": "v0001",
            "disk_version_id": "v0002",
            "needs_reload": True,
            "can_auto_reopen": True,
            "hint": "Reopen Demo.flp in FL Studio",
        },
        "versions": [
            {"id": "v0001", "parent": None, "label": "Initial", "current": False},
            {"id": "v0002", "parent": "v0001", "label": "Mix pass", "current": True},
        ],
        "journal": [{"id": 1, "time": "12:00:00", "tool": "mixer_set_volume", "summary": "Kick -1 dB", "ok": True}],
        "takes": [{"take_id": "t1", "label": "Take 1", "status": "pending"}],
        "jobs": [{"job_id": "j1", "kind": "render", "label": "Bounce", "status": "running", "progress": 0.5}],
        "ab_audio": {"label": "A/B", "before_uri": "data:audio/wav;base64,AAAA", "after_uri": "data:audio/wav;base64,BBBB"},
        "tools": dict(session_console.ALL_DEFAULT_TOOLS),
        "tool_actions": {},
    }
    state.update(overrides)
    return state


# --------------------------------------------------------------------------- HTML & CSP


def test_build_console_html_standalone_vs_default_csp_and_xss_escaping(tmp_path):
    # Default MCP Apps iframe mode: strictly default-src 'none', NO connect-src, NO HTTP API config.
    default_html = session_console.build_console_html({"project": {"name": "Iframe"}})
    assert session_console.CONSOLE_CSP_META in default_html
    assert "connect-src" not in default_html
    assert "window.__FLMCP_HTTP_API__ =" not in default_html
    assert default_html.count("</script>") == 2

    # Standalone browser mode: adds connect-src 'self' and safely escapes window.__FLMCP_HTTP_API__.
    evil_token = "</script><img src=x onerror=alert(1)><!--\u2028"
    standalone_html = session_console.build_console_html(
        {"project": {"name": "Browser"}},
        standalone_api={"baseUrl": "", "token": evil_token, "pollMs": 2500},
    )
    assert session_console.CONSOLE_STANDALONE_CSP_META in standalone_html
    assert "connect-src 'self'" in standalone_html
    assert "window.__FLMCP_HTTP_API__ =" in standalone_html
    assert "<img" not in standalone_html
    assert "<!--" not in standalone_html
    assert "\u2028" not in standalone_html
    assert standalone_html.count("</script>") == 2

    if shutil.which("node"):
        script_text = standalone_html.rsplit("<script>", 1)[1].split("</script>", 1)[0]
        js_file = tmp_path / "standalone_console.js"
        js_file.write_text(script_text, encoding="utf-8")
        proc = subprocess.run(["node", "--check", str(js_file)], capture_output=True, text=True, timeout=30)
        assert proc.returncode == 0, proc.stderr

    with pytest.raises(ValueError, match="standalone_api"):
        session_console.build_console_html({}, standalone_api="bad")  # type: ignore[arg-type]


# --------------------------------------------------------------------------- Bind host & validation


@pytest.mark.parametrize("bad_host", ["0.0.0.0", "::", "::1", "192.168.1.5", "example.com", "", "   "])
def test_console_server_rejects_non_loopback_bind_host(bad_host):
    with pytest.raises(ValueError, match="127.0.0.1"):
        console_server.ConsoleServer(host=bad_host)


@pytest.mark.parametrize("bad_port", [-1, 65536, True, "8080"])
def test_console_server_rejects_invalid_port(bad_port):
    with pytest.raises(ValueError, match="port"):
        console_server.ConsoleServer(port=bad_port)  # type: ignore[arg-type]


def test_console_server_accepts_localhost_and_binds_loopback():
    with console_server.ConsoleServer(host="localhost", port=0, state_provider=_sample_state) as srv:
        assert srv.host == "127.0.0.1"
        assert srv.port > 0
        assert srv.url == f"http://127.0.0.1:{srv.port}/"
        assert len(srv.token) >= 24


# --------------------------------------------------------------------------- Real loopback HTTP


def test_get_root_and_api_state_over_real_loopback(tmp_path):
    project_file = tmp_path / "Session.flp"
    project_file.write_bytes(b"FLhd")
    seen_paths: list[str | None] = []

    def provider(pp: str | None) -> dict[str, Any]:
        seen_paths.append(pp)
        return _sample_state(project_path=pp)

    with console_server.ConsoleServer(port=0, project_path=str(project_file), state_provider=provider) as srv:
        status, headers, body = _http_request(srv.url)
        assert status == 200
        html = body.decode("utf-8")
        assert "window.__FLMCP_HTTP_API__" in html
        assert srv.token in html
        assert "connect-src 'self'" in html
        assert "connect-src 'self'" in headers["content-security-policy"]
        assert headers["x-frame-options"] == "DENY"
        assert headers["x-content-type-options"] == "nosniff"
        assert headers["cache-control"] == "no-store"

        # GET /api/state requires valid X-FLMCP-Token.
        st_no_tok, _, body_no_tok = _http_request(f"{srv.url}api/state")
        assert st_no_tok == 403
        assert json.loads(body_no_tok)["error"] == "invalid_token"

        # Valid X-FLMCP-Token returns full JSON state snapshot.
        other_flp = tmp_path / "Other.flp"
        query = urllib.parse.urlencode({"project_path": str(other_flp)})
        st_ok, _, body_ok = _http_request(
            f"{srv.url}api/state?{query}",
            headers={"X-FLMCP-Token": srv.token},
        )
        assert st_ok == 200
        payload = json.loads(body_ok)
        assert payload["mode"] == "flat"
        assert payload["tools"] == session_console.ALL_DEFAULT_TOOLS
        assert payload["sync"]["state"] == "disk_ahead"
        assert payload["takes"][0]["take_id"] == "t1"
        assert payload["jobs"][0]["job_id"] == "j1"
        assert payload["ab_audio"]["before_uri"] == "data:audio/wav;base64,AAAA"
        assert Path(payload["project"]["path"]).resolve() == other_flp.resolve()
        assert seen_paths[-1] is not None and Path(seen_paths[-1]).resolve() == other_flp.resolve()

        # Sensitive ?project_path is rejected via path_guard.guard_path (400).
        bad_query = urllib.parse.urlencode({"project_path": str(Path.home() / ".ssh" / "id_rsa")})
        st_bad, _, body_bad = _http_request(
            f"{srv.url}api/state?{bad_query}",
            headers={"X-FLMCP-Token": srv.token},
        )
        assert st_bad == 400
        assert json.loads(body_bad)["ok"] is False


def test_post_action_security_checks_real_loopback():
    calls: list[tuple[str, dict[str, Any]]] = []

    def dispatcher(name: str, args: dict[str, Any]) -> dict[str, Any]:
        calls.append((name, args))
        return {"ok": True}

    with console_server.ConsoleServer(port=0, dispatcher=dispatcher, state_provider=_sample_state) as srv:
        action_url = f"{srv.url}api/action"
        valid_body = json.dumps({"name": "fl_take_list", "arguments": {}}).encode("utf-8")

        # 1. Missing token -> 403
        st, _, data = _http_request(
            action_url,
            method="POST",
            headers={"Content-Type": "application/json"},
            body=valid_body,
        )
        assert st == 403 and json.loads(data)["error"] == "invalid_token"

        # 2. Wrong token -> 403
        st, _, data = _http_request(
            action_url,
            method="POST",
            headers={"Content-Type": "application/json", "X-FLMCP-Token": "wrong-token"},
            body=valid_body,
        )
        assert st == 403 and json.loads(data)["error"] == "invalid_token"

        # 3. Bad Origin (CSRF / cross-origin / null) -> 403
        for bad_origin in ("https://evil.example", f"http://evil.example:{srv.port}", "null", "http://127.0.0.1:1"):
            st, _, data = _http_request(
                action_url,
                method="POST",
                headers={
                    "Content-Type": "application/json",
                    "X-FLMCP-Token": srv.token,
                    "Origin": bad_origin,
                },
                body=valid_body,
            )
            assert st == 403, (bad_origin, st)
            assert json.loads(data)["error"] == "forbidden_origin"

        # 4. Bad Host (DNS rebinding) -> 403 (using raw http.client so Host isn't rewritten)
        for bad_host in (f"evil.example:{srv.port}", "127.0.0.1:1", "attacker.local"):
            conn = http.client.HTTPConnection("127.0.0.1", srv.port, timeout=5)
            try:
                conn.putrequest("POST", "/api/action", skip_host=True)
                conn.putheader("Host", bad_host)
                conn.putheader("Content-Type", "application/json")
                conn.putheader("X-FLMCP-Token", srv.token)
                conn.putheader("Content-Length", str(len(valid_body)))
                conn.endheaders(valid_body)
                resp = conn.getresponse()
                raw = resp.read()
                assert resp.status == 403, (bad_host, resp.status)
                assert json.loads(raw)["error"] == "forbidden_host"
            finally:
                conn.close()

        # 4b. Duplicate Host header smuggling -> 403
        conn = http.client.HTTPConnection("127.0.0.1", srv.port, timeout=5)
        try:
            conn.putrequest("POST", "/api/action", skip_host=True)
            conn.putheader("Host", f"127.0.0.1:{srv.port}")
            conn.putheader("Host", "evil.example")
            conn.putheader("Content-Type", "application/json")
            conn.putheader("X-FLMCP-Token", srv.token)
            conn.putheader("Content-Length", str(len(valid_body)))
            conn.endheaders(valid_body)
            resp = conn.getresponse()
            raw = resp.read()
            assert resp.status == 403 and json.loads(raw)["error"] == "forbidden_host"
        finally:
            conn.close()

        # 5. Oversized body (> 1 MiB) -> 413
        oversized = b'{"name":"fl_take_list","arguments":{"pad":"' + (b"A" * (console_server.MAX_BODY_BYTES + 64)) + b'"}}'
        st, _, data = _http_request(
            action_url,
            method="POST",
            headers={"Content-Type": "application/json", "X-FLMCP-Token": srv.token},
            body=oversized,
        )
        assert st == 413 and json.loads(data)["error"] == "payload_too_large"

        # 6. Disallowed flat & compact tools -> 403 action_not_allowed
        disallowed = [
            {"name": "fl_call_raw", "arguments": {"action": "transport.start"}},
            {"name": "project_flp_build", "arguments": {"output_path": "evil.flp"}},
            {"name": "fl_batch", "arguments": {"actions": []}},
            {"name": "fl_setup", "arguments": {"action": "fix"}},
            {"name": "fl_flp", "arguments": {"action": "flp_build", "args": {}}},
            {"name": "fl_flp", "arguments": {"action": "tx_commit", "args": {}}},
            {"name": "fl_flp", "arguments": {}},
            {"name": "fl_project", "arguments": {"action": "call_raw", "args": {}}},
            {"name": "fl_project", "arguments": {"action": "save_as", "args": {}}},
            {"name": "fl_project", "arguments": {"action": "setup", "args": {}}},
            {"name": " fl_take_keep ", "arguments": {"take_id": "t1"}},
        ]
        for payload in disallowed:
            st, _, data = _http_request(
                action_url,
                method="POST",
                headers={"Content-Type": "application/json", "X-FLMCP-Token": srv.token},
                body=json.dumps(payload).encode("utf-8"),
            )
            assert st == 403, (payload, st)
            assert json.loads(data) == {"ok": False, "error": "action_not_allowed"}

        # Never dispatched any blocked request!
        assert calls == []


def test_post_action_dispatches_allowlisted_actions_and_refreshes_state():
    calls: list[tuple[str, dict[str, Any]]] = []
    take_status = {"t1": "pending"}

    def state_provider(pp: str | None) -> dict[str, Any]:
        return _sample_state(
            project_path=pp,
            takes=[{"take_id": "t1", "label": "Take 1", "status": take_status["t1"]}],
        )

    def dispatcher(name: str, args: dict[str, Any]) -> dict[str, Any]:
        calls.append((name, args))
        if name == "fl_take_keep":
            take_status["t1"] = "kept"
            return {"ok": True, "take_id": args["take_id"], "fl_applied": True}
        if name == "project_sync_status":
            return {"ok": True, "state": "in_sync", "needs_reload": False}
        if name == "fl_job_cancel":
            return {"ok": True, "job": {"job_id": args["job_id"], "cancel_requested": True}}
        if name == "fl_flp" and args.get("action") == "version_diff":
            inner = args.get("args") or {}
            return {
                "ok": True,
                "version_a": inner.get("version_a"),
                "version_b": inner.get("version_b"),
                "identical": False,
                "byte_identical": False,
                "musically_identical": False,
            }
        return {"ok": True, "echo": name}

    with console_server.ConsoleServer(port=0, dispatcher=dispatcher, state_provider=state_provider) as srv:
        allowed_cases = [
            ("project_sync_status", {"project_path": "/studio/Demo.flp"}, f"http://127.0.0.1:{srv.port}"),
            ("fl_take_keep", {"take_id": "t1"}, f"http://localhost:{srv.port}"),
            ("fl_job_cancel", {"job_id": "j1"}, None),
            (
                "fl_flp",
                {"action": "version_diff", "args": {"project_path": "/studio/Demo.flp", "version_a": "v0001", "version_b": "v0002"}},
                f"http://127.0.0.1:{srv.port}",
            ),
            ("fl_project", {"action": "history", "args": {"limit": 10}}, None),
        ]
        for tool_name, tool_args, origin in allowed_cases:
            hdrs = {"Content-Type": "application/json", "X-FLMCP-Token": srv.token}
            if origin is not None:
                hdrs["Origin"] = origin
            st, _, raw = _http_request(
                f"{srv.url}api/action",
                method="POST",
                headers=hdrs,
                body=json.dumps({"name": tool_name, "arguments": tool_args}).encode("utf-8"),
            )
            assert st == 200, (tool_name, st, raw)
            body = json.loads(raw)
            assert body["ok"] is True
            assert isinstance(body["result"], dict) and body["result"]["ok"] is True
            assert isinstance(body["state"], dict) and body["state"]["mode"] == "flat"
            if tool_name == "fl_take_keep":
                assert body["state"]["takes"][0]["status"] == "kept"
            if tool_name == "fl_flp":
                assert body["result"]["version_a"] == "v0001"
                assert body["result"]["version_b"] == "v0002"

        assert [c[0] for c in calls] == [
            "project_sync_status",
            "fl_take_keep",
            "fl_job_cancel",
            "fl_flp",
            "fl_project",
        ]


def test_post_action_default_in_process_mcp_dispatcher():
    """Without a custom dispatcher, ConsoleServer executes allowlisted tools via build_app()."""
    with console_server.ConsoleServer(port=0) as srv:
        st, _, raw = _http_request(
            f"{srv.url}api/action",
            method="POST",
            headers={"Content-Type": "application/json", "X-FLMCP-Token": srv.token},
            body=json.dumps({"name": "fl_project", "arguments": {"action": "job_list", "args": {}}}).encode("utf-8"),
        )
        assert st == 200, raw
        body = json.loads(raw)
        assert body["ok"] is True
        assert body["result"]["ok"] is True
        assert isinstance(body["result"]["jobs"], list)
        assert body["state"]["mode"] == "flat"
        assert body["state"]["tools"] == session_console.ALL_DEFAULT_TOOLS


def test_serve_console_lifecycle_no_browser(capsys):
    stop = threading.Event()
    stop.set()
    console_server.serve_console(port=0, open_browser=False, stop_event=stop)
    out = capsys.readouterr().out
    assert re.search(r"http://127\.0\.0\.1:\d+/", out)


# --------------------------------------------------------------------------- Streamable HTTP & CLI


def test_server_main_stdio_and_streamable_http_security(monkeypatch):
    run_calls: list[tuple[tuple[Any, ...], dict[str, Any]]] = []

    class FakeApp:
        def run(self, *args: Any, **kwargs: Any) -> None:
            run_calls.append((args, kwargs))

    monkeypatch.setattr(server, "build_app", lambda: FakeApp())
    monkeypatch.setattr(server.sys, "platform", "linux")

    # Default stdio transport calls app.run() identically to before.
    server.main()
    assert run_calls[-1] == ((), {})

    # Loopback hosts succeed for both "streamable-http" and alias "http".
    for transport, host, port, expected_host in (
        ("streamable-http", "127.0.0.1", 8765, "127.0.0.1"),
        ("http", "LOCALHOST", 9000, "localhost"),
        ("streamable-http", "[::1]", 9001, "::1"),
    ):
        server.main(transport=transport, host=host, port=port)
        assert run_calls[-1] == ((), {"transport": "streamable-http", "host": expected_host, "port": port})

    # Non-loopback host rejected without allow_remote=True (before build_app runs).
    before = len(run_calls)
    for remote_host in ("0.0.0.0", "::", "192.168.1.20", "0.0.0.0 "):
        with pytest.raises(ValueError, match="non-loopback"):
            server.main(transport="streamable-http", host=remote_host, port=8765)
    assert len(run_calls) == before

    # Explicit allow_remote=True permits non-loopback host.
    server.main(transport="streamable-http", host="0.0.0.0", port=9002, allow_remote=True)
    assert run_calls[-1] == ((), {"transport": "streamable-http", "host": "0.0.0.0", "port": 9002})

    # Unsupported transport and invalid port raise ValueError.
    with pytest.raises(ValueError, match="Unsupported transport"):
        server.main(transport="websocket")
    with pytest.raises(ValueError, match="port"):
        server.main(transport="streamable-http", host="127.0.0.1", port=70000)


def test_cli_http_and_console_argument_parsing(monkeypatch, capsys):
    serve_calls: list[dict[str, Any]] = []
    console_calls: list[dict[str, Any]] = []

    def fake_serve(**kwargs: Any) -> None:
        serve_calls.append(kwargs)

    def fake_console(**kwargs: Any) -> None:
        console_calls.append(kwargs)

    monkeypatch.setattr(server, "main", fake_serve)
    monkeypatch.setattr(console_server, "serve_console", fake_console)

    # Default stdio and `serve`
    assert cli.main([]) == 0
    assert serve_calls[-1] == {}
    assert cli.main(["serve"]) == 0
    assert serve_calls[-1] == {}

    # `flmcp --http` defaults to 127.0.0.1:8765, allow_remote=False
    assert cli.main(["--http"]) == 0
    assert serve_calls[-1] == {
        "transport": "streamable-http",
        "host": "127.0.0.1",
        "port": 8765,
        "allow_remote": False,
    }

    # `flmcp serve --http --host localhost --port 9123 --allow-remote`
    assert cli.main(["serve", "--http", "--host", "localhost", "--port", "9123", "--allow-remote"]) == 0
    assert serve_calls[-1] == {
        "transport": "streamable-http",
        "host": "localhost",
        "port": 9123,
        "allow_remote": True,
    }

    # `flmcp --host ...` without `--http` is rejected by argparse
    with pytest.raises(SystemExit) as exc_info:
        cli.main(["--host", "127.0.0.1"])
    assert exc_info.value.code == 2

    # `flmcp console --no-browser` forwards exact options to console_server.serve_console
    assert cli.main(["console", "--no-browser"]) == 0
    assert console_calls[-1] == {"port": 0, "project_path": None, "open_browser": False}

    assert cli.main(["console", "--port", "8123", "--project", "Song.flp", "--no-browser"]) == 0
    assert console_calls[-1] == {"port": 8123, "project_path": "Song.flp", "open_browser": False}

    # Real non-loopback rejection through CLI returns exit code 2 with error on stderr.
    monkeypatch.undo()
    monkeypatch.setattr(server, "build_app", lambda: pytest.fail("should not build app for rejected host"))
    capsys.readouterr()
    assert cli.main(["--http", "--host", "0.0.0.0"]) == 2
    err = capsys.readouterr().err
    assert "non-loopback" in err
