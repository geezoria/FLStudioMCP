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


def test_console_server_starts_without_a_host_name_lookup(monkeypatch):
    def lookup(*_args: Any) -> str:
        raise AssertionError("a reverse DNS lookup can block for 35 s on macOS")

    monkeypatch.setattr(console_server.socket, "getfqdn", lookup)
    with console_server.ConsoleServer(port=0, state_provider=_sample_state) as srv:
        assert srv.port > 0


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

        # Pinned server rejects reading a different ?project_path (SEC-H8).
        other_flp = tmp_path / "Other.flp"
        other_query = urllib.parse.urlencode({"project_path": str(other_flp)})
        st_other, _, body_other = _http_request(
            f"{srv.url}api/state?{other_query}",
            headers={"X-FLMCP-Token": srv.token},
        )
        assert st_other == 403
        assert json.loads(body_other)["ok"] is False

        # Valid X-FLMCP-Token for the pinned project returns full JSON state snapshot.
        pinned_query = urllib.parse.urlencode({"project_path": str(project_file)})
        st_ok, _, body_ok = _http_request(
            f"{srv.url}api/state?{pinned_query}",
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
        assert Path(payload["project"]["path"]).resolve() == project_file.resolve()
        assert seen_paths[-1] is not None and Path(seen_paths[-1]).resolve() == project_file.resolve()

        # Sensitive ?project_path is rejected via path_guard.guard_path (400).
        bad_query = urllib.parse.urlencode({"project_path": str(Path.home() / ".ssh" / "id_rsa")})
        st_bad, _, body_bad = _http_request(
            f"{srv.url}api/state?{bad_query}",
            headers={"X-FLMCP-Token": srv.token},
        )
        assert st_bad == 400
        assert json.loads(body_bad)["ok"] is False

    # Unpinned server allows selecting an allowed ?project_path via query string.
    with console_server.ConsoleServer(port=0, state_provider=provider) as unpinned:
        st_u, _, body_u = _http_request(
            f"{unpinned.url}api/state?{other_query}",
            headers={"X-FLMCP-Token": unpinned.token},
        )
        assert st_u == 200
        upayload = json.loads(body_u)
        assert Path(upayload["project"]["path"]).resolve() == other_flp.resolve()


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


def test_post_action_dispatches_allowlisted_actions_and_refreshes_state(tmp_path):
    calls: list[tuple[str, dict[str, Any]]] = []
    take_status = {"t1": "pending"}
    demo_flp = tmp_path / "Demo.flp"
    demo_flp.write_bytes(b"FLhd")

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
            ("project_sync_status", {"project_path": str(demo_flp)}, f"http://127.0.0.1:{srv.port}"),
            ("fl_take_keep", {"take_id": "t1"}, f"http://localhost:{srv.port}"),
            ("fl_job_cancel", {"job_id": "j1"}, None),
            (
                "fl_flp",
                {"action": "version_diff", "args": {"project_path": str(demo_flp), "version_a": "v0001", "version_b": "v0002"}},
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


# --------------------------------------------------------------------------- Wave WF-2 Security & Hardening Tests


def test_build_app_toolsets_param_does_not_mutate_os_environ(monkeypatch):
    """WR1-M4: server.build_app(toolsets='all') must not touch process-global os.environ."""
    import os
    from anyio import run
    from mcp.client import Client

    monkeypatch.setenv("FLMCP_TOOLSETS", "compact")
    monkeypatch.delenv("FLMCP_DISABLE_TOOLS", raising=False)

    app_all = server.build_app(toolsets="all")
    assert os.environ.get("FLMCP_TOOLSETS") == "compact"

    app_default = server.build_app()
    assert os.environ.get("FLMCP_TOOLSETS") == "compact"

    async def _list_names(app: Any) -> set[str]:
        async with Client(app) as client:
            return {t.name for t in (await client.list_tools()).tools}

    all_names = run(_list_names, app_all)
    default_names = run(_list_names, app_default)
    assert "project_sync_handoff" in all_names
    assert "plugin_patch_morph" in all_names
    assert "fl_flp" in default_names and len(default_names) == 15

    with pytest.raises(ValueError, match="toolsets"):
        server.build_app(toolsets=123)  # type: ignore[arg-type]


def test_argument_level_allowlist_guards_and_project_pinning(tmp_path):
    """WR1-H1 & WR1-H4: Enforce strict argument guards across flat & compact calls and project pinning."""
    pinned = tmp_path / "Pinned.flp"
    pinned.write_bytes(b"FLhd")
    other = tmp_path / "Other.flp"
    other.write_bytes(b"FLhd")
    txt = tmp_path / "notes.txt"
    txt.write_text("hi", encoding="utf-8")

    # 1. project_sync_handoff / fl_flp.sync_handoff: allow only status/reload_after_edit/mark_reloaded & reject allow_restart.
    for mode in ("status", "reload_after_edit", "mark_reloaded"):
        assert console_server.is_action_allowed(
            "project_sync_handoff", {"mode": mode, "project_path": str(pinned)}, pinned_project_path=pinned,
        )
        assert console_server.is_action_allowed(
            "fl_flp",
            {"action": "sync_handoff", "args": {"mode": mode, "project_path": str(pinned)}},
            pinned_project_path=pinned,
        )
    assert not console_server.is_action_allowed("project_sync_handoff", {"mode": "save_and_prepare"})
    assert not console_server.is_action_allowed(
        "fl_flp", {"action": "sync_handoff", "args": {"mode": "save_and_prepare"}},
    )
    assert not console_server.is_action_allowed(
        "project_sync_handoff", {"mode": "reload_after_edit", "allow_restart": True},
    )
    assert not console_server.is_action_allowed(
        "fl_flp", {"action": "sync_handoff", "args": {"mode": "reload_after_edit", "allow_restart": True}},
    )

    # 2. fl_rollback / fl_project.rollback: require 1 <= steps <= 10, reject allow_global_undo=True & entry_id.
    assert console_server.is_action_allowed("fl_rollback", {"steps": 1, "dry_run": False})
    assert console_server.is_action_allowed("fl_project", {"action": "rollback", "args": {"steps": 10}})
    for bad_rb in (
        {"steps": 0},
        {"steps": -2},
        {"steps": 11},
        {"steps": True},
        {"steps": 1, "allow_global_undo": True},
        {"entry_id": 1},
    ):
        assert not console_server.is_action_allowed("fl_rollback", bad_rb), bad_rb
        assert not console_server.is_action_allowed("fl_project", {"action": "rollback", "args": bad_rb}), bad_rb

    # 3. Project-scoped tools validate .flp suffix and pinned_project_path.
    assert console_server.is_action_allowed(
        "project_version_rollback",
        {"project_path": str(pinned), "version_id": "v0001"},
        pinned_project_path=pinned,
    )
    assert not console_server.is_action_allowed(
        "project_version_rollback",
        {"project_path": str(other), "version_id": "v0001"},
        pinned_project_path=pinned,
    )
    assert not console_server.is_action_allowed(
        "project_version_diff",
        {"project_path": str(txt), "version_a": "v0001", "version_b": "v0002"},
    )
    assert not console_server.is_action_allowed(
        "project_sync_status",
        {"project_path": str(other)},
        pinned_project_path=pinned,
    )
    assert not console_server.is_action_allowed(
        "fl_flp",
        {"action": "sync_status", "args": {"flp_path": str(other)}},
        pinned_project_path=pinned,
    )

    # 4. plugin_patch_morph / fl_plugins.patch_morph: ONLY action='morph' with valid t/alpha and bool dry_run.
    assert console_server.is_action_allowed(
        "plugin_patch_morph",
        {"action": "morph", "snapshot_a": "a", "snapshot_b": "b", "t": 0.5, "dry_run": False},
    )
    assert console_server.is_action_allowed(
        "fl_plugins",
        {"action": "patch_morph", "args": {"action": "morph", "alpha": 0.25, "dry_run": True}},
    )
    for bad_morph in (
        {"action": "snapshot", "name": "evil"},
        {"action": "restore", "name": "a"},
        {"action": "mutate", "amount": 0.5},
        {"action": "list"},
        {"action": "morph", "t": 1.5},
        {"action": "morph", "alpha": -0.1},
        {"action": "morph", "t": True},
        {"action": "morph", "dry_run": "false"},
    ):
        assert not console_server.is_action_allowed("plugin_patch_morph", bad_morph), bad_morph
        assert not console_server.is_action_allowed(
            "fl_plugins", {"action": "patch_morph", "args": bad_morph},
        ), bad_morph

    # Live loopback enforcement of pinned_project_path on POST /api/action.
    with console_server.ConsoleServer(
        port=0,
        project_path=str(pinned),
        dispatcher=lambda n, a: {"ok": True, "n": n},
        state_provider=lambda pp: _sample_state(project_path=pp),
    ) as srv:
        st_other, _, raw_other = _http_request(
            f"{srv.url}api/action",
            method="POST",
            headers={"Content-Type": "application/json", "X-FLMCP-Token": srv.token},
            body=json.dumps({
                "name": "project_version_rollback",
                "arguments": {"project_path": str(other), "version_id": "v0001"},
            }).encode("utf-8"),
        )
        assert st_other == 403 and json.loads(raw_other)["error"] == "action_not_allowed"

        st_pin, _, raw_pin = _http_request(
            f"{srv.url}api/action",
            method="POST",
            headers={"Content-Type": "application/json", "X-FLMCP-Token": srv.token},
            body=json.dumps({
                "name": "project_version_rollback",
                "arguments": {"project_path": str(pinned), "version_id": "v0001"},
            }).encode("utf-8"),
        )
        assert st_pin == 200 and json.loads(raw_pin)["ok"] is True


def test_http_hardening_fetch_site_query_guards_csp_methods_and_drain(tmp_path, monkeypatch):
    """WR1-M1, WR1-M4, WR1-L3: Sec-Fetch-Site, root query ignore, /api/state .flp + size guard,
    HTTP CSP header vs meta, unsupported HTTP methods, handler timeout, and monotonic drain cap."""
    project_file = tmp_path / "Pinned.flp"
    project_file.write_bytes(b"FLhd")
    other_file = tmp_path / "Other.flp"
    other_file.write_bytes(b"FLhd")
    txt_file = tmp_path / "readme.txt"
    txt_file.write_text("not an flp", encoding="utf-8")

    seen_paths: list[str | None] = []

    def provider(pp: str | None) -> dict[str, Any]:
        seen_paths.append(pp)
        return _sample_state(project_path=pp)

    # Handler timeout is set to 10s, and _drain_oversized_body enforces a 1s monotonic deadline.
    assert console_server._ConsoleRequestHandler.timeout == 10.0

    clock = [100.0]
    reads = [0]
    shutdown_calls: list[int] = []

    class _FakeConn:
        def settimeout(self, _t: float) -> None:
            pass

        def shutdown(self, how: int) -> None:
            shutdown_calls.append(how)

    class _SlowRfile:
        def read(self, _n: int) -> bytes:
            reads[0] += 1
            clock[0] += 0.35
            return b"x"

    fake_handler = console_server._ConsoleRequestHandler.__new__(console_server._ConsoleRequestHandler)
    fake_handler.connection = _FakeConn()
    fake_handler.rfile = _SlowRfile()
    monkeypatch.setattr(console_server.time, "monotonic", lambda: clock[0])
    fake_handler._drain_oversized_body(console_server.MAX_BODY_BYTES * 2)
    assert 1 <= reads[0] <= 4
    assert clock[0] - 100.0 <= 1.5
    assert len(shutdown_calls) == 1
    monkeypatch.undo()

    with console_server.ConsoleServer(
        port=0,
        project_path=str(project_file),
        dispatcher=lambda n, a: {"ok": True},
        state_provider=provider,
    ) as srv:
        # 1. Cross-site Sec-Fetch-Site on GET / -> 403.
        for bad_site in ("cross-site", "same-site", "evil"):
            st, hdrs, body = _http_request(srv.url, headers={"Sec-Fetch-Site": bad_site})
            assert st == 403, (bad_site, st)
            assert json.loads(body)["error"] == "forbidden_fetch_site"
            assert hdrs["x-content-type-options"] == "nosniff"

        # Same-origin / none Sec-Fetch-Site allowed + HTTP CSP header vs <meta> CSP!
        for ok_site in ("none", "same-origin"):
            st, hdrs, body = _http_request(srv.url, headers={"Sec-Fetch-Site": ok_site})
            assert st == 200
            http_csp = hdrs["content-security-policy"]
            assert "frame-ancestors 'none'" in http_csp
            assert "base-uri 'none'" in http_csp
            assert "form-action 'none'" in http_csp
            html = body.decode("utf-8")
            assert session_console.CONSOLE_STANDALONE_CSP_META in html
            meta_tag = re.search(r'<meta http-equiv="Content-Security-Policy"[^>]+>', html)
            assert meta_tag is not None and "frame-ancestors" not in meta_tag.group(0)

        # 2. Unauthenticated GET / ignores ?project_path= override!
        seen_paths.clear()
        q = urllib.parse.urlencode({"project_path": str(other_file)})
        st, _, _ = _http_request(f"{srv.url}?{q}")
        assert st == 200
        assert seen_paths == [str(project_file.resolve())]

        # 3. Authenticated GET /api/state rejects non-.flp and oversized > 256 MiB files.
        st_txt, _, raw_txt = _http_request(
            f"{srv.url}api/state?{urllib.parse.urlencode({'project_path': str(txt_file)})}",
            headers={"X-FLMCP-Token": srv.token},
        )
        assert st_txt == 400 and ".flp" in json.loads(raw_txt)["error"]

        real_stat = Path.stat

        def _huge_stat(self: Path, *a: Any, **kw: Any) -> Any:
            st_res = real_stat(self, *a, **kw)
            if self.name == "Other.flp":
                from types import SimpleNamespace

                return SimpleNamespace(st_size=console_server.MAX_FLP_FILE_BYTES + 1, st_mode=st_res.st_mode)
            return st_res

        monkeypatch.setattr(Path, "stat", _huge_stat)
        st_big, _, raw_big = _http_request(
            f"{srv.url}api/state?{urllib.parse.urlencode({'project_path': str(other_file)})}",
            headers={"X-FLMCP-Token": srv.token},
        )
        assert st_big == 400 and "256 MiB" in json.loads(raw_big)["error"]
        monkeypatch.setattr(Path, "stat", real_stat)

        # 4. HEAD, PUT, DELETE, PATCH, TRACE enforce Host/Origin and emit _SECURITY_HEADERS.
        for method in ("HEAD", "PUT", "DELETE", "PATCH", "TRACE"):
            # Bad Host -> 403 + security headers
            conn = http.client.HTTPConnection("127.0.0.1", srv.port, timeout=5)
            try:
                conn.putrequest(method, "/api/action", skip_host=True)
                conn.putheader("Host", "evil.example")
                conn.endheaders()
                resp = conn.getresponse()
                resp.read()
                assert resp.status == 403, (method, resp.status)
                assert resp.getheader("X-Frame-Options") == "DENY"
                assert resp.getheader("X-Content-Type-Options") == "nosniff"
            finally:
                conn.close()

            # Valid Host -> 405 (or 501 for TRACE) + security headers
            conn = http.client.HTTPConnection("127.0.0.1", srv.port, timeout=5)
            try:
                conn.putrequest(method, "/api/action")
                conn.endheaders()
                resp = conn.getresponse()
                resp.read()
                expected_status = 501 if method == "TRACE" else 405
                assert resp.status == expected_status, (method, resp.status)
                assert resp.getheader("X-Frame-Options") == "DENY"
                assert resp.getheader("X-Content-Type-Options") == "nosniff"
            finally:
                conn.close()

        # 5. Post-action refresh preserves action's project_path when server is unpinned!
    seen_refresh: list[str | None] = []
    with console_server.ConsoleServer(
        port=0,
        project_path=None,
        dispatcher=lambda n, a: {"ok": True},
        state_provider=lambda pp: (seen_refresh.append(pp), _sample_state(project_path=pp))[1],
    ) as unpinned_srv:
        st_act, _, raw_act = _http_request(
            f"{unpinned_srv.url}api/action",
            method="POST",
            headers={"Content-Type": "application/json", "X-FLMCP-Token": unpinned_srv.token},
            body=json.dumps({
                "name": "project_sync_status",
                "arguments": {"project_path": str(other_file)},
            }).encode("utf-8"),
        )
        assert st_act == 200
        assert seen_refresh[-1] is not None and Path(seen_refresh[-1]).resolve() == other_file.resolve()
        assert Path(json.loads(raw_act)["state"]["project"]["path"]).resolve() == other_file.resolve()


def test_collect_console_state_readonly_cross_process_snapshots_and_peer_undo(tmp_path, monkeypatch):
    """WR1-H4, WR1-M1, WR1-L2: Live cross-process disk snapshots never mutate jobs.json / _SYNC_STATE /
    telemetry, skip pending-tx rehydration, honor journal TTL, and rollback peer top entry cleanly."""
    from datetime import datetime, timedelta, timezone
    from fl_studio_mcp import (
        action_journal,
        bridge_client,
        flp_transaction,
        job_manager,
        project_sync,
        state_store,
        variations,
    )

    state_dir = tmp_path / "shared_state"
    monkeypatch.setenv(state_store.STATE_DIR_ENV, str(state_dir))
    monkeypatch.setenv(state_store.PERSIST_STATE_ENV, "1")
    monkeypatch.delenv("FLMCP_JOURNAL_PATH", raising=False)
    monkeypatch.delenv("FLMCP_JOURNAL_PERSIST", raising=False)

    project_sync.reset_sync_tracker()
    variations.reset_takes_store()
    job_manager.reset_job_manager()
    session_console.clear_telemetry()

    flp = tmp_path / "CrossProc.flp"
    flp.write_bytes(b"FLhd-v1")

    # Simulate peer MCP server writing project_sync, takes, running job, and journal (1 expired + 1 fresh).
    peer_sync = project_sync.ProjectSyncTracker(persist=True, state_dir=state_dir)
    peer_sync.record_live_baseline(flp, version_id="v0001")
    flp.write_bytes(b"FLhd-v2")
    peer_sync.record_disk_commit(flp, version_id="v0002", summary="Peer arrangement")

    peer_takes = variations.TakesStore(persist=True, state_dir=state_dir)
    peer_takes.register_batch(
        kind="compose",
        label="Bassline",
        takes=[{"label": "Take A", "note_count": 8}, {"label": "Take B", "note_count": 12}],
    )

    state_store.save_state(
        "jobs",
        {
            "jobs": [
                {
                    "job_id": "peer-job-1",
                    "kind": "render",
                    "label": "Bounce Stems",
                    "status": "running",
                    "progress": 0.42,
                    "message": "rendering",
                    "created_at": 1700000000.0,
                    "elapsed_sec": 3.5,
                    "run_sec": 3.2,
                    "cancel_requested": False,
                }
            ]
        },
        base_dir=state_dir,
    )
    jobs_before = (state_dir / "jobs.json").read_text(encoding="utf-8")

    # Write a state-dir journal with one expired (> 7d) entry and one fresh reversible inverse entry.
    j_path = action_journal.default_state_journal_path()
    old_ts = (datetime.now(timezone.utc) - timedelta(days=10)).isoformat()
    fresh_ts = datetime.now(timezone.utc).isoformat()
    j_path.parent.mkdir(parents=True, exist_ok=True)
    j_path.write_text(
        json.dumps({
            "version": 1,
            "next_id": 3,
            "entries": [
                {
                    "id": 1,
                    "timestamp": old_ts,
                    "tool": "transport_set_tempo",
                    "args": {"bpm": 120},
                    "ok": True,
                    "strategy": "inverse",
                    "checkpoint": None,
                    "inverse": ["transport.setTempo", {"bpm": 110}],
                    "error": None,
                    "rolled_back": False,
                    "note": "expired",
                },
                {
                    "id": 2,
                    "timestamp": fresh_ts,
                    "tool": "transport_set_tempo",
                    "args": {"bpm": 140},
                    "ok": True,
                    "strategy": "inverse",
                    "checkpoint": None,
                    "inverse": ["transport.setTempo", {"bpm": 128}],
                    "error": None,
                    "rolled_back": False,
                    "note": "tempo bump",
                },
            ],
        }),
        encoding="utf-8",
    )

    # Ensure offline bridge, and fail loudly if default_manager() or get_job_manager() is ever called on poll!
    class _OfflineBridge:
        def is_connected(self) -> bool:
            return False

    monkeypatch.setattr(bridge_client, "get_client", lambda: _OfflineBridge())
    monkeypatch.setattr(
        flp_transaction,
        "default_manager",
        lambda *a, **kw: pytest.fail("collect_console_state must use FlpTransactionManager(persist_pending=False)"),
    )
    monkeypatch.setattr(
        job_manager,
        "get_job_manager",
        lambda *a, **kw: pytest.fail("collect_console_state must NEVER call get_job_manager() on read-only poll"),
    )
    monkeypatch.setattr(project_sync, "_is_fl_running", lambda: True)
    monkeypatch.setattr(project_sync, "_read_fl_title", lambda: "CrossProc.flp - FL Studio 2026")

    snap = console_server.collect_console_state(str(flp))
    assert snap["sync"]["state"] == "disk_ahead"
    assert snap["sync"]["commit_summary"] == "Peer arrangement"
    assert len(snap["takes"]) == 2
    assert snap["jobs"] and snap["jobs"][0]["job_id"] == "peer-job-1"
    assert snap["jobs"][0]["status"] == "running" and snap["jobs"][0]["done"] is False
    # WR1-L2: Expired entry (#1) filtered out by DEFAULT_JOURNAL_TTL_SEC; only fresh entry (#2) returned.
    assert [e["id"] for e in snap["journal"]] == [2]

    # Read-only poll MUST NOT mutate jobs.json, global _SYNC_STATE, or global telemetry takes!
    assert (state_dir / "jobs.json").read_text(encoding="utf-8") == jobs_before
    assert session_console.get_sync_state() is None
    assert "takes" not in session_console.latest_telemetry()

    # WR1-H4: POST /api/action for fl_rollback reloads persisted journal & rolls back top peer inverse entry!
    bridge_calls: list[tuple[str, dict[str, Any]]] = []

    class _FakeBridge:
        def is_connected(self) -> bool:
            return False

        def call(self, action: str, **params: Any) -> dict[str, Any]:
            bridge_calls.append((action, params))
            return {"ok": True}

    monkeypatch.setattr(action_journal, "get_client", lambda: _FakeBridge())
    with console_server.ConsoleServer(port=0, project_path=str(flp)) as srv:
        st, _, raw = _http_request(
            f"{srv.url}api/action",
            method="POST",
            headers={"Content-Type": "application/json", "X-FLMCP-Token": srv.token},
            body=json.dumps({
                "name": "fl_rollback",
                "arguments": {"steps": 1, "dry_run": False},
            }).encode("utf-8"),
        )
        assert st == 200, raw
        body = json.loads(raw)
        assert body["ok"] is True
        assert body["result"]["ok"] is True
        assert body["result"]["count"] == 1
        assert bridge_calls == [("transport.setTempo", {"bpm": 128})]
        # Refreshed console state shows the entry as rolled back!
        assert "(rolled back)" in body["state"]["journal"][0]["summary"]

    project_sync.reset_sync_tracker()
    variations.reset_takes_store()
    job_manager.reset_job_manager()
    session_console.clear_telemetry()


def test_http_project_path_confinement_blocks_outside_roots_and_allows_explicit_dirs(tmp_path, monkeypatch):
    """HTTP ?project_path= and POST /api/action project paths are confined to trusted roots."""
    from fl_studio_mcp import path_guard

    allowed_dir = tmp_path / "allowed"
    outside_dir = tmp_path / "outside"
    allowed_dir.mkdir()
    outside_dir.mkdir()
    inside_flp = allowed_dir / "Track.flp"
    outside_flp = outside_dir / "Outside.flp"
    inside_flp.write_bytes(b"FLhd")
    outside_flp.write_bytes(b"FLhd")

    # Restrict strictly to allowed_dir via FLMCP_ALLOWED_DIRS.
    monkeypatch.setenv(path_guard.ALLOWED_DIRS_ENV, str(allowed_dir))

    with console_server.ConsoleServer(
        port=0,
        dispatcher=lambda n, a: {"ok": True, "name": n, "args": a},
        state_provider=lambda pp: _sample_state(project_path=pp),
    ) as srv:
        # 1. Inside allowed root -> 200 on GET /api/state & POST /api/action.
        st_ok, _, raw_ok = _http_request(
            f"{srv.url}api/state?{urllib.parse.urlencode({'project_path': str(inside_flp)})}",
            headers={"X-FLMCP-Token": srv.token},
        )
        assert st_ok == 200 and Path(json.loads(raw_ok)["project"]["path"]).resolve() == inside_flp.resolve()

        st_act_ok, _, raw_act_ok = _http_request(
            f"{srv.url}api/action",
            method="POST",
            headers={"Content-Type": "application/json", "X-FLMCP-Token": srv.token},
            body=json.dumps({
                "name": "project_sync_status",
                "arguments": {"project_path": str(inside_flp)},
            }).encode("utf-8"),
        )
        assert st_act_ok == 200 and json.loads(raw_act_ok)["ok"] is True

        # 2. Outside allowed root (including traversal attempt) -> 400 on GET /api/state, 403 on POST /api/action.
        traversal = str(allowed_dir / ".." / "outside" / "Outside.flp")
        for bad_path in (str(outside_flp), traversal):
            st_bad, _, raw_bad = _http_request(
                f"{srv.url}api/state?{urllib.parse.urlencode({'project_path': bad_path})}",
                headers={"X-FLMCP-Token": srv.token},
            )
            assert st_bad == 400 and "outside" in json.loads(raw_bad)["error"].lower()

            st_act_bad, _, raw_act_bad = _http_request(
                f"{srv.url}api/action",
                method="POST",
                headers={"Content-Type": "application/json", "X-FLMCP-Token": srv.token},
                body=json.dumps({
                    "name": "project_sync_status",
                    "arguments": {"project_path": bad_path},
                }).encode("utf-8"),
            )
            assert st_act_bad == 403 and json.loads(raw_act_bad)["error"] == "action_not_allowed"

        # 3. Symlink escape inside allowed_dir pointing to outside_flp -> rejected!
        escape_link = allowed_dir / "Escape.flp"
        try:
            escape_link.symlink_to(outside_flp)
        except OSError:
            escape_link = None  # Windows without developer-mode symlink privileges
        if escape_link is not None:
            st_sym, _, _ = _http_request(
                f"{srv.url}api/state?{urllib.parse.urlencode({'project_path': str(escape_link)})}",
                headers={"X-FLMCP-Token": srv.token},
            )
            assert st_sym == 400
            st_sym_act, _, _ = _http_request(
                f"{srv.url}api/action",
                method="POST",
                headers={"Content-Type": "application/json", "X-FLMCP-Token": srv.token},
                body=json.dumps({
                    "name": "project_sync_status",
                    "arguments": {"project_path": str(escape_link)},
                }).encode("utf-8"),
            )
            assert st_sym_act == 403
