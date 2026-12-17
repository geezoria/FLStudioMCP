"""Standalone loopback HTTP server for the fLMCP Session Console 2.0.

Serves the interactive Session Console (A/B audio audition, Takes Keep/Discard,
Musical Diff, Background Jobs strip, Live <-> Offline Sync Banner, Action Journal)
to any local browser so terminal/CLI MCP hosts without MCP Apps iframe support
(Codex CLI, Cursor, Claude Code, etc.) get the full interactive UI.

Security model (strict by default):
- Binds strictly to IPv4 loopback ``127.0.0.1`` (non-loopback hosts raise ``ValueError``).
- Generates a per-server cryptographic session token (``secrets.token_urlsafe(24)``).
- Validates ``Host`` (DNS-rebinding defense) on every request and ``Origin`` (CSRF
  defense) whenever present.
- Requires ``X-FLMCP-Token`` (validated via ``hmac.compare_digest``) on ``/api/state``
  and ``POST /api/action``.
- Caps ``POST /api/action`` request bodies at 1 MiB (HTTP 413).
- Restricts ``POST /api/action`` to a strict allowlist of Session Console tools
  (never arbitrary shell, raw bridge, or FLP build calls).

Pure standard library at import time (Python 3.10+). ``ConsoleServer`` never
prints to stdout.
"""

from __future__ import annotations

import hmac
import http.server
import json
import logging
import os
import secrets
import socket
import threading
import urllib.parse
import webbrowser
from collections.abc import Callable
from pathlib import Path
from typing import Any

from . import path_guard, session_console

log = logging.getLogger(__name__)

DEFAULT_HOST = "127.0.0.1"
DEFAULT_POLL_MS = 2500
MAX_BODY_BYTES = 1_048_576  # 1 MiB
_DRAIN_CAP_BYTES = 4 * MAX_BODY_BYTES
TOKEN_HEADER = "X-FLMCP-Token"

_ALLOWED_BIND_HOSTS: frozenset[str] = frozenset({"127.0.0.1", "localhost"})

# Strict allowlist of Session Console actions dispatchable through POST /api/action.
ALLOWED_FLAT_TOOLS: frozenset[str] = frozenset({
    "project_sync_status",
    "project_sync_handoff",
    "project_version_diff",
    "project_version_rollback",
    "fl_take_keep",
    "fl_take_discard",
    "fl_take_list",
    "fl_job_cancel",
    "fl_job_list",
    "fl_history",
    "fl_rollback",
})

ALLOWED_COMPACT_ACTIONS: dict[str, frozenset[str]] = {
    "fl_flp": frozenset({
        "sync_status",
        "sync_handoff",
        "version_diff",
        "version_rollback",
    }),
    "fl_project": frozenset({
        "history",
        "rollback",
        "take_keep",
        "take_discard",
        "take_list",
        "job_cancel",
        "job_list",
    }),
}

_COMPACT_TO_FLAT: dict[tuple[str, str], str] = {
    ("fl_flp", "sync_status"): "project_sync_status",
    ("fl_flp", "sync_handoff"): "project_sync_handoff",
    ("fl_flp", "version_diff"): "project_version_diff",
    ("fl_flp", "version_rollback"): "project_version_rollback",
    ("fl_project", "history"): "fl_history",
    ("fl_project", "rollback"): "fl_rollback",
    ("fl_project", "take_keep"): "fl_take_keep",
    ("fl_project", "take_discard"): "fl_take_discard",
    ("fl_project", "take_list"): "fl_take_list",
    ("fl_project", "job_cancel"): "fl_job_cancel",
    ("fl_project", "job_list"): "fl_job_list",
}

_SECURITY_HEADERS: tuple[tuple[str, str], ...] = (
    ("X-Content-Type-Options", "nosniff"),
    ("X-Frame-Options", "DENY"),
    ("Referrer-Policy", "no-referrer"),
    ("Cache-Control", "no-store"),
)


def _validate_bind_host(host: str) -> str:
    """Validate that ``host`` is strictly loopback; always bind to ``127.0.0.1``."""
    if not isinstance(host, str):
        raise ValueError(f"ConsoleServer host must be a string, got {type(host).__name__}")
    cleaned = host.strip().casefold()
    if cleaned not in _ALLOWED_BIND_HOSTS:
        raise ValueError(
            f"ConsoleServer only binds to loopback 127.0.0.1; refusing non-loopback host {host!r}"
        )
    return DEFAULT_HOST


def _validate_port(port: int) -> int:
    if isinstance(port, bool) or not isinstance(port, int) or not (0 <= port <= 65535):
        raise ValueError(f"port must be an integer 0..65535, got {port!r}")
    return port


def _guard_optional_project_path(raw: str | Path | None) -> str | None:
    if raw is None:
        return None
    if isinstance(raw, str) and raw == "":
        return None
    guarded = path_guard.guard_path(raw, mode="read", purpose="project", allow_missing=True)
    return str(guarded)


def is_action_allowed(name: str, arguments: dict[str, Any] | None = None) -> bool:
    """Return True iff ``(name, arguments)`` is in the strict Session Console allowlist."""
    if not isinstance(name, str) or not name or name != name.strip():
        return False
    args = {} if arguments is None else arguments
    if not isinstance(args, dict):
        return False
    if name in ALLOWED_FLAT_TOOLS:
        return True
    allowed_actions = ALLOWED_COMPACT_ACTIONS.get(name)
    if allowed_actions is None:
        return False
    raw_action = args.get("action")
    if not isinstance(raw_action, str) or not raw_action or raw_action != raw_action.strip():
        return False
    if raw_action not in allowed_actions:
        return False
    inner_args = args.get("args")
    if inner_args is not None and not isinstance(inner_args, dict):
        return False
    return True


def _resolve_flat_call(name: str, arguments: dict[str, Any]) -> tuple[str, dict[str, Any]]:
    """Map an allowlisted flat or compact router call to its canonical flat tool call."""
    if name in ALLOWED_COMPACT_ACTIONS:
        action = str(arguments["action"])
        flat_name = _COMPACT_TO_FLAT[(name, action)]
        inner = arguments.get("args")
        return flat_name, dict(inner) if isinstance(inner, dict) else {}
    return name, dict(arguments)


def _ops_summary(ops: Any) -> tuple[int, str]:
    names = [str(op) for op in ops if op] if isinstance(ops, (list, tuple)) else []
    counts: dict[str, int] = {}
    for item in names:
        counts[item] = counts.get(item, 0) + 1
    parts = [k.replace("_", " ") + (f" ×{n}" if n > 1 else "") for k, n in counts.items()]
    return len(names), ", ".join(parts)


def _format_versions(listing: dict[str, Any] | None) -> list[dict[str, Any]]:
    if not listing or not listing.get("ok"):
        return []
    current = listing.get("current_version_id")
    rows: list[dict[str, Any]] = []
    for v in listing.get("versions") or []:
        if not isinstance(v, dict):
            continue
        ops, summary = _ops_summary(v.get("ops"))
        rows.append({
            "id": v.get("id"),
            "label": v.get("label") or v.get("kind") or "",
            "created": v.get("created"),
            "parent": v.get("parent"),
            "kind": v.get("kind"),
            "current": v.get("id") == current,
            "ops": ops,
            "ops_summary": summary,
        })
    return rows


def _read_console_history(limit: int = 25) -> dict[str, Any]:
    """Read recent journal entries, honoring durable state persistence when enabled."""
    from . import action_journal, state_store

    raw_persist = (os.environ.get("FLMCP_JOURNAL_PERSIST") or "").strip().lower()
    explicit = (os.environ.get("FLMCP_JOURNAL_PATH") or "").strip()
    if raw_persist in {"0", "false", "no", "off"} and not explicit:
        return action_journal.get_journal().history(limit=limit)
    path: str | Path | None = None
    if explicit:
        path = explicit
    elif state_store.env_requests_persistence():
        path = action_journal.default_state_journal_path()
    elif raw_persist in {"1", "true", "yes", "on"}:
        path = action_journal.default_journal_path()
    if path is not None:
        return action_journal.ActionJournal(persist_path=path).history(limit=limit)
    return action_journal.get_journal().history(limit=limit)


def _format_journal(history: dict[str, Any] | None) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for entry in (history or {}).get("entries") or []:
        if not isinstance(entry, dict):
            continue
        summary = entry.get("note") or entry.get("error") or entry.get("strategy") or ""
        if entry.get("rolled_back"):
            summary = f"{summary} (rolled back)".strip()
        rows.append({
            "id": entry.get("id"),
            "time": entry.get("timestamp"),
            "tool": entry.get("tool"),
            "summary": summary,
            "ok": bool(entry.get("ok")),
        })
    return rows


def _collect_takes(telemetry_takes: Any) -> list[dict[str, Any]]:
    cached = telemetry_takes if isinstance(telemetry_takes, list) else []
    try:
        from . import variations

        store = variations.get_takes_store()
        rows = store.console_takes_payload()
        known = {str(t.get("take_id")) for t in store.list_takes(include_resolved=True)}
    except Exception:  # noqa: BLE001
        log.debug("console state: takes store unavailable", exc_info=True)
        return list(cached)
    if not rows:
        return list(cached)
    known.update(str(r.get("take_id")) for r in rows)
    extras = [
        t for t in cached
        if isinstance(t, dict) and str(t.get("take_id")) not in known
    ]
    return session_console.record_takes([*rows, *extras])


def _collect_morph() -> dict[str, Any] | None:
    try:
        from . import sound_design

        def saved_at(snap: dict[str, Any]) -> float:
            val = snap.get("saved_at")
            return float(val) if isinstance(val, (int, float)) and not isinstance(val, bool) else 0.0

        snaps = [
            s for s in (sound_design.list_patch_snapshots() or {}).get("snapshots") or []
            if isinstance(s, dict) and s.get("name") and s.get("plugin")
        ]
        snaps.sort(key=saved_at, reverse=True)
        for pos, newer in enumerate(snaps):
            older = next((s for s in snaps[pos + 1:] if s["plugin"] == newer["plugin"]), None)
            if older is None:
                continue
            morph: dict[str, Any] = {
                "from": older["name"],
                "to": newer["name"],
                "amount": 0.0,
                "plugin": newer["plugin"],
            }
            try:
                target = sound_design.load_patch_snapshot(str(newer["name"]))
            except (OSError, ValueError):
                target = {}
            for key in ("index", "slot"):
                val = target.get(key) if isinstance(target, dict) else None
                if isinstance(val, int) and not isinstance(val, bool):
                    morph[key] = val
            if isinstance(target, dict) and target.get("location") in ("channel", "mixer"):
                morph["location"] = target["location"]
            return morph
    except Exception:  # noqa: BLE001
        log.debug("console state: patch snapshots unavailable", exc_info=True)
    return None


def collect_console_state(project_path: str | None = None) -> dict[str, Any]:
    """Collect a fresh JSON-safe Session Console snapshot for standalone browser mode.

    Validates ``project_path`` via ``path_guard.guard_path`` when supplied. Never
    raises when FL Studio is offline or optional runtime stores are empty.
    """
    guarded_path = _guard_optional_project_path(project_path)

    connected = False
    live: dict[str, Any] | None = None
    try:
        from .bridge_client import get_client

        client = get_client()
        connected = bool(client.is_connected())
        if connected:
            try:
                reply = client.call("project.metadata")
                if isinstance(reply, dict):
                    live = reply
            except Exception:  # noqa: BLE001
                log.debug("console state: project.metadata failed", exc_info=True)
    except Exception:  # noqa: BLE001
        log.debug("console state: bridge client unavailable", exc_info=True)

    if guarded_path is None and connected:
        try:
            from . import fl_windows, flp_transaction

            title_fn = getattr(fl_windows, "fl_main_window_title", None)
            title = title_fn() if callable(title_fn) else None
            if title:
                resolved = flp_transaction.resolve_live_project_path(window_title=str(title))
                if resolved.get("ok") and resolved.get("path"):
                    guarded_path = _guard_optional_project_path(resolved["path"])
        except Exception:  # noqa: BLE001
            log.debug("console state: live project path lookup failed", exc_info=True)

    memory: dict[str, Any] | None = None
    try:
        from . import project_memory

        memory = project_memory.load_memory(guarded_path)
    except Exception:  # noqa: BLE001
        log.debug("console state: project memory unavailable", exc_info=True)

    listing: dict[str, Any] | None = None
    if guarded_path:
        try:
            from . import flp_transaction

            listing = flp_transaction.default_manager().list_versions(guarded_path)
        except Exception:  # noqa: BLE001
            log.debug("console state: version listing unavailable", exc_info=True)

    sync_info: dict[str, Any] | None = None
    if guarded_path:
        try:
            from . import project_sync

            raw_unsaved = live.get("has_unsaved_changes") if isinstance(live, dict) else None
            sync_info = project_sync.get_sync_status(
                guarded_path,
                fl_running=True if connected else None,
                has_unsaved_edits=raw_unsaved if isinstance(raw_unsaved, bool) else None,
            )
            session_console.record_sync_state(sync_info)
        except Exception:  # noqa: BLE001
            log.debug("console state: project sync status unavailable", exc_info=True)

    history: dict[str, Any] = {}
    try:
        history = _read_console_history(limit=25)
    except Exception:  # noqa: BLE001
        log.debug("console state: action journal unavailable", exc_info=True)

    jobs: list[dict[str, Any]] = []
    try:
        from . import job_manager

        jobs = job_manager.get_job_manager().list_jobs(include_finished=True, limit=15)
    except Exception:  # noqa: BLE001
        log.debug("console state: background jobs unavailable", exc_info=True)

    telemetry = session_console.latest_telemetry()
    takes = _collect_takes(telemetry.get("takes"))
    morph = _collect_morph()

    context = (memory or {}).get("musical_context") or {}
    proj_name = Path(guarded_path).stem if guarded_path else None
    if not proj_name and live:
        proj_name = live.get("title") or None
    bpm = context.get("bpm")
    if bpm is None and live:
        bpm = live.get("tempo") or live.get("bpm")

    state: dict[str, Any] = {
        "ok": True,
        "resource_uri": session_console.CONSOLE_RESOURCE_URI,
        "mode": "flat",
        "project": {
            "name": proj_name or "Untitled",
            "path": guarded_path,
            "bpm": bpm,
            "key": context.get("key"),
            "scale": context.get("scale"),
        },
        "bridge": {
            "connected": connected,
            "status": "online" if connected else "offline",
        },
        "versions": _format_versions(listing),
        "head": (listing or {}).get("head"),
        "journal": _format_journal(history),
        "takes": takes,
        "jobs": jobs,
        "tools": dict(session_console.ALL_DEFAULT_TOOLS),
        "tool_actions": {},
    }
    if memory is not None:
        state["memory"] = memory
    if morph is not None:
        state["morph"] = morph
    for key in ("energy", "meters", "ab_audio"):
        if telemetry.get(key):
            state[key] = telemetry[key]
    if sync_info is not None:
        state["sync"] = sync_info
    elif telemetry.get("sync"):
        state["sync"] = telemetry["sync"]
    return state


def _extract_mcp_result(result: Any) -> dict[str, Any]:
    """Convert an MCP ``CallToolResult`` into a plain dict; raise ``ValueError`` on tool errors."""
    if getattr(result, "is_error", False):
        content = getattr(result, "content", None) or []
        err_text = next(
            (
                getattr(block, "text")
                for block in content
                if isinstance(getattr(block, "text", None), str) and getattr(block, "text")
            ),
            "Tool call failed",
        )
        raise ValueError(str(err_text))
    structured = getattr(result, "structured_content", None)
    if isinstance(structured, dict):
        return structured
    content = getattr(result, "content", None) or []
    for block in content:
        text = getattr(block, "text", None)
        if isinstance(text, str) and text.strip():
            try:
                parsed = json.loads(text)
            except ValueError:
                return {"ok": True, "text": text}
            return parsed if isinstance(parsed, dict) else {"ok": True, "value": parsed}
    return {"ok": True}


class _LoopbackHTTPServer(http.server.ThreadingHTTPServer):
    daemon_threads = True
    allow_reuse_address = True

    def __init__(
        self,
        server_address: tuple[str, int],
        handler_class: type[http.server.BaseHTTPRequestHandler],
        console_server: ConsoleServer,
    ) -> None:
        self.console_server = console_server
        super().__init__(server_address, handler_class)


class _ConsoleRequestHandler(http.server.BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    server: _LoopbackHTTPServer

    def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
        log.debug("console_http: " + format, *args)

    def _allowed_hosts(self) -> set[str]:
        port = self.server.console_server.port
        allowed = {f"127.0.0.1:{port}", f"localhost:{port}"}
        if port == 80:
            allowed.update({"127.0.0.1", "localhost"})
        return allowed

    def _allowed_origins(self) -> set[str]:
        port = self.server.console_server.port
        allowed = {f"http://127.0.0.1:{port}", f"http://localhost:{port}"}
        if port == 80:
            allowed.update({"http://127.0.0.1", "http://localhost"})
        return allowed

    def _send_bytes(
        self,
        status: int,
        body: bytes,
        *,
        content_type: str,
        extra_headers: tuple[tuple[str, str], ...] = (),
        close_after: bool = False,
    ) -> None:
        if close_after:
            self.close_connection = True
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        if close_after:
            self.send_header("Connection", "close")
        for key, value in _SECURITY_HEADERS:
            self.send_header(key, value)
        for key, value in extra_headers:
            self.send_header(key, value)
        self.end_headers()
        self.wfile.write(body)
        self.wfile.flush()

    def _send_json(self, status: int, payload: dict[str, Any], *, close_after: bool = False) -> None:
        raw = json.dumps(payload, ensure_ascii=False, default=str, allow_nan=False).encode("utf-8")
        self._send_bytes(
            status,
            raw,
            content_type="application/json; charset=utf-8",
            close_after=close_after,
        )

    def _validate_host_and_origin(self) -> bool:
        hosts = self.headers.get_all("Host") or []
        if len(hosts) != 1 or not isinstance(hosts[0], str) or hosts[0].strip().casefold() not in self._allowed_hosts():
            self._send_json(403, {"ok": False, "error": "forbidden_host"}, close_after=True)
            return False
        origins = self.headers.get_all("Origin") or []
        if len(origins) > 1:
            self._send_json(403, {"ok": False, "error": "forbidden_origin"}, close_after=True)
            return False
        if len(origins) == 1:
            origin = origins[0]
            if not isinstance(origin, str) or origin.strip().casefold() not in self._allowed_origins():
                self._send_json(403, {"ok": False, "error": "forbidden_origin"}, close_after=True)
                return False
        return True

    def _validate_token(self) -> bool:
        tokens = self.headers.get_all(TOKEN_HEADER) or []
        expected = self.server.console_server.token
        if (
            len(tokens) != 1
            or not isinstance(tokens[0], str)
            or not tokens[0]
            or not hmac.compare_digest(tokens[0], expected)
        ):
            self._send_json(403, {"ok": False, "error": "invalid_token"}, close_after=True)
            return False
        return True

    def _parse_project_query(self, query: str) -> tuple[bool, str | None]:
        params = urllib.parse.parse_qs(query, keep_blank_values=True)
        if "project_path" not in params:
            return True, self.server.console_server.project_path
        raw_val = params["project_path"][0]
        try:
            return True, _guard_optional_project_path(raw_val)
        except ValueError as exc:
            self._send_json(400, {"ok": False, "error": str(exc)})
            return False, None

    def _drain_oversized_body(self, remaining: int) -> None:
        """Discard a modest unread oversized body so Windows clients read HTTP 413 cleanly."""
        to_drain = min(remaining, _DRAIN_CAP_BYTES)
        try:
            self.connection.settimeout(0.25)
            while to_drain > 0:
                chunk = self.rfile.read(min(65536, to_drain))
                if not chunk:
                    break
                to_drain -= len(chunk)
        except OSError:
            log.debug("console_http: oversized body drain ended early", exc_info=True)
        try:
            self.connection.shutdown(socket.SHUT_WR)
        except OSError:
            log.debug("console_http: shutdown(SHUT_WR) after 413 ignored", exc_info=True)

    def do_GET(self) -> None:  # noqa: N802
        if not self._validate_host_and_origin():
            return
        parsed = urllib.parse.urlsplit(self.path)
        if parsed.path == "/":
            ok, proj_path = self._parse_project_query(parsed.query)
            if not ok:
                return
            cs = self.server.console_server
            state = cs.get_state(proj_path)
            html = session_console.build_console_html(
                state,
                standalone_api={"baseUrl": "", "token": cs.token, "pollMs": cs.poll_ms},
            )
            self._send_bytes(
                200,
                html.encode("utf-8"),
                content_type="text/html; charset=utf-8",
                extra_headers=(("Content-Security-Policy", session_console.CONSOLE_STANDALONE_CSP),),
            )
            return
        if parsed.path == "/api/state":
            if not self._validate_token():
                return
            ok, proj_path = self._parse_project_query(parsed.query)
            if not ok:
                return
            state = self.server.console_server.get_state(proj_path)
            self._send_json(200, state)
            return
        if parsed.path == "/api/action":
            self._send_json(405, {"ok": False, "error": "method_not_allowed"})
            return
        self._send_json(404, {"ok": False, "error": "not_found"})

    def do_POST(self) -> None:  # noqa: N802
        if not self._validate_host_and_origin():
            return
        parsed = urllib.parse.urlsplit(self.path)
        if parsed.path in ("/", "/api/state"):
            self._send_json(405, {"ok": False, "error": "method_not_allowed"})
            return
        if parsed.path != "/api/action":
            self._send_json(404, {"ok": False, "error": "not_found"})
            return
        if not self._validate_token():
            return

        transfer_encoding = (self.headers.get("Transfer-Encoding") or "").strip().casefold()
        if transfer_encoding and transfer_encoding != "identity":
            self._send_json(400, {"ok": False, "error": "chunked_encoding_not_supported"}, close_after=True)
            return

        raw_lengths = self.headers.get_all("Content-Length") or []
        if not raw_lengths:
            self._send_json(411, {"ok": False, "error": "content_length_required"}, close_after=True)
            return
        if len(raw_lengths) != 1:
            self._send_json(400, {"ok": False, "error": "invalid_content_length"}, close_after=True)
            return
        try:
            content_length = int(raw_lengths[0].strip())
        except ValueError:
            self._send_json(400, {"ok": False, "error": "invalid_content_length"}, close_after=True)
            return
        if content_length < 0:
            self._send_json(400, {"ok": False, "error": "invalid_content_length"}, close_after=True)
            return
        if content_length > MAX_BODY_BYTES:
            self._send_json(413, {"ok": False, "error": "payload_too_large"}, close_after=True)
            self._drain_oversized_body(content_length)
            return

        body = self.rfile.read(content_length) if content_length else b""
        if len(body) > MAX_BODY_BYTES:
            self._send_json(413, {"ok": False, "error": "payload_too_large"}, close_after=True)
            return

        try:
            payload = json.loads(body.decode("utf-8"))
        except (UnicodeDecodeError, ValueError):
            self._send_json(400, {"ok": False, "error": "invalid_json"})
            return
        if not isinstance(payload, dict):
            self._send_json(400, {"ok": False, "error": "invalid_request"})
            return

        name = payload.get("name")
        arguments = payload.get("arguments")
        if not isinstance(name, str) or not name:
            self._send_json(400, {"ok": False, "error": "invalid_request"})
            return
        if arguments is None:
            arguments = {}
        if not isinstance(arguments, dict):
            self._send_json(400, {"ok": False, "error": "invalid_request"})
            return

        if not is_action_allowed(name, arguments):
            self._send_json(403, {"ok": False, "error": "action_not_allowed"})
            return

        cs = self.server.console_server
        try:
            result = cs.dispatch(name, arguments)
        except ValueError as exc:
            self._send_json(400, {"ok": False, "error": str(exc)})
            return
        except Exception as exc:  # noqa: BLE001
            log.debug("console action %s failed", name, exc_info=True)
            self._send_json(500, {"ok": False, "error": str(exc) or "action_failed"})
            return

        try:
            refreshed_state = cs.get_state(cs.project_path)
        except Exception:  # noqa: BLE001
            log.debug("console state refresh after %s failed", name, exc_info=True)
            refreshed_state = {}

        self._send_json(200, {"ok": True, "result": result, "state": refreshed_state})

    def do_OPTIONS(self) -> None:  # noqa: N802
        if not self._validate_host_and_origin():
            return
        self._send_json(405, {"ok": False, "error": "method_not_allowed"})


class ConsoleServer:
    """Loopback-only HTTP server exposing Session Console 2.0 to a local browser."""

    def __init__(
        self,
        *,
        host: str = DEFAULT_HOST,
        port: int = 0,
        project_path: str | None = None,
        token: str | None = None,
        poll_ms: int = DEFAULT_POLL_MS,
        dispatcher: Callable[[str, dict[str, Any]], Any] | None = None,
        state_provider: Callable[[str | None], dict[str, Any]] | None = None,
    ) -> None:
        self._host = _validate_bind_host(host)
        self._requested_port = _validate_port(port)
        self._port = self._requested_port
        self._project_path = _guard_optional_project_path(project_path)
        if token is None:
            self._token = secrets.token_urlsafe(24)
        else:
            if not isinstance(token, str) or not token.strip() or any(ord(c) < 0x20 for c in token):
                raise ValueError("token must be a non-empty string without control characters")
            self._token = token
        if isinstance(poll_ms, bool) or not isinstance(poll_ms, int) or poll_ms < 0:
            raise ValueError(f"poll_ms must be a non-negative integer, got {poll_ms!r}")
        self._poll_ms = poll_ms
        self._dispatcher = dispatcher
        self._state_provider = state_provider
        self._httpd: _LoopbackHTTPServer | None = None
        self._thread: threading.Thread | None = None
        self._lifecycle_lock = threading.Lock()
        self._mcp_lock = threading.Lock()
        self._mcp_app: Any = None

    @property
    def host(self) -> str:
        return self._host

    @property
    def port(self) -> int:
        return self._port

    @property
    def token(self) -> str:
        return self._token

    @property
    def poll_ms(self) -> int:
        return self._poll_ms

    @property
    def project_path(self) -> str | None:
        return self._project_path

    @property
    def url(self) -> str:
        return f"http://{self._host}:{self._port}/"

    def start(self) -> None:
        with self._lifecycle_lock:
            if self._httpd is not None:
                return
            httpd = _LoopbackHTTPServer((self._host, self._requested_port), _ConsoleRequestHandler, self)
            self._port = int(httpd.server_address[1])
            thread = threading.Thread(
                target=httpd.serve_forever,
                kwargs={"poll_interval": 0.1},
                name=f"flmcp-console-{self._port}",
                daemon=True,
            )
            self._httpd = httpd
            self._thread = thread
            thread.start()
            log.info("fLMCP Session Console listening on %s", self.url)

    def stop(self) -> None:
        with self._lifecycle_lock:
            httpd = self._httpd
            thread = self._thread
            self._httpd = None
            self._thread = None
        if httpd is not None:
            try:
                httpd.shutdown()
            finally:
                httpd.server_close()
        if thread is not None and thread.is_alive():
            thread.join(timeout=5.0)

    def __enter__(self) -> ConsoleServer:
        self.start()
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.stop()

    def get_state(self, project_path: str | None = None) -> dict[str, Any]:
        provider = self._state_provider or collect_console_state
        state = provider(project_path)
        if not isinstance(state, dict):
            return {"ok": True, "resource_uri": session_console.CONSOLE_RESOURCE_URI, "mode": "flat"}
        return state

    def _get_mcp_app(self) -> Any:
        if self._mcp_app is not None:
            return self._mcp_app
        from . import server as server_mod

        prev_toolsets = os.environ.get("FLMCP_TOOLSETS")
        os.environ["FLMCP_TOOLSETS"] = "all"
        try:
            self._mcp_app = server_mod.build_app()
        finally:
            if prev_toolsets is None:
                os.environ.pop("FLMCP_TOOLSETS", None)
            else:
                os.environ["FLMCP_TOOLSETS"] = prev_toolsets
        return self._mcp_app

    def _default_dispatch(self, name: str, arguments: dict[str, Any]) -> Any:
        import anyio
        from mcp.client import Client

        flat_name, flat_args = _resolve_flat_call(name, arguments)
        with self._mcp_lock:
            app = self._get_mcp_app()

            async def _invoke() -> Any:
                async with Client(app) as client:
                    return await client.call_tool(flat_name, flat_args)

            raw_result = anyio.run(_invoke)
        return _extract_mcp_result(raw_result)

    def dispatch(self, name: str, arguments: dict[str, Any]) -> Any:
        """Dispatch an allowlisted Session Console action."""
        if not is_action_allowed(name, arguments):
            raise ValueError(f"Action {name!r} is not allowed in Session Console")
        if self._dispatcher is not None:
            return self._dispatcher(name, arguments)
        return self._default_dispatch(name, arguments)


def serve_console(
    *,
    port: int = 0,
    project_path: str | None = None,
    open_browser: bool = True,
    stop_event: threading.Event | None = None,
) -> None:
    """Run the standalone loopback Session Console until interrupted (or ``stop_event`` is set)."""
    from . import state_store

    set_default_persist = state_store.PERSIST_STATE_ENV not in os.environ
    if set_default_persist:
        os.environ[state_store.PERSIST_STATE_ENV] = "1"
    waiter = stop_event if stop_event is not None else threading.Event()
    try:
        with ConsoleServer(port=port, project_path=project_path) as srv:
            print(f"fLMCP Session Console running at {srv.url}", flush=True)
            print("Press Ctrl+C to stop.", flush=True)
            if open_browser:
                try:
                    webbrowser.open(srv.url)
                except Exception:  # noqa: BLE001
                    log.debug("Could not open browser for %s", srv.url, exc_info=True)
            try:
                while not waiter.wait(0.25):
                    pass
            except KeyboardInterrupt:
                pass
    finally:
        if set_default_persist:
            os.environ.pop(state_store.PERSIST_STATE_ENV, None)


__all__ = [
    "ALLOWED_COMPACT_ACTIONS",
    "ALLOWED_FLAT_TOOLS",
    "ConsoleServer",
    "DEFAULT_HOST",
    "DEFAULT_POLL_MS",
    "MAX_BODY_BYTES",
    "TOKEN_HEADER",
    "collect_console_state",
    "is_action_allowed",
    "serve_console",
]
