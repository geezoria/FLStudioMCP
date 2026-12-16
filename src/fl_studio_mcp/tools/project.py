"""Project-level: new / open / save / render / undo / metadata."""

from __future__ import annotations

import inspect
import logging
import os
import re
import threading
from pathlib import Path
from typing import Annotated, Any, Literal, Optional

from mcp.server.mcpserver import Context
from pydantic import Field

from .. import flp_transaction, path_guard, state_store
from ..bridge_client import get_client
from ..protocol import RPCError
from ._meta import ToolRegistrar

log = logging.getLogger(__name__)

# One manager per server process: pending transactions live in memory between tool calls,
# and persist to `~/.flmcp/state/transactions.json` when explicitly enabled via
# `FLMCP_PERSIST_STATE=1` or `FLMCP_STATE_DIR`.
_TX_MANAGER = flp_transaction.default_manager(
    persist_pending=state_store.env_requests_persistence(),
)


def get_tx_manager() -> flp_transaction.FlpTransactionManager:
    """The process-wide FLP transaction manager used by the `project_tx_*` tools."""
    return _TX_MANAGER


# FL's CLI renders one project at a time: two headless FL processes racing for the
# same install (and its temp/export folders) corrupt each other's output.
_CLI_RENDER_LOCK = threading.Lock()
_RENDER_LOCK_POLL_SEC = 0.5

# How long a reopen waits for FL's OnProjectLoad before reporting `reloaded=None`.
REOPEN_CONFIRM_SEC = 15.0


_FL_MACRO_PATH_RE = re.compile(r"^%(?:FLStudio[A-Za-z0-9_]*|Data)%(.*)$", re.IGNORECASE | re.DOTALL)


def _guard_optional_path(
    raw: str | os.PathLike[str] | None,
    *,
    mode: Literal["read", "write"] = "read",
    purpose: str = "file",
) -> str | None:
    if raw is None or (isinstance(raw, str) and raw == ""):
        return None
    path_guard.guard_path(raw, mode=mode, purpose=purpose, allow_missing=True)
    return os.fspath(raw)


def _guard_path_list(
    items: list[str] | None,
    *,
    mode: Literal["read", "write"] = "read",
    purpose: str = "file",
) -> None:
    if items is None:
        return
    for item in items:
        path_guard.guard_path(item, mode=mode, purpose=purpose, allow_missing=True)


def _guard_fl_macro_or_path(
    raw: str | os.PathLike[str],
    *,
    mode: Literal["read", "write"] = "read",
    purpose: str = "channel sample",
) -> None:
    """Validate a path or FL Studio symbolic macro (`%FLStudio*` / `%Data%`).

    Never blind-skips validation for FL macros: rejects NUL/control characters
    (``ord(c) < 32``), whitespace-only strings, ``..`` segments across both ``/``
    and ``\\``, ``:`` (drive/ADS), and UNC/double-slash prefixes.
    """
    if not isinstance(raw, str):
        path_guard.guard_path(raw, mode=mode, purpose=purpose, allow_missing=True)
        return
    if "\x00" in raw:
        raise ValueError(f"{purpose} path must not contain NUL bytes")
    if any(ord(c) < 0x20 for c in raw):
        raise ValueError(f"{purpose} path must not contain ASCII control characters")
    stripped = raw.strip()
    if not stripped:
        raise ValueError(f"{purpose} path must not be empty")

    if stripped.casefold().startswith(("%flstudio", "%data%")):
        m = _FL_MACRO_PATH_RE.match(stripped)
        if not m:
            raise ValueError(f"Malformed FL Studio macro in {purpose} path: {raw!r}")
        rest = m.group(1)
        if rest.startswith(("\\\\", "//")) or "\\\\" in stripped or "//" in stripped:
            raise ValueError(f"{purpose} macro path must not contain UNC or double-slash prefixes: {raw!r}")
        if ":" in stripped:
            raise ValueError(f"{purpose} macro path must not contain ':' (drive or alternate data stream): {raw!r}")
        segments = re.split(r"[/\\]+", stripped)
        if any(seg == ".." or seg.strip() == ".." for seg in segments):
            raise ValueError(f"{purpose} macro path must not contain parent-directory traversal ('..'): {raw!r}")
        return

    path_guard.guard_path(raw, mode=mode, purpose=purpose, allow_missing=True)


def _guard_channel_specs(channels: list[dict[str, Any]] | None) -> None:
    if not isinstance(channels, list):
        return
    for ch in channels:
        if not isinstance(ch, dict):
            continue
        sample_path = ch.get("sample_path")
        if sample_path is not None and (not isinstance(sample_path, str) or sample_path != ""):
            _guard_fl_macro_or_path(sample_path, mode="read", purpose="channel sample")
        patch_path = ch.get("patch_path")
        if patch_path is not None and (not isinstance(patch_path, str) or patch_path != ""):
            path_guard.guard_path(patch_path, mode="read", purpose="channel patch", allow_missing=True)


def _guard_mixer_chains(mixer_chains: dict[str, Any] | None) -> None:
    if not isinstance(mixer_chains, dict):
        return
    for spec in mixer_chains.values():
        if isinstance(spec, (str, os.PathLike)):
            if not isinstance(spec, str) or spec != "":
                path_guard.guard_path(spec, mode="read", purpose="mixer chain preset", allow_missing=True)
        elif isinstance(spec, dict):
            patch_path = spec.get("patch_path")
            if patch_path is not None and (not isinstance(patch_path, str) or patch_path != ""):
                path_guard.guard_path(patch_path, mode="read", purpose="mixer chain preset", allow_missing=True)


def _guard_tx_paths(tx_id: str, *, mode: Literal["read", "write"]) -> None:
    """Re-validate a pending transaction's project path and queued op paths against `path_guard`.

    Ensures a transaction created or rehydrated before `FLMCP_ALLOWED_DIRS` was narrowed
    cannot preview or commit outside the active allowlist.
    """
    with _TX_MANAGER._lock:
        tx = _TX_MANAGER._txs.get(tx_id)
        if tx is None:
            return
        tx_path = tx.path
        ops_snapshot = list(tx.ops)

    path_guard.guard_path(tx_path, mode=mode, purpose="project", allow_missing=True)
    for entry in ops_snapshot:
        if not isinstance(entry, dict):
            continue
        op = str(entry.get("op") or "")
        payload = entry.get("payload")
        if not isinstance(payload, dict):
            continue
        if op == "add_channels" or "channels" in payload:
            _guard_channel_specs(payload.get("channels"))
        if "mixer_chains" in payload:
            _guard_mixer_chains(payload.get("mixer_chains"))
        if "patch_path" in payload:
            _guard_optional_path(payload.get("patch_path"), mode="read", purpose=f"{op or 'tx'} patch")
        if "sample_path" in payload:
            sample_path = payload.get("sample_path")
            if sample_path is not None and (not isinstance(sample_path, str) or sample_path != ""):
                _guard_fl_macro_or_path(sample_path, mode="read", purpose=f"{op or 'tx'} sample")


def _bridge_unavailable(exc: BaseException) -> bool:
    return isinstance(exc, RPCError) and "bridge unavailable" in str(exc).casefold()


def _fl_closed() -> bool:
    from .. import fl_render

    return fl_render.fl_instance_count() == 0


def _changed_flag_check() -> Any:
    """A `check_changed_fn` for commits/rollbacks: FL's project changed-flag, asked every time.

    The heartbeat can't decide whether FL is there: FL 2026 has no background tick, so
    the heartbeat goes stale 5 s after the last call while FL (and its unsaved work) is
    still open. The check therefore always asks the bridge. Only an unreachable bridge
    *and* no running FL process count as "nothing unsaved" (`False`). If FL is running
    but its bridge can't answer, the check raises and the commit/rollback aborts.
    """

    def check() -> Any:
        try:
            client = get_client()
        except Exception as exc:  # noqa: BLE001 - a broken bridge folder only matters while FL runs
            if _fl_closed():
                return False
            raise RuntimeError(f"FL Studio is running but its bridge can't be used: {exc}") from exc
        try:
            res = client.call("project.changedFlag")
            if isinstance(res, dict) and (res.get("ok") is not False or "changed" in res):
                return res
        except Exception as exc:  # noqa: BLE001 - classify, then fall back or re-raise
            if _bridge_unavailable(exc):
                if _fl_closed():
                    return False  # no FL process, so no in-memory work to lose
                raise
            if "unknown action" not in str(exc).casefold():
                raise
        # Older bridges lack project.changedFlag.
        meta = client.call("project.metadata")
        if not isinstance(meta, dict):
            raise ValueError("project.metadata returned no object")
        if meta.get("ok") is False:
            return meta
        return {"changed": meta.get("has_unsaved_changes")}

    return check


def _resolve_project_path(project_path: str | None) -> tuple[str | None, dict[str, Any] | None]:
    """`(path, None)` for an explicit path or the project open in FL, else `(None, error)`.

    The error is `flp_transaction.resolve_live_project_path`'s structured answer
    (`error='unsaved_project'` plus a hint), ready to return from a tool.
    """
    if project_path is not None:
        return project_path, None
    from .. import fl_windows

    title_fn = getattr(fl_windows, "fl_main_window_title", None)
    try:
        title = title_fn() if callable(title_fn) else None
    except Exception:  # noqa: BLE001 - title lookup is best effort
        title = None
    resolved = flp_transaction.resolve_live_project_path(window_title=str(title or ""))
    if not resolved.get("ok"):
        if title_fn is None:
            resolved["hint"] = "Pass `project_path` explicitly (path to the saved .flp)."
        return None, resolved
    return resolved["path"], None


def _reopen_fn(reopen: bool) -> Any:
    if not reopen:
        return None
    from .. import fl_windows

    reopen_fn = getattr(fl_windows, "reopen_project_in_fl", None)
    if reopen_fn is None:
        return None

    def reopen_and_confirm(path: str) -> Any:
        # `reloaded` is only reported True once FL's OnProjectLoad confirms the load.
        return reopen_fn(path, confirm_load_sec=REOPEN_CONFIRM_SEC)

    return reopen_and_confirm


def _confirm(ctx: Any, *, message: str, summary: dict[str, Any]) -> dict[str, Any] | None:
    """Ask the user through MCP elicitation before a destructive file write.

    Returns None when there is no `ctx` (direct calls, tests): go ahead. Otherwise
    the `mcp_ux.confirm_or_elicit` answer; clients that can't elicit approve
    (`fallback_approve=True`), so only an explicit decline or cancel stops the call.
    Sync tools run in an anyio worker thread, where `from_thread.run` reaches the
    server's event loop. Never raises: a broken elicitation approves.
    """
    if ctx is None:
        return None
    import asyncio
    import functools

    from .. import mcp_ux

    ask = functools.partial(
        mcp_ux.confirm_or_elicit, ctx, message=message, summary=summary, fallback_approve=True,
    )
    try:
        from anyio import from_thread

        return from_thread.run(ask)
    except Exception as exc:  # noqa: BLE001 - not in an anyio worker thread
        log.debug("from_thread elicitation unavailable: %s", exc)
    try:
        asyncio.get_running_loop()
    except RuntimeError:
        try:
            return asyncio.run(ask())
        except Exception as exc:  # noqa: BLE001 - elicitation is best effort
            log.debug("elicitation failed: %s", exc)
            return {"approved": True, "mode": "fallback_preview", "reason": f"{type(exc).__name__}: {exc}"}
    # On the event-loop thread a sync tool can't await: behave like a non-eliciting client.
    return {"approved": True, "mode": "fallback_preview", "reason": "no worker thread for elicitation"}


def _not_confirmed(answer: dict[str, Any], **extra: Any) -> dict[str, Any]:
    return {
        "ok": False,
        "error": "not_confirmed",
        "confirmation": {k: v for k, v in answer.items() if k != "summary"},
        **extra,
    }


def _tx_is_open(tx_id: Any) -> bool:
    """Whether `tx_id` is still a pending transaction of the shared manager."""
    try:
        with _TX_MANAGER._lock:
            return str(tx_id) in _TX_MANAGER._txs
    except Exception:  # noqa: BLE001
        return False


def _tx_summary(tx_id: str) -> dict[str, Any] | None:
    """Label, project, queued ops and current head of an open transaction, or None if unknown."""
    public = getattr(_TX_MANAGER, "summary", None)
    if callable(public):
        try:
            return public(tx_id)
        except Exception:  # noqa: BLE001 - unknown ids fail in commit() with the proper error
            return None
    # Read the transaction under the manager's lock: a concurrent queue()/commit()
    # mutates `ops` or drops the transaction.
    try:
        with _TX_MANAGER._lock:
            tx = _TX_MANAGER._get_tx(tx_id)
            ops = list(tx.ops)
            tx_path, label = tx.path, tx.label
    except Exception:  # noqa: BLE001 - unknown ids fail in commit() with the proper error
        return None
    counts: dict[str, int] = {}
    for item in ops:
        name = str(item.get("op") or "?") if isinstance(item, dict) else "?"
        counts[name] = counts.get(name, 0) + 1
    summary: dict[str, Any] = {
        "tx_id": tx_id,
        "project_path": str(tx_path),
        "label": label,
        "op_count": len(ops),
        "ops": counts,
    }
    try:
        summary["current_head"] = _TX_MANAGER.list_versions(tx_path).get("head")
    except Exception:  # noqa: BLE001 - version history is informational here
        pass
    return summary


def _record_planned_energy(curve: Any) -> bool:
    """Show an arranger's planned energy curve in the Session Console's energy chart."""
    if not isinstance(curve, dict) or not curve.get("sections"):
        return False
    try:
        import copy

        from .. import session_console

        for name in ("record_energy_curve", "record_planned_energy"):
            recorder = getattr(session_console, name, None)
            if callable(recorder):
                recorder(curve)
                return True
        lock = getattr(session_console, "_TELEMETRY_LOCK", None)
        telemetry = getattr(session_console, "_TELEMETRY", None)
        if lock is None or not isinstance(telemetry, dict):
            return False
        energy = {
            "sections": copy.deepcopy(curve.get("sections") or []),
            "current": copy.deepcopy(curve.get("current") or []),
            "reference": copy.deepcopy(curve.get("reference") or []),
            "axis_unit": str(curve.get("axis_unit") or "bar"),
            "planned": True,
        }
        with lock:
            telemetry["energy"] = energy
        return True
    except Exception:  # noqa: BLE001 - console telemetry must never fail the arrangement
        log.debug("could not record the planned energy curve", exc_info=True)
        return False


def _journal_entries(limit: int = 500, journal: Any = None) -> list[dict[str, Any]]:
    """Recent Action Journal entries: the server's live journal (`journal`, else this
    process's fallback journal), and only when that is empty the persisted one
    (`FLMCP_JOURNAL_PATH`, else durable state `default_state_journal_path()`, else
    `default_journal_path()`)."""
    from .. import action_journal

    entries: list[dict[str, Any]] = []
    try:
        active = journal if journal is not None else action_journal.get_journal()
        entries = list(active.history(limit=limit).get("entries") or [])
    except Exception:  # noqa: BLE001 - a missing journal just means nothing to learn
        log.debug("process journal unavailable", exc_info=True)
    if entries:
        return entries
    try:
        env_path = os.environ.get(action_journal.JOURNAL_PATH_ENV, "").strip()
        candidates: list[Path] = []
        if env_path:
            candidates.append(Path(os.path.expandvars(env_path)).expanduser())
        else:
            state_path_fn = getattr(action_journal, "default_state_journal_path", None)
            state_path = Path(state_path_fn()) if callable(state_path_fn) else None
            default_path = Path(action_journal.default_journal_path())
            if state_store.env_requests_persistence():
                if state_path is not None:
                    candidates.append(state_path)
                candidates.append(default_path)
            else:
                candidates.append(default_path)
                if state_path is not None and state_path.is_file():
                    candidates.append(state_path)
        seen: set[Path] = set()
        for path in candidates:
            if path in seen or not path.is_file():
                continue
            seen.add(path)
            persisted = action_journal.ActionJournal(persist_path=path)
            entries = list(persisted.history(limit=limit).get("entries") or [])
            if entries:
                break
    except Exception:  # noqa: BLE001
        log.debug("persisted journal unavailable", exc_info=True)
    return entries


def _plan_background_render(
    project: Any,
    destination: Any,
    *,
    format: str,
    formats: list[str] | None,
    mode: str,
    split_mixer_tracks: bool,
    timeout_sec: float,
    wait_for_fl_close_sec: float,
    export_zip: bool,
) -> dict[str, Any]:
    """Check a background render's arguments the way `fl_render.render` will.

    Returns `{"formats": [...], "conflict_paths": [...]}` (every output file, the
    zip when asked, and the project) or the structured error `render` would give.
    Raises `ValueError` for arguments `render` would raise on.
    """
    import math
    from pathlib import Path

    from .. import fl_render

    if mode != "song" or split_mixer_tracks:
        return {"ok": False, "error": "The FL CLI has no documented pattern or split-track switch.",
                "hint": "Use FL's export dialog for pattern-only audio or separate mixer stems."}
    try:
        timeout = float(timeout_sec)
        wait = float(wait_for_fl_close_sec)
    except (TypeError, ValueError):
        raise ValueError("timeout_sec and wait_for_fl_close_sec must be numbers") from None
    if (formats is None and format not in fl_render.RENDER_FORMATS) or not math.isfinite(timeout) or timeout <= 0:
        raise ValueError("Choose wav, mp3, flac or ogg and a positive finite timeout_sec")
    if not math.isfinite(wait) or wait < 0:
        raise ValueError("wait_for_fl_close_sec must be a finite number >= 0")
    fmts = fl_render._normalize_formats(format, formats)
    if len(fmts) > 1 or export_zip:
        base = fl_render._output_base(project, destination, fmts)
        outputs = [base.with_name(base.name + "." + f) for f in fmts]
        if export_zip:
            outputs.append(base.with_name(base.name + ".zip"))
    else:
        target = Path(destination).expanduser().resolve() if destination else project.with_suffix("." + fmts[0])
        if target.suffix.lower() != "." + fmts[0]:
            raise ValueError("output_path extension must match format")
        outputs = [target]
    return {"formats": fmts, "conflict_paths": [*(str(p) for p in outputs), str(project)]}


def _live_snapshot_for_memory() -> dict[str, Any] | None:
    """A live `project.snapshot`, or None when FL isn't running or its bridge can't answer."""
    try:
        if _fl_closed():
            return None
        snapshot = get_client().call("project.snapshot")
    except Exception as exc:  # noqa: BLE001 - offline memory reads must never fail
        log.debug("no live snapshot for project memory: %s", exc)
        return None
    if not isinstance(snapshot, dict) or snapshot.get("ok") is False:
        return None
    return snapshot


def _same_file(a: Any, b: Any) -> bool:
    from pathlib import Path

    try:
        return Path(a).expanduser().resolve() == Path(b).expanduser().resolve()
    except (OSError, ValueError):
        return False


def _auto_populate_memory(memory: dict[str, Any], flp_path: str | None) -> tuple[bool, str | None]:
    """Fill empty role tables from the live project, in place. `(changed, why_not)`; never raises.

    For a saved `flp_path` the live project must be that file (window title / recent files),
    so roles of another open project never leak into this memory.
    """
    from .. import project_memory

    try:
        if _fl_closed():
            return False, None
        if flp_path:
            live_path, _error = _resolve_project_path(None)
            if not live_path or not _same_file(live_path, flp_path):
                return False, "FL has a different project open; roles were not inferred."
    except Exception as exc:  # noqa: BLE001 - offline reads must never fail
        log.debug("auto-populate skipped: %s", exc)
        return False, None
    snapshot = _live_snapshot_for_memory()
    if snapshot is None:
        return False, "The FL bridge did not answer; roles were not inferred."
    try:
        _memory, changed = project_memory.auto_populate_memory(memory, snapshot=snapshot)
    except Exception as exc:  # noqa: BLE001
        log.debug("auto_populate_memory failed", exc_info=True)
        return False, f"Role inference failed: {type(exc).__name__}"
    return bool(changed), None


def _add_automation_clip(
    source_path: str,
    output_path: str,
    *,
    name: str,
    points: list[dict[str, Any]],
    start_bar: float,
    track: int,
    beats_per_bar: float,
    overwrite: bool,
    dry_run: bool,
    target: dict[str, Any] | None = None,
    formula: str | None = None,
) -> dict[str, Any]:
    """Copy-on-write: append an Automation Clip channel plus its Playlist clip to a saved `.flp`.

    With `target`, the clip is also linked to that parameter (`ev 227` record, plus an
    `ev 230` formula when `formula` is given) through `flp_automation.inject_automation_links`.
    """
    import re
    import struct
    import tempfile
    from pathlib import Path

    from .. import flp_automation, flp_parser, flp_writer

    src = Path(source_path).expanduser().resolve()
    if src.suffix.lower() != ".flp" or not src.is_file():
        raise ValueError(f"Source .flp file not found: {src}")
    dst = Path(output_path).expanduser().resolve()
    if dst.suffix.lower() != ".flp":
        raise ValueError("output_path must end with .flp")
    if dst == src:
        raise ValueError("output_path must differ from source_path (copy-on-write safety)")
    if not dry_run and dst.exists() and not overwrite:
        raise FileExistsError(f"Output file already exists: {dst}. Pass overwrite=True or pick a new output_path.")
    if isinstance(track, bool) or int(track) < 1:
        raise ValueError("track must be a 1-based Playlist track number (>= 1)")
    if not points:
        raise ValueError("points must contain at least one {bar|position_beats, value} entry")
    if target is not None and not isinstance(target, dict):
        raise ValueError("target must be an object such as {\"kind\": \"mixer_volume\", \"track\": 1}")
    if formula is not None and not target:
        raise ValueError("formula needs a target: it is stored with the clip's parameter link")

    size = src.stat().st_size
    if size > flp_parser._MAX_BYTES:
        raise ValueError(
            f"{src.name} is {size} bytes, over the {flp_parser._MAX_BYTES}-byte limit for saved projects"
        )
    data = src.read_bytes()
    before = flp_parser._inspect(data)
    ppq = int(before["ppq"])
    version = tuple(int(v) for v in re.findall(r"\d+", before.get("fl_version") or "")[:3])
    unicode = version >= (11, 5)
    index = max((int(c["index"]) for c in before["channels"]), default=-1) + 1
    block = flp_automation.build_automation_channel_events(
        index, name, points, beats_per_bar=beats_per_bar, unicode=unicode,
    )
    length_ticks = max(flp_automation.automation_length_ticks(points, ppq=ppq, beats_per_bar=beats_per_bar), ppq)

    events = list(flp_parser._iter_raw_events(memoryview(data)[22:]))
    insert_at = next((i for i, (k, _, _) in enumerate(events) if k in (99, 236, 204)), len(events))
    body = bytearray()
    for i, (_key, _payload, raw) in enumerate(events):
        if i == insert_at:
            body += block
        body += bytes(raw)
    if insert_at == len(events):
        body += block
    size, fmt, old_count, hdr_ppq = struct.unpack_from("<IHHH", data, 4)
    staged = (b"FLhd" + struct.pack("<IHHH", size, fmt, max(old_count, index + 1), hdr_ppq)
              + b"FLdt" + struct.pack("<I", len(body)) + bytes(body))

    placement = {"channel": index, "track": int(track), "start_bar": float(start_bar), "length_ticks": length_ticks}
    with tempfile.TemporaryDirectory(prefix="flmcp-automation-") as td:
        stage = Path(td) / "stage.flp"
        arranged = Path(td) / "arranged.flp"
        stage.write_bytes(staged)
        arranged_res = flp_writer.arrange_flp(
            stage, arranged, placements=[placement], beats_per_bar=beats_per_bar, overwrite=True, dry_run=False,
        )
        if not arranged_res.get("ok"):
            raise ValueError(arranged_res.get("error") or "Playlist clip placement failed")
        final = arranged.read_bytes()

    link_spec: dict[str, Any] | None = None
    if target:
        link_spec = {"channel_index": index, "target": dict(target)}
        if formula is not None:
            link_spec["formula"] = str(formula)
        final = flp_automation.inject_automation_links(
            final, [link_spec], target_version=version if len(version) >= 2 else None,
        )

    after = flp_parser._inspect(final)
    new_warnings = [w for w in after.get("warnings") or [] if w not in (before.get("warnings") or [])]
    built_env = [p for k, p in flp_parser._events(memoryview(block)) if k == 234]
    envelopes = [e for e in flp_automation.iter_automation_envelopes(final) if e["channel"] == index]
    clips = [c for a in after.get("arrangements") or [] for c in a.get("clips") or []
             if c.get("kind") == "channel" and c.get("channel") == index]
    checks = {
        "parses": bool(after.get("ok", True)) and not new_warnings,
        "channel_added": any(int(c["index"]) == index for c in after["channels"]),
        "envelope_round_trip": len(envelopes) == 1 and bytes(built_env[0]) == envelopes[0]["raw"],
        "clip_placed": any(int(c.get("length_ticks") or 0) == length_ticks for c in clips),
        "untouched_channels": len(after["channels"]) == len(before["channels"]) + 1,
    }
    if link_spec is not None:
        links = [
            link for link in flp_automation.decode_automation_links(final)
            if link.get("channel_index") == index
        ]
        checks["link_round_trip"] = len(links) == 1 and (
            links[0].get("formula") == flp_automation._normalize_formula(formula)
        )
    verified = all(checks.values())
    result: dict[str, Any] = {
        "ok": verified,
        "dry_run": dry_run,
        "source_path": str(src),
        "output_path": str(dst),
        "channel_index": index,
        "name": name,
        "track": int(track),
        "start_bar": float(start_bar),
        "length_ticks": length_ticks,
        "ppq": ppq,
        "point_count": len(points),
        "verification": checks,
        "new_warnings": new_warnings,
        "bytes": len(final),
        "linked": link_spec is not None,
    }
    if link_spec is not None:
        result["target"] = dict(target or {})
        if formula is not None:
            result["formula"] = str(formula)
    if not verified:
        result["error"] = "Round-trip verification failed; nothing was written."
        return result
    if not dry_run:
        dst.parent.mkdir(parents=True, exist_ok=True)
        # A unique temp file per write: concurrent calls never share (or clobber) one.
        flp_writer._atomic_write(dst, final)
        result["written"] = True
    return result


def register(tools: ToolRegistrar, journal: Any = None) -> None:
    """Register the project tools. `journal` is the server's live Action Journal
    (what `project_style_dna(action='learn_journal')` learns from)."""
    active_journal = journal

    @tools.read("Inspect Saved FL Studio Project")
    def project_inspect_flp(
        path: Annotated[
            str,
            Field(description="Absolute or relative filesystem path to an existing saved `.flp` project file."),
        ],
    ) -> dict[str, Any]:
        """Parse a saved `.flp` project file offline without requiring FL Studio to be open.

        Returns PPQ, tempo, channels and sample paths, patterns, mixer track names,
        arrangements, numbered Playlist tracks, clip placements, and marker tick positions—
        filling gaps that FL's live scripting API cannot expose (such as Playlist clips and
        marker coordinates). Use `project_snapshot` instead for live unsaved FL Studio state.
        Raises a tool error if `path` does not exist or is not a valid FLP file.
        """
        from ..flp_parser import inspect_flp

        path_guard.guard_path(path, mode="read", purpose="project", allow_missing=True)
        return inspect_flp(path)

    @tools.read("Audit Saved FLP Project Assets")
    def project_audit_flp(
        path: Annotated[
            str,
            Field(description="Absolute or relative path to a saved `.flp` project file to audit offline."),
        ],
        search_dirs: Annotated[
            list[str] | None,
            Field(description="Optional list of extra sample/plugin library directories to check when resolving stored paths by filename."),
        ] = None,
    ) -> dict[str, Any]:
        """Audit a saved `.flp` project offline for missing sample WAVs, missing wrapped VST paths, unrouted channels, and unused patterns.

        Expands FL Studio path macros (`%FLStudioFactoryData%`, `%FLStudioUserData%`, `%Data%`)
        and searches the project folder plus optional `search_dirs`. Useful before sharing,
        archiving, or running `project_render`. Runs locally without FL Studio open.
        """
        from ..flp_writer import audit_flp

        path_guard.guard_path(path, mode="read", purpose="project", allow_missing=True)
        _guard_path_list(search_dirs, mode="read", purpose="search directory")
        return audit_flp(path, search_dirs=search_dirs)

    @tools.read("Diff Two Saved FLP Projects")
    def project_diff_flp(
        path_a: Annotated[
            str,
            Field(description="Baseline saved `.flp` project file path (`before`)."),
        ],
        path_b: Annotated[
            str,
            Field(description="Comparison saved `.flp` project file path (`after`)."),
        ],
    ) -> dict[str, Any]:
        """Compare metadata, tempo, channels, sample/plugin paths, mixer track names, patterns, and Playlist arrangements between two saved `.flp` files.

        Use to review structural differences between project revisions or to verify changes
        produced by `project_flp_arrange`. Runs offline without opening FL Studio.
        """
        from ..flp_writer import diff_flp

        path_guard.guard_path(path_a, mode="read", purpose="project", allow_missing=True)
        path_guard.guard_path(path_b, mode="read", purpose="project", allow_missing=True)
        return diff_flp(path_a, path_b)

    @tools.write("Arrange Playlist in Saved FLP", destructive=True)
    def project_flp_arrange(
        source_path: Annotated[
            str,
            Field(description="Path to an existing saved `.flp` project file (read-only input; never overwritten in place)."),
        ],
        output_path: Annotated[
            str | None,
            Field(description="Destination `.flp` path for the patched copy (must differ from `source_path`). Omit to write `<stem>_arranged.flp` beside the source."),
        ] = None,
        placements: Annotated[
            list[dict[str, Any]] | None,
            Field(description="List of pattern clip objects: `pattern` (1-based int), `track` (1-based Playlist lane, default 1), `start_bar` (1-based float) or `position_ticks`, `length_bars` or `length_ticks`, plus optional `repeat` (1–512) and `step_bars`/`step_ticks`."),
        ] = None,
        markers: Annotated[
            list[dict[str, Any]] | None,
            Field(description="Optional list of timeline markers: `name` (str), `bar` (1-based float) or `position_ticks`, plus optional time-signature `numerator` (1–32) and `denominator` (power of 2)."),
        ] = None,
        track_names: Annotated[
            dict[str, str] | None,
            Field(description="Optional mapping of 1-based Playlist track index string (e.g. `'1'`) to replacement track label."),
        ] = None,
        arrangement_index: Annotated[
            int,
            Field(description="0-based arrangement index to patch inside the `.flp` (default 0, the primary arrangement)."),
        ] = 0,
        beats_per_bar: Annotated[
            float,
            Field(description="Quarter-note beats per bar used when converting `start_bar`/`length_bars`/`bar` into project ticks (default 4.0 for 4/4)."),
        ] = 4.0,
        replace_clips: Annotated[
            bool,
            Field(description="If True, replace existing clips in the target arrangement with `placements`; False (default) appends to existing clips."),
        ] = False,
        overwrite: Annotated[
            bool,
            Field(description="If True, allow replacing an existing `output_path` file (still refuses overwriting `source_path`). Default False."),
        ] = False,
        dry_run: Annotated[
            bool,
            Field(description="If True (default), validate and round-trip verify the patched `.flp` in memory without writing to disk; set False to publish atomically."),
        ] = True,
    ) -> dict[str, Any]:
        """Place pattern clips, timeline markers, and Playlist track names offline in a copy of a saved `.flp` project (copy-on-write).

        Workaround for FL Studio's live scripting API inability to place Playlist clips.
        Preserves every untouched FL event (including plugin wrapper states and FL 26 extended
        events) byte-for-byte, clones existing pattern clip metadata when available, and
        re-parses the rebuilt binary before saving atomically. Always preview with `dry_run=True`
        first, then open the generated `.flp` in FL Studio.
        """
        from ..flp_writer import arrange_flp

        path_guard.guard_path(source_path, mode="read", purpose="source project", allow_missing=True)
        output_path = _guard_optional_path(output_path, mode="write", purpose="output project")
        return arrange_flp(
            source_path,
            output_path,
            placements=placements,
            markers=markers,
            track_names=track_names,
            arrangement_index=arrangement_index,
            beats_per_bar=beats_per_bar,
            replace_clips=replace_clips,
            overwrite=overwrite,
            dry_run=dry_run,
        )

    @tools.write("Compile or Enrich FLP Project Offline", destructive=True)
    def project_flp_build(
        output_path: Annotated[
            str,
            Field(description="Destination `.flp` file path to write (must end with `.flp` and differ from `source_path` if supplied)."),
        ],
        source_path: Annotated[
            str | None,
            Field(description="Optional existing `.flp` project to enrich copy-on-write (preserving untouched chunks verbatim). Omit to compile a brand-new standalone FL Studio 26 `.flp` from scratch."),
        ] = None,
        tempo: Annotated[
            float | None,
            Field(description="Project tempo in BPM (10–999; default 128.0 when compiling from scratch, or preserve source tempo when enriching)."),
        ] = None,
        title: Annotated[
            str | None,
            Field(description="Optional project title metadata written into the `.flp`."),
        ] = None,
        author: Annotated[
            str | None,
            Field(description="Optional project author metadata written into the `.flp`."),
        ] = None,
        genre: Annotated[
            str | None,
            Field(description="Optional project genre metadata written into the `.flp`."),
        ] = None,
        channels: Annotated[
            list[dict[str, Any]] | None,
            Field(description="List of Channel Rack channel specs to add: `name`, `kind` ('sampler'|'generator'|'audio_clip'|'automation_clip'), optional `sample_path` (local WAV path), `plugin` (e.g. '3x Osc', 'FLEX', 'Sytrus', 'FPC'), Patch Mine `patch_path` / `patch_graft` (real `.fst`/`.flp` binary state), `points` (for `automation_clip`), `mixer_track` (0..500), and `color` ('#RRGGBB' or named color)."),
        ] = None,
        patterns: Annotated[
            list[dict[str, Any]] | None,
            Field(description="List of pattern specs with real binary notes: `index` (1-based), optional `name`, and `notes` list (`channel` 0-based, `midi` 0..127, `start_bar`/`position_ticks`, `length_bars`/`length_ticks`, optional `velocity`, `pan`, `color`, `slide`, `porta`, `muted`)."),
        ] = None,
        sections: Annotated[
            list[dict[str, Any]] | None,
            Field(description="Optional high-level song arrangement sections (e.g. `[{'name': 'Intro', 'bars': 8, 'patterns': [1, 2]}, {'name': 'Drop', 'bars': 16, 'patterns': [1, 2, 3]}]`) automatically expanded into stacked Playlist clips and timeline markers."),
        ] = None,
        placements: Annotated[
            list[dict[str, Any]] | None,
            Field(description="Optional explicit Playlist pattern clip placements (`pattern`, `track`, `start_bar`/`position_ticks`, `length_bars`/`length_ticks`, optional `repeat`, `step_bars`)."),
        ] = None,
        markers: Annotated[
            list[dict[str, Any]] | None,
            Field(description="Optional explicit Playlist timeline markers (`name`, `bar`/`position_ticks`, optional `numerator`/`denominator`)."),
        ] = None,
        track_names: Annotated[
            dict[str, str] | None,
            Field(description="Optional mapping of 1-based Playlist lane index strings (e.g. `'1'`) to labels."),
        ] = None,
        mixer_tracks: Annotated[
            dict[str, str] | None,
            Field(description="Optional mapping of 0-based Mixer track index strings (e.g. `'1': 'Kick'`, `'2': '808'`) to track names (used when compiling a new `.flp`)."),
        ] = None,
        mixer_chains: Annotated[
            dict[str, Any] | None,
            Field(description="Optional mapping of 0-based Mixer track index strings (e.g. `'0'` for Master, `'1'` for Insert 1) to a mixer preset `.fst`/`.flp` path, a Patch Mine `extract_mixer_chain_graft` dict, or `{patch_path, source_mixer_track?, allow_newer?}` to graft full FX chains and `ev 225` plugin states."),
        ] = None,
        beats_per_bar: Annotated[
            float | None,
            Field(description="Quarter-note beats per bar used to convert bar coordinates into ticks. Omit for 4.0 (4/4), or for the bar length of `time_sig_num`/`time_sig_den` when given (7/8 → 3.5)."),
        ] = None,
        replace_clips: Annotated[
            bool,
            Field(description="When enriching `source_path`, set True to replace existing Playlist clips instead of appending (default False)."),
        ] = False,
        overwrite: Annotated[
            bool,
            Field(description="If True, allow replacing an existing `output_path` (still refuses overwriting `source_path`). Default False."),
        ] = False,
        dry_run: Annotated[
            bool,
            Field(description="If True (default), compile and round-trip verify the `.flp` in memory without writing to disk; set False to write atomically."),
        ] = True,
        mixer_routes: Annotated[
            list[dict[str, Any]] | None,
            Field(description="Optional Mixer routing edits: `[{src, dst, enabled?=True, level?, sidechain?=False}]` with 0-based Mixer track numbers (src 1..500, dst 0 = Master). `level` is a linear send level (0.8 = unity); `sidechain=True` routes at level 0 (sidechain-only); `enabled=False` removes the route. Master can't route out and feedback loops are refused."),
        ] = None,
        time_sig_num: Annotated[
            int | None,
            Field(description="Optional project time-signature numerator (1–16). Overrides the meter derived from `beats_per_bar`; bars are then counted in this meter."),
        ] = None,
        time_sig_den: Annotated[
            int | None,
            Field(description="Optional project time-signature denominator (2, 4, 8 or 16). E.g. 7/8 → `time_sig_num=7, time_sig_den=8`."),
        ] = None,
        replace_patterns: Annotated[
            list[dict[str, Any]] | None,
            Field(description="When enriching `source_path`: rewrite existing patterns in place, `[{index (1-based), notes?, name?}]`. `notes` uses the same fields as `patterns[].notes` and replaces every note (an empty list clears the pattern)."),
        ] = None,
        auto_graft_factory: Annotated[
            bool,
            Field(description="If True (default), bare `kind='generator'` channels with a `plugin` name automatically graft an installed FL Studio factory `.fst` preset state when available so the compiled `.flp` plays audibly out of the box."),
        ] = True,
    ) -> dict[str, Any]:
        """Compile a complete FL Studio `.flp` project from scratch or enrich an existing `.flp` copy-on-write with channels, local WAV samples, binary pattern notes, mixer routing, and multi-section Playlist arrangements.

        Breaks past FL Studio's two biggest live scripting API limits (no live instrument/sample
        loading and no live Playlist clip placement). Encodes exact 24-byte `FL_PatternNotes`
        (event 224) records, Sampler/Generator channels, and tiled song `sections` into a
        round-trip verified `.flp` binary. Use `project_flp_arrange` when only patching clips/
        markers in an existing file. Always preview with `dry_run=True` first, then open the
        generated `.flp` in FL Studio or render offline via `project_render`.

        Also sets odd meters (`time_sig_num`/`time_sig_den`, e.g. 7/8), writes Mixer routing
        and sidechain sends (`mixer_routes`) and rewrites existing patterns in place
        (`replace_patterns`).
        """
        from ..flp_builder import build_flp

        path_guard.guard_path(output_path, mode="write", purpose="output project", allow_missing=True)
        source_path = _guard_optional_path(source_path, mode="read", purpose="source project")
        _guard_channel_specs(channels)
        _guard_mixer_chains(mixer_chains)
        return build_flp(
            output_path,
            source_path=source_path,
            tempo=tempo,
            title=title,
            author=author,
            genre=genre,
            channels=channels,
            patterns=patterns,
            sections=sections,
            placements=placements,
            markers=markers,
            track_names=track_names,
            mixer_tracks=mixer_tracks,
            mixer_chains=mixer_chains,
            beats_per_bar=beats_per_bar,
            replace_clips=replace_clips,
            overwrite=overwrite,
            dry_run=dry_run,
            mixer_routes=mixer_routes,
            time_sig_num=time_sig_num,
            time_sig_den=time_sig_den,
            replace_patterns=replace_patterns,
            auto_graft_factory=auto_graft_factory,
        )

    @tools.read("Read Project Snapshot")
    def project_snapshot() -> dict[str, Any]:
        """Read project metadata, transport state, patterns, channel routing, and active mixer tracks in one call.

        Best first read-only call after `fl_ping` to orient on a live project without
        issuing four separate calls; use `project_metadata` for a lighter summary or
        `project_inspect_flp` to inspect Playlist clips and markers in a saved `.flp` offline.
        """
        return get_client().call("project.snapshot")

    @tools.read("Read Project Overview")
    def project_metadata() -> dict[str, Any]:
        """Read project title/author/genre (FL 2026+), tempo, PPQ, counts, selection, and transport state.

        Lighter alternative to `project_snapshot` when you only need top-level project
        counters, tempo, and time signature without listing every channel, pattern, and
        mixer track. Read-only.
        """
        return get_client().call("project.metadata")

    @tools.write("Create New Project", destructive=True)
    def project_new(
        template: Annotated[
            Optional[str],
            Field(description="Optional template name (FL's live scripting API requires using File > New in the UI)."),
        ] = None,
    ) -> dict[str, Any]:
        """Request creating a new FL Studio project (unsupported by FL's public live scripting API).

        Hidden from default toolsets (`unsupported` preset only); returns a limitation note
        instructing the user to use File > New in FL Studio.
        """
        return get_client().call("project.new", template=template)

    @tools.write("Open Project File", destructive=True)
    def project_open(
        path: Annotated[
            str,
            Field(description="Path to an `.flp` file (FL's live scripting API requires using File > Open in the UI)."),
        ],
    ) -> dict[str, Any]:
        """Request opening an existing `.flp` file (unsupported by FL's public live scripting API).

        Hidden from default toolsets (`unsupported` preset only); returns a limitation note
        instructing the user to open the project via File > Open in FL Studio.
        """
        path_guard.guard_path(path, mode="read", purpose="project", allow_missing=True)
        return get_client().call("project.open", path=path)

    @tools.write("Save Current Project", destructive=True, idempotent=True)
    def project_save() -> dict[str, Any]:
        """Trigger FL Studio's Save command for the currently open project file.

        Overwrites the current `.flp` on disk (if the project is untitled, FL Studio opens
        a Save As dialog that pauses the bridge until the user responds). Use
        `project_save_as` to prompt for a new filename, or `mix_checkpoint_save` for a
        reversible in-session mixer snapshot.
        """
        return get_client().call("project.save")

    @tools.write("Save Project As", destructive=True)
    def project_save_as(
        path: Annotated[
            str,
            Field(description="Suggested destination `.flp` path; FL Studio displays its Save As dialog for the user to confirm."),
        ],
    ) -> dict[str, Any]:
        """Open FL Studio's Save As dialog so the user can save the project to a new `.flp` path.

        Use `project_save` to save in place without prompting. Because FL Studio's modal
        Save As dialog blocks bridge callbacks until dismissed, tell the user to confirm
        the filename in FL Studio before sending further tool calls.
        """
        path_guard.guard_path(path, mode="write", purpose="project", allow_missing=True)
        return get_client().call("project.saveAs", path=path)

    @tools.write("Undo Project Edit", destructive=True)
    def project_undo() -> dict[str, Any]:
        """Step backward one entry on FL Studio's project undo stack.

        Use to revert a recent tempo, volume, piano-roll, or pattern edit; use
        `project_redo` to re-apply an undone step, `project_undo_history` to inspect stack
        depth, or `mix_checkpoint_restore` to roll back a multi-step mixing session cleanly.
        """
        return get_client().call("project.undo")

    @tools.write("Redo Project Edit", destructive=True)
    def project_redo() -> dict[str, Any]:
        """Step forward one entry on FL Studio's project undo stack to re-apply an undone edit.

        Pair with `project_undo` and `project_undo_history`. Has no effect when already at
        the top of the undo history.
        """
        return get_client().call("project.redo")

    @tools.read("Read Project Undo History")
    def project_undo_history() -> dict[str, Any]:
        """Read FL Studio's undo stack count, current position, and latest undo entry description.

        Use before calling `project_undo` or `project_redo` to verify what edit will be
        reverted, or after `project_save_undo` to confirm a checkpoint was recorded. Read-only.
        """
        return get_client().call("project.undoHistory")

    @tools.write("Create Undo Checkpoint")
    def project_save_undo(
        name: Annotated[
            str,
            Field(description="Descriptive label for the undo history entry shown in FL Studio (e.g. 'Before drum edits')."),
        ],
        flags: Annotated[
            int,
            Field(description="Optional FL Studio undo bitmask flags passed to `general.saveUndo` (0 = default general checkpoint)."),
        ] = 0,
    ) -> dict[str, Any]:
        """Push a named checkpoint onto FL Studio's native undo stack before a multi-step edit.

        Use before bulk channel, pattern, or automation changes so the user can undo back
        to a labeled state via `project_undo`; for mixer-specific snapshots with diffing
        and verified readback rollback, prefer `mix_checkpoint_save`.
        """
        return get_client().call("project.saveUndo", name=name, flags=flags)

    @tools.write("Render Project Audio", destructive=True)
    def project_render(
        flp_path: Annotated[
            str | None,
            Field(description="Path to the saved `.flp` project to render via FL Studio's CLI (required unless passed via legacy `path` ending in `.flp`)."),
        ] = None,
        format: Annotated[
            Literal["wav", "mp3", "flac", "ogg"],
            Field(description="Output audio file format: 'wav' (default, lossless PCM—best for `audio_loudness_report`), 'mp3', 'flac', or 'ogg'."),
        ] = "wav",
        mode: Annotated[
            Literal["song", "pattern"],
            Field(description="Render scope: 'song' (default, uses FL's saved project export context). Note: FL's CLI cannot force pattern-only mode—use FL's Export dialog for pattern-only bounces."),
        ] = "song",
        output_path: Annotated[
            str | None,
            Field(description="Optional destination audio file path; omit to write a sibling file next to `flp_path` using the chosen `format` extension."),
        ] = None,
        split_mixer_tracks: Annotated[
            bool,
            Field(description="Request separate mixer stems (unsupported by FL Studio's CLI; returns a structured error directing to FL's Export dialog if True)."),
        ] = False,
        timeout_sec: Annotated[
            float,
            Field(description="Maximum wait time in seconds for FL Studio's headless CLI render process before aborting (default 180.0)."),
        ] = 180.0,
        path: Annotated[
            str | None,
            Field(description="Legacy alias for `output_path` (or for `flp_path` if `flp_path` is omitted and `path` ends with `.flp`). Prefer explicit `flp_path` and `output_path`."),
        ] = None,
        formats: Annotated[
            list[Literal["wav", "mp3", "flac", "ogg"]] | None,
            Field(description="Render several formats in one FL run (e.g. `['wav', 'mp3']`); overrides `format`. `output_path` is then a base path, a file with one of those extensions or a folder, and each output is `<base>.<fmt>`."),
        ] = None,
        export_zip: Annotated[
            bool,
            Field(description="Also export the project with its media as `<base>.zip` (FL's `/Z` export). Default False."),
        ] = False,
        analyze_loudness: Annotated[
            bool,
            Field(description="Attach an integrated-LUFS / true-peak report of the rendered file (needs the `[audio]` extra). Default False."),
        ] = False,
        wait_for_fl_close_sec: Annotated[
            float,
            Field(description="Seconds (>= 0) to wait for an open interactive FL Studio to close before rendering; 0 (default) fails at once when FL is running. Combine with `background=True` to queue a render until the user closes FL."),
        ] = 0.0,
        background: Annotated[
            bool,
            Field(description="Run as a background job and return a `job_id` at once; poll with `fl_job_status`/`fl_job_result`, cancel with `fl_job_cancel` (stops FL's render process). Default False (wait for the render)."),
        ] = False,
        ctx: Context | None = None,
    ) -> dict[str, Any]:
        """Render a saved `.flp` project to WAV, MP3, FLAC, or OGG using FL Studio's CLI while interactive FL is closed.

        Use to bounce audio offline for `audio_loudness_report` or `audio_compare_reference`.
        Interactive FL Studio must be closed first (otherwise FL exits silently without
        writing audio—this tool detects a running FL process and reports it clearly), unless
        `wait_for_fl_close_sec` queues the render until it closes. Forced pattern-only bounces
        and split mixer stems require FL Studio's GUI Export dialog. `formats` and
        `export_zip` produce several files in one run; nothing at the destination changes
        unless every requested file was produced. `background=True` returns
        `{ok, background, job_id, status}` immediately and reports progress on the job.
        """
        from ..fl_render import render
        if path and flp_path is None and path.lower().endswith(".flp"):
            flp_path, path = path, None
        if path and output_path and path != output_path:
            raise ValueError("Specify only one output path")
        destination = output_path if output_path is not None and output_path != "" else path
        flp_path = _guard_optional_path(flp_path, mode="read", purpose="project")
        destination = _guard_optional_path(destination, mode="write", purpose="render output")
        options: dict[str, Any] = {
            "formats": list(formats) if formats else None,
            "export_zip": bool(export_zip),
            "analyze_loudness": bool(analyze_loudness),
            "wait_for_fl_close_sec": float(wait_for_fl_close_sec),
        }
        if not background:
            from .. import mcp_ux

            # The forwarder lives only as long as this call: progress after the
            # response means nothing to the client.
            forwarder = mcp_ux.make_progress_forwarder(ctx)
            if not _CLI_RENDER_LOCK.acquire(blocking=False):
                if forwarder is not None:
                    forwarder.close()
                return {
                    "ok": False,
                    "error": "Another FL Studio CLI render is running",
                    "hint": "FL renders one project at a time. Wait for it (fl_job_list / fl_job_result) "
                            "or cancel it with fl_job_cancel, then retry.",
                }
            try:
                return render(
                    flp_path, destination, format, mode, split_mixer_tracks, timeout_sec,
                    progress_cb=forwarder, **options,
                )
            finally:
                _CLI_RENDER_LOCK.release()
                if forwarder is not None:
                    forwarder.close()

        from pathlib import Path

        from .. import job_manager

        project = Path(flp_path).expanduser().resolve() if flp_path else None
        if project is None or project.suffix.lower() != ".flp" or not project.is_file():
            return {"ok": False, "error": "Saved .flp project not found", "hint": "Save the project and pass its flp_path."}
        # Validate everything a render would reject before queueing, so a bad call
        # fails now instead of as a job, and the job locks every file it writes.
        planned = _plan_background_render(
            project, destination, format=format, formats=options["formats"], mode=mode,
            split_mixer_tracks=split_mixer_tracks, timeout_sec=timeout_sec,
            wait_for_fl_close_sec=options["wait_for_fl_close_sec"], export_zip=options["export_zip"],
        )
        if planned.get("ok") is False:
            return planned

        def work(job_ctx: Any) -> dict[str, Any]:
            cancel_event = threading.Event()
            unregister = job_ctx.register_cancel_hook(cancel_event.set)
            try:
                waiting_reported = False
                while not _CLI_RENDER_LOCK.acquire(timeout=_RENDER_LOCK_POLL_SEC):
                    job_ctx.check_cancelled()  # a queued render gives up its place at once
                    if not waiting_reported:
                        job_ctx.report_progress(0.0, "waiting for another FL render to finish")
                        waiting_reported = True
                try:
                    job_ctx.check_cancelled()
                    return render(
                        str(project), destination, format, mode, split_mixer_tracks, timeout_sec,
                        cancel_event=cancel_event, progress_cb=job_ctx.report_progress, **options,
                    )
                finally:
                    _CLI_RENDER_LOCK.release()
            finally:
                unregister()

        kinds = ", ".join(planned["formats"])
        # No progress_callback: the call returns at once, so client progress would
        # outlive it. Progress stays on the job (fl_job_status).
        snapshot = job_manager.get_job_manager().submit(
            "render", work,
            label=f"Render {project.name} ({kinds})",
            conflict_paths=planned["conflict_paths"],
            progress_callback=None,
        )
        return {
            "ok": True,
            "background": True,
            "job_id": snapshot.get("job_id"),
            "status": snapshot.get("status"),
            "flp_path": str(project),
            "hint": "Poll fl_job_status / fl_job_result with this job_id; cancel with fl_job_cancel.",
        }

    @tools.read("Get FL Studio Version")
    def project_version() -> dict[str, Any]:
        """Return the running FL Studio application version string and scripting API version number.

        Use to check FL 2024 vs 2025 vs 2026 compatibility (API 45+ enables pattern length/
        clear/move, float tempo, channel swing, and plugin mute); use `fl_introspect` to
        check individual FL scripting functions or `fl_bridge_info` for bridge diagnostics.
        """
        return get_client().call("project.version")

    @tools.read("Read Last Project Load Status")
    def project_load_status() -> dict[str, Any]:
        """Return the most recent `OnProjectLoad` callback event observed by the live bridge (`start`, `loaded`, `error`, status code, and timestamp).

        Use after calling `project_tx_commit(reopen=True)` or `project_version_rollback(reopen=True)`
        to verify whether FL Studio finished loading the reopened `.flp` (`state == 'loaded'`,
        `ok == True`). Returns `last_project_load: null` before any load has occurred in this FL session.
        """
        return get_client().call("project.loadStatus")

    @tools.read("Check Unsaved Project Changes")
    def project_changed_flag() -> dict[str, Any]:
        """Read FL Studio's `general.getChangedFlag()` status to see whether the open project has unsaved changes.

        Returns `changed` (bool) and raw `flag` (`0` = clean/saved, `1` = unsaved edits, `2` = changed
        but auto-saved). Check before offline `.flp` commits or rollbacks so in-memory edits in FL
        Studio are never silently overwritten. Read-only.
        """
        return get_client().call("project.changedFlag")

    @tools.write("Begin FLP Transaction", destructive=False)
    def project_tx_begin(
        project_path: Annotated[
            Optional[str],
            Field(description="Saved `.flp` to edit offline. None resolves the project open in FL from its window title and recent-files list; an unsaved or ambiguous project returns `error='unsaved_project'` (save with Ctrl+S first)."),
        ] = None,
        label: Annotated[
            str,
            Field(description="Short human label stored with the resulting version (e.g. 'add drop markers')."),
        ] = "",
        beats_per_bar: Annotated[
            float,
            Field(description="Beats per bar used to convert bar positions in queued ops to ticks (default 4.0)."),
        ] = 4.0,
    ) -> dict[str, Any]:
        """Start an offline, versioned edit transaction on a saved `.flp` and return its `tx_id`.

        Queue edits with `project_tx_queue`, check them with `project_tx_preview`, then write them
        with `project_tx_commit`, which archives every version under a hidden `.flmcp` folder so
        `project_version_rollback` can restore it. Does not modify the file yet.
        """
        project_path = _guard_optional_path(project_path, mode="write", purpose="project")
        path, error = _resolve_project_path(project_path)
        if error:
            return error
        if path is not None:
            path_guard.guard_path(path, mode="write", purpose="project", allow_missing=True)
        return _TX_MANAGER.begin(path, label=label, beats_per_bar=beats_per_bar)

    @tools.write("Queue FLP Transaction Op", destructive=False)
    def project_tx_queue(
        tx_id: Annotated[
            str,
            Field(description="Transaction id returned by `project_tx_begin`."),
        ],
        op: Annotated[
            Literal[
                "set_tempo",
                "set_metadata",
                "add_channels",
                "add_patterns",
                "add_placements",
                "replace_clips",
                "add_markers",
                "set_track_names",
                "graft_channel",
                "graft_mixer_chain",
                "add_automation_clip",
                "move_clips",
                "delete_clips",
                "duplicate_section",
                "replace_pattern_notes",
                "transpose_pattern",
                "set_mixer_routing",
            ],
            Field(description=(
                "Edit to queue: set_tempo {tempo BPM 10..999}; set_metadata {title, author, genre}; "
                "add_channels {channels}; add_patterns {patterns, 1-based index}; add_placements / "
                "replace_clips {placements}; add_markers {markers}; set_track_names {track_names}; "
                "graft_channel {patch_path|patch_graft, name?, mixer_track?, color?}; graft_mixer_chain "
                "{mixer_track, patch_path|patch_graft, source_mixer_track?}; add_automation_clip {points, "
                "name?, track?, start_bar?, target? (parameter link, e.g. {kind: 'mixer_volume', track: 1}), "
                "formula?}; move_clips {delta_bars?, target_track?|delta_tracks?, filters}; delete_clips "
                "{filters}; duplicate_section {start_bar, end_bar, dest_bar, repeats?, include_markers?, "
                "track?}; replace_pattern_notes {pattern, notes, name?}; transpose_pattern {pattern, "
                "semitones, channel?}; set_mixer_routing {mixer_track, routes [{to|dst, enabled?, level?, "
                "sidechain?}], replace?} or {routes [{src, dst, ...}]}. Clip filters: arrangement_index?, "
                "pattern?, channel?, track?, start_bar_min?, start_bar_max?, clip_indices?."
            )),
        ],
        payload: Annotated[
            dict[str, Any],
            Field(description="Fields for `op`, using the same shapes as `project_flp_build` / `project_flp_arrange` (e.g. {'tempo': 140} or {'placements': [{'pattern': 1, 'track': 1, 'start_bar': 1, 'length_bars': 4}]})."),
        ],
    ) -> dict[str, Any]:
        """Validate and queue one edit in an open FLP transaction (nothing is written until `project_tx_commit`).

        Unknown fields are rejected with the allowed list. Bars are 1-based for placements and
        Playlist tracks are 1-based; patterns are 1-based; Mixer tracks are 0-based (0 = Master).
        Surgical ops (move/delete/duplicate clips, replace or transpose pattern notes, Mixer
        routing) edit the saved file in place and keep every other event byte-for-byte.
        Returns `{ok, tx_id, op, queued}` with the running op count.
        """
        if not isinstance(payload, dict):
            raise ValueError("payload must be an object of op fields")
        if op == "add_channels":
            _guard_channel_specs(payload.get("channels"))
        elif op in ("graft_channel", "graft_mixer_chain"):
            _guard_optional_path(payload.get("patch_path"), mode="read", purpose=f"{op} patch")
        return _TX_MANAGER.queue(tx_id, op, **payload)

    @tools.read("Preview FLP Transaction")
    def project_tx_preview(
        tx_id: Annotated[
            str,
            Field(description="Transaction id returned by `project_tx_begin`."),
        ],
    ) -> dict[str, Any]:
        """Compile the queued ops of an FLP transaction in a temporary folder and return a structural diff against the current file.

        Read-only: the project file and its version history are untouched. Use it before
        `project_tx_commit` to confirm added channels, patterns, clips, markers and tempo.
        """
        _guard_tx_paths(tx_id, mode="read")
        return _TX_MANAGER.preview(tx_id)

    @tools.write("Commit FLP Transaction", destructive=True)
    def project_tx_commit(
        tx_id: Annotated[
            str,
            Field(description="Transaction id returned by `project_tx_begin`."),
        ],
        allow_inplace_update: Annotated[
            bool,
            Field(description="If True (default), replace the `.flp` in place after archiving the previous version; False archives the new version, writes a versioned sibling copy `<stem> (fLMCP vXXXX).flp`, and leaves the original project file untouched."),
        ] = True,
        reopen: Annotated[
            bool,
            Field(description="If True, ask FL Studio to reload the committed file when that helper is available and wait up to 15 s for FL to confirm the load; otherwise the result tells you to reopen it manually."),
        ] = False,
        ctx: Context | None = None,
    ) -> dict[str, Any]:
        """Write an FLP transaction's queued ops to disk as a new archived version (copy-on-write; previous versions stay restorable).

        Refuses with `error='concurrent_edit'` when a running FL Studio reports unsaved changes
        (or its changed-flag is unknown or its bridge can't answer), so FL's in-memory edits are
        never silently lost. FL keeps the old project in memory until the file is reopened.
        `reloaded` is True only when FL confirmed loading the file, None when a reload was only
        requested (`reload_requested`) and False when none happened; `reload_note` says what to do.
        Clients that support elicitation are asked to confirm first; a declined commit returns
        `error='not_confirmed'` and leaves the transaction open.
        """
        _guard_tx_paths(tx_id, mode="write")
        summary = _tx_summary(tx_id) if ctx is not None else None
        if summary is not None:
            summary["allow_inplace_update"] = bool(allow_inplace_update)
            summary["reopen"] = bool(reopen)
            answer = _confirm(
                ctx,
                message=(f"Commit {summary['op_count']} queued edit(s) to {summary['project_path']}? "
                         "The current file is archived first and can be restored."),
                summary=summary,
            )
            if answer is not None and not answer.get("approved"):
                return _not_confirmed(
                    answer, tx_id=tx_id,
                    hint="The transaction is still open: call project_tx_commit again or project_tx_abort.",
                )
        return _TX_MANAGER.commit(
            tx_id,
            check_changed_fn=_changed_flag_check(),
            reopen_fn=_reopen_fn(reopen),
            allow_inplace_update=allow_inplace_update,
        )

    @tools.write("Abort FLP Transaction", destructive=False)
    def project_tx_abort(
        tx_id: Annotated[
            str,
            Field(description="Open transaction id returned by `project_tx_begin` to discard."),
        ],
    ) -> dict[str, Any]:
        """Discard an uncommitted FLP transaction and release its queued ops without modifying any project or version files.

        Use when `project_tx_preview` looks wrong or when you want to cancel a pending batch cleanly
        instead of committing. Raises a tool error if `tx_id` is unknown or already closed.
        """
        return _TX_MANAGER.abort(tx_id)

    @tools.read("List Project Versions")
    def project_versions(
        project_path: Annotated[
            Optional[str],
            Field(description="Path to the saved `.flp` whose archived version history (hidden `.flmcp` folder next to it) to list. None resolves the project open in FL from its window title and recent-files list; an unsaved or ambiguous project returns `error='unsaved_project'`."),
        ] = None,
    ) -> dict[str, Any]:
        """List archived versions of a `.flp` created by FLP transactions and rollbacks (ids like 'v0002', labels, kinds, timestamps, archive paths) plus the current head.

        Read-only. Use the ids with `project_version_diff` and `project_version_rollback`.
        """
        project_path = _guard_optional_path(project_path, mode="read", purpose="project")
        path, error = _resolve_project_path(project_path)
        if error:
            return error
        if path is not None:
            path_guard.guard_path(path, mode="read", purpose="project", allow_missing=True)
        return _TX_MANAGER.list_versions(path)

    @tools.read("Diff Project Versions")
    def project_version_diff(
        project_path: Annotated[
            Optional[str],
            Field(description="Path to the saved `.flp` whose version history to compare. None resolves the project open in FL from its window title and recent-files list; an unsaved or ambiguous project returns `error='unsaved_project'`."),
        ] = None,
        *,
        version_a: Annotated[
            str,
            Field(description="Baseline version: an id like 'v0002' or '2', 'head' (latest archived) or 'current' (the file on disk)."),
        ],
        version_b: Annotated[
            str,
            Field(description="Comparison version, same forms as `version_a`."),
        ],
    ) -> dict[str, Any]:
        """Structurally diff two archived versions of a `.flp` (tempo, channels, patterns, clips, markers, track names).

        Read-only; archived files are integrity-checked before diffing.
        """
        project_path = _guard_optional_path(project_path, mode="read", purpose="project")
        path, error = _resolve_project_path(project_path)
        if error:
            return error
        if path is not None:
            path_guard.guard_path(path, mode="read", purpose="project", allow_missing=True)
        return _TX_MANAGER.diff_versions(path, version_a, version_b)

    @tools.write("Rollback Project Version", destructive=True)
    def project_version_rollback(
        project_path: Annotated[
            Optional[str],
            Field(description="Path to the saved `.flp` to restore. None resolves the project open in FL from its window title and recent-files list; an unsaved or ambiguous project returns `error='unsaved_project'`."),
        ] = None,
        *,
        version_id: Annotated[
            str,
            Field(description="Version to restore: an id like 'v0002' or '2' from `project_versions`."),
        ],
        reopen: Annotated[
            bool,
            Field(description="If True, ask FL Studio to reload the restored file when that helper is available and wait up to 15 s for FL to confirm the load."),
        ] = False,
        ctx: Context | None = None,
    ) -> dict[str, Any]:
        """Restore an archived `.flp` version over the project file; the current file is archived first, so the rollback itself can be undone.

        Refuses with `error='concurrent_edit'` when a running FL Studio reports unsaved changes or
        can't be asked. Reopen the project in FL afterwards (or pass `reopen=True`; `reloaded` is
        True only once FL confirms the load). Clients that support elicitation are asked to
        confirm first; a declined rollback returns `error='not_confirmed'` and changes nothing.
        """
        project_path = _guard_optional_path(project_path, mode="write", purpose="project")
        path, error = _resolve_project_path(project_path)
        if error:
            return error
        if path is not None:
            path_guard.guard_path(path, mode="write", purpose="project", allow_missing=True)
        if ctx is not None:
            summary: dict[str, Any] = {"project_path": str(path), "version_id": version_id, "reopen": bool(reopen)}
            try:
                history = _TX_MANAGER.list_versions(path)
                summary["current_head"] = history.get("head")
                ref = str(version_id).strip()
                if ref.lower() == "head" and history.get("head"):
                    ref = str(history["head"])  # rollback() accepts "head" too: show what it means
                    summary["resolved_version_id"] = ref
                wanted = ref.lower().lstrip("v").lstrip("0") or "0"
                for item in history.get("versions") or []:
                    vid = str(item.get("id") or item.get("version_id") or "")
                    if vid.lower().lstrip("v").lstrip("0") == wanted:
                        summary["target"] = {k: item.get(k) for k in ("label", "kind", "created") if item.get(k) is not None}
                        break
            except Exception:  # noqa: BLE001 - the summary is informational; rollback() validates
                pass
            answer = _confirm(
                ctx,
                message=f"Restore {version_id} over {path}? The current file is archived first.",
                summary=summary,
            )
            if answer is not None and not answer.get("approved"):
                return _not_confirmed(answer, project_path=str(path), version_id=version_id)
        return _TX_MANAGER.rollback(
            path,
            version_id,
            check_changed_fn=_changed_flag_check(),
            reopen_fn=_reopen_fn(reopen),
        )

    @tools.read("Get Project Memory")
    def project_memory_get(
        flp_path: Annotated[
            Optional[str],
            Field(description="Saved `.flp` path; its memory lives next to it as `<name>.flmcp.json`. Takes precedence over `project_name`."),
        ] = None,
        project_name: Annotated[
            Optional[str],
            Field(description="Project name for unsaved projects; memory lives in the bridge folder under `project_memory/`. None with no `flp_path` uses 'untitled'."),
        ] = None,
        auto_populate: Annotated[
            bool,
            Field(description="If True (default) and the memory has no channel or mixer roles yet, infer them (plus BPM) from the live FL project when FL is running and it is this project. The result is returned, not saved: record it with `project_memory_update`. Offline this does nothing."),
        ] = True,
    ) -> dict[str, Any]:
        """Read the persistent per-project memory: channel and mixer roles, producer preferences (target LUFS, ceiling), musical context (key, BPM) and recent decisions.

        Read-only; returns a fresh default memory when none exists yet. Use
        `project_memory_update` to record roles, preferences and decisions. With
        `auto_populate`, empty role tables are filled from the open FL project
        (`auto_populated: True`); nothing is written to disk.
        """
        from .. import project_memory

        flp_path = _guard_optional_path(flp_path, mode="read", purpose="project memory")
        memory = project_memory.load_memory(flp_path, project_name=project_name)
        path = project_memory.memory_path(flp_path, project_name=project_name)
        result: dict[str, Any] = {"ok": True, "path": str(path), "exists": path.is_file(), "memory": memory}
        if auto_populate and not memory.get(project_memory.READ_ERROR_KEY) and not (
            memory.get("channel_roles") or memory.get("mixer_roles")
        ):
            filled, reason = _auto_populate_memory(memory, flp_path)
            result["auto_populated"] = filled
            if not filled and reason:
                result["auto_populate_note"] = reason
        return result

    @tools.write("Update Project Memory", destructive=False)
    def project_memory_update(
        flp_path: Annotated[
            Optional[str],
            Field(description="Saved `.flp` path whose sidecar memory to update. Takes precedence over `project_name`."),
        ] = None,
        project_name: Annotated[
            Optional[str],
            Field(description="Project name for unsaved projects (memory stored in the bridge folder)."),
        ] = None,
        channel_roles: Annotated[
            Optional[dict[str, Any]],
            Field(description="Map of 0-based channel index (or name) to a role ('kick', 'bass', 'lead'...) or a dict {role, mixer_track, name, notes, locked}; null removes an entry. User entries are locked."),
        ] = None,
        mixer_roles: Annotated[
            Optional[dict[str, Any]],
            Field(description="Map of mixer track (0 = Master) to a role or role dict, same shape as `channel_roles`."),
        ] = None,
        preferences: Annotated[
            Optional[dict[str, Any]],
            Field(description="Producer preferences to merge: target_lufs (-30..-3), ceiling_dbtp (-6..0), favorite_plugins, favorite_patches, genre, style_notes."),
        ] = None,
        musical_context: Annotated[
            Optional[dict[str, Any]],
            Field(description="Musical context to merge: key, scale, bpm (10..522), time_signature ('4/4'), sections."),
        ] = None,
        decision: Annotated[
            Optional[dict[str, Any]],
            Field(description="Optional decision to log: {kind: 'mix'|'composition'|..., summary: str, details?: object}. The last 200 are kept."),
        ] = None,
    ) -> dict[str, Any]:
        """Merge roles, preferences, musical context and a logged decision into the persistent per-project memory and save it atomically.

        Writes only the memory sidecar file (never the `.flp`). Read it back with
        `project_memory_get`; future sessions use it to remember what each channel is.
        """
        from .. import project_memory

        flp_path = _guard_optional_path(flp_path, mode="write", purpose="project memory")
        memory = project_memory.load_memory(flp_path, project_name=project_name)
        if memory.get("_read_error"):
            # Saving now would replace the unreadable (but maybe intact) file with a fresh memory.
            return {
                "ok": False,
                "error": "memory_read_failed",
                "path": str(project_memory.memory_path(flp_path, project_name=project_name)),
                "detail": memory["_read_error"],
                "hint": "Project memory could not be read due to a transient I/O error; existing file was "
                        "left untouched. Retry when accessible.",
            }
        if channel_roles:
            project_memory.update_roles(memory, channel_roles, kind="channel")
        if mixer_roles:
            project_memory.update_roles(memory, mixer_roles, kind="mixer")
        if preferences:
            project_memory.set_preferences(memory, **preferences)
        if musical_context:
            project_memory.set_musical_context(memory, **musical_context)
        if decision:
            if not isinstance(decision, dict):
                raise ValueError("decision must be an object with kind and summary")
            project_memory.record_decision(
                memory, str(decision.get("kind") or ""), str(decision.get("summary") or ""),
                details=decision.get("details"),
            )
        path = project_memory.save_memory(memory, flp_path=flp_path, project_name=project_name)
        return {"ok": True, "path": str(path), "memory": memory}

    @tools.write("Add FLP Automation Clip", destructive=True)
    def project_flp_add_automation(
        source_path: Annotated[
            str,
            Field(description="Existing saved `.flp` to copy from (never modified)."),
        ],
        output_path: Annotated[
            str,
            Field(description="Destination `.flp` path; must differ from `source_path`."),
        ],
        name: Annotated[
            str,
            Field(description="Automation Clip channel name shown in the Channel Rack and Playlist (e.g. 'Filter Sweep')."),
        ],
        points: Annotated[
            list[dict[str, Any]],
            Field(description="Envelope points in time order: {value 0..1, bar (0-based bars from clip start) or position_beats, tension -1..1 optional, mode optional e.g. 'single_curve', 'hold', 'smooth'}. The last point sets the clip length."),
        ],
        start_bar: Annotated[
            float,
            Field(description="1-based Playlist bar where the clip starts (default 1.0)."),
        ] = 1.0,
        track: Annotated[
            int,
            Field(description="1-based Playlist track for the clip (default 1)."),
        ] = 1,
        beats_per_bar: Annotated[
            float,
            Field(description="Beats per bar for bar-to-tick conversion (default 4.0)."),
        ] = 4.0,
        overwrite: Annotated[
            bool,
            Field(description="If True, replace an existing `output_path`; False (default) refuses."),
        ] = False,
        dry_run: Annotated[
            bool,
            Field(description="If True (default), build and round-trip verify in memory without writing; set False to write `output_path`."),
        ] = True,
        target: Annotated[
            dict[str, Any] | None,
            Field(description=(
                "Optional parameter to link the clip to (written as FL's `ev 227` controller link). "
                "`kind` is one of: mixer_volume, mixer_pan, mixer_stereo_sep {track 0..}; mixer_send "
                "{track, dst}; slot_mix, slot_mute {track, slot 0-based}; plugin_param {track, slot, param} "
                "or {channel, param}; channel_plugin_param {channel, param}; channel_volume, channel_pan, "
                "channel_pitch, channel_cutoff, channel_ofs_vol, channel_ofs_pan {channel 0-based}; "
                "tempo; master_volume. Mixer tracks are 0-based (0 = Master). Omit to leave the clip unlinked."
            )),
        ] = None,
        formula: Annotated[
            str | None,
            Field(description="Optional FL link formula applied to the clip value (e.g. 'Input*0.5'); needs `target`."),
        ] = None,
    ) -> dict[str, Any]:
        """Add a native FL Automation Clip (channel with an `ev 234` envelope) plus its Playlist clip to a copy of a saved `.flp`, verified by re-parsing.

        Offline copy-on-write; FL Studio need not run. With `target` the clip is linked to
        that parameter (`linked: True`, verified as `link_round_trip`); without it, link it in
        FL (right-click the knob > 'Link to controller'). Returns `channel_index` (0-based),
        `length_ticks`, `linked`, `target` and `verification`.
        """
        path_guard.guard_path(source_path, mode="read", purpose="source project", allow_missing=True)
        path_guard.guard_path(output_path, mode="write", purpose="output project", allow_missing=True)
        return _add_automation_clip(
            source_path,
            output_path,
            name=name,
            points=points,
            start_bar=start_bar,
            track=track,
            beats_per_bar=beats_per_bar,
            overwrite=overwrite,
            dry_run=dry_run,
            target=target,
            formula=formula,
        )

    @tools.write("Compile Multitrack MIDI to FLP", destructive=True)
    def project_midi_to_flp(
        midi_path: Annotated[
            str,
            Field(description="Standard MIDI file (`.mid`/`.midi`, type 0 or 1) to compile."),
        ],
        output_path: Annotated[
            str,
            Field(description="Destination `.flp` path (must end with `.flp` and differ from `source_path`)."),
        ],
        source_path: Annotated[
            str | None,
            Field(description="Optional saved `.flp` to add the MIDI tracks to, copy-on-write (never modified). New channels, patterns, Playlist lanes and Mixer inserts go after the existing ones. Omit to compile a new project."),
        ] = None,
        patch_mine_match: Annotated[
            bool,
            Field(description="If True, give each part a generator patch from the user's Patch Mine that matches its inferred role (bass, lead, pad…), when one is found; otherwise a default generator. Default False."),
        ] = False,
        split_by_channel: Annotated[
            bool,
            Field(description="If True (default), a MIDI track that uses several MIDI channels becomes one instrument per channel."),
        ] = True,
        assign_mixer_tracks: Annotated[
            bool,
            Field(description="If True (default), route each instrument to its own named Mixer insert."),
        ] = True,
        overwrite: Annotated[
            bool,
            Field(description="If True, replace an existing `output_path`; False (default) refuses."),
        ] = False,
        dry_run: Annotated[
            bool,
            Field(description="If True, compile and verify in memory without writing. Default False (write `output_path`)."),
        ] = False,
        auto_graft_factory: Annotated[
            bool,
            Field(description="If True (default) and Patch Mine does not supply a patch, automatically graft an installed FL Studio factory `.fst` preset state for stock generators so the compiled `.flp` plays audibly out of the box."),
        ] = True,
    ) -> dict[str, Any]:
        """Compile a multitrack MIDI file into a round-trip verified FL Studio `.flp` (offline; FL need not run).

        Each populated MIDI track (or track/channel pair with `split_by_channel`) becomes a
        Channel Rack instrument with its own pattern (1-based), Playlist lane, role color and
        optionally Mixer insert; tempo changes, time signature and markers carry over. Open the
        result in FL or render it with `project_render`. Use `project_flp_build` for
        hand-written notes instead of a MIDI file.
        """
        from ..midi_to_flp import compile_midi_to_flp

        path_guard.guard_path(midi_path, mode="read", purpose="MIDI file", allow_missing=True)
        path_guard.guard_path(output_path, mode="write", purpose="output project", allow_missing=True)
        source_path = _guard_optional_path(source_path, mode="read", purpose="source project")
        compile_kwargs: dict[str, Any] = {
            "source_path": source_path,
            "patch_mine_match": patch_mine_match,
            "split_by_channel": split_by_channel,
            "assign_mixer_tracks": assign_mixer_tracks,
            "overwrite": overwrite,
            "dry_run": dry_run,
        }
        if not auto_graft_factory or "auto_graft_factory" in inspect.signature(compile_midi_to_flp).parameters:
            compile_kwargs["auto_graft_factory"] = auto_graft_factory
        return compile_midi_to_flp(
            midi_path,
            output_path,
            **compile_kwargs,
        )

    @tools.write("Arrange Song from Reference Blueprint", destructive=True)
    def project_arrange_song(
        project_path: Annotated[
            str,
            Field(description="Saved `.flp` sketch (loop or a few patterns) to arrange into a full song."),
        ],
        blueprint: Annotated[
            dict[str, Any] | None,
            Field(description="Optional explicit structure: {sections: [{name, bars (or start_bar/end_bar), density 0..1?, energy_target 0..1?, energy_lufs?, active_roles? (e.g. ['kick','bass']), transition_in? ('riser'|'fill'|'impact'), filter_sweep?}]}. Takes precedence over `reference_path` and `template`."),
        ] = None,
        reference_path: Annotated[
            str | None,
            Field(description="Optional reference track (audio file) whose section structure and energy curve to follow (needs the `[audio]` extra). Used when `blueprint` is omitted."),
        ] = None,
        template: Annotated[
            str,
            Field(description="Built-in structure used when neither `blueprint` nor `reference_path` is given: pop_standard (default), edm_festival, house_club, trap_banger or dnb_roller."),
        ] = "pop_standard",
        include_fills: Annotated[
            bool,
            Field(description="Add 1-bar drum fills before section changes (default True)."),
        ] = True,
        include_transitions: Annotated[
            bool,
            Field(description="Add tempo-synced riser/impact Audio Clips at transitions (default True)."),
        ] = True,
        include_automation: Annotated[
            bool,
            Field(description="Add filter-sweep / energy Automation Clips into builds (default True)."),
        ] = True,
        assets_dir: Annotated[
            str | None,
            Field(description="Folder for generated transition WAVs; default next to the project."),
        ] = None,
        beats_per_bar: Annotated[
            float,
            Field(description="Quarter-note beats per bar (0.25..32, default 4.0)."),
        ] = 4.0,
        commit: Annotated[
            bool,
            Field(description="False (default) previews: the transaction stays open, so `project_tx_preview`/`project_tx_commit`/`project_tx_abort` take its `tx_id`. True writes the arranged `.flp` as a new archived version (restorable with `project_version_rollback`)."),
        ] = False,
        reopen: Annotated[
            bool,
            Field(description="With `commit=True`, ask FL Studio to reload the arranged file and wait up to 15 s for it to confirm."),
        ] = False,
    ) -> dict[str, Any]:
        """Arrange a saved `.flp` sketch into a full song following a blueprint, a reference track or a genre template (offline transaction).

        Clones and thins the sketch's patterns per section (originals stay untouched), places
        them on the Playlist with section markers, and optionally adds drum fills, riser/impact
        clips and automation. Returns the normalized `blueprint`, the `planned_energy_curve`
        (also shown in the Session Console energy chart, `energy_recorded`), `channel_roles`,
        a structural `preview` and the open `tx_id`. A commit refuses with
        `error='concurrent_edit'` when a running FL has unsaved changes.
        """
        from .. import song_arranger

        path_guard.guard_path(
            project_path,
            mode="write" if commit else "read",
            purpose="project",
            allow_missing=True,
        )
        reference_path = _guard_optional_path(reference_path, mode="read", purpose="reference audio")
        assets_dir = _guard_optional_path(assets_dir, mode="write", purpose="assets directory")
        result = song_arranger.arrange_song_from_blueprint(
            project_path,
            blueprint=blueprint,
            reference_path=reference_path,
            template=template,
            include_fills=include_fills,
            include_transitions=include_transitions,
            include_automation=include_automation,
            assets_dir=assets_dir,
            beats_per_bar=beats_per_bar,
            commit=False,
            reopen=False,
        )
        if not isinstance(result, dict):
            return result
        result["energy_recorded"] = _record_planned_energy(result.get("planned_energy_curve"))
        tx_id = result.get("tx_id")
        if commit and tx_id and result.get("ok"):
            _guard_tx_paths(tx_id, mode="write")
            commit_res = _TX_MANAGER.commit(
                tx_id,
                check_changed_fn=_changed_flag_check(),
                reopen_fn=_reopen_fn(reopen),
            )
            result["commit"] = commit_res
            result["committed"] = bool(commit_res.get("ok"))
            if not result["committed"]:
                still_open = _tx_is_open(tx_id)
                result["ok"] = False
                result["error"] = commit_res.get("error") or "commit_failed"
                if commit_res.get("reason"):
                    result["reason"] = commit_res["reason"]
                result["tx_open"] = still_open
                if still_open:
                    tail = "The transaction is still open: retry project_tx_commit or call project_tx_abort."
                else:
                    tail = ("The transaction was discarded and nothing was written: save your work in FL, "
                            "then run project_arrange_song again.")
                result["hint"] = f"{commit_res.get('hint') or 'The arrangement was not written.'} {tail}".strip()
                result.setdefault("warnings", []).append(
                    f"Transaction commit did not complete: {result['error']}. {tail}"
                )
        elif tx_id and not result.get("committed"):
            result["hint"] = (
                "Preview only: review `preview`, then project_tx_commit(tx_id) to write the "
                "arrangement or project_tx_abort(tx_id) to discard it."
            )
        return result

    @tools.write("Producer Style DNA and Profile", idempotent=False)
    def project_style_dna(
        action: Annotated[
            Literal["mine", "profile_get", "profile_update", "learn_journal"],
            Field(description=(
                "'profile_get' (default) reads the global producer profile; 'profile_update' merges "
                "`updates` into it; 'mine' scans saved `.flp` projects offline for the producer's "
                "Style DNA (BPM, meters, genres, favourite generators/FX per role); 'learn_journal' "
                "learns preferred chains, plugins and loudness targets from kept vs rolled-back "
                "Action Journal entries and saves them."
            )),
        ] = "profile_get",
        flp_paths: Annotated[
            list[str] | None,
            Field(description="For 'mine': explicit `.flp` files to scan."),
        ] = None,
        roots: Annotated[
            list[str] | None,
            Field(description="For 'mine': folders to search recursively for `.flp` files. With neither `flp_paths` nor `roots`, scans FL's user Projects folder."),
        ] = None,
        max_files: Annotated[
            int,
            Field(description="For 'mine': most projects to scan (>= 1, default 100)."),
        ] = 100,
        updates: Annotated[
            dict[str, Any] | None,
            Field(description="For 'profile_update': fields to merge, e.g. {defaults: {target_lufs -30..-3, ceiling_dbtp -6..0, genre, bpm_range {min,max}, time_signature '4/4', style_notes}, preferred_plugins: {generators, effects, by_role}, favorite_plugins, preferred_fx_chains, avoided_fx_chains, preferred_intents, avoided_intents, loudness_targets}."),
        ] = None,
        save_to_profile: Annotated[
            bool,
            Field(description="For 'mine': also merge the recommended defaults, preferred plugins and a Style DNA summary into the producer profile. Default False (report only)."),
        ] = False,
    ) -> dict[str, Any]:
        """Read, update or learn the global producer profile and mine Style DNA from saved projects.

        The profile (defaults such as target LUFS and genre, preferred plugins per role, FX
        chains and intents) lives in `~/.flmcp/profile.json` (or `FLMCP_PROFILE_PATH`) and
        applies to every project; per-project roles stay in `project_memory_get`. 'mine' runs
        offline and only reads `.flp` files; 'learn_journal' and 'profile_update' write the
        profile file (never a project).
        """
        from .. import project_memory

        _guard_path_list(flp_paths, mode="read", purpose="project")
        _guard_path_list(roots, mode="read", purpose="projects directory")
        if action == "profile_get":
            profile = project_memory.load_producer_profile()
            out: dict[str, Any] = {"ok": True, "action": action, "profile": profile}
            if profile.get(project_memory.READ_ERROR_KEY):
                out["warning"] = "The profile file could not be read right now; showing defaults."
            return out

        if action == "profile_update":
            if not isinstance(updates, dict) or not updates:
                raise ValueError("profile_update needs `updates`, an object of profile fields to merge")
            return {"ok": True, "action": action, "profile": project_memory.update_producer_profile(updates)}

        if action == "learn_journal":
            entries = _journal_entries() if active_journal is None else _journal_entries(journal=active_journal)
            learned = project_memory.learn_from_journal(entries)
            return {"ok": True, "action": action, "entries_considered": len(entries), "profile": learned}

        if isinstance(max_files, bool) or not isinstance(max_files, int) or max_files < 1:
            raise ValueError("max_files must be an integer >= 1")
        dna = project_memory.mine_style_dna(flp_paths, roots=roots, max_files=max_files)
        out = {"ok": bool(dna.get("ok", True)), "action": action, "style_dna": dna, "saved": False}
        if save_to_profile and dna.get("ok", True) and int(dna.get("files_parsed") or 0) > 0:
            recommended = dna.get("recommended_profile") if isinstance(dna.get("recommended_profile"), dict) else {}
            summary = {k: dna.get(k) for k in (
                "files_scanned", "files_parsed", "bpm", "dominant_time_signature", "time_signatures",
                "genres", "generators_by_role", "fx_by_role", "averages",
            ) if k in dna}
            payload: dict[str, Any] = {"style_dna": summary}
            for key in ("defaults", "preferred_plugins"):
                if isinstance(recommended.get(key), dict):
                    # Unknown values (no genre tag, no tempo) must not erase what the user set.
                    known = {k: v for k, v in recommended[key].items() if v not in (None, "", [], {})}
                    if known:
                        payload[key] = known
            out["profile"] = project_memory.update_producer_profile(payload)
            out["saved"] = True
        elif save_to_profile:
            out["save_note"] = "No project was parsed, so the profile was left unchanged."
        return out
