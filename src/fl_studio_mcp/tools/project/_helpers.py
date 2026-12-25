"""Shared helper primitives for the `fl_studio_mcp.tools.project` package.

All mutable or monkeypatchable dependencies (`_TX_MANAGER`, `get_client`,
`flp_transaction`, `path_guard`, `state_store`, `flp_builder`, `flp_parser`,
`flp_writer`, `flp_automation`, `midi_to_flp`, `fl_render`, `fl_windows`,
`action_journal`, `mcp_ux`, `job_manager`, `project_memory`, `song_arranger`,
`session_console`, `REOPEN_CONFIRM_SEC`, etc.) are resolved dynamically through
the parent `fl_studio_mcp.tools.project` package module so monkeypatching on
``fl_studio_mcp.tools.project`` works identically to the former monolithic module.
"""

from __future__ import annotations

import copy
import importlib
import logging
import os
import re
import struct
import sys
import tempfile
from pathlib import Path
from typing import Any, Callable, Literal

from ... import flp_transaction
from ...protocol import RPCError

log = logging.getLogger(__name__)

# How long a reopen waits for FL to confirm the load before reporting `reloaded=None`.
# With FL running on Windows it waits at least `fl_handoff.LOAD_TIMEOUT_SEC`.
REOPEN_CONFIRM_SEC = 15.0

_FL_MACRO_PATH_RE = re.compile(r"^%(?:FLStudio[A-Za-z0-9_]*|Data)%(.*)$", re.IGNORECASE | re.DOTALL)


def _pkg() -> Any:
    """Return the parent ``fl_studio_mcp.tools.project`` package module."""
    return sys.modules["fl_studio_mcp.tools.project"]


def _mod(name: str) -> Any:
    """Resolve a sibling `fl_studio_mcp.<name>` module via the package facade."""
    val = getattr(_pkg(), name, None)
    if val is not None:
        return val
    return importlib.import_module(f"fl_studio_mcp.{name}")


def get_tx_manager() -> flp_transaction.FlpTransactionManager:
    """The process-wide FLP transaction manager used by the `project_tx_*` tools."""
    return _pkg()._TX_MANAGER


class _DeferredRegistrar:
    """Collect decorated tool functions so submodules stay cohesive while
    ``project.register`` emits all 33 tools in their exact canonical order."""

    def __init__(self, refs: dict[str, Callable[..., Any]] | None = None) -> None:
        self.entries: dict[str, tuple[str, tuple[Any, ...], dict[str, Any], Callable[..., Any]]] = {}
        self.refs: dict[str, Callable[..., Any]] = refs if refs is not None else {}

    def read(self, title: str, **kwargs: Any) -> Callable[[Any], Any]:
        def _dec(fn: Any) -> Any:
            self.entries[fn.__name__] = ("read", (title,), kwargs, fn)
            self.refs[fn.__name__] = fn
            return fn

        return _dec

    def write(self, title: str, **kwargs: Any) -> Callable[[Any], Any]:
        def _dec(fn: Any) -> Any:
            self.entries[fn.__name__] = ("write", (title,), kwargs, fn)
            self.refs[fn.__name__] = fn
            return fn

        return _dec


# ---------------------------------------------------------------------------
# Path-guard validation helpers
# ---------------------------------------------------------------------------


def _guard_optional_path(
    raw: str | os.PathLike[str] | None,
    *,
    mode: Literal["read", "write"] = "read",
    purpose: str = "file",
) -> str | None:
    if raw is None or (isinstance(raw, str) and raw == ""):
        return None
    _pkg().path_guard.guard_path(raw, mode=mode, purpose=purpose, allow_missing=True)
    return os.fspath(raw)


def _guard_path_list(
    items: list[str] | None,
    *,
    mode: Literal["read", "write"] = "read",
    purpose: str = "file",
) -> None:
    if items is None:
        return
    pg = _pkg().path_guard
    for item in items:
        pg.guard_path(item, mode=mode, purpose=purpose, allow_missing=True)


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
    pg = _pkg().path_guard
    if not isinstance(raw, str):
        pg.guard_path(raw, mode=mode, purpose=purpose, allow_missing=True)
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

    pg.guard_path(raw, mode=mode, purpose=purpose, allow_missing=True)


def _guard_channel_specs(channels: list[dict[str, Any]] | None) -> None:
    if not isinstance(channels, list):
        return
    pkg = _pkg()
    for ch in channels:
        if not isinstance(ch, dict):
            continue
        sample_path = ch.get("sample_path")
        if sample_path is not None and (not isinstance(sample_path, str) or sample_path != ""):
            pkg._guard_fl_macro_or_path(sample_path, mode="read", purpose="channel sample")
        patch_path = ch.get("patch_path")
        if patch_path is not None and (not isinstance(patch_path, str) or patch_path != ""):
            pkg.path_guard.guard_path(patch_path, mode="read", purpose="channel patch", allow_missing=True)
        graft = ch.get("patch_graft")
        if isinstance(graft, dict):
            graft_sample = graft.get("sample_path")
            if graft_sample is not None and (not isinstance(graft_sample, str) or graft_sample != ""):
                pkg._guard_fl_macro_or_path(graft_sample, mode="read", purpose="graft sample")


def _guard_mixer_chains(mixer_chains: dict[str, Any] | None) -> None:
    if not isinstance(mixer_chains, dict):
        return
    pg = _pkg().path_guard
    for spec in mixer_chains.values():
        if isinstance(spec, (str, os.PathLike)):
            if not isinstance(spec, str) or spec != "":
                pg.guard_path(spec, mode="read", purpose="mixer chain preset", allow_missing=True)
        elif isinstance(spec, dict):
            patch_path = spec.get("patch_path")
            if patch_path is not None and (not isinstance(patch_path, str) or patch_path != ""):
                pg.guard_path(patch_path, mode="read", purpose="mixer chain preset", allow_missing=True)


def _guard_tx_paths(tx_id: str, *, mode: Literal["read", "write"]) -> None:
    """Re-validate a pending transaction's project path and queued op paths against `path_guard`.

    Ensures a transaction created or rehydrated before `FLMCP_ALLOWED_DIRS` was narrowed
    cannot preview or commit outside the active allowlist.
    """
    pkg = _pkg()
    mgr = pkg.get_tx_manager()
    with mgr._lock:
        tx = mgr._txs.get(tx_id)
        if tx is None:
            return
        tx_path = tx.path
        ops_snapshot = list(tx.ops)

    pkg.path_guard.guard_path(tx_path, mode=mode, purpose="project", allow_missing=True)
    for entry in ops_snapshot:
        if not isinstance(entry, dict):
            continue
        op = str(entry.get("op") or "")
        payload = entry.get("payload")
        if not isinstance(payload, dict):
            continue
        if op == "add_channels" or "channels" in payload:
            pkg._guard_channel_specs(payload.get("channels"))
        if "mixer_chains" in payload:
            pkg._guard_mixer_chains(payload.get("mixer_chains"))
        if "patch_path" in payload:
            pkg._guard_optional_path(payload.get("patch_path"), mode="read", purpose=f"{op or 'tx'} patch")
        if "sample_path" in payload:
            sample_path = payload.get("sample_path")
            if sample_path is not None and (not isinstance(sample_path, str) or sample_path != ""):
                pkg._guard_fl_macro_or_path(sample_path, mode="read", purpose=f"{op or 'tx'} sample")
        graft = payload.get("patch_graft")
        if isinstance(graft, dict):
            graft_sample = graft.get("sample_path")
            if graft_sample is not None and (not isinstance(graft_sample, str) or graft_sample != ""):
                pkg._guard_fl_macro_or_path(graft_sample, mode="read", purpose="graft sample")


# ---------------------------------------------------------------------------
# Live FL bridge, project path & telemetry helpers
# ---------------------------------------------------------------------------


def _bridge_unavailable(exc: BaseException) -> bool:
    return isinstance(exc, RPCError) and "bridge unavailable" in str(exc).casefold()


def _fl_closed() -> bool:
    return _mod("fl_render").fl_instance_count() == 0


def _changed_flag_check() -> Any:
    """A `check_changed_fn` for commits/rollbacks: FL's project changed-flag, asked every time.

    The heartbeat can't decide whether FL is there: FL 2026 has no background tick, so
    the heartbeat goes stale 5 s after the last call while FL (and its unsaved work) is
    still open. The check therefore always asks the bridge. Only an unreachable bridge
    *and* no running FL process count as "nothing unsaved" (`False`). If FL is running
    but its bridge can't answer, the check raises and the commit/rollback aborts.
    """

    def check() -> Any:
        pkg = _pkg()
        try:
            client = pkg.get_client()
        except Exception as exc:  # noqa: BLE001 - a broken bridge folder only matters while FL runs
            if pkg._fl_closed():
                return False
            raise RuntimeError(f"FL Studio is running but its bridge can't be used: {exc}") from exc
        try:
            res = client.call("project.changedFlag")
            if isinstance(res, dict) and (res.get("ok") is not False or "changed" in res):
                return res
        except Exception as exc:  # noqa: BLE001 - classify, then fall back or re-raise
            if pkg._bridge_unavailable(exc):
                if pkg._fl_closed():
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


def _resolve_tracked_sync_path(window_title: str | None) -> str | None:
    """Fallback project lookup via `project_sync.list_tracked()`: match live title stem first,
    or return the most recently touched existing `.flp` when no specific project title is open."""
    try:
        ps = _mod("project_sync")
        tracked = ps.list_tracked() if hasattr(ps, "list_tracked") else ps.get_sync_tracker().list_tracked()
    except Exception:  # noqa: BLE001 - best-effort fallback
        return None
    existing: list[Path] = []
    for row in tracked or ():
        raw = row.get("project_path") if isinstance(row, dict) else None
        if not isinstance(raw, str) or not raw.strip():
            continue
        cand = Path(raw)
        if cand.suffix.lower() == ".flp" and cand.is_file():
            existing.append(cand)
    if not existing:
        return None
    title_stem, _ = ps._parse_title_info(window_title) if window_title else (None, False)
    if title_stem:
        want = title_stem.casefold()
        for cand in existing:
            if cand.stem.casefold() == want:
                return str(cand)
        return None
    return str(existing[0])


def _resolve_project_path(project_path: str | None) -> tuple[str | None, dict[str, Any] | None]:
    """`(path, None)` for an explicit path or the project open in FL, else `(None, error)`.

    The error is `flp_transaction.resolve_live_project_path`'s structured answer
    (`error='unsaved_project'` plus a hint), ready to return from a tool.
    """
    if project_path is not None:
        return project_path, None
    pkg = _pkg()
    fl_windows = _mod("fl_windows")
    title_fn = getattr(fl_windows, "fl_main_window_title", None)
    try:
        title = title_fn() if callable(title_fn) else None
    except Exception:  # noqa: BLE001 - title lookup is best effort
        title = None
    resolved = pkg.flp_transaction.resolve_live_project_path(window_title=str(title or ""))
    if not resolved.get("ok"):
        tracked_path = _resolve_tracked_sync_path(str(title) if title else None)
        if tracked_path is not None:
            return tracked_path, None
        if title_fn is None:
            resolved["hint"] = "Pass `project_path` explicitly (path to the saved .flp)."
        return None, resolved
    return resolved["path"], None


def _reopen_fn(reopen: bool) -> Any:
    if not reopen:
        return None
    fl_windows = _mod("fl_windows")
    reopen_fn = getattr(fl_windows, "reopen_project_in_fl", None)
    if reopen_fn is None:
        return None

    def reopen_and_confirm(path: str) -> Any:
        # `reloaded` is only reported True once FL confirms the load.
        return reopen_fn(path, confirm_load_sec=_pkg().REOPEN_CONFIRM_SEC)

    return reopen_and_confirm


def _record_planned_energy(curve: Any) -> bool:
    """Show an arranger's planned energy curve in the Session Console's energy chart."""
    if not isinstance(curve, dict) or not curve.get("sections"):
        return False
    try:
        session_console = _mod("session_console")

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
    pkg = _pkg()
    action_journal = _mod("action_journal")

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
            if pkg.state_store.env_requests_persistence():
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


# ---------------------------------------------------------------------------
# Offline copy-on-write Automation Clip helper
# ---------------------------------------------------------------------------


def _add_automation_clip(
    source_path: str,
    output_path: str,
    *,
    name: str,
    points: list[dict[str, Any]] | None = None,
    curve_preset: str | None = None,
    curve_params: dict[str, Any] | None = None,
    bars: float | None = None,
    start_bar: float,
    track: int,
    beats_per_bar: float,
    overwrite: bool,
    dry_run: bool,
    target: dict[str, Any] | None = None,
    formula: str | None = None,
) -> dict[str, Any]:
    """Copy-on-write: append an Automation Clip channel plus its Playlist clip to a saved `.flp`.

    Accepts either explicit `points` or a rhythmic `curve_preset` (`sidechain_duck`,
    `trance_gate`, `lfo_pump`, `buildup_sweep`, `vocal_throw`) resolved via
    `flp_automation.resolve_automation_points`. With `target`, the clip is also linked
    to that parameter (`ev 227` record, plus an `ev 230` formula when `formula` is given)
    through `flp_automation.inject_automation_links`.
    """
    flp_automation = _mod("flp_automation")
    flp_builder = _mod("flp_builder")
    flp_parser = _mod("flp_parser")
    flp_writer = _mod("flp_writer")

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
    if overwrite and not dry_run and dst.exists() and flp_builder.is_file_read_only(dst):
        raise PermissionError(flp_builder.read_only_hint(dst))
    if isinstance(track, bool) or int(track) < 1:
        raise ValueError("track must be a 1-based Playlist track number (>= 1)")
    if curve_preset is not None:
        if points is not None:
            raise ValueError("Give either 'points' or 'curve_preset', not both")
        spec: dict[str, Any] = {"curve_preset": curve_preset}
        if curve_params is not None:
            spec["curve_params"] = dict(curve_params)
        if bars is not None:
            spec["bars"] = bars
        points = flp_automation.resolve_automation_points(spec, beats_per_bar=beats_per_bar)
    elif not points:
        raise ValueError("Provide either 'points' (at least one {bar|time_bars|position_beats, value} entry) or 'curve_preset'")
    if target is not None and not isinstance(target, dict):
        raise ValueError('target must be an object such as {"kind": "mixer_volume", "track": 1}')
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
    staged = (
        b"FLhd" + struct.pack("<IHHH", size, fmt, max(old_count, index + 1), hdr_ppq)
        + b"FLdt" + struct.pack("<I", len(body)) + bytes(body)
    )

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
    clips = [
        c for a in after.get("arrangements") or [] for c in a.get("clips") or []
        if c.get("kind") == "channel" and c.get("channel") == index
    ]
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
