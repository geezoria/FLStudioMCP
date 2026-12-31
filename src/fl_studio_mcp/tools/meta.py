"""Health, tool discovery and low-level bridge access."""

from __future__ import annotations

import logging
import math
import re
import sys
import threading
import time
from collections.abc import Callable, Collection
from functools import partial
from pathlib import Path
from typing import Annotated, Any, Literal

from anyio import to_thread
from mcp.server.mcpserver import Context
from pydantic import Field

from .. import __version__, mcp_ux, path_guard, session_console
from ..action_journal import ActionJournal, get_journal
from ..bridge_client import BridgeClient, get_client
from ..file_bridge import is_installed as pr_installed, read_state as pr_state
from ..paths import piano_roll_dir
from ._meta import ResponseOption, ToolRegistrar

log = logging.getLogger(__name__)


def _bridge_content_match() -> bool | None:
    """Compare installed bridge script SHA against bundled copy (True/False, or None if unavailable)."""
    try:
        from .. import cli, paths

        src = cli.bundled_bridge_dir() / cli.BRIDGE_SCRIPT
        if not src.is_file():
            return None
        dest = paths.bridge_dir() / cli.BRIDGE_SCRIPT
        if not dest.is_file():
            return None
        src_sha = cli._sha(src)
        dest_sha = cli._sha(dest)
        if src_sha is None or dest_sha is None:
            return None
        return dest_sha == src_sha
    except Exception:  # noqa: BLE001 - health check must never raise
        return None


def _setup_cmd_hint(action: str, *, compact: bool) -> str:
    if compact:
        return f"fl_project(action='setup', args={{'action': {action!r}}})"
    return f"fl_setup(action={action!r})"


def _midi_status(*, compact: bool = False, content_match: bool | None = None) -> dict:
    try:
        info = get_client().ping()
    except Exception as e:
        setup_check_call = _setup_cmd_hint("check", compact=compact)
        return {
            "online": False,
            "error": str(e),
            "hint": (
                "Enable the fLMCP Bridge controller script in FL Studio "
                "(Options > MIDI Settings, controller type 'fLMCP Bridge'). "
                f"Run {setup_check_call} or `flmcp doctor` for a full diagnosis."
            ),
        }
    status = {"online": True, **info}
    bridge_version = info.get("bridge_version")
    update_call = _setup_cmd_hint("update_bridge", compact=compact)
    if bridge_version and bridge_version != __version__:
        status["update_hint"] = (
            f"FL is running bridge script {bridge_version} but the server is {__version__}. "
            f"Run {update_call} (or `flmcp install`), then restart FL Studio (or MIDI Settings > Update scripts)."
        )
    elif content_match is False:
        status["update_hint"] = (
            f"Installed bridge script content differs from bundled {__version__} (SHA mismatch). "
            f"Run {update_call} (or `flmcp install`), then restart FL Studio (or MIDI Settings > Update scripts)."
        )
    return status


def _piano_roll_status() -> dict:
    return {
        "installed": pr_installed(),
        "pyscript_dir": str(piano_roll_dir()),
        "last_state": pr_state(),
        "hint": (
            "No setup on Windows: the tools run ComposeWithLLM from the open "
            "piano roll's Tools menu. Pass a channel to open its piano roll. "
            "On macOS grant Accessibility for hands-free triggering, or run Tools > Scripts > ComposeWithLLM."
        ),
    }


# Tools the Session Console's buttons call: router names in compact mode, flat tools otherwise.
COMPACT_CONSOLE_TOOLS: dict[str, str] = {
    "refresh": "fl_project",
    "diff": "fl_flp",
    "rollback": "fl_flp",
    "morph": "fl_plugins",
    "checkpoint_rollback": "fl_project",
    "take_keep": "fl_project",
    "take_discard": "fl_project",
    "job_cancel": "fl_project",
    "sync_reload": "fl_flp",
    "sync_mark_reloaded": "fl_flp",
    "transport_play": "fl_transport",
    "transport_stop": "fl_transport",
    "project_save": "fl_project",
}
FLAT_CONSOLE_TOOLS: dict[str, str] = {
    "refresh": "fl_session_console",
    "diff": "project_version_diff",
    "rollback": "project_version_rollback",
    "morph": "plugin_patch_morph",
    "checkpoint_rollback": "fl_rollback",
    "take_keep": "fl_take_keep",
    "take_discard": "fl_take_discard",
    "job_cancel": "fl_job_cancel",
    "sync_reload": "project_sync_handoff",
    "sync_mark_reloaded": "project_sync_handoff",
    "transport_play": "transport_play",
    "transport_stop": "transport_stop",
    "project_save": "project_save",
}


COMPACT_CONSOLE_TOOL_ACTIONS: dict[str, str] = {
    "refresh": "session_console",
    "diff": "version_diff",
    "rollback": "version_rollback",
    "morph": "patch_morph",
    "checkpoint_rollback": "rollback",
    "take_keep": "take_keep",
    "take_discard": "take_discard",
    "job_cancel": "job_cancel",
    "sync_reload": "sync_handoff",
    "sync_mark_reloaded": "sync_handoff",
    "transport_play": "play",
    "transport_stop": "stop",
    "project_save": "save",
}
COMPACT_CONSOLE_ACTIONS = COMPACT_CONSOLE_TOOL_ACTIONS


def console_tool_names(
    compact: bool,
    *,
    active_routers: Collection[str] | None = None,
) -> dict[str, str]:
    """Tool names for the Session Console buttons (version/sync actions route through `fl_flp`
    and session/meta tools such as `fl_rollback`, `fl_take_keep` and `fl_job_cancel` route
    through `fl_project` when compact and those routers are active)."""
    if not compact:
        return dict(FLAT_CONSOLE_TOOLS)
    if active_routers is None:
        return dict(COMPACT_CONSOLE_TOOLS)
    active = set(active_routers)
    return {
        kind: (router if router in active else FLAT_CONSOLE_TOOLS[kind])
        for kind, router in COMPACT_CONSOLE_TOOLS.items()
    }


def console_tool_actions(
    compact: bool,
    *,
    active_routers: Collection[str] | None = None,
) -> dict[str, str]:
    """Compact router `action` names paired with `console_tool_names(compact)` (empty in flat mode)."""
    if not compact:
        return {}
    if active_routers is None:
        return dict(COMPACT_CONSOLE_TOOL_ACTIONS)
    active = set(active_routers)
    return {
        kind: action
        for kind, action in COMPACT_CONSOLE_TOOL_ACTIONS.items()
        if COMPACT_CONSOLE_TOOLS[kind] in active
    }


def _console_project(project_path: str | None, project_name: str | None, memory: dict[str, Any] | None,
                     live: dict[str, Any] | None) -> dict[str, Any]:
    from pathlib import Path

    context = (memory or {}).get("musical_context") or {}
    name = project_name or (Path(project_path).stem if project_path else None)
    if not name and live:
        name = live.get("title") or None
    bpm = context.get("bpm")
    if bpm is None and live:
        bpm = live.get("tempo") or live.get("bpm")
    return {
        "name": name or "Untitled",
        "path": project_path,
        "bpm": bpm,
        "key": context.get("key"),
        "scale": context.get("scale"),
    }


def _console_memory_summary(
    memory: dict[str, Any] | None,
    *,
    file_exists: bool,
) -> dict[str, Any]:
    mixer_roles = (memory or {}).get("mixer_roles")
    channel_roles = (memory or {}).get("channel_roles")
    track_roles_count = (
        (len(mixer_roles) if isinstance(mixer_roles, dict) else 0)
        + (len(channel_roles) if isinstance(channel_roles, dict) else 0)
    )
    decisions = (memory or {}).get("decisions")
    has_decisions = isinstance(decisions, list) and len(decisions) > 0
    return {
        "exists": bool(file_exists or track_roles_count > 0 or has_decisions),
        "track_roles_count": track_roles_count,
    }


def _ops_summary(ops: Any) -> tuple[int, str]:
    """Count a version's transaction ops and name them, e.g. `(3, "set tempo, add channels ×2")`."""
    names = [str(op) for op in ops if op] if isinstance(ops, (list, tuple)) else []
    counts: dict[str, int] = {}
    for name in names:
        counts[name] = counts.get(name, 0) + 1
    parts = [name.replace("_", " ") + (f" ×{n}" if n > 1 else "") for name, n in counts.items()]
    return len(names), ", ".join(parts)


def _console_versions(listing: dict[str, Any] | None) -> list[dict[str, Any]]:
    if not listing or not listing.get("ok"):
        return []
    current = listing.get("current_version_id")
    rows = []
    for v in listing.get("versions") or []:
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


def _console_morph() -> dict[str, Any] | None:
    """The two most recent patch snapshots of one plugin, with where that plugin lives.

    The snapshot list has no coordinates, so the pair's files are read for `index`, `slot`
    and `location`: the console sends them with the morph, which would otherwise go to
    the morph tool's default (channel 0).
    """
    from .. import sound_design

    def saved_at(snap: dict[str, Any]) -> float:
        value = snap.get("saved_at")
        return float(value) if isinstance(value, (int, float)) and not isinstance(value, bool) else 0.0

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
            value = target.get(key) if isinstance(target, dict) else None
            if isinstance(value, int) and not isinstance(value, bool):
                morph[key] = value
        if isinstance(target, dict) and target.get("location") in ("channel", "mixer"):
            morph["location"] = target["location"]
        return morph
    return None


def _console_journal(history: dict[str, Any]) -> list[dict[str, Any]]:
    rows = []
    for entry in history.get("entries") or []:
        summary = entry.get("note") or entry.get("error") or entry.get("strategy") or ""
        rolled_back = bool(entry.get("rolled_back", False))
        if rolled_back:
            summary = f"{summary} (rolled back)".strip()
        rows.append({
            "id": entry.get("id"),
            "time": entry.get("timestamp"),
            "tool": entry.get("tool"),
            "summary": summary,
            "ok": bool(entry.get("ok")),
            "strategy": entry.get("strategy"),
            "rolled_back": rolled_back,
        })
    return rows


def _linear_peak_to_dbfs(value: Any, *, allow_silent_floor: bool = False) -> float | None:
    """Convert FL Studio's linear Master peak (`0.0..1.0+`) into dBFS (`-60.0..+dB`)."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    v = float(value)
    if not math.isfinite(v):
        return None
    if v < 0.0:
        return round(max(-60.0, v), 2)
    if v == 0.0:
        return -60.0 if allow_silent_floor else None
    return round(max(-60.0, 20.0 * math.log10(v)), 2)


_CONSOLE_META_TIMEOUT_SEC = 1.5


def _fetch_live_console_metadata(
    client: Any,
    notes: list[str],
    *,
    timeout: float = _CONSOLE_META_TIMEOUT_SEC,
) -> dict[str, Any] | None:
    """Read live `project.metadata` with a bounded timeout so the console never stalls."""
    if not isinstance(client, BridgeClient):
        try:
            reply = client.call("project.metadata")
            return reply if isinstance(reply, dict) else None
        except Exception as exc:  # noqa: BLE001
            notes.append(f"project.metadata failed: {exc}")
            return None
    holder: dict[str, Any] = {"reply": None, "error": None}
    done = threading.Event()

    def _run() -> None:
        try:
            reply = client.call("project.metadata")
            if isinstance(reply, dict):
                holder["reply"] = reply
        except Exception as exc:  # noqa: BLE001
            holder["error"] = exc
        finally:
            done.set()

    t = threading.Thread(target=_run, name="flmcp-meta-console-probe", daemon=True)
    t.start()
    if not done.wait(max(0.05, float(timeout))):
        notes.append(f"project.metadata timed out after {timeout:.1f}s")
        return None
    if holder["error"] is not None:
        notes.append(f"project.metadata failed: {holder['error']}")
        return None
    return holder["reply"]


def _capabilities(
    midi: dict[str, Any],
    *,
    compact: bool = False,
    content_match: bool | None = None,
) -> dict[str, Any]:
    """`setup_service.capability_report`, never raising: `fl_ping` must always answer."""
    try:
        from .. import setup_service

        bridge_info = midi if midi.get("online") else None
        report = setup_service.capability_report(bridge_info=bridge_info)
    except Exception as exc:  # noqa: BLE001 - a failed probe must not fail the health check
        log.debug("capability report failed", exc_info=True)
        return {"ok": False, "error": f"{type(exc).__name__}: {exc}"}
    if isinstance(report, dict) and report.get("ok") is not False:
        out = dict(report)
        if "bridge_content_match" not in out:
            out["bridge_content_match"] = content_match
        if (out.get("bridge_version_mismatch") or out.get("bridge_content_match") is False) and not out.get("bridge_hint"):
            update_call = _setup_cmd_hint("update_bridge", compact=compact)
            out["bridge_hint"] = (
                f"Run {update_call}, then restart FL Studio (or reload the MIDI script) "
                "so FL runs the matching bridge."
            )
        return out
    return report


def _global_undo_gated(plan: list[dict[str, Any]], *, skip_blocked: bool) -> list[dict[str, Any]]:
    """The plan's global-Undo steps that an approved rollback would actually reach.

    Without `skip_blocked` the rollback stops at the first blocked step that isn't a
    global-Undo one (manual or prior-session), so global-Undo steps behind it must
    not be put to the user.
    """
    from ..action_journal import GLOBAL_UNDO_REASON

    gated: list[dict[str, Any]] = []
    for step in plan:
        if step.get("reason") == GLOBAL_UNDO_REASON:
            gated.append(step)
        elif not step.get("actionable") and not skip_blocked:
            break
    return gated


_BRIDGE_UNAVAILABLE_HINT = (
    "The take is resolved in the takes store, but FL Studio's bridge isn't available, so "
    "nothing changed in FL. Check fl_ping, then select the pattern or restore the snapshot by hand."
)

#: `fl_job_result` waits in chunks this long so a cancelled tool call stops waiting promptly.
_JOB_WAIT_CHUNK_SEC = 0.5


def _live_bridge() -> Any:
    """The connected bridge client for best-effort FL edits, or None when offline/unavailable."""
    try:
        client = get_client()
    except Exception:  # noqa: BLE001 - takes still resolve in the store without FL
        log.debug("bridge client unavailable", exc_info=True)
        return None
    is_conn = getattr(client, "is_connected", None)
    if callable(is_conn):
        try:
            if not is_conn():
                return None
        except Exception:  # noqa: BLE001
            log.debug("bridge is_connected() probe failed", exc_info=True)
            return None
    return client


def _commit_compose_take_to_flp(
    take: dict[str, Any],
    flp_path: str,
    *,
    target_channel: int | None = None,
) -> dict[str, Any]:
    """Commit a kept compose take's notes into a new versioned pattern in `flp_path`."""
    from .. import flp_parser, project_sync
    from .project import _changed_flag_check, get_tx_manager

    raw_notes = take.get("notes")
    if not isinstance(raw_notes, list) or not raw_notes:
        raise ValueError("Kept take contains no notes to commit to the .flp")
    ch_idx: int
    if target_channel is not None:
        if isinstance(target_channel, bool) or not isinstance(target_channel, int) or target_channel < 0:
            raise ValueError("target_channel must be a non-negative integer")
        ch_idx = int(target_channel)
    elif isinstance(take.get("channel"), int) and not isinstance(take.get("channel"), bool) and take["channel"] >= 0:
        ch_idx = int(take["channel"])
    else:
        ch_idx = 0

    flp_notes: list[dict[str, Any]] = []
    for n in raw_notes:
        if not isinstance(n, dict) or n.get("midi") is None:
            continue
        item: dict[str, Any] = {
            "channel": ch_idx,
            "midi": int(n["midi"]),
            "start_bar": float(n.get("start_bar", n.get("time_bars", 0.0))),
            "length_bars": float(n.get("length_bars", n.get("duration_bars", 0.25))),
        }
        if n.get("velocity") is not None:
            item["velocity"] = float(n["velocity"])
        if n.get("pan") is not None:
            item["pan"] = float(n["pan"])
        if n.get("slide"):
            item["slide"] = True
        flp_notes.append(item)
    if not flp_notes:
        raise ValueError("Kept take contained no valid MIDI notes to commit")

    info = flp_parser.inspect_flp(flp_path)
    if not info.get("ok"):
        raise ValueError(f"Could not inspect {flp_path}: {info.get('error') or 'invalid .flp'}")
    existing_pats = info.get("patterns") or []
    next_pat_idx = max((int(p["index"]) for p in existing_pats if isinstance(p, dict) and p.get("index")), default=0) + 1
    pat_name = str(take.get("label") or take.get("take_id") or f"Take {next_pat_idx}")

    mgr = get_tx_manager()
    tx = mgr.begin(flp_path, label=f"Keep take {pat_name}")
    tx_id = tx["tx_id"]
    try:
        mgr.queue(
            tx_id,
            "add_patterns",
            patterns=[{"index": next_pat_idx, "name": pat_name, "notes": flp_notes}],
        )
        committed = mgr.commit(tx_id, check_changed_fn=_changed_flag_check())
    except Exception:
        try:
            mgr.abort(tx_id)
        except Exception:  # noqa: BLE001
            pass
        raise
    if not committed.get("ok"):
        try:
            mgr.abort(tx_id)
        except Exception:  # noqa: BLE001
            pass
        return {"ok": False, "error": committed.get("error") or "commit failed", "commit": committed}

    version_id = committed.get("version_id")
    try:
        project_sync.record_disk_commit(
            flp_path,
            version_id=version_id,
            summary=f"Kept take '{pat_name}' into Pattern {next_pat_idx} ({len(flp_notes)} notes)",
            op_count=1,
            source="take_keep",
        )
    except Exception:  # noqa: BLE001 - sync tracking must never undo a real commit
        log.debug("project_sync.record_disk_commit failed after take commit", exc_info=True)
    return {
        "ok": True,
        "path": str(Path(flp_path).expanduser().resolve()),
        "version_id": version_id,
        "pattern_index": next_pat_idx,
        "pattern_name": pat_name,
        "channel": ch_idx,
        "note_count": len(flp_notes),
    }


def _sync_console_takes() -> list[dict[str, Any]] | None:
    """The Session Console's takes: the takes store's rows plus any other recorded takes.

    When the store holds takes, the merged list is normalized and cached through
    `session_console.record_takes` (WAV previews become inline `data:` URIs the
    console's CSP allows). Otherwise the cached takes are returned as they are.
    """
    cached = session_console.latest_telemetry().get("takes")
    try:
        from .. import variations

        store = variations.get_takes_store()
        rows = store.console_takes_payload()
        known = {str(t.get("take_id")) for t in store.list_takes(include_resolved=True)}
    except Exception:  # noqa: BLE001 - the console still shows cached takes
        log.debug("takes store unavailable", exc_info=True)
        return cached
    if not rows:
        return cached
    known.update(str(r.get("take_id")) for r in rows)
    extras = [
        t for t in cached or []
        if isinstance(t, dict) and str(t.get("take_id")) not in known
    ]
    return session_console.record_takes([*rows, *extras])


def _console_jobs(limit: int = 15) -> list[dict[str, Any]]:
    from .. import job_manager

    return job_manager.get_job_manager().list_jobs(include_finished=True, limit=limit)


_SETUP_MESSAGES: dict[str, str] = {
    "fix": "Repair the fLMCP setup (copy the FL scripts and fix the MIDI controller assignment)?",
    "install_bridge": "Install the fLMCP bridge scripts into FL Studio and assign the controller?",
    "update_bridge": "Update the installed fLMCP bridge scripts to this server's version?",
}

_WIN_DRIVE_ABS_RE = re.compile(r"^[A-Za-z]:[/\\]")


def _guard_optional_path(
    raw: str | None,
    *,
    mode: Literal["read", "write"],
    purpose: str,
) -> str | None:
    """Validate optional path args; treat None/'' as None and guard any other string (including whitespace)."""
    if raw is None or raw == "":
        return None
    path_guard.guard_path(raw, mode=mode, purpose=purpose, allow_missing=True)
    return raw


def _guard_raw_bridge_action(action: str, params: dict[str, Any] | None) -> None:
    """Guard filesystem paths supplied to raw/batch bridge commands such as `mixer.loadEffect`."""
    if not isinstance(action, str) or action.strip().casefold() != "mixer.loadeffect":
        return
    if not isinstance(params, dict) or "preset" not in params or params["preset"] is None:
        return
    preset = params["preset"]
    if not isinstance(preset, str):
        return
    if "\x00" in preset or any(ord(ch) < 0x20 for ch in preset):
        raise ValueError("mixer.loadEffect preset must not contain control characters")
    if not preset.strip():
        raise ValueError("mixer.loadEffect preset must not be empty")
    if ".." in re.split(r"[/\\]", preset):
        raise ValueError("mixer.loadEffect preset must not contain '..' traversal")
    if preset.startswith(("\\\\", "//")):
        raise ValueError("mixer.loadEffect preset must not use UNC or device prefixes")
    is_drive_abs = bool(_WIN_DRIVE_ABS_RE.match(preset))
    is_root_abs = preset.startswith(("/", "\\"))
    is_tilde = preset.startswith("~")
    if is_drive_abs:
        if ":" in preset[2:]:
            raise ValueError("mixer.loadEffect preset contains an invalid ':' character")
        if sys.platform != "win32":
            raise ValueError("mixer.loadEffect preset must not use drive prefixes on this platform")
        path_guard.guard_path(preset, mode="read", purpose="mixer effect preset", allow_missing=True)
        return
    if ":" in preset:
        raise ValueError("mixer.loadEffect preset must not contain ':'")
    if is_root_abs or is_tilde:
        path_guard.guard_path(preset, mode="read", purpose="mixer effect preset", allow_missing=True)


def register(
    tools: ToolRegistrar,
    describe_toolsets: Callable[[], dict[str, Any]],
    *,
    search_tools: Callable[..., dict[str, Any]] | None = None,
    manage_toolsets: Callable[..., dict[str, Any]] | None = None,
    journal: ActionJournal | None = None,
) -> None:
    active_journal = journal or get_journal()

    def _is_compact_mode() -> bool:
        try:
            groups_map = describe_toolsets().get("groups") or {}
            compact_group = groups_map.get("compact")
            if isinstance(compact_group, dict):
                return bool(compact_group.get("enabled_tools"))
            return "compact" in groups_map
        except Exception:  # noqa: BLE001
            return True

    @tools.read("Check FL Studio Bridge Health")
    def fl_ping(
        include_notes: Annotated[
            bool,
            Field(description="Include cached piano-roll notes. False keeps counts and metadata for health checks."),
            ResponseOption,
        ] = True,
    ) -> dict[str, Any]:
        """Check FL Studio MIDI bridge connectivity and piano-roll script availability.

        Call this first at the start of a session to verify that FL Studio is running,
        detect bridge version/SHA mismatches, and list available capability groups. Use
        `fl_project` (`action='bridge_info'` or `action='reconnect'`, or the flat
        `fl_bridge_info` / `fl_reconnect` tools when enabled) for low-level runtime
        details or resetting a stale MIDI wake handle.

        Read-only. Never modifies FL Studio state and never raises when FL Studio is
        offline. Returns `{midi_bridge, piano_roll, available_capabilities, capabilities}`.
        `capabilities` reports server/bridge versions, `bridge_content_match`, optional
        extras, capture backends, FL version and Patch Mine status. Use
        `fl_project(action='setup', ...)` (flat `fl_setup`) to check or repair setup.
        """
        compact = _is_compact_mode()
        content_match = _bridge_content_match()
        midi = _midi_status(compact=compact, content_match=content_match)
        pr = _piano_roll_status()
        state = pr.get("last_state")
        if not include_notes and isinstance(state, dict) and isinstance(state.get("notes"), list):
            summary = state.copy()
            summary["notes_omitted"] = len(summary.pop("notes"))
            pr = {**pr, "last_state": summary}
        caps = []
        if midi.get("online"):
            caps.extend(["transport", "mixer", "channels", "patterns",
                         "plugins", "playlist", "arrangement", "automation",
                         "project", "ui"])
        if pr.get("installed"):
            caps.extend(["piano_roll", "generators(piano-roll emit)"])
        return {
            "midi_bridge": midi,
            "piano_roll": pr,
            "available_capabilities": sorted(set(caps)),
            "capabilities": _capabilities(midi, compact=compact, content_match=content_match),
        }

    @tools.write("Setup and Repair FL Studio Bridge")
    async def fl_setup(
        action: Annotated[
            Literal["check", "fix", "install_bridge", "update_bridge", "self_test"],
            Field(description="'check' (default) diagnoses the install like `flmcp doctor`; 'fix' repairs scripts and the controller assignment; 'install_bridge' copies the bridge scripts and assigns the controller; 'update_bridge' refreshes outdated installed scripts; 'self_test' runs a non-destructive live end-to-end verification of files, MIDI wake, bridge ping, audio capture, Patch Mine, and Piano Roll diagnostics."),
        ] = "check",
        dry_run: Annotated[
            bool,
            Field(description="If True, report what 'fix', 'install_bridge' or 'update_bridge' would change without writing anything. Ignored by 'check' and 'self_test'."),
        ] = False,
        force_while_running: Annotated[
            bool,
            Field(description="'install_bridge' only: write the controller assignment even while FL Studio runs (FL rewrites it on exit, so close FL first when you can). Default False."),
        ] = False,
        test_piano_roll: Annotated[
            bool,
            Field(description="'self_test' only: when True and the bridge is live, also run a read-only Piano Roll export check without modifying any notes. Default False."),
        ] = False,
        test_audio_loopback: Annotated[
            bool,
            Field(description="'self_test' only: when True and FL Studio is running with the [audio] extra, run a short passive FL-only loopback capture to verify live audio and diagnose exclusive ASIO silence or macOS permissions. Default False."),
        ] = False,
        timeout_sec: Annotated[
            float | None,
            Field(description="'self_test' only: optional timeout in seconds for the live bridge ping and Piano Roll check (positive finite float, default 5.0 when omitted)."),
        ] = None,
        index_factory_patches: Annotated[
            bool,
            Field(description="'fix' only: when True (and dry_run=False), also bootstrap FL Studio's factory generator presets into Patch Mine. Default False."),
        ] = False,
        ctx: Context | None = None,
    ) -> dict[str, Any]:
        """Check, repair, install, update or live self-test the fLMCP bridge setup from chat (the JSON counterpart of `flmcp doctor [--fix]`, `flmcp doctor --self-test`, and `flmcp install`).

        `action='check'` is read-only and offline: it returns every link of the chain (scripts,
        MIDI port, controller assignment, FL instances), `issues` with fix hints and `next_steps`.
        `action='self_test'` is a non-destructive live check (pings the running bridge, checks
        loopback capture, Patch Mine, optional read-only Piano Roll trigger when
        `test_piano_roll=True`, and optional passive FL-only audio loopback check when
        `test_audio_loopback=True`) and never modifies FL state or prompts for confirmation. The
        other actions write FL's script folders and (Windows) the controller registry values (with
        `index_factory_patches=True` also bootstrapping factory presets in `'fix'`); pass
        `dry_run=True` to preview them. Clients with elicitation get a confirmation dialog before
        a real write; declining returns `ok=False, cancelled=True` without touching anything. After
        installing or updating, restart FL Studio (or reload MIDI scripts) and call `fl_ping`.
        """
        from .. import setup_service

        if action == "check":
            return await to_thread.run_sync(setup_service.setup_check)
        if action == "self_test":
            st_kwargs: dict[str, Any] = {"test_piano_roll": test_piano_roll}
            if test_audio_loopback:
                st_kwargs["test_audio_loopback"] = True
            if timeout_sec is not None:
                st_kwargs["timeout_sec"] = timeout_sec
            return await to_thread.run_sync(
                partial(setup_service.setup_self_test, **st_kwargs)
            )
        if action == "fix":
            fix_kwargs: dict[str, Any] = {"dry_run": dry_run}
            if index_factory_patches:
                fix_kwargs["index_factory_patches"] = True
            run = partial(setup_service.setup_fix, **fix_kwargs)
        elif action == "install_bridge":
            run = partial(setup_service.setup_install_bridge, dry_run=dry_run,
                          force_while_running=force_while_running)
        elif action == "update_bridge":
            run = partial(setup_service.setup_update_bridge, dry_run=dry_run)
        else:  # Literal validation normally stops this first
            raise ValueError("action must be one of: check, fix, install_bridge, update_bridge, self_test")
        confirmation: str | None = None
        if not dry_run and ctx is not None:
            summary: dict[str, Any] = {"action": action, "force_while_running": force_while_running}
            if action == "fix" and index_factory_patches:
                summary["index_factory_patches"] = True
            decision = await mcp_ux.confirm_or_elicit(
                ctx,
                message=_SETUP_MESSAGES[action],
                summary=summary,
                fallback_approve=True,
            )
            if not decision.get("approved"):
                return {
                    "ok": False,
                    "cancelled": True,
                    "action": action,
                    "confirmation": decision.get("mode"),
                    "hint": "Nothing was changed. Call again with dry_run=True to preview the changes.",
                }
            confirmation = str(decision.get("mode"))
        result = await to_thread.run_sync(run)
        if confirmation == "elicited" and isinstance(result, dict):
            result = {**result, "confirmation": confirmation}
        return result

    @tools.write("Reconnect FL Studio Bridge", idempotent=True)
    def fl_reconnect() -> dict[str, Any]:
        """Reset the controller bridge client connection and return the refreshed health status.

        Use after restarting FL Studio, reloading MIDI scripts, or recovering from a bridge
        timeout; prefer `fl_ping` for a read-only connectivity check without resetting handles.
        Rediscovers external MIDI destinations, keeps the macOS virtual input connected, and re-pings FL Studio.
        returns `online=False` with a setup hint if FL Studio is still unreachable.
        """
        get_client().reconnect()
        return _midi_status(compact=_is_compact_mode(), content_match=_bridge_content_match())

    @tools.read("Get FL Studio Bridge Details")
    def fl_bridge_info() -> dict[str, Any]:
        """Retrieve detailed runtime metadata from the live FL Studio MIDI bridge.

        Returns bridge version, FL Studio version, API version, protocol revision, and
        supported bridge action names. Use `fl_ping` for a quick health check including
        piano-roll script status, or `fl_introspect` to query FL's Python scripting modules.
        Returns `ok=False` with a hint if the MIDI bridge is offline.
        """
        try:
            return get_client().call("meta.info")
        except Exception as e:
            return {"ok": False, "error": str(e),
                    "hint": "MIDI bridge offline. fl_ping shows piano-roll fallback status."}

    @tools.write("Call FL Studio Bridge Action", destructive=True)
    def fl_call_raw(
        action: Annotated[
            str,
            Field(description="Exact dot-separated bridge action name (e.g. 'transport.status', 'mixer.trackInfo')."),
        ],
        params: Annotated[
            dict | None,
            Field(description="Optional JSON object of keyword arguments passed directly to the bridge handler."),
        ] = None,
    ) -> dict[str, Any]:
        """Invoke any low-level FL Studio MIDI bridge action directly with arbitrary parameters.

        Escape hatch for bridge actions not exposed by a dedicated tool or when debugging;
        always prefer typed domain tools (`transport_*`, `mixer_*`, `channel_*`, `plugin_*`)
        for normal workflows and use `fl_batch` to combine multiple actions in one tick.
        Side effects, validation, and undoability depend on the target action; unknown actions
        or offline bridge state raise a tool error.
        """
        _guard_raw_bridge_action(action, params)
        return get_client().call(action, **(params or {}))

    @tools.write("Run Bridge Actions in Order", destructive=True)
    def fl_batch(
        actions: Annotated[
            list[dict[str, Any]],
            Field(description="Ordered list of 1 to 32 bridge actions; each object needs a non-empty 'action' string and optional 'params' dict."),
        ],
    ) -> dict[str, Any]:
        """Execute 1 to 32 ordered FL Studio bridge actions in a single MIDI wake tick.

        Use to group bulk mixer, channel, or pattern edits for much lower latency than
        sequential tool calls; prefer single typed tools for one-off reads or writes, and
        save a checkpoint with `mix_checkpoint_save` or `project_save_undo` before large
        write batches. Actions are validated before dispatch; execution is not transactional,
        so earlier writes stay applied if a later action fails—inspect every item in `results`.
        """
        from ..protocol import MAX_BATCH_ACTIONS
        if not 1 <= len(actions) <= MAX_BATCH_ACTIONS:
            raise ValueError("Expected 1–32 actions")
        batch = []
        for item in actions:
            action, params = item.get("action"), item.get("params", {})
            if not isinstance(action, str) or not action or not isinstance(params, dict):
                raise ValueError("Each item requires an action name and an optional params object")
            _guard_raw_bridge_action(action, params)
            batch.append((action, params))
        return {"results": get_client().call_batch(batch)}

    @tools.read("Inspect FL Studio Scripting API")
    def fl_introspect(
        module: Annotated[
            str | None,
            Field(description="Optional single FL Python module name to inspect (e.g. 'patterns', 'mixer', 'plugins', 'general'). Omit to inspect all modules."),
        ] = None,
        search: Annotated[
            str | None,
            Field(description="Optional case-insensitive substring filter applied to callable function names."),
        ] = None,
        include_docs: Annotated[
            bool,
            Field(description="Include FL Studio's built-in Python docstrings for each callable (significantly larger output). Defaults to False."),
        ] = False,
    ) -> dict[str, Any]:
        """List the Python scripting functions exposed by the currently running FL Studio build.

        Use when checking whether the user's FL Studio version (2024, 2025, or 2026) supports
        a specific scripting API; prefer `fl_bridge_info` to check fLMCP bridge actions.
        Read-only; raises a tool error if the MIDI bridge is offline.
        """
        params: dict[str, Any] = {}
        if module:
            params["modules"] = [module]
        data = get_client().call("meta.introspect", **params)
        needle = (search or "").casefold()
        modules: dict[str, Any] = {}
        for name, info in (data.get("modules") or {}).items():
            items = [c for c in info.get("callables", []) if needle in c["name"].casefold()]
            if needle and not items:
                continue
            modules[name] = ([{"name": c["name"], "doc": c.get("doc", "")} for c in items]
                             if include_docs else [c["name"] for c in items])
        return {
            "fl_version": data.get("fl_version"),
            "api_version": data.get("api_version"),
            "python_version": (data.get("python_version") or "").split(" ")[0],
            "modules": modules,
        }

    @tools.read("List fLMCP Toolsets")
    def fl_list_toolsets() -> dict[str, Any]:
        """List enabled fLMCP toolsets, presets, compact router status, disabled tools, and startup configuration.

        Use to inspect which toolsets or compact domain routers are active before changing
        the exposed surface. Use `fl_search_tools` to find specific action names and parameter
        lists across the full tool catalog, or `fl_enable_toolsets` to load/unload groups
        dynamically at runtime.

        Read-only; runs locally in memory with no FL Studio connection required and never
        mutates project or server state. Returns `{selection, presets, groups, disabled_tools,
        unsupported_tools, enabled_tool_count, configuration}`.
        """
        return describe_toolsets()

    @tools.read("Search fLMCP Tool Catalog")
    def fl_search_tools(
        query: Annotated[
            str,
            Field(description="Producer-friendly keywords matched against tool names, groups, titles, params, enum values, and descriptions across the full catalog. Empty string lists all tools matching `group`."),
        ] = "",
        group: Annotated[
            str | None,
            Field(description="Optional single tool group filter (one of: meta, transport, patterns, channels, mixer, plugins, playlist, arrangement, automation, project, ui, piano_roll, generators, voice, audio). Omit to search all 15 groups."),
        ] = None,
        include_params: Annotated[
            bool,
            Field(description="If True (default), include each matching tool's compact typed `args` schema (`{required, optional}`)."),
        ] = True,
        limit: Annotated[
            int,
            Field(description="Maximum number of matching tools to return (default 6, must be >= 1; e.g. 1..50)."),
        ] = 6,
        full_schema: Annotated[
            bool,
            Field(description="If True (or when `limit <= 2`), return full untruncated `args` schemas and Literal enums; `full_schema=True` also includes Pydantic `param_descriptions`."),
        ] = False,
    ) -> dict[str, Any]:
        """Search all fLMCP tools (including unloaded groups) by keyword or group without expanding full schemas into context.

        Use in `compact` (default) or focused presets (`core`, `lean`, `mix`) to find the exact
        action name, typed `args` schema, and compact `router`/`router_action` target before invoking
        a domain router or activating flat typed tools via `fl_enable_toolsets`. Use
        `fl_list_toolsets` instead to inspect active presets and group counts.

        Read-only; runs locally in memory with FL Studio closed and never modifies state. Raises
        a tool error if `limit < 1` or `group` is unrecognized. Returns `{total_matches,
        returned, compact_active, tools}` where each item includes `name`, `group`, `title`,
        `enabled`, `availability` (`'via_router'`/`'direct'`/`'unloaded'`), `call_now`, `read_only`,
        `destructive`, `summary`, optional compact `args` (`{required, optional}` plus
        `param_descriptions` when `full_schema=True`), and (when compact is active) `router` +
        `router_action`.
        """
        if search_tools is None:
            return {"ok": False, "error": "Tool catalog search is unavailable in this registration context"}
        return search_tools(
            query=query,
            group=group,
            include_params=include_params,
            limit=limit,
            full_schema=full_schema,
        )

    @tools.write("Enable or Disable Toolsets Dynamically", idempotent=True)
    async def fl_enable_toolsets(
        ctx: Context,
        enable: Annotated[
            list[str] | None,
            Field(description="Optional list of tool group names (e.g. `['mixer', 'piano_roll']`), presets (`'compact'`, `'mix'`, `'lean'`, `'core'`, `'all'`), or exact tool names to register on this live session."),
        ] = None,
        disable: Annotated[
            list[str] | None,
            Field(description="Optional list of tool group names, presets (including `'compact'`), or exact tool names to unregister from this session. Core discovery tools (`fl_ping`, `fl_list_toolsets`, `fl_search_tools`, `fl_enable_toolsets`) always remain enabled."),
        ] = None,
    ) -> dict[str, Any]:
        """Add or remove fLMCP tool groups, presets, or individual tools dynamically on the live session and emit `tools/list_changed`.

        Use when you want full individually-typed tool schemas for a specific domain instead of
        calling the default compact routers (`fl_mixer`, `fl_piano_roll`, etc.), or to unload
        groups to save context tokens. Use `fl_list_toolsets` to inspect active groups and
        `fl_search_tools` to look up exact tool names first.

        Mutates only this MCP server session's registered tool surface (idempotent for already
        enabled/disabled targets; never alters FL Studio project state or files). Respects
        `FLMCP_DISABLE_TOOLS` exclusions and protects core discovery tools from removal. Raises
        a tool error if both `enable` and `disable` are empty or contain an unknown name; returns
        `{ok, added, removed, changed, enabled_tool_count, notified}`.
        """
        if manage_toolsets is None:
            return {"ok": False, "error": "Dynamic toolset management is unavailable in this registration context"}
        outcome = manage_toolsets(enable=enable, disable=disable)
        if outcome.get("changed"):
            try:
                await ctx.notify_tools_changed()
                outcome["notified"] = True
            except Exception:
                outcome["notified"] = False
        else:
            outcome["notified"] = False
        return outcome

    @tools.read("Read Session Action History")
    def fl_history(
        limit: Annotated[
            int,
            Field(description="Maximum number of recent mutating tool calls to return, newest first (default 25, >= 1)."),
        ] = 25,
        include_failed: Annotated[
            bool,
            Field(description="If True (default), include failed write calls alongside successful edits."),
        ] = True,
        include_rolled_back: Annotated[
            bool,
            Field(description="If True (default), include entries already reverted via `fl_rollback`."),
        ] = True,
        tool_prefix: Annotated[
            str | None,
            Field(description="Optional case-insensitive tool name prefix filter (e.g. 'mixer_', 'channel_', 'piano_roll_')."),
        ] = None,
    ) -> dict[str, Any]:
        """List recent mutating fLMCP tool calls in the current server session with their rollback strategy (`checkpoint`, `inverse`, `fl_undo`, or `manual`).

        Complements FL Studio's opaque native `project_undo_history` (which does not expose
        per-step entry names). Use before `fl_rollback` to inspect exact `id` numbers,
        arguments, automatic checkpoint names, and failure details. Runs locally in memory.
        """
        return active_journal.history(
            limit=limit,
            include_failed=include_failed,
            include_rolled_back=include_rolled_back,
            tool_prefix=tool_prefix,
        )

    @tools.write("Roll Back Recent Session Actions", destructive=True)
    async def fl_rollback(
        steps: Annotated[
            int | None,
            Field(description="Number of most recent active successful mutating actions to roll back (default 1 when `entry_id` is omitted; >= 1)."),
        ] = None,
        entry_id: Annotated[
            int | None,
            Field(description="Optional journal entry `id` from `fl_history` to roll back down to (inclusive). Mutually exclusive with `steps`."),
        ] = None,
        allow_fl_undo: Annotated[
            bool,
            Field(description="If True (default), allow stepping FL Studio's native `project.undo` for `fl_undo` entries once `allow_global_undo=True` is also set; False always skips `fl_undo` entries."),
        ] = True,
        allow_global_undo: Annotated[
            bool,
            Field(description="Explicit opt-in required before invoking FL Studio's unscoped global `project.undo` (default False, because global Undo can also revert manual edits you made in FL after the tool call). Scoped mix checkpoints and deterministic inverse actions run without this flag."),
        ] = False,
        allow_prior_session: Annotated[
            bool,
            Field(description="Explicit opt-in required before rolling back persisted journal entries loaded from an earlier server session (default False, preventing accidental edits if a different FL project is now open)."),
        ] = False,
        skip_blocked: Annotated[
            bool,
            Field(description="If False (default), stop at the first blocked/non-actionable entry so older rollbacks never run underneath a newer un-reverted edit; True skips blocked entries and continues."),
        ] = False,
        dry_run: Annotated[
            bool,
            Field(description="If True (default), preview the rollback plan and strategy per entry without touching FL Studio; set False to execute."),
        ] = True,
        ctx: Context | None = None,
    ) -> dict[str, Any]:
        """Preview or undo recent mutating fLMCP tool calls in reverse order using saved mix checkpoints, exact inverse actions, or FL Studio's native undo stack.

        Always inspect the `dry_run=True` preview first (or call `fl_history`). Entries with an
        automatic mix checkpoint restore via verified `mix_checkpoint_restore`; added FX effects
        bypass their slot; other FL edits invoke `project.undo` only when `allow_global_undo=True`
        is passed (protecting manual FL edits). Persisted entries from a prior server session
        require `allow_prior_session=True`. By default rollback stops at the first blocked entry
        (`skip_blocked=False`) to avoid out-of-order state restoration. Manual/external actions
        (file exports, saves, playback) are flagged rather than guessed. When an executing
        rollback reaches a global-undo step without `allow_global_undo`, clients with
        elicitation are asked to confirm FL's global Undo; otherwise (or when declined) the
        step stays blocked exactly as without the dialog.
        """
        options: dict[str, Any] = {
            "steps": steps,
            "entry_id": entry_id,
            "dry_run": dry_run,
            "allow_fl_undo": allow_fl_undo,
            "allow_global_undo": allow_global_undo,
            "allow_prior_session": allow_prior_session,
            "skip_blocked": skip_blocked,
        }
        if dry_run or allow_global_undo or not allow_fl_undo or ctx is None:
            return await to_thread.run_sync(partial(active_journal.rollback, **options))
        plan = await to_thread.run_sync(partial(active_journal.rollback, **{**options, "dry_run": True}))
        gated = _global_undo_gated(plan.get("plan") or [], skip_blocked=skip_blocked)
        if not gated:
            return await to_thread.run_sync(partial(active_journal.rollback, **options))
        names = ", ".join(f"#{step.get('id')} {step.get('tool')}" for step in gated)
        decision = await mcp_ux.confirm_or_elicit(
            ctx,
            message=(
                f"Rolling back {names} needs FL Studio's global Undo, which can also revert "
                "edits you made in FL after that call. Run global Undo?"
            ),
            summary={"global_undo_entries": [step.get("id") for step in gated]},
            fallback_approve=False,
        )
        if decision.get("approved") and decision.get("mode") == "elicited":
            result = await to_thread.run_sync(
                partial(active_journal.rollback, **{**options, "allow_global_undo": True}))
            return {**result, "global_undo_confirmation": "elicited"}
        result = await to_thread.run_sync(partial(active_journal.rollback, **options))
        mode = decision.get("mode")
        if mode in ("decline", "cancel", "unconfirmed"):
            result = {**result, "global_undo_confirmation": mode}
        return result

    @tools.read("Session Console State", meta=session_console.console_tool_meta())
    def fl_session_console(
        project_path: Annotated[
            str | None,
            Field(description="Saved `.flp` path to show (version timeline + sidecar memory). None uses the live FL project when it can be resolved, otherwise only bridge and journal state."),
        ] = None,
        project_name: Annotated[
            str | None,
            Field(description="Project name for an unsaved project's memory (stored in the bridge folder). Ignored when `project_path` resolves memory."),
        ] = None,
        include_html: Annotated[
            bool,
            Field(description="If True, also return the self-contained Session Console HTML page (about 115 KB) prefilled with this state. Default False."),
        ] = False,
    ) -> dict[str, Any]:
        """Collect the state the fLMCP Session Console (MCP App `ui://flmcp/session-console`) renders: project, version timeline, project memory, recent tool journal and console tool names.

        Read-only and never raises when FL Studio is offline (`bridge.connected=False`). Hosts
        with MCP Apps support render this state in the console; others can read the JSON.
        `energy` (section loudness curve) and `meters` (integrated LUFS, true peak dBTP,
        stereo correlation) appear once `mixer_analyze_sections`, `mixer_listen`,
        `audio_loudness_report` or `audio_capture_live` has measured audio in this server
        session. `morph` names the two newest patch snapshots of one plugin and that
        plugin's `index`/`slot`/`location`. `ab_audio` holds the latest A/B audio pair,
        `takes` the variation takes (with Keep/Discard via `fl_take_keep`/`fl_take_discard`)
        and `jobs` the newest background jobs (cancel via `fl_job_cancel`).
        """
        project_path = _guard_optional_path(project_path, mode="read", purpose="project")
        from .. import project_memory
        from .project import get_tx_manager

        notes: list[str] = []
        client = get_client()
        try:
            connected = bool(client.is_connected())
        except Exception:  # noqa: BLE001 - offline is a normal state here
            connected = False
        live: dict[str, Any] | None = None
        if connected:
            live = _fetch_live_console_metadata(client, notes)
        if project_path is None and connected:
            try:
                from .. import fl_windows, flp_transaction

                title_fn = getattr(fl_windows, "fl_main_window_title", None)
                title = title_fn() if callable(title_fn) else None
                if title:
                    resolved = flp_transaction.resolve_live_project_path(window_title=str(title))
                    if resolved.get("ok"):
                        project_path = resolved["path"]
            except Exception as exc:  # noqa: BLE001
                notes.append(f"live project path lookup failed: {exc}")

        memory: dict[str, Any] | None = None
        memory_file_exists = False
        try:
            mem_path = project_memory.memory_path(project_path, project_name=project_name)
            memory_file_exists = bool(mem_path.is_file())
            memory = project_memory.load_memory(project_path, project_name=project_name)
        except Exception as exc:  # noqa: BLE001
            notes.append(f"project memory unavailable: {exc}")

        listing: dict[str, Any] | None = None
        if project_path:
            try:
                listing = get_tx_manager().list_versions(project_path)
            except Exception as exc:  # noqa: BLE001
                notes.append(f"version history unavailable: {exc}")

        sync_info: dict[str, Any] | None = None
        if project_path:
            try:
                from .. import project_sync

                raw_unsaved = live.get("has_unsaved_changes") if isinstance(live, dict) else None
                sync_info = project_sync.get_sync_status(
                    project_path,
                    fl_running=True if connected else None,
                    has_unsaved_edits=raw_unsaved if isinstance(raw_unsaved, bool) else None,
                )
                session_console.record_sync_state(sync_info)
            except Exception as exc:  # noqa: BLE001 - live sync status is best effort
                notes.append(f"project sync status unavailable: {exc}")

        history = active_journal.history(limit=25)
        active_routers: set[str] | None = None
        try:
            groups_map = describe_toolsets().get("groups") or {}
            compact_group = groups_map.get("compact")
            if isinstance(compact_group, dict) and isinstance(
                compact_group.get("enabled_tools"), (list, tuple, set)
            ):
                active_routers = {str(name) for name in compact_group["enabled_tools"]}
                compact = bool(active_routers)
            else:
                compact = "compact" in groups_map
        except Exception:  # noqa: BLE001
            compact = True
        morph: dict[str, Any] | None = None
        try:
            morph = _console_morph()
        except Exception as exc:  # noqa: BLE001 - the console still works without the morph pair
            notes.append(f"patch snapshots unavailable: {exc}")

        tool_names = console_tool_names(compact, active_routers=active_routers)
        tool_actions = console_tool_actions(compact, active_routers=active_routers)
        state: dict[str, Any] = {
            "ok": True,
            "resource_uri": session_console.CONSOLE_RESOURCE_URI,
            "project": _console_project(project_path, project_name, memory, live),
            "bridge": {"connected": connected, "status": "online" if connected else "offline"},
            "memory_summary": _console_memory_summary(memory, file_exists=memory_file_exists),
            "versions": _console_versions(listing),
            "head": (listing or {}).get("head"),
            "journal": _console_journal(history),
            "tools": tool_names,
            "tool_actions": tool_actions,
        }
        if morph is not None:
            state["morph"] = morph
        # Readings the analysis tools cached this session: the energy curve and the three gauges.
        telemetry = session_console.latest_telemetry()
        for key in ("energy", "meters", "ab_audio"):
            if telemetry.get(key):
                state[key] = telemetry[key]
        if connected and isinstance(live, dict):
            is_playing = bool(live.get("is_playing", False))
            transport_state: dict[str, Any] = {
                "playing": is_playing,
                "recording": bool(live.get("is_recording", False)),
                "bpm": state["project"].get("bpm"),
            }
            bar_val = live.get("bar") if live.get("bar") is not None else live.get("song_pos_bars")
            if bar_val is not None:
                transport_state["bar"] = bar_val
            if live.get("song_pos_bars") is not None:
                transport_state["song_pos_bars"] = live["song_pos_bars"]
            for k in ("song_pos", "position"):
                if live.get(k) is not None:
                    transport_state[k] = live[k]
            raw_time = live.get("time_str")
            if isinstance(raw_time, str) and raw_time.strip():
                transport_state["time_str"] = raw_time.strip()
            state["transport"] = transport_state

            live_pl = _linear_peak_to_dbfs(live.get("peak_l"), allow_silent_floor=is_playing)
            live_pr = _linear_peak_to_dbfs(live.get("peak_r"), allow_silent_floor=is_playing)
            if live_pl is not None or live_pr is not None:
                meters_copy = dict(state.get("meters") or {
                    "lufs_integrated": None,
                    "true_peak_db": None,
                    "correlation": None,
                })
                if live_pl is not None:
                    meters_copy["peak_l"] = live_pl
                if live_pr is not None:
                    meters_copy["peak_r"] = live_pr
                state["meters"] = meters_copy
        if sync_info is not None:
            state["sync"] = sync_info
        elif telemetry.get("sync"):
            state["sync"] = telemetry["sync"]
        try:
            takes = _sync_console_takes()
        except Exception as exc:  # noqa: BLE001 - takes are a nicety
            notes.append(f"takes unavailable: {exc}")
            takes = telemetry.get("takes")
        if takes is not None:
            state["takes"] = takes
        try:
            state["jobs"] = _console_jobs()
        except Exception as exc:  # noqa: BLE001
            notes.append(f"background jobs unavailable: {exc}")
            state["jobs"] = []
        if notes:
            state["notes"] = notes
        if include_html:
            state["html"] = session_console.build_console_html(state)
        return state

    @tools.read("List Background Jobs")
    def fl_job_list(
        include_finished: Annotated[
            bool,
            Field(description="If True (default), include completed, failed and cancelled jobs; False lists only queued and running ones."),
        ] = True,
        limit: Annotated[
            int,
            Field(description="Maximum number of jobs to return, newest first (default 20, 1..200).", ge=1, le=200),
        ] = 20,
    ) -> dict[str, Any]:
        """List this server session's background jobs (long renders, stem separations, analyses), newest first.

        Each job has `job_id`, `kind`, `label`, `status` (`queued`, `running`, `completed`,
        `failed`, `cancelled`), `progress` 0..1, `message`, `elapsed_sec` and `done`; results
        are omitted (use `fl_job_status` or `fl_job_result`). Runs locally, never touches FL.
        """
        from .. import job_manager

        mgr = job_manager.get_job_manager()
        jobs = mgr.list_jobs(include_finished=include_finished, limit=limit)
        return {
            "ok": True,
            "count": len(jobs),
            # Every queued/running job, not just those inside the `limit` window.
            "active_count": mgr.active_count(),
            "jobs": jobs,
        }

    @tools.read("Get Background Job Status")
    def fl_job_status(
        job_id: Annotated[str, Field(description="Job id returned by the tool that started the job, or from `fl_job_list`.")],
    ) -> dict[str, Any]:
        """Return one background job's snapshot without waiting: status, progress 0..1, message, elapsed time, and the `result` (once completed) or `error`.

        Use `fl_job_result` to wait for completion. Raises a tool error for an unknown `job_id`.
        """
        from .. import job_manager

        return {"ok": True, "job": job_manager.get_job_manager().status(job_id)}

    @tools.write("Cancel Background Job", idempotent=True)
    def fl_job_cancel(
        job_id: Annotated[str, Field(description="Job id to cancel (from `fl_job_list`).")],
    ) -> dict[str, Any]:
        """Request cancellation of a queued or running background job.

        A queued job is cancelled at once; a running job stops at its next checkpoint (its
        cancel hooks, e.g. stopping a capture, run immediately). Returns `ok=False` with a
        `reason` if the job had already finished, plus the refreshed `jobs` list for the
        Session Console. Raises a tool error for an unknown `job_id`.
        """
        from .. import job_manager

        mgr = job_manager.get_job_manager()
        job = mgr.cancel(job_id)
        out: dict[str, Any] = {
            "ok": bool(job.get("ok")),
            "job": job,
            "jobs": mgr.list_jobs(include_finished=True, limit=15),
        }
        if not job.get("ok") and job.get("reason"):
            out["reason"] = job["reason"]
        return out

    @tools.read("Wait for Background Job Result")
    async def fl_job_result(
        job_id: Annotated[str, Field(description="Job id to wait for (from `fl_job_list`).")],
        wait_sec: Annotated[
            float,
            Field(description="Seconds to wait for the job to finish before returning its current snapshot (default 0 = no wait; capped at 600).", ge=0.0, le=600.0),
        ] = 0.0,
    ) -> dict[str, Any]:
        """Wait up to `wait_sec` for a background job, then return its snapshot with `result` (when completed) or `error`.

        Waits on a worker thread, so other tools keep running meanwhile. Check `job.done`:
        False means the wait timed out and the job is still running. Raises a tool error for
        an unknown `job_id`.
        """
        from .. import job_manager

        mgr = job_manager.get_job_manager()
        # Wait in short chunks: a worker thread blocked for the whole wait would keep
        # running (and hold a thread-pool slot) after the client cancelled the call.
        deadline = time.monotonic() + min(job_manager.MAX_WAIT_SEC, max(0.0, float(wait_sec)))
        job = await to_thread.run_sync(mgr.result, job_id, 0.0)
        while not job.get("done"):
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                break
            job = await to_thread.run_sync(mgr.result, job_id, min(_JOB_WAIT_CHUNK_SEC, remaining))
        return {"ok": True, "done": bool(job.get("done")), "job": job}

    @tools.read("List Variation Takes")
    def fl_take_list(
        batch_id: Annotated[
            str | None,
            Field(description="Optional batch id to list (from a variations tool's result). None lists every batch, newest first."),
        ] = None,
        include_resolved: Annotated[
            bool,
            Field(description="If True, also list kept and discarded takes; default False lists only pending takes."),
        ] = False,
    ) -> dict[str, Any]:
        """List the variation takes generated this session (compose or plugin-patch batches) with their status.

        Each take has `take_id`, `batch_id`, `kind`, 1-based `index`, `label`, `status`
        (`pending`, `kept`, `discarded`) and, depending on its kind, `pattern_index` or
        `snapshot_name`. Resolve takes with `fl_take_keep` / `fl_take_discard`. Runs locally;
        raises a tool error for an unknown `batch_id`.
        """
        from .. import variations

        takes = variations.get_takes_store().list_takes(batch_id=batch_id, include_resolved=include_resolved)
        return {"ok": True, "count": len(takes), "takes": takes}

    @tools.write("Keep Variation Take", destructive=True)
    def fl_take_keep(
        take_id: Annotated[str, Field(description="Take id to keep (from `fl_take_list` or a variations result), e.g. 'a1b2c3d4e5-2'.")],
        discard_others: Annotated[
            bool,
            Field(description="If True (default), discard the batch's other pending takes (and clear the patterns generated for them)."),
        ] = True,
        flp_path: Annotated[
            str | None,
            Field(description="Optional saved `.flp` path whose project memory logs the decision (and target `.flp` when `commit_to_flp=True`); None uses the unsaved-project memory."),
        ] = None,
        commit_to_flp: Annotated[
            bool,
            Field(description="If True and `flp_path` is provided for a compose take containing `notes`, commit the kept take into `flp_path` as a new versioned pattern via `FlpTransactionManager` and record `project_sync` disk commit (works offline with FL closed). Default False."),
        ] = False,
        target_channel: Annotated[
            int | None,
            Field(description="Optional 0-based channel index in `flp_path` for committed compose take notes when `commit_to_flp=True`. Defaults to the take's channel or 0."),
        ] = None,
    ) -> dict[str, Any]:
        """Keep one variation take and apply it in FL Studio when the bridge answers, or commit a compose take offline to a saved `.flp`.

        A compose take's pattern is selected; a plugin take's patch snapshot is restored onto
        its plugin. With `discard_others`, sibling pending takes are then discarded and their
        generated patterns cleared; they stay untouched when FL or the `.flp` commit did not
        take the kept one, and calling this again finishes the job. With `commit_to_flp=True`
        and a saved `flp_path`, a compose take's notes are committed into a new versioned
        pattern via `FlpTransactionManager` (even when FL Studio is closed), unless FL is
        connected and refused the take. The decision is logged in project memory. FL problems never undo the keep: they are listed in `bridge_errors`
        with `fl_applied=False`. Returns the kept `take`, `discarded` ids, `fl_applied`,
        optional `flp_committed`/`flp_commit`, and refreshed `takes` for the Session Console.
        Raises a tool error for an unknown or already discarded take.
        """
        if commit_to_flp:
            if flp_path is None or not str(flp_path).strip():
                raise ValueError("commit_to_flp=True requires `flp_path` (path to an existing saved .flp file)")
            guarded_flp = path_guard.guard_path(flp_path, mode="write", purpose="project", allow_missing=False)
            flp_path = str(guarded_flp)
            if target_channel is not None and (
                isinstance(target_channel, bool) or not isinstance(target_channel, int) or target_channel < 0
            ):
                raise ValueError("target_channel must be a non-negative integer")
        else:
            flp_path = _guard_optional_path(flp_path, mode="write", purpose="project memory")
        from .. import variations

        bridge = _live_bridge()
        flp_commit: dict[str, Any] = {}

        def commit(take: dict[str, Any], kind: str) -> bool:
            if kind == "compose" and isinstance(take.get("notes"), list) and take["notes"]:
                flp_commit.update(_commit_compose_take_to_flp(take, str(flp_path), target_channel=target_channel))
            else:
                flp_commit.update(ok=False, error="Only compose takes containing notes can be committed to an .flp")
            return bool(flp_commit.get("ok"))

        result = variations.get_takes_store().keep_take(
            take_id, call_bridge=bridge, discard_others=discard_others, flp_path=flp_path,
            before_discard=commit if commit_to_flp else None,
        )
        bridge_errors = list(result.get("bridge_errors") or [])
        ownership_mismatch = bool(result.get("ownership_mismatch"))
        fl_applied = bool(result.get("applied")) and not bridge_errors and not ownership_mismatch
        out: dict[str, Any] = {
            **result,
            "ok": True,
            "fl_applied": fl_applied,
            "bridge_errors": bridge_errors,
        }
        flp_committed = False
        if commit_to_flp:
            if not flp_commit:
                flp_commit.update(ok=False, error="Not committed, because FL Studio did not take the kept take first "
                                                  "(see bridge_errors). Keep it again to commit it.")
            flp_committed = bool(flp_commit.get("ok"))
            out["flp_committed"] = flp_committed
            out["flp_commit"] = flp_commit
        if flp_committed:
            fc = out["flp_commit"]
            out["hint"] = (
                f"Committed kept take to '{Path(flp_path).name}' as Pattern {fc['pattern_index']} "
                f"(version {fc.get('version_id')}). Reopen or reload the project in FL Studio to audition."
            )
        elif ownership_mismatch:
            out["hint"] = (
                "The take is resolved in the takes store, but live FL Studio patterns/plugins were NOT "
                "cleared or modified because this persisted take's project ownership could not be verified "
                "against the currently open FL Studio project. Open the matching project (or inspect "
                "patterns manually) before clearing patterns."
            )
        elif bridge is None:
            if not bridge_errors:
                bridge_errors.append("FL Studio bridge offline")
                out["bridge_errors"] = bridge_errors
            out["hint"] = _BRIDGE_UNAVAILABLE_HINT
        elif bridge_errors:
            out["hint"] = ("The take is kept, but FL Studio did not apply all of it (see bridge_errors). Keep it "
                           "again once fl_ping answers. The other takes are discarded only after this one is in place.")
        elif not fl_applied:
            out["hint"] = (
                "The take is kept in the takes store, but had no live FL pattern/snapshot target to apply. "
                "Pass `flp_path` and `commit_to_flp=True` to commit a compose take into a saved .flp offline."
            )
        out["takes"] = _sync_console_takes() or []
        return out

    @tools.write("Discard Variation Take", destructive=True)
    def fl_take_discard(
        take_id: Annotated[str, Field(description="Take id to discard (from `fl_take_list` or a variations result).")],
    ) -> dict[str, Any]:
        """Discard one variation take and clear the pattern the variations engine generated for it (when the bridge answers).

        The kept take can't be discarded (keep another take first). FL problems are listed
        in `bridge_errors` with `fl_applied=False`; the take stays discarded. Returns the
        `take`, `cleared_pattern` and the refreshed `takes` for the Session Console. Raises a
        tool error for an unknown take.
        """
        from .. import variations

        bridge = _live_bridge()
        result = variations.get_takes_store().discard_take(take_id, call_bridge=bridge)
        bridge_errors = list(result.get("bridge_errors") or [])
        ownership_mismatch = bool(result.get("ownership_mismatch"))
        fl_applied = (result.get("cleared_pattern") is not None) and not bridge_errors and not ownership_mismatch
        out: dict[str, Any] = {
            **result,
            "ok": True,
            "fl_applied": fl_applied,
            "bridge_errors": bridge_errors,
        }
        if ownership_mismatch:
            out["hint"] = (
                "The take is marked discarded in the takes store, but its live FL Studio pattern was NOT "
                "cleared because this persisted take's project ownership could not be verified against "
                "the currently open FL Studio project."
            )
        elif bridge is None:
            if not bridge_errors:
                bridge_errors.append("FL Studio bridge offline")
                out["bridge_errors"] = bridge_errors
            out["hint"] = _BRIDGE_UNAVAILABLE_HINT
        elif bridge_errors:
            out["hint"] = ("The take is discarded, but FL Studio did not clear its pattern. Check "
                           "fl_ping, then clear the pattern by hand.")
        out["takes"] = _sync_console_takes() or []
        return out

    @tools.read("Run FLBench Suite")
    def fl_run_benchmark(
        categories: Annotated[
            list[str] | None,
            Field(description="Optional FLBench categories to run: 'discovery', 'composition', 'flp_compiler', 'stems_remix', 'mixing_audio', 'sound_design', 'sample_library', 'reliability', 'v1_compiler', 'v1_production', 'v11_binary', 'v11_studio', 'v11_ux_platform', 'v12_hardening', 'v13_masterpiece', 'v20_preview', 'v20_convergence', 'v20_audio_ai', 'v20_platform', 'v20_ux_bench'. None runs all."),
        ] = None,
        task_ids: Annotated[
            list[str] | None,
            Field(description="Optional exact task ids to run (e.g. 'discovery.compact_budget'); when `categories` is also given a task must match both."),
        ] = None,
        include_markdown: Annotated[
            bool,
            Field(description="If True, also return a README-ready Markdown scorecard under `markdown`. Default False."),
        ] = False,
    ) -> dict[str, Any]:
        """Run the offline FLBench producer benchmark (100 tasks across 20 categories: discovery, composition, FLP compiling, stems, mixing, sound design, samples, reliability, v1_compiler, v1_production, v11_binary, v11_studio, v11_ux_platform, v12_hardening, v13_masterpiece, v20_preview, v20_convergence, v20_audio_ai, v20_platform, v20_ux_bench) and return a pass/fail scorecard.

        Needs no FL Studio and writes only to temporary folders. Takes a few seconds to a
        minute depending on the selection. Returns `{ok, passed, total, pass_rate, by_category, results}`.
        """
        from .. import flbench

        return _run_flbench_isolated(flbench, categories, task_ids, include_markdown)


def _run_flbench_isolated(
    flbench: Any,
    categories: list[str] | None,
    task_ids: list[str] | None,
    include_markdown: bool,
) -> dict[str, Any]:
    """Run FLBench in a child process and return its JSON report.

    FLBench sandboxes itself by overriding `FLMCP_*` variables and patching module globals
    (`get_client`, `mix_session.restore`...). A child process keeps all of that out of the
    live server, even while another tool call runs on a worker thread.
    """
    import json
    import os
    import subprocess
    import sys
    from pathlib import Path

    # Fail fast on bad filters, before spawning anything.
    if categories:
        unknown = sorted(set(categories) - set(flbench.CATEGORIES))
        if unknown:
            raise ValueError(f"Unknown categories {unknown}; choose from {list(flbench.CATEGORIES)}")
    if task_ids:
        unknown = sorted(set(task_ids) - {t.id for t in flbench.BENCHMARK_TASKS})
        if unknown:
            raise ValueError(f"Unknown task ids {unknown}")

    cmd = [sys.executable, "-m", "fl_studio_mcp.flbench", "--json"]
    for cat in categories or ():
        cmd += ["--category", cat]
    for tid in task_ids or ():
        cmd += ["--task", tid]
    env = dict(os.environ)
    import fl_studio_mcp as _pkg

    src = str(Path(_pkg.__file__).resolve().parents[1])  # make the same package importable
    env["PYTHONPATH"] = os.pathsep.join(p for p in (src, env.get("PYTHONPATH", "")) if p)
    env["PYTHONIOENCODING"] = "utf-8"
    try:
        proc = subprocess.run(
            cmd, capture_output=True, text=True, encoding="utf-8", errors="replace",
            timeout=300, env=env, stdin=subprocess.DEVNULL,
        )
    except subprocess.TimeoutExpired:
        return {"ok": False, "error": "FLBench timed out after 300 s",
                "hint": "Run fewer `categories` or `task_ids`."}
    lines = [ln for ln in proc.stdout.splitlines() if ln.strip()]
    report: dict[str, Any] | None = None
    if lines:
        try:
            report = json.loads(lines[-1])
        except ValueError:
            report = None
    if proc.returncode != 0 or not isinstance(report, dict):
        err = [ln for ln in proc.stderr.splitlines() if ln.strip()]
        message = err[-1].removeprefix("error: ") if err else f"exit status {proc.returncode}"
        if proc.returncode == 2:
            raise ValueError(message)
        raise RuntimeError(f"FLBench child process failed: {message}")
    if include_markdown:
        report = {**report, "markdown": flbench.format_markdown_report(report)}
    return report
