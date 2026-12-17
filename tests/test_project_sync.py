"""Tests for the Two-Worlds Live <-> Offline Project Sync Engine (`project_sync.py`)
and Session Console sync state helpers (`session_console.record_sync_state`)."""

from __future__ import annotations

import hashlib
import json
import math
import os
import re
import threading
import time
from pathlib import Path
from typing import Any

import pytest

from fl_studio_mcp import fl_windows, project_sync, session_console, state_store


@pytest.fixture(autouse=True)
def _isolated_sync_env(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """Keep every test isolated from the user's real ~/.flmcp/state directory."""
    fake_home = tmp_path / "isolated_home"
    fake_home.mkdir(exist_ok=True)
    monkeypatch.setenv("HOME", str(fake_home))
    monkeypatch.setenv("USERPROFILE", str(fake_home))
    monkeypatch.delenv(state_store.STATE_DIR_ENV, raising=False)
    monkeypatch.delenv(state_store.PERSIST_STATE_ENV, raising=False)
    monkeypatch.delenv("FLMCP_ALLOWED_DIRS", raising=False)
    project_sync.reset_sync_tracker()
    session_console.clear_telemetry()
    yield
    project_sync.reset_sync_tracker()
    session_console.clear_telemetry()
    # Zero leak guard: nothing should ever be written to ~/.flmcp/state in tests.
    assert not (fake_home / ".flmcp").exists(), "Test leaked files into ~/.flmcp!"


def _write_flp(path: Path, body: bytes = b"FLhd-v1") -> Path:
    path.write_bytes(body)
    return path


_REQUIRED_STATUS_KEYS = {
    "ok",
    "state",
    "project_path",
    "project_name",
    "fl_running",
    "fl_title",
    "disk_sha256",
    "live_sha256",
    "disk_version_id",
    "live_version_id",
    "commit_summary",
    "can_auto_reopen",
    "needs_reload",
    "safe_to_edit_offline",
    "safe_to_render_cli",
    "hint",
    "reload_guidance",
}


# ---------------------------------------------------------------------------
# Fingerprinting & path_guard
# ---------------------------------------------------------------------------


def test_file_fingerprint_existing_missing_and_path_guard(tmp_path: Path) -> None:
    missing = tmp_path / "NotYet.flp"
    fp_missing = project_sync.file_fingerprint(missing)
    assert fp_missing["exists"] is False
    assert fp_missing["sha256"] is None
    assert fp_missing["size"] is None
    assert fp_missing["mtime_ns"] is None

    flp = _write_flp(tmp_path / "Beat.flp", b"FLhd\x06\x00\x00\x00demo")
    fp = project_sync.file_fingerprint(flp)
    assert fp["exists"] is True
    assert fp["sha256"] == hashlib.sha256(b"FLhd\x06\x00\x00\x00demo").hexdigest()
    assert fp["size"] == len(b"FLhd\x06\x00\x00\x00demo")
    assert isinstance(fp["mtime_ns"], int) and fp["mtime_ns"] > 0

    with pytest.raises(ValueError):
        project_sync.file_fingerprint("bad\x00path.flp")
    with pytest.raises(ValueError):
        project_sync.file_fingerprint(Path.home() / ".ssh" / "id_rsa")


# ---------------------------------------------------------------------------
# All 6 sync states
# ---------------------------------------------------------------------------


def test_sync_state_missing(tmp_path: Path) -> None:
    tracker = project_sync.ProjectSyncTracker()
    flp = tmp_path / "Missing.flp"
    status = tracker.get_sync_status(flp, fl_running=True, fl_title="Missing.flp - FL Studio 2026")
    assert _REQUIRED_STATUS_KEYS <= set(status)
    assert status["ok"] is True
    assert status["state"] == "missing"
    assert status["disk_sha256"] is None
    assert status["needs_reload"] is False
    assert status["can_auto_reopen"] is False
    assert status["safe_to_edit_offline"] is False
    assert status["safe_to_render_cli"] is False


def test_sync_state_fl_closed(tmp_path: Path) -> None:
    tracker = project_sync.ProjectSyncTracker()
    flp = _write_flp(tmp_path / "Closed.flp", b"v1")
    status = tracker.get_sync_status(flp, fl_running=False)
    assert _REQUIRED_STATUS_KEYS <= set(status)
    assert status["ok"] is True
    assert status["state"] == "fl_closed"
    assert status["fl_running"] is False
    assert status["fl_title"] is None
    assert status["can_auto_reopen"] is True
    assert status["needs_reload"] is False
    assert status["safe_to_edit_offline"] is True
    assert status["safe_to_render_cli"] is True
    assert isinstance(status["reload_guidance"], dict)


@pytest.mark.parametrize(
    "title",
    [
        "OtherTrack.flp - FL Studio 2026",
        "FL Studio 2026 - AnotherBeat.flp",
        "Untitled - FL Studio 2026",
        "FL Studio 2026",
    ],
)
def test_sync_state_different_project(tmp_path: Path, title: str) -> None:
    tracker = project_sync.ProjectSyncTracker()
    flp = _write_flp(tmp_path / "MyBeat.flp", b"v1")
    status = tracker.get_sync_status(flp, fl_running=True, fl_title=title)
    assert _REQUIRED_STATUS_KEYS <= set(status)
    assert status["state"] == "different_project"
    assert status["fl_running"] is True
    assert status["fl_title"] == title
    assert status["needs_reload"] is False
    assert status["safe_to_edit_offline"] is True
    assert status["safe_to_render_cli"] is False


@pytest.mark.parametrize(
    "dirty_title",
    [
        "MyBeat.flp* - FL Studio 2026",
        "MyBeat.flp - FL Studio 2026*",
        "FL Studio 2026 - MyBeat.flp*",
        "MyBeat.flp (unsaved) - FL Studio 2026",
        "MyBeat [modified] - FL Studio 2026",
    ],
)
def test_sync_state_fl_dirty(tmp_path: Path, dirty_title: str) -> None:
    tracker = project_sync.ProjectSyncTracker()
    flp = _write_flp(tmp_path / "MyBeat.flp", b"v1")
    tracker.record_live_baseline(flp, version_id="v0001", fl_title="MyBeat.flp - FL Studio 2026")

    status = tracker.get_sync_status(flp, fl_running=True, fl_title=dirty_title)
    assert _REQUIRED_STATUS_KEYS <= set(status)
    assert status["state"] == "fl_dirty"
    assert status["disk_sha256"] == status["live_sha256"]
    assert status["needs_reload"] is False
    assert status["safe_to_edit_offline"] is False
    assert status["safe_to_render_cli"] is False
    assert "save" in status["hint"].lower()


def test_sync_state_disk_ahead_and_mark_reloaded_to_in_sync(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path,
) -> None:
    tracker = project_sync.ProjectSyncTracker()
    flp = _write_flp(tmp_path / "Neon.flp", b"flp-v1")

    base = tracker.record_live_baseline(flp, version_id="v0001", fl_title="Neon.flp - FL Studio 2026")
    assert base["ok"] is True
    assert base["disk_ahead"] is False

    # Initially in sync when FL is open on Neon.flp.
    in_sync = tracker.get_sync_status(flp, fl_running=True, fl_title="Neon.flp - FL Studio 2026")
    assert _REQUIRED_STATUS_KEYS <= set(in_sync)
    assert in_sync["state"] == "in_sync"
    assert in_sync["needs_reload"] is False
    assert in_sync["safe_to_edit_offline"] is True
    assert in_sync["safe_to_render_cli"] is False
    assert in_sync["disk_sha256"] == in_sync["live_sha256"]

    # Offline commit writes v0002 to disk.
    _write_flp(flp, b"flp-v2-with-bassline")
    commit = tracker.record_disk_commit(
        flp,
        version_id="v0002",
        summary="Added 808 + hi-hats",
        op_count=3,
        source="tx_commit",
    )
    assert commit["ok"] is True
    assert commit["disk_ahead"] is True
    assert commit["disk_sha256"] != commit["live_sha256"]

    # On Windows while FL is running -> can_auto_reopen is False.
    monkeypatch.setattr(project_sync.sys, "platform", "win32")
    monkeypatch.setattr(fl_windows.sys, "platform", "win32")
    ahead_win = tracker.get_sync_status(flp, fl_running=True, fl_title="Neon.flp - FL Studio 2026")
    assert _REQUIRED_STATUS_KEYS <= set(ahead_win)
    assert ahead_win["state"] == "disk_ahead"
    assert ahead_win["disk_version_id"] == "v0002"
    assert ahead_win["live_version_id"] == "v0001"
    assert ahead_win["commit_summary"] == "Added 808 + hi-hats"
    assert ahead_win["can_auto_reopen"] is False
    assert ahead_win["needs_reload"] is True
    assert ahead_win["safe_to_edit_offline"] is False
    assert ahead_win["safe_to_render_cli"] is False
    assert isinstance(ahead_win["reload_guidance"], dict)
    assert ahead_win["reload_guidance"]["requires_manual_recent_files"] is True

    # On macOS while FL is running -> can_auto_reopen is True.
    monkeypatch.setattr(project_sync.sys, "platform", "darwin")
    monkeypatch.setattr(fl_windows.sys, "platform", "darwin")
    ahead_mac = tracker.get_sync_status(flp, fl_running=True, fl_title="Neon.flp - FL Studio 2026")
    assert ahead_mac["state"] == "disk_ahead"
    assert ahead_mac["can_auto_reopen"] is True
    assert ahead_mac["reload_guidance"]["can_trigger_directly"] is True

    # Confirm reload -> back to in_sync and disk_ahead cleared.
    reloaded = tracker.mark_reloaded(flp, fl_title="Neon.flp - FL Studio 2026")
    assert reloaded["ok"] is True
    assert reloaded["reloaded"] is True
    assert reloaded["disk_ahead"] is False
    assert reloaded["live_sha256"] == reloaded["disk_sha256"]
    assert reloaded["live_version_id"] == "v0002"

    after = tracker.get_sync_status(flp, fl_running=True, fl_title="Neon.flp - FL Studio 2026")
    assert after["state"] == "in_sync"
    assert after["needs_reload"] is False
    assert after["commit_summary"] == ""
    assert after["live_version_id"] == "v0002"
    assert after["disk_version_id"] == "v0002"


def test_disk_ahead_detected_on_external_hash_drift_or_title_unavailable(tmp_path: Path) -> None:
    tracker = project_sync.ProjectSyncTracker()
    flp = _write_flp(tmp_path / "Artist - Track.flp", b"original")
    tracker.record_live_baseline(flp, version_id="v0001")

    # Hyphenated title matches cleanly.
    s_ok = tracker.get_sync_status(flp, fl_running=True, fl_title="Artist - Track.flp - FL Studio 2026")
    assert s_ok["state"] == "in_sync"

    # Modify file externally without record_disk_commit -> hash drift still triggers disk_ahead.
    _write_flp(flp, b"externally-edited")
    s_drift = tracker.get_sync_status(flp, fl_running=True, fl_title=None)
    assert s_drift["state"] == "disk_ahead"
    assert s_drift["needs_reload"] is True


# ---------------------------------------------------------------------------
# prepare_save_handoff
# ---------------------------------------------------------------------------


def test_prepare_save_handoff_polls_async_disk_write(tmp_path: Path) -> None:
    tracker = project_sync.ProjectSyncTracker()
    flp = _write_flp(tmp_path / "SaveMe.flp", b"before-save")
    before_sha = project_sync.file_fingerprint(flp)["sha256"]

    def delayed_save() -> dict[str, Any]:
        def _writer() -> None:
            time.sleep(0.04)
            flp.write_bytes(b"after-save-updated-bytes")

        t = threading.Thread(target=_writer, daemon=True)
        t.start()
        return {"ok": True}

    res = tracker.prepare_save_handoff(
        flp,
        save_fn=delayed_save,
        wait_sec=2.0,
        poll_interval=0.01,
        fl_running=True,
        fl_title="SaveMe.flp - FL Studio 2026",
    )
    assert res["ok"] is True
    assert res["saved_to_disk"] is True
    assert res["changed"] is True
    assert res["baseline_sha256"] != before_sha
    assert res["baseline_sha256"] == project_sync.file_fingerprint(flp)["sha256"]
    assert res["sync"]["state"] == "in_sync"
    assert res["sync"]["live_sha256"] == res["baseline_sha256"]


def test_prepare_save_handoff_timeout_and_failure(tmp_path: Path) -> None:
    tracker = project_sync.ProjectSyncTracker()
    flp = _write_flp(tmp_path / "NoChange.flp", b"unchanged")

    # No disk change within timeout: changed=False, saved_to_disk=False, baseline still recorded.
    res = tracker.prepare_save_handoff(
        flp,
        save_fn=lambda: {"ok": True},
        wait_sec=0.03,
        poll_interval=0.01,
        fl_running=True,
        fl_title="NoChange.flp - FL Studio 2026",
    )
    assert res["ok"] is True
    assert res["changed"] is False
    assert res["saved_to_disk"] is False
    assert res["baseline_sha256"] == project_sync.file_fingerprint(flp)["sha256"]
    assert res["sync"]["state"] == "in_sync"

    # Failed save_fn propagates structured failure.
    fail = tracker.prepare_save_handoff(
        flp,
        save_fn=lambda: {"ok": False, "error": "bridge_offline", "hint": "Start FL Studio"},
        wait_sec=0.05,
        fl_running=False,
    )
    assert fail["ok"] is False
    assert fail["saved_to_disk"] is False
    assert fail["changed"] is False
    assert "Start FL Studio" in fail["hint"]

    with pytest.raises(ValueError, match="callable"):
        tracker.prepare_save_handoff(flp, save_fn="not-callable")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="wait_sec"):
        tracker.prepare_save_handoff(flp, save_fn=lambda: {"ok": True}, wait_sec=-1.0)
    with pytest.raises(ValueError, match="poll_interval"):
        tracker.prepare_save_handoff(flp, save_fn=lambda: {"ok": True}, poll_interval=0.0)


# ---------------------------------------------------------------------------
# execute_reload_handoff (macOS vs Windows running vs Windows closed)
# ---------------------------------------------------------------------------


def test_execute_reload_handoff_windows_running_never_spawns_duplicate(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path,
) -> None:
    monkeypatch.setattr(project_sync.sys, "platform", "win32")
    monkeypatch.setattr(fl_windows.sys, "platform", "win32")

    tracker = project_sync.ProjectSyncTracker()
    flp = _write_flp(tmp_path / "WinBeat.flp", b"v1")
    tracker.record_live_baseline(flp, version_id="v0001")
    _write_flp(flp, b"v2")
    tracker.record_disk_commit(flp, version_id="v0002", summary="Re-arranged chorus")

    called: list[Path] = []
    res = tracker.execute_reload_handoff(
        flp,
        fl_running=True,
        fl_title="WinBeat.flp - FL Studio 2026",
        reopen_fn=lambda p: (called.append(p), {"ok": True})[1],
    )
    assert called == [], "Windows while FL running must NEVER spawn a duplicate FL instance"
    assert res["ok"] is True
    assert res["reloaded"] is False
    assert res["manual_reload_required"] is True
    assert "File -> Recent files" in res["hint"]
    assert "WinBeat.flp" in res["hint"]
    assert "mark_reloaded" in res["hint"]
    assert isinstance(res["reload_guidance"], dict)
    assert res["reload_guidance"]["requires_manual_recent_files"] is True
    assert res["sync"]["state"] == "disk_ahead"


def test_execute_reload_handoff_windows_closed_launches_and_marks_reloaded(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path,
) -> None:
    monkeypatch.setattr(project_sync.sys, "platform", "win32")
    monkeypatch.setattr(fl_windows.sys, "platform", "win32")

    tracker = project_sync.ProjectSyncTracker()
    flp = _write_flp(tmp_path / "ClosedWin.flp", b"v1")
    tracker.record_live_baseline(flp, version_id="v0001")
    _write_flp(flp, b"v2")
    tracker.record_disk_commit(flp, version_id="v0002", summary="Rendered stems")

    called: list[Path] = []

    def fake_reopen(path: Path) -> dict[str, Any]:
        called.append(path)
        return {"ok": True, "triggered": True}

    res = tracker.execute_reload_handoff(flp, fl_running=False, reopen_fn=fake_reopen)
    assert called == [flp.resolve()]
    assert res["ok"] is True
    assert res["reloaded"] is True
    assert res["manual_reload_required"] is False
    assert res["sync"]["live_sha256"] == res["sync"]["disk_sha256"]
    assert res["sync"]["live_version_id"] == "v0002"
    assert res["sync"]["needs_reload"] is False


def test_execute_reload_handoff_macos_running_reopens_and_syncs(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path,
) -> None:
    monkeypatch.setattr(project_sync.sys, "platform", "darwin")
    monkeypatch.setattr(fl_windows.sys, "platform", "darwin")

    tracker = project_sync.ProjectSyncTracker()
    flp = _write_flp(tmp_path / "MacBeat.flp", b"v1")
    tracker.record_live_baseline(flp, version_id="v0001")
    _write_flp(flp, b"v2")
    tracker.record_disk_commit(flp, version_id="v0002", summary="Drop automation")

    called: list[Path] = []
    res = tracker.execute_reload_handoff(
        flp,
        fl_running=True,
        fl_title="MacBeat.flp - FL Studio 2026",
        reopen_fn=lambda p: (called.append(p), {"ok": True, "triggered": True})[1],
    )
    assert called == [flp.resolve()]
    assert res["ok"] is True
    assert res["reloaded"] is True
    assert res["manual_reload_required"] is False
    assert res["sync"]["state"] == "in_sync"
    assert res["sync"]["live_version_id"] == "v0002"

    # Reopen failure on macOS leaves disk_ahead intact and requests manual reload.
    _write_flp(flp, b"v3")
    tracker.record_disk_commit(flp, version_id="v0003", summary="Outro")
    fail = tracker.execute_reload_handoff(
        flp,
        fl_running=True,
        fl_title="MacBeat.flp - FL Studio 2026",
        reopen_fn=lambda _p: {"ok": False, "error": "open_failed"},
    )
    assert fail["ok"] is False
    assert fail["reloaded"] is False
    assert fail["manual_reload_required"] is True
    assert fail["sync"]["state"] == "disk_ahead"


def test_execute_reload_handoff_missing_file(tmp_path: Path) -> None:
    tracker = project_sync.ProjectSyncTracker()
    res = tracker.execute_reload_handoff(tmp_path / "Gone.flp", fl_running=False)
    assert res["ok"] is False
    assert res["reloaded"] is False
    assert res["error"] == "project_missing"
    assert res["sync"]["state"] == "missing"


# ---------------------------------------------------------------------------
# Durable state persistence & reload (strictly inside tmp_path, zero leaks)
# ---------------------------------------------------------------------------


def test_durable_persistence_roundtrip_and_zero_leaks(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path,
) -> None:
    flp = _write_flp(tmp_path / "Persist.flp", b"v1")

    # Default singleton stays strictly in-memory when env vars are unset.
    default_tracker = project_sync.get_sync_tracker()
    assert default_tracker.persist is False
    project_sync.record_live_baseline(flp, version_id="v0001")
    project_sync.record_disk_commit(flp, version_id="v0002", summary="In-memory only")
    assert not (Path(os.environ["USERPROFILE"]) / ".flmcp").exists()

    # Explicit state_dir enables durable persistence under tmp_path only.
    state_root = tmp_path / "sync_state"
    t1 = project_sync.configure_sync_tracker(persist=True, state_dir=state_root)
    assert t1.persist is True
    assert t1.state_dir == state_root

    project_sync.record_live_baseline(flp, version_id="v0001", fl_title="Persist.flp - FL Studio 2026")
    _write_flp(flp, b"v2-persisted")
    project_sync.record_disk_commit(flp, version_id="v0002", summary="Persisted bass edit", op_count=2)

    state_file = state_root / "project_sync.json"
    assert state_file.is_file()
    raw = json.loads(state_file.read_text(encoding="utf-8"))
    assert raw["data"]["projects"][0]["disk_version_id"] == "v0002"

    # Reload into a brand-new tracker instance from the same state_dir.
    t2 = project_sync.ProjectSyncTracker(state_dir=state_root)
    status = t2.get_sync_status(flp, fl_running=True, fl_title="Persist.flp - FL Studio 2026")
    assert status["state"] == "disk_ahead"
    assert status["live_version_id"] == "v0001"
    assert status["disk_version_id"] == "v0002"
    assert status["commit_summary"] == "Persisted bass edit"

    # Mark reloaded persists the cleared state too.
    t2.mark_reloaded(flp)
    t3 = project_sync.ProjectSyncTracker(state_dir=state_root)
    status3 = t3.get_sync_status(flp, fl_running=True, fl_title="Persist.flp - FL Studio 2026")
    assert status3["state"] == "in_sync"
    assert status3["live_version_id"] == "v0002"

    # Opt-out env disables disk writes.
    monkeypatch.setenv(state_store.PERSIST_STATE_ENV, "0")
    opt_out_dir = tmp_path / "opt_out_state"
    t_opt = project_sync.ProjectSyncTracker(persist=True, state_dir=opt_out_dir)
    t_opt.record_live_baseline(flp, version_id="v0003")
    assert not (opt_out_dir / "project_sync.json").exists()

    # Reset with clear_persisted removes only the configured state_dir file.
    monkeypatch.delenv(state_store.PERSIST_STATE_ENV, raising=False)
    project_sync.reset_sync_tracker(clear_persisted=True)
    assert not state_file.exists()


# ---------------------------------------------------------------------------
# Session Console sync state helpers
# ---------------------------------------------------------------------------


def test_session_console_record_sync_state_and_html_embedding(tmp_path: Path) -> None:
    # Existing v1 DEFAULT_TOOLS contract stays at exact 5 entries; SYNC_DEFAULT_TOOLS carries sync handoffs.
    assert set(session_console.DEFAULT_TOOLS) == {
        "refresh", "diff", "rollback", "morph", "checkpoint_rollback",
    }
    assert session_console.SYNC_DEFAULT_TOOLS == {
        "sync_reload": "project_sync_handoff",
        "sync_mark_reloaded": "project_sync_handoff",
    }

    assert session_console.get_sync_state() is None
    assert "sync" not in session_console.latest_telemetry()
    assert "sync" not in session_console.console_state()

    evil = '</script><img src=x onerror=alert(1)><!--'
    recorded = session_console.record_sync_state({
        "ok": True,
        "state": "DISK_AHEAD",
        "project_name": evil,
        "project_path": str(tmp_path / "Sync.flp"),
        "live_version_id": "v0001",
        "disk_version_id": "v0002",
        "commit_summary": evil,
        "can_auto_reopen": False,
        "needs_reload": True,
        "hint": evil,
    })
    assert recorded is not None
    assert recorded["state"] == "disk_ahead"
    # Returned dict is isolated from cached state.
    recorded["state"] = "mutated"
    assert session_console.get_sync_state()["state"] == "disk_ahead"
    assert session_console.latest_telemetry()["sync"]["state"] == "disk_ahead"

    # Included automatically in console_state() and build_console_html().
    c_state = session_console.console_state({"project": {"name": "Sync"}})
    assert c_state["sync"]["state"] == "disk_ahead"

    # Explicit sync=None omits sync even when cached.
    assert "sync" not in session_console.console_state({"sync": None})

    html = session_console.build_console_html()
    assert "<img" not in html and "<!--" not in html
    assert html.count("</script>") == 2
    assert 'id="sync-banner"' in html
    assert 'id="btn-sync-reload"' in html
    assert 'id="btn-sync-ack"' in html
    match = re.search(
        r'<script type="application/json" id="flmcp-initial-state">(.*?)</script>', html, re.S,
    )
    assert match is not None
    decoded = json.loads(match.group(1))
    assert decoded["sync"]["project_name"] == evil
    assert decoded["sync"]["state"] == "disk_ahead"

    # Reset and clear helpers drop sync cleanly.
    session_console.reset_sync_state()
    assert session_console.get_sync_state() is None
    assert "sync" not in session_console.console_state()

    session_console.record_sync_state({"state": "in_sync", "project_name": "Clean.flp"})
    assert session_console.get_sync_state() is not None
    session_console.clear_telemetry()
    assert session_console.get_sync_state() is None

    # Invalid inputs raise ValueError.
    with pytest.raises(ValueError):
        session_console.record_sync_state("bad")  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        session_console.record_sync_state({"state": "in_sync", "bad": math.nan})
