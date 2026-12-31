"""Tests for the Two-Worlds Live <-> Offline Project Sync Engine (`project_sync.py`)
and Session Console sync state helpers (`session_console.record_sync_state`)."""

from __future__ import annotations

import copy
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


def test_sync_state_fl_closed(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    tracker = project_sync.ProjectSyncTracker()
    flp = _write_flp(tmp_path / "Closed.flp", b"v1")
    status = tracker.get_sync_status(flp, fl_running=False)
    assert _REQUIRED_STATUS_KEYS <= set(status)
    assert status["ok"] is True
    assert status["state"] == "fl_closed"
    assert status["fl_running"] is False
    assert status["fl_title"] is None
    assert status["can_auto_reopen"] is (project_sync.sys.platform in ("win32", "darwin"))
    assert status["needs_reload"] is False
    assert status["safe_to_edit_offline"] is True
    assert status["safe_to_render_cli"] is True
    assert isinstance(status["reload_guidance"], dict)

    # Explicit platform checks for fl_closed: win32 & darwin can auto-reopen; linux cannot.
    for plat, expected_auto in (("win32", True), ("darwin", True), ("linux", False)):
        monkeypatch.setattr(project_sync.sys, "platform", plat)
        monkeypatch.setattr(fl_windows.sys, "platform", plat)
        st = tracker.get_sync_status(flp, fl_running=False)
        assert st["state"] == "fl_closed"
        assert st["can_auto_reopen"] is expected_auto
        if not expected_auto:
            assert st["reload_guidance"]["can_trigger_directly"] is False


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
    assert status["recommended_action"] == "save_and_prepare"
    assert "sync_handoff(mode='save_and_prepare')" in status["hint"]
    assert "save_before_edit" not in status["hint"]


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

    # On Windows a running FL can take the file too -> can_auto_reopen is True.
    monkeypatch.setattr(project_sync.sys, "platform", "win32")
    monkeypatch.setattr(fl_windows.sys, "platform", "win32")
    ahead_win = tracker.get_sync_status(flp, fl_running=True, fl_title="Neon.flp - FL Studio 2026")
    assert _REQUIRED_STATUS_KEYS <= set(ahead_win)
    assert ahead_win["state"] == "disk_ahead"
    assert ahead_win["disk_version_id"] == "v0002"
    assert ahead_win["live_version_id"] == "v0001"
    assert ahead_win["commit_summary"] == "Added 808 + hi-hats"
    assert ahead_win["can_auto_reopen"] is True
    assert ahead_win["needs_reload"] is True
    assert ahead_win["safe_to_edit_offline"] is False
    assert ahead_win["safe_to_render_cli"] is False
    assert isinstance(ahead_win["reload_guidance"], dict)
    assert ahead_win["reload_guidance"]["requires_manual_recent_files"] is False
    assert ahead_win["reload_guidance"]["method"] == "hand_to_running_fl"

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


def test_disk_ahead_detected_on_external_hash_drift_or_title_unavailable(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path,
) -> None:
    monkeypatch.setattr(fl_windows, "fl_main_window_title", lambda: None)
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


def test_execute_reload_handoff_windows_running_hands_over_or_explains(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path,
) -> None:
    monkeypatch.setattr(project_sync.sys, "platform", "win32")
    monkeypatch.setattr(fl_windows.sys, "platform", "win32")

    tracker = project_sync.ProjectSyncTracker()
    flp = _write_flp(tmp_path / "WinBeat.flp", b"v1")
    tracker.record_live_baseline(flp, version_id="v0001")
    _write_flp(flp, b"v2")
    tracker.record_disk_commit(flp, version_id="v0002", summary="Re-arranged chorus")

    title = "WinBeat.flp - FL Studio 2026"

    # FL refuses while it has unsaved changes: say why, keep disk_ahead, and don't offer a restart,
    # which would refuse for the same reason.
    res = tracker.execute_reload_handoff(
        flp, fl_running=True, fl_title=title,
        reopen_fn=lambda p: {"ok": False, "error": "unsaved_changes", "hint": "FL Studio has unsaved changes."},
    )
    assert res["reloaded"] is False
    assert res["manual_reload_required"] is True
    assert res["reopen_result"]["error"] == "unsaved_changes"
    assert res["hint"].startswith("FL Studio has unsaved changes.")
    assert "File -> Recent files" in res["hint"]
    assert "WinBeat.flp" in res["hint"]
    assert "mark_reloaded" in res["hint"]
    assert "allow_restart" not in res["hint"]
    assert res["sync"]["state"] == "disk_ahead"

    # Another failure leaves the clean restart as an option.
    other = tracker.execute_reload_handoff(
        flp, fl_running=True, fl_title=title,
        reopen_fn=lambda p: {"ok": False, "error": "second_instance_started", "hint": "Restart FL normally."},
    )
    assert other["manual_reload_required"] is True and "allow_restart=True" in other["hint"]

    # FL took the file but nothing confirmed the load.
    unconfirmed = tracker.execute_reload_handoff(
        flp, fl_running=True, fl_title=title, reopen_fn=lambda p: {"ok": True, "load_confirmed": None},
    )
    assert unconfirmed["reloaded"] is False
    assert unconfirmed["sync"]["state"] == "disk_ahead"

    done = tracker.execute_reload_handoff(
        flp, fl_running=True, fl_title=title, reopen_fn=lambda p: {"ok": True, "load_confirmed": True},
    )
    assert done["ok"] is True and done["reloaded"] is True
    assert done["sync"]["state"] == "in_sync"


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
    assert res["sync"]["fl_running"] is True
    assert res["sync"]["state"] == "in_sync"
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


# ---------------------------------------------------------------------------
# Wave M2-1 End-to-End MCP / Compact Router / Console / Durable State Tests
# ---------------------------------------------------------------------------


def _build_valid_flp(path: Path, *, tempo: float = 126.0, title: str = "SyncDemo") -> Path:
    from fl_studio_mcp import flp_builder

    flp_builder.build_flp(
        path,
        tempo=tempo,
        title=title,
        channels=[{"name": "Kick", "kind": "sampler", "mixer_track": 1}],
        patterns=[
            {
                "index": 1,
                "name": "Pat 1",
                "notes": [{"channel": 0, "midi": 36, "start_bar": 0.0, "length_bars": 0.25}],
            }
        ],
        placements=[{"pattern": 1, "track": 1, "start_bar": 1.0, "length_bars": 1.0}],
        dry_run=False,
    )
    return path


def test_compact_fl_flp_sync_status_and_handoff_modes(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path,
) -> None:
    from anyio import run
    from mcp.client import Client

    from fl_studio_mcp import server as server_mod
    from fl_studio_mcp.tools import project as project_tools

    monkeypatch.setenv("FLMCP_TOOLSETS", "compact")
    monkeypatch.delenv("FLMCP_DISABLE_TOOLS", raising=False)
    monkeypatch.setattr(project_sync, "_is_fl_running", lambda: True)
    monkeypatch.setattr(project_sync, "_read_fl_title", lambda: "SyncTrack.flp - FL Studio 2026")
    monkeypatch.setattr(project_sync.sys, "platform", "win32")
    monkeypatch.setattr(fl_windows.sys, "platform", "win32")

    flp = _write_flp(tmp_path / "SyncTrack.flp", b"FLhd-v1")
    save_calls: list[str] = []

    class StubBridge:
        def call(self, action: str, **params: Any) -> dict[str, Any]:
            save_calls.append(action)
            if action == "project.save":
                flp.write_bytes(b"FLhd-v1-saved")
                return {"ok": True}
            return {"ok": True}

    monkeypatch.setattr(project_tools, "get_client", lambda: StubBridge())

    async def exercise() -> None:
        async with Client(server_mod.build_app()) as client:
            tools = (await client.list_tools()).tools
            assert len(tools) == 15
            compact_chars = len(
                json.dumps([t.model_dump(mode="json", exclude_none=True) for t in tools])
            )
            assert compact_chars < 30_000, f"compact_chars={compact_chars}"

            # Verify sync actions on fl_flp + M1 tools on fl_plugins, fl_mixer, fl_audio.
            enums = {
                t.name: t.input_schema["properties"]["action"]["enum"]
                for t in tools
                if "action" in (t.input_schema.get("properties") or {})
            }
            assert "sync_status" in enums["fl_flp"]
            assert "sync_handoff" in enums["fl_flp"]
            assert "semantic_map" in enums["fl_plugins"]
            assert "shape_sound" in enums["fl_plugins"]
            assert "critique_mix" in enums["fl_mixer"]
            assert "musical_critique" in enums["fl_audio"]

            # 1) sync_status (also tests flp_path canonical alias -> project_path)
            st_res = await client.call_tool(
                "fl_flp", {"action": "sync_status", "args": {"flp_path": str(flp)}},
            )
            assert not st_res.is_error, st_res.content[0].text
            st = st_res.structured_content
            assert st["ok"] is True and st["state"] == "in_sync"
            assert session_console.get_sync_state()["state"] == "in_sync"

            # 2) sync_handoff(mode="save_and_prepare")
            save_res = await client.call_tool(
                "fl_flp",
                {
                    "action": "sync_handoff",
                    "args": {"mode": "save_and_prepare", "project_path": str(flp), "wait_sec": 1.0},
                },
            )
            assert not save_res.is_error, save_res.content[0].text
            saved = save_res.structured_content
            assert saved["ok"] is True
            assert saved["saved_to_disk"] is True
            assert saved["sync"]["state"] == "in_sync"
            assert session_console.get_sync_state()["live_sha256"] == saved["baseline_sha256"]

            # Simulate offline write -> disk_ahead
            _write_flp(flp, b"FLhd-v2-offline-edit")
            project_sync.record_disk_commit(flp, version_id="v0002", summary="Added chorus clips")

            # 3) sync_handoff(mode="reload_after_edit") on Windows while FL runs -> manual guidance
            rel_res = await client.call_tool(
                "fl_flp",
                {"action": "sync_handoff", "args": {"mode": "reload_after_edit", "project_path": str(flp)}},
            )
            assert not rel_res.is_error, rel_res.content[0].text
            rel = rel_res.structured_content
            assert rel["ok"] is True
            assert rel["reloaded"] is False
            assert rel["manual_reload_required"] is True
            assert rel["sync"]["state"] == "disk_ahead"
            assert session_console.get_sync_state()["state"] == "disk_ahead"

            # 4) sync_handoff(mode="mark_reloaded") -> clears disk_ahead and returns {ok, reloaded, sync}
            ack_res = await client.call_tool(
                "fl_flp",
                {"action": "sync_handoff", "args": {"mode": "mark_reloaded", "project_path": str(flp)}},
            )
            assert not ack_res.is_error, ack_res.content[0].text
            ack = ack_res.structured_content
            assert ack["ok"] is True and ack["reloaded"] is True
            assert ack["sync"]["state"] == "in_sync"
            assert ack["sync"]["needs_reload"] is False
            assert session_console.get_sync_state()["state"] == "in_sync"

            # 5) Unknown mode is rejected cleanly
            bad_mode = await client.call_tool(
                "fl_flp",
                {"action": "sync_handoff", "args": {"mode": "bogus", "project_path": str(flp)}},
            )
            assert bad_mode.is_error

    run(exercise)
    assert "project.save" in save_calls


def test_sync_status_graceful_when_fl_closed_and_path_omitted(monkeypatch: pytest.MonkeyPatch) -> None:
    from anyio import run
    from mcp.client import Client

    from fl_studio_mcp import server as server_mod

    monkeypatch.setenv("FLMCP_TOOLSETS", "compact")
    monkeypatch.delenv("FLMCP_DISABLE_TOOLS", raising=False)
    monkeypatch.setattr(project_sync, "_is_fl_running", lambda: False)
    monkeypatch.setattr(fl_windows, "fl_main_window_title", lambda: None)

    async def exercise() -> None:
        async with Client(server_mod.build_app()) as client:
            res = await client.call_tool("fl_flp", {"action": "sync_status", "args": {}})
            assert not res.is_error, res.content[0].text
            data = res.structured_content
            assert data["ok"] is False
            assert data["state"] == "fl_closed"
            assert data["fl_running"] is False
            assert "project_path" in data and data["project_path"] is None
            assert data.get("hint")

    run(exercise)


def test_session_console_populates_live_sync_and_sync_buttons(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path,
) -> None:
    from anyio import run
    from mcp.client import Client

    from fl_studio_mcp import server as server_mod
    from fl_studio_mcp.tools import meta as meta_tools

    monkeypatch.setenv("FLMCP_TOOLSETS", "compact")
    monkeypatch.delenv("FLMCP_DISABLE_TOOLS", raising=False)
    monkeypatch.setattr(project_sync, "_is_fl_running", lambda: True)
    monkeypatch.setattr(project_sync, "_read_fl_title", lambda: "ConsoleBeat.flp - FL Studio 2026")

    class Offline:
        def is_connected(self) -> bool:
            return False

    monkeypatch.setattr(meta_tools, "get_client", Offline)

    flp = _write_flp(tmp_path / "ConsoleBeat.flp", b"v1")
    project_sync.record_live_baseline(flp, version_id="v0001")
    _write_flp(flp, b"v2-edited")
    project_sync.record_disk_commit(flp, version_id="v0002", summary="Bounced chorus")

    async def exercise() -> None:
        async with Client(server_mod.build_app()) as client:
            res = await client.call_tool(
                "fl_project",
                {"action": "session_console", "args": {"project_path": str(flp), "include_html": True}},
            )
            assert not res.is_error, res.content[0].text
            data = res.structured_content
            assert data["ok"] is True
            assert data["sync"]["state"] == "disk_ahead"
            assert data["sync"]["disk_version_id"] == "v0002"
            assert data["tools"]["sync_reload"] == "fl_flp"
            assert data["tools"]["sync_mark_reloaded"] == "fl_flp"
            assert data["tool_actions"]["sync_reload"] == "sync_handoff"
            assert data["tool_actions"]["sync_mark_reloaded"] == "sync_handoff"
            assert session_console.get_sync_state()["state"] == "disk_ahead"
            assert "Bounced chorus" in data["html"]

    run(exercise)

    # Flat tool wiring matches SYNC_DEFAULT_TOOLS too.
    flat_tools = meta_tools.console_tool_names(False)
    assert flat_tools["sync_reload"] == "project_sync_handoff"
    assert flat_tools["sync_mark_reloaded"] == "project_sync_handoff"
    assert meta_tools.console_tool_actions(False) == {}


def test_fl_setup_self_test_forwards_test_audio_loopback_via_compact_router(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from anyio import run
    from mcp.client import Client

    from fl_studio_mcp import server as server_mod, setup_service

    monkeypatch.setenv("FLMCP_TOOLSETS", "compact")
    monkeypatch.delenv("FLMCP_DISABLE_TOOLS", raising=False)
    seen: list[dict[str, Any]] = []

    def fake_self_test(**kwargs: Any) -> dict[str, Any]:
        seen.append(kwargs)
        return {
            "ok": True,
            "steps": [{"name": "audio_loopback", "status": "pass"}],
            "received": kwargs,
        }

    monkeypatch.setattr(setup_service, "setup_self_test", fake_self_test)

    async def exercise() -> None:
        async with Client(server_mod.build_app()) as client:
            res = await client.call_tool(
                "fl_project",
                {
                    "action": "setup",
                    "args": {
                        "action": "self_test",
                        "test_audio_loopback": True,
                        "timeout_sec": 3.5,
                    },
                },
            )
            assert not res.is_error, res.content[0].text
            data = res.structured_content
            assert data["ok"] is True
            assert data["received"] == {
                "test_piano_roll": False,
                "test_audio_loopback": True,
                "timeout_sec": 3.5,
            }

    run(exercise)
    assert seen == [{"test_piano_roll": False, "test_audio_loopback": True, "timeout_sec": 3.5}]


def test_project_tx_commit_rollback_flp_writes_and_live_save_update_sync(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path,
) -> None:
    from anyio import run
    from mcp.client import Client

    from fl_studio_mcp import flp_transaction, server as server_mod
    from fl_studio_mcp.tools import project as project_tools

    monkeypatch.setenv("FLMCP_TOOLSETS", "compact")
    monkeypatch.delenv("FLMCP_DISABLE_TOOLS", raising=False)

    orig_mgr = project_tools._TX_MANAGER
    flp = _build_valid_flp(tmp_path / "TxSync.flp", tempo=124.0, title="TxSync")
    built_out = tmp_path / "BuiltSync.flp"
    arranged_out = tmp_path / "ArrangedSync.flp"

    # FL is running with TxSync.flp open; live baseline recorded via project_save.
    monkeypatch.setattr(project_sync, "_is_fl_running", lambda: True)
    monkeypatch.setattr(project_sync, "_read_fl_title", lambda: "TxSync.flp - FL Studio 2026")
    monkeypatch.setattr(project_tools, "_changed_flag_check", lambda: (lambda: False))

    class SaveBridge:
        def call(self, action: str, **params: Any) -> dict[str, Any]:
            if action == "project.save":
                return {"ok": True, "path": str(flp)}
            if action == "project.saveAs":
                return {"ok": True, "note": "FL will prompt for a filename"}
            return {"ok": True}

    monkeypatch.setattr(project_tools, "get_client", lambda: SaveBridge())

    try:
        project_tools._TX_MANAGER = flp_transaction.FlpTransactionManager(persist_pending=False)

        async def exercise() -> None:
            async with Client(server_mod.build_app()) as client:
                # 1) Live project_save records live baseline -> in_sync
                sv = await client.call_tool("fl_project", {"action": "save", "args": {}})
                assert not sv.is_error, sv.content[0].text
                st0 = project_sync.get_sync_status(flp)
                assert st0["state"] == "in_sync"
                assert st0["live_sha256"] == st0["disk_sha256"]

                # 2) Transaction commit automatically marks disk_ahead & updates Session Console
                beg = (
                    await client.call_tool(
                        "fl_flp",
                        {"action": "tx_begin", "args": {"project_path": str(flp), "label": "Raise BPM"}},
                    )
                ).structured_content
                tx_id = beg["tx_id"]
                await client.call_tool(
                    "fl_flp",
                    {"action": "tx_queue", "args": {"tx_id": tx_id, "op": "set_tempo", "payload": {"tempo": 140.0}}},
                )
                com = (
                    await client.call_tool(
                        "fl_flp", {"action": "tx_commit", "args": {"tx_id": tx_id}},
                    )
                ).structured_content
                assert com["ok"] is True

                st1 = project_sync.get_sync_status(flp)
                assert st1["state"] == "disk_ahead"
                assert st1["needs_reload"] is True
                assert st1["disk_version_id"] == com["version_id"]
                assert "Raise BPM" in st1["commit_summary"]
                assert session_console.get_sync_state()["state"] == "disk_ahead"

                # 3) Version rollback also marks disk_ahead (unless reopen confirmed reload)
                project_sync.mark_reloaded(flp)
                assert project_sync.get_sync_status(flp)["state"] == "in_sync"
                rb = (
                    await client.call_tool(
                        "fl_flp",
                        {
                            "action": "version_rollback",
                            "args": {"project_path": str(flp), "version_id": com["parent_version_id"]},
                        },
                    )
                ).structured_content
                assert rb["ok"] is True
                assert project_sync.get_sync_status(flp)["state"] == "disk_ahead"

                # 4) Offline project_flp_build(dry_run=False) & project_flp_arrange(dry_run=False) mark disk_ahead
                b_res = await client.call_tool(
                    "fl_flp",
                    {
                        "action": "flp_build",
                        "args": {"output_path": str(built_out), "tempo": 132.0, "title": "BuiltSync", "dry_run": False},
                    },
                )
                assert not b_res.is_error and built_out.is_file()
                assert project_sync.get_sync_tracker().get_record(built_out)["disk_ahead"] is True

                a_res = await client.call_tool(
                    "fl_flp",
                    {
                        "action": "flp_arrange",
                        "args": {
                            "source_path": str(flp),
                            "output_path": str(arranged_out),
                            "markers": [{"name": "Drop", "bar": 9.0}],
                            "dry_run": False,
                        },
                    },
                )
                assert not a_res.is_error and arranged_out.is_file()
                assert project_sync.get_sync_tracker().get_record(arranged_out)["disk_ahead"] is True

                # 5) project_save_as only opens FL's dialog, so the suggested file still differs from FL
                sa = await client.call_tool(
                    "fl_project", {"action": "save_as", "args": {"path": str(built_out)}},
                )
                assert not sa.is_error
                rec_sa = project_sync.get_sync_tracker().get_record(built_out)
                assert rec_sa is not None and rec_sa["disk_ahead"] is True
                assert sa.structured_content["awaiting_user"] is True and sa.structured_content["saved"] is False

                # 6) project_flp_add_automation(dry_run=False) marks disk_ahead
                auto_out = tmp_path / "AutoSync.flp"
                auto_res = await client.call_tool(
                    "fl_flp",
                    {
                        "action": "flp_add_automation",
                        "args": {
                            "source_path": str(flp),
                            "output_path": str(auto_out),
                            "name": "Cutoff",
                            "points": [{"bar": 0.0, "value": 0.2}, {"bar": 1.0, "value": 0.8}],
                            "dry_run": False,
                        },
                    },
                )
                assert not auto_res.is_error and auto_out.is_file()
                assert project_sync.get_sync_tracker().get_record(auto_out)["disk_ahead"] is True

                # 7) project_tx_commit(reopen=True) when reopen confirms reload marks in_sync
                monkeypatch.setattr(
                    project_tools,
                    "_reopen_fn",
                    lambda reopen: (lambda _p: {"ok": True, "load_confirmed": True}) if reopen else None,
                )
                beg2 = (
                    await client.call_tool(
                        "fl_flp",
                        {"action": "tx_begin", "args": {"project_path": str(flp), "label": "Reopened BPM"}},
                    )
                ).structured_content
                tx2 = beg2["tx_id"]
                await client.call_tool(
                    "fl_flp",
                    {"action": "tx_queue", "args": {"tx_id": tx2, "op": "set_tempo", "payload": {"tempo": 128.0}}},
                )
                com2 = (
                    await client.call_tool(
                        "fl_flp", {"action": "tx_commit", "args": {"tx_id": tx2, "reopen": True}},
                    )
                ).structured_content
                assert com2["ok"] is True and com2["reloaded"] is True
                st2 = project_sync.get_sync_status(flp)
                assert st2["state"] == "in_sync"
                assert st2["needs_reload"] is False

        run(exercise)
    finally:
        project_tools._TX_MANAGER = orig_mgr


def test_midi_to_flp_and_arrange_song_commit_record_disk_commit(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path,
) -> None:
    from types import SimpleNamespace

    from fl_studio_mcp.tools import project as project_tools

    orig_mgr = project_tools._TX_MANAGER
    flp = _write_flp(tmp_path / "ArrSync.flp", b"v1")
    midi_out = tmp_path / "MidiSync.flp"
    midi_in = tmp_path / "demo.mid"
    midi_in.write_bytes(b"MThd")

    class _RecordingReg:
        def __init__(self) -> None:
            self.tools: dict[str, Any] = {}

        def _dec(self, *_a: Any, **_k: Any) -> Any:
            def wrap(fn: Any) -> Any:
                self.tools[fn.__name__] = fn
                return fn
            return wrap

        read = write = _dec

    reg = _RecordingReg()
    project_tools.register(reg)

    monkeypatch.setattr(
        project_tools,
        "midi_to_flp",
        SimpleNamespace(
            compile_midi_to_flp=lambda _m, out, **_kw: (_write_flp(Path(out), b"midi-flp"), {"ok": True, "output_path": str(out)})[1]
        ),
    )
    monkeypatch.setattr(
        project_tools,
        "song_arranger",
        SimpleNamespace(
            arrange_song_from_blueprint=lambda *_a, **_k: {"ok": True, "tx_id": "tx-arr", "committed": False}
        ),
    )
    monkeypatch.setattr(project_tools, "_changed_flag_check", lambda: (lambda: False))
    monkeypatch.setattr(project_tools, "_guard_tx_paths", lambda *_a, **_k: None)

    class _FakeMgr:
        def commit(self, tx_id: str, **_kw: Any) -> dict[str, Any]:
            _write_flp(flp, b"v2-arranged")
            return {"ok": True, "tx_id": tx_id, "path": str(flp), "version_id": "v0002", "reloaded": False}

    try:
        project_tools._TX_MANAGER = _FakeMgr()
        m_res = reg.tools["project_midi_to_flp"](midi_path=str(midi_in), output_path=str(midi_out), dry_run=False)
        assert m_res["ok"] is True
        assert project_sync.get_sync_tracker().get_record(midi_out)["disk_ahead"] is True

        arr_res = reg.tools["project_arrange_song"](project_path=str(flp), template="trap_banger", commit=True)
        assert arr_res["ok"] is True and arr_res["committed"] is True
        rec = project_sync.get_sync_tracker().get_record(flp)
        assert rec is not None and rec["disk_ahead"] is True and rec["disk_version_id"] == "v0002"

        # Direct Python ValueError on unknown mode for project_sync_handoff.
        with pytest.raises(ValueError, match="Unknown sync handoff mode"):
            reg.tools["project_sync_handoff"](mode="invalid_mode", project_path=str(flp))
    finally:
        project_tools._TX_MANAGER = orig_mgr


def test_server_configure_durable_state_persists_and_tears_down_project_sync(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path,
) -> None:
    from fl_studio_mcp import job_manager, server as server_mod, variations
    from fl_studio_mcp.tools import project as project_tools

    orig_tx_mgr = project_tools._TX_MANAGER
    flp = _write_flp(tmp_path / "DurableSync.flp", b"v1")
    state_root = tmp_path / "durable_sync_state"

    try:
        # 1) Default (no persistence env) stays in memory, zero writes.
        assert server_mod._configure_durable_state() is False
        assert project_sync.get_sync_tracker().persist is False

        # 2) Enabling FLMCP_STATE_DIR configures durable project_sync under tmp_path only.
        monkeypatch.setenv(state_store.STATE_DIR_ENV, str(state_root))
        assert server_mod._configure_durable_state() is True
        tracker1 = project_sync.get_sync_tracker()
        assert tracker1.persist is True
        assert tracker1.state_dir == state_root

        project_sync.record_live_baseline(flp, version_id="v0001")
        _write_flp(flp, b"v2-durable")
        project_sync.record_disk_commit(flp, version_id="v0002", summary="Durable edit")
        assert (state_root / "project_sync.json").is_file()

        # 3) Idempotent repeated call keeps the exact same tracker instance.
        assert server_mod._configure_durable_state() is True
        assert project_sync.get_sync_tracker() is tracker1

        # 4) Simulated restart: resetting tracker + _configure_durable_state() rehydrates from disk.
        project_sync.reset_sync_tracker()
        assert server_mod._configure_durable_state() is True
        rehydrated = project_sync.get_sync_tracker().get_sync_status(
            flp, fl_running=True, fl_title="DurableSync.flp - FL Studio 2026",
        )
        assert rehydrated["state"] == "disk_ahead"
        assert rehydrated["disk_version_id"] == "v0002"
        assert rehydrated["commit_summary"] == "Durable edit"

        # 5) Turning persistence off tears project_sync cleanly back to persist=False.
        monkeypatch.setenv(state_store.PERSIST_STATE_ENV, "0")
        assert server_mod._configure_durable_state() is False
        assert project_sync.get_sync_tracker().persist is False
    finally:
        variations.reset_takes_store()
        job_manager.reset_job_manager(wait=True)
        project_tools._TX_MANAGER = orig_tx_mgr
        project_sync.reset_sync_tracker()
        server_mod._DURABLE_STATE_CONFIG = None


def test_lock_classification_action_journal_and_instructions_for_wave_m2() -> None:
    from fl_studio_mcp import action_journal, server as server_mod

    # Lock classification: sync_status & audio_musical_critique bypass fl_state_lock; sync_handoff locks.
    assert "project_sync_status" in server_mod.OFFLINE_NON_BLOCKING_TOOLS
    assert "audio_musical_critique" in server_mod.OFFLINE_NON_BLOCKING_TOOLS
    assert "project_sync_handoff" not in server_mod.OFFLINE_NON_BLOCKING_TOOLS
    assert server_mod._is_non_blocking_tool_call("project_sync_status", {}) is True
    assert server_mod._is_non_blocking_tool_call("fl_flp", {"action": "sync_status"}) is True
    assert server_mod._is_non_blocking_tool_call("audio_musical_critique", {}) is True
    assert server_mod._is_non_blocking_tool_call("fl_audio", {"action": "musical_critique"}) is True
    assert server_mod._is_non_blocking_tool_call("project_sync_handoff", {"mode": "save_and_prepare"}) is False
    assert server_mod._is_non_blocking_tool_call("fl_flp", {"action": "sync_handoff"}) is False

    # ActionJournal strategies for project_sync_handoff and plugin_shape_sound.
    j = action_journal.ActionJournal(persist=False)
    e_status = j.record("project_sync_handoff", {"mode": "status"}, result={"ok": True})
    e_default = j.record("project_sync_handoff", {}, result={"ok": True})
    e_ack = j.record("project_sync_handoff", {"mode": "mark_reloaded"}, result={"ok": True, "reloaded": True})
    e_save = j.record("project_sync_handoff", {"mode": "save_and_prepare"}, result={"ok": True})
    e_reload = j.record("project_sync_handoff", {"mode": "reload_after_edit"}, result={"ok": True})
    e_shape_dry = j.record("plugin_shape_sound", {"channel": 0, "macro": "brighter", "dry_run": True}, result={"ok": True, "dry_run": True})
    e_shape_live = j.record(
        "plugin_shape_sound",
        {"channel": 0, "macro": "brighter", "dry_run": False},
        result={"ok": True, "dry_run": False, "applied": [{"control": "cutoff", "ok": True}]},
    )

    assert e_status is not None and e_status.strategy == "noop"
    assert e_default is not None and e_default.strategy == "noop"
    assert e_ack is not None and e_ack.strategy == "noop"
    assert e_save is not None and e_save.strategy == "manual"
    assert e_reload is not None and e_reload.strategy == "manual"
    assert e_shape_dry is not None and e_shape_dry.strategy == "noop"
    assert e_shape_live is not None and e_shape_live.strategy == "fl_undo"

    # Read-only sync handoff modes ("status", "mark_reloaded") must never block fl_rollback.
    j_rb = action_journal.ActionJournal(persist=False)
    j_rb.record(
        "mixer_set_volume_db",
        {"track": 1, "db": -3.0},
        result={"ok": True, "previous_db": 0.0},
    )
    j_rb.record("project_sync_handoff", {"mode": "status"}, result={"ok": True})
    j_rb.record("project_sync_handoff", {"mode": "mark_reloaded"}, result={"ok": True, "reloaded": True})
    rb_plan = j_rb.rollback(steps=1, dry_run=True)
    assert rb_plan["ok"] is True
    assert rb_plan["count"] == 1
    assert rb_plan["plan"][0]["tool"] == "mixer_set_volume_db"
    assert rb_plan["plan"][0]["actionable"] is True

    # Server instructions advertise the Wave M1/M2 capabilities concisely.
    app = server_mod.build_app()
    instructions = app.instructions or ""
    for needle in (
        "plugin_semantic_map",
        "plugin_shape_sound",
        "mixer_critique_mix",
        "audio_musical_critique",
        "fl_flp(action='sync_status'/'sync_handoff')",
        "fl_setup(action='self_test', test_audio_loopback=True)",
    ):
        assert needle in instructions, f"Missing from server instructions: {needle}"

    # Guided prompts reference semantic sculpting, musical critique, and sync_handoff.
    from anyio import run as anyio_run
    from mcp.client import Client

    async def check_prompts() -> None:
        async with Client(app) as client:
            mix = (await client.get_prompt("mix_check", {})).messages[0].content.text
            assert "mixer_critique_mix" in mix
            assert "plugin_semantic_map" in mix and "plugin_shape_sound" in mix

            arr = (await client.get_prompt("version_safe_arrange", {"project_path": "Beat.flp"})).messages[0].content.text
            assert 'fl_flp(action="sync_handoff")' in arr

            ref = (await client.get_prompt("arrange_from_reference", {"project_path": "Beat.flp"})).messages[0].content.text
            assert 'fl_flp(action="sync_handoff")' in ref

            beat = (await client.get_prompt("make_beat", {"genre": "trap", "bpm": "140", "bars": "4"})).messages[0].content.text
            assert "plugin_semantic_map" in beat and "plugin_shape_sound" in beat

    anyio_run(check_prompts)


# ---------------------------------------------------------------------------
# Wave MF2 Regression Tests (MR1 & MR2 Findings)
# ---------------------------------------------------------------------------


def test_load_failed_recovery_reads_writes_and_clear_no_resurrection(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path,
) -> None:
    """MR2-H1: `_recover_failed_load_locked` runs on all reads, before reading `prev` on all writes,
    and `clear()` never resurrects deleted records."""
    state_root = tmp_path / "sync_state"
    flp_a = _write_flp(tmp_path / "BeatA.flp", b"a-v1")
    flp_b = _write_flp(tmp_path / "BeatB.flp", b"b-v1")

    t_init = project_sync.ProjectSyncTracker(persist=True, state_dir=state_root)
    t_init.record_live_baseline(flp_a, version_id="v0001", fl_title="BeatA.flp - FL Studio 2026")
    t_init.record_live_baseline(flp_b, version_id="v0001", fl_title="BeatB.flp - FL Studio 2026")
    base_sha_a = project_sync.file_fingerprint(flp_a)["sha256"]
    _write_flp(flp_a, b"a-v2")
    t_init.record_disk_commit(flp_a, version_id="v0002", summary="Bass edit")

    real_load = state_store.load_state_status
    fail_io = True

    def flaky_load(ns: str, **kwargs: Any) -> tuple[str, Any]:
        if fail_io:
            return "io_error", None
        return real_load(ns, **kwargs)

    monkeypatch.setattr(state_store, "load_state_status", flaky_load)

    # 1) Reads (`get_record`, `list_tracked`, `get_sync_status`) recover after transient io_error.
    t_read1 = project_sync.ProjectSyncTracker(persist=True, state_dir=state_root)
    t_read2 = project_sync.ProjectSyncTracker(persist=True, state_dir=state_root)
    t_read3 = project_sync.ProjectSyncTracker(persist=True, state_dir=state_root)
    assert t_read1._load_failed is True
    fail_io = False

    rec_a = t_read1.get_record(flp_a)
    assert rec_a is not None and rec_a["live_sha256"] == base_sha_a and rec_a["disk_version_id"] == "v0002"
    tracked_names = {r["project_name"] for r in t_read2.list_tracked()}
    assert tracked_names == {"BeatA.flp", "BeatB.flp"}
    st_a = t_read3.get_sync_status(flp_a, fl_running=True, fl_title="BeatA.flp - FL Studio 2026")
    assert st_a["state"] == "disk_ahead"
    assert st_a["live_version_id"] == "v0001"
    assert st_a["disk_version_id"] == "v0002"

    # 2) Writes (`record_disk_commit`, `mark_reloaded`, `record_live_baseline`) recover BEFORE reading `prev`.
    fail_io = True
    t_write = project_sync.ProjectSyncTracker(persist=True, state_dir=state_root)
    assert t_write._load_failed is True
    fail_io = False
    _write_flp(flp_a, b"a-v3")
    commit_res = t_write.record_disk_commit(flp_a, version_id="v0003", summary="Snare edit")
    # Must preserve live_sha256 and live_version_id recovered from disk!
    assert commit_res["live_sha256"] == base_sha_a
    assert commit_res["live_version_id"] == "v0001"
    assert commit_res["disk_version_id"] == "v0003"
    assert t_write.get_record(flp_b) is not None

    # mark_reloaded also recovers prev.disk_version_id before building rec.
    fail_io = True
    t_reload = project_sync.ProjectSyncTracker(persist=True, state_dir=state_root)
    fail_io = False
    mr = t_reload.mark_reloaded(flp_a)
    assert mr["live_version_id"] == "v0003"

    # record_live_baseline preserves recovered reloaded_at from prev.
    fail_io = True
    t_base = project_sync.ProjectSyncTracker(persist=True, state_dir=state_root)
    fail_io = False
    t_base.record_live_baseline(flp_a, version_id="v0003")
    assert t_base.get_record(flp_a)["reloaded_at"] is not None

    # 3) Single-key `clear(flp_path)` during active outage never resurrects key when I/O recovers.
    fail_io = True
    t_del = project_sync.ProjectSyncTracker(persist=True, state_dir=state_root)
    assert t_del._load_failed is True
    t_del.clear(flp_a)  # still failing I/O -> records tombstone in _deleted_keys
    fail_io = False
    assert t_del.get_record(flp_a) is None
    assert [r["project_name"] for r in t_del.list_tracked()] == ["BeatB.flp"]
    # Subsequent write persists without resurrecting BeatA.
    t_del.record_live_baseline(flp_b, version_id="v0002")
    t_check = project_sync.ProjectSyncTracker(persist=True, state_dir=state_root)
    assert t_check.get_record(flp_a) is None
    assert t_check.get_record(flp_b) is not None

    # 4) Single-key `clear(flp_path)` after I/O recovers deletes persisted key immediately.
    t_check.record_live_baseline(flp_a, version_id="v0004")
    fail_io = True
    t_del2 = project_sync.ProjectSyncTracker(persist=True, state_dir=state_root)
    fail_io = False
    assert t_del2.clear(flp_a) == 1
    t_check2 = project_sync.ProjectSyncTracker(persist=True, state_dir=state_root)
    assert t_check2.get_record(flp_a) is None
    assert t_check2.get_record(flp_b) is not None

    # 5) Full `clear(None)` while `_load_failed=True` resets `_load_failed` and wipes disk without resurrection.
    fail_io = True
    t_full = project_sync.ProjectSyncTracker(persist=True, state_dir=state_root)
    assert t_full._load_failed is True
    fail_io = False
    t_full.clear(None)
    assert t_full._load_failed is False
    assert t_full.list_tracked() == []
    t_after_full = project_sync.ProjectSyncTracker(persist=True, state_dir=state_root)
    assert t_after_full.list_tracked() == []


def test_allowed_dirs_narrowing_preserves_out_of_scope_rows(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path,
) -> None:
    """MR2-L3: Temporarily narrowing FLMCP_ALLOWED_DIRS defers out-of-scope rows and re-emits them on save."""
    state_root = tmp_path / "sync_state"
    dir_a = tmp_path / "proj_a"
    dir_b = tmp_path / "proj_b"
    dir_a.mkdir()
    dir_b.mkdir()
    flp_a = _write_flp(dir_a / "Alpha.flp", b"alpha-v1")
    flp_b = _write_flp(dir_b / "Beta.flp", b"beta-v1")

    t1 = project_sync.ProjectSyncTracker(persist=True, state_dir=state_root)
    t1.record_live_baseline(flp_a, version_id="v0001")
    t1.record_live_baseline(flp_b, version_id="v0001")

    # Narrow sandbox to dir_b only.
    monkeypatch.setenv("FLMCP_ALLOWED_DIRS", str(dir_b))
    t2 = project_sync.ProjectSyncTracker(persist=True, state_dir=state_root)
    assert [r["project_name"] for r in t2.list_tracked()] == ["Beta.flp"]

    # Mutating Beta persists project_sync.json — Alpha's persisted row MUST survive.
    _write_flp(flp_b, b"beta-v2")
    t2.record_disk_commit(flp_b, version_id="v0002", summary="Beta chorus")
    raw_saved = json.loads((state_root / "project_sync.json").read_text(encoding="utf-8"))
    saved_names = {row["project_name"] for row in raw_saved["data"]["projects"]}
    assert saved_names == {"Alpha.flp", "Beta.flp"}

    # Widen sandbox back: fresh tracker reloads BOTH Alpha and Beta intact!
    monkeypatch.delenv("FLMCP_ALLOWED_DIRS", raising=False)
    t3 = project_sync.ProjectSyncTracker(persist=True, state_dir=state_root)
    rec_a = t3.get_record(flp_a)
    rec_b = t3.get_record(flp_b)
    assert rec_a is not None and rec_a["live_version_id"] == "v0001"
    assert rec_b is not None and rec_b["disk_version_id"] == "v0002" and rec_b["disk_ahead"] is True

    # Full clear(None) under narrowed sandbox wipes deferred rows too.
    monkeypatch.setenv("FLMCP_ALLOWED_DIRS", str(dir_b))
    t4 = project_sync.ProjectSyncTracker(persist=True, state_dir=state_root)
    assert t4.clear(None) == 2
    monkeypatch.delenv("FLMCP_ALLOWED_DIRS", raising=False)
    t5 = project_sync.ProjectSyncTracker(persist=True, state_dir=state_root)
    assert t5.list_tracked() == []


def test_prepare_save_handoff_refuses_different_project_and_preserves_disk_ahead(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path,
) -> None:
    """MR1-M3 & MR2-H3: Refuse save when different_project is open; never clear disk_ahead/fl_dirty/fl_closed on changed=False."""
    tracker = project_sync.ProjectSyncTracker()
    flp = _write_flp(tmp_path / "TargetBeat.flp", b"v1")
    tracker.record_live_baseline(flp, version_id="v0001", fl_title="TargetBeat.flp - FL Studio 2026")

    # 1) Different project open -> refuse BEFORE calling save_fn.
    save_called = False

    def spy_save() -> dict[str, Any]:
        nonlocal save_called
        save_called = True
        return {"ok": True}

    diff_res = tracker.prepare_save_handoff(
        flp,
        save_fn=spy_save,
        wait_sec=0.05,
        poll_interval=0.01,
        fl_running=True,
        fl_title="UnrelatedSong.flp - FL Studio 2026",
    )
    assert save_called is False, "save_fn must NOT be called when a different project is open"
    assert diff_res["ok"] is False
    assert diff_res["saved_to_disk"] is False
    assert diff_res["changed"] is False
    assert diff_res["error"] == "different_project_open"
    assert diff_res["sync"]["state"] == "different_project"

    # 2) Project is already disk_ahead and save produces changed=False -> preserve disk_ahead=True!
    _write_flp(flp, b"v2-offline")
    tracker.record_disk_commit(flp, version_id="v0002", summary="Offline bassline")
    ahead_res = tracker.prepare_save_handoff(
        flp,
        save_fn=lambda: {"ok": True},
        wait_sec=0.02,
        poll_interval=0.01,
        fl_running=True,
        fl_title="TargetBeat.flp - FL Studio 2026",
    )
    assert ahead_res["ok"] is False
    assert ahead_res["saved_to_disk"] is False
    assert ahead_res["changed"] is False
    assert ahead_res["sync"]["state"] == "disk_ahead"
    rec = tracker.get_record(flp)
    assert rec is not None and rec["disk_ahead"] is True
    assert rec["live_version_id"] == "v0001"

    # 3) fl_running=False and changed=False -> preserve disk_ahead=True and return ok=False!
    closed_res = tracker.prepare_save_handoff(
        flp,
        save_fn=lambda: {"ok": True},
        wait_sec=0.02,
        poll_interval=0.01,
        fl_running=False,
    )
    assert closed_res["ok"] is False
    assert closed_res["saved_to_disk"] is False
    assert closed_res["changed"] is False
    assert tracker.get_record(flp)["disk_ahead"] is True

    # 4) fl_dirty and changed=False -> do not record clean baseline, return ok=False!
    tracker.mark_reloaded(flp)
    dirty_res = tracker.prepare_save_handoff(
        flp,
        save_fn=lambda: {"ok": True},
        wait_sec=0.02,
        poll_interval=0.01,
        fl_running=True,
        fl_title="TargetBeat.flp* - FL Studio 2026",
    )
    assert dirty_res["ok"] is False
    assert dirty_res["saved_to_disk"] is False
    assert dirty_res["changed"] is False
    assert dirty_res["sync"]["state"] == "fl_dirty"

    # 5) wait_sec is clamped to 60.0s inside prepare_save_handoff.
    clock = [100.0]

    def fake_monotonic() -> float:
        return clock[0]

    def fake_sleep(sec: float) -> None:
        clock[0] += sec

    monkeypatch.setattr(project_sync.time, "monotonic", fake_monotonic)
    monkeypatch.setattr(project_sync.time, "sleep", fake_sleep)
    clamped = tracker.prepare_save_handoff(
        flp,
        save_fn=lambda: {"ok": True},
        wait_sec=9999.0,
        poll_interval=10.0,
        fl_running=True,
        fl_title="TargetBeat.flp - FL Studio 2026",
    )
    assert clamped["ok"] is True
    assert clock[0] - 100.0 == pytest.approx(60.0)


def test_execute_reload_handoff_load_confirmation_and_macos_confirm_sec(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path,
) -> None:
    """MR2-H4: Reject load_confirmed=False / loaded=False; pass confirm_load_sec=3.0 on running macOS default path."""
    monkeypatch.setattr(project_sync.sys, "platform", "darwin")
    monkeypatch.setattr(fl_windows.sys, "platform", "darwin")

    tracker = project_sync.ProjectSyncTracker()
    flp = _write_flp(tmp_path / "ConfirmMac.flp", b"v1")
    tracker.record_live_baseline(flp, version_id="v0001")
    _write_flp(flp, b"v2")
    tracker.record_disk_commit(flp, version_id="v0002", summary="Arp layer")

    # 1) Custom reopen_fn returning load_confirmed=False -> failure, disk_ahead preserved.
    res_lc_false = tracker.execute_reload_handoff(
        flp,
        fl_running=True,
        fl_title="ConfirmMac.flp - FL Studio 2026",
        reopen_fn=lambda _p: {"ok": True, "load_confirmed": False},
    )
    assert res_lc_false["ok"] is False
    assert res_lc_false["reloaded"] is False
    assert res_lc_false["sync"]["state"] == "disk_ahead"
    assert tracker.get_record(flp)["disk_ahead"] is True

    # 2) Custom reopen_fn returning loaded=False -> failure, disk_ahead preserved.
    res_loaded_false = tracker.execute_reload_handoff(
        flp,
        fl_running=True,
        fl_title="ConfirmMac.flp - FL Studio 2026",
        reopen_fn=lambda _p: {"ok": True, "loaded": False},
    )
    assert res_loaded_false["ok"] is False
    assert res_loaded_false["reloaded"] is False
    assert res_loaded_false["sync"]["state"] == "disk_ahead"
    assert tracker.get_record(flp)["disk_ahead"] is True

    # 3) Default fl_windows.reopen_project_in_fl on running macOS passes confirm_load_sec=3.0.
    seen_kwargs: list[dict[str, Any]] = []
    next_reply: dict[str, Any] = {"ok": True, "triggered": True, "load_confirmed": None}

    def fake_default_reopen(path: Path, *, wait_load_sec: float = 0.0, confirm_load_sec: float = 0.0) -> dict[str, Any]:
        seen_kwargs.append({"path": path, "wait_load_sec": wait_load_sec, "confirm_load_sec": confirm_load_sec})
        return dict(next_reply)

    monkeypatch.setattr(fl_windows, "reopen_project_in_fl", fake_default_reopen)

    # 3a) Unconfirmed (load_confirmed=None) -> do NOT call mark_reloaded, keep disk_ahead.
    unconf = tracker.execute_reload_handoff(
        flp, fl_running=True, fl_title="ConfirmMac.flp - FL Studio 2026",
    )
    assert seen_kwargs[-1]["confirm_load_sec"] == pytest.approx(3.0)
    assert unconf["reloaded"] is False
    assert unconf["manual_reload_required"] is True
    assert unconf["sync"]["state"] == "disk_ahead"
    assert tracker.get_record(flp)["disk_ahead"] is True

    # 3b) Explicit load error (load_confirmed=False) -> ok=False, reloaded=False, keep disk_ahead.
    next_reply = {"ok": True, "triggered": True, "load_confirmed": False}
    err_res = tracker.execute_reload_handoff(
        flp, fl_running=True, fl_title="ConfirmMac.flp - FL Studio 2026",
    )
    assert err_res["ok"] is False
    assert err_res["reloaded"] is False
    assert err_res["sync"]["state"] == "disk_ahead"
    assert tracker.get_record(flp)["disk_ahead"] is True

    # 3c) Confirmed (load_confirmed=True) -> marks reloaded and transitions to in_sync!
    next_reply = {"ok": True, "triggered": True, "load_confirmed": True}
    ok_res = tracker.execute_reload_handoff(
        flp, fl_running=True, fl_title="ConfirmMac.flp - FL Studio 2026",
    )
    assert ok_res["ok"] is True
    assert ok_res["reloaded"] is True
    assert ok_res["manual_reload_required"] is False
    assert ok_res["sync"]["state"] == "in_sync"
    assert tracker.get_record(flp)["disk_ahead"] is False


def test_posix_win32_simulation_and_linux_auto_reopen_gating(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path,
) -> None:
    """MR2-M3 & MR2-M4: POSIX win32 simulation uses PureWindowsPath & ntpath.normpath; Linux disables auto-reopen."""
    # 1) Simulate POSIX running with sys.platform == 'win32' (scoped so os.name restores immediately).
    with monkeypatch.context() as mp:
        mp.setattr(project_sync.sys, "platform", "win32")
        mp.setattr(project_sync.os, "name", "posix")
        pure = project_sync._pure_path(r"C:\Studio\Projects\DarkTrap.flp")
        k1 = project_sync._project_key(r"C:\Studio\Sub\..\Projects\DarkTrap.flp")
        k2 = project_sync._project_key("c:/studio/projects/darktrap.flp")
    assert pure.name == "DarkTrap.flp"
    assert pure.stem == "DarkTrap"
    assert pure.suffix == ".flp"
    assert k1 == k2 == "c:/studio/projects/darktrap.flp"

    # 2) Linux disables auto-reopen regardless of whether FL is running or closed.
    monkeypatch.setattr(project_sync.sys, "platform", "linux")
    monkeypatch.setattr(fl_windows.sys, "platform", "linux")

    tracker = project_sync.ProjectSyncTracker()
    flp = _write_flp(tmp_path / "LinuxBeat.flp", b"v1")
    st_closed = tracker.get_sync_status(flp, fl_running=False)
    assert st_closed["state"] == "fl_closed"
    assert st_closed["can_auto_reopen"] is False
    assert st_closed["reload_guidance"]["can_trigger_directly"] is False
    assert st_closed["reload_guidance"]["method"] == "unsupported"

    called: list[Path] = []
    rel = tracker.execute_reload_handoff(
        flp,
        fl_running=False,
        reopen_fn=lambda p: (called.append(p), {"ok": True})[1],
    )
    assert called == [], "Linux must never invoke auto-reopen"
    assert rel["reloaded"] is False
    assert rel["manual_reload_required"] is True
    assert rel["reload_guidance"]["can_trigger_directly"] is False
    assert "Windows" not in rel["hint"]


def test_sync_tools_reject_non_flp_suffix_and_cap_wait_sec(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path,
) -> None:
    """MR2-L4 & MR1-L3: Reject non-.flp files in _resolve_sync_path and cap wait_sec to [0, 60]."""
    from anyio import run
    from mcp.client import Client

    from fl_studio_mcp import server as server_mod
    from fl_studio_mcp.tools import project as project_tools

    txt = tmp_path / "notes.txt"
    txt.write_text("not an flp", encoding="utf-8")
    flp = _write_flp(tmp_path / "Valid.flp", b"FLhd-v1")

    with pytest.raises(ValueError, match=r"\.flp"):
        project_tools._resolve_sync_path(str(txt), mode="read")

    # Live-resolved non-.flp path is rejected too.
    monkeypatch.setattr(project_tools, "_resolve_project_path", lambda _p: (str(txt), None))
    with pytest.raises(ValueError, match=r"\.flp"):
        project_tools._resolve_sync_path(None, mode="read")

    # Via MCP surface: non-.flp rejected and wait_sec > 60 rejected by schema Field(ge=0.0, le=60.0).
    monkeypatch.setenv("FLMCP_TOOLSETS", "compact")
    monkeypatch.delenv("FLMCP_DISABLE_TOOLS", raising=False)
    monkeypatch.setattr(project_sync, "_is_fl_running", lambda: True)
    monkeypatch.setattr(project_sync, "_read_fl_title", lambda: "Valid.flp - FL Studio 2026")

    async def exercise() -> None:
        async with Client(server_mod.build_app()) as client:
            bad_ext = await client.call_tool(
                "fl_flp", {"action": "sync_status", "args": {"project_path": str(txt)}},
            )
            assert bad_ext.is_error
            assert ".flp" in bad_ext.content[0].text

            bad_wait = await client.call_tool(
                "fl_flp",
                {
                    "action": "sync_handoff",
                    "args": {"mode": "save_and_prepare", "project_path": str(flp), "wait_sec": 61.0},
                },
            )
            assert bad_wait.is_error

            neg_wait = await client.call_tool(
                "fl_flp",
                {
                    "action": "sync_handoff",
                    "args": {"mode": "save_and_prepare", "project_path": str(flp), "wait_sec": -0.5},
                },
            )
            assert neg_wait.is_error

    run(exercise)


def test_prepare_save_handoff_ignores_transient_zero_byte_truncation(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path,
) -> None:
    """Non-atomic truncate+write saves (e.g. FL Studio on NTFS) must not record an empty-file hash."""
    tracker = project_sync.ProjectSyncTracker()
    flp = _write_flp(tmp_path / "TruncateRace.flp", b"before-save-bytes")
    before_fp = project_sync.file_fingerprint(flp)
    after_bytes = b"settled-flp-payload-v2"

    # Simulate polling sequence: initial read (before), transient 0-byte truncation, then final settled write.
    empty_fp = {"exists": True, "size": 0, "mtime_ns": before_fp["mtime_ns"] + 100, "sha256": hashlib.sha256(b"").hexdigest()}
    final_fp = {"exists": True, "size": len(after_bytes), "mtime_ns": before_fp["mtime_ns"] + 200, "sha256": hashlib.sha256(after_bytes).hexdigest()}
    reads = iter([before_fp, empty_fp, empty_fp, final_fp, final_fp, final_fp, final_fp])
    monkeypatch.setattr(project_sync, "file_fingerprint", lambda _p: next(reads, final_fp))

    res = tracker.prepare_save_handoff(
        flp,
        save_fn=lambda: {"ok": True},
        wait_sec=1.0,
        poll_interval=0.005,
        fl_running=True,
        fl_title="TruncateRace.flp - FL Studio 2026",
    )
    assert res["ok"] is True
    assert res["saved_to_disk"] is True
    assert res["changed"] is True
    assert res["baseline_sha256"] == final_fp["sha256"]
    assert res["baseline_sha256"] != empty_fp["sha256"]


def test_sync_tracker_case_insensitive_lookup_after_linux_to_win32_switch(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path,
) -> None:
    """Case-insensitive platforms match records stored with mixed-case keys (e.g. from POSIX)."""
    tracker = project_sync.ProjectSyncTracker()
    flp = _write_flp(tmp_path / "MixedCase.flp", b"flp-v1")
    monkeypatch.setattr(project_sync.sys, "platform", "linux")
    tracker.record_live_baseline(flp, version_id="v0001", fl_title="MixedCase.flp - FL Studio 2026")
    _write_flp(flp, b"flp-v2")
    tracker.record_disk_commit(flp, version_id="v0002", summary="edit")

    monkeypatch.setattr(project_sync.sys, "platform", "win32")
    monkeypatch.setattr(fl_windows.sys, "platform", "win32")
    status = tracker.get_sync_status(flp, fl_running=True, fl_title="MixedCase.flp - FL Studio 2026")
    assert status["state"] == "disk_ahead"
    assert status["disk_version_id"] == "v0002"


def test_execute_reload_handoff_windows_opt_in_clean_restart(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path,
) -> None:
    """Opt-in allow_restart=True delegates to relaunch_fl_project_safely and syncs on success."""
    tracker = project_sync.ProjectSyncTracker()
    flp = _write_flp(tmp_path / "RestartMe.flp", b"flp-v1")
    monkeypatch.setattr(project_sync.sys, "platform", "win32")
    monkeypatch.setattr(fl_windows.sys, "platform", "win32")
    tracker.record_live_baseline(flp, version_id="v0001", fl_title="RestartMe.flp - FL Studio 2026")
    _write_flp(flp, b"flp-v2-updated")
    tracker.record_disk_commit(flp, version_id="v0002", summary="added drums")

    # 1) Refusal when dirty -> stays disk_ahead, ok=False.
    monkeypatch.setattr(
        fl_windows,
        "relaunch_fl_project_safely",
        lambda p, **kw: {"ok": False, "reloaded": False, "error": "unsaved_edits_in_fl", "hint": "Save first."},
    )
    refused = tracker.execute_reload_handoff(
        flp, fl_running=True, fl_title="RestartMe.flp* - FL Studio 2026", allow_restart=True,
    )
    assert refused["ok"] is False
    assert refused["reloaded"] is False
    assert refused["error"] == "unsaved_edits_in_fl"
    assert refused["manual_reload_required"] is True

    # 2) Clean restart succeeds -> marks reloaded and returns in_sync!
    seen_kwargs: list[dict[str, Any]] = []

    def fake_relaunch_ok(p: Path, **kw: Any) -> dict[str, Any]:
        seen_kwargs.append(dict(kw))
        return {
            "ok": True,
            "reloaded": True,
            "restarted": True,
            "load_confirmed": True,
            "project_path": str(p),
            "pid": 4242,
        }

    monkeypatch.setattr(fl_windows, "relaunch_fl_project_safely", fake_relaunch_ok)
    ok_res = tracker.execute_reload_handoff(
        flp, fl_running=True, fl_title="RestartMe.flp - FL Studio 2026", allow_restart=True,
    )
    assert seen_kwargs[-1]["confirm_relaunch_sec"] == pytest.approx(project_sync.DEFAULT_MACOS_REOPEN_CONFIRM_SEC)
    assert ok_res["ok"] is True
    assert ok_res["reloaded"] is True
    assert ok_res["restarted"] is True
    assert ok_res["manual_reload_required"] is False
    assert ok_res["sync"]["state"] == "in_sync"

    # 3) WR1-H3: Unconfirmed restart (load_confirmed=False) leaves disk_ahead intact!
    _write_flp(flp, b"flp-v3-unconfirmed")
    tracker.record_disk_commit(flp, version_id="v0003", summary="new synth")
    monkeypatch.setattr(
        fl_windows,
        "relaunch_fl_project_safely",
        lambda p, **kw: {
            "ok": True,
            "reloaded": False,
            "restarted": True,
            "restart_launched": True,
            "load_confirmed": False,
            "project_path": str(p),
            "pid": 4243,
        },
    )
    unconf = tracker.execute_reload_handoff(
        flp, fl_running=True, fl_title="RestartMe.flp - FL Studio 2026", allow_restart=True,
    )
    assert unconf["ok"] is True
    assert unconf["reloaded"] is False
    assert unconf["restart_launched"] is True
    assert unconf["load_confirmed"] is False
    assert unconf["manual_reload_required"] is True
    assert unconf["sync"]["state"] == "disk_ahead"
    rec = tracker.get_record(flp)
    assert rec is not None and rec["disk_ahead"] is True


def test_project_sync_clear_disk_only_and_equal_timestamp_touched_key_merge(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path,
) -> None:
    """WR1-M3: clear(flp_path) persists disk-only deletions without latent tombstones,
    touched_key prevents equal-timestamp stale overwrites, and OSError is handled."""
    state_root = tmp_path / "sync_state"
    flp_a = _write_flp(tmp_path / "TrackA.flp", b"a-v1")
    flp_b = _write_flp(tmp_path / "TrackB.flp", b"b-v1")

    # 1. Peer A persists TrackA; Peer B (started earlier, without TrackA in memory) clears TrackA.
    peer_b = project_sync.ProjectSyncTracker(persist=True, state_dir=state_root)
    peer_a = project_sync.ProjectSyncTracker(persist=True, state_dir=state_root)
    peer_a.record_live_baseline(flp_a, version_id="v0001")
    assert peer_b.get_record(flp_a) is None

    removed = peer_b.clear(flp_a)
    assert removed == 1
    assert project_sync.ProjectSyncTracker(persist=True, state_dir=state_root).get_record(flp_a) is None

    # No latent _deleted_keys left in peer_b: if peer_a recreates TrackA and peer_b writes TrackB,
    # TrackA MUST remain persisted on disk!
    peer_a.record_live_baseline(flp_a, version_id="v0002")
    peer_b.record_live_baseline(flp_b, version_id="v0001")
    reloaded = project_sync.ProjectSyncTracker(persist=True, state_dir=state_root)
    assert reloaded.get_record(flp_a) is not None
    assert reloaded.get_record(flp_a)["live_version_id"] == "v0002"
    assert reloaded.get_record(flp_b) is not None

    # Clearing a nonexistent key does not fail and returns 0.
    missing_flp = tmp_path / "NeverTracked.flp"
    assert peer_b.clear(missing_flp) == 0

    # 2. Equal-timestamp tie breaking: untouched stale local record must NOT overwrite peer update!
    tie_root = tmp_path / "sync_state_tie"
    frozen_ts = time.time() + 100.0
    monkeypatch.setattr(project_sync.time, "time", lambda: frozen_ts)

    t1 = project_sync.ProjectSyncTracker(persist=True, state_dir=tie_root)
    t2 = project_sync.ProjectSyncTracker(persist=True, state_dir=tie_root)
    t1.record_live_baseline(flp_a, version_id="v0001")
    # Both t1 and t2 hold TrackA at frozen_ts (disk_ahead=False).
    t2._projects = copy.deepcopy(t1._projects)

    # t1 commits TrackA at the EXACT same frozen_ts (disk_ahead=True, v0002).
    _write_flp(flp_a, b"a-v2-peer")
    t1.record_disk_commit(flp_a, version_id="v0002", summary="Peer bass edit")

    # t2 writes TrackB (touched_key=TrackB) while holding stale TrackA at the same frozen_ts.
    t2.record_live_baseline(flp_b, version_id="v0003")

    final_reader = project_sync.ProjectSyncTracker(persist=True, state_dir=tie_root)
    rec_a = final_reader.get_record(flp_a)
    rec_b = final_reader.get_record(flp_b)
    assert rec_a is not None and rec_a["disk_ahead"] is True and rec_a["disk_version_id"] == "v0002"
    assert rec_b is not None and rec_b["live_version_id"] == "v0003"

    # 3. OSError during persist is caught cleanly without raising.
    def _io_boom(*_a: Any, **_kw: Any) -> Any:
        raise OSError("disk full")

    monkeypatch.setattr(state_store, "update_state", _io_boom)
    res_io = t1.record_live_baseline(flp_b, version_id="v0004")
    assert res_io["ok"] is True


def _song_flp(path: Path, title: str, extra: bytes = b"") -> Path:
    name = (title + "\0").encode("utf-16le")
    body = bytes([199, 12]) + b"26.2.3.5893\0" + bytes([194, len(name)]) + name + extra
    path.write_bytes(b"FLhd" + (6).to_bytes(4, "little") + bytes([0, 0, 1, 0, 96, 0])
                     + b"FLdt" + len(body).to_bytes(4, "little") + body)
    return path


def test_window_title_can_be_the_song_title(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """FL shows the song title from Project info in place of the file name."""
    monkeypatch.setattr(project_sync.sys, "platform", "win32")
    tracker = project_sync.ProjectSyncTracker(persist=False)
    flp = _song_flp(tmp_path / "beat_v7.flp", "Night Drive")
    tracker.record_live_baseline(flp)

    def state(title: str) -> str:
        return tracker.get_sync_status(flp, fl_running=True, fl_title=title)["state"]

    assert state("Night Drive - FL Studio 2026") == "in_sync"
    assert state("beat_v7.flp - FL Studio 2026") == "in_sync"
    assert state("Morning Drive - FL Studio 2026") == "different_project"
    assert state("Night Drive.flp - FL Studio 2026") == "different_project"  # a file name, so another file
    # A new save with another title is read again.
    _song_flp(flp, "Morning Drive")
    tracker.record_live_baseline(flp)
    assert state("Morning Drive - FL Studio 2026") == "in_sync"
    assert state("Night Drive - FL Studio 2026") == "different_project"


def test_save_that_did_not_reach_the_file_is_reported(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """Two files can share a song title, so FL may have saved the other one."""
    monkeypatch.setattr(project_sync.sys, "platform", "win32")
    tracker = project_sync.ProjectSyncTracker(persist=False)
    flp = _song_flp(tmp_path / "a.flp", "Night Drive")
    other = _song_flp(tmp_path / "b.flp", "Night Drive")
    tracker.record_live_baseline(flp)
    result = tracker.prepare_save_handoff(
        flp, save_fn=lambda: (_song_flp(other, "Night Drive", b"\x15\x02"), {"ok": True})[1],
        fl_running=True, fl_title="Night Drive - FL Studio 2026", has_unsaved_edits=True, wait_sec=0.2,
    )
    assert result["ok"] is False and result["error"] == "save_not_detected"
    assert "another file" in result["hint"]


def test_sync_handoff_save_and_prepare_probes_changed_flag_even_when_stale_wake_only(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path,
) -> None:
    """Wake-only FL 2026 bridges report is_connected()==False after 5s idle; save_and_prepare
    must still probe project.changedFlag so save_not_detected works."""
    from fl_studio_mcp.tools import project as project_tools

    monkeypatch.setattr(project_sync.sys, "platform", "win32")
    tracker = project_sync.ProjectSyncTracker(persist=False)
    flp = _song_flp(tmp_path / "a.flp", "Night Drive")
    tracker.record_live_baseline(flp)

    calls: list[str] = []

    class WakeOnlyClient:
        def is_connected(self) -> bool:
            return False  # stale heartbeat on wake-only FL 2026

        def call(self, action: str, **_params: Any) -> dict[str, Any]:
            calls.append(action)
            if action == "project.changedFlag":
                return {"ok": True, "changed": True, "flag": 1}
            if action == "project.save":
                return {"ok": True}
            return {"ok": True}

    monkeypatch.setattr(project_tools, "get_client", lambda: WakeOnlyClient())
    monkeypatch.setattr(project_tools, "_resolve_sync_path", lambda p, mode="read": (flp, None))
    monkeypatch.setattr(project_tools, "_safe_record_console_sync", lambda _s: None)
    monkeypatch.setattr(project_sync, "_is_fl_running", lambda: True)
    monkeypatch.setattr(project_sync, "_read_fl_title", lambda: "Night Drive - FL Studio 2026")
    monkeypatch.setattr(project_sync, "get_sync_tracker", lambda: tracker)

    registered: dict[str, Any] = {}

    class _Reg:
        def read(self, *_a: Any, **_kw: Any) -> Any:
            return lambda fn: registered.setdefault(fn.__name__, fn)

        write = read

    from fl_studio_mcp.tools.project import _sync as sync_tools

    sync_tools.register(_Reg())
    res = registered["project_sync_handoff"](mode="save_and_prepare", project_path=str(flp), wait_sec=0.1)
    assert "project.changedFlag" in calls
    assert res["ok"] is False and res["error"] == "save_not_detected"
