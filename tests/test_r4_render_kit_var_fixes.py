"""Regression tests for R4 review findings across render, setup, kit_builder, variations and release CI."""

from __future__ import annotations

import errno
import io
import json
import math
import os
import re
import struct
import subprocess
import sys
import threading
import time
import wave
import zipfile
from pathlib import Path
from typing import Any

import pytest

from fl_studio_mcp import __version__, cli, fl_render, flp_builder, kit_builder, paths, setup_service, variations


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _valid_wav_bytes(frames: int = 128) -> bytes:
    data_size = frames * 4
    fmt = struct.pack("<4sIHHIIHH", b"fmt ", 16, 1, 2, 44100, 44100 * 4, 4, 16)
    data = struct.pack("<4sI", b"data", data_size) + bytes(data_size)
    return struct.pack("<4sI4s", b"RIFF", 4 + len(fmt) + len(data), b"WAVE") + fmt + data


def _valid_zip_bytes() -> bytes:
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as zf:
        zf.writestr(zipfile.ZipInfo("song.flp", date_time=(2026, 1, 1, 0, 0, 0)), b"project")
    return buf.getvalue()


def _fake_audio(fmt: str) -> bytes:
    return {
        "wav": _valid_wav_bytes(),
        "mp3": b"ID3" + b"\0" * 200,
        "flac": b"fLaC" + b"\0" * 17 + b"\x01\0\0\x10\0" + b"\0" * 80,
        "ogg": b"OggS\0\x04" + b"\0" * 100,
    }[fmt]


def _write_pcm_wav(path: Path, *, rate: int = 44100, sec: float = 0.2, channels: int = 1) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    frames = int(rate * sec)
    samples = bytearray()
    for i in range(frames):
        v = int(12000 * math.sin(2 * math.pi * 110.0 * i / rate))
        for _ in range(channels):
            samples += v.to_bytes(2, "little", signed=True)
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(channels)
        wf.setsampwidth(2)
        wf.setframerate(rate)
        wf.writeframes(bytes(samples))
    return path


def _scratch_flp(path: Path) -> Path:
    flp_builder.build_flp(
        path,
        tempo=140.0,
        title="Scratch",
        channels=[{"name": "Kick", "kind": "sampler", "mixer_track": 1}],
        patterns=[{
            "index": 1,
            "name": "Pat1",
            "notes": [{"channel": 0, "midi": 60, "start_bar": 0.0, "length_bars": 0.25}],
        }],
        dry_run=False,
    )
    return path


# ---------------------------------------------------------------------------
# 1. fl_render.py regressions
# ---------------------------------------------------------------------------

def test_export_zip_snapshots_preexisting_zips_and_ignores_unrelated(tmp_path, monkeypatch, run_fl_with):
    project = tmp_path / "song.flp"
    project.write_bytes(b"flp")
    unrelated = tmp_path / "unrelated.zip"
    unrelated.write_bytes(_valid_zip_bytes())
    preexisting_prefix = tmp_path / "song_old_backup.zip"
    preexisting_prefix.write_bytes(_valid_zip_bytes())

    monkeypatch.setattr(fl_render, "executable", lambda: Path("FL64.exe"))
    monkeypatch.setattr(fl_render, "fl_instance_count", lambda: 0)
    monkeypatch.setattr(fl_render.sys, "platform", "win32")

    # Case A: FL /Z creates nothing -> must NOT steal unrelated.zip or preexisting song_old_backup.zip.
    def run_no_zip(args, **opts):
        if args[1].startswith("/Z"):
            return subprocess.CompletedProcess(args, 0)
        (Path(args[3][2:]) / "mix.wav").write_bytes(_valid_wav_bytes())
        return subprocess.CompletedProcess(args, 0)

    run_fl_with(run_no_zip)
    res = fl_render.render(project, export_zip=True)
    assert not res["ok"]
    assert unrelated.is_file() and preexisting_prefix.is_file()

    # Case B: FL /Z creates an unrelated new zip whose stem doesn't start with project.stem -> rejected.
    other_new = tmp_path / "completely_different.zip"

    def run_other_zip(args, **opts):
        if args[1].startswith("/Z"):
            other_new.write_bytes(_valid_zip_bytes())
            return subprocess.CompletedProcess(args, 0)
        (Path(args[3][2:]) / "mix.wav").write_bytes(_valid_wav_bytes())
        return subprocess.CompletedProcess(args, 0)

    run_fl_with(run_other_zip)
    res2 = fl_render.render(project, export_zip=True)
    assert not res2["ok"]
    assert other_new.is_file()

    # Case C: FL /Z creates a fresh zip starting with project.stem (e.g. song_export.zip) -> accepted!
    def run_prefixed_zip(args, **opts):
        if args[1].startswith("/Z"):
            (tmp_path / "song_export.zip").write_bytes(_valid_zip_bytes())
            return subprocess.CompletedProcess(args, 0)
        (Path(args[3][2:]) / "mix.wav").write_bytes(_valid_wav_bytes())
        return subprocess.CompletedProcess(args, 0)

    run_fl_with(run_prefixed_zip)
    res3 = fl_render.render(project, export_zip=True)
    assert res3["ok"] and Path(res3["zip_path"]).read_bytes() == _valid_zip_bytes()
    assert unrelated.is_file() and preexisting_prefix.is_file()


def test_find_project_zip_tolerates_coarse_ntfs_mtime_lag(tmp_path):
    project = tmp_path / "song.flp"
    project.write_bytes(b"flp")
    old_zip = tmp_path / "song_old.zip"
    old_zip.write_bytes(_valid_zip_bytes())
    pre_zips = fl_render._snapshot_zips(tmp_path)

    fresh_zip = tmp_path / "song_fresh.zip"
    fresh_zip.write_bytes(_valid_zip_bytes())
    # Simulate Windows NTFS coarse ~15.6 ms tick lagging behind time.time_ns() by 20 ms.
    start_ns = fresh_zip.stat().st_mtime_ns + 20_000_000
    assert fl_render._find_project_zip(project, start_ns, pre_zips) == fresh_zip


def test_export_zip_cross_drive_fallback_copy_and_unlink(tmp_path, monkeypatch):
    src = tmp_path / "from.zip"
    src.write_bytes(_valid_zip_bytes())
    dst = tmp_path / "staging" / "project.zip"
    dst.parent.mkdir()

    real_replace = os.replace

    def fake_replace(a, b):
        if Path(a) == src and Path(b) == dst:
            raise OSError(errno.EXDEV, "Invalid cross-device link")
        return real_replace(a, b)

    monkeypatch.setattr(fl_render.os, "replace", fake_replace)
    fl_render._move_to_staging(src, dst)
    assert dst.read_bytes() == _valid_zip_bytes()
    assert not src.exists()

    # Failure during copy leaves source intact and cleans up temp file.
    src2 = tmp_path / "from2.zip"
    src2.write_bytes(b"important")
    dst2 = tmp_path / "staging" / "project2.zip"

    def fail_copy(_r, _w):
        raise OSError("disk full")

    monkeypatch.setattr(fl_render.os, "replace", lambda a, b: (_ for _ in ()).throw(OSError(errno.EXDEV, "exdev")))
    monkeypatch.setattr(fl_render.shutil, "copyfileobj", fail_copy)
    with pytest.raises(OSError, match="disk full"):
        fl_render._move_to_staging(src2, dst2)
    assert src2.read_bytes() == b"important"
    assert not dst2.exists()
    assert list(dst2.parent.glob(".flmcp-zip-*")) == []


def test_export_zip_finally_cleans_partial_and_retries_backup_restore(tmp_path, monkeypatch):
    project = tmp_path / "track.flp"
    project.write_bytes(b"flp")
    old_zip = project.with_suffix(".zip")
    old_zip.write_bytes(b"ORIGINAL_ZIP")
    staging = tmp_path / "stage"
    staging.mkdir()

    monkeypatch.setattr(fl_render.time, "sleep", lambda _s: None)

    # FL writes a partial corrupt zip then raises TimeoutExpired; backup restore fails twice then succeeds.
    def fake_invoke(args, **kw):
        old_zip.write_bytes(b"PARTIAL_CORRUPT")
        raise subprocess.TimeoutExpired(args, 1.0)

    monkeypatch.setattr(fl_render, "_invoke", fake_invoke)
    real_replace = os.replace
    restore_attempts = {"n": 0}

    def flaky_replace(a, b):
        if Path(b) == old_zip and ".flmcp-" in Path(a).name:
            restore_attempts["n"] += 1
            if restore_attempts["n"] <= 2:
                raise PermissionError("locked")
        return real_replace(a, b)

    monkeypatch.setattr(fl_render.os, "replace", flaky_replace)
    warnings: list[str] = []
    with pytest.raises(subprocess.TimeoutExpired):
        fl_render._export_project_zip(Path("FL64.exe"), project, "/", staging, timeout_sec=1.0,
                                      cancel_event=None, warnings=warnings)
    assert restore_attempts["n"] == 3
    assert old_zip.read_bytes() == b"ORIGINAL_ZIP"
    assert warnings == []

    # When all 5 restore attempts fail, a clear warning is surfaced.
    def always_fail_restore(a, b):
        if Path(b) == old_zip and ".flmcp-" in Path(a).name:
            raise PermissionError("still locked")
        return real_replace(a, b)

    monkeypatch.setattr(fl_render.os, "replace", always_fail_restore)
    warnings2: list[str] = []
    with pytest.raises(subprocess.TimeoutExpired):
        fl_render._export_project_zip(Path("FL64.exe"), project, "/", staging, timeout_sec=1.0,
                                      cancel_event=None, warnings=warnings2)
    assert len(warnings2) == 1 and "Could not restore" in warnings2[0]


def test_darwin_partial_format_grace_triggers_fallback(tmp_path, monkeypatch):
    project = tmp_path / "mac.flp"
    project.write_bytes(b"flp")
    monkeypatch.setattr(fl_render, "executable", lambda: Path("OsxFL"))
    monkeypatch.setattr(fl_render, "fl_instance_count", lambda: 0)
    monkeypatch.setattr(fl_render.sys, "platform", "darwin")
    monkeypatch.setattr(fl_render, "_DARWIN_POLL_SEC", 0.01)
    monkeypatch.setattr(fl_render, "_DARWIN_STABLE_SEC", 0.02)
    monkeypatch.setattr(fl_render, "_DARWIN_PARTIAL_GRACE_SEC", 0.04)

    calls: list[list[str]] = []

    class PartialStayOpenProc:
        def __init__(self, args, **opts):
            assert opts.get("start_new_session") is True
            calls.append(list(args))
            out_dir = Path(args[3][2:])
            self._rc = None
            if args[2] == "-Ewav,mp3":
                # Only writes wav and stays open (simulates OsxFL ignoring second format).
                (out_dir / "mix.wav").write_bytes(_valid_wav_bytes())
            elif args[2] == "-Emp3":
                (out_dir / "mix.mp3").write_bytes(_fake_audio("mp3"))
                self._rc = 0

        def poll(self):
            return self._rc

        def terminate(self):
            self._rc = -15

        def kill(self):
            self._rc = -9

        def wait(self, timeout=None):
            return self._rc

    monkeypatch.setattr(fl_render.subprocess, "Popen", PartialStayOpenProc)
    res = fl_render.render(project, formats=["wav", "mp3"], timeout_sec=5.0)
    assert res["ok"], res
    assert [c[2] for c in calls] == ["-Ewav,mp3", "-Emp3"]
    assert (tmp_path / "mac.wav").is_file() and (tmp_path / "mac.mp3").is_file()
    assert "rendered separately" in res.get("note", "")


def test_stop_process_posix_killpg_and_windows_taskkill_and_oserror(monkeypatch):
    # Windows path: uses taskkill /T /F /PID when process lingers and swallows OSError from kill/terminate.
    taskkill_cmds: list[list[str]] = []

    def fake_run(cmd, **kw):
        taskkill_cmds.append(list(cmd))
        return subprocess.CompletedProcess(cmd, 1)

    class StubbornWinProc:
        pid = 4242

        def poll(self):
            return None

        def terminate(self):
            raise OSError("already gone")

        def kill(self):
            raise OSError("already gone")

        def wait(self, timeout=None):
            raise subprocess.TimeoutExpired("FL64.exe", timeout or 1)

    monkeypatch.setattr(fl_render.sys, "platform", "win32")
    monkeypatch.setattr(fl_render.subprocess, "run", fake_run)
    fl_render._stop_process(StubbornWinProc(), grace_sec=0.01)
    assert any(cmd[:3] == ["taskkill", "/T", "/F"] and "4242" in cmd for cmd in taskkill_cmds)

    # POSIX path: calls os.killpg when available, falls back on OSError.
    killpg_calls: list[tuple[int, int]] = []

    def fake_killpg(pgid, sig):
        killpg_calls.append((pgid, sig))
        if len(killpg_calls) == 1:
            return None
        raise OSError("no such group")

    class StubbornPosixProc:
        pid = 7777
        killed = False

        def poll(self):
            return None

        def terminate(self):
            pass

        def kill(self):
            self.killed = True

        def wait(self, timeout=None):
            raise subprocess.TimeoutExpired("OsxFL", timeout or 1)

    monkeypatch.setattr(fl_render.sys, "platform", "darwin")
    monkeypatch.setattr(fl_render.os, "killpg", fake_killpg, raising=False)
    proc = StubbornPosixProc()
    fl_render._stop_process(proc, grace_sec=0.01)
    assert len(killpg_calls) == 2 and killpg_calls[0][0] == 7777
    assert proc.killed is True


def test_format_normalization_single_formats_multi_deadline_and_pre_replace_cancel(tmp_path, monkeypatch, run_fl_with):
    project = tmp_path / "norm.flp"
    project.write_bytes(b"flp")
    monkeypatch.setattr(fl_render, "executable", lambda: Path("FL64.exe"))
    monkeypatch.setattr(fl_render, "fl_instance_count", lambda: 0)
    monkeypatch.setattr(fl_render.sys, "platform", "win32")

    def ok_run(args, **opts):
        if args[1].startswith("/Z"):
            project.with_suffix(".zip").write_bytes(_valid_zip_bytes())
            return subprocess.CompletedProcess(args, 0)
        for fmt in args[2][2:].split(","):
            (Path(args[3][2:]) / f"mix.{fmt}").write_bytes(_fake_audio(fmt))
        return subprocess.CompletedProcess(args, 0)

    run_fl_with(ok_run)

    # Format normalization (uppercase / leading dot).
    r1 = fl_render.render(project, format=".WAV")
    assert r1["ok"] and r1["format"] == "wav"

    # Single-element `formats=["wav"]` sets multi=True (directory output + `outputs` dict).
    out_dir = tmp_path / "dir_out"
    out_dir.mkdir()
    r2 = fl_render.render(project, out_dir, formats=["WAV"])
    assert r2["ok"] and r2["formats"] == ["wav"] and "wav" in r2["outputs"]
    assert Path(r2["outputs"]["wav"]["path"]) == out_dir / "norm.wav"

    # Shared deadline prevents fallback /Z from getting a full second timeout after time expires.
    clock = [100.0]
    monkeypatch.setattr(fl_render.time, "monotonic", lambda: clock[0])
    launches: list[str] = []

    def slow_run(args, **opts):
        launches.append(args[1])
        clock[0] += 12.0  # exceeds 10s budget during first run
        (Path(args[3][2:]) / "mix.wav").write_bytes(_valid_wav_bytes())
        return subprocess.CompletedProcess(args, 0)

    run_fl_with(slow_run)
    r3 = fl_render.render(project, export_zip=True, timeout_sec=10.0)
    assert not r3["ok"] and "timed out" in r3["error"].lower()
    assert launches == ["/Rmix"]  # /Z never even launched because shared deadline expired!

    # Cancellation right before final os.replace preserves existing destination file!
    monkeypatch.setattr(fl_render.time, "monotonic", time.monotonic)
    existing = tmp_path / "protected.wav"
    existing.write_bytes(b"KEEP_ME")
    cancel = threading.Event()

    class FastProc:
        def __init__(self, args, **opts):
            (Path(args[3][2:]) / "mix.wav").write_bytes(_valid_wav_bytes())
            self._rc = 0

        def poll(self):
            return self._rc

        def wait(self, timeout=None):
            return self._rc

    monkeypatch.setattr(fl_render.subprocess, "Popen", FastProc)

    def cancel_on_validate(_frac, stage):
        if stage == "validating":
            cancel.set()

    r4 = fl_render.render(project, existing, cancel_event=cancel, progress_cb=cancel_on_validate)
    assert r4["cancelled"] is True and not r4["ok"]
    assert existing.read_bytes() == b"KEEP_ME"


def test_render_queue_eviction_result_copy_and_baseexception_recovery(tmp_path, monkeypatch):
    project = tmp_path / "q.flp"
    project.write_bytes(b"flp")
    monkeypatch.setattr(fl_render, "executable", lambda: Path("FL64.exe"))
    monkeypatch.setattr(fl_render, "fl_instance_count", lambda: 0)
    monkeypatch.setattr(fl_render.sys, "platform", "win32")

    class CustomFatal(BaseException):
        pass

    counter = {"n": 0}

    def fake_render(flp_path, output_path=None, **kw):
        counter["n"] += 1
        if counter["n"] == 1:
            raise CustomFatal("simulated fatal abort")
        return {"ok": True, "output_path": str(output_path or flp_path), "seq": counter["n"]}

    monkeypatch.setattr(fl_render, "render", fake_render)
    seen_exc: list[type[BaseException]] = []
    monkeypatch.setattr(threading, "excepthook", lambda args: seen_exc.append(args.exc_type))
    q = fl_render.RenderQueue(max_retained=2)

    j1 = q.submit(str(project), str(tmp_path / "1.wav"))
    r1 = q.wait(j1, timeout=5)
    assert r1 is not None and r1["ok"] is False and "CustomFatal" in r1["error"]

    # Queue must NOT be deadlocked after BaseException!
    j2 = q.submit(str(project), str(tmp_path / "2.wav"))
    r2 = q.wait(j2, timeout=5)
    assert r2 is not None and r2["ok"] is True

    # Mutating returned dict does not mutate internal state.
    r2["ok"] = False
    assert q.status(j2)["result"]["ok"] is True

    # Submit 2 more jobs -> max_retained=2 evicts j1 and j2 (and cleans _events).
    j3 = q.submit(str(project), str(tmp_path / "3.wav"))
    assert q.wait(j3, timeout=5)["ok"] is True
    j4 = q.submit(str(project), str(tmp_path / "4.wav"))
    assert q.wait(j4, timeout=5)["ok"] is True
    with q._lock:
        assert len(q._jobs) == 2
        assert len(q._events) == 2
        assert j1 not in q._jobs and j1 not in q._events
        assert j2 not in q._jobs and j2 not in q._events
        assert set(q._jobs) == {j3, j4}


# ---------------------------------------------------------------------------
# 2. setup_service.py + cli.py regressions
# ---------------------------------------------------------------------------

def test_cli_script_version_handles_bom_single_quotes_and_bad_bytes(tmp_path):
    p1 = tmp_path / "bom_single.py"
    p1.write_bytes(b"\xef\xbb\xbfBRIDGE_VERSION = '2.3.4'\n")
    assert cli.script_version(p1) == "2.3.4"

    p2 = tmp_path / "invalid_utf8.py"
    p2.write_bytes(b"# \xff\xfe comment\nBRIDGE_VERSION = \"3.4.5\"\n")
    assert cli.script_version(p2) == "3.4.5"

    assert cli.script_version(tmp_path / "missing.py") is None


def test_setup_service_r4_checks_errors_and_dry_run(tmp_path, monkeypatch):
    monkeypatch.setattr(sys, "platform", "win32")
    monkeypatch.setenv("FLMCP_USER_DATA_DIR", str(tmp_path / "Image-Line"))
    for var in ("FLMCP_BRIDGE_DIR", "FLMCP_MIDI_PORT"):
        monkeypatch.delenv(var, raising=False)
    paths.settings_dir().mkdir(parents=True)

    monkeypatch.setattr(cli, "fl_instance_count", lambda: 0)
    monkeypatch.setattr(cli, "midi_output_names", lambda: ["fLMCP"])
    monkeypatch.setattr(cli, "loopmidi_exe", lambda: Path("loopMIDI.exe"))
    monkeypatch.setattr(cli, "installed_fl_version", lambda: (0, 0, 0))
    monkeypatch.setattr(cli, "patch_mine_status", lambda: {"path": "pm", "exists": False, "patches": None})
    monkeypatch.setattr(cli, "audio_extra_status", lambda modules=None: {m: True for m in modules})
    monkeypatch.setattr(setup_service, "capture_backends", lambda: {"platform": "win32"})

    # (0, 0, 0) must NOT trigger FL security notice.
    cap = setup_service.capability_report()
    assert "fl_security_notice" not in cap

    # _assign_controller catches OSError and returns structured error.
    monkeypatch.setattr(cli, "enable_fl_controller", lambda _p: (_ for _ in ()).throw(PermissionError("reg denied")))
    res_assign = setup_service._assign_controller("fLMCP", dry_run=False, fl_running=0, force=False)
    assert res_assign["assigned"] is False and "reg denied" in res_assign["error"]

    # Unreadable registry -> _controller_rows returns (rows, error); setup_check reports non-fixable diagnostic.
    monkeypatch.setattr(cli, "fl_midi_inputs", lambda: (_ for _ in ()).throw(PermissionError("cannot read reg")))
    rows, err = setup_service._controller_rows()
    assert rows == [] and err and "cannot read reg" in err
    chk = setup_service.setup_check()
    issues = {i["id"]: i for i in chk["issues"]}
    assert "controller_settings_unreadable" in issues
    assert issues["controller_settings_unreadable"]["fixable"] is False
    assert "controller_not_assigned" not in issues

    # Wrong port assigned -> controller_not_assigned even though enabled+script_type.
    monkeypatch.setattr(cli, "fl_midi_inputs", lambda: [
        {"fl": "FL Studio 26", "port": "WrongPort", "Type": "-3", "ScriptFolder": "fLMCP Bridge", "Enabled": "1"}
    ])
    chk_wrong = setup_service.setup_check()
    issues_wrong = {i["id"]: i for i in chk_wrong["issues"]}
    assert "controller_not_assigned" in issues_wrong
    assert "WrongPort" in issues_wrong["controller_not_assigned"]["message"]
    assert "fl_setup(action='fix')" in issues_wrong["controller_not_assigned"]["fix"]

    # Older FL assigned, newest installed FL lacks assignment -> warning!
    monkeypatch.setattr(cli, "installed_fl_version", lambda: (26, 2, 0))
    monkeypatch.setattr(cli, "fl_midi_inputs", lambda: [
        {"fl": "FL Studio 24", "port": "fLMCP", "Type": "-3", "ScriptFolder": "fLMCP Bridge", "Enabled": "1"}
    ])
    chk_old = setup_service.setup_check()
    issues_old = {i["id"]: i for i in chk_old["issues"]}
    assert "controller_not_assigned" not in issues_old
    assert "controller_missing_in_newest_fl" in issues_old
    assert issues_old["controller_missing_in_newest_fl"]["severity"] == "warning"

    # Non-finite heartbeat ts -> age_sec is None, stopped_cleanly False, strict JSON-safe.
    monkeypatch.setattr(cli, "_read_heartbeat", lambda _p: {"ts": float("nan"), "bridge_version": __version__})
    chk_nan = setup_service.setup_check()
    assert chk_nan["checks"]["heartbeat"]["age_sec"] is None
    assert chk_nan["checks"]["heartbeat"]["stopped_cleanly"] is False
    json.dumps(chk_nan, allow_nan=False)

    # setup_fix: loopMIDI failure sets done=False; dry_run with FL opening mid-flight omits would_do.
    monkeypatch.setattr(cli, "midi_output_names", lambda: [])
    monkeypatch.setattr(cli, "fl_midi_inputs", lambda: [])
    monkeypatch.setattr(cli, "ensure_loopmidi_port", lambda p: f"registered port '{p}'. Restart loopMIDI.")
    monkeypatch.setattr(cli, "enable_fl_controller", lambda p: [f"k/{p}"])
    fix_fail = setup_service.setup_fix()
    lm_action = next(a for a in fix_fail["actions"] if a["action"] == "create_loopmidi_port")
    assert lm_action["done"] is False

    # Dry run where FL becomes running before _assign_controller -> must NOT set would_do=True.
    inst_seq = iter([0, 1])
    monkeypatch.setattr(cli, "fl_instance_count", lambda: next(inst_seq, 1))
    dry_fix = setup_service.setup_fix(dry_run=True)
    assign_act = next(a for a in dry_fix["actions"] if a["action"] == "assign_controller")
    assert assign_act.get("skipped") == "fl_running"
    assert not assign_act.get("would_do")
    assert any("Dry run" in s and "fl_setup(action='fix'" in s for s in dry_fix["next_steps"])

    # setup_install_bridge(dry_run=True) returns dry-run-appropriate next_steps.
    monkeypatch.setattr(cli, "fl_instance_count", lambda: 0)
    dry_inst = setup_service.setup_install_bridge(dry_run=True)
    assert any("Dry run" in s and "fl_setup(action='install_bridge'" in s for s in dry_inst["next_steps"])


# ---------------------------------------------------------------------------
# 3. kit_builder.py regressions
# ---------------------------------------------------------------------------

def test_read_wav_frames_data_before_fmt_extensible_bounded_and_nan(tmp_path, monkeypatch):
    # 1) `data`-before-`fmt ` WAV!
    pcm_data = struct.pack("<hhhh", 1000, -1000, 2000, -2000)
    fmt_body = struct.pack("<HHIIHH", 1, 1, 44100, 88200, 2, 16)
    data_chunk = b"data" + struct.pack("<I", len(pcm_data)) + pcm_data
    fmt_chunk = b"fmt " + struct.pack("<I", len(fmt_body)) + fmt_body
    wav_dbf = tmp_path / "data_first.wav"
    wav_dbf.write_bytes(b"RIFF" + struct.pack("<I", 4 + len(data_chunk) + len(fmt_chunk)) + b"WAVE"
                        + data_chunk + fmt_chunk)

    # Guard: Path.read_bytes must NEVER be called!
    monkeypatch.setattr(Path, "read_bytes", lambda self: (_ for _ in ()).throw(AssertionError("read_bytes used!")))
    l, r, sr = kit_builder._read_wav_frames(wav_dbf)
    assert sr == 44100 and len(l) == 4 and l == r

    # 2) WAVE_FORMAT_EXTENSIBLE: valid PCM GUID passes, bogus GUID with PCM tag prefix fails!
    ext_valid = (
        struct.pack("<HHIIHHHHI", 0xFFFE, 1, 44100, 88200, 2, 16, 22, 16, 0)
        + kit_builder._KSDATAFORMAT_SUBTYPE_PCM
    )
    wav_ext_ok = tmp_path / "ext_ok.wav"
    wav_ext_ok.write_bytes(
        b"RIFF" + struct.pack("<I", 4 + 8 + len(ext_valid) + len(data_chunk)) + b"WAVE"
        + b"fmt " + struct.pack("<I", len(ext_valid)) + ext_valid + data_chunk
    )
    l2, _, sr2 = kit_builder._read_wav_frames(wav_ext_ok)
    assert sr2 == 44100 and len(l2) == 4

    bogus_guid = b"\x01\x00\x00\x00" + b"\xde\xad\xbe\xef" * 3
    ext_bad = struct.pack("<HHIIHHHHI", 0xFFFE, 1, 44100, 88200, 2, 16, 22, 16, 0) + bogus_guid
    wav_ext_bad = tmp_path / "ext_bad.wav"
    wav_ext_bad.write_bytes(
        b"RIFF" + struct.pack("<I", 4 + 8 + len(ext_bad) + len(data_chunk)) + b"WAVE"
        + b"fmt " + struct.pack("<I", len(ext_bad)) + ext_bad + data_chunk
    )
    with pytest.raises(ValueError, match="SubFormat GUID"):
        kit_builder._read_wav_frames(wav_ext_bad)

    # 3) Non-finite float samples (NaN, +Inf, -Inf) sanitized to 0.0!
    flt_samples = struct.pack("<ffff", float("nan"), float("inf"), float("-inf"), 0.5)
    flt_fmt = struct.pack("<HHIIHH", 3, 1, 44100, 44100 * 4, 4, 32)
    wav_nan = tmp_path / "nan.wav"
    wav_nan.write_bytes(
        b"RIFF" + struct.pack("<I", 4 + 8 + len(flt_fmt) + 8 + len(flt_samples)) + b"WAVE"
        + b"fmt " + struct.pack("<I", len(flt_fmt)) + flt_fmt
        + b"data" + struct.pack("<I", len(flt_samples)) + flt_samples
    )
    l3, _, _ = kit_builder._read_wav_frames(wav_nan)
    assert all(math.isfinite(x) for x in l3) and l3[:3] == [0.0, 0.0, 0.0] and l3[3] == pytest.approx(0.5)


def test_render_kit_preview_guards_tail_nonfinite_and_temp_cleanup(tmp_path, monkeypatch):
    kick = _write_pcm_wav(tmp_path / "k.wav")
    pat = {"kick": [(0, 1.0)]}

    for bad_tail in (-0.1, float("nan"), float("inf")):
        with pytest.raises(ValueError, match="tail_sec"):
            kit_builder.render_kit_preview({"kick": kick}, pattern=pat, bpm=120,
                                           output_path=tmp_path / "p.wav", tail_sec=bad_tail)

    # Non-finite samples injected via _read_wav_frames still render without crashing round().
    monkeypatch.setattr(kit_builder, "_read_wav_frames", lambda _p: ([float("nan"), 0.5], [float("inf"), 0.5], 44100))
    out_ok = tmp_path / "ok.wav"
    res = kit_builder.render_kit_preview({"kick": kick}, pattern=pat, bpm=120, output_path=out_ok, tail_sec=0.05)
    assert res["ok"] and out_ok.is_file()

    # Error during os.replace cleans up the unique temp file!
    fail_dir = tmp_path / "fail_out"
    monkeypatch.setattr(kit_builder.os, "replace", lambda a, b: (_ for _ in ()).throw(OSError("replace failed")))
    with pytest.raises(OSError, match="replace failed"):
        kit_builder.render_kit_preview({"kick": kick}, pattern=pat, bpm=120,
                                       output_path=fail_dir / "p.wav", tail_sec=0.05)
    assert list(fail_dir.glob("*.tmp")) == []


def test_kit_builder_graft_808_order_midi_root_missing_files_flat_root_and_safe_commit(tmp_path, monkeypatch):
    from fl_studio_mcp import patch_mine, sample_library

    # 1) graft_808_patch=True checks Patch Mine BEFORE sample search & synthesis, skips orphaned WAV,
    #    and uses root_note_for_808 MIDI instead of hardcoded 60!
    fst = tmp_path / "Sub808.fst"
    fst.write_bytes(b"FST")
    synth_calls: list[str] = []

    monkeypatch.setattr(
        patch_mine,
        "search_patches",
        lambda **kw: {"ok": True, "results": [{
            "id": 1, "name": "Sub808", "plugin": "FLEX", "origin": "user",
            "source_kind": "fst", "source_path": str(fst), "role_tags": ["808", "bass"],
        }]},
    )
    monkeypatch.setattr(sample_library, "search_samples", lambda **kw: {"ok": True, "results": []})

    def fake_synth_call(self, kind, path, params):
        synth_calls.append(kind)
        _write_pcm_wav(path)
        return {"path": str(path)}

    monkeypatch.setattr(kit_builder._Synth, "__call__", fake_synth_call)

    class RecordTx:
        def __init__(self):
            self.ops = []

        def begin(self, path, label=""):
            return {"ok": True, "tx_id": "t1"}

        def queue(self, tx_id, op, **payload):
            self.ops.append((op, payload))
            return {"ok": True}

        def preview(self, tx_id):
            return {"ok": True, "verified": {"ok": True}, "bytes": 1, "ops": [], "diff": {}}

        def commit(self, tx_id, **kw):
            return {"ok": True}

        def abort(self, tx_id):
            return {"ok": True}

    proj = _scratch_flp(tmp_path / "song.flp")
    tx = RecordTx()
    res = kit_builder.build_kit(
        style="trap", key="F#", project_path=proj, output_dir=tmp_path / "kit",
        graft_808_patch=True, preview_wav=False, tx_manager=tx,
    )
    assert "808" not in synth_calls  # no orphaned 808 WAV synthesized!
    assert list((tmp_path / "kit").glob("*808*")) == []
    s808 = next(s for s in res["slots"] if s["slot"] == "808")
    assert s808["source"] == "patch_mine"
    pat_op = next(p for op, p in tx.ops if op == "add_patterns")
    notes_808 = [n for n in pat_op["patterns"][0]["notes"] if n["channel"] == s808["channel_index"]]
    # F#1 -> MIDI 30; trap degree -3 in minor -> 30 - 5 = 25 (NOT 60 / 55!).
    assert sorted({n["midi"] for n in notes_808}) == [25, 30]

    # 2) Missing patch files on disk are filtered out and produce warnings.
    monkeypatch.setattr(
        patch_mine,
        "search_patches",
        lambda **kw: {"ok": True, "results": [{
            "id": 2, "name": "Gone808", "plugin": "FLEX", "origin": "user",
            "source_kind": "fst", "source_path": str(tmp_path / "deleted.fst"), "role_tags": ["808"],
        }]},
    )
    res_gone = kit_builder.build_kit(
        style="trap", key="F#", output_dir=tmp_path / "kit_gone",
        graft_808_patch=True, synthesize_missing=False, preview_wav=False,
    )
    assert any("none exist on disk" in w for w in res_gone["warnings"])
    assert any("graft_808_patch=True requested" in w for w in res_gone["warnings"])

    # 3) Flat root notes ("Bb", "Eb") on off-key 808 normalize cleanly without crashing.
    wav_bb = _write_pcm_wav(tmp_path / "808_Bb.wav")
    monkeypatch.setattr(
        sample_library,
        "search_samples",
        lambda **kw: {"ok": True, "results": [{"path": str(wav_bb), "filename": "808_Bb.wav",
                                               "folder": "", "root_note": "Bb"}]}
        if kw["category"] == "808" and kw.get("key") is None else {"ok": True, "results": []},
    )
    res_flat = kit_builder.build_kit(
        style="trap", key="Eb", synthesize_missing=False, use_patch_mine=False,
        preview_wav=False, output_dir=tmp_path / "kit_flat",
    )
    s808_flat = next(s for s in res_flat["slots"] if s["slot"] == "808")
    assert s808_flat["retune_semitones"] == 5  # Bb (A#) -> Eb (D#) is +5 semitones

    # 4) Unsafe commit=True is disallowed when _default_tx_manager fell back without a live guard.
    before_bytes = proj.read_bytes()
    monkeypatch.setattr(kit_builder, "_FALLBACK_TX", None)
    monkeypatch.setitem(sys.modules, "fl_studio_mcp.tools.project", None)
    res_unsafe = kit_builder.build_kit(
        style="trap", key="F#", project_path=proj, output_dir=tmp_path / "kit_unsafe",
        synthesize_missing=False, use_patch_mine=False, preview_wav=False, commit=True,
    )
    assert res_unsafe["ok"] is False
    assert res_unsafe["transaction"]["committed"] is False
    assert "Refusing unsafe commit" in res_unsafe["transaction"]["error"]
    assert proj.read_bytes() == before_bytes


# ---------------------------------------------------------------------------
# 4. variations.py regressions
# ---------------------------------------------------------------------------

class _FakePlugin:
    NAMES = ["Filter cutoff", "Filter resonance", "Amp attack", "Amp decay", "Drive", "Master volume"]

    def __init__(self) -> None:
        self.values = {i: round(0.3 + 0.08 * i, 4) for i in range(len(self.NAMES))}
        self.calls: list[tuple[str, dict[str, Any]]] = []
        self.fail_on_write_idx: int | None = None
        self.return_write_fail = False

    def call(self, method: str, **p: Any) -> Any:
        self.calls.append((method, p))
        if method == "plugins.name":
            return {"name": "Sytrus"}
        if method == "plugins.paramCount":
            return {"count": len(self.NAMES)}
        if method == "plugins.findParam":
            return {"matches": [{"idx": i, "name": label, "value": self.values[i]}
                                for i, label in enumerate(self.NAMES) if p["name_contains"] in label]}
        if method == "plugins.params":
            off, lim = p.get("offset", 0), p.get("limit", 128)
            return {"total": len(self.NAMES), "params": [{"idx": i, "name": self.NAMES[i], "value": self.values[i]}
                               for i in range(off, min(off + lim, len(self.NAMES)))]}
        if method == "plugins.getParam":
            return {"value": self.values[p["param"]]}
        if method == "plugins.setParam":
            if self.fail_on_write_idx is not None and p["param"] == self.fail_on_write_idx:
                raise RuntimeError("boom mid-apply")
            if self.return_write_fail:
                return {"ok": False, "error": "read-only param"}
            self.values[p["param"]] = float(p["value"])
            return {"ok": True}
        if method == "project.saveUndo":
            return {"ok": True}
        raise AssertionError(method)

    def call_batch(self, calls):
        rows = []
        for method, params in calls:
            res = self.call(method, **params)
            rows.append({"ok": True, "result": res})
        return rows


def test_plugin_variations_dry_run_is_pure_and_real_run_tags_baseline_and_restores(tmp_path, monkeypatch):
    monkeypatch.setenv("FLMCP_PATCH_STORE_DIR", str(tmp_path / "patches"))
    monkeypatch.setenv("FLMCP_PLUGIN_MAP_CACHE", str(tmp_path / "maps.json"))
    plugin = _FakePlugin()
    before = dict(plugin.values)
    capture_called = []

    res_dry = variations.generate_plugin_variations(
        call_bridge=plugin, index=0, count=3, amount=0.3, dry_run=True,
        capture_fn=lambda *a, **k: capture_called.append(1),
        store=variations.TakesStore(),
    )
    assert res_dry["ok"] and res_dry["dry_run"] is True
    assert plugin.values == before
    assert capture_called == []
    assert not any(m in ("project.saveUndo", "plugins.setParam") for m, _ in plugin.calls)
    assert not (tmp_path / "patches").exists()
    assert res_dry["baseline_snapshot"] is None
    assert len(res_dry["takes"]) == 3 and all(t["param_summary"]["changed"] > 0 for t in res_dry["takes"])

    # Two real batches produce distinct tagged baseline snapshots (never overwrite prior baseline).
    store = variations.TakesStore()
    r1 = variations.generate_plugin_variations(call_bridge=plugin, index=0, count=2, dry_run=False, store=store)
    r2 = variations.generate_plugin_variations(call_bridge=plugin, index=0, count=2, dry_run=False, store=store)
    assert r1["baseline_snapshot"] != r2["baseline_snapshot"]
    assert re.fullmatch(r"Sytrus_[0-9a-f]{6}_base", r1["baseline_snapshot"])
    assert (tmp_path / "patches" / f"{r1['baseline_snapshot']}.json").is_file()
    assert (tmp_path / "patches" / f"{r2['baseline_snapshot']}.json").is_file()

    # touched |= planned BEFORE apply_param_changes: mid-take raise on take 1 restores earlier params!
    plugin2 = _FakePlugin()
    before2 = dict(plugin2.values)
    plugin2.fail_on_write_idx = 4  # fails after writing earlier params in take 1!
    with pytest.raises(RuntimeError, match="boom mid-apply"):
        variations.generate_plugin_variations(call_bridge=plugin2, index=0, count=2, amount=0.4,
                                              dry_run=False, store=variations.TakesStore())
    assert plugin2.values == before2

    # keep_take checks restore_snapshot result (ok=False / failed>0) and appends to bridge_errors!
    plugin3 = _FakePlugin()
    store3 = variations.TakesStore()
    r3 = variations.generate_plugin_variations(call_bridge=plugin3, index=0, count=2, dry_run=False, store=store3)
    plugin3.return_write_fail = True
    kept = store3.keep_take(r3["takes"][0]["take_id"], call_bridge=plugin3, log_memory=False)
    assert kept["ok"] is False and kept["bridge_errors"]
    assert kept["applied"]["restore"]["failed"] > 0


def test_takes_store_serialization_fl_cleared_retry_and_no_file_uri(tmp_path):
    wav = tmp_path / "preview.wav"
    wav.write_bytes(b"RIFF")
    store = variations.TakesStore()
    batch = store.register_batch(kind="compose", takes=[
        {"label": "v1", "pattern_index": 5, "owned_pattern": True, "audio_path": str(wav)},
        {"label": "v2", "pattern_index": 6, "owned_pattern": True},
        {"label": "v3", "pattern_index": 7, "owned_pattern": True},
    ])
    t1, t2, t3 = (t["take_id"] for t in batch["takes"])

    # console_takes_payload keeps audio_path and drops file:// audio_uri!
    rows = store.console_takes_payload()
    assert rows[0]["audio_path"] == str(wav)
    assert "audio_uri" not in rows[0]

    # Failed discard leaves cleared_pattern=None and fl_cleared=False; retry after reconnect clears it!
    calls: list[tuple[str, dict[str, Any]]] = []
    fail_methods = {"patterns.clear", "patterns.select"}

    def bridge(method, **params):
        calls.append((method, params))
        if method in fail_methods:
            return {"ok": False, "error": "bridge offline"}
        if method == "patterns.list":
            return {"ok": True, "patterns": [{"index": 5, "name": "v1"}, {"index": 6, "name": "v2"}, {"index": 7, "name": "v3"}]}
        return {"ok": True}

    d1 = store.discard_take(t3, call_bridge=bridge)
    assert d1["ok"] is False and d1["cleared_pattern"] is None and d1["take"]["fl_cleared"] is False

    # Failed keep_take does NOT claim selected_pattern in applied.
    k1 = store.keep_take(t1, call_bridge=bridge, log_memory=False)
    assert k1["ok"] is False and "selected_pattern" not in k1["applied"]

    # Reconnect FL: retrying discard_take clears pattern 7; retrying keep_take clears pattern 6 and selects 5!
    fail_methods.clear()
    d2 = store.discard_take(t3, call_bridge=bridge)
    assert d2["ok"] is True and d2["cleared_pattern"] == 7 and d2["take"]["fl_cleared"] is True
    # Third discard does NOT clear pattern 7 again.
    d3 = store.discard_take(t3, call_bridge=bridge)
    assert d3["ok"] is True and d3["cleared_pattern"] is None

    k2 = store.keep_take(t1, call_bridge=bridge, log_memory=False)
    assert k2["ok"] is True and k2["applied"]["selected_pattern"] == 5
    assert k2["applied"]["cleared_patterns"] == [6]

    # Per-batch lock serializes concurrent bridge calls on the same batch_id.
    batch2 = store.register_batch(kind="compose", takes=[
        {"label": "a", "pattern_index": 10, "owned_pattern": True},
        {"label": "b", "pattern_index": 11, "owned_pattern": True},
    ])
    active = {"n": 0, "max": 0}
    probe_lock = threading.Lock()

    def slow_bridge(method, **params):
        with probe_lock:
            active["n"] += 1
            active["max"] = max(active["max"], active["n"])
        time.sleep(0.03)
        with probe_lock:
            active["n"] -= 1
        if method == "patterns.list":
            return {"ok": True, "patterns": [{"index": 10, "name": "a"}, {"index": 11, "name": "b"}]}
        return {"ok": True}

    th1 = threading.Thread(target=store.discard_take, args=(batch2["takes"][0]["take_id"],),
                           kwargs={"call_bridge": slow_bridge})
    th2 = threading.Thread(target=store.discard_take, args=(batch2["takes"][1]["take_id"],),
                           kwargs={"call_bridge": slow_bridge})
    th1.start()
    th2.start()
    th1.join()
    th2.join()
    assert active["max"] == 1


def test_compose_variations_validation_skip_capture_cleanup_context_and_treat():
    # default_context parses scale suffix and Unicode accidentals.
    ctx1 = variations.default_context(key="F# major")
    assert ctx1["key"]["root"] == "F#" and ctx1["key"]["scale"] == "major"
    ctx2 = variations.default_context(key="B♭ minor")
    assert ctx2["key"]["root"] == "A#" and ctx2["key"]["scale"] == "minor"
    ctx3 = variations.default_context(key="F♯ major")
    assert ctx3["key"]["root"] == "F#" and ctx3["key"]["scale"] == "major"

    # _treat handles floating-point values just below integer beats/bars (0.9999999, 0.2499999).
    notes = [
        {"midi": 60, "time_bars": 0.0, "duration_bars": 0.25, "velocity": 0.8},
        {"midi": 62, "time_bars": 0.9999999, "duration_bars": 0.25, "velocity": 0.8},
        {"midi": 64, "time_bars": 0.2499999, "duration_bars": 0.25, "velocity": 0.8},
    ]
    sparse = variations._treat(notes, "sparse", variations.random.Random(1), 4)
    assert any(n["midi"] == 62 for n in sparse)  # bar downbeat at 1.0 - 1e-7 kept even at odd index!
    pushed = variations._treat(notes, "push", variations.random.Random(1), 4)
    by_midi = {n["midi"]: n["time_bars"] for n in pushed}
    assert by_midi[62] == pytest.approx(0.9999999)  # bar downbeat NOT pushed
    assert by_midi[64] == pytest.approx(0.2499999 - 1 / 16)  # beat 2 (0.25 - 1e-7) IS pushed

    # Bad pattern index responses rejected: ok=False, bool, <=0, ==base_pattern, duplicate.
    for bad_resp in (
        {"ok": False, "error": "nope", "index": 5},
        {"index": True},
        {"index": 0},
        {"index": -2},
    ):
        with pytest.raises(ValueError):
            variations.generate_compose_variations(
                role="harmony_pad", count=2, key="C",
                call_bridge=lambda m, **p: bad_resp,
                stage_notes_fn=lambda *a, **k: {"ok": True},
                store=variations.TakesStore(),
            )

    # Rejects cloned index == base_pattern and cleans up previously created patterns on mid-batch error.
    cleared: list[int] = []
    clone_seq = iter([{"new_index": 10}, {"new_index": 2}])  # second returns base_pattern=2!

    def clone_bridge(method, **params):
        if method == "patterns.clone":
            return next(clone_seq)
        if method == "patterns.clear":
            cleared.append(params["index"])
            return {"ok": True}
        return {"ok": True}

    with pytest.raises(ValueError, match="base_pattern"):
        variations.generate_compose_variations(
            role="harmony_pad", count=2, key="C", base_pattern=2,
            call_bridge=clone_bridge,
            stage_notes_fn=lambda *a, **k: {"ok": True},
            store=variations.TakesStore(),
        )
    assert cleared == [10]  # cleaned up owned pattern 10, never touched base_pattern 2!

    # Rejects duplicate pattern indices and cleans up!
    cleared2: list[int] = []
    dup_seq = iter([{"index": 12}, {"index": 12}])

    def dup_bridge(method, **params):
        if method == "patterns.create":
            return next(dup_seq)
        if method == "patterns.clear":
            cleared2.append(params["index"])
            return {"ok": True}
        return {"ok": True}

    with pytest.raises(ValueError, match="duplicate"):
        variations.generate_compose_variations(
            role="harmony_pad", count=2, key="C",
            call_bridge=dup_bridge,
            stage_notes_fn=lambda *a, **k: {"ok": True},
            store=variations.TakesStore(),
        )
    assert cleared2 == [12]

    # Skips _capture when stage_notes_fn returns {"ok": False}.
    captured: list[str] = []
    next_idx = {"n": 20}

    def ok_bridge(method, **params):
        if method == "patterns.create":
            next_idx["n"] += 1
            return {"index": next_idx["n"]}
        return {"ok": True}

    res_skip = variations.generate_compose_variations(
        role="harmony_pad", count=2, key="C",
        call_bridge=ok_bridge,
        stage_notes_fn=lambda notes, **kw: {"ok": False, "error": "piano roll closed"},
        capture_fn=lambda take, **kw: captured.append(take["label"]),
        store=variations.TakesStore(),
    )
    assert captured == [] and len(res_skip["warnings"]) == 2


# ---------------------------------------------------------------------------
# 5. Packaging & release CI verification
# ---------------------------------------------------------------------------

def test_release_workflow_version_check_script_passes_for_current_version():
    root = Path(__file__).resolve().parents[1]
    wf = (root / ".github" / "workflows" / "release.yml").read_text(encoding="utf-8")
    m = re.search(r"python3 - <<'PY'\n(.*?)\n\s*PY", wf, re.S)
    assert m is not None
    # Strip YAML indentation from the embedded script block.
    lines = m.group(1).splitlines()
    indent = min(len(ln) - len(ln.lstrip()) for ln in lines if ln.strip())
    script = "\n".join(ln[indent:] for ln in lines)

    env_ok = {**os.environ, "GITHUB_REF_NAME": f"v{__version__}"}
    r_ok = subprocess.run([sys.executable, "-c", script], cwd=root, env=env_ok, capture_output=True, text=True)
    assert r_ok.returncode == 0, r_ok.stdout + r_ok.stderr

    env_bad = {**os.environ, "GITHUB_REF_NAME": "v9.9.9"}
    r_bad = subprocess.run([sys.executable, "-c", script], cwd=root, env=env_bad, capture_output=True, text=True)
    assert r_bad.returncode != 0
    for expected in ("mcpb-audio/manifest.json", "mcpb-audio/pyproject.toml", "mcpb/manifest.json",
                     "mcpb/pyproject.toml", "server.json", "BRIDGE_VERSION"):
        assert expected in r_bad.stdout
