import os
import struct
import subprocess
from pathlib import Path

import pytest
from fl_studio_mcp import fl_render, paths
from fl_studio_mcp.tools import project
from test_fl_windows import Registrar


@pytest.fixture
def source(tmp_path, monkeypatch):
    path = tmp_path / "input name.flp"
    path.write_bytes(b"project")
    monkeypatch.setattr(fl_render, "executable", lambda: Path("FL64.exe"))
    monkeypatch.setattr(fl_render, "fl_instance_count", lambda: 0)
    return path


def _valid_wav_bytes(frames: int = 128) -> bytes:
    data_size = frames * 4
    fmt = struct.pack("<4sIHHIIHH", b"fmt ", 16, 1, 2, 44100, 44100 * 4, 4, 16)
    data = struct.pack("<4sI", b"data", data_size) + bytes(data_size)
    return struct.pack("<4sI4s", b"RIFF", 4 + len(fmt) + len(data), b"WAVE") + fmt + data


def test_render_windows_stages_output_and_handles_spaces(source, monkeypatch, run_fl_with):
    def run(args, **opts):
        assert args[1:3] == ["/Rmix", "/Eflac"]
        assert args[4] == str(source)
        assert opts["cwd"] == source.parent
        assert opts["stdin"] == opts["stdout"] == subprocess.DEVNULL
        (Path(args[3][2:]) / "mix.flac").write_bytes(b"audio")
        return subprocess.CompletedProcess(args, 0)

    monkeypatch.setattr(fl_render.sys, "platform", "win32")
    run_fl_with(run)
    out = source.parent / "output audio.flac"
    r = Registrar()
    project.register(r)
    result = r.tools["project_render"](flp_path=str(source), path=str(out), format="flac", timeout_sec=32)
    assert result["ok"] and out.read_bytes() == b"audio"
    assert set(source.parent.iterdir()) == {source, out}


def test_render_darwin_normal_exit_and_stay_open_termination(source, monkeypatch):
    monkeypatch.setattr(fl_render.sys, "platform", "darwin")
    monkeypatch.setattr(fl_render, "_DARWIN_POLL_SEC", 0.01)
    monkeypatch.setattr(fl_render, "_DARWIN_STABLE_SEC", 0.03)

    # Case 1: OsxFL exits cleanly with 0.
    class CleanProc:
        def __init__(self, args, **opts):
            assert args[1:3] == ["-Rmix", "-Eflac"]
            assert args[4] == str(source)
            assert opts["cwd"] == source.parent
            (Path(args[3][2:]) / "mix.flac").write_bytes(b"fLaC" + b"\0" * 100)
            self._rc = 0

        def poll(self):
            return self._rc

        def terminate(self):
            self._rc = -15

        def kill(self):
            self._rc = -9

        def wait(self, timeout=None):
            return self._rc

    monkeypatch.setattr(fl_render.subprocess, "Popen", CleanProc)
    out_flac = source.parent / "mac normal.flac"
    r1 = fl_render.render(source, out_flac, format="flac", timeout_sec=5)
    assert r1["ok"] and out_flac.is_file() and "note" not in r1

    # Case 2: OsxFL finishes writing valid WAV but never exits -> auto-terminated cleanly!
    terminated = []

    class StayOpenProc:
        def __init__(self, args, **opts):
            assert args[1:3] == ["-Rmix", "-Ewav"]
            (Path(args[3][2:]) / "mix.wav").write_bytes(_valid_wav_bytes())
            self._rc = None

        def poll(self):
            return self._rc

        def terminate(self):
            terminated.append(True)
            self._rc = -15

        def kill(self):
            self._rc = -9

        def wait(self, timeout=None):
            return self._rc

    monkeypatch.setattr(fl_render.subprocess, "Popen", StayOpenProc)
    out_wav = source.parent / "mac stayopen.wav"
    r2 = fl_render.render(source, out_wav, format="wav", timeout_sec=5)
    assert r2["ok"] and terminated == [True]
    assert out_wav.read_bytes() == _valid_wav_bytes()
    assert "terminated cleanly" in r2.get("note", "")


@pytest.mark.parametrize("failure", ["timeout", "no_file", "process_error"])
def test_failed_render_preserves_old_output(source, monkeypatch, failure, run_fl_with):
    monkeypatch.setattr(fl_render.sys, "platform", "win32")

    def run(args, **opts):
        if failure == "timeout":
            raise subprocess.TimeoutExpired(args, 1)
        return subprocess.CompletedProcess(args, int(failure == "process_error"))

    run_fl_with(run)
    out = source.with_suffix(".wav")
    out.write_bytes(b"original")
    assert not fl_render.render(source)["ok"]
    assert out.read_bytes() == b"original"
    assert set(source.parent.iterdir()) == {source, out}


@pytest.mark.skipif(os.name != "nt", reason="only Windows refuses to delete an open file")
def test_a_file_still_held_by_a_stopped_fl_does_not_hide_the_timeout(source, run_fl_with):
    held = []

    def run(args, **opts):
        held.append(open(Path(args[3][2:]) / "mix.wav", "wb"))
        raise subprocess.TimeoutExpired(args, 1)

    run_fl_with(run)
    try:
        assert fl_render.render(source)["error"] == "Render timed out"
    finally:
        for f in held:
            f.close()


@pytest.mark.parametrize("crashes", [1, 2])
def test_fl_is_started_again_after_one_crash(source, monkeypatch, run_fl_with, crashes):
    monkeypatch.setattr(fl_render.sys, "platform", "win32")
    runs = []

    def run(args, **opts):
        staged = Path(args[3][2:]) / "mix.wav"
        assert not staged.exists()
        runs.append(args)
        staged.write_bytes(_valid_wav_bytes(8 if len(runs) <= crashes else 128))
        return subprocess.CompletedProcess(args, 0xC0000005 if len(runs) <= crashes else 0)

    run_fl_with(run)
    result = fl_render.render(source)
    assert len(runs) == 2
    if crashes == 1:
        assert result["ok"] and "crashed" in result["note"]
        assert source.with_suffix(".wav").read_bytes() == _valid_wav_bytes()
    else:
        assert not result["ok"] and "crashed twice" in result["error"]
        assert not source.with_suffix(".wav").exists()


def test_validation_and_unsupported_options(source, monkeypatch):
    assert not fl_render.render(source.with_name("missing.flp"))["ok"]
    assert not fl_render.render(source, mode="pattern")["ok"]
    assert not fl_render.render(source, split_mixer_tracks=True)["ok"]
    with pytest.raises(ValueError):
        fl_render.render(source, str(source))
    monkeypatch.setattr(fl_render, "fl_instance_count", lambda: 1)
    assert "running" in fl_render.render(source)["error"]
    monkeypatch.setattr(fl_render, "executable", lambda: None)
    assert "FLMCP_FL_BINARY" in fl_render.render(source)["hint"]


def test_macos_paths_and_reg_xml_discovery(tmp_path, monkeypatch):
    # Simulate macOS FL Studio 2026.app bundle and Image-Line reg.xml.
    fake_fl = tmp_path / "FL Studio 2026.app" / "Contents" / "Resources" / "FL"
    (fake_fl / "Data" / "Patches" / "Packs").mkdir(parents=True)
    (fake_fl / "Data" / "Patches" / "Plugin presets").mkdir(parents=True)
    custom_shared = tmp_path / "CustomImageLine"
    (custom_shared / "FL Studio" / "Audio").mkdir(parents=True)
    fav_samples = tmp_path / "T9Samples"
    fav_samples.mkdir()

    reg_xml = tmp_path / "Library" / "Preferences" / "Image-Line" / "reg.xml"
    reg_xml.parent.mkdir(parents=True)
    reg_xml.write_text(
        f"""<?xml version="1.0" encoding="utf-8"?>
        <XMLReg>
          <Key Name="Key1">
            <Key Name="HKEY_CURRENT_USER">
              <Key Name="Software">
                <Key Name="Image-Line">
                  <Key Name="Shared">
                    <Key Name="Paths">
                      <Value Name="Shared data" Value="{custom_shared}"/>
                    </Key>
                  </Key>
                  <Key Name="FL Studio 26">
                    <Key Name="Favorite dirs">
                      <Value Name="Count" Value="1"/>
                      <Value Name="0" Value="{fav_samples}"/>
                    </Key>
                  </Key>
                </Key>
              </Key>
            </Key>
          </Key>
        </XMLReg>
        """,
        encoding="utf-8",
    )

    monkeypatch.setattr(paths.sys, "platform", "darwin")
    monkeypatch.setattr(paths.Path, "home", classmethod(lambda cls: tmp_path))
    monkeypatch.delenv("FLMCP_USER_DATA_DIR", raising=False)
    monkeypatch.setenv("FLMCP_FL_INSTALL_DIR", str(fake_fl))

    assert paths.fl_install_dir() == fake_fl
    assert paths.user_data_dir() == custom_shared
    preset_sources = [src for src, _ in paths.plugin_preset_dirs()]
    assert preset_sources == ["user", "factory"]
    sdirs = paths.sample_search_dirs()
    assert (fake_fl / "Data" / "Patches" / "Packs").resolve() in sdirs
    assert fav_samples.resolve() in sdirs


# ---------------------------------------------------------------------------
# Multi-format, project zip, loudness, cancellation and queued renders
# ---------------------------------------------------------------------------

def _valid_zip_bytes() -> bytes:
    import io
    import zipfile

    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as zf:
        zf.writestr(zipfile.ZipInfo("input name.flp", date_time=(2026, 1, 1, 0, 0, 0)), b"project")
    return buf.getvalue()


def _fake_audio(fmt: str) -> bytes:
    return {"wav": _valid_wav_bytes(), "mp3": b"ID3" + b"\0" * 200,
            # STREAMINFO with a non-zero total_samples (bytes 21..25).
            "flac": b"fLaC" + b"\0" * 17 + b"\x01\0\0\x10\0" + b"\0" * 80,
            "ogg": b"OggS\0\x04" + b"\0" * 100}[fmt]


def _windows_runner(calls, *, skip=(), zip_ok=True):
    """Stand-in for an FL64 run: writes every /E format (minus `skip`) or the /Z zip."""
    def run(args, **opts):
        calls.append(list(args))
        if args[1].startswith("/Z"):
            if zip_ok:
                Path(args[1][2:]).with_suffix(".zip").write_bytes(_valid_zip_bytes())
            return subprocess.CompletedProcess(args, 0)
        out_dir = Path(args[3][2:])
        for fmt in args[2][2:].split(","):
            if fmt not in skip:
                (out_dir / f"mix.{fmt}").write_bytes(_fake_audio(fmt))
        return subprocess.CompletedProcess(args, 0)
    return run


def test_multi_format_single_invocation(source, monkeypatch, run_fl_with):
    monkeypatch.setattr(fl_render.sys, "platform", "win32")
    calls = []
    run_fl_with(_windows_runner(calls))
    stages = []
    base = source.parent / "bounce"
    result = fl_render.render(source, base, formats=["wav", "MP3", "wav"],
                              progress_cb=lambda f, s: stages.append((f, s)))
    assert result["ok"] and result["formats"] == ["wav", "mp3"]
    assert len(calls) == 1 and calls[0][1:3] == ["/Rmix", "/Ewav,mp3"]
    assert result["output_path"] == str(source.parent / "bounce.wav")
    assert set(result["outputs"]) == {"wav", "mp3"}
    assert all(o["header_valid"] for o in result["outputs"].values())
    assert (source.parent / "bounce.mp3").read_bytes() == _fake_audio("mp3")
    assert [s for _, s in stages] == ["starting", "rendering", "validating", "done"]
    assert [f for f, _ in stages] == sorted(f for f, _ in stages)
    assert set(source.parent.iterdir()) == {source, source.parent / "bounce.wav", source.parent / "bounce.mp3"}


def test_multi_format_output_path_forms(source, monkeypatch, run_fl_with):
    monkeypatch.setattr(fl_render.sys, "platform", "win32")
    run_fl_with(_windows_runner([]))
    out_dir = source.parent / "renders"
    out_dir.mkdir()
    r = fl_render.render(source, out_dir, formats="flac,ogg")
    assert r["ok"] and Path(r["outputs"]["ogg"]["path"]) == out_dir / "input name.ogg"
    r = fl_render.render(source, source.parent / "named v1.2.flac", formats=["flac", "wav"])
    assert r["ok"] and Path(r["outputs"]["wav"]["path"]).name == "named v1.2.wav"
    with pytest.raises(ValueError):
        fl_render.render(source, source.parent / "x.mp3", formats=["wav", "flac"])
    with pytest.raises(ValueError):
        fl_render.render(source, formats=["wav", "aiff"])
    with pytest.raises(ValueError):
        fl_render.render(source, formats=[])


def test_multi_format_falls_back_to_separate_runs(source, monkeypatch, run_fl_with):
    monkeypatch.setattr(fl_render.sys, "platform", "win32")
    calls = []
    runner = _windows_runner(calls, skip=("mp3",))

    def run(args, **opts):
        # Combined run skips mp3; a run asking for mp3 alone produces it.
        if args[2] == "/Emp3":
            (Path(args[3][2:]) / "mix.mp3").write_bytes(_fake_audio("mp3"))
            calls.append(list(args))
            return subprocess.CompletedProcess(args, 0)
        return runner(args, **opts)

    run_fl_with(run)
    r = fl_render.render(source, formats=["wav", "mp3"])
    assert r["ok"] and [c[2] for c in calls] == ["/Ewav,mp3", "/Emp3"]
    assert "rendered separately" in r["note"]


def test_multi_format_partial_failure_writes_nothing(source, monkeypatch, run_fl_with):
    monkeypatch.setattr(fl_render.sys, "platform", "win32")
    run_fl_with(_windows_runner([], skip=("ogg",)))
    old = source.with_suffix(".wav")
    old.write_bytes(b"original")
    r = fl_render.render(source, formats=["wav", "ogg"])
    assert not r["ok"] and r["missing_formats"] == ["ogg"]
    assert old.read_bytes() == b"original"
    assert set(source.parent.iterdir()) == {source, old}


def test_export_zip_runs_z_switch_and_keeps_old_zip_on_failure(source, monkeypatch, run_fl_with):
    monkeypatch.setattr(fl_render.sys, "platform", "win32")
    calls = []
    run_fl_with(_windows_runner(calls))
    old_zip = source.with_suffix(".zip")
    old_zip.write_bytes(b"old zip")
    r = fl_render.render(source, export_zip=True)
    assert r["ok"] and calls[1] == ["FL64.exe", "/Z" + str(source)]
    assert r["zip_path"] == str(old_zip) and old_zip.read_bytes() == _valid_zip_bytes()
    assert r["zip_bytes"] == len(_valid_zip_bytes())
    assert set(source.parent.iterdir()) == {source, old_zip, source.with_suffix(".wav")}

    # A failed zip export keeps the earlier zip and the earlier audio untouched.
    old_zip.write_bytes(b"old zip")
    source.with_suffix(".wav").write_bytes(b"old wav")
    run_fl_with(_windows_runner([], zip_ok=False))
    r = fl_render.render(source, export_zip=True)
    assert not r["ok"] and "zip" in r["error"]
    assert old_zip.read_bytes() == b"old zip"
    assert source.with_suffix(".wav").read_bytes() == b"old wav"
    assert set(source.parent.iterdir()) == {source, old_zip, source.with_suffix(".wav")}


def test_header_validation_warns_without_failing(source, monkeypatch, run_fl_with):
    monkeypatch.setattr(fl_render.sys, "platform", "win32")

    def run(args, **opts):
        (Path(args[3][2:]) / "mix.wav").write_bytes(b"RIFF-truncated")
        return subprocess.CompletedProcess(args, 0)

    run_fl_with(run)
    r = fl_render.render(source)
    assert r["ok"] and r["header_valid"] is False and "incomplete" in r["warnings"][0]


def test_analyze_loudness_attaches_report(source, monkeypatch, run_fl_with):
    from fl_studio_mcp import loudness

    monkeypatch.setattr(fl_render.sys, "platform", "win32")
    run_fl_with(_windows_runner([]))
    seen = []

    def report(path, target_lufs=-14.0):
        seen.append((Path(path).suffix, target_lufs))
        return {"integrated_lufs": -9.5, "true_peak_dbtp": -0.4, "flags": ["hot"]}

    monkeypatch.setattr(loudness, "report", report)
    stages = []
    r = fl_render.render(source, formats=["mp3", "wav"], analyze_loudness=True, target_lufs=-11,
                         progress_cb=lambda f, s: stages.append(s))
    assert r["loudness"]["ok"] and r["loudness"]["integrated_lufs"] == -9.5
    assert seen == [(".wav", -11)] and r["loudness"]["source_format"] == "wav"
    assert stages[-2:] == ["analyzing_loudness", "done"]

    def missing(path, target_lufs=-14.0):
        raise ModuleNotFoundError("No module named 'numpy'", name="numpy")

    monkeypatch.setattr(loudness, "report", missing)
    r = fl_render.render(source, analyze_loudness=True)
    assert r["ok"] and not r["loudness"]["ok"] and "[audio]" in r["loudness"]["hint"]


class _HangingProc:
    """Popen stand-in for an FL process that never exits on its own."""
    instances: list = []

    def __init__(self, args, **opts):
        self.args = args
        self._rc = None
        self.terminated = False
        _HangingProc.instances.append(self)

    def poll(self):
        return self._rc

    def terminate(self):
        self.terminated = True
        self._rc = 1

    def kill(self):
        self._rc = -9

    def wait(self, timeout=None):
        return self._rc


def test_cancel_terminates_fl_and_keeps_old_output(source, monkeypatch):
    import threading

    monkeypatch.setattr(fl_render.sys, "platform", "win32")
    monkeypatch.setattr(fl_render, "_PROC_POLL_SEC", 0.01)
    _HangingProc.instances = []
    monkeypatch.setattr(fl_render.subprocess, "Popen", _HangingProc)
    old = source.with_suffix(".wav")
    old.write_bytes(b"original")
    cancel = threading.Event()

    def progress(fraction, stage):
        if stage == "rendering":
            threading.Timer(0.05, cancel.set).start()

    r = fl_render.render(source, cancel_event=cancel, progress_cb=progress, timeout_sec=10)
    assert r["cancelled"] and not r["ok"]
    assert _HangingProc.instances[0].terminated
    assert old.read_bytes() == b"original" and set(source.parent.iterdir()) == {source, old}

    # Already cancelled before start: FL is never launched.
    _HangingProc.instances = []
    assert fl_render.render(source, cancel_event=cancel)["cancelled"]
    assert _HangingProc.instances == []


def test_cancellable_run_times_out(source, monkeypatch):
    import threading

    monkeypatch.setattr(fl_render.sys, "platform", "win32")
    monkeypatch.setattr(fl_render, "_PROC_POLL_SEC", 0.01)
    monkeypatch.setattr(fl_render.subprocess, "Popen", _HangingProc)
    r = fl_render.render(source, cancel_event=threading.Event(), timeout_sec=0.05)
    assert r == {"ok": False, "error": "Render timed out",
                 "hint": "Check missing plugins or increase timeout_sec."}


def test_message_box_is_closed_so_fl_can_finish(source, monkeypatch):
    """A command-line FL that shows a message waits for an answer nobody can give."""
    monkeypatch.setattr(fl_render.sys, "platform", "win32")
    monkeypatch.setattr(fl_render, "_PROC_POLL_SEC", 0.01)
    monkeypatch.setattr(fl_render, "_MESSAGE_POLL_SEC", 0.02)

    class Blocked(_HangingProc):
        pid = 4321

        def __init__(self, args, **opts):
            super().__init__(args, **opts)
            _windows_runner([])(args)

    def close(pid):
        assert pid == Blocked.pid
        _HangingProc.instances[-1]._rc = 0
        return ["Error"]

    monkeypatch.setattr(fl_render.subprocess, "Popen", Blocked)
    monkeypatch.setattr(fl_render.fl_windows, "close_message_boxes", close)
    r = fl_render.render(source, timeout_sec=10)
    assert r["ok"] and '"Error"' in r["note"]


def test_wait_for_fl_close_then_render(source, monkeypatch, run_fl_with):
    monkeypatch.setattr(fl_render.sys, "platform", "win32")
    monkeypatch.setattr(fl_render, "_WAIT_POLL_SEC", 0.01)
    monkeypatch.setattr(fl_render, "_POST_CLOSE_GRACE_SEC", 0.0)
    counts = iter([1, 1, 1, 0])
    monkeypatch.setattr(fl_render, "fl_instance_count", lambda: next(counts, 0))
    run_fl_with(_windows_runner([]))
    stages = []
    r = fl_render.render(source, wait_for_fl_close_sec=5, progress_cb=lambda f, s: stages.append(s))
    assert r["ok"] and r["waited_for_fl_sec"] >= 0
    assert stages[0] == "starting" and "waiting_for_fl_close" in stages and stages[-1] == "done"
    assert stages.index("waiting_for_fl_close") < stages.index("rendering")


def test_wait_for_fl_close_timeout_and_cancel(source, monkeypatch):
    import threading

    monkeypatch.setattr(fl_render, "_WAIT_POLL_SEC", 0.01)
    monkeypatch.setattr(fl_render, "fl_instance_count", lambda: 1)
    r = fl_render.render(source, wait_for_fl_close_sec=0.05)
    assert not r["ok"] and r["error"] == "FL Studio is still running"
    cancel = threading.Event()
    threading.Timer(0.05, cancel.set).start()
    r = fl_render.render(source, wait_for_fl_close_sec=30, cancel_event=cancel)
    assert r["cancelled"]
    with pytest.raises(ValueError):
        fl_render.render(source, wait_for_fl_close_sec=-1)


def test_darwin_multi_format_waits_for_every_file(source, monkeypatch):
    monkeypatch.setattr(fl_render.sys, "platform", "darwin")
    monkeypatch.setattr(fl_render, "_DARWIN_POLL_SEC", 0.01)
    monkeypatch.setattr(fl_render, "_DARWIN_STABLE_SEC", 0.03)
    terminated = []

    class StayOpen:
        def __init__(self, args, **opts):
            assert args[1:3] == ["-Rmix", "-Ewav,flac"]
            self.out = Path(args[3][2:])
            (self.out / "mix.wav").write_bytes(_valid_wav_bytes())
            self.polls = 0
            self._rc = None

        def poll(self):
            self.polls += 1
            if self.polls == 5:  # the second format lands later
                (self.out / "mix.flac").write_bytes(_fake_audio("flac"))
            return self._rc

        def terminate(self):
            assert (self.out / "mix.flac").is_file()
            terminated.append(True)
            self._rc = -15

        def kill(self):
            self._rc = -9

        def wait(self, timeout=None):
            return self._rc

    monkeypatch.setattr(fl_render.subprocess, "Popen", StayOpen)
    r = fl_render.render(source, formats=["wav", "flac"], timeout_sec=5)
    assert r["ok"] and terminated == [True] and "terminated cleanly" in r["note"]


def test_render_job_and_queue(source, monkeypatch, run_fl_with):
    monkeypatch.setattr(fl_render.sys, "platform", "win32")
    run_fl_with(_windows_runner([]))
    with pytest.raises(ValueError):
        fl_render.RenderJob(str(source), options={"bogus": 1})
    with pytest.raises(ValueError):
        fl_render.RenderJob(str(source), options={"cancel_event": None})
    stages = []
    job = fl_render.RenderJob(str(source), options={"format": "flac"})
    assert job(progress_cb=lambda f, s: stages.append(s))["format"] == "flac"
    assert stages[-1] == "done"

    queue = fl_render.RenderQueue()
    first = queue.submit(source, source.parent / "a.wav")
    second = queue.submit(source, source.parent / "b.ogg", format="ogg")
    assert queue.wait(first, timeout=5)["ok"] and queue.wait(second, timeout=5)["ok"]
    states = {j["id"]: j for j in queue.status()}
    assert states[first]["state"] == states[second]["state"] == "done"
    assert states[second]["progress"] == 1.0
    assert queue.status(second)["result"]["output_path"].endswith("b.ogg")
    assert not queue.cancel(first)
    with pytest.raises(ValueError):
        queue.submit(source, progress_cb=print)


def test_render_queue_cancels_queued_and_running_jobs(source, monkeypatch):
    import threading

    monkeypatch.setattr(fl_render.sys, "platform", "win32")
    monkeypatch.setattr(fl_render, "_PROC_POLL_SEC", 0.01)
    started = threading.Event()

    class Proc(_HangingProc):
        def __init__(self, args, **opts):
            super().__init__(args, **opts)
            started.set()

    monkeypatch.setattr(fl_render.subprocess, "Popen", Proc)
    queue = fl_render.RenderQueue()
    running = queue.submit(source, timeout_sec=30)
    queued = queue.submit(source, source.parent / "later.wav")
    assert started.wait(5)
    assert queue.cancel(queued) and queue.status(queued)["state"] == "cancelled"
    assert queue.cancel(running)
    assert queue.wait(running, timeout=5)["cancelled"]
    assert queue.status(running)["state"] == "cancelled"
    assert queue.wait(queued, timeout=1)["cancelled"]


def test_crash_retry_respects_cancel_and_failure_keeps_notes(source, monkeypatch):
    import threading

    monkeypatch.setattr(fl_render.sys, "platform", "win32")

    # 1) When cancel_event is set during/after a crash, do NOT launch FL a second time.
    cancel = threading.Event()
    calls = []

    def crash_then_cancel(args, **_kw):
        calls.append(args)
        cancel.set()
        return 0xC0000005, None

    monkeypatch.setattr(fl_render, "_invoke", crash_then_cancel)
    cancelled = fl_render.render(source, cancel_event=cancel)
    assert cancelled["ok"] is False and cancelled["cancelled"] is True
    assert len(calls) == 1

    # 2) When FL crashes twice after closing a message box, the failure keeps the diagnostic notes.
    monkeypatch.setattr(
        fl_render,
        "_invoke",
        lambda args, **_kw: (0xC0000005, 'FL showed a message during the render ("Oops"); it was closed so FL could finish.'),
    )
    failed = fl_render.render(source)
    assert failed["ok"] is False and failed["error"] == "FL crashed twice during the render"
    assert "Oops" in failed["note"] and "started again" in failed["note"]
