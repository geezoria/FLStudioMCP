"""Regression tests for the R1-H1 / R3 review findings on the server, UX helpers,
background jobs and v1.1 project tools."""

from __future__ import annotations

import array
import asyncio
import io
import json
import math
import struct
import threading
import time
import wave
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import anyio
import pytest
from mcp.client import Client
from mcp.types import CallToolResult, ImageContent, ResourceLink

from fl_studio_mcp import (
    action_journal,
    fl_render,
    flp_builder,
    flp_parser,
    flp_writer,
    job_manager,
    mcp_ux,
    project_memory,
    session_console,
    song_arranger,
    variations,
)
from fl_studio_mcp.action_journal import GLOBAL_UNDO_REASON, ActionJournal
from fl_studio_mcp import server as server_mod
from fl_studio_mcp.server import OFFLINE_NON_BLOCKING_TOOLS, _is_non_blocking_tool_call, build_app
from fl_studio_mcp.tools import meta as meta_tools, project

PNG_BYTES = (
    b"\x89PNG\r\n\x1a\n\x00\x00\x00\rIHDR\x00\x00\x00\x01\x00\x00\x00\x01\x08\x06\x00\x00\x00\x1f\x15\xc4\x89"
    b"\x00\x00\x00\rIDATx\x9cc\xf8\x0f\x00\x00\x01\x01\x00\x05\x18\xd8N\x00\x00\x00\x00IEND\xaeB`\x82"
)


class Registrar:
    def __init__(self) -> None:
        self.tools: dict[str, Any] = {}

    def _decorator(self, *_a: Any, **_k: Any):
        def wrap(fn):
            self.tools[fn.__name__] = fn
            return fn
        return wrap

    read = write = _decorator


@pytest.fixture
def project_tools():
    reg = Registrar()
    project.register(reg)
    return reg.tools


@pytest.fixture
def isolated_meta(monkeypatch, tmp_path):
    monkeypatch.setenv("FLMCP_TOOLSETS", "all")
    monkeypatch.delenv("FLMCP_DISABLE_TOOLS", raising=False)
    monkeypatch.setenv("FLMCP_PATCH_STORE_DIR", str(tmp_path / "patches"))
    monkeypatch.setenv("FLMCP_PLUGIN_MAP_CACHE", str(tmp_path / "maps.json"))
    store = variations.TakesStore()
    monkeypatch.setattr(variations, "get_takes_store", lambda: store)
    mgr = job_manager.BackgroundJobManager(max_workers=4)
    monkeypatch.setattr(job_manager, "get_job_manager", lambda: mgr)
    session_console.clear_telemetry()
    yield mgr
    mgr.shutdown(wait=False)
    session_console.clear_telemetry()


# --------------------------------------------------------------------------- #
# [R3-C1] learn_journal reads the server's live journal
# --------------------------------------------------------------------------- #

def test_learn_journal_uses_the_registered_live_journal(monkeypatch):
    live = ActionJournal(persist=False)
    live.record("mixer_set_volume", {"track": 1, "volume": 0.5}, result={"ok": True})
    seen: dict[str, Any] = {}

    def learn(entries):
        seen["entries"] = list(entries)
        return {"learned": len(entries)}

    monkeypatch.setattr(project_memory, "learn_from_journal", learn)

    class Empty:
        def history(self, limit=500):
            return {"entries": []}

    monkeypatch.setattr(action_journal, "get_journal", lambda: Empty())
    reg = Registrar()
    project.register(reg, journal=live)
    res = reg.tools["project_style_dna"](action="learn_journal")
    assert res["ok"] is True and res["entries_considered"] == 1
    assert seen["entries"][0]["tool"] == "mixer_set_volume"


def test_journal_entries_prefers_live_journal_then_persisted(monkeypatch, tmp_path):
    monkeypatch.setenv("FLMCP_STATE_DIR", str(tmp_path / "_flmcp_state"))
    monkeypatch.setenv("FLMCP_PERSIST_STATE", "0")
    live = ActionJournal(persist=False)
    live.record("mixer_mute", {"track": 2, "muted": True}, result={"ok": True})
    assert [e["tool"] for e in project._journal_entries(journal=live)] == ["mixer_mute"]

    persisted_path = tmp_path / "journal.json"
    persisted = ActionJournal(persist_path=persisted_path)
    persisted.record("mixer_pan", {"track": 3, "pan": 0.2}, result={"ok": True})
    monkeypatch.setenv(action_journal.JOURNAL_PATH_ENV, str(persisted_path))
    monkeypatch.setattr(action_journal, "default_journal_path", lambda: tmp_path / "nope.json")
    empty_live = ActionJournal(persist=False)
    assert [e["tool"] for e in project._journal_entries(journal=empty_live)] == ["mixer_pan"]


def test_toolsets_pass_the_server_journal_to_project_tools(monkeypatch):
    seen: dict[str, Any] = {}
    original = project.register

    def spy(tools, journal=None):
        seen["journal"] = journal
        return original(tools, journal=journal)

    monkeypatch.setattr(project, "register", spy)
    monkeypatch.setenv("FLMCP_TOOLSETS", "all")
    journal = ActionJournal(persist=False)
    monkeypatch.setattr(server_mod, "_make_journal", lambda: journal)
    build_app()
    assert seen["journal"] is journal


# --------------------------------------------------------------------------- #
# [R1-H1 / R3-C2] project_memory_get only skips the lock without auto-population
# --------------------------------------------------------------------------- #

def test_memory_get_lock_classification():
    assert "project_memory_get" not in OFFLINE_NON_BLOCKING_TOOLS
    assert _is_non_blocking_tool_call("project_memory_get", {}) is False
    assert _is_non_blocking_tool_call("project_memory_get", {"auto_populate": True}) is False
    assert _is_non_blocking_tool_call("project_memory_get", {"auto_populate": False}) is True
    assert _is_non_blocking_tool_call("fl_project", {"action": "memory_get", "args": {}}) is False
    assert _is_non_blocking_tool_call("fl_project", {"action": "memory_get"}) is False
    assert _is_non_blocking_tool_call(
        "fl_project", {"action": "memory_get", "args": {"auto_populate": False}}) is True
    assert _is_non_blocking_tool_call(
        "fl_project", {"action": "memory_get", "args": {"auto_populate": "false"}}) is False


# --------------------------------------------------------------------------- #
# [R3-C3] journal strategies for the v1.1 tools
# --------------------------------------------------------------------------- #

def _strategy(tool: str, args: dict[str, Any], result: Any = None) -> str | None:
    j = ActionJournal(persist=False)
    entry = j.record(tool, args, result=result if result is not None else {"ok": True})
    return None if entry is None else entry.strategy


def test_job_cancel_is_not_journaled():
    assert ActionJournal(persist=False).record("fl_job_cancel", {"job_id": "x"}, result={"ok": True}) is None


@pytest.mark.parametrize("tool, args, result, expected", [
    ("fl_setup", {"action": "check"}, {"ok": True}, "noop"),
    ("fl_setup", {}, {"ok": True}, "noop"),
    ("fl_setup", {"action": "install_bridge"}, {"ok": True, "dry_run": True}, "noop"),
    ("fl_setup", {"action": "install_bridge"}, {"ok": True, "cancelled": True}, "noop"),
    ("fl_setup", {"action": "install_bridge"}, {"ok": True}, "manual"),
    ("project_style_dna", {"action": "profile_get"}, {"ok": True}, "noop"),
    ("project_style_dna", {"action": "mine"}, {"ok": True, "saved": False}, "noop"),
    ("project_style_dna", {"action": "profile_update", "updates": {"a": 1}}, {"ok": True}, "manual"),
    ("project_arrange_song", {"project_path": "x.flp"}, {"ok": True, "committed": False}, "noop"),
    ("project_arrange_song", {"project_path": "x.flp", "commit": True}, {"ok": True, "committed": False}, "noop"),
    ("project_arrange_song", {"project_path": "x.flp", "commit": True}, {"ok": True, "committed": True}, "manual"),
    ("audio_build_kit", {"commit": False}, {"ok": True}, "noop"),
    ("audio_build_kit", {"commit": True}, {"ok": True}, "manual"),
    ("project_midi_to_flp", {"midi_path": "a.mid"}, {"ok": True}, "manual"),
    ("mixer_bounce_stems", {}, {"ok": True}, "manual"),
])
def test_v11_tool_strategies(tool, args, result, expected):
    assert _strategy(tool, args, result) == expected


# --------------------------------------------------------------------------- #
# [R3-H5 / M12] ProgressForwarder and job progress life cycle
# --------------------------------------------------------------------------- #

class _Ctx:
    def __init__(self) -> None:
        self.calls: list[tuple[float, float, str | None]] = []

    async def report_progress(self, progress, total=None, message=None):
        self.calls.append((progress, total, message))


def test_forwarder_close_drops_references_and_ignores_later_calls():
    ctx = _Ctx()
    loop = asyncio.new_event_loop()
    try:
        fwd = mcp_ux.ProgressForwarder(ctx, loop)
        fwd.close()
        assert fwd._ctx is None and fwd._loop is None and fwd.closed
        fwd(0.5, "late")  # no error, nothing scheduled
        fwd.close()  # idempotent
    finally:
        loop.close()
    assert ctx.calls == []


def test_forwarder_closes_the_coroutine_when_scheduling_fails(monkeypatch):
    made: list[Any] = []

    async def fake_report(*_a: Any, **_k: Any) -> None:
        return None

    def factory(*a: Any, **k: Any):
        coro = fake_report(*a, **k)
        made.append(coro)
        return coro

    monkeypatch.setattr(mcp_ux, "report_progress_async", factory)

    class BrokenLoop:
        def is_closed(self) -> bool:
            return False  # claims to be open, but can't take work

    fwd = mcp_ux.ProgressForwarder(_Ctx(), BrokenLoop())  # type: ignore[arg-type]
    fwd(0.3, "x")
    assert len(made) == 1 and made[0].cr_frame is None  # closed, no "never awaited" warning


def test_forwarder_calls_and_close_are_serialized():
    ctx = _Ctx()

    async def main() -> None:
        fwd = mcp_ux.make_progress_forwarder(ctx)
        assert fwd is not None

        def hammer() -> None:
            for i in range(200):
                fwd(i / 200, "")

        threads = [threading.Thread(target=hammer) for _ in range(4)]
        for t in threads:
            t.start()
        fwd.close()
        for t in threads:
            await anyio.to_thread.run_sync(t.join)
        await anyio.sleep(0.05)

    anyio.run(main)  # no exception from a call racing close()


def test_job_final_progress_precedes_done_and_callback_is_closed():
    events: list[tuple[str, Any]] = []
    mgr = job_manager.BackgroundJobManager(max_workers=1)
    holder: dict[str, Any] = {}

    class Callback:
        def __call__(self, value: float, message: str) -> None:
            job = mgr._jobs[holder["id"]]
            events.append(("progress", value, job.done_event.is_set()))

        def close(self) -> None:
            events.append(("close",))

    gate = threading.Event()

    def work(job_ctx):
        gate.wait(5)
        return 42

    try:
        snap = mgr.submit("t", work, progress_callback=Callback())
        holder["id"] = snap["job_id"]
        gate.set()
        done = mgr.result(snap["job_id"], 5)
        assert done["status"] == "completed"
        finals = [e for e in events if e[0] == "progress" and e[1] == 1.0]
        assert finals and finals[-1][2] is False  # delivered before done_event was set
        assert events[-1] == ("close",)
        assert mgr._jobs[snap["job_id"]].progress_callback is None
    finally:
        mgr.shutdown(wait=False)


def test_cancelled_job_message_is_cancelled_not_cancelling():
    mgr = job_manager.BackgroundJobManager(max_workers=1)
    started = threading.Event()
    closed: list[bool] = []

    class Callback:
        def __call__(self, *_a: Any) -> None:
            pass

        def close(self) -> None:
            closed.append(True)

    def work(job_ctx):
        started.set()
        job_ctx.wait_cancelled(5)
        job_ctx.check_cancelled()
        return None

    try:
        snap = mgr.submit("t", work, progress_callback=Callback())
        assert started.wait(5)
        mgr.cancel(snap["job_id"])
        done = mgr.result(snap["job_id"], 5)
        assert done["status"] == "cancelled" and done["message"] == "cancelled"
        assert closed == [True]
    finally:
        mgr.shutdown(wait=False)


def test_active_count_covers_all_jobs():
    mgr = job_manager.BackgroundJobManager(max_workers=4)
    gate = threading.Event()
    try:
        for _ in range(3):
            mgr.submit("t", lambda job_ctx: gate.wait(5))
        assert mgr.active_count() == 3
        assert len(mgr.list_jobs(limit=1)) == 1
    finally:
        gate.set()
        mgr.shutdown(wait=False)


# --------------------------------------------------------------------------- #
# [R3-H5 / H6 / L19] project_render background
# --------------------------------------------------------------------------- #

@pytest.fixture
def saved_flp(tmp_path: Path) -> Path:
    p = tmp_path / "song.flp"
    p.write_bytes(b"FLhd")
    return p


class _FakeManager:
    def __init__(self) -> None:
        self.submitted: list[dict[str, Any]] = []

    def submit(self, kind, fn, **kw):
        self.submitted.append({"kind": kind, "fn": fn, **kw})
        return {"job_id": "job-1", "status": "queued"}


def test_background_render_has_no_client_progress_and_locks_every_output(
        project_tools, saved_flp, monkeypatch, tmp_path):
    fake = _FakeManager()
    monkeypatch.setattr(job_manager, "get_job_manager", lambda: fake)
    made: list[Any] = []
    monkeypatch.setattr(mcp_ux, "make_progress_forwarder", lambda ctx: made.append(ctx) or None)
    out_base = tmp_path / "out" / "mix.wav"
    res = project_tools["project_render"](
        flp_path=str(saved_flp), formats=["wav", "mp3"], export_zip=True,
        output_path=str(out_base), background=True, ctx=object(),
    )
    assert res["ok"] is True and res["background"] is True
    sub = fake.submitted[0]
    assert sub["progress_callback"] is None
    assert made == []  # no forwarder on the background path
    base = out_base.resolve().with_suffix("")
    expected = {str(base) + ".wav", str(base) + ".mp3", str(base) + ".zip", str(saved_flp.resolve())}
    assert set(sub["conflict_paths"]) == expected


def test_background_render_single_target_conflicts(project_tools, saved_flp, monkeypatch):
    fake = _FakeManager()
    monkeypatch.setattr(job_manager, "get_job_manager", lambda: fake)
    project_tools["project_render"](flp_path=str(saved_flp), format="flac", background=True)
    assert set(fake.submitted[0]["conflict_paths"]) == {
        str(saved_flp.resolve().with_suffix(".flac")), str(saved_flp.resolve())}


@pytest.mark.parametrize("kwargs, match", [
    ({"timeout_sec": float("nan")}, "timeout_sec"),
    ({"timeout_sec": 0.0}, "timeout_sec"),
    ({"wait_for_fl_close_sec": -1.0}, "wait_for_fl_close_sec"),
    ({"wait_for_fl_close_sec": float("inf")}, "wait_for_fl_close_sec"),
    ({"format": "wav", "output_path": "x.mp3"}, "extension must match"),
    ({"formats": ["wav", "aiff"]}, "Unsupported format"),
    ({"formats": ["wav", "mp3"], "output_path": "x.flac"}, "not one of the requested formats"),
])
def test_background_render_validates_before_submitting(project_tools, saved_flp, monkeypatch, kwargs, match):
    fake = _FakeManager()
    monkeypatch.setattr(job_manager, "get_job_manager", lambda: fake)
    with pytest.raises(ValueError, match=match):
        project_tools["project_render"](flp_path=str(saved_flp), background=True, **kwargs)
    assert fake.submitted == []


@pytest.mark.parametrize("kwargs", [{"mode": "pattern"}, {"split_mixer_tracks": True}])
def test_background_render_unsupported_modes_fail_fast(project_tools, saved_flp, monkeypatch, kwargs):
    fake = _FakeManager()
    monkeypatch.setattr(job_manager, "get_job_manager", lambda: fake)
    res = project_tools["project_render"](flp_path=str(saved_flp), background=True, **kwargs)
    assert res["ok"] is False and "split-track" in res["error"]
    assert fake.submitted == []


def test_cli_renders_are_serialized_and_queued_ones_cancel(project_tools, saved_flp, monkeypatch):
    mgr = job_manager.BackgroundJobManager(max_workers=2)
    monkeypatch.setattr(job_manager, "get_job_manager", lambda: mgr)
    calls: list[str] = []
    monkeypatch.setattr(fl_render, "render", lambda *a, **k: calls.append("render") or {"ok": True})
    try:
        assert project._CLI_RENDER_LOCK.acquire(timeout=5)
        try:
            # A foreground render while another one runs is refused, not stacked.
            busy = project_tools["project_render"](flp_path=str(saved_flp))
            assert busy["ok"] is False and "Another FL Studio CLI render" in busy["error"]
            res = project_tools["project_render"](flp_path=str(saved_flp), background=True)
            time.sleep(0.7)
            status = mgr.status(res["job_id"])
            assert status["status"] == "running" and "waiting" in status["message"]
            assert calls == []
            mgr.cancel(res["job_id"])
            done = mgr.result(res["job_id"], 5)
            assert done["status"] == "cancelled" and calls == []
        finally:
            project._CLI_RENDER_LOCK.release()
        res2 = project_tools["project_render"](flp_path=str(saved_flp), format="mp3", background=True)
        assert mgr.result(res2["job_id"], 5)["status"] == "completed" and calls == ["render"]
        assert project._CLI_RENDER_LOCK.acquire(blocking=False)
        project._CLI_RENDER_LOCK.release()
    finally:
        mgr.shutdown(wait=False)


def test_foreground_render_closes_its_forwarder(project_tools, saved_flp, monkeypatch):
    closed: list[bool] = []

    class Fwd:
        def __call__(self, *_a: Any) -> None:
            pass

        def close(self) -> None:
            closed.append(True)

    monkeypatch.setattr(mcp_ux, "make_progress_forwarder", lambda ctx: Fwd())
    monkeypatch.setattr(fl_render, "render", lambda *a, **k: {"ok": True})
    assert project_tools["project_render"](flp_path=str(saved_flp), ctx=object()) == {"ok": True}
    assert closed == [True]


# --------------------------------------------------------------------------- #
# [R3-H8 / M10 / M11 / L22] WAV previews, rich results and elicitation
# --------------------------------------------------------------------------- #

def _riff(fmt_chunk: bytes, data: bytes, *, extra: bytes = b"") -> bytes:
    body = b"WAVE" + b"fmt " + struct.pack("<I", len(fmt_chunk)) + fmt_chunk + extra
    body += b"data" + struct.pack("<I", len(data)) + data + (b"\x00" if len(data) & 1 else b"")
    return b"RIFF" + struct.pack("<I", len(body)) + body


def _sine(n: int, rate: int, amp: float = 0.5) -> list[float]:
    return [amp * math.sin(2 * math.pi * 440 * i / rate) for i in range(n)]


def _float_wav(path: Path, *, rate: int = 8000, channels: int = 1, seconds: float = 0.25,
               width: int = 4, extensible: bool = False) -> Path:
    n = int(rate * seconds)
    samples = [v for v in _sine(n, rate) for _ in range(channels)]
    data = struct.pack(f"<{len(samples)}{'f' if width == 4 else 'd'}", *samples)
    block = channels * width
    if extensible:
        guid = struct.pack("<H", 3) + b"\x00\x00\x00\x00\x10\x00\x80\x00\x00\xaa\x00\x38\x9b\x71"
        fmt = struct.pack("<HHIIHHHHI", 0xFFFE, channels, rate, rate * block, block, width * 8,
                          22, width * 8, 0) + guid
    else:
        fmt = struct.pack("<HHIIHH", 3, channels, rate, rate * block, block, width * 8)
    path.write_bytes(_riff(fmt, data, extra=b"LIST" + struct.pack("<I", 3) + b"abc\x00"))
    return path


def _pcm24_extensible(path: Path, *, rate: int = 8000, seconds: float = 0.25) -> Path:
    n = int(rate * seconds)
    raw = bytearray()
    for v in _sine(n, rate):
        raw += int(v * 8388607).to_bytes(3, "little", signed=True)
    guid = struct.pack("<H", 1) + b"\x00\x00\x00\x00\x10\x00\x80\x00\x00\xaa\x00\x38\x9b\x71"
    fmt = struct.pack("<HHIIHHHHI", 0xFFFE, 1, rate, rate * 3, 3, 24, 22, 24, 4) + guid
    path.write_bytes(_riff(fmt, bytes(raw)))
    return path


def _decode(data: bytes) -> tuple[int, int, int, int, array.array]:
    with wave.open(io.BytesIO(data), "rb") as wf:
        raw = wf.readframes(wf.getnframes())
        samples = array.array("h")
        samples.frombytes(raw)
        return wf.getnchannels(), wf.getsampwidth(), wf.getframerate(), wf.getnframes(), samples


@pytest.mark.parametrize("width, extensible, channels", [
    (4, False, 1), (8, False, 2), (4, True, 1), (8, True, 2),
])
def test_float_wav_previews_as_16_bit_pcm(tmp_path, width, extensible, channels):
    wav = _float_wav(tmp_path / "f.wav", width=width, extensible=extensible, channels=channels)
    res = mcp_ux.encode_audio_clip_wav(wav)
    assert res is not None
    ch, sw, rate, frames, samples = _decode(res[0])
    assert (ch, sw, rate, frames) == (channels, 2, 8000, 2000)
    assert 0.45 * 32767 < max(abs(s) for s in samples) <= 0.51 * 32767


def test_float_wav_clips_out_of_range_and_nan(tmp_path):
    data = struct.pack("<4f", 2.0, -3.0, float("nan"), 0.5)
    fmt = struct.pack("<HHIIHH", 3, 1, 8000, 32000, 4, 32)
    wav = tmp_path / "clip.wav"
    wav.write_bytes(_riff(fmt, data))
    _, _, _, _, samples = _decode(mcp_ux.encode_audio_clip_wav(wav)[0])
    assert list(samples) == [32767, -32768, 0, 16383]


def test_extensible_24_bit_pcm_becomes_16_bit(tmp_path):
    wav = _pcm24_extensible(tmp_path / "p24.wav")
    ch, sw, rate, frames, samples = _decode(mcp_ux.encode_audio_clip_wav(wav)[0])
    assert (ch, sw, rate, frames) == (1, 2, 8000, 2000)
    assert 0.45 * 32767 < max(abs(s) for s in samples) <= 0.51 * 32767


def test_plain_24_bit_pcm_that_fits_is_still_converted(tmp_path):
    path = tmp_path / "p24plain.wav"
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(2)
        wf.setsampwidth(3)
        wf.setframerate(8000)
        wf.writeframes(b"\x00\x00\x40" * 2 * 800)
    ch, sw, rate, frames, _ = _decode(mcp_ux.encode_audio_clip_wav(path)[0])
    assert (ch, sw, rate, frames) == (2, 2, 8000, 800)


@pytest.mark.parametrize("max_sec", [float("nan"), float("inf"), float("-inf")])
def test_non_finite_max_sec_is_rejected(tmp_path, max_sec):
    wav = _float_wav(tmp_path / "f.wav")
    assert mcp_ux.encode_audio_clip_wav(wav, max_sec=max_sec) is None


def test_budgets_are_checked_before_reading_frames(tmp_path, monkeypatch):
    wav = _float_wav(tmp_path / "f.wav", seconds=1.0)
    real_open = open
    reads: list[int] = []

    class Spy:
        def __init__(self, f):
            self._f = f

        def read(self, n=-1):
            reads.append(n)
            return self._f.read(n)

        def __getattr__(self, name):
            return getattr(self._f, name)

        def __enter__(self):
            return self

        def __exit__(self, *exc):
            self._f.close()

    monkeypatch.setattr(mcp_ux, "open", lambda p, m="r", *a, **k: Spy(real_open(p, m, *a, **k)), raising=False)
    # Output budget: even mono 16-bit at the preview rate can't fit 100 bytes.
    assert mcp_ux.encode_audio_clip_wav(wav, max_bytes=100) is None
    assert max(reads) < 64  # only headers were read
    reads.clear()
    # Input cap: 1 s of mono float32 at 8 kHz is 32000 bytes.
    monkeypatch.setattr(mcp_ux, "_MAX_INPUT_BYTES", 1000)
    assert mcp_ux.encode_audio_clip_wav(wav) is None
    assert max(reads) < 64


def test_unsupported_riff_formats_return_none(tmp_path):
    alaw = tmp_path / "alaw.wav"
    alaw.write_bytes(_riff(struct.pack("<HHIIHH", 6, 1, 8000, 8000, 1, 8), b"\x00" * 100))
    assert mcp_ux.encode_audio_clip_wav(alaw) is None
    no_data = tmp_path / "nodata.wav"
    body = b"WAVE" + b"fmt " + struct.pack("<I", 16) + struct.pack("<HHIIHH", 1, 1, 8000, 16000, 2, 16)
    no_data.write_bytes(b"RIFF" + struct.pack("<I", len(body)) + body)
    assert mcp_ux.encode_audio_clip_wav(no_data) is None


def test_rich_result_resolves_relative_and_home_paths(tmp_path, monkeypatch):
    (tmp_path / "shot.png").write_bytes(PNG_BYTES)
    monkeypatch.chdir(tmp_path)
    res = mcp_ux.build_rich_call_result({"_media": [{"kind": "image", "path": "shot.png"}]})
    att = res.structured_content["media_attachments"][0]
    assert att["delivered"] == "inline" and Path(att["path"]).is_absolute()
    assert att["uri"] == (tmp_path / "shot.png").resolve().as_uri()

    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("USERPROFILE", str(tmp_path))
    res = mcp_ux.build_rich_call_result({"_media": [{"kind": "image", "path": "~/shot.png"}]})
    assert res.structured_content["media_attachments"][0]["delivered"] == "inline"

    empty = mcp_ux.build_rich_call_result({"_media": [{"kind": "image", "path": "  "}]})
    assert empty.structured_content["media_attachments"][0]["delivered"] == "skipped"


def test_rich_result_honors_max_bytes_zero(tmp_path):
    png = tmp_path / "a.png"
    png.write_bytes(PNG_BYTES)
    wav = _float_wav(tmp_path / "a.wav")
    res = mcp_ux.build_rich_call_result({"_media": [
        mcp_ux.make_media_entry("image", png, max_bytes=0),
        mcp_ux.make_media_entry("audio", wav, max_bytes=0),
    ]})
    assert [type(b) for b in res.content[1:]] == [ResourceLink, ResourceLink]
    att = res.structured_content["media_attachments"]
    assert [a["delivered"] for a in att] == ["link", "link"]


def test_rich_result_text_matches_structured_content(tmp_path):
    png = tmp_path / "a.png"
    png.write_bytes(PNG_BYTES)
    res = mcp_ux.build_rich_call_result({
        "ok": True, "path": tmp_path, "_media": [mcp_ux.make_media_entry("image", png)],
    })
    assert isinstance(res, CallToolResult) and isinstance(res.content[1], ImageContent)
    assert json.loads(res.content[0].text) == res.structured_content
    assert res.structured_content["path"] == str(tmp_path)


class _ElicitCtx:
    def __init__(self, caps: Any, *, exc: Exception | None = None) -> None:
        self.client_capabilities = caps
        self.exc = exc
        self.calls = 0

    async def elicit(self, message: str, schema: type) -> Any:
        self.calls += 1
        if self.exc is not None:
            raise self.exc
        from mcp.server.elicitation import AcceptedElicitation

        return AcceptedElicitation(data=schema(confirmed=True))


def _confirm(ctx: Any, **kw: Any) -> dict[str, Any]:
    async def main() -> dict[str, Any]:
        return await mcp_ux.confirm_or_elicit(ctx, message="Go?", **kw)
    return anyio.run(main)


def _caps(elicitation: Any) -> Any:
    return SimpleNamespace(elicitation=elicitation)


def test_elicitation_capability_detection():
    from mcp.types import ElicitationCapability, FormElicitationCapability, UrlElicitationCapability

    no_caps = _ElicitCtx(None)
    assert _confirm(no_caps)["mode"] == "fallback_preview" and no_caps.calls == 0
    url_only = _ElicitCtx(_caps(ElicitationCapability(url=UrlElicitationCapability())))
    assert _confirm(url_only)["mode"] == "fallback_preview" and url_only.calls == 0
    form = _ElicitCtx(_caps(ElicitationCapability(form=FormElicitationCapability())))
    assert _confirm(form)["mode"] == "elicited" and form.calls == 1
    legacy_empty = _ElicitCtx(_caps(ElicitationCapability()))
    assert _confirm(legacy_empty)["mode"] == "elicited"
    both = _ElicitCtx(_caps(ElicitationCapability(form=FormElicitationCapability(), url=UrlElicitationCapability())))
    assert _confirm(both)["mode"] == "elicited"


def test_elicitation_runtime_errors_never_auto_approve():
    from mcp.types import ElicitationCapability

    for exc in (RuntimeError("transport closed"), TimeoutError("slow"), ValueError("bad schema")):
        ctx = _ElicitCtx(_caps(ElicitationCapability()), exc=exc)
        out = _confirm(ctx, fallback_approve=True, summary={"n": 1})
        assert out["approved"] is False and out["mode"] == "elicit_error", out
        assert type(exc).__name__ in out["error"] and out["summary"] == {"n": 1}


def test_elicitation_unsupported_errors_may_fall_back():
    from mcp.shared.exceptions import MCPError
    from mcp.types import ElicitationCapability

    for exc in (MCPError(-32601, "Method not found"), NotImplementedError("nope")):
        ctx = _ElicitCtx(_caps(ElicitationCapability()), exc=exc)
        out = _confirm(ctx, fallback_approve=True)
        assert out["approved"] is True and out["mode"] == "fallback_preview"


# --------------------------------------------------------------------------- #
# [R3-H9 / M18 / L20] project tools
# --------------------------------------------------------------------------- #

def test_arrange_song_failed_commit_reports_failure_and_discard(project_tools, monkeypatch):
    monkeypatch.setattr(song_arranger, "arrange_song_from_blueprint",
                        lambda *a, **k: {"ok": True, "tx_id": "tx-gone", "committed": False})
    monkeypatch.setattr(project, "_record_planned_energy", lambda curve: False)
    monkeypatch.setattr(project, "_changed_flag_check", lambda: None)
    monkeypatch.setattr(project._TX_MANAGER, "commit", lambda tx_id, **k: {
        "ok": False, "error": "concurrent_edit", "reason": "fl_unsaved_changes",
        "hint": "The project changed after the transaction began, so nothing was written."})
    res = project_tools["project_arrange_song"](project_path="x.flp", commit=True)
    assert res["ok"] is False and res["committed"] is False
    assert res["error"] == "concurrent_edit" and res["reason"] == "fl_unsaved_changes"
    assert res["tx_open"] is False and "discarded" in res["hint"]
    assert not any("still open" in w for w in res["warnings"])

    monkeypatch.setattr(project, "_tx_is_open", lambda tx_id: True)
    res = project_tools["project_arrange_song"](project_path="x.flp", commit=True)
    assert res["ok"] is False and res["tx_open"] is True and "still open" in res["hint"]


def _tiny_flp(path: Path) -> Path:
    flp_builder.build_flp(
        path, tempo=120.0, title="T",
        channels=[{"name": "Kick", "kind": "sampler", "mixer_track": 1}],
        patterns=[{"index": 1, "name": "P", "notes": [
            {"channel": 0, "midi": 60, "start_bar": 0.0, "length_bars": 0.25}]}],
        placements=[{"pattern": 1, "track": 1, "start_bar": 1.0, "length_bars": 1.0}],
        dry_run=False,
    )
    return path


def test_add_automation_refuses_oversized_source_before_reading(project_tools, tmp_path, monkeypatch):
    src = _tiny_flp(tmp_path / "s.flp")
    monkeypatch.setattr(flp_parser, "_MAX_BYTES", 8)
    read: list[Path] = []
    monkeypatch.setattr(Path, "read_bytes", lambda self: read.append(self) or b"")
    with pytest.raises(ValueError, match="limit"):
        project_tools["project_flp_add_automation"](
            source_path=str(src), output_path=str(tmp_path / "o.flp"), name="A",
            points=[{"bar": 0, "value": 0.1}], dry_run=False,
        )
    assert src.resolve() not in read


def test_add_automation_writes_atomically_with_unique_temp(project_tools, tmp_path, monkeypatch):
    src = _tiny_flp(tmp_path / "s.flp")
    out = tmp_path / "o.flp"
    writes: list[Path] = []
    real = flp_writer._atomic_write
    monkeypatch.setattr(flp_writer, "_atomic_write", lambda dst, payload: (writes.append(dst), real(dst, payload)))
    res = project_tools["project_flp_add_automation"](
        source_path=str(src), output_path=str(out), name="A",
        points=[{"bar": 0, "value": 0.1}, {"bar": 1, "value": 0.9}], dry_run=False,
    )
    assert res["ok"] is True and res["written"] is True, res
    assert writes[-1] == out.resolve() and out.is_file()
    assert not list(tmp_path.glob("*.flmcp-tmp.flp"))


def test_version_rollback_resolves_head_in_summary(project_tools, tmp_path, monkeypatch):
    flp = tmp_path / "s.flp"
    monkeypatch.setattr(project, "_resolve_project_path", lambda p: (flp, None))
    monkeypatch.setattr(project._TX_MANAGER, "list_versions", lambda p: {
        "head": "v0002",
        "versions": [{"id": "v0001", "label": "first"}, {"id": "v0002", "label": "second", "kind": "commit"}],
    })
    seen: dict[str, Any] = {}

    def confirm(ctx, *, message, summary):
        seen.update(summary)
        return {"approved": False, "mode": "decline"}

    monkeypatch.setattr(project, "_confirm", confirm)
    res = project_tools["project_version_rollback"](project_path=str(flp), version_id="HEAD", ctx=object())
    assert res["error"] == "not_confirmed"
    assert seen["resolved_version_id"] == "v0002" and seen["target"] == {"label": "second", "kind": "commit"}
    monkeypatch.setattr(project, "_confirm", lambda *a, **k: {"approved": True})
    monkeypatch.setattr(project._TX_MANAGER, "rollback", lambda path, ref, **k: {"ok": False, "ref": ref})
    assert project_tools["project_version_rollback"](
        project_path=str(flp), version_id="HEAD", ctx=object())["ref"] == "v0002"


@pytest.mark.parametrize("broken", [True, False])
def test_missing_head_cannot_approve_a_future_version(project_tools, tmp_path, monkeypatch, broken):
    def history(path):
        if broken:
            raise OSError("history temporarily unavailable")
        return {"head": None, "versions": []}

    monkeypatch.setattr(project, "_resolve_project_path", lambda p: (tmp_path / "s.flp", None))
    monkeypatch.setattr(project._TX_MANAGER, "list_versions", history)
    monkeypatch.setattr(project, "_confirm", lambda *a, **k: pytest.fail("unresolved HEAD"))
    with pytest.raises(ValueError, match="resolve HEAD"):
        project_tools["project_version_rollback"](project_path=str(tmp_path / "s.flp"), version_id="head", ctx=object())


def test_tx_summary_prefers_public_summary_and_locks_otherwise(monkeypatch):
    monkeypatch.setattr(project, "_TX_MANAGER", SimpleNamespace(summary=lambda tx_id: {"tx_id": tx_id, "x": 1}))
    assert project._tx_summary("t1") == {"tx_id": "t1", "x": 1}

    held: list[bool] = []

    class Lock:
        def __enter__(self):
            held.append(True)
            return self

        def __exit__(self, *exc):
            held.append(False)

    tx = SimpleNamespace(ops=[{"op": "a"}, {"op": "a"}, {"op": "b"}], path=Path("p.flp"), label="L")

    class Mgr:
        _lock = Lock()

        def _get_tx(self, tx_id):
            assert held and held[-1] is True, "read outside the manager lock"
            return tx

        def list_versions(self, path):
            return {"head": "v0003"}

    monkeypatch.setattr(project, "_TX_MANAGER", Mgr())
    summary = project._tx_summary("t2")
    assert summary["ops"] == {"a": 2, "b": 1} and summary["op_count"] == 3
    assert summary["current_head"] == "v0003" and held == [True, False]


# --------------------------------------------------------------------------- #
# [R3-M17 / L21] meta tools
# --------------------------------------------------------------------------- #

def _compose_batch() -> list[str]:
    batch = variations.get_takes_store().register_batch(kind="compose", label="bass", takes=[
        {"label": "v1", "pattern_index": 5, "owned_pattern": True},
        {"label": "v2", "pattern_index": 6, "owned_pattern": True},
    ])
    return [t["take_id"] for t in batch["takes"]]


def test_takes_without_bridge_are_not_reported_applied(isolated_meta, monkeypatch):
    monkeypatch.setattr(meta_tools, "_live_bridge", lambda: None)
    ids = _compose_batch()

    async def exercise():
        async with Client(build_app()) as client:
            discarded = (await client.call_tool("fl_take_discard", {"take_id": ids[0]})).structured_content
            assert discarded["ok"] is True and discarded["fl_applied"] is False
            assert "bridge isn't available" in discarded["hint"]
            kept = (await client.call_tool(
                "fl_take_keep", {"take_id": ids[1], "discard_others": False})).structured_content
            assert kept["ok"] is True and kept["fl_applied"] is False
            assert "bridge isn't available" in kept["hint"]

    anyio.run(exercise)


def test_rollback_gated_steps_stop_at_first_other_blocker():
    plan = [
        {"id": 5, "actionable": True, "strategy": "checkpoint"},
        {"id": 4, "actionable": False, "reason": GLOBAL_UNDO_REASON},
        {"id": 3, "actionable": False, "strategy": "manual"},
        {"id": 2, "actionable": False, "reason": GLOBAL_UNDO_REASON},
    ]
    assert [s["id"] for s in meta_tools._global_undo_gated(plan, skip_blocked=False)] == [4]
    assert [s["id"] for s in meta_tools._global_undo_gated(plan, skip_blocked=True)] == [4, 2]
    blocked_first = [{"id": 9, "actionable": False, "reason": "prior_session"}, *plan]
    assert meta_tools._global_undo_gated(blocked_first, skip_blocked=False) == []


def test_job_result_waits_in_short_chunks(isolated_meta, monkeypatch):
    mgr = isolated_meta
    gate = threading.Event()
    job_id = mgr.submit("t", lambda job_ctx: gate.wait(5) and "done")["job_id"]
    waits: list[float] = []
    real = mgr.result

    monkeypatch.setattr(meta_tools, "_JOB_WAIT_CHUNK_SEC", 0.05)

    def spy(jid, wait_sec=0.0):
        waits.append(wait_sec)
        if len(waits) >= 3:
            gate.set()
        return real(jid, wait_sec)

    monkeypatch.setattr(mgr, "result", spy)

    async def exercise():
        async with Client(build_app()) as client:
            res = (await client.call_tool("fl_job_result", {"job_id": job_id, "wait_sec": 10})).structured_content
            assert res["done"] is True and res["job"]["status"] == "completed"

    anyio.run(exercise)
    assert waits and max(waits) <= meta_tools._JOB_WAIT_CHUNK_SEC
    assert len(waits) >= 3


def test_job_result_zero_wait_returns_at_once(isolated_meta):
    mgr = isolated_meta
    gate = threading.Event()
    job_id = mgr.submit("t", lambda job_ctx: gate.wait(5))["job_id"]

    async def exercise():
        async with Client(build_app()) as client:
            t0 = time.monotonic()
            res = (await client.call_tool("fl_job_result", {"job_id": job_id})).structured_content
            assert res["done"] is False and time.monotonic() - t0 < 2

    try:
        anyio.run(exercise)
    finally:
        gate.set()


def test_job_list_active_count_ignores_limit(isolated_meta):
    mgr = isolated_meta
    gate = threading.Event()
    for _ in range(3):
        mgr.submit("t", lambda job_ctx: gate.wait(5))

    async def exercise():
        async with Client(build_app()) as client:
            res = (await client.call_tool("fl_job_list", {"limit": 1})).structured_content
            assert res["count"] == 1 and res["active_count"] == 3

    try:
        anyio.run(exercise)
    finally:
        gate.set()


# --------------------------------------------------------------------------- #
# [R1-C1 / R2-C2a] path_guard enforcement in tools/meta.py
# --------------------------------------------------------------------------- #

def test_meta_session_console_and_take_keep_enforce_path_guard(monkeypatch, tmp_path):
    import os
    import sys
    from fl_studio_mcp import path_guard

    fake_home = tmp_path / "home"
    fake_home.mkdir()
    monkeypatch.setenv("HOME", str(fake_home))
    monkeypatch.setenv("USERPROFILE", str(fake_home))
    monkeypatch.delenv(path_guard.ALLOWED_DIRS_ENV, raising=False)

    reg = Registrar()
    meta_tools.register(reg, lambda: {"groups": {}})
    console_fn = reg.tools["fl_session_console"]
    keep_fn = reg.tools["fl_take_keep"]

    class Offline:
        def is_connected(self):
            return False

    monkeypatch.setattr(meta_tools, "get_client", lambda: Offline())
    monkeypatch.setattr(meta_tools, "_live_bridge", lambda: None)

    store = variations.TakesStore()
    batch = store.register_batch(
        kind="compose",
        label="guard-test",
        takes=[{"label": "v1", "pattern_index": 2}, {"label": "v2", "pattern_index": 3}],
    )
    take_id = batch["takes"][0]["take_id"]
    monkeypatch.setattr(variations, "get_takes_store", lambda: store)

    # None and "" are treated as None (allowed)
    assert console_fn(project_path=None)["ok"] is True
    assert console_fn(project_path="")["ok"] is True

    os_sensitive = (
        str(Path(os.environ.get("SystemRoot") or r"C:\Windows") / "System32" / "drivers" / "etc" / "hosts")
        if sys.platform == "win32"
        else "/etc/passwd"
    )
    bad_paths = ["   ", "\t", "~/.ssh/id_rsa", os_sensitive, str(tmp_path / "bad\x00.flp")]

    for bad in bad_paths:
        with pytest.raises(ValueError):
            console_fn(project_path=bad)
        with pytest.raises(ValueError):
            keep_fn(take_id=take_id, flp_path=bad)
    # Failed guarded calls must not have resolved the take
    assert store.list_takes()[0]["status"] == "pending"

    # FLMCP_ALLOWED_DIRS enforced for both read (session_console) and write (take_keep)
    allowed = tmp_path / "allowed"
    outside = tmp_path / "outside"
    allowed.mkdir()
    outside.mkdir()
    monkeypatch.setenv(path_guard.ALLOWED_DIRS_ENV, str(allowed))

    with pytest.raises(ValueError, match="outside"):
        console_fn(project_path=str(outside / "beat.flp"))
    with pytest.raises(ValueError, match="outside"):
        keep_fn(take_id=take_id, flp_path=str(outside / "beat.flp"))

    # Empty string on fl_take_keep is treated as None (safe unsaved-project memory)
    monkeypatch.setenv("FLMCP_BRIDGE_DIR", str(allowed))
    res = keep_fn(take_id=take_id, discard_others=False, flp_path="")
    assert res["ok"] is True


def test_meta_call_raw_and_batch_guard_mixer_load_effect_preset(monkeypatch, tmp_path):
    import os
    import sys
    from fl_studio_mcp import path_guard

    fake_home = tmp_path / "home"
    fake_home.mkdir()
    monkeypatch.setenv("HOME", str(fake_home))
    monkeypatch.setenv("USERPROFILE", str(fake_home))
    monkeypatch.delenv(path_guard.ALLOWED_DIRS_ENV, raising=False)

    calls: list[tuple[str, Any]] = []

    class SpyClient:
        def call(self, action, **params):
            calls.append(("call", action, params))
            return {"ok": True}

        def call_batch(self, batch):
            calls.append(("batch", list(batch)))
            return [{"ok": True} for _ in batch]

    monkeypatch.setattr(meta_tools, "get_client", lambda: SpyClient())
    reg = Registrar()
    meta_tools.register(reg, lambda: {"groups": {}})
    raw_fn = reg.tools["fl_call_raw"]
    batch_fn = reg.tools["fl_batch"]

    # Normal relative FL database names stay allowed
    assert raw_fn("mixer.loadEffect", {"track": 1, "preset": "Patches/Plugin database/Effects/Fruity Limiter.fst"})["ok"]
    assert raw_fn("mixer.loadEffect", {"track": 1, "preset": r"Effects\Fruity Reeverb 2.fst"})["ok"]
    assert len(calls) == 2
    calls.clear()

    # Valid absolute preset inside allowed dir stays allowed
    allowed = tmp_path / "presets"
    allowed.mkdir()
    safe_abs = str(allowed / "Fruity Limiter.fst")
    monkeypatch.setenv(path_guard.ALLOWED_DIRS_ENV, str(allowed))
    assert raw_fn("mixer.loadEffect", {"track": 1, "preset": safe_abs})["ok"]
    assert len(calls) == 1
    calls.clear()

    # Outside FLMCP_ALLOWED_DIRS blocked
    outside_abs = str(tmp_path / "other" / "Fruity Limiter.fst")
    with pytest.raises(ValueError, match="outside"):
        raw_fn("mixer.loadEffect", {"track": 1, "preset": outside_abs})
    assert calls == []

    monkeypatch.delenv(path_guard.ALLOWED_DIRS_ENV, raising=False)
    os_sensitive = (
        str(Path(os.environ.get("SystemRoot") or r"C:\Windows") / "System32" / "evil.fst")
        if sys.platform == "win32"
        else "/etc/passwd"
    )
    bad_presets = [
        "",
        "   ",
        "../../etc/passwd",
        r"Patches\..\..\Windows\System32\evil.fst",
        str(allowed) + "/../secret.fst",
        r"\\evil-server\share\x.fst",
        "//evil-server/share/x.fst",
        r"\\.\PhysicalDrive0",
        "C:relative.fst",
        "Patches/Fruity Limiter.fst:stream",
        "file:///etc/passwd",
        "Patches/evil\x00.fst",
        "Patches/evil\n.fst",
        "~/.ssh/id_rsa",
        os_sensitive,
    ]
    for bad in bad_presets:
        with pytest.raises(ValueError, match="preset|sensitive|NUL|control|empty"):
            raw_fn("mixer.loadEffect", {"track": 1, "preset": bad})
        # fl_batch must validate all items before executing any action in the batch
        with pytest.raises(ValueError):
            batch_fn([
                {"action": "transport.status", "params": {}},
                {"action": "mixer.loadEffect", "params": {"track": 1, "preset": bad}},
            ])
    assert calls == []
