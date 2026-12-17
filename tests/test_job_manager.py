"""BackgroundJobManager: lifecycle, progress, cancellation hooks, conflicts, retention."""

from __future__ import annotations

import os
import subprocess
import sys
import threading
import time
from collections.abc import Iterator
from pathlib import Path

import pytest

from fl_studio_mcp import job_manager, state_store
from fl_studio_mcp.job_manager import (
    BackgroundJobManager,
    JobConflictError,
    JobContext,
    UnknownJobError,
    get_job_manager,
    read_persisted_jobs,
)


@pytest.fixture
def mgr() -> Iterator[BackgroundJobManager]:
    m = BackgroundJobManager(max_workers=2, max_retained=64)
    yield m
    m.shutdown(wait=True)


def _wait_status(m: BackgroundJobManager, job_id: str, status: str, timeout: float = 5.0) -> dict:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        snap = m.status(job_id)
        if snap["status"] == status:
            return snap
        time.sleep(0.01)
    raise AssertionError(f"job {job_id} never reached {status}: {m.status(job_id)}")


def test_submit_runs_and_returns_result(mgr: BackgroundJobManager):
    def work(job: JobContext) -> dict:
        job.report_progress(0.5, "halfway")
        return {"answer": 42, "kind": job.kind}

    info = mgr.submit("analysis", work, label="Answer")
    assert info["status"] in ("queued", "running", "completed")
    assert info["kind"] == "analysis" and info["label"] == "Answer"
    assert len(info["job_id"]) == 12 and "T" in info["created_at"]

    res = mgr.result(info["job_id"], wait_sec=5)
    assert res["status"] == "completed" and res["done"] is True
    assert res["result"] == {"answer": 42, "kind": "analysis"}
    assert res["progress"] == 1.0 and res["message"] == "halfway"
    assert res["elapsed_sec"] >= 0 and "error" not in res


def test_failure_is_reported(mgr: BackgroundJobManager):
    def work(job: JobContext) -> None:
        raise OSError("disk full")

    job_id = mgr.submit("render", work)["job_id"]
    res = mgr.result(job_id, wait_sec=5)
    assert res["status"] == "failed"
    assert res["error"] == "OSError: disk full"
    assert "result" not in res


def test_progress_clamped_and_forwarded(mgr: BackgroundJobManager):
    seen: list[tuple[float, str]] = []
    gate = threading.Event()

    def work(job: JobContext) -> str:
        job.report_progress(-1, "start")
        job.report_progress(float("nan"))
        job.report_progress(0.4)
        gate.wait(5)
        job.report_progress(7, "end")
        return "ok"

    job_id = mgr.submit("x", work, progress_callback=lambda f, m: seen.append((f, m)))["job_id"]
    deadline = time.monotonic() + 5
    while mgr.status(job_id)["progress"] != 0.4 and time.monotonic() < deadline:
        time.sleep(0.01)
    snap = mgr.status(job_id)
    assert snap["status"] == "running" and snap["progress"] == 0.4 and snap["message"] == "start"
    gate.set()
    assert mgr.result(job_id, wait_sec=5)["status"] == "completed"
    assert seen[0] == (0.0, "start")  # first update forwarded
    assert (1.0, "end") in seen  # final update always forwarded
    assert all(0.0 <= f <= 1.0 for f, _ in seen)


def test_progress_callback_errors_are_swallowed(mgr: BackgroundJobManager):
    def boom(f: float, m: str) -> None:
        raise RuntimeError("client gone")

    def work(job: JobContext) -> int:
        job.report_progress(0.5)
        return 1

    job_id = mgr.submit("x", work, progress_callback=boom)["job_id"]
    assert mgr.result(job_id, wait_sec=5)["status"] == "completed"


def test_cancel_running_job_runs_hooks(mgr: BackgroundJobManager):
    started = threading.Event()
    hook_calls: list[str] = []

    def work(job: JobContext) -> str:
        job.register_cancel_hook(lambda: hook_calls.append("terminate"))
        started.set()
        while True:
            job.check_cancelled()
            job.wait_cancelled(0.05)

    job_id = mgr.submit("stems", work)["job_id"]
    assert started.wait(5)
    out = mgr.cancel(job_id)
    assert out["ok"] is True and out["hooks_run"] == 1 and out["cancel_requested"] is True
    res = mgr.result(job_id, wait_sec=5)
    assert res["status"] == "cancelled" and hook_calls == ["terminate"]

    again = mgr.cancel(job_id)
    assert again["ok"] is False and "already cancelled" in again["reason"]


def test_cancel_hook_terminates_subprocess(mgr: BackgroundJobManager):
    started = threading.Event()

    def work(job: JobContext) -> int:
        proc = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(60)"])
        job.register_cancel_hook(proc.terminate)
        started.set()
        return proc.wait(30)

    job_id = mgr.submit("render", work)["job_id"]
    assert started.wait(10)
    t0 = time.monotonic()
    mgr.cancel(job_id)
    res = mgr.result(job_id, wait_sec=15)
    assert res["status"] == "cancelled"  # returned normally after the kill, still cancelled
    assert time.monotonic() - t0 < 15


def test_hook_registered_after_cancel_runs_immediately_and_unregister(mgr: BackgroundJobManager):
    calls: list[str] = []
    ready = threading.Event()
    proceed = threading.Event()

    def work(job: JobContext) -> None:
        unregister = job.register_cancel_hook(lambda: calls.append("removed"))
        unregister()
        ready.set()
        proceed.wait(5)
        job.register_cancel_hook(lambda: calls.append("late"))

    job_id = mgr.submit("x", work)["job_id"]
    assert ready.wait(5)
    mgr.cancel(job_id)
    proceed.set()
    assert mgr.result(job_id, wait_sec=5)["status"] == "cancelled"
    assert calls == ["late"]


def test_cancel_queued_job_never_runs():
    m = BackgroundJobManager(max_workers=1)
    try:
        block = threading.Event()
        ran: list[str] = []
        first = m.submit("a", lambda job: block.wait(5))["job_id"]
        second = m.submit("b", lambda job: ran.append("b"))["job_id"]
        assert m.status(second)["status"] == "queued"
        out = m.cancel(second)
        assert out["ok"] is True and out["status"] == "cancelled"
        block.set()
        assert m.result(first, wait_sec=5)["status"] == "completed"
        assert ran == []
    finally:
        m.shutdown(wait=True)


def test_bounded_concurrency():
    m = BackgroundJobManager(max_workers=2)
    try:
        lock = threading.Lock()
        running = [0]
        peak = [0]
        gate = threading.Event()

        def work(job: JobContext) -> None:
            with lock:
                running[0] += 1
                peak[0] = max(peak[0], running[0])
            gate.wait(5)
            with lock:
                running[0] -= 1

        ids = [m.submit("x", work)["job_id"] for _ in range(5)]
        time.sleep(0.2)
        assert sum(m.status(i)["status"] == "running" for i in ids) == 2
        assert sum(m.status(i)["status"] == "queued" for i in ids) == 3
        gate.set()
        for i in ids:
            assert m.result(i, wait_sec=5)["status"] == "completed"
        assert peak[0] == 2
    finally:
        m.shutdown(wait=True)


def test_conflict_paths_refuse_concurrent_writes(mgr: BackgroundJobManager, tmp_path: Path):
    gate = threading.Event()
    out = tmp_path / "mix.wav"
    first = mgr.submit("render", lambda job: gate.wait(5), conflict_paths=[str(out)])["job_id"]
    same_path_spelled_differently = str(tmp_path / "sub" / ".." / "mix.wav")
    with pytest.raises(JobConflictError, match=first):
        mgr.submit("render", lambda job: None, conflict_paths=[same_path_spelled_differently])
    other = mgr.submit("render", lambda job: None, conflict_paths=[str(tmp_path / "b.wav")])
    assert mgr.result(other["job_id"], wait_sec=5)["status"] == "completed"
    gate.set()
    mgr.result(first, wait_sec=5)
    # Released once finished.
    again = mgr.submit("render", lambda job: "ok", conflict_paths=[str(out)])["job_id"]
    assert mgr.result(again, wait_sec=5)["result"] == "ok"


def test_list_jobs_and_retention():
    m = BackgroundJobManager(max_workers=1, max_retained=3)
    try:
        ids = []
        for i in range(5):
            jid = m.submit("x", lambda job, i=i: i, label=f"job{i}")["job_id"]
            m.result(jid, wait_sec=5)
            ids.append(jid)
        listed = m.list_jobs()
        assert [j["label"] for j in listed] == ["job4", "job3", "job2"]
        assert all("result" not in j for j in listed)
        with pytest.raises(UnknownJobError):
            m.status(ids[0])
        assert len(m.list_jobs(limit=1)) == 1

        gate = threading.Event()
        active = m.submit("y", lambda job: gate.wait(5), label="active")["job_id"]
        _wait_status(m, active, "running")
        assert [j["label"] for j in m.list_jobs(include_finished=False)] == ["active"]
        gate.set()
        m.result(active, wait_sec=5)
    finally:
        m.shutdown(wait=True)


def test_unknown_job_and_bad_args(mgr: BackgroundJobManager):
    with pytest.raises(UnknownJobError):
        mgr.status("nope")
    with pytest.raises(UnknownJobError):
        mgr.cancel("nope")
    with pytest.raises(UnknownJobError):
        mgr.result("nope")
    with pytest.raises(ValueError):
        mgr.submit("x", "not callable")  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        BackgroundJobManager(max_workers=0)


def test_result_wait_times_out(mgr: BackgroundJobManager):
    gate = threading.Event()
    job_id = mgr.submit("x", lambda job: gate.wait(5))["job_id"]
    t0 = time.monotonic()
    res = mgr.result(job_id, wait_sec=0.1)
    assert res["done"] is False and res["status"] in ("queued", "running")
    assert time.monotonic() - t0 < 2
    gate.set()


def test_shutdown_cancels_active_jobs_and_refuses_new():
    m = BackgroundJobManager(max_workers=1)
    hooks: list[str] = []
    started = threading.Event()

    def work(job: JobContext) -> None:
        job.register_cancel_hook(lambda: hooks.append("killed"))
        started.set()
        job.wait_cancelled(10)
        job.check_cancelled()

    running = m.submit("x", work)["job_id"]
    queued = m.submit("x", work)["job_id"]
    assert started.wait(5)
    m.shutdown(wait=True)
    assert m.status(running)["status"] == "cancelled"
    assert m.status(queued)["status"] == "cancelled"
    assert hooks == ["killed"]
    with pytest.raises(RuntimeError):
        m.submit("x", work)


def test_default_singleton():
    assert get_job_manager() is get_job_manager()


def test_pid_is_alive_cross_platform():
    assert job_manager._pid_is_alive(os.getpid()) is True
    assert job_manager._pid_is_alive(0) is False
    assert job_manager._pid_is_alive(-5) is False
    assert job_manager._pid_is_alive(True) is False  # type: ignore[arg-type]

    proc = subprocess.Popen(
        [sys.executable, "-c", "import sys; sys.stdin.read()"],
        stdin=subprocess.PIPE,
    )
    try:
        assert job_manager._pid_is_alive(proc.pid) is True
    finally:
        assert proc.stdin is not None
        proc.stdin.close()
        proc.wait(timeout=5)
    assert job_manager._pid_is_alive(proc.pid) is False


def test_live_peer_jobs_stay_running_and_survive_clear(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    state_root = tmp_path / "jobs_state"

    # Spawn a real live peer process AND a freshly exited dead PID.
    dead_proc = subprocess.Popen([sys.executable, "-c", "pass"])
    dead_proc.wait(timeout=5)
    dead_pid = dead_proc.pid

    live_proc = subprocess.Popen(
        [sys.executable, "-c", "import sys; sys.stdin.read()"],
        stdin=subprocess.PIPE,
    )
    try:
        now = time.time()
        state_store.save_state(
            "jobs",
            {
                "jobs": [
                    {
                        "job_id": "peer_run_001",
                        "kind": "render",
                        "label": "Peer Running",
                        "status": "running",
                        "progress": 0.4,
                        "message": "rendering",
                        "created_at": now - 10,
                        "updated_at": now - 1,
                        "owner_pid": live_proc.pid,
                        "elapsed_sec": 10.0,
                        "run_sec": 9.5,
                        "cancel_requested": False,
                    },
                    {
                        "job_id": "peer_que_002",
                        "kind": "stems",
                        "label": "Peer Queued",
                        "status": "queued",
                        "progress": 0.0,
                        "message": "",
                        "created_at": now - 8,
                        "updated_at": now - 1,
                        "owner_pid": live_proc.pid,
                        "elapsed_sec": 8.0,
                        "run_sec": 0.0,
                        "cancel_requested": False,
                    },
                    {
                        "job_id": "dead_run_003",
                        "kind": "render",
                        "label": "Dead Peer Running",
                        "status": "running",
                        "progress": 0.2,
                        "message": "working",
                        "created_at": now - 20,
                        "updated_at": now - 15,
                        "owner_pid": dead_pid,
                        "elapsed_sec": 20.0,
                        "run_sec": 19.0,
                        "cancel_requested": False,
                    },
                    {
                        "job_id": "legacy_no_pid",
                        "kind": "analysis",
                        "label": "Legacy Active",
                        "status": "running",
                        "progress": 0.1,
                        "message": "",
                        "created_at": now - 30,
                        "elapsed_sec": 30.0,
                        "run_sec": 29.0,
                        "cancel_requested": False,
                    },
                    {
                        "job_id": "peer_done_004",
                        "kind": "analysis",
                        "label": "Peer Finished",
                        "status": "completed",
                        "progress": 1.0,
                        "message": "ok",
                        "created_at": now - 25,
                        "updated_at": now - 20,
                        "owner_pid": live_proc.pid,
                        "elapsed_sec": 5.0,
                        "run_sec": 4.5,
                        "cancel_requested": False,
                    },
                ]
            },
            base_dir=state_root,
        )

        mgr = BackgroundJobManager(max_workers=1, persist=True, state_dir=state_root)
        try:
            # Live peer active jobs stay active read-only snapshots; dead & legacy become interrupted.
            assert mgr.status("peer_run_001")["status"] == "running"
            assert mgr.status("peer_run_001")["done"] is False
            assert mgr.status("peer_run_001")["read_only"] is True
            assert mgr.status("peer_que_002")["status"] == "queued"
            assert mgr.status("dead_run_003")["status"] == "interrupted"
            assert mgr.status("legacy_no_pid")["status"] == "interrupted"

            # Refuses to cancel a peer-owned job.
            cancel_peer = mgr.cancel("peer_run_001")
            assert cancel_peer["ok"] is False and "another live process" in cancel_peer["reason"]

            # Persisted file did NOT corrupt live peer jobs into "interrupted".
            disk = state_store.load_state("jobs", base_dir=state_root)
            assert disk is not None
            by_id = {row["job_id"]: row for row in disk["jobs"]}
            assert by_id["peer_run_001"]["status"] == "running"
            assert by_id["peer_que_002"]["status"] == "queued"
            assert by_id["dead_run_003"]["status"] == "interrupted"
            assert by_id["legacy_no_pid"]["status"] == "interrupted"

            # Submitting a local job persists owner_pid + updated_at and preserves live peer jobs.
            local_id = mgr.submit("analysis", lambda _ctx: "ok", label="Local Job")["job_id"]
            assert mgr.result(local_id, wait_sec=5)["status"] == "completed"
            disk_after = state_store.load_state("jobs", base_dir=state_root)
            assert disk_after is not None
            after_by_id = {row["job_id"]: row for row in disk_after["jobs"]}
            assert after_by_id[local_id]["owner_pid"] == os.getpid()
            assert isinstance(after_by_id[local_id]["updated_at"], float)
            assert after_by_id["peer_run_001"]["status"] == "running"

            # clear() drops finished jobs & local-PID jobs while preserving live peer active jobs!
            cleared = mgr.clear()
            assert cleared == 4  # dead_run_003, legacy_no_pid, peer_done_004, local_id
            disk_cleared = state_store.load_state("jobs", base_dir=state_root)
            assert disk_cleared is not None
            cleared_ids = {row["job_id"]: row["status"] for row in disk_cleared["jobs"]}
            assert cleared_ids == {"peer_run_001": "running", "peer_que_002": "queued"}

            # OSError in _persist_locked() never crashes submit().
            monkeypatch.setattr(
                job_manager.state_store,
                "update_state",
                lambda *_a, **_k: (_ for _ in ()).throw(PermissionError("read-only")),
            )
            j_ro = mgr.submit("analysis", lambda _ctx: "still_ok", label="ReadOnlyDisk")["job_id"]
            assert mgr.result(j_ro, wait_sec=5)["status"] == "completed"
        finally:
            mgr.shutdown(wait=True)
    finally:
        assert live_proc.stdin is not None
        live_proc.stdin.close()
        live_proc.wait(timeout=5)


def test_read_persisted_jobs_is_pure_read_only(tmp_path: Path):
    state_root = tmp_path / "ro_jobs_state"
    dead_proc = subprocess.Popen([sys.executable, "-c", "pass"])
    dead_proc.wait(timeout=5)
    live_proc = subprocess.Popen(
        [sys.executable, "-c", "import sys; sys.stdin.read()"],
        stdin=subprocess.PIPE,
    )
    try:
        now = time.time()
        path = state_store.save_state(
            "jobs",
            {
                "jobs": [
                    {
                        "job_id": "ro_done",
                        "kind": "analysis",
                        "label": "Done",
                        "status": "completed",
                        "progress": 1.0,
                        "message": "",
                        "created_at": now - 30,
                        "updated_at": now - 25,
                        "owner_pid": live_proc.pid,
                        "elapsed_sec": 5.0,
                        "run_sec": 5.0,
                        "cancel_requested": False,
                    },
                    {
                        "job_id": "ro_dead",
                        "kind": "render",
                        "label": "Dead",
                        "status": "running",
                        "progress": 0.5,
                        "message": "half",
                        "created_at": now - 20,
                        "updated_at": now - 15,
                        "owner_pid": dead_proc.pid,
                        "elapsed_sec": 20.0,
                        "run_sec": 19.0,
                        "cancel_requested": False,
                    },
                    {
                        "job_id": "ro_live",
                        "kind": "stems",
                        "label": "Live",
                        "status": "running",
                        "progress": 0.25,
                        "message": "running",
                        "created_at": now - 5,
                        "updated_at": now - 1,
                        "owner_pid": live_proc.pid,
                        "elapsed_sec": 5.0,
                        "run_sec": 4.5,
                        "cancel_requested": False,
                    },
                ]
            },
            base_dir=state_root,
        )
        assert path is not None
        before_bytes = path.read_bytes()

        snaps = read_persisted_jobs(state_dir=state_root)
        assert [s["job_id"] for s in snaps] == ["ro_live", "ro_dead", "ro_done"]
        by_id = {s["job_id"]: s for s in snaps}
        assert by_id["ro_live"]["status"] == "running" and by_id["ro_live"]["done"] is False
        assert by_id["ro_dead"]["status"] == "interrupted" and by_id["ro_dead"]["done"] is True
        assert by_id["ro_done"]["status"] == "completed" and by_id["ro_done"]["done"] is True

        # Active-only filter and limit work cleanly.
        assert [s["job_id"] for s in read_persisted_jobs(state_dir=state_root, include_finished=False)] == ["ro_live"]
        assert len(read_persisted_jobs(state_dir=state_root, limit=2)) == 2

        # Zero mutation on disk!
        assert path.read_bytes() == before_bytes
    finally:
        assert live_proc.stdin is not None
        live_proc.stdin.close()
        live_proc.wait(timeout=5)
