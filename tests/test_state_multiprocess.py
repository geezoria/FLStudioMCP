"""Real multi-process concurrency tests for `state_store` and durable managers.

Every test spawns real Python subprocesses via ``subprocess.Popen([sys.executable, "-c", ...])``
against an isolated ``tmp_path`` ``FLMCP_STATE_DIR`` (with isolated ``HOME`` / ``USERPROFILE``)
so it runs identically on Windows ``spawn`` and POSIX with zero leakage into ``~/.flmcp/state``.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import textwrap
import time
from pathlib import Path

import pytest

from fl_studio_mcp import action_journal, flp_builder, project_sync, state_store

_SRC_ROOT = str(Path(state_store.__file__).resolve().parents[1])


def _worker_env(tmp_path: Path, state_root: Path) -> dict[str, str]:
    fake_home = tmp_path / "mp_home"
    fake_home.mkdir(exist_ok=True)
    env = os.environ.copy()
    env["HOME"] = str(fake_home)
    env["USERPROFILE"] = str(fake_home)
    env[state_store.STATE_DIR_ENV] = str(state_root)
    env.pop(state_store.PERSIST_STATE_ENV, None)
    env.pop(action_journal.JOURNAL_PATH_ENV, None)
    prev_py = env.get("PYTHONPATH", "")
    env["PYTHONPATH"] = f"{_SRC_ROOT}{os.pathsep}{prev_py}" if prev_py else _SRC_ROOT
    return env


def _run_barrier_workers(
    tmp_path: Path,
    state_root: Path,
    code: str,
    worker_args: list[list[str]],
    *,
    timeout: float = 30.0,
) -> list[tuple[int, str, str]]:
    """Launch worker subprocesses, release them simultaneously via a barrier file, and collect output."""
    barrier_dir = tmp_path / f"barrier_{time.time_ns()}"
    barrier_dir.mkdir(parents=True, exist_ok=True)
    go_file = barrier_dir / "go"
    env = _worker_env(tmp_path, state_root)

    procs: list[subprocess.Popen[str]] = []
    ready_files: list[Path] = []
    try:
        for idx, args in enumerate(worker_args):
            ready = barrier_dir / f"ready_{idx}"
            ready_files.append(ready)
            proc = subprocess.Popen(
                [sys.executable, "-c", code, str(ready), str(go_file), *args],
                env=env,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
            )
            procs.append(proc)

        deadline = time.monotonic() + timeout
        while not all(r.exists() for r in ready_files):
            for proc in procs:
                if proc.poll() is not None:
                    out, err = proc.communicate(timeout=5)
                    raise AssertionError(f"Worker exited early ({proc.returncode}): stdout={out!r} stderr={err!r}")
            if time.monotonic() >= deadline:
                raise TimeoutError("Timed out waiting for worker subprocesses to reach barrier")
            time.sleep(0.01)

        go_file.write_text("go\n", encoding="utf-8")

        results: list[tuple[int, str, str]] = []
        for proc in procs:
            remaining = max(1.0, deadline - time.monotonic())
            out, err = proc.communicate(timeout=remaining)
            results.append((proc.returncode, out, err))
        return results
    finally:
        for proc in procs:
            if proc.poll() is None:
                proc.kill()
                try:
                    proc.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    pass


def _assert_no_home_leak(tmp_path: Path) -> None:
    assert not (tmp_path / "mp_home" / ".flmcp").exists(), "Subprocess leaked into ~/.flmcp!"


def test_multiprocess_update_state_zero_lost_updates(tmp_path: Path) -> None:
    """4 concurrent subprocesses x 15 updates = 60 keys, counter == 60, generation == 60, 0 corruption."""
    state_root = tmp_path / "state"
    worker_code = textwrap.dedent(
        """
        import sys, time
        from pathlib import Path
        from fl_studio_mcp import state_store

        ready = Path(sys.argv[1])
        go = Path(sys.argv[2])
        wid = int(sys.argv[3])
        iters = int(sys.argv[4])

        ready.write_text("ready", encoding="utf-8")
        while not go.exists():
            time.sleep(0.002)

        for i in range(iters):
            key = f"w{wid}_{i:02d}"

            def _inc(cur):
                data = dict(cur) if isinstance(cur, dict) else {}
                data["counter"] = int(data.get("counter", 0)) + 1
                keys = dict(data.get("keys") or {})
                keys[key] = wid
                data["keys"] = keys
                return data

            out = state_store.update_state("mp_counter", _inc, timeout=15.0)
            assert out is not None and key in out["keys"]
        """
    )

    results = _run_barrier_workers(
        tmp_path,
        state_root,
        worker_code,
        [[str(wid), "15"] for wid in range(4)],
    )
    for rc, out, err in results:
        assert rc == 0, f"Worker failed (rc={rc}): stdout={out!r} stderr={err!r}"

    record = state_store.load_state_record("mp_counter", base_dir=state_root)
    assert record is not None
    assert record["generation"] == 60
    assert record["data"]["counter"] == 60
    expected_keys = {f"w{wid}_{i:02d}" for wid in range(4) for i in range(15)}
    assert set(record["data"]["keys"]) == expected_keys
    assert not list(state_root.glob("*.tmp"))
    assert not list(state_root.glob("*.corrupt-*"))
    _assert_no_home_leak(tmp_path)


def test_multiprocess_state_lock_excludes_other_process_until_released(tmp_path: Path) -> None:
    """Holding `state_lock` in a child process blocks the parent until release (and raises TimeoutError)."""
    state_root = tmp_path / "state"
    ready = tmp_path / "lock_held"
    release = tmp_path / "lock_release"
    env = _worker_env(tmp_path, state_root)

    holder_code = textwrap.dedent(
        """
        import sys, time
        from pathlib import Path
        from fl_studio_mcp import state_store

        ready = Path(sys.argv[1])
        release = Path(sys.argv[2])
        with state_store.state_lock("hold_ns", timeout=5.0):
            ready.write_text("held", encoding="utf-8")
            deadline = time.monotonic() + 15.0
            while not release.exists() and time.monotonic() < deadline:
                time.sleep(0.01)
        """
    )
    proc = subprocess.Popen(
        [sys.executable, "-c", holder_code, str(ready), str(release)],
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    try:
        deadline = time.monotonic() + 10.0
        while not ready.exists():
            assert proc.poll() is None, proc.communicate(timeout=5)
            assert time.monotonic() < deadline, "Timed out waiting for child to acquire state_lock"
            time.sleep(0.01)

        with pytest.raises(TimeoutError):
            with state_store.state_lock("hold_ns", base_dir=state_root, timeout=0.12):
                pass

        release.write_text("go", encoding="utf-8")
        out, err = proc.communicate(timeout=10.0)
        assert proc.returncode == 0, f"Holder failed: stdout={out!r} stderr={err!r}"

        with state_store.state_lock("hold_ns", base_dir=state_root, timeout=2.0):
            assert state_store.save_state("hold_ns", {"acquired": True}, base_dir=state_root) is not None
    finally:
        if proc.poll() is None:
            proc.kill()
            proc.wait(timeout=5)
    _assert_no_home_leak(tmp_path)


def test_multiprocess_project_sync_preserves_all_distinct_projects(tmp_path: Path) -> None:
    """3 concurrent subprocesses recording live baselines on distinct .flp files keep all 3 projects."""
    state_root = tmp_path / "state"
    flp_paths = []
    for idx in range(3):
        p = tmp_path / f"Track_{idx}.flp"
        p.write_bytes(f"FLhd-demo-track-{idx}".encode())
        flp_paths.append(p)

    worker_code = textwrap.dedent(
        """
        import sys, time
        from pathlib import Path
        from fl_studio_mcp import project_sync, state_store

        ready = Path(sys.argv[1])
        go = Path(sys.argv[2])
        flp = Path(sys.argv[3])
        ver = sys.argv[4]

        tracker = project_sync.ProjectSyncTracker(persist=True, state_dir=state_store.state_dir())
        ready.write_text("ready", encoding="utf-8")
        while not go.exists():
            time.sleep(0.002)

        res = tracker.record_live_baseline(flp, version_id=ver, fl_title=f"{flp.name} - FL Studio 2026")
        assert res["ok"] is True
        """
    )

    results = _run_barrier_workers(
        tmp_path,
        state_root,
        worker_code,
        [[str(flp), f"v000{idx + 1}"] for idx, flp in enumerate(flp_paths)],
    )
    for rc, out, err in results:
        assert rc == 0, f"Worker failed (rc={rc}): stdout={out!r} stderr={err!r}"

    sync_file = state_root / "project_sync.json"
    assert sync_file.is_file()
    raw = json.loads(sync_file.read_text(encoding="utf-8"))
    assert raw["generation"] >= 3
    names = {row["project_name"] for row in raw["data"]["projects"]}
    assert names == {"Track_0.flp", "Track_1.flp", "Track_2.flp"}

    reloaded = project_sync.ProjectSyncTracker(persist=True, state_dir=state_root)
    for idx, flp in enumerate(flp_paths):
        rec = reloaded.get_record(flp)
        assert rec is not None
        assert rec["live_version_id"] == f"v000{idx + 1}"
        assert rec["live_sha256"] == project_sync.file_fingerprint(flp)["sha256"]
    _assert_no_home_leak(tmp_path)


def test_multiprocess_action_journal_preserves_all_entries(tmp_path: Path) -> None:
    """3 concurrent subprocesses recording ActionJournal entries preserve every entry without clobbering."""
    state_root = tmp_path / "state"
    worker_code = textwrap.dedent(
        """
        import sys, time
        from pathlib import Path
        from fl_studio_mcp import action_journal

        ready = Path(sys.argv[1])
        go = Path(sys.argv[2])
        wid = int(sys.argv[3])
        count = int(sys.argv[4])

        journal = action_journal.ActionJournal(persist_path=action_journal.default_state_journal_path())
        ready.write_text("ready", encoding="utf-8")
        while not go.exists():
            time.sleep(0.002)

        for i in range(count):
            entry = journal.record(
                "pattern_rename",
                {"worker": wid, "seq": i},
                result={"ok": True},
            )
            assert entry is not None and entry.id >= 1
        """
    )

    results = _run_barrier_workers(
        tmp_path,
        state_root,
        worker_code,
        [[str(wid), "10"] for wid in range(3)],
    )
    for rc, out, err in results:
        assert rc == 0, f"Worker failed (rc={rc}): stdout={out!r} stderr={err!r}"

    jpath = state_root / "action_journal.json"
    assert jpath.is_file()
    doc = json.loads(jpath.read_text(encoding="utf-8"))
    assert doc["version"] == action_journal.JOURNAL_FILE_VERSION
    assert len(doc["entries"]) == 30
    assert [row["id"] for row in doc["entries"]] == list(range(1, 31))
    assert doc["next_id"] == 31

    seen_pairs = {(row["args"]["worker"], row["args"]["seq"]) for row in doc["entries"]}
    expected_pairs = {(wid, i) for wid in range(3) for i in range(10)}
    assert seen_pairs == expected_pairs
    assert not list(state_root.glob("*.tmp"))
    assert not list(state_root.glob("*.corrupt-*"))
    _assert_no_home_leak(tmp_path)


def test_multiprocess_transactions_takes_and_jobs_preserve_concurrent_writes(tmp_path: Path) -> None:
    """3 concurrent subprocesses writing FlpTransactionManager, TakesStore & BackgroundJobManager keep all rows."""
    state_root = tmp_path / "state"
    flps = []
    for idx in range(3):
        p = tmp_path / f"Proj_{idx}.flp"
        flp_builder.build_flp(
            p,
            tempo=120.0 + idx,
            title=f"Proj {idx}",
            channels=[{"name": "Kick", "kind": "sampler", "mixer_track": 1}],
            patterns=[{
                "index": 1,
                "name": "Pat",
                "notes": [{"channel": 0, "midi": 60, "start_bar": 0.0, "length_bars": 0.25}],
            }],
            dry_run=False,
        )
        flps.append(p)

    worker_code = textwrap.dedent(
        """
        import sys, time
        from pathlib import Path
        from fl_studio_mcp import flp_transaction, job_manager, state_store, variations

        ready = Path(sys.argv[1])
        go = Path(sys.argv[2])
        wid = int(sys.argv[3])
        flp = Path(sys.argv[4])

        sdir = state_store.state_dir()
        tx_mgr = flp_transaction.FlpTransactionManager(state_dir=sdir, persist_pending=True)
        takes = variations.TakesStore(persist=True, state_dir=sdir)
        jobs = job_manager.BackgroundJobManager(max_workers=1, persist=True, state_dir=sdir)

        ready.write_text("ready", encoding="utf-8")
        while not go.exists():
            time.sleep(0.002)

        try:
            began = tx_mgr.begin(flp, label=f"tx-{wid}")
            tx_mgr.queue(began["tx_id"], "set_tempo", tempo=130.0 + wid)

            batch = takes.register_batch(
                kind="compose",
                label=f"batch-{wid}",
                takes=[{"label": f"w{wid}_v1"}, {"label": f"w{wid}_v2"}],
            )
            takes.keep_take(batch["takes"][0]["take_id"], log_memory=False)

            jid = jobs.submit("analysis", lambda _ctx: {"wid": wid}, label=f"job-{wid}")["job_id"]
            assert jobs.result(jid, wait_sec=10.0)["status"] == "completed"
        finally:
            jobs.shutdown(wait=True)
        """
    )

    results = _run_barrier_workers(
        tmp_path,
        state_root,
        worker_code,
        [[str(wid), str(flp)] for wid, flp in enumerate(flps)],
    )
    for rc, out, err in results:
        assert rc == 0, f"Worker failed (rc={rc}): stdout={out!r} stderr={err!r}"

    tx_doc = state_store.load_state("transactions", base_dir=state_root)
    assert tx_doc is not None
    assert {r["label"] for r in tx_doc["transactions"]} == {"tx-0", "tx-1", "tx-2"}

    takes_doc = state_store.load_state("takes", base_dir=state_root)
    assert takes_doc is not None
    assert {b["label"] for b in takes_doc["batches"]} == {"batch-0", "batch-1", "batch-2"}
    for batch in takes_doc["batches"]:
        statuses = sorted(t["status"] for t in batch["takes"])
        assert statuses == ["discarded", "kept"]

    jobs_doc = state_store.load_state("jobs", base_dir=state_root)
    assert jobs_doc is not None
    assert {j["label"] for j in jobs_doc["jobs"]} == {"job-0", "job-1", "job-2"}
    assert all(j["status"] == "completed" for j in jobs_doc["jobs"])

    assert not list(state_root.glob("*.tmp"))
    assert not list(state_root.glob("*.corrupt-*"))
    _assert_no_home_leak(tmp_path)


def test_multiprocess_live_peer_job_not_corrupted_by_peer_startup_or_clear(tmp_path: Path) -> None:
    """A second process starting BackgroundJobManager or calling clear() never interrupts a live peer's job."""
    state_root = tmp_path / "state"
    running_flag = tmp_path / "job_running"
    release_flag = tmp_path / "job_release"
    env = _worker_env(tmp_path, state_root)

    peer1_code = textwrap.dedent(
        """
        import os, sys, time
        from pathlib import Path
        from fl_studio_mcp import job_manager, state_store

        running_flag = Path(sys.argv[1])
        release_flag = Path(sys.argv[2])
        mgr = job_manager.BackgroundJobManager(max_workers=1, persist=True, state_dir=state_store.state_dir())
        try:
            def long_work(_ctx):
                running_flag.write_text(str(os.getpid()), encoding="utf-8")
                deadline = time.monotonic() + 20.0
                while not release_flag.exists() and time.monotonic() < deadline:
                    time.sleep(0.02)
                return {"done": True}

            jid = mgr.submit("render", long_work, label="Peer1 Live Render")["job_id"]
            deadline = time.monotonic() + 20.0
            while not running_flag.exists() and time.monotonic() < deadline:
                time.sleep(0.01)
            res = mgr.result(jid, wait_sec=20.0)
            assert res["status"] == "completed", res
        finally:
            mgr.shutdown(wait=True)
        """
    )

    peer2_code = textwrap.dedent(
        """
        from fl_studio_mcp import job_manager, state_store

        sdir = state_store.state_dir()
        # 1. Pure read-only observer sees peer1's running job intact.
        ro = job_manager.read_persisted_jobs(state_dir=sdir)
        assert len(ro) == 1 and ro[0]["label"] == "Peer1 Live Render" and ro[0]["status"] == "running", ro

        # 2. Peer2 manager startup does NOT mark peer1's live job interrupted.
        mgr2 = job_manager.BackgroundJobManager(max_workers=1, persist=True, state_dir=sdir)
        try:
            peer1_id = ro[0]["job_id"]
            snap = mgr2.status(peer1_id)
            assert snap["status"] == "running" and snap["done"] is False, snap

            # 3. Peer2 submits + finishes its own job, then calls clear(): peer1's live job survives!
            j2 = mgr2.submit("analysis", lambda _ctx: "ok", label="Peer2 Local")["job_id"]
            assert mgr2.result(j2, wait_sec=10.0)["status"] == "completed"
            assert mgr2.clear() == 1
        finally:
            mgr2.shutdown(wait=True)
        """
    )

    proc1 = subprocess.Popen(
        [sys.executable, "-c", peer1_code, str(running_flag), str(release_flag)],
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    try:
        deadline = time.monotonic() + 15.0
        while not running_flag.exists():
            assert proc1.poll() is None, proc1.communicate(timeout=5)
            assert time.monotonic() < deadline, "Timed out waiting for peer1 job to start"
            time.sleep(0.01)
        # Wait briefly so _run()'s _persist_locked() finishes writing status="running".
        while True:
            disk = state_store.load_state("jobs", base_dir=state_root)
            if disk and any(r["status"] == "running" for r in disk["jobs"]):
                break
            assert time.monotonic() < deadline, "Timed out waiting for peer1 running status on disk"
            time.sleep(0.01)

        proc2 = subprocess.run(
            [sys.executable, "-c", peer2_code],
            env=env,
            capture_output=True,
            text=True,
            timeout=20.0,
        )
        assert proc2.returncode == 0, f"Peer2 failed: stdout={proc2.stdout!r} stderr={proc2.stderr!r}"

        # While peer1 is still alive, jobs.json MUST still show peer1's job as "running" (never "interrupted").
        peer1_pid = int(running_flag.read_text(encoding="utf-8").strip())
        mid_disk = state_store.load_state("jobs", base_dir=state_root)
        assert mid_disk is not None
        assert len(mid_disk["jobs"]) == 1
        assert mid_disk["jobs"][0]["label"] == "Peer1 Live Render"
        assert mid_disk["jobs"][0]["status"] == "running"
        assert mid_disk["jobs"][0]["owner_pid"] == peer1_pid

        release_flag.write_text("go", encoding="utf-8")
        out1, err1 = proc1.communicate(timeout=15.0)
        assert proc1.returncode == 0, f"Peer1 failed: stdout={out1!r} stderr={err1!r}"

        final_disk = state_store.load_state("jobs", base_dir=state_root)
        assert final_disk is not None
        assert any(r["label"] == "Peer1 Live Render" and r["status"] == "completed" for r in final_disk["jobs"])
    finally:
        release_flag.write_text("go", encoding="utf-8")
        if proc1.poll() is None:
            proc1.kill()
            proc1.wait(timeout=5)
    _assert_no_home_leak(tmp_path)


def test_multiprocess_explicit_journal_locked_even_when_persist_state_disabled(tmp_path: Path) -> None:
    """3 subprocesses with FLMCP_PERSIST_STATE=0 + explicit FLMCP_JOURNAL_PATH still lock & preserve all 30 entries."""
    state_root = tmp_path / "state"
    jpath = tmp_path / "explicit_journal.json"
    worker_code = textwrap.dedent(
        """
        import os, sys, time
        from pathlib import Path
        from fl_studio_mcp import action_journal, state_store

        os.environ[state_store.PERSIST_STATE_ENV] = "0"
        ready = Path(sys.argv[1])
        go = Path(sys.argv[2])
        wid = int(sys.argv[3])
        jpath = Path(sys.argv[4])

        journal = action_journal.ActionJournal(persist_path=jpath)
        ready.write_text("ready", encoding="utf-8")
        while not go.exists():
            time.sleep(0.002)

        for i in range(10):
            entry = journal.record("pattern_rename", {"worker": wid, "seq": i}, result={"ok": True})
            assert entry is not None and entry.id >= 1
        """
    )

    results = _run_barrier_workers(
        tmp_path,
        state_root,
        worker_code,
        [[str(wid), str(jpath)] for wid in range(3)],
    )
    for rc, out, err in results:
        assert rc == 0, f"Worker failed (rc={rc}): stdout={out!r} stderr={err!r}"

    doc = json.loads(jpath.read_text(encoding="utf-8"))
    assert len(doc["entries"]) == 30
    assert [row["id"] for row in doc["entries"]] == list(range(1, 31))
    assert {(row["args"]["worker"], row["args"]["seq"]) for row in doc["entries"]} == {
        (wid, i) for wid in range(3) for i in range(10)
    }
    _assert_no_home_leak(tmp_path)


def test_multiprocess_takes_per_take_merge_inside_shared_batch(tmp_path: Path) -> None:
    """3 subprocesses concurrently resolving distinct takes in the SAME batch preserve all resolutions."""
    from fl_studio_mcp import variations

    state_root = tmp_path / "state"
    seed = variations.TakesStore(persist=True, state_dir=state_root)
    batch = seed.register_batch(
        kind="compose",
        label="Shared Batch",
        takes=[{"label": f"v{i}"} for i in range(1, 5)],
    )
    bid = batch["batch_id"]
    t1, t2, t3, t4 = (t["take_id"] for t in batch["takes"])

    worker_code = textwrap.dedent(
        """
        import sys, time
        from pathlib import Path
        from fl_studio_mcp import state_store, variations

        ready = Path(sys.argv[1])
        go = Path(sys.argv[2])
        action = sys.argv[3]
        take_id = sys.argv[4]

        store = variations.TakesStore(persist=True, state_dir=state_store.state_dir())
        ready.write_text("ready", encoding="utf-8")
        while not go.exists():
            time.sleep(0.002)

        if action == "keep":
            store.keep_take(take_id, discard_others=False, log_memory=False)
        else:
            store.discard_take(take_id)
        """
    )

    results = _run_barrier_workers(
        tmp_path,
        state_root,
        worker_code,
        [["discard", t1], ["keep", t2], ["discard", t3]],
    )
    for rc, out, err in results:
        assert rc == 0, f"Worker failed (rc={rc}): stdout={out!r} stderr={err!r}"

    final_store = variations.TakesStore(persist=True, state_dir=state_root)
    statuses = {t["take_id"]: t["status"] for t in final_store.get_batch(bid)["takes"]}
    assert statuses == {t1: "discarded", t2: "kept", t3: "discarded", t4: "pending"}
    _assert_no_home_leak(tmp_path)


def test_case_probe_is_not_fooled_by_a_file_replaced_mid_check(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A peer replacing the journal during the letter-case check must not change the answer (or the lock name)."""
    folder = tmp_path / "State"
    folder.mkdir()
    if not (tmp_path / "sTATE").exists():
        pytest.skip("needs a case-insensitive disk")
    journal = folder / "action_journal.json"
    journal.write_text("old", encoding="utf-8")
    real_samefile = os.path.samefile

    def samefile_with_busy_peer(a: str | Path, b: str | Path) -> bool:
        if Path(a).name.lower() != journal.name:
            return real_samefile(a, b)
        before = os.stat(a)
        fresh = folder / "peer.tmp"
        fresh.write_text("new", encoding="utf-8")
        os.replace(fresh, journal)
        return os.path.samestat(before, os.stat(b))

    monkeypatch.setattr(os.path, "samefile", samefile_with_busy_peer)
    assert state_store._probe_case_insensitive_dir(journal, os.stat(folder).st_dev) is True
