"""Tests for `state_store.py` and durable state wiring across runtime managers."""

from __future__ import annotations

import errno
import gc
import json
import os
import threading
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest

from fl_studio_mcp import (
    action_journal,
    flp_builder,
    flp_transaction,
    job_manager,
    state_store,
    variations,
)


@pytest.fixture(autouse=True)
def _clean_state_env(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv(state_store.STATE_DIR_ENV, raising=False)
    monkeypatch.delenv(state_store.PERSIST_STATE_ENV, raising=False)
    monkeypatch.delenv(action_journal.JOURNAL_PATH_ENV, raising=False)


# ---------------------------------------------------------------------------
# state_store core
# ---------------------------------------------------------------------------


def test_state_dir_and_persistence_flag(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path,
) -> None:
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("USERPROFILE", str(tmp_path))
    assert state_store.state_dir() == tmp_path / ".flmcp" / "state"

    custom = tmp_path / "custom_state"
    monkeypatch.setenv(state_store.STATE_DIR_ENV, str(custom))
    assert state_store.state_dir() == custom

    assert state_store.is_persistence_enabled() is True
    for falsy in ("0", "false", "FALSE", "no", "off", " no "):
        monkeypatch.setenv(state_store.PERSIST_STATE_ENV, falsy)
        assert state_store.is_persistence_enabled() is False
    for truthy in ("1", "true", "yes", "on", ""):
        monkeypatch.setenv(state_store.PERSIST_STATE_ENV, truthy)
        assert state_store.is_persistence_enabled() is True


@pytest.mark.parametrize(
    "bad_ns",
    ["", "../escape", "a/b", "a\\b", "UpperCase", "has space", "a" * 65, "bad\x00ns", 123],
)
def test_namespace_validation(bad_ns: object, tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="Invalid state namespace"):
        state_store.load_state(bad_ns, base_dir=tmp_path)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="Invalid state namespace"):
        state_store.save_state(bad_ns, {}, base_dir=tmp_path)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="Invalid state namespace"):
        state_store.clear_state(bad_ns, base_dir=tmp_path)  # type: ignore[arg-type]


def test_save_load_clear_roundtrip_and_nan_sanitization(tmp_path: Path) -> None:
    state_root = tmp_path / "nested" / "state"
    saved = state_store.save_state(
        "my_ns-1",
        {"count": 3, "items": ["a", "b"], "bad_float": float("nan"), "inf": float("inf")},
        base_dir=state_root,
        schema_version=2,
    )
    assert saved == state_root / "my_ns-1.json"
    assert saved.is_file()
    assert not list(state_root.glob("*.tmp"))

    record = state_store.load_state_record("my_ns-1", base_dir=state_root)
    assert record is not None
    assert record["schema_version"] == 2
    assert isinstance(record["saved_at"], float)
    assert record["data"] == {"count": 3, "items": ["a", "b"], "bad_float": None, "inf": None}
    assert state_store.load_state("my_ns-1", base_dir=state_root) == record["data"]

    assert state_store.clear_state("my_ns-1", base_dir=state_root) is True
    assert state_store.clear_state("my_ns-1", base_dir=state_root) is False
    assert state_store.load_state("my_ns-1", base_dir=state_root) is None


def test_load_state_max_age_sec(tmp_path: Path) -> None:
    path = state_store.save_state("ttl_test", {"v": 1}, base_dir=tmp_path)
    assert path is not None
    # Rewrite saved_at to 2 hours ago.
    raw = json.loads(path.read_text(encoding="utf-8"))
    raw["saved_at"] = time.time() - 7200
    path.write_text(json.dumps(raw), encoding="utf-8")

    assert state_store.load_state("ttl_test", base_dir=tmp_path, max_age_sec=3600) is None
    # Expired files are NOT quarantined (still readable without max_age_sec).
    assert path.is_file()
    assert not list(tmp_path.glob("*.corrupt-*"))
    assert state_store.load_state("ttl_test", base_dir=tmp_path, max_age_sec=10000) == {"v": 1}

    with pytest.raises(ValueError, match="max_age_sec"):
        state_store.load_state("ttl_test", base_dir=tmp_path, max_age_sec=-1.0)


@pytest.mark.parametrize(
    "corrupt_bytes",
    [
        b"{not valid json",
        b"\xff\xfe\x00not utf8",
        b"[1, 2, 3]",
        b'{"schema_version": 1, "saved_at": 100, "data": "not-a-dict"}',
        b'{"schema_version": 1, "saved_at": "bad", "data": {}}',
    ],
)
def test_corrupt_state_file_is_quarantined(tmp_path: Path, corrupt_bytes: bytes) -> None:
    target = tmp_path / "broken.json"
    target.write_bytes(corrupt_bytes)
    assert state_store.load_state("broken", base_dir=tmp_path) is None
    assert not target.exists()
    quarantined = list(tmp_path.glob("broken.json.corrupt-*"))
    assert len(quarantined) == 1
    assert quarantined[0].read_bytes() == corrupt_bytes


def test_persistence_opt_out_disables_disk_io(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path,
) -> None:
    # Seed a file first while persistence is enabled.
    assert state_store.save_state("opt", {"k": "v"}, base_dir=tmp_path) is not None

    monkeypatch.setenv(state_store.PERSIST_STATE_ENV, "0")
    assert state_store.load_state("opt", base_dir=tmp_path) is None
    assert state_store.save_state("opt2", {"k": "v2"}, base_dir=tmp_path) is None
    assert not (tmp_path / "opt2.json").exists()
    # clear_state must also be a no-op without unlinking existing files when persistence is disabled.
    assert state_store.clear_state("opt", base_dir=tmp_path) is False
    assert (tmp_path / "opt.json").is_file()


def test_windows_permission_error_retry_and_exhaustion(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path,
) -> None:
    sleeps: list[float] = []
    monkeypatch.setattr(state_store.time, "sleep", lambda s: sleeps.append(s))

    real_replace = os.replace
    attempts = {"n": 0}

    def flaky_replace(src: str | os.PathLike[str], dst: str | os.PathLike[str]) -> None:
        attempts["n"] += 1
        if attempts["n"] <= 2:
            raise PermissionError("transient lock")
        real_replace(src, dst)

    monkeypatch.setattr(state_store.os, "replace", flaky_replace)
    written = state_store.save_state("retry_ok", {"ok": True}, base_dir=tmp_path)
    assert written == tmp_path / "retry_ok.json"
    assert attempts["n"] == 3
    assert sleeps == [pytest.approx(0.02), pytest.approx(0.04)]
    assert state_store.load_state("retry_ok", base_dir=tmp_path) == {"ok": True}

    # Permanent failure exhausts all 5 attempts, returns None, and cleans temp files.
    sleeps.clear()
    fail_count = {"n": 0}

    def always_locked(src: str | os.PathLike[str], dst: str | os.PathLike[str]) -> None:
        fail_count["n"] += 1
        raise PermissionError("locked forever")

    monkeypatch.setattr(state_store.os, "replace", always_locked)
    assert state_store.save_state("retry_fail", {"ok": False}, base_dir=tmp_path) is None
    assert fail_count["n"] == 5
    assert len(sleeps) == 4
    assert not list(tmp_path.glob("*.tmp"))


# ---------------------------------------------------------------------------
# FlpTransactionManager durable pending transactions
# ---------------------------------------------------------------------------


def _make_flp(path: Path, *, tempo: float = 120.0) -> Path:
    flp_builder.build_flp(
        path,
        tempo=tempo,
        title="Base",
        channels=[{"name": "Kick", "kind": "sampler", "mixer_track": 1}],
        patterns=[{
            "index": 1,
            "name": "Drums",
            "notes": [{"channel": 0, "midi": 60, "start_bar": 0.0, "length_bars": 0.25}],
        }],
        dry_run=False,
    )
    return path


def test_flp_transaction_manager_persists_and_reloads_pending_tx(tmp_path: Path) -> None:
    state_root = tmp_path / "state"
    proj = _make_flp(tmp_path / "Song.flp", tempo=120.0)

    # Default standalone manager stays isolated in memory.
    isolated = flp_transaction.FlpTransactionManager(state_dir=state_root)
    isolated.begin(proj, label="mem only")
    assert not (state_root / "transactions.json").exists()

    # Persistent manager saves on begin/queue and survives restart.
    mgr1 = flp_transaction.default_manager(state_dir=state_root)
    began = mgr1.begin(proj, label="Tempo bump")
    tx_id = began["tx_id"]
    mgr1.queue(tx_id, "set_tempo", tempo=135.0)
    mgr1.queue(tx_id, "set_metadata", title="Rehydrated")
    assert (state_root / "transactions.json").is_file()

    # Simulate process restart: new manager reloads the pending tx and can preview + commit it!
    mgr2 = flp_transaction.FlpTransactionManager(state_dir=state_root, persist_pending=True)
    pending = mgr2.pending()
    assert len(pending) == 1
    assert pending[0]["tx_id"] == tx_id
    assert pending[0]["label"] == "Tempo bump"
    assert pending[0]["ops"] == ["set_tempo", "set_metadata"]

    pv = mgr2.preview(tx_id)
    assert pv["ok"] and pv["diff"]["metadata"]["tempo"]["after"] == 135.0

    committed = mgr2.commit(tx_id)
    assert committed["ok"] and committed["version_id"] == "v0002"

    # After commit, a third manager sees zero pending transactions.
    mgr3 = flp_transaction.FlpTransactionManager(state_dir=state_root, persist_pending=True)
    assert mgr3.pending() == []

    # Abort also clears persisted state.
    tx2 = mgr3.begin(proj, label="To abort")["tx_id"]
    mgr3.abort(tx2)
    mgr4 = flp_transaction.FlpTransactionManager(state_dir=state_root, persist_pending=True)
    assert mgr4.pending() == []


def test_flp_transaction_manager_skips_expired_and_changed_on_reload(tmp_path: Path) -> None:
    state_root = tmp_path / "state"
    proj_fresh = _make_flp(tmp_path / "Fresh.flp", tempo=120.0)
    proj_changed = _make_flp(tmp_path / "Changed.flp", tempo=120.0)
    proj_expired = _make_flp(tmp_path / "Expired.flp", tempo=120.0)

    mgr = flp_transaction.FlpTransactionManager(state_dir=state_root, persist_pending=True)
    tx_fresh = mgr.begin(proj_fresh, label="fresh")["tx_id"]
    tx_changed = mgr.begin(proj_changed, label="changed")["tx_id"]
    tx_expired = mgr.begin(proj_expired, label="expired")["tx_id"]
    mgr.queue(tx_fresh, "set_tempo", tempo=128.0)

    # Modify `proj_changed` on disk while server is down.
    _make_flp(tmp_path / "tmp_changed.flp", tempo=98.0)
    os.replace(tmp_path / "tmp_changed.flp", proj_changed)

    # Backdate `tx_expired` beyond the 24h TTL.
    tx_file = state_root / "transactions.json"
    doc = json.loads(tx_file.read_text(encoding="utf-8"))
    for row in doc["data"]["transactions"]:
        if row["tx_id"] == tx_expired:
            row["created_at"] = time.time() - (flp_transaction.PENDING_TX_TTL_SEC + 60)
    tx_file.write_text(json.dumps(doc), encoding="utf-8")

    reloaded = flp_transaction.FlpTransactionManager(state_dir=state_root, persist_pending=True)
    ids = [t["tx_id"] for t in reloaded.pending()]
    assert ids == [tx_fresh]
    assert tx_changed not in ids and tx_expired not in ids


# ---------------------------------------------------------------------------
# TakesStore durable persistence
# ---------------------------------------------------------------------------


def test_takes_store_persists_across_restarts_and_reset_cleans(tmp_path: Path) -> None:
    state_root = tmp_path / "state"

    # Default TakesStore stays in memory.
    mem_store = variations.TakesStore(state_dir=state_root)
    mem_store.register_batch(kind="compose", label="mem", takes=[{"label": "v1"}, {"label": "v2"}])
    assert not (state_root / "takes.json").exists()

    # Persisted TakesStore saves batches and resolution states.
    s1 = variations.TakesStore(persist=True, state_dir=state_root)
    batch = s1.register_batch(
        kind="compose",
        label="bass x2",
        takes=[
            {"label": "bass_v1", "pattern_index": 3, "owned_pattern": True},
            {"label": "bass_v2", "pattern_index": 4, "owned_pattern": True},
        ],
    )
    t1, t2 = (t["take_id"] for t in batch["takes"])
    s1.keep_take(t1, log_memory=False)
    assert (state_root / "takes.json").is_file()

    # Reload into a fresh store instance.
    s2 = variations.TakesStore(persist=True, state_dir=state_root)
    reloaded = s2.get_batch(batch["batch_id"])
    statuses = {t["take_id"]: t["status"] for t in reloaded["takes"]}
    assert statuses == {t1: "kept", t2: "discarded"}

    # configure_takes_store + reset_takes_store(clear_persisted=True).
    try:
        configured = variations.configure_takes_store(persist=True, state_dir=state_root)
        assert configured.get_batch(batch["batch_id"])["label"] == "bass x2"
        variations.reset_takes_store(clear_persisted=True)
        assert not (state_root / "takes.json").exists()
    finally:
        variations.reset_takes_store()


# ---------------------------------------------------------------------------
# BackgroundJobManager durable persistence & restart interruption
# ---------------------------------------------------------------------------


def test_job_manager_persists_summaries_and_marks_active_jobs_interrupted(tmp_path: Path) -> None:
    state_root = tmp_path / "state"

    # Default standalone manager stays in memory.
    mem_mgr = job_manager.BackgroundJobManager(max_workers=1, state_dir=state_root)
    try:
        j = mem_mgr.submit("test", lambda _ctx: {"ok": True})
        mem_mgr.result(j["job_id"], wait_sec=5)
        assert not (state_root / "jobs.json").exists()
    finally:
        mem_mgr.shutdown(wait=True)

    # Persistent manager saves completed & failed jobs and respects max_retained.
    mgr1 = job_manager.BackgroundJobManager(max_workers=2, max_retained=4, persist=True, state_dir=state_root)
    try:
        j_ok = mgr1.submit("render", lambda _ctx: {"wav": "a.wav"}, label="Render A")["job_id"]
        assert mgr1.result(j_ok, wait_sec=5)["status"] == "completed"

        def fail_work(_ctx: job_manager.JobContext) -> None:
            raise RuntimeError("boom")

        j_fail = mgr1.submit("stems", fail_work, label="Stems B")["job_id"]
        assert mgr1.result(j_fail, wait_sec=5)["status"] == "failed"
    finally:
        mgr1.shutdown(wait=True)

    # Inject a simulated crash state with one queued and one running job still active.
    jobs_file = state_root / "jobs.json"
    doc = json.loads(jobs_file.read_text(encoding="utf-8"))
    doc["data"]["jobs"].extend([
        {
            "job_id": "crashrun0001",
            "kind": "render",
            "label": "In-flight render",
            "status": "running",
            "progress": 0.45,
            "message": "rendering bar 16",
            "created_at": time.time() - 30,
            "elapsed_sec": 30.0,
            "run_sec": 29.5,
            "cancel_requested": False,
        },
        {
            "job_id": "crashque0002",
            "kind": "stems",
            "label": "Queued stems",
            "status": "queued",
            "progress": 0.0,
            "message": "",
            "created_at": time.time() - 10,
            "elapsed_sec": 10.0,
            "run_sec": 0.0,
            "cancel_requested": False,
        },
    ])
    jobs_file.write_text(json.dumps(doc), encoding="utf-8")

    # Restart: reloaded manager marks queued & running jobs as interrupted!
    mgr2 = job_manager.BackgroundJobManager(max_workers=2, max_retained=4, persist=True, state_dir=state_root)
    try:
        assert mgr2.active_count() == 0
        assert mgr2.list_jobs(include_finished=False) == []

        snap_ok = mgr2.status(j_ok)
        assert snap_ok["status"] == "completed" and snap_ok["done"] is True
        snap_fail = mgr2.status(j_fail)
        assert snap_fail["status"] == "failed" and "boom" in snap_fail["error"]

        for crashed_id in ("crashrun0001", "crashque0002"):
            snap = mgr2.status(crashed_id)
            assert snap["status"] == job_manager.INTERRUPTED
            assert snap["error"] == job_manager.INTERRUPTED_ERROR
            assert snap["done"] is True
            # Already finished -> cancel reports already interrupted.
            cancel_res = mgr2.cancel(crashed_id)
            assert cancel_res["ok"] is False and "already interrupted" in cancel_res["reason"]

        # Persisted file was updated with interrupted status.
        persisted = state_store.load_state("jobs", base_dir=state_root)
        assert persisted is not None
        by_id = {row["job_id"]: row for row in persisted["jobs"]}
        assert by_id["crashrun0001"]["status"] == "interrupted"
        assert by_id["crashque0002"]["status"] == "interrupted"
    finally:
        mgr2.shutdown(wait=True)

    # configure_job_manager + reset_job_manager(clear_persisted=True).
    try:
        cfg = job_manager.configure_job_manager(max_workers=1, persist=True, state_dir=state_root)
        assert cfg.status(j_ok)["status"] == "completed"
        job_manager.reset_job_manager(wait=True, clear_persisted=True)
        assert not (state_root / "jobs.json").exists()
    finally:
        job_manager.reset_job_manager(wait=True)


def test_job_manager_persists_live_running_job_state(tmp_path: Path) -> None:
    state_root = tmp_path / "state"
    started = threading.Event()
    release = threading.Event()
    mgr = job_manager.BackgroundJobManager(max_workers=1, persist=True, state_dir=state_root)
    try:
        def work(_ctx: job_manager.JobContext) -> str:
            started.set()
            release.wait(5)
            return "done"

        jid = mgr.submit("analysis", work, label="Live job")["job_id"]
        assert started.wait(5)
        # While running, jobs.json records status="running" so an abrupt kill recovers it.
        persisted = state_store.load_state("jobs", base_dir=state_root)
        assert persisted is not None
        assert any(r["job_id"] == jid and r["status"] == "running" for r in persisted["jobs"])
        release.set()
        assert mgr.result(jid, wait_sec=5)["status"] == "completed"
    finally:
        release.set()
        mgr.shutdown(wait=True)


# ---------------------------------------------------------------------------
# ActionJournal durable state path & TTL rotation
# ---------------------------------------------------------------------------


def test_action_journal_state_path_ttl_and_corrupt_quarantine(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path,
) -> None:
    state_root = tmp_path / "state"
    monkeypatch.setenv(state_store.STATE_DIR_ENV, str(state_root))
    jpath = action_journal.default_state_journal_path()
    assert jpath == state_root / "action_journal.json"

    # Seed journal with one expired entry (Z suffix) and one fresh entry.
    old_ts = (datetime.now(timezone.utc) - timedelta(hours=3)).isoformat().replace("+00:00", "Z")
    fresh_ts = datetime.now(timezone.utc).isoformat()
    state_root.mkdir(parents=True)
    jpath.write_text(
        json.dumps({
            "version": 1,
            "next_id": 5,
            "entries": [
                {"id": 1, "timestamp": old_ts, "tool": "pattern_rename", "args": {}, "ok": True, "strategy": "fl_undo"},
                {"id": 2, "timestamp": fresh_ts, "tool": "pattern_move", "args": {"direction": 1}, "ok": True,
                 "strategy": "inverse", "inverse": ["patterns.move", {"direction": -1}]},
            ],
        }),
        encoding="utf-8",
    )

    j = action_journal.ActionJournal(persist_path=jpath, max_age_sec=3600)
    entries = j.history()["entries"]
    assert [e["id"] for e in entries] == [2]
    # next_id stays monotonic even though entry 1 expired.
    new_entry = j.record("pattern_rename", {"index": 1}, result={"ok": True})
    assert new_entry is not None and new_entry.id == 5

    # Saved file no longer carries the expired entry.
    saved = json.loads(jpath.read_text(encoding="utf-8"))
    assert [row["id"] for row in saved["entries"]] == [2, 5]

    # Corrupt journal file is quarantined using `.corrupt-<ns>`.
    jpath.write_text("{corrupt", encoding="utf-8")
    j_corrupt = action_journal.ActionJournal(persist_path=jpath)
    assert j_corrupt.quarantined_path is not None
    assert ".corrupt-" in j_corrupt.quarantined_path.name
    assert j_corrupt.history()["total_recorded"] == 0


# ---------------------------------------------------------------------------
# R1-M8: load_state_status & transient read OSError protection across managers
# ---------------------------------------------------------------------------


def test_load_state_status_distinguishes_ok_missing_corrupt_and_io_error(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path,
) -> None:
    # missing (absent)
    assert state_store.load_state_status("absent", state_dir=tmp_path, default={"d": 1}) == ("missing", {"d": 1})

    # ok (supports both base_dir and state_dir)
    path = state_store.save_state("status_ns", {"k": "v"}, base_dir=tmp_path)
    assert path is not None
    assert state_store.load_state_status("status_ns", base_dir=tmp_path) == ("ok", {"k": "v"})
    assert state_store.load_state_status("status_ns", state_dir=tmp_path) == ("ok", {"k": "v"})

    # io_error: transient PermissionError MUST NOT quarantine or erase the file
    real_read_bytes = Path.read_bytes

    def fail_read(self: Path) -> bytes:
        if self == path:
            raise PermissionError("AV lock")
        return real_read_bytes(self)

    monkeypatch.setattr(Path, "read_bytes", fail_read)
    assert state_store.load_state_status("status_ns", state_dir=tmp_path, default="fallback") == (
        "io_error", "fallback",
    )
    assert path.is_file()
    assert not list(tmp_path.glob("*.corrupt-*"))
    assert state_store.load_state_record("status_ns", base_dir=tmp_path) is None
    monkeypatch.undo()

    # corrupt: invalid JSON is quarantined and returns "corrupt"
    path.write_text("{broken json", encoding="utf-8")
    assert state_store.load_state_status("status_ns", state_dir=tmp_path, default=None) == ("corrupt", None)
    assert not path.exists()
    assert len(list(tmp_path.glob("status_ns.json.corrupt-*"))) == 1


def test_takes_store_refuses_overwrite_on_load_io_error_and_merges_on_recovery(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path,
) -> None:
    state_root = tmp_path / "state"
    s1 = variations.TakesStore(persist=True, state_dir=state_root)
    b1 = s1.register_batch(kind="compose", label="prior batch", takes=[{"label": "v1"}, {"label": "v2"}])
    takes_file = state_root / "takes.json"
    original_bytes = takes_file.read_bytes()

    locked = {"on": True}
    real_read_bytes = Path.read_bytes

    def flaky_read(self: Path) -> bytes:
        if self == takes_file and locked["on"]:
            raise PermissionError("locked by scanner")
        return real_read_bytes(self)

    monkeypatch.setattr(Path, "read_bytes", flaky_read)
    s2 = variations.TakesStore(persist=True, state_dir=state_root)
    assert s2._load_failed is True

    # Writing while still locked MUST NOT wipe prior persisted batches.
    b2 = s2.register_batch(kind="compose", label="new batch", takes=[{"label": "n1"}, {"label": "n2"}])
    assert real_read_bytes(takes_file) == original_bytes
    assert s2._load_failed is True

    # Once readable, next write recovers, merges prior + current, and persists both!
    locked["on"] = False
    b3 = s2.register_batch(kind="compose", label="third batch", takes=[{"label": "t1"}, {"label": "t2"}])
    assert s2._load_failed is False

    s3 = variations.TakesStore(persist=True, state_dir=state_root)
    assert s3.get_batch(b1["batch_id"])["label"] == "prior batch"
    assert s3.get_batch(b2["batch_id"])["label"] == "new batch"
    assert s3.get_batch(b3["batch_id"])["label"] == "third batch"


def test_job_manager_refuses_overwrite_on_load_io_error_and_merges_on_recovery(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path,
) -> None:
    state_root = tmp_path / "state"
    m1 = job_manager.BackgroundJobManager(max_workers=1, persist=True, state_dir=state_root)
    try:
        j1 = m1.submit("render", lambda _ctx: "r1", label="Prior Job")["job_id"]
        assert m1.result(j1, wait_sec=5)["status"] == "completed"
    finally:
        m1.shutdown(wait=True)

    jobs_file = state_root / "jobs.json"
    original_bytes = jobs_file.read_bytes()

    locked = {"on": True}
    real_read_bytes = Path.read_bytes

    def flaky_read(self: Path) -> bytes:
        if self == jobs_file and locked["on"]:
            raise PermissionError("locked by scanner")
        return real_read_bytes(self)

    monkeypatch.setattr(Path, "read_bytes", flaky_read)
    m2 = job_manager.BackgroundJobManager(max_workers=1, persist=True, state_dir=state_root)
    try:
        assert m2._load_failed is True
        j2 = m2.submit("analysis", lambda _ctx: "r2", label="While Locked")["job_id"]
        assert m2.result(j2, wait_sec=5)["status"] == "completed"
        assert real_read_bytes(jobs_file) == original_bytes
        assert m2._load_failed is True

        locked["on"] = False
        j3 = m2.submit("stems", lambda _ctx: "r3", label="After Unlock")["job_id"]
        assert m2.result(j3, wait_sec=5)["status"] == "completed"
        assert m2._load_failed is False
    finally:
        m2.shutdown(wait=True)

    m3 = job_manager.BackgroundJobManager(max_workers=1, persist=True, state_dir=state_root)
    try:
        # Ordering: newest first -> j3, j2, j1.
        labels = [row["label"] for row in m3.list_jobs()]
        assert labels == ["After Unlock", "While Locked", "Prior Job"]
    finally:
        m3.shutdown(wait=True)


def test_flp_transaction_manager_refuses_overwrite_on_load_io_error_and_merges(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path,
) -> None:
    state_root = tmp_path / "state"
    proj1 = _make_flp(tmp_path / "One.flp", tempo=120.0)
    proj2 = _make_flp(tmp_path / "Two.flp", tempo=125.0)

    mgr1 = flp_transaction.FlpTransactionManager(state_dir=state_root, persist_pending=True)
    tx1 = mgr1.begin(proj1, label="Prior TX")["tx_id"]
    mgr1.queue(tx1, "set_tempo", tempo=130.0)
    tx_file = state_root / "transactions.json"
    original_bytes = tx_file.read_bytes()

    locked = {"on": True}
    real_read_bytes = Path.read_bytes

    def flaky_read(self: Path) -> bytes:
        if self == tx_file and locked["on"]:
            raise PermissionError("locked")
        return real_read_bytes(self)

    monkeypatch.setattr(Path, "read_bytes", flaky_read)
    mgr2 = flp_transaction.FlpTransactionManager(state_dir=state_root, persist_pending=True)
    assert mgr2._load_failed is True

    tx2 = mgr2.begin(proj2, label="New TX")["tx_id"]
    assert real_read_bytes(tx_file) == original_bytes
    assert mgr2._load_failed is True

    locked["on"] = False
    mgr2.queue(tx2, "set_tempo", tempo=140.0)
    assert mgr2._load_failed is False

    mgr3 = flp_transaction.FlpTransactionManager(state_dir=state_root, persist_pending=True)
    assert {t["tx_id"] for t in mgr3.pending()} == {tx1, tx2}


# ---------------------------------------------------------------------------
# R1-M10: configure_job_manager / reset_job_manager worker persistence race
# ---------------------------------------------------------------------------


def test_reset_and_configure_job_manager_prevent_stale_worker_persistence_race(tmp_path: Path) -> None:
    state_root = tmp_path / "state"

    # 1. reset_job_manager(wait=False, clear_persisted=True): finishing worker must NOT recreate jobs.json.
    started = threading.Event()
    release = threading.Event()
    done = threading.Event()
    try:
        mgr = job_manager.configure_job_manager(max_workers=1, persist=True, state_dir=state_root)

        def slow_work(_ctx: job_manager.JobContext) -> str:
            started.set()
            release.wait(5)
            done.set()
            return "late"

        mgr.submit("render", slow_work, label="Old Slow Job")
        assert started.wait(5)
        assert (state_root / "jobs.json").is_file()

        job_manager.reset_job_manager(wait=False, clear_persisted=True)
        assert not (state_root / "jobs.json").exists()

        release.set()
        assert done.wait(5)
        # Allow worker thread to finish `_finish()` cleanly.
        mgr._executor.shutdown(wait=True)
        assert not (state_root / "jobs.json").exists()
    finally:
        release.set()
        job_manager.reset_job_manager(wait=True)

    # 2. configure_job_manager(): finishing worker from prev must NOT clobber new manager's jobs.json.
    started2 = threading.Event()
    release2 = threading.Event()
    try:
        prev = job_manager.configure_job_manager(max_workers=1, persist=True, state_dir=state_root)

        def old_work(_ctx: job_manager.JobContext) -> str:
            started2.set()
            release2.wait(5)
            return "stale"

        old_id = prev.submit("render", old_work, label="Stale Worker")["job_id"]
        assert started2.wait(5)

        replacement = job_manager.configure_job_manager(max_workers=1, persist=True, state_dir=state_root)
        new_id = replacement.submit("analysis", lambda _ctx: "fresh", label="Fresh Worker")["job_id"]
        assert replacement.result(new_id, wait_sec=5)["status"] == "completed"

        # Now let the old manager's worker finish; jobs.json must keep Fresh Worker and never revert.
        release2.set()
        prev._executor.shutdown(wait=True)

        persisted = state_store.load_state("jobs", base_dir=state_root)
        assert persisted is not None
        ids = {r["job_id"]: r["status"] for r in persisted["jobs"]}
        assert ids[new_id] == "completed"
        # Old job was marked interrupted when replacement loaded, NOT overwritten as "cancelled"/"completed".
        assert ids.get(old_id) == job_manager.INTERRUPTED
    finally:
        release2.set()
        job_manager.reset_job_manager(wait=True)


# ---------------------------------------------------------------------------
# R2-M9: fl_setup(action="self_test") is a read-only noop in ActionJournal
# ---------------------------------------------------------------------------


def test_action_journal_fl_setup_self_test_is_noop_and_does_not_block_rollback(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls: list[tuple[str, dict]] = []

    class _Client:
        def call(self, action: str, **params: object) -> dict:
            calls.append((action, params))
            return {"ok": True}

    monkeypatch.setattr(action_journal, "get_client", lambda: _Client())

    j = action_journal.ActionJournal()
    e_move = j.record("pattern_move", {"direction": 1}, result={"ok": True})
    e_check = j.record("fl_setup", {"action": "check"}, result={"ok": True})
    e_self = j.record("fl_setup", {"action": "self_test"}, result={"ok": True})
    e_fix = j.record("fl_setup", {"action": "fix"}, result={"ok": True})

    assert e_move is not None and e_move.strategy == "inverse"
    assert e_check is not None and e_check.strategy == "noop"
    assert e_self is not None and e_self.strategy == "noop"
    assert e_fix is not None and e_fix.strategy == "manual"

    # When only check/self_test follow a rollbackable edit, rollback succeeds cleanly!
    j2 = action_journal.ActionJournal()
    j2.record("pattern_move", {"direction": 1}, result={"ok": True})
    j2.record("fl_setup", {"action": "self_test"}, result={"ok": True})
    res = j2.rollback(steps=1, dry_run=False)
    assert res["ok"] is True
    assert calls == [("patterns.move", {"direction": -1})]


# ---------------------------------------------------------------------------
# Cross-process locking (`state_lock`), atomic RMW (`update_state`) & generation
# ---------------------------------------------------------------------------


def test_strip_win_verbatim_prefix_and_canonical_lock_key_stability(tmp_path: Path) -> None:
    """Win32 ``\\\\?\\`` prefixes from concurrent os.replace must map to the identical lock key."""
    assert state_store._strip_win_verbatim_prefix(r"\\?\C:\Users\Demo\state\journal.json") == r"C:\Users\Demo\state\journal.json"
    assert state_store._strip_win_verbatim_prefix(r"\\?\UNC\server\share\journal.json") == r"\\server\share\journal.json"
    assert state_store._strip_win_verbatim_prefix("/tmp/journal.json") == "/tmp/journal.json"

    jpath = tmp_path / "state" / "action_journal.json"
    key_before = state_store._canonical_lock_path_str(jpath)
    jpath.parent.mkdir(parents=True, exist_ok=True)
    jpath.write_text("{}", encoding="utf-8")
    key_after = state_store._canonical_lock_path_str(jpath)
    assert key_before == key_after
    assert not key_after.startswith("\\\\?\\")


def test_state_lock_reentrant_thread_exclusion_and_timeout(tmp_path: Path) -> None:
    lock_file = tmp_path / ".lock_demo.lock"

    # Reentrant locking on the same thread must never self-deadlock (even on Windows msvcrt).
    with state_store.state_lock("lock_demo", base_dir=tmp_path):
        assert lock_file.is_file()
        with state_store.state_lock("lock_demo", base_dir=tmp_path):
            saved = state_store.save_state("lock_demo", {"nested": True}, base_dir=tmp_path)
            assert saved == tmp_path / "lock_demo.json"
            updated = state_store.update_state(
                "lock_demo",
                lambda cur: {**(cur or {}), "nested_update": True},
                base_dir=tmp_path,
            )
            assert updated == {"nested": True, "nested_update": True}

    # Lock file is intentionally never deleted on release.
    assert lock_file.is_file()

    # Another thread attempting to lock while held times out cleanly.
    entered = threading.Event()
    release = threading.Event()
    holder_err: list[BaseException] = []

    def holder() -> None:
        try:
            with state_store.state_lock("lock_demo", base_dir=tmp_path, timeout=2.0):
                entered.set()
                release.wait(5.0)
        except BaseException as exc:  # noqa: BLE001
            holder_err.append(exc)

    t = threading.Thread(target=holder, daemon=True)
    t.start()
    try:
        assert entered.wait(5.0)
        with pytest.raises(TimeoutError):
            with state_store.state_lock("lock_demo", base_dir=tmp_path, timeout=0.05):
                pass
    finally:
        release.set()
        t.join(timeout=5.0)
    assert not holder_err

    # Validation errors on bad namespace or timeout.
    with pytest.raises(ValueError, match="Invalid state namespace"):
        with state_store.state_lock("../escape", base_dir=tmp_path):
            pass
    with pytest.raises(ValueError, match="timeout"):
        with state_store.state_lock("lock_demo", base_dir=tmp_path, timeout=-1.0):
            pass


def test_update_state_generation_monotonic_and_legacy_v1_compat(tmp_path: Path) -> None:
    # Legacy v1 file without a `generation` field defaults to generation=0 on read.
    legacy_path = tmp_path / "legacy_ns.json"
    legacy_path.write_text(
        json.dumps({"schema_version": 1, "saved_at": time.time(), "data": {"count": 10}}),
        encoding="utf-8",
    )
    rec0 = state_store.load_state_record("legacy_ns", base_dir=tmp_path)
    assert rec0 is not None
    assert rec0["generation"] == 0
    assert rec0["data"] == {"count": 10}

    # First update_state increments 0 -> 1.
    out1 = state_store.update_state(
        "legacy_ns",
        lambda cur: {"count": (cur or {}).get("count", 0) + 1},
        base_dir=tmp_path,
    )
    assert out1 == {"count": 11}
    rec1 = state_store.load_state_record("legacy_ns", base_dir=tmp_path)
    assert rec1 is not None and rec1["generation"] == 1 and rec1["data"] == {"count": 11}

    # Second update_state increments 1 -> 2.
    out2 = state_store.update_state(
        "legacy_ns",
        lambda cur: {"count": (cur or {}).get("count", 0) + 5},
        base_dir=tmp_path,
    )
    assert out2 == {"count": 16}
    rec2 = state_store.load_state_record("legacy_ns", base_dir=tmp_path)
    assert rec2 is not None and rec2["generation"] == 2 and rec2["data"] == {"count": 16}

    # Returning None from updater leaves file & generation untouched.
    assert state_store.update_state("legacy_ns", lambda _cur: None, base_dir=tmp_path) is None
    rec_same = state_store.load_state_record("legacy_ns", base_dir=tmp_path)
    assert rec_same is not None and rec_same["generation"] == 2 and rec_same["data"] == {"count": 16}

    # save_state increments existing generation by default, or honors explicit generation=.
    state_store.save_state("legacy_ns", {"count": 99}, base_dir=tmp_path)
    rec3 = state_store.load_state_record("legacy_ns", base_dir=tmp_path)
    assert rec3 is not None and rec3["generation"] == 3 and rec3["data"] == {"count": 99}

    state_store.save_state("legacy_ns", {"count": 100}, base_dir=tmp_path, generation=42)
    rec4 = state_store.load_state_record("legacy_ns", base_dir=tmp_path)
    assert rec4 is not None and rec4["generation"] == 42 and rec4["data"] == {"count": 100}

    # Non-dict return from updater raises ValueError without clobbering disk.
    with pytest.raises(ValueError, match="dict or None"):
        state_store.update_state("legacy_ns", lambda _cur: ["not", "a", "dict"], base_dir=tmp_path)  # type: ignore[arg-type, return-value]
    assert state_store.load_state("legacy_ns", base_dir=tmp_path) == {"count": 100}


def test_update_state_preserves_disk_on_io_error(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path,
) -> None:
    path = state_store.save_state("io_guard", {"important": "data"}, base_dir=tmp_path)
    assert path is not None
    original_bytes = path.read_bytes()

    real_read_bytes = Path.read_bytes
    updater_called = {"n": 0}

    def fail_read(self: Path) -> bytes:
        if self == path:
            raise PermissionError("AV scanner lock")
        return real_read_bytes(self)

    def updater(cur: dict | None) -> dict:
        updater_called["n"] += 1
        return {"overwritten": True}

    monkeypatch.setattr(Path, "read_bytes", fail_read)
    assert state_store.update_state("io_guard", updater, base_dir=tmp_path) is None
    assert updater_called["n"] == 0
    assert real_read_bytes(path) == original_bytes
    assert not list(tmp_path.glob("*.corrupt-*"))


def test_persistence_disabled_creates_no_lock_files_and_clear_creates_no_orphan_dirs(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path,
) -> None:
    # clear_state on a missing namespace/dir creates neither dir nor lock file.
    missing_dir = tmp_path / "never_created"
    assert state_store.clear_state("missing_ns", base_dir=missing_dir) is False
    assert not missing_dir.exists()

    # FLMCP_PERSIST_STATE=0 makes state_lock and update_state pure no-ops with zero disk writes.
    monkeypatch.setenv(state_store.PERSIST_STATE_ENV, "0")
    disabled_dir = tmp_path / "disabled_state"
    with state_store.state_lock("no_lock", base_dir=disabled_dir):
        pass
    updater_called = {"n": 0}
    res = state_store.update_state(
        "no_lock",
        lambda cur: (updater_called.__setitem__("n", updater_called["n"] + 1), {"x": 1})[1],
        base_dir=disabled_dir,
    )
    assert res is None
    assert updater_called["n"] == 0
    assert not disabled_dir.exists()


def test_durable_managers_merge_concurrent_instances_and_honor_tombstones(tmp_path: Path) -> None:
    from fl_studio_mcp import project_sync

    state_root = tmp_path / "shared_state"

    # 1. ProjectSyncTracker: two instances merge distinct projects & respect delete tombstones + clear(None).
    flp_a = _make_flp(tmp_path / "SyncA.flp", tempo=120.0)
    flp_b = _make_flp(tmp_path / "SyncB.flp", tempo=128.0)
    t1 = project_sync.ProjectSyncTracker(persist=True, state_dir=state_root)
    t2 = project_sync.ProjectSyncTracker(persist=True, state_dir=state_root)
    t1.record_live_baseline(flp_a, version_id="v0001")
    t2.record_live_baseline(flp_b, version_id="v0001")

    t_check = project_sync.ProjectSyncTracker(persist=True, state_dir=state_root)
    assert {r["project_name"] for r in t_check.list_tracked()} == {"SyncA.flp", "SyncB.flp"}

    # Single-key clear removes SyncA without dropping peer's SyncB.
    assert t1.clear(flp_a) == 1
    t_after_del = project_sync.ProjectSyncTracker(persist=True, state_dir=state_root)
    assert [r["project_name"] for r in t_after_del.list_tracked()] == ["SyncB.flp"]

    # Full clear(None) wipes everything on disk.
    t1.clear(None)
    assert project_sync.ProjectSyncTracker(persist=True, state_dir=state_root).list_tracked() == []

    # 2. FlpTransactionManager: two instances merge pending txs & honor commit/abort tombstones.
    m1 = flp_transaction.FlpTransactionManager(state_dir=state_root, persist_pending=True)
    m2 = flp_transaction.FlpTransactionManager(state_dir=state_root, persist_pending=True)
    tx_a = m1.begin(flp_a, label="From M1")["tx_id"]
    tx_b = m2.begin(flp_b, label="From M2")["tx_id"]
    m1.queue(tx_a, "set_tempo", tempo=132.0)

    m_check = flp_transaction.FlpTransactionManager(state_dir=state_root, persist_pending=True)
    assert {t["tx_id"] for t in m_check.pending()} == {tx_a, tx_b}

    m1.abort(tx_a)
    m_after_abort = flp_transaction.FlpTransactionManager(state_dir=state_root, persist_pending=True)
    assert [t["tx_id"] for t in m_after_abort.pending()] == [tx_b]

    # 3. TakesStore: two instances merge batches, preserve peer resolutions, and honor clear().
    s1 = variations.TakesStore(persist=True, state_dir=state_root)
    s2 = variations.TakesStore(persist=True, state_dir=state_root)
    b1 = s1.register_batch(kind="compose", label="B1", takes=[{"label": "a1"}, {"label": "a2"}])
    b2 = s2.register_batch(kind="compose", label="B2", takes=[{"label": "b1"}, {"label": "b2"}])

    # Peer loads B1 and keeps a1; original s1 later registers B3 without clobbering B1's resolution.
    s_peer = variations.TakesStore(persist=True, state_dir=state_root)
    s_peer.keep_take(b1["takes"][0]["take_id"], log_memory=False)
    b3 = s1.register_batch(kind="compose", label="B3", takes=[{"label": "c1"}, {"label": "c2"}])

    s_final = variations.TakesStore(persist=True, state_dir=state_root)
    assert {s_final.get_batch(bid)["label"] for bid in (b1["batch_id"], b2["batch_id"], b3["batch_id"])} == {
        "B1", "B2", "B3",
    }
    b1_statuses = {t["label"]: t["status"] for t in s_final.get_batch(b1["batch_id"])["takes"]}
    assert b1_statuses == {"a1": "kept", "a2": "discarded"}

    s_final.clear()
    assert variations.TakesStore(persist=True, state_dir=state_root).list_takes(include_resolved=True) == []

    # 4. BackgroundJobManager: two instances merge jobs and honor clear().
    jm1 = job_manager.BackgroundJobManager(max_workers=1, persist=True, state_dir=state_root)
    jm2 = job_manager.BackgroundJobManager(max_workers=1, persist=True, state_dir=state_root)
    try:
        j1 = jm1.submit("render", lambda _ctx: "r1", label="JM1 Job")["job_id"]
        j2 = jm2.submit("stems", lambda _ctx: "r2", label="JM2 Job")["job_id"]
        assert jm1.result(j1, wait_sec=5)["status"] == "completed"
        assert jm2.result(j2, wait_sec=5)["status"] == "completed"

        jm_check = job_manager.BackgroundJobManager(max_workers=1, persist=True, state_dir=state_root)
        try:
            assert {row["job_id"] for row in jm_check.list_jobs()} == {j1, j2}
            assert jm_check.clear() == 2
        finally:
            jm_check.shutdown(wait=True)

        jm_empty = job_manager.BackgroundJobManager(max_workers=1, persist=True, state_dir=state_root)
        try:
            assert jm_empty.list_jobs() == []
        finally:
            jm_empty.shutdown(wait=True)
    finally:
        jm1.shutdown(wait=True)
        jm2.shutdown(wait=True)


# ---------------------------------------------------------------------------
# WF-1: always_lock, update_state OSError degradation, WeakValueDictionary, tx overflow
# ---------------------------------------------------------------------------


def test_state_lock_always_lock_overrides_disabled_persistence(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path,
) -> None:
    monkeypatch.setenv(state_store.PERSIST_STATE_ENV, "0")
    lock_file = tmp_path / ".explicit_lock.lock"

    # Default always_lock=False yields without creating the lock file.
    with state_store.state_lock("explicit_lock", base_dir=tmp_path):
        assert not lock_file.exists()

    # always_lock=True creates the lock file and excludes concurrent threads even when PERSIST_STATE=0.
    entered = threading.Event()
    release = threading.Event()
    errors: list[BaseException] = []

    def holder() -> None:
        try:
            with state_store.state_lock("explicit_lock", base_dir=tmp_path, timeout=2.0, always_lock=True):
                entered.set()
                release.wait(5.0)
        except BaseException as exc:  # noqa: BLE001
            errors.append(exc)

    t = threading.Thread(target=holder, daemon=True)
    t.start()
    try:
        assert entered.wait(5.0)
        assert lock_file.is_file()
        with pytest.raises(TimeoutError):
            with state_store.state_lock("explicit_lock", base_dir=tmp_path, timeout=0.05, always_lock=True):
                pass
    finally:
        release.set()
        t.join(timeout=5.0)
    assert not errors


def test_update_state_degrades_gracefully_on_lock_timeout_and_oserror(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path,
) -> None:
    path = state_store.save_state("graceful_ns", {"v": 1}, base_dir=tmp_path)
    assert path is not None
    original = path.read_bytes()

    # 1. Lock timeout returns None instead of crashing caller.
    entered = threading.Event()
    release = threading.Event()

    def holder() -> None:
        with state_store.state_lock("graceful_ns", base_dir=tmp_path, timeout=2.0):
            entered.set()
            release.wait(5.0)

    t = threading.Thread(target=holder, daemon=True)
    t.start()
    try:
        assert entered.wait(5.0)
        assert state_store.update_state(
            "graceful_ns", lambda cur: {"v": 2}, base_dir=tmp_path, timeout=0.05,
        ) is None
    finally:
        release.set()
        t.join(timeout=5.0)
    assert path.read_bytes() == original

    # 2. PermissionError / EROFS from state_lock also returns None without raising.
    for exc in (PermissionError("read-only dir"), OSError(errno.EROFS, "read-only filesystem")):
        def _fail_lock(*_a: object, _exc: BaseException = exc, **_k: object) -> object:
            raise _exc

        monkeypatch.setattr(state_store, "state_lock", _fail_lock)
        assert state_store.update_state("graceful_ns", lambda cur: {"v": 3}, base_dir=tmp_path) is None
    assert path.read_bytes() == original


def test_inproc_locks_weakref_reclaims_temporary_dirs(tmp_path: Path) -> None:
    keys: list[str] = []
    for i in range(16):
        sub = tmp_path / f"ephemeral_{i}"
        lock_path = sub / ".tmp_ns.lock"
        key = state_store._lock_key(lock_path)
        keys.append(key)
        with state_store.state_lock("tmp_ns", base_dir=sub):
            assert key in state_store._INPROC_LOCKS
    gc.collect()
    for key in keys:
        assert key not in state_store._INPROC_LOCKS


def test_flp_transaction_overflow_rows_are_not_tombstoned_and_oserror_is_caught(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path,
) -> None:
    state_root = tmp_path / "tx_overflow_state"
    proj = _make_flp(tmp_path / "Overflow.flp", tempo=120.0)
    data_bytes = proj.read_bytes()
    sha = flp_transaction._sha256_bytes(data_bytes)
    mtime_ns = proj.stat().st_mtime_ns
    now = time.time()

    total = flp_transaction.MAX_PENDING_TRANSACTIONS + 3
    rows = [
        {
            "tx_id": f"tx_{i:02d}",
            "path": str(proj),
            "label": f"peer-{i}",
            "ops": [{"op": "set_tempo", "payload": {"tempo": 120.0 + i}}],
            "base_sha256": sha,
            "base_mtime_ns": mtime_ns,
            "beats_per_bar": 4.0,
            "created": "2026-01-01T00:00:00+00:00",
            "created_at": now,
            "base_version": None,
        }
        for i in range(total)
    ]
    # Also include one genuinely invalid/expired row to ensure cleanup preserves overflow rows.
    rows.append({
        "tx_id": "tx_expired",
        "path": str(proj),
        "label": "stale",
        "ops": [],
        "base_sha256": sha,
        "base_mtime_ns": mtime_ns,
        "beats_per_bar": 4.0,
        "created": "2020-01-01T00:00:00+00:00",
        "created_at": now - (flp_transaction.PENDING_TX_TTL_SEC + 3600),
        "base_version": None,
    })
    state_store.save_state("transactions", {"transactions": rows}, base_dir=state_root)

    mgr = flp_transaction.FlpTransactionManager(state_dir=state_root, persist_pending=True)
    assert len(mgr.pending()) == flp_transaction.MAX_PENDING_TRANSACTIONS

    # Expired row was cleaned up, while ALL 3 overflow peer rows remain intact on disk!
    doc_after_load = state_store.load_state("transactions", base_dir=state_root)
    assert doc_after_load is not None
    ids_after_load = {r["tx_id"] for r in doc_after_load["transactions"]}
    assert "tx_expired" not in ids_after_load
    assert ids_after_load == {f"tx_{i:02d}" for i in range(total)}

    # Queueing and aborting managed transactions still preserves overflow peer transactions!
    mgr.queue("tx_00", "set_metadata", title="Updated")
    mgr.abort("tx_01")
    doc_after_mut = state_store.load_state("transactions", base_dir=state_root)
    assert doc_after_mut is not None
    ids_after_mut = {r["tx_id"] for r in doc_after_mut["transactions"]}
    assert "tx_01" not in ids_after_mut
    for overflow_i in range(flp_transaction.MAX_PENDING_TRANSACTIONS, total):
        assert f"tx_{overflow_i:02d}" in ids_after_mut

    # OSError during persistence is caught cleanly without raising from queue/begin.
    monkeypatch.setattr(
        flp_transaction.state_store,
        "update_state",
        lambda *_a, **_k: (_ for _ in ()).throw(PermissionError("disk read-only")),
    )
    queued = mgr.queue("tx_00", "set_tempo", tempo=140.0)
    assert queued["ok"] is True
