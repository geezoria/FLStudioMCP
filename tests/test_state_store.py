"""Tests for `state_store.py` and durable state wiring across runtime managers."""

from __future__ import annotations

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
