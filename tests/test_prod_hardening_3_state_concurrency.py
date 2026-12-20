"""Wave PROD-3 hardening tests: durable state, transactions, sync, journal, jobs, takes, and patch mine.

Covers every PoC-verified OpenAI Astra concurrency, durability, recovery, and ownership finding:
L1-02, L1-03, L1-04, L1-05, L1-10, L1-11, L1-12, L1-13, L1-15, L1-16, L1-17, L1-18, L1-19,
L1-20, L1-21, L1-32, L1-33, L1-34, L1-35, L1-36, L1-37, L1-39.
"""

from __future__ import annotations

import hashlib
import json
import os
import sqlite3
import struct
import subprocess
import sys
import threading
import time
import wave
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
from anyio import run
from mcp.client import Client

from fl_studio_mcp import (
    action_journal,
    flp_builder,
    flp_transaction,
    flp_writer,
    job_manager,
    patch_mine,
    project_memory,
    project_sync,
    state_store,
    variations,
)
from fl_studio_mcp.flp_transaction import FlpTransactionManager, _persistence as tx_persistence
from fl_studio_mcp.server import build_app
from fl_studio_mcp.tools import meta as meta_tools


@pytest.fixture(autouse=True)
def _isolated_prod3_env(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """Strictly isolate every PROD-3 test from the user's real ~/.flmcp/state directory."""
    fake_home = tmp_path / "isolated_home"
    fake_home.mkdir(exist_ok=True)
    monkeypatch.setenv("HOME", str(fake_home))
    monkeypatch.setenv("USERPROFILE", str(fake_home))
    monkeypatch.delenv(state_store.STATE_DIR_ENV, raising=False)
    monkeypatch.delenv(state_store.PERSIST_STATE_ENV, raising=False)
    monkeypatch.delenv(action_journal.JOURNAL_PATH_ENV, raising=False)
    monkeypatch.delenv("FLMCP_ALLOWED_DIRS", raising=False)
    monkeypatch.setenv("FLMCP_PATCH_MINE_DB", str(tmp_path / "mine.sqlite3"))
    monkeypatch.setenv("FLMCP_PATCH_STORE_DIR", str(tmp_path / "patches"))
    monkeypatch.setenv("FLMCP_PLUGIN_MAP_CACHE", str(tmp_path / "maps.json"))
    project_sync.reset_sync_tracker()
    variations.reset_takes_store()
    job_manager.reset_job_manager(wait=True)
    yield
    project_sync.reset_sync_tracker()
    variations.reset_takes_store()
    job_manager.reset_job_manager(wait=True)
    assert not (fake_home / ".flmcp").exists(), "PROD-3 test leaked files into ~/.flmcp!"


def _make_project(
    path: Path,
    *,
    tempo: float = 128.0,
    title: str = "Prod3Demo",
    time_signature: dict[str, int] | None = None,
    sample_path: str | None = None,
) -> Path:
    ch: dict[str, Any] = {"name": "Kick", "kind": "sampler", "mixer_track": 1}
    if sample_path is not None:
        ch["sample_path"] = sample_path
    kwargs: dict[str, Any] = {
        "tempo": tempo,
        "title": title,
        "channels": [ch],
        "patterns": [
            {
                "index": 1,
                "name": "Pat 1",
                "notes": [{"channel": 0, "midi": 36, "start_bar": 0.0, "length_bars": 0.25}],
            }
        ],
        "placements": [{"pattern": 1, "track": 1, "start_bar": 1.0, "length_bars": 1.0}],
        "dry_run": False,
    }
    if time_signature is not None:
        kwargs["time_sig_num"] = time_signature["numerator"]
        kwargs["time_sig_den"] = time_signature["denominator"]
    flp_builder.build_flp(path, **kwargs)
    return path


def _make_wav(path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(22050)
        wf.writeframes(b"\x00\x00" * 256)
    return path


def _make_generator_fst(path: Path, state: bytes = b"\x11\x22\x33\x44" * 16, name: str = "Lead") -> Path:
    enc = flp_writer._encode_event
    s_enc = flp_writer._encode_string
    body = (
        enc(199, b"21.1.0.3682\0")
        + enc(28, 3)
        + enc(201, s_enc("Sytrus", True))
        + enc(212, bytes(52))
        + enc(203, s_enc(name, True))
        + enc(155, 0)
        + enc(128, 0x2C9E3B)
        + enc(213, state)
    )
    data = b"FLhd" + struct.pack("<IHHH", 6, 48, 0, 96) + b"FLdt" + struct.pack("<I", len(body)) + body
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(data)
    return path


def _child_env(extra: dict[str, str] | None = None) -> dict[str, str]:
    env = dict(os.environ)
    src_root = str(Path(state_store.__file__).resolve().parents[1])
    existing = env.get("PYTHONPATH", "")
    env["PYTHONPATH"] = os.pathsep.join(p for p in (src_root, existing) if p)
    if extra:
        env.update(extra)
    return env


# ---------------------------------------------------------------------------
# [L1-33] Safe Quarantine Verification Under Lock
# ---------------------------------------------------------------------------


def test_l1_33_state_store_never_quarantines_peer_written_healthy_file(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path,
) -> None:
    state_root = tmp_path / "state"
    target = state_store.state_path("demo", base_dir=state_root)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text("{corrupt-mid-write", encoding="utf-8")

    real_lock = state_store.state_lock
    replaced = False

    def _peer_repairs_before_lock(ns: str, **kwargs: Any):
        nonlocal replaced
        if ns == "demo" and not replaced:
            replaced = True
            # Peer atomically replaces the file with a valid record before we take the lock.
            healthy = {
                "schema_version": 1,
                "generation": 1,
                "saved_at": time.time(),
                "namespace": "demo",
                "data": {"ok": "peer_healthy"},
            }
            target.write_text(json.dumps(healthy), encoding="utf-8")
        return real_lock(ns, **kwargs)

    monkeypatch.setattr(state_store, "state_lock", _peer_repairs_before_lock)
    status, data = state_store.load_state_status("demo", base_dir=state_root)
    assert status == "ok"
    assert data == {"ok": "peer_healthy"}
    assert target.is_file()
    assert not list(state_root.glob("*.corrupt-*"))


def test_l1_33_action_journal_never_quarantines_peer_written_healthy_file(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path,
) -> None:
    jpath = tmp_path / "journal.json"
    jpath.write_text("{truncated", encoding="utf-8")

    real_lock = state_store.state_lock
    healed = False

    def _peer_writes_healthy_journal(ns: str, **kwargs: Any):
        nonlocal healed
        if ns.startswith("journal_") and not healed:
            healed = True
            valid = {
                "version": 1,
                "next_id": 2,
                "entries": [
                    {
                        "id": 1,
                        "uid": "peer-entry-uid-1",
                        "timestamp": "2026-01-01T00:00:00+00:00",
                        "tool": "pattern_move",
                        "args": {"direction": 1},
                        "ok": True,
                        "strategy": "inverse",
                        "inverse": ["patterns.move", {"direction": -1}],
                        "rolled_back": False,
                    }
                ],
            }
            jpath.write_text(json.dumps(valid), encoding="utf-8")
        return real_lock(ns, **kwargs)

    monkeypatch.setattr(state_store, "state_lock", _peer_writes_healthy_journal)
    j = action_journal.ActionJournal(persist_path=jpath)
    assert j.quarantined_path is None
    assert jpath.is_file()
    assert not list(tmp_path.glob("*.corrupt-*"))
    assert j.history()["total_recorded"] == 1
    assert j.history()["entries"][0]["uid"] == "peer-entry-uid-1"


def test_l1_33_project_memory_never_quarantines_peer_written_healthy_file(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path,
) -> None:
    flp = tmp_path / "Beat.flp"
    flp.write_bytes(b"FLhd")
    mem_path = project_memory.memory_path(flp_path=flp)
    mem_path.parent.mkdir(parents=True, exist_ok=True)
    mem_path.write_text("{corrupt", encoding="utf-8")

    real_lock = project_memory._memory_file_lock
    healed = False

    def _peer_heals_memory(target: Path, **kwargs: Any):
        nonlocal healed
        if target == mem_path and not healed:
            healed = True
            healthy = project_memory.default_memory("Beat")
            project_memory.record_decision(healthy, "mix", "Keep bass tight")
            mem_path.write_text(json.dumps(healthy), encoding="utf-8")
        return real_lock(target, **kwargs)

    monkeypatch.setattr(project_memory, "_memory_file_lock", _peer_heals_memory)
    loaded = project_memory.load_memory(flp_path=flp)
    assert any(d["summary"] == "Keep bass tight" for d in loaded["decisions"])
    assert mem_path.is_file()
    assert not list(mem_path.parent.glob("*.corrupt-*"))


# ---------------------------------------------------------------------------
# [L1-02 / L1-05 / L1-10 / L1-11 / L1-15 / L1-17 / L1-18 / L1-19 / L1-20 / L1-21 / L1-32]
# FLP Transaction & Version Store Durability
# ---------------------------------------------------------------------------


def test_l1_02_commit_and_rollback_recheck_live_disk_before_replace(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path,
) -> None:
    proj = _make_project(tmp_path / "Race.flp", tempo=120.0)
    mgr = FlpTransactionManager()

    # 1) Commit race: an external save lands AFTER pending manifest write, right before os.replace.
    tx = mgr.begin(proj)["tx_id"]
    mgr.queue(tx, "set_tempo", tempo=140.0)
    external_save = _make_project(tmp_path / "ext_commit.flp", tempo=133.0).read_bytes()

    real_save_manifest = tx_persistence._save_manifest
    injected_commit = False

    def _inject_external_on_pending_commit(root: Path, manifest: dict[str, Any]) -> None:
        nonlocal injected_commit
        real_save_manifest(root, manifest)
        if not injected_commit and any(isinstance(v, dict) and v.get("pending") for v in manifest.get("versions", [])):
            injected_commit = True
            proj.write_bytes(external_save)

    monkeypatch.setattr(tx_persistence, "_save_manifest", _inject_external_on_pending_commit)
    res = mgr.commit(tx, check_changed_fn=lambda: False)
    assert res["ok"] is False
    assert res["error"] == "concurrent_edit"
    assert proj.read_bytes() == external_save, "External save must NEVER vanish during commit!"

    # 2) Clean commit to establish v1 -> v2, then rollback race: external save lands right before replace.
    monkeypatch.undo()
    tx2 = mgr.begin(proj)["tx_id"]
    mgr.queue(tx2, "set_tempo", tempo=145.0)
    committed = mgr.commit(tx2, check_changed_fn=lambda: False)
    assert committed["ok"] is True
    parent_vid = committed["parent_version_id"]

    external_rb = _make_project(tmp_path / "ext_rb.flp", tempo=151.0).read_bytes()
    injected_rb = False

    def _inject_external_on_pending_rb(root: Path, manifest: dict[str, Any]) -> None:
        nonlocal injected_rb
        real_save_manifest(root, manifest)
        if not injected_rb and isinstance(manifest.get("pending_rollback"), dict):
            injected_rb = True
            proj.write_bytes(external_rb)

    monkeypatch.setattr(tx_persistence, "_save_manifest", _inject_external_on_pending_rb)
    rb = mgr.rollback(proj, parent_vid, check_changed_fn=lambda: False)
    assert rb["ok"] is False
    assert rb["error"] == "concurrent_edit"
    assert proj.read_bytes() == external_rb, "External save must NEVER vanish during rollback!"


def test_l1_05_stale_tx_manager_never_discards_peer_op_or_resurrects_aborted_tx(tmp_path: Path) -> None:
    state_root = tmp_path / "tx_state"
    p1 = _make_project(tmp_path / "Song1.flp", tempo=120.0)
    p2 = _make_project(tmp_path / "Song2.flp", tempo=124.0)
    p3 = _make_project(tmp_path / "Song3.flp", tempo=128.0)

    mgr_a = FlpTransactionManager(state_dir=state_root, persist_pending=True)
    tx1 = mgr_a.begin(p1, label="tx1")["tx_id"]
    tx2 = mgr_a.begin(p2, label="tx2")["tx_id"]

    # Stale peer B loads both tx1 and tx2 before A mutates/aborts them.
    mgr_b = FlpTransactionManager(state_dir=state_root, persist_pending=True)
    assert {r["tx_id"] for r in mgr_b.pending()} == {tx1, tx2}

    # Peer A queues an op onto tx1 AND aborts tx2.
    mgr_a.queue(tx1, "set_tempo", tempo=136.0)
    mgr_a.abort(tx2)

    # Stale Peer B begins an unrelated tx3 (must NOT overwrite A's queued op on tx1 or resurrect tx2!).
    tx3 = mgr_b.begin(p3, label="tx3")["tx_id"]

    mgr_c = FlpTransactionManager(state_dir=state_root, persist_pending=True)
    pending_by_id = {r["tx_id"]: r for r in mgr_c.pending()}
    assert set(pending_by_id) == {tx1, tx3}
    assert tx2 not in pending_by_id, "Aborted tx2 must NEVER be resurrected by stale peer B!"
    assert pending_by_id[tx1]["ops"] == ["set_tempo"]


def test_l1_10_generic_add_markers_preserves_bar1_timesig_marker(tmp_path: Path) -> None:
    # Build a project with a bar-1 'Loop' marker carrying FL time-sig events inside arrangement 0.
    proj = _make_project(tmp_path / "OddMeterMarker.flp", tempo=120.0)
    raw = proj.read_bytes()
    enc = flp_writer._encode_event
    s_enc = flp_writer._encode_string
    ts_marker_block = (
        enc(148, (8 << 24) | 0)  # bar 1 (tick 0) with time-sig flag 0x08
        + enc(205, s_enc("Loop", True))
        + enc(33, 7)
        + enc(34, 8)
    )
    from fl_studio_mcp import flp_parser as _fp
    from fl_studio_mcp.flp_transaction._manager import _count_bar1_timesig_markers

    # Insert the time-sig marker inside arrangement 0 right before the mixer region (ev 103/236).
    rebuilt = bytearray()
    inserted = False
    for key, _payload, ev_raw in _fp._iter_raw_events(memoryview(raw)[22:]):
        if not inserted and key in (103, 204, 236):
            rebuilt.extend(ts_marker_block)
            inserted = True
        rebuilt.extend(ev_raw)
    if not inserted:
        rebuilt.extend(ts_marker_block)
    proj.write_bytes(raw[:18] + struct.pack("<I", len(rebuilt)) + bytes(rebuilt))
    assert _count_bar1_timesig_markers(proj.read_bytes()) == 1

    mgr = FlpTransactionManager()
    tx = mgr.begin(proj)["tx_id"]
    mgr.queue(tx, "add_markers", markers=[{"bar": 1, "name": "Intro"}, {"bar": 5, "name": "Drop"}])
    committed = mgr.commit(tx, check_changed_fn=lambda: False)
    assert committed["ok"] is True
    assert _count_bar1_timesig_markers(proj.read_bytes()) >= 1, "Bar-1 time-signature marker must be preserved!"


def test_l1_11_graft_channel_patch_id_pins_digest_and_rejects_drift(tmp_path: Path) -> None:
    lib = tmp_path / "lib"
    fst = _make_generator_fst(lib / "Generators" / "Sytrus" / "Bass.fst", state=b"\xAA" * 64, name="Bass")
    db = tmp_path / "mine.sqlite3"
    idx = patch_mine.index_patches([lib], db_path=db)
    assert idx["indexed"] == 1
    patch_id = patch_mine.search_patches("Bass", db_path=db)["results"][0]["id"]

    proj = _make_project(tmp_path / "GraftPin.flp")
    mgr = FlpTransactionManager()
    tx = mgr.begin(proj)["tx_id"]
    mgr.queue(tx, "graft_channel", patch_id=patch_id, name="Pinned Bass")

    # Mutate the source .fst on disk after queuing!
    _make_generator_fst(fst, state=b"\xBB" * 64, name="Bass")

    with pytest.raises(ValueError, match="digest|changed|drifted|pin"):
        mgr.preview(tx)
    with pytest.raises(ValueError, match="digest|changed|drifted|pin"):
        mgr.commit(tx, check_changed_fn=lambda: False)


def test_l1_15_missing_sample_keeps_pending_tx_alive_until_revalidated(tmp_path: Path) -> None:
    state_root = tmp_path / "tx_state"
    sample = _make_wav(tmp_path / "samples" / "kick_new.wav")
    proj = _make_project(tmp_path / "SampleTx.flp")

    mgr1 = FlpTransactionManager(state_dir=state_root, persist_pending=True)
    tx_id = mgr1.begin(proj)["tx_id"]
    mgr1.queue(tx_id, "replace_sample", channel=0, sample_path=str(sample))

    # Simulate external sample drive temporarily disconnected across server restart.
    sample.unlink()
    mgr2 = FlpTransactionManager(state_dir=state_root, persist_pending=True)
    pending = mgr2.pending()
    assert len(pending) == 1 and pending[0]["tx_id"] == tx_id
    assert pending[0].get("asset_missing") is True
    assert str(sample) in (pending[0].get("missing_assets") or [])

    # Reconnect the sample drive -> preview clears asset_missing and commit succeeds!
    _make_wav(sample)
    prev = mgr2.preview(tx_id)
    assert prev["ok"] is True
    assert mgr2.summary(tx_id).get("asset_missing") is not True
    committed = mgr2.commit(tx_id, check_changed_fn=lambda: False)
    assert committed["ok"] is True


def test_l1_17_concurrent_edit_preserves_reconciled_head(tmp_path: Path) -> None:
    proj = _make_project(tmp_path / "HeadPreserve.flp", tempo=120.0)
    mgr = FlpTransactionManager()

    tx1 = mgr.begin(proj)["tx_id"]
    mgr.queue(tx1, "set_tempo", tempo=130.0)
    c1 = mgr.commit(tx1, check_changed_fn=lambda: False)
    assert c1["ok"] is True and c1["version_id"] == "v0002"

    # Begin tx2 against v0002, then simulate an interrupted pending v0003 that DID land on disk.
    tx2 = mgr.begin(proj)["tx_id"]
    mgr.queue(tx2, "set_tempo", tempo=138.0)

    v3_bytes = _make_project(tmp_path / "v3.flp", tempo=134.0).read_bytes()
    root = flp_transaction.store_dir(proj)
    manifest = tx_persistence._load_manifest(root, proj)
    v3 = tx_persistence._archive_version(root, manifest, v3_bytes, kind="commit", parent="v0002", label="pending_v3")
    v3["pending"] = True
    tx_persistence._save_manifest(root, manifest)
    proj.write_bytes(v3_bytes)

    # Committing stale tx2 reconciles v0003 as head, then aborts with concurrent_edit while keeping head=v0003!
    res = mgr.commit(tx2, check_changed_fn=lambda: False)
    assert res["ok"] is False and res["error"] == "concurrent_edit"
    listed = mgr.list_versions(proj)
    assert listed["head"] == v3["id"]


def test_l1_18_interrupted_rollback_persists_preimage_and_reconciles(tmp_path: Path) -> None:
    proj = _make_project(tmp_path / "RbRecover.flp", tempo=120.0)
    mgr = FlpTransactionManager()
    tx = mgr.begin(proj)["tx_id"]
    mgr.queue(tx, "set_tempo", tempo=140.0)
    c = mgr.commit(tx, check_changed_fn=lambda: False)
    assert c["ok"] is True
    v1_id, v2_id = c["parent_version_id"], c["version_id"]

    root = flp_transaction.store_dir(proj)
    manifest = tx_persistence._load_manifest(root, proj)
    v1_entry = tx_persistence._find_version(manifest, v1_id)
    v1_bytes = tx_persistence._read_archived(root, v1_entry)

    # Case A: process crashed AFTER persisting pending_rollback AND replacing working .flp with v1.
    manifest["pending_rollback"] = {
        "from": v2_id,
        "to": v1_id,
        "to_sha256": v1_entry["sha256"],
        "from_sha256": tx_persistence._sha256_file(proj),
        "archived_current": None,
        "ts": tx_persistence._now_iso(),
    }
    tx_persistence._save_manifest(root, manifest)
    proj.write_bytes(v1_bytes)

    listed_a = mgr.list_versions(proj)
    assert listed_a["head"] == v1_id
    assert any(ev["type"] == "rollback_recovered" for ev in listed_a.get("recovered_pending", []))

    # Case B: process crashed AFTER persisting pending_rollback BEFORE replacing working .flp.
    manifest2 = tx_persistence._load_manifest(root, proj)
    v2_entry = tx_persistence._find_version(manifest2, v2_id)
    manifest2["pending_rollback"] = {
        "from": v1_id,
        "to": v2_id,
        "to_sha256": v2_entry["sha256"],
        "from_sha256": v1_entry["sha256"],
        "archived_current": None,
        "ts": tx_persistence._now_iso(),
    }
    tx_persistence._save_manifest(root, manifest2)

    listed_b = mgr.list_versions(proj)
    assert listed_b["head"] == v1_id
    assert any(ev["type"] == "rollback_interrupted" for ev in listed_b.get("recovered_pending", []))


def test_l1_19_transient_io_error_retains_pending_recovery_intent(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path,
) -> None:
    proj = _make_project(tmp_path / "TransientRec.flp", tempo=120.0)
    mgr = FlpTransactionManager()
    tx = mgr.begin(proj)["tx_id"]
    mgr.queue(tx, "set_tempo", tempo=142.0)

    # Simulate transient PermissionError on FINAL manifest write (after .flp was replaced!).
    real_save_manifest = tx_persistence._save_manifest
    save_calls = {"n": 0}

    def _flaky_final_save(root: Path, manifest: dict[str, Any]) -> None:
        save_calls["n"] += 1
        if save_calls["n"] == 2:
            raise PermissionError("AV scanner locking manifest.json")
        real_save_manifest(root, manifest)

    monkeypatch.setattr(tx_persistence, "_save_manifest", _flaky_final_save)
    res = mgr.commit(tx, check_changed_fn=lambda: False)
    assert res["ok"] is True
    assert any("manifest_finalize_deferred" in w for w in res.get("warnings", []))

    # On-disk manifest still retains pending=True. Now simulate transient PermissionError during recovery hashing!
    monkeypatch.undo()
    real_sha_file = flp_transaction._sha256_file

    def _flaky_hash(path: Path) -> str:
        if path.resolve() == proj.resolve():
            raise PermissionError("temporary file share lock")
        return real_sha_file(path)

    monkeypatch.setattr(flp_transaction, "_sha256_file", _flaky_hash)
    root = flp_transaction.store_dir(proj)
    manifest_mid = tx_persistence._load_manifest(root, proj)
    settled_mid = tx_persistence._reconcile_pending(root, manifest_mid, proj)
    assert settled_mid == []
    assert any(v.get("pending") for v in manifest_mid["versions"]), "Pending intent must be retained on transient OSError!"

    # Once transient error clears, list_versions recovers the commit cleanly as commit_recovered!
    monkeypatch.undo()
    listed = mgr.list_versions(proj)
    assert listed["head"] == res["version_id"]
    assert any(ev["type"] == "commit_recovered" for ev in listed.get("recovered_pending", []))


def test_l1_20_store_lock_never_steals_live_pid_lock_past_120s(tmp_path: Path) -> None:
    root = tmp_path / "vstore"
    root.mkdir()
    lock = root / ".lock"

    live_proc = subprocess.Popen(
        [sys.executable, "-c", "import sys; sys.stdin.read()"],
        stdin=subprocess.PIPE,
    )
    try:
        lock.write_text(f"{live_proc.pid}:live-token\n", encoding="utf-8")
        old_ts = time.time() - 300.0
        os.utime(lock, (old_ts, old_ts))

        with pytest.raises(TimeoutError, match="locked by another process"):
            with tx_persistence._store_lock(root, timeout=0.15):
                pass
        assert lock.is_file(), "Live owner's lockfile must NEVER be stolen!"
    finally:
        assert live_proc.stdin is not None
        live_proc.stdin.close()
        live_proc.wait(timeout=5)

    # Once owner process exits, stale >120s lock IS safely reclaimed.
    with tx_persistence._store_lock(root, timeout=1.0):
        assert lock.is_file()


def test_l1_21_legacy_v121_odd_meter_bar_ops_require_repreview(tmp_path: Path) -> None:
    state_root = tmp_path / "tx_state"
    proj = _make_project(tmp_path / "SevenEight.flp", tempo=120.0, time_signature={"numerator": 7, "denominator": 8})
    base_sha = tx_persistence._sha256_file(proj)

    # Persist a legacy v1.2.1 transaction row (no clock_schema_version) with bar-based move_clips op.
    legacy_row = {
        "tx_id": "legacy000001",
        "path": str(proj),
        "label": "legacy odd meter",
        "ops": [{"op": "move_clips", "payload": {"pattern": 1, "delta_bars": 1.0}}],
        "base_sha256": base_sha,
        "base_mtime_ns": proj.stat().st_mtime_ns,
        "beats_per_bar": 3.5,
        "created": "2026-01-01T00:00:00+00:00",
        "created_at": time.time(),
        "base_version": [26, 1, 7],
    }
    state_store.save_state("transactions", {"transactions": [legacy_row]}, base_dir=state_root)

    mgr = FlpTransactionManager(state_dir=state_root, persist_pending=True)
    assert mgr.summary("legacy000001").get("needs_repreview") is True

    # Direct commit before re-preview is blocked.
    blocked = mgr.commit("legacy000001", check_changed_fn=lambda: False)
    assert blocked["ok"] is False and blocked["error"] == "repreview_required"

    # Re-preview upgrades clock_schema_version -> 2 and warns, after which commit succeeds.
    prev = mgr.preview("legacy000001")
    assert prev["ok"] is True
    assert prev.get("clock_schema_upgraded") is True
    assert mgr.summary("legacy000001")["clock_schema_version"] == 2
    committed = mgr.commit("legacy000001", check_changed_fn=lambda: False)
    assert committed["ok"] is True


def test_l1_32_corrupt_tx_created_at_isolated_without_crashing_build_app(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path,
) -> None:
    state_root = tmp_path / "tx_state"
    proj = _make_project(tmp_path / "Healthy.flp")
    base_sha = tx_persistence._sha256_file(proj)
    now = time.time()
    rows = [
        {
            "tx_id": "bad_ts_huge",
            "path": str(proj),
            "ops": [],
            "base_sha256": base_sha,
            "created_at": 1e30,
        },
        {
            "tx_id": "bad_ts_neg",
            "path": str(proj),
            "ops": [],
            "base_sha256": base_sha,
            "created_at": -50.0,
        },
        {
            "tx_id": "bad_bpb_list",
            "path": str(proj),
            "ops": [],
            "base_sha256": base_sha,
            "created_at": now,
            "beats_per_bar": [],
        },
        {
            "tx_id": "good_tx_01",
            "path": str(proj),
            "label": "good",
            "ops": [],
            "base_sha256": base_sha,
            "created_at": now,
            "beats_per_bar": 4.0,
        },
    ]
    state_store.save_state("transactions", {"transactions": rows}, base_dir=state_root)
    mgr = FlpTransactionManager(state_dir=state_root, persist_pending=True)
    assert [r["tx_id"] for r in mgr.pending()] == ["good_tx_01"]

    # Also ensure build_app() boots cleanly with corrupt rows in FLMCP_STATE_DIR.
    monkeypatch.setenv(state_store.STATE_DIR_ENV, str(state_root))
    app = build_app()
    assert app is not None


# ---------------------------------------------------------------------------
# [L1-03 / L1-37 / L1-39] Project Sync Conflict Protection, Tombstones & Framing
# ---------------------------------------------------------------------------


def test_l1_03_prepare_save_handoff_blocks_conflicts_unless_forced_with_preimage(tmp_path: Path) -> None:
    tracker = project_sync.ProjectSyncTracker()
    flp = _make_project(tmp_path / "Conflict.flp", tempo=120.0)
    tracker.record_live_baseline(flp, version_id="v0001", fl_title="Conflict.flp - FL Studio 2026")

    # Offline edit moves disk ahead of live FL.
    offline_v2 = _make_project(tmp_path / "offline_v2.flp", tempo=135.0).read_bytes()
    flp.write_bytes(offline_v2)
    tracker.record_disk_commit(flp, version_id="v0002", summary="Offline chorus")

    save_calls = {"n": 0}

    def spy_save() -> dict[str, Any]:
        save_calls["n"] += 1
        flp.write_bytes(_make_project(tmp_path / "live_saved.flp", tempo=122.0).read_bytes())
        return {"ok": True}

    # 1) disk_ahead blocked BEFORE calling save_fn.
    blocked_ahead = tracker.prepare_save_handoff(
        flp, save_fn=spy_save, wait_sec=0.2, fl_running=True, fl_title="Conflict.flp - FL Studio 2026",
    )
    assert save_calls["n"] == 0
    assert blocked_ahead["ok"] is False
    assert blocked_ahead["error"] == "sync_conflict"
    assert blocked_ahead["state"] == "disk_ahead"
    assert blocked_ahead.get("hint")
    assert flp.read_bytes() == offline_v2

    # 2) diverged (disk_ahead + fl_dirty) ALSO blocked BEFORE calling save_fn.
    blocked_div = tracker.prepare_save_handoff(
        flp, save_fn=spy_save, wait_sec=0.2, fl_running=True, fl_title="Conflict.flp* - FL Studio 2026",
    )
    assert save_calls["n"] == 0
    assert blocked_div["ok"] is False
    assert blocked_div["error"] == "sync_conflict"
    assert blocked_div["state"] == "diverged"
    assert flp.read_bytes() == offline_v2

    # 3) Explicit force=True archives offline_v2 as a preimage FIRST, then runs save_fn.
    forced = tracker.prepare_save_handoff(
        flp,
        save_fn=spy_save,
        wait_sec=0.5,
        poll_interval=0.01,
        fl_running=True,
        fl_title="Conflict.flp - FL Studio 2026",
        force=True,
    )
    assert save_calls["n"] == 1
    assert forced["ok"] is True
    assert forced["forced"] is True
    assert forced["preimage_version_id"] is not None
    assert Path(forced["preimage_archive_path"]).read_bytes() == offline_v2


def test_l1_37_project_sync_clear_tombstone_never_resurrected_by_stale_peer(tmp_path: Path) -> None:
    state_root = tmp_path / "sync_state"
    flp_a = _make_project(tmp_path / "Alpha.flp", tempo=120.0)
    flp_b = _make_project(tmp_path / "Beta.flp", tempo=125.0)

    t_init = project_sync.ProjectSyncTracker(persist=True, state_dir=state_root)
    t_init.record_live_baseline(flp_a, version_id="v0001")
    t_init.record_live_baseline(flp_b, version_id="v0001")

    tracker_a = project_sync.ProjectSyncTracker(persist=True, state_dir=state_root)
    tracker_b = project_sync.ProjectSyncTracker(persist=True, state_dir=state_root)
    assert tracker_b.get_record(flp_a) is not None

    # Tracker A clears Alpha -> tombstone written to disk.
    assert tracker_a.clear(flp_a) == 1

    # Stale Tracker B updates unrelated Beta -> MUST NOT resurrect Alpha!
    tracker_b.record_live_baseline(flp_b, version_id="v0002")

    fresh = project_sync.ProjectSyncTracker(persist=True, state_dir=state_root)
    assert fresh.get_record(flp_a) is None, "Cleared baseline Alpha must NEVER be resurrected by stale tracker B!"
    assert fresh.get_record(flp_b) is not None and fresh.get_record(flp_b)["live_version_id"] == "v0002"


def test_l1_39_prepare_save_handoff_rejects_partial_flhd_and_waits_for_complete_framing(tmp_path: Path) -> None:
    tracker = project_sync.ProjectSyncTracker()
    flp = _make_project(tmp_path / "Framing.flp", tempo=120.0)
    valid_v2 = _make_project(tmp_path / "FramingV2.flp", tempo=132.0).read_bytes()

    # Validate helper directly across bad/good framing cases.
    assert project_sync.validate_flp_framing(b"FLhd")[0] is False
    assert project_sync.validate_flp_framing(valid_v2[:14])[0] is False
    assert project_sync.validate_flp_framing(valid_v2[:-4])[0] is False
    bad_hsize = b"FLhd" + struct.pack("<IHHH", 8, 0, 1, 96) + b"FLdt" + struct.pack("<I", 0)
    assert project_sync.validate_flp_framing(bad_hsize)[0] is False
    assert project_sync.validate_flp_framing(valid_v2) == (True, None)

    # 1) Save writes only 4-byte b"FLhd" and never finishes -> rejected as incomplete_flp_save!
    res_trunc = tracker.prepare_save_handoff(
        flp,
        save_fn=lambda: (flp.write_bytes(b"FLhd"), {"ok": True})[1],
        wait_sec=0.05,
        poll_interval=0.01,
        fl_running=True,
        fl_title="Framing.flp - FL Studio 2026",
    )
    assert res_trunc["ok"] is False
    assert res_trunc["error"] == "incomplete_flp_save"
    assert tracker.get_record(flp) is None

    # 2) Save writes b"FLhd" first, then finishes writing valid complete FLP -> waits & records valid hash!
    flp.write_bytes(_make_project(tmp_path / "FramingBase.flp", tempo=120.0).read_bytes())

    def _staged_non_atomic_save() -> dict[str, Any]:
        flp.write_bytes(b"FLhd")

        def _finish() -> None:
            time.sleep(0.05)
            flp.write_bytes(valid_v2)

        threading.Thread(target=_finish, daemon=True).start()
        return {"ok": True}

    res_ok = tracker.prepare_save_handoff(
        flp,
        save_fn=_staged_non_atomic_save,
        wait_sec=2.0,
        poll_interval=0.01,
        fl_running=True,
        fl_title="Framing.flp - FL Studio 2026",
    )
    assert res_ok["ok"] is True
    assert res_ok["saved_to_disk"] is True
    assert res_ok["baseline_sha256"] == hashlib.sha256(valid_v2).hexdigest()


# ---------------------------------------------------------------------------
# [L1-13] Atomic Locked Project Memory Updates
# ---------------------------------------------------------------------------


def test_l1_13_concurrent_project_memory_updates_preserve_every_decision(tmp_path: Path) -> None:
    flp = tmp_path / "SharedBeat.flp"
    flp.write_bytes(b"FLhd")

    # 1) Concurrent threads in-process.
    errors: list[BaseException] = []

    def _thread_worker(tid: int) -> None:
        try:
            for j in range(5):
                project_memory.update_project_memory(
                    flp_path=flp,
                    updater=lambda mem, t=tid, k=j: project_memory.record_decision(
                        mem, "mix", f"thread-{t}-dec-{k}",
                    ),
                )
        except BaseException as exc:
            errors.append(exc)

    threads = [threading.Thread(target=_thread_worker, args=(i,)) for i in range(4)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert not errors

    # 2) Concurrent subprocesses updating the exact same sidecar simultaneously.
    script = (
        "import sys; from fl_studio_mcp import project_memory; "
        "flp, tag = sys.argv[1], sys.argv[2]; "
        "[project_memory.update_project_memory(flp_path=flp, "
        "updater=lambda m, i=i: project_memory.record_decision(m, 'mix', f'proc-{tag}-{i}')) "
        "for i in range(4)]"
    )
    procs = [
        subprocess.Popen([sys.executable, "-c", script, str(flp), f"p{p}"], env=_child_env())
        for p in range(3)
    ]
    for proc in procs:
        assert proc.wait(timeout=30) == 0

    mem = project_memory.load_memory(flp_path=flp)
    summaries = {d["summary"] for d in mem["decisions"]}
    expected_threads = {f"thread-{t}-dec-{k}" for t in range(4) for k in range(5)}
    expected_procs = {f"proc-p{p}-{i}" for p in range(3) for i in range(4)}
    assert expected_threads <= summaries
    assert expected_procs <= summaries
    assert len(mem["decisions"]) == 32


# ---------------------------------------------------------------------------
# [L1-12 / L1-34 / L1-35] Action Journal Atomic Claims, Stop-on-Failure & UIDs
# ---------------------------------------------------------------------------


def test_l1_12_concurrent_rollback_claims_atomically_never_calls_project_undo_twice(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path,
) -> None:
    jpath = tmp_path / "journal.json"
    j1 = action_journal.ActionJournal(persist_path=jpath)
    j1.record("channel_set_name", {"index": 0, "name": "Kick"}, result={"ok": True})
    j2 = action_journal.ActionJournal(persist_path=jpath)

    undo_calls = {"count": 0}
    in_undo = threading.Event()
    release_undo = threading.Event()
    undo_lock = threading.Lock()

    class SlowUndoClient:
        def call(self, action: str, **params: Any) -> dict[str, Any]:
            if action == "project.undo":
                with undo_lock:
                    undo_calls["count"] += 1
                in_undo.set()
                release_undo.wait(5.0)
            return {"ok": True}

    monkeypatch.setattr(action_journal, "get_client", lambda: SlowUndoClient())

    outcomes: list[dict[str, Any]] = []

    def _run_rb(journal: action_journal.ActionJournal, *, allow_prior: bool) -> None:
        outcomes.append(
            journal.rollback(
                steps=1,
                dry_run=False,
                allow_global_undo=True,
                allow_prior_session=allow_prior,
            )
        )

    t1 = threading.Thread(target=_run_rb, args=(j1,), kwargs={"allow_prior": False})
    t1.start()
    assert in_undo.wait(5.0)

    # While t1 is executing project.undo, peer journal j2 tries to rollback the exact same entry!
    t2 = threading.Thread(target=_run_rb, args=(j2,), kwargs={"allow_prior": True})
    t2.start()
    t2.join(timeout=5.0)
    release_undo.set()
    t1.join(timeout=5.0)

    assert undo_calls["count"] == 1, "project.undo must NEVER be executed twice concurrently!"
    assert len(outcomes) == 2
    assert sum(1 for o in outcomes if o["ok"]) == 1
    loser = next(o for o in outcomes if not o["ok"])
    assert loser["results"][0]["skipped"] is True
    assert loser["results"][0]["reason"] in ("already_claimed", "already_rolled_back")


def test_l1_34_rollback_stops_on_ok_false_and_exception_with_not_attempted(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Case A: bridge returns {"ok": False} on the newest entry -> stops, older entries not_attempted!
    calls_a: list[tuple[str, dict[str, Any]]] = []

    class FailReturnClient:
        def call(self, action: str, **params: Any) -> dict[str, Any]:
            calls_a.append((action, params))
            if action == "patterns.move":
                return {"ok": False, "error": "bridge_busy"}
            return {"ok": True}

    monkeypatch.setattr(action_journal, "get_client", lambda: FailReturnClient())
    ja = action_journal.ActionJournal()
    e1 = ja.record("mixer_set_volume_db", {"track": 1, "db": -3.0}, result={"previous_db": 0.0})
    e2 = ja.record("mixer_mute", {"track": 2, "muted": True}, result={"previous_muted": False})
    e3 = ja.record("pattern_move", {"direction": 1}, result={"ok": True})

    res_a = ja.rollback(steps=3, dry_run=False, skip_blocked=False)
    assert res_a["ok"] is False
    assert res_a["stopped_at"] == e3.id
    assert res_a["not_attempted"] == [e2.id, e1.id]
    assert len(calls_a) == 1

    # Case B: bridge raises an exception on the newest entry -> stops, older entries not_attempted!
    calls_b: list[tuple[str, dict[str, Any]]] = []

    class ExplodeClient:
        def call(self, action: str, **params: Any) -> dict[str, Any]:
            calls_b.append((action, params))
            raise RuntimeError("socket reset")

    monkeypatch.setattr(action_journal, "get_client", lambda: ExplodeClient())
    jb = action_journal.ActionJournal()
    b1 = jb.record("mixer_set_volume_db", {"track": 1, "db": -6.0}, result={"previous_db": 0.0})
    b2 = jb.record("pattern_move", {"direction": 1}, result={"ok": True})

    res_b = jb.rollback(steps=2, dry_run=False, skip_blocked=False)
    assert res_b["ok"] is False
    assert res_b["stopped_at"] == b2.id
    assert res_b["not_attempted"] == [b1.id]
    assert len(calls_b) == 1


def test_l1_35_concurrent_id1_collision_matched_by_uid_never_marks_wrong_entry(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path,
) -> None:
    jpath = tmp_path / "journal.json"
    ja = action_journal.ActionJournal(persist_path=jpath)
    jb = action_journal.ActionJournal(persist_path=jpath)

    # Simulate both peers recording offline/before sync so both initially assign id=1 locally.
    real_write = action_journal._write_journal_atomic
    monkeypatch.setattr(action_journal, "_write_journal_atomic", lambda *_a, **_k: False)
    ea = ja.record("mixer_set_volume_db", {"track": 1, "db": -3.0}, result={"previous_db": 0.0})
    eb = jb.record("mixer_mute", {"track": 2, "muted": True}, result={"previous_muted": False})
    assert ea is not None and eb is not None
    assert ea.id == 1 and eb.id == 1
    assert ea.uid != eb.uid

    # Restore persistence: peer A flushes ea (id=1), then peer B flushes eb (renumbered to id=2 by UID!).
    monkeypatch.setattr(action_journal, "_write_journal_atomic", real_write)
    monkeypatch.setattr(action_journal, "get_client", lambda: SimpleNamespace(call=lambda *a, **k: {"ok": True}))
    rb_a = ja.rollback(steps=1, dry_run=False)
    assert rb_a["ok"] is True

    # Now peer B saves (recording another entry or flushing) -> eb MUST stay active (rolled_back=False)!
    jb.record("pattern_move", {"direction": 1}, result={"ok": True})
    reloaded = action_journal.ActionJournal(persist_path=jpath)
    by_uid = {e["uid"]: e for e in reloaded.history(limit=20)["entries"]}
    assert by_uid[ea.uid]["rolled_back"] is True
    assert by_uid[eb.uid]["rolled_back"] is False, "UID matching must prevent ID=1 collision from marking peer entry rolled back!"


# ---------------------------------------------------------------------------
# [L1-16 / L1-32] Job Manager Cross-Process Reservation, Peer Refresh & Isolation
# ---------------------------------------------------------------------------


def test_l1_16_cross_process_output_reservation_and_peer_refresh(tmp_path: Path) -> None:
    state_root = tmp_path / "jobs_state"
    out_wav = tmp_path / "render_out.wav"
    ready_file = tmp_path / "peer_ready.txt"
    release_file = tmp_path / "peer_release.txt"

    peer_code = (
        "import sys, time\n"
        "from pathlib import Path\n"
        "from fl_studio_mcp.job_manager import BackgroundJobManager\n"
        "state_dir, out_wav, ready_f, rel_f = [Path(x) for x in sys.argv[1:5]]\n"
        "mgr = BackgroundJobManager(max_workers=1, persist=True, state_dir=state_dir)\n"
        "def work(ctx):\n"
        "    ready_f.write_text(ctx.job_id, encoding='utf-8')\n"
        "    while not rel_f.exists():\n"
        "        time.sleep(0.02)\n"
        "    return {'done': True}\n"
        "jid = mgr.submit('render', work, label='PeerRender', conflict_paths=[str(out_wav)])['job_id']\n"
        "mgr.result(jid, wait_sec=15)\n"
        "mgr.shutdown(wait=True)\n"
    )
    proc = subprocess.Popen(
        [sys.executable, "-c", peer_code, str(state_root), str(out_wav), str(ready_file), str(release_file)],
        env=_child_env(),
    )
    mgr = job_manager.BackgroundJobManager(max_workers=1, persist=True, state_dir=state_root)
    try:
        deadline = time.monotonic() + 15.0
        while not ready_file.exists() and time.monotonic() < deadline:
            time.sleep(0.02)
        assert ready_file.exists(), "Peer subprocess never started job"
        peer_jid = ready_file.read_text(encoding="utf-8").strip()

        # Cross-process conflict reservation MUST reject overlapping output path before starting worker.
        ran = {"called": False}
        with pytest.raises(job_manager.JobConflictError, match=peer_jid):
            mgr.submit(
                "render",
                lambda _ctx: ran.__setitem__("called", True),
                conflict_paths=[str(out_wav)],
            )
        assert ran["called"] is False

        # Live peer refresh sees the peer job as active.
        assert mgr.status(peer_jid)["status"] in ("queued", "running")
        assert mgr.active_count() >= 1

        # Release peer job -> local manager refreshes and sees completion without phantom active jobs!
        release_file.write_text("go", encoding="utf-8")
        assert proc.wait(timeout=15) == 0

        refreshed = mgr.result(peer_jid, wait_sec=2.0)
        assert refreshed["status"] == "completed" and refreshed["done"] is True
        assert mgr.active_count() == 0

        # Output path is now free for local submission.
        local_id = mgr.submit("render", lambda _ctx: "ok", conflict_paths=[str(out_wav)])["job_id"]
        assert mgr.result(local_id, wait_sec=5.0)["status"] == "completed"
    finally:
        release_file.write_text("go", encoding="utf-8")
        mgr.shutdown(wait=True)
        if proc.poll() is None:
            proc.terminate()
            proc.wait(timeout=5)


def test_l1_32_job_manager_isolates_malformed_status_list_row(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path,
) -> None:
    state_root = tmp_path / "jobs_state"
    now = time.time()
    state_store.save_state(
        "jobs",
        {
            "jobs": [
                {"job_id": "corrupt_list_status", "kind": "render", "status": [], "created_at": now},
                {"job_id": "corrupt_dict_status", "kind": "render", "status": {"bad": 1}, "created_at": now},
                {"job_id": "corrupt_ts", "kind": "render", "status": "completed", "created_at": 1e30},
                {"job_id": "healthy_job_1", "kind": "analysis", "label": "Good", "status": "completed", "created_at": now},
            ]
        },
        base_dir=state_root,
    )
    # Neither BackgroundJobManager, read_persisted_jobs, nor build_app() may raise TypeError!
    mgr = job_manager.BackgroundJobManager(max_workers=1, persist=True, state_dir=state_root)
    try:
        listed = mgr.list_jobs()
        assert any(j["job_id"] == "healthy_job_1" for j in listed)
        assert not any(j["job_id"] == "corrupt_list_status" for j in listed)
    finally:
        mgr.shutdown(wait=True)

    ro = job_manager.read_persisted_jobs(state_dir=state_root)
    assert any(j["job_id"] == "healthy_job_1" for j in ro)

    monkeypatch.setenv(state_store.STATE_DIR_ENV, str(state_root))
    assert build_app() is not None


# ---------------------------------------------------------------------------
# [L1-04] Persisted Takes Project/Session Ownership
# ---------------------------------------------------------------------------


def test_l1_04_legacy_and_foreign_persisted_takes_refuse_destructive_patterns_clear(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path,
) -> None:
    state_root = tmp_path / "takes_state"

    class LiveProjectBridge:
        def __init__(self, title: str, patterns: list[dict[str, Any]]) -> None:
            self.title = title
            self.patterns = patterns
            self.calls: list[tuple[str, dict[str, Any]]] = []

        def is_connected(self) -> bool:
            return True

        def call(self, method: str, **params: Any) -> Any:
            self.calls.append((method, params))
            if method == "project.metadata":
                return {"ok": True, "title": self.title}
            if method == "patterns.list":
                return {"ok": True, "patterns": self.patterns}
            if method in ("patterns.clear", "patterns.select"):
                return {"ok": True, "index": params["index"]}
            return {"ok": True}

    # A) Legacy v1.2.1 persisted batch (NO ownership field) must NEVER run patterns.clear!
    legacy_batch = {
        "batch_id": "legbatch01",
        "kind": "compose",
        "label": "legacy bass",
        "created_at": "2026-01-01T00:00:00+00:00",
        "created_ts": time.time(),
        "meta": {"role": "bass_locked"},
        "takes": [
            {"take_id": "legbatch01-1", "batch_id": "legbatch01", "index": 1, "status": "pending",
             "label": "bass_v1", "pattern_index": 5, "owned_pattern": True, "fl_cleared": False},
            {"take_id": "legbatch01-2", "batch_id": "legbatch01", "index": 2, "status": "pending",
             "label": "bass_v2", "pattern_index": 6, "owned_pattern": True, "fl_cleared": False},
        ],
    }
    state_store.save_state("takes", {"batches": [legacy_batch]}, base_dir=state_root)
    s_legacy = variations.TakesStore(persist=True, state_dir=state_root)
    bridge_legacy = LiveProjectBridge("SomeProject", [{"index": 5, "name": "UserMelody"}, {"index": 6, "name": "UserChords"}])
    res_legacy = s_legacy.keep_take("legbatch01-1", call_bridge=bridge_legacy, log_memory=False)
    assert res_legacy["ok"] is False
    assert res_legacy["fl_applied"] is False
    assert res_legacy["ownership_verified"] is False
    assert res_legacy["ownership_mismatch"] is True
    assert not any(m == "patterns.clear" for m, _ in bridge_legacy.calls)

    # B) Persisted batch bound to SongA reloaded while FL has SongB open -> refused!
    state_store.clear_state("takes", base_dir=state_root)
    s1 = variations.TakesStore(persist=True, state_dir=state_root)
    b_bound = s1.register_batch(
        kind="compose",
        label="SongA bass",
        takes=[
            {"label": "bass_v1", "pattern_index": 5, "owned_pattern": True},
            {"label": "bass_v2", "pattern_index": 6, "owned_pattern": True},
        ],
        ownership={"project_title": "SongA"},
    )
    t1, t2 = (t["take_id"] for t in b_bound["takes"])

    s2 = variations.TakesStore(persist=True, state_dir=state_root)
    bridge_wrong = LiveProjectBridge("SongB", [{"index": 5, "name": "SongB Lead"}, {"index": 6, "name": "SongB Pad"}])
    res_wrong = s2.discard_take(t2, call_bridge=bridge_wrong)
    assert res_wrong["ok"] is False
    assert res_wrong["fl_applied"] is False
    assert res_wrong["ownership_mismatch"] is True
    assert res_wrong["cleared_pattern"] is None
    assert not any(m == "patterns.clear" for m, _ in bridge_wrong.calls)

    # C) Via MCP fl_take_keep on foreign project -> fl_applied=False, clear ownership hint, zero patterns.clear!
    s3 = variations.TakesStore(persist=True, state_dir=state_root)
    bridge_mcp = LiveProjectBridge("SongB", [{"index": 5, "name": "SongB Lead"}, {"index": 6, "name": "SongB Pad"}])
    monkeypatch.setenv("FLMCP_TOOLSETS", "all")
    monkeypatch.delenv("FLMCP_DISABLE_TOOLS", raising=False)
    monkeypatch.setattr(variations, "get_takes_store", lambda: s3)
    monkeypatch.setattr(meta_tools, "get_client", lambda: bridge_mcp)

    async def _call_mcp_keep() -> dict[str, Any]:
        async with Client(build_app()) as client:
            return (await client.call_tool("fl_take_keep", {"take_id": t1})).structured_content

    mcp_res = run(_call_mcp_keep)
    assert mcp_res["fl_applied"] is False
    assert mcp_res.get("ownership_mismatch") is True
    assert "ownership" in (mcp_res.get("hint") or "").lower()
    assert not any(m == "patterns.clear" for m, _ in bridge_mcp.calls)

    # D) Matching SongA + matching pattern fingerprints on persisted take -> VERIFIED & applied cleanly!
    state_store.clear_state("takes", base_dir=state_root)
    s_orig = variations.TakesStore(persist=True, state_dir=state_root)
    b_match = s_orig.register_batch(
        kind="compose",
        label="SongA verified",
        takes=[
            {"label": "bass_v1", "pattern_index": 5, "owned_pattern": True},
            {"label": "bass_v2", "pattern_index": 6, "owned_pattern": True},
        ],
        ownership={"project_title": "SongA"},
    )
    m1, _m2 = (t["take_id"] for t in b_match["takes"])
    s_reloaded = variations.TakesStore(persist=True, state_dir=state_root)
    bridge_right = LiveProjectBridge("SongA", [{"index": 5, "name": "bass_v1"}, {"index": 6, "name": "bass_v2"}])
    res_ok = s_reloaded.keep_take(m1, call_bridge=bridge_right, log_memory=False)
    assert res_ok["ok"] is True
    assert res_ok["ownership_verified"] is True
    assert ("patterns.clear", {"index": 6}) in bridge_right.calls
    assert ("patterns.select", {"index": 5}) in bridge_right.calls


# ---------------------------------------------------------------------------
# [L1-11 / L1-36] Patch Mine AUTOINCREMENT, Path Guard Before Stat & OSError Retry
# ---------------------------------------------------------------------------


def test_l1_11_patch_mine_autoincrement_migration_and_path_guard_before_stat(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path,
) -> None:
    # 1) Legacy DB without AUTOINCREMENT migrates cleanly and NEVER recycles pruned IDs.
    db = tmp_path / "legacy_mine.sqlite3"
    conn = sqlite3.connect(str(db))
    conn.executescript(
        patch_mine._SCHEMA.replace("id INTEGER PRIMARY KEY AUTOINCREMENT", "id INTEGER PRIMARY KEY")
    )
    conn.close()

    lib = tmp_path / "lib"
    f1 = _make_generator_fst(lib / "Generators" / "Sytrus" / "A.fst", state=b"\x01" * 64, name="A")
    f2 = _make_generator_fst(lib / "Generators" / "Sytrus" / "B.fst", state=b"\x02" * 64, name="B")

    patch_mine.index_patches([lib], db_path=db)
    ids_before = sorted(r["id"] for r in patch_mine.search_patches("", db_path=db)["results"])
    assert ids_before == [1, 2]

    # Prune highest-ID file B and index a new file C -> C MUST get id=3, NEVER recycle id=2!
    f2.unlink()
    patch_mine.index_patches([lib], db_path=db)
    _make_generator_fst(lib / "Generators" / "Sytrus" / "C.fst", state=b"\x03" * 64, name="C")
    patch_mine.index_patches([lib], db_path=db)
    by_name = {r["name"]: r["id"] for r in patch_mine.search_patches("", db_path=db)["results"]}
    assert by_name["A"] == 1
    assert by_name["C"] == 3, f"Pruned id=2 must NEVER be recycled; got {by_name}"
    assert f1.is_file()

    # 2) _validate_refs must invoke path_guard BEFORE _resolve_reference (no stat on blocked paths!).
    resolved_calls: list[str] = []
    real_resolve = patch_mine._resolve_reference

    def _spy_resolve(raw: str, base_dir: Path) -> Path | None:
        resolved_calls.append(raw)
        return real_resolve(raw, base_dir)

    monkeypatch.setattr(patch_mine, "_resolve_reference", _spy_resolve)
    blocked_sample = str(Path.home() / ".ssh" / "id_rsa")
    item = {"name": "Sneaky", "plugin": "Sampler", "sample_path": blocked_sample, "ev213": b""}
    warnings: list[str] = []
    patch_mine._validate_refs(item, tmp_path, warnings)
    assert resolved_calls == [], "_resolve_reference/stat must NOT run on path_guard-blocked sample_path!"
    assert item["sample_path_resolved"] is None
    assert any("path_guard" in w for w in warnings)


def test_l1_36_patch_mine_transient_oserror_retains_stale_and_retries(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path,
) -> None:
    db = tmp_path / "retry_mine.sqlite3"
    lib = tmp_path / "lib"
    fst = _make_generator_fst(lib / "Generators" / "Sytrus" / "Pad.fst", state=b"\x10" * 64, name="PadV1")

    r1 = patch_mine.index_patches([lib], db_path=db)
    assert r1["indexed"] == 1 and r1["errors"] == 0

    # Update preset on disk with new size & mtime.
    _make_generator_fst(fst, state=b"\x20" * 96, name="PadV2")
    new_st = fst.stat()

    # Simulate transient PermissionError during harvest_file on scan 2.
    real_harvest = patch_mine.harvest_file

    def _transient_fail(path: str | Path) -> dict[str, Any]:
        if Path(path).resolve() == fst.resolve():
            raise PermissionError("file locked by FL Studio")
        return real_harvest(path)

    monkeypatch.setattr(patch_mine, "harvest_file", _transient_fail)
    r2 = patch_mine.index_patches([lib], db_path=db)
    assert r2["errors"] == 1 and r2["indexed"] == 0

    # Verify files table retained status='stale' and did NOT stamp the new (mtime_ns, size)!
    conn = sqlite3.connect(str(db))
    row = conn.execute("SELECT mtime_ns, size, status FROM files WHERE path = ?", (str(fst.resolve()),)).fetchone()
    conn.close()
    assert row is not None
    assert row[2] == "stale"
    assert (row[0], row[1]) != (new_st.st_mtime_ns, new_st.st_size)

    # Next healthy scan automatically retries and indexes PadV2!
    monkeypatch.undo()
    r3 = patch_mine.index_patches([lib], db_path=db)
    assert r3["indexed"] == 1 and r3["unchanged"] == 0 and r3["errors"] == 0
    hits = patch_mine.search_patches("PadV2", db_path=db)["results"]
    assert len(hits) == 1 and hits[0]["name"] == "PadV2"
