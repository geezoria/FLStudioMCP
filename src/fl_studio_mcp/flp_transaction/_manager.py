"""Transaction manager (`FlpTransactionManager`), durable pending-tx rehydration,
and `default_manager` factory for `fl_studio_mcp.flp_transaction`."""

from __future__ import annotations

import copy
import datetime as _dt
import logging
import math
import re
import tempfile
import threading
import uuid
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import Any

from .. import flp_builder as _fb
from . import _compiler, _persistence
from ._persistence import _Transaction, _pkg

log = logging.getLogger(__name__)


class FlpTransactionManager:
    """Batched, race-guarded `.flp` edits with an append-only version history.

    Pending transactions are kept in memory (with a snapshot of the base file), so
    they last as long as the server process. Thread-safe within a process; a lock
    file guards each version store against other processes.
    """

    def __init__(
        self,
        *,
        lock_timeout_sec: float = 10.0,
        state_dir: Path | None = None,
        persist_pending: bool = False,
    ) -> None:
        self._txs: dict[str, _Transaction] = {}
        self._deferred_rows: dict[str, dict[str, Any]] = {}
        self._lock = threading.RLock()
        self._lock_timeout = lock_timeout_sec
        self._state_dir = Path(state_dir).expanduser() if state_dir is not None else None
        self._persist_pending = bool(persist_pending)
        self._load_failed = False
        if self._persist_pending and _pkg().state_store.is_persistence_enabled():
            self._load_pending()

    # -- pending-transaction persistence -----------------------------------

    def _recover_failed_load_locked(self) -> bool:
        """Retry reading persisted transactions after a startup I/O error. Caller holds ``self._lock``."""
        pkg = _pkg()
        status, data = _persistence._load_pending_state_status(self._state_dir)
        if status == "io_error":
            return False
        self._load_failed = False
        if status == "ok" and isinstance(data, dict) and isinstance(data.get("transactions"), list):
            now = pkg.time.time()
            known_ids: list[str] = []
            for row in data["transactions"]:
                if not isinstance(row, dict):
                    continue
                row_id = row.get("tx_id")
                if not isinstance(row_id, str) or not row_id.strip() or row_id in self._txs:
                    continue
                outcome, tx = self._rehydrate_pending_tx(row, now=now)
                if outcome == "ok" and tx is not None:
                    if len(self._txs) < pkg.MAX_PENDING_TRANSACTIONS:
                        self._txs[tx.tx_id] = tx
                        known_ids.append(tx.tx_id)
                elif outcome == "defer":
                    self._deferred_rows.setdefault(row_id, copy.deepcopy(row))
                    known_ids.append(row_id)
                else:
                    known_ids.append(row_id)
            _persistence._record_known_tx_ids(self, known_ids)
        return True

    def _persist_pending_locked(self) -> None:
        """Persist pending transaction metadata to `state_store`. Caller holds `self._lock`."""
        if not self._persist_pending or not _pkg().state_store.is_persistence_enabled():
            return
        if self._load_failed and not self._recover_failed_load_locked():
            log.warning("Not saving transactions state: existing file still cannot be read; refusing to overwrite")
            return
        _persistence._save_pending_state(self._txs, self._deferred_rows, state_dir=self._state_dir, mgr=self)

    def _rehydrate_pending_tx(self, row: dict[str, Any], *, now: float) -> tuple[str, _Transaction | None]:
        """Rehydrate one persisted row. Returns ``('ok', tx)``, ``('defer', None)``, or ``('drop', None)``."""
        pkg = _pkg()
        header = _persistence._parse_persisted_tx_header(row, now=now)
        if header is None:
            return "drop", None
        tx_id, raw_path, base_sha256, created_at, beats_per_bar = header

        try:
            guarded = pkg.path_guard.guard_path(
                raw_path,
                mode="write",
                purpose="FLP transaction",
                allow_missing=False,
            )
        except ValueError as exc:
            if str(exc).startswith("FLP transaction path not found:"):
                return "drop", None
            log.debug("Deferring persisted transaction %s blocked by path_guard: %s", tx_id, exc)
            return "defer", None
        except FileNotFoundError:
            return "drop", None
        except OSError as exc:
            log.debug("Deferring persisted transaction %s due to transient stat error on %s: %s", tx_id, raw_path, exc)
            return "defer", None

        try:
            p = pkg._project_file(guarded)
        except ValueError:
            return "drop", None
        try:
            if not p.is_file():
                return "drop", None
            st = p.stat()
            if st.st_size > pkg.flp_parser._MAX_BYTES:
                return "drop", None
            data = p.read_bytes()
        except FileNotFoundError:
            return "drop", None
        except OSError as exc:
            log.debug("Deferring persisted transaction %s due to transient read error on %s: %s", tx_id, p, exc)
            return "defer", None
        if pkg._sha256_bytes(data) != base_sha256:
            log.debug("Skipping persisted transaction %s: %s changed on disk", tx_id, p)
            return "drop", None

        bv_raw = row.get("base_version")
        base_version: tuple[int, ...] | None = None
        if isinstance(bv_raw, list) and all(isinstance(v, int) and not isinstance(v, bool) for v in bv_raw):
            base_version = tuple(bv_raw) or None

        ops_outcome, clean_ops = pkg._rehydrate_ops(
            row.get("ops"),
            beats_per_bar=beats_per_bar,
            base_version=base_version,
        )
        if ops_outcome != "ok":
            return ops_outcome, None

        created_raw = row.get("created")
        if isinstance(created_raw, str) and created_raw.strip():
            created = created_raw
        else:
            created = _dt.datetime.fromtimestamp(created_at, tz=_dt.timezone.utc).isoformat(timespec="seconds")
        mtime_raw = row.get("base_mtime_ns")
        base_mtime_ns = (
            int(mtime_raw)
            if isinstance(mtime_raw, int) and not isinstance(mtime_raw, bool)
            else st.st_mtime_ns
        )
        return "ok", _Transaction(
            tx_id=tx_id, path=p, label=str(row.get("label") or ""),
            base_sha256=base_sha256, base_mtime_ns=base_mtime_ns, base_bytes=data,
            beats_per_bar=beats_per_bar, created=created, created_at=created_at,
            base_version=base_version, ops=clean_ops,
        )

    def _load_pending(self) -> None:
        pkg = _pkg()
        status, data = _persistence._load_pending_state_status(self._state_dir)
        if status == "io_error":
            self._load_failed = True
            return
        self._load_failed = False
        if status != "ok" or not isinstance(data, dict):
            return
        raw_txs = data.get("transactions")
        if not isinstance(raw_txs, list):
            return
        now = pkg.time.time()
        loaded: dict[str, _Transaction] = {}
        deferred: dict[str, dict[str, Any]] = {}
        known_ids: list[str] = []
        dropped = False
        for row in raw_txs:
            if not isinstance(row, dict):
                dropped = True
                continue
            row_id = row.get("tx_id")
            outcome, tx = self._rehydrate_pending_tx(row, now=now)
            if outcome == "ok" and tx is not None:
                if tx.tx_id in loaded or len(loaded) < pkg.MAX_PENDING_TRANSACTIONS:
                    loaded[tx.tx_id] = tx
                    known_ids.append(tx.tx_id)
                # Overflow valid rows stay unmanaged so later saves preserve peer transactions on disk.
            elif outcome == "defer":
                if isinstance(row_id, str) and row_id.strip():
                    deferred[row_id] = copy.deepcopy(row)
                    known_ids.append(row_id)
            else:
                dropped = True
                if isinstance(row_id, str) and row_id.strip():
                    known_ids.append(row_id)
        with self._lock:
            self._txs.update(loaded)
            self._deferred_rows.update(deferred)
            _persistence._record_known_tx_ids(self, known_ids)
            if dropped:
                self._persist_pending_locked()

    # -- store helpers -----------------------------------------------------

    def _store_lock(self, root: Path) -> Iterator[None]:
        return _persistence._store_lock(root, self._lock_timeout)

    _safe_archived_path = staticmethod(_persistence._safe_archived_path)
    _load_manifest = staticmethod(_persistence._load_manifest)
    _save_manifest = staticmethod(_persistence._save_manifest)
    _find_by_sha = staticmethod(_persistence._find_by_sha)
    _find_version = staticmethod(_persistence._find_version)
    @staticmethod
    def _run_reopen(reopen_fn: Callable[[str], Any] | None, path: Path) -> tuple[bool | None, str, bool]:
        return _pkg()._run_reopen(reopen_fn, path)

    @staticmethod
    def _fl_has_unsaved_changes(check_changed_fn: Callable[[], Any] | None) -> tuple[bool, str | None]:
        return _pkg()._fl_has_unsaved_changes(check_changed_fn)

    def _archive(
        self,
        root: Path,
        manifest: dict[str, Any],
        data: bytes,
        *,
        kind: str,
        parent: str | None,
        label: str = "",
        tx_id: str | None = None,
        ops: list[str] | None = None,
    ) -> dict[str, Any]:
        return _persistence._archive_version(
            root, manifest, data, kind=kind, parent=parent, label=label, tx_id=tx_id, ops=ops,
        )

    def _ensure_archived(self, root: Path, manifest: dict[str, Any], data: bytes, *, kind: str) -> dict[str, Any]:
        found = self._find_by_sha(manifest, _pkg()._sha256_bytes(data))
        if found is not None and self._heal_archived(root, found, data):
            return found
        if not manifest["versions"]:
            kind = "base"
        return self._archive(root, manifest, data, kind=kind, parent=manifest.get("head"))

    @classmethod
    def _heal_archived(cls, root: Path, entry: dict[str, Any], data: bytes) -> bool:
        return _persistence._heal_archived(root, entry, data)

    @classmethod
    def _read_archived(cls, root: Path, entry: dict[str, Any]) -> bytes:
        return _persistence._read_archived(root, entry)

    @classmethod
    def _reconcile_pending(cls, root: Path, manifest: dict[str, Any], project: Path) -> list[dict[str, Any]]:
        return _persistence._reconcile_pending(root, manifest, project)

    def _check_concurrent_edit(
        self,
        path: Path,
        expected_sha: str,
        check_changed_fn: Callable[[], Any] | None,
    ) -> tuple[bool, str | None]:
        abort, reason = self._fl_has_unsaved_changes(check_changed_fn)
        if not abort:
            try:
                if _pkg()._sha256_file(path) != expected_sha:
                    return True, "project_changed_on_disk"
            except OSError:
                return True, "project_missing"
        return abort, reason

    def _get_tx(self, tx_id: str) -> _Transaction:
        tx = self._txs.get(tx_id)
        if tx is None:
            raise ValueError(f"Unknown or finished transaction {tx_id!r}")
        return tx

    def _compile(self, tx: _Transaction, workdir: Path) -> tuple[bytes, dict[str, Any], Path, Path]:
        pkg = _pkg()
        clock_scale = _fb.fl_clock_scale(tx.base_bytes)
        has_mixer_tracks = any(entry.get("op") == "set_mixer_tracks" for entry in tx.ops)
        if not has_mixer_tracks and abs(clock_scale - 1.0) < 1e-9:
            data, built, base, staged = pkg.compile_transaction(tx, workdir)
        else:
            data, built, base, staged = _fb.compile_tx_with_extensions(tx, workdir, tx_pkg=pkg)
        if any(entry.get("op") == "add_markers" for entry in tx.ops):
            from ..song_arranger import _maybe_strip_stale_loop_marker

            stripped = _maybe_strip_stale_loop_marker(tx.ops, data)
            if stripped != data:
                data = stripped
                staged.write_bytes(data)
                info = pkg.flp_parser._inspect(data)
                built = {**built, "bytes": len(data), "verified": pkg.flp_builder.verified_summary(info)}
        return data, built, base, staged

    # -- public API --------------------------------------------------------

    def begin(
        self,
        project_path: str | Path,
        *,
        label: str = "",
        beats_per_bar: float | None = None,
    ) -> dict[str, Any]:
        """Start a transaction on a saved project and snapshot its current bytes."""
        pkg = _pkg()
        p = pkg._project_file(project_path)
        if not p.is_file():
            raise ValueError(f"Project file not found: {p}")
        if beats_per_bar is not None and (
            isinstance(beats_per_bar, bool)
            or not isinstance(beats_per_bar, (int, float))
            or not math.isfinite(beats_per_bar)
            or not 0.25 <= float(beats_per_bar) <= 32.0
        ):
            raise ValueError("beats_per_bar must be between 0.25 and 32")
        st = p.stat()
        if st.st_size > pkg.flp_parser._MAX_BYTES:
            raise ValueError("Project exceeds the 256 MiB FLP limit")
        data = p.read_bytes()
        info = pkg.flp_parser._inspect(data)
        if not info.get("ok"):
            raise ValueError(f"Project can't be parsed as an FLP: {info.get('error')}")
        eff_bpb = _fb.derive_beats_per_bar(info, default=4.0) if beats_per_bar is None else float(beats_per_bar)
        ver_nums = tuple(int(v) for v in re.findall(r"\d+", info.get("fl_version") or "")[:3])
        base_version = ver_nums or None
        with self._lock:
            if len(self._txs) >= pkg.MAX_PENDING_TRANSACTIONS:
                raise ValueError(
                    f"Too many open transactions ({pkg.MAX_PENDING_TRANSACTIONS}); commit or abort some first"
                )
            tx = _Transaction(
                tx_id=uuid.uuid4().hex[:12], path=p, label=str(label or ""),
                base_sha256=pkg._sha256_bytes(data), base_mtime_ns=st.st_mtime_ns,
                base_bytes=data, beats_per_bar=eff_bpb, created=pkg._now_iso(),
                base_version=base_version,
            )
            self._txs[tx.tx_id] = tx
            self._persist_pending_locked()
        out: dict[str, Any] = {
            "ok": True, "tx_id": tx.tx_id, "path": str(p), "label": tx.label,
            "beats_per_bar": tx.beats_per_bar, "base_sha256": tx.base_sha256,
            "base_mtime_ns": tx.base_mtime_ns, "store": str(pkg.store_dir(p)),
            "supported_ops": list(pkg.SUPPORTED_OPS),
        }
        if _persistence._is_file_read_only(p):
            out["read_only_warning"] = _persistence._read_only_hint(p)
        return out

    def queue(self, tx_id: str, op: str, **payload: Any) -> dict[str, Any]:
        """Record one structural op. Validates its shape; touches no file."""
        pkg = _pkg()
        with self._lock:
            tx = self._get_tx(tx_id)
            if len(tx.ops) >= pkg.MAX_OPS_PER_TRANSACTION:
                raise ValueError(f"A transaction holds at most {pkg.MAX_OPS_PER_TRANSACTION} ops")
            clean = pkg._validate_op(op, payload, beats_per_bar=tx.beats_per_bar, target_version=tx.base_version)
            tx.ops.append({"op": op, "payload": clean})
            self._persist_pending_locked()
            return {"ok": True, "tx_id": tx_id, "op": op, "queued": len(tx.ops)}

    def summary(self, tx_id: str) -> dict[str, Any]:
        """Thread-safe snapshot of a pending transaction's metadata and queued op counts."""
        with self._lock:
            tx = self._get_tx(tx_id)
            counts, op_names = _pkg()._summarize_ops(tx.ops)
            path = tx.path
            out: dict[str, Any] = {
                "ok": True, "tx_id": tx.tx_id, "path": str(path), "project_path": str(path),
                "label": tx.label, "created": tx.created, "beats_per_bar": tx.beats_per_bar,
                "base_sha256": tx.base_sha256, "op_count": len(op_names),
                "ops": counts, "op_sequence": op_names,
            }
        try:
            out["current_head"] = self.list_versions(path).get("head")
        except Exception:  # noqa: BLE001 - version history is informational here
            pass
        return out

    def abort(self, tx_id: str) -> dict[str, Any]:
        """Drop a pending transaction without touching any file."""
        with self._lock:
            tx = self._txs.pop(tx_id, None)
            if tx is not None:
                self._persist_pending_locked()
        if tx is None:
            raise ValueError(f"Unknown or finished transaction {tx_id!r}")
        return {"ok": True, "tx_id": tx_id, "discarded_ops": len(tx.ops)}

    def pending(self) -> list[dict[str, Any]]:
        with self._lock:
            return [
                {"tx_id": t.tx_id, "path": str(t.path), "label": t.label, "ops": [o["op"] for o in t.ops], "created": t.created}
                for t in self._txs.values()
            ]

    def preview(self, tx_id: str, *, verbose_diff: bool = False) -> dict[str, Any]:
        """Compile the queue in a temp folder, verify it and diff it. Never writes the project."""
        with self._lock:
            tx = self._get_tx(tx_id)
            res = _pkg().preview_transaction(tx, compile_fn=self._compile)
        if not verbose_diff and isinstance(res, dict) and isinstance(res.get("diff"), dict):
            from ..flp_writer._diff import _compact_tx_diff

            res = {**res, "diff": _compact_tx_diff(res["diff"])}
        return res

    def commit(
        self,
        tx_id: str,
        *,
        check_changed_fn: Callable[[], Any] | None = None,
        reopen_fn: Callable[[str], Any] | None = None,
        allow_inplace_update: bool = True,
        verbose_diff: bool = False,
    ) -> dict[str, Any]:
        """Apply the transaction, archiving the old and new versions.

        Refuses with `error="concurrent_edit"` when `check_changed_fn()` reports unsaved
        changes in FL (keeping the transaction open so the user can save/resolve and retry
        or abort) or when the file on disk no longer matches `begin()`'s snapshot.
        """
        pkg = _pkg()
        with self._lock:
            tx = self._get_tx(tx_id)
            if allow_inplace_update and _persistence._is_file_read_only(tx.path):
                return {
                    "ok": False, "error": "read_only_file", "tx_id": tx_id,
                    "tx_open": True, "path": str(tx.path), "hint": _persistence._read_only_hint(tx.path),
                }
            abort, reason = self._check_concurrent_edit(tx.path, tx.base_sha256, check_changed_fn)
            if abort:
                stale_disk = reason in ("project_changed_on_disk", "project_missing")
                if stale_disk:
                    self._txs.pop(tx_id, None)
                    self._persist_pending_locked()
                return {
                    "ok": False,
                    "error": "concurrent_edit",
                    "reason": reason,
                    "tx_id": tx_id,
                    "tx_open": not stale_disk,
                    "path": str(tx.path),
                    "hint": (
                        "The project changed on disk after the transaction began, so nothing was written. "
                        "Save your work in FL Studio, then begin a new transaction and queue the edits again."
                        if stale_disk
                        else "FL Studio has unsaved changes (or could not confirm saved state), so nothing was written. "
                        "The transaction is still open: resolve in FL Studio and retry commit(), or abort()."
                    ),
                }

            with tempfile.TemporaryDirectory(prefix="flmcp-tx-commit-") as td:
                new_bytes, built, _base, _staged = self._compile(tx, Path(td))
            if pkg.flp_parser._inspect(new_bytes).get("ok") is not True:  # belt and braces
                raise ValueError("Staged project failed round-trip verification")

            failure, state = _compiler._commit_to_store(
                self,
                tx,
                new_bytes,
                built,
                check_changed_fn=check_changed_fn,
                allow_inplace_update=allow_inplace_update,
            )
            if failure is not None:
                return failure

        out_path = state["out_path"]
        base_entry = state["base_entry"]
        new_entry = state["new_entry"]
        archive_path = state["archive_path"]
        diff = state["diff"]
        if not verbose_diff and isinstance(diff, dict) and diff.get("ok") is not False:
            from ..flp_writer._diff import _compact_tx_diff

            diff = _compact_tx_diff(diff)
        warnings = state["warnings"]
        recovered = state["recovered"]
        reloaded, reload_note, reload_requested = self._run_reopen(reopen_fn, out_path)
        out: dict[str, Any] = {
            "ok": True, "tx_id": tx_id, "version_id": new_entry["id"],
            "parent_version_id": base_entry["id"], "path": str(out_path),
            "inplace": bool(allow_inplace_update), "archive_path": str(archive_path),
            "verified": built["verified"], "diff": diff, "reloaded": reloaded,
            "reload_requested": reload_requested, "reload_note": reload_note,
        }
        if warnings:
            out["warnings"] = warnings
        if recovered:
            out["recovered_pending"] = recovered
        return out

    def list_versions(self, project_path: str | Path) -> dict[str, Any]:
        """Every archived version (oldest first), the head, and which one the file matches now."""
        return _persistence._list_versions_in_store(self, project_path)

    def diff_versions(self, project_path: str | Path, version_a: str | int, version_b: str | int) -> dict[str, Any]:
        """Structural diff between two archived versions (`'v0002'`, `2`, `'head'` or `'current'`)."""
        return _compiler._diff_versions_in_store(self, project_path, version_a, version_b)

    def rollback(
        self,
        project_path: str | Path,
        version_id: str | int,
        *,
        check_changed_fn: Callable[[], Any] | None = None,
        reopen_fn: Callable[[str], Any] | None = None,
    ) -> dict[str, Any]:
        """Restore an archived version. The current file is archived first if no version
        holds it, and the rollback is logged, so rolling back can itself be undone."""
        pkg = _pkg()
        p = pkg._project_file(project_path)
        if not p.is_file():
            raise ValueError(f"Project file not found: {p}")
        root = pkg.store_dir(p)
        if not (root / pkg.MANIFEST_NAME).is_file():
            raise ValueError(f"No version history for {p}")
        abort, reason = self._fl_has_unsaved_changes(check_changed_fn)
        if abort:
            return {
                "ok": False,
                "error": "concurrent_edit",
                "reason": reason,
                "path": str(p),
                "hint": "FL Studio has unsaved changes. Save (or discard) them first, then roll back.",
            }
        with self._lock, self._store_lock(root):
            manifest = self._load_manifest(root, p)
            recovered = self._reconcile_pending(root, manifest, p)
            if recovered:  # settle an interrupted commit first, so `current` is classified correctly
                self._save_manifest(root, manifest)
            target = self._find_version(manifest, version_id)
            restored = self._read_archived(root, target)
            current_bytes = p.read_bytes()
            current_sha = pkg._sha256_bytes(current_bytes)
            existing = self._find_by_sha(manifest, current_sha)
            if existing is not None and not self._heal_archived(root, existing, current_bytes):
                existing = None  # its archive can't be trusted: keep the current state as a new version
            archived_current = None
            if existing is None:
                existing = self._archive(
                    root,
                    manifest,
                    current_bytes,
                    kind="pre_rollback",
                    parent=manifest.get("head"),
                    label=f"State before rollback to {target['id']}",
                )
                archived_current = existing["id"]
            previous = existing["id"]
            if current_sha != target["sha256"]:
                abort_now, reason_now = self._check_concurrent_edit(p, current_sha, check_changed_fn)
                if abort_now:
                    self._save_manifest(root, manifest)
                    return {
                        "ok": False,
                        "error": "concurrent_edit",
                        "reason": reason_now,
                        "path": str(p),
                        "hint": "The project changed during the rollback; nothing was restored.",
                    }
                try:
                    pkg._atomic_write_bytes(p, restored)
                except OSError as exc:
                    self._save_manifest(root, manifest)
                    return {
                        "ok": False,
                        "error": "target_write_failed",
                        "detail": str(exc),
                        "path": str(p),
                        "version_id": target["id"],
                        "archived_current_as": archived_current,
                        "hint": "The project file couldn't be replaced (is it locked?). Retry once writable.",
                    }
            manifest["head"] = target["id"]
            manifest["events"].append(
                {
                    "type": "rollback",
                    "from": previous,
                    "to": target["id"],
                    "ts": pkg._now_iso(),
                    "archived_current": archived_current,
                }
            )
            self._save_manifest(root, manifest)
        reloaded, reload_note, reload_requested = self._run_reopen(reopen_fn, p)
        out: dict[str, Any] = {
            "ok": True,
            "path": str(p),
            "version_id": target["id"],
            "previous_version_id": previous,
            "archived_current_as": archived_current,
            "archive_path": str(self._safe_archived_path(root, target.get("file"))),
            "reloaded": reloaded,
            "reload_requested": reload_requested,
            "reload_note": reload_note,
            "undo_hint": f"Roll back to {previous} to undo this rollback.",
        }
        if recovered:
            out["recovered_pending"] = recovered
        return out


def default_manager(
    *,
    state_dir: Path | None = None,
    persist_pending: bool | None = None,
    lock_timeout_sec: float = 10.0,
) -> FlpTransactionManager:
    """Create a transaction manager configured for durable pending-transaction persistence."""
    pkg = _pkg()
    persist = pkg.state_store.is_persistence_enabled() if persist_pending is None else bool(persist_pending)
    return pkg.FlpTransactionManager(
        lock_timeout_sec=lock_timeout_sec,
        state_dir=state_dir,
        persist_pending=persist,
    )
