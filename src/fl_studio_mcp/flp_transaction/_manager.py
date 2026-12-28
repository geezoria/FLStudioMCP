"""Transaction manager (`FlpTransactionManager`), durable pending-tx rehydration,
and `default_manager` factory for `fl_studio_mcp.flp_transaction`."""

from __future__ import annotations

import contextlib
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
from . import _compiler, _ops, _persistence
from ._persistence import _Transaction, _pkg

log = logging.getLogger(__name__)


def _count_bar1_timesig_markers(data: bytes) -> int:
    """Count arrangement-0 bar-1 markers carrying time-signature flags/events (ev 148 0x08, 33, 34)."""
    from ..flp_writer._events import _MARKER_GROUP_BOUNDARY, _PATTERN_CONTEXT_END

    if len(data) < 22 or data[:4] != b"FLhd" or data[14:18] != b"FLdt":
        return 0
    events = list(_pkg().flp_parser._iter_raw_events(memoryview(data)[22:]))
    cur_arr: int | None = None if any(k == 99 for k, _, _ in events) else 0
    in_pattern, group_open, groups = False, False, []
    for i, (key, payload, _raw) in enumerate(events):
        if group_open:
            if key not in _MARKER_GROUP_BOUNDARY:
                groups[-1] = (groups[-1][0], i + 1)
                continue
            group_open = False
        if key == 99:
            cur_arr, in_pattern = int.from_bytes(payload, "little"), False
            continue
        if key == 65:
            in_pattern = True
        elif key in _PATTERN_CONTEXT_END:
            in_pattern = False
        if cur_arr == 0 and key in (103, 204, 236):
            cur_arr = None
        if cur_arr == 0 and key == 148 and not in_pattern:
            groups.append((i, i + 1))
            group_open = True
    return sum(
        1 for start, end in groups
        if (int.from_bytes(events[start][1], "little") & 0x00FFFFFF) == 0
        and ((int.from_bytes(events[start][1], "little") >> 24) == 8
             or any(events[j][0] in (33, 34) for j in range(start + 1, end)))
    )


def _is_odd_meter_project(data: bytes, beats_per_bar: float) -> bool:
    if abs(_fb.fl_clock_scale(data) - 1.0) > 1e-9 or abs(beats_per_bar - 4.0) > 1e-9:
        return True
    info = _pkg().flp_parser._inspect(data)
    return bool(info.get("ok") and abs(_fb.derive_beats_per_bar(info, default=4.0) - 4.0) > 1e-9)


class FlpTransactionManager:
    """Batched, race-guarded `.flp` edits with an append-only version history."""

    def __init__(
        self, *, lock_timeout_sec: float = 10.0, state_dir: Path | None = None, persist_pending: bool = False,
    ) -> None:
        self._txs: dict[str, _Transaction] = {}
        self._deferred_rows: dict[str, dict[str, Any]] = {}
        self._lock = threading.RLock()
        self._lock_timeout = lock_timeout_sec
        self._state_dir = Path(state_dir).expanduser() if state_dir is not None else None
        self._persist_pending = bool(persist_pending)
        self._load_failed = False
        if self._persist_pending and _pkg().state_store.is_persistence_enabled():
            with self._lock:
                self._sync_pending_from_disk_locked(initial=True)

    def _safe_rehydrate_row(self, row: Any, *, now: float) -> tuple[str, _Transaction | None]:
        if not isinstance(row, dict):
            return "drop", None
        try:
            return self._rehydrate_pending_tx(row, now=now)
        except Exception as exc:  # noqa: BLE001 - isolate single corrupt persisted row
            log.warning("Isolating corrupt persisted transaction row %r: %s", row.get("tx_id"), exc)
            return "drop", None

    def _sync_pending_from_disk_locked(self, *, initial: bool = False) -> bool:
        if not self._persist_pending or not _pkg().state_store.is_persistence_enabled():
            return not self._load_failed
        pkg = _pkg()
        status, data = _persistence._load_pending_state_status(self._state_dir)
        if status == "io_error":
            self._load_failed = True
            return False
        self._load_failed = False
        if status != "ok" or not isinstance(data, dict) or not isinstance(data.get("transactions"), list):
            return True
        deleted_set = {tid for tid in (data.get("deleted_ids") or ()) if isinstance(tid, str) and tid.strip()}
        for tid in deleted_set:
            self._txs.pop(tid, None)
            self._deferred_rows.pop(tid, None)
        now, known_ids, dropped = pkg.time.time(), [], False
        for row in data["transactions"]:
            if not isinstance(row, dict):
                dropped = True
                continue
            row_id = row.get("tx_id")
            if not isinstance(row_id, str) or not row_id.strip() or row_id in deleted_set:
                dropped = True
                continue
            cur = self._txs.get(row_id)
            if cur is not None and _persistence._row_revision(row) <= (cur.revision, len(cur.ops)):
                d_ids = {_ops._op_identity(o, i) for i, o in enumerate(row.get("ops") or ()) if isinstance(o, dict)}
                if d_ids.issubset({_ops._op_identity(o, i) for i, o in enumerate(cur.ops)}):
                    known_ids.append(row_id)
                    continue
            outcome, tx = self._safe_rehydrate_row(row, now=now)
            if outcome == "ok" and tx is not None:
                if tx.tx_id in self._txs or len(self._txs) < pkg.MAX_PENDING_TRANSACTIONS:
                    self._txs[tx.tx_id] = tx
                    self._deferred_rows.pop(tx.tx_id, None)
                    known_ids.append(tx.tx_id)
            elif outcome == "defer":
                self._deferred_rows[row_id] = copy.deepcopy(row)
                known_ids.append(row_id)
            else:
                dropped = True
                known_ids.append(row_id)
        _persistence._record_known_tx_ids(self, known_ids, deleted_ids=deleted_set)
        if initial and dropped:
            self._persist_pending_locked()
        return True

    def _recover_failed_load_locked(self) -> bool:
        return True if not self._load_failed else self._sync_pending_from_disk_locked()

    def _persist_pending_locked(
        self, *, touched_tx_id: str | None = None, is_new_tx: bool = False,
        deleted_tx_ids: set[str] | frozenset[str] | None = None,
    ) -> dict[str, Any]:
        if not self._persist_pending or not _pkg().state_store.is_persistence_enabled():
            return {"deleted_touched": False, "merged_touched": None}
        if self._load_failed and not self._recover_failed_load_locked():
            log.warning("Not saving transactions state: existing file still cannot be read; refusing to overwrite")
            return {"deleted_touched": False, "merged_touched": None}
        return _persistence._save_pending_state(
            self._txs, self._deferred_rows, state_dir=self._state_dir,
            deleted_tx_ids=deleted_tx_ids, touched_tx_id=touched_tx_id, is_new_tx=is_new_tx, mgr=self,
        )

    def _rehydrate_pending_tx(self, row: dict[str, Any], *, now: float) -> tuple[str, _Transaction | None]:
        """Rehydrate one persisted row. Returns ``('ok', tx)``, ``('defer', None)``, or ``('drop', None)``."""
        pkg = _pkg()
        header = _persistence._parse_persisted_tx_header(row, now=now)
        if header is None:
            return "drop", None
        tx_id, raw_path, base_sha256, created_at, beats_per_bar = header

        try:
            guarded = pkg.path_guard.guard_path(raw_path, mode="write", purpose="FLP transaction", allow_missing=False)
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
        base_version = tuple(bv_raw) or None if isinstance(bv_raw, list) and all(isinstance(v, int) and not isinstance(v, bool) for v in bv_raw) else None
        ops_outcome, clean_ops = pkg._rehydrate_ops(row.get("ops"), beats_per_bar=beats_per_bar, base_version=base_version)
        if ops_outcome != "ok":
            return ops_outcome, None

        created_raw = row.get("created")
        if isinstance(created_raw, str) and created_raw.strip():
            created = created_raw
        else:
            try:
                created = _dt.datetime.fromtimestamp(created_at, tz=_dt.timezone.utc).isoformat(timespec="seconds")
            except (OverflowError, OSError, ValueError):
                return "drop", None
        mtime_raw, rev_raw, csv_raw = row.get("base_mtime_ns"), row.get("revision"), row.get("clock_schema_version")
        base_mtime_ns = int(mtime_raw) if isinstance(mtime_raw, int) and not isinstance(mtime_raw, bool) else st.st_mtime_ns
        revision = int(rev_raw) if isinstance(rev_raw, int) and not isinstance(rev_raw, bool) and rev_raw >= 1 else max(1, len(clean_ops))
        clock_ver = int(csv_raw) if isinstance(csv_raw, int) and not isinstance(csv_raw, bool) and csv_raw >= 1 else 1
        needs_repreview = bool(
            clock_ver < _persistence.CLOCK_SCHEMA_VERSION
            and any(o.get("op") in _ops._BAR_BASED_OPS for o in clean_ops)
            and _is_odd_meter_project(data, beats_per_bar)
        )
        missing_assets = _ops._find_missing_op_assets(clean_ops)
        return "ok", _Transaction(
            tx_id=tx_id, path=p, label=str(row.get("label") or ""), base_sha256=base_sha256,
            base_mtime_ns=base_mtime_ns, base_bytes=data, beats_per_bar=beats_per_bar,
            created=created, created_at=created_at, base_version=base_version, ops=clean_ops,
            revision=revision, clock_schema_version=clock_ver, needs_repreview=needs_repreview,
            asset_missing=bool(missing_assets), missing_assets=missing_assets,
        )

    def _store_lock(self, root: Path) -> Iterator[None]:
        return _persistence._store_lock(root, self._lock_timeout)

    _safe_archived_path = staticmethod(_persistence._safe_archived_path)
    _load_manifest = staticmethod(_persistence._load_manifest)
    _find_by_sha = staticmethod(_persistence._find_by_sha)
    _find_version = staticmethod(_persistence._find_version)

    @staticmethod
    def _save_manifest(root: Path, manifest: dict[str, Any]) -> None:
        _persistence._save_manifest(root, manifest)

    @staticmethod
    def _run_reopen(reopen_fn: Callable[[str], Any] | None, path: Path) -> tuple[bool | None, str, bool]:
        return _pkg()._run_reopen(reopen_fn, path)

    @staticmethod
    def _fl_has_unsaved_changes(check_changed_fn: Callable[[], Any] | None) -> tuple[bool, str | None]:
        return _pkg()._fl_has_unsaved_changes(check_changed_fn)

    def _archive(
        self, root: Path, manifest: dict[str, Any], data: bytes, *, kind: str,
        parent: str | None, label: str = "", tx_id: str | None = None, ops: list[str] | None = None,
    ) -> dict[str, Any]:
        return _persistence._archive_version(root, manifest, data, kind=kind, parent=parent, label=label, tx_id=tx_id, ops=ops)

    def _ensure_archived(self, root: Path, manifest: dict[str, Any], data: bytes, *, kind: str) -> dict[str, Any]:
        found = self._find_by_sha(manifest, _pkg()._sha256_bytes(data))
        if found is not None and self._heal_archived(root, found, data):
            return found
        return self._archive(root, manifest, data, kind="base" if not manifest["versions"] else kind, parent=manifest.get("head"))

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
        self, path: Path, expected_sha: str, check_changed_fn: Callable[[], Any] | None,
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
        has_mixer_tracks = any(entry.get("op") == "set_mixer_tracks" for entry in tx.ops)
        if not has_mixer_tracks and abs(_fb.fl_clock_scale(tx.base_bytes) - 1.0) < 1e-9:
            data, built, base, staged = pkg.compile_transaction(tx, workdir)
        else:
            data, built, base, staged = _fb.compile_tx_with_extensions(tx, workdir, tx_pkg=pkg)
        if any(entry.get("op") == "add_markers" for entry in tx.ops):
            from ..song_arranger import _maybe_strip_stale_loop_marker

            before_ts_markers = _count_bar1_timesig_markers(data)
            stripped = _maybe_strip_stale_loop_marker(tx.ops, data)
            if stripped != data and _count_bar1_timesig_markers(stripped) >= before_ts_markers:
                data = stripped
                staged.write_bytes(data)
                built = {**built, "bytes": len(data), "verified": pkg.flp_builder.verified_summary(pkg.flp_parser._inspect(data))}
        return data, built, base, staged

    def begin(
        self, project_path: str | Path, *, label: str = "", beats_per_bar: float | None = None,
    ) -> dict[str, Any]:
        """Start a transaction on a saved project and snapshot its current bytes."""
        pkg = _pkg()
        p = pkg._project_file(project_path)
        if not p.is_file():
            raise ValueError(f"Project file not found: {p}")
        if beats_per_bar is not None and (
            isinstance(beats_per_bar, bool) or not isinstance(beats_per_bar, (int, float))
            or not math.isfinite(beats_per_bar) or not 0.25 <= float(beats_per_bar) <= 32.0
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
        with self._lock:
            if len(self._txs) >= pkg.MAX_PENDING_TRANSACTIONS:
                raise ValueError(f"Too many open transactions ({pkg.MAX_PENDING_TRANSACTIONS}); commit or abort some first")
            tx = _Transaction(
                tx_id=uuid.uuid4().hex[:12], path=p, label=str(label or ""),
                base_sha256=pkg._sha256_bytes(data), base_mtime_ns=st.st_mtime_ns,
                base_bytes=data, beats_per_bar=eff_bpb, created=pkg._now_iso(),
                base_version=ver_nums or None, revision=1, clock_schema_version=_persistence.CLOCK_SCHEMA_VERSION,
            )
            self._txs[tx.tx_id] = tx
            self._persist_pending_locked(touched_tx_id=tx.tx_id, is_new_tx=True)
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
            self._sync_pending_from_disk_locked()
            tx = self._get_tx(tx_id)
            if len(tx.ops) >= pkg.MAX_OPS_PER_TRANSACTION:
                raise ValueError(f"A transaction holds at most {pkg.MAX_OPS_PER_TRANSACTION} ops")
            clean = pkg._validate_op(op, payload, beats_per_bar=tx.beats_per_bar, target_version=tx.base_version)
            prev_csv = tx.clock_schema_version
            tx.ops.append({"op": op, "payload": clean, "op_id": uuid.uuid4().hex[:12]})
            tx.revision += 1
            if op in _ops._BAR_BASED_OPS and tx.clock_schema_version < _persistence.CLOCK_SCHEMA_VERSION:
                tx.clock_schema_version = _persistence.CLOCK_SCHEMA_VERSION
            try:
                res = self._persist_pending_locked(touched_tx_id=tx_id)
            except ValueError:
                tx.ops.pop()
                tx.revision -= 1
                tx.clock_schema_version = prev_csv
                self._sync_pending_from_disk_locked()
                raise
            if res.get("deleted_touched"):
                self._txs.pop(tx_id, None)
                raise ValueError(f"Unknown or finished transaction {tx_id!r}")
            merged_row = res.get("merged_touched")
            if isinstance(merged_row, dict) and merged_row.get("revision") != tx.revision:
                status_m, tx_m = self._safe_rehydrate_row(merged_row, now=pkg.time.time())
                if status_m == "ok" and tx_m is not None:
                    self._txs[tx_id] = tx = tx_m
            return {"ok": True, "tx_id": tx_id, "op": op, "queued": len(tx.ops)}

    def summary(self, tx_id: str, *, validate_for_commit: Callable[[], None] | None = None) -> dict[str, Any]:
        with self._lock:
            self._sync_pending_from_disk_locked()
            tx = self._get_tx(tx_id)
            if validate_for_commit is not None:
                validate_for_commit()
            counts, op_names = _pkg()._summarize_ops(tx.ops)
            path = tx.path
            out: dict[str, Any] = {
                "ok": True, "tx_id": tx.tx_id, "path": str(path), "project_path": str(path),
                "label": tx.label, "created": tx.created, "beats_per_bar": tx.beats_per_bar,
                "base_sha256": tx.base_sha256, "op_count": len(op_names),
                "ops": counts, "op_sequence": op_names, "clock_schema_version": tx.clock_schema_version,
            }
            if tx.asset_missing:
                out["asset_missing"], out["missing_assets"] = True, list(tx.missing_assets)
            if tx.needs_repreview:
                out["needs_repreview"] = True
        with contextlib.suppress(Exception):
            if validate_for_commit is None:
                out["current_head"] = self.list_versions(path).get("head")
            else:
                # Show the same projected head, but leave interrupted writes
                # pending on disk until the user actually approves the commit.
                root = _pkg().store_dir(path)
                manifest = self._load_manifest(root, path)
                _persistence._reconcile_pending(root, manifest, path, preview=True)
                out["current_head"] = manifest.get("head")
        return out

    def abort(self, tx_id: str) -> dict[str, Any]:
        with self._lock:
            self._sync_pending_from_disk_locked()
            tx = self._txs.pop(tx_id, None)
            if tx is not None:
                res = self._persist_pending_locked(deleted_tx_ids={tx_id})
                if res.get("already_deleted"):
                    tx = None
        if tx is None:
            raise ValueError(f"Unknown or finished transaction {tx_id!r}")
        return {"ok": True, "tx_id": tx_id, "discarded_ops": len(tx.ops)}

    def pending(self) -> list[dict[str, Any]]:
        with self._lock:
            self._sync_pending_from_disk_locked()
            rows: list[dict[str, Any]] = []
            for t in self._txs.values():
                row: dict[str, Any] = {"tx_id": t.tx_id, "path": str(t.path), "label": t.label, "ops": [o["op"] for o in t.ops], "created": t.created}
                if t.asset_missing:
                    row["asset_missing"], row["missing_assets"] = True, list(t.missing_assets)
                if t.needs_repreview:
                    row["needs_repreview"] = True
                rows.append(row)
            return rows

    def preview(self, tx_id: str, *, verbose_diff: bool = False) -> dict[str, Any]:
        with self._lock:
            self._sync_pending_from_disk_locked()
            tx = self._get_tx(tx_id)
            was_legacy = tx.needs_repreview
            res = _pkg().preview_transaction(tx, compile_fn=self._compile)
            tx.missing_assets = _ops._find_missing_op_assets(tx.ops)
            tx.asset_missing = bool(tx.missing_assets)
            if was_legacy:
                tx.needs_repreview = False
                tx.clock_schema_version = _persistence.CLOCK_SCHEMA_VERSION
                tx.revision += 1
                self._persist_pending_locked(touched_tx_id=tx_id)
                warn = (
                    "Legacy persisted transaction (clock_schema_version=1) with bar-based ops on an "
                    "odd-meter project was re-previewed under clock_schema_version=2; inspect the diff before committing."
                )
                warns = list(res.get("warnings") or [])
                if warn not in warns:
                    warns.append(warn)
                res = {**res, "warnings": warns, "clock_schema_upgraded": True}
        if not verbose_diff and isinstance(res, dict) and isinstance(res.get("diff"), dict):
            from ..flp_writer._diff import _compact_tx_diff

            res = {**res, "diff": _compact_tx_diff(res["diff"])}
        return res

    def commit(
        self, tx_id: str, *, check_changed_fn: Callable[[], Any] | None = None,
        reopen_fn: Callable[[str], Any] | None = None, allow_inplace_update: bool = True,
        verbose_diff: bool = False, expected_op_ids: tuple[str, ...] | None = None,
    ) -> dict[str, Any]:
        pkg = _pkg()
        with self._lock:
            self._sync_pending_from_disk_locked()
            tx = self._get_tx(tx_id)
            if expected_op_ids is not None and pkg._tx_op_ids(tx.ops) != expected_op_ids:
                return pkg._tx_modified_response(tx_id, tx.path, "transaction_modified")
            if tx.needs_repreview:
                return {"ok": False, "error": "repreview_required", "tx_id": tx_id, "tx_open": True, "path": str(tx.path),
                        "clock_schema_version": tx.clock_schema_version,
                        "hint": "Legacy clock schema v1 transaction with bar-based ops on an odd-meter project. Call preview() first to verify under clock schema v2, then retry commit()."}
            if allow_inplace_update and _persistence._is_file_read_only(tx.path):
                return {"ok": False, "error": "read_only_file", "tx_id": tx_id, "tx_open": True,
                        "path": str(tx.path), "hint": _persistence._read_only_hint(tx.path)}
            abort, reason = self._check_concurrent_edit(tx.path, tx.base_sha256, check_changed_fn)
            if abort:
                stale_disk = reason in ("project_changed_on_disk", "project_missing")
                if stale_disk:
                    self._txs.pop(tx_id, None)
                    self._persist_pending_locked(deleted_tx_ids={tx_id})
                hint = (
                    "The project changed on disk after the transaction began, so nothing was written. Save your work in FL Studio, then begin a new transaction and queue the edits again."
                    if stale_disk
                    else "FL Studio has unsaved changes (or could not confirm saved state), so nothing was written. The transaction is still open: resolve in FL Studio and retry commit(), or abort()."
                )
                return {"ok": False, "error": "concurrent_edit", "reason": reason, "tx_id": tx_id,
                        "tx_open": not stale_disk, "path": str(tx.path), "hint": hint}
            self._sync_pending_from_disk_locked()
            tx = self._get_tx(tx_id)
            compiled_op_ids = pkg._tx_op_ids(tx.ops)
            if expected_op_ids is not None and compiled_op_ids != expected_op_ids:
                return pkg._tx_modified_response(tx_id, tx.path, "transaction_modified")
            with tempfile.TemporaryDirectory(prefix="flmcp-tx-commit-") as td:
                new_bytes, built, _base, _staged = self._compile(tx, Path(td))
            if pkg.flp_parser._inspect(new_bytes).get("ok") is not True:
                raise ValueError("Staged project failed round-trip verification")
            failure, state = _compiler._commit_to_store(
                self, tx, new_bytes, built, check_changed_fn=check_changed_fn,
                allow_inplace_update=allow_inplace_update, compiled_op_ids=compiled_op_ids,
            )
            if failure is not None:
                return failure

        out_path, base_entry, new_entry = state["out_path"], state["base_entry"], state["new_entry"]
        diff = state["diff"]
        if not verbose_diff and isinstance(diff, dict) and diff.get("ok") is not False:
            from ..flp_writer._diff import _compact_tx_diff

            diff = _compact_tx_diff(diff)
        reloaded, reload_note, reload_requested = self._run_reopen(reopen_fn, out_path)
        out: dict[str, Any] = {
            "ok": True, "tx_id": tx_id, "version_id": new_entry["id"], "parent_version_id": base_entry["id"],
            "path": str(out_path), "inplace": bool(allow_inplace_update), "archive_path": str(state["archive_path"]),
            "verified": built["verified"], "diff": diff, "reloaded": reloaded,
            "reload_requested": reload_requested, "reload_note": reload_note,
        }
        if state["warnings"]:
            out["warnings"] = state["warnings"]
        if state["recovered"]:
            out["recovered_pending"] = state["recovered"]
        return out

    def list_versions(self, project_path: str | Path) -> dict[str, Any]:
        pkg = _pkg()
        p = pkg._project_file(project_path)
        root = pkg.store_dir(p)
        manifest = self._load_manifest(root, p)
        recovered: list[dict[str, Any]] = []
        if manifest.get("pending_rollback") or any(isinstance(v, dict) and v.get("pending") for v in manifest["versions"]):
            with self._lock, self._store_lock(root):
                manifest = self._load_manifest(root, p)
                recovered = self._reconcile_pending(root, manifest, p)
                if recovered:
                    with contextlib.suppress(OSError):
                        self._save_manifest(root, manifest)
        current = None
        if p.is_file():
            found = self._find_by_sha(manifest, pkg._sha256_file(p))
            current = found["id"] if found else None
        versions = [{**v, "path": str(self._safe_archived_path(root, v.get("file")))} for v in manifest["versions"]]
        out: dict[str, Any] = {
            "ok": True, "path": str(p), "store": str(root), "head": manifest.get("head"),
            "current_version_id": current, "current_is_unrecorded": p.is_file() and current is None and bool(versions),
            "versions": versions, "events": manifest.get("events", []),
        }
        if recovered:
            out["recovered_pending"] = recovered
        return out

    def diff_versions(self, project_path: str | Path, version_a: str | int, version_b: str | int) -> dict[str, Any]:
        return _compiler._diff_versions_in_store(self, project_path, version_a, version_b)

    def rollback(
        self, project_path: str | Path, version_id: str | int, *,
        check_changed_fn: Callable[[], Any] | None = None,
        reopen_fn: Callable[[str], Any] | None = None,
    ) -> dict[str, Any]:
        """Restore an archived version, persisting preimage and pending rollback intent first."""
        pkg = _pkg()
        p = pkg._project_file(project_path)
        if not p.is_file():
            raise ValueError(f"Project file not found: {p}")
        root = pkg.store_dir(p)
        if not (root / pkg.MANIFEST_NAME).is_file():
            raise ValueError(f"No version history for {p}")
        abort, reason = self._fl_has_unsaved_changes(check_changed_fn)
        if abort:
            return {"ok": False, "error": "concurrent_edit", "reason": reason, "path": str(p),
                    "hint": "FL Studio has unsaved changes. Save (or discard) them first, then roll back."}
        warnings: list[str] = []
        with self._lock, self._store_lock(root):
            manifest = self._load_manifest(root, p)
            recovered = self._reconcile_pending(root, manifest, p)
            if recovered:
                with contextlib.suppress(OSError):
                    self._save_manifest(root, manifest)
            target = self._find_version(manifest, version_id)
            restored = self._read_archived(root, target)
            current_bytes = p.read_bytes()
            current_sha = pkg._sha256_bytes(current_bytes)
            existing = self._find_by_sha(manifest, current_sha)
            if existing is not None and not self._heal_archived(root, existing, current_bytes):
                existing = None
            archived_current = None
            if existing is None:
                existing = self._archive(root, manifest, current_bytes, kind="pre_rollback",
                                         parent=manifest.get("head"), label=f"State before rollback to {target['id']}")
                archived_current = existing["id"]
            previous = existing["id"]
            if current_sha != target["sha256"]:
                def _persist_pending_rb() -> None:
                    manifest["pending_rollback"] = {
                        "from": previous, "to": target["id"], "to_sha256": target["sha256"],
                        "from_sha256": current_sha, "archived_current": archived_current, "ts": pkg._now_iso(),
                    }
                    self._save_manifest(root, manifest)

                try:
                    replaced, abort_reason = pkg._replace_with_precheck(
                        p, restored,
                        check_concurrent=lambda: self._check_concurrent_edit(p, current_sha, check_changed_fn),
                        before_replace=_persist_pending_rb,
                    )
                except OSError as exc:
                    manifest.pop("pending_rollback", None)
                    with contextlib.suppress(OSError):
                        self._save_manifest(root, manifest)
                    return {"ok": False, "error": "target_write_failed", "detail": str(exc), "path": str(p),
                            "version_id": target["id"], "archived_current_as": archived_current,
                            "hint": "The project file couldn't be replaced (is it locked?). Retry once writable."}
                if not replaced:
                    manifest.pop("pending_rollback", None)
                    with contextlib.suppress(OSError):
                        self._save_manifest(root, manifest)
                    return {"ok": False, "error": "concurrent_edit", "reason": abort_reason, "path": str(p),
                            "hint": "The project changed during the rollback; nothing was restored."}
            manifest.pop("pending_rollback", None)
            manifest["head"] = target["id"]
            manifest["events"].append({"type": "rollback", "from": previous, "to": target["id"],
                                       "ts": pkg._now_iso(), "archived_current": archived_current})
            try:
                self._save_manifest(root, manifest)
            except OSError as exc:
                log.warning("Could not finalize rollback manifest for %s (%s); retaining pending rollback intent", target["id"], exc)
                warnings.append(f"manifest_finalize_deferred: {type(exc).__name__}: {exc}")
        reloaded, reload_note, reload_requested = self._run_reopen(reopen_fn, p)
        out: dict[str, Any] = {
            "ok": True, "path": str(p), "version_id": target["id"], "previous_version_id": previous,
            "archived_current_as": archived_current, "archive_path": str(self._safe_archived_path(root, target.get("file"))),
            "reloaded": reloaded, "reload_requested": reload_requested, "reload_note": reload_note,
            "undo_hint": f"Roll back to {previous} to undo this rollback.",
        }
        if warnings:
            out["warnings"] = warnings
        if recovered:
            out["recovered_pending"] = recovered
        return out


def default_manager(
    *, state_dir: Path | None = None, persist_pending: bool | None = None, lock_timeout_sec: float = 10.0,
) -> FlpTransactionManager:
    pkg = _pkg()
    return pkg.FlpTransactionManager(
        lock_timeout_sec=lock_timeout_sec, state_dir=state_dir,
        persist_pending=pkg.state_store.is_persistence_enabled() if persist_pending is None else bool(persist_pending),
    )
