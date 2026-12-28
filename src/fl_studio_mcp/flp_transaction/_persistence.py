"""Persistence, JSON-safe binary codec, file hashing, TTL, and version-store helpers
for `fl_studio_mcp.flp_transaction`.

All monkeypatchable dependencies (`state_store`, `path_guard`, `_atomic_write_bytes`,
`_sha256_bytes`, `_sha256_file`, `PENDING_TX_TTL_SEC`, `time`, etc.) are resolved
dynamically through the parent `fl_studio_mcp.flp_transaction` package module.
"""

from __future__ import annotations

import base64
import contextlib
import copy
import datetime as _dt
import hashlib
import json
import logging
import math
import os
import re
import stat
import sys
import tempfile
import threading
import uuid
import weakref
from collections import OrderedDict
from collections.abc import Iterator
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

log = logging.getLogger(__name__)

STORE_DIRNAME = ".flmcp"
MANIFEST_NAME = "manifest.json"
MANIFEST_SCHEMA = 1
CLOCK_SCHEMA_VERSION = 2
MAX_PENDING_TRANSACTIONS = 16
MAX_OPS_PER_TRANSACTION = 500
PENDING_TX_TTL_SEC = 24 * 60 * 60
_MIN_CREATED_AT = 0.0
_MAX_CREATED_AT = 4_102_444_800.0
_TX_STATE_NAMESPACE = "transactions"
_BYTES_B64_KEY = "__flmcp_bytes_b64__"
_FL_MACRO_PREFIX_RE = re.compile(r"^%(?:FLStudio[A-Za-z0-9_]*|Data)%(?:[/\\]|$)", re.IGNORECASE)
_ARCHIVE_NAME_RE = re.compile(r"^v\d{4,6}_[0-9a-f]{10}\.flp$")
_VERSION_ID_RE = re.compile(r"^v?(\d{1,6})$", re.IGNORECASE)
_TX_TOMBSTONE_LIMIT = 512
_TX_SYNC_LOCK = threading.Lock()
_TX_SYNC_STATES: weakref.WeakKeyDictionary[Any, tuple[set[str], OrderedDict[str, None]]] = weakref.WeakKeyDictionary()


def _pkg() -> Any:
    return sys.modules["fl_studio_mcp.flp_transaction"]


@dataclass
class _Transaction:
    tx_id: str
    path: Path
    label: str
    base_sha256: str
    base_mtime_ns: int
    base_bytes: bytes
    beats_per_bar: float
    created: str
    created_at: float = field(default_factory=lambda: _pkg().time.time())
    base_version: tuple[int, ...] | None = None
    ops: list[dict[str, Any]] = field(default_factory=list)
    revision: int = 1
    clock_schema_version: int = CLOCK_SCHEMA_VERSION
    needs_repreview: bool = False
    asset_missing: bool = False
    missing_assets: list[str] = field(default_factory=list)


def _encode_json_safe(value: Any) -> Any:
    if isinstance(value, (bytes, bytearray, memoryview)):
        return {_BYTES_B64_KEY: base64.b64encode(bytes(value)).decode("ascii")}
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, dict):
        return {k: _encode_json_safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_encode_json_safe(v) for v in value]
    return value


def _decode_json_safe(value: Any) -> Any:
    if isinstance(value, dict):
        if len(value) == 1 and _BYTES_B64_KEY in value:
            raw = value[_BYTES_B64_KEY]
            if not isinstance(raw, str):
                raise ValueError("Invalid base64 bytes marker in persisted transaction")
            try:
                return base64.b64decode(raw.encode("ascii"), validate=True)
            except (ValueError, UnicodeEncodeError) as exc:
                raise ValueError(f"Invalid base64 bytes payload in persisted transaction: {exc}") from exc
        return {k: _decode_json_safe(v) for k, v in value.items()}
    if isinstance(value, list):
        return [_decode_json_safe(v) for v in value]
    return value


def _check_rehydrated_asset_path(raw: Any, *, purpose: str) -> str:
    """Validate an asset path inside a rehydrated op. Returns ``'ok' | 'defer' | 'drop'``."""
    if raw is None:
        return "ok"
    if not isinstance(raw, (str, os.PathLike)):
        return "drop"
    text = os.fspath(raw)
    stripped = text.strip()
    if not stripped:
        return "ok"
    if stripped.casefold().startswith(("%flstudio", "%data%")):
        from . import _ops

        return "drop" if ("\x00" in text or any(ord(ch) < 0x20 for ch in text) or _ops._is_unsafe_fl_macro(stripped)) else "ok"
    try:
        _pkg().path_guard.guard_path(text, mode="read", purpose=purpose, allow_missing=True)
    except ValueError as exc:
        log.debug("Deferring persisted transaction op %s blocked by path_guard: %s", purpose, exc)
        return "defer"
    return "ok"


def _check_op_asset_paths(op: str, payload: dict[str, Any]) -> str:
    pkg = _pkg()
    checks: list[tuple[Any, str]] = []
    if op in ("graft_channel", "graft_mixer_chain"):
        checks.append((payload.get("patch_path"), f"{op} patch_path"))
        graft = payload.get("patch_graft")
        if isinstance(graft, dict):
            checks.append((graft.get("sample_path"), f"{op} sample_path"))
    elif op == "replace_sample":
        checks.append((payload.get("sample_path"), "replace_sample sample_path"))
    elif op == "add_channels":
        for ch in payload.get("channels") or ():
            if isinstance(ch, dict):
                checks.append((ch.get("patch_path"), "channel patch_path"))
                checks.append((ch.get("sample_path"), "channel sample_path"))
                graft = ch.get("patch_graft")
                if isinstance(graft, dict):
                    checks.append((graft.get("sample_path"), "channel sample_path"))
    outcomes = [pkg._check_rehydrated_asset_path(val, purpose=p) for val, p in checks if val is not None]
    return "drop" if "drop" in outcomes else ("defer" if "defer" in outcomes else "ok")


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _stage_temp_bytes(path: Path, data: bytes) -> str:
    """Write ``data`` to a same-folder temp file, flush, fsync, and preserve POSIX mode."""
    path.parent.mkdir(parents=True, exist_ok=True)
    mode: int | None = None
    if os.name != "nt":
        with contextlib.suppress(OSError):
            mode = stat.S_IMODE(os.stat(path).st_mode)
    fd, tmp = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".flmcp-tmp", dir=str(path.parent))
    try:
        with os.fdopen(fd, "wb") as fh:
            fh.write(data)
            fh.flush()
            os.fsync(fh.fileno())
        if mode is not None:
            os.chmod(tmp, mode)
        return tmp
    except BaseException:
        with contextlib.suppress(OSError):
            os.unlink(tmp)
        raise


def _atomic_write_bytes(path: Path, data: bytes) -> None:
    """Write via a temp file in the same folder, fsync, then `os.replace`."""
    tmp = _stage_temp_bytes(path, data)
    try:
        os.replace(tmp, path)
    except BaseException:
        with contextlib.suppress(OSError):
            os.unlink(tmp)
        raise


def _atomic_write_json(path: Path, obj: Any) -> None:
    _pkg()._atomic_write_bytes(path, (json.dumps(obj, indent=2, ensure_ascii=False) + "\n").encode("utf-8"))


def _now_iso() -> str:
    return _dt.datetime.now(_dt.timezone.utc).isoformat(timespec="seconds")


def _safe_stem(stem: str) -> str:
    return (re.sub(r"[^A-Za-z0-9._-]+", "_", stem).strip("._") or "project")[:64]


def _hide_on_windows(path: Path) -> None:
    if sys.platform != "win32":
        return
    try:
        import ctypes

        ctypes.windll.kernel32.SetFileAttributesW(str(path), 0x2)  # type: ignore[attr-defined]
    except Exception:
        pass


def _is_file_read_only(path: Path) -> bool:
    from .. import flp_builder as _fb
    return bool(_fb.is_file_read_only(path))


def _read_only_hint(path: Path) -> str:
    from .. import flp_builder as _fb
    return str(_fb.read_only_hint(path))


def _project_file(project_path: str | Path) -> Path:
    p = Path(project_path).expanduser().resolve()
    if p.suffix.lower() != ".flp":
        raise ValueError(f"Expected a .flp project path, got {p}")
    return p


def store_dir(project_path: str | Path) -> Path:
    pkg = _pkg()
    p = pkg._project_file(project_path)
    return p.parent / pkg.STORE_DIRNAME / "versions" / f"{pkg._safe_stem(p.stem)[:48]}_{pkg._sha256_bytes(p.name.casefold().encode('utf-8'))[:12]}"


def _is_tx_expired(created_at: float, *, now: float | None = None) -> bool:
    pkg = _pkg()
    return (pkg.time.time() if now is None else now) - float(created_at) > pkg.PENDING_TX_TTL_SEC


def _is_valid_created_at(value: Any) -> bool:
    return not isinstance(value, bool) and isinstance(value, (int, float)) and math.isfinite(value) and _MIN_CREATED_AT <= float(value) <= _MAX_CREATED_AT


def _parse_persisted_tx_header(row: dict[str, Any], *, now: float) -> tuple[str, str, str, float, float] | None:
    """Validate scalar fields, bounds, and TTL of a persisted tx row, or None to drop it."""
    tx_id, raw_path, base_sha256, created_at = row.get("tx_id"), row.get("path"), row.get("base_sha256"), row.get("created_at")
    if not all(isinstance(v, str) and v.strip() for v in (tx_id, raw_path, base_sha256)):
        return None
    if not _is_valid_created_at(created_at) or _pkg()._is_tx_expired(float(created_at), now=now):
        return None
    beats_raw = row.get("beats_per_bar", 4.0)
    if isinstance(beats_raw, bool) or not isinstance(beats_raw, (int, float)) or not math.isfinite(beats_raw) or not 0.25 <= float(beats_raw) <= 32.0:
        return None
    if any(row.get(k) is not None and not isinstance(row.get(k), str) for k in ("label", "created")):
        return None
    for opt_int, lo in (("base_mtime_ns", None), ("revision", 0), ("clock_schema_version", 1)):
        val = row.get(opt_int)
        if val is not None and (isinstance(val, bool) or not isinstance(val, int) or (lo is not None and val < lo)):
            return None
    return tx_id, raw_path, base_sha256, float(created_at), float(beats_raw)


def _serialize_pending_records(
    txs: dict[str, _Transaction], deferred_rows: dict[str, dict[str, Any]],
) -> list[dict[str, Any]]:
    pkg = _pkg()
    records: list[dict[str, Any]] = [
        {
            "tx_id": tx.tx_id, "path": str(tx.path), "label": tx.label,
            "ops": pkg._encode_json_safe(list(tx.ops)), "base_sha256": tx.base_sha256,
            "base_mtime_ns": tx.base_mtime_ns, "beats_per_bar": tx.beats_per_bar,
            "created": tx.created, "created_at": tx.created_at,
            "base_version": list(tx.base_version) if tx.base_version is not None else None,
            "revision": tx.revision, "clock_schema_version": tx.clock_schema_version,
        }
        for tx in txs.values()
    ]
    for row_id, raw_row in deferred_rows.items():
        if row_id not in txs:
            records.append(copy.deepcopy(raw_row))
    return records


def _tx_sync_pair(mgr: Any) -> tuple[set[str], OrderedDict[str, None]]:
    state = _TX_SYNC_STATES.get(mgr)
    if state is None:
        state = (set(), OrderedDict())
        _TX_SYNC_STATES[mgr] = state
    return state


def _trim_tombstones(deleted: OrderedDict[str, None]) -> None:
    while len(deleted) > _TX_TOMBSTONE_LIMIT:
        deleted.popitem(last=False)


def _record_known_tx_ids(mgr: Any, tx_ids: Any, *, deleted_ids: Any = None) -> None:
    with _TX_SYNC_LOCK:
        known, deleted = _tx_sync_pair(mgr)
        for tx_id in tx_ids:
            if isinstance(tx_id, str) and tx_id.strip():
                known.add(tx_id)
                deleted.pop(tx_id, None)
        for tx_id in deleted_ids or ():
            if isinstance(tx_id, str) and tx_id.strip():
                deleted[tx_id] = None
                deleted.move_to_end(tx_id)
        _trim_tombstones(deleted)


def _load_pending_state_status(state_dir: Path | None) -> tuple[str, Any]:
    pkg = _pkg()
    return pkg.state_store.load_state_status(pkg._TX_STATE_NAMESPACE, base_dir=state_dir, max_age_sec=pkg.PENDING_TX_TTL_SEC)


def _row_revision(row: dict[str, Any]) -> tuple[int, int]:
    rev = row.get("revision")
    ops = row.get("ops")
    return (int(rev) if isinstance(rev, int) and not isinstance(rev, bool) and rev >= 0 else 0), (len(ops) if isinstance(ops, list) else 0)


def _save_pending_state(
    txs: dict[str, _Transaction],
    deferred_rows: dict[str, dict[str, Any]],
    *,
    state_dir: Path | None,
    deleted_tx_ids: set[str] | frozenset[str] | None = None,
    touched_tx_id: str | None = None,
    is_new_tx: bool = False,
    mgr: Any | None = None,
) -> dict[str, Any]:
    from . import _ops

    pkg = _pkg()
    local_by_id = {r["tx_id"]: r for r in _serialize_pending_records(txs, deferred_rows) if isinstance(r.get("tx_id"), str) and r["tx_id"].strip()}
    current_ids = set(local_by_id)
    local_tombstones: OrderedDict[str, None] = OrderedDict((tid, None) for tid in (deleted_tx_ids or ()) if isinstance(tid, str) and tid.strip())
    prev_known: set[str] = set()
    if mgr is not None:
        with _TX_SYNC_LOCK:
            known, deleted = _tx_sync_pair(mgr)
            prev_known = set(known)
            for tx_id in (known - current_ids) | set(local_tombstones):
                deleted[tx_id] = None
                deleted.move_to_end(tx_id)
            if is_new_tx and touched_tx_id:
                deleted.pop(touched_tx_id, None)
            _trim_tombstones(deleted)
            known.clear()
            known.update(current_ids)
            for tx_id in deleted:
                local_tombstones[tx_id] = None

    now, synced_deleted = pkg.time.time(), []
    outcome: dict[str, Any] = {"deleted_touched": False, "merged_touched": None, "already_deleted": False}

    def _merge(disk: dict[str, Any] | None) -> dict[str, Any]:
        eff_deleted: OrderedDict[str, None] = OrderedDict()
        disk_deleted: set[str] = set()
        for tid in (disk.get("deleted_ids") if isinstance(disk, dict) and isinstance(disk.get("deleted_ids"), list) else ()):
            if isinstance(tid, str) and tid.strip():
                eff_deleted[tid] = None
                disk_deleted.add(tid)
        for tid in local_tombstones:
            eff_deleted[tid] = None
            eff_deleted.move_to_end(tid)
        if is_new_tx and touched_tx_id:
            eff_deleted.pop(touched_tx_id, None)
        _trim_tombstones(eff_deleted)

        disk_by_id: dict[str, dict[str, Any]] = {}
        for row in (disk.get("transactions") if isinstance(disk, dict) and isinstance(disk.get("transactions"), list) else ()):
            if not isinstance(row, dict):
                continue
            row_id = row.get("tx_id")
            if not isinstance(row_id, str) or not row_id.strip() or row_id in eff_deleted:
                continue
            ts = row.get("created_at")
            if _is_valid_created_at(ts) and pkg._is_tx_expired(float(ts), now=now):
                continue
            disk_by_id[row_id] = copy.deepcopy(row)

        merged = dict(disk_by_id)
        for row_id, local_rec in local_by_id.items():
            if row_id in eff_deleted:
                continue
            if row_id in disk_by_id:
                if row_id == touched_tx_id:
                    merged[row_id] = _ops._merge_tx_ops(disk_by_id[row_id], local_rec)
                elif touched_tx_id is None and _row_revision(local_rec) > _row_revision(disk_by_id[row_id]):
                    merged[row_id] = _ops._merge_tx_ops(disk_by_id[row_id], local_rec)
            elif row_id == touched_tx_id or row_id not in prev_known or touched_tx_id is None:
                merged[row_id] = local_rec

        outcome["already_deleted"] = bool(deleted_tx_ids and any(tid in disk_deleted for tid in deleted_tx_ids))
        outcome["deleted_touched"] = bool(touched_tx_id and not is_new_tx and touched_tx_id in eff_deleted)
        outcome["merged_touched"] = copy.deepcopy(merged[touched_tx_id]) if (touched_tx_id and touched_tx_id in merged) else None
        synced_deleted[:] = list(eff_deleted.keys())
        out: dict[str, Any] = {"transactions": list(merged.values())}
        if eff_deleted:
            out["deleted_ids"] = list(eff_deleted.keys())
        return out

    updater_fn = getattr(pkg.state_store, "update_state", None)
    try:
        if callable(updater_fn):
            updater_fn(pkg._TX_STATE_NAMESPACE, _merge, base_dir=state_dir, max_age_sec=pkg.PENDING_TX_TTL_SEC)
        else:
            pkg.state_store.save_state(pkg._TX_STATE_NAMESPACE, _merge(None), base_dir=state_dir)
        if mgr is not None and synced_deleted:
            with _TX_SYNC_LOCK:
                _known, deleted = _tx_sync_pair(mgr)
                for tid in synced_deleted:
                    deleted[tid] = None
                    deleted.move_to_end(tid)
                _trim_tombstones(deleted)
    except OSError as exc:
        log.warning("Could not persist pending transactions: %s", exc)
    return outcome


def _lock_owner_alive(lock: Path) -> bool:
    """Return True if ``lock`` names a currently live OS PID (or cannot be read)."""
    try:
        raw = lock.read_text(encoding="utf-8", errors="ignore").strip()
    except FileNotFoundError:
        return False
    except OSError:
        return True
    pid_part = raw.split(":", 1)[0].strip() if raw else ""
    if not pid_part.isdigit():
        return False
    pid = int(pid_part)
    if pid <= 0:
        return False
    if pid == os.getpid():
        return True
    from ..job_manager import _pid_is_alive

    return _pid_is_alive(pid)


@contextlib.contextmanager
def _store_lock(root: Path, timeout: float) -> Iterator[None]:
    pkg = _pkg()
    root.mkdir(parents=True, exist_ok=True)
    lock = root / ".lock"
    token = f"{os.getpid()}:{uuid.uuid4().hex}"
    deadline = pkg.time.monotonic() + timeout
    while True:
        try:
            fd = os.open(str(lock), os.O_CREAT | os.O_EXCL | os.O_WRONLY)
            break
        except (FileExistsError, PermissionError) as exc:
            if isinstance(exc, PermissionError) and not isinstance(exc, FileExistsError) and os.name != "nt":
                raise
            try:
                st = lock.stat()
                if pkg.time.time() - st.st_mtime > 120 and not _lock_owner_alive(lock):
                    if lock.stat().st_mtime == st.st_mtime:
                        lock.unlink(missing_ok=True)
                        continue
            except OSError:
                pass
            if pkg.time.monotonic() > deadline:
                raise TimeoutError(f"Version store is locked by another process: {lock}") from None
            pkg.time.sleep(0.05)
    try:
        try:
            os.write(fd, f"{token}\n".encode())
        finally:
            os.close(fd)
        yield
    finally:
        with contextlib.suppress(OSError):
            if lock.is_file() and lock.read_text(encoding="utf-8", errors="ignore").strip() == token:
                lock.unlink()


def _safe_archived_path(root: Path, filename: Any) -> Path:
    if not isinstance(filename, str) or not _ARCHIVE_NAME_RE.fullmatch(filename):
        raise ValueError(f"Invalid archived version filename: {filename!r}")
    resolved_root = root.resolve()
    candidate = (resolved_root / filename).resolve()
    if candidate.parent != resolved_root:
        raise ValueError(f"Archived version path escapes version store: {filename!r}")
    return candidate


def _load_manifest(root: Path, project: Path) -> dict[str, Any]:
    pkg = _pkg()
    mpath = root / pkg.MANIFEST_NAME
    if not mpath.is_file():
        return {"schema": pkg.MANIFEST_SCHEMA, "project": str(project), "head": None, "versions": [], "events": []}
    try:
        data = json.loads(mpath.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise ValueError(f"Version manifest is unreadable ({exc}): {mpath}") from exc
    if not isinstance(data, dict) or not isinstance(data.get("versions"), list):
        raise ValueError(f"Version manifest has an unexpected shape: {mpath}")
    stored_project = data.get("project")
    if isinstance(stored_project, str) and stored_project:
        with contextlib.suppress(OSError):
            if Path(stored_project).name.casefold() != project.name.casefold():
                raise ValueError(f"Version store manifest belongs to {stored_project!r}, not {str(project)!r}")
    data.setdefault("events", [])
    data.setdefault("head", None)
    return data


def _save_manifest(root: Path, manifest: dict[str, Any]) -> None:
    _pkg()._atomic_write_json(root / _pkg().MANIFEST_NAME, manifest)


def _find_by_sha(manifest: dict[str, Any], sha: str) -> dict[str, Any] | None:
    return next((v for v in reversed(manifest["versions"]) if v.get("sha256") == sha), None)


def _find_version(manifest: dict[str, Any], version_id: str | int) -> dict[str, Any]:
    if isinstance(version_id, bool):
        raise ValueError(f"Invalid version id {version_id!r}")
    text = str(version_id).strip()
    if text.casefold() == "head":
        if not manifest.get("head"):
            raise ValueError("The version store has no head yet")
        text = manifest["head"]
    m = _VERSION_ID_RE.match(text)
    if not m:
        raise ValueError(f"Invalid version id {version_id!r}; use e.g. 'v0003', 3 or 'head'")
    want = f"v{int(m.group(1)):04d}"
    for v in manifest["versions"]:
        if v["id"] == want:
            return v
    raise ValueError(f"Unknown version {want}; see list_versions()")


def _archive_version(
    root: Path, manifest: dict[str, Any], data: bytes, *, kind: str, parent: str | None,
    label: str = "", tx_id: str | None = None, ops: list[str] | None = None,
) -> dict[str, Any]:
    pkg = _pkg()
    sha = pkg._sha256_bytes(data)
    vid = f"v{1 + max((int(v['id'][1:]) for v in manifest['versions']), default=0):04d}"
    fname = f"{vid}_{sha[:10]}.flp"
    target = root / fname
    if target.exists():
        if pkg._sha256_file(target) != sha:
            raise ValueError(f"Refusing to overwrite a different archived file: {target}")
    else:
        pkg._atomic_write_bytes(target, data)
    entry = {
        "id": vid, "file": fname, "sha256": sha, "bytes": len(data), "created": pkg._now_iso(),
        "kind": kind, "parent": parent, "label": label, "tx_id": tx_id, "ops": ops or [],
    }
    manifest["versions"].append(entry)
    return entry


def _heal_archived(root: Path, entry: dict[str, Any], data: bytes) -> bool:
    pkg = _pkg()
    try:
        path = _safe_archived_path(root, entry.get("file"))
    except ValueError:
        log.warning("Version %s has an invalid archive file name; archiving the state again", entry.get("id"))
        return False
    try:
        intact = path.is_file() and pkg._sha256_file(path) == entry["sha256"]
    except OSError:
        intact = False
    if not intact:
        log.warning("Archived version %s was missing or corrupt; restoring %s", entry.get("id"), path)
        pkg._atomic_write_bytes(path, data)
    return True


def _read_archived(root: Path, entry: dict[str, Any]) -> bytes:
    pkg = _pkg()
    path = _safe_archived_path(root, entry.get("file"))
    try:
        data = path.read_bytes()
    except OSError as exc:
        raise ValueError(f"Archived version {entry['id']} is missing: {path}") from exc
    if pkg._sha256_bytes(data) != entry["sha256"]:
        raise ValueError(f"Archived version {entry['id']} failed its SHA-256 check: {path}")
    return data


def _probe_disk_sha(path: Path) -> tuple[str, str | None]:
    try:
        if not path.exists() or not path.is_file():
            return "missing", None
        return "ok", _pkg()._sha256_file(path)
    except FileNotFoundError:
        return "missing", None
    except OSError as exc:
        log.warning("Transient I/O error hashing %s during recovery (%s); retaining pending intent", path, exc)
        return "io_error", None


def _reconcile_pending(root: Path, manifest: dict[str, Any], project: Path, *, preview: bool = False) -> list[dict[str, Any]]:
    """Settle interrupted commits and rollbacks from disk; retain pending intent on transient I/O errors."""
    pkg = _pkg()
    settled: list[dict[str, Any]] = []
    for entry in manifest.get("versions", []):
        if not isinstance(entry, dict) or not entry.get("pending"):
            continue
        target = entry.get("pending_output")
        inplace = not (isinstance(target, str) and target)
        out = project if inplace else Path(target)
        probe_status, disk_sha = _probe_disk_sha(out)
        if probe_status == "io_error":
            continue
        entry.pop("pending", None)
        entry.pop("pending_output", None)
        on_disk = probe_status == "ok" and disk_sha == entry.get("sha256")
        if on_disk and inplace:
            entry["applied"], manifest["head"], outcome = True, entry.get("id"), "commit_recovered"
        elif on_disk:
            entry["applied"], entry["output_path"], outcome = False, str(out), "commit_recovered"
        else:
            entry["applied"], outcome = False, "commit_interrupted"
        event = {"type": outcome, "version_id": entry.get("id"), "tx_id": entry.get("tx_id"), "ts": pkg._now_iso(), "path": str(out)}
        manifest.setdefault("events", []).append(event)
        settled.append(event)
        if not preview:
            log.warning("Settled a pending commit %s left by an interrupted process: %s", entry.get("id"), outcome)

    pr = manifest.get("pending_rollback")
    if isinstance(pr, dict):
        probe_status, disk_sha = _probe_disk_sha(project)
        if probe_status != "io_error":
            manifest.pop("pending_rollback", None)
            if probe_status == "ok" and disk_sha == pr.get("to_sha256"):
                manifest["head"], outcome = pr.get("to"), "rollback_recovered"
            else:
                outcome = "rollback_interrupted"
            event = {"type": outcome, "from": pr.get("from"), "to": pr.get("to"),
                     "archived_current": pr.get("archived_current"), "ts": pkg._now_iso(), "path": str(project)}
            manifest.setdefault("events", []).append(event)
            settled.append(event)
            if not preview:
                log.warning("Settled a pending rollback to %s left by an interrupted process: %s", pr.get("to"), outcome)
    return settled
