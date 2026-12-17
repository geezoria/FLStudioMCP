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
MAX_PENDING_TRANSACTIONS = 16
MAX_OPS_PER_TRANSACTION = 500
PENDING_TX_TTL_SEC = 24 * 60 * 60
_TX_STATE_NAMESPACE = "transactions"
_BYTES_B64_KEY = "__flmcp_bytes_b64__"
_FL_MACRO_PREFIX_RE = re.compile(r"^%(?:FLStudio[A-Za-z0-9_]*|Data)%(?:[/\\]|$)", re.IGNORECASE)
# The only names `_archive()` ever writes: `v0001_<10 hex of the SHA-256>.flp`.
_ARCHIVE_NAME_RE = re.compile(r"^v\d{4,6}_[0-9a-f]{10}\.flp$")
_VERSION_ID_RE = re.compile(r"^v?(\d{1,6})$", re.IGNORECASE)


def _pkg() -> Any:
    """Return the parent ``fl_studio_mcp.flp_transaction`` package module."""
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


# ---------------------------------------------------------------------------
# JSON-safe binary graft codec & rehydrated asset path checks
# ---------------------------------------------------------------------------


def _encode_json_safe(value: Any) -> Any:
    """Recursively encode raw bytes into a tagged JSON-safe dict for state_store persistence."""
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
    """Invert ``_encode_json_safe`` recursively, restoring exact ``bytes`` payloads."""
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
    if not text.strip():
        return "ok"
    stripped = text.strip()
    lower = stripped.casefold()
    if lower.startswith("%flstudio") or lower.startswith("%data%"):
        if ("\x00" in text or any(ord(ch) < 0x20 for ch in text) or not _FL_MACRO_PREFIX_RE.match(stripped)
                or ":" in stripped or "\\\\" in stripped or "//" in stripped
                or any(seg == ".." for seg in re.split(r"[/\\]", stripped))):
            return "drop"
        return "ok"
    try:
        _pkg().path_guard.guard_path(text, mode="read", purpose=purpose, allow_missing=True)
    except ValueError as exc:
        log.debug("Deferring persisted transaction op %s blocked by path_guard: %s", purpose, exc)
        return "defer"
    return "ok"


def _check_op_asset_paths(op: str, payload: dict[str, Any]) -> str:
    """Validate any ``patch_path``/``sample_path`` referenced by a rehydrated op."""
    pkg = _pkg()
    outcomes: list[str] = []
    if op in ("graft_channel", "graft_mixer_chain"):
        if payload.get("patch_path") is not None:
            outcomes.append(pkg._check_rehydrated_asset_path(payload["patch_path"], purpose=f"{op} patch_path"))
        graft = payload.get("patch_graft")
        if isinstance(graft, dict) and graft.get("sample_path") is not None:
            outcomes.append(pkg._check_rehydrated_asset_path(graft["sample_path"], purpose=f"{op} sample_path"))
    elif op == "add_channels":
        for ch in payload.get("channels") or ():
            if not isinstance(ch, dict):
                continue
            if ch.get("patch_path") is not None:
                outcomes.append(pkg._check_rehydrated_asset_path(ch["patch_path"], purpose="channel patch_path"))
            if ch.get("sample_path") is not None:
                outcomes.append(pkg._check_rehydrated_asset_path(ch["sample_path"], purpose="channel sample_path"))
            graft = ch.get("patch_graft")
            if isinstance(graft, dict) and graft.get("sample_path") is not None:
                outcomes.append(pkg._check_rehydrated_asset_path(graft["sample_path"], purpose="channel sample_path"))
    if "drop" in outcomes:
        return "drop"
    if "defer" in outcomes:
        return "defer"
    return "ok"


# ---------------------------------------------------------------------------
# Small file, hashing & store path helpers
# ---------------------------------------------------------------------------


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _atomic_write_bytes(path: Path, data: bytes) -> None:
    """Write via a temp file in the same folder, fsync, then `os.replace`.

    On POSIX a replaced file keeps its permission bits (`mkstemp` creates 0600 files).
    """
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
    cleaned = re.sub(r"[^A-Za-z0-9._-]+", "_", stem).strip("._")
    return (cleaned or "project")[:64]


def _hide_on_windows(path: Path) -> None:
    if sys.platform != "win32":
        return
    try:
        import ctypes

        FILE_ATTRIBUTE_HIDDEN = 0x2
        ctypes.windll.kernel32.SetFileAttributesW(str(path), FILE_ATTRIBUTE_HIDDEN)  # type: ignore[attr-defined]
    except Exception:
        pass


def _project_file(project_path: str | Path) -> Path:
    p = Path(project_path).expanduser().resolve()
    if p.suffix.lower() != ".flp":
        raise ValueError(f"Expected a .flp project path, got {p}")
    return p


def store_dir(project_path: str | Path) -> Path:
    """`<project dir>/.flmcp/versions/<safe stem>_<hash12>/` for a project (collision-free)."""
    pkg = _pkg()
    p = pkg._project_file(project_path)
    digest = pkg._sha256_bytes(p.name.casefold().encode("utf-8"))[:12]
    return p.parent / pkg.STORE_DIRNAME / "versions" / f"{pkg._safe_stem(p.stem)[:48]}_{digest}"


# ---------------------------------------------------------------------------
# Pending-transaction state_store & TTL helpers
# ---------------------------------------------------------------------------


def _is_tx_expired(created_at: float, *, now: float | None = None) -> bool:
    """True when a persisted transaction timestamp has exceeded `PENDING_TX_TTL_SEC`."""
    pkg = _pkg()
    cur = pkg.time.time() if now is None else now
    return cur - float(created_at) > pkg.PENDING_TX_TTL_SEC


def _parse_persisted_tx_header(row: dict[str, Any], *, now: float) -> tuple[str, str, str, float, float] | None:
    """Validate scalar fields and TTL of a persisted tx row, or None to drop it."""
    tx_id, raw_path, base_sha256, created_at = row.get("tx_id"), row.get("path"), row.get("base_sha256"), row.get("created_at")
    if not all(isinstance(v, str) and v.strip() for v in (tx_id, raw_path, base_sha256)):
        return None
    if isinstance(created_at, bool) or not isinstance(created_at, (int, float)) or not math.isfinite(created_at):
        return None
    if _pkg()._is_tx_expired(float(created_at), now=now):
        return None
    beats_raw = row.get("beats_per_bar", 4.0)
    if (isinstance(beats_raw, bool) or not isinstance(beats_raw, (int, float))
            or not math.isfinite(beats_raw) or not 0.25 <= float(beats_raw) <= 32.0):
        return None
    return tx_id, raw_path, base_sha256, float(created_at), float(beats_raw)


def _serialize_pending_records(
    txs: dict[str, _Transaction], deferred_rows: dict[str, dict[str, Any]],
) -> list[dict[str, Any]]:
    """Build JSON-safe records for live pending transactions plus deferred rows."""
    pkg = _pkg()
    records: list[dict[str, Any]] = [
        {
            "tx_id": tx.tx_id, "path": str(tx.path), "label": tx.label,
            "ops": pkg._encode_json_safe(list(tx.ops)),
            "base_sha256": tx.base_sha256, "base_mtime_ns": tx.base_mtime_ns,
            "beats_per_bar": tx.beats_per_bar, "created": tx.created, "created_at": tx.created_at,
            "base_version": list(tx.base_version) if tx.base_version is not None else None,
        }
        for tx in txs.values()
    ]
    for row_id, raw_row in deferred_rows.items():
        if row_id not in txs:
            records.append(copy.deepcopy(raw_row))
    return records


_TX_TOMBSTONE_LIMIT = 512
_TX_SYNC_LOCK = threading.Lock()
_TX_SYNC_STATES: weakref.WeakKeyDictionary[Any, tuple[set[str], OrderedDict[str, None]]] = weakref.WeakKeyDictionary()


def _caller_manager() -> Any | None:
    try:
        frame = sys._getframe(2)
    except (AttributeError, ValueError):
        return None
    try:
        mgr_cls = getattr(_pkg(), "FlpTransactionManager", None)
        for _ in range(6):
            if frame is None or mgr_cls is None:
                return None
            self_obj = frame.f_locals.get("self")
            if isinstance(self_obj, mgr_cls):
                return self_obj
            frame = frame.f_back
        return None
    finally:
        del frame


def _tx_sync_pair(mgr: Any) -> tuple[set[str], OrderedDict[str, None]]:
    state = _TX_SYNC_STATES.get(mgr)
    if state is None:
        state = (set(), OrderedDict())
        _TX_SYNC_STATES[mgr] = state
    return state


def _load_pending_state_status(state_dir: Path | None) -> tuple[str, Any]:
    pkg = _pkg()
    status, data = pkg.state_store.load_state_status(
        pkg._TX_STATE_NAMESPACE, base_dir=state_dir, max_age_sec=pkg.PENDING_TX_TTL_SEC,
    )
    if status == "ok" and isinstance(data, dict) and isinstance(data.get("transactions"), list):
        mgr = _caller_manager()
        if mgr is not None:
            with _TX_SYNC_LOCK:
                known, deleted = _tx_sync_pair(mgr)
                for row in data["transactions"]:
                    row_id = row.get("tx_id") if isinstance(row, dict) else None
                    if isinstance(row_id, str) and row_id.strip():
                        known.add(row_id)
                        deleted.pop(row_id, None)
    return status, data


def _save_pending_state(
    txs: dict[str, _Transaction],
    deferred_rows: dict[str, dict[str, Any]],
    *,
    state_dir: Path | None,
    deleted_tx_ids: set[str] | frozenset[str] | None = None,
) -> None:
    pkg = _pkg()
    local_by_id = {
        rec["tx_id"]: rec
        for rec in _serialize_pending_records(txs, deferred_rows)
        if isinstance(rec.get("tx_id"), str) and rec["tx_id"].strip()
    }
    current_ids = set(local_by_id)
    tombstones: set[str] = set(deleted_tx_ids or ())
    mgr = _caller_manager()
    if mgr is not None:
        with _TX_SYNC_LOCK:
            known, deleted = _tx_sync_pair(mgr)
            for tx_id in known - current_ids:
                deleted[tx_id] = None
                deleted.move_to_end(tx_id)
                while len(deleted) > _TX_TOMBSTONE_LIMIT:
                    deleted.popitem(last=False)
            for tx_id in current_ids:
                deleted.pop(tx_id, None)
            known.clear()
            known.update(current_ids)
            tombstones.update(deleted)

    now = pkg.time.time()

    def _merge(disk: dict[str, Any] | None) -> dict[str, Any]:
        merged: dict[str, dict[str, Any]] = {}
        rows = disk.get("transactions") if isinstance(disk, dict) and isinstance(disk.get("transactions"), list) else ()
        for row in rows:
            if not isinstance(row, dict):
                continue
            row_id = row.get("tx_id")
            if not isinstance(row_id, str) or not row_id.strip() or row_id in tombstones or row_id in local_by_id:
                continue
            ts = row.get("created_at")
            if not isinstance(ts, bool) and isinstance(ts, (int, float)) and math.isfinite(ts) and pkg._is_tx_expired(float(ts), now=now):
                continue
            merged[row_id] = copy.deepcopy(row)
        merged.update(local_by_id)
        return {"transactions": list(merged.values())}

    updater_fn = getattr(pkg.state_store, "update_state", None)
    try:
        if callable(updater_fn):
            updater_fn(pkg._TX_STATE_NAMESPACE, _merge, base_dir=state_dir, max_age_sec=pkg.PENDING_TX_TTL_SEC)
        else:
            pkg.state_store.save_state(pkg._TX_STATE_NAMESPACE, _merge(None), base_dir=state_dir)
    except TimeoutError as exc:
        log.warning("Timed out persisting pending transactions: %s", exc)


# ---------------------------------------------------------------------------
# Version store lock, manifest & archive helpers
# ---------------------------------------------------------------------------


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
            # Windows answers "access denied" while a just-unlinked lock is still delete-pending.
            if isinstance(exc, PermissionError) and not isinstance(exc, FileExistsError) and os.name != "nt":
                raise
            try:
                st = lock.stat()
                if pkg.time.time() - st.st_mtime > 120:
                    # Re-verify mtime hasn't moved before clearing a stale lock.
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
    # Only names `_archive()` writes: a tampered manifest naming `.lock`, `manifest.json`,
    # `NUL` or `CON.flp` must never be read, healed or restored.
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
        try:
            if Path(stored_project).name.casefold() != project.name.casefold():
                raise ValueError(
                    f"Version store manifest belongs to {stored_project!r}, not {str(project)!r}"
                )
        except OSError:
            pass
    data.setdefault("events", [])
    data.setdefault("head", None)
    return data


def _save_manifest(root: Path, manifest: dict[str, Any]) -> None:
    pkg = _pkg()
    pkg._atomic_write_json(root / pkg.MANIFEST_NAME, manifest)


def _find_by_sha(manifest: dict[str, Any], sha: str) -> dict[str, Any] | None:
    # Newest first, so a re-archived identical state maps to its latest entry.
    for v in reversed(manifest["versions"]):
        if v.get("sha256") == sha:
            return v
    return None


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
    number = 1 + max((int(v["id"][1:]) for v in manifest["versions"]), default=0)
    vid = f"v{number:04d}"
    fname = f"{vid}_{sha[:10]}.flp"
    target = root / fname
    if target.exists():
        if pkg._sha256_file(target) != sha:
            raise ValueError(f"Refusing to overwrite a different archived file: {target}")
    else:
        pkg._atomic_write_bytes(target, data)
    entry = {
        "id": vid, "file": fname, "sha256": sha, "bytes": len(data),
        "created": pkg._now_iso(), "kind": kind, "parent": parent,
        "label": label, "tx_id": tx_id, "ops": ops or [],
    }
    manifest["versions"].append(entry)
    return entry


def _heal_archived(root: Path, entry: dict[str, Any], data: bytes) -> bool:
    """Make sure `entry`'s archived file holds `data` (whose SHA-256 the entry records).

    A manifest entry alone proves nothing: the file may have been deleted or damaged.
    A missing or corrupt file is rewritten atomically from `data`. False means the
    entry's file name is unusable and the caller should archive `data` as a new version.
    """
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


def _reconcile_pending(root: Path, manifest: dict[str, Any], project: Path) -> list[dict[str, Any]]:
    """Settle commits that a crash left `pending` in the manifest. Returns what was settled.

    A commit records its new version as pending (head still on the base) before it
    writes the project. If the process died before that write finished, the project
    still holds the base and the entry is marked not applied. If it died after, the
    project holds the new bytes and the commit is finalized (head moves to it).
    """
    pkg = _pkg()
    settled: list[dict[str, Any]] = []
    for entry in manifest.get("versions", []):
        if not isinstance(entry, dict) or not entry.get("pending"):
            continue
        entry.pop("pending", None)
        target = entry.pop("pending_output", None)
        inplace = not (isinstance(target, str) and target)
        out = project if inplace else Path(target)
        try:
            on_disk = out.is_file() and pkg._sha256_file(out) == entry.get("sha256")
        except (OSError, ValueError):
            on_disk = False
        if on_disk and inplace:
            entry["applied"] = True
            manifest["head"] = entry.get("id")
            outcome = "commit_recovered"
        elif on_disk:
            entry["applied"] = False
            entry["output_path"] = str(out)
            outcome = "commit_recovered"
        else:
            entry["applied"] = False
            outcome = "commit_interrupted"
        event = {
            "type": outcome, "version_id": entry.get("id"), "tx_id": entry.get("tx_id"),
            "ts": pkg._now_iso(), "path": str(out),
        }
        manifest.setdefault("events", []).append(event)
        settled.append(event)
        log.warning("Settled a pending commit %s left by an interrupted process: %s", entry.get("id"), outcome)
    return settled


def _list_versions_in_store(mgr: Any, project_path: str | Path) -> dict[str, Any]:
    """Every archived version (oldest first), the head, and which one the file matches now."""
    pkg = _pkg()
    p = pkg._project_file(project_path)
    root = pkg.store_dir(p)
    manifest = mgr._load_manifest(root, p)
    recovered: list[dict[str, Any]] = []
    if any(isinstance(v, dict) and v.get("pending") for v in manifest["versions"]):
        # A commit was interrupted (or is running in another process: the store lock
        # waits for it). Settle it from what is on disk before reporting.
        with mgr._lock, mgr._store_lock(root):
            manifest = mgr._load_manifest(root, p)
            recovered = mgr._reconcile_pending(root, manifest, p)
            if recovered:
                mgr._save_manifest(root, manifest)
    current = None
    if p.is_file():
        found = mgr._find_by_sha(manifest, pkg._sha256_file(p))
        current = found["id"] if found else None
    versions = [
        {**v, "path": str(mgr._safe_archived_path(root, v.get("file")))} for v in manifest["versions"]
    ]
    out: dict[str, Any] = {
        "ok": True, "path": str(p), "store": str(root), "head": manifest.get("head"),
        "current_version_id": current, "current_is_unrecorded": p.is_file() and current is None and bool(versions),
        "versions": versions, "events": manifest.get("events", []),
    }
    if recovered:
        out["recovered_pending"] = recovered
    return out

