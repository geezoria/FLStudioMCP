"""Takes & Variations Engine: generate 2–6 alternatives, audition them, keep one.

Two kinds of batches share one in-process `TakesStore`:

* **compose** — `generate_compose_variations()` writes N genuinely different companion
  parts (`compose_context.compose_companion` with varied seeds, densities and a per-take
  rhythmic/voicing treatment). With a bridge and a note stager it puts each take in its
  own pattern (`<role>_v1..vN`, cloned from `base_pattern` or created fresh).
* **plugin** — `generate_plugin_variations()` saves the plugin's baseline as a patch
  snapshot, then applies N seeded mutations (`sound_design.plan_mutate_patch`) from that
  same baseline, saving each as its own snapshot.

`TakesStore.keep_take()` resolves a batch: it marks the winner, optionally discards its
pending siblings (clearing the patterns this engine created), selects the winning
pattern or restores the winning patch, and logs the decision to project memory.
`console_takes_payload()` is the compact list the Session Console's Takes panel renders.

Only the standard library and fLMCP's own light modules are used. Never prints to stdout.
"""

from __future__ import annotations

import copy
import datetime as _dt
import logging
import math
import random
import re
import threading
import time
import uuid
from collections import OrderedDict
from collections.abc import Callable
from pathlib import Path
from typing import Any

from . import state_store
from .protocol import CommandNotRun

log = logging.getLogger(__name__)

MIN_TAKES = 2
MAX_TAKES = 6
MAX_BATCHES = 64
_MAX_CLEARED_TOMBSTONES = 512
TAKE_STATUSES = ("pending", "kept", "discarded")
BATCH_KINDS = ("compose", "plugin")
COMPOSE_ROLES = ("bass_locked", "countermelody", "harmony_pad", "drum_variation")
_TAKES_STATE_NAMESPACE = "takes"

# Spread of densities around the requested one, per take index.
_DENSITY_SPREAD = (0.0, -0.18, 0.16, -0.3, 0.26, -0.08)

# Per-role treatments (applied after `compose_companion`) that make takes differ in feel,
# not just in velocities: the seed alone barely changes a pad or a kick-locked bass.
_ROLE_TREATMENTS: dict[str, tuple[str, ...]] = {
    "bass_locked": ("as_written", "octave_ghosts", "staccato", "sparse", "push", "legato"),
    "countermelody": ("as_written", "octave_up", "push", "sparse", "legato", "staccato"),
    "harmony_pad": ("as_written", "stabs", "arp", "open_voicing", "restrike", "sparse"),
    "drum_variation": ("as_written", "sparse", "push", "staccato", "octave_ghosts", "legato"),
}

_TAKE_KEYS = (
    "label", "seed", "pattern_index", "channel", "slot", "location", "snapshot_name",
    "notes_preview", "param_summary", "audio_path", "density", "treatment", "notes",
    "owned_pattern", "fl_cleared", "note_count", "capture_provenance",
)
_NOTE_NAMES = ("C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B")


def _now_iso() -> str:
    return _dt.datetime.now(_dt.timezone.utc).isoformat(timespec="seconds")


def _parse_iso_ts(raw: Any) -> float | None:
    if not isinstance(raw, str):
        return None
    text = raw.strip()
    if not text:
        return None
    if text.endswith(("Z", "z")):
        text = text[:-1] + "+00:00"
    try:
        dt = _dt.datetime.fromisoformat(text)
    except ValueError:
        return None
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=_dt.timezone.utc)
    return dt.timestamp()


def _batch_created_ts(batch: dict[str, Any]) -> float | None:
    raw = batch.get("created_ts")
    if isinstance(raw, (int, float)) and not isinstance(raw, bool) and math.isfinite(raw):
        return float(raw)
    return _parse_iso_ts(batch.get("created_at"))


def _take_sort_ts(take: dict[str, Any]) -> float:
    raw = take.get("updated_at")
    if isinstance(raw, (int, float)) and not isinstance(raw, bool) and math.isfinite(raw):
        return float(raw)
    parsed = _parse_iso_ts(take.get("resolved_at"))
    return parsed if parsed is not None else 0.0


def _parse_cleared_meta(data: Any) -> tuple[float | None, list[str]]:
    if not isinstance(data, dict):
        return None, []
    cleared_at_raw = data.get("cleared_at")
    cleared_at = (
        float(cleared_at_raw)
        if isinstance(cleared_at_raw, (int, float))
        and not isinstance(cleared_at_raw, bool)
        and math.isfinite(cleared_at_raw)
        else None
    )
    raw_ids = data.get("cleared_batch_ids")
    ids: list[str] = []
    if isinstance(raw_ids, list):
        for item in raw_ids:
            if isinstance(item, str) and item.strip():
                ids.append(item)
    return cleared_at, ids[-_MAX_CLEARED_TOMBSTONES:]


def _batch_is_cleared(
    batch: dict[str, Any],
    cleared_at: float | None,
    cleared_ids: set[str] | OrderedDict[str, None],
) -> bool:
    if batch.get("batch_id") in cleared_ids:
        return True
    if cleared_at is None:
        return False
    ts = _batch_created_ts(batch)
    return ts is None or ts < cleared_at


def _trim_tombstones(tombstones: OrderedDict[str, None]) -> None:
    while len(tombstones) > _MAX_CLEARED_TOMBSTONES:
        tombstones.popitem(last=False)


def _check_count(count: Any) -> int:
    if isinstance(count, bool) or not isinstance(count, int) or not MIN_TAKES <= count <= MAX_TAKES:
        raise ValueError(f"count must be an integer between {MIN_TAKES} and {MAX_TAKES}")
    return count


# ---------------------------------------------------------------------------
# Bridge adapter
# ---------------------------------------------------------------------------


class _CallableClient:
    """Gives a plain `fn(method, **params)` the `.call` / `.call_batch` shape sound_design needs."""

    def __init__(self, fn: Callable[..., Any]) -> None:
        self._fn = fn

    def call(self, method: str, **params: Any) -> Any:
        return self._fn(method, **params)

    def call_batch(self, calls: list[tuple[str, dict[str, Any]]]) -> list[dict[str, Any]]:
        rows: list[dict[str, Any]] = []
        for method, params in calls:
            try:
                rows.append({"ok": True, "result": self._fn(method, **params)})
            except CommandNotRun as exc:
                rows.append({"ok": False, "error": str(exc), "not_run": True})
            except Exception as exc:  # noqa: BLE001 - mirror BridgeClient.call_batch rows
                rows.append({"ok": False, "error": str(exc)})
        return rows


def as_client(call_bridge: Any) -> Any:
    """A bridge client (`.call`, `.call_batch`) from a client object or a plain callable."""
    if call_bridge is None:
        return None
    if hasattr(call_bridge, "call"):
        if hasattr(call_bridge, "call_batch"):
            return call_bridge
        return _CallableClient(call_bridge.call)
    if callable(call_bridge):
        return _CallableClient(call_bridge)
    raise ValueError("call_bridge must be a bridge client or a callable(method, **params)")


def _safe_call(client: Any, errors: list[str], method: str, **params: Any) -> Any:
    try:
        res = client.call(method, **params)
    except Exception as exc:  # noqa: BLE001 - collect, never abort a keep/discard halfway
        errors.append(f"{method}: {exc}")
        return None
    if isinstance(res, dict) and res.get("ok") is False:
        errors.append(f"{method}: {res.get('error') or 'failed'}")
    return res


# ---------------------------------------------------------------------------
# Takes store
# ---------------------------------------------------------------------------


def _clean_project_title(raw: Any) -> str | None:
    if not isinstance(raw, str):
        return None
    text = raw.strip()
    if not text:
        return None
    text = re.sub(r"\s*\*+$", "", text).strip()
    if text.casefold().endswith(".flp") and len(text) > 4:
        text = text[:-4].strip()
    return text or None


def _norm_project_path(raw: Any) -> str | None:
    if raw is None:
        return None
    text = str(raw).strip()
    if not text:
        return None
    try:
        resolved = str(Path(text).expanduser().resolve(strict=False))
    except OSError:
        resolved = text
    return resolved.replace("\\", "/").casefold()


def _parse_ownership(raw: Any) -> dict[str, Any] | None:
    if not isinstance(raw, dict):
        return None
    out: dict[str, Any] = {}
    for key in ("session_id", "project_title", "project_path"):
        val = raw.get(key)
        if isinstance(val, str) and val.strip():
            out[key] = val.strip()
    fps = raw.get("pattern_fingerprints")
    if isinstance(fps, dict):
        clean_fps = {
            str(k): str(v).strip()
            for k, v in fps.items()
            if str(k).strip().isdigit() and isinstance(v, str) and v.strip()
        }
        if clean_fps:
            out["pattern_fingerprints"] = clean_fps
    return out or None


def _capture_client_ownership(client: Any) -> dict[str, Any]:
    """Best-effort project identity probe on any bridge client supporting `project.metadata`."""
    out: dict[str, Any] = {}
    if client is None:
        return out
    try:
        meta = client.call("project.metadata")
    except Exception:  # noqa: BLE001
        return out
    if isinstance(meta, dict) and meta.get("ok") is not False:
        title = _clean_project_title(meta.get("title") or meta.get("project_title"))
        if title:
            out["project_title"] = title
        ppath = meta.get("project_path") or meta.get("path")
        if isinstance(ppath, str) and ppath.strip():
            out["project_path"] = ppath.strip()
    return out


def _probe_live_project_for_verification(client: Any, *, need_patterns: bool) -> dict[str, Any]:
    """Query live FL Studio for project identity and optional pattern list to verify take ownership."""
    live: dict[str, Any] = {
        "title": None,
        "path": None,
        "patterns": None,
        "meta_status": "skipped",
        "patterns_status": "skipped",
    }
    if client is None:
        return live
    try:
        meta = client.call("project.metadata")
    except (AssertionError, NotImplementedError):
        live["meta_status"] = "unsupported"
    except Exception:  # noqa: BLE001
        live["meta_status"] = "error"
    else:
        if isinstance(meta, dict) and meta.get("ok") is not False:
            live["meta_status"] = "ok"
            live["title"] = _clean_project_title(meta.get("title") or meta.get("project_title"))
            ppath = meta.get("project_path") or meta.get("path")
            if isinstance(ppath, str) and ppath.strip():
                live["path"] = ppath.strip()
        else:
            live["meta_status"] = "error"
    if need_patterns:
        try:
            plist = client.call("patterns.list")
        except (AssertionError, NotImplementedError):
            live["patterns_status"] = "unsupported"
        except Exception:  # noqa: BLE001
            live["patterns_status"] = "error"
        else:
            if isinstance(plist, dict) and plist.get("ok") is False:
                live["patterns_status"] = "error"
            else:
                rows = (
                    plist.get("patterns")
                    if isinstance(plist, dict)
                    else (plist if isinstance(plist, list) else None)
                )
                if isinstance(rows, list):
                    by_idx: dict[int, str] = {}
                    for row in rows:
                        if not isinstance(row, dict):
                            continue
                        idx = row.get("index")
                        name = row.get("name")
                        if isinstance(idx, int) and not isinstance(idx, bool) and isinstance(name, str):
                            by_idx[idx] = name.strip()
                    live["patterns"] = by_idx
                    live["patterns_status"] = "ok"
                else:
                    live["patterns_status"] = "error"
    return live


def _verify_take_ownership(
    batch: dict[str, Any],
    pattern_indices: list[int],
    client: Any,
    *,
    current_session_id: str,
    flp_path: str | Path | None = None,
    allow_unverified: bool = False,
    clear_patterns: list[int] | None = None,
) -> tuple[bool, str | None]:
    """Verify live FL project & pattern ownership before executing destructive FL mutations.

    Even within the same session, if the batch carries recorded project metadata or pattern
    fingerprints, live FL Studio is probed so switching projects mid-session or encountering
    failed/mismatched pattern verification fails closed before any ``patterns.clear()``.
    Persisted batches loaded from a prior session (or legacy v1.2.1 batches without ownership
    metadata) strictly require both matching project identity and successful pattern
    verification (never falling through on failed ``patterns.list``) unless
    ``allow_unverified=True``.
    """
    if client is None or allow_unverified:
        return True, None
    ownership = _parse_ownership(batch.get("ownership"))
    from_prior = bool(batch.get("from_prior_session"))
    same_session = (
        not from_prior
        and ownership is not None
        and ownership.get("session_id") == current_session_id
    )
    eff_clear = list(pattern_indices) if clear_patterns is None else list(clear_patterns)

    if same_session:
        bound_title = _clean_project_title(ownership.get("project_title"))
        bound_path = ownership.get("project_path")
        bound_fps: dict[str, str] = ownership.get("pattern_fingerprints") or {}
        if flp_path is not None and bound_path:
            if _norm_project_path(flp_path) != _norm_project_path(bound_path):
                return (
                    False,
                    f"project_ownership_mismatch: take batch belongs to {bound_path!r}, "
                    f"not {str(flp_path)!r}",
                )
        need_meta = bool(bound_title or bound_path)
        need_patterns = bool(bound_fps and pattern_indices)
        if not need_meta and not need_patterns:
            return True, None
        live = _probe_live_project_for_verification(client, need_patterns=need_patterns)
        live_title = live["title"]
        live_path = live["path"] or (str(flp_path) if flp_path is not None else None)
        if bound_path:
            if not live_path:
                return (
                    False,
                    f"ownership_unverifiable: batch is bound to project {bound_path!r}, "
                    "but live FL Studio did not report a matching project path",
                )
            if _norm_project_path(bound_path) != _norm_project_path(live_path):
                return (
                    False,
                    f"project_ownership_mismatch: batch belongs to project {bound_path!r}, "
                    f"not currently open project {live_path!r}",
                )
        if bound_title:
            if not live_title:
                return (
                    False,
                    f"ownership_unverifiable: batch is bound to project {bound_title!r}, "
                    "but live FL Studio did not report a project title",
                )
            if bound_title.casefold() != live_title.casefold():
                return (
                    False,
                    f"project_ownership_mismatch: batch belongs to project {bound_title!r}, "
                    f"but FL Studio currently has {live_title!r} open",
                )
        if need_patterns:
            if live["patterns_status"] == "error":
                return (
                    False,
                    "ownership_unverifiable: could not inspect live FL patterns to verify "
                    "pattern ownership fingerprints before patterns.clear()",
                )
            if live["patterns"] is not None:
                for idx in pattern_indices:
                    expected_name = bound_fps.get(str(idx))
                    if not expected_name:
                        continue
                    actual_name = live["patterns"].get(idx)
                    if actual_name is None or actual_name.casefold() != expected_name.casefold():
                        return (
                            False,
                            f"pattern_fingerprint_mismatch: pattern {idx} in live FL Studio is "
                            f"{actual_name!r}, expected take pattern {expected_name!r}",
                        )
        return True, None

    # Prior-session or foreign persisted batch: require verifiable ownership before live FL edits.
    if ownership is None:
        return (
            False,
            "unverified_legacy_take: persisted take batch has no project ownership binding "
            "(legacy v1.2.1 format); refusing to clear or modify live FL Studio patterns",
        )
    bound_title = _clean_project_title(ownership.get("project_title"))
    bound_path = ownership.get("project_path")
    bound_fps = ownership.get("pattern_fingerprints") or {}
    if not bound_title and not bound_path and not bound_fps:
        return (
            False,
            "unverified_persisted_take: persisted take batch carries no project title, path, "
            "or pattern fingerprint; refusing destructive FL Studio edits",
        )

    need_patterns = bool(pattern_indices and (bound_fps or eff_clear))
    live = _probe_live_project_for_verification(client, need_patterns=need_patterns)
    live_title = live["title"]
    live_path = live["path"] or (str(flp_path) if flp_path is not None else None)
    live_patterns = live["patterns"]

    verified_project = False
    if bound_path:
        if not live_path:
            return (
                False,
                f"ownership_unverifiable: batch is bound to project {bound_path!r}, "
                "but live FL Studio did not report a matching project path",
            )
        if _norm_project_path(bound_path) != _norm_project_path(live_path):
            return (
                False,
                f"project_ownership_mismatch: batch belongs to project {bound_path!r}, "
                f"not currently open project {live_path!r}",
            )
        verified_project = True

    if bound_title:
        if not live_title:
            return (
                False,
                f"ownership_unverifiable: batch is bound to project {bound_title!r}, "
                "but live FL Studio did not report a project title",
            )
        if bound_title.casefold() != live_title.casefold():
            return (
                False,
                f"project_ownership_mismatch: batch belongs to project {bound_title!r}, "
                f"but FL Studio currently has {live_title!r} open",
            )
        verified_project = True

    verified_patterns = False
    if need_patterns:
        if live_patterns is None:
            return (
                False,
                "ownership_unverifiable: could not inspect live FL patterns to verify "
                "pattern ownership fingerprints before patterns.clear()",
            )
        clear_set = set(eff_clear)
        for idx in pattern_indices:
            expected_name = bound_fps.get(str(idx))
            if idx in clear_set and not expected_name:
                return (
                    False,
                    f"ownership_unverifiable: persisted take pattern {idx} has no recorded "
                    "pattern fingerprint; refusing patterns.clear()",
                )
            if not expected_name:
                continue
            actual_name = live_patterns.get(idx)
            if actual_name is None or actual_name.casefold() != expected_name.casefold():
                return (
                    False,
                    f"pattern_fingerprint_mismatch: pattern {idx} in live FL Studio is "
                    f"{actual_name!r}, expected take pattern {expected_name!r}",
                )
        verified_patterns = bool(bound_fps)

    if not verified_project and not verified_patterns:
        return (
            False,
            "ownership_unverifiable: could not positively verify persisted take batch ownership "
            "against the currently open FL Studio project",
        )
    return True, None


class TakesStore:
    """Thread-safe record of variation batches and the fate of each take (optionally persisted)."""

    def __init__(
        self,
        max_batches: int = MAX_BATCHES,
        *,
        persist: bool = False,
        state_dir: Path | None = None,
        session_id: str | None = None,
    ) -> None:
        self._lock = threading.RLock()
        self._batches: OrderedDict[str, dict[str, Any]] = OrderedDict()
        self._batch_locks: dict[str, threading.RLock] = {}
        self._cleared_batch_ids: OrderedDict[str, None] = OrderedDict()
        self._cleared_at: float | None = None
        self._max = max(1, int(max_batches))
        self._session_id = (
            session_id.strip()
            if isinstance(session_id, str) and session_id.strip()
            else uuid.uuid4().hex[:12]
        )
        self._persist = bool(persist)
        self._state_dir = Path(state_dir).expanduser() if state_dir is not None else None
        self._load_failed = False
        if self._persist and state_store.is_persistence_enabled():
            self._load_persisted()

    @property
    def session_id(self) -> str:
        return self._session_id

    @staticmethod
    def _parse_persisted_batches(data: Any) -> list[dict[str, Any]]:
        if not isinstance(data, dict):
            return []
        raw_batches = data.get("batches")
        if not isinstance(raw_batches, list):
            return []
        valid: list[dict[str, Any]] = []
        for row in raw_batches:
            if not isinstance(row, dict):
                continue
            batch_id = row.get("batch_id")
            kind = row.get("kind")
            raw_takes = row.get("takes")
            if (
                not isinstance(batch_id, str)
                or not batch_id.strip()
                or kind not in BATCH_KINDS
                or not isinstance(raw_takes, list)
                or not raw_takes
            ):
                continue
            clean_takes: list[dict[str, Any]] = []
            for t in raw_takes:
                if not isinstance(t, dict):
                    continue
                tid = t.get("take_id")
                idx = t.get("index")
                status = t.get("status")
                if (
                    not isinstance(tid, str)
                    or not tid.strip()
                    or isinstance(idx, bool)
                    or not isinstance(idx, int)
                    or status not in TAKE_STATUSES
                ):
                    continue
                take_copy = copy.deepcopy(t)
                take_copy["batch_id"] = batch_id
                clean_takes.append(take_copy)
            if not clean_takes:
                continue
            entry: dict[str, Any] = {
                "batch_id": batch_id,
                "kind": kind,
                "label": str(row.get("label") or ""),
                "created_at": str(row.get("created_at") or _now_iso()),
                "meta": copy.deepcopy(row["meta"]) if isinstance(row.get("meta"), dict) else {},
                "takes": clean_takes,
            }
            ownership = _parse_ownership(row.get("ownership"))
            if ownership is not None:
                entry["ownership"] = ownership
            created_ts_raw = row.get("created_ts")
            if (
                isinstance(created_ts_raw, (int, float))
                and not isinstance(created_ts_raw, bool)
                and math.isfinite(created_ts_raw)
            ):
                entry["created_ts"] = float(created_ts_raw)
            valid.append(entry)
        return valid

    def _recover_failed_load_locked(self) -> bool:
        """Retry reading persisted takes after a startup I/O error. Caller holds ``self._lock``."""
        status, data = state_store.load_state_status(_TAKES_STATE_NAMESPACE, base_dir=self._state_dir)
        if status == "io_error":
            return False
        self._load_failed = False
        if status == "ok":
            disk_cleared_at, disk_cleared_ids = _parse_cleared_meta(data)
            if disk_cleared_at is not None:
                self._cleared_at = (
                    disk_cleared_at
                    if self._cleared_at is None
                    else max(self._cleared_at, disk_cleared_at)
                )
            for bid in disk_cleared_ids:
                self._cleared_batch_ids[bid] = None
                self._cleared_batch_ids.move_to_end(bid)
            _trim_tombstones(self._cleared_batch_ids)
            prior = self._parse_persisted_batches(data)
            if prior:
                merged: OrderedDict[str, dict[str, Any]] = OrderedDict()
                for batch in prior:
                    bid = batch["batch_id"]
                    if bid not in self._batches and not _batch_is_cleared(batch, self._cleared_at, self._cleared_batch_ids):
                        batch["from_prior_session"] = True
                        merged[bid] = batch
                        self._batch_locks.setdefault(bid, threading.RLock())
                for bid, batch in self._batches.items():
                    if not _batch_is_cleared(batch, self._cleared_at, self._cleared_batch_ids):
                        merged[bid] = batch
                while len(merged) > self._max:
                    evicted_id, _ = merged.popitem(last=False)
                    self._batch_locks.pop(evicted_id, None)
                self._batches = merged
                log.info("Merged %d persisted takes batches after an earlier read failure", len(prior))
        return True

    @staticmethod
    def _merge_take_records(
        disk_take: dict[str, Any],
        local_take: dict[str, Any],
        *,
        prefer_local: bool,
    ) -> dict[str, Any]:
        """Merge two versions of the same ``take_id`` without dropping peer resolutions."""
        d_status = str(disk_take.get("status") or "pending")
        l_status = str(local_take.get("status") or "pending")
        d_ts = _take_sort_ts(disk_take)
        l_ts = _take_sort_ts(local_take)

        if d_status == l_status:
            local_wins = l_ts > d_ts or (l_ts == d_ts and prefer_local)
        elif d_status == "pending":
            local_wins = True
        elif l_status == "pending":
            local_wins = False
        else:
            # Conflict between "kept" and "discarded" on the same take_id.
            local_wins = l_ts > d_ts or (l_ts == d_ts and prefer_local)

        winner, other = (local_take, disk_take) if local_wins else (disk_take, local_take)
        merged = copy.deepcopy(other)
        merged.update(copy.deepcopy(winner))
        if disk_take.get("fl_cleared") or local_take.get("fl_cleared"):
            merged["fl_cleared"] = True
        return merged

    @classmethod
    def _merge_batch_records(
        cls,
        disk_batch: dict[str, Any],
        local_batch: dict[str, Any],
        *,
        prefer_local: bool,
    ) -> dict[str, Any]:
        base = copy.deepcopy(local_batch if prefer_local else disk_batch)
        disk_takes = {
            t["take_id"]: t
            for t in (disk_batch.get("takes") or ())
            if isinstance(t, dict) and isinstance(t.get("take_id"), str)
        }
        local_takes = {
            t["take_id"]: t
            for t in (local_batch.get("takes") or ())
            if isinstance(t, dict) and isinstance(t.get("take_id"), str)
        }
        local_kept_ids = {tid for tid, t in local_takes.items() if t.get("status") == "kept"}

        seen_ids: list[str] = list(dict.fromkeys([*disk_takes.keys(), *local_takes.keys()]))
        merged_takes: list[dict[str, Any]] = []
        for tid in seen_ids:
            dt = disk_takes.get(tid)
            lt = local_takes.get(tid)
            if dt is not None and lt is not None:
                merged_takes.append(cls._merge_take_records(dt, lt, prefer_local=prefer_local))
            elif lt is not None:
                merged_takes.append(copy.deepcopy(lt))
            elif dt is not None:
                merged_takes.append(copy.deepcopy(dt))

        # Preserve batch invariant: at most one take is "kept" at a time (handles keep switching).
        kept_takes = [t for t in merged_takes if t.get("status") == "kept"]
        if len(kept_takes) > 1:
            winner_take = max(
                kept_takes,
                key=lambda t: (
                    _take_sort_ts(t),
                    1 if (prefer_local and t.get("take_id") in local_kept_ids) else 0,
                    str(t.get("resolved_at") or ""),
                    str(t.get("take_id") or ""),
                ),
            )
            for t in kept_takes:
                if t is not winner_take:
                    t["status"] = "pending"
                    t.pop("resolved_at", None)
                    t.pop("updated_at", None)

        merged_takes.sort(key=lambda t: (int(t.get("index", 0)), str(t.get("take_id") or "")))
        base["takes"] = merged_takes
        disk_ts = _batch_created_ts(disk_batch)
        local_ts = _batch_created_ts(local_batch)
        if disk_ts is not None and local_ts is not None:
            base["created_ts"] = min(disk_ts, local_ts)
        elif disk_ts is not None:
            base["created_ts"] = disk_ts
        elif local_ts is not None:
            base["created_ts"] = local_ts
        return base

    def _persist_locked(
        self,
        *,
        full_clear: bool = False,
        touched_batch_id: str | None = None,
        is_new_batch: bool = False,
        clear_floor_ts: float = 0.0,
    ) -> None:
        """Persist batches to `state_store`. Caller holds `self._lock`."""
        if not self._persist or not state_store.is_persistence_enabled():
            return
        if full_clear:
            local_tombstones = list(self._cleared_batch_ids.keys())
            local_cleared_at = self._cleared_at
            result_meta: dict[str, Any] = {}

            def _merge_clear(disk: dict[str, Any] | None) -> dict[str, Any]:
                disk_batches = self._parse_persisted_batches(disk)
                disk_cleared_at, disk_cleared_ids = _parse_cleared_meta(disk)
                tombstones: OrderedDict[str, None] = OrderedDict()
                for bid in disk_cleared_ids:
                    tombstones[bid] = None
                    tombstones.move_to_end(bid)
                for db in disk_batches:
                    bid = db["batch_id"]
                    tombstones[bid] = None
                    tombstones.move_to_end(bid)
                for bid in local_tombstones:
                    tombstones[bid] = None
                    tombstones.move_to_end(bid)
                _trim_tombstones(tombstones)

                disk_max_ts = max(
                    (ts for ts in (_batch_created_ts(b) for b in disk_batches) if ts is not None),
                    default=0.0,
                )
                floor_ts = max(clear_floor_ts, disk_max_ts, disk_cleared_at or 0.0, local_cleared_at or 0.0)
                cleared_at = time.time()
                if floor_ts > 0.0 and cleared_at <= floor_ts:
                    cleared_at = floor_ts + 1e-6
                result_meta["cleared_at"] = cleared_at
                result_meta["tombstones"] = list(tombstones.keys())
                out: dict[str, Any] = {"batches": [], "cleared_at": cleared_at}
                if tombstones:
                    out["cleared_batch_ids"] = list(tombstones.keys())
                return out

            try:
                written = state_store.update_state(
                    _TAKES_STATE_NAMESPACE,
                    _merge_clear,
                    base_dir=self._state_dir,
                )
            except OSError as exc:
                log.warning("Could not persist cleared takes state: %s", exc)
                return
            if written is not None and "cleared_at" in result_meta:
                self._cleared_at = result_meta["cleared_at"]
                self._cleared_batch_ids = OrderedDict((bid, None) for bid in result_meta["tombstones"])
            return
        if self._load_failed and not self._recover_failed_load_locked():
            log.warning("Not saving takes state: existing file still cannot be read; refusing to overwrite")
            return

        local_batches = OrderedDict()
        for bid, b in self._batches.items():
            bcopy = copy.deepcopy(b)
            bcopy.pop("from_prior_session", None)
            local_batches[bid] = bcopy
        local_tombstones = list(self._cleared_batch_ids.keys())
        local_cleared_at = self._cleared_at
        synced_meta: dict[str, Any] = {}

        def _merge(disk: dict[str, Any] | None) -> dict[str, Any]:
            disk_batches = self._parse_persisted_batches(disk)
            disk_cleared_at, disk_cleared_ids = _parse_cleared_meta(disk)
            eff_cleared_at = local_cleared_at
            if disk_cleared_at is not None:
                eff_cleared_at = (
                    disk_cleared_at if eff_cleared_at is None else max(eff_cleared_at, disk_cleared_at)
                )
            eff_tombstones: OrderedDict[str, None] = OrderedDict()
            for bid in disk_cleared_ids:
                eff_tombstones[bid] = None
                eff_tombstones.move_to_end(bid)
            for bid in local_tombstones:
                eff_tombstones[bid] = None
                eff_tombstones.move_to_end(bid)
            if is_new_batch and touched_batch_id is not None:
                eff_tombstones.pop(touched_batch_id, None)
            _trim_tombstones(eff_tombstones)

            merged: OrderedDict[str, dict[str, Any]] = OrderedDict()
            for db in disk_batches:
                bid = db["batch_id"]
                if _batch_is_cleared(db, eff_cleared_at, eff_tombstones):
                    continue
                if bid in local_batches:
                    merged[bid] = self._merge_batch_records(
                        db,
                        local_batches[bid],
                        prefer_local=(bid == touched_batch_id),
                    )
                else:
                    merged[bid] = db
            for bid, lb in local_batches.items():
                if bid in merged:
                    continue
                if is_new_batch and bid == touched_batch_id:
                    if eff_cleared_at is not None:
                        lb_ts = _batch_created_ts(lb)
                        if lb_ts is None or lb_ts <= eff_cleared_at:
                            lb["created_ts"] = max(time.time(), eff_cleared_at + 1e-6)
                    merged[bid] = lb
                    continue
                if _batch_is_cleared(lb, eff_cleared_at, eff_tombstones):
                    continue
                merged[bid] = lb
            while len(merged) > self._max:
                merged.popitem(last=False)

            synced_meta["cleared_at"] = eff_cleared_at
            synced_meta["tombstones"] = list(eff_tombstones.keys())
            out: dict[str, Any] = {"batches": list(merged.values())}
            if eff_cleared_at is not None:
                out["cleared_at"] = eff_cleared_at
            if eff_tombstones:
                out["cleared_batch_ids"] = list(eff_tombstones.keys())
            return out

        try:
            written = state_store.update_state(
                _TAKES_STATE_NAMESPACE,
                _merge,
                base_dir=self._state_dir,
            )
        except OSError as exc:
            log.warning("Could not persist takes state: %s", exc)
            return
        if written is not None and synced_meta:
            self._cleared_at = synced_meta["cleared_at"]
            self._cleared_batch_ids = OrderedDict((bid, None) for bid in synced_meta["tombstones"])

    def _load_persisted(self) -> None:
        status, data = state_store.load_state_status(_TAKES_STATE_NAMESPACE, base_dir=self._state_dir)
        if status == "io_error":
            self._load_failed = True
            return
        self._load_failed = False
        if status != "ok":
            return
        disk_cleared_at, disk_cleared_ids = _parse_cleared_meta(data)
        valid = self._parse_persisted_batches(data)
        with self._lock:
            self._cleared_at = disk_cleared_at
            for bid in disk_cleared_ids:
                self._cleared_batch_ids[bid] = None
                self._cleared_batch_ids.move_to_end(bid)
            _trim_tombstones(self._cleared_batch_ids)
            filtered = [
                b for b in valid
                if not _batch_is_cleared(b, self._cleared_at, self._cleared_batch_ids)
            ]
            for batch in filtered[-self._max:]:
                bid = batch["batch_id"]
                batch["from_prior_session"] = True
                self._batches[bid] = batch
                self._batch_locks[bid] = threading.RLock()

    def _get_batch_lock(self, take_id: str) -> threading.RLock:
        with self._lock:
            batch, _take = self._find(take_id)
            batch_id = batch["batch_id"]
            lock = self._batch_locks.get(batch_id)
            if lock is None:
                lock = threading.RLock()
                self._batch_locks[batch_id] = lock
            return lock

    # -- registration and lookup ------------------------------------------------

    def register_batch(
        self,
        *,
        kind: str,
        takes: list[dict[str, Any]],
        label: str = "",
        meta: dict[str, Any] | None = None,
        ownership: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Store a batch; every take gets a `take_id`, a 1-based `index` and status `pending`."""
        if kind not in BATCH_KINDS:
            raise ValueError(f"kind must be one of {', '.join(BATCH_KINDS)}")
        if not takes:
            raise ValueError("A batch needs at least one take")
        batch_id = uuid.uuid4().hex[:10]
        stored_takes: list[dict[str, Any]] = []
        pattern_fps: dict[str, str] = {}
        for i, raw in enumerate(takes, start=1):
            take = {"take_id": f"{batch_id}-{i}", "batch_id": batch_id, "index": i, "status": "pending"}
            for key in _TAKE_KEYS:
                if raw.get(key) is not None:
                    take[key] = copy.deepcopy(raw[key])
            take.setdefault("label", f"Take {i}")
            if take.get("owned_pattern"):
                take.setdefault("fl_cleared", False)
                if take.get("pattern_index") and isinstance(take.get("label"), str) and take["label"].strip():
                    pattern_fps[str(int(take["pattern_index"]))] = take["label"].strip()
            stored_takes.append(take)
        clean_meta = copy.deepcopy(meta or {})
        eff_ownership: dict[str, Any] = {"session_id": self._session_id}
        if isinstance(ownership, dict):
            parsed_own = _parse_ownership(ownership)
            if parsed_own:
                eff_ownership.update(parsed_own)
        if "project_title" not in eff_ownership:
            mt = _clean_project_title(clean_meta.get("project_title"))
            if mt:
                eff_ownership["project_title"] = mt
        if "project_path" not in eff_ownership:
            mp = clean_meta.get("project_path")
            if isinstance(mp, str) and mp.strip():
                eff_ownership["project_path"] = mp.strip()
        if pattern_fps:
            existing_fps = dict(eff_ownership.get("pattern_fingerprints") or {})
            for k, v in pattern_fps.items():
                existing_fps.setdefault(k, v)
            eff_ownership["pattern_fingerprints"] = existing_fps
        batch = {
            "batch_id": batch_id,
            "kind": kind,
            "label": str(label or ""),
            "created_at": _now_iso(),
            "created_ts": time.time(),
            "meta": clean_meta,
            "ownership": eff_ownership,
            "takes": stored_takes,
        }
        with self._lock:
            if self._cleared_at is not None and batch["created_ts"] <= self._cleared_at:
                batch["created_ts"] = self._cleared_at + 1e-6
            self._cleared_batch_ids.pop(batch_id, None)
            self._batches[batch_id] = batch
            self._batch_locks[batch_id] = threading.RLock()
            while len(self._batches) > self._max:
                evicted_id, _ = self._batches.popitem(last=False)
                self._batch_locks.pop(evicted_id, None)
            self._persist_locked(touched_batch_id=batch_id, is_new_batch=True)
            return copy.deepcopy(batch)

    def get_batch(self, batch_id: str) -> dict[str, Any]:
        with self._lock:
            batch = self._batches.get(str(batch_id))
            if batch is None:
                raise ValueError(f"Unknown takes batch {batch_id!r}")
            return copy.deepcopy(batch)

    def _find(self, take_id: str) -> tuple[dict[str, Any], dict[str, Any]]:
        batch_id = str(take_id).rsplit("-", 1)[0]
        batch = self._batches.get(batch_id)
        if batch is not None:
            for take in batch["takes"]:
                if take["take_id"] == take_id:
                    return batch, take
        raise ValueError(f"Unknown take {take_id!r}")

    def list_takes(self, batch_id: str | None = None, include_resolved: bool = False) -> list[dict[str, Any]]:
        """Takes newest batch first. Without `include_resolved`, only `pending` takes are listed."""
        with self._lock:
            if batch_id is not None:
                if batch_id not in self._batches:
                    raise ValueError(f"Unknown takes batch {batch_id!r}")
                batches = [self._batches[batch_id]]
            else:
                batches = list(reversed(self._batches.values()))
            out: list[dict[str, Any]] = []
            for batch in batches:
                for take in batch["takes"]:
                    if include_resolved or take["status"] == "pending":
                        row = copy.deepcopy(take)
                        row["kind"] = batch["kind"]
                        out.append(row)
            return out

    def registered_audio_paths(self) -> set[Path]:
        """Check recording ownership without copying unrelated take and note data."""
        with self._lock:
            return {
                Path(take["audio_path"]) for batch in self._batches.values() for take in batch["takes"]
                if isinstance(take.get("audio_path"), str) and take["audio_path"]
            }

    def clear(self) -> None:
        with self._lock:
            max_local_ts = max(
                (ts for ts in (_batch_created_ts(b) for b in self._batches.values()) if ts is not None),
                default=0.0,
            )
            for bid in self._batches:
                self._cleared_batch_ids[bid] = None
                self._cleared_batch_ids.move_to_end(bid)
            _trim_tombstones(self._cleared_batch_ids)
            floor_ts = max(max_local_ts, self._cleared_at or 0.0)
            cleared_at = time.time()
            if floor_ts > 0.0 and cleared_at <= floor_ts:
                cleared_at = floor_ts + 1e-6
            self._cleared_at = cleared_at
            self._batches.clear()
            self._batch_locks.clear()
            self._load_failed = False
            self._persist_locked(full_clear=True, clear_floor_ts=max_local_ts)

    # -- resolution -------------------------------------------------------------

    def keep_take(
        self,
        take_id: str,
        *,
        call_bridge: Any = None,
        discard_others: bool = True,
        log_memory: bool = True,
        flp_path: str | Path | None = None,
        allow_unverified: bool = False,
        before_discard: Callable[[dict[str, Any], str], bool] | None = None,
    ) -> dict[str, Any]:
        """Keep one take and apply it in FL; then optionally discard its pending siblings.

        With `call_bridge`, a compose take's pattern is selected (and discarded siblings'
        generated patterns are cleared); a plugin take's snapshot is restored onto its
        plugin. Persisted batches from a prior session (or legacy batches without
        ownership metadata) must verify against the currently open FL project before
        executing destructive FL calls, unless `allow_unverified=True`.

        The siblings go last. When FL doesn't take the winner, or `before_discard(take, kind)`
        returns False or raises, they stay pending with their patterns, so nothing is lost
        and keeping the take again finishes the job.
        """
        client = as_client(call_bridge)
        batch_lock = self._get_batch_lock(take_id)
        failure: Exception | None = None
        errors: list[str] = []
        warnings: list[str] = []
        applied: dict[str, Any] = {}
        ownership_verified = True
        ownership_mismatch = False
        with batch_lock:
            with self._lock:
                batch, take = self._find(take_id)
                if take["status"] == "discarded":
                    raise ValueError(f"Take {take_id} was discarded; generate a new batch instead")
                already = take["status"] == "kept"
                max_prev_ts = max((_take_sort_ts(t) for t in batch["takes"]), default=0.0)
                now_ts = max(time.time(), max_prev_ts + 1e-6) if max_prev_ts > 0.0 else time.time()
                for other in batch["takes"]:
                    if other is not take and other["status"] == "kept":
                        other["status"] = "pending"
                        other.pop("resolved_at", None)
                        other.pop("updated_at", None)
                take["status"] = "kept"
                take["resolved_at"] = _now_iso()
                take["updated_at"] = now_ts
                discarded: list[str] = []
                others = [o for o in batch["takes"] if o is not take] if discard_others else []
                to_clear = [copy.deepcopy(o) for o in others
                            if o["status"] in ("pending", "discarded") and o.get("owned_pattern")
                            and o.get("pattern_index") and not o.get("fl_cleared")]
                batch_view = copy.deepcopy(batch)
                take_view = copy.deepcopy(take)
                self._persist_locked(touched_batch_id=batch["batch_id"])

            cleared_ids: set[str] = set()
            cleared_patterns: list[int] = []
            has_live_fl_target = bool(
                to_clear
                or (batch_view["kind"] == "compose" and take_view.get("pattern_index"))
                or (batch_view["kind"] == "plugin" and take_view.get("snapshot_name"))
            )
            if client is not None and has_live_fl_target:
                clear_patterns = [int(o["pattern_index"]) for o in to_clear]
                check_patterns = list(clear_patterns)
                if batch_view["kind"] == "compose" and take_view.get("pattern_index"):
                    check_patterns.append(int(take_view["pattern_index"]))
                ownership_verified, mismatch_reason = _verify_take_ownership(
                    batch_view,
                    check_patterns,
                    client,
                    current_session_id=self._session_id,
                    flp_path=flp_path,
                    allow_unverified=allow_unverified,
                    clear_patterns=clear_patterns,
                )
                if not ownership_verified:
                    ownership_mismatch = True
                    msg = mismatch_reason or "ownership_mismatch: could not verify take ownership"
                    errors.append(msg)
                    warnings.append(
                        f"Refused to execute live FL Studio pattern/plugin edits: {msg}"
                    )
                else:
                    if batch_view["kind"] == "compose" and take_view.get("pattern_index"):
                        err_before = len(errors)
                        idx = int(take_view["pattern_index"])
                        _safe_call(client, errors, "patterns.select", index=idx)
                        if len(errors) == err_before:
                            applied["selected_pattern"] = idx
                    elif batch_view["kind"] == "plugin" and take_view.get("snapshot_name"):
                        meta = batch_view["meta"]
                        try:
                            res = restore_snapshot(
                                client, take_view["snapshot_name"], index=int(meta["index"]),
                                slot=int(meta.get("slot", -1)), location=str(meta.get("location", "channel")),
                                undo_name=f"fLMCP keep {take_view.get('label') or take_id}",
                            )
                            applied["restore"] = res
                            if not isinstance(res, dict) or not res.get("ok") or res.get("failed"):
                                failed_n = res.get("failed") if isinstance(res, dict) else None
                                detail = (res.get("error") if isinstance(res, dict) else None) or (
                                    f"{failed_n} parameter write(s) failed" if failed_n else "restore failed"
                                )
                                errors.append(f"restore {take_view['snapshot_name']}: {detail}")
                        except Exception as exc:  # noqa: BLE001
                            errors.append(f"restore {take_view['snapshot_name']}: {exc}")

            in_place = ownership_mismatch or not errors
            if in_place and before_discard is not None:
                try:
                    in_place = before_discard(take_view, batch_view["kind"])
                except Exception as exc:  # noqa: BLE001 - raised again below, once the decision is logged
                    in_place, failure = False, exc
            if others and not in_place:
                warnings.append("The other takes were left alone, because the kept take is not in place yet.")
            elif others:
                with self._lock:
                    cur_batch = self._batches.get(batch_view["batch_id"])
                    for other in cur_batch["takes"] if cur_batch is not None else ():
                        if other["take_id"] != take_view["take_id"] and other["status"] == "pending":
                            other["status"] = "discarded"
                            other["resolved_at"] = take_view["resolved_at"]
                            other["updated_at"] = now_ts
                            discarded.append(other["take_id"])
                    if discarded:
                        self._persist_locked(touched_batch_id=batch_view["batch_id"])
                if client is not None and not ownership_mismatch:
                    for other in to_clear:
                        err_before = len(errors)
                        idx = int(other["pattern_index"])
                        _safe_call(client, errors, "patterns.clear", index=idx)
                        if len(errors) == err_before:
                            cleared_ids.add(other["take_id"])
                            cleared_patterns.append(idx)
                    if cleared_patterns:
                        applied["cleared_patterns"] = cleared_patterns

            if cleared_ids:
                with self._lock:
                    cur_batch = self._batches.get(batch_view["batch_id"])
                    if cur_batch is not None:
                        for other in cur_batch["takes"]:
                            if other["take_id"] in cleared_ids:
                                other["fl_cleared"] = True
                        self._persist_locked(touched_batch_id=batch_view["batch_id"])

        memory_path: str | None = None
        if log_memory and not already and not ownership_mismatch:
            memory_path = _log_decision(batch_view, take_view, len(discarded), flp_path, warnings)
        if failure is not None:
            raise failure
        out: dict[str, Any] = {
            "ok": not errors,
            "take": take_view,
            "batch_id": batch_view["batch_id"],
            "kind": batch_view["kind"],
            "already_kept": already,
            "discarded": discarded,
            "applied": applied,
            "bridge_errors": errors,
            "memory_path": memory_path,
            "warnings": warnings,
            "ownership_verified": ownership_verified,
        }
        if ownership_mismatch:
            out["fl_applied"] = False
            out["ownership_mismatch"] = True
        return out

    def discard_take(
        self,
        take_id: str,
        *,
        call_bridge: Any = None,
        allow_unverified: bool = False,
    ) -> dict[str, Any]:
        """Discard one take; with `call_bridge`, clear the pattern this engine made for it.

        Persisted batches from a prior session (or legacy batches without ownership
        metadata) must verify against the currently open FL project before clearing
        any live FL pattern, unless `allow_unverified=True`.
        """
        client = as_client(call_bridge)
        batch_lock = self._get_batch_lock(take_id)
        errors: list[str] = []
        warnings: list[str] = []
        cleared: int | None = None
        ownership_verified = True
        ownership_mismatch = False
        with batch_lock:
            with self._lock:
                batch, take = self._find(take_id)
                if take["status"] == "kept":
                    raise ValueError(f"Take {take_id} is the kept take; keep another take first")
                take["status"] = "discarded"
                take.setdefault("resolved_at", _now_iso())
                prev_ts = _take_sort_ts(take)
                take["updated_at"] = max(time.time(), prev_ts + 1e-6) if prev_ts > 0.0 else time.time()
                need_clear = bool(
                    take.get("owned_pattern") and take.get("pattern_index") and not take.get("fl_cleared")
                )
                pattern_idx = int(take["pattern_index"]) if need_clear else None
                batch_id = batch["batch_id"]
                batch_view = copy.deepcopy(batch)
                take_view = copy.deepcopy(take)
                kind = batch["kind"]
                self._persist_locked(touched_batch_id=batch_id)
            if client is not None and need_clear and pattern_idx is not None:
                ownership_verified, mismatch_reason = _verify_take_ownership(
                    batch_view,
                    [pattern_idx],
                    client,
                    current_session_id=self._session_id,
                    allow_unverified=allow_unverified,
                    clear_patterns=[pattern_idx],
                )
                if not ownership_verified:
                    ownership_mismatch = True
                    msg = mismatch_reason or "ownership_mismatch: could not verify take ownership"
                    errors.append(msg)
                    warnings.append(f"Refused to clear live FL Studio pattern {pattern_idx}: {msg}")
                else:
                    err_before = len(errors)
                    _safe_call(client, errors, "patterns.clear", index=pattern_idx)
                    if len(errors) == err_before:
                        cleared = pattern_idx
                        take_view["fl_cleared"] = True
                        with self._lock:
                            cur_batch = self._batches.get(batch_id)
                            if cur_batch is not None:
                                for t in cur_batch["takes"]:
                                    if t["take_id"] == take_id:
                                        t["fl_cleared"] = True
                                        break
                                self._persist_locked(touched_batch_id=batch_id)
        out: dict[str, Any] = {
            "ok": not errors,
            "take": take_view,
            "kind": kind,
            "cleared_pattern": cleared,
            "bridge_errors": errors,
            "ownership_verified": ownership_verified,
        }
        if warnings:
            out["warnings"] = warnings
        if ownership_mismatch:
            out["fl_applied"] = False
            out["ownership_mismatch"] = True
        return out

    # -- session console --------------------------------------------------------

    def console_takes_payload(self, limit: int = 24) -> list[dict[str, Any]]:
        """Compact rows for the Session Console's Takes panel, newest batch first."""
        rows: list[dict[str, Any]] = []
        with self._lock:
            for batch in reversed(self._batches.values()):
                for take in batch["takes"]:
                    row: dict[str, Any] = {
                        "take_id": take["take_id"],
                        "batch_id": batch["batch_id"],
                        "kind": batch["kind"],
                        "batch_label": batch["label"],
                        "label": take.get("label"),
                        "index": take["index"],
                        "status": take["status"],
                        "seed": take.get("seed"),
                        "summary": _take_summary(batch["kind"], take),
                        "created_at": batch["created_at"],
                    }
                    for key in ("pattern_index", "snapshot_name", "audio_path"):
                        if take.get(key) is not None:
                            row[key] = take[key]
                    rows.append(row)
                    if len(rows) >= limit:
                        return rows
        return rows


def _take_summary(kind: str, take: dict[str, Any]) -> str:
    if kind == "compose":
        parts = [f"{take.get('note_count', 0)} notes"]
        if take.get("treatment"):
            parts.append(str(take["treatment"]).replace("_", " "))
        if take.get("density") is not None:
            parts.append(f"density {take['density']:.2f}")
        return ", ".join(parts)
    summary = take.get("param_summary") or {}
    top = ", ".join(f"{c['control']} {c['delta']:+.2f}" for c in (summary.get("top") or [])[:3])
    return f"{summary.get('changed', 0)} params" + (f" ({top})" if top else "")


def _log_decision(batch: dict[str, Any], take: dict[str, Any], discarded: int,
                  flp_path: str | Path | None, warnings: list[str]) -> str | None:
    try:
        from . import project_memory

        meta = batch.get("meta") or {}
        what = meta.get("role") or meta.get("plugin") or batch["kind"]
        summary = f"Kept {take.get('label') or take['take_id']} of {len(batch['takes'])} {what} takes"
        details = {
            "batch_id": batch["batch_id"], "take_id": take["take_id"], "kind": batch["kind"],
            "seed": take.get("seed"), "discarded": discarded,
        }
        for key in ("pattern_index", "snapshot_name", "treatment", "density"):
            if take.get(key) is not None:
                details[key] = take[key]
        category = "composition" if batch["kind"] == "compose" else "sound_design"
        project_memory.update_project_memory(
            flp_path=flp_path,
            updater=lambda memory: project_memory.record_decision(memory, category, summary, details=details),
        )
        return str(project_memory.memory_path(flp_path))
    except (OSError, ValueError, TimeoutError) as exc:
        warnings.append(f"Couldn't log the decision to project memory: {exc}")
        return None


_STORE: TakesStore | None = None
_STORE_LOCK = threading.Lock()


def get_takes_store() -> TakesStore:
    """The process-wide takes store shared by the tools and the Session Console."""
    global _STORE
    with _STORE_LOCK:
        if _STORE is None:
            _STORE = TakesStore(persist=state_store.env_requests_persistence())
        return _STORE


def configure_takes_store(
    *,
    persist: bool = True,
    state_dir: Path | None = None,
    max_batches: int = MAX_BATCHES,
) -> TakesStore:
    """Configure and replace the process-wide takes store with explicit persistence settings."""
    global _STORE
    with _STORE_LOCK:
        _STORE = TakesStore(max_batches=max_batches, persist=persist, state_dir=state_dir)
        return _STORE


def reset_takes_store(*, clear_persisted: bool = False) -> None:
    """Reset the process-wide takes store (optionally removing its persisted state file)."""
    global _STORE
    with _STORE_LOCK:
        prev = _STORE
        _STORE = None
    if clear_persisted:
        if prev is not None and prev._persist:
            state_store.clear_state(_TAKES_STATE_NAMESPACE, base_dir=prev._state_dir)
        elif prev is None and state_store.env_requests_persistence():
            state_store.clear_state(_TAKES_STATE_NAMESPACE)


# ---------------------------------------------------------------------------
# Compose variations
# ---------------------------------------------------------------------------


def default_context(*, key: str = "A", scale: str = "minor", bars: int = 4) -> dict[str, Any]:
    """A plain i–VI–III–VII (minor) or I–V–vi–IV (major) context for composing without source notes."""
    raw_key = str(key or "A").strip().replace("♯", "#").replace("♭", "b")
    m = re.fullmatch(r"([A-Ga-g])\s*([#b]?)\s*(.*)", raw_key)
    if not m:
        raise ValueError(f"Unknown key {key!r}")
    note_letter, acc, suffix = m.group(1).upper(), m.group(2), m.group(3).strip().lower()
    base = {"C": 0, "D": 2, "E": 4, "F": 5, "G": 7, "A": 9, "B": 11}[note_letter]
    root_pc = (base + (1 if acc == "#" else -1 if acc == "b" else 0)) % 12
    if suffix:
        if suffix in ("maj", "major", "ma", "ionian") or suffix.startswith("maj"):
            scale = "major"
        elif suffix in ("m", "min", "minor", "mi", "-", "aeolian") or suffix.startswith("min"):
            scale = "minor"
        else:
            raise ValueError(f"Unknown scale suffix in key {key!r}")
    else:
        scale = "major" if str(scale).lower().startswith("maj") else "minor"
    if scale == "minor":
        degrees = ((0, "min"), (8, "maj"), (3, "maj"), (10, "maj"))
    else:
        degrees = ((0, "maj"), (7, "maj"), (9, "min"), (5, "maj"))
    chords = []
    for bar in range(bars):
        offset, quality = degrees[bar % len(degrees)]
        pc = (root_pc + offset) % 12
        ivs = (0, 3, 7) if quality == "min" else (0, 4, 7)
        chords.append({
            "bar": bar, "chord": _NOTE_NAMES[pc] + ("m" if quality == "min" else ""), "root": _NOTE_NAMES[pc],
            "root_pc": pc, "quality": quality, "pcs": sorted((pc + i) % 12 for i in ivs), "score": 0.0,
            "inferred": True,
        })
    return {
        "ok": True, "bars": bars, "beats_per_bar": 4.0,
        "key": {"root": _NOTE_NAMES[root_pc], "root_pc": root_pc, "scale": scale, "confidence": 0.0},
        "chords": chords, "progression_summary": " | ".join(c["chord"] for c in chords),
        "groove": {}, "melodic_gaps": [], "pitch_range": {},
    }


def _slide_overlaps_carrier(slide: dict[str, Any], carrier: dict[str, Any], eps: float = 1e-6) -> bool:
    """True when an FL native slide note (`slide=True`) overlaps a same-color carrier note."""
    if int(slide.get("color", 0)) != int(carrier.get("color", 0)):
        return False
    c0 = float(carrier["time_bars"])
    c1 = c0 + float(carrier["duration_bars"])
    s0 = float(slide["time_bars"])
    return c0 - eps <= s0 < c1 - eps


def _clamp_slide_to_span(
    slide: dict[str, Any],
    span_start: float,
    span_end: float,
    *,
    shift: float = 0.0,
) -> dict[str, Any] | None:
    """Return a copy of `slide` shifted by `shift` and clamped strictly inside `[span_start, span_end]`."""
    min_dur = 1.0 / 64.0
    if span_end - span_start < min_dur - 1e-9:
        return None
    s0 = max(span_start, float(slide["time_bars"]) + shift)
    if s0 > span_end - min_dur:
        s0 = max(span_start, span_end - min_dur)
    s_dur = max(min_dur, min(float(slide["duration_bars"]), span_end - s0))
    return {**slide, "time_bars": s0, "duration_bars": s_dur}


def _clean(notes: list[dict[str, Any]], bars: int) -> list[dict[str, Any]]:
    out = []
    min_dur = 1.0 / 64.0
    for n in notes:
        t = round(float(n["time_bars"]), 5)
        if t < 0.0 or t >= bars:
            continue
        if n.get("slide") and bars - t < min_dur:
            t = round(max(0.0, float(bars) - min_dur), 5)
        d = max(min_dur, min(float(n["duration_bars"]), bars - t))
        out.append({**n, "midi": max(0, min(127, int(n["midi"]))), "time_bars": t,
                    "duration_bars": round(d, 5), "velocity": round(max(0.05, min(1.0, float(n["velocity"]))), 3)})
    out.sort(key=lambda x: (x["time_bars"], x["midi"]))
    return out


def _treat(notes: list[dict[str, Any]], treatment: str, rng: random.Random, bars: int) -> list[dict[str, Any]]:
    notes = [dict(n) for n in notes]
    if treatment == "as_written" or not notes:
        return notes
    if treatment == "octave_up":
        return [{**n, "midi": n["midi"] + 12} if i % 3 != 2 else n for i, n in enumerate(notes)]
    if treatment == "octave_ghosts":
        ghosts = [{**n, "midi": n["midi"] + 12, "time_bars": n["time_bars"] + 0.125,
                   "duration_bars": 1 / 16, "velocity": n["velocity"] * 0.55, "slide": False}
                  for n in notes if not n.get("slide") and n["duration_bars"] >= 0.2]
        return notes + ghosts
    if treatment == "staccato":
        slides = [n for n in notes if n.get("slide")]
        updated_carriers: list[dict[str, Any]] = []
        carrier_map: dict[int, dict[str, Any]] = {}
        for idx, n in enumerate(notes):
            if n.get("slide"):
                continue
            orig_dur = float(n["duration_bars"])
            c0 = float(n["time_bars"])
            new_dur = min(orig_dur, 1 / 16)
            for s in slides:
                if _slide_overlaps_carrier(s, n):
                    s1 = float(s["time_bars"]) + float(s["duration_bars"])
                    new_dur = max(new_dur, min(float(bars) - c0, s1 - c0))
            upd = {**n, "duration_bars": new_dur}
            updated_carriers.append(upd)
            carrier_map[idx] = upd
        out: list[dict[str, Any]] = []
        for idx, n in enumerate(notes):
            if not n.get("slide"):
                out.append(carrier_map[idx])
            else:
                covering = [c for c in updated_carriers if _slide_overlaps_carrier(n, c)]
                if covering:
                    best_c = max(covering, key=lambda c: float(c["time_bars"]) + float(c["duration_bars"]))
                    c0 = float(best_c["time_bars"])
                    c1 = c0 + float(best_c["duration_bars"])
                    clamped = _clamp_slide_to_span(n, c0, c1)
                    if clamped is not None:
                        out.append(clamped)
        return out
    if treatment == "legato":
        carriers = [n for n in notes if not n.get("slide")]
        slides = [n for n in notes if n.get("slide")]
        carrier_starts = sorted({float(n["time_bars"]) for n in (carriers or notes)})
        updated_carriers = []
        carrier_map = {}
        for idx, n in enumerate(notes):
            if n.get("slide"):
                continue
            c0 = float(n["time_bars"])
            nxt = next((s for s in carrier_starts if s > c0 + 1e-6), float(bars))
            new_dur = max(float(n["duration_bars"]), nxt - c0)
            for s in slides:
                if _slide_overlaps_carrier(s, n):
                    s1 = float(s["time_bars"]) + float(s["duration_bars"])
                    new_dur = max(new_dur, s1 - c0)
            new_dur = min(new_dur, max(1.0 / 64.0, float(bars) - c0))
            upd = {**n, "duration_bars": new_dur}
            updated_carriers.append(upd)
            carrier_map[idx] = upd
        out = []
        for idx, n in enumerate(notes):
            if not n.get("slide"):
                out.append(carrier_map[idx])
            else:
                covering = [c for c in updated_carriers if _slide_overlaps_carrier(n, c)]
                if covering:
                    best_c = max(covering, key=lambda c: float(c["time_bars"]) + float(c["duration_bars"]))
                    c0 = float(best_c["time_bars"])
                    c1 = c0 + float(best_c["duration_bars"])
                    clamped = _clamp_slide_to_span(n, c0, c1)
                    if clamped is not None:
                        out.append(clamped)
        return out
    if treatment == "sparse":
        slides = [n for n in notes if n.get("slide")]
        kept_carriers: list[dict[str, Any]] = []
        kept_carrier_indices: set[int] = set()
        first_carrier_idx: int | None = None
        carrier_ordinal = 0
        for idx, n in enumerate(notes):
            if n.get("slide"):
                continue
            if first_carrier_idx is None:
                first_carrier_idx = idx
            has_slide = any(_slide_overlaps_carrier(s, n) for s in slides)
            if abs(n["time_bars"] - round(n["time_bars"])) < 1e-6 or carrier_ordinal % 2 == 0 or has_slide:
                kept_carriers.append(n)
                kept_carrier_indices.add(idx)
            carrier_ordinal += 1
        if not kept_carriers and first_carrier_idx is not None:
            kept_carriers.append(notes[first_carrier_idx])
            kept_carrier_indices.add(first_carrier_idx)
        kept: list[dict[str, Any]] = []
        for idx, n in enumerate(notes):
            if not n.get("slide"):
                if idx in kept_carrier_indices:
                    kept.append(n)
            else:
                covering = [c for c in kept_carriers if _slide_overlaps_carrier(n, c)]
                if covering:
                    best_c = max(covering, key=lambda c: float(c["time_bars"]) + float(c["duration_bars"]))
                    c0 = float(best_c["time_bars"])
                    c1 = min(float(bars), c0 + float(best_c["duration_bars"]))
                    clamped = _clamp_slide_to_span(n, c0, c1)
                    if clamped is not None:
                        kept.append(clamped)
        return kept or notes[:1]
    if treatment in ("push", "laid_back"):
        is_push = treatment == "push"
        # Tuple: (orig_carrier, orig_c0, orig_c1, new_c0, new_c1, delta)
        carrier_records: list[tuple[dict[str, Any], float, float, float, float, float]] = []
        shifted_carriers: dict[int, dict[str, Any]] = {}
        min_dur = 1.0 / 64.0
        for idx, n in enumerate(notes):
            if n.get("slide"):
                continue
            c0 = float(n["time_bars"])
            c_dur = float(n["duration_bars"])
            c1 = c0 + c_dur
            off_downbeat = (
                abs(c0 * 4 - round(c0 * 4)) < 1e-6
                and abs(c0 - round(c0)) >= 1e-6
            )
            if off_downbeat:
                if is_push:
                    new_c0 = max(0.0, c0 - 1 / 16)
                else:
                    max_c0 = max(c0, float(bars) - max(min(c_dur, 1 / 16), min_dur))
                    new_c0 = min(c0 + 1 / 16, max_c0)
            else:
                new_c0 = c0
            delta = new_c0 - c0
            new_dur = max(min_dur, min(c_dur, float(bars) - new_c0)) if new_c0 < float(bars) else c_dur
            new_c1 = min(float(bars), new_c0 + new_dur)
            upd = {**n, "time_bars": new_c0, "duration_bars": new_dur}
            shifted_carriers[idx] = upd
            carrier_records.append((n, c0, c1, new_c0, new_c1, delta))
        out = []
        for idx, n in enumerate(notes):
            if not n.get("slide"):
                out.append(shifted_carriers[idx])
                continue
            s0 = float(n["time_bars"])
            s1 = s0 + float(n["duration_bars"])
            matches = [rec for rec in carrier_records if _slide_overlaps_carrier(n, rec[0])]
            if not matches:
                continue
            # Prefer a carrier that fully contained the original slide, breaking ties by latest start <= s0.
            best = max(matches, key=lambda r: (s1 <= r[2] + 1e-6, r[1]))
            _, _, _, new_c0, new_c1, delta = best
            clamped = _clamp_slide_to_span(n, new_c0, new_c1, shift=delta)
            if clamped is not None:
                out.append(clamped)
        return out
    if treatment in ("stabs", "restrike"):
        grid = (0.0, 0.1875, 0.375, 0.625, 0.8125) if treatment == "stabs" else (0.0, 0.25, 0.5, 0.75)
        out = []
        for n in notes:
            if n.get("slide"):
                continue
            bar = int(n["time_bars"])
            for g in grid:
                t = bar + g
                if n["time_bars"] - 1e-6 <= t < n["time_bars"] + n["duration_bars"]:
                    out.append({**n, "time_bars": t, "duration_bars": 1 / 8 if treatment == "stabs" else 0.2,
                                "velocity": n["velocity"] * (1.0 if g == 0.0 else 0.8)})
        return out or notes
    if treatment == "arp":
        by_time: dict[float, list[dict[str, Any]]] = {}
        for n in notes:
            if n.get("slide"):
                continue
            by_time.setdefault(n["time_bars"], []).append(n)
        out = []
        for t, chord in by_time.items():
            chord.sort(key=lambda x: x["midi"])
            span = max(c["duration_bars"] for c in chord)
            steps = max(1, int(span * 16 // 2))
            for k in range(steps):
                src = chord[k % len(chord)]
                out.append({**src, "time_bars": t + k / 8, "duration_bars": 1 / 8,
                            "velocity": src["velocity"] * (0.95 if k % 2 == 0 else 0.75)})
        return out
    if treatment == "open_voicing":
        by_time = {}
        slides = []
        for n in notes:
            if n.get("slide"):
                slides.append(n)
            else:
                by_time.setdefault(n["time_bars"], []).append(n)
        out = []
        for chord in by_time.values():
            chord.sort(key=lambda x: x["midi"])
            for i, n in enumerate(chord):
                out.append({**n, "midi": n["midi"] + (12 if i == 1 and len(chord) >= 3 else 0)})
        return out + slides
    raise ValueError(f"Unknown treatment {treatment!r}")


def _mutate(notes: list[dict[str, Any]], rng: random.Random) -> list[dict[str, Any]]:
    """A small seeded change used only to break a tie between identical takes."""
    out = [dict(n) for n in notes]
    if not out:
        return out
    for _ in range(max(1, len(out) // 4)):
        i = rng.randrange(len(out))
        if out[i].get("slide"):
            out[i]["midi"] = out[i]["midi"] + rng.choice((-12, 12))
            continue
        if rng.random() < 0.5:
            orig_t = float(out[i]["time_bars"])
            orig_end = orig_t + float(out[i]["duration_bars"])
            orig_col = int(out[i].get("color", 0))
            new_t = max(0.0, orig_t + rng.choice((-1, 1)) / 16)
            dt = new_t - orig_t
            out[i]["time_bars"] = new_t
            if dt != 0.0:
                for other in out:
                    if (
                        other.get("slide")
                        and int(other.get("color", 0)) == orig_col
                        and orig_t - 1e-6 <= float(other["time_bars"]) < orig_end - 1e-6
                    ):
                        other["time_bars"] = max(new_t, float(other["time_bars"]) + dt)
        else:
            out[i]["midi"] = out[i]["midi"] + rng.choice((-12, 12))
    return out


def _fingerprint(notes: list[dict[str, Any]]) -> tuple[tuple[int, int, int], ...]:
    return tuple(sorted((round(n["time_bars"] * 16), int(n["midi"]), round(n["duration_bars"] * 16))
                        for n in notes))


def _notes_preview(notes: list[dict[str, Any]], limit: int = 8) -> list[str]:
    return [f"{_NOTE_NAMES[n['midi'] % 12]}{n['midi'] // 12 - 1}@{n['time_bars']:.3g}" for n in notes[:limit]]


def _capture(capture_fn: Callable[..., Any] | None, take: dict[str, Any], output_dir: Path | None,
             warnings: list[str]) -> str | None:
    if capture_fn is None:
        return None
    try:
        res = capture_fn(take, output_dir=output_dir)
    except Exception as exc:  # noqa: BLE001 - a failed capture leaves the take usable
        warnings.append(f"Capturing {take.get('label')} failed: {exc}")
        return None
    if isinstance(res, dict):
        if res.get("ok") is False:
            warnings.append(f"Capturing {take.get('label')} failed: {res.get('error')}")
            return None
        res = res.get("audio_path") or res.get("path")
    return str(res) if res else None


def _media_for(takes: list[dict[str, Any]], warnings: list[str]) -> list[dict[str, Any]]:
    media: list[dict[str, Any]] = []
    paths = [t for t in takes if t.get("audio_path")]
    if not paths:
        return media
    from . import mcp_ux

    for take in paths:
        try:
            media.append(mcp_ux.make_media_entry("audio", take["audio_path"], label=str(take.get("label") or "")))
        except (OSError, ValueError) as exc:
            warnings.append(f"Couldn't attach audio for {take.get('label')}: {exc}")
    return media


def _console_meta() -> dict[str, Any]:
    try:
        from . import session_console

        return {"resource_uri": session_console.CONSOLE_RESOURCE_URI}
    except Exception:  # noqa: BLE001 - the console is optional
        return {}


def generate_compose_variations(
    *,
    role: str,
    count: int = 3,
    source_notes: list[dict[str, Any]] | None = None,
    kick_notes: list[dict[str, Any]] | None = None,
    bass_notes: list[dict[str, Any]] | None = None,
    bars: int = 4,
    density: float = 0.6,
    seed_base: int = 100,
    call_bridge: Any = None,
    stage_notes_fn: Callable[..., Any] | None = None,
    capture_fn: Callable[..., Any] | None = None,
    target_channel: int | None = None,
    base_pattern: int | None = None,
    output_dir: str | Path | None = None,
    dry_run: bool = False,
    key: str | None = None,
    scale: str = "minor",
    store: TakesStore | None = None,
) -> dict[str, Any]:
    """Generate `count` (2–6) distinct companion parts and register them as a takes batch.

    `role` is a `compose_companion` role. `source_notes` (Piano Roll / generator notes) give
    the harmonic context; without them a plain progression in `key`/`scale` is used. For
    `drum_variation`, `source_notes` are the drum notes to vary and are required.

    Staging happens only when not `dry_run` and both `call_bridge` and `stage_notes_fn` are
    given: each take goes into its own pattern named `<role>_v<n>` (a clone of
    `base_pattern`, 1-based, or a new pattern), through
    `stage_notes_fn(notes, channel=target_channel, pattern=index)`. `capture_fn(take,
    output_dir=...)` may return an audio path (or a dict with `path`) to audition the take.
    """
    from . import compose_context

    if role not in COMPOSE_ROLES:
        raise ValueError(f"role must be one of {', '.join(COMPOSE_ROLES)}")
    count = _check_count(count)
    if isinstance(bars, bool) or not isinstance(bars, int) or not 1 <= bars <= 64:
        raise ValueError("bars must be an integer between 1 and 64")
    if isinstance(density, bool) or not isinstance(density, (int, float)) or not 0.05 <= float(density) <= 1.0:
        raise ValueError("density must be between 0.05 and 1.0")
    if base_pattern is not None and (isinstance(base_pattern, bool) or not isinstance(base_pattern, int)
                                     or base_pattern < 1):
        raise ValueError("base_pattern is a 1-based pattern number")
    if role == "drum_variation" and not source_notes:
        raise ValueError("drum_variation needs the drum notes to vary in source_notes")
    max_input_notes = 8192
    if source_notes is not None:
        if not isinstance(source_notes, (list, tuple)):
            raise ValueError("source_notes must be a list of note objects")
        if len(source_notes) > max_input_notes:
            raise ValueError(
                f"source_notes exceeds maximum of {max_input_notes} notes (got {len(source_notes)})"
            )
    if kick_notes is not None:
        if not isinstance(kick_notes, (list, tuple)):
            raise ValueError("kick_notes must be a list of note objects")
        if len(kick_notes) > max_input_notes:
            raise ValueError(
                f"kick_notes exceeds maximum of {max_input_notes} notes (got {len(kick_notes)})"
            )

    warnings: list[str] = []
    if source_notes:
        context = compose_context.analyze_musical_context(source_notes, bars=bars, bass_notes=bass_notes)
    else:
        context = default_context(key=key or "A", scale=scale, bars=bars)

    treatments = _ROLE_TREATMENTS[role]
    seen: set[tuple[tuple[int, int, int], ...]] = set()
    takes: list[dict[str, Any]] = []
    for i in range(count):
        seed = int(seed_base) + i
        dens = round(max(0.05, min(1.0, float(density) + _DENSITY_SPREAD[i])), 3)
        comp = compose_context.compose_companion(
            context, role=role, kick_notes=kick_notes,
            drum_notes=source_notes if role == "drum_variation" else None,
            bars=bars, density=dens, seed=seed,
        )
        treatment = treatments[i % len(treatments)]
        rng = random.Random(seed * 7919)
        notes = _clean(_treat(comp["notes"], treatment, rng, bars), bars)
        tries = 0
        while _fingerprint(notes) in seen and tries < 8:
            notes = _clean(_mutate(notes, rng), bars)
            tries += 1
        seen.add(_fingerprint(notes))
        takes.append({
            "label": f"{role}_v{i + 1}",
            "seed": seed,
            "density": dens,
            "treatment": treatment,
            "notes": notes,
            "note_count": len(notes),
            "notes_preview": _notes_preview(notes),
            "channel": target_channel,
        })

    client = as_client(call_bridge)
    staged = False
    out_dir = Path(output_dir).expanduser() if output_dir is not None else None
    if not dry_run and client is not None and stage_notes_fn is not None:
        staged = True
        created_patterns: list[int] = []
        seen_patterns: set[int] = set()
        try:
            for take in takes:
                name = take["label"]
                if base_pattern is not None:
                    res = client.call("patterns.clone", index=base_pattern, new_name=name)
                    pattern_index = res.get("new_index") if isinstance(res, dict) else None
                else:
                    res = client.call("patterns.create", name=name)
                    pattern_index = res.get("index") if isinstance(res, dict) else None
                if isinstance(res, dict) and res.get("ok") is False:
                    raise ValueError(f"FL failed to create pattern for {name}: {res.get('error') or res}")
                if isinstance(pattern_index, bool) or not isinstance(pattern_index, int) or pattern_index <= 0:
                    raise ValueError(f"FL didn't return a valid pattern index for {name}: {res}")
                if base_pattern is not None and pattern_index == base_pattern:
                    raise ValueError(f"FL returned base_pattern {base_pattern} for cloned take {name}: {res}")
                if pattern_index in seen_patterns:
                    raise ValueError(f"FL returned duplicate pattern index {pattern_index} for {name}: {res}")
                seen_patterns.add(pattern_index)
                created_patterns.append(pattern_index)
                take["pattern_index"] = pattern_index
                take["owned_pattern"] = True
                take["fl_cleared"] = False
                staged_res = stage_notes_fn(take["notes"], channel=target_channel, pattern=pattern_index)
                if isinstance(staged_res, dict) and staged_res.get("ok") is False:
                    warnings.append(f"Staging {name} failed: {staged_res.get('error')}")
                    continue
                take["audio_path"] = _capture(capture_fn, take, out_dir, warnings)
        except Exception:
            cleanup_errors: list[str] = []
            for p_idx in created_patterns:
                _safe_call(client, cleanup_errors, "patterns.clear", index=p_idx)
            if cleanup_errors:
                log.warning("Cleaning up owned compose variation patterns failed: %s", cleanup_errors)
            raise
        first = takes[0].get("pattern_index")
        if first:
            _safe_call(client, warnings, "patterns.select", index=int(first))
    elif not dry_run and (client is None) != (stage_notes_fn is None):
        warnings.append("Staging needs both call_bridge and stage_notes_fn; takes were generated only.")
    elif dry_run and capture_fn is not None:
        warnings.append("dry_run: takes were not staged, so nothing was captured.")

    st = store if store is not None else get_takes_store()
    batch_ownership = _capture_client_ownership(client) if staged else None
    batch = st.register_batch(kind="compose", takes=takes, label=f"{role} x{count}",
                              meta={"role": role, "bars": bars, "base_pattern": base_pattern,
                                    "target_channel": target_channel,
                                    "key": (context.get("key") or {}).get("root"),
                                    "scale": (context.get("key") or {}).get("scale"),
                                    "progression": context.get("progression_summary")},
                              ownership=batch_ownership)
    result: dict[str, Any] = {
        "ok": True,
        "batch_id": batch["batch_id"],
        "kind": "compose",
        "role": role,
        "count": count,
        "dry_run": dry_run,
        "staged": staged,
        "key": f"{(context.get('key') or {}).get('root')} {(context.get('key') or {}).get('scale')}",
        "progression": context.get("progression_summary"),
        "takes": batch["takes"],
        "console_takes": st.console_takes_payload(),
        "console": _console_meta(),
        "warnings": warnings,
        "next_steps": [f"Audition the takes, then keep one with keep_take('{batch['takes'][0]['take_id']}')."],
    }
    media = _media_for(batch["takes"], warnings)
    if media:
        result["_media"] = media
    return result


# ---------------------------------------------------------------------------
# Plugin variations
# ---------------------------------------------------------------------------


def restore_snapshot(client: Any, name: str, *, index: int, slot: int = -1, location: str = "channel",
                     undo_name: str | None = None) -> dict[str, Any]:
    """Apply a saved patch snapshot to a plugin after checking it's the same plugin."""
    from . import sound_design

    snap = sound_design.load_patch_snapshot(name)
    target = sound_design.check_patch_target(client, snap, index=index, slot=slot, location=location)
    changes = [{"param": int(k), "after": float(v)} for k, v in (snap.get("params") or {}).items()]
    client.call("project.saveUndo", name=undo_name or f"fLMCP restore patch {snap.get('name')}")
    applied = sound_design.apply_param_changes(client, index=index, slot=slot, location=location,
                                               changes=changes, target=target)
    receipt = sound_design.write_receipt(applied, len(changes))
    return {**receipt, "name": snap.get("name"), "failed": len(applied) - receipt["applied_count"]}


def generate_plugin_variations(
    *,
    call_bridge: Any,
    index: int,
    slot: int = -1,
    location: str = "channel",
    count: int = 3,
    amount: float = 0.25,
    lock_groups: list[str] | None = None,
    seed_base: int = 100,
    capture_fn: Callable[..., Any] | None = None,
    output_dir: str | Path | None = None,
    dry_run: bool = False,
    store: TakesStore | None = None,
) -> dict[str, Any]:
    """Save a baseline, then apply and snapshot `count` (2–6) seeded mutations of a plugin.

    Every take mutates the same baseline (params a previous take touched are reset first),
    so takes are independent. `amount` is 0.01–0.6 of each control's range;
    `lock_groups` defaults to sound_design's (`pitch`, `level`). `capture_fn(take,
    output_dir=...)` is called while each take is applied. `dry_run=True` computes
    mutation plans purely in memory with zero FL or snapshot writes; otherwise the last
    take stays applied (`active_take_id`).
    """
    from . import sound_design

    client = as_client(call_bridge)
    if client is None:
        raise ValueError("generate_plugin_variations needs call_bridge")
    count = _check_count(count)
    if isinstance(amount, bool) or not isinstance(amount, (int, float)) or not 0.01 <= float(amount) <= 0.6:
        raise ValueError("amount must be between 0.01 and 0.6")
    if location not in ("channel", "mixer"):
        raise ValueError("location must be 'channel' or 'mixer'")

    mapped = sound_design.map_plugin_controls(client, index=index, slot=slot, location=location, for_edit=not dry_run)
    plugin = str(mapped["plugin"])
    if not mapped.get("controls"):
        raise ValueError(f"No mappable sound-design controls found on {plugin!r}")
    base_values = {int(info["idx"]): float(info["value"]) for info in mapped["controls"].values()}
    tag = uuid.uuid4().hex[:6]

    def _tagged_snap_name(suffix: str) -> str:
        clean_plugin = sound_design._sanitize_patch_name(plugin)
        max_prefix = max(1, 80 - len(suffix))
        return sound_design._sanitize_patch_name(f"{clean_plugin[:max_prefix]}{suffix}")

    out_dir = Path(output_dir).expanduser() if output_dir is not None else None
    warnings: list[str] = list(mapped.get("warnings", []))
    touched: set[int] = set()
    takes: list[dict[str, Any]] = []

    if dry_run:
        if capture_fn is not None:
            warnings.append("dry_run: takes were not applied, so nothing was captured.")
        for i in range(1, count + 1):
            seed = int(seed_base) + i
            plan = sound_design.plan_mutate_patch(mapped, amount=float(amount), seed=seed, lock_groups=lock_groups)
            changes = plan["changes"]
            top = sorted(changes, key=lambda c: abs(c["delta"]), reverse=True)[:6]
            takes.append({
                "label": f"{plugin} v{i}",
                "seed": seed,
                "channel": index if location == "channel" else None,
                "slot": slot,
                "location": location,
                "param_summary": {
                    "changed": len(changes), "amount": float(amount),
                    "groups": sorted({c["group"] for c in changes}),
                    "top": [{"control": c["control"], "before": c["before"], "after": c["after"],
                             "delta": c["delta"]} for c in top],
                },
            })
        st = store if store is not None else get_takes_store()
        batch = st.register_batch(kind="plugin", takes=takes, label=f"{plugin} x{count}",
                                  meta={"plugin": plugin, "index": index, "slot": slot, "location": location,
                                        "baseline_snapshot": None, "touched_params": [],
                                        "amount": float(amount)})
        return {
            "ok": True,
            "batch_id": batch["batch_id"],
            "kind": "plugin",
            "plugin": plugin,
            "count": count,
            "dry_run": True,
            "baseline_snapshot": None,
            "baseline_restored": False,
            "restored_params": 0,
            "active_take_id": None,
            "takes": batch["takes"],
            "console_takes": st.console_takes_payload(),
            "console": _console_meta(),
            "warnings": warnings,
            "next_steps": [
                "Dry run computed mutation plans in memory without touching FL or disk; "
                "re-run with dry_run=False to save snapshots and apply variations."
            ],
        }

    base_name = _tagged_snap_name(f"_{tag}_base")
    loc = dict(index=index, slot=slot, location=location)
    saved = sound_design.save_patch_snapshot(client, base_name, **loc, expected_map=mapped)
    warnings.extend(saved.get("warnings", []))
    baseline = sound_design.load_patch_snapshot(base_name)
    base_values = {i: float(baseline["params"][str(i)]) for i in base_values}
    client.call("project.saveUndo", name=f"fLMCP variations {plugin}")

    def _restore_baseline() -> None:
        if not touched:
            return
        from .closed_loop_sound import verify_restoration

        target = sound_design.check_patch_target(client, baseline, **loc, resetting=touched)
        reset = [{"param": p, "after": base_values[p]} for p in sorted(touched)]
        applied_reset = sound_design.apply_param_changes(
            client, **loc, changes=reset, target=target,
        )
        receipt = sound_design.write_receipt(applied_reset, len(reset))
        if not receipt["ok"]:
            raise ValueError(receipt["error"])
        # A linked parameter may move even if every reset was acknowledged.
        # Verify the full patch, without granting permission to write siblings.
        observed: dict[int, float] = {}
        sound_design.check_patch_target(client, baseline, **loc, readback=observed)
        verify_restoration({int(i): v for i, v in baseline["params"].items()}, observed)

    acknowledged = 0
    try:
        for i in range(1, count + 1):
            if i > 1:
                sound_design.check_patch_target(client, baseline, **loc)
            seed = int(seed_base) + i
            plan = sound_design.plan_mutate_patch(mapped, amount=float(amount), seed=seed, lock_groups=lock_groups)
            changes = plan["changes"]
            planned = {int(c["param"]) for c in changes}
            resets = [{"param": p, "after": base_values[p]} for p in sorted(touched - planned)]
            applied = sound_design.apply_param_changes(
                client, **loc, target=sound_design.PluginTarget.from_map(mapped),
                dispatched=touched,
                changes=[{"param": c["param"], "after": c["after"]} for c in changes] + resets)
            receipt = sound_design.write_receipt(applied, len(changes) + len(resets))
            acknowledged += receipt["applied_count"]
            if not receipt["ok"]:
                raise ValueError(f"v{i}: {receipt['error']}")
            snap_name = _tagged_snap_name(f"_{tag}_v{i}")
            warnings.extend(r["warning"] for r in applied if r.get("warning"))
            saved = sound_design.save_patch_snapshot(client, snap_name, **loc, expected_patch=baseline)
            warnings.extend(saved.get("warnings", []))
            top = sorted(changes, key=lambda c: abs(c["delta"]), reverse=True)[:6]
            take = {
                "label": f"{plugin} v{i}",
                "seed": seed,
                "snapshot_name": snap_name,
                "channel": index if location == "channel" else None,
                "slot": slot,
                "location": location,
                "param_summary": {
                    "changed": len(changes), "amount": float(amount),
                    "groups": sorted({c["group"] for c in changes}),
                    "top": [{"control": c["control"], "before": c["before"], "after": c["after"],
                             "delta": c["delta"]} for c in top],
                },
            }
            take["audio_path"] = _capture(capture_fn, take, out_dir, warnings)
            if i == count and capture_fn is not None:
                sound_design.check_patch_target(client, baseline, **loc)
            takes.append(take)
    except Exception as failure:
        status = sound_design.patch_progress(base_name, acknowledged)
        error = ValueError if isinstance(failure, ValueError) else RuntimeError
        try:
            _restore_baseline()
        except Exception as rollback:
            raise error(f"{failure} {status} Could not restore baseline. {rollback}") from failure
        if touched:
            raise error(f"{failure} {status} Baseline reset writes were acknowledged "
                        "and all saved values verified.") from failure
        raise

    # Registration can have succeeded when the Console response fails. Keep
    # the active take and its files, and tell the caller where to recover.
    try:
        st = store if store is not None else get_takes_store()
        batch = st.register_batch(kind="plugin", takes=takes, label=f"{plugin} x{count}",
                                  meta={"plugin": plugin, "index": index, "slot": slot, "location": location,
                                        "baseline_snapshot": base_name, "touched_params": sorted(touched),
                                        "amount": float(amount)},
                                  ownership=_capture_client_ownership(client))
        console_takes = st.console_takes_payload()
    except Exception as exc:
        status = sound_design.patch_progress(base_name, acknowledged)
        raise RuntimeError(f"{exc} {status} Check the Takes panel before generating more takes.") from exc
    result: dict[str, Any] = {
        "ok": True,
        "batch_id": batch["batch_id"],
        "kind": "plugin",
        "plugin": plugin,
        "count": count,
        "dry_run": False,
        "baseline_snapshot": base_name,
        "baseline_restored": False,
        "restored_params": 0,
        "active_take_id": batch["takes"][-1]["take_id"],
        "takes": batch["takes"],
        "console_takes": console_takes,
        "console": _console_meta(),
        "next_steps": [
            "Keep a take with keep_take(take_id) to restore its snapshot onto the plugin, "
            f"or restore '{base_name}' to go back to where you started."
        ],
    }
    media = _media_for(batch["takes"], warnings)
    result["warnings"] = list(dict.fromkeys(warnings))
    if media:
        result["_media"] = media
    return result


__all__ = [
    "COMPOSE_ROLES",
    "MAX_TAKES",
    "MIN_TAKES",
    "TakesStore",
    "as_client",
    "configure_takes_store",
    "default_context",
    "generate_compose_variations",
    "generate_plugin_variations",
    "get_takes_store",
    "reset_takes_store",
    "restore_snapshot",
]
