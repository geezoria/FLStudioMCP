"""Per-project sidecar memory: roles, musical context, preferences and decisions.

The memory lives in ``<project_stem>.flmcp.json`` next to the ``.flp``, or in
``<bridge_dir>/project_memory/<slug>.flmcp.json`` when no project path is
known. Writes are atomic (temp file, fsync, ``os.replace``). Pure stdlib.

Mixing and composing tools should call :func:`resolve_role_targets` to find
the real channels and mixer tracks for a role ("kick", "808", "vocal"…)
instead of guessing from names each time. Roles the user confirmed are
``locked`` and automatic inference never overwrites them.
"""

from __future__ import annotations

import copy
import hashlib
import json
import logging
import math
import os
import re
import statistics
import tempfile
import threading
import time
from collections import Counter, defaultdict
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable

from . import state_store

log = logging.getLogger(__name__)

SCHEMA_VERSION = 1
SUFFIX = ".flmcp.json"
MAX_DECISIONS = 200
ROLES = ("kick", "808", "bass", "snare", "hats", "drums", "vocal", "lead", "pad",
         "chords", "arp", "fx", "other")
# Asking for a family also returns its members.
ROLE_FAMILIES: dict[str, tuple[str, ...]] = {
    "drums": ("kick", "snare", "hats", "drums"),
    "low_end": ("kick", "808", "bass"),
    "bass": ("bass", "808"),
    "melodic": ("lead", "pad", "chords", "arp"),
}
_PREF_KEYS = ("target_lufs", "ceiling_dbtp", "favorite_plugins", "favorite_patches", "genre", "style_notes")
_CONTEXT_KEYS = ("key", "scale", "bpm", "time_signature", "sections")

# First match wins, so specific roles come before generic ones.
_ROLE_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = tuple(
    (role, re.compile(pattern, re.IGNORECASE)) for role, pattern in (
        ("kick", r"kick|\bkik\b|\bbd\b|bassdrum|bass drum"),
        ("808", r"808"),
        ("snare", r"snare|\bsnr\b|\bclap|\brim\b|rimshot"),
        ("hats", r"hi[\s_-]?hat|hihat|\bhats?\b|\bhh\b|\boh\b|\bch\b|shaker|\bride\b|cymbal|tambourine"),
        ("bass", r"\blog[\s_-]?drums?\b"),
        ("drums", r"drum|\bperc|\btom|\bfpc\b|break|\bloop\b|slicex|fruity slicer|\bkit\b"),
        ("bass", r"bass|\bsub\b|reese|boobass"),
        ("vocal", r"vox|vocal|voice|acapella|acap|adlib|\bchop|vocodex|\bvoc\b|choir"),
        ("arp", r"\barp|sequence|\bseq\b"),
        ("lead", r"lead|pluck|\bsynth\b|\bbell|whistle|\bflute|\bhorn|brass"),
        ("pad", r"\bpad|atmos|texture|ambien|strings?\b|drone|swell"),
        ("chords", r"chord|piano|\bkeys\b|fl keys|rhodes|e-?piano|organ|guitar|\bstab"),
        ("fx", r"\bfx\b|\bsfx\b|riser|sweep|impact|whoosh|uplift|downlift|transition|noise|reverse|crash"),
    ))


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def slugify(name: str | None) -> str:
    """Filesystem-safe lowercase slug (``untitled`` when empty)."""
    slug = re.sub(r"[^a-z0-9]+", "-", (name or "").strip().lower()).strip("-")
    return slug[:64].strip("-") or "untitled"


def memory_path(flp_path: str | os.PathLike | None = None, *, project_name: str | None = None,
                bridge_dir: str | os.PathLike | None = None) -> Path:
    """Where a project's memory lives: next to the ``.flp``, else in the bridge folder."""
    if flp_path:
        flp = Path(flp_path).expanduser()
        return flp.with_name(flp.stem + SUFFIX)
    if bridge_dir is None:
        from .paths import bridge_dir as _bridge_dir
        bridge_dir = _bridge_dir()
    return Path(bridge_dir).expanduser() / "project_memory" / (slugify(project_name) + SUFFIX)


# Set by ``load_memory`` on a memory it returned because the file couldn't be read.
READ_ERROR_KEY = "_read_error"


def default_memory(project_name: str | None = None, flp_path: str | os.PathLike | None = None) -> dict[str, Any]:
    name = project_name or (Path(flp_path).stem if flp_path else "untitled")
    return {
        "schema_version": SCHEMA_VERSION,
        "project_name": name,
        "flp_path": str(flp_path) if flp_path else None,
        "updated_at": None,
        "musical_context": {"key": None, "scale": None, "bpm": None, "time_signature": None, "sections": []},
        "channel_roles": {},
        "mixer_roles": {},
        "producer_preferences": {"target_lufs": None, "ceiling_dbtp": None, "favorite_plugins": [],
                                 "favorite_patches": [], "genre": None, "style_notes": ""},
        "decisions": [],
    }


# ---------------------------------------------------------------------------
# Validation
# ---------------------------------------------------------------------------

def _role(value: Any) -> str:
    role = str(value or "").strip().lower()
    if role not in ROLES:
        raise ValueError(f"Unknown role {value!r}. Choose from {', '.join(ROLES)}")
    return role


def _opt_int(value: Any, name: str) -> int | None:
    if value is None or value == "":
        return None
    if isinstance(value, bool):
        raise ValueError(f"{name} must be an integer")
    try:
        out = int(value)
    except (TypeError, ValueError, OverflowError):  # OverflowError: int(float("inf"))
        raise ValueError(f"{name} must be an integer") from None
    if out < 0:
        raise ValueError(f"{name} must be >= 0")
    return out


def _opt_float(value: Any, name: str, lo: float, hi: float) -> float | None:
    if value is None:
        return None
    try:
        out = float(value)
    except (TypeError, ValueError):
        raise ValueError(f"{name} must be a number") from None
    if not math.isfinite(out) or not lo <= out <= hi:
        raise ValueError(f"{name} must be between {lo} and {hi}")
    return out


def _json_safe(value: Any) -> Any:
    """Copy of `value` with every non-finite float (NaN, Infinity) replaced by None.

    `json.loads` accepts those literals, but strict writers (`allow_nan=False`, as the
    Session Console uses) refuse them.
    """
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    if isinstance(value, dict):
        return {k: _json_safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(v) for v in value]
    return value


def _str_list(values: Any, name: str) -> list[str]:
    if values is None:
        return []
    if isinstance(values, str):
        values = [values]
    if not isinstance(values, (list, tuple)):
        raise ValueError(f"{name} must be a list of strings")
    out: list[str] = []
    for v in values:
        s = str(v).strip()
        if s and s.lower() not in {o.lower() for o in out}:
            out.append(s)
    return out


def _role_entry(value: Any, *, existing: dict[str, Any] | None = None) -> dict[str, Any]:
    entry = dict(existing or {})
    if isinstance(value, str):
        value = {"role": value}
    if not isinstance(value, dict):
        raise ValueError("A role entry must be a role name or a dict with 'role'")
    if "role" in value or "role" not in entry:
        entry["role"] = _role(value.get("role"))
    if "mixer_track" in value or "mixer_track" not in entry:
        entry["mixer_track"] = _opt_int(value.get("mixer_track"), "mixer_track")
    if "name" in value:
        entry["name"] = None if value["name"] is None else str(value["name"])
    entry.setdefault("name", None)
    if "notes" in value or "notes" not in entry:
        entry["notes"] = str(value.get("notes") or "")
    if "locked" in value or "locked" not in entry:
        entry["locked"] = bool(value.get("locked", False))
    for extra in ("confidence", "source"):
        if extra in value:
            entry[extra] = _json_safe(value[extra])
    return entry


def _key(key: Any) -> str:
    if isinstance(key, bool):
        raise ValueError("Role keys are channel indices or names")
    s = str(key).strip()
    if not s:
        raise ValueError("Role keys must not be empty")
    return s


def normalize_memory(data: Any, *, flp_path: str | os.PathLike | None = None,
                     project_name: str | None = None) -> dict[str, Any]:
    """Fill defaults and drop invalid entries so callers always see schema v1.

    Non-finite numbers (NaN, Infinity) become None or are dropped, so the result is
    always valid strict JSON.
    """
    if not isinstance(data, dict):
        return default_memory(project_name, flp_path)
    raw_name = data.get("project_name")
    safe_name = project_name or (raw_name if isinstance(raw_name, str) and raw_name.strip() else None)
    raw_flp = data.get("flp_path")
    safe_flp = flp_path or (raw_flp if isinstance(raw_flp, str) and raw_flp.strip() else None)
    out = default_memory(safe_name, safe_flp)
    out["updated_at"] = _json_safe(data.get("updated_at"))
    ctx = data.get("musical_context") or {}
    if isinstance(ctx, dict):
        for k in _CONTEXT_KEYS:
            if k in ctx:
                out["musical_context"][k] = _json_safe(ctx[k])
        if not isinstance(out["musical_context"]["sections"], list):
            out["musical_context"]["sections"] = []
    for field in ("channel_roles", "mixer_roles"):
        roles = data.get(field) or {}
        if isinstance(roles, dict):
            for k, v in roles.items():
                try:
                    out[field][_key(k)] = _role_entry(v)
                except ValueError as exc:
                    log.warning("Dropping invalid %s entry %r: %s", field, k, exc)
    prefs = data.get("producer_preferences") or {}
    if isinstance(prefs, dict):
        for k in _PREF_KEYS:  # one at a time: a bad value (e.g. Infinity) drops only itself
            if k not in prefs:
                continue
            try:
                _apply_prefs(out["producer_preferences"], {k: prefs[k]})
            except ValueError as exc:
                log.warning("Ignoring invalid producer preference %s: %s", k, exc)
    decisions = data.get("decisions") or []
    if isinstance(decisions, list):
        out["decisions"] = [_json_safe(d) for d in decisions if isinstance(d, dict)][-MAX_DECISIONS:]
    return out


# ---------------------------------------------------------------------------
# Persistence
# ---------------------------------------------------------------------------

def _resolve_path(memory: dict[str, Any] | None, flp_path, project_name, bridge_dir, path) -> Path:
    if path is not None:
        return Path(path).expanduser()
    memory = memory or {}
    return memory_path(flp_path or memory.get("flp_path"),
                       project_name=project_name or memory.get("project_name"), bridge_dir=bridge_dir)


def _memory_lock_target(target: Path) -> tuple[str, Path]:
    """Return ``(namespace, lock_base_dir)`` for cross-process locking of a sidecar/profile file."""
    norm = state_store._canonical_lock_path_str(target)
    digest = hashlib.sha256(norm.encode("utf-8")).hexdigest()[:16]
    return f"mem_{digest}", target.parent / ".locks"


@contextmanager
def _memory_file_lock(target: Path, *, timeout: float = 5.0) -> Iterator[None]:
    """Acquire an exclusive in-process + cross-process lock for ``target``."""
    ns, lock_dir = _memory_lock_target(target)
    with state_store.state_lock(ns, base_dir=lock_dir, timeout=timeout, always_lock=True):
        yield


def _parse_json_object_bytes(raw: bytes) -> dict[str, Any]:
    data = json.loads(raw.decode("utf-8"))
    if not isinstance(data, dict):
        raise ValueError("top level is not an object")
    return data


def _quarantine_corrupt_json_locked(
    target: Path,
    observed_raw: bytes,
    reason: Exception,
    *,
    kind_label: str,
) -> tuple[str, dict[str, Any] | None, str | None]:
    """Acquire the per-file writer lock, re-read ``target``, and only quarantine if still invalid.

    Returns ``('ok', parsed_dict, None)``, ``('missing', None, None)``,
    ``('corrupt', None, None)``, or ``('io_error', None, err_detail)``.
    """
    try:
        with _memory_file_lock(target):
            try:
                current_raw = target.read_bytes()
            except FileNotFoundError:
                return "missing", None, None
            except OSError as exc:
                log.warning("%s %s could not be re-read under lock (%s); leaving intact", kind_label, target, exc)
                return "io_error", None, str(exc) or type(exc).__name__
            try:
                return "ok", _parse_json_object_bytes(current_raw), None
            except (ValueError, TypeError, OverflowError) as cur_exc:
                if current_raw == observed_raw or cur_exc is not None:
                    aside = target.with_name(f"{target.name}.corrupt-{int(time.time() * 1_000_000)}")
                    log.warning("%s %s is unreadable (%s); moving it to %s", kind_label, target, cur_exc or reason, aside)
                    try:
                        _replace_with_retry(str(target), aside)
                    except OSError:
                        log.exception("Could not move the corrupt %s aside", kind_label.lower())
                    return "corrupt", None, None
    except OSError as exc:
        log.warning("Could not lock %s %s to verify corruption (%s); leaving intact", kind_label.lower(), target, exc)
        return "io_error", None, str(exc) or type(exc).__name__
    return "corrupt", None, None


def load_memory(flp_path: str | os.PathLike | None = None, *, project_name: str | None = None,
                bridge_dir: str | os.PathLike | None = None,
                path: str | os.PathLike | None = None) -> dict[str, Any]:
    """Load a project's memory, or a fresh default when none exists yet.

    A corrupt file is verified under the sidecar writer lock before being moved
    aside to ``<name>.corrupt-<unix microseconds>`` so a peer's freshly written
    healthy file is never quarantined. A file that merely can't be read right now
    (locked, permissions, a sync client) is left where it is: this call returns a
    fresh memory carrying the transient key ``_read_error``, and ``save_memory``
    refuses to write such a memory so the real file is never replaced by defaults.
    """
    target = _resolve_path(None, flp_path, project_name, bridge_dir, path)
    if path is not None or flp_path is not None:
        from . import path_guard

        target = path_guard.guard_path(target, mode="read", purpose="project memory", allow_missing=True)
    if not target.is_file():
        return default_memory(project_name, flp_path)
    try:
        raw = target.read_bytes()
    except OSError as exc:
        log.warning("Project memory %s can't be read right now (%s); using defaults and leaving the file alone",
                    target, exc)
        fresh = default_memory(project_name, flp_path)
        fresh[READ_ERROR_KEY] = str(exc) or type(exc).__name__
        return fresh
    try:
        data = _parse_json_object_bytes(raw)
        return normalize_memory(data, flp_path=flp_path, project_name=project_name)
    except (ValueError, TypeError, OverflowError) as exc:
        status, recovered, err_detail = _quarantine_corrupt_json_locked(
            target, raw, exc, kind_label="Project memory",
        )
        if status == "ok" and recovered is not None:
            return normalize_memory(recovered, flp_path=flp_path, project_name=project_name)
        fresh = default_memory(project_name, flp_path)
        if status == "io_error" and err_detail:
            fresh[READ_ERROR_KEY] = err_detail
        return fresh


_REPLACE_RETRY_DELAYS_SEC = (0.02, 0.04, 0.06, 0.08, 0.1)


def _replace_with_retry(src: str, dst: Path) -> None:
    """``os.replace`` that retries Windows sharing violations (AV scanners, indexers, readers).

    On Windows a destination briefly held open by another process raises
    ``PermissionError``; retry up to five times with a short backoff (20..100 ms).
    """
    for attempt, delay in enumerate((*_REPLACE_RETRY_DELAYS_SEC, None)):
        try:
            os.replace(src, dst)
            return
        except PermissionError:
            if delay is None:
                raise
            log.debug("os.replace(%s) hit PermissionError (attempt %d); retrying", dst, attempt + 1)
            time.sleep(delay)


def _atomic_write_text(target: Path, text: str) -> None:
    target.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(prefix=f".{target.name}.", suffix=".tmp", dir=str(target.parent))
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as fh:
            fh.write(text)
            fh.flush()
            os.fsync(fh.fileno())
        _replace_with_retry(tmp, target)
    except BaseException:
        try:
            os.unlink(tmp)
        except OSError:
            pass
        raise


def save_memory(memory: dict[str, Any], *, flp_path: str | os.PathLike | None = None,
                project_name: str | None = None, bridge_dir: str | os.PathLike | None = None,
                path: str | os.PathLike | None = None) -> Path:
    """Validate, stamp ``updated_at`` and write the memory atomically. Returns the file path.

    Raises ``OSError`` without writing when ``memory`` came from a ``load_memory``
    call that could not read the existing file (``_read_error``): saving those
    defaults would wipe the real memory.
    """
    read_error = memory.get(READ_ERROR_KEY)
    if read_error:
        try:
            target: Any = _resolve_path(memory, flp_path, project_name, bridge_dir, path)
        except Exception:  # noqa: BLE001 - the refusal matters more than the path in its message
            target = "the project memory"
        raise OSError(f"Refusing to overwrite {target}: initial load failed ({read_error}); retry when readable")
    clean = normalize_memory(memory, flp_path=flp_path, project_name=project_name)
    clean["updated_at"] = _now()
    target = _resolve_path(clean, flp_path, project_name, bridge_dir, path)
    from . import path_guard

    target = path_guard.guard_path(target, mode="write", purpose="project memory", allow_missing=True)
    with _memory_file_lock(target):
        _atomic_write_text(target, json.dumps(clean, indent=2, ensure_ascii=False, sort_keys=False) + "\n")
    memory.clear()
    memory.update(clean)
    return target


_MEMORY_TOP_KEYS = frozenset({
    "schema_version", "channel_roles", "mixer_roles", "decisions", "producer_preferences", "musical_context",
})


def update_project_memory(
    flp_path: str | os.PathLike | None = None,
    updater: Callable[[dict[str, Any]], Any] | None = None,
    *,
    project_path: str | os.PathLike | None = None,
    updater_fn: Callable[[dict[str, Any]], Any] | None = None,
    project_name: str | None = None,
    bridge_dir: str | os.PathLike | None = None,
    path: str | os.PathLike | None = None,
    timeout: float = 5.0,
    raise_on_read_error: bool = True,
) -> dict[str, Any]:
    """Atomically read-modify-write a project's memory sidecar under a cross-process lock.

    ``updater(memory)`` may mutate ``memory`` in place and return ``None`` (or a helper
    return value such as ``record_decision``'s entry), or return a replacement memory dict.
    """
    eff_flp = flp_path if flp_path is not None else project_path
    eff_updater = updater if updater is not None else updater_fn
    if not callable(eff_updater):
        raise ValueError("updater must be callable")
    target = _resolve_path(None, eff_flp, project_name, bridge_dir, path)
    if path is not None or eff_flp is not None:
        from . import path_guard

        target = path_guard.guard_path(target, mode="write", purpose="project memory", allow_missing=True)

    load_kwargs: dict[str, Any] = {"project_name": project_name}
    save_kwargs: dict[str, Any] = {"flp_path": eff_flp, "project_name": project_name}
    if bridge_dir is not None:
        load_kwargs["bridge_dir"] = bridge_dir
        save_kwargs["bridge_dir"] = bridge_dir
    if path is not None:
        load_kwargs["path"] = path
        save_kwargs["path"] = path

    with _memory_file_lock(target, timeout=timeout):
        memory = load_memory(eff_flp, **load_kwargs)
        read_error = memory.get(READ_ERROR_KEY)
        if read_error:
            if raise_on_read_error:
                raise OSError(
                    f"Refusing to overwrite {target}: initial load failed ({read_error}); retry when readable"
                )
            return memory
        result = eff_updater(memory)
        to_save = (
            result
            if isinstance(result, dict) and result is not memory and (_MEMORY_TOP_KEYS & set(result))
            else memory
        )
        save_memory(to_save, **save_kwargs)
        return to_save


# ---------------------------------------------------------------------------
# Edits
# ---------------------------------------------------------------------------

def update_roles(memory: dict[str, Any], roles: dict[Any, Any], *, kind: str = "channel",
                 source: str = "user", lock: bool | None = None) -> dict[str, Any]:
    """Merge role entries into ``channel_roles`` (or ``mixer_roles`` with ``kind="mixer"``).

    ``roles`` maps a channel index/name (or mixer track) to a role name or a
    dict (``role``, ``mixer_track``, ``name``, ``notes``, ``locked``).
    ``source="user"`` locks entries by default (user-confirmed). With
    ``source="auto"`` locked entries are left untouched. A role of ``None``
    removes an unlocked entry (or any entry when the user asks).
    """
    if kind not in ("channel", "mixer"):
        raise ValueError("kind must be 'channel' or 'mixer'")
    if source not in ("user", "auto"):
        raise ValueError("source must be 'user' or 'auto'")
    field = "channel_roles" if kind == "channel" else "mixer_roles"
    table = memory.setdefault(field, {})
    if lock is None:
        lock = source == "user"
    for raw_key, value in roles.items():
        key = _key(raw_key)
        current = table.get(key)
        if source == "auto" and current and current.get("locked"):
            continue
        if value is None or (isinstance(value, dict) and value.get("role") is None and "role" in value):
            if current is not None and (source == "user" or not current.get("locked")):
                del table[key]
            continue
        incoming = dict(value) if isinstance(value, dict) else {"role": value}
        incoming.setdefault("locked", lock)
        incoming.setdefault("source", source)
        table[key] = _role_entry(incoming, existing=current)
    return memory


def infer_role(*names: str | None) -> tuple[str, float]:
    """Guess a role from channel/plugin names. Returns ``(role, confidence)``."""
    for weight, name in zip((0.8, 0.55), names):
        if not name:
            continue
        for role, pattern in _ROLE_PATTERNS:
            if pattern.search(name):
                return role, weight
    return "other", 0.2


def infer_channel_roles(channels: Iterable[dict[str, Any]],
                        existing: dict[str, Any] | None = None) -> dict[str, dict[str, Any]]:
    """Seed channel roles from channel and plugin names.

    ``channels`` are dicts with ``index`` and/or ``name``, plus optional
    ``plugin`` and ``mixer_track`` (``target_fx_track`` also works).
    ``existing`` is a ``channel_roles`` table or a whole memory; its locked
    entries are copied unchanged and never re-inferred. Returned entries are
    unlocked, with ``confidence`` and a note naming what matched.
    """
    if existing and "channel_roles" in existing:
        existing = existing.get("channel_roles") or {}
    existing = existing or {}
    out: dict[str, dict[str, Any]] = {}
    for ch in channels:
        if not isinstance(ch, dict):
            continue
        index = ch.get("index", ch.get("channel"))
        name = ch.get("name")
        if index is None and not name:
            continue
        key = _key(index if index is not None else name)
        prior = existing.get(key)
        if prior and prior.get("locked"):
            out[key] = copy.deepcopy(prior)
            continue
        plugin = ch.get("plugin") or ch.get("plugin_name")
        role, confidence = infer_role(name, plugin)
        track = ch.get("mixer_track", ch.get("target_fx_track", ch.get("fx_track")))
        matched = name if confidence >= 0.8 else plugin
        out[key] = {
            "role": role, "mixer_track": _opt_int(track, "mixer_track"), "name": name,
            "notes": f"inferred from {matched!r}" if role != "other" else "no name match",
            "locked": False, "confidence": confidence, "source": "auto",
        }
    return out


def _apply_prefs(prefs: dict[str, Any], changes: dict[str, Any]) -> None:
    unknown = set(changes) - set(_PREF_KEYS)
    if unknown:
        raise ValueError(f"Unknown preference(s): {', '.join(sorted(unknown))}")
    if "target_lufs" in changes:
        prefs["target_lufs"] = _opt_float(changes["target_lufs"], "target_lufs", -30.0, -3.0)
    if "ceiling_dbtp" in changes:
        prefs["ceiling_dbtp"] = _opt_float(changes["ceiling_dbtp"], "ceiling_dbtp", -6.0, 0.0)
    for key in ("favorite_plugins", "favorite_patches"):
        if key in changes:
            prefs[key] = _str_list(changes[key], key)
    if "genre" in changes:
        genre = changes["genre"]
        prefs["genre"] = (str(genre).strip() or None) if genre is not None else None
    if "style_notes" in changes:
        prefs["style_notes"] = str(changes["style_notes"] or "")


def set_preferences(memory: dict[str, Any], **changes: Any) -> dict[str, Any]:
    """Update producer preferences (``target_lufs`` -30..-3, ``ceiling_dbtp`` -6..0,
    ``favorite_plugins``, ``favorite_patches``, ``genre``, ``style_notes``)."""
    prefs = memory.setdefault("producer_preferences", default_memory()["producer_preferences"])
    _apply_prefs(prefs, changes)
    return memory


def set_musical_context(memory: dict[str, Any], **changes: Any) -> dict[str, Any]:
    """Update ``key``, ``scale``, ``bpm`` (10–522), ``time_signature`` ("4/4") or ``sections``."""
    unknown = set(changes) - set(_CONTEXT_KEYS)
    if unknown:
        raise ValueError(f"Unknown musical context field(s): {', '.join(sorted(unknown))}")
    ctx = memory.setdefault("musical_context", default_memory()["musical_context"])
    if "bpm" in changes:
        ctx["bpm"] = _opt_float(changes["bpm"], "bpm", 10.0, 522.0)
    if "time_signature" in changes:
        ts = changes["time_signature"]
        if ts is not None and not re.fullmatch(r"\d{1,2}/\d{1,2}", str(ts)):
            raise ValueError("time_signature must look like '4/4'")
        ctx["time_signature"] = None if ts is None else str(ts)
    for k in ("key", "scale"):
        if k in changes:
            ctx[k] = None if changes[k] is None else str(changes[k])
    if "sections" in changes:
        sections = changes["sections"] or []
        if not isinstance(sections, list):
            raise ValueError("sections must be a list")
        ctx["sections"] = sections
    return memory


def record_decision(memory: dict[str, Any], kind: str, summary: str, *,
                    details: dict[str, Any] | None = None, timestamp: str | None = None) -> dict[str, Any]:
    """Append a timestamped decision (``kind`` e.g. "mix"/"composition"); keeps the last 200."""
    kind, summary = str(kind or "").strip(), str(summary or "").strip()
    if not kind or not summary:
        raise ValueError("record_decision needs a kind and a summary")
    entry = {"at": timestamp or _now(), "kind": kind, "summary": summary}
    if details:
        entry["details"] = details
    log_ = memory.setdefault("decisions", [])
    log_.append(entry)
    del log_[:-MAX_DECISIONS]
    return entry


def _sort_key(item: dict[str, Any]) -> tuple:
    channel = item.get("channel")
    return (not item.get("locked"), channel is None, channel if channel is not None else 0, item["key"])


def resolve_role_targets(memory: dict[str, Any], role: str, *, include_family: bool = True) -> list[dict[str, Any]]:
    """Channels and mixer tracks that carry ``role``, user-locked entries first.

    Families widen the search: ``drums`` also returns kick/snare/hats,
    ``low_end`` returns kick/808/bass, ``bass`` includes 808, ``melodic`` returns
    lead/pad/chords/arp. Each item has ``key``, ``role``, ``channel`` (int or
    None), ``name``, ``mixer_track``, ``locked``, ``notes`` and ``source``
    (``"channel_roles"``/``"mixer_roles"``).
    """
    wanted_role = str(role or "").strip().lower()
    if wanted_role in ROLE_FAMILIES and include_family:
        wanted = set(ROLE_FAMILIES[wanted_role])
    else:
        wanted = {_role(wanted_role)}
    out = []
    for key, entry in (memory.get("channel_roles") or {}).items():
        if entry.get("role") in wanted:
            out.append({"key": key, "role": entry["role"],
                        "channel": int(key) if str(key).isdigit() else None,
                        "name": entry.get("name") or (None if str(key).isdigit() else key),
                        "mixer_track": entry.get("mixer_track"), "locked": bool(entry.get("locked")),
                        "notes": entry.get("notes", ""), "source": "channel_roles"})
    out.sort(key=_sort_key)
    mixer = []
    for key, entry in (memory.get("mixer_roles") or {}).items():
        if entry.get("role") in wanted:
            track = int(key) if str(key).isdigit() else entry.get("mixer_track")
            mixer.append({"key": key, "role": entry["role"], "channel": None, "name": entry.get("name"),
                          "mixer_track": track, "locked": bool(entry.get("locked")),
                          "notes": entry.get("notes", ""), "source": "mixer_roles"})
    mixer.sort(key=lambda m: (not m["locked"], m["mixer_track"] if m["mixer_track"] is not None else 1 << 30))
    return out + mixer


# ---------------------------------------------------------------------------
# Auto-population from live project snapshots
# ---------------------------------------------------------------------------

_GENERIC_INSERT_RE = re.compile(r"^\s*(?:insert|track)\s+\d+\s*$", re.IGNORECASE)


def _extract_snapshot_bpm(snapshot: dict[str, Any]) -> float | None:
    meta = snapshot.get("metadata") if isinstance(snapshot.get("metadata"), dict) else {}
    transport = snapshot.get("transport") if isinstance(snapshot.get("transport"), dict) else {}
    for candidate in (meta.get("tempo"), transport.get("bpm"), snapshot.get("tempo"), snapshot.get("bpm")):
        if isinstance(candidate, bool) or candidate is None:
            continue
        try:
            val = float(candidate)
        except (TypeError, ValueError):
            continue
        if math.isfinite(val) and 10.0 <= val <= 522.0:
            return val
    return None


def _extract_snapshot_time_signature(snapshot: dict[str, Any]) -> str | None:
    sources = [
        snapshot,
        snapshot.get("metadata") if isinstance(snapshot.get("metadata"), dict) else {},
        snapshot.get("transport") if isinstance(snapshot.get("transport"), dict) else {},
    ]
    for src in sources:
        ts = src.get("time_signature")
        if isinstance(ts, str) and re.fullmatch(r"\d{1,2}/\d{1,2}", ts.strip()):
            return ts.strip()
        num, den = src.get("numerator"), src.get("denominator")
        if (not isinstance(num, bool) and not isinstance(den, bool)
                and isinstance(num, int) and isinstance(den, int)
                and 1 <= num <= 32 and den in (1, 2, 4, 8, 16, 32)):
            return f"{num}/{den}"
    return None


def _role_from_routed_channels(roles: list[str]) -> tuple[str, float, str]:
    non_other = [r for r in roles if r != "other"]
    if not non_other:
        return "other", 0.2, ""
    unique = set(non_other)
    if len(unique) == 1:
        role = non_other[0]
        return role, 0.65, f"inferred from routed {role} channel(s)"
    if unique <= set(ROLE_FAMILIES["drums"]):
        return "drums", 0.6, "inferred from routed drum channels"
    if unique <= set(ROLE_FAMILIES["low_end"]):
        return "bass", 0.6, "inferred from routed low-end channels"
    if unique <= set(ROLE_FAMILIES["melodic"]):
        return "lead", 0.5, "inferred from routed melodic channels"
    top_role, _ = Counter(non_other).most_common(1)[0]
    return top_role, 0.45, f"inferred from dominant routed {top_role} channel(s)"


def auto_populate_memory(
    memory: dict[str, Any],
    *,
    snapshot: dict[str, Any] | None = None,
) -> tuple[dict[str, Any], bool]:
    """Auto-fill missing ``channel_roles``, ``mixer_roles`` and ``musical_context.bpm`` from a live
    ``project_snapshot`` without overwriting any existing (user-saved or locked) entries.

    Returns ``(memory, changed)``.
    """
    if not isinstance(memory, dict) or not isinstance(snapshot, dict):
        return memory, False

    changed = False
    channel_table = memory.setdefault("channel_roles", {})
    mixer_table = memory.setdefault("mixer_roles", {})
    ctx = memory.setdefault("musical_context", default_memory()["musical_context"])

    # 1. Channel roles via existing `infer_channel_roles` (never overwrite existing keys)
    raw_channels = snapshot.get("channels") or []
    if isinstance(raw_channels, list) and raw_channels:
        inferred = infer_channel_roles(raw_channels, existing=memory)
        new_channels = {k: v for k, v in inferred.items() if k not in channel_table}
        if new_channels:
            update_roles(memory, new_channels, kind="channel", source="auto", lock=False)
            changed = True

    # Build mixer-track -> channel roles lookup from current (user + newly inferred) channel_roles
    track_to_roles: dict[int, list[str]] = defaultdict(list)
    for entry in channel_table.values():
        if isinstance(entry, dict):
            mt = entry.get("mixer_track")
            role = entry.get("role")
            if isinstance(mt, int) and mt > 0 and isinstance(role, str):
                track_to_roles[mt].append(role)

    # 2. Mixer roles (skip Master track 0, never overwrite existing keys)
    raw_tracks = snapshot.get("mixer_tracks")
    if raw_tracks is None:
        raw_tracks = snapshot.get("tracks") or []
    if isinstance(raw_tracks, list) and raw_tracks:
        new_mixer: dict[str, dict[str, Any]] = {}
        for tr in raw_tracks:
            if not isinstance(tr, dict):
                continue
            idx = tr.get("index", tr.get("track"))
            if idx is None or isinstance(idx, bool):
                continue
            try:
                idx_int = int(idx)
            except (TypeError, ValueError):
                continue
            if idx_int <= 0:
                continue
            key = _key(idx_int)
            if key in mixer_table:
                continue
            raw_name = tr.get("name")
            name_str = str(raw_name).strip() if isinstance(raw_name, str) else ""
            useful_name = None if (not name_str or _GENERIC_INSERT_RE.match(name_str)) else name_str
            role, conf = infer_role(useful_name)
            note = f"inferred from track {useful_name!r}" if role != "other" and useful_name else ""
            if role == "other" and idx_int in track_to_roles:
                role, conf, note = _role_from_routed_channels(track_to_roles[idx_int])
            if role == "other":
                continue
            new_mixer[key] = {
                "role": role,
                "mixer_track": idx_int,
                "name": name_str or None,
                "notes": note,
                "locked": False,
                "confidence": conf,
                "source": "auto",
            }
        if new_mixer:
            update_roles(memory, new_mixer, kind="mixer", source="auto", lock=False)
            changed = True

    # 3. Musical context: BPM (and optional time_signature) only when empty
    if ctx.get("bpm") is None:
        snap_bpm = _extract_snapshot_bpm(snapshot)
        if snap_bpm is not None:
            ctx["bpm"] = snap_bpm
            changed = True
    if ctx.get("time_signature") is None:
        snap_ts = _extract_snapshot_time_signature(snapshot)
        if snap_ts is not None:
            ctx["time_signature"] = snap_ts
            changed = True

    return memory, changed


# ---------------------------------------------------------------------------
# Global Producer Profile (`~/.flmcp/profile.json`)
# ---------------------------------------------------------------------------

PROFILE_PATH_ENV = "FLMCP_PROFILE_PATH"
PROFILE_SCHEMA_VERSION = 1


def default_profile_path() -> Path:
    """Global producer profile path (``~/.flmcp/profile.json`` or ``FLMCP_PROFILE_PATH``)."""
    env = os.environ.get(PROFILE_PATH_ENV, "").strip()
    if env:
        return Path(os.path.expandvars(env)).expanduser()
    return Path.home() / ".flmcp" / "profile.json"


def default_producer_profile() -> dict[str, Any]:
    return {
        "schema_version": PROFILE_SCHEMA_VERSION,
        "updated_at": None,
        "defaults": {
            "target_lufs": None,
            "ceiling_dbtp": None,
            "genre": None,
            "bpm_range": None,
            "time_signature": None,
            "style_notes": "",
        },
        "preferred_plugins": {
            "generators": [],
            "effects": [],
            "by_role": {},
        },
        "preferred_fx_chains": [],
        "avoided_fx_chains": [],
        "preferred_intents": [],
        "avoided_intents": [],
        "loudness_targets": [],
        "style_dna": None,
        "journal_stats": {
            "kept_count": 0,
            "rolled_back_count": 0,
            "last_learned_at": None,
            # Fingerprint -> "k" (kept) / "r" (rolled back) of journal entries already
            # learned, so `learn_from_journal` is idempotent. Capped, oldest first.
            "processed_entries": {},
        },
    }


# Most journal entries a profile remembers as already learned.
_MAX_PROCESSED_ENTRIES = 2000
# Serializes every producer-profile load-merge-write within this process.
_PROFILE_LOCK = threading.Lock()


def _resolve_profile_path(path: str | os.PathLike | None) -> Path:
    if path is not None:
        return Path(path).expanduser()
    return default_profile_path()


def _normalize_profile(data: Any) -> dict[str, Any]:
    out = default_producer_profile()
    if not isinstance(data, dict):
        return out
    out["updated_at"] = _json_safe(data.get("updated_at"))

    defaults = data.get("defaults")
    if isinstance(defaults, dict):
        if "target_lufs" in defaults:
            try:
                out["defaults"]["target_lufs"] = _opt_float(defaults["target_lufs"], "target_lufs", -30.0, -3.0)
            except ValueError as exc:
                log.warning("Ignoring invalid profile target_lufs: %s", exc)
        if "ceiling_dbtp" in defaults:
            try:
                out["defaults"]["ceiling_dbtp"] = _opt_float(defaults["ceiling_dbtp"], "ceiling_dbtp", -6.0, 0.0)
            except ValueError as exc:
                log.warning("Ignoring invalid profile ceiling_dbtp: %s", exc)
        if "genre" in defaults:
            g = defaults["genre"]
            out["defaults"]["genre"] = (str(g).strip() or None) if g is not None else None
        if "bpm_range" in defaults:
            br = defaults["bpm_range"]
            out["defaults"]["bpm_range"] = _json_safe(br) if isinstance(br, dict) else None
        if "time_signature" in defaults:
            ts = defaults["time_signature"]
            if ts is not None and re.fullmatch(r"\d{1,2}/\d{1,2}", str(ts).strip()):
                out["defaults"]["time_signature"] = str(ts).strip()
        if "style_notes" in defaults:
            out["defaults"]["style_notes"] = str(defaults["style_notes"] or "")

    plugins = data.get("preferred_plugins")
    if isinstance(plugins, dict):
        for k in ("generators", "effects"):
            if k in plugins:
                try:
                    out["preferred_plugins"][k] = _str_list(plugins[k], k)
                except ValueError:
                    pass
        if isinstance(plugins.get("by_role"), dict):
            by_role: dict[str, list[str]] = {}
            for role, plist in plugins["by_role"].items():
                r_key = str(role).strip().lower()
                if not r_key:
                    continue
                try:
                    by_role[r_key] = _str_list(plist, f"by_role.{r_key}")
                except ValueError:
                    continue
            out["preferred_plugins"]["by_role"] = by_role

    for list_key in ("preferred_fx_chains", "avoided_fx_chains", "preferred_intents", "avoided_intents"):
        if list_key in data:
            try:
                out[list_key] = _str_list(data[list_key], list_key)
            except ValueError:
                pass

    if isinstance(data.get("loudness_targets"), list):
        targets: list[float] = []
        for v in data["loudness_targets"]:
            try:
                f = _opt_float(v, "loudness_targets", -30.0, -3.0)
            except ValueError:
                continue
            if f is not None:
                targets.append(round(f, 2))
        out["loudness_targets"] = targets[-50:]

    if isinstance(data.get("style_dna"), dict):
        out["style_dna"] = _json_safe(data["style_dna"])

    stats = data.get("journal_stats")
    if isinstance(stats, dict):
        for int_k in ("kept_count", "rolled_back_count"):
            if int_k in stats and not isinstance(stats[int_k], bool):
                try:
                    out["journal_stats"][int_k] = max(0, int(stats[int_k]))
                except (TypeError, ValueError):
                    pass
        if "last_learned_at" in stats:
            out["journal_stats"]["last_learned_at"] = _json_safe(stats["last_learned_at"])
        processed = stats.get("processed_entries")
        if isinstance(processed, dict):
            clean_processed = {
                str(k): v for k, v in processed.items() if isinstance(k, str) and v in ("k", "r")
            }
            if len(clean_processed) > _MAX_PROCESSED_ENTRIES:
                clean_processed = dict(list(clean_processed.items())[-_MAX_PROCESSED_ENTRIES:])
            out["journal_stats"]["processed_entries"] = clean_processed

    return out


def load_producer_profile(path: Path | None = None) -> dict[str, Any]:
    """Load the global producer profile (defaults when absent; verifies under lock before quarantine)."""
    target = _resolve_profile_path(path)
    if not target.is_file():
        return default_producer_profile()
    try:
        raw = target.read_bytes()
    except OSError as exc:
        log.warning("Producer profile %s can't be read right now (%s); using defaults", target, exc)
        fresh = default_producer_profile()
        fresh[READ_ERROR_KEY] = str(exc) or type(exc).__name__
        return fresh
    try:
        data = _parse_json_object_bytes(raw)
        return _normalize_profile(data)
    except (ValueError, TypeError, OverflowError) as exc:
        status, recovered, err_detail = _quarantine_corrupt_json_locked(
            target, raw, exc, kind_label="Producer profile",
        )
        if status == "ok" and recovered is not None:
            return _normalize_profile(recovered)
        fresh = default_producer_profile()
        if status == "io_error" and err_detail:
            fresh[READ_ERROR_KEY] = err_detail
        return fresh


def _merge_profile_updates(profile: dict[str, Any], updates: dict[str, Any]) -> dict[str, Any]:
    merged = copy.deepcopy(profile)
    # Support both nested `defaults` dict and top-level shorthand keys
    default_fields = ("target_lufs", "ceiling_dbtp", "genre", "bpm_range", "time_signature", "style_notes")
    incoming_defaults: dict[str, Any] = {}
    if isinstance(updates.get("defaults"), dict):
        incoming_defaults.update(updates["defaults"])
    for key in default_fields:
        if key in updates:
            incoming_defaults[key] = updates[key]
    if incoming_defaults:
        d = merged.setdefault("defaults", default_producer_profile()["defaults"])
        if "target_lufs" in incoming_defaults:
            d["target_lufs"] = _opt_float(incoming_defaults["target_lufs"], "target_lufs", -30.0, -3.0)
        if "ceiling_dbtp" in incoming_defaults:
            d["ceiling_dbtp"] = _opt_float(incoming_defaults["ceiling_dbtp"], "ceiling_dbtp", -6.0, 0.0)
        if "genre" in incoming_defaults:
            g = incoming_defaults["genre"]
            d["genre"] = (str(g).strip() or None) if g is not None else None
        if "bpm_range" in incoming_defaults:
            br = incoming_defaults["bpm_range"]
            if br is not None and not isinstance(br, dict):
                raise ValueError("bpm_range must be a dict or None")
            d["bpm_range"] = _json_safe(br)
        if "time_signature" in incoming_defaults:
            ts = incoming_defaults["time_signature"]
            if ts is not None and not re.fullmatch(r"\d{1,2}/\d{1,2}", str(ts).strip()):
                raise ValueError("time_signature must look like '4/4'")
            d["time_signature"] = None if ts is None else str(ts).strip()
        if "style_notes" in incoming_defaults:
            d["style_notes"] = str(incoming_defaults["style_notes"] or "")

    if "preferred_plugins" in updates:
        pp = updates["preferred_plugins"]
        if not isinstance(pp, dict):
            raise ValueError("preferred_plugins must be a dict")
        dest = merged.setdefault("preferred_plugins", default_producer_profile()["preferred_plugins"])
        for k in ("generators", "effects"):
            if k in pp:
                dest[k] = _str_list(pp[k], k)
        if "by_role" in pp:
            if not isinstance(pp["by_role"], dict):
                raise ValueError("preferred_plugins.by_role must be a dict")
            role_dest = dest.setdefault("by_role", {})
            for role, items in pp["by_role"].items():
                r_key = str(role).strip().lower()
                if r_key:
                    role_dest[r_key] = _str_list(items, f"by_role.{r_key}")

    if "favorite_plugins" in updates:
        dest = merged.setdefault("preferred_plugins", default_producer_profile()["preferred_plugins"])
        dest["effects"] = _str_list([*dest.get("effects", []), *_str_list(updates["favorite_plugins"], "favorite_plugins")], "effects")

    for list_key in ("preferred_fx_chains", "avoided_fx_chains", "preferred_intents", "avoided_intents"):
        if list_key in updates:
            merged[list_key] = _str_list(updates[list_key], list_key)

    if "loudness_targets" in updates:
        raw_t = updates["loudness_targets"]
        if not isinstance(raw_t, list):
            raise ValueError("loudness_targets must be a list of numbers")
        vals = []
        for v in raw_t:
            f = _opt_float(v, "loudness_targets", -30.0, -3.0)
            if f is not None:
                vals.append(round(f, 2))
        merged["loudness_targets"] = vals[-50:]

    if "style_dna" in updates:
        dna = updates["style_dna"]
        if dna is not None and not isinstance(dna, dict):
            raise ValueError("style_dna must be a dict or None")
        merged["style_dna"] = _json_safe(dna)

    if "journal_stats" in updates:
        js = updates["journal_stats"]
        if not isinstance(js, dict):
            raise ValueError("journal_stats must be a dict")
        merged.setdefault("journal_stats", default_producer_profile()["journal_stats"]).update(_json_safe(js))

    return _normalize_profile(merged)


def update_producer_profile(updates: dict[str, Any], path: Path | None = None) -> dict[str, Any]:
    """Merge ``updates`` into the global producer profile and write it atomically."""
    if not isinstance(updates, dict):
        raise ValueError("updates must be a dict")
    target = _resolve_profile_path(path)
    with _PROFILE_LOCK, _memory_file_lock(target):
        return _update_producer_profile_locked(updates, target)


def _update_producer_profile_locked(updates: dict[str, Any], path: Path | None) -> dict[str, Any]:
    """Load, merge and write the profile; the caller holds ``_PROFILE_LOCK``."""
    target = _resolve_profile_path(path)
    current = load_producer_profile(target)
    read_error = current.get(READ_ERROR_KEY)
    if read_error:
        raise OSError(f"Refusing to overwrite {target}: initial load failed ({read_error}); retry when readable")
    clean = _merge_profile_updates(current, updates)
    clean["updated_at"] = _now()
    _atomic_write_text(target, json.dumps(clean, indent=2, ensure_ascii=False, sort_keys=False) + "\n")
    return clean


def _ranked_preferences(kept: Counter[str], rejected: Counter[str]) -> tuple[list[str], list[str]]:
    keys = set(kept) | set(rejected)
    preferred = [k for k in keys if kept[k] > rejected[k]]
    avoided = [k for k in keys if rejected[k] > kept[k]]
    preferred.sort(key=lambda k: (-(kept[k] - rejected[k]), -kept[k], k.casefold()))
    avoided.sort(key=lambda k: (-(rejected[k] - kept[k]), -rejected[k], k.casefold()))
    return preferred, avoided


# Journal strategies that never changed the project: nothing to learn from them.
_NON_MUTATING_STRATEGIES = frozenset({"noop", "read_only"})


def _journal_fingerprint(entry: dict[str, Any], seen: Counter[str]) -> str:
    """Stable identity of a journal entry, independent of its later ``rolled_back`` flag.

    Uses ``id``/``timestamp``/``tool``/``args``; identical entries without an id or
    timestamp are told apart by their occurrence number within the batch, so a repeated
    call with the same journal maps every entry to the same fingerprint.
    """
    basis = json.dumps(
        {
            "id": _json_safe(entry.get("id")),
            "timestamp": _json_safe(entry.get("timestamp")),
            "tool": str(entry.get("tool") or ""),
            "args": _json_safe(entry.get("args") if isinstance(entry.get("args"), dict) else {}),
        },
        sort_keys=True,
        ensure_ascii=True,
        default=str,
    )
    seen[basis] += 1
    if entry.get("id") is None and entry.get("timestamp") is None:
        basis = f"{basis}#{seen[basis]}"
    return hashlib.sha1(basis.encode("utf-8")).hexdigest()[:16]


def _merge_pref_avoid(
    new_pref: list[str],
    new_avoid: list[str],
    old_pref: list[str],
    old_avoid: list[str],
    name: str,
) -> tuple[list[str], list[str]]:
    """Merge learned preferences so one item never sits in both lists (newest evidence wins)."""
    pref_cf = {p.casefold() for p in new_pref}
    avoid_cf = {a.casefold() for a in new_avoid}
    preferred = _str_list([*new_pref, *(p for p in old_pref if p.casefold() not in avoid_cf)], f"preferred_{name}")
    avoided = _str_list([*new_avoid, *(a for a in old_avoid if a.casefold() not in pref_cf)], f"avoided_{name}")
    return preferred, avoided


def learn_from_journal(entries: list[dict[str, Any]], path: Path | None = None) -> dict[str, Any]:
    """Extract preferred FX chains, intents, effect plugins and loudness targets by comparing
    kept vs rolled-back Action Journal entries, and persist them into the global producer profile.

    Idempotent: entries already learned (tracked by fingerprint in
    ``journal_stats.processed_entries``) are skipped on later calls, except that an entry
    learned as kept and since rolled back is re-learned as a rollback. Only mutating entries
    count: failed calls and ``noop``/``read_only`` strategies are ignored.
    """
    if not isinstance(entries, (list, tuple)):
        raise ValueError("entries must be a list of journal entry dicts")
    target = _resolve_profile_path(path)
    with _PROFILE_LOCK, _memory_file_lock(target):
        return _learn_from_journal_locked(entries, target)


def _learn_from_journal_locked(entries: list[dict[str, Any]] | tuple, path: Path | None) -> dict[str, Any]:
    existing = load_producer_profile(path)
    read_error = existing.get(READ_ERROR_KEY)
    if read_error:
        raise OSError(f"Refusing to overwrite the producer profile: initial load failed ({read_error}); retry when readable")
    processed: dict[str, str] = dict(existing["journal_stats"].get("processed_entries") or {})

    kept_chains: Counter[str] = Counter()
    rejected_chains: Counter[str] = Counter()
    kept_intents: Counter[str] = Counter()
    rejected_intents: Counter[str] = Counter()
    kept_effects: Counter[str] = Counter()
    rejected_effects: Counter[str] = Counter()
    kept_lufs: list[float] = []
    rejected_lufs: list[float] = []
    kept_ceilings: list[float] = []
    rejected_ceilings: list[float] = []
    kept_total = 0
    rolled_back_total = 0
    kept_reverted = 0  # entries learned as kept earlier and rolled back since
    skipped_already_learned = 0
    seen: Counter[str] = Counter()

    for raw in entries:
        entry = raw.as_dict() if hasattr(raw, "as_dict") and callable(raw.as_dict) else raw
        if not isinstance(entry, dict):
            continue
        if entry.get("ok") is False:
            continue
        strategy = entry.get("strategy")
        if isinstance(strategy, str) and strategy.strip().lower() in _NON_MUTATING_STRATEGIES:
            continue
        tool = str(entry.get("tool") or "").strip()
        args = entry.get("args") if isinstance(entry.get("args"), dict) else {}
        rolled = bool(entry.get("rolled_back", False))
        fp = _journal_fingerprint(entry, seen)
        previous = processed.get(fp)
        if previous == "r" or (previous == "k" and not rolled):
            skipped_already_learned += 1
            continue
        if previous == "k" and rolled:
            kept_reverted += 1
        processed.pop(fp, None)
        processed[fp] = "r" if rolled else "k"  # re-insert so the newest stay in the capped ring
        if rolled:
            rolled_back_total += 1
        else:
            kept_total += 1

        # FX chains (mixer_apply_chain / mixer_vocal_chain)
        chain_name = None
        if tool == "mixer_apply_chain" and isinstance(args.get("chain"), str) and args["chain"].strip():
            chain_name = args["chain"].strip()
        elif tool == "mixer_vocal_chain":
            vocal_style = args.get("style")
            if not (isinstance(vocal_style, str) and vocal_style.strip()):
                vocal_style = args.get("preset")
            if isinstance(vocal_style, str) and vocal_style.strip():
                chain_name = f"vocal:{vocal_style.strip()}"
        if chain_name:
            (rejected_chains if rolled else kept_chains)[chain_name] += 1

        # Individual FX plugin loads
        if tool == "mixer_load_effect" and isinstance(args.get("plugin"), str) and args["plugin"].strip():
            plugin_name = args["plugin"].strip()
            (rejected_effects if rolled else kept_effects)[plugin_name] += 1

        # Intents
        intent_val = args.get("intent")
        if isinstance(intent_val, str) and intent_val.strip():
            (rejected_intents if rolled else kept_intents)[intent_val.strip()] += 1

        # Loudness & ceiling targets (direct args or preferences dict)
        prefs_arg = args.get("preferences") if isinstance(args.get("preferences"), dict) else {}
        raw_lufs = args.get("target_lufs", prefs_arg.get("target_lufs"))
        if raw_lufs is not None and not isinstance(raw_lufs, bool):
            try:
                f_lufs = _opt_float(raw_lufs, "target_lufs", -30.0, -3.0)
            except ValueError:
                f_lufs = None
            if f_lufs is not None:
                (rejected_lufs if rolled else kept_lufs).append(round(f_lufs, 2))

        raw_ceil = args.get("ceiling_dbtp", args.get("ceiling_db", prefs_arg.get("ceiling_dbtp")))
        if raw_ceil is not None and not isinstance(raw_ceil, bool):
            try:
                f_ceil = _opt_float(raw_ceil, "ceiling_dbtp", -6.0, 0.0)
            except ValueError:
                f_ceil = None
            if f_ceil is not None:
                (rejected_ceilings if rolled else kept_ceilings).append(round(f_ceil, 2))

    pref_chains, avoid_chains = _ranked_preferences(kept_chains, rejected_chains)
    pref_intents, avoid_intents = _ranked_preferences(kept_intents, rejected_intents)
    pref_effects, _ = _ranked_preferences(kept_effects, rejected_effects)

    # Filter out loudness targets that were rolled back more often than kept
    kept_lufs_counts = Counter(kept_lufs)
    rej_lufs_counts = Counter(rejected_lufs)
    net_kept_lufs = [v for v in kept_lufs if kept_lufs_counts[v] > rej_lufs_counts[v]]
    learned_lufs = round(float(statistics.median(net_kept_lufs)), 2) if net_kept_lufs else None

    kept_ceil_counts = Counter(kept_ceilings)
    rej_ceil_counts = Counter(rejected_ceilings)
    net_kept_ceil = [v for v in kept_ceilings if kept_ceil_counts[v] > rej_ceil_counts[v]]
    learned_ceiling = round(float(statistics.median(net_kept_ceil)), 2) if net_kept_ceil else None

    if len(processed) > _MAX_PROCESSED_ENTRIES:
        processed = dict(list(processed.items())[-_MAX_PROCESSED_ENTRIES:])
    updates: dict[str, Any] = {
        "journal_stats": {
            "kept_count": max(0, existing["journal_stats"]["kept_count"] + kept_total - kept_reverted),
            "rolled_back_count": existing["journal_stats"]["rolled_back_count"] + rolled_back_total,
            "last_learned_at": _now(),
            "processed_entries": processed,
        },
    }
    if pref_chains or avoid_chains:
        updates["preferred_fx_chains"], updates["avoided_fx_chains"] = _merge_pref_avoid(
            pref_chains, avoid_chains, existing["preferred_fx_chains"], existing["avoided_fx_chains"], "fx_chains",
        )
    if pref_intents or avoid_intents:
        updates["preferred_intents"], updates["avoided_intents"] = _merge_pref_avoid(
            pref_intents, avoid_intents, existing["preferred_intents"], existing["avoided_intents"], "intents",
        )
    if pref_effects:
        updates["preferred_plugins"] = {
            "effects": _str_list([*pref_effects, *existing["preferred_plugins"]["effects"]], "effects"),
        }
    defaults_patch: dict[str, Any] = {}
    if learned_lufs is not None:
        defaults_patch["target_lufs"] = learned_lufs
        updates["loudness_targets"] = [*existing["loudness_targets"], *net_kept_lufs][-50:]
    if learned_ceiling is not None:
        defaults_patch["ceiling_dbtp"] = learned_ceiling
    if defaults_patch:
        updates["defaults"] = defaults_patch

    saved = _update_producer_profile_locked(updates, path)
    # Keep the (large) fingerprint ring on disk; report only its size to callers.
    shown = copy.deepcopy(saved)
    shown["journal_stats"].pop("processed_entries", None)
    shown["journal_stats"]["processed_entries_count"] = len(saved["journal_stats"].get("processed_entries") or {})
    return {
        **shown,
        "learned": {
            "kept_entries": kept_total,
            "rolled_back_entries": rolled_back_total,
            "already_learned_entries": skipped_already_learned,
            "preferred_fx_chains": pref_chains,
            "avoided_fx_chains": avoid_chains,
            "preferred_intents": pref_intents,
            "avoided_intents": avoid_intents,
            "preferred_effects": pref_effects,
            "target_lufs": learned_lufs,
            "ceiling_dbtp": learned_ceiling,
        },
    }


# ---------------------------------------------------------------------------
# Offline Style DNA Mining across `.flp` projects
# ---------------------------------------------------------------------------

def _plugin_display_name(raw_plugin: str | None, plugin_path: str | None = None) -> str | None:
    name = (raw_plugin or "").strip()
    if name.lower() == "fruity wrapper" and plugin_path:
        # Handle both Windows and POSIX separators inside saved FLP metadata
        tail = re.split(r"[\\/]", str(plugin_path).strip())[-1]
        stem = Path(tail).stem.strip()
        if stem:
            return stem
    return name or None


def _cluster_bpms(bpms: list[float], max_width: float = 6.0) -> list[dict[str, Any]]:
    if not bpms:
        return []
    ordered = sorted(bpms)
    groups: list[list[float]] = []
    cur = [ordered[0]]
    for b in ordered[1:]:
        if b - cur[0] <= max_width:
            cur.append(b)
        else:
            groups.append(cur)
            cur = [b]
    groups.append(cur)

    total = len(ordered)
    clusters = [
        {
            "center_bpm": round(float(statistics.median(g)), 1),
            "range_bpm": [round(float(g[0]), 1), round(float(g[-1]), 1)],
            "count": len(g),
            "share": round(len(g) / total, 3),
        }
        for g in groups
    ]
    clusters.sort(key=lambda c: (-c["count"], c["center_bpm"]))
    return clusters[:5]


def _format_plugin_counts(
    counts: Counter[str],
    project_counts: Counter[str],
    limit: int = 15,
) -> list[dict[str, Any]]:
    ranked = sorted(counts.items(), key=lambda kv: (-kv[1], -project_counts[kv[0]], kv[0].casefold()))
    return [
        {"plugin": name, "count": count, "projects": project_counts[name]}
        for name, count in ranked[:limit]
    ]


def _discover_flp_files(
    flp_paths: list[str | Path] | None,
    roots: list[str | Path] | None,
    max_files: int,
) -> list[Path]:
    found: list[Path] = []
    seen: set[str] = set()

    def _add(p: Path) -> None:
        try:
            key = str(p.resolve()).casefold()
        except OSError:
            key = str(p).casefold()
        if key not in seen:
            seen.add(key)
            found.append(p)

    if flp_paths is not None:
        for raw in flp_paths:
            _add(Path(raw).expanduser())
            if len(found) >= max_files:
                break
        return found[:max_files]

    auto_default = roots is None
    if auto_default:
        from .paths import user_data_dir

        scan_roots = [user_data_dir() / "FL Studio" / "Projects"]
    else:
        scan_roots = [Path(r).expanduser() for r in roots]

    candidates: list[tuple[float, Path]] = []
    skip_dirs = {"backup", "trash", "templates"} if auto_default else set()
    for root in scan_roots:
        if not root.exists():
            continue
        if root.is_file() and root.suffix.lower() == ".flp":
            try:
                mtime = root.stat().st_mtime
            except OSError:
                mtime = 0.0
            candidates.append((mtime, root))
            continue
        if not root.is_dir():
            continue
        for dirpath, dirnames, filenames in os.walk(root):
            if skip_dirs:
                dirnames[:] = [d for d in dirnames if d.casefold() not in skip_dirs]
            for fn in filenames:
                if fn.lower().endswith(".flp"):
                    p = Path(dirpath) / fn
                    try:
                        mtime = p.stat().st_mtime
                    except OSError:
                        mtime = 0.0
                    candidates.append((mtime, p))

    candidates.sort(key=lambda item: (-item[0], str(item[1]).casefold()))
    for _, p in candidates:
        _add(p)
        if len(found) >= max_files:
            break
    return found[:max_files]


def mine_style_dna(
    flp_paths: list[str | Path] | None = None,
    *,
    roots: list[str | Path] | None = None,
    max_files: int = 100,
) -> dict[str, Any]:
    """Scan saved ``.flp`` projects offline via ``flp_parser`` (pure stdlib) to summarize
    producer Style DNA: BPM distribution, time signatures, frequently used generators & FX
    grouped by inferred track role, average project counts and recommended profile defaults."""
    from . import flp_parser

    if isinstance(max_files, bool) or not isinstance(max_files, int) or max_files < 1:
        raise ValueError("max_files must be an integer >= 1")

    targets = _discover_flp_files(flp_paths, roots, max_files)

    bpms: list[float] = []
    ts_counts: Counter[str] = Counter()
    genre_counts: Counter[str] = Counter()

    gen_counts: Counter[str] = Counter()
    gen_projects: Counter[str] = Counter()
    gen_by_role: dict[str, Counter[str]] = defaultdict(Counter)
    gen_by_role_projects: dict[str, Counter[str]] = defaultdict(Counter)

    fx_counts: Counter[str] = Counter()
    fx_projects: Counter[str] = Counter()
    fx_by_role: dict[str, Counter[str]] = defaultdict(Counter)
    fx_by_role_projects: dict[str, Counter[str]] = defaultdict(Counter)

    channel_counts: list[int] = []
    pattern_counts: list[int] = []
    active_mixer_counts: list[int] = []
    fx_slot_counts: list[int] = []
    clip_counts: list[int] = []

    parsed = 0
    failed = 0
    errors: list[dict[str, str]] = []

    for flp in targets:
        info = flp_parser.inspect_flp(flp)
        if not info.get("ok"):
            failed += 1
            if len(errors) < 20:
                errors.append({"path": str(flp), "error": str(info.get("error") or "parse failed")})
            continue
        parsed += 1

        # Tempo
        tempo = info.get("tempo")
        if isinstance(tempo, (int, float)) and not isinstance(tempo, bool) and math.isfinite(tempo):
            if 10.0 <= float(tempo) <= 522.0:
                bpms.append(round(float(tempo), 2))

        # Genre
        genre = (info.get("genre") or "").strip()
        if genre:
            genre_counts[genre] += 1

        # Time signatures from arrangement markers (defaulting to 4/4 if none declared)
        proj_ts: set[str] = set()
        total_clips = 0
        for arr in info.get("arrangements") or []:
            if not isinstance(arr, dict):
                continue
            total_clips += len(arr.get("clips") or [])
            for mk in arr.get("markers") or []:
                if not isinstance(mk, dict):
                    continue
                num, den = mk.get("numerator"), mk.get("denominator")
                if isinstance(num, int) and isinstance(den, int) and num > 0 and den > 0:
                    proj_ts.add(f"{num}/{den}")
        if not proj_ts:
            proj_ts.add("4/4")
        for ts in proj_ts:
            ts_counts[ts] += 1

        # Channels -> generators + mixer-track routing roles
        channels = info.get("channels") or []
        channel_counts.append(len(channels))
        pattern_counts.append(len(info.get("patterns") or []))
        clip_counts.append(total_clips)

        seen_gen_proj: set[str] = set()
        seen_gen_role_proj: set[tuple[str, str]] = set()
        track_to_roles: dict[int, list[str]] = defaultdict(list)

        for ch in channels:
            if not isinstance(ch, dict):
                continue
            ch_name = ch.get("name")
            plug = _plugin_display_name(ch.get("plugin"), ch.get("plugin_path"))
            role, _ = infer_role(ch_name, plug)
            mt = ch.get("mixer_track")
            if isinstance(mt, int) and mt > 0:
                track_to_roles[mt].append(role)
            if plug:
                gen_counts[plug] += 1
                if plug not in seen_gen_proj:
                    gen_projects[plug] += 1
                    seen_gen_proj.add(plug)
                gen_by_role[role][plug] += 1
                if (role, plug) not in seen_gen_role_proj:
                    gen_by_role_projects[role][plug] += 1
                    seen_gen_role_proj.add((role, plug))

        # Mixer tracks -> FX plugins grouped by inferred role
        seen_fx_proj: set[str] = set()
        seen_fx_role_proj: set[tuple[str, str]] = set()
        active_mixer = 0
        total_slots = 0
        for tr in info.get("mixer_tracks") or []:
            if not isinstance(tr, dict):
                continue
            idx = tr.get("index")
            raw_name = tr.get("name")
            name_str = str(raw_name).strip() if isinstance(raw_name, str) else ""
            useful_name = None if (not name_str or _GENERIC_INSERT_RE.match(name_str)) else name_str
            slots = tr.get("slots") or []
            if slots or useful_name or (isinstance(idx, int) and idx in track_to_roles):
                active_mixer += 1
            total_slots += len(slots)
            if not slots:
                continue
            if idx == 0:
                t_role = "master"
            else:
                t_role, _ = infer_role(useful_name)
                if t_role == "other" and isinstance(idx, int) and idx in track_to_roles:
                    t_role, _, _ = _role_from_routed_channels(track_to_roles[idx])
            for sl in slots:
                if not isinstance(sl, dict):
                    continue
                fx_name = _plugin_display_name(sl.get("plugin"))
                if not fx_name:
                    continue
                fx_counts[fx_name] += 1
                if fx_name not in seen_fx_proj:
                    fx_projects[fx_name] += 1
                    seen_fx_proj.add(fx_name)
                fx_by_role[t_role][fx_name] += 1
                if (t_role, fx_name) not in seen_fx_role_proj:
                    fx_by_role_projects[t_role][fx_name] += 1
                    seen_fx_role_proj.add((t_role, fx_name))

        active_mixer_counts.append(active_mixer)
        fx_slot_counts.append(total_slots)

    # Summarize BPM distribution
    if bpms:
        bpm_summary: dict[str, Any] = {
            "count": len(bpms),
            "median": round(float(statistics.median(bpms)), 2),
            "mean": round(float(statistics.mean(bpms)), 2),
            "min": round(float(min(bpms)), 2),
            "max": round(float(max(bpms)), 2),
            "top_clusters": _cluster_bpms(bpms),
        }
    else:
        bpm_summary = {"count": 0, "median": None, "mean": None, "min": None, "max": None, "top_clusters": []}

    # Time signatures
    ts_total = sum(ts_counts.values()) or 1
    time_signatures = [
        {"time_signature": ts, "count": cnt, "share": round(cnt / ts_total, 3)}
        for ts, cnt in ts_counts.most_common()
    ]
    dominant_ts = time_signatures[0]["time_signature"] if time_signatures else None

    generators = _format_plugin_counts(gen_counts, gen_projects, limit=15)
    fx_plugins = _format_plugin_counts(fx_counts, fx_projects, limit=15)
    generators_by_role_out = {
        role: _format_plugin_counts(counts, gen_by_role_projects[role], limit=8)
        for role, counts in sorted(gen_by_role.items())
    }
    fx_by_role_out = {
        role: _format_plugin_counts(counts, fx_by_role_projects[role], limit=8)
        for role, counts in sorted(fx_by_role.items())
    }

    def _avg(values: list[int]) -> float | None:
        return round(float(statistics.mean(values)), 2) if values else None

    averages = {
        "channels": _avg(channel_counts),
        "patterns": _avg(pattern_counts),
        "active_mixer_tracks": _avg(active_mixer_counts),
        "fx_slots": _avg(fx_slot_counts),
        "clips": _avg(clip_counts),
    }

    top_genre = genre_counts.most_common(1)[0][0] if genre_counts else None

    # Recommended profile defaults ready for `update_producer_profile`
    by_role_recommended: dict[str, list[str]] = {}
    for role in sorted(set(generators_by_role_out) | set(fx_by_role_out)):
        combined = [item["plugin"] for item in generators_by_role_out.get(role, [])[:3]]
        combined.extend(item["plugin"] for item in fx_by_role_out.get(role, [])[:4])
        if combined:
            by_role_recommended[role] = _str_list(combined, f"by_role.{role}")

    notes_parts: list[str] = []
    if bpm_summary["median"] is not None:
        notes_parts.append(f"Typical tempo ~{bpm_summary['median']:g} BPM ({bpm_summary['min']:g}-{bpm_summary['max']:g})")
    if dominant_ts:
        notes_parts.append(f"meter {dominant_ts}")
    if generators:
        notes_parts.append("go-to synths: " + ", ".join(g["plugin"] for g in generators[:3]))
    if fx_plugins:
        notes_parts.append("go-to FX: " + ", ".join(f["plugin"] for f in fx_plugins[:3]))

    recommended_profile = {
        "defaults": {
            "genre": top_genre,
            "bpm_range": (
                {"min": bpm_summary["min"], "median": bpm_summary["median"], "max": bpm_summary["max"]}
                if bpm_summary["median"] is not None else None
            ),
            "time_signature": dominant_ts,
            "style_notes": "; ".join(notes_parts),
        },
        "preferred_plugins": {
            "generators": [g["plugin"] for g in generators[:10]],
            "effects": [f["plugin"] for f in fx_plugins[:10]],
            "by_role": by_role_recommended,
        },
    }

    return {
        "ok": True,
        "files_scanned": len(targets),
        "files_parsed": parsed,
        "files_failed": failed,
        "errors": errors,
        "bpm": bpm_summary,
        "time_signatures": time_signatures,
        "dominant_time_signature": dominant_ts,
        "genres": [{"genre": g, "count": c} for g, c in genre_counts.most_common(10)],
        "generators": generators,
        "fx_plugins": fx_plugins,
        "generators_by_role": generators_by_role_out,
        "fx_by_role": fx_by_role_out,
        "averages": averages,
        "recommended_profile": recommended_profile,
    }
