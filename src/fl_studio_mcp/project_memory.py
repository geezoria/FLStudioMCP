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
import json
import logging
import math
import os
import re
import tempfile
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable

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


def load_memory(flp_path: str | os.PathLike | None = None, *, project_name: str | None = None,
                bridge_dir: str | os.PathLike | None = None,
                path: str | os.PathLike | None = None) -> dict[str, Any]:
    """Load a project's memory, or a fresh default when none exists yet.

    A corrupt file is moved aside to ``<name>.corrupt-<unix microseconds>`` and
    a fresh memory is returned, so one bad write never blocks the tools. A file
    that merely can't be read right now (locked, permissions, a sync client) is
    left where it is: this call returns a fresh memory carrying the transient
    key ``_read_error``, and ``save_memory`` refuses to write such a memory so
    the real file is never replaced by defaults.
    """
    target = _resolve_path(None, flp_path, project_name, bridge_dir, path)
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
        data = json.loads(raw.decode("utf-8"))
        if not isinstance(data, dict):
            raise ValueError("top level is not an object")
        return normalize_memory(data, flp_path=flp_path, project_name=project_name)
    except (ValueError, TypeError, OverflowError) as exc:
        aside = target.with_name(f"{target.name}.corrupt-{int(time.time() * 1_000_000)}")
        log.warning("Project memory %s is unreadable (%s); moving it to %s", target, exc, aside)
        try:
            os.replace(target, aside)
        except OSError:
            log.exception("Could not move the corrupt project memory aside")
        return default_memory(project_name, flp_path)


def _atomic_write_text(target: Path, text: str) -> None:
    target.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(prefix=f".{target.name}.", suffix=".tmp", dir=str(target.parent))
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as fh:
            fh.write(text)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp, target)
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
    _atomic_write_text(target, json.dumps(clean, indent=2, ensure_ascii=False, sort_keys=False) + "\n")
    memory.clear()
    memory.update(clean)
    return target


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
        track = ch.get("mixer_track", ch.get("target_fx_track"))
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
