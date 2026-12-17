"""Durable user-learned live VST profile cache backed by `state_store`.

Persists live-verified parameter mappings under namespace ``"plugin_profiles"``
(respecting ``FLMCP_STATE_DIR`` and ``FLMCP_PERSIST_STATE=0``).

Pure stdlib, Python 3.10+. Never prints to stdout.
"""

from __future__ import annotations

import logging
import re
import sys
import time
from pathlib import Path
from typing import Any, Mapping

from .. import state_store
from ._profiles import PLUGIN_PROFILES

log = logging.getLogger(__name__)


def _pkg() -> Any:
    """Resolve the package façade dynamically so monkeypatching `plugin_semantics.*` works."""
    return sys.modules[__package__]

LEARNED_PROFILES_NAMESPACE = "plugin_profiles"

_PLUGIN_SUFFIX_RE = re.compile(
    r"(?:\s*\((?:x64|x86|64\s*-?\s*bit|32\s*-?\s*bit|vst3?|au|aax)\)|[ _](?:x64|x86|vst3?|au))$",
    re.IGNORECASE,
)
_COMPACT_RE = re.compile(r"[^a-z0-9]+")
_CAMEL_SPLIT_RE = re.compile(r"(?<=[a-z0-9])(?=[A-Z])")


def _strip_plugin_suffixes(name: str) -> str:
    cleaned = (name or "").strip()
    while True:
        stripped = _PLUGIN_SUFFIX_RE.sub("", cleaned).strip()
        if stripped == cleaned:
            break
        cleaned = stripped
    return cleaned


def _compact_plugin_key(name: str) -> str:
    return _COMPACT_RE.sub("", _strip_plugin_suffixes(name).casefold())


def _normalize_param_label(name: str) -> str:
    spaced = _CAMEL_SPLIT_RE.sub(" ", name.strip())
    spaced = spaced.replace("_", " ")
    return re.sub(r"\s+", " ", spaced).strip().casefold()


def _coerce_base_dir(base_dir: Path | str | None) -> Path | None:
    if base_dir is None:
        return None
    return Path(base_dir)


# Quick exact alias index to resolve e.g. "Xfer Serum" -> "Serum" when checking learned cache.
_CURATED_ALIAS_TO_CANONICAL: dict[str, str] = {}
for _cname, _cdef in PLUGIN_PROFILES.items():
    for _alias in (_cname, *_cdef.get("aliases", ())):
        _ck = _compact_plugin_key(_alias)
        if _ck:
            _CURATED_ALIAS_TO_CANONICAL[_ck] = _cname


def load_learned_profiles(*, base_dir: Path | str | None = None) -> dict[str, dict[str, Any]]:
    """Load all persisted live-verified plugin profiles, or ``{}`` when absent/disabled."""
    data = state_store.load_state(LEARNED_PROFILES_NAMESPACE, base_dir=_coerce_base_dir(base_dir))
    if not isinstance(data, dict):
        return {}
    raw_profiles = data.get("profiles")
    if not isinstance(raw_profiles, dict):
        return {}
    out: dict[str, dict[str, Any]] = {}
    for key, entry in raw_profiles.items():
        if not isinstance(key, str) or not isinstance(entry, dict):
            continue
        controls = entry.get("controls")
        if not isinstance(controls, dict):
            continue
        out[key] = dict(entry)
    return out


def get_learned_profile(
    plugin_name: str,
    *,
    base_dir: Path | str | None = None,
) -> dict[str, Any] | None:
    """Look up a user-learned live profile for ``plugin_name``, or ``None`` if not cached."""
    cleaned = _strip_plugin_suffixes(plugin_name)
    key = _compact_plugin_key(plugin_name)
    if not key:
        return None
    profiles = _pkg().load_learned_profiles(base_dir=base_dir)
    if not profiles:
        return None

    if cleaned in profiles:
        return profiles[cleaned]
    raw_stripped = (plugin_name or "").strip()
    if raw_stripped in profiles:
        return profiles[raw_stripped]

    # Match by compact key or recorded aliases.
    for entry in profiles.values():
        entry_key = str(entry.get("compact_key") or _compact_plugin_key(str(entry.get("canonical_name") or "")))
        if entry_key == key:
            return entry
        for alias in entry.get("aliases") or ():
            if isinstance(alias, str) and _compact_plugin_key(alias) == key:
                return entry

    # Fall back via curated canonical alias (e.g. learned "Serum", queried "Xfer Serum VST3").
    curated_canon = _CURATED_ALIAS_TO_CANONICAL.get(key)
    if curated_canon is not None:
        if curated_canon in profiles:
            return profiles[curated_canon]
        canon_key = _compact_plugin_key(curated_canon)
        for entry in profiles.values():
            entry_key = str(entry.get("compact_key") or _compact_plugin_key(str(entry.get("canonical_name") or "")))
            if entry_key == canon_key:
                return entry

    return None


def save_learned_profile(
    plugin_name: str,
    semantic_map: Mapping[str, Any],
    *,
    param_count: int = 0,
    base_dir: Path | str | None = None,
) -> dict[str, Any]:
    """Extract live-verified parameter mappings from ``semantic_map`` and persist to cache.

    Extracts real live parameter names, polarities, display samples, ``verified_live=True``,
    and ``verified_at`` (UTC ISO-8601), then persists via ``state_store.save_state`` under
    namespace ``"plugin_profiles"`` (respecting ``FLMCP_STATE_DIR`` and ``FLMCP_PERSIST_STATE=0``).
    """
    raw_name = str(plugin_name or "").strip()
    canonical_name = _strip_plugin_suffixes(raw_name) or raw_name
    compact_key = _compact_plugin_key(canonical_name)
    if not compact_key:
        raise ValueError("plugin_name must be a non-empty plugin name")

    pkg = _pkg()
    sem_controls = pkg.SEMANTIC_CONTROLS
    curated_canon = _CURATED_ALIAS_TO_CANONICAL.get(compact_key)
    curated_prof = pkg.PLUGIN_PROFILES.get(curated_canon) if curated_canon else None
    if curated_canon is not None:
        canonical_name = curated_canon
        compact_key = _compact_plugin_key(canonical_name)

    raw_controls = semantic_map.get("controls") if isinstance(semantic_map, Mapping) else None
    learned_controls: dict[str, dict[str, Any]] = {}
    if isinstance(raw_controls, Mapping):
        for sem_key, info in raw_controls.items():
            if sem_key not in sem_controls or not isinstance(info, Mapping):
                continue
            pname = str(info.get("name") or "").strip()
            if not pname:
                continue
            norm_name = _normalize_param_label(pname)
            if not norm_name:
                continue

            base_spec = sem_controls[sem_key]
            polarity = int(base_spec.get("polarity", 1))
            safe_lo, safe_hi = base_spec.get("safe_range", (0.0, 1.0))
            if curated_prof is not None:
                c_spec = (curated_prof.get("controls") or {}).get(sem_key)
                if c_spec:
                    polarity = int(c_spec.get("polarity", polarity))
                    if "safe_range" in c_spec:
                        safe_lo, safe_hi = c_spec["safe_range"]

            raw_pol = info.get("polarity")
            if isinstance(raw_pol, int) and not isinstance(raw_pol, bool) and raw_pol in (-1, 1):
                polarity = raw_pol
            elif sem_key == "stereo_width" and "stereo separation" in norm_name:
                polarity = -1

            raw_idx = info.get("index", info.get("idx"))
            idx_hint: int | None = None
            if isinstance(raw_idx, int) and not isinstance(raw_idx, bool) and raw_idx >= 0:
                idx_hint = raw_idx

            display_sample = str(info.get("display", info.get("value_string", "")) or "")
            learned_controls[sem_key] = {
                "param_name": pname,
                "patterns": [f"^{re.escape(norm_name)}$"],
                "exclude": [],
                "polarity": polarity,
                "safe_range": [float(safe_lo), float(safe_hi)],
                "display_sample": display_sample,
                "index_hint": idx_hint,
            }

    eff_param_count = int(param_count) if isinstance(param_count, int) and not isinstance(param_count, bool) and param_count > 0 else 0
    if eff_param_count == 0 and isinstance(semantic_map, Mapping):
        raw_total = semantic_map.get("total_params")
        if isinstance(raw_total, int) and not isinstance(raw_total, bool) and raw_total > 0:
            eff_param_count = raw_total

    aliases: list[str] = []
    if raw_name and raw_name != canonical_name:
        aliases.append(raw_name)

    entry: dict[str, Any] = {
        "canonical_name": canonical_name,
        "plugin": canonical_name,
        "compact_key": compact_key,
        "aliases": aliases,
        "verified_live": True,
        "verified_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "param_count": eff_param_count,
        "controls": learned_controls,
    }

    if not learned_controls or not state_store.is_persistence_enabled():
        return {**entry, "persisted": False}

    eff_dir = _coerce_base_dir(base_dir)
    saved_entry: dict[str, Any] = dict(entry)

    def _merge(existing: dict[str, Any] | None) -> dict[str, Any]:
        profiles: dict[str, dict[str, Any]] = {}
        if isinstance(existing, dict) and isinstance(existing.get("profiles"), dict):
            for k, v in existing["profiles"].items():
                if isinstance(k, str) and isinstance(v, dict):
                    profiles[k] = dict(v)

        merged_aliases = list(aliases)
        merged_controls: dict[str, dict[str, Any]] = {}
        matching_keys = [
            old_k
            for old_k, old_v in profiles.items()
            if str(old_v.get("compact_key") or _compact_plugin_key(str(old_v.get("canonical_name") or old_k))) == compact_key
        ]
        matching_keys.sort(key=lambda k: (k == canonical_name, k))
        for old_k in matching_keys:
            old_v = profiles[old_k]
            old_ctrls = old_v.get("controls")
            if isinstance(old_ctrls, Mapping):
                for sem_k, spec in old_ctrls.items():
                    if sem_k in sem_controls and isinstance(spec, Mapping):
                        merged_controls[sem_k] = dict(spec)
            for al in old_v.get("aliases") or ():
                if isinstance(al, str) and al and al != canonical_name and al not in merged_aliases:
                    merged_aliases.append(al)
            if old_k != canonical_name:
                profiles.pop(old_k, None)

        merged_controls.update(learned_controls)
        saved_entry["aliases"] = merged_aliases
        saved_entry["controls"] = merged_controls
        profiles[canonical_name] = dict(saved_entry)
        return {"profiles": profiles}

    try:
        written = state_store.update_state(
            LEARNED_PROFILES_NAMESPACE,
            _merge,
            base_dir=eff_dir,
            schema_version=1,
        )
    except OSError as exc:
        log.warning("Could not persist learned plugin profile %r: %s", canonical_name, exc)
        return {**saved_entry, "persisted": False}
    return {**saved_entry, "persisted": written is not None}


def clear_learned_profiles(*, base_dir: Path | str | None = None) -> bool:
    """Remove persisted live-learned plugin profiles. Returns True if a cache file was deleted."""
    if not state_store.is_persistence_enabled():
        return False
    return state_store.clear_state(LEARNED_PROFILES_NAMESPACE, base_dir=_coerce_base_dir(base_dir))
