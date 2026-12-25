"""Find installed plugins in FL Studio's Plugin database.

The Plugin Manager keeps one .fst preset per plugin under
`<user data>/FL Studio/Presets/Plugin database`: FL's curated categories in
`Effects/` and `Generators/`, and every scanned plugin by format under
`Installed/Effects/<format>/` and `Installed/Generators/<format>/`. Loading one
of those presets loads the plugin, which is how `mixer_load_effect` adds effects and
`channel_load_instrument` adds instruments.
"""

from __future__ import annotations

import re
import struct
import sys
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

from . import path_guard, paths
from .flp_parser import _events

KINDS = {"Effects": "effect", "Generators": "generator"}


@dataclass(frozen=True)
class PluginEntry:
    name: str
    kind: str  # "effect" or "generator"
    category: str  # curated category or plugin format ("VST3", "Fruity"...), "" if none
    path: Path

    def as_dict(self) -> dict[str, str]:
        return {"name": self.name, "kind": self.kind, "category": self.category, "path": str(self.path)}


# An `.fst` is an FL event file. The header's format word says what it stores.
_FST_CHANNEL_STATE = 0x20  # Sampler, Audio Clip, Automation Clip
_FST_PLUGIN_STATE = 0x30  # a generator or an effect
_FST_MIXER_STATE = 0x40
_FST_PLUGIN_WRAPPER_EVENT = 212
_FST_WRAPPER_FLAGS_OFFSET = 16
_FST_WRAPPER_GENERATOR = 0x10
_FST_SCAN_BYTES = 1 << 20


def fst_content_kind(path: Path) -> str | None:
    """What an `.fst` holds: "generator", "channel", "effect" or "mixer"; None if it doesn't say.

    "channel" is a channel without a plugin (Sampler). Modules that only work inside
    Patcher ("VFX Key Mapper"...) read as "effect" although FL files them under Generators.
    """
    try:
        if path_guard.is_sensitive_path(path) is not None:
            return None
        with open(path, "rb") as fh:
            data = fh.read(_FST_SCAN_BYTES)
        if len(data) < 22 or data[:4] != b"FLhd":
            return None
        header_len = struct.unpack_from("<I", data, 4)[0]
        if header_len < 6 or 8 + header_len + 8 > len(data):
            return None
        dt_offset = 8 + header_len
        if data[dt_offset : dt_offset + 4] != b"FLdt":
            return None
        fmt = struct.unpack_from("<H", data, 8)[0]
        if fmt == _FST_CHANNEL_STATE:
            return "channel"
        if fmt == _FST_MIXER_STATE:
            return "mixer"
        if fmt != _FST_PLUGIN_STATE:
            return None
        # A payload cut off by the read limit raises ValueError: the flag comes long before that.
        for event, payload in _events(memoryview(data)[dt_offset + 8:]):  # past the FLdt chunk header
            if event == _FST_PLUGIN_WRAPPER_EVENT and len(payload) > _FST_WRAPPER_FLAGS_OFFSET:
                return "generator" if payload[_FST_WRAPPER_FLAGS_OFFSET] & _FST_WRAPPER_GENERATOR else "effect"
    except (OSError, ValueError, struct.error):
        return None
    return None


def _fst_candidates(cleaned: str, search_roots: Sequence[Path]) -> list[Path]:
    """Candidate paths for a `.fst` argument, preventing relative traversal outside FL roots."""
    if (sys.platform == "win32" and path_guard._is_win_device_namespace(cleaned)) or path_guard._parse_win_unc(cleaned) is not None:
        reason = path_guard.is_sensitive_path(cleaned)
        if reason is not None:
            raise ValueError(f"Refusing read access to {cleaned!r} ({reason})")
    raw_path = Path(cleaned).expanduser()
    candidates = [raw_path.resolve()]
    if not raw_path.is_absolute():
        for root in search_roots:
            root_resolved = root.resolve()
            cand = (root_resolved / raw_path).resolve()
            if path_guard._is_within(cand, root_resolved):
                candidates.append(cand)
    return candidates


def _display_name(stem: str) -> str:
    # The Plugin Manager suffixes some 64-bit builds: "Fruity Reeverb 2_x64", "Foo (x64)".
    return re.sub(r"(?:[ _]x64|\s*\(x64\))$", "", stem, flags=re.IGNORECASE).strip()


def _factory_plugin_db_dirs() -> list[Path]:
    install = paths.fl_install_dir()
    if install is None:
        return []
    candidates = [
        install / "Data" / "System" / "Plugin databases" / "Plugin database (full)",
        install / "Data" / "System" / "Plugin databases" / "Plugin database (simple)",
        install / "Data" / "System" / "Plugin databases" / "Plugin database (alphabetical)",
        install / "Data" / "Patches" / "Plugin database",
    ]
    return [c.resolve() for c in candidates if c.is_dir()]


def list_plugins(root: Path | None = None) -> list[PluginEntry]:
    """Every plugin in the database, one entry per (kind, name)."""
    roots = [Path(root).resolve()] if root is not None else [paths.plugin_database_dir().resolve()]
    if root is None:
        for factory_db in _factory_plugin_db_dirs():
            if factory_db not in roots:
                roots.append(factory_db)
    entries: dict[tuple[str, str], PluginEntry] = {}
    for db_root in roots:
        for folder, kind in KINDS.items():
            # Curated categories first: their names are FL's own. The Installed tree
            # adds every scanned third-party plugin (VST3, VST, macOS AU, Clap...).
            for base in (db_root / folder, db_root / "Installed" / folder):
                if not base.is_dir():
                    continue
                for fst in sorted(base.rglob("*.fst")):
                    rel = fst.relative_to(base).parts
                    entry = PluginEntry(_display_name(fst.stem), kind, rel[0] if len(rel) > 1 else "", fst.resolve())
                    entries.setdefault((kind, entry.name.lower()), entry)
    return sorted(entries.values(), key=lambda e: (e.kind, e.name.lower()))


def search(query: str = "", kind: str | None = None, root: Path | None = None,
           names_only: bool = False) -> list[PluginEntry]:
    """Plugins whose name (or category) contains every word of `query` (case-insensitive)."""
    words = query.lower().split()
    found = []
    for entry in list_plugins(root):
        if kind and entry.kind != kind:
            continue
        haystack = entry.name.lower() if names_only else f"{entry.name} {entry.category}".lower()
        if all(w in haystack for w in words):
            found.append(entry)
    return found


def resolve(name: str, kind: str = "effect", root: Path | None = None) -> PluginEntry:
    """The one plugin `name` refers to: an exact name, else a unique partial match."""
    cleaned = name.strip()
    if not cleaned:
        raise ValueError(f"{kind} name must not be empty")
    if cleaned.lower().endswith(".fst"):
        search_roots = [Path(root).resolve()] if root is not None else [paths.plugin_database_dir().resolve(), *_factory_plugin_db_dirs()]
        candidates_fst = _fst_candidates(cleaned, search_roots)
        found = next((p for p in candidates_fst if p.is_file()), None)
        if found is None:
            raise ValueError(f"preset not found: {candidates_fst[0]}")
        return PluginEntry(_display_name(found.stem), kind, "", found)
    candidates = search(cleaned, kind, root, names_only=True)
    exact = [e for e in candidates if e.name.lower() == cleaned.lower()]
    if exact:
        return exact[0]
    if len(candidates) == 1:
        return candidates[0]
    if not candidates:
        raise ValueError(f"no {kind} named {name!r} in FL's Plugin database "
                         f"({root or paths.plugin_database_dir()}). Use plugin_search to list them; "
                         "FL's Plugin Manager adds third-party plugins after a scan.")
    names = ", ".join(e.name for e in candidates[:12])
    raise ValueError(f"{name!r} matches {len(candidates)} {kind}s: {names}. Use the exact name.")


# ---------------------------------------------------------------------------
# Factory and user `.fst` plugin & mixer presets
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class PresetEntry:
    name: str
    plugin: str   # plugin folder name (e.g. "Fruity Reeverb 2") or "" for mixer track presets
    kind: str     # "effect" | "generator" | "mixer"
    source: str   # "user" | "factory"
    category: str # subfolder inside the plugin/mixer preset directory, "" if top-level
    path: Path

    def as_dict(self) -> dict[str, str]:
        return {
            "name": self.name,
            "plugin": self.plugin,
            "kind": self.kind,
            "source": self.source,
            "category": self.category,
            "path": str(self.path),
        }


def list_presets(
    kind: str | None = "effect",
    plugin: str | None = None,
    *,
    preset_roots: list[tuple[str, Path]] | None = None,
    mixer_roots: list[tuple[str, Path]] | None = None,
) -> list[PresetEntry]:
    """Enumerate user and factory `.fst` presets, deduplicating in favor of user presets."""
    if kind is not None and kind not in {"effect", "generator", "mixer"}:
        raise ValueError("kind must be 'effect', 'generator', 'mixer', or None")
    plugin_needle = (plugin or "").strip().casefold()
    entries: dict[tuple[str, str, str], PresetEntry] = {}

    if kind in (None, "effect", "generator"):
        roots = paths.plugin_preset_dirs() if preset_roots is None else preset_roots
        folders = [(f, k) for f, k in KINDS.items() if kind is None or k == kind]
        for source, root in roots:
            for folder, entry_kind in folders:
                base = root / folder
                if not base.is_dir():
                    continue
                for fst in sorted(base.rglob("*.fst")):
                    rel = fst.relative_to(base).parts
                    plug_name = _display_name(rel[0]) if len(rel) > 1 else ""
                    if plugin_needle and plugin_needle not in plug_name.casefold():
                        continue
                    category = "/".join(rel[1:-1]) if len(rel) > 2 else ""
                    entry = PresetEntry(
                        name=fst.stem,
                        plugin=plug_name,
                        kind=entry_kind,
                        source=source,
                        category=category,
                        path=fst.resolve(),
                    )
                    key = (entry_kind, plug_name.casefold(), f"{category}/{fst.stem}".casefold())
                    entries.setdefault(key, entry)

    if kind in (None, "mixer") and not plugin_needle:
        m_roots = paths.mixer_preset_dirs() if mixer_roots is None else mixer_roots
        for source, base in m_roots:
            if not base.is_dir():
                continue
            for fst in sorted(base.rglob("*.fst")):
                rel = fst.relative_to(base).parts
                category = "/".join(rel[:-1]) if len(rel) > 1 else ""
                entry = PresetEntry(
                    name=fst.stem,
                    plugin="",
                    kind="mixer",
                    source=source,
                    category=category,
                    path=fst.resolve(),
                )
                key = ("mixer", "", f"{category}/{fst.stem}".casefold())
                entries.setdefault(key, entry)

    return sorted(entries.values(), key=lambda e: (e.kind, e.plugin.casefold(), e.name.casefold()))


def search_presets(
    query: str = "",
    plugin: str | None = None,
    kind: str | None = "effect",
    *,
    preset_roots: list[tuple[str, Path]] | None = None,
    mixer_roots: list[tuple[str, Path]] | None = None,
) -> list[PresetEntry]:
    """Search user and factory `.fst` presets where every word in `query` matches name, plugin, or category."""
    words = query.casefold().split()
    found: list[PresetEntry] = []
    for entry in list_presets(kind=kind, plugin=plugin, preset_roots=preset_roots, mixer_roots=mixer_roots):
        haystack = f"{entry.name} {entry.plugin} {entry.category}".casefold()
        if all(w in haystack for w in words):
            found.append(entry)
    return found


def resolve_preset(
    preset: str,
    plugin: str | None = None,
    kind: str = "effect",
    *,
    preset_roots: list[tuple[str, Path]] | None = None,
    mixer_roots: list[tuple[str, Path]] | None = None,
) -> PresetEntry:
    """Resolve one `.fst` preset by file path, exact name, or unique partial match."""
    cleaned = preset.strip()
    if not cleaned:
        raise ValueError(f"{kind} preset name must not be empty")
    if cleaned.lower().endswith(".fst"):
        search_roots = [
            r
            for _src, r in (
                (mixer_roots if mixer_roots is not None else paths.mixer_preset_dirs())
                if kind == "mixer"
                else (preset_roots if preset_roots is not None else paths.plugin_preset_dirs())
            )
        ]
        candidates_fst = _fst_candidates(cleaned, search_roots)
        found = next((p for p in candidates_fst if p.is_file()), None)
        if found is None:
            raise ValueError(f"preset not found: {candidates_fst[0]}")
        return PresetEntry(found.stem, plugin or "", kind, "file", "", found)
    candidates = search_presets(cleaned, plugin=plugin, kind=kind,
                                preset_roots=preset_roots, mixer_roots=mixer_roots)
    target = cleaned.casefold()
    exact = [e for e in candidates if e.name.casefold() == target]
    if len(exact) == 1:
        return exact[0]
    if len(exact) > 1 and plugin:
        plug_exact = [e for e in exact if e.plugin.casefold() == plugin.strip().casefold()]
        if len(plug_exact) == 1:
            return plug_exact[0]
    if len(candidates) == 1:
        return candidates[0]
    if not candidates:
        scope = f" for {plugin!r}" if plugin else ""
        raise ValueError(
            f"no {kind} preset matching {preset!r}{scope}. Use plugin_search_presets to browse installed presets."
        )
    sample = ", ".join(f"{e.plugin}: {e.name}" if e.plugin else e.name for e in (exact or candidates)[:12])
    raise ValueError(
        f"{preset!r} matches {len(exact or candidates)} {kind} presets: {sample}. "
        "Pass an exact preset name and plugin filter (or full .fst path)."
    )


def instrument_file(plugin: str, preset: str | None = None) -> PresetEntry:
    """The `.fst` that loads instrument `plugin` (or its `preset`) as a channel.

    Checks what the file holds, not only its folder: FL would put an effect into
    the selected mixer track instead of the Channel Rack.
    """
    if preset:
        entry = resolve_preset(preset, plugin=plugin or None, kind="generator")
        found = PresetEntry(entry.name, entry.plugin or plugin, "generator", entry.source, entry.category, entry.path)
    else:
        plug = resolve(plugin, "generator")
        found = PresetEntry(plug.name, plug.name, "generator", "", plug.category, plug.path)
    content = fst_content_kind(found.path)
    if content == "effect":
        raise ValueError(f"{found.name!r} is an effect or a module that only works inside Patcher, not an "
                         "instrument. Load effects with mixer_load_effect.")
    if content == "mixer":
        raise ValueError(f"{found.name!r} is a mixer track preset, not an instrument.")
    if content is None and "Generators" not in found.path.parts:
        raise ValueError(f"{found.path} is not a readable FL Studio instrument preset.")
    return found
