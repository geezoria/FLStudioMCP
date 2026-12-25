"""Read-only discovery and Patch Mine grafting of FL Studio factory generator presets.

Bare `kind="generator"` channels (emitting `ev 201` plugin name without an `ev 213`
plugin state blob) render completely silent (-240 dBFS) in FL Studio 2026 for stock
instruments such as `3x Osc`, `FL Keys`, `FPC`, `Sytrus`, and `FLEX`. Grafting a
real installed factory `.fst` state makes generated `.flp` files immediately audible
while remaining strictly read-only against the local FL Studio installation.

Pure stdlib at import time; `paths`, `fl_render`, and `patch_mine` are imported lazily.
Never prints to stdout.
"""

from __future__ import annotations

import functools
import logging
import os
import re
import struct
from pathlib import Path
from typing import Any, Sequence

log = logging.getLogger(__name__)

# Ordered preferred relative `.fst` filenames per stock FL Studio generator plugin
# (case-insensitive match, falling back to first alphabetical `.fst` in that folder).
STOCK_GENERATOR_PREFERRED_FSTS: dict[str, tuple[str, ...]] = {
    "3x Osc": ("Default.fst",),
    "FL Keys": ("Default.fst", "Concert Piano.fst", "Grand Piano.fst"),
    "FPC": ("Default.fst", "808.fst", "707.fst"),
    "Sytrus": ("Default.fst",),
    "FLEX": ("Default.fst",),
    "Harmless": ("Default.fst",),
    "Sawer": ("Default.fst",),
    "Sakura": ("Default.fst",),
    "BassDrum": ("Default.fst",),
    "Fruit Kick": ("Default.fst",),
    "MiniSynth": ("Default.fst",),
    "Fruity DX10": ("Default.fst",),
    "Morphine": ("Default.fst",),
    "Harmor": ("Default.fst",),
}

# Compact normalized plugin tokens -> canonical FL Studio generator folder / plugin name.
_PLUGIN_COMPACT_ALIASES: dict[str, str] = {
    "3xosc": "3x Osc",
    "autogun": "Autogun",
    "bassdrum": "BassDrum",
    "beepmap": "BeepMap",
    "boobass": "BooBass",
    "directwave": "DirectWave",
    "drumaxx": "Drumaxx",
    "drumpad": "Drumpad",
    "drumsynthlive": "Fruity DrumSynth Live",
    "dx10": "Fruity DX10",
    "flex": "FLEX",
    "flkeys": "FL Keys",
    "flslayer": "FL Slayer",
    "fpc": "FPC",
    "fruitkick": "Fruit Kick",
    "fruitydrumsynthlive": "Fruity DrumSynth Live",
    "fruitydx10": "Fruity DX10",
    "fruitygranulizer": "Fruity Granulizer",
    "fruitykick": "Fruit Kick",
    "fruityslicer": "Fruity Slicer",
    "fruityslicer2": "Fruity Slicer 2",
    "gms": "GMS",
    "granulizer": "Fruity Granulizer",
    "harmless": "Harmless",
    "harmor": "Harmor",
    "kepler": "Kepler",
    "keplerexo": "Kepler Exo",
    "minisynth": "MiniSynth",
    "morphine": "Morphine",
    "ogun": "Ogun",
    "plucked": "Plucked!",
    "poizone": "PoiZone",
    "sakura": "Sakura",
    "sawer": "Sawer",
    "simsynth": "SimSynth",
    "slicer": "Fruity Slicer",
    "slicer2": "Fruity Slicer 2",
    "slicex": "Slicex",
    "soundfontplayer": "SoundFont Player",
    "sytrus": "Sytrus",
    "toxicbiohazard": "Toxic Biohazard",
    "transistorbass": "Transistor Bass",
    "wasp": "Wasp",
    "waspxt": "Wasp XT",
    "wavetraveller": "Wave Traveller",
}

CHARACTER_FOLDER_KEYWORDS: dict[str, tuple[str, ...]] = {
    "bass": ("bass", "basses", "sub", "reese", "808", "low"),
    "808": ("808", "sub", "bass", "kick"),
    "sub": ("sub", "808", "deep", "bass", "sine"),
    "lead": ("lead", "leads", "synth lead", "solo", "short synth", "saw", "supersaw"),
    "pad": ("pad", "pads", "atmos", "atmosphere", "atmospheres", "ambient", "swell", "texture"),
    "pluck": ("pluck", "plucked", "plucks", "mallet", "marimba", "harp", "pizz", "kalimba"),
    "keys": ("keys", "key", "keyboard", "keyboards", "piano", "epiano", "rhodes", "clav", "organ"),
    "piano": ("piano", "grand", "concert", "epiano", "rhodes", "clavi"),
    "strings": ("strings", "string", "synth string", "orchestral", "violin", "cello", "ensemble"),
    "brass": ("brass", "brasses", "horn", "horns", "trumpet", "sax", "synhornz"),
    "arp": ("arp", "arps", "arpeggio", "arpeggios", "sequence", "seq"),
    "acid": ("acid", "303", "3o3", "squelch", "tb", "reso"),
    "organ": ("organ", "drawbar", "drawbars", "hammond", "church", "reed"),
    "bell": ("bell", "bells", "chime", "glock", "celesta", "glass", "chromatics"),
    "guitar": ("guitar", "guitars", "gtr", "nylon", "steel", "acoustic", "mando"),
    "fx": ("fx", "sfx", "sound fx", "noise", "sweep", "riser", "impact", "drone"),
    "drums": ("drum", "drums", "kit", "percussion", "perc", "electronic", "acoustic", "808", "707", "909"),
    "kick": ("kick", "kicks", "bd", "bassdrum", "808"),
    "snare": ("snare", "snares", "sd", "clap", "rim"),
    "hat": ("hat", "hats", "hihat", "hihats", "hi hat", "cymbal", "cymbals"),
    "warm": ("warm", "analog", "analogue", "vintage", "soft", "fat", "lush", "mellow", "classic", "deep"),
    "dark": ("dark", "deep", "gloom", "shadow", "noir", "moody", "sub", "hollow"),
    "bright": ("bright", "sparkle", "crystal", "glass", "shimmer", "air", "crisp", "sharp"),
    "clean": ("clean", "classic", "plain", "pure", "basic", "concert", "natural", "acoustic"),
    "soft": ("soft", "gentle", "mellow", "warm", "smooth", "dreamy", "sweet", "delicate"),
    "aggressive": ("aggressive", "distort", "distorto", "grit", "hard", "heavy", "dirty", "acid", "harsh", "raw", "growl", "razor"),
    "synth": ("synth", "synths", "synthesizer", "short synth", "saw", "poly"),
    "vocal": ("vocal", "vox", "voice", "choir", "chorus", "formant"),
}

_ROLE_KEYWORDS: dict[str, tuple[str, ...]] = {
    "808": ("808", "sub", "bass"),
    "bass": ("bass", "sub", "808", "reese"),
    "drums": ("drum", "kit", "808", "707", "909", "kick", "acoustic", "electronic"),
    "piano": ("piano", "grand", "concert", "rhodes", "ep"),
    "keys": ("key", "keyboard", "piano", "organ", "rhodes", "ep"),
    "synth": ("synth", "saw", "poly", "lead"),
    "lead": ("lead", "solo", "saw", "square"),
    "pad": ("pad", "atmos", "atmosphere", "ambient", "warm"),
    "strings": ("string", "violin", "cello", "orchestr"),
    "guitar": ("guitar", "gtr", "acoustic"),
    "brass": ("brass", "horn", "trumpet", "sax"),
    "pluck": ("pluck", "harp", "bell", "mallet", "marimba", "pizz"),
    "vocal": ("vocal", "vox", "voice", "choir"),
    "fx": ("fx", "sfx", "noise", "sweep", "riser"),
}

_UNWANTED_FOLDER_TOKENS: frozenset[str] = frozenset({
    "fx", "sfx", "experimental", "randomized", "tutorial", "tutorials", "tricks",
    "template", "vocoder",
})
_UNWANTED_STEM_TOKENS: frozenset[str] = frozenset({
    "empty", "broken", "weird", "crazy", "sfx", "noise", "bird", "cricket",
    "crickets", "alarm", "siren", "fart", "laughter", "tutorial", "demo", "test",
})
_SFX_REQUEST_TOKENS: frozenset[str] = frozenset({
    "fx", "sfx", "experimental", "noise", "weird", "broken",
})
_CATEGORY_TOKENS: frozenset[str] = frozenset({
    "bass", "808", "sub", "lead", "pad", "pluck", "keys", "piano", "strings",
    "brass", "arp", "acid", "organ", "bell", "guitar", "fx", "drums",
    "kick", "snare", "hat", "vocal",
})
_MAX_FALLBACK_HARVEST_ATTEMPTS = 16

_X64_SUFFIX_RE = re.compile(r"(?:[ _]x64|\s*\(x64\))$", re.IGNORECASE)
_NON_ALNUM_RE = re.compile(r"[^a-z0-9]+")


def _coerce_text(value: Any) -> str:
    """Safely coerce an optional string or scalar (e.g. JSON int `808`) into a stripped string."""
    if value is None or isinstance(value, bool):
        return ""
    return str(value).strip()


def _compact_key(name: str) -> str:
    cleaned = _X64_SUFFIX_RE.sub("", name.strip())
    return _NON_ALNUM_RE.sub("", cleaned.casefold())


def _normalize_plugin_name(plugin: Any) -> tuple[str, str]:
    """Return `(canonical_name, compact_key)` for a generator plugin name."""
    cleaned = _X64_SUFFIX_RE.sub("", _coerce_text(plugin)).strip()
    if not cleaned:
        return "", ""
    compact = _NON_ALNUM_RE.sub("", cleaned.casefold())
    canonical = _PLUGIN_COMPACT_ALIASES.get(compact, cleaned)
    return canonical, _NON_ALNUM_RE.sub("", canonical.casefold())


def _dedupe_existing_dirs(candidates: Sequence[Path]) -> list[Path]:
    seen: set[Path] = set()
    out: list[Path] = []
    for raw in candidates:
        try:
            if not raw.is_dir():
                continue
            resolved = raw.resolve()
        except OSError:
            continue
        if resolved not in seen:
            seen.add(resolved)
            out.append(resolved)
    return out


def _expand_preset_dir_entry(root: Path) -> list[Path]:
    """Expand an FL install / `Plugin presets` / `Generators` directory into preset dirs."""
    if not root.is_dir():
        return []
    nested_presets = root / "Data" / "Patches" / "Plugin presets"
    if nested_presets.is_dir():
        found = [d for d in (nested_presets / "Generators", nested_presets / "Effects") if d.is_dir()]
        return found if found else [nested_presets]
    sub_presets = root / "Plugin presets"
    if sub_presets.is_dir():
        found = [d for d in (sub_presets / "Generators", sub_presets / "Effects") if d.is_dir()]
        return found if found else [sub_presets]
    sub_ge = [d for d in (root / "Generators", root / "Effects") if d.is_dir()]
    if sub_ge:
        return sub_ge
    return [root]


def _discover_fl_install_roots() -> list[Path]:
    """Locate installed FL Studio root directories (read-only), respecting env overrides."""
    if "FLMCP_FL_PRESET_DIR" in os.environ:
        return []

    from . import paths

    roots: list[Path] = []
    install = paths.fl_install_dir()
    if install is not None and install.is_dir():
        roots.append(install)

    # If FLMCP_FL_INSTALL_DIR is explicitly set (without FLMCP_FL_BINARY), don't leak
    # the host's default Program Files install when the override points elsewhere.
    install_override = "FLMCP_FL_INSTALL_DIR" in os.environ
    binary_override = "FLMCP_FL_BINARY" in os.environ

    has_presets = any((r / "Data" / "Patches" / "Plugin presets").is_dir() for r in roots)
    if binary_override or (not install_override and not has_presets):
        try:
            from . import fl_render

            exe = fl_render.executable()
        except Exception as exc:  # noqa: BLE001 - best-effort install discovery
            log.debug("fl_render.executable() lookup failed: %s", exc)
            exe = None
        if exe is not None:
            # Windows: <FL>/FL64.exe -> <FL>; macOS: FL Studio.app/Contents/MacOS/OsxFL -> Contents/Resources/FL
            for cand in (exe.parent, exe.parent.parent / "Resources" / "FL"):
                if cand.is_dir():
                    roots.append(cand)

    return _dedupe_existing_dirs(roots)


def find_fl_install_data_dirs() -> list[Path]:
    """Locate installed FL Studio's factory `Plugin presets/Generators` (and `Effects`) dirs.

    Read-only. Checks `FLMCP_FL_PRESET_DIR` first as an exclusive override (useful for
    deterministic testing), then falls back to `paths.fl_install_dir()`,
    `fl_render.executable()` parent (Windows and macOS app bundle), and factory entries
    from `paths.plugin_preset_dirs()`.
    """
    if "FLMCP_FL_PRESET_DIR" in os.environ:
        raw_env = os.environ.get("FLMCP_FL_PRESET_DIR", "").strip()
        if not raw_env:
            return []
        expanded: list[Path] = []
        for part in raw_env.split(os.pathsep):
            cleaned = part.strip()
            if not cleaned:
                continue
            cand = Path(os.path.expandvars(cleaned)).expanduser()
            expanded.extend(_expand_preset_dir_entry(cand))
        return _dedupe_existing_dirs(expanded)

    candidates: list[Path] = []
    for inst in _discover_fl_install_roots():
        base = inst / "Data" / "Patches" / "Plugin presets"
        candidates.append(base / "Generators")
        candidates.append(base / "Effects")

    # Also honor factory roots from paths.plugin_preset_dirs() if not already discovered.
    if not any(p.is_dir() for p in candidates) and "FLMCP_FL_INSTALL_DIR" not in os.environ:
        try:
            from . import paths

            for origin, preset_root in paths.plugin_preset_dirs():
                if origin == "factory" and preset_root.is_dir():
                    candidates.append(preset_root / "Generators")
                    candidates.append(preset_root / "Effects")
        except Exception as exc:  # noqa: BLE001
            log.debug("paths.plugin_preset_dirs() lookup failed: %s", exc)

    return _dedupe_existing_dirs(candidates)


def _dir_mtime_ns(path: Path) -> int:
    """Best-effort directory ``st_mtime_ns`` for cache invalidation; ``-1`` on ``OSError``."""
    try:
        return path.stat().st_mtime_ns
    except OSError:
        return -1


def _tree_dir_mtime_sig(root: Path) -> tuple[tuple[str, int], ...]:
    """Lightweight recursive directory-mtime signature (stats directories only, never files)."""
    try:
        root_mtime = root.stat().st_mtime_ns
    except OSError:
        return ()
    entries: list[tuple[str, int]] = [("", root_mtime)]
    stack: list[tuple[str, str]] = [("", os.fspath(root))]
    while stack:
        rel_prefix, cur_path = stack.pop()
        try:
            with os.scandir(cur_path) as it:
                for entry in it:
                    try:
                        if not entry.is_dir(follow_symlinks=False):
                            continue
                        # Query the subdirectory directly (DirEntry.stat() on Windows can return
                        # a stale cached WIN32_FIND_DATA timestamp from the parent directory).
                        st = os.stat(entry.path, follow_symlinks=False)
                    except OSError:
                        continue
                    rel = f"{rel_prefix}/{entry.name}" if rel_prefix else entry.name
                    entries.append((rel, st.st_mtime_ns))
                    stack.append((rel, entry.path))
        except OSError:
            continue
    entries.sort(key=lambda item: item[0])
    return tuple(entries)


@functools.lru_cache(maxsize=64)
def _list_plugin_folders_cached(gen_root: Path, mtime_ns: int) -> tuple[tuple[str, str, Path], ...]:
    """Cached `(exact_casefold, compact_key, dir_path)` entries directly under `gen_root`."""
    del mtime_ns
    entries: list[tuple[str, str, Path]] = []
    try:
        children = sorted(gen_root.iterdir(), key=lambda p: p.name.casefold())
    except OSError:
        return ()
    for child in children:
        try:
            if not child.is_dir():
                continue
        except OSError:
            continue
        entries.append((child.name.casefold(), _compact_key(child.name), child.resolve()))
    return tuple(entries)


def _list_plugin_folders(gen_root: Path) -> tuple[tuple[str, str, Path], ...]:
    return _list_plugin_folders_cached(gen_root, _dir_mtime_ns(gen_root))


@functools.lru_cache(maxsize=64)
def _list_direct_fsts_cached(directory: Path, mtime_ns: int) -> tuple[tuple[str, Path], ...]:
    """Cached `(compact_stem, resolved_path)` for direct child `.fst` files of `directory`."""
    del mtime_ns
    rows: list[tuple[str, Path]] = []
    try:
        children = sorted(directory.iterdir(), key=lambda p: p.name.casefold())
    except OSError:
        return ()
    for child in children:
        try:
            if child.suffix.lower() != ".fst" or not child.is_file():
                continue
            rows.append((_compact_key(child.stem), child.resolve()))
        except OSError:
            continue
    return tuple(rows)


def _list_direct_fsts(directory: Path) -> tuple[tuple[str, Path], ...]:
    return _list_direct_fsts_cached(directory, _dir_mtime_ns(directory))


@functools.lru_cache(maxsize=32)
def _list_plugin_db_fsts_cached(
    db_gen_dir: Path,
    mtime_sig: tuple[tuple[str, int], ...],
) -> tuple[tuple[str, int, str, Path], ...]:
    """Cached `(compact_stem, depth, rel_posix_lower, resolved_path)` under a Plugin database Generators dir."""
    del mtime_sig
    rows: list[tuple[str, int, str, Path]] = []
    stack: list[tuple[tuple[str, ...], str]] = [((), os.fspath(db_gen_dir))]
    while stack:
        rel_parts, cur_path = stack.pop()
        try:
            with os.scandir(cur_path) as it:
                for entry in it:
                    try:
                        if entry.is_dir(follow_symlinks=False):
                            stack.append(((*rel_parts, entry.name), entry.path))
                        elif entry.name.lower().endswith(".fst") and entry.is_file():
                            parts = (*rel_parts, entry.name)
                            rel_posix_lower = "/".join(parts).casefold()
                            stem = entry.name[:-4]
                            rows.append((
                                _compact_key(stem),
                                len(parts),
                                rel_posix_lower,
                                Path(entry.path).resolve(),
                            ))
                    except OSError:
                        continue
        except OSError:
            continue
    rows.sort(key=lambda item: (item[1], item[2]))
    return tuple(rows)


def _list_plugin_db_fsts(db_gen_dir: Path) -> tuple[tuple[str, int, str, Path], ...]:
    return _list_plugin_db_fsts_cached(db_gen_dir, _tree_dir_mtime_sig(db_gen_dir))


@functools.lru_cache(maxsize=256)
def _list_preset_records_cached(
    plugin_dir: Path,
    mtime_sig: tuple[tuple[str, int], ...],
) -> tuple[tuple[str, str, str, str, int, Path], ...]:
    """Unified cache of `(rel_posix, rel_lower, fname_lower, category, depth, resolved_path)` for `.fst` files."""
    del mtime_sig
    rows: list[tuple[str, str, str, str, int, Path]] = []
    stack: list[tuple[tuple[str, ...], str]] = [((), os.fspath(plugin_dir))]
    while stack:
        rel_parts, cur_path = stack.pop()
        try:
            with os.scandir(cur_path) as it:
                for entry in it:
                    try:
                        if entry.is_dir(follow_symlinks=False):
                            stack.append(((*rel_parts, entry.name), entry.path))
                        elif entry.name.lower().endswith(".fst") and entry.is_file():
                            parts = (*rel_parts, entry.name)
                            rel_posix = "/".join(parts)
                            category = "/".join(rel_parts) if rel_parts else ""
                            rows.append((
                                rel_posix,
                                rel_posix.casefold(),
                                entry.name.casefold(),
                                category,
                                len(parts),
                                Path(entry.path).resolve(),
                            ))
                    except OSError:
                        continue
        except OSError:
            continue
    rows.sort(key=lambda item: item[1])
    return tuple(rows)


# Shared single LRU cache backing both `_list_preset_records` and `_list_fsts_in_dir`.
_list_fsts_in_dir_cached = _list_preset_records_cached


def _list_preset_records(plugin_dir: Path) -> tuple[tuple[str, str, str, str, int, Path], ...]:
    return _list_preset_records_cached(plugin_dir, _tree_dir_mtime_sig(plugin_dir))


def _list_fsts_in_dir(plugin_dir: Path) -> tuple[tuple[str, str, int, Path], ...]:
    return tuple(
        (rel_lower, fname_lower, depth, path)
        for _rel_posix, rel_lower, fname_lower, _category, depth, path in _list_preset_records(plugin_dir)
    )


def clear_cache() -> None:
    """Clear all cached factory preset directory lookups."""
    _list_plugin_folders_cached.cache_clear()
    _list_preset_records_cached.cache_clear()
    _list_direct_fsts_cached.cache_clear()
    _list_plugin_db_fsts_cached.cache_clear()
    _score_preset_records.cache_clear()


def _generator_search_roots(roots: Sequence[Path]) -> list[Path]:
    """Normalize a list of preset roots into concrete generator-preset directories."""
    out: list[Path] = []
    for raw in roots:
        try:
            p = Path(raw).expanduser()
            if not p.is_dir():
                continue
        except OSError:
            continue
        if p.name.casefold() == "effects":
            continue
        nested = p / "Data" / "Patches" / "Plugin presets" / "Generators"
        if nested.is_dir():
            out.append(nested)
            continue
        sub_presets = p / "Plugin presets" / "Generators"
        if sub_presets.is_dir():
            out.append(sub_presets)
            continue
        sub_gen = p / "Generators"
        if sub_gen.is_dir():
            out.append(sub_gen)
            continue
        out.append(p)
    return _dedupe_existing_dirs(out)


@functools.lru_cache(maxsize=256)
def _query_terms(text: str) -> tuple[tuple[tuple[str, tuple[str, ...], tuple[str, ...]], ...], bool]:
    """`((token, primary keywords, secondary keywords), ...)` of a query, and whether it asks for SFX."""
    tokens = re.findall(r"[a-z0-9]+", text.casefold())
    terms: list[tuple[str, tuple[str, ...], tuple[str, ...]]] = []
    for tok in tokens:
        kw_list = CHARACTER_FOLDER_KEYWORDS.get(tok)
        if kw_list:
            primary = tuple(dict.fromkeys((tok, *kw_list[:3])))
            terms.append((tok, primary, tuple(k for k in kw_list[3:] if k not in primary)))
        else:
            terms.append((tok, (tok,), ()))
    return tuple(terms), bool(set(tokens) & _SFX_REQUEST_TOKENS)


@functools.lru_cache(maxsize=16384)
def _preset_terms(rel_lower: str, fname_lower: str) -> tuple[tuple[str, ...], str, frozenset[str], str, frozenset[str]]:
    """`(folder segments, joined folders, folder tokens, stem, stem tokens)` of a preset path."""
    folder_segments = tuple(rel_lower.split("/")[:-1])
    folder_joined = " ".join(folder_segments)
    stem = fname_lower[:-4] if fname_lower.endswith(".fst") else fname_lower
    return (
        folder_segments,
        folder_joined,
        frozenset(re.findall(r"[a-z0-9]+", folder_joined)),
        stem,
        frozenset(re.findall(r"[a-z0-9]+", stem)),
    )


def _score_preset_for_character(
    rel_lower: str,
    fname_lower: str,
    depth: int,
    character: Any,
) -> int:
    """Score how well a preset's relative folder/filename matches a musical `character` query.

    Returns `0` when the preset does not match `character`. Higher scores prefer exact
    category folder matches, clean non-SFX/non-weird presets, native categories over
    artist banks, and shallower folder depth.
    """
    terms, want_sfx = _query_terms(_coerce_text(character))
    if not terms:
        return 0
    if fname_lower == "empty.fst" and all(tok != "empty" for tok, _primary, _secondary in terms):
        return 0

    folder_segments, folder_joined, folder_tokens, stem, stem_tokens = _preset_terms(rel_lower, fname_lower)

    total_score = 0
    for tok, primary, secondary in terms:
        folder_score = 0
        # Folder match (strongest signal across categorized FL factory subtrees).
        if any(seg in primary for seg in folder_segments):
            folder_score = 120
        elif any(
            (kw in folder_joined if " " in kw else kw in folder_tokens)
            for kw in primary
        ):
            folder_score = 80
        elif any(
            (kw in folder_joined if " " in kw else kw in folder_tokens)
            for kw in secondary
        ):
            folder_score = 40

        stem_score = 0
        # Filename stem match (refines within a category or matches flat folders like FL Keys).
        if tok in stem_tokens:
            stem_score = 65
        elif any(
            (kw in stem if " " in kw else kw in stem_tokens)
            for kw in primary
        ):
            stem_score = 50
        elif any(
            (kw in stem if " " in kw else kw in stem_tokens)
            for kw in secondary
        ):
            stem_score = 22
        elif any(len(kw) >= 4 and kw in stem for kw in primary):
            stem_score = 18
        elif any(len(kw) >= 4 and kw in stem for kw in secondary):
            stem_score = 10

        word_score = max(folder_score, stem_score)
        if folder_score > 0 and stem_score > 0:
            word_score += 15
        total_score += word_score

    if total_score <= 0:
        return 0

    if not want_sfx:
        if "sound fx" in folder_joined or bool(folder_tokens & _UNWANTED_FOLDER_TOKENS):
            total_score -= 90
        if bool(stem_tokens & _UNWANTED_STEM_TOKENS):
            total_score -= 45

    if any(seg.startswith("x ") for seg in folder_segments):
        total_score -= 12
    if "multi audio output" in folder_joined:
        total_score -= 15

    # Prefer shallower canonical folders slightly on otherwise equal matches.
    total_score -= max(0, depth - 1)
    return max(0, total_score)


@functools.lru_cache(maxsize=256)
def _score_preset_records(
    plugin_dir: Path,
    mtime_sig: tuple[tuple[str, int], ...],
    character: str,
) -> tuple[tuple[int, tuple[str, str, str, str, int, Path]], ...]:
    """`(score, record)` of every preset in one plugin folder that matches `character`."""
    return tuple(
        (score, rec)
        for rec in _list_preset_records_cached(plugin_dir, mtime_sig)
        if (score := _score_preset_for_character(rec[1], rec[2], rec[4], character)) > 0
    )


def _rank_plugin_folder_fsts(
    canonical_plugin: str,
    fsts: tuple[tuple[str, str, int, Path], ...],
    *,
    role: Any = None,
    character: Any = None,
) -> list[Path]:
    """Order `.fst` candidates inside a plugin's preset directory."""
    if not fsts:
        return []
    ordered: list[Path] = []
    seen: set[Path] = set()

    def _add(path: Path) -> None:
        if path not in seen:
            seen.add(path)
            ordered.append(path)

    # 0. Character-aware ranking across the plugin's categorized factory subtree when requested.
    char_clean = _coerce_text(character)
    role_clean = _coerce_text(role)
    if char_clean:
        char_tokens = re.findall(r"[a-z0-9]+", char_clean.casefold())
        role_tokens = re.findall(r"[a-z0-9]+", role_clean.casefold()) if role_clean else []
        has_char_category = bool(set(char_tokens) & _CATEGORY_TOKENS)
        # When BOTH `role` (e.g. "bass") and an adjective `character` (e.g. "warm") are given,
        # give strong category priority to `role` tokens so Bass presets beat Pad/Keys presets.
        use_role_priority = bool(
            role_tokens
            and not has_char_category
            and any(tok not in char_tokens for tok in role_tokens)
        )
        if use_role_priority:
            tiered_hits: list[tuple[int, int, int, int, str, Path]] = []
            for rel_lower, fname, depth, path in fsts:
                role_score = _score_preset_for_character(rel_lower, fname, depth, role_clean)
                char_score = _score_preset_for_character(rel_lower, fname, depth, char_clean)
                if role_score > 0 and char_score > 0:
                    role_cat = min(role_score, 120)
                    tiered_hits.append((-3, -(2 * char_score + role_cat), -role_score, depth, rel_lower, path))
                elif role_score > 0:
                    tiered_hits.append((-2, -role_score, 0, depth, rel_lower, path))
                elif char_score > 0:
                    tiered_hits.append((-1, -char_score, 0, depth, rel_lower, path))
            tiered_hits.sort(key=lambda item: (item[0], item[1], item[2], item[3], item[4]))
            for _tier, _pri, _sec, _depth, _rel, path in tiered_hits:
                _add(path)
        else:
            extra_role = (
                role_clean
                if role_tokens
                and role_clean.casefold() != char_clean.casefold()
                and bool(set(role_tokens) & _CATEGORY_TOKENS)
                and any(tok not in char_tokens for tok in role_tokens)
                else ""
            )
            char_hits: list[tuple[int, int, str, Path]] = []
            for rel_lower, fname, depth, path in fsts:
                score = _score_preset_for_character(rel_lower, fname, depth, char_clean)
                if score > 0:
                    if extra_role:
                        rscore = _score_preset_for_character(rel_lower, fname, depth, extra_role)
                        score += min(rscore, 120) // 2
                    char_hits.append((-score, depth, rel_lower, path))
            char_hits.sort(key=lambda item: (item[0], item[1], item[2]))
            for _neg_score, _depth, _rel, path in char_hits:
                _add(path)

    # 1. Preferred relative filenames (exact relative path first, then shallowest basename match).
    preferred = STOCK_GENERATOR_PREFERRED_FSTS.get(canonical_plugin, ("Default.fst",))
    for pref in preferred:
        pref_norm = pref.replace("\\", "/").strip("/").casefold()
        for rel_lower, _fname, _depth, path in fsts:
            if rel_lower == pref_norm:
                _add(path)
        if "/" not in pref_norm:
            name_hits = sorted(
                ((depth, rel_lower, path) for rel_lower, fname, depth, path in fsts if fname == pref_norm),
                key=lambda item: (item[0], item[1]),
            )
            for _depth, _rel, path in name_hits:
                _add(path)

    # 2. Role-guided match when a musical role was requested and preferred names weren't matched yet.
    if role_clean:
        role_key = role_clean.casefold()
        keywords = _ROLE_KEYWORDS.get(role_key, (role_key,) if role_key else ())
        if keywords:
            role_hits: list[tuple[int, str, Path]] = []
            for rel_lower, _fname, depth, path in fsts:
                if path in seen:
                    continue
                stem_text = rel_lower[:-4] if rel_lower.endswith(".fst") else rel_lower
                tokens = set(re.findall(r"[a-z0-9]+", stem_text))
                if any(kw in tokens or kw in stem_text for kw in keywords):
                    role_hits.append((depth, rel_lower, path))
            role_hits.sort(key=lambda item: (item[0], item[1]))
            for _depth, _rel, path in role_hits:
                _add(path)

    # 3. Remaining presets in alphabetical order (deprioritize "Empty.fst" if other presets exist).
    remaining = sorted(
        ((1 if fname == "empty.fst" else 0, rel_lower, path) for rel_lower, fname, _depth, path in fsts if path not in seen),
        key=lambda item: (item[0], item[1]),
    )
    for _is_empty, _rel, path in remaining:
        _add(path)

    return ordered


def _standalone_fst_candidates(
    compact_plugin: str,
    *,
    preset_roots: Sequence[Path] | None,
) -> list[Path]:
    """Find standalone `<Plugin>.fst` launcher presets (e.g. `FLEX.fst`) when no preset folder exists."""
    hits: list[Path] = []
    seen: set[Path] = set()

    def _add(path: Path) -> None:
        if path not in seen:
            seen.add(path)
            hits.append(path)

    if preset_roots is not None:
        raw_roots = [Path(r).expanduser() for r in preset_roots]
    elif "FLMCP_FL_PRESET_DIR" in os.environ:
        raw_env = os.environ.get("FLMCP_FL_PRESET_DIR", "").strip()
        raw_roots = [
            Path(os.path.expandvars(p.strip())).expanduser()
            for p in raw_env.split(os.pathsep)
            if p.strip()
        ]
    else:
        raw_roots = []
        for inst in _discover_fl_install_roots():
            for db_dir in (
                inst / "Data" / "Patches" / "Plugin database" / "Generators",
                inst / "Data" / "System" / "Plugin databases" / "Plugin database (alphabetical)" / "Generators",
            ):
                if db_dir.is_dir():
                    for stem_key, _depth, _rel, path in _list_plugin_db_fsts(db_dir.resolve()):
                        if stem_key == compact_plugin:
                            _add(path)
            sys_dir = inst / "Data" / "System"
            if sys_dir.is_dir():
                for stem_key, path in _list_direct_fsts(sys_dir.resolve()):
                    if stem_key == compact_plugin:
                        _add(path)
        return hits

    for r in _dedupe_existing_dirs(raw_roots):
        for direct_dir in _dedupe_existing_dirs([r, r / "Generators"]):
            for stem_key, path in _list_direct_fsts(direct_dir):
                if stem_key == compact_plugin:
                    _add(path)
        for db_dir in _dedupe_existing_dirs([
            r / "Plugin database" / "Generators",
            r / "Data" / "Patches" / "Plugin database" / "Generators",
            r / "Data" / "System" / "Plugin databases" / "Plugin database (alphabetical)" / "Generators",
        ]):
            for stem_key, _depth, _rel, path in _list_plugin_db_fsts(db_dir):
                if stem_key == compact_plugin:
                    _add(path)
        for sys_dir in _dedupe_existing_dirs([r / "Data" / "System"]):
            for stem_key, path in _list_direct_fsts(sys_dir):
                if stem_key == compact_plugin:
                    _add(path)
    return hits


def _folder_factory_generator_fsts(
    plugin: Any,
    *,
    role: Any = None,
    character: Any = None,
    preset_roots: Sequence[Path] | None = None,
) -> tuple[str, str, list[Path]]:
    """Return `(canonical_plugin, compact_key, ordered_folder_candidates)` for `plugin`."""
    canonical, compact = _normalize_plugin_name(plugin)
    if not canonical or not compact:
        return "", "", []

    if preset_roots is not None:
        gen_roots = _generator_search_roots(preset_roots)
    else:
        gen_roots = _generator_search_roots(find_fl_install_data_dirs())

    candidates: list[Path] = []
    seen: set[Path] = set()
    canon_lower = canonical.casefold()
    raw_lower = _coerce_text(plugin).casefold()

    for gen_root in gen_roots:
        folders = _list_plugin_folders(gen_root)
        # Prefer exact case-insensitive folder match, then compact-key normalized match.
        matched_dirs: list[Path] = [
            path for exact, _comp, path in folders if exact in (canon_lower, raw_lower)
        ]
        if not matched_dirs:
            matched_dirs = [path for _exact, comp, path in folders if comp == compact]
        for plugin_dir in matched_dirs:
            fsts = _list_fsts_in_dir(plugin_dir)
            for path in _rank_plugin_folder_fsts(canonical, fsts, role=role, character=character):
                if path not in seen:
                    seen.add(path)
                    candidates.append(path)

    return canonical, compact, candidates


def _candidate_factory_generator_fsts(
    plugin: Any,
    *,
    role: Any = None,
    character: Any = None,
    preset_roots: Sequence[Path] | None = None,
    include_standalone: bool | None = None,
) -> list[Path]:
    """Return ordered candidate factory `.fst` paths for `plugin`.

    Skips `_standalone_fst_candidates` when a plugin preset folder already matched
    unless `include_standalone=True`.
    """
    _canonical, compact, candidates = _folder_factory_generator_fsts(
        plugin, role=role, character=character, preset_roots=preset_roots,
    )
    if not compact:
        return []

    need_standalone = (not candidates) if include_standalone is None else bool(include_standalone)
    if need_standalone:
        seen = set(candidates)
        for path in _standalone_fst_candidates(compact, preset_roots=preset_roots):
            if path not in seen:
                seen.add(path)
                candidates.append(path)

    return candidates


def _capped_folder_attempts(canonical_plugin: str, folder_candidates: Sequence[Path]) -> list[Path]:
    """Cap fallback harvest attempts to top ranked candidates plus any preferred defaults."""
    if len(folder_candidates) <= _MAX_FALLBACK_HARVEST_ATTEMPTS:
        return list(folder_candidates)
    chosen = list(folder_candidates[:_MAX_FALLBACK_HARVEST_ATTEMPTS])
    seen = set(chosen)
    preferred_names = {
        Path(pref.replace("\\", "/")).name.casefold()
        for pref in STOCK_GENERATOR_PREFERRED_FSTS.get(canonical_plugin, ("Default.fst",))
    }
    for path in folder_candidates[_MAX_FALLBACK_HARVEST_ATTEMPTS:]:
        if path not in seen and path.name.casefold() in preferred_names:
            seen.add(path)
            chosen.append(path)
    return chosen


def list_factory_presets(
    plugin: Any,
    *,
    character: Any = None,
    limit: int = 20,
    preset_roots: Sequence[Path] | None = None,
) -> list[dict[str, Any]]:
    """List installed FL Studio factory `.fst` presets for `plugin`, optionally ranked by `character`.

    Uses recursive directory-mtime caching so repeated queries across FL's 5,812+ presets are fast.
    When `character` is provided, returns matching presets sorted by relevance (descending),
    folder depth (ascending), and relative path (alphabetical).
    """
    return list_factory_presets_multi(plugin, [character], limit=limit, preset_roots=preset_roots)[0]


def list_factory_presets_multi(
    plugin: Any,
    characters: Sequence[Any],
    *,
    limit: int = 20,
    preset_roots: Sequence[Path] | None = None,
) -> list[list[dict[str, Any]]]:
    """One `list_factory_presets` result per entry of `characters`, checking the disk for changes once.

    Finding FL and walking a plugin's preset folders costs more than ranking them, so use this for
    several queries about one plugin.
    """
    empty: list[list[dict[str, Any]]] = [[] for _ in characters]
    if limit <= 0 or not characters:
        return empty
    canonical, compact = _normalize_plugin_name(plugin)
    if not canonical or not compact:
        return empty

    canon_lower = canonical.casefold()
    raw_lower = _coerce_text(plugin).casefold()

    for attempt in range(2):
        if preset_roots is not None:
            gen_roots = _generator_search_roots(preset_roots)
        else:
            gen_roots = _generator_search_roots(find_fl_install_data_dirs())

        trees: list[tuple[Path, tuple[tuple[str, int], ...]]] = []
        for gen_root in gen_roots:
            folders = _list_plugin_folders(gen_root)
            matched_dirs: list[Path] = [
                path for exact, _comp, path in folders if exact in (canon_lower, raw_lower)
            ]
            if not matched_dirs:
                matched_dirs = [path for _exact, comp, path in folders if comp == compact]
            trees.extend((plugin_dir, _tree_dir_mtime_sig(plugin_dir)) for plugin_dir in matched_dirs)

        results = [
            _select_presets(canonical, compact, trees, _coerce_text(character), int(limit), preset_roots)
            for character in characters
        ]
        on_disk = {row["path"]: Path(row["path"]).is_file() for rows in results for row in rows}
        if attempt == 0 and not all(on_disk.values()):
            clear_cache()
            continue
        return [[row for row in rows if on_disk[row["path"]]] for rows in results]

    return empty


def _select_presets(
    canonical: str,
    compact: str,
    trees: Sequence[tuple[Path, tuple[tuple[str, int], ...]]],
    char_clean: str,
    limit: int,
    preset_roots: Sequence[Path] | None,
) -> list[dict[str, Any]]:
    """The first `limit` presets in `trees`: ranked by `char_clean`, or in default order when it is empty."""

    def _row(path: Path, rel_posix: str, category: str, score: int) -> dict[str, Any]:
        return {
            "plugin": canonical,
            "name": path.stem,
            "category": category,
            "relative_path": rel_posix,
            "path": str(path),
            "score": score,
        }

    seen: set[Path] = set()
    if char_clean:
        hits: list[tuple[int, int, str, Path, str, str]] = []
        for plugin_dir, mtime_sig in trees:
            for score, record in _score_preset_records(plugin_dir, mtime_sig, char_clean):
                rel_posix, rel_lower, _fname_lower, category, depth, path = record
                if path not in seen:
                    seen.add(path)
                    hits.append((-score, depth, rel_lower, path, rel_posix, category))
        hits.sort(key=lambda item: item[:3])
        return [
            _row(path, rel_posix, category, -neg_score)
            for neg_score, _depth, _rel, path, rel_posix, category in hits[:limit]
        ]

    rows: list[dict[str, Any]] = []
    for plugin_dir, mtime_sig in trees:
        records = _list_preset_records_cached(plugin_dir, mtime_sig)
        fsts = tuple((rel_lower, fname_lower, depth, path) for _rp, rel_lower, fname_lower, _cat, depth, path in records)
        by_path = {path: (rel_posix, category) for rel_posix, _rl, _fl, category, _d, path in records}
        for path in _rank_plugin_folder_fsts(canonical, fsts):
            if path not in seen:
                seen.add(path)
                rows.append(_row(path, *by_path[path], 0))
    if not rows:
        for path in _standalone_fst_candidates(compact, preset_roots=preset_roots):
            if path not in seen:
                seen.add(path)
                rows.append(_row(path, path.name, "", 0))
    return rows[:limit]


def resolve_factory_generator_fst(
    plugin: Any,
    *,
    role: Any = None,
    character: Any = None,
    preset_roots: Sequence[Path] | None = None,
) -> Path | None:
    """Resolve an installed FL Studio factory `.fst` preset for `plugin`.

    Normalizes common plugin spellings (e.g. `"3xOsc"` -> `"3x Osc"`), ranks by `character`
    (combining `role` category priority when `character` is an adjective) across categorized
    factory subfolders when given, otherwise prefers `STOCK_GENERATOR_PREFERRED_FSTS`,
    optionally uses `role` when no preferred preset is present, and falls back to the first
    alphabetical `.fst` in the plugin folder (or a factory Plugin database launcher `.fst`
    such as `FLEX.fst`).
    """
    for attempt in range(2):
        candidates = _candidate_factory_generator_fsts(
            plugin, role=role, character=character, preset_roots=preset_roots,
        )
        if not candidates:
            return None
        stale_miss = False
        for cand in candidates:
            if cand.is_file():
                return cand
            if attempt == 0:
                stale_miss = True
                break
        if stale_miss:
            clear_cache()
            continue
        return None
    return None


def _extract_valid_graft(
    fst_path: Path,
    *,
    target_version: tuple[int, ...] | None,
    compact_plugin: str | None = None,
) -> dict[str, Any] | None:
    from . import patch_mine

    eff_target = target_version if target_version is not None else patch_mine.DEFAULT_TARGET_VERSION
    try:
        harvested = patch_mine.harvest_file(fst_path)
    except (OSError, ValueError, struct.error) as exc:
        log.debug("Factory preset %s could not be harvested: %s", fst_path, exc)
        return None
    channels = harvested.get("channels") or []
    if not channels:
        log.debug("Factory preset %s yielded no generator channel (%s)", fst_path, harvested.get("skipped"))
        return None
    item = dict(channels[0])
    try:
        ver_warnings = patch_mine._check_version(item.get("source_version") or "", eff_target, allow_newer=False)
    except ValueError as exc:
        log.debug("Factory preset %s incompatible with target version %s: %s", fst_path, eff_target, exc)
        return None
    item["warnings"] = list(item.get("warnings") or []) + ver_warnings
    graft = {"ok": True, **item}
    if not graft.get("plugin") or not graft.get("ev212") or not graft.get("ev213"):
        return None
    if compact_plugin:
        _, actual_compact = _normalize_plugin_name(str(graft["plugin"]))
        if actual_compact != compact_plugin:
            log.debug(
                "Factory preset %s declares plugin %r (%s), expected %r; rejecting",
                fst_path, graft["plugin"], actual_compact, compact_plugin,
            )
            return None
    return graft


def load_factory_generator_graft(
    plugin: Any,
    *,
    role: Any = None,
    character: Any = None,
    target_version: tuple[int, ...] | None = None,
    preset_roots: Sequence[Path] | None = None,
) -> dict[str, Any] | None:
    """Harvest an installed factory `.fst` into a ready-to-use Patch Mine `patch_graft`.

    Computes candidates once, caps folder fallback harvest attempts to the top ranked
    candidates plus preferred defaults, lazily falls back to standalone launcher presets
    only if needed, and invalidates stale cached entries if a file vanished on disk.
    Returns `None` when FL Studio is not installed, `plugin` has no factory `.fst`,
    or the preset is incompatible with `target_version`. Never raises on missing installs.
    """
    canonical, compact_plugin = _normalize_plugin_name(plugin)
    if not compact_plugin:
        return None

    for attempt in range(2):
        try:
            _canon, _comp, folder_candidates = _folder_factory_generator_fsts(
                plugin, role=role, character=character, preset_roots=preset_roots,
            )
        except Exception as exc:  # noqa: BLE001 - never crash builds on discovery errors
            log.debug("Factory preset lookup failed for %r: %s", plugin, exc)
            return None

        stale_miss = False
        tried: set[Path] = set()
        for cand in _capped_folder_attempts(canonical, folder_candidates):
            tried.add(cand)
            if not cand.is_file():
                if attempt == 0:
                    stale_miss = True
                    break
                continue
            graft = _extract_valid_graft(cand, target_version=target_version, compact_plugin=compact_plugin)
            if graft is not None:
                return graft

        if stale_miss:
            clear_cache()
            continue

        # Lazily scan standalone launcher `.fst` files only when no folder candidate matched/succeeded.
        try:
            standalone_candidates = _standalone_fst_candidates(compact_plugin, preset_roots=preset_roots)
        except Exception as exc:  # noqa: BLE001
            log.debug("Standalone factory preset lookup failed for %r: %s", plugin, exc)
            return None

        for cand in standalone_candidates:
            if cand in tried:
                continue
            tried.add(cand)
            if not cand.is_file():
                if attempt == 0:
                    stale_miss = True
                    break
                continue
            graft = _extract_valid_graft(cand, target_version=target_version, compact_plugin=compact_plugin)
            if graft is not None:
                return graft

        if stale_miss:
            clear_cache()
            continue
        return None

    return None


def bootstrap_factory_patch_mine(
    db_path: str | Path | None = None,
    *,
    preset_roots: Sequence[Path] | None = None,
) -> dict[str, Any]:
    """Index only FL Studio's factory `Plugin presets/Generators` + `Effects` into Patch Mine.

    Fast helper intended for `flmcp install` / `fl_setup(action="fix")` so Patch Mine is
    pre-populated with installed factory presets without scanning user `.flp` projects.
    """
    from . import patch_mine

    db = Path(db_path).expanduser() if db_path else patch_mine.default_db_path()
    if preset_roots is not None:
        roots = _dedupe_existing_dirs([Path(r).expanduser() for r in preset_roots])
    else:
        roots = find_fl_install_data_dirs()

    if not roots:
        return {
            "ok": False,
            "db_path": str(db),
            "roots": [],
            "scanned": 0,
            "indexed": 0,
            "unchanged": 0,
            "skipped": 0,
            "errors": 0,
            "pruned": 0,
            "truncated": False,
            "patches": {"channel": 0, "mixer": 0},
            "error": "No FL Studio factory preset directories found",
            "hint": "Install FL Studio or set FLMCP_FL_PRESET_DIR / FLMCP_FL_INSTALL_DIR.",
        }

    return patch_mine.index_patches(
        roots=roots,
        include_factory=False,
        include_user=False,
        include_flps=False,
        max_files=16000,
        db_path=db,
    )


__all__ = [
    "CHARACTER_FOLDER_KEYWORDS",
    "STOCK_GENERATOR_PREFERRED_FSTS",
    "bootstrap_factory_patch_mine",
    "clear_cache",
    "find_fl_install_data_dirs",
    "list_factory_presets",
    "list_factory_presets_multi",
    "load_factory_generator_graft",
    "resolve_factory_generator_fst",
]
