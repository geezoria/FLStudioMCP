"""Locations under FL Studio's user data folder and its install folder."""

from __future__ import annotations

import os
import re
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

_SHARED_PATHS_KEY = r"Software\Image-Line\Shared\Paths"
_FL_VER_RE = re.compile(r"FL Studio\s*(\d+)", re.IGNORECASE)
_MCPB_PLACEHOLDER_RE = re.compile(r"^\$\{(?:user_config\.[A-Za-z0-9_.-]+|__dirname)\}$")


def _clean_env_path(key: str) -> str | None:
    """Return a trimmed env path override, ignoring empty/whitespace or literal `${...}` placeholders."""
    raw = os.environ.get(key)
    if raw is None:
        return None
    stripped = raw.strip()
    if not stripped or _MCPB_PLACEHOLDER_RE.fullmatch(stripped):
        return None
    return stripped


def fl_version_sort_key(name: str) -> tuple[int, int, str]:
    """Sort FL Studio folder/key names numerically so 2026 > 26 > 2025 > 2024 > 21 > 9."""
    m = _FL_VER_RE.search(name)
    if not m:
        return (0, 0, name.casefold())
    num = int(m.group(1))
    # Map 2-digit FL 24..99 (registry keys like "FL Studio 26") alongside 4-digit years (2024..).
    if num >= 2000:
        rank = num
    elif num >= 24:
        rank = 2000 + num
    else:
        rank = num
    return (rank, num, name.casefold())


def _registry_path(name: str) -> str | None:
    """A value under HKCU\\Software\\Image-Line\\Shared\\Paths (Windows only)."""
    if sys.platform != "win32":
        return None
    try:
        import winreg
    except ImportError:
        return None

    try:
        with winreg.OpenKey(winreg.HKEY_CURRENT_USER, _SHARED_PATHS_KEY) as key:
            value, _ = winreg.QueryValueEx(key, name)
    except OSError:
        return None
    if isinstance(value, str) and value.strip():
        return os.path.expandvars(value.strip())
    return None


def _mac_reg_xml_root() -> ET.Element | None:
    """Load FL Studio's macOS registry mirror (`~/Library/Preferences/Image-Line/reg.xml`)."""
    if sys.platform != "darwin":
        return None
    from .mac_reg import reg_xml_path

    reg_file = reg_xml_path()
    if not reg_file.is_file():
        return None
    try:
        return ET.parse(reg_file).getroot()
    except (OSError, ET.ParseError):
        return None


def _mac_reg_find_key(root: ET.Element, parts: tuple[str, ...]) -> ET.Element | None:
    """Walk nested `<Key Name="...">` nodes case-insensitively inside macOS `reg.xml`."""
    # reg.xml wraps HKCU under <XMLReg><Key Name="Key1"><Key Name="HKEY_CURRENT_USER">...
    node: ET.Element | None = None
    for elem in root.iter("Key"):
        if (elem.attrib.get("Name") or "").casefold() == "hkey_current_user":
            node = elem
            break
    if node is None:
        return None
    for part in parts:
        want = part.casefold()
        nxt = None
        for child in node:
            if child.tag == "Key" and (child.attrib.get("Name") or "").casefold() == want:
                nxt = child
                break
        if nxt is None:
            return None
        node = nxt
    return node


def _mac_reg_values(key_elem: ET.Element | None) -> dict[str, str]:
    if key_elem is None:
        return {}
    out: dict[str, str] = {}
    for child in key_elem:
        if child.tag == "Value":
            name = child.attrib.get("Name")
            if name is not None:
                val = child.attrib.get("Value")
                if val is None:
                    val = (child.text or "").strip()
                out[name] = val
    return out


def _mac_shared_path(name: str) -> str | None:
    root = _mac_reg_xml_root()
    if root is None:
        return None
    vals = _mac_reg_values(_mac_reg_find_key(root, ("Software", "Image-Line", "Shared", "Paths")))
    for k, v in vals.items():
        if k.casefold() == name.casefold() and v.strip():
            return os.path.expandvars(v.strip())
    return None


def documents_dir() -> Path:
    """The user's Documents folder, following a OneDrive or custom redirect on Windows."""
    if sys.platform == "win32":
        import ctypes
        from ctypes import wintypes
        from uuid import UUID

        # FOLDERID_Documents
        guid = (ctypes.c_byte * 16).from_buffer_copy(UUID("{FDD39AD0-238F-46AF-ADB4-6C85480369C7}").bytes_le)
        out = wintypes.LPWSTR()
        try:
            try:
                status = ctypes.windll.shell32.SHGetKnownFolderPath(ctypes.byref(guid), 0, None, ctypes.byref(out))
                if status == 0 and out.value:
                    return Path(out.value)
            finally:
                ctypes.windll.ole32.CoTaskMemFree(out)  # required even when the call fails
        except (AttributeError, OSError):
            pass
    return Path.home() / "Documents"


def user_data_dir() -> Path:
    """FL's user data folder (`Documents/Image-Line` by default).

    `FLMCP_USER_DATA_DIR` overrides it, for a folder set in FL's Options > File
    settings that the registry / macOS `reg.xml` doesn't show.
    """
    override = _clean_env_path("FLMCP_USER_DATA_DIR")
    if override:
        return Path(os.path.expandvars(override)).expanduser()
    shared_data = _registry_path("Shared data") or _mac_shared_path("Shared data")
    if shared_data:
        return Path(shared_data).expanduser()
    return documents_dir() / "Image-Line"


def settings_dir() -> Path:
    return user_data_dir() / "FL Studio" / "Settings"


def bridge_dir() -> Path:
    override = _clean_env_path("FLMCP_BRIDGE_DIR")
    if override:
        return Path(os.path.expandvars(override)).expanduser()
    return settings_dir() / "Hardware" / "fLMCP Bridge"


def piano_roll_dir() -> Path:
    return settings_dir() / "Piano roll scripts"


def plugin_database_dir() -> Path:
    """FL's Plugin database: one .fst preset per plugin, kept by the Plugin Manager."""
    return user_data_dir() / "FL Studio" / "Presets" / "Plugin database"


def fl_install_dir() -> Path | None:
    """FL Studio's install folder (the one with Data/ and Shared/) on Windows or macOS."""
    override = _clean_env_path("FLMCP_FL_INSTALL_DIR")
    if override:
        p = Path(os.path.expandvars(override)).expanduser()
        return p if p.is_dir() else None
    if sys.platform == "win32":
        install = _registry_path("Install path")
        return Path(install) if install else None
    if sys.platform == "darwin":
        candidates: list[Path] = []
        for apps in (Path("/Applications"), Path.home() / "Applications"):
            if apps.is_dir():
                candidates.extend(apps.glob("FL Studio*.app/Contents/Resources/FL"))
        candidates.sort(key=lambda p: fl_version_sort_key(p.parents[2].name), reverse=True)
        for candidate in candidates:
            if candidate.is_dir():
                return candidate
    return None


def plugin_preset_dirs() -> list[tuple[str, Path]]:
    """User and factory `.fst` plugin preset roots (`(source, path)`), user first."""
    roots: list[tuple[str, Path]] = [
        ("user", user_data_dir() / "FL Studio" / "Presets" / "Plugin presets"),
    ]
    install = fl_install_dir()
    if install is not None:
        roots.append(("factory", install / "Data" / "Patches" / "Plugin presets"))
    return roots


def mixer_preset_dirs() -> list[tuple[str, Path]]:
    """User and factory `.fst` mixer track preset roots (`(source, path)`), user first."""
    roots: list[tuple[str, Path]] = [
        ("user", user_data_dir() / "FL Studio" / "Presets" / "Mixer presets"),
    ]
    install = fl_install_dir()
    if install is not None:
        roots.append(("factory", install / "Data" / "Patches" / "Mixer presets"))
    return roots


def sample_search_dirs() -> list[Path]:
    """Discover existing FL Studio user & factory sample directories."""
    candidates: list[Path] = []
    ud = user_data_dir()
    for rel in (
        Path("FL Studio") / "Audio",
        Path("FL Studio") / "Patches" / "Packs",
        Path("FL Studio") / "Packs",
    ):
        candidates.append(ud / rel)

    install = fl_install_dir()
    if install is not None:
        candidates.append(install / "Data" / "Patches" / "Packs")

    if sys.platform == "win32":
        import winreg
        try:
            with winreg.OpenKey(winreg.HKEY_CURRENT_USER, r"Software\Image-Line") as root:
                i = 0
                fl_keys: list[str] = []
                while True:
                    try:
                        sub = winreg.EnumKey(root, i)
                        i += 1
                    except OSError:
                        break
                    if sub.startswith("FL Studio "):
                        fl_keys.append(sub)
                for sub in sorted(fl_keys, key=fl_version_sort_key, reverse=True):
                    for leaf in ("Favorite dirs", "Search paths"):
                        try:
                            with winreg.OpenKey(root, f"{sub}\\{leaf}") as sk:
                                j = 0
                                while True:
                                    try:
                                        _name, val, _ = winreg.EnumValue(sk, j)
                                        j += 1
                                    except OSError:
                                        break
                                    if isinstance(val, str) and val.strip():
                                        p = Path(os.path.expandvars(val.strip())).expanduser()
                                        if p.is_dir():
                                            candidates.append(p)
                        except OSError:
                            continue
        except OSError:
            pass
    elif sys.platform == "darwin":
        reg_root = _mac_reg_xml_root()
        il_key = _mac_reg_find_key(reg_root, ("Software", "Image-Line")) if reg_root is not None else None
        if il_key is not None:
            fl_children = [
                c for c in il_key
                if c.tag == "Key" and (c.attrib.get("Name") or "").startswith("FL Studio ")
            ]
            for fl_node in sorted(fl_children, key=lambda n: fl_version_sort_key(n.attrib.get("Name", "")), reverse=True):
                for leaf in ("Favorite dirs", "Search paths"):
                    leaf_node = next(
                        (c for c in fl_node if c.tag == "Key" and (c.attrib.get("Name") or "").casefold() == leaf.casefold()),
                        None,
                    )
                    for val in _mac_reg_values(leaf_node).values():
                        if val.strip() and not val.strip().isdigit():
                            p = Path(os.path.expandvars(val.strip())).expanduser()
                            if p.is_dir():
                                candidates.append(p)

    seen: set[Path] = set()
    out: list[Path] = []
    for p in candidates:
        if p.is_dir():
            resolved = p.resolve()
            if resolved not in seen:
                seen.add(resolved)
                out.append(resolved)
    return out


def sample_index_db_path() -> Path:
    """Path to the local SQLite semantic sample index."""
    override = _clean_env_path("FLMCP_SAMPLE_INDEX_DB")
    if override:
        return Path(os.path.expandvars(override)).expanduser()
    return user_data_dir() / "fLMCP" / "sample_index.sqlite3"
