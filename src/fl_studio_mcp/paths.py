"""Locations under FL Studio's user data folder and its install folder."""

from __future__ import annotations

import os
import sys
from pathlib import Path

_SHARED_PATHS_KEY = r"Software\Image-Line\Shared\Paths"


def _registry_path(name: str) -> str | None:
    """A value under HKCU\\Software\\Image-Line\\Shared\\Paths (Windows only)."""
    if sys.platform != "win32":
        return None
    import winreg

    try:
        with winreg.OpenKey(winreg.HKEY_CURRENT_USER, _SHARED_PATHS_KEY) as key:
            value, _ = winreg.QueryValueEx(key, name)
    except OSError:
        return None
    if isinstance(value, str) and value.strip():
        return os.path.expandvars(value.strip())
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
    settings that the registry doesn't show (or on macOS).
    """
    override = os.environ.get("FLMCP_USER_DATA_DIR")
    if override:
        return Path(os.path.expandvars(override)).expanduser()
    shared_data = _registry_path("Shared data")
    if shared_data:
        return Path(shared_data)
    return documents_dir() / "Image-Line"


def settings_dir() -> Path:
    return user_data_dir() / "FL Studio" / "Settings"


def bridge_dir() -> Path:
    override = os.environ.get("FLMCP_BRIDGE_DIR")
    if override:
        return Path(os.path.expandvars(override)).expanduser()
    return settings_dir() / "Hardware" / "fLMCP Bridge"


def piano_roll_dir() -> Path:
    return settings_dir() / "Piano roll scripts"


def plugin_database_dir() -> Path:
    """FL's Plugin database: one .fst preset per plugin, kept by the Plugin Manager."""
    return user_data_dir() / "FL Studio" / "Presets" / "Plugin database"


def fl_install_dir() -> Path | None:
    """FL Studio's install folder (the one with Data/ and Shared/), if the registry knows it."""
    install = _registry_path("Install path")
    return Path(install) if install else None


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
                for sub in sorted(fl_keys, reverse=True):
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
    override = os.environ.get("FLMCP_SAMPLE_INDEX_DB")
    if override:
        return Path(os.path.expandvars(override)).expanduser()
    return user_data_dir() / "fLMCP" / "sample_index.sqlite3"
