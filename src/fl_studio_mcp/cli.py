"""`flmcp` command line: run the server, standalone console, install, diagnose.

    flmcp                 run the MCP server over stdio (what MCP clients launch)
    flmcp --http          run the MCP server over localhost Streamable HTTP
    flmcp console         open the standalone Session Console in a local browser
    flmcp jam             work on a drum & bass track together with your AI app
    flmcp install         copy the bridge scripts into FL Studio, enable the
                          controller and register the server with MCP clients
    flmcp doctor          check every link of the chain and say what to fix
    flmcp config          print config snippets for MCP clients
    flmcp uninstall       remove the FL Studio scripts (and client entries)
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import math
import os
import re
import shlex
import shutil
import subprocess
import sys
import threading
import time
from collections.abc import Sequence
from contextlib import closing
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from . import __version__
from . import paths
from .midi_wake import midi_output_names, virtual_wake_available, virtual_wake_port_name, wake_port_name
from .bridge_client import HEARTBEAT_MAX_AGE
from .protocol import PROTOCOL

log = logging.getLogger(__name__)

SERVER_NAME = "flmcp"
LEGACY_SERVER_NAMES = ("fl-studio-mcp",)
BRIDGE_SCRIPT = "device_FLStudioMCP.py"
PIANO_ROLL_SCRIPT = "ComposeWithLLM.pyscript"
DEFAULT_MIDI_PORT = "fLMCP"
# The names in tools/_toolsets.py, which would load every tool.
EXTENSIONS = ("dnb",)
_TOOLSETS_ENV = "FLMCP_TOOLSETS"


# ---------------------------------------------------------------------------
# Locating the FL-side files shipped with the package
# ---------------------------------------------------------------------------

def bundled_bridge_dir() -> Path:
    """Directory holding the FL-side scripts (wheel: package data, dev: repo)."""
    here = Path(__file__).resolve().parent
    for candidate in (here / "fl_bridge", here.parents[1] / "fl_bridge"):
        if (candidate / BRIDGE_SCRIPT).is_file():
            return candidate
    raise FileNotFoundError("FL bridge scripts not found next to the package")


def _sha(path: Path) -> str | None:
    try:
        return hashlib.sha256(path.read_bytes()).hexdigest()
    except OSError:
        return None


def script_version(path: Path) -> str | None:
    try:
        text = path.read_text(encoding="utf-8-sig", errors="replace")
    except (OSError, UnicodeError):
        return None
    match = re.search(r'^BRIDGE_VERSION\s*=\s*["\']([^"\']+)["\']', text, re.M)
    return match.group(1) if match else None


# ---------------------------------------------------------------------------
# FL Studio MIDI settings (Windows registry)
# ---------------------------------------------------------------------------

def _fl_registry_roots() -> list[str]:
    """`Software\\Image-Line\\FL Studio NN` keys, newest first."""
    if sys.platform != "win32":
        return []
    import winreg

    names: list[str] = []
    try:
        with winreg.OpenKey(winreg.HKEY_CURRENT_USER, r"Software\Image-Line") as key:
            i = 0
            while True:
                try:
                    name = winreg.EnumKey(key, i)
                except OSError:
                    break
                i += 1
                if re.fullmatch(r"FL Studio \d+", name):
                    names.append(name)
    except OSError:
        return []
    names.sort(key=paths.fl_version_sort_key, reverse=True)
    return ["Software\\Image-Line\\" + name for name in names]


def fl_midi_inputs() -> list[dict[str, Any]]:
    """MIDI input rows FL has seen, with the controller script assigned to each."""
    if sys.platform == "darwin":
        from .mac_reg import fl_midi_inputs_mac
        return fl_midi_inputs_mac()
    if sys.platform != "win32":
        return []
    import winreg

    rows = []
    for root in _fl_registry_roots():
        base = root + r"\Devices\MIDI input"
        try:
            with winreg.OpenKey(winreg.HKEY_CURRENT_USER, base) as key:
                i = 0
                while True:
                    try:
                        port = winreg.EnumKey(key, i)
                    except OSError:
                        break
                    i += 1
                    values: dict[str, Any] = {}
                    with winreg.OpenKey(key, port) as sub:
                        j = 0
                        while True:
                            try:
                                n, v, _ = winreg.EnumValue(sub, j)
                            except OSError:
                                break
                            j += 1
                            values[n] = v
                    rows.append({"fl": root.rsplit("\\", 1)[-1], "port": port, **values})
        except OSError:
            continue
    return rows


_REAL_SUBPROCESS_RUN = subprocess.run
_FL_COUNT_TTL_SEC = 1.0
_FL_COUNT_LOCK = threading.Lock()
_fl_count_cache: tuple[str, float, int] | None = None
_FL_WIN_EXE_NAMES = frozenset({"fl64.exe", "fl64 (scaled).exe"})


_WIN32_TOOLHELP: tuple[Any, Any] | None = None


def _get_win32_toolhelp() -> tuple[Any, Any] | None:
    global _WIN32_TOOLHELP
    with _FL_COUNT_LOCK:
        if _WIN32_TOOLHELP is not None:
            return _WIN32_TOOLHELP
        try:
            import ctypes
            from ctypes import wintypes

            class PROCESSENTRY32W(ctypes.Structure):
                _fields_ = [
                    ("dwSize", wintypes.DWORD),
                    ("cntUsage", wintypes.DWORD),
                    ("th32ProcessID", wintypes.DWORD),
                    ("th32DefaultHeapID", ctypes.c_size_t),
                    ("th32ModuleID", wintypes.DWORD),
                    ("cntThreads", wintypes.DWORD),
                    ("th32ParentProcessID", wintypes.DWORD),
                    ("pcPriClassBase", ctypes.c_long),
                    ("dwFlags", wintypes.DWORD),
                    ("szExeFile", ctypes.c_wchar * 260),
                ]

            k32 = ctypes.WinDLL("kernel32", use_last_error=True)  # type: ignore[attr-defined]
            k32.CreateToolhelp32Snapshot.restype = wintypes.HANDLE
            k32.CreateToolhelp32Snapshot.argtypes = [wintypes.DWORD, wintypes.DWORD]
            k32.Process32FirstW.restype = wintypes.BOOL
            k32.Process32FirstW.argtypes = [wintypes.HANDLE, ctypes.POINTER(PROCESSENTRY32W)]
            k32.Process32NextW.restype = wintypes.BOOL
            k32.Process32NextW.argtypes = [wintypes.HANDLE, ctypes.POINTER(PROCESSENTRY32W)]
            k32.CloseHandle.restype = wintypes.BOOL
            k32.CloseHandle.argtypes = [wintypes.HANDLE]
            _WIN32_TOOLHELP = (k32, PROCESSENTRY32W)
            return _WIN32_TOOLHELP
        except Exception:
            return None


def _win32_fl_instance_count() -> int | None:
    """Count running FL Studio processes via native Win32 Toolhelp32, or None on failure."""
    bindings = _get_win32_toolhelp()
    if bindings is None:
        return None
    try:
        import ctypes

        k32, entry_cls = bindings
        snap = k32.CreateToolhelp32Snapshot(0x2, 0)  # TH32CS_SNAPPROCESS
        invalid_handle = ctypes.c_void_p(-1).value
        if not snap or snap == invalid_handle:
            return None
        try:
            entry = entry_cls()
            entry.dwSize = ctypes.sizeof(entry_cls)
            count = 0
            ok = k32.Process32FirstW(snap, ctypes.byref(entry))
            if not ok:
                return None
            while ok:
                if str(entry.szExeFile).strip().casefold() in _FL_WIN_EXE_NAMES:
                    count += 1
                ok = k32.Process32NextW(snap, ctypes.byref(entry))
            err = ctypes.get_last_error()
            if err not in (0, 18):  # ERROR_NO_MORE_FILES = 18
                return None
            return count
        finally:
            k32.CloseHandle(snap)
    except Exception:
        return None


def _tasklist_fl_instance_count() -> int:
    try:
        kwargs: dict[str, Any] = {"capture_output": True, "text": True, "timeout": 10}
        if subprocess.run is _REAL_SUBPROCESS_RUN:
            kwargs["creationflags"] = getattr(subprocess, "CREATE_NO_WINDOW", 0)
        out = subprocess.run(["tasklist", "/FO", "CSV", "/NH"], **kwargs).stdout
        targets = {'"fl64.exe"', '"fl64 (scaled).exe"'}
        return sum(
            1 for line in out.splitlines()
            if line.split(",", 1)[0].strip().casefold() in targets
        )
    except Exception:
        return 0


def fl_instance_count(*, fresh: bool = False) -> int:
    """Number of running FL Studio processes (0 when it can't be determined).

    Uses native Win32 Toolhelp32 on Windows (fallback to `tasklist` only if ctypes fails)
    with a 1.0-second TTL cache (`fresh=True` bypasses the cache). Honors monkeypatched
    `subprocess.run` directly for unit tests.
    """
    global _fl_count_cache
    platform = sys.platform
    if subprocess.run is not _REAL_SUBPROCESS_RUN:
        if platform == "win32":
            return _tasklist_fl_instance_count()
        try:
            out = subprocess.run(
                ["pgrep", "-x", "(FL Studio|OsxFL)"],
                capture_output=True,
                text=True,
                timeout=10,
            ).stdout
            return len(out.split())
        except Exception:
            return 0

    now = time.monotonic()
    if not fresh:
        with _FL_COUNT_LOCK:
            cached = _fl_count_cache
            if cached is not None and cached[0] == platform and (now - cached[1]) < _FL_COUNT_TTL_SEC:
                return cached[2]

    if platform == "win32":
        native = _win32_fl_instance_count()
        count = _tasklist_fl_instance_count() if native is None else native
    else:
        try:
            out = subprocess.run(
                ["pgrep", "-x", "(FL Studio|OsxFL)"],
                capture_output=True,
                text=True,
                timeout=10,
            ).stdout
            count = len(out.split())
        except Exception:
            count = 0

    with _FL_COUNT_LOCK:
        _fl_count_cache = (platform, time.monotonic(), count)
    return count


def fl_is_running() -> bool:
    return fl_instance_count() > 0


# `Type` of a MIDI input whose controller is a Python script. Read from what FL
# 26.1.7 saved after picking the script by hand. With any other Type, FL ignores
# ScriptFolder and the bridge never loads.
SCRIPT_CONTROLLER_TYPE = "-3"


class ControllerAssignmentError(OSError):
    """Some FL versions may already have the requested assignment."""

    def __init__(self, changed: list[str], failures: dict[str, str]) -> None:
        self.changed = changed
        self.failures = failures
        detail = ", ".join(f"{key} ({reason})" for key, reason in failures.items())
        super().__init__(f"Assigned {len(changed)} FL version(s). Could not assign {detail}")


def enable_fl_controller(port: str = DEFAULT_MIDI_PORT, folder: str = "fLMCP Bridge") -> list[str]:
    """Assign the bridge script to MIDI input `port` in every FL version's settings.

    FL keeps these values as REG_SZ strings (Windows registry or macOS `reg.xml`) and
    rewrites them when it exits, so this only sticks while FL is closed.
    """
    if sys.platform == "darwin":
        from .mac_reg import enable_fl_controller_mac
        return enable_fl_controller_mac(port=port, folder=folder)
    if sys.platform != "win32":
        return []
    import winreg

    changed = []
    failures = {}
    for root in _fl_registry_roots():
        key_path = root + "\\Devices\\MIDI input\\" + port
        try:
            with winreg.CreateKey(winreg.HKEY_CURRENT_USER, key_path) as key:
                winreg.SetValueEx(key, "Type", 0, winreg.REG_SZ, SCRIPT_CONTROLLER_TYPE)
                winreg.SetValueEx(key, "ScriptFolder", 0, winreg.REG_SZ, folder)
                winreg.SetValueEx(key, "Enabled", 0, winreg.REG_SZ, "1")
            changed.append(key_path)
        except OSError as exc:
            failures[key_path] = str(exc)
    if failures:
        raise ControllerAssignmentError(changed, failures)
    return changed


# ---------------------------------------------------------------------------
# MIDI ports
# ---------------------------------------------------------------------------

LOOPMIDI_URL = "https://www.tobias-erichsen.de/software/loopmidi.html"


def install_loopmidi() -> str:
    if sys.platform != "win32" or loopmidi_exe() is not None:
        return "loopMIDI installation not needed"
    winget = shutil.which("winget")
    if winget:
        try:
            result = subprocess.run([winget, "install", "--id", "TobiasErichsen.loopMIDI", "--exact"],
                                    timeout=180, check=False)
            if result.returncode == 0:
                return "loopMIDI installer completed"
        except (OSError, subprocess.TimeoutExpired):
            log.debug("winget loopMIDI installer failed", exc_info=True)
    return f"Could not install loopMIDI with winget. Download it from {LOOPMIDI_URL}"


def loopmidi_exe() -> Path | None:
    for base in (os.environ.get("ProgramFiles(x86)"), os.environ.get("ProgramFiles")):
        if base:
            exe = Path(base) / "Tobias Erichsen" / "loopMIDI" / "loopMIDI.exe"
            if exe.is_file():
                return exe
    return None


def ensure_loopmidi_port(port: str = DEFAULT_MIDI_PORT) -> str:
    """Make loopMIDI create `port` on its next start. Returns a status line."""
    if sys.platform != "win32":
        return "not needed on this OS"
    def port_exists():
        return any(port.casefold() == n.casefold() for n in midi_output_names())

    if port_exists():
        return f"MIDI port '{port}' exists"
    exe = loopmidi_exe()
    if exe is None:
        return ("loopMIDI not installed - get it from https://www.tobias-erichsen.de/"
                "software/loopmidi.html and create a port named 'fLMCP'")
    import winreg

    try:
        with winreg.CreateKey(winreg.HKEY_CURRENT_USER, r"Software\Tobias Erichsen\loopMIDI\Ports") as k:
            winreg.SetValueEx(k, port, 0, winreg.REG_DWORD, 1)
    except OSError as exc:
        return f"Could not register loopMIDI port {port!r}: {exc}"
    try:
        subprocess.Popen([str(exe)], stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL,
                         stderr=subprocess.DEVNULL, close_fds=True)
    except OSError as exc:
        return f"registered port {port!r}, but loopMIDI did not start: {exc}"
    for _ in range(20):
        if port_exists():
            return f"loopMIDI port '{port}' is available"
        time.sleep(0.1)
    return f"registered port '{port}'. Restart loopMIDI or create this port in its window."


# ---------------------------------------------------------------------------
# MCP client configuration
# ---------------------------------------------------------------------------

def server_command(mode: str = "auto") -> tuple[str, list[str]]:
    """How MCP clients should launch this server."""
    exe = Path(sys.executable)
    ephemeral = any(part in str(exe).lower() for part in ("archive-v0", "\\uv\\cache", "/uv/cache"))
    if mode == "uvx" or (mode == "auto" and ephemeral):
        return "uvx", ["flmcp-studio"]
    return str(exe), ["-m", "fl_studio_mcp"]


@dataclass
class Client:
    key: str
    label: str
    path: Path
    root: str  # top-level key holding servers


def known_clients() -> list[Client]:
    home = Path.home()
    appdata = Path(os.environ.get("APPDATA", home / "AppData" / "Roaming"))
    out = []
    if sys.platform == "win32":
        out.append(Client("claude-desktop", "Claude Desktop",
                          appdata / "Claude" / "claude_desktop_config.json", "mcpServers"))
        localappdata = os.environ.get("LOCALAPPDATA", "").strip()
        pkgs = Path(localappdata) / "Packages" if localappdata else None
        for pkg in sorted(pkgs.glob("Claude_*")) if pkgs and pkgs.is_dir() else []:
            out.append(Client("claude-desktop", "Claude Desktop (Store)",
                              pkg / "LocalCache" / "Roaming" / "Claude" / "claude_desktop_config.json",
                              "mcpServers"))
        vscode = appdata / "Code" / "User" / "mcp.json"
    elif sys.platform == "darwin":
        support = home / "Library" / "Application Support"
        out.append(Client("claude-desktop", "Claude Desktop",
                          support / "Claude" / "claude_desktop_config.json", "mcpServers"))
        vscode = support / "Code" / "User" / "mcp.json"
    else:
        vscode = home / ".config" / "Code" / "User" / "mcp.json"
    codex_home = (os.environ.get("CODEX_HOME") or "").strip()
    codex_dir = Path(codex_home).expanduser() if codex_home else home / ".codex"
    out.append(Client("codex", "Codex", codex_dir / "config.toml", "mcp_servers"))
    out.append(Client("cursor", "Cursor", home / ".cursor" / "mcp.json", "mcpServers"))
    out.append(Client("vscode", "VS Code", vscode, "servers"))
    return out


def _entry(command: str, args: list[str], client: str,
           env: dict[str, str] | None = None,
           existing: dict[str, Any] | None = None,
           extensions: Sequence[str] = ()) -> dict[str, Any]:
    """Build the ``flmcp`` client entry, keeping what the user already configured.

    Only the installer-owned fields (``command``, ``args``, ``type`` for VS Code and
    the explicit ``env`` keys) are overwritten. User ``env`` values such as
    ``FLMCP_USER_DATA_DIR`` or ``FLMCP_TOOLSETS``, and unrelated keys, survive.
    """
    entry: dict[str, Any] = dict(existing) if isinstance(existing, dict) else {}
    entry["command"] = command
    if client == "vscode":
        entry = {"type": "stdio", **{k: v for k, v in entry.items() if k != "type"}}
    merged: dict[str, Any] = {}
    old_env = entry.get("env")
    if isinstance(old_env, dict):
        merged.update(old_env)
    if env:
        merged.update(env)
    if extensions:
        merged[_TOOLSETS_ENV] = _toolsets_with(merged.get(_TOOLSETS_ENV), extensions)
    if merged:
        entry["env"] = merged
    else:
        entry.pop("env", None)
    entry["args"] = _args_for(args, merged.get(_TOOLSETS_ENV))
    return entry


def _toolset_names(toolsets: Any) -> list[str]:
    return [name.strip() for name in str(toolsets or "").split(",") if name.strip()]


def _toolsets_with(toolsets: Any, extensions: Sequence[str]) -> str:
    """A client's `FLMCP_TOOLSETS` with the extensions added to what it selects already."""
    names = _toolset_names(toolsets) or ["compact"]
    present = {name.lower() for name in names}
    for name in extensions:
        low = name.lower()
        if low not in present:
            names.append(name)
            present.add(low)
    return ",".join(names)


def _args_for(args: list[str], toolsets: Any) -> list[str]:
    """How uvx starts a server whose toolsets name an extension: with the packages of the audio extra."""
    selected = {name.lower() for name in _toolset_names(toolsets)}
    if args == ["flmcp-studio"] and set(EXTENSIONS).intersection(selected):
        return ["--from", "flmcp-studio[audio]", *args]
    return args


def _codex_existing_toolsets(path: Path) -> str | None:
    """Existing `FLMCP_TOOLSETS` under `[mcp_servers.flmcp.env]` in Codex's TOML, if present."""
    if not path.is_file():
        return None
    try:
        from .codex_config import _loads

        data = _loads()(path.read_text("utf-8-sig"))
        env = data.get("mcp_servers", {}).get(SERVER_NAME, {}).get("env")
        if isinstance(env, dict):
            val = env.get(_TOOLSETS_ENV)
            return val if isinstance(val, str) else None
    except (OSError, ValueError, TypeError, ImportError, AttributeError):
        return None
    return None


def _port_env(port: str | None) -> dict[str, str]:
    """The ``env`` a client needs so the server wakes FL on a non-default MIDI port."""
    name = (port or "").strip()
    if not name or name == DEFAULT_MIDI_PORT:
        return {}
    return {"FLMCP_MIDI_PORT": name}


def _atomic_write_text(path: Path, text: str) -> None:
    import tempfile

    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=".flmcp-cfg-", suffix=path.suffix or ".json", dir=str(path.parent))
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            fh.write(text)
        os.replace(tmp_name, path)
    except Exception:
        try:
            os.unlink(tmp_name)
        except OSError:
            log.debug("Could not unlink temporary config file %s", tmp_name, exc_info=True)
        raise


def write_client_config(client: Client, command: str, args: list[str],
                        env: dict[str, str] | None = None, extensions: Sequence[str] = ()) -> str:
    if client.key == "codex":
        from .codex_config import update

        existing_toolsets = _codex_existing_toolsets(client.path)
        effective = _toolsets_with(existing_toolsets, extensions) if extensions else existing_toolsets
        return update(client.path, command, _args_for(args, effective))
    data: dict[str, Any] = {}
    if client.path.exists():
        raw = client.path.read_text("utf-8-sig").strip()
        if raw:
            try:
                parsed = json.loads(raw)
            except json.JSONDecodeError:
                return f"{client.label}: {client.path} is not valid JSON - skipped"
            if not isinstance(parsed, dict):
                return f"{client.label}: {client.path} is not a JSON object - skipped"
            data = parsed
        backup = client.path.with_name(client.path.name + ".flmcp.bak")
        if not backup.is_symlink() and not backup.exists():
            shutil.copy2(client.path, backup)
    servers = data.get(client.root)
    if servers is None:
        servers = {}
        data[client.root] = servers
    elif not isinstance(servers, dict):
        return f"{client.label}: {client.path} '{client.root}' is not a JSON object - skipped"
    existing = servers.get(SERVER_NAME)
    if not isinstance(existing, dict):
        existing = None
    for legacy in LEGACY_SERVER_NAMES:
        old = servers.pop(legacy, None)
        if existing is None and isinstance(old, dict) and isinstance(old.get("env"), dict):
            existing = {"env": old["env"]}
    servers[SERVER_NAME] = _entry(command, args, client.key, env, existing, extensions)
    _atomic_write_text(client.path, json.dumps(data, indent=2) + "\n")
    return f"{client.label}: registered in {client.path}"


def remove_client_config(client: Client) -> str | None:
    if client.key == "codex":
        from .codex_config import update
        return update(client.path, None, [])
    try:
        data = json.loads(client.path.read_text("utf-8-sig"))
    except (OSError, json.JSONDecodeError):
        return None
    if not isinstance(data, dict):
        return None
    servers = data.get(client.root)
    if not isinstance(servers, dict):
        return None
    removed = [n for n in (SERVER_NAME, *LEGACY_SERVER_NAMES) if servers.pop(n, None) is not None]
    if not removed:
        return None
    _atomic_write_text(client.path, json.dumps(data, indent=2) + "\n")
    return f"{client.label}: removed {', '.join(removed)}"


def _claude_code_existing_env() -> dict[str, str]:
    """User-scope ``env`` of an already registered flmcp entry (``~/.claude.json``)."""
    try:
        data = json.loads((Path.home() / ".claude.json").read_text("utf-8-sig"))
        env = data["mcpServers"][SERVER_NAME]["env"]
    except (OSError, ValueError, KeyError, TypeError):
        return {}
    if not isinstance(env, dict):
        return {}
    return {str(k): str(v) for k, v in env.items() if isinstance(v, (str, int, float))}


def register_claude_code(command: str, args: list[str], env: dict[str, str] | None = None,
                         extensions: Sequence[str] = ()) -> str:
    claude = shutil.which("claude")
    if not claude:
        return "Claude Code: `claude` CLI not found - skipped"
    merged_env = {**_claude_code_existing_env(), **(env or {})}
    if extensions:
        merged_env[_TOOLSETS_ENV] = _toolsets_with(merged_env.get(_TOOLSETS_ENV), extensions)
    subprocess.run([claude, "mcp", "remove", "--scope", "user", SERVER_NAME],
                   capture_output=True, text=True)
    env_flags: list[str] = []
    for key, value in merged_env.items():
        env_flags += ["-e", f"{key}={value}"]
    res = subprocess.run([claude, "mcp", "add", "--scope", "user", *env_flags, SERVER_NAME, "--", command,
                          *_args_for(args, merged_env.get(_TOOLSETS_ENV))],
                         capture_output=True, text=True)
    if res.returncode == 0:
        return "Claude Code: registered (user scope)"
    return f"Claude Code: failed ({(res.stderr or res.stdout).strip()[:200]})"


_WIN_SAFE_ARG_RE = re.compile(r"^[A-Za-z0-9_./\\:+-]+$")
_PS_SINGLE_QUOTES = ("'", "\u2018", "\u2019", "\u201a", "\u201b")


def _ensure_safe_console_streams() -> None:
    """Configure stdout/stderr error handling so cp1252 consoles never raise UnicodeEncodeError."""
    for stream_name in ("stdout", "stderr"):
        stream = getattr(sys, stream_name, None)
        if hasattr(stream, "reconfigure"):
            try:
                stream.reconfigure(errors="backslashreplace")
            except (ValueError, OSError, AttributeError):
                log.debug("Could not reconfigure %s encoding error handler", stream_name, exc_info=True)


def _quote_shell_arg(arg: str, *, platform: str | None = None) -> str:
    """Shell-quote one argument for copy-paste in `flmcp config` snippets.

    Rejects CR/LF and other ASCII control characters. On Windows, uses PowerShell
    single-quote escaping (doubling single quotes) so `%VAR%`, `$(...)`, backticks,
    and double quotes stay 100% literal when pasted into PowerShell.
    """
    if any(ord(ch) < 0x20 or ord(ch) == 0x7F for ch in arg):
        raise ValueError(
            f"Shell argument must not contain ASCII control characters (CR/LF/NUL): {arg!r}"
        )
    plat = sys.platform if platform is None else platform
    if plat == "win32":
        if arg and _WIN_SAFE_ARG_RE.fullmatch(arg):
            return arg
        escaped = arg
        for q in _PS_SINGLE_QUOTES:
            if q in escaped:
                escaped = escaped.replace(q, q + q)
        return f"'{escaped}'"
    return shlex.quote(arg)


def config_snippets(command: str, args: list[str]) -> str:
    generic = json.dumps({"mcpServers": {SERVER_NAME: {"command": command, "args": args}}},
                         indent=2, ensure_ascii=False)
    codex = (
        f"[mcp_servers.{SERVER_NAME}]\n"
        f"command = {json.dumps(command, ensure_ascii=False)}\n"
        f"args = {json.dumps(args, ensure_ascii=False)}"
    )
    quoted_parts = [_quote_shell_arg(part) for part in (command, *args)]
    claude = " ".join(["claude mcp add --scope user", SERVER_NAME, "--", *quoted_parts])
    claude_heading = "# Claude Code (PowerShell)" if sys.platform == "win32" else "# Claude Code"
    return (f"# Claude Desktop / Cursor / Windsurf / most clients\n{generic}\n\n"
            f"{claude_heading}\n{claude}\n\n# Codex (~/.codex/config.toml)\n{codex}\n")


# ---------------------------------------------------------------------------
# Commands
# ---------------------------------------------------------------------------

def _ok(msg: str) -> None:
    print(f"  [ok]   {msg}")


def _warn(msg: str) -> None:
    print(f"  [!!]   {msg}")


def _info(msg: str) -> None:
    print(f"  [..]   {msg}")


def install_fl_files() -> list[str]:
    src = bundled_bridge_dir()
    bdir = paths.bridge_dir()
    prdir = paths.piano_roll_dir()
    bdir.mkdir(parents=True, exist_ok=True)
    prdir.mkdir(parents=True, exist_ok=True)
    for source, dest in ((src / BRIDGE_SCRIPT, bdir / BRIDGE_SCRIPT),
                         (src / "piano_roll" / PIANO_ROLL_SCRIPT, prdir / PIANO_ROLL_SCRIPT)):
        if _sha(source) != _sha(dest):
            shutil.copy2(source, dest)
    return [str(bdir / BRIDGE_SCRIPT), str(prdir / PIANO_ROLL_SCRIPT)]


def cmd_install(a: argparse.Namespace) -> int:
    _ensure_safe_console_streams()
    print(f"fLMCP {__version__} - installing\n")
    extensions = list(dict.fromkeys(getattr(a, "with_extension", None) or ()))
    settings = paths.settings_dir()
    if not paths._clean_env_path("FLMCP_BRIDGE_DIR") and not settings.is_dir():
        _warn(f"FL Studio user data folder not found: {settings}")
        _info("Start FL Studio once (it creates the folder), or set FLMCP_BRIDGE_DIR.")
        return 1
    print("FL Studio scripts")
    for p in install_fl_files():
        _ok(p)

    mac_target_port = DEFAULT_MIDI_PORT
    assignment_failed = False
    if sys.platform == "win32" and not a.no_midi:
        print("\nMIDI")
        if a.install_loopmidi:
            _info(install_loopmidi())
        _info(ensure_loopmidi_port(a.port))
        if fl_is_running():
            _warn("FL Studio is running - close it and re-run `flmcp install` to enable the "
                  "controller automatically, or enable it by hand (see below).")
        else:
            try:
                keys = enable_fl_controller(a.port)
            except ControllerAssignmentError as exc:
                _warn(str(exc))
                assignment_failed = True
            else:
                if keys:
                    _ok(f"assigned 'fLMCP Bridge' to MIDI input '{a.port}' ({len(keys)} FL version(s))")
                else:
                    _info("FL has not seen any MIDI settings yet - enable the controller by hand.")
    elif sys.platform == "darwin" and not a.no_midi:
        print("\nMIDI")
        if a.port.strip().lower() == "virtual":
            mac_target_port = virtual_wake_port_name()
        elif a.port == DEFAULT_MIDI_PORT:
            mac_target_port = wake_port_name(midi_output_names()) or virtual_wake_port_name()
        else:
            mac_target_port = a.port.strip() or virtual_wake_port_name()
        if fl_is_running():
            _warn("FL Studio is running - close it and re-run `flmcp install` to assign "
                  "'fLMCP Bridge' automatically in reg.xml, or enable it in MIDI Settings.")
        else:
            keys = enable_fl_controller(mac_target_port)
            if keys:
                _ok(f"assigned 'fLMCP Bridge' to MIDI input '{mac_target_port}' in macOS reg.xml ({len(keys)} FL version(s))")
            else:
                _info("FL Studio macOS reg.xml not found yet - launch FL once, close it, and re-run `flmcp install`.")

    if not a.no_clients:
        print("\nMCP clients")
        command, args = server_command(a.command)
        client_env = _port_env(a.port)
        targets = set(a.client or ["claude-desktop", "claude-code", "cursor", "vscode", "codex"])
        for client in known_clients():
            if client.key in targets and (client.path.parent.exists() or a.client):
                try:
                    message = write_client_config(client, command, args, client_env, extensions)
                except (UnicodeDecodeError, json.JSONDecodeError, OSError) as exc:
                    _warn(f"{client.label}: skipped {client.path} ({type(exc).__name__}: {exc}); "
                          "left untouched")
                    continue
                if "registered" in message:
                    _ok(message)
                else:
                    _warn(message)
        if "claude-code" in targets:
            _info(register_claude_code(command, args, client_env, extensions))
        if client_env:
            _info(f"Custom MIDI port: clients got FLMCP_MIDI_PORT={client_env['FLMCP_MIDI_PORT']!r}. "
                  "Codex's config.toml is not given env; add it under [mcp_servers.flmcp.env] if you use it.")
        if extensions:
            _info(f"Turned on: {', '.join(extensions)}. Codex's config.toml is not given env; for Codex add "
                  f'{_TOOLSETS_ENV} = "{_toolsets_with(None, extensions)}" under [mcp_servers.flmcp.env].')
    else:
        client_env = _port_env(a.port)
        if extensions:
            client_env[_TOOLSETS_ENV] = _toolsets_with(None, extensions)
        if client_env:
            print("\nMCP clients skipped (--no-clients). Add this to your client's flmcp entry:")
            for key, value in client_env.items():
                print(f"  env: {key}={value}")
    if extensions and server_command(a.command)[0] != "uvx":
        from .dnb.shelf import missing_packages

        if missing := missing_packages(mic=True):
            _warn(missing)

    if getattr(a, "index_patches", False):
        print("\nPatch Mine")
        from . import setup_service

        pm_action = setup_service._bootstrap_factory_patches()
        raw_skipped = pm_action.get("skipped")
        action_skipped = (isinstance(raw_skipped, str) and bool(raw_skipped.strip())) or raw_skipped is True
        if pm_action.get("done"):
            count = _bootstrap_preset_count(pm_action)
            detail = f" ({count} preset(s))" if count is not None else ""
            _ok(f"indexed FL Studio factory presets into Patch Mine{detail}")
        elif action_skipped:
            reason = pm_action.get("reason") or pm_action.get("hint") or raw_skipped
            _info(f"factory Patch Mine bootstrap skipped: {reason}")
        else:
            err = pm_action.get("error") or pm_action.get("hint") or "unknown error"
            _warn(f"factory Patch Mine bootstrap failed: {err}")

    print("\nNext steps")
    display_port = mac_target_port if sys.platform == "darwin" else a.port
    print("  1. Start (or restart) FL Studio. If `flmcp doctor` says the bridge is offline, close FL")
    print("     and re-run this install, or set it by hand: Options > MIDI Settings > Input: select")
    print(f"     '{display_port}' (or any MIDI input), Controller type = 'fLMCP Bridge', Enable.")
    if sys.platform == "darwin":
        print(f"  2. Start your AI app/server and enable the '{mac_target_port}' MIDI input in FL.")
        print("     For a persistent MIDI port, you can optionally use an IAC Driver bus.")
        print("     Run Tools > Scripts > ComposeWithLLM once in the piano roll for Cmd+Opt+Y.")
        print("  3. Restart your AI app and ask it: \"ping FL Studio\".  Diagnose with `flmcp doctor`.")
    else:
        print("  2. Restart your AI app and ask it: \"ping FL Studio\".  Diagnose with `flmcp doctor`.")
    return int(assignment_failed)


# Optional `[audio]` extra modules doctor looks for. Only located, never imported.
AUDIO_EXTRA_MODULES = ("numpy", "scipy", "soundfile", "sounddevice", "librosa")
AUDIO_EXTRA_HINT = 'pip install "flmcp-studio[audio]"'
_TRUTHY = {"1", "true", "yes", "on"}
_FALSY = {"0", "false", "no", "off"}


def _bootstrap_preset_count(pm_action: dict[str, Any]) -> int | None:
    """Extract total indexed preset count from `_bootstrap_factory_patches()` output."""
    patches = pm_action.get("patches")
    if isinstance(patches, dict):
        vals = [v for v in patches.values() if isinstance(v, int) and not isinstance(v, bool)]
        if vals:
            return sum(vals)
    if isinstance(patches, int) and not isinstance(patches, bool):
        return patches
    indexed = pm_action.get("indexed")
    unchanged = pm_action.get("unchanged")
    if isinstance(indexed, int) and not isinstance(indexed, bool):
        extra = unchanged if (isinstance(unchanged, int) and not isinstance(unchanged, bool)) else 0
        return indexed + extra
    for key in ("indexed_patches", "total_patches", "added"):
        val = pm_action.get(key)
        if isinstance(val, int) and not isinstance(val, bool):
            return val
    return None


def audio_extra_status(modules: tuple[str, ...] | None = None) -> dict[str, bool]:
    """Which `[audio]` extra modules are installed, using `find_spec` (no imports)."""
    import importlib.util

    status: dict[str, bool] = {}
    for name in modules or AUDIO_EXTRA_MODULES:
        try:
            status[name] = importlib.util.find_spec(name) is not None
        except (ImportError, ValueError):
            status[name] = False
    return status


def patch_mine_status() -> dict[str, Any]:
    """Read-only Patch Mine index status: path, whether it exists, and its patch count.

    Like `patch_mine`, an empty file or one without a `patches` table counts as not built yet.
    """
    import sqlite3

    from .patch_mine import default_db_path

    db = default_db_path()
    info: dict[str, Any] = {"path": str(db), "exists": db.is_file(), "patches": None}
    if not info["exists"]:
        return info
    try:
        if db.stat().st_size == 0:
            info["exists"] = False
            return info
        conn = sqlite3.connect(db.resolve().as_uri() + "?mode=ro", uri=True, timeout=2)
        try:
            has_table = conn.execute(
                "SELECT 1 FROM sqlite_master WHERE type='table' AND name='patches'"
            ).fetchone()
            if not has_table:
                info["exists"] = False
                return info
            info["patches"] = int(conn.execute("SELECT COUNT(*) FROM patches").fetchone()[0])
        finally:
            conn.close()
    except (OSError, sqlite3.Error) as exc:
        info["error"] = str(exc)
    return info


def journal_status() -> dict[str, Any]:
    """Whether `flmcp` (`server.main`) will persist its Action Journal.

    `server.main()` enables durable state (`FLMCP_PERSIST_STATE=1`) by default when
    unset, so the Action Journal persists under `state_dir()/action_journal.json`
    unless `FLMCP_PERSIST_STATE` or `FLMCP_JOURNAL_PERSIST` is explicitly disabled
    (`0`/`false`/`no`/`off`).
    """
    from . import action_journal, state_store

    raw_persist = (os.environ.get("FLMCP_JOURNAL_PERSIST") or "").strip().lower()
    explicit = (os.environ.get("FLMCP_JOURNAL_PATH") or "").strip()
    jp_disabled = raw_persist in _FALSY
    jp_enabled = raw_persist in _TRUTHY
    state_persist = state_store.is_persistence_enabled()

    if jp_disabled and not explicit:
        return {"persistent": False, "path": None}
    if explicit:
        return {"persistent": True, "path": str(Path(os.path.expandvars(explicit)).expanduser())}
    if state_persist:
        return {"persistent": True, "path": str(action_journal.default_state_journal_path())}
    if jp_enabled:
        return {"persistent": True, "path": str(action_journal.default_journal_path())}
    return {"persistent": False, "path": None}


def _windows_fl_version(exe: Path) -> tuple[int, int, int] | None:
    """Read VS_FIXEDFILEINFO without executing or loading the FL binary."""
    import ctypes as ct
    from ctypes import wintypes as wt

    api = ct.WinDLL("version.dll")
    api.GetFileVersionInfoSizeW.argtypes = [wt.LPCWSTR, ct.POINTER(wt.DWORD)]
    api.GetFileVersionInfoSizeW.restype = wt.DWORD
    api.GetFileVersionInfoW.argtypes = [wt.LPCWSTR, wt.DWORD, wt.DWORD, wt.LPVOID]
    api.GetFileVersionInfoW.restype = wt.BOOL
    words = ct.POINTER(wt.DWORD)()
    api.VerQueryValueW.argtypes = [wt.LPCVOID, wt.LPCWSTR, ct.POINTER(type(words)), ct.POINTER(wt.UINT)]
    api.VerQueryValueW.restype = wt.BOOL
    size = api.GetFileVersionInfoSizeW(str(exe), None)
    if not size:
        return None
    data = ct.create_string_buffer(size)
    length = wt.UINT()
    if not api.GetFileVersionInfoW(str(exe), 0, size, data):
        return None
    if not api.VerQueryValueW(data, "\\", ct.byref(words), ct.byref(length)):
        return None
    if not words or length.value < 24 or words[0] != 0xFEEF04BD:
        return None
    # Signature, structure version, then FileVersion and ProductVersion as DWORD pairs.
    ms, ls = (words[2], words[3]) if words[2] else (words[4], words[5])
    return ms >> 16, ms & 0xffff, ls >> 16


def installed_fl_version() -> tuple[int, int, int] | None:
    """Best-effort local metadata check for the same installation used by rendering."""
    from .fl_render import executable

    try:
        exe = executable()
        if exe is None:
            return None
        if sys.platform == "win32":
            version = _windows_fl_version(exe)
            if version is None:
                return None
            major, minor, patch = version
        elif sys.platform == "darwin":
            import plistlib

            with (exe.parent.parent / "Info.plist").open("rb") as stream:
                raw = plistlib.load(stream).get("CFBundleShortVersionString", "")
            match = re.fullmatch(r"(\d+)\.(\d+)(?:\.(\d+))?(?:\.\d+)?", raw.strip())
            if not match:
                return None
            major, minor, patch = map(int, match.groups("0"))
        else:
            return None
        if 2000 <= major < 2100:
            major -= 2000
        return major, minor, patch
    except Exception:  # Missing, unreadable or malformed metadata must never break doctor.
        return None


def _doctor_v1_features() -> None:
    """Informational feature and optional-extra checks. Read-only; never counted as problems."""
    print("\nFeatures & optional extras")
    version = installed_fl_version()
    if version and version > (0, 0, 0):
        detected = ".".join(map(str, version))
        if version >= (26, 2, 0):
            _ok(f"FL Studio 26.2+ detected ({detected}): includes Image-Line security fix "
                "(ans=1020) and 25 FX slots")
        else:
            _info(f"FL Studio {detected} detected. Update to FL Studio 2026.2+ per Image-Line "
                  "security advisory (ans=1020).")
    if sys.platform == "win32":
        try:
            from . import win_process_loopback as wpl

            build = wpl.windows_build_number()
            if wpl.process_loopback_available():
                _ok(f"FL-only WASAPI process loopback available (Windows build {build}): "
                    "live capture isolates FL Studio's audio (backend='wasapi_process')")
            else:
                _info(f"WASAPI process loopback unavailable (Windows build {build}; needs Windows 10 "
                      f"2004+, build {wpl.MIN_PROCESS_LOOPBACK_BUILD}): live capture falls back to "
                      "endpoint loopback, which also records other desktop audio")
        except Exception as exc:  # noqa: BLE001
            _info(f"process loopback check skipped: {exc}")

    status = audio_extra_status()
    missing = [name for name, found in status.items() if not found]
    if not missing:
        _ok("[audio] extra installed (" + ", ".join(status) + "): analysis, stems, EQ2 fitting and capture")
    else:
        _info(f"[audio] extra missing: {', '.join(missing)}. Audio analysis, stem separation, EQ2 "
              f"mastering and live capture need it -> {AUDIO_EXTRA_HINT}")

    try:
        pm = patch_mine_status()
    except Exception as exc:  # noqa: BLE001
        _info(f"Patch Mine check skipped: {exc}")
    else:
        if not pm["exists"]:
            _info(f"Patch Mine index not built yet ({pm['path']}). Build it once with "
                  "plugin_patch_mine_index (fl_plugins(action='patch_mine_index')) to search and graft presets offline")
        elif pm.get("error"):
            _info(f"Patch Mine index at {pm['path']} could not be read: {pm['error']}")
        else:
            _ok(f"Patch Mine index: {pm['patches']} patch(es) at {pm['path']}")

    try:
        js = journal_status()
    except Exception as exc:  # noqa: BLE001
        _info(f"Action Journal check skipped: {exc}")
    else:
        if js["persistent"]:
            _ok(f"Action Journal persists across restarts: {js['path']}")
        else:
            _info("Action Journal is in memory (persistence disabled via FLMCP_PERSIST_STATE / "
                  "FLMCP_JOURNAL_PERSIST). Unset them or set FLMCP_JOURNAL_PATH to keep rollback "
                  "history across server restarts")


_SELF_TEST_TAGS = {
    "pass": "[ok]  ",
    "warn": "[warn]",
    "fail": "[FAIL]",
    "skipped": "[skip]",
}


def _run_doctor_self_test(*, test_audio_loopback: bool = False) -> int:
    from . import setup_service

    report = (
        setup_service.setup_self_test(test_audio_loopback=True)
        if test_audio_loopback
        else setup_service.setup_self_test()
    )
    print("Live self-test")
    any_failed = False
    for step in report.get("steps") or []:
        status = str(step.get("status") or "")
        if status == "fail":
            any_failed = True
        tag = _SELF_TEST_TAGS.get(status, "[..]  ")
        print(f"  {tag} {step.get('name', '?')}: {step.get('summary', '')}")
        if step.get("hint") and status in ("fail", "warn"):
            print(f"         -> {step['hint']}")
    print(f"\n{report.get('summary', '')}")
    next_steps = report.get("next_steps") or []
    if next_steps and (any_failed or not report.get("ok")):
        print("\nNext steps")
        for idx, item in enumerate(next_steps, 1):
            print(f"  {idx}. {item}")
    return 1 if (any_failed or not report.get("ok")) else 0


def cmd_doctor(a: argparse.Namespace) -> int:
    _ensure_safe_console_streams()
    problems = 0
    virtual_source = False
    running = None
    print(f"fLMCP {__version__} doctor  (Python {sys.version.split()[0]}, {sys.platform})\n")

    if a.fix:
        for file in install_fl_files():
            _ok(f"checked {file}")
        if sys.platform == "win32":
            if a.install_loopmidi:
                _info(install_loopmidi())
            port = (os.environ.get("FLMCP_MIDI_PORT") or "").strip() or DEFAULT_MIDI_PORT
            _info(ensure_loopmidi_port(port))
            if not fl_is_running():
                try:
                    enable_fl_controller(port)
                except ControllerAssignmentError as exc:
                    _warn(str(exc))
                    problems += 1
            else:
                _info("Reload updated scripts or restart FL Studio to apply file changes.")
        elif sys.platform == "darwin":
            env_port = (os.environ.get("FLMCP_MIDI_PORT") or "").strip()
            if env_port.lower() == "virtual":
                port = virtual_wake_port_name()
            else:
                port = env_port or wake_port_name(midi_output_names()) or virtual_wake_port_name()
            if not fl_is_running():
                if enable_fl_controller(port):
                    _ok(f"updated macOS reg.xml controller assignment for '{port}'")
            else:
                _info("Close FL Studio and re-run `flmcp doctor --fix` to update macOS reg.xml, or reload scripts in FL.")
    if getattr(a, "self_test", False) or getattr(a, "audio", False):
        if a.fix:
            print()
        return _run_doctor_self_test(test_audio_loopback=bool(getattr(a, "audio", False)))
    print("Files")
    bdir = paths.bridge_dir()
    installed = bdir / BRIDGE_SCRIPT
    try:
        bundled = bundled_bridge_dir() / BRIDGE_SCRIPT
    except FileNotFoundError:
        bundled = None
    if not installed.is_file():
        problems += 1
        _warn(f"bridge script missing: {installed}  -> run `flmcp install`")
    elif bundled and _sha(installed) != _sha(bundled):
        problems += 1
        _warn(f"bridge script is outdated ({script_version(installed)} vs "
              f"{script_version(bundled)}) -> run `flmcp install`, then restart FL")
    else:
        _ok(f"bridge script {script_version(installed)} at {bdir}")
    pr = paths.piano_roll_dir() / PIANO_ROLL_SCRIPT
    if not pr.is_file() or (bundled and _sha(pr) != _sha(bundled.parent / "piano_roll" / PIANO_ROLL_SCRIPT)):
        problems += 1
        _warn(f"piano-roll script missing or outdated: {pr} -> run flmcp doctor --fix")
    else:
        _ok(f"piano-roll script found: {pr}")

    if sys.platform in ("win32", "darwin"):
        print("\nMIDI / FL settings")
        outs = midi_output_names()
        _info("MIDI outputs: " + (", ".join(outs) or "(none)"))
        wake = wake_port_name(outs)
        if wake:
            _ok(f"wake port available: {wake}")
        elif sys.platform == "darwin" and virtual_wake_available():
            virtual_source = True
            name = virtual_wake_port_name()
            _ok(f"zero-config virtual CoreMIDI source '{name}' is available")
            _info(f"With the server running, select '{name}' in FL MIDI Input "
                  "Settings and enable fLMCP Bridge. An IAC Driver bus is optional for a persistent port.")
        elif sys.platform == "darwin":
            problems += 1
            _warn("CoreMIDI virtual source support could not be loaded. Check macOS MIDI Studio "
                  "in Audio MIDI Setup.")
        else:
            problems += 1
            _warn("no loopMIDI/fLMCP MIDI port - the server cannot wake the bridge. FL 2026 "
                  "does not poll scripts on idle, so calls will time out. Create a loopMIDI "
                  "port named 'fLMCP'.")
            from .setup_service import is_loopmidi_running

            lm_running = is_loopmidi_running()
            if lm_running is False:
                if loopmidi_exe() is not None:
                    _warn("loopMIDI.exe is not running - start loopMIDI (or run `flmcp doctor --fix`) "
                          "so the 'fLMCP' port comes online.")
                else:
                    _info(f"loopMIDI.exe is not running (not installed) - download from {LOOPMIDI_URL} "
                          "or run `flmcp install --install-loopmidi`.")
            elif lm_running is True:
                _info("loopMIDI.exe is running, but no 'fLMCP' port is configured - open loopMIDI "
                      "or run `flmcp doctor --fix` to create it.")
    if sys.platform in ("win32", "darwin"):
        def _row_val(row: dict[str, Any], key: str, default: str = "") -> str:
            want = key.casefold()
            for k, v in row.items():
                if k.casefold() == want:
                    return str(v)
            return default

        rows = [r for r in fl_midi_inputs() if _row_val(r, "ScriptFolder") == "fLMCP Bridge"]
        if rows:
            for r in rows:
                ctype = _row_val(r, "Type", SCRIPT_CONTROLLER_TYPE)
                if ctype != SCRIPT_CONTROLLER_TYPE:
                    _warn(f"{r['fl']}: input '{r['port']}' names the bridge but its controller type "
                          f"is not a script (Type={ctype}), so FL won't load it. Close FL "
                          "and run `flmcp install`, or pick 'fLMCP Bridge' as Controller type.")
                    continue
                state = "enabled" if _row_val(r, "Enabled") == "1" else "assigned but DISABLED"
                (_ok if "enabled" == state else _warn)(f"{r['fl']}: input '{r['port']}' {state}")
        else:
            _warn("no MIDI input has controller type 'fLMCP Bridge' yet (close FL and run `flmcp install` or assign in MIDI Settings)")
    if sys.platform == "darwin":
        from .fl_windows import macos_accessibility_trusted
        from .mac_audio_tap import coreaudio_tap_available
        if macos_accessibility_trusted():
            _ok("macOS Accessibility permission granted (hands-free Piano Roll & modal dialog support)")
        else:
            _info("macOS Accessibility permission not granted yet - enable in System Settings > Privacy & Security > Accessibility")
        if coreaudio_tap_available():
            _ok("macOS 14.2+ CoreAudio Process Tap available (zero-driver live audio capture)")
        else:
            _info("CoreAudio Process Tap unavailable (requires macOS 14.2+ and clang); BlackHole via backend='input' can be used instead")
    if sys.platform in ("win32", "darwin"):
        instances = fl_instance_count()
        running = instances > 0
        (_ok if running else _info)(f"FL Studio {'is' if running else 'is not'} running")
        if instances > 1:
            problems += 1
            _warn(f"{instances} FL Studio instances are running. They share the bridge folder, "
                  "so they race for commands and one call can run in both. Close all but one.")

    print("\nBridge")
    hb_path = bdir / "mcp_heartbeat.json"
    hb = _read_heartbeat(hb_path) or None
    raw_ts = hb.get("ts") if hb else None
    ts_val: float | None = None
    if isinstance(raw_ts, (int, float)) and not isinstance(raw_ts, bool):
        cand = float(raw_ts)
        if math.isfinite(cand):
            ts_val = cand
    age = time.time() - ts_val if ts_val is not None else None
    bridge_online = False
    if hb is None:
        problems += 1
        _warn("no heartbeat - the controller script has never run. Enable it in MIDI Settings.")
        try:
            legacy_hb = (
                Path.home() / "Documents" / "Image-Line" / "FL Studio"
                / "Settings" / "Hardware" / "fLMCP Bridge" / "mcp_heartbeat.json"
            )
            if os.path.normcase(str(legacy_hb.resolve(strict=False))) != os.path.normcase(str(hb_path.resolve(strict=False))):
                if _read_heartbeat(legacy_hb):
                    _warn(
                        f"found a bridge heartbeat in {legacy_hb.parent} instead of {bdir} - "
                        "an older bridge script is running; run `flmcp install` and restart FL Studio."
                    )
        except OSError:
            pass
    elif not ts_val:
        problems += 1
        _warn("bridge stopped cleanly (FL closed or script disabled)")
    elif virtual_source:
        _info("Run fl_ping in your AI app to verify MIDI delivery from the server's virtual source.")
        wakes = hb.get("midi_wakes")
        if (running and hb.get("protocol") == PROTOCOL and type(wakes) is int and wakes > 0
                and -HEARTBEAT_MAX_AGE <= age <= HEARTBEAT_MAX_AGE):
            bridge_online = True
            _ok("The running bridge reported MIDI wakes in a fresh heartbeat.")
        else:
            problems += 1
            _warn("Virtual CoreMIDI delivery is unverified. Open FL Studio and run fl_ping from your AI app.")
            if age > HEARTBEAT_MAX_AGE:
                _info(f"The last bridge heartbeat is {age:.0f}s old. A wake-only bridge refreshes it on MIDI input.")
        if hb.get("bridge_version") and hb["bridge_version"] != __version__:
            problems += 1
            _warn(f"FL last reported bridge {hb['bridge_version']}. Run flmcp install and reload the script.")
    else:
        # FL 2026 may never call OnIdle for this script, so the heartbeat only
        # refreshes when a MIDI wake arrives. A stale heartbeat is therefore not
        # a failure by itself: ping (which wakes the bridge) decides.
        from .bridge_client import BridgeClient

        try:
            with closing(BridgeClient(timeout=5)) as client:
                t0 = time.perf_counter()
                info = client.ping()
                rtt = (time.perf_counter() - t0) * 1000
        except Exception as e:  # noqa: BLE001
            problems += 1
            _warn(f"ping failed: {e}")
            if age is not None and age > 5:
                _info(f"heartbeat is {age:.0f}s old - FL closed, frozen, showing a dialog, "
                      "or script disabled")
        else:
            bridge_online = True
            info = info if isinstance(info, dict) else {}
            version = info.get("bridge_version") or hb.get("bridge_version")
            _ok(f"bridge {version} answered in {rtt:.0f} ms: FL {hb.get('fl_version')}, "
                f"API {hb.get('api_version')}")
            fresh = _read_heartbeat(hb_path) or hb
            if not fresh.get("idle_calls"):
                _info("FL does not call OnIdle for this script; it runs on MIDI wakes only "
                      "(normal on FL 2026, needs a working MIDI port)")
            if version != __version__:
                problems += 1
                _warn(f"FL is running bridge {version} but the server is {__version__} - "
                      "run `flmcp install`, then restart FL or reload the script")

    if not bridge_online and sys.platform in ("win32", "darwin") and running:
        from . import fl_windows

        if fl_windows.fl_welcome_wizard_open(bridge_offline=True):
            _warn(
                "FL Studio's 'Welcome to FL Studio' startup modal is open — "
                "press Esc or open a project so MIDI controller scripts initialize."
            )

    _doctor_v1_features()

    print()
    if problems:
        print(f"{problems} problem(s) found.")
        return 1
    print("All good.")
    return 0


def _read_heartbeat(path: Path) -> dict[str, Any]:
    try:
        data = json.loads(path.read_text("utf-8"))
    except (OSError, ValueError):
        return {}
    return data if isinstance(data, dict) else {}


def cmd_config(a: argparse.Namespace) -> int:
    _ensure_safe_console_streams()
    command, args = server_command(a.command)
    print(config_snippets(command, args))
    return 0


def cmd_uninstall(a: argparse.Namespace) -> int:
    _ensure_safe_console_streams()
    for p in (paths.bridge_dir() / BRIDGE_SCRIPT, paths.piano_roll_dir() / PIANO_ROLL_SCRIPT):
        if p.exists():
            p.unlink()
            _ok(f"removed {p}")
    if not a.keep_clients:
        for client in known_clients():
            try:
                msg = remove_client_config(client)
            except (UnicodeDecodeError, json.JSONDecodeError, OSError) as exc:
                _warn(f"{client.label}: skipped {client.path} ({type(exc).__name__}: {exc}); "
                      "left untouched")
                continue
            if msg:
                _ok(msg)
        claude = shutil.which("claude")
        if claude:
            subprocess.run([claude, "mcp", "remove", "--scope", "user", SERVER_NAME],
                           capture_output=True)
    return 0


def cmd_serve(a: argparse.Namespace) -> int:
    from . import http_auth
    from .server import (
        DEFAULT_HTTP_HOST,
        DEFAULT_HTTP_PORT,
        LOOPBACK_HOSTS,
        _validate_http_binding,
        main as serve,
    )

    if not getattr(a, "http", False):
        serve()
        return 0
    host = a.http_host if a.http_host is not None else DEFAULT_HTTP_HOST
    port = a.http_port if a.http_port is not None else DEFAULT_HTTP_PORT
    allow_remote = bool(getattr(a, "allow_remote", False))
    token = getattr(a, "http_token", None)
    allow_insecure_no_auth = bool(getattr(a, "allow_insecure_no_auth", False))

    try:
        clean_host, clean_port = _validate_http_binding(host, port, allow_remote=allow_remote)
        http_auth._normalize_host(clean_host)
        is_loopback = clean_host.casefold() in LOOPBACK_HOSTS
        env_raw = os.environ.get(http_auth.HTTP_TOKEN_ENV)
        if token is not None:
            if not isinstance(token, str) or not token.strip():
                raise ValueError("Explicit HTTP bearer token must be a non-empty string")
            http_auth._validate_token_string(token, min_length=http_auth.DEFAULT_MIN_TOKEN_LENGTH)
            auth_notice_mode = "token_arg"
        elif env_raw is not None:
            if not env_raw.strip():
                raise ValueError(
                    f"{http_auth.HTTP_TOKEN_ENV} is set to an empty or whitespace value; "
                    f"provide a valid token (minimum {http_auth.DEFAULT_MIN_TOKEN_LENGTH} chars) "
                    f"or unset {http_auth.HTTP_TOKEN_ENV}"
                )
            http_auth._validate_token_string(env_raw.strip(), min_length=http_auth.DEFAULT_MIN_TOKEN_LENGTH)
            auth_notice_mode = "token_env"
        elif allow_remote or not is_loopback:
            auth_notice_mode = "insecure_disabled" if allow_insecure_no_auth else "ephemeral"
        else:
            auth_notice_mode = "loopback_no_auth"
    except ValueError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2

    if auth_notice_mode == "token_arg":
        print(
            f"fLMCP Streamable HTTP ({host}:{clean_port}): bearer authentication enabled (--token).",
            file=sys.stderr,
        )
    elif auth_notice_mode == "token_env":
        print(
            f"fLMCP Streamable HTTP ({host}:{clean_port}): bearer authentication enabled "
            f"({http_auth.HTTP_TOKEN_ENV}).",
            file=sys.stderr,
        )
    elif auth_notice_mode == "insecure_disabled":
        print(
            f"fLMCP Streamable HTTP ({host}:{clean_port}): WARNING authentication disabled "
            "(--allow-insecure-no-auth).",
            file=sys.stderr,
        )
    elif auth_notice_mode == "ephemeral":
        print(
            f"fLMCP Streamable HTTP ({host}:{clean_port}): remote mode fail-closed — "
            f"auto-generating ephemeral bearer token (pass --token or set "
            f"{http_auth.HTTP_TOKEN_ENV} for a persistent token).",
            file=sys.stderr,
        )
    else:
        print(
            f"fLMCP Streamable HTTP ({host}:{clean_port}): loopback-only with DNS-rebinding "
            f"protection (pass --token or set {http_auth.HTTP_TOKEN_ENV} to require bearer auth).",
            file=sys.stderr,
        )

    serve_kwargs: dict[str, Any] = {
        "transport": "streamable-http",
        "host": host,
        "port": port,
        "allow_remote": allow_remote,
    }
    if token is not None:
        serve_kwargs["token"] = token
    if allow_insecure_no_auth:
        serve_kwargs["allow_insecure_no_auth"] = True
    try:
        serve(**serve_kwargs)
    except ValueError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    return 0


def cmd_console(a: argparse.Namespace) -> int:
    from . import console_server

    try:
        console_server.serve_console(
            port=a.port,
            project_path=a.project,
            open_browser=not a.no_browser,
        )
    except ValueError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    return 0


def cmd_jam(a: argparse.Namespace) -> int:
    from .dnb import shelf

    if not 0 <= a.port <= 65535:
        print(f"error: port must be 0..65535, got {a.port}", file=sys.stderr)
        return 2
    folder = (Path(a.folder).expanduser() if a.folder else shelf.default_folder()).resolve()
    if a.wait is None:
        if missing := shelf.missing_packages():
            print(f"error: {missing}", file=sys.stderr)
            return 2
        from .dnb import jam_server

        jam_server.serve(folder, port=a.port, track=a.track, browser=not a.no_browser)
        return 0

    if not math.isfinite(a.wait) or a.wait < 0:
        print(f"error: --wait must be a non-negative finite number of seconds, got {a.wait!r}", file=sys.stderr)
        return 2

    from .dnb.jam import Jam

    try:
        rows = shelf.tracks(folder)
        if a.track:
            needle = a.track.strip().lower()
            track = next((row["name"] for row in rows if row["name"].lower() == needle), None)
            if track is None:
                clean = shelf.folder_name(a.track)
                if clean == a.track.strip() and (folder / clean / f"{clean}.json").is_file():
                    track = clean
                else:
                    raise ValueError(f"there is no track {a.track!r} in {folder}")
        else:
            track = next((row["name"] for row in rows), None)
            if track is None:
                raise ValueError(f"there is no track in {folder}")
        news = Jam(folder / track).news(mark=False, seconds=a.wait)
    except ValueError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    except KeyboardInterrupt:
        return 130
    print(json.dumps({"track": track, **news}, ensure_ascii=False, indent=1))
    return 0


def _add_serve_flags(target: argparse.ArgumentParser, *, suppress_defaults: bool = False) -> None:
    d_bool: Any = argparse.SUPPRESS if suppress_defaults else False
    d_none: Any = argparse.SUPPRESS if suppress_defaults else None
    target.add_argument(
        "--http",
        action="store_true",
        default=d_bool,
        help="run the MCP server over Streamable HTTP instead of stdio",
    )
    target.add_argument(
        "--host",
        dest="http_host",
        metavar="HOST",
        default=d_none,
        help="bind host for --http (default: 127.0.0.1)",
    )
    target.add_argument(
        "--port",
        dest="http_port",
        metavar="PORT",
        type=int,
        default=d_none,
        help="bind port for --http (default: 8765)",
    )
    target.add_argument(
        "--allow-remote",
        action="store_true",
        default=d_bool,
        help="allow binding --http to a non-loopback host",
    )
    target.add_argument(
        "--token",
        dest="http_token",
        metavar="TOKEN",
        default=d_none,
        help="bearer token for --http authentication (or set FLMCP_HTTP_TOKEN)",
    )
    target.add_argument(
        "--allow-insecure-no-auth",
        action="store_true",
        default=d_bool,
        help="explicitly disable bearer auth when binding --http with --allow-remote (unsafe)",
    )


def main(argv: list[str] | None = None) -> int | None:
    _ensure_safe_console_streams()
    argv = sys.argv[1:] if argv is None else argv
    if not argv:
        from .server import main as serve

        serve()
        return 0

    parser = argparse.ArgumentParser(prog="flmcp", description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--version", action="version", version=f"flmcp {__version__}")
    _add_serve_flags(parser, suppress_defaults=False)
    sub = parser.add_subparsers(dest="cmd", required=False)

    p = sub.add_parser("serve", help="run the MCP server (stdio by default, or --http)")
    _add_serve_flags(p, suppress_defaults=True)
    p.set_defaults(func=cmd_serve)

    p = sub.add_parser("console", help="launch the standalone Session Console in a local browser")
    p.add_argument("--port", type=int, default=0,
                   help="loopback port on 127.0.0.1 (default: 0 for an ephemeral port)")
    p.add_argument("--project", default=None,
                   help="optional .flp project path to inspect in the console")
    p.add_argument("--no-browser", action="store_true",
                   help="do not open the browser automatically")
    p.set_defaults(func=cmd_console)

    p = sub.add_parser("jam", help="work on a drum & bass track together with your AI app, in a local browser")
    p.add_argument("track", nargs="?", help="track to open (default: the list of tracks)")
    p.add_argument("--folder", help="folder with the tracks (default: 'fLMCP DnB' among FL Studio's projects)")
    p.add_argument("--port", type=int, default=17400,
                   help="loopback port on 127.0.0.1 (default: 17400, or another one if it is taken)")
    p.add_argument("--no-browser", action="store_true", help="do not open the browser automatically")
    p.add_argument("--wait", metavar="SECONDS", type=float, nargs="?", const=600.0,
                   help="for agents: open nothing, wait until the person writes or picks something (at most 600 s "
                        "unless given), print the news as JSON and exit. Without a track: the one touched last")
    p.set_defaults(func=cmd_jam)

    p = sub.add_parser("install", help="install FL scripts and register MCP clients")
    p.add_argument("--client", action="append",
                   choices=["claude-desktop", "claude-code", "cursor", "vscode", "codex"],
                   help="only configure these clients (repeatable)")
    p.add_argument("--no-clients", action="store_true", help="don't touch MCP client configs")
    p.add_argument("--install-loopmidi", action="store_true", help="install loopMIDI with winget on Windows")
    p.add_argument("--no-midi", action="store_true", help="don't set up loopMIDI / FL MIDI settings")
    p.add_argument("--port", default=DEFAULT_MIDI_PORT, help="MIDI port name (default: fLMCP)")
    p.add_argument("--command", choices=["auto", "python", "uvx"], default="auto",
                   help="how clients launch the server")
    p.add_argument("--with", dest="with_extension", action="append", choices=EXTENSIONS, metavar="EXTENSION",
                   help="turn on an extension for these clients: dnb (drum & bass tracks and the jam)")
    p.add_argument("--index-patches", action="store_true",
                   help="bootstrap the Patch Mine index with FL Studio's factory presets")
    p.set_defaults(func=cmd_install)

    p = sub.add_parser("doctor", help="diagnose the setup")
    p.add_argument("--fix", action="store_true", help="repair scripts and safe MIDI setup, then verify")
    p.add_argument("--install-loopmidi", action="store_true", help="with --fix, install loopMIDI via winget")
    p.add_argument("--self-test", action="store_true",
                   help="run a non-destructive end-to-end live self-test checklist")
    p.add_argument("--audio", action="store_true",
                   help="with --self-test (or standalone), also verify live FL audio loopback / exclusive ASIO")
    p.set_defaults(func=cmd_doctor)

    p = sub.add_parser("config", help="print MCP client config snippets")
    p.add_argument("--command", choices=["auto", "python", "uvx"], default="auto")
    p.set_defaults(func=cmd_config)

    p = sub.add_parser("uninstall", help="remove FL scripts and client registrations")
    p.add_argument("--keep-clients", action="store_true")
    p.set_defaults(func=cmd_uninstall)

    a = parser.parse_args(argv)
    has_http_opts = (
        a.http_host is not None
        or a.http_port is not None
        or bool(a.allow_remote)
        or a.http_token is not None
        or bool(a.allow_insecure_no_auth)
    )
    if a.cmd not in (None, "serve") and (a.http or has_http_opts):
        parser.error(
            "--http, --host, --port, --allow-remote, --token, and --allow-insecure-no-auth "
            "only apply when serving MCP"
        )
    if a.cmd in (None, "serve") and not a.http and has_http_opts:
        parser.error(
            "--host, --port, --allow-remote, --token, and --allow-insecure-no-auth require --http"
        )
    if a.cmd == "doctor" and a.install_loopmidi and not a.fix:
        parser.error("--install-loopmidi requires doctor --fix")
    if a.cmd is None:
        return cmd_serve(a)
    return a.func(a)


if __name__ == "__main__":
    sys.exit(main())
