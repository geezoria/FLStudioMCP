"""Filesystem security sandbox and setup-write policy for fLMCP.

Restricts file paths accepted by MCP tools to prevent access to sensitive
system/credential directories (SSH keys, cloud credentials, OS system folders)
and optionally confines all file I/O to an allowlist configured via
``FLMCP_ALLOWED_DIRS``.

Pure standard library. Python 3.10+ compatible. Never prints to stdout.
"""

from __future__ import annotations

import logging
import os
import re
import sys
from pathlib import Path
from typing import Literal

log = logging.getLogger(__name__)

ALLOWED_DIRS_ENV = "FLMCP_ALLOWED_DIRS"
ALLOW_SETUP_WRITE_ENV = "FLMCP_ALLOW_SETUP_WRITE"

_FALSY = frozenset({"0", "false", "no", "off"})
_WIN_VERBATIM_DRIVE_RE = re.compile(r"^\\\\\?\\([A-Za-z]:)(.*)", re.DOTALL)
_WIN_VERBATIM_UNC_RE = re.compile(r"^\\\\\?\\UNC\\(.*)", re.IGNORECASE | re.DOTALL)
_WIN_DEVICE_DRIVE_RE = re.compile(r"^\\\\\.\\([A-Za-z]:)(.*)", re.DOTALL)


def _strip_win_prefix(raw: str) -> str:
    """Normalize Windows ``\\\\?\\C:\\...`` and ``\\\\?\\UNC\\...`` prefixes."""
    if sys.platform != "win32":
        return raw
    norm = raw.replace("/", "\\")
    m_unc = _WIN_VERBATIM_UNC_RE.match(norm)
    if m_unc:
        return "\\\\" + m_unc.group(1)
    m_drv = _WIN_VERBATIM_DRIVE_RE.match(norm)
    if m_drv:
        return m_drv.group(1) + m_drv.group(2)
    return raw


def _is_win_device_namespace(raw: str) -> bool:
    """True for Windows raw device namespaces (``\\\\.\\PhysicalDrive0``, ``\\\\?\\GLOBALROOT``…)."""
    if sys.platform != "win32":
        return False
    norm = raw.replace("/", "\\")
    if norm.startswith("\\\\?\\"):
        return not (_WIN_VERBATIM_DRIVE_RE.match(norm) or _WIN_VERBATIM_UNC_RE.match(norm))
    if norm.startswith("\\\\.\\"):
        return not _WIN_DEVICE_DRIVE_RE.match(norm)
    return False


def _validate_raw_text(text: str, *, purpose: str) -> None:
    if "\x00" in text:
        raise ValueError(f"{purpose} path must not contain NUL bytes")
    if any(ord(ch) < 0x20 for ch in text):
        raise ValueError(f"{purpose} path must not contain ASCII control characters")
    if not text.strip():
        raise ValueError(f"{purpose} path must not be empty")


def _path_key(path: Path) -> Path:
    """Platform-normalized Path for containment checks (case-insensitive on Windows/macOS)."""
    text = _strip_win_prefix(str(path))
    if sys.platform == "win32":
        return Path(os.path.normcase(text))
    if sys.platform == "darwin":
        return Path(text.casefold())
    return Path(text)


def _is_within(path: Path, root: Path) -> bool:
    """True when ``path`` equals or is inside ``root``."""
    try:
        return _path_key(path).is_relative_to(_path_key(root))
    except ValueError:
        return False


def _resolve_path(raw: str | os.PathLike[str], *, purpose: str = "file") -> Path:
    text = _strip_win_prefix(os.fspath(raw))
    try:
        resolved = Path(text).expanduser().resolve(strict=False)
    except (OSError, RuntimeError, ValueError) as exc:
        raise ValueError(f"Could not resolve {purpose} path {text!r}: {exc}") from exc
    if sys.platform == "win32":
        cleaned = _strip_win_prefix(str(resolved))
        if cleaned != str(resolved):
            resolved = Path(cleaned)
    return resolved


def allowed_roots() -> list[Path]:
    """Resolved allowed root directories from ``FLMCP_ALLOWED_DIRS`` (empty = unrestricted)."""
    raw = os.environ.get(ALLOWED_DIRS_ENV, "")
    if not raw or not raw.strip():
        return []
    roots: list[Path] = []
    seen: set[Path] = set()
    for part in raw.split(os.pathsep):
        entry = part.strip()
        if not entry:
            continue
        _validate_raw_text(entry, purpose=ALLOWED_DIRS_ENV)
        if _is_win_device_namespace(entry):
            raise ValueError(f"{ALLOWED_DIRS_ENV} entry must not target a Windows device namespace: {entry!r}")
        expanded = os.path.expandvars(entry)
        resolved = _resolve_path(expanded, purpose=ALLOWED_DIRS_ENV)
        key = _path_key(resolved)
        if key not in seen:
            seen.add(key)
            roots.append(resolved)
    return roots


def _sensitive_rules() -> list[tuple[Path, str, bool]]:
    """Return ``(resolved_path, category, is_directory)`` rules for the active platform.

    Computed dynamically so environment overrides (e.g. ``HOME``/``USERPROFILE``
    or ``SystemRoot`` in tests) take effect immediately.
    """
    rules: list[tuple[Path, str, bool]] = []

    def _add(p: Path, category: str, *, is_dir: bool = True) -> None:
        try:
            resolved = _resolve_path(p)
        except ValueError:
            return
        rules.append((resolved, category, is_dir))

    try:
        home = _resolve_path(Path.home())
    except (OSError, RuntimeError, ValueError):
        home = None

    if home is not None:
        _add(home / ".ssh", "SSH credentials (~/.ssh)")
        _add(home / ".aws", "AWS credentials (~/.aws)")
        _add(home / ".gnupg", "GnuPG keys (~/.gnupg)")
        _add(home / ".kube", "Kubernetes credentials (~/.kube)")
        _add(home / ".config" / "gh", "GitHub CLI credentials (~/.config/gh)")
        _add(home / ".config" / "gcloud", "Google Cloud credentials (~/.config/gcloud)")
        _add(home / ".azure", "Azure credentials (~/.azure)")
        _add(home / ".docker", "Docker credentials (~/.docker)")
        _add(home / ".npmrc", "npm credentials (~/.npmrc)", is_dir=False)
        _add(home / ".pypirc", "PyPI credentials (~/.pypirc)", is_dir=False)
        _add(home / ".netrc", "netrc credentials (~/.netrc)", is_dir=False)
        _add(home / ".git-credentials", "Git credentials (~/.git-credentials)", is_dir=False)

    if sys.platform == "win32":
        sys_root_raw = os.environ.get("SystemRoot") or os.environ.get("WINDIR") or r"C:\Windows"
        sys_root = Path(sys_root_raw)
        _add(sys_root / "System32", r"Windows system directory (Windows\System32)")
        _add(sys_root / "SysWOW64", r"Windows system directory (Windows\SysWOW64)")
        _add(sys_root / "WinSxS", r"Windows system directory (Windows\WinSxS)")
        _add(sys_root / "Boot", r"Windows boot directory (Windows\Boot)")
        if home is not None:
            _add(home / "AppData" / "Roaming" / "Microsoft" / "Credentials", "Windows Credentials")
            _add(home / "AppData" / "Roaming" / "Microsoft" / "Protect", "Windows DPAPI keys")
            _add(home / "AppData" / "Local" / "Microsoft" / "Credentials", "Windows Credentials")
    else:
        _add(Path("/etc"), "system configuration (/etc)")
        _add(Path("/private/etc"), "system configuration (/private/etc)")
        _add(Path("/System"), "macOS system directory (/System)")
        _add(Path("/usr/bin"), "system binaries (/usr/bin)")
        _add(Path("/usr/sbin"), "system binaries (/usr/sbin)")
        _add(Path("/bin"), "system binaries (/bin)")
        _add(Path("/sbin"), "system binaries (/sbin)")
        _add(Path("/private/var/db"), "macOS system database (/private/var/db)")
        _add(Path("/proc"), "kernel process filesystem (/proc)")
        _add(Path("/sys"), "kernel sysfs (/sys)")
        _add(Path("/dev"), "device filesystem (/dev)")
        _add(Path("/boot"), "system boot directory (/boot)")
        if home is not None:
            _add(home / "Library" / "Keychains", "macOS Keychains")
            if _path_key(home) != _path_key(Path("/root")):
                _add(Path("/root"), "root home directory (/root)")

    return rules


def _explicitly_allowed(resolved: Path, target: Path, roots: list[Path], *, is_dir: bool) -> bool:
    """True when an ``FLMCP_ALLOWED_DIRS`` root explicitly targets ``target`` (or inside it)."""
    if not roots:
        return False
    for root in roots:
        if not _is_within(resolved, root):
            continue
        if is_dir:
            # Explicit opt-in: the allowed root itself must lie at or beneath the sensitive dir.
            # Allowing a broad parent (e.g. $HOME) does NOT implicitly unlock ~/.ssh.
            if _is_within(root, target):
                return True
        else:
            if _path_key(root) == _path_key(target):
                return True
    return False


def is_sensitive_path(path: Path) -> str | None:
    """Return the blocked category name if ``path`` resolves into a sensitive directory, else None.

    Resolves symlinks (``strict=False``) before checking. Sensitive paths are allowed
    only when explicitly targeted by an entry in ``FLMCP_ALLOWED_DIRS``.
    """
    if not isinstance(path, (str, os.PathLike)):
        raise ValueError("path must be a Path or string")
    raw_text = os.fspath(path)
    _validate_raw_text(raw_text, purpose="file")
    if _is_win_device_namespace(raw_text):
        return "Windows device namespace"
    resolved = _resolve_path(raw_text)
    roots = allowed_roots()
    for target, category, is_dir in _sensitive_rules():
        matched = _is_within(resolved, target) if is_dir else (_path_key(resolved) == _path_key(target))
        if matched:
            if _explicitly_allowed(resolved, target, roots, is_dir=is_dir):
                return None
            return category
    return None


def guard_path(
    raw: str | Path,
    *,
    mode: Literal["read", "write"] = "read",
    purpose: str = "file",
    allow_missing: bool = True,
) -> Path:
    """Validate and normalize a filesystem path against the security sandbox.

    * Rejects empty/whitespace strings, NUL bytes, and ASCII control chars ``< 0x20``.
    * Expands ``~`` and resolves symlinks with ``strict=False`` so non-existent
      output paths still resolve through real ancestor symlinks.
    * Rejects sensitive system/credential directories unless explicitly opted into
      via ``FLMCP_ALLOWED_DIRS``.
    * When ``FLMCP_ALLOWED_DIRS`` is set, enforces that the resolved path lies
      inside at least one allowed root (case-insensitively on Windows and macOS).
    * When ``allow_missing=False``, raises ``ValueError`` if the resolved path
      does not exist.
    """
    if mode not in ("read", "write"):
        raise ValueError(f"Invalid guard mode {mode!r}; expected 'read' or 'write'")
    if not isinstance(raw, (str, os.PathLike)):
        raise ValueError(f"{purpose} path must be a string or Path")
    text = os.fspath(raw)
    _validate_raw_text(text, purpose=purpose)

    if _is_win_device_namespace(text):
        raise ValueError(
            f"Refusing {mode} access to sensitive {purpose} path (Windows device namespace): {text!r}."
        )

    resolved = _resolve_path(text, purpose=purpose)
    roots = allowed_roots()

    sensitive_reason = is_sensitive_path(resolved)
    if sensitive_reason is not None:
        raise ValueError(
            f"Refusing {mode} access to sensitive {purpose} path ({sensitive_reason}): {resolved}. "
            f"Set {ALLOWED_DIRS_ENV} to explicitly allow a directory if intentional."
        )

    if roots and not any(_is_within(resolved, root) for root in roots):
        allowed_str = os.pathsep.join(str(r) for r in roots)
        raise ValueError(
            f"Refusing {mode} access to {purpose} path outside {ALLOWED_DIRS_ENV} ({allowed_str}): {resolved}"
        )

    if not allow_missing and not resolved.exists():
        raise ValueError(f"{purpose} path not found: {resolved}")

    return resolved


def setup_write_allowed() -> bool:
    """True unless ``FLMCP_ALLOW_SETUP_WRITE`` explicitly opts out (``0``/``false``/``no``/``off``)."""
    raw = os.environ.get(ALLOW_SETUP_WRITE_ENV, "").strip().lower()
    return raw not in _FALSY


def require_setup_write_allowed(action: str) -> None:
    """Raise ``ValueError`` when mutating setup actions are disabled by ``FLMCP_ALLOW_SETUP_WRITE``."""
    if not setup_write_allowed():
        raise ValueError(
            f"Setup write action {action!r} is disabled by {ALLOW_SETUP_WRITE_ENV}. "
            f"Unset {ALLOW_SETUP_WRITE_ENV} or set it to '1' to enable setup writes."
        )


__all__ = [
    "ALLOWED_DIRS_ENV",
    "ALLOW_SETUP_WRITE_ENV",
    "allowed_roots",
    "guard_path",
    "is_sensitive_path",
    "require_setup_write_allowed",
    "setup_write_allowed",
]
