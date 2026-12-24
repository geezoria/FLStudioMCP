"""Filesystem security sandbox and setup-write policy for fLMCP.

Restricts file paths accepted by MCP tools to prevent access to sensitive
system/credential directories (SSH keys, cloud credentials, OS system folders)
and optionally confines all file I/O to an allowlist configured via
``FLMCP_ALLOWED_DIRS``.

Pure standard library. Python 3.10+ compatible. Never prints to stdout.
"""

from __future__ import annotations

import logging
import ntpath
import os
import re
import stat
import sys
from pathlib import Path, PurePath, PureWindowsPath
from typing import Literal

log = logging.getLogger(__name__)

ALLOWED_DIRS_ENV = "FLMCP_ALLOWED_DIRS"
ALLOW_SETUP_WRITE_ENV = "FLMCP_ALLOW_SETUP_WRITE"

_FALSY = frozenset({"0", "false", "no", "off"})
_WIN_VERBATIM_DRIVE_RE = re.compile(r"^\\\\\?\\([A-Za-z]:\\)(.*)", re.DOTALL)
_WIN_VERBATIM_UNC_RE = re.compile(r"^(?:\\\\\?|\\\?\?)\\UNC\\(.*)", re.IGNORECASE | re.DOTALL)
_WIN_ADMIN_DRIVE_SHARE_RE = re.compile(r"^([A-Za-z])\$$")
_WIN_LOOPBACK_IPV4_RE = re.compile(r"^127(?:\.\d{1,3}){3}$")
_WIN_IPV6_HOST_RE = re.compile(r"^\[?[0-9a-fA-F:]+\]?$")
_WIN_DRIVE_PREFIX_RE = re.compile(r"^[A-Za-z]:(?:[/\\]|$)")
_MCPB_PLACEHOLDER_RE = re.compile(r"^\$\{(?:user_config\.[A-Za-z0-9_.-]+|__dirname)\}$")
_UNEXPANDED_ENV_VAR_RE = re.compile(r"\$\{[^{}]+\}")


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
    """True for Windows raw/NT device namespaces (``\\\\.\\...``, ``\\??\\...``, ``\\\\?\\GLOBALROOT``, bare ``\\\\?\\C:``…)."""
    if sys.platform != "win32":
        return False
    norm = raw.replace("/", "\\")
    if norm.startswith("\\\\.\\") or norm == "\\\\.":
        return True
    if norm.startswith("\\??\\") or norm == "\\??":
        return True
    if norm.startswith("\\\\?\\") or norm == "\\\\?":
        return not (_WIN_VERBATIM_DRIVE_RE.match(norm) or _WIN_VERBATIM_UNC_RE.match(norm))
    return False


def _parse_win_unc(raw: str) -> tuple[str, str, str] | None:
    """Return ``(host, share, remainder)`` for a Windows UNC path, else None.

    Matches ``\\\\server\\share\\...``, ``//server/share/...``, and ``\\\\?\\UNC\\server\\share\\...``.
    """
    if sys.platform != "win32":
        return None
    norm = raw.replace("/", "\\")
    m_unc = _WIN_VERBATIM_UNC_RE.match(norm)
    if m_unc:
        rest = m_unc.group(1)
    elif (
        norm.startswith("\\\\")
        and not norm.startswith("\\\\?\\")
        and not norm.startswith("\\\\.\\")
        and norm not in ("\\\\?", "\\\\.")
    ):
        rest = norm[2:]
    else:
        return None
    parts = rest.lstrip("\\").split("\\")
    host = parts[0] if len(parts) >= 1 else ""
    share = parts[1] if len(parts) >= 2 else ""
    remainder = "\\".join(parts[2:]) if len(parts) >= 3 else ""
    return host, share, remainder


def _host_key(host: str) -> str:
    return host.strip().strip("[]").rstrip(".").casefold()


def _is_win_local_host(host: str) -> bool:
    """True when a UNC host targets the local machine (loopback or local COMPUTERNAME)."""
    clean = _host_key(host)
    if not clean:
        return False
    if clean in {"localhost", "::1", "0--1.ipv6-literal.net"}:
        return True
    if _WIN_LOOPBACK_IPV4_RE.fullmatch(clean):
        return True
    comp = os.environ.get("COMPUTERNAME", "").strip().rstrip(".").casefold()
    if comp and (clean == comp or clean.startswith(comp + ".")):
        return True
    return False


def _map_win_local_admin_share(unc: tuple[str, str, str]) -> Path | None:
    """Map a local/loopback ``<drive>$`` or ``ADMIN$`` UNC path to its local filesystem Path."""
    host, share, remainder = unc
    if not host or not share or not _is_win_local_host(host):
        return None
    rem_parts = [p for p in remainder.split("\\") if p]
    m_drv = _WIN_ADMIN_DRIVE_SHARE_RE.fullmatch(share)
    if m_drv:
        drive = m_drv.group(1).upper()
        base = Path(f"{drive}:\\") if os.name == "nt" else Path(f"{drive}:/")
        candidate = base.joinpath(*rem_parts) if rem_parts else base
        try:
            return _resolve_path(candidate)
        except ValueError:
            return candidate
    if share.casefold() == "admin$":
        sys_root_raw = os.environ.get("SystemRoot") or os.environ.get("WINDIR") or r"C:\Windows"
        base = Path(sys_root_raw)
        candidate = base.joinpath(*rem_parts) if rem_parts else base
        try:
            return _resolve_path(candidate)
        except ValueError:
            return candidate
    return None


def _validate_win_segments(text: str, *, purpose: str) -> None:
    """Reject Windows path segments ending in '.' or ' ' (excluding '.' and '..')."""
    for seg in re.split(r"[/\\]", text):
        if not seg or seg in (".", ".."):
            continue
        if seg.endswith((".", " ")):
            raise ValueError(
                f"{purpose} path component must not end with a dot or space on Windows: {text!r}"
            )


def _validate_win_ads(text: str, *, purpose: str) -> None:
    """Reject NTFS Alternate Data Streams (':' outside a leading drive prefix or IPv6 UNC host)."""
    unc = _parse_win_unc(text)
    if unc is not None:
        host, share, remainder = unc
        if (":" in host and not _WIN_IPV6_HOST_RE.fullmatch(host)) or ":" in share or ":" in remainder:
            raise ValueError(
                f"{purpose} path must not contain Windows NTFS alternate data streams (':'): {text!r}"
            )
        return
    stripped = _strip_win_prefix(text)
    if len(stripped) >= 2 and stripped[0].isascii() and stripped[0].isalpha() and stripped[1] == ":":
        rest = stripped[2:]
    else:
        rest = stripped
    if ":" in rest:
        raise ValueError(
            f"{purpose} path must not contain Windows NTFS alternate data streams (':'): {text!r}"
        )


def _validate_raw_text(text: str, *, purpose: str) -> None:
    if "\x00" in text:
        raise ValueError(f"{purpose} path must not contain NUL bytes")
    if any(ord(ch) < 0x20 for ch in text):
        raise ValueError(f"{purpose} path must not contain ASCII control characters")
    if not text.strip():
        raise ValueError(f"{purpose} path must not be empty")
    if sys.platform == "win32":
        _validate_win_segments(text, purpose=purpose)
        if not _is_win_device_namespace(text):
            _validate_win_ads(text, purpose=purpose)


def _strip_win_segment_tails(text: str) -> str:
    """Defense-in-depth: strip trailing '.' and ' ' from non-'.'/non-'..' path segments."""
    tokens = re.split(r"([/\\])", text)
    out: list[str] = []
    for i, tok in enumerate(tokens):
        if tok in ("", "/", "\\", ".", "..") or (i == 0 and len(tok) == 2 and tok[1] == ":"):
            out.append(tok)
        else:
            out.append(tok.rstrip(". "))
    return "".join(out)


def _path_key(path: Path) -> PurePath:
    """Platform-normalized PurePath for containment checks (case-insensitive on Windows/macOS)."""
    text = _strip_win_prefix(str(path))
    if sys.platform == "win32":
        normed = os.path.normcase(text)
        if os.name != "nt":
            normed = normed.casefold()
            return PureWindowsPath(_strip_win_segment_tails(normed))
        return Path(_strip_win_segment_tails(normed))
    if sys.platform == "darwin":
        return Path(text.casefold())
    return Path(text)


def _is_within(path: Path, root: Path) -> bool:
    """True when ``path`` equals or is inside ``root``."""
    try:
        return _path_key(path).is_relative_to(_path_key(root))
    except ValueError:
        return False


def _lexical_path(raw: str | os.PathLike[str]) -> Path:
    """Normalize ``~`` and relative segments WITHOUT following symlinks."""
    text = _strip_win_prefix(os.fspath(raw))
    if sys.platform == "win32" and os.name != "nt":
        if _parse_win_unc(text) is not None or _WIN_DRIVE_PREFIX_RE.match(text):
            return Path(ntpath.normpath(text.replace("/", "\\")))
    expanded = os.path.expanduser(text)
    if sys.platform == "win32" and os.name == "nt":
        return Path(_strip_win_prefix(os.path.abspath(expanded)))
    return Path(os.path.abspath(expanded))


def _resolve_path(raw: str | os.PathLike[str], *, purpose: str = "file") -> Path:
    text = _strip_win_prefix(os.fspath(raw))
    if sys.platform == "win32" and os.name != "nt":
        # Preserve synthetic Windows UNC / drive paths when win32 is simulated on POSIX.
        if _parse_win_unc(text) is not None or _WIN_DRIVE_PREFIX_RE.match(text):
            return Path(ntpath.normpath(text.replace("/", "\\")))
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
    seen: set[PurePath] = set()
    sep = ";" if sys.platform == "win32" else os.pathsep
    for part in raw.split(sep):
        entry = part.strip()
        if not entry or _MCPB_PLACEHOLDER_RE.fullmatch(entry):
            continue
        _validate_raw_text(entry, purpose=ALLOWED_DIRS_ENV)
        if _is_win_device_namespace(entry):
            raise ValueError(f"{ALLOWED_DIRS_ENV} entry must not target a Windows device namespace: {entry!r}")
        expanded = os.path.expandvars(entry)
        if _UNEXPANDED_ENV_VAR_RE.search(expanded):
            raise ValueError(f"{ALLOWED_DIRS_ENV} contains unexpanded environment variable: {entry!r}")
        _validate_raw_text(expanded, purpose=ALLOWED_DIRS_ENV)
        if _is_win_device_namespace(expanded):
            raise ValueError(f"{ALLOWED_DIRS_ENV} entry must not target a Windows device namespace: {entry!r}")
        unc = _parse_win_unc(expanded)
        if unc is not None and (not unc[0] or not unc[1]):
            raise ValueError(f"{ALLOWED_DIRS_ENV} entry must be a valid UNC root (\\\\server\\share): {entry!r}")
        resolved = _resolve_path(expanded, purpose=ALLOWED_DIRS_ENV)
        key = _path_key(resolved)
        if key not in seen:
            seen.add(key)
            roots.append(resolved)
    return roots


def _sensitive_rules(watch: list[Path] | None = None) -> list[tuple[Path, str, bool]]:
    """Return ``(resolved_path, category, is_directory)`` rules for the active platform.

    Always resolves every rule from disk; :func:`_active_rules` decides when that is needed.
    ``watch`` collects the unresolved paths the result depends on.
    """
    rules: list[tuple[Path, str, bool]] = []

    def _add(p: Path, category: str, *, is_dir: bool = True) -> None:
        if watch is not None:
            watch.append(p)
        try:
            resolved = _resolve_path(p)
        except ValueError:
            return
        rules.append((resolved, category, is_dir))
        try:
            lexical = _lexical_path(p)
        except ValueError:
            return
        if _path_key(lexical) != _path_key(resolved):
            rules.append((lexical, category, is_dir))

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


_Rule = tuple[Path, str, bool, PurePath]  # resolved path, category, is_directory, _path_key(path)

# (inputs, watched components, their state, rules) of the last resolution. Replaced as one tuple, so
# threads never see a mix of two.
_rules_cache: tuple[tuple[str, ...], tuple[str, ...], tuple[object, ...], tuple[_Rule, ...]] | None = None


def _rule_inputs() -> tuple[str, ...] | None:
    """The settings the rules are built from, or None when their resolution must not be cached."""
    try:
        home = str(Path.home())
    except (OSError, RuntimeError, ValueError):
        return None
    inputs = [home]
    if sys.platform == "win32":
        if os.name != "nt":
            return None  # simulated platform
        inputs.append(os.environ.get("SystemRoot") or os.environ.get("WINDIR") or r"C:\Windows")
        if any("~" in p for p in inputs):
            return None  # 8.3 short names resolve to a long name that lstat() doesn't show
    # A relative path also depends on the working directory.
    return (sys.platform, *inputs) if all(os.path.isabs(p) for p in inputs) else None


def _component_state(components: tuple[str, ...]) -> tuple[object, ...]:
    """What decides how ``components`` resolve: which exist, which are links, and where links lead."""
    state: list[object] = []
    for comp in components:
        try:
            st = os.lstat(comp)
        except (OSError, ValueError):
            state.append(None)
            continue
        # Junctions and other reparse points are links too, but not S_ISLNK.
        is_link = stat.S_ISLNK(st.st_mode) or bool(getattr(st, "st_file_attributes", 0) & stat.FILE_ATTRIBUTE_REPARSE_POINT)
        state.append((st.st_dev, st.st_ino, os.path.realpath(comp) if is_link else None))
    return tuple(state)


def _active_rules() -> tuple[_Rule, ...]:
    """:func:`_sensitive_rules` with match keys, resolved again only when the answer could differ.

    Resolving about 20 paths for every guarded file took most of the guard's time. A path without a
    link in any component resolves to itself, so each call checks the components with ``lstat`` and
    follows links again. A changed ``HOME``/``USERPROFILE``/``SystemRoot``, or a directory that became
    a link or points elsewhere, therefore takes effect on the next call.
    """
    global _rules_cache
    inputs = _rule_inputs()
    cached = _rules_cache
    if inputs is not None and cached is not None and cached[0] == inputs and _component_state(cached[1]) == cached[2]:
        return cached[3]
    if inputs is None:
        return tuple((p, cat, is_dir, _path_key(p)) for p, cat, is_dir in _sensitive_rules())

    # Read the state on both sides of the resolution: a link swapped in between is not cached.
    watch: list[Path] = [Path.home()]
    rules = tuple((p, cat, is_dir, _path_key(p)) for p, cat, is_dir in _sensitive_rules(watch))
    components = tuple(dict.fromkeys(str(c) for p in watch for c in (p, *p.parents)))
    before = _component_state(components)
    again = tuple((p, cat, is_dir, _path_key(p)) for p, cat, is_dir in _sensitive_rules())
    if again == rules and _component_state(components) == before:
        _rules_cache = (inputs, components, before, again)
    return again


def _explicitly_allowed(resolved: Path, target: Path, roots: list[Path], *, is_dir: bool) -> bool:
    """True when an ``FLMCP_ALLOWED_DIRS`` root explicitly targets ``target`` (or inside it)."""
    if not roots:
        return False
    try:
        target_resolved = _resolve_path(target)
    except ValueError:
        target_resolved = target
    for root in roots:
        if not _is_within(resolved, root):
            continue
        if is_dir:
            # Explicit opt-in: the allowed root itself must lie at or beneath the sensitive dir.
            # Allowing a broad parent (e.g. $HOME) does NOT implicitly unlock ~/.ssh.
            if _is_within(root, target) or _is_within(root, target_resolved):
                return True
        else:
            if _path_key(root) in (_path_key(target), _path_key(target_resolved)):
                return True
    return False


_OUTSIDE_ALLOWED_UNC = "__outside_allowed_unc__"


def _match_sensitive_local(
    local_path: Path,
    roots: list[Path],
    *,
    resolved_path: Path | None = None,
) -> str | None:
    """Return blocked category name if ``local_path`` matches a sensitive rule without explicit opt-in."""
    allow_check = resolved_path if resolved_path is not None else local_path
    local_key = _path_key(local_path)
    for target, category, is_dir, target_key in _active_rules():
        matched = local_key.is_relative_to(target_key) if is_dir else local_key == target_key
        if matched:
            if _explicitly_allowed(allow_check, target, roots, is_dir=is_dir):
                return None
            return category
    return None


def _match_sensitive_local_or_lexical(
    resolved: Path,
    lexical: Path | None,
    roots: list[Path],
) -> str | None:
    """Check sensitive rules against BOTH symlink-resolved and lexical paths.

    Catches symlinks pointing *into* sensitive directories (via ``resolved``) as well
    as symlinks living *inside* sensitive (or symlinked sensitive) directories whose
    targets live elsewhere (e.g. Ubuntu ``/usr/bin/env -> /usr/lib/...`` or
    ``/sbin -> /usr/sbin`` with ``/sbin/init -> /usr/lib/systemd/systemd``).
    """
    reason = _match_sensitive_local(resolved, roots, resolved_path=resolved)
    if reason is not None:
        return reason
    if lexical is not None and _path_key(lexical) != _path_key(resolved):
        return _match_sensitive_local(lexical, roots, resolved_path=resolved)
    return None


def _check_win_unc_policy(
    raw_text: str,
    roots: list[Path],
    *,
    purpose: str = "file",
) -> tuple[str | None, Path | None]:
    """Validate a Windows UNC path before (and after) resolution.

    Rejects un-allowlisted UNC paths without invoking ``Path.resolve()`` (preventing
    outbound SMB/NTLMv2 auth leaks). When ``FLMCP_ALLOWED_DIRS`` allowlists a matching
    UNC root, resolves the path and still enforces ``_sensitive_rules()`` on mapped
    local/loopback administrative shares (``<drive>$`` and ``ADMIN$``).
    """
    unc = _parse_win_unc(raw_text)
    if unc is None:
        return None, None
    host, share, _remainder = unc
    if not host or not share:
        return "Windows UNC/network path", None

    mapped_raw = _map_win_local_admin_share(unc)
    if not roots:
        if mapped_raw is not None:
            sens = _match_sensitive_local(mapped_raw, [])
            if sens is not None:
                return sens, None
        return "Windows UNC/network path", None

    unc_roots = [(r, u) for r in roots if (u := _parse_win_unc(str(r))) is not None]
    same_share_roots = [
        r
        for r, (rh, rs, _) in unc_roots
        if _host_key(rh) == _host_key(host) and rs.casefold() == share.casefold()
    ]
    if not same_share_roots:
        if mapped_raw is not None:
            sens = _match_sensitive_local(mapped_raw, [])
            if sens is not None:
                return sens, None
        return "Windows UNC/network path", None

    resolved = _resolve_path(raw_text, purpose=purpose)
    resolved_unc = _parse_win_unc(str(resolved))
    if resolved_unc is None:
        # Symlink on the share redirected to a local path; caller runs local checks on `resolved`.
        return None, resolved

    matching_unc_roots = [r for r in same_share_roots if _is_within(resolved, r)]
    if not matching_unc_roots:
        mapped = _map_win_local_admin_share(resolved_unc)
        if mapped is not None:
            sens = _match_sensitive_local(mapped, [])
            if sens is not None:
                return sens, resolved
        return _OUTSIDE_ALLOWED_UNC, resolved

    mapped = _map_win_local_admin_share(resolved_unc)
    if mapped is not None:
        mapped_roots: list[Path] = []
        for r in matching_unc_roots:
            ru = _parse_win_unc(str(r))
            if ru is not None:
                mr = _map_win_local_admin_share(ru)
                if mr is not None:
                    mapped_roots.append(mr)
        sens = _match_sensitive_local(mapped, mapped_roots)
        if sens is not None:
            return sens, resolved

    return None, resolved


def is_sensitive_path(path: Path | PurePath | str) -> str | None:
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
    roots = allowed_roots()
    if _parse_win_unc(raw_text) is not None:
        unc_reason, resolved_unc = _check_win_unc_policy(raw_text, roots)
        if unc_reason == _OUTSIDE_ALLOWED_UNC:
            return "Windows UNC/network path"
        if unc_reason is not None:
            return unc_reason
        if resolved_unc is not None and _parse_win_unc(str(resolved_unc)) is not None:
            return None
        resolved = resolved_unc if resolved_unc is not None else _resolve_path(raw_text)
    else:
        resolved = _resolve_path(raw_text)
        if _is_win_device_namespace(str(resolved)):
            return "Windows device namespace"
        if _parse_win_unc(str(resolved)) is not None:
            unc_reason, _ = _check_win_unc_policy(str(resolved), roots)
            if unc_reason == _OUTSIDE_ALLOWED_UNC:
                return "Windows UNC/network path"
            return unc_reason
        return _match_sensitive_local_or_lexical(resolved, _lexical_path(raw_text), roots)
    return _match_sensitive_local(resolved, roots)


def guard_path(
    raw: str | Path,
    *,
    mode: Literal["read", "write"] = "read",
    purpose: str = "file",
    allow_missing: bool = True,
) -> Path:
    """Validate and normalize a filesystem path against the security sandbox.

    * Rejects empty/whitespace strings, NUL bytes, and ASCII control chars ``< 0x20``.
    * On Windows, rejects raw device namespaces (``\\\\.\\...``, bare ``\\\\?\\C:``),
      NTFS Alternate Data Streams (``:``), path components ending in ``.`` or space,
      and un-allowlisted UNC/network paths (blocking both admin-share bypasses and
      outbound SMB/NTLMv2 connections).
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

    roots = allowed_roots()

    if _parse_win_unc(text) is not None:
        unc_reason, resolved_unc = _check_win_unc_policy(text, roots, purpose=purpose)
        if unc_reason == _OUTSIDE_ALLOWED_UNC:
            allowed_str = os.pathsep.join(str(r) for r in roots)
            raise ValueError(
                f"Refusing {mode} access to {purpose} path outside {ALLOWED_DIRS_ENV} ({allowed_str}): {resolved_unc}"
            )
        if unc_reason is not None:
            raise ValueError(
                f"Refusing {mode} access to sensitive {purpose} path ({unc_reason}): {text!r}. "
                f"Set {ALLOWED_DIRS_ENV} to explicitly allow a directory if intentional."
            )
        assert resolved_unc is not None
        resolved = resolved_unc
        if _parse_win_unc(str(resolved)) is None:
            # Symlink on the share redirected to a local path; verify local policy too.
            sensitive_reason = _match_sensitive_local(resolved, roots)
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
    else:
        resolved = _resolve_path(text, purpose=purpose)
        if _is_win_device_namespace(str(resolved)):
            raise ValueError(
                f"Refusing {mode} access to sensitive {purpose} path (Windows device namespace): {resolved}."
            )
        if _parse_win_unc(str(resolved)) is not None:
            unc_reason, _ = _check_win_unc_policy(str(resolved), roots, purpose=purpose)
            if unc_reason == _OUTSIDE_ALLOWED_UNC:
                allowed_str = os.pathsep.join(str(r) for r in roots)
                raise ValueError(
                    f"Refusing {mode} access to {purpose} path outside {ALLOWED_DIRS_ENV} ({allowed_str}): {resolved}"
                )
            if unc_reason is not None:
                raise ValueError(
                    f"Refusing {mode} access to sensitive {purpose} path ({unc_reason}): {resolved}. "
                    f"Set {ALLOWED_DIRS_ENV} to explicitly allow a directory if intentional."
                )
        else:
            sensitive_reason = _match_sensitive_local_or_lexical(resolved, _lexical_path(text), roots)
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
