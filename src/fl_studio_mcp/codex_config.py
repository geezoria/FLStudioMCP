"""Edit one MCP server entry without serializing the rest of a Codex TOML file."""
from __future__ import annotations

import json
import os
import shutil
import sys
import tempfile
from pathlib import Path


def _loads():
    try:
        from tomllib import loads
    except ImportError:  # Python 3.10
        try:
            from tomli import loads
        except ImportError:
            try:
                from pip._vendor.tomli import loads
            except ImportError:
                # A pip-free venv can use the TOML reader in CPython's bundled pip wheel.
                from ensurepip import __file__ as ensurepip_file
                wheels = Path(ensurepip_file).parent.joinpath("_bundled").glob("pip-*.whl")
                wheel = next(wheels, None)
                if wheel is None:
                    raise ImportError("Python 3.10 requires pip or tomli for Codex TOML editing")
                return _wheel_reader(wheel)
    return loads


def _wheel_reader(wheel):
    sys.path.insert(0, str(wheel / "pip" / "_vendor"))
    try:
        from tomli import loads
        return loads
    finally:
        sys.path.pop(0)


def _table(header, loads):
    """Get the key path for a standalone TOML table header, including quoted keys."""
    node = loads(header)
    keys = []
    while isinstance(node, dict) and len(node) == 1:
        key, node = next(iter(node.items()))
        keys.append(key)
        if isinstance(node, list):
            node = node[0]
    return keys


_SERVER_NAME = "flmcp"
_LEGACY_SERVER_NAMES = ("fl-studio-mcp",)
_UTF8_BOM = b"\xef\xbb\xbf"


def _needs_leading_blank_trim(chunks: list[str]) -> bool:
    return not chunks or not chunks[-1].strip()


def _flush_pending(keep: list[str], pending: list[str]) -> None:
    if not pending:
        return
    idx = 0
    if _needs_leading_blank_trim(keep):
        while idx < len(pending) and not pending[idx].strip():
            idx += 1
    keep.extend(pending[idx:])
    pending.clear()


def _edit(source, command, args, loads):
    has_text_bom = source.startswith("\ufeff")
    if has_text_bom:
        source = source[1:]
    data = loads(source)
    servers = data.get("mcp_servers", {})
    if not isinstance(servers, dict):
        raise ValueError("mcp_servers is not a table")
    old = servers.get(_SERVER_NAME)
    legacy_present = [name for name in _LEGACY_SERVER_NAMES if name in servers]
    if old is None and not legacy_present and command is None:
        return ("\ufeff" if has_text_bom else "") + source
    if old is not None and not isinstance(old, dict):
        raise ValueError("mcp_servers.flmcp is not a table")
    for leg in legacy_present:
        if not isinstance(servers[leg], dict):
            raise ValueError(f"mcp_servers.{leg} is not a table")
    newline = "\r\n" if "\r\n" in source else "\n"
    entry = {"command": command, "args": args}
    fields = newline.join(k + " = " + json.dumps(v, ensure_ascii=False)
                          for k, v in entry.items()) + newline
    target = ["mcp_servers", _SERVER_NAME]
    legacy_set = set(_LEGACY_SERVER_NAMES)
    managed_names = {_SERVER_NAME, *legacy_set}
    table: list[str] = []
    keep: list[str] = []
    pending_after_blank: list[str] = []
    removing = False
    saw_blank_in_removed = False
    seen_tables: set[str] = set()
    inserted = False
    statement = ""
    for line in source.splitlines(keepends=True):
        statement += line
        try:
            parsed = loads(statement)
        except ValueError:
            continue  # multiline value; the complete source was validated above
        header = statement.lstrip().startswith("[")
        is_blank = not statement.strip()
        is_comment = statement.lstrip().startswith("#")
        if header:
            table = _table(statement, loads)
            in_managed = len(table) >= 2 and table[0] == "mcp_servers" and table[1] in managed_names
            if in_managed:
                seen_tables.add(table[1])
            next_removing = (
                in_managed and (table[1] in legacy_set or command is None)
            )
            if removing and not next_removing:
                _flush_pending(keep, pending_after_blank)
            elif next_removing:
                pending_after_blank.clear()
            removing = next_removing
            saw_blank_in_removed = False

        if removing:
            if header:
                pass  # drop removed table header
            elif is_blank:
                saw_blank_in_removed = True
                pending_after_blank.append(statement)
            elif is_comment:
                if saw_blank_in_removed:
                    pending_after_blank.append(statement)
                # else: comment sits directly inside the removed table — drop it
            else:
                # Key/value inside the removed table — any earlier buffered blank/comment
                # belonged inside the removed table too, so discard it.
                pending_after_blank.clear()
                saw_blank_in_removed = False
        elif table[:2] != target or is_blank or is_comment:
            keep.append(statement)
        elif command is not None:
            if header or table != target or not parsed.keys() & {"command", "args", "url"}:
                keep.append(statement)
            if header and table == target:
                if not keep[-1].endswith("\n"):
                    keep.append(newline)
                keep.append(fields)
                inserted = True
        statement = ""

    if old is not None and _SERVER_NAME not in seen_tables:
        raise ValueError("entry uses inline or dotted assignments; use an explicit [mcp_servers.flmcp] table")
    for leg in legacy_present:
        if leg not in seen_tables:
            raise ValueError(
                f"entry uses inline or dotted assignments; use an explicit [mcp_servers.{leg}] table"
            )

    result = "".join(keep)
    for leg in legacy_present:
        del servers[leg]
    if command is not None:
        if not inserted:
            if result and not result.endswith("\n"):
                result += newline
            result += "[mcp_servers.flmcp]" + newline + fields
        new = dict(old or {})
        new.pop("url", None)
        new.update(entry)
        data.setdefault("mcp_servers", {})[_SERVER_NAME] = new
    else:
        servers.pop(_SERVER_NAME, None)
    verified = loads(result)
    if not servers and "mcp_servers" not in verified and command is None:
        data.pop("mcp_servers", None)
    if verified != data:
        raise ValueError("could not isolate the flmcp table")
    return ("\ufeff" if has_text_bom else "") + result


def update(path: Path, command: str | None, args: list[str]) -> str | None:
    if command is None and not path.exists():
        return None
    try:
        original = path.read_bytes() if path.exists() else b""
        has_bom = original.startswith(_UTF8_BOM)
        source_text = original.decode("utf-8-sig")
        loads = _loads()
        removed_names: list[str] = []
        if command is None and source_text:
            pre = loads(source_text)
            pre_servers = pre.get("mcp_servers", {})
            if isinstance(pre_servers, dict):
                removed_names = [n for n in (_SERVER_NAME, *_LEGACY_SERVER_NAMES) if n in pre_servers]
        edited = _edit(source_text, command, args, loads)
        encoded = (_UTF8_BOM if has_bom else b"") + edited.encode("utf-8")
    except (ValueError, TypeError, IndexError, OSError, ImportError) as exc:
        return f"Codex: skipped {path} ({exc})"
    if command is None and original == encoded:
        return None
    if original != encoded:
        path.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as stream:
            staged = Path(stream.name)
        try:
            staged.write_bytes(encoded)
            if path.exists():
                if path.read_bytes() != original:
                    return "Codex: config changed during update; retry"
                backup = path.with_name(path.name + ".flmcp.bak")
                if not backup.is_symlink() and not backup.exists():
                    shutil.copy2(path, backup)
                shutil.copymode(path, staged)
            os.replace(staged, path)
        finally:
            staged.unlink(missing_ok=True)
    if command is not None:
        return f"Codex: registered {_SERVER_NAME} in {path}"
    label = ", ".join(removed_names) if removed_names else _SERVER_NAME
    return f"Codex: removed {label} in {path}"
