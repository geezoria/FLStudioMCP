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


def _edit(source, command, args, loads):
    data = loads(source)
    servers = data.get("mcp_servers", {})
    if not isinstance(servers, dict):
        raise ValueError("mcp_servers is not a table")
    old = servers.get("flmcp")
    if old is None and command is None:
        return source
    if old is not None and not isinstance(old, dict):
        raise ValueError("mcp_servers.flmcp is not a table")
    newline = "\r\n" if "\r\n" in source else "\n"
    entry = {"command": command, "args": args}
    fields = newline.join(k + " = " + json.dumps(v, ensure_ascii=False)
                          for k, v in entry.items()) + newline
    target = ["mcp_servers", "flmcp"]
    table = []
    keep = []
    seen = inserted = False
    statement = ""
    for line in source.splitlines(keepends=True):
        statement += line
        try:
            parsed = loads(statement)
        except ValueError:
            continue  # multiline value; the complete source was validated above
        header = statement.lstrip().startswith("[")
        if header:
            table = _table(statement, loads)
            seen |= table[:2] == target
        if table[:2] != target or not statement.strip() or statement.lstrip().startswith("#"):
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
    if old is not None and not seen:
        raise ValueError("entry uses inline or dotted assignments; use an explicit [mcp_servers.flmcp] table")
    result = "".join(keep)
    if command is not None:
        if not inserted:
            if result and not result.endswith("\n"):
                result += newline
            result += "[mcp_servers.flmcp]" + newline + fields
        new = dict(old or {})
        new.pop("url", None)
        new.update(entry)
        data.setdefault("mcp_servers", {})["flmcp"] = new
    else:
        del servers["flmcp"]
    verified = loads(result)
    if not servers and "mcp_servers" not in verified and command is None:
        data.pop("mcp_servers", None)
    if verified != data:
        raise ValueError("could not isolate the flmcp table")
    return result


def update(path: Path, command: str | None, args: list[str]) -> str | None:
    if command is None and not path.exists():
        return None
    try:
        original = path.read_bytes() if path.exists() else b""
        encoded = _edit(original.decode("utf-8"), command, args, _loads()).encode("utf-8")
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
                if not backup.exists():
                    shutil.copy2(path, backup)
                shutil.copymode(path, staged)
            os.replace(staged, path)
        finally:
            staged.unlink(missing_ok=True)
    action = "registered" if command is not None else "removed"
    return f"Codex: {action} flmcp in {path}"
