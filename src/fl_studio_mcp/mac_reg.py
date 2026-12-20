"""Read and safely update FL Studio's macOS registry mirror (`~/Library/Preferences/Image-Line/reg.xml`).

FL Studio on macOS stores its settings in an XML mirror of Windows' HKCU registry
tree (`<XMLReg><Key Name="Key1"><Key Name="HKEY_CURRENT_USER"><Key Name="Software">
<Key Name="Image-Line">...`), using `<Value Name="..." Type="2">text</Value>` for
REG_SZ strings and `Type="1"` for REG_DWORD integers.

All writes create a one-time `.flmcp.bak` backup and publish atomically.
"""

from __future__ import annotations

import os
import re
import shutil
import tempfile
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Any

from . import paths

SCRIPT_CONTROLLER_TYPE = "-3"
_FL_KEY_RE = re.compile(r"^FL Studio (\d+)$")


def reg_xml_path() -> Path:
    override = os.environ.get("FLMCP_MAC_REG_XML")
    if override:
        return Path(os.path.expandvars(override)).expanduser()
    return Path.home() / "Library" / "Preferences" / "Image-Line" / "reg.xml"


def _find_child_key(parent: ET.Element, name: str) -> ET.Element | None:
    want = name.casefold()
    for child in parent:
        if child.tag == "Key" and (child.attrib.get("Name") or "").casefold() == want:
            return child
    return None


def _ensure_child_key(parent: ET.Element, name: str) -> ET.Element:
    found = _find_child_key(parent, name)
    if found is not None:
        return found
    elem = ET.SubElement(parent, "Key", {"Name": name})
    return elem


def _get_values(key_elem: ET.Element) -> dict[str, str]:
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


def _set_string_value(key_elem: ET.Element, name: str, value: str) -> None:
    want = name.casefold()
    for child in key_elem:
        if child.tag == "Value" and (child.attrib.get("Name") or "").casefold() == want:
            child.attrib["Name"] = name
            child.attrib["Type"] = "2"
            child.attrib.pop("Value", None)
            child.text = value
            return
    elem = ET.SubElement(key_elem, "Value", {"Name": name, "Type": "2"})
    elem.text = value


def _find_image_line_node(root: ET.Element) -> ET.Element | None:
    hkcu = None
    for elem in root.iter("Key"):
        if (elem.attrib.get("Name") or "").casefold() == "hkey_current_user":
            hkcu = elem
            break
    if hkcu is None:
        return None
    sw = _find_child_key(hkcu, "Software")
    if sw is None:
        return None
    return _find_child_key(sw, "Image-Line")


def _fl_version_nodes(il_node: ET.Element) -> list[tuple[int, str, ET.Element]]:
    found: list[tuple[int, str, ET.Element]] = []
    for child in il_node:
        if child.tag != "Key":
            continue
        name = child.attrib.get("Name") or ""
        m = _FL_KEY_RE.fullmatch(name)
        if m:
            found.append((int(m.group(1)), name, child))
    found.sort(key=lambda item: paths.fl_version_sort_key(item[1]), reverse=True)
    return found


def fl_midi_inputs_mac(reg_path: Path | None = None) -> list[dict[str, Any]]:
    """Read MIDI input controller assignments from macOS `reg.xml` in the same row shape as Windows."""
    path = reg_path or reg_xml_path()
    if not path.is_file():
        return []
    try:
        tree = ET.parse(path)
    except (OSError, ET.ParseError):
        return []
    il_node = _find_image_line_node(tree.getroot())
    if il_node is None:
        return []

    rows: list[dict[str, Any]] = []
    for _ver, fl_name, fl_node in _fl_version_nodes(il_node):
        devices = _find_child_key(fl_node, "Devices")
        midi_in = _find_child_key(devices, "MIDI input") if devices is not None else None
        if midi_in is None:
            continue
        for port_node in midi_in:
            if port_node.tag != "Key":
                continue
            port_name = port_node.attrib.get("Name") or ""
            if not port_name:
                continue
            rows.append({"fl": fl_name, "port": port_name, **_get_values(port_node)})
    return rows


def enable_fl_controller_mac(
    port: str = "fLMCP",
    folder: str = "fLMCP Bridge",
    reg_path: Path | None = None,
) -> list[str]:
    """Assign `fLMCP Bridge` to MIDI input `port` across every FL Studio version in macOS `reg.xml`.

    FL rewrites `reg.xml` on exit, so call only while FL Studio is closed.
    Creates a one-time `reg.xml.flmcp.bak` backup and writes atomically.
    """
    path = reg_path or reg_xml_path()
    if not path.is_file():
        return []
    try:
        tree = ET.parse(path)
    except (OSError, ET.ParseError):
        return []
    root = tree.getroot()
    il_node = _find_image_line_node(root)
    if il_node is None:
        return []
    fl_nodes = _fl_version_nodes(il_node)
    if not fl_nodes:
        return []

    changed: list[str] = []
    for _ver, fl_name, fl_node in fl_nodes:
        gen = _ensure_child_key(fl_node, "General")
        _set_string_value(gen, "Enable MIDI input", "1")
        devices = _ensure_child_key(fl_node, "Devices")
        midi_in = _ensure_child_key(devices, "MIDI input")
        port_node = _ensure_child_key(midi_in, port)
        _set_string_value(port_node, "Type", SCRIPT_CONTROLLER_TYPE)
        _set_string_value(port_node, "ScriptFolder", folder)
        _set_string_value(port_node, "Enabled", "1")
        changed.append(f"{fl_name}/Devices/MIDI input/{port}")

    target = path.resolve()
    raw_orig = target.read_bytes()
    has_bom = raw_orig.startswith(b"\xef\xbb\xbf")
    orig_mode = target.stat().st_mode & 0o7777

    backup = target.with_name(target.name + ".flmcp.bak")
    if not backup.exists():
        shutil.copy2(target, backup)

    if hasattr(ET, "indent"):
        ET.indent(tree, space="  ")
    body = ET.tostring(root, encoding="utf-8", xml_declaration=False)
    header = (b"\xef\xbb\xbf" if has_bom else b"") + b'<?xml version="1.0" encoding="UTF-8"?>\n'
    xml_bytes = header + body + b"\n"
    fd, tmp_name = tempfile.mkstemp(prefix=".flmcp-reg-", suffix=".xml", dir=str(target.parent))
    try:
        with os.fdopen(fd, "wb") as fh:
            fh.write(xml_bytes)
            fh.flush()
            os.fsync(fh.fileno())
        try:
            os.chmod(tmp_name, orig_mode)
        except OSError:
            pass
        os.replace(tmp_name, target)
    except Exception:
        try:
            os.unlink(tmp_name)
        except OSError:
            pass
        raise
    return changed
