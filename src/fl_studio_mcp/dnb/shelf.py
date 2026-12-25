"""Tracks on disk: every one has a folder of its own, `<title>/<title>.json`."""

from __future__ import annotations

import json
import re
from collections.abc import Mapping
from itertools import count
from pathlib import Path
from typing import Any

from .. import paths
from ..voice_to_midi import ensure_audio_deps


def default_folder() -> Path:
    """Next to the user's other projects, so FL's browser lists the tracks."""
    return paths.user_data_dir() / "FL Studio" / "Projects" / "fLMCP DnB"


def missing_packages(*, mic: bool = False) -> str | None:
    """What to install when the packages the sound engine runs on aren't there. It does without librosa, which takes seconds to load."""
    return ensure_audio_deps(mic, ("numpy", "scipy", "soundfile"))


_WIN_RESERVED = frozenset({
    "CON", "PRN", "AUX", "NUL",
    *(f"COM{i}" for i in range(1, 10)),
    *(f"LPT{i}" for i in range(1, 10)),
})


def folder_name(title: str) -> str:
    """A title as a safe file name."""
    name = re.sub(r"[^\w\- ]+", "", title).strip(" .")[:60].strip(" .") or "Untitled"
    return f"{name}_" if name.upper() in _WIN_RESERVED else name


def text_of(spec: Mapping[str, Any]) -> str:
    return json.dumps(spec, indent=1, ensure_ascii=False, allow_nan=False)


def read(path: Path) -> dict[str, Any]:
    try:
        exists = path.is_file()
    except OSError as exc:
        raise ValueError(f"cannot read {path.name}: {exc}") from None
    if not exists:
        raise ValueError(f"there is no file {path}")
    try:
        spec = json.loads(path.read_text(encoding="utf-8"))
    except ValueError as exc:
        raise ValueError(f"{path.name} is not valid JSON: {exc}") from None
    except OSError as exc:
        raise ValueError(f"cannot read {path.name}: {exc}") from None
    if not isinstance(spec, dict):
        raise ValueError(f"{path.name} holds no track spec")
    return spec


def place(spec: Mapping[str, Any], folder: Path) -> Path:
    """The file of a track in `folder`."""
    name = folder_name(str(spec.get("title") or "Untitled"))
    return folder / name / f"{name}.json"


def settle(spec: dict[str, Any], folder: Path) -> Path:
    """`place`, but if another track has that file, `spec` gets a numbered title."""
    name = place(spec, folder).stem
    for turn in count(1):
        if turn == 1:
            stem = name
        else:
            suffix = f" {turn}"
            base = name[:60 - len(suffix)].strip(" .") or "Untitled"
            stem = f"{base}{suffix}"
        path = folder / stem / f"{stem}.json"
        if stem != name:
            spec["title"] = stem
        if not path.exists():
            return path
        if path.is_file():
            try:
                if path.read_text(encoding="utf-8", errors="replace") == text_of(spec):
                    return path
            except OSError:
                continue
    raise AssertionError


def tracks(folder: Path) -> list[dict[str, Any]]:
    """The tracks of a folder, the one touched last first."""
    out = []
    for path in folder.glob("*/*.json") if folder.is_dir() else ():
        if path.stem != path.parent.name:
            continue
        try:
            spec = read(path)
            at = path.stat().st_mtime
        except (OSError, ValueError):
            continue
        if isinstance(spec.get("sections"), list):
            out.append({"name": path.stem, "key": spec.get("key"), "bpm": spec.get("bpm"), "at": round(at)})
    return sorted(out, key=lambda track: -track["at"])
