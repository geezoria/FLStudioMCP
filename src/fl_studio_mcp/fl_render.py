"""Render a saved project using Image-Line's command-line export interface."""

from __future__ import annotations

import math
import os
from pathlib import Path
import subprocess
import sys
import tempfile

from . import paths
from .cli import fl_instance_count


def executable() -> Path | None:
    override = os.environ.get("FLMCP_FL_BINARY")
    if override:
        candidate = Path(override).expanduser()
        return candidate if candidate.is_file() else None
    if sys.platform == "win32":
        root = paths.fl_install_dir()
        candidates = [root / "FL64.exe"] if root else []
        candidates += sorted((Path(os.environ.get("ProgramFiles", "C:/Program Files")) /
                              "Image-Line").glob("FL Studio */FL64.exe"), reverse=True)
    elif sys.platform == "darwin":
        candidates = sorted(Path("/Applications").glob("FL Studio*.app/Contents/MacOS/OsxFL"), reverse=True)
    else:
        candidates = []
    return next((p for p in candidates if p.is_file()), None)


def render(flp_path, output_path=None, format="wav", mode="song", split_mixer_tracks=False,
           timeout_sec=180.0):
    project = Path(flp_path).expanduser().resolve() if flp_path else None
    if project is None or project.suffix.lower() != ".flp" or not project.is_file():
        return {"ok": False, "error": "Saved .flp project not found", "hint": "Save the project and pass its flp_path."}
    if mode != "song" or split_mixer_tracks:
        return {"ok": False, "error": "The FL CLI has no documented pattern or split-track switch.",
                "hint": "Use FL's export dialog for pattern-only audio or separate mixer stems."}
    if format not in {"wav", "mp3", "flac", "ogg"} or not math.isfinite(timeout_sec) or timeout_sec <= 0:
        raise ValueError("Choose wav, mp3, flac or ogg and a positive finite timeout_sec")
    target = Path(output_path).expanduser().resolve() if output_path else project.with_suffix("." + format)
    if target.suffix.lower() != "." + format:
        raise ValueError("output_path extension must match format")
    binary = executable()
    if not binary:
        return {"ok": False, "error": "FL Studio executable not found",
                "hint": "Set FLMCP_FL_BINARY to FL64.exe or the macOS OsxFL executable."}
    if fl_instance_count():
        return {"ok": False, "error": "FL Studio is already running",
                "hint": "Save and close the interactive instance before rendering. FL can exit 0 without exporting."}
    target.parent.mkdir(parents=True, exist_ok=True)
    flag = "-" if sys.platform == "darwin" else "/"
    # A unique empty destination prevents confusing stale or partial audio with success.
    with tempfile.TemporaryDirectory(dir=target.parent, prefix=".flmcp-render-") as tmp:
        rendered = Path(tmp) / ("mix." + format)
        args = [str(binary), flag + "Rmix", flag + "E" + format, flag + "O" + tmp, str(project)]
        try:
            result = subprocess.run(args, cwd=project.parent, timeout=timeout_sec, check=False,
                                    stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL)
        except subprocess.TimeoutExpired:
            return {"ok": False, "error": "Render timed out", "hint": "Check missing plugins or increase timeout_sec."}
        except OSError as exc:
            return {"ok": False, "error": str(exc), "hint": "Check executable path and permissions."}
        if result.returncode or not rendered.is_file() or not rendered.stat().st_size:
            return {"ok": False, "error": "FL did not complete the requested export", "exit_code": result.returncode,
                    "hint": "Check FL licensing, project media, plugins and render settings."}
        os.replace(rendered, target)
    return {"ok": True, "output_path": str(target), "bytes": target.stat().st_size, "format": format,
            "exit_code": result.returncode}
