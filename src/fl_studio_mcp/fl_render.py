"""Render a saved project using Image-Line's command-line export interface."""

from __future__ import annotations

import math
import os
from pathlib import Path
import struct
import subprocess
import sys
import tempfile
import time

from . import paths
from .cli import fl_instance_count

_DARWIN_POLL_SEC = 0.25
_DARWIN_STABLE_SEC = 2.5


def executable() -> Path | None:
    override = os.environ.get("FLMCP_FL_BINARY")
    if override:
        candidate = Path(override).expanduser()
        return candidate if candidate.is_file() else None
    if sys.platform == "win32":
        root = paths.fl_install_dir()
        candidates = [root / "FL64.exe"] if root else []
        found = list((Path(os.environ.get("ProgramFiles", "C:/Program Files")) /
                      "Image-Line").glob("FL Studio */FL64.exe"))
        found.sort(key=lambda p: paths.fl_version_sort_key(p.parent.name), reverse=True)
        candidates += found
    elif sys.platform == "darwin":
        candidates = []
        for apps in (Path("/Applications"), Path.home() / "Applications"):
            if apps.is_dir():
                candidates.extend(apps.glob("FL Studio*.app/Contents/MacOS/OsxFL"))
        candidates.sort(key=lambda p: paths.fl_version_sort_key(p.parents[2].name), reverse=True)
    else:
        candidates = []
    return next((p for p in candidates if p.is_file()), None)


def _pid_holds_file_open(pid: int, target: Path) -> bool | None:
    """Return True if `pid` has `target` open (via `lsof`), False if not, or None if unavailable."""
    try:
        res = subprocess.run(
            ["lsof", "-Fn", "-p", str(pid)],
            capture_output=True,
            text=True,
            timeout=2.0,
            check=False,
        )
    except (OSError, subprocess.TimeoutExpired):
        return None
    if res.returncode != 0:
        return None
    want = str(target.resolve())
    for line in res.stdout.splitlines():
        if line.startswith("n"):
            p = line[1:].strip()
            if p == want or (p and Path(p).name == target.name and want.endswith(p)):
                return True
    return False


def _output_looks_complete(path: Path, fmt: str) -> bool:
    """Verify the rendered file has a plausible complete header/EOS marker for its format."""
    try:
        st = path.stat()
    except OSError:
        return False
    size = st.st_size
    if size <= 0:
        return False
    try:
        with path.open("rb") as fh:
            head = fh.read(42)
            tail_start = max(0, size - 65536)
            fh.seek(tail_start)
            tail = fh.read(65536)
    except OSError:
        return False
    if fmt == "wav":
        if len(head) < 12 or head[:4] != b"RIFF" or head[8:12] != b"WAVE" or size <= 44:
            return False
        riff_size = struct.unpack_from("<I", head, 4)[0]
        return riff_size > 36 and abs((riff_size + 8) - size) <= 8
    if fmt == "flac":
        if len(head) < 26 or head[:4] != b"fLaC" or size <= 64:
            return False
        # STREAMINFO block starts at byte 4 (4-byte header + 34-byte body); total_samples is low 36 bits of bytes 21..25.
        if (head[4] & 0x7F) == 0:
            total_samples = ((head[21] & 0x0F) << 32) | int.from_bytes(head[22:26], "big")
            return total_samples > 0
        return True
    if fmt == "ogg":
        if head[:4] != b"OggS" or size <= 64:
            return False
        idx = tail.rfind(b"OggS")
        return idx >= 0 and idx + 6 <= len(tail) and bool(tail[idx + 5] & 0x04)
    # MP3: look for ID3 header or MPEG frame sync (0xFF 0xE0 mask).
    return size > 128 and (head[:3] == b"ID3" or (len(head) >= 2 and head[0] == 0xFF and (head[1] & 0xE0) == 0xE0))


def _run_darwin_render(
    args: list[str],
    *,
    cwd: Path,
    timeout_sec: float,
    rendered: Path,
    fmt: str,
) -> tuple[int, str | None]:
    """Run macOS `OsxFL` CLI export, terminating cleanly if `OsxFL` stays open after finishing export."""
    proc = subprocess.Popen(
        args,
        cwd=cwd,
        stdin=subprocess.DEVNULL,
        stdout=subprocess.DEVNULL,
    )
    deadline = time.monotonic() + timeout_sec
    last_sig: tuple[int, int] | None = None
    stable_since: float | None = None

    try:
        while True:
            rc = proc.poll()
            if rc is not None:
                return rc, None
            now = time.monotonic()
            if rendered.is_file():
                try:
                    st = rendered.stat()
                    sig = (st.st_size, st.st_mtime_ns)
                except OSError:
                    sig = None
                if sig is not None and sig[0] > 0:
                    if sig == last_sig:
                        if stable_since is not None and (now - stable_since) >= _DARWIN_STABLE_SEC:
                            pid = getattr(proc, "pid", None)
                            still_open = (
                                _pid_holds_file_open(pid, rendered)
                                if isinstance(pid, int) and pid > 0
                                else None
                            )
                            if still_open is not True and _output_looks_complete(rendered, fmt):
                                rc_now = proc.poll()
                                if rc_now is not None:
                                    return rc_now, None
                                proc.terminate()
                                try:
                                    proc.wait(timeout=5.0)
                                except subprocess.TimeoutExpired:
                                    proc.kill()
                                    proc.wait(timeout=3.0)
                                return 0, "OsxFL stayed open after finishing the export and was terminated cleanly."
                    else:
                        last_sig = sig
                        stable_since = now
            if now >= deadline:
                proc.terminate()
                try:
                    proc.wait(timeout=3.0)
                except subprocess.TimeoutExpired:
                    proc.kill()
                    proc.wait(timeout=3.0)
                raise subprocess.TimeoutExpired(args, timeout_sec)
            time.sleep(min(_DARWIN_POLL_SEC, max(0.01, deadline - now)))
    except BaseException:
        if proc.poll() is None:
            proc.kill()
            try:
                proc.wait(timeout=2.0)
            except subprocess.TimeoutExpired:
                pass
        raise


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
    note: str | None = None
    with tempfile.TemporaryDirectory(dir=target.parent, prefix=".flmcp-render-") as tmp:
        rendered = Path(tmp) / ("mix." + format)
        args = [str(binary), flag + "Rmix", flag + "E" + format, flag + "O" + tmp, str(project)]
        try:
            if sys.platform == "darwin":
                returncode, note = _run_darwin_render(
                    args, cwd=project.parent, timeout_sec=timeout_sec, rendered=rendered, fmt=format
                )
            else:
                result = subprocess.run(args, cwd=project.parent, timeout=timeout_sec, check=False,
                                        stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL)
                returncode = result.returncode
        except subprocess.TimeoutExpired:
            return {"ok": False, "error": "Render timed out", "hint": "Check missing plugins or increase timeout_sec."}
        except OSError as exc:
            return {"ok": False, "error": str(exc), "hint": "Check executable path and permissions."}
        if returncode or not rendered.is_file() or not rendered.stat().st_size:
            return {"ok": False, "error": "FL did not complete the requested export", "exit_code": returncode,
                    "hint": "Check FL licensing, project media, plugins and render settings."}
        os.replace(rendered, target)
    out = {"ok": True, "output_path": str(target), "bytes": target.stat().st_size, "format": format,
           "exit_code": returncode}
    if note:
        out["note"] = note
    return out
