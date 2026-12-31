"""Render a saved project using Image-Line's command-line export interface.

Switches (Image-Line manual, "Command line export options"; `-` instead of `/` on macOS):

    /R[name]    render the project; `name` (extension ignored) is the output file name
    /E<exts>    output formats, comma separated, e.g. /Ewav,mp3,flac,ogg
    /O<folder>  destination folder
    /Z<file>    export the project and the media it uses to a zip file (a separate run)

FL only exports while no interactive FL instance is running: otherwise the new
process hands its arguments to the running one and exits 0 without writing audio.
`render(..., wait_for_fl_close_sec=...)` queues the render until the user closes FL.
"""

from __future__ import annotations

import copy
import inspect
import logging
import math
import os
import re
import shutil
import signal
from collections import deque
from dataclasses import dataclass, field
from pathlib import Path
import struct
import subprocess
import sys
import tempfile
import threading
import time
import uuid
import zipfile
from typing import Any, Callable, Sequence

from . import fl_windows, paths
from .cli import AUDIO_EXTRA_HINT, fl_instance_count as _cli_fl_instance_count

fl_instance_count = _cli_fl_instance_count


def _check_fl_instance_count(*, fresh: bool = False) -> int:
    if fresh and fl_instance_count is _cli_fl_instance_count:
        return int(_cli_fl_instance_count(fresh=True))
    return int(fl_instance_count())

log = logging.getLogger(__name__)

RENDER_FORMATS = ("wav", "mp3", "flac", "ogg")
ProgressCallback = Callable[[float, str], None]

_DARWIN_POLL_SEC = 0.25
_DARWIN_STABLE_SEC = 2.5
_DARWIN_PARTIAL_GRACE_SEC = 5.0
_PROC_POLL_SEC = 0.1
_WAIT_POLL_SEC = 1.0
# How often a render looks for a message box that keeps FL from finishing.
_MESSAGE_POLL_SEC = 2.0
# FL writes its settings and releases files for a moment after its window closes.
_POST_CLOSE_GRACE_SEC = 2.0
# Lossless first: a lossy decode shifts true peak and band levels slightly.
_LOUDNESS_PREFERENCE = ("wav", "flac", "ogg", "mp3")
_LIVE_RENDER_ALTERNATIVE = {
    "tool": "mixer_bounce_stems",
    "hint": (
        "Keep FL Studio open and use mixer_bounce_stems (or mixer_listen) "
        "for real-time FL-only loopback capture without closing FL."
    ),
}


class RenderCancelled(Exception):
    """Raised inside the runners when `cancel_event` is set; `render` turns it into a result."""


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
    if fmt == "zip":
        return zipfile.is_zipfile(path)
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


# ---------------------------------------------------------------------------
# Process helpers
# ---------------------------------------------------------------------------

def _progress(cb: ProgressCallback | None, fraction: float, stage: str) -> None:
    if cb is None:
        return
    try:
        cb(fraction, stage)
    except Exception:  # noqa: BLE001 - a broken observer must not break the render
        log.exception("render progress callback failed at stage %s", stage)


def _cancelled(cancel_event: threading.Event | None) -> bool:
    return cancel_event is not None and cancel_event.is_set()


def _sleep(seconds: float, cancel_event: threading.Event | None) -> None:
    """Sleep, waking early when `cancel_event` is set."""
    seconds = max(0.0, seconds)
    if cancel_event is not None:
        cancel_event.wait(seconds)
    else:
        time.sleep(seconds)


def _taskkill_tree(pid: int, *, force: bool = True) -> bool:
    """Ask Windows `taskkill` to close or kill `pid` and its child tree (e.g. `ilbridge.exe`)."""
    cmd = ["taskkill", "/T"]
    if force:
        cmd.append("/F")
    cmd += ["/PID", str(pid)]
    try:
        res = subprocess.run(
            cmd,
            stdin=subprocess.DEVNULL,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            timeout=5.0,
            check=False,
        )
        return res.returncode == 0
    except (OSError, subprocess.TimeoutExpired):
        return False


def _stop_process(proc: Any, grace_sec: float = 5.0) -> None:
    """Terminate `proc` (process group on POSIX, tree on Windows), then force-kill if it lingers."""
    if proc.poll() is not None:
        return
    pid = getattr(proc, "pid", None)
    has_pid = isinstance(pid, int) and pid > 0
    if sys.platform != "win32":
        signaled = False
        if has_pid and hasattr(os, "killpg"):
            try:
                os.killpg(pid, getattr(signal, "SIGTERM", 15))
                signaled = True
            except OSError:
                signaled = False
        if not signaled:
            try:
                proc.terminate()
            except OSError:
                log.debug("failed to terminate render process %s", pid, exc_info=True)
        try:
            proc.wait(timeout=grace_sec)
            return
        except subprocess.TimeoutExpired:
            log.debug("render process %s did not exit within %.1fs grace period", pid, grace_sec, exc_info=True)
        killed = False
        if has_pid and hasattr(os, "killpg"):
            try:
                os.killpg(pid, getattr(signal, "SIGKILL", 9))
                killed = True
            except OSError:
                killed = False
        if not killed:
            try:
                proc.kill()
            except OSError:
                log.debug("failed to kill render process %s", pid, exc_info=True)
        try:
            proc.wait(timeout=3.0)
        except (subprocess.TimeoutExpired, OSError):
            log.debug("render process %s did not finish exiting after kill", pid, exc_info=True)
        return

    # Windows: prefer tree termination so child processes (e.g. ilbridge.exe) are not orphaned.
    if has_pid:
        if not _taskkill_tree(pid, force=False):
            if not _taskkill_tree(pid, force=True):
                try:
                    proc.terminate()
                except OSError:
                    log.debug("failed to terminate Windows render process %s", pid, exc_info=True)
    else:
        try:
            proc.terminate()
        except OSError:
            log.debug("failed to terminate Windows render process", exc_info=True)
    try:
        proc.wait(timeout=grace_sec)
    except subprocess.TimeoutExpired:
        if has_pid:
            _taskkill_tree(pid, force=True)
        if proc.poll() is None:
            try:
                proc.kill()
            except OSError:
                log.debug("failed to kill Windows render process %s", pid, exc_info=True)
        try:
            proc.wait(timeout=3.0)
        except (subprocess.TimeoutExpired, OSError):
            log.debug("Windows render process %s did not finish exiting after kill", pid, exc_info=True)


def _popen_kwargs(cwd: Path) -> dict[str, Any]:
    kwargs: dict[str, Any] = {
        "cwd": cwd,
        "stdin": subprocess.DEVNULL,
        "stdout": subprocess.DEVNULL,
    }
    if sys.platform != "win32":
        kwargs["start_new_session"] = True
    return kwargs


def _run_to_end(
    args: list[str],
    *,
    cwd: Path,
    timeout_sec: float,
    cancel_event: threading.Event | None,
) -> tuple[int, str | None]:
    """Run the FL CLI to its end. Returns (exit code, note).

    A set `cancel_event` stops the process. A command-line FL still opens message
    boxes, for example when a MIDI port is busy, and waits for an answer even
    when the audio is already written. Nobody can give one, so they are closed
    and named in the note.
    """
    proc = subprocess.Popen(args, **_popen_kwargs(cwd))
    pid = getattr(proc, "pid", None)
    deadline = time.monotonic() + timeout_sec
    next_look = time.monotonic() + _MESSAGE_POLL_SEC
    closed: list[str] = []
    try:
        while True:
            rc = proc.poll()
            if rc is not None:
                return rc, _message_note(closed)
            if _cancelled(cancel_event):
                _stop_process(proc)
                raise RenderCancelled()
            now = time.monotonic()
            if now >= deadline:
                _stop_process(proc, grace_sec=3.0)
                raise subprocess.TimeoutExpired(args, timeout_sec)
            if pid is not None and now >= next_look:
                next_look = now + _MESSAGE_POLL_SEC
                closed += [title for title in fl_windows.close_message_boxes(pid) if title not in closed]
            _sleep(min(_PROC_POLL_SEC, deadline - now), cancel_event)
    except BaseException:
        if proc.poll() is None:
            _stop_process(proc, grace_sec=1.0)
        raise


def _crashed(returncode: int) -> bool:
    """Whether Windows ended the process, for example with 0xC0000005 (access violation)."""
    return returncode & 0xF0000000 == 0xC0000000


def _message_note(titles: Sequence[str]) -> str | None:
    if not titles:
        return None
    named = ", ".join(f'"{title}"' for title in titles)
    return f"FL showed a message during the render ({named}); it was closed so FL could finish."


def _present_signatures(expected: Sequence[tuple[Path, str]]) -> dict[int, tuple[int, int]]:
    """Map index -> (size, mtime_ns) for every expected file that exists and is non-empty."""
    present: dict[int, tuple[int, int]] = {}
    for idx, (path, _fmt) in enumerate(expected):
        try:
            st = path.stat()
        except OSError:
            continue
        if st.st_size > 0:
            present[idx] = (st.st_size, st.st_mtime_ns)
    return present


def _files_signature(expected: Sequence[tuple[Path, str]]) -> tuple[tuple[int, int], ...] | None:
    """(size, mtime) of every expected file, or None while any is missing or empty."""
    present = _present_signatures(expected)
    if len(present) != len(expected):
        return None
    return tuple(present[i] for i in range(len(expected)))


def _run_darwin_render(
    args: list[str],
    *,
    cwd: Path,
    timeout_sec: float,
    rendered: Path,
    fmt: str,
    also_expect: Sequence[tuple[Path, str]] = (),
    cancel_event: threading.Event | None = None,
) -> tuple[int, str | None]:
    """Run macOS `OsxFL` CLI export, terminating cleanly if `OsxFL` stays open after finishing export.

    When every file in `rendered` + `also_expect` exists, stops changing for
    `_DARWIN_STABLE_SEC`, is not held open by OsxFL and looks complete, a lingering
    OsxFL is terminated cleanly. For multi-format runs where OsxFL writes a subset
    of formats and stops without writing the rest, a lingering OsxFL is terminated
    after `_DARWIN_PARTIAL_GRACE_SEC` of stability so `render()` can fall back to
    rendering missing formats individually instead of timing out.
    """
    expected = [(rendered, fmt), *also_expect]
    proc = subprocess.Popen(args, **_popen_kwargs(cwd))
    deadline = time.monotonic() + timeout_sec
    last_sig: tuple[tuple[int, int], ...] | None = None
    stable_since: float | None = None
    partial_sig: tuple[tuple[int, int, int], ...] | None = None
    partial_since: float | None = None

    try:
        while True:
            rc = proc.poll()
            if rc is not None:
                return rc, None
            if _cancelled(cancel_event):
                _stop_process(proc)
                raise RenderCancelled()
            now = time.monotonic()
            present = _present_signatures(expected)
            if len(present) == len(expected):
                partial_sig = None
                partial_since = None
                sig = tuple(present[i] for i in range(len(expected)))
                if sig == last_sig:
                    if stable_since is not None and (now - stable_since) >= _DARWIN_STABLE_SEC:
                        pid = getattr(proc, "pid", None)
                        still_open = (
                            isinstance(pid, int) and pid > 0
                            and any(_pid_holds_file_open(pid, p) is True for p, _ in expected)
                        )
                        if not still_open and all(_output_looks_complete(p, f) for p, f in expected):
                            rc_now = proc.poll()
                            if rc_now is not None:
                                return rc_now, None
                            _stop_process(proc)
                            return 0, "OsxFL stayed open after finishing the export and was terminated cleanly."
                else:
                    last_sig = sig
                    stable_since = now
            else:
                last_sig = None
                stable_since = None
                if present and len(expected) > 1:
                    psig = tuple((i, present[i][0], present[i][1]) for i in sorted(present))
                    if psig == partial_sig:
                        grace = max(_DARWIN_STABLE_SEC, _DARWIN_PARTIAL_GRACE_SEC)
                        if partial_since is not None and (now - partial_since) >= grace:
                            pid = getattr(proc, "pid", None)
                            present_files = [expected[i] for i in sorted(present)]
                            still_open = (
                                isinstance(pid, int) and pid > 0
                                and any(_pid_holds_file_open(pid, p) is True for p, _ in present_files)
                            )
                            if not still_open and all(_output_looks_complete(p, f) for p, f in present_files):
                                rc_now = proc.poll()
                                if rc_now is not None:
                                    return rc_now, None
                                _stop_process(proc)
                                return 0, "OsxFL stayed open after finishing partial formats and was terminated cleanly."
                    else:
                        partial_sig = psig
                        partial_since = now
                else:
                    partial_sig = None
                    partial_since = None
            if now >= deadline:
                _stop_process(proc, grace_sec=3.0)
                raise subprocess.TimeoutExpired(args, timeout_sec)
            _sleep(min(_DARWIN_POLL_SEC, max(0.01, deadline - now)), cancel_event)
    except BaseException:
        if proc.poll() is None:
            _stop_process(proc, grace_sec=1.0)
        raise


def _invoke(
    args: list[str],
    *,
    cwd: Path,
    timeout_sec: float,
    expected: Sequence[tuple[Path, str]],
    cancel_event: threading.Event | None,
) -> tuple[int, str | None]:
    """Run one FL CLI process on this platform. Returns (exit code, note)."""
    if sys.platform == "darwin":
        return _run_darwin_render(
            args, cwd=cwd, timeout_sec=timeout_sec, rendered=expected[0][0], fmt=expected[0][1],
            also_expect=expected[1:], cancel_event=cancel_event,
        )
    return _run_to_end(args, cwd=cwd, timeout_sec=timeout_sec, cancel_event=cancel_event)


def _wait_for_fl_close(
    wait_sec: float,
    cancel_event: threading.Event | None,
    progress_cb: ProgressCallback | None,
) -> tuple[str, float]:
    """Poll until no interactive FL runs. Returns ("closed" | "timeout" | "cancelled", seconds waited)."""
    start = time.monotonic()
    deadline = start + wait_sec
    while True:
        if _cancelled(cancel_event):
            return "cancelled", time.monotonic() - start
        if not _check_fl_instance_count(fresh=True):
            _sleep(_POST_CLOSE_GRACE_SEC, cancel_event)
            if _cancelled(cancel_event):
                return "cancelled", time.monotonic() - start
            return "closed", time.monotonic() - start
        now = time.monotonic()
        if now >= deadline:
            return "timeout", now - start
        _progress(progress_cb, 0.05, "waiting_for_fl_close")
        _sleep(min(_WAIT_POLL_SEC, deadline - now), cancel_event)


# ---------------------------------------------------------------------------
# Rendering
# ---------------------------------------------------------------------------

def _normalize_formats(format: str, formats: Sequence[str] | str | None) -> list[str]:
    items: Sequence[Any]
    if formats is None:
        items = [format]
    elif isinstance(formats, str):
        items = formats.split(",")
    else:
        items = list(formats)
    out: list[str] = []
    for item in items:
        fmt = str(item).strip().lower().lstrip(".")
        if fmt not in RENDER_FORMATS:
            raise ValueError(f"Unsupported format {item!r}: choose from {', '.join(RENDER_FORMATS)}")
        if fmt not in out:
            out.append(fmt)
    if not out:
        raise ValueError("formats must name at least one of " + ", ".join(RENDER_FORMATS))
    return out


def _output_base(project: Path, output_path: Any, fmts: Sequence[str]) -> Path:
    """Base path (no extension) for a multi-format/zip render: each output gets `.<fmt>` appended."""
    if not output_path:
        return project.with_suffix("")
    p = Path(output_path).expanduser().resolve()
    if p.is_dir():
        return p / project.stem
    suffix = p.suffix.lower().lstrip(".")
    if suffix in fmts or suffix == "zip":
        return p.with_suffix("")
    if suffix in RENDER_FORMATS:
        raise ValueError(f"output_path extension .{suffix} is not one of the requested formats")
    return p


def _cancelled_result(**extra: Any) -> dict[str, Any]:
    return {"ok": False, "cancelled": True, "error": "Render cancelled",
            "hint": "Nothing was written; files already at the destination are unchanged.", **extra}


def _snapshot_zips(directory: Path) -> dict[str, tuple[int, int]]:
    """Snapshot pre-existing `*.zip` filenames -> `(mtime_ns, size)` before launching FL `/Z`."""
    snap: dict[str, tuple[int, int]] = {}
    for cand in directory.glob("*.zip"):
        try:
            st = cand.stat()
        except OSError:
            continue
        snap[cand.name] = (st.st_mtime_ns, st.st_size)
    return snap


# Windows NTFS stamps file mtime using the coarse ~15.6 ms system clock while
# time.time_ns() uses GetSystemTimePreciseAsFileTime, so a freshly created zip
# can have st_mtime_ns slightly earlier than start_ns (and FAT/exFAT rounds to
# 2 s). Pre-existing zips are already excluded by `_snapshot_zips`.
_ZIP_MTIME_SLACK_NS = 2_000_000_000


def _find_project_zip(
    project: Path,
    start_ns: int,
    pre_zips: dict[str, tuple[int, int]] | None = None,
) -> Path | None:
    produced = project.with_suffix(".zip")
    if produced.is_file():
        return produced
    existing = pre_zips or {}
    fresh: list[tuple[int, Path]] = []
    min_mtime_ns = start_ns - _ZIP_MTIME_SLACK_NS
    for cand in project.parent.glob("*.zip"):
        if cand.name.startswith(".") or cand.name in existing:
            continue
        if not cand.stem.startswith(project.stem):
            continue
        try:
            st = cand.stat()
        except OSError:
            continue
        if st.st_mtime_ns >= min_mtime_ns:
            fresh.append((st.st_mtime_ns, cand))
    return max(fresh)[1] if fresh else None


def _unlink_with_retry(path: Path, attempts: int = 5, delay_sec: float = 0.1) -> bool:
    for attempt in range(attempts):
        try:
            path.unlink()
            return True
        except FileNotFoundError:
            return True
        except PermissionError:
            if attempt + 1 < attempts:
                time.sleep(delay_sec)
        except OSError:
            return False
    return False


def _move_to_staging(src: Path, dst: Path) -> None:
    """Move `src` to `dst`, falling back to atomic copy + unlink across drives/filesystems."""
    try:
        os.replace(src, dst)
        return
    except OSError:
        log.debug("direct os.replace %s -> %s failed; falling back to atomic copy", src, dst, exc_info=True)
    fd, tmp_name = tempfile.mkstemp(prefix=".flmcp-zip-", suffix=".tmp", dir=str(dst.parent))
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "wb") as wfh:
            with src.open("rb") as rfh:
                shutil.copyfileobj(rfh, wfh)
            wfh.flush()
            os.fsync(wfh.fileno())
        os.replace(tmp_path, dst)
    except BaseException:
        try:
            tmp_path.unlink()
        except OSError:
            log.debug("could not remove staging temp file %s", tmp_path, exc_info=True)
        raise
    _unlink_with_retry(src)


def _validate_destinations(targets: Sequence[Path]) -> None:
    """Raise before any file moves if a destination can't be written to."""
    for target in targets:
        if target.is_dir():
            raise IsADirectoryError(f"{target} is a directory, not a file")
        parent = target.parent
        if not parent.is_dir() or not os.access(parent, os.W_OK):
            raise PermissionError(f"{parent} is not a writable folder")
        if target.exists() and not os.access(target, os.W_OK):
            raise PermissionError(f"{target} is read-only")


def _publish_outputs(pairs: Sequence[tuple[Path, Path]], backup_dir: Path) -> None:
    """Move every `(staged, target)` into place, or put all targets back as they were.

    Replaced files are first moved into `backup_dir`; if any later move fails the earlier
    ones are undone, so a multi-format render never ends up half published.
    """
    _validate_destinations([target for _, target in pairs])
    backups: dict[Path, Path] = {}
    done: list[Path] = []
    try:
        for index, (staged_file, target) in enumerate(pairs):
            if target.exists():
                backup = backup_dir / f"backup-{index}{target.suffix}"
                _move_to_staging(target, backup)
                backups[target] = backup
            os.replace(staged_file, target)
            done.append(target)
    except BaseException:
        for target in reversed(done):
            if target not in backups:
                try:
                    target.unlink()
                except OSError:
                    log.warning("could not remove %s while rolling back a render", target)
        for target, backup in backups.items():
            try:
                _move_to_staging(backup, target)
            except OSError:
                log.warning("could not restore %s from %s; the old file is kept there", target, backup)
        raise


def _export_project_zip(
    binary: Path,
    project: Path,
    flag: str,
    staging: Path,
    *,
    timeout_sec: float,
    cancel_event: threading.Event | None,
    warnings: list[str] | None = None,
) -> tuple[Path | None, str | None, int]:
    """Run FL's `/Z<project>` export and move the zip into `staging`.

    FL writes the zip next to the project, so an existing `<project>.zip` is set
    aside first and put back afterwards: a failed export never destroys it.
    Returns (staged zip or None, note, exit code).
    """
    produced = project.with_suffix(".zip")
    backup: Path | None = None
    if produced.exists():
        cand_backup = produced.with_name(f".{produced.name}.flmcp-{uuid.uuid4().hex[:8]}.bak")
        os.replace(produced, cand_backup)
        backup = cand_backup
    pre_zips = _snapshot_zips(project.parent)
    start_ns = time.time_ns()
    staged_zip: Path | None = None
    note: str | None = None
    rc = 0
    restore_error: str | None = None
    try:
        rc, note = _invoke([str(binary), flag + "Z" + str(project)], cwd=project.parent,
                           timeout_sec=timeout_sec, expected=[(produced, "zip")],
                           cancel_event=cancel_event)
        found = _find_project_zip(project, start_ns, pre_zips)
        if rc == 0 and found is not None and zipfile.is_zipfile(found):
            staged = staging / "project.zip"
            _move_to_staging(found, staged)
            staged_zip = staged
    finally:
        if produced.exists():
            _unlink_with_retry(produced)
        if backup is not None and backup.exists():
            last_exc: OSError | None = None
            restored = False
            for attempt in range(5):
                try:
                    os.replace(backup, produced)
                    restored = True
                    break
                except OSError as exc:
                    last_exc = exc
                    if attempt + 1 < 5:
                        time.sleep(0.1)
            if not restored:
                restore_error = (
                    f"Could not restore pre-existing {produced} from backup {backup}: {last_exc}"
                )
                log.warning("%s", restore_error)
                if warnings is not None:
                    warnings.append(restore_error)
    if restore_error:
        note = f"{note} {restore_error}".strip() if note else restore_error
    return staged_zip, note, rc


def _analyze_loudness(outputs: dict[str, Path], valid: dict[str, bool], target_lufs: float) -> dict[str, Any]:
    fmt = next((f for f in _LOUDNESS_PREFERENCE if f in outputs and valid.get(f)), None)
    if fmt is None:
        return {"ok": False, "error": "No complete rendered file to analyze"}
    path = outputs[fmt]
    try:
        from . import loudness  # lazy: measure() needs numpy, scipy and soundfile

        report = loudness.report(str(path), target_lufs=target_lufs)
    except ImportError as exc:
        return {"ok": False, "error": f"Loudness analysis needs the [audio] extra ({exc})",
                "hint": AUDIO_EXTRA_HINT}
    except Exception as exc:  # noqa: BLE001 - the render itself succeeded
        return {"ok": False, "error": f"Loudness analysis failed: {exc}", "source_path": str(path)}
    return {"ok": True, "source_format": fmt, "source_path": str(path), **report}


def render(flp_path, output_path=None, format="wav", mode="song", split_mixer_tracks=False,
           timeout_sec=180.0, *, formats: Sequence[str] | str | None = None, export_zip: bool = False,
           analyze_loudness: bool = False, target_lufs: float = -14.0,
           cancel_event: threading.Event | None = None, progress_cb: ProgressCallback | None = None,
           wait_for_fl_close_sec: float = 0.0) -> dict[str, Any]:
    """Render `flp_path` through FL's command-line export while interactive FL is closed.

    `format` renders one file at `output_path` (default: next to the project).
    `formats` (e.g. ["wav", "mp3"]) renders several in one FL run; then
    `output_path` is a base path, a file with one of those extensions or a
    folder, and each output is `<base>.<fmt>`. `export_zip` also runs FL's
    `/Z` export of the project and its media to `<base>.zip`. Nothing at the
    destination changes unless every requested file was produced.

    `analyze_loudness` attaches `loudness.report()` of the best rendered file
    (needs the `[audio]` extra). `cancel_event` stops FL and returns
    `cancelled: True`. `progress_cb(fraction, stage)` gets the stages
    starting, waiting_for_fl_close, rendering, exporting_zip, validating,
    analyzing_loudness and done. With `wait_for_fl_close_sec > 0` a running
    interactive FL no longer fails the call: the render waits up to that many
    seconds for it to close.
    """
    _progress(progress_cb, 0.0, "starting")
    project = Path(flp_path).expanduser().resolve() if flp_path else None
    if project is None or project.suffix.lower() != ".flp" or not project.is_file():
        return {"ok": False, "error": "Saved .flp project not found", "hint": "Save the project and pass its flp_path."}
    if mode != "song" or split_mixer_tracks:
        return {"ok": False, "error": "The FL CLI has no documented pattern or split-track switch.",
                "hint": "Use FL's export dialog for pattern-only audio or separate mixer stems."}
    if isinstance(timeout_sec, bool) or not math.isfinite(timeout_sec) or timeout_sec <= 0:
        raise ValueError("Choose wav, mp3, flac or ogg and a positive finite timeout_sec")
    fmt = str(format).strip().lower().lstrip(".") if formats is None else ""
    if formats is None and fmt not in RENDER_FORMATS:
        raise ValueError("Choose wav, mp3, flac or ogg and a positive finite timeout_sec")
    if isinstance(wait_for_fl_close_sec, bool) or not math.isfinite(wait_for_fl_close_sec) or wait_for_fl_close_sec < 0:
        raise ValueError("wait_for_fl_close_sec must be a finite number >= 0")
    if analyze_loudness and (isinstance(target_lufs, bool) or not math.isfinite(target_lufs)):
        raise ValueError("target_lufs must be finite")
    fmts = _normalize_formats(fmt if formats is None else format, formats)
    multi = formats is not None or bool(export_zip)
    if multi:
        base = _output_base(project, output_path, fmts)
        targets = {f: base.with_name(base.name + "." + f) for f in fmts}
        zip_target = base.with_name(base.name + ".zip") if export_zip else None
    else:
        target = (Path(output_path).expanduser().resolve() if output_path
                  else project.with_suffix("." + fmts[0]))
        if target.suffix.lower() != "." + fmts[0]:
            raise ValueError("output_path extension must match format")
        targets = {fmts[0]: target}
        zip_target = None
    binary = executable()
    if not binary:
        return {"ok": False, "error": "FL Studio executable not found",
                "hint": "Set FLMCP_FL_BINARY to FL64.exe or the macOS OsxFL executable."}
    if _cancelled(cancel_event):
        return _cancelled_result()

    waited: float | None = None
    if _check_fl_instance_count(fresh=True):
        if wait_for_fl_close_sec <= 0:
            return {"ok": False, "error": "FL Studio is already running",
                    "hint": "Save and close the interactive instance before rendering, or pass "
                            "wait_for_fl_close_sec to queue the render until it closes. FL can "
                            "exit 0 without exporting.",
                    "live_alternative": dict(_LIVE_RENDER_ALTERNATIVE)}
        state, waited = _wait_for_fl_close(wait_for_fl_close_sec, cancel_event, progress_cb)
        if state == "cancelled":
            return _cancelled_result(waited_for_fl_sec=round(waited, 1))
        if state == "timeout":
            return {"ok": False, "error": "FL Studio is still running", "waited_for_fl_sec": round(waited, 1),
                    "hint": "Save and close FL Studio, then render again (or raise wait_for_fl_close_sec).",
                    "live_alternative": dict(_LIVE_RENDER_ALTERNATIVE)}

    primary = fmts[0]
    dest_dir = targets[primary].parent
    dest_dir.mkdir(parents=True, exist_ok=True)
    if zip_target is not None:
        zip_target.parent.mkdir(parents=True, exist_ok=True)
    try:  # fail before a long render if the result could not be saved
        _validate_destinations([*targets.values(), *([zip_target] if zip_target is not None else [])])
    except OSError as exc:
        return {"ok": False, "error": f"Cannot write the render output: {exc}",
                "hint": "Pick a writable output file path (not an existing folder)."}
    flag = "-" if sys.platform == "darwin" else "/"
    notes: list[str] = []
    warnings: list[str] = []
    deadline: float | None = None

    def _remaining_timeout(cmd: Any) -> float:
        nonlocal deadline
        if deadline is None:
            deadline = time.monotonic() + timeout_sec
            return timeout_sec
        rem = deadline - time.monotonic()
        if rem <= 0:
            raise subprocess.TimeoutExpired(cmd, timeout_sec)
        return rem

    # A unique empty destination prevents confusing stale or partial audio with success.
    # On Windows FL Studio default Project Folders (`<Song>/<Song>.flp`), `/Rmix` causes FL64
    # to ignore `/O<staging>` and leak `<parent>/mix/<stem>.wav`. On macOS `OsxFL 26.2.1`,
    # `-Rmix` performs a raw (non-boundary) substring replacement of the `.flp` stem across the
    # parent path (e.g., `test_format_normalization_sing0/norm.flp` -> `test_format_mixalization_sing0/norm.wav`,
    # or `sonic_afrobeats/afrobeats.flp` -> `sonic_mix/afrobeats.wav`) and ignores `-O<staging>`.
    # Using bare `/R` / `-R` avoids path rewriting and writes `<stem>.<ext>` cleanly in staging.
    stem_low = project.stem.casefold()
    parent_low = project.parent.name.casefold()
    is_project_folder = bool(stem_low) and (
        stem_low == parent_low
        or (sys.platform == "darwin" and stem_low in str(project.parent).casefold())
        or bool(re.search(rf"(?:^|[^a-z0-9]){re.escape(stem_low)}(?:$|[^a-z0-9])", parent_low))
    )
    render_switch = flag + "R" if is_project_folder else flag + "Rmix"
    staged_stem = project.stem if is_project_folder else "mix"
    # An FL that was just stopped can hold its file a moment longer; that must not replace the result.
    with tempfile.TemporaryDirectory(dir=dest_dir, prefix=".flmcp-render-", ignore_cleanup_errors=True) as tmp:
        staging = Path(tmp)
        staged = {f: staging / f"{staged_stem}.{f}" for f in fmts}

        def run_formats(group: list[str]) -> int:
            nonlocal crashed
            args = [str(binary), render_switch, flag + "E" + ",".join(group), flag + "O" + tmp, str(project)]
            while True:
                rem = _remaining_timeout(args)
                rc, note = _invoke(args, cwd=project.parent, timeout_sec=rem,
                                   expected=[(staged[f], f) for f in group], cancel_event=cancel_event)
                if note:
                    notes.append(note)
                if crashed or not _crashed(rc):
                    return rc
                if _cancelled(cancel_event):
                    raise RenderCancelled()
                # FL 26.2.3 sometimes crashes in FLEngine_x64.dll on a project it renders fine the next time.
                crashed = True
                notes.append("FL crashed during the render and was started again.")
                for f in group:
                    _unlink_with_retry(staged[f])

        def missing_formats() -> list[str]:
            return [f for f in fmts if not staged[f].is_file() or not staged[f].stat().st_size]

        _progress(progress_cb, 0.1, "rendering")
        crashed = False
        staged_zip: Path | None = None
        zip_rc = 0
        try:
            returncode = run_formats(fmts)
            missing = missing_formats()
            if not returncode and missing and len(fmts) > 1:
                # FL documents comma-separated /E lists; render whatever it skipped one by one.
                notes.append("FL skipped " + ", ".join(missing) + " in the combined run; rendered separately.")
                for f in missing:
                    if _cancelled(cancel_event):
                        raise RenderCancelled()
                    returncode = run_formats([f])
                    if returncode:
                        break
                missing = missing_formats()
            if export_zip and not returncode and not missing:
                _progress(progress_cb, 0.7, "exporting_zip")
                zip_rem = _remaining_timeout([str(binary), flag + "Z" + str(project)])
                staged_zip, zip_note, zip_rc = _export_project_zip(
                    binary, project, flag, staging, timeout_sec=zip_rem,
                    cancel_event=cancel_event, warnings=warnings)
                if zip_note:
                    notes.append(zip_note)
        except RenderCancelled:
            return _cancelled_result(**({"warnings": warnings} if warnings else {}))
        except subprocess.TimeoutExpired:
            out_err: dict[str, Any] = {"ok": False, "error": "Render timed out",
                                       "hint": "Check missing plugins or increase timeout_sec."}
            if notes:
                out_err["note"] = " ".join(notes)
            if warnings:
                out_err["warnings"] = warnings
            return out_err
        except OSError as exc:
            out_err = {"ok": False, "error": str(exc), "hint": "Check executable path and permissions."}
            if notes:
                out_err["note"] = " ".join(notes)
            if warnings:
                out_err["warnings"] = warnings
            return out_err
        if returncode or missing:
            failed: dict[str, Any] = {"ok": False, "error": "FL crashed twice during the render" if _crashed(returncode)
                                      else "FL did not complete the requested export",
                                      "exit_code": returncode,
                                      "hint": "Check FL licensing, project media, plugins and render settings."}
            if multi:
                failed["missing_formats"] = missing
            if notes:
                failed["note"] = " ".join(notes)
            if warnings:
                failed["warnings"] = warnings
            return failed
        if export_zip and staged_zip is None:
            zip_err: dict[str, Any] = {
                "ok": False, "error": "FL did not export the project zip", "exit_code": zip_rc,
                "hint": "Audio rendered fine but was not kept. Check the project's media paths, "
                        "or render without export_zip.",
            }
            if notes:
                zip_err["note"] = " ".join(notes)
            if warnings:
                zip_err["warnings"] = warnings
            return zip_err

        _progress(progress_cb, 0.85, "validating")
        valid = {f: _output_looks_complete(staged[f], f) for f in fmts}
        warnings.extend(f"The {f} file's header looks incomplete; check it before using it."
                        for f in fmts if not valid[f])
        if _cancelled(cancel_event):
            return _cancelled_result(**({"warnings": warnings} if warnings else {}))
        # Move everything into place only now, so a failed or cancelled render keeps older files.
        publish = [(staged[f], targets[f]) for f in fmts]
        if staged_zip is not None and zip_target is not None:
            publish.append((staged_zip, zip_target))
        try:
            _publish_outputs(publish, staging)
        except OSError as exc:
            err: dict[str, Any] = {
                "ok": False, "error": f"Could not publish the rendered files: {exc}",
                "hint": "Nothing was replaced. Fix the output path (it must be a writable file, "
                        "not a folder) and render again.",
            }
            if warnings:
                err["warnings"] = warnings
            return err

    out: dict[str, Any] = {"ok": True, "output_path": str(targets[primary]),
                           "bytes": targets[primary].stat().st_size, "format": primary,
                           "exit_code": returncode, "header_valid": valid[primary]}
    if multi:
        out["formats"] = fmts
        out["outputs"] = {f: {"path": str(targets[f]), "bytes": targets[f].stat().st_size,
                              "header_valid": valid[f]} for f in fmts}
    if zip_target is not None:
        out["zip_path"] = str(zip_target)
        out["zip_bytes"] = zip_target.stat().st_size
    if waited is not None:
        out["waited_for_fl_sec"] = round(waited, 1)
    if notes:
        out["note"] = " ".join(notes)
    if warnings:
        out["warnings"] = warnings
    if analyze_loudness:
        _progress(progress_cb, 0.9, "analyzing_loudness")
        out["loudness"] = _analyze_loudness(targets, valid, target_lufs)
    _progress(progress_cb, 1.0, "done")
    return out


# ---------------------------------------------------------------------------
# Queued renders
# ---------------------------------------------------------------------------

def render_when_closed(flp_path, output_path=None, *, wait_for_fl_close_sec: float = 1800.0,
                       **options: Any) -> dict[str, Any]:
    """`render` that waits (default up to 30 min) for interactive FL to close instead of failing.

    Blocking: run it on a worker, e.g. as a `RenderJob` or through `RenderQueue`.
    """
    return render(flp_path, output_path, wait_for_fl_close_sec=wait_for_fl_close_sec, **options)


_QUEUE_OWNED = ("cancel_event", "progress_cb")


def _check_render_options(flp_path: Any, output_path: Any, options: dict[str, Any]) -> None:
    owned = [k for k in _QUEUE_OWNED if k in options]
    if owned:
        raise ValueError(f"{', '.join(owned)} are supplied by the job runner, not the options")
    try:
        inspect.signature(render).bind(flp_path, output_path, **options)
    except TypeError as exc:
        raise ValueError(f"Invalid render options: {exc}") from None


@dataclass
class RenderJob:
    """A deferred render: call it with `(cancel_event, progress_cb)`, e.g. from a background job manager."""

    flp_path: str
    output_path: str | None = None
    options: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        _check_render_options(self.flp_path, self.output_path, self.options)

    def __call__(self, cancel_event: threading.Event | None = None,
                 progress_cb: ProgressCallback | None = None) -> dict[str, Any]:
        return render(self.flp_path, self.output_path, cancel_event=cancel_event,
                      progress_cb=progress_cb, **self.options)


class RenderQueue:
    """Run renders one after another on a daemon thread.

    One FL CLI process at a time: two FL processes share settings and the bridge
    folder. Jobs are plain dicts so status can go straight into a tool result.
    """

    def __init__(self, *, default_wait_for_fl_close_sec: float = 0.0, max_retained: int = 128) -> None:
        if (isinstance(default_wait_for_fl_close_sec, bool)
                or not math.isfinite(default_wait_for_fl_close_sec)
                or default_wait_for_fl_close_sec < 0):
            raise ValueError("default_wait_for_fl_close_sec must be a finite number >= 0")
        if isinstance(max_retained, bool) or not isinstance(max_retained, int) or max_retained < 1:
            raise ValueError("max_retained must be an integer >= 1")
        self._default_wait = default_wait_for_fl_close_sec
        self._max_retained = max_retained
        self._lock = threading.Lock()
        self._jobs: dict[str, dict[str, Any]] = {}
        self._events: dict[str, tuple[threading.Event, threading.Event]] = {}  # (cancel, done)
        self._callables: dict[str, RenderJob] = {}
        self._pending: deque[str] = deque()
        self._finished_order: deque[str] = deque()
        self._worker: threading.Thread | None = None

    def submit(self, flp_path: str, output_path: str | None = None, **options: Any) -> str:
        """Queue a render (same options as `render`) and return its job id."""
        options.setdefault("wait_for_fl_close_sec", self._default_wait)
        job = RenderJob(str(flp_path), None if output_path is None else str(output_path), dict(options))
        job_id = uuid.uuid4().hex[:12]
        with self._lock:
            self._jobs[job_id] = {"id": job_id, "state": "queued", "progress": 0.0, "stage": "queued",
                                  "flp_path": job.flp_path, "output_path": job.output_path,
                                  "submitted_at": time.time(), "result": None}
            self._events[job_id] = (threading.Event(), threading.Event())
            self._callables[job_id] = job
            self._pending.append(job_id)
            if self._worker is None:
                self._worker = threading.Thread(target=self._drain, name="flmcp-render-queue", daemon=True)
                self._worker.start()
        return job_id

    def status(self, job_id: str | None = None) -> dict[str, Any] | list[dict[str, Any]]:
        """One job's state (KeyError if unknown), or every job's, oldest first."""
        with self._lock:
            if job_id is not None:
                return copy.deepcopy(self._jobs[job_id])
            return [copy.deepcopy(j) for j in self._jobs.values()]

    def cancel(self, job_id: str) -> bool:
        """Cancel a queued or running job. False when it already finished or is unknown."""
        with self._lock:
            job = self._jobs.get(job_id)
            if job is None or job["state"] in ("done", "failed", "cancelled"):
                return False
            cancel, done = self._events[job_id]
            cancel.set()
            if job["state"] == "queued":
                self._pending.remove(job_id)
                self._finish_locked(job_id, "cancelled", _cancelled_result())
                done.set()
        return True

    def wait(self, job_id: str, timeout: float | None = None) -> dict[str, Any] | None:
        """Block until the job finishes; its result, or None on timeout."""
        with self._lock:
            _cancel, done = self._events[job_id]
        if not done.wait(timeout):
            return None
        with self._lock:
            job = self._jobs.get(job_id)
            if job is None:
                return None
            return copy.deepcopy(job["result"])

    def _finish_locked(self, job_id: str, state: str, result: dict[str, Any]) -> None:
        job = self._jobs.get(job_id)
        if job is not None:
            job.update(state=state, result=copy.deepcopy(result), finished_at=time.time())
            if state == "done":
                job.update(progress=1.0, stage="done")
        self._callables.pop(job_id, None)
        self._finished_order.append(job_id)
        while len(self._finished_order) > self._max_retained:
            old_id = self._finished_order.popleft()
            if old_id == job_id:
                continue
            self._jobs.pop(old_id, None)
            self._events.pop(old_id, None)
            self._callables.pop(old_id, None)

    def _drain(self) -> None:
        current_id: str | None = None
        current_done: threading.Event | None = None
        try:
            while True:
                with self._lock:
                    if not self._pending:
                        self._worker = None
                        return
                    job_id = self._pending.popleft()
                    self._jobs[job_id]["state"] = "running"
                    self._jobs[job_id]["started_at"] = time.time()
                    job = self._callables[job_id]
                    cancel, done = self._events[job_id]
                    current_id = job_id
                    current_done = done

                def on_progress(fraction: float, stage: str, _id: str = job_id) -> None:
                    with self._lock:
                        row = self._jobs.get(_id)
                        if row is not None:
                            row.update(progress=round(float(fraction), 3), stage=stage)

                try:
                    result = job(cancel_event=cancel, progress_cb=on_progress)
                except Exception as exc:  # noqa: BLE001 - report, keep the queue alive
                    log.exception("queued render %s failed", job_id)
                    result = {"ok": False, "error": str(exc)}
                except BaseException as exc:
                    with self._lock:
                        self._finish_locked(job_id, "failed", {"ok": False, "error": f"{type(exc).__name__}: {exc}"})
                    done.set()
                    current_id = None
                    current_done = None
                    raise
                if isinstance(result, dict) and result.get("cancelled"):
                    state = "cancelled"
                else:
                    state = "done" if isinstance(result, dict) and result.get("ok") else "failed"
                with self._lock:
                    self._finish_locked(job_id, state, result)
                done.set()
                current_id = None
                current_done = None
        finally:
            with self._lock:
                if (current_id is not None and current_id in self._jobs
                        and self._jobs[current_id]["state"] == "running"):
                    self._finish_locked(current_id, "failed", {"ok": False, "error": "Render worker aborted"})
                if current_done is not None:
                    current_done.set()
                if self._worker is threading.current_thread():
                    if self._pending:
                        self._worker = threading.Thread(target=self._drain, name="flmcp-render-queue", daemon=True)
                        self._worker.start()
                    else:
                        self._worker = None
