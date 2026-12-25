"""Take a song apart into its voice, drums, bass and the rest with the `audio-separator` program.

It is a program of its own with models of its own (about 3 GB with a graphics card). Nothing of it is
loaded into this process, nobody has it installed by accident, and a song works without it too.
"""

from __future__ import annotations

import hashlib
import logging
import os
import re
import shutil
import signal as py_signal
import subprocess
import sys
import tempfile
import threading
from collections import deque
from collections.abc import Callable, Mapping
from functools import lru_cache
from pathlib import Path
from typing import Any

log = logging.getLogger(__name__)

STEMS = ("vocals", "drums", "bass", "music")
PACKAGE = "audio-separator[gpu]==0.49.2"
# One run of the first gives six stems, the voice at 16 dB SDR and in a fifth of the time the song
# takes, but it needs a graphics card. The second one gives 13 dB and does without.
_WITH_CARD, _WITHOUT = "BS-Roformer-SW.ckpt", "htdemucs.yaml"
_STEM = re.compile(r"_\((\w+)\)_[^()]*$")
_PERCENT = re.compile(r"(\d+)%\|")
_SAFE_SUFFIX = re.compile(r"\.[a-z0-9]{1,8}")
_STAMP_PREFIX = "flmcp-src:"
_SEPARATE_TIMEOUT_S = 900.0
_INSTALL_TIMEOUT_S = 1800.0
_NO_WINDOW = getattr(subprocess, "CREATE_NO_WINDOW", 0)
Say = Callable[[str], None]


class NotInstalled(ValueError):
    """There is no `audio-separator` on this computer."""


def models_dir() -> Path:
    base = os.environ.get("LOCALAPPDATA") or os.environ.get("XDG_CACHE_HOME") or Path.home() / ".cache"
    return Path(base) / "flmcp" / "models"


@lru_cache(maxsize=1)
def _tools_dir() -> str | None:
    """Where `uv tool install` puts programs; often that isn't on the PATH yet."""
    if not (uv := shutil.which("uv")):
        return None
    try:
        done = subprocess.run([uv, "tool", "dir", "--bin"], capture_output=True, text=True, timeout=20, creationflags=_NO_WINDOW, check=True)
    except (OSError, subprocess.SubprocessError):
        return None
    return done.stdout.strip() or None


def program() -> str | None:
    """The `audio-separator` on the PATH, next to this Python, or among the tools of uv."""
    tools = _tools_dir()
    places: list[str | None] = [None, str(Path(sys.executable).parent), *([tools] if tools else ())]
    return next((found for place in places if (found := shutil.which("audio-separator", path=place))), None)


def status() -> dict[str, bool]:
    """`ready`: songs can be taken apart now; `installable`: `install` could change that."""
    ready = program() is not None
    return {"ready": ready, "installable": not ready and shutil.which("uv") is not None}


def install(say: Say = lambda text: None) -> None:
    """Install `audio-separator` as a tool of uv, with the torch that fits the graphics card."""
    if not (uv := shutil.which("uv")):
        raise NotInstalled("installing it needs uv (https://docs.astral.sh/uv), or run: pip install \"flmcp-studio[stems]\"")
    say("installing the separator")
    _run([uv, "tool", "install", "--python", "3.12", PACKAGE], say, "installing the separator", {"UV_TORCH_BACKEND": "auto"}, _INSTALL_TIMEOUT_S)
    _tools_dir.cache_clear()
    if program() is None:
        raise RuntimeError("uv installed audio-separator, but it can't be found; restart the jam")


def _has_card() -> bool:
    if sys.platform == "darwin":
        return os.uname().machine == "arm64"
    if not (smi := shutil.which("nvidia-smi")):
        return False
    try:
        done = subprocess.run([smi, "-L"], capture_output=True, timeout=20, creationflags=_NO_WINDOW, check=False)
        return done.returncode == 0 and bool(done.stdout.strip())
    except (OSError, subprocess.SubprocessError):
        return False


def _kill_tree(worker: subprocess.Popen[bytes]) -> None:
    """Stop `worker` and any child processes it started (such as ffmpeg)."""
    if worker.poll() is not None:
        return
    try:
        if os.name == "nt":
            subprocess.run(["taskkill", "/PID", str(worker.pid), "/T", "/F"], capture_output=True, timeout=10, creationflags=_NO_WINDOW, check=False)
        elif hasattr(os, "killpg"):
            os.killpg(worker.pid, py_signal.SIGKILL)
    except (OSError, subprocess.SubprocessError):
        pass
    if worker.poll() is None:
        try:
            worker.kill()
        except OSError:
            pass


def _run(command: list[str], say: Say, stage: str, env: Mapping[str, str] | None = None, timeout_s: float = _SEPARATE_TIMEOUT_S) -> None:
    """Run a program to its end and pass on how far its progress bar is."""
    extra: dict[str, Any] = {"creationflags": _NO_WINDOW} if os.name == "nt" else {"start_new_session": True}
    worker = subprocess.Popen(command, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL,
                              env={**os.environ, **(env or {})}, **extra)
    tail: deque[str] = deque(maxlen=80)  # ffmpeg says a lot after the line that says what went wrong
    told, line = "", b""
    timed_out = threading.Event()

    def stop() -> None:
        timed_out.set()
        _kill_tree(worker)

    timer = threading.Timer(timeout_s, stop)
    timer.daemon = True
    timer.start()
    assert worker.stdout is not None
    read_chunk = getattr(worker.stdout, "read1", worker.stdout.read)
    try:
        while piece := read_chunk(4096):
            *lines, line = re.split(rb"[\r\n]+", line + piece)
            for text in (raw.decode("utf-8", "replace").strip() for raw in lines):
                if far := _PERCENT.search(text):
                    # A bar that counts bytes is a model on its way here, that happens once.
                    now = f"{'downloading the model' if 'B/s' in text else stage}, {far[1]} %"
                    if now != told:
                        told = now
                        say(now)
                elif text:
                    tail.append(text)
        if text := line.decode("utf-8", "replace").strip():
            tail.append(text)
        code = worker.wait(timeout=10)
    finally:
        timer.cancel()
        if worker.poll() is None:
            _kill_tree(worker)
            try:
                worker.wait(timeout=10)
            except subprocess.TimeoutExpired:
                pass
        worker.stdout.close()
    if timed_out.is_set():
        raise RuntimeError(f"{Path(command[0]).stem} timed out after {int(timeout_s)} s")
    if code:
        log.warning("%s failed (%s): %s", Path(command[0]).name, code, "\n".join(tail))
        said = next((text for text in reversed(tail) if "rror" in text), tail[-1] if tail else "it said nothing")
        raise RuntimeError(f"{Path(command[0]).stem} failed: {said[-300:]}")


def _file_stamp(path: Path) -> str:
    """Content digest of the source file, stored in every output FLAC header."""
    digest = hashlib.sha256()
    with path.open("rb") as src:
        while piece := src.read(65536):
            digest.update(piece)
    return f"{_STAMP_PREFIX}{digest.hexdigest()}"


def _matches_stamp(files: Mapping[str, Path], stamp: str, soundfile: Any) -> bool:
    for file in files.values():
        if not file.is_file():
            return False
        try:
            with soundfile.SoundFile(str(file)) as src:
                if src.comment != stamp:
                    return False
        except (OSError, soundfile.LibsndfileError):
            return False
    return True


def _write_flac(path: Path, audio: Any, rate: int, stamp: str, soundfile: Any) -> None:
    with soundfile.SoundFile(str(path), "w", samplerate=rate, channels=audio.shape[1], subtype="PCM_16", format="FLAC") as dst:
        dst.comment = stamp
        dst.write(audio)


def unmix(path: str | Path, folder: str | Path, *, say: Say = lambda text: None) -> dict[str, Path]:
    """Write `vocals`, `drums`, `bass` and `music` of a song into `folder` as FLAC and return where they are."""
    try:
        import numpy as np
        import soundfile
    except ImportError as exc:  # pragma: no cover - depends on the install
        raise RuntimeError('Taking a song apart needs numpy and soundfile. Install with: pip install "flmcp-studio[audio]"') from exc

    if not (separator := program()):
        raise NotInstalled("taking a song apart needs audio-separator, which isn't installed")
    source, folder = Path(path).resolve(), Path(folder).resolve()
    if not source.is_file():
        raise ValueError(f"there is no audio file {path}")
    out = {name: folder / f"{name}.flac" for name in STEMS}
    stamp = _file_stamp(source)
    if _matches_stamp(out, stamp, soundfile):
        return out
    folder.mkdir(parents=True, exist_ok=True)
    models_dir().mkdir(parents=True, exist_ok=True)
    # The names it makes up hold the song's, its stem's and the model's: in the folder of a track that
    # is soon longer than a path may be on Windows.
    suffix = source.suffix.lower()
    suffix = suffix if _SAFE_SUFFIX.fullmatch(suffix) else ""
    with tempfile.TemporaryDirectory(prefix="flmcp-", ignore_cleanup_errors=True) as short:
        raw = Path(short).resolve()
        song = raw / f"song{suffix}"
        shutil.copyfile(source, song)
        _separate(separator, song, say)
        say("putting the parts together")
        parts: dict[str, list[Path]] = {name: [] for name in STEMS}
        for file in sorted(raw.glob("song_*.flac")):
            if found := _STEM.search(file.stem):
                name = found[1].lower()
                parts[name if name in STEMS else "music"].append(file)
        if missing := [name for name in STEMS if not parts[name]]:
            raise RuntimeError(f"audio-separator wrote no {missing[0]}")
        staged: dict[str, Path] = {}
        try:
            for name, files in parts.items():
                total, rate = soundfile.read(files[0], dtype="float32", always_2d=True)
                for file in files[1:]:
                    more, _ = soundfile.read(file, dtype="float32", always_2d=True)
                    if more.shape[1] != total.shape[1]:
                        if total.shape[1] == 1:
                            total = np.repeat(total, more.shape[1], axis=1)
                        elif more.shape[1] == 1:
                            more = np.repeat(more, total.shape[1], axis=1)
                        else:
                            more = more[:, :total.shape[1]]
                    if len(more) > len(total):
                        total = np.pad(total, ((0, len(more) - len(total)), (0, 0)))
                    total[:len(more)] += more
                # Under another name first, so that a file that exists is a file that is whole.
                half = folder / f"{name}.part.flac"
                staged[name] = half
                _write_flac(half, total.clip(-1.0, 1.0), rate, stamp, soundfile)
            for name, half in staged.items():
                os.replace(half, out[name])
        finally:
            for half in staged.values():
                half.unlink(missing_ok=True)
    return out


def _separate(separator: str, song: Path, say: Say) -> None:
    """Have the parts of a song written next to it."""
    models = [_WITH_CARD, _WITHOUT] if _has_card() else [_WITHOUT]
    model_root = str(models_dir().resolve())
    for i, model in enumerate(models):
        for left in song.parent.glob("song_*.flac"):  # of a model that gave up halfway
            left.unlink(missing_ok=True)
        try:
            _run([separator, str(song), "--model_filename", model, "--output_dir", str(song.parent), "--output_format", "FLAC",
                  "--model_file_dir", model_root, "--normalization", "1.0"], say, "taking it apart")
            return
        except RuntimeError:
            if i == len(models) - 1:
                raise
            say("the graphics card can't do it, trying without")
