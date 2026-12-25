"""Take a song apart into its voice, drums, bass and the rest with the `audio-separator` program.

It is a program of its own with models of its own (about 3 GB with a graphics card). Nothing of it is
loaded into this process, nobody has it installed by accident, and a song works without it too.
"""

from __future__ import annotations

import logging
import os
import re
import shutil
import subprocess
import sys
import tempfile
from collections import deque
from collections.abc import Callable, Mapping
from functools import lru_cache
from pathlib import Path

log = logging.getLogger(__name__)

STEMS = ("vocals", "drums", "bass", "music")
PACKAGE = "audio-separator[gpu]==0.49.2"
# One run of the first gives six stems, the voice at 16 dB SDR and in a fifth of the time the song
# takes, but it needs a graphics card. The second one gives 13 dB and does without.
_WITH_CARD, _WITHOUT = "BS-Roformer-SW.ckpt", "htdemucs.yaml"
_STEM = re.compile(r"_\((\w+)\)_[^()]*$")
_PERCENT = re.compile(r"(\d+)%\|")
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
    places = [None, str(Path(sys.executable).parent), _tools_dir()]
    return next((found for place in places if (place or place is None) and (found := shutil.which("audio-separator", path=place))), None)


def status() -> dict[str, bool]:
    """`ready`: songs can be taken apart now; `installable`: `install` could change that."""
    ready = program() is not None
    return {"ready": ready, "installable": not ready and shutil.which("uv") is not None}


def install(say: Say = lambda text: None) -> None:
    """Install `audio-separator` as a tool of uv, with the torch that fits the graphics card."""
    if not (uv := shutil.which("uv")):
        raise NotInstalled("installing it needs uv (https://docs.astral.sh/uv), or run: pip install \"flmcp-studio[stems]\"")
    say("installing the separator")
    _run([uv, "tool", "install", "--python", "3.12", PACKAGE], say, "installing the separator", {"UV_TORCH_BACKEND": "auto"})
    _tools_dir.cache_clear()
    if program() is None:
        raise RuntimeError("uv installed audio-separator, but it can't be found; restart the jam")


def _has_card() -> bool:
    if sys.platform == "darwin":
        return os.uname().machine == "arm64"
    if not (smi := shutil.which("nvidia-smi")):
        return False
    try:
        return subprocess.run([smi, "-L"], capture_output=True, timeout=20, creationflags=_NO_WINDOW, check=False).returncode == 0
    except (OSError, subprocess.SubprocessError):
        return False


def _run(command: list[str], say: Say, stage: str, env: Mapping[str, str] | None = None) -> None:
    """Run a program to its end and pass on how far its progress bar is."""
    worker = subprocess.Popen(command, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL,
                              env={**os.environ, **(env or {})}, creationflags=_NO_WINDOW)
    tail: deque[str] = deque(maxlen=80)  # ffmpeg says a lot after the line that says what went wrong
    told, line = "", b""
    assert worker.stdout is not None
    try:
        while piece := worker.stdout.read1(4096):  # type: ignore[attr-defined]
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
        code = worker.wait()
    finally:
        if worker.poll() is None:
            worker.kill()
            worker.wait()
        worker.stdout.close()
    if code:
        log.warning("%s failed (%s): %s", Path(command[0]).name, code, "\n".join(tail))
        said = next((text for text in reversed(tail) if "rror" in text), tail[-1] if tail else "it said nothing")
        raise RuntimeError(f"{Path(command[0]).stem} failed: {said[-300:]}")


def unmix(path: str | Path, folder: str | Path, *, say: Say = lambda text: None) -> dict[str, Path]:
    """Write `vocals`, `drums`, `bass` and `music` of a song into `folder` as FLAC and return where they are."""
    import soundfile

    if not (separator := program()):
        raise NotInstalled("taking a song apart needs audio-separator, which isn't installed")
    source, folder = Path(path).resolve(), Path(folder).resolve()
    out = {name: folder / f"{name}.flac" for name in STEMS}
    if all(file.is_file() for file in out.values()):
        return out
    folder.mkdir(parents=True, exist_ok=True)
    models_dir().mkdir(parents=True, exist_ok=True)
    # The names it makes up hold the song's, its stem's and the model's: in the folder of a track that
    # is soon longer than a path may be on Windows.
    with tempfile.TemporaryDirectory(prefix="flmcp-", ignore_cleanup_errors=True) as short:
        raw = Path(short)
        song = raw / f"song{source.suffix.lower()}"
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
        for name, files in parts.items():
            total, rate = soundfile.read(files[0], dtype="float32", always_2d=True)
            for file in files[1:]:
                more, _ = soundfile.read(file, dtype="float32", always_2d=True)
                total[:len(more)] += more[:len(total)]
            # Under another name first, so that a file that exists is a file that is whole.
            half = folder / f"{name}.part.flac"
            soundfile.write(half, total.clip(-1.0, 1.0), rate, subtype="PCM_16")
            os.replace(half, out[name])
    return out


def _separate(separator: str, song: Path, say: Say) -> None:
    """Have the parts of a song written next to it."""
    models = [_WITH_CARD, _WITHOUT] if _has_card() else [_WITHOUT]
    for i, model in enumerate(models):
        for left in song.parent.glob("song_*.flac"):  # of a model that gave up halfway
            left.unlink(missing_ok=True)
        try:
            _run([separator, str(song), "--model_filename", model, "--output_dir", str(song.parent), "--output_format", "FLAC",
                  "--model_file_dir", str(models_dir()), "--normalization", "1.0"], say, "taking it apart")
            return
        except RuntimeError:
            if i == len(models) - 1:
                raise
            say("the graphics card can't do it, trying without")
