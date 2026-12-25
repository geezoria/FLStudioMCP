"""Weights of the small networks that listen to songs: fetched once from their authors, read as plain numbers.

Torch saves its files as pickles, which can run code. `read` rebuilds the arrays from them and
refuses everything else, and a file must have the sum it had when it was checked.
"""

from __future__ import annotations

import collections
import hashlib
import io
import logging
import math
import os
import pickle
import tempfile
import threading
import urllib.request
import zipfile
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from . import unmix
from .dsp import np

log = logging.getLogger(__name__)

_KINDS = {"FloatStorage": "<f4", "LongStorage": "<i8"}
_LARGEST = 1 << 25
_BROKEN = (OSError, ValueError, KeyError, TypeError, EOFError, pickle.UnpicklingError, zipfile.BadZipFile)


@dataclass
class Model:
    """A network whose weights come from `url` when it is first wanted; `build` makes it from what is in the file."""

    what: str
    url: str
    sha256: str
    file: str
    build: Callable[[Any], Any]
    _net: Any = None
    _lock: Any = field(default_factory=threading.Lock)

    def net(self, say: Callable[[str], None] = lambda text: None) -> Any | None:
        """The network, kept from then on. None when it isn't here and can't be fetched now."""
        with self._lock:
            if self._net is None:
                path = unmix.models_dir() / self.file
                try:
                    if not path.is_file():
                        say(f"getting {self.what}, once")
                        self._fetch(path)
                    self._net = self.build(read(path.read_bytes()))
                except _BROKEN as exc:
                    log.warning("%s can't be used, songs are read without it: %s", self.what, exc)
            return self._net

    def _fetch(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        with urllib.request.urlopen(self.url, timeout=20) as answer:
            data = answer.read(_LARGEST)
        if hashlib.sha256(data).hexdigest() != self.sha256:
            raise ValueError(f"{self.url} isn't the file it should be")
        handle, part = tempfile.mkstemp(dir=path.parent, suffix=".part")
        try:
            with os.fdopen(handle, "wb") as out:
                out.write(data)
            os.replace(part, path)
        except OSError:
            Path(part).unlink(missing_ok=True)
            raise


def read(data: bytes) -> Any:
    """What `torch.save` wrote, with numpy arrays for its tensors."""
    if data[:2] != b"PK":
        return _read_old(data)
    with zipfile.ZipFile(io.BytesIO(data)) as files:
        root = min((name for name in files.namelist() if name.endswith("data.pkl")), key=len).removesuffix("data.pkl")
        return _Arrays(files.open(root + "data.pkl"), lambda key, kind: np.frombuffer(files.read(f"{root}data/{key}"), kind)).load()


def _read_old(data: bytes) -> Any:
    """The format before torch 1.6: a few pickles in a row and then all numbers, each block after its count."""
    file = io.BytesIO(data)
    for _ in range(3):  # what it is, its version, and the computer it comes from
        _Arrays(file).load()
    start, sizes = file.tell(), {}

    def note(key: str, kind: str) -> Any:
        sizes[key] = kind
        return np.empty(0, kind)

    _Arrays(file, note, whole=False).load()
    blocks = {}
    for key in _Arrays(file).load():
        count = int.from_bytes(file.read(8), "little")
        blocks[key] = np.frombuffer(file.read(count * np.dtype(sizes[key]).itemsize), sizes[key])
    file.seek(start)
    return _Arrays(file, lambda key, kind: blocks[key]).load()


class _Arrays(pickle.Unpickler):
    """Reads arrays, numbers and texts and refuses everything else."""

    def __init__(self, file: Any, block: Callable[[str, str], Any] | None = None, whole: bool = True) -> None:
        super().__init__(file)
        self._block, self._whole = block, whole

    def find_class(self, module: str, name: str) -> Any:
        if name in _KINDS and module == "torch":
            return _KINDS[name]
        known = {
            "collections.OrderedDict": collections.OrderedDict,
            "torch._utils._rebuild_tensor_v2": self._array,
            "numpy.dtype": lambda kind, *_: np.dtype(kind),
            "numpy.core.multiarray.scalar": lambda kind, data: np.frombuffer(data, kind)[0].item(),
            "_codecs.encode": lambda text, code: text.encode(code),
        }
        if f"{module}.{name}" not in known:
            raise pickle.UnpicklingError(f"the file asks for {module}.{name}")
        return known[f"{module}.{name}"]

    def persistent_load(self, pid: Any) -> Any:
        if self._block is None:
            raise pickle.UnpicklingError("numbers where none belong")
        _, kind, key, *_ = pid
        return self._block(key, kind)

    def _array(self, values: Any, start: int, shape: tuple[int, ...], *_: Any) -> Any:
        return values[start:start + math.prod(shape)].reshape(shape) if self._whole else None
