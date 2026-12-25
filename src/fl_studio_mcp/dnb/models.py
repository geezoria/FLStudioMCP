"""Weights of the small networks that listen to songs: fetched once from their authors, read as plain numbers.

Torch saves its files as pickles, which can run code. `read` rebuilds the arrays from them and
refuses everything else, and a file must have the sum it had when it was checked.
"""

from __future__ import annotations

import collections
import hashlib
import http.client
import io
import logging
import math
import os
import pickle
import tempfile
import threading
import time
import urllib.parse
import urllib.request
import zipfile
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from ..state_store import state_lock
from . import unmix
from .dsp import np

log = logging.getLogger(__name__)

_KINDS = {"FloatStorage": "<f4", "LongStorage": "<i8"}
_ALLOWED_CODECS = frozenset({"latin1", "latin_1", "iso8859_1", "utf8", "utf_8", "ascii"})
_LARGEST = 1 << 25
_MAX_UNCOMPRESSED = 1 << 28
_CONNECT_TIMEOUT_S = 20.0
_DOWNLOAD_TIMEOUT_S = 120.0
_RETRY_COOLDOWN_S = 60.0
_BROKEN = (OSError, ValueError, KeyError, TypeError, EOFError, OverflowError, http.client.HTTPException, pickle.UnpicklingError, zipfile.BadZipFile)


class _HttpsOnlyRedirectHandler(urllib.request.HTTPRedirectHandler):
    """Allow redirects only to HTTPS URLs."""

    def redirect_request(self, req: Any, fp: Any, code: int, msg: str, headers: Any, newurl: str) -> Any:
        if urllib.parse.urlsplit(newurl).scheme.lower() != "https":
            raise ValueError(f"refusing redirect to non-https URL: {newurl}")
        return super().redirect_request(req, fp, code, msg, headers, newurl)


def _open_https(url: str, timeout: float) -> Any:
    if urllib.parse.urlsplit(url).scheme.lower() != "https":
        raise ValueError(f"model URL must use https: {url}")
    return urllib.request.build_opener(_HttpsOnlyRedirectHandler).open(url, timeout=timeout)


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
    _retry_after: float = 0.0

    def net(self, say: Callable[[str], None] = lambda text: None) -> Any | None:
        """The network, kept from then on. None when it isn't here and can't be fetched now."""
        with self._lock:
            if self._net is None:
                path = unmix.models_dir() / self.file
                try:
                    if not path.is_file():
                        if time.monotonic() < self._retry_after:
                            return None
                        self._fetch(path, say)
                    self._net = self.build(read(self._read_verified(path)))
                    self._retry_after = 0.0
                except _BROKEN as exc:
                    self._retry_after = time.monotonic() + _RETRY_COOLDOWN_S
                    log.warning("%s can't be used, songs are read without it: %s", self.what, exc)
            return self._net

    def _read_verified(self, path: Path) -> bytes:
        if path.stat().st_size > _LARGEST:
            raise ValueError(f"{path} is larger than {_LARGEST} bytes")
        data = path.read_bytes()
        if hashlib.sha256(data).hexdigest() != self.sha256:
            raise ValueError(f"{path} does not match its expected sha256")
        return data

    def _fetch(self, path: Path, say: Callable[[str], None]) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        lock_dir = Path(tempfile.gettempdir()) / "flmcp-model-locks"
        lock_name = hashlib.sha256(str(path.resolve()).encode("utf-8")).hexdigest()[:24]
        with state_lock(lock_name, base_dir=lock_dir, always_lock=True, timeout=60.0):
            if path.is_file():
                return
            say(f"getting {self.what}, once")
            chunks: list[bytes] = []
            total = 0
            deadline = time.monotonic() + _DOWNLOAD_TIMEOUT_S
            with _open_https(self.url, timeout=_CONNECT_TIMEOUT_S) as answer:
                while piece := answer.read(65536):
                    total += len(piece)
                    if total > _LARGEST:
                        raise ValueError(f"{self.url} is larger than {_LARGEST} bytes")
                    if time.monotonic() > deadline:
                        raise TimeoutError(f"timed out downloading {self.url}")
                    chunks.append(piece)
            data = b"".join(chunks)
            if hashlib.sha256(data).hexdigest() != self.sha256:
                raise ValueError(f"{self.url} isn't the file it should be")
            handle, part = tempfile.mkstemp(dir=path.parent, suffix=".part")
            try:
                try:
                    out = os.fdopen(handle, "wb")
                except BaseException:
                    os.close(handle)
                    raise
                with out:
                    out.write(data)
                os.replace(part, path)
            except BaseException:
                Path(part).unlink(missing_ok=True)
                raise


def read(data: bytes) -> Any:
    """What `torch.save` wrote, with numpy arrays for its tensors."""
    if data[:2] != b"PK":
        return _read_old(data)
    with zipfile.ZipFile(io.BytesIO(data)) as files:
        pkls = [name for name in files.namelist() if name.endswith("data.pkl")]
        if not pkls:
            raise ValueError("model archive has no data.pkl")
        root = min(pkls, key=len).removesuffix("data.pkl")
        seen = 0

        def member(name: str) -> bytes:
            nonlocal seen
            info = files.getinfo(name)
            if info.file_size > _MAX_UNCOMPRESSED - seen:
                raise ValueError("model archive exceeds maximum unpacked size")
            chunks: list[bytes] = []
            with files.open(info) as src:
                while piece := src.read(65536):
                    seen += len(piece)
                    if seen > _MAX_UNCOMPRESSED:
                        raise ValueError("model archive exceeds maximum unpacked size")
                    chunks.append(piece)
            return b"".join(chunks)

        return _Arrays(io.BytesIO(member(root + "data.pkl")), lambda key, kind: np.frombuffer(member(f"{root}data/{key}"), kind)).load()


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
    keys = _Arrays(file).load()
    if not isinstance(keys, (list, tuple)):
        raise ValueError("invalid storage key list")
    for key in keys:
        if key not in sizes:
            raise ValueError(f"unknown storage key {key!r}")
        header = file.read(8)
        if len(header) != 8:
            raise ValueError("truncated model file")
        count = int.from_bytes(header, "little")
        itemsize = np.dtype(sizes[key]).itemsize
        left = len(data) - file.tell()
        if count > left // itemsize:
            raise ValueError("truncated model file")
        raw = file.read(count * itemsize)
        if len(raw) != count * itemsize:
            raise ValueError("truncated model file")
        blocks[key] = np.frombuffer(raw, sizes[key])
    file.seek(start)
    return _Arrays(file, lambda key, kind: blocks[key]).load()


def _dtype(kind: Any, *_: Any) -> Any:
    dt = np.dtype(kind)
    if dt.kind not in ("b", "i", "u", "f") or dt.fields is not None or dt.subdtype is not None:
        raise pickle.UnpicklingError(f"unsupported numpy dtype {kind!r}")
    return dt


def _scalar(kind: Any, data: Any) -> Any:
    dt = _dtype(kind)
    if not isinstance(data, (bytes, bytearray)) or len(data) != dt.itemsize:
        raise pickle.UnpicklingError("invalid numpy scalar data")
    return np.frombuffer(data, dt)[0].item()


def _encode(text: Any, code: Any) -> bytes:
    if not isinstance(text, str) or not isinstance(code, str) or code.lower().replace("-", "_") not in _ALLOWED_CODECS:
        raise pickle.UnpicklingError(f"unsupported codec {code!r}")
    return text.encode(code)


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
            "numpy.dtype": _dtype,
            "numpy.core.multiarray.scalar": _scalar,
            "_codecs.encode": _encode,
        }
        if f"{module}.{name}" not in known:
            raise pickle.UnpicklingError(f"the file asks for {module}.{name}")
        return known[f"{module}.{name}"]

    def persistent_load(self, pid: Any) -> Any:
        if self._block is None:
            raise pickle.UnpicklingError("numbers where none belong")
        if not isinstance(pid, (tuple, list)) or len(pid) < 3 or pid[0] != "storage":
            raise pickle.UnpicklingError("invalid persistent id")
        _, kind, key, *_ = pid
        if kind not in _KINDS.values() or not isinstance(key, str) or not key or "/" in key or "\\" in key or ".." in key:
            raise pickle.UnpicklingError(f"invalid storage reference {key!r}")
        return self._block(key, kind)

    def _array(self, values: Any, start: int, shape: tuple[int, ...], *_: Any) -> Any:
        if not isinstance(values, np.ndarray) or isinstance(start, bool) or not isinstance(start, int) or start < 0:
            raise pickle.UnpicklingError("invalid tensor storage or offset")
        if not isinstance(shape, (tuple, list)) or any(isinstance(d, bool) or not isinstance(d, int) or d < 0 for d in shape):
            raise pickle.UnpicklingError("invalid tensor shape")
        if not self._whole:
            return None
        count = math.prod(shape)
        if start + count > len(values):
            raise pickle.UnpicklingError("tensor extends past storage")
        return values[start:start + count].reshape(shape)
