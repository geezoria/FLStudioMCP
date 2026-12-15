"""Rich MCP 2.x results: media blocks, progress notifications and elicitation.

Tools keep returning plain JSON dicts. To show an image or play audio in the
client, a tool adds a ``"_media"`` list of descriptors built with
:func:`make_media_entry`; ``tools/_meta.py`` turns such a dict into a
``CallToolResult`` with :func:`build_rich_call_result`:

* a ``TextContent`` with the JSON payload (``_media`` replaced by a light
  ``media_attachments`` summary), mirrored in ``structured_content`` so
  JSON-only clients still get the data,
* an ``ImageContent`` per image within the size limit (otherwise a
  ``ResourceLink``),
* for audio, a short downsampled ``AudioContent`` WAV preview (when it fits)
  and always a ``ResourceLink`` to the full-quality file.

Everything here is standard library plus ``mcp``/``anyio``/``pydantic``, which
the server already depends on: no numpy, no soundfile. Nothing in this module
raises into tool execution except argument errors in :func:`make_media_entry`.
"""

from __future__ import annotations

import array
import asyncio
import base64
import io
import logging
import math
import mimetypes
import struct
import sys
import threading
import wave
from collections.abc import Callable
from itertools import accumulate
from pathlib import Path
from typing import Any, Literal

import pydantic_core
from mcp.types import (
    AudioContent,
    CallToolResult,
    ContentBlock,
    ImageContent,
    ResourceLink,
    TextContent,
)

log = logging.getLogger(__name__)

MEDIA_KEY = "_media"
ATTACHMENTS_KEY = "media_attachments"

#: Image types MCP clients render inline. Anything else goes out as a link.
INLINE_IMAGE_MIME = frozenset({"image/png", "image/jpeg", "image/webp", "image/gif"})

_MIME_BY_SUFFIX = {
    ".png": "image/png",
    ".jpg": "image/jpeg",
    ".jpeg": "image/jpeg",
    ".webp": "image/webp",
    ".gif": "image/gif",
    ".svg": "image/svg+xml",
    ".wav": "audio/wav",
    ".wave": "audio/wav",
    ".mp3": "audio/mpeg",
    ".flac": "audio/flac",
    ".ogg": "audio/ogg",
    ".m4a": "audio/mp4",
    ".aif": "audio/aiff",
    ".aiff": "audio/aiff",
}

ELICIT_FALLBACK_HINT = (
    "Client does not support interactive elicitation; review summary and re-call "
    "with confirmed/explicit flag."
)


# --------------------------------------------------------------------------- #
# Media descriptors
# --------------------------------------------------------------------------- #

def guess_mime(path: str | Path, kind: str | None = None) -> str:
    """MIME type for a media file from its suffix (``application/octet-stream`` if unknown)."""
    suffix = Path(path).suffix.lower()
    mime = _MIME_BY_SUFFIX.get(suffix) or mimetypes.guess_type(str(path))[0]
    if mime:
        return mime
    if kind == "image":
        return "image/png"
    if kind == "audio":
        return "audio/wav"
    return "application/octet-stream"


def make_media_entry(
    kind: Literal["image", "audio"],
    path: str | Path,
    *,
    label: str = "",
    mime_type: str | None = None,
    max_bytes: int | None = None,
    max_audio_sec: float = 15.0,
) -> dict[str, Any]:
    """Describe a media file for a tool result's ``"_media"`` list.

    The descriptor is plain JSON (no file contents): the file is read only when
    the result is built. ``max_bytes`` overrides the inline size limit for this
    file; ``max_audio_sec`` caps the inline audio preview length.

    Raises ``ValueError`` for an unknown kind and ``FileNotFoundError`` when
    ``path`` is not an existing file.
    """
    if kind not in ("image", "audio"):
        raise ValueError(f"media kind must be 'image' or 'audio', not {kind!r}")
    p = Path(path).expanduser()
    if not p.is_file():
        raise FileNotFoundError(f"media file not found: {p}")
    p = p.resolve()
    entry: dict[str, Any] = {
        "kind": kind,
        "path": str(p),
        "uri": p.as_uri(),
        "name": p.name,
        "label": label or p.stem,
        "mime_type": mime_type or guess_mime(p, kind),
        "size_bytes": p.stat().st_size,
    }
    if max_bytes is not None:
        entry["max_bytes"] = int(max_bytes)
    if kind == "audio":
        entry["max_audio_sec"] = float(max_audio_sec)
    return entry


# --------------------------------------------------------------------------- #
# Audio preview encoding (stdlib only)
# --------------------------------------------------------------------------- #

_WAV_HEADER = 44
_XOR_0x80 = bytes(i ^ 0x80 for i in range(256))
#: Never read more than this much source PCM for an inline preview.
_MAX_INPUT_BYTES = 32 * 1024 * 1024
_WAVE_FORMAT_PCM = 0x0001
_WAVE_FORMAT_IEEE_FLOAT = 0x0003
_WAVE_FORMAT_EXTENSIBLE = 0xFFFE


def _pcm_to_int16(raw: bytes, sampwidth: int) -> array.array:
    """Interleaved little-endian PCM of any width to native int16 samples."""
    if sampwidth == 2:
        out = array.array("h")
        out.frombytes(raw[: len(raw) - len(raw) % 2])
        if sys.byteorder == "big":
            out.byteswap()
        return out
    n = len(raw) // sampwidth
    buf = bytearray(2 * n)
    if sampwidth == 1:  # unsigned 8-bit: the high byte is the sample with its sign bit flipped
        buf[1::2] = raw[:n].translate(_XOR_0x80)
    else:  # 24/32-bit: keep the two most significant bytes
        buf[0::2] = raw[sampwidth - 2 : n * sampwidth : sampwidth]
        buf[1::2] = raw[sampwidth - 1 : n * sampwidth : sampwidth]
    out = array.array("h")
    out.frombytes(bytes(buf))
    if sys.byteorder == "big":
        out.byteswap()
    return out


def _float_to_int16(raw: bytes, sampwidth: int) -> array.array:
    """Interleaved little-endian IEEE float32/64 samples to clipped native int16."""
    floats = array.array("f" if sampwidth == 4 else "d")
    floats.frombytes(raw[: len(raw) - len(raw) % sampwidth])
    if sys.byteorder == "big":
        floats.byteswap()
    out = array.array("h", bytes(2 * len(floats)))
    for i, v in enumerate(floats):
        if v != v:  # NaN
            continue
        s = int(v * 32767.0)
        out[i] = 32767 if s > 32767 else -32768 if s < -32768 else s
    return out


def _to_mono(samples: array.array, channels: int) -> list[int]:
    if channels == 1:
        return list(samples)
    lanes = [samples[c::channels] for c in range(channels)]
    return [sum(frame) // channels for frame in zip(*lanes)]


def _resample_box(mono: list[int], src_rate: int, dst_rate: int) -> list[int]:
    """Downsample by averaging each output sample's source window (a crude anti-alias)."""
    if dst_rate >= src_rate or not mono:
        return mono
    prefix = list(accumulate(mono, initial=0))
    n_src = len(mono)
    n_out = max(1, n_src * dst_rate // src_rate)
    step = src_rate / dst_rate
    out: list[int] = []
    for i in range(n_out):
        a = int(i * step)
        b = min(n_src, max(a + 1, int((i + 1) * step)))
        out.append((prefix[b] - prefix[a]) // (b - a))
    return out


class _WavLayout:
    """Where a RIFF/WAVE file keeps its samples, and how they are stored."""

    __slots__ = ("is_float", "channels", "sampwidth", "rate", "data_offset", "data_size")

    def __init__(self, is_float: bool, channels: int, sampwidth: int, rate: int,
                 data_offset: int, data_size: int) -> None:
        self.is_float = is_float
        self.channels = channels
        self.sampwidth = sampwidth
        self.rate = rate
        self.data_offset = data_offset
        self.data_size = data_size

    @property
    def block_align(self) -> int:
        return self.channels * self.sampwidth

    @property
    def total_frames(self) -> int:
        return self.data_size // self.block_align


def _parse_wav_layout(f: Any, file_size: int) -> _WavLayout | None:
    """Walk the RIFF chunks (stdlib only): PCM, IEEE float and WAVE_FORMAT_EXTENSIBLE."""
    head = f.read(12)
    if len(head) < 12 or head[:4] != b"RIFF" or head[8:12] != b"WAVE":
        return None
    fmt: tuple[bool, int, int, int] | None = None
    pos = 12
    while pos + 8 <= file_size:
        f.seek(pos)
        chunk = f.read(8)
        if len(chunk) < 8:
            return None
        cid, size = chunk[:4], struct.unpack("<I", chunk[4:])[0]
        body = pos + 8
        if cid == b"fmt ":
            if size < 16:
                return None
            raw = f.read(min(size, 40))
            tag, channels, rate, _bps, block_align, bits = struct.unpack("<HHIIHH", raw[:16])
            if tag == _WAVE_FORMAT_EXTENSIBLE:
                if len(raw) < 26:
                    return None
                tag = struct.unpack("<H", raw[24:26])[0]  # first two bytes of the SubFormat GUID
            if tag not in (_WAVE_FORMAT_PCM, _WAVE_FORMAT_IEEE_FLOAT) or channels < 1 or rate <= 0:
                return None
            sampwidth = block_align // channels if block_align else (bits + 7) // 8
            is_float = tag == _WAVE_FORMAT_IEEE_FLOAT
            if (is_float and sampwidth not in (4, 8)) or (not is_float and sampwidth not in (1, 2, 3, 4)):
                return None
            fmt = (is_float, channels, sampwidth, rate)
        elif cid == b"data":
            if fmt is None:
                return None
            # Streamed or truncated files can claim more than they hold.
            data_size = max(0, min(size, file_size - body))
            return _WavLayout(*fmt, data_offset=body, data_size=data_size)
        pos = body + size + (size & 1)
    return None


def _encode_wav_preview(
    path: Path, *, max_sec: float, target_rate: int, max_bytes: int,
) -> tuple[bytes, dict[str, Any]] | None:
    try:
        max_sec = float(max_sec)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(max_sec) or max_bytes <= _WAV_HEADER:
        return None
    try:
        with open(path, "rb") as f:
            layout = _parse_wav_layout(f, Path(path).stat().st_size)
            if layout is None:
                return None
            total_frames = layout.total_frames
            frames = total_frames if max_sec <= 0 else min(total_frames, int(max_sec * layout.rate))
            if frames <= 0:
                return None
            # Smallest possible output (mono 16-bit at the preview rate) must fit before reading.
            out_rate_min = min(layout.rate, target_rate) if target_rate > 0 else layout.rate
            min_out = _WAV_HEADER + 2 * max(1, frames * out_rate_min // layout.rate)
            if min_out > max_bytes:
                return None
            if frames * layout.block_align > _MAX_INPUT_BYTES:
                log.debug("WAV preview input over %d bytes: %s", _MAX_INPUT_BYTES, path)
                return None
            f.seek(layout.data_offset)
            raw = f.read(frames * layout.block_align)
    except (OSError, ValueError, struct.error) as exc:
        log.debug("not a readable PCM WAV: %s (%s)", path, exc)
        return None

    channels, sampwidth, rate = layout.channels, layout.sampwidth, layout.rate
    frames = len(raw) // layout.block_align
    if frames <= 0:
        return None
    data = raw[: frames * layout.block_align]
    out_rate, out_channels, out_width = rate, channels, sampwidth
    if layout.is_float or sampwidth > 2:
        # 24/32-bit int and float aren't universally playable: always ship 16-bit PCM.
        samples = _float_to_int16(data, sampwidth) if layout.is_float else _pcm_to_int16(data, sampwidth)
        out_width = 2
    else:
        samples = None
    if samples is not None and _WAV_HEADER + 2 * len(samples) <= max_bytes:
        packed = samples
        if sys.byteorder == "big":
            packed = array.array("h", samples)
            packed.byteswap()
        data = packed.tobytes()
    elif _WAV_HEADER + len(data) > max_bytes or samples is not None:
        if samples is None:
            samples = _pcm_to_int16(data, sampwidth)
        mono = _to_mono(samples, channels)
        if target_rate > 0 and rate > target_rate:
            mono = _resample_box(mono, rate, target_rate)
            out_rate = target_rate
        packed = array.array("h", mono)
        if sys.byteorder == "big":
            packed.byteswap()
        data = packed.tobytes()
        out_channels, out_width = 1, 2
        if _WAV_HEADER + len(data) > max_bytes:
            return None

    buf = io.BytesIO()
    with wave.open(buf, "wb") as out:
        out.setnchannels(out_channels)
        out.setsampwidth(out_width)
        out.setframerate(out_rate)
        out.writeframes(data)
    wav_bytes = buf.getvalue()
    info = {
        "seconds": round(frames / rate, 3),
        "source_seconds": round(total_frames / rate, 3),
        "truncated": frames < total_frames,
        "sample_rate": out_rate,
        "channels": out_channels,
        "bytes": len(wav_bytes),
    }
    return wav_bytes, info


def encode_audio_clip_wav(
    path: Path,
    *,
    max_sec: float = 15.0,
    target_rate: int = 22050,
    max_bytes: int = 750_000,
) -> tuple[bytes, str] | None:
    """A short inline-able 16-bit (or 8-bit) PCM WAV preview of a WAV file, or ``None``.

    Reads integer PCM (8/16/24/32-bit), IEEE float (32/64-bit) and
    ``WAVE_FORMAT_EXTENSIBLE`` files with the standard library only; 24/32-bit
    and float sources are converted to 16-bit PCM. Keeps the first ``max_sec``
    seconds (a non-finite ``max_sec`` is refused). If that is still over
    ``max_bytes`` the clip is mixed to mono 16-bit and downsampled to
    ``target_rate``. Returns ``(wav_bytes, "audio/wav")``, or ``None`` for
    compressed/unreadable files, a source over 32 MiB, or a clip that still
    exceeds the cap (the caller should then send a ``ResourceLink`` instead).
    """
    res = _encode_wav_preview(
        Path(path), max_sec=max_sec, target_rate=target_rate, max_bytes=max_bytes,
    )
    return None if res is None else (res[0], "audio/wav")


# --------------------------------------------------------------------------- #
# CallToolResult envelope
# --------------------------------------------------------------------------- #

def _as_entry(item: Any) -> dict[str, Any] | None:
    """Accept a descriptor dict or a bare path (kind from its MIME type)."""
    if isinstance(item, dict):
        return item
    if isinstance(item, (str, Path)):
        p = Path(item)
        mime = guess_mime(p)
        kind = "image" if mime.startswith("image/") else "audio" if mime.startswith("audio/") else ""
        return {
            "kind": kind, "path": str(p), "name": p.name, "label": p.stem, "mime_type": mime,
        }
    return None


def _resource_link(path: Path, entry: dict[str, Any], mime: str, size: int | None, note: str) -> ResourceLink:
    label = str(entry.get("label") or "")
    return ResourceLink(
        type="resource_link",
        uri=path.as_uri(),
        name=path.name,
        title=label or None,
        mime_type=mime,
        size=size,
        description=note or None,
    )


def _image_blocks(
    path: Path, entry: dict[str, Any], mime: str, size: int, limit: int, meta: dict[str, Any],
) -> list[ContentBlock]:
    if mime in INLINE_IMAGE_MIME and size <= limit:
        data = path.read_bytes()
        meta["delivered"] = "inline"
        return [ImageContent(type="image", data=base64.b64encode(data).decode("ascii"), mime_type=mime)]
    if mime not in INLINE_IMAGE_MIME:
        note = f"{mime} is not an inline image type; full file linked."
    else:
        note = f"Image is {size} bytes (inline limit {limit}); full file linked."
    meta["delivered"] = "link"
    meta["note"] = note
    return [_resource_link(path, entry, mime, size, note)]


def _audio_blocks(
    path: Path, entry: dict[str, Any], mime: str, size: int, limit: int,
    include_inline: bool, meta: dict[str, Any],
) -> list[ContentBlock]:
    blocks: list[ContentBlock] = []
    if include_inline:
        max_sec = float(entry.get("max_audio_sec", 15.0))
        clip: tuple[bytes, dict[str, Any]] | None = None
        if mime in ("audio/wav", "audio/x-wav", "audio/wave"):
            clip = _encode_wav_preview(path, max_sec=max_sec, target_rate=22050, max_bytes=limit)
        elif mime.startswith("audio/") and size <= limit:
            clip = (path.read_bytes(), {"bytes": size, "seconds": None, "truncated": False})
        if clip is not None:
            data, info = clip
            clip_mime = "audio/wav" if info.get("sample_rate") else mime
            blocks.append(AudioContent(
                type="audio", data=base64.b64encode(data).decode("ascii"), mime_type=clip_mime,
            ))
            meta["inline_clip"] = {**info, "mime_type": clip_mime}
        else:
            meta["note"] = "No inline preview (not PCM WAV or over the inline limit); full file linked."
    note = "Full-quality audio file."
    if meta.get("inline_clip", {}).get("truncated"):
        note = f"Full-quality audio file (inline preview is the first {meta['inline_clip']['seconds']} s)."
    blocks.append(_resource_link(path, entry, mime, size, note))
    meta["delivered"] = "inline+link" if len(blocks) > 1 else "link"
    return blocks


def _entry_limit(entry: dict[str, Any], default: int) -> int:
    """The entry's own ``max_bytes`` (``0`` means never inline), else ``default``."""
    value = entry.get("max_bytes")
    return int(default) if value is None else int(value)


def build_rich_call_result(
    payload: dict[str, Any],
    *,
    include_audio_inline: bool = True,
    max_image_bytes: int = 2_000_000,
    max_audio_bytes: int = 750_000,
) -> CallToolResult:
    """Turn a tool's JSON payload with a ``"_media"`` list into a ``CallToolResult``.

    ``structured_content`` (and the first ``TextContent``, as JSON) is
    the payload with ``_media`` replaced by ``media_attachments``: one small
    dict per file saying how it was delivered (``inline``, ``link``,
    ``inline+link`` or ``skipped`` with a ``warning``). Media blocks follow the
    text block. A missing or unreadable file is skipped, never raised.
    """
    clean = {k: v for k, v in payload.items() if k != MEDIA_KEY}
    raw_media = payload.get(MEDIA_KEY) or []
    if not isinstance(raw_media, (list, tuple)):
        raw_media = [raw_media]

    attachments: list[dict[str, Any]] = []
    blocks: list[ContentBlock] = []
    for item in raw_media:
        entry = _as_entry(item)
        if entry is None:
            attachments.append({"delivered": "skipped", "warning": f"unrecognised media entry {item!r}"})
            continue
        kind = str(entry.get("kind") or "")
        raw_path = str(entry.get("path") or "")
        path = Path(raw_path)
        meta: dict[str, Any] = {
            "kind": kind,
            "path": raw_path,
            "label": str(entry.get("label") or path.stem),
        }
        try:
            if kind not in ("image", "audio"):
                raise ValueError(f"unknown media kind {kind!r}")
            if not raw_path.strip():
                raise FileNotFoundError("media entry has no path")
            # Relative and ``~`` paths: resolve once so the link URI is absolute.
            path = Path(raw_path).expanduser().resolve()
            meta["path"] = str(path)
            if not path.is_file():
                raise FileNotFoundError(f"media file not found: {path}")
            mime = str(entry.get("mime_type") or guess_mime(path, kind))
            size = path.stat().st_size
            meta.update({"mime_type": mime, "size_bytes": size, "uri": path.as_uri()})
            if kind == "image":
                limit = _entry_limit(entry, max_image_bytes)
                new_blocks = _image_blocks(path, entry, mime, size, limit, meta)
            else:
                limit = _entry_limit(entry, max_audio_bytes)
                new_blocks = _audio_blocks(
                    path, entry, mime, size, limit, include_audio_inline, meta,
                )
        except Exception as exc:  # deleted, unreadable, bad descriptor: skip, don't fail the tool
            log.warning("skipping media %s: %s", path, exc)
            meta["delivered"] = "skipped"
            meta["warning"] = f"{type(exc).__name__}: {exc}"
            new_blocks = []
        blocks.extend(new_blocks)
        attachments.append(meta)

    if attachments:
        clean[ATTACHMENTS_KEY] = attachments
    # Serialize once: the parsed JSON is the structured content, and the text
    # block is that same JSON (``json.loads(text) == structured_content``).
    encoded = pydantic_core.to_json(clean, fallback=str)
    structured = pydantic_core.from_json(encoded)
    text = encoded.decode()
    return CallToolResult(
        content=[TextContent(type="text", text=text), *blocks],
        structured_content=structured,
        is_error=False,
    )


def has_media(result: Any) -> bool:
    """True when ``result`` is a dict carrying a non-empty ``"_media"`` list."""
    return isinstance(result, dict) and bool(result.get(MEDIA_KEY))


# --------------------------------------------------------------------------- #
# Progress
# --------------------------------------------------------------------------- #

_pending: set[Any] = set()  # keep fire-and-forget tasks alive until they finish


def _ctx_reporter(ctx: Any) -> Callable[..., Any] | None:
    if ctx is None:
        return None
    fn = getattr(ctx, "report_progress", None)
    return fn if callable(fn) else None


async def report_progress_async(
    ctx: Any, progress: float, total: float = 1.0, message: str | None = None,
) -> None:
    """``await ctx.report_progress(...)``; a no-op without ``ctx``, never raises."""
    fn = _ctx_reporter(ctx)
    if fn is None:
        return
    try:
        await fn(float(progress), None if total is None else float(total), message)
    except Exception as exc:
        log.debug("progress notification failed: %s", exc)


def report_progress_sync(
    ctx: Any, progress: float, total: float = 1.0, message: str | None = None,
) -> None:
    """Report progress from synchronous code; a no-op without ``ctx``, never raises.

    From a sync tool (MCP 2 runs those in an anyio worker thread) this blocks
    briefly on ``anyio.from_thread.run``. On the event-loop thread itself it
    schedules the notification as a task. Elsewhere it does nothing: use
    :func:`make_progress_forwarder` for arbitrary threads.
    """
    fn = _ctx_reporter(ctx)
    if fn is None:
        return
    args = (float(progress), None if total is None else float(total), message)
    try:
        from anyio import from_thread

        from_thread.run(fn, *args)
        return
    except Exception as exc:
        log.debug("from_thread progress unavailable: %s", exc)
    try:
        loop = asyncio.get_running_loop()
    except RuntimeError:
        return
    try:
        task = loop.create_task(report_progress_async(ctx, *args))
        _pending.add(task)
        task.add_done_callback(_pending.discard)
    except Exception as exc:
        log.debug("could not schedule progress notification: %s", exc)


class ProgressForwarder:
    """Thread-safe, non-blocking ``(fraction, message)`` callback to ``ctx.report_progress``.

    Create it on the event loop (in an async tool) or in a sync tool's worker
    thread; call it from any thread, for example as a background job's
    ``progress_callback``. :meth:`close` it when the tool call ends: progress
    after the response is meaningless to the client.
    """

    def __init__(self, ctx: Any, loop: asyncio.AbstractEventLoop) -> None:
        self._ctx: Any = ctx
        self._loop: asyncio.AbstractEventLoop | None = loop
        self._closed = False
        self._lock = threading.Lock()

    @property
    def closed(self) -> bool:
        return self._closed

    def __call__(self, fraction: float, message: str = "") -> None:
        # Hold the lock while scheduling so close() can't race a half-sent update.
        with self._lock:
            loop, ctx = self._loop, self._ctx
            if self._closed or loop is None or ctx is None or loop.is_closed():
                return
            coro = report_progress_async(ctx, fraction, 1.0, message or None)
            try:
                asyncio.run_coroutine_threadsafe(coro, loop)
            except Exception as exc:  # loop closed between the check and the call
                coro.close()  # never leave an un-awaited coroutine behind
                log.debug("progress forward failed: %s", exc)

    def close(self) -> None:
        """Stop forwarding and drop the ctx/loop references (idempotent)."""
        with self._lock:
            self._closed = True
            self._ctx = None
            self._loop = None


def make_progress_forwarder(ctx: Any) -> ProgressForwarder | None:
    """A :class:`ProgressForwarder` for ``ctx``, or ``None`` if there is no ctx/loop."""
    if _ctx_reporter(ctx) is None:
        return None
    try:
        loop = asyncio.get_running_loop()
    except RuntimeError:
        loop = None
    if loop is None:
        try:
            from anyio import from_thread

            loop = from_thread.run_sync(asyncio.get_running_loop)
        except Exception:
            return None
    return ProgressForwarder(ctx, loop)


# --------------------------------------------------------------------------- #
# Elicitation
# --------------------------------------------------------------------------- #

def _client_lacks_elicitation(ctx: Any) -> bool:
    """True unless the client declared form-mode elicitation.

    No capabilities, no ``elicitation`` entry, or a URL-only entry (``url`` set,
    ``form`` not) all mean a confirmation form can't be shown. An empty
    ``elicitation: {}`` is the pre-2025-11 spelling of form support.
    """
    try:
        caps = ctx.client_capabilities
    except AttributeError:
        return False  # a ctx that can't report capabilities: try, the call will tell us
    except Exception:
        return True  # no live session to ask
    if caps is None:
        return True
    elicitation = getattr(caps, "elicitation", None)
    if elicitation is None:
        return True
    form = getattr(elicitation, "form", None)
    url = getattr(elicitation, "url", None)
    return url is not None and form is None


_METHOD_NOT_FOUND = -32601
_INVALID_REQUEST = -32600


def _is_elicitation_unsupported(exc: BaseException) -> bool:
    """The client (or transport) can't elicit at all, as opposed to a failed prompt."""
    if isinstance(exc, NotImplementedError):
        return True
    code = getattr(getattr(exc, "error", None), "code", None)
    if code is None:
        code = getattr(exc, "code", None)
    if code in (_METHOD_NOT_FOUND, _INVALID_REQUEST):  # incl. NoBackChannelError
        return True
    text = str(exc).lower()
    return "method not found" in text or "not supported" in text


def _confirmation_model(fields: dict[str, tuple[type, Any]] | None) -> type:
    from pydantic import Field, create_model

    definitions: dict[str, Any] = {
        "confirmed": (bool, Field(default=True, description="Confirm to go ahead.")),
    }
    for name, spec in (fields or {}).items():
        if name == "confirmed":
            continue
        typ, default = spec
        definitions[name] = (typ, default)
    return create_model("Confirmation", **definitions)


async def confirm_or_elicit(
    ctx: Any,
    *,
    message: str,
    summary: dict[str, Any] | None = None,
    fields: dict[str, tuple[type, Any]] | None = None,
    dry_run: bool = False,
    fallback_approve: bool = False,
) -> dict[str, Any]:
    """Ask the user to confirm an action through MCP elicitation, if the client can.

    Returns ``{"approved": bool, "mode": ...}`` where mode is ``dry_run``,
    ``elicited`` (approved, with the form ``data``), ``decline``, ``cancel``,
    ``unconfirmed`` (form accepted with ``confirmed`` unticked),
    ``fallback_preview`` (no ctx, the client didn't declare form elicitation, or
    it answered "method not found"/``NotImplementedError``: ``approved`` is
    ``fallback_approve`` and a ``hint`` tells the model to re-call with an
    explicit flag) or ``elicit_error`` (a capable client's prompt failed:
    timeout, validation or transport; never approved). ``fields`` adds primitive form fields: ``{name: (type, default)}``.
    """
    if dry_run:
        return {"approved": False, "mode": "dry_run", "summary": summary}

    def fallback(reason: str | None = None) -> dict[str, Any]:
        out: dict[str, Any] = {
            "approved": bool(fallback_approve),
            "mode": "fallback_preview",
            "hint": ELICIT_FALLBACK_HINT,
            "summary": summary,
        }
        if reason:
            out["reason"] = reason
        return out

    elicit = getattr(ctx, "elicit", None) if ctx is not None else None
    if not callable(elicit) or _client_lacks_elicitation(ctx):
        return fallback()
    try:
        model = _confirmation_model(fields)
        result = await elicit(message, model)
    except Exception as exc:
        reason = f"{type(exc).__name__}: {exc}"
        if _is_elicitation_unsupported(exc):
            log.debug("elicitation unavailable: %s", exc)
            return fallback(reason)
        # The client can elicit but the request failed (timeout, validation,
        # transport): never treat that as the user's approval.
        log.warning("elicitation failed: %s", reason)
        return {
            "approved": False,
            "mode": "elicit_error",
            "error": reason,
            "hint": "The confirmation prompt failed; nothing was changed. Retry, or re-call "
                    "with the explicit confirmation flag after reviewing the summary.",
            "summary": summary,
        }

    action = getattr(result, "action", None)
    if action != "accept":
        return {"approved": False, "mode": str(action or "cancel"), "summary": summary}
    data = getattr(result, "data", None)
    if hasattr(data, "model_dump"):
        data = data.model_dump()
    elif not isinstance(data, dict):
        data = {}
    if not data.get("confirmed", False):
        return {"approved": False, "mode": "unconfirmed", "data": data, "summary": summary}
    return {"approved": True, "mode": "elicited", "data": data}


__all__ = [
    "ATTACHMENTS_KEY",
    "ELICIT_FALLBACK_HINT",
    "MEDIA_KEY",
    "ProgressForwarder",
    "build_rich_call_result",
    "confirm_or_elicit",
    "encode_audio_clip_wav",
    "guess_mime",
    "has_media",
    "make_media_entry",
    "make_progress_forwarder",
    "report_progress_async",
    "report_progress_sync",
]
