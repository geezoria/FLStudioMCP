"""Pure-stdlib 24-bit PNG encoding, bitmap drawing, spectrogram and section-comparison renders."""

from __future__ import annotations

import base64
import math
import os
import struct
import tempfile
import zlib
from pathlib import Path
from typing import Any, Sequence

from ._dsp import _marker_time, _read_audio, analyze_sections
from ._profiles import _attr, _finite

PNG_SIGNATURE = b"\x89PNG\r\n\x1a\n"
MIN_DIM, MAX_W, MAX_H = 64, 4096, 2048


def _chunk(kind: bytes, data: bytes) -> bytes:
    return struct.pack(">I", len(data)) + kind + data + struct.pack(">I", zlib.crc32(kind + data) & 0xFFFFFFFF)


def encode_png(width: int, height: int, rgb: bytes | bytearray) -> bytes:
    """Encode 8-bit RGB rows (``width*height*3`` bytes) as a PNG."""
    stride = width * 3
    if len(rgb) != stride * height:
        raise ValueError("RGB buffer size does not match width*height*3")
    raw = b"".join(b"\x00" + bytes(rgb[y * stride:(y + 1) * stride]) for y in range(height))
    data = (PNG_SIGNATURE + _chunk(b"IHDR", struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0))
            + _chunk(b"IDAT", zlib.compress(raw, 6)) + _chunk(b"IEND", b""))
    png_dimensions(data)
    return data


def png_dimensions(data: bytes) -> tuple[int, int]:
    """Validate the PNG signature and IHDR; return ``(width, height)``."""
    if data[:8] != PNG_SIGNATURE or data[12:16] != b"IHDR":
        raise ValueError("Not a PNG")
    width, height = struct.unpack(">II", data[16:24])
    if not (1 <= width <= MAX_W and 1 <= height <= MAX_H):
        raise ValueError("PNG dimensions out of bounds")
    return width, height


def _atomic_write(path: str | os.PathLike, data: bytes) -> Path:
    target = Path(path).expanduser()
    target.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(prefix=f".{target.name}.", suffix=".tmp", dir=str(target.parent))
    try:
        with os.fdopen(fd, "wb") as fh:
            fh.write(data)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp, target)
    except BaseException:
        try:
            os.unlink(tmp)
        except OSError:
            pass
        raise
    return target


def _check_dims(width: int, height: int) -> tuple[int, int]:
    width, height = int(width), int(height)
    if not (MIN_DIM <= width <= MAX_W and MIN_DIM <= height <= MAX_H):
        raise ValueError(f"width must be {MIN_DIM}–{MAX_W} and height {MIN_DIM}–{MAX_H} pixels")
    return width, height


_MAGMA = ((0.0, (0, 0, 4)), (0.13, (28, 16, 68)), (0.25, (79, 18, 123)), (0.38, (129, 37, 129)),
          (0.5, (181, 54, 122)), (0.63, (229, 80, 100)), (0.75, (251, 135, 97)),
          (0.88, (254, 194, 135)), (1.0, (252, 253, 191)))


def colormap_lut() -> list[tuple[int, int, int]]:
    """256-entry magma-like perceptual colormap."""
    lut = []
    for i in range(256):
        t = i / 255
        for (t0, c0), (t1, c1) in zip(_MAGMA, _MAGMA[1:]):
            if t0 <= t <= t1:
                u = (t - t0) / (t1 - t0)
                lut.append(tuple(int(round(a + u * (b - a))) for a, b in zip(c0, c1)))
                break
    return lut


# 3x5 bitmap font, rows top to bottom.
_FONT_ROWS = {
    "0": "111101101101111", "1": "010110010010111", "2": "111001111100111", "3": "111001111001111",
    "4": "101101111001001", "5": "111100111001111", "6": "111100111101111", "7": "111001001010010",
    "8": "111101111101111", "9": "111101111001111", "A": "010101111101101", "B": "110101110101110",
    "C": "011100100100011", "D": "110101101101110", "E": "111100110100111", "F": "111100110100100",
    "G": "011100101101011", "H": "101101111101101", "I": "111010010010111", "J": "001001001101010",
    "K": "101101110101101", "L": "100100100100111", "M": "101111111101101", "N": "110101101101101",
    "O": "010101101101010", "P": "110101110100100", "Q": "010101101110011", "R": "110101110101101",
    "S": "011100111001110", "T": "111010010010010", "U": "101101101101111", "V": "101101101101010",
    "W": "101101111111101", "X": "101101010101101", "Y": "101101010010010", "Z": "111001010100111",
    " ": "000000000000000", ".": "000000000000010", "-": "000000111000000", "+": "000010111010000",
    ":": "000010000010000", "%": "101001010100101", "/": "001001010100100", "_": "000000000000111",
    "(": "010100100100010", ")": "010001001001010",
}


class _Canvas:
    """Minimal RGB raster with clipped, alpha-blended primitives."""

    def __init__(self, width: int, height: int, bg: tuple[int, int, int] = (0, 0, 0),
                 data: bytes | None = None):
        self.w, self.h = width, height
        self.buf = bytearray(data) if data is not None else bytearray(bytes(bg) * (width * height))

    def rect(self, x0: float, y0: float, x1: float, y1: float, color, alpha: float = 1.0) -> None:
        x0, x1 = max(0, int(round(min(x0, x1)))), min(self.w, int(round(max(x0, x1))))
        y0, y1 = max(0, int(round(min(y0, y1)))), min(self.h, int(round(max(y0, y1))))
        if x1 <= x0 or y1 <= y0:
            return
        if alpha >= 1.0:
            row = bytes(color) * (x1 - x0)
            for y in range(y0, y1):
                start = (y * self.w + x0) * 3
                self.buf[start:start + len(row)] = row
            return
        a, b = alpha, 1 - alpha
        buf = self.buf
        for y in range(y0, y1):
            for i in range((y * self.w + x0) * 3, (y * self.w + x1) * 3, 3):
                buf[i] = int(buf[i] * b + color[0] * a)
                buf[i + 1] = int(buf[i + 1] * b + color[1] * a)
                buf[i + 2] = int(buf[i + 2] * b + color[2] * a)

    def line(self, x0: float, y0: float, x1: float, y1: float, color, thick: int = 1, alpha: float = 1.0) -> None:
        steps = int(max(abs(x1 - x0), abs(y1 - y0))) + 1
        half = thick / 2
        for i in range(steps + 1):
            t = i / steps
            x, y = x0 + (x1 - x0) * t, y0 + (y1 - y0) * t
            self.rect(x - half, y - half, x + half, y + half, color, alpha)

    def text(self, x: float, y: float, s: str, color, scale: int = 2) -> None:
        cx = int(x)
        for ch in s.upper():
            rows = _FONT_ROWS.get(ch, _FONT_ROWS[" "])
            for r in range(5):
                for c in range(3):
                    if rows[r * 3 + c] == "1":
                        self.rect(cx + c * scale, y + r * scale, cx + (c + 1) * scale, y + (r + 1) * scale, color)
            cx += 4 * scale

    @staticmethod
    def text_width(s: str, scale: int = 2) -> int:
        return len(s) * 4 * scale - scale

    def png(self) -> bytes:
        return encode_png(self.w, self.h, self.buf)


def collect_media_candidates(*results: dict[str, Any]) -> list[dict[str, Any]]:
    """Collect deduplicated ``_media_candidates`` image descriptors from render/analysis dicts."""
    seen: set[str] = set()
    out: list[dict[str, Any]] = []
    for res in results:
        if not isinstance(res, dict):
            continue
        for item in res.get("_media_candidates") or ():
            if not isinstance(item, dict):
                continue
            path = item.get("path")
            if not isinstance(path, str) or not path or path in seen:
                continue
            seen.add(path)
            out.append(dict(item))
    return out


def _finish(png: bytes, out_path: str | os.PathLike | None, return_base64: bool,
            extra: dict[str, Any], *, media_kind: str | None = None) -> dict[str, Any]:
    width, height = png_dimensions(png)
    out: dict[str, Any] = {"width": width, "height": height, "bytes": len(png), "mime_type": "image/png", **extra}
    media: list[dict[str, Any]] = []
    if out_path is not None:
        atomic_write_fn = _attr("_atomic_write", _atomic_write)
        saved = str(atomic_write_fn(out_path, png))
        out["path"] = saved
        if media_kind:
            media.append({
                "kind": media_kind,
                "path": saved,
                "mime_type": "image/png",
                "width": width,
                "height": height,
            })
    out["_media_candidates"] = media
    if return_base64 or out_path is None:
        out["base64"] = base64.b64encode(png).decode("ascii")
    return out


def _freq_label(f: float) -> str:
    return f"{f / 1000:g}K" if f >= 1000 else f"{f:g}"


def _time_label(t: float, step: float) -> str:
    if step < 1:
        return f"{t:.1f}"
    return f"{int(t // 60)}:{int(t % 60):02d}"


def _time_step(seconds: float) -> float:
    for step in (0.5, 1, 2, 5, 10, 15, 30, 60, 120, 300):
        if seconds / step <= 10:
            return step
    return 600.0


_LEFT, _BOTTOM = 36, 16
_BG = (14, 14, 20)
_GRID = (200, 200, 210)
_TEXT = (190, 190, 200)


def render_spectrogram_png(audio: str | os.PathLike, out_path: str | os.PathLike | None = None, *,
                           width: int = 1024, height: int = 384, min_hz: float = 25.0,
                           max_hz: float = 18000.0, db_range: float = 90.0,
                           markers: Sequence[Any] | None = None,
                           return_base64: bool = False) -> dict[str, Any]:
    """Log-frequency spectrogram of a WAV as a 24-bit PNG (magma-like colours).

    Gridlines mark 50 Hz…10 kHz and time; ``markers`` (seconds) draw cyan
    section lines. Writes ``out_path`` atomically when given; returns
    ``base64`` when asked or when there is no ``out_path``. Silent or very
    short audio renders black instead of failing.
    """
    import numpy as np

    read_audio_fn = _attr("_read_audio", _read_audio)
    width, height = _check_dims(width, height)
    min_hz, max_hz, db_range = (_finite(min_hz, "min_hz"), _finite(max_hz, "max_hz"),
                                _finite(db_range, "db_range"))
    if not 10 <= min_hz < max_hz:
        raise ValueError("Need 10 <= min_hz < max_hz")
    if not 20 <= db_range <= 160:
        raise ValueError("db_range must be 20–160 dB")
    x, rate = read_audio_fn(audio)
    mono = x.mean(axis=1)
    del x
    n = len(mono)
    seconds = n / rate
    max_hz = min(max_hz, rate / 2 * 0.999)
    if max_hz <= min_hz:
        raise ValueError("max_hz must exceed min_hz below Nyquist")
    pw, ph = width - _LEFT, height - _BOTTOM
    n_fft = 4096 if rate >= 32000 else 2048
    n_fft = min(n_fft, max(256, 2 ** int(math.floor(math.log2(max(n, 256))))))
    silent = max(float(mono.max()), -float(mono.min())) < 1e-9
    padded = np.pad(mono, (n_fft // 2, n_fft // 2))
    del mono
    starts = np.linspace(0, max(0, n - 1), pw).astype(np.int64)
    window = np.hanning(n_fft)
    freqs = np.fft.rfftfreq(n_fft, 1 / rate)
    edges = np.exp(np.linspace(math.log(max_hz), math.log(min_hz), ph + 1))  # top row first
    hi_e, lo_e = edges[:-1], edges[1:]
    lo_idx = np.searchsorted(freqs, lo_e)
    hi_idx = np.searchsorted(freqs, hi_e)
    counts = hi_idx - lo_idx
    nearest = np.clip(np.round(np.sqrt(lo_e * hi_e) / (rate / n_fft)).astype(np.int64), 0, len(freqs) - 1)
    image = np.zeros((ph, pw))
    for c0 in range(0, pw, 256):
        idx = starts[c0:c0 + 256, None] + np.arange(n_fft)[None, :]
        spec = np.abs(np.fft.rfft(padded[idx] * window, axis=1)) ** 2
        cs = np.concatenate([np.zeros((spec.shape[0], 1)), np.cumsum(spec, axis=1)], axis=1)
        mean = (cs[:, hi_idx] - cs[:, lo_idx]) / np.maximum(counts, 1)
        mean = np.where(counts > 0, mean, spec[:, nearest])
        image[:, c0:c0 + 256] = mean.T
    if silent:
        norm = np.zeros_like(image)
    else:
        db = 10 * np.log10(np.maximum(image, 1e-30))
        top = float(db.max())
        norm = np.clip((db - (top - db_range)) / db_range, 0.0, 1.0)
    norm = np.nan_to_num(norm, nan=0.0)
    lut = np.array(colormap_lut(), dtype=np.uint8)
    rgb = np.empty((height, width, 3), dtype=np.uint8)
    rgb[:] = _BG
    rgb[:ph, _LEFT:] = lut[(norm * 255).astype(np.uint8)]
    canvas = _Canvas(width, height, data=rgb.tobytes())

    span = math.log(max_hz / min_hz)
    for f in (50, 100, 200, 500, 1000, 2000, 5000, 10000):
        if min_hz < f < max_hz:
            y = (math.log(max_hz / f) / span) * ph
            canvas.rect(_LEFT, y, width, y + 1, _GRID, 0.28)
            label = _freq_label(f)
            canvas.text(_LEFT - 3 - _Canvas.text_width(label), max(0, min(ph - 10, y - 5)), label, _TEXT)
    if seconds > 0:
        step = _time_step(seconds)
        t = 0.0
        while t <= seconds + 1e-9:
            xpix = _LEFT + t / seconds * (pw - 1)
            canvas.rect(xpix, 0, xpix + 1, ph, _GRID, 0.18)
            label = _time_label(t, step)
            lx = min(width - _Canvas.text_width(label), max(0, xpix - _Canvas.text_width(label) / 2))
            canvas.text(lx, ph + 3, label, _TEXT)
            t += step
        for m in markers or ():
            mt, _ = _marker_time(m)
            if 0 <= mt <= seconds:
                xpix = _LEFT + mt / seconds * (pw - 1)
                canvas.rect(xpix, 0, xpix + 2, ph, (90, 220, 255), 0.85)
    finish_fn = _attr("_finish", _finish)
    return finish_fn(canvas.png(), out_path, return_base64,
                     {"seconds": round(seconds, 3), "sample_rate": rate, "min_hz": min_hz,
                      "max_hz": round(max_hz, 1), "db_range": db_range, "silent": silent},
                     media_kind="spectrogram_png")


def render_section_comparison_png(analysis: dict[str, Any] | str | os.PathLike,
                                  out_path: str | os.PathLike | None = None, *, width: int = 1024,
                                  height: int = 400, return_base64: bool = False,
                                  **analyze_kwargs: Any) -> dict[str, Any]:
    """Section energy bars, loudness envelopes and per-section deltas as a PNG.

    ``analysis`` is the result of :func:`analyze_sections` (or a WAV path, then
    ``analyze_kwargs`` go to it). Orange is the mix, cyan the reference. The
    bottom strip shows mix-minus-reference energy per section (green up, red
    down), or each section against the mix's mean energy when there is no
    reference. Grid lines sit at energy 25/50/75/100.
    """
    analyze_fn = _attr("analyze_sections", analyze_sections)
    width, height = _check_dims(width, height)
    if not isinstance(analysis, dict):
        analysis = analyze_fn(analysis, **analyze_kwargs)
    sections = analysis.get("sections") or []
    if not sections:
        raise ValueError("analysis has no sections")
    ref = analysis.get("reference") or None
    ref_sections = (ref or {}).get("sections") or []
    seconds = max(float(analysis.get("seconds") or 0), float((ref or {}).get("seconds") or 0),
                  float(sections[-1]["end_sec"]))
    seconds = seconds or 1.0
    canvas = _Canvas(width, height, _BG)
    pw = width - _LEFT - 4
    plot_h = height - _BOTTOM
    top_h = int(plot_h * 0.68)
    strip_y0 = top_h + 6
    strip_h = plot_h - strip_y0
    mix_col, ref_col = (255, 150, 60), (80, 210, 255)

    def xpix(t: float) -> float:
        return _LEFT + max(0.0, min(1.0, t / seconds)) * pw

    def ypix(score: float) -> float:
        return 4 + (1 - max(0.0, min(100.0, score)) / 100) * (top_h - 4)

    for g in (25, 50, 75, 100):
        y = ypix(g)
        canvas.rect(_LEFT, y, _LEFT + pw, y + 1, _GRID, 0.15)
        canvas.text(_LEFT - 3 - _Canvas.text_width(str(g)), max(0, y - 5), str(g), _TEXT)
    for s in ref_sections:
        canvas.rect(xpix(s["start_sec"]), ypix(s["energy_score"]), xpix(s["end_sec"]), top_h, ref_col, 0.18)
        canvas.rect(xpix(s["start_sec"]), ypix(s["energy_score"]), xpix(s["end_sec"]),
                    ypix(s["energy_score"]) + 2, ref_col, 0.9)
    for s in sections:
        x0, x1 = xpix(s["start_sec"]), xpix(s["end_sec"])
        canvas.rect(x0 + 1, ypix(s["energy_score"]), x1 - 1, top_h, mix_col, 0.38)
        canvas.rect(x0, 0, x0 + 1, plot_h, _GRID, 0.35)
        label = str(s.get("label", ""))[:14]
        if _Canvas.text_width(label) < (x1 - x0) - 6:
            canvas.text(x0 + 4, 6, label, (235, 235, 240))

    def envelope(info: dict[str, Any] | None, color) -> None:
        env = (info or {}).get("envelope") or {}
        values = env.get("lufs") or []
        hop, start = float(env.get("hop_sec") or 0.5), float(env.get("start_sec") or 0.4)
        prev = None
        for i, v in enumerate(values):
            pt = (xpix(start + i * hop), ypix((float(v) + 50) * 2))  # -50 LUFS -> 0, 0 LUFS -> 100
            if prev is not None:
                canvas.line(prev[0], prev[1], pt[0], pt[1], color, 2)
            prev = pt

    envelope(ref, ref_col)
    envelope(analysis, mix_col)

    # Delta strip.
    zero = strip_y0 + strip_h / 2
    canvas.rect(_LEFT, strip_y0, _LEFT + pw, strip_y0 + strip_h, (24, 24, 32))
    canvas.rect(_LEFT, zero, _LEFT + pw, zero + 1, _GRID, 0.5)
    if ref_sections:
        deltas = [(s, s["energy_score"] - r["energy_score"]) for s, r in zip(sections, ref_sections)]
        canvas.text(_LEFT + 4, strip_y0 + 3, "MIX - REF", _TEXT)
    else:
        mean = sum(s["energy_score"] for s in sections) / len(sections)
        deltas = [(s, s["energy_score"] - mean) for s in sections]
        canvas.text(_LEFT + 4, strip_y0 + 3, "VS MEAN", _TEXT)
    for s, d in deltas:
        h = max(-1.0, min(1.0, d / 30)) * (strip_h / 2 - 2)
        x0, x1 = xpix(s["start_sec"]) + 3, xpix(s["end_sec"]) - 3
        color = (90, 220, 120) if d >= 0 else (240, 80, 80)
        canvas.rect(x0, zero - max(h, 0), x1, zero - min(h, 0) + 1, color, 0.9)

    step = _time_step(seconds)
    t = 0.0
    while t <= seconds + 1e-9:
        label = _time_label(t, step)
        lx = min(width - _Canvas.text_width(label), max(0, xpix(t) - _Canvas.text_width(label) / 2))
        canvas.text(lx, plot_h + 3, label, _TEXT)
        t += step
    finish_fn = _attr("_finish", _finish)
    return finish_fn(canvas.png(), out_path, return_base64,
                     {"sections": len(sections), "reference_sections": len(ref_sections),
                      "seconds": round(seconds, 3)},
                     media_kind="comparison_png")


render_comparison_png = render_section_comparison_png
