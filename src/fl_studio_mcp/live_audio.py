"""Live audio output capture (Windows WASAPI loopback + input devices) and
two-track spectral masking analysis.

Heavy optional dependencies (`numpy`, `scipy`, `soundfile`, `sounddevice`) are
imported lazily so the core MCP server starts without the `[audio]` extra.
Windows WASAPI loopback uses pure-stdlib `ctypes` COM bindings — no extra
packages required.
"""

from __future__ import annotations

import logging
import math
import os
import struct
import sys
import tempfile
import threading
import time
from pathlib import Path
from typing import Any
from uuid import UUID, uuid4

log = logging.getLogger(__name__)

CAPTURE_BACKENDS = ("auto", "wasapi_process", "wasapi", "coreaudio_tap", "input")

MASKING_BANDS: tuple[tuple[str, int, int, int], ...] = (
    ("Sub", 20, 60, 40),
    ("Low Bass", 60, 120, 85),
    ("Upper Bass", 120, 250, 180),
    ("Low-Mid", 250, 500, 350),
    ("Mid", 500, 1000, 700),
    ("Upper-Mid", 1000, 2500, 1600),
    ("Presence", 2500, 6000, 3800),
    ("Air", 6000, 16000, 10000),
)

_LOOPBACK_HINTS = ("loopback", "blackhole", "soundflower", "vb-audio", "cable output", "stereo mix", "what u hear")

# ---------------------------------------------------------------------------
# Pure-stdlib WAV writer (IEEE float32 stereo/mono — readable by soundfile)
# ---------------------------------------------------------------------------


def _is_digital_silence(raw: bytes) -> bool:
    """True when every byte in a PCM/IEEE-float capture buffer is zero."""
    return raw.count(0) == len(raw)


def write_float32_wav(path: str | Path, raw_f32: bytes, sample_rate: int, channels: int) -> Path:
    """Atomically write a standard IEEE 754 float32 RIFF WAVE file using only stdlib."""
    if channels not in (1, 2):
        raise ValueError("WAV export expects 1 or 2 channels")
    if sample_rate < 4000:
        raise ValueError("sample_rate must be >= 4000 Hz")
    block_align = channels * 4
    if len(raw_f32) % block_align:
        raw_f32 = raw_f32[: len(raw_f32) // block_align * block_align]
    byte_rate = sample_rate * block_align
    data_size = len(raw_f32)
    frames = data_size // block_align
    # WAVE_FORMAT_IEEE_FLOAT (3) requires a `fact` chunk per Microsoft RIFF spec.
    fmt_chunk = struct.pack("<4sIHHIIHH", b"fmt ", 16, 3, channels, sample_rate, byte_rate, block_align, 32)
    fact_chunk = struct.pack("<4sII", b"fact", 4, frames)
    data_header = struct.pack("<4sI", b"data", data_size)
    riff_size = 4 + len(fmt_chunk) + len(fact_chunk) + len(data_header) + data_size
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    staged = out.with_name(f".{out.stem}.flmcp-{uuid4().hex[:8]}.wav.part")
    try:
        with staged.open("wb") as fh:
            fh.write(struct.pack("<4sI4s", b"RIFF", riff_size, b"WAVE"))
            fh.write(fmt_chunk)
            fh.write(fact_chunk)
            fh.write(data_header)
            fh.write(raw_f32)
        os.replace(staged, out)
        staged = None
    finally:
        if staged is not None:
            try:
                staged.unlink(missing_ok=True)
            except OSError:
                log.debug("could not remove partial WAV %s", staged, exc_info=True)
    return out


def _convert_pcm_to_f32_stereo(
    raw: bytes,
    channels: int,
    bits_per_sample: int,
    is_float: bool,
) -> tuple[bytes, int]:
    """Decode interleaved PCM/float bytes to float32 mono (if 1ch) or stereo (if >=2ch)."""
    out_ch = 1 if channels == 1 else 2
    bytes_per_sample = bits_per_sample // 8
    frame_bytes = channels * bytes_per_sample
    if not raw or frame_bytes <= 0:
        return b"", out_ch
    frame_count = len(raw) // frame_bytes
    raw = raw[: frame_count * frame_bytes]

    # Fast path: already float32 mono or stereo.
    if is_float and bits_per_sample == 32 and channels in (1, 2):
        return raw, channels

    try:
        import numpy as np
    except ImportError as exc:
        raise RuntimeError(
            f"Converting WASAPI format (float={is_float}, bits={bits_per_sample}, ch={channels}) "
            "requires `numpy`. Install with: pip install \"flmcp-studio[audio]\""
        ) from exc

    if is_float and bits_per_sample == 32:
        arr = np.frombuffer(raw, dtype="<f4").reshape(frame_count, channels)
    elif is_float and bits_per_sample == 64:
        arr = np.frombuffer(raw, dtype="<f8").reshape(frame_count, channels).astype(np.float32)
    elif not is_float and bits_per_sample == 16:
        arr = np.frombuffer(raw, dtype="<i2").reshape(frame_count, channels).astype(np.float32) / 32768.0
    elif not is_float and bits_per_sample == 32:
        arr = np.frombuffer(raw, dtype="<i4").reshape(frame_count, channels).astype(np.float32) / 2147483648.0
    elif not is_float and bits_per_sample == 24:
        b = np.frombuffer(raw, dtype=np.uint8).reshape(frame_count * channels, 3)
        padded = np.zeros((len(b), 4), dtype=np.uint8)
        padded[:, 1:4] = b
        arr = (padded.view("<i4").reshape(frame_count, channels).astype(np.float32)) / 2147483648.0
    else:
        raise ValueError(f"Unsupported WASAPI sample format: float={is_float}, bits={bits_per_sample}")

    if channels > 2:
        from .loudness import downmix_to_stereo

        arr = np.ascontiguousarray(downmix_to_stereo(arr, keep_mono=False, normalize="peak"), dtype="<f4")
    else:
        arr = np.ascontiguousarray(arr, dtype="<f4")
    return arr.tobytes(), out_ch


# ---------------------------------------------------------------------------
# Capture signal quality & provenance helpers (pure-stdlib fallback, lazy numpy)
# ---------------------------------------------------------------------------

def _read_wav_samples_for_quality(path: Path) -> tuple[Any, int] | None:
    """Decode WAV audio for signal-quality metrics (returns `(float_samples_2d_or_list, channels)` or None).

    Uses numpy lazily when available; falls back to pure-stdlib parsing for IEEE float32
    and PCM16/24/32 WAVs so core server environments without `[audio]` still work.
    """
    if not path.is_file():
        return None
    try:
        raw_file = path.read_bytes()
    except OSError:
        return None
    if len(raw_file) < 44 or raw_file[:4] != b"RIFF" or raw_file[8:12] != b"WAVE":
        return None

    fmt_tag: int | None = None
    channels = 0
    bits = 0
    data_bytes: bytes | None = None
    pos = 12
    total = len(raw_file)
    while pos + 8 <= total:
        chunk_id = raw_file[pos:pos + 4]
        (chunk_size,) = struct.unpack_from("<I", raw_file, pos + 4)
        body_start = pos + 8
        body_end = min(total, body_start + chunk_size)
        if chunk_id == b"fmt " and body_end - body_start >= 16:
            w_tag, n_ch, _sr, _avg, _align, bps = struct.unpack_from("<HHIIHH", raw_file, body_start)
            if w_tag == 0xFFFE and body_end - body_start >= 40:
                sub = UUID(bytes_le=raw_file[body_start + 24:body_start + 40])
                if sub == UUID("00000003-0000-0010-8000-00AA00389B71"):
                    w_tag = 3
                elif sub == UUID("00000001-0000-0010-8000-00AA00389B71"):
                    w_tag = 1
            fmt_tag, channels, bits = w_tag, n_ch, bps
        elif chunk_id == b"data":
            data_bytes = raw_file[body_start:body_end]
        pos = body_start + chunk_size + (chunk_size & 1)

    if fmt_tag not in (1, 3) or channels <= 0 or bits not in (16, 24, 32, 64) or data_bytes is None:
        return None
    sample_bytes = bits // 8
    frame_bytes = channels * sample_bytes
    if frame_bytes <= 0:
        return None
    n_frames = len(data_bytes) // frame_bytes
    if n_frames <= 0:
        return [], channels
    data_bytes = data_bytes[:n_frames * frame_bytes]

    try:
        import numpy as np

        if fmt_tag == 3 and bits == 32:
            arr = np.frombuffer(data_bytes, dtype="<f4").astype(np.float64)
        elif fmt_tag == 3 and bits == 64:
            arr = np.frombuffer(data_bytes, dtype="<f8")
        elif fmt_tag == 1 and bits == 16:
            arr = np.frombuffer(data_bytes, dtype="<i2").astype(np.float64) / 32768.0
        elif fmt_tag == 1 and bits == 32:
            arr = np.frombuffer(data_bytes, dtype="<i4").astype(np.float64) / 2147483648.0
        elif fmt_tag == 1 and bits == 24:
            u8 = np.frombuffer(data_bytes, dtype=np.uint8).reshape(n_frames * channels, 3)
            padded = np.zeros((len(u8), 4), dtype=np.uint8)
            padded[:, 1:4] = u8
            arr = padded.view("<i4").ravel().astype(np.float64) / 2147483648.0
        else:
            return None
        return arr.reshape(n_frames, channels), channels
    except ImportError:
        import array

        if fmt_tag == 3 and bits == 32:
            vals = array.array("f")
            vals.frombytes(data_bytes)
            if sys.byteorder != "little":
                vals.byteswap()
            return vals, channels
        if fmt_tag == 1 and bits == 16:
            raw_i = array.array("h")
            raw_i.frombytes(data_bytes)
            if sys.byteorder != "little":
                raw_i.byteswap()
            return [v / 32768.0 for v in raw_i], channels
        if fmt_tag == 1 and bits == 32:
            raw_i4 = array.array("i")
            raw_i4.frombytes(data_bytes)
            if sys.byteorder != "little":
                raw_i4.byteswap()
            return [v / 2147483648.0 for v in raw_i4], channels
        if fmt_tag == 1 and bits == 24:
            out_vals: list[float] = []
            for i in range(0, len(data_bytes), 3):
                out_vals.append(int.from_bytes(data_bytes[i:i + 3], "little", signed=True) / 8388608.0)
            return out_vals, channels
        return None


def _compute_signal_quality(
    samples: Any,
    channels: int,
    *,
    silence_threshold: float = 1e-5,
    clip_threshold: float = 0.9999,
) -> dict[str, Any]:
    """Compute lightweight capture signal-quality metrics from already-decoded samples."""
    if hasattr(samples, "ndim"):  # numpy array (n_frames, channels)
        import numpy as np

        arr = samples.reshape(-1, max(1, channels)) if samples.ndim == 1 else samples
        n_frames = int(arr.shape[0])
        if n_frames == 0:
            return {"rms_db": None, "peak_db": None, "silence_ratio": 1.0, "clipping_samples": 0, "usable": False}
        arr_f64 = arr.astype(np.float64, copy=False)
        non_finite_mask = ~np.isfinite(arr_f64)
        non_finite = int(np.sum(non_finite_mask))
        clean = np.where(non_finite_mask, 0.0, arr_f64)
        abs_clean = np.abs(clean)
        rms = float(np.sqrt(np.mean(clean * clean)))
        peak = float(np.max(abs_clean))
        frame_peak = np.max(abs_clean, axis=1)
        silence_ratio = round(float(np.mean(frame_peak < silence_threshold)), 4)
        clipping = int(np.sum(abs_clean >= clip_threshold)) + non_finite
    else:
        total_samples = len(samples)
        n_frames = total_samples // max(1, channels)
        if n_frames <= 0:
            return {"rms_db": None, "peak_db": None, "silence_ratio": 1.0, "clipping_samples": 0, "usable": False}
        sq_sum = 0.0
        peak = 0.0
        clipping = 0
        silent_frames = 0
        for f_idx in range(n_frames):
            base = f_idx * channels
            f_peak = 0.0
            for ch in range(channels):
                v = float(samples[base + ch])
                if not math.isfinite(v):
                    clipping += 1
                    continue
                av = abs(v)
                sq_sum += v * v
                if av > f_peak:
                    f_peak = av
                if av >= clip_threshold:
                    clipping += 1
            if f_peak > peak:
                peak = f_peak
            if f_peak < silence_threshold:
                silent_frames += 1
        rms = math.sqrt(sq_sum / (n_frames * channels))
        silence_ratio = round(silent_frames / n_frames, 4)

    rms_db = round(20.0 * math.log10(rms), 2) if rms > 1e-12 else None
    peak_db = round(20.0 * math.log10(peak), 2) if peak > 1e-12 else None
    usable = bool(
        ((rms_db is not None and rms_db > -70.0) or (peak_db is not None and peak_db > -55.0))
        and silence_ratio < 0.999
    )
    return {
        "rms_db": rms_db,
        "peak_db": peak_db,
        "silence_ratio": silence_ratio,
        "clipping_samples": clipping,
        "usable": usable,
    }


def _signal_quality_from_f32_bytes(
    raw_f32: bytes,
    channels: int,
    *,
    silent_hint: bool | None = None,
) -> dict[str, Any]:
    """Compute signal quality directly from in-memory float32 interleaved bytes (no disk re-read)."""
    block_align = max(1, channels) * 4
    n_frames = len(raw_f32) // block_align
    if n_frames <= 0:
        return {"rms_db": None, "peak_db": None, "silence_ratio": 1.0, "clipping_samples": 0, "usable": False}
    if silent_hint is True and _is_digital_silence(raw_f32):
        return {"rms_db": None, "peak_db": None, "silence_ratio": 1.0, "clipping_samples": 0, "usable": False}
    trimmed = raw_f32[: n_frames * block_align]
    try:
        import numpy as np

        arr = np.frombuffer(trimmed, dtype="<f4").reshape(n_frames, channels)
        return _compute_signal_quality(arr, channels)
    except ImportError:
        import array

        vals = array.array("f")
        vals.frombytes(trimmed)
        if sys.byteorder != "little":
            vals.byteswap()
        return _compute_signal_quality(vals, channels)


def measure_signal_quality(
    wav_path: str | Path | None,
    *,
    silent_hint: bool | None = None,
    silence_threshold: float = 1e-5,
    clip_threshold: float = 0.9999,
) -> dict[str, Any]:
    """Compute lightweight capture signal-quality metrics (`rms_db`, `peak_db`, `silence_ratio`, `clipping_samples`, `usable`).

    Gracefully falls back to `silent_hint` when `wav_path` is missing or not a valid RIFF WAV
    (e.g. mocked capture files in unit tests).
    """
    decoded = _read_wav_samples_for_quality(Path(wav_path)) if wav_path is not None else None
    if decoded is None:
        if silent_hint is None:
            return {
                "rms_db": None,
                "peak_db": None,
                "silence_ratio": 1.0,
                "clipping_samples": 0,
                "usable": False,
            }
        is_silent = bool(silent_hint)
        return {
            "rms_db": None,
            "peak_db": None,
            "silence_ratio": 1.0 if is_silent else 0.0,
            "clipping_samples": 0,
            "usable": not is_silent,
        }

    samples, channels = decoded
    return _compute_signal_quality(
        samples,
        channels,
        silence_threshold=silence_threshold,
        clip_threshold=clip_threshold,
    )


def _make_capture_provenance(
    *,
    backend: str,
    isolated_to_fl: bool,
    fl_pid: int | None,
    fallback_used: bool,
    fallback_reason: str | None,
    wav_path: str | Path | None,
    silent_hint: bool | None = None,
    signal_quality: dict[str, Any] | None = None,
) -> dict[str, Any]:
    return {
        "backend": backend,
        "isolated_to_fl": bool(isolated_to_fl),
        "fl_pid": int(fl_pid) if fl_pid is not None and int(fl_pid) > 0 else None,
        "fallback_used": bool(fallback_used),
        "fallback_reason": fallback_reason,
        "signal_quality": (
            dict(signal_quality)
            if isinstance(signal_quality, dict)
            else measure_signal_quality(wav_path, silent_hint=silent_hint)
        ),
    }


def _find_ambiguous_windows_fl_pids(wpl: Any) -> list[int]:
    """Return sorted root FL Studio PIDs when >1 independent FL instances are running on Windows."""
    if sys.platform != "win32":
        return []
    # Do not query the live OS process list when tests have monkeypatched find_fl_pid_windows.
    if getattr(wpl.find_fl_pid_windows, "__module__", "") != wpl.__name__:
        return []
    procs = None
    try:
        procs = wpl._toolhelp_processes()
    except Exception:
        procs = None
    if procs is None:
        try:
            procs = wpl._tasklist_processes()
        except Exception:
            procs = None
    if not procs:
        return []
    fl = {pid: parent for pid, parent, name in procs if name.strip().casefold() in wpl.FL_PROCESS_NAMES and pid > 0}
    roots = sorted(pid for pid, parent in fl.items() if parent not in fl)
    return roots if len(roots) > 1 else []


# ---------------------------------------------------------------------------
# Windows WASAPI loopback via pure-stdlib ctypes COM
# ---------------------------------------------------------------------------

def _wasapi_available() -> bool:
    return sys.platform == "win32"


def _guid_bytes(text: str):
    import ctypes
    return (ctypes.c_byte * 16).from_buffer_copy(UUID(text).bytes_le)


def _vcall(ptr, index: int, restype, argtypes, *args):
    import ctypes
    vtable = ctypes.cast(ptr, ctypes.POINTER(ctypes.c_void_p))[0]
    fn_addr = ctypes.cast(vtable, ctypes.POINTER(ctypes.c_void_p))[index]
    fn = ctypes.WINFUNCTYPE(restype, ctypes.c_void_p, *argtypes)(fn_addr)
    return fn(ptr, *args)


def _release(ptr) -> None:
    import ctypes
    if ptr:
        try:
            _vcall(ptr, 2, ctypes.c_ulong, ())
        except Exception:
            pass


def _check_hr(hr: int, label: str) -> None:
    if hr < 0:
        raise OSError(f"WASAPI {label} failed (HRESULT 0x{hr & 0xFFFFFFFF:08X})")


def _com_init() -> bool:
    import ctypes
    ole32 = ctypes.windll.ole32
    ole32.CoInitializeEx.restype = ctypes.c_long
    ole32.CoInitializeEx.argtypes = [ctypes.c_void_p, ctypes.c_ulong]
    COINIT_MULTITHREADED = 0x0
    RPC_E_CHANGED_MODE = -2147417850  # 0x80010106
    hr = ole32.CoInitializeEx(None, COINIT_MULTITHREADED)
    if hr == RPC_E_CHANGED_MODE:
        return False
    _check_hr(hr, "CoInitializeEx")
    return True


def _device_friendly_name(dev_ptr) -> str:
    import ctypes
    from ctypes import wintypes

    class PROPERTYKEY(ctypes.Structure):
        _fields_ = [("fmtid", ctypes.c_byte * 16), ("pid", wintypes.DWORD)]

    class PROPVARIANT(ctypes.Structure):
        _fields_ = [
            ("vt", wintypes.WORD),
            ("r1", wintypes.WORD),
            ("r2", wintypes.WORD),
            ("r3", wintypes.WORD),
            ("ptr", ctypes.c_void_p),
            ("pad", ctypes.c_void_p),
        ]

    store = ctypes.c_void_p()
    hr = _vcall(dev_ptr, 4, ctypes.c_long, (wintypes.DWORD, ctypes.POINTER(ctypes.c_void_p)),
                0, ctypes.byref(store))  # STGM_READ = 0
    if hr < 0 or not store.value:
        return "Unknown render endpoint"
    try:
        pkey = PROPERTYKEY()
        pkey.fmtid = _guid_bytes("{A45C254E-DF1C-4EFD-8020-67D146A850E0}")
        pkey.pid = 14
        pv = PROPVARIANT()
        hr = _vcall(store.value, 5, ctypes.c_long,
                    (ctypes.POINTER(PROPERTYKEY), ctypes.POINTER(PROPVARIANT)),
                    ctypes.byref(pkey), ctypes.byref(pv))
        if hr < 0:
            return "Unknown render endpoint"
        try:
            if pv.vt == 31 and pv.ptr:  # VT_LPWSTR
                return ctypes.wstring_at(pv.ptr)
            return "Unknown render endpoint"
        finally:
            ctypes.windll.ole32.PropVariantClear(ctypes.byref(pv))
    finally:
        _release(store.value)


def _device_id(dev_ptr) -> str:
    import ctypes
    from ctypes import wintypes
    out = wintypes.LPWSTR()
    hr = _vcall(dev_ptr, 5, ctypes.c_long, (ctypes.POINTER(wintypes.LPWSTR),), ctypes.byref(out))
    if hr < 0 or not out.value:
        return ""
    try:
        return str(out.value)
    finally:
        ctypes.windll.ole32.CoTaskMemFree(out)


def _create_enumerator():
    import ctypes
    ole32 = ctypes.windll.ole32
    ole32.CoCreateInstance.restype = ctypes.c_long
    ole32.CoCreateInstance.argtypes = [
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_ulong, ctypes.c_void_p,
        ctypes.POINTER(ctypes.c_void_p),
    ]
    clsid = _guid_bytes("{BCDE0395-E52F-467C-8E3D-C4579291692E}")
    iid = _guid_bytes("{A95664D2-9614-4F35-A746-DE8DB63617E6}")
    enum_ptr = ctypes.c_void_p()
    CLSCTX_ALL = 0x17
    hr = ole32.CoCreateInstance(ctypes.byref(clsid), None, CLSCTX_ALL, ctypes.byref(iid), ctypes.byref(enum_ptr))
    _check_hr(hr, "CoCreateInstance(MMDeviceEnumerator)")
    return enum_ptr.value


def list_wasapi_render_devices() -> list[dict[str, Any]]:
    """List active Windows WASAPI render endpoints usable for loopback capture."""
    if not _wasapi_available():
        return []
    import ctypes
    from ctypes import wintypes

    did_init = _com_init()
    enum_ptr = None
    coll_ptr = None
    default_ptr = None
    try:
        enum_ptr = _create_enumerator()
        default_id = ""
        d = ctypes.c_void_p()
        if _vcall(enum_ptr, 4, ctypes.c_long, (ctypes.c_int, ctypes.c_int, ctypes.POINTER(ctypes.c_void_p)),
                  0, 0, ctypes.byref(d)) >= 0 and d.value:
            default_ptr = d.value
            default_id = _device_id(default_ptr)
        c = ctypes.c_void_p()
        DEVICE_STATE_ACTIVE = 0x1
        hr = _vcall(enum_ptr, 3, ctypes.c_long,
                    (ctypes.c_int, wintypes.DWORD, ctypes.POINTER(ctypes.c_void_p)),
                    0, DEVICE_STATE_ACTIVE, ctypes.byref(c))
        _check_hr(hr, "EnumAudioEndpoints")
        coll_ptr = c.value
        count = wintypes.UINT(0)
        _check_hr(_vcall(coll_ptr, 3, ctypes.c_long, (ctypes.POINTER(wintypes.UINT),), ctypes.byref(count)),
                  "IMMDeviceCollection.GetCount")
        devices = []
        for idx in range(count.value):
            item = ctypes.c_void_p()
            if _vcall(coll_ptr, 4, ctypes.c_long,
                      (wintypes.UINT, ctypes.POINTER(ctypes.c_void_p)),
                      idx, ctypes.byref(item)) < 0 or not item.value:
                continue
            try:
                dev_id = _device_id(item.value)
                devices.append({
                    "index": idx,
                    "name": _device_friendly_name(item.value),
                    "backend": "wasapi_loopback",
                    "is_default": bool(default_id and dev_id == default_id),
                })
            finally:
                _release(item.value)
        return devices
    finally:
        _release(default_ptr)
        _release(coll_ptr)
        _release(enum_ptr)
        if did_init:
            ctypes.windll.ole32.CoUninitialize()


def _parse_waveformat(fmt_ptr: int) -> tuple[int, int, int, bool]:
    """Return (channels, sample_rate, bits_per_sample, is_float) from WAVEFORMATEX*."""
    import ctypes
    header = ctypes.string_at(fmt_ptr, 18)
    w_tag, n_ch, n_sr, _avg, _align, bps, cb_size = struct.unpack("<HHIIHHH", header)
    if w_tag == 3:  # WAVE_FORMAT_IEEE_FLOAT
        return n_ch, n_sr, bps, True
    if w_tag == 1:  # WAVE_FORMAT_PCM
        return n_ch, n_sr, bps, False
    if w_tag == 0xFFFE and cb_size >= 22:  # WAVE_FORMAT_EXTENSIBLE
        ext = ctypes.string_at(fmt_ptr + 18, 22)
        _valid_bits, _chan_mask = struct.unpack_from("<HI", ext, 0)
        sub_guid = UUID(bytes_le=ext[6:22])
        if sub_guid == UUID("00000003-0000-0010-8000-00AA00389B71"):
            return n_ch, n_sr, bps, True
        if sub_guid == UUID("00000001-0000-0010-8000-00AA00389B71"):
            return n_ch, n_sr, bps, False
        raise ValueError(f"Unsupported WAVEFORMATEXTENSIBLE subtype: {sub_guid}")
    raise ValueError(f"Unsupported WAVEFORMATEX tag: 0x{w_tag:04X}")


def _pump_wasapi_capture(
    cap_ptr: int, seconds: float, sample_rate: int, frame_bytes: int, vcall,
) -> tuple[bytes, int, int]:
    """Place endpoint or process packets on a fixed-length timeline.

    Only frames supplied by WASAPI count toward captured_frames, including
    explicit SILENT packets. The output also includes gaps and trailing silence.
    """
    import ctypes
    from ctypes import wintypes

    AUDCLNT_BUFFERFLAGS_SILENT = 0x2
    AUDCLNT_BUFFERFLAGS_TIMESTAMP_ERROR = 0x4
    poll = 0.01
    poll_frames = round(poll * sample_rate)
    target_frames = max(1, round(seconds * sample_rate))
    chunks: list[bytes] = []
    cursor = captured_frames = non_silent_packets = 0
    expected_pos = None
    last_empty = 0
    pkt_len = wintypes.UINT()
    data_ptr = ctypes.c_void_p()
    n_frames = wintypes.UINT()
    flags = wintypes.DWORD()
    dev_pos = ctypes.c_ulonglong()
    qpc_pos = ctypes.c_ulonglong()

    started = time.monotonic()
    while cursor < target_frames:
        _check_hr(
            vcall(cap_ptr, 5, ctypes.c_long, (ctypes.POINTER(wintypes.UINT),), ctypes.byref(pkt_len)),
            "GetNextPacketSize",
        )
        elapsed = round((time.monotonic() - started) * sample_rate)
        n_frames.value = 0
        if pkt_len.value:
            _check_hr(
                vcall(cap_ptr, 3, ctypes.c_long,
                      (ctypes.POINTER(ctypes.c_void_p), ctypes.POINTER(wintypes.UINT),
                       ctypes.POINTER(wintypes.DWORD), ctypes.POINTER(ctypes.c_ulonglong),
                       ctypes.POINTER(ctypes.c_ulonglong)),
                      ctypes.byref(data_ptr), ctypes.byref(n_frames), ctypes.byref(flags),
                      ctypes.byref(dev_pos), ctypes.byref(qpc_pos)),
                "GetBuffer",
            )
        count = n_frames.value
        if not count:  # GetBuffer may itself report an empty queue.
            if elapsed >= target_frames:
                break
            last_empty = elapsed
            time.sleep(poll)
            continue
        try:
            # Device positions are frame offsets with an arbitrary origin. Rebase
            # on reset and discard bad timestamps on both sides of a delta.
            pos = None if flags.value & AUDCLNT_BUFFERFLAGS_TIMESTAMP_ERROR else dev_pos.value
            gap = 0
            if pos is not None and expected_pos is not None:
                gap = max(0, pos - expected_pos)
            expected_pos = None if pos is None else pos + count

            # Some devices pause their clock during silence. Estimate packet
            # start from its end, bounded by the last empty poll so a late
            # thread draining a backlog doesn't insert spurious silence.
            if not gap:
                start = min(elapsed - count, last_empty)
                if start - cursor >= poll_frames:
                    gap = start - cursor
            if gap:
                gap = min(gap, target_frames - cursor)
                chunks.append(bytes(gap * frame_bytes))
                cursor += gap

            keep = min(count, target_frames - cursor)
            if keep and data_ptr.value and not flags.value & AUDCLNT_BUFFERFLAGS_SILENT:
                chunks.append(ctypes.string_at(data_ptr.value, keep * frame_bytes))
                non_silent_packets += 1
            else:
                chunks.append(bytes(keep * frame_bytes))
            captured_frames += keep
            cursor += keep
        finally:
            vcall(cap_ptr, 4, ctypes.c_long, (wintypes.UINT,), count)

    chunks.append(bytes((target_frames - cursor) * frame_bytes))
    return b"".join(chunks), captured_frames, non_silent_packets


def capture_wasapi_loopback(
    seconds: float,
    output_path: str | Path,
    device_name: str | int | None = None,
) -> dict[str, Any]:
    """Record live desktop/FL audio on Windows via WASAPI shared-mode loopback."""
    if not _wasapi_available():
        raise RuntimeError("WASAPI loopback is only available on Windows")
    import ctypes
    from ctypes import wintypes

    did_init = _com_init()
    enum_ptr = coll_ptr = dev_ptr = client_ptr = cap_ptr = None
    fmt_ptr = ctypes.c_void_p()
    started = False
    try:
        enum_ptr = _create_enumerator()
        needle = device_name.strip().casefold() if isinstance(device_name, str) else ""
        if device_name is None or (isinstance(device_name, str) and not needle):
            d = ctypes.c_void_p()
            _check_hr(
                _vcall(enum_ptr, 4, ctypes.c_long,
                       (ctypes.c_int, ctypes.c_int, ctypes.POINTER(ctypes.c_void_p)),
                       0, 0, ctypes.byref(d)),
                "GetDefaultAudioEndpoint",
            )
            dev_ptr = d.value
        else:
            c = ctypes.c_void_p()
            _check_hr(
                _vcall(enum_ptr, 3, ctypes.c_long,
                       (ctypes.c_int, wintypes.DWORD, ctypes.POINTER(ctypes.c_void_p)),
                       0, 0x1, ctypes.byref(c)),
                "EnumAudioEndpoints",
            )
            coll_ptr = c.value
            count = wintypes.UINT(0)
            _check_hr(_vcall(coll_ptr, 3, ctypes.c_long, (ctypes.POINTER(wintypes.UINT),), ctypes.byref(count)),
                      "GetCount")
            for idx in range(count.value):
                item = ctypes.c_void_p()
                if _vcall(coll_ptr, 4, ctypes.c_long,
                          (wintypes.UINT, ctypes.POINTER(ctypes.c_void_p)),
                          idx, ctypes.byref(item)) < 0 or not item.value:
                    continue
                try:
                    fname = _device_friendly_name(item.value)
                except Exception:
                    _release(item.value)
                    raise
                if (isinstance(device_name, int) and idx == device_name) or (
                    isinstance(device_name, str) and needle in fname.casefold()
                ):
                    dev_ptr = item.value
                    break
                _release(item.value)
            if not dev_ptr:
                raise ValueError(f"No active Windows render device matches {device_name!r}")

        resolved_name = _device_friendly_name(dev_ptr)
        iid_client = _guid_bytes("{1CB9AD4C-DBFA-4C32-B178-C2F568A703B2}")
        ac = ctypes.c_void_p()
        _check_hr(
            _vcall(dev_ptr, 3, ctypes.c_long,
                   (ctypes.c_void_p, wintypes.DWORD, ctypes.c_void_p, ctypes.POINTER(ctypes.c_void_p)),
                   ctypes.byref(iid_client), 0x17, None, ctypes.byref(ac)),
            "IMMDevice.Activate(IAudioClient)",
        )
        client_ptr = ac.value
        _check_hr(
            _vcall(client_ptr, 8, ctypes.c_long, (ctypes.POINTER(ctypes.c_void_p),), ctypes.byref(fmt_ptr)),
            "IAudioClient.GetMixFormat",
        )
        channels, sample_rate, bps, is_float = _parse_waveformat(fmt_ptr.value)
        frame_bytes = channels * (bps // 8)
        AUDCLNT_SHAREMODE_SHARED = 0
        AUDCLNT_STREAMFLAGS_LOOPBACK = 0x00020000
        buffer_100ns = 10_000_000  # 1 second ring buffer
        _check_hr(
            _vcall(client_ptr, 3, ctypes.c_long,
                   (ctypes.c_int, wintypes.DWORD, ctypes.c_longlong, ctypes.c_longlong,
                    ctypes.c_void_p, ctypes.c_void_p),
                   AUDCLNT_SHAREMODE_SHARED, AUDCLNT_STREAMFLAGS_LOOPBACK,
                   buffer_100ns, 0, fmt_ptr.value, None),
            "IAudioClient.Initialize(LOOPBACK)",
        )
        iid_cap = _guid_bytes("{C8ADBD64-E71E-48A0-A4DE-185C395CD317}")
        cc = ctypes.c_void_p()
        _check_hr(
            _vcall(client_ptr, 14, ctypes.c_long,
                   (ctypes.c_void_p, ctypes.POINTER(ctypes.c_void_p)),
                   ctypes.byref(iid_cap), ctypes.byref(cc)),
            "IAudioClient.GetService(IAudioCaptureClient)",
        )
        cap_ptr = cc.value
        _check_hr(_vcall(client_ptr, 10, ctypes.c_long, ()), "IAudioClient.Start")
        started = True

        raw, captured_frames, non_silent_packets = _pump_wasapi_capture(
            cap_ptr, seconds, sample_rate, frame_bytes, _vcall,
        )
        f32_bytes, out_ch = _convert_pcm_to_f32_stereo(raw, channels, bps, is_float)
        saved = write_float32_wav(output_path, f32_bytes, sample_rate, out_ch)
        silent = non_silent_packets == 0 or _is_digital_silence(raw) or _is_digital_silence(f32_bytes)
        sig_quality = _signal_quality_from_f32_bytes(f32_bytes, out_ch, silent_hint=silent)
        return {
            "ok": True,
            "backend": "wasapi_loopback",
            "device": resolved_name,
            "path": str(saved),
            "sample_rate": sample_rate,
            "channels": out_ch,
            "source_channels": channels,
            "seconds": round(len(raw) // frame_bytes / sample_rate, 3),
            "captured_frames": captured_frames,
            "silent_capture": silent,
            "capture_provenance": _make_capture_provenance(
                backend="wasapi_loopback",
                isolated_to_fl=False,
                fl_pid=None,
                fallback_used=False,
                fallback_reason=None,
                wav_path=saved,
                silent_hint=silent,
                signal_quality=sig_quality,
            ),
        }
    finally:
        if started and client_ptr:
            try:
                _vcall(client_ptr, 11, ctypes.c_long, ())
            except Exception:
                pass
        if fmt_ptr.value:
            ctypes.windll.ole32.CoTaskMemFree(fmt_ptr)
        _release(cap_ptr)
        _release(client_ptr)
        _release(dev_ptr)
        _release(coll_ptr)
        _release(enum_ptr)
        if did_init:
            ctypes.windll.ole32.CoUninitialize()


# ---------------------------------------------------------------------------
# Cross-platform sounddevice input/loopback backend (macOS BlackHole, ASIO, etc.)
# ---------------------------------------------------------------------------

def list_input_loopback_devices() -> list[dict[str, Any]]:
    """List PortAudio input devices via optional `sounddevice` (marks likely loopback devices)."""
    try:
        import sounddevice as sd
    except Exception:
        return []
    out: list[dict[str, Any]] = []
    try:
        default_in = sd.default.device[0] if isinstance(sd.default.device, (list, tuple)) else sd.default.device
        for idx, dev in enumerate(sd.query_devices()):
            if dev.get("max_input_channels", 0) <= 0:
                continue
            name = str(dev.get("name", ""))
            out.append({
                "index": idx,
                "name": name,
                "backend": "input",
                "max_input_channels": int(dev["max_input_channels"]),
                "default_samplerate": int(dev.get("default_samplerate") or 48000),
                "is_default": idx == default_in,
                "looks_like_loopback": any(h in name.casefold() for h in _LOOPBACK_HINTS),
            })
    except Exception:
        return []
    return out


def _process_loopback_status() -> tuple[bool, int | None]:
    """(process loopback supported, FL Studio PID) on Windows; (False, None) elsewhere."""
    if sys.platform != "win32":
        return False, None
    # Imported here: win_process_loopback imports this module's COM helpers.
    from . import win_process_loopback as wpl

    try:
        supported = bool(wpl.process_loopback_available())
    except Exception:
        log.debug("process loopback probe failed", exc_info=True)
        supported = False
    try:
        pid = wpl.find_fl_pid_windows()
    except Exception:
        log.debug("FL Studio PID lookup failed", exc_info=True)
        pid = None
    return supported, pid


def list_capture_devices() -> dict[str, Any]:
    """Return available live audio capture devices across WASAPI loopback, macOS CoreAudio Tap, and input backends."""
    wasapi_error: str | None = None
    try:
        wasapi = list_wasapi_render_devices()
    except OSError as exc:
        wasapi = []
        wasapi_error = str(exc)
    from .mac_audio_tap import coreaudio_tap_available
    coreaudio_tap = coreaudio_tap_available()
    inputs = list_input_loopback_devices()
    hint = (
        "On Windows, `backend='auto'` uses WASAPI loopback on the default output (works with FL Studio ASIO "
        "and Primary Sound Driver; exclusive third-party ASIO bypasses WASAPI loopback). "
        "On macOS 14.2+, `backend='auto'` uses native CoreAudio Process Tap (isolates `OsxFL` directly with zero "
        "virtual drivers required). On older macOS or hardware loopback channels, route FL output to BlackHole 2ch "
        "and pass `backend='input'`."
    )
    process_supported, fl_pid = _process_loopback_status()
    if process_supported:
        hint = (
            "On this Windows build, `backend='auto'` first records FL Studio's own audio with "
            "process-isolated WASAPI loopback (`backend='wasapi_process'`: no browser tabs or system sounds), "
            + ("targeting FL PID %d, " % fl_pid if fl_pid is not None else "once FL Studio is running, ")
            + "and falls back to endpoint loopback. " + hint
        )
    out: dict[str, Any] = {
        "ok": True,
        "platform": sys.platform,
        "wasapi_loopback_supported": _wasapi_available(),
        "wasapi_process_loopback_supported": process_supported,
        "coreaudio_tap_supported": coreaudio_tap,
        "wasapi_render_devices": wasapi,
        "input_devices": inputs,
        "hint": hint,
    }
    if sys.platform == "win32":
        out["fl_pid"] = fl_pid
    if wasapi_error:
        out["wasapi_error"] = wasapi_error
    return out


def capture_input_device(
    seconds: float,
    output_path: str | Path,
    device: str | int | None = None,
    sample_rate: int | None = None,
    channels: int = 2,
    *,
    timeout: float | None = None,
) -> dict[str, Any]:
    """Record live audio from a PortAudio input / virtual loopback device via `sounddevice`."""
    try:
        import numpy as np
        import sounddevice as sd
    except Exception as exc:
        raise RuntimeError(
            "Input device capture requires `sounddevice` and `numpy`. "
            "Install with: pip install \"flmcp-studio[audio]\""
        ) from exc

    resolved_idx: int | None = None
    resolved_info: dict[str, Any] | None = None
    devs = list(sd.query_devices())
    if isinstance(device, int):
        if not 0 <= device < len(devs) or devs[device]["max_input_channels"] <= 0:
            raise ValueError(f"Input device index {device} is invalid or has no input channels")
        resolved_idx = device
        resolved_info = devs[device]
    elif isinstance(device, str) and device.strip():
        needle = device.strip().casefold()
        for idx, d in enumerate(devs):
            if d["max_input_channels"] > 0 and needle in str(d["name"]).casefold():
                resolved_idx = idx
                resolved_info = d
                break
        if resolved_idx is None:
            raise ValueError(f"No input device matches {device!r}")
    else:
        # Prefer a virtual loopback device (e.g. BlackHole on macOS) if present.
        for idx, d in enumerate(devs):
            if d["max_input_channels"] > 0 and any(h in str(d["name"]).casefold() for h in _LOOPBACK_HINTS):
                resolved_idx = idx
                resolved_info = d
                break
        if resolved_idx is None:
            default_in = sd.default.device[0] if isinstance(sd.default.device, (list, tuple)) else sd.default.device
            if isinstance(default_in, int) and 0 <= default_in < len(devs) and devs[default_in]["max_input_channels"] > 0:
                resolved_idx = default_in
                resolved_info = devs[default_in]
    if resolved_info is None:
        raise RuntimeError("No audio input or loopback device is available")

    sr = int(sample_rate or resolved_info.get("default_samplerate") or 48000)
    ch = min(max(1, int(channels)), int(resolved_info["max_input_channels"]), 2)
    frames = max(1, int(round(seconds * sr)))
    wait_timeout = (
        float(timeout)
        if timeout is not None
        else max(float(seconds) + 5.0, float(seconds) * 1.5 + 2.0)
    )
    if not math.isfinite(wait_timeout) or wait_timeout <= 0:
        raise ValueError("timeout must be a positive finite number of seconds")

    rec = sd.rec(frames, samplerate=sr, channels=ch, dtype="float32", device=resolved_idx)
    wait_err: list[BaseException] = []

    def _wait_stream() -> None:
        try:
            sd.wait()
        except BaseException as exc:
            wait_err.append(exc)

    waiter = threading.Thread(target=_wait_stream, name="flmcp-sd-wait", daemon=True)
    waiter.start()
    waiter.join(timeout=wait_timeout)
    if waiter.is_alive():
        try:
            sd.stop()
        except Exception:
            log.debug("sounddevice.stop() failed after input capture timeout", exc_info=True)
        waiter.join(timeout=1.0)
        raise TimeoutError(
            f"Input audio capture on {resolved_info['name']!r} timed out after {wait_timeout:.2f}s "
            "(device stream stalled or disconnected)"
        )
    if wait_err:
        raise wait_err[0]

    arr = np.ascontiguousarray(rec, dtype="<f4")
    saved = write_float32_wav(output_path, arr.tobytes(), sr, ch)
    silent = bool(float(np.abs(arr).max()) == 0.0) if arr.size else True
    sig_quality = _compute_signal_quality(arr, ch)
    return {
        "ok": True,
        "backend": "input",
        "device": str(resolved_info["name"]),
        "device_index": resolved_idx,
        "path": str(saved),
        "sample_rate": sr,
        "channels": ch,
        "seconds": round(frames / sr, 3),
        "captured_frames": frames,
        "silent_capture": silent,
        "capture_provenance": _make_capture_provenance(
            backend="input",
            isolated_to_fl=False,
            fl_pid=None,
            fallback_used=False,
            fallback_reason=None,
            wav_path=saved,
            silent_hint=silent,
            signal_quality=sig_quality,
        ),
    }


_SILENT_PROCESS_HINT = (
    "FL Studio's own process produced digital silence, so the FL-only (isolated) capture was kept rather"
    " than swapped for the whole desktop mix. Make sure FL Studio is playing and routed through a shared"
    " audio driver (FL Studio ASIO or Primary Sound Driver; exclusive third-party ASIO bypasses WASAPI"
    " loopback). If FL plays through VoiceMeeter or another virtual device, or you want everything on the"
    " default output device (browsers and system sounds included), pass backend='wasapi'."
)


def _windows_process_image(wpl: Any, pid: int) -> str | None:
    """Executable image name of `pid` (e.g. ``FL64.exe``), or None when it can't be found."""
    procs = None
    for lister in ("_toolhelp_processes", "_tasklist_processes"):
        fn = getattr(wpl, lister, None)
        if fn is None:
            continue
        try:
            procs = fn()
        except Exception:
            log.debug("process listing via %s failed", lister, exc_info=True)
            procs = None
        if procs:
            break
    for entry in procs or ():
        try:
            entry_pid, _parent, name = entry
        except (TypeError, ValueError):
            continue
        if entry_pid == pid:
            return str(name)
    return None


def _process_pid(device: str | int | None) -> int | None:
    """The PID `backend='wasapi_process'` isolates: None, a positive int or a string of digits."""
    if device is None:
        return None
    if isinstance(device, bool):
        pid = None
    elif isinstance(device, int):
        pid = device
    elif isinstance(device, str) and device.strip().isdigit() and device.strip().isascii():
        pid = int(device.strip())
    else:
        pid = None
    if pid is None or pid <= 0:
        raise ValueError(
            "backend='wasapi_process' takes the positive integer PID to isolate as `device` (e.g. 4321 or "
            "\"4321\"), or no device for the running FL Studio; use backend='wasapi' to pick an output "
            f"device by name (got {device!r})"
        )
    return pid


def capture_live(
    seconds: float,
    output_path: str | Path | None = None,
    *,
    backend: str = "auto",
    device: str | int | None = None,
    strict_fl_only: bool = False,
) -> dict[str, Any]:
    """Capture live audio to a WAV file with explicit capture provenance.

    Backends: `wasapi_process` (Windows 10 2004+: only FL Studio's process tree),
    `wasapi` (endpoint loopback), `coreaudio_tap` (macOS 14.2+), `input`
    (PortAudio device). `auto` on Windows tries `wasapi_process` first when no
    `device` is given and a single FL process is running, then falls back to
    `wasapi`; on macOS it prefers `coreaudio_tap`. A silent process capture in
    `auto` is kept as is (`isolated=True`, `silent_capture=True` and a hint):
    it is never swapped for the whole desktop mix, which would leak browsers and
    system sounds. With `wasapi_process`, `device` is the PID to isolate (a
    positive int or a string of digits; default: the running FL Studio);
    anything else is rejected.

    When `strict_fl_only=True`, refuses any silent fallback to unisolated
    system/endpoint loopback (`wasapi`, global CoreAudio tap, or PortAudio
    `input`) and raises `RuntimeError` with remediation guidance if FL Studio
    cannot be isolated unambiguously.
    """
    if not math.isfinite(seconds) or not 0.2 <= seconds <= 60.0:
        raise ValueError("seconds must be finite and between 0.2 and 60.0")
    if backend not in CAPTURE_BACKENDS:
        raise ValueError("backend must be one of: " + ", ".join(repr(b) for b in CAPTURE_BACKENDS))
    if strict_fl_only:
        if backend == "wasapi":
            raise RuntimeError(
                "strict_fl_only=True forbids backend='wasapi' because Windows endpoint loopback captures "
                "desktop/browser audio alongside FL Studio. Use backend='auto' or backend='wasapi_process' "
                "(Windows 10 2004+/11), or pass strict_fl_only=False."
            )
        if backend == "input":
            raise RuntimeError(
                "strict_fl_only=True forbids backend='input' because PortAudio input devices cannot verify "
                "FL-only process isolation. Use backend='auto'/'wasapi_process' on Windows or "
                "backend='auto'/'coreaudio_tap' on macOS 14.2+, or pass strict_fl_only=False."
            )
        if backend == "auto" and device is not None:
            raise RuntimeError(
                f"strict_fl_only=True forbids selecting an endpoint/input device ({device!r}) with backend='auto'. "
                "Omit `device` to isolate the running FL Studio automatically, pass an explicit PID via "
                "backend='wasapi_process', or pass strict_fl_only=False."
            )

    temp_created = False
    target: Path | None = None
    try:
        if output_path is not None:
            target = Path(output_path).expanduser().resolve()
            if target.suffix.lower() != ".wav":
                raise ValueError("output_path must end with .wav")
        else:
            fd, tmp = tempfile.mkstemp(prefix="flmcp-live-", suffix=".wav")
            os.close(fd)
            target = Path(tmp)
            temp_created = True

        from .mac_audio_tap import capture_coreaudio_tap, coreaudio_tap_available

        info: dict[str, Any] | None = None
        process_error: str | None = None
        silent_hint: str | None = None
        isolated_to_fl = False
        fl_pid_resolved: int | None = None
        fallback_used = False
        fallback_reason: str | None = None

        if backend == "wasapi_process":
            from . import win_process_loopback as wpl

            explicit_pid = _process_pid(device)
            pid_is_fl = True
            pid_image: str | None = None
            if explicit_pid is not None:
                # An explicit PID is isolated to *that* process: only call it FL-only when
                # the process image really is FL Studio (FL64.exe / FL.exe).
                pid_image = _windows_process_image(wpl, explicit_pid)
                pid_is_fl = bool(pid_image) and pid_image.strip().casefold() in wpl.FL_PROCESS_NAMES
                if strict_fl_only and not pid_is_fl:
                    shown = repr(pid_image) if pid_image else "an unknown or unreadable process"
                    raise RuntimeError(
                        f"strict_fl_only=True refused backend='wasapi_process' with PID {explicit_pid}: it is "
                        f"{shown}, not FL Studio (FL64.exe / FL.exe). Omit `device` to isolate the running "
                        "FL Studio automatically, pass FL Studio's PID, or pass strict_fl_only=False."
                    )
            info = wpl.capture_windows_process_loopback(seconds, target, pid=explicit_pid)
            info["isolated"] = True
            isolated_to_fl = pid_is_fl
            fl_pid_resolved = (info.get("isolated_pid") or explicit_pid) if pid_is_fl else None
            if explicit_pid is not None and not pid_is_fl:
                info["isolated_process_image"] = pid_image
        elif backend == "auto" and sys.platform == "win32" and device is None:
            from . import win_process_loopback as wpl

            probe_error: str | None = None
            proc_available = False
            fl_pid: int | None = None
            ambiguous_pids: list[int] = []
            try:
                proc_available = bool(wpl.process_loopback_available())
                fl_pid = wpl.find_fl_pid_windows() if proc_available else None
            except Exception as exc:
                log.debug("process loopback probe failed", exc_info=True)
                probe_error = f"{type(exc).__name__}: {exc}"
                fl_pid = None

            if fl_pid is not None:
                try:
                    info = wpl.capture_windows_process_loopback(seconds, target, pid=fl_pid)
                except (OSError, RuntimeError, ValueError) as exc:
                    process_error = f"{type(exc).__name__}: {exc}"
                    if strict_fl_only:
                        raise RuntimeError(
                            f"FL-only WASAPI process loopback failed for PID {fl_pid} ({process_error}); "
                            "strict_fl_only=True refused fallback to desktop endpoint loopback. "
                            "Ensure FL Studio uses a shared audio driver (FL Studio ASIO / Primary Sound Driver) "
                            "or pass strict_fl_only=False."
                        ) from exc
                    log.warning("FL process loopback capture failed (%s); falling back to endpoint loopback",
                                process_error)
                    fallback_used = True
                    fallback_reason = f"WASAPI process loopback failed ({process_error})"
                    info = None
                if info is not None:
                    info["isolated"] = True
                    isolated_to_fl = True
                    fl_pid_resolved = info.get("isolated_pid") or fl_pid
                    if info.get("silent_capture"):
                        # Keep the FL-only capture: the endpoint mix would leak every other app.
                        log.warning("FL process loopback captured silence; keeping the isolated capture")
                        silent_hint = _SILENT_PROCESS_HINT
            else:
                if proc_available and probe_error is None:
                    ambiguous_pids = _find_ambiguous_windows_fl_pids(wpl)
                if probe_error is not None:
                    reason = f"WASAPI process loopback probe failed ({probe_error})"
                elif not proc_available:
                    reason = "WASAPI process loopback requires Windows 10 2004 (build 19041) or newer"
                elif ambiguous_pids:
                    reason = (
                        f"Multiple FL Studio instances are running (PIDs {ambiguous_pids}); "
                        "cannot unambiguously isolate a single FL Studio process"
                    )
                else:
                    reason = "No running FL Studio process (FL64.exe) could be identified"
                if strict_fl_only:
                    raise RuntimeError(
                        f"{reason}; strict_fl_only=True refused fallback to system endpoint loopback. "
                        "Start a single FL Studio instance, close extra instances, pass an explicit PID via "
                        "backend='wasapi_process', or pass strict_fl_only=False."
                    )
                fallback_used = True
                fallback_reason = reason

        use_wasapi = backend == "wasapi" or (backend == "auto" and _wasapi_available() and not isinstance(device, int))
        use_coreaudio_tap = backend == "coreaudio_tap" or (
            backend == "auto" and sys.platform == "darwin" and device is None and coreaudio_tap_available()
        )
        if info is not None:
            pass
        elif use_wasapi:
            info = capture_wasapi_loopback(seconds, target, device)
            if process_error:
                info["process_loopback_error"] = process_error
            isolated_to_fl = False
            fl_pid_resolved = None
        elif use_coreaudio_tap:
            try:
                if strict_fl_only:
                    info = capture_coreaudio_tap(seconds, target, strict_fl_only=True)
                else:
                    info = capture_coreaudio_tap(seconds, target)
            except Exception as tap_exc:
                if backend == "coreaudio_tap" or strict_fl_only:
                    if strict_fl_only and not isinstance(tap_exc, RuntimeError):
                        raise RuntimeError(
                            f"FL-only CoreAudio Process Tap failed ({tap_exc}); strict_fl_only=True refused "
                            "fallback to unisolated input capture."
                        ) from tap_exc
                    raise
                # Only fall back to PortAudio input if a dedicated loopback input (e.g. BlackHole) exists;
                # never silently switch to the built-in microphone when CoreAudio Tap fails!
                loopbacks = [d for d in list_input_loopback_devices() if d.get("looks_like_loopback")]
                if not loopbacks:
                    raise
                try:
                    info = capture_input_device(seconds, target, device=loopbacks[0]["name"])
                except Exception as fb_exc:
                    raise RuntimeError(
                        f"CoreAudio Process Tap failed ({tap_exc}); loopback fallback ({loopbacks[0]['name']}) also failed ({fb_exc})"
                    ) from tap_exc
                fallback_used = True
                fallback_reason = (
                    f"CoreAudio Process Tap failed ({tap_exc}); fell back to loopback input {loopbacks[0]['name']!r}"
                )
                isolated_to_fl = False
                fl_pid_resolved = None
            else:
                tap_prov = info.get("capture_provenance") if isinstance(info.get("capture_provenance"), dict) else None
                fl_pid_resolved = info.get("isolated_pid") or (tap_prov.get("fl_pid") if tap_prov else None)
                isolated_to_fl = bool(fl_pid_resolved)
                if strict_fl_only and not isolated_to_fl:
                    raise RuntimeError(
                        "CoreAudio Process Tap fell back to global system audio instead of isolating FL Studio "
                        "(OsxFL); strict_fl_only=True refused unisolated capture. Start a single FL Studio instance "
                        "or pass strict_fl_only=False."
                    )
                if tap_prov is not None:
                    fallback_used = bool(tap_prov.get("fallback_used", not isolated_to_fl))
                    fallback_reason = tap_prov.get("fallback_reason")
                elif not isolated_to_fl:
                    fallback_used = True
                    fallback_reason = "CoreAudio tap used global system audio instead of isolated FL process"
        else:
            if strict_fl_only:
                if sys.platform == "darwin":
                    raise RuntimeError(
                        "CoreAudio Process Tap is unavailable (requires macOS 14.2+ with Xcode Command Line Tools); "
                        "strict_fl_only=True refused fallback to unisolated PortAudio input. "
                        "Install Xcode CLT (`xcode-select --install`) or pass strict_fl_only=False."
                    )
                raise RuntimeError(
                    f"FL-only process-isolated audio capture is not supported on {sys.platform!r}; "
                    "strict_fl_only=True refused fallback to unisolated input capture. "
                    "Use Windows 10 2004+/11 or macOS 14.2+, or pass strict_fl_only=False."
                )
            if backend == "auto" and sys.platform == "darwin" and device is None:
                fallback_used = True
                fallback_reason = "CoreAudio Process Tap unavailable; fell back to PortAudio input"
            info = capture_input_device(seconds, target, device=device)
            isolated_to_fl = False
            fl_pid_resolved = None

        info["temporary"] = temp_created
        existing_prov = info.get("capture_provenance")
        existing_sq = (
            existing_prov.get("signal_quality")
            if isinstance(existing_prov, dict) and isinstance(existing_prov.get("signal_quality"), dict)
            else None
        )
        info["capture_provenance"] = _make_capture_provenance(
            backend=str(info.get("backend") or backend),
            isolated_to_fl=isolated_to_fl,
            fl_pid=fl_pid_resolved,
            fallback_used=fallback_used,
            fallback_reason=fallback_reason,
            wav_path=info.get("path") or target,
            silent_hint=info.get("silent_capture"),
            signal_quality=existing_sq,
        )
        if info.get("silent_capture"):
            info["hint"] = silent_hint or (
                "Captured digital silence. Make sure FL Studio is playing"
                + (
                    " and routed through a shared audio driver (on Windows use FL Studio ASIO or Primary Sound Driver; exclusive third-party ASIO bypasses WASAPI loopback)."
                    if sys.platform == "win32"
                    else " and that System Audio Recording permission is granted for CoreAudio Process Tap (or route output to BlackHole for backend='input')."
                )
            )
        return info
    except BaseException:
        if temp_created and target is not None:
            target.unlink(missing_ok=True)
        raise


# ---------------------------------------------------------------------------
# Two-track spectral masking analysis
# ---------------------------------------------------------------------------

def _band_energies_db(path: str | Path) -> tuple[dict[str, float | None], float | None, int]:
    import numpy as np
    import soundfile as sf
    from scipy import signal

    from .loudness import downmix_to_stereo

    p = Path(path)
    if p.is_file() and p.stat().st_size == 0:
        raise ValueError(f"Audio file is empty: {path}")
    try:
        with sf.SoundFile(str(path)) as fh:
            sr = fh.samplerate
            if fh.channels < 1 or fh.frames <= 0 or sr < 4000:
                raise ValueError("Expected non-empty audio at >= 4 kHz")
            data = fh.read(dtype="float64", always_2d=True)
    except sf.LibsndfileError as exc:
        raise ValueError(f"Could not decode audio file '{path}': {exc}") from exc
    if not np.isfinite(data).all():
        raise ValueError("Audio contains non-finite samples")
    if data.shape[1] > 2:
        data = downmix_to_stereo(data, keep_mono=True)
    mono = data.mean(axis=1)
    rms_power = float(np.mean(mono * mono))
    rms_db = 10.0 * math.log10(rms_power) if rms_power > 0 else None
    nperseg = min(16384, len(mono))
    freqs, psd = signal.welch(mono, fs=sr, nperseg=nperseg, detrend=False)
    df = sr / nperseg
    out: dict[str, float | None] = {}
    for name, lo, hi, _ in MASKING_BANDS:
        if sr / 2 <= lo:
            out[name] = None
            continue
        power = float(psd[(freqs >= lo) & (freqs < hi)].sum() * df)
        out[name] = round(10.0 * math.log10(power), 2) if power > 0 else None
    return out, (round(rms_db, 2) if rms_db is not None else None), sr


def analyze_masking(
    path_a: str | Path,
    path_b: str | Path,
    label_a: str = "Track A",
    label_b: str = "Track B",
    clash_threshold_db: float = 6.0,
    min_band_dbfs: float = -45.0,
) -> dict[str, Any]:
    """Compare per-band energy of two soloed tracks and flag spectral masking zones."""
    if not math.isfinite(clash_threshold_db) or clash_threshold_db <= 0:
        raise ValueError("clash_threshold_db must be positive and finite")
    bands_a, rms_a, sr_a = _band_energies_db(path_a)
    bands_b, rms_b, sr_b = _band_energies_db(path_b)
    if rms_a is None or rms_b is None:
        return {
            "ok": True,
            "label_a": label_a,
            "label_b": label_b,
            "rms_a_dbfs": rms_a,
            "rms_b_dbfs": rms_b,
            "bands": {},
            "clashes": [],
            "suggestions": ["At least one captured track was silent; ensure both tracks play during the audited bar range."],
        }

    bands: dict[str, dict[str, Any]] = {}
    clashes: list[dict[str, Any]] = []
    for name, lo, hi, center in MASKING_BANDS:
        ea, eb = bands_a[name], bands_b[name]
        if ea is None or eb is None:
            bands[name] = {"hz": [lo, hi], "center_hz": center, "a_dbfs": ea, "b_dbfs": eb, "diff_db": None, "overlap": 0.0}
            continue
        diff = round(ea - eb, 2)
        both_active = ea >= min_band_dbfs and eb >= min_band_dbfs
        # High overlap when both tracks carry meaningful energy within clash_threshold_db.
        closeness = max(0.0, 1.0 - abs(diff) / (clash_threshold_db * 2.0))
        loudness_weight = max(0.0, min(1.0, (min(ea, eb) - min_band_dbfs) / 25.0))
        overlap = round(closeness * loudness_weight, 3) if both_active else 0.0
        bands[name] = {
            "hz": [lo, hi],
            "center_hz": center,
            "a_dbfs": ea,
            "b_dbfs": eb,
            "diff_db": diff,
            "overlap": overlap,
        }
        if both_active and abs(diff) <= clash_threshold_db and overlap >= 0.35:
            severity = "high" if overlap >= 0.65 and abs(diff) <= 3.0 else "medium"
            dominant = label_a if ea >= eb else label_b
            secondary = label_b if ea >= eb else label_a
            clashes.append({
                "band": name,
                "hz": [lo, hi],
                "center_hz": center,
                "severity": severity,
                "overlap": overlap,
                "a_dbfs": ea,
                "b_dbfs": eb,
                "diff_db": diff,
                "dominant": dominant,
                "suggestion": (
                    f"Both {label_a} ({ea:+.1f} dBFS) and {label_b} ({eb:+.1f} dBFS) compete in {name} "
                    f"({lo}–{hi} Hz). Try a gentle -2 to -3 dB cut around {center} Hz on {secondary}"
                    + (" or sidechain ducking." if hi <= 250 else ".")
                ),
            })

    clashes.sort(key=lambda c: (-c["overlap"], abs(c["diff_db"])))
    suggestions = [c["suggestion"] for c in clashes]
    if not suggestions:
        suggestions.append(f"No strong spectral clashes detected between {label_a} and {label_b}.")
    return {
        "ok": True,
        "label_a": label_a,
        "label_b": label_b,
        "sample_rates": [sr_a, sr_b],
        "rms_a_dbfs": rms_a,
        "rms_b_dbfs": rms_b,
        "overall_overlap": round(max((b["overlap"] for b in bands.values()), default=0.0), 3),
        "bands": bands,
        "clashes": clashes,
        "suggestions": suggestions,
    }
