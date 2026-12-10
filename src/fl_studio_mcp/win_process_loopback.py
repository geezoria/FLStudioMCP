"""Windows process-isolated WASAPI loopback capture (FL Studio only, no system sounds).

Windows 10 2004 (build 19041) added *process loopback*: `ActivateAudioInterfaceAsync`
on the virtual device `VAD\\Process_Loopback` with `AUDIOCLIENT_ACTIVATION_PARAMS`
returns an `IAudioClient` that hears only one process tree. Capturing FL Studio this
way skips browser tabs, notification sounds and other apps on the same endpoint.

Pure stdlib (`ctypes`, `subprocess`), no heavy imports, never prints to
stdout. The COM helpers (`_vcall`, `_release`, `_check_hr`, `_com_init`) and the WAV
writer are shared with `live_audio.py`, which uses the same style for endpoint
loopback. On other platforms every public function is inert: the availability probes
return `False`/`None`/`0` and `capture_windows_process_loopback` raises `RuntimeError`.

Process loopback clients don't support `IAudioClient::GetMixFormat`, so the stream is
initialized with an explicit 32-bit float stereo format and
`AUTOCONVERTPCM | SRC_DEFAULT_QUALITY`, letting the audio engine resample.
"""

from __future__ import annotations

import ctypes
import logging
import math
import os
import subprocess
import sys
import threading
import time
import uuid
from pathlib import Path
from typing import Any

from .live_audio import _check_hr, _com_init, _release, _vcall, write_float32_wav

log = logging.getLogger(__name__)

MIN_PROCESS_LOOPBACK_BUILD = 19041
VIRTUAL_AUDIO_DEVICE_PROCESS_LOOPBACK = "VAD\\Process_Loopback"
AUDIOCLIENT_ACTIVATION_TYPE_DEFAULT = 0
AUDIOCLIENT_ACTIVATION_TYPE_PROCESS_LOOPBACK = 1
PROCESS_LOOPBACK_MODE_INCLUDE_TARGET_PROCESS_TREE = 0
PROCESS_LOOPBACK_MODE_EXCLUDE_TARGET_PROCESS_TREE = 1
VT_BLOB = 0x41

WAVE_FORMAT_IEEE_FLOAT = 3
AUDCLNT_SHAREMODE_SHARED = 0
AUDCLNT_STREAMFLAGS_LOOPBACK = 0x00020000
AUDCLNT_STREAMFLAGS_SRC_DEFAULT_QUALITY = 0x08000000
AUDCLNT_STREAMFLAGS_AUTOCONVERTPCM = 0x80000000
PROCESS_LOOPBACK_STREAM_FLAGS = (
    AUDCLNT_STREAMFLAGS_LOOPBACK | AUDCLNT_STREAMFLAGS_AUTOCONVERTPCM | AUDCLNT_STREAMFLAGS_SRC_DEFAULT_QUALITY
)  # 0x88020000
AUDCLNT_BUFFERFLAGS_SILENT = 0x2

IID_IUNKNOWN = "{00000000-0000-0000-C000-000000000046}"
IID_IAGILEOBJECT = "{94EA2B94-E9CC-49E0-C0FF-EE64CA8F5B90}"
IID_IACTIVATE_AUDIO_INTERFACE_COMPLETION_HANDLER = "{41D949AB-9862-444A-80F6-C261334DA5EB}"
IID_IAUDIOCLIENT = "{1CB9AD4C-DBFA-4C32-B178-C2F568A703B2}"
IID_IAUDIOCAPTURECLIENT = "{C8ADBD64-E71E-48A0-A4DE-185C395CD317}"

S_OK = 0
E_NOINTERFACE = -2147467262  # 0x80004002
E_POINTER = -2147467261  # 0x80004003
WAIT_OBJECT_0 = 0
ACTIVATION_TIMEOUT_MS = 5000
MAX_CAPTURE_SECONDS = 60.0  # same cap as live_audio.capture_live: the capture is held in memory

FL_PROCESS_NAMES = ("fl64.exe", "fl64 (scaled).exe", "fl.exe", "fl (scaled).exe")

_CHANNELS = 2
_BYTES_PER_SAMPLE = 4
_FALLBACK_SAMPLE_RATE = 44100


# ---------------------------------------------------------------------------
# Structures (identical layout on 32- and 64-bit Python)
# ---------------------------------------------------------------------------


class AUDIOCLIENT_PROCESS_LOOPBACK_PARAMS(ctypes.Structure):
    _fields_ = [
        ("TargetProcessId", ctypes.c_uint32),  # DWORD
        ("ProcessLoopbackMode", ctypes.c_uint32),  # PROCESS_LOOPBACK_MODE (enum, 4 bytes)
    ]


class AUDIOCLIENT_ACTIVATION_PARAMS(ctypes.Structure):
    _fields_ = [
        ("ActivationType", ctypes.c_uint32),  # AUDIOCLIENT_ACTIVATION_TYPE
        ("ProcessLoopbackParams", AUDIOCLIENT_PROCESS_LOOPBACK_PARAMS),
    ]


class BLOB(ctypes.Structure):
    # ULONG + pointer: 4 bytes of padding before the pointer on 64-bit.
    _fields_ = [("cbSize", ctypes.c_uint32), ("pBlobData", ctypes.c_void_p)]


class PROPVARIANT(ctypes.Structure):
    # VARTYPE + 3 reserved WORDs (8 bytes), then the union. Only the BLOB arm is used;
    # 24 bytes on 64-bit and 16 on 32-bit, matching the SDK's PROPVARIANT.
    _fields_ = [
        ("vt", ctypes.c_uint16),
        ("wReserved1", ctypes.c_uint16),
        ("wReserved2", ctypes.c_uint16),
        ("wReserved3", ctypes.c_uint16),
        ("blob", BLOB),
    ]


class WAVEFORMATEX(ctypes.Structure):
    _layout_ = "ms"  # silence Python 3.15+ _pack_ deprecation; sizeof == 18 everywhere
    _pack_ = 1  # mmreg.h packs WAVEFORMATEX to 1 byte: sizeof == 18
    _fields_ = [
        ("wFormatTag", ctypes.c_uint16),
        ("nChannels", ctypes.c_uint16),
        ("nSamplesPerSec", ctypes.c_uint32),
        ("nAvgBytesPerSec", ctypes.c_uint32),
        ("nBlockAlign", ctypes.c_uint16),
        ("wBitsPerSample", ctypes.c_uint16),
        ("cbSize", ctypes.c_uint16),
    ]


def make_activation_params(
    pid: int,
    mode: int = PROCESS_LOOPBACK_MODE_INCLUDE_TARGET_PROCESS_TREE,
) -> tuple[PROPVARIANT, AUDIOCLIENT_ACTIVATION_PARAMS]:
    """Build the `VT_BLOB` PROPVARIANT for `ActivateAudioInterfaceAsync`.

    Returns `(propvariant, params)`. The PROPVARIANT points into `params`, so the
    caller must keep both alive until activation completes.
    """
    if isinstance(pid, bool) or not isinstance(pid, int) or not 0 < pid <= 0xFFFFFFFF:
        raise ValueError(f"pid must be a positive 32-bit process id, got {pid!r}")
    if mode not in (PROCESS_LOOPBACK_MODE_INCLUDE_TARGET_PROCESS_TREE, PROCESS_LOOPBACK_MODE_EXCLUDE_TARGET_PROCESS_TREE):
        raise ValueError(f"Unknown process loopback mode {mode!r}")
    params = AUDIOCLIENT_ACTIVATION_PARAMS()
    params.ActivationType = AUDIOCLIENT_ACTIVATION_TYPE_PROCESS_LOOPBACK
    params.ProcessLoopbackParams.TargetProcessId = pid
    params.ProcessLoopbackParams.ProcessLoopbackMode = mode
    pv = PROPVARIANT()
    pv.vt = VT_BLOB
    pv.blob.cbSize = ctypes.sizeof(params)
    pv.blob.pBlobData = ctypes.addressof(params)
    return pv, params


def make_float_waveformat(sample_rate: int, channels: int = _CHANNELS) -> WAVEFORMATEX:
    """32-bit IEEE float interleaved WAVEFORMATEX (`wFormatTag=3`, `cbSize=0`)."""
    fmt = WAVEFORMATEX()
    fmt.wFormatTag = WAVE_FORMAT_IEEE_FLOAT
    fmt.nChannels = channels
    fmt.nSamplesPerSec = sample_rate
    fmt.wBitsPerSample = 8 * _BYTES_PER_SAMPLE
    fmt.nBlockAlign = channels * _BYTES_PER_SAMPLE
    fmt.nAvgBytesPerSec = sample_rate * fmt.nBlockAlign
    fmt.cbSize = 0
    return fmt


def _guid(text: str):
    return (ctypes.c_byte * 16).from_buffer_copy(uuid.UUID(text).bytes_le)


# ---------------------------------------------------------------------------
# Availability probes
# ---------------------------------------------------------------------------


def windows_build_number() -> int:
    """The Windows build number (e.g. 19041, 22631, 26100), or 0 off Windows."""
    if sys.platform != "win32":
        return 0
    try:
        ver = sys.getwindowsversion()  # type: ignore[attr-defined]
    except Exception:
        return 0
    build = int(getattr(ver, "build", 0) or 0)
    # platform_version comes from kernel32.dll's file version and ignores
    # application-compatibility shims that can under-report the build.
    pv = getattr(ver, "platform_version", None)
    if isinstance(pv, tuple) and len(pv) >= 3:
        try:
            build = max(build, int(pv[2]))
        except (TypeError, ValueError):
            pass
    return build


def process_loopback_available() -> bool:
    """True on Windows 10 2004+/11 when `mmdevapi!ActivateAudioInterfaceAsync` exists."""
    if sys.platform != "win32" or windows_build_number() < MIN_PROCESS_LOOPBACK_BUILD:
        return False
    try:
        dll = ctypes.WinDLL("mmdevapi")  # type: ignore[attr-defined]
        return hasattr(dll, "ActivateAudioInterfaceAsync")
    except (OSError, AttributeError):
        return False


# ---------------------------------------------------------------------------
# Finding FL Studio's process
# ---------------------------------------------------------------------------


def _toolhelp_processes() -> list[tuple[int, int, str]] | None:
    """(pid, parent_pid, exe_name) for every process, or None if the snapshot fails."""
    from ctypes import wintypes

    class PROCESSENTRY32W(ctypes.Structure):
        _fields_ = [
            ("dwSize", wintypes.DWORD),
            ("cntUsage", wintypes.DWORD),
            ("th32ProcessID", wintypes.DWORD),
            ("th32DefaultHeapID", ctypes.c_size_t),  # ULONG_PTR
            ("th32ModuleID", wintypes.DWORD),
            ("cntThreads", wintypes.DWORD),
            ("th32ParentProcessID", wintypes.DWORD),
            ("pcPriClassBase", ctypes.c_long),
            ("dwFlags", wintypes.DWORD),
            ("szExeFile", ctypes.c_wchar * 260),
        ]

    k32 = ctypes.WinDLL("kernel32", use_last_error=True)  # type: ignore[attr-defined]
    k32.CreateToolhelp32Snapshot.restype = wintypes.HANDLE
    k32.CreateToolhelp32Snapshot.argtypes = [wintypes.DWORD, wintypes.DWORD]
    k32.Process32FirstW.restype = wintypes.BOOL
    k32.Process32FirstW.argtypes = [wintypes.HANDLE, ctypes.POINTER(PROCESSENTRY32W)]
    k32.Process32NextW.restype = wintypes.BOOL
    k32.Process32NextW.argtypes = [wintypes.HANDLE, ctypes.POINTER(PROCESSENTRY32W)]
    k32.CloseHandle.argtypes = [wintypes.HANDLE]
    TH32CS_SNAPPROCESS = 0x2
    INVALID_HANDLE_VALUE = ctypes.c_void_p(-1).value
    snap = k32.CreateToolhelp32Snapshot(TH32CS_SNAPPROCESS, 0)
    if not snap or snap == INVALID_HANDLE_VALUE:
        return None
    try:
        entry = PROCESSENTRY32W()
        entry.dwSize = ctypes.sizeof(PROCESSENTRY32W)
        out: list[tuple[int, int, str]] = []
        ok = k32.Process32FirstW(snap, ctypes.byref(entry))
        while ok:
            out.append((int(entry.th32ProcessID), int(entry.th32ParentProcessID), str(entry.szExeFile)))
            ok = k32.Process32NextW(snap, ctypes.byref(entry))
        return out
    finally:
        k32.CloseHandle(snap)


def _tasklist_processes() -> list[tuple[int, int, str]] | None:
    """(pid, 0, image_name) from `tasklist /FO CSV /NH`; parent ids are unknown."""
    import csv

    try:
        proc = subprocess.run(
            ["tasklist", "/FO", "CSV", "/NH"],
            capture_output=True,
            text=True,
            timeout=10,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )
    except (OSError, subprocess.SubprocessError):
        return None
    if proc.returncode != 0:
        return None
    out: list[tuple[int, int, str]] = []
    for row in csv.reader(proc.stdout.splitlines()):
        if len(row) >= 2:
            try:
                out.append((int(row[1].replace(",", "").strip()), 0, row[0]))
            except ValueError:
                continue
    return out


def _pick_fl_pid(processes: list[tuple[int, int, str]]) -> int | None:
    """The root FL Studio PID, or None when FL isn't running or several FLs are."""
    fl = {pid: parent for pid, parent, name in processes if name.strip().casefold() in FL_PROCESS_NAMES and pid > 0}
    # A launcher that spawns another FL process is one project: keep only roots.
    roots = sorted(pid for pid, parent in fl.items() if parent not in fl)
    if len(roots) == 1:
        return roots[0]
    if len(roots) > 1:
        log.warning("Several FL Studio processes are running (%s); refusing to guess which to capture", roots)
    return None


def find_fl_pid_windows() -> int | None:
    """PID of the running FL Studio (`FL64.exe`, `FL64 (scaled).exe`, `FL.exe`).

    Returns None when FL isn't running, the process list can't be read, or more than
    one FL instance is running. Never guesses.
    """
    if sys.platform != "win32":
        return None
    processes = None
    try:
        processes = _toolhelp_processes()
    except Exception as exc:  # pragma: no cover - toolhelp failing is unusual
        log.debug("Toolhelp snapshot failed: %s", exc)
    if processes is None:
        processes = _tasklist_processes()
    if processes is None:
        return None
    return _pick_fl_pid(processes)


# ---------------------------------------------------------------------------
# IActivateAudioInterfaceCompletionHandler implemented with a ctypes vtable
# ---------------------------------------------------------------------------


_ACTIVE_LOCK = threading.Lock()
_ACTIVE_HANDLERS: set[_CompletionHandler] = set()
# Per thread: CoInitializeEx calls left open because an activation timed out in flight.
_COM_TLS = threading.local()


class _ActivationTimeout(TimeoutError):
    """The activation didn't complete in time and COM may still call the handler."""


def _co_uninitialize() -> None:
    ctypes.windll.ole32.CoUninitialize()  # type: ignore[attr-defined]


def _defer_co_uninitialize() -> None:
    """Leave this thread's COM apartment open: an async activation is still in flight."""
    _COM_TLS.owed_uninit = int(getattr(_COM_TLS, "owed_uninit", 0)) + 1


def _settle_deferred_uninit() -> int:
    """Balance the `CoInitializeEx` calls of timed-out activations once none is in flight.

    Returns how many `CoUninitialize` calls it made on this thread.
    """
    owed = int(getattr(_COM_TLS, "owed_uninit", 0))
    if owed <= 0:
        return 0
    with _ACTIVE_LOCK:
        if _ACTIVE_HANDLERS:
            return 0  # COM still holds a handler: keep the apartment alive
    _COM_TLS.owed_uninit = 0
    for _ in range(owed):
        _co_uninitialize()
    return owed


class _CompletionHandler:
    """Minimal free-threaded COM object that signals a Win32 event on completion.

    Exposes IUnknown, IActivateAudioInterfaceCompletionHandler and IAgileObject (the
    activation completes on an MTA worker thread, which requires an agile handler).
    The handler pins itself in `_ACTIVE_HANDLERS` (along with the activation payload)
    until BOTH Python is done AND COM's reference count drops to 0, preventing any
    use-after-free or closed-handle race across cyclic GC or cancellation.

    The vtable's thunks are only dropped explicitly from Python (`finish_python`). When
    COM's last `Release` finishes the handler, that very thunk is still executing, so the
    vtable stays and Python's cyclic GC frees it after the call has returned to COM.
    """

    def __init__(self) -> None:
        from ctypes import wintypes

        self._k32 = ctypes.WinDLL("kernel32", use_last_error=True)  # type: ignore[attr-defined]
        self._k32.CreateEventW.restype = wintypes.HANDLE
        self._k32.CreateEventW.argtypes = [ctypes.c_void_p, wintypes.BOOL, wintypes.BOOL, wintypes.LPCWSTR]
        self._k32.SetEvent.restype = wintypes.BOOL
        self._k32.SetEvent.argtypes = [wintypes.HANDLE]
        self._k32.WaitForSingleObject.restype = wintypes.DWORD
        self._k32.WaitForSingleObject.argtypes = [wintypes.HANDLE, wintypes.DWORD]
        self._k32.CloseHandle.argtypes = [wintypes.HANDLE]
        self.event = self._k32.CreateEventW(None, True, False, None)  # manual reset, unsignaled
        if not self.event:
            raise OSError(f"CreateEventW failed (error {ctypes.get_last_error()})")
        self._refs = 1  # Python's initial ownership ref
        self._python_done = False
        self._pinned_payload: Any = None
        self._deferred_op_ptr: int = 0
        self.completed = False
        self._iids = {
            uuid.UUID(IID_IUNKNOWN).bytes_le,
            uuid.UUID(IID_IACTIVATE_AUDIO_INTERFACE_COMPLETION_HANDLER).bytes_le,
            uuid.UUID(IID_IAGILEOBJECT).bytes_le,
        }

        QueryInterface = ctypes.WINFUNCTYPE(  # type: ignore[attr-defined]
            ctypes.c_long, ctypes.c_void_p, ctypes.c_void_p, ctypes.POINTER(ctypes.c_void_p)
        )
        AddRef = ctypes.WINFUNCTYPE(ctypes.c_ulong, ctypes.c_void_p)  # type: ignore[attr-defined]
        Release = ctypes.WINFUNCTYPE(ctypes.c_ulong, ctypes.c_void_p)  # type: ignore[attr-defined]
        ActivateCompleted = ctypes.WINFUNCTYPE(ctypes.c_long, ctypes.c_void_p, ctypes.c_void_p)  # type: ignore[attr-defined]

        class _Vtbl(ctypes.Structure):
            _fields_ = [
                ("QueryInterface", QueryInterface),
                ("AddRef", AddRef),
                ("Release", Release),
                ("ActivateCompleted", ActivateCompleted),
            ]

        class _Obj(ctypes.Structure):
            _fields_ = [("lpVtbl", ctypes.POINTER(_Vtbl))]

        self._vtbl = _Vtbl(
            QueryInterface(self._query_interface),
            AddRef(self._add_ref),
            Release(self._release),
            ActivateCompleted(self._activate_completed),
        )
        self._obj = _Obj(ctypes.pointer(self._vtbl))

    @property
    def pointer(self) -> int:
        return ctypes.addressof(self._obj)

    def pin_for_com(self, payload: Any) -> None:
        with _ACTIVE_LOCK:
            self._pinned_payload = payload
            _ACTIVE_HANDLERS.add(self)

    def _finalize_locked(self, *, from_com: bool) -> None:
        """Free the event, the deferred operation and the pin. `from_com`: called inside a thunk."""
        if self.event:
            try:
                self._k32.CloseHandle(self.event)
            except Exception:  # pragma: no cover
                pass
            self.event = None
        if self._deferred_op_ptr:
            op = self._deferred_op_ptr
            self._deferred_op_ptr = 0
            try:
                _release(op)
            except Exception:  # pragma: no cover
                pass
        self._pinned_payload = None
        if not from_com:
            # No thunk is running: break the bound-method reference cycle now.
            self._vtbl = None
            self._obj = None
        # Inside COM's Release thunk the vtable must outlive this call. Freeing it here
        # would free the code COM is about to return through; the cyclic GC gets it later.
        _ACTIVE_HANDLERS.discard(self)

    def _query_interface(self, this, riid, ppv) -> int:
        try:
            if not ppv:
                return E_POINTER
            if riid and ctypes.string_at(riid, 16) in self._iids:
                ppv[0] = this
                with _ACTIVE_LOCK:
                    self._refs += 1
                return S_OK
            ppv[0] = None
            return E_NOINTERFACE
        except Exception:  # pragma: no cover - must never raise across COM
            return E_NOINTERFACE

    def _add_ref(self, this) -> int:
        with _ACTIVE_LOCK:
            self._refs += 1
            return self._refs

    def _release(self, this) -> int:
        with _ACTIVE_LOCK:
            self._refs = max(0, self._refs - 1)
            refs = self._refs
            if refs == 0 and self._python_done:
                self._finalize_locked(from_com=True)
            return refs

    def _activate_completed(self, this, operation) -> int:
        self.completed = True
        try:
            ev = self.event
            if ev:
                self._k32.SetEvent(ev)
        except Exception:  # pragma: no cover
            pass
        return S_OK

    def wait(self, timeout_ms: int) -> bool:
        return self._k32.WaitForSingleObject(self.event, timeout_ms) == WAIT_OBJECT_0

    def finish_python(self, *, defer_op_ptr: int = 0) -> None:
        """Release Python's ownership ref; cleans up now if COM already released, else on COM's last Release."""
        with _ACTIVE_LOCK:
            if self._python_done:
                return
            self._python_done = True
            if defer_op_ptr:
                self._deferred_op_ptr = defer_op_ptr
            self._refs = max(0, self._refs - 1)
            if self._refs == 0:
                self._finalize_locked(from_com=False)

    def close(self) -> None:
        self.finish_python()


# ---------------------------------------------------------------------------
# Activation, initialization and capture
# ---------------------------------------------------------------------------


def _activate_process_loopback_client(pid: int, timeout_ms: int = ACTIVATION_TIMEOUT_MS) -> int:
    """Activate an `IAudioClient` that hears only process `pid` and its children."""
    pv, params = make_activation_params(pid)
    handler = _CompletionHandler()
    op_ptr = ctypes.c_void_p()
    in_flight = False
    completed = False
    try:
        mmdev = ctypes.WinDLL("mmdevapi")  # type: ignore[attr-defined]
        fn = mmdev.ActivateAudioInterfaceAsync
        fn.restype = ctypes.c_long
        fn.argtypes = [
            ctypes.c_wchar_p,
            ctypes.c_void_p,
            ctypes.POINTER(PROPVARIANT),
            ctypes.c_void_p,
            ctypes.POINTER(ctypes.c_void_p),
        ]
        iid_client = _guid(IID_IAUDIOCLIENT)
        handler.pin_for_com((pv, params, op_ptr))
        hr = fn(
            VIRTUAL_AUDIO_DEVICE_PROCESS_LOOPBACK,
            ctypes.byref(iid_client),
            ctypes.byref(pv),
            handler.pointer,
            ctypes.byref(op_ptr),
        )
        _check_hr(hr, "ActivateAudioInterfaceAsync(VAD\\Process_Loopback)")
        in_flight = True
        if not handler.wait(timeout_ms):
            raise _ActivationTimeout(f"Process loopback activation did not complete within {timeout_ms} ms")
        completed = True
        activate_hr = ctypes.c_long(0)
        unk = ctypes.c_void_p()
        _check_hr(
            _vcall(op_ptr.value, 3, ctypes.c_long,
                   (ctypes.POINTER(ctypes.c_long), ctypes.POINTER(ctypes.c_void_p)),
                   ctypes.byref(activate_hr), ctypes.byref(unk)),
            "IActivateAudioInterfaceAsyncOperation.GetActivateResult",
        )
        if activate_hr.value < 0:
            _release(unk.value)
            _check_hr(activate_hr.value, f"process loopback activation for PID {pid}")
        if not unk.value:
            raise OSError("Process loopback activation returned no IAudioClient")
        client = ctypes.c_void_p()
        try:
            _check_hr(
                _vcall(unk.value, 0, ctypes.c_long,
                       (ctypes.c_void_p, ctypes.POINTER(ctypes.c_void_p)),
                       ctypes.byref(iid_client), ctypes.byref(client)),
                "IUnknown.QueryInterface(IAudioClient)",
            )
        finally:
            _release(unk.value)
        if not client.value:
            raise OSError("QueryInterface(IAudioClient) returned null")
        return int(client.value)
    finally:
        if completed:
            _release(op_ptr.value)
            handler.finish_python()
        elif in_flight:
            # Release the operation now: the in-flight activation holds its own reference to
            # it. Holding ours until the handler's last Release could leak both forever, as
            # the operation keeps the handler alive. Only the handler (with the activation
            # payload and event handle) stays pinned until COM's final Release.
            _release(op_ptr.value)
            op_ptr.value = None
            handler.finish_python()
        else:
            _release(op_ptr.value)
            handler.finish_python()


def _initialize_client(client_ptr: int, sample_rate: int) -> None:
    """`IAudioClient::Initialize` with explicit float32 stereo (GetMixFormat is unsupported)."""
    fmt = make_float_waveformat(sample_rate)
    buffer_100ns = 10_000_000  # 1 s ring buffer: generous against GIL stalls
    _check_hr(
        _vcall(client_ptr, 3, ctypes.c_long,
               (ctypes.c_int, ctypes.c_uint32, ctypes.c_longlong, ctypes.c_longlong,
                ctypes.c_void_p, ctypes.c_void_p),
               AUDCLNT_SHAREMODE_SHARED, PROCESS_LOOPBACK_STREAM_FLAGS,
               buffer_100ns, 0, ctypes.addressof(fmt), None),
        f"IAudioClient.Initialize(process loopback, {sample_rate} Hz float32 stereo)",
    )


def _open_initialized_client(pid: int, sample_rate: int) -> tuple[int, int]:
    """Activate and initialize a client at `sample_rate`, else at 44.1 kHz. Returns (client, rate)."""
    rates = [sample_rate] + ([_FALLBACK_SAMPLE_RATE] if sample_rate != _FALLBACK_SAMPLE_RATE else [])
    last_exc: BaseException | None = None
    for rate in rates:
        client = _activate_process_loopback_client(pid)
        try:
            _initialize_client(client, rate)
        except OSError as exc:
            _release(client)
            last_exc = exc
            log.debug("Process loopback Initialize at %d Hz failed: %s", rate, exc)
            continue
        except BaseException:
            _release(client)
            raise
        return client, rate
    assert last_exc is not None
    raise last_exc


def _get_capture_client(client_ptr: int) -> int:
    iid_cap = _guid(IID_IAUDIOCAPTURECLIENT)
    cc = ctypes.c_void_p()
    _check_hr(
        _vcall(client_ptr, 14, ctypes.c_long,
               (ctypes.c_void_p, ctypes.POINTER(ctypes.c_void_p)),
               ctypes.byref(iid_cap), ctypes.byref(cc)),
        "IAudioClient.GetService(IAudioCaptureClient)",
    )
    if not cc.value:
        raise OSError("IAudioClient.GetService returned no IAudioCaptureClient")
    return int(cc.value)


def _start_client(client_ptr: int) -> None:
    _check_hr(_vcall(client_ptr, 10, ctypes.c_long, ()), "IAudioClient.Start")


def _stop_client(client_ptr: int) -> None:
    try:
        _vcall(client_ptr, 11, ctypes.c_long, ())
    except Exception:
        pass


def _pump_capture(cap_ptr: int, seconds: float, sample_rate: int) -> tuple[bytes, int, int]:
    """Read float32 stereo packets for `seconds`. Returns (raw, captured_frames, non_silent_packets).

    A silent process may deliver no packets at all, so missing time is zero-filled.
    """
    from ctypes import wintypes

    frame_bytes = _CHANNELS * _BYTES_PER_SAMPLE
    target_frames = max(1, int(round(seconds * sample_rate)))
    chunks: list[bytes] = []
    captured_frames = 0
    non_silent_packets = 0
    deadline = time.monotonic() + seconds + 0.5
    pkt_len = wintypes.UINT(0)
    data_ptr = ctypes.c_void_p()
    n_frames = wintypes.UINT(0)
    flags = wintypes.DWORD(0)
    dev_pos = ctypes.c_ulonglong(0)
    qpc_pos = ctypes.c_ulonglong(0)

    def next_packet_size() -> int:
        _check_hr(
            _vcall(cap_ptr, 5, ctypes.c_long, (ctypes.POINTER(wintypes.UINT),), ctypes.byref(pkt_len)),
            "GetNextPacketSize",
        )
        return int(pkt_len.value)

    while captured_frames < target_frames and time.monotonic() < deadline:
        if next_packet_size() == 0:
            time.sleep(0.01)
            continue
        while pkt_len.value > 0 and captured_frames < target_frames and time.monotonic() < deadline:
            _check_hr(
                _vcall(cap_ptr, 3, ctypes.c_long,
                       (ctypes.POINTER(ctypes.c_void_p), ctypes.POINTER(wintypes.UINT),
                        ctypes.POINTER(wintypes.DWORD), ctypes.POINTER(ctypes.c_ulonglong),
                        ctypes.POINTER(ctypes.c_ulonglong)),
                       ctypes.byref(data_ptr), ctypes.byref(n_frames),
                       ctypes.byref(flags), ctypes.byref(dev_pos), ctypes.byref(qpc_pos)),
                "GetBuffer",
            )
            got_frames = int(n_frames.value)
            try:
                keep = min(got_frames, target_frames - captured_frames)
                if keep > 0:
                    if (flags.value & AUDCLNT_BUFFERFLAGS_SILENT) or not data_ptr.value:
                        chunks.append(b"\x00" * (keep * frame_bytes))
                    else:
                        chunks.append(ctypes.string_at(data_ptr.value, keep * frame_bytes))
                        non_silent_packets += 1
                    captured_frames += keep
            finally:
                _vcall(cap_ptr, 4, ctypes.c_long, (wintypes.UINT,), n_frames.value)
            if got_frames == 0:
                break
            next_packet_size()

    if captured_frames < target_frames:
        chunks.append(b"\x00" * ((target_frames - captured_frames) * frame_bytes))
    return b"".join(chunks), captured_frames, non_silent_packets


def _is_digital_silence(raw: bytes) -> bool:
    return raw.count(0) == len(raw)


def capture_windows_process_loopback(
    seconds: float,
    output_path: str | Path,
    *,
    pid: int | None = None,
    sample_rate: int = 48000,
) -> dict[str, Any]:
    """Record only FL Studio's audio (its process tree) to a float32 stereo WAV.

    `pid` defaults to the running FL Studio (see `find_fl_pid_windows`). Raises
    `RuntimeError` when process loopback is unavailable or FL can't be identified,
    `ValueError` for bad arguments and `OSError` for WASAPI failures. Every COM
    pointer, event handle and partially written file is cleaned up on failure. After an
    activation timeout the thread's COM apartment stays initialized while the async
    operation is in flight; a later capture on the same thread balances it.
    """
    if not isinstance(seconds, (int, float)) or isinstance(seconds, bool) or not math.isfinite(seconds):
        raise ValueError("seconds must be a finite number")
    if not 0.05 <= float(seconds) <= MAX_CAPTURE_SECONDS:
        raise ValueError(f"seconds must be between 0.05 and {MAX_CAPTURE_SECONDS:g}")
    if isinstance(sample_rate, bool) or not isinstance(sample_rate, int) or not 8000 <= sample_rate <= 384000:
        raise ValueError("sample_rate must be an integer between 8000 and 384000 Hz")
    out = Path(output_path).expanduser().resolve()
    if out.suffix.lower() != ".wav":
        raise ValueError("output_path must end with .wav")
    if pid is not None and (isinstance(pid, bool) or not isinstance(pid, int) or pid <= 0):
        raise ValueError("pid must be a positive integer")

    if not process_loopback_available():
        if sys.platform != "win32":
            raise RuntimeError("Process loopback capture is only available on Windows")
        raise RuntimeError(
            f"Process loopback needs Windows 10 2004 (build {MIN_PROCESS_LOOPBACK_BUILD}) or newer; "
            f"this is build {windows_build_number()}"
        )
    target_pid = pid if pid is not None else find_fl_pid_windows()
    if target_pid is None:
        raise RuntimeError(
            "Couldn't identify a single running FL Studio process (FL64.exe). Start FL Studio, "
            "close any second instance, or pass pid explicitly."
        )

    _settle_deferred_uninit()
    did_init = _com_init()
    client_ptr: int | None = None
    cap_ptr: int | None = None
    started = False
    staged: Path | None = None
    activation_in_flight = False
    try:
        client_ptr, rate = _open_initialized_client(target_pid, sample_rate)
        cap_ptr = _get_capture_client(client_ptr)
        _start_client(client_ptr)
        started = True
        raw, captured_frames, non_silent_packets = _pump_capture(cap_ptr, float(seconds), rate)
        _stop_client(client_ptr)
        started = False

        out.parent.mkdir(parents=True, exist_ok=True)
        staged = out.with_name(f".{out.stem}.flmcp-{uuid.uuid4().hex[:8]}.wav.part")
        write_float32_wav(staged, raw, rate, _CHANNELS)
        os.replace(staged, out)
        staged = None
        frames = len(raw) // (_CHANNELS * _BYTES_PER_SAMPLE)
        return {
            "ok": True,
            "backend": "wasapi_process_loopback",
            "device": f"FL Studio process loopback (PID {target_pid})",
            "isolated_pid": target_pid,
            "path": str(out),
            "sample_rate": rate,
            "channels": _CHANNELS,
            "source_channels": _CHANNELS,
            "seconds": round(frames / rate, 3),
            "captured_frames": captured_frames,
            "silent_capture": non_silent_packets == 0 or _is_digital_silence(raw),
        }
    except _ActivationTimeout:
        activation_in_flight = True
        raise
    finally:
        if started and client_ptr:
            _stop_client(client_ptr)
        _release(cap_ptr)
        _release(client_ptr)
        if staged is not None:
            try:
                staged.unlink(missing_ok=True)
            except OSError:
                pass
        if did_init:
            if activation_in_flight:
                # COM can still complete the activation on an MTA worker thread and call the
                # handler. Tearing the apartment down under it is unsafe, so keep it for now.
                _defer_co_uninitialize()
                log.warning("Process loopback activation timed out; keeping COM initialized on this thread")
            else:
                _co_uninitialize()


__all__ = [
    "AUDIOCLIENT_ACTIVATION_PARAMS",
    "AUDIOCLIENT_PROCESS_LOOPBACK_PARAMS",
    "BLOB",
    "PROPVARIANT",
    "WAVEFORMATEX",
    "capture_windows_process_loopback",
    "find_fl_pid_windows",
    "make_activation_params",
    "make_float_waveformat",
    "process_loopback_available",
    "windows_build_number",
]

