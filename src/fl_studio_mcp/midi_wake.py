"""Native Windows and macOS MIDI wake signal for the file transport."""

from __future__ import annotations

import os
import sys
from collections.abc import Callable
from threading import Lock, RLock
from weakref import finalize

WAKE_MESSAGE = 0x01_77_BF  # CC 119, value 1, channel 16
_UTF8 = 0x08000100  # kCFStringEncodingUTF8
_WINMM_LOCK = RLock()


def _windows_outputs():
    import ctypes
    from ctypes import wintypes

    class MidiOutCaps(ctypes.Structure):
        _fields_ = [
            ("wMid", wintypes.WORD),
            ("wPid", wintypes.WORD),
            ("vDriverVersion", wintypes.UINT),
            ("szPname", wintypes.WCHAR * 32),
            ("wTechnology", wintypes.WORD),
            ("wVoices", wintypes.WORD),
            ("wNotes", wintypes.WORD),
            ("wChannelMask", wintypes.WORD),
            ("dwSupport", wintypes.DWORD),
        ]

    try:
        winmm = ctypes.WinDLL("winmm")
    except OSError:
        return [], None

    winmm.midiOutGetNumDevs.argtypes = []
    winmm.midiOutGetNumDevs.restype = wintypes.UINT
    winmm.midiOutGetDevCapsW.argtypes = [ctypes.c_size_t, ctypes.POINTER(MidiOutCaps), wintypes.UINT]
    winmm.midiOutGetDevCapsW.restype = wintypes.UINT
    winmm.midiOutOpen.argtypes = [
        ctypes.POINTER(wintypes.HANDLE), wintypes.UINT, ctypes.c_size_t, ctypes.c_size_t,
        wintypes.DWORD,
    ]
    winmm.midiOutOpen.restype = wintypes.UINT
    winmm.midiOutShortMsg.argtypes = [wintypes.HANDLE, wintypes.DWORD]
    winmm.midiOutShortMsg.restype = wintypes.UINT
    winmm.midiOutClose.argtypes = [wintypes.HANDLE]
    winmm.midiOutClose.restype = wintypes.UINT

    outputs = []
    with _WINMM_LOCK:
        for output_id in range(winmm.midiOutGetNumDevs()):
            caps = MidiOutCaps()
            if winmm.midiOutGetDevCapsW(output_id, ctypes.byref(caps), ctypes.sizeof(caps)) == 0:
                outputs.append((output_id, caps.szPname))

    def send(selected) -> bool:
        with _WINMM_LOCK:
            handle = wintypes.HANDLE()
            if winmm.midiOutOpen(ctypes.byref(handle), selected, 0, 0, 0) != 0:
                return False
            try:
                return winmm.midiOutShortMsg(handle, WAKE_MESSAGE) == 0
            finally:
                winmm.midiOutClose(handle)

    return outputs, send


class _WinMMWakeSender:
    """Serialized WinMM wake sender that re-resolves output IDs by port name on hot-plug."""

    def __init__(self, port_name: str, output_id: int) -> None:
        self.port_name = port_name
        self.output_id = output_id

    def _resolve_id(self, outputs: list[tuple[int, str]]) -> int | None:
        target = self.port_name.casefold()
        for oid, name in outputs:
            if name.casefold() == target:
                return oid
        fallback = wake_port_name([name for _, name in outputs])
        if fallback is not None:
            self.port_name = fallback
            return next(oid for oid, name in outputs if name == fallback)
        return None

    def __call__(self) -> bool:
        with _WINMM_LOCK:
            outputs, send = _outputs()
            if send is None:
                return False
            by_id = dict(outputs)
            current_name = by_id.get(self.output_id)
            if current_name is None or current_name.casefold() != self.port_name.casefold():
                resolved = self._resolve_id(outputs)
                if resolved is None:
                    return False
                self.output_id = resolved
            if send(self.output_id):
                return True
            # Send failed (e.g. USB MIDI hot-plug shifted IDs or loopMIDI restarted):
            # re-enumerate once and retry with the resolved output ID.
            outputs_retry, send_retry = _outputs()
            if send_retry is None:
                return False
            resolved_retry = self._resolve_id(outputs_retry)
            if resolved_retry is None:
                return False
            self.output_id = resolved_retry
            return send_retry(self.output_id)


def _coremidi():
    import ctypes as c

    ptr, ref, size = c.c_void_p, c.c_uint32, c.c_size_t
    def framework(name):
        return c.CDLL(f"/System/Library/Frameworks/{name}.framework/{name}")

    midi, cf = framework("CoreMIDI"), framework("CoreFoundation")
    for lib, name, result, args in (
        (midi, "MIDIGetNumberOfDestinations", size, []),
        (midi, "MIDIGetDestination", ref, [size]),
        (midi, "MIDIObjectGetStringProperty", c.c_int32, [ref, ptr, c.POINTER(ptr)]),
        (cf, "CFStringGetCString", c.c_bool, [ptr, ptr, c.c_long, ref]),
        (cf, "CFStringCreateWithCString", ptr, [ptr, c.c_char_p, ref]),
        (cf, "CFRelease", None, [ptr]),
        (midi, "MIDIClientCreate", c.c_int32, [ptr, ptr, ptr, c.POINTER(ref)]),
        (midi, "MIDIOutputPortCreate", c.c_int32, [ref, ptr, c.POINTER(ref)]),
        (midi, "MIDISourceCreate", c.c_int32, [ref, ptr, c.POINTER(ref)]),
        (midi, "MIDIPacketListInit", ptr, [ptr]),
        (midi, "MIDIPacketListAdd", ptr, [ptr, size, ptr, c.c_uint64, size, ptr]),
        (midi, "MIDISend", c.c_int32, [ref, ref, ptr]),
        (midi, "MIDIReceived", c.c_int32, [ref, ptr]),
        (midi, "MIDIPortDispose", c.c_int32, [ref]),
        (midi, "MIDIEndpointDispose", c.c_int32, [ref]),
        (midi, "MIDIClientDispose", c.c_int32, [ref]),
    ):
        fn = getattr(lib, name)
        fn.argtypes, fn.restype = args, result
    keys = [ptr.in_dll(midi, "kMIDIProperty" + k) for k in ("DisplayName", "Name")]
    return midi, cf, keys


def _host_clock():
    import ctypes as c

    now = c.CDLL(None).mach_absolute_time
    now.argtypes, now.restype = [], c.c_uint64
    return now


def _wake_packets(midi, timestamp):
    import ctypes as c

    packets = c.create_string_buffer(256)
    first = midi.MIDIPacketListInit(packets)
    data = WAKE_MESSAGE.to_bytes(3, "little")
    if first and midi.MIDIPacketListAdd(packets, len(packets), first, timestamp, len(data), data):
        return packets
    return None


def _dispose_source(midi, source, client):
    try:
        midi.MIDIEndpointDispose(source)
    finally:
        midi.MIDIClientDispose(client)


class CoreMidiVirtualSource:
    """A callable MIDI wake sender whose source remains visible in FL until closed."""

    def __init__(self, name="fLMCP"):
        import ctypes as c

        midi, cf, _ = _coremidi()
        self._clock = _host_clock()
        self._lock = Lock()
        self._midi = midi
        self.name = name
        client, source = c.c_uint32(), c.c_uint32()
        label = cf.CFStringCreateWithCString(None, name.encode("utf-8"), _UTF8)
        if not label:
            raise OSError("CoreMIDI could not allocate the virtual source name")
        try:
            status = midi.MIDIClientCreate(label, None, None, c.byref(client))
            if status:
                raise OSError(f"CoreMIDI could not create a client (OSStatus {status})")
            try:
                status = midi.MIDISourceCreate(client, label, c.byref(source))
                if status:
                    raise OSError(f"CoreMIDI could not create a virtual source (OSStatus {status})")
            except BaseException:
                midi.MIDIClientDispose(client)
                raise
        finally:
            cf.CFRelease(label)
        self._source = source
        self._dispose = finalize(self, _dispose_source, midi, source, client)

    def __call__(self) -> bool:
        with self._lock:
            if not self._dispose.alive:
                return False
            # MIDIReceived needs host ticks even for immediate delivery.
            packets = _wake_packets(self._midi, self._clock())
            return packets is not None and self._midi.MIDIReceived(self._source, packets) == 0

    def close(self) -> None:
        with self._lock:
            self._dispose()


def _mac_outputs():
    import ctypes as c

    midi, cf, keys = _coremidi()
    outputs = []
    for index in range(midi.MIDIGetNumberOfDestinations()):
        dest = midi.MIDIGetDestination(index)
        if not dest:
            continue
        for key in keys:
            name = c.c_void_p()
            if midi.MIDIObjectGetStringProperty(dest, key, c.byref(name)) or not name:
                continue
            try:
                buf = c.create_string_buffer(1024)
                if cf.CFStringGetCString(name, buf, len(buf), _UTF8) and buf.value:
                    outputs.append((dest, buf.value.decode("utf-8", "replace")))
                    break
            finally:
                cf.CFRelease(name)

    def send(dest):
        client, port = c.c_uint32(), c.c_uint32()
        label = cf.CFStringCreateWithCString(None, b"fLMCP", _UTF8)
        if not label:
            return False
        try:
            if midi.MIDIClientCreate(label, None, None, c.byref(client)):
                return False
            try:
                if midi.MIDIOutputPortCreate(client, label, c.byref(port)):
                    return False
                try:
                    packets = _wake_packets(midi, 0)
                    if packets is None:
                        return False
                    return midi.MIDISend(port, dest, packets) == 0
                finally:
                    midi.MIDIPortDispose(port)
            finally:
                midi.MIDIClientDispose(client)
        finally:
            cf.CFRelease(label)
    return outputs, send


def _outputs():
    try:
        if sys.platform == "darwin":
            return _mac_outputs()
        if sys.platform == "win32":
            return _windows_outputs()
    except (OSError, AttributeError, ValueError):
        pass
    return [], None


def midi_output_names() -> list[str]:
    return [name for _, name in _outputs()[0]]


def wake_port_name(names: list[str]) -> str | None:
    configured = os.environ.get("FLMCP_MIDI_PORT", "").strip().casefold()
    if sys.platform == "darwin" and configured == "virtual":
        return None
    if configured:
        return next((n for n in names if n.casefold() == configured), None)
    markers = ("flmcp", "iac" if sys.platform == "darwin" else "loopmidi")
    return next((n for marker in markers for n in names if marker in n.casefold()), None)


def virtual_wake_port_name() -> str:
    configured = os.environ.get("FLMCP_MIDI_PORT", "").strip()
    return configured if configured and configured.casefold() != "virtual" else "fLMCP"


def virtual_wake_available() -> bool:
    """Check native support without publishing another source from doctor."""
    try:
        _coremidi()
        _host_clock()
    except (OSError, AttributeError, ValueError):
        return False
    return True


def find_wake_sender() -> Callable[[], bool] | None:
    mac = sys.platform == "darwin"
    if not (mac and os.environ.get("FLMCP_MIDI_PORT", "").strip().casefold() == "virtual"):
        outputs, send = _outputs()
        selected = wake_port_name([name for _, name in outputs])
        if selected is not None:
            endpoint = next(endpoint for endpoint, name in outputs if name == selected)
            if sys.platform == "win32":
                return _WinMMWakeSender(selected, endpoint)
            return lambda: send(endpoint)
    if mac:
        try:
            return CoreMidiVirtualSource(virtual_wake_port_name())
        except (OSError, AttributeError, ValueError):
            pass
    return None
