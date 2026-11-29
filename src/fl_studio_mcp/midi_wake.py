"""Native Windows and macOS MIDI wake signal for the file transport."""

from __future__ import annotations

import os
import sys
from collections.abc import Callable

WAKE_MESSAGE = 0x01_77_BF  # CC 119, value 1, channel 16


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
    winmm.midiOutOpen.argtypes = [
        ctypes.POINTER(wintypes.HANDLE), wintypes.UINT, ctypes.c_size_t, ctypes.c_size_t,
        wintypes.DWORD,
    ]
    winmm.midiOutShortMsg.argtypes = [wintypes.HANDLE, wintypes.DWORD]
    winmm.midiOutClose.argtypes = [wintypes.HANDLE]

    outputs = []
    for output_id in range(winmm.midiOutGetNumDevs()):
        caps = MidiOutCaps()
        if winmm.midiOutGetDevCapsW(output_id, ctypes.byref(caps), ctypes.sizeof(caps)) == 0:
            outputs.append((output_id, caps.szPname))

    def send(selected) -> bool:
        handle = wintypes.HANDLE()
        if winmm.midiOutOpen(ctypes.byref(handle), selected, 0, 0, 0) != 0:
            return False
        try:
            return winmm.midiOutShortMsg(handle, WAKE_MESSAGE) == 0
        finally:
            winmm.midiOutClose(handle)

    return outputs, send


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
        (midi, "MIDIPacketListInit", ptr, [ptr]),
        (midi, "MIDIPacketListAdd", ptr, [ptr, size, ptr, c.c_uint64, size, ptr]),
        (midi, "MIDISend", c.c_int32, [ref, ref, ptr]),
        (midi, "MIDIPortDispose", c.c_int32, [ref]),
        (midi, "MIDIClientDispose", c.c_int32, [ref]),
    ):
        fn = getattr(lib, name)
        fn.argtypes, fn.restype = args, result
    keys = [ptr.in_dll(midi, "kMIDIProperty" + k) for k in ("DisplayName", "Name")]
    return midi, cf, keys


def _mac_outputs():
    import ctypes as c

    midi, cf, keys = _coremidi()
    utf8 = 0x08000100  # kCFStringEncodingUTF8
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
                if cf.CFStringGetCString(name, buf, len(buf), utf8) and buf.value:
                    outputs.append((dest, buf.value.decode("utf-8", "replace")))
                    break
            finally:
                cf.CFRelease(name)

    def send(dest):
        client, port = c.c_uint32(), c.c_uint32()
        label = cf.CFStringCreateWithCString(None, b"fLMCP", utf8)
        if not label:
            return False
        try:
            if midi.MIDIClientCreate(label, None, None, c.byref(client)):
                return False
            try:
                if midi.MIDIOutputPortCreate(client, label, c.byref(port)):
                    return False
                try:
                    packets = c.create_string_buffer(256)
                    first = midi.MIDIPacketListInit(packets)
                    data = WAKE_MESSAGE.to_bytes(3, "little")
                    if not first or not midi.MIDIPacketListAdd(packets, len(packets), first, 0, 3, data):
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
    configured = os.environ.get("FLMCP_MIDI_PORT", "").casefold()
    if configured:
        return next((n for n in names if n.casefold() == configured), None)
    markers = ("flmcp", "iac" if sys.platform == "darwin" else "loopmidi")
    return next((n for marker in markers for n in names if marker in n.casefold()), None)


def find_wake_sender() -> Callable[[], bool] | None:
    outputs, send = _outputs()
    selected = wake_port_name([name for _, name in outputs])
    if selected is None:
        return None
    endpoint = next(endpoint for endpoint, name in outputs if name == selected)
    return lambda: send(endpoint)
