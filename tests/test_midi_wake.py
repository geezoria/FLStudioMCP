import ctypes as c
from unittest.mock import Mock

import pytest

from fl_studio_mcp import midi_wake as wake


@pytest.fixture
def mac(monkeypatch):
    midi, cf = Mock(), Mock()
    monkeypatch.setattr(wake.sys, "platform", "darwin")
    monkeypatch.delenv("FLMCP_MIDI_PORT", raising=False)
    monkeypatch.setattr(wake, "_coremidi", lambda: (midi, cf, [10, 11]))
    midi.MIDIGetNumberOfDestinations.return_value = 3
    midi.MIDIGetDestination.side_effect = lambda i: i + 101
    def prop(dest, key, out):
        if dest == 102 and key == 10:
            return -1
        out._obj.value = dest
        return 0
    midi.MIDIObjectGetStringProperty.side_effect = prop
    def string(name, buf, size, encoding):
        buf.value = {101: b"IAC Bus", 102: b"fLMCP", 103: b"Other"}[name.value]
        return True
    cf.CFStringGetCString.side_effect = string
    cf.CFStringCreateWithCString.return_value = 5
    def create(*args):
        args[-1]._obj.value = 42
        return 0
    midi.MIDIClientCreate.side_effect = midi.MIDIOutputPortCreate.side_effect = create
    midi.MIDIPacketListInit.return_value = 0x123456780001
    midi.MIDIPacketListAdd.return_value = 0x123456780002
    midi.MIDISend.return_value = 0
    return midi, cf


def test_core_midi_selection_packets_and_disposal(mac, monkeypatch):
    midi, cf = mac
    assert wake.midi_output_names() == ["IAC Bus", "fLMCP", "Other"]
    assert cf.CFRelease.call_count == 3
    for configured, expected in [(None, 102), ("other", 103), ("IAC Bus", 101)]:
        if configured:
            monkeypatch.setenv("FLMCP_MIDI_PORT", configured)
        sender = wake.find_wake_sender()
        assert sender()
        buf, size, first, timestamp, length, message = midi.MIDIPacketListAdd.call_args.args
        assert size == len(buf) and first == 0x123456780001
        assert (timestamp, length, message) == (0, 3, bytes((191, 119, 1)))
        assert midi.MIDISend.call_args.args[1:] == (expected, buf)
        cf.CFRelease.assert_called_with(5)
    assert midi.MIDIPortDispose.call_count == midi.MIDIClientDispose.call_count == 3
    monkeypatch.setenv("FLMCP_MIDI_PORT", "absent")
    assert wake.find_wake_sender() is None


@pytest.mark.parametrize("fail,ports,clients", [("MIDIClientCreate", 0, 0),
    ("MIDIOutputPortCreate", 0, 1), ("MIDIPacketListAdd", 1, 1), ("MIDISend", 1, 1)])
def test_core_midi_failure_releases_acquired_resources(mac, fail, ports, clients):
    midi, cf = mac
    fn = getattr(midi, fail)
    fn.side_effect = None
    fn.return_value = 0 if fail == "MIDIPacketListAdd" else -1
    assert wake.find_wake_sender()() is False
    assert (midi.MIDIPortDispose.call_count, midi.MIDIClientDispose.call_count) == (ports, clients)
    cf.CFRelease.assert_called_with(5)


def test_missing_framework_and_no_endpoints(mac, monkeypatch):
    midi, _ = mac
    midi.MIDIGetNumberOfDestinations.return_value = 0
    assert wake.find_wake_sender() is None
    monkeypatch.setattr(wake, "_coremidi", Mock(side_effect=OSError("no framework")))
    assert wake.midi_output_names() == [] and wake.find_wake_sender() is None


def test_wake_platform_preferences(monkeypatch):
    monkeypatch.delenv("FLMCP_MIDI_PORT", raising=False)
    for platform, name in [("darwin", "IAC Bus A"), ("win32", "loopMIDI Port")]:
        monkeypatch.setattr(wake.sys, "platform", platform)
        assert wake.wake_port_name(["hardware", name]) == name
        assert wake.wake_port_name([name, "dedicated fLMCP"]) == "dedicated fLMCP"


def test_coremidi_ctypes_pointer_signatures(monkeypatch):
    midi, cf = Mock(), Mock()
    monkeypatch.setattr(c, "CDLL", lambda path: midi if "CoreMIDI" in path else cf)
    # Real data symbols without a framework are unavailable; binding happens before lookup.
    with pytest.raises((TypeError, ValueError, AttributeError)):
        wake._coremidi()
    assert midi.MIDIPacketListInit.restype is c.c_void_p
    assert midi.MIDIPacketListAdd.argtypes[2:5] == [c.c_void_p, c.c_uint64, c.c_size_t]
    assert midi.MIDISend.argtypes == [c.c_uint32, c.c_uint32, c.c_void_p]
