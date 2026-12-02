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
    monkeypatch.setattr(wake, "_host_clock", lambda: lambda: 0x123456780003)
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
    def create_source(client, label, out):
        assert client.value == 42 and label == 5
        out._obj.value = 43
        return 0
    midi.MIDISourceCreate.side_effect = create_source
    midi.MIDIPacketListInit.return_value = 0x123456780001
    midi.MIDIPacketListAdd.return_value = 0x123456780002
    midi.MIDISend.return_value = 0
    midi.MIDIReceived.return_value = 0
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
    midi.MIDISourceCreate.assert_not_called()


@pytest.mark.parametrize(("configured", "count", "name"), [
    (None, 0, "fLMCP"), ("Custom Input", 3, "Custom Input"), ("ViRtUaL", 3, "fLMCP"),
])
def test_virtual_source_fallback_override_and_lifecycle(mac, monkeypatch, configured, count, name):
    midi, cf = mac
    midi.MIDIGetNumberOfDestinations.return_value = count
    if configured is not None:
        monkeypatch.setenv("FLMCP_MIDI_PORT", configured)
    sender = wake.find_wake_sender()
    try:
        assert isinstance(sender, wake.CoreMidiVirtualSource) and sender.name == name
        if configured and configured.casefold() == "virtual":
            midi.MIDIGetNumberOfDestinations.assert_not_called()
        cf.CFStringCreateWithCString.assert_called_once_with(None, name.encode(), 0x08000100)
        cf.CFRelease.assert_called_with(5)
        assert sender() and sender()
        midi.MIDISourceCreate.assert_called_once()
        assert midi.MIDIReceived.call_count == 2
        endpoint, packets = midi.MIDIReceived.call_args.args
        assert endpoint.value == 43
        assert midi.MIDIPacketListAdd.call_args.args == (
            packets, len(packets), 0x123456780001, 0x123456780003, 3, bytes((191, 119, 1)))
        midi.MIDIOutputPortCreate.assert_not_called()
        midi.MIDIPacketListAdd.return_value = None
        assert sender() is False and midi.MIDIReceived.call_count == 2
    finally:
        sender.close()
    sender.close()
    assert sender() is False
    assert midi.MIDIEndpointDispose.call_args.args[0].value == 43
    assert midi.MIDIClientDispose.call_args.args[0].value == 42
    assert midi.MIDIEndpointDispose.call_count == midi.MIDIClientDispose.call_count == 1


def test_bridge_holds_virtual_source_until_closed(mac, monkeypatch, tmp_path):
    from fl_studio_mcp.bridge_client import BridgeClient
    from fl_studio_mcp.tools import meta
    from test_fl_windows import Registrar

    midi, _ = mac
    monkeypatch.setenv("FLMCP_MIDI_PORT", "virtual")
    client = BridgeClient(bridge_dir=tmp_path)
    client.prepare_wake()
    sender = client._wake_sender
    assert sender() and client._wake_sender is sender
    midi.MIDISourceCreate.assert_called_once()
    monkeypatch.setattr(meta, "get_client", lambda: client)
    monkeypatch.setattr(client, "ping", lambda: {"delivered": sender()})
    registrar = Registrar()
    meta.register(registrar, lambda: {})
    assert registrar.tools["fl_reconnect"]() == {"online": True, "delivered": True}
    assert client._wake_sender is sender
    midi.MIDISourceCreate.assert_called_once()
    midi.MIDIEndpointDispose.assert_not_called()
    client.close()
    assert sender() is False
    midi.MIDIEndpointDispose.assert_called_once()


def test_bridge_reconnect_rediscovers_external_destination(tmp_path, monkeypatch):
    from fl_studio_mcp import bridge_client

    discover = Mock(side_effect=[Mock(), Mock()])
    monkeypatch.setattr(bridge_client, "find_wake_sender", discover)
    client = bridge_client.BridgeClient(bridge_dir=tmp_path)
    original = client._wake_sender
    client.reconnect()
    assert client._wake_sender is not original and discover.call_count == 2


def test_stdio_server_publishes_virtual_source_before_run(mac, monkeypatch, tmp_path):
    from fl_studio_mcp import bridge_client, server

    midi, _ = mac
    monkeypatch.setenv("FLMCP_MIDI_PORT", "virtual")
    client = bridge_client.BridgeClient(bridge_dir=tmp_path)
    monkeypatch.setattr(bridge_client, "get_client", lambda: client)

    def run():
        midi.MIDISourceCreate.assert_called_once()
        midi.MIDIEndpointDispose.assert_not_called()
        raise RuntimeError("stdio closed")

    monkeypatch.setattr(server, "build_app", lambda: Mock(run=run))
    with pytest.raises(RuntimeError, match="stdio closed"):
        server.main()
    midi.MIDIEndpointDispose.assert_called_once()


@pytest.mark.parametrize(("fail", "clients"), [("MIDIClientCreate", 0), ("MIDISourceCreate", 1)])
def test_virtual_creation_failure_releases_resources(mac, monkeypatch, fail, clients):
    midi, cf = mac
    monkeypatch.setenv("FLMCP_MIDI_PORT", "virtual")
    fn = getattr(midi, fail)
    fn.side_effect = None
    fn.return_value = -1
    assert wake.find_wake_sender() is None
    cf.CFRelease.assert_called_once_with(5)
    midi.MIDIEndpointDispose.assert_not_called()
    assert midi.MIDIClientDispose.call_count == clients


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
    monkeypatch.setattr(wake, "_coremidi", Mock(side_effect=OSError("no framework")))
    assert wake.midi_output_names() == [] and wake.find_wake_sender() is None
    assert not wake.virtual_wake_available()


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
    assert midi.MIDISourceCreate.argtypes == [c.c_uint32, c.c_void_p, c.POINTER(c.c_uint32)]
    assert midi.MIDIReceived.argtypes == [c.c_uint32, c.c_void_p]
    assert midi.MIDIEndpointDispose.argtypes == [c.c_uint32]
