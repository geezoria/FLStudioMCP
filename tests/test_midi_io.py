import struct
from unittest.mock import Mock

import pytest
from anyio import run
from mcp.client import Client

from fl_studio_mcp import midi_io
from fl_studio_mcp.protocol import RPCError
from fl_studio_mcp.server import build_app
from fl_studio_mcp.tools import piano_roll
from test_fl_windows import Registrar

EOT = b"\x00\xff\x2f\x00"


def _chunk(name, data):
    return struct.pack(">4sI", name, len(data)) + data


def _file(*tracks, fmt=1, ppq=96, count=None):
    return (_chunk(b"MThd", struct.pack(">HHH", fmt, len(tracks) if count is None else count, ppq))
            + _chunk(b"JUNK", b"ignored") + b"".join(_chunk(b"MTrk", t) for t in tracks))


def test_format_1_running_status_metadata_sysex_fifo_and_track_selection(tmp_path):
    conductor = (
        b"\x00\xff\x03\x05Meter\x00\xff\x51\x03\x06\x1a\x80"  # 150 BPM
        b"\x00\xff\x58\x04\x07\x03\x18\x08"  # 7/8
        b"\x60\xff\x51\x03\x07\xa1\x20"
    )
    musical = (
        b"\x00\xff\x03\x04Lead"
        b"\x00\xc1\x05\x00\x06\x00\xd1\x20\x00\xe1\x00\x40"
        b"\x00\xb1\x01\x40\x00\xa1\x3c\x20"
        b"\x00\xf0\x03\x01\x02\xf7\x00\xf7\x02\x90\xf8"
        b"\x00\xff\x7f\x02\xfe\xff"
        b"\x00\x91\x3c\x40\x60\x3c\x7f"  # Starts at 0 and 96.
        b"\x81\x00\x3c\x00\x60\x81\x3c\x10"  # Ends at 224 and 320.
        b"\x00\x90\x3d\x7f\x10\x3d\x00"  # Separate MIDI channel.
        b"\x00\x90\x7f\x01"  # Ignore an unpaired onset.
    )
    path = tmp_path / "input.mid"
    other = b"\x00\x92\x40\x7f\x30\x82\x40\x00"
    path.write_bytes(_file(conductor + EOT, musical + EOT, other + EOT))
    result = midi_io.read_midi(path, track=1, channel_filter=1)
    assert (result["format"], result["ppq"], result["bpm"], result["time_signature"]) == (1, 96, 150, (7, 8))
    assert result["tracks"] == [
        {"index": 0, "name": "Meter", "note_count": 0},
        {"index": 1, "name": "Lead", "note_count": 3},
        {"index": 2, "name": "", "note_count": 1},
    ]
    assert [n["midi"] for n in result["notes"]] == [60, 60]
    assert [n["velocity"] for n in result["notes"]] == [64 / 127, 1]
    assert [n["time_bars"] for n in result["notes"]] == pytest.approx([0, 96 / 336])
    assert [n["duration_bars"] for n in result["notes"]] == pytest.approx([224 / 336, 224 / 336])
    assert [n["midi"] for n in midi_io.read_midi(path)["notes"]] == [60, 64, 60, 61]

    clipped = midi_io.read_midi(path, track=1, channel_filter=1, offset_bars=-.25, max_bars=.5)
    assert [n["time_bars"] for n in clipped["notes"]] == pytest.approx([0, 96 / 336 - .25])
    assert [n["duration_bars"] for n in clipped["notes"]] == pytest.approx([224 / 336 - .25, .75 - 96 / 336])
    assert midi_io.read_midi(path, track=1, offset_bars=1, max_bars=1)["notes"] == []


def test_format_0_write_round_trip_and_off_before_on(tmp_path):
    path = tmp_path / "export" / "notes.mid"
    notes = [
        {"midi": 60, "time": 0, "duration": 1.5, "velocity": 0.5},
        {"midi": 60, "time_bars": 0.5, "duration_bars": 0.5, "velocity": 101},
        {"midi": 127, "time_bars": 1, "duration_bars": 0.25, "velocity": 0},
    ]
    size = midi_io.write_midi(path, notes, bpm=100, time_signature=(3, 4), ppq=96, track_name="Píano")
    data = path.read_bytes()
    assert size == len(data)
    assert data.startswith(b"MThd\x00\x00\x00\x06\x00\x00\x00\x01\x00\x60MTrk")
    assert b"\x81\x10\x80\x3c\x00\x00\x90\x3c\x65" in data
    result = midi_io.read_midi(path)
    assert (result["format"], result["bpm"], result["time_signature"]) == (0, 100, (3, 4))
    assert result["tracks"] == [{"index": 0, "name": "Píano", "note_count": 3}]
    assert result["notes"] == [
        {"midi": 60, "time_bars": 0, "duration_bars": .5, "velocity": 64 / 127, "color": 0},
        {"midi": 60, "time_bars": .5, "duration_bars": .5, "velocity": 101 / 127, "color": 0},
        {"midi": 127, "time_bars": 1, "duration_bars": .25, "velocity": 1 / 127, "color": 0},
    ]
    midi_io.write_midi(path, [])
    assert midi_io.read_midi(path)["notes"] == []
    assert list(path.parent.iterdir()) == [path]


@pytest.mark.parametrize(("data", "message"), [
    (b"not midi", "Unexpected end"),
    (_file(EOT, fmt=2), "format 2"),
    (_file(EOT, ppq=0xe728), "SMPTE"),
    (_file(EOT, ppq=0), "PPQ"),
    (_file(EOT, count=2), "declares 2"),
    (_file(b"\x80\x80\x80\x80" + EOT), "four bytes"),
    (_file(b"\x00\x40\x40" + EOT), "without running status"),
    (_file(b"\x00\x90\x3c\x60\x00\xff\x01\x00\x00\x3c\x00" + EOT), "without running status"),
    (_file(b"\x00\xf0\x7f" + EOT), "Unexpected end"),
    (_file(b"\x00\xff\x51\x03\x00\x00\x00" + EOT), "Set Tempo"),
    (_file(b"\x00\xff\x51\x02\x07\xa1" + EOT), "Set Tempo"),
    (_file(b"\x00\xff\x58\x03\x04\x02\x18" + EOT), "Time Signature"),
    (_file(b"\x00\xff\x58\x04\x04\xff\x18\x08" + EOT), "Time Signature"),
    (_file(b"\x00\x90\x40\xf0" + EOT), "channel event data"),
    (_file(b"\x00\x90\x40\x7f"), "missing its End of Track"),
    (_file(EOT)[:-1], "Unexpected end"),
])
def test_corrupt_midi(tmp_path, data, message):
    path = tmp_path / "bad.mid"
    path.write_bytes(data)
    with pytest.raises(ValueError, match=message):
        midi_io.read_midi(path)


def test_validation_and_atomic_replace_failure(tmp_path, monkeypatch):
    path = tmp_path / "missing.mid"
    with pytest.raises(FileNotFoundError):
        midi_io.read_midi(path)
    midi_io.write_midi(path, [])
    original = path.read_bytes()
    for filters in ({"track": 1}, {"channel_filter": 16}, {"max_bars": 0}, {"offset_bars": float("inf")}):
        with pytest.raises(ValueError):
            midi_io.read_midi(path, **filters)
    for options in ({"bpm": 0}, {"ppq": 0x8000}, {"time_signature": (4, 3)}):
        with pytest.raises(ValueError):
            midi_io.write_midi(path, [], **options)
    with pytest.raises(ValueError, match="duration"):
        midi_io.write_midi(path, [{"midi": 60, "duration": -1}])
    monkeypatch.setattr(midi_io.os, "replace", Mock(side_effect=PermissionError("locked")))
    with pytest.raises(PermissionError):
        midi_io.write_midi(path, [{"midi": 60}])
    assert path.read_bytes() == original and list(tmp_path.iterdir()) == [path]


def test_piano_roll_import_export_mcp_roundtrip(tmp_path, monkeypatch):
    monkeypatch.delenv("FLMCP_TOOLSETS", raising=False)
    monkeypatch.delenv("FLMCP_DISABLE_TOOLS", raising=False)
    path = tmp_path / "notes.mid"
    state = {"notes": [{"midi": 67, "time_quarters": 3.5, "duration_quarters": 1.75, "velocity": 1}],
             "time_signature": [7, 8]}
    stage = Mock(return_value={"ok": True, "state": state})
    client = Mock()
    client.call.return_value = {"bpm": 150.0}
    monkeypatch.setattr(piano_roll, "stage_and_run", stage)
    monkeypatch.setattr(piano_roll, "get_client", lambda: client)

    async def exercise():
        async with Client(build_app()) as mcp:
            result = await mcp.call_tool("piano_roll_export_midi", {
                "output_path": str(path), "channel": 2, "pattern": 3, "track_name": "Saved",
            })
            assert not result.is_error
            assert result.structured_content == {
                "ok": True, "output_path": str(path), "note_count": 1,
                "bpm": 150, "time_signature": [7, 8], "bytes_written": path.stat().st_size,
                "ppq": 480, "skipped_muted_count": 0, "overlap_affected_note_count": 0, "warnings": [],
            }
            stage.assert_called_once_with([{"action": "export_only"}], wait_sec=5.0,
                                          channel=2, pattern=3, require_target=True)
            client.call.assert_called_once_with("transport.status")
            stage.return_value = {"ok": True, "state": {"applied_count": 1, "errors": []}}
            result = await mcp.call_tool("piano_roll_import_midi", {
                "path": str(path), "track": 0, "channel_filter": 0, "channel": 3,
                "pattern": 4, "offset_bars": .5, "max_bars": 1.75, "clear_first": True,
            })
            assert not result.is_error
            assert result.structured_content["import_note_count"] == 1
            assert result.structured_content["source"]["tracks"][0]["name"] == "Saved"
            stage.assert_called_with([{"action": "import_notes", "clear_first": True, "notes": [
                {"midi": 67, "time_bars": 1.5, "duration_bars": .25, "velocity": 1, "color": 0},
            ]}], channel=3, pattern=4, require_target=True)
            stage.reset_mock()
            result = await mcp.call_tool("piano_roll_import_midi", {"path": str(tmp_path / "missing.mid")})
            assert result.is_error
            stage.assert_not_called()
    run(exercise)


def test_export_offline_timing_override_and_failed_target(tmp_path, monkeypatch):
    stage = Mock(return_value={"ok": True, "state": {"time_signature": [7, 8], "notes": [
        {"midi": 60, "time_quarters": 3.5, "duration_quarters": 1.75, "velocity": 1},
    ]}})
    client = Mock()
    client.call.side_effect = RPCError("transport.status", "bridge unavailable")
    monkeypatch.setattr(piano_roll, "stage_and_run", stage)
    monkeypatch.setattr(piano_roll, "get_client", lambda: client)
    registrar = Mock()
    tools = {}
    registrar.write.side_effect = lambda *a, **k: lambda func: tools.setdefault(func.__name__, func)
    piano_roll.register(registrar)
    export = tools["piano_roll_export_midi"]
    path = tmp_path / "offline.mid"
    result = export(str(path))
    assert (result["bpm"], result["time_signature"]) == (120, [7, 8])
    assert midi_io.read_midi(path)["notes"][0]["time_bars"] == 1
    result = export(str(path), bpm=125)
    assert (result["bpm"], result["time_signature"]) == (125, [7, 8])
    assert [call.args[0] for call in client.call.call_args_list] == ["transport.status", "project.metadata"]
    before = path.read_bytes()
    stage.return_value = {"ok": False, "error": "target unavailable"}
    assert export(str(path), channel=2)["error"] == "target unavailable"
    assert path.read_bytes() == before


@pytest.mark.parametrize("filename,message", [
    ("project.flp", "extension"),
    ("CON.MID", "reserved Windows device"),
    ("AUX/report.midi", "reserved Windows device"),
    ("lpt².mid", "reserved Windows device"),
    ("track.mid:alternate.midi", "alternate data stream"),
    ("folder.midi", "directory"),
])
def test_export_rejects_invalid_paths_before_triggering(tmp_path, monkeypatch, filename, message):
    registrar = Registrar()
    piano_roll.register(registrar)
    stage = Mock()
    monkeypatch.setattr(piano_roll, "stage_and_run", stage)
    (tmp_path / "folder.midi").mkdir()
    saved = tmp_path / "project.flp"
    saved.write_bytes(b"FLhd original project bytes")
    with pytest.raises(ValueError, match=message):
        registrar.tools["piano_roll_export_midi"](str(tmp_path / filename))
    stage.assert_not_called()
    assert saved.read_bytes() == b"FLhd original project bytes"


@pytest.mark.parametrize("path", [
    r"\\?\B:\session\song.mid",
    r"\\?\UNC\server\share\session\song.mid",
    r"\\.\B:\session\song.mid",
])
def test_export_accepts_windows_path_prefixes_and_rejects_streams(monkeypatch, path):
    monkeypatch.setattr(type(midi_io.Path()), "is_dir", lambda _: False)
    assert midi_io.validate_output_path(path).suffix == ".mid"
    with pytest.raises(ValueError, match="alternate data stream"):
        midi_io.validate_output_path(path + ":stream")


def test_import_rejects_nonregular_oversized_and_over_budget_before_staging(tmp_path, monkeypatch):
    stage = Mock()
    monkeypatch.setattr(piano_roll, "stage_and_run", stage)
    registrar = Registrar()
    piano_roll.register(registrar)
    load = registrar.tools["piano_roll_import_midi"]
    with pytest.raises(ValueError, match="regular file"):
        load(str(tmp_path))

    path = tmp_path / "input.mid"
    with path.open("wb") as stream:
        stream.truncate(midi_io.MAX_FILE_BYTES + 1)
    with pytest.raises(ValueError, match="file size limit"):
        load(str(path), clear_first=True)

    # Each track fits individually; budgets apply across all tracks even when filtered.
    control = b"\x00\xb0\x07\x10"
    monkeypatch.setattr(midi_io, "MAX_EVENTS", 4)
    path.write_bytes(_file(control * 2 + EOT, control * 2 + EOT))
    with pytest.raises(ValueError, match="event limit"):
        load(str(path), track=0, clear_first=True)

    note = b"\x00\x90\x3c\x60\x01\x80\x3c\x00"
    monkeypatch.setattr(midi_io, "MAX_EVENTS", 20)
    monkeypatch.setattr(midi_io, "MAX_NOTES", 1)
    path.write_bytes(_file(note + EOT, note + EOT))
    with pytest.raises(ValueError, match="note limit"):
        load(str(path), track=0, clear_first=True)
    stage.assert_not_called()


def test_export_native_ppq_color_muted_notes_and_overlap_warning(tmp_path, monkeypatch):
    def note(midi, tick, duration, color, muted=False):
        return {"midi": midi, "time_quarters": tick / 960, "duration_quarters": duration / 960,
                "velocity": 1, "color": color, "muted": muted}

    state = {"ppq": 960, "time_signature": [4, 4], "notes": [
        note(60, 0, 4, 2), note(60, 1, 1, 2), note(60, 1, 1, 15), note(62, 1, 1, 0, muted=True),
    ]}
    monkeypatch.setattr(piano_roll, "stage_and_run", Mock(return_value={"ok": True, "state": state}))
    registrar = Registrar()
    piano_roll.register(registrar)
    output = tmp_path / "score.MIDI"
    export = registrar.tools["piano_roll_export_midi"]
    result = export(str(output), bpm=120)
    assert (result["note_count"], result["skipped_muted_count"], result["ppq"]) == (3, 1, 960)
    assert result["overlap_affected_note_count"] == 2 and "FIFO" in result["warnings"][0]
    emitted = midi_io.read_midi(output)
    assert emitted["ppq"] == 960
    assert [round(n["time_bars"] * 960 * 4) for n in emitted["notes"]] == [0, 1, 1]
    assert [(n["midi"], n["color"]) for n in emitted["notes"]] == [(60, 2), (60, 2), (60, 15)]
    result = export(str(output), bpm=120, include_muted=True)
    assert (result["note_count"], result["skipped_muted_count"]) == (4, 0)
    assert (62, 0) in [(n["midi"], n["color"]) for n in midi_io.read_midi(output)["notes"]]
