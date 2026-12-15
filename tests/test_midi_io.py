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
    monkeypatch.setenv("FLMCP_TOOLSETS", "all")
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


def _vlq(value: int) -> bytes:
    return midi_io._vlq(value)


def _tempo_ev(delta: int, bpm: float) -> bytes:
    us = round(60_000_000 / bpm)
    return _vlq(delta) + b"\xff\x51\x03" + us.to_bytes(3, "big")


def _meter_ev(delta: int, num: int, den: int) -> bytes:
    return _vlq(delta) + bytes((0xff, 0x58, 4, num, den.bit_length() - 1, 24, 8))


def _name_ev(delta: int, text: str) -> bytes:
    raw = text.encode("utf-8")
    return _vlq(delta) + b"\xff\x03" + _vlq(len(raw)) + raw


def _prog_ev(delta: int, ch: int, prog: int) -> bytes:
    return _vlq(delta) + bytes((0xc0 | ch, prog))


def _note_ev(delta: int, ch: int, midi: int, vel: int, *, on: bool = True) -> bytes:
    return _vlq(delta) + bytes(((0x90 if on else 0x80) | ch, midi, vel))


def test_read_midi_multitrack_odd_meters_and_tempo_changes(tmp_path):
    """Verify exact tick->bar conversion across 4/4 -> 3/4 -> 6/8 -> 7/8 and tempo shifts."""
    ppq = 480
    # Bar 0..2: 4/4 (2 bars = 3840 ticks) @ 120 BPM
    # Bar 2..4: 3/4 (2 bars = 2880 ticks, tick 3840..6720) @ 140 BPM at tick 5280 (bar 3.0)
    # Bar 4..5: 6/8 (1 bar  = 1440 ticks, tick 6720..8160)
    # Bar 5..6: 7/8 (1 bar  = 1680 ticks, tick 8160..9840) @ 100 BPM
    conductor = (
        _name_ev(0, "Conductor")
        + _tempo_ev(0, 120.0)
        + _meter_ev(0, 4, 4)
        + _meter_ev(3840, 3, 4)      # tick 3840 -> bar 2.0
        + _tempo_ev(1440, 140.0)     # tick 5280 -> bar 3.0
        + _meter_ev(1440, 6, 8)      # tick 6720 -> bar 4.0
        + _meter_ev(1440, 7, 8)      # tick 8160 -> bar 5.0
        + _tempo_ev(0, 100.0)        # tick 8160 -> bar 5.0
        + EOT
    )
    # Track 1: Piano (ch 0, prog 0), includes a note crossing 4/4 -> 3/4 boundary and a full 7/8 bar note!
    piano = (
        _name_ev(0, "Grand Piano")
        + _prog_ev(0, 0, 0)
        # Note 1: starts at bar 1.5 (tick 2880, half bar before 3/4), ends at bar 2.5 (tick 3840 + 720 = 4560)
        + _note_ev(2880, 0, 60, 100, on=True)
        + _note_ev(1680, 0, 60, 0, on=False)
        # Note 2: starts at bar 5.0 (tick 8160, 7/8), lasts full 7/8 bar (1680 ticks -> bar 6.0)
        + _note_ev(3600, 0, 64, 127, on=True)
        + _note_ev(1680, 0, 64, 0, on=False)
        + EOT
    )
    # Track 2: Bass (ch 1, prog 33)
    bass = (
        _name_ev(0, "Electric Bass")
        + _prog_ev(0, 1, 33)
        + _note_ev(0, 1, 36, 110, on=True)
        + _note_ev(1920, 1, 36, 0, on=False)   # bar 0.0..1.0 in 4/4
        + _note_ev(4800, 1, 41, 90, on=True)   # tick 6720 = bar 4.0 (6/8)
        + _note_ev(1440, 1, 41, 0, on=False)   # tick 8160 = bar 5.0 (length = 1.0 bar in 6/8)
        + EOT
    )
    # Track 3: Drums (ch 9, GM drum channel)
    drums = (
        _name_ev(0, "Drum Kit")
        + _note_ev(0, 9, 36, 120, on=True)
        + _note_ev(240, 9, 36, 0, on=False)
        + _note_ev(240, 9, 38, 100, on=True)
        + _note_ev(240, 9, 38, 0, on=False)
        + EOT
    )

    path = tmp_path / "odd_meters.mid"
    path.write_bytes(_file(conductor, piano, bass, drums, fmt=1, ppq=ppq))

    res = midi_io.read_midi_multitrack(path)
    assert res["format"] == 1
    assert res["ppq"] == 480
    assert res["initial_bpm"] == pytest.approx(120.0, rel=1e-4)
    assert res["total_bars"] == pytest.approx(6.0)

    assert len(res["tempo_map"]) == 3
    assert [t["tick"] for t in res["tempo_map"]] == [0, 5280, 8160]
    assert [t["bar"] for t in res["tempo_map"]] == pytest.approx([0.0, 3.0, 5.0])
    assert [t["bpm"] for t in res["tempo_map"]] == pytest.approx([120.0, 140.0, 100.0], rel=1e-3)

    assert res["time_signature_map"] == [
        {"tick": 0, "bar": 0.0, "numerator": 4, "denominator": 4},
        {"tick": 3840, "bar": 2.0, "numerator": 3, "denominator": 4},
        {"tick": 6720, "bar": 4.0, "numerator": 6, "denominator": 8},
        {"tick": 8160, "bar": 5.0, "numerator": 7, "denominator": 8},
    ]

    assert len(res["tracks"]) == 4
    t_cond, t_piano, t_bass, t_drums = res["tracks"]
    assert t_cond["track_index"] == 0 and t_cond["name"] == "Conductor" and t_cond["note_count"] == 0
    assert t_cond["channels"] == [] and t_cond["is_drum"] is False

    assert t_piano["track_index"] == 1 and t_piano["name"] == "Grand Piano"
    assert t_piano["channels"] == [0] and t_piano["program"] == 0 and t_piano["is_drum"] is False
    assert t_piano["note_count"] == 2
    assert t_piano["notes"][0]["midi"] == 60
    assert t_piano["notes"][0]["start_bar"] == pytest.approx(1.5)
    assert t_piano["notes"][0]["length_bars"] == pytest.approx(1.0)
    assert t_piano["notes"][0]["start_tick"] == 2880 and t_piano["notes"][0]["length_ticks"] == 1680
    assert t_piano["notes"][0]["velocity"] == pytest.approx(100 / 127)
    assert t_piano["notes"][1]["start_bar"] == pytest.approx(5.0)
    assert t_piano["notes"][1]["length_bars"] == pytest.approx(1.0)
    assert t_piano["notes"][1]["start_tick"] == 8160 and t_piano["notes"][1]["length_ticks"] == 1680

    assert t_bass["program"] == 33 and t_bass["channels"] == [1] and t_bass["is_drum"] is False
    assert [n["start_bar"] for n in t_bass["notes"]] == pytest.approx([0.0, 4.0])
    assert [n["length_bars"] for n in t_bass["notes"]] == pytest.approx([1.0, 1.0])

    assert t_drums["channels"] == [9] and t_drums["is_drum"] is True and t_drums["note_count"] == 2


def test_read_midi_multitrack_format_0_and_defaults(tmp_path):
    """Format 0 multi-channel track preserves channel programs and applies 120 BPM / 4/4 defaults."""
    ppq = 96
    # No tempo or meter meta events -> defaults to 120 BPM, 4/4.
    track = (
        _name_ev(0, "Combined")
        + _prog_ev(0, 0, 4)    # Electric Piano 1
        + _prog_ev(0, 2, 81)   # Sawtooth Lead
        + _note_ev(0, 0, 60, 100, on=True)
        + _note_ev(0, 9, 36, 127, on=True)
        + _note_ev(96, 0, 60, 0, on=False)
        + _note_ev(0, 9, 36, 0, on=False)
        + _note_ev(0, 2, 72, 95, on=True)
        + _note_ev(288, 2, 72, 0, on=False)
        + EOT
    )
    path = tmp_path / "fmt0.mid"
    path.write_bytes(_file(track, fmt=0, ppq=ppq))

    res = midi_io.read_midi_multitrack(path)
    assert res["format"] == 0 and res["ppq"] == 96
    assert res["initial_bpm"] == pytest.approx(120.0)
    assert res["tempo_map"] == [{"tick": 0, "bar": 0.0, "bpm": 120.0}]
    assert res["time_signature_map"] == [{"tick": 0, "bar": 0.0, "numerator": 4, "denominator": 4}]
    assert res["total_bars"] == pytest.approx(1.0)
    assert len(res["tracks"]) == 1
    tr = res["tracks"][0]
    assert tr["channels"] == [0, 2, 9]
    assert tr["is_drum"] is False  # mixed multi-channel track
    assert tr["program"] == 4
    assert tr["channel_programs"] == {0: 4, 2: 81}
    assert tr["note_count"] == 3
    assert [n["channel"] for n in tr["notes"]] == [0, 9, 2]

    # Implicit tick-0 tempo/meter prepended when first events appear after tick 0.
    delayed = _tempo_ev(384, 150.0) + _meter_ev(0, 3, 4) + _note_ev(0, 0, 60, 100) + _note_ev(288, 0, 60, 0, on=False) + EOT
    p2 = tmp_path / "delayed.mid"
    p2.write_bytes(_file(delayed, fmt=0, ppq=96))
    r2 = midi_io.read_midi_multitrack(p2)
    assert r2["initial_bpm"] == pytest.approx(120.0)
    assert [e["tick"] for e in r2["tempo_map"]] == [0, 384]
    assert r2["tempo_map"][1]["bar"] == pytest.approx(1.0)
    assert r2["time_signature_map"] == [
        {"tick": 0, "bar": 0.0, "numerator": 4, "denominator": 4},
        {"tick": 384, "bar": 1.0, "numerator": 3, "denominator": 4},
    ]
    assert r2["tracks"][0]["notes"][0]["start_bar"] == pytest.approx(1.0)
    assert r2["tracks"][0]["notes"][0]["length_bars"] == pytest.approx(1.0)
    assert r2["total_bars"] == pytest.approx(2.0)


def test_read_midi_multitrack_rejects_corrupt_and_missing(tmp_path):
    with pytest.raises(FileNotFoundError):
        midi_io.read_midi_multitrack(tmp_path / "missing.mid")
    bad = tmp_path / "smpte.mid"
    bad.write_bytes(_file(EOT, fmt=0, ppq=0xe728))
    with pytest.raises(ValueError, match="SMPTE"):
        midi_io.read_midi_multitrack(bad)
