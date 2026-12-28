import struct

import pytest

from fl_studio_mcp.flp_parser import inspect_flp, song_title


def event(key, value):
    if key < 192:
        return bytes([key]) + value.to_bytes(1 << (key // 64), "little")
    n = len(value)
    prefix = bytearray([key])
    while n >= 128:
        prefix.append((n & 127) | 128)
        n >>= 7
    return prefix + bytes([n]) + value


def project(body, count=1):
    return b"FLhd" + struct.pack("<IHHH", 6, 0, count, 96) + b"FLdt" + struct.pack("<I", len(body)) + body


def string(value):
    return (value + "\0").encode("utf-16le")


@pytest.mark.parametrize("size", [0, 3, 5, 6, 9])
@pytest.mark.parametrize("actual", [0, 2, 5, 6, 10])
def test_bounded_read_survives_growth_and_shrinkage(size, actual):
    from io import BytesIO
    from fl_studio_mcp._bounded_io import read_bounded

    data = bytes(range(actual))
    stream = BytesIO(data)
    assert read_bounded(stream, 5, size) == data[:6]
    assert stream.tell() == min(6, actual)


def test_small_file_read_allocation_is_bounded_by_its_size(tmp_path, monkeypatch):
    from pathlib import Path
    from unittest.mock import Mock
    from fl_studio_mcp.flp_parser import _read

    path = tmp_path / "small.flp"
    path.write_bytes(b"test")
    with path.open("rb") as stream:
        spy = Mock(wraps=stream.read)
        monkeypatch.setattr(stream, "read", spy)
        monkeypatch.setattr(Path, "open", lambda *args: stream)
        assert _read(path) == b"test"
        spy.assert_called_once_with(5)


@pytest.mark.parametrize("stride", [32, 60, 80, 88])
def test_project_entities_and_arrangements(tmp_path, stride):
    def clip(item, track, start):
        return struct.pack("<IHHIH", start, 20480, item, 192, 500-track).ljust(stride, b"\0")
    body = b"".join(event(k, v) for k, v in [
        (199, b"26.1.7.5654\0"), (156, 127500), (194, string("東京")), (207, string("Jan")),
        (206, string("Jazz")), (248, b"skip" * 200), (64, 0), (21, 2), (104, 160),
        (201, string("Fruity Wrapper")), (203, string("Drums")), (196, string("%Data%/kick.wav")),
        (213, struct.pack("<IIQ", 10, 55, 10) + b"synth.vst3"),
        (65, 2), (193, string("Break")), (65, 2), (148, 12), (205, string("Pattern cue")),
        (99, 0), (241, string("Main")), (238, struct.pack("<I", 2)), (239, string("Beats")),
        (233, clip(20482, 2, 384) + clip(0, 3, 576)), (148, 0x08000180), (33, 3),
        (34, 4), (205, string("Verse")), (99, 1), (241, string("Alt")), (233, b""),
        (236, bytes(12)), (204, string("Bass bus")), (236, bytes(12)), (201, string("Mixer FX")),
    ])
    f = tmp_path / "test.flp"
    original = project(body)
    f.write_bytes(original)
    d = inspect_flp(f)
    assert d["ok"] and not d["warnings"] and f.read_bytes() == original
    assert (d["title"], d["author"], d["genre"], d["ppq"], d["tempo"]) == ("東京", "Jan", "Jazz", 96, 127.5)
    channel, = d["channels"]
    assert channel == {"index": 0, "name": "Drums", "plugin": "Fruity Wrapper", "mixer_track": 160,
                       "plugin_path": "synth.vst3", "sample_path": "%Data%/kick.wav"}
    assert d["patterns"] == [{"index": 2, "name": "Break", "markers": [{"position_ticks": 12, "name": "Pattern cue"}]}]
    main, alt = d["arrangements"]
    assert main["tracks"] == [{"index": 2, "name": "Beats"}]
    assert main["clips"] == [{"track": 2, "position_ticks": 384, "length_ticks": 192, "kind": "pattern", "pattern": 2},
                             {"track": 3, "position_ticks": 576, "length_ticks": 192, "kind": "channel", "channel": 0}]
    assert main["markers"] == [{"position_ticks": 384, "name": "Verse", "numerator": 3, "denominator": 4}]
    assert alt["name"] == "Alt" and alt["clips"] == []
    assert d["mixer_tracks"] == [{"index": 0, "name": None}, {"index": 1, "name": "Bass bus"}]


def test_legacy_names_tempo_and_extended_storage_classes(tmp_path):
    f = tmp_path / "old.flp"
    body = event(199, b"9.0\0") + event(66, 95) + event(93, 250) + event(64, 1)
    # FL 26 escape carries a storage class and a separate typed payload.
    for kind, encoded in [(0, b"a"), (64, b"ab"), (128, b"abcd"), (192, b"\x03abc")]:
        body += bytes([172, 1, 1, 0, kind]) + encoded
    f.write_bytes(project(body + event(192, b"Snare\0") + event(22, 2)))
    d = inspect_flp(f)
    assert d["tempo"] == 95.25 and d["channels"][0]["name"] == "Snare"
    assert d["channels"][0]["mixer_track"] == 2


@pytest.mark.parametrize("data", [b"", b"encrypted", project(b"")[:-1],
    project(b"\xc7\xff"), project(b"\xff" * 8), project(b"\xac\x01"), project(b"\x40\x00"),
    project(b"\xf0\x09abc"), project(b"", count=7)])
def test_malformed_project_returns_error(tmp_path, data):
    f = tmp_path / "bad.flp"
    f.write_bytes(data)
    assert inspect_flp(f)["ok"] is False


def test_unknown_playlist_record_preserves_other_data(tmp_path):
    f = tmp_path / "future.flp"
    f.write_bytes(project(event(99, 0) + event(233, bytes(63)), count=0))
    d = inspect_flp(f)
    assert d["ok"] and d["warnings"] and d["arrangements"][0]["clips"] == []
    assert inspect_flp(tmp_path / "absent")["ok"] is False


def test_limit_includes_markers_across_all_arrangements(tmp_path, monkeypatch):
    from fl_studio_mcp import flp_parser
    monkeypatch.setattr(flp_parser, "_MAX_RECORDS", 3)
    f = tmp_path / "limits.flp"
    f.write_bytes(project(event(99, 0) + event(148, 24) + event(99, 1) + event(148, 48), count=0))
    assert "inspection limit" in inspect_flp(f)["error"]


def test_song_title_reads_only_the_project_info(tmp_path):
    f = tmp_path / "song.flp"
    f.write_bytes(project(event(199, b"26.2.3.5893\0") + event(156, 120000) + event(194, string("Noční jízda")), count=0))
    assert song_title(f) == inspect_flp(f)["title"] == "Noční jízda"
    # Nothing after the title matters, not even a broken event.
    f.write_bytes(project(event(199, b"26.2.3.5893\0") + event(194, string("Song")) + b"\xff\xff"))
    assert song_title(str(f)) == "Song"
    f.write_bytes(project(event(199, b"11.0.0\0") + event(194, b"Old one\0")))
    assert song_title(f) == "Old one"


def test_song_title_missing_or_unreadable(tmp_path):
    f = tmp_path / "song.flp"
    f.write_bytes(project(event(199, b"26.2.3.5893\0") + event(194, string(""))))
    assert song_title(f) is None
    f.write_bytes(project(event(199, b"26.2.3.5893\0") + event(156, 120000)))
    assert song_title(f) is None
    f.write_bytes(b"RIFF" + bytes(40))
    with pytest.raises(ValueError):
        song_title(f)
    with pytest.raises((ValueError, OSError)):
        song_title(tmp_path / "missing.flp")


def test_song_title_validates_header_bounds_fldt_and_expands_tilde(tmp_path, monkeypatch):
    f = tmp_path / "bad.flp"
    # Truncated 18-byte FLhd...FLdt without dt_len
    f.write_bytes(b"FLhd" + struct.pack("<IHHH", 6, 0, 1, 96) + b"FLdt")
    with pytest.raises(ValueError, match="FLdt"):
        song_title(f)
    # .fst format (fmt=0x30) is not a project
    f.write_bytes(b"FLhd" + struct.pack("<IHHH", 6, 0x30, 1, 96) + b"FLdt" + struct.pack("<I", 0))
    with pytest.raises(ValueError, match="format"):
        song_title(f)
    # ppq == 0 is invalid
    f.write_bytes(b"FLhd" + struct.pack("<IHHH", 6, 0, 1, 0) + b"FLdt" + struct.pack("<I", 0))
    with pytest.raises(ValueError, match="format"):
        song_title(f)
    # Trailing ev 194 past the declared FLdt length must not be read as the title
    f.write_bytes(project(event(199, b"26.2.3.5893\0")) + event(194, string("Trailing")))
    assert song_title(f) is None
    # Truncated FLdt without title raises ValueError
    f.write_bytes(b"FLhd" + struct.pack("<IHHH", 6, 0, 1, 96) + b"FLdt" + struct.pack("<I", 100) + event(199, b"26.2.3\0"))
    with pytest.raises(ValueError, match="FLdt"):
        song_title(f)
    # ~ expands via HOME / USERPROFILE
    titled = tmp_path / "home_song.flp"
    titled.write_bytes(project(event(199, b"26.2.3.5893\0") + event(194, string("Home Track"))))
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("USERPROFILE", str(tmp_path))
    assert song_title("~/home_song.flp") == "Home Track"
