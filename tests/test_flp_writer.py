"""Tests for offline copy-on-write `.flp` arrangement patching, auditing, and diffing."""

from __future__ import annotations

import struct
from pathlib import Path

import pytest

from fl_studio_mcp import flp_parser, flp_writer, paths


def _event(key: int, value: bytes | int) -> bytes:
    if key < 192:
        return bytes([key]) + int(value).to_bytes(1 << (key // 64), "little")
    raw = bytes(value)
    n = len(raw)
    prefix = bytearray([key])
    while n >= 128:
        prefix.append((n & 127) | 128)
        n >>= 7
    return bytes(prefix) + bytes([n]) + raw


def _u16(text: str) -> bytes:
    return (text + "\0").encode("utf-16le")


def _build_flp(body: bytes, channels: int = 1, ppq: int = 96) -> bytes:
    return b"FLhd" + struct.pack("<IHHH", 6, 0, channels, ppq) + b"FLdt" + struct.pack("<I", len(body)) + body


def _sample_project(tmp_path: Path, stride: int = 88) -> tuple[Path, bytes]:
    unknown_ext = bytes([172, 9, 2, 0, 192, 4]) + b"KEEP"
    clip_row = bytearray(stride)
    struct.pack_into("<IHHIH", clip_row, 0, 0, 20480, 20481, 384, 500 - 1)
    clip_row[16:32] = bytes.fromhex("7800400040648080ffffffffffffffff")
    if stride >= 72:
        struct.pack_into("<d", clip_row, 64, 1.0)
    sample = tmp_path / "kick.wav"
    sample.write_bytes(b"RIFF")
    body = b"".join([
        _event(199, b"26.2.0.5858\0"),
        _event(156, 140000),
        _event(194, _u16("Test Song")),
        unknown_ext,
        _event(64, 0),
        _event(203, _u16("Kick")),
        _event(196, _u16(str(sample))),
        _event(104, 1),
        _event(64, 1),
        _event(203, _u16("Missing Vox")),
        _event(196, _u16("C:/nonexistent/missing_vox_12345.wav")),
        _event(104, 0),
        _event(65, 1),
        _event(193, _u16("Drums")),
        _event(65, 2),
        _event(193, _u16("Unused Lead")),
        _event(99, 0),
        _event(241, _u16("Main")),
        _event(233, bytes(clip_row)),
        _event(238, struct.pack("<I", 1)),
        _event(239, _u16("Track 1")),
        _event(238, struct.pack("<I", 2)),
        _event(236, bytes(12)),
    ])
    src = tmp_path / "source.flp"
    raw = _build_flp(body, channels=2, ppq=96)
    src.write_bytes(raw)
    return src, unknown_ext


def test_arrange_flp_copy_on_write_preserves_unknown_events(tmp_path):
    src, unknown_ext = _sample_project(tmp_path, stride=88)
    original = src.read_bytes()
    out = tmp_path / "arranged.flp"

    # Never overwrite source in place.
    with pytest.raises(ValueError, match="must differ"):
        flp_writer.arrange_flp(src, src, placements=[{"pattern": 1, "track": 1, "start_bar": 2, "length_bars": 1}], dry_run=False)

    preview = flp_writer.arrange_flp(
        src, out,
        placements=[{"pattern": 2, "track": 2, "start_bar": 5, "length_bars": 2, "repeat": 3}],
        markers=[{"name": "Drop", "bar": 5}, {"name": "Break", "bar": 11, "numerator": 3, "denominator": 4}],
        track_names={"1": "Drums Lane", "2": "Lead Lane"},
        dry_run=True,
    )
    assert preview["ok"] and preview["dry_run"] and not out.exists()
    assert preview["clips_before"] == 1 and preview["clips_added"] == 3 and preview["clips_after"] == 4
    assert preview["cloned_existing_clip_template"] is True and preview["clip_stride_bytes"] == 88

    written = flp_writer.arrange_flp(
        src, out,
        placements=[{"pattern": 2, "track": 2, "start_bar": 5, "length_bars": 2, "repeat": 3}],
        markers=[{"name": "Drop", "bar": 5}, {"name": "Break", "bar": 11, "numerator": 3, "denominator": 4}],
        track_names={"1": "Drums Lane", "2": "Lead Lane"},
        dry_run=False,
    )
    assert written["ok"] and out.is_file()
    assert src.read_bytes() == original
    assert unknown_ext in out.read_bytes()

    parsed = flp_parser.inspect_flp(out)
    assert parsed["ok"] and not parsed["warnings"]
    arr = parsed["arrangements"][0]
    assert len(arr["clips"]) == 4
    assert arr["clips"][1] == {"track": 2, "position_ticks": 4 * 384, "length_ticks": 2 * 384, "kind": "pattern", "pattern": 2}
    assert arr["markers"] == [
        {"position_ticks": 4 * 384, "name": "Drop"},
        {"position_ticks": 10 * 384, "name": "Break", "numerator": 3, "denominator": 4},
    ]
    assert arr["tracks"] == [{"index": 1, "name": "Drums Lane"}, {"index": 2, "name": "Lead Lane"}]

    # Refuse overwriting an existing output file without overwrite=True.
    with pytest.raises(FileExistsError):
        flp_writer.arrange_flp(src, out, placements=[{"pattern": 1, "track": 1, "start_bar": 1, "length_bars": 1}], dry_run=False)


def test_arrange_flp_replace_clips(tmp_path):
    src, _ = _sample_project(tmp_path, stride=80)
    out = tmp_path / "replaced.flp"
    res = flp_writer.arrange_flp(
        src, out,
        placements=[{"pattern": 2, "track": 1, "start_bar": 1, "length_bars": 4}],
        replace_clips=True,
        dry_run=False,
    )
    assert res["ok"] and res["clips_before"] == 1 and res["clips_after"] == 1
    assert flp_parser.inspect_flp(out)["arrangements"][0]["clips"][0]["pattern"] == 2


def test_audit_and_diff_flp(tmp_path):
    src, _ = _sample_project(tmp_path, stride=88)
    aud = flp_writer.audit_flp(src)
    assert aud["ok"]
    assert aud["counts"]["found_samples"] == 1
    assert aud["counts"]["missing_samples"] == 1
    assert aud["counts"]["unrouted_channels"] == 1
    assert aud["unused_patterns"] == [{"index": 2, "name": "Unused Lead"}]

    out = tmp_path / "v2.flp"
    flp_writer.arrange_flp(src, out, placements=[{"pattern": 2, "track": 2, "start_bar": 2, "length_bars": 2}], dry_run=False)
    diff = flp_writer.diff_flp(src, out)
    assert diff["ok"] and diff["identical"] is False
    assert diff["arrangements"][0]["clips_added_count"] == 1
    assert flp_writer.diff_flp(src, src)["identical"] is True


def test_roundtrip_real_bundled_fl_project_when_installed(tmp_path):
    install = paths.fl_install_dir()
    demo = install / "Data" / "Demo projects" / "NewStuff.flp" if install else None
    if not demo or not demo.is_file():
        pytest.skip("Bundled FL Studio NewStuff.flp is unavailable")
    out = tmp_path / "newstuff_copy.flp"
    res = flp_writer.arrange_flp(
        demo, out,
        placements=[{"pattern": 1, "track": 1, "start_bar": 1, "length_bars": 4}],
        markers=[{"name": "Cue", "bar": 1}],
        dry_run=False,
    )
    assert res["ok"] and not res["warnings"] and res["clips_after"] == res["clips_before"] + 1
    aud = flp_writer.audit_flp(demo)
    assert aud["ok"] and aud["counts"]["found_samples"] > 0


def test_arrange_second_arrangement_and_legacy_marker_and_duplicate_diff(tmp_path, monkeypatch):
    # Two arrangements: patching index 1 leaves index 0 unchanged.
    body = b"".join([
        _event(199, b"26.2.0.5858\0"),
        _event(64, 0),
        _event(196, _u16("%FLStudioData%\\Patches\\test.wav")),
        _event(99, 0), _event(241, _u16("Main")), _event(233, b""),
        _event(99, 1), _event(241, _u16("Alt")), _event(233, b""),
    ])
    src = tmp_path / "multi.flp"
    src.write_bytes(_build_flp(body, channels=1, ppq=96))
    fake_install = tmp_path / "fl"
    (fake_install / "Data" / "Patches" / "Packs" / "Drums").mkdir(parents=True)
    (fake_install / "Data" / "Patches" / "test.wav").write_bytes(b"RIFF")
    (fake_install / "Data" / "Patches" / "Packs" / "Drums" / "nested_kick.wav").write_bytes(b"RIFF")
    monkeypatch.setattr(paths, "fl_install_dir", lambda: fake_install)
    nested = flp_writer._resolve_asset_path(
        r"%FLStudioFactoryData%\Data\Patches\Packs\Drums\nested_kick.wav",
        tmp_path,
        [],
    )
    assert nested == (fake_install / "Data" / "Patches" / "Packs" / "Drums" / "nested_kick.wav").resolve()
    monkeypatch.setattr(paths, "fl_install_dir", lambda: fake_install)
    assert flp_writer.audit_flp(src)["counts"]["found_samples"] == 1

    out = tmp_path / "multi_alt.flp"
    dup_clip = {"pattern": 1, "track": 1, "start_bar": 1, "length_bars": 2}
    res = flp_writer.arrange_flp(src, out, placements=[dup_clip, dup_clip], arrangement_index=1, dry_run=False)
    assert res["ok"] and res["clips_after"] == 2
    parsed = flp_parser.inspect_flp(out)
    assert len(parsed["arrangements"][0]["clips"]) == 0
    assert len(parsed["arrangements"][1]["clips"]) == 2
    diff = flp_writer.diff_flp(src, out)
    assert diff["arrangements"][0]["index"] == 1 and diff["arrangements"][0]["clips_added_count"] == 2

    # Legacy file without event 99 or event 233 after a pattern event 65: marker lands on arrangement, not pattern.
    legacy = tmp_path / "legacy.flp"
    legacy.write_bytes(_build_flp(_event(199, b"12.0.0\0") + _event(65, 1) + _event(193, _u16("Pat 1")), channels=0, ppq=96))
    legacy_out = tmp_path / "legacy_m.flp"
    r_leg = flp_writer.arrange_flp(legacy, legacy_out, markers=[{"name": "Hook", "bar": 2}], dry_run=False)
    assert r_leg["ok"] and r_leg["markers_after"] == 1
    p_leg = flp_parser.inspect_flp(legacy_out)
    assert "markers" not in p_leg["patterns"][0]
    assert p_leg["arrangements"][0]["markers"] == [{"position_ticks": 384, "name": "Hook"}]
