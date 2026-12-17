"""Tests for the multitrack MIDI-to-FLP compiler (`midi_to_flp.py`)."""

from __future__ import annotations

import struct
from pathlib import Path

import pytest

from fl_studio_mcp import flp_builder, flp_parser, flp_writer, midi_io, midi_to_flp, patch_mine

EOT = b"\x00\xff\x2f\x00"


def _vlq(value: int) -> bytes:
    return midi_io._vlq(value)


def _chunk(name: bytes, data: bytes) -> bytes:
    return struct.pack(">4sI", name, len(data)) + data


def _smf(*tracks: bytes, fmt: int = 1, ppq: int = 480) -> bytes:
    header = struct.pack(">HHH", fmt, len(tracks), ppq)
    return _chunk(b"MThd", header) + b"".join(_chunk(b"MTrk", t) for t in tracks)


def _tempo(delta: int, bpm: float) -> bytes:
    us = round(60_000_000 / bpm)
    return _vlq(delta) + b"\xff\x51\x03" + us.to_bytes(3, "big")


def _meter(delta: int, num: int, den: int) -> bytes:
    return _vlq(delta) + bytes((0xFF, 0x58, 4, num, den.bit_length() - 1, 24, 8))


def _tname(delta: int, text: str) -> bytes:
    raw = text.encode("utf-8")
    return _vlq(delta) + b"\xff\x03" + _vlq(len(raw)) + raw


def _prog(delta: int, ch: int, program: int) -> bytes:
    return _vlq(delta) + bytes((0xC0 | ch, program))


def _note(delta: int, ch: int, pitch: int, vel: int, *, on: bool = True) -> bytes:
    return _vlq(delta) + bytes(((0x90 if on else 0x80) | ch, pitch, vel))


def _make_generator_fst(root: Path, folder: str, filename: str, plugin: str, display: str, state: bytes) -> Path:
    enc = flp_writer._encode_event
    s_enc = flp_writer._encode_string
    body = (
        enc(199, b"24.2.0.4500\x00")
        + enc(28, 3)
        + enc(201, s_enc(plugin, True))
        + enc(212, bytes(52))
        + enc(203, s_enc(display, True))
        + enc(155, 0)
        + enc(128, 0x2C9E3B)
        + enc(213, state)
    )
    container = b"FLhd" + struct.pack("<IHHH", 6, 48, 0, 96) + b"FLdt" + struct.pack("<I", len(body)) + body
    target_dir = root.joinpath(*folder.split("/"))
    target_dir.mkdir(parents=True, exist_ok=True)
    path = target_dir / filename
    path.write_bytes(container)
    return path


def test_compile_format_1_multitrack_odd_meter_and_markers(tmp_path):
    """Compile a 6-track Format 1 MIDI in 7/8 with mid-song tempo/meter shifts into a valid .flp."""
    ppq = 480
    # 7/8 = 1680 ticks/bar. Change to 4/4 at bar 2 (tick 3360) and 140 BPM at bar 2.
    conductor = (
        _tname(0, "Conductor")
        + _tempo(0, 128.0)
        + _meter(0, 7, 8)
        + _meter(3360, 4, 4)
        + _tempo(0, 140.0)
        + EOT
    )
    drums = (
        _tname(0, "Drums")
        + _note(0, 9, 36, 120, on=True) + _note(240, 9, 36, 0, on=False)
        + _note(240, 9, 38, 110, on=True) + _note(240, 9, 38, 0, on=False)
        + EOT
    )
    bass = (
        _tname(0, "Main Bass")
        + _prog(0, 1, 33)  # Electric Bass
        + _note(0, 1, 36, 100, on=True) + _note(1680, 1, 36, 0, on=False)
        + EOT
    )
    piano = (
        _tname(0, "Keys")
        + _prog(0, 2, 0)  # Acoustic Grand Piano
        + _note(0, 2, 60, 96, on=True) + _note(0, 2, 64, 96, on=True)
        + _note(1680, 2, 60, 0, on=False) + _note(0, 2, 64, 0, on=False)
        + EOT
    )
    pad = (
        _tname(0, "")  # unnamed -> should get GM name "Pad 2 (warm)" and role "pad"
        + _prog(0, 3, 89)
        + _note(3360, 3, 55, 80, on=True) + _note(1920, 3, 55, 0, on=False)
        + EOT
    )
    lead = (
        _tname(0, "Lead Synth")
        + _prog(0, 4, 81)  # Sawtooth Lead
        + _note(3360, 4, 72, 115, on=True) + _note(960, 4, 72, 0, on=False)
        + EOT
    )
    guitar = (
        _tname(0, "")  # unnamed -> GM "Acoustic Guitar (steel)", role "guitar"
        + _prog(0, 5, 25)
        + _note(0, 5, 52, 90, on=True) + _note(480, 5, 52, 0, on=False)
        + EOT
    )

    midi_path = tmp_path / "song_7_8.mid"
    midi_path.write_bytes(_smf(conductor, drums, bass, piano, pad, lead, guitar, fmt=1, ppq=ppq))
    out_flp = tmp_path / "compiled.flp"

    res = midi_to_flp.compile_midi_to_flp(midi_path, out_flp, overwrite=True, dry_run=False)
    assert res["ok"] is True
    assert out_flp.is_file()
    assert res["tempo"] == pytest.approx(128.0, rel=1e-3)
    assert res["time_signature"] == [7, 8]
    assert len(res["channels"]) == 6
    assert len(res["patterns"]) == 6
    assert len(res["placements"]) == 6
    assert len(res["markers"]) == 2

    roles = [c["role"] for c in res["channels"]]
    assert roles == ["drums", "bass", "keys", "pad", "lead", "guitar"]
    plugins = [c["plugin"] for c in res["channels"]]
    assert plugins == ["FPC", "3x Osc", "FLEX", "FLEX", "3x Osc", "FLEX"]
    assert [c["mixer_track"] for c in res["channels"]] == [1, 2, 3, 4, 5, 6]
    assert res["channels"][3]["name"] == "Pad 2 (warm)"
    assert res["channels"][5]["name"] == "Acoustic Guitar (steel)"

    # Verify round-trip parsed FLP binary + project header time sig (ev 17/18)!
    inspected = flp_parser.inspect_flp(out_flp)
    assert inspected["ok"] is True and not inspected["warnings"]
    assert inspected["tempo"] == pytest.approx(128.0, rel=1e-3)
    assert len(inspected["channels"]) == 6
    assert len(inspected["patterns"]) == 6
    arr0 = inspected["arrangements"][0]
    assert len(arr0["clips"]) == 6
    assert [c["track"] for c in arr0["clips"]] == [1, 2, 3, 4, 5, 6]
    assert [c["pattern"] for c in arr0["clips"]] == [1, 2, 3, 4, 5, 6]
    assert len(arr0["markers"]) == 2
    assert arr0["markers"][0]["numerator"] == 7 and arr0["markers"][0]["denominator"] == 8
    # Tick 3360 @ 480 PPQ -> tick 672 @ 96 PPQ!
    assert arr0["markers"][1]["position_ticks"] == 672
    assert arr0["markers"][1]["numerator"] == 4 and arr0["markers"][1]["denominator"] == 4
    assert "140 BPM" in arr0["markers"][1]["name"]

    # Check header ev 17 / ev 18 explicitly written for 7/8.
    raw = out_flp.read_bytes()
    dlen = struct.unpack_from("<I", raw, 18)[0]
    evs = dict((k, int.from_bytes(p, "little")) for k, p, _ in flp_parser._iter_raw_events(raw[22 : 22 + dlen]) if k in (17, 18))
    assert evs == {17: 7, 18: 8}

    # Check note tick scaling: Pad starts at MIDI tick 3360 -> FL tick 672, length 1920 -> 384 ticks.
    pad_pat = inspected["patterns"][3]
    assert pad_pat["note_count"] == 1
    assert pad_pat["notes"][0]["channel"] == 3
    assert pad_pat["notes"][0]["position_ticks"] == 672
    assert pad_pat["notes"][0]["length_ticks"] == 384


def test_compile_format_0_split_by_channel_toggle(tmp_path):
    """Format 0 multi-channel MIDI splits into separate channels when split_by_channel=True."""
    ppq = 96
    track = (
        _tname(0, "Combo")
        + _tempo(0, 115.0)
        + _meter(0, 3, 4)
        + _prog(0, 0, 0)    # Piano
        + _prog(0, 1, 38)   # Synth Bass 1
        + _note(0, 0, 60, 100, on=True)
        + _note(0, 1, 36, 110, on=True)
        + _note(0, 9, 36, 127, on=True)
        + _note(288, 0, 60, 0, on=False)
        + _note(0, 1, 36, 0, on=False)
        + _note(0, 9, 36, 0, on=False)
        + EOT
    )
    midi_path = tmp_path / "combo.mid"
    midi_path.write_bytes(_smf(track, fmt=0, ppq=ppq))

    split_flp = tmp_path / "split.flp"
    res_split = midi_to_flp.compile_midi_to_flp(
        midi_path, split_flp, split_by_channel=True, assign_mixer_tracks=True, dry_run=False,
    )
    assert len(res_split["channels"]) == 3
    assert [c["role"] for c in res_split["channels"]] == ["piano", "bass", "drums"]
    assert res_split["time_signature"] == [3, 4]

    unsplit_flp = tmp_path / "unsplit.flp"
    res_unsplit = midi_to_flp.compile_midi_to_flp(
        midi_path, unsplit_flp, split_by_channel=False, assign_mixer_tracks=False, dry_run=False,
    )
    assert len(res_unsplit["channels"]) == 1
    assert res_unsplit["channels"][0]["mixer_track"] == 0
    assert res_unsplit["patterns"][0]["note_count"] == 3


def test_compile_midi_enrich_source_and_refuse_inplace(tmp_path):
    """Enriching an existing .flp appends new channels/patterns and never overwrites source_path."""
    base = tmp_path / "base.flp"
    flp_builder.build_flp(
        base,
        tempo=120.0,
        channels=[{"name": "Existing Kick", "kind": "sampler", "mixer_track": 1}],
        patterns=[{"index": 1, "name": "Old Pat", "notes": [{"channel": 0, "midi": 60, "start_bar": 0.0, "length_bars": 0.25}]}],
        placements=[{"pattern": 1, "track": 1, "start_bar": 1.0, "length_bars": 1.0}],
        dry_run=False,
    )
    orig_bytes = base.read_bytes()

    midi_path = tmp_path / "strings.mid"
    midi_path.write_bytes(_smf(
        _tname(0, "Strings") + _prog(0, 0, 48) + _note(0, 0, 60, 100) + _note(480, 0, 60, 0, on=False) + EOT,
        fmt=0, ppq=480,
    ))

    with pytest.raises(ValueError, match="Refusing to overwrite source_path"):
        midi_to_flp.compile_midi_to_flp(midi_path, base, source_path=base, overwrite=True, dry_run=False)

    out = tmp_path / "enriched.flp"
    res = midi_to_flp.compile_midi_to_flp(midi_path, out, source_path=base, dry_run=False)
    assert res["ok"] is True
    assert base.read_bytes() == orig_bytes
    assert res["channels"][0]["index"] == 1
    assert res["channels"][0]["role"] == "strings"
    assert res["channels"][0]["mixer_track"] == 2
    assert res["patterns"][0]["index"] == 2
    assert res["placements"][0]["track"] == 2

    inspected = flp_parser.inspect_flp(out)
    assert len(inspected["channels"]) == 2
    assert len(inspected["patterns"]) == 2


def test_compile_midi_patch_mine_match_and_fallback(tmp_path, monkeypatch):
    """patch_mine_match=True falls back gracefully without index and auto-grafts when indexed."""
    midi_path = tmp_path / "duo.mid"
    bass_tr = _tname(0, "Sub Bass") + _prog(0, 0, 38) + _note(0, 0, 36, 110) + _note(480, 0, 36, 0, on=False) + EOT
    drum_tr = _tname(0, "Drums") + _note(0, 9, 36, 120) + _note(240, 9, 36, 0, on=False) + EOT
    midi_path.write_bytes(_smf(bass_tr, drum_tr, fmt=1, ppq=480))

    # 1. Missing Patch Mine DB -> clean fallback to stock generators.
    missing_db = tmp_path / "no_index.sqlite3"
    monkeypatch.setenv("FLMCP_PATCH_MINE_DB", str(missing_db))
    out_fb = tmp_path / "fallback.flp"
    res_fb = midi_to_flp.compile_midi_to_flp(midi_path, out_fb, patch_mine_match=True, dry_run=False)
    assert res_fb["ok"] is True
    assert all(m["matched"] is False for m in res_fb["patch_mine_matches"])
    assert [c["plugin"] for c in res_fb["channels"]] == ["3x Osc", "FPC"]
    assert any("Patch Mine index not found" in w for w in res_fb["warnings"])

    # 2. Populated Patch Mine DB with a Sytrus bass .fst -> bass channel is grafted, drums falls back to FPC!
    presets_root = tmp_path / "presets"
    bass_state = b"\xAB\xCD" * 64
    _make_generator_fst(presets_root, "Generators/Sytrus", "Sub Bass.fst", "Sytrus", "Deep Sub Bass", bass_state)
    db_path = tmp_path / "pm.sqlite3"
    idx_res = patch_mine.index_patches([presets_root], db_path=db_path)
    assert idx_res["patches"]["channel"] == 1
    monkeypatch.setenv("FLMCP_PATCH_MINE_DB", str(db_path))

    out_graft = tmp_path / "grafted.flp"
    res_g = midi_to_flp.compile_midi_to_flp(midi_path, out_graft, patch_mine_match=True, dry_run=False)
    assert res_g["ok"] is True
    assert res_g["patch_mine_matches"][0]["matched"] is True
    assert res_g["patch_mine_matches"][0]["plugin"] == "Sytrus"
    assert res_g["patch_mine_matches"][1]["matched"] is False
    assert res_g["channels"][0]["plugin"] == "Sytrus"
    assert res_g["channels"][1]["plugin"] == "FPC"

    # Confirm the grafted binary ev 213 state actually landed in the compiled .flp!
    raw = out_graft.read_bytes()
    dlen = struct.unpack_from("<I", raw, 18)[0]
    ev213_blobs = [bytes(p) for k, p, _ in flp_parser._iter_raw_events(raw[22 : 22 + dlen]) if k == 213]
    assert bass_state in ev213_blobs


def test_compile_midi_dry_run_and_empty_midi_validation(tmp_path):
    midi_path = tmp_path / "one.mid"
    midi_path.write_bytes(_smf(_note(0, 0, 60, 100) + _note(480, 0, 60, 0, on=False) + EOT, fmt=0, ppq=480))
    out = tmp_path / "dry.flp"
    res = midi_to_flp.compile_midi_to_flp(midi_path, out, dry_run=True)
    assert res["ok"] is True and res["dry_run"] is True
    assert not out.exists()

    empty_midi = tmp_path / "empty.mid"
    empty_midi.write_bytes(_smf(EOT, fmt=0, ppq=480))
    with pytest.raises(ValueError, match="no notes"):
        midi_to_flp.compile_midi_to_flp(empty_midi, tmp_path / "x.flp")


def _extract_ev213(path: Path) -> list[bytes]:
    raw = path.read_bytes()
    dlen = struct.unpack_from("<I", raw, 18)[0]
    return [bytes(p) for k, p, _ in flp_parser._iter_raw_events(raw[22 : 22 + dlen]) if k == 213]


def test_compile_midi_auto_grafts_factory_presets_by_default(tmp_path, monkeypatch):
    """Default compile_midi_to_flp grafts installed factory .fst states so MIDI compiles audibly."""
    from fl_studio_mcp import factory_patches

    presets = tmp_path / "factory_presets"
    osc_state = b"\x11\x22" * 32
    fpc_state = b"\x33\x44" * 32
    flex_state = b"\x55\x66" * 32
    osc_fst = _make_generator_fst(presets, "Generators/3x Osc", "Default.fst", "3x Osc", "3x Osc", osc_state)
    fpc_fst = _make_generator_fst(presets, "Generators/FPC", "Default.fst", "FPC", "FPC", fpc_state)
    flex_fst = _make_generator_fst(presets, "Generators/FLEX", "Default.fst", "FLEX", "FLEX", flex_state)
    monkeypatch.setenv("FLMCP_FL_PRESET_DIR", str(presets))
    factory_patches.clear_cache()

    midi_path = tmp_path / "trio.mid"
    bass_tr = _tname(0, "Sub Bass") + _prog(0, 0, 38) + _note(0, 0, 36, 110) + _note(480, 0, 36, 0, on=False) + EOT
    drum_tr = _tname(0, "Drums") + _note(0, 9, 36, 120) + _note(240, 9, 36, 0, on=False) + EOT
    piano_tr = _tname(0, "Piano") + _prog(0, 1, 0) + _note(0, 1, 60, 100) + _note(480, 1, 60, 0, on=False) + EOT
    midi_path.write_bytes(_smf(bass_tr, drum_tr, piano_tr, fmt=1, ppq=480))

    out_flp = tmp_path / "audible.flp"
    res = midi_to_flp.compile_midi_to_flp(midi_path, out_flp, dry_run=False)
    assert res["ok"] is True
    assert res["warnings"] == []
    assert [c["plugin"] for c in res["channels"]] == ["3x Osc", "FPC", "FLEX"]
    assert [c["factory_grafted"] for c in res["channels"]] == [True, True, True]
    assert [c["patch_mine_matched"] for c in res["channels"]] == [False, False, False]
    assert [Path(c["factory_preset_path"]).resolve() for c in res["channels"]] == [
        osc_fst.resolve(), fpc_fst.resolve(), flex_fst.resolve()
    ]
    blobs = _extract_ev213(out_flp)
    assert osc_state in blobs and fpc_state in blobs and flex_state in blobs


def test_compile_midi_warns_truthfully_when_factory_graft_unavailable_or_disabled(tmp_path, monkeypatch):
    """Missing factory presets or auto_graft_factory=False record factory_grafted=False and warn truthfully."""
    from fl_studio_mcp import factory_patches

    midi_path = tmp_path / "duo.mid"
    bass_tr = _tname(0, "Sub Bass") + _prog(0, 0, 38) + _note(0, 0, 36, 110) + _note(480, 0, 36, 0, on=False) + EOT
    drum_tr = _tname(0, "Drums") + _note(0, 9, 36, 120) + _note(240, 9, 36, 0, on=False) + EOT
    midi_path.write_bytes(_smf(bass_tr, drum_tr, fmt=1, ppq=480))

    # 1. Headless / missing FL install.
    monkeypatch.setenv("FLMCP_FL_PRESET_DIR", "")
    factory_patches.clear_cache()
    out_missing = tmp_path / "missing_fl.flp"
    res_miss = midi_to_flp.compile_midi_to_flp(midi_path, out_missing, dry_run=False)
    assert res_miss["ok"] is True
    assert all(c["factory_grafted"] is False and c["factory_preset_path"] is None for c in res_miss["channels"])
    assert _extract_ev213(out_missing) == []
    silent_warnings = [w for w in res_miss["warnings"] if "ev 213" in w and "silent" in w.lower()]
    assert len(silent_warnings) == 2

    # 2. Factory presets available, but auto_graft_factory=False explicitly opts out.
    presets = tmp_path / "factory_presets"
    _make_generator_fst(presets, "Generators/3x Osc", "Default.fst", "3x Osc", "3x Osc", b"\xAA" * 32)
    _make_generator_fst(presets, "Generators/FPC", "Default.fst", "FPC", "FPC", b"\xBB" * 32)
    monkeypatch.setenv("FLMCP_FL_PRESET_DIR", str(presets))
    factory_patches.clear_cache()

    out_off = tmp_path / "auto_off.flp"
    res_off = midi_to_flp.compile_midi_to_flp(midi_path, out_off, auto_graft_factory=False, dry_run=False)
    assert res_off["ok"] is True
    assert all(c["factory_grafted"] is False and c["factory_preset_path"] is None for c in res_off["channels"])
    assert _extract_ev213(out_off) == []
    assert len([w for w in res_off["warnings"] if "ev 213" in w and "silent" in w.lower()]) == 2


def test_compile_midi_patch_mine_priority_with_factory_fallback(tmp_path, monkeypatch):
    """Patch Mine matches take priority; unmatched tracks transparently fall back to factory .fst grafts."""
    from fl_studio_mcp import factory_patches

    midi_path = tmp_path / "hybrid.mid"
    bass_tr = _tname(0, "Sub Bass") + _prog(0, 0, 38) + _note(0, 0, 36, 110) + _note(480, 0, 36, 0, on=False) + EOT
    drum_tr = _tname(0, "Drums") + _note(0, 9, 36, 120) + _note(240, 9, 36, 0, on=False) + EOT
    midi_path.write_bytes(_smf(bass_tr, drum_tr, fmt=1, ppq=480))

    pm_root = tmp_path / "pm_presets"
    pm_bass_state = b"\xAB\xCD" * 48
    _make_generator_fst(pm_root, "Generators/Sytrus", "Sub Bass.fst", "Sytrus", "Sub Bass", pm_bass_state)
    db_path = tmp_path / "pm.sqlite3"
    patch_mine.index_patches([pm_root], db_path=db_path)
    monkeypatch.setenv("FLMCP_PATCH_MINE_DB", str(db_path))

    factory_root = tmp_path / "factory_presets"
    fpc_state = b"\x77\x88" * 48
    _make_generator_fst(factory_root, "Generators/3x Osc", "Default.fst", "3x Osc", "3x Osc", b"\x11" * 48)
    fpc_fst = _make_generator_fst(factory_root, "Generators/FPC", "Default.fst", "FPC", "FPC", fpc_state)
    monkeypatch.setenv("FLMCP_FL_PRESET_DIR", str(factory_root))
    factory_patches.clear_cache()

    out = tmp_path / "hybrid.flp"
    res = midi_to_flp.compile_midi_to_flp(
        midi_path, out, patch_mine_match=True, auto_graft_factory=True, dry_run=False,
    )
    assert res["ok"] is True
    assert res["warnings"] == []
    ch_bass, ch_drums = res["channels"]
    assert ch_bass["plugin"] == "Sytrus"
    assert ch_bass["patch_mine_matched"] is True
    assert ch_bass["factory_grafted"] is False
    assert ch_bass["factory_preset_path"] is None
    assert ch_drums["plugin"] == "FPC"
    assert ch_drums["patch_mine_matched"] is False
    assert ch_drums["factory_grafted"] is True
    assert Path(ch_drums["factory_preset_path"]).resolve() == fpc_fst.resolve()

    blobs = _extract_ev213(out)
    assert pm_bass_state in blobs and fpc_state in blobs


def test_compile_midi_fresh_respects_default_target_version_and_forwards_graft_warnings(tmp_path, monkeypatch):
    """Fresh compile_midi_to_flp targets FL 24.2.99 (picking Data/System/FLEX.fst) and forwards graft warnings."""
    from fl_studio_mcp import factory_patches

    def _mk_ver_fst(dest: Path, plugin: str, state: bytes, ver: str, sample_path: str | None = None) -> Path:
        enc = flp_writer._encode_event
        s_enc = flp_writer._encode_string
        body = (
            enc(199, ver.encode("ascii") + b"\x00")
            + enc(28, 3)
            + enc(201, s_enc(plugin, True))
            + enc(212, bytes(52))
            + enc(203, s_enc(dest.stem, True))
            + enc(155, 0)
            + enc(128, 0x2C9E3B)
            + enc(213, state)
        )
        if sample_path:
            body += enc(196, s_enc(sample_path, True))
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_bytes(b"FLhd" + struct.pack("<IHHH", 6, 48, 0, 96) + b"FLdt" + struct.pack("<I", len(body)) + body)
        return dest

    fl_root = tmp_path / "FL Studio 2026"
    newer_flex = b"\x25" * 40
    compat_flex = b"\x21" * 40
    _mk_ver_fst(
        fl_root / "Data" / "Patches" / "Plugin database" / "Generators" / "Synth classic" / "FLEX.fst",
        "FLEX",
        newer_flex,
        "25.2.99.5000",
    )
    sys_flex = _mk_ver_fst(
        fl_root / "Data" / "System" / "FLEX.fst",
        "FLEX",
        compat_flex,
        "21.0.0.1",
        sample_path=str(tmp_path / "missing_flex_sample.wav"),
    )
    monkeypatch.setenv("FLMCP_FL_PRESET_DIR", str(fl_root))
    factory_patches.clear_cache()

    midi_path = tmp_path / "piano.mid"
    piano_tr = _tname(0, "Piano") + _prog(0, 0, 0) + _note(0, 0, 60, 100) + _note(480, 0, 60, 0, on=False) + EOT
    midi_path.write_bytes(_smf(piano_tr, fmt=1, ppq=480))

    out = tmp_path / "piano_compat.flp"
    res = midi_to_flp.compile_midi_to_flp(midi_path, out, dry_run=False)
    assert res["ok"] is True
    assert res["channels"][0]["factory_grafted"] is True
    assert Path(res["channels"][0]["factory_preset_path"]).resolve() == sys_flex.resolve()
    blobs = _extract_ev213(out)
    assert compat_flex in blobs and newer_flex not in blobs
    assert any("missing_flex_sample.wav" in w for w in res["warnings"])
