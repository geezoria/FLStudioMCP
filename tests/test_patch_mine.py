"""Patch Mine: harvesting, grafting and indexing of `.fst` / `.flp` plugin states."""

from __future__ import annotations

import struct
from pathlib import Path

import pytest

from fl_studio_mcp import flp_builder, flp_parser, flp_writer, patch_mine as pm, paths

enc = flp_writer._encode_event

_FL_INSTALL = paths.fl_install_dir()
FL_DATA = (_FL_INSTALL / "Data") if _FL_INSTALL is not None else Path("__missing__")


# ---------------------------------------------------------------------------
# Synthetic file builders
# ---------------------------------------------------------------------------

def _container(events: bytes, *, fmt: int = 0, channel_count: int = 0, ppq: int = 96) -> bytes:
    return b"FLhd" + struct.pack("<IHHH", 6, fmt, channel_count, ppq) + b"FLdt" + struct.pack("<I", len(events)) + events


def _s(text: str, unicode: bool = True) -> bytes:
    return flp_writer._encode_string(text, unicode)


def _version(text: str) -> bytes:
    return enc(199, (text + "\0").encode("ascii"))


def _pid(base: int, track: int, slot: int, offset: int) -> int:
    return ((base + (track << 6) + slot) << 16) | offset


def _ev225(*records: tuple[int, int]) -> bytes:
    return b"".join(struct.pack("<III", 0, pid, value) for pid, value in records)


STATE_A = bytes(range(64)) * 3
STATE_B = b"\x07" * 40 + b"\x01\x02"
EV212 = bytes(52)


def _slot_events(plugin: str, state: bytes, slot: int, *, unicode: bool = True, display: str | None = None) -> bytes:
    out = enc(201, _s(plugin, unicode)) + enc(212, EV212)
    if display:
        out += enc(203, _s(display, unicode))
    return out + enc(155, 0) + enc(128, 0x565148) + enc(41, 0) + enc(213, state) + enc(98, slot)


def _modern_mixer_fst(tmp_path: Path, name: str = "Vocal Chain.fst") -> Path:
    body = _version("21.1.0.3682") + enc(42, 0) + enc(236, bytes(12))
    body += _slot_events("Fruity Parametric EQ 2", STATE_A, 0)
    body += enc(98, 1)
    body += _slot_events("Fruity Reeverb 2", STATE_B, 2, display="Big Room")
    for slot in range(3, 10):
        body += enc(98, slot)
    body += enc(225, _ev225(
        (_pid(0x2000, 0, 0, 0x1F00), 1),
        (_pid(0x2000, 0, 2, 0x1F01), 9000),
        (_pid(0x2000, 0, 0, 0x1FC0), 10000),
    ))
    path = tmp_path / name
    path.write_bytes(_container(body, fmt=64))
    return path


def _legacy_mixer_fst(tmp_path: Path) -> Path:
    body = _version("3.6.5")
    body += enc(201, _s("Fruity Chorus", False)) + enc(212, EV212) + enc(213, STATE_B)
    body += enc(201, _s("Fruity Delay", False)) + enc(212, EV212) + enc(213, STATE_A)
    body += enc(149, 0x123456) + enc(204, _s("Chorus Délai", False))
    body += enc(225, _ev225((_pid(0x3000, 0, 1, 0x1F01), 7000), (_pid(0x3000, 0, 0, 0x1F60), 12800)))
    path = tmp_path / "Old.fst"
    path.write_bytes(_container(body, fmt=64))
    return path


def _generator_fst(tmp_path: Path, *, version: str = "12.3.0.72", folder: str = "Generators/Sytrus",
                   name: str = "Deep Bass.fst", unicode: bool = True) -> Path:
    body = _version(version) + enc(28, 3) + enc(201, _s("Sytrus", unicode)) + enc(212, EV212)
    body += enc(203, _s("Deep Bäss", unicode)) + enc(155, 0) + enc(128, 0x2C9E3B) + enc(213, STATE_A)
    directory = tmp_path.joinpath(*folder.split("/"))
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / name
    path.write_bytes(_container(body, fmt=48))
    return path


def _project_with_graft(tmp_path: Path, graft: dict, *, version: str = "26.1.0.1234") -> Path:
    """A minimal project: one grafted channel, Master plus one insert with FX, then ev 225."""
    channel = pm.build_grafted_channel_events(0, graft, name="Grafted Lead", mixer_track=1)
    mixer = enc(103, 2)
    mixer += enc(42, 0) + enc(204, _s("Master")) + enc(236, bytes(12))
    mixer += b"".join(enc(98, i) for i in range(10)) + enc(147, 0)
    mixer += enc(149, 0x00FF00) + enc(42, 1) + enc(204, _s("Lead Bus")) + enc(236, bytes(12))
    mixer += pm.build_mixer_slot_events([
        {"slot": 1, "plugin": "Fruity Compressor", "ev212": EV212, "ev213": STATE_B},
        {"slot": 4, "plugin": "Fruity Delay 3", "ev212": EV212, "ev213": STATE_A, "display_name": "Echo"},
    ]) + enc(147, 0)
    ev225 = _ev225(
        (_pid(0x7000, 0, 0, 0x1FC0), 12800),
        (_pid(0x7000, 1, 1, 0x1F00), 1),
        (_pid(0x7000, 1, 4, 0x1F01), 6400),
        (_pid(0x7000, 1, 0, 0x1FC1), 3200),
        (0x4000_0001, 5),
    )
    body = _version(version) + enc(156, 140000) + channel + mixer + enc(225, ev225)
    path = tmp_path / "project.flp"
    path.write_bytes(_container(body, channel_count=1))
    return path


# ---------------------------------------------------------------------------
# Decoding
# ---------------------------------------------------------------------------

def test_version_tuple_and_string_decoding():
    assert pm._version_tuple("21.1.0.3682") == (21, 1, 0)
    assert pm._version_tuple((26, 1)) == (26, 1, 0)
    assert pm._version_tuple(26) == (26, 0, 0)
    assert pm._decode_string("Ré\0".encode("utf-16-le"), (21, 1, 0)) == "Ré"
    assert pm._decode_string("Ré\0".encode("cp1252"), (5, 3, 0)) == "Ré"
    assert pm._decode_string("Ré\0".encode("cp1252"), (11, 4, 0)) == "Ré"


def test_infer_role_tags():
    assert pm.infer_role_tags("808 Flattened", "FLEX") == ["808", "synth"]
    assert "bass" in pm.infer_role_tags("Square Sub")
    assert "pad" in pm.infer_role_tags("Warm Pad")
    assert "drums" in pm.infer_role_tags("Kick punch")
    assert "vocal" in pm.infer_role_tags("Vox Chop")
    assert pm.infer_role_tags(None, "") == []


def test_rejects_non_fl_files(tmp_path):
    bad = tmp_path / "bad.fst"
    bad.write_bytes(b"RIFF" + bytes(40))
    with pytest.raises(ValueError, match="FLhd"):
        pm.harvest_file(bad)
    trunc = tmp_path / "trunc.fst"
    trunc.write_bytes(_container(enc(201, _s("x")))[:-3])
    with pytest.raises(ValueError, match="Truncated"):
        pm.harvest_file(trunc)


# ---------------------------------------------------------------------------
# .fst harvesting
# ---------------------------------------------------------------------------

def test_generator_fst_graft(tmp_path):
    path = _generator_fst(tmp_path)
    graft = pm.extract_channel_graft(path)
    assert graft["ok"] is True
    assert graft["source_kind"] == "fst_generator"
    assert graft["plugin"] == "Sytrus"
    assert graft["name"] == "Deep Bäss"
    assert graft["ev212"] == EV212 and graft["ev213"] == STATE_A
    assert graft["color_bgr"] == 0x2C9E3B
    assert graft["source_version"] == "12.3.0.72"
    assert graft["ch_type"] == 2 and graft["channel_index"] == 0
    assert "bass" in graft["role_tags"] and "synth" in graft["role_tags"]
    assert graft["sha256"] == pm._channel_sha("Sytrus", EV212, STATE_A)


def test_generator_fst_with_cp1252_strings(tmp_path):
    path = _generator_fst(tmp_path, version="9.0.3", unicode=False, name="Old.fst")
    graft = pm.extract_channel_graft(path)
    assert graft["plugin"] == "Sytrus"
    assert graft["name"] == "Deep Bäss"


def test_effect_fst_is_skipped(tmp_path):
    path = _generator_fst(tmp_path, folder="Plugin presets/Effects/Fruity Reeverb 2", name="Hall.fst")
    assert pm.harvest_file(path)["skipped"] == "effect preset"
    with pytest.raises(ValueError, match="effect preset"):
        pm.extract_channel_graft(path)


def test_channel_fst_without_plugin_state_is_skipped(tmp_path):
    body = _version("24.2.1.4526") + enc(28, 2) + enc(203, _s("Ramp")) + enc(234, bytes(24))
    folder = tmp_path / "lib" / "Generators" / "Automation"
    folder.mkdir(parents=True)
    path = folder / "Ramp.fst"
    path.write_bytes(_container(body, fmt=48))
    harvest = pm.harvest_file(path)
    assert harvest["channels"] == [] and "event 213" in harvest["skipped"]
    with pytest.raises(ValueError, match="event 213"):
        pm.extract_channel_graft(path)
    stats = pm.index_patches([tmp_path / "lib"], db_path=tmp_path / "mine.sqlite3")
    assert (stats["skipped"], stats["errors"], stats["indexed"]) == (1, 0, 0)


def test_modern_mixer_fst(tmp_path):
    graft = pm.extract_mixer_chain_graft(_modern_mixer_fst(tmp_path))
    assert graft["source_kind"] == "fst_mixer"
    assert graft["name"] == "Vocal Chain"
    assert [(s["slot"], s["plugin"]) for s in graft["slots"]] == [(0, "Fruity Parametric EQ 2"), (2, "Fruity Reeverb 2")]
    assert graft["slots"][1]["display_name"] == "Big Room"
    assert graft["slots"][1]["ev213"] == STATE_B
    assert len(graft["ev225_raw"]) == 36
    assert "vocal" in graft["role_tags"] and "send" in graft["role_tags"]
    assert graft["warnings"] == []
    with pytest.raises(ValueError, match="mixer preset"):
        pm.extract_channel_graft(_modern_mixer_fst(tmp_path, "Other.fst"))


def test_legacy_mixer_fst_assigns_slots_in_order(tmp_path):
    graft = pm.extract_mixer_chain_graft(_legacy_mixer_fst(tmp_path))
    assert graft["name"] == "Chorus Délai"
    assert graft["color_bgr"] == 0x123456
    assert [(s["slot"], s["plugin"]) for s in graft["slots"]] == [(0, "Fruity Chorus"), (1, "Fruity Delay")]
    assert any("legacy layout" in w for w in graft["warnings"])
    rows = pm.decode_ev225(graft["ev225_raw"])
    assert [(r["track"], r["slot"], r["offset"], r["scope"]) for r in rows] == [
        (0, 1, 0x1F01, "slot"), (0, 0, 0x1F60, "track")]


def test_empty_mixer_preset_is_skipped(tmp_path):
    path = tmp_path / "Default.fst"
    path.write_bytes(_container(_version("21.1.0") + enc(42, 0) + enc(236, bytes(12))
                                + b"".join(enc(98, i) for i in range(10)), fmt=64))
    assert pm.harvest_file(path)["skipped"] == "mixer preset with no FX plugins"
    with pytest.raises(ValueError, match="no FX plugins"):
        pm.extract_mixer_chain_graft(path)


# ---------------------------------------------------------------------------
# Grafting and .flp harvesting
# ---------------------------------------------------------------------------

def test_grafted_channel_block_layout(tmp_path):
    graft = pm.extract_channel_graft(_generator_fst(tmp_path))
    block = pm.build_grafted_channel_events(5, graft, mixer_track=3, color="#FF0000")
    events = [(k, bytes(p)) for k, p, _ in flp_parser._iter_raw_events(memoryview(block))]
    keys = [k for k, _ in events]
    assert keys[:9] == [64, 21, 201, 212, 203, 155, 128, 41, 213]
    assert keys.count(212) == 1 and keys.count(213) == 1
    assert keys.index(212) < keys.index(213)
    values = dict(events)
    assert int.from_bytes(values[64], "little") == 5
    assert values[201] == "Sytrus\0".encode("utf-16-le")
    assert values[203] == "Deep Bäss\0".encode("utf-16-le")
    assert values[212] == EV212 and values[213] == STATE_A
    assert int.from_bytes(values[128], "little") == 0x0000FF  # RGB red stored as BGR
    assert int.from_bytes(values[104], "little", signed=True) == 3


def test_grafted_channel_keeps_source_color_and_cp1252(tmp_path):
    graft = pm.extract_channel_graft(_generator_fst(tmp_path))
    block = pm.build_grafted_channel_events(0, graft, name="Bass", unicode=False)
    values = {k: bytes(p) for k, p, _ in flp_parser._iter_raw_events(memoryview(block))}
    assert values[203] == b"Bass\0"
    assert int.from_bytes(values[128], "little") == 0x2C9E3B


def test_graft_accepts_hex_states_and_rejects_empty():
    graft = {"plugin": "Sytrus", "ev212": EV212.hex(), "ev213": STATE_B.hex(), "name": "Hex"}
    block = pm.build_grafted_channel_events(1, graft)
    assert STATE_B in block
    with pytest.raises(ValueError, match="ev213"):
        pm.build_grafted_channel_events(1, {"plugin": "Sytrus", "ev212": EV212})


def test_flp_round_trip(tmp_path):
    source = pm.extract_channel_graft(_generator_fst(tmp_path))
    project = _project_with_graft(tmp_path, source)

    info = flp_parser.inspect_flp(project)
    assert info["ok"], info
    assert [m["name"] for m in info["mixer_tracks"]] == ["Master", "Lead Bus"]

    harvest = pm.harvest_file(project)
    [channel] = harvest["channels"]
    assert channel["source_kind"] == "flp_channel"
    assert channel["name"] == "Grafted Lead"
    assert channel["plugin"] == "Sytrus"
    assert channel["ev213"] == STATE_A and channel["ev212"] == EV212
    assert channel["mixer_track"] == 1
    assert "lead" in channel["role_tags"]
    assert channel["sha256"] == source["sha256"]

    [chain] = harvest["mixers"]
    assert chain["mixer_track"] == 1 and chain["name"] == "Lead Bus"
    assert chain["color_bgr"] == 0x00FF00
    assert [(s["slot"], s["plugin"], s["display_name"]) for s in chain["slots"]] == [
        (1, "Fruity Compressor", None), (4, "Fruity Delay 3", "Echo")]
    rows = pm.decode_ev225(chain["ev225_raw"])
    assert {(r["track"], r["slot"], r["offset"]) for r in rows} == {(1, 1, 0x1F00), (1, 4, 0x1F01), (1, 0, 0x1FC1)}

    again = pm.extract_mixer_chain_graft(project, mixer_track=1)
    assert again["sha256"] == chain["sha256"]
    with pytest.raises(ValueError, match="mixer track 0"):
        pm.extract_mixer_chain_graft(project, mixer_track=0)
    with pytest.raises(ValueError, match="index 3"):
        pm.extract_channel_graft(project, channel_index=3)


def test_graft_spliced_into_flp_builder_project(tmp_path):
    out = tmp_path / "built.flp"
    result = flp_builder.build_flp(out, channels=[{"name": "Lead", "kind": "generator", "plugin": "Sytrus"}],
                                   dry_run=False)
    assert result.get("ok", True)
    data = out.read_bytes()
    body = memoryview(data)[22:]
    graft = pm.extract_channel_graft(_generator_fst(tmp_path))
    rebuilt = bytearray()
    in_channel = done = False
    for key, _payload, raw in flp_parser._iter_raw_events(body):
        if key == 64 and not done:
            in_channel = True
            rebuilt += pm.build_grafted_channel_events(0, graft, name="Grafted")
            continue
        if in_channel:
            if key in pm._CHANNEL_END_KEYS:
                in_channel, done = False, True
            else:
                continue
        rebuilt += raw
    patched = tmp_path / "patched.flp"
    patched.write_bytes(data[:18] + struct.pack("<I", len(rebuilt)) + bytes(rebuilt))
    info = flp_parser.inspect_flp(patched)
    assert info["ok"], info
    [channel] = pm.harvest_file(patched)["channels"]
    assert channel["name"] == "Grafted" and channel["ev213"] == STATE_A


@pytest.mark.parametrize("suffix,fmt,base", [(".fst", 64, 0x2000), (".flp", 0, 0x7000)])
def test_harvest_all_25_slots_and_warn_on_overflow(tmp_path, suffix, fmt, base):
    path = tmp_path / ("full" + suffix)
    body = _version("26.2.0.5858") + enc(236, bytes(12)) + enc(53, 25)
    body += b"".join(_slot_events(f"FX {i}", STATE_A, i) for i in range(26))
    body += enc(225, _ev225((_pid(base, 0, 24, 0x1F01), 8271)))
    path.write_bytes(_container(body, fmt=fmt))
    [chain] = pm.harvest_file(path)["mixers"]
    assert [(s["slot"], s["plugin"]) for s in chain["slots"]] == [(i, f"FX {i}") for i in range(25)]
    assert chain["warnings"] == ["Ignored FX slot 25 (FX 25): outside 0..24"]
    assert pm.decode_ev225(chain["ev225_raw"])[0]["slot"] == 24
    assert pm.extract_mixer_chain_graft(path)["slots"] == chain["slots"]


def test_flagged_legacy_slot_needs_matching_plugin_coordinates(tmp_path):
    path = tmp_path / "flagged.flp"
    body = _version("20.8.0.1377") + enc(236, bytes(12))
    for i in range(10):
        if i == 6:
            body += enc(201, _s("FX")) + enc(212, struct.pack("<II", 0, i) + bytes(44))
            body += enc(213, STATE_A) + enc(98, 0x106)
        else:
            body += enc(98, i)
    path.write_bytes(_container(body))
    [track] = flp_parser.inspect_flp(path)["mixer_tracks"]
    assert track["slot_count"] == 10 and track["slots"] == [{"slot": 6, "plugin": "FX"}]
    assert pm.extract_mixer_chain_graft(path)["slots"][0]["slot"] == 6
    assert flp_parser._mixer_slot_index(0x106, 0, bytes(52)) == 0x106


@pytest.mark.parametrize("count", [1, 10, 11, 15, 25])
def test_mixer_slot_block_capacity(count):
    slot = {"slot": count - 1, "plugin": "FX", "ev212": EV212, "ev213": STATE_A}
    block = pm.build_mixer_slot_events([slot], total_slots=count)
    assert block == b"".join(enc(98, i) for i in range(count - 1)) + _slot_events("FX", STATE_A, count - 1)
    if count >= 10:
        assert pm.build_mixer_slot_events([slot]) == block
    with pytest.raises(ValueError, match="slot must be"):
        pm.build_mixer_slot_events([{**slot, "slot": count}], total_slots=count)


def test_build_mixer_slot_events_order_and_validation():
    data = pm.build_mixer_slot_events([{"slot": 2, "plugin": "Fruity Limiter", "ev212": EV212, "ev213": STATE_B}])
    keys = [(k, bytes(p)) for k, p, _ in flp_parser._iter_raw_events(memoryview(data))]
    assert [k for k, _ in keys] == [98, 98, 201, 212, 155, 128, 41, 213, 98] + [98] * 7
    assert [int.from_bytes(p, "little") for k, p in keys if k == 98] == list(range(10))
    assert len(pm.build_mixer_slot_events([], total_slots=4)) == 4 * 3  # key + 2-byte value
    with pytest.raises(ValueError, match="slot must be"):
        pm.build_mixer_slot_events([{"slot": 25, "plugin": "x", "ev212": EV212, "ev213": STATE_B}])
    for count in (0, 26):
        with pytest.raises(ValueError, match="total_slots"):
            pm.build_mixer_slot_events([], total_slots=count)
    with pytest.raises(ValueError, match="twice"):
        pm.build_mixer_slot_events([{"slot": 1, "plugin": "x", "ev212": EV212, "ev213": STATE_B}] * 2)


# ---------------------------------------------------------------------------
# Versions and references
# ---------------------------------------------------------------------------

def test_refuses_newer_source_unless_allowed(tmp_path):
    path = _generator_fst(tmp_path, version="26.1.0.100", name="New.fst")
    with pytest.raises(ValueError, match="newer than the target"):
        pm.extract_channel_graft(path, target_version=(24, 2, 0))
    graft = pm.extract_channel_graft(path, target_version="24.2", allow_newer=True)
    assert any("older FL target" in w for w in graft["warnings"])
    assert pm.extract_channel_graft(path)["warnings"] == []


def test_missing_sample_is_a_warning(tmp_path):
    body = (_version("26.1.0") + enc(64, 0) + enc(21, 0) + enc(201, _s("Sampler")) + enc(212, EV212)
            + enc(203, _s("Kick")) + enc(41, 0) + enc(213, STATE_B)
            + enc(196, _s(r"%FLStudioFactoryData%\Data\Patches\Packs\Nope\missing kick.wav")) + enc(65, 0))
    path = tmp_path / "s.flp"
    path.write_bytes(_container(body, channel_count=1))
    graft = pm.extract_channel_graft(path)
    assert graft["sample_path"].endswith("missing kick.wav")
    assert graft["sample_path_resolved"] is None
    assert any("Sample not found" in w for w in graft["warnings"])


# ---------------------------------------------------------------------------
# ev 225 merging
# ---------------------------------------------------------------------------

def test_merge_ev225_remaps_track_and_slot():
    existing = _ev225((_pid(0x7000, 0, 0, 0x1FC0), 12800), (0x4000_0003, 1))
    preset = _ev225(
        (_pid(0x2000, 0, 0, 0x1F00), 1),
        (_pid(0x2000, 0, 2, 0x1F01), 9000),
        (_pid(0x2000, 0, 0, 0x1FC0), 10000),
        (0x4000_0003, 99),  # global: ignored
    )
    merged = pm.merge_ev225_records(existing, preset, target_insert=5, slot_offset=3)
    rows = pm.decode_ev225(merged)
    assert len(merged) % 12 == 0
    keys = [(r["track"], r["slot"], r["offset"], r["value"]) for r in rows if r["scope"] != "global"]
    assert keys == [(0, 0, 0x1FC0, 12800), (5, 3, 0x1F00, 1), (5, 5, 0x1F01, 9000), (5, 0, 0x1FC0, 10000)]
    assert [r["value"] for r in rows if r["scope"] == "global"] == [1]
    assert all(r["param_id"] >> 16 >= 0x7000 for r in rows if r["scope"] != "global")


def test_merge_ev225_replaces_collisions_and_drops_overflow():
    existing = _ev225((_pid(0x7000, 2, 1, 0x1F01), 100), (_pid(0x7000, 2, 1, 0x1F00), 0))
    preset = _ev225((_pid(0x7000, 0, 0, 0x1F01), 555), (_pid(0x7000, 0, 5, 0x1F00), 1))
    merged = pm.merge_ev225_records(existing, preset, target_insert=2, slot_offset=1)
    rows = pm.decode_ev225(merged)
    assert [(r["track"], r["slot"], r["offset"], r["value"]) for r in rows] == [
        (2, 1, 0x1F01, 555), (2, 1, 0x1F00, 0), (2, 6, 0x1F00, 1)]
    overflow = pm.merge_ev225_records(b"", _ev225((_pid(0x2000, 0, 8, 0x1F01), 1)),
                                      target_insert=1, slot_offset=4, max_slots=10)
    assert overflow == b""
    assert pm.merge_ev225_records(existing, b"", target_insert=2) == existing


def test_merge_ev225_extended_slots_stay_on_target_track():
    existing = _ev225((_pid(0x7000, 6, 0, 3), 777), (_pid(0x7000, 5, 24, 3), 999))
    preset = _ev225(*[(_pid(0x2000, 2, i, 3), i) for i in (*range(16), 54, 63)],
                    (_pid(0x2000, 2, 0, 0x1FC0), 12800))
    merged = pm.merge_ev225_records(existing, preset, target_insert=5, slot_offset=10)
    rows = pm.decode_ev225(merged)
    assert len(rows) == 17
    assert {(r["track"], r["slot"], r["value"]) for r in rows} == {
        (6, 0, 777), (5, 0, 12800), *((5, i + 10, i) for i in range(15))}
    last = pm.merge_ev225_records(b"", preset, target_insert=125, slot_offset=24)
    assert [(r["track"], r["slot"]) for r in pm.decode_ev225(last)] == [(125, 24), (125, 0)]


def test_decode_ev225_uses_the_project_version_for_legacy_ids():
    raw = _ev225((_pid(0x2000, 64, 2, 0x1F01), 1), (_pid(0x2000, 100, 0, 0x1FC0), 2))
    assert [(r["track"], r["slot"]) for r in pm.decode_ev225(raw)] == [(0, 2), (36, 0)]  # read as 0x3000
    for version in ((12, 3, 0), (20, 9, 2), (24, 1, 99), (26, 1, 7)):
        assert [(r["track"], r["slot"]) for r in pm.decode_ev225(raw, version=version)] == [(64, 2), (100, 0)]
    fl3 = _ev225((_pid(0x3000, 0, 1, 0x1F01), 7000))
    assert pm.decode_ev225(fl3, version=(3, 6, 5))[0]["track"] == 0  # FL 3 presets keep 0x3000
    modern = _ev225((_pid(0x7000, 64, 2, 0x1F01), 1))
    assert pm.decode_ev225(modern, version=(20, 9, 2))[0]["track"] == 64


def test_merge_ev225_validates_arguments():
    with pytest.raises(ValueError, match="multiple of 12"):
        pm.merge_ev225_records(b"\x00" * 5, b"", target_insert=1)
    with pytest.raises(ValueError, match="target_insert"):
        pm.merge_ev225_records(b"", b"", target_insert=200)
    with pytest.raises(ValueError, match="slot_offset"):
        pm.merge_ev225_records(b"", b"", target_insert=1, slot_offset=10, max_slots=10)
    with pytest.raises(ValueError, match="slot_offset"):
        pm.merge_ev225_records(b"", b"", target_insert=1, slot_offset=25)
    for count in (0, 26):
        with pytest.raises(ValueError, match="max_slots"):
            pm.merge_ev225_records(b"", b"", target_insert=1, max_slots=count)


# ---------------------------------------------------------------------------
# Index and search
# ---------------------------------------------------------------------------

@pytest.fixture
def library(tmp_path, monkeypatch):
    db = tmp_path / "db" / "mine.sqlite3"
    monkeypatch.setenv("FLMCP_PATCH_MINE_DB", str(db))
    root = tmp_path / "lib"
    root.mkdir()
    _generator_fst(root)
    _modern_mixer_fst(root)
    _legacy_mixer_fst(root)
    source = pm.extract_channel_graft(_generator_fst(tmp_path / "src"))
    _project_with_graft(root, source)
    (root / "junk.fst").write_bytes(b"not fl")
    return root, db


def test_default_db_path(monkeypatch, tmp_path):
    monkeypatch.setenv("FLMCP_PATCH_MINE_DB", str(tmp_path / "x.sqlite3"))
    assert pm.default_db_path() == tmp_path / "x.sqlite3"
    monkeypatch.delenv("FLMCP_PATCH_MINE_DB")
    monkeypatch.setenv("FLMCP_BRIDGE_DIR", str(tmp_path / "bridge"))
    assert pm.default_db_path() == tmp_path / "bridge" / "patch_mine.sqlite3"


def test_index_skip_unchanged_and_prune(library):
    root, db = library
    first = pm.index_patches([root])
    assert first["db_path"] == str(db)
    assert first["scanned"] == 5 and first["indexed"] == 4 and first["errors"] == 1
    assert first["patches"] == {"channel": 2, "mixer": 3}

    second = pm.index_patches([root])
    assert second["unchanged"] == 5 and second["indexed"] == 0 and second["errors"] == 0

    (root / "Old.fst").unlink()
    third = pm.index_patches([root])
    assert third["pruned"] == 1
    assert third["patches"] == {"channel": 2, "mixer": 2}

    capped = pm.index_patches([root], max_files=1, db_path=db.parent / "capped.sqlite3")
    assert capped["truncated"] is True and capped["scanned"] == 1


def test_index_refreshes_pre_25_slot_entries_once(tmp_path, monkeypatch):
    db = tmp_path / "mine.sqlite3"
    paths = []
    for indices in ((0, 24), (24,)):
        path = tmp_path / f"{len(indices)}.fst"
        body = _version("26.2.0.5858") + enc(236, bytes(12)) + enc(53, 25)
        body += b"".join(_slot_events("FX", STATE_A, i) if i in indices else enc(98, i) for i in range(25))
        path.write_bytes(_container(body, fmt=64))
        paths.append(path)
    with monkeypatch.context() as old:
        old.setattr(pm, "_MAX_SLOTS", 10)
        assert pm.index_patches(paths, db_path=db)["skipped"] == 1
    conn = pm.sqlite3.connect(db)
    try:
        with conn:
            conn.execute("DELETE FROM meta WHERE key = 'fx_slots_25'")
    finally:
        conn.close()
    for path in paths:
        assert pm.index_patches([path], db_path=db)["indexed"] == 1
    assert pm.index_patches(paths, db_path=db)["unchanged"] == 2
    items = pm.search_patches(kind="mixer", db_path=db)["results"]
    assert sorted([s["slot"] for s in item["slots"]] for item in items) == [[0, 24], [24]]


def test_index_without_flps(library):
    root, db = library
    result = pm.index_patches([root], include_flps=False)
    assert result["scanned"] == 4
    assert result["patches"] == {"channel": 1, "mixer": 2}


def test_search_filters(library):
    root, _db = library
    assert pm.search_patches("bass")["results"] == []  # no index yet
    assert "hint" in pm.search_patches("bass")
    pm.index_patches([root])

    bass = pm.search_patches(role="bass")
    assert [r["name"] for r in bass["results"]] == ["Deep Bäss"]
    assert bass["results"][0]["source_kind"] == "fst_generator"

    chains = pm.search_patches(kind="mixer")
    assert {r["name"] for r in chains["results"]} == {"Vocal Chain", "Chorus Délai", "Lead Bus"}
    reverb = pm.search_patches(plugin="reeverb")
    assert [r["name"] for r in reverb["results"]] == ["Vocal Chain"]
    assert reverb["results"][0]["plugins"] == ["Fruity Parametric EQ 2", "Fruity Reeverb 2"]
    assert pm.search_patches("lead sytrus", kind="flp_channel")["results"][0]["name"] == "Grafted Lead"
    assert pm.search_patches("nothing matches this")["count"] == 0
    assert pm.search_patches(limit=1)["count"] == 1
    with pytest.raises(ValueError, match="Unknown kind"):
        pm.search_patches(kind="banana")


def test_get_patch_graft_from_index(library):
    root, db = library
    pm.index_patches([root])
    [hit] = pm.search_patches("deep")["results"]
    graft = pm.get_patch_graft(hit["id"])
    assert graft["ev213"] == STATE_A and graft["plugin"] == "Sytrus"
    assert STATE_A in pm.build_grafted_channel_events(0, graft)

    [chain] = pm.search_patches("lead bus", kind="mixer")["results"]
    mixer = pm.get_patch_graft(chain["id"])
    assert [s["slot"] for s in mixer["slots"]] == [1, 4]

    # The source changed after indexing: the hash check refuses it.
    project = root / "project.flp"
    data = bytearray(project.read_bytes())
    pos = data.find(STATE_B)
    data[pos] ^= 0xFF
    project.write_bytes(bytes(data))
    with pytest.raises(ValueError, match="changed since it was indexed"):
        pm.get_patch_graft(chain["id"])
    with pytest.raises(ValueError, match="No indexed patch"):
        pm.get_patch_graft(99999)


def _refuse_read_only_uri(monkeypatch):
    """Make the `mode=ro` URI connection fail, as a WAL database without its -shm file can."""
    import sqlite3

    real_connect = sqlite3.connect

    def connect(database, *args, **kwargs):
        if kwargs.get("uri"):
            raise sqlite3.OperationalError("unable to open database file")
        return real_connect(database, *args, **kwargs)

    monkeypatch.setattr(pm.sqlite3, "connect", connect)


@pytest.mark.parametrize("other_table", [False, True])
@pytest.mark.parametrize("uri_fails", [False, True])
def test_search_and_graft_on_a_database_without_the_patches_table(tmp_path, monkeypatch, other_table, uri_fails):
    import sqlite3

    db = tmp_path / "half-made.sqlite3"
    conn = sqlite3.connect(str(db))
    if other_table:
        conn.execute("CREATE TABLE meta(key TEXT PRIMARY KEY, value TEXT)")
        conn.commit()
    conn.close()
    if uri_fails:
        _refuse_read_only_uri(monkeypatch)

    res = pm.search_patches("bass", db_path=db)
    assert res["ok"] is True and res["count"] == 0 and res["results"] == []
    assert "index_patches" in res["hint"]
    with pytest.raises(ValueError, match="No patch index yet"):
        pm.get_patch_graft(1, db_path=db)


@pytest.mark.parametrize("uri_fails", [False, True])
def test_corrupt_index_raises_cleanly_and_releases_the_file(tmp_path, monkeypatch, uri_fails):
    db = tmp_path / "mine.sqlite3"
    db.write_bytes(b"this is not an SQLite database " * 64)
    if uri_fails:
        _refuse_read_only_uri(monkeypatch)
    message = "patch index is corrupt; delete it and re-run index"
    with pytest.raises(ValueError, match=message):
        pm.search_patches("bass", db_path=db)
    with pytest.raises(ValueError, match=message):
        pm.get_patch_graft(1, db_path=db)
    with pytest.raises(ValueError, match=message):
        pm.index_patches([tmp_path / "nothing"], db_path=db)
    db.unlink()  # no connection is left open (Windows refuses to delete an open file)
    assert not db.exists()


def test_search_uses_the_fallback_connection_read_only(library, monkeypatch):
    root, db = library
    pm.index_patches([root])
    _refuse_read_only_uri(monkeypatch)
    assert [r["name"] for r in pm.search_patches(role="bass")["results"]] == ["Deep Bäss"]
    conn = pm._connect_ro(db)
    try:
        with pytest.raises(pm.sqlite3.OperationalError, match="readonly"):
            conn.execute("DELETE FROM patches")
    finally:
        conn.close()


def test_graft_summary_is_json_safe(tmp_path):
    import json
    graft = pm.extract_mixer_chain_graft(_modern_mixer_fst(tmp_path))
    summary = pm.graft_summary(graft)
    json.dumps(summary)
    assert summary["slots"][0]["ev213"] == {"bytes": len(STATE_A)}


# ---------------------------------------------------------------------------
# Real FL data (skipped without an FL install)
# ---------------------------------------------------------------------------

@pytest.mark.skipif(not (FL_DATA / "Patches" / "Mixer presets").is_dir(), reason="FL Studio not installed")
def test_real_factory_presets():
    sytrus = FL_DATA / "Patches" / "Plugin presets" / "Generators" / "Sytrus" / "Default subtractive.fst"
    if sytrus.is_file():
        graft = pm.extract_channel_graft(sytrus)
        assert graft["plugin"] == "Sytrus" and len(graft["ev212"]) == 52 and graft["ev213"]
    chains = 0
    for fst in sorted((FL_DATA / "Patches" / "Mixer presets").rglob("*.fst"))[:20]:
        harvest = pm.harvest_file(fst)
        for chain in harvest["mixers"]:
            chains += 1
            assert all(0 <= s["slot"] < 25 and s["plugin"] for s in chain["slots"])
            assert len(chain["ev225_raw"]) % 12 == 0
    assert chains


@pytest.mark.skipif(not (FL_DATA / "Demo projects").is_dir(), reason="FL Studio not installed")
def test_real_demo_project():
    demos = sorted((FL_DATA / "Demo projects").rglob("*.flp"))
    if not demos:
        pytest.skip("no demo projects")
    harvest = pm.harvest_file(demos[0])
    for chain in harvest["mixers"]:
        assert chain["slots"] and len(chain["ev225_raw"]) % 12 == 0
        block = pm.build_mixer_slot_events(chain["slots"])
        count = max(10, 1 + max(s["slot"] for s in chain["slots"]))
        assert [k for k, _, _ in flp_parser._iter_raw_events(memoryview(block))].count(98) == count
    for channel in harvest["channels"]:
        block = pm.build_grafted_channel_events(0, channel)
        assert channel["ev213"] in block
