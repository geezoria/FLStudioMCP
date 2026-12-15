"""Tests for FL Studio Automation Clip envelopes and verified controller links (ev 227/230)."""

from __future__ import annotations

import struct
from pathlib import Path

import pytest

from fl_studio_mcp import flp_automation, flp_builder, flp_parser, flp_writer, paths

_FL_INSTALL = paths.fl_install_dir()
_FL_DATA = (_FL_INSTALL / "Data") if _FL_INSTALL is not None else Path("__missing__")
_NEWSTUFF = _FL_DATA / "Demo projects" / "NewStuff.flp"
_EMPTY = _FL_DATA / "System" / "Empty.flp"
_HAS_FL_CORPUS = _NEWSTUFF.is_file() and _EMPTY.is_file()


def _build_minimal_body(*, version: str | None = "25.2.3.5164", include_ev226: bool = False) -> bytes:
    enc = flp_writer._encode_event
    s_enc = flp_writer._encode_string
    parts: list[bytes] = []
    if version is not None:
        parts.append(enc(199, (version + "\0").encode("ascii")))
    parts.append(enc(216, b""))
    if include_ev226:
        # Standard FL Mod Wheel MIDI link (ev 226)
        parts.append(enc(226, struct.pack("<5I", 1, 0, 0x0FFF9001, 4, 0x1D5)))
    parts.append(enc(64, 0))
    parts.append(enc(21, 0))
    parts.append(enc(203, s_enc("Kick", True)))
    parts.append(enc(64, 1))
    parts.append(enc(21, 5))
    parts.append(enc(203, s_enc("Auto 1", True)))
    return b"".join(parts)


# ---------------------------------------------------------------------------
# encode_automation_link / decode_automation_links: all verified target kinds
# ---------------------------------------------------------------------------

@pytest.mark.parametrize(
    ("target", "expected_pid", "expected_fields"),
    [
        ({"kind": "mixer_volume", "track": 1}, 0x70401FC0, {"kind": "mixer_volume", "track": 1}),
        ({"kind": "mixer_pan", "track": 1}, 0x70401FC1, {"kind": "mixer_pan", "track": 1}),
        ({"kind": "mixer_stereo_sep", "track": 0}, 0x70001FC2, {"kind": "mixer_stereo_sep", "track": 0}),
        ({"kind": "mixer_send", "track": 3, "dst": 75}, 0x70C0204B, {"kind": "mixer_send", "track": 3, "dst": 75}),
        ({"kind": "channel_volume", "channel": 2}, 0x00020000, {"kind": "channel_volume", "channel": 2}),
        ({"kind": "channel_pan", "channel": 18}, 0x00120001, {"kind": "channel_pan", "channel": 18}),
        ({"kind": "channel_pitch", "channel": 13}, 0x000D0004, {"kind": "channel_pitch", "channel": 13}),
        ({"kind": "channel_cutoff", "channel": 5}, 0x00050002, {"kind": "channel_cutoff", "channel": 5}),
        ({"kind": "channel_ofs_vol", "channel": 6}, 0x00060011, {"kind": "channel_ofs_vol", "channel": 6}),
        ({"kind": "channel_ofs_pan", "channel": 30}, 0x001E0010, {"kind": "channel_ofs_pan", "channel": 30}),
        ({"kind": "tempo"}, 0x40000005, {"kind": "tempo"}),
        ({"kind": "master_volume"}, 0x40000000, {"kind": "master_volume"}),
        ({"kind": "slot_mix", "track": 11, "slot": 5}, 0x72C51F01, {"kind": "slot_mix", "track": 11, "slot": 5}),
        ({"kind": "slot_mute", "track": 10, "slot": 6}, 0x72861F00, {"kind": "slot_mute", "track": 10, "slot": 6}),
        (
            {"kind": "plugin_param", "track": 12, "slot": 6, "param": 1},
            0x73068001,
            {"kind": "plugin_param", "track": 12, "slot": 6, "param": 1, "channel": None},
        ),
        (
            {"kind": "plugin_param", "track": 1, "slot": 24, "param": 5},
            0x70588005,
            {"kind": "plugin_param", "track": 1, "slot": 24, "param": 5, "channel": None},
        ),
        (
            {"kind": "plugin_param", "channel": 33, "param": 21},
            0x00218015,
            {"kind": "plugin_param", "channel": 33, "param": 21, "track": None, "slot": None},
        ),
        (
            {"kind": "channel_plugin_param", "channel": 7, "param": 10},
            0x0007800A,
            {"kind": "plugin_param", "channel": 7, "param": 10, "track": None, "slot": None},
        ),
        # High mixer track (>= 64, items >= 0x8000 in FL 24.2+ 512-track space)
        ({"kind": "mixer_volume", "track": 100}, 0x89001FC0, {"kind": "mixer_volume", "track": 100}),
        ({"kind": "mixer_send", "track": 200, "dst": 300}, 0xA200212C, {"kind": "mixer_send", "track": 200, "dst": 300}),
    ],
)
def test_encode_and_decode_all_verified_target_kinds_modern(target, expected_pid, expected_fields):
    raw = flp_automation.encode_automation_link(23, target, target_version=(26, 1, 99))
    evs = list(flp_parser._iter_raw_events(memoryview(raw)))
    assert len(evs) == 1 and evs[0][0] == 227 and len(evs[0][1]) == 20
    w0, w1, pid, flags, smoothing = struct.unpack("<5I", evs[0][1])
    assert w0 == (23 << 16)
    assert w1 == 0
    assert pid == expected_pid
    assert flags == flp_automation.LINK_FLAGS_DEFAULT == 0x08
    assert smoothing == flp_automation.LINK_SMOOTHING_DEFAULT == 0x1D5

    decoded = flp_automation.decode_automation_links(raw)
    assert len(decoded) == 1
    row = decoded[0]
    assert row["source_kind"] == "automation_clip"
    assert row["channel_index"] == 23
    assert row["param_id"] == expected_pid
    assert row["formula"] is None
    assert row["flags"] == 0x08
    assert row["smoothing"] == 0x1D5
    for k, v in expected_fields.items():
        assert row[k] == v


@pytest.mark.parametrize(
    ("target", "expected_pid"),
    [
        ({"kind": "mixer_volume", "track": 1}, 0x20401FC0),
        ({"kind": "mixer_pan", "track": 88}, 0x36001FC1),
        ({"kind": "mixer_stereo_sep", "track": 0}, 0x20001FC2),
        ({"kind": "mixer_send", "track": 2, "dst": 6}, 0x20801F46),
        ({"kind": "slot_mix", "track": 4, "slot": 3}, 0x21031F01),
        ({"kind": "slot_mute", "track": 2, "slot": 1}, 0x20811F00),
        ({"kind": "plugin_param", "track": 13, "slot": 9, "param": 7}, 0x23498007),
        ({"kind": "plugin_param", "channel": 24, "param": 52}, 0x00188034),
        ({"kind": "tempo"}, 0x40000005),
    ],
)
def test_encode_and_decode_legacy_fl12_to_24_1(target, expected_pid):
    raw = flp_automation.encode_automation_link(5, target, target_version=(21, 0, 0))
    decoded = flp_automation.decode_automation_links(raw, version=(21, 0, 0))
    assert len(decoded) == 1
    assert decoded[0]["channel_index"] == 5
    assert decoded[0]["param_id"] == expected_pid
    assert decoded[0]["kind"] == target["kind"]


def test_formula_encoding_and_omission_for_identity():
    # None, empty, and identity "Input" all omit ev 230 (matching FL Studio).
    for formula in (None, "", "  ", "Input"):
        raw = flp_automation.encode_automation_link(
            4, {"kind": "mixer_volume", "track": 1, "formula": formula}
        )
        keys = [k for k, _, _ in flp_parser._iter_raw_events(memoryview(raw))]
        assert keys == [227]
        assert flp_automation.decode_automation_links(raw)[0]["formula"] is None

    # Custom formulas emit ev 230 immediately after ev 227 (UTF-16LE modern, cp1252 pre-11.5).
    for formula in ("1-Input", "1-Input*0.8-0.2", "Tension(Input,10)", "Input*0.5+0.25"):
        raw_uni = flp_automation.encode_automation_link(
            4, {"kind": "mixer_volume", "track": 1, "formula": formula}
        )
        evs = list(flp_parser._iter_raw_events(memoryview(raw_uni)))
        assert [k for k, _, _ in evs] == [227, 230]
        assert bytes(evs[1][1]) == (formula + "\0").encode("utf-16le")
        dec = flp_automation.decode_automation_links(raw_uni)
        assert dec[0]["formula"] == formula

    raw_ansi = flp_automation.encode_automation_link(
        4, {"kind": "mixer_volume", "track": 1, "formula": "1-Input"}, target_version=(11, 1, 0)
    )
    evs_ansi = list(flp_parser._iter_raw_events(memoryview(raw_ansi)))
    assert bytes(evs_ansi[1][1]) == b"1-Input\0"
    assert flp_automation.decode_automation_links(raw_ansi, version=(11, 1, 0))[0]["formula"] == "1-Input"


def test_decode_internal_controller_and_custom_flags():
    enc = flp_writer._encode_event
    # Mixer track 5, slot 1 Peak Controller output 1 -> track 2 slot 0 mix, smoothed flag 0x0A
    src_id = ((0x7000 + (5 << 6) + 1) << 16) | 0x8001
    pid = ((0x7000 + (2 << 6) + 0) << 16) | 0x1F01
    raw = enc(227, struct.pack("<5I", src_id, 0, pid, 0x0A, 0x15D)) + enc(230, flp_writer._encode_string("1-Input", True))
    dec = flp_automation.decode_automation_links(raw)
    assert len(dec) == 1
    row = dec[0]
    assert row["source_kind"] == "internal_controller"
    assert row["channel_index"] is None
    assert row["source_id"] == src_id
    assert row["kind"] == "slot_mix"
    assert row["track"] == 2 and row["slot"] == 0
    assert row["flags"] == 0x0A and row["smoothing"] == 0x15D
    assert row["formula"] == "1-Input"


# ---------------------------------------------------------------------------
# Validation & rejection of unverified kinds / bad inputs
# ---------------------------------------------------------------------------

def test_encode_rejects_unverified_kinds_and_bad_arguments():
    with pytest.raises(ValueError, match="Unsupported or unverified automation target kind"):
        flp_automation.encode_automation_link(0, {"kind": "mixer_eq", "track": 1})
    with pytest.raises(ValueError, match="Unsupported or unverified automation target kind"):
        flp_automation.encode_automation_link(0, {"kind": "playlist_track_mute", "track": 1})
    with pytest.raises(ValueError, match="channel_index"):
        flp_automation.encode_automation_link(True, {"kind": "tempo"})  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="channel_index"):
        flp_automation.encode_automation_link(-1, {"kind": "tempo"})
    with pytest.raises(ValueError, match="channel_index"):
        flp_automation.encode_automation_link(4096, {"kind": "tempo"})
    with pytest.raises(ValueError, match="target.track"):
        flp_automation.encode_automation_link(0, {"kind": "mixer_volume", "track": 128}, target_version=(21, 0))
    with pytest.raises(ValueError, match="target.track"):
        flp_automation.encode_automation_link(0, {"kind": "mixer_volume", "track": 512})
    with pytest.raises(ValueError, match="target.slot"):
        flp_automation.encode_automation_link(0, {"kind": "slot_mix", "track": 1, "slot": 25})
    with pytest.raises(ValueError, match="target.param"):
        flp_automation.encode_automation_link(0, {"kind": "plugin_param", "track": 1, "slot": 0, "param": 0x8000})
    with pytest.raises(ValueError, match="both 'channel' and 'track'/'slot'"):
        flp_automation.encode_automation_link(
            0, {"kind": "plugin_param", "channel": 1, "track": 1, "slot": 0, "param": 0}
        )
    with pytest.raises(ValueError, match="either"):
        flp_automation.encode_automation_link(0, {"kind": "plugin_param", "param": 0})
    with pytest.raises(ValueError, match="FL Studio 12\\+"):
        flp_automation.encode_automation_link(
            0, {"kind": "plugin_param", "track": 1, "slot": 0, "param": 1}, target_version=(11, 1, 0)
        )
    with pytest.raises(ValueError, match="20 bytes"):
        flp_automation.decode_automation_links(flp_writer._encode_event(227, b"\x00" * 16))


# ---------------------------------------------------------------------------
# inject_automation_links: canonical position, preservation, round-trip
# ---------------------------------------------------------------------------

def test_inject_automation_links_canonical_position_and_preservation():
    body = _build_minimal_body(include_ev226=True)
    first = flp_automation.inject_automation_links(
        body,
        [
            {"channel_index": 1, "target": {"kind": "mixer_volume", "track": 2}},
            {"channel_index": 1, "target": {"kind": "tempo"}, "formula": "Input*0.5+0.25"},
        ],
    )
    keys = [k for k, _, _ in flp_parser._iter_raw_events(memoryview(first))]
    # Canonical order: 199, 216, 226, 227, 227, 230, 64, ...
    assert keys[:7] == [199, 216, 226, 227, 227, 230, 64]

    # Second injection preserves existing links verbatim and appends right before first ev 64!
    second = flp_automation.inject_automation_links(
        first,
        [{"channel_index": 2, "kind": "plugin_param", "channel": 0, "param": 18, "formula": "1-Input"}],
    )
    keys2 = [k for k, _, _ in flp_parser._iter_raw_events(memoryview(second))]
    assert keys2[:9] == [199, 216, 226, 227, 227, 230, 227, 230, 64]

    decoded = flp_automation.decode_automation_links(second)
    assert [(d["channel_index"], d["kind"], d["formula"]) for d in decoded] == [
        (1, "mixer_volume", None),
        (1, "tempo", "Input*0.5+0.25"),
        (2, "plugin_param", "1-Input"),
    ]
    assert decoded[2]["channel"] == 0 and decoded[2]["param"] == 18

    # Empty list returns input byte-for-byte identical.
    assert flp_automation.inject_automation_links(second, []) == second


def test_inject_automation_links_on_fresh_flp_builder_project_and_legacy_auto_detect(tmp_path):
    out = tmp_path / "linked.flp"
    flp_builder.build_flp(
        out,
        tempo=140.0,
        channels=[
            {"name": "Synth", "kind": "generator", "plugin": "3x Osc", "mixer_track": 1},
            {
                "name": "Vol Sweep",
                "kind": "automation_clip",
                "points": [{"bar": 0, "value": 0.0}, {"bar": 4, "value": 1.0}],
            },
        ],
        placements=[{"channel": 1, "track": 2, "start_bar": 1, "length_bars": 4}],
        dry_run=False,
    )
    raw_flp = out.read_bytes()
    dt_len = struct.unpack_from("<I", raw_flp, 18)[0]
    body = raw_flp[22:22 + dt_len]

    # Inject on raw FLdt body -> returns raw FLdt body
    patched_body = flp_automation.inject_automation_links(
        body,
        [
            {"channel_index": 1, "target": {"kind": "mixer_volume", "track": 1}},
            {"channel_index": 1, "target": {"kind": "channel_pitch", "channel": 0}, "formula": "1-Input"},
        ],
    )
    assert patched_body[:4] != b"FLhd"
    evs = list(flp_parser._iter_raw_events(memoryview(patched_body)))
    idx_216 = next(i for i, (k, _, _) in enumerate(evs) if k == 216)
    idx_64 = next(i for i, (k, _, _) in enumerate(evs) if k == 64)
    assert [k for k, _, _ in evs[idx_216 + 1:idx_64]] == [227, 227, 230]

    # Inject on full FLP container -> returns valid full FLP that flp_parser inspects cleanly
    patched_flp = flp_automation.inject_automation_links(
        raw_flp,
        [{"channel_index": 1, "target": {"kind": "mixer_volume", "track": 1}}],
    )
    assert patched_flp[:4] == b"FLhd"
    parsed = flp_parser._inspect(patched_flp)
    assert parsed["ok"] and not parsed["warnings"]
    assert len(parsed["channels"]) == 2
    assert flp_automation.decode_automation_links(patched_flp)[0]["param_id"] == 0x70401FC0

    # Auto-detect legacy FL 20 version from ev 199 -> emits 0x2000 base automatically!
    legacy_body = _build_minimal_body(version="20.8.0.1377", include_ev226=False)
    legacy_patched = flp_automation.inject_automation_links(
        legacy_body,
        [{"channel_index": 1, "target": {"kind": "mixer_volume", "track": 2}}],
    )
    dec_leg = flp_automation.decode_automation_links(legacy_patched)
    assert dec_leg[0]["param_id"] == 0x20801FC0


# ---------------------------------------------------------------------------
# Optional FL Studio 2026 factory corpus verification (skipped offline in CI)
# ---------------------------------------------------------------------------

@pytest.mark.skipif(not _HAS_FL_CORPUS, reason="FL Studio 2026 factory .flp corpus not installed")
def test_decode_newstuff_verified_automation_links():
    data = _NEWSTUFF.read_bytes()
    links = flp_automation.decode_automation_links(data)
    assert len(links) == 8
    summary = [(lk["channel_index"], lk["kind"], lk["track"], lk["slot"], lk["channel"], lk["param"]) for lk in links]
    assert summary == [
        (23, "plugin_param", 12, 6, None, 1),   # Volume Duck -> BELL Fruity Balance Volume
        (24, "slot_mix", 11, 5, None, None),    # GROSS BEAT - Saw Bass -> Mix level
        (25, "slot_mix", 4, 3, None, None),     # CRASH REVERB -> Mix level
        (32, "channel_pitch", None, None, 13, None),  # SNARE PITCH -> 808 Snare pitch
        (34, "plugin_param", 16, 3, None, 1),   # MELODICS #2 -> Free Filter Frequency
        (40, "tempo", None, None, None, None),  # TEMPO -> REC_Tempo
        (41, "plugin_param", 18, 8, None, 1),   # Free Filter - VOCAL PITCHED - Frequency
        (43, "plugin_param", 15, 7, None, 1),   # Balance - Tinke Bell - Volume
    ]
    # Exact byte-for-byte reproduction of all 8 factory ev 227 events (176 bytes).
    orig_227 = b"".join(bytes(raw) for k, _, raw in flp_parser._iter_raw_events(memoryview(data)[22:]) if k == 227)
    rebuilt_227 = b"".join(
        flp_automation.encode_automation_link(
            lk["channel_index"],
            {k: lk[k] for k in ("kind", "track", "slot", "channel", "param", "dst", "formula") if lk[k] is not None},
        )
        for lk in links
    )
    assert rebuilt_227 == orig_227 and len(orig_227) == 176
    # Injecting an extra link preserves all 8 existing links and parses cleanly.
    patched = flp_automation.inject_automation_links(
        data, [{"channel_index": 23, "target": {"kind": "mixer_pan", "track": 12, "formula": "1-Input"}}]
    )
    assert flp_parser._inspect(patched)["warnings"] == []
    after = flp_automation.decode_automation_links(patched)
    assert len(after) == 9 and after[:8] == links
    assert after[8]["kind"] == "mixer_pan" and after[8]["formula"] == "1-Input"


@pytest.mark.skipif(not _HAS_FL_CORPUS, reason="FL Studio 2026 factory .flp corpus not installed")
def test_decode_and_roundtrip_all_factory_flp_automation_links():
    flps = sorted(_FL_DATA.rglob("*.flp"))
    assert len(flps) >= 100
    total_links = 0
    reencoded = 0
    for path in flps:
        data = path.read_bytes()
        dt_len = struct.unpack_from("<I", data, 18)[0]
        body = data[22:22 + dt_len]
        links = flp_automation.decode_automation_links(body)
        total_links += len(links)
        ver = flp_automation._detect_version_from_events(list(flp_parser._iter_raw_events(memoryview(body))))
        for lk in links:
            if (
                lk["source_kind"] == "automation_clip"
                and lk["kind"] in flp_automation.VERIFIED_LINK_TARGET_KINDS
                and ver is not None
                and ver >= (12, 0)
            ):
                target = {
                    k: lk[k]
                    for k in ("kind", "track", "slot", "channel", "param", "dst", "formula", "flags", "smoothing")
                    if lk[k] is not None
                }
                enc = flp_automation.encode_automation_link(lk["channel_index"], target, target_version=ver)
                dec = flp_automation.decode_automation_links(enc, version=ver)
                assert len(dec) == 1
                assert dec[0]["source_id"] == lk["source_id"]
                assert dec[0]["param_id"] == lk["param_id"]
                assert dec[0]["formula"] == lk["formula"]
                reencoded += 1
    assert total_links >= 1600
    assert reencoded >= 1200
