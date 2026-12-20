"""Wave MP4-1 tests: odd-meter FL clock law (ev 18), composer-grade midi_to_flp & midi_io,
auto-derived beats_per_bar & odd-meter song_arranger fills, offline mixer surgery &
read-only detection, lean inspect_flp, flp_writer/_diff ev 35, and FL 25/26 Patch Mine."""

from __future__ import annotations

import json
import os
import stat
import struct
import sys
import typing
from pathlib import Path
from typing import Any

import pytest

from fl_studio_mcp import (
    factory_patches,
    flp_automation,
    flp_builder,
    flp_parser,
    flp_preview,
    flp_routing,
    flp_transaction,
    flp_writer,
    midi_io,
    midi_to_flp,
    patch_mine,
    song_arranger,
)
from fl_studio_mcp.flp_writer import _diff as flp_diff
from fl_studio_mcp.tools import project as project_tools


@pytest.fixture(autouse=True)
def _disable_state_persistence(monkeypatch: pytest.MonkeyPatch) -> None:
    """Guarantee zero leaked files in ~/.flmcp/state across all Wave MP4-1 tests."""
    monkeypatch.setenv("FLMCP_PERSIST_STATE", "0")
    mgr = flp_transaction.FlpTransactionManager(persist_pending=False)
    monkeypatch.setattr(project_tools, "_TX_MANAGER", mgr)


class _ToolRegistrar:
    def __init__(self) -> None:
        self.tools: dict[str, Any] = {}

    def read(self, _title: str, **_kw: Any):
        def _dec(fn: Any) -> Any:
            self.tools[fn.__name__] = fn
            return fn

        return _dec

    def write(self, _title: str, **_kw: Any):
        def _dec(fn: Any) -> Any:
            self.tools[fn.__name__] = fn
            return fn

        return _dec


@pytest.fixture
def proj_tools() -> dict[str, Any]:
    reg = _ToolRegistrar()
    project_tools.register(reg)
    return reg.tools


# ---------------------------------------------------------------------------
# Helpers: synthetic SMF & FLP/FST builders
# ---------------------------------------------------------------------------


def _vlq(n: int) -> bytes:
    out = [n & 0x7F]
    n >>= 7
    while n:
        out.append((n & 0x7F) | 0x80)
        n >>= 7
    return bytes(reversed(out))


def _smf(*tracks: bytes, fmt: int = 1, ppq: int = 480) -> bytes:
    hdr = b"MThd" + struct.pack(">IHHH", 6, fmt, len(tracks), ppq)
    body = b"".join(b"MTrk" + struct.pack(">I", len(t)) + t for t in tracks)
    return hdr + body


def _tname(delta: int, name: str) -> bytes:
    raw = name.encode("utf-8")
    return _vlq(delta) + b"\xFF\x03" + _vlq(len(raw)) + raw


def _tempo(delta: int, bpm: float) -> bytes:
    us = int(round(60_000_000.0 / bpm))
    return _vlq(delta) + b"\xFF\x51\x03" + us.to_bytes(3, "big")


def _meter(delta: int, num: int, den: int) -> bytes:
    dd = {1: 0, 2: 1, 4: 2, 8: 3, 16: 4, 32: 5}[den]
    return _vlq(delta) + bytes([0xFF, 0x58, 0x04, num, dd, 24, 8])


def _prog(delta: int, ch: int, prog: int) -> bytes:
    return _vlq(delta) + bytes([0xC0 | (ch & 0x0F), prog & 0x7F])


def _cc(delta: int, ch: int, ctrl: int, val: int) -> bytes:
    return _vlq(delta) + bytes([0xB0 | (ch & 0x0F), ctrl & 0x7F, val & 0x7F])


def _note(delta: int, ch: int, pitch: int, vel: int, *, on: bool = True) -> bytes:
    st = (0x90 if on else 0x80) | (ch & 0x0F)
    return _vlq(delta) + bytes([st, pitch & 0x7F, vel & 0x7F])


_EOT = b"\x00\xFF\x2F\x00"


def _header_events(flp_path: Path) -> dict[int, int]:
    raw = flp_path.read_bytes()
    dlen = struct.unpack_from("<I", raw, 18)[0]
    out: dict[int, int] = {}
    for k, pl, _ in flp_parser._iter_raw_events(raw[22 : 22 + dlen]):
        if k in (17, 18, 35) and k not in out:
            out[k] = int.from_bytes(pl, "little")
    return out


def _make_generator_fst(root: Path, rel_dir: str, fname: str, plugin: str, name: str, state: bytes, ver: str = "24.2.99.4720") -> Path:
    enc = flp_writer._encode_event
    s_enc = flp_writer._encode_string
    body = (
        enc(199, ver.encode("ascii") + b"\x00")
        + enc(28, 3)
        + enc(201, s_enc(plugin, True))
        + enc(212, bytes(52))
        + enc(203, s_enc(name, True))
        + enc(155, 0)
        + enc(128, 0x336699)
        + enc(213, state)
    )
    dest = root / rel_dir / fname
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_bytes(
        b"FLhd" + struct.pack("<IHHH", 6, 48, 0, 96) + b"FLdt" + struct.pack("<I", len(body)) + body
    )
    return dest


# ---------------------------------------------------------------------------
# 1. Odd-Meter FL Studio `ev 18` Binary Clock-Scaling Law
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("num", "den", "expected_hdr_ppq", "expected_bar_ticks"),
    [
        (4, 4, 96, 384),
        (5, 4, 96, 480),
        (6, 8, 48, 288),
        (7, 8, 48, 336),
        (12, 8, 48, 576),
        (7, 16, 24, 168),
        (3, 2, 192, 576),
    ],
)
def test_odd_meter_clock_scaling_hdr_ppq_and_quarter_ticks(
    tmp_path: Path,
    num: int,
    den: int,
    expected_hdr_ppq: int,
    expected_bar_ticks: int,
) -> None:
    """Every /2, /4, /8, /16 meter writes exact FLhd.ppq = 96 * 4 // den so FL64 plays at 1.000x."""
    out = tmp_path / f"m_{num}_{den}.flp"
    res = flp_builder.build_flp(
        out,
        tempo=120.0,
        time_sig_num=num,
        time_sig_den=den,
        channels=[
            {"name": "Kick", "kind": "sampler", "mixer_track": 1},
            {
                "name": "Bar Sweep",
                "kind": "automation_clip",
                "points": [{"bar": 0.0, "value": 0.1}, {"bar": 1.0, "value": 0.9}],
            },
        ],
        patterns=[
            {"index": 1, "name": "Hit", "notes": [{"channel": 0, "midi": 60, "start_bar": 0.0, "length_bars": 0.25}]}
        ],
        placements=[
            {"pattern": 1, "track": 1, "start_bar": 1.0, "length_bars": 1.0, "repeat": 4, "step_bars": 1.0},
            {"channel": 1, "track": 2, "start_bar": 1.0, "length_bars": 1.0},
        ],
        dry_run=False,
    )
    assert res["ok"] is True
    raw = out.read_bytes()
    info = flp_parser.inspect_flp(out)
    assert info["ppq"] == expected_hdr_ppq
    assert info["time_signature"] == {"numerator": num, "denominator": den}
    assert _header_events(out) == {17: num, 18: den, 35: 1}
    assert flp_builder.fl_clock_scale(raw) == pytest.approx(den / 4.0)
    assert flp_builder.effective_quarter_ppq(raw) == pytest.approx(96.0)
    assert flp_builder.derive_beats_per_bar(info) == pytest.approx(num * 4.0 / den)

    pat_clips = [c for c in info["arrangements"][0]["clips"] if c.get("kind") == "pattern"]
    assert [c["position_ticks"] for c in pat_clips] == [i * expected_bar_ticks for i in range(4)]
    assert all(c["length_ticks"] == expected_bar_ticks for c in pat_clips)

    # Automation envelope is stored in FL denominator beats (= num beats per 1 bar).
    envs = flp_automation.iter_automation_envelopes(raw)
    assert len(envs) == 1
    dec = flp_automation.decode_automation_envelope(envs[0]["raw"])
    assert dec["length_beats"] == pytest.approx(float(num), rel=1e-4)


def test_odd_meter_non_divisible_ppq_falls_back_to_bar0_marker(tmp_path: Path) -> None:
    """When ppq * 4 / den is not a valid FL PPQ (e.g. ppq=24, 7/16 -> 6), keep header 4/4 + emit bar-0 marker."""
    out = tmp_path / "fallback_7_16.flp"
    res = flp_builder.build_flp(
        out,
        tempo=120.0,
        ppq=24,
        time_sig_num=7,
        time_sig_den=16,
        channels=[{"name": "Kick", "kind": "sampler", "mixer_track": 1}],
        patterns=[{"index": 1, "name": "P1", "notes": [{"channel": 0, "midi": 60, "start_bar": 0.0, "length_bars": 0.25}]}],
        placements=[{"pattern": 1, "track": 1, "start_bar": 1.0, "length_bars": 1.0, "repeat": 2, "step_bars": 1.0}],
        dry_run=False,
    )
    assert res["ok"] is True
    info = flp_parser.inspect_flp(out)
    assert info["ppq"] == 24
    assert _header_events(out) == {17: 4, 18: 4, 35: 1}
    markers = info["arrangements"][0]["markers"]
    assert any(m["position_ticks"] == 0 and m.get("numerator") == 7 and m.get("denominator") == 16 for m in markers)
    assert flp_builder.effective_time_signature(info) == (7, 16)
    assert flp_builder.derive_beats_per_bar(info) == pytest.approx(1.75)
    assert [c["position_ticks"] for c in info["arrangements"][0]["clips"]] == [0, 42]


def test_odd_meter_enrich_rescales_header_and_existing_automation(tmp_path: Path) -> None:
    """Changing 4/4 -> 7/8 on an existing FLP updates FLhd.ppq (96 -> 48) and rescales pre-existing ev 234 envelopes 2x."""
    src = tmp_path / "base_4_4.flp"
    flp_builder.build_flp(
        src,
        tempo=120.0,
        channels=[
            {"name": "Kick", "kind": "sampler", "mixer_track": 1},
            {"name": "Sweep", "kind": "automation_clip", "points": [{"bar": 0.0, "value": 0.0}, {"bar": 1.0, "value": 1.0}]},
        ],
        dry_run=False,
    )
    dec_before = flp_automation.decode_automation_envelope(
        flp_automation.iter_automation_envelopes(src.read_bytes())[0]["raw"]
    )
    assert dec_before["length_beats"] == pytest.approx(4.0)

    dst = tmp_path / "enriched_7_8.flp"
    flp_builder.build_flp(dst, source_path=src, time_sig_num=7, time_sig_den=8, dry_run=False)
    info = flp_parser.inspect_flp(dst)
    assert info["ppq"] == 48
    assert info["time_signature"] == {"numerator": 7, "denominator": 8}
    # 4 quarter notes in 4/4 == 8 eighth-note beats under ev 18 == 8!
    dec_after = flp_automation.decode_automation_envelope(
        flp_automation.iter_automation_envelopes(dst.read_bytes())[0]["raw"]
    )
    assert dec_after["length_beats"] == pytest.approx(8.0)


# ---------------------------------------------------------------------------
# 2. Composer-Grade midi_to_flp & midi_io
# ---------------------------------------------------------------------------


def test_midi_io_captures_cc1_cc7_cc11_without_breaking_callers(tmp_path: Path) -> None:
    tr = (
        _tname(0, "Strings")
        + _prog(0, 0, 48)
        + _cc(0, 0, 7, 100)
        + _cc(0, 0, 1, 64)
        + _cc(240, 0, 11, 127)
        + _note(0, 0, 60, 100, on=True)
        + _cc(240, 0, 7, 80)
        + _note(240, 0, 60, 0, on=False)
        + _EOT
    )
    mid = tmp_path / "cc.mid"
    mid.write_bytes(_smf(tr, fmt=0, ppq=480))

    # Low-level 5-tuple contract preserved.
    meta, notes, _tempos, _meters, _rem_budget = midi_io._read_track_multitrack(tr, 0, 10_000, 10_000)
    assert len(notes) == 1
    assert len(meta["control_changes"]) == 4

    parsed = midi_io.read_midi_multitrack(mid)
    ccs = parsed["tracks"][0]["control_changes"]
    assert [(c["controller"], c["value"], c["tick"]) for c in ccs] == [
        (7, 100, 0),
        (1, 64, 0),
        (11, 127, 240),
        (7, 80, 480),
    ]
    assert ccs[2]["normalized"] == pytest.approx(1.0)


def test_midi_to_flp_real_tempo_automation_ev227_and_ev234(tmp_path: Path, proj_tools: dict[str, Any]) -> None:
    """Mid-song MIDI tempo changes compile into real linked ev 227 (tempo) + hold-segmented ev 234."""
    assert midi_to_flp.bpm_to_fl_tempo_auto(120.0) == pytest.approx((120.0 - 10.0) / 512.0)
    assert midi_to_flp.bpm_to_fl_tempo_auto(5.0) == 0.0
    assert midi_to_flp.bpm_to_fl_tempo_auto(700.0) == 1.0

    ppq = 480
    bar_7_8 = int(ppq * 3.5)  # 1680 ticks/bar
    conductor = _meter(0, 7, 8) + _tempo(0, 120.0) + _tempo(bar_7_8, 180.0) + _tempo(bar_7_8, 90.0) + _EOT
    melody = (
        _tname(0, "Violin I")
        + _prog(0, 0, 40)
        + _note(0, 0, 69, 100) + _note(bar_7_8, 0, 69, 0, on=False)
        + _note(0, 0, 72, 100) + _note(bar_7_8, 0, 72, 0, on=False)
        + _note(0, 0, 76, 100) + _note(bar_7_8, 0, 76, 0, on=False)
        + _EOT
    )
    mid = tmp_path / "tempo_7_8.mid"
    mid.write_bytes(_smf(conductor, melody, fmt=1, ppq=ppq))

    out = tmp_path / "tempo_7_8.flp"
    res = proj_tools["project_midi_to_flp"](
        midi_path=str(mid), output_path=str(out), auto_graft_factory=False, overwrite=True, dry_run=False,
    )
    assert res["ok"] is True
    assert res["tempo_automation"] is not None and res["tempo_automation"]["enabled"] is True
    assert len(res["markers"]) == 3  # Start + 2 tempo markers

    raw = out.read_bytes()
    links = flp_automation.decode_automation_links(raw)
    tempo_links = [lk for lk in links if lk["kind"] == "tempo"]
    assert len(tempo_links) == 1
    assert tempo_links[0]["channel_index"] == res["tempo_automation"]["channel_index"]

    envs = [e for e in flp_automation.iter_automation_envelopes(raw) if e["channel"] == tempo_links[0]["channel_index"]]
    assert len(envs) == 1
    pts = flp_automation.decode_automation_envelope(envs[0]["raw"])["points"]
    assert all(p["mode"] == "hold" for p in pts)
    # 7/8 -> ev 18 = 8 -> positions are in eighth-note beats: 0.0, 7.0, 14.0, 21.0
    assert [round(p["position_beats"], 3) for p in pts[:3]] == [0.0, 7.0, 14.0]
    assert pts[0]["value"] == pytest.approx((120.0 - 10.0) / 512.0, abs=1e-4)
    assert pts[1]["value"] == pytest.approx((180.0 - 10.0) / 512.0, abs=1e-4)
    assert pts[2]["value"] == pytest.approx((90.0 - 10.0) / 512.0, abs=1e-4)


def test_midi_to_flp_cc7_volume_clips_and_cc1_cc11_reporting(tmp_path: Path) -> None:
    tr = (
        _tname(0, "Cello")
        + _prog(0, 0, 42)
        + _cc(0, 0, 7, 100)
        + _cc(0, 0, 1, 50)
        + _cc(240, 0, 11, 110)
        + _note(0, 0, 48, 100, on=True)
        + _cc(240, 0, 7, 64)
        + _note(480, 0, 48, 0, on=False)
        + _EOT
    )
    mid = tmp_path / "cello_cc.mid"
    mid.write_bytes(_smf(tr, fmt=0, ppq=480))

    # Default: CC7 emits linked channel_volume clip; CC1/CC11 are counted + warned.
    out_default = tmp_path / "cc_default.flp"
    res = midi_to_flp.compile_midi_to_flp(mid, out_default, auto_graft_factory=False, dry_run=False)
    assert res["cc_summary"]["cc7_count"] == 2
    assert res["cc_summary"]["cc1_count"] == 1
    assert res["cc_summary"]["cc11_count"] == 1
    assert len(res["cc_summary"]["cc7_clips"]) == 1
    assert res["cc_summary"]["expression_clips"] == []
    assert any("CC1" in w and "CC11" in w for w in res["warnings"])
    links = flp_automation.decode_automation_links(out_default.read_bytes())
    assert any(lk["kind"] == "channel_volume" and lk["channel"] == 0 for lk in links)

    # emit_expression_clips=True creates unlinked CC1 + CC11 automation clips without CC1/CC11 warnings.
    out_expr = tmp_path / "cc_expr.flp"
    res2 = midi_to_flp.compile_midi_to_flp(
        mid, out_expr, auto_graft_factory=False, emit_expression_clips=True, dry_run=False,
    )
    assert len(res2["cc_summary"]["expression_clips"]) == 2
    assert {c["controller"] for c in res2["cc_summary"]["expression_clips"]} == {1, 11}
    assert not any("VST-specific" in w for w in res2["warnings"])


def test_orchestral_role_taxonomy_presets_headroom_buses_and_mixer_ceiling(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Orchestral roles, distinct factory presets, -6 dB headroom (clipping=False), section buses, and >125 ceiling."""
    # Role taxonomy assertions.
    assert midi_to_flp.infer_midi_track_role(name="Bassoon", program=70) == "woodwinds"
    assert midi_to_flp.infer_midi_track_role(name="Bassoon") == "woodwinds"
    assert midi_to_flp.infer_midi_track_role(name="Double Bass", program=43) == "strings"
    assert midi_to_flp.infer_midi_track_role(name="Contrabass") == "strings"
    assert midi_to_flp.infer_midi_track_role(name="Timpani", program=47) == "percussion"
    assert midi_to_flp.infer_midi_track_role(name="Concert Harp", program=46) == "pluck"
    assert midi_to_flp.infer_midi_track_role(name="Flute", program=73) == "woodwinds"
    assert midi_to_flp.infer_midi_track_role(name="Oboe", program=68) == "woodwinds"
    assert midi_to_flp.infer_midi_track_role(name="Clarinet", program=71) == "woodwinds"
    assert midi_to_flp.infer_midi_track_role(name="Sub Bass", program=38) == "bass"

    # Mock installed FL factory preset tree with distinct Sytrus orchestral presets + bare System/FLEX.fst.
    presets = tmp_path / "factory_presets"
    _make_generator_fst(presets, "Data/System", "FLEX.fst", "FLEX", "FLEX", b"\x00" * 32)
    for rel, fname, tag in (
        ("Generators/Sytrus/Wind", "Flute.fst", b"FLUT"),
        ("Generators/Sytrus/Wind", "Oboe.fst", b"OBOE"),
        ("Generators/Sytrus/Wind", "Clarinet.fst", b"CLAR"),
        ("Generators/Sytrus/Wind", "Bassoon.fst", b"BSSN"),
        ("Generators/Sytrus/Brass", "Brass ensemble.fst", b"BRSS"),
        ("Generators/Sytrus/DX7", "Violin.fst", b"VIOL"),
        ("Generators/Sytrus/Synth string", "Cello.fst", b"CELL"),
        ("Generators/Sytrus/Synth string", "Contrabass string.fst", b"CBSS"),
        ("Generators/Sytrus/DX7", "Timpani.fst", b"TIMP"),
        ("Generators/Sytrus/Plucked", "Fantasy Harp.fst", b"HARP"),
        ("Generators/Sytrus/Synth string", "Choir.fst", b"CHOR"),
    ):
        _make_generator_fst(presets, rel, fname, "Sytrus", Path(fname).stem, tag * 16)
    monkeypatch.setenv("FLMCP_FL_PRESET_DIR", str(presets))
    factory_patches.clear_cache()

    orch_specs = [
        ("Flute", 0, 73, 72),
        ("Oboe", 1, 68, 69),
        ("Clarinet", 2, 71, 64),
        ("Bassoon", 3, 70, 48),
        ("French Horn", 4, 60, 55),
        ("Violin I", 5, 40, 76),
        ("Cello", 6, 42, 52),
        ("Double Bass", 7, 43, 36),
        ("Timpani", 8, 47, 45),
        ("Harp", 10, 46, 67),
        ("Choir Aahs", 11, 52, 60),
    ]
    tracks = [_meter(0, 4, 4) + _tempo(0, 108.0) + _EOT]
    for name, ch, prog, pitch in orch_specs:
        tracks.append(
            _tname(0, name) + _prog(0, ch, prog)
            + _note(0, ch, pitch, 105) + _note(1920, ch, pitch, 0, on=False) + _EOT
        )
    mid = tmp_path / "orchestra_11.mid"
    mid.write_bytes(_smf(*tracks, fmt=1, ppq=480))

    out = tmp_path / "orchestra_11.flp"
    res = midi_to_flp.compile_midi_to_flp(mid, out, orchestral_buses=True, dry_run=False)
    assert res["ok"] is True
    assert res["headroom_db"] <= -6.0
    roles = [c["role"] for c in res["channels"]]
    assert roles == [
        "woodwinds", "woodwinds", "woodwinds", "woodwinds",
        "brass", "strings", "strings", "strings",
        "percussion", "pluck", "vocal",
    ]
    # Distinct Sytrus factory presets chosen; never dumped onto bare System/FLEX.fst.
    preset_paths = [c["factory_preset_path"] for c in res["channels"]]
    assert all(p is not None and "FLEX.fst" not in p for p in preset_paths)
    assert len(set(preset_paths)) >= 8

    # Orchestral section buses created and routed to Master, members detached from direct Master.
    assert set(res["orchestral_buses"]) == {"Strings", "Brass", "Woodwinds", "Percussion", "Choir"}
    routing = flp_routing.decode_mixer_routing(out.read_bytes())
    assert routing["insert_count"] >= max(16, 16 + 8)  # max(16, max_insert + 8)
    strings_bus = res["orchestral_buses"]["Strings"]["mixer_track"]
    assert any(r["dst"] == 0 for r in routing["by_track"][strings_bus])
    for member_tr in res["orchestral_buses"]["Strings"]["member_tracks"]:
        dsts = {r["dst"] for r in routing["by_track"][member_tr]}
        assert strings_bus in dsts and 0 not in dsts

    # Headroom staging prevents clipping in headless preview.
    prev = flp_preview.render_flp_preview(out, output_path=tmp_path / "orch.wav", max_seconds=3.0)
    assert prev["ok"] is True
    assert prev["audit"]["clipping"] is False

    # Dynamic FL 2026 mixer ceiling: fresh build with > 125 inserts scales up past 125 (up to 500)!
    big = tmp_path / "big_mixer.flp"
    flp_builder.build_flp(
        big,
        channels=[{"name": "High Track", "kind": "sampler", "mixer_track": 140}],
        mixer_tracks={"140": "Track 140"},
        dry_run=False,
    )
    big_info = flp_parser.inspect_flp(big)
    assert big_info["fl_version"] == "26.2.0.5858"
    assert len(big_info["mixer_tracks"]) >= 142  # Master + 140 inserts (>125 legacy ceiling) + Current


# ---------------------------------------------------------------------------
# 3. Auto-Derived `beats_per_bar` Everywhere & Odd-Meter `song_arranger` Fills
# ---------------------------------------------------------------------------


def test_auto_derive_beats_per_bar_across_all_tools(tmp_path: Path, proj_tools: dict[str, Any]) -> None:
    """Omitting beats_per_bar auto-derives 3.5 from a 7/8 .flp across arrange, automation, tx_begin, and arrange_song."""
    sketch = tmp_path / "sketch_7_8.flp"
    flp_builder.build_flp(
        sketch,
        tempo=120.0,
        time_sig_num=7,
        time_sig_den=8,
        channels=[
            {"name": "Kick", "kind": "sampler", "mixer_track": 1},
            {"name": "Bass", "kind": "sampler", "mixer_track": 2},
        ],
        patterns=[
            {
                "index": 1,
                "name": "Loop",
                "notes": [
                    {"channel": 0, "midi": 60, "start_bar": 0.0, "length_bars": 0.25},
                    {"channel": 1, "midi": 40, "start_bar": 0.0, "length_bars": 0.5},
                ],
            }
        ],
        placements=[{"pattern": 1, "track": 1, "start_bar": 1.0, "length_bars": 1.0}],
        dry_run=False,
    )

    # 1) project_flp_arrange
    arr_out = tmp_path / "arr_7_8.flp"
    arr_res = proj_tools["project_flp_arrange"](
        source_path=str(sketch),
        output_path=str(arr_out),
        placements=[{"pattern": 1, "track": 1, "start_bar": 2.0, "length_bars": 1.0}],
        dry_run=False,
    )
    assert arr_res["ok"] is True
    clips = flp_parser.inspect_flp(arr_out)["arrangements"][0]["clips"]
    assert [c["position_ticks"] for c in clips] == [0, 336]
    assert [c["length_ticks"] for c in clips] == [336, 336]

    # 2) project_flp_add_automation
    auto_out = tmp_path / "auto_7_8.flp"
    auto_res = proj_tools["project_flp_add_automation"](
        source_path=str(sketch),
        output_path=str(auto_out),
        name="Build",
        curve_preset="buildup_sweep",
        bars=2.0,
        start_bar=2.0,
        track=2,
        dry_run=False,
    )
    assert auto_res["ok"] is True
    assert auto_res["beats_per_bar"] == pytest.approx(3.5)
    assert auto_res["length_ticks"] == 672
    assert isinstance(auto_res["points_preview"], list) and len(auto_res["points_preview"]) >= 2
    auto_clips = [
        c for c in flp_parser.inspect_flp(auto_out)["arrangements"][0]["clips"]
        if c.get("kind") == "channel"
    ]
    assert auto_clips[0]["position_ticks"] == 336
    assert auto_clips[0]["length_ticks"] == 672

    # 3) project_tx_begin + queue move_clips (delta_bars=1 -> +336 ticks!)
    tx = proj_tools["project_tx_begin"](project_path=str(sketch), label="odd meter move")
    assert tx["ok"] is True and tx["beats_per_bar"] == pytest.approx(3.5)
    proj_tools["project_tx_queue"](tx_id=tx["tx_id"], op="move_clips", payload={"pattern": 1, "delta_bars": 1.0})
    prev = proj_tools["project_tx_preview"](tx_id=tx["tx_id"])
    assert prev["ok"] is True
    commit = proj_tools["project_tx_commit"](tx_id=tx["tx_id"], allow_inplace_update=False)
    assert commit["ok"] is True
    moved_clips = flp_parser.inspect_flp(commit["path"])["arrangements"][0]["clips"]
    assert moved_clips[0]["position_ticks"] == 336

    # 4) project_arrange_song (beats_per_bar=None auto-derives 3.5)
    song_res = proj_tools["project_arrange_song"](
        project_path=str(sketch),
        blueprint={"sections": [{"name": "Intro", "bars": 2}, {"name": "Main", "bars": 2}]},
        include_transitions=False,
        commit=False,
    )
    assert song_res["ok"] is True
    proj_tools["project_tx_abort"](tx_id=song_res["tx_id"])


@pytest.mark.parametrize(("bpb", "expected_bar_ticks"), [(5.0, 480), (3.5, 336), (3.0, 288)])
@pytest.mark.parametrize("pre_drop_cutout_bars", [0.0, 0.25])
def test_song_arranger_odd_meter_drum_fills_on_exact_grid(
    bpb: float,
    expected_bar_ticks: int,
    pre_drop_cutout_bars: float,
) -> None:
    """_build_drum_fill_notes uses beat-based 16th/32nd grid so 5/4, 7/8, 6/8 fills land strictly on grid."""
    ppq = 96
    step32 = ppq // 8  # 12 ticks

    # Case 1: single multi-pitch drum kit channel.
    kit_sources = {
        0: {
            "channel": 0,
            "name": "FPC Kit",
            "role": "drums",
            "notes": [
                {"channel": 0, "midi": 36, "position_ticks": 0, "length_ticks": 24, "velocity": 0.9},
                {"channel": 0, "midi": 38, "position_ticks": 96, "length_ticks": 24, "velocity": 0.85},
                {"channel": 0, "midi": 42, "position_ticks": 48, "length_ticks": 24, "velocity": 0.7},
            ],
        }
    }
    fill_kit, _ch_kit = song_arranger._build_drum_fill_notes(
        kit_sources, ppq=ppq, beats_per_bar=bpb, pre_drop_cutout_bars=pre_drop_cutout_bars,
    )
    assert len(fill_kit) > 0
    for n in fill_kit:
        pos = int(n["position_ticks"])
        ln = int(n["length_ticks"])
        assert 0 <= pos < expected_bar_ticks
        assert pos % step32 == 0, f"Off-grid fill note at pos={pos} for bpb={bpb}"
        assert pos + ln <= expected_bar_ticks

    # Case 2: separate single-pitch kick/snare/hat channels.
    sep_sources = {
        0: {
            "channel": 0, "name": "Kick", "role": "kick",
            "notes": [{"channel": 0, "midi": 60, "position_ticks": 0, "length_ticks": 24, "velocity": 0.9}],
        },
        1: {
            "channel": 1, "name": "Snare", "role": "snare",
            "notes": [{"channel": 1, "midi": 60, "position_ticks": 96, "length_ticks": 24, "velocity": 0.85}],
        },
        2: {
            "channel": 2, "name": "HiHat", "role": "hihat",
            "notes": [{"channel": 2, "midi": 60, "position_ticks": 48, "length_ticks": 24, "velocity": 0.7}],
        },
    }
    fill_sep, _ch_sep = song_arranger._build_drum_fill_notes(
        sep_sources, ppq=ppq, beats_per_bar=bpb, pre_drop_cutout_bars=pre_drop_cutout_bars,
    )
    assert len(fill_sep) > 0
    for n in fill_sep:
        pos = int(n["position_ticks"])
        ln = int(n["length_ticks"])
        assert 0 <= pos < expected_bar_ticks
        assert pos % step32 == 0, f"Off-grid single-pitch fill note at pos={pos} for bpb={bpb}"
        assert pos + ln <= expected_bar_ticks


# ---------------------------------------------------------------------------
# 4. Offline Mixer Surgery, Read-Only Detection, Lean inspect_flp & _diff.py
# ---------------------------------------------------------------------------


def test_offline_mixer_surgery_ev204_ev225_and_tx_op(tmp_path: Path, proj_tools: dict[str, Any]) -> None:
    """set_mixer_tracks tx op + _patch_existing_flp_bytes ev 204 rename + widened project_flp_build mixer_tracks."""
    base = tmp_path / "mix_base.flp"
    res = proj_tools["project_flp_build"](
        output_path=str(base),
        tempo=124.0,
        channels=[{"name": "Kick", "kind": "sampler", "mixer_track": 1}],
        mixer_tracks={
            "1": {"name": "Kick", "volume_db": -3.0, "pan": 0.0},
            "2": "Old Bus",
        },
        dry_run=False,
    )
    assert res["ok"] is True

    # Enrich via project_flp_build: rename track 2 (ev 204) + update track 1 volume_db/pan/stereo_sep (ev 225).
    patched = tmp_path / "mix_patched.flp"
    res2 = proj_tools["project_flp_build"](
        output_path=str(patched),
        source_path=str(base),
        mixer_tracks={
            "1": {"name": "Punch Kick", "volume_db": -6.0, "pan": -0.2, "stereo_sep": 0.25},
            "2": "Drum Bus",
        },
        dry_run=False,
    )
    assert res2["ok"] is True
    insp = flp_parser.inspect_flp(patched)
    mt_by_idx = {m["index"]: m["name"] for m in insp["mixer_tracks"]}
    assert mt_by_idx[1] == "Punch Kick"
    assert mt_by_idx[2] == "Drum Bus"

    # Transaction op: set_mixer_tracks queued & committed in place!
    tx = proj_tools["project_tx_begin"](project_path=str(patched), label="mixer surgery")
    assert "set_mixer_tracks" in tx["supported_ops"]
    q = proj_tools["project_tx_queue"](
        tx_id=tx["tx_id"],
        op="set_mixer_tracks",
        payload={
            "mixer_tracks": {
                "1": {"name": "Main Kick", "volume_db": -4.5, "pan": 0.1},
                "3": "Strings Bus",
            }
        },
    )
    assert q["ok"] is True and q["queued"] == 1
    c = proj_tools["project_tx_commit"](tx_id=tx["tx_id"])
    assert c["ok"] is True
    after = flp_parser.inspect_flp(patched)
    mt_after = {m["index"]: m["name"] for m in after["mixer_tracks"]}
    assert mt_after[1] == "Main Kick"
    assert mt_after[3] == "Strings Bus"


def test_read_only_flp_detection_in_tx_begin_and_commit(tmp_path: Path) -> None:
    """Read-only target emits read_only_warning on begin and error='read_only_file' on in-place commit."""
    flp = tmp_path / "readonly.flp"
    flp_builder.build_flp(flp, tempo=120.0, dry_run=False)
    mgr = flp_transaction.FlpTransactionManager(persist_pending=False)

    os.chmod(flp, stat.S_IREAD)
    try:
        beg = mgr.begin(flp, label="ro test")
        assert beg["ok"] is True
        assert "read_only_warning" in beg
        assert ("attrib -R" in beg["read_only_warning"]) or ("chmod u+w" in beg["read_only_warning"])

        mgr.queue(beg["tx_id"], "set_tempo", tempo=132.0)
        fail = mgr.commit(beg["tx_id"], allow_inplace_update=True)
        assert fail["ok"] is False
        assert fail["error"] == "read_only_file"
        assert fail["tx_open"] is True
        assert ("attrib -R" in fail["hint"]) or ("chmod u+w" in fail["hint"])

        # Sibling copy commit still works cleanly while the original stays untouched!
        ok_copy = mgr.commit(beg["tx_id"], allow_inplace_update=False)
        assert ok_copy["ok"] is True
        assert Path(ok_copy["path"]).is_file()
        assert Path(ok_copy["path"]) != flp
    finally:
        if sys.platform == "win32":
            import ctypes

            ctypes.windll.kernel32.SetFileAttributesW(str(flp), 0x80)  # FILE_ATTRIBUTE_NORMAL
        os.chmod(flp, stat.S_IWRITE | stat.S_IREAD)


def test_lean_project_inspect_flp_summarizes_large_clip_counts(tmp_path: Path, proj_tools: dict[str, Any]) -> None:
    """Default project_inspect_flp summarizes >60 clips to <25 KB even on 1,500-clip projects; include_clips=True restores all."""
    large = tmp_path / "clips_1500.flp"
    placements = [
        {"pattern": 1, "track": 1, "start_bar": 1.0, "length_bars": 1.0, "repeat": 500, "step_bars": 1.0},
        {"pattern": 2, "track": 2, "start_bar": 1.0, "length_bars": 1.0, "repeat": 500, "step_bars": 1.0},
        {"pattern": 3, "track": 3, "start_bar": 1.0, "length_bars": 1.0, "repeat": 500, "step_bars": 1.0},
    ]
    flp_builder.build_flp(
        large,
        tempo=128.0,
        channels=[{"name": "Kick", "kind": "sampler", "mixer_track": 1}],
        patterns=[
            {"index": i, "name": f"P{i}", "notes": [{"channel": 0, "midi": 60 + i, "start_bar": 0.0, "length_bars": 0.25}]}
            for i in (1, 2, 3)
        ],
        placements=placements,
        dry_run=False,
    )

    lean = proj_tools["project_inspect_flp"](path=str(large))
    assert lean["ok"] is True
    arr0 = lean["arrangements"][0]
    assert "clips" not in arr0
    assert arr0["clip_count"] == 1500
    assert arr0["clips_omitted"] is True
    assert arr0["clips_by_track"] == {"1": 500, "2": 500, "3": 500}
    assert arr0["clips_by_pattern"] == {"1": 500, "2": 500, "3": 500}
    assert len(arr0["sample_clips"]) == 12
    assert len(json.dumps(lean)) < 25_000

    full = proj_tools["project_inspect_flp"](path=str(large), include_clips=True)
    assert len(full["arrangements"][0]["clips"]) == 1500
    assert "clips_omitted" not in full["arrangements"][0]

    # Small projects (<= 60 clips) retain raw `clips` by default.
    small = tmp_path / "clips_10.flp"
    flp_builder.build_flp(
        small,
        channels=[{"name": "Kick", "kind": "sampler", "mixer_track": 1}],
        patterns=[{"index": 1, "name": "P1", "notes": [{"channel": 0, "midi": 60, "start_bar": 0.0, "length_bars": 0.25}]}],
        placements=[{"pattern": 1, "track": 1, "start_bar": 1.0, "length_bars": 1.0, "repeat": 10, "step_bars": 1.0}],
        dry_run=False,
    )
    small_res = proj_tools["project_inspect_flp"](path=str(small))
    assert len(small_res["arrangements"][0]["clips"]) == 10


def test_flp_diff_scan_project_honors_ev35(tmp_path: Path) -> None:
    """flp_writer._diff._scan_project resolves header time_signature using ev 35 (bars/beats vs steps)."""
    enc = flp_writer._encode_event

    # ev 35 = 1 (direct num/den): ev 17=7, ev 18=8 -> 7/8
    flp_sig = tmp_path / "ts_ev35_1.flp"
    body1 = enc(199, b"24.2.99.4720\x00") + enc(35, 1) + enc(17, 7) + enc(18, 8)
    raw1 = b"FLhd" + struct.pack("<IHHH", 6, 0, 0, 48) + b"FLdt" + struct.pack("<I", len(body1)) + body1
    flp_sig.write_bytes(raw1)
    assert flp_diff._scan_project(raw1)["time_signature"] == {"numerator": 7, "denominator": 8}

    # ev 35 = 0 (legacy beats/bar + steps/beat): ev 17=3, ev 18=2 -> 3/8 (16 // 2 = 8)
    flp_steps = tmp_path / "ts_ev35_0.flp"
    body0 = enc(199, b"24.2.99.4720\x00") + enc(35, 0) + enc(17, 3) + enc(18, 2)
    raw0 = b"FLhd" + struct.pack("<IHHH", 6, 0, 0, 96) + b"FLdt" + struct.pack("<I", len(body0)) + body0
    flp_steps.write_bytes(raw0)
    assert flp_diff._scan_project(raw0)["time_signature"] == {"numerator": 3, "denominator": 8}


# ---------------------------------------------------------------------------
# 5. FL 25/26 Patch Mine Auto-Bump, channel_index Alias, role=master & Docs
# ---------------------------------------------------------------------------


def test_fl25_26_patch_path_and_patch_id_auto_bump_and_channel_index_alias(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Fresh build_flp auto-bumps to FL 26.2 for FL 25/26 patch_path/patch_id; channel_index aliases patch_channel_index."""
    enc = flp_writer._encode_event
    s_enc = flp_writer._encode_string
    state0 = b"\xAA\x11" * 32
    state1 = b"\xBB\x22" * 32

    # Build a synthetic FL 26.2 two-channel donor .flp.
    donor = tmp_path / "donor_fl26.flp"
    body = (
        enc(199, b"26.2.0.5858\x00")
        + enc(64, 0) + enc(21, 2) + enc(201, s_enc("Sytrus", True)) + enc(212, bytes(52))
        + enc(203, s_enc("Lead A", True)) + enc(155, 0) + enc(128, 0x336699) + enc(213, state0)
        + enc(64, 1) + enc(21, 2) + enc(201, s_enc("FLEX", True)) + enc(212, bytes(52))
        + enc(203, s_enc("Pad B", True)) + enc(155, 0) + enc(128, 0x669933) + enc(213, state1)
    )
    donor.write_bytes(b"FLhd" + struct.pack("<IHHH", 6, 0, 2, 96) + b"FLdt" + struct.pack("<I", len(body)) + body)

    # 1) Direct patch_path + channel_index=1 alias on fresh build_flp WITHOUT allow_newer=True!
    out1 = tmp_path / "graft_alias.flp"
    res1 = flp_builder.build_flp(
        out1,
        channels=[{"patch_path": str(donor), "channel_index": 1, "name": "My Pad", "mixer_track": 1}],
        dry_run=False,
    )
    assert res1["ok"] is True
    info1 = flp_parser.inspect_flp(out1)
    assert info1["fl_version"] == "26.2.0.5858"
    assert info1["channels"][0]["name"] == "My Pad"
    raw1 = out1.read_bytes()
    dlen1 = struct.unpack_from("<I", raw1, 18)[0]
    blobs1 = [bytes(p) for k, p, _ in flp_parser._iter_raw_events(raw1[22 : 22 + dlen1]) if k == 213]
    assert state1 in blobs1 and state0 not in blobs1

    # 2) Index donor in Patch Mine DB and graft via patch_id in both build_flp AND tx graft_channel!
    db_path = tmp_path / "pm_fl26.sqlite3"
    idx = patch_mine.index_patches([donor], db_path=db_path)
    assert idx["patches"]["channel"] == 2
    monkeypatch.setenv("FLMCP_PATCH_MINE_DB", str(db_path))

    search = patch_mine.search_patches(query="Pad B", kind="channel", db_path=db_path)
    pid = int(search["results"][0]["id"])

    out2 = tmp_path / "graft_by_id.flp"
    res2 = flp_builder.build_flp(
        out2,
        channels=[{"patch_id": pid, "name": "ID Pad", "mixer_track": 2}],
        dry_run=False,
    )
    assert res2["ok"] is True
    assert flp_parser.inspect_flp(out2)["fl_version"] == "26.2.0.5858"

    # Also test graft_channel with patch_id inside FlpTransactionManager (on a 26.2 base project)!
    mgr = flp_transaction.FlpTransactionManager(persist_pending=False)
    beg = mgr.begin(out2, label="graft by id")
    mgr.queue(beg["tx_id"], "graft_channel", patch_id=pid, name="TX Pad", mixer_track=3)
    c = mgr.commit(beg["tx_id"], allow_inplace_update=False)
    assert c["ok"] is True
    names = [ch["name"] for ch in flp_parser.inspect_flp(c["path"])["channels"]]
    assert "TX Pad" in names


def test_patch_mine_restricts_master_role_strictly(tmp_path: Path) -> None:
    """role='master' applies ONLY to mixer_track == 0 or track names matching 'master', never inserts with Fruity Limiter/Maximus."""
    enc = flp_writer._encode_event
    s_enc = flp_writer._encode_string

    def _mixer_track_block(idx: int, name: str, plugins: list[str]) -> bytes:
        slots = [
            {"slot": i, "plugin": p, "ev212": bytes(52), "ev213": b"\x42" * 24}
            for i, p in enumerate(plugins)
        ]
        return (
            enc(42, idx)
            + enc(204, s_enc(name, True))
            + enc(236, bytes(12))
            + patch_mine.build_mixer_slot_events(slots)
            + enc(147, 0)
        )

    flp = tmp_path / "mixer_roles.flp"
    body = (
        enc(199, b"24.2.99.4720\x00")
        + enc(103, 5)
        + _mixer_track_block(0, "Master", ["Fruity Limiter"])
        + _mixer_track_block(1, "Kick", ["Fruity Limiter"])
        + _mixer_track_block(2, "Vocals", ["Maximus"])
        + _mixer_track_block(3, "Master Bus", ["Fruity Parametric EQ 2"])
        + _mixer_track_block(4, "Current", [])
    )
    flp.write_bytes(b"FLhd" + struct.pack("<IHHH", 6, 0, 0, 96) + b"FLdt" + struct.pack("<I", len(body)) + body)

    db_path = tmp_path / "roles.sqlite3"
    patch_mine.index_patches([flp], db_path=db_path)
    items = patch_mine.search_patches(kind="mixer", db_path=db_path, limit=20)["results"]
    by_name = {it["name"]: it["role_tags"] for it in items}
    assert "master" in by_name["Master"]
    assert "master" in by_name["Master Bus"]
    assert "master" not in by_name["Kick"]
    assert "master" not in by_name["Vocals"]


def test_ergonomic_points_preview_docs_and_sketch_beat_dry_run_summary(
    tmp_path: Path,
    proj_tools: dict[str, Any],
) -> None:
    """points_preview (first 4 + last 2), curve_params & tx_queue docs, and explicit dry_run summary on sketch_beat."""
    base = tmp_path / "base.flp"
    flp_builder.build_flp(base, tempo=128.0, dry_run=False)

    # > 6 points -> points_preview has exact first 4 + last 2 = 6 entries.
    pts = [{"bar": i * 0.5, "value": round(i / 9.0, 4)} for i in range(10)]
    auto = proj_tools["project_flp_add_automation"](
        source_path=str(base),
        output_path=str(tmp_path / "a.flp"),
        name="TenPts",
        points=pts,
        dry_run=True,
    )
    assert auto["ok"] is True
    assert len(auto["points_preview"]) == 6
    assert [p["bar"] for p in auto["points_preview"]] == [0.0, 0.5, 1.0, 1.5, 4.0, 4.5]

    # Docs checks on resolved Annotated Field metadata (including Python 3.10 Optional[Annotated[...]]).
    from fl_studio_mcp.tools._compact import _extract_annotated_field_desc

    add_auto_hints = typing.get_type_hints(proj_tools["project_flp_add_automation"], include_extras=True)
    curve_desc = _extract_annotated_field_desc(add_auto_hints["curve_params"]) or ""
    for preset_name in ("sidechain_duck", "trance_gate", "lfo_pump", "buildup_sweep", "vocal_throw"):
        assert preset_name in curve_desc

    tx_q_hints = typing.get_type_hints(proj_tools["project_tx_queue"], include_extras=True)
    op_desc = _extract_annotated_field_desc(tx_q_hints["op"]) or ""
    payload_desc = _extract_annotated_field_desc(tx_q_hints["payload"]) or ""
    assert "set_mixer_tracks" in op_desc
    assert "patch_channel_index" in op_desc and "channel_index" in op_desc and "patch_id" in op_desc
    assert "set_mixer_tracks" in payload_desc and "graft_channel" in payload_desc

    # sketch_beat dry_run=True clearly says no files written.
    dry = proj_tools["project_flp_sketch_beat"](
        output_path=str(tmp_path / "dry_sketch.flp"),
        style="dark_trap",
        bars=4,
        dry_run=True,
    )
    assert dry["ok"] is True and dry["dry_run"] is True
    expected_phrase = "dry_run=True (no files written; pass dry_run=False to compile)"
    assert expected_phrase in dry["summary"]
    assert expected_phrase in dry["hint"]
