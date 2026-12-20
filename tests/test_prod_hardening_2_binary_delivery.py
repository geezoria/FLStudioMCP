"""Wave PROD-2 regression tests: Binary `.flp` / `.fsc` / MIDI / Delivery Integrity.

Covers all PoC-verified fixes from OpenAI Astra + Google Neon:
- [L1-01] Case-insensitive source-overwrite protection (`os.path.samefile` + `normcase`)
- [L1-06] Atomic exclusive `overwrite=False` publication (`os.link` + `O_CREAT|O_EXCL` fallback)
- [L1-07/27/28/29/30/31] Delivery Pack MIDI fidelity, arrangement parity, per-channel
  conductor maps, malformed block diagnostics/refusal, atomic single-generation staging
  with rollback, and strict `_fsync` error propagation
- [L1-08/09/22/23/24/25/26] FLP Builder & Writer structural fidelity (automation rescaling,
  duplicate/colliding pattern rejection, bar-0 time-sig reconciliation, meter-aware section
  cursor, muted clip bit clearing, multi-ev233 replacement, note/placement bounds validation)
- [L1-14/38] MIDI-to-FLP mixer insert bounds (excluding hidden Current), enrichment mixer
  names/headroom, and exhausted lane/pattern preflight + omitted-voice enumeration
- [L1-10 + L3 P1-2/P1-3] Song Arranger time-sig marker protection and corrupt/NaN WAV checks
- [L1-41] Modern `.fsc` corruption detection (no silent legacy 20-byte fallback)
"""

from __future__ import annotations

import errno
import math
import os
import struct
import threading
import wave
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from fl_studio_mcp import (
    delivery_pack,
    flp_automation,
    flp_builder,
    flp_parser,
    flp_writer,
    fsc_scores,
    midi_io,
    midi_to_flp,
    song_arranger,
)
from fl_studio_mcp.flp_writer._events import _atomic_write, _encode_event, _paths_refer_to_same_file


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _vlq(n: int) -> bytes:
    buf = [n & 0x7F]
    n >>= 7
    while n:
        buf.append((n & 0x7F) | 0x80)
        n >>= 7
    return bytes(reversed(buf))


def _make_smf_tracks(
    tracks: list[tuple[str, int, int, list[tuple[int, int, int]]]],
    *,
    ppq: int = 480,
    bpm: float = 120.0,
) -> bytes:
    """Build a minimal Type-1 SMF with tempo track + N named tracks."""
    uspb = int(round(60_000_000 / bpm))
    cond = bytearray()
    cond += b"\x00\xFF\x51\x03" + uspb.to_bytes(3, "big")
    cond += b"\x00\xFF\x58\x04\x04\x02\x18\x08"
    cond += b"\x00\xFF\x2F\x00"
    chunks = [b"MTrk" + struct.pack(">I", len(cond)) + bytes(cond)]

    for name, ch, prog, notes in tracks:
        evs: list[tuple[int, int, bytes]] = [
            (0, 0, b"\xFF\x03" + _vlq(len(name.encode("utf-8"))) + name.encode("utf-8")),
            (0, 1, bytes([0xC0 | (ch & 0x0F), prog & 0x7F])),
        ]
        for start, pitch, dur in notes:
            evs.append((start, 20, bytes([0x90 | (ch & 0x0F), pitch & 0x7F, 100])))
            evs.append((start + dur, 10, bytes([0x80 | (ch & 0x0F), pitch & 0x7F, 0])))
        evs.sort(key=lambda e: (e[0], e[1]))
        body = bytearray()
        prev = 0
        for tick, _, raw in evs:
            body += _vlq(tick - prev) + raw
            prev = tick
        body += b"\x00\xFF\x2F\x00"
        chunks.append(b"MTrk" + struct.pack(">I", len(body)) + bytes(body))

    header = b"MThd" + struct.pack(">IHHH", 6, 1, len(chunks), ppq)
    return header + b"".join(chunks)


def _build_simple_flp(
    path: Path,
    *,
    tempo: float = 120.0,
    ppq: int = 96,
    time_sig_num: int = 4,
    time_sig_den: int = 4,
    channels: list[dict[str, Any]] | None = None,
    patterns: list[dict[str, Any]] | None = None,
    placements: list[dict[str, Any]] | None = None,
    markers: list[dict[str, Any]] | None = None,
    track_names: dict[str, str] | None = None,
    mixer_tracks: dict[str, Any] | None = None,
    overwrite: bool = True,
) -> Path:
    flp_builder.build_flp(
        path,
        tempo=tempo,
        ppq=ppq,
        time_sig_num=time_sig_num,
        time_sig_den=time_sig_den,
        channels=channels or [{"name": "Lead", "kind": "generator", "plugin": "3x Osc", "mixer_track": 1}],
        patterns=patterns if patterns is not None else [
            {
                "index": 1,
                "name": "Main",
                "notes": [{"channel": 0, "midi": 60, "position_ticks": 0, "length_ticks": 96}],
            }
        ],
        placements=placements if placements is not None else [
            {"pattern": 1, "track": 1, "position_ticks": 0, "length_ticks": 384}
        ],
        markers=markers,
        track_names=track_names,
        mixer_tracks=mixer_tracks,
        auto_graft_factory=False,
        overwrite=overwrite,
        dry_run=False,
    )
    return path


def _repack_flp(data: bytes, body: bytes) -> bytes:
    return data[:18] + struct.pack("<I", len(body)) + body


def _make_fsc_bytes(events: list[tuple[int, int | bytes]], *, ppq: int = 96) -> bytes:
    body = bytearray()
    for key, val in events:
        body.extend(_encode_event(key, val))
    return b"FLhd" + struct.pack("<IHHH", 6, 16, 1, ppq) + b"FLdt" + struct.pack("<I", len(body)) + bytes(body)


def _snapshot_tree(root: Path) -> dict[str, bytes]:
    return {
        str(p.relative_to(root)).replace("\\", "/"): p.read_bytes()
        for p in sorted(root.rglob("*"))
        if p.is_file()
    }


# ---------------------------------------------------------------------------
# 1. [L1-01 P0] Case-insensitive source-overwrite protection
# ---------------------------------------------------------------------------

def test_l1_01_case_insensitive_source_overwrite_blocked_everywhere(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    src = _build_simple_flp(tmp_path / "CASE_Project.flp")
    orig_bytes = src.read_bytes()
    alt_case = tmp_path / "case_project.flp"

    # Simulate case-insensitive filesystem (APFS/NTFS) deterministically on all OSes.
    real_samefile = os.path.samefile

    def _ci_samefile(a: Any, b: Any) -> bool:
        if os.path.basename(str(a)).lower() == os.path.basename(str(b)).lower() and (
            os.path.dirname(os.path.abspath(str(a))) == os.path.dirname(os.path.abspath(str(b)))
        ):
            return True
        return real_samefile(a, b)

    monkeypatch.setattr(os.path, "samefile", _ci_samefile)
    assert _paths_refer_to_same_file(src, alt_case) is True

    # 1a. flp_builder.build_flp
    with pytest.raises(ValueError, match="overwrite|same"):
        flp_builder.build_flp(
            alt_case,
            source_path=src,
            tempo=140.0,
            overwrite=True,
            dry_run=False,
        )

    # 1b. flp_writer.arrange_flp
    with pytest.raises(ValueError, match="overwrite|same|differ"):
        flp_writer.arrange_flp(
            src,
            alt_case,
            placements=[{"pattern": 1, "track": 2, "position_ticks": 0, "length_ticks": 384}],
            overwrite=True,
            dry_run=False,
        )

    # 1c. flp_writer._write_edit_file via move_clips and transpose_pattern
    with pytest.raises(ValueError, match="overwrite|same|differ"):
        flp_writer.move_clips(src, alt_case, delta_bars=1.0, overwrite=True, dry_run=False)
    with pytest.raises(ValueError, match="overwrite|same|differ"):
        flp_writer.transpose_pattern(src, alt_case, pattern=1, semitones=2, overwrite=True, dry_run=False)

    # 1d. midi_to_flp.compile_midi_to_flp
    mid = tmp_path / "melody.mid"
    mid.write_bytes(_make_smf_tracks([("Lead", 0, 81, [(0, 64, 480)])]))
    with pytest.raises(ValueError, match="overwrite|same|differ"):
        midi_to_flp.compile_midi_to_flp(
            mid,
            alt_case,
            source_path=src,
            overwrite=True,
            dry_run=False,
            auto_graft_factory=False,
        )

    # Original file must be 100% untouched.
    assert src.read_bytes() == orig_bytes


# ---------------------------------------------------------------------------
# 2. [L1-06 P0] Atomic exclusive overwrite=False publication
# ---------------------------------------------------------------------------

def test_l1_06_atomic_exclusive_overwrite_false_concurrent_and_fallback(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # 2a. Concurrent race on flp_builder.build_flp(..., overwrite=False)
    target_flp = tmp_path / "raced_build.flp"
    n_threads = 6
    barrier = threading.Barrier(n_threads)
    results: list[str] = []
    lock = threading.Lock()

    def _race_build(i: int) -> None:
        barrier.wait()
        try:
            flp_builder.build_flp(
                target_flp,
                tempo=100.0 + i,
                channels=[{"name": f"Ch{i}", "kind": "generator", "plugin": "3x Osc"}],
                auto_graft_factory=False,
                overwrite=False,
                dry_run=False,
            )
            outcome = "ok"
        except FileExistsError:
            outcome = "exists"
        with lock:
            results.append(outcome)

    threads = [threading.Thread(target=_race_build, args=(i,)) for i in range(n_threads)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()

    assert results.count("ok") == 1
    assert results.count("exists") == n_threads - 1
    assert target_flp.is_file()
    assert not list(tmp_path.glob(".flmcp-flp-*"))

    # 2b. Concurrent race on flp_writer.arrange_flp(..., overwrite=False)
    src_flp = _build_simple_flp(tmp_path / "race_src.flp")
    target_arr = tmp_path / "raced_arr.flp"
    barrier2 = threading.Barrier(n_threads)
    res2: list[str] = []

    def _race_arr(i: int) -> None:
        barrier2.wait()
        try:
            flp_writer.arrange_flp(
                src_flp,
                target_arr,
                placements=[{"pattern": 1, "track": 2, "position_ticks": 384 * (i + 1), "length_ticks": 384}],
                overwrite=False,
                dry_run=False,
            )
            outcome = "ok"
        except FileExistsError:
            outcome = "exists"
        with lock:
            res2.append(outcome)

    threads2 = [threading.Thread(target=_race_arr, args=(i,)) for i in range(n_threads)]
    for t in threads2:
        t.start()
    for t in threads2:
        t.join()

    assert res2.count("ok") == 1
    assert res2.count("exists") == n_threads - 1
    assert not list(tmp_path.glob(".flmcp-flp-*"))

    # 2c. Concurrent race on delivery_pack.export_flp_midi_pack(..., overwrite=False)
    midi_out = tmp_path / "raced_midi"
    barrier3 = threading.Barrier(n_threads)
    res3: list[str] = []

    def _race_midi() -> None:
        barrier3.wait()
        try:
            delivery_pack.export_flp_midi_pack(src_flp, midi_out, overwrite=False)
            outcome = "ok"
        except FileExistsError:
            outcome = "exists"
        with lock:
            res3.append(outcome)

    threads3 = [threading.Thread(target=_race_midi) for _ in range(n_threads)]
    for t in threads3:
        t.start()
    for t in threads3:
        t.join()

    assert res3.count("ok") == 1
    assert res3.count("exists") == n_threads - 1
    assert not [p for p in tmp_path.iterdir() if p.name.startswith(".flmcp-midi-")]

    # 2d. Fallback to O_CREAT | O_EXCL | O_WRONLY when os.link raises EXDEV (unsupported FS)
    def _fail_link(_src: Any, _dst: Any) -> None:
        raise OSError(errno.EXDEV, "Invalid cross-device link")

    monkeypatch.setattr(os, "link", _fail_link)

    fb_flp = tmp_path / "fallback_atomic.bin"
    _atomic_write(fb_flp, b"first-payload", overwrite=False)
    assert fb_flp.read_bytes() == b"first-payload"
    with pytest.raises(FileExistsError):
        _atomic_write(fb_flp, b"second-payload", overwrite=False)
    assert fb_flp.read_bytes() == b"first-payload"
    assert not list(tmp_path.glob(".flmcp-flp-*"))

    # Also verify delivery_pack._publish_file fallback
    src_stage = tmp_path / "staged_src.bin"
    src_stage.write_bytes(b"delivery-first")
    dst_pub = tmp_path / "delivery_excl.bin"
    delivery_pack._publish_file(src_stage, dst_pub, overwrite=False)
    assert dst_pub.read_bytes() == b"delivery-first"
    assert not src_stage.exists()

    src_stage2 = tmp_path / "staged_src2.bin"
    src_stage2.write_bytes(b"delivery-second")
    with pytest.raises(FileExistsError):
        delivery_pack._publish_file(src_stage2, dst_pub, overwrite=False)
    assert dst_pub.read_bytes() == b"delivery-first"


# ---------------------------------------------------------------------------
# 3. [L1-27] MIDI pitch 0 preservation
# ---------------------------------------------------------------------------

def test_l1_27_delivery_pack_preserves_midi_pitch_zero(tmp_path: Path) -> None:
    # Playlist mode with MIDI pitch 0 and 64
    flp_pl = _build_simple_flp(
        tmp_path / "pitch0_playlist.flp",
        patterns=[
            {
                "index": 1,
                "name": "LowZero",
                "notes": [
                    {"channel": 0, "midi": 0, "position_ticks": 0, "length_ticks": 96},
                    {"channel": 0, "midi": 64, "position_ticks": 96, "length_ticks": 96},
                ],
            }
        ],
        placements=[{"pattern": 1, "track": 1, "position_ticks": 0, "length_ticks": 384}],
    )
    res_pl = delivery_pack.export_flp_midi_pack(flp_pl, tmp_path / "midi_pl", overwrite=False)
    assert res_pl["source_mode"] == "playlist"
    full_pl = midi_io.read_midi_multitrack(res_pl["full_midi"])
    ch_pl = midi_io.read_midi_multitrack(res_pl["channel_midis"][0]["path"])
    assert sorted(n["midi"] for t in full_pl["tracks"] for n in t["notes"]) == [0, 64]
    assert sorted(n["midi"] for t in ch_pl["tracks"] for n in t["notes"]) == [0, 64]

    # Pattern-fallback mode (no placements) with MIDI pitch 0
    flp_fb = _build_simple_flp(
        tmp_path / "pitch0_fallback.flp",
        patterns=[
            {
                "index": 1,
                "name": "LowZeroFB",
                "notes": [
                    {"channel": 0, "midi": 0, "position_ticks": 0, "length_ticks": 96},
                ],
            }
        ],
        placements=[],
    )
    res_fb = delivery_pack.export_flp_midi_pack(flp_fb, tmp_path / "midi_fb", overwrite=False)
    assert res_fb["source_mode"] == "pattern_fallback"
    full_fb = midi_io.read_midi_multitrack(res_fb["full_midi"])
    assert [n["midi"] for t in full_fb["tracks"] for n in t["notes"]] == [0]


# ---------------------------------------------------------------------------
# 4. [L1-07] Arrangement selection, clip trim start_offset, clip mute, track mute
# ---------------------------------------------------------------------------

def test_l1_07_delivery_pack_arrangement_selection_trim_clip_mute_and_track_mute(tmp_path: Path) -> None:
    # Build a base FLP with 1 pattern containing 3 notes at ticks 0 (C4=60), 96 (D4=62), 288 (E4=64).
    base_flp = _build_simple_flp(
        tmp_path / "arr_base.flp",
        patterns=[
            {
                "index": 1,
                "name": "TriNote",
                "notes": [
                    {"channel": 0, "midi": 60, "position_ticks": 0, "length_ticks": 96},
                    {"channel": 0, "midi": 62, "position_ticks": 96, "length_ticks": 96},
                    {"channel": 0, "midi": 64, "position_ticks": 288, "length_ticks": 96},
                ],
            }
        ],
        placements=[
            {"pattern": 1, "track": 1, "position_ticks": 0, "length_ticks": 192},
            {"pattern": 1, "track": 2, "position_ticks": 384, "length_ticks": 384},
            {"pattern": 1, "track": 3, "position_ticks": 768, "length_ticks": 384},
        ],
    )
    raw = base_flp.read_bytes()
    events = list(flp_parser._iter_raw_events(memoryview(raw)[22:]))

    # Extract the ev 233 payload and craft 3 clips in Arrangement 1 (leaving Arrangement 0 EMPTY):
    # - Clip 0 (track 1): trimmed start_offset=96, length=192 -> keeps ONLY pitch 62 shifted to tick 0!
    # - Clip 1 (track 2): muted clip (flags |= 0x2000) -> skipped!
    # - Clip 2 (track 3): unmuted clip on MUTED playlist track 3 (ev 238 byte 12 = 0) -> skipped!
    ev233_payload = next(bytes(p) for k, p, _ in events if k == 233)
    stride = len(ev233_payload) // 3
    recs = [bytearray(ev233_payload[i * stride:(i + 1) * stride]) for i in range(3)]

    # Clip 0: set start_offset = 96 at offset 24
    struct.pack_into("<I", recs[0], 24, 96)
    # Clip 1: set muted flag 0x2000 at offset 18
    flags1 = struct.unpack_from("<H", recs[1], 18)[0]
    struct.pack_into("<H", recs[1], 18, flags1 | 0x2000)

    arr1_ev233 = b"".join(recs)
    # Build muted ev 238 record for track 3 (index=3, color=0, icon=0, enabled=0)
    muted_track3_ev238 = struct.pack("<IIIB", 3, 0, 0, 0) + b"\x00" * 20

    rebuilt_body = bytearray()
    injected_arr1 = False
    for k, _p, raw_ev in events:
        if k == 233:
            # Drop ev 233 from Arrangement 0 so Arrangement 0 is EMPTY!
            continue
        if k == 236 and not injected_arr1:
            # Insert Arrangement 1 (ev 99 = 1) with muted track 3 and our 3 crafted clips.
            rebuilt_body.extend(_encode_event(99, 1))
            rebuilt_body.extend(_encode_event(238, muted_track3_ev238))
            rebuilt_body.extend(_encode_event(233, arr1_ev233))
            injected_arr1 = True
        rebuilt_body.extend(bytes(raw_ev))

    crafted_flp = tmp_path / "arr1_trim_mute.flp"
    crafted_flp.write_bytes(_repack_flp(raw, bytes(rebuilt_body)))

    # Verify flp_parser exposes muted & start_offset cleanly.
    inspected = flp_parser.inspect_flp(crafted_flp)
    assert inspected["ok"] is True
    assert len(inspected["arrangements"]) == 2
    assert inspected["arrangements"][0]["clips"] == []
    arr1 = inspected["arrangements"][1]
    assert arr1["clips"][0]["start_offset"] == 96
    assert "muted" not in arr1["clips"][0]
    assert arr1["clips"][1]["muted"] is True
    track3_meta = next(t for t in arr1["tracks"] if t["index"] == 3)
    assert track3_meta["muted"] is True

    # Verify delivery_pack picks Arrangement 1, applies start_offset=96, skips muted clip & muted track!
    midi_res = delivery_pack.export_flp_midi_pack(crafted_flp, tmp_path / "midi_arr1", overwrite=False)
    assert midi_res["source_mode"] == "playlist"
    parsed_full = midi_io.read_midi_multitrack(midi_res["full_midi"])
    notes = [n for t in parsed_full["tracks"] for n in t["notes"]]
    assert len(notes) == 1
    assert notes[0]["midi"] == 62
    assert notes[0]["start_tick"] == 0  # (pos 96 - start_offset 96) + clip pos 0 == 0!


# ---------------------------------------------------------------------------
# 5. [L1-28] Full conductor tempo + time-signature map in EVERY per-channel .mid
# ---------------------------------------------------------------------------

def test_l1_28_per_channel_midis_include_full_conductor_tempo_and_meter_map(tmp_path: Path) -> None:
    flp_path = _build_simple_flp(
        tmp_path / "multi_meter_tempo.flp",
        tempo=118.0,
        ppq=96,
        time_sig_num=4,
        time_sig_den=4,
        channels=[
            {"name": "Strings", "kind": "generator", "plugin": "3x Osc", "mixer_track": 1},
            {"name": "Brass", "kind": "generator", "plugin": "3x Osc", "mixer_track": 2},
            {
                "name": "Tempo Auto",
                "kind": "automation_clip",
                "target": {"kind": "tempo"},
                "points": [
                    {"position_beats": 0.0, "value": midi_to_flp.bpm_to_fl_tempo_auto(118.0), "mode": "hold"},
                    {"position_beats": 4.0, "value": midi_to_flp.bpm_to_fl_tempo_auto(146.0), "mode": "hold"},
                    {"position_beats": 12.0, "value": midi_to_flp.bpm_to_fl_tempo_auto(146.0), "mode": "hold"},
                ],
            },
        ],
        patterns=[
            {
                "index": 1,
                "name": "StringsPat",
                "notes": [
                    {"channel": 0, "midi": 60, "position_ticks": 0, "length_ticks": 96},
                    {"channel": 0, "midi": 64, "position_ticks": 384, "length_ticks": 96},
                ],
            },
            {
                "index": 2,
                "name": "BrassPat",
                "notes": [
                    {"channel": 1, "midi": 48, "position_ticks": 0, "length_ticks": 96},
                    {"channel": 1, "midi": 55, "position_ticks": 384, "length_ticks": 96},
                ],
            },
        ],
        placements=[
            {"pattern": 1, "track": 1, "position_ticks": 0, "length_ticks": 768},
            {"pattern": 2, "track": 2, "position_ticks": 0, "length_ticks": 768},
            {"channel": 2, "track": 3, "position_ticks": 0, "length_ticks": 1152},
        ],
        markers=[
            {"name": "3/4 Section", "position_ticks": 384, "numerator": 3, "denominator": 4},
            {"name": "7/8 Finale", "position_ticks": 672, "numerator": 7, "denominator": 8},
        ],
    )

    out_dir = tmp_path / "midi_conductor_check"
    res = delivery_pack.export_flp_midi_pack(flp_path, out_dir, overwrite=False)
    assert len(res["channel_midis"]) == 2

    def _assert_conductor(mid_path: str | Path) -> None:
        parsed = midi_io.read_midi_multitrack(mid_path)
        tempos = [(int(e["tick"]), round(float(e["bpm"]), 1)) for e in parsed["tempo_map"]]
        meters = [
            (int(e["tick"]), int(e["numerator"]), int(e["denominator"]))
            for e in parsed["time_signature_map"]
        ]
        assert tempos == [(0, 118.0), (1920, 146.0)], f"{mid_path}: unexpected tempo_map {tempos}"
        assert meters == [(0, 4, 4), (1920, 3, 4), (3360, 7, 8)], f"{mid_path}: unexpected meters {meters}"

    _assert_conductor(res["full_midi"])
    for cm in res["channel_midis"]:
        _assert_conductor(cm["path"])


# ---------------------------------------------------------------------------
# 6. [L1-29] Malformed ev 224 / ev 233 diagnostics & refusal
# ---------------------------------------------------------------------------

def test_l1_29_malformed_note_and_playlist_blocks_diagnosed_and_refused(tmp_path: Path) -> None:
    good = _build_simple_flp(tmp_path / "good_base.flp")
    raw = good.read_bytes()
    events = list(flp_parser._iter_raw_events(memoryview(raw)[22:]))

    # 6a. Corrupt ev 224 (10 bytes, non-multiple of 24)
    bad_note_body = bytearray()
    for k, _p, raw_ev in events:
        if k == 224:
            bad_note_body.extend(_encode_event(224, b"\x01" * 10))
        else:
            bad_note_body.extend(bytes(raw_ev))
    bad_note_flp = tmp_path / "malformed_notes.flp"
    bad_note_flp.write_bytes(_repack_flp(raw, bytes(bad_note_body)))

    info_n = flp_parser.inspect_flp(bad_note_flp)
    assert info_n["ok"] is True
    assert info_n["malformed_note_blocks"]
    assert any("ev 224" in w for w in info_n["warnings"])

    with pytest.raises(ValueError, match="malformed|undecodable"):
        delivery_pack.export_flp_midi_pack(bad_note_flp, tmp_path / "midi_bad_notes", overwrite=False)
    with pytest.raises(ValueError, match="malformed|undecodable"):
        delivery_pack.export_delivery_pack(
            bad_note_flp,
            tmp_path / "pack_bad_notes",
            renderer="preview",
            include_stems=False,
            include_mp3=False,
            include_midi=True,
            dry_run=False,
        )

    # 6b. Corrupt ev 233 (15 bytes, unrecognized playlist record layout)
    bad_pl_body = bytearray()
    for k, _p, raw_ev in events:
        if k == 233:
            bad_pl_body.extend(_encode_event(233, b"\xAA" * 15))
        else:
            bad_pl_body.extend(bytes(raw_ev))
    bad_pl_flp = tmp_path / "malformed_playlist.flp"
    bad_pl_flp.write_bytes(_repack_flp(raw, bytes(bad_pl_body)))

    info_p = flp_parser.inspect_flp(bad_pl_flp)
    assert info_p["ok"] is True
    assert info_p["malformed_playlist_blocks"]
    assert any("ev 233" in w for w in info_p["warnings"])

    with pytest.raises(ValueError, match="malformed|unrecognized"):
        delivery_pack.export_flp_midi_pack(bad_pl_flp, tmp_path / "midi_bad_pl", overwrite=False)


# ---------------------------------------------------------------------------
# 7. [L1-30] Delivery pack sibling staging, single-generation publish & rollback
# ---------------------------------------------------------------------------

def test_l1_30_delivery_pack_staging_and_rollback_prevent_mixed_generations(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    flp_gen1 = _build_simple_flp(
        tmp_path / "gen1.flp",
        tempo=110.0,
        channels=[
            {"name": "Kick", "kind": "generator", "plugin": "3x Osc", "mixer_track": 1},
            {"name": "Lead", "kind": "generator", "plugin": "3x Osc", "mixer_track": 2},
        ],
        patterns=[
            {
                "index": 1,
                "name": "G1",
                "notes": [
                    {"channel": 0, "midi": 36, "position_ticks": 0, "length_ticks": 96},
                    {"channel": 1, "midi": 64, "position_ticks": 0, "length_ticks": 192},
                ],
            }
        ],
        placements=[{"pattern": 1, "track": 1, "position_ticks": 0, "length_ticks": 384}],
    )
    out_dir = tmp_path / "delivery_out"

    res1 = delivery_pack.export_delivery_pack(
        flp_gen1,
        out_dir,
        renderer="preview",
        include_stems=True,
        zip_stems=True,
        include_midi=True,
        include_mp3=False,
        max_seconds=2.0,
        overwrite=False,
        dry_run=False,
    )
    assert res1["ok"] is True
    snap_gen1 = _snapshot_tree(out_dir)
    assert "DELIVERY_REPORT.json" in snap_gen1
    assert "DELIVERY_CERTIFICATE.md" in snap_gen1
    assert "gen1_master.wav" in snap_gen1
    assert "gen1_stems.zip" in snap_gen1

    # 7a. Inject ENOSPC during late _package_stems_zip on Gen 2 (overwrite=True) -> Gen 1 MUST remain 100% intact!
    flp_gen2 = _build_simple_flp(
        tmp_path / "gen1.flp",  # same stem so filenames collide directly with Gen 1
        tempo=145.0,
        channels=[
            {"name": "Kick", "kind": "generator", "plugin": "3x Osc", "mixer_track": 1},
            {"name": "Lead", "kind": "generator", "plugin": "3x Osc", "mixer_track": 2},
        ],
        patterns=[
            {
                "index": 1,
                "name": "G2",
                "notes": [
                    {"channel": 0, "midi": 40, "position_ticks": 0, "length_ticks": 96},
                    {"channel": 1, "midi": 72, "position_ticks": 0, "length_ticks": 192},
                ],
            }
        ],
        placements=[{"pattern": 1, "track": 1, "position_ticks": 0, "length_ticks": 384}],
        overwrite=True,
    )

    real_zip = delivery_pack._package_stems_zip

    def _enospc_zip(*_a: Any, **_kw: Any) -> list[str]:
        raise OSError(errno.ENOSPC, "No space left on device")

    monkeypatch.setattr(delivery_pack, "_package_stems_zip", _enospc_zip)
    with pytest.raises(OSError) as exc_info:
        delivery_pack.export_delivery_pack(
            flp_gen2,
            out_dir,
            renderer="preview",
            include_stems=True,
            zip_stems=True,
            include_midi=True,
            include_mp3=False,
            max_seconds=2.0,
            overwrite=True,
            dry_run=False,
        )
    assert exc_info.value.errno == errno.ENOSPC
    assert _snapshot_tree(out_dir) == snap_gen1
    assert not [p for p in tmp_path.iterdir() if p.name.startswith(".flmcp-pack-")]
    monkeypatch.setattr(delivery_pack, "_package_stems_zip", real_zip)

    # 7b. Inject failure mid-publish inside _publish_generation -> already-replaced files roll back to Gen 1!
    real_replace = os.replace
    publish_calls = {"n": 0}

    def _flaky_replace(src: Any, dst: Any) -> None:
        dst_p = Path(dst)
        # Fail on the 3rd replacement targeting out_dir (after 2 files were already replaced + backed up)
        if str(out_dir) in str(dst_p) and ".flmcp-pack-" not in str(dst_p):
            publish_calls["n"] += 1
            if publish_calls["n"] == 3:
                raise OSError(errno.ENOSPC, "No space left during publish")
        real_replace(src, dst)

    monkeypatch.setattr(os, "replace", _flaky_replace)
    with pytest.raises(OSError) as exc_info2:
        delivery_pack.export_delivery_pack(
            flp_gen2,
            out_dir,
            renderer="preview",
            include_stems=True,
            zip_stems=True,
            include_midi=True,
            include_mp3=False,
            max_seconds=2.0,
            overwrite=True,
            dry_run=False,
        )
    assert exc_info2.value.errno == errno.ENOSPC
    monkeypatch.setattr(os, "replace", real_replace)
    assert _snapshot_tree(out_dir) == snap_gen1
    assert not [p for p in tmp_path.iterdir() if p.name.startswith(".flmcp-pack-")]


# ---------------------------------------------------------------------------
# 8. [L1-31] Strict delivery_pack._fsync error propagation
# ---------------------------------------------------------------------------

def test_l1_31_delivery_pack_fsync_ignores_unsupported_and_propagates_storage_errors(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    for ignorable_name in ("EINVAL", "EBADF", "ENOTSUP", "EOPNOTSUPP", "EROFS"):
        err_no = getattr(errno, ignorable_name, None)
        if err_no is None:
            continue
        monkeypatch.setattr(os, "fsync", lambda _fd, e=err_no: (_ for _ in ()).throw(OSError(e, ignorable_name)))
        delivery_pack._fsync(999)  # Must NOT raise

    for fatal_name in ("ENOSPC", "EIO", "EDQUOT"):
        err_no = getattr(errno, fatal_name, None)
        if err_no is None:
            continue
        monkeypatch.setattr(os, "fsync", lambda _fd, e=err_no: (_ for _ in ()).throw(OSError(e, fatal_name)))
        with pytest.raises(OSError) as exc_info:
            delivery_pack._fsync(999)
        assert exc_info.value.errno == err_no


# ---------------------------------------------------------------------------
# 9. [L1-08] Meter-change enrichment does NOT double-scale newly added automation
# ---------------------------------------------------------------------------

def test_l1_08_meter_change_enrichment_does_not_double_scale_new_automation(tmp_path: Path) -> None:
    src = tmp_path / "src_4_4.flp"
    flp_builder.build_flp(
        src,
        tempo=120.0,
        ppq=96,
        time_sig_num=4,
        time_sig_den=4,
        channels=[
            {"name": "Lead", "kind": "generator", "plugin": "3x Osc", "mixer_track": 1},
            {
                "name": "ExistingAuto",
                "kind": "automation_clip",
                "points": [
                    {"position_beats": 0.0, "value": 0.2},
                    {"position_beats": 2.0, "value": 0.8},
                    {"position_beats": 4.0, "value": 0.5},
                ],
            },
        ],
        auto_graft_factory=False,
        dry_run=False,
    )

    dst = tmp_path / "enriched_7_8.flp"
    flp_builder.build_flp(
        dst,
        source_path=src,
        time_sig_num=7,
        time_sig_den=8,
        channels=[
            {
                "name": "NewAuto",
                "kind": "automation_clip",
                "points": [
                    {"position_beats": 0.0, "value": 0.1},
                    {"position_beats": 2.0, "value": 0.9},
                    {"position_beats": 4.0, "value": 0.4},
                ],
            }
        ],
        auto_graft_factory=False,
        dry_run=False,
    )

    envs = list(flp_automation.iter_automation_envelopes(dst.read_bytes()))
    assert len(envs) == 2
    existing_dec = flp_automation.decode_automation_envelope(envs[0]["raw"])
    new_dec = flp_automation.decode_automation_envelope(envs[1]["raw"])

    # 4/4 -> 7/8 doubles the internal clock scale (1.0 -> 2.0): BOTH envelopes must be at [0, 4, 8], NOT [0, 8, 16]!
    existing_beats = [round(p["position_beats"], 3) for p in existing_dec["points"]]
    new_beats = [round(p["position_beats"], 3) for p in new_dec["points"]]
    assert existing_beats == [0.0, 4.0, 8.0]
    assert new_beats == [0.0, 4.0, 8.0]


# ---------------------------------------------------------------------------
# 10. [L1-09] Reject duplicate & colliding explicit pattern IDs
# ---------------------------------------------------------------------------

def test_l1_09_rejects_duplicate_and_colliding_explicit_pattern_ids(tmp_path: Path) -> None:
    # Duplicate explicit ID in fresh build
    with pytest.raises(ValueError, match="[Dd]uplicate"):
        flp_builder.build_flp(
            tmp_path / "dup.flp",
            channels=[{"name": "Lead", "kind": "generator", "plugin": "3x Osc"}],
            patterns=[
                {"index": 1, "name": "A", "notes": [{"channel": 0, "midi": 60, "position_ticks": 0, "length_ticks": 96}]},
                {"index": 1, "name": "B", "notes": [{"channel": 0, "midi": 64, "position_ticks": 0, "length_ticks": 96}]},
            ],
            auto_graft_factory=False,
            dry_run=False,
        )

    # Colliding explicit ID with existing pattern in source_path
    src = _build_simple_flp(tmp_path / "existing_pat1.flp")
    with pytest.raises(ValueError, match="replace_patterns"):
        flp_builder.build_flp(
            tmp_path / "collide.flp",
            source_path=src,
            patterns=[
                {"index": 1, "name": "OverwriteAttempt", "notes": [{"channel": 0, "midi": 72, "position_ticks": 0, "length_ticks": 96}]}
            ],
            auto_graft_factory=False,
            dry_run=False,
        )

    # Intentional replacement via replace_patterns succeeds cleanly
    replaced = tmp_path / "replaced.flp"
    res = flp_builder.build_flp(
        replaced,
        source_path=src,
        replace_patterns=[
            {"index": 1, "name": "Intentional", "notes": [{"channel": 0, "midi": 72, "position_ticks": 0, "length_ticks": 96}]}
        ],
        auto_graft_factory=False,
        dry_run=False,
    )
    assert res["ok"] is True
    insp = flp_parser.inspect_flp(replaced)
    pat1 = next(p for p in insp["patterns"] if p["index"] == 1)
    assert [n["midi"] for n in pat1["notes"]] == [72]


# ---------------------------------------------------------------------------
# 11. [L1-22] Bar-0 fallback time-signature marker reconciliation
# ---------------------------------------------------------------------------

def test_l1_22_enrichment_meter_change_reconciles_bar0_fallback_marker(tmp_path: Path) -> None:
    # ppq=24 with 7/16 creates a tick-0 fallback time-sig marker (since 24*4//16=6 is not a valid FL PPQ).
    src = _build_simple_flp(
        tmp_path / "ppq24_7_16.flp",
        ppq=24,
        time_sig_num=7,
        time_sig_den=16,
    )
    insp0 = flp_parser.inspect_flp(src)
    assert flp_builder.effective_time_signature(insp0) == (7, 16)
    assert any(
        m.get("position_ticks") == 0 and m.get("numerator") == 7 and m.get("denominator") == 16
        for m in insp0["arrangements"][0]["markers"]
    )

    # Enrich to 4/4 (header-representable, no fallback marker needed) -> effective meter MUST be (4, 4)!
    out_4_4 = tmp_path / "reconciled_4_4.flp"
    flp_builder.build_flp(
        out_4_4,
        source_path=src,
        time_sig_num=4,
        time_sig_den=4,
        auto_graft_factory=False,
        dry_run=False,
    )
    insp_4_4 = flp_parser.inspect_flp(out_4_4)
    assert flp_builder.effective_time_signature(insp_4_4) == (4, 4)

    # Enrich to 5/16 (still needs fallback marker at ppq=24) -> tick-0 marker MUST update to (5, 16)!
    out_5_16 = tmp_path / "reconciled_5_16.flp"
    flp_builder.build_flp(
        out_5_16,
        source_path=src,
        time_sig_num=5,
        time_sig_den=16,
        auto_graft_factory=False,
        dry_run=False,
    )
    insp_5_16 = flp_parser.inspect_flp(out_5_16)
    assert flp_builder.effective_time_signature(insp_5_16) == (5, 16)
    bar0_ts = [
        m for m in insp_5_16["arrangements"][0]["markers"]
        if m.get("position_ticks") == 0 and "numerator" in m
    ]
    assert len(bar0_ts) == 1
    assert (bar0_ts[0]["numerator"], bar0_ts[0]["denominator"]) == (5, 16)


# ---------------------------------------------------------------------------
# 12. [L1-23] Meter-aware section cursor in _expand_sections
# ---------------------------------------------------------------------------

def test_l1_23_section_expansion_advances_cursor_with_local_time_signatures(tmp_path: Path) -> None:
    out = tmp_path / "mixed_sections.flp"
    flp_builder.build_flp(
        out,
        tempo=120.0,
        ppq=96,
        time_sig_num=4,
        time_sig_den=4,
        channels=[{"name": "Keys", "kind": "generator", "plugin": "3x Osc"}],
        patterns=[
            {"index": 1, "name": "P1", "notes": [{"channel": 0, "midi": 60, "position_ticks": 0, "length_ticks": 96}]}
        ],
        sections=[
            {"name": "Intro", "bars": 1, "patterns": [1]},
            {"name": "Waltz", "bars": 1, "numerator": 3, "denominator": 4, "patterns": [1]},
            {"name": "Return", "bars": 1, "time_sig_num": 4, "time_sig_den": 4, "patterns": [1]},
        ],
        auto_graft_factory=False,
        dry_run=False,
    )

    insp = flp_parser.inspect_flp(out)
    clips = sorted(insp["arrangements"][0]["clips"], key=lambda c: c["position_ticks"])
    # Bar 1 (4/4): tick 0 len 384; Bar 2 (3/4): tick 384 len 288; Bar 3 (4/4): tick 672 (NOT 768!) len 384.
    assert [(c["position_ticks"], c["length_ticks"]) for c in clips] == [
        (0, 384),
        (384, 288),
        (672, 384),
    ]
    markers = sorted(insp["arrangements"][0]["markers"], key=lambda m: m["position_ticks"])
    assert [(m["name"], m["position_ticks"]) for m in markers] == [
        ("Intro", 0),
        ("Waltz", 384),
        ("Return", 672),
    ]


# ---------------------------------------------------------------------------
# 13. [L1-24] Cloned clip records clear bit 0x2000 unless muted=True
# ---------------------------------------------------------------------------

def test_l1_24_cloned_clips_clear_muted_flag_unless_requested(tmp_path: Path) -> None:
    src = _build_simple_flp(tmp_path / "muted_template_src.flp")
    raw = src.read_bytes()
    events = list(flp_parser._iter_raw_events(memoryview(raw)[22:]))

    # Mutate the sole ev 233 template clip so bit 0x2000 (muted) is set.
    mutated_body = bytearray()
    for k, p, raw_ev in events:
        if k == 233:
            rec = bytearray(p)
            flags = struct.unpack_from("<H", rec, 18)[0]
            struct.pack_into("<H", rec, 18, flags | 0x2000)
            mutated_body.extend(_encode_event(233, bytes(rec)))
        else:
            mutated_body.extend(bytes(raw_ev))

    muted_src = tmp_path / "muted_only.flp"
    muted_src.write_bytes(_repack_flp(raw, bytes(mutated_body)))
    assert flp_parser.inspect_flp(muted_src)["arrangements"][0]["clips"][0].get("muted") is True

    # Place one unmuted clip and one explicitly muted clip cloned from that muted template.
    dst = tmp_path / "cloned_clips.flp"
    flp_writer.arrange_flp(
        muted_src,
        dst,
        placements=[
            {"pattern": 1, "track": 2, "position_ticks": 384, "length_ticks": 384},
            {"pattern": 1, "track": 3, "position_ticks": 768, "length_ticks": 384, "muted": True},
        ],
        overwrite=False,
        dry_run=False,
    )

    clips = flp_parser.inspect_flp(dst)["arrangements"][0]["clips"]
    by_track = {c["track"]: c for c in clips}
    assert by_track[1].get("muted") is True   # original template clip preserved
    assert not by_track[2].get("muted")       # newly cloned clip MUST clear 0x2000!
    assert by_track[3].get("muted") is True   # explicitly muted=True sets 0x2000!


# ---------------------------------------------------------------------------
# 14. [L1-25] replace_clips=True clears ALL ev 233 blocks of selected arrangement
# ---------------------------------------------------------------------------

def test_l1_25_replace_clips_clears_all_ev233_blocks_in_arrangement(tmp_path: Path) -> None:
    src = _build_simple_flp(
        tmp_path / "multi_ev233_src.flp",
        placements=[
            {"pattern": 1, "track": 1, "position_ticks": 0, "length_ticks": 384},
            {"pattern": 1, "track": 2, "position_ticks": 384, "length_ticks": 384},
        ],
    )
    raw = src.read_bytes()
    events = list(flp_parser._iter_raw_events(memoryview(raw)[22:]))
    ev233_raw = next(bytes(p) for k, p, _ in events if k == 233)
    stride = len(ev233_raw) // 2
    clip_a = ev233_raw[:stride]
    clip_b = ev233_raw[stride:]

    # Split Arrangement 0 into TWO separate ev 233 blocks AND add Arrangement 1 with clip_b.
    body = bytearray()
    injected_arr1 = False
    for k, _p, raw_ev in events:
        if k == 233:
            body.extend(_encode_event(233, clip_a))
            body.extend(_encode_event(233, clip_b))
            continue
        if k == 236 and not injected_arr1:
            body.extend(_encode_event(99, 1))
            body.extend(_encode_event(233, clip_b))
            injected_arr1 = True
        body.extend(bytes(raw_ev))

    multi_flp = tmp_path / "multi_ev233.flp"
    multi_flp.write_bytes(_repack_flp(raw, bytes(body)))
    insp_before = flp_parser.inspect_flp(multi_flp)
    assert len(insp_before["arrangements"][0]["clips"]) == 2
    assert len(insp_before["arrangements"][1]["clips"]) == 1

    # replace_clips=True on arrangement 0 must replace BOTH ev 233 blocks in arrangement 0, leaving arrangement 1 intact.
    dst = tmp_path / "replaced_multi_ev233.flp"
    flp_writer.arrange_flp(
        multi_flp,
        dst,
        arrangement_index=0,
        placements=[{"pattern": 1, "track": 5, "position_ticks": 768, "length_ticks": 384}],
        replace_clips=True,
        overwrite=False,
        dry_run=False,
    )
    insp_after = flp_parser.inspect_flp(dst)
    assert len(insp_after["arrangements"][0]["clips"]) == 1
    assert insp_after["arrangements"][0]["clips"][0]["track"] == 5
    assert insp_after["arrangements"][0]["clips"][0]["position_ticks"] == 768
    # Arrangement 1 must still have its clip untouched.
    assert len(insp_after["arrangements"][1]["clips"]) == 1
    assert insp_after["arrangements"][1]["clips"][0]["track"] == 2


# ---------------------------------------------------------------------------
# 15. [L1-26] Validate notes[].channel and placements[].pattern bounds
# ---------------------------------------------------------------------------

def test_l1_26_validates_note_channel_and_placement_pattern_bounds(tmp_path: Path) -> None:
    # Fresh build: notes[].channel >= final_channel_count -> ValueError
    with pytest.raises(ValueError, match="channel"):
        flp_builder.build_flp(
            tmp_path / "bad_note_ch.flp",
            channels=[{"name": "OnlyCh0", "kind": "generator", "plugin": "3x Osc"}],
            patterns=[
                {
                    "index": 1,
                    "name": "BadCh",
                    "notes": [{"channel": 3, "midi": 60, "position_ticks": 0, "length_ticks": 96}],
                }
            ],
            auto_graft_factory=False,
            dry_run=False,
        )

    # Fresh build: placements[].pattern not in final patterns -> ValueError
    with pytest.raises(ValueError, match="pattern"):
        flp_builder.build_flp(
            tmp_path / "bad_pl_pat.flp",
            channels=[{"name": "Ch0", "kind": "generator", "plugin": "3x Osc"}],
            patterns=[
                {"index": 1, "name": "P1", "notes": [{"channel": 0, "midi": 60, "position_ticks": 0, "length_ticks": 96}]}
            ],
            placements=[{"pattern": 99, "track": 1, "position_ticks": 0, "length_ticks": 384}],
            auto_graft_factory=False,
            dry_run=False,
        )

    # Enrich build & arrange_flp: out-of-range channel / missing pattern -> ValueError
    src = _build_simple_flp(tmp_path / "bounds_src.flp")
    with pytest.raises(ValueError, match="channel"):
        flp_builder.build_flp(
            tmp_path / "enrich_bad_ch.flp",
            source_path=src,
            patterns=[
                {"index": 2, "name": "P2", "notes": [{"channel": 5, "midi": 60, "position_ticks": 0, "length_ticks": 96}]}
            ],
            auto_graft_factory=False,
            dry_run=False,
        )
    with pytest.raises(ValueError, match="pattern"):
        flp_writer.arrange_flp(
            src,
            tmp_path / "arr_bad_pat.flp",
            placements=[{"pattern": 77, "track": 2, "position_ticks": 0, "length_ticks": 384}],
            overwrite=False,
            dry_run=False,
        )


# ---------------------------------------------------------------------------
# 16. [L1-14 / L1-38] MIDI-to-FLP insert bounds (no Current), enrichment mixer_tracks, exhausted preflight
# ---------------------------------------------------------------------------

def test_l1_14_midi_to_flp_excludes_current_track_and_applies_enrichment_mixer_tracks(tmp_path: Path) -> None:
    # Default 16-insert FL 26 project: Master (0) + inserts 1..16 + hidden Current (17) = 18 tracks.
    # Occupy insert 15 so only insert 16 is free (insert 17 is hidden Current and MUST NEVER be allocated!).
    src = _build_simple_flp(
        tmp_path / "sixteen_inserts.flp",
        mixer_tracks={"15": "Occupied Bus 15"},
    )
    insp_src = flp_parser.inspect_flp(src)
    assert len(insp_src["mixer_tracks"]) == 18  # 0..16 + Current(17)

    mid = tmp_path / "three_voices.mid"
    mid.write_bytes(_make_smf_tracks([
        ("Violin Lead", 0, 40, [(0, 72, 480)]),
        ("Cello Bass", 1, 42, [(0, 48, 480)]),
        ("French Horn", 2, 60, [(0, 60, 480)]),
    ]))

    out = tmp_path / "enriched_16.flp"
    res = midi_to_flp.compile_midi_to_flp(
        mid,
        out,
        source_path=src,
        auto_graft_factory=False,
        overwrite=False,
        dry_run=False,
    )
    assert res["ok"] is True
    # Only insert 16 fits; 17 (Current) and 18 MUST NOT be allocated!
    assert [c["mixer_track"] for c in res["channels"]] == [16, None, None]

    # Verify insert 16 received BOTH its custom name (ev 204) AND headroom volume (ev 225) in the enriched FLP!
    insp_out = flp_parser.inspect_flp(out)
    mt16 = next(mt for mt in insp_out["mixer_tracks"] if mt["index"] == 16)
    assert mt16["name"] == "Violin Lead"
    mt17 = next(mt for mt in insp_out["mixer_tracks"] if mt["index"] == 17)
    assert mt17["name"] != "Cello Bass"

    # Check ev 225 contains the headroom volume record for insert 16 (approx -6 dB -> ~0.625, not unity 0.8)
    raw_out = out.read_bytes()
    ev225 = next((bytes(p) for k, p, _ in flp_parser._iter_raw_events(memoryview(raw_out)[22:]) if k == 225), b"")
    assert ev225, "Expected ev 225 headroom volume records to be applied during enrichment"
    vol_found = None
    for pos in range(0, len(ev225), 12):
        _z, pid, val = struct.unpack_from("<III", ev225, pos)
        offset = pid & 0xFFFF
        item = (pid >> 16) & 0xFFFF
        # Modern base 0x7000 or legacy 0x2000; slot 0 track 16 -> (item - base) >> 6 == 16
        for base in (0x7000, 0x2000):
            if base <= item < base + 0x8000 and ((item - base) & 0x3F) == 0 and ((item - base) >> 6) == 16:
                if offset == 0x1FC0:
                    vol_found = val / 16000.0
    assert vol_found is not None and 0.4 < vol_found < 0.78


def test_l1_38_midi_to_flp_preflights_exhausted_lanes_and_enumerates_omitted_voices(tmp_path: Path) -> None:
    mid4 = tmp_path / "four_voices.mid"
    mid4.write_bytes(_make_smf_tracks([
        ("Voice One", 0, 0, [(0, 60, 480)]),
        ("Voice Two", 1, 33, [(0, 48, 480)]),
        ("Voice Three", 2, 48, [(0, 64, 480)]),
        ("Voice Four", 3, 81, [(0, 72, 480)]),
    ]))

    # 16a. Zero playlist lanes available (lane 500 occupied) -> ValueError BEFORE writing output!
    src_no_lanes = _build_simple_flp(
        tmp_path / "full_lanes.flp",
        track_names={"500": "Last Lane"},
    )
    out_none = tmp_path / "should_not_exist_lanes.flp"
    with pytest.raises(ValueError, match="Playlist lanes"):
        midi_to_flp.compile_midi_to_flp(
            mid4,
            out_none,
            source_path=src_no_lanes,
            auto_graft_factory=False,
            overwrite=False,
            dry_run=False,
        )
    assert not out_none.exists()

    # 16b. Zero patterns available (pattern 999 occupied) -> ValueError BEFORE writing output!
    src_no_pats = _build_simple_flp(
        tmp_path / "full_pats.flp",
        patterns=[{"index": 999, "name": "LastPat", "notes": [{"channel": 0, "midi": 60, "position_ticks": 0, "length_ticks": 96}]}],
        placements=[{"pattern": 999, "track": 1, "position_ticks": 0, "length_ticks": 384}],
    )
    out_no_pats = tmp_path / "should_not_exist_pats.flp"
    with pytest.raises(ValueError, match="999"):
        midi_to_flp.compile_midi_to_flp(
            mid4,
            out_no_pats,
            source_path=src_no_pats,
            auto_graft_factory=False,
            overwrite=False,
            dry_run=False,
        )
    assert not out_no_pats.exists()

    # 16c. Partial capacity (lane 498 occupied -> 2 lanes free for 4 voices) -> enumerates ALL omitted voices!
    src_partial = _build_simple_flp(
        tmp_path / "partial_lanes.flp",
        track_names={"498": "Almost Full"},
    )
    out_partial = tmp_path / "partial_out.flp"
    res = midi_to_flp.compile_midi_to_flp(
        mid4,
        out_partial,
        source_path=src_partial,
        auto_graft_factory=False,
        overwrite=False,
        dry_run=False,
    )
    assert res["ok"] is True
    assert [c["name"] for c in res["channels"]] == ["Voice One", "Voice Two"]
    omitted_names = [v["name"] for v in res["omitted_voices"]]
    assert omitted_names == ["Voice Three", "Voice Four"]
    assert any("Voice Three" in w for w in res["warnings"])
    assert any("Voice Four" in w for w in res["warnings"])


# ---------------------------------------------------------------------------
# 17. [L1-10 P0] Song Arranger marker protection
# ---------------------------------------------------------------------------

def test_l1_10_strip_stale_loop_marker_preserves_time_signature_and_typed_markers(tmp_path: Path) -> None:
    # 17a. Untyped bar-1 "Loop" marker (action_flags=0, only ev 205) IS stripped.
    untyped_flp = _build_simple_flp(
        tmp_path / "untyped_loop.flp",
        markers=[
            {"name": "Loop", "position_ticks": 0},
            {"name": "Drop", "position_ticks": 384},
        ],
    )
    stripped_untyped = song_arranger._strip_stale_loop_marker(untyped_flp.read_bytes())
    names_untyped = [m["name"] for m in flp_parser._inspect(stripped_untyped)["arrangements"][0]["markers"]]
    assert "Loop" not in names_untyped
    assert "Drop" in names_untyped

    # 17b. Bar-1 "Loop" marker carrying time-signature events (ev 33 / ev 34 / action flag 0x08) MUST NEVER be stripped!
    ts_loop_flp = _build_simple_flp(
        tmp_path / "ts_loop.flp",
        markers=[
            {"name": "Loop", "position_ticks": 0, "numerator": 7, "denominator": 8},
            {"name": "Drop", "position_ticks": 384},
        ],
    )
    stripped_ts = song_arranger._strip_stale_loop_marker(ts_loop_flp.read_bytes())
    markers_ts = flp_parser._inspect(stripped_ts)["arrangements"][0]["markers"]
    loop_ts = [m for m in markers_ts if m.get("name") == "Loop"]
    assert len(loop_ts) == 1
    assert (loop_ts[0]["numerator"], loop_ts[0]["denominator"]) == (7, 8)

    # 17c. Bar-1 "Loop" marker with non-zero action flag (e.g. Song Loop 0x01 or Pause 0x04) MUST NOT be stripped!
    raw_u = untyped_flp.read_bytes()
    events_u = list(flp_parser._iter_raw_events(memoryview(raw_u)[22:]))
    typed_body = bytearray()
    mutated_marker = False
    for k, p, raw_ev in events_u:
        if k == 148 and int.from_bytes(p, "little") == 0x00000000:
            # Set non-zero action flag (0x01 in top byte: 0x01000000 = Song Loop action)
            typed_body.extend(_encode_event(148, 0x01000000))
            mutated_marker = True
        else:
            typed_body.extend(bytes(raw_ev))
    assert mutated_marker is True
    typed_bytes = _repack_flp(raw_u, bytes(typed_body))
    stripped_typed = song_arranger._strip_stale_loop_marker(typed_bytes)
    names_typed = [m["name"] for m in flp_parser._inspect(stripped_typed)["arrangements"][0]["markers"]]
    assert "Loop" in names_typed


# ---------------------------------------------------------------------------
# 18. [L3 P1-2/P1-3] Song Arranger corrupt WAV & NaN/Inf WAV safety
# ---------------------------------------------------------------------------

def test_l3_song_arranger_rejects_corrupt_and_nonfinite_wav(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # 18a. Corrupt / truncated WAV must raise a clear ValueError (even when falling through to wave.open)
    corrupt_wav = tmp_path / "corrupt.wav"
    corrupt_wav.write_bytes(b"RIFF\x10\x00\x00\x00WAVEfmt ")

    # Force wave.open path by making soundfile/audio_analysis raise to ensure wave.Error/EOFError -> ValueError!
    from fl_studio_mcp import audio_analysis

    monkeypatch.setattr(audio_analysis, "load_audio", lambda *_a, **_kw: (_ for _ in ()).throw(RuntimeError("no librosa")))
    import soundfile as sf

    monkeypatch.setattr(sf, "read", lambda *_a, **_kw: (_ for _ in ()).throw(RuntimeError("no sf")))

    with pytest.raises(ValueError, match="Corrupt or unreadable WAV|WAVE"):
        song_arranger._load_mono_audio(corrupt_wav)

    # 18b. Non-finite (NaN / Inf) samples MUST raise ValueError("Audio contains non-finite (NaN/Inf) samples")
    nan_wav = tmp_path / "nan_audio.wav"
    # Create a valid dummy file on disk; return NaN array from audio_analysis.load_audio
    with wave.open(str(nan_wav), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(22050)
        wf.writeframes(b"\x00\x00" * 100)

    monkeypatch.setattr(
        audio_analysis,
        "load_audio",
        lambda *_a, **_kw: (np.array([0.0, float("nan"), 0.5], dtype=np.float32), 22050),
    )
    with pytest.raises(ValueError, match=r"Audio contains non-finite \(NaN/Inf\) samples"):
        song_arranger._load_mono_audio(nan_wav)

    monkeypatch.setattr(
        audio_analysis,
        "load_audio",
        lambda *_a, **_kw: (np.array([0.0, float("inf"), -0.5], dtype=np.float32), 22050),
    )
    with pytest.raises(ValueError, match=r"Audio contains non-finite \(NaN/Inf\) samples"):
        song_arranger._load_mono_audio(nan_wav)


# ---------------------------------------------------------------------------
# 19. [L1-41 P2] Modern .fsc corruption detection
# ---------------------------------------------------------------------------

def test_l1_41_modern_fsc_rejects_truncated_20_byte_payload_while_legacy_works(tmp_path: Path) -> None:
    # Build a valid 20-byte legacy note record (<IHHIBBBBBBBB: tick, flags, ch, len, key, fine, u1, mch, pan, vel, modx, mody)
    legacy_20 = struct.pack("<IHHIBBBBBBBB", 0, 0x4000, 0, 96, 60, 120, 0, 0, 64, 100, 128, 128)
    assert len(legacy_20) == 20

    # 19a. Modern FL 24+ .fsc carrying a truncated 20-byte ev 224 payload MUST raise ValueError (NOT silently decode!)
    modern_corrupt = _make_fsc_bytes([
        (199, b"24.1.0.4225\x00"),
        (224, legacy_20),
    ])
    modern_path = tmp_path / "modern_truncated.fsc"
    modern_path.write_bytes(modern_corrupt)

    with pytest.raises(ValueError, match="Corrupt modern score|24-byte"):
        fsc_scores.decode_score_notes(legacy_20, ppq=96, fl_version="24.1.0.4225")
    with pytest.raises(ValueError, match="Corrupt modern score|24-byte"):
        fsc_scores._parse_fsc_bytes(modern_corrupt)
    res_modern = fsc_scores.read_fsc(modern_path)
    assert res_modern["ok"] is False
    assert "Corrupt modern score" in res_modern["error"]

    # 19b. Headerless .fsc with modern event 159 and 20-byte ev 224 MUST also be rejected as corrupt!
    modern_ev_corrupt = _make_fsc_bytes([
        (159, 4),
        (224, legacy_20),
    ])
    with pytest.raises(ValueError, match="Corrupt modern score|24-byte"):
        fsc_scores._parse_fsc_bytes(modern_ev_corrupt)

    # 19c. Valid legacy FL 4.x .fsc with 20-byte ev 224 still decodes cleanly!
    legacy_fsc = _make_fsc_bytes([
        (199, b"4.5.2\x00"),
        (224, legacy_20),
    ])
    legacy_path = tmp_path / "legacy_valid.fsc"
    legacy_path.write_bytes(legacy_fsc)
    res_legacy = fsc_scores.read_fsc(legacy_path)
    assert res_legacy["ok"] is True
    assert res_legacy["note_count"] == 1
    assert res_legacy["notes"][0]["midi"] == 60
    assert math.isclose(res_legacy["notes"][0]["length_ticks"], 96)
