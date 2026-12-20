"""Regression tests for R1 & R3 findings across FLP, Arranger, MIDI-to-FLP, macOS AX, and Bridge."""

from __future__ import annotations

import importlib.util
import struct
import threading
from pathlib import Path
from subprocess import CompletedProcess
from types import SimpleNamespace

import pytest

from fl_studio_mcp import (
    fl_windows,
    flp_automation,
    flp_builder,
    flp_parser,
    flp_routing,
    flp_writer,
    midi_io,
    midi_to_flp,
    song_arranger,
)
from fl_studio_mcp.flp_transaction import FlpTransactionManager
from fl_studio_mcp.tools.project import get_tx_manager

_BRIDGE_PATH = Path(__file__).resolve().parents[1] / "fl_bridge" / "device_FLStudioMCP.py"


def _load_bridge():
    spec = importlib.util.spec_from_file_location("device_FLStudioMCP_r1r3", _BRIDGE_PATH)
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _ev(key: int, val: bytes | int) -> bytes:
    return flp_writer._encode_event(key, val)


def _u16(text: str) -> bytes:
    return flp_writer._encode_string(text, True)


def _wrap_flp(body: bytes, *, channels: int = 1, ppq: int = 96) -> bytes:
    return b"FLhd" + struct.pack("<IHHH", 6, 0, channels, ppq) + b"FLdt" + struct.pack("<I", len(body)) + body


def _make_smf_tracks(tracks: list[tuple[str, int, int | None, list[tuple[int, int, int]]]], *, ppq: int = 480) -> bytes:
    vlq = midi_io._vlq
    eot = b"\x00\xff\x2f\x00"

    def chunk(tag: bytes, data: bytes) -> bytes:
        return struct.pack(">4sI", tag, len(data)) + data

    built_tracks: list[bytes] = []
    for name, ch, prog, notes in tracks:
        buf = bytearray()
        if name:
            raw = name.encode("utf-8")
            buf += b"\x00\xff\x03" + vlq(len(raw)) + raw
        if prog is not None:
            buf += bytes((0x00, 0xC0 | ch, prog))
        for delta, pitch, dur in notes:
            buf += vlq(delta) + bytes((0x90 | ch, pitch, 100))
            buf += vlq(dur) + bytes((0x80 | ch, pitch, 0))
        buf += eot
        built_tracks.append(bytes(buf))
    header = struct.pack(">HHH", 1, len(built_tracks), ppq)
    return chunk(b"MThd", header) + b"".join(chunk(b"MTrk", t) for t in built_tracks)


@pytest.fixture(autouse=True)
def _clean_txs():
    mgr = get_tx_manager()
    before = {t["tx_id"] for t in mgr.pending()}
    yield
    for t in mgr.pending():
        if t["tx_id"] not in before:
            try:
                mgr.abort(t["tx_id"])
            except ValueError:
                pass


# ---------------------------------------------------------------------------
# 1. [R1-C1 CRITICAL] song_arranger preserves Audio Clips, automation, non-source clips & track names
# ---------------------------------------------------------------------------


def test_r1_c1_song_arranger_preserves_lead_vox_audio_clip_and_user_lanes(tmp_path: Path):
    proj = tmp_path / "with_vox.flp"
    vox_wav = tmp_path / "lead_vox.wav"
    vox_wav.write_bytes(b"RIFF\x24\x00\x00\x00WAVEfmt ")

    kick_notes = [
        {"channel": 0, "midi": 60, "start_bar": b + off, "length_bars": 0.125, "velocity": 0.92}
        for b in range(4) for off in (0.0, 0.25, 0.5, 0.75)
    ]
    bass_notes = [
        {"channel": 1, "midi": 36, "start_bar": float(b), "length_bars": 0.5, "velocity": 0.88}
        for b in range(4)
    ]
    lead_notes = [
        {"channel": 2, "midi": 69, "start_bar": b + 0.5, "length_bars": 0.25, "velocity": 0.84}
        for b in range(4)
    ]

    flp_builder.build_flp(
        proj,
        tempo=128.0,
        ppq=96,
        title="Vocal Sketch",
        channels=[
            {"name": "Kick", "kind": "sampler", "mixer_track": 1},
            {"name": "808 Bass", "kind": "generator", "plugin": "3x Osc", "mixer_track": 2},
            {"name": "Lead Synth", "kind": "generator", "plugin": "FLEX", "mixer_track": 3},
            {"name": "Lead Vox", "kind": "audio_clip", "sample_path": str(vox_wav), "mixer_track": 4},
            {
                "name": "User Filter Auto",
                "kind": "automation_clip",
                "points": [{"bar": 0, "value": 0.2}, {"bar": 4, "value": 0.9}],
            },
        ],
        patterns=[
            {"index": 1, "name": "Sketch Loop", "notes": kick_notes + bass_notes + lead_notes},
            {"index": 2, "name": "Manual Intro Cue", "notes": []},
        ],
        placements=[
            {"pattern": 1, "track": 1, "start_bar": 1.0, "length_bars": 4.0},
            {"pattern": 2, "track": 4, "start_bar": 1.0, "length_bars": 2.0},
            {"channel": 3, "track": 5, "start_bar": 5.0, "length_bars": 8.0},
            {"channel": 4, "track": 6, "start_bar": 1.0, "length_bars": 4.0},
        ],
        track_names={
            "4": "Manual Intro",
            "5": "Lead Vox",
            "6": "User Automation",
            "7": "User Notes",
        },
        dry_run=False,
    )

    before = flp_parser.inspect_flp(proj)
    before_vox_clips = [c for c in before["arrangements"][0]["clips"] if c.get("channel") == 3]
    assert before_vox_clips == [
        {"track": 5, "position_ticks": 4 * 384, "length_ticks": 8 * 384, "kind": "channel", "channel": 3}
    ]

    res = song_arranger.arrange_song_from_blueprint(
        proj,
        blueprint={
            "sections": [
                {"name": "Intro", "bars": 4, "density": 0.5, "energy_target": 0.4, "active_roles": ["lead"]},
                {"name": "Drop", "bars": 8, "density": 1.0, "energy_target": 1.0, "active_roles": ["kick", "bass", "lead"], "transition_in": "fill"},
            ]
        },
        include_fills=True,
        include_transitions=False,
        include_automation=True,
        commit=True,
        reopen=False,
    )
    assert res["ok"] is True and res["committed"] is True

    after = flp_parser.inspect_flp(proj)
    assert after["ok"] is True and not after["warnings"]
    arr0 = after["arrangements"][0]
    clips = arr0["clips"]

    # Audio Clip ("Lead Vox") on track 5 survived 100% intact!
    vox_clips = [c for c in clips if c.get("kind") == "channel" and c.get("channel") == 3]
    assert vox_clips == before_vox_clips

    # Existing user Automation Clip on track 6 survived 100% intact!
    user_auto_clips = [c for c in clips if c.get("kind") == "channel" and c.get("channel") == 4]
    assert user_auto_clips == [
        {"track": 6, "position_ticks": 0, "length_ticks": 4 * 384, "kind": "channel", "channel": 4}
    ]

    # Non-source pattern clip (pattern 2 on track 4) survived 100% intact!
    manual_clips = [c for c in clips if c.get("kind") == "pattern" and c.get("pattern") == 2]
    assert manual_clips == [
        {"track": 4, "position_ticks": 0, "length_ticks": 2 * 384, "kind": "pattern", "pattern": 2}
    ]

    # Source sketch pattern 1 clip was replaced (not left clashing on track 1), while pattern 1 notes survived!
    assert not any(c.get("pattern") == 1 for c in clips)
    pats_by_idx = {p["index"]: p for p in after["patterns"]}
    assert pats_by_idx[1]["note_count"] == len(kick_notes) + len(bass_notes) + len(lead_notes)

    # All user track names survived 100% intact, and new arranged lanes start strictly past track 7!
    tracks_by_idx = {t["index"]: t["name"] for t in arr0["tracks"]}
    assert tracks_by_idx[4] == "Manual Intro"
    assert tracks_by_idx[5] == "Lead Vox"
    assert tracks_by_idx[6] == "User Automation"
    assert tracks_by_idx[7] == "User Notes"

    new_arranged_clips = [c for c in clips if c.get("pattern", 0) >= 3]
    assert new_arranged_clips
    assert all(c["track"] >= 8 for c in new_arranged_clips)


# ---------------------------------------------------------------------------
# 2. [R1-M3] flp_parser time_signature (ev 17/18/35) & song_arranger meter scaling
# ---------------------------------------------------------------------------


def test_r1_m3_flp_parser_parses_time_signature_events_17_18_35(tmp_path: Path):
    # Modern FL 20+ time signature mode (ev 35 == 1): 7/8
    f_modern = tmp_path / "modern_7_8.flp"
    flp_builder.build_flp(f_modern, beats_per_bar=None, time_sig_num=7, time_sig_den=8, dry_run=False)
    info_m = flp_parser.inspect_flp(f_modern)
    assert info_m["ok"] is True
    assert info_m["time_signature"] == {"numerator": 7, "denominator": 8}

    # Legacy bar/beat mode (ev 35 absent): 6 beats/bar, 2 steps/beat -> 6/8
    body_leg = _ev(199, b"12.3.0\0") + _ev(17, 6) + _ev(18, 2) + _ev(64, 0) + _ev(203, _u16("Kick"))
    f_leg = tmp_path / "legacy_6_8.flp"
    f_leg.write_bytes(_wrap_flp(body_leg, channels=1, ppq=96))
    info_leg = flp_parser.inspect_flp(f_leg)
    assert info_leg["ok"] is True
    assert info_leg["time_signature"] == {"numerator": 6, "denominator": 8}

    # Legacy bar/beat mode (ev 35 == 0): 8 beats/bar, 4 steps/beat -> 8/4
    body_84 = _ev(199, b"20.8.0\0") + _ev(17, 8) + _ev(18, 4) + _ev(35, 0) + _ev(64, 0)
    f_84 = tmp_path / "legacy_8_4.flp"
    f_84.write_bytes(_wrap_flp(body_84, channels=1, ppq=96))
    assert flp_parser.inspect_flp(f_84)["time_signature"] == {"numerator": 8, "denominator": 4}

    # Missing ev 17/18 -> time_signature is None (existing keys untouched)
    body_none = _ev(199, b"26.1.0\0") + _ev(64, 0)
    f_none = tmp_path / "no_ts.flp"
    f_none.write_bytes(_wrap_flp(body_none, channels=1, ppq=96))
    info_none = flp_parser.inspect_flp(f_none)
    assert info_none["ok"] is True
    assert info_none["time_signature"] is None


def test_r1_m3_song_arranger_auto_derives_beats_per_bar_and_scales_metrical_priority(tmp_path: Path):
    proj = tmp_path / "waltz_3_4.flp"
    # 3/4 project at PPQ 96 -> 288 ticks per bar.
    notes = [
        {"channel": 0, "midi": 60, "position_ticks": t, "length_ticks": 24, "velocity": 0.85}
        for t in (0, 48, 96, 144, 192, 240)
    ]
    flp_builder.build_flp(
        proj,
        tempo=120.0,
        ppq=96,
        beats_per_bar=None,
        time_sig_num=3,
        time_sig_den=4,
        channels=[{"name": "Snare", "kind": "sampler", "mixer_track": 1}],
        patterns=[{"index": 1, "name": "Waltz", "notes": notes}],
        placements=[{"pattern": 1, "track": 1, "position_ticks": 0, "length_ticks": 288}],
        dry_run=False,
    )

    # Omit beats_per_bar -> automatically derives 3.0 from project's 3/4 header!
    res = song_arranger.arrange_song_from_blueprint(
        proj,
        blueprint={
            "sections": [
                {"name": "A", "bars": 4, "density": 0.5, "energy_target": 0.5, "active_roles": ["snare"]},
                {"name": "B", "bars": 4, "density": 1.0, "energy_target": 1.0, "active_roles": ["snare"]},
            ]
        },
        include_fills=False,
        include_transitions=False,
        include_automation=False,
        commit=True,
    )
    assert res["ok"] is True and res["committed"] is True
    assert res["blueprint"]["beats_per_bar"] == pytest.approx(3.0)

    after = flp_parser.inspect_flp(proj)
    markers = after["arrangements"][0]["markers"]
    # Section B starts at bar 5 -> 4 bars * 288 ticks/bar = 1152 ticks (NOT 4 * 384 = 1536!).
    assert markers == [
        {"position_ticks": 0, "name": "A"},
        {"position_ticks": 4 * 288, "name": "B"},
    ]

    # _metrical_priority in 3/4: beat 1 (0), beat 2 (96), beat 3 (192) all outrank offbeat 144 ("and of 2")!
    p_b1 = song_arranger._metrical_priority(0, 288.0, "chords", beats_per_bar=3.0)
    p_b2 = song_arranger._metrical_priority(96, 288.0, "chords", beats_per_bar=3.0)
    p_b3 = song_arranger._metrical_priority(192, 288.0, "chords", beats_per_bar=3.0)
    p_and2 = song_arranger._metrical_priority(144, 288.0, "chords", beats_per_bar=3.0)
    assert p_b1 == 1.0
    assert p_b2 > p_and2 and p_b3 > p_and2
    # Snare backbeat in 3/4 anchors on beat 2 (96 ticks), not 0.25*288 = 72 ticks!
    assert song_arranger._metrical_priority(96, 288.0, "snare", beats_per_bar=3.0) == pytest.approx(0.98)
    # 7/8 (3.5 quarters/bar, 336 ticks/bar): downbeat > half-bar eighth (192) > off-eighth (144) > 16th (24)
    assert song_arranger._metrical_priority(0, 336.0, "lead", beats_per_bar=3.5) == 1.0
    assert song_arranger._metrical_priority(192, 336.0, "lead", beats_per_bar=3.5) == pytest.approx(0.85)
    assert song_arranger._metrical_priority(144, 336.0, "lead", beats_per_bar=3.5) == pytest.approx(0.50)
    assert song_arranger._metrical_priority(24, 336.0, "lead", beats_per_bar=3.5) == pytest.approx(0.30)


# ---------------------------------------------------------------------------
# 3. [R1-M6 + R1-LOWs] song_arranger: 999 ceiling, per-duration risers, 1-bar fill,
#    master_volume <= 0.8 cap, and stepped planned_energy_curve
# ---------------------------------------------------------------------------


def test_r1_m6_song_arranger_pattern_999_ceiling_never_places_other_channel_pattern(tmp_path: Path):
    proj = tmp_path / "near_999.flp"
    flp_builder.build_flp(
        proj,
        tempo=128.0,
        channels=[
            {"name": "Kick", "kind": "sampler", "mixer_track": 1},
            {"name": "Lead", "kind": "generator", "plugin": "3x Osc", "mixer_track": 2},
        ],
        patterns=[
            {
                "index": 998,
                "name": "Existing 998",
                "notes": [
                    {"channel": 0, "midi": 60, "start_bar": 0.0, "length_bars": 0.25},
                    {"channel": 1, "midi": 72, "start_bar": 0.0, "length_bars": 0.5},
                ],
            }
        ],
        dry_run=False,
    )

    res = song_arranger.arrange_song_from_blueprint(
        proj,
        blueprint={
            "sections": [
                {"name": "A", "bars": 4, "density": 1.0, "energy_target": 1.0, "active_roles": ["kick", "lead"]},
                {"name": "B", "bars": 4, "density": 0.6, "energy_target": 0.6, "active_roles": ["kick", "lead"]},
            ]
        },
        include_fills=False,
        include_transitions=False,
        include_automation=False,
        commit=True,
    )
    assert res["ok"] is True and res["committed"] is True
    ceiling_warnings = [w for w in res["warnings"] if "999" in w]
    assert len(ceiling_warnings) == 1

    # Pattern 999 belongs to Kick (lane 1); it must NEVER be placed on Lead's lane (lane 2)!
    after = flp_parser.inspect_flp(proj)
    clips = after["arrangements"][0]["clips"]
    pat_999_tracks = {c["track"] for c in clips if c.get("pattern") == 999}
    assert pat_999_tracks == {1}

    # Starting ALREADY at pattern 999 -> skips placements, emits 1 warning, never places pattern 999!
    proj_full = tmp_path / "full_999.flp"
    flp_builder.build_flp(
        proj_full,
        tempo=128.0,
        channels=[{"name": "Kick", "kind": "sampler", "mixer_track": 1}],
        patterns=[{"index": 999, "name": "Existing 999", "notes": [{"channel": 0, "midi": 60, "start_bar": 0.0, "length_bars": 0.25}]}],
        dry_run=False,
    )
    res_full = song_arranger.arrange_song_from_blueprint(
        proj_full,
        blueprint={"sections": [{"name": "A", "bars": 4, "active_roles": ["kick"]}, {"name": "B", "bars": 4, "active_roles": ["kick"]}]},
        include_fills=False,
        include_transitions=False,
        include_automation=False,
        commit=True,
    )
    assert res_full["summary"]["new_patterns"] == 0
    assert len([w for w in res_full["warnings"] if "999" in w]) == 1
    assert flp_parser.inspect_flp(proj_full)["arrangements"][0]["clips"] == []


def test_r1_low_per_duration_risers_1bar_fill_master_cap_and_stepped_curve(tmp_path: Path):
    # 1) Single-drum-channel project with 1-bar section before fill + 2-bar & 4-bar risers
    proj = tmp_path / "single_drum.flp"
    flp_builder.build_flp(
        proj,
        tempo=128.0,
        channels=[
            {"name": "Kick", "kind": "sampler", "mixer_track": 1},
            {"name": "Pad", "kind": "generator", "plugin": "FLEX", "mixer_track": 2},
        ],
        patterns=[
            {
                "index": 1,
                "name": "Loop",
                "notes": [
                    {"channel": 0, "midi": 60, "start_bar": 0.0, "length_bars": 0.25},
                    {"channel": 1, "midi": 64, "start_bar": 0.0, "length_bars": 1.0},
                ],
            }
        ],
        dry_run=False,
    )
    assets = tmp_path / "fx_assets"
    res = song_arranger.arrange_song_from_blueprint(
        proj,
        blueprint={
            "sections": [
                {"name": "Short Intro", "bars": 1, "density": 0.8, "energy_target": 0.5, "active_roles": ["kick", "pad"]},
                {"name": "Pre-Drop", "bars": 2, "density": 0.8, "energy_target": 0.7, "active_roles": ["kick", "pad"], "transition_in": "fill", "filter_sweep": True},
                {"name": "Drop 1", "bars": 4, "density": 1.0, "energy_target": 1.0, "active_roles": ["kick", "pad"], "transition_in": "impact"},
                {"name": "Build 2", "bars": 4, "density": 0.8, "energy_target": 0.8, "active_roles": ["pad"], "filter_sweep": True},
                {"name": "Drop 2", "bars": 4, "density": 1.0, "energy_target": 1.0, "active_roles": ["kick", "pad"], "transition_in": "impact"},
            ]
        },
        include_fills=True,
        include_transitions=True,
        include_automation=True,
        assets_dir=assets,
        commit=True,
    )
    assert res["ok"] is True and res["committed"] is True

    # Two distinct per-duration riser WAVs & Audio Clip channels (shortened by 0.25-bar drop cutout: 1.75 & 3.75 bar)!
    assert (assets / "riser_128bpm_1.75bars.wav").is_file()
    assert (assets / "riser_128bpm_3.75bars.wav").is_file()
    after = flp_parser.inspect_flp(proj)
    ch_names = {c["index"]: c["name"] for c in after["channels"]}
    assert "FX Riser (1.75 bar)" in ch_names.values()
    assert "FX Riser (3.75 bar)" in ch_names.values()

    # Verify each riser clip uses the matching duration channel!
    riser_2_ch = next(i for i, n in ch_names.items() if n == "FX Riser (1.75 bar)")
    riser_4_ch = next(i for i, n in ch_names.items() if n == "FX Riser (3.75 bar)")
    clips = after["arrangements"][0]["clips"]
    r2_clips = [c for c in clips if c.get("channel") == riser_2_ch]
    r4_clips = [c for c in clips if c.get("channel") == riser_4_ch]
    assert len(r2_clips) == 1 and r2_clips[0]["length_ticks"] == int(1.75 * 384)
    assert len(r4_clips) == 1 and r4_clips[0]["length_ticks"] == int(3.75 * 384)

    # Single-drum-channel 1-bar section before fill MUST NOT have two overlapping clips on lane 1 at tick 0!
    lane1_bar1 = [c for c in clips if c["track"] == 1 and c["position_ticks"] == 0]
    assert len(lane1_bar1) == 1

    # Stepped points in planned_energy_curve["current"]: strictly increasing bars!
    cur_pts = res["planned_energy_curve"]["current"]
    assert len(cur_pts) == 2 * 5
    bars = [p["bar"] for p in cur_pts]
    assert all(b1 > b0 for b0, b1 in zip(bars, bars[1:]))

    # 2) Empty project (master_volume fallback) caps automation curve values at <= 0.8 (0 dB unity)!
    for sweep_flag in (True, False):
        empty = tmp_path / f"empty_{sweep_flag}.flp"
        flp_builder.build_flp(empty, tempo=128.0, dry_run=False)
        res_m = song_arranger.arrange_song_from_blueprint(
            empty,
            blueprint={
                "sections": [
                    {"name": "Intro", "bars": 4, "density": 0.3, "energy_target": 0.3, "filter_sweep": sweep_flag},
                    {"name": "Drop", "bars": 4, "density": 1.0, "energy_target": 1.0, "filter_sweep": False},
                ]
            },
            include_fills=False,
            include_transitions=False,
            include_automation=True,
            commit=True,
        )
        assert res_m["committed"] is True
        raw = empty.read_bytes()
        links = flp_automation.decode_automation_links(raw)
        assert any(lk["kind"] == "master_volume" for lk in links)
        envs = flp_automation.iter_automation_envelopes(raw)
        assert envs
        for env in envs:
            dec = flp_automation.decode_automation_envelope(env["raw"])
            assert max(p["value"] for p in dec["points"]) <= 0.8 + 1e-6


# ---------------------------------------------------------------------------
# 4. [R1-M1 + R1-M2] midi_to_flp role regexes, source offsets, and insert 125 overflow
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("name", "expected"),
    [
        ("Custom Lead", "lead"),
        ("Atom Bass", "bass"),
        ("Tomorrow Strings", "strings"),
        ("Deep Pad", "pad"),
        ("Sweep Arp", "pluck"),
        ("Percussive Organ", "keys"),
        ("Bass Drum", "drums"),
        ("Synth Drum", "drums"),
        ("Floor Tom", "drums"),
        ("Toms", "drums"),
        ("Percussion", "drums"),
        ("EP", "keys"),
        ("E.P.", "keys"),
        ("EPiano", "piano"),
    ],
)
def test_r1_m1_midi_role_regex_word_boundaries(name: str, expected: str):
    assert midi_to_flp.infer_midi_track_role(name=name) == expected


def test_r1_m1_bottom_end_is_not_drums():
    assert midi_to_flp.infer_midi_track_role(name="Bottom End") != "drums"


def test_r1_m2_midi_to_flp_respects_occupied_mixer_inserts_named_lanes_and_overflow_125(tmp_path: Path):
    # Base FLP with custom-named insert 5, FX-loaded insert 8, routed bus target insert 11, and named lane 7!
    base = tmp_path / "base_occupied.flp"
    chain = {
        "slots": [{"slot": 0, "plugin": "Fruity Parametric EQ 2", "ev212": bytes(52), "ev213": b"\x01" * 16}],
        "ev225_raw": b"",
    }
    flp_builder.build_flp(
        base,
        tempo=120.0,
        channels=[{"name": "Kick", "kind": "sampler", "mixer_track": 1}],
        patterns=[{"index": 1, "name": "P1", "notes": [{"channel": 0, "midi": 60, "start_bar": 0, "length_bars": 0.25}]}],
        placements=[{"pattern": 1, "track": 1, "start_bar": 1.0, "length_bars": 1.0}],
        track_names={"7": "Vocals Lane"},
        mixer_tracks={"5": "Reverb Bus"},
        mixer_chains={"8": chain},
        mixer_routes=[{"src": 1, "dst": 11, "level": 0.4}],
        dry_run=False,
    )

    mid = tmp_path / "two.mid"
    mid.write_bytes(_make_smf_tracks([
        ("Custom Lead", 0, 81, [(0, 72, 480)]),
        ("Deep Pad", 1, 89, [(0, 60, 480)]),
    ]))
    out = tmp_path / "enriched.flp"
    res = midi_to_flp.compile_midi_to_flp(mid, out, source_path=base, dry_run=False)
    assert res["ok"] is True
    assert [c["role"] for c in res["channels"]] == ["lead", "pad"]
    assert [c["mixer_track"] for c in res["channels"]] == [12, 13]
    assert [p["track"] for p in res["placements"]] == [8, 9]

    # Overflow past real insert 125 (track 126 is hidden Current): insert 124 is named, insert 125 is free ->
    # voice 0 gets 125, voices 1 & 2 get mixer_track=None + warning, and hidden Current (126) is never allocated!
    base_full = tmp_path / "base_124.flp"
    flp_builder.build_flp(
        base_full,
        tempo=120.0,
        channels=[{"name": "Kick", "kind": "sampler", "mixer_track": 1}],
        mixer_tracks={"124": "Bus 124", "125": "Insert 125"},
        dry_run=False,
    )
    mid3 = tmp_path / "three.mid"
    mid3.write_bytes(_make_smf_tracks([
        ("Voice A", 0, 0, [(0, 60, 480)]),
        ("Voice B", 1, 33, [(0, 40, 480)]),
        ("Voice C", 2, 81, [(0, 72, 480)]),
    ]))
    out3 = tmp_path / "overflow.flp"
    res3 = midi_to_flp.compile_midi_to_flp(mid3, out3, source_path=base_full, dry_run=False)
    assert res3["ok"] is True
    assert [c["mixer_track"] for c in res3["channels"]] == [125, None, None]
    assert res3["mixer_tracks"]["125"] == "Voice A"
    assert any("125" in w for w in res3["warnings"])
    insp = flp_parser.inspect_flp(out3)
    assert [c["mixer_track"] for c in insp["channels"][1:]] == [125, 0, 0]


# ---------------------------------------------------------------------------
# 5. [R1-LOW] flp_routing trailing bytes after FLdt
# ---------------------------------------------------------------------------


def test_r1_low_flp_routing_handles_trailing_bytes_after_fldt(tmp_path: Path):
    proj = tmp_path / "route.flp"
    flp_builder.build_flp(proj, tempo=128.0, dry_run=False)
    raw_trailing = proj.read_bytes() + b"\x00\xDE\xAD\xBE\xEFtrailing"

    dec = flp_routing.decode_mixer_routing(raw_trailing)
    assert dec["track_count"] == 18
    assert dec["insert_count"] == 16

    patched = flp_routing.apply_mixer_routing(raw_trailing, [{"src": 1, "dst": 3, "sidechain": True}])
    assert patched[:4] == b"FLhd"
    assert flp_parser._inspect(patched)["ok"] is True
    after = flp_routing.decode_mixer_routing(patched)
    assert any(r["src"] == 1 and r["dst"] == 3 and r["sidechain"] for r in after["by_track"][1])


# ---------------------------------------------------------------------------
# 6. [R3-H4 + R3-M14 + R3-M15 + R3-L22 + R1-LOW] flp_writer fixes
# ---------------------------------------------------------------------------


def test_r3_h4_duplicate_section_preserves_intervening_marker_events_and_skips_overlap(tmp_path: Path):
    clip_row = flp_writer._build_pattern_clip(88, 500, pattern=1, track=1, position_ticks=0, length_ticks=384)
    ext_172 = bytes([172, 7, 1, 0, 192, 4]) + b"META"
    body = b"".join([
        _ev(199, b"26.2.0.5858\0"),
        _ev(64, 0),
        _ev(203, _u16("Kick")),
        _ev(65, 1),
        _ev(193, _u16("Pat 1")),
        _ev(99, 0),
        _ev(241, _u16("Main")),
        _ev(233, clip_row),
        # Marker 1 at bar 1 with intervening ev 149 AND FL 26 extended ev 172 before ev 205 name!
        _ev(148, 0),
        _ev(149, 0x00FF00),
        ext_172,
        _ev(205, _u16("Intro")),
        # Marker 2 at bar 5 (last marker!) also with intervening ev 149 before ev 205 name!
        _ev(148, 4 * 384),
        _ev(149, 0x0000FF),
        _ev(205, _u16("Drop")),
        _ev(242, bytes(28)),
    ])
    src = tmp_path / "markers.flp"
    src.write_bytes(_wrap_flp(body, channels=1, ppq=96))

    # 1) Non-overlapping duplicate: bar 1..3 -> bar 9. Existing markers keep exact names!
    out = tmp_path / "dup_ok.flp"
    res = flp_writer.duplicate_section(src, out, start_bar=1, end_bar=3, dest_bar=9, dry_run=False)
    assert res["ok"] is True
    assert res["markers_copied"] == 1
    assert res["markers_skipped_overlap"] == 0
    markers = flp_parser.inspect_flp(out)["arrangements"][0]["markers"]
    assert markers == [
        {"position_ticks": 0, "name": "Intro"},
        {"position_ticks": 4 * 384, "name": "Drop"},
        {"position_ticks": 8 * 384, "name": "Intro"},
    ]

    # 2) Colliding duplicate: bar 1..3 -> bar 5 (where "Drop" already sits!). Must skip colliding marker!
    out_ov = tmp_path / "dup_overlap.flp"
    res_ov = flp_writer.duplicate_section(src, out_ov, start_bar=1, end_bar=3, dest_bar=5, dry_run=False)
    assert res_ov["ok"] is True
    assert res_ov["clips_copied"] == 1
    assert res_ov["markers_copied"] == 0
    assert res_ov["markers_skipped_overlap"] == 1
    markers_ov = flp_parser.inspect_flp(out_ov)["arrangements"][0]["markers"]
    assert markers_ov == [
        {"position_ticks": 0, "name": "Intro"},
        {"position_ticks": 4 * 384, "name": "Drop"},
    ]


def test_r3_m14_scan_project_flushes_pre_fl12_mixer_slots_without_ev98(tmp_path: Path):
    def make_fl11(state_a: bytes, state_b: bytes, *, with_ev225: bool) -> bytes:
        hdr00 = struct.pack("<II", 0, 0) + bytes(44)
        hdr01 = struct.pack("<II", 0, 1) + bytes(44)
        hdr10 = struct.pack("<II", 1, 0) + bytes(44)
        parts = [
            _ev(199, b"11.0.3\0"),
            _ev(236, bytes(12)),
            _ev(201, b"Maximus\0"), _ev(212, hdr00), _ev(213, state_a),
            _ev(201, b"Fruity Delay 2\0"), _ev(212, hdr01), _ev(213, b"DELAY_A"),
            _ev(236, bytes(12)),
            _ev(201, b"Fruity Limiter\0"), _ev(212, hdr10), _ev(213, state_b),
        ]
        if with_ev225:
            parts.append(_ev(225, b""))
        return _wrap_flp(b"".join(parts), channels=0, ppq=96)

    p_a = tmp_path / "fl11_a.flp"
    p_b = tmp_path / "fl11_b.flp"
    p_a.write_bytes(make_fl11(b"MAX_1", b"LIM_1", with_ev225=False))  # flushes on ev 201, ev 236, and EOF!
    p_b.write_bytes(make_fl11(b"MAX_1", b"LIM_2", with_ev225=True))   # flushes on ev 201, ev 236, and ev 225!

    scan_a = flp_writer._scan_project(p_a.read_bytes())
    assert [s["plugin"] for s in scan_a["mixer"][0]] == ["Maximus", "Fruity Delay 2"]
    assert [s["slot"] for s in scan_a["mixer"][0]] == [0, 1]
    assert [s["plugin"] for s in scan_a["mixer"][1]] == ["Fruity Limiter"]
    assert [s["slot"] for s in scan_a["mixer"][1]] == [0]

    diff = flp_writer.diff_flp(p_a, p_b)
    assert diff["ok"] is True
    assert diff["musically_identical"] is False
    assert len(diff["mixer_fx_slots"]) == 1
    assert diff["mixer_fx_slots"][0]["index"] == 1
    assert diff["mixer_fx_slots"][0]["states_changed"] == [0]


def test_r3_m15_diff_flp_errors_pat_diff_notes_omission_and_duplicate_links(tmp_path: Path):
    base = tmp_path / "base.flp"
    flp_builder.build_flp(
        base,
        channels=[
            {"name": "Kick", "kind": "sampler", "mixer_track": 1},
            {"name": "Auto", "kind": "automation_clip", "points": [{"bar": 0, "value": 0.0}, {"bar": 2, "value": 1.0}]},
        ],
        patterns=[
            {"index": 1, "name": "Beat", "notes": [{"channel": 0, "midi": 36, "start_bar": 0, "length_bars": 0.25}]}
        ],
        dry_run=False,
    )

    # 1) pat_diff omits uncapped "notes" on both changed AND added patterns!
    edited = tmp_path / "edited.flp"
    flp_builder.build_flp(
        edited,
        source_path=base,
        replace_patterns=[{"index": 1, "notes": [{"channel": 0, "midi": 40, "start_bar": 0, "length_bars": 0.25}]}],
        patterns=[{"index": 2, "name": "NewPat", "notes": [{"channel": 0, "midi": 60, "start_bar": 0, "length_bars": 0.25}]}],
        dry_run=False,
    )
    d_pat = flp_writer.diff_flp(base, edited)
    assert d_pat["ok"] is True
    for chg in d_pat["patterns"]["changed"]:
        assert "notes" not in chg["changes"]
    assert d_pat["patterns"]["added"] and "notes" not in d_pat["patterns"]["added"][0]
    assert {p["index"] for p in d_pat["pattern_notes"]} == {1, 2}

    # 2) Duplicate automation links preserved (1 copy vs 2 copies)
    one_link = tmp_path / "link1.flp"
    two_links = tmp_path / "link2.flp"
    link_spec = {"channel_index": 1, "target": {"kind": "mixer_volume", "track": 1}}
    one_link.write_bytes(flp_automation.inject_automation_links(base.read_bytes(), [link_spec]))
    two_links.write_bytes(flp_automation.inject_automation_links(base.read_bytes(), [link_spec, link_spec]))
    d_dup = flp_writer.diff_flp(one_link, two_links)
    assert d_dup["musically_identical"] is False
    assert d_dup["automation_links"]["added_count"] == 1
    assert len(d_dup["automation_links"]["added"]) == 1

    # 3) Any subsystem error falsifies musically_identical when not byte_identical!
    raw_base = base.read_bytes()
    bad_ev227_body = raw_base[22:] + _ev(227, b"\x00" * 16)  # malformed 16-byte ev 227
    broken = tmp_path / "broken_link.flp"
    broken.write_bytes(raw_base[:18] + struct.pack("<I", len(bad_ev227_body)) + bad_ev227_body)
    d_err = flp_writer.diff_flp(base, broken)
    assert d_err["byte_identical"] is False
    assert "error" in d_err["automation_links"]
    assert d_err["musically_identical"] is False
    # Byte-identical self-diff still reports musically_identical=True
    d_self = flp_writer.diff_flp(broken, broken)
    assert d_self["byte_identical"] is True and d_self["musically_identical"] is True


def test_r3_l22_transpose_pattern_raises_when_no_notes_match(tmp_path: Path):
    proj = tmp_path / "tr.flp"
    flp_builder.build_flp(
        proj,
        channels=[{"name": "Kick", "kind": "sampler"}, {"name": "Bass", "kind": "sampler"}],
        patterns=[
            {"index": 1, "name": "OnlyCh0", "notes": [{"channel": 0, "midi": 60, "start_bar": 0, "length_bars": 0.25}]},
            {"index": 2, "name": "Empty", "notes": []},
        ],
        dry_run=False,
    )
    with pytest.raises(ValueError, match="transpose_pattern: no notes matched the pattern/channel filter"):
        flp_writer.transpose_pattern(proj, tmp_path / "out1.flp", pattern=1, semitones=2, channel=1, dry_run=False)
    with pytest.raises(ValueError, match="transpose_pattern: no notes matched the pattern/channel filter"):
        flp_writer.transpose_pattern(proj, tmp_path / "out2.flp", pattern=2, semitones=2, dry_run=False)


# ---------------------------------------------------------------------------
# 7. [R3-M16] flp_builder: ev 35 = 1 in _set_time_signature_events & None / non-finite notes
# ---------------------------------------------------------------------------


def test_r3_m16_builder_sets_ev35_and_handles_none_and_nonfinite_note_fields(tmp_path: Path):
    # Legacy FLP with ev 17/18 in bar/beat mode (ev 35 == 0) and another without ev 35
    for name, body in (
        ("leg_no35.flp", _ev(199, b"12.3.0\0") + _ev(17, 4) + _ev(18, 4) + _ev(64, 0)),
        ("leg_zero35.flp", _ev(199, b"20.8.0\0") + _ev(17, 4) + _ev(18, 4) + _ev(35, 0) + _ev(64, 0)),
    ):
        src = tmp_path / name
        src.write_bytes(_wrap_flp(body, channels=1, ppq=96))
        out = tmp_path / f"enriched_{name}"
        flp_builder.build_flp(out, source_path=src, beats_per_bar=None, time_sig_num=7, time_sig_den=8, dry_run=False)
        raw = out.read_bytes()
        dlen = struct.unpack_from("<I", raw, 18)[0]
        hdr_evs = {k: int.from_bytes(p, "little") for k, p, _ in flp_parser._iter_raw_events(raw[22 : 22 + dlen]) if k in (17, 18, 35)}
        assert hdr_evs == {17: 7, 18: 8, 35: 1}
        assert flp_parser.inspect_flp(out)["time_signature"] == {"numerator": 7, "denominator": 8}

    # Explicit None on every optional field of encode_note_records
    payload = flp_builder.encode_note_records(
        [{
            "midi": 60,
            "position_ticks": None,
            "start_bar": 0.5,
            "length_ticks": None,
            "length_bars": 0.25,
            "channel": None,
            "velocity": None,
            "pan": None,
            "color": None,
            "fine_pitch": None,
            "release": None,
            "mod_x": None,
            "mod_y": None,
            "group": None,
            "slide": None,
            "porta": None,
            "muted": None,
        }],
        ppq=96,
        beats_per_bar=4.0,
    )
    decoded = flp_writer.decode_full_notes(payload)
    assert len(decoded) == 1
    assert decoded[0]["position_ticks"] == 192
    assert decoded[0]["length_ticks"] == 96
    assert decoded[0]["channel"] == 0
    assert decoded[0]["fine_pitch"] == 120
    assert decoded[0]["release"] == 64
    assert decoded[0]["mod_x"] == 128 and decoded[0]["mod_y"] == 128
    assert decoded[0]["group"] == 0

    # Non-finite velocity / pan rejected cleanly with ValueError
    for bad in ({"midi": 60, "velocity": float("nan")}, {"midi": 60, "velocity": float("inf")},
                {"midi": 60, "pan": float("nan")}, {"midi": 60, "pan": float("-inf")}):
        with pytest.raises(ValueError, match="finite"):
            flp_builder.encode_note_records([bad], ppq=96, beats_per_bar=4.0)


# ---------------------------------------------------------------------------
# 8. [R3-M13 + R3-L20 + R1-LOW] flp_transaction true queue order, summary(), version validation
# ---------------------------------------------------------------------------


def test_r3_m13_transaction_executes_runs_in_true_queue_order(tmp_path: Path):
    proj = tmp_path / "order.flp"
    flp_builder.build_flp(
        proj,
        channels=[{"name": "Kick", "kind": "sampler"}],
        patterns=[{"index": 1, "name": "P1", "notes": [{"channel": 0, "midi": 60, "start_bar": 0, "length_bars": 0.25}]}],
        placements=[{"pattern": 1, "track": 1, "start_bar": 1.0, "length_bars": 1.0}],
        dry_run=False,
    )

    mgr = FlpTransactionManager()
    tx = mgr.begin(proj, label="Delete then add")["tx_id"]
    mgr.queue(tx, "delete_clips", pattern=1)
    mgr.queue(tx, "add_placements", placements=[{"pattern": 1, "track": 2, "start_bar": 5.0, "length_bars": 2.0}])
    pv = mgr.preview(tx)
    assert pv["ok"] is True
    assert pv["verified"]["clip_count"] == 1

    res = mgr.commit(tx, check_changed_fn=lambda: False)
    assert res["ok"] is True
    clips = flp_parser.inspect_flp(proj)["arrangements"][0]["clips"]
    assert clips == [{"track": 2, "position_ticks": 4 * 384, "length_ticks": 2 * 384, "kind": "pattern", "pattern": 1}]


def test_r3_l20_transaction_summary_is_thread_safe(tmp_path: Path):
    proj = tmp_path / "sum.flp"
    flp_builder.build_flp(proj, tempo=120.0, dry_run=False)
    mgr = FlpTransactionManager()
    tx = mgr.begin(proj, label="Concurrent ops")["tx_id"]

    errors: list[BaseException] = []

    def writer() -> None:
        try:
            for i in range(25):
                mgr.queue(tx, "set_tempo", tempo=120.0 + i)
        except BaseException as exc:  # noqa: BLE001
            errors.append(exc)

    def reader() -> None:
        try:
            for _ in range(25):
                s = mgr.summary(tx)
                assert s["ok"] is True and s["tx_id"] == tx and s["label"] == "Concurrent ops"
                assert s["op_count"] == len(s["op_sequence"])
        except BaseException as exc:  # noqa: BLE001
            errors.append(exc)

    threads = [threading.Thread(target=writer), threading.Thread(target=reader)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert errors == []

    final = mgr.summary(tx)
    assert final["op_count"] == 25
    assert final["ops"] == {"set_tempo": 25}
    assert final["project_path"] == str(proj.resolve())
    mgr.abort(tx)
    with pytest.raises(ValueError, match="Unknown or finished"):
        mgr.summary(tx)


def test_r1_low_transaction_validates_automation_target_against_base_fl_version(tmp_path: Path):
    # Legacy FL 21 project: max mixer track index is 127 (not modern 511)
    proj_fl21 = tmp_path / "fl21.flp"
    body_21 = _ev(199, b"21.0.0.3324\0") + _ev(64, 0) + _ev(203, _u16("Kick"))
    proj_fl21.write_bytes(_wrap_flp(body_21, channels=1, ppq=96))

    mgr = FlpTransactionManager()
    tx21 = mgr.begin(proj_fl21)["tx_id"]
    with pytest.raises(ValueError, match=r"0\.\.127"):
        mgr.queue(
            tx21,
            "add_automation_clip",
            points=[{"bar": 0, "value": 0.0}, {"bar": 2, "value": 1.0}],
            target={"kind": "mixer_volume", "track": 200},
        )
    # Valid FL 21 target still queues cleanly
    assert mgr.queue(
        tx21,
        "add_automation_clip",
        points=[{"bar": 0, "value": 0.0}, {"bar": 2, "value": 1.0}],
        target={"kind": "mixer_volume", "track": 5},
    )["ok"] is True
    mgr.abort(tx21)

    # Pre-FL 12 project: plugin_param links require FL 12+
    proj_fl11 = tmp_path / "fl11.flp"
    body_11 = _ev(199, b"11.1.0\0") + _ev(64, 0) + _ev(203, b"Kick\0")
    proj_fl11.write_bytes(_wrap_flp(body_11, channels=1, ppq=96))
    tx11 = mgr.begin(proj_fl11)["tx_id"]
    with pytest.raises(ValueError, match=r"FL Studio 12\+"):
        mgr.queue(
            tx11,
            "add_automation_clip",
            points=[{"bar": 0, "value": 0.5}],
            target={"kind": "plugin_param", "track": 1, "slot": 0, "param": 1},
        )
    mgr.abort(tx11)


# ---------------------------------------------------------------------------
# 9. [R1-M5] fl_windows bounded macOS AX menu walk & 8.0s timeout support
# ---------------------------------------------------------------------------


def test_r1_m5_macos_ax_menu_walk_is_bounded_and_supports_8s_timeout(monkeypatch):
    monkeypatch.setattr(fl_windows.sys, "platform", "darwin")
    monkeypatch.setattr(fl_windows, "macos_accessibility_trusted", lambda: True)

    seen_calls: list[tuple[list[str], float]] = []

    def fake_run(args, **kw):
        seen_calls.append((args, kw["timeout"]))
        return CompletedProcess(args, 0, "ax_menu_named\n", "")

    monkeypatch.setattr(fl_windows.subprocess, "run", fake_run)

    # Direct _mac_piano_roll_script defaults to 8.0s timeout and bounded batch AX lookup
    res_direct = fl_windows._mac_piano_roll_script("ComposeWithLLM")
    assert res_direct["ok"] is True and res_direct["method"] == "ax_menu_named"
    script_src, direct_timeout = seen_calls[0][0][2], seen_calls[0][1]
    assert direct_timeout == 8.0
    assert "axWithinBudget" in script_src and "axMaxNodes" in script_src and "axBudgetSec" in script_src
    assert "whose name is targetStem" in script_src

    # run_piano_roll_script propagates larger wait=8.0 timeout to macOS AX script
    res_wait = fl_windows.run_piano_roll_script("ComposeWithLLM", ".", wait=8.0)
    assert res_wait["ok"] is True
    assert seen_calls[1][1] == 8.0


# ---------------------------------------------------------------------------
# 10. [R1-M4] device_FLStudioMCP.py meter overrides & shared _ticks_per_bar
# ---------------------------------------------------------------------------


def test_r1_m4_bridge_marker_and_selection_honor_meter_overrides(monkeypatch):
    bridge = _load_bridge()
    added: list[tuple[int, str]] = []
    bounds = [-1, -1]

    def set_sel(start, end, select_notes, loop, scroll):
        bounds[:] = [start, end]

    fake_arr = SimpleNamespace(
        addAutoTimeMarker=lambda t, n: added.append((t, n)),
        selectionStart=lambda: bounds[0],
        selectionEnd=lambda: bounds[1],
        selectionIsActive=lambda: bounds[0] >= 0,
        selectionSet=set_sel,
        selectionClear=lambda: bounds.__setitem__(slice(None), [-1, -1]),
    )
    monkeypatch.setattr(bridge, "arrangement", fake_arr)
    monkeypatch.delattr(bridge.general, "getNumerator", raising=False)
    monkeypatch.delattr(bridge.general, "getDenominator", raising=False)
    monkeypatch.setattr(bridge.general, "getRecPPQ", lambda: 96, raising=False)
    monkeypatch.setattr(bridge.general, "getRecPPB", lambda: 384, raising=False)

    # Explicit time_signature overrides fallback getRecPPB (7/8 = 336 ticks/bar)
    r_sig = bridge._execute("playlist.addMarker", {"position_bars": 2, "name": "Odd", "time_signature": "7/8"})
    assert r_sig["ok"] is True and r_sig["position_ticks"] == 672 and r_sig["time_signature"] == "7/8"
    assert added[-1] == (672, "Odd")

    # Explicit beats_per_bar override (3/4 = 288 ticks/bar)
    r_bpb = bridge._execute("playlist.addMarker", {"position_bars": 2, "name": "Waltz", "beats_per_bar": 3.0})
    assert r_bpb["ok"] is True and r_bpb["position_ticks"] == 576
    assert added[-1] == (576, "Waltz")

    # Conflicting beats_per_bar and time_signature rejected
    with pytest.raises(ValueError, match="disagrees"):
        bridge._execute("playlist.addMarker", {"position_bars": 2, "beats_per_bar": 4.0, "time_signature": "7/8"})

    # arrangement.setSelection reuses _ticks_per_bar consistently (both via override and via getNumerator/Denominator)
    res_sel = bridge._execute("arrangement.setSelection", {"start_bar": 1, "end_bar": 3, "time_signature": [7, 8]})
    assert res_sel["active"] is True and bounds == [0, 672]

    monkeypatch.setattr(bridge.general, "getNumerator", lambda: 7, raising=False)
    monkeypatch.setattr(bridge.general, "getDenominator", lambda: 8, raising=False)
    res_sel2 = bridge._execute("arrangement.setSelection", {"start_bar": 2, "end_bar": 4})
    assert res_sel2["active"] is True and bounds == [336, 1008]
    assert res_sel2["ticks_per_bar"] == 336 and res_sel2["time_signature"] == "7/8"
