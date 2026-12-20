"""Wave MP1-2 Real Musician Composition Engine KPI & regression test suite."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest

from fl_studio_mcp import (
    audio_synth,
    compose_context,
    flp_builder,
    flp_parser,
    song_arranger,
)
from fl_studio_mcp.tools import generators
from fl_studio_mcp.tools.project import get_tx_manager


class _ToolBag:
    """Minimal ToolRegistrar stand-in for testing generator tools directly offline."""

    def __init__(self) -> None:
        self.tools: dict[str, Any] = {}

    def read(self, _title: str, **_kw: Any):
        def _dec(fn):
            self.tools[fn.__name__] = fn
            return fn
        return _dec

    def write(self, _title: str, **_kw: Any):
        def _dec(fn):
            self.tools[fn.__name__] = fn
            return fn
        return _dec


@pytest.fixture
def gen_tools() -> dict[str, Any]:
    bag = _ToolBag()
    generators.register(bag)  # type: ignore[arg-type]
    return bag.tools


@pytest.fixture(autouse=True)
def _cleanup_pending_txs():
    mgr = get_tx_manager()
    before = {t["tx_id"] for t in mgr.pending()}
    yield
    for t in mgr.pending():
        if t["tx_id"] not in before:
            try:
                mgr.abort(t["tx_id"])
            except ValueError:
                pass


def _avg_voice_movement(voicings: list[list[int]]) -> float:
    moves = [generators._voice_distance(a, b) for a, b in zip(voicings, voicings[1:])]
    return sum(moves) / len(moves) if moves else 0.0


def _overlap_duration(a0: float, a1: float, b0: float, b1: float) -> float:
    return max(0.0, min(a1, b1) - max(a0, b0))


# ---------------------------------------------------------------------------
# 1. Offline dry_run=True across all 5 emit_* generators + FLP roundtrip
# ---------------------------------------------------------------------------


def test_all_five_emit_generators_support_dry_run_without_bridge(gen_tools, monkeypatch, tmp_path):
    def _forbid(*_a: Any, **_k: Any) -> Any:
        raise AssertionError("Bridge / stage_and_run must never be called when dry_run=True")

    monkeypatch.setattr(generators, "stage_and_run", _forbid)
    monkeypatch.setattr(generators, "get_client", _forbid)

    calls = [
        ("gen_emit_chord_progression", {"progression": ["F#m9", "Dmaj7", "Bm9", "C#7"], "dry_run": True}),
        ("gen_emit_melody", {"root": "F#4", "scale": "minor", "seed": 7, "dry_run": True}),
        ("gen_emit_bassline", {"progression": "i-VII-VI-V", "root": "F#1", "scale": "minor", "pattern_style": "808_uk_drill", "dry_run": True}),
        ("gen_emit_drum_pattern_notes", {"style": "trap_halftime", "dry_run": True}),
        ("gen_emit_arpeggio", {"progression": ["F#m9", "Dmaj7", "Bm9", "C#7"], "dry_run": True}),
    ]
    all_flp_notes: list[dict[str, Any]] = []
    for ch_idx, (name, kwargs) in enumerate(calls):
        res = gen_tools[name](**kwargs)
        assert res["ok"] is True, name
        assert res["dry_run"] is True, name
        assert res["notes"], f"{name} returned empty notes"
        for n in res["notes"]:
            for key in ("midi", "time_bars", "start_bar", "duration_bars", "velocity"):
                assert key in n, f"{name} note missing {key}"
            assert n["time_bars"] == n["start_bar"]
            assert 0 <= n["midi"] <= 127
            assert 0.0 < n["velocity"] <= 1.0
        all_flp_notes.extend({**n, "channel": ch_idx} for n in res["notes"])

    # Verify dry_run notes plug directly into offline FLP builder cleanly!
    flp_path = tmp_path / "offline_gen.flp"
    built = flp_builder.build_flp(
        flp_path,
        tempo=140.0,
        channels=[{"name": f"Ch {i}", "kind": "generator", "plugin": "3x Osc"} for i in range(len(calls))],
        patterns=[{"index": 1, "name": "Offline Gen", "notes": all_flp_notes}],
        dry_run=False,
    )
    assert built["ok"] is True
    insp = flp_parser.inspect_flp(flp_path)
    assert insp["ok"] is True and not insp["warnings"]
    assert insp["patterns"][0]["note_count"] == len(all_flp_notes)


# ---------------------------------------------------------------------------
# 2. Voice-Led Harmony & Custom Chord Progressions
# ---------------------------------------------------------------------------


def test_voice_led_harmony_scales_progressions_and_custom_chords(gen_tools):
    assert "phrygian_dominant" in generators.SCALES
    assert generators.SCALES["phrygian_dominant"] == [0, 1, 4, 5, 7, 8, 10]

    for key in ("i-VI", "i-bII", "i-VI-i-V", "i-iv-bVI-V", "i-bVII-bVI-V", "i9-VI7-iv9-V7", "vi-IV-I-V"):
        assert key in generators.PROGRESSIONS
        res = gen_tools["gen_emit_chord_progression"](
            progression=key, root="C4", scale="minor" if key.startswith("i") else "major", dry_run=True,
        )
        assert res["ok"] is True and res["note_count"] > 0
        assert res["avg_voice_movement_semitones"] <= 4.5, f"{key}: avg move {res['avg_voice_movement_semitones']}"

    # Verify i-bII produces genuine flat-2nd (Db = pc 1 in C minor)
    bii_res = gen_tools["gen_emit_chord_progression"](progression="i-bII", root="C4", scale="minor", dry_run=True)
    assert bii_res["voicings"][1][0] % 12 == 1  # Db bass root!

    # Custom chord symbol list AND string (F#m9, Dmaj7, Bm9, C#7)
    custom_list = ["F#m9", "Dmaj7", "Bm9", "C#7"]
    res_list = gen_tools["gen_emit_chord_progression"](progression=custom_list, root="F#3", dry_run=True)
    res_str = gen_tools["gen_emit_chord_progression"](progression="F#m9 - Dmaj7 - Bm9 - C#7", root="F#3", dry_run=True)
    assert res_list["voicings"] == res_str["voicings"]
    avg_move = _avg_voice_movement(res_list["voicings"])
    assert avg_move <= 4.5, f"Custom progression voice movement too high: {avg_move:.2f} st"
    # Verify every chord's root & 3rd are preserved!
    expected_root_3rd = [(6, 9), (2, 6), (11, 2), (1, 5)]  # (F#,A), (D,F#), (B,D), (C#,E#)
    for idx, (r_pc, t_pc) in enumerate(expected_root_3rd):
        pcs = {m % 12 for m in res_list["voicings"][idx]}
        assert r_pc in pcs and t_pc in pcs, f"bar {idx} missing root/3rd: {pcs}"

    # Extended qualities, slash chords, secondary dominants & borrowed chords
    res_slash = gen_tools["gen_emit_chord_progression"](
        progression=["D/F#", "Gsus4", "Gsus2", "Aadd9", "Bdim", "C7alt"], root="D4", dry_run=True,
    )
    assert res_slash["voicings"][0][0] % 12 == 6  # F# slash bass!
    assert res_slash["avg_voice_movement_semitones"] <= 4.5

    res_sec = gen_tools["gen_emit_chord_progression"](
        progression="I-V/vi-vi-iv-bVI-V", root="C4", scale="major", dry_run=True,
    )
    assert res_sec["voicings"][1][0] % 12 == 4  # V/vi in C major = E!
    assert res_sec["voicings"][3][0] % 12 == 5  # borrowed iv = F minor!
    assert {m % 12 for m in res_sec["voicings"][3]} >= {5, 8, 0}
    assert res_sec["voicings"][4][0] % 12 == 8  # borrowed bVI = Ab!

    # Comping styles, strum_ms, humanize
    comp_counts = {}
    for comp in ("block", "pop_pad", "rnb_syncopated", "arp_broken"):
        r = gen_tools["gen_emit_chord_progression"](
            progression=custom_list, root="F#3", comping=comp, dry_run=True,
        )
        assert r["ok"] is True and r["note_count"] > 0
        comp_counts[comp] = r["note_count"]
    assert comp_counts["rnb_syncopated"] > comp_counts["block"]
    assert comp_counts["arp_broken"] > comp_counts["block"]

    r_strum = gen_tools["gen_emit_chord_progression"](
        progression=["Cmaj7"], root="C4", strum_ms=30.0, bpm=120.0, dry_run=True,
    )
    bar0_times = sorted({n["time_bars"] for n in r_strum["notes"]})
    assert len(bar0_times) == len(r_strum["notes"]) and bar0_times[0] == 0.0 and bar0_times[-1] > 0.02

    r_hum = gen_tools["gen_emit_chord_progression"](
        progression=custom_list, root="F#3", humanize=0.8, seed=123, dry_run=True,
    )
    assert any(abs(n["time_bars"] - round(n["time_bars"])) > 1e-4 for n in r_hum["notes"])


# ---------------------------------------------------------------------------
# 3. Genre-Authentic Drums, Half-Time Trap, UK Drill & Triplet Rolls
# ---------------------------------------------------------------------------


def test_genre_authentic_drums_trap_halftime_uk_drill_and_rolls(gen_tools):
    # Trap snare fixed to half-time step 8 (beat 3), NOT steps 4 & 12!
    assert generators.DRUM_PATTERNS["trap"][generators.SNARE] == [0, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0]

    # Default step_bars=0.0625 (1 bar = 16 steps), while explicit step_bars is respected.
    trap_default = gen_tools["gen_emit_drum_pattern_notes"](style="trap", dry_run=True)
    assert trap_default["step_bars"] == pytest.approx(0.0625)
    assert trap_default["bars"] == pytest.approx(1.0)
    assert all(n["time_bars"] < 1.0 for n in trap_default["notes"])

    trap_explicit = gen_tools["gen_emit_drum_pattern_notes"](style="trap", step_bars=0.25, dry_run=True)
    assert trap_explicit["bars"] == pytest.approx(4.0)

    new_styles = (
        "trap", "trap_halftime", "dark_trap", "uk_drill", "atl_trap",
        "melodic_house", "techno", "ukg", "boom_bap_swing",
    )
    for st in new_styles:
        assert st in generators.DRUM_PATTERNS
        res = gen_tools["gen_emit_drum_pattern_notes"](style=st, dry_run=True)
        assert res["ok"] is True and res["note_count"] > 0
        distinct_vels = {round(n["velocity"], 2) for n in res["notes"]}
        assert len(distinct_vels) >= 3, f"{st} lacks velocity dynamics: {distinct_vels}"

    # Verify trap/drill 1/24 triplet & 1/32 hi-hat rolls with pitch drops & velocity ramps
    for st in ("trap", "trap_halftime", "dark_trap", "atl_trap", "uk_drill"):
        res = gen_tools["gen_emit_drum_pattern_notes"](style=st, dry_run=True)
        notes = res["notes"]
        # 1/24 triplet durations ~ 1/24 * 0.92 = 0.03833, 1/32 durations ~ 1/32 * 0.92 = 0.02875
        triplet_notes = [n for n in notes if abs(n["duration_bars"] - (0.92 / 24.0)) < 0.002]
        thirty_second_notes = [n for n in notes if abs(n["duration_bars"] - (0.92 / 32.0)) < 0.002]
        assert len(triplet_notes) >= 3, f"{st} missing 1/24 triplet hi-hat rolls"
        assert len(thirty_second_notes) >= 4, f"{st} missing 1/32 hi-hat rolls"
        # Check pitch drops inside rolls (multiple descending hat pitches < 42)
        roll_pitches = {n["midi"] for n in (triplet_notes + thirty_second_notes)}
        assert len(roll_pitches) >= 2 and min(roll_pitches) < 42, f"{st} missing hat pitch drops: {roll_pitches}"
        # Check ascending velocity ramp in first triplet roll
        first_trip = sorted(triplet_notes[:3], key=lambda x: x["time_bars"])
        assert first_trip[0]["velocity"] < first_trip[-1]["velocity"], f"{st} triplet roll missing velocity ramp"
        # Open hat & clap layers + ghost snares
        assert any(n["midi"] == 46 for n in notes), f"{st} missing open hat"
        assert any(n["midi"] == 39 for n in notes), f"{st} missing clap layer"
        ghosts = [n for n in notes if n["midi"] == 38 and n["velocity"] < 0.6]
        assert ghosts, f"{st} missing ghost snares"

    # Verify UK Drill signature 2-bar bounce: Bar 1 snare on 0.50, Bar 2 delayed snare on 1.75 (NO snare on 1.50)!
    drill = gen_tools["gen_emit_drum_pattern_notes"](style="uk_drill", dry_run=True)
    assert drill["bars"] == pytest.approx(2.0)
    loud_snares = [n["time_bars"] for n in drill["notes"] if n["midi"] == 38 and n["velocity"] >= 0.8]
    assert any(abs(t - 0.50) < 1e-3 for t in loud_snares), f"UK Drill missing Bar-1 beat-3 snare: {loud_snares}"
    assert not any(abs(t - 1.50) < 1e-3 for t in loud_snares), f"UK Drill should delay Bar-2 snare past beat 3: {loud_snares}"
    assert any(abs(t - 1.75) < 1e-3 for t in loud_snares), f"UK Drill missing Bar-2 delayed beat-4 snare: {loud_snares}"

    # Verify boom_bap_swing & ukg have real swing micro-timing off the straight 16th grid
    for st in ("boom_bap_swing", "ukg"):
        res = gen_tools["gen_emit_drum_pattern_notes"](style=st, dry_run=True)
        assert any(abs((n["time_bars"] * 16.0) - round(n["time_bars"] * 16.0)) > 0.05 for n in res["notes"]), (
            f"{st} missing swing micro-timing"
        )


# ---------------------------------------------------------------------------
# 4. In-Key Walking Bass (All 24 Keys = 0 Out-of-Key) & Modern Bass Styles
# ---------------------------------------------------------------------------


def test_walking_bass_zero_out_of_key_notes_across_all_24_keys(gen_tools):
    out_of_key_total = 0
    for root_name in generators.NOTE_NAMES:
        root_str = f"{root_name}2"
        root_pc = generators._parse_root(root_str) % 12
        for scale_name, prog in (("minor", "i-VII-VI-V"), ("minor", "i-iv-v"), ("major", "I-V-vi-IV"), ("major", "ii-V-I")):
            allowed_pcs = {(root_pc + iv) % 12 for iv in generators.SCALES[scale_name]}
            res = gen_tools["gen_emit_bassline"](
                progression=prog, root=root_str, scale=scale_name, pattern_style="walking", dry_run=True,
            )
            assert res["ok"] is True and res["note_count"] == len(generators.COMMON_PROGRESSIONS[prog]) * 4
            for n in res["notes"]:
                if (n["midi"] % 12) not in allowed_pcs:
                    out_of_key_total += 1
    assert out_of_key_total == 0, f"Found {out_of_key_total} out-of-key walking bass notes!"


def test_modern_bass_styles_including_uk_drill_slides_and_slash_chords(gen_tools):
    for style in ("808_trap", "808_uk_drill", "offbeat_house", "rolling_16th", "dnb_2step", "acid_303"):
        res = gen_tools["gen_emit_bassline"](
            progression="i-VI-i-V", root="F#1", scale="minor", pattern_style=style, dry_run=True,
        )
        assert res["ok"] is True and res["note_count"] >= 12, style

    drill_bass = gen_tools["gen_emit_bassline"](
        progression="i-VI-i-V", root="C2", scale="minor", pattern_style="808_uk_drill", dry_run=True,
    )
    slides = [n for n in drill_bass["notes"] if n.get("slide") is True]
    carriers = [n for n in drill_bass["notes"] if not n.get("slide")]
    assert len(slides) >= 4
    # Every FL native slide MUST overlap a carrier note!
    for s in slides:
        s0, s1 = s["time_bars"], s["time_bars"] + s["duration_bars"]
        assert any(
            c["time_bars"] <= s0 + 1e-4 and c["time_bars"] + c["duration_bars"] >= s1 - 0.02
            for c in carriers
        ), f"Slide note {s} does not overlap any carrier"

    house_bass = gen_tools["gen_emit_bassline"](
        progression="i-VI", root="A1", scale="minor", pattern_style="offbeat_house", dry_run=True,
    )
    assert all(abs((n["time_bars"] % 0.25) - 0.125) < 1e-4 for n in house_bass["notes"])

    slash_bass = gen_tools["gen_emit_bassline"](
        progression=["D/F#", "G", "A", "Bm"], root="D2", scale="major", pattern_style="root", dry_run=True,
    )
    assert slash_bass["notes"][0]["midi"] % 12 == 6  # F# slash bass!


# ---------------------------------------------------------------------------
# 5. Motif-Based Melodies & Multi-Bar Arpeggios
# ---------------------------------------------------------------------------


def test_motif_melody_has_rests_zero_overlap_and_phrase_structure(gen_tools):
    for seed in (1, 7, 42, 99):
        res = gen_tools["gen_emit_melody"](
            root="A4", scale="minor", length_bars=4.0, note_duration_bars=0.25, seed=seed, form="ABAC", dry_run=True,
        )
        notes = res["notes"]
        assert res["ok"] is True and len(notes) >= 8
        assert res["rest_ratio"] >= 0.20, f"seed={seed}: rest_ratio={res['rest_ratio']}"
        # Strictly monophonic: zero overlapping notes!
        for a, b in zip(notes, notes[1:]):
            assert a["time_bars"] + a["duration_bars"] <= b["time_bars"] + 1e-5, (
                f"Overlapping melody notes: {a} -> {b}"
            )
        # All notes strictly in A minor!
        a_min_pcs = {(9 + iv) % 12 for iv in generators.SCALES["minor"]}
        assert all((n["midi"] % 12) in a_min_pcs for n in notes)
        # ABAC form: Bar 0 and Bar 2 share exact rhythmic motif onsets!
        bar0_rel = [round(n["time_bars"], 4) for n in notes if 0.0 <= n["time_bars"] < 1.0]
        bar2_rel = [round(n["time_bars"] - 2.0, 4) for n in notes if 2.0 <= n["time_bars"] < 3.0]
        assert bar0_rel == bar2_rel


def test_multibar_arpeggio_defaults_accents_swing_and_true_random(gen_tools):
    arp = gen_tools["gen_emit_arpeggio"](
        progression=["F#m9", "Dmaj7", "Bm9", "C#7"],
        root="F#4",
        length_bars=4.0,
        gate=0.75,
        accent_pattern=[1.0, 0.55, 0.85, 0.60],
        swing=0.5,
        dry_run=True,
    )
    assert arp["ok"] is True
    assert arp["step_bars"] == pytest.approx(0.0625)
    assert arp["note_count"] == 64  # 4 bars * 16 sixteenths
    assert all(abs(n["duration_bars"] - 0.0625 * 0.75) < 1e-4 for n in arp["notes"])
    # Distinct chords across bars (Bar 0 F#m9 != Bar 1 Dmaj7 != Bar 2 Bm9 != Bar 3 C#7)
    bar_pc_sets = [{n["midi"] % 12 for n in arp["notes"] if b <= n["time_bars"] < b + 1.0} for b in range(4)]
    assert bar_pc_sets[0] != bar_pc_sets[1] and bar_pc_sets[1] != bar_pc_sets[2] and bar_pc_sets[2] != bar_pc_sets[3]
    # Velocity accents applied
    assert len({round(n["velocity"], 2) for n in arp["notes"]}) >= 4
    # Swing shifts odd steps past straight 16th grid
    assert arp["notes"][1]["time_bars"] > 0.0625 + 0.005

    # True per-step random variation (Bar 0 pitch sequence != Bar 1 pitch sequence on same static chord!)
    rand_arp = gen_tools["gen_emit_arpeggio"](
        root="C4", quality="min9", direction="random", length_bars=2.0, octaves=2, seed=42, dry_run=True,
    )
    b0_pitches = [n["midi"] for n in rand_arp["notes"] if n["time_bars"] < 1.0]
    b1_pitches = [n["midi"] for n in rand_arp["notes"] if n["time_bars"] >= 1.0]
    assert b0_pitches != b1_pitches


# ---------------------------------------------------------------------------
# 6. compose_context: harmony_pad, bass_locked slides, zero-overlap countermelody, drum_variation
# ---------------------------------------------------------------------------


def _fsharp_rnb_chords(gen_tools) -> list[dict[str, Any]]:
    return gen_tools["gen_emit_chord_progression"](
        progression=["F#m9", "Dmaj7", "Bm9", "C#7"], root="F#3", voice_lead=True, dry_run=True,
    )["notes"]


def test_compose_context_harmony_pad_zero_dropped_roots_or_thirds(gen_tools):
    chords_notes = _fsharp_rnb_chords(gen_tools)
    ctx = compose_context.analyze_musical_context(chords_notes, bars=4)
    assert [c["root"] for c in ctx["chords"]] == ["F#", "D", "B", "C#"]

    pad = compose_context.compose_companion(ctx, role="harmony_pad", bars=4)
    assert pad["ok"] is True

    expected = [(6, 9), (2, 6), (11, 2), (1, 5)]  # (root_pc, third_pc) for F#m9, Dmaj7, Bm9, C#7
    dropped_roots = 0
    dropped_thirds = 0
    for b, (root_pc, third_pc) in enumerate(expected):
        bar_pcs = {n["midi"] % 12 for n in pad["notes"] if int(n["time_bars"]) == b}
        if root_pc not in bar_pcs:
            dropped_roots += 1
        if third_pc not in bar_pcs:
            dropped_thirds += 1
    assert dropped_roots == 0, "harmony_pad dropped chord root(s)!"
    assert dropped_thirds == 0, "harmony_pad dropped chord 3rd(s)!"


def test_compose_context_bass_locked_slides_on_default_trap_and_drill_kicks(gen_tools):
    chords_notes = _fsharp_rnb_chords(gen_tools)
    ctx = compose_context.analyze_musical_context(chords_notes, bars=4)

    # 1) Default kicks (last kick at 0.875)
    bass_def = compose_context.compose_companion(ctx, role="bass_locked", bars=4, include_slides=True)
    def_slides = [n for n in bass_def["notes"] if n.get("slide") is True]
    assert len(def_slides) >= 2, f"Default kicks emitted only {len(def_slides)} slides in 4 bars"

    # 2) fLMCP's own trap kicks (0.0, 0.375, 0.8125)
    trap_drums = gen_tools["gen_emit_drum_pattern_notes"](style="trap", dry_run=True)["notes"]
    trap_kicks = [n for n in trap_drums if n["midi"] == 36]
    bass_trap = compose_context.compose_companion(
        ctx, role="bass_locked", kick_notes=trap_kicks, bars=4, include_slides=True,
    )
    trap_slides = [n for n in bass_trap["notes"] if n.get("slide") is True]
    assert len(trap_slides) >= 2, f"Trap kicks emitted only {len(trap_slides)} slides in 4 bars"

    # 3) UK Drill kicks (0.0, 0.625, 0.875) + style="uk_drill"
    drill_kicks = [
        {"midi": 36, "time_bars": 0.0, "duration_bars": 0.0625, "velocity": 1.0},
        {"midi": 36, "time_bars": 0.625, "duration_bars": 0.0625, "velocity": 0.9},
        {"midi": 36, "time_bars": 0.875, "duration_bars": 0.0625, "velocity": 0.88},
    ]
    bass_drill = compose_context.compose_companion(
        ctx, role="bass_locked", kick_notes=drill_kicks, bars=4, include_slides=True, style="uk_drill",
    )
    drill_slides = [n for n in bass_drill["notes"] if n.get("slide") is True]
    assert len(drill_slides) >= 4, f"UK Drill emitted only {len(drill_slides)} slides in 4 bars"

    # Verify every slide overlaps a carrier strictly!
    for res_bass in (bass_def, bass_trap, bass_drill):
        carriers = [n for n in res_bass["notes"] if not n.get("slide")]
        for s in [n for n in res_bass["notes"] if n.get("slide")]:
            s0, s1 = s["time_bars"], s["time_bars"] + s["duration_bars"]
            assert any(
                c["time_bars"] <= s0 + 1e-4 and c["time_bars"] + c["duration_bars"] >= s1 - 0.02
                for c in carriers
            )


def test_compose_context_countermelody_zero_vocal_overlap_and_chord_alignment(gen_tools):
    chords_notes = _fsharp_rnb_chords(gen_tools)
    # Realistic chorus vocal occupying beats 1..2.5 in every bar (leaving beats 2.5..4.0 open!)
    chorus_vocal = [
        {"midi": 73, "time_bars": b + 0.0, "duration_bars": 0.25, "velocity": 0.9}
        for b in range(4)
    ] + [
        {"midi": 76, "time_bars": b + 0.25, "duration_bars": 0.30, "velocity": 0.88}
        for b in range(4)
    ]

    # Exercise via the full MCP tool gen_compose_companion(source_notes=chords, lead_notes=vocal)!
    comp = gen_tools["gen_compose_companion"](
        role="countermelody",
        source_notes=chords_notes,
        lead_notes=chorus_vocal,
        bars=4,
        dry_run=True,
    )
    assert comp["ok"] is True and comp["note_count"] >= 8

    # KPI 1: 0.0% time overlap with chorus vocals!
    total_overlap = 0.0
    for c in comp["notes"]:
        c0, c1 = c["time_bars"], c["time_bars"] + c["duration_bars"]
        for v in chorus_vocal:
            v0, v1 = v["time_bars"], v["time_bars"] + v["duration_bars"]
            total_overlap += _overlap_duration(c0, c1, v0, v1)
    assert total_overlap == 0.0, f"Countermelody overlapped chorus vocal by {total_overlap} bars!"

    # KPI 2: >= 85% chord-tone alignment on strong beats!
    ctx = compose_context.analyze_musical_context(chords_notes, bars=4)
    strong_hits = 0
    strong_chord_hits = 0
    for n in comp["notes"]:
        beat_frac = n["time_bars"] % 0.25
        if beat_frac < 0.03 or abs(beat_frac - 0.25) < 0.03:
            strong_hits += 1
            bar_i = int(n["time_bars"]) % 4
            if (n["midi"] % 12) in set(ctx["chords"][bar_i]["pcs"]):
                strong_chord_hits += 1
    assert strong_hits > 0
    assert (strong_chord_hits / strong_hits) >= 0.85


def test_compose_context_drum_variation_triplet_pitch_drops_and_snare_builds(gen_tools):
    ctx = compose_context.analyze_musical_context(_fsharp_rnb_chords(gen_tools), bars=4)
    base_drums = [
        {"midi": 36, "time_bars": 0.0, "duration_bars": 0.0625, "velocity": 0.95},
        {"midi": 38, "time_bars": 0.5, "duration_bars": 0.0625, "velocity": 0.90},
        {"midi": 42, "time_bars": 0.125, "duration_bars": 0.0625, "velocity": 0.72},
    ]
    var = compose_context.compose_companion(ctx, role="drum_variation", drum_notes=base_drums, bars=4)
    assert var["ok"] is True

    # 1/24 triplet pitch-dropping hi-hat rolls on even bars (bar 1 & bar 3 at 0.625..)
    bar2_triplet = [n for n in var["notes"] if 1.62 <= n["time_bars"] < 1.75]
    assert len(bar2_triplet) == 3
    deltas = [round(b["time_bars"] - a["time_bars"], 4) for a, b in zip(bar2_triplet, bar2_triplet[1:])]
    assert all(abs(d - (1.0 / 24.0)) < 0.002 for d in deltas)
    assert bar2_triplet[0]["midi"] > bar2_triplet[-1]["midi"]  # pitch drop!
    assert bar2_triplet[0]["velocity"] < bar2_triplet[-1]["velocity"]  # crescendo!

    # Dynamic accelerating snare build fill on Bar 4 (16ths -> 32nds with crescendo)
    fill_snares = [n for n in var["notes"] if n["midi"] == 38 and 3.75 <= n["time_bars"] < 4.0]
    assert len(fill_snares) >= 6
    assert fill_snares[0]["velocity"] < fill_snares[-1]["velocity"]


# ---------------------------------------------------------------------------
# 7. song_arranger: Bar-preserving thinning, vocals, DnB Build 1, pow2 loops,
#    Snare fills, pre-drop cutouts, key-matched FX, and Chorus register lift
# ---------------------------------------------------------------------------


def _make_full_pop_sketch(path: Path) -> Path:
    """Create an F# minor sketch with Kick, Closed Hat, Snare, 808, Chords, Lead, Vocal, and 2 sketch patterns."""
    # F#m -> D -> Bm -> C# (4 bars)
    chord_triads = [(54, 57, 61, 66), (50, 54, 57, 62), (47, 50, 54, 59), (49, 53, 56, 61)]
    chord_notes = [
        {"channel": 4, "midi": m, "start_bar": float(b), "length_bars": 0.95, "velocity": 0.76}
        for b, notes in enumerate(chord_triads) for m in notes
    ]
    kick_notes = [
        {"channel": 0, "midi": 60, "start_bar": b + off, "length_bars": 0.125, "velocity": 0.94}
        for b in range(4) for off in (0.0, 0.375, 0.625)
    ]
    hat_notes = [
        {"channel": 1, "midi": 60, "start_bar": b + s * 0.0625, "length_bars": 0.0625, "velocity": 0.70}
        for b in range(4) for s in range(16)
    ]
    snare_notes = [
        {"channel": 2, "midi": 60, "start_bar": b + off, "length_bars": 0.125, "velocity": 0.90}
        for b in range(4) for off in (0.25, 0.75)
    ] + [
        {"channel": 2, "midi": 60, "start_bar": b + 0.4375, "length_bars": 0.0625, "velocity": 0.35}
        for b in range(4)
    ]
    bass_notes = [
        {"channel": 3, "midi": pitch, "start_bar": b + off, "length_bars": 0.25, "velocity": 0.90}
        for b, pitch in enumerate((30, 38, 35, 37)) for off in (0.0, 0.375, 0.625)
    ]
    # 7-bar lead melody sketch (tests rounding to power-of-2 = 8 bars!)
    lead_notes = [
        {"channel": 5, "midi": pitch, "start_bar": b + off, "length_bars": 0.25, "velocity": 0.84}
        for b in range(7) for off, pitch in ((0.0, 66), (0.5, 69))
    ]
    # Vocal phrase (16 notes across 4 bars — MUST preserve 100% of notes!)
    vocal_notes = [
        {"channel": 6, "midi": 69 + (i % 4), "start_bar": b + i * 0.25, "length_bars": 0.2, "velocity": 0.86}
        for b in range(4) for i in range(4)
    ]

    flp_builder.build_flp(
        path,
        tempo=128.0,
        ppq=96,
        title="F# Minor Pop Sketch",
        channels=[
            {"name": "Kick", "kind": "sampler", "mixer_track": 1},
            {"name": "Closed Hat", "kind": "sampler", "mixer_track": 2},
            {"name": "Snare", "kind": "sampler", "mixer_track": 3},
            {"name": "808 Bass", "kind": "generator", "plugin": "3x Osc", "mixer_track": 4},
            {"name": "Piano Chords", "kind": "generator", "plugin": "FLEX", "mixer_track": 5},
            {"name": "Lead Synth", "kind": "generator", "plugin": "3x Osc", "mixer_track": 6},
            {"name": "Lead Vocal", "kind": "generator", "plugin": "FLEX", "mixer_track": 7},
        ],
        patterns=[
            # Extra pre-existing sketch pattern (fewer kick notes) to test 0 orphaned sketch clips!
            {"index": 1, "name": "Sketch Intro", "notes": kick_notes[:4]},
            {"index": 2, "name": "Full Sketch", "notes": kick_notes + hat_notes + snare_notes + bass_notes + chord_notes + lead_notes + vocal_notes},
        ],
        placements=[
            {"pattern": 1, "track": 1, "start_bar": 1.0, "length_bars": 4.0},
            {"pattern": 2, "track": 2, "start_bar": 1.0, "length_bars": 8.0},
        ],
        dry_run=False,
    )
    return path


def test_song_arranger_bar_preserving_thinning_vocals_fills_cutout_lift_and_key_fx(tmp_path, monkeypatch):
    proj = _make_full_pop_sketch(tmp_path / "fsharp_pop.flp")

    # Spy on audio_synth.synthesize_one_shot to verify detected project key root_note is passed!
    synth_calls: list[tuple[str, dict[str, Any]]] = []
    real_synth = audio_synth.synthesize_one_shot

    def spy_synth(kind: str, output_path: Any, **kwargs: Any) -> dict[str, Any]:
        synth_calls.append((kind, dict(kwargs)))
        return real_synth(kind, output_path, **kwargs)

    monkeypatch.setattr(audio_synth, "synthesize_one_shot", spy_synth)

    res = song_arranger.arrange_song_from_blueprint(
        proj,
        template="pop_standard",
        include_fills=True,
        include_transitions=True,
        include_automation=True,
        assets_dir=tmp_path / "pop_assets",
        commit=True,
        reopen=False,
    )
    assert res["ok"] is True and res["committed"] is True
    assert res["summary"]["pre_drop_cutouts"] >= 3

    after = flp_parser.inspect_flp(proj)
    assert after["ok"] is True and not after["warnings"]
    pats_by_name = {p["name"]: p for p in after["patterns"]}
    pats_by_idx = {p["index"]: p for p in after["patterns"]}
    clips = after["arrangements"][0]["clips"]

    # 1) ZERO orphaned pre-existing sketch clips (both Pattern 1 AND Pattern 2 removed from Playlist!)
    assert not any(c.get("kind") == "pattern" and c.get("pattern") in (1, 2) for c in clips)

    # 2) Bar-preserving Intro chords (density=0.35): ZERO empty bars across all 4 bars!
    intro_chords = pats_by_name["Intro - Piano Chords"]["notes"]
    chord_bars = {int(n["position_ticks"] // 384) for n in intro_chords}
    assert chord_bars == {0, 1, 2, 3}, f"Intro chords dropped bars: {chord_bars}"

    # 3) Bar-preserving Verse 1 snares (density=0.55): ALL 4 bars keep both backbeats (beats 2 & 4)!
    verse_snares = pats_by_name["Verse 1 - Snare"]["notes"]
    for b in range(4):
        bar_beats = {round((n["position_ticks"] - b * 384) / 384.0, 4) for n in verse_snares if b * 384 <= n["position_ticks"] < (b + 1) * 384}
        assert 0.25 in bar_beats and 0.75 in bar_beats, f"Verse 1 bar {b} lost backbeat snare: {bar_beats}"

    # 4) Vocal channel preserves 100% of its 16 notes in Verse 1 & Bridge!
    assert pats_by_name["Verse 1 - Lead Vocal"]["note_count"] == 16
    assert pats_by_name["Bridge - Lead Vocal"]["note_count"] == 16

    # 5) 7-bar Lead Synth sketch rounded up to musical power-of-2 (8 bars, NEVER 7-bar off-grid tiling!)
    chorus_lead_pat = pats_by_name["Chorus 1 - Lead Synth"]
    chorus_lead_clips = [c for c in clips if c.get("pattern") == chorus_lead_pat["index"]]
    assert chorus_lead_clips
    assert all(c["length_ticks"] == 8 * 384 for c in chorus_lead_clips), f"Off-grid tiling: {chorus_lead_clips}"

    # 6) Drum Transition Fill targets Snare (channel 2), NEVER Closed Hat (channel 1)!
    for fill_name in ("Drum Transition Fill", "Drum Transition Fill (Pre-Drop)"):
        fill_pat = pats_by_name[fill_name]
        fill_chs = {n["channel"] for n in fill_pat["notes"]}
        assert 2 in fill_chs, f"{fill_name} did not target Snare channel 2: {fill_chs}"
        assert 1 not in fill_chs, f"{fill_name} mistakenly targeted Closed Hat channel 1: {fill_chs}"

    # 7) 1-beat pre-drop silence cutout before Chorus 1 (starts at bar 17 -> tick 16 * 384 = 6144;
    #    1 beat prior = tick 6048..6144): ZERO pattern clips overlap [6048, 6144)!
    for sec in res["blueprint"]["sections"]:
        if sec["name"] in ("Chorus 1", "Chorus 2", "Final Chorus"):
            drop_tick = (sec["start_bar"] - 1) * 384
            cut_start = drop_tick - 96  # 1 beat = 96 ticks at PPQ 96
            for c in clips:
                if c.get("kind") != "pattern":
                    continue
                c0 = c["position_ticks"]
                c1 = c0 + c["length_ticks"]
                assert min(c1, drop_tick) <= max(c0, cut_start), (
                    f"Pattern clip {pats_by_idx[c['pattern']]['name']} overlapped pre-drop silence before {sec['name']}"
                )

    # 8) Detected project key (F# minor -> F#1) passed into synthesized FX!
    impact_calls = [kw for kind, kw in synth_calls if kind == "impact"]
    riser_calls = [kw for kind, kw in synth_calls if kind == "riser"]
    assert impact_calls and impact_calls[0].get("root_note") == "F#1"
    assert any(kw.get("root_note") == "F#1" for kw in riser_calls)

    # 9) True Chorus vs Verse register & energy lift (>= +2 semitones top-voice lift on chords & lead!)
    verse_chord_top = max(n["midi"] for n in pats_by_name["Verse 1 - Piano Chords"]["notes"])
    chorus_chord_top = max(n["midi"] for n in pats_by_name["Chorus 1 - Piano Chords"]["notes"])
    final_chord_top = max(n["midi"] for n in pats_by_name["Final Chorus - Piano Chords"]["notes"])
    assert chorus_chord_top - verse_chord_top >= 2
    assert final_chord_top - verse_chord_top >= 2

    src_lead_top = max(n["midi"] for n in pats_by_idx[2]["notes"] if n["channel"] == 5)
    chorus_lead_top = max(n["midi"] for n in chorus_lead_pat["notes"])
    assert chorus_lead_top - src_lead_top >= 2


def test_song_arranger_dnb_roller_build1_excludes_kick(tmp_path):
    proj = _make_full_pop_sketch(tmp_path / "dnb_sketch.flp")
    res = song_arranger.arrange_song_from_blueprint(
        proj,
        template="dnb_roller",
        include_fills=False,
        include_transitions=False,
        include_automation=False,
        commit=True,
    )
    assert res["ok"] is True and res["committed"] is True

    after = flp_parser.inspect_flp(proj)
    pat_names = {p["name"] for p in after["patterns"]}
    assert "Build 1 - Kick" not in pat_names, "dnb_roller Build 1 must NOT include Kick!"
    assert "Build 2 - Kick" not in pat_names, "dnb_roller Build 2 must NOT include Kick!"
    assert "Drop 1 - Kick" in pat_names, "dnb_roller Drop 1 must include Kick!"
    assert "Drop 2 - Kick" in pat_names, "dnb_roller Drop 2 must include Kick!"
