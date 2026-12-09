"""Tests for project-aware musical context analysis, companion co-composition, and groove transfer."""

from __future__ import annotations

from anyio import run
from mcp.client import Client

from fl_studio_mcp import compose_context
from fl_studio_mcp.server import build_app


def _am_f_c_g_progression() -> list[dict]:
    """4-bar Am -> F -> C -> G progression in A minor."""
    chords = [
        (0.0, [57, 60, 64]),  # Am
        (1.0, [53, 57, 60]),  # F
        (2.0, [48, 52, 55]),  # C
        (3.0, [55, 59, 62]),  # G
    ]
    out = []
    for bar, midis in chords:
        for m in midis:
            out.append({"midi": m, "time_bars": bar, "duration_bars": 0.95, "velocity": 0.8})
    return out


def test_analyze_musical_context_detects_key_chords_and_gaps():
    notes = _am_f_c_g_progression()
    ctx = compose_context.analyze_musical_context(notes, bars=4)
    assert ctx["ok"]
    assert ctx["key"]["root"] in ("A", "C")  # relative minor/major
    assert [c["root"] for c in ctx["chords"]] == ["A", "F", "C", "G"]
    assert [c["quality"] for c in ctx["chords"]] == ["min", "maj", "maj", "maj"]

    # Sparse melody with explicit 0.5-bar gaps on bars 0.5..1.0 and 1.5..2.0.
    melody = [
        {"midi": 69, "time_bars": 0.0, "duration_bars": 0.25, "velocity": 0.85},
        {"midi": 72, "time_bars": 0.25, "duration_bars": 0.25, "velocity": 0.8},
        {"midi": 76, "time_bars": 1.0, "duration_bars": 0.25, "velocity": 0.85},
    ]
    mctx = compose_context.analyze_musical_context(melody, bars=2)
    assert any(g["start_bar"] == 0.5 and g["length_bars"] >= 0.5 for g in mctx["melodic_gaps"])


def test_compose_companion_all_four_roles():
    ctx = compose_context.analyze_musical_context(_am_f_c_g_progression(), bars=4)

    # 1. Kick-locked 808 bass with FL native slide glides!
    kicks = [
        {"midi": 36, "time_bars": 0.0, "duration_bars": 0.125, "velocity": 1.0},
        {"midi": 36, "time_bars": 0.375, "duration_bars": 0.125, "velocity": 0.95},
        {"midi": 36, "time_bars": 0.625, "duration_bars": 0.125, "velocity": 0.9},
    ]
    bass = compose_context.compose_companion(ctx, role="bass_locked", kick_notes=kicks, bars=4, include_slides=True)
    assert bass["ok"] and bass["note_count"] >= 12
    assert any(n.get("slide") is True for n in bass["notes"])
    # Bar 0 root = A (pc 9 -> MIDI 33), Bar 1 root = F (pc 5 -> MIDI 29).
    bar0_bass = [n for n in bass["notes"] if n["time_bars"] == 0.0 and not n.get("slide")]
    bar1_bass = [n for n in bass["notes"] if n["time_bars"] == 1.0 and not n.get("slide")]
    assert bar0_bass[0]["midi"] % 12 == 9
    assert bar1_bass[0]["midi"] % 12 == 5

    # 2. Countermelody fills open gaps.
    lead = [{"midi": 64, "time_bars": b + 0.0, "duration_bars": 0.5, "velocity": 0.8} for b in range(4)]
    lctx = compose_context.analyze_musical_context(lead, bars=4)
    counter = compose_context.compose_companion(lctx, role="countermelody", bars=4)
    assert counter["ok"] and counter["note_count"] > 0
    # Notes should land inside the 0.5..1.0 gaps of each bar!
    assert all((n["time_bars"] % 1.0) >= 0.45 for n in counter["notes"])

    # 3. Harmony pad with smooth voice leading.
    pad = compose_context.compose_companion(ctx, role="harmony_pad", bars=4)
    assert pad["ok"] and pad["note_count"] == 12  # 4 bars * 3-note triads

    # 4. Drum variation adds turnaround fills & hi-hat rolls.
    base_drums = [
        {"midi": 36, "time_bars": 0.0, "duration_bars": 0.0625, "velocity": 0.95},
        {"midi": 38, "time_bars": 0.25, "duration_bars": 0.0625, "velocity": 0.9},
        {"midi": 42, "time_bars": 0.125, "duration_bars": 0.0625, "velocity": 0.7},
    ]
    var = compose_context.compose_companion(ctx, role="drum_variation", drum_notes=base_drums, bars=4)
    assert var["ok"] and var["note_count"] > len(base_drums) * 4
    # Bar 4 (3.75..4.0) should have turnaround snare crescendo hits!
    fill_snares = [n for n in var["notes"] if n["midi"] == 38 and 3.75 <= n["time_bars"] < 4.0]
    assert len(fill_snares) >= 4


def test_transfer_groove_applies_micro_timing_and_velocity():
    # Source has heavy swing (+0.015 bars) and softer velocity on odd 16th slot 1 (0.0625).
    src = [
        {"midi": 42, "time_bars": 0.0, "duration_bars": 0.05, "velocity": 0.95},
        {"midi": 42, "time_bars": 0.0625 + 0.015, "duration_bars": 0.05, "velocity": 0.40},
    ]
    tgt = [
        {"midi": 60, "time_bars": 0.0, "duration_bars": 0.05, "velocity": 0.80},
        {"midi": 62, "time_bars": 0.0625, "duration_bars": 0.05, "velocity": 0.80},
    ]
    res = compose_context.transfer_groove(src, tgt, timing_strength=1.0, velocity_strength=0.5)
    assert res["ok"] and res["modified_count"] == 2
    assert abs(res["notes"][1]["time_bars"] - (0.0625 + 0.015)) < 1e-4
    assert abs(res["notes"][1]["velocity"] - 0.60) < 0.01

    # Tick-based, beat-based, and muted start_bar target notes must keep their coordinates and FL fields.
    mixed_tgt = [
        {"midi": 60, "position_ticks": 384, "length_ticks": 96, "velocity": 0.80, "pan": 0.25},
        {"midi": 64, "time": 8.0, "duration": 2.0, "velocity": 0.70},
        {"midi": 67, "start_bar": 1.5, "length_bars": 0.5, "velocity": 0.60, "muted": True, "release": 0.4},
    ]
    res2 = compose_context.transfer_groove(src, mixed_tgt, timing_strength=1.0, velocity_strength=0.0)
    assert res2["ok"] and len(res2["notes"]) == 3
    by_midi = {n["midi"]: n for n in res2["notes"]}
    assert abs(by_midi[60]["time_bars"] - 1.0) < 0.02 and by_midi[60]["pan"] == 0.25
    assert abs(by_midi[60]["duration_bars"] - 0.25) < 1e-4
    assert abs(by_midi[64]["time_bars"] - 2.0) < 0.02 and abs(by_midi[64]["duration_bars"] - 0.5) < 1e-4
    assert by_midi[67]["muted"] is True and by_midi[67]["time_bars"] == 1.5 and by_midi[67]["release"] == 0.4


def test_compose_context_tools_via_compact_router(monkeypatch):
    monkeypatch.setenv("FLMCP_TOOLSETS", "compact")

    async def exercise():
        async with Client(build_app()) as client:
            an = await client.call_tool("fl_compose", {
                "action": "analyze_musical_context",
                "args": {"notes": _am_f_c_g_progression(), "bars": 4},
            })
            assert not an.is_error and an.structured_content["progression_summary"] == "Am | F | C | G"

            comp = await client.call_tool("fl_compose", {
                "action": "compose_companion",
                "args": {"role": "bass_locked", "source_notes": _am_f_c_g_progression(), "dry_run": True},
            })
            assert not comp.is_error and comp.structured_content["note_count"] > 0

    run(exercise)
