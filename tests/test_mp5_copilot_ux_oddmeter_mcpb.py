"""Wave MP5-3 tests: Blind Copilot UX, Odd-Meter Composition, .mcpb Placeholder Safety,
Unicode Script Filename Suggestions & CLI/Codex Hardening.
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest
from anyio import run
from mcp.client import Client

from fl_studio_mcp import (
    cli,
    codex_config,
    fl_script_studio,
    path_guard,
    paths,
    session_console,
    variations,
)
from fl_studio_mcp.server import build_app
from fl_studio_mcp.tools import _toolsets, generators


@pytest.fixture(autouse=True)
def _isolate_env_and_state(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("FLMCP_PERSIST_STATE", "0")
    monkeypatch.delenv("FLMCP_TOOLSETS", raising=False)
    monkeypatch.delenv("FLMCP_DISABLE_TOOLS", raising=False)
    monkeypatch.delenv(path_guard.ALLOWED_DIRS_ENV, raising=False)
    session_console.clear_telemetry()
    session_console.reset_sync_state()
    variations.reset_takes_store()
    yield
    session_console.clear_telemetry()
    session_console.reset_sync_state()
    variations.reset_takes_store()


class _ToolBag:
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


def _f_minor_sketch_notes() -> list[dict[str, Any]]:
    """4-bar F minor sketch (Fm | Bbm | Db | Fm) rich in G#(8), C#(1), Bb(10) — unambiguously F minor."""
    chords = [
        (41, 53, 56, 60),  # Fm: F, Ab(G#), C
        (46, 53, 58, 61),  # Bbm: Bb, F, Db(C#)
        (49, 53, 56, 61),  # Db: Db(C#), F, Ab(G#)
        (41, 53, 56, 60),  # Fm: F, Ab(G#), C
    ]
    out: list[dict[str, Any]] = []
    for bar_i, voicing in enumerate(chords):
        for pitch in voicing:
            out.append({
                "midi": pitch,
                "time_bars": float(bar_i),
                "duration_bars": 0.95,
                "velocity": 0.85,
            })
    return out


def _f_minor_eb_sketch_notes() -> list[dict[str, Any]]:
    """4-bar Fm | Db | Eb | Cm sketch with G#(8), C#(1), D#(3) (KS may infer relative Ab/G# major)."""
    chords = [
        (53, 56, 60),  # Fm: F, G#, C
        (49, 53, 56),  # Db: C#, F, G#
        (51, 55, 58),  # Eb: D#, G, Bb
        (48, 51, 55),  # Cm: C, D#, G
    ]
    return [
        {"midi": pitch, "time_bars": float(bar_i), "duration_bars": 0.95, "velocity": 0.85}
        for bar_i, triad in enumerate(chords)
        for pitch in triad
    ]


# ---------------------------------------------------------------------------
# 1. [R6-3B P1 + R6-3A P1 #1 + R6-3A P2] gen_compose_variations
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("role", ("bass_locked", "countermelody", "harmony_pad"))
def test_compose_variations_explicit_key_transposes_and_reharmonizes_100pct_in_key(
    gen_tools: dict[str, Any],
    role: str,
) -> None:
    """F minor source_notes + explicit key='D', scale='minor' must emit 100% D minor notes & chords."""
    src_f_minor = _f_minor_sketch_notes()
    d_minor_pcs = {2, 4, 5, 7, 9, 10, 0}  # D, E, F, G, A, Bb, C
    forbidden_pcs = {1, 3, 8}  # C#, D#, G# (characteristic F minor tones outside D minor)

    res = gen_tools["gen_compose_variations"](
        role=role,
        count=3,
        source_notes=src_f_minor,
        bars=4,
        key="D",
        scale="minor",
        dry_run=True,
    )
    assert res["ok"] is True
    assert res["key"] == "D minor"
    assert res["key_source"] == "explicit"
    assert "F minor" in res.get("inferred_key_note", "")
    assert "D minor" in res.get("inferred_key_note", "")
    # Progression must NOT contain F minor / G# / C# / D# chords!
    prog = res["progression"]
    assert "Fm" not in prog and "G#" not in prog and "C#" not in prog and "D#" not in prog, prog

    for take in res["takes"]:
        assert take["notes"], f"{role} take emitted zero notes"
        for n in take["notes"]:
            pc = n["midi"] % 12
            assert pc in d_minor_pcs, f"{role} emitted out-of-key MIDI {n['midi']} (pc={pc}) for D minor"
            assert pc not in forbidden_pcs, f"{role} leaked F minor pc={pc} into D minor take"

    # Also test Fm | Db | Eb | Cm (relative major/minor ambiguity with G# and D#) -> 100% D minor!
    res_eb = gen_tools["gen_compose_variations"](
        role=role,
        count=2,
        source_notes=_f_minor_eb_sketch_notes(),
        bars=4,
        key="D",
        scale="minor",
        dry_run=True,
    )
    assert res_eb["ok"] is True and res_eb["key"] == "D minor"
    assert "G#" not in res_eb["progression"] and "D#" not in res_eb["progression"]
    for take in res_eb["takes"]:
        assert take["notes"]
        assert all((n["midi"] % 12) in d_minor_pcs for n in take["notes"])


def test_compose_variations_explicit_key_cross_mode_and_drum_preservation(
    gen_tools: dict[str, Any],
) -> None:
    # F minor source notes -> explicit D major (100% in D major: {2, 4, 6, 7, 9, 11, 1})
    d_major_pcs = {2, 4, 6, 7, 9, 11, 1}
    res_maj = gen_tools["gen_compose_variations"](
        role="harmony_pad",
        count=2,
        source_notes=_f_minor_sketch_notes(),
        bars=4,
        key="D",
        scale="major",
        dry_run=True,
    )
    assert res_maj["ok"] is True and res_maj["key"] == "D major"
    for take in res_maj["takes"]:
        assert all((n["midi"] % 12) in d_major_pcs for n in take["notes"])

    # Drum variation with explicit key preserves GM drum pad MIDI notes (36, 38, 42)
    drums = [
        {"midi": 36, "time_bars": 0.0, "duration_bars": 0.125, "velocity": 0.95},
        {"midi": 38, "time_bars": 0.5, "duration_bars": 0.125, "velocity": 0.90},
        {"midi": 42, "time_bars": 0.25, "duration_bars": 0.0625, "velocity": 0.72},
    ]
    res_drum = gen_tools["gen_compose_variations"](
        role="drum_variation",
        count=2,
        source_notes=drums,
        bars=2,
        key="D",
        scale="minor",
        dry_run=True,
    )
    assert res_drum["ok"] is True
    all_midis = {n["midi"] for t in res_drum["takes"] for n in t["notes"]}
    assert {36, 38, 42} <= all_midis


def test_compose_variations_audition_dry_run_skips_honestly_and_compacts_console_takes(
    gen_tools: dict[str, Any],
    tmp_path: Path,
) -> None:
    out_dir = tmp_path / "dry_run_no_wavs"
    expected_reason = (
        "dry_run=True skips writing WAV audition files; pass dry_run=False "
        "(works offline without FL Studio) to synthesize take WAVs."
    )

    # 1) audition=True, dry_run=True with source_notes
    res1 = gen_tools["gen_compose_variations"](
        role="countermelody",
        count=3,
        source_notes=_f_minor_sketch_notes(),
        bars=4,
        key="D",
        scale="minor",
        audition=True,
        output_dir=str(out_dir),
        dry_run=True,
    )
    assert res1["ok"] is True
    assert not out_dir.exists()
    assert res1["audition_skipped"] is True
    assert res1["audition_skipped_reason"] == expected_reason
    assert expected_reason in res1["warnings"]
    assert res1["next_steps"]
    assert all("Audition the takes" not in step for step in res1["next_steps"])
    assert any("dry_run=False" in step for step in res1["next_steps"])

    # 2) audition=True, dry_run=True without source_notes (default_context path)
    res2 = gen_tools["gen_compose_variations"](
        role="harmony_pad",
        count=2,
        bars=4,
        key="A",
        scale="minor",
        audition=True,
        output_dir=str(out_dir),
        dry_run=True,
    )
    assert res2["audition_skipped"] is True
    assert res2["audition_skipped_reason"] == expected_reason
    assert expected_reason in res2["warnings"]
    assert all("Audition the takes" not in step for step in res2["next_steps"])

    # 3) R6-3A P2: console_takes stays compact (no duplicate full notes arrays, scoped to current batch)
    assert len(res2["console_takes"]) == 2
    for row in res2["console_takes"]:
        assert "notes" not in row
        assert "notes_preview" not in row
        assert row["batch_id"] == res2["batch_id"]
        assert row["take_id"] and row["label"]
        assert isinstance(row.get("note_count"), int) and row["note_count"] > 0

    # 4) Offline audition (dry_run=False, audition=True) retains audio_path & audio_uri in compact console_takes
    wav_dir = tmp_path / "offline_wavs"
    res3 = gen_tools["gen_compose_variations"](
        role="bass_locked",
        count=2,
        source_notes=_f_minor_sketch_notes(),
        bars=2,
        key="D",
        scale="minor",
        audition=True,
        output_dir=str(wav_dir),
        dry_run=False,
    )
    assert res3["ok"] is True and res3.get("audition_skipped") is None
    assert len(res3["console_takes"]) == 2
    for row in res3["console_takes"]:
        assert "notes" not in row
        assert row["note_count"] > 0
        if res3.get("audition_mode") == "offline_synth":
            assert row.get("audio_path") and Path(row["audio_path"]).is_file()
            assert str(row.get("audio_uri", "")).startswith("file://")


# ---------------------------------------------------------------------------
# 2. [R6-1 P1 #3] Complete Odd-Meter (beats_per_bar) Math Across ALL fl_compose
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(("bpb", "n_eighths", "n_16ths"), [(3.5, 7, 14), (5.0, 10, 20), (3.0, 6, 12)])
def test_odd_meter_bassline_walking_trap_drill_dnb_and_octaves_strictly_on_grid(
    gen_tools: dict[str, Any],
    bpb: float,
    n_eighths: int,
    n_16ths: int,
) -> None:
    d_minor_pcs = {2, 4, 5, 7, 9, 10, 0}

    # walking: every beat strictly on integer 1/8 subdivisions (NOT 0.25/0.5/0.75 in 7/8!)
    wb = gen_tools["gen_emit_bassline"](
        progression="i-VII-VI-V",
        root="D2",
        scale="minor",
        pattern_style="walking",
        beats_per_bar=bpb,
        dry_run=True,
    )
    assert wb["ok"] is True and wb["beats_per_bar"] == bpb
    assert wb["notes"]
    bar0_times = [round(n["time_bars"], 5) for n in wb["notes"] if n["time_bars"] < 1.0]
    if bpb == 3.5:
        assert bar0_times == [round(k / 7.0, 5) for k in (0, 2, 4, 6)]
        assert 0.25 not in bar0_times and 0.5 not in bar0_times and 0.75 not in bar0_times
    for n in wb["notes"]:
        pos8 = (n["time_bars"] % 1.0) * n_eighths
        assert abs(pos8 - round(pos8)) < 1e-3, f"walking bpb={bpb} off 1/8 grid: {n}"
        assert (n["midi"] % 12) in d_minor_pcs

    # 808_trap, 808_uk_drill, dnb_2step, octaves: zero off-grid 4/4 hits!
    for style in ("808_trap", "808_uk_drill", "dnb_2step", "octaves"):
        res = gen_tools["gen_emit_bassline"](
            progression="i-VI-i-V",
            root="D2",
            scale="minor",
            pattern_style=style,
            beats_per_bar=bpb,
            dry_run=True,
        )
        assert res["ok"] is True and res["note_count"] > 0
        for n in res["notes"]:
            pos16 = (n["time_bars"] % 1.0) * n_16ths
            assert abs(pos16 - round(pos16)) < 1e-3, f"{style} bpb={bpb} off 1/16 grid: {n}"
        if style in ("808_trap", "808_uk_drill", "dnb_2step"):
            carriers = [n for n in res["notes"] if not n.get("slide")]
            slides = [n for n in res["notes"] if n.get("slide")]
            assert len(slides) >= 2
            for s in slides:
                s0, s1 = s["time_bars"], s["time_bars"] + s["duration_bars"]
                assert any(
                    c["time_bars"] - 1e-4 <= s0 and c["time_bars"] + c["duration_bars"] >= s1 - 1e-3
                    for c in carriers
                ), f"{style} bpb={bpb} slide {s} outside carrier"


@pytest.mark.parametrize(("bpb", "n_16ths"), [(3.5, 14), (5.0, 20), (3.0, 12)])
def test_odd_meter_drum_rolls_and_ghost_snares_strictly_on_grid(
    gen_tools: dict[str, Any],
    bpb: float,
    n_16ths: int,
) -> None:
    for style in ("trap", "trap_halftime", "dark_trap", "atl_trap", "uk_drill"):
        res = gen_tools["gen_emit_drum_pattern_notes"](
            style=style,
            repeats=1,
            beats_per_bar=bpb,
            dry_run=True,
        )
        assert res["ok"] is True and res["beats_per_bar"] == bpb
        assert res["steps_per_bar"] == n_16ths
        ghosts = [n for n in res["notes"] if n["midi"] == 38 and n["velocity"] < 0.6]
        assert ghosts, f"{style} bpb={bpb} missing ghost snares"
        for g in ghosts:
            pos16 = (g["time_bars"] % 1.0) * n_16ths
            assert abs(pos16 - round(pos16)) < 1e-3, f"{style} ghost snare off 1/16 grid: {g}"
        for n in res["notes"]:
            rel = n["time_bars"] % 1.0
            on_16 = abs(rel * n_16ths - round(rel * n_16ths)) < 1e-3
            on_32 = abs(rel * (n_16ths * 2) - round(rel * (n_16ths * 2))) < 1e-3
            on_trip = abs(rel * (n_16ths * 1.5) - round(rel * (n_16ths * 1.5))) < 1e-3
            assert on_16 or on_32 or on_trip, f"{style} bpb={bpb} off-grid drum note: {n}"


def test_odd_meter_pop_pad_rearticulation_on_integer_eighth_beat(
    gen_tools: dict[str, Any],
) -> None:
    res = gen_tools["gen_emit_chord_progression"](
        progression="i-VI-III-VII",
        root="D4",
        scale="minor",
        comping="pop_pad",
        beats_per_bar=3.5,
        dry_run=True,
    )
    assert res["ok"] is True and res["beats_per_bar"] == 3.5
    bar0_starts = sorted({round(n["time_bars"], 5) for n in res["notes"] if n["time_bars"] < 1.0})
    assert bar0_starts == [0.0, round(2.0 / 3.5, 5)], bar0_starts
    assert 0.5 not in bar0_starts
    for n in res["notes"]:
        pos8 = (n["time_bars"] % 1.0) * 7.0
        assert abs(pos8 - round(pos8)) < 1e-3, f"pop_pad off 7/8 eighth grid: {n}"


def test_odd_meter_beats_per_bar_on_arpeggio_companion_transfer_groove_and_variations(
    gen_tools: dict[str, Any],
) -> None:
    # 1) gen_emit_arpeggio on 7/8 and 5/4 (16ths and quarters)
    arp_78 = gen_tools["gen_emit_arpeggio"](
        progression="i-VI", root="D4", scale="minor", length_bars=2.0, beats_per_bar=3.5, dry_run=True,
    )
    assert arp_78["ok"] is True and arp_78["beats_per_bar"] == 3.5
    assert arp_78["note_count"] == 28  # 14 sixteenths per 7/8 bar * 2 bars
    for n in arp_78["notes"]:
        pos16 = (n["time_bars"] % 1.0) * 14.0
        assert abs(pos16 - round(pos16)) < 1e-3

    arp_78_q = gen_tools["gen_emit_arpeggio"](
        root="D4", quality="min", step_bars=0.25, length_bars=2.0, beats_per_bar=3.5, dry_run=True,
    )
    bar0_q = [round(n["time_bars"], 5) for n in arp_78_q["notes"] if n["time_bars"] < 1.0]
    bar1_q = [round(n["time_bars"], 5) for n in arp_78_q["notes"] if n["time_bars"] >= 1.0]
    assert bar0_q == [round(k / 7.0, 5) for k in (0, 2, 4, 6)]
    assert bar1_q[0] == 1.0

    arp_54 = gen_tools["gen_emit_arpeggio"](
        progression="i-VI", root="D4", scale="minor", length_bars=2.0, beats_per_bar=5.0, dry_run=True,
    )
    assert arp_54["note_count"] == 40  # 20 sixteenths per 5/4 bar * 2 bars

    # 2) gen_compose_companion on 7/8 with beat-coordinate source notes
    beat_chords_78 = [
        {"midi": 62, "start_beats": 0.0, "duration_beats": 3.5, "velocity": 0.85},
        {"midi": 65, "start_beats": 0.0, "duration_beats": 3.5, "velocity": 0.85},
        {"midi": 69, "start_beats": 0.0, "duration_beats": 3.5, "velocity": 0.85},
        {"midi": 58, "start_beats": 3.5, "duration_beats": 3.5, "velocity": 0.85},
        {"midi": 62, "start_beats": 3.5, "duration_beats": 3.5, "velocity": 0.85},
        {"midi": 65, "start_beats": 3.5, "duration_beats": 3.5, "velocity": 0.85},
    ]
    comp = gen_tools["gen_compose_companion"](
        role="bass_locked", source_notes=beat_chords_78, beats_per_bar=3.5, dry_run=True,
    )
    assert comp["ok"] is True and comp["beats_per_bar"] == 3.5 and comp["bars"] == 2
    carriers = [n for n in comp["notes"] if not n.get("slide")]
    assert carriers
    for c in carriers:
        pos16 = (c["time_bars"] % 1.0) * 14.0
        assert abs(pos16 - round(pos16)) < 1e-3, f"bass_locked default kicks off 7/8 grid: {c}"

    # 3) gen_transfer_groove forwards beats_per_bar=3.5
    src_groove = [
        {"midi": 36, "start_beats": 0.0, "duration_beats": 0.5, "velocity": 0.95},
        {"midi": 36, "start_beats": 3.5, "duration_beats": 0.5, "velocity": 0.90},
    ]
    tgt_notes = [
        {"midi": 62, "start_beats": 0.0, "duration_beats": 0.5, "velocity": 0.75},
        {"midi": 65, "start_beats": 3.5, "duration_beats": 0.5, "velocity": 0.75},
    ]
    grv = gen_tools["gen_transfer_groove"](
        source_notes=src_groove, target_notes=tgt_notes, beats_per_bar=3.5, dry_run=True,
    )
    assert grv["ok"] is True and grv["beats_per_bar"] == 3.5
    assert [round(n["time_bars"], 4) for n in grv["notes"]] == [0.0, 1.0]

    # 4) gen_compose_variations accepts beats_per_bar=3.5
    var_res = gen_tools["gen_compose_variations"](
        role="bass_locked",
        count=2,
        source_notes=beat_chords_78,
        bars=2,
        beats_per_bar=3.5,
        dry_run=True,
    )
    assert var_res["ok"] is True and var_res["beats_per_bar"] == 3.5
    assert len(var_res["takes"]) == 2


# ---------------------------------------------------------------------------
# 3. [R6-3A P1 #3 + R6-3B P2] Unicode filename_suggestion & NFKC protected check
# ---------------------------------------------------------------------------


def test_script_studio_unicode_filename_suggestion_and_nfkc_protected_rejection() -> None:
    g1 = fl_script_studio.generate_fl_script("vfx_euclidean_arp", custom_name="Příliš žluťoučký arp")
    assert g1["ok"] is True
    assert g1["filename_suggestion"] == "Příliš žluťoučký arp.fst"

    g2 = fl_script_studio.generate_fl_script("vfx_euclidean_arp", custom_name="Šumavský Synth Arp")
    assert g2["filename_suggestion"] == "Šumavský Synth Arp.fst"

    g3 = fl_script_studio.generate_fl_script("pr_euclidean_rhythm", custom_name="音楽アルペジオ")
    assert g3["filename_suggestion"] == "音楽アルペジオ.pyscript"

    # Unsafe / reserved / protected custom names still produce safe suggestions passing sanitizer
    for tricky in ("CON", "ComposeWithLLM", "ｃｏｍｐｏｓｅｗｉｔｈｌｌｍ", "Lead (v2): Warm/Fat", "***"):
        gen = fl_script_studio.generate_fl_script("pr_euclidean_rhythm", custom_name=tricky)
        sug = gen["filename_suggestion"]
        assert fl_script_studio._sanitize_script_filename(sug, kind="piano_roll") == sug

    # NFKC fullwidth spoofs of ComposeWithLLM.pyscript are strictly rejected!
    for spoof in (
        "ｃｏｍｐｏｓｅｗｉｔｈｌｌｍ.pyscript",
        "ｃｏｍｐｏｓｅｗｉｔｈｌｌｍ",
        "ＣｏｍｐｏｓｅＷｉｔｈＬＬＭ.pyscript",
        "ｃｏｍｐｏｓｅｗｉｔｈｌｌｍ.ｐｙｓｃｒｉｐｔ",
    ):
        with pytest.raises(ValueError, match="protected"):
            fl_script_studio._sanitize_script_filename(spoof, kind="piano_roll")
        with pytest.raises(ValueError, match="protected"):
            fl_script_studio.install_fl_script("def apply(form):\n    pass\n", name=spoof, kind="piano_roll", dry_run=True)


# ---------------------------------------------------------------------------
# 4. [R6-3A P1 #2 + R6-3B P2 + R6-1 P2 #6 + R6-2 P2 #1] Compact router, Search 3.5 & .mcpb toolsets
# ---------------------------------------------------------------------------


def test_compact_fl_flp_symmetric_aliases_echo_tx_help_search_35_and_schema_budget(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    monkeypatch.setenv("FLMCP_TOOLSETS", "compact")

    async def exercise() -> None:
        async with Client(build_app()) as client:
            # Schema budget check (< 27,000, and < 26,500)
            tools = (await client.list_tools()).tools
            assert len(tools) == 15
            dumped = [t.model_dump(mode="json", exclude_none=True) for t in tools]
            schema_chars = len(json.dumps(dumped))
            wire_chars = len(json.dumps(dumped, separators=(",", ":")))
            assert schema_chars < 27_000, f"compact_schema_chars={schema_chars}"
            assert wire_chars < 26_500, f"compact_wire_chars={wire_chars}"

            # 1) Symmetric <verb>_flp aliases resolve in help AND dispatch, echoing resolved_action/alias_note
            for alias_act, canon_act in (
                ("build_flp", "flp_build"),
                ("preview_flp", "flp_preview"),
                ("arrange_flp", "flp_arrange"),
                ("sketch_beat", "flp_sketch_beat"),
                ("add_automation", "flp_add_automation"),
            ):
                h = (await client.call_tool("fl_flp", {"action": "help", "args": {"action": alias_act}})).structured_content
                assert h["action"] == canon_act
                assert h["resolved_action"] == canon_act
                assert alias_act in h["alias_note"] and canon_act in h["alias_note"]

            built = (
                await client.call_tool(
                    "fl_flp",
                    {"action": "build_flp", "args": {"output_path": str(tmp_path / "sym.flp"), "bpm": 135.0, "dry_run": True}},
                )
            ).structured_content
            assert built["ok"] is True
            assert built["resolved_action"] == "flp_build"
            assert built["resolved_args"] == {"bpm": "tempo"}
            assert "build_flp" in built["alias_note"] and "bpm" in built["alias_note"]

            sketched = (
                await client.call_tool(
                    "fl_flp",
                    {
                        "action": "sketch_beat",
                        "args": {
                            "output_path": str(tmp_path / "sk.flp"),
                            "genre": "darktrap",
                            "dry_run": True,
                        },
                    },
                )
            ).structured_content
            assert sketched["ok"] is True
            assert sketched["resolved_action"] == "flp_sketch_beat"
            assert sketched["resolved_args"] == {"genre": "style"}
            assert "genre" in sketched["alias_note"] and "style" in sketched["alias_note"]
            assert "dark_trap" in sketched.get("style_alias_note", "")

            # Canonical action + canonical params do NOT add spurious alias keys
            canon_chord = (
                await client.call_tool("fl_compose", {"action": "chord_notes", "args": {"root": "C4", "quality": "maj"}})
            ).structured_content
            assert canon_chord == {"notes": [60, 64, 67]}

            # 2) tx_queue help explicitly clarifies fl_flp(action='tx_begin') & fl_flp(action='tx_commit')
            tx_help = (
                await client.call_tool("fl_flp", {"action": "help", "args": {"action": "tx_queue"}})
            ).structured_content
            assert "fl_flp(action='tx_begin')" in tx_help["param_descriptions"]["tx_id"]
            assert "fl_flp(action='tx_commit')" in tx_help["description"]

            # 3) Search 3.5: "dark_trap" and "dark trap" rank project_flp_sketch_beat in Top-2
            for q in ("dark_trap", "dark trap"):
                hits = (await client.call_tool("fl_search_tools", {"query": q, "limit": 5})).structured_content["tools"]
                top2 = [h["name"] for h in hits[:2]]
                assert "project_flp_sketch_beat" in top2, f"{q!r} top2={top2}"

            # Existing "build dark trap drum kit" keeps audio_build_kit #1
            kit_hits = (
                await client.call_tool("fl_search_tools", {"query": "build dark trap drum kit", "limit": 5})
            ).structured_content["tools"]
            assert kit_hits[0]["name"] == "audio_build_kit"

    run(exercise)


def test_toolsets_env_ignores_mcpb_placeholders_and_whitespace(monkeypatch: pytest.MonkeyPatch) -> None:
    for raw in ("${user_config.toolsets}", "  ${user_config.toolsets}  ", "   ", ", ,"):
        monkeypatch.setenv("FLMCP_TOOLSETS", raw)
        assert _toolsets._env_names("FLMCP_TOOLSETS") == set()

        async def _check() -> int:
            async with Client(build_app()) as client:
                tools = (await client.list_tools()).tools
                names = {t.name for t in tools}
                assert "fl_flp" in names and "fl_mixer" in names and "fl_compose" in names
                return len(tools)

        assert run(_check) == 15

    # Valid entry alongside placeholder keeps valid entry
    monkeypatch.setenv("FLMCP_TOOLSETS", "${user_config.toolsets}, transport")
    assert _toolsets._env_names("FLMCP_TOOLSETS") == {"transport"}


# ---------------------------------------------------------------------------
# 5. [R6-4 P1 #3 + SEC-F7 LOW + R6-4 P2 #2] .mcpb placeholders & version sort
# ---------------------------------------------------------------------------


def test_path_guard_and_paths_ignore_mcpb_placeholders_and_whitespace(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    # path_guard.allowed_roots()
    for raw in ("${user_config.allowed_dirs}", "  ${user_config.allowed_dirs}  ", "   "):
        monkeypatch.setenv(path_guard.ALLOWED_DIRS_ENV, raw)
        assert path_guard.allowed_roots() == []

    real_dir = tmp_path / "beats"
    real_dir.mkdir()
    sep = ";" if sys.platform == "win32" else os.pathsep
    monkeypatch.setenv(path_guard.ALLOWED_DIRS_ENV, f"${{user_config.allowed_dirs}}{sep}{real_dir}")
    assert path_guard.allowed_roots() == [real_dir.resolve()]

    # paths.user_data_dir() & paths.bridge_dir() fall back cleanly on whitespace / ${...}
    fallback_docs = tmp_path / "Docs"
    monkeypatch.setattr(paths, "documents_dir", lambda: fallback_docs)
    monkeypatch.setattr(paths, "_registry_path", lambda _name: None)
    monkeypatch.setattr(paths, "_mac_shared_path", lambda _name: None)

    for bad_val in ("${user_config.user_data_dir}", "   ", "${user_config.bridge_dir}"):
        monkeypatch.setenv("FLMCP_USER_DATA_DIR", bad_val)
        monkeypatch.setenv("FLMCP_BRIDGE_DIR", bad_val)
        assert paths.user_data_dir() == fallback_docs / "Image-Line"
        assert paths.bridge_dir() == (
            fallback_docs / "Image-Line" / "FL Studio" / "Settings" / "Hardware" / "fLMCP Bridge"
        )


def test_fl_version_sort_key_tiebreaker_ranks_2026_above_26() -> None:
    names = [
        "FL Studio 9",
        "FL Studio 21",
        "FL Studio 26",
        "FL Studio 2024",
        "FL Studio 2025",
        "FL Studio 2026",
    ]
    ordered = sorted(names, key=paths.fl_version_sort_key, reverse=True)
    assert ordered == [
        "FL Studio 2026",
        "FL Studio 26",
        "FL Studio 2025",
        "FL Studio 2024",
        "FL Studio 21",
        "FL Studio 9",
    ]
    assert paths.fl_version_sort_key("FL Studio 2026") == (2026, 2026, "fl studio 2026")
    assert paths.fl_version_sort_key("FL Studio 26") == (2026, 26, "fl studio 26")
    assert paths.fl_version_sort_key("NoVersion") == (0, 0, "noversion")


# ---------------------------------------------------------------------------
# 6. [SEC-F6 LOW] cli.py Windows PowerShell quoting & codex_config symlink backup safety
# ---------------------------------------------------------------------------


def test_cli_quote_shell_arg_win32_powershell_inert_and_rejects_control_chars(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Plain safe args stay unquoted
    assert cli._quote_shell_arg("uvx", platform="win32") == "uvx"
    assert cli._quote_shell_arg("flmcp-studio", platform="win32") == "flmcp-studio"

    # Control characters (\r, \n, \x00) rejected on win32 and POSIX
    for bad in ("a\ncalc", "a\rcalc", "a\r\ncalc", "a\x00b"):
        with pytest.raises(ValueError, match="control characters"):
            cli._quote_shell_arg(bad, platform="win32")
        with pytest.raises(ValueError, match="control characters"):
            cli._quote_shell_arg(bad, platform="darwin")

    # Adversarial PowerShell/cmd payloads become single-quoted verbatim literals
    adversarial = [
        "%COMSPEC%",
        'a" & calc',
        "$(calc)",
        "`calc`",
        "O'Neil",
        "smart\u2019 & calc",
    ]
    quoted = [cli._quote_shell_arg(val, platform="win32") for val in adversarial]
    assert quoted[0] == "'%COMSPEC%'"
    assert quoted[1] == '\'a" & calc\''
    assert quoted[2] == "'$(calc)'"
    assert quoted[3] == "'`calc`'"
    assert quoted[4] == "'O''Neil'"
    assert quoted[5] == "'smart\u2019\u2019 & calc'"

    # On real Windows, verify PowerShell parses every quoted payload verbatim without execution!
    if sys.platform == "win32" and shutil.which("powershell"):
        ps_cmd = "[Console]::OutputEncoding = [Text.Encoding]::UTF8; & { $args | ForEach-Object { '[' + $_ + ']' } } " + " ".join(quoted)
        proc = subprocess.run(
            ["powershell", "-NoProfile", "-Command", ps_cmd],
            capture_output=True,
            text=True,
            encoding="utf-8",
            timeout=15,
        )
        assert proc.returncode == 0, proc.stderr
        lines = [ln for ln in proc.stdout.splitlines() if ln]
        assert lines == [f"[{val}]" for val in adversarial]


def test_codex_config_and_cli_refuse_dangling_backup_symlink(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    cfg = tmp_path / "config.toml"
    cfg.write_text('[features]\nfoo = true\n', encoding="utf-8")
    backup = cfg.with_name(cfg.name + ".flmcp.bak")
    victim = tmp_path / "victim_outside.txt"

    # 1) Real symlink test when OS allows symlink creation
    created_real_symlink = False
    try:
        os.symlink(victim, backup)
        created_real_symlink = True
    except OSError:
        created_real_symlink = False

    if created_real_symlink:
        assert backup.is_symlink() and not backup.exists()
        msg = codex_config.update(cfg, "uvx", ["flmcp-studio"])
        assert msg is not None and "registered flmcp" in msg
        assert not victim.exists(), "Dangling .flmcp.bak symlink was followed!"
        backup.unlink()

    # 2) Deterministic mock check (always runs even without Windows symlink privileges)
    cfg2 = tmp_path / "config2.toml"
    cfg2.write_text('[features]\nbar = true\n', encoding="utf-8")
    bak2 = cfg2.with_name(cfg2.name + ".flmcp.bak")
    copy_calls: list[tuple[Path, Path]] = []
    real_is_symlink = Path.is_symlink

    def fake_is_symlink(self: Path) -> bool:
        if self == bak2:
            return True
        return real_is_symlink(self)

    monkeypatch.setattr(Path, "is_symlink", fake_is_symlink)
    monkeypatch.setattr(codex_config.shutil, "copy2", lambda s, d: copy_calls.append((Path(s), Path(d))))

    res = codex_config.update(cfg2, "uvx", ["flmcp-studio"])
    assert res is not None and "registered flmcp" in res
    assert copy_calls == [], f"shutil.copy2 was called on symlink backup: {copy_calls}"
    assert "[mcp_servers.flmcp]" in cfg2.read_text(encoding="utf-8")

    # Also verify cli.write_client_config JSON client backup guard
    json_cfg = tmp_path / "claude_desktop_config.json"
    json_cfg.write_text('{"mcpServers": {}}', encoding="utf-8")
    json_bak = json_cfg.with_name(json_cfg.name + ".flmcp.bak")
    json_copy_calls: list[tuple[Path, Path]] = []

    def fake_is_symlink_json(self: Path) -> bool:
        if self == json_bak:
            return True
        return real_is_symlink(self)

    monkeypatch.setattr(Path, "is_symlink", fake_is_symlink_json)
    monkeypatch.setattr(cli.shutil, "copy2", lambda s, d: json_copy_calls.append((Path(s), Path(d))))
    client = cli.Client("claude-desktop", "Claude Desktop", json_cfg, "mcpServers")
    msg_json = cli.write_client_config(client, "uvx", ["flmcp-studio"])
    assert "registered" in msg_json
    assert json_copy_calls == []
