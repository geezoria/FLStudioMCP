"""Tests for offline `.flp` song/template compilation and binary note round-trip."""

from __future__ import annotations

import pytest
from anyio import run
from mcp.client import Client

from fl_studio_mcp import flp_builder, flp_parser, paths
from fl_studio_mcp.server import build_app


def test_build_fresh_flp_with_samples_notes_and_sections(tmp_path):
    out = tmp_path / "dark_trap.flp"
    preview = flp_builder.build_flp(
        out,
        tempo=140.0,
        title="Dark Trap Sketch",
        author="fLMCP",
        genre="Trap",
        channels=[
            {"name": "Kick", "kind": "sampler", "sample_path": r"D:\Kits\kick_01.wav", "mixer_track": 1, "color": "orange"},
            {"name": "808 Sub", "kind": "sampler", "sample_path": r"D:\Kits\808_F#.wav", "mixer_track": 2, "color": "purple"},
            {"name": "Synth Lead", "kind": "generator", "plugin": "FLEX", "mixer_track": 3, "color": "#30B8E0"},
        ],
        patterns=[
            {
                "index": 1,
                "name": "Drums",
                "notes": [
                    {"channel": 0, "midi": 60, "start_bar": 0.0, "length_bars": 0.25, "velocity": 0.95},
                    {"channel": 0, "midi": 60, "start_bar": 0.5, "length_bars": 0.25, "velocity": 0.9},
                ],
            },
            {
                "index": 2,
                "name": "808 & Lead",
                "notes": [
                    {"channel": 1, "midi": 42, "start_bar": 0.0, "length_bars": 1.0, "velocity": 0.9},
                    {"channel": 1, "midi": 54, "start_bar": 0.875, "length_bars": 0.125, "slide": True, "color": 2},
                    {"channel": 2, "midi": 66, "start_bar": 0.0, "length_bars": 0.5, "porta": True, "muted": True},
                ],
            },
        ],
        sections=[
            {"name": "Intro", "bars": 4, "patterns": [2]},
            {"name": "Drop", "bars": 8, "patterns": [1, 2]},
        ],
        track_names={"1": "Drums", "2": "Bass & Lead"},
        mixer_tracks={"1": "Kick", "2": "808", "3": "Lead"},
        dry_run=True,
    )
    assert preview["ok"] and preview["dry_run"] is True
    assert not out.exists()
    assert preview["verified"]["tempo"] == 140.0
    assert preview["verified"]["channel_count"] == 3
    assert preview["verified"]["note_count"] == 5
    assert preview["verified"]["marker_count"] == 2
    assert preview["verified"]["clip_count"] == 5  # 1 in Intro + 2*2 in Drop

    written = flp_builder.build_flp(
        out,
        tempo=140.0,
        title="Dark Trap Sketch",
        channels=[
            {"name": "Kick", "kind": "sampler", "sample_path": r"D:\Kits\kick_01.wav", "mixer_track": 1},
            {"name": "808 Sub", "kind": "sampler", "sample_path": r"D:\Kits\808_F#.wav", "mixer_track": 2},
        ],
        patterns=[
            {
                "index": 1,
                "name": "808 Glide",
                "notes": [
                    {"channel": 1, "midi": 42, "start_bar": 0.0, "length_bars": 1.0, "velocity": 0.9},
                    {"channel": 1, "midi": 54, "start_bar": 0.875, "length_bars": 0.125, "slide": True, "color": 3},
                ],
            }
        ],
        sections=[{"name": "Drop", "bars": 8, "patterns": [1]}],
        dry_run=False,
    )
    assert written["ok"] and out.is_file()

    # Round-trip inspect with flp_parser!
    parsed = flp_parser.inspect_flp(out)
    assert parsed["ok"] and not parsed["warnings"]
    assert parsed["tempo"] == 140.0
    assert parsed["channels"][0]["sample_path"] == r"D:\Kits\kick_01.wav"
    assert parsed["channels"][1]["mixer_track"] == 2
    p1 = parsed["patterns"][0]
    assert p1["note_count"] == 2
    assert p1["notes"][1]["midi"] == 54
    assert p1["notes"][1]["slide"] is True
    assert p1["notes"][1]["color"] == 3


def test_enrich_existing_flp_copy_on_write_and_refuses_in_place(tmp_path):
    base = tmp_path / "base.flp"
    flp_builder.build_flp(
        base,
        tempo=120.0,
        channels=[{"name": "Original", "kind": "sampler", "mixer_track": 1}],
        dry_run=False,
    )
    original_bytes = base.read_bytes()

    with pytest.raises(ValueError, match="Refusing to overwrite source_path"):
        flp_builder.build_flp(base, source_path=base, tempo=135.0, dry_run=False)

    enriched = tmp_path / "enriched.flp"
    res = flp_builder.build_flp(
        enriched,
        source_path=base,
        tempo=135.0,
        channels=[{"name": "Added 808", "kind": "sampler", "sample_path": r"C:\808.wav", "mixer_track": 2}],
        patterns=[{"index": 1, "name": "Bass", "notes": [{"channel": 1, "midi": 36, "start_bar": 0.0, "length_bars": 0.5}]}],
        sections=[{"name": "Verse", "bars": 4, "patterns": [1]}],
        dry_run=False,
    )
    assert res["ok"] and res["mode"] == "enrich_copy"
    assert base.read_bytes() == original_bytes  # untouched!
    parsed = flp_parser.inspect_flp(enriched)
    assert parsed["tempo"] == 135.0
    assert len(parsed["channels"]) == 2
    assert parsed["channels"][1]["sample_path"] == r"C:\808.wav"
    assert parsed["patterns"][0]["note_count"] == 1


def test_enrich_real_fl26_template_if_installed(tmp_path):
    inst = paths.fl_install_dir()
    if inst is None:
        pytest.skip("FL Studio not installed")
    tpl = inst / "Data" / "Templates" / "Empty" / "Empty.flp"
    if not tpl.is_file():
        pytest.skip("Empty.flp template not present")
    out = tmp_path / "from_fl26_empty.flp"
    res = flp_builder.build_flp(
        out,
        source_path=tpl,
        tempo=174.0,
        title="DnB Starter",
        channels=[{"name": "Amen Break", "kind": "sampler", "sample_path": r"D:\amen.wav", "mixer_track": 1}],
        patterns=[{"index": 1, "name": "Break", "notes": [{"channel": 1, "midi": 60, "start_bar": 0.0, "length_bars": 2.0}]}],
        sections=[{"name": "Drop", "bars": 8, "patterns": [1]}],
        dry_run=False,
    )
    assert res["ok"] and not res["verified"]["warnings"]
    assert res["verified"]["tempo"] == 174.0


def test_flp_build_via_compact_router(tmp_path, monkeypatch):
    monkeypatch.setenv("FLMCP_TOOLSETS", "compact")
    out = tmp_path / "via_router.flp"

    async def exercise():
        async with Client(build_app()) as client:
            res = await client.call_tool("fl_project", {
                "action": "flp_build",
                "args": {
                    "output_path": str(out),
                    "tempo": 128.0,
                    "channels": [{"name": "Kick", "kind": "sampler", "mixer_track": 1}],
                    "dry_run": True,
                },
            })
            assert not res.is_error
            assert res.structured_content["ok"] and res.structured_content["verified"]["tempo"] == 128.0

    run(exercise)
