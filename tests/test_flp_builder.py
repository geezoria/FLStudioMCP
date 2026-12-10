"""Tests for offline `.flp` song/template compilation and binary note round-trip."""

from __future__ import annotations

import struct
from pathlib import Path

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
    tpl = next(
        (
            cand
            for cand in (
                inst / "Data" / "Templates" / "Minimal" / "Empty" / "Empty.flp",
                inst / "Data" / "Templates" / "Empty" / "Empty.flp",
            )
            if cand.is_file()
        ),
        None,
    )
    if tpl is None:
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


def test_fresh_flp_binary_invariants_match_fl26_runtime(tmp_path):
    import struct

    out = tmp_path / "standalone_audio_clip.flp"
    res = flp_builder.build_flp(
        out,
        tempo=140.0,
        channels=[
            {"name": "Drums", "kind": "audio_clip", "sample_path": str(tmp_path / "drums.wav"), "mixer_track": 1},
        ],
        placements=[{"channel": 0, "track": 1, "start_bar": 1.0, "length_bars": 4.0}],
        track_names={"1": "Drums"},
        mixer_tracks={"1": "Drums"},
        dry_run=False,
    )
    assert res["ok"]
    raw = out.read_bytes()
    dlen = struct.unpack_from("<I", raw, 18)[0]
    evs = list(flp_parser._iter_raw_events(raw[22 : 22 + dlen]))
    keys = [k for k, _, _ in evs]
    # Required FL 24.2–26 structural events: build id, Song Mode (9 & 10 = 1), channel params (215 & 219),
    # 70-byte tracks (238), and exact mixer track count matching ev 103 (Master + 16 inserts + Current = 18).
    assert 159 in keys and 215 in keys and 219 in keys and 237 in keys
    ev9 = next(d for k, d, _ in evs if k == 9)
    ev10 = next(d for k, d, _ in evs if k == 10)
    assert ev9 == b"\x01" and ev10 == b"\x01"
    ev103 = struct.unpack("<H", next(d for k, d, _ in evs if k == 103))[0]
    ev236 = [d for k, d, _ in evs if k == 236]
    assert ev103 == len(ev236) == 18
    # Audio Clip offset bytes [24:32] must be (-1.0, -1.0) so FL plays the untrimmed audio clip.
    ev233 = next(d for k, d, _ in evs if k == 233)
    assert len(ev233) == 80
    assert struct.unpack_from("<ff", ev233, 24) == (-1.0, -1.0)

    # Channel clip with explicit pattern=None works identically to arrange_flp; bool channel rejected.
    res_none = flp_builder.build_flp(
        tmp_path / "explicit_none.flp",
        tempo=140.0,
        channels=[{"name": "Drums", "kind": "audio_clip", "sample_path": str(tmp_path / "drums.wav")}],
        placements=[{"channel": 0, "pattern": None, "track": 1, "start_bar": 1.0, "length_bars": 2.0}],
        dry_run=True,
    )
    assert res_none["ok"]
    with pytest.raises(ValueError, match="integer 'channel'"):
        flp_builder.build_flp(
            tmp_path / "bool_channel.flp",
            tempo=140.0,
            channels=[{"name": "Drums", "kind": "audio_clip"}],
            placements=[{"channel": True, "track": 1, "start_bar": 1.0, "length_bars": 2.0}],
            dry_run=True,
        )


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


# ---------------------------------------------------------------------------
# Patch Mine grafts, Automation Clips and mixer chains
# ---------------------------------------------------------------------------

from fl_studio_mcp import paths as _paths

_FL_INSTALL = _paths.fl_install_dir()
FL_PATCHES = (_FL_INSTALL / "Data" / "Patches") if _FL_INSTALL is not None else Path("__missing__")
SYTRUS_FST = FL_PATCHES / "Plugin presets" / "Generators" / "Sytrus" / "Default subtractive.fst"
HAS_FL_PRESETS = SYTRUS_FST.is_file() and (FL_PATCHES / "Mixer presets").is_dir()

_STATE = bytes(range(64)) * 2
_EV212 = bytes(52)


def _pid(track: int, slot: int, offset: int, base: int = 0x7000) -> int:
    return ((base + (track << 6) + slot) << 16) | offset


def _synthetic_chain(*, track_in_preset: int = 0) -> dict:
    ev225 = (struct.pack("<III", 0, _pid(track_in_preset, 0, 3), 777)
             + struct.pack("<III", 0, _pid(track_in_preset, 2, 5), 555))
    return {
        "slots": [
            {"slot": 0, "plugin": "Fruity Parametric EQ 2", "ev212": _EV212, "ev213": _STATE},
            {"slot": 2, "plugin": "Fruity Reeverb 2", "ev212": _EV212.hex(), "ev213": (b"\x07" * 40).hex(),
             "display_name": "Big Room"},
        ],
        "ev225_raw": ev225,
    }


def _mixer_preset_with_chain() -> Path | None:
    from fl_studio_mcp import patch_mine

    for f in sorted((FL_PATCHES / "Mixer presets").rglob("*.fst")):
        try:
            h = patch_mine.harvest_file(f)
        except ValueError:
            continue
        if h["mixers"] and len(h["mixers"][0]["slots"]) >= 2 and h["mixers"][0]["ev225_raw"]:
            return f
    return None


def _chains_by_track(path: Path) -> dict[int, list[str]]:
    from fl_studio_mcp import patch_mine

    return {m["mixer_track"]: [s["plugin"] for s in m["slots"]] for m in patch_mine.harvest_file(path)["mixers"]}


def _ev225_payloads(path: Path) -> list[bytes]:
    data = path.read_bytes()
    return [bytes(p) for k, p, _ in flp_parser._iter_raw_events(memoryview(data)[22:]) if k == 225]


def test_build_flp_grafts_channel_from_patch_graft_and_saved_flp(tmp_path):
    graft = {"plugin": "Sytrus", "ev212": _EV212.hex(), "ev213": _STATE.hex(), "name": "Donor"}
    out = tmp_path / "graft.flp"
    res = flp_builder.build_flp(
        out,
        channels=[
            {"name": "Lead", "patch_graft": graft, "mixer_track": 2, "color": "red"},
            {"name": "Kick", "kind": "sampler", "mixer_track": 1},
        ],
        patterns=[{"index": 1, "notes": [{"channel": 0, "midi": 60, "start_bar": 0, "length_bars": 1}]}],
        dry_run=False,
    )
    assert res["ok"] and res["verified"]["warnings"] == []
    parsed = flp_parser.inspect_flp(out)
    assert parsed["warnings"] == []
    lead = parsed["channels"][0]
    assert lead["name"] == "Lead" and lead["plugin"] == "Sytrus"

    from fl_studio_mcp import patch_mine

    back = patch_mine.extract_channel_graft(out, channel_index=0)
    assert back["ev213"] == _STATE

    # patch_path re-grafts the channel from the saved project into a new one.
    out2 = tmp_path / "regraft.flp"
    flp_builder.build_flp(out2, channels=[{"name": "Copy", "patch_path": str(out), "patch_channel_index": 0}],
                          dry_run=False)
    assert patch_mine.extract_channel_graft(out2, channel_index=0)["ev213"] == _STATE
    assert flp_parser.inspect_flp(out2)["channels"][0]["name"] == "Copy"

    with pytest.raises(ValueError, match="patch_channel_index"):
        flp_builder.build_flp(tmp_path / "bad.flp", channels=[{"patch_path": str(out), "patch_channel_index": -1}])


@pytest.mark.skipif(not HAS_FL_PRESETS, reason="FL Studio 2026 presets not installed")
def test_build_flp_grafts_real_sytrus_fst(tmp_path):
    out = tmp_path / "sytrus.flp"
    res = flp_builder.build_flp(out, channels=[{"name": "Syn", "patch_path": str(SYTRUS_FST), "mixer_track": 1}],
                                dry_run=False)
    assert res["ok"]
    parsed = flp_parser.inspect_flp(out)
    assert parsed["warnings"] == []
    assert parsed["channels"][0]["plugin"] == "Sytrus" and parsed["channels"][0]["name"] == "Syn"


def test_build_flp_automation_clip_channel(tmp_path):
    out = tmp_path / "auto.flp"
    res = flp_builder.build_flp(
        out,
        channels=[
            {"name": "Synth", "kind": "generator", "plugin": "3x Osc", "mixer_track": 1},
            {"name": "Filter Sweep", "kind": "automation_clip",
             "points": [{"bar": 0, "value": 0.0}, {"bar": 2, "value": 1.0}, {"bar": 4, "value": 0.25}]},
        ],
        placements=[{"channel": 1, "track": 3, "start_bar": 1, "length_bars": 4}],
        dry_run=False,
    )
    assert res["ok"]
    parsed = flp_parser.inspect_flp(out)
    assert parsed["warnings"] == []
    assert [c["name"] for c in parsed["channels"]] == ["Synth", "Filter Sweep"]
    clips = [c for c in parsed["arrangements"][0]["clips"] if c.get("kind") == "channel"]
    assert [(c["channel"], c["track"]) for c in clips] == [(1, 3)]
    with pytest.raises(ValueError, match="points"):
        flp_builder.build_flp(tmp_path / "x.flp", channels=[{"kind": "automation_clip", "points": []}])


def test_build_flp_mixer_chains_fresh_and_existing(tmp_path):
    from fl_studio_mcp import patch_mine

    out = tmp_path / "chains.flp"
    res = flp_builder.build_flp(
        out,
        channels=[{"name": "Kick", "kind": "sampler", "mixer_track": 1}],
        mixer_chains={"1": _synthetic_chain(), 0: _synthetic_chain(track_in_preset=4)},
        dry_run=False,
    )
    assert res["ok"]
    assert flp_parser.inspect_flp(out)["warnings"] == []
    assert _chains_by_track(out) == {0: ["Fruity Parametric EQ 2", "Fruity Reeverb 2"],
                                     1: ["Fruity Parametric EQ 2", "Fruity Reeverb 2"]}
    payloads = _ev225_payloads(out)
    assert len(payloads) == 1  # every chain merges into one ev 225
    rows = patch_mine.decode_ev225(payloads[0])
    assert sorted((r["track"], r["slot"], r["value"]) for r in rows) == [
        (0, 0, 777), (0, 2, 555), (1, 0, 777), (1, 2, 555)]

    # Existing project: add a chain on track 3 and replace the chain on track 1.
    out2 = tmp_path / "chains2.flp"
    single = {"slots": [{"slot": 1, "plugin": "Fruity Limiter", "ev212": _EV212, "ev213": b"\x05" * 24}],
              "ev225_raw": struct.pack("<III", 0, _pid(0, 1, 9), 42)}
    flp_builder.build_flp(out2, source_path=out, mixer_chains={"3": _synthetic_chain(), "1": single},
                          dry_run=False)
    assert flp_parser.inspect_flp(out2)["warnings"] == []
    chains = _chains_by_track(out2)
    assert chains[0] == ["Fruity Parametric EQ 2", "Fruity Reeverb 2"]
    assert chains[1] == ["Fruity Limiter"]
    assert chains[3] == ["Fruity Parametric EQ 2", "Fruity Reeverb 2"]
    payloads = _ev225_payloads(out2)
    assert len(payloads) == 1
    rows = sorted((r["track"], r["slot"], r["value"]) for r in patch_mine.decode_ev225(payloads[0]))
    assert rows == [(0, 0, 777), (0, 2, 555), (1, 1, 42), (3, 0, 777), (3, 2, 555)]

    with pytest.raises(ValueError, match="mixer"):
        flp_builder.build_flp(tmp_path / "bad.flp", mixer_chains={"126": _synthetic_chain()})
    with pytest.raises(ValueError):
        flp_builder.build_flp(tmp_path / "bad.flp", mixer_chains={"1": {"slots": []}})


@pytest.mark.skipif(not HAS_FL_PRESETS, reason="FL Studio 2026 presets not installed")
def test_build_flp_mixer_chain_from_real_fl26_fst(tmp_path):
    preset = _mixer_preset_with_chain()
    if preset is None:
        pytest.skip("no FL mixer preset with a multi-slot chain")
    out = tmp_path / "real_chain.flp"
    flp_builder.build_flp(
        out,
        channels=[{"name": "Syn", "patch_path": str(SYTRUS_FST), "mixer_track": 2}],
        mixer_chains={2: str(preset)},
        dry_run=False,
    )
    assert flp_parser.inspect_flp(out)["warnings"] == []
    from fl_studio_mcp import patch_mine

    expected = [s["plugin"] for s in patch_mine.harvest_file(preset)["mixers"][0]["slots"]]
    assert _chains_by_track(out)[2] == expected
    # Re-grafting the same track keeps a single, non-duplicated ev 225.
    first = _ev225_payloads(out)[0]
    out2 = tmp_path / "real_chain2.flp"
    flp_builder.build_flp(out2, source_path=out, mixer_chains={2: str(preset)}, dry_run=False)
    assert len(_ev225_payloads(out2)) == 1 and len(_ev225_payloads(out2)[0]) == len(first)


# ---------------------------------------------------------------------------
# flp_transaction: graft / automation ops
# ---------------------------------------------------------------------------


def test_transaction_graft_and_automation_ops(tmp_path):
    from fl_studio_mcp import patch_mine
    from fl_studio_mcp.flp_transaction import FlpTransactionManager

    proj = tmp_path / "Song.flp"
    flp_builder.build_flp(proj, channels=[{"name": "Kick", "kind": "sampler", "mixer_track": 1}], dry_run=False)
    donor = tmp_path / "Donor.flp"
    flp_builder.build_flp(donor, channels=[{"name": "Lead", "patch_graft": {
        "plugin": "Sytrus", "ev212": _EV212.hex(), "ev213": _STATE.hex()}}], dry_run=False)

    mgr = FlpTransactionManager()
    tx = mgr.begin(proj)["tx_id"]
    with pytest.raises(ValueError, match="exactly one"):
        mgr.queue(tx, "graft_channel")
    with pytest.raises(ValueError, match="allow_newer"):
        mgr.queue(tx, "graft_channel", patch_path=str(donor), allow_newer="yes")
    with pytest.raises(ValueError, match="mixer_track"):
        mgr.queue(tx, "graft_mixer_chain", patch_graft=_synthetic_chain())
    with pytest.raises(ValueError, match="points"):
        mgr.queue(tx, "add_automation_clip", points=[])
    with pytest.raises(ValueError, match="track"):
        mgr.queue(tx, "add_automation_clip", points=[{"bar": 0, "value": 0.5}], start_bar=2)

    mgr.queue(tx, "graft_channel", patch_path=str(donor), patch_channel_index=0, name="Grafted Lead",
              mixer_track=2)
    chain = _synthetic_chain()
    chain["ev225_raw"] = chain["ev225_raw"].hex()
    chain["slots"] = [{**s, "ev212": bytes(s["ev212"]).hex() if isinstance(s["ev212"], bytes) else s["ev212"],
                       "ev213": bytes(s["ev213"]).hex() if isinstance(s["ev213"], bytes) else s["ev213"]}
                      for s in chain["slots"]]
    mgr.queue(tx, "graft_mixer_chain", mixer_track=2, patch_graft=chain)
    mgr.queue(tx, "add_automation_clip", name="Cutoff", track=4, start_bar=2,
              points=[{"bar": 0, "value": 0.0}, {"bar": 2, "value": 1.0}])

    pv = mgr.preview(tx)
    assert pv["ok"] and pv["ops"] == ["graft_channel", "graft_mixer_chain", "add_automation_clip"]
    assert len(pv["diff"]["channels"]["added"]) == 2

    res = mgr.commit(tx, check_changed_fn=lambda: False, reopen_fn=lambda p: True)
    assert res["ok"], res
    parsed = flp_parser.inspect_flp(proj)
    assert parsed["warnings"] == []
    assert [c["name"] for c in parsed["channels"]] == ["Kick", "Grafted Lead", "Cutoff"]
    assert parsed["channels"][1]["plugin"] == "Sytrus"
    assert patch_mine.extract_channel_graft(proj, channel_index=1)["ev213"] == _STATE
    assert _chains_by_track(proj)[2] == ["Fruity Parametric EQ 2", "Fruity Reeverb 2"]
    clips = [c for c in parsed["arrangements"][0]["clips"] if c.get("kind") == "channel"]
    assert [(c["channel"], c["track"]) for c in clips] == [(2, 4)]


@pytest.mark.parametrize("bad", [True, float("nan"), float("inf"), 0, 65])
def test_transaction_begin_rejects_bad_beats_per_bar(tmp_path, bad):
    from fl_studio_mcp.flp_transaction import FlpTransactionManager

    proj = tmp_path / "Song.flp"
    flp_builder.build_flp(proj, dry_run=False)
    with pytest.raises(ValueError, match="beats_per_bar"):
        FlpTransactionManager().begin(proj, beats_per_bar=bad)
