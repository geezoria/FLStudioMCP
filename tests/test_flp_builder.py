"""Tests for offline `.flp` song/template compilation and binary note round-trip."""

from __future__ import annotations

import os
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
    # Required FL 24.2–26 structural events: build id, Song Mode (9 = 1), channel params (215 & 219),
    # 70-byte tracks (238), and exact mixer track count matching ev 103 (Master + 16 inserts + Current = 18).
    assert 159 in keys and 215 in keys and 219 in keys and 237 in keys
    ev9 = next(d for k, d, _ in evs if k == 9)
    ev10 = next(d for k, d, _ in evs if k == 10)
    assert ev9 == b"\x01" and ev10 == b"\x00"  # 10 = 1 would open the Song info window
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
        flp_builder.build_flp(tmp_path / "bad.flp", mixer_chains={"501": _synthetic_chain()})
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


def _old_slot(index: int, state: bytes = b"old-state") -> bytes:
    from fl_studio_mcp import flp_writer

    enc = flp_writer._encode_event
    return enc(201, b"Old\0") + enc(212, _EV212) + enc(213, state) + enc(98, index)


def _mixer_body(*tracks: bytes) -> bytes:
    """A bare mixer section: one `ev 236` header per track, then the project tail."""
    from fl_studio_mcp import flp_writer

    enc = flp_writer._encode_event
    return b"".join(enc(236, bytes(4)) + track for track in tracks) + enc(133, 158)


def _track_segments(body: bytes) -> list[list[tuple[int, bytes]]]:
    segments: list[list[tuple[int, bytes]]] = []
    current: list[tuple[int, bytes]] | None = None
    for key, _payload, raw in flp_parser._iter_raw_events(memoryview(body)):
        if key == 236:
            current = []
            segments.append(current)
        elif key in (225, 133):
            current = None
        elif current is not None:
            current.append((key, bytes(raw)))
    return segments


def test_mixer_chain_graft_rewrites_ev53_slot_count():
    from fl_studio_mcp import flp_writer

    enc = flp_writer._encode_event
    count2, count10 = enc(53, 2), enc(53, 10)
    name = enc(204, b"Bus\0")
    body = _mixer_body(
        count2 + _old_slot(0) + _old_slot(1),   # 0: count ahead of the slots
        _old_slot(0) + count2 + _old_slot(1),   # 1: count between the slots
        count2 + name,                          # 2: count, no slots yet
        name,                                   # 3: neither
        count2 + _old_slot(0),                  # 4: not grafted
        b"",                                    # 5: hidden Current track
    )
    chains = flp_builder._resolve_mixer_chains({t: _synthetic_chain() for t in (0, 1, 2, 3)})
    out = flp_builder._apply_mixer_chains(body, chains, unicode=True)
    segs = _track_segments(out)
    assert len(segs) == 6
    for track in (0, 1, 2, 3):
        keys = [k for k, _ in segs[track]]
        assert keys.count(98) == 10  # legacy default, including empty slots
        assert b"old-state" not in b"".join(raw for _, raw in segs[track])
    for track in (0, 1, 2):
        counts = [raw for k, raw in segs[track] if k == 53]
        assert counts == [count10], track  # one count, matching the emitted slots
        assert segs[track][0] == (53, count10)  # and it stays ahead of the slots
    assert segs[2][-1] == (204, name) and segs[3][-1] == (204, name)
    assert 53 not in [k for k, _ in segs[3]]  # no count is invented for older projects
    assert segs[4] == _track_segments(body)[4] and segs[4][0] == (53, count2)  # other tracks are untouched


def test_mixer_chain_graft_keeps_ev53_through_build_flp(tmp_path):
    from fl_studio_mcp import flp_writer

    src = tmp_path / "src.flp"
    flp_builder.build_flp(src, channels=[{"name": "Kick", "kind": "sampler", "mixer_track": 1}], dry_run=False)
    data = src.read_bytes()
    body = data[22:]
    events = list(flp_parser._iter_raw_events(memoryview(body)))
    headers = [i for i, (k, _p, _r) in enumerate(events) if k == 236]
    patched = bytearray()
    for i, (_k, _p, raw) in enumerate(events):
        patched += bytes(raw)
        if i == headers[1]:
            patched += flp_writer._encode_event(53, 3)  # FL 26.1.99: mixer track 1 declares 3 slots
    src.write_bytes(data[:18] + struct.pack("<I", len(patched)) + bytes(patched))

    out = tmp_path / "out.flp"
    res = flp_builder.build_flp(out, source_path=src, mixer_chains={1: _synthetic_chain()}, dry_run=False)
    assert res["ok"] and flp_parser.inspect_flp(out)["warnings"] == []
    assert _chains_by_track(out)[1] == ["Fruity Parametric EQ 2", "Fruity Reeverb 2"]
    counts = [bytes(raw) for k, _p, raw in flp_parser._iter_raw_events(memoryview(out.read_bytes())[22:]) if k == 53]
    assert counts == [flp_writer._encode_event(53, 10)]


def _extended_chain(last=24):
    indices = (0, 10, last) if last > 10 else (0, last)
    return {
        "slots": [{"slot": i, "plugin": f"FX {i}", "ev212": bytes(range(52)).hex(), "ev213": _STATE}
                  for i in indices],
        "ev225_raw": b"".join(struct.pack("<III", 0, _pid(8, i, 0x1F01), 100 + i) for i in (*indices, last + 1)),
    }


def test_fresh_and_patched_dynamic_mixer_tracks(tmp_path):
    from fl_studio_mcp import flp_writer, patch_mine

    enc = flp_writer._encode_event
    fresh, patched = tmp_path / "fresh.flp", tmp_path / "patched.flp"
    flp_builder.build_flp(fresh, mixer_chains={1: _extended_chain(14), 2: _synthetic_chain()},
                          patterns=[{"index": 1}], placements=[{"pattern": 1, "track": 1, "start_bar": 1,
                                                               "length_bars": 1}], dry_run=False)
    flp_builder.build_flp(patched, source_path=fresh, mixer_chains={1: _extended_chain(), 3: str(fresh)},
                          dry_run=False)
    for path, counts in [(fresh, [10, 15, 10, 10]), (patched, [10, 25, 10, 15])]:
        data = path.read_bytes()
        info = flp_parser.inspect_flp(path)
        assert info["warnings"] == [] and info["fl_version"] == "26.2.0.5858"
        assert [len(v) for k, v in flp_parser._events(memoryview(data)[22:]) if k == 233] == [88]
        segments = _track_segments(data[22:])
        [payload] = _ev225_payloads(path)
        rows = patch_mine.decode_ev225(payload)
        for track, count in enumerate(counts):
            seg = segments[track]
            assert seg[0] == (53, enc(53, count))
            assert [raw for k, raw in seg if k == 53] == [enc(53, count)]
            assert [raw for k, raw in seg if k == 98] == [enc(98, i) for i in range(count)]
            mx = info["mixer_tracks"][track]
            assert mx["slot_count"] == count
            if count > 10:
                indices = [0, 10, count - 1]
                assert mx["slots"] == [{"slot": i, "plugin": f"FX {i}"} for i in indices]
                graft = patch_mine.extract_mixer_chain_graft(path, mixer_track=track)
                assert [s["ev212"] for s in graft["slots"]] == [
                    struct.pack("<II", track, i) + bytes(range(8, 52)) for i in indices]
                assert [(r["slot"], r["value"]) for r in rows if r["track"] == track] == [
                    (i, 100 + i) for i in indices]
    assert _track_segments(fresh.read_bytes()[22:])[2] == _track_segments(patched.read_bytes()[22:])[2]


@pytest.mark.parametrize("version", ["24.2.99.4720", "25.0.0.12345", "26.1.7.5654"])
def test_legacy_projects_reject_extended_chains(tmp_path, version):
    source, donor, out = (tmp_path / name for name in ("legacy.flp", "donor.flp", "out.flp"))
    flp_builder.build_flp(source, mixer_chains={1: _synthetic_chain()}, dry_run=False)
    original = source.read_bytes().replace(b"24.2.99.4720", version.encode("ascii").ljust(12, b"\0"))
    source.write_bytes(original)
    flp_builder.build_flp(donor, mixer_chains={1: _extended_chain(10)}, dry_run=False)
    for graft in (_extended_chain(10), str(donor), {"patch_path": str(donor), "allow_newer": True}):
        with pytest.raises(ValueError, match=r"FX slots 10.24 require FL Studio 2026\.2\+"):
            flp_builder.build_flp(out, source_path=source, mixer_chains={1: graft}, dry_run=False)
        assert not out.exists() and source.read_bytes() == original
    flp_builder.build_flp(out, source_path=source, mixer_chains={1: _synthetic_chain()}, dry_run=False)
    assert out.read_bytes() == original
    assert all(53 not in dict(seg) and sum(k == 98 for k, _ in seg) == 10 for seg in _track_segments(original[22:]))


@pytest.mark.parametrize("version,count,frames,expected", [
    ((26, 1, 99), None, 10, 11),
    ((26, 2, 0), None, 0, 11),
    ((25, 0), 20, 20, 20),
    (None, None, 15, 15),
    (None, 30, 10, 25),
])
def test_extended_slot_capacity_from_version_or_existing_framing(version, count, frames, expected):
    from fl_studio_mcp import flp_writer

    enc = flp_writer._encode_event
    old = b"".join(enc(98, i) for i in range(frames))
    if count is not None:
        old += enc(53, count)  # even a misplaced count moves before the slot block
    out = flp_builder._apply_mixer_chains(_mixer_body(old, b""), {0: _extended_chain(10)},
                                          unicode=True, target_version=version)
    seg = _track_segments(out)[0]
    assert seg[0] == (53, enc(53, expected))
    assert [raw for k, raw in seg if k == 98] == [enc(98, i) for i in range(expected)]
    assert sum(k == 53 for k, _ in seg) == 1


def test_mixer_chain_graft_refuses_legacy_tracks_without_ev98():
    from fl_studio_mcp import flp_writer

    enc = flp_writer._encode_event
    legacy = enc(201, b"Old\0") + enc(212, _EV212) + enc(213, b"old-state")  # pre-FL 12: no ev 98
    chains = flp_builder._resolve_mixer_chains({1: _synthetic_chain()})
    for segment in (legacy, enc(213, b"old-state"), enc(53, 1) + enc(212, _EV212)):
        with pytest.raises(ValueError, match="requires FL Studio 12\\+ projects with ev 98"):
            flp_builder._apply_mixer_chains(_mixer_body(b"", segment, b"", b""), chains, unicode=False)
    # A track with no plugin events at all still takes the chain.
    out = flp_builder._apply_mixer_chains(_mixer_body(b"", enc(204, b"Bus\0"), b"", b""), chains, unicode=False)
    assert [k for k, _ in _track_segments(out)[1]].count(98) == 10


def test_mixer_chain_graft_refuses_pre_fl12_projects_even_on_empty_target_tracks():
    from fl_studio_mcp import flp_writer

    enc = flp_writer._encode_event
    legacy = enc(201, b"Old\0") + enc(212, _EV212) + enc(213, b"old-state")  # FL 10.9/11.x: no ev 98
    name = enc(204, b"Bus\0")
    chains = flp_builder._resolve_mixer_chains({1: _synthetic_chain()})
    # The target track is empty, but another track still holds unframed plugins.
    with pytest.raises(ValueError, match=r"requires FL Studio 12\+ projects with ev 98.*mixer track 2"):
        flp_builder._apply_mixer_chains(_mixer_body(b"", name, legacy, b""), chains, unicode=False)
    # A declared pre-FL 12 version is refused even when no track has plugins.
    for version in ((10, 9, 2), (11, 5, 1)):
        with pytest.raises(ValueError, match=r"requires FL Studio 12\+ projects.*this project is FL 1[01]\."):
            flp_builder._apply_mixer_chains(_mixer_body(b"", name, b"", b""), chains, unicode=True,
                                            target_version=version)
    out = flp_builder._apply_mixer_chains(_mixer_body(b"", name, b"", b""), chains, unicode=True,
                                          target_version=(12, 0, 0))
    assert [k for k, _ in _track_segments(out)[1]].count(98) == 10


def test_chain_ev225_of_an_fl20_project_whose_records_are_all_on_tracks_64_plus():
    from fl_studio_mcp import patch_mine

    # FL 12..24.1 use base 0x2000. Rows on tracks 64+ alone look like base 0x3000, tracks 0..63.
    stale, volume = _pid(70, 1, 0x1F01, 0x2000), _pid(64, 0, 0x1FC0, 0x2000)
    existing = struct.pack("<III", 0, stale, 9) + struct.pack("<III", 0, volume, 12800)
    assert patch_mine._ev225_base(patch_mine._ev225_records(existing)) == 0x3000  # the inference alone
    assert patch_mine._ev225_base(patch_mine._ev225_records(existing), version=(20, 9, 2)) == 0x2000
    rows = patch_mine.decode_ev225(existing, version=(20, 9, 2))
    assert [(r["track"], r["slot"], r["scope"]) for r in rows] == [(70, 1, "slot"), (64, 0, "track")]

    chains = flp_builder._resolve_mixer_chains({70: _synthetic_chain()})
    merged = flp_builder._merge_chain_ev225(existing, chains, target_version=(20, 9, 2))
    ids = sorted(struct.unpack_from("<III", merged, i)[1] for i in range(0, len(merged), 12))
    # The old slot row of track 70 goes, track 64's volume stays, and the graft keeps base 0x2000.
    assert ids == sorted([volume, _pid(70, 0, 3, 0x2000), _pid(70, 2, 5, 0x2000)])


@pytest.mark.parametrize("note", [
    {"time_bars": 0},
    {"midi": None},
    {"midi": "C5"},
    {"midi": True},
    {"midi": [60]},
    {"midi": float("nan")},
])
def test_pattern_notes_need_a_numeric_midi(note):
    with pytest.raises(ValueError, match=r"Pattern 1 note needs a numeric `midi` 0\.\.127"):
        flp_builder._encode_pattern_events({"index": 1, "notes": [note]}, ppq=96, beats_per_bar=4.0)
    with pytest.raises(ValueError, match="notes must be objects"):
        flp_builder._encode_pattern_events({"index": 1, "notes": [60]}, ppq=96, beats_per_bar=4.0)
    assert flp_builder._encode_pattern_events({"index": 1, "notes": [{"midi": 60.0}]}, ppq=96, beats_per_bar=4.0)


@pytest.mark.parametrize("version,base", [
    ((20, 9, 2), 0x2000),
    ((24, 1, 99), 0x2000),
    ((24, 2), 0x7000),
    ((26, 1, 7), 0x7000),
    (None, 0x7000),
    ((), 0x7000),
])
def test_chain_ev225_base_follows_the_target_version(version, base):
    chains = flp_builder._resolve_mixer_chains({2: _synthetic_chain()})
    merged = flp_builder._merge_chain_ev225(b"", chains, target_version=version)
    ids = sorted(struct.unpack_from("<III", merged, i)[1] for i in range(0, len(merged), 12))
    assert ids == sorted([_pid(2, 0, 3, base), _pid(2, 2, 5, base)])


def test_chain_ev225_keeps_the_base_existing_records_use():
    chains = flp_builder._resolve_mixer_chains({2: _synthetic_chain()})
    existing = struct.pack("<III", 0, _pid(1, 0, 4, 0x2000), 9)
    merged = flp_builder._merge_chain_ev225(existing, chains, target_version=(26, 1, 7))
    ids = sorted(struct.unpack_from("<III", merged, i)[1] for i in range(0, len(merged), 12))
    assert ids == sorted([_pid(1, 0, 4, 0x2000), _pid(2, 0, 3, 0x2000), _pid(2, 2, 5, 0x2000)])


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


# --- fsc_scores: note validation and durable writes ---------------------------------------


@pytest.mark.parametrize(
    ("note", "message"),
    [
        ({"midi": None, "time": 0}, r"note 1 needs a `midi` key"),
        ({"time": 0}, r"note 1 needs a `midi` key"),
        ({"midi": "C5", "time": 0}, r"note 1 `midi` must be an integer 0\.\.127, got 'C5'"),
        ({"midi": [60], "time": 0}, r"note 1 `midi` must be an integer 0\.\.127"),
    ],
)
def test_score_notes_without_a_usable_midi_raise_value_error(tmp_path, note, message):
    from fl_studio_mcp import fsc_scores

    notes = [{"midi": 60, "time": 0}, note]
    with pytest.raises(ValueError, match=message):
        fsc_scores.encode_score_notes(notes)
    with pytest.raises(ValueError, match=message):
        fsc_scores.write_fsc(tmp_path / "bad.fsc", notes)
    assert list(tmp_path.iterdir()) == []  # nothing staged for a rejected Score


def test_write_fsc_syncs_the_score_before_replacing_the_target(tmp_path, monkeypatch):
    from fl_studio_mcp import fsc_scores

    out = tmp_path / "Lead.fsc"
    out.write_bytes(b"previous score")
    events: list[tuple[str, object]] = []
    real_fsync, real_replace = os.fsync, os.replace

    def fsync(fd):
        # The whole Score is already flushed to the staged file when it is synced.
        staged = [p for p in tmp_path.iterdir() if p != out]
        events.append(("fsync", [p.stat().st_size for p in staged]))
        return real_fsync(fd)

    def replace(src, dst):
        events.append(("replace", Path(dst)))
        return real_replace(src, dst)

    monkeypatch.setattr(fsc_scores.os, "fsync", fsync)
    monkeypatch.setattr(fsc_scores.os, "replace", replace)
    res = fsc_scores.write_fsc(out, [{"midi": 60, "time": 0}, {"midi": 64, "time": 1}])
    assert res["ok"] and res["note_count"] == 2
    assert events == [("fsync", [res["bytes"]]), ("replace", out)]
    assert out.stat().st_size == res["bytes"] and list(tmp_path.iterdir()) == [out]
    assert [n["midi"] for n in fsc_scores.read_fsc(out)["notes"]] == [60, 64]


def test_flp_parser_late_ev53_never_shrinks_observed_slot_count(tmp_path):
    from fl_studio_mcp import flp_parser, flp_writer

    enc = flp_writer._encode_event
    # Mixer track 0 has an occupied slot at index 14 followed by a smaller late ev 53 = 10.
    slot_block = (
        enc(201, "LateFX".encode("utf-16-le") + b"\0\0")
        + enc(212, struct.pack("<II", 0, 14) + bytes(44))
        + enc(98, 14)
        + enc(53, 10)
    )
    body = enc(199, b"26.2.0.5858\0") + _mixer_body(slot_block, b"")
    flp = tmp_path / "late_ev53.flp"
    flp.write_bytes(b"FLhd" + struct.pack("<IHHH", 6, 0, 0, 96) + b"FLdt" + struct.pack("<I", len(body)) + body)
    info = flp_parser.inspect_flp(flp)
    assert info["ok"] is True
    assert info["mixer_tracks"][0]["slot_count"] == 15
    assert info["mixer_tracks"][0]["slots"] == [{"slot": 14, "plugin": "LateFX"}]


# ---------------------------------------------------------------------------
# Full note fields, time signatures and replace_patterns
# ---------------------------------------------------------------------------


def _first_event(path: Path, key: int) -> int | None:
    for k, payload, _raw in flp_parser._iter_raw_events(memoryview(path.read_bytes())[22:]):
        if k == key:
            return int.from_bytes(payload, "little")
    return None


def _note_records(path: Path, pattern: int) -> list[tuple]:
    cur = None
    out = []
    for k, payload, _raw in flp_parser._iter_raw_events(memoryview(path.read_bytes())[22:]):
        if k == 65:
            cur = int.from_bytes(payload, "little")
        elif k in (64, 99, 233, 236):
            cur = None
        elif k == 224 and cur == pattern:
            raw = bytes(payload)
            out += [struct.unpack_from("<IHHIHHBBBBBBBB", raw, i) for i in range(0, len(raw), 24)]
    return out


def test_pattern_notes_forward_every_24_byte_field(tmp_path):
    out = tmp_path / "fields.flp"
    flp_builder.build_flp(out, channels=[{"name": "Lead", "kind": "sampler"}], patterns=[{
        "index": 1, "notes": [{"channel": 0, "midi": 64, "start_bar": 0, "length_bars": 0.25, "fine_pitch": 150,
                               "release": 20, "mod_x": 7, "mod_y": 250, "group": 3}]}], dry_run=False)
    (rec,) = _note_records(out, 1)
    assert rec[4] == 64 and rec[5] == 3 and rec[6] == 150 and rec[8] == 20
    assert rec[12] == 7 and rec[13] == 250


@pytest.mark.parametrize("field,value", [("fine_pitch", 241), ("release", -1), ("mod_x", 256), ("group", "a")])
def test_pattern_note_fields_are_validated(tmp_path, field, value):
    note = {"channel": 0, "midi": 60, "start_bar": 0, "length_bars": 0.25, field: value}
    with pytest.raises(ValueError, match=field):
        flp_builder.build_flp(tmp_path / "bad.flp", channels=[{"name": "A"}], patterns=[{"index": 1, "notes": [note]}])


@pytest.mark.parametrize("bpb,expected", [(3.5, (7, 8)), (3.0, (3, 4)), (4.0, (4, 4)), (2.5, (5, 8)),
                                          (6.0, (6, 4)), (1.75, (7, 16))])
def test_time_signature_derived_from_beats_per_bar(tmp_path, bpb, expected):
    assert flp_builder.time_signature_for(bpb) == expected
    out = tmp_path / "sig.flp"
    flp_builder.build_flp(out, beats_per_bar=bpb, dry_run=False)
    assert (_first_event(out, 17), _first_event(out, 18)) == expected


def test_explicit_time_signature_and_inconsistency(tmp_path):
    out = tmp_path / "seven.flp"
    flp_builder.build_flp(out, beats_per_bar=None, time_sig_num=7, time_sig_den=8, dry_run=False)
    assert (_first_event(out, 17), _first_event(out, 18)) == (7, 8)
    assert flp_builder.resolve_time_signature(None, 7, 8) == (3.5, 7, 8)
    with pytest.raises(ValueError):
        flp_builder.build_flp(tmp_path / "x.flp", beats_per_bar=4.0, time_sig_num=7, time_sig_den=8)
    with pytest.raises(ValueError):
        flp_builder.build_flp(tmp_path / "x.flp", time_sig_num=7, time_sig_den=3)


def test_enrich_keeps_or_sets_the_time_signature(tmp_path):
    src = tmp_path / "src.flp"
    flp_builder.build_flp(src, beats_per_bar=3.0, dry_run=False)
    kept = tmp_path / "kept.flp"
    flp_builder.build_flp(kept, source_path=src, tempo=99, dry_run=False)
    assert (_first_event(kept, 17), _first_event(kept, 18)) == (3, 4)
    changed = tmp_path / "changed.flp"
    flp_builder.build_flp(changed, source_path=src, beats_per_bar=None, time_sig_num=5, time_sig_den=8, dry_run=False)
    assert (_first_event(changed, 17), _first_event(changed, 18)) == (5, 8)


def test_replace_patterns_rewrites_notes_and_name_only(tmp_path):
    src = tmp_path / "src.flp"
    flp_builder.build_flp(src, channels=[{"name": "A"}, {"name": "B"}], patterns=[
        {"index": 1, "name": "Keep", "notes": [{"channel": 0, "midi": 60, "start_bar": 0, "length_bars": 0.25}]},
        {"index": 2, "name": "Old", "notes": [{"channel": 1, "midi": 40, "start_bar": 0, "length_bars": 0.25}]},
    ], dry_run=False)
    out = tmp_path / "out.flp"
    flp_builder.build_flp(out, source_path=src, replace_patterns=[{"index": 2, "name": "New", "notes": [
        {"channel": 1, "midi": 43, "start_bar": 0.5, "length_bars": 0.5, "fine_pitch": 100}]}], dry_run=False)
    pats = {p["index"]: p for p in flp_parser.inspect_flp(out)["patterns"]}
    assert pats[1]["name"] == "Keep" and _note_records(out, 1) == _note_records(src, 1)
    assert pats[2]["name"] == "New" and [n["midi"] for n in pats[2]["notes"]] == [43]
    assert _note_records(out, 2)[0][6] == 100
    cleared = tmp_path / "cleared.flp"
    flp_builder.build_flp(cleared, source_path=src, replace_patterns=[{"index": 1, "notes": []}], dry_run=False)
    assert _note_records(cleared, 1) == []
    with pytest.raises(ValueError, match="does not exist|not exist|missing|unknown"):
        flp_builder.build_flp(tmp_path / "x.flp", source_path=src, replace_patterns=[{"index": 9, "notes": []}])
    with pytest.raises(ValueError):
        flp_builder.build_flp(tmp_path / "x.flp", replace_patterns=[{"index": 1, "notes": []}])


# ---------------------------------------------------------------------------
# Zero-Silence Factory Generator Auto-Graft
# ---------------------------------------------------------------------------


def _write_factory_fst(root: Path, plugin_folder: str, filename: str, plugin: str, state: bytes) -> Path:
    from fl_studio_mcp import flp_writer

    enc = flp_writer._encode_event
    s_enc = flp_writer._encode_string
    body = (
        enc(199, b"24.2.0.4500\x00")
        + enc(28, 3)
        + enc(201, s_enc(plugin, True))
        + enc(212, bytes(52))
        + enc(203, s_enc(Path(filename).stem, True))
        + enc(155, 0)
        + enc(128, 0x112233)
        + enc(213, state)
    )
    container = b"FLhd" + struct.pack("<IHHH", 6, 48, 0, 96) + b"FLdt" + struct.pack("<I", len(body)) + body
    target = root / "Generators" / plugin_folder
    target.mkdir(parents=True, exist_ok=True)
    path = target / filename
    path.write_bytes(container)
    return path


def _ev213_blobs(path: Path) -> list[bytes]:
    raw = path.read_bytes()
    dlen = struct.unpack_from("<I", raw, 18)[0]
    return [bytes(p) for k, p, _ in flp_parser._iter_raw_events(memoryview(raw)[22 : 22 + dlen]) if k == 213]


def _channel_colors(path: Path) -> list[int]:
    raw = path.read_bytes()
    dlen = struct.unpack_from("<I", raw, 18)[0]
    return [int.from_bytes(p, "little") for k, p, _ in flp_parser._iter_raw_events(memoryview(raw)[22 : 22 + dlen]) if k == 128]


def test_build_flp_auto_grafts_factory_generator_and_preserves_metadata(tmp_path, monkeypatch):
    from fl_studio_mcp import factory_patches

    presets = tmp_path / "factory_presets"
    osc_state = b"\xDE\xAD\xBE\xEF" * 16
    _write_factory_fst(presets, "3x Osc", "Default.fst", "3x Osc", osc_state)
    monkeypatch.setenv("FLMCP_FL_PRESET_DIR", str(presets))
    factory_patches.clear_cache()

    out = tmp_path / "auto_graft.flp"
    res = flp_builder.build_flp(
        out,
        tempo=132.0,
        channels=[
            {"name": "Acid Lead", "kind": "generator", "plugin": "3xOsc", "mixer_track": 4, "color": "#30B8E0"},
        ],
        dry_run=False,
    )
    assert res["ok"] is True
    assert res["warnings"] == []
    assert res["verified"]["warnings"] == []
    assert osc_state in _ev213_blobs(out)
    parsed = flp_parser.inspect_flp(out)
    assert parsed["channels"][0]["name"] == "Acid Lead"
    assert parsed["channels"][0]["plugin"] == "3x Osc"
    assert parsed["channels"][0]["mixer_track"] == 4
    # #30B8E0 RGB -> 0xE0B830 BGR
    assert _channel_colors(out)[0] == 0xE0B830

    # Also applies when enriching an existing .flp copy-on-write.
    enriched = tmp_path / "auto_graft_enriched.flp"
    res_e = flp_builder.build_flp(
        enriched,
        source_path=out,
        channels=[
            {"name": "Sub Bass", "kind": "generator", "plugin": "3x Osc", "mixer_track": 5, "color": "purple"},
        ],
        dry_run=False,
    )
    assert res_e["ok"] is True and res_e["warnings"] == []
    assert _ev213_blobs(enriched).count(osc_state) == 2
    parsed_e = flp_parser.inspect_flp(enriched)
    assert parsed_e["channels"][1]["name"] == "Sub Bass"
    assert parsed_e["channels"][1]["mixer_track"] == 5


def test_build_flp_warns_on_bare_generator_when_missing_or_disabled(tmp_path, monkeypatch):
    from fl_studio_mcp import factory_patches

    presets = tmp_path / "factory_presets"
    osc_state = b"\xCA\xFE\xBA\xBE" * 16
    _write_factory_fst(presets, "3x Osc", "Default.fst", "3x Osc", osc_state)
    monkeypatch.setenv("FLMCP_FL_PRESET_DIR", str(presets))
    factory_patches.clear_cache()

    # 1. Explicit auto_graft_factory=False emits bare ev 201 (no ev 213) + truthful warning.
    bare = tmp_path / "bare_disabled.flp"
    res_bare = flp_builder.build_flp(
        bare,
        channels=[{"name": "Lead", "kind": "generator", "plugin": "3x Osc", "mixer_track": 2}],
        auto_graft_factory=False,
        dry_run=False,
    )
    assert res_bare["ok"] is True
    assert res_bare["verified"]["warnings"] == []
    assert _ev213_blobs(bare) == []
    assert res_bare["warnings"] == [
        "Channel 'Lead' (generator '3x Osc') has no .fst plugin state (ev 213) and will load "
        "silent in FL Studio 2026; pass patch_path/patch_graft or index FL's factory presets with Patch Mine."
    ]
    assert flp_parser.inspect_flp(bare)["channels"][0]["plugin"] == "3x Osc"

    # 2. Unknown third-party plugin / missing FL install emits bare ev 201 + warning.
    monkeypatch.setenv("FLMCP_FL_PRESET_DIR", "")
    factory_patches.clear_cache()
    missing = tmp_path / "bare_missing.flp"
    res_miss = flp_builder.build_flp(
        missing,
        channels=[{"name": "Supersaw", "kind": "generator", "plugin": "Serum", "mixer_track": 3}],
        dry_run=False,
    )
    assert res_miss["ok"] is True
    assert _ev213_blobs(missing) == []
    assert res_miss["warnings"] == [
        "Channel 'Supersaw' (generator 'Serum') has no .fst plugin state (ev 213) and will load "
        "silent in FL Studio 2026; pass patch_path/patch_graft or index FL's factory presets with Patch Mine."
    ]

    # 3. Enriching with missing factory preset also keeps bare ev 201 and reports warning.
    enriched_bare = tmp_path / "enriched_bare.flp"
    res_eb = flp_builder.build_flp(
        enriched_bare,
        source_path=missing,
        channels=[{"name": "Keys", "kind": "generator", "plugin": "FL Keys", "mixer_track": 4}],
        dry_run=False,
    )
    assert res_eb["ok"] is True
    assert _ev213_blobs(enriched_bare) == []
    assert len(res_eb["warnings"]) == 1 and "FL Keys" in res_eb["warnings"][0]


def test_fresh_build_uses_default_target_version_and_forwards_graft_warnings(tmp_path, monkeypatch):
    from fl_studio_mcp import factory_patches, flp_writer

    assert flp_builder.default_target_version() == (24, 2, 99)
    assert flp_builder.default_target_version(dynamic=True) == (26, 2, 0)

    def _mk_ver_fst(dest: Path, plugin: str, state: bytes, ver: str, sample_path: str | None = None) -> Path:
        enc = flp_writer._encode_event
        s_enc = flp_writer._encode_string
        body = (
            enc(199, ver.encode("ascii") + b"\x00")
            + enc(28, 3)
            + enc(201, s_enc(plugin, True))
            + enc(212, bytes(52))
            + enc(203, s_enc(dest.stem, True))
            + enc(155, 0)
            + enc(128, 0x112233)
            + enc(213, state)
        )
        if sample_path:
            body += enc(196, s_enc(sample_path, True))
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_bytes(b"FLhd" + struct.pack("<IHHH", 6, 48, 0, 96) + b"FLdt" + struct.pack("<I", len(body)) + body)
        return dest

    fl_root = tmp_path / "FL Studio 2026"
    newer_state = b"\x25" * 32
    compat_state = b"\x21" * 32
    _mk_ver_fst(
        fl_root / "Data" / "Patches" / "Plugin database" / "Generators" / "Synth classic" / "FLEX.fst",
        "FLEX",
        newer_state,
        "25.2.99.5000",
    )
    _mk_ver_fst(
        fl_root / "Data" / "System" / "FLEX.fst",
        "FLEX",
        compat_state,
        "21.0.0.1",
        sample_path=str(tmp_path / "definitely_missing_sample.wav"),
    )
    monkeypatch.setenv("FLMCP_FL_PRESET_DIR", str(fl_root))
    factory_patches.clear_cache()

    out = tmp_path / "fresh_flex.flp"
    res = flp_builder.build_flp(
        out,
        channels=[
            {"name": "Keys", "kind": "generator", "plugin": "FLEX", "mixer_track": 1},
            {
                "name": "Grafted",
                "patch_graft": {
                    "ok": True,
                    "plugin": "Sytrus",
                    "ev212": _EV212,
                    "ev213": _STATE,
                    "warnings": ["Explicit graft warning"],
                },
            },
        ],
        dry_run=False,
    )
    assert res["ok"] is True
    blobs = _ev213_blobs(out)
    # Picked FL 21.0 Data/System/FLEX.fst rather than incompatible 25.2.99 preset!
    assert compat_state in blobs and newer_state not in blobs
    # Both auto-graft warnings and explicit patch_graft warnings were forwarded.
    assert any("definitely_missing_sample.wav" in w for w in res["warnings"])
    assert "Explicit graft warning" in res["warnings"]


def test_sampler_volume_envelope_and_channel_volume_db_curve(tmp_path):
    from fl_studio_mcp import flp_preview

    out = tmp_path / "env_and_vol.flp"
    res = flp_builder.build_flp(
        out,
        channels=[
            {
                "name": "GatedSub",
                "kind": "sampler",
                "volume_db": -6.0,
                "envelope": {"attack_ms": 5.0, "hold_ms": 20.0, "decay_ms": 50.0, "sustain": 0.5, "release_ms": 30.0},
            },
            {"name": "HotChan", "kind": "sampler", "volume_db": 7000.0},
        ],
        mixer_tracks={1: {"name": "HotMix", "volume_db": 7000.0}},
        dry_run=False,
    )
    assert res["ok"] is True

    # Verify ev 10 (FL_ShowInfo) is 0 on fresh builds so FL doesn't pop Song info.
    raw = out.read_bytes()
    dt = memoryview(raw)[22:]
    ev_list = list(flp_parser._events(dt))
    ev10 = [int.from_bytes(v, "little") for k, v in ev_list if k == 10]
    assert ev10 == [0]

    # Verify ev 218 volume envelope (2nd ev 218 of channel 0) has enabled=1 and sustain=64.
    ev218s = [v for k, v in ev_list if k == 218]
    vol_env_words = struct.unpack("<17i", ev218s[1])
    assert vol_env_words[1] == 1
    assert vol_env_words[6] == 64
    assert vol_env_words[3] == flp_builder._envelope_time(5.0)
    assert vol_env_words[7] == flp_builder._envelope_time(30.0)

    # Verify measured channel volume curve and clamping without OverflowError.
    assert flp_builder._db_to_channel_volume(0.0) == pytest.approx(1.0, abs=1e-6)
    assert flp_builder._db_to_channel_volume(7000.0) == 1.28
    assert flp_builder._db_to_fader_pos(7000.0) == 1.0
    v_minus6 = flp_builder._db_to_channel_volume(-6.0)
    assert flp_preview._fl_channel_gain(v_minus6) == pytest.approx(10.0 ** (-6.0 / 20.0), rel=1e-5)
    assert flp_preview._fl_channel_gain(float("nan")) == 0.0
    assert flp_preview._fl_channel_gain(1e9) == flp_preview._fl_channel_gain(1.3)

    # Invalid envelopes fail loudly.
    for bad_env in (
        {"unknown_key": 1.0},
        {"attack_ms": -1.0},
        {"sustain": 1.5},
        {"release_ms": float("nan")},
        {"attack_ms": True},
        "on",
    ):
        with pytest.raises(ValueError, match="envelope"):
            flp_builder._encode_volume_envelope(bad_env, "Sub")


def test_mixer_chains_real_units_round_trip_and_extra_keys_rejected(tmp_path):
    from fl_studio_mcp import fx_states

    fresh = tmp_path / "fx_fresh.flp"
    chain = [
        {"plugin": "Fruity Parametric EQ 2", "params": {"bands": [{"type": "high pass", "freq_hz": 40}], "main_level_db": -1.5}},
        {"plugin": "Fruity Limiter", "params": {"gain_db": 3.0, "ceiling_db": -0.3}},
    ]
    res = flp_builder.build_flp(
        fresh,
        channels=[{"name": "Kick", "kind": "sampler", "mixer_track": 1}],
        mixer_chains={0: {"effects": chain}},
        dry_run=False,
    )
    assert res["ok"] is True

    # Read back the ev 213 states on Master and decode them in real units.
    blobs = _ev213_blobs(fresh)
    assert len(blobs) == 2
    eq_back = fx_states.decode("Fruity Parametric EQ 2", blobs[0])
    lim_back = fx_states.decode("Fruity Limiter", blobs[1])
    assert eq_back["band1_type"] == "high pass"
    assert eq_back["band1_freq_hz"] == pytest.approx(40.0, rel=0.01)
    assert eq_back["main_level_db"] == -1.5
    assert lim_back["gain_db"] == pytest.approx(3.0, abs=0.05)
    assert lim_back["ceiling_db"] == pytest.approx(-0.3, abs=0.05)

    # Enriching an existing project with a real-unit mixer chain replaces the slots cleanly.
    enriched = tmp_path / "fx_enriched.flp"
    res2 = flp_builder.build_flp(
        enriched,
        source_path=fresh,
        mixer_chains={0: [{"plugin": "Fruity Balance", "params": {"volume_db": -3.0}}]},
        dry_run=False,
    )
    assert res2["ok"] is True
    blobs2 = _ev213_blobs(enriched)
    assert len(blobs2) == 1
    assert fx_states.decode("Fruity Balance", blobs2[0])["volume_db"] == pytest.approx(-3.0, abs=0.1)

    # Dict with "effects" must not silently ignore extra keys.
    with pytest.raises(ValueError, match="extra key"):
        flp_builder.build_flp(
            tmp_path / "bad_chain.flp",
            mixer_chains={0: {"effects": [{"plugin": "eq"}], "patch_path": "ignored.fst"}},
            dry_run=True,
        )
