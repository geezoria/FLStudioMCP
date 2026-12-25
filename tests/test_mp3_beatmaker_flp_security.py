"""Wave MP3-3 verification suite: Beatmaker Genre Unity, Studio Preset/Mix Polish,
HPF Warnings, and Security (`MP2-SEC-2` HIGH + `MP2-SEC-6` LOW).
"""

from __future__ import annotations

import importlib.util
import math
import struct
import time
import wave
from pathlib import Path
from typing import Any

import pytest

from fl_studio_mcp import (
    audio_synth,
    factory_patches,
    flp_builder,
    flp_parser,
    flp_preview,
    flp_transaction,
    fx_chains,
    kit_builder,
    variations,
)
from fl_studio_mcp.tools import audio as audio_tools
from fl_studio_mcp.tools import generators as generator_tools
from fl_studio_mcp.tools import project as project_tools

HAS_DSP = all(importlib.util.find_spec(m) is not None for m in ("numpy", "scipy", "soundfile"))
needs_dsp = pytest.mark.skipif(not HAS_DSP, reason="needs numpy, scipy, and soundfile")

if HAS_DSP:
    import numpy as np
    import soundfile as sf


class _ToolCollector:
    """Minimal registrar capturing tool functions by name without starting MCP."""

    def __init__(self) -> None:
        self.tools: dict[str, Any] = {}

    def read(self, _title: str, **_kw: Any):
        def _wrap(fn: Any) -> Any:
            self.tools[fn.__name__] = fn
            return fn

        return _wrap

    def write(self, _title: str, **_kw: Any):
        def _wrap(fn: Any) -> Any:
            self.tools[fn.__name__] = fn
            return fn

        return _wrap


@pytest.fixture(autouse=True)
def _no_leaked_state(monkeypatch: pytest.MonkeyPatch) -> None:
    """Keep this test module from ever leaking persisted files into ~/.flmcp/state."""
    monkeypatch.setenv("FLMCP_PERSIST_STATE", "0")


@pytest.fixture
def gen_tools() -> dict[str, Any]:
    reg = _ToolCollector()
    generator_tools.register(reg)  # type: ignore[arg-type]
    return reg.tools


@pytest.fixture
def proj_tools() -> dict[str, Any]:
    reg = _ToolCollector()
    project_tools.register(reg)  # type: ignore[arg-type]
    return reg.tools


@pytest.fixture
def aud_tools() -> dict[str, Any]:
    reg = _ToolCollector()
    audio_tools.register(reg)  # type: ignore[arg-type]
    return reg.tools


def _read_smpl_chunk(wav_path: Path) -> tuple[int, tuple[int, ...]] | None:
    raw = wav_path.read_bytes()
    pos = 12
    while pos + 8 <= len(raw):
        cid = raw[pos : pos + 4]
        sz = struct.unpack_from("<I", raw, pos + 4)[0]
        if cid == b"smpl":
            return 8 + sz, struct.unpack_from("<9I", raw, pos + 8)
        pos += 8 + sz + (sz & 1)
    return None


def _sample_chords() -> list[dict[str, Any]]:
    return [
        {"midi": m, "time_bars": float(b), "duration_bars": 1.0, "velocity": 0.8}
        for b in range(4)
        for m in (53, 56, 60, 65)
    ]


# ===========================================================================
# 1. MP2-SEC-2 HIGH + MP2-SEC-6 LOW
# ===========================================================================


@needs_dsp
def test_mp2_sec2_dry_run_never_writes_audition_wavs(gen_tools, tmp_path):
    out_dir = tmp_path / "should_not_exist"
    res = gen_tools["gen_compose_variations"](
        role="harmony_pad",
        count=3,
        target_channel=None,
        source_notes=_sample_chords(),
        bars=2,
        audition=True,
        output_dir=str(out_dir),
        dry_run=True,
    )
    assert res["ok"] is True
    assert res["dry_run"] is True
    assert not out_dir.exists()
    assert "audition_mode" not in res
    assert all(not t.get("audio_path") for t in res["takes"])


@needs_dsp
def test_mp2_sec2_allowed_dirs_blocks_default_temp_dir_and_confinement(gen_tools, tmp_path, monkeypatch):
    allowed = tmp_path / "allowed_only"
    allowed.mkdir()
    monkeypatch.setenv("FLMCP_ALLOWED_DIRS", str(allowed))

    # Even with output_dir=None, %TEMP%\fLMCP_takes must NOT bypass FLMCP_ALLOWED_DIRS!
    with pytest.raises(ValueError, match="FLMCP_ALLOWED_DIRS"):
        gen_tools["gen_compose_variations"](
            role="bass_locked",
            count=2,
            target_channel=None,
            source_notes=_sample_chords(),
            bars=2,
            audition=True,
            output_dir=None,
            dry_run=False,
        )

    # Direct _confine_wav_in_dir rejects directory escape filenames via normpath + startswith.
    with pytest.raises(ValueError, match="escapes directory"):
        generator_tools._confine_wav_in_dir(allowed, "../escape.wav")

    # Inside allowed dir succeeds cleanly.
    g_dir, g_wav = generator_tools._confine_wav_in_dir(allowed, "take_ok.wav")
    assert g_dir == allowed.resolve()
    assert g_wav.parent == allowed.resolve()

    # Live capture path (_capture_take) also enforces FLMCP_ALLOWED_DIRS when output_dir=None!
    class _FakeBridge:
        def call(self, action: str, **_kw: Any) -> dict[str, Any]:
            return {"ok": True}

    monkeypatch.setattr(generator_tools, "get_client", lambda: _FakeBridge())
    with pytest.raises(ValueError, match="FLMCP_ALLOWED_DIRS"):
        gen_tools["gen_compose_variations"](
            role="bass_locked",
            count=2,
            target_channel=0,
            source_notes=_sample_chords(),
            bars=2,
            audition=True,
            output_dir=None,
            dry_run=False,
        )


def test_mp2_sec2_variations_input_note_caps():
    too_many = [{"midi": 60, "time_bars": 0.0, "duration_bars": 0.25, "velocity": 0.8}] * 8193
    with pytest.raises(ValueError, match="source_notes.*8192"):
        variations.generate_compose_variations(
            role="countermelody",
            count=2,
            source_notes=too_many,
            bars=2,
            dry_run=True,
            store=variations.TakesStore(),
        )
    with pytest.raises(ValueError, match="kick_notes.*8192"):
        variations.generate_compose_variations(
            role="bass_locked",
            count=2,
            source_notes=_sample_chords(),
            kick_notes=too_many,
            bars=2,
            dry_run=True,
            store=variations.TakesStore(),
        )


@needs_dsp
@pytest.mark.timing
def test_mp2_sec2_offline_audition_finite_validation_cap_speed_sr_and_loudness(tmp_path):
    # 1. Non-finite time_bars / duration_bars rejected with clear ValueError.
    for bad_note in (
        {"midi": 60, "time_bars": float("nan"), "duration_bars": 0.25, "velocity": 0.8},
        {"midi": 60, "time_bars": float("inf"), "duration_bars": 0.25, "velocity": 0.8},
        {"midi": 60, "time_bars": 0.0, "duration_bars": float("inf"), "velocity": 0.8},
        {"midi": 60, "time_bars": True, "duration_bars": 0.25, "velocity": 0.8},
    ):
        with pytest.raises(ValueError, match="finite"):
            generator_tools._synth_offline_take_wav(
                {"label": "bad", "seed": 1, "notes": [bad_note]},
                role="bass_locked",
                bars=2,
                dest_dir=tmp_path,
            )

    # 2. 44100 Hz SR + normalized loudness across all 4 roles (harmony_pad in -16..-12 dBFS RMS, 0 clips!).
    drums = [
        {"midi": 36 if s % 4 == 0 else 42, "time_bars": b + s / 16.0, "duration_bars": 0.0625, "velocity": 0.85}
        for b in range(4)
        for s in range(0, 16, 2)
    ]
    for role in ("bass_locked", "countermelody", "harmony_pad", "drum_variation"):
        res = variations.generate_compose_variations(
            role=role,
            count=2,
            source_notes=drums if role == "drum_variation" else _sample_chords(),
            bars=4,
            dry_run=True,
            store=variations.TakesStore(),
        )
        wav = generator_tools._synth_offline_take_wav(
            res["takes"][0],
            role=role,
            bars=4,
            dest_dir=tmp_path,
        )
        assert wav is not None and wav.is_file()
        y, sr = sf.read(str(wav), dtype="float64")
        assert sr == 44100
        rms_db = 20.0 * math.log10(max(1e-9, float(np.sqrt(np.mean(y ** 2)))))
        pk_db = 20.0 * math.log10(max(1e-9, float(np.max(np.abs(y)))))
        assert int(np.sum(np.abs(y) >= 0.9999)) == 0
        assert pk_db <= -1.4
        if role == "harmony_pad":
            assert -16.0 <= rms_db <= -12.0, f"harmony_pad RMS out of range: {rms_db:.2f} dBFS"
            assert pk_db <= -2.9

    # 3. Quadratic DoS killed: 320 carriers + 200 slides capped and bisect-indexed cleanly (well under 1s).
    stress_notes = [
        {"midi": 41 + (i % 12), "time_bars": (i % 64) * 0.0625, "duration_bars": 0.0625, "velocity": 0.8}
        for i in range(320)
    ] + [
        {"midi": 53, "time_bars": (i % 64) * 0.0625 + 0.01, "duration_bars": 0.03, "velocity": 0.8, "slide": True}
        for i in range(200)
    ]
    t0 = time.perf_counter()
    p_stress = generator_tools._synth_offline_take_wav(
        {"label": "stress", "seed": 7, "notes": stress_notes},
        role="bass_locked",
        bars=4,
        dest_dir=tmp_path,
    )
    elapsed = time.perf_counter() - t0
    assert p_stress is not None and p_stress.is_file()
    assert elapsed < 1.0, f"Stress render too slow: {elapsed:.3f}s"


def test_mp2_sec2_guided_value_errors_and_sec6_scale_octaves_and_tx_persistence(gen_tools, tmp_path, monkeypatch):
    # Guided ValueError (NOT bare KeyError) listing valid qualities / scales.
    with pytest.raises(ValueError, match="valid qualities"):
        gen_tools["gen_chord_notes"](root="C4", quality="not_a_chord")
    with pytest.raises(ValueError, match="valid scales"):
        gen_tools["gen_scale_notes"](root="C4", scale="not_a_scale")
    with pytest.raises(ValueError, match="valid scales"):
        gen_tools["gen_emit_chord_progression"](scale="not_a_scale", dry_run=True)
    with pytest.raises(ValueError, match="valid scales"):
        gen_tools["gen_emit_melody"](scale="not_a_scale", dry_run=True)
    with pytest.raises(ValueError, match="valid scales"):
        gen_tools["gen_emit_bassline"](scale="not_a_scale", dry_run=True)
    with pytest.raises(ValueError, match="valid qualities"):
        gen_tools["gen_emit_arpeggio"](quality="not_a_chord", dry_run=True)

    # MP2-SEC-6: octaves in gen_scale_notes validated 1..10.
    for bad_oct in (0, -1, 11, 1000, True):
        with pytest.raises(ValueError, match="octaves"):
            gen_tools["gen_scale_notes"](root="C4", scale="minor", octaves=bad_oct)
    ok_oct = gen_tools["gen_scale_notes"](root="C4", scale="minor", octaves=10)
    assert len(ok_oct["notes"]) == 71

    # MP2-SEC-6: _persistence reuses _ops._is_unsafe_fl_macro and checks replace_sample!
    pers = flp_transaction._persistence
    for bad_macro in (
        "%Data%/ .. /secret.wav",
        "%Data%/.../secret.wav",
        "%FLStudioFactoryData%/Packs./kick.wav",
        "%FLStudioFactoryData%/Packs /kick.wav",
    ):
        assert pers._check_rehydrated_asset_path(bad_macro, purpose="test") == "drop"
        assert pers._check_op_asset_paths("replace_sample", {"channel": 0, "sample_path": bad_macro}) == "drop"

    assert pers._check_op_asset_paths(
        "replace_sample", {"channel": 0, "sample_path": "%Data%/Packs/Drums/Kicks/Kick.wav"}
    ) == "ok"

    allowed = tmp_path / "ok_dir"
    allowed.mkdir()
    outside = tmp_path / "blocked_dir" / "evil.wav"
    monkeypatch.setenv("FLMCP_ALLOWED_DIRS", str(allowed))
    assert pers._check_op_asset_paths("replace_sample", {"channel": 0, "sample_path": str(outside)}) == "defer"
    assert pers._check_op_asset_paths("replace_sample", {"channel": 0, "sample_path": str(allowed / "ok.wav")}) == "ok"


# ===========================================================================
# 2. Beatmaker Genre Unity (lofi, sketch aliases, uk_drill/lofi kits, two_step, arrange_song)
# ===========================================================================


@needs_dsp
def test_lofi_sketch_style_and_mcp_alias_unblocking(proj_tools, tmp_path, monkeypatch):
    assert "lofi" in flp_builder.SKETCH_STYLES

    # Sketch lofi beat via alias "lo_fi" through the MCP tool (must NOT be rejected by rigid Literal!).
    out_flp = tmp_path / "lofi_sketch.flp"
    res = proj_tools["project_flp_sketch_beat"](
        output_path=str(out_flp),
        style="lo_fi",
        key="D",
        scale="minor",
        bars=8,
        include_preview=True,
        preview_sample_rate=44100,
        overwrite=True,
        dry_run=False,
        include_media=False,
    )
    assert res["ok"] is True
    assert res["style"] == "lofi"
    assert res["bpm"] == pytest.approx(82.0)
    aud = res["preview"]["audit"]
    assert aud["silent"] is False
    assert aud["clipping"] is False
    assert aud["raw_peak_dbfs"] <= -1.0
    assert aud["true_peak_dbtp"] <= -1.0

    # Other aliases also normalize cleanly in dry_run!
    for alias, expected in (
        ("drill", "uk_drill"),
        ("boombap", "boom_bap"),
        ("hip_hop", "boom_bap"),
        ("chillhop", "lofi"),
        ("deep_house", "house"),
        ("jungle", "dnb"),
    ):
        r = proj_tools["project_flp_sketch_beat"](
            output_path=str(tmp_path / f"{alias}.flp"),
            style=alias,
            bars=4,
            dry_run=True,
        )
        assert r["ok"] is True and r["style"] == expected

    # Unknown style raises clear ValueError listing canonical styles.
    with pytest.raises(ValueError, match="lofi"):
        proj_tools["project_flp_sketch_beat"](
            output_path=str(tmp_path / "bad.flp"),
            style="polka_metal",
            dry_run=True,
        )

    # Verify the actual MCP tool schema accepts alias strings (not blocked by a rigid Literal!).
    import asyncio
    from mcp.client import Client
    from fl_studio_mcp.server import build_app

    monkeypatch.setenv("FLMCP_TOOLSETS", "all")

    async def _check_mcp_aliases() -> None:
        async with Client(build_app(), mode="legacy") as client:
            for alias, canonical in (("drill", "uk_drill"), ("lo_fi", "lofi")):
                r = await client.call_tool(
                    "project_flp_sketch_beat",
                    {
                        "output_path": str(tmp_path / f"mcp_{alias}.flp"),
                        "style": alias,
                        "bars": 4,
                        "dry_run": True,
                    },
                )
                assert not r.is_error, r
                assert r.structured_content["style"] == canonical

    asyncio.run(_check_mcp_aliases())


@needs_dsp
def test_uk_drill_and_lofi_kit_styles_and_audio_tool_docs(aud_tools, tmp_path):
    assert "uk_drill" in kit_builder.KIT_STYLES
    assert "lofi" in kit_builder.KIT_STYLES
    assert kit_builder.resolve_style("drill") == "uk_drill"
    assert kit_builder.resolve_style("ukdrill") == "uk_drill"
    assert kit_builder.resolve_style("lo_fi") == "lofi"
    assert kit_builder.resolve_style("chillhop") == "lofi"

    # Blueprint completeness for both new styles.
    for style in ("uk_drill", "lofi"):
        bp = kit_builder.KIT_STYLES[style]
        for slot in kit_builder.SLOT_ORDER:
            assert slot in bp["characters"]
            assert slot in bp["synth"]
        for chain in list(bp["fx_chains"].values()) + [bp.get("bus_chain")]:
            assert chain in fx_chains.CHAINS

    # Stage uk_drill kit into a project and verify root_note, choke groups, cut_self, sidechain, and slide note.
    proj = tmp_path / "drill_kit_proj.flp"
    flp_builder.build_flp(
        proj,
        tempo=142.0,
        channels=[{"name": "Init", "kind": "generator", "plugin": "3x Osc", "mixer_track": 1}],
        auto_graft_factory=False,
        overwrite=True,
        dry_run=False,
    )
    mgr = flp_transaction.FlpTransactionManager()
    res = kit_builder.build_kit(
        style="uk_drill",
        key="A",
        scale="minor",
        project_path=proj,
        output_dir=tmp_path / "drill_kit",
        db_path=tmp_path / "none.db",
        patch_db_path=tmp_path / "none_p.db",
        preview_wav=True,
        commit=True,
        check_changed_fn=lambda: False,
        tx_manager=mgr,
    )
    assert res["ok"] and res["transaction"]["committed"] is True
    info = flp_parser.inspect_flp(proj)
    by_name = {c["name"]: c for c in info["channels"]}
    assert by_name["UK Drill Kick"]["cut_group"] > 0
    assert by_name["UK Drill Hat"]["cut_group"] == 4 and by_name["UK Drill Hat"]["cut_by"] == 4
    assert by_name["UK Drill Open Hat"]["cut_group"] == 5 and by_name["UK Drill Open Hat"]["cut_by"] == 4
    ch_808 = by_name["UK Drill 808"]
    assert ch_808["root_note"] == flp_builder._parse_root_note("A1")
    assert ch_808["cut_group"] > 0 and ch_808["cut_group"] == ch_808["cut_by"]
    pat = next(p for p in info["patterns"] if p["name"] == "UK Drill Kit Check")
    assert any(n.get("slide") for n in pat["notes"] if n["channel"] == ch_808["index"])

    # Also build lofi kit cleanly with preview WAV.
    lofi_res = kit_builder.build_kit(
        style="lofi",
        key="D",
        scale="dorian",
        output_dir=tmp_path / "lofi_kit",
        db_path=tmp_path / "none.db",
        patch_db_path=tmp_path / "none_p.db",
        preview_wav=True,
    )
    assert lofi_res["ok"] and lofi_res["missing"] == []
    assert Path(lofi_res["preview"]["path"]).is_file()

    # Check audio_build_kit Field metadata mentions both uk_drill and lofi.
    import inspect

    sig = inspect.signature(aud_tools["audio_build_kit"])
    desc = str(sig.parameters["style"].annotation)
    assert "uk_drill" in desc and "lofi" in desc


def test_dnb_two_step_alias_and_arrange_song_docstring(aud_tools, proj_tools):
    modern = aud_tools["gen_emit_dnb_groove"](style="modern", repeats=1, dry_run=True)
    two_step = aud_tools["gen_emit_dnb_groove"](style="two_step", repeats=1, dry_run=True)
    assert two_step["ok"] is True
    assert two_step["style"] == "modern"
    assert two_step["notes"] == modern["notes"]

    import inspect

    sig = inspect.signature(proj_tools["project_arrange_song"])
    assert "uk_drill_banger" in str(sig.parameters["template"].annotation)


# ===========================================================================
# 3. Smarter Melodic Preset Selection, Boom Bap Balance & build_flp Auto-Index
# ===========================================================================


@needs_dsp
def test_smart_melodic_preset_selection_avoids_generic_flex_harpsichord_and_fat_saw(tmp_path, monkeypatch):
    # Create a mock FL preset tree with ONLY bad/generic presets -> must return None & fall back to Sampler WAVs!
    fake_fl = tmp_path / "FakeFL"
    (fake_fl / "Data" / "System").mkdir(parents=True)
    (fake_fl / "Data" / "System" / "FLEX.fst").write_bytes(b"FLhd" + b"\x00" * 32)
    (fake_fl / "Data" / "Patches" / "Plugin presets" / "Generators" / "Sytrus" / "Plucked").mkdir(parents=True)
    (fake_fl / "Data" / "Patches" / "Plugin presets" / "Generators" / "Sytrus" / "Plucked" / "Harpsichord.fst").write_bytes(b"FLhd" + b"\x00" * 32)
    (fake_fl / "Data" / "Patches" / "Plugin presets" / "Generators" / "Sytrus" / "Short synth").mkdir(parents=True)
    (fake_fl / "Data" / "Patches" / "Plugin presets" / "Generators" / "Sytrus" / "Short synth" / "Another fat saw.fst").write_bytes(b"FLhd" + b"\x00" * 32)

    monkeypatch.setenv("FLMCP_FL_PRESET_DIR", str(fake_fl))
    factory_patches.clear_cache()
    try:
        for style in ("boom_bap", "lofi", "house", "dnb"):
            bp = flp_builder._SKETCH_BLUEPRINTS[style]
            assert flp_builder._probe_factory_melodic_graft(
                "FLEX",
                role=bp["pad_role"][0],
                character=bp["pad_role"][1],
                prefer_keywords=tuple(bp.get("pad_prefer") or ()),
                avoid_keywords=tuple(bp.get("pad_avoid") or ()),
                plugin_candidates=tuple(bp.get("pad_plugins") or ("Sytrus",)),
            ) is None
            assert flp_builder._probe_factory_melodic_graft(
                "Sytrus",
                role=bp["lead_role"][0],
                character=bp["lead_role"][1],
                prefer_keywords=tuple(bp.get("lead_prefer") or ()),
                avoid_keywords=tuple(bp.get("lead_avoid") or ()),
                plugin_candidates=tuple(bp.get("lead_plugins") or ("Sytrus",)),
            ) is None

        # End-to-end sketch falls back cleanly to key-tuned Sampler WAVs with RIFF smpl!
        flp_out = tmp_path / "fallback_bb.flp"
        res = flp_builder.sketch_beat_flp(
            flp_out, style="boom_bap", key="D", scale="minor", bars=4,
            include_preview=False, overwrite=True, dry_run=False,
        )
        assert res["melodic_sources"] == {"pad": "synth_sampler", "lead": "synth_sampler"}
        assert _read_smpl_chunk(Path(res["kit_files"]["pad"])) is not None
        assert _read_smpl_chunk(Path(res["kit_files"]["lead"])) is not None
    finally:
        monkeypatch.delenv("FLMCP_FL_PRESET_DIR", raising=False)
        factory_patches.clear_cache()


def test_installed_fl_melodic_presets_never_graft_bare_flex_harpsichord_or_fat_saw():
    if not factory_patches.find_fl_install_data_dirs():
        pytest.skip("FL Studio factory presets not installed on this host")
    for style in flp_builder.SKETCH_STYLES:
        bp = flp_builder._SKETCH_BLUEPRINTS[style]
        for slot_prefix in ("pad", "lead"):
            role, char = bp[f"{slot_prefix}_role"]
            graft = flp_builder._probe_factory_melodic_graft(
                "Sytrus",
                role=role,
                character=char,
                prefer_keywords=tuple(bp.get(f"{slot_prefix}_prefer") or ()),
                avoid_keywords=tuple(bp.get(f"{slot_prefix}_avoid") or ()),
                plugin_candidates=tuple(bp.get(f"{slot_prefix}_plugins") or ("Sytrus",)),
            )
            if graft is not None:
                src = str(graft.get("source_path") or "").replace("\\", "/").casefold()
                assert "/data/system/flex.fst" not in src, (style, slot_prefix, src)
                assert "another fat saw" not in src, (style, slot_prefix, src)
                assert "harpsichord" not in src, (style, slot_prefix, src)


@needs_dsp
def test_boom_bap_mix_balance_kick_and_bass_anchor_over_soul_lead(tmp_path):
    flp_path = tmp_path / "bb_balance.flp"
    res = flp_builder.sketch_beat_flp(
        flp_path,
        style="boom_bap",
        key="F",
        scale="minor",
        bars=8,
        include_preview=True,
        preview_sample_rate=44100,
        overwrite=True,
        dry_run=False,
    )
    assert res["ok"] is True
    aud = res["preview"]["audit"]
    assert aud["clipping"] is False
    assert aud["raw_peak_dbfs"] <= -1.0
    assert aud["true_peak_dbtp"] <= -1.0
    tr = aud["track_rms_dbfs"]
    # Track 1 = Kick, Track 6 = 808 Sub / Bass, Track 8 = Soul Lead
    assert tr["1"] >= tr["8"], f"Expected Kick ({tr['1']:.2f}) >= Soul Lead ({tr['8']:.2f})"
    assert tr["6"] >= tr["8"], f"Expected Bass ({tr['6']:.2f}) >= Soul Lead ({tr['8']:.2f})"


def test_build_flp_auto_assigns_missing_pattern_index_and_rejects_invalid(tmp_path):
    # Fresh build: omitted indices auto-assign sequentially (1, 2) without colliding with explicit index 2!
    flp_new = tmp_path / "auto_idx.flp"
    res = flp_builder.build_flp(
        flp_new,
        tempo=128.0,
        channels=[{"name": "Kick", "kind": "sampler", "mixer_track": 1}],
        patterns=[
            {"name": "First Auto", "notes": [{"channel": 0, "midi": 60, "start_bar": 0.0, "length_bars": 0.25}]},
            {"index": 2, "name": "Explicit Two", "notes": [{"channel": 0, "midi": 62, "start_bar": 0.0, "length_bars": 0.25}]},
            {"name": "Third Auto", "notes": [{"channel": 0, "midi": 64, "start_bar": 0.0, "length_bars": 0.25}]},
        ],
        auto_graft_factory=False,
        overwrite=True,
        dry_run=False,
    )
    assert res["ok"] is True
    info = flp_parser.inspect_flp(flp_new)
    by_name = {p["name"]: p["index"] for p in info["patterns"]}
    assert by_name == {"First Auto": 1, "Explicit Two": 2, "Third Auto": 3}

    # Enrich build: omitted index picks next free index (4) after existing {1, 2, 3}.
    flp_enriched = tmp_path / "auto_idx_enrich.flp"
    res2 = flp_builder.build_flp(
        flp_enriched,
        source_path=flp_new,
        patterns=[{"name": "Fourth Auto", "notes": [{"channel": 0, "midi": 65, "start_bar": 0.0, "length_bars": 0.25}]}],
        auto_graft_factory=False,
        overwrite=True,
        dry_run=False,
    )
    assert res2["ok"] is True
    info2 = flp_parser.inspect_flp(flp_enriched)
    assert any(p["name"] == "Fourth Auto" and p["index"] == 4 for p in info2["patterns"])

    # Invalid pattern index raises clean ValueError (not KeyError).
    for bad_idx in (0, 1000, True, "one"):
        with pytest.raises(ValueError, match="index"):
            flp_builder.build_flp(
                tmp_path / "bad_idx.flp",
                channels=[{"name": "Kick", "kind": "sampler", "mixer_track": 1}],
                patterns=[{"index": bad_idx, "name": "Bad", "notes": []}],
                dry_run=True,
            )


# ===========================================================================
# 4. Honest channel_hpf / mixer_hpf Warning in project_flp_add_automation & build_flp
# ===========================================================================


@pytest.mark.parametrize(
    ("target", "expected_snippet"),
    [
        ({"kind": "mixer_hpf", "track": 1}, "Track EQ Band 0"),
        ({"kind": "channel_hpf", "channel": 0}, "filter type to HPF"),
    ],
)
@pytest.mark.parametrize("dry_run", [True, False])
def test_hpf_honest_warning_in_add_automation_and_build_flp(proj_tools, tmp_path, target, expected_snippet, dry_run):
    src = tmp_path / "base.flp"
    flp_builder.build_flp(
        src,
        tempo=128.0,
        channels=[{"name": "Lead", "kind": "generator", "plugin": "3x Osc", "mixer_track": 1}],
        patterns=[{"index": 1, "name": "P1", "notes": [{"channel": 0, "midi": 60, "start_bar": 0.0, "length_bars": 2.0}]}],
        auto_graft_factory=False,
        overwrite=True,
        dry_run=False,
    )

    out = tmp_path / f"auto_{target['kind']}_{dry_run}.flp"
    res = proj_tools["project_flp_add_automation"](
        source_path=str(src),
        output_path=str(out),
        name="Build HPF",
        curve_preset="buildup_sweep",
        bars=2.0,
        target=target,
        overwrite=True,
        dry_run=dry_run,
    )
    assert res["ok"] is True
    assert any(expected_snippet in w for w in res["new_warnings"]), res["new_warnings"]

    # Also verify flp_builder.build_flp emits the warning in `warnings` on both dry_run=True & False.
    out_b = tmp_path / f"build_{target['kind']}_{dry_run}.flp"
    res_b = flp_builder.build_flp(
        out_b,
        tempo=128.0,
        channels=[
            {"name": "Lead", "kind": "generator", "plugin": "3x Osc", "mixer_track": 1},
            {
                "name": "Build HPF",
                "kind": "automation_clip",
                "curve_preset": "buildup_sweep",
                "bars": 2.0,
                "target": target,
            },
        ],
        auto_graft_factory=False,
        overwrite=True,
        dry_run=dry_run,
    )
    assert res_b["ok"] is True
    assert any(expected_snippet in w for w in res_b["warnings"]), res_b["warnings"]


def test_add_automation_target_field_documents_hpf_caveat(proj_tools):
    import inspect

    sig = inspect.signature(proj_tools["project_flp_add_automation"])
    desc = str(sig.parameters["target"].annotation)
    assert "Track EQ Band 0" in desc and "HPF" in desc


# ===========================================================================
# 5. P2: synthesize_impact RIFF smpl & Reese Sub 808 Role Classification
# ===========================================================================


@needs_dsp
@pytest.mark.parametrize(("root_note", "expected_midi"), [("C1", 24), ("F1", 29), ("A1", 33)])
def test_synthesize_impact_writes_riff_smpl_unity_note(tmp_path, root_note, expected_midi):
    out = tmp_path / f"impact_{root_note}.wav"
    res = audio_synth.synthesize_impact(out, root_note=root_note, duration_sec=1.2, overwrite=True)
    assert res["ok"] is True
    assert res["midi_unity_note"] == expected_midi
    smpl = _read_smpl_chunk(out)
    assert smpl is not None
    chunk_len, fields = smpl
    assert chunk_len == 68
    assert fields[3] == expected_midi
    assert fields[7] == 0  # 0 loops
    with wave.open(str(out), "rb") as wf:
        assert wf.getnchannels() == 2 and wf.getnframes() > 0
    y, sr = sf.read(str(out), dtype="float64")
    assert y.ndim == 2 and y.shape[1] == 2 and sr == 44100


@needs_dsp
def test_flp_preview_classifies_reese_sub_808_as_reese_bass(tmp_path):
    assert flp_preview._infer_synth_role("Reese Sub 808", "Sytrus", "generator") == "bass"
    assert flp_preview._infer_synth_role("Reese Bass", "Sytrus", "generator") == "bass"
    assert flp_preview._infer_synth_role("808 Sub", "Sytrus", "generator") == "808"
    assert flp_preview._infer_synth_role("BassDrum", "BassDrum", "generator") == "drums"

    # Rendered "Reese Sub 808" generator exhibits stereo detuned mid harmonics (stereo_corr < 0.99)
    # while keeping low-end sub correlation rock-solid mono (>= 0.95)!
    flp_reese = tmp_path / "reese_sub_808.flp"
    flp_builder.build_flp(
        flp_reese,
        tempo=174.0,
        channels=[{"name": "Reese Sub 808", "kind": "generator", "plugin": "Sytrus", "mixer_track": 1}],
        patterns=[{"index": 1, "name": "R", "notes": [{"channel": 0, "midi": 41, "start_bar": 0.0, "length_bars": 2.0, "velocity": 0.9}]}],
        placements=[{"pattern": 1, "track": 1, "start_bar": 1.0, "length_bars": 2.0}],
        auto_graft_factory=False,
        overwrite=True,
        dry_run=False,
    )
    graph = flp_preview.inspect_flp_render_graph(flp_reese)
    assert graph["channels"][0]["role"] == "bass"
    pv = flp_preview.render_flp_preview(flp_reese, output_path=tmp_path / "reese_sub_808.wav", sample_rate=44100, overwrite=True)
    assert pv["ok"] is True
    assert pv["audit"]["low_end_correlation"] >= 0.95
    assert pv["audit"]["stereo_correlation"] < 0.98
