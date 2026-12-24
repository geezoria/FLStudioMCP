"""Tests for read-only FL Studio factory generator preset discovery and grafting."""

from __future__ import annotations

import os
import struct
from pathlib import Path

import pytest

from fl_studio_mcp import factory_patches, fl_render, flp_writer, patch_mine, paths


def _make_generator_fst(
    root: Path,
    rel_dir: str,
    filename: str,
    plugin: str,
    state: bytes,
    *,
    display: str | None = None,
    version: str = "24.2.0.4500",
    include_ev213: bool = True,
) -> Path:
    enc = flp_writer._encode_event
    s_enc = flp_writer._encode_string
    body = (
        enc(199, version.encode("ascii") + b"\x00")
        + enc(28, 3)
        + enc(201, s_enc(plugin, True))
        + enc(212, bytes(52))
        + enc(203, s_enc(display or Path(filename).stem, True))
        + enc(155, 0)
        + enc(128, 0x2C9E3B)
    )
    if include_ev213:
        body += enc(213, state)
    container = b"FLhd" + struct.pack("<IHHH", 6, 48, 0, 96) + b"FLdt" + struct.pack("<I", len(body)) + body
    target_dir = root.joinpath(*rel_dir.split("/")) if rel_dir else root
    target_dir.mkdir(parents=True, exist_ok=True)
    path = target_dir / filename
    path.write_bytes(container)
    return path


def _make_effect_fst(root: Path, rel_dir: str, filename: str, plugin: str, state: bytes) -> Path:
    enc = flp_writer._encode_event
    s_enc = flp_writer._encode_string
    body = (
        enc(199, b"24.2.0.4500\x00")
        + enc(201, s_enc(plugin, True))
        + enc(212, bytes(52))
        + enc(203, s_enc(Path(filename).stem, True))
        + enc(155, 0)
        + enc(128, 0x565148)
        + enc(213, state)
    )
    container = b"FLhd" + struct.pack("<IHHH", 6, 48, 0, 96) + b"FLdt" + struct.pack("<I", len(body)) + body
    target_dir = root.joinpath(*rel_dir.split("/")) if rel_dir else root
    target_dir.mkdir(parents=True, exist_ok=True)
    path = target_dir / filename
    path.write_bytes(container)
    return path


@pytest.fixture(autouse=True)
def _clean_factory_cache():
    factory_patches.clear_cache()
    yield
    factory_patches.clear_cache()


def test_stock_generator_preferred_fsts_table():
    prefs = factory_patches.STOCK_GENERATOR_PREFERRED_FSTS
    assert prefs["3x Osc"] == ("Default.fst",)
    assert prefs["FL Keys"] == ("Default.fst", "Concert Piano.fst", "Grand Piano.fst")
    assert prefs["FPC"] == ("Default.fst", "808.fst", "707.fst")
    assert prefs["Sytrus"] == ("Default.fst",)
    for plugin in (
        "FLEX", "Harmless", "Sawer", "Sakura", "BassDrum", "Fruit Kick",
        "MiniSynth", "Fruity DX10", "Morphine", "Harmor",
    ):
        assert plugin in prefs
        assert prefs[plugin][0] == "Default.fst"


def test_find_fl_install_data_dirs_env_override_is_exclusive(tmp_path, monkeypatch):
    # Empty override simulates headless host without FL installed (must not leak real FL).
    monkeypatch.setenv("FLMCP_FL_PRESET_DIR", "")
    assert factory_patches.find_fl_install_data_dirs() == []

    monkeypatch.setenv("FLMCP_FL_PRESET_DIR", str(tmp_path / "does_not_exist"))
    assert factory_patches.find_fl_install_data_dirs() == []

    # Override pointing at a `Plugin presets` directory finds Generators + Effects.
    gen = tmp_path / "Plugin presets" / "Generators"
    eff = tmp_path / "Plugin presets" / "Effects"
    gen.mkdir(parents=True)
    eff.mkdir(parents=True)
    monkeypatch.setenv("FLMCP_FL_PRESET_DIR", str(tmp_path / "Plugin presets"))
    assert factory_patches.find_fl_install_data_dirs() == [gen.resolve(), eff.resolve()]

    # Override pointing directly at a custom generator folder returns that folder.
    custom = tmp_path / "custom_gens"
    (custom / "3x Osc").mkdir(parents=True)
    monkeypatch.setenv("FLMCP_FL_PRESET_DIR", str(custom))
    assert factory_patches.find_fl_install_data_dirs() == [custom.resolve()]


def test_find_fl_install_data_dirs_via_paths_and_executable_windows_and_macos(tmp_path, monkeypatch):
    monkeypatch.delenv("FLMCP_FL_PRESET_DIR", raising=False)
    monkeypatch.delenv("FLMCP_FL_INSTALL_DIR", raising=False)
    monkeypatch.delenv("FLMCP_FL_BINARY", raising=False)

    # 1. Windows install via fl_render.executable() parent fallback when fl_install_dir() is None.
    win_fl = tmp_path / "FL Studio 2026"
    win_gen = win_fl / "Data" / "Patches" / "Plugin presets" / "Generators"
    win_eff = win_fl / "Data" / "Patches" / "Plugin presets" / "Effects"
    win_gen.mkdir(parents=True)
    win_eff.mkdir(parents=True)
    win_exe = win_fl / "FL64.exe"
    win_exe.write_bytes(b"MZ")
    monkeypatch.setattr(paths, "fl_install_dir", lambda: None)
    monkeypatch.setattr(paths, "plugin_preset_dirs", lambda: [])
    monkeypatch.setattr(fl_render, "executable", lambda: win_exe)
    assert factory_patches.find_fl_install_data_dirs() == [win_gen.resolve(), win_eff.resolve()]

    # 2. macOS app bundle layout via OsxFL executable path.
    mac_app = tmp_path / "FL Studio 2026.app"
    mac_exe = mac_app / "Contents" / "MacOS" / "OsxFL"
    mac_exe.parent.mkdir(parents=True)
    mac_exe.write_bytes(b"")
    mac_gen = mac_app / "Contents" / "Resources" / "FL" / "Data" / "Patches" / "Plugin presets" / "Generators"
    mac_gen.mkdir(parents=True)
    monkeypatch.setattr(fl_render, "executable", lambda: mac_exe)
    assert factory_patches.find_fl_install_data_dirs() == [mac_gen.resolve()]

    # 3. Missing FL installation -> empty list, no exception.
    monkeypatch.setattr(fl_render, "executable", lambda: None)
    assert factory_patches.find_fl_install_data_dirs() == []


def test_resolve_factory_generator_fst_preferences_normalization_and_cache(tmp_path):
    gen = tmp_path / "Generators"
    osc_def = _make_generator_fst(gen, "3x Osc", "Default.fst", "3x Osc", b"\x11" * 32)
    _make_generator_fst(gen, "FL Keys", "Broken Piano.fst", "FL Keys", b"\x20" * 32)
    keys_concert = _make_generator_fst(gen, "FL Keys", "Concert Piano.fst", "FL Keys", b"\x21" * 32)
    _make_generator_fst(gen, "FL Keys", "Grand Piano.fst", "FL Keys", b"\x22" * 32)
    fpc_808 = _make_generator_fst(gen, "FPC/Electronic", "808.fst", "FPC", b"\x31" * 32)
    _make_generator_fst(gen, "FPC/Electronic", "707.fst", "FPC", b"\x32" * 32)
    _make_generator_fst(gen, "FPC", "Empty.fst", "FPC", b"\x30" * 32)
    sytrus_alpha = _make_generator_fst(gen, "Sytrus/Arp", "Acid.fst", "Sytrus", b"\x41" * 32)
    _make_generator_fst(gen, "Morphine/Bass", "Deep Bass.fst", "Morphine", b"\x51" * 32)
    morph_pad = _make_generator_fst(gen, "Morphine/Pads", "Warm Pad.fst", "Morphine", b"\x52" * 32)
    dx10_def = _make_generator_fst(gen, "Fruity DX10", "Default.fst", "Fruity DX10", b"\x61" * 32)
    kick_def = _make_generator_fst(gen, "Fruit Kick", "Default.fst", "Fruit kick", b"\x71" * 32)
    flex_fst = _make_generator_fst(
        tmp_path, "Plugin database/Generators/Synth classic", "FLEX.fst", "FLEX", b"\x81" * 32
    )

    # Plugin name normalization ("3xOsc", "FLKeys", "DX10", "Fruity Kick", x64 suffix).
    assert factory_patches.resolve_factory_generator_fst("3xOsc", preset_roots=[tmp_path]) == osc_def.resolve()
    assert factory_patches.resolve_factory_generator_fst("3x_osc", preset_roots=[tmp_path]) == osc_def.resolve()
    assert factory_patches.resolve_factory_generator_fst("3x Osc (x64)", preset_roots=[tmp_path]) == osc_def.resolve()
    assert factory_patches.resolve_factory_generator_fst("DX10", preset_roots=[tmp_path]) == dx10_def.resolve()
    assert factory_patches.resolve_factory_generator_fst("Fruity Kick", preset_roots=[tmp_path]) == kick_def.resolve()

    # Ordered preferred filenames (case-insensitive + subfolder fallback).
    assert factory_patches.resolve_factory_generator_fst("FLKeys", preset_roots=[tmp_path]) == keys_concert.resolve()
    assert factory_patches.resolve_factory_generator_fst("FPC", preset_roots=[tmp_path]) == fpc_808.resolve()
    assert factory_patches.resolve_factory_generator_fst("Sytrus", preset_roots=[tmp_path]) == sytrus_alpha.resolve()

    # Role-guided fallback when no preferred Default.fst exists.
    assert factory_patches.resolve_factory_generator_fst("Morphine", role="pad", preset_roots=[tmp_path]) == morph_pad.resolve()

    # Standalone Plugin database launcher preset (FLEX.fst).
    assert factory_patches.resolve_factory_generator_fst("FLEX", preset_roots=[tmp_path]) == flex_fst.resolve()

    # Unknown plugin or empty roots -> None (never leaks host FL install).
    assert factory_patches.resolve_factory_generator_fst("Serum", preset_roots=[tmp_path]) is None
    assert factory_patches.resolve_factory_generator_fst("", preset_roots=[tmp_path]) is None
    assert factory_patches.resolve_factory_generator_fst("3x Osc", preset_roots=[]) is None

    # Directory lookup caches while dir mtime is unchanged and auto-invalidates when mtime updates.
    keys_dir = gen / "FL Keys"
    before_stat = keys_dir.stat()
    before_hits = factory_patches._list_fsts_in_dir_cached.cache_info().hits
    assert factory_patches.resolve_factory_generator_fst("FL Keys", preset_roots=[tmp_path]) == keys_concert.resolve()
    assert factory_patches._list_fsts_in_dir_cached.cache_info().hits > before_hits

    keys_def = _make_generator_fst(gen, "FL Keys", "default.fst", "FL Keys", b"\x29" * 32)
    # Bump dir mtime deterministically so even coarse-clock filesystems observe the change.
    import os
    os.utime(keys_dir, ns=(before_stat.st_atime_ns, before_stat.st_mtime_ns + 1_000_000_000))
    assert factory_patches.resolve_factory_generator_fst("FL Keys", preset_roots=[tmp_path]) == keys_def.resolve()
    factory_patches.clear_cache()
    assert factory_patches.resolve_factory_generator_fst("FL Keys", preset_roots=[tmp_path]) == keys_def.resolve()


def test_load_factory_generator_graft_handles_valid_missing_and_incompatible(tmp_path, monkeypatch):
    gen = tmp_path / "Generators"
    state = b"\xAB\xCD" * 24
    osc_path = _make_generator_fst(gen, "3x Osc", "Default.fst", "3x Osc", state, version="24.2.0.4500")
    _make_generator_fst(gen, "FutureSynth", "Default.fst", "FutureSynth", b"\x99" * 24, version="99.0.0.1")
    _make_generator_fst(gen, "NoState", "Default.fst", "NoState", b"", include_ev213=False)

    # Valid harvest returns ready-to-use patch_graft dict.
    graft = factory_patches.load_factory_generator_graft("3xOsc", preset_roots=[tmp_path])
    assert graft is not None
    assert graft["ok"] is True
    assert graft["plugin"] == "3x Osc"
    assert graft["ev213"] == state
    assert Path(graft["source_path"]).resolve() == osc_path.resolve()

    # Version newer than target_version -> returns None cleanly without raising.
    assert factory_patches.load_factory_generator_graft(
        "FutureSynth", target_version=(24, 2, 99), preset_roots=[tmp_path]
    ) is None

    # Corrupt / missing ev 213 -> returns None cleanly without raising.
    assert factory_patches.load_factory_generator_graft("NoState", preset_roots=[tmp_path]) is None

    # Multi-candidate fallback: newer Default.fst skipped in favor of older compatible preset.
    fallback_state = b"\x55\x66" * 24
    _make_generator_fst(gen, "Hybrid", "Default.fst", "Hybrid", b"\x10" * 24, version="26.2.0.5858")
    _make_generator_fst(gen, "Hybrid", "Classic.fst", "Hybrid", fallback_state, version="21.0.0.1")
    factory_patches.clear_cache()
    alt = factory_patches.load_factory_generator_graft(
        "Hybrid", target_version=(24, 2, 99), preset_roots=[tmp_path]
    )
    assert alt is not None and alt["ev213"] == fallback_state

    # Missing FL install -> None, never raises.
    monkeypatch.setenv("FLMCP_FL_PRESET_DIR", "")
    assert factory_patches.load_factory_generator_graft("3x Osc") is None


def test_bootstrap_factory_patch_mine_indexes_only_factory_presets(tmp_path, monkeypatch):
    presets = tmp_path / "Plugin presets"
    _make_generator_fst(presets, "Generators/3x Osc", "Default.fst", "3x Osc", b"\x01" * 32)
    _make_generator_fst(presets, "Generators/FPC", "Default.fst", "FPC", b"\x02" * 32)
    _make_effect_fst(presets, "Effects/Fruity Reeverb 2", "Default.fst", "Fruity Reeverb 2", b"\x03" * 32)

    db = tmp_path / "factory_pm.sqlite3"
    res = factory_patches.bootstrap_factory_patch_mine(db_path=db, preset_roots=[presets / "Generators", presets / "Effects"])
    assert res["ok"] is True
    assert res["patches"]["channel"] == 2
    assert res["indexed"] == 2
    assert res["skipped"] == 1  # effect preset skipped cleanly
    assert db.is_file()

    found = patch_mine.search_patches(plugin="3x Osc", kind="channel", db_path=db)
    assert found["count"] == 1 and found["results"][0]["plugin"] == "3x Osc"

    # Missing FL presets -> structured ok=False without raising.
    monkeypatch.setenv("FLMCP_FL_PRESET_DIR", "")
    missing = factory_patches.bootstrap_factory_patch_mine(db_path=tmp_path / "empty.sqlite3")
    assert missing["ok"] is False
    assert missing["patches"] == {"channel": 0, "mixer": 0}


def test_real_fl_install_factory_grafts_when_installed():
    dirs = factory_patches.find_fl_install_data_dirs()
    if not dirs:
        pytest.skip("FL Studio factory presets not installed")
    for plugin in ("3x Osc", "3xOsc", "FL Keys", "FPC", "Sytrus", "FLEX"):
        graft = factory_patches.load_factory_generator_graft(plugin)
        assert graft is not None, f"Expected factory graft for {plugin!r}"
        assert graft["ok"] is True
        assert len(graft["ev212"]) >= 1
        assert len(graft["ev213"]) >= 1


# ---------------------------------------------------------------------------
# R1-M12: discovery, plugin validation, deepest _fst_kind, mtime invalidation
# ---------------------------------------------------------------------------


def test_standalone_fst_candidates_searches_data_system_and_alpha_db_when_override_set(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    fl_root = tmp_path / "FL Studio 2026"
    # Newer 25.2 preset in Plugin database + compatible 21.0 launcher in Data/System.
    db_flex = _make_generator_fst(
        fl_root,
        "Data/Patches/Plugin database/Generators/Synth classic",
        "FLEX.fst",
        "FLEX",
        b"\x25" * 32,
        version="25.2.99.5000",
    )
    alpha_slicer = _make_generator_fst(
        fl_root,
        "Data/System/Plugin databases/Plugin database (alphabetical)/Generators",
        "Fruity Slicer.fst",
        "Fruity Slicer",
        b"\x44" * 32,
        version="21.0.0.1",
    )
    sys_flex = _make_generator_fst(
        fl_root,
        "Data/System",
        "FLEX.fst",
        "FLEX",
        b"\x21" * 32,
        version="21.0.0.1",
    )

    # 1. Explicit preset_roots=<FL install> finds Data/System and alphabetical Plugin db!
    flex_cands = factory_patches._standalone_fst_candidates("flex", preset_roots=[fl_root])
    assert db_flex.resolve() in flex_cands
    assert sys_flex.resolve() in flex_cands
    slicer_cands = factory_patches._standalone_fst_candidates("fruityslicer", preset_roots=[fl_root])
    assert alpha_slicer.resolve() in slicer_cands

    # 2. FLMCP_FL_PRESET_DIR=<FL install> with target_version=(24, 2, 99) falls back to Data/System/FLEX.fst!
    monkeypatch.setenv("FLMCP_FL_PRESET_DIR", str(fl_root))
    graft = factory_patches.load_factory_generator_graft("FLEX", target_version=(24, 2, 99))
    assert graft is not None
    assert graft["ev213"] == b"\x21" * 32
    assert Path(graft["source_path"]).resolve() == sys_flex.resolve()


def test_extract_valid_graft_rejects_mismatched_internal_plugin_name(tmp_path: Path) -> None:
    gen = tmp_path / "Generators"
    # Mislabeled Default.fst inside 3x Osc folder actually contains a Sytrus preset!
    _make_generator_fst(gen, "3x Osc", "Default.fst", "Sytrus", b"\xEE" * 32)
    assert factory_patches.load_factory_generator_graft("3x Osc", preset_roots=[tmp_path]) is None

    # Adding a genuine 3x Osc preset lets load_factory_generator_graft skip the mislabeled Default.fst and use it.
    good_state = b"\x33" * 32
    good = _make_generator_fst(gen, "3x Osc", "Valid.fst", "3x Osc", good_state)
    import os
    osc_dir = gen / "3x Osc"
    st = osc_dir.stat()
    os.utime(osc_dir, ns=(st.st_atime_ns, st.st_mtime_ns + 1_000_000_000))
    graft = factory_patches.load_factory_generator_graft("3x Osc", preset_roots=[tmp_path])
    assert graft is not None
    assert graft["plugin"] == "3x Osc"
    assert graft["ev213"] == good_state
    assert Path(graft["source_path"]).resolve() == good.resolve()


def test_patch_mine_fst_kind_uses_deepest_generators_or_effects_segment(tmp_path: Path) -> None:
    # Generator inside a parent path that happens to have an ancestor named "Effects".
    gen_under_effects = _make_generator_fst(
        tmp_path,
        "Effects/MyFactory/Generators/3x Osc",
        "Default.fst",
        "3x Osc",
        b"\x12" * 32,
    )
    h_gen = patch_mine.harvest_file(gen_under_effects)
    assert h_gen["skipped"] is None
    assert len(h_gen["channels"]) == 1
    assert h_gen["channels"][0]["plugin"] == "3x Osc"

    # Effect inside a parent path that happens to have an ancestor named "Generators".
    eff_under_generators = _make_effect_fst(
        tmp_path,
        "Generators/MyFactory/Effects/Fruity Reeverb 2",
        "Hall.fst",
        "Fruity Reeverb 2",
        b"\x34" * 32,
    )
    h_eff = patch_mine.harvest_file(eff_under_generators)
    assert h_eff["skipped"] == "effect preset"
    assert h_eff["channels"] == []


# ---------------------------------------------------------------------------
# Wave M1-1: Character-aware factory preset selection & listing
# ---------------------------------------------------------------------------


def test_character_folder_keywords_covers_required_vocabulary():
    required = {
        "bass", "808", "sub", "lead", "pad", "pluck", "keys", "piano", "strings",
        "brass", "arp", "acid", "organ", "bell", "guitar", "fx", "drums",
        "kick", "snare", "hat", "warm", "dark", "bright", "clean", "soft", "aggressive",
    }
    assert required <= set(factory_patches.CHARACTER_FOLDER_KEYWORDS)
    for key in required:
        assert len(factory_patches.CHARACTER_FOLDER_KEYWORDS[key]) >= 1


def test_character_aware_resolution_clean_ranking_fallback_and_version_safety(tmp_path: Path):
    gen = tmp_path / "Generators"
    def_state = b"\x00\x01" * 24
    pad_clean_state = b"\x11\x22" * 24
    pad_warm_state = b"\x11\x33" * 24
    bass_state = b"\x22\x44" * 24
    pluck_state = b"\x33\x55" * 24
    lead_state = b"\x44\x66" * 24
    fx_state = b"\x55\x77" * 24

    syt_def = _make_generator_fst(gen, "Sytrus", "Default.fst", "Sytrus", def_state)
    _make_generator_fst(gen, "Sytrus", "Empty.fst", "Sytrus", b"\xEE" * 24)
    _make_generator_fst(gen, "Sytrus/FX", "Weird Pad.fst", "Sytrus", b"\x99" * 24)
    _make_generator_fst(gen, "Sytrus/Experimental", "Broken Pad.fst", "Sytrus", b"\x98" * 24)
    pad_clean = _make_generator_fst(gen, "Sytrus/Pad", "Ambient Pad.fst", "Sytrus", pad_clean_state)
    pad_warm = _make_generator_fst(gen, "Sytrus/Pad", "Warm.fst", "Sytrus", pad_warm_state)
    bass_deep = _make_generator_fst(gen, "Sytrus/Bass", "Deep Bass.fst", "Sytrus", bass_state)
    pluck_harp = _make_generator_fst(gen, "Sytrus/Plucked", "Classic Pluck.fst", "Sytrus", pluck_state)
    lead_saw = _make_generator_fst(gen, "Sytrus/Synth lead", "Saw Lead.fst", "Sytrus", lead_state)
    fx_sweep = _make_generator_fst(gen, "Sytrus/FX", "Noise Sweep.fst", "Sytrus", fx_state)
    osc_def = _make_generator_fst(gen, "3x Osc", "Default.fst", "3x Osc", b"\xAA" * 24)

    # 1. character=None stays 100% backwards-compatible -> Default.fst wins.
    assert factory_patches.resolve_factory_generator_fst("Sytrus", preset_roots=[tmp_path]) == syt_def.resolve()

    # 2. Categorized character selection picks clean non-SFX/non-weird presets deterministically.
    assert factory_patches.resolve_factory_generator_fst("Sytrus", character="pad", preset_roots=[tmp_path]) == pad_clean.resolve()
    assert factory_patches.resolve_factory_generator_fst("Sytrus", character="warm pad", preset_roots=[tmp_path]) == pad_warm.resolve()
    assert factory_patches.resolve_factory_generator_fst("Sytrus", character="bass", preset_roots=[tmp_path]) == bass_deep.resolve()
    assert factory_patches.resolve_factory_generator_fst("Sytrus", character="pluck", preset_roots=[tmp_path]) == pluck_harp.resolve()
    assert factory_patches.resolve_factory_generator_fst("Sytrus", character="lead", preset_roots=[tmp_path]) == lead_saw.resolve()
    assert factory_patches.resolve_factory_generator_fst("Sytrus", character="fx", preset_roots=[tmp_path]) == fx_sweep.resolve()

    # 3. Unknown character or plugin with only Default.fst falls back cleanly to Default.fst.
    assert factory_patches.resolve_factory_generator_fst("Sytrus", character="quantum_kazoo", preset_roots=[tmp_path]) == syt_def.resolve()
    assert factory_patches.resolve_factory_generator_fst("3x Osc", character="bass", preset_roots=[tmp_path]) == osc_def.resolve()

    # 4. Version compatibility + plugin identity strictly enforced when harvesting character presets!
    # Put a too-new preset and a mislabeled preset alphabetically ahead of valid Bass/Deep Bass.fst.
    _make_generator_fst(gen, "Sytrus/Bass", "00_Future Bass.fst", "Sytrus", b"\xF1" * 24, version="99.0.0.1")
    _make_generator_fst(gen, "Sytrus/Bass", "01_Fake Bass.fst", "Harmor", b"\xF2" * 24, version="24.0.0.1")
    factory_patches.clear_cache()

    graft = factory_patches.load_factory_generator_graft(
        "Sytrus", character="bass", target_version=(24, 2, 99), preset_roots=[tmp_path],
    )
    assert graft is not None
    assert graft["plugin"] == "Sytrus"
    assert graft["ev213"] == bass_state
    assert Path(graft["source_path"]).resolve() == bass_deep.resolve()


def test_list_factory_presets_character_ranking_and_mtime_cache(tmp_path: Path):
    gen = tmp_path / "Generators"
    _make_generator_fst(gen, "Sytrus", "Default.fst", "Sytrus", b"\x01" * 16)
    _make_generator_fst(gen, "Sytrus/Pad", "Warm.fst", "Sytrus", b"\x02" * 16)
    _make_generator_fst(gen, "Sytrus/Pad", "Airy.fst", "Sytrus", b"\x03" * 16)
    _make_generator_fst(gen, "Sytrus/Bass", "Sub Bass.fst", "Sytrus", b"\x04" * 16)

    all_rows = factory_patches.list_factory_presets("Sytrus", limit=10, preset_roots=[tmp_path])
    assert len(all_rows) == 4
    assert all_rows[0]["name"] == "Default"

    warm_rows = factory_patches.list_factory_presets("Sytrus", character="warm pad", limit=2, preset_roots=[tmp_path])
    assert len(warm_rows) == 2
    assert warm_rows[0]["relative_path"] == "Pad/Warm.fst"
    assert warm_rows[0]["category"] == "Pad"
    assert warm_rows[0]["score"] > warm_rows[1]["score"] > 0

    # Cache hit verified on repeat call, and clear_cache resets it cleanly.
    hits_before = factory_patches._score_preset_records.cache_info().hits
    again = factory_patches.list_factory_presets("Sytrus", character="warm pad", limit=2, preset_roots=[tmp_path])
    assert again == warm_rows
    assert factory_patches._score_preset_records.cache_info().hits > hits_before

    factory_patches.clear_cache()
    assert factory_patches._list_preset_records_cached.cache_info().currsize == 0
    assert factory_patches._score_preset_records.cache_info().currsize == 0

    # Non-matching character returns empty list; limit <= 0 returns empty list.
    assert factory_patches.list_factory_presets("Sytrus", character="unmatched_xyz", preset_roots=[tmp_path]) == []
    assert factory_patches.list_factory_presets("Sytrus", limit=0, preset_roots=[tmp_path]) == []


def test_list_factory_presets_multi_matches_single_queries_and_checks_the_disk_once(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    gen = tmp_path / "Generators"
    _make_generator_fst(gen, "Sytrus", "Default.fst", "Sytrus", b"\x01" * 16)
    _make_generator_fst(gen, "Sytrus/Pad", "Warm.fst", "Sytrus", b"\x02" * 16)
    _make_generator_fst(gen, "Sytrus/Pad", "Airy.fst", "Sytrus", b"\x03" * 16)
    _make_generator_fst(gen, "Sytrus/Bass", "Sub Bass.fst", "Sytrus", b"\x04" * 16)
    factory_patches.clear_cache()

    queries = ["warm pad", None, "bass", "unmatched_xyz", "warm pad"]
    single = [
        factory_patches.list_factory_presets("Sytrus", character=q, limit=3, preset_roots=[tmp_path]) for q in queries
    ]
    assert [bool(rows) for rows in single] == [True, True, True, False, True]

    walks: list[Path] = []
    real_sig = factory_patches._tree_dir_mtime_sig
    monkeypatch.setattr(factory_patches, "_tree_dir_mtime_sig", lambda path: walks.append(path) or real_sig(path))
    assert factory_patches.list_factory_presets_multi("Sytrus", queries, limit=3, preset_roots=[tmp_path]) == single
    assert len(walks) == 1

    assert factory_patches.list_factory_presets_multi("Sytrus", [], preset_roots=[tmp_path]) == []
    assert factory_patches.list_factory_presets_multi("Sytrus", queries, limit=0, preset_roots=[tmp_path]) == [[]] * 5
    assert factory_patches.list_factory_presets_multi("", ["pad"], preset_roots=[tmp_path]) == [[]]


def test_list_factory_presets_sees_presets_added_and_removed_after_a_cached_query(tmp_path: Path):
    gen = tmp_path / "Generators"
    first = _make_generator_fst(gen, "Sytrus/Pad", "Warm.fst", "Sytrus", b"\x02" * 16)
    pad_dir = first.parent

    def names() -> list[str]:
        rows = factory_patches.list_factory_presets("Sytrus", character="pad", preset_roots=[tmp_path])
        return sorted(row["name"] for row in rows)

    os.utime(pad_dir, (1_000_000_000, 1_000_000_000))
    factory_patches.clear_cache()
    assert names() == names() == ["Warm"]

    second = _make_generator_fst(gen, "Sytrus/Pad", "Airy.fst", "Sytrus", b"\x03" * 16)
    os.utime(pad_dir, (1_000_000_100, 1_000_000_100))
    assert names() == ["Airy", "Warm"]

    # Even when the folder's timestamp doesn't move, a deleted file must not be offered.
    second.unlink()
    os.utime(pad_dir, (1_000_000_100, 1_000_000_100))
    assert names() == ["Warm"]


def test_flp_builder_and_midi_to_flp_wire_character_into_factory_graft(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    from fl_studio_mcp import flp_builder, flp_parser, midi_io, midi_to_flp

    presets = tmp_path / "factory_presets"
    syt_def = b"\x01\x01" * 24
    syt_pad = b"\x22\x22" * 24
    syt_bass = b"\x33\x33" * 24
    _make_generator_fst(presets, "Generators/Sytrus", "Default.fst", "Sytrus", syt_def)
    _make_generator_fst(presets, "Generators/Sytrus/Pad", "Warm Pad.fst", "Sytrus", syt_pad)
    _make_generator_fst(presets, "Generators/Sytrus/Bass", "Deep Bass.fst", "Sytrus", syt_bass)
    monkeypatch.setenv("FLMCP_FL_PRESET_DIR", str(presets))
    factory_patches.clear_cache()

    # 1. flp_builder uses explicit `character` and falls back to `role`.
    flp_out = tmp_path / "char_build.flp"
    res = flp_builder.build_flp(
        flp_out,
        tempo=124.0,
        channels=[
            {"name": "Lush Pad", "kind": "generator", "plugin": "Sytrus", "character": "warm pad", "mixer_track": 1},
            {"name": "Sub Bass", "kind": "generator", "plugin": "Sytrus", "role": "bass", "mixer_track": 2},
        ],
        auto_graft_factory=True,
        dry_run=False,
    )
    assert res["ok"] is True and res["warnings"] == []
    raw = flp_out.read_bytes()
    dlen = struct.unpack_from("<I", raw, 18)[0]
    blobs = [bytes(p) for k, p, _ in flp_parser._iter_raw_events(memoryview(raw)[22 : 22 + dlen]) if k == 213]
    assert syt_pad in blobs and syt_bass in blobs and syt_def not in blobs

    # 2. midi_to_flp passes character=role so stock plugins with categorized presets pick role-matched presets!
    monkeypatch.setitem(midi_to_flp.ROLE_STOCK_PLUGINS, "pad", "Sytrus")
    monkeypatch.setitem(midi_to_flp.ROLE_STOCK_PLUGINS, "bass", "Sytrus")
    t_pad = (
        midi_io._vlq(0) + b"\xff\x03\x08Warm Pad"
        + midi_io._vlq(0) + bytes((0xC0, 89))
        + midi_io._vlq(0) + bytes((0x90, 60, 96))
        + midi_io._vlq(480) + bytes((0x80, 60, 0))
        + b"\x00\xff\x2f\x00"
    )
    t_bass = (
        midi_io._vlq(0) + b"\xff\x03\x08Sub Bass"
        + midi_io._vlq(0) + bytes((0xC1, 38))
        + midi_io._vlq(0) + bytes((0x91, 36, 110))
        + midi_io._vlq(480) + bytes((0x81, 36, 0))
        + b"\x00\xff\x2f\x00"
    )
    smf = (
        b"MThd" + struct.pack(">IHHH", 6, 1, 2, 480)
        + b"MTrk" + struct.pack(">I", len(t_pad)) + t_pad
        + b"MTrk" + struct.pack(">I", len(t_bass)) + t_bass
    )
    midi_path = tmp_path / "roles.mid"
    midi_path.write_bytes(smf)
    midi_flp = tmp_path / "roles.flp"

    mres = midi_to_flp.compile_midi_to_flp(midi_path, midi_flp, auto_graft_factory=True, dry_run=False)
    assert mres["ok"] is True
    assert Path(mres["channels"][0]["factory_preset_path"]).name == "Warm Pad.fst"
    assert Path(mres["channels"][1]["factory_preset_path"]).name == "Deep Bass.fst"


def test_real_fl26_sytrus_character_presets_when_installed():
    dirs = factory_patches.find_fl_install_data_dirs()
    if not dirs:
        pytest.skip("FL Studio factory presets not installed")
    sytrus_dirs = [d / "Sytrus" for d in dirs if (d / "Sytrus").is_dir()]
    if not sytrus_dirs:
        pytest.skip("FL Studio Sytrus factory presets not installed")

    for char, expected_folder_token in [
        ("pad", "pad"),
        ("warm pad", "pad"),
        ("bass", "bass"),
        ("piano", "piano"),
        ("pluck", "pluck"),
        ("brass", "brass"),
        ("bell", "bell"),
        ("arp", "arp"),
        ("lead", "lead"),
    ]:
        listed = factory_patches.list_factory_presets("Sytrus", character=char, limit=5)
        assert listed, f"Expected real Sytrus presets for character={char!r}"
        assert expected_folder_token in listed[0]["relative_path"].casefold()

        graft = factory_patches.load_factory_generator_graft("Sytrus", character=char)
        assert graft is not None and graft["ok"] is True
        assert graft["plugin"] == "Sytrus"
        assert len(graft["ev213"]) > 0
        assert expected_folder_token in str(graft["source_path"]).casefold()


# ---------------------------------------------------------------------------
# Wave MF1 Regression Tests (MR1-H4, MR1-H5, MR1-M5, MR1-M6, MR1-M7)
# ---------------------------------------------------------------------------


def test_mr1_h4_subdir_mtime_invalidation_and_deleted_cached_file_recovery(tmp_path: Path):
    import os

    gen = tmp_path / "Generators"
    pad_a = _make_generator_fst(gen, "Sytrus/Pad", "Airy Pad.fst", "Sytrus", b"\x11" * 24)
    _make_generator_fst(gen, "Sytrus", "Default.fst", "Sytrus", b"\x01" * 24)
    sytrus_root = gen / "Sytrus"
    pad_dir = gen / "Sytrus" / "Pad"

    # Populate cache; root mtime stays untouched while Pad subdir changes!
    assert factory_patches.resolve_factory_generator_fst("Sytrus", character="warm pad", preset_roots=[tmp_path]) == pad_a.resolve()
    root_st = sytrus_root.stat()
    pad_st = pad_dir.stat()

    pad_warm = _make_generator_fst(gen, "Sytrus/Pad", "Warm.fst", "Sytrus", b"\x22" * 24)
    # Restore root dir mtime to prove invalidation detects subdirectory mtime change alone.
    os.utime(sytrus_root, ns=(root_st.st_atime_ns, root_st.st_mtime_ns))
    os.utime(pad_dir, ns=(pad_st.st_atime_ns, pad_st.st_mtime_ns + 2_000_000_000))

    assert factory_patches.resolve_factory_generator_fst("Sytrus", character="warm pad", preset_roots=[tmp_path]) == pad_warm.resolve()

    # Now delete Warm.fst AND pin BOTH root and subdir mtimes back (coarse-clock filesystem simulation):
    # `cand.is_file()` must catch the stale entry, invalidate cache, and return Airy Pad.fst!
    pad_st_after = pad_dir.stat()
    pad_warm.unlink()
    os.utime(sytrus_root, ns=(root_st.st_atime_ns, root_st.st_mtime_ns))
    os.utime(pad_dir, ns=(pad_st_after.st_atime_ns, pad_st_after.st_mtime_ns))

    assert factory_patches.resolve_factory_generator_fst("Sytrus", character="warm pad", preset_roots=[tmp_path]) == pad_a.resolve()

    # Same stale-file recovery inside load_factory_generator_graft and list_factory_presets.
    listed = factory_patches.list_factory_presets("Sytrus", character="pad", preset_roots=[tmp_path])
    assert [Path(r["path"]).resolve() for r in listed] == [pad_a.resolve()]

    pad_a.unlink()
    os.utime(sytrus_root, ns=(root_st.st_atime_ns, root_st.st_mtime_ns))
    os.utime(pad_dir, ns=(pad_st_after.st_atime_ns, pad_st_after.st_mtime_ns))

    assert factory_patches.list_factory_presets("Sytrus", character="pad", preset_roots=[tmp_path]) == []
    graft = factory_patches.load_factory_generator_graft("Sytrus", character="pad", preset_roots=[tmp_path])
    assert graft is not None and Path(graft["source_path"]).name == "Default.fst"


def test_mr1_h5_role_plus_adjective_character_prioritizes_role_category(tmp_path: Path):
    gen = tmp_path / "Generators"
    _make_generator_fst(gen, "Sytrus", "Default.fst", "Sytrus", b"\x00" * 24)
    _make_generator_fst(gen, "Sytrus/Pad", "Warm.fst", "Sytrus", b"\x11" * 24)
    _make_generator_fst(gen, "Sytrus/Keys", "KY Warm Keys.fst", "Sytrus", b"\x12" * 24)
    bass_deep = _make_generator_fst(gen, "Sytrus/Bass", "Deep.fst", "Sytrus", b"\x21" * 24)
    bass_acid = _make_generator_fst(gen, "Sytrus/Bass", "Acid Bass.fst", "Sytrus", b"\x22" * 24)

    # role="bass" + character="warm" must pick Bass/Deep.fst (NOT Pad/Warm.fst or KY Warm Keys.fst!).
    picked = factory_patches.resolve_factory_generator_fst("Sytrus", role="bass", character="warm", preset_roots=[tmp_path])
    assert picked == bass_deep.resolve()

    # Even when NO bass preset has a warm adjective keyword, role="bass" still beats Pad/Warm.fst & KY Warm Keys.fst!
    bass_deep.unlink()
    factory_patches.clear_cache()
    picked_no_adj = factory_patches.resolve_factory_generator_fst("Sytrus", role="bass", character="warm", preset_roots=[tmp_path])
    assert picked_no_adj == bass_acid.resolve()

    # Explicit Bass/Warm.fst beats Bass/Acid Bass.fst!
    bass_warm = _make_generator_fst(gen, "Sytrus/Bass", "Warm.fst", "Sytrus", b"\x23" * 24)
    factory_patches.clear_cache()
    assert factory_patches.resolve_factory_generator_fst("Sytrus", role="bass", character="warm", preset_roots=[tmp_path]) == bass_warm.resolve()

    # End-to-end through flp_builder: role="bass" + character="warm" embeds Bass/Warm.fst (not Pad/Warm.fst!).
    from fl_studio_mcp import flp_builder, flp_parser
    with pytest.MonkeyPatch.context() as mp:
        mp.setenv("FLMCP_FL_PRESET_DIR", str(tmp_path))
        factory_patches.clear_cache()
        out_flp = tmp_path / "warm_bass.flp"
        res = flp_builder.build_flp(
            out_flp,
            channels=[{"name": "Warm Bass", "kind": "generator", "plugin": "Sytrus", "role": "bass", "character": "warm"}],
            dry_run=False,
        )
        assert res["ok"] is True and res["warnings"] == []
        raw = out_flp.read_bytes()
        dlen = struct.unpack_from("<I", raw, 18)[0]
        blobs = [bytes(p) for k, p, _ in flp_parser._iter_raw_events(memoryview(raw)[22 : 22 + dlen]) if k == 213]
        assert b"\x23" * 24 in blobs and b"\x11" * 24 not in blobs and b"\x12" * 24 not in blobs


def test_mr1_m6_non_string_role_and_character_coercion(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    from fl_studio_mcp import flp_builder, flp_parser

    presets = tmp_path / "factory_presets"
    fpc_808_state = b"\x80\x80" * 24
    fpc_def_state = b"\x01\x01" * 24
    fpc_808 = _make_generator_fst(presets, "Generators/FPC/Electronic", "808.fst", "FPC", fpc_808_state)
    fpc_def = _make_generator_fst(presets, "Generators/FPC", "Default.fst", "FPC", fpc_def_state)
    _make_generator_fst(presets, "Generators/FPC/Electronic", "707.fst", "FPC", b"\x70\x70" * 24)

    # Non-string JSON int role=808 / character=808 works across resolve, list, load, and flp_builder!
    assert factory_patches.resolve_factory_generator_fst("FPC", role=808, preset_roots=[presets]) == fpc_def.resolve()
    assert factory_patches.resolve_factory_generator_fst("FPC", role=808, character=808, preset_roots=[presets]) == fpc_808.resolve()
    listed = factory_patches.list_factory_presets("FPC", character=808, preset_roots=[presets])
    assert listed and listed[0]["name"] == "808"

    # Without Default.fst, role=808 alone selects 808.fst via role fallback without raising AttributeError!
    fpc_def.unlink()
    factory_patches.clear_cache()
    assert factory_patches.resolve_factory_generator_fst("FPC", role=808, preset_roots=[presets]) == fpc_808.resolve()
    _make_generator_fst(presets, "Generators/FPC", "Default.fst", "FPC", fpc_def_state)
    factory_patches.clear_cache()

    graft = factory_patches.load_factory_generator_graft("FPC", role=808, character=808, preset_roots=[presets])
    assert graft is not None and graft["ev213"] == fpc_808_state

    monkeypatch.setenv("FLMCP_FL_PRESET_DIR", str(presets))
    factory_patches.clear_cache()
    out_flp = tmp_path / "int_role_808.flp"
    res = flp_builder.build_flp(
        out_flp,
        channels=[{"name": "808 Kit", "kind": "generator", "plugin": "FPC", "role": 808, "mixer_track": 1}],
        auto_graft_factory=True,
        dry_run=False,
    )
    assert res["ok"] is True and res["warnings"] == []
    raw = out_flp.read_bytes()
    dlen = struct.unpack_from("<I", raw, 18)[0]
    blobs = [bytes(p) for k, p, _ in flp_parser._iter_raw_events(memoryview(raw)[22 : 22 + dlen]) if k == 213]
    assert fpc_808_state in blobs


def test_mr1_m7_unified_cache_single_pass_skip_standalone_and_harvest_cap(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
):
    gen = tmp_path / "Generators"
    _make_generator_fst(gen, "Sytrus", "Default.fst", "Sytrus", b"\x01" * 24)
    _make_generator_fst(gen, "Sytrus/Bass", "Deep Bass.fst", "Sytrus", b"\x02" * 24)

    # 1. Unified single cache between _list_fsts_in_dir and _list_preset_records!
    assert factory_patches._list_fsts_in_dir_cached is factory_patches._list_preset_records_cached
    factory_patches.clear_cache()
    factory_patches.resolve_factory_generator_fst("Sytrus", character="bass", preset_roots=[tmp_path])
    hits_before = factory_patches._list_preset_records_cached.cache_info().hits
    rows = factory_patches.list_factory_presets("Sytrus", character="bass", preset_roots=[tmp_path])
    assert rows and factory_patches._list_preset_records_cached.cache_info().hits > hits_before

    # 2. Standalone scan skipped when a plugin folder already matched, and candidates computed ONCE!
    standalone_calls = 0
    orig_standalone = factory_patches._standalone_fst_candidates

    def _spy_standalone(*args, **kwargs):
        nonlocal standalone_calls
        standalone_calls += 1
        return orig_standalone(*args, **kwargs)

    folder_calls = 0
    orig_folder = factory_patches._folder_factory_generator_fsts

    def _spy_folder(*args, **kwargs):
        nonlocal folder_calls
        folder_calls += 1
        return orig_folder(*args, **kwargs)

    monkeypatch.setattr(factory_patches, "_standalone_fst_candidates", _spy_standalone)
    monkeypatch.setattr(factory_patches, "_folder_factory_generator_fsts", _spy_folder)

    graft = factory_patches.load_factory_generator_graft("Sytrus", character="bass", preset_roots=[tmp_path])
    assert graft is not None and graft["ev213"] == b"\x02" * 24
    assert folder_calls == 1
    assert standalone_calls == 0

    # 3. Fallback harvest attempts are capped (e.g. 40 incompatible presets don't harvest all 40!)
    #    while still checking preferred Default.fst if it sits beyond the top 16!
    for i in range(40):
        _make_generator_fst(gen, "HugeSynth/Bass", f"Bass_{i:02d}.fst", "HugeSynth", b"\x99" * 16, version="99.0.0.1")
    def_compat_state = b"\x42" * 24
    _make_generator_fst(gen, "HugeSynth", "Default.fst", "HugeSynth", def_compat_state, version="24.0.0.1")
    factory_patches.clear_cache()

    harvest_calls = 0
    orig_harvest = patch_mine.harvest_file

    def _spy_harvest(path):
        nonlocal harvest_calls
        harvest_calls += 1
        return orig_harvest(path)

    monkeypatch.setattr(patch_mine, "harvest_file", _spy_harvest)
    graft_cap = factory_patches.load_factory_generator_graft(
        "HugeSynth", character="bass", target_version=(24, 2, 99), preset_roots=[tmp_path],
    )
    assert graft_cap is not None and graft_cap["ev213"] == def_compat_state
    assert harvest_calls <= 17  # top 16 incompatible Bass_* + preferred Default.fst

    # When even Default.fst is incompatible, total harvest attempts stay capped (not 41!).
    _make_generator_fst(gen, "HugeSynth", "Default.fst", "HugeSynth", b"\x99" * 24, version="99.0.0.1")
    factory_patches.clear_cache()
    harvest_calls = 0
    assert factory_patches.load_factory_generator_graft(
        "HugeSynth", character="bass", target_version=(24, 2, 99), preset_roots=[tmp_path],
    ) is None
    assert harvest_calls <= 17


def test_mr1_m5_fresh_flp_bumps_version_for_fl25_plus_generator_while_keeping_flex_compat(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
):
    from fl_studio_mcp import flp_builder, flp_parser

    fl_root = tmp_path / "FL Studio 2026"
    slicer2_state = b"\x52\x26" * 24
    flex_25_state = b"\x25\x25" * 24
    flex_21_state = b"\x21\x21" * 24

    # Fruity Slicer 2 only has an FL 25.2+ factory preset.
    _make_generator_fst(
        fl_root, "Data/Patches/Plugin presets/Generators/Fruity Slicer 2",
        "Default.fst", "Fruity Slicer 2", slicer2_state, version="25.2.0.5098",
    )
    # FLEX has BOTH a newer 25.2 preset in Plugin database AND a compatible 21.0 preset in Data/System.
    _make_generator_fst(
        fl_root, "Data/Patches/Plugin database/Generators/Synth classic",
        "FLEX.fst", "FLEX", flex_25_state, version="25.2.99.5000",
    )
    _make_generator_fst(
        fl_root, "Data/System", "FLEX.fst", "FLEX", flex_21_state, version="21.0.0.1",
    )
    # FutureSynth has FL 99.0.0.1 (above (26, 99, 99)) -> must NOT graft or bump version!
    _make_generator_fst(
        fl_root, "Data/Patches/Plugin presets/Generators/FutureSynth",
        "Default.fst", "FutureSynth", b"\x99" * 24, version="99.0.0.1",
    )

    monkeypatch.setenv("FLMCP_FL_PRESET_DIR", str(fl_root))
    factory_patches.clear_cache()

    # 1. Fresh FLP with Fruity Slicer 2 retries at (26, 99, 99), grafts ev 213, and bumps header to 26.2.0.5858.
    out_s2 = tmp_path / "slicer2_fresh.flp"
    res_s2 = flp_builder.build_flp(
        out_s2,
        tempo=130.0,
        channels=[{"name": "Break Slicer", "kind": "generator", "plugin": "Fruity Slicer 2", "mixer_track": 1}],
        patterns=[{"index": 1, "name": "Beat", "notes": [{"midi": 60, "start_bar": 0.0, "length_bars": 0.5, "channel": 0}]}],
        placements=[{"pattern": 1, "track": 1, "start_bar": 1.0, "length_bars": 4.0}],
        dry_run=False,
    )
    assert res_s2["ok"] is True
    assert res_s2["warnings"] == []
    assert res_s2["verified"]["fl_version"] == flp_builder._DYNAMIC_FL_VERSION
    raw_s2 = out_s2.read_bytes()
    dlen_s2 = struct.unpack_from("<I", raw_s2, 18)[0]
    blobs_s2 = [bytes(p) for k, p, _ in flp_parser._iter_raw_events(memoryview(raw_s2)[22 : 22 + dlen_s2]) if k == 213]
    assert slicer2_state in blobs_s2

    # 2. Fresh FLP with FLEX keeps picking its compatible FL 21.0 Data/System/FLEX.fst on the first pass!
    out_flex = tmp_path / "flex_fresh.flp"
    res_flex = flp_builder.build_flp(
        out_flex,
        channels=[{"name": "Keys", "kind": "generator", "plugin": "FLEX", "mixer_track": 1}],
        dry_run=False,
    )
    assert res_flex["ok"] is True
    assert res_flex["warnings"] == []
    assert res_flex["verified"]["fl_version"] == flp_builder._DEFAULT_FL_VERSION
    raw_fx = out_flex.read_bytes()
    dlen_fx = struct.unpack_from("<I", raw_fx, 18)[0]
    blobs_fx = [bytes(p) for k, p, _ in flp_parser._iter_raw_events(memoryview(raw_fx)[22 : 22 + dlen_fx]) if k == 213]
    assert flex_21_state in blobs_fx and flex_25_state not in blobs_fx

    # 3. Fresh FLP with FL 99 FutureSynth still refuses grafting and keeps default 24.2 version.
    out_fut = tmp_path / "future_fresh.flp"
    res_fut = flp_builder.build_flp(
        out_fut,
        channels=[{"name": "Future", "kind": "generator", "plugin": "FutureSynth", "mixer_track": 1}],
        dry_run=False,
    )
    assert res_fut["ok"] is True
    assert res_fut["verified"]["fl_version"] == flp_builder._DEFAULT_FL_VERSION
    assert any("FutureSynth" in w for w in res_fut["warnings"])

    # 4. Enriching an existing FL 24.2 project (source_path != None) does NOT bump version for Slicer 2.
    out_enrich = tmp_path / "enriched_s2.flp"
    res_enrich = flp_builder.build_flp(
        out_enrich,
        source_path=out_flex,
        channels=[{"name": "Break Slicer", "kind": "generator", "plugin": "Fruity Slicer 2", "mixer_track": 2}],
        dry_run=False,
    )
    assert res_enrich["ok"] is True
    assert res_enrich["verified"]["fl_version"] == flp_builder._DEFAULT_FL_VERSION
    assert any("Fruity Slicer 2" in w for w in res_enrich["warnings"])
