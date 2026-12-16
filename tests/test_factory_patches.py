"""Tests for read-only FL Studio factory generator preset discovery and grafting."""

from __future__ import annotations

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
