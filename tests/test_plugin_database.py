from __future__ import annotations

import struct

import pytest

from fl_studio_mcp import paths, plugin_database


@pytest.fixture
def database(tmp_path):
    for rel in [
        "Effects/Dynamics/Fruity Limiter.fst",
        "Effects/Delay reverb/Fruity Reeverb 2.fst",
        "Effects/Delay reverb/Fruity Delay 3.fst",
        "Installed/Effects/VST3/FabFilter Pro-Q 3_x64.fst",
        "Installed/Effects/Fruity/Fruity Limiter.fst",
        "Generators/Synth classic/3x Osc.fst",
    ]:
        f = tmp_path / rel
        f.parent.mkdir(parents=True, exist_ok=True)
        f.write_bytes(b"")
    return tmp_path


def test_list_plugins_dedupes_and_cleans_names(database):
    names = [(e.kind, e.name, e.category) for e in plugin_database.list_plugins(database)]
    assert names == [
        ("effect", "FabFilter Pro-Q 3", "VST3"),
        ("effect", "Fruity Delay 3", "Delay reverb"),
        ("effect", "Fruity Limiter", "Dynamics"),
        ("effect", "Fruity Reeverb 2", "Delay reverb"),
        ("generator", "3x Osc", "Synth classic"),
    ]


def test_search_matches_every_word_in_name_or_category(database):
    assert [e.name for e in plugin_database.search("reverb", root=database)] == [
        "Fruity Delay 3", "Fruity Reeverb 2"]  # the "Delay reverb" category matches too
    assert [e.name for e in plugin_database.search("fruity delay", root=database)] == [
        "Fruity Delay 3", "Fruity Reeverb 2"]
    assert plugin_database.search("osc", "effect", root=database) == []


def test_resolve_prefers_exact_then_unique_matches(database):
    assert plugin_database.resolve("fruity limiter", root=database).category == "Dynamics"
    assert plugin_database.resolve("pro-q", root=database).name == "FabFilter Pro-Q 3"
    with pytest.raises(ValueError, match="matches 3 effects"):
        plugin_database.resolve("fruity", root=database)
    with pytest.raises(ValueError, match="no effect named"):
        plugin_database.resolve("ozone", root=database)
    # Names only: "Fruity Reeverb 2" sits in the "Delay reverb" category but isn't a delay.
    assert plugin_database.resolve("fruity delay", root=database).name == "Fruity Delay 3"
    preset = database / "Effects" / "Dynamics" / "Fruity Limiter.fst"
    assert plugin_database.resolve(str(preset), root=database).path == preset


def test_user_data_dir_override(monkeypatch, tmp_path):
    monkeypatch.setenv("FLMCP_USER_DATA_DIR", str(tmp_path))
    monkeypatch.delenv("FLMCP_BRIDGE_DIR", raising=False)
    assert paths.settings_dir() == tmp_path / "FL Studio" / "Settings"
    assert paths.plugin_database_dir() == tmp_path / "FL Studio" / "Presets" / "Plugin database"
    assert paths.bridge_dir() == tmp_path / "FL Studio" / "Settings" / "Hardware" / "fLMCP Bridge"


def test_documents_dir_is_absolute():
    assert paths.documents_dir().is_absolute()


def test_display_name_only_strips_an_x64_suffix():
    assert plugin_database._display_name("Fruity Reeverb 2_x64") == "Fruity Reeverb 2"
    assert plugin_database._display_name("Foo (x64)") == "Foo"
    assert plugin_database._display_name("Max64") == "Max64"
    assert plugin_database._display_name("Box64") == "Box64"


def test_resolve_makes_relative_presets_absolute(database, monkeypatch):
    monkeypatch.chdir(database)
    entry = plugin_database.resolve("Effects/Dynamics/Fruity Limiter.fst", root=database)
    assert entry.path.is_absolute()


def test_presets_dedupe_user_over_factory_and_resolve(tmp_path):
    user_p = tmp_path / "user"
    factory_p = tmp_path / "factory"
    user_m = tmp_path / "user_mix"
    factory_m = tmp_path / "factory_mix"
    for p in (
        user_p / "Effects/Fruity Reeverb 2/Cathedral.fst",
        factory_p / "Effects/Fruity Reeverb 2/Cathedral.fst",
        factory_p / "Effects/Fruity Reeverb 2/Small Studio.fst",
        factory_p / "Effects/Gross Beat/Momentary/Half Speed.fst",
        factory_p / "Generators/Sytrus/Acid Bass.fst",
        factory_m / "General purpose mastering.fst",
    ):
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(b"fst")

    p_roots = [("user", user_p), ("factory", factory_p)]
    m_roots = [("user", user_m), ("factory", factory_m)]

    eff = plugin_database.list_presets(kind="effect", preset_roots=p_roots, mixer_roots=m_roots)
    assert [(e.plugin, e.name, e.source, e.category) for e in eff] == [
        ("Fruity Reeverb 2", "Cathedral", "user", ""),
        ("Fruity Reeverb 2", "Small Studio", "factory", ""),
        ("Gross Beat", "Half Speed", "factory", "Momentary"),
    ]
    assert [e.name for e in plugin_database.search_presets("half speed", kind="effect", preset_roots=p_roots)] == ["Half Speed"]
    assert plugin_database.resolve_preset("cathedral", plugin="Fruity Reeverb 2", preset_roots=p_roots).source == "user"
    mix = plugin_database.list_presets(kind="mixer", preset_roots=p_roots, mixer_roots=m_roots)
    assert len(mix) == 1 and mix[0].name == "General purpose mastering"
    with pytest.raises(ValueError, match="no effect preset"):
        plugin_database.resolve_preset("nonexistent", preset_roots=p_roots)


# --- what an .fst holds ----------------------------------------------------------------------


def _event(key, payload):
    """An FL event with a length-prefixed payload (keys 192 and up)."""
    size, prefix = len(payload), bytearray([key])
    while size >= 128:
        prefix.append((size & 127) | 128)
        size >>= 7
    return bytes(prefix) + bytes([size]) + payload


def _fst(fmt, *events):
    body = b"".join(events)
    return (b"FLhd" + struct.pack("<IHHH", 6, fmt, 1, 96) + b"FLdt" + struct.pack("<I", len(body)) + body)


def _wrapper(flags):
    return _event(212, bytes(16) + bytes([flags]) + bytes(35))


VERSION = _event(199, b"26.2.3.5893\0")
GENERATOR = _fst(0x30, VERSION, _event(201, b"S\0"), _wrapper(0x51))
EFFECT = _fst(0x30, VERSION, _event(201, b"E\0"), _wrapper(0x41))


@pytest.mark.parametrize(("data", "kind"), [
    (GENERATOR, "generator"),
    (EFFECT, "effect"),
    (GENERATOR + _event(213, bytes(400))[:90], "generator"),  # cut off in the plugin's own data
    (_fst(0x20, VERSION), "channel"),
    (_fst(0x40, VERSION), "mixer"),
    (_fst(0x00, VERSION), None),  # a project
    (_fst(0x30, VERSION), None),
    (_fst(0x30, _event(212, bytes(8))), None),
    (b"", None),
    (b"FLhd", None),
    (b"RIFF" + bytes(40), None),
])
def test_fst_content_kind(tmp_path, data, kind):
    path = tmp_path / "x.fst"
    path.write_bytes(data)
    assert plugin_database.fst_content_kind(path) == kind
    assert plugin_database.fst_content_kind(tmp_path / "missing.fst") is None


@pytest.fixture
def instruments(tmp_path, monkeypatch):
    root = tmp_path / "Plugin database"
    for rel, data in {
        "Generators/Synth/Sytrus.fst": GENERATOR,
        "Generators/Sampler/Sampler.fst": _fst(0x20, VERSION),
        "Generators/Other/VFX Key Mapper.fst": EFFECT,
        "Generators/Other/Unreadable.fst": b"",
        "Effects/Delay reverb/Fruity Reeverb 2.fst": EFFECT,
    }.items():
        file = root / rel
        file.parent.mkdir(parents=True, exist_ok=True)
        file.write_bytes(data)
    monkeypatch.setattr(paths, "plugin_database_dir", lambda: root)
    return root


def test_instrument_file_accepts_instruments(instruments, tmp_path):
    sytrus = plugin_database.instrument_file("sytrus")
    assert (sytrus.name, sytrus.plugin, sytrus.path.name) == ("Sytrus", "Sytrus", "Sytrus.fst")
    assert plugin_database.instrument_file("Sampler").name == "Sampler"
    # The folder says it is an instrument, so an unreadable entry gets a chance.
    assert plugin_database.instrument_file("Unreadable").name == "Unreadable"
    own = tmp_path / "My Bass.fst"
    own.write_bytes(GENERATOR)
    assert plugin_database.instrument_file(str(own)).path == own


def test_instrument_file_refuses_what_fl_would_put_elsewhere(instruments, tmp_path):
    with pytest.raises(ValueError, match="only works inside Patcher"):
        plugin_database.instrument_file("VFX Key Mapper")
    with pytest.raises(ValueError):
        plugin_database.instrument_file("Fruity Reeverb 2")
    for name, data, message in (
        ("Effect.fst", EFFECT, "mixer_load_effect"),
        ("Strip.fst", _fst(0x40, VERSION), "mixer track preset"),
        ("Junk.fst", b"junk", "not a readable"),
    ):
        own = tmp_path / name
        own.write_bytes(data)
        with pytest.raises(ValueError, match=message):
            plugin_database.instrument_file(str(own))


def test_instrument_file_checks_the_preset_not_the_plugin(instruments, tmp_path):
    bass, room = tmp_path / "Bass.fst", tmp_path / "Room.fst"
    bass.write_bytes(GENERATOR)
    room.write_bytes(EFFECT)
    found = plugin_database.instrument_file("Sytrus", str(bass))
    assert found.path == bass and found.plugin == "Sytrus"
    with pytest.raises(ValueError, match="mixer_load_effect"):
        plugin_database.instrument_file("Sytrus", str(room))


def test_resolve_and_resolve_preset_block_relative_traversal_outside_root(tmp_path, monkeypatch):
    outside = tmp_path / "outside.fst"
    outside.write_bytes(GENERATOR)
    db_root = tmp_path / "nested" / "Plugin database"
    preset_root = tmp_path / "nested" / "Presets"
    cwd = tmp_path / "other" / "deep" / "inner"
    for d in (db_root, preset_root, cwd):
        d.mkdir(parents=True)
    monkeypatch.chdir(cwd)

    with pytest.raises(ValueError, match="preset not found"):
        plugin_database.resolve("../../outside.fst", kind="generator", root=db_root)
    with pytest.raises(ValueError, match="preset not found"):
        plugin_database.resolve_preset("../../outside.fst", kind="generator", preset_roots=[("user", preset_root)])
    with pytest.raises(ValueError, match="preset not found"):
        plugin_database.resolve_preset("../../outside.fst", kind="mixer", mixer_roots=[("user", preset_root)])


def test_resolve_and_resolve_preset_reject_empty_query(database, tmp_path):
    with pytest.raises(ValueError, match="must not be empty"):
        plugin_database.resolve("   ", kind="generator", root=database)
    with pytest.raises(ValueError, match="must not be empty"):
        plugin_database.resolve_preset("   ", plugin="Sytrus", preset_roots=[("user", tmp_path)])


@pytest.mark.parametrize("data", [
    b"FLhd" + struct.pack("<IH", 6, 0x20),  # truncated 10-byte channel header without FLdt
    b"FLhd" + struct.pack("<IH", 6, 0x40),  # truncated 10-byte mixer header without FLdt
    b"FLhd" + struct.pack("<IHHH", 6, 0x20, 1, 96) + b"XXXX" + struct.pack("<I", 0),  # bogus chunk magic
    b"FLhd" + struct.pack("<IHHH", 0, 0x30, 1, 96) + b"FLdt" + struct.pack("<I", 0),  # header_len < 6
])
def test_fst_content_kind_rejects_truncated_and_bogus_headers(tmp_path, data):
    path = tmp_path / "bad.fst"
    path.write_bytes(data)
    assert plugin_database.fst_content_kind(path) is None
