"""Native effect states for offline-built projects: exact values in, the same values back."""

from __future__ import annotations

import struct

import pytest

from fl_studio_mcp import fx_states
from fl_studio_mcp.fx_states import EFFECTS, build_chain, canonical_name, decode, encode


def _word(state: bytes, index: int) -> int:
    return struct.unpack_from("<i", state, index * 4)[0]


@pytest.mark.parametrize("name", EFFECTS)
def test_defaults_have_the_size_of_the_real_state_and_read_back(name):
    state = encode(name)
    assert len(state) == EFFECTS[name].size
    values = decode(name, state)
    assert encode(name, values) == state
    for key, field in EFFECTS[name].fields.items():
        # FL keeps whole numbers, so a value moves by half a step at most.
        assert values[key] == (field.default if field.choices else pytest.approx(field.default, abs=0.06, rel=0.05)), key


@pytest.mark.parametrize("name", EFFECTS)
def test_both_ends_of_every_range_survive(name):
    for end in ("lo", "hi"):
        params = {k: getattr(f, end) for k, f in EFFECTS[name].fields.items() if not f.choices}
        values = decode(name, encode(name, params))
        for key, wanted in params.items():
            if wanted > -50:
                assert values[key] == pytest.approx(wanted, abs=max(0.3, abs(wanted) * 0.03)), (key, end)


def test_values_measured_in_fl():
    # Raw numbers read from projects saved by FL Studio 26.2.3.
    assert _word(encode("Fruity Limiter"), 1) == 1000  # 0 dB of gain
    assert _word(encode("Fruity Balance", {"volume_db": 0}), 1) == 256
    eq = encode("Fruity Parametric EQ 2", {"bands": [{"type": "low pass", "freq_hz": 20000, "order": "steep 4"}],
                                           "main_level_db": -6})
    assert (_word(eq, 0), _word(eq, 8), _word(eq, 22), _word(eq, 29), _word(eq, 36)) == (8, 65536, 1, -1, -600)


def test_eq_bands_fill_up_from_the_first_and_keep_other_bands_off():
    values = decode("eq", encode("eq", {"bands": [{"type": "high pass", "freq_hz": 95}, {"gain_db": 3, "freq_hz": 2000}]}))
    assert [values[f"band{n}_type"] for n in range(1, 8)] == ["high pass", "peaking", *["off"] * 5]
    assert values["band1_freq_hz"] == pytest.approx(95, rel=0.001)
    assert values["band2_gain_db"] == 3


@pytest.mark.parametrize(("alias", "name"), [("limiter", "Fruity Limiter"), ("EQ", "Fruity Parametric EQ 2"),
                                             ("reverb", "Fruity Reeverb 2"), (" Fruity Delay 3 ", "Fruity Delay 3")])
def test_names_and_aliases(alias, name):
    assert canonical_name(alias) == name


@pytest.mark.parametrize(("plugin", "params", "message"), [
    ("Serum", {}, "supported: Fruity Limiter"),
    ("limiter", {"gain": 3}, "did you mean .*gain_db"),
    ("limiter", {"gain_db": 40}, r"must be -60\.\.18\.1 dB, got 40"),
    ("limiter", {"gain_db": "loud"}, "must be a number in dB"),
    ("limiter", {"gain_db": True}, "must be a number in dB"),
    ("limiter", {"gain_db": float("nan")}, "must be a number in dB"),
    ("delay", {"type": "mono"}, "must be one of fake stereo, stereo, ping pong, off"),
    ("eq", {"bands": [{"freq": 100}]}, "band 1 takes only freq_hz"),
    ("eq", {"bands": [{}] * 8}, "at most 7 bands"),
])
def test_mistakes_are_explained(plugin, params, message):
    with pytest.raises(ValueError, match=message):
        encode(plugin, params)


def test_decode_refuses_another_layout():
    with pytest.raises(ValueError, match="expected 8"):
        decode("Fruity Balance", bytes(12))


def test_chain_slots():
    chain = build_chain(3, [{"plugin": "eq"}, {"plugin": "limiter", "slot": 5, "name": "Ceiling"}, {"plugin": "clipper"}])
    assert [(s["slot"], s["plugin"]) for s in chain["slots"]] == [
        (0, "Fruity Parametric EQ 2"), (5, "Fruity Limiter"), (6, "Fruity Soft Clipper")]
    assert chain["slots"][1]["display_name"] == "Ceiling"
    # The slot header names the mixer track and slot it belongs to.
    assert struct.unpack_from("<2I", chain["slots"][1]["ev212"]) == (3, 5)


@pytest.mark.parametrize(("effects", "message"), [
    ([], "non-empty list"), (["limiter"], "must be an object"), ([{"plugin": "eq", "gain": 1}], "unknown key 'gain'"),
    ([{"plugin": "eq", "slot": 10}], "slot must be 0..9"), ([{"plugin": "eq", "slot": 1}, {"plugin": "eq", "slot": 1}], "used twice"),
])
def test_chain_mistakes(effects, message):
    with pytest.raises(ValueError, match=message):
        build_chain(1, effects)


def test_describe_covers_every_parameter():
    described = fx_states.describe()
    assert set(described) == set(EFFECTS)
    assert described["Fruity Delay 3"]["type"]["choices"][2] == "ping pong"
    assert described["Fruity Parametric EQ 2"]["bands"]["max"] == 7


@pytest.mark.parametrize(("plugin", "params"), [
    ("Fruity Balance", {"volume_db": 5.6}),
    ("Fruity Balance", {"volume_db": 5.62}),
    ("Fruity Stereo Enhancer", {"volume_db": 5.6}),
    ("Fruity Stereo Enhancer", {"volume_db": 5.62}),
    ("Fruity Delay 3", {"time_steps": 0.02}),
    ("Fruity Delay 3", {"time_steps": 0.03}),
])
def test_boundary_values_round_trip_through_encode_decode_encode(plugin, params):
    first = encode(plugin, params)
    decoded = decode(plugin, first)
    assert encode(plugin, decoded) == first


@pytest.mark.parametrize("name", EFFECTS)
@pytest.mark.parametrize("extreme", [0x7FFFFFFF, -0x80000000])
def test_decode_handles_extreme_raw_int32_without_overflow_error(name, extreme):
    import math

    effect = EFFECTS[name]
    corrupt = bytearray(effect.size)
    for field in effect.fields.values():
        struct.pack_into("<i", corrupt, field.word * 4, extreme)
    try:
        decoded = decode(name, bytes(corrupt))
    except ValueError:
        return
    for val in decoded.values():
        if isinstance(val, (int, float)):
            assert math.isfinite(val)


def test_encode_rejects_non_mapping_params():
    with pytest.raises(ValueError, match="must be an object"):
        encode("eq", 42)  # type: ignore[arg-type]


@pytest.mark.parametrize("bad_track", [-1, 501, True, "1", 1.5])
def test_build_chain_validates_track(bad_track):
    with pytest.raises(ValueError, match="track must be an int"):
        build_chain(bad_track, [{"plugin": "eq"}])  # type: ignore[arg-type]


def test_build_chain_treats_none_slot_as_next_free_slot():
    chain = build_chain(2, [{"plugin": "eq", "slot": None}, {"plugin": "limiter", "slot": None}])
    assert [s["slot"] for s in chain["slots"]] == [0, 1]
