"""Write (and read back) the saved state of FL Studio's stock mixer effects, in real units.

An offline-built project can carry an effect only as the opaque state FL stores in
`ev 213`. This module knows the layout of FL's simple native effects, so a chain can be
described the way a mixing engineer would say it::

    {"plugin": "Fruity Limiter", "params": {"gain_db": 4, "ceiling_db": -0.3}}

`build_chain` turns such a list into the slot graft `flp_builder` puts on a mixer track.
`decode` does the opposite for a state read from a project.

Every layout is a row of little-endian 32-bit integers. The field positions and value laws
were measured on FL Studio 26.2.3 by randomising every parameter through the bridge, saving
the project and comparing the display strings with the saved bytes. No third-party or
dynamic state (samples, impulse responses, drawn curves) is covered.
"""

from __future__ import annotations

import difflib
import math
import struct
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any

# FL fader curve shared by the volume wheels of Balance and Stereo Enhancer (unity at 0.8).
_FADER_K = 2.9974
_SILENCE_DB = -120.0


@dataclass(frozen=True)
class Field:
    """One parameter: its word in the state, the real-unit range and the two value laws."""

    word: int
    lo: float
    hi: float
    default: float | str
    unit: str
    to_raw: Callable[[float], float] | None = None
    from_raw: Callable[[int], float] | None = None
    choices: tuple[str, ...] = ()
    choice_base: int = 0


@dataclass(frozen=True)
class Effect:
    """A stock effect: its fixed state bytes and its parameters."""

    size: int
    fields: Mapping[str, Field]
    fixed: Mapping[int, bytes]
    window: tuple[int, int] = (0, 0)
    aliases: tuple[str, ...] = ()


def _linear(word: int, lo: float, hi: float, default: float, unit: str, *, scale: float, offset: float = 0.0) -> Field:
    return Field(word, lo, hi, default, unit, lambda v: v * scale + offset, lambda r: (r - offset) / scale)


def _choice(word: int, names: Sequence[str], default: str, *, base: int = 0) -> Field:
    return Field(word, 0, 0, default, "", choices=tuple(names), choice_base=base)


def _exponential(k: float, top: float, raw_top: float) -> tuple[Callable[[float], float], Callable[[int], float]]:
    """`value = top * (e^(k x) - 1) / (e^k - 1)` with `x = raw / raw_top`."""
    span = math.exp(k) - 1.0
    return (
        lambda v: math.log1p(max(0.0, v) / top * span) / k * raw_top,
        lambda r: top * math.expm1(k * r / raw_top) / span,
    )


def _db_curve(word: int, lo: float, hi: float, default: float, *, k: float, top_db: float, raw_top: float) -> Field:
    to_raw, from_raw = _exponential(k, 10.0 ** (top_db / 20.0), raw_top)

    def back(raw: int) -> float:
        amp = from_raw(raw)
        return 20.0 * math.log10(amp) if amp > 1e-6 else _SILENCE_DB

    return Field(word, lo, hi, default, "dB", lambda v: to_raw(10.0 ** (v / 20.0) if v > _SILENCE_DB else 0.0), back)


def _time_curve(word: int, top_ms: float, default: float) -> Field:
    to_raw, from_raw = _exponential(6.216, top_ms, 10000.0)
    return Field(word, 0.0, top_ms, default, "ms", to_raw, from_raw)


def _fader(word: int, default: float) -> Field:
    """Balance / Stereo Enhancer volume: 0..320, 256 = 0 dB, same law as FL's mixer fader."""
    return _db_curve(word, _SILENCE_DB, 5.62, default, k=_FADER_K, top_db=5.62, raw_top=320.0)


def _ratio_to_raw(ratio: float) -> float:
    if ratio >= 1.0:
        return _RATIO[0](ratio - 1.0)
    return -_RATIO_UP[0](1.0 / ratio - 1.0)


def _ratio_from_raw(raw: int) -> float:
    return 1.0 + _RATIO[1](raw) if raw >= 0 else 1.0 / (1.0 + _RATIO_UP[1](-raw))


_RATIO = _exponential(3.965, 19.0, 1000.0)
_RATIO_UP = _exponential(2.95, 3.0, 1000.0)

_CURVES = tuple(str(i) for i in range(1, 9))
_EQ_BANDS = 7
_EQ_TYPES = ("off", "low pass", "band pass", "high pass", "notch", "low shelf", "peaking", "high shelf")
_EQ_ORDERS = ("steep 8", "steep 6", "steep 4", "2", "gentle 4", "gentle 6", "gentle 8")
_EQ_DEFAULT_FREQS = (45.0, 120.0, 300.0, 1000.0, 3000.0, 7000.0, 12000.0)


def _freq_to_raw(hz: float) -> float:
    return math.log(max(20.0, hz) / 20.0) / math.log(1000.0) * 65536.0


def _freq_from_raw(raw: int) -> float:
    return 20.0 * 1000.0 ** (raw / 65536.0)


def _eq_fields() -> dict[str, Field]:
    out: dict[str, Field] = {}
    for i in range(_EQ_BANDS):
        n = i + 1
        out[f"band{n}_gain_db"] = _linear(1 + i, -18, 18, 0.0, "dB", scale=100.0)
        out[f"band{n}_freq_hz"] = Field(8 + i, 20, 20000, _EQ_DEFAULT_FREQS[i], "Hz", _freq_to_raw, _freq_from_raw)
        out[f"band{n}_width_pct"] = _linear(15 + i, 0, 100, 40.0, "%", scale=655.36)
        out[f"band{n}_type"] = _choice(22 + i, _EQ_TYPES, "off")
        out[f"band{n}_order"] = _choice(29 + i, _EQ_ORDERS, "2", base=-3)
    out["main_level_db"] = _linear(36, -18, 18, 0.0, "dB", scale=100.0)
    return out


EFFECTS: dict[str, Effect] = {
    "Fruity Limiter": Effect(
        169,
        {
            "gain_db": _db_curve(1, -60, 18.1, 0.0, k=3.90, top_db=18.1, raw_top=2000),
            "saturation_db": _db_curve(2, -60, 0, 0.0, k=1.088, top_db=0.0, raw_top=1000),
            "ceiling_db": _db_curve(3, -60, 12, 0.0, k=2.185, top_db=12.0, raw_top=2000),
            "attack_ms": _time_curve(4, 1000.0, 2.0),
            "attack_curve": _choice(5, _CURVES, "3", base=1),
            "release_ms": _time_curve(6, 2000.0, 80.0),
            "release_curve": _choice(7, _CURVES, "3", base=1),
            "sustain_ms": _time_curve(8, 1000.0, 0.0),
            "comp_threshold_db": _db_curve(9, -60, 0, 0.0, k=1.94, top_db=0.0, raw_top=1000),
            "comp_ratio": Field(10, 0.25, 20.0, 1.0, ":1", _ratio_to_raw, _ratio_from_raw),
            "comp_knee_pct": _linear(11, -100, 100, 0.0, "%", scale=10.0),
            "comp_attack_ms": _time_curve(12, 1000.0, 10.0),
            "comp_release_ms": _time_curve(13, 2000.0, 100.0),
            "comp_curve": _choice(14, _CURVES, "3", base=1),
            "comp_rms_ms": _time_curve(15, 1000.0, 1.0),
            "gate_gain_db": _db_curve(16, -60, 0, 0.0, k=1.94, top_db=0.0, raw_top=1000),
            "gate_threshold_db": _db_curve(17, _SILENCE_DB, 0, _SILENCE_DB, k=1.94, top_db=0.0, raw_top=1000),
            "gate_release_ms": _time_curve(18, 2000.0, 100.0),
        },
        {
            0: struct.pack("<i", 7),
            76: bytes.fromhex(
                "e8030000e8030000e80300005b040000030000008813000003000000420b0000e8030000"
                "0000000000000000000000000a1a0000010000008a020000e8030000000000005b100000"
                "320000000000000001010101000000000000000000"
            ),
        },
        (558, 321),
        ("limiter",),
    ),
    "Fruity Parametric EQ 2": Effect(
        354,
        _eq_fields(),
        {
            0: struct.pack("<i", 8),
            148: bytes.fromhex(
                "00" * 28
                + "ab2a00001c4700008e63000000800000729c0000e4b8000055d50000bc9c000044630000446300004463"
                "00004463000044630000bc9c000005000000060000000600000006000000060000000600000007000000"
                + "00" * 39
                + "000102000000000000000200000000000000607f00000001000000000000000300000001000000020000"
                "00020000000200000000000000"
            ),
        },
        (616, 319),
        ("parametric eq 2", "eq", "eq 2", "peq2"),
    ),
    "Fruity Soft Clipper": Effect(
        8,
        {
            "threshold_db": _db_curve(0, -51, 0, 0.0, k=1.945, top_db=0.0, raw_top=127),
            "post_pct": _linear(1, 0, 100, 80.0, "%", scale=1.6),
        },
        {},
        aliases=("soft clipper", "clipper"),
    ),
    "Fruity Fast Dist": Effect(
        20,
        {
            "pre_pct": _linear(0, 0, 100, 66.7, "%", scale=1.92),
            "threshold_pct": _linear(1, 10, 100, 100.0, "%", scale=0.1),
            "type": _choice(2, ("a", "b"), "a"),
            "mix_pct": _linear(3, 0, 100, 100.0, "%", scale=1.28),
            "post_pct": _linear(4, 0, 100, 100.0, "%", scale=1.28),
        },
        {},
        aliases=("fast dist", "distortion"),
    ),
    "Fruity Balance": Effect(
        8,
        {
            "pan_pct": _linear(0, -100, 100, 0.0, "%", scale=1.28),
            "volume_db": _fader(1, 0.0),
        },
        {},
        (227, 148),
        ("balance", "gain"),
    ),
    "Fruity Stereo Enhancer": Effect(
        24,
        {
            "pan_pct": _linear(0, -100, 100, 0.0, "%", scale=1.28),
            "volume_db": _fader(1, 0.0),
            "width_pct": _linear(2, -100, 100, 0.0, "%", scale=-0.96),
            "phase_invert": _choice(5, ("none", "left", "right"), "none"),
        },
        {},
        (273, 58),
        ("stereo enhancer", "width"),
    ),
    "Fruity Compressor": Effect(
        36,
        {
            "threshold_db": _linear(1, -60, 0, 0.0, "dB", scale=10.0),
            "ratio": _linear(2, 0.4, 30, 1.0, ":1", scale=10.0),
            "gain_db": _linear(3, -30, 30, 0.0, "dB", scale=10.0),
            "attack_ms": _linear(4, 0, 400, 10.0, "ms", scale=10.0),
            "release_ms": _linear(5, 1, 4000, 200.0, "ms", scale=1.0),
            "type": _choice(
                6, ("hard", "medium", "vintage", "soft", "hard/r", "medium/r", "vintage/r", "soft/r"), "medium"
            ),
        },
        {0: struct.pack("<i", 3), 28: struct.pack("<i", 1)},
        (500, 105),
        ("compressor",),
    ),
    "Soundgoodizer": Effect(
        12,
        {
            "mode": _choice(1, ("a", "b", "c", "d"), "a"),
            "amount_pct": _linear(2, 0, 100, 40.0, "%", scale=10.0),
        },
        {0: struct.pack("<i", 3)},
    ),
    "Fruity Blood Overdrive": Effect(
        36,
        {
            "pre_band_pct": _linear(1, 0, 100, 0.0, "%", scale=100.0),
            "color_pct": _linear(2, 0, 100, 50.0, "%", scale=100.0),
            "drive_pct": _linear(3, 0, 100, 0.0, "%", scale=100.0),
            "x100": _choice(4, ("off", "on"), "off"),
            "post_filter_pct": _linear(5, 0, 100, 100.0, "%", scale=100.0),
            "post_gain_pct": _linear(6, -100, 0, 0.0, "%", scale=100.0, offset=10000.0),
        },
        {0: struct.pack("<i", 3)},
        (420, 180),
        ("blood overdrive", "overdrive"),
    ),
    "Fruity Reeverb 2": Effect(
        66,
        {
            "low_cut_hz": _linear(1, 19, 3000, 150.0, "Hz", scale=1.0),
            "high_cut_khz": _linear(2, 0.5, 22.1, 9.0, "kHz", scale=10.0),
            "predelay_ms": _linear(3, 0, 1000, 10.0, "ms", scale=0.384),
            "size": _linear(4, 1, 100, 50.0, "", scale=1.0),
            "diffusion_pct": _linear(5, 0, 100, 100.0, "%", scale=1.0),
            "decay_s": _linear(6, 0.1, 20, 1.5, "s", scale=10.0),
            "damping_khz": _linear(7, 0.5, 22.1, 6.0, "kHz", scale=10.0),
            "bass_pct": _linear(8, 20, 300, 100.0, "%", scale=1.0),
            "crossover_hz": _linear(9, 20, 2000, 500.0, "Hz", scale=1.0),
            "width_pct": _linear(10, -100, 100, 0.0, "%", scale=-0.64),
            "dry_pct": _linear(11, 0, 125, 100.0, "%", scale=1.28),
            "early_pct": _linear(12, 0, 125, 20.0, "%", scale=1.28),
            "wet_pct": _linear(13, 0, 125, 20.0, "%", scale=1.28),
            "mod_speed_pct": _linear(14, 0, 100, 0.0, "%", scale=20.48),
            "mod_depth_pct": _linear(15, 0, 100, 0.0, "%", scale=20.48),
        },
        {0: struct.pack("<i", 10001)},
        aliases=("reeverb 2", "reeverb", "reverb"),
    ),
    "Fruity Delay 3": Effect(
        108,
        {
            "input_pct": _linear(1, 0, 100, 100.0, "%", scale=60.0),
            "type": _choice(2, ("fake stereo", "stereo", "ping pong", "off"), "stereo"),
            "tempo_sync": _choice(3, ("off", "on"), "on"),
            "keep_pitch": _choice(4, ("off", "on"), "on"),
            "time_steps": _linear(5, 0.02, 16, 3.0, "steps", scale=48.0),
            "offset_pct": _linear(6, -100, 100, 0.0, "%", scale=30.0, offset=3000.0),
            "smoothing_pct": _linear(7, 0, 100, 10.0, "%", scale=10.0),
            "stereo_pct": _linear(8, 0, 100, 0.0, "%", scale=60.0),
            "mod_rate_pct": _linear(9, 0, 100, 0.0, "%", scale=60.0),
            "mod_time_pct": _linear(10, 0, 100, 0.0, "%", scale=60.0),
            "mod_cutoff_pct": _linear(11, 0, 100, 0.0, "%", scale=60.0),
            "diffusion_pct": _linear(12, 0, 100, 0.0, "%", scale=60.0),
            "diffusion_spread_pct": _linear(13, 0, 100, 0.0, "%", scale=60.0),
            "drive_type": _choice(14, ("limit", "saturate"), "limit"),
            "feedback_pct": _linear(15, 0, 125, 35.0, "%", scale=48.0),
            "filter": _choice(16, ("low pass", "high pass", "band pass", "off"), "off"),
            "cutoff_pct": _linear(17, 0, 100, 100.0, "%", scale=60.0),
            "resonance_pct": _linear(18, 0, 100, 0.0, "%", scale=60.0),
            "drive_pct": _linear(19, 0, 100, 0.0, "%", scale=60.0),
            "drive_knee_pct": _linear(20, 0, 100, 50.0, "%", scale=60.0),
            "drive_symmetry_pct": _linear(21, 0, 100, 50.0, "%", scale=60.0),
            "sample_rate_pct": _linear(22, 0, 100, 100.0, "%", scale=600.0),
            "bits_pct": _linear(23, 0, 100, 100.0, "%", scale=60.0),
            "wet_pct": _linear(24, 0, 100, 40.0, "%", scale=60.0),
            "tone_pct": _linear(25, -100, 100, 0.0, "%", scale=30.0),
            "dry_pct": _linear(26, 0, 100, 100.0, "%", scale=60.0),
        },
        {0: struct.pack("<i", 1)},
        aliases=("delay 3", "delay"),
    ),
}

_ALIASES = {
    alias: name for name, effect in EFFECTS.items() for alias in (name.lower(), *effect.aliases)
}
_BAND_KEYS = {"type", "freq_hz", "gain_db", "width_pct", "order"}


def canonical_name(plugin: str) -> str:
    """Resolve an effect name or alias; raise `ValueError` naming the supported effects."""
    key = str(plugin or "").strip().lower()
    if key in _ALIASES:
        return _ALIASES[key]
    raise ValueError(f"No offline state for effect {plugin!r}; supported: {', '.join(EFFECTS)}")


def _raw_value(plugin: str, name: str, field: Field, value: Any) -> int:
    if field.choices:
        if isinstance(value, bool):
            value = "on" if value else "off"
        text = str(value).strip().lower().replace("_", " ")
        if text not in field.choices:
            raise ValueError(f"{plugin} {name} must be one of {', '.join(field.choices)}; got {value!r}")
        return field.choices.index(text) + field.choice_base
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        raise ValueError(f"{plugin} {name} must be a number in {field.unit or 'units'}, got {value!r}")
    if not field.lo <= value <= field.hi:
        raise ValueError(f"{plugin} {name} must be {field.lo:g}..{field.hi:g} {field.unit}".rstrip() + f", got {value:g}")
    assert field.to_raw is not None
    return int(round(field.to_raw(float(value))))


def _expand_bands(plugin: str, params: Mapping[str, Any]) -> dict[str, Any]:
    """EQ 2 also takes `bands=[{"type", "freq_hz", "gain_db", "width_pct", "order"}, …]`."""
    out = dict(params)
    bands = out.pop("bands", None)
    if bands is None:
        return out
    if not isinstance(bands, (list, tuple)) or len(bands) > _EQ_BANDS:
        raise ValueError(f"{plugin} bands must be a list of at most {_EQ_BANDS} bands")
    for i, band in enumerate(bands, 1):
        if not isinstance(band, Mapping) or set(band) - _BAND_KEYS:
            raise ValueError(f"{plugin} band {i} takes only {', '.join(sorted(_BAND_KEYS))}")
        out.setdefault(f"band{i}_type", band.get("type", "peaking"))
        for key in _BAND_KEYS - {"type"}:
            if key in band:
                out[f"band{i}_{key}"] = band[key]
    return out


def encode(plugin: str, params: Mapping[str, Any] | None = None) -> bytes:
    """Return the `ev 213` state of `plugin` with `params` in real units (others neutral)."""
    name = canonical_name(plugin)
    effect = EFFECTS[name]
    if params is not None and not isinstance(params, Mapping):
        raise ValueError(f"{name} params must be an object, got {type(params).__name__}")
    given = dict(params) if params is not None else {}
    if name == "Fruity Parametric EQ 2":
        given = _expand_bands(name, given)
    unknown = [key for key in given if key not in effect.fields]
    if unknown:
        close = difflib.get_close_matches(unknown[0], effect.fields, n=3, cutoff=0.4) or list(effect.fields)[:8]
        raise ValueError(f"{name} has no parameter {unknown[0]!r}; did you mean {', '.join(close)}?")
    state = bytearray(effect.size)
    for offset, raw in effect.fixed.items():
        state[offset:offset + len(raw)] = raw
    for key, field in effect.fields.items():
        struct.pack_into("<i", state, field.word * 4, _raw_value(name, key, field, given.get(key, field.default)))
    return bytes(state)


def decode(plugin: str, state: bytes) -> dict[str, Any]:
    """Read a saved state back into real units. Raises `ValueError` for an unknown layout."""
    name = canonical_name(plugin)
    effect = EFFECTS[name]
    if len(state) != effect.size:
        raise ValueError(f"{name} state has {len(state)} bytes, expected {effect.size}")
    out: dict[str, Any] = {}
    for key, field in effect.fields.items():
        raw = struct.unpack_from("<i", state, field.word * 4)[0]
        if field.choices:
            index = raw - field.choice_base
            out[key] = field.choices[index] if 0 <= index < len(field.choices) else raw
        else:
            assert field.from_raw is not None
            try:
                val = field.from_raw(raw)
            except (OverflowError, ValueError):
                raise ValueError(f"{name} {key} has out-of-range raw value {raw}") from None
            if not math.isfinite(val):
                raise ValueError(f"{name} {key} has out-of-range raw value {raw}")
            out[key] = round(val, 3)
    return out


def describe() -> dict[str, dict[str, Any]]:
    """Every supported effect with its parameters, ranges, units and neutral values."""
    out: dict[str, dict[str, Any]] = {}
    for name, effect in EFFECTS.items():
        fields = {
            key: {"choices": list(f.choices), "default": f.default}
            if f.choices else {"min": f.lo, "max": f.hi, "unit": f.unit, "default": f.default}
            for key, f in effect.fields.items()
        }
        if name == "Fruity Parametric EQ 2":
            fields = {
                "bands": {"list_of": sorted(_BAND_KEYS), "max": _EQ_BANDS, "types": list(_EQ_TYPES), "orders": list(_EQ_ORDERS)},
                "main_level_db": fields["main_level_db"],
            }
        out[name] = fields
    return out


def _slot_header(track: int, slot: int, window: tuple[int, int]) -> bytes:
    """`ev 212`: wrapper flags and window place. FL hangs on garbage here, so it is written clean."""
    header = bytearray(52)
    struct.pack_into("<5I", header, 0, track, slot, 2, 0, 0x40)
    struct.pack_into("<4i", header, 36, 80 + 24 * slot, 120 + 24 * slot, *window)
    return bytes(header)


def build_chain(track: int, effects: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """Turn `[{"plugin", "params"?, "slot"?, "name"?}, …]` into a mixer-chain graft for `flp_builder`.

    Effects fill slots 0, 1, 2… in order unless `slot` says otherwise.
    """
    if isinstance(track, bool) or not isinstance(track, int) or not 0 <= track <= 500:
        raise ValueError(f"track must be an int 0..500, got {track!r}")
    if not isinstance(effects, (list, tuple)) or not effects:
        raise ValueError("effects must be a non-empty list of {plugin, params}")
    slots: list[dict[str, Any]] = []
    used: set[int] = set()
    next_slot = 0
    for i, effect in enumerate(effects):
        if not isinstance(effect, Mapping) or "plugin" not in effect:
            raise ValueError(f"effects[{i}] must be an object with a 'plugin'")
        extra = set(effect) - {"plugin", "params", "slot", "name"}
        if extra:
            raise ValueError(f"effects[{i}] has unknown key {sorted(extra)[0]!r}; use plugin, params, slot, name")
        slot = effect.get("slot")
        if slot is None:
            slot = next_slot
        if isinstance(slot, bool) or not isinstance(slot, int) or not 0 <= slot <= 9:
            raise ValueError(f"effects[{i}].slot must be 0..9, got {slot!r}")
        if slot in used:
            raise ValueError(f"effects[{i}]: slot {slot} is used twice")
        used.add(slot)
        next_slot = slot + 1
        name = canonical_name(effect["plugin"])
        entry: dict[str, Any] = {
            "slot": slot,
            "plugin": name,
            "ev212": _slot_header(track, slot, EFFECTS[name].window),
            "ev213": encode(name, effect.get("params")),
        }
        if effect.get("name"):
            entry["display_name"] = str(effect["name"])
        slots.append(entry)
    return {"ok": True, "kind": "mixer", "slots": slots}
