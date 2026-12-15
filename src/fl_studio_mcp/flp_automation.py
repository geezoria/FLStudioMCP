"""Encode and decode FL Studio Automation Clip envelopes (ev 234) and controller links (ev 227/230).

Envelope layout (`ev 234`), verified against all 1114 `ev 234` payloads in the FL Studio
2026 install (`Data/**/*.flp`, including every Automation Clip channel of `NewStuff.flp`):

    header, 21 bytes:
        u32  version          always 1
        u32  header_a         64 in 1076 of 1114 clips (0, 38, 59, 123, 128 seen)
        u8   flags            0 or 1
        u32  header_b         always 4
        u32  header_c         always 3
        u32  point_count
    point, 24 bytes each:
        f64  delta_beats      distance from the previous point in quarter notes (first = 0)
        f64  value            0..1
        f32  tension          -1..1
        u8   mode             curve shape of the segment ending at this point (table below)
        u8   reserved[2]      always 0
        u8   tension_sign     0 for the first point, else 1 (tension > 0), 0xFF (< 0), 2 (= 0)
    tail, usually 112 bytes   kept verbatim

The summed `delta_beats` times the project PPQ equals the Playlist clip length
(NewStuff.flp channel 24: 461.0104 beats * 96 = 44257 ticks, its clip length).

Curve mode codes come from FL's own point menu (`PtCurve<N>Menu`, `Tag = N`, in
`FLEngine_x64.dll`): 0 Single curve, 1 Double curve, 2 Hold, 3 Stairs, 4 Smooth
stairs, 5 Pulse, 6 Wave, 7 Single curve 2, 8 Double curve 2, 9 Half sine,
10 Smooth, 11 Single curve 3, 12 Double curve 3.

Controller / Automation Clip link layout (`ev 227` + optional `ev 230`), verified across
all 168 factory `.flp` files in FL Studio 2026 (`1635` `ev 227` records across `63` files,
and `207` `ev 230` mapping-formula strings):

    ev 227 (`FL_RemoteCtrl_Int`), always 20 bytes (`<5I`):
        +0   u32  source_id   Automation Clip (`ch_type == 5`): `(channel_index << 16) | 0`
                              (verified on 1333/1333 records with low u16 == 0).
                              Internal controller plugins (Peak/Formula/Envelope/Keyboard
                              Controller) set low u16 >= 0x8000 (`0x8000 | output_index`).
        +4   u32  legacy_src  0 on freshly saved FL 24–26 links (1407/1635 overall);
                              migrated older projects may retain prior controller IDs.
        +8   u32  param_id    Exact FL `REC_*` parameter identifier (see table below).
        +12  u32  flags       0x00000008 on 1629/1635 links (internal controller link;
                              0x09 seen 4x, 0x0A seen 2x with smoothing enabled).
        +16  u32  smoothing   0x000001D5 (469) on 1633/1635 links (0x15D smoothed, 0xFFFFFE00
                              on 1 pitch link).

    ev 230 (`FL_RemoteCtrl_Formula`), optional NUL-terminated string (UTF-16LE on FL >= 11.5,
        cp1252 on FL < 11.5):
        All 207/207 occurrences immediately follow an `ev 227`. Omitted when the mapping
        formula is FL's default identity `"Input"` (0 occurrences of `"Input"` in 168 FLPs).

    Canonical stream position (verified 63/63 files, 1635/1635 records):
        A single contiguous block of `ev 227` (+ optional `ev 230`) events placed
        immediately after any `ev 226` (`FL_RemoteCtrl_MIDI`) records and immediately
        before the first `ev 64` (`FL_NewChan`).

    Verified `param_id` encoding (`item = param_id >> 16`, `offset = param_id & 0xFFFF`):
        Version split for mixer/FX base (`plug_base`) and send offset (`send_base`):
          * FL >= 24.2 (198/198 records in FL 24.2–26.1): `plug_base = 0x7000` (512 tracks,
            items `0x7000..0xEFFF`), `send_base = 0x2000` (offsets `0x2000..0x21FF`).
          * FL <  24.2 (925/925 records in FL 10.9–24.1): `plug_base = 0x2000` (128 tracks,
            items `0x2000..0x3FFF`), `send_base = 0x1F40` (offsets `0x1F40..0x1FBF`).
        Channel targets (`item = channel < 0x1000`):
          * `0x0000` `channel_volume`   (45 verified)   `0x0001` `channel_pan`     (2 verified)
          * `0x0002` `channel_cutoff`   (7 verified)    `0x0004` `channel_pitch`   (31 verified)
          * `0x0010` `channel_ofs_pan`  (6 verified)    `0x0011` `channel_ofs_vol` (56 verified)
          * `0x8000 + param` `plugin_param` (channel generator, FL 12+, 323 verified / 72 FL 24.2+)
        Global targets (`item = 0x4000`):
          * `0x0000` `master_volume`    (1 verified)    `0x0005` `tempo`           (7 verified)
        Mixer / FX slot targets (`item = plug_base + (track << 6) + slot`):
          * `0x1F00` `slot_mute`        (10 verified)   `0x1F01` `slot_mix`        (161 verified)
          * `0x1FC0` `mixer_volume`     (slot 0, 36)    `0x1FC1` `mixer_pan`       (slot 0, 17)
          * `0x1FC2` `mixer_stereo_sep` (slot 0, 24)    `send_base + dst` `mixer_send` (slot 0, 68)
          * `0x8000 + param` `plugin_param` (mixer FX slot, FL 12+, 780 verified / 102 FL 24.2+)
"""

from __future__ import annotations

import logging
import math
import re
import struct
from typing import Any

from . import flp_builder, flp_parser, flp_writer

log = logging.getLogger(__name__)

HEADER_SIZE = 21
POINT_SIZE = 24
_MAX_POINTS = 65_536
_VALUE_SLACK = 1e-4  # FL's own clips hold float32 noise such as 1.0000403

# Verified ev 227 (FL_RemoteCtrl_Int) & ev 230 (FL_RemoteCtrl_Formula) constants.
LINK_RECORD_SIZE = 20
LINK_FLAGS_DEFAULT = 0x00000008
LINK_SMOOTHING_DEFAULT = 0x000001D5  # 469
_MODERN_LINKS_SINCE = (24, 2)
_UNICODE_SINCE = (11, 5)
_PLUGIN_PARAM_BASE_SINCE = (12, 0)
_PLUG_BASE_MODERN = 0x7000
_PLUG_SPAN_MODERN = 0x8000  # 512 mixer tracks * 64 slots
_PLUG_BASE_LEGACY = 0x2000
_PLUG_SPAN_LEGACY = 0x2000  # 128 mixer tracks * 64 slots
_SEND_BASE_MODERN = 0x2000
_SEND_SPAN_MODERN = 0x200   # 512 destination tracks
_SEND_BASE_LEGACY = 0x1F40
_SEND_SPAN_LEGACY = 0x80    # 128 destination tracks
_REC_MAX_CHAN = 0x1000
_REC_PLUGIN_BASE = 0x8000
_REC_GLOBAL_ITEM = 0x4000
_MAX_FX_SLOTS = 25          # FL 26.2+ dynamic mixer supports slots 0..24

_CHANNEL_PARAM_OFFSETS: dict[str, int] = {
    "channel_volume": 0x0000,
    "channel_pan": 0x0001,
    "channel_cutoff": 0x0002,
    "channel_pitch": 0x0004,
    "channel_ofs_pan": 0x0010,
    "channel_ofs_vol": 0x0011,
}
_CHANNEL_OFFSET_KINDS: dict[int, str] = {off: kind for kind, off in _CHANNEL_PARAM_OFFSETS.items()}

_GLOBAL_PARAM_OFFSETS: dict[str, int] = {
    "master_volume": 0x0000,
    "tempo": 0x0005,
}
_GLOBAL_OFFSET_KINDS: dict[int, str] = {off: kind for kind, off in _GLOBAL_PARAM_OFFSETS.items()}

_MIXER_TRACK_PARAM_OFFSETS: dict[str, int] = {
    "mixer_volume": 0x1FC0,
    "mixer_pan": 0x1FC1,
    "mixer_stereo_sep": 0x1FC2,
}
_MIXER_TRACK_OFFSET_KINDS: dict[int, str] = {off: kind for kind, off in _MIXER_TRACK_PARAM_OFFSETS.items()}

_SLOT_PARAM_OFFSETS: dict[str, int] = {
    "slot_mute": 0x1F00,
    "slot_mix": 0x1F01,
}
_SLOT_OFFSET_KINDS: dict[int, str] = {off: kind for kind, off in _SLOT_PARAM_OFFSETS.items()}

VERIFIED_LINK_TARGET_KINDS: frozenset[str] = frozenset({
    *_CHANNEL_PARAM_OFFSETS,
    *_GLOBAL_PARAM_OFFSETS,
    *_MIXER_TRACK_PARAM_OFFSETS,
    *_SLOT_PARAM_OFFSETS,
    "mixer_send",
    "plugin_param",
    "channel_plugin_param",
})

CURVE_MODES: dict[str, int] = {
    "single_curve": 0,
    "double_curve": 1,
    "hold": 2,
    "stairs": 3,
    "smooth_stairs": 4,
    "pulse": 5,
    "wave": 6,
    "single_curve_2": 7,
    "double_curve_2": 8,
    "half_sine": 9,
    "smooth": 10,
    "single_curve_3": 11,
    "double_curve_3": 12,
}
CURVE_MODE_NAMES: dict[int, str] = {code: name for name, code in CURVE_MODES.items()}

DEFAULT_HEADER = struct.pack("<IIBIII", 1, 64, 0, 4, 3, 0)
DEFAULT_TAIL = bytes.fromhex(
    "01000000ffffffffffffffffffffffffffffffff80000000800000000000000080000000"
    "0500000003000000010000000000000000000000000000000000f03f0000000000000000"
    "0100000000000000fffffffffffffffffffffffffbb20000000000000000000000000000"
    "00000000"
)

# NewStuff.flp channel 23 ("Volume Duck"), the FL 2026 Automation Clip channel layout.
_AUTO_212 = bytes.fromhex(
    "0000000000000000ffffffff0000000050000000000000000000000000000000"
    "000000003a000000640000000000000000000000"
)
_AUTO_209 = bytes.fromhex("0000000000190000000000000400000090000000")
_AUTO_219 = bytes.fromhex("000000000032000000000000000100000000000000000000")
_AUTO_229 = bytes.fromhex("0000000000320000000000000000000000000000")
_AUTO_221 = bytes.fromhex("01000000f401000000")
_AUTO_215 = bytes.fromhex(
    "ffffffff0000000001000000ffffffff3c0000000000803f0000803f0000803f"
    "0000803f0000803f0000000001000000ffffffff000400003000000000000100"
    "a705000000000000000100000000000000000000000000000000000001000000"
    "0000000000000000000000000000000002000000feffffffffffffff00000000"
    "0000000000000000000000000000f03f0000000000000000ffffffff01010000"
    "000000000000e03f"
)
_AUTO_228_A = bytes.fromhex("64000000000000000000000000000000")
_AUTO_228_B = bytes.fromhex("3c000000000000000000000000000000")
_AUTO_218_A = bytes.fromhex(
    "000000000000000064000000204e0000204e00003075000032000000204e0000"
    "0000000064000000204e000000000000b680000000000000000000000000000000000000"
)
_AUTO_218_B = bytes.fromhex(
    "040000000000000064000000204e0000204e00003075000032000000204e0000"
    "0000000064000000204e000000000000b68000000000000000000000000000009bffffff"
)
_AUTO_COLOR_RGB = 0x5C3399  # stored as 0x0099335C (BGR)


def _mode_code(mode: Any) -> int:
    if mode is None:
        return 0
    if isinstance(mode, bool):
        raise ValueError(f"Invalid curve mode {mode!r}")
    if isinstance(mode, int):
        if mode not in CURVE_MODE_NAMES:
            raise ValueError(f"Curve mode code must be 0..12, got {mode}")
        return mode
    key = str(mode).strip().lower().replace(" ", "_").replace("-", "_")
    if key not in CURVE_MODES:
        raise ValueError(f"Unknown curve mode {mode!r}; choose from {', '.join(CURVE_MODES)}")
    return CURVE_MODES[key]


def _mode_name(code: int) -> str:
    return CURVE_MODE_NAMES.get(code, f"mode_{code}")


def _sign_flag(index: int, tension: float) -> int:
    if index == 0:
        return 0
    if tension > 0:
        return 1
    if tension < 0:
        return 0xFF
    return 2


def decode_automation_envelope(raw: bytes, *, beats_per_bar: float = 4.0) -> dict[str, Any]:
    """Decode an FL 24–26 `ev 234` payload.

    Point positions are absolute quarter notes from the clip start (`position_beats`)
    and bars (`bar`, 0-based). `delta_beats` and `raw_header`/`raw_tail` (hex) make
    the result re-encodable byte for byte with `encode_automation_envelope`.
    """
    bpb = _finite(beats_per_bar, "beats_per_bar")
    if bpb <= 0:
        raise ValueError(f"beats_per_bar must be > 0, got {beats_per_bar!r}")
    raw = bytes(raw)
    if len(raw) < HEADER_SIZE:
        raise ValueError(f"Automation envelope is {len(raw)} bytes; the header alone is {HEADER_SIZE}")
    version, header_a, flags, header_b, header_c, count = struct.unpack_from("<IIBIII", raw, 0)
    if count > _MAX_POINTS:
        raise ValueError(f"Automation envelope claims {count} points (limit {_MAX_POINTS})")
    end = HEADER_SIZE + POINT_SIZE * count
    if end > len(raw):
        raise ValueError(f"Automation envelope truncated: {count} points need {end} bytes, have {len(raw)}")
    points = []
    position = 0.0
    for i in range(count):
        delta, value, tension, mode, r1, r2, sign = struct.unpack_from("<ddfBBBB", raw, HEADER_SIZE + POINT_SIZE * i)
        if not (math.isfinite(delta) and math.isfinite(value) and math.isfinite(tension)):
            raise ValueError(f"Automation point {i} contains non-finite float values")
        position += delta
        point = {
            "position_beats": position,
            "bar": position / bpb,
            "delta_beats": delta,
            "value": value,
            "tension": tension,
            "mode": _mode_name(mode),
            "mode_code": mode,
            "tension_sign": sign,
        }
        if r1 or r2:
            point["reserved"] = [r1, r2]
        points.append(point)
    return {
        "version": version,
        "flags": flags,
        "lfo_enabled": None,  # not identified in the header; `flags` holds the raw byte
        "header_a": header_a,
        "header_b": header_b,
        "header_c": header_c,
        "point_count": count,
        "length_beats": position,
        "points": points,
        "raw_header": raw[:HEADER_SIZE].hex(),
        "raw_tail": raw[end:].hex(),
    }


def _as_bytes(value: bytes | str | None, default: bytes) -> bytes:
    if value is None:
        return default
    if isinstance(value, str):
        return bytes.fromhex(value)
    return bytes(value)


def _finite(value: Any, what: str) -> float:
    try:
        number = float(value)
    except (TypeError, ValueError):
        raise ValueError(f"{what} must be a number, got {value!r}") from None
    if not math.isfinite(number):
        raise ValueError(f"{what} must be finite, got {value!r}")
    return number


def encode_automation_envelope(
    points: list[dict[str, Any]],
    *,
    beats_per_bar: float = 4.0,
    raw_header: bytes | str | None = None,
    raw_tail: bytes | str | None = None,
) -> bytes:
    """Encode envelope points into an FL 24–26 `ev 234` payload.

    Each point needs `value` (0..1) and a position: `position_beats` (quarter notes)
    or `bar` (0-based, `beats_per_bar` quarter notes), non-decreasing. Optional
    `tension` (-1..1, default 0) and `mode` (a `CURVE_MODES` name or code 0..12,
    default `single_curve`). A point that carries `delta_beats` (as decoded) uses
    it verbatim. `raw_header`/`raw_tail` default to FL 2026's own values; the
    point count in the header is always rewritten.
    """
    if not isinstance(points, list) or not points:
        raise ValueError("An automation envelope needs at least one point")
    if len(points) > _MAX_POINTS:
        raise ValueError(f"Too many automation points (limit {_MAX_POINTS})")
    bpb = _finite(beats_per_bar, "beats_per_bar")
    if not 0.25 <= bpb <= 32:
        raise ValueError("beats_per_bar must be between 0.25 and 32")
    header = bytearray(_as_bytes(raw_header, DEFAULT_HEADER))
    if len(header) != HEADER_SIZE:
        raise ValueError(f"raw_header must be {HEADER_SIZE} bytes")
    struct.pack_into("<I", header, 17, len(points))
    out = [bytes(header)]
    previous = 0.0
    for i, point in enumerate(points):
        if not isinstance(point, dict):
            raise ValueError(f"point {i} must be an object")
        value = _finite(point.get("value"), f"point {i} value")
        if not -_VALUE_SLACK <= value <= 1.0 + _VALUE_SLACK:
            raise ValueError(f"point {i} value must be within 0..1, got {value}")
        tension = _finite(point.get("tension", 0.0), f"point {i} tension")
        if not -1.0 <= tension <= 1.0:
            raise ValueError(f"point {i} tension must be within -1..1, got {tension}")
        mode_raw = point.get("mode_code") if point.get("mode_code") is not None else point.get("mode")
        mode = _mode_code(mode_raw)
        if point.get("delta_beats") is not None:
            delta = _finite(point["delta_beats"], f"point {i} delta_beats")
            if delta < 0 or (i == 0 and delta != 0):
                raise ValueError(f"point {i} delta_beats must be >= 0 (and 0 for the first point)")
            position = previous + delta
        else:
            if point.get("position_beats") is not None:
                position = _finite(point["position_beats"], f"point {i} position_beats")
            elif point.get("bar") is not None:
                position = _finite(point["bar"], f"point {i} bar") * bpb
            else:
                raise ValueError(f"point {i} needs `position_beats` or `bar`")
            if position < 0:
                raise ValueError(f"point {i} position must be >= 0")
            if i == 0 and position != 0:
                raise ValueError("The first point must sit at position 0 (the clip start)")
            if position < previous:
                raise ValueError(f"point {i} position {position} is before point {i - 1} ({previous})")
            delta = position - previous
        sign = point.get("tension_sign")
        sign = _sign_flag(i, tension) if sign is None else int(sign)
        if not 0 <= sign <= 255:
            raise ValueError(f"point {i} tension_sign must be a byte")
        reserved = point.get("reserved") or (0, 0)
        if not isinstance(reserved, (list, tuple)) or len(reserved) != 2:
            raise ValueError(f"point {i} reserved must be a 2-byte pair")
        r1, r2 = int(reserved[0]), int(reserved[1])
        if not (0 <= r1 <= 255 and 0 <= r2 <= 255):
            raise ValueError(f"point {i} reserved bytes must be 0..255")
        out.append(struct.pack("<ddfBBBB", delta, value, tension, mode, r1, r2, sign))
        previous = position
    out.append(_as_bytes(raw_tail, DEFAULT_TAIL))
    return b"".join(out)


def build_automation_channel_events(
    index: int,
    name: str,
    points: list[dict[str, Any]],
    *,
    color: str | int | None = None,
    beats_per_bar: float = 4.0,
    unicode: bool = True,
    raw_header: bytes | str | None = None,
    raw_tail: bytes | str | None = None,
) -> bytes:
    """Build a complete `ch_type = 5` Automation Clip channel block (events 64 .. 51).

    Mirrors NewStuff.flp's channel 23 event for event. `index` is the 0-based global
    channel index; `color` is `#RRGGBB`, a named color or an `0xRRGGBB` int. Place
    it in the Playlist as a channel clip whose length is the envelope length in
    beats times the PPQ (`automation_length_ticks`).
    """
    if isinstance(index, bool) or not 0 <= int(index) <= 0xFFFF:
        raise ValueError("Channel index must be 0..65535")
    label = str(name or "").strip() or f"Automation {int(index) + 1}"
    envelope = encode_automation_envelope(points, beats_per_bar=beats_per_bar,
                                          raw_header=raw_header, raw_tail=raw_tail)
    enc = flp_writer._encode_event
    s_enc = flp_writer._encode_string
    color_bgr = flp_builder._color_to_fl_bgr(_AUTO_COLOR_RGB if color is None else color)
    return b"".join((
        enc(64, int(index)),                 # FL_NewChan
        enc(21, 5),                          # FL_ChanType = Automation Clip
        enc(201, s_enc("", unicode)),        # FL_PluginName (none)
        enc(212, _AUTO_212),
        enc(203, s_enc(label, unicode)),     # FL_ChanName
        enc(155, 0),
        enc(128, color_bgr),                 # FL_Color (BGR)
        enc(41, 1),
        enc(0, 1),                           # FL_ChanEnabled
        enc(209, _AUTO_209),
        enc(138, 0x00800080),
        enc(139, 0x00010000),
        enc(89, 0),
        enc(97, 0x0080),
        enc(48, 0),
        enc(69, 0x0080),
        enc(86, 0x0100),
        enc(71, 0x0400),
        enc(83, 0),
        enc(74, 0),
        enc(75, 0),
        enc(76, 0),
        enc(85, 0x0800),
        enc(131, 0x00800000),
        enc(70, 0),
        enc(104, 0),                         # FL_FXTrack
        enc(50, 1),
        enc(219, _AUTO_219),
        enc(229, _AUTO_229),
        enc(221, _AUTO_221),
        enc(215, _AUTO_215),
        enc(132, 0),
        enc(144, 0),
        enc(145, 1),
        enc(234, envelope),                  # automation envelope points
        enc(32, 0),
        enc(228, _AUTO_228_A),
        enc(228, _AUTO_228_B),
        enc(218, _AUTO_218_A),
        enc(218, _AUTO_218_B),
        enc(218, _AUTO_218_A),
        enc(218, _AUTO_218_A),
        enc(218, _AUTO_218_A),
        enc(143, 3),
        enc(20, 0),
        enc(170, 0xFFFFFFFF),
        enc(51, 0),
    ))


def automation_length_ticks(points: list[dict[str, Any]], *, ppq: int = 96, beats_per_bar: float = 4.0) -> int:
    """Playlist clip length in ticks for `points` (last point's position × PPQ)."""
    decoded = decode_automation_envelope(encode_automation_envelope(points, beats_per_bar=beats_per_bar),
                                         beats_per_bar=beats_per_bar)
    return int(round(decoded["length_beats"] * ppq))


def iter_automation_envelopes(data: bytes) -> list[dict[str, Any]]:
    """Find every `ev 234` envelope in FLP bytes: `[{channel, name, raw}]`, `raw` being the payload.

    Only project (`.flp`, FLhd format 0) automation envelopes are verified. Automation
    presets (`.fst`) and other FLhd files use a different layout, so they are skipped
    with a logged warning and return `[]`.
    """
    if len(data) < 22 or data[:4] != b"FLhd":
        raise ValueError("Expected an FLhd project header")
    hsize, fmt = struct.unpack_from("<IH", data, 4)
    if hsize != 6 or data[14:18] != b"FLdt":
        raise ValueError("Unsupported FLhd header or missing FLdt chunk")
    if fmt != 0:
        log.warning("Skipping automation envelopes of a non-project FLhd file (format %d); only .flp is verified", fmt)
        return []
    dt_len = struct.unpack_from("<I", data, 18)[0]
    if 22 + dt_len > len(data):
        raise ValueError("Incomplete FLdt chunk")
    found = []
    channel: int | None = None
    name: str | None = None
    unicode = True
    for key, payload in flp_parser._events(memoryview(data)[22:22 + dt_len]):
        if key == 199:
            ver_text = bytes(payload).decode("ascii", "replace").rstrip("\0")
            nums = tuple(int(v) for v in re.findall(r"\d+", ver_text)[:3])
            if nums:
                unicode = nums >= _UNICODE_SINCE
        elif key == 64:
            channel, name = int.from_bytes(payload, "little"), None
        elif key in (65, 99, 233, 236):
            channel = None
        elif key in (192, 203) and channel is not None:
            name = flp_parser._string(payload, unicode)
        elif key == 234:
            found.append({"channel": channel, "name": name, "raw": bytes(payload)})
    return found


# ---------------------------------------------------------------------------
# Controller / Automation Clip linking (ev 227 + optional ev 230)
# ---------------------------------------------------------------------------

def _split_flp_container(data: bytes) -> tuple[bytes | None, bytes]:
    """Return `(header_18_bytes, body_bytes)` for a full `.flp`, else `(None, raw_body)`."""
    raw = bytes(data)
    if (
        len(raw) >= 22
        and raw[:4] == b"FLhd"
        and struct.unpack_from("<I", raw, 4)[0] == 6
        and raw[14:18] == b"FLdt"
    ):
        dt_len = struct.unpack_from("<I", raw, 18)[0]
        if 22 + dt_len > len(raw):
            raise ValueError("Incomplete FLdt chunk")
        if 22 + dt_len == len(raw):
            return raw[:18], raw[22:]
    return None, raw


def _parse_version_tuple(version: Any) -> tuple[int, ...] | None:
    if version is None:
        return None
    if isinstance(version, (tuple, list)):
        if not version:
            return None
        parts = []
        for item in version[:3]:
            if isinstance(item, bool) or not isinstance(item, int) or item < 0:
                raise ValueError(f"target_version components must be non-negative integers, got {version!r}")
            parts.append(item)
        return tuple(parts)
    if isinstance(version, str):
        nums = tuple(int(v) for v in re.findall(r"\d+", version)[:3])
        return nums or None
    raise ValueError(f"Unsupported version specifier {version!r}")


def _detect_version_from_events(events: list[tuple[int, memoryview, memoryview]]) -> tuple[int, ...] | None:
    for key, payload, _ in events:
        if key == 199:
            ver_text = bytes(payload).decode("cp1252", "replace").rstrip("\0")
            nums = tuple(int(v) for v in re.findall(r"\d+", ver_text)[:3])
            return nums or None
    return None


def _infer_plug_base_from_events(events: list[tuple[int, memoryview, memoryview]]) -> int | None:
    for key, payload, _ in events:
        if key == 227 and len(payload) == LINK_RECORD_SIZE:
            pid = struct.unpack_from("<I", payload, 8)[0]
            item = pid >> 16
            if _PLUG_BASE_MODERN <= item < _PLUG_BASE_MODERN + _PLUG_SPAN_MODERN:
                return _PLUG_BASE_MODERN
            if _PLUG_BASE_LEGACY <= item < _PLUG_BASE_LEGACY + _PLUG_SPAN_LEGACY:
                return _PLUG_BASE_LEGACY
    for key, payload, _ in events:
        if key == 225 and len(payload) >= 12 and len(payload) % 12 == 0:
            for pos in range(0, len(payload), 12):
                item = struct.unpack_from("<I", payload, pos + 4)[0] >> 16
                if _PLUG_BASE_MODERN <= item < _PLUG_BASE_MODERN + _PLUG_SPAN_MODERN:
                    return _PLUG_BASE_MODERN
                if _PLUG_BASE_LEGACY <= item < _PLUG_BASE_LEGACY + _PLUG_SPAN_LEGACY:
                    return _PLUG_BASE_LEGACY
    return None


def _require_int(value: Any, what: str, *, lo: int, hi: int) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f"{what} must be an integer in {lo}..{hi}, got {value!r}")
    if not lo <= value <= hi:
        raise ValueError(f"{what} must be in {lo}..{hi}, got {value}")
    return value


def _link_layout_for_version(
    target_version: tuple[int, ...] | None,
    *,
    inferred_base: int | None = None,
) -> tuple[int, int, int, bool]:
    """Return `(plug_base, send_base, max_tracks, unicode)` for `target_version`."""
    ver = _parse_version_tuple(target_version)
    if ver is not None:
        modern = ver >= _MODERN_LINKS_SINCE
        unicode = ver >= _UNICODE_SINCE
    elif inferred_base is not None:
        modern = inferred_base == _PLUG_BASE_MODERN
        unicode = True
    else:
        modern = True
        unicode = True
    if modern:
        return _PLUG_BASE_MODERN, _SEND_BASE_MODERN, _SEND_SPAN_MODERN, unicode
    return _PLUG_BASE_LEGACY, _SEND_BASE_LEGACY, _SEND_SPAN_LEGACY, unicode


def _decode_param_id(pid: int, *, version: tuple[int, ...] | None = None) -> dict[str, Any]:
    """Decode an FL `REC_*` `param_id` from `ev 227` into a structured target descriptor."""
    item = (pid >> 16) & 0xFFFF
    offset = pid & 0xFFFF
    base_info: dict[str, Any] = {
        "kind": "unknown",
        "track": None,
        "slot": None,
        "channel": None,
        "param": None,
        "dst": None,
    }
    if item < _REC_MAX_CHAN:
        base_info["channel"] = item
        if offset in _CHANNEL_OFFSET_KINDS:
            base_info["kind"] = _CHANNEL_OFFSET_KINDS[offset]
        elif offset >= _REC_PLUGIN_BASE and (version is None or version >= _PLUGIN_PARAM_BASE_SINCE):
            base_info["kind"] = "plugin_param"
            base_info["param"] = offset - _REC_PLUGIN_BASE
        return base_info

    if item == _REC_GLOBAL_ITEM:
        if offset in _GLOBAL_OFFSET_KINDS:
            base_info["kind"] = _GLOBAL_OFFSET_KINDS[offset]
        return base_info

    if _PLUG_BASE_MODERN <= item < _PLUG_BASE_MODERN + _PLUG_SPAN_MODERN:
        plug_base, send_base, send_span = _PLUG_BASE_MODERN, _SEND_BASE_MODERN, _SEND_SPAN_MODERN
    elif _PLUG_BASE_LEGACY <= item < _PLUG_BASE_LEGACY + _PLUG_SPAN_LEGACY:
        plug_base, send_base, send_span = _PLUG_BASE_LEGACY, _SEND_BASE_LEGACY, _SEND_SPAN_LEGACY
    else:
        return base_info

    local = item - plug_base
    track = local >> 6
    slot = local & 0x3F
    base_info["track"] = track
    if offset in _SLOT_OFFSET_KINDS:
        base_info["kind"] = _SLOT_OFFSET_KINDS[offset]
        base_info["slot"] = slot
    elif offset >= _REC_PLUGIN_BASE and (version is None or version >= _PLUGIN_PARAM_BASE_SINCE):
        base_info["kind"] = "plugin_param"
        base_info["slot"] = slot
        base_info["param"] = offset - _REC_PLUGIN_BASE
    elif offset in _MIXER_TRACK_OFFSET_KINDS and slot == 0:
        base_info["kind"] = _MIXER_TRACK_OFFSET_KINDS[offset]
    elif send_base <= offset < send_base + send_span and slot == 0:
        base_info["kind"] = "mixer_send"
        base_info["dst"] = offset - send_base
    elif 0x1FD0 <= offset <= 0x1FEF:
        base_info["kind"] = "mixer_eq"
    return base_info


def _encode_param_id(
    target: dict[str, Any],
    *,
    plug_base: int,
    send_base: int,
    max_tracks: int,
    target_version: tuple[int, ...] | None,
) -> int:
    if not isinstance(target, dict):
        raise ValueError(f"Automation link target must be a dict, got {type(target).__name__}")
    raw_kind = target.get("kind")
    if not isinstance(raw_kind, str) or not raw_kind.strip():
        raise ValueError("Automation link target requires a non-empty string 'kind'")
    kind = raw_kind.strip().lower()
    if kind not in VERIFIED_LINK_TARGET_KINDS:
        supported = ", ".join(sorted(VERIFIED_LINK_TARGET_KINDS))
        raise ValueError(
            f"Unsupported or unverified automation target kind {raw_kind!r}; "
            f"verified kinds are: {supported}"
        )

    if kind in _GLOBAL_PARAM_OFFSETS:
        return (_REC_GLOBAL_ITEM << 16) | _GLOBAL_PARAM_OFFSETS[kind]

    if kind in _CHANNEL_PARAM_OFFSETS:
        ch = _require_int(target.get("channel"), "target.channel", lo=0, hi=_REC_MAX_CHAN - 1)
        return (ch << 16) | _CHANNEL_PARAM_OFFSETS[kind]

    if kind in _MIXER_TRACK_PARAM_OFFSETS:
        track = _require_int(target.get("track"), "target.track", lo=0, hi=max_tracks - 1)
        return ((plug_base + (track << 6)) << 16) | _MIXER_TRACK_PARAM_OFFSETS[kind]

    if kind == "mixer_send":
        track = _require_int(target.get("track"), "target.track", lo=0, hi=max_tracks - 1)
        dst = _require_int(target.get("dst"), "target.dst", lo=0, hi=max_tracks - 1)
        return ((plug_base + (track << 6)) << 16) | (send_base + dst)

    if kind in _SLOT_PARAM_OFFSETS:
        track = _require_int(target.get("track"), "target.track", lo=0, hi=max_tracks - 1)
        slot = _require_int(target.get("slot"), "target.slot", lo=0, hi=_MAX_FX_SLOTS - 1)
        return ((plug_base + (track << 6) + slot) << 16) | _SLOT_PARAM_OFFSETS[kind]

    # plugin_param (mixer FX slot or channel generator) / channel_plugin_param alias
    if target_version is not None and target_version < _PLUGIN_PARAM_BASE_SINCE:
        shown = ".".join(str(v) for v in target_version)
        raise ValueError(
            f"plugin_param automation links require FL Studio 12+ (0x8000 parameter base); "
            f"got FL {shown}"
        )
    param = _require_int(target.get("param"), "target.param", lo=0, hi=0x7FFF)
    has_channel = target.get("channel") is not None
    has_mixer = target.get("track") is not None or target.get("slot") is not None
    if kind == "channel_plugin_param":
        if has_mixer:
            raise ValueError("channel_plugin_param takes 'channel' and 'param', not 'track'/'slot'")
        ch = _require_int(target.get("channel"), "target.channel", lo=0, hi=_REC_MAX_CHAN - 1)
        return (ch << 16) | (_REC_PLUGIN_BASE + param)
    if has_channel and has_mixer:
        raise ValueError("plugin_param target cannot specify both 'channel' and 'track'/'slot'")
    if has_channel:
        ch = _require_int(target.get("channel"), "target.channel", lo=0, hi=_REC_MAX_CHAN - 1)
        return (ch << 16) | (_REC_PLUGIN_BASE + param)
    if not has_mixer:
        raise ValueError("plugin_param target requires either ('track', 'slot', 'param') or ('channel', 'param')")
    track = _require_int(target.get("track"), "target.track", lo=0, hi=max_tracks - 1)
    slot = _require_int(target.get("slot"), "target.slot", lo=0, hi=_MAX_FX_SLOTS - 1)
    return ((plug_base + (track << 6) + slot) << 16) | (_REC_PLUGIN_BASE + param)


def _normalize_formula(formula: Any) -> str | None:
    if formula is None:
        return None
    if not isinstance(formula, str):
        raise ValueError(f"Automation link formula must be a string, got {type(formula).__name__}")
    cleaned = formula.strip()
    if not cleaned or cleaned == "Input":
        return None
    return cleaned


def decode_automation_links(
    body: bytes,
    *,
    version: tuple[int, ...] | None = None,
) -> list[dict[str, Any]]:
    """Extract all `ev 227` controller links (+ optional `ev 230` formulas) from an FLP body.

    Accepts either a raw `FLdt` event-stream body or a complete `.flp` container.
    Automation Clip links (`source_id & 0xFFFF == 0`) set `source_kind = "automation_clip"`
    and `channel_index = source_id >> 16`. Internal controller plugin links (Peak/Formula/
    Envelope Controller) set `source_kind = "internal_controller"` and `channel_index = None`.
    """
    _, raw_body = _split_flp_container(body)
    events = list(flp_parser._iter_raw_events(memoryview(raw_body)))
    eff_ver = _parse_version_tuple(version)
    if eff_ver is None:
        eff_ver = _detect_version_from_events(events)
    unicode = True if eff_ver is None else eff_ver >= _UNICODE_SINCE

    links: list[dict[str, Any]] = []
    idx = 0
    total = len(events)
    while idx < total:
        key, payload, _ = events[idx]
        if key == 227:
            if len(payload) != LINK_RECORD_SIZE:
                raise ValueError(f"ev 227 link record must be {LINK_RECORD_SIZE} bytes, got {len(payload)}")
            source_id, _legacy_src, param_id, flags, smoothing = struct.unpack("<5I", payload)
            formula: str | None = None
            if idx + 1 < total and events[idx + 1][0] == 230:
                formula = flp_parser._string(events[idx + 1][1], unicode)
                idx += 1
            is_auto_clip = (source_id & 0xFFFF) == 0
            decoded_target = _decode_param_id(param_id, version=eff_ver)
            links.append({
                "source_kind": "automation_clip" if is_auto_clip else "internal_controller",
                "channel_index": (source_id >> 16) if is_auto_clip else None,
                "source_id": source_id,
                "kind": decoded_target["kind"],
                "param_id": param_id,
                "track": decoded_target["track"],
                "slot": decoded_target["slot"],
                "channel": decoded_target["channel"],
                "param": decoded_target["param"],
                "dst": decoded_target["dst"],
                "formula": formula,
                "flags": flags,
                "smoothing": smoothing,
            })
        idx += 1
    return links


def encode_automation_link(
    channel_index: int,
    target: dict[str, Any],
    *,
    target_version: tuple[int, ...] | None = None,
) -> bytes:
    """Encode an Automation Clip -> parameter link (`ev 227`, plus optional `ev 230` formula).

    `channel_index` is the 0-based global channel index of the Automation Clip (`ch_type = 5`).
    `target` specifies a verified target parameter dict:
      - `{"kind": "mixer_volume" | "mixer_pan" | "mixer_stereo_sep", "track": int}`
      - `{"kind": "mixer_send", "track": int, "dst": int}`
      - `{"kind": "channel_volume" | "channel_pan" | "channel_pitch" | "channel_cutoff"
         | "channel_ofs_vol" | "channel_ofs_pan", "channel": int}`
      - `{"kind": "tempo"}` or `{"kind": "master_volume"}`
      - `{"kind": "slot_mix" | "slot_mute", "track": int, "slot": int}`
      - `{"kind": "plugin_param", "track": int, "slot": int, "param": int}`
      - `{"kind": "plugin_param", "channel": int, "param": int}` (or `"channel_plugin_param"`)
    Optional keys in `target`: `formula` (str; omitted or `"Input"` omits `ev 230`),
    `flags` (u32, default `0x08`), `smoothing` (u32, default `0x1D5` = 469).
    """
    ch = _require_int(channel_index, "channel_index", lo=0, hi=_REC_MAX_CHAN - 1)
    ver = _parse_version_tuple(target_version)
    plug_base, send_base, max_tracks, unicode = _link_layout_for_version(ver)
    param_id = _encode_param_id(
        target,
        plug_base=plug_base,
        send_base=send_base,
        max_tracks=max_tracks,
        target_version=ver,
    )
    flags = _require_int(target.get("flags", LINK_FLAGS_DEFAULT), "target.flags", lo=0, hi=0xFFFFFFFF)
    smoothing = _require_int(
        target.get("smoothing", LINK_SMOOTHING_DEFAULT), "target.smoothing", lo=0, hi=0xFFFFFFFF
    )
    formula = _normalize_formula(target.get("formula"))
    source_id = ch << 16
    payload_227 = struct.pack("<5I", source_id, 0, param_id, flags, smoothing)
    enc = flp_writer._encode_event
    out = enc(227, payload_227)
    if formula is not None:
        out += enc(230, flp_writer._encode_string(formula, unicode))
    return out


def _normalize_link_entry(entry: dict[str, Any], idx: int) -> tuple[int, dict[str, Any]]:
    if not isinstance(entry, dict):
        raise ValueError(f"links[{idx}] must be a dict, got {type(entry).__name__}")
    ch = entry.get("channel_index")
    if ch is None:
        raise ValueError(f"links[{idx}] requires 'channel_index'")
    if "target" in entry and entry["target"] is not None:
        if not isinstance(entry["target"], dict):
            raise ValueError(f"links[{idx}].target must be a dict")
        target = dict(entry["target"])
        for opt in ("formula", "flags", "smoothing"):
            if opt not in target and opt in entry and entry[opt] is not None:
                target[opt] = entry[opt]
    else:
        target = {k: v for k, v in entry.items() if k != "channel_index"}
    return ch, target


def _canonical_link_insert_index(events: list[tuple[int, memoryview, memoryview]]) -> int:
    """Index in `events` where new `ev 227` link records belong (verified across all 168 FLPs).

    FL Studio stores `ev 227` (+ optional `ev 230`) as one contiguous block immediately
    after any existing `ev 227`/`ev 226` remote-control records and immediately before the
    first `ev 64` (`FL_NewChan`).
    """
    last_227 = max((i for i, (k, _, _) in enumerate(events) if k == 227), default=None)
    if last_227 is not None:
        pos = last_227 + 1
        if pos < len(events) and events[pos][0] == 230:
            pos += 1
        return pos
    last_226 = max((i for i, (k, _, _) in enumerate(events) if k == 226), default=None)
    if last_226 is not None:
        pos = last_226 + 1
        if pos < len(events) and events[pos][0] == 230:
            pos += 1
        return pos
    first_64 = next((i for i, (k, _, _) in enumerate(events) if k == 64), None)
    if first_64 is not None:
        return first_64
    last_216 = max((i for i, (k, _, _) in enumerate(events) if k == 216), default=None)
    if last_216 is not None:
        return last_216 + 1
    return len(events)


def inject_automation_links(
    body: bytes,
    links: list[dict[str, Any]],
    *,
    target_version: tuple[int, ...] | None = None,
) -> bytes:
    """Insert `ev 227` (+ optional `ev 230`) automation link records at FL's canonical position.

    Accepts either a raw `FLdt` body (returns a raw `FLdt` body) or a full `.flp` container
    (returns a full `.flp` with updated `FLdt` length). Preserves every existing link and
    untouched event byte-for-byte, and round-trip verifies the rebuilt stream through
    `decode_automation_links`.

    Each entry in `links` may use either nested form
    `{"channel_index": int, "target": {"kind": ..., ...}}` or flat form
    `{"channel_index": int, "kind": ..., ...}`.
    """
    if not isinstance(links, list):
        raise ValueError("links must be a list of link specifications")
    header, raw_body = _split_flp_container(body)
    events = list(flp_parser._iter_raw_events(memoryview(raw_body)))
    if not links:
        return bytes(body)

    explicit_ver = _parse_version_tuple(target_version)
    detected_ver = _detect_version_from_events(events)
    eff_ver = explicit_ver if explicit_ver is not None else detected_ver
    inferred_base = None if eff_ver is not None else _infer_plug_base_from_events(events)
    if eff_ver is None and inferred_base == _PLUG_BASE_LEGACY:
        encode_ver: tuple[int, ...] | None = (24, 1, 0)
    else:
        encode_ver = eff_ver

    existing_links = decode_automation_links(raw_body, version=eff_ver)
    encoded_chunks: list[bytes] = []
    expected_new: list[tuple[int, int, str | None]] = []
    for idx, entry in enumerate(links):
        ch, target = _normalize_link_entry(entry, idx)
        chunk = encode_automation_link(ch, target, target_version=encode_ver)
        encoded_chunks.append(chunk)
        # Extract expected (channel_index, param_id, formula) directly from encoded chunk.
        chunk_decoded = decode_automation_links(chunk, version=encode_ver)
        expected_new.append((
            chunk_decoded[0]["channel_index"],
            chunk_decoded[0]["param_id"],
            chunk_decoded[0]["formula"],
        ))

    insert_at = _canonical_link_insert_index(events)
    out = bytearray()
    for i, (_, _, raw_ev) in enumerate(events):
        if i == insert_at:
            out.extend(b"".join(encoded_chunks))
        out.extend(raw_ev)
    if insert_at == len(events):
        out.extend(b"".join(encoded_chunks))

    new_body = bytes(out)
    # Mandatory round-trip verification via decode_automation_links.
    verified = decode_automation_links(new_body, version=eff_ver)
    if len(verified) != len(existing_links) + len(expected_new):
        raise ValueError(
            f"Round-trip automation link count mismatch: expected "
            f"{len(existing_links) + len(expected_new)}, decoded {len(verified)}"
        )
    existing_sig = [(r["source_id"], r["param_id"], r["formula"]) for r in existing_links]
    added_sig = [(ch << 16, pid, form) for ch, pid, form in expected_new]
    actual_sig = [(r["source_id"], r["param_id"], r["formula"]) for r in verified]
    if actual_sig != existing_sig + added_sig:
        raise ValueError("Round-trip automation link verification failed")

    if header is not None:
        return header + struct.pack("<I", len(new_body)) + new_body
    return new_body
