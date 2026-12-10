"""Encode and decode FL Studio Automation Clip envelopes (channel event 234).

Layout verified against all 1114 `ev 234` payloads in the FL Studio 2026 install
(`Data/**/*.flp`, including every Automation Clip channel of `NewStuff.flp`):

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

The channel block from `build_automation_channel_events` copies the event list of
NewStuff.flp's channel 23 ("Volume Duck"). Which parameter the clip drives is
stored outside the channel, so a built clip starts unlinked.
"""

from __future__ import annotations

import logging
import math
import struct
from typing import Any

from . import flp_builder, flp_parser, flp_writer

log = logging.getLogger(__name__)

HEADER_SIZE = 21
POINT_SIZE = 24
_MAX_POINTS = 65_536
_VALUE_SLACK = 1e-4  # FL's own clips hold float32 noise such as 1.0000403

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
            nums = tuple(int(v) for v in __import__("re").findall(r"\d+", ver_text)[:3])
            if nums:
                unicode = nums >= (11, 5)
        elif key == 64:
            channel, name = int.from_bytes(payload, "little"), None
        elif key in (65, 99, 233, 236):
            channel = None
        elif key in (192, 203) and channel is not None:
            name = flp_parser._string(payload, unicode)
        elif key == 234:
            found.append({"channel": channel, "name": name, "raw": bytes(payload)})
    return found
