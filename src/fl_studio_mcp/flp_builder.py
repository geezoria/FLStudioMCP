"""Offline FL Studio `.flp` Song & Template Compiler / Mutator (v2).

Builds a brand-new `.flp` project from scratch (or enriches an existing `.flp`
copy-on-write) with:
- Sampler / Audio Clip channels pointing to real local WAV samples
- Stock FL generator channels (e.g. 3x Osc, FLEX, Sytrus, FPC)
- Binary `FL_PatternNotes` (event 224, exact 24-byte FL 20–26 note layout)
- Multi-section Playlist arrangements (`sections` shorthand or explicit clips + markers)
- Named & routed Mixer tracks
- Patch Mine grafts: generator channels and mixer FX chains copied from `.fst`/`.flp`
  files (`patch_path` / `patch_graft` channel specs, `mixer_chains`)
- Automation Clip channels (`kind="automation_clip"`, event 234 envelopes and optional
  `target` / `formula` controller links via events 227/230)
- Offline Mixer routing topology (`mixer_routes`, events 235 and 225 send levels)

Refuses to overwrite any `source_path` in place, round-trip verifies every built
binary through `flp_parser._inspect()`, and publishes atomically on disk.
"""

from __future__ import annotations

import inspect
import math
import os
import re
import struct
import tempfile
import time
from pathlib import Path
from typing import Any

from ._bounded_io import read_bounded

from . import flp_parser, flp_writer, path_guard
from .flp_writer._events import _atomic_write, _paths_refer_to_same_file

_DEFAULT_FL_VERSION = "24.2.99.4720"
_DEFAULT_FL_BUILD = 4720
_DYNAMIC_FL_VERSION = "26.2.0.5858"
_DYNAMIC_FL_BUILD = 5858
_DEFAULT_CLIP_STRIDE = 80
_DEFAULT_PPQ = 96
_VALID_FL_PPQS: tuple[int, ...] = (24, 48, 72, 96, 120, 144, 168, 192, 384, 768, 960)
_DEFAULT_CHANNEL_COLOR_BGR = 0x006A645C  # neutral FL gray-blue


def fl_clock_scale(data: bytes) -> float:
    """Return FL Studio's ticks-per-quarter / `FLhd.ppq` multiplier (`ev_18 / 4.0`).

    Verified empirically on real `FL64.exe -R` (FL Studio 2026): FL stores `FLhd.ppq`
    as pulses per denominator beat (`ev 18`), so `1 quarter note = ppq * (ev_18 / 4.0)`
    ticks. Returns `1.0` when `ev 18` is absent or equals `4`.
    """
    if len(data) < 22 or data[:4] != b"FLhd" or data[14:18] != b"FLdt":
        return 1.0
    dt_len = struct.unpack_from("<I", data, 18)[0]
    body = memoryview(data)[22 : 22 + min(dt_len, len(data) - 22)]
    for key, payload, _ in flp_parser._iter_raw_events(body):
        if key in (64, 65, 99, 236):
            break
        if key == 18:
            val = int.from_bytes(payload, "little")
            return float(val) / 4.0 if val > 0 else 1.0
    return 1.0


def effective_quarter_ppq(data: bytes) -> float:
    """Return effective ticks per quarter note (`FLhd.ppq * fl_clock_scale(data)`)."""
    if len(data) < 22 or data[:4] != b"FLhd":
        return float(_DEFAULT_PPQ)
    ppq = struct.unpack_from("<H", data, 12)[0]
    if not ppq:
        return float(_DEFAULT_PPQ)
    return float(ppq) * fl_clock_scale(data)


def effective_time_signature(info: dict[str, Any]) -> tuple[int, int] | None:
    """Resolve the effective `(numerator, denominator)` from header `time_signature` or a bar-0 marker."""
    ts = info.get("time_signature")
    hdr_pair: tuple[int, int] | None = None
    if (
        isinstance(ts, dict)
        and isinstance(ts.get("numerator"), int)
        and isinstance(ts.get("denominator"), int)
        and ts["numerator"] > 0
        and ts["denominator"] > 0
    ):
        hdr_pair = (int(ts["numerator"]), int(ts["denominator"]))

    marker_pair: tuple[int, int] | None = None
    arrs = info.get("arrangements") or ()
    if isinstance(arrs, list) and arrs and isinstance(arrs[0], dict):
        for m in arrs[0].get("markers") or ():
            if (
                isinstance(m, dict)
                and int(m.get("position_ticks", -1)) == 0
                and isinstance(m.get("numerator"), int)
                and isinstance(m.get("denominator"), int)
                and m["numerator"] > 0
                and m["denominator"] > 0
            ):
                marker_pair = (int(m["numerator"]), int(m["denominator"]))
                break

    if marker_pair is not None and (hdr_pair is None or hdr_pair == (4, 4)):
        return marker_pair
    return hdr_pair


def derive_beats_per_bar(info: dict[str, Any], *, default: float = 4.0) -> float:
    """Derive quarter-note `beats_per_bar = num * (4.0 / den)` from an inspected FLP dict."""
    pair = effective_time_signature(info)
    if pair is None:
        return float(default)
    num, den = pair
    derived = float(num) * 4.0 / float(den)
    if math.isfinite(derived) and 0.25 <= derived <= 32.0:
        return derived
    return float(default)


def _scale_ev234_spec_for_clock(
    spec: dict[str, Any],
    *,
    beats_per_bar: float,
    clock_scale: float,
) -> tuple[dict[str, Any], float]:
    """Scale `automation_clip` beat coordinates from quarter notes into FL's `ev 18` beat unit."""
    eff_bpb = float(spec.get("beats_per_bar", beats_per_bar))
    if abs(clock_scale - 1.0) < 1e-9:
        return spec, eff_bpb
    scaled_bpb = eff_bpb * clock_scale
    scaled_spec = dict(spec)
    raw_points = spec.get("points")
    if isinstance(raw_points, list):
        new_points: list[Any] = []
        for pt in raw_points:
            if not isinstance(pt, dict):
                new_points.append(pt)
                continue
            p = dict(pt)
            if p.get("delta_beats") is not None:
                p["delta_beats"] = float(p["delta_beats"]) * clock_scale
            elif p.get("position_beats") is not None:
                p["position_beats"] = float(p["position_beats"]) * clock_scale
            new_points.append(p)
        scaled_spec["points"] = new_points
    return scaled_spec, scaled_bpb


def _rescale_ev234_envelopes_in_body(body: bytes, factor: float) -> bytes:
    """Rescale every `ev 234` automation envelope's `delta_beats` in `body` by `factor`."""
    if abs(factor - 1.0) < 1e-9:
        return body
    from . import flp_automation

    enc = flp_writer._encode_event
    out = bytearray()
    for key, payload, raw in flp_parser._iter_raw_events(memoryview(body)):
        if key == 234:
            try:
                dec = flp_automation.decode_automation_envelope(bytes(payload))
                pts = [
                    {
                        "delta_beats": float(p["delta_beats"]) * factor,
                        "value": p["value"],
                        "tension": p["tension"],
                        "mode_code": p["mode_code"],
                        "tension_sign": p["tension_sign"],
                        **({"reserved": p["reserved"]} if "reserved" in p else {}),
                    }
                    for p in dec["points"]
                ]
                re_encoded = flp_automation.encode_automation_envelope(
                    pts,
                    raw_header=dec["raw_header"],
                    raw_tail=dec["raw_tail"],
                )
                out.extend(enc(234, re_encoded))
                continue
            except ValueError:
                pass
        out.extend(bytes(raw))
    return bytes(out)


def default_target_version(*, dynamic: bool = False) -> tuple[int, int, int]:
    """Return the ``(major, minor, patch)`` FL version tuple stamped on fresh ``.flp`` builds."""
    ver = _DYNAMIC_FL_VERSION if dynamic else _DEFAULT_FL_VERSION
    parts = [int(v) for v in ver.split(".")[:3]]
    return (parts[0], parts[1], parts[2])

# Canonical FL Studio 24.2–26 binary defaults extracted from FL's factory `Empty.flp`
# so standalone `.flp` files open and render cleanly on FL Studio 2024–2026 without warnings.
_FL_PROJ_237_DEFAULT = bytes.fromhex("538c412c4d85e440000000d290a2643f")
_FL_CHAN_212_DEFAULT = bytes.fromhex(
    "0000000000000000ffffffff0000000050000000000000000000000000000000"
    "00000000c2000000160100000000000000000000"
)
_FL_CHAN_209_DEFAULT = bytes.fromhex("0000000000190000000000000400000090000000")
_FL_CHAN_219_DEFAULT = bytes.fromhex("001900001027000000000000000100000000000000000000")  # pan=6400, vol=10000
_FL_CHAN_229_DEFAULT = bytes.fromhex("0000000000320000000000000000000000000000")
_FL_CHAN_221_DEFAULT = bytes.fromhex("000000003403000000")
_FL_CHAN_215_DEFAULT = bytes.fromhex(
    "ffffffff0000000000000001ffffffff3c0000000000803f0000803f0000803f"
    "0000803f0000803f0000000001000000ffffffff000400003000000000000000"
    "a705000000000000000100000000000000000000000000000000000001000000"
    "0000000000000000000000000000000002000000feffffffffffffff00000000"
    "0000000000000000000000000000f03f0000000000000000ffffffff00010000"
    "000000000000e03f"
)
_FL_CHAN_228_A = bytes.fromhex("64000000000000000000000000000000")
_FL_CHAN_228_B = bytes.fromhex("3c000000000000000000000000000000")
_FL_CHAN_218_A = bytes.fromhex(
    "000000000000000064000000204e0000204e00003075000032000000204e0000"
    "0000000064000000204e000000000000b680000000000000000000000000000000000000"
)
_FL_CHAN_218_B = bytes.fromhex(
    "140000000000000064000000204e0000204e00003075000032000000204e0000"
    "0000000064000000204e000000000000b68000000000000000000000000000009bffffff"
)
_FL_TRACK_TAIL_66 = bytes.fromhex(
    "4851560000000000010000803ff0ffffff0000000000000000000500000000000000"
    "010000000000000000000000000000ffffffffffffffff010000000000000000"
)
_FL_ARR_242_DEFAULT = bytes.fromhex("000000000000000000000000000000a0999919400000000010000000")
_FL_TAIL_243_DEFAULT = bytes.fromhex("feffffff00000000")

_CHANNEL_KIND_TO_TYPE = {
    "sampler": 0,
    "generator": 2,
    "audio_clip": 4,
}

_NAMED_COLORS_RGB: dict[str, int] = {
    "red": 0xE04040,
    "orange": 0xF08C28,
    "yellow": 0xE6C838,
    "green": 0x48B858,
    "teal": 0x28A898,
    "cyan": 0x30B8E0,
    "blue": 0x4480E8,
    "purple": 0x9858E0,
    "pink": 0xE058A8,
    "gray": 0x707880,
    "grey": 0x707880,
}


def _color_to_fl_bgr(value: str | int | None) -> int:
    if value is None:
        return _DEFAULT_CHANNEL_COLOR_BGR
    if isinstance(value, int):
        rgb = max(0, min(0xFFFFFF, value))
    else:
        text = str(value).strip().lower()
        if text in _NAMED_COLORS_RGB:
            rgb = _NAMED_COLORS_RGB[text]
        elif text.startswith("#") and len(text) == 7 and all(c in "0123456789abcdef" for c in text[1:]):
            rgb = int(text[1:], 16)
        else:
            raise ValueError(f"Unsupported color {value!r}; use '#RRGGBB' or a named color")
    r = (rgb >> 16) & 0xFF
    g = (rgb >> 8) & 0xFF
    b = rgb & 0xFF
    return (b << 16) | (g << 8) | r


def encode_pattern_note(
    *,
    position_ticks: int,
    length_ticks: int,
    channel: int,
    midi: int,
    velocity: float = 0.78,
    pan: float = 0.0,
    color: int = 0,
    slide: bool = False,
    porta: bool = False,
    muted: bool = False,
    fine_pitch: int = 120,
    release: int = 64,
    mod_x: int = 128,
    mod_y: int = 128,
    group: int = 0,
) -> bytes:
    """Encode one note into FL Studio's exact 24-byte `FL_PatternNotes` (event 224) record."""
    if position_ticks < 0 or position_ticks > 0xFFFFFFFF:
        raise ValueError("position_ticks must be between 0 and 0xFFFFFFFF")
    if length_ticks < 0 or length_ticks > 0xFFFFFFFF:
        raise ValueError("length_ticks must be between 0 and 0xFFFFFFFF")
    if not 0 <= channel <= 65535:
        raise ValueError("channel must be between 0 and 65535")
    if not 0 <= midi <= 127:
        raise ValueError("midi note must be between 0 and 127")
    if isinstance(group, bool) or not isinstance(group, int) or not 0 <= group <= 0xFFFF:
        raise ValueError(f"note group must be an integer 0..65535, got {group!r}")
    if isinstance(velocity, bool) or not isinstance(velocity, (int, float)) or not math.isfinite(float(velocity)):
        raise ValueError(f"velocity must be a finite number, got {velocity!r}")
    if isinstance(pan, bool) or not isinstance(pan, (int, float)) or not math.isfinite(float(pan)):
        raise ValueError(f"pan must be a finite number, got {pan!r}")
    flags = 0x4000
    if slide:
        flags |= 0x0008
    if porta:
        flags |= 0x0010
    if muted:
        flags |= 0x8000
    vel_byte = max(0, min(128, int(round(float(velocity) * 128.0))))
    pan_byte = max(0, min(128, int(round(float(pan) * 64.0 + 64.0))))
    col_byte = max(0, min(15, int(color)))
    return struct.pack(
        "<IHHIHHBBBBBBBB",
        int(position_ticks),
        flags,
        int(channel),
        int(length_ticks),
        int(midi),
        int(group),
        max(0, min(240, int(fine_pitch))),
        0,
        max(0, min(128, int(release))),
        col_byte,
        pan_byte,
        vel_byte,
        max(0, min(255, int(mod_x))),
        max(0, min(255, int(mod_y))),
    )


def _encode_grafted_channel(
    index: int,
    spec: dict[str, Any],
    *,
    unicode: bool,
    target_version: tuple[int, ...] | None = None,
    allow_version_bump: bool = False,
    version_bumped: list[bool] | None = None,
    warnings_out: list[str] | None = None,
) -> bytes:
    """A channel carrying a Patch Mine plugin state (`patch_path`, `patch_id`, or `patch_graft`)."""
    from . import patch_mine  # lazy: patch_mine imports this module back

    graft = spec.get("patch_graft")
    patch_id = spec.get("patch_id")
    patch_path = spec.get("patch_path")
    allow_newer = bool(spec.get("allow_newer", False))
    explicit_tv = spec.get("target_version")
    eff_target = (
        explicit_tv
        if explicit_tv is not None
        else (target_version if target_version is not None else patch_mine.DEFAULT_TARGET_VERSION)
    )
    dynamic_cap = (26, 99, 99)

    if graft is not None and (patch_path is not None or patch_id is not None):
        raise ValueError("Channel spec accepts only one of 'patch_graft', 'patch_path', or 'patch_id'")
    if patch_path is not None and patch_id is not None:
        raise ValueError("Channel spec accepts only one of 'patch_path' or 'patch_id'")

    if graft is None and patch_id is not None:
        if isinstance(patch_id, bool) or not isinstance(patch_id, int) or patch_id < 1:
            raise ValueError(f"patch_id must be a positive integer, got {patch_id!r}")
        try:
            graft = patch_mine.get_patch_graft(
                patch_id,
                target_version=eff_target,
                allow_newer=allow_newer,
            )
        except ValueError as exc:
            if (
                allow_version_bump
                and explicit_tv is None
                and not allow_newer
                and "newer than the target fl" in str(exc).lower()
            ):
                graft = patch_mine.get_patch_graft(
                    patch_id,
                    target_version=dynamic_cap,
                    allow_newer=False,
                )
                if version_bumped is not None:
                    version_bumped.append(True)
            else:
                raise
        if graft.get("kind") == "mixer":
            raise ValueError(
                f"patch_id {patch_id} is a mixer chain, not a generator channel; pass it in mixer_chains"
            )
    elif graft is None:
        if not isinstance(patch_path, (str, os.PathLike)) or not str(patch_path).strip():
            raise ValueError("patch_path must be a path to a generator .fst or an .flp")
        from . import path_guard

        path_guard.guard_path(str(patch_path), mode="read", purpose="patch source", allow_missing=True)
        raw_pci = spec.get("patch_channel_index")
        raw_ci = spec.get("channel_index")
        if raw_pci is not None and raw_ci is not None and raw_pci != raw_ci:
            raise ValueError(
                f"Conflicting patch_channel_index ({raw_pci!r}) and channel_index ({raw_ci!r})"
            )
        channel_index = raw_pci if raw_pci is not None else (0 if raw_ci is None else raw_ci)
        if isinstance(channel_index, bool) or not isinstance(channel_index, int) or channel_index < 0:
            raise ValueError(f"patch_channel_index must be an integer >= 0, got {channel_index!r}")
        try:
            graft = patch_mine.extract_channel_graft(
                patch_path,
                channel_index=channel_index,
                target_version=eff_target,
                allow_newer=allow_newer,
            )
        except ValueError as exc:
            if (
                allow_version_bump
                and explicit_tv is None
                and not allow_newer
                and "newer than the target fl" in str(exc).lower()
            ):
                graft = patch_mine.extract_channel_graft(
                    patch_path,
                    channel_index=channel_index,
                    target_version=dynamic_cap,
                    allow_newer=False,
                )
                if version_bumped is not None:
                    version_bumped.append(True)
            else:
                raise
    elif not isinstance(graft, dict):
        raise ValueError("patch_graft must be an extract_channel_graft result object")
    else:
        src_ver_str = graft.get("source_version")
        if allow_version_bump and version_bumped is not None and src_ver_str:
            src_v = patch_mine._version_tuple(src_ver_str)
            if src_v > default_target_version(dynamic=False) and src_v <= dynamic_cap:
                version_bumped.append(True)
    if warnings_out is not None:
        for w in graft.get("warnings") or ():
            if isinstance(w, str) and w and w not in warnings_out:
                warnings_out.append(w)
    patch_mine._guard_graft_sample_path(graft.get("sample_path"), purpose="graft sample")
    raw = patch_mine.build_grafted_channel_events(
        index,
        graft,
        name=spec.get("name"),
        mixer_track=spec.get("mixer_track"),
        color=spec.get("color"),
        unicode=unicode,
    )
    has_vol_pan = any(spec.get(k) is not None for k in ("volume", "volume_db", "pan"))
    has_cut = bool(spec.get("cut_self")) or spec.get("cut_group") is not None or spec.get("cut_by") is not None
    has_root = spec.get("root_note") is not None
    if not (has_vol_pan or has_cut or has_root):
        return raw

    enc = flp_writer._encode_event
    ev219_new = _encode_channel_219(spec) if has_vol_pan else None
    ev132_new = _encode_channel_cut(index, spec) if has_cut else None
    ev135_new = _parse_root_note(spec.get("root_note")) if has_root else None

    out = bytearray()
    seen_219 = seen_132 = seen_135 = False
    for k, pl, raw_ev in flp_parser._iter_raw_events(memoryview(raw)):
        if k == 219 and ev219_new is not None:
            # Preserve tail bytes beyond pan/vol (first 8 bytes) from the grafted preset.
            tail = bytes(pl)[8:] if len(pl) >= 8 else _FL_CHAN_219_DEFAULT[8:]
            out.extend(enc(219, ev219_new[:8] + tail))
            seen_219 = True
        elif k == 132 and ev132_new is not None:
            out.extend(enc(132, ev132_new))
            seen_132 = True
        elif k == 135 and ev135_new is not None:
            out.extend(enc(135, ev135_new))
            seen_135 = True
        else:
            out.extend(raw_ev)
    if ev219_new is not None and not seen_219:
        out.extend(enc(219, ev219_new))
    if ev132_new is not None and not seen_132:
        out.extend(enc(132, ev132_new))
    if ev135_new is not None and not seen_135:
        out.extend(enc(135, ev135_new))
    return bytes(out)


def automation_target_supported() -> bool:
    """True when `automation_clip` channels can carry a `target` (parameter link via `ev 227`/`ev 230`)."""
    return True


def hpf_target_warning(target: dict[str, Any] | None) -> str | None:
    """Return an honest warning explaining FL Studio's native mapping for `channel_hpf` / `mixer_hpf`."""
    if not isinstance(target, dict):
        return None
    kind = str(target.get("kind") or "").strip().lower()
    if kind == "filter_hpf":
        if target.get("channel") is not None:
            kind = "channel_hpf"
        elif target.get("track") is not None:
            kind = "mixer_hpf"
    if kind == "mixer_hpf":
        return (
            "mixer_hpf links to FL Studio Track EQ Band 0 shelf frequency (REC_Mixer_EQ_Freq 0x1FD8), "
            "which is inaudible unless Track EQ Band 0 gain is cut (< 0 dB); for a true high-pass sweep "
            "in FL Studio, automate a dedicated HPF insert (e.g. Fruity Parametric EQ 2 or Fruity Love Philter)."
        )
    if kind == "channel_hpf":
        return (
            "channel_hpf links to FL Studio Channel Filter Cutoff Offset (REC_Chan_OfsFCut 0x0013), "
            "which defaults to a low-pass filter (LPF) in FL Studio unless you switch the channel's "
            "Miscellaneous Functions filter type to HPF."
        )
    return None


def _collect_automation_links(
    ch_specs: list[dict[str, Any]],
    *,
    start_index: int = 0,
) -> list[dict[str, Any]]:
    """Collect `ev 227` (+ optional `ev 230`) link specs for `automation_clip` channels with a `target`."""
    links: list[dict[str, Any]] = []
    for offset, spec in enumerate(ch_specs):
        if not isinstance(spec, dict):
            continue
        if (
            spec.get("patch_path") is not None
            or spec.get("patch_graft") is not None
            or spec.get("patch_id") is not None
        ):
            continue
        kind = str(spec.get("kind", "sampler")).strip().lower()
        if kind not in ("automation_clip", "automation"):
            continue
        target = spec.get("target")
        formula = spec.get("formula")
        if target is None:
            if formula is not None:
                raise ValueError("automation_clip 'formula' requires a 'target'")
            continue
        if not automation_target_supported():
            raise ValueError(
                "automation_clip 'target' (linking a clip to a parameter) is not available in this build"
            )
        if not isinstance(target, dict) or not target:
            raise ValueError("automation_clip 'target' must be a non-empty dict")
        link_target = dict(target)
        if formula is not None:
            if not isinstance(formula, str):
                raise ValueError("automation_clip 'formula' must be a string")
            link_target["formula"] = formula
        links.append({"channel_index": start_index + offset, "target": link_target})
    return links


def _encode_channel_events(
    index: int,
    spec: dict[str, Any],
    *,
    unicode: bool = True,
    beats_per_bar: float = 4.0,
    clock_scale: float = 1.0,
    target_version: tuple[int, ...] | None = None,
    auto_graft_factory: bool = False,
    allow_version_bump: bool = False,
    version_bumped: list[bool] | None = None,
    warnings_out: list[str] | None = None,
) -> bytes:
    if (
        spec.get("patch_path") is not None
        or spec.get("patch_graft") is not None
        or spec.get("patch_id") is not None
    ):
        return _encode_grafted_channel(
            index,
            spec,
            unicode=unicode,
            target_version=target_version,
            allow_version_bump=allow_version_bump,
            version_bumped=version_bumped,
            warnings_out=warnings_out,
        )
    kind = str(spec.get("kind", "sampler")).strip().lower()
    if kind in ("automation_clip", "automation"):
        from . import flp_automation  # lazy: flp_automation imports this module back

        scaled_spec, eff_bpb = _scale_ev234_spec_for_clock(
            spec,
            beats_per_bar=beats_per_bar,
            clock_scale=clock_scale,
        )
        points = flp_automation.resolve_automation_points(
            scaled_spec,
            beats_per_bar=eff_bpb,
        )
        target = spec.get("target")
        if target is not None:
            if not automation_target_supported():
                raise ValueError(
                    "automation_clip 'target' (linking a clip to a parameter) is not available in this build"
                )
            if not isinstance(target, dict) or not target:
                raise ValueError("automation_clip 'target' must be a non-empty dict")
        if spec.get("formula") is not None:
            if target is None:
                raise ValueError("automation_clip 'formula' requires a 'target'")
            if not isinstance(spec["formula"], str):
                raise ValueError("automation_clip 'formula' must be a string")
        hpf_warn = hpf_target_warning(target)
        if hpf_warn and warnings_out is not None and hpf_warn not in warnings_out:
            warnings_out.append(hpf_warn)
        return flp_automation.build_automation_channel_events(
            index,
            str(spec.get("name") or ""),
            points,
            color=spec.get("color"),
            beats_per_bar=eff_bpb,
            unicode=unicode,
        )
    if kind not in _CHANNEL_KIND_TO_TYPE:
        raise ValueError(
            f"Unsupported channel kind {kind!r}; choose from {', '.join(_CHANNEL_KIND_TO_TYPE)}, automation_clip"
        )
    ch_type = _CHANNEL_KIND_TO_TYPE[kind]
    name = str(spec.get("name") or f"Channel {index + 1}").strip()
    plugin = str(spec.get("plugin") or "").strip()
    if kind == "generator" and plugin:
        graft: dict[str, Any] | None = None
        if auto_graft_factory:
            from . import factory_patches

            raw_role = spec.get("role")
            role_text = (
                str(raw_role).strip()
                if raw_role is not None and not isinstance(raw_role, bool)
                else ""
            )
            raw_character = spec.get("character")
            char_text = (
                str(raw_character).strip()
                if raw_character is not None and not isinstance(raw_character, bool)
                else ""
            )
            eff_role = role_text or None
            eff_character = char_text or eff_role
            graft = factory_patches.load_factory_generator_graft(
                plugin,
                role=eff_role,
                character=eff_character,
                target_version=target_version,
            )
            if graft is None and allow_version_bump:
                graft = factory_patches.load_factory_generator_graft(
                    plugin,
                    role=eff_role,
                    character=eff_character,
                    target_version=(26, 99, 99),
                )
                if graft is not None and version_bumped is not None:
                    version_bumped.append(True)
        if graft is not None:
            grafted_spec = dict(spec)
            grafted_spec["patch_graft"] = graft
            grafted_spec["name"] = name
            return _encode_grafted_channel(
                index,
                grafted_spec,
                unicode=unicode,
                target_version=target_version,
                warnings_out=warnings_out,
            )
        if warnings_out is not None:
            warnings_out.append(
                f"Channel '{name}' (generator '{plugin}') has no .fst plugin state (ev 213) and will load "
                "silent in FL Studio 2026; pass patch_path/patch_graft or index FL's factory presets with Patch Mine."
            )
    sample_path = spec.get("sample_path")
    if sample_path is not None:
        sample_path = str(sample_path).strip()
    mixer_track = spec.get("mixer_track")
    if mixer_track is not None:
        mixer_track = int(mixer_track)
        if not 0 <= mixer_track <= 500:
            raise ValueError(f"mixer_track must be 0..500, got {mixer_track}")
    color_bgr = _color_to_fl_bgr(spec.get("color"))
    ev219_bytes = _encode_channel_219(spec)
    cut_cut_by = _encode_channel_cut(index, spec)
    root_midi = _parse_root_note(spec.get("root_note")) if spec.get("root_note") is not None else None

    enc = flp_writer._encode_event
    s_enc = flp_writer._encode_string
    is_audio_clip = ch_type == 4
    fx_track = mixer_track if mixer_track is not None else 0
    chunks = [
        enc(64, index),                               # FL_NewChan (uint16)
        enc(21, ch_type),                             # FL_ChanType (0=Sampler, 2=Generator, 4=AudioClip)
        enc(201, s_enc(plugin, unicode)),             # FL_PluginName
        enc(212, _FL_CHAN_212_DEFAULT),               # FL_PluginWindow / channel flags
        enc(203, s_enc(name, unicode)),               # FL_ChanName
        enc(155, 0),
        enc(128, color_bgr),                          # FL_Color (uint32 BGR)
        enc(41, 1 if is_audio_clip else 0),
        enc(0, 1),                                    # FL_ChanEnabled = 1
        enc(209, _FL_CHAN_209_DEFAULT),               # FL_BasicChanParams
        enc(138, 0x00800080),
        enc(139, 0x00010000),
        enc(89, 0),
        enc(97, 0x0080),
        enc(48, 0),
        enc(69, 0x0080),
        enc(86, 0 if is_audio_clip else 0x0100),
        enc(71, 0x0400),
        enc(83, 0),
        enc(74, 0),
        enc(75, 0),
        enc(76, 0),
        enc(85, 0x0800),
        enc(131, 0x00800000),
        enc(70, 0),
        enc(104, fx_track),                           # FL_FXTrack (int16)
        enc(50, 1),
        enc(219, ev219_bytes),                        # FL_ChanTracking (pan, vol)
        enc(229, _FL_CHAN_229_DEFAULT),
        enc(221, _FL_CHAN_221_DEFAULT),
        enc(215, _FL_CHAN_215_DEFAULT),               # FL_ChanParams (168 B)
        enc(132, cut_cut_by),                         # FL_CutCutBy ((cut_group << 16) | cut_by)
        enc(144, 0),
        enc(145, 0),
        enc(32, 0),
        enc(228, _FL_CHAN_228_A),
        enc(228, _FL_CHAN_228_B),
        enc(218, _FL_CHAN_218_A),                     # FL_EnvLfo: pan, volume, mod X, mod Y, pitch
        enc(218, _encode_volume_envelope(spec.get("envelope"), name)),
        enc(218, _FL_CHAN_218_A),
        enc(218, _FL_CHAN_218_A),
        enc(218, _FL_CHAN_218_A),
        enc(143, 2 if is_audio_clip else 3),
        enc(20, 0),
    ]
    if sample_path:
        chunks.append(enc(196, s_enc(sample_path, unicode)))  # FL_SamplePath
    if root_midi is not None:
        chunks.append(enc(135, root_midi))                    # FL_BaseNote (MIDI 0..127)
    return b"".join(chunks)


# FL's envelope times, measured on rendered samples (26.2.3): ms = 65.9 * (exp(1.0477e-4 * x) - 1).
_ENV_TIME_SCALE_MS = 65.9
_ENV_TIME_RATE = 1.0477e-4
_ENV_TIME_MIN, _ENV_TIME_MAX = 100, 65536
_ENVELOPE_KEYS = ("attack_ms", "hold_ms", "decay_ms", "sustain", "release_ms")


def _envelope_time(ms: float) -> int:
    raw = round(math.log1p(ms / _ENV_TIME_SCALE_MS) / _ENV_TIME_RATE)
    return max(_ENV_TIME_MIN, min(_ENV_TIME_MAX, raw))


def _encode_volume_envelope(value: Any, channel: str) -> bytes:
    """Build the sampler's volume envelope (`ev 218`) from real units; None leaves it off.

    Without an envelope FL plays the whole sample whatever the note length is. With one, the
    note's length gates the sound: `{"attack_ms", "hold_ms", "decay_ms", "sustain", "release_ms"}`
    default to 0, 0, 0, 1.0 and 5.
    """
    if value is None:
        return _FL_CHAN_218_B
    if not isinstance(value, dict) or not set(value) <= set(_ENVELOPE_KEYS):
        raise ValueError(f"Channel {channel!r} envelope must be an object with {', '.join(_ENVELOPE_KEYS)}")
    defaults = {"attack_ms": 0.0, "hold_ms": 0.0, "decay_ms": 0.0, "sustain": 1.0, "release_ms": 5.0}
    env: dict[str, float] = {}
    for key, default in defaults.items():
        raw = value.get(key, default)
        top = 1.0 if key == "sustain" else 60000.0
        if isinstance(raw, bool) or not isinstance(raw, (int, float)) or not 0.0 <= raw <= top:
            raise ValueError(f"Channel {channel!r} envelope {key} must be 0..{top:g}, got {raw!r}")
        env[key] = float(raw)
    words = list(struct.unpack("<17i", _FL_CHAN_218_B))
    words[1:8] = [
        1,
        _ENV_TIME_MIN,                                # delay
        _envelope_time(env["attack_ms"]),
        _envelope_time(env["hold_ms"]),
        _envelope_time(env["decay_ms"]),
        round(env["sustain"] * 128),
        _envelope_time(env["release_ms"]),
    ]
    return struct.pack("<17i", *words)


_ROOT_NOTE_RE = re.compile(r"^\s*([A-Ga-g])\s*([#♯b♭]?)\s*(-?\d+)\s*$")
_ROOT_PCS = {"C": 0, "D": 2, "E": 4, "F": 5, "G": 7, "A": 9, "B": 11}
# Channel volume law, measured in FL 26.2.3: gain = (e^(k*v) - 1) / (e^k - 1), so 0.5 = -11 dB, 1.28 = +5.2 dB.
_CHANNEL_CURVE = 1.8733
_FADER_CURVE = 2.9974
_FADER_UNITY = 0.8
_FADER_UNITY_DENOM = math.exp(_FADER_CURVE * _FADER_UNITY) - 1.0


def _parse_root_note(value: Any) -> int:
    """Parse a channel root_note (MIDI int 0..127 or scientific pitch name like 'F1', 'C5')."""
    if isinstance(value, bool):
        raise ValueError(f"root_note must be a MIDI int 0..127 or note name, got {value!r}")
    if isinstance(value, int):
        if not 0 <= value <= 127:
            raise ValueError(f"root_note MIDI must be 0..127, got {value}")
        return int(value)
    if isinstance(value, str):
        m = _ROOT_NOTE_RE.match(value)
        if m:
            letter, acc, oct_s = m.groups()
            pc = _ROOT_PCS[letter.upper()]
            if acc in ("#", "♯"):
                pc += 1
            elif acc in ("b", "♭"):
                pc -= 1
            midi = (int(oct_s) + 1) * 12 + pc
            if 0 <= midi <= 127:
                return midi
            raise ValueError(f"root_note {value!r} resolves outside MIDI 0..127 ({midi})")
    raise ValueError(f"Invalid root_note {value!r}; use MIDI 0..127 or a note name like 'F1' or 'C5'")


def _encode_channel_219(spec: dict[str, Any]) -> bytes:
    """Build FL's 24-byte `ev 219` channel pan/volume payload from optional volume/volume_db/pan."""
    vol = spec.get("volume")
    vol_db = spec.get("volume_db")
    pan = spec.get("pan")
    if vol is None and vol_db is None and pan is None:
        return _FL_CHAN_219_DEFAULT
    if vol is not None and vol_db is not None:
        raise ValueError("Channel spec cannot set both 'volume' and 'volume_db'")

    pan_raw = 6400
    if pan is not None:
        if isinstance(pan, bool) or not isinstance(pan, (int, float)) or not math.isfinite(float(pan)):
            raise ValueError(f"Channel 'pan' must be a finite number -1..1, got {pan!r}")
        p_val = float(pan)
        if not -1.0 <= p_val <= 1.0:
            raise ValueError(f"Channel 'pan' must be within -1..1, got {p_val}")
        pan_raw = max(0, min(12800, int(round((p_val + 1.0) * 6400.0))))

    vol_raw = 10000
    if vol is not None:
        if isinstance(vol, bool) or not isinstance(vol, (int, float)) or not math.isfinite(float(vol)):
            raise ValueError(f"Channel 'volume' must be a finite number 0..1.28, got {vol!r}")
        v_val = float(vol)
        if not 0.0 <= v_val <= 1.28:
            raise ValueError(f"Channel 'volume' must be within 0..1.28, got {v_val}")
        vol_raw = max(0, min(12800, int(round(v_val * 10000.0))))
    elif vol_db is not None:
        if isinstance(vol_db, bool) or not isinstance(vol_db, (int, float)) or not math.isfinite(float(vol_db)):
            raise ValueError(f"Channel 'volume_db' must be a finite number, got {vol_db!r}")
        db_val = float(vol_db)
        vol_raw = round(_db_to_channel_volume(db_val) * 10000.0)

    return struct.pack("<II", pan_raw, vol_raw) + _FL_CHAN_219_DEFAULT[8:]


def _encode_channel_cut(index: int, spec: dict[str, Any]) -> int:
    """Build FL's `ev 132` (`FL_CutCutBy`) DWORD `((cut_group << 16) | cut_by)`."""
    cut_self = spec.get("cut_self", False)
    if not isinstance(cut_self, bool):
        raise ValueError(f"Channel 'cut_self' must be a bool, got {cut_self!r}")
    cut_group = spec.get("cut_group")
    cut_by = spec.get("cut_by")
    cg = (index + 1) if cut_self else 0
    cb = (index + 1) if cut_self else 0
    if cut_group is not None:
        if isinstance(cut_group, bool) or not isinstance(cut_group, int) or not 0 <= cut_group <= 0xFFFF:
            raise ValueError(f"Channel 'cut_group' must be an int 0..65535, got {cut_group!r}")
        cg = cut_group
    if cut_by is not None:
        if isinstance(cut_by, bool) or not isinstance(cut_by, int) or not 0 <= cut_by <= 0xFFFF:
            raise ValueError(f"Channel 'cut_by' must be an int 0..65535, got {cut_by!r}")
        cb = cut_by
    cg = max(0, min(0xFFFF, cg))
    cb = max(0, min(0xFFFF, cb))
    return (cg << 16) | cb


def _db_to_channel_volume(db: float) -> float:
    """Channel rack volume (1.0 = FL's default 100%, 1.28 = the top) that is `db` away from 1.0."""
    if db <= -120.0:
        return 0.0
    if db >= 6.0:
        return 1.28
    volume = math.log1p((10.0 ** (db / 20.0)) * math.expm1(_CHANNEL_CURVE)) / _CHANNEL_CURVE
    return max(0.0, min(1.28, volume))


def _db_to_fader_pos(db: float) -> float:
    if db <= -120.0:
        return 0.0
    if db >= 6.0:
        return 1.0
    pos = math.log(1.0 + (10.0 ** (db / 20.0)) * _FADER_UNITY_DENOM) / _FADER_CURVE
    return max(0.0, min(1.0, pos))


_MIXER_TRACK_SPEC_KEYS = frozenset({"name", "volume", "volume_db", "pan", "stereo_sep", "mute"})
_EV236_ENABLE_BIT = 0x08  # FL64.exe verified: bit 0x08 = track enabled/unmuted (0 = muted); 0x04 = EnableEffects


def _parse_mixer_tracks_spec(
    mixer_tracks: dict[Any, Any] | None,
) -> tuple[dict[int, str], dict[int, dict[str, Any]]]:
    """Parse `mixer_tracks` accepting string labels or rich `{name, volume, volume_db, pan, stereo_sep, mute}` dicts."""
    names: dict[int, str] = {}
    params: dict[int, dict[str, Any]] = {}
    if not mixer_tracks:
        return names, params
    for k_str, val in mixer_tracks.items():
        if isinstance(k_str, bool):
            raise ValueError(f"Mixer track index must be an integer, got {k_str!r}")
        idx = int(k_str)
        if idx < 0 or idx > 500:
            raise ValueError(f"Mixer track index out of range: {idx}")
        if isinstance(val, str):
            names[idx] = val
            continue
        if not isinstance(val, dict):
            raise ValueError(f"mixer_tracks[{k_str!r}] must be a string name or a dict")
        unknown = sorted(set(val) - _MIXER_TRACK_SPEC_KEYS)
        if unknown:
            raise ValueError(
                f"mixer_tracks[{k_str!r}] has unexpected field(s) {unknown}; "
                f"allowed: {sorted(_MIXER_TRACK_SPEC_KEYS)}"
            )
        if val.get("name") is not None:
            if not isinstance(val["name"], str):
                raise ValueError(f"mixer_tracks[{k_str!r}].name must be a string")
            names[idx] = val["name"]
        vol = val.get("volume")
        vol_db = val.get("volume_db")
        if vol is not None and vol_db is not None:
            raise ValueError(f"mixer_tracks[{k_str!r}] cannot set both 'volume' and 'volume_db'")
        tp: dict[str, Any] = {}
        if vol is not None:
            if isinstance(vol, bool) or not isinstance(vol, (int, float)) or not math.isfinite(float(vol)):
                raise ValueError(f"mixer_tracks[{k_str!r}].volume must be a finite number 0..1")
            if not 0.0 <= float(vol) <= 1.0:
                raise ValueError(f"mixer_tracks[{k_str!r}].volume must be within 0..1")
            tp["volume"] = float(vol)
        elif vol_db is not None:
            if isinstance(vol_db, bool) or not isinstance(vol_db, (int, float)) or not math.isfinite(float(vol_db)):
                raise ValueError(f"mixer_tracks[{k_str!r}].volume_db must be a finite number")
            tp["volume"] = _db_to_fader_pos(float(vol_db))
        for field_name in ("pan", "stereo_sep"):
            fval = val.get(field_name)
            if fval is not None:
                if isinstance(fval, bool) or not isinstance(fval, (int, float)) or not math.isfinite(float(fval)):
                    raise ValueError(f"mixer_tracks[{k_str!r}].{field_name} must be a finite number -1..1")
                if not -1.0 <= float(fval) <= 1.0:
                    raise ValueError(f"mixer_tracks[{k_str!r}].{field_name} must be within -1..1")
                tp[field_name] = float(fval)
        mute_val = val.get("mute")
        if mute_val is not None:
            if not isinstance(mute_val, bool):
                raise ValueError(f"mixer_tracks[{k_str!r}].mute must be true or false")
            tp["mute"] = mute_val
        if tp:
            params[idx] = tp
    return names, params


def _encode_mixer_track_ev225(
    mixer_params: dict[int, dict[str, float]],
    *,
    target_version: tuple[int, ...] | None = None,
) -> bytes:
    """Encode mixer track volume/pan/stereo_sep records into FL `ev 225` 12-byte entries."""
    if not mixer_params:
        return b""
    base = _ev225_base_for_version(target_version)
    out = bytearray()
    for track in sorted(mixer_params):
        tp = mixer_params[track]
        item = base + (track << 6)
        if "volume" in tp:
            raw_v = max(0, min(16000, int(round(tp["volume"] * 16000.0))))
            out.extend(struct.pack("<III", 0, (item << 16) | 0x1FC0, raw_v))
        if "pan" in tp:
            raw_p = max(-6400, min(6400, int(round(tp["pan"] * 6400.0))))
            out.extend(struct.pack("<III", 0, (item << 16) | 0x1FC1, raw_p & 0xFFFFFFFF))
        if "stereo_sep" in tp:
            raw_s = max(-6400, min(6400, int(round(tp["stereo_sep"] * 6400.0))))
            out.extend(struct.pack("<III", 0, (item << 16) | 0x1FC2, raw_s & 0xFFFFFFFF))
    return bytes(out)


def _merge_ev225_records_raw(existing: bytes, extra: bytes) -> bytes:
    """Append/override 12-byte `ev 225` records by `param_id`, preserving existing order."""
    if not extra:
        return existing
    if not existing:
        return extra
    override_pids = {
        struct.unpack_from("<I", extra, pos + 4)[0]
        for pos in range(0, len(extra), 12)
    }
    kept = bytearray()
    for pos in range(0, len(existing), 12):
        pid = struct.unpack_from("<I", existing, pos + 4)[0]
        if pid not in override_pids:
            kept.extend(existing[pos:pos + 12])
    kept.extend(extra)
    return bytes(kept)


_NOTE_BYTE_FIELDS = {"fine_pitch": (120, 0, 240), "release": (64, 0, 128), "mod_x": (128, 0, 255),
                     "mod_y": (128, 0, 255)}


def _note_int(note: dict[str, Any], key: str, default: int, lo: int, hi: int, where: str) -> int:
    raw = note.get(key)
    value = default if raw is None else raw
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) \
            or int(value) != value or not lo <= int(value) <= hi:
        raise ValueError(f"{where} note `{key}` must be an integer {lo}..{hi}, got {value!r}")
    return int(value)


def _note_float(note: dict[str, Any], key: str, default: float, where: str) -> float:
    raw = note.get(key)
    value = default if raw is None else raw
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(float(value)):
        raise ValueError(f"{where} note `{key}` must be a finite number, got {value!r}")
    return float(value)


def encode_note_records(
    notes_in: list[dict[str, Any]],
    *,
    ppq: int,
    beats_per_bar: float,
    where: str = "Pattern",
    max_channel_count: int | None = None,
) -> bytes:
    """Encode note dicts into a sorted `ev 224` payload (24 bytes per note).

    Each note takes `midi` (0..127), `position_ticks` or a 0-based `start_bar`, `length_ticks`
    or `length_bars` (default 0.25), and optional `channel`, `velocity` (0..1), `pan` (-1..1),
    `color` (0..15), `slide`, `porta`, `muted`, `fine_pitch` (0..240, 120 = centre),
    `release` (0..128), `mod_x`/`mod_y` (0..255, 128 = centre) and `group` (0..65535).
    """
    ticks_per_bar = ppq * beats_per_bar
    encoded_pairs: list[tuple[int, bytes]] = []
    for n in notes_in:
        if not isinstance(n, dict):
            raise ValueError(f"{where} notes must be objects, got {n!r}")
        midi = n.get("midi")
        if not isinstance(midi, (int, float)) or isinstance(midi, bool) or not math.isfinite(midi):
            raise ValueError(f"{where} note needs a numeric `midi` 0..127, got {midi!r}")
        if n.get("position_ticks") is not None:
            pos = _note_int(n, "position_ticks", 0, 0, 0xFFFFFFFF, where)
        else:
            # 0-based start_bar inside a pattern (matching Piano Roll convention).
            bar_raw = n.get("start_bar")
            if bar_raw is None:
                bar_raw = n.get("time_bars")
            bar_val = 0.0 if bar_raw is None else bar_raw
            if isinstance(bar_val, bool) or not isinstance(bar_val, (int, float)) \
                    or not math.isfinite(float(bar_val)) or float(bar_val) < 0:
                raise ValueError(f"Invalid note start_bar {bar_val!r}")
            pos = int(round(float(bar_val) * ticks_per_bar))
        if n.get("length_ticks") is not None:
            length = _note_int(n, "length_ticks", 0, 0, 0xFFFFFFFF, where)
        else:
            dur_raw = n.get("length_bars")
            if dur_raw is None:
                dur_raw = n.get("duration_bars")
            dur_val = 0.25 if dur_raw is None else dur_raw
            if isinstance(dur_val, bool) or not isinstance(dur_val, (int, float)) \
                    or not math.isfinite(float(dur_val)) or float(dur_val) < 0:
                raise ValueError(f"Invalid note length_bars {dur_val!r}")
            length = int(round(float(dur_val) * ticks_per_bar))
        ch = _note_int(n, "channel", 0, 0, 65535, where)
        if max_channel_count is not None and ch >= max_channel_count:
            raise ValueError(
                f"{where} note references channel {ch}, which must be < final_channel_count ({max_channel_count})"
            )
        vel = _note_float(n, "velocity", 0.78, where)
        pan = _note_float(n, "pan", 0.0, where)
        col_raw = n.get("color")
        if col_raw is None:
            col = 0
        elif isinstance(col_raw, bool) or not isinstance(col_raw, (int, float)) or not math.isfinite(float(col_raw)):
            raise ValueError(f"{where} note `color` must be an integer 0..15, got {col_raw!r}")
        else:
            col = int(col_raw)
        extra = {key: _note_int(n, key, *spec, where) for key, spec in _NOTE_BYTE_FIELDS.items()}
        extra["group"] = _note_int(n, "group", 0, 0, 0xFFFF, where)
        encoded_pairs.append((
            pos,
            encode_pattern_note(
                position_ticks=pos,
                length_ticks=length,
                channel=ch,
                midi=int(midi),
                velocity=vel,
                pan=pan,
                color=col,
                slide=bool(n.get("slide") or False),
                porta=bool(n.get("porta") or False),
                muted=bool(n.get("muted") or False),
                **extra,
            ),
        ))
    encoded_pairs.sort(key=lambda pair: pair[0])
    return b"".join(raw for _, raw in encoded_pairs)


def _normalize_pattern_specs(
    patterns: list[dict[str, Any]] | None,
    *,
    existing_indices: set[int] | frozenset[int] = frozenset(),
) -> list[dict[str, Any]]:
    """Validate pattern specs and auto-assign the next 1-based ``index`` when omitted."""
    if not patterns:
        return []
    if not isinstance(patterns, list):
        raise ValueError("patterns must be a list of pattern objects")
    existing = set(existing_indices)
    seen_explicit: set[int] = set()
    used: set[int] = set(existing)
    for i, pat in enumerate(patterns):
        if not isinstance(pat, dict):
            raise ValueError(f"patterns[{i}] must be a dict, got {type(pat).__name__}")
        raw_idx = pat.get("index")
        if raw_idx is not None:
            if isinstance(raw_idx, bool) or not isinstance(raw_idx, int) or not 1 <= raw_idx <= 999:
                raise ValueError(f"patterns[{i}].index must be an integer 1..999, got {raw_idx!r}")
            idx_val = int(raw_idx)
            if idx_val in seen_explicit:
                raise ValueError(
                    f"patterns[{i}].index {idx_val} is duplicated in patterns; each pattern must have a unique index"
                )
            if idx_val in existing:
                raise ValueError(
                    f"patterns[{i}].index {idx_val} already exists in source_path; "
                    "use replace_patterns to intentionally replace an existing pattern"
                )
            seen_explicit.add(idx_val)
            used.add(idx_val)

    next_idx = 1
    out: list[dict[str, Any]] = []
    for pat in patterns:
        row = dict(pat)
        if row.get("index") is None:
            while next_idx in used:
                next_idx += 1
            if next_idx > 999:
                raise ValueError("patterns: no free 1-based pattern index available in 1..999")
            row["index"] = next_idx
            used.add(next_idx)
            next_idx += 1
        out.append(row)
    return out


def _encode_pattern_events(
    pat_spec: dict[str, Any],
    *,
    ppq: int,
    beats_per_bar: float,
    unicode: bool = True,
    max_channel_count: int | None = None,
) -> bytes:
    raw_idx = pat_spec.get("index")
    if raw_idx is None or isinstance(raw_idx, bool) or not isinstance(raw_idx, int) or not 1 <= raw_idx <= 999:
        raise ValueError(f"Pattern index must be an integer 1..999, got {raw_idx!r}")
    index = int(raw_idx)
    name = pat_spec.get("name")
    notes_in = pat_spec.get("notes") or []
    enc = flp_writer._encode_event
    s_enc = flp_writer._encode_string

    chunks = [enc(65, index)]  # FL_NewPat
    if name:
        chunks.append(enc(193, s_enc(str(name), unicode)))  # FL_PatName

    if notes_in:
        note_bytes = encode_note_records(
            notes_in,
            ppq=ppq,
            beats_per_bar=beats_per_bar,
            where=f"Pattern {index}",
            max_channel_count=max_channel_count,
        )
        chunks.append(enc(224, note_bytes))
    return b"".join(chunks)


_TIME_SIG_DENOMINATORS = (2, 4, 8, 16)


def time_signature_for(beats_per_bar: float) -> tuple[int, int]:
    """The `(numerator, denominator)` for a bar of `beats_per_bar` quarter notes.

    The smallest of /4, /8 and /16 that makes the numerator whole wins: 4.0 → 4/4,
    3.0 → 3/4, 6.0 → 6/4, 3.5 → 7/8, 2.5 → 5/8, 0.75 → 3/16. Anything else rounds to
    a whole number of quarters (1..16)/4, as earlier builds did.
    """
    bpb = float(beats_per_bar)
    if not math.isfinite(bpb) or bpb <= 0:
        raise ValueError("beats_per_bar must be finite and > 0")
    for den in (4, 8, 16):
        num = bpb * den / 4.0
        if abs(num - round(num)) < 1e-9 and 1 <= round(num) <= 16:
            return int(round(num)), den
    return max(1, min(16, int(round(bpb)))), 4


def resolve_time_signature(
    beats_per_bar: float | None,
    time_sig_num: int | None = None,
    time_sig_den: int | None = None,
) -> tuple[float, int, int]:
    """Reconcile `beats_per_bar` with an optional explicit time signature.

    Returns `(beats_per_bar, numerator, denominator)`. A missing part of the signature
    comes from `beats_per_bar` (4.0 when that is None too); a missing `beats_per_bar`
    comes from the signature (`num * 4 / den`). Values that disagree raise ValueError.
    """
    for label, value in (("time_sig_num", time_sig_num), ("time_sig_den", time_sig_den)):
        if value is not None and (isinstance(value, bool) or not isinstance(value, int)):
            raise ValueError(f"{label} must be an integer, got {value!r}")
    if time_sig_num is not None and not 1 <= time_sig_num <= 16:
        raise ValueError(f"time_sig_num must be 1..16, got {time_sig_num}")
    if time_sig_den is not None and time_sig_den not in _TIME_SIG_DENOMINATORS:
        raise ValueError(f"time_sig_den must be one of {_TIME_SIG_DENOMINATORS}, got {time_sig_den}")
    if beats_per_bar is not None and (isinstance(beats_per_bar, bool) or not math.isfinite(beats_per_bar)
                                      or beats_per_bar <= 0):
        raise ValueError("beats_per_bar must be finite and > 0")
    if time_sig_num is None and time_sig_den is None:
        bpb = 4.0 if beats_per_bar is None else float(beats_per_bar)
        num, den = time_signature_for(bpb)
        return bpb, num, den
    derived_num, derived_den = time_signature_for(4.0 if beats_per_bar is None else float(beats_per_bar))
    num = derived_num if time_sig_num is None else time_sig_num
    den = derived_den if time_sig_den is None else time_sig_den
    if time_sig_num is not None and time_sig_den is None and beats_per_bar is not None:
        # e.g. num=7 with beats_per_bar=3.5 means /8.
        exact = [d for d in _TIME_SIG_DENOMINATORS if abs(num * 4.0 / d - float(beats_per_bar)) < 1e-9]
        if exact:
            den = exact[0]
    if time_sig_den is not None and time_sig_num is None and beats_per_bar is not None:
        guess = float(beats_per_bar) * den / 4.0
        if abs(guess - round(guess)) < 1e-9 and 1 <= round(guess) <= 16:
            num = int(round(guess))
    sig_bpb = num * 4.0 / den
    if beats_per_bar is not None and abs(sig_bpb - float(beats_per_bar)) > 1e-9:
        raise ValueError(
            f"Time signature {num}/{den} is {sig_bpb:g} quarter notes per bar, but beats_per_bar is "
            f"{float(beats_per_bar):g}; pass matching values or only one of them"
        )
    return sig_bpb, num, den


def _set_time_signature_events(body: bytes, num: int, den: int) -> bytes:
    """Replace (or add after `ev 199`) the project-level `ev 17`/`ev 18`/`ev 35` time signature."""
    enc = flp_writer._encode_event
    targets = {17: num, 18: den, 35: 1}
    out = bytearray()
    wrote = {17: False, 18: False, 35: False}
    in_project_header = True
    for key, _payload, raw in flp_parser._iter_raw_events(memoryview(body)):
        if key in (64, 65, 99, 236):
            in_project_header = False
        if in_project_header and key in wrote and not wrote[key]:
            out.extend(enc(key, targets[key]))
            wrote[key] = True
            continue
        out.extend(bytes(raw))
    missing = b"".join(enc(k, targets[k]) for k in (17, 18, 35) if not wrote[k])
    if not missing:
        return bytes(out)
    patched = bytearray()
    injected = False
    for key, _payload, raw in flp_parser._iter_raw_events(memoryview(bytes(out))):
        patched.extend(bytes(raw))
        if key == 199 and not injected:
            patched.extend(missing)
            injected = True
    return bytes(patched) if injected else missing + bytes(out)


_BAR0_FALLBACK_NAME_RE = re.compile(r"^\d+/\d+$")


def _reconcile_bar0_time_sig_markers(
    body: bytes,
    new_num: int,
    new_den: int,
    *,
    need_marker: bool,
    unicode: bool,
) -> tuple[bytes, bool]:
    """Reconcile any existing tick-0 time-signature marker in arrangement 0 after a meter change.

    Returns `(updated_body, updated_existing_in_place)`.
    """
    from .flp_writer._events import _MARKER_BASE, _MARKER_GROUP_BOUNDARY, _PATTERN_CONTEXT_END

    enc = flp_writer._encode_event
    s_enc = flp_writer._encode_string
    events = list(flp_parser._iter_raw_events(memoryview(body)))
    has_arr = any(k == 99 for k, _, _ in events)
    cur_arr: int | None = None if has_arr else 0
    in_pattern = False
    groups: list[tuple[int, int]] = []
    group_open = False
    for i, (key, payload, _raw) in enumerate(events):
        if group_open:
            if key not in _MARKER_GROUP_BOUNDARY:
                groups[-1] = (groups[-1][0], i + 1)
                continue
            group_open = False
        if key == 99:
            cur_arr = int.from_bytes(payload, "little")
            in_pattern = False
            continue
        if key == 65:
            in_pattern = True
        elif key in _PATTERN_CONTEXT_END:
            in_pattern = False
        if cur_arr == 0 and key in (103, 204, 236):
            cur_arr = None
        if cur_arr == 0 and key == 148 and not in_pattern:
            groups.append((i, i + 1))
            group_open = True

    if not groups:
        return body, False

    replacements: dict[int, bytes] = {}
    skip_indices: set[int] = set()
    reconciled_for_fallback = False

    for start, end in groups:
        raw_pos = int.from_bytes(events[start][1], "little")
        ticks = raw_pos & 0x00FFFFFF
        if ticks != 0:
            continue
        group_keys = [events[j][0] for j in range(start + 1, end)]
        if 33 not in group_keys and 34 not in group_keys:
            continue
        old_name = ""
        for j in range(start + 1, end):
            if events[j][0] == 205:
                old_name = flp_parser._string(events[j][1], unicode).strip()
                break
        is_pure_fallback = bool(_BAR0_FALLBACK_NAME_RE.fullmatch(old_name)) or not old_name

        if need_marker and not reconciled_for_fallback:
            rebuilt_grp = bytearray()
            rebuilt_grp.extend(enc(148, _MARKER_BASE | 0))
            rebuilt_grp.extend(enc(33, new_num))
            rebuilt_grp.extend(enc(34, new_den))
            new_name = f"{new_num}/{new_den}" if is_pure_fallback else old_name
            for j in range(start + 1, end):
                k, _p, raw_ev = events[j]
                if k in (33, 34, 205):
                    continue
                rebuilt_grp.extend(bytes(raw_ev))
            rebuilt_grp.extend(enc(205, s_enc(new_name, unicode)))
            replacements[start] = bytes(rebuilt_grp)
            skip_indices.update(range(start + 1, end))
            reconciled_for_fallback = True
        elif is_pure_fallback:
            skip_indices.update(range(start, end))
        else:
            rebuilt_grp = bytearray()
            if new_den == 16:
                rebuilt_grp.extend(enc(148, 0))
            else:
                rebuilt_grp.extend(enc(148, _MARKER_BASE | 0))
                rebuilt_grp.extend(enc(33, new_num))
                rebuilt_grp.extend(enc(34, new_den))
            for j in range(start + 1, end):
                k, _p, raw_ev = events[j]
                if k in (33, 34):
                    continue
                rebuilt_grp.extend(bytes(raw_ev))
            replacements[start] = bytes(rebuilt_grp)
            skip_indices.update(range(start + 1, end))

    if not replacements and not skip_indices:
        return body, False
    out = bytearray()
    for i, (_, _, raw_ev) in enumerate(events):
        if i in skip_indices:
            continue
        out.extend(replacements[i] if i in replacements else bytes(raw_ev))
    return bytes(out), reconciled_for_fallback


def _musical_pow2_bars(span_bars: float) -> float:
    """Round a positive bar span up to a musical power-of-2 bar count (1, 2, 4, 8, 16, ...)."""
    target = max(1e-6, float(span_bars) - 1e-6)
    bars = 1.0
    while bars < target:
        bars *= 2.0
    return bars


def _infer_pattern_bars(
    pat: dict[str, Any],
    *,
    ppq: int = _DEFAULT_PPQ,
    beats_per_bar: float = 4.0,
) -> tuple[float | None, bool]:
    """Return ``(bar_span, is_explicit)`` for one pattern spec.

    If the pattern declares ``length_bars``, returns ``(length_bars, True)``.
    Otherwise computes the max note end in bars and rounds up to a musical
    power-of-2 bar length (1, 2, 4, 8, 16, ...).
    """
    explicit = pat.get("length_bars")
    if explicit is not None:
        if isinstance(explicit, bool) or not isinstance(explicit, (int, float)) or not math.isfinite(float(explicit)):
            raise ValueError(f"Pattern {pat.get('index')} length_bars must be a finite number > 0")
        val = float(explicit)
        if val <= 0.0:
            raise ValueError(f"Pattern {pat.get('index')} length_bars must be > 0")
        return val, True
    notes = pat.get("notes") or []
    if not notes:
        return None, False
    ticks_per_bar = float(ppq) * float(beats_per_bar)
    max_end = 0.0
    for n in notes:
        if not isinstance(n, dict):
            continue
        if n.get("position_ticks") is not None:
            start_b = float(n["position_ticks"]) / ticks_per_bar
        else:
            raw_s = n.get("start_bar")
            if raw_s is None:
                raw_s = n.get("time_bars")
            start_b = 0.0 if raw_s is None else float(raw_s)
        if n.get("length_ticks") is not None:
            dur_b = float(n["length_ticks"]) / ticks_per_bar
        else:
            raw_d = n.get("length_bars")
            if raw_d is None:
                raw_d = n.get("duration_bars")
            dur_b = 0.25 if raw_d is None else float(raw_d)
        end_b = start_b + max(dur_b, 1.0 / 16.0)
        if math.isfinite(end_b) and end_b > max_end:
            max_end = end_b
    if max_end <= 0.0:
        return None, False
    return _musical_pow2_bars(max_end), False


def _expand_sections(
    sections: list[dict[str, Any]],
    *,
    default_pattern_bars: float | None = 4.0,
    patterns: list[dict[str, Any]] | None = None,
    ppq: int = _DEFAULT_PPQ,
    beats_per_bar: float = 4.0,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Expand high-level song `sections` into Playlist `placements` and timeline `markers`.

    When `patterns` is supplied, each pattern's clip length is derived from its actual
    note span rounded up to musical power-of-2 bars (`1, 2, 4, 8, 16, ...`) so 8-bar and
    16-bar patterns are never silently chopped to 4 bars.
    """
    pat_spans: dict[int, tuple[float, bool]] = {}
    for pat in patterns or ():
        if isinstance(pat, dict) and isinstance(pat.get("index"), int) and not isinstance(pat.get("index"), bool):
            span, is_exp = _infer_pattern_bars(pat, ppq=ppq, beats_per_bar=beats_per_bar)
            if span is not None:
                pat_spans[int(pat["index"])] = (span, is_exp)

    fallback_bars = 4.0 if default_pattern_bars is None else float(default_pattern_bars)
    placements: list[dict[str, Any]] = []
    markers: list[dict[str, Any]] = []
    cur_bpb = float(beats_per_bar)
    cursor_ticks = 0.0
    for sec in sections:
        name = str(sec.get("name") or "").strip()
        bars = float(sec.get("bars", fallback_bars))
        if not math.isfinite(bars) or bars <= 0:
            raise ValueError(f"Section {name!r} bars must be > 0")
        raw_num = sec.get("numerator") if sec.get("numerator") is not None else sec.get("time_sig_num")
        raw_den = sec.get("denominator") if sec.get("denominator") is not None else sec.get("time_sig_den")
        if (
            sec.get("numerator") is not None
            and sec.get("time_sig_num") is not None
            and sec.get("numerator") != sec.get("time_sig_num")
        ):
            raise ValueError(f"Section {name!r} has conflicting 'numerator' and 'time_sig_num'")
        if (
            sec.get("denominator") is not None
            and sec.get("time_sig_den") is not None
            and sec.get("denominator") != sec.get("time_sig_den")
        ):
            raise ValueError(f"Section {name!r} has conflicting 'denominator' and 'time_sig_den'")
        if (raw_num is None) != (raw_den is None):
            raise ValueError(f"Section {name!r} must specify both 'numerator' and 'denominator'")
        has_sec_meter = raw_num is not None and raw_den is not None
        if has_sec_meter:
            if isinstance(raw_num, bool) or not isinstance(raw_num, int) or not 1 <= raw_num <= 32:
                raise ValueError(f"Section {name!r} numerator must be an integer 1..32, got {raw_num!r}")
            if isinstance(raw_den, bool) or not isinstance(raw_den, int) or raw_den not in (1, 2, 4, 8, 16, 32):
                raise ValueError(f"Section {name!r} denominator must be a power of 2 (1..32), got {raw_den!r}")
            cur_bpb = float(raw_num) * 4.0 / float(raw_den)
        sec_tpb = float(ppq) * cur_bpb
        sec_start_tick = int(round(cursor_ticks))
        if name or has_sec_meter:
            marker: dict[str, Any] = {
                "name": name or f"{raw_num}/{raw_den}",
                "position_ticks": sec_start_tick,
            }
            if has_sec_meter:
                marker["numerator"] = int(raw_num)
                marker["denominator"] = int(raw_den)
            markers.append(marker)
        pat_items = sec.get("patterns") or []
        for lane_offset, item in enumerate(pat_items, start=1):
            explicit_len: float | None = None
            if isinstance(item, int) and not isinstance(item, bool):
                pat_idx = item
                track = lane_offset
                if "pattern_bars" in sec and sec["pattern_bars"] is not None:
                    explicit_len = float(sec["pattern_bars"])
            elif isinstance(item, dict):
                pat_idx = int(item["pattern"])
                track = int(item.get("track", lane_offset))
                if "length_bars" in item and item["length_bars"] is not None:
                    explicit_len = float(item["length_bars"])
                elif "pattern_bars" in sec and sec["pattern_bars"] is not None:
                    explicit_len = float(sec["pattern_bars"])
            else:
                raise ValueError("Section pattern entry must be an int pattern index or dict")

            if explicit_len is not None:
                pat_len = explicit_len
            elif pat_idx in pat_spans:
                span, is_exp = pat_spans[pat_idx]
                if is_exp or default_pattern_bars is None or span >= 2.0:
                    pat_len = min(bars, span)
                else:
                    # 1-bar sketches without explicit length_bars preserve legacy 4-bar clip default.
                    pat_len = min(bars, fallback_bars)
            else:
                pat_len = min(bars, fallback_bars)

            if not math.isfinite(pat_len) or pat_len < 0.0625:
                raise ValueError("Section pattern length_bars must be finite and >= 0.0625")
            # Tile the pattern cleanly across the section's bars using meter-aware ticks.
            rem = bars
            cur_tick = cursor_ticks
            while rem > 1e-6:
                clip_len = min(pat_len, rem)
                placements.append({
                    "pattern": pat_idx,
                    "track": track,
                    "position_ticks": int(round(cur_tick)),
                    "length_ticks": max(1, int(round(clip_len * sec_tpb))),
                })
                cur_tick += clip_len * sec_tpb
                rem -= clip_len
                if len(placements) > 4096:
                    raise ValueError("Expanded section placements exceed safety limit (4096 clips)")
        cursor_ticks += bars * sec_tpb
    return placements, markers


_MAX_CHAIN_TRACK = 500  # FL 2024–2026: Master + up to 500 dynamic inserts (125 on legacy)
_SLOT_EVENT_KEYS = frozenset({201, 212, 203, 155, 128, 41, 213, 98})
_LEGACY_PLUGIN_KEYS = frozenset({201, 212, 213})  # plugin events of a slot, with or without `ev 98`
_EV_SLOT_COUNT = 53  # FL 26.1.99+: how many FX slots the mixer track's events describe
_EV225_MODERN_SINCE = (24, 2)  # first FL whose `ev 225` plugin records use base 0x7000
_EV225_BASE_LEGACY = 0x2000
_SLOT_FRAMING_SINCE = (12,)  # first FL whose mixer slots carry `ev 98`


def _resolve_mixer_chains(
    mixer_chains: dict[Any, Any] | None,
    *,
    target_version: tuple[int, ...] | None = None,
) -> dict[int, dict[str, Any]]:
    """`{track: graft}` from `{track: path | effect list | extract_mixer_chain_graft result | {patch_path, ...}}`.

    An effect list, `[{"plugin": "Fruity Limiter", "params": {"gain_db": 3}}, …]` or the same
    under an `effects` key, is written from scratch in real units (`fx_states`).

    Track keys are 0-based mixer track indices (0 = Master). A dict value with
    `patch_path` may also carry `source_mixer_track` (which `.flp` track to copy) and
    `allow_newer`.
    """
    if not mixer_chains:
        return {}
    if not isinstance(mixer_chains, dict):
        raise ValueError("mixer_chains must be a {mixer_track: preset path or graft} object")
    from . import patch_mine  # lazy

    eff_target = target_version if target_version is not None else patch_mine.DEFAULT_TARGET_VERSION
    out: dict[int, dict[str, Any]] = {}
    for key, value in mixer_chains.items():
        if isinstance(key, bool):
            raise ValueError(f"mixer_chains key {key!r} must be a mixer track index")
        try:
            track = int(key)
        except (TypeError, ValueError):
            raise ValueError(f"mixer_chains key {key!r} must be a mixer track index (0 = Master)") from None
        if not 0 <= track <= _MAX_CHAIN_TRACK:
            raise ValueError(f"mixer_chains track must be 0..{_MAX_CHAIN_TRACK}, got {track}")
        if track in out:
            raise ValueError(f"mixer_chains gives mixer track {track} twice")
        if isinstance(value, (str, os.PathLike)):
            from . import path_guard

            path_guard.guard_path(str(value), mode="read", purpose="mixer chain patch", allow_missing=True)
            graft = patch_mine.extract_mixer_chain_graft(value, target_version=eff_target)
        elif isinstance(value, list) or (isinstance(value, dict) and "effects" in value):
            from . import fx_states  # lazy

            if isinstance(value, dict):
                extra = set(value) - {"effects"}
                if extra:
                    raise ValueError(
                        f"mixer_chains[{key!r}] with 'effects' does not accept extra key(s): {sorted(extra)}"
                    )
                effects_list = value["effects"]
            else:
                effects_list = value
            graft = fx_states.build_chain(track, effects_list)
        elif isinstance(value, dict) and value.get("patch_id") is not None:
            raw_pid = value["patch_id"]
            if isinstance(raw_pid, bool) or not isinstance(raw_pid, int) or raw_pid <= 0:
                raise ValueError(f"mixer_chains[{key!r}].patch_id must be a positive integer")
            graft = patch_mine.get_patch_graft(
                raw_pid,
                target_version=value.get("target_version", eff_target),
                allow_newer=bool(value.get("allow_newer", False)),
            )
            if graft.get("kind") != "mixer":
                raise ValueError(
                    f"mixer_chains[{key!r}] patch_id {raw_pid} is a {graft.get('kind')!r} patch, not a mixer chain"
                )
        elif isinstance(value, dict) and value.get("patch_path") is not None:
            from . import path_guard

            path_guard.guard_path(str(value["patch_path"]), mode="read", purpose="mixer chain patch", allow_missing=True)
            source_track = value.get("source_mixer_track")
            graft = patch_mine.extract_mixer_chain_graft(
                value["patch_path"],
                mixer_track=None if source_track is None else int(source_track),
                target_version=value.get("target_version", eff_target),
                allow_newer=bool(value.get("allow_newer", False)),
            )
        elif isinstance(value, dict) and isinstance(value.get("slots"), list):
            if value.get("ok") is False:
                raise ValueError(f"mixer_chains[{key!r}] is a failed graft")
            graft = value
        else:
            raise ValueError(
                f"mixer_chains[{key!r}] must be a mixer .fst/.flp path, a list of {{plugin, params}} effects, "
                "{patch_id}, or an extract_mixer_chain_graft result"
            )
        if not graft.get("slots"):
            raise ValueError(f"mixer_chains[{key!r}] has no FX slots")
        out[track] = graft
    return out


def _chain_ev225(graft: dict[str, Any]) -> bytes:
    from . import patch_mine  # lazy

    raw = graft.get("ev225_raw")
    if raw is None or raw == "":
        return b""
    return patch_mine._as_bytes(raw, "ev225_raw")


def _ev225_base_for_version(target_version: tuple[int, ...] | None) -> int:
    """The plugin-parameter base a project of `target_version` uses when it has no records yet.

    FL 24.2+ (and fresh or unversioned projects) use `0x7000`; older projects use `0x2000`.
    """
    from . import patch_mine  # lazy

    if target_version and tuple(target_version) < _EV225_MODERN_SINCE:
        return _EV225_BASE_LEGACY
    return patch_mine._PLUG_BASE_MODERN


def _merge_chain_ev225(
    existing: bytes,
    chains: dict[int, dict[str, Any]],
    *,
    target_version: tuple[int, ...] | None = None,
    slot_counts: dict[int, int] | None = None,
) -> bytes:
    """Merge every chain's `ev 225` records into `existing`, dropping stale slot records first.

    Slot-scope records already in `existing` for a grafted track belong to the plugins
    the graft replaces, so they go; track-level records (volume, pan, EQ, sends) stay
    unless the preset overrides them. The records keep the base `existing` already uses;
    when it has no plugin-range records, the base follows the project's `target_version`.
    A known FL 12+ `target_version` also settles legacy-range records: they use `0x2000`,
    even when every record sits on tracks 64+ and would otherwise read as `0x3000`.
    """
    from . import patch_mine  # lazy

    merged = bytes(existing or b"")
    orig_base: int | None = None
    if merged and chains:
        orig_base = patch_mine._ev225_base(patch_mine._ev225_records(merged), version=target_version)
        rows = patch_mine.decode_ev225(merged, version=target_version)
        kept = bytearray()
        for i, row in enumerate(rows):
            if row["scope"] == "slot" and row["track"] in chains:
                continue
            kept += merged[i * 12:(i + 1) * 12]
        merged = bytes(kept)
    if orig_base is None:
        orig_base = _ev225_base_for_version(target_version)
    for track in sorted(chains):
        count = slot_counts[track] if slot_counts is not None else patch_mine._required_slots(chains[track]["slots"])
        merged = patch_mine.merge_ev225_records(
            merged, _chain_ev225(chains[track]), target_insert=track, target_base=orig_base,
            max_slots=count,
        )
    return merged


def _chain_slot_events(track: int, graft: dict[str, Any], count: int, *, unicode: bool) -> bytes:
    from . import patch_mine

    # FL uses the coordinates in ev 212 when applying ev 225 to extended slots.
    # Leave the original ten-slot encoding byte-for-byte intact.
    return patch_mine.build_mixer_slot_events(
        graft["slots"], unicode=unicode, total_slots=count,
        target_track=track if count > patch_mine._LEGACY_MAX_SLOTS else None,
    )


def _apply_mixer_chains(
    body: bytes,
    chains: dict[int, dict[str, Any]],
    *,
    unicode: bool,
    target_version: tuple[int, ...] | None = None,
) -> bytes:
    """Replace the FX-slot block of each grafted mixer track and merge `ev 225` (existing project).

    A track's `ev 53` slot count (FL 26.1.99+) is rewritten to the number of slots the
    graft emits. Projects older than FL 12 keep plugins on a track without `ev 98` slot
    framing; those are refused, because the old plugins would stay behind the new slots.
    A project that declares an FL version below 12, or has any mixer track with plugin
    events but no `ev 98`, is refused as a whole, even when the target track is empty.
    """
    if not chains:
        return body
    if target_version and tuple(target_version) < _SLOT_FRAMING_SINCE:
        shown = ".".join(str(v) for v in target_version)
        raise ValueError(
            f"Mixer chain grafting requires FL Studio 12+ projects with ev 98 FX slot framing (this project is FL {shown})"
        )
    from . import patch_mine  # lazy

    enc = flp_writer._encode_event
    events = list(flp_parser._iter_raw_events(memoryview(body)))
    keys = [k for k, _, _ in events]
    track_pos = [i for i, k in enumerate(keys) if k == 236]
    if not track_pos:
        raise ValueError("Project has no mixer tracks to graft FX chains onto")
    ev225_pos = next((i for i in range(track_pos[-1], len(keys)) if keys[i] == 225), None)
    mixer_end = ev225_pos if ev225_pos is not None else len(keys)
    dynamic = tuple(target_version or ()) >= patch_mine._DYNAMIC_SLOTS_SINCE
    for t, start in enumerate(track_pos):
        end = track_pos[t + 1] if t + 1 < len(track_pos) else mixer_end
        seg = keys[start + 1:end]
        if _EV_SLOT_COUNT in seg or seg.count(98) > patch_mine._LEGACY_MAX_SLOTS:
            dynamic = True
        if 98 not in seg and any(k in _LEGACY_PLUGIN_KEYS for k in seg):
            raise ValueError(
                "Mixer chain grafting requires FL Studio 12+ projects with ev 98 FX slot framing"
                f" (mixer track {t} holds plugins without it)"
            )

    slot_counts: dict[int, int] = {}
    rewrite: dict[int, bytes] = {}  # event index -> replacement event
    for track, graft in chains.items():
        if track >= len(track_pos):
            raise ValueError(f"mixer_chains track {track} is past the project's {len(track_pos)} mixer tracks")
        if len(track_pos) >= 3 and track == len(track_pos) - 1:
            raise ValueError(
                f"mixer_chains track {track} targets FL Studio's hidden Current track; choose 0..{len(track_pos) - 2}"
            )
        seg_start = track_pos[track] + 1
        seg_end = track_pos[track + 1] if track + 1 < len(track_pos) else mixer_end
        needed = patch_mine._required_slots(graft["slots"])
        if needed > patch_mine._LEGACY_MAX_SLOTS and not dynamic:
            raise ValueError(f"mixer_chains track {track}: {patch_mine._DYNAMIC_SLOTS_ERROR}")
        count_pos = [i for i in range(seg_start, seg_end) if keys[i] == _EV_SLOT_COUNT]
        frames = [i for i in range(seg_start, seg_end) if keys[i] == 98]
        allocated = max((events[i][1][0] for i in count_pos), default=len(frames))
        count = slot_counts[track] = max(needed, min(patch_mine._MAX_SLOTS, allocated))
        # FL writes a single count immediately after the track header, before any plugin events.
        block = _chain_slot_events(track, graft, count, unicode=unicode)
        if count_pos or count > patch_mine._LEGACY_MAX_SLOTS:
            block = enc(_EV_SLOT_COUNT, count) + block
        rewrite[track_pos[track]] = bytes(events[track_pos[track]][2]) + block
        for i in count_pos:
            rewrite[i] = b""
        if frames:
            for i in range(seg_start, frames[-1] + 1):
                if keys[i] in _SLOT_EVENT_KEYS:
                    rewrite[i] = b""

    existing225 = bytes(events[ev225_pos][1]) if ev225_pos is not None else b""
    ev225 = enc(225, _merge_chain_ev225(existing225, chains, target_version=target_version, slot_counts=slot_counts))
    insert225_at = None
    if ev225_pos is None:
        tail_keys = (133, 243, 47)
        insert225_at = next((i for i in range(track_pos[-1], len(keys)) if keys[i] in tail_keys), len(keys))

    out = bytearray()
    for i, (_, _, raw) in enumerate(events):
        if i == insert225_at:
            out += ev225
        if i == ev225_pos:
            out += ev225
        else:
            out += rewrite.get(i, raw)
    if insert225_at == len(events):
        out += ev225
    return bytes(out)


def _apply_mixer_track_names(
    body: bytes,
    mt_names: dict[int, str],
    *,
    unicode: bool,
) -> bytes:
    """Update or insert `ev 204` mixer track labels immediately before each targeted `ev 236`."""
    if not mt_names:
        return body
    enc = flp_writer._encode_event
    s_enc = flp_writer._encode_string
    events = list(flp_parser._iter_raw_events(memoryview(body)))
    track_pos = [i for i, (k, _, _) in enumerate(events) if k == 236]
    if not track_pos:
        raise ValueError("Project has no mixer tracks (ev 236) to rename")
    total_tracks = len(track_pos)
    _PRE_HEADER_KEYS = frozenset({42, 95, 149, 204})

    replace_at: dict[int, bytes] = {}
    insert_before: dict[int, bytes] = {}
    for track_idx, label in mt_names.items():
        if track_idx < 0 or track_idx >= total_tracks:
            raise ValueError(
                f"mixer_tracks index {track_idx} out of range (project has {total_tracks} mixer tracks)"
            )
        if total_tracks >= 3 and track_idx == total_tracks - 1:
            raise ValueError(
                f"mixer_tracks index {track_idx} targets FL Studio's hidden Current track; "
                f"choose 0..{total_tracks - 2}"
            )
        pos = track_pos[track_idx]
        lo = (track_pos[track_idx - 1] + 1) if track_idx > 0 else 0
        ev204_idx: int | None = None
        for j in range(pos - 1, lo - 1, -1):
            k = events[j][0]
            if k == 204:
                ev204_idx = j
                break
            if k not in _PRE_HEADER_KEYS:
                break
        encoded = enc(204, s_enc(str(label), unicode))
        if ev204_idx is not None:
            replace_at[ev204_idx] = encoded
        else:
            insert_before[pos] = encoded

    out = bytearray()
    for i, (_, _, raw_ev) in enumerate(events):
        if i in insert_before:
            out.extend(insert_before[i])
        out.extend(replace_at[i] if i in replace_at else bytes(raw_ev))
    return bytes(out)


def _apply_mixer_track_mutes(
    body: bytes,
    mt_mutes: dict[int, bool],
) -> bytes:
    """Toggle `ev 236` track enable/mute bit (`0x08`: 1 = enabled, 0 = muted) cleanly in place."""
    if not mt_mutes:
        return body
    enc = flp_writer._encode_event
    events = list(flp_parser._iter_raw_events(memoryview(body)))
    track_pos = [i for i, (k, _, _) in enumerate(events) if k == 236]
    if not track_pos:
        raise ValueError("Project has no mixer tracks (ev 236) to mute or unmute")
    total_tracks = len(track_pos)

    replace_at: dict[int, bytes] = {}
    for track_idx, mute_flag in mt_mutes.items():
        if track_idx < 0 or track_idx >= total_tracks:
            raise ValueError(
                f"mixer_tracks index {track_idx} out of range (project has {total_tracks} mixer tracks)"
            )
        if total_tracks >= 3 and track_idx == total_tracks - 1:
            raise ValueError(
                f"mixer_tracks index {track_idx} targets FL Studio's hidden Current track; "
                f"choose 0..{total_tracks - 2}"
            )
        pos = track_pos[track_idx]
        pl = bytes(events[pos][1])
        if len(pl) < 8:
            raise ValueError(f"mixer track {track_idx} ev 236 payload is too short ({len(pl)} bytes)")
        buf = bytearray(pl)
        old_flags = struct.unpack_from("<I", buf, 4)[0]
        new_flags = (old_flags & ~_EV236_ENABLE_BIT) if mute_flag else (old_flags | _EV236_ENABLE_BIT)
        struct.pack_into("<I", buf, 4, new_flags)
        replace_at[pos] = enc(236, bytes(buf))

    out = bytearray()
    for i, (_, _, raw_ev) in enumerate(events):
        out.extend(replace_at[i] if i in replace_at else bytes(raw_ev))
    return bytes(out)


def _resolve_header_clock(
    quarter_ppq: int,
    ts_num: int,
    ts_den: int,
) -> tuple[int, int, int, float, bool]:
    """Resolve `(hdr_ppq, hdr_ts_num, hdr_ts_den, clock_scale, emit_bar0_ts_marker)`.

    FL Studio's binary engine rescales its internal PPQ clock by `ev_18 / 4` (`1 quarter note =
    FLhd.ppq * (ev_18 / 4)` ticks). To keep 1 quarter note == `quarter_ppq` ticks and render at
    exact `1.000x` speed in FL64/OsxFL while keeping header `ev 17/18` equal to `(ts_num, ts_den)`:
    - When `ts_den == 4`, `hdr_ppq = quarter_ppq`, `clock_scale = 1.0`.
    - When `ts_den != 4` and `quarter_ppq * 4 // ts_den` is a valid FL PPQ (e.g., `96 -> 48` for `/8`,
      `96 -> 24` for `/16`, `96 -> 192` for `/2`), set `hdr_ppq = quarter_ppq * 4 // ts_den` and
      `clock_scale = ts_den / 4.0`.
    - Otherwise fall back to header `4/4` (`ev 17 = 4, ev 18 = 4, clock_scale = 1.0`) and emit a
      bar-0 time-signature marker (`ev 148 = 0x08000000, ev 33 = ts_num, ev 34 = ts_den`).
    """
    if ts_den == 4:
        return quarter_ppq, ts_num, 4, 1.0, False
    scaled_num = quarter_ppq * 4
    if scaled_num % ts_den == 0:
        cand_ppq = scaled_num // ts_den
        if cand_ppq in _VALID_FL_PPQS:
            return cand_ppq, ts_num, ts_den, float(ts_den) / 4.0, False
    return quarter_ppq, 4, 4, 1.0, True


def _build_fresh_flp_bytes(
    *,
    tempo: float = 128.0,
    ppq: int = _DEFAULT_PPQ,
    title: str | None = None,
    author: str | None = None,
    genre: str | None = None,
    channels: list[dict[str, Any]],
    patterns: list[dict[str, Any]],
    placements: list[dict[str, Any]],
    markers: list[dict[str, Any]],
    track_names: dict[str, str] | None = None,
    mixer_tracks: dict[str, Any] | None = None,
    beats_per_bar: float = 4.0,
    mixer_chains: dict[str, Any] | None = None,
    mixer_routes: list[dict[str, Any]] | None = None,
    time_sig_num: int | None = None,
    time_sig_den: int | None = None,
    auto_graft_factory: bool = True,
    spare_mixer_inserts: int = 0,
    warnings_out: list[str] | None = None,
) -> bytes:
    """Compile a valid standalone FL Studio 26 `.flp` binary from scratch.

    The project time signature (`ev 17`/`ev 18`) comes from `time_sig_num`/`time_sig_den`
    or, when they are None, from `beats_per_bar` (3.5 → 7/8, 3.0 → 3/4, 6.0 → 6/4).
    """
    if not math.isfinite(tempo) or not 10.0 <= tempo <= 999.0:
        raise ValueError("tempo must be finite and between 10 and 999 BPM")
    if ppq not in _VALID_FL_PPQS:
        raise ValueError(f"Unsupported PPQ {ppq}; standard FL values are 96, 192, 384, etc.")

    enc = flp_writer._encode_event
    s_enc = flp_writer._encode_string
    body = bytearray()

    # 1. Resolve format version, clock law, and mixer ceiling upfront before emitting header/channels.
    from . import patch_mine

    chains = _resolve_mixer_chains(mixer_chains)
    slot_counts = {track: patch_mine._required_slots(graft["slots"]) for track, graft in chains.items()}
    dynamic = any(count > patch_mine._LEGACY_MAX_SLOTS for count in slot_counts.values())
    if not dynamic:
        for graft in chains.values():
            sv = patch_mine._version_tuple(graft.get("source_version"))
            if sv > default_target_version(dynamic=False) and sv <= (26, 99, 99):
                dynamic = True
                break

    ch_specs = list(channels) if channels else [{"name": "Sampler", "kind": "sampler", "mixer_track": 1}]
    mixer_map, mixer_params = _parse_mixer_tracks_spec(mixer_tracks)
    used_insert = 0
    for ch in ch_specs:
        mt = ch.get("mixer_track")
        if mt is not None and not isinstance(mt, bool):
            mt_i = int(mt)
            if mt_i > used_insert:
                used_insert = mt_i
    if chains:
        used_insert = max(used_insert, max(chains))
    if mixer_routes is not None:
        if not isinstance(mixer_routes, list):
            raise ValueError("mixer_routes must be a list of route dicts")
        for route in mixer_routes:
            if isinstance(route, dict):
                for key in ("src", "dst"):
                    val = route.get(key)
                    if isinstance(val, int) and not isinstance(val, bool) and 1 <= val <= 500:
                        if val > used_insert:
                            used_insert = val
    for idx in (*mixer_map, *mixer_params):
        if idx > used_insert:
            used_insert = idx
    spare_inserts = max(0, int(spare_mixer_inserts))
    if used_insert + spare_inserts > 125:
        dynamic = True

    target_version = default_target_version(dynamic=dynamic)
    song_mode = 1 if placements else 0
    beats_per_bar, ts_num, ts_den = resolve_time_signature(beats_per_bar, time_sig_num, time_sig_den)
    hdr_ppq, hdr_ts_num, hdr_ts_den, clock_scale, emit_bar0_ts_marker = _resolve_header_clock(
        ppq, ts_num, ts_den,
    )

    # 2. Channels (allowing FL 25+/26+ auto-bump for both factory and user patch_path/patch_id grafts).
    channel_buf = bytearray()
    version_bumped: list[bool] = []
    for idx, ch in enumerate(ch_specs):
        channel_buf.extend(_encode_channel_events(
            idx,
            ch,
            unicode=True,
            beats_per_bar=beats_per_bar,
            clock_scale=clock_scale,
            target_version=target_version,
            auto_graft_factory=auto_graft_factory,
            allow_version_bump=True,
            version_bumped=version_bumped,
            warnings_out=warnings_out,
        ))
    if version_bumped:
        dynamic = True
        target_version = default_target_version(dynamic=True)

    # Emit header metadata events (FL 24.2–26 UTF-16LE unicode mode, matching Empty.flp).
    version = _DYNAMIC_FL_VERSION if dynamic else _DEFAULT_FL_VERSION
    clip_stride = 88 if dynamic else _DEFAULT_CLIP_STRIDE
    body.extend(enc(199, (version + "\0").encode("ascii")))  # FL_Version
    body.extend(enc(159, _DYNAMIC_FL_BUILD if dynamic else _DEFAULT_FL_BUILD))
    body.extend(enc(169, 7))
    body.extend(enc(28, 1))
    body.extend(enc(37, 1))
    body.extend(enc(156, int(round(tempo * 1000.0))))                    # FL_FineTempo
    body.extend(enc(67, 1))                                              # FL_CurrentPatNum
    body.extend(enc(9, song_mode))                                       # FL_LoopActive (1 = Song mode)
    body.extend(enc(11, 0))                                              # FL_Shuffle
    body.extend(enc(80, 0))                                              # FL_MainPitch
    body.extend(enc(17, hdr_ts_num))                                     # FL_TimeSigNum
    body.extend(enc(18, hdr_ts_den))                                     # FL_TimeSigDen
    body.extend(enc(35, 1))
    body.extend(enc(23, 0))
    body.extend(enc(44, 1))
    body.extend(enc(30, 1))
    body.extend(enc(10, 0))                                              # FL_ShowInfo (1 = open the Song info window)
    body.extend(enc(194, s_enc(title or "", True)))
    body.extend(enc(206, s_enc(genre or "", True)))
    body.extend(enc(207, s_enc(author or "", True)))
    body.extend(enc(167, 0))
    body.extend(enc(202, s_enc("", True)))
    body.extend(enc(195, s_enc("", True)))
    body.extend(enc(237, _FL_PROJ_237_DEFAULT))
    body.extend(enc(231, s_enc("Unsorted", True)))
    body.extend(enc(146, -1))
    body.extend(enc(216, b""))
    body.extend(channel_buf)

    # 3. Patterns + binary 24-byte notes (in quarter-note `ppq` ticks; matches `hdr_ppq * clock_scale`).
    norm_patterns = _normalize_pattern_specs(patterns)
    final_pat_ids = {int(p["index"]) for p in norm_patterns}
    final_ch_count = len(ch_specs)
    for pat in norm_patterns:
        body.extend(_encode_pattern_events(
            pat, ppq=ppq, beats_per_bar=beats_per_bar, unicode=True, max_channel_count=final_ch_count,
        ))

    # 4. Arrangement 0 (clips BEFORE tracks, matching FL 24.2–26 Empty.flp).
    body.extend(enc(99, 0))
    body.extend(enc(241, s_enc("Arrangement", True)))
    body.extend(enc(36, 0))

    max_track_idx = 16
    track_name_map: dict[int, str] = {}
    if track_names:
        for k_str, label in track_names.items():
            t_idx = int(k_str)
            if t_idx < 1 or t_idx > 500:
                raise ValueError(f"Playlist track index out of range: {t_idx}")
            track_name_map[t_idx] = str(label)
            if t_idx > max_track_idx:
                max_track_idx = t_idx

    if placements:
        expanded_clips = flp_writer._expand_placements(placements, ppq, beats_per_bar)
        clip_buf = bytearray()
        for c in expanded_clips:
            lane = c["track"]
            if lane > max_track_idx and lane <= 500:
                max_track_idx = lane
            if "channel" in c and "pattern" not in c:
                if not 0 <= c["channel"] < final_ch_count:
                    raise ValueError(
                        f"Placement references channel {c['channel']}, out of range for "
                        f"final_channel_count={final_ch_count}"
                    )
                clip_buf.extend(
                    flp_writer._build_channel_clip(
                        clip_stride,
                        500,
                        channel=c["channel"],
                        track=lane,
                        position_ticks=c["position_ticks"],
                        length_ticks=c["length_ticks"],
                        ppq=hdr_ppq,
                        muted=bool(c.get("muted", False)),
                    )
                )
            else:
                if c["pattern"] not in final_pat_ids:
                    raise ValueError(
                        f"Placement references pattern {c['pattern']}, which does not exist in "
                        f"final patterns {sorted(final_pat_ids)}"
                    )
                clip_buf.extend(
                    flp_writer._build_pattern_clip(
                        clip_stride,
                        500,
                        pattern=c["pattern"],
                        track=lane,
                        position_ticks=c["position_ticks"],
                        length_ticks=c["length_ticks"],
                        template=None,
                        muted=bool(c.get("muted", False)),
                    )
                )
        body.extend(enc(233, bytes(clip_buf)))
    else:
        body.extend(enc(233, b""))

    for t_idx in range(1, max_track_idx + 1):
        body.extend(enc(238, struct.pack("<I", t_idx) + _FL_TRACK_TAIL_66))
        if t_idx in track_name_map:
            body.extend(enc(239, s_enc(track_name_map[t_idx], True)))
        body.extend(enc(43, 0))

    expanded_markers = flp_writer._expand_markers(markers, ppq, beats_per_bar)
    if emit_bar0_ts_marker:
        has_bar0_ts = any(
            m["position_ticks"] == 0 and ("numerator" in m or "denominator" in m)
            for m in expanded_markers
        )
        if not has_bar0_ts:
            expanded_markers = [
                {"name": f"{ts_num}/{ts_den}", "position_ticks": 0, "numerator": ts_num, "denominator": ts_den},
                *expanded_markers,
            ]
    if expanded_markers:
        body.extend(flp_writer._build_marker_events(expanded_markers, unicode=True))

    body.extend(enc(242, _FL_ARR_242_DEFAULT))
    body.extend(enc(100, 0))
    body.extend(enc(29, 1))
    body.extend(enc(39, 1))
    body.extend(enc(40, 0))
    body.extend(enc(31, 0))
    body.extend(enc(38, 1))

    # 5. Mixer track definitions (Master + inserts + Current; optional spare bus headroom).
    insert_ceiling = 500 if dynamic else 125
    max_insert = max(16, min(insert_ceiling, used_insert + spare_inserts))
    total_mixer = max_insert + 2  # Master (0) + inserts (1..max_insert) + Current (max_insert + 1)
    body.extend(enc(103, total_mixer))
    for idx in range(total_mixer):
        is_master = idx == 0
        is_current = idx == total_mixer - 1
        body.extend(enc(42, 0))
        label = mixer_map.get(idx)
        if is_master and not label:
            label = "Master"
        if label:
            body.extend(enc(204, s_enc(label, True)))
        flags = 0x0C if (is_master or is_current) else 0x4C
        tp_idx = mixer_params.get(idx)
        if tp_idx is not None and tp_idx.get("mute") is True:
            flags &= ~_EV236_ENABLE_BIT
        body.extend(enc(236, struct.pack("<III", 0, flags, 0)))
        count = slot_counts.get(idx, patch_mine._LEGACY_MAX_SLOTS)
        if dynamic:
            body.extend(enc(_EV_SLOT_COUNT, count))
        if idx in chains:
            body.extend(_chain_slot_events(idx, chains[idx], count, unicode=True))
        else:
            for slot in range(count):
                body.extend(enc(98, slot))
        if not is_master and not is_current:
            body.extend(enc(235, b"\x01"))  # route insert to Master
        body.extend(enc(165, 3))
        body.extend(enc(166, 1))
        body.extend(enc(49, 0))
        body.extend(enc(154, -1))
        body.extend(enc(147, 0 if is_master else -1))

    merged225 = _merge_chain_ev225(b"", chains, slot_counts=slot_counts) if chains else b""
    track225 = _encode_mixer_track_ev225(mixer_params, target_version=target_version)
    merged225 = _merge_ev225_records_raw(merged225, track225)
    if merged225:
        body.extend(enc(225, merged225))  # FL_InitFxParams: one event after the last mixer track
    body.extend(enc(133, 158))
    body.extend(enc(243, _FL_TAIL_243_DEFAULT))
    body.extend(enc(47, 0))

    body_bytes = bytes(body)
    auto_links = _collect_automation_links(ch_specs, start_index=0)
    if auto_links:
        from . import flp_automation

        body_bytes = flp_automation.inject_automation_links(body_bytes, auto_links)
    if mixer_routes is not None:
        from . import flp_routing

        body_bytes = flp_routing.apply_mixer_routing(body_bytes, mixer_routes)

    header = b"FLhd" + struct.pack("<IHHH", 6, 0, len(ch_specs), hdr_ppq)
    return header + b"FLdt" + struct.pack("<I", len(body_bytes)) + body_bytes


def _patch_existing_flp_bytes(
    source_bytes: bytes,
    *,
    tempo: float | None = None,
    title: str | None = None,
    author: str | None = None,
    genre: str | None = None,
    channels: list[dict[str, Any]] | None = None,
    patterns: list[dict[str, Any]] | None = None,
    placements: list[dict[str, Any]] | None = None,
    markers: list[dict[str, Any]] | None = None,
    track_names: dict[str, str] | None = None,
    mixer_tracks: dict[str, Any] | None = None,
    replace_clips: bool = False,
    beats_per_bar: float = 4.0,
    mixer_chains: dict[str, Any] | None = None,
    mixer_routes: list[dict[str, Any]] | None = None,
    replace_patterns: list[dict[str, Any]] | None = None,
    time_signature: tuple[int, int] | None = None,
    auto_graft_factory: bool = True,
    warnings_out: list[str] | None = None,
) -> bytes:
    """Enrich an existing `.flp` binary while preserving all untouched FL chunks verbatim.

    `replace_patterns` rewrites existing patterns in place: each spec names a 1-based
    `index`, and its `notes` (when given) replace that pattern's `ev 224` notes and its
    `name` (when given) its `ev 193` name. Every other event of the pattern stays byte for
    byte. `time_signature` (`(num, den)`) rewrites the project-level `ev 17`/`ev 18`.
    """
    if tempo is not None and (not math.isfinite(tempo) or not 10.0 <= tempo <= 999.0):
        raise ValueError("tempo must be finite and between 10 and 999 BPM")
    inspected = flp_parser._inspect(source_bytes)
    src_hdr_ppq = int(inspected["ppq"])
    src_clock_scale = fl_clock_scale(source_bytes)
    quarter_ppq = max(1, int(round(src_hdr_ppq * src_clock_scale)))
    dst_hdr_ppq = src_hdr_ppq
    dst_clock_scale = src_clock_scale
    hdr_ts_override: tuple[int, int] | None = None
    bar0_ts_marker: dict[str, Any] | None = None
    if time_signature is not None:
        new_num, new_den = time_signature
        cand_ppq, hdr_n, hdr_d, new_scale, need_marker = _resolve_header_clock(
            quarter_ppq, new_num, new_den,
        )
        dst_hdr_ppq = cand_ppq
        dst_clock_scale = new_scale
        hdr_ts_override = (hdr_n, hdr_d)
        if need_marker:
            bar0_ts_marker = {
                "name": f"{new_num}/{new_den}",
                "position_ticks": 0,
                "numerator": new_num,
                "denominator": new_den,
            }

    version_str = inspected.get("fl_version") or ""
    version = tuple(int(v) for v in re.findall(r"\d+", version_str)[:3])
    unicode = version >= (11, 5)
    enc = flp_writer._encode_event
    s_enc = flp_writer._encode_string

    # Rescale pre-existing source ev 234 envelopes FIRST before appending newly constructed
    # destination-scaled automation envelopes (prevents double-scaling on meter changes).
    raw_source_body = bytes(source_bytes[22:])
    if hdr_ts_override is not None and abs(dst_clock_scale - src_clock_scale) > 1e-9:
        raw_source_body = _rescale_ev234_envelopes_in_body(
            raw_source_body, dst_clock_scale / src_clock_scale,
        )
    events = list(flp_parser._iter_raw_events(memoryview(raw_source_body)))
    existing_ch_count = (max((int(c["index"]) for c in inspected["channels"]), default=-1) + 1)
    existing_pat_ids = {int(p["index"]) for p in inspected["patterns"]}
    extra_channels = list(channels or [])
    final_ch_count = existing_ch_count + len(extra_channels)
    note_ch_limit = final_ch_count if final_ch_count > 0 else None
    extra_patterns = _normalize_pattern_specs(patterns, existing_indices=existing_pat_ids)
    replacements = _normalize_pattern_replacements(
        replace_patterns,
        existing_pat_ids,
        ppq=quarter_ppq,
        beats_per_bar=beats_per_bar,
        max_channel_count=note_ch_limit,
    )
    final_pat_ids = existing_pat_ids | {int(p["index"]) for p in extra_patterns}
    if placements:
        expanded_check = flp_writer._expand_placements(placements, quarter_ppq, beats_per_bar)
        for c in expanded_check:
            if "pattern" in c:
                if final_pat_ids and c["pattern"] not in final_pat_ids:
                    raise ValueError(
                        f"Placement references pattern {c['pattern']}, which does not exist in "
                        f"final patterns {sorted(final_pat_ids)}"
                    )
            elif note_ch_limit is not None and not 0 <= c["channel"] < note_ch_limit:
                raise ValueError(
                    f"Placement references channel {c['channel']}, out of range for "
                    f"final_channel_count={note_ch_limit}"
                )

    # Rebuild body: replace tempo/metadata if provided, insert new channels after last channel,
    # insert new patterns before arrangements/mixer.
    new_body = bytearray()
    wrote_tempo = False
    wrote_meta: set[int] = set()
    meta_values = {
        194: title,
        207: author,
        206: genre,
    }

    # Find insertion positions: right before first arrangement (key 99) or mixer (key 236/204).
    insert_before_idx = len(events)
    for i, (k, _, _) in enumerate(events):
        if k in (99, 236, 204):
            insert_before_idx = i
            break

    for i, (key, _raw, raw_event) in enumerate(events):
        if i == insert_before_idx:
            # Append new channels and new patterns cleanly before arrangements/mixer.
            for offset, ch in enumerate(extra_channels):
                new_body.extend(_encode_channel_events(
                    existing_ch_count + offset, ch, unicode=unicode,
                    beats_per_bar=beats_per_bar, clock_scale=dst_clock_scale,
                    target_version=version or None,
                    auto_graft_factory=auto_graft_factory,
                    warnings_out=warnings_out,
                ))
            for pat in extra_patterns:
                new_body.extend(_encode_pattern_events(
                    pat, ppq=quarter_ppq, beats_per_bar=beats_per_bar, unicode=unicode,
                    max_channel_count=note_ch_limit,
                ))

        if key == 156 and tempo is not None:
            new_body.extend(enc(156, int(round(tempo * 1000.0))))
            wrote_tempo = True
            continue
        if key == 9 and placements:  # song mode; 10 (show the Song info window) stays as it was
            new_body.extend(enc(key, 1))
            continue
        if key in meta_values and meta_values[key] is not None:
            new_body.extend(enc(key, s_enc(str(meta_values[key]), unicode)))
            wrote_meta.add(key)
            continue
        new_body.extend(bytes(raw_event))

    if insert_before_idx == len(events):
        for offset, ch in enumerate(extra_channels):
            new_body.extend(_encode_channel_events(
                existing_ch_count + offset, ch, unicode=unicode,
                beats_per_bar=beats_per_bar, clock_scale=dst_clock_scale,
                target_version=version or None,
                auto_graft_factory=auto_graft_factory,
                warnings_out=warnings_out,
            ))
        for pat in extra_patterns:
            new_body.extend(_encode_pattern_events(
                pat, ppq=quarter_ppq, beats_per_bar=beats_per_bar, unicode=unicode,
                max_channel_count=note_ch_limit,
            ))

    # Prepend tempo/meta right after version event if they weren't already present.
    prefix_extra = bytearray()
    if tempo is not None and not wrote_tempo:
        prefix_extra.extend(enc(156, int(round(tempo * 1000.0))))
    for mkey, mval in meta_values.items():
        if mval is not None and mkey not in wrote_meta:
            prefix_extra.extend(enc(mkey, s_enc(str(mval), unicode)))
    if prefix_extra:
        # Place right after the first FL_Version (199) event if present.
        re_events = list(flp_parser._iter_raw_events(memoryview(new_body)))
        patched = bytearray()
        injected = False
        for k, _, raw_ev in re_events:
            patched.extend(bytes(raw_ev))
            if k == 199 and not injected:
                patched.extend(prefix_extra)
                injected = True
        if not injected:
            patched = prefix_extra + patched
        new_body = patched

    for index, notes_payload, name in replacements:
        new_body = bytearray(flp_writer._replace_pattern_body(
            bytes(new_body), pattern=index, note_payload=notes_payload, name=name, unicode=unicode,
        ))
    if hdr_ts_override is not None:
        new_body = bytearray(_set_time_signature_events(bytes(new_body), *hdr_ts_override))
        assert time_signature is not None
        reconciled_body, updated_bar0 = _reconcile_bar0_time_sig_markers(
            bytes(new_body),
            time_signature[0],
            time_signature[1],
            need_marker=(bar0_ts_marker is not None),
            unicode=unicode,
        )
        new_body = bytearray(reconciled_body)
        if updated_bar0:
            bar0_ts_marker = None

    chains = _resolve_mixer_chains(mixer_chains, target_version=version or None)
    if chains:
        new_body = bytearray(_apply_mixer_chains(
            bytes(new_body), chains, unicode=unicode, target_version=version or None,
        ))
    mt_names, mt_params = _parse_mixer_tracks_spec(mixer_tracks)
    if mt_names:
        new_body = bytearray(_apply_mixer_track_names(bytes(new_body), mt_names, unicode=unicode))
    mt_mutes = {idx: bool(tp["mute"]) for idx, tp in mt_params.items() if "mute" in tp}
    if mt_mutes:
        new_body = bytearray(_apply_mixer_track_mutes(bytes(new_body), mt_mutes))
    if mt_params:
        ev_list = list(flp_parser._iter_raw_events(memoryview(bytes(new_body))))
        track_count = sum(1 for k, _, _ in ev_list if k == 236)
        if track_count:
            for mt_idx in mt_params:
                if mt_idx < 0 or mt_idx >= track_count:
                    raise ValueError(
                        f"mixer_tracks index {mt_idx} out of range (project has {track_count} mixer tracks)"
                    )
                if track_count >= 3 and mt_idx == track_count - 1:
                    raise ValueError(
                        f"mixer_tracks index {mt_idx} targets FL Studio's hidden Current track; "
                        f"choose 0..{track_count - 2}"
                    )
        extra_225 = _encode_mixer_track_ev225(mt_params, target_version=version or None)
        if extra_225:
            ev225_idx = next((i for i, (k, _, _) in enumerate(ev_list) if k == 225), None)
            if ev225_idx is not None:
                merged_225 = _merge_ev225_records_raw(bytes(ev_list[ev225_idx][1]), extra_225)
                patched_body = bytearray()
                for i, (_, _, raw_ev) in enumerate(ev_list):
                    patched_body.extend(enc(225, merged_225) if i == ev225_idx else bytes(raw_ev))
                new_body = patched_body
            else:
                tail_pos = next((i for i, (k, _, _) in enumerate(ev_list) if k in (133, 243, 47)), len(ev_list))
                patched_body = bytearray()
                for i, (_, _, raw_ev) in enumerate(ev_list):
                    if i == tail_pos:
                        patched_body.extend(enc(225, extra_225))
                    patched_body.extend(bytes(raw_ev))
                if tail_pos == len(ev_list):
                    patched_body.extend(enc(225, extra_225))
                new_body = patched_body

    body_bytes = bytes(new_body)
    auto_links = _collect_automation_links(extra_channels, start_index=existing_ch_count)
    if auto_links:
        from . import flp_automation

        body_bytes = flp_automation.inject_automation_links(
            body_bytes, auto_links, target_version=version or None,
        )
    if mixer_routes is not None:
        from . import flp_routing

        body_bytes = flp_routing.apply_mixer_routing(
            body_bytes, mixer_routes, target_version=version or None,
        )

    total_ch = existing_ch_count + len(extra_channels)
    size, fmt, _old_cnt, _old_ppq = struct.unpack_from("<IHHH", source_bytes, 4)
    rebuilt = (
        b"FLhd" + struct.pack("<IHHH", size, fmt, total_ch, dst_hdr_ppq)
        + b"FLdt" + struct.pack("<I", len(body_bytes)) + body_bytes
    )

    eff_markers = list(markers or [])
    if bar0_ts_marker is not None:
        eff_markers = [bar0_ts_marker, *eff_markers]

    # Apply arrangement placements / markers / track names via proven `flp_writer` engine if requested.
    if placements or eff_markers or track_names or replace_clips:
        with tempfile.TemporaryDirectory(prefix="flmcp-flp-build-") as td:
            tmp_in = Path(td) / "stage.flp"
            tmp_out = Path(td) / "arranged.flp"
            tmp_in.write_bytes(rebuilt)
            arr_res = flp_writer.arrange_flp(
                tmp_in,
                tmp_out,
                placements=placements,
                markers=eff_markers or None,
                track_names=track_names,
                beats_per_bar=beats_per_bar * dst_clock_scale,
                replace_clips=replace_clips,
                overwrite=True,
                dry_run=False,
            )
            if not arr_res.get("ok"):
                raise ValueError(arr_res.get("error") or "Arrangement patching failed")
            rebuilt = tmp_out.read_bytes()

    return rebuilt


def _normalize_pattern_replacements(
    replace_patterns: list[dict[str, Any]] | None,
    existing: set[int],
    *,
    ppq: int,
    beats_per_bar: float,
    max_channel_count: int | None = None,
) -> list[tuple[int, bytes | None, str | None]]:
    """`[(index, ev224 payload or None, name or None)]` for `replace_patterns`, validated."""
    out: list[tuple[int, bytes | None, str | None]] = []
    seen: set[int] = set()
    for i, spec in enumerate(replace_patterns or []):
        if not isinstance(spec, dict):
            raise ValueError(f"replace_patterns[{i}] must be an object")
        index = spec.get("index")
        if isinstance(index, bool) or not isinstance(index, int) or not 1 <= index <= 999:
            raise ValueError(f"replace_patterns[{i}].index must be an integer 1..999")
        if index not in existing:
            raise ValueError(f"replace_patterns[{i}]: pattern {index} does not exist; add it with `patterns`")
        if index in seen:
            raise ValueError(f"replace_patterns[{i}]: pattern {index} is replaced twice")
        seen.add(index)
        notes = spec.get("notes")
        name = spec.get("name")
        if notes is None and name is None:
            raise ValueError(f"replace_patterns[{i}] needs `notes` and/or `name`")
        if notes is not None and not isinstance(notes, list):
            raise ValueError(f"replace_patterns[{i}].notes must be a list (empty clears the pattern)")
        if name is not None and (not isinstance(name, str) or not name.strip()):
            raise ValueError(f"replace_patterns[{i}].name must be a non-empty string")
        payload = None if notes is None else encode_note_records(
            notes,
            ppq=ppq,
            beats_per_bar=beats_per_bar,
            where=f"Pattern {index}",
            max_channel_count=max_channel_count,
        )
        out.append((index, payload, name))
    return out


def verified_summary(verified: dict[str, Any]) -> dict[str, Any]:
    """The `verified` block of a build result, from a `flp_parser._inspect` result."""
    total_notes = sum(int(p.get("note_count", 0)) for p in verified["patterns"])
    arr0 = verified["arrangements"][0] if verified["arrangements"] else {"clips": [], "markers": [], "tracks": []}
    return {
        "fl_version": verified["fl_version"],
        "ppq": verified["ppq"],
        "tempo": verified["tempo"],
        "title": verified["title"],
        "channel_count": len(verified["channels"]),
        "pattern_count": len(verified["patterns"]),
        "note_count": total_notes,
        "clip_count": len(arr0["clips"]),
        "marker_count": len(arr0["markers"]),
        "mixer_track_count": len(verified["mixer_tracks"]),
        "warnings": verified["warnings"],
    }


def build_flp(
    output_path: str | Path,
    *,
    source_path: str | Path | None = None,
    tempo: float | None = None,
    ppq: int = _DEFAULT_PPQ,
    title: str | None = None,
    author: str | None = None,
    genre: str | None = None,
    channels: list[dict[str, Any]] | None = None,
    patterns: list[dict[str, Any]] | None = None,
    sections: list[dict[str, Any]] | None = None,
    placements: list[dict[str, Any]] | None = None,
    markers: list[dict[str, Any]] | None = None,
    track_names: dict[str, str] | None = None,
    mixer_tracks: dict[str, Any] | None = None,
    beats_per_bar: float | None = None,
    replace_clips: bool = False,
    overwrite: bool = False,
    dry_run: bool = True,
    mixer_chains: dict[str, Any] | None = None,
    mixer_routes: list[dict[str, Any]] | None = None,
    time_sig_num: int | None = None,
    time_sig_den: int | None = None,
    replace_patterns: list[dict[str, Any]] | None = None,
    auto_graft_factory: bool = True,
    spare_mixer_inserts: int = 0,
) -> dict[str, Any]:
    """Build a new `.flp` from scratch or enrich an existing `.flp` copy-on-write.

    Channel specs may graft a Patch Mine plugin state (`patch_path` to a generator
    `.fst`/`.flp`, optional `patch_channel_index` and `allow_newer`, or a pre-extracted
    `patch_graft`) or be `kind="automation_clip"` with envelope `points` and optional
    parameter link `target` (plus optional `formula` string, encoded as `ev 227`/`ev 230`).
    When `auto_graft_factory=True` (default), bare `kind="generator"` specs with a
    `plugin` name automatically graft an installed FL Studio factory `.fst` state (if
    found) while preserving the caller's `name`, `color`, and `mixer_track`; if no
    factory `.fst` is available, the legacy bare `ev 201` block is written and a
    warning is appended to `warnings`.
    Sampler channels take an `envelope` (`{attack_ms, hold_ms, decay_ms, sustain, release_ms}`):
    with one the note length gates the sound, without one FL plays the whole sample.
    `mixer_chains` maps 0-based mixer track indices (0 = Master) to a mixer `.fst`/`.flp`
    path, an `extract_mixer_chain_graft` result or a list of `{plugin, params}` effects in
    real units (`fx_states.build_chain`); those tracks get the grafted FX slots
    and their `ev 225` parameters. Slots 10..24 require FL Studio 2026.2+ and
    select that format for fresh builds. Earlier projects retain ten slots.
    `mixer_routes` applies offline mixer bus/send/sidechain routing edits via
    `flp_routing.apply_mixer_routing`: each entry is
    `{"src": int, "dst": int, "enabled": bool, "level": float | None, "sidechain": bool}`.

    `time_sig_num`/`time_sig_den` set the project time signature (FL's `ev 17`/`ev 18`);
    without them a fresh project derives it from `beats_per_bar` (3.5 → 7/8). Passing
    `beats_per_bar=None` takes the bar length from the signature (4/4 when neither is
    given). An enriched copy keeps its own signature unless one is passed.
    `replace_patterns` (enrich only) rewrites existing patterns' notes and/or names:
    `[{"index": 1-based, "notes": [...], "name": "..."}]`.
    """
    explicit_sig = time_sig_num is not None or time_sig_den is not None
    raw_beats_per_bar = beats_per_bar
    beats_per_bar, ts_num, ts_den = resolve_time_signature(beats_per_bar, time_sig_num, time_sig_den)
    out_file = Path(output_path).expanduser().resolve()
    if out_file.suffix.lower() != ".flp":
        raise ValueError("output_path must end with .flp")

    src_file: Path | None = None
    if source_path is not None:
        src_file = Path(source_path).expanduser().resolve()
        if not src_file.is_file():
            raise ValueError(f"source_path not found: {src_file}")
        if _paths_refer_to_same_file(src_file, out_file):
            raise ValueError("Refusing to overwrite source_path in place; choose a distinct output_path")

    if out_file.exists() and not overwrite and not dry_run:
        raise FileExistsError(f"output_path already exists: {out_file} (pass overwrite=True to replace)")
    if out_file.exists() and overwrite and not dry_run and is_file_read_only(out_file):
        raise PermissionError(read_only_hint(out_file))

    src_info: dict[str, Any] | None = None
    src_bytes: bytes | None = None
    existing_pat_ids: set[int] = set()
    if src_file is not None:
        src_bytes = _read_flp_bytes(src_file)
        src_info = flp_parser._inspect(src_bytes)
        if src_info.get("ok"):
            existing_pat_ids = {
                int(p["index"])
                for p in (src_info.get("patterns") or ())
                if isinstance(p, dict) and isinstance(p.get("index"), int)
            }
            if raw_beats_per_bar is None and not explicit_sig:
                beats_per_bar = derive_beats_per_bar(src_info, default=4.0)
    norm_patterns = _normalize_pattern_specs(patterns, existing_indices=existing_pat_ids) if patterns else []

    all_placements = list(placements or [])
    all_markers = list(markers or [])
    if sections:
        sec_patterns: list[dict[str, Any]] = list(norm_patterns)
        sec_ppq = ppq
        if src_info is not None and src_info.get("ok") and src_bytes is not None:
            sec_ppq = max(1, int(round(effective_quarter_ppq(src_bytes))))
            seen_p = {int(p["index"]) for p in sec_patterns if isinstance(p, dict) and isinstance(p.get("index"), int)}
            for existing_p in src_info.get("patterns") or ():
                if int(existing_p["index"]) not in seen_p:
                    sec_patterns.append(existing_p)
        sec_clips, sec_markers = _expand_sections(
            sections,
            patterns=sec_patterns,
            ppq=sec_ppq,
            beats_per_bar=beats_per_bar,
        )
        all_placements.extend(sec_clips)
        all_markers.extend(sec_markers)

    build_warnings: list[str] = []
    if src_file is not None and src_bytes is not None:
        built = _patch_existing_flp_bytes(
            src_bytes,
            tempo=tempo,
            title=title,
            author=author,
            genre=genre,
            channels=channels,
            patterns=norm_patterns if patterns is not None else None,
            placements=all_placements,
            markers=all_markers,
            track_names=track_names,
            mixer_tracks=mixer_tracks,
            replace_clips=replace_clips,
            beats_per_bar=beats_per_bar,
            mixer_chains=mixer_chains,
            mixer_routes=mixer_routes,
            replace_patterns=replace_patterns,
            time_signature=(ts_num, ts_den) if explicit_sig else None,
            auto_graft_factory=auto_graft_factory,
            warnings_out=build_warnings,
        )
    else:
        if replace_patterns:
            raise ValueError("replace_patterns needs a source_path; use `patterns` for a new project")
        built = _build_fresh_flp_bytes(
            tempo=128.0 if tempo is None else float(tempo),
            ppq=ppq,
            title=title,
            author=author,
            genre=genre,
            channels=list(channels or []),
            patterns=norm_patterns,
            placements=all_placements,
            markers=all_markers,
            track_names=track_names,
            mixer_tracks=mixer_tracks,
            beats_per_bar=beats_per_bar,
            mixer_chains=mixer_chains,
            mixer_routes=mixer_routes,
            time_sig_num=ts_num,
            time_sig_den=ts_den,
            auto_graft_factory=auto_graft_factory,
            spare_mixer_inserts=spare_mixer_inserts,
            warnings_out=build_warnings,
        )

    # Mandatory round-trip parse verification before writing any bytes to disk.
    verified = flp_parser._inspect(built)
    if not verified.get("ok"):
        raise ValueError(f"Round-trip FLP verification failed: {verified.get('error')}")
    if verified.get("warnings"):
        raise ValueError(f"Round-trip FLP verification warnings: {verified['warnings']}")
    from . import flp_automation, flp_routing

    decoded_links = flp_automation.decode_automation_links(built)
    decoded_routing = flp_routing.decode_mixer_routing(built)
    summary = verified_summary(verified)
    summary["automation_link_count"] = len(decoded_links)
    summary["mixer_route_count"] = len(decoded_routing["routes"])

    if not dry_run:
        _atomic_write(out_file, built, overwrite=overwrite)

    return {
        "ok": True,
        "dry_run": dry_run,
        "mode": "enrich_copy" if src_file is not None else "compile_new",
        "source_path": str(src_file) if src_file is not None else None,
        "output_path": str(out_file),
        "bytes": len(built),
        "verified": summary,
        "warnings": build_warnings,
        "hint": (
            "Preview verified via round-trip parse. Re-run with dry_run=False to write the `.flp`, "
            "then open it in FL Studio or render offline with `project_render`."
            if dry_run
            else "Saved and verified `.flp`. Open it in FL Studio or bounce audio offline via `project_render`."
        ),
    }


# ---------------------------------------------------------------------------
# 1-Call Beat Sketch Compiler (`sketch_beat_flp`)
# ---------------------------------------------------------------------------

SKETCH_STYLES: tuple[str, ...] = (
    "dark_trap",
    "uk_drill",
    "trap",
    "boom_bap",
    "house",
    "dnb",
    "lofi",
    "amapiano",
    "afrobeats",
    "uk_garage",
    "melodic_techno",
    "rnb_neosoul",
    "phonk",
)
BEAT_SKETCH_STYLES: tuple[str, ...] = SKETCH_STYLES

_SKETCH_STYLE_ALIASES: dict[str, str] = {
    "darktrap": "dark_trap",
    "dark": "dark_trap",
    "drill": "uk_drill",
    "ukdrill": "uk_drill",
    "boombap": "boom_bap",
    "hip_hop": "boom_bap",
    "hiphop": "boom_bap",
    "drum_and_bass": "dnb",
    "drum_n_bass": "dnb",
    "drum_&_bass": "dnb",
    "jungle": "dnb",
    "deep_house": "house",
    "tech_house": "house",
    "lo_fi": "lofi",
    "lofi_hip_hop": "lofi",
    "lo_fi_hip_hop": "lofi",
    "chillhop": "lofi",
    "chill_hop": "lofi",
    "study_beats": "lofi",
    # Studio Beat Sketch 2.5 modern genres
    "ama_piano": "amapiano",
    "piano_house": "amapiano",
    "sa_house": "amapiano",
    "afrobeat": "afrobeats",
    "afro_beats": "afrobeats",
    "afro": "afrobeats",
    "afropop": "afrobeats",
    "afro_pop": "afrobeats",
    "ukg": "uk_garage",
    "2step": "uk_garage",
    "2_step": "uk_garage",
    "two_step": "uk_garage",
    "garage": "uk_garage",
    "ukgarage": "uk_garage",
    "speed_garage": "uk_garage",
    "afterlife": "melodic_techno",
    "acid_techno": "melodic_techno",
    "techno": "melodic_techno",
    "melodictechno": "melodic_techno",
    "melodic_house": "melodic_techno",
    "neosoul": "rnb_neosoul",
    "neo_soul": "rnb_neosoul",
    "rnb": "rnb_neosoul",
    "r_n_b": "rnb_neosoul",
    "r_and_b": "rnb_neosoul",
    "r&b": "rnb_neosoul",
    "r_&_b": "rnb_neosoul",
    "soul": "rnb_neosoul",
    "drift_phonk": "phonk",
    "driftphonk": "phonk",
    "memphis": "phonk",
    "memphis_phonk": "phonk",
    "cowbell_phonk": "phonk",
}


def resolve_sketch_style(style: str | None) -> str:
    """Resolve a beat sketch style name or alias into a canonical entry in `SKETCH_STYLES`."""
    style_norm = str(style or "dark_trap").strip().lower().replace("-", "_").replace(" ", "_")
    style_key = _SKETCH_STYLE_ALIASES.get(style_norm, style_norm)
    if style_key not in _SKETCH_BLUEPRINTS:
        raise ValueError(
            f"Unknown sketch style {style!r}. Choose one of the {len(SKETCH_STYLES)} canonical styles: "
            f"{', '.join(SKETCH_STYLES)}. Retry with a canonical style name."
        )
    return style_key

_SKETCH_BLUEPRINTS: dict[str, dict[str, Any]] = {
    "dark_trap": {
        "label": "Dark Trap",
        "bpm": 144.0,
        "chords": (0, 5, 3, 4),
        "seventh": False,
        "pad_name": "Dark Pad",
        "pad_role": ("pad", "dark"),
        "pad_plugins": ("Sytrus",),
        "pad_prefer": ("dark woods", "dark heaven", "alone in the dark", "dark", "atmosphere", "pad"),
        "pad_avoid": ("pathetic",),
        "lead_name": "Bell Motif",
        "lead_role": ("bell", "dark"),
        "lead_plugins": ("Sytrus",),
        "lead_prefer": ("dream bell", "glass", "bellarina", "bell"),
        "lead_avoid": ("tacobell",),
        "mixer_overrides": {
            "1": {"volume_db": -8.4},
            "2": {"volume_db": -6.6},
            "3": {"volume_db": -7.6},
            "6": {"volume_db": -7.2},
            "7": {"volume_db": -6.2},
            "8": {"volume_db": -7.2},
        },
        "kit": {
            "kick": ("kick", {"style": "trap", "pitch_hz": 48.0, "punch": 0.85, "duration_sec": 0.42}),
            "snare": ("snare", {"style": "trap", "tone_hz": 175.0, "snap": 0.78, "duration_sec": 0.25}),
            "clap": ("clap", {"duration_sec": 0.24, "spread_ms": 11.0, "brightness": 0.65}),
            "hihat_closed": ("hihat", {"brightness": 0.65, "duration_sec": 0.055}),
            "hihat_open": ("open_hat", {"brightness": 0.6, "duration_sec": 0.42}),
            "808": ("808", {"duration_sec": 1.6, "punch": 0.72, "grit": 0.45, "decay_ms": 1150.0, "glide_semitones": 0.0}),
        },
        "kick_steps": [(0, 1.0), (3, 0.78), (10, 0.92)],
        "kick_steps_b": [(0, 1.0), (6, 0.72), (10, 0.92), (14, 0.75)],
        "snare_steps": [(8, 0.96)],
        "snare_steps_b": [(8, 0.96)],
        "clap_steps": [(8, 0.76)],
        "clap_steps_b": [(8, 0.76)],
        # 2-bar hat phrasing with real 1/24 triplet rolls + C5(60)->B4(59)->A#4(58)->G4(55) pitch drops.
        "hat_steps": [
            (0.0, 0.82, 60), (2.0, 0.56, 60), (4.0, 0.76, 60), (6.0, 0.54, 60),
            (8.0, 0.84, 60), (10.0, 0.56, 60),
            (12.0, 0.78, 60), (12.0 + 2.0 / 3.0, 0.64, 59), (12.0 + 4.0 / 3.0, 0.58, 58),
            (14.0, 0.72, 60), (15.0, 0.56, 59),
        ],
        "hat_steps_b": [
            (0.0, 0.82, 60), (2.0, 0.54, 60), (4.0, 0.76, 60),
            (6.0, 0.68, 60), (6.0 + 2.0 / 3.0, 0.58, 59), (6.0 + 4.0 / 3.0, 0.52, 58),
            (8.0, 0.84, 60), (10.0, 0.56, 60), (12.0, 0.78, 60),
            (14.0, 0.72, 59), (14.0 + 2.0 / 3.0, 0.64, 58), (14.0 + 4.0 / 3.0, 0.58, 55),
        ],
        "ohat_steps": [(6, 0.62)],
        "motif_grid_a": [(0.0, 2, 0.18), (3.0, 4, 0.18), (6.0, 3, 0.16), (10.0, 2, 0.22), (14.0, 0, 0.12)],
        "motif_grid_b": [(0.0, 4, 0.18), (4.0, 5, 0.16), (8.0, 4, 0.18), (11.0, 2, 0.18), (14.0, 0, 0.12)],
        "slide_808": True,
        "sidechain_auto": False,
    },
    "uk_drill": {
        "label": "UK Drill",
        "bpm": 142.0,
        "chords": (0, 5, 4, 0),
        "seventh": False,
        "pad_name": "Dark Piano Pad",
        "pad_role": ("pad", "dark"),
        "pad_plugins": ("FL Keys", "Sytrus"),
        "pad_prefer": ("dark piano", "grand piano", "dark woods", "dark", "piano"),
        "pad_avoid": ("dance piano", "broken piano", "school piano", "pathetic"),
        "lead_name": "Drill Pluck",
        "lead_role": ("pluck", "dark"),
        "lead_plugins": ("Sytrus",),
        "lead_prefer": ("pluck future", "smooth", "dream bell", "pluck calido", "pluck", "bell"),
        "lead_avoid": ("harpsichord", "another fat saw", "atari", "animals", "arpa", "tacobell"),
        "mixer_overrides": {
            "1": {"volume_db": -8.2},
            "2": {"volume_db": -6.4},
            "6": {"volume_db": -7.0},
            "7": {"volume_db": -6.4},
            "8": {"volume_db": -7.4},
        },
        "kit": {
            "kick": ("kick", {"style": "trap", "pitch_hz": 50.0, "punch": 0.9, "duration_sec": 0.36}),
            "snare": ("snare", {"style": "trap", "tone_hz": 205.0, "snap": 0.85, "duration_sec": 0.22}),
            "clap": ("clap", {"duration_sec": 0.22, "spread_ms": 9.0, "brightness": 0.72}),
            "hihat_closed": ("hihat", {"brightness": 0.75, "duration_sec": 0.05}),
            "hihat_open": ("open_hat", {"brightness": 0.7, "duration_sec": 0.35}),
            "808": ("808", {"duration_sec": 1.8, "punch": 0.7, "grit": 0.52, "decay_ms": 1300.0, "glide_semitones": 0.0}),
        },
        "kick_steps": [(0, 1.0), (10, 0.88)],
        "kick_steps_b": [(0, 1.0), (6, 0.78), (11, 0.86)],
        "snare_steps": [(8, 0.98)],
        "snare_steps_b": [(12, 0.98)],
        "clap_steps": [(8, 0.65)],
        "clap_steps_b": [(12, 0.65)],
        # Signature skippy UK Drill 2-bar hats with 1/24 triplet rolls + C5->B4->A#4->G4 pitch drops.
        "hat_steps": [
            (0.0, 0.84, 60), (3.0, 0.68, 60), (6.0, 0.74, 60), (8.0, 0.82, 60), (11.0, 0.68, 60),
            (12.0, 0.70, 60), (12.0 + 2.0 / 3.0, 0.60, 59), (12.0 + 4.0 / 3.0, 0.54, 58),
            (14.0, 0.74, 60),
        ],
        "hat_steps_b": [
            (0.0, 0.84, 60), (3.0, 0.68, 60), (6.0, 0.74, 60), (8.0, 0.82, 60),
            (9.0 + 1.0 / 3.0, 0.54, 59), (10.0, 0.64, 60), (11.0, 0.68, 60),
            (14.0, 0.74, 59), (14.0 + 2.0 / 3.0, 0.64, 58), (14.0 + 4.0 / 3.0, 0.58, 55),
        ],
        "ohat_steps": [(10, 0.58)],
        # Sparse, haunting drill counter-melody with breathing room.
        "motif_grid_a": [(0.0, 0, 0.28), (6.0, 2, 0.22), (11.0, 4, 0.22)],
        "motif_grid_b": [(0.0, 4, 0.28), (6.0, 2, 0.20), (12.0, 1, 0.16), (14.0, 0, 0.12)],
        "slide_808": True,
        "sidechain_auto": False,
    },
    "trap": {
        "label": "Trap",
        "bpm": 140.0,
        "chords": (0, 5, 2, 6),
        "seventh": False,
        "pad_name": "Warm Pad",
        "pad_role": ("pad", "warm"),
        "pad_plugins": ("Sytrus",),
        "pad_prefer": ("warm", "classic pad", "atmosphere", "pad"),
        "pad_avoid": ("pathetic",),
        "lead_name": "Trap Pluck",
        "lead_role": ("pluck", "bright"),
        "lead_plugins": ("Sytrus",),
        "lead_prefer": ("pluck future", "pluck calido", "smooth", "dream bell", "pluck", "bell"),
        "lead_avoid": ("harpsichord", "another fat saw", "atari", "animals", "arpa", "tacobell"),
        "mixer_overrides": {
            "1": {"volume_db": -8.4},
            "2": {"volume_db": -6.4},
            "6": {"volume_db": -7.0},
            "7": {"volume_db": -6.4},
            "8": {"volume_db": -7.4},
        },
        "kit": {
            "kick": ("kick", {"style": "trap", "pitch_hz": 52.0, "punch": 0.85, "duration_sec": 0.38}),
            "snare": ("snare", {"style": "trap", "tone_hz": 195.0, "snap": 0.8, "duration_sec": 0.24}),
            "clap": ("clap", {"duration_sec": 0.22, "spread_ms": 11.0, "brightness": 0.75}),
            "hihat_closed": ("hihat", {"brightness": 0.8, "duration_sec": 0.055}),
            "hihat_open": ("open_hat", {"brightness": 0.75, "duration_sec": 0.4}),
            "808": ("808", {"duration_sec": 1.5, "punch": 0.75, "grit": 0.35, "decay_ms": 1050.0, "glide_semitones": 0.0}),
        },
        "kick_steps": [(0, 1.0), (7, 0.82), (10, 0.92)],
        "kick_steps_b": [(0, 1.0), (7, 0.80), (10, 0.90), (13, 0.72)],
        "snare_steps": [(8, 0.95)],
        "snare_steps_b": [(8, 0.95)],
        "clap_steps": [(8, 0.82)],
        "clap_steps_b": [(8, 0.82)],
        "hat_steps": [(0, 0.85), (2, 0.6), (4, 0.78), (6, 0.58), (8, 0.85), (10, 0.6), (12, 0.78),
                      (14, 0.62), (14.5, 0.52), (15, 0.62), (15.5, 0.68)],
        "ohat_steps": [(6, 0.62)],
        "motif_grid_a": [(0.0, 0, 0.16), (2.0, 2, 0.14), (6.0, 4, 0.18), (8.0, 2, 0.16), (12.0, 4, 0.18), (14.0, 2, 0.12)],
        "motif_grid_b": [(0.0, 4, 0.16), (3.0, 5, 0.14), (6.0, 4, 0.16), (10.0, 2, 0.18), (14.0, 0, 0.12)],
        "slide_808": True,
        "sidechain_auto": False,
    },
    "boom_bap": {
        "label": "Boom Bap",
        "bpm": 92.0,
        "chords": (0, 3, 5, 4),
        "seventh": True,
        "pad_name": "Rhodes Keys",
        "pad_role": ("keys", "warm"),
        "pad_plugins": ("Sytrus", "FL Keys"),
        "pad_prefer": ("rhodes", "soft e piano", "chorus ep", "epiano", "piano", "warm"),
        "pad_avoid": ("organ", "harpsichord", "another fat saw", "dance piano", "broken piano"),
        "lead_name": "Soul Lead",
        "lead_role": ("keys", "warm"),
        "lead_plugins": ("Sytrus",),
        "lead_prefer": ("lead rhodes", "dream ep", "lounge e.piano", "soft e piano", "rhodes", "smooth", "ep"),
        "lead_avoid": ("another fat saw", "harpsichord", "supersaw", "wobble", "cat lead", "arcade", "brass", "acid", "drum", "bass"),
        # Keep Kick & Bass anchored with clean real-FL64 headroom (0 dBTP clipping).
        "mixer_overrides": {"6": {"volume_db": -4.8}, "8": {"volume_db": -12.0}},
        "kit": {
            "kick": ("kick", {"style": "boom_bap", "pitch_hz": 58.0, "punch": 0.75, "duration_sec": 0.3}),
            "snare": ("snare", {"style": "boom_bap", "tone_hz": 185.0, "snap": 0.68, "duration_sec": 0.25}),
            "clap": ("clap", {"duration_sec": 0.2, "spread_ms": 13.0, "brightness": 0.55}),
            "hihat_closed": ("hihat", {"brightness": 0.55, "duration_sec": 0.065}),
            "hihat_open": ("open_hat", {"brightness": 0.52, "duration_sec": 0.34}),
            "808": ("808", {"duration_sec": 0.9, "punch": 0.55, "grit": 0.22, "decay_ms": 580.0, "glide_semitones": 0.0}),
        },
        "kick_steps": [(0, 1.0), (7.15, 0.74), (10, 0.88)],
        "kick_steps_b": [(0, 1.0), (3.15, 0.62), (7.15, 0.76), (10, 0.88)],
        "snare_steps": [(4, 0.96), (12, 0.96)],
        "snare_steps_b": [(4, 0.96), (12, 0.96), (15.15, 0.52)],
        "clap_steps": [(12, 0.52)],
        "clap_steps_b": [(12, 0.52)],
        "hat_steps": [(0, 0.78), (2.1, 0.58), (4, 0.74), (6.1, 0.58), (8, 0.78), (10.1, 0.58), (12, 0.74), (14.1, 0.58)],
        "ohat_steps": [(14.1, 0.55)],
        # Swung soulful Rhodes/lead phrasing matching Boom Bap's swung offbeats.
        "motif_grid_a": [(0.0, 2, 0.22), (3.15, 4, 0.18), (7.15, 6, 0.20), (10.0, 4, 0.22), (14.15, 2, 0.12)],
        "motif_grid_b": [(0.0, 4, 0.22), (4.0, 2, 0.18), (7.15, 4, 0.18), (11.15, 2, 0.18), (14.15, 0, 0.12)],
        "slide_808": False,
        "sidechain_auto": False,
    },
    "lofi": {
        "label": "Lo-Fi",
        "bpm": 82.0,
        "chords": (0, 3, 5, 4),
        "seventh": True,
        "ninth": True,
        "pad_name": "Dusty Rhodes",
        "pad_role": ("keys", "warm"),
        "pad_plugins": ("Sytrus", "FL Keys"),
        "pad_prefer": ("rhodes", "chorus ep", "soft e piano", "epiano", "piano", "warm"),
        "pad_avoid": ("organ", "harpsichord", "another fat saw", "supersaw", "dance piano", "broken piano"),
        "lead_name": "Lofi Bell",
        "lead_role": ("bell", "warm"),
        "lead_plugins": ("Sytrus",),
        "lead_prefer": ("dream ep", "lounge e.piano", "dream bell", "smooth", "rhodes", "ep", "bell"),
        "lead_avoid": ("another fat saw", "harpsichord", "supersaw", "wobble", "cat lead", "arcade", "tacobell"),
        "bass_name": "Lofi Sub 808",
        "mixer_overrides": {"1": {"volume_db": -8.0}, "6": {"volume_db": -5.8}, "7": {"volume_db": -6.2}, "8": {"volume_db": -8.0}},
        "kit": {
            "kick": ("kick", {"style": "boom_bap", "pitch_hz": 55.0, "punch": 0.62, "duration_sec": 0.34}),
            "snare": ("snare", {"style": "boom_bap", "tone_hz": 175.0, "snap": 0.55, "duration_sec": 0.24}),
            "clap": ("clap", {"duration_sec": 0.20, "spread_ms": 15.0, "brightness": 0.45}),
            "hihat_closed": ("hihat", {"brightness": 0.42, "duration_sec": 0.07}),
            "hihat_open": ("open_hat", {"brightness": 0.40, "duration_sec": 0.36}),
            "808": ("808", {"duration_sec": 1.1, "punch": 0.42, "grit": 0.14, "decay_ms": 750.0, "glide_semitones": 0.0}),
        },
        "kick_steps": [(0, 0.96), (7.2, 0.68), (10.0, 0.84)],
        "kick_steps_b": [(0, 0.96), (3.2, 0.54), (7.2, 0.70), (10.0, 0.82)],
        "snare_steps": [(4.05, 0.90), (12.05, 0.92)],
        "snare_steps_b": [(4.05, 0.90), (12.05, 0.92), (14.2, 0.42)],
        "clap_steps": [(12.05, 0.38)],
        "clap_steps_b": [(12.05, 0.38)],
        "hat_steps": [(0, 0.66), (2.18, 0.46), (4, 0.62), (6.18, 0.48), (8, 0.66), (10.18, 0.46), (12, 0.62), (14.18, 0.48)],
        "ohat_steps": [(14.18, 0.44)],
        "motif_grid_a": [(0.0, 2, 0.28), (4.18, 4, 0.24), (10.0, 3, 0.26), (14.18, 2, 0.14)],
        "motif_grid_b": [(0.0, 4, 0.28), (6.18, 2, 0.24), (11.18, 1, 0.20), (14.18, 0, 0.14)],
        "slide_808": False,
        "sidechain_auto": False,
    },
    "house": {
        "label": "House",
        "bpm": 124.0,
        "chords": (0, 5, 2, 6),
        "seventh": True,
        "pad_name": "Supersaw Pad",
        "pad_role": ("pad", "bright"),
        "pad_plugins": ("Sytrus",),
        "pad_prefer": ("supersaw", "pad supersaw", "chord pad", "big pad", "classic pad", "warm"),
        "pad_avoid": ("pathetic", "bajo", "bass"),
        "lead_name": "House Pluck",
        "lead_role": ("pluck", "bright"),
        "lead_plugins": ("Sytrus",),
        "lead_prefer": ("pluck future", "pluck calido", "pluck 4 en 1", "smooth", "delight", "pluck"),
        "lead_avoid": ("harpsichord", "another fat saw", "atari", "animals", "harp", "shamisen", "guitar"),
        "kit": {
            "kick": ("kick", {"style": "house", "pitch_hz": 54.0, "punch": 0.85, "duration_sec": 0.34}),
            "snare": ("snare", {"style": "house", "tone_hz": 210.0, "snap": 0.72, "duration_sec": 0.2}),
            "clap": ("clap", {"duration_sec": 0.24, "spread_ms": 11.0, "brightness": 0.82}),
            "hihat_closed": ("hihat", {"brightness": 0.85, "duration_sec": 0.05}),
            "hihat_open": ("open_hat", {"brightness": 0.82, "duration_sec": 0.28}),
            "808": ("808", {"duration_sec": 0.6, "punch": 0.55, "grit": 0.2, "decay_ms": 360.0, "glide_semitones": 0.0}),
        },
        "kick_steps": [(0, 1.0), (4, 1.0), (8, 1.0), (12, 1.0)],
        "kick_steps_b": [(0, 1.0), (4, 1.0), (8, 1.0), (12, 1.0)],
        "snare_steps": [(4, 0.58), (12, 0.58)],
        "snare_steps_b": [(4, 0.58), (12, 0.58)],
        "clap_steps": [(4, 0.92), (12, 0.92)],
        "clap_steps_b": [(4, 0.92), (12, 0.92)],
        "hat_steps": [(0, 0.45), (3, 0.52), (4, 0.45), (7, 0.52), (8, 0.45), (11, 0.52), (12, 0.45), (15, 0.55)],
        "ohat_steps": [(2, 0.75), (6, 0.75), (10, 0.75), (14, 0.75)],
        # Energetic syncopated house pluck hook.
        "motif_grid_a": [
            (0.0, 0, 0.12), (2.0, 2, 0.12), (3.0, 4, 0.14), (6.0, 2, 0.14),
            (8.0, 4, 0.12), (10.0, 6, 0.14), (12.0, 4, 0.14), (14.0, 2, 0.12),
        ],
        "motif_grid_b": [
            (0.0, 4, 0.12), (2.0, 6, 0.12), (4.0, 4, 0.14), (6.0, 2, 0.14),
            (8.0, 4, 0.12), (11.0, 2, 0.14), (14.0, 0, 0.12),
        ],
        "slide_808": False,
        "sidechain_auto": True,
        "sidechain_pattern": "4x4",
    },
    "dnb": {
        "label": "Drum & Bass",
        "bpm": 174.0,
        "chords": (0, 5, 6, 4),
        "seventh": True,
        "pad_name": "Liquid Pad",
        "pad_role": ("pad", "warm"),
        "pad_plugins": ("Sytrus",),
        "pad_prefer": ("90's dnb pad", "dnb pad", "warm", "atmosphere", "pad atlantis", "classic pad"),
        "pad_avoid": ("pathetic", "bajo", "bass"),
        "lead_name": "DnB Pluck",
        "lead_role": ("pluck", "bright"),
        "lead_plugins": ("Sytrus",),
        "lead_prefer": ("pluck future", "pluck agudo", "pluck 4 en 1", "smooth", "advancer", "pluck"),
        "lead_avoid": ("harpsichord", "another fat saw", "atari", "animals", "harp", "shamisen"),
        "bass_name": "Reese Sub 808",
        "reese_bass": True,
        "mixer_overrides": {
            "1": {"volume_db": -8.8},
            "2": {"volume_db": -6.8},
            "6": {"volume_db": -8.2},
            "7": {"volume_db": -7.2},
            "8": {"volume_db": -8.2},
        },
        "kit": {
            "kick": ("kick", {"style": "dnb", "pitch_hz": 58.0, "punch": 0.9, "duration_sec": 0.26}),
            "snare": ("snare", {"style": "dnb", "tone_hz": 230.0, "snap": 0.88, "duration_sec": 0.22}),
            "clap": ("clap", {"duration_sec": 0.18, "spread_ms": 8.0, "brightness": 0.8}),
            "hihat_closed": ("hihat", {"brightness": 0.9, "duration_sec": 0.04}),
            "hihat_open": ("open_hat", {"brightness": 0.85, "duration_sec": 0.28}),
            "808": ("reese", {"duration_sec": 1.6, "grit": 0.45}),
        },
        # Real 2-step ghost-snare breakbeat + Reese/sub bass + dnb_2step sidechain.
        "kick_steps": [(0, 1.0), (10, 0.94)],
        "kick_steps_b": [(0, 1.0), (10, 0.94), (14, 0.62)],
        "snare_steps": [(4, 1.0), (7, 0.38), (9, 0.36), (12, 1.0), (15, 0.40)],
        "snare_steps_b": [(4, 1.0), (7, 0.40), (9, 0.36), (12, 1.0), (15, 0.44)],
        "clap_steps": [(12, 0.55)],
        "clap_steps_b": [(12, 0.55)],
        "hat_steps": [
            (float(s), 0.72 if s % 4 == 0 else (0.52 if s % 2 == 0 else 0.34))
            for s in range(16)
        ],
        "ohat_steps": [(2, 0.48), (10, 0.52)],
        # Energetic 174 BPM liquid roller pluck line.
        "motif_grid_a": [
            (0.0, 0, 0.12), (3.0, 2, 0.12), (6.0, 4, 0.14), (8.0, 6, 0.14),
            (10.0, 4, 0.14), (12.0, 2, 0.14), (14.0, 4, 0.12),
        ],
        "motif_grid_b": [
            (0.0, 4, 0.12), (2.0, 6, 0.12), (6.0, 4, 0.14), (8.0, 2, 0.14),
            (10.0, 4, 0.14), (13.0, 2, 0.12), (14.0, 0, 0.12),
        ],
        "slide_808": True,
        "sidechain_auto": True,
        "sidechain_pattern": "dnb_2step",
    },
    "amapiano": {
        "label": "Amapiano",
        "bpm": 113.0,
        "chords": (0, 3, 5, 4),
        "seventh": True,
        "ninth": True,
        "pad_name": "Warm Piano Pad",
        "pad_role": ("keys", "warm"),
        "pad_plugins": ("Sytrus", "FL Keys"),
        "pad_prefer": ("rhodes", "chorus ep", "soft e piano", "warm", "classic pad"),
        "pad_avoid": ("organ", "harpsichord", "another fat saw", "dance piano", "broken piano", "pathetic"),
        "lead_name": "Amapiano Pluck",
        "lead_role": ("bell", "warm"),
        "lead_plugins": ("Sytrus",),
        "lead_prefer": ("dream ep", "dream bell", "lounge e.piano", "smooth", "pluck", "bell"),
        "lead_avoid": ("harpsichord", "another fat saw", "supersaw", "wobble", "cat lead", "arcade", "tacobell"),
        "snare_name": "Rimshot",
        "hat_name": "Shaker",
        "bass_name": "Log Drum",
        "bass_pattern": "amapiano",
        "mixer_overrides": {
            "1": {"volume_db": -8.0},
            "2": {"volume_db": -7.2},
            "4": {"volume_db": -7.4},
            "6": {"volume_db": -6.4},
            "7": {"volume_db": -6.6},
            "8": {"volume_db": -8.6},
        },
        "kit": {
            "kick": ("kick", {"style": "house", "pitch_hz": 49.0, "punch": 0.78, "duration_sec": 0.36}),
            "snare": (
                "rimshot",
                {"duration_sec": 0.14, "brightness": 0.68},
                ("snare", {"style": "house", "tone_hz": 310.0, "snap": 0.82, "duration_sec": 0.14}),
            ),
            "clap": ("clap", {"duration_sec": 0.20, "spread_ms": 12.0, "brightness": 0.62}),
            "hihat_closed": (
                "shaker",
                {"duration_sec": 0.08, "brightness": 0.62},
                ("hihat", {"brightness": 0.58, "duration_sec": 0.075}),
            ),
            "hihat_open": ("open_hat", {"brightness": 0.58, "duration_sec": 0.30}),
            "808": (
                "log_drum",
                {"duration_sec": 0.55, "knock": 0.85, "decay_ms": 380.0},
                ("808", {"duration_sec": 0.55, "punch": 0.88, "grit": 0.22, "decay_ms": 320.0, "glide_semitones": 0.0}),
            ),
        },
        "kick_steps": [(0, 0.96), (4, 0.86), (8, 0.96), (12, 0.86)],
        "kick_steps_b": [(0, 0.96), (4, 0.86), (8, 0.96), (12, 0.86), (14.5, 0.54)],
        "snare_steps": [(3, 0.74), (6, 0.80), (11, 0.74), (14, 0.82)],
        "snare_steps_b": [(3, 0.74), (6, 0.80), (10, 0.66), (14, 0.84)],
        "clap_steps": [(4, 0.50), (12, 0.68)],
        "clap_steps_b": [(4, 0.50), (12, 0.68)],
        "hat_steps": [
            (0.0, 0.54), (1.0, 0.38), (2.12, 0.72), (3.0, 0.44),
            (4.0, 0.54), (5.0, 0.38), (6.12, 0.74), (7.0, 0.44),
            (8.0, 0.54), (9.0, 0.38), (10.12, 0.72), (11.0, 0.44),
            (12.0, 0.54), (13.0, 0.38), (14.12, 0.76), (15.0, 0.46),
        ],
        "ohat_steps": [(2.12, 0.46), (10.12, 0.48)],
        "fill_steps": ((13.0, 0.50), (14.0, 0.62), (15.0, 0.72)),
        "motif_grid_a": [(0.0, 2, 0.22), (6.0, 4, 0.20), (10.0, 2, 0.22), (14.0, 0, 0.14)],
        "motif_grid_b": [(0.0, 4, 0.22), (4.0, 2, 0.18), (10.0, 4, 0.22), (14.0, 2, 0.14)],
        "slide_808": False,
        "sidechain_auto": False,
    },
    "afrobeats": {
        "label": "Afrobeats",
        "bpm": 104.0,
        "chords": (0, 5, 3, 4),
        "seventh": True,
        "pad_name": "Afro Warm Pad",
        "pad_role": ("pad", "warm"),
        "pad_plugins": ("Sytrus", "FL Keys"),
        "pad_prefer": ("rhodes", "warm", "classic pad", "chorus ep", "atmosphere", "pad"),
        "pad_avoid": ("organ", "harpsichord", "another fat saw", "dance piano", "broken piano", "pathetic"),
        "lead_name": "Afro Pluck",
        "lead_role": ("pluck", "bright"),
        "lead_plugins": ("Sytrus",),
        "lead_prefer": ("pluck calido", "pluck future", "smooth", "dream bell", "pluck"),
        "lead_avoid": ("harpsichord", "another fat saw", "atari", "animals", "arpa", "tacobell"),
        "snare_name": "Rimshot",
        "hat_name": "Shaker",
        "bass_name": "Afro Sub",
        "bass_pattern": "afrobeats",
        "mixer_overrides": {
            "1": {"volume_db": -8.4},
            "2": {"volume_db": -7.0},
            "4": {"volume_db": -7.2},
            "6": {"volume_db": -6.6},
            "7": {"volume_db": -7.2},
            "8": {"volume_db": -8.8},
        },
        "kit": {
            "kick": ("kick", {"style": "house", "pitch_hz": 52.0, "punch": 0.82, "duration_sec": 0.34}),
            "snare": (
                "rimshot",
                {"duration_sec": 0.14, "brightness": 0.72},
                ("snare", {"style": "house", "tone_hz": 325.0, "snap": 0.80, "duration_sec": 0.14}),
            ),
            "clap": ("clap", {"duration_sec": 0.20, "spread_ms": 11.0, "brightness": 0.65}),
            "hihat_closed": (
                "shaker",
                {"duration_sec": 0.075, "brightness": 0.66},
                ("hihat", {"brightness": 0.62, "duration_sec": 0.07}),
            ),
            "hihat_open": ("open_hat", {"brightness": 0.64, "duration_sec": 0.28}),
            "808": ("808", {"duration_sec": 0.95, "punch": 0.54, "grit": 0.16, "decay_ms": 620.0, "glide_semitones": 0.0}),
        },
        "kick_steps": [(0, 1.0), (6, 0.88), (8, 0.72), (12, 0.92)],
        "kick_steps_b": [(0, 1.0), (3, 0.68), (6, 0.88), (12, 0.92), (14, 0.70)],
        "snare_steps": [(3, 0.86), (6, 0.92), (10, 0.84), (14, 0.88)],
        "snare_steps_b": [(3, 0.86), (6, 0.92), (11, 0.84), (14, 0.88)],
        "clap_steps": [(6, 0.54), (14, 0.62)],
        "clap_steps_b": [(6, 0.54), (14, 0.62)],
        "hat_steps": [
            (float(s), 0.70 if s % 4 == 2 else (0.52 if s % 2 == 0 else 0.36))
            for s in range(16)
        ],
        "ohat_steps": [(10, 0.48)],
        "fill_steps": ((13.0, 0.56), (14.0, 0.70), (15.0, 0.78)),
        "motif_grid_a": [(0.0, 0, 0.16), (3.0, 2, 0.14), (6.0, 4, 0.18), (10.0, 2, 0.16), (12.0, 4, 0.16), (14.0, 2, 0.12)],
        "motif_grid_b": [(0.0, 4, 0.16), (3.0, 5, 0.14), (6.0, 4, 0.18), (10.0, 2, 0.16), (14.0, 0, 0.12)],
        "slide_808": False,
        "sidechain_auto": False,
    },
    "uk_garage": {
        "label": "UK Garage",
        "bpm": 132.0,
        "chords": (0, 5, 3, 6),
        "seventh": True,
        "ninth": True,
        "chord_rhythm": "uk_garage",
        "pad_name": "UKG 9th Keys",
        "pad_role": ("keys", "warm"),
        "pad_plugins": ("Sytrus", "FL Keys"),
        "pad_prefer": ("rhodes", "chorus ep", "soft e piano", "warm", "classic pad"),
        "pad_avoid": ("organ", "harpsichord", "another fat saw", "dance piano", "broken piano", "pathetic"),
        "lead_name": "UKG Pluck",
        "lead_role": ("pluck", "bright"),
        "lead_plugins": ("Sytrus",),
        "lead_prefer": ("pluck future", "pluck calido", "smooth", "dream ep", "pluck"),
        "lead_avoid": ("harpsichord", "another fat saw", "atari", "animals", "arpa", "tacobell"),
        "bass_name": "UKG Organ Sub",
        "bass_pattern": "uk_garage",
        "mixer_overrides": {
            "1": {"volume_db": -8.2},
            "2": {"volume_db": -6.6},
            "6": {"volume_db": -6.8},
            "7": {"volume_db": -6.8},
            "8": {"volume_db": -8.4},
        },
        "kit": {
            "kick": ("kick", {"style": "house", "pitch_hz": 55.0, "punch": 0.86, "duration_sec": 0.28}),
            "snare": ("snare", {"style": "house", "tone_hz": 225.0, "snap": 0.82, "duration_sec": 0.18}),
            "clap": ("clap", {"duration_sec": 0.20, "spread_ms": 9.0, "brightness": 0.78}),
            "hihat_closed": ("hihat", {"brightness": 0.84, "duration_sec": 0.045}),
            "hihat_open": ("open_hat", {"brightness": 0.80, "duration_sec": 0.26}),
            "808": ("808", {"duration_sec": 0.65, "punch": 0.72, "grit": 0.28, "decay_ms": 420.0, "glide_semitones": 0.0}),
        },
        # Authentic 2-step swung drums: shuffled offbeat hats & syncopated ghost kicks.
        "kick_steps": [(0.0, 1.0), (6.22, 0.68), (10.22, 0.90)],
        "kick_steps_b": [(0.0, 1.0), (2.22, 0.56), (6.22, 0.72), (10.22, 0.90), (14.22, 0.64)],
        "snare_steps": [(4.0, 0.96), (9.22, 0.42), (12.0, 0.96)],
        "snare_steps_b": [(4.0, 0.96), (7.22, 0.44), (12.0, 0.96), (15.22, 0.50)],
        "clap_steps": [(4.0, 0.72), (12.0, 0.76)],
        "clap_steps_b": [(4.0, 0.72), (12.0, 0.76)],
        "hat_steps": [
            (2.22, 0.82), (3.22, 0.52), (6.22, 0.80), (8.0, 0.56),
            (10.22, 0.82), (11.22, 0.52), (14.22, 0.80), (15.22, 0.58),
        ],
        "ohat_steps": [(2.22, 0.58), (10.22, 0.60)],
        "motif_grid_a": [(0.0, 0, 0.14), (3.22, 2, 0.14), (6.22, 4, 0.16), (10.22, 2, 0.16), (14.22, 4, 0.12)],
        "motif_grid_b": [(0.0, 4, 0.14), (3.22, 6, 0.14), (6.22, 4, 0.16), (10.22, 2, 0.16), (14.22, 0, 0.12)],
        "slide_808": False,
        "sidechain_auto": False,
    },
    "melodic_techno": {
        "label": "Melodic Techno",
        "bpm": 126.0,
        "chords": (0, 5, 6, 4),
        "seventh": False,
        "pad_name": "Afterlife Pad",
        "pad_role": ("pad", "dark"),
        "pad_plugins": ("Sytrus",),
        "pad_prefer": ("dark woods", "dark heaven", "atmosphere", "warm", "classic pad", "pad"),
        "pad_avoid": ("pathetic", "bajo", "bass"),
        "lead_name": "Melodic Arp",
        "lead_role": ("pluck", "dark"),
        "lead_plugins": ("Sytrus",),
        "lead_prefer": ("pluck future", "pluck calido", "dream bell", "smooth", "pluck"),
        "lead_avoid": ("harpsichord", "another fat saw", "atari", "animals", "arpa", "tacobell"),
        "bass_name": "Rolling Tech Bass",
        "bass_pattern": "melodic_techno",
        "mixer_overrides": {
            "1": {"volume_db": -8.0},
            "3": {"volume_db": -7.2},
            "6": {"volume_db": -6.8},
            "7": {"volume_db": -6.2},
            "8": {"volume_db": -8.2},
        },
        "kit": {
            "kick": ("kick", {"style": "house", "pitch_hz": 50.0, "punch": 0.90, "duration_sec": 0.34}),
            "snare": ("snare", {"style": "house", "tone_hz": 205.0, "snap": 0.72, "duration_sec": 0.18}),
            "clap": ("clap", {"duration_sec": 0.22, "spread_ms": 10.0, "brightness": 0.76}),
            "hihat_closed": ("hihat", {"brightness": 0.82, "duration_sec": 0.045}),
            "hihat_open": ("open_hat", {"brightness": 0.80, "duration_sec": 0.26}),
            "808": ("808", {"duration_sec": 0.38, "punch": 0.78, "grit": 0.36, "decay_ms": 220.0, "glide_semitones": 0.0}),
        },
        "kick_steps": [(0, 1.0), (4, 1.0), (8, 1.0), (12, 1.0)],
        "kick_steps_b": [(0, 1.0), (4, 1.0), (8, 1.0), (12, 1.0)],
        "snare_steps": [(4, 0.44), (12, 0.48)],
        "snare_steps_b": [(4, 0.44), (12, 0.48)],
        "clap_steps": [(4, 0.78), (12, 0.82)],
        "clap_steps_b": [(4, 0.78), (12, 0.82)],
        "hat_steps": [
            (0, 0.42), (1, 0.34), (3, 0.56), (4, 0.42),
            (5, 0.34), (7, 0.58), (8, 0.42), (9, 0.34),
            (11, 0.56), (12, 0.42), (13, 0.34), (15, 0.60),
        ],
        "ohat_steps": [(2, 0.76), (6, 0.76), (10, 0.76), (14, 0.76)],
        "fill_steps": ((14.0, 0.56), (15.0, 0.68), (15.5, 0.72)),
        "motif_grid_a": [
            (0.0, 0, 0.10), (2.0, 2, 0.10), (4.0, 4, 0.10), (6.0, 2, 0.10),
            (8.0, 6, 0.12), (10.0, 4, 0.10), (12.0, 2, 0.10), (14.0, 4, 0.10),
        ],
        "motif_grid_b": [
            (0.0, 4, 0.10), (2.0, 6, 0.10), (4.0, 4, 0.10), (6.0, 2, 0.10),
            (8.0, 4, 0.12), (10.0, 2, 0.10), (12.0, 1, 0.10), (14.0, 0, 0.10),
        ],
        "slide_808": False,
        "sidechain_auto": True,
        "sidechain_pattern": "4x4",
        "sidechain_depth": 0.58,
    },
    "rnb_neosoul": {
        "label": "R&B / Neo-Soul",
        "bpm": 84.0,
        "chords": (0, 3, 5, 4),
        "seventh": True,
        "ninth": True,
        "eleventh": True,
        "pad_name": "Neo-Soul Rhodes",
        "pad_role": ("keys", "warm"),
        "pad_plugins": ("Sytrus", "FL Keys"),
        "pad_prefer": ("rhodes", "chorus ep", "soft e piano", "epiano", "piano", "warm"),
        "pad_avoid": ("organ", "harpsichord", "another fat saw", "supersaw", "dance piano", "broken piano"),
        "lead_name": "Velvet Lead",
        "lead_role": ("keys", "warm"),
        "lead_plugins": ("Sytrus",),
        "lead_prefer": ("dream ep", "lounge e.piano", "lead rhodes", "soft e piano", "smooth", "dream bell"),
        "lead_avoid": (
            "another fat saw", "harpsichord", "supersaw", "wobble", "cat lead",
            "arcade", "brass", "acid", "drum", "bass", "tacobell",
        ),
        "bass_name": "Warm Soul Bass",
        "bass_pattern": "rnb_neosoul",
        "mixer_overrides": {
            "1": {"volume_db": -8.2},
            "2": {"volume_db": -6.8},
            "6": {"volume_db": -6.2},
            "7": {"volume_db": -7.0},
            "8": {"volume_db": -12.0},
        },
        "kit": {
            "kick": ("kick", {"style": "boom_bap", "pitch_hz": 54.0, "punch": 0.64, "duration_sec": 0.34}),
            "snare": ("snare", {"style": "boom_bap", "tone_hz": 178.0, "snap": 0.58, "duration_sec": 0.24}),
            "clap": ("clap", {"duration_sec": 0.22, "spread_ms": 14.0, "brightness": 0.48}),
            "hihat_closed": ("hihat", {"brightness": 0.46, "duration_sec": 0.065}),
            "hihat_open": ("open_hat", {"brightness": 0.44, "duration_sec": 0.34}),
            "808": ("808", {"duration_sec": 1.15, "punch": 0.45, "grit": 0.12, "decay_ms": 840.0, "glide_semitones": 0.0}),
        },
        # Laid-back Dilla micro-swing pocket (late snares + swung kicks & hats).
        "kick_steps": [(0.0, 0.96), (6.24, 0.72), (10.0, 0.86)],
        "kick_steps_b": [(0.0, 0.96), (3.24, 0.56), (6.24, 0.74), (10.0, 0.86), (13.24, 0.58)],
        "snare_steps": [(4.10, 0.90), (12.10, 0.92)],
        "snare_steps_b": [(4.10, 0.90), (9.24, 0.36), (12.10, 0.92)],
        "clap_steps": [(12.10, 0.42)],
        "clap_steps_b": [(12.10, 0.42)],
        "hat_steps": [
            (0.0, 0.64), (2.22, 0.44), (4.04, 0.60), (6.24, 0.46),
            (8.0, 0.64), (10.22, 0.44), (12.04, 0.60), (14.24, 0.48), (15.24, 0.38),
        ],
        "ohat_steps": [(14.24, 0.42)],
        "fill_steps": ((14.10, 0.52), (15.10, 0.64)),
        "motif_grid_a": [(0.0, 2, 0.28), (3.24, 4, 0.24), (7.24, 6, 0.26), (11.24, 4, 0.22)],
        "motif_grid_b": [(0.0, 4, 0.26), (4.10, 2, 0.22), (8.24, 4, 0.24), (12.10, 1, 0.18), (14.24, 0, 0.14)],
        "slide_808": False,
        "sidechain_auto": False,
    },
    "phonk": {
        "label": "Phonk",
        "bpm": 138.0,
        "chords": (0, 5, 4, 0),
        "seventh": False,
        "pad_name": "Memphis Dark Pad",
        "pad_role": ("pad", "dark"),
        "pad_plugins": ("Sytrus",),
        "pad_prefer": ("dark woods", "dark heaven", "alone in the dark", "dark", "atmosphere", "pad"),
        "pad_avoid": ("pathetic",),
        "lead_name": "Cowbell Hook",
        "lead_role": ("bell", "dark"),
        "lead_plugins": ("Sytrus",),
        "lead_prefer": ("dream bell", "glass", "bellarina", "bell"),
        "lead_avoid": ("tacobell", "harpsichord", "another fat saw"),
        "lead_synth": (
            "cowbell",
            {"duration_sec": 0.26, "grit": 0.85},
            ("bell", {"duration_sec": 0.34, "brightness": 0.88}),
        ),
        "bass_name": "Phonk 808",
        "mixer_overrides": {
            "1": {"volume_db": -8.6},
            "2": {"volume_db": -6.8},
            "3": {"volume_db": -7.8},
            "6": {"volume_db": -8.2},
            "7": {"volume_db": -7.6},
            "8": {"volume_db": -8.6},
        },
        "kit": {
            "kick": ("kick", {"style": "trap", "pitch_hz": 50.0, "punch": 0.90, "duration_sec": 0.36}),
            "snare": ("snare", {"style": "trap", "tone_hz": 190.0, "snap": 0.84, "duration_sec": 0.22}),
            "clap": ("clap", {"duration_sec": 0.22, "spread_ms": 10.0, "brightness": 0.72}),
            "hihat_closed": ("hihat", {"brightness": 0.76, "duration_sec": 0.05}),
            "hihat_open": ("open_hat", {"brightness": 0.72, "duration_sec": 0.34}),
            "808": ("808", {"duration_sec": 1.4, "punch": 0.85, "grit": 0.82, "decay_ms": 950.0, "glide_semitones": 0.0}),
        },
        "kick_steps": [(0, 1.0), (3, 0.80), (6, 0.78), (10, 0.94)],
        "kick_steps_b": [(0, 1.0), (3, 0.80), (6, 0.78), (10, 0.94), (14, 0.76)],
        "snare_steps": [(8, 0.96)],
        "snare_steps_b": [(8, 0.96)],
        "clap_steps": [(8, 0.82)],
        "clap_steps_b": [(8, 0.82)],
        # Memphis trap hats with genuine 1/24 triplet rolls and pitch drops.
        "hat_steps": [
            (0.0, 0.84, 60), (2.0, 0.58, 60), (4.0, 0.78, 60), (6.0, 0.56, 60),
            (8.0, 0.84, 60), (10.0, 0.58, 60),
            (12.0, 0.78, 60), (12.0 + 2.0 / 3.0, 0.66, 59), (12.0 + 4.0 / 3.0, 0.60, 58),
            (14.0, 0.74, 60), (15.0, 0.58, 59),
        ],
        "hat_steps_b": [
            (0.0, 0.84, 60), (2.0, 0.56, 60), (4.0, 0.78, 60),
            (6.0, 0.70, 60), (6.0 + 2.0 / 3.0, 0.60, 59), (6.0 + 4.0 / 3.0, 0.54, 58),
            (8.0, 0.84, 60), (10.0, 0.58, 60), (12.0, 0.78, 60),
            (14.0, 0.74, 59), (14.0 + 2.0 / 3.0, 0.66, 58), (14.0 + 4.0 / 3.0, 0.60, 55),
        ],
        "ohat_steps": [(2, 0.56), (10, 0.56)],
        "motif_grid_a": [
            (0.0, 0, 0.12), (2.0, 2, 0.12), (3.0, 4, 0.12), (6.0, 2, 0.14),
            (8.0, 4, 0.12), (10.0, 5, 0.12), (12.0, 4, 0.12), (14.0, 2, 0.12),
        ],
        "motif_grid_b": [
            (0.0, 4, 0.12), (2.0, 5, 0.12), (4.0, 4, 0.12), (6.0, 2, 0.14),
            (8.0, 4, 0.12), (11.0, 2, 0.12), (13.0, 1, 0.10), (14.0, 0, 0.12),
        ],
        "slide_808": True,
        "sidechain_auto": False,
    },
}


def _resolve_semitone_rubs(
    voicing: list[int],
    *,
    chord_root_pc: int,
    lo: int = 48,
    hi: int = 84,
    target_mean: float = 64.0,
) -> list[int]:
    """Eliminate all adjacent semitone tone-cluster rubs (`diff == 1`) via musical open/drop-2 spreads.

    Preserves every chord pitch class and keeps notes inside `[lo, hi]` (`[48..84]` by default).
    """
    cur = sorted(set(voicing))
    if len(cur) < 2:
        return cur

    def _rub_count(notes: list[int]) -> int:
        return sum(1 for a, b in zip(notes, notes[1:]) if (b - a) == 1)

    def _voicing_cost(notes: list[int]) -> float:
        rubs = _rub_count(notes)
        span = notes[-1] - notes[0]
        mean = sum(notes) / len(notes)
        # Prefer chord root / 3rd / 5th in the bottom over a 7th or 9th, and avoid placing 9th/maj7 below 3rd/root.
        low_iv = (notes[0] - chord_root_pc) % 12
        bass_pen = -0.5 if low_iv == 0 else (1.2 if low_iv in (2, 10, 11) else 0.0)
        ext_order_pen = 0.0
        for idx_n, m in enumerate(notes):
            iv = (m - chord_root_pc) % 12
            if iv in (2, 11) and idx_n == 0:
                ext_order_pen += 0.8
        return (
            rubs * 20.0
            + bass_pen
            + ext_order_pen
            + 0.08 * span
            + 0.06 * abs(mean - target_mean)
        )

    for reg_lo, reg_hi in ((lo, hi), (max(36, lo - 4), min(92, hi + 4))):
        for _ in range(len(cur) * 2 + 2):
            cur_rubs = _rub_count(cur)
            if cur_rubs == 0:
                return cur
            rub_indices = [i for i in range(len(cur) - 1) if (cur[i + 1] - cur[i]) == 1]
            best_next: list[int] | None = None
            best_score = _voicing_cost(cur)
            for idx_r in rub_indices:
                for pos in (idx_r, idx_r + 1):
                    for delta in (12, -12):
                        shifted = cur[pos] + delta
                        if not (reg_lo <= shifted <= reg_hi) or shifted in cur:
                            continue
                        cand = sorted([*cur[:pos], shifted, *cur[pos + 1:]])
                        if len(cand) != len(cur):
                            continue
                        if _rub_count(cand) < cur_rubs:
                            sc = _voicing_cost(cand)
                            if sc < best_score:
                                best_score = sc
                                best_next = cand
            if best_next is None:
                break
            cur = best_next
        if _rub_count(cur) == 0:
            return cur
    return cur


def _voice_lead_progression(
    root_pc: int,
    scale_steps: tuple[int, ...],
    degrees: tuple[int, ...],
    *,
    seventh: bool = False,
    ninth: bool = False,
    eleventh: bool = False,
    center_midi: int = 62,
) -> list[list[int]]:
    """Build smooth voice-led chords around `center_midi` with zero adjacent semitone clusters."""
    n_deg = len(scale_steps)
    chords: list[list[int]] = []
    prev_voicing: list[int] | None = None

    for deg in degrees:
        chord_root_pc = (root_pc + scale_steps[deg % n_deg]) % 12
        second_iv = (scale_steps[(deg + 1) % n_deg] - scale_steps[deg % n_deg]) % 12
        fourth_iv = (scale_steps[(deg + 3) % n_deg] - scale_steps[deg % n_deg]) % 12
        if eleventh and fourth_iv == 5:
            # Extended neo-soul 9th/11th voicing (root, 3rd, 7th, 9th, 11th) or shell when 9th is b9.
            chord_offsets: tuple[int, ...] = (0, 2, 6, 8, 10) if second_iv == 2 else (0, 2, 6, 10)
        elif ninth:
            # Jazz 9th shell (root, 3rd, 7th, 9th) when scale has a consonant major 9th (+2st), else clean 7th.
            chord_offsets = (0, 2, 6, 8) if second_iv == 2 else (0, 2, 4, 6)
        elif seventh:
            chord_offsets = (0, 2, 4, 6)
        else:
            chord_offsets = (0, 2, 4)
        raw_pcs: list[int] = []
        for off in chord_offsets:
            idx = (deg + off) % n_deg
            pc = (root_pc + scale_steps[idx]) % 12
            if pc not in raw_pcs:
                raw_pcs.append(pc)
        if prev_voicing is None:
            voicing: list[int] = []
            for i, pc in enumerate(raw_pcs):
                base_oct = 4 if i == 0 else (4 if pc >= raw_pcs[0] else 5)
                note = (base_oct + 1) * 12 + pc
                while note < center_midi - 10:
                    note += 12
                while note > center_midi + 10:
                    note -= 12
                voicing.append(note)
            voicing = sorted(set(voicing))
            target_mean = float(center_midi + 2)
        else:
            prev_mean = sum(prev_voicing) / len(prev_voicing)
            anchor_mean = 0.72 * prev_mean + 0.28 * float(center_midi + 2)
            voicing = []
            for pc in raw_pcs:
                # Choose octave placing this pitch class closest to the anchored voicing center.
                best_note = min(
                    ((oct_i + 1) * 12 + pc for oct_i in range(3, 7)),
                    key=lambda m: abs(m - anchor_mean),
                )
                voicing.append(best_note)
            voicing = sorted(set(voicing))
            target_mean = anchor_mean

        while len(voicing) < len(raw_pcs):
            voicing.append(voicing[-1] + 12)
        voicing = _resolve_semitone_rubs(
            voicing,
            chord_root_pc=chord_root_pc,
            lo=48,
            hi=84,
            target_mean=target_mean,
        )
        chords.append(voicing)
        prev_voicing = voicing
    return chords


_GENERIC_INIT_FST_MARKERS: tuple[str, ...] = (
    "/data/system/",
    "/plugin database/",
    "/plugin databases/",
)
_DEFAULT_AVOID_PRESET_KEYWORDS: tuple[str, ...] = (
    "another fat saw",
    "harpsichord",
    "default",
    "empty",
    "sfx",
    "alarm",
    "siren",
    "bird",
    "cricket",
    "demo",
    "test",
    "tutorial",
)


def _is_generic_init_fst_path(path_str: str, plugin: str) -> bool:
    norm = str(path_str or "").replace("\\", "/").casefold()
    if any(marker in norm for marker in _GENERIC_INIT_FST_MARKERS):
        return True
    stem = Path(norm).stem
    plug_clean = re.sub(r"[^a-z0-9]+", "", str(plugin or "").casefold())
    stem_clean = re.sub(r"[^a-z0-9]+", "", stem)
    return stem in ("default", "empty", "init") or (bool(plug_clean) and stem_clean == plug_clean)


def _probe_factory_melodic_graft(
    plugin: str,
    *,
    role: str,
    character: str,
    prefer_keywords: tuple[str, ...] = (),
    avoid_keywords: tuple[str, ...] = (),
    plugin_candidates: tuple[str, ...] = (),
) -> dict[str, Any] | None:
    """Read-only lookup for a genre-matched installed FL Studio factory `.fst` generator graft.

    Never grafts generic bare init launcher `.fst` files (e.g. `Data\\System\\FLEX.fst`) or
    genre-clashing presets (`Another fat saw`, `Harpsichord`). Prefers categorized `Sytrus` /
    `FL Keys` presets matching `prefer_keywords` and returns `None` when none match so
    `sketch_beat_flp` falls back cleanly to key-tuned Sampler WAVs (`root_note` + RIFF `smpl`).
    """
    try:
        from . import factory_patches

        plugins_to_try: list[str] = []
        for p in (*plugin_candidates, plugin):
            if p and p not in plugins_to_try:
                plugins_to_try.append(p)
        if "Sytrus" not in plugins_to_try:
            plugins_to_try.append("Sytrus")

        avoid = tuple(k.casefold() for k in (*_DEFAULT_AVOID_PRESET_KEYWORDS, *avoid_keywords) if k)
        prefer = tuple(k.casefold() for k in prefer_keywords if k)
        queries: list[str] = []
        for q in (*prefer[:4], f"{character} {role}".strip(), role, character):
            q_clean = str(q or "").strip()
            if q_clean and q_clean.casefold() not in {x.casefold() for x in queries}:
                queries.append(q_clean)

        target_versions = (default_target_version(), (26, 99, 99))
        for cand_plugin in plugins_to_try:
            _, compact_plugin = factory_patches._normalize_plugin_name(cand_plugin)
            if not compact_plugin:
                continue
            scored: dict[Path, tuple[int, int, str]] = {}
            for rows in factory_patches.list_factory_presets_multi(cand_plugin, queries, limit=40):
                for row in rows:
                    p_str = str(row.get("path") or "")
                    if not p_str or _is_generic_init_fst_path(p_str, cand_plugin):
                        continue
                    rel = str(row.get("relative_path") or row.get("name") or "").replace("\\", "/")
                    hay = f"{rel} {row.get('name') or ''}".casefold()
                    if any(bad in hay for bad in avoid):
                        continue
                    pref_bonus = 0
                    matched_pref = False
                    for rank_idx, kw in enumerate(prefer):
                        if kw in hay:
                            matched_pref = True
                            pref_bonus = max(pref_bonus, 300 - rank_idx * 25)
                    if prefer and not matched_pref:
                        continue
                    total_score = int(row.get("score") or 0) + pref_bonus
                    pth = Path(p_str)
                    prev = scored.get(pth)
                    if prev is None or total_score > prev[0]:
                        scored[pth] = (total_score, len(rel.split("/")), rel.casefold())

            if not scored:
                continue
            ordered = sorted(scored.items(), key=lambda kv: (-kv[1][0], kv[1][1], kv[1][2]))
            for cand_path, _meta in ordered[:12]:
                if not cand_path.is_file():
                    continue
                for tv in target_versions:
                    graft = factory_patches._extract_valid_graft(
                        cand_path,
                        target_version=tv,
                        compact_plugin=compact_plugin,
                    )
                    if graft is not None:
                        return graft
        return None
    except Exception:
        return None


def _synthesize_sketch_slot(
    audio_synth: Any,
    target_wav: Path,
    spec: tuple[Any, ...],
    *,
    root_note: str | None = None,
    overwrite: bool = False,
) -> str:
    """Synthesize a sketch kit/lead WAV slot with graceful fallback for newer synth kinds.

    Automatically uses dedicated `log_drum`/`shaker`/`cowbell`/`rimshot` synths in `audio_synth`
    whenever registered, and falls back cleanly to tuned `808`/`hihat`/`snare`/`bell` synths
    when absent. Returns the synth kind actually rendered.
    """
    synth_kind = str(spec[0])
    raw_params = dict(spec[1])
    fallback = spec[2] if len(spec) >= 3 else None

    def _run_one(kind: str, params_in: dict[str, Any]) -> None:
        params = dict(params_in)
        if kind == "reese":
            if root_note is not None:
                params["root_note"] = root_note
            audio_synth.synthesize_reese_oneshot(target_wav, overwrite=overwrite, **params)
            return
        if kind == "bell":
            if root_note is not None:
                params["root_note"] = root_note
            audio_synth.synthesize_bell_oneshot(target_wav, overwrite=overwrite, **params)
            return
        if kind == "pad":
            if root_note is not None:
                params["root_note"] = root_note
            audio_synth.synthesize_pad_oneshot(target_wav, overwrite=overwrite, **params)
            return

        available = (
            set(getattr(audio_synth, "SYNTH_KINDS", ()))
            | set(getattr(audio_synth, "KINDS", ()))
            | set(getattr(audio_synth, "_GENERATORS", ()))
        )
        if kind not in available:
            raise ValueError(f"Synth kind {kind!r} not available in audio_synth")

        generators = getattr(audio_synth, "_GENERATORS", {}) or {}
        fn = generators.get(kind)
        if callable(fn):
            sig = inspect.signature(fn)
            has_var_kw = any(
                p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values()
            )
            allowed = set(sig.parameters) - {"output_path", "overwrite"}
            if root_note is not None and (has_var_kw or "root_note" in allowed):
                params.setdefault("root_note", root_note)
            if not has_var_kw:
                params = {k: v for k, v in params.items() if k in allowed}
        elif root_note is not None and kind in ("808", "log_drum", "cowbell"):
            params.setdefault("root_note", root_note)
        audio_synth.synthesize_one_shot(kind, target_wav, overwrite=overwrite, **params)

    try:
        _run_one(synth_kind, raw_params)
        return synth_kind
    except ValueError:
        if fallback is None:
            raise
        fb_kind, fb_params = str(fallback[0]), dict(fallback[1])
        _run_one(fb_kind, fb_params)
        return fb_kind


def sketch_beat_flp(
    output_path: str | Path,
    *,
    style: str = "dark_trap",
    key: str = "F",
    scale: str = "minor",
    bpm: float | None = None,
    bars: int = 8,
    kit_dir: str | Path | None = None,
    include_preview: bool = True,
    preview_sample_rate: int = 44100,
    auto_graft_factory: bool = True,
    overwrite: bool = False,
    dry_run: bool = True,
) -> dict[str, Any]:
    """Compile a full, mix-balanced Studio 2.5 beat sketch `.flp` (+ tuned kit + optional preview WAV) in 1 call.

    Builds a pitch-accurate tuned drum + 808/Reese/Log Drum kit (`glide_semitones=0.0`,
    `cut_self=True`, RIFF `smpl` unity note), voice-led chord progression, octave-folded
    in-scale motif counter-melody, style-authentic basslines (sliding 808s, syncopated
    log drums, rolling 16th techno bass, bouncy UKG sub, warm neo-soul bass), 2-bar drums
    with triplet hat rolls/pitch drops or micro-swing grooves, Kick->Bass `0.0` sidechain
    routing, verified `.flp` binary, compact bar-based `motif_notes` + `beats_per_bar` for
    instant `compose_variations` handoff, and optional true-peak-safe 44.1 kHz preview WAV.
    """
    t0 = time.perf_counter()
    from . import audio_synth, kit_builder

    style_key = resolve_sketch_style(style)
    bp = _SKETCH_BLUEPRINTS[style_key]

    if isinstance(bars, bool) or not isinstance(bars, int) or not 1 <= bars <= 64:
        raise ValueError(f"bars must be an integer between 1 and 64, got {bars!r}")
    if not isinstance(include_preview, bool):
        raise ValueError(f"include_preview must be a bool, got {include_preview!r}")
    if isinstance(preview_sample_rate, bool) or not isinstance(preview_sample_rate, int) or not 8000 <= preview_sample_rate <= 96000:
        raise ValueError(f"preview_sample_rate must be an integer between 8000 and 96000, got {preview_sample_rate!r}")
    if not isinstance(auto_graft_factory, bool):
        raise ValueError(f"auto_graft_factory must be a bool, got {auto_graft_factory!r}")
    if not isinstance(overwrite, bool):
        raise ValueError(f"overwrite must be a bool, got {overwrite!r}")
    if not isinstance(dry_run, bool):
        raise ValueError(f"dry_run must be a bool, got {dry_run!r}")

    # Validate BPM type/bool BEFORE float() and enforce 40..240 BPM consistently (MP1-SEC-16).
    if bpm is None:
        eff_bpm = float(bp["bpm"])
    else:
        if isinstance(bpm, bool) or not isinstance(bpm, (int, float)):
            raise ValueError(f"bpm must be a number between 40 and 240, got {bpm!r}")
        eff_bpm = float(bpm)
        if not math.isfinite(eff_bpm) or not 40.0 <= eff_bpm <= 240.0:
            raise ValueError(f"bpm must be between 40 and 240, got {bpm!r}")

    # Guard ALL output paths UP FRONT before creating any directory or writing any file (MP1-SEC-4).
    out_file = path_guard.guard_path(output_path, mode="write", purpose="output project", allow_missing=True)
    if out_file.suffix.lower() != ".flp":
        raise ValueError("output_path must end with .flp")
    raw_kit_dir = kit_dir if kit_dir is not None else (out_file.parent / f"{out_file.stem}_kit")
    eff_kit_dir = path_guard.guard_path(raw_kit_dir, mode="write", purpose="kit directory", allow_missing=True)

    root, scale_name = kit_builder.parse_key(key, scale)
    if root is None:
        root = "F"
    scale_name = scale_name or "minor"
    scale_steps = kit_builder.SCALES.get(scale_name, kit_builder.SCALES["minor"])
    root_pc = kit_builder._SHARP_NAMES.index(root)
    root_808_note = kit_builder.root_note_for_808(root)
    root_808_midi = _parse_root_note(root_808_note)
    root_slug = root.replace("#", "s")
    pad_root_note = f"{root}4"
    bell_root_note = f"{root}5"

    # Probe genre-matched factory .fst grafts read-only when auto_graft_factory=True so we know upfront
    # whether headless Pad/Bell Sampler fallback WAVs are needed (never grafts bare Data\System\FLEX.fst).
    # Styles with a dedicated signature `lead_synth` (e.g. Phonk cowbell hook) synthesize that sampler directly.
    lead_synth_spec = bp.get("lead_synth")
    pad_graft: dict[str, Any] | None = None
    lead_graft: dict[str, Any] | None = None
    if auto_graft_factory:
        pad_r, pad_c = bp.get("pad_role", ("pad", "warm"))
        lead_r, lead_c = bp.get("lead_role", ("bell", "dark"))
        pad_graft = _probe_factory_melodic_graft(
            "Sytrus",
            role=pad_r,
            character=pad_c,
            prefer_keywords=tuple(bp.get("pad_prefer") or ()),
            avoid_keywords=tuple(bp.get("pad_avoid") or ()),
            plugin_candidates=tuple(bp.get("pad_plugins") or ("Sytrus",)),
        )
        if lead_synth_spec is None:
            lead_graft = _probe_factory_melodic_graft(
                "Sytrus",
                role=lead_r,
                character=lead_c,
                prefer_keywords=tuple(bp.get("lead_prefer") or ()),
                avoid_keywords=tuple(bp.get("lead_avoid") or ()),
                plugin_candidates=tuple(bp.get("lead_plugins") or ("Sytrus",)),
            )
    use_pad_sampler_fallback = auto_graft_factory and pad_graft is None
    use_lead_sampler_fallback = (lead_synth_spec is not None) or (auto_graft_factory and lead_graft is None)

    slot_file_map: dict[str, str] = {
        "kick": f"{style_key}_kick.wav",
        "snare": f"{style_key}_snare.wav",
        "clap": f"{style_key}_clap.wav",
        "hihat_closed": f"{style_key}_hat_closed.wav",
        "hihat_open": f"{style_key}_hat_open.wav",
        "808": f"{style_key}_808_{root_slug}.wav",
    }
    if use_pad_sampler_fallback:
        slot_file_map["pad"] = f"{style_key}_pad_{root_slug}.wav"
    if use_lead_sampler_fallback:
        lead_stem = str(lead_synth_spec[0]) if lead_synth_spec is not None else "bell"
        slot_file_map["lead"] = f"{style_key}_{lead_stem}_{root_slug}.wav"

    guarded_kit_paths: dict[str, Path] = {}
    for slot, fname in slot_file_map.items():
        guarded_kit_paths[slot] = path_guard.guard_path(
            eff_kit_dir / fname, mode="write", purpose=f"kit {slot} audio", allow_missing=True
        )

    preview_wav = out_file.with_name(f"{out_file.stem}_preview.wav")
    if include_preview:
        preview_wav = path_guard.guard_path(
            preview_wav, mode="write", purpose="preview audio", allow_missing=True
        )

    # Pre-check ALL planned outputs BEFORE creating any directory or writing any file when overwrite=False.
    if not dry_run and not overwrite:
        planned_outputs: list[Path] = [out_file, *guarded_kit_paths.values()]
        if include_preview:
            planned_outputs.append(preview_wav)
        for planned in planned_outputs:
            if planned.exists():
                raise FileExistsError(
                    f"Refusing to overwrite existing file: {planned} (pass overwrite=True to replace)"
                )

    # 1. Synthesize pitch-accurate tuned kit (and headless Pad/Bell or signature Cowbell WAVs).
    kit_files: dict[str, str] = {}
    if not dry_run:
        eff_kit_dir.mkdir(parents=True, exist_ok=True)
        for slot, target_wav in guarded_kit_paths.items():
            if slot == "pad":
                audio_synth.synthesize_pad_oneshot(
                    target_wav,
                    root_note=pad_root_note,
                    brightness=0.68 if "supersaw" in bp["pad_name"].lower() else 0.56,
                    overwrite=overwrite,
                )
            elif slot == "lead":
                if lead_synth_spec is not None:
                    _synthesize_sketch_slot(
                        audio_synth,
                        target_wav,
                        lead_synth_spec,
                        root_note=bell_root_note,
                        overwrite=overwrite,
                    )
                else:
                    audio_synth.synthesize_bell_oneshot(
                        target_wav,
                        root_note=bell_root_note,
                        brightness=0.72 if "pluck" in bp["lead_name"].lower() else 0.62,
                        overwrite=overwrite,
                    )
            else:
                _synthesize_sketch_slot(
                    audio_synth,
                    target_wav,
                    bp["kit"][slot],
                    root_note=root_808_note if slot == "808" else None,
                    overwrite=overwrite,
                )
            kit_files[slot] = str(target_wav)
    else:
        for slot, target_wav in guarded_kit_paths.items():
            kit_files[slot] = str(target_wav)

    # 2. Compose musical patterns across `bars`: drums (2-bar phrasing, triplet rolls, clean fills),
    #    style-authentic basslines in the sub sweet spot, voice-led chords, and
    #    octave-folded in-scale genre-distinct motif counter-melody.
    chord_degrees: tuple[int, ...] = bp["chords"]
    voicings = _voice_lead_progression(
        root_pc,
        scale_steps,
        chord_degrees,
        seventh=bool(bp["seventh"]),
        ninth=bool(bp.get("ninth")),
        eleventh=bool(bp.get("eleventh")),
    )
    chord_span = 2 if bars >= 4 else 1
    beats_per_bar = 4.0
    ticks_per_bar = _DEFAULT_PPQ * 4

    drum_notes: list[dict[str, Any]] = []
    bass_notes: list[dict[str, Any]] = []
    chord_notes: list[dict[str, Any]] = []
    motif_notes: list[dict[str, Any]] = []

    def _bar_chord_idx(b: int) -> int:
        return (b // chord_span) % len(voicings)

    def _degree_root_808(deg: int) -> int:
        # Fold strictly into sub sweet spot MIDI 28..40 (E1..E2, 41.2..82.4 Hz) — never honky A2 (110 Hz).
        semi = scale_steps[deg % len(scale_steps)]
        midi = root_808_midi + semi
        while midi > 40:
            midi -= 12
        while midi < 28:
            midi += 12
        return midi

    default_fill_steps = ((13.0, 0.65), (14.0, 0.78), (15.0, 0.88), (15.5, 0.92))
    fill_steps = bp.get("fill_steps", default_fill_steps)
    bass_pattern = bp.get("bass_pattern")
    chord_rhythm = bp.get("chord_rhythm")

    for b in range(bars):
        is_b_bar = (b % 2) == 1
        is_fill_bar = (b % 4) == 3 or (b == bars - 1 and bars >= 4)
        k_steps = bp["kick_steps_b"] if is_b_bar else bp["kick_steps"]
        s_steps = bp["snare_steps_b"] if is_b_bar else bp["snare_steps"]
        c_steps = bp.get("clap_steps_b", bp["clap_steps"]) if is_b_bar else bp["clap_steps"]
        h_steps = bp.get("hat_steps_b", bp["hat_steps"]) if is_b_bar else bp["hat_steps"]

        for step, vel in k_steps:
            drum_notes.append({
                "channel": 0, "midi": 60, "start_bar": b + step / 16.0, "length_bars": 1.0 / 16.0, "velocity": vel,
            })
        # Clear any conflicting late ghost snare (e.g. boom_bap step 15.15) before turnaround fills (zero flam!).
        for step, vel in s_steps:
            if is_fill_bar and step >= 13.0:
                continue
            drum_notes.append({
                "channel": 1, "midi": 60, "start_bar": b + step / 16.0, "length_bars": 1.0 / 16.0, "velocity": vel,
            })
        for step, vel in c_steps:
            drum_notes.append({
                "channel": 2, "midi": 60, "start_bar": b + step / 16.0, "length_bars": 1.0 / 16.0, "velocity": vel,
            })
        for idx_h, h_item in enumerate(h_steps):
            if len(h_item) == 3:
                step_h, vel_h, midi_h = float(h_item[0]), float(h_item[1]), int(h_item[2])
            else:
                step_h, vel_h, midi_h = float(h_item[0]), float(h_item[1]), 60
            nxt_h = float(h_steps[idx_h + 1][0]) if idx_h + 1 < len(h_steps) else 16.0
            gap_h = max(1.0 / 3.0, nxt_h - step_h)
            hat_len_bars = (1.0 / 24.0) if gap_h < 0.85 else (1.0 / 16.0)
            drum_notes.append({
                "channel": 3, "midi": midi_h, "start_bar": b + step_h / 16.0,
                "length_bars": hat_len_bars, "velocity": vel_h,
            })
        for step, vel in bp["ohat_steps"]:
            drum_notes.append({
                "channel": 4, "midi": 60, "start_bar": b + step / 16.0, "length_bars": 2.0 / 16.0, "velocity": vel,
            })
        if is_fill_bar:
            # Turnaround snare/rim fill in the last beat of bar 4 / bar 8 (no conflict with cleared ghost snares).
            for f_step, f_vel in fill_steps:
                drum_notes.append({
                    "channel": 1, "midi": 60, "start_bar": b + f_step / 16.0, "length_bars": 0.5 / 16.0, "velocity": f_vel,
                })

        # Style-authentic bassline (+ strictly carrier-bounded musical FL slide notes when enabled).
        c_idx = _bar_chord_idx(b)
        deg = chord_degrees[c_idx]
        bass_midi = _degree_root_808(deg)
        next_bass = _degree_root_808(chord_degrees[(c_idx + 1) % len(chord_degrees)]) if is_b_bar else bass_midi
        fifth_m = bass_midi + 7 if ((bass_midi + 7 - root_pc) % 12 in scale_steps) else (bass_midi + 12)
        oct_m = bass_midi + 12

        if style_key == "house":
            b_hits = [(2.0, 2.0, bass_midi), (6.0, 2.0, bass_midi), (10.0, 2.0, bass_midi), (14.0, 2.0, fifth_m)]
        elif bp.get("reese_bass"):
            # Sustained 2-step rolling DnB Reese/Sub bass anchored to chord roots.
            b_hits = [(0.0, 10.0, bass_midi), (10.0, 6.0, next_bass)]
        elif bass_pattern == "amapiano":
            # Syncopated pitched log-drum pocket with South African rolling double-taps on B bars.
            if is_b_bar:
                b_hits = [
                    (0.0, 2.0, bass_midi),
                    (3.0, 2.0, bass_midi),
                    (6.0, 1.5, fifth_m),
                    (7.5, 1.5, oct_m),
                    (10.0, 2.0, bass_midi),
                    (12.5, 1.5, next_bass),
                    (14.0, 2.0, next_bass),
                ]
            else:
                b_hits = [
                    (0.0, 2.0, bass_midi),
                    (3.0, 2.0, bass_midi),
                    (6.0, 2.0, fifth_m),
                    (10.0, 2.0, bass_midi),
                    (14.0, 2.0, fifth_m),
                ]
        elif bass_pattern == "afrobeats":
            # Warm syncopated sub bass aligned with tresillo / clave groove.
            if is_b_bar:
                b_hits = [
                    (0.0, 3.0, bass_midi),
                    (6.0, 3.0, bass_midi),
                    (10.0, 2.0, fifth_m),
                    (12.0, 4.0, next_bass),
                ]
            else:
                b_hits = [
                    (0.0, 3.0, bass_midi),
                    (6.0, 4.0, bass_midi),
                    (12.0, 4.0, fifth_m),
                ]
        elif bass_pattern == "uk_garage":
            # Bouncy 2-step UKG sub/organ bass with swung skips and octave pops.
            if is_b_bar:
                b_hits = [
                    (0.0, 2.0, bass_midi),
                    (3.22, 2.0, oct_m),
                    (6.22, 2.5, bass_midi),
                    (10.22, 2.5, next_bass),
                    (13.22, 2.5, next_bass),
                ]
            else:
                b_hits = [
                    (0.0, 2.0, bass_midi),
                    (3.22, 2.5, fifth_m),
                    (6.22, 2.5, bass_midi),
                    (10.22, 3.0, bass_midi),
                    (14.22, 1.5, fifth_m),
                ]
        elif bass_pattern == "melodic_techno":
            # Hypnotic rolling 16th bass leaving kick downbeats (0, 4, 8, 12) breathing cleanly.
            b_hits = []
            for beat_i in range(4):
                base_s = beat_i * 4.0
                for sub_s in (1.0, 2.0, 3.0):
                    step_pos = base_s + sub_s
                    pitch = oct_m if (is_b_bar and step_pos == 15.0) else (
                        fifth_m if (step_pos == 11.0 and not is_b_bar) else bass_midi
                    )
                    b_hits.append((step_pos, 0.85, pitch))
        elif bass_pattern == "rnb_neosoul":
            # Warm smooth laid-back bass with Dilla micro-swing and bar-B turnaround lead-in.
            if is_b_bar:
                b_hits = [
                    (0.0, 6.24, bass_midi),
                    (6.24, 3.76, fifth_m),
                    (10.0, 4.24, bass_midi),
                    (14.24, 1.76, next_bass),
                ]
            else:
                b_hits = [
                    (0.0, 6.24, bass_midi),
                    (6.24, 3.76, bass_midi),
                    (10.0, 6.0, bass_midi),
                ]
        else:
            sorted_k = sorted(k_steps, key=lambda item: item[0])
            b_hits = []
            for idx_k, (st, _v) in enumerate(sorted_k):
                nxt = sorted_k[idx_k + 1][0] if idx_k + 1 < len(sorted_k) else 16.0
                dur_st = max(1.5, min(8.0, nxt - st))
                note_m = bass_midi if idx_k < len(sorted_k) - 1 else next_bass
                b_hits.append((float(st), float(dur_st), int(note_m)))

        # Emit carrier bass notes with exact tick coordinates so slides clamp strictly inside parent carriers.
        bar_base_tick = b * ticks_per_bar
        emitted_carriers: list[tuple[int, int, int, int]] = []  # (start_t, end_t, next_t, midi)
        for idx_b, (st, dur_st, note_m) in enumerate(b_hits):
            s_tick = bar_base_tick + int(round(st * ticks_per_bar / 16.0))
            nxt_st = b_hits[idx_b + 1][0] if idx_b + 1 < len(b_hits) else 16.0
            nxt_tick = bar_base_tick + int(round(nxt_st * ticks_per_bar / 16.0))
            min_len = 18 if bass_pattern == "melodic_techno" else 24
            len_tick = max(min_len, min(int(round(dur_st * ticks_per_bar / 16.0)), max(min_len, nxt_tick - s_tick)))
            b_vel = (
                (0.76 if int(round(st)) % 4 == 1 else (0.86 if int(round(st)) % 4 == 2 else 0.72))
                if bass_pattern == "melodic_techno"
                else 0.90
            )
            bass_notes.append({
                "channel": 5,
                "midi": note_m,
                "position_ticks": s_tick,
                "length_ticks": len_tick,
                "velocity": b_vel,
                "color": 0,
            })
            emitted_carriers.append((s_tick, s_tick + len_tick, nxt_tick, note_m))

        if bp["slide_808"] and is_b_bar and emitted_carriers:
            # Pick the last carrier with >= 72 ticks (~3 sixteenths), else the longest carrier in the bar.
            carrier = next(
                (c for c in reversed(emitted_carriers) if (c[1] - c[0]) >= 72),
                max(emitted_carriers, key=lambda c: c[1] - c[0]),
            )
            c_start_t, c_end_t, c_next_t, c_midi = carrier
            max_slide_end = min(c_end_t, c_next_t) - 1  # strictly <= next_note_start - 1 tick!
            # Prefer a 1-to-2 sixteenth glide strictly inside the parent carrier note.
            slide_start_t = max(c_start_t + 12, max_slide_end - 48)
            slide_len_t = max_slide_end - slide_start_t
            if slide_len_t >= 12 and slide_start_t < max_slide_end:
                # Musical chord-tone/octave interval <= +12st relative to actual carrier (NEVER +13st!).
                prefer_oct = style_key == "uk_drill"
                fifth_in_scale = ((c_midi + 7 - root_pc) % 12) in scale_steps
                interval = 12 if (prefer_oct or not fifth_in_scale) else 7
                slide_target = min(64, c_midi + interval)
                bass_notes.append({
                    "channel": 5,
                    "midi": slide_target,
                    "position_ticks": slide_start_t,
                    "length_ticks": slide_len_t,
                    "velocity": 0.86,
                    "slide": True,
                    "color": 0,
                })

        # Voice-led chords placed at chord boundaries (or rhythmic stabs for house / UK garage).
        if b % chord_span == 0:
            dur_bars = float(min(chord_span, bars - b))
            for cm in voicings[c_idx]:
                if style_key == "house":
                    for stab_s, stab_d in ((0.0, 0.35), (0.375, 0.35), (0.75, 0.2)):
                        for sub_b in range(int(dur_bars)):
                            chord_notes.append({
                                "channel": 6, "midi": cm, "start_bar": b + sub_b + stab_s,
                                "length_bars": stab_d, "velocity": 0.70,
                            })
                elif chord_rhythm == "uk_garage":
                    for stab_s, stab_d in ((0.0, 0.22), (3.22 / 16.0, 0.16), (6.22 / 16.0, 0.20), (10.22 / 16.0, 0.22)):
                        for sub_b in range(int(dur_bars)):
                            chord_notes.append({
                                "channel": 6, "midi": cm, "start_bar": b + sub_b + stab_s,
                                "length_bars": stab_d, "velocity": 0.66,
                            })
                else:
                    chord_notes.append({
                        "channel": 6, "midi": cm, "start_bar": float(b),
                        "length_bars": max(0.25, dur_bars - 0.0625), "velocity": 0.68,
                    })

        # Genre-distinct counter-melody motif with octave-preserving folding (NEVER out-of-key E6 clamp!).
        oct_lift = 12 if (bars >= 8 and b >= bars // 2 and b % 2 == 1) else 0
        motif_grid = bp["motif_grid_b"] if is_b_bar else bp["motif_grid_a"]
        for m_step, s_idx, m_dur in motif_grid:
            semi = scale_steps[(deg + s_idx) % len(scale_steps)]
            m_midi = 72 + root_pc + semi + (oct_lift if oct_lift and s_idx >= 3 else 0)
            while m_midi > 84:
                m_midi -= 12
            while m_midi < 60:
                m_midi += 12
            motif_notes.append({
                "channel": 7,
                "midi": m_midi,
                "start_bar": b + m_step / 16.0,
                "length_bars": m_dur,
                "velocity": 0.72 if not is_b_bar else 0.76,
            })

    # Build melodic channel specs: real factory .fst graft when FL is installed,
    # clean key-tuned Pad/Bell/Cowbell Sampler WAV when headless or signature-synth driven.
    pad_spec: dict[str, Any]
    if pad_graft is not None:
        pad_spec = {
            "name": bp["pad_name"],
            "kind": "generator",
            "plugin": str(pad_graft.get("plugin") or "Sytrus"),
            "patch_graft": pad_graft,
            "volume_db": -5.5,
            "mixer_track": 7,
            "color": "#3DB7E8",
        }
        pad_source = "factory_fst"
    elif use_pad_sampler_fallback:
        pad_spec = {
            "name": bp["pad_name"],
            "kind": "sampler",
            "sample_path": kit_files["pad"],
            "root_note": pad_root_note,
            "volume_db": -5.5,
            "mixer_track": 7,
            "color": "#3DB7E8",
        }
        pad_source = "synth_sampler"
    else:
        pad_spec = {
            "name": bp["pad_name"],
            "kind": "generator",
            "plugin": "Sytrus",
            "volume_db": -5.5,
            "mixer_track": 7,
            "color": "#3DB7E8",
        }
        pad_source = "bare_generator"

    lead_spec: dict[str, Any]
    if lead_graft is not None:
        lead_spec = {
            "name": bp["lead_name"],
            "kind": "generator",
            "plugin": str(lead_graft.get("plugin") or "Sytrus"),
            "patch_graft": lead_graft,
            "volume_db": -5.0,
            "mixer_track": 8,
            "color": "#C95AE8",
        }
        lead_source = "factory_fst"
    elif use_lead_sampler_fallback:
        lead_spec = {
            "name": bp["lead_name"],
            "kind": "sampler",
            "sample_path": kit_files["lead"],
            "root_note": bell_root_note,
            "volume_db": -5.0 if lead_synth_spec is not None else -3.5,
            "mixer_track": 8,
            "color": "#C95AE8",
        }
        lead_source = "synth_sampler"
    else:
        lead_spec = {
            "name": bp["lead_name"],
            "kind": "generator",
            "plugin": "Sytrus",
            "volume_db": -5.0,
            "mixer_track": 8,
            "color": "#C95AE8",
        }
        lead_source = "bare_generator"

    snare_name = str(bp.get("snare_name") or "Snare")
    hat_name = str(bp.get("hat_name") or "Closed Hat")
    bass_name = str(bp.get("bass_name") or "808 Sub")
    channels: list[dict[str, Any]] = [
        {"name": "Kick", "kind": "sampler", "sample_path": kit_files["kick"], "mixer_track": 1, "color": "#E0533D", "cut_self": True},
        {"name": snare_name, "kind": "sampler", "sample_path": kit_files["snare"], "mixer_track": 2, "color": "#E8A33D"},
        {"name": "Clap", "kind": "sampler", "sample_path": kit_files["clap"], "mixer_track": 3, "color": "#E8C93D"},
        {"name": hat_name, "kind": "sampler", "sample_path": kit_files["hihat_closed"], "mixer_track": 4, "color": "#7FCF5A", "cut_group": 4, "cut_by": 4},
        {"name": "Open Hat", "kind": "sampler", "sample_path": kit_files["hihat_open"], "mixer_track": 5, "color": "#4FC79A", "cut_group": 5, "cut_by": 4},
        {"name": bass_name, "kind": "sampler", "sample_path": kit_files["808"], "mixer_track": 6, "color": "#8F5AE8", "cut_self": True, "root_note": root_808_note},
        pad_spec,
        lead_spec,
    ]

    patterns: list[dict[str, Any]] = [
        {"index": 1, "name": f"{bp['label']} Drums", "length_bars": float(bars), "notes": drum_notes},
        {"index": 2, "name": f"{bp['label']} Bass", "length_bars": float(bars), "notes": bass_notes},
        {"index": 3, "name": f"{bp['label']} Chords", "length_bars": float(bars), "notes": chord_notes},
        {"index": 4, "name": f"{bp['label']} Motif", "length_bars": float(bars), "notes": motif_notes},
    ]

    placements: list[dict[str, Any]] = [
        {"pattern": 1, "track": 1, "start_bar": 1.0, "length_bars": float(bars)},
        {"pattern": 2, "track": 2, "start_bar": 1.0, "length_bars": float(bars)},
        {"pattern": 3, "track": 3, "start_bar": 1.0, "length_bars": float(bars)},
        {"pattern": 4, "track": 4, "start_bar": 1.0, "length_bars": float(bars)},
    ]

    if bp["sidechain_auto"]:
        sc_pat = str(bp.get("sidechain_pattern") or "4x4")
        sc_depth = float(bp.get("sidechain_depth", 0.78))
        channels.append({
            "name": "Chords Sidechain",
            "kind": "automation_clip",
            "curve_preset": "sidechain_duck",
            "curve_params": {"pattern": sc_pat, "bars": float(bars), "depth": sc_depth, "ceiling": 0.8},
            "target": {"kind": "mixer_volume", "track": 7},
            "color": "#9858E0",
        })
        placements.append({"channel": 8, "track": 5, "start_bar": 1.0, "length_bars": float(bars)})

    # Gain-staged for zero clipping and true_peak_dbtp <= -1.2 dBTP across all 13 styles on
    # BOTH flp_preview (22050/44100 Hz, headless & grafted) AND real FL64.exe (factory Sytrus presets!).
    lead_trim_db = -9.2 if "lead" in bp["lead_name"].lower() else -6.6
    pad_trim_db = -6.2 if "supersaw" in bp["pad_name"].lower() else -5.4
    mixer_tracks: dict[str, Any] = {
        "1": {"name": "Kick", "volume_db": -8.2},
        "2": {"name": snare_name, "volume_db": -6.2},
        "3": {"name": "Clap", "volume_db": -7.2},
        "4": {"name": hat_name, "volume_db": -6.8, "pan": -0.12},
        "5": {"name": "Open Hat", "volume_db": -8.0, "pan": 0.14},
        "6": {"name": bass_name, "volume_db": -6.8},
        "7": {"name": bp["pad_name"], "volume_db": pad_trim_db},
        "8": {"name": bp["lead_name"], "volume_db": lead_trim_db, "pan": 0.08},
    }
    for tr_key, ov in (bp.get("mixer_overrides") or {}).items():
        if tr_key in mixer_tracks and isinstance(ov, dict):
            mixer_tracks[tr_key] = {**mixer_tracks[tr_key], **ov}

    # Kick (1) -> 808/Reese/Log Drum (6) 0.0 sidechain route!
    mixer_routes = [{"src": 1, "dst": 6, "sidechain": True}]

    built = build_flp(
        out_file,
        tempo=eff_bpm,
        title=f"{bp['label']} Sketch ({root} {scale_name})",
        author="fLMCP",
        genre=bp["label"],
        channels=channels,
        patterns=patterns,
        placements=placements,
        markers=[{"name": "Loop", "bar": 1.0}],
        track_names={"1": "Drums", "2": "808", "3": "Chords", "4": "Motif"},
        mixer_tracks=mixer_tracks,
        mixer_routes=mixer_routes,
        overwrite=overwrite,
        dry_run=dry_run,
        auto_graft_factory=auto_graft_factory,
    )

    preview_res: dict[str, Any] | None = None
    if include_preview and not dry_run:
        from . import flp_preview

        preview_res = flp_preview.render_flp_preview(
            out_file,
            output_path=preview_wav,
            overwrite=overwrite,
            sample_rate=preview_sample_rate,
            max_seconds=30.0,
            emulate_sidechain=True,
        )

    # Compact bar-based motif notes (up to 32 notes) for 0-extra-call handoff into `compose_variations`.
    handoff_src = motif_notes if motif_notes else chord_notes
    compact_motif_notes: list[dict[str, Any]] = [
        {
            "midi": int(n["midi"]),
            "time_bars": round(float(n["start_bar"]), 5),
            "length_bars": round(float(n["length_bars"]), 5),
            "velocity": round(float(n["velocity"]), 3),
        }
        for n in handoff_src[:32]
    ]

    elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
    dry_summary = (
        f"dry_run=True (no files written; pass dry_run=False to compile) — "
        f"verified {bars}-bar {bp['label']} sketch ({root} {scale_name}, {eff_bpm:g} BPM) in {elapsed_ms:.0f} ms."
    )
    compiled_summary = (
        f"Compiled {bars}-bar {bp['label']} sketch ({root} {scale_name}, {eff_bpm:g} BPM) "
        f"in {elapsed_ms:.0f} ms. Open the `.flp` in FL Studio or audition the rendered preview WAV."
    )
    return {
        "ok": True,
        "dry_run": dry_run,
        "style": style_key,
        "label": bp["label"],
        "key": root,
        "scale": scale_name,
        "root_808_note": root_808_note,
        "bpm": eff_bpm,
        "bars": bars,
        "beats_per_bar": beats_per_bar,
        "motif_notes": compact_motif_notes,
        "preview_sample_rate": preview_sample_rate,
        "melodic_sources": {"pad": pad_source, "lead": lead_source},
        "output_path": str(out_file),
        "kit_dir": str(eff_kit_dir),
        "kit_files": kit_files,
        "bytes": built["bytes"],
        "verified": built["verified"],
        "warnings": built["warnings"],
        "preview": preview_res,
        "elapsed_ms": elapsed_ms,
        "summary": dry_summary if dry_run else compiled_summary,
        "hint": dry_summary if dry_run else compiled_summary,
    }


# ---------------------------------------------------------------------------
# Shared FLP inspection, odd-meter automation, read-only & extended-tx helpers
# ---------------------------------------------------------------------------


def _numeric_sort_key(key: str) -> tuple[int, int, str]:
    try:
        return (0, int(key), key)
    except ValueError:
        return (1, 0, key)


def _read_flp_bytes(path: Path) -> bytes:
    """Read an `.flp` file bounded by `flp_parser._MAX_BYTES` without unbounded `read_bytes()`."""
    max_bytes = flp_parser._MAX_BYTES
    size = path.stat().st_size
    if size > max_bytes:
        raise ValueError("source_path exceeds the 256 MiB FLP limit")
    with path.open("rb") as fh:
        data = read_bounded(fh, max_bytes, size)
    if len(data) > max_bytes:
        raise ValueError("source_path exceeds the 256 MiB FLP limit")
    return data


def summarize_inspect_flp(
    res: dict[str, Any],
    *,
    path: str | Path | None = None,
    include_notes: bool = False,
    pattern_index: int | None = None,
    include_clips: bool = False,
    clip_summary_threshold: int = 60,
    sample_clip_limit: int = 12,
) -> dict[str, Any]:
    """Compact an `inspect_flp()` payload: summarize pattern notes and large (>60) clip lists."""
    if not res.get("ok"):
        return res

    copied = dict(res)
    quarter_ppq = float(int(res.get("ppq") or _DEFAULT_PPQ))
    if path is not None:
        try:
            p = Path(path).expanduser()
            if p.is_file():
                quarter_ppq = effective_quarter_ppq(_read_flp_bytes(p))
        except (OSError, ValueError):
            pass
    bpb = derive_beats_per_bar(res)
    ticks_per_bar = quarter_ppq * bpb

    if isinstance(res.get("patterns"), list) and not (include_notes and pattern_index is None):
        new_patterns: list[dict[str, Any]] = []
        for pat in res["patterns"]:
            if not isinstance(pat, dict):
                new_patterns.append(pat)
                continue
            keep = pattern_index is not None and pat.get("index") == pattern_index
            out = dict(pat)
            notes = pat.get("notes")
            if isinstance(notes, list):
                ch_used = sorted({int(n["channel"]) for n in notes if "channel" in n})
                midis = [int(n["midi"]) for n in notes if "midi" in n]
                max_end = max(
                    (int(n.get("position_ticks", 0)) + max(int(n.get("length_ticks", 0)), 1) for n in notes),
                    default=0,
                )
                out["note_count"] = len(notes)
                out["channels_used"] = ch_used
                out["pitch_range"] = [min(midis), max(midis)] if midis else None
                out["length_bars"] = round(max_end / ticks_per_bar, 3) if ticks_per_bar > 0 else 0.0
                if not keep:
                    out.pop("notes", None)
            elif not keep:
                out.pop("notes", None)
                out.setdefault("note_count", 0)
                out.setdefault("channels_used", [])
                out.setdefault("pitch_range", None)
                out.setdefault("length_bars", 0.0)
            new_patterns.append(out)
        copied["patterns"] = new_patterns

    lean_metadata = not include_notes and pattern_index is None
    if lean_metadata:
        raw_mt = copied.get("mixer_tracks")
        if isinstance(raw_mt, list):
            copied["mixer_track_count"] = len(raw_mt)
            copied["mixer_tracks"] = [
                mt for mt in raw_mt
                if not isinstance(mt, dict) or mt.get("index") == 0 or mt.get("name") or mt.get("slots")
            ]

    raw_arrs = copied.get("arrangements")
    if isinstance(raw_arrs, list):
        total_clips = sum(
            len(a["clips"])
            for a in raw_arrs
            if isinstance(a, dict) and isinstance(a.get("clips"), list)
        )
        summarize_clips = (not include_clips) and (total_clips > clip_summary_threshold)
        new_arrs: list[Any] = []
        for a in raw_arrs:
            if not isinstance(a, dict):
                new_arrs.append(a)
                continue
            out_a = dict(a)
            if lean_metadata and isinstance(out_a.get("tracks"), list):
                out_a["tracks"] = [
                    t for t in out_a["tracks"]
                    if not isinstance(t, dict) or t.get("name")
                ]
            if summarize_clips and isinstance(out_a.get("clips"), list):
                clips = out_a.pop("clips")
                by_track: dict[str, int] = {}
                by_pattern: dict[str, int] = {}
                for c in clips:
                    if not isinstance(c, dict):
                        continue
                    tr = c.get("track")
                    if tr is not None:
                        tk = str(tr)
                        by_track[tk] = by_track.get(tk, 0) + 1
                    pat = c.get("pattern")
                    if pat is not None:
                        pk = str(pat)
                        by_pattern[pk] = by_pattern.get(pk, 0) + 1
                out_a["clip_count"] = len(clips)
                out_a["clips_omitted"] = True
                out_a["clips_by_track"] = dict(sorted(by_track.items(), key=lambda kv: _numeric_sort_key(kv[0])))
                out_a["clips_by_pattern"] = dict(sorted(by_pattern.items(), key=lambda kv: _numeric_sort_key(kv[0])))
                out_a["sample_clips"] = clips[:sample_clip_limit]
            new_arrs.append(out_a)
        copied["arrangements"] = new_arrs

    return copied


def resolve_arrange_beats_per_bar(source_path: str | Path, beats_per_bar: float | None) -> float:
    """Resolve `beats_per_bar` (auto-derived from `source_path` when None) scaled to FL's `ev 18` clock."""
    raw: bytes | None = None
    try:
        src = Path(source_path).expanduser()
        if src.is_file():
            raw = _read_flp_bytes(src)
    except OSError:
        raw = None

    if beats_per_bar is None:
        if raw is not None:
            info = flp_parser._inspect(raw)
            eff_bpb = derive_beats_per_bar(info)
        else:
            eff_bpb = 4.0
    else:
        if isinstance(beats_per_bar, bool) or not isinstance(beats_per_bar, (int, float)):
            raise ValueError(f"beats_per_bar must be a number, got {beats_per_bar!r}")
        eff_bpb = float(beats_per_bar)
        if not math.isfinite(eff_bpb) or not 0.25 <= eff_bpb <= 32.0:
            raise ValueError(f"beats_per_bar must be between 0.25 and 32, got {beats_per_bar!r}")

    scale = fl_clock_scale(raw) if raw is not None else 1.0
    return eff_bpb * scale


def _compact_points_preview(
    points: list[dict[str, Any]],
    beats_per_bar: float,
) -> list[dict[str, float]]:
    """Build a compact `(bar, value)` preview: first 4 + last 2 points (or all if <= 6)."""
    if not points:
        return []
    bpb = beats_per_bar if beats_per_bar > 0 else 4.0
    normalized: list[dict[str, float]] = []
    pos_beats = 0.0
    for pt in points:
        if not isinstance(pt, dict):
            continue
        if "bar" in pt and pt["bar"] is not None:
            bar_v = float(pt["bar"])
            pos_beats = bar_v * bpb
        elif "time_bars" in pt and pt["time_bars"] is not None:
            bar_v = float(pt["time_bars"])
            pos_beats = bar_v * bpb
        elif "position_beats" in pt and pt["position_beats"] is not None:
            pos_beats = float(pt["position_beats"])
            bar_v = pos_beats / bpb
        elif "delta_beats" in pt and pt["delta_beats"] is not None:
            pos_beats += float(pt["delta_beats"])
            bar_v = pos_beats / bpb
        else:
            bar_v = pos_beats / bpb
        val_v = float(pt.get("value", 0.0))
        normalized.append({"bar": round(bar_v, 4), "value": round(val_v, 4)})
    if len(normalized) <= 6:
        return normalized
    return [*normalized[:4], *normalized[-2:]]


def prepare_add_automation_args(
    source_path: str | Path,
    *,
    points: list[dict[str, Any]] | None,
    curve_preset: str | None,
    curve_params: dict[str, Any] | None,
    bars: float | None,
    beats_per_bar: float | None,
) -> tuple[list[dict[str, Any]] | None, str | None, float, float, list[dict[str, float]]]:
    """Auto-derive `beats_per_bar` + FL clock scaling and compact `points_preview` for `project_flp_add_automation`."""
    from . import flp_automation

    raw: bytes | None = None
    try:
        src = Path(source_path).expanduser()
        if src.is_file():
            raw = _read_flp_bytes(src)
    except OSError:
        raw = None

    valid_flp = raw is not None and len(raw) >= 22 and raw[:4] == b"FLhd"
    if beats_per_bar is None:
        eff_bpb = derive_beats_per_bar(flp_parser._inspect(raw)) if valid_flp else 4.0
    else:
        if isinstance(beats_per_bar, bool) or not isinstance(beats_per_bar, (int, float)):
            raise ValueError(f"beats_per_bar must be a number, got {beats_per_bar!r}")
        eff_bpb = float(beats_per_bar)
        if not math.isfinite(eff_bpb) or not 0.25 <= eff_bpb <= 32.0:
            raise ValueError(f"beats_per_bar must be between 0.25 and 32, got {beats_per_bar!r}")

    scale = fl_clock_scale(raw) if valid_flp else 1.0
    fl_bpb = eff_bpb * scale

    if curve_preset is not None and points is None:
        spec: dict[str, Any] = {"curve_preset": curve_preset}
        if curve_params is not None:
            spec["curve_params"] = dict(curve_params)
        if bars is not None:
            spec["bars"] = bars
        resolved = flp_automation.resolve_automation_points(spec, beats_per_bar=eff_bpb)
        return resolved, None, eff_bpb, fl_bpb, _compact_points_preview(resolved, eff_bpb)

    if points is not None and curve_preset is None and isinstance(points, list) and points:
        preview = _compact_points_preview(points, eff_bpb)
        if abs(scale - 1.0) > 1e-6:
            scaled_pts: list[dict[str, Any]] = []
            for pt in points:
                if not isinstance(pt, dict):
                    scaled_pts.append(pt)
                    continue
                p_copy = dict(pt)
                if "position_beats" in p_copy and p_copy["position_beats"] is not None:
                    p_copy["position_beats"] = float(p_copy["position_beats"]) * scale
                if "delta_beats" in p_copy and p_copy["delta_beats"] is not None:
                    p_copy["delta_beats"] = float(p_copy["delta_beats"]) * scale
                scaled_pts.append(p_copy)
            return scaled_pts, None, eff_bpb, fl_bpb, preview
        return points, None, eff_bpb, fl_bpb, preview

    return points, curve_preset, eff_bpb, fl_bpb, []


def is_file_read_only(path: str | Path) -> bool:
    """Return True when `path` exists and is marked read-only on disk (Windows attrib or POSIX mode)."""
    import stat
    import sys

    p = Path(path)
    try:
        if not p.exists():
            return False
        if sys.platform == "win32":
            import ctypes

            attrs = ctypes.windll.kernel32.GetFileAttributesW(str(p))
            if attrs != 0xFFFFFFFF and (attrs & 0x1):  # FILE_ATTRIBUTE_READONLY
                return True
            return not bool(p.stat().st_mode & stat.S_IWRITE)
        mode = p.stat().st_mode
        if not (mode & (stat.S_IWUSR | stat.S_IWGRP | stat.S_IWOTH)):
            return True
        return not os.access(p, os.W_OK)
    except OSError:
        return False


def read_only_hint(path: str | Path) -> str:
    """Clear platform-appropriate guidance to clear read-only attributes or save a sibling copy."""
    import sys

    p = str(path)
    if sys.platform == "win32":
        return (
            f"Target file '{p}' is read-only. Clear the read-only attribute with "
            f'`attrib -R "{p}"` (or pass allow_inplace_update=False to write a sibling copy).'
        )
    return (
        f"Target file '{p}' is read-only. Make it writable with "
        f'`chmod u+w "{p}"` (or pass allow_inplace_update=False to write a sibling copy).'
    )


def compile_tx_with_extensions(
    tx: Any,
    workdir: Path,
    *,
    tx_pkg: Any,
) -> tuple[bytes, dict[str, Any], Path, Path]:
    """Ordered transaction compiler supporting `set_mixer_tracks` and non-`/4` FL clock scaling."""
    if not tx.ops:
        raise ValueError("Nothing queued in this transaction")
    stem = tx_pkg._safe_stem(tx.path.stem)
    base = workdir / f"base_{stem}.flp"
    staged = workdir / f"staged_{stem}.flp"
    base.write_bytes(tx.base_bytes)
    base_info = tx_pkg.flp_parser.inspect_flp(base)
    if not base_info.get("ok"):
        raise ValueError(f"Base project can't be parsed: {base_info.get('error')}")

    post_build_ops = tx_pkg._POST_BUILD_OPS
    runs: list[tuple[str, int, list[dict[str, Any]]]] = []
    for idx, entry in enumerate(tx.ops):
        op = entry["op"]
        kind = "mixer" if op == "set_mixer_tracks" else ("post" if op in post_build_ops else "build")
        if runs and runs[-1][0] == kind and kind != "mixer":
            runs[-1][2].append(entry)
        else:
            runs.append((kind, idx, [entry]))

    current_data = tx.base_bytes
    built: dict[str, Any] = {}
    all_edits: list[dict[str, Any]] = []
    all_warnings: list[str] = []
    seen_warnings: set[str] = set()
    last_was_build = False

    for run_idx, (kind, start_idx, run_ops) in enumerate(runs):
        if kind == "mixer":
            payload = run_ops[0]["payload"]
            run_in = base if run_idx == 0 else (workdir / f"run_{run_idx}_in_{stem}.flp")
            if run_idx > 0:
                run_in.write_bytes(current_data)
            run_out = workdir / f"run_{run_idx}_out_{stem}.flp"
            built = tx_pkg.flp_builder.build_flp(
                run_out,
                source_path=run_in,
                mixer_tracks=payload["mixer_tracks"],
                beats_per_bar=tx.beats_per_bar,
                overwrite=True,
                dry_run=False,
            )
            for w in built.get("warnings") or ():
                if isinstance(w, str) and w and w not in seen_warnings:
                    seen_warnings.add(w)
                    all_warnings.append(w)
            current_data = run_out.read_bytes()
            all_edits.append({
                "position": start_idx + 1,
                "op": "set_mixer_tracks",
                "tracks": sorted(payload["mixer_tracks"].keys(), key=_numeric_sort_key),
            })
            last_was_build = True
        elif kind == "build":
            cur_info = base_info if run_idx == 0 else tx_pkg.flp_parser._inspect(current_data)
            cur_channels = max((int(c["index"]) for c in cur_info.get("channels", [])), default=-1) + 1
            q_ppq = max(1, int(round(effective_quarter_ppq(current_data))))
            kw = tx_pkg._compile_kwargs(
                run_ops,
                base_channel_count=cur_channels,
                ppq=q_ppq,
                beats_per_bar=tx.beats_per_bar,
            )
            tx_pkg._check_pattern_conflicts(cur_info, kw["patterns"])
            if tx_pkg._has_build_ops(kw):
                run_in = base if run_idx == 0 else (workdir / f"run_{run_idx}_in_{stem}.flp")
                if run_idx > 0:
                    run_in.write_bytes(current_data)
                run_out = workdir / f"run_{run_idx}_out_{stem}.flp"
                built = tx_pkg.flp_builder.build_flp(
                    run_out,
                    source_path=run_in,
                    beats_per_bar=tx.beats_per_bar,
                    overwrite=True,
                    dry_run=False,
                    **kw,
                )
                for w in built.get("warnings") or ():
                    if isinstance(w, str) and w and w not in seen_warnings:
                        seen_warnings.add(w)
                        all_warnings.append(w)
                current_data = run_out.read_bytes()
                last_was_build = True
        else:
            scale = fl_clock_scale(current_data)
            current_data, edits = tx_pkg._apply_post_build_ops(
                current_data,
                run_ops,
                beats_per_bar=tx.beats_per_bar * scale,
                start_position=start_idx,
            )
            all_edits.extend(edits)
            last_was_build = False

    staged.write_bytes(current_data)
    if not last_was_build or not built:
        info = tx_pkg.flp_parser._inspect(current_data)
        built = {**built, "bytes": len(current_data), "verified": verified_summary(info)}
    if all_edits:
        built = {**built, "edits": all_edits}
    built = {**built, "warnings": all_warnings}
    check = tx_pkg.flp_parser.inspect_flp(staged)
    if not check.get("ok"):
        raise ValueError(f"Staged project failed verification: {check.get('error')}")
    if check.get("warnings"):
        raise ValueError(f"Staged project verification warnings: {check['warnings']}")
    return current_data, built, base, staged
