"""Role-based multi-track mix balancing and live solo multi-stem bounce.

* ``ROLE_BALANCE_PROFILES`` defines calibrated short-term LUFS role offsets across
  7 genres (``trap``, ``house``, ``dnb``, ``pop``, ``hiphop``, ``rock``, ``electronic``)
  relative to each genre's anchor role (``kick`` or ``vocal``).
* ``infer_mixer_roles`` maps active FL Studio mixer tracks to canonical roles
  (preferring project memory roles before falling back to track/channel heuristics).
* ``plan_role_balance`` computes bounded dB fader moves with Master anti-clipping
  headroom preservation and detects the worst overlapping role pair to recommend
  ``auto_unmask`` and/or sidechain ducking.
* ``balance_mix_live`` solos each active role track/bus, captures live audio (defaulting
  to strict FL-only isolation), derives optional reference ratios from a reference file
  or pre-split stems, plans bounded moves, and optionally applies them while restoring
  original solo/mute/transport state unconditionally.
* ``bounce_live_stems`` solos active mixer tracks one-by-one into sanitized
  ``<index>_<name>.wav`` files with optional peak normalization, BS.1770 loudness
  reports, and an atomic ``stems_manifest.json``.

Heavy optional audio dependencies (``numpy``, ``scipy``, ``soundfile``) are imported
strictly lazily inside functions so the core MCP server starts without ``[audio]``.
"""

from __future__ import annotations

import inspect
import json
import logging
import math
import os
import re
import tempfile
import time
from collections import deque
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Literal

log = logging.getLogger(__name__)

MAX_STEM_BOUNCE_SECONDS = 480.0
MAX_STEM_TAIL_SECONDS = 10.0

# FL Studio fader maximum gain (+5.60 dB at position 1.0, unity 0.0 dB at 0.8).
_FL_FADER_CURVE = 2.9974
_FL_FADER_UNITY = 0.8
FL_FADER_MAX_DB = round(20.0 * math.log10(math.expm1(_FL_FADER_CURVE) / math.expm1(_FL_FADER_CURVE * _FL_FADER_UNITY)), 2)
FL_FADER_MIN_DB = -60.0

_PLAY_SETTLE_SEC = 0.08
_RESERVED_WINDOWS_NAMES = {
    "CON", "PRN", "AUX", "NUL",
    *(f"{prefix}{d}" for prefix in ("COM", "LPT") for d in "0123456789"),
}

CANONICAL_ROLES: tuple[str, ...] = (
    "kick",
    "bass_808",
    "drums",
    "vocal",
    "lead",
    "chords_pad",
    "fx_perc",
)

# Role precedence used when choosing primary vs secondary in unmask recommendations.
_ROLE_PRIORITY: dict[str, int] = {
    "vocal": 0,
    "kick": 1,
    "drums": 2,
    "bass_808": 3,
    "lead": 4,
    "chords_pad": 5,
    "fx_perc": 6,
}

# Calibrated relative short-term LUFS offsets (dB relative to anchor = 0.0 dB).
ROLE_BALANCE_PROFILES: dict[str, dict[str, Any]] = {
    "trap": {
        "description": "Modern trap: hard kick anchor, dominant 808 right underneath, upfront vocal, tucked pads.",
        "anchor": "kick",
        "max_master_peak_dbfs": -1.0,
        "role_offsets_db": {
            "kick": 0.0,
            "bass_808": -1.0,
            "drums": -2.5,
            "vocal": 1.0,
            "lead": -4.0,
            "chords_pad": -6.5,
            "fx_perc": -8.5,
        },
        "clash_pairs": [("kick", "bass_808"), ("vocal", "lead"), ("bass_808", "chords_pad")],
    },
    "house": {
        "description": "Club house: punchy 4-on-the-floor kick anchor, tight sub-bass, energetic tops and chords.",
        "anchor": "kick",
        "max_master_peak_dbfs": -1.0,
        "role_offsets_db": {
            "kick": 0.0,
            "bass_808": -2.0,
            "drums": -2.0,
            "vocal": -0.5,
            "lead": -3.0,
            "chords_pad": -5.0,
            "fx_perc": -7.5,
        },
        "clash_pairs": [("kick", "bass_808"), ("vocal", "lead"), ("bass_808", "chords_pad")],
    },
    "dnb": {
        "description": "Drum & Bass: loud breakbeat drums, heavy sub/Reese beside the kick, atmospheric pads.",
        "anchor": "kick",
        "max_master_peak_dbfs": -1.0,
        "role_offsets_db": {
            "kick": 0.0,
            "bass_808": -0.5,
            "drums": 0.5,
            "vocal": -1.0,
            "lead": -3.0,
            "chords_pad": -6.0,
            "fx_perc": -7.0,
        },
        "clash_pairs": [("kick", "bass_808"), ("drums", "lead"), ("vocal", "lead")],
    },
    "pop": {
        "description": "Commercial pop: vocal-anchored balance with clean kick/drums and supportive harmony.",
        "anchor": "vocal",
        "max_master_peak_dbfs": -1.0,
        "role_offsets_db": {
            "vocal": 0.0,
            "kick": -1.5,
            "bass_808": -3.0,
            "drums": -2.5,
            "lead": -3.5,
            "chords_pad": -5.0,
            "fx_perc": -8.0,
        },
        "clash_pairs": [("vocal", "lead"), ("vocal", "chords_pad"), ("kick", "bass_808")],
    },
    "hiphop": {
        "description": "Hip-hop / boom-bap: punchy kick & snare pocket, warm bass, forward vocal delivery.",
        "anchor": "kick",
        "max_master_peak_dbfs": -1.0,
        "role_offsets_db": {
            "kick": 0.0,
            "bass_808": -2.0,
            "drums": -1.0,
            "vocal": 1.5,
            "lead": -4.5,
            "chords_pad": -5.5,
            "fx_perc": -9.0,
        },
        "clash_pairs": [("kick", "bass_808"), ("vocal", "lead"), ("vocal", "chords_pad")],
    },
    "rock": {
        "description": "Rock / indie: vocal-led balance with energetic kit, locked bass guitar, and full guitars/keys.",
        "anchor": "vocal",
        "max_master_peak_dbfs": -1.0,
        "role_offsets_db": {
            "vocal": 0.0,
            "kick": -2.0,
            "bass_808": -3.0,
            "drums": -1.0,
            "lead": -2.0,
            "chords_pad": -2.5,
            "fx_perc": -8.0,
        },
        "clash_pairs": [("vocal", "lead"), ("lead", "chords_pad"), ("kick", "bass_808")],
    },
    "electronic": {
        "description": "Electronic / EDM: driving kick anchor, full bass, bold synth leads and wide pads.",
        "anchor": "kick",
        "max_master_peak_dbfs": -1.0,
        "role_offsets_db": {
            "kick": 0.0,
            "bass_808": -1.5,
            "drums": -2.0,
            "vocal": -0.5,
            "lead": -1.5,
            "chords_pad": -4.0,
            "fx_perc": -6.5,
        },
        "clash_pairs": [("kick", "bass_808"), ("lead", "chords_pad"), ("vocal", "lead")],
    },
}

_PROFILE_ALIASES: dict[str, str] = {
    "modern_trap": "trap",
    "house_club": "house",
    "techno": "house",
    "drum_and_bass": "dnb",
    "streaming_pop": "pop",
    "hip_hop": "hiphop",
    "hip-hop": "hiphop",
    "hiphop_boom_bap": "hiphop",
    "boom_bap": "hiphop",
    "rock_master": "rock",
    "indie": "rock",
    "edm": "electronic",
    "electro": "electronic",
}

# Mapping from project_memory / common role labels to canonical roles.
_ROLE_SYNONYMS: dict[str, str] = {
    "kick": "kick",
    "kik": "kick",
    "bd": "kick",
    "bass_808": "bass_808",
    "808": "bass_808",
    "bass": "bass_808",
    "sub": "bass_808",
    "sub_bass": "bass_808",
    "drums": "drums",
    "drum": "drums",
    "snare": "drums",
    "clap": "drums",
    "hats": "drums",
    "hihat": "drums",
    "hihats": "drums",
    "vocal": "vocal",
    "vocals": "vocal",
    "vox": "vocal",
    "voice": "vocal",
    "lead": "lead",
    "arp": "lead",
    "melody": "lead",
    "synth": "lead",
    "chords_pad": "chords_pad",
    "chords": "chords_pad",
    "chord": "chords_pad",
    "pad": "chords_pad",
    "pads": "chords_pad",
    "keys": "chords_pad",
    "piano": "chords_pad",
    "guitar": "chords_pad",
    "strings": "chords_pad",
    "fx_perc": "fx_perc",
    "fx": "fx_perc",
    "sfx": "fx_perc",
    "perc": "fx_perc",
    "percussion": "fx_perc",
}

# Ordered heuristics: specific matches (kick, 808/bass, vocal, fx/perc, drums, specific lead,
# chords/pad) come before generic `synth` so e.g. "Synth Pad" resolves to `chords_pad`.
_HEURISTIC_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = tuple(
    (role, re.compile(pattern, re.IGNORECASE))
    for role, pattern in (
        ("kick", r"kick|\bkik\b|\bbd\b|bass[\s_-]?drum"),
        ("bass_808", r"808|\bbass\b|bass|\bsub\b|subbass|reese|boobass"),
        ("vocal", r"vocal|vox|voice|acapella|acap|adlib|choir|vocodex|\bvoc\b|singer"),
        ("fx_perc", r"\bfx\b|\bsfx\b|riser|sweep|impact|whoosh|uplift|downlift|transition|noise|reverse|crash|foley|\bperc|percussion|shaker|tambourine|conga|bongo|cowbell"),
        ("drums", r"drum|snare|\bsnr\b|\bclap|\brim\b|rimshot|hi[\s_-]?hat|hihat|\bhats?\b|\bhh\b|\boh\b|\bch\b|\bride\b|cymbal|\btom|\bfpc\b|break|slicex|fruity slicer|\bkit\b|\btops?\b"),
        ("lead", r"lead|pluck|\barp|melody|melodic|\bbell|whistle|\bflute|\bhorn|brass|solo|sequence|\bseq\b"),
        ("chords_pad", r"chord|\bpad|piano|\bkeys\b|fl keys|rhodes|e-?piano|organ|guitar|strings?\b|atmos|texture|ambien|drone|swell|\bstab|harmony"),
        ("lead", r"\bsynth\b|sytrus|serum|vital|massive|harmor|harmless|3x\s*osc|flex"),
    )
)

_DYNAMICS_PLUGIN_RE = re.compile(
    r"comp(?:ressor)?|limiter|maximus|soundgoodizer|\bott\b|transient|gate|expand|"
    r"duck|sidechain|glue|bus[\s_-]*comp|\bssl\b|1176|la-?2a|pro-?[cl]|pro-?mb|"
    r"ozone|soft[\s_-]*clipper|clipper|saturat|distort|waveshaper|overdrive|multiband",
    re.IGNORECASE,
)


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------

def _resolve_profile(profile: str) -> tuple[str, dict[str, Any]]:
    key = str(profile or "").strip().lower()
    key = _PROFILE_ALIASES.get(key, key)
    if key not in ROLE_BALANCE_PROFILES:
        raise ValueError(
            f"Unknown role-balance profile {profile!r}. Choose from: {', '.join(sorted(ROLE_BALANCE_PROFILES))}"
        )
    return key, ROLE_BALANCE_PROFILES[key]


def _canonical_role(value: Any) -> str | None:
    if value is None:
        return None
    if isinstance(value, dict):
        value = value.get("role")
    if not isinstance(value, str):
        return None
    raw = value.strip().lower()
    if not raw or raw == "other":
        return None
    if raw in _ROLE_SYNONYMS:
        return _ROLE_SYNONYMS[raw]
    for role, pattern in _HEURISTIC_PATTERNS:
        if pattern.search(raw):
            return role
    return None


def _heuristic_role(*texts: str | None) -> str | None:
    for text in texts:
        if not text:
            continue
        for role, pattern in _HEURISTIC_PATTERNS:
            if pattern.search(text):
                return role
    return None


def _is_default_track_name(track: dict[str, Any]) -> bool:
    idx = track.get("index")
    name = (track.get("name") or "").strip()
    return name in ("", f"Insert {idx}")


def _bridge_call(call_bridge: Any, action: str, **params: Any) -> dict[str, Any]:
    if hasattr(call_bridge, "call") and callable(call_bridge.call):
        return call_bridge.call(action, **params)
    if callable(call_bridge):
        return call_bridge(action, **params)
    raise TypeError("call_bridge must be callable `(action, **params)` or expose `.call(action, **params)`")


def _check_bridge_ok(resp: Any, label: str) -> None:
    """Raise RuntimeError when a bridge call explicitly reports ``{"ok": False}``."""
    if isinstance(resp, dict) and resp.get("ok") is False:
        raise RuntimeError(f"{label} failed: {resp.get('error') or 'unknown error'}")


def _bridge_batch(call_bridge: Any, edits: list[tuple[str, dict[str, Any]]]) -> list[str]:
    """Run `edits` (batched when supported) and return one message per failed edit.

    Every ``call_batch`` item's ``ok`` field is inspected: the bridge reports a failed
    action as ``{"ok": False, "error": ...}`` without raising. Sequential fallbacks
    continue after a failure so one bad edit never skips the remaining restores.
    """
    failures: list[str] = []
    if not edits:
        return failures
    if hasattr(call_bridge, "call_batch") and callable(call_bridge.call_batch):
        for offset in range(0, len(edits), 16):
            chunk = edits[offset:offset + 16]
            try:
                results = call_bridge.call_batch(chunk)
            except Exception as exc:  # noqa: BLE001 - surfaced as a restore warning
                failures.extend(f"{action}({params}) failed: {exc}" for action, params in chunk)
                continue
            if not isinstance(results, list):
                continue
            for (action, params), item in zip(chunk, results):
                if isinstance(item, dict) and item.get("ok") is False:
                    failures.append(f"{action}({params}) failed: {item.get('error') or 'unknown error'}")
                elif (
                    isinstance(item, dict)
                    and isinstance(item.get("result"), dict)
                    and item["result"].get("ok") is False
                ):
                    failures.append(
                        f"{action}({params}) failed: {item['result'].get('error') or 'unknown error'}"
                    )
    else:
        for action, params in edits:
            try:
                res = _bridge_call(call_bridge, action, **params)
            except Exception as exc:  # noqa: BLE001 - surfaced as a restore warning
                failures.append(f"{action}({params}) failed: {exc}")
                continue
            if isinstance(res, dict) and res.get("ok") is False:
                failures.append(f"{action}({params}) failed: {res.get('error') or 'unknown error'}")
    return failures


def _invoke_capture(
    capture_fn: Callable[..., dict[str, Any]],
    seconds: float,
    *,
    output_path: str | Path | None = None,
    strict_fl_only: bool = True,
) -> dict[str, Any]:
    """Call `capture_fn` passing `output_path` and `strict_fl_only` when supported, and enforce provenance."""
    kwargs: dict[str, Any] = {}
    try:
        sig = inspect.signature(capture_fn)
        params = sig.parameters
        has_var_kw = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values())
        if output_path is not None and (has_var_kw or "output_path" in params):
            kwargs["output_path"] = output_path
        if has_var_kw or "strict_fl_only" in params:
            kwargs["strict_fl_only"] = strict_fl_only
    except (TypeError, ValueError):
        if output_path is not None:
            kwargs["output_path"] = output_path
        kwargs["strict_fl_only"] = strict_fl_only

    cap = capture_fn(seconds, **kwargs)
    if not isinstance(cap, dict):
        raise RuntimeError(f"capture_fn returned unexpected type {type(cap).__name__}")
    if cap.get("ok") is False:
        raise RuntimeError(str(cap.get("error") or "Live audio capture failed"))

    prov = cap.get("capture_provenance")
    if strict_fl_only and not (isinstance(prov, dict) and prov.get("isolated_to_fl") is True):
        if isinstance(prov, dict) and prov.get("isolated_to_fl") is False:
            detail = "capture_provenance.isolated_to_fl=False"
        else:
            detail = "capture_provenance is missing or does not prove isolated_to_fl=True"
        raise RuntimeError(
            f"Live capture was not isolated to FL Studio ({detail}) "
            "while strict_fl_only=True. Refusing to trust potentially mixed desktop/browser audio."
        )
    return cap


def _sanitize_stem_name(name: str | None, index: int) -> str:
    raw = str(name or "").strip()
    if not raw:
        raw = "Master" if index == 0 else f"Insert_{index}"
    cleaned = re.sub(r'[<>:"/\\|?*\x00-\x1f]+', "_", raw)
    cleaned = re.sub(r"\s+", "_", cleaned)
    cleaned = re.sub(r"_+", "_", cleaned).strip("._ ")
    if not cleaned:
        cleaned = "Master" if index == 0 else f"Insert_{index}"
    if cleaned.upper() in _RESERVED_WINDOWS_NAMES:
        cleaned = f"{cleaned}_track"
    cleaned = cleaned[:48].rstrip("._ ")
    return f"{index}_{cleaned}.wav"


def _atomic_write_json(path: Path, payload: dict[str, Any]) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(payload, indent=2, ensure_ascii=False, allow_nan=False) + "\n"
    fd, tmp = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=str(path.parent))
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as fh:
            fh.write(text)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp, path)
    except BaseException:
        try:
            os.unlink(tmp)
        except OSError:
            pass
        raise
    return path


def _validate_bar_range(start_bar: float | None, end_bar: float | None) -> tuple[float | None, float | None]:
    if start_bar is None and end_bar is None:
        return None, None
    start = 1.0 if start_bar is None else float(start_bar)
    if not math.isfinite(start) or start < 1.0:
        raise ValueError("start_bar must be finite and >= 1")
    if end_bar is not None:
        end = float(end_bar)
        if not math.isfinite(end) or end <= start:
            raise ValueError("end_bar must be finite and greater than start_bar")
        return start, end
    return start, None


def _measure_wav_peak_linear(wav_path: Path) -> float:
    """Measure linear absolute sample peak of a WAV file (0.0 for empty/silent files)."""
    import numpy as np
    import soundfile as sf

    data, _sr = sf.read(str(wav_path), dtype="float32", always_2d=True)
    if data.size == 0:
        return 0.0
    if not np.isfinite(data).all():
        data = np.nan_to_num(data, nan=0.0, posinf=0.0, neginf=0.0)
    return float(np.max(np.abs(data)))


def _apply_wav_gain_db(wav_path: Path, gain_db: float) -> float:
    """Apply a fixed gain (dB) to a WAV file atomically in place (never amplifies digital silence)."""
    import numpy as np
    import soundfile as sf

    data, sr = sf.read(str(wav_path), dtype="float32", always_2d=True)
    if data.size == 0:
        return 0.0
    if not np.isfinite(data).all():
        data = np.nan_to_num(data, nan=0.0, posinf=0.0, neginf=0.0)
    peak = float(np.max(np.abs(data)))
    if peak <= 1e-6:
        return 0.0
    gain = 10.0 ** (float(gain_db) / 20.0)
    applied_db = round(float(gain_db), 2)
    if abs(applied_db) < 1e-4:
        return 0.0
    scaled = np.clip(data * gain, -1.0, 1.0).astype(np.float32)

    fd, tmp = tempfile.mkstemp(prefix=f".{wav_path.stem}-gain-", suffix=".wav", dir=str(wav_path.parent))
    os.close(fd)
    tmp_path = Path(tmp)
    try:
        sf.write(str(tmp_path), scaled, sr, subtype="PCM_24")
        os.replace(tmp_path, wav_path)
    except BaseException:
        tmp_path.unlink(missing_ok=True)
        raise
    return applied_db


def _normalize_wav_peak(wav_path: Path, target_db: float) -> float:
    """Peak-normalize a WAV file in place to `target_db` dBFS (never amplifies digital silence)."""
    peak = _measure_wav_peak_linear(wav_path)
    if peak <= 1e-6:
        return 0.0
    target_lin = 10.0 ** (float(target_db) / 20.0)
    gain_db = round(20.0 * math.log10(target_lin / peak), 2)
    return _apply_wav_gain_db(wav_path, gain_db)


# ---------------------------------------------------------------------------
# 1. Role inference
# ---------------------------------------------------------------------------

def infer_mixer_roles(
    tracks: list[dict[str, Any]],
    channels: list[dict[str, Any]],
    memory_roles: dict[str, Any] | None = None,
) -> dict[int, str]:
    """Map active FL Studio mixer track indices (`>= 1`) to canonical roles.

    Priority per track:
      1. Explicit mixer role from `memory_roles` (locked entries preferred).
      2. Channel role from `memory_roles["channel_roles"]` for channels routed to the track.
      3. Mixer track name heuristics.
      4. Channel name & plugin name heuristics for non-automation channels routed to the track.
    """
    mem_mixer: dict[int, tuple[str, bool]] = {}
    mem_channels: dict[int, tuple[str, bool]] = {}

    if isinstance(memory_roles, dict):
        if "mixer_roles" in memory_roles or "channel_roles" in memory_roles:
            raw_mx = memory_roles.get("mixer_roles") or {}
            raw_ch = memory_roles.get("channel_roles") or {}
        else:
            raw_mx = memory_roles
            raw_ch = {}

        if isinstance(raw_mx, dict):
            for k, entry in raw_mx.items():
                role = _canonical_role(entry)
                if role is None:
                    continue
                locked = bool(entry.get("locked")) if isinstance(entry, dict) else True
                idx_val: int | None = None
                if isinstance(k, int) and not isinstance(k, bool):
                    idx_val = k
                elif isinstance(k, str) and k.strip().isdigit():
                    idx_val = int(k.strip())
                elif isinstance(entry, dict) and isinstance(entry.get("mixer_track"), int):
                    idx_val = int(entry["mixer_track"])
                if idx_val is not None and idx_val > 0:
                    prev = mem_mixer.get(idx_val)
                    if prev is None or (locked and not prev[1]):
                        mem_mixer[idx_val] = (role, locked)

        if isinstance(raw_ch, dict):
            for k, entry in raw_ch.items():
                role = _canonical_role(entry)
                if role is None:
                    continue
                locked = bool(entry.get("locked")) if isinstance(entry, dict) else False
                if isinstance(k, int) and not isinstance(k, bool):
                    ch_idx = k
                elif isinstance(k, str) and k.strip().isdigit():
                    ch_idx = int(k.strip())
                else:
                    continue
                mem_channels[ch_idx] = (role, locked)
                if isinstance(entry, dict) and isinstance(entry.get("mixer_track"), int):
                    tr = int(entry["mixer_track"])
                    if tr > 0:
                        prev = mem_mixer.get(tr)
                        if prev is None or (locked and not prev[1]):
                            mem_mixer[tr] = (role, locked)

    # Index channels by routed mixer track (skip automation clips type == 5).
    fed: dict[int, list[dict[str, Any]]] = {}
    for ch in channels or ():
        if not isinstance(ch, dict) or ch.get("type") == 5:
            continue
        tr = ch.get("fx_track", ch.get("mixer_track", ch.get("target_fx_track")))
        if isinstance(tr, int) and not isinstance(tr, bool) and tr > 0:
            fed.setdefault(tr, []).append(ch)

    destinations: set[int] = set()
    for t in tracks or ():
        if isinstance(t, dict):
            for dst in t.get("sends") or ():
                if isinstance(dst, int) and dst > 0:
                    destinations.add(dst)

    inferred: dict[int, str] = {}
    for track in tracks or ():
        if not isinstance(track, dict):
            continue
        idx = track.get("index")
        if isinstance(idx, bool) or not isinstance(idx, int) or idx <= 0:
            continue

        ch_list = fed.get(idx, [])
        is_active = (
            idx in mem_mixer
            or bool(ch_list)
            or idx in destinations
            or not _is_default_track_name(track)
            or bool(track.get("customized"))
            or bool(track.get("slots"))
        )
        if not is_active:
            continue

        # 1. Explicit mixer memory role.
        if idx in mem_mixer:
            inferred[idx] = mem_mixer[idx][0]
            continue

        # 2. Channel memory roles for channels routed to this insert.
        ch_mem_candidates: list[tuple[bool, int, str]] = []
        for ch in ch_list:
            c_idx = ch.get("index", ch.get("channel"))
            if isinstance(c_idx, int) and c_idx in mem_channels:
                r, locked = mem_channels[c_idx]
                ch_mem_candidates.append((not locked, _ROLE_PRIORITY.get(r, 99), r))
        if ch_mem_candidates:
            ch_mem_candidates.sort()
            inferred[idx] = ch_mem_candidates[0][2]
            continue

        # 3. Mixer track name heuristic.
        if not _is_default_track_name(track):
            role = _heuristic_role(track.get("name"))
            if role is not None:
                inferred[idx] = role
                continue

        # 4. Feeding channel / plugin name heuristics.
        ch_roles: list[str] = []
        for ch in ch_list:
            r = _heuristic_role(ch.get("name"), ch.get("plugin") or ch.get("plugin_name"))
            if r is not None:
                ch_roles.append(r)
        if ch_roles:
            # Majority vote, breaking ties by canonical musical role priority.
            counts: dict[str, int] = {}
            for r in ch_roles:
                counts[r] = counts.get(r, 0) + 1
            best = min(counts, key=lambda r: (-counts[r], _ROLE_PRIORITY.get(r, 99)))
            inferred[idx] = best

    return inferred


# ---------------------------------------------------------------------------
# 1b. Topology-aware bus / sidechain / send solo analysis
# ---------------------------------------------------------------------------

def _parse_track_int(value: Any) -> int | None:
    if isinstance(value, bool):
        return None
    if isinstance(value, int):
        return value if value >= 0 else None
    if isinstance(value, str) and value.strip().isdigit():
        return int(value.strip())
    return None


def _parse_level(value: Any) -> float | None:
    if isinstance(value, bool) or value is None:
        return None
    if isinstance(value, (int, float)) and math.isfinite(float(value)):
        return float(value)
    return None


def _extract_track_routes(track: dict[str, Any]) -> tuple[list[int], list[int], bool]:
    """Extract `(audio_sends, sidechain_sends, has_routing_info)` from a mixer track dict.

    Supports FL bridge `sends: [0, 10]`, `master_send_level`, optional
    `send_levels: {10: 0.8, 12: 0.0}`, `routes` lists/dicts containing per-send levels,
    and explicit `sidechain_to`/`sidechains` lists. A route with explicit `level == 0.0`
    (<= 1e-6) or listed in `sidechain_to`/`sidechains` (when level-less) is classified
    as a 0% FL sidechain send; routes without explicit levels default to audio sends.
    """
    src_idx = _parse_track_int(track.get("index"))
    levels_by_dst: dict[int, float | None] = {}
    has_routing = False

    raw_levels = track.get("send_levels")
    if isinstance(raw_levels, dict):
        has_routing = True
        for k, v in raw_levels.items():
            dst = _parse_track_int(k)
            lvl = _parse_level(v)
            if dst is not None and dst != src_idx and lvl is not None:
                levels_by_dst[dst] = lvl

    master_lvl = _parse_level(track.get("master_send_level"))
    if master_lvl is not None and src_idx != 0:
        has_routing = True
        if 0 not in levels_by_dst or levels_by_dst[0] is None:
            levels_by_dst[0] = master_lvl

    raw_routes = track.get("routes")
    if isinstance(raw_routes, dict):
        has_routing = True
        for k, v in raw_routes.items():
            dst = _parse_track_int(k)
            if dst is None or dst == src_idx:
                continue
            if isinstance(v, dict):
                if v.get("active") is False or v.get("enabled") is False:
                    continue
                lvl = _parse_level(v.get("level", v.get("send_level", v.get("gain"))))
            else:
                lvl = _parse_level(v)
            if dst not in levels_by_dst or lvl is not None:
                levels_by_dst[dst] = lvl
    elif isinstance(raw_routes, (list, tuple)):
        has_routing = True
        for item in raw_routes:
            if isinstance(item, dict):
                if item.get("active") is False or item.get("enabled") is False:
                    continue
                dst = None
                for key in ("track", "dest", "destination", "target", "to", "index"):
                    dst = _parse_track_int(item.get(key))
                    if dst is not None:
                        break
                if dst is None or dst == src_idx:
                    continue
                lvl = _parse_level(item.get("level", item.get("send_level", item.get("gain"))))
                if dst not in levels_by_dst or lvl is not None:
                    levels_by_dst[dst] = lvl
            else:
                dst = _parse_track_int(item)
                if dst is not None and dst != src_idx and dst not in levels_by_dst:
                    levels_by_dst[dst] = None

    raw_sends = track.get("sends")
    if isinstance(raw_sends, (list, tuple)):
        has_routing = True
        for item in raw_sends:
            if isinstance(item, dict):
                if item.get("active") is False or item.get("enabled") is False:
                    continue
                dst = None
                for key in ("track", "dest", "destination", "target", "to", "index"):
                    dst = _parse_track_int(item.get(key))
                    if dst is not None:
                        break
                if dst is None or dst == src_idx:
                    continue
                lvl = _parse_level(item.get("level", item.get("send_level", item.get("gain"))))
                if dst not in levels_by_dst or lvl is not None:
                    levels_by_dst[dst] = lvl
            else:
                dst = _parse_track_int(item)
                if dst is not None and dst != src_idx and dst not in levels_by_dst:
                    levels_by_dst[dst] = None

    # Explicit sidechain lists override level-less `sends`/`routes` entries while preserving known numeric levels.
    for sc_key in ("sidechain_to", "sidechains"):
        raw_sc = track.get(sc_key)
        if isinstance(raw_sc, (list, tuple)):
            has_routing = True
            for item in raw_sc:
                dst = _parse_track_int(item)
                if dst is not None and dst != src_idx and (dst not in levels_by_dst or levels_by_dst[dst] is None):
                    levels_by_dst[dst] = 0.0

    audio_sends: list[int] = []
    sidechain_sends: list[int] = []
    for dst, lvl in levels_by_dst.items():
        if lvl is not None and abs(lvl) <= 1e-6:
            sidechain_sends.append(dst)
        else:
            audio_sends.append(dst)

    return audio_sends, sorted(set(sidechain_sends)), has_routing


def _extract_dynamics_plugins(track: dict[str, Any]) -> list[str]:
    """Return active dynamics/compression/nonlinear plugin names on a mixer track."""
    if track.get("slots_enabled") is False:
        return []
    found: list[str] = []
    seen: set[str] = set()
    for key in ("slots", "fx_plugins", "plugins", "slot_names"):
        raw = track.get(key)
        if not isinstance(raw, (list, tuple)):
            continue
        for item in raw:
            if isinstance(item, str):
                name = item.strip()
            elif isinstance(item, dict):
                if item.get("enabled") is False or item.get("bypassed") is True:
                    continue
                name = str(item.get("name") or item.get("plugin") or item.get("plugin_name") or "").strip()
            else:
                continue
            if name and name not in seen and _DYNAMICS_PLUGIN_RE.search(name):
                seen.add(name)
                found.append(name)
    return found


def analyze_solo_topology(
    tracks: list[dict[str, Any]],
    target_track: int,
) -> dict[str, Any]:
    """Analyze mixer routing around `target_track` to plan topology-preserving soloing.

    Computes:
      * ``upstream_feeders``: transitive originally-unmuted non-Master (`> 0`) tracks
        feeding audio (`level > 0`) into `target_track` (so isolating an intermediate bus
        keeps its active sources unmuted rather than capturing digital silence).
      * ``downstream_buses``: transitive originally-unmuted non-Master (`> 0`) tracks
        receiving audio from `target_track`, traversed with cycle-safe BFS stopping at
        muted buses (`is_muted=True`).
      * ``sidechain_triggers``: active tracks sending 0% sidechain triggers into
        `target_track` or any of its active `downstream_buses`, warning that soloing
        silences the trigger.
      * ``shared_bus_warnings``: warnings when an active downstream bus receives other
        active tracks (especially when hosting dynamics/compression FX), because soloing
        one child track hits bus dynamics differently than the full mix.
      * ``keep_unmuted_tracks``: sorted non-Master track indices
        ``{target_track} | set(upstream_feeders) | set(downstream_buses)``.
    """
    if isinstance(target_track, bool) or not isinstance(target_track, int) or target_track < 0:
        raise ValueError(f"target_track must be a non-negative integer, got {target_track!r}")

    by_idx: dict[int, dict[str, Any]] = {}
    for t in tracks or ():
        if not isinstance(t, dict):
            continue
        idx = _parse_track_int(t.get("index"))
        if idx is not None:
            by_idx[idx] = t

    audio_sends_map: dict[int, list[int]] = {}
    has_routing_map: dict[int, bool] = {}
    audio_feeders: dict[int, list[int]] = {}
    sidechain_feeders: dict[int, list[int]] = {}

    for idx, t in by_idx.items():
        a_sends, sc_sends, has_r = _extract_track_routes(t)
        audio_sends_map[idx] = a_sends
        has_routing_map[idx] = has_r
        for dst in a_sends:
            audio_feeders.setdefault(dst, []).append(idx)
        for dst in sc_sends:
            if dst > 0:
                sidechain_feeders.setdefault(dst, []).append(idx)

    target_info = by_idx.get(target_track) or {}
    target_name = str(target_info.get("name") or ("Master" if target_track == 0 else f"Insert {target_track}"))

    # Cycle-safe BFS for transitive active (unmuted) non-Master downstream audio buses.
    downstream_buses: list[int] = []
    if target_track > 0:
        visited: set[int] = {target_track}
        queue: deque[int] = deque([target_track])
        while queue:
            cur = queue.popleft()
            for dst in audio_sends_map.get(cur, ()):
                if dst <= 0 or dst in visited:
                    continue
                if (by_idx.get(dst) or {}).get("is_muted"):
                    continue
                visited.add(dst)
                downstream_buses.append(dst)
                if dst in by_idx:
                    queue.append(dst)

    # Cycle-safe reverse BFS for transitive active (originally unmuted) upstream audio feeders.
    upstream_feeders: list[int] = []
    if target_track > 0:
        up_visited: set[int] = {target_track}
        up_queue: deque[int] = deque([target_track])
        while up_queue:
            cur = up_queue.popleft()
            for src in audio_feeders.get(cur, ()):
                if src <= 0 or src in up_visited:
                    continue
                if (by_idx.get(src) or {}).get("is_muted"):
                    continue
                up_visited.add(src)
                upstream_feeders.append(src)
                if src in by_idx:
                    up_queue.append(src)
    upstream_feeders.sort()

    # 3-color DFS detects genuine routing cycles along active (unmuted) routes without misclassifying parallel bus DAGs.
    has_cycle = False
    if target_track > 0:
        color: dict[int, int] = {}

        def _dfs(node: int) -> None:
            nonlocal has_cycle
            color[node] = 1
            for nxt in audio_sends_map.get(node, ()):
                if nxt <= 0 or (nxt != target_track and (by_idx.get(nxt) or {}).get("is_muted")):
                    continue
                st = color.get(nxt, 0)
                if st == 1:
                    has_cycle = True
                elif st == 0 and nxt in by_idx:
                    _dfs(nxt)
            color[node] = 2

        _dfs(target_track)

    keep_unmuted_tracks = (
        sorted(({target_track} | set(upstream_feeders) | set(downstream_buses)) - {0})
        if target_track > 0
        else []
    )
    keep_set = set(keep_unmuted_tracks)

    # Active 0%-send sidechain triggers targeting `target_track` or any active downstream bus.
    all_sidechain_triggers: set[int] = set()
    sidechain_warnings: list[str] = []
    if target_track > 0:
        for sc_node in (target_track, *downstream_buses):
            node_triggers = sorted(
                {
                    src
                    for src in sidechain_feeders.get(sc_node, ())
                    if src > 0 and src not in keep_set and not (by_idx.get(src) or {}).get("is_muted")
                }
            )
            if not node_triggers:
                continue
            all_sidechain_triggers.update(node_triggers)
            trig_desc = ", ".join(
                f"track {s} ({(by_idx.get(s) or {}).get('name') or f'Insert {s}'})"
                for s in node_triggers
            )
            if sc_node == target_track:
                sidechain_warnings.append(
                    f"Track {target_track} ({target_name}) receives 0% sidechain trigger(s) from {trig_desc}; "
                    "soloing it silences the trigger so sidechain ducking will not engage during capture."
                )
            else:
                bus_name = str((by_idx.get(sc_node) or {}).get("name") or f"Insert {sc_node}")
                sidechain_warnings.append(
                    f"Downstream bus track {sc_node} ({bus_name}) receives 0% sidechain trigger(s) from {trig_desc}; "
                    f"soloing track {target_track} ({target_name}) silences the trigger so bus sidechain ducking will not engage during capture."
                )
    sidechain_triggers = sorted(all_sidechain_triggers)

    # Shared downstream bus warnings (other active sources + dynamics/compression FX).
    shared_buses: list[dict[str, Any]] = []
    shared_bus_warnings: list[str] = []
    for bus in downstream_buses:
        bus_info = by_idx.get(bus) or {}
        if bus_info.get("is_muted"):
            continue
        other_sources = sorted(
            {
                src
                for src in audio_feeders.get(bus, ())
                if src > 0
                and src not in keep_set
                and not (by_idx.get(src) or {}).get("is_muted")
            }
        )
        if not other_sources:
            continue
        dyn_plugins = _extract_dynamics_plugins(bus_info)
        bus_name = str(bus_info.get("name") or f"Insert {bus}")
        src_desc = ", ".join(
            f"track {s} ({(by_idx.get(s) or {}).get('name') or f'Insert {s}'})"
            for s in other_sources
        )
        shared_buses.append({
            "bus": bus,
            "name": bus_name,
            "other_sources": other_sources,
            "dynamics_plugins": dyn_plugins,
        })
        if dyn_plugins:
            shared_bus_warnings.append(
                f"Downstream bus track {bus} ({bus_name}) also receives {src_desc} and hosts dynamics FX "
                f"({', '.join(dyn_plugins)}); soloing track {target_track} ({target_name}) alone hits "
                "bus compression differently than the full mix."
            )
        else:
            shared_bus_warnings.append(
                f"Downstream bus track {bus} ({bus_name}) is shared with {src_desc}; soloing track "
                f"{target_track} ({target_name}) alone may hit bus dynamics/nonlinear processing "
                "differently than the full mix."
            )

    cycle_warnings: list[str] = []
    if has_cycle:
        cycle_warnings.append(
            f"Routing cycle detected reachable from track {target_track} ({target_name}); "
            "bus traversal stopped safely, but feedback routing may affect solo capture."
        )

    warnings = [*sidechain_warnings, *shared_bus_warnings, *cycle_warnings]
    routes_directly_to_master = (
        (0 in audio_sends_map.get(target_track, ()))
        if (target_track > 0 and has_routing_map.get(target_track))
        else True
    )

    return {
        "target_track": target_track,
        "target_name": target_name,
        "routes_directly_to_master": routes_directly_to_master,
        "upstream_feeders": upstream_feeders,
        "downstream_buses": downstream_buses,
        "keep_unmuted_tracks": keep_unmuted_tracks,
        "sidechain_triggers": sidechain_triggers,
        "shared_buses": shared_buses,
        "shared_bus_warnings": shared_bus_warnings,
        "sidechain_warnings": sidechain_warnings,
        "warnings": warnings,
        "has_cycle": has_cycle,
        "requires_topology_solo": bool(downstream_buses or upstream_feeders or sidechain_triggers),
    }


def _isolate_track_for_capture(
    call_bridge: Any,
    tr_idx: int,
    effective_states: dict[int, tuple[bool, bool]],
    topo: dict[str, Any],
    *,
    preserve_routing: bool,
    solo_ctx: dict[str, Any],
    force_explicit_mute: bool = False,
) -> None:
    """Isolate `tr_idx` for live audio capture, preserving bus routing and preventing sidechain leaks.

    Uses explicit mute isolation when ``force_explicit_mute=True``, when
    ``preserve_routing=True`` and ``tr_idx`` has active ``downstream_buses`` or
    ``upstream_feeders``, OR whenever ``tr_idx`` has active ``sidechain_triggers``
    (avoiding FL's native ``mixer.solo(mode=3)`` unmuting source/destination tracks and
    leaking their audio into the capture). Tracks every track soloed via
    ``mixer.solo(solo=True)`` in ``solo_ctx["soloed_tracks"]`` before calling the bridge
    so ``finally`` unconditionally unsolos all potentially soloed tracks.
    """
    soloed_tracks: set[int] = solo_ctx.setdefault("soloed_tracks", set())
    use_explicit_mute = (
        force_explicit_mute
        or (preserve_routing and bool(topo["downstream_buses"] or topo.get("upstream_feeders")))
        or bool(topo.get("sidechain_triggers"))
    )
    if use_explicit_mute:
        for s_idx in sorted(list(soloed_tracks)):
            resp = _bridge_call(call_bridge, "mixer.solo", track=s_idx, solo=False)
            _check_bridge_ok(resp, f"mixer.solo(track={s_idx}, solo=False)")
            soloed_tracks.discard(s_idx)
        solo_ctx["last_soloed"] = None

        cleared_orig: set[int] = solo_ctx.setdefault("cleared_orig_solos", set())
        for idx, (_orig_muted, orig_solo) in sorted(effective_states.items()):
            if orig_solo and idx not in cleared_orig:
                resp = _bridge_call(call_bridge, "mixer.solo", track=idx, solo=False)
                _check_bridge_ok(resp, f"mixer.solo(track={idx}, solo=False)")
                cleared_orig.add(idx)

        keep_set = set(topo["keep_unmuted_tracks"]) if preserve_routing else {tr_idx}
        mute_edits: list[tuple[str, dict[str, Any]]] = []
        for idx in sorted(effective_states):
            if idx == 0:
                continue
            if idx == tr_idx:
                want_muted = False
            elif idx in keep_set:
                # Preserve bus routing without unmuting tracks that were originally muted.
                want_muted = bool(effective_states[idx][0])
            else:
                want_muted = True
            mute_edits.append(("mixer.mute", {"track": idx, "muted": want_muted}))
        failures = _bridge_batch(call_bridge, mute_edits)
        if failures:
            raise RuntimeError(
                f"Failed isolating track {tr_idx} with topology-preserving mute: {'; '.join(failures)}"
            )
        return

    # Fast native FL solo path when routing directly to Master with no bus/sidechain dependencies.
    soloed_tracks.add(tr_idx)  # before the call: a raised-but-applied solo must be undone
    solo_ctx["last_soloed"] = tr_idx
    resp = _bridge_call(call_bridge, "mixer.solo", track=tr_idx, solo=True)
    _check_bridge_ok(resp, f"mixer.solo(track={tr_idx}, solo=True)")


def _collect_routing_report(
    all_tracks: list[dict[str, Any]],
    track_indices: list[int],
    *,
    preserve_routing: bool,
) -> tuple[dict[int, dict[str, Any]], dict[str, dict[str, Any]], list[str]]:
    """Pre-compute solo topology per track and build sparse string-keyed report dicts.

    ``reported_topology`` uses stringified track-index keys (e.g. ``"1"``) so Python
    return values match ``stems_manifest.json`` and JSON/MCP payloads identically.
    """
    topo_by_track: dict[int, dict[str, Any]] = {}
    reported_topology: dict[str, dict[str, Any]] = {}
    warnings: list[str] = []
    seen_warnings: set[str] = set()

    for idx in track_indices:
        if idx <= 0:
            continue
        topo = analyze_solo_topology(all_tracks, idx)
        topo_by_track[idx] = topo
        if (
            topo["downstream_buses"]
            or topo["upstream_feeders"]
            or topo["sidechain_triggers"]
            or topo["shared_bus_warnings"]
            or topo["has_cycle"]
        ):
            reported_topology[str(idx)] = topo
        for msg in topo["warnings"]:
            if msg not in seen_warnings:
                seen_warnings.add(msg)
                warnings.append(msg)
        if not preserve_routing and topo["downstream_buses"]:
            msg = (
                f"Track {idx} ({topo['target_name']}) routes through downstream bus(es) "
                f"{topo['downstream_buses']} with preserve_routing=False; native solo may mute the bus."
            )
            if msg not in seen_warnings:
                seen_warnings.add(msg)
                warnings.append(msg)
        if not preserve_routing and topo["upstream_feeders"]:
            msg = (
                f"Track {idx} ({topo['target_name']}) receives audio from upstream feeder(s) "
                f"{topo['upstream_feeders']} with preserve_routing=False; native solo may alter feeder mute states."
            )
            if msg not in seen_warnings:
                seen_warnings.add(msg)
                warnings.append(msg)

    return topo_by_track, reported_topology, warnings


# ---------------------------------------------------------------------------
# 2. Role-balance planning + worst overlapping role pair detection
# ---------------------------------------------------------------------------

def _extract_lufs(entry: dict[str, Any]) -> float | None:
    for key in ("short_term_lufs", "short_term_max_lufs", "integrated_lufs", "lufs", "rms_dbfs"):
        val = entry.get(key)
        if isinstance(val, (int, float)) and not isinstance(val, bool) and math.isfinite(val):
            return float(val)
    return None


def _extract_peak(entry: dict[str, Any]) -> float | None:
    for key in ("true_peak_dbtp", "peak_dbfs", "sample_peak_dbfs", "peak_db"):
        val = entry.get(key)
        if isinstance(val, (int, float)) and not isinstance(val, bool) and math.isfinite(val):
            return float(val)
    return None


def _band_levels_from_entry(entry: dict[str, Any]) -> dict[str, float]:
    """Extract absolute per-band dBFS levels from `bands` dict (loudness or masking format)."""
    raw = entry.get("bands")
    if not isinstance(raw, dict):
        return {}
    base_lufs = _extract_lufs(entry)
    out: dict[str, float] = {}
    for band_name, info in raw.items():
        if isinstance(info, (int, float)) and not isinstance(info, bool) and math.isfinite(info):
            out[str(band_name)] = float(info)
            continue
        if not isinstance(info, dict):
            continue
        rms = info.get("rms_dbfs")
        if isinstance(rms, (int, float)) and not isinstance(rms, bool) and math.isfinite(rms):
            out[str(band_name)] = float(rms)
            continue
        rel = info.get("relative_db")
        if (
            isinstance(rel, (int, float))
            and not isinstance(rel, bool)
            and math.isfinite(rel)
            and base_lufs is not None
        ):
            out[str(band_name)] = float(base_lufs) + float(rel)
    return out


_LOW_BAND_NAMES = {"sub", "bass", "low bass", "upper bass"}


def _detect_worst_overlap(
    items: list[dict[str, Any]],
    profile_clash_pairs: list[tuple[str, str]],
) -> dict[str, Any] | None:
    """Find the most spectrally competing role pair and recommend auto_unmask / sidechain."""
    if len(items) < 2:
        return None

    clash_pair_set = {frozenset(pair) for pair in profile_clash_pairs}
    best: dict[str, Any] | None = None
    best_rank = (-1.0, -1)

    for i in range(len(items)):
        for j in range(i + 1, len(items)):
            a, b = items[i], items[j]
            if a["role"] == b["role"]:
                continue
            bands_a = a["bands"]
            bands_b = b["bands"]
            shared = set(bands_a) & set(bands_b)

            top_overlap = 0.0
            top_band: str | None = None
            top_ea = top_eb = None

            if shared:
                for bname in shared:
                    ea, eb = bands_a[bname], bands_b[bname]
                    if ea < -45.0 or eb < -45.0:
                        continue
                    diff = abs(ea - eb)
                    closeness = max(0.0, 1.0 - diff / 12.0)
                    loudness_weight = max(0.0, min(1.0, (min(ea, eb) + 45.0) / 25.0))
                    ov = closeness * loudness_weight
                    if ov > top_overlap:
                        top_overlap = ov
                        top_band = bname
                        top_ea, top_eb = ea, eb
            elif frozenset((a["role"], b["role"])) in clash_pair_set:
                # Level-proximity fallback when per-band spectra aren't supplied.
                diff = abs(a["measured_lufs"] - b["measured_lufs"])
                if diff <= 6.0:
                    top_overlap = round(max(0.0, 0.7 * (1.0 - diff / 8.0)), 3)
                    pair_roles = {a["role"], b["role"]}
                    top_band = "Bass" if pair_roles == {"kick", "bass_808"} else "Mid"

            if top_overlap < 0.30:
                continue

            in_known_pair = 1 if frozenset((a["role"], b["role"])) in clash_pair_set else 0
            # Slight ranking bonus for classic producer clash pairs (kick/808, vocal/lead).
            rank_score = round(top_overlap + (0.08 if in_known_pair else 0.0), 4)
            rank = (rank_score, in_known_pair)
            if rank <= best_rank:
                continue
            best_rank = rank

            # Primary is the higher-priority canonical role.
            if _ROLE_PRIORITY.get(a["role"], 99) <= _ROLE_PRIORITY.get(b["role"], 99):
                primary, secondary = a, b
            else:
                primary, secondary = b, a

            low_end_clash = (
                (top_band is not None and top_band.strip().lower() in _LOW_BAND_NAMES)
                or {primary["role"], secondary["role"]} == {"kick", "bass_808"}
            )
            action = "auto_unmask_and_sidechain" if low_end_clash else "auto_unmask"
            suggestion = (
                f"{primary['name']} ({primary['role']}) and {secondary['name']} ({secondary['role']}) "
                f"overlap strongly in {top_band or 'shared frequencies'} (overlap {top_overlap:.2f}). "
                + (
                    f"Run mixer_auto_unmask (primary={primary['track']}, secondary={secondary['track']}) "
                    "and enable sidechain ducking on the bass."
                    if low_end_clash
                    else f"Run mixer_auto_unmask (primary={primary['track']}, secondary={secondary['track']}) "
                    f"to carve space on {secondary['name']}."
                )
            )
            best = {
                "primary_role": primary["role"],
                "secondary_role": secondary["role"],
                "primary_track": primary["track"],
                "secondary_track": secondary["track"],
                "primary_name": primary["name"],
                "secondary_name": secondary["name"],
                "band": top_band,
                "overlap": round(top_overlap, 3),
                "primary_band_dbfs": round(top_ea, 2) if (primary is a and top_ea is not None) else (round(top_eb, 2) if top_eb is not None else None),
                "secondary_band_dbfs": round(top_eb, 2) if (primary is a and top_eb is not None) else (round(top_ea, 2) if top_ea is not None else None),
                "recommend_auto_unmask": True,
                "recommend_sidechain": low_end_clash,
                "recommended_action": action,
                "suggestion": suggestion,
                "tool_args": {
                    "primary_track": primary["track"],
                    "secondary_track": secondary["track"],
                    "apply_sidechain": low_end_clash,
                },
            }

    return best


def plan_role_balance(
    role_measurements: dict[str, dict[str, Any]],
    *,
    profile: str = "trap",
    reference_role_levels: dict[str, float] | None = None,
    max_step_db: float = 6.0,
) -> dict[str, Any]:
    """Compute bounded per-track dB fader adjustments to match target role ratios without clipping Master.

    Also detects the worst spectrally overlapping role pair (e.g. ``kick`` vs ``bass_808``
    or ``vocal`` vs ``lead``) and recommends ``auto_unmask`` and/or sidechain ducking.
    """
    if not isinstance(role_measurements, dict):
        raise ValueError("role_measurements must be a dict")
    if isinstance(max_step_db, bool) or not isinstance(max_step_db, (int, float)) or not math.isfinite(max_step_db):
        raise ValueError("max_step_db must be a finite number")
    max_step = float(max_step_db)
    if not 0.5 <= max_step <= 12.0:
        raise ValueError("max_step_db must be between 0.5 and 12.0")

    profile_name, spec = _resolve_profile(profile)
    max_master_peak = float(spec.get("max_master_peak_dbfs", -1.0))

    # Normalize incoming measurements into a uniform list.
    items: list[dict[str, Any]] = []
    skipped: list[dict[str, Any]] = []
    for raw_key, entry in role_measurements.items():
        if not isinstance(entry, dict):
            continue
        role = (
            _canonical_role(entry.get("role"))
            or _canonical_role(str(raw_key).split(":", 1)[0].split("#", 1)[0])
            or _heuristic_role(entry.get("name"), str(raw_key))
        )
        track_idx = entry.get("track")
        name = str(entry.get("name") or (f"Insert {track_idx}" if track_idx is not None else raw_key))
        if role is None:
            skipped.append({"key": str(raw_key), "track": track_idx, "name": name, "reason": "unrecognized role"})
            continue
        lufs = _extract_lufs(entry)
        if lufs is None:
            skipped.append({"key": str(raw_key), "track": track_idx, "role": role, "name": name, "reason": "silent or unmeasurable"})
            continue
        vol_raw = entry.get("volume_db", entry.get("current_volume_db", 0.0))
        vol_db = float(vol_raw) if isinstance(vol_raw, (int, float)) and not isinstance(vol_raw, bool) and math.isfinite(vol_raw) else 0.0
        peak = _extract_peak(entry)
        items.append({
            "key": str(raw_key),
            "role": role,
            "track": track_idx,
            "name": name,
            "measured_lufs": lufs,
            "before_db": vol_db,
            "peak_dbfs": peak,
            "bands": _band_levels_from_entry(entry),
        })

    if not items:
        return {
            "ok": False,
            "profile": profile_name,
            "error": "No audible role measurements available to balance.",
            "adjustments": [],
            "role_summary": {},
            "skipped": skipped,
            "worst_overlap": None,
            "max_step_db": max_step,
        }

    # Build target offsets (profile baseline, overridden by reference_role_levels when provided).
    target_offsets: dict[str, float] = dict(spec["role_offsets_db"])
    ref_norm: dict[str, float] = {}
    if reference_role_levels:
        for rk, rv in reference_role_levels.items():
            cr = _canonical_role(rk)
            if cr is not None and isinstance(rv, (int, float)) and not isinstance(rv, bool) and math.isfinite(rv):
                ref_norm[cr] = float(rv)

    measured_roles = {it["role"] for it in items}
    preferred_anchor = spec["anchor"]

    # Pick live anchor role.
    if preferred_anchor in measured_roles:
        anchor_role = preferred_anchor
    else:
        anchor_role = min(measured_roles, key=lambda r: _ROLE_PRIORITY.get(r, 99))

    # Re-reference profile offsets to the chosen anchor.
    anchor_profile_off = target_offsets.get(anchor_role, 0.0)
    effective_offsets: dict[str, float] = {
        r: round(off - anchor_profile_off, 2) for r, off in target_offsets.items()
    }

    # Override with reference ratios when reference levels are available.
    reference_used = False
    if ref_norm:
        ref_anchor = anchor_role if anchor_role in ref_norm else min(
            (r for r in ref_norm if r in measured_roles),
            key=lambda r: _ROLE_PRIORITY.get(r, 99),
            default=min(ref_norm, key=lambda r: _ROLE_PRIORITY.get(r, 99)),
        )
        ref_anchor_val = ref_norm[ref_anchor]
        anchor_ref_shift = ref_norm.get(anchor_role, ref_anchor_val) - ref_anchor_val
        for r, rv in ref_norm.items():
            effective_offsets[r] = round((rv - ref_anchor_val) - anchor_ref_shift, 2)
        reference_used = True

    # Anchor measured loudness (average if multiple tracks share anchor role).
    anchor_levels = [it["measured_lufs"] for it in items if it["role"] == anchor_role]
    anchor_lufs = sum(anchor_levels) / len(anchor_levels)

    # First pass: compute bounded per-track deltas relative to anchor.
    planned: list[dict[str, Any]] = []
    for it in items:
        offset = effective_offsets.get(it["role"], 0.0)
        target_lufs = anchor_lufs + offset
        error_db = it["measured_lufs"] - target_lufs
        desired_delta = -error_db
        step_delta = max(-max_step, min(max_step, desired_delta))
        before_db = it["before_db"]
        after_db = max(FL_FADER_MIN_DB, min(FL_FADER_MAX_DB, before_db + step_delta))
        applied_delta = after_db - before_db
        planned.append({
            **it,
            "target_lufs": target_lufs,
            "error_db": error_db,
            "desired_delta_db": desired_delta,
            "delta_db": applied_delta,
            "after_db": after_db,
            "clamped": abs(applied_delta - desired_delta) > 0.05,
        })

    # Second pass: Master headroom anti-clipping guard (uniform downward shift preserves role ratios!).
    def _predict_master_peak(rows: list[dict[str, Any]]) -> float | None:
        peaks_lin: list[float] = []
        for row in rows:
            pk = row["peak_dbfs"]
            if pk is None:
                continue
            pred_db = pk + row["delta_db"]
            peaks_lin.append(10.0 ** (pred_db / 20.0))
        if not peaks_lin:
            return None
        rms_peak_lin = math.sqrt(sum(p * p for p in peaks_lin))
        combined = max(max(peaks_lin), rms_peak_lin)
        return 20.0 * math.log10(combined) if combined > 1e-12 else None

    pred_peak_before_trim = _predict_master_peak(planned)
    master_trim_db = 0.0
    warnings: list[str] = []
    if pred_peak_before_trim is not None and pred_peak_before_trim > max_master_peak:
        excess = pred_peak_before_trim - max_master_peak
        master_trim_db = round(-excess, 2)
        for row in planned:
            shifted_delta = max(-max_step, min(max_step, row["delta_db"] - excess))
            new_after = max(FL_FADER_MIN_DB, min(FL_FADER_MAX_DB, row["before_db"] + shifted_delta))
            row["delta_db"] = new_after - row["before_db"]
            row["after_db"] = new_after
            row["clamped"] = row["clamped"] or abs(row["delta_db"] - (row["desired_delta_db"] - excess)) > 0.05

    pred_peak_after = _predict_master_peak(planned)
    if pred_peak_after is not None and pred_peak_after > max_master_peak + 0.1:
        warnings.append(
            f"Predicted Master peak ({pred_peak_after:+.1f} dBFS) still exceeds {max_master_peak:+.1f} dBFS "
            f"after max_step_db={max_step:g} dB; run one more balancing pass or trim track gain."
        )

    adjustments: list[dict[str, Any]] = []
    role_summary: dict[str, dict[str, Any]] = {}
    for row in planned:
        delta_r = round(row["delta_db"], 2)
        after_r = round(row["after_db"], 2)
        before_r = round(row["before_db"], 2)
        role_summary[row["key"]] = {
            "role": row["role"],
            "track": row["track"],
            "name": row["name"],
            "measured_lufs": round(row["measured_lufs"], 2),
            "target_lufs": round(row["target_lufs"], 2),
            "error_db": round(row["error_db"], 2),
            "before_db": before_r,
            "after_db": after_r,
            "delta_db": delta_r,
        }
        if abs(delta_r) >= 0.25:
            adjustments.append({
                "key": row["key"],
                "track": row["track"],
                "role": row["role"],
                "name": row["name"],
                "measured_lufs": round(row["measured_lufs"], 2),
                "target_lufs": round(row["target_lufs"], 2),
                "error_db": round(row["error_db"], 2),
                "before_db": before_r,
                "after_db": after_r,
                "delta_db": delta_r,
                "clamped": bool(row["clamped"]),
            })

    worst_overlap = _detect_worst_overlap(items, spec.get("clash_pairs") or [])

    out: dict[str, Any] = {
        "ok": True,
        "profile": profile_name,
        "anchor_role": anchor_role,
        "anchor_lufs": round(anchor_lufs, 2),
        "target_offsets_db": effective_offsets,
        "reference_used": reference_used,
        "master_headroom_trim_db": master_trim_db,
        "predicted_master_peak_dbfs": round(pred_peak_after, 2) if pred_peak_after is not None else None,
        "adjustments": adjustments,
        "role_summary": role_summary,
        "skipped": skipped,
        "worst_overlap": worst_overlap,
        "max_step_db": max_step,
    }
    if warnings:
        out["warnings"] = warnings
    return out


# ---------------------------------------------------------------------------
# 3. Reference role-ratio derivation (pre-split stems or stem separation)
# ---------------------------------------------------------------------------

def derive_reference_role_levels(reference_path: str | Path) -> dict[str, Any]:
    """Derive canonical role loudness levels (LUFS) from a reference WAV or pre-split stems directory."""
    from . import loudness

    ref = Path(reference_path).expanduser().resolve()
    if not ref.exists():
        raise FileNotFoundError(f"Reference path not found: {ref}")

    def _measure_stem_lufs(wav: Path) -> tuple[float | None, dict[str, Any] | None]:
        rep = loudness.measure(str(wav))
        lvl = rep.get("short_term_max_lufs")
        if lvl is None:
            lvl = rep.get("integrated_lufs")
        if lvl is None:
            lvl = rep.get("rms_dbfs")
        return (float(lvl) if lvl is not None and math.isfinite(lvl) else None), rep

    def _extract_from_stem_files(files: dict[str, Path], source: str) -> dict[str, Any]:
        role_levels: dict[str, float] = {}
        stem_reports: dict[str, float | None] = {}
        # First map any direct canonical role files (e.g. kick.wav, bass_808.wav, vocal.wav).
        for stem_name, wav in files.items():
            lvl, rep = _measure_stem_lufs(wav)
            stem_reports[stem_name] = round(lvl, 2) if lvl is not None else None
            if lvl is None:
                continue
            key = stem_name.strip().lower()
            if key in ("vocals", "vocal", "vox"):
                role_levels["vocal"] = round(lvl, 2)
            elif key in ("bass", "bass_808", "808", "sub"):
                role_levels["bass_808"] = round(lvl, 2)
            elif key == "kick":
                role_levels["kick"] = round(lvl, 2)
            elif key == "drums":
                role_levels["drums"] = round(lvl, 2)
                if "kick" not in role_levels and rep is not None:
                    # Estimate kick relative level from sub+bass concentration inside the drum stem.
                    bands = rep.get("bands") or {}
                    sub_rel = (bands.get("Sub") or {}).get("relative_db")
                    bass_rel = (bands.get("Bass") or {}).get("relative_db")
                    low_vals = [v for v in (sub_rel, bass_rel) if isinstance(v, (int, float)) and math.isfinite(v)]
                    low_boost = max(-4.0, min(1.5, (max(low_vals) + 4.0) * 0.4)) if low_vals else 0.0
                    role_levels["kick"] = round(lvl + low_boost, 2)
            elif key == "other":
                role_levels.setdefault("lead", round(lvl, 2))
                role_levels.setdefault("chords_pad", round(lvl - 2.0, 2))
            else:
                cr = _canonical_role(key)
                if cr is not None:
                    role_levels[cr] = round(lvl, 2)
        return {
            "ok": bool(role_levels),
            "source": source,
            "reference_path": str(ref),
            "role_levels": role_levels,
            "stem_lufs": stem_reports,
        }

    # Case A: reference_path is a directory of pre-split stem WAVs.
    if ref.is_dir():
        wavs = {p.stem.lower(): p for p in sorted(ref.glob("*.wav"))}
        if not wavs:
            return {"ok": False, "error": f"No .wav stem files found in directory {ref}", "role_levels": {}}
        return _extract_from_stem_files(wavs, source="presplit_dir")

    # Case B: sibling `<stem>_stems/` directory already has pre-split 4-stems.
    sibling = ref.parent / f"{ref.stem}_stems"
    if sibling.is_dir():
        sib_wavs = {p.stem.lower(): p for p in sorted(sibling.glob("*.wav"))}
        if {"vocals", "drums", "bass"} & set(sib_wavs):
            return _extract_from_stem_files(sib_wavs, source="sibling_stems_dir")

    # Case C: run built-in stem separation (Demucs if available, else zero-download DSP).
    from . import stem_separation

    with tempfile.TemporaryDirectory(prefix="flmcp-ref-stems-") as td:
        sep = stem_separation.separate_stems(ref, output_dir=td, backend="auto")
        if not sep.get("ok"):
            return {
                "ok": False,
                "error": str(sep.get("error") or "Reference stem separation failed"),
                "role_levels": {},
            }
        stem_files = {name: Path(info["path"]) for name, info in (sep.get("stems") or {}).items() if info.get("path")}
        return _extract_from_stem_files(stem_files, source=f"stem_separation:{sep.get('backend', 'auto')}")


# ---------------------------------------------------------------------------
# 4. Shared live solo + transport audition context helpers
# ---------------------------------------------------------------------------

def _snapshot_transport_and_section(
    call_bridge: Any,
    start_bar: float | None,
    end_bar: float | None,
    state: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Capture original transport/selection state and configure bar range when requested.

    ``state`` is caller-owned and filled in *incrementally*: each change is recorded
    right after it succeeds, so if a later step (e.g. ``arrangement.setSelection``)
    raises, the caller's ``finally`` can still restore everything already changed.
    ``stopped_transport`` is True only when this snapshot actually stopped playback.
    """
    if state is None:
        state = {}
    status = _bridge_call(call_bridge, "transport.status") or {}
    if status.get("is_recording"):
        raise ValueError("Stop recording in FL Studio before running live solo capture")

    state.update({
        "was_playing": bool(status.get("is_playing")),
        "orig_position_ticks": status.get("position_ticks"),
        "orig_loop_mode": status.get("loop_mode"),
        "selection": None,
        "start_tick": None,
        "stopped_transport": False,
        "modified_selection": False,
        "modified_loop_mode": False,
    })
    if start_bar is not None or end_bar is not None:
        selection = _bridge_call(call_bridge, "arrangement.selectionStatus") or {}
        state["selection"] = selection
        if state["was_playing"]:
            _bridge_call(call_bridge, "transport.stop")
            state["stopped_transport"] = True
        if state["orig_loop_mode"] and state["orig_loop_mode"] != "song":
            # Mark before calling: a raised-but-applied change must still be undone.
            state["modified_loop_mode"] = True
            _bridge_call(call_bridge, "transport.setLoopMode", mode="song")
        if selection.get("can_set"):
            state["modified_selection"] = True
            if end_bar is None:
                _bridge_call(call_bridge, "arrangement.clearSelection")
            else:
                _bridge_call(call_bridge, "arrangement.setSelection", start_bar=start_bar, end_bar=end_bar)
        ticks_per_bar = selection.get("ticks_per_bar") or 384
        state["start_tick"] = round((float(start_bar or 1.0) - 1.0) * float(ticks_per_bar))
    return state


def _restore_step(warnings: list[str], label: str, fn: Callable[[], Any]) -> None:
    """Run one restore step in isolation and record a warning when it fails."""
    try:
        res = fn()
    except Exception as exc:  # noqa: BLE001 - every restore step must run
        log.warning("Restore step %s failed", label, exc_info=True)
        warnings.append(f"{label} failed: {exc}")
        return
    if isinstance(res, dict) and res.get("ok") is False:
        warnings.append(f"{label} failed: {res.get('error') or 'unknown error'}")


def _restore_transport_and_section(call_bridge: Any, state: dict[str, Any] | None) -> list[str]:
    """Restore selection, loop mode, position and playback; return one warning per failed step.

    The transport is restarted only when the snapshot itself stopped it *and* FL is not
    already playing (``transport.start`` toggles play/pause, so blindly calling it would
    pause a song that is playing). The playhead is not moved while a song we never
    stopped keeps playing.
    """
    warnings: list[str] = []
    if not state:
        return warnings
    sel = state.get("selection")
    if state.get("modified_selection") and isinstance(sel, dict):
        if sel.get("active") and sel.get("start_tick") is not None and sel.get("end_tick") is not None:
            _restore_step(warnings, "arrangement.setSelection", lambda: _bridge_call(
                call_bridge,
                "arrangement.setSelection",
                start_tick=sel["start_tick"],
                end_tick=sel["end_tick"],
            ))
        else:
            _restore_step(warnings, "arrangement.clearSelection",
                          lambda: _bridge_call(call_bridge, "arrangement.clearSelection"))
    if state.get("modified_loop_mode") and state.get("orig_loop_mode"):
        _restore_step(warnings, "transport.setLoopMode",
                      lambda: _bridge_call(call_bridge, "transport.setLoopMode", mode=state["orig_loop_mode"]))
    stopped = bool(state.get("stopped_transport"))
    if state.get("orig_position_ticks") is not None and (stopped or not state.get("was_playing")):
        _restore_step(warnings, "transport.setPosition", lambda: _bridge_call(
            call_bridge, "transport.setPosition", unit="ticks", position=state["orig_position_ticks"],
        ))
    if stopped:
        try:
            status = _bridge_call(call_bridge, "transport.status") or {}
        except Exception as exc:  # noqa: BLE001
            status = None
            warnings.append(f"transport.status failed: {exc}")
        if isinstance(status, dict) and not status.get("is_playing"):
            _restore_step(warnings, "transport.start", lambda: _bridge_call(call_bridge, "transport.start"))
    return warnings


def _restore_mixer_solo_mute(
    call_bridge: Any,
    orig_states: dict[int, tuple[bool, bool]],
    last_soloed: int | set[int] | list[int] | tuple[int, ...] | None,
) -> list[str]:
    """Unconditionally restore original solo/mute states for every mixer track.

    ``last_soloed`` accepts either a single track index, a collection of all tracks
    potentially soloed during capture, or ``None``. Every tracked solo is cleared first,
    then ``orig_states`` is always reapplied (even when no track was recorded as soloed,
    e.g. when ``mixer.solo`` raised after FL applied it). Returns one warning per
    failed step.
    """
    warnings: list[str] = []
    if last_soloed is None:
        to_unsolo: list[int] = []
    elif isinstance(last_soloed, int) and not isinstance(last_soloed, bool):
        to_unsolo = [last_soloed]
    else:
        to_unsolo = sorted({int(t) for t in last_soloed})

    for tr_idx in to_unsolo:
        _restore_step(
            warnings,
            f"mixer.solo(track={tr_idx}, solo=False)",
            lambda idx=tr_idx: _bridge_call(call_bridge, "mixer.solo", track=idx, solo=False),
        )
    restore_edits: list[tuple[str, dict[str, Any]]] = [
        ("mixer.solo", {"track": idx, "solo": True})
        for idx, (_muted, soloed) in sorted(orig_states.items())
        if soloed
    ]
    restore_edits.extend(
        ("mixer.mute", {"track": idx, "muted": muted})
        for idx, (muted, _soloed) in sorted(orig_states.items())
    )
    try:
        warnings.extend(_bridge_batch(call_bridge, restore_edits))
    except Exception as exc:  # noqa: BLE001
        log.warning("Failed restoring mixer solo/mute state", exc_info=True)
        warnings.append(f"mixer solo/mute restore failed: {exc}")
    return warnings


def _capture_with_transport(
    call_bridge: Any,
    capture_fn: Callable[..., dict[str, Any]],
    seconds: float,
    transport_state: dict[str, Any],
    *,
    output_path: str | Path | None = None,
    strict_fl_only: bool = True,
) -> dict[str, Any]:
    if transport_state.get("start_tick") is not None:
        _bridge_call(call_bridge, "transport.setPosition", unit="ticks", position=transport_state["start_tick"])
    started = False
    status = _bridge_call(call_bridge, "transport.status") or {}
    if not status.get("is_playing"):
        _bridge_call(call_bridge, "transport.start")
        started = True
        if _PLAY_SETTLE_SEC > 0:
            time.sleep(_PLAY_SETTLE_SEC)
    try:
        try:
            return _invoke_capture(
                capture_fn,
                seconds,
                output_path=output_path,
                strict_fl_only=strict_fl_only,
            )
        except ValueError:
            if seconds <= 60.0 or output_path is None:
                raise
            # Underlying live capture enforces a 60 s per-call cap: stitch contiguous <= 60 s chunks.
            import numpy as np
            import soundfile as sf

            dest = Path(output_path)
            dest.parent.mkdir(parents=True, exist_ok=True)
            chunk_paths: list[Path] = []
            remaining = float(seconds)
            last_cap: dict[str, Any] = {}
            any_signal = False
            try:
                chunk_idx = 0
                while remaining > 1e-3:
                    seg_sec = min(60.0, remaining)
                    if remaining - seg_sec < 0.5 and remaining - seg_sec > 1e-3:
                        seg_sec = remaining / 2.0
                    chunk_path = dest.parent / f".{dest.stem}_chunk{chunk_idx}.wav"
                    chunk_idx += 1
                    cap = _invoke_capture(
                        capture_fn,
                        seg_sec,
                        output_path=chunk_path,
                        strict_fl_only=strict_fl_only,
                    )
                    last_cap = cap
                    recorded = Path(str(cap.get("path") or chunk_path))
                    chunk_paths.append(recorded)
                    if not cap.get("silent_capture"):
                        any_signal = True
                    remaining -= seg_sec

                arrays = []
                sr_out = 48000
                ch_out = 2
                for cp in chunk_paths:
                    arr, sr_c = sf.read(str(cp), dtype="float32", always_2d=True)
                    sr_out = int(sr_c)
                    ch_out = int(arr.shape[1])
                    arrays.append(arr)
                joined = np.concatenate(arrays, axis=0) if arrays else np.zeros((0, ch_out), dtype=np.float32)
                sf.write(str(dest), joined, sr_out, subtype="PCM_24")
                return {
                    **last_cap,
                    "ok": True,
                    "path": str(dest),
                    "sample_rate": sr_out,
                    "channels": ch_out,
                    "seconds": round(len(joined) / float(sr_out), 3) if sr_out > 0 else round(float(seconds), 3),
                    "silent_capture": not any_signal,
                    "temporary": False,
                }
            finally:
                for cp in chunk_paths:
                    if cp != dest:
                        cp.unlink(missing_ok=True)
    finally:
        if started:
            try:
                _bridge_call(call_bridge, "transport.stop")
            except Exception:
                log.warning("Failed stopping FL transport after capture", exc_info=True)


def _group_tracks_by_bus(
    all_tracks: list[dict[str, Any]],
    candidate_tracks: list[int],
) -> tuple[list[int], dict[str, list[int]]]:
    """Collapse insert tracks that feed a non-Master bus into their top-level bus stem tracks."""
    topo_cache = {tr: analyze_solo_topology(all_tracks, tr) for tr in candidate_tracks}
    bus_tracks: list[int] = []
    seen_bus: set[int] = set()
    bus_groups: dict[str, list[int]] = {}

    for tr in candidate_tracks:
        topo = topo_cache[tr]
        downstream = topo.get("downstream_buses") or []
        if not topo.get("routes_directly_to_master") and downstream:
            # Prefer downstream buses that feed Master directly; else use the terminal bus(es).
            direct_buses = [
                b for b in downstream
                if analyze_solo_topology(all_tracks, b).get("routes_directly_to_master")
            ]
            targets = direct_buses or [downstream[-1]]
            for b in targets:
                if b not in seen_bus:
                    seen_bus.add(b)
                    bus_tracks.append(b)
                bus_groups.setdefault(str(b), [])
                if tr not in bus_groups[str(b)]:
                    bus_groups[str(b)].append(tr)
        else:
            if tr not in seen_bus:
                seen_bus.add(tr)
                bus_tracks.append(tr)
            feeders = topo.get("upstream_feeders") or []
            if feeders:
                grp = bus_groups.setdefault(str(tr), [])
                for f_tr in feeders:
                    if f_tr not in grp:
                        grp.append(f_tr)

    for k in bus_groups:
        bus_groups[k] = sorted(bus_groups[k])
    return sorted(bus_tracks), bus_groups


def _detect_parallel_fx_returns(
    all_tracks: list[dict[str, Any]],
    channels: list[dict[str, Any]],
    bus_tracks: list[int],
) -> dict[int, dict[str, Any]]:
    """Detect parallel FX return tracks among `bus_tracks`.

    A track `ret` in `bus_tracks` is classified as a parallel FX return when:
      1. It has no direct non-automation channels routed to it (send-fed return bus).
      2. It receives positive audio sends from one or more active (unmuted) source tracks.
      3. Every active feeder of `ret` ALSO routes audio directly to Master (0) or through
         another printed bus track (`!= ret`) in `bus_tracks`.
    """
    by_idx: dict[int, dict[str, Any]] = {}
    master_send_level_map: dict[int, float] = {}
    audio_feeders: dict[int, list[int]] = {}

    for t in all_tracks or ():
        if not isinstance(t, dict):
            continue
        idx = _parse_track_int(t.get("index"))
        if idx is None:
            continue
        by_idx[idx] = t
        a_sends, _sc_sends, _has_r = _extract_track_routes(t)
        raw_mlvl = _parse_level(t.get("master_send_level"))
        if raw_mlvl is None and isinstance(t.get("send_levels"), dict):
            raw_mlvl = _parse_level(t["send_levels"].get(0, t["send_levels"].get("0")))
        master_send_level_map[idx] = raw_mlvl if (raw_mlvl is not None and raw_mlvl > 1e-6) else 0.8
        for dst in a_sends:
            if dst > 0:
                audio_feeders.setdefault(dst, []).append(idx)

    fed_by_channels: set[int] = set()
    for ch in channels or ():
        if not isinstance(ch, dict) or ch.get("type") == 5:
            continue
        tr = _parse_track_int(ch.get("fx_track", ch.get("mixer_track", ch.get("target_fx_track"))))
        if tr is not None and tr > 0:
            fed_by_channels.add(tr)

    bus_set = set(bus_tracks)
    topo_by_bus = {b: analyze_solo_topology(all_tracks, b) for b in bus_tracks}

    parallel_returns: dict[int, dict[str, Any]] = {}
    for ret in sorted(bus_tracks):
        if ret in fed_by_channels:
            continue
        direct_feeders = sorted(
            {
                src
                for src in audio_feeders.get(ret, ())
                if src > 0 and src != ret and not (by_idx.get(src) or {}).get("is_muted")
            }
        )
        if not direct_feeders:
            continue

        all_parallel = True
        printed_with_stems: set[int] = set()
        for src in direct_feeders:
            src_topo = topo_by_bus.get(src) or analyze_solo_topology(all_tracks, src)
            other_printed_buses = [
                b for b in (src_topo.get("downstream_buses") or ())
                if b != ret and b in bus_set
            ]
            routes_direct_master = bool(src_topo.get("routes_directly_to_master"))
            if not routes_direct_master and not other_printed_buses:
                all_parallel = False
                break
            if routes_direct_master and src in bus_set and ret in (src_topo.get("downstream_buses") or ()):
                printed_with_stems.add(src)
            for b in other_printed_buses:
                printed_with_stems.add(b)

        if not all_parallel:
            continue

        covered_by_source_print = True
        for src in direct_feeders:
            src_topo = topo_by_bus.get(src) or analyze_solo_topology(all_tracks, src)
            if src in bus_set and ret in (src_topo.get("downstream_buses") or ()):
                continue
            carrier_prints_ret = any(
                b != ret
                and src in (topo_by_bus[b].get("upstream_feeders") or ())
                and ret in (topo_by_bus[b].get("downstream_buses") or ())
                for b in bus_tracks
            )
            if not carrier_prints_ret:
                covered_by_source_print = False
                break

        ret_topo = topo_by_bus[ret]
        all_upstream = set(ret_topo.get("upstream_feeders") or ()) | set(direct_feeders)
        direct_master_feeders: dict[int, float] = {}
        for up in sorted(all_upstream):
            up_topo = topo_by_bus.get(up) or analyze_solo_topology(all_tracks, up)
            if up_topo.get("routes_directly_to_master"):
                direct_master_feeders[up] = master_send_level_map.get(up, 0.8)

        ret_name = str((by_idx.get(ret) or {}).get("name") or f"Insert {ret}")
        parallel_returns[ret] = {
            "track": ret,
            "name": ret_name,
            "feeders": direct_feeders,
            "printed_with_stems": sorted(printed_with_stems),
            "covered_by_source_print": covered_by_source_print,
            "direct_master_feeders": direct_master_feeders,
        }
    return parallel_returns


def _active_insert_tracks(all_tracks: list[dict[str, Any]], channels: list[dict[str, Any]]) -> list[int]:
    fed = {
        ch.get("fx_track", ch.get("mixer_track"))
        for ch in channels or ()
        if isinstance(ch, dict) and ch.get("type") != 5
    }
    destinations = {
        dst
        for t in all_tracks
        if isinstance(t, dict)
        for dst in (t.get("sends") or ())
        if isinstance(dst, int) and dst > 0
    }
    active: list[int] = []
    for t in all_tracks:
        if not isinstance(t, dict):
            continue
        idx = t.get("index")
        if isinstance(idx, bool) or not isinstance(idx, int) or idx <= 0:
            continue
        if t.get("is_muted"):
            continue
        if (
            idx in fed
            or idx in destinations
            or not _is_default_track_name(t)
            or t.get("customized")
            or t.get("slots")
        ):
            active.append(idx)
    return active


# ---------------------------------------------------------------------------
# 5. Live multi-track role balancing
# ---------------------------------------------------------------------------

def _clear_preexisting_solos(
    call_bridge: Any,
    all_tracks: list[dict[str, Any]],
    by_idx: dict[int, dict[str, Any]],
    orig_states: dict[int, tuple[bool, bool]],
    solo_ctx: dict[str, Any],
) -> tuple[list[dict[str, Any]], dict[int, dict[str, Any]], dict[int, tuple[bool, bool]], bool]:
    """Clear any pre-existing soloed track(s) and re-read true non-solo mute states.

    Must be invoked inside the caller's ``try: ... finally:`` block so ``orig_states``
    is unconditionally restored if any subsequent step fails or returns early.
    """
    orig_soloed = [idx for idx, (_m, s) in sorted(orig_states.items()) if s]
    if not orig_soloed:
        return all_tracks, by_idx, dict(orig_states), False

    for idx in orig_soloed:
        resp = _bridge_call(call_bridge, "mixer.solo", track=idx, solo=False)
        _check_bridge_ok(resp, f"mixer.solo(track={idx}, solo=False)")
        solo_ctx.setdefault("cleared_orig_solos", set()).add(idx)

    refreshed = (_bridge_call(call_bridge, "mixer.allTracks", include_empty=True, layout=True) or {}).get("tracks") or []
    if refreshed:
        new_by_idx = {int(t["index"]): t for t in refreshed if isinstance(t, dict) and isinstance(t.get("index"), int)}
        new_states = {
            idx: (bool(t.get("is_muted")), bool(t.get("is_solo")))
            for idx, t in new_by_idx.items()
        }
        return refreshed, new_by_idx, new_states, True
    return all_tracks, by_idx, dict(orig_states), True


def balance_mix_live(
    call_bridge: Any,
    capture_fn: Callable[..., dict[str, Any]],
    *,
    profile: str = "trap",
    reference_path: str | None = None,
    tracks: list[int] | None = None,
    seconds: float = 4.0,
    start_bar: float | None = None,
    end_bar: float | None = None,
    max_step_db: float = 6.0,
    strict_fl_only: bool = True,
    preserve_routing: bool = True,
    dry_run: bool = True,
    progress_cb: Callable[[dict[str, Any]], None] | None = None,
    memory_roles: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Solo each active role track/bus, measure live short-term LUFS + tonal bands, plan, and optionally apply.

    When ``preserve_routing=True`` (default) and a track routes through non-Master
    downstream buses or receives upstream bus feeders/sidechains, uses explicit mute
    isolation instead of native solo. If any track starts soloed, clears existing
    solo(s) inside ``try:`` and re-reads ``mixer.allTracks`` to discover true non-solo
    mute states while unconditionally restoring ``orig_states`` and transport state in
    ``finally``. When present, ``routing_topology`` is keyed by stringified track index
    (e.g. ``"1"``) for JSON consistency. When ``reference_path`` is supplied (audio file
    or pre-split stems directory), derives reference role ratios automatically.
    """
    if isinstance(seconds, bool) or not isinstance(seconds, (int, float)) or not math.isfinite(seconds) or not 0.5 <= seconds <= 60.0:
        raise ValueError("seconds must be finite and between 0.5 and 60.0")
    if isinstance(max_step_db, bool) or not isinstance(max_step_db, (int, float)) or not math.isfinite(max_step_db) or not 0.5 <= max_step_db <= 12.0:
        raise ValueError("max_step_db must be finite and between 0.5 and 12.0")
    profile_name, _ = _resolve_profile(profile)
    norm_start, norm_end = _validate_bar_range(start_bar, end_bar)

    all_tracks = (_bridge_call(call_bridge, "mixer.allTracks", include_empty=True, layout=True) or {}).get("tracks") or []
    channels = (_bridge_call(call_bridge, "channels.all") or {}).get("channels") or []
    by_idx = {int(t["index"]): t for t in all_tracks if isinstance(t, dict) and isinstance(t.get("index"), int)}
    orig_states = {
        idx: (bool(t.get("is_muted")), bool(t.get("is_solo")))
        for idx, t in by_idx.items()
    }

    validated_tracks: list[int] | None = None
    if tracks is not None:
        validated_tracks = []
        seen: set[int] = set()
        for raw_t in tracks:
            if isinstance(raw_t, bool) or not isinstance(raw_t, int) or raw_t <= 0:
                raise ValueError(f"tracks must contain positive insert indices (>= 1), got {raw_t!r}")
            if raw_t not in by_idx:
                raise ValueError(f"Mixer track {raw_t} is out of range for this project")
            if raw_t not in seen:
                seen.add(raw_t)
                validated_tracks.append(raw_t)

    from . import loudness

    role_measurements: dict[str, dict[str, Any]] = {}
    provenances: list[dict[str, Any]] = []
    ref_info: dict[str, Any] | None = None
    ref_role_levels: dict[str, float] | None = None
    target_roles: dict[int, str] = {}
    routing_topology: dict[str, dict[str, Any]] = {}
    routing_warnings: list[str] = []

    transport_state: dict[str, Any] = {}
    solo_ctx: dict[str, Any] = {"soloed_tracks": set(), "last_soloed": None, "cleared_orig_solos": set()}
    restore_warnings: list[str] = []
    mixer_dirty = False

    try:
        if any(s for _m, s in orig_states.values()):
            mixer_dirty = True
        all_tracks, by_idx, effective_states, cleared_any = _clear_preexisting_solos(
            call_bridge, all_tracks, by_idx, orig_states, solo_ctx,
        )
        mixer_dirty = mixer_dirty or cleared_any

        inferred = infer_mixer_roles(all_tracks, channels, memory_roles=memory_roles)
        if validated_tracks is not None:
            target_tracks = validated_tracks
            target_roles = {t: inferred[t] for t in target_tracks if t in inferred}
        else:
            target_tracks = [
                idx for idx in sorted(inferred)
                if idx in by_idx and not by_idx[idx].get("is_muted")
            ]
            target_roles = {t: inferred[t] for t in target_tracks}

        if not target_roles:
            return {
                "ok": False,
                "dry_run": dry_run,
                "applied": False,
                "profile": profile_name,
                "error": "No active mixer tracks with recognized musical roles were found to balance.",
                "hint": "Name mixer tracks (e.g. Kick, 808, Drums, Vocal, Lead, Pad) or pass explicit `tracks` / `memory_roles`.",
                "roles": {},
            }

        # Optional reference role ratio derivation.
        if reference_path is not None:
            ref_info = derive_reference_role_levels(reference_path)
            if ref_info.get("ok") and ref_info.get("role_levels"):
                ref_role_levels = ref_info["role_levels"]

        role_counts: dict[str, int] = {}
        for r in target_roles.values():
            role_counts[r] = role_counts.get(r, 0) + 1

        measured_tracks = [t for t in target_tracks if t in target_roles]
        topo_by_track, routing_topology, routing_warnings = _collect_routing_report(
            all_tracks, measured_tracks, preserve_routing=bool(preserve_routing),
        )

        _snapshot_transport_and_section(call_bridge, norm_start, norm_end, transport_state)
        mixer_dirty = True
        for pos, tr_idx in enumerate(measured_tracks, start=1):
            role = target_roles[tr_idx]
            tr_info = by_idx[tr_idx]
            tr_name = str(tr_info.get("name") or f"Insert {tr_idx}")
            if progress_cb is not None:
                progress_cb({
                    "phase": "measuring",
                    "step": pos,
                    "total": len(measured_tracks),
                    "track": tr_idx,
                    "role": role,
                    "name": tr_name,
                })
            _isolate_track_for_capture(
                call_bridge,
                tr_idx,
                effective_states,
                topo_by_track[tr_idx],
                preserve_routing=bool(preserve_routing),
                solo_ctx=solo_ctx,
            )
            cap = _capture_with_transport(
                call_bridge,
                capture_fn,
                float(seconds),
                transport_state,
                strict_fl_only=strict_fl_only,
            )
            wav_path = Path(str(cap["path"]))
            try:
                rep = loudness.measure(str(wav_path))
            finally:
                if cap.get("temporary"):
                    wav_path.unlink(missing_ok=True)
            if isinstance(cap.get("capture_provenance"), dict):
                provenances.append({"track": tr_idx, "role": role, **cap["capture_provenance"]})
            st_lufs = rep.get("short_term_max_lufs")
            if st_lufs is None:
                st_lufs = rep.get("integrated_lufs")
            meas_key = role if role_counts[role] == 1 else f"{role}:{tr_idx}"
            role_measurements[meas_key] = {
                "track": tr_idx,
                "role": role,
                "name": tr_name,
                "volume_db": float(tr_info.get("volume_db") if tr_info.get("volume_db") is not None else 0.0),
                "short_term_lufs": round(float(st_lufs), 2) if st_lufs is not None else None,
                "integrated_lufs": round(float(rep["integrated_lufs"]), 2) if rep.get("integrated_lufs") is not None else None,
                "peak_dbfs": round(float(rep["sample_peak_dbfs"]), 2) if rep.get("sample_peak_dbfs") is not None else None,
                "true_peak_dbtp": round(float(rep["true_peak_dbtp"]), 2) if rep.get("true_peak_dbtp") is not None else None,
                "bands": rep.get("bands") or {},
                "silent": bool(cap.get("silent_capture") or st_lufs is None),
            }
    finally:
        if mixer_dirty:
            restore_warnings.extend(_restore_mixer_solo_mute(call_bridge, orig_states, solo_ctx["soloed_tracks"]))
        restore_warnings.extend(_restore_transport_and_section(call_bridge, transport_state))

    routing_extra: dict[str, Any] = {}
    if routing_topology:
        routing_extra["routing_topology"] = routing_topology
    if routing_warnings:
        routing_extra["routing_warnings"] = routing_warnings

    plan = plan_role_balance(
        role_measurements,
        profile=profile_name,
        reference_role_levels=ref_role_levels,
        max_step_db=max_step_db,
    )
    if not plan.get("ok"):
        return {
            **plan,
            "dry_run": dry_run,
            "applied": False,
            "roles": target_roles,
            "measurements": role_measurements,
            "reference": ref_info,
            "capture_provenance": provenances,
            "restore_warnings": restore_warnings,
            **routing_extra,
        }

    if dry_run or not plan["adjustments"]:
        return {
            "ok": True,
            "dry_run": dry_run,
            "applied": False,
            "profile": profile_name,
            "roles": target_roles,
            "measurements": role_measurements,
            "plan": plan,
            "deltas": [],
            "worst_overlap": plan.get("worst_overlap"),
            "reference": ref_info,
            "capture_provenance": provenances,
            "restore_warnings": restore_warnings,
            **routing_extra,
        }

    # Apply bounded dB fader moves.
    if progress_cb is not None:
        progress_cb({"phase": "applying", "total": len(plan["adjustments"])})
    try:
        _bridge_call(call_bridge, "project.saveUndo", name=f"fLMCP role balance ({profile_name})")
    except Exception:
        log.debug("project.saveUndo unavailable or failed before role balance apply", exc_info=True)

    deltas: list[dict[str, Any]] = []
    all_ok = True
    for adj in plan["adjustments"]:
        tr = adj["track"]
        if tr is None:
            continue
        res = _bridge_call(call_bridge, "mixer.setVolumeDb", track=tr, db=adj["after_db"])
        ok_step = not (isinstance(res, dict) and res.get("ok") is False)
        all_ok = all_ok and ok_step
        deltas.append({
            "track": tr,
            "role": adj["role"],
            "name": adj["name"],
            "before_db": adj["before_db"],
            "after_db": adj["after_db"],
            "delta_db": adj["delta_db"],
            "ok": ok_step,
            "expected_db": res.get("expected_db") if isinstance(res, dict) else adj["after_db"],
        })

    return {
        "ok": all_ok,
        "dry_run": False,
        "applied": bool(deltas),
        "profile": profile_name,
        "roles": target_roles,
        "measurements": role_measurements,
        "plan": plan,
        "deltas": deltas,
        "worst_overlap": plan.get("worst_overlap"),
        "reference": ref_info,
        "capture_provenance": provenances,
        "restore_warnings": restore_warnings,
        **routing_extra,
    }


# ---------------------------------------------------------------------------
# 6. Live solo multi-stem bounce
# ---------------------------------------------------------------------------

def bounce_live_stems(
    call_bridge: Any,
    capture_fn: Callable[..., dict[str, Any]],
    *,
    output_dir: str | Path,
    tracks: list[int] | None = None,
    include_master: bool = True,
    seconds: float = 8.0,
    tail_seconds: float = 0.0,
    start_bar: float | None = None,
    end_bar: float | None = None,
    strict_fl_only: bool = True,
    preserve_routing: bool = True,
    normalize_db: float | None = None,
    normalize_mode: Literal["linked", "independent", "none"] = "linked",
    group_by_bus: bool = False,
    fx_return_mode: Literal["printed_with_source", "isolated_wet", "all"] = "printed_with_source",
    progress_cb: Callable[[dict[str, Any]], None] | None = None,
) -> dict[str, Any]:
    """Solo active mixer tracks one-by-one and record live FL-only stems + BS.1770 manifest.

    Supports full-length songs up to 480.0 s (8 minutes) plus 0.0..10.0 s reverb/delay
    `tail_seconds`. When `normalize_db` is set:
      * `normalize_mode="linked"` (default): applies ONE shared headroom gain across all
        audible non-master stems so summing stems in any DAW preserves exact relative mix
        balance (while normalizing the optional `0_Master.wav` reference print separately).
      * `normalize_mode="independent"`: peak-normalizes each stem independently to `normalize_db`.
      * `normalize_mode="none"`: skips normalization and preserves raw levels.
    When `group_by_bus=True`, collapses bus-fed inserts into their top-level bus stems (e.g.
    Drum Bus, Synth Bus) instead of double-printing both feeders and buses. Independently of
    `group_by_bus`, parallel FX return buses are detected and handled according to
    `fx_return_mode`:
      * `"printed_with_source"` (default): keeps parallel FX returns unmuted when soloing a
        dry source that sends to them and skips printing duplicate parallel FX return stems
        separately when their feeders already print through them (recording
        `skipped_parallel_returns` in the manifest) so summing stems never double-prints dry+wet.
      * `"isolated_wet"`: keeps parallel FX return stems as pure wet stems by temporarily
        zeroing feeder->Master direct sends (restored in `finally`) while muting parallel
        returns during dry source passes.
      * `"all"`: preserves legacy print-every-track behavior.
    """
    if (
        isinstance(seconds, bool)
        or not isinstance(seconds, (int, float))
        or not math.isfinite(seconds)
        or not 0.5 <= seconds <= MAX_STEM_BOUNCE_SECONDS
    ):
        raise ValueError(f"seconds must be finite and between 0.5 and {MAX_STEM_BOUNCE_SECONDS}")
    if (
        isinstance(tail_seconds, bool)
        or not isinstance(tail_seconds, (int, float))
        or not math.isfinite(tail_seconds)
        or not 0.0 <= tail_seconds <= MAX_STEM_TAIL_SECONDS
    ):
        raise ValueError(f"tail_seconds must be finite and between 0.0 and {MAX_STEM_TAIL_SECONDS}")
    if normalize_mode not in ("linked", "independent", "none"):
        raise ValueError(
            f"normalize_mode must be 'linked', 'independent', or 'none', got {normalize_mode!r}"
        )
    if fx_return_mode not in ("printed_with_source", "isolated_wet", "all"):
        raise ValueError(
            f"fx_return_mode must be 'printed_with_source', 'isolated_wet', or 'all', got {fx_return_mode!r}"
        )
    if normalize_db is not None:
        if isinstance(normalize_db, bool) or not isinstance(normalize_db, (int, float)) or not math.isfinite(normalize_db):
            raise ValueError("normalize_db must be a finite number or None")
        if not -24.0 <= float(normalize_db) <= 0.0:
            raise ValueError("normalize_db must be between -24.0 and 0.0 dBFS")
    norm_start, norm_end = _validate_bar_range(start_bar, end_bar)
    capture_seconds = round(float(seconds) + float(tail_seconds), 3)

    out_dir = Path(output_dir).expanduser().resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    all_tracks = (_bridge_call(call_bridge, "mixer.allTracks", include_empty=True, layout=True) or {}).get("tracks") or []
    channels = (_bridge_call(call_bridge, "channels.all") or {}).get("channels") or []
    by_idx = {int(t["index"]): t for t in all_tracks if isinstance(t, dict) and isinstance(t.get("index"), int)}
    orig_states = {
        idx: (bool(t.get("is_muted")), bool(t.get("is_solo")))
        for idx, t in by_idx.items()
    }

    explicit_inserts: list[int] | None = None
    if tracks is not None:
        explicit_inserts = []
        seen: set[int] = set()
        for raw_t in tracks:
            if isinstance(raw_t, bool) or not isinstance(raw_t, int) or raw_t < 0:
                raise ValueError(f"tracks must contain non-negative mixer indices, got {raw_t!r}")
            if raw_t not in by_idx:
                raise ValueError(f"Mixer track {raw_t} is out of range for this project")
            if raw_t == 0:
                include_master = True
                continue
            if raw_t not in seen:
                seen.add(raw_t)
                explicit_inserts.append(raw_t)

    from . import loudness

    stems: list[dict[str, Any]] = []
    routing_topology: dict[str, dict[str, Any]] = {}
    routing_warnings: list[str] = []
    bus_groups: dict[str, list[int]] = {}
    parallel_fx_returns: dict[int, dict[str, Any]] = {}
    skipped_parallel_returns: list[dict[str, Any]] = []
    muted_master_sends: dict[int, float] = {}
    transport_state: dict[str, Any] = {}
    solo_ctx: dict[str, Any] = {"soloed_tracks": set(), "last_soloed": None, "cleared_orig_solos": set()}
    restore_warnings: list[str] = []
    mixer_dirty = False

    def _restore_muted_master_sends() -> list[str]:
        warns: list[str] = []
        for src_tr in sorted(list(muted_master_sends)):
            orig_lvl = muted_master_sends[src_tr]
            _restore_step(
                warns,
                f"mixer.setSendLevel(src_track={src_tr}, dst_track=0, level={orig_lvl})",
                lambda s=src_tr, lvl=orig_lvl: _bridge_call(
                    call_bridge, "mixer.setSendLevel", src_track=s, dst_track=0, level=lvl,
                ),
            )
            muted_master_sends.pop(src_tr, None)
        return warns

    try:
        if any(s for _m, s in orig_states.values()):
            mixer_dirty = True
        all_tracks, by_idx, effective_states, cleared_any = _clear_preexisting_solos(
            call_bridge, all_tracks, by_idx, orig_states, solo_ctx,
        )
        mixer_dirty = mixer_dirty or cleared_any

        roles = infer_mixer_roles(all_tracks, channels)
        insert_tracks = explicit_inserts if explicit_inserts is not None else _active_insert_tracks(all_tracks, channels)
        if group_by_bus and insert_tracks:
            insert_tracks, bus_groups = _group_tracks_by_bus(all_tracks, insert_tracks)
        if insert_tracks:
            parallel_fx_returns = _detect_parallel_fx_returns(all_tracks, channels, insert_tracks)
            if parallel_fx_returns and fx_return_mode == "printed_with_source":
                skip_set = {
                    ret_idx
                    for ret_idx, info in parallel_fx_returns.items()
                    if info.get("covered_by_source_print")
                }
                if skip_set:
                    insert_tracks = [tr for tr in insert_tracks if tr not in skip_set]
                    for ret_idx in sorted(skip_set):
                        info = parallel_fx_returns[ret_idx]
                        bus_groups.pop(str(ret_idx), None)
                        skipped_parallel_returns.append({
                            "track": ret_idx,
                            "name": info["name"],
                            "feeders": info["feeders"],
                            "printed_with_stems": info["printed_with_stems"],
                            "reason": (
                                f"Parallel FX return track {ret_idx} ({info['name']}) is already printed "
                                f"through its source stem(s) {info['printed_with_stems']}; skipped to prevent "
                                "dry+wet double-printing when stems are summed (pass fx_return_mode='isolated_wet' "
                                "for a separate wet-only return stem)."
                            ),
                        })

        capture_queue: list[tuple[int, bool]] = []
        if include_master and 0 in by_idx:
            capture_queue.append((0, True))
        capture_queue.extend((idx, False) for idx in insert_tracks)

        if not capture_queue:
            return {
                "ok": False,
                "output_dir": str(out_dir),
                "error": "No active mixer tracks available to bounce.",
                "stem_count": 0,
                "stems": [],
            }

        topo_by_track, routing_topology, routing_warnings = _collect_routing_report(
            all_tracks, insert_tracks, preserve_routing=bool(preserve_routing),
        )
        parallel_ret_set = set(parallel_fx_returns) if fx_return_mode == "isolated_wet" else set()
        printed_with_source_returns = (
            {
                ret_idx
                for ret_idx, info in parallel_fx_returns.items()
                if info.get("covered_by_source_print")
            }
            if fx_return_mode == "printed_with_source"
            else set()
        )

        _snapshot_transport_and_section(call_bridge, norm_start, norm_end, transport_state)
        for pos, (tr_idx, is_master) in enumerate(capture_queue, start=1):
            tr_info = by_idx[tr_idx]
            tr_name = str(tr_info.get("name") or ("Master" if is_master else f"Insert {tr_idx}"))
            filename = _sanitize_stem_name(tr_name, tr_idx)
            dest = out_dir / filename
            if progress_cb is not None:
                progress_cb({
                    "phase": "bouncing",
                    "step": pos,
                    "total": len(capture_queue),
                    "track": tr_idx,
                    "name": tr_name,
                    "is_master": is_master,
                    "filename": filename,
                })
            pass_zeroed_sends = False
            if not is_master:
                mixer_dirty = True
                pass_topo = topo_by_track[tr_idx]
                force_explicit = False
                pass_preserve_routing = bool(preserve_routing)
                if parallel_ret_set and tr_idx not in parallel_ret_set:
                    # Isolate dry source/bus by muting parallel FX returns that will be bounced separately.
                    stripped = [b for b in pass_topo.get("downstream_buses") or () if b in parallel_ret_set]
                    if stripped:
                        pass_topo = {
                            **pass_topo,
                            "downstream_buses": [b for b in pass_topo["downstream_buses"] if b not in parallel_ret_set],
                            "keep_unmuted_tracks": [t for t in pass_topo["keep_unmuted_tracks"] if t not in parallel_ret_set],
                        }
                        force_explicit = True
                elif parallel_ret_set and tr_idx in parallel_ret_set:
                    # Keep upstream feeders unmuted so the wet FX return receives signal while direct->Master is zeroed.
                    pass_preserve_routing = True
                    force_explicit = True
                elif printed_with_source_returns:
                    # Ensure skipped parallel FX returns stay unmuted when printing their dry source stem.
                    feeds_printed_ret = any(
                        b in printed_with_source_returns for b in (pass_topo.get("downstream_buses") or ())
                    )
                    if feeds_printed_ret:
                        pass_preserve_routing = True
                        force_explicit = True
                _isolate_track_for_capture(
                    call_bridge,
                    tr_idx,
                    effective_states,
                    pass_topo,
                    preserve_routing=pass_preserve_routing,
                    solo_ctx=solo_ctx,
                    force_explicit_mute=force_explicit,
                )
                if parallel_ret_set and tr_idx in parallel_ret_set:
                    # Isolate wet FX return by temporarily zeroing every feeder's direct send to Master (0).
                    direct_feeders = parallel_fx_returns[tr_idx].get("direct_master_feeders") or {}
                    for src_tr, orig_lvl in sorted(direct_feeders.items()):
                        muted_master_sends.setdefault(src_tr, orig_lvl)
                        resp_z = _bridge_call(
                            call_bridge, "mixer.setSendLevel", src_track=src_tr, dst_track=0, level=0.0,
                        )
                        _check_bridge_ok(resp_z, f"mixer.setSendLevel(src_track={src_tr}, dst_track=0, level=0.0)")
                        pass_zeroed_sends = True
            try:
                cap = _capture_with_transport(
                    call_bridge,
                    capture_fn,
                    capture_seconds,
                    transport_state,
                    output_path=dest,
                    strict_fl_only=strict_fl_only,
                )
            finally:
                if pass_zeroed_sends:
                    restore_warnings.extend(_restore_muted_master_sends())
            recorded_path = Path(str(cap.get("path") or dest))
            norm_gain_db: float | None = None
            if normalize_db is not None and normalize_mode == "independent":
                norm_gain_db = _normalize_wav_peak(recorded_path, float(normalize_db))
            elif normalize_db is not None and normalize_mode == "none":
                norm_gain_db = 0.0
            rep = loudness.report(str(recorded_path))
            stems.append({
                "track": tr_idx,
                "name": tr_name,
                "role": "master" if is_master else roles.get(tr_idx),
                "is_master": is_master,
                "filename": recorded_path.name,
                "path": str(recorded_path),
                "sample_rate": rep.get("sample_rate") or cap.get("sample_rate"),
                "channels": rep.get("channels") or cap.get("channels"),
                "seconds": round(float(rep.get("seconds") or cap.get("seconds") or capture_seconds), 3),
                "silent": bool(cap.get("silent_capture") or rep.get("rms_dbfs") is None),
                "normalized_gain_db": norm_gain_db,
                "loudness": rep,
                "capture_provenance": cap.get("capture_provenance"),
            })
    finally:
        if muted_master_sends:
            restore_warnings.extend(_restore_muted_master_sends())
        if mixer_dirty:
            restore_warnings.extend(_restore_mixer_solo_mute(call_bridge, orig_states, solo_ctx["soloed_tracks"]))
        restore_warnings.extend(_restore_transport_and_section(call_bridge, transport_state))

    # Linked normalization: compute ONE shared headroom gain across all non-master stems
    # so summing stems in any DAW preserves exact relative mix balance!
    linked_stem_gain_db: float | None = None
    if normalize_db is not None and normalize_mode == "linked":
        non_master_stems = [s for s in stems if not s["is_master"]]
        peaks_lin = [
            _measure_wav_peak_linear(Path(s["path"])) if not s["silent"] else 0.0
            for s in non_master_stems
        ]
        max_stem_peak = max((p for p in peaks_lin if p > 1e-6), default=0.0)
        if max_stem_peak > 1e-6:
            target_lin = 10.0 ** (float(normalize_db) / 20.0)
            linked_stem_gain_db = round(20.0 * math.log10(target_lin / max_stem_peak), 2)
        else:
            linked_stem_gain_db = 0.0

        for stem_entry in stems:
            wav_p = Path(stem_entry["path"])
            if stem_entry["is_master"]:
                applied = _normalize_wav_peak(wav_p, float(normalize_db)) if not stem_entry["silent"] else 0.0
            elif stem_entry["silent"]:
                applied = 0.0
            else:
                applied = _apply_wav_gain_db(wav_p, linked_stem_gain_db)
            stem_entry["normalized_gain_db"] = applied
            stem_entry["loudness"] = loudness.report(str(wav_p))

    routing_extra: dict[str, Any] = {}
    if routing_topology:
        routing_extra["routing_topology"] = routing_topology
    if routing_warnings:
        routing_extra["routing_warnings"] = routing_warnings
    if group_by_bus:
        routing_extra["bus_groups"] = bus_groups
    if skipped_parallel_returns:
        routing_extra["skipped_parallel_returns"] = skipped_parallel_returns
    if parallel_fx_returns:
        routing_extra["parallel_fx_returns"] = [
            {
                "track": info["track"],
                "name": info["name"],
                "feeders": info["feeders"],
                "printed_with_stems": info["printed_with_stems"],
            }
            for _k, info in sorted(parallel_fx_returns.items())
        ]

    manifest: dict[str, Any] = {
        "schema_version": 1,
        "created_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "output_dir": str(out_dir),
        "seconds": float(seconds),
        "tail_seconds": float(tail_seconds),
        "capture_seconds": capture_seconds,
        "start_bar": norm_start,
        "end_bar": norm_end,
        "strict_fl_only": bool(strict_fl_only),
        "preserve_routing": bool(preserve_routing),
        "group_by_bus": bool(group_by_bus),
        "fx_return_mode": fx_return_mode,
        "normalize_db": float(normalize_db) if normalize_db is not None else None,
        "normalize_mode": normalize_mode,
        "linked_stem_gain_db": linked_stem_gain_db,
        "stem_count": len(stems),
        "stems": stems,
        **routing_extra,
    }
    manifest_path = _atomic_write_json(out_dir / "stems_manifest.json", manifest)

    return {
        "ok": True,
        "output_dir": str(out_dir),
        "manifest_path": str(manifest_path),
        "stem_count": len(stems),
        "stems": stems,
        "strict_fl_only": bool(strict_fl_only),
        "tail_seconds": float(tail_seconds),
        "capture_seconds": capture_seconds,
        "group_by_bus": bool(group_by_bus),
        "fx_return_mode": fx_return_mode,
        "normalize_db": manifest["normalize_db"],
        "normalize_mode": normalize_mode,
        "linked_stem_gain_db": linked_stem_gain_db,
        "restore_warnings": restore_warnings,
        **routing_extra,
    }


__all__ = [
    "CANONICAL_ROLES",
    "FL_FADER_MAX_DB",
    "ROLE_BALANCE_PROFILES",
    "analyze_solo_topology",
    "balance_mix_live",
    "bounce_live_stems",
    "derive_reference_role_levels",
    "infer_mixer_roles",
    "plan_role_balance",
]
