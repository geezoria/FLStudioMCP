"""Universal VST/Synth semantic parameter mapper, sound-design intent engine, and patch morpher.

Classifies any FL Studio stock or 3rd-party synth/FX plugin's exposed parameters
into a canonical 24-control musical ontology (cached locally per plugin), applies
high-level sound-design intents (`plucky_lead`, `warm_pad`, `reese_bass`,
`brighter`, `snappier`, etc.), saves/restores named patch snapshots, generates
locked-group mutations, and morphs smoothly between Patch A and Patch B.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import random
import re
import time
from pathlib import Path
from typing import Any, Literal

from . import path_guard, paths
from .plugin_reads import PluginTarget, inventories, require_normalized, validate_param
from .protocol import CommandNotRun

# ---------------------------------------------------------------------------
# Canonical 24-control synth/FX ontology + prioritized matching rules
# ---------------------------------------------------------------------------
# Each entry: (canonical_key, group, include_patterns_with_weight, exclude_patterns)

CONTROL_SPECS: tuple[tuple[str, str, tuple[tuple[str, int], ...], tuple[str, ...]], ...] = (
    ("filter_cutoff", "filter", (
        (r"\b(?:filter\s*1?|flt\s*1?|vcf|lp)\s*(?:cutoff|freq(?:uency)?)\b", 12),
        (r"\bcutoff\b", 9),
        (r"\bfilter\s*freq\b", 8),
        (r"\blpf?\s*freq\b", 7),
    ), (r"\blfo\b", r"\bmod\b", r"\benv\b", r"\bkey\b", r"\bvel\b", r"\b2\b", r"\b3\b", r"\bhigh\b", r"\bdelay\b", r"\breverb\b")),
    ("filter_resonance", "filter", (
        (r"\b(?:filter\s*1?|flt\s*1?|vcf)\s*(?:res(?:onance)?|q)\b", 12),
        (r"\bresonance\b", 9),
        (r"\breso\b", 8),
        (r"\bfilter\s*q\b", 7),
    ), (r"\blfo\b", r"\bmod\b", r"\b2\b", r"\b3\b")),
    ("filter_drive", "filter", (
        (r"\b(?:filter\s*1?|flt\s*1?)\s*(?:drive|sat|fat)\b", 12),
        (r"\bfilter\s*gain\b", 7),
    ), (r"\b2\b", r"\b3\b")),
    ("filter_env_amt", "filter", (
        (r"\b(?:filter|flt|cutoff)\s*(?:env(?:elope)?|mod)\s*(?:amt|amount|depth)?\b", 12),
        (r"\benv\s*(?:2|to\s*cutoff|amt|amount|depth)\b", 8),
    ), (r"\battack\b", r"\bdecay\b", r"\bsustain\b", r"\brelease\b")),
    ("amp_attack", "amp_env", (
        (r"\b(?:amp|vol(?:ume)?|env\s*1|main)\s*attack\b", 12),
        (r"\battack(?:\s*time)?\b", 7),
    ), (r"\bfilter\b", r"\bflt\b", r"\benv\s*[234]\b", r"\blfo\b", r"\bmod\b", r"\bcomp\b")),
    ("amp_decay", "amp_env", (
        (r"\b(?:amp|vol(?:ume)?|env\s*1|main)\s*decay\b", 12),
        (r"\bdecay(?:\s*time)?\b", 7),
    ), (r"\bfilter\b", r"\bflt\b", r"\benv\s*[234]\b", r"\breverb\b", r"\brev\b")),
    ("amp_sustain", "amp_env", (
        (r"\b(?:amp|vol(?:ume)?|env\s*1|main)\s*sustain\b", 12),
        (r"\bsustain(?:\s*level)?\b", 7),
    ), (r"\bfilter\b", r"\bflt\b", r"\benv\s*[234]\b")),
    ("amp_release", "amp_env", (
        (r"\b(?:amp|vol(?:ume)?|env\s*1|main)\s*release\b", 12),
        (r"\brelease(?:\s*time)?\b", 7),
    ), (r"\bfilter\b", r"\bflt\b", r"\benv\s*[234]\b", r"\bcomp\b")),
    ("osc_detune", "osc", (
        (r"\b(?:osc\s*[a1]?|unison)\s*detune\b", 12),
        (r"\bdetune\b", 9),
        (r"\bspread\b", 5),
    ), (r"\bfine\b", r"\blfo\b", r"\bstereo\b")),
    ("osc_level", "osc", (
        (r"\bosc\s*[a1]\s*(?:level|vol(?:ume)?|gain)\b", 12),
        (r"\boscillator\s*1\s*(?:level|vol)\b", 11),
    ), ()),
    ("osc_pitch", "pitch", (
        (r"\b(?:osc\s*[a1]?|master|main)\s*(?:coarse|semi(?:tone)?|octave|pitch|tune)\b", 11),
        (r"\bcoarse\s*pitch\b", 9),
        (r"\btranspose\b", 8),
    ), (r"\benv\b", r"\blfo\b", r"\bglide\b", r"\bbend\b")),
    ("osc_wavetable", "osc", (
        (r"\b(?:wt|wavetable|wave)\s*(?:pos(?:ition)?|index|shape|morph)\b", 12),
        (r"\b(?:osc\s*[a1]?\s*)?(?:shape|pwm|pulse\s*width|morph|timbre)\b", 7),
    ), (r"\blfo\b", r"\bfilter\b")),
    ("sub_level", "osc", (
        (r"\bsub\s*(?:osc)?\s*(?:level|vol(?:ume)?|gain|mix)\b", 12),
        (r"\bsub\s*osc\b", 7),
    ), (r"\bpan\b", r"\boct\b")),
    ("noise_level", "osc", (
        (r"\bnoise\s*(?:level|vol(?:ume)?|gain|mix)\b", 12),
        (r"\bnoise\b", 5),
    ), (r"\bcolor\b", r"\bpitch\b", r"\bpan\b")),
    ("unison_voices", "osc", (
        (r"\b(?:osc\s*[a1]?\s*)?unison(?:\s*(?:voices|order|count))?\b", 11),
    ), (r"\bdetune\b", r"\bblend\b", r"\bpan\b", r"\bphase\b")),
    ("lfo_rate", "mod", (
        (r"\blfo\s*1?\s*(?:rate|freq(?:uency)?|speed)\b", 12),
        (r"\blfo\s*rate\b", 10),
    ), (r"\b2\b", r"\b3\b", r"\b4\b")),
    ("lfo_amount", "mod", (
        (r"\blfo\s*1?\s*(?:amt|amount|depth|level)\b", 12),
    ), (r"\b2\b", r"\b3\b", r"\b4\b")),
    ("glide_time", "pitch", (
        (r"\b(?:porta(?:mento)?|glide)\s*(?:time|speed|rate)?\b", 12),
        (r"\bslide\s*time\b", 8),
    ), (r"\bmode\b", r"\bon\b", r"\bmono\b")),
    ("drive", "fx", (
        (r"\b(?:dist(?:ortion)?|sat(?:uration)?|overdrive|drive|grit|crunch)\s*(?:drive|amt|amount|mix|level)?\b", 10),
    ), (r"\bfilter\b", r"\bflt\b", r"\btype\b", r"\bmode\b")),
    ("chorus_mix", "fx", (
        (r"\b(?:chorus|ensemble|flanger|phaser)\s*(?:mix|wet|level|depth|amt)\b", 12),
        (r"\bchorus\b", 6),
    ), (r"\brate\b", r"\bdelay\b", r"\bfeedback\b")),
    ("delay_mix", "fx", (
        (r"\bdelay\s*(?:mix|wet|level|amt)\b", 12),
        (r"\becho\s*(?:mix|wet|level)\b", 10),
    ), (r"\btime\b", r"\bfeedback\b", r"\bpan\b")),
    ("reverb_mix", "fx", (
        (r"\b(?:reverb|rev)\s*(?:mix|wet|level|amt)\b", 12),
        (r"\bwet\s*level\b", 8),
    ), (r"\bdecay\b", r"\bsize\b", r"\bpre\b", r"\bpredelay\b", r"\bdelay\b")),
    ("stereo_width", "fx", (
        (r"\b(?:stereo\s*)?(?:width|separation|spread|dimension)\b", 11),
    ), (r"\bdetune\b",)),
    ("master_volume", "level", (
        (r"\b(?:master|main|output|out)\s*(?:vol(?:ume)?|gain|level)\b", 12),
        (r"\bvolume\b", 5),
    ), (r"\bosc\b", r"\bsub\b", r"\bnoise\b", r"\breverb\b", r"\bdelay\b", r"\bfx\b")),
)

CONTROL_GROUPS: dict[str, str] = {spec[0]: spec[1] for spec in CONTROL_SPECS}

# ---------------------------------------------------------------------------
# 12 Musical sound-design intents
# ---------------------------------------------------------------------------
# mode="absolute": blend current -> target by clamp(amount * 0.75, 0.2, 1.0)
# mode="relative": current + delta * amount (clamped 0..1)

SOUND_INTENTS: dict[str, dict[str, Any]] = {
    "plucky_lead": {
        "mode": "absolute",
        "description": "Fast attack, short punchy decay, low sustain, snappy filter pluck.",
        "targets": {
            "amp_attack": 0.02,
            "amp_decay": 0.28,
            "amp_sustain": 0.15,
            "amp_release": 0.18,
            "filter_cutoff": 0.52,
            "filter_resonance": 0.28,
            "filter_env_amt": 0.72,
            "reverb_mix": 0.22,
            "delay_mix": 0.18,
        },
    },
    "warm_pad": {
        "mode": "absolute",
        "description": "Slow swell attack, long lush tail, warm filter, wide detuned chorus/reverb.",
        "targets": {
            "amp_attack": 0.58,
            "amp_decay": 0.65,
            "amp_sustain": 0.85,
            "amp_release": 0.72,
            "filter_cutoff": 0.38,
            "filter_resonance": 0.18,
            "osc_detune": 0.52,
            "chorus_mix": 0.45,
            "reverb_mix": 0.52,
            "stereo_width": 0.78,
        },
    },
    "reese_bass": {
        "mode": "absolute",
        "description": "Detuned dark low-mid moving bass with drive, sub weight, and smooth glide.",
        "targets": {
            "amp_attack": 0.05,
            "amp_sustain": 0.90,
            "amp_release": 0.22,
            "filter_cutoff": 0.30,
            "filter_resonance": 0.22,
            "osc_detune": 0.62,
            "sub_level": 0.75,
            "drive": 0.42,
            "glide_time": 0.32,
            "reverb_mix": 0.0,
        },
    },
    "tight_808": {
        "mode": "absolute",
        "description": "Clean punchy mono sub-bass with instant attack, controlled decay, and subtle saturation.",
        "targets": {
            "amp_attack": 0.01,
            "amp_decay": 0.55,
            "amp_sustain": 0.0,
            "amp_release": 0.16,
            "filter_cutoff": 0.22,
            "filter_resonance": 0.08,
            "osc_detune": 0.0,
            "drive": 0.28,
            "stereo_width": 0.0,
            "reverb_mix": 0.0,
            "delay_mix": 0.0,
        },
    },
    "acid_303": {
        "mode": "absolute",
        "description": "Squelchy high-resonance filter envelope lead/bass with drive and snappy decay.",
        "targets": {
            "amp_attack": 0.01,
            "amp_decay": 0.32,
            "amp_sustain": 0.10,
            "amp_release": 0.10,
            "filter_cutoff": 0.36,
            "filter_resonance": 0.78,
            "filter_env_amt": 0.85,
            "drive": 0.55,
            "glide_time": 0.25,
        },
    },
    "brighter": {
        "mode": "relative",
        "description": "Open up filter cutoff and upper harmonics for more sparkle and cut.",
        "deltas": {"filter_cutoff": +0.18, "osc_wavetable": +0.12, "filter_resonance": +0.05, "drive": +0.06},
    },
    "darker": {
        "mode": "relative",
        "description": "Roll back filter cutoff and harsh resonance for a warmer, moodier tone.",
        "deltas": {"filter_cutoff": -0.20, "filter_resonance": -0.08, "noise_level": -0.15, "drive": -0.06},
    },
    "snappier": {
        "mode": "relative",
        "description": "Tighten envelope attack/decay/release and boost filter transient snap.",
        "deltas": {"amp_attack": -0.18, "amp_decay": -0.14, "amp_release": -0.15, "filter_env_amt": +0.18, "reverb_mix": -0.10},
    },
    "lush": {
        "mode": "relative",
        "description": "Add detune, chorus, stereo width, longer release, and spacious reverb.",
        "deltas": {"reverb_mix": +0.18, "chorus_mix": +0.16, "osc_detune": +0.12, "amp_release": +0.18, "stereo_width": +0.15},
    },
    "wider": {
        "mode": "relative",
        "description": "Expand stereo field with wider stereo spread, subtle detune, and chorus.",
        "deltas": {"stereo_width": +0.22, "osc_detune": +0.10, "chorus_mix": +0.12},
    },
    "tighter": {
        "mode": "relative",
        "description": "Shorten tails, pull back space FX, and focus stereo width toward center.",
        "deltas": {"amp_release": -0.20, "reverb_mix": -0.18, "delay_mix": -0.15, "stereo_width": -0.15},
    },
    "gritty": {
        "mode": "relative",
        "description": "Push saturation, filter drive, and subtle noise texture for aggressive edge.",
        "deltas": {"drive": +0.22, "filter_drive": +0.22, "noise_level": +0.10, "filter_resonance": +0.08},
    },
}


def _cache_path() -> Path:
    override = os.environ.get("FLMCP_PLUGIN_MAP_CACHE")
    if override:
        return Path(os.path.expandvars(override)).expanduser()
    return paths.user_data_dir() / "fLMCP" / "plugin_control_maps.json"


def _patch_store_dir() -> Path:
    override = os.environ.get("FLMCP_PATCH_STORE_DIR")
    if override:
        return Path(os.path.expandvars(override)).expanduser()
    return paths.user_data_dir() / "fLMCP" / "patches"


_WIN_RESERVED_PATCH_STEMS: frozenset[str] = frozenset({
    "con", "prn", "aux", "nul",
    *(f"com{i}" for i in range(1, 10)),
    *(f"lpt{i}" for i in range(1, 10)),
})


def _sanitize_patch_name(name: str) -> str:
    if not isinstance(name, str):
        raise ValueError("Patch snapshot name must be a string")
    raw = name.strip()
    if not raw:
        raise ValueError("Patch snapshot name must contain at least one letter or digit")
    if "/" in raw or "\\" in raw or ".." in raw or "\x00" in raw:
        raise ValueError(
            f"Patch snapshot name must not contain path separators or traversal sequences: {name!r}"
        )
    if any(ord(ch) < 0x20 for ch in raw):
        raise ValueError(f"Patch snapshot name contains invalid control characters: {name!r}")
    clean = re.sub(r"[^a-zA-Z0-9._-]+", "_", raw).strip("._-")
    if not clean or ".." in clean:
        raise ValueError("Patch snapshot name must contain at least one letter or digit")
    if clean.split(".", 1)[0].casefold() in _WIN_RESERVED_PATCH_STEMS:
        raise ValueError(f"Patch snapshot name {name!r} conflicts with a reserved OS device name")
    return clean[:80]


def _resolve_confined_patch_path(
    name: str,
    *,
    mode: Literal["read", "write"],
) -> tuple[str, Path]:
    """Sanitize snapshot `name` and confine `<safe>.json` strictly inside `_patch_store_dir()`."""
    safe = _sanitize_patch_name(name)
    store_raw = _patch_store_dir()
    guarded_store = path_guard.guard_path(
        store_raw,
        mode=mode,
        purpose="patch snapshot directory",
        allow_missing=True,
    )
    base_norm = os.path.normpath(str(guarded_store))
    prefix = base_norm if base_norm.endswith(os.sep) else base_norm + os.sep
    candidate = os.path.normpath(os.path.join(base_norm, f"{safe}.json"))
    if not candidate.startswith(prefix):
        raise ValueError(f"Patch snapshot path escapes store directory {base_norm!r}")
    guarded = path_guard.guard_path(
        candidate,
        mode=mode,
        purpose="patch snapshot",
        allow_missing=True,
    )
    resolved_norm = os.path.normpath(str(guarded))
    if not resolved_norm.startswith(prefix):
        raise ValueError(f"Resolved patch snapshot path escapes store directory {base_norm!r}")
    return safe, Path(resolved_norm)


def classify_parameters(params: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    """Classify a plugin's raw parameter inventory into canonical semantic controls."""
    assigned_indices: set[int] = set()
    mapping: dict[str, dict[str, Any]] = {}

    for canonical, group, inc_rules, exc_rules in CONTROL_SPECS:
        best_score = 0
        best_param: dict[str, Any] | None = None
        for p in params:
            idx = int(p["idx"])
            if idx in assigned_indices:
                continue
            pname = str(p.get("name") or "").strip()
            if not pname:
                continue
            low = pname.lower()
            if any(re.search(pat, low) for pat in exc_rules):
                continue
            score = 0
            for pat, weight in inc_rules:
                if re.search(pat, low):
                    score = max(score, weight)
            if score > best_score:
                # Slight tie-break preference for shorter, cleaner parameter labels & lower indices.
                best_score = score
                best_param = p
            elif score > 0 and score == best_score and best_param is not None:
                if len(pname) < len(str(best_param.get("name") or "")):
                    best_param = p
        if best_param is not None and best_score > 0:
            assigned_indices.add(int(best_param["idx"]))
            mapping[canonical] = {
                "idx": int(best_param["idx"]),
                "name": str(best_param["name"]),
                "group": group,
                "score": best_score,
            }
    return mapping


def _load_cache() -> dict[str, Any]:
    p = _cache_path()
    if not p.is_file():
        return {}
    try:
        data = json.loads(p.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else {}
    except (OSError, ValueError):
        return {}


_ONTOLOGY_VERSION = "v3"


def _atomic_write_json(path: Path, payload: dict[str, Any]) -> None:
    import os
    import tempfile

    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=".flmcp-sd-", suffix=".json", dir=str(path.parent))
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            json.dump(payload, fh, indent=2)
        os.replace(tmp_name, path)
    except Exception:
        try:
            os.unlink(tmp_name)
        except OSError:
            pass
        raise


def _save_cache(data: dict[str, Any]) -> None:
    _atomic_write_json(_cache_path(), data)


def _inventory(client, loc, limit=None):
    # Full snapshots must include unnamed controls and the last page. Refuse
    # unreasonable counts instead of publishing a prefix as a complete patch.
    name, total, rows = next(inventories(client, [loc], limit=limit, max_total=16384 if limit is None else None))
    return name.strip(), total, [
        {"idx": p["idx"], "name": p["name"].strip(), "value": float(p["value"]),
         "value_string": str(p.get("value_string") or ""),
         **({"warning": p["warning"]} if p.get("warning") else {})}
        for p in rows
    ]


def fetch_all_params(client: Any, *, index: int, slot: int, location: str, max_params: int = 1024) -> tuple[str, list[dict[str, Any]]]:
    """Read plugin name and paginate up to `max_params` automatable parameters from FL Studio."""
    name, _, rows = _inventory(client, dict(index=index, slot=slot, location=location), max_params)
    return name, rows


def _layout(rows):
    labels = [p["name"].strip() for p in rows]
    return hashlib.sha256(json.dumps(labels, ensure_ascii=True).encode()).hexdigest()


def design_layout(rows):
    """Include every address, even on adapters with sparse semantic IDs."""
    labels = [(p.get("idx", p.get("index")), p["name"].strip()) for p in rows]
    if len({idx for idx, _ in labels}) != len(rows):
        raise ValueError("Duplicate parameter in plugin layout. Preview again.")
    return {"count": len(labels), "digest": hashlib.sha256(json.dumps(labels).encode()).hexdigest()}


def _control_map(loc, name, total, rows, cached=None, *, for_edit=False):
    mapped = cached if cached is not None else classify_parameters(rows)
    if cached is None and rows:
        key = f"{_ONTOLOGY_VERSION}::{name}::{total}"
        cache = _load_cache()
        entry = {"plugin": name, "param_count": total, "controls": mapped, "layout": _layout(rows)}
        if cache.get(key) != entry:
            cache.pop(key, None)
            cache[key] = entry
            _save_cache(dict(list(cache.items())[-128:]))
    values = {row["idx"]: row for row in rows}
    enriched = {}
    for canonical, info in mapped.items():
        live = values[info["idx"]]
        enriched[canonical] = {
            **info,
            "value": round(float(live["value"]), 4),
            "value_string": str(live.get("value_string") or ""),
        }
    warnings = [row["warning"] for row in rows if row.get("warning")]
    result = {
        "ok": True, "plugin": name, **loc, "param_count": total,
        **({"warnings": warnings} if warnings else {}),
        "from_cache": cached is not None, "mapped_count": len(enriched),
        "controls": enriched, "available_intents": sorted(SOUND_INTENTS),
    }
    if for_edit:
        # A control's display can change format or fail independently. Keep
        # full precision until backup, outside the public map and disk cache.
        result["_values"] = {p["idx"]: values[p["idx"]]["value"] for p in enriched.values()}
        result["_layout"] = _layout(rows)
    return result


def map_plugin_controls(
    client: Any,
    *,
    index: int,
    slot: int = -1,
    location: str = "channel",
    refresh: bool = False,
    for_edit: bool = False,
    design_rows: list | None = None,
) -> dict[str, Any]:
    """Reuse classification only if all labels, including previously unmapped ones, still match."""
    loc = dict(index=index, slot=slot, location=location)
    # A previous count cannot bound another callback. Read labels and live
    # values together in 128-row pages, including on classification hits.
    name, total, rows = _inventory(client, loc)
    if design_rows is not None:
        # Both sound-design matchers must see the same live inventory.
        design_rows.extend(rows)
    if not refresh and rows:
        entry = _load_cache().get(f"{_ONTOLOGY_VERSION}::{name}::{total}")
        if isinstance(entry, dict) and entry.get("layout") == _layout(rows):
            mapped = entry.get("controls")
            if isinstance(mapped, dict) and all(
                isinstance(info, dict) and type(i := info.get("idx")) is int
                and 0 <= i < total and rows[i]["name"] == info.get("name")
                for info in mapped.values()
            ):
                return _control_map(loc, name, total, rows, mapped, for_edit=for_edit)
    return _control_map(loc, name, total, rows, for_edit=for_edit)


def plan_shape_sound(
    mapped: dict[str, Any],
    *,
    intent: str,
    amount: float = 1.0,
    lock_groups: list[str] | None = None,
) -> dict[str, Any]:
    """Compute exact normalized parameter edits for a sound-design `intent` on a mapped plugin."""
    key = intent.strip().lower()
    if key not in SOUND_INTENTS:
        raise ValueError(f"Unknown sound intent {intent!r}. Choose from {', '.join(sorted(SOUND_INTENTS))}")
    if not math.isfinite(amount) or not 0.1 <= amount <= 2.0:
        raise ValueError("amount must be finite and between 0.1 and 2.0")

    recipe = SOUND_INTENTS[key]
    locked = {g.strip().lower() for g in (lock_groups or [])}
    controls: dict[str, dict[str, Any]] = mapped.get("controls") or {}
    changes: list[dict[str, Any]] = []
    unmapped: list[str] = []

    if recipe["mode"] == "absolute":
        blend = max(0.2, min(1.0, amount * 0.75))
        for ctrl_name, target_val in recipe["targets"].items():
            if ctrl_name not in controls:
                unmapped.append(ctrl_name)
                continue
            info = controls[ctrl_name]
            if info["group"] in locked or ctrl_name in locked:
                continue
            cur = float(info["value"])
            new_val = round(max(0.0, min(1.0, cur + (float(target_val) - cur) * blend)), 4)
            if abs(new_val - cur) < 0.005:
                continue
            changes.append({
                "control": ctrl_name,
                "group": info["group"],
                "param": info["idx"],
                "name": info["name"],
                "before": round(cur, 4),
                "after": new_val,
                "delta": round(new_val - cur, 4),
            })
    else:
        for ctrl_name, delta_val in recipe["deltas"].items():
            if ctrl_name not in controls:
                unmapped.append(ctrl_name)
                continue
            info = controls[ctrl_name]
            if info["group"] in locked or ctrl_name in locked:
                continue
            cur = float(info["value"])
            new_val = round(max(0.0, min(1.0, cur + float(delta_val) * amount)), 4)
            if abs(new_val - cur) < 0.005:
                continue
            changes.append({
                "control": ctrl_name,
                "group": info["group"],
                "param": info["idx"],
                "name": info["name"],
                "before": round(cur, 4),
                "after": new_val,
                "delta": round(new_val - cur, 4),
            })

    return {
        "ok": True,
        "plugin": mapped["plugin"],
        "intent": key,
        "description": recipe["description"],
        "mode": recipe["mode"],
        "amount": amount,
        "changes": changes,
        "unmapped_controls": unmapped,
    }


def write_receipt(rows: list[dict[str, Any]], planned: int) -> dict[str, Any]:
    """Count acknowledged setters separately from rejected or undispatched work."""
    applied = sum(1 for row in rows if row["ok"])
    receipt = {"ok": applied == planned, "applied_count": applied}
    warnings = [row["warning"] for row in rows if row.get("warning")]
    if warnings:
        receipt["warnings"] = warnings
    if applied == planned:
        return receipt
    unknown = sum(1 for row in rows if row.get("unconfirmed"))
    failed = len(rows) - applied - unknown
    skipped = planned - len(rows)
    detail = next((r["error"] for r in rows if r.get("error")), "No setter confirmation")
    return {
        **receipt, "failed_count": failed,
        "unattempted_count": skipped, "unconfirmed_count": unknown,
        "error": (f"{applied} applied, {failed} failed, {unknown} unconfirmed, {skipped} not attempted. "
                  f"{detail}. Inspect the original plugin and undo history before retrying."),
    }


def patch_progress(backup: str, acknowledged: int) -> str:
    """Report completed writes without inferring the current state from a failed read."""
    count = f"{acknowledged} acknowledged parameter writes. " if acknowledged else ""
    return f"{count}Recovery snapshot {backup!r}. Check the original plugin and undo history before retrying."


def _setter_not_run(row: Any) -> bool:
    """Only trust explicit non-execution from the transport or the FL preflight."""
    if not isinstance(row, dict):
        return False
    if row.get("ok") is False:
        return row.get("not_run") is True
    result = row.get("result")
    return (row.get("ok") is True and isinstance(result, dict)
            and result.get("ok") is False and result.get("not_run") is True)


def apply_param_changes(
    client: Any,
    *,
    index: int,
    slot: int,
    location: str,
    changes: list[dict[str, Any]],
    target: PluginTarget | None = None,
    dispatched: set[int] | None = None,
) -> list[dict[str, Any]]:
    """Apply normalized plugin parameter edits in chunks of 32 via `call_batch`."""
    results: list[dict[str, Any]] = []
    loc = dict(index=index, slot=slot, location=location)
    # Validate the whole plan before dispatch, including later batches.
    for change in changes:
        require_normalized(change["after"], change["param"])
        if target:
            target.guard(int(change["param"]))
    for offset in range(0, len(changes), 32):
        chunk = changes[offset : offset + 32]
        if offset and target:
            try:
                target.recheck_chunk(client, loc, chunk)
            except Exception as exc:
                raise ValueError(f"Stopped after {offset} of {len(changes)} parameter writes. "
                                 f"{len(changes) - offset} not attempted. "
                                 f"Check the original plugin and undo before retrying. {exc}") from exc
        batch = [
            ("plugins.setParam", {
                "index": index,
                "param": int(c["param"]),
                "value": float(c["after"]),
                "slot": slot,
                "location": location,
                **(target.guard(int(c["param"])) if target else {}),
                **({"report_rejection": True} if dispatched is not None else {}),
            })
            for c in chunk
        ]
        try:
            rows = client.call_batch(batch)
        except Exception as exc:
            # Only the transport knows if a failed batch never reached FL.
            # An ambiguous failure can hide writes to the whole batch.
            unknown = 0 if isinstance(exc, CommandNotRun) else len(chunk)
            if dispatched is not None and unknown:
                dispatched.update(p["param"] for _, p in batch)
            raise RuntimeError(f"{offset} applied, {unknown} unconfirmed, "
                               f"{len(changes) - offset - unknown} not attempted. "
                               f"Inspect the original plugin before retrying. {exc}") from exc
        if dispatched is not None:
            # A refusal does not erase an earlier edit to the same knob.
            for i, (_, params) in enumerate(batch):
                row = rows[i] if isinstance(rows, (list, tuple)) and i < len(rows) else None
                if not _setter_not_run(row):
                    dispatched.add(params["param"])
        for idx_c, c in enumerate(chunk):
            res = rows[idx_c] if idx_c < len(rows) else None
            if not isinstance(res, dict) or type(res.get("ok")) is not bool:
                results.append({**c, "ok": False, "error": "missing or invalid batch response", "unconfirmed": True})
                continue
            inner = res.get("result")
            inner_ok = not (isinstance(inner, dict) and inner.get("ok") is False)
            inner_err = inner.get("error") if isinstance(inner, dict) and inner.get("ok") is False else None
            results.append({
                **c,
                "ok": bool(res.get("ok")) and inner_ok,
                "error": res.get("error") or inner_err,
            })
            if isinstance(inner, dict) and inner.get("warning"):
                results[-1]["warning"] = inner["warning"]
        if any(not r["ok"] for r in results[offset:]):
            break
    return results


# ---------------------------------------------------------------------------
# Patch snapshots, seeded mutations, and smooth A/B morphing
# ---------------------------------------------------------------------------

def _supplemental_targets(client, loc, indices, layout=None, *, resetting=None):
    """Some adapters expose sparse semantic IDs only on a direct parameter scan."""
    found = {}
    rows = []
    offset = 0
    while (layout or indices - found.keys()) and offset < 16384:
        page = client.call("plugins.params", **loc, offset=offset, limit=128)
        if page.get("ok") is False:
            raise ValueError(f"Cannot confirm plugin layout: {page.get('error')}")
        items = page.get("params") or []
        if layout:
            if page.get("total", layout["count"]) != layout["count"]:
                raise ValueError("Supplemental plugin layout changed. Preview again.")
            rows.extend(items)
        for item in items:
            i = item.get("idx")
            if i in indices:
                validate_param(item, i, need_value=resetting is None or i in resetting)
                found[i] = item
        offset += len(items)
        if len(items) < 128 or offset >= page.get("total", 16384):
            break
    if layout and design_layout(rows) != layout:
        raise ValueError("Supplemental plugin layout changed. Preview again.")
    if indices != found.keys():
        raise ValueError("Plugin layout changed. Some controls are no longer available.")
    return found


def _plan_state(mapped):
    controls = {
        key: (p["idx"], p["name"], p["group"], p["value"])
        for key, p in mapped["controls"].items()
    }
    return mapped["plugin"], mapped["param_count"], controls, mapped.get("_values"), mapped.get("_layout")


def save_patch_snapshot(
    client: Any,
    name: str,
    *,
    index: int,
    slot: int = -1,
    location: str = "channel",
    mapped_only: bool = False,
    extra_params: dict[int | str, float] | None = None,
    expected_map: dict[str, Any] | None = None,
    expected_patch: dict[str, Any] | None = None,
    expected_targets: tuple[str, dict[str, Any], dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Save a plugin's current parameter vector to a named JSON patch snapshot."""
    safe, path = _resolve_confined_patch_path(name, mode="write")
    loc = dict(index=index, slot=slot, location=location)
    plugin_name, total, inventory = _inventory(client, loc)
    if expected_patch is not None and (
        plugin_name != expected_patch["plugin"] or _layout(inventory) != expected_patch["layout_sha256"]
    ):
        raise ValueError("The plugin layout changed while applying the variation. Check the baseline snapshot.")
    mapped = _control_map(loc, plugin_name, total, inventory,
                          for_edit=expected_map is not None and "_values" in expected_map)
    if expected_map is not None and _plan_state(mapped) != _plan_state(expected_map):
        raise ValueError("Plugin controls changed after planning. No edits applied. Preview the sound again.")
    supplemental = {}
    if expected_targets is not None:
        expected_name, targets, layout = expected_targets
        if expected_name != plugin_name:
            raise ValueError("Plugin changed during audition. Preview again.")
        by_id = {int(spec["idx"]): spec for spec in targets.values()}
        missing = {i for i in by_id if not 0 <= i < total}
        if layout["batch_count"] is not None and layout["batch_count"] != total:
            raise ValueError("Plugin layout changed during audition. Preview again.")
        if not total and missing:
            supplemental = _supplemental_targets(client, loc, missing, layout["parameters"])
        elif missing or layout["parameters"] != design_layout(inventory):
            raise ValueError("Plugin layout changed during audition. Preview again.")
        # Design retains the raw live value for both mapping sources until
        # this check. Rounding here could erase a small manual adjustment.
        for i, spec in by_id.items():
            row = supplemental[i] if i in missing else inventory[i]
            if row["name"].strip() != spec["name"].strip() or spec["value"] != row["value"]:
                raise ValueError("Plugin layout or control values changed during audition. Preview again.")
    # Keep one authoritative vector for restore, rollback and morph. The
    # display map rounds values, which can move a stepped plugin by one tick.
    rows = (inventory[c["idx"]] for c in mapped["controls"].values()) if mapped_only else inventory
    params = {str(p["idx"]): float(p["value"]) for p in rows}

    if extra_params:
        for raw_k, raw_v in extra_params.items():
            if isinstance(raw_k, bool):
                continue
            try:
                key_str = str(int(raw_k))
            except (TypeError, ValueError):
                continue
            if key_str not in params:
                require_normalized(raw_v, key_str)
                params[key_str] = float(raw_v)

    if supplemental:
        params.update({str(i): float(row["value"]) for i, row in supplemental.items()})
    payload = {
        "name": safe,
        "plugin": plugin_name,
        "layout_sha256": _layout(inventory),
        "saved_at": time.time(),
        "location": location,
        "index": index,
        "slot": slot,
        "param_count": len(params),
        "controls": mapped["controls"],
        "params": params,
    }
    if supplemental:
        payload["extra_labels"] = {str(i): row["name"] for i, row in supplemental.items()}
        payload["extra_layout"] = layout["parameters"]
    _atomic_write_json(path, payload)
    return {
        "ok": True,
        "name": safe,
        "plugin": plugin_name,
        "param_count": len(params),
        "mapped_controls": len(mapped["controls"]),
        **({"warnings": mapped["warnings"]} if mapped.get("warnings") else {}),
        "path": str(path),
    }


def load_patch_snapshot(name: str) -> dict[str, Any]:
    safe, path = _resolve_confined_patch_path(name, mode="read")
    if not path.is_file():
        raise ValueError(f"Patch snapshot {safe!r} not found")
    return json.loads(path.read_text(encoding="utf-8"))


def check_patch_target(client, *snapshots, index: int, slot: int, location: str,
                       readback: dict[int, float] | None = None,
                       resetting: set[int] | None = None) -> PluginTarget:
    """Check the target and optionally retain values from this same validated inventory."""
    loc = dict(index=index, slot=slot, location=location)
    expected = [s["layout_sha256"] for s in snapshots if "layout_sha256" in s]
    if readback is not None:
        resetting = None  # Verification must never read a partial inventory.
    rows = []
    if expected and hasattr(client, "call_batch"):
        # During automatic recovery an unrelated knob may only become
        # readable again after the reset. Require its address and label,
        # never consume its value. Full verification still reads everything.
        live_name, _, rows = next(inventories(
            client, [loc], max_total=16384, value_indices=resetting,
        ))
        live_name = live_name.strip()
        layout = _layout(rows)
    else:
        # Older patch files carry only the plugin name. Keep the specific
        # empty-slot diagnostic for clients with only a single-call adapter.
        live = client.call("plugins.name", **loc)
        live_name = str(live.get("name") or "").strip() if isinstance(live, dict) else ""
        if not live_name or live.get("ok") is False:
            error = live.get("error") if isinstance(live, dict) else None
            raise ValueError(error or f"No plugin loaded at {location} index={index} slot={slot}")
        layout = None
    for snap in snapshots:
        # A previous capture may contain a sentinel even if the live
        # plugin is now readable. Check both endpoints before a morph.
        for param, value in snap["params"].items():
            require_normalized(value, param)
        saved = snap.get("plugin")
        if not isinstance(saved, str) or not saved.strip():
            raise ValueError("Missing plugin name in patch. Capture a named plugin before applying it.")
        if live_name.casefold() != saved.strip().casefold():
            raise ValueError(
                f"Target plugin mismatch: snapshot {snap.get('name')!r} is for {snap['plugin']!r}, "
                f"but {location} index={index} slot={slot} hosts {live_name!r}."
            )
    if expected and (not layout or any(value != layout for value in expected)):
        raise ValueError("Plugin parameter layout differs from the saved patch. Check the original plugin layout.")
    labels = {p["idx"]: p["name"].strip() for p in rows} if expected else {}
    total = len(rows) if expected else None
    supplemental = {}
    for snap in snapshots:
        if extra := snap.get("extra_labels"):
            extra_layout = snap.get("extra_layout")
            live = _supplemental_targets(client, loc, {int(i) for i in extra}, extra_layout, resetting=resetting)
            if extra_layout:
                total = extra_layout["count"]
            if any(live[int(i)]["name"] != label for i, label in extra.items()):
                raise ValueError("Supplemental plugin control layout changed. Check the original plugin layout.")
            labels.update({int(i): label.strip() for i, label in extra.items()})
            supplemental.update(live)
    if readback is not None:
        readback.update((p["idx"], p["value"]) for p in rows)
        readback.update((i, p["value"]) for i, p in supplemental.items())
    return PluginTarget(live_name, total, labels, None if resetting is None else frozenset(resetting))


def list_patch_snapshots(plugin: str | None = None) -> dict[str, Any]:
    store_raw = _patch_store_dir()
    guarded_store = path_guard.guard_path(
        store_raw,
        mode="read",
        purpose="patch snapshot directory",
        allow_missing=True,
    )
    if not guarded_store.is_dir():
        return {"ok": True, "count": 0, "snapshots": []}
    base_norm = os.path.normpath(str(guarded_store))
    prefix = base_norm if base_norm.endswith(os.sep) else base_norm + os.sep
    needle = (plugin or "").strip().casefold()
    rows: list[dict[str, Any]] = []
    for p in sorted(guarded_store.glob("*.json")):
        try:
            resolved_norm = os.path.normpath(str(p.resolve(strict=False)))
            if not resolved_norm.startswith(prefix):
                continue
            d = json.loads(Path(resolved_norm).read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        pname = str(d.get("plugin") or "")
        if needle and needle not in pname.casefold():
            continue
        rows.append({
            "name": d.get("name", p.stem),
            "plugin": pname,
            "param_count": d.get("param_count", len(d.get("params") or {})),
            "saved_at": d.get("saved_at"),
        })
    return {"ok": True, "count": len(rows), "snapshots": rows}


def plan_mutate_patch(
    mapped: dict[str, Any],
    *,
    amount: float = 0.15,
    seed: int = 42,
    lock_groups: list[str] | None = None,
) -> dict[str, Any]:
    """Generate a controlled musical patch variation across unlocked semantic controls."""
    if not math.isfinite(amount) or not 0.01 <= amount <= 0.6:
        raise ValueError("amount must be finite and between 0.01 and 0.6")
    locked = {g.strip().lower() for g in (lock_groups if lock_groups is not None else ["pitch", "level"])}
    rng = random.Random(seed)
    changes: list[dict[str, Any]] = []
    for ctrl_name, info in sorted((mapped.get("controls") or {}).items()):
        if info["group"] in locked or ctrl_name in locked:
            continue
        cur = float(info["value"])
        delta = rng.gauss(0.0, amount)
        delta = max(-amount * 1.8, min(amount * 1.8, delta))
        new_val = round(max(0.0, min(1.0, cur + delta)), 4)
        if abs(new_val - cur) < 0.004:
            continue
        changes.append({
            "control": ctrl_name,
            "group": info["group"],
            "param": info["idx"],
            "name": info["name"],
            "before": round(cur, 4),
            "after": new_val,
            "delta": round(new_val - cur, 4),
        })
    return {
        "ok": True,
        "plugin": mapped["plugin"],
        "amount": amount,
        "seed": seed,
        "locked_groups": sorted(locked),
        "changes": changes,
    }


def plan_morph_patches(
    snap_a: dict[str, Any],
    snap_b: dict[str, Any],
    *,
    t: float = 0.5,
    lock_groups: list[str] | None = None,
) -> dict[str, Any]:
    """Compute smooth parameter interpolation `(1 - t) * A + t * B` between two snapshots."""
    if not math.isfinite(t) or not 0.0 <= t <= 1.0:
        raise ValueError("t must be finite and between 0.0 and 1.0")
    if snap_a.get("plugin") != snap_b.get("plugin"):
        raise ValueError(
            f"Cannot morph snapshots from different plugins ({snap_a.get('plugin')!r} vs {snap_b.get('plugin')!r})"
        )

    locked = {g.strip().lower() for g in (lock_groups or [])}
    locked_indices: set[int] = set()
    for snap in (snap_a, snap_b):
        for ctrl_name, info in (snap.get("controls") or {}).items():
            if info.get("group") in locked or ctrl_name in locked:
                locked_indices.add(int(info["idx"]))

    params_a = snap_a.get("params") or {}
    params_b = snap_b.get("params") or {}
    shared = sorted(set(params_a) & set(params_b), key=lambda k: int(k))
    changes: list[dict[str, Any]] = []
    for k in shared:
        idx = int(k)
        if idx in locked_indices:
            continue
        va = float(params_a[k])
        vb = float(params_b[k])
        # Even a one-ULP loss can select the previous step on a truncating
        # setter. Bypass arithmetic for identical controls and both endpoints.
        if va == vb or t == 0:
            val = va
        elif t == 1:
            val = vb
        else:
            val = max(0.0, min(1.0, va * (1.0 - t) + vb * t))
        changes.append({
            "param": idx,
            "a": round(va, 4),
            "b": round(vb, 4),
            "after": val,
        })
    return {
        "ok": True,
        "plugin": snap_a.get("plugin"),
        "snapshot_a": snap_a.get("name"),
        "snapshot_b": snap_b.get("name"),
        "t": t,
        "locked_groups": sorted(locked),
        "changed_count": len(changes),
        "changes": changes,
    }


def audition_channel_sound(
    client: Any,
    *,
    channel: int,
    note: int = 48,
    velocity: float | int = 108,
    seconds: float = 1.2,
    backend: str = "auto",
    device: str | None = None,
) -> dict[str, Any]:
    """Trigger a test note on a channel synth, capture live loopback audio, and return tonal metrics."""
    from . import closed_loop_sound
    from .live_audio import capture_live
    from .sample_library import _extract_features

    if isinstance(note, bool) or not 0 <= int(note) <= 127:
        raise ValueError("audition note must be a MIDI note between 0 and 127")
    # Convert normalized 0..1 float velocity to MIDI 1..127 integer (`channels.triggerNote` expects 0..127!).
    if isinstance(velocity, float) and 0.0 < velocity <= 1.0:
        midi_vel = max(1, min(127, int(round(velocity * 127.0))))
    else:
        midi_vel = max(1, min(127, int(round(float(velocity)))))

    client.call("channels.triggerNote", index=channel, note=int(note), velocity=midi_vel)
    try:
        cap = capture_live(max(0.4, min(5.0, float(seconds))), backend=backend, device=device)
    finally:
        try:
            client.call("channels.triggerNote", index=channel, note=int(note), velocity=0)
        except Exception:
            pass
    wav = Path(cap["path"])
    try:
        feat = _extract_features(wav)
        try:
            stereo_width = closed_loop_sound._measure_wav_stereo_width(wav)
        except Exception:
            stereo_width = 0.0
        try:
            spectral_peakiness = closed_loop_sound._measure_wav_spectral_peakiness(wav)
        except Exception:
            spectral_peakiness = 0.25
        return {
            "ok": True,
            "silent": bool(cap.get("silent_capture")),
            "centroid_hz": feat["centroid_hz"],
            "sub_ratio": feat["sub_ratio"],
            "high_ratio": feat["high_ratio"],
            "crest_db": feat["crest_db"],
            "rms_dbfs": feat["rms_dbfs"],
            "attack_ms": feat["attack_ms"],
            "stereo_width": stereo_width,
            "spectral_peakiness": spectral_peakiness,
        }
    finally:
        if cap.get("temporary"):
            wav.unlink(missing_ok=True)
