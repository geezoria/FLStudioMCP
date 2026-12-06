"""Higher-level one-shot mixer workflows: sidechain routing, parallel sends, and Mix Doctor auto-fix.

Kept separate from `tools/mixer.py` so pure planning logic stays concise and easily testable.
"""

from __future__ import annotations

import math
from typing import Any, Callable

from . import fx_chains, fx_intents, plugin_database
from .fx_chains import DELAY, LIMITER, REVERB

_SIDECHAIN_PRESETS = {
    "gentle": {"threshold_db": -16.0, "margin_db": 5.0, "ratio": 2.5, "attack_ms": 2.0, "release_ms": 110.0},
    "duck": {"threshold_db": -22.0, "margin_db": 9.0, "ratio": 4.5, "attack_ms": 1.0, "release_ms": 130.0},
    "pump": {"threshold_db": -28.0, "margin_db": 13.0, "ratio": 8.0, "attack_ms": 0.5, "release_ms": 175.0},
}

_SEND_PRESETS = {
    "reverb_return": {
        "name": "Reverb Send",
        "color": "cyan",
        "plugin": REVERB,
        "params": {
            "Room size": "68",
            "Predelay": "20 ms",
            "Decay time": "1.6 sec",
            "Dry level": "0%",
            "Wet level": "100%",
        },
    },
    "delay_return": {
        "name": "Delay Send",
        "color": "teal",
        "plugin": DELAY,
        "params": {
            **fx_chains.delay_settings(sync=True, feedback=28, wet=100),
            "Output dry": fx_chains.normalized(0.0, "0%"),
        },
    },
}

_SAFE_AUTO_FIX_TOOLS = frozenset({
    "mixer_set_volume_db",
    "mixer_route",
    "mixer_solo",
    "mixer_mute",
    "mixer_set_slots_enabled",
    "mixer_set_slot",
    "mixer_set_eq_band",
    "mixer_apply_intent",
})


def _key(name: str) -> str:
    return fx_intents._key(name)


def sidechain_settings(style: str, amount: float, source_peak_db: float | None) -> dict[str, Any]:
    if style not in _SIDECHAIN_PRESETS:
        raise ValueError(f"Unknown sidechain style {style!r}. Choose from {', '.join(_SIDECHAIN_PRESETS)}")
    if not math.isfinite(amount):
        raise ValueError("amount must be finite")
    amount = max(0.25, min(2.0, float(amount)))
    base = _SIDECHAIN_PRESETS[style]
    margin = round(base["margin_db"] * amount, 2)
    raw_thresh = base["threshold_db"] - 4.0 * (amount - 1.0) if source_peak_db is None else source_peak_db - margin
    threshold_db = round(max(-40.0, min(-2.0, raw_thresh)), 2)
    ratio = round(max(1.2, min(20.0, 1.0 + (base["ratio"] - 1.0) * amount)), 2)
    return {
        "style": style,
        "amount": amount,
        "threshold_db": threshold_db,
        "ratio": ratio,
        "attack_ms": base["attack_ms"],
        "release_ms": base["release_ms"],
        "threshold_source": "preset" if source_peak_db is None else "source track peak minus ducking margin",
    }


def _find_param(inventory: list[dict[str, Any]], *aliases: str) -> dict[str, Any] | None:
    by_key: dict[str, list[dict[str, Any]]] = {}
    for p in inventory:
        by_key.setdefault(_key(p["name"]), []).append(p)
    for alias in aliases:
        hits = by_key.get(_key(alias), [])
        if len(hits) == 1:
            return hits[0]
    return None


def plan_sidechain(
    client: Any,
    source_track: int,
    target_track: int,
    *,
    style: str = "duck",
    amount: float = 1.0,
    slot: int | None = None,
    auto_load: bool = True,
    source_peak_db: float | None = None,
) -> dict[str, Any]:
    if source_track == target_track:
        raise ValueError("source_track and target_track must be different Mixer tracks")
    if source_track < 0 or target_track < 0:
        raise ValueError("Mixer track indices must be >= 0")
    if source_track == 0:
        raise ValueError("Cannot use Master (track 0) as a sidechain source")
    if slot is not None and (isinstance(slot, bool) or not isinstance(slot, int)):
        raise ValueError("slot must be an integer")

    params = sidechain_settings(style, amount, source_peak_db)
    rack = client.call("mixer.fxSlots", track=target_track)
    raw_slots = rack.get("slots") or []
    slot_count = len(raw_slots)
    if slot is not None and (slot_count <= 0 or not 0 <= slot < slot_count):
        raise ValueError(f"slot must be 0–{slot_count - 1}")

    target_slot: dict[str, Any] | None = None
    for item in raw_slots:
        if not item.get("valid"):
            continue
        if slot is not None and item["slot"] != slot:
            continue
        if _key(item.get("name", "")) == _key(LIMITER) or slot is not None:
            target_slot = {"mode": "existing", "slot": item["slot"], "plugin": item["name"]}
            break

    if target_slot is None:
        if not auto_load:
            return {
                "ok": False,
                "error": f"No Fruity Limiter found on track {target_track}. Pass slot=<idx> or auto_load=True.",
                "settings": params,
            }
        free = min((s["slot"] for s in raw_slots if not s.get("valid")), default=None)
        if free is None:
            return {"ok": False, "error": f"All {slot_count} FX slots of track {target_track} are full.", "settings": params}
        try:
            preset_path = str(plugin_database.resolve(LIMITER, "effect").path)
        except (ValueError, OSError, LookupError) as exc:
            return {"ok": False, "error": str(exc), "settings": params}
        target_slot = {"mode": "auto_load", "slot": free, "plugin": LIMITER, "preset": preset_path}

    return {
        "ok": True,
        "source_track": source_track,
        "target_track": target_track,
        "route": {"src_track": source_track, "dst_track": target_track, "enabled": True, "level": 0.0},
        "compressor": target_slot,
        "settings": params,
    }


def apply_sidechain(
    client: Any,
    plan: dict[str, Any],
    load_effect: Callable[[int, str], dict[str, Any]],
    set_slot: Callable[..., dict[str, Any]],
) -> dict[str, Any]:
    src = plan["source_track"]
    dst = plan["target_track"]
    s = plan["settings"]
    comp = plan["compressor"]

    # 1. Create a silent (0.0) sidechain send from source -> target.
    client.call("mixer.route", src_track=src, dst_track=dst, enabled=True)
    client.call("mixer.setSendLevel", src_track=src, dst_track=dst, level=0.0)

    # 2. Load Fruity Limiter if needed.
    slot = comp["slot"]
    plugin_name = comp["plugin"]
    if comp["mode"] == "auto_load":
        loaded = load_effect(dst, comp["preset"])
        items = loaded.get("loaded") or []
        if not loaded.get("ok") or len(items) != 1:
            return {"ok": False, "error": "Could not load Fruity Limiter onto target track", "load": loaded}
        slot = items[0]["slot"]
        plugin_name = items[0].get("name") or plugin_name

    # 3. Bind & write compression controls + sidechain selector if exposed.
    loc = {"index": dst, "slot": slot, "location": "mixer"}
    inventory = client.call("plugins.findParam", **loc, name_contains="").get("matches", [])
    desired: list[tuple[tuple[str, ...], str]] = [
        (("Comp threshold", "Threshold", "Thresh"), f"{s['threshold_db']:g} dB"),
        (("Comp ratio", "Ratio", "Compression ratio"), f"{s['ratio']:g} ratio"),
        (("Comp attack time", "Attack", "Attack time"), f"{s['attack_ms']:g} ms"),
        (("Comp release time", "Release", "Release time"), f"{s['release_ms']:g} ms"),
    ]
    verification = []
    for aliases, target_str in desired:
        param = _find_param(inventory, *aliases)
        if param is None:
            verification.append({"aliases": list(aliases), "target": target_str, "verified": False, "error": "parameter not found"})
            continue
        res = fx_chains.write_parameter(client, loc, param["idx"], target_str)
        verification.append({"name": param["name"], "param": param["idx"], "target": target_str, **res})

    sc_param = _find_param(inventory, "Comp sidechain", "Sidechain", "Sidechain input", "Sidechain track")
    sidechain_input_bound = False
    sidechain_note: str | None = None
    if sc_param is not None:
        sc_res = fx_chains.write_parameter(client, loc, sc_param["idx"], "1")
        sidechain_input_bound = bool(sc_res.get("verified"))
        verification.append({"name": sc_param["name"], "param": sc_param["idx"], "target": "1", **sc_res})
        if not sidechain_input_bound:
            sidechain_note = (
                f"Silent sidechain route ({src} -> {dst} at 0.0) and compressor settings were applied, "
                f"but `{sc_param['name']}` readback could not be verified—confirm the sidechain input index inside {plugin_name}."
            )
    else:
        sidechain_note = (
            f"Silent sidechain route ({src} -> {dst} at 0.0) and compressor settings were applied. "
            f"{plugin_name} does not expose a scriptable sidechain selector index here—select track {src} "
            "as the sidechain input in the plugin's COMP tab / VST wrapper settings."
        )

    set_slot(dst, slot, enabled=True, mix=1.0)
    core_ok = all(r.get("verified") for r in verification[:4])
    out: dict[str, Any] = {
        "ok": core_ok,
        "slot": slot,
        "plugin": plugin_name,
        "sidechain_route": {"src_track": src, "dst_track": dst, "level": 0.0},
        "sidechain_input_bound": sidechain_input_bound,
        "verification": verification,
    }
    if sidechain_note:
        out["note"] = sidechain_note
    return out


def _find_free_return_track(tracks: list[dict[str, Any]], occupied: set[int]) -> int | None:
    for t in tracks:
        idx = t["index"]
        if idx == 0 or idx in occupied:
            continue
        name = t.get("name") or ""
        default_name = name in ("", f"Insert {idx}")
        if default_name and not t.get("customized") and not t.get("slots"):
            return idx
    return None


def plan_send(
    client: Any,
    source_tracks: list[int],
    *,
    return_track: int | None = None,
    effect: str = "reverb_return",
    preset: str | None = None,
    send_level: float = 0.25,
    name: str | None = None,
    color: str | None = None,
) -> dict[str, Any]:
    if not source_tracks:
        raise ValueError("source_tracks must contain at least one Mixer track index")
    if not math.isfinite(send_level) or not 0.0 <= send_level <= 1.0:
        raise ValueError("send_level must be between 0.0 and 1.0")
    sources = sorted({int(t) for t in source_tracks})
    if any(t <= 0 for t in sources):
        raise ValueError("source_tracks must be insert tracks (>= 1)")

    layout = client.call("mixer.allTracks", include_empty=True, layout=True)
    tracks = layout.get("tracks") or []
    by_idx = {t["index"]: t for t in tracks}
    for src in sources:
        if src not in by_idx:
            raise ValueError(f"source track {src} is out of range")

    if return_track is None:
        channels = client.call("channels.all").get("channels") or []
        occupied = set(sources) | {c.get("fx_track") for c in channels if isinstance(c.get("fx_track"), int)}
        for t in tracks:
            for dst in t.get("sends") or []:
                if dst != 0:
                    occupied.add(dst)
        return_track = _find_free_return_track(tracks, occupied)
        if return_track is None:
            return {"ok": False, "error": "No unused free Mixer insert available for the return track; pass return_track explicitly."}
    else:
        if return_track <= 0 or return_track not in by_idx:
            raise ValueError(f"return_track {return_track} must be a valid insert track (>= 1)")
        if return_track in sources:
            raise ValueError("return_track cannot also be in source_tracks (would create a feedback loop)")

    builtin = _SEND_PRESETS.get(effect)
    if builtin and preset is None:
        plugin_name = builtin["plugin"]
        resolved_preset = str(plugin_database.resolve(plugin_name, "effect").path)
        fx_params = dict(builtin["params"])
        target_name = name or builtin["name"]
        target_color = color or builtin["color"]
    elif preset is not None:
        entry = plugin_database.resolve_preset(preset, plugin=None if builtin else effect, kind="effect")
        plugin_name = entry.plugin or effect
        resolved_preset = str(entry.path)
        fx_params = {}
        target_name = name or f"{entry.name} Send"
        target_color = color or "cyan"
    else:
        entry = plugin_database.resolve(effect, "effect")
        plugin_name = entry.name
        resolved_preset = str(entry.path)
        fx_params = {}
        target_name = name or f"{entry.name} Send"
        target_color = color or "cyan"

    return {
        "ok": True,
        "source_tracks": sources,
        "return_track": return_track,
        "return_name": target_name,
        "return_color": target_color,
        "send_level": round(float(send_level), 4),
        "effect": {"plugin": plugin_name, "preset": resolved_preset, "params": fx_params},
    }


def apply_send(
    client: Any,
    plan: dict[str, Any],
    load_effect: Callable[[int, str], dict[str, Any]],
    set_slot: Callable[..., dict[str, Any]],
) -> dict[str, Any]:
    ret = plan["return_track"]
    edits = [("mixer.setName", {"track": ret, "name": plan["return_name"]})]
    if plan.get("return_color"):
        edits.append(("mixer.setColor", {"track": ret, "color": plan["return_color"]}))
    for src in plan["source_tracks"]:
        edits.append(("mixer.route", {"src_track": src, "dst_track": ret, "enabled": True}))
        edits.append(("mixer.setSendLevel", {"src_track": src, "dst_track": ret, "level": plan["send_level"]}))
    # Keep batch chunks within MAX_BATCH_ACTIONS (32).
    route_results = []
    for offset in range(0, len(edits), 16):
        route_results.extend(client.call_batch(edits[offset : offset + 16]))

    fx = plan["effect"]
    loaded = load_effect(ret, fx["preset"])
    items = loaded.get("loaded") or []
    if not loaded.get("ok") or len(items) != 1:
        return {"ok": False, "error": "Could not load return effect", "routes": route_results, "load": loaded}
    slot = items[0]["slot"]
    set_slot(ret, slot, enabled=True, mix=1.0)

    param_results = []
    if fx["params"]:
        loc = {"index": ret, "slot": slot, "location": "mixer"}
        inventory = client.call("plugins.findParam", **loc, name_contains="").get("matches", [])
        for param_name, target in fx["params"].items():
            param = _find_param(inventory, param_name)
            if param is None:
                param_results.append({"name": param_name, "verified": False, "error": "parameter not found"})
                continue
            res = fx_chains.write_parameter(client, loc, param["idx"], target)
            param_results.append({"name": param["name"], "param": param["idx"], **res})

    routes_ok = all(r.get("ok") for r in route_results)
    params_ok = all(r.get("verified") for r in param_results)
    return {
        "ok": routes_ok and params_ok,
        "return_track": ret,
        "slot": slot,
        "source_tracks": plan["source_tracks"],
        "send_level": plan["send_level"],
        "parameters": param_results,
    }


def plan_auto_fix(
    diagnosis: dict[str, Any],
    *,
    severities: tuple[str, ...] = ("high", "medium"),
    include_tools: set[str] | None = None,
    exclude_tools: set[str] | None = None,
    allow_organize: bool = False,
    max_fixes: int = 12,
) -> dict[str, Any]:
    if max_fixes < 1:
        raise ValueError("max_fixes must be at least 1")
    allowed_sev = {s.strip().lower() for s in severities}
    invalid_sev = allowed_sev - {"high", "medium", "low"}
    if invalid_sev:
        raise ValueError(f"Unknown severity levels: {', '.join(sorted(invalid_sev))}")
    allowed_tools = set(_SAFE_AUTO_FIX_TOOLS)
    if allow_organize:
        allowed_tools.add("mixer_organize")
    if include_tools is not None:
        allowed_tools &= include_tools
    if exclude_tools is not None:
        allowed_tools -= exclude_tools

    selected: list[dict[str, Any]] = []
    skipped: list[dict[str, Any]] = []
    seen_keys: set[tuple[Any, ...]] = set()
    affected_tracks: set[int] = set()

    for finding in diagnosis.get("findings") or []:
        tool = finding.get("tool")
        args = dict(finding.get("args") or {})
        sev = finding.get("severity", "low")
        if not tool:
            skipped.append({"problem": finding.get("problem"), "severity": sev, "reason": "no automated tool call"})
            continue
        if sev not in allowed_sev:
            skipped.append({"problem": finding.get("problem"), "severity": sev, "tool": tool, "reason": f"severity '{sev}' filtered out"})
            continue
        if tool not in allowed_tools:
            skipped.append({"problem": finding.get("problem"), "severity": sev, "tool": tool, "reason": "tool excluded from safe auto-fix set"})
            continue
        # Ensure preview-only args become executable when actually applying.
        if tool in {"mixer_apply_intent", "mixer_organize"}:
            args["dry_run"] = False
        dedup_key = (tool, args.get("track", args.get("src_track")), args.get("slot"), args.get("band"), args.get("intent"))
        if dedup_key in seen_keys:
            skipped.append({"problem": finding.get("problem"), "severity": sev, "tool": tool, "reason": "duplicate target already planned"})
            continue
        if len(selected) >= max_fixes:
            skipped.append({"problem": finding.get("problem"), "severity": sev, "tool": tool, "reason": "max_fixes limit reached"})
            continue
        seen_keys.add(dedup_key)
        for k in ("track", "src_track", "dst_track"):
            if isinstance(args.get(k), int):
                affected_tracks.add(args[k])
        selected.append({
            "severity": sev,
            "problem": finding.get("problem"),
            "evidence": finding.get("evidence"),
            "tool": tool,
            "args": args,
        })

    return {
        "planned": selected,
        "skipped": skipped,
        "affected_tracks": sorted(affected_tracks),
    }
