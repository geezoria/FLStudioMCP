"""Calibrated FX recipes, read-only target resolution and verified parameter writes."""

from __future__ import annotations

import math
import re
from typing import NamedTuple

from . import fx_chains, plugin_database
from .fx_chains import CLIP, COMP, DELAY, EQ, LIMITER, REVERB, STEREO, normalized


class Intent(NamedTuple):
    category: str
    description: str
    stock: str
    defaults: dict


INTENTS = {
    "high_pass": Intent("eq", "Remove rumble with a low cut.", EQ,
                        {"band": 0, "freq_hz": 90, "gain_db": -9}),
    "low_pass": Intent("eq", "Round off bright sources with a high cut.", EQ,
                       {"band": 2, "freq_hz": 9500, "gain_db": -9}),
    "de_mud": Intent("eq", "Carve low-mid buildup with a broad cut.", EQ,
                     {"band": 1, "freq_hz": 280, "gain_db": -3}),
    "warmth": Intent("eq", "Add weight with a gentle low shelf.", EQ,
                     {"band": 0, "freq_hz": 160, "gain_db": 2}),
    "presence": Intent("eq", "Lift articulation in the upper mids.", EQ,
                       {"band": 1, "freq_hz": 3200, "gain_db": 2.5}),
    "air": Intent("eq", "Open up the top with a gentle high shelf.", EQ,
                  {"band": 2, "freq_hz": 10500, "gain_db": 2}),
    "de_ess": Intent("eq", "Attenuate harsh vocal sibilance with a targeted upper-mid cut.", EQ,
                     {"band": 2, "freq_hz": 6500, "gain_db": -4}),
    "saturate_warm": Intent("color", "Add gentle soft-clipped warmth while rounding transient peaks.", CLIP,
                            {"threshold_db": -4.5, "post_gain_pct": 95}),
    "stereo_widen": Intent("stereo", "Expand stereo width cleanly without comb-filtering delay.", STEREO,
                           {"separation_pct": 30}),
    "mono_bass": Intent("stereo", "Sum stereo information toward mono for tighter low-end translation.", STEREO,
                        {"merge_pct": 100}),
    "compress_gentle": Intent("dynamics", "Smooth peaks without flattening transients.", COMP,
                              {"threshold_db": -12, "margin_db": 4, "ratio": 2, "attack_ms": 25, "release_ms": 130}),
    "compress_vocal": Intent("dynamics", "Keep syllables forward with moderate compression.", COMP,
                             {"threshold_db": -17, "margin_db": 7, "ratio": 3, "attack_ms": 12, "release_ms": 95}),
    "compress_punchy": Intent("dynamics", "Let the initial hit through and control its body.", COMP,
                              {"threshold_db": -15, "margin_db": 6, "ratio": 4, "attack_ms": 32, "release_ms": 70}),
    "compress_drum_bus": Intent("dynamics", "Glue drums with a slow attack and quick recovery.", COMP,
                                {"threshold_db": -13, "margin_db": 5, "ratio": 2.5, "attack_ms": 30, "release_ms": 85}),
    "master_limit": Intent("dynamics", "Control peaks ahead of a -1 dB sample ceiling.", LIMITER,
                           {"threshold_db": -6, "margin_db": 3, "ratio": 2, "attack_ms": 2, "release_ms": 100,
                            "ceiling_db": -1}),
    "reverb_room": Intent("space", "Add a short, dark room for depth.", REVERB,
                          {"decay_sec": 0.6, "predelay_ms": 9, "room_size": 35, "wet_pct": 12}),
    "reverb_plate": Intent("space", "Add a diffuse plate-style tail with space before the first reflections.", REVERB,
                           {"decay_sec": 1.8, "predelay_ms": 26, "room_size": 75, "wet_pct": 18}),
    "delay_slap": Intent("space", "Add a single prominent slap with little feedback.", DELAY,
                         {"time_ms": 105.7, "feedback_pct": 9, "wet_pct": 15}),
    "delay_sync": Intent("space", "Add eighth-note echoes timed to the project tempo.", DELAY,
                         {"division": "1/8", "feedback_pct": 25, "wet_pct": 16}),
}

_STOCK_ALTERNATIVES = {
    COMP: (LIMITER, "third-party compressor with threshold, ratio, attack and release"),
    LIMITER: (CLIP, "third-party limiter with threshold or input gain and a ceiling"),
    EQ: ("third-party EQ with matching band or filter controls", "built-in 3-band track EQ"),
    REVERB: ("third-party reverb with decay and wet or mix",),
    DELAY: ("third-party delay with time, feedback and wet or mix",),
    CLIP: ("third-party saturator or soft clipper with drive/threshold and output gain",),
    STEREO: ("third-party stereo imager with stereo separation or width",),
}


def describe():
    return {name: {"category": r.category, "description": r.description, "stock_plugin": r.stock,
                   "supported_plugin_types": [r.stock, *_STOCK_ALTERNATIVES[r.stock]],
                   "defaults": dict(r.defaults), "stock_targets": _stock_targets(name, r.stock, r.defaults),
                   "level_aware": r.category == "dynamics"}
            for name, r in INTENTS.items()}


def settings(intent, amount, freq_hz, peak_db):
    if intent not in INTENTS:
        raise ValueError(f"Unknown intent {intent!r}. Use mixer_list_intents to list the choices.")
    if not math.isfinite(amount):
        raise ValueError("amount must be finite")
    amount = max(0.25, min(2.0, amount))
    recipe = INTENTS[intent]
    values = dict(recipe.defaults)
    if freq_hz is not None and (recipe.category != "eq" or not math.isfinite(freq_hz) or not 20 <= freq_hz <= 16000):
        raise ValueError("freq_hz must be 20–16000 Hz and is available for EQ intents")
    threshold = None
    if recipe.category == "eq":
        default_hz = values["freq_hz"]
        if intent in {"high_pass", "low_pass"}:
            default_hz *= math.sqrt(amount) if intent == "high_pass" else 1 / math.sqrt(amount)
        values["freq_hz"] = round(freq_hz if freq_hz is not None else min(16000, default_hz), 2)
        values["gain_db"] *= amount
    elif recipe.category == "dynamics":
        margin = round(values["margin_db"] * amount, 2)
        raw = values["threshold_db"] - 2 * (amount - 1) if peak_db is None else peak_db - margin
        applied = round(max(-36.0, min(-1.0, raw)), 2)
        values["threshold_db"] = applied
        values["ratio"] = round(1 + (values["ratio"] - 1) * amount, 2)
        threshold = {"source": "preset" if peak_db is None else "track-output peak estimate minus target margin",
                     "target_margin_db": margin if peak_db is not None else None,
                     "unclamped_db": round(raw, 2), "target_db": applied, "clamped": raw < -36 or raw > -1}
    elif recipe.category == "color":
        values["threshold_db"] = round(max(-24.0, min(-0.5, values["threshold_db"] * amount)), 2)
        values["post_gain_pct"] = round(max(50.0, min(125.0, values["post_gain_pct"])), 1)
    elif recipe.category == "stereo":
        if "separation_pct" in values:
            values["separation_pct"] = round(max(5.0, min(100.0, values["separation_pct"] * amount)))
        if "merge_pct" in values:
            values["merge_pct"] = round(max(10.0, min(100.0, values["merge_pct"] * amount)))
    else:
        for key in ("wet_pct", "feedback_pct"):
            if key in values:
                values[key] = round(values[key] * amount, 1)
    return values, amount, threshold


def track_eq_target(track, intent, values):
    return {"target": "track_eq", "note": "The built-in EQ approximates a pass filter with a shelf."
            if intent in {"high_pass", "low_pass"} else None,
            "writes": [{"action": "mixer.setEQBand", "params": {
                "track": track, "band": values["band"], "freq_hz": values["freq_hz"], "gain_db": values["gain_db"]}}]}


def _stock_targets(intent, plugin, v):
    recipe = INTENTS[intent]
    if recipe.category == "eq" and plugin == EQ:
        band, shape, position = {
            "high_pass": (1, "High pass", 3 / 7), "low_pass": (7, "Low pass", 1 / 7),
            "de_mud": (3, "Peaking", 6 / 7), "warmth": (1, "Low shelf", 5 / 7),
            "presence": (6, "Peaking", 6 / 7), "air": (7, "High shelf", 1.0),
            "de_ess": (6, "Peaking", 6 / 7),
        }[intent]
        targets = {f"Band {band} type": normalized(position, shape), f"Band {band} freq": f"{v['freq_hz']:g} Hz"}
        if intent in {"high_pass", "low_pass"}:
            targets[f"Band {band} order"] = normalized(0.5, "2")
        else:
            targets[f"Band {band} level"] = f"{v['gain_db']:g} dB"
        return targets
    if recipe.category == "dynamics":
        threshold = f"{v['threshold_db']:g} dB"
        if plugin == CLIP and intent == "master_limit":
            return {"Threshold": threshold, "Post gain": "89%"}
        if plugin == LIMITER:
            targets = {"Comp threshold": threshold, "Comp ratio": f"{v['ratio']:g} ratio",
                       "Comp attack time": f"{v['attack_ms']:g} ms", "Comp release time": f"{v['release_ms']:g} ms"}
            if intent == "master_limit":
                targets.update({"Gain": "0 dB", "Limiter ceiling": f"{v['ceiling_db']:g} dB",
                                "Limiter attack time": "2 ms", "Limiter release time": "100 ms"})
            return targets
        if plugin == COMP and intent != "master_limit":
            return {"Threshold": threshold, "Ratio": f"{v['ratio']:g} ratio",
                    "Attack": f"{v['attack_ms']:g} ms", "Release": f"{v['release_ms']:g} ms"}
    if recipe.stock == REVERB and plugin == REVERB:
        return {"Decay time": f"{v['decay_sec']:g} sec", "Predelay": f"{v['predelay_ms']:g} ms",
                "Room size": str(v["room_size"]), "Dry level": "100%", "Wet level": f"{v['wet_pct']:g}%",
                "Early reflection level": f"{v['wet_pct']:g}%",
                "Low cut": normalized(161 / 2981, "180 Hz"), "High cut": normalized(60 / 216, "6500 Hz")}
    if recipe.stock == DELAY and plugin == DELAY:
        return fx_chains.delay_settings(intent == "delay_sync", v["feedback_pct"], v["wet_pct"])
    if recipe.category == "color" and plugin == CLIP:
        return {"Threshold": f"{v['threshold_db']:g} dB", "Post gain": f"{v['post_gain_pct']:g}%"}
    if recipe.category == "stereo" and plugin == STEREO:
        if intent == "stereo_widen":
            pct = int(round(v["separation_pct"]))
            return {"Stereo separation": normalized(round(0.5 - 0.5 * (pct / 100.0), 4), f"{pct}% separated")}
        pct = int(round(v["merge_pct"]))
        return {"Stereo separation": normalized(round(0.5 + 0.5 * (pct / 100.0), 4), f"{pct}% merged")}
    return None


def _key(name):
    name = re.sub(r"\s*[\[(]\s*(?:dB|dBFS|k?Hz|ms|s|sec|secs|seconds|%|ratio)\s*[\])]\s*$", "", name, flags=re.I)
    return re.sub(r"[^a-z0-9]+", "", name.casefold())


def _generic_targets(intent, v, find, bpm):
    recipe = INTENTS[intent]
    if recipe.category == "eq":
        freq = f"{v['freq_hz']:g} Hz"
        if intent in {"high_pass", "low_pass"}:
            kind = ("high pass", "low cut", "hpf") if intent == "high_pass" else ("low pass", "high cut", "lpf")
            cutoff = find(*(f"{name} {suffix}".strip() for name in kind for suffix in ("frequency", "freq", "cutoff", "")))
            switch = find(*(f"{name} {suffix}" for name in kind for suffix in ("enabled", "on", "enable")))
            return [(cutoff, freq)] + ([(switch, normalized(1.0, "On"))] if switch else [])
        prefixes = {"de_mud": ("band 3", "low mid", "mid"), "warmth": ("low shelf", "band 1", "low"),
                    "presence": ("band 6", "high mid", "mid"), "air": ("high shelf", "band 7", "high"),
                    "de_ess": ("band 6", "sibilance", "high mid", "high")}[intent]
        for prefix in (*prefixes, ""):
            freq_param = find(*(f"{prefix} {s}".strip() for s in ("frequency", "freq", "center", "hz")))
            gain_param = find(*(f"{prefix} {s}".strip() for s in ("gain", "level", "boost")))
            if freq_param and gain_param:
                return [(freq_param, freq), (gain_param, f"{v['gain_db']:g} dB")]
        return []
    if recipe.category == "dynamics":
        threshold = find("threshold", "thresh", "comp threshold", "compressor threshold", "limiter threshold")
        level = v["threshold_db"]
        attack = find("attack", "attack time", "comp attack", "compressor attack")
        release = find("release", "release time", "comp release", "compressor release")
        if intent == "master_limit":
            ceiling = find("ceiling", "ceil", "output ceiling", "out ceiling", "limiter ceiling", "max output")
            if threshold:
                targets = [(threshold, f"{level:g} dB")]
            else:
                gain = find("input gain", "drive", "input", "gain")
                targets = [(gain, f"{v['ceiling_db'] - level:g} dB")]
            return [*targets, (ceiling, f"{v['ceiling_db']:g} dB")]
        return [(threshold, f"{level:g} dB"), (find("ratio", "comp ratio", "compression ratio"), f"{v['ratio']:g} ratio"),
                (attack, f"{v['attack_ms']:g} ms"), (release, f"{v['release_ms']:g} ms")]

    if recipe.category == "color":
        drive = find("threshold", "thresh", "drive", "saturation", "amount", "input gain")
        if not drive:
            return []
        key_name = _key(drive["name"])
        target = f"{v['threshold_db']:g} dB" if "thresh" in key_name else f"{abs(v['threshold_db']):g} dB"
        out = find("post gain", "output", "output gain", "level", "makeup")
        return [(drive, target)] + ([(out, f"{v['post_gain_pct']:g}%")] if out and "post" in _key(out["name"]) else [])
    if recipe.category == "stereo":
        width = find("stereo separation", "stereo width", "width", "separation")
        if not width:
            return []
        if intent == "stereo_widen":
            return [(width, f"{int(round(100 + v['separation_pct']))}%")]
        return [(width, f"{int(round(100 - v['merge_pct']))}%")]

    wet = find("mix", "dry wet", "wet dry", "wet mix", "output wet", "wet level", "wet", "effect mix")
    dry = find("output dry", "dry level", "dry")
    targets = [(wet, f"{v['wet_pct']:g}%")]
    if dry and wet and "mix" not in _key(wet["name"]) and "dry" not in _key(wet["name"]):
        targets.append((dry, "100%"))
    if recipe.stock == REVERB:
        targets.append((find("decay", "decay time", "reverb time", "rt60"), f"{v['decay_sec']:g} sec"))
        predelay = find("predelay", "pre delay", "pre delay time")
        if predelay:
            targets.append((predelay, f"{v['predelay_ms']:g} ms"))
    else:
        time_ms = 30000 / bpm if intent == "delay_sync" else v["time_ms"]
        sync = find("tempo sync", "bpm sync", "sync to host", "sync")
        if sync:
            targets.insert(0, (sync, normalized(0.0, "Off")))
        targets.extend([(find("delay time", "time", "delay"), f"{time_ms:.2f} ms"),
                        (find("feedback", "feedback amount", "feedback level", "regen"), f"{v['feedback_pct']:g}%")])
    return targets


def bind(intent, plugin, params, values, bpm=120):
    """Resolve unambiguous aliases against the whole parameter inventory."""
    by_name = {}
    for param in params:
        by_name.setdefault(_key(param["name"]), []).append(param)

    def find(*aliases):
        for alias in aliases:
            matches = by_name.get(_key(alias), [])
            if len(matches) == 1:
                return matches[0]
        return None

    stock = next((name for name in (EQ, COMP, LIMITER, CLIP, REVERB, DELAY, STEREO) if _key(name) == _key(plugin)), None)
    if stock:
        targets = _stock_targets(intent, stock, values) or {}
        matched = [(find(name), target) for name, target in targets.items()]
    else:
        matched = _generic_targets(intent, values, find, bpm)
    if not matched or any(param is None for param, _ in matched):
        return []
    if len({param["idx"] for param, _ in matched}) != len(matched):
        return []
    return [{"name": param["name"], "param": param["idx"], "target": target} for param, target in matched]


def resolve_target(client, track, intent, values, slot, auto_load):
    if slot is not None and (isinstance(slot, bool) or not isinstance(slot, int)):
        raise ValueError("slot must be an integer")
    rack = client.call("mixer.fxSlots", track=track)
    raw_slots = rack["slots"]
    slot_count = len(raw_slots)
    if slot is not None:
        if slot_count <= 0:
            raise ValueError(f"mixer track {track} has no FX slots")
        if not 0 <= slot < slot_count or not any(s["slot"] == slot for s in raw_slots):
            raise ValueError(f"slot must be 0–{slot_count - 1}")
    slots = sorted(raw_slots, key=lambda s: (s.get("enabled") is False, s["slot"]))
    for item in slots:
        if not item["valid"] or (slot is not None and item["slot"] != slot):
            continue
        loc = {"index": track, "slot": item["slot"], "location": "mixer"}
        inventory = client.call("plugins.findParam", **loc, name_contains="").get("matches", [])
        writes = bind(intent, item["name"], inventory, values)
        note = None
        if writes and intent == "delay_sync" and _key(item["name"]) != _key(DELAY):
            bpm = client.call("transport.status").get("bpm")
            if not isinstance(bpm, (int, float)) or not math.isfinite(bpm) or bpm <= 0:
                return {"error": "Could not read the project tempo for delay timing"}
            writes = bind(intent, item["name"], inventory, values, bpm)
            note = f"Set the eighth-note delay time at {bpm:g} BPM. Rerun after changing tempo."
        if writes:
            if rack.get("slots_enabled") is False:
                return {"error": "The track FX rack is bypassed. Enable it before applying this intent."}
            if intent == "master_limit" and _key(item["name"]) == _key(CLIP):
                note = "Soft clipping approximates limiting. Use Fruity Limiter for a fixed sample ceiling."
            return {"target": "plugin", "plugin": item["name"], "slot": item["slot"], "writes": writes,
                    "slot_settings": {"enabled": True, "mix": 1.0}, **({"note": note} if note else {})}

    recipe = INTENTS[intent]
    if auto_load:
        if slot_count <= 0:
            return {"error": f"Mixer track {track} has no FX slots."}
        free = min((s["slot"] for s in slots if not s["valid"]), default=None)
        if free is None:
            return {"error": f"All {slot_count} FX slots of mixer track {track} are full."}
        if slot is not None and slot != free:
            return {"error": "Auto-load needs the first free FX slot. Omit slot to select it automatically."}
        if rack.get("slots_enabled") is False:
            return {"error": "The track FX rack is bypassed. Enable it before auto-loading an effect."}
        try:
            preset = str(plugin_database.resolve(recipe.stock, "effect").path)
        except (ValueError, OSError, LookupError) as exc:
            return {"error": str(exc)}
        targets = _stock_targets(intent, recipe.stock, values)
        return {"target": "auto_load", "plugin": recipe.stock, "slot": free, "preset": preset,
                "slot_settings": {"enabled": True, "mix": 1.0},
                "writes": [{"name": k, "target": v} for k, v in targets.items()]}
    if recipe.category == "eq" and slot is None:
        plan = track_eq_target(track, intent, values)
        bands = client.call("mixer.getEQ", track=track).get("bands", [])
        if not any(b["band"] == values["band"] and b.get("freq_hz") and b.get("gain_db") is not None for b in bands):
            return {"error": "Real-unit track EQ is unavailable. Use a compatible EQ plugin."}
        return plan
    return {"error": "No compatible loaded FX slot. Use mixer_fx_slots or preview with auto_load=True."}


def apply(client, track, intent, plan, values, load, set_slot):
    if plan["target"] == "track_eq":
        write = plan["writes"][0]
        params = write["params"]
        written = client.call(write["action"], **params)
        if written.get("ok") is False:
            return {"ok": False, "error": written.get("error")}
        bands = client.call("mixer.getEQ", track=track).get("bands", [])
        band = next((b for b in bands if b["band"] == params["band"]), {})
        results = [{"name": key, "target": want, "actual": band.get(key),
                    "verified": isinstance(band.get(key), (int, float)) and abs(band[key] - want) <= tolerance}
                   for key, want, tolerance in (("freq_hz", params["freq_hz"], max(1.0, params["freq_hz"] * 0.01)),
                                                ("gain_db", params["gain_db"], 0.1))]
        return {"ok": all(r["verified"] for r in results), "verification": results}

    slot = plan["slot"]
    if plan["target"] == "auto_load":
        loaded = load(track, plan["preset"])
        if not loaded.get("ok") or len(loaded.get("loaded", [])) != 1:
            return {"ok": False, "error": "Could not load exactly one compatible effect", "load": loaded}
        item = loaded["loaded"][0]
        slot = item["slot"]
        if slot != plan["slot"] or _key(item["name"]) != _key(plan["plugin"]):
            return {"ok": False, "error": "The effect landed in a different slot or had an unexpected name", "load": loaded}
    loc = {"index": track, "slot": slot, "location": "mixer"}
    inventory = client.call("plugins.findParam", **loc, name_contains="").get("matches", [])
    if plan["target"] == "auto_load":
        writes = bind(intent, plan["plugin"], inventory, values)
        if not writes:
            return {"ok": False, "error": "The loaded effect does not expose the planned controls"}
    else:
        writes = plan["writes"]
        current = client.call("mixer.fxSlots", track=track)
        if current.get("slots_enabled") is False or not any(
                s["slot"] == slot and s.get("name") == plan["plugin"] for s in current["slots"]):
            return {"ok": False, "error": "The FX rack changed after planning"}
        if any(not any(p["idx"] == w["param"] and p["name"] == w["name"] for p in inventory) for w in writes):
            return {"ok": False, "error": "The slot's parameters changed after planning"}
    results = []
    for write in writes:
        try:
            result = fx_chains.write_parameter(client, loc, write["param"], write["target"])
        except Exception as exc:
            result = {"verified": False, "error": str(exc)}
        results.append({**result, **write})
        if not result.get("verified"):
            return {"ok": False, "slot": slot, "verification": results,
                    "error": f"Could not verify {write['name']}. Subsequent writes were skipped."}
    set_slot(track, slot, **plan["slot_settings"])
    rack = client.call("mixer.fxSlots", track=track)
    actual = next((s for s in rack["slots"] if s["slot"] == slot), {})
    slot_verified = (actual.get("enabled") is True and rack.get("slots_enabled") is not False
                     and actual.get("mix") is not None and abs(actual["mix"] - 1.0) < .001)
    return {"ok": slot_verified, "slot": slot, "slot_verified": slot_verified, "verification": results}
