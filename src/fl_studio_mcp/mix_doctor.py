"""Mix review: turn a mixer snapshot (and optionally peaks held over playback) into
concrete findings, each with its evidence and the tool call that fixes it.

Pure functions over plain dicts, so they are tested without FL. The bridge's
`mixer.snapshot` supplies the data; `mixer_peak_watch` supplies held peaks.
"""

from __future__ import annotations

import math
import re
from typing import Any

CLIP = 1.0  # linear peak of 0 dBFS
HEADROOM_DB = -1.0  # master peaks above this leave too little room for mastering
SEVERITY_ORDER = {"high": 0, "medium": 1, "low": 2}
ROLE_COLORS = {"drums": "orange", "bass": "purple", "vocals": "cyan", "synth": "blue", "fx": "yellow"}
_ROLE_WORDS = {
    "bass": {"bass", "sub", "808"},
    "vocals": {"vocal", "vocals", "vox", "voice", "acapella"},
    "drums": {"drum", "drums", "kick", "snare", "clap", "hat", "hats", "hihat", "hihats",
              "cymbal", "cymbals", "ride", "crash", "tom", "toms", "perc", "percussion", "rim"},
    "fx": {"fx", "riser", "risers", "sweep", "impact", "foley"},
    "synth": {"synth", "synths", "lead", "keys", "pad", "pads", "arp", "piano"},
}
_CLEANUP_WORDS = {"vocal", "vocals", "vox", "hat", "hats", "hihat", "hihats", "cymbal", "cymbals",
                  "pad", "pads", "lead", "arp", "guitar", "guitars"}
_LIMITING = ("limiter", "clipper", "maximus", "pro-l", "ozone")
_TIME_FX = ("reeverb", "reverb", "delay")
_DYNAMICS = ("compressor", "limiter", "clipper", "overdrive", "dist", "saturation", "blood", "waveshaper", "pro-c", "pro-l")
_PROCESSING = _DYNAMICS + _TIME_FX + ("eq", "chorus", "flanger", "phaser", "pro-q")
_METER = ("meter", "analyzer", "analyser", "wave candy", "oscilloscope", "spectroscope")


def _words(name):
    return set(re.findall(r"[a-z]+|\d+", re.sub(r"(?<=[a-z])(?=[A-Z][a-z])", " ", name or "").casefold()))


def track_role(name):
    words = _words(name)
    if {"bass", "drum"} <= words or (words & _ROLE_WORDS["drums"] and not words & {"bass", "sub"}):
        return "drums"
    return next((role for role, markers in _ROLE_WORDS.items() if words & markers), None)


def is_bus_name(name):
    return bool(_words(name) & {"bus", "buss", "group", "return", "send", "stem"})


def to_db(level: float | None) -> float | None:
    if level is None or level <= 0:
        return None
    return round(20 * math.log10(level), 1)


def _finding(severity: str, problem: str, evidence: str, fix: str,
             track: int | None = None, tool: str | None = None, args: dict | None = None) -> dict[str, Any]:
    out: dict[str, Any] = {"severity": severity, "problem": problem, "evidence": evidence, "fix": fix}
    if track is not None:
        out["track"] = track
    if tool:
        out["tool"] = tool
        out["args"] = args or {}
    return out


def _label(t: dict) -> str:
    """'Insert 3', or 'Insert 3 (Kick)' when the track has a name of its own."""
    base = f"Insert {t['index']}"
    name = t.get("name")
    return f"{base} ({name})" if name and name != base else base


def _eq_findings(inserts):
    regions = {"sub": [], "low mids": []}
    for t in inserts:
        bands = t.get("eq") or []
        for region, lo, hi in (("sub", 0, 120), ("low mids", 180, 450)):
            boost = next((b for b in bands if lo <= (b.get("freq_hz") or 0) <= hi and (b.get("freq_hz") or 0) > 0
                          and (b.get("gain_db") or 0) >= 2), None)
            if boost:
                regions[region].append((t, boost))
        low = next((b.get("gain_db") for b in bands if b.get("band") == 0), None)
        name = t.get("name")
        words = _words(name)
        if (low is not None and low >= -0.5 and words & _CLEANUP_WORDS
                and not words & {"kick", "bass", "808", "sub"} and not is_bus_name(name)
                and not any(_is_eq(slot.get("name")) for slot in t.get("slots", []))):
            yield _finding("low", f"Low-end cleanup on {_label(t)}",
                           f"Its low shelf is at {low:+g} dB and no EQ plugin is loaded.",
                           "Preview a high-pass or low-shelf cut and listen for unwanted rumble.",
                           t["index"], "mixer_apply_intent", {"track": t["index"], "intent": "high_pass"})
    for region, boosts in regions.items():
        if len(boosts) < 2:
            continue
        evidence = ", ".join(f"{_label(t)} at {b['freq_hz']:g} Hz ({b['gain_db']:+g} dB)" for t, b in boosts)
        track, band = boosts[1]
        tool, args = ("mixer_apply_intent", {"track": track["index"], "intent": "de_mud",
                                           "freq_hz": band["freq_hz"]}) if region == "low mids" else (
            "mixer_set_eq_band", {"track": track["index"], "band": band["band"], "gain_db": -1})
        yield _finding("medium", f"Overlapping EQ boosts in the {region}", evidence,
                       "Audition a small cut on one of the boosted tracks to reduce masking.",
                       track["index"], tool, args)


def _is_eq(name):
    name = str(name or "").casefold()
    return bool(re.search(r"\beq(?:\d|\b)|equaliz|equalis|pro[ -]?q|kirchhoff", name))


def _chain_order_finding(t):
    if t.get("slots_enabled") is False:
        return None
    names = [(s["slot"], s.get("name") or "") for s in t.get("slots", [])
             if s.get("enabled") is True and not any(word in (s.get("name") or "").casefold() for word in _METER)]
    master = t["index"] == 0
    first, later = (_LIMITING, _PROCESSING) if master else (_TIME_FX, _DYNAMICS)
    ordered = sorted(names, reverse=master)
    prior = None
    if master:
        prior = next(((slot, name) for slot, name in ordered
                      if any(word in name.casefold() for word in first)), None)
        if prior is None:
            return None
        ordered = [(slot, name) for slot, name in reversed(ordered) if slot > prior[0]]
    for slot, name in ordered:
        key = name.casefold()
        if prior and any(word in key for word in later):
            first_slot, first_name = prior
            problem = "Processing after the Master limiter" if master else f"Time effects before dynamics on {_label(t)}"
            fix = ("Move the limiting stage after the processing effects so the final peak ceiling holds."
                   if master else "Audition dynamics before the time effect to preserve its tail.")
            return _finding("medium" if master else "low", problem,
                            f"Slot {first_slot} ({first_name}) is before slot {slot} ({name}).", fix, t["index"])
        if prior is None and any(word in key for word in first):
            prior = (slot, name)
    return None


def _bus_findings(inserts, tracks):
    destinations = {dst for t in tracks.values() for dst in t.get("sends") or [] if dst != 0}
    for role in ("drums", "vocals"):
        members = [t for t in inserts if track_role(t.get("name")) == role
                   and not is_bus_name(t.get("name")) and t["index"] not in destinations]
        if len(members) >= 3 and all(t.get("sends") == [0] for t in members):
            yield _finding("low", f"Ungrouped {role} bus opportunity",
                           ", ".join(_label(t) for t in members) + " all feed Master directly.",
                           "Preview grouping these tracks under a common bus for shared processing.",
                           tool="mixer_organize", args={"create_buses": True, "dry_run": True})


def diagnose(snapshot: dict[str, Any], held: dict[int, float] | None = None) -> dict[str, Any]:
    """Findings for a mixer snapshot. `held` maps track -> loudest linear peak heard
    during playback; without it the snapshot's instantaneous peaks are used."""
    tracks = {t["index"]: t for t in snapshot.get("tracks", [])}
    chans = snapshot.get("channels", [])
    peaks = held if held is not None else {i: float(t.get("peak") or 0.0) for i, t in tracks.items()}
    heard = held is not None or bool(snapshot.get("playing"))
    fed: dict[int, list[dict]] = {}
    for ch in chans:
        if isinstance(ch.get("fx_track"), int):
            fed.setdefault(ch["fx_track"], []).append(ch)
    findings: list[dict[str, Any]] = []

    master = tracks.get(0)
    master_peak = peaks.get(0, 0.0)
    if master and heard:
        if master_peak >= CLIP:
            loud = sorted((i for i in peaks if i != 0 and peaks[i] > 0), key=lambda i: -peaks[i])[:3]
            over = to_db(master_peak) or 0.0
            names = ", ".join(_label(tracks[i]) for i in loud if i in tracks) or "the loudest inserts"
            findings.append(_finding(
                "high", "Master clips",
                f"Master peaked at {over:+.1f} dBFS.",
                f"Lower the sources rather than the master: take about {over + 1:.1f} dB off {names}.",
                0, "mixer_set_volume_db",
                {"track": loud[0], "db": round((tracks[loud[0]].get("volume_db") or 0.0) - over - 1, 1)}
                if loud and loud[0] in tracks else {}))
        elif master_peak > 10 ** (HEADROOM_DB / 20):
            findings.append(_finding(
                "medium", "Little headroom on Master",
                f"Master peaked at {to_db(master_peak):+.1f} dBFS.",
                "Leave 3-6 dB for mastering: lower the busiest inserts a few dB.", 0))

    for i, t in sorted(tracks.items()):
        if i == 0:
            continue
        label = _label(t)
        peak = peaks.get(i, 0.0)
        sources = fed.get(i, [])
        if heard and peak >= CLIP:
            findings.append(_finding(
                "high", f"{label} runs hot",
                f"It peaked at {to_db(peak):+.1f} dBFS.",
                "Lower the fader or the gain of the plugins before it so it peaks below -6 dBFS.",
                i, "mixer_set_volume_db", {"track": i, "db": round((t.get("volume_db") or 0.0) - (to_db(peak) or 0) - 6, 1)}))
        if sources and t.get("sends") == [] and not t.get("is_muted"):
            findings.append(_finding(
                "high", f"{label} goes nowhere",
                f"{len(sources)} channel(s) feed it, but it sends to no track, not even Master.",
                "Route it to Master (or a bus).", i, "mixer_route", {"src_track": i, "dst_track": 0, "enabled": True}))
        if t.get("is_solo"):
            findings.append(_finding(
                "medium", f"{label} is soloed",
                "Solo silences every other track, so the mix you hear isn't the whole mix.",
                "Unsolo it when you're done.", i, "mixer_solo", {"track": i, "solo": False}))
        if t.get("slots") and t.get("slots_enabled") is False:
            findings.append(_finding(
                "medium", f"Effects of {label} are switched off",
                f"{len(t['slots'])} plugin(s) on the track, but its FX chain is disabled.",
                "Turn the chain back on if that wasn't on purpose.", i,
                "mixer_set_slots_enabled", {"track": i, "enabled": True}))
        for slot in t.get("slots") or []:
            if slot.get("enabled") is False:
                findings.append(_finding(
                    "low", f"{slot.get('name')} on {label} is bypassed",
                    f"Slot {slot['slot']} is turned off.",
                    "Remove it or turn it on.", i, "mixer_set_slot",
                    {"track": i, "slot": slot["slot"], "enabled": True}))
        if sources and t.get("is_muted"):
            findings.append(_finding(
                "low", f"{label} is muted",
                f"It mutes {len(sources)} channel(s): " + ", ".join(str(c.get('name')) for c in sources[:5]) + ".",
                "Unmute it if it should be heard.", i, "mixer_mute", {"track": i, "muted": False}))
        if heard and sources and peak <= 0 and not t.get("is_muted") and not any(t2.get("is_solo") for t2 in tracks.values()):
            findings.append(_finding(
                "low", f"No signal on {label}",
                f"{len(sources)} channel(s) feed it but it stayed silent while FL played.",
                "Check that the channels have notes in what played and aren't muted.", i))
        db = t.get("volume_db")
        if isinstance(db, (int, float)) and db > 3.0:
            findings.append(_finding(
                "low", f"Fader of {label} is pushed up",
                f"It sits at {db:+.1f} dB.",
                "Prefer gain at the source and keep faders near 0 dB.", i, "mixer_set_volume_db", {"track": i, "db": 0.0}))

    direct = [c for c in chans if c.get("fx_track") == 0]
    if direct and len(direct) < len(chans):
        names = ", ".join(f"{c['index']} ({c.get('name')})" for c in direct[:8])
        findings.append(_finding(
            "low", "Channels play straight into Master",
            f"{len(direct)} channel(s) have no insert of their own: {names}.",
            "Preview giving each channel a free insert so it can be leveled and processed.",
            tool="mixer_organize", args={"route_master_channels": True, "dry_run": True}))

    inserts = [t for i, t in sorted(tracks.items()) if i and not t.get("is_muted")
               and (fed.get(i) or peaks.get(i) or t.get("slots") or any(b.get("gain_db") for b in (t.get("eq") or []))
                    or t.get("name") not in (None, "", f"Insert {i}"))]
    findings.extend(_eq_findings(inserts))
    for t in ([master] if master else []) + inserts:
        order = _chain_order_finding(t)
        if order:
            findings.append(order)
    findings.extend(_bus_findings(inserts, tracks))

    findings.sort(key=lambda f: SEVERITY_ORDER[f["severity"]])
    levels = [{"track": i, "name": tracks[i].get("name") if i in tracks else None,
               "peak_db": to_db(p), "clipping": p >= CLIP}
              for i, p in sorted(peaks.items(), key=lambda kv: -kv[1]) if p > 0]
    summary = {s: sum(1 for f in findings if f["severity"] == s) for s in SEVERITY_ORDER}
    return {"findings": findings, "summary": summary, "levels": levels,
            "measured": "held peaks over playback" if held is not None
            else ("live peaks" if heard else "no levels: FL wasn't playing")}


def gain_plan(tracks, peaks, target_insert_db=-12.0, target_master_db=-6.0):
    """Post-fader peak matching. Never raise Master. Skip silent or muted tracks."""
    if not all(math.isfinite(x) and x <= 0 for x in (target_insert_db, target_master_db)):
        raise ValueError("Peak targets must be finite dBFS values at or below 0")
    top = 20 * math.log10(math.expm1(2.9974) / math.expm1(2.9974 * 0.8))
    plan = []
    for track in tracks:
        i = track["index"]
        peak, current = peaks.get(i), track.get("volume_db")
        if not peak or peak <= 0 or current is None or not math.isfinite(current) or track.get("is_muted"):
            continue
        measured = 20 * math.log10(peak)
        delta = target_insert_db - measured if i else min(0, target_master_db - measured)
        target = min(top, current + delta)
        if abs(target-current) >= 0.05:
            plan.append({"track": i, "peak_dbfs": measured, "before_db": current, "after_db": target,
                         "adjustment_db": target-current, "clamped": target < current+delta})
    return plan
