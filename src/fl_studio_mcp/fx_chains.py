"""Stock FL mixer chains. Parameter names and display units come from FL 26.1.7."""

from .plugin_database import resolve


def _fx(plugin, mix, **params):
    return {"plugin": plugin, "mix": mix, "params": params}


EQ, LIMITER = "Fruity Parametric EQ 2", "Fruity Limiter"
COMP, CLIP = "Fruity Compressor", "Fruity Soft Clipper"
CHAINS = {
    "vocal_clean": ("Tame proximity buildup and gently control vocal peaks.", [
        _fx(EQ, 1, **{"Band 1 freq": "110 Hz", "Band 1 level": "-3 dB"}),
        _fx(COMP, 0.75, Threshold="-15 dB", Ratio="2", Attack="18 ms", Release="110 ms")]),
    "drum_bus": ("Blend controlled transients into the dry drum bus.", [
        _fx(COMP, 0.45, Threshold="-14 dB", Ratio="3", Attack="25 ms", Release="85 ms"),
        _fx(CLIP, 0.65, Threshold="-3 dB")]),
    "bass_control": ("Reduce low-mid buildup and even out bass notes.", [
        _fx(EQ, 1, **{"Band 3 freq": "300 Hz", "Band 3 level": "-2 dB"}),
        _fx(COMP, 0.85, Threshold="-16 dB", Ratio="3", Attack="30 ms", Release="150 ms")]),
    "master_gentle": ("Subtle bus compression followed by a sample-peak ceiling.", [
        _fx(COMP, 0.5, Threshold="-8 dB", Ratio="1.5", Attack="35 ms", Release="180 ms"),
        _fx(LIMITER, 1, **{"Limiter ceiling": "-1.2 dB"})]),
    "parallel_reverb": ("A fully wet room for a dedicated send return.", [
        _fx("Fruity Reeverb 2", 1, **{"Room size": "65", "Predelay": "18 ms",
                                        "Decay time": "1.4 sec", "Dry level": "0%", "Wet level": "100%"})]),
}


def plan(chain):
    if chain not in CHAINS:
        raise ValueError(f"Unknown chain {chain!r}. Choose from {', '.join(CHAINS)}")
    steps = []
    for effect in CHAINS[chain][1]:
        step = dict(effect)
        try:
            step["preset"] = str(resolve(step["plugin"], "effect").path)
        except (ValueError, OSError, LookupError) as exc:
            step["error"] = str(exc)
        steps.append(step)
    return steps


def apply_step(client, track, step, load, set_slot):
    if "error" in step:
        return {**step, "ok": False}
    loaded = load(track, step["preset"])
    slots = loaded.get("loaded") or []
    if not loaded.get("ok") or len(slots) != 1:
        return {**step, "ok": False, "load": loaded}
    slot = slots[0]["slot"]
    loc = {"index": track, "slot": slot, "location": "mixer"}
    results = []
    for name, target in step["params"].items():
        try:
            found = client.call("plugins.findParam", **loc, name_contains=name)
            matches = [p for p in found.get("matches", []) if p["name"].casefold() == name.casefold()]
            if len(matches) != 1:
                result = {"error": "No unique parameter with this name"}
            else:
                result = client.call("plugins.setParamValue", **loc, param=matches[0]["idx"], target=target)
        except Exception as exc:
            result = {"error": str(exc)}
        results.append({"name": name, "target": target, **result})
    set_slot(track, slot, mix=step["mix"])
    actual = next((s for s in client.call("mixer.fxSlots", track=track)["slots"] if s["slot"] == slot), {})
    wet = actual.get("mix")
    verified = (actual.get("name") == slots[0]["name"] and wet is not None and abs(wet-step["mix"]) < .001)
    return {"ok": verified and all(p.get("verified") for p in results), "plugin": step["plugin"],
            "slot": slot, "slot_verified": verified, "parameters": results, "actual_mix": wet}
