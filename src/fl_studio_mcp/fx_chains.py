"""Stock FL mixer chains. Parameter names and display units come from FL 26.1.7."""

from .plugin_database import resolve


def _fx(plugin, mix, **params):
    return {"plugin": plugin, "mix": mix, "params": params}


EQ, LIMITER = "Fruity Parametric EQ 2", "Fruity Limiter"
COMP, CLIP = "Fruity Compressor", "Fruity Soft Clipper"
REVERB, DELAY = "Fruity Reeverb 2", "Fruity Delay 3"
STEREO = "Fruity Stereo Enhancer"


def normalized(value, display):
    """A calibrated position for a switch or a control whose native display lags."""
    return {"value": value, "display": display}


def delay_settings(sync, feedback, wet):
    # Delay 3 quantizes free time (105.7 ms) and synced time (two 16th-note steps).
    return {
        "Tempo sync": normalized(float(sync), "On" if sync else "Off"),
        "Time": normalized(95 / 767, "2:0") if sync else normalized(0.4380704041720991, "105.7 ms"),
        "Feedback level": normalized(feedback / 125, f"{feedback:g}%"),
        "Input wet": normalized(1.0, "100%"),
        "Output wet": normalized(wet / 100, f"{wet:g}%"),
        "Output dry": normalized(1.0, "100%"),
    }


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
        _fx(REVERB, 1, **{"Room size": "65", "Predelay": "18 ms",
                          "Decay time": "1.4 sec", "Dry level": "0%", "Wet level": "100%"})]),
    "kick_punch": ("Clear boxiness, preserve the transient and shave the loudest kick peaks.", [
        _fx(EQ, 1, **{"Band 3 freq": "310 Hz", "Band 3 level": "-3 dB"}),
        _fx(COMP, 0.8, Threshold="-13 dB", Ratio="3.5", Attack="27 ms", Release="65 ms"),
        _fx(CLIP, 1, Threshold="-2.5 dB", **{"Post gain": "100%"})]),
    "snare_crack": ("Bring up stick attack and add a short room around the snare.", [
        _fx(EQ, 1, **{"Band 3 freq": "460 Hz", "Band 3 level": "-2 dB",
                      "Band 6 freq": "3600 Hz", "Band 6 level": "2.5 dB"}),
        _fx(COMP, 0.7, Threshold="-16 dB", Ratio="3", Attack="20 ms", Release="85 ms"),
        _fx(REVERB, 1, **{"Decay time": "0.5 sec", "Predelay": "9 ms", "Room size": "30",
                          "Dry level": "100%", "Wet level": "10%", "Early reflection level": "12%"})]),
    "sub_mono_tight": ("Roll off rumble, control sustained bass peaks and sum the sub to mono.", [
        _fx(EQ, 1, **{"Band 1 type": normalized(3 / 7, "High pass"), "Band 1 freq": "27 Hz"}),
        _fx(COMP, 1, Threshold="-14 dB", Ratio="3", Attack="28 ms", Release="160 ms"),
        _fx(STEREO, 1, **{"Stereo separation": normalized(1.0, "100% merged")})]),
    "synth_wide": ("Make room for bass, then widen stereo synth material without adding phase delay.", [
        _fx(EQ, 1, **{"Band 1 type": normalized(3 / 7, "High pass"), "Band 1 freq": "115 Hz",
                      "Band 3 freq": "340 Hz", "Band 3 level": "-1.5 dB"}),
        _fx(STEREO, 1, **{"Stereo separation": normalized(0.35, "30% separated")})]),
    "vocal_air_delay": ("Add a high shelf and low-level eighth-note echoes behind a vocal.", [
        _fx(EQ, 1, **{"Band 7 freq": "10000 Hz", "Band 7 level": "2 dB"}),
        _fx(DELAY, 1, **delay_settings(True, feedback=20, wet=12))]),
    "master_club": ("Control bus peaks before clipping transients and setting a final sample ceiling.", [
        _fx(COMP, 0.7, Threshold="-9 dB", Ratio="2", Attack="25 ms", Release="110 ms"),
        _fx(CLIP, 1, Threshold="-2.5 dB", **{"Post gain": "100%"}),
        _fx(LIMITER, 1, **{"Limiter ceiling": "-1 dB", "Limiter release time": "100 ms"})]),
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


def write_parameter(client, loc, param, target):
    """Apply one calibrated target and verify its display on a fresh bridge tick."""
    args = {**loc, "param": param}
    if isinstance(target, str):
        written = client.call("plugins.setParamValue", **args, target=target)
        if written.get("ok") is False:
            return {**written, "verified": False}
        actual = client.call("plugins.getParam", **args, target=target)
        return {**written, "readback": actual, "verified": actual.get("verified") is True}
    written = client.call("plugins.setParam", **args, value=target["value"])
    if written.get("ok") is False:
        return {**written, "verified": False}
    display = target["display"]
    # A numeric physical unit (e.g. %) is compared with display precision. Switches,
    # synced subdivisions and direction-labelled values require the exact display.
    numeric = display.endswith((" ms", " Hz", "%")) and display[0].isdigit()
    actual = client.call("plugins.getParam", **args, **({"target": display} if numeric else {}))
    verified = (actual.get("verified") is True if numeric else
                str(actual.get("value_string", "")).casefold() == display.casefold())
    return {**written, "readback": actual, "verified": verified}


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
                result = write_parameter(client, loc, matches[0]["idx"], target)
        except Exception as exc:
            result = {"error": str(exc)}
        results.append({"name": name, "target": target, **result})
    set_slot(track, slot, mix=step["mix"])
    actual = next((s for s in client.call("mixer.fxSlots", track=track)["slots"] if s["slot"] == slot), {})
    wet = actual.get("mix")
    verified = (actual.get("name") == slots[0]["name"] and wet is not None and abs(wet-step["mix"]) < .001)
    return {"ok": verified and all(p.get("verified") for p in results), "plugin": step["plugin"],
            "slot": slot, "slot_verified": verified, "parameters": results, "actual_mix": wet}
