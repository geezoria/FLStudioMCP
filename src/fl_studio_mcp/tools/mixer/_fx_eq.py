"""Mixer FX slots, track EQ, intents, stock chains, sidechain, sends, and EQ2 mastering."""

from __future__ import annotations

from contextlib import ExitStack
import math
from pathlib import Path
import re
from typing import Annotated, Any, Callable, Literal, Optional

from mcp.server.mcpserver import Context
from pydantic import BeforeValidator, Field

from ... import path_guard
from ._helpers import (
    _get_ears_pro,
    _guard_preset_arg_if_path_like,
    _guard_resolved_preset_path,
    _pkg,
)

# Fruity Parametric EQ 2 band-type switch positions for the shapes the fitter plans with.
_EQ2_SHAPES = {"low_shelf": (5 / 7, "Low shelf"), "peaking": (6 / 7, "Peaking"), "high_shelf": (1.0, "High shelf")}
EQ2_WIDTH_NOTE = (
    "Band widths were left as they are: Fruity Parametric EQ 2 has no verified mapping from the "
    "planned `bw_q` to its width knob. The next bounce measures the real curve either way."
)
_READBACK_NUMBER = re.compile(r"([-+]?\d+(?:[.,]\d+)?)\s*(k)?\s*(hz|db)\b", re.IGNORECASE)


def _reject_bool_band(value: Any) -> Any:
    if isinstance(value, bool):
        raise ValueError("band must be an integer 0, 1, or 2, not bool")
    return value


def _known_eq2_genre_profiles(ears_pro: Any) -> set[str]:
    """Built-in EQ2 mastering genre profile names (resolved lazily without eager heavy imports)."""
    names: set[str] = set()
    for attr in ("GENRE_PROFILES", "PROFILE_NAMES"):
        val = getattr(ears_pro, attr, None)
        if val:
            names.update(str(k).strip().lower() for k in val)
    if not names:
        from ... import mix_converge

        names.update(str(k).strip().lower() for k in getattr(mix_converge, "GENRE_PROFILES", ()))
    return names


def _eq2_limiter_slots(client, track: int) -> dict[str, Any]:
    """The EQ 2 and limiter slots the EQ 2 master fit reads and writes on `track`.

    The last Fruity Limiter on the track, and the last Fruity Parametric EQ 2
    before it (or the last EQ 2 at all when none sits before it).
    """
    ears_pro = _get_ears_pro()

    slots = client.call("mixer.fxSlots", track=track).get("slots") or []

    def named(plugin: str) -> list[int]:
        return [int(s["slot"]) for s in slots
                if s.get("valid") and str(s.get("name") or "").casefold() == plugin.casefold()]

    limiter_slots = named(ears_pro.LIMITER_PLUGIN)
    limiter_slot = limiter_slots[-1] if limiter_slots else None
    eq_slots = named(ears_pro.EQ2_PLUGIN)
    eq_before = [slot for slot in eq_slots if limiter_slot is None or slot < limiter_slot]
    eq_slot = (eq_before or eq_slots)[-1] if eq_slots else None
    return {"eq_slot": eq_slot, "limiter_slot": limiter_slot, "eq_slots": eq_slots, "limiter_slots": limiter_slots}


def _parse_display(text: Any, unit: str) -> float | None:
    """A value in `unit` ('hz' or 'db') from a plugin display string such as '1.2 kHz' or '-3.0 dB'."""
    if not isinstance(text, str):
        return None
    match = _READBACK_NUMBER.search(text)
    if not match or match.group(3).lower() != unit:
        return None
    value = float(match.group(1).replace(",", "."))
    if match.group(2):
        value *= 1000.0
    return value if math.isfinite(value) else None


def _read_eq2_limiter_state(client, track: int) -> dict[str, Any]:
    """Read the live EQ 2 band freqs/levels and the limiter ceiling the master fit would edit.

    Returns `current_bands` (list or None), `current_limiter_ceiling_db` (float or
    None) and a JSON-clean `readback` summary. Display strings that don't parse
    (or a missing plugin) leave the value None, so the planner uses its defaults.
    """
    from ...ears_pro._profiles import _eq2_pages

    pkg = _pkg()
    picked = pkg._eq2_limiter_slots(client, track)
    eq_slot, limiter_slot = picked["eq_slot"], picked["limiter_slot"]
    pages = _eq2_pages(client, track, eq_slot, limiter_slot)

    def displays(slot: int, needle: str, wanted: set[str]) -> dict[str, str | None]:
        if slot in pages:
            return {k: p["value_string"] for k, p in pages[slot].items() if k in wanted}
        loc = {"index": track, "slot": slot, "location": "mixer"}
        found = client.call("plugins.findParam", **loc, name_contains=needle)
        out: dict[str, str | None] = {}
        for match in found.get("matches") or []:
            name = str(match.get("name", ""))
            if name.casefold() in wanted and name.casefold() not in out:
                got = client.call("plugins.getParam", **loc, param=match["idx"])
                out[name.casefold()] = got.get("value_string")
        return out

    bands: list[dict[str, Any]] = []
    if eq_slot is not None:
        wanted = {f"band {b} {k}" for b in range(1, 8) for k in ("freq", "level")}
        shown = displays(eq_slot, "Band", wanted)
        for band in range(1, 8):
            freq = pkg._parse_display(shown.get(f"band {band} freq"), "hz")
            gain = pkg._parse_display(shown.get(f"band {band} level"), "db")
            row: dict[str, Any] = {"band": band}
            if freq is not None and freq > 0:
                row["freq_hz"] = freq
            if gain is not None:
                row["gain_db"] = gain
            if len(row) > 1:
                bands.append(row)
    ceiling = None
    limiter_gain = None
    if limiter_slot is not None:
        shown = displays(limiter_slot, "Limiter ceiling", {"limiter ceiling"})
        ceiling = pkg._parse_display(shown.get("limiter ceiling"), "db")
        gain_shown = displays(limiter_slot, "Gain", {"gain", "limiter gain"})
        limiter_gain = pkg._parse_display(
            gain_shown.get("gain") or gain_shown.get("limiter gain"), "db",
        )
    readback_info: dict[str, Any] = {
        "eq_slot": eq_slot,
        "limiter_slot": limiter_slot,
        "bands_read": len(bands),
        "limiter_ceiling_db": ceiling,
    }
    if limiter_gain is not None:
        readback_info["limiter_gain_db"] = limiter_gain
    return {
        "current_bands": bands or None,
        "current_limiter_ceiling_db": ceiling,
        "current_limiter_gain_db": limiter_gain,
        "readback": readback_info,
    }


def _apply_eq2_limiter_plan(
    client,
    plan: dict[str, Any],
    track: int,
    auto_load: bool,
    load_effect,
    *,
    apply_width: bool = False,
) -> dict[str, Any]:
    """Write one `plan_eq2_limiter_iteration` result to the EQ 2 and limiter on `track`.

    Uses the last Fruity Limiter on the track and the last Fruity Parametric EQ 2 before
    it. Delegates parameter writes (including calibrated `Band N width` when
    `apply_width=True`) to `ears_pro.apply_eq2_plan_live` under a scoped mix checkpoint.
    """
    pkg = _pkg()
    ears_pro = _get_ears_pro()

    picked = pkg._eq2_limiter_slots(client, track)
    eq_slot, limiter_slot = picked["eq_slot"], picked["limiter_slot"]
    eq_slots, limiter_slots = picked["eq_slots"], picked["limiter_slots"]
    eq_edits = plan["eq"].get("edits") or []
    missing = [plugin for plugin, slot in ((ears_pro.EQ2_PLUGIN, eq_slot), (ears_pro.LIMITER_PLUGIN, limiter_slot))
               if slot is None]
    if missing and not auto_load:
        return {"ok": False, "applied": False, "applied_edits": [],
                "error": f"{' and '.join(missing)} not found on mixer track {track}",
                "hint": "Pass auto_load_plugins=True, or load them with mixer_load_effect (the EQ before the limiter)."}

    def order_error(eq_at: int, lim_at: int) -> dict[str, Any]:
        return {"ok": False, "applied_edits": [],
                "targets": {"eq": {"plugin": ears_pro.EQ2_PLUGIN, "slot": eq_at},
                            "limiter": {"plugin": ears_pro.LIMITER_PLUGIN, "slot": lim_at}},
                "error": (f"{ears_pro.EQ2_PLUGIN} (slot {eq_at}) sits after {ears_pro.LIMITER_PLUGIN} "
                          f"(slot {lim_at}) on mixer track {track}; EQ edits there would bypass the ceiling, "
                          "so nothing was written"),
                "hint": (f"Move {ears_pro.EQ2_PLUGIN} to a slot before {ears_pro.LIMITER_PLUGIN} in FL's mixer "
                         "(or load a new EQ 2 into an earlier slot), then call again.")}

    if eq_edits and not missing and eq_slot > limiter_slot:
        return {**order_error(eq_slot, limiter_slot), "applied": False}

    checkpoint = pkg.mix_session.automatic_name("pre-eq2-master")
    pkg.mix_session.save(checkpoint, include_plugin_params=True, track_indices=[track])
    restore_hint = f"mix_checkpoint_restore('{checkpoint}')"
    out: dict[str, Any] = {"checkpoint": checkpoint, "undo_hint": restore_hint}
    loaded: list[str] = []
    edits: list[dict[str, Any]] = []

    def applied_any() -> bool:
        return any(row.get("verified") for row in edits) or bool(loaded)

    try:
        client.call("project.saveUndo", name="fLMCP EQ2 master fit")
        for plugin in missing:  # the EQ first, so it lands before a limiter loaded with it
            got = load_effect(track, plugin)
            new = got.get("loaded") or []
            if not got.get("ok") or len(new) != 1:
                return {**out, "ok": False, "applied": bool(loaded), "applied_edits": [],
                        "error": f"Could not load {plugin} on mixer track {track}", "load": got,
                        "hint": f"Restore with {restore_hint} to remove anything loaded so far."}
            loaded.append(plugin)
            if plugin == ears_pro.EQ2_PLUGIN:
                eq_slot = int(new[0]["slot"])
            else:
                limiter_slot = int(new[0]["slot"])

        if eq_edits and eq_slot > limiter_slot:
            # A freshly loaded EQ 2 landed in the next free slot, after the existing limiter.
            fail = order_error(eq_slot, limiter_slot)
            fail["hint"] += f" Or restore with {restore_hint} to remove the loaded plugin."
            return {**out, **fail, "applied": bool(loaded), "loaded": list(loaded)}

        warnings: list[str] = []
        if len(eq_slots) > 1 or len(limiter_slots) > 1:
            warnings.append(
                f"Several instances found (EQ 2 slots {eq_slots}, limiter slots {limiter_slots}): "
                f"edited EQ slot {eq_slot} and limiter slot {limiter_slot}."
            )

        live_res = ears_pro.apply_eq2_plan_live(
            client,
            plan,
            track=track,
            eq_slot=eq_slot,
            limiter_slot=limiter_slot,
            apply_width=apply_width,
            apply_limiter=True,
            auto_load_plugins=False,
            save_undo=False,
        )
        edits = list(live_res.get("applied_edits") or [])
        if eq_edits and not apply_width:
            warnings.append(pkg.EQ2_WIDTH_NOTE)
        elif not eq_edits and eq_slot > limiter_slot:
            warnings.append(
                f"The EQ (slot {eq_slot}) sits after the limiter (slot {limiter_slot}); it was not edited, "
                "but move it before the limiter before applying EQ changes."
            )
    except Exception as exc:  # noqa: BLE001 - keep the checkpoint in the answer whatever failed after it
        return {**out, "ok": False, "applied": applied_any(), "applied_edits": edits,
                "error": f"{type(exc).__name__}: {exc}",
                "hint": f"The step stopped part-way; restore with {restore_hint}."}

    failed = [row for row in edits if not row.get("verified")]
    out.update({
        "ok": not failed,
        "applied": applied_any(),
        "master_track": track,
        "targets": {"eq": {"plugin": ears_pro.EQ2_PLUGIN, "slot": eq_slot, "loaded": ears_pro.EQ2_PLUGIN in loaded},
                    "limiter": {"plugin": ears_pro.LIMITER_PLUGIN, "slot": limiter_slot,
                                "loaded": ears_pro.LIMITER_PLUGIN in loaded}},
        "applied_edits": edits,
        "width_applied": bool(apply_width and eq_edits),
    })
    if failed:
        out["error"] = f"{len(failed)} of {len(edits)} parameter writes were not verified"
        out["hint"] = f"See `applied_edits`; restore with {restore_hint}."
    if warnings:
        out["warnings"] = warnings
    return out


def register(tools: Any, *, refs: dict[str, Callable[..., Any]] | None = None) -> None:
    @tools.read("List Mixer FX Slots")
    def mixer_fx_slots(
        track: Annotated[
            int,
            Field(description="Mixer track index (0 = Master, 1..N = insert tracks)."),
        ],
    ) -> dict[str, Any]:
        """List all allocated 0-based FX slots on a Mixer track with plugin names, IDs, enable switches, and wet/dry mix.

        Returns each track's current slot capacity (10 on older FL Studio, dynamically up to
        25 per track on FL Studio 2026.2+). Prefer this over `plugin_list_mixer_track` when
        you need per-slot `enabled` (bypass), `mix` (0..1 dry/wet), and the track-wide
        `slots_enabled` master FX switch; empty slots have `plugin_id=-1`. Pair with
        `mixer_set_slot` or `mixer_load_effect`.
        """
        return _pkg().get_client().call("mixer.fxSlots", track=track)

    @tools.write("Set Mixer FX Slot", idempotent=True)
    def mixer_set_slot(
        track: Annotated[
            int,
            Field(description="Mixer track index (0 = Master, 1..N = insert tracks)."),
        ],
        slot: Annotated[
            int,
            Field(description="0-based FX slot index within the track's current capacity (inspect loaded slots with `mixer_fx_slots`)."),
        ],
        enabled: Annotated[
            Optional[bool],
            Field(description="True to enable the FX slot, False to bypass it, or None/omit to leave unchanged."),
        ] = None,
        mix: Annotated[
            Optional[float],
            Field(description="Wet/dry Mix knob from 0.0 (fully dry) to 1.0 (fully wet), or None/omit to leave unchanged."),
        ] = None,
    ) -> dict[str, Any]:
        """Enable/bypass a single loaded Mixer FX slot (0-based) and/or set its wet/dry Mix knob (0.0..1.0).

        Use `mixer_set_slots_enabled` to bypass all FX slots on a track at once, or
        `plugin_set_param_value` to tune parameters inside the loaded effect. Reports the
        requested slot state (FL's mix readback lags within the same callback); raises on
        invalid `track` or `slot`.
        """
        return _pkg().get_client().call("mixer.setSlot", track=track, slot=slot, enabled=enabled, mix=mix)

    @tools.write("Enable or Bypass All FX Slots", idempotent=True)
    def mixer_set_slots_enabled(
        track: Annotated[
            int,
            Field(description="Mixer track index (0 = Master, 1..N = insert tracks)."),
        ],
        enabled: Annotated[
            bool,
            Field(description="True to enable the track's entire FX rack, False to bypass all FX slots on the track at once."),
        ] = True,
    ) -> dict[str, Any]:
        """Switch a Mixer track's master FX bypass button on (`enabled=True`) or off (`enabled=False`).

        Use for quick A/B comparison of a track's full FX chain; use `mixer_set_slot` to
        bypass only one individual 0-based slot. Raises a tool error if `track` is invalid.
        """
        return _pkg().get_client().call("mixer.setSlotsEnabled", track=track, enabled=enabled)

    @tools.write("Load Effect into Mixer Track")
    def mixer_load_effect(
        track: Annotated[
            int,
            Field(description="Destination Mixer track index (0 = Master, 1..N = insert tracks)."),
        ],
        plugin: Annotated[
            str,
            Field(description="Effect name from FL's Plugin database (discover via `plugin_search`, e.g. 'Fruity Reeverb 2', 'Fruity Limiter', or a scanned VST) or absolute path to an `.fst` preset."),
        ],
        preset: Annotated[
            str | None,
            Field(description="Optional user or factory `.fst` preset name (discover via `plugin_search_presets`, e.g. 'Cathedral' for `Fruity Reeverb 2`) or full `.fst` path to load instead of the blank init plugin."),
        ] = None,
    ) -> dict[str, Any]:
        """Load an effect plugin or named `.fst` preset into the next free 0-based FX slot of a Mixer track.

        Use `plugin_search(kind='effect')` for blank plugin init presets, `plugin_search_presets`
        to discover user and factory effect presets (loaded directly when `preset` is provided),
        or `mixer_apply_chain` for a curated multi-effect stock chain with checkpoints.
        Returns the 0-based slot index it landed in so you can tune it via
        `plugin_set_param_value(..., location='mixer')`; fails if all allocated FX slots on
        the track are full or the preset cannot be resolved. For instruments, use
        `channel_load_instrument`.
        """
        from ... import paths
        from ...plugin_database import resolve, resolve_preset

        pkg = _pkg()
        plugin = _guard_preset_arg_if_path_like(plugin, purpose="effect plugin") or ""
        preset = _guard_preset_arg_if_path_like(preset, purpose="effect preset")
        if preset:
            preset_entry = resolve_preset(preset, plugin=plugin or None, kind="effect")
            entry_path = preset_entry.path
            entry_name = preset_entry.plugin or plugin or preset_entry.name
            preset_meta = preset_entry.as_dict()
        else:
            entry = resolve(plugin, "effect")
            entry_path = entry.path
            entry_name = entry.name
            preset_meta = None
        _guard_resolved_preset_path(entry_path, purpose="effect preset" if preset else "effect plugin")
        install = paths.fl_install_dir()
        client = pkg.get_client()
        fl_dir = str(install) if install else None
        result = client.call("mixer.loadEffect", track=track, preset=str(entry_path), fl_dir=fl_dir)
        if result.get("other_drive"):
            staged = pkg._stage_preset(entry_path, str(result.get("data_system") or ""))
            if staged is not None:
                result = client.call("mixer.loadEffect", track=track, preset=str(staged), fl_dir=fl_dir)
        result.pop("other_drive", None)
        result.pop("data_system", None)
        result["plugin"] = entry_name
        if preset_meta is not None:
            result["preset"] = preset_meta
        return result

    @tools.read("Read Mixer EQ")
    def mixer_get_eq(
        track: Annotated[
            int,
            Field(description="Mixer track index (0 = Master, 1..N = insert tracks)."),
        ],
    ) -> dict[str, Any]:
        """Read all three built-in Mixer track EQ bands (0 = low, 1 = mid, 2 = high) in normalized and real units (dB, Hz).

        Returns `gain`, `frequency`, `bandwidth` (normalized) plus `gain_db` (dB) and
        `freq_hz` (Hz) for each band. Pair with `mixer_set_eq_band` to adjust track EQ, or
        use `plugin_params` to inspect a loaded parametric EQ plugin. Raises on invalid `track`.
        """
        return _pkg().get_client().call("mixer.getEQ", track=track)

    @tools.write("Set Mixer EQ Band", idempotent=True)
    def mixer_set_eq_band(
        track: Annotated[
            int,
            Field(description="Mixer track index (0 = Master, 1..N = insert tracks)."),
        ],
        band: Annotated[
            int,
            BeforeValidator(_reject_bool_band),
            Field(ge=0, le=2, description="Built-in Mixer EQ band index: 0 = Low shelf, 1 = Mid peaking, 2 = High shelf."),
        ],
        gain: Annotated[
            float | None,
            Field(description="Optional legacy normalized gain passed directly to FL (0.5 = 0 dB flat). Prefer `gain_db`."),
        ] = None,
        frequency: Annotated[
            float | None,
            Field(description="Optional normalized frequency (0.0..1.0). Prefer `freq_hz`."),
        ] = None,
        gain_db: Annotated[
            float | None,
            Field(description="Target band gain in decibels (-18.0..+18.0 dB, 0.0 = flat). Preferred over `gain`."),
        ] = None,
        freq_hz: Annotated[
            float | None,
            Field(description="Target band center/corner frequency in Hertz (10..16000 Hz). Preferred over `frequency`."),
        ] = None,
        bandwidth: Annotated[
            float | None,
            Field(description="Optional normalized band width / Q (0.0..1.0); omit to keep current width."),
        ] = None,
    ) -> dict[str, Any]:
        """Adjust one band (0 = low, 1 = mid, 2 = high) of a Mixer track's built-in 3-band EQ in real or normalized units.

        Prefer `gain_db` (-18..+18 dB) and `freq_hz` (10..16000 Hz) over raw normalized
        `gain`/`frequency`; omit any field to keep its current value. Returns both normalized
        and real-unit readback; for surgical multi-band filtering, load `Fruity Parametric EQ 2`
        via `mixer_load_effect`.
        """
        if isinstance(band, bool):
            raise ValueError("band must be an integer 0, 1, or 2, not bool")
        if not isinstance(band, int) or not 0 <= band <= 2:
            raise ValueError(f"band must be an integer between 0 and 2 (0=low, 1=mid, 2=high), got {band!r}")
        client = _pkg().get_client()
        result = client.call(
            "mixer.setEQBand",
            track=track,
            band=band,
            gain=gain,
            frequency=frequency,
            gain_db=gain_db,
            freq_hz=freq_hz,
            bandwidth=bandwidth,
        )
        if isinstance(result, dict) and result.get("ok") is False:
            return result
        # FL Studio 26.2+ lags mixer EQ getter readbacks until the callback ends (just like
        # mixer.setVolumeDb); follow up with mixer.getEQ so callers receive the applied state.
        if any(v is not None for v in (gain, frequency, gain_db, freq_hz, bandwidth)):
            fresh = client.call("mixer.getEQ", track=track)
            if isinstance(fresh, dict) and isinstance(fresh.get("bands"), list):
                return fresh
        return result

    @tools.read("List Musical FX Intents")
    def mixer_list_intents() -> dict[str, Any]:
        """List calibrated EQ, dynamics, reverb, and delay intents with stock plugin targets and metering support.

        Use `mixer_apply_intent` to resolve one intent against the effects on a Mixer track.
        Use `mixer_list_chains` to discover multi-plugin recipes. The catalog is available with FL Studio closed.
        """
        return {"intents": _pkg().fx_intents.describe()}

    @tools.write("Apply Musical FX Intent", destructive=True)
    def mixer_apply_intent(
        track: Annotated[int, Field(description="Destination Mixer track index. Track 0 is Master.")],
        intent: Annotated[str, Field(description="Recipe name from mixer_list_intents, such as de_mud or compress_vocal.")],
        amount: Annotated[float, Field(description="Intensity multiplier clamped to 0.25–2.0. Default 1.0 uses the calibrated recipe.")] = 1.0,
        slot: Annotated[int | None, Field(description="Specific 0-based FX slot within the track's current capacity (see `mixer_fx_slots`). Omit to find a compatible loaded effect automatically.")] = None,
        freq_hz: Annotated[float | None, Field(description="Override an EQ intent's cutoff or center frequency in Hertz (20–16000).")] = None,
        auto_load: Annotated[bool, Field(description="Plan or load the recommended stock plugin into the first free slot when needed.")] = False,
        measure_seconds: Annotated[float, Field(description="For dynamics, sample the mixer track-output peak over 1–120 seconds of playback. Zero uses preset targets unless bars are supplied.")] = 0.0,
        start_bar: Annotated[float | None, Field(description="Optional 1-based inclusive Playlist bar for dynamics metering. Uses 8 seconds by default.")] = None,
        end_bar: Annotated[float | None, Field(description="Optional 1-based exclusive Playlist bar for dynamics metering. Must exceed start_bar.")] = None,
        dry_run: Annotated[bool, Field(description="Preview exact targets without editing the FX by default. Set False to checkpoint and apply.")] = True,
    ) -> dict[str, Any]:
        """Preview or apply one calibrated musical treatment to a Mixer insert or Master.

        Use `mixer_list_intents` to compare recipes and `mixer_apply_chain` to add multiple effects.
        Metering temporarily auditions playback and uses a track-output peak estimate to derive a
        dynamics threshold. Downstream effects and fader gain can change the reading relative to the slot input.
        Applying saves a checkpoint and verifies the parameters and slot state. A silent meter, incompatible
        plugin or bypassed rack can prevent applying. EQ can fall back to the built-in three-band EQ.
        """
        pkg = _pkg()
        values, amount, threshold = pkg.fx_intents.settings(intent, amount, freq_hz, None)
        if not math.isfinite(measure_seconds) or measure_seconds < 0:
            raise ValueError("measure_seconds must be finite and at least zero")
        measure = measure_seconds > 0 or start_bar is not None or end_bar is not None
        if measure and threshold is None:
            raise ValueError("Peak metering is available for dynamics intents")
        client = pkg.get_client()
        plan = pkg.fx_intents.resolve_target(client, track, intent, values, slot, auto_load)
        response = {"track": track, "intent": intent, "amount": amount, "dry_run": dry_run,
                    "measured_peak_db": None, "threshold": threshold, "plan": plan}
        if "error" in plan:
            return {**response, "ok": False, "error": plan["error"]}
        if measure:
            with pkg._section(start_bar, end_bar) as (section, _), ExitStack() as cleanup:
                if not section:
                    status = client.call("transport.status")
                    if status.get("is_recording"):
                        raise ValueError("Stop recording before measuring peaks")
                    if not status.get("is_playing"):
                        cleanup.callback(client.call, "transport.setPosition", unit="ticks", position=status["position_ticks"])
                held, _names, samples, _started = pkg._watch_peaks(measure_seconds or 8.0, True)
            peak = held.get(track, 0)
            measured = pkg.mix_doctor.to_db(peak) if math.isfinite(peak) else None
            response.update({"section": section, "samples": samples, "measured_peak_db": measured,
                             "measurement": "track-output peak estimate from the FL mixer meter",
                             "threshold": None})
            if measured is None:
                return {**response, "ok": False, "plan": None, "error": "No signal measured on this track"}
            values, _, threshold = pkg.fx_intents.settings(intent, amount, freq_hz, measured)
            plan = pkg.fx_intents.resolve_target(client, track, intent, values, slot, auto_load)
            response.update({"plan": plan, "threshold": threshold})
            if "error" in plan:
                return {**response, "ok": False, "error": plan["error"]}
        if dry_run:
            return {**response, "ok": True}
        checkpoint = pkg.mix_session.automatic_name("pre-intent")
        pkg.mix_session.save(checkpoint, include_plugin_params=(plan["target"] != "track_eq"), track_indices=[track])
        try:
            client.call("project.saveUndo", name=f"fLMCP {intent}")
            result = pkg.fx_intents.apply(client, track, intent, plan, values, mixer_load_effect, mixer_set_slot)
        except Exception as exc:
            result = {"ok": False, "error": str(exc)}
        return {**response, "checkpoint": checkpoint, **result}

    @tools.read("List Stock FX Chains")
    def mixer_list_chains() -> dict[str, Any]:
        """List built-in FL Studio stock FX chain recipes (names, purposes, plugins, slot mix, and real-unit targets).

        Call this before `mixer_apply_chain` to choose an appropriate chain name (such as
        vocal, drum bus, bass, or master limiter chains). Runs locally without calling FL Studio.
        """
        return {"chains": {name: {"description": desc, "effects": fx}
                           for name, (desc, fx) in _pkg().fx_chains.CHAINS.items()}}

    @tools.write("Apply Stock FX Chain", destructive=True)
    def mixer_apply_chain(
        track: Annotated[
            int,
            Field(description="Destination Mixer track index (0 = Master, 1..N = insert tracks)."),
        ],
        chain: Annotated[
            str,
            Field(description="Built-in stock FX chain name from `mixer_list_chains`."),
        ],
        dry_run: Annotated[
            bool,
            Field(description="If True (default), return the planned stock `.fst` plugins, slot mix, and parameter targets without editing FL; set False to save a checkpoint and apply."),
        ] = True,
    ) -> dict[str, Any]:
        """Preview or apply a curated multi-plugin FL Studio stock FX chain onto a Mixer track with verified settings.

        Preview with `dry_run=True` (default) first; applying (`dry_run=False`) saves an
        automatic `pre-chain` mix checkpoint, appends each plugin via `mixer_load_effect`,
        sets wet/dry mix and real-unit parameters, and reports per-step verification. Use
        `mixer_load_effect` instead to load a single custom or third-party VST plugin.
        """
        pkg = _pkg()
        plan = pkg.fx_chains.plan(chain)
        if dry_run:
            return {"ok": all("error" not in s for s in plan), "dry_run": True, "track": track, "plan": plan}
        client = pkg.get_client()
        client.call("mixer.fxSlots", track=track)
        name = pkg.mix_session.automatic_name("pre-chain")
        pkg.mix_session.save(name, track_indices=[track])
        results = []
        for step in plan:
            try:
                results.append(pkg.fx_chains.apply_step(client, track, step, mixer_load_effect, mixer_set_slot))
            except Exception as exc:
                results.append({"plugin": step["plugin"], "ok": False, "error": str(exc)})
        return {"ok": all(s["ok"] for s in results), "checkpoint": name, "steps": results}

    @tools.write("Setup Sidechain Compression", destructive=True)
    def mixer_setup_sidechain(
        source_track: Annotated[
            int,
            Field(description="1-based trigger Mixer insert track index (e.g. Kick; cannot be Master 0)."),
        ],
        target_track: Annotated[
            int,
            Field(description="0-based destination Mixer track index to duck (e.g. Bass or Pad insert; must differ from `source_track`)."),
        ],
        style: Annotated[
            Literal["gentle", "duck", "pump"],
            Field(description="Sidechain response preset: 'gentle' (transparent 2.5:1), 'duck' (tight 4.5:1 default), or 'pump' (heavy 8:1 EDM pumping)."),
        ] = "duck",
        amount: Annotated[
            float,
            Field(description="Intensity multiplier clamped to 0.25–2.0 scaling threshold margin and ratio (default 1.0)."),
        ] = 1.0,
        slot: Annotated[
            int | None,
            Field(description="Optional 0-based FX slot on `target_track` containing an existing compressor/limiter; omit to reuse Fruity Limiter or auto-load one."),
        ] = None,
        auto_load: Annotated[
            bool,
            Field(description="If True (default), load `Fruity Limiter` into the first free slot on `target_track` when none is present."),
        ] = True,
        measure_seconds: Annotated[
            float,
            Field(description="Optional playback duration (1–60 s) to measure `source_track` peak and derive the compressor threshold automatically; 0 uses preset threshold."),
        ] = 0.0,
        start_bar: Annotated[
            float | None,
            Field(description="Optional 1-based inclusive Playlist start bar when metering `source_track`."),
        ] = None,
        end_bar: Annotated[
            float | None,
            Field(description="Optional 1-based exclusive Playlist end bar when metering `source_track`."),
        ] = None,
        dry_run: Annotated[
            bool,
            Field(description="If True (default), return the planned silent send route and compressor settings without modifying FL Studio; set False to save a scoped checkpoint and apply."),
        ] = True,
    ) -> dict[str, Any]:
        """Route a silent (0%) sidechain send from `source_track` to `target_track` and configure sidechain compression with a scoped rollback checkpoint.

        Replaces a multi-step manual workflow (`mixer_route` + `mixer_set_send_level(0.0)` +
        loading `Fruity Limiter` + tuning threshold/ratio/attack/release). Preview with
        `dry_run=True` first. Reports `sidechain_input_bound` honestly if the plugin requires a
        one-click sidechain selector assignment inside FL Studio's UI.
        """
        pkg = _pkg()
        if not math.isfinite(measure_seconds) or measure_seconds < 0 or measure_seconds > 60:
            raise ValueError("measure_seconds must be finite and between 0 and 60")
        client = pkg.get_client()
        source_peak_db: float | None = None
        if measure_seconds > 0 or start_bar is not None or end_bar is not None:
            with pkg._section(start_bar, end_bar):
                held, _, _, _ = pkg._watch_peaks(measure_seconds or 4.0, True)
            peak = held.get(source_track, 0.0)
            source_peak_db = pkg.mix_doctor.to_db(peak) if peak > 0 else None
        plan = pkg.mix_macros.plan_sidechain(
            client, source_track, target_track,
            style=style, amount=amount, slot=slot, auto_load=auto_load,
            source_peak_db=source_peak_db,
        )
        if not plan.get("ok") or dry_run:
            return {**plan, "dry_run": dry_run, "source_peak_db": source_peak_db}
        checkpoint = pkg.mix_session.automatic_name("pre-sidechain")
        pkg.mix_session.save(checkpoint, track_indices=[source_track, target_track])
        try:
            client.call("project.saveUndo", name=f"fLMCP sidechain {source_track}->{target_track}")
            applied = pkg.mix_macros.apply_sidechain(client, plan, mixer_load_effect, mixer_set_slot)
            return {**applied, "dry_run": False, "checkpoint": checkpoint, "source_peak_db": source_peak_db, "plan": plan}
        except Exception as exc:
            return {"ok": False, "dry_run": False, "checkpoint": checkpoint, "error": str(exc), "plan": plan}

    @tools.write("Setup Parallel FX Send Return", destructive=True)
    def mixer_setup_send(
        source_tracks: Annotated[
            list[int],
            Field(description="List of 1-based Mixer insert track indices to feed into the parallel FX return track."),
        ],
        return_track: Annotated[
            int | None,
            Field(description="Optional 1-based destination Mixer insert index for the return bus; omit/None to auto-pick the first unused uncustomized insert."),
        ] = None,
        effect: Annotated[
            str,
            Field(description="Built-in return recipe ('reverb_return' default, 'delay_return') or any effect name from FL's Plugin database."),
        ] = "reverb_return",
        preset: Annotated[
            str | None,
            Field(description="Optional user or factory `.fst` preset name (see `plugin_search_presets`) to load on the return track instead of the default recipe."),
        ] = None,
        send_level: Annotated[
            float,
            Field(description="Normalized send level from each source track to the return track (0.0..1.0, default 0.25)."),
        ] = 0.25,
        name: Annotated[
            str | None,
            Field(description="Optional label for the return track (defaults to 'Reverb Send', 'Delay Send', or '<effect> Send')."),
        ] = None,
        color: Annotated[
            str | None,
            Field(description="Optional named color (e.g. 'cyan', 'teal') or '#RRGGBB' hex for the return track."),
        ] = None,
        dry_run: Annotated[
            bool,
            Field(description="If True (default), preview the allocated return track, sends, and effect without modifying FL; set False to save a scoped checkpoint and apply."),
        ] = True,
    ) -> dict[str, Any]:
        """Create and wire a parallel FX send/return bus (e.g. shared 100%-wet reverb or synced delay) for one or more Mixer inserts in a single step.

        Allocates an unused insert when `return_track` is omitted, names and colors it, connects
        every track in `source_tracks` at `send_level`, loads the 100%-wet effect (or named `.fst`
        preset), and saves a scoped rollback checkpoint when `dry_run=False`.
        """
        pkg = _pkg()
        effect = _guard_preset_arg_if_path_like(effect, purpose="send effect") or ""
        preset = _guard_preset_arg_if_path_like(preset, purpose="send effect preset")
        client = pkg.get_client()
        plan = pkg.mix_macros.plan_send(
            client, source_tracks,
            return_track=return_track, effect=effect, preset=preset,
            send_level=send_level, name=name, color=color,
        )
        if plan.get("ok") and isinstance(plan.get("effect"), dict) and plan["effect"].get("preset"):
            _guard_resolved_preset_path(plan["effect"]["preset"], purpose="send effect preset")
        if not plan.get("ok") or dry_run:
            return {**plan, "dry_run": dry_run}
        checkpoint = pkg.mix_session.automatic_name("pre-send")
        pkg.mix_session.save(checkpoint, track_indices=[*plan["source_tracks"], plan["return_track"]])
        try:
            client.call("project.saveUndo", name=f"fLMCP send {plan['return_name']}")
            applied = pkg.mix_macros.apply_send(client, plan, mixer_load_effect, mixer_set_slot)
            return {**applied, "dry_run": False, "checkpoint": checkpoint, "plan": plan}
        except Exception as exc:
            return {"ok": False, "dry_run": False, "checkpoint": checkpoint, "error": str(exc), "plan": plan}

    @tools.write("Fit & Apply 7-Band EQ2 & Limiter", destructive=True, idempotent=False)
    def mixer_fit_eq2_master(
        audio_path: Annotated[
            str,
            Field(description="Path to the current master bounce (WAV/FLAC), e.g. from `project_render`. Re-render and call again after applying each plan."),
        ],
        target: Annotated[
            str | dict[str, Any],
            Field(description="Tonal target: a genre profile name ('modern_trap', 'dnb', 'streaming_pop', 'house_club', 'lofi_chill', 'hiphop_boom_bap', 'rock_master'), a reference WAV path, or a dict with `bands_relative_db`."),
        ],
        max_step_db: Annotated[
            float,
            Field(description="Largest gain or ceiling change per iteration in dB (default 2.5); keeps each closed-loop step gentle."),
        ] = 2.5,
        ceiling_dbtp: Annotated[
            float,
            Field(description="Target true-peak ceiling for the limiter in dBTP (-6.0..0.0, default -1.0)."),
        ] = -1.0,
        owned_eq_tag: Annotated[
            str,
            Field(description="Name of the Fruity Parametric EQ 2 instance fLMCP owns on the master (default 'fLMCP EQ2'); the plan only targets this instance."),
        ] = "fLMCP EQ2",
        owned_limiter_tag: Annotated[
            str,
            Field(description="Name of the Fruity Limiter instance fLMCP owns after the EQ (default 'fLMCP Limiter')."),
        ] = "fLMCP Limiter",
        current_bands: Annotated[
            list[dict[str, Any]] | None,
            Field(description="Optional current 7-band Parametric EQ 2 settings from the previous iteration (list of `{band, freq_hz, gain_db, bw_q}`) so incremental step limits and convergence know the existing curve."),
        ] = None,
        current_limiter_ceiling_db: Annotated[
            float | None,
            Field(description="Optional current Fruity Limiter ceiling in dB (e.g. from the previous iteration's `limiter.ceiling_db`; defaults to 0.0 dB) so convergence detects when the ceiling is already settled."),
        ] = None,
        current_limiter_gain_db: Annotated[
            float | None,
            Field(description="Optional current Fruity Limiter input `Gain` drive in dB (defaults to live readback when `apply=True`, else 0.0 dB) so closed-loop loudness convergence knows existing drive."),
        ] = None,
        target_lufs: Annotated[
            float | None,
            Field(description="Optional integrated loudness override in LUFS (-30.0..-3.0); omit/None to inherit the reference WAV's actual `integrated_lufs` or the genre profile's target LUFS."),
        ] = None,
        apply: Annotated[
            bool,
            Field(description="If False (default), only plan: offline, no FL edits. If True, save a mix checkpoint and write the plan to the Fruity Parametric EQ 2 and Fruity Limiter on `master_track`."),
        ] = False,
        master_track: Annotated[
            int,
            Field(description="Mixer track that carries the mastering EQ 2 and limiter when `apply=True` (0 = Master, the default; 1..N = insert tracks)."),
        ] = 0,
        auto_load_plugins: Annotated[
            bool,
            Field(description="With `apply=True`: if True, load a missing Fruity Parametric EQ 2 or Fruity Limiter into the track's next free FX slot; if False (default), report the missing plugin and change nothing."),
        ] = False,
        apply_width: Annotated[
            bool,
            Field(description="With `apply=True`: if True (default), also write calibrated `Band N width` (Q) targets safely clamped to PEQ2's safe range; pass False to preserve legacy 3-param-per-band behavior."),
        ] = True,
        max_iterations: Annotated[
            int,
            Field(description="With `apply=True`: 1 (default) applies one single-step plan from `audio_path`; 2..8 runs closed-loop multi-iteration live convergence (`ears_pro.converge_eq2_master`) with automatic best-checkpoint rollback and before/after A/B audio."),
        ] = 1,
        seconds: Annotated[
            float,
            Field(description="Live loopback re-capture duration in seconds used between steps when `apply=True` and `max_iterations > 1` (0.5..30.0, default 4.0)."),
        ] = 4.0,
        strict_fl_only: Annotated[
            bool,
            Field(description="When `apply=True` and `max_iterations > 1`, require process-isolated FL-only live audio capture (default False)."),
        ] = False,
        ctx: Context | None = None,
    ) -> dict[str, Any]:
        """Plan, and optionally apply, closed-loop 7-band Fruity Parametric EQ 2 + Fruity Limiter mastering toward a genre or reference curve.

        With `apply=False` (default) this is an offline plan with no FL edits: apply `eq.edits`
        and `limiter.ceiling_db` yourself, or call again with `apply=True`. Applying saves a
        `pre-eq2-master-...` mix checkpoint of `master_track`, then writes each edited band's
        type, frequency (Hz), level (dB), and (when `apply_width=True`) calibrated `Band N width`
        on the last Parametric EQ 2 before the track's last Fruity Limiter, plus the limiter's
        ceiling (dB). Pass `max_iterations > 1` with `apply=True` to run multi-step live
        re-measurement convergence with automatic rollback and Session Console A/B audio.
        Loudness is LUFS. Needs the `[audio]` extra.
        """
        pkg = _pkg()
        audio_path = str(path_guard.guard_path(audio_path, mode="read", purpose="master audio", allow_missing=True))
        if isinstance(target, str):
            known_profiles = _known_eq2_genre_profiles(_get_ears_pro())
            if (
                "\x00" in target
                or any(ord(ch) < 0x20 for ch in target)
                or not target.strip()
                or target.strip().lower() not in known_profiles
            ):
                target = str(
                    path_guard.guard_path(
                        target, mode="read", purpose="target reference audio", allow_missing=True,
                    )
                )
        missing = pkg._audio_deps_error()
        if missing:
            return missing
        if isinstance(max_iterations, bool) or not 1 <= max_iterations <= 8:
            raise ValueError("max_iterations must be an integer between 1 and 8")
        ears_pro = _get_ears_pro()

        client = None
        live: dict[str, Any] | None = None
        if apply:
            if isinstance(master_track, bool) or master_track < 0:
                raise ValueError("master_track must be a mixer track index >= 0 (0 = Master)")
            client = pkg.get_client()

            if max_iterations > 1:
                if not math.isfinite(seconds) or not 0.5 <= seconds <= 30.0:
                    raise ValueError("seconds must be finite and between 0.5 and 30.0")
                forwarder = pkg.mcp_ux.make_progress_forwarder(ctx)
                step_counter = {"n": 0}
                step_previews: dict[int, Path] = {}
                step_loudness: dict[int, dict[str, Any]] = {}
                before_preview = pkg._retain_audio_preview(audio_path, "eq2-before")
                try:
                    from ... import loudness

                    step_loudness[0] = loudness.report(str(audio_path))
                except Exception:
                    pass

                def _capture_step() -> str | dict[str, Any]:
                    idx = step_counter["n"]
                    step_counter["n"] += 1
                    if idx == 0:
                        if forwarder is not None:
                            forwarder(0.1, "Analyzing baseline master bounce")
                        return audio_path
                    if forwarder is not None:
                        forwarder(
                            min(0.9, 0.15 + 0.75 * (idx / max_iterations)),
                            f"EQ2 convergence iteration {idx}/{max_iterations}: capturing live mix",
                        )
                    cap, _, _ = pkg._capture_live_section(
                        client, seconds, strict_fl_only=strict_fl_only,
                    )
                    if cap.get("path"):
                        prev = pkg._retain_audio_preview(cap["path"], f"eq2-iter-{idx}")
                        if prev is not None:
                            step_previews[idx] = prev
                        try:
                            from ... import loudness

                            step_loudness[idx] = loudness.report(str(cap["path"]))
                        except Exception:
                            pass
                    return cap

                try:
                    conv = ears_pro.converge_eq2_master(
                        client,
                        _capture_step,
                        target,
                        max_iterations=max_iterations,
                        master_track=master_track,
                        max_step_db=max_step_db,
                        ceiling_dbtp=ceiling_dbtp,
                        target_lufs=target_lufs,
                        apply_width=apply_width,
                        auto_load_plugins=auto_load_plugins,
                        load_effect=mixer_load_effect,
                    )
                finally:
                    if forwarder is not None:
                        forwarder(1.0, "EQ2 master convergence complete")
                        forwarder.close()

                best_idx = int(conv.get("best_iteration") or 0)
                after_preview = step_previews.get(best_idx) if best_idx > 0 else None
                if before_preview is not None and after_preview is not None:
                    b_rep = step_loudness.get(0) or {}
                    a_rep = step_loudness.get(best_idx) or {}
                    ab = pkg.session_console.record_ab_audio(
                        before_preview,
                        after_preview,
                        label=f"EQ2 Master Fit ({conv.get('target', target)})",
                        before_lufs=b_rep.get("integrated_lufs"),
                        after_lufs=a_rep.get("integrated_lufs"),
                        before_tp_db=conv.get("baseline_true_peak_dbtp"),
                        after_tp_db=conv.get("final_true_peak_dbtp"),
                    )
                    if ab is not None:
                        conv["ab_audio_recorded"] = True
                    conv["_media"] = [
                        pkg.mcp_ux.make_media_entry("audio", before_preview, label="Before EQ2 Master Fit"),
                        pkg.mcp_ux.make_media_entry("audio", after_preview, label="After EQ2 Master Fit"),
                    ]
                return conv

            if current_bands is None or current_limiter_ceiling_db is None:
                # Plan from the plugins' real state, so the step limit and convergence hold.
                try:
                    state = (
                        ears_pro.read_eq2_limiter_state_live(client, master_track)
                        if apply_width
                        else pkg._read_eq2_limiter_state(client, master_track)
                    )
                except Exception as exc:  # noqa: BLE001 - a failed readback falls back to the defaults
                    live = {"error": f"{type(exc).__name__}: {exc}"}
                else:
                    live = state["readback"]
                    if current_bands is None:
                        current_bands = state["current_bands"]
                    if current_limiter_ceiling_db is None:
                        current_limiter_ceiling_db = state["current_limiter_ceiling_db"]
                    if current_limiter_gain_db is None:
                        if "current_limiter_gain_db" in state:
                            current_limiter_gain_db = state["current_limiter_gain_db"]
                        elif isinstance(live, dict) and live.get("limiter_slot") is not None:
                            try:
                                lim_loc = {"index": master_track, "slot": int(live["limiter_slot"]), "location": "mixer"}
                                found_g = client.call("plugins.findParam", **lim_loc, name_contains="Gain")
                                for gm in found_g.get("matches") or []:
                                    if str(gm.get("name", "")).casefold() in ("gain", "limiter gain"):
                                        got_g = client.call("plugins.getParam", **lim_loc, param=gm["idx"])
                                        parsed_g = pkg._parse_display(got_g.get("value_string"), "db")
                                        if parsed_g is not None:
                                            current_limiter_gain_db = parsed_g
                                            break
                            except Exception:
                                pass

        plan_kwargs: dict[str, Any] = {
            "max_step_db": max_step_db,
            "ceiling_dbtp": ceiling_dbtp,
            "owned_eq_tag": owned_eq_tag,
            "owned_limiter_tag": owned_limiter_tag,
            "current_bands": current_bands,
            "current_limiter_ceiling_db": current_limiter_ceiling_db,
        }
        if current_limiter_gain_db is not None:
            plan_kwargs["current_limiter_gain_db"] = current_limiter_gain_db
        if target_lufs is not None:
            plan_kwargs["target_lufs"] = target_lufs
        plan = ears_pro.plan_eq2_limiter_iteration(
            audio_path,
            target,
            **plan_kwargs,
        )
        if not apply:
            return plan
        result = {
            **plan,
            **pkg._apply_eq2_limiter_plan(
                client,
                plan,
                master_track,
                auto_load_plugins,
                mixer_load_effect,
                apply_width=apply_width,
            ),
        }
        if live is not None:
            result["live_state"] = live
        return result
