"""Mixer: track volume/pan/mute/solo/arm/name/color/stereo-sep/routes/FX slots."""

from __future__ import annotations

from contextlib import ExitStack, contextmanager
import math
import shutil
import tempfile
import time
from pathlib import Path
from typing import Any, Optional

from .. import fx_chains, mix_doctor, mix_session
from ..bridge_client import get_client
from ._meta import ToolRegistrar

PEAK_SAMPLE_INTERVAL = 0.05
METER_SETTLE = 0.3  # after a start, the meters still hold the last level heard


def _watch_peaks(seconds: float, play: bool) -> tuple[dict[int, float], dict[int, str], int, bool]:
    """Sample mixer.peaks for `seconds`, holding each track's loudest linear peak."""
    seconds = min(120.0, max(1.0, float(seconds)))
    client = get_client()
    started = False
    if play and not client.call("transport.status").get("is_playing"):
        client.call("transport.start")
        started = True
    held: dict[int, float] = {}
    names: dict[int, str] = {}
    samples = 0
    begin = time.monotonic()
    try:
        while time.monotonic() - begin < seconds:
            result = client.call("mixer.peaks", include_silent=False)
            if not started or time.monotonic() - begin >= METER_SETTLE:
                samples += 1
                for t in result.get("tracks", []):
                    level = max(float(t.get("left") or 0), float(t.get("right") or 0))
                    held[t["track"]] = max(held.get(t["track"], 0.0), level)
                    names[t["track"]] = t.get("name")
            time.sleep(PEAK_SAMPLE_INTERVAL)
    finally:
        if started:
            client.call("transport.stop")
    return held, names, samples, started


@contextmanager
def _section(start_bar, end_bar):
    if start_bar is None and end_bar is None:
        yield {}, False
        return
    start = 1 if start_bar is None else start_bar
    if not math.isfinite(start) or start < 1 or (end_bar is not None and
            (not math.isfinite(end_bar) or end_bar <= start)):
        raise ValueError("Use 1-based bars with end_bar greater than start_bar")
    client = get_client()
    status = client.call("transport.status")
    if status["is_recording"]:
        raise ValueError("Stop recording before auditioning a section")
    selection = client.call("arrangement.selectionStatus")
    was_playing = status["is_playing"]
    info = {"start_bar": start, "end_bar": end_bar, "looped": False}
    with ExitStack() as cleanup:
        if was_playing:
            client.call("transport.stop")
            cleanup.callback(client.call, "transport.start")
        cleanup.callback(client.call, "transport.setPosition", unit="ticks", position=status["position_ticks"])
        if status["loop_mode"] != "song":
            cleanup.callback(client.call, "transport.setLoopMode", mode=status["loop_mode"])
            client.call("transport.setLoopMode", mode="song")
        if selection["can_set"]:
            if selection["active"]:
                cleanup.callback(client.call, "arrangement.setSelection", start_tick=selection["start_tick"],
                                 end_tick=selection["end_tick"])
            else:
                cleanup.callback(client.call, "arrangement.clearSelection")
            if end_bar is None:
                client.call("arrangement.clearSelection")
            else:
                result = client.call("arrangement.setSelection", start_bar=start, end_bar=end_bar)
                if not result.get("active"):
                    raise ValueError("FL did not activate the requested playlist selection")
                info["looped"] = True
        elif end_bar is not None:
            info["note"] = "This FL build supports seeking only. The end bar is not looped."
        client.call("transport.setPosition", unit="ticks", position=round((start-1)*selection["ticks_per_bar"]))
        yield info, was_playing


def _stage_preset(preset: Path, data_system: str) -> Path | None:
    """Copy a preset to the temp folder when that is on FL's drive: FL loads presets only
    through a path relative to its Data/System folder, and none reaches another drive."""
    staging = Path(tempfile.gettempdir()) / "fLMCP presets"
    if not data_system or Path(data_system).drive.lower() != staging.drive.lower():
        return None
    staging.mkdir(parents=True, exist_ok=True)
    target = staging / preset.name
    shutil.copyfile(preset, target)
    return target


def register(tools: ToolRegistrar) -> None:
    @tools.read("Count Mixer Tracks")
    def mixer_count() -> dict[str, Any]:
        """Number of mixer tracks, including Master at index 0 (`count`); FL 2025.1+ also
        reports `insert_count`, the inserts without Master and the hidden Current track."""
        return get_client().call("mixer.count")

    @tools.read("Get Mixer Track Details")
    def mixer_track_info(track: int) -> dict[str, Any]:
        """Read gain, pan, mute/solo/arm, stereo separation and FX slots for a mixer track. Track 0 is Master."""
        return get_client().call("mixer.trackInfo", track=track)

    @tools.read("List Mixer Tracks")
    def mixer_all_tracks(include_empty: bool = False) -> dict[str, Any]:
        """List mixer tracks and fader settings. Track 0 is Master. Set include_empty to include unnamed and default-named inserts."""
        return get_client().call("mixer.allTracks", include_empty=include_empty)

    @tools.write("Set Mixer Track Volume", idempotent=True)
    def mixer_set_volume(track: int, volume: float) -> dict[str, Any]:
        """Set mixer track volume (0.0..1.0)."""
        return get_client().call("mixer.setVolume", track=track, volume=volume)

    @tools.write("Set Mixer Track Pan", idempotent=True)
    def mixer_set_pan(track: int, pan: float) -> dict[str, Any]:
        """Set mixer track pan (-1.0..1.0)."""
        return get_client().call("mixer.setPan", track=track, pan=pan)

    @tools.write("Mute or Unmute Mixer Track")
    def mixer_mute(track: int, muted: Optional[bool] = None) -> dict[str, Any]:
        """Mute / unmute / toggle (None = toggle)."""
        return get_client().call("mixer.mute", track=track, muted=muted)

    @tools.write("Solo or Unsolo Mixer Track")
    def mixer_solo(track: int, solo: Optional[bool] = None) -> dict[str, Any]:
        """Solo / unsolo / toggle."""
        return get_client().call("mixer.solo", track=track, solo=solo)

    @tools.write("Arm or Disarm Mixer Track")
    def mixer_arm(track: int, armed: Optional[bool] = None) -> dict[str, Any]:
        """Set an insert's recording arm state. Omit armed to toggle."""
        return get_client().call("mixer.arm", track=track, armed=armed)

    @tools.write("Rename Mixer Track", idempotent=True)
    def mixer_set_name(track: int, name: str) -> dict[str, Any]:
        """Rename a mixer track."""
        return get_client().call("mixer.setName", track=track, name=name)

    @tools.write("Set Mixer Track Color", idempotent=True)
    def mixer_set_color(track: int, color: str) -> dict[str, Any]:
        """Set mixer track color ('#RRGGBB' or 'rgb(r,g,b)')."""
        return get_client().call("mixer.setColor", track=track, color=color)

    @tools.write("Set Mixer Stereo Separation", idempotent=True)
    def mixer_set_stereo_separation(track: int, separation: float) -> dict[str, Any]:
        """Set mixer track stereo separation (-1.0..1.0)."""
        return get_client().call("mixer.setStereoSep", track=track, separation=separation)

    @tools.write("Set Mixer Send Level", idempotent=True)
    def mixer_set_send_level(src_track: int, dst_track: int, level: float) -> dict[str, Any]:
        """Set send level from one mixer track to another (0..1)."""
        return get_client().call("mixer.setSendLevel", src_track=src_track, dst_track=dst_track, level=level)

    @tools.write("Enable or Disable Mixer Route", idempotent=True)
    def mixer_route(src_track: int, dst_track: int, enabled: bool = True) -> dict[str, Any]:
        """Enable or disable a mixer route (send) between two tracks."""
        return get_client().call("mixer.route", src_track=src_track, dst_track=dst_track, enabled=enabled)

    @tools.read("List Mixer FX Slots")
    def mixer_fx_slots(track: int) -> dict[str, Any]:
        """List the 10 FX slots (0-9) of a mixer track: plugin name, plugin ID (-1 = empty) and, for
        loaded slots, `enabled` (on/off) and `mix` (dry/wet, 0..1). `slots_enabled` is the track's
        switch that bypasses every slot at once."""
        return get_client().call("mixer.fxSlots", track=track)

    @tools.write("Set Mixer FX Slot", idempotent=True)
    def mixer_set_slot(
        track: int, slot: int, enabled: Optional[bool] = None, mix: Optional[float] = None,
    ) -> dict[str, Any]:
        """Turn a loaded FX slot (0-9) on or off and/or set its Mix (dry/wet) knob, 0.0 = dry..1.0 = wet.
        Leave an argument out to keep it. Returns the slot's state as FL reports it."""
        return get_client().call("mixer.setSlot", track=track, slot=slot, enabled=enabled, mix=mix)

    @tools.write("Enable or Bypass All FX Slots", idempotent=True)
    def mixer_set_slots_enabled(track: int, enabled: bool = True) -> dict[str, Any]:
        """Switch all 10 FX slots of a mixer track on (enabled=true) or bypass them (false)."""
        return get_client().call("mixer.setSlotsEnabled", track=track, enabled=enabled)

    @tools.write("Load Effect into Mixer Track")
    def mixer_load_effect(track: int, plugin: str) -> dict[str, Any]:
        """Load an effect plugin into the next free FX slot of a mixer track.

        `plugin` is a name from FL's Plugin database (see `plugin_search`, e.g. "Fruity Reeverb 2",
        "Fruity Limiter", or a scanned VST), or an absolute path to an .fst preset. Returns the slot it
        landed in; then use `plugin_params` / `plugin_set_param` with location="mixer" to set it up."""
        from .. import paths
        from ..plugin_database import resolve

        entry = resolve(plugin, "effect")
        install = paths.fl_install_dir()
        client = get_client()
        fl_dir = str(install) if install else None
        result = client.call("mixer.loadEffect", track=track, preset=str(entry.path), fl_dir=fl_dir)
        if result.get("other_drive"):
            staged = _stage_preset(entry.path, str(result.get("data_system") or ""))
            if staged is not None:
                result = client.call("mixer.loadEffect", track=track, preset=str(staged), fl_dir=fl_dir)
        result.pop("other_drive", None)
        result.pop("data_system", None)
        result["plugin"] = entry.name
        return result

    @tools.read("Read Mixer Peak Meters")
    def mixer_peaks(track: Optional[int] = None, include_silent: bool = False) -> dict[str, Any]:
        """Current output peak of mixer tracks while FL plays: `left`/`right` are linear (1.0 = 0 dBFS,
        above 1.0 clips) and `peak_db` is the louder side in dBFS. With no `track`, lists the tracks
        that carry signal (all of them with include_silent). Read them while FL plays: after a stop
        the meters hold their last level for a moment."""
        result = get_client().call("mixer.peaks", track=track, include_silent=include_silent)
        for t in result.get("tracks", []):
            level = max(float(t.get("left") or 0), float(t.get("right") or 0))
            t["peak_db"] = round(20 * math.log10(level), 1) if level > 0 else None
            t["clipping"] = level > 1.0
        return result

    @tools.write("Set Mixer Track Volume in dB", idempotent=True)
    def mixer_set_volume_db(track: int, db: float) -> dict[str, Any]:
        """Set a mixer fader to a level in dB (0 = unity; FL's faders go from -inf to about +5.6 dB).
        Track 0 is Master. Returns the track with `volume_db` as FL now shows it, `clamped` (above
        the fader's top) and `verified` (FL shows the requested level within 0.05 dB)."""
        client = get_client()
        result = client.call("mixer.setVolumeDb", track=track, db=db)
        info = client.call("mixer.trackInfo", track=result["track"])
        shown = info.get("volume_db")
        expected = result.get("expected_db")
        info["clamped"] = result.get("clamped", False)
        info["verified"] = isinstance(shown, (int, float)) and (
            shown == float("-inf") if expected is None else abs(shown - expected) <= 0.05)
        if not info["verified"] and isinstance(shown, (int, float)) and db < -60 and shown < -60:
            info["note"] = "FL's fader moves in steps too coarse to hit levels below about -60 dB exactly."
        return info

    @tools.read("Watch Mixer Peaks During Playback")
    def mixer_peak_watch(seconds: float = 8.0, play: bool = True,
                         start_bar: float | None = None, end_bar: float | None = None) -> dict[str, Any]:
        """Listen for `seconds` (1-120) and report the loudest peak each mixer track reached, so
        level decisions use the loud parts of the song, not one instant. With `play` it starts
        playback if FL is stopped (and stops it again); FL plays the song or the pattern,
        whichever its transport is set to. Optional 1-based [start_bar, end_bar) auditions the
        playlist and restores position, selection and mode. Peaks are in dBFS; `clipping` means above 0 dBFS."""
        with _section(start_bar, end_bar) as (section, was_playing):
            held, names, samples, started = _watch_peaks(seconds, play or was_playing)
        tracks = [{"track": t, "name": names.get(t), "peak": round(v, 4),
                   "peak_db": mix_doctor.to_db(v), "clipping": v >= mix_doctor.CLIP}
                  for t, v in sorted(held.items(), key=lambda kv: -kv[1])]
        return {"seconds": seconds, "section": section, "samples": samples, "started_playback": started, "tracks": tracks}

    @tools.read("Diagnose Mix")
    def mixer_diagnose(listen_seconds: float = 0.0, start_bar: float | None = None,
                       end_bar: float | None = None) -> dict[str, Any]:
        """Review the whole mix and list concrete problems, worst first. It checks clipping and
        headroom on Master, hot inserts, inserts routed nowhere, solos left on, bypassed or
        switched-off effects, muted inserts that carry channels, silent tracks, faders pushed up and
        channels playing straight into Master. Each finding has `evidence`, a `fix`, and usually the
        `tool` and `args` that apply it; apply fixes one at a time and only with the user's OK.
        `listen_seconds` > 0 first plays and holds peaks for that long (see mixer_peak_watch); with
        0, levels come from this instant if FL is playing. Pass 1-based start_bar/end_bar to audition
        a playlist section (8 seconds by default) and restore the transport."""
        held = None
        section = {}
        if listen_seconds > 0 or start_bar is not None or end_bar is not None:
            with _section(start_bar, end_bar) as (section, _):
                held, _names, _samples, _started = _watch_peaks(listen_seconds or 8.0, True)
        snapshot = get_client().call("mixer.snapshot")
        result = mix_doctor.diagnose(snapshot, held)
        result["section"] = section
        if not snapshot.get("routing_known"):
            result["note"] = "This FL can't read routes, so 'goes nowhere' isn't checked."
        return result

    @tools.write("Select Mixer Track", idempotent=True)
    def mixer_select(track: int) -> dict[str, Any]:
        """Focus / select a mixer track."""
        return get_client().call("mixer.select", track=track)

    @tools.read("Read Mixer EQ")
    def mixer_get_eq(track: int) -> dict[str, Any]:
        """Read the track EQ with normalized gain, frequency and bandwidth plus gain_db in dB and freq_hz in Hz."""
        return get_client().call("mixer.getEQ", track=track)

    @tools.write("Set Mixer EQ Band", idempotent=True)
    def mixer_set_eq_band(track: int, band: int, gain: float | None = None,
                          frequency: float | None = None, gain_db: float | None = None,
                          freq_hz: float | None = None, bandwidth: float | None = None) -> dict[str, Any]:
        """Set low/mid/high EQ band 0/1/2. Use gain_db (-18..18) or legacy gain passed directly
        to FL (0.5 is flat). Use freq_hz (10..16000) or normalized frequency (0..1).
        Bandwidth is normalized 0..1. Returns normalized and real-unit readback."""
        return get_client().call("mixer.setEQBand", track=track, band=band, gain=gain,
                                 frequency=frequency, gain_db=gain_db, freq_hz=freq_hz, bandwidth=bandwidth)

    @tools.write("Link Channel to Mixer Track", idempotent=True)
    def mixer_link_to_channel(channel: int, track: int, mode: str = "replace") -> dict[str, Any]:
        """Link a 0-based global channel to a mixer track. The legacy mode argument is accepted for compatibility."""
        return get_client().call("mixer.linkChannelToTrack", channel=channel, track=track, mode=mode)

    @tools.write("Save Mix Checkpoint")
    def mix_checkpoint_save(name: str, include_plugin_params: bool = True, notes: str = "") -> dict[str, Any]:
        """Save mixer controls, routing, EQ, slots and optional FX parameters under a new name."""
        return mix_session.save(name, include_plugin_params, notes)

    @tools.read("List Mix Checkpoints")
    def mix_checkpoint_list() -> dict[str, Any]:
        """List server-side mixer checkpoints with their creation time, track count and notes."""
        return mix_session.list_saved()

    @tools.read("Compare Mix Checkpoints")
    def mix_checkpoint_diff(name: str, other: str | None = None) -> dict[str, Any]:
        """Show fields changed from a saved checkpoint to another checkpoint or the current mixer."""
        return mix_session.diff(name, other)

    @tools.write("Restore Mix Checkpoint", destructive=True)
    def mix_checkpoint_restore(name: str, dry_run: bool = False) -> dict[str, Any]:
        """Restore controls to their saved values and verify by readback. Preview with dry_run.
        Use on the same project. Newly added slots are bypassed. Removing or replacing plugins requires FL."""
        return mix_session.restore(name, dry_run)

    @tools.write("Stage Mixer Gain", destructive=True)
    def mixer_gain_stage(listen_seconds: float = 8.0, target_insert_db: float = -12.0,
                         target_master_db: float = -6.0, start_bar: float | None = None,
                         end_bar: float | None = None, dry_run: bool = True) -> dict[str, Any]:
        """Preview peak-based fader adjustments over 1–120 seconds. Bars are 1-based.
        Applying saves a checkpoint and remeasures Master after adjusting the inserts."""
        def measure():
            with _section(start_bar, end_bar):
                held, _, _, _ = _watch_peaks(listen_seconds, True)
            return held

        tracks = get_client().call("mixer.snapshot")["tracks"]
        peaks = measure()
        plan = mix_doctor.gain_plan(tracks, peaks, target_insert_db, target_master_db)
        result = {"ok": True, "dry_run": dry_run, "adjustments": plan, "applied": []}
        if dry_run or not plan:
            return result
        name = mix_session.automatic_name("pre-gain-stage")
        mix_session.save(name)
        result["checkpoint"] = name

        def apply(row):
            info = mixer_set_volume_db(row["track"], row["after_db"])
            result["applied"].append({**row, "verified": info["verified"], "actual_db": info["volume_db"]})
            result["ok"] = result["ok"] and info["verified"]

        try:
            for row in plan:
                if row["track"] != 0:
                    apply(row)
            peaks = measure()
            master = [t for t in tracks if t["index"] == 0]
            for row in mix_doctor.gain_plan(master, peaks, target_insert_db, target_master_db):
                apply(row)
                peaks = measure()
            result["insert_checks"] = [
                {"track": row["track"], "peak_dbfs": mix_doctor.to_db(peaks.get(row["track"])),
                 "target_dbfs": target_insert_db}
                for row in result["applied"] if row["track"] != 0]
            result["verified_peaks_dbfs"] = {i: mix_doctor.to_db(p) for i, p in peaks.items()}
            level = peaks.get(0)
            result["master_verified"] = bool(level and 20*math.log10(level) <= target_master_db + .05)
            result["ok"] = result["ok"] and result["master_verified"]
        except Exception as exc:
            result.update(ok=False, error=str(exc))
        return result

    @tools.read("List Stock FX Chains")
    def mixer_list_chains() -> dict[str, Any]:
        """List stock FL effect chains with their purpose, slot mix and parameter settings."""
        return {"chains": {name: {"description": desc, "effects": fx}
                           for name, (desc, fx) in fx_chains.CHAINS.items()}}

    @tools.write("Apply Stock FX Chain", destructive=True)
    def mixer_apply_chain(track: int, chain: str, dry_run: bool = True) -> dict[str, Any]:
        """Preview stock .fst choices, wet/dry mix and real-unit targets for a mixer track
        (0 is Master). Applying saves a checkpoint, appends effects and verifies each step."""
        plan = fx_chains.plan(chain)
        if dry_run:
            return {"ok": all("error" not in s for s in plan), "dry_run": True, "track": track, "plan": plan}
        client = get_client()
        client.call("mixer.fxSlots", track=track)
        name = mix_session.automatic_name("pre-chain")
        mix_session.save(name)
        results = []
        for step in plan:
            try:
                results.append(fx_chains.apply_step(client, track, step, mixer_load_effect, mixer_set_slot))
            except Exception as exc:
                results.append({"plugin": step["plugin"], "ok": False, "error": str(exc)})
        return {"ok": all(s["ok"] for s in results), "checkpoint": name, "steps": results}
