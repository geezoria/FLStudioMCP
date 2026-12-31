"""Mixer metering, diagnostics, checkpoints, live listening, masking, and section analysis tools."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Annotated, Any, Callable, Literal, Optional

from mcp.server.mcpserver import Context
from pydantic import Field

from ... import path_guard
from ._helpers import _get_ears_pro, _get_live_audio, _guard_optional_path, _pkg


class SoloNotRestored(RuntimeError):
    """The Mixer kept a solo or mute from a measurement, so nothing measured after it can be trusted."""

    def __init__(self, warnings: list[str], failure: Exception | None = None):
        self.warnings = warnings
        super().__init__(
            (f"{failure}. Also, " if failure else "")
            + "FL Studio kept a solo or mute from the measurement. Check the Mixer's solo and mute buttons first: "
            + "; ".join(warnings)
        )


def _compare_masking_impl(
    track_a: int,
    track_b: int,
    *,
    seconds: float,
    start_bar: float | None,
    end_bar: float | None,
    backend: str,
    device: str | None,
    strict_fl_only: bool = False,
    retain_preview_slug: str | None = None,
) -> tuple[dict[str, Any], Path | None]:
    import importlib.util

    pkg = _pkg()
    analyze_masking = _get_live_audio().analyze_masking

    if track_a == track_b or track_a <= 0 or track_b <= 0:
        raise ValueError("track_a and track_b must be distinct insert track indices (>= 1)")
    if not math.isfinite(seconds) or not 0.5 <= seconds <= 30.0:
        raise ValueError("seconds must be finite and between 0.5 and 30.0")
    missing = [dep for dep in ("numpy", "scipy", "soundfile") if importlib.util.find_spec(dep) is None]
    if missing:
        return {
            "ok": False,
            "error": f"missing optional audio dependencies ({', '.join(missing)}). Install with: pip install \"flmcp-studio[audio]\"",
        }, None

    client = pkg.get_client()
    layout = client.call("mixer.allTracks", include_empty=True).get("tracks") or []
    by_idx = {t["index"]: t for t in layout}
    if track_a not in by_idx or track_b not in by_idx:
        raise ValueError("track_a or track_b is out of range for this project's Mixer")
    label_a = by_idx[track_a].get("name") or f"Insert {track_a}"
    label_b = by_idx[track_b].get("name") or f"Insert {track_b}"
    orig_states = {t["index"]: (bool(t.get("is_muted")), bool(t.get("is_solo"))) for t in layout}

    last_soloed: int | None = None

    def _capture_solo(track_idx: int) -> dict[str, Any]:
        nonlocal last_soloed
        last_soloed = track_idx  # before the call: a raised-but-applied solo must be undone
        client.call("mixer.solo", track=track_idx, solo=True)
        cap, _, _ = pkg._capture_live_section(
            client,
            seconds,
            start_bar=start_bar,
            end_bar=end_bar,
            backend=backend,
            device=device,
            strict_fl_only=strict_fl_only,
        )
        return cap

    cap_a: dict[str, Any] | None = None
    cap_b: dict[str, Any] | None = None
    preview_path: Path | None = None
    report: dict[str, Any] | None = None
    failure: Exception | None = None
    try:
        cap_a = _capture_solo(track_a)
        cap_b = _capture_solo(track_b)
        report = analyze_masking(cap_a["path"], cap_b["path"], label_a=label_a, label_b=label_b)
        report["track_a"] = track_a
        report["track_b"] = track_b
        report["seconds_per_track"] = seconds
        report["silent_a"] = bool(cap_a.get("silent_capture"))
        report["silent_b"] = bool(cap_b.get("silent_capture"))
        if isinstance(cap_a.get("capture_provenance"), dict) or isinstance(cap_b.get("capture_provenance"), dict):
            report["capture_provenance"] = {
                "track_a": cap_a.get("capture_provenance"),
                "track_b": cap_b.get("capture_provenance"),
            }
        if retain_preview_slug is not None:
            preview_path = pkg._retain_mixed_audio_preview(
                cap_a.get("path"), cap_b.get("path"), retain_preview_slug,
            )
        return report, preview_path
    except Exception as exc:
        failure = exc
        raise
    finally:
        # Clear the active solo (even if capture failed on track_a) and restore mute/solo flags.
        masking_warnings = pkg._restore_solo_mute(client, orig_states, last_soloed)
        if masking_warnings and isinstance(report, dict):
            report["restore_warnings"] = masking_warnings
        for cap in (cap_a, cap_b):
            if cap and cap.get("path"):
                Path(cap["path"]).unlink(missing_ok=True)
        if masking_warnings and failure is not None:
            raise SoloNotRestored(masking_warnings, failure) from failure


def register(
    tools: Any,
    *,
    describe_toolsets=None,
    refs: dict[str, Callable[..., Any]] | None = None,
) -> None:
    tool_refs = refs if refs is not None else {}

    @tools.read("Read Mixer Peak Meters")
    def mixer_peaks(
        track: Annotated[
            Optional[int],
            Field(description="Optional single Mixer track index (0 = Master, 1..N = insert) to meter; omit/None to read all active tracks."),
        ] = None,
        include_silent: Annotated[
            bool,
            Field(description="When `track` is omitted, set True to include silent (-inf dB) tracks; False (default) returns only tracks with signal."),
        ] = False,
    ) -> dict[str, Any]:
        """Take an instant snapshot of FL Studio Mixer peak meters (`left`/`right` linear, `peak_db` in dBFS, and `clipping`).

        Use for a single instantaneous meter reading while FL is playing; prefer
        `mixer_peak_watch` to hold true max peaks over several seconds of playback, or
        `mixer_diagnose` for a full actionable mix health report. Linear `1.0` = `0 dBFS`
        (above `1.0` clips). Read-only.
        """
        result = _pkg().get_client().call("mixer.peaks", track=track, include_silent=include_silent)
        for t in result.get("tracks", []):
            level = max(float(t.get("left") or 0), float(t.get("right") or 0))
            t["peak_db"] = round(20 * math.log10(level), 1) if level > 0 else None
            t["clipping"] = level > 1.0
        return result

    @tools.read("Watch Mixer Peaks During Playback")
    def mixer_peak_watch(
        seconds: Annotated[
            float,
            Field(description="Duration in seconds to monitor and hold peak levels (clamped to 1.0..120.0; default 8.0)."),
        ] = 8.0,
        play: Annotated[
            bool,
            Field(description="If True (default), start playback when FL is stopped and stop again when finished; if False, monitor current playback state."),
        ] = True,
        start_bar: Annotated[
            float | None,
            Field(description="Optional 1-based inclusive start bar on the Playlist to audition (temporarily switches to Song mode and restores transport afterward)."),
        ] = None,
        end_bar: Annotated[
            float | None,
            Field(description="Optional 1-based exclusive end bar on the Playlist to loop during auditioning (must exceed `start_bar`)."),
        ] = None,
        ctx: Context | None = None,
    ) -> dict[str, Any]:
        """Monitor FL Studio playback for 1–120 seconds and return the maximum held peak (dBFS) per Mixer track.

        Use when you need reliable held peak readings across a musical phrase or specific
        Playlist bar range; use `mixer_peaks` for a zero-wait instant snapshot or
        `mixer_diagnose` for full problem detection with fix recommendations. Temporarily
        starts/stops playback and restores original playhead, loop mode, and Playlist selection.
        """
        pkg = _pkg()
        with pkg._section(start_bar, end_bar) as (section, was_playing):
            held, names, samples, started = pkg._watch_peaks(seconds, play or was_playing, ctx=ctx)
        tracks = [{"track": t, "name": names.get(t), "peak": round(v, 4),
                   "peak_db": pkg.mix_doctor.to_db(v), "clipping": v >= pkg.mix_doctor.CLIP}
                  for t, v in sorted(held.items(), key=lambda kv: -kv[1])]
        return {"seconds": seconds, "section": section, "samples": samples, "started_playback": started, "tracks": tracks}

    @tools.read("Diagnose Mix")
    def mixer_diagnose(
        listen_seconds: Annotated[
            float,
            Field(description="Seconds to play and hold peak meters before diagnosing (0 = use current instant meters; e.g. 8.0 for a full phrase)."),
        ] = 0.0,
        start_bar: Annotated[
            float | None,
            Field(description="Optional 1-based inclusive Playlist bar to start auditioning (defaults to 8 s if `listen_seconds=0`; restores transport afterward)."),
        ] = None,
        end_bar: Annotated[
            float | None,
            Field(description="Optional 1-based exclusive Playlist bar to loop during diagnosis (must exceed `start_bar`)."),
        ] = None,
    ) -> dict[str, Any]:
        """Analyze the mix for level, routing, EQ, effects-order and stem-group issues.

        Best starting point for mixing assistance: checks Master clipping/headroom, hot
        inserts, unrouted tracks, stray solos, bypassed/off FX slots, muted active inserts,
        channels routed straight to Master, overlapping EQ boosts, missing low cuts,
        FX order, and ungrouped drums or vocals. Returns `evidence`, `fix`, `tool`, and
        `args` for each issue. Pair with `mix_checkpoint_save` before applying fixes, or
        `audio_loudness_report` for integrated BS.1770 LUFS on a rendered file.
        """
        pkg = _pkg()
        held = None
        section = {}
        if listen_seconds > 0 or start_bar is not None or end_bar is not None:
            with pkg._section(start_bar, end_bar) as (section, _):
                held, _names, _samples, _started = pkg._watch_peaks(listen_seconds or 8.0, True)
        snapshot = pkg.get_client().call("mixer.snapshot")
        result = pkg.mix_doctor.diagnose(snapshot, held)
        if describe_toolsets is not None:
            availability = describe_toolsets()
            enabled = availability["groups"]["mixer"]["enabled_tools"]
            compact_enabled = (availability["groups"].get("compact") or {}).get("enabled_tools") or []
            compact_mixer = "fl_mixer" in compact_enabled
            for finding in result["findings"]:
                tool = finding.get("tool")
                if not tool or tool in enabled:
                    continue
                if tool in availability["disabled_tools"]:
                    finding.update(available=False, requires_toolset="mixer")
                    finding["fix"] += f" Remove {tool} from FLMCP_DISABLE_TOOLS and restart to use it."
                elif compact_mixer:
                    short_action = tool
                    for pref in ("mixer_", "mix_"):
                        if short_action.startswith(pref):
                            short_action = short_action[len(pref):]
                            break
                    finding.update(router="fl_mixer", router_action=short_action)
                else:
                    finding.update(available=False, requires_toolset="mixer")
                    finding["fix"] += f" Enable the mixer toolset and restart to use {tool}."
        result["section"] = section
        if not snapshot.get("routing_known"):
            result["note"] = "This FL can't read routes, so 'goes nowhere' isn't checked."
        return result

    @tools.write("Save Mix Checkpoint")
    def mix_checkpoint_save(
        name: Annotated[
            str,
            Field(description="Unique checkpoint name (alphanumeric, hyphens, underscores, e.g. 'before-mastering', 'rough-mix-v1')."),
        ],
        include_plugin_params: Annotated[
            bool,
            Field(description="If True (default), also snapshot automatable parameter values of every loaded mixer FX plugin."),
        ] = True,
        notes: Annotated[
            str,
            Field(description="Optional free-text description of this mix state for later comparison in `mix_checkpoint_list`."),
        ] = "",
        tracks: Annotated[
            list[int] | None,
            Field(description="Optional list of 0-based Mixer track indices to capture for a fast scoped checkpoint (e.g. `[0, 1, 2]`). Omit/None to snapshot the entire Mixer."),
        ] = None,
    ) -> dict[str, Any]:
        """Capture a named server-side snapshot of Mixer controls, routing, EQ, FX slots, and optional FX parameters.

        Part of the `mixer` group's checkpoint workflow: call before major EQ, gain-staging,
        or FX-chain edits so you can inspect changes with `mix_checkpoint_diff` and roll
        back with verified readback via `mix_checkpoint_restore`. Pass `tracks=[...]` for fast
        single-track or bus-only snapshots on large projects instead of reading every insert.
        Fails if `name` is invalid or already exists.
        """
        return _pkg().mix_session.save(name, include_plugin_params, notes, track_indices=tracks)

    @tools.write("Delete or Prune Mix Checkpoints", destructive=True)
    def mix_checkpoint_delete(
        name: Annotated[
            str | None,
            Field(description="Exact saved checkpoint name to delete (discover via `mix_checkpoint_list`). Leave None when pruning with `prune_prefix`."),
        ] = None,
        prune_prefix: Annotated[
            str | None,
            Field(description="Optional filename prefix to prune (e.g. 'pre-' to trim automatic rollback points while keeping `keep_latest` newest matches)."),
        ] = None,
        keep_latest: Annotated[
            int,
            Field(description="Number of newest matching checkpoints to keep when `prune_prefix` is used (default 20, >= 0)."),
        ] = 20,
    ) -> dict[str, Any]:
        """Delete a single saved server-side mix checkpoint by `name`, or prune older automatic checkpoints matching `prune_prefix`.

        Pass exactly one of `name` (remove one checkpoint) or `prune_prefix` (retain the newest
        `keep_latest` snapshots starting with that prefix, e.g. 'pre-'). Only removes local JSON
        checkpoint files managed by fLMCP; never touches FL Studio or `.flp` files.
        """
        pkg = _pkg()
        if bool(name) == (prune_prefix is not None):
            raise ValueError("Provide either name or prune_prefix (not both)")
        if name:
            return pkg.mix_session.delete(name)
        return pkg.mix_session.prune(keep=keep_latest, prefix=prune_prefix or "")

    @tools.read("List Mix Checkpoints")
    def mix_checkpoint_list() -> dict[str, Any]:
        """List all saved server-side mix checkpoints with their names, timestamps, track counts, and notes.

        Use to find checkpoint names before calling `mix_checkpoint_diff` or
        `mix_checkpoint_restore`. Reads local checkpoint files without touching FL Studio.
        """
        return _pkg().mix_session.list_saved()

    @tools.read("Compare Mix Checkpoints")
    def mix_checkpoint_diff(
        name: Annotated[
            str,
            Field(description="Baseline saved checkpoint name (discover names via `mix_checkpoint_list`)."),
        ],
        other: Annotated[
            str | None,
            Field(description="Optional second saved checkpoint name to compare against; omit/None to diff `name` against the live FL Studio Mixer."),
        ] = None,
    ) -> dict[str, Any]:
        """Report exact Mixer parameter, EQ, routing, and FX differences between a checkpoint and the live Mixer (or another checkpoint).

        Use after mixing edits to review every changed track before committing or restoring
        with `mix_checkpoint_restore`. Read-only; raises a tool error if a checkpoint name
        does not exist.
        """
        return _pkg().mix_session.diff(name, other)

    @tools.write("Restore Mix Checkpoint", destructive=True)
    def mix_checkpoint_restore(
        name: Annotated[
            str,
            Field(description="Saved checkpoint name to restore (must match the currently open project; check `mix_checkpoint_list`)."),
        ],
        dry_run: Annotated[
            bool,
            Field(description="If True, preview every restoration step without modifying FL Studio; if False (default), apply and verify by readback."),
        ] = False,
    ) -> dict[str, Any]:
        """Restore Mixer faders, pan, EQ, routing, FX slot states, and plugin parameters to a saved checkpoint with readback verification.

        Preview first with `dry_run=True` on large mixes. Always restore onto the same
        project the checkpoint was saved from. Organizer checkpoints also restore the
        original channel-to-insert assignments when the saved channel name still matches its index.
        Because FL's API cannot remove loaded plugins,
        FX slots added after the checkpoint are bypassed rather than deleted; removing or
        replacing plugins requires FL Studio's UI.
        """
        return _pkg().mix_session.restore(name, dry_run)

    @tools.write("Listen and Measure Live Mix", destructive=True)
    def mixer_listen(
        seconds: Annotated[
            float,
            Field(description="Duration in seconds to audition and capture live output audio (0.5 to 60.0, default 4.0). Use >= 3.0 s for LRA and short-term LUFS."),
        ] = 4.0,
        start_bar: Annotated[
            float | None,
            Field(description="Optional 1-based inclusive Playlist start bar to audition (temporarily switches to Song mode and restores transport afterward)."),
        ] = None,
        end_bar: Annotated[
            float | None,
            Field(description="Optional 1-based exclusive Playlist end bar to loop during capture (must exceed `start_bar`)."),
        ] = None,
        target_lufs: Annotated[
            float,
            Field(description="Target integrated loudness in LUFS for flagging gain headroom or over-compression (default -14.0 LUFS)."),
        ] = -14.0,
        reference_path: Annotated[
            str | None,
            Field(description="Optional path to a reference audio file (WAV/FLAC/OGG/MP3) for level-matched 6-band tonal and stereo comparison."),
        ] = None,
        output_path: Annotated[
            str | None,
            Field(description="Optional `.wav` destination path to retain the recorded audio; omit to delete the temporary capture after analysis."),
        ] = None,
        backend: Annotated[
            Literal["auto", "wasapi_process", "wasapi", "coreaudio_tap", "input"],
            Field(description="Audio capture backend: 'auto' (Windows FL-only WASAPI process loopback -> endpoint loopback / macOS 14.2+ CoreAudio Process Tap), 'wasapi_process', 'wasapi', 'coreaudio_tap', or 'input' (e.g. BlackHole)."),
        ] = "auto",
        device: Annotated[
            str | None,
            Field(description="Optional case-insensitive output/input device name substring (see `audio_list_loopback_devices`)."),
        ] = None,
        strict_fl_only: Annotated[
            bool,
            Field(description="If True, require process-isolated FL-only live audio capture and refuse desktop/browser loopback fallback (default False)."),
        ] = False,
        include_media: Annotated[
            bool,
            Field(description="If True (default), attach a playable audio preview entry via MCP `_media` for clients supporting inline `AudioContent`."),
        ] = True,
    ) -> dict[str, Any]:
        """Audition the live FL Studio mix without closing FL Studio and return full BS.1770 loudness, true peak, tonal balance, and stereo metrics.

        Solves the offline-render limitation during active mixing: starts FL playback on the
        requested `start_bar`–`end_bar` section, captures desktop/loopback audio (WASAPI loopback
        on Windows with FL Studio ASIO, native macOS 14.2+ CoreAudio Process Tap isolating FL
        Studio, or a virtual loopback input like BlackHole), restores the transport, and analyzes
        the recording with optional `reference_path` comparison. Passing `output_path` writes/overwrites
        a `.wav` file on disk. Pass `strict_fl_only=True` to forbid desktop fallback and surface
        `capture_provenance`. Use `mixer_peak_watch` when you only need per-track linear peak meters.
        """
        import importlib.util

        pkg = _pkg()
        reference_path = _guard_optional_path(reference_path, mode="read", purpose="reference audio")
        output_path = _guard_optional_path(output_path, mode="write", purpose="capture output")
        missing = [dep for dep in ("numpy", "scipy", "soundfile") if importlib.util.find_spec(dep) is None]
        if missing:
            return {"ok": False, "error": f"missing optional audio dependencies ({', '.join(missing)}). Install with: pip install \"flmcp-studio[audio]\""}
        if reference_path is not None and not Path(reference_path).is_file():
            return {"ok": False, "error": f"reference_path not found: {reference_path}"}
        if not math.isfinite(seconds) or not 0.5 <= seconds <= 60.0:
            raise ValueError("seconds must be finite and between 0.5 and 60.0")

        client = pkg.get_client()
        cap, section, started = pkg._capture_live_section(
            client,
            seconds,
            start_bar=start_bar,
            end_bar=end_bar,
            output_path=output_path,
            backend=backend,
            device=device,
            strict_fl_only=strict_fl_only,
        )

        wav = Path(cap["path"])
        out: dict[str, Any] = {"ok": True, "section": section, "started_playback": started, "capture": cap}
        if isinstance(cap.get("capture_provenance"), dict):
            out["capture_provenance"] = cap["capture_provenance"]
        try:
            from ...loudness import compare, report
            out["loudness"] = report(str(wav), target_lufs)
            pkg.session_console.record_meters(out["loudness"])  # feeds the Session Console gauges
            if reference_path is not None:
                out["reference_comparison"] = compare(str(wav), reference_path)
            if include_media and wav.is_file() and wav.stat().st_size > 0:
                # Retain a bounded PCM16 preview before deleting temporary raw captures so
                # `_meta.py`'s `rich_media` wrapper can encode inline `AudioContent`.
                if cap.get("temporary"):
                    preview_wav = pkg._retain_audio_preview(wav, "listen")
                    if preview_wav is not None:
                        out["_media"] = [pkg.mcp_ux.make_media_entry("audio", preview_wav, label="Live Mix Listen")]
                elif pkg.mcp_ux.encode_audio_clip_wav(wav, max_sec=15.0) is not None:
                    out["_media"] = [pkg.mcp_ux.make_media_entry("audio", wav, label="Live Mix Listen")]
                else:
                    preview_wav = pkg._retain_audio_preview(wav, "listen")
                    media_path = preview_wav if preview_wav is not None else wav
                    out["_media"] = [pkg.mcp_ux.make_media_entry("audio", media_path, label="Live Mix Listen")]
        finally:
            if cap.get("temporary"):
                wav.unlink(missing_ok=True)
                cap["path"] = None
        return out

    @tools.read("Compare Spectral Masking Between Two Tracks")
    def mixer_compare_masking(
        track_a: Annotated[
            int,
            Field(description="First 1-based Mixer insert track index (e.g. Kick)."),
        ],
        track_b: Annotated[
            int,
            Field(description="Second 1-based Mixer insert track index (e.g. Bass or Vocal; must differ from `track_a`)."),
        ],
        seconds: Annotated[
            float,
            Field(description="Capture duration in seconds per soloed track (0.5 to 30.0, default 3.0)."),
        ] = 3.0,
        start_bar: Annotated[
            float | None,
            Field(description="Optional 1-based inclusive Playlist start bar to audition for both tracks so the exact same musical phrase is compared."),
        ] = None,
        end_bar: Annotated[
            float | None,
            Field(description="Optional 1-based exclusive Playlist end bar to loop during both passes."),
        ] = None,
        backend: Annotated[
            Literal["auto", "wasapi_process", "wasapi", "coreaudio_tap", "input"],
            Field(description="Live capture backend: 'auto' (Windows WASAPI process/endpoint loopback / macOS CoreAudio Process Tap), 'wasapi_process', 'wasapi', 'coreaudio_tap', or 'input'."),
        ] = "auto",
        device: Annotated[
            str | None,
            Field(description="Optional case-insensitive loopback/input device name substring (see `audio_list_loopback_devices`)."),
        ] = None,
        strict_fl_only: Annotated[
            bool,
            Field(description="If True, require process-isolated FL-only live audio capture and refuse desktop/browser fallback (default False)."),
        ] = False,
    ) -> dict[str, Any]:
        """Solo two Mixer tracks one after another, capture their live audio, and detect real per-band spectral masking clashes (20 Hz–16 kHz).

        Unlike `mixer_diagnose` (which inspects built-in 3-band EQ knobs), this tool measures
        actual audio spectra via live loopback capture (no closing FL Studio) across 8 frequency
        bands and reports actionable EQ carving or sidechain ducking suggestions. Automatically
        restores original solo/mute states and transport position afterward.
        """
        report, _ = _pkg()._compare_masking_impl(
            track_a,
            track_b,
            seconds=seconds,
            start_bar=start_bar,
            end_bar=end_bar,
            backend=backend,
            device=device,
            strict_fl_only=strict_fl_only,
        )
        return report

    @tools.write("Auto-Fix Mix Doctor Findings", destructive=True)
    def mixer_auto_fix(
        listen_seconds: Annotated[
            float,
            Field(description="Optional seconds of playback (0 = instant snapshot, 1..120 = held peaks) used by `mixer_diagnose` before selecting fixes."),
        ] = 0.0,
        start_bar: Annotated[
            float | None,
            Field(description="Optional 1-based inclusive Playlist start bar to audition when `listen_seconds > 0`."),
        ] = None,
        end_bar: Annotated[
            float | None,
            Field(description="Optional 1-based exclusive Playlist end bar to loop when `listen_seconds > 0`."),
        ] = None,
        severities: Annotated[
            list[Literal["high", "medium", "low"]] | None,
            Field(description="Finding severities eligible for automatic fixing (default None -> `['high', 'medium']`; pass `['high', 'medium', 'low']` to include gentle cleanup suggestions)."),
        ] = None,
        allow_organize: Annotated[
            bool,
            Field(description="If True, also allow `mixer_organize` restructuring fixes (default False to limit changes to safe level/routing/bypass/EQ fixes)."),
        ] = False,
        max_fixes: Annotated[
            int,
            Field(description="Maximum number of findings to apply in one pass (default 12, >= 1)."),
        ] = 12,
        dry_run: Annotated[
            bool,
            Field(description="If True (default), preview planned fixes and skipped findings without modifying FL; set False to save a checkpoint and execute."),
        ] = True,
    ) -> dict[str, Any]:
        """Run `mixer_diagnose` and preview or apply its safe, actionable fixes in one checkpointed batch.

        Always review the `dry_run=True` preview first. By default fixes only `'high'` and
        `'medium'` findings (clipping faders, dead-end inserts, left-on solos, disabled FX racks,
        overlapping EQ boosts) and leaves structural `mixer_organize` proposals untouched unless
        `allow_organize=True`. Applying saves a mix checkpoint and native FL undo marker first.
        """
        pkg = _pkg()
        diagnosis = mixer_diagnose(listen_seconds=listen_seconds, start_bar=start_bar, end_bar=end_bar)
        plan = pkg.mix_macros.plan_auto_fix(
            diagnosis,
            severities=tuple(severities) if severities is not None else ("high", "medium"),
            allow_organize=allow_organize,
            max_fixes=max_fixes,
        )
        planned = plan["planned"]
        if dry_run or not planned:
            return {
                "ok": True,
                "dry_run": dry_run,
                "summary_before": diagnosis.get("summary"),
                "planned": planned,
                "skipped": plan["skipped"],
            }

        dispatch: dict[str, Any] = {
            "mixer_set_volume_db": tool_refs["mixer_set_volume_db"],
            "mixer_route": tool_refs["mixer_route"],
            "mixer_solo": tool_refs["mixer_solo"],
            "mixer_mute": tool_refs["mixer_mute"],
            "mixer_set_slots_enabled": tool_refs["mixer_set_slots_enabled"],
            "mixer_set_slot": tool_refs["mixer_set_slot"],
            "mixer_set_eq_band": tool_refs["mixer_set_eq_band"],
            "mixer_apply_intent": tool_refs["mixer_apply_intent"],
            "mixer_organize": tool_refs["mixer_organize"],
        }
        needs_full = any(step["tool"] in {"mixer_solo", "mixer_organize"} for step in planned)
        needs_params = any(step["tool"] == "mixer_apply_intent" for step in planned)
        checkpoint = pkg.mix_session.automatic_name("pre-autofix")
        pkg.mix_session.save(
            checkpoint,
            include_plugin_params=needs_params,
            track_indices=None if needs_full else (plan["affected_tracks"] or None),
        )
        pkg.get_client().call("project.saveUndo", name="fLMCP mixer auto-fix")
        results = []
        all_ok = True
        for step in planned:
            fn = dispatch.get(step["tool"])
            if fn is None:
                results.append({**step, "ok": False, "error": f"Unsupported auto-fix tool: {step['tool']}"})
                all_ok = False
                continue
            try:
                outcome = fn(**step["args"])
                step_ok = not (isinstance(outcome, dict) and outcome.get("ok") is False)
                results.append({**step, "ok": step_ok, "result": outcome})
                all_ok = all_ok and step_ok
            except Exception as exc:
                results.append({**step, "ok": False, "error": str(exc)})
                all_ok = False
        return {
            "ok": all_ok,
            "dry_run": False,
            "checkpoint": checkpoint,
            "summary_before": diagnosis.get("summary"),
            "applied": results,
            "skipped": plan["skipped"],
        }

    @tools.write("Analyze Arrangement Sections & Spectrogram", idempotent=True)
    def mixer_analyze_sections(
        audio_path: Annotated[
            str,
            Field(description="Path to the mix bounce to analyze (WAV/FLAC). The file must start at bar 1 when sections are cut by `bpm`."),
        ],
        bpm: Annotated[
            float | None,
            Field(description="Song tempo in BPM (20..400) used to cut sections every `bars_per_section` bars. Required unless `markers` are given."),
        ] = None,
        bars_per_section: Annotated[
            float,
            Field(description="Section length in bars when cutting by `bpm` (integer >= 1, default 8; fractional values are truncated)."),
        ] = 8.0,
        markers: Annotated[
            list[Any] | None,
            Field(description="Optional section start times: seconds (numbers) or dicts with `start_sec`/`time` and `name` (e.g. [{'start_sec': 0, 'name': 'intro'}]). Overrides `bpm` cutting."),
        ] = None,
        reference_path: Annotated[
            str | None,
            Field(description="Optional reference track path; it is cut the same way and compared section by section (mix minus reference)."),
        ] = None,
        spectrogram_png: Annotated[
            str | None,
            Field(description="Optional output `.png` path (must end in `.png` and differ from input audio) for a log-frequency spectrogram of the mix with section lines (1024x384)."),
        ] = None,
        comparison_png: Annotated[
            str | None,
            Field(description="Optional output `.png` path (must end in `.png` and differ from input audio) for a section energy/loudness chart (mix orange, reference cyan, 1024x400)."),
        ] = None,
        overwrite_png: Annotated[
            bool,
            Field(description="If True, allow replacing an existing `.png` file at `spectrogram_png` or `comparison_png`; False (default) refuses overwriting existing files."),
        ] = False,
        include_base64: Annotated[
            bool,
            Field(description="If True, embed the rendered PNGs as base64 strings in the result (renders them in memory even without paths). Default False keeps responses small."),
        ] = False,
    ) -> dict[str, Any]:
        """Analyze per-section loudness (LUFS), dynamics, stereo width and brightness of a bounce, with section contrast flags and optional `.png` chart exports.

        Runs offline without touching FL Studio (writes only optional `.png` output paths when
        supplied, refusing non-`.png` paths, input-audio collisions, and existing files unless
        `overwrite_png=True`). When `.png` paths are written, attaches native MCP `_media` image
        entries so MCP 2.x clients display the spectrogram and comparison charts inline. Use to
        check that drops hit harder than verses and to compare an arrangement's energy curve
        against a reference. Times are seconds. Needs the `[audio]` extra. The result also feeds
        the Session Console's energy curve.
        """
        pkg = _pkg()
        audio_path = str(path_guard.guard_path(audio_path, mode="read", purpose="mix audio", allow_missing=True))
        reference_path = _guard_optional_path(reference_path, mode="read", purpose="reference audio")
        spectrogram_png = _guard_optional_path(spectrogram_png, mode="write", purpose="spectrogram PNG")
        comparison_png = _guard_optional_path(comparison_png, mode="write", purpose="comparison PNG")
        missing = pkg._audio_deps_error()
        if missing:
            return missing
        ears_pro = _get_ears_pro()

        protected = {Path(audio_path).expanduser().resolve()}
        if reference_path:
            protected.add(Path(reference_path).expanduser().resolve())
        for label, out_p in (("spectrogram_png", spectrogram_png), ("comparison_png", comparison_png)):
            if not out_p:
                continue
            target_p = Path(out_p).expanduser().resolve()
            if target_p.suffix.lower() != ".png":
                raise ValueError(f"{label} must end with .png, got {out_p!r}")
            if target_p in protected:
                raise ValueError(f"{label} must not point to an input audio file: {target_p}")
            if target_p.exists() and not overwrite_png:
                raise FileExistsError(
                    f"{label} already exists: {target_p}. Pass overwrite_png=True or choose a new .png path."
                )
        if (spectrogram_png and comparison_png
                and Path(spectrogram_png).expanduser().resolve() == Path(comparison_png).expanduser().resolve()):
            raise ValueError("spectrogram_png and comparison_png must be different files")

        result = ears_pro.analyze_sections(
            audio_path,
            markers=markers,
            bpm=bpm,
            bars_per_section=max(1, int(bars_per_section)),
            reference_path=reference_path,
        )
        renders: dict[str, Any] = {}
        media: list[dict[str, Any]] = []
        if spectrogram_png or include_base64:
            starts = [float(s["start_sec"]) for s in result.get("sections") or [] if s.get("start_sec")]
            renders["spectrogram"] = ears_pro.render_spectrogram_png(
                audio_path, spectrogram_png, markers=starts, return_base64=include_base64,
            )
            spec_out = renders["spectrogram"].get("path")
            if spec_out and Path(spec_out).is_file():
                media.append(pkg.mcp_ux.make_media_entry("image", spec_out, label="Mix Spectrogram"))
        if comparison_png or include_base64:
            renders["comparison"] = ears_pro.render_section_comparison_png(
                result, comparison_png, return_base64=include_base64,
            )
            cmp_out = renders["comparison"].get("path")
            if cmp_out and Path(cmp_out).is_file():
                media.append(pkg.mcp_ux.make_media_entry("image", cmp_out, label="Section Energy Comparison"))
        for render in renders.values():
            if not include_base64:
                render.pop("base64", None)
        if renders:
            result["renders"] = renders
        if media:
            result["_media"] = media
        # Feeds the Session Console's energy curve and gauges; bars when the tempo is known.
        pkg.session_console.record_sections(result, bpm=bpm)
        return result

    @tools.read("Musical & Rhythmic Mix Critique")
    def mixer_critique_mix(
        audio_path: Annotated[
            str | None,
            Field(description="Optional path to an offline bounce/audio file (WAV/FLAC/OGG) to critique. Omit/None to capture live FL Studio audio output."),
        ] = None,
        reference_path: Annotated[
            str | None,
            Field(description="Optional path to a reference audio file (WAV/FLAC/OGG) for comparative musical and rhythmic critique."),
        ] = None,
        bpm: Annotated[
            float | None,
            Field(description="Optional song tempo in BPM (20..400) for bar/16th-note pocket alignment; omit to estimate from audio."),
        ] = None,
        expected_key: Annotated[
            str | None,
            Field(description="Optional expected musical key (e.g. 'C major', 'F# minor', 'Am') to flag out-of-key tonal clashes against; omit to infer."),
        ] = None,
        genre: Annotated[
            str | None,
            Field(description="Optional target genre profile (e.g. 'modern_trap', 'dnb', 'house_club', 'streaming_pop') for low-end phase and mastering context."),
        ] = None,
        duration_sec: Annotated[
            float,
            Field(description="Duration in seconds to capture live FL Studio output when `audio_path` is omitted (0.5 to 60.0, default 8.0)."),
        ] = 8.0,
        strict_fl_audio: Annotated[
            bool,
            Field(description="When capturing live FL audio, require process-isolated FL-only capture and refuse unisolated desktop fallback (default False)."),
        ] = False,
    ) -> dict[str, Any]:
        """Critique sub-bass phase & mono loss, rhythmic groove pocket & swing, tonal clashes, and arrangement impact on a bounce or live FL capture.

        Goes beyond raw LUFS and EQ tilt meters: flags out-of-phase 20–120 Hz sub cancellation,
        kick/808 sustain crowding, 200–450 Hz mud, sloppy micro-timing, off-key tonal clashes
        by bar/timestamp, and static-loop arrangement fatigue, with actionable fLMCP tool
        recommendations. Pass `audio_path` for offline analysis without touching FL Studio, or
        omit it to audition and capture live FL Studio audio automatically. Needs the `[audio]` extra.
        """
        pkg = _pkg()
        audio_path = _guard_optional_path(audio_path, mode="read", purpose="mix audio")
        reference_path = _guard_optional_path(reference_path, mode="read", purpose="reference audio")
        missing = pkg._audio_deps_error()
        if missing:
            return missing
        mc = getattr(pkg, "musical_critique", None)
        if mc is None:
            from ... import musical_critique as mc

        mc._validate_bpm(bpm)
        if expected_key is not None:
            mc._parse_key(expected_key)

        if reference_path is not None and not Path(reference_path).is_file():
            return {"ok": False, "error": f"reference_path not found: {reference_path}"}

        if audio_path is not None:
            if not Path(audio_path).is_file():
                return {"ok": False, "error": f"audio_path not found: {audio_path}"}
            res = mc.critique_audio(
                audio_path,
                reference_path=reference_path,
                bpm=bpm,
                expected_key=expected_key,
                genre=genre,
            )
            res["mode"] = "offline_file"
            return res

        if isinstance(duration_sec, bool) or not math.isfinite(duration_sec) or not 0.5 <= duration_sec <= 60.0:
            raise ValueError("duration_sec must be finite and between 0.5 and 60.0")

        client = pkg.get_client()
        cap, section, started = pkg._capture_live_section(
            client,
            duration_sec,
            strict_fl_only=strict_fl_audio,
        )
        wav = Path(cap["path"])
        try:
            samples, sr = mc.load_audio_samples(wav)
            res = mc.critique_samples(
                samples,
                sr,
                reference_path=reference_path,
                bpm=bpm,
                expected_key=expected_key,
                genre=genre,
            )
            res["mode"] = "live_capture"
            res["section"] = section
            res["started_playback"] = started
            res["capture"] = cap
            if isinstance(cap.get("capture_provenance"), dict):
                res["capture_provenance"] = cap["capture_provenance"]
            return res
        finally:
            if cap.get("temporary"):
                wav.unlink(missing_ok=True)
                cap["path"] = None
