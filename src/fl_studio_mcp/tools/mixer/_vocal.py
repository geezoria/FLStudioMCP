"""Vocal production chain and vocal-vs-beat balance mixer tools."""

from __future__ import annotations

import logging
import math
from pathlib import Path
from typing import Annotated, Any, Callable, Literal

from pydantic import Field

from ._helpers import _guard_optional_path, _pkg

log = logging.getLogger(__name__)


def register(tools: Any, *, refs: dict[str, Callable[..., Any]] | None = None) -> None:
    tool_refs = refs if refs is not None else {}

    @tools.write("Plan or Apply Vocal Production Chain", destructive=True)
    def mixer_vocal_chain(
        track: Annotated[
            int,
            Field(description="Target 0-based Mixer track index for the vocal chain (1..N = vocal insert track; 0 = Master)."),
        ],
        style: Annotated[
            Literal["modern_pop", "rap_dry", "airy_rnb", "radio_podcast", "aggressive_trap"],
            Field(description="Vocal production style preset: 'modern_pop' (default), 'rap_dry', 'airy_rnb', 'radio_podcast', or 'aggressive_trap'."),
        ] = "modern_pop",
        key: Annotated[
            str | None,
            Field(description="Optional musical key root for Pitcher pitch correction (e.g. 'C', 'F#', 'Bb', or 'A minor')."),
        ] = None,
        scale: Annotated[
            str | None,
            Field(description="Optional musical scale for Pitcher (e.g. 'major', 'minor', 'chromatic', 'harmonic_minor', 'pentatonic_minor')."),
        ] = None,
        pitch_correction: Annotated[
            bool,
            Field(description="If True (default), include FL Studio's Pitcher pitch-correction stage at the start of the chain."),
        ] = True,
        pitch_speed: Annotated[
            Literal["subtle", "natural", "tight", "fast", "hard"],
            Field(description="Pitcher retune speed preset: 'subtle', 'natural' (default), 'tight', 'fast', or 'hard'."),
        ] = "natural",
        audio_path: Annotated[
            str | None,
            Field(description="Optional path to an isolated vocal audio file (WAV/FLAC) to measure 4–10 kHz sibilance and crest factor for automatic de-esser and compressor calibration."),
        ] = None,
        measure_seconds: Annotated[
            float,
            Field(description="Optional live capture duration (0.5..30.0 s) to solo `track` and measure sibilance/crest live when `audio_path` is omitted; 0.0 (default) skips live capture."),
        ] = 0.0,
        strict_fl_only: Annotated[
            bool,
            Field(description="When `measure_seconds > 0`, require process-isolated FL-only live audio capture (default True)."),
        ] = True,
        auto_load: Annotated[
            bool,
            Field(description="When `dry_run=False`, load each stage's FL stock plugin into the next free FX slot (default True); if False, reuse matching already-loaded slots only."),
        ] = True,
        dry_run: Annotated[
            bool,
            Field(description="If True (default), return the calibrated vocal chain plan and optional sibilance report without modifying FL Studio; set False to save a scoped checkpoint and apply."),
        ] = True,
    ) -> dict[str, Any]:
        """Plan or apply a calibrated FL Studio stock vocal production chain (Pitcher, cleanup EQ2, targeted de-esser, Fruity Limiter compressor, presence/air EQ2, and send specs).

        When `audio_path` is supplied (or `measure_seconds > 0` solos `track` for live FL-only
        capture), measures 4–10 kHz sibilance peak frequency, severity, and crest factor via
        `vocal_engine.measure_vocal_sibilance` to tune the de-esser center/cut and compressor
        threshold/ratio/attack/release automatically. With `dry_run=False`, saves a scoped
        checkpoint on `track`, loads requested stock effects (`auto_load=True`), writes verified
        real-unit parameters (and best-effort fuzzy targets for Pitcher/Maximus), and returns
        per-stage verification results. Always preview with `dry_run=True` first.
        """
        pkg = _pkg()
        audio_path = _guard_optional_path(audio_path, mode="read", purpose="vocal audio")
        if isinstance(track, bool) or track < 0:
            raise ValueError("track must be a mixer track index >= 0")
        if isinstance(measure_seconds, bool) or not math.isfinite(measure_seconds) or measure_seconds < 0.0 or measure_seconds > 30.0:
            raise ValueError("measure_seconds must be finite and between 0.0 and 30.0")
        if 0.0 < measure_seconds < 0.5:
            raise ValueError("measure_seconds must be 0.0 or between 0.5 and 30.0")

        sibilance: dict[str, Any] | None = None
        measure_restore_warnings: list[str] = []
        if audio_path is not None:
            missing = pkg._audio_deps_error()
            if missing:
                return missing
            if not Path(audio_path).expanduser().is_file():
                return {"ok": False, "error": f"audio_path not found: {audio_path}"}
            sibilance = pkg.vocal_engine.measure_vocal_sibilance(audio_path)
        elif measure_seconds > 0.0:
            missing = pkg._audio_deps_error()
            if missing:
                return missing
            if track <= 0:
                raise ValueError("Live vocal solo measurement requires an insert track index (>= 1)")
            client = pkg.get_client()
            layout = client.call("mixer.allTracks", include_empty=True).get("tracks") or []
            by_idx = {t["index"]: t for t in layout}
            if track not in by_idx:
                raise ValueError(f"Mixer track {track} is out of range for this project")
            orig_states = {t["index"]: (bool(t.get("is_muted")), bool(t.get("is_solo"))) for t in layout}
            cap: dict[str, Any] | None = None
            last_soloed: int | None = None
            try:
                last_soloed = track  # before the call: a raised-but-applied solo must be undone
                client.call("mixer.solo", track=track, solo=True)
                cap, _, _ = pkg._capture_live_section(
                    client, measure_seconds, strict_fl_only=strict_fl_only,
                )
                if cap.get("silent_capture"):
                    return {
                        "ok": False,
                        "track": track,
                        "dry_run": dry_run,
                        "error": f"Captured digital silence on vocal track {track}; ensure the vocal plays during audition.",
                    }
                sibilance = pkg.vocal_engine.measure_vocal_sibilance(cap["path"])
            finally:
                measure_restore_warnings = pkg._restore_solo_mute(client, orig_states, last_soloed)
                if cap and cap.get("temporary") and cap.get("path"):
                    Path(str(cap["path"])).unlink(missing_ok=True)

        plan = pkg.vocal_engine.plan_vocal_chain(
            style=style,
            key=key,
            scale=scale,
            pitch_correction=pitch_correction,
            pitch_speed=pitch_speed,
            sibilance_metrics=sibilance,
        )
        if dry_run:
            preview: dict[str, Any] = {
                **plan,
                "track": track,
                "dry_run": True,
                "applied": False,
                "auto_load": auto_load,
            }
            if sibilance is not None:
                preview["sibilance"] = sibilance
            if measure_restore_warnings:
                preview["restore_warnings"] = measure_restore_warnings
            return preview

        client = pkg.get_client()
        existing_slots = (client.call("mixer.fxSlots", track=track) or {}).get("slots") or []
        checkpoint = pkg.mix_session.automatic_name("pre-vocal-chain")
        pkg.mix_session.save(checkpoint, include_plugin_params=True, track_indices=[track])
        restore_hint = f"mix_checkpoint_restore('{checkpoint}')"

        applied_stages: list[dict[str, Any]] = []
        used_slots: set[int] = set()

        def _apply_exact_params(loc: dict[str, Any], params_map: dict[str, Any]) -> list[dict[str, Any]]:
            rows: list[dict[str, Any]] = []
            for pname, target_val in params_map.items():
                row: dict[str, Any] = {
                    "param": pname,
                    "target": target_val if isinstance(target_val, str) else target_val.get("display"),
                }
                try:
                    found = client.call("plugins.findParam", **loc, name_contains=pname)
                    matches = [
                        m for m in (found.get("matches") or [])
                        if str(m.get("name", "")).casefold() == pname.casefold()
                    ]
                    if len(matches) != 1:
                        row.update(verified=False, error="No unique parameter with this name")
                    else:
                        written = pkg.fx_chains.write_parameter(client, loc, matches[0]["idx"], target_val)
                        row.update(
                            verified=bool(written.get("verified")),
                            value_string=(written.get("readback") or {}).get(
                                "value_string", written.get("value_string"),
                            ),
                        )
                        if written.get("error"):
                            row["error"] = written["error"]
                except Exception as exc:  # noqa: BLE001
                    row.update(verified=False, error=str(exc))
                rows.append(row)
            return rows

        def _apply_fuzzy_targets(loc: dict[str, Any], targets: list[dict[str, Any]]) -> list[dict[str, Any]]:
            rows: list[dict[str, Any]] = []
            for tspec in targets:
                lname = str(tspec.get("logical_name") or "")
                substrings = list(tspec.get("search_substrings") or ([lname] if lname else []))
                matched_param: dict[str, Any] | None = None
                ambiguous: list[str] = []
                for needle in substrings:
                    try:
                        found = client.call("plugins.findParam", **loc, name_contains=needle)
                    except Exception:
                        continue
                    matches = [m for m in (found.get("matches") or []) if isinstance(m, dict)]
                    if not matches:
                        continue
                    # 1. Exact case-insensitive name match wins.
                    exact = [m for m in matches if str(m.get("name", "")).strip().casefold() == needle.strip().casefold()]
                    if len(exact) == 1:
                        matched_param = exact[0]
                        break
                    # 2. Otherwise only a *unique* substring match is trusted.
                    if len(matches) == 1:
                        matched_param = matches[0]
                        break
                    for m in exact or matches:
                        mname = str(m.get("name", ""))
                        if mname not in ambiguous:
                            ambiguous.append(mname)
                if matched_param is None:
                    skipped_row: dict[str, Any] = {
                        "logical_name": lname,
                        "matched": False,
                        "verified": False,
                        "best_effort": True,
                        "skipped": True,
                    }
                    if ambiguous:
                        skipped_row["ambiguous_matches"] = ambiguous[:8]
                    rows.append(skipped_row)
                    continue
                pid = matched_param["idx"]
                pname = str(matched_param.get("name") or lname)
                row: dict[str, Any] = {
                    "logical_name": lname,
                    "param": pname,
                    "matched": True,
                    "best_effort": True,
                }
                try:
                    if tspec.get("value_normalized") is not None:
                        val = float(tspec["value_normalized"])
                        client.call("plugins.setParam", **loc, param=pid, value=val)
                        rb = client.call("plugins.getParam", **loc, param=pid)
                        row.update(
                            value=val,
                            value_string=rb.get("value_string"),
                            verified=rb.get("ok") is not False,
                        )
                    elif tspec.get("display_hint"):
                        written = pkg.fx_chains.write_parameter(client, loc, pid, str(tspec["display_hint"]))
                        row.update(
                            target=str(tspec["display_hint"]),
                            verified=bool(written.get("verified")),
                            value_string=(written.get("readback") or {}).get(
                                "value_string", written.get("value_string"),
                            ),
                        )
                except Exception as exc:  # noqa: BLE001
                    row.update(verified=False, error=str(exc))
                rows.append(row)
            return rows

        load_effect = tool_refs["mixer_load_effect"]
        set_slot = tool_refs["mixer_set_slot"]
        try:
            client.call("project.saveUndo", name=f"fLMCP vocal chain ({style})")
            for stage in plan["chain"]:
                plugin_name = str(stage["plugin"])
                best_effort = bool(stage.get("best_effort"))
                role = str(stage.get("role") or "")
                use_fallback = False
                slot: int | None = None
                loaded_flag = False

                if auto_load:
                    try:
                        got = load_effect(track, plugin_name)
                    except Exception as exc:  # noqa: BLE001
                        got = {"ok": False, "error": str(exc)}
                    new = got.get("loaded") or []
                    if got.get("ok") and len(new) == 1:
                        slot = int(new[0]["slot"])
                        loaded_flag = True
                    elif stage.get("fallback_plugin") and stage.get("fallback_params"):
                        fb_plugin = str(stage["fallback_plugin"])
                        try:
                            fb_got = load_effect(track, fb_plugin)
                        except Exception as exc:  # noqa: BLE001
                            fb_got = {"ok": False, "error": str(exc)}
                        fb_new = fb_got.get("loaded") or []
                        if fb_got.get("ok") and len(fb_new) == 1:
                            plugin_name = fb_plugin
                            slot = int(fb_new[0]["slot"])
                            loaded_flag = True
                            use_fallback = True
                        else:
                            applied_stages.append({
                                "role": role,
                                "plugin": plugin_name,
                                "ok": best_effort,
                                "skipped": True,
                                "best_effort": best_effort,
                                "error": f"Could not load {plugin_name} or fallback {fb_plugin}",
                                "load": got,
                            })
                            continue
                    else:
                        entry: dict[str, Any] = {
                            "role": role,
                            "plugin": plugin_name,
                            "ok": best_effort,
                            "skipped": True,
                            "best_effort": best_effort,
                            "load": got,
                        }
                        if best_effort:
                            entry["warning"] = f"Skipped best-effort plugin {plugin_name}: {got.get('error') or 'load failed'}"
                        else:
                            entry["error"] = f"Could not load {plugin_name} on mixer track {track}"
                        applied_stages.append(entry)
                        continue
                else:
                    match = next(
                        (
                            s for s in existing_slots
                            if s.get("valid")
                            and str(s.get("name") or "").casefold() == plugin_name.casefold()
                            and int(s["slot"]) not in used_slots
                        ),
                        None,
                    )
                    if match is None:
                        entry = {
                            "role": role,
                            "plugin": plugin_name,
                            "ok": best_effort,
                            "skipped": True,
                            "best_effort": best_effort,
                        }
                        msg = f"{plugin_name} is not loaded on mixer track {track} and auto_load=False"
                        entry["warning" if best_effort else "error"] = msg
                        applied_stages.append(entry)
                        continue
                    slot = int(match["slot"])

                assert slot is not None
                used_slots.add(slot)
                loc = {"index": track, "slot": slot, "location": "mixer"}
                if use_fallback:
                    param_rows = _apply_exact_params(loc, stage["fallback_params"])
                    stage_ok = all(r.get("verified") for r in param_rows)
                elif stage.get("param_matching") == "find_param_case_insensitive" and stage.get("param_targets"):
                    param_rows = _apply_fuzzy_targets(loc, stage["param_targets"])
                    fuzzy_applied = sum(1 for r in param_rows if r.get("matched") and r.get("verified"))
                    stage_ok = fuzzy_applied > 0
                else:
                    param_rows = _apply_exact_params(loc, stage.get("params") or {})
                    stage_ok = all(r.get("verified") for r in param_rows)

                mix_val = float(stage.get("mix", 1.0))
                try:
                    set_slot(track, slot, enabled=True, mix=mix_val)
                except Exception:
                    log.debug("mixer_set_slot failed on track %s slot %s", track, slot, exc_info=True)

                applied_stages.append({
                    "role": role,
                    "plugin": plugin_name,
                    "slot": slot,
                    "loaded": loaded_flag,
                    "used_fallback": use_fallback,
                    "best_effort": best_effort and not use_fallback,
                    "ok": stage_ok,
                    "parameters": param_rows,
                })
        except Exception as exc:  # noqa: BLE001
            err_out: dict[str, Any] = {
                **plan,
                "ok": False,
                "track": track,
                "dry_run": False,
                "applied": any(not s.get("skipped") for s in applied_stages),
                "checkpoint": checkpoint,
                "undo_hint": restore_hint,
                "applied_stages": applied_stages,
                "error": f"{type(exc).__name__}: {exc}",
            }
            if sibilance is not None:
                err_out["sibilance"] = sibilance
            return err_out

        out: dict[str, Any] = {
            **plan,
            "ok": all(s.get("ok") for s in applied_stages),
            "track": track,
            "dry_run": False,
            "applied": any(not s.get("skipped") for s in applied_stages),
            "checkpoint": checkpoint,
            "undo_hint": restore_hint,
            "applied_stages": applied_stages,
        }
        if sibilance is not None:
            out["sibilance"] = sibilance
        if measure_restore_warnings:
            out["restore_warnings"] = measure_restore_warnings
        return out

    @tools.read("Measure Vocal vs Beat Balance")
    def mixer_vocal_balance(
        vocal_audio_path: Annotated[
            str | None,
            Field(description="Optional path to an isolated vocal audio file (WAV/FLAC/MP3) for offline vocal-vs-beat balance analysis (pair with `beat_audio_path`)."),
        ] = None,
        beat_audio_path: Annotated[
            str | None,
            Field(description="Optional path to a beat/instrumental audio file (WAV/FLAC/MP3) for offline analysis (pair with `vocal_audio_path`)."),
        ] = None,
        vocal_track: Annotated[
            int | None,
            Field(description="Optional 1-based Mixer insert track index carrying the vocal for live solo capture when file paths are omitted."),
        ] = None,
        beat_tracks: Annotated[
            list[int] | None,
            Field(description="Optional list of 1-based Mixer insert track indices forming the beat/instrumental; omit with `vocal_track` to capture all active non-vocal tracks by muting `vocal_track`."),
        ] = None,
        style: Annotated[
            Literal["modern_pop", "rap_dry", "airy_rnb", "radio_podcast", "aggressive_trap"],
            Field(description="Vocal-to-beat balance style target: 'modern_pop' (default), 'rap_dry', 'airy_rnb', 'radio_podcast', or 'aggressive_trap'."),
        ] = "modern_pop",
        seconds: Annotated[
            float,
            Field(description="Live capture duration in seconds per soloed pass when capturing from FL Studio (0.5..30.0, default 4.0)."),
        ] = 4.0,
        start_bar: Annotated[
            float | None,
            Field(description="Optional 1-based inclusive Playlist start bar to audition for both vocal and beat live passes."),
        ] = None,
        end_bar: Annotated[
            float | None,
            Field(description="Optional 1-based exclusive Playlist end bar to loop during both live passes."),
        ] = None,
        strict_fl_only: Annotated[
            bool,
            Field(description="When capturing live from FL Studio, require process-isolated FL-only live audio capture (default True)."),
        ] = True,
    ) -> dict[str, Any]:
        """Measure vocal short-term LUFS and 1–4 kHz presence against the beat, returning exact vocal fader shift (dB) and beat pocket carve frequency.

        Works in two modes: (1) offline on two audio files (`vocal_audio_path` and
        `beat_audio_path`) without touching FL Studio, or (2) live in FL Studio by soloing
        `vocal_track` vs. `beat_tracks` (or muting `vocal_track` to hear the rest of the mix),
        capturing FL-only live audio, and unconditionally restoring original solo/mute and
        transport state in `finally`. Requires the `[audio]` extra.
        """
        pkg = _pkg()
        vocal_audio_path = _guard_optional_path(vocal_audio_path, mode="read", purpose="vocal audio")
        beat_audio_path = _guard_optional_path(beat_audio_path, mode="read", purpose="beat audio")
        missing = pkg._audio_deps_error()
        if missing:
            return missing

        if vocal_audio_path is not None or beat_audio_path is not None:
            if not vocal_audio_path or not beat_audio_path:
                raise ValueError(
                    "Provide both vocal_audio_path and beat_audio_path for offline file analysis, "
                    "or omit both and supply vocal_track for live capture."
                )
            if not Path(vocal_audio_path).expanduser().is_file():
                return {"ok": False, "error": f"vocal_audio_path not found: {vocal_audio_path}"}
            if not Path(beat_audio_path).expanduser().is_file():
                return {"ok": False, "error": f"beat_audio_path not found: {beat_audio_path}"}
            report = pkg.vocal_engine.measure_vocal_balance(vocal_audio_path, beat_audio_path, style=style)
            return {**report, "mode": "offline_files"}

        if vocal_track is None or isinstance(vocal_track, bool) or vocal_track <= 0:
            raise ValueError(
                "Provide vocal_audio_path and beat_audio_path, or a 1-based vocal_track (>= 1) for live capture."
            )
        if isinstance(seconds, bool) or not math.isfinite(seconds) or not 0.5 <= seconds <= 30.0:
            raise ValueError("seconds must be finite and between 0.5 and 30.0")

        client = pkg.get_client()
        layout = client.call("mixer.allTracks", include_empty=True).get("tracks") or []
        by_idx = {t["index"]: t for t in layout}
        if vocal_track not in by_idx:
            raise ValueError(f"vocal_track {vocal_track} is out of range for this project's Mixer")

        resolved_beat: list[int] | None = None
        if beat_tracks is not None:
            if not beat_tracks:
                raise ValueError("beat_tracks must be a non-empty list of 1-based insert indices or None")
            resolved_beat = []
            seen: set[int] = set()
            for raw_t in beat_tracks:
                if isinstance(raw_t, bool) or not isinstance(raw_t, int) or raw_t <= 0:
                    raise ValueError(f"beat_tracks must contain 1-based insert indices (>= 1), got {raw_t!r}")
                if raw_t not in by_idx:
                    raise ValueError(f"Beat track {raw_t} is out of range for this project's Mixer")
                if raw_t == vocal_track:
                    raise ValueError("beat_tracks must not include vocal_track")
                if raw_t not in seen:
                    seen.add(raw_t)
                    resolved_beat.append(raw_t)

        orig_states = {t["index"]: (bool(t.get("is_muted")), bool(t.get("is_solo"))) for t in layout}
        last_soloed: int | None = None
        cap_vox: dict[str, Any] | None = None
        cap_beat: dict[str, Any] | None = None
        out: dict[str, Any] | None = None
        pass_warnings: list[str] = []

        try:
            # Pass 1: Solo vocal track.
            last_soloed = vocal_track  # before the call: a raised-but-applied solo must be undone
            client.call("mixer.solo", track=vocal_track, solo=True)
            cap_vox, _, _ = pkg._capture_live_section(
                client, seconds, start_bar=start_bar, end_bar=end_bar, strict_fl_only=strict_fl_only,
            )

            # Pass 2: Isolate beat tracks (or mute vocal track while restoring original mix mutes).
            client.call("mixer.solo", track=vocal_track, solo=False)
            last_soloed = None
            if resolved_beat is not None:
                last_soloed = resolved_beat[0]
                client.call("mixer.solo", track=resolved_beat[0], solo=True)
                if len(resolved_beat) > 1:
                    unmute_edits = [
                        ("mixer.mute", {"track": idx, "muted": False})
                        for idx in resolved_beat[1:]
                    ]
                    unmute_edits.append(("mixer.mute", {"track": vocal_track, "muted": True}))
                    pass_warnings.extend(pkg._call_batch_checked(client, unmute_edits))
            else:
                # The rest of the mix as the user set it up: original solos, then original
                # mutes, with only the vocal track muted.
                restore_mix: list[tuple[str, dict[str, Any]]] = [
                    ("mixer.solo", {"track": idx, "solo": True})
                    for idx, (_muted, soloed) in sorted(orig_states.items())
                    if soloed and idx != vocal_track
                ]
                restore_mix.extend(
                    ("mixer.mute", {"track": idx, "muted": (True if idx == vocal_track else muted)})
                    for idx, (muted, _soloed) in sorted(orig_states.items())
                )
                pass_warnings.extend(pkg._call_batch_checked(client, restore_mix))

            cap_beat, _, _ = pkg._capture_live_section(
                client, seconds, start_bar=start_bar, end_bar=end_bar, strict_fl_only=strict_fl_only,
            )

            if cap_vox.get("silent_capture") or cap_beat.get("silent_capture"):
                out = {
                    "ok": False,
                    "mode": "live_capture",
                    "vocal_track": vocal_track,
                    "beat_tracks": resolved_beat,
                    "silent_vocal": bool(cap_vox.get("silent_capture")),
                    "silent_beat": bool(cap_beat.get("silent_capture")),
                    "error": "Captured digital silence on vocal or beat pass; ensure both play in the audited section.",
                }
                if pass_warnings:
                    out["setup_warnings"] = pass_warnings
                return out  # the finally block still attaches restore_warnings

            report = pkg.vocal_engine.measure_vocal_balance(cap_vox["path"], cap_beat["path"], style=style)
            for act in report.get("recommended_actions") or []:
                if act.get("target") == "vocal_track":
                    act["track"] = vocal_track
                elif act.get("target") == "beat_bus" and resolved_beat and len(resolved_beat) == 1:
                    act["track"] = resolved_beat[0]
            out = {
                **report,
                "mode": "live_capture",
                "vocal_track": vocal_track,
                "beat_tracks": resolved_beat,
                "seconds_per_pass": seconds,
            }
            if isinstance(cap_vox.get("capture_provenance"), dict) or isinstance(cap_beat.get("capture_provenance"), dict):
                out["capture_provenance"] = {
                    "vocal": cap_vox.get("capture_provenance"),
                    "beat": cap_beat.get("capture_provenance"),
                }
            if pass_warnings:
                out["setup_warnings"] = pass_warnings
            return out
        finally:
            balance_warnings = pkg._restore_solo_mute(client, orig_states, last_soloed)
            if balance_warnings and isinstance(out, dict):
                out["restore_warnings"] = balance_warnings
            for cap in (cap_vox, cap_beat):
                if cap and cap.get("temporary") and cap.get("path"):
                    Path(str(cap["path"])).unlink(missing_ok=True)
