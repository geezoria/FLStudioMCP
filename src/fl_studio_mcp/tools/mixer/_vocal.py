"""Vocal production chain and vocal-vs-beat balance mixer tools."""

from __future__ import annotations

import logging
import math
from pathlib import Path
from typing import Annotated, Any, Callable, Literal

from pydantic import Field

from ._helpers import _guard_optional_path, _pkg

log = logging.getLogger(__name__)


def _send_level_norm(send_spec: dict[str, Any], vocal_engine_mod: Any) -> float:
    """Resolve normalized 0..1 FL send level from a send spec (`send_level` or `send_level_db`)."""
    raw_norm = send_spec.get("send_level")
    if isinstance(raw_norm, (int, float)) and not isinstance(raw_norm, bool) and math.isfinite(float(raw_norm)):
        return round(max(0.0, min(1.0, float(raw_norm))), 4)
    db_val = float(send_spec.get("send_level_db", -14.0))
    conv = getattr(vocal_engine_mod, "_send_level_from_db", None)
    if callable(conv):
        return float(conv(db_val))
    if not math.isfinite(db_val) or db_val <= -60.0:
        return 0.0
    curve = 2.9974
    pos = math.log1p((10.0 ** (db_val / 20.0)) * math.expm1(curve * 0.8)) / curve
    return round(max(0.0, min(1.0, pos)), 4)


def _allocate_return_tracks(
    client: Any,
    source_track: int,
    count: int,
) -> list[int | None]:
    """Allocate up to `count` unused, uncustomized insert track indices for vocal sends."""
    if count <= 0:
        return []
    layout = client.call("mixer.allTracks", include_empty=True, layout=True) or {}
    tracks = layout.get("tracks") or []
    channels = (client.call("channels.all") or {}).get("channels") or []
    occupied: set[int] = {0, source_track}
    for ch in channels:
        if isinstance(ch, dict) and isinstance(ch.get("fx_track"), int):
            occupied.add(int(ch["fx_track"]))
    for tr in tracks:
        if not isinstance(tr, dict):
            continue
        for dst in tr.get("sends") or ():
            if isinstance(dst, int) and dst != 0:
                occupied.add(dst)

    allocated: list[int | None] = []
    for _ in range(count):
        chosen: int | None = None
        for tr in tracks:
            if not isinstance(tr, dict):
                continue
            idx = tr.get("index")
            if isinstance(idx, bool) or not isinstance(idx, int) or idx <= 0 or idx in occupied:
                continue
            name = str(tr.get("name") or "")
            default_name = name in ("", f"Insert {idx}")
            if default_name and not tr.get("customized") and not tr.get("slots"):
                chosen = idx
                occupied.add(idx)
                break
        allocated.append(chosen)
    return allocated


def _track_volume_db(track_info: dict[str, Any] | None) -> float | None:
    if not isinstance(track_info, dict):
        return None
    val = track_info.get("volume_db")
    if isinstance(val, (int, float)) and not isinstance(val, bool) and math.isfinite(float(val)):
        return float(val)
    return None


def register(tools: Any, *, refs: dict[str, Callable[..., Any]] | None = None) -> None:
    tool_refs = refs if refs is not None else {}

    @tools.write("Plan or Apply Vocal Production Chain", destructive=True)
    def mixer_vocal_chain(
        track: Annotated[
            int,
            Field(description="Target 0-based Mixer track index for the vocal chain (1..N = vocal insert track; 0 = Master)."),
        ],
        style: Annotated[
            str,
            Field(
                description=(
                    "Vocal style: 'modern_pop' (default), 'rap_dry', 'airy_rnb', 'radio_podcast', "
                    "'aggressive_trap', 'intimate_acoustic', 'rock', or aliases ('pop', 'rap', "
                    "'rnb', 'r&b', 'acoustic', 'indie', 'folk', 'podcast', 'trap', 'rock_vocal')."
                ),
            ),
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
        wire_sends: Annotated[
            bool,
            Field(description="When `dry_run=False`, also allocate and configure HPF/LPF Vox Plate Reverb and 1/4-Note Delay parallel return tracks via `mixer.route` and `mixer.setSendLevel`, reporting them in `wired_sends` (default False)."),
        ] = False,
    ) -> dict[str, Any]:
        """Plan or apply a calibrated FL Studio stock vocal production chain (Pitcher, consolidated cleanup/tone EQ2, targeted de-esser with calibrated Q width, Fruity Limiter compressor, and optional wired HPF/LPF reverb & delay sends).

        When `audio_path` is supplied (or `measure_seconds > 0` solos `track` for live FL-only
        capture), measures 4–10 kHz sibilance peak frequency, severity, and crest factor via
        `vocal_engine.measure_vocal_sibilance` to tune the de-esser center/cut/Q-width and
        compressor threshold/ratio/attack/release automatically while keeping the vocal insert
        at <= 4 FX slots. With `dry_run=False`, saves a scoped checkpoint on `track` (and any
        allocated return tracks when `wire_sends=True`), loads requested stock effects
        (`auto_load=True`), writes verified real-unit parameters, and optionally wires parallel
        HPF/LPF reverb and 1/4-note delay return tracks. Always preview with `dry_run=True` first.
        """
        pkg = _pkg()
        audio_path = _guard_optional_path(audio_path, mode="read", purpose="vocal audio")
        if isinstance(track, bool) or track < 0:
            raise ValueError("track must be a mixer track index >= 0")
        if isinstance(measure_seconds, bool) or not math.isfinite(measure_seconds) or measure_seconds < 0.0 or measure_seconds > 30.0:
            raise ValueError("measure_seconds must be finite and between 0.0 and 30.0")
        if 0.0 < measure_seconds < 0.5:
            raise ValueError("measure_seconds must be 0.0 or between 0.5 and 30.0")
        validate_style = getattr(pkg.vocal_engine, "_validate_style", None)
        if callable(validate_style):
            style = validate_style(style)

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
                "wire_sends": bool(wire_sends),
            }
            if sibilance is not None:
                preview["sibilance"] = sibilance
            if measure_restore_warnings:
                preview["restore_warnings"] = measure_restore_warnings
            return preview

        client = pkg.get_client()
        existing_slots = (client.call("mixer.fxSlots", track=track) or {}).get("slots") or []
        planned_sends = list(plan.get("sends") or [])
        allocated_returns: list[int | None] = []
        if wire_sends and track >= 1 and planned_sends:
            allocated_returns = _allocate_return_tracks(client, track, len(planned_sends))
        cp_tracks = [track, *(r for r in allocated_returns if r is not None)]
        checkpoint = pkg.mix_session.automatic_name("pre-vocal-chain")
        pkg.mix_session.save(checkpoint, include_plugin_params=True, track_indices=cp_tracks)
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

        def _apply_fuzzy_targets(loc: dict[str, Any], targets: list[dict[str, Any]], expected_name: str) -> list[dict[str, Any]]:
            from ...plugin_reads import matches_normalized, require_normalized

            rows: list[dict[str, Any]] = []
            for tspec in targets:
                lname = str(tspec.get("logical_name") or "")
                substrings = list(tspec.get("search_substrings") or ([lname] if lname else []))
                matched_param: dict[str, Any] | None = None
                ambiguous: list[str] = []
                for needle in substrings:
                    try:
                        found = client.call("plugins.findParam", **loc, name_contains=needle, include_count=True)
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
                        require_normalized(val, pid)
                        require_normalized(matched_param.get("value"), pid)
                        row["value"] = val
                        address = dict(loc, param=pid, expected_name=expected_name, expected_label=pname)
                        if "total" in found:
                            address["expected_count"] = found["total"]
                        written = client.call("plugins.setParam", **address, value=val)
                        if (written.get("ok") is False or written.get("error")
                                or "value" not in written and written.get("ok") is not True):
                            raise ValueError(written.get("error") or "Parameter write not acknowledged")
                        if written.get("warning"):
                            row["warning"] = written["warning"]
                        rb = client.call("plugins.getParam", **address)
                        if rb.get("ok") is False or rb.get("error"):
                            raise ValueError(rb.get("error") or "Parameter readback failed")
                        row["value_string"] = rb.get("value_string")
                        if rb.get("warning"):
                            row["warning"] = rb["warning"]
                        actual = rb.get("value")
                        require_normalized(actual, pid)
                        row["readback"] = actual
                        # Pitcher 26.2.3 truncates Correction Speed to 8 bits
                        # plus the endpoint. Do not widen other controls' tolerance.
                        speed_step = (expected_name.casefold() == "pitcher" and lname == "speed"
                                      and pname.strip().casefold() == "correction speed"
                                      and actual == int(val * 256) / 256)
                        if not speed_step and not matches_normalized(actual, val):
                            raise ValueError(f"Requested {val}, read {actual}. Check {pname} before retrying.")
                        row["verified"] = True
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
        wired_sends: list[dict[str, Any]] = []
        send_warnings: list[str] = []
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
                fuzzy = not use_fallback and stage.get("param_matching") == "find_param_case_insensitive" and stage.get("param_targets")
                if use_fallback:
                    param_rows = _apply_exact_params(loc, stage["fallback_params"])
                    stage_ok = all(r.get("verified") for r in param_rows)
                elif fuzzy:
                    expected_name = plugin_name if auto_load else match["name"]
                    param_rows = _apply_fuzzy_targets(loc, stage["param_targets"], expected_name)
                    matched = [r for r in param_rows if r.get("matched")]
                    stage_ok = bool(matched) and all(r.get("verified") for r in matched)
                else:
                    param_rows = _apply_exact_params(loc, stage.get("params") or {})
                    stage_ok = all(r.get("verified") for r in param_rows)

                mix_val = float(stage.get("mix", 1.0))
                slot_error = None
                try:
                    if not fuzzy:
                        set_slot(track, slot, enabled=True, mix=mix_val)
                    elif stage_ok:
                        state = client.call("mixer.setSlot", track=track, slot=slot, enabled=True,
                                            mix=mix_val, expected_name=expected_name)
                        if state.get("ok") is False:
                            raise ValueError(state.get("error") or "Could not enable FX slot")
                except Exception as exc:
                    slot_error = str(exc)
                    stage_ok = False

                applied_stages.append({
                    "role": role,
                    "plugin": plugin_name,
                    "slot": slot,
                    "loaded": loaded_flag,
                    "used_fallback": use_fallback,
                    "best_effort": best_effort and not use_fallback,
                    "ok": stage_ok,
                    **({"error": slot_error} if slot_error else {}),
                    "parameters": param_rows,
                })

            if wire_sends:
                if track == 0:
                    send_warnings.append("Cannot wire parallel vocal sends from Master (track 0); pass a 1-based insert track.")
                else:
                    eq2_name = getattr(pkg.vocal_engine, "EQ2", "Fruity Parametric EQ 2")
                    for send_spec, ret_track in zip(planned_sends, allocated_returns):
                        s_role = str(send_spec.get("role") or "fx_send")
                        default_name = "Vox Plate Reverb" if s_role == "reverb_send" else (
                            "Vox 1/4-Note Delay" if s_role == "delay_send" else f"{send_spec.get('plugin', 'FX')} Send"
                        )
                        ret_name = str(send_spec.get("name") or default_name)
                        ret_color = str(send_spec.get("color") or ("cyan" if s_role == "reverb_send" else "teal"))
                        s_plugin = str(send_spec.get("plugin") or "")
                        s_level_db = float(send_spec.get("send_level_db", -14.0))
                        s_level_norm = _send_level_norm(send_spec, pkg.vocal_engine)
                        hpf_hz = send_spec.get("return_hpf_hz")
                        lpf_hz = send_spec.get("return_lpf_hz")

                        if ret_track is None:
                            wired_sends.append({
                                "role": s_role,
                                "name": ret_name,
                                "plugin": s_plugin,
                                "ok": False,
                                "error": "No unused free Mixer insert available for vocal send return track",
                            })
                            continue

                        name_res = client.call("mixer.setName", track=ret_track, name=ret_name)
                        color_res = client.call("mixer.setColor", track=ret_track, color=ret_color)
                        route_res = client.call("mixer.route", src_track=track, dst_track=ret_track, enabled=True)
                        lvl_res = client.call("mixer.setSendLevel", src_track=track, dst_track=ret_track, level=s_level_norm)
                        route_ok = all(
                            not (isinstance(r, dict) and r.get("ok") is False)
                            for r in (name_res, color_res, route_res, lvl_res)
                        )

                        fx_slot: int | None = None
                        fx_params_rows: list[dict[str, Any]] = []
                        fx_ok = False
                        fx_error: str | None = None
                        if auto_load and s_plugin:
                            try:
                                loaded_fx = load_effect(ret_track, s_plugin)
                            except Exception as exc:  # noqa: BLE001
                                loaded_fx = {"ok": False, "error": str(exc)}
                            new_fx = loaded_fx.get("loaded") or []
                            if loaded_fx.get("ok") and len(new_fx) == 1:
                                fx_slot = int(new_fx[0]["slot"])
                                try:
                                    set_slot(ret_track, fx_slot, enabled=True, mix=1.0)
                                except Exception:
                                    log.debug("set_slot failed on return track %s slot %s", ret_track, fx_slot, exc_info=True)
                                fx_loc = {"index": ret_track, "slot": fx_slot, "location": "mixer"}
                                fx_params_rows = _apply_exact_params(fx_loc, send_spec.get("params") or {})
                                fx_ok = all(r.get("verified") for r in fx_params_rows)
                            else:
                                fx_error = str(loaded_fx.get("error") or f"Could not load {s_plugin} on return track {ret_track}")
                        else:
                            fx_ok = True

                        # Configure Abbey Road HPF / LPF on return track via PEQ2 (or track EQ fallback).
                        filter_eq: dict[str, Any] | None = None
                        filter_ok = True
                        if hpf_hz is not None or lpf_hz is not None:
                            eq_targets: dict[str, Any] = {}
                            if isinstance(hpf_hz, (int, float)) and math.isfinite(float(hpf_hz)):
                                eq_targets.update({
                                    "Band 1 type": {"value": 3 / 7, "display": "High pass"},
                                    "Band 1 order": {"value": 0.5, "display": "2"},
                                    "Band 1 freq": f"{float(hpf_hz):g} Hz",
                                })
                            if isinstance(lpf_hz, (int, float)) and math.isfinite(float(lpf_hz)):
                                eq_targets.update({
                                    "Band 7 type": {"value": 1 / 7, "display": "Low pass"},
                                    "Band 7 order": {"value": 0.5, "display": "2"},
                                    "Band 7 freq": f"{float(lpf_hz):g} Hz",
                                })
                            eq_loaded_ok = False
                            if auto_load and eq_targets:
                                try:
                                    eq_got = load_effect(ret_track, eq2_name)
                                except Exception:
                                    eq_got = {"ok": False}
                                eq_new = eq_got.get("loaded") or []
                                if eq_got.get("ok") and len(eq_new) == 1:
                                    eq_slot = int(eq_new[0]["slot"])
                                    try:
                                        set_slot(ret_track, eq_slot, enabled=True, mix=1.0)
                                    except Exception:
                                        pass
                                    eq_rows = _apply_exact_params(
                                        {"index": ret_track, "slot": eq_slot, "location": "mixer"},
                                        eq_targets,
                                    )
                                    filter_ok = all(r.get("verified") for r in eq_rows)
                                    filter_eq = {
                                        "target": "plugin",
                                        "plugin": eq2_name,
                                        "slot": eq_slot,
                                        "ok": filter_ok,
                                        "parameters": eq_rows,
                                    }
                                    eq_loaded_ok = True
                            if not eq_loaded_ok:
                                teq_rows: list[dict[str, Any]] = []
                                if isinstance(hpf_hz, (int, float)) and math.isfinite(float(hpf_hz)):
                                    r_lo = client.call(
                                        "mixer.setEQBand",
                                        track=ret_track,
                                        band=0,
                                        freq_hz=float(hpf_hz),
                                        gain_db=-12.0,
                                    )
                                    teq_rows.append({"band": 0, "freq_hz": float(hpf_hz), "gain_db": -12.0, "ok": r_lo.get("ok") is not False})
                                if isinstance(lpf_hz, (int, float)) and math.isfinite(float(lpf_hz)):
                                    r_hi = client.call(
                                        "mixer.setEQBand",
                                        track=ret_track,
                                        band=2,
                                        freq_hz=float(lpf_hz),
                                        gain_db=-12.0,
                                    )
                                    teq_rows.append({"band": 2, "freq_hz": float(lpf_hz), "gain_db": -12.0, "ok": r_hi.get("ok") is not False})
                                filter_ok = all(r.get("ok") for r in teq_rows)
                                filter_eq = {"target": "track_eq", "ok": filter_ok, "bands": teq_rows}

                        send_entry: dict[str, Any] = {
                            "role": s_role,
                            "name": ret_name,
                            "color": ret_color,
                            "source_track": track,
                            "return_track": ret_track,
                            "plugin": s_plugin,
                            "slot": fx_slot,
                            "send_level_db": round(s_level_db, 2),
                            "send_level": s_level_norm,
                            "return_hpf_hz": hpf_hz,
                            "return_lpf_hz": lpf_hz,
                            "parameters": fx_params_rows,
                            "filter_eq": filter_eq,
                            "ok": route_ok and fx_ok and filter_ok,
                        }
                        if fx_error:
                            send_entry["error"] = fx_error
                        wired_sends.append(send_entry)
        except Exception as exc:  # noqa: BLE001
            err_out: dict[str, Any] = {
                **plan,
                "ok": False,
                "track": track,
                "dry_run": False,
                "applied": any(not s.get("skipped") for s in applied_stages),
                "wire_sends": bool(wire_sends),
                "checkpoint": checkpoint,
                "undo_hint": restore_hint,
                "applied_stages": applied_stages,
                "error": f"{type(exc).__name__}: {exc}",
            }
            if wire_sends:
                err_out["wired_sends"] = wired_sends
            if sibilance is not None:
                err_out["sibilance"] = sibilance
            return err_out

        sends_ok = all(w.get("ok") for w in wired_sends) if wire_sends else True
        out: dict[str, Any] = {
            **plan,
            "ok": all(s.get("ok") for s in applied_stages) and sends_ok,
            "track": track,
            "dry_run": False,
            "applied": any(not s.get("skipped") for s in applied_stages) or bool(wired_sends),
            "wire_sends": bool(wire_sends),
            "checkpoint": checkpoint,
            "undo_hint": restore_hint,
            "applied_stages": applied_stages,
        }
        if wire_sends:
            out["wired_sends"] = wired_sends
        if send_warnings:
            out["send_warnings"] = send_warnings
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
            str,
            Field(
                description=(
                    "Vocal balance style: 'modern_pop' (default), 'rap_dry', 'airy_rnb', "
                    "'radio_podcast', 'aggressive_trap', 'intimate_acoustic', 'rock', or aliases "
                    "('pop', 'rap', 'rnb', 'r&b', 'acoustic', 'indie', 'folk', 'podcast', 'trap', 'rock_vocal')."
                ),
            ),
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
        validate_style = getattr(pkg.vocal_engine, "_validate_style", None)
        if callable(validate_style):
            style = validate_style(style)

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

            current_vocal_db = _track_volume_db(by_idx.get(vocal_track))
            current_beat_db = (
                _track_volume_db(by_idx.get(resolved_beat[0]))
                if resolved_beat and len(resolved_beat) == 1
                else None
            )
            report = pkg.vocal_engine.measure_vocal_balance(
                cap_vox["path"],
                cap_beat["path"],
                style=style,
                current_vocal_db=current_vocal_db,
                current_beat_db=current_beat_db,
            )
            for act in report.get("recommended_actions") or []:
                if act.get("target") == "vocal_track":
                    act["track"] = vocal_track
                    if isinstance(act.get("args"), dict):
                        act["args"]["track"] = vocal_track
                elif act.get("target") == "beat_bus" and resolved_beat and len(resolved_beat) == 1:
                    act["track"] = resolved_beat[0]
                    if isinstance(act.get("args"), dict):
                        act["args"]["track"] = resolved_beat[0]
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
