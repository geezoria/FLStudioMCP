"""Automated AI mixing, gain staging, reference matching, unmasking, role balance, and stem bouncing."""

from __future__ import annotations

import logging
import math
import struct
import wave
from pathlib import Path
from typing import Annotated, Any, Callable, Literal

from mcp.server.mcpserver import Context
from pydantic import Field

from ... import path_guard
from ._diagnostics import SoloNotRestored
from ._helpers import _get_live_audio, _guard_optional_path, _pkg, _validate_section_bars

log = logging.getLogger(__name__)

_FLOOR_DB = -96.0


def _safe_record_reference_match(pkg: Any, result: Any) -> None:
    """Push Reference Mix Match & delivery compliance telemetry to Session Console (best-effort)."""
    if not isinstance(result, dict) or not result.get("ok"):
        return
    try:
        fn = getattr(pkg.session_console, "record_reference_match", None)
        if callable(fn):
            fn(result)
    except Exception:  # noqa: BLE001 - telemetry must never break reference match
        pass
    comp = result.get("delivery_compliance")
    if isinstance(comp, dict):
        try:
            payload = dict(comp)
            mix_prof = result.get("mix_profile")
            if isinstance(mix_prof, dict):
                for key in (
                    "integrated_lufs",
                    "true_peak_dbtp",
                    "lra_lu",
                    "correlation",
                    "low_end_correlation",
                    "mono_loss_db",
                    "low_end_mono_loss_db",
                    "dc_offset",
                ):
                    if key not in payload and mix_prof.get(key) is not None:
                        payload[key] = mix_prof[key]
            fn_comp = getattr(pkg.session_console, "record_delivery_compliance", None)
            if callable(fn_comp):
                fn_comp(payload)
        except Exception:  # noqa: BLE001 - telemetry must never break reference match
            pass


def _finite_float(val: Any) -> float | None:
    if isinstance(val, (int, float)) and not isinstance(val, bool) and math.isfinite(float(val)):
        return float(val)
    return None


def _unusable_masking(report: dict[str, Any], track_a: int, track_b: int) -> dict[str, Any] | None:
    """Why a masking measurement says nothing about the mix, or None when it can be used."""
    if report.get("restore_warnings"):
        warnings = list(report["restore_warnings"])
        return {"error": str(SoloNotRestored(warnings)), "restore_warnings": warnings}
    silent = [track for track, key in ((track_a, "silent_a"), (track_b, "silent_b")) if report.get(key)]
    if silent:
        return {
            "error": f"Nothing was heard on Mixer track {' and '.join(map(str, silent))}, so the overlap is unknown.",
            "hint": "Pick bars where both tracks play (`start_bar`, `end_bar`) and check that FL Studio's sound is captured.",
            "silent_tracks": silent,
        }
    return None


def _db_to_power(db: float) -> float:
    if db <= _FLOOR_DB:
        return 0.0
    return 10.0 ** (float(db) / 10.0)


def _power_to_db(pwr: float) -> float:
    if pwr <= 1e-12:
        return _FLOOR_DB
    return 10.0 * math.log10(float(pwr))


def _norm_band_key(name: str) -> str:
    return " ".join(name.strip().casefold().replace("-", " ").replace("_", " ").split())


def _lookup_masking_band(bands: Any, *aliases: str) -> dict[str, Any]:
    """Case- and separator-insensitive band lookup supporting both FL Title Case and lowercase aliases."""
    if not isinstance(bands, dict) or not bands:
        return {}
    by_exact: dict[str, dict[str, Any]] = {}
    by_norm: dict[str, dict[str, Any]] = {}
    for k, v in bands.items():
        if not isinstance(k, str) or not isinstance(v, dict):
            continue
        by_exact[k.casefold()] = v
        by_norm.setdefault(_norm_band_key(k), v)
    for alias in aliases:
        if not alias:
            continue
        hit = by_exact.get(alias.casefold())
        if hit is not None:
            return hit
        hit = by_norm.get(_norm_band_key(alias))
        if hit is not None:
            return hit
    return {}


def _extract_low_end_clash(mask: dict[str, Any], clm: Any) -> tuple[float, float, float | None, float | None]:
    """Extract `(masking_db, clash_hz, kick_low_db, bass_low_db)` across Sub, Low Bass, and Upper Bass."""
    bands = mask.get("bands") or {}
    band_specs = (
        (("Sub", "sub"), 60.0),
        (("Low Bass", "low_bass", "bass"), 105.0),
        (("Upper Bass", "upper_bass"), 180.0),
    )
    candidates: list[tuple[float, float, float, float]] = []
    seen_ids: set[int] = set()
    for aliases, default_hz in band_specs:
        entry = _lookup_masking_band(bands, *aliases)
        if not entry or id(entry) in seen_ids:
            continue
        seen_ids.add(id(entry))
        a_db = _finite_float(entry.get("a_dbfs"))
        b_db = _finite_float(entry.get("b_dbfs"))
        if a_db is None or b_db is None:
            continue
        m_db = float(clm._compute_band_masking_db(a_db, b_db))
        raw_hz = _finite_float(entry.get("center_hz"))
        center_hz = raw_hz if (raw_hz is not None and raw_hz > 0.0) else default_hz
        candidates.append((m_db, center_hz, a_db, b_db))

    if candidates:
        best_m, best_hz, best_a, best_b = max(candidates, key=lambda item: (item[0], -item[1]))
        return round(best_m, 3), round(best_hz, 1), best_a, best_b

    mask_db = round(float(_finite_float(mask.get("overall_overlap")) or 0.0) * 10.0, 3)
    return mask_db, 75.0, _finite_float(mask.get("rms_a_dbfs")), _finite_float(mask.get("rms_b_dbfs"))


def _measure_wav_lr_balance(path: Path, max_seconds: float = 30.0) -> tuple[float, float] | None:
    """Measure `(stereo_imbalance_db, stereo_lr_bias_db)` (`L - R`, positive = left-heavy) from a stereo WAV."""
    try:
        import numpy as np
        import soundfile as sf

        with sf.SoundFile(str(path)) as fh:
            if fh.channels < 2 or fh.frames <= 0 or fh.samplerate <= 0:
                return 0.0, 0.0
            n_read = min(fh.frames, int(fh.samplerate * max_seconds))
            data = fh.read(n_read, dtype="float64", always_2d=True)
        if data.size == 0 or data.shape[1] < 2 or not np.isfinite(data).all():
            return None
        l_pwr = float(np.mean(data[:, 0] * data[:, 0]))
        r_pwr = float(np.mean(data[:, 1] * data[:, 1]))
        if l_pwr <= 1e-12 and r_pwr <= 1e-12:
            return 0.0, 0.0
        l_db = 10.0 * math.log10(max(l_pwr, 1e-12))
        r_db = 10.0 * math.log10(max(r_pwr, 1e-12))
        lr_bias = max(-24.0, min(24.0, l_db - r_db))
        return round(abs(lr_bias), 3), round(lr_bias, 3)
    except Exception:
        pass

    # Pure-stdlib PCM WAV fallback.
    try:
        with wave.open(str(path), "rb") as wf:
            ch = wf.getnchannels()
            sw = wf.getsampwidth()
            sr = wf.getframerate()
            if ch < 2 or sr <= 0:
                return 0.0, 0.0
            n_frames = min(wf.getnframes(), int(sr * max_seconds))
            raw = wf.readframes(n_frames)
    except (wave.Error, EOFError, OSError):
        return None

    frame_bytes = ch * sw
    frame_count = len(raw) // frame_bytes if frame_bytes > 0 else 0
    if frame_count <= 0:
        return 0.0, 0.0
    stride = max(1, frame_count // 48000)
    l_acc = 0.0
    r_acc = 0.0
    used = 0
    for i in range(0, frame_count, stride):
        off = i * frame_bytes
        if sw == 2:
            lv = struct.unpack_from("<h", raw, off)[0] / 32768.0
            rv = struct.unpack_from("<h", raw, off + 2)[0] / 32768.0
        elif sw == 1:
            lv = (raw[off] - 128) / 128.0
            rv = (raw[off + 1] - 128) / 128.0
        elif sw == 4:
            lv = struct.unpack_from("<i", raw, off)[0] / 2147483648.0
            rv = struct.unpack_from("<i", raw, off + 4)[0] / 2147483648.0
        else:
            return None
        l_acc += lv * lv
        r_acc += rv * rv
        used += 1
    if used <= 0:
        return 0.0, 0.0
    l_pwr = l_acc / used
    r_pwr = r_acc / used
    if l_pwr <= 1e-12 and r_pwr <= 1e-12:
        return 0.0, 0.0
    l_db = 10.0 * math.log10(max(l_pwr, 1e-12))
    r_db = 10.0 * math.log10(max(r_pwr, 1e-12))
    lr_bias = max(-24.0, min(24.0, l_db - r_db))
    return round(abs(lr_bias), 3), round(lr_bias, 3)


def _sibilance_ratio_from_vocal_wav(
    wav_path: str | Path,
    vocal_engine_mod: Any,
) -> dict[str, Any] | None:
    """Compute STFT peak sibilance ratio from a raw vocal WAV matching `vocal_chain`."""
    p = Path(str(wav_path)).expanduser()
    if not p.is_file():
        return None
    measure_fn = getattr(vocal_engine_mod, "measure_vocal_sibilance", None)
    if not callable(measure_fn):
        return None
    try:
        sib = measure_fn(str(p))
    except Exception:
        log.debug("measure_vocal_sibilance failed on %s", p, exc_info=True)
        return None
    if not isinstance(sib, dict) or not sib.get("ok"):
        return None
    sib_band_db = _finite_float(sib.get("sibilance_band_db"))
    sib_to_body = _finite_float(sib.get("sibilance_to_body_db"))
    peak_sib_to_body = _finite_float(sib.get("peak_sibilance_to_body_db"))
    peak_hz = _finite_float(sib.get("sibilance_peak_hz")) or 6800.0
    if sib_to_body is None and peak_sib_to_body is None:
        return None
    base_db = sib_to_body if sib_to_body is not None else (peak_sib_to_body or -40.0)
    peak_db = peak_sib_to_body if peak_sib_to_body is not None else base_db
    effective_sib_db = max(base_db, peak_db - 4.0)
    if sib_band_db is not None and sib_band_db <= -65.0:
        ratio = 0.05
    else:
        amp = 10.0 ** (effective_sib_db / 20.0)
        ratio = max(0.05, min(0.90, amp / (1.0 + amp)))
    return {
        "sibilance_ratio": round(ratio, 4),
        "sibilance_freq_hz": round(max(4000.0, min(10000.0, peak_hz)), 1),
        "sibilance_severity": str(sib.get("sibilance_severity") or "low"),
        "effective_sibilance_db": round(effective_sib_db, 2),
    }


def _find_master_limiter_ceiling(
    client: Any,
    parse_display: Callable[[Any, str], float | None],
    *,
    full_layout: bool = True,
    verify_values: bool = False,
) -> dict[str, Any] | None:
    """Find the last active Master FX slot exposing a semantic `'ceiling'` control via `plugin_semantics`."""
    from ... import plugin_semantics
    from ...plugin_reads import page_total, parameter_id, require_normalized

    slots: list[dict[str, Any]] = []
    try:
        fx_resp = client.call("mixer.fxSlots", track=0)
        if isinstance(fx_resp, dict) and isinstance(fx_resp.get("slots"), list):
            slots = [s for s in fx_resp["slots"] if isinstance(s, dict)]
    except Exception:
        log.debug("mixer.fxSlots(track=0) failed during limiter lookup", exc_info=True)
    if not slots:
        try:
            lst_resp = client.call("plugins.listMixerTrack", track=0)
            if isinstance(lst_resp, dict) and isinstance(lst_resp.get("slots"), list):
                slots = [s for s in lst_resp["slots"] if isinstance(s, dict)]
        except Exception:
            log.debug("plugins.listMixerTrack(track=0) failed during limiter lookup", exc_info=True)

    for slot_entry in reversed(slots):
        if not slot_entry.get("valid") or slot_entry.get("enabled") is False:
            continue
        raw_slot = slot_entry.get("slot")
        if raw_slot is None or isinstance(raw_slot, bool):
            continue
        slot_idx = int(raw_slot)
        slot_name = str(slot_entry.get("name") or "")
        if not slot_name.strip():
            continue
        raw_params: list[dict[str, Any]] = []
        offset = 0
        page = 128
        max_scan = 512
        total = None
        layout = []
        loc = dict(index=0, slot=slot_idx, location="mixer")
        while offset < max_scan:
            try:
                p_resp = client.call(
                    "plugins.params", **loc, limit=min(page, max_scan - offset), offset=offset,
                )
                if not isinstance(p_resp, dict) or p_resp.get("ok") is False:
                    raise ValueError("Could not read Master FX controls")
            except Exception:
                if offset or verify_values:
                    raise
                log.debug("Could not inspect Master FX slot %d (%s) params", slot_idx, slot_name, exc_info=True)
                break
            count = page_total(client, loc, p_resp)
            if offset and total != count:
                raise ValueError("Master FX layout changed during discovery")
            total = count
            max_scan = min(512, total)
            items = p_resp.get("params")
            if not isinstance(items, list) or len(items) != min(page, max_scan - offset):
                raise ValueError("Incomplete Master FX parameter page")
            for it in items:
                r_idx = parameter_id(it)
                if isinstance(it.get("name"), str) and not it.get("error"):
                    layout.append((r_idx, it["name"]))
                raw_params.append({
                    "index": r_idx,
                    "name": str(it.get("name") or ""),
                    "value": it.get("value"),
                    "display": str(it.get("display", it.get("value_string", "")) or ""),
                })
            offset += len(items)

        if not raw_params:
            continue
        sem = plugin_semantics.map_plugin_parameters(slot_name.strip(), raw_params)
        ceil_ctrl = (sem.get("controls") or {}).get("ceiling")
        if not isinstance(ceil_ctrl, dict) or ceil_ctrl.get("index") is None:
            continue
        display_str = str(ceil_ctrl.get("display") or "")
        ceiling_db = parse_display(display_str, "db")
        # Semantic matching rounds numbers and substitutes zero for invalid
        # readings. Never use that representation for a restore.
        index = ceil_ctrl["index"]
        raw = next(item for item in raw_params if item["index"] == index)
        if type(total) is not int or total < 1:
            raise ValueError("Missing Master limiter parameter count")
        if full_layout:
            # Keep semantic discovery at 512. Only the chosen limiter needs
            # every remaining label, just as a checkpoint restore does.
            if len(layout) != min(512, total):
                raise ValueError("Incomplete Master limiter layout")
            if verify_values:
                # Full checkpoint recovery needs a readable slot, including
                # siblings whose addresses are unchanged.
                for item in raw_params:
                    require_normalized(item["value"], item["index"])
            for start in range(512, total, page):
                result = client.call("plugins.params", **loc, offset=start, limit=page)
                items = result.get("params")
                if (result.get("ok") is False or page_total(client, loc, result) != total
                        or not isinstance(items, list) or len(items) != min(page, total - start)):
                    raise ValueError("Master limiter layout changed during discovery")
                for item in items:
                    i = parameter_id(item)
                    if not isinstance(item.get("name"), str) or item.get("error"):
                        raise ValueError(f"Cannot confirm Master limiter parameter {i}")
                    if verify_values:
                        require_normalized(item.get("value"), i)
                    layout.append((i, item["name"]))
            if len({i for i, _ in layout}) != total:
                raise ValueError("Duplicate Master limiter parameter")
        return {
            "slot": slot_idx,
            "plugin": slot_name.strip(),
            "param": index,
            "layout": tuple(layout),
            "guard": {"expected_name": slot_name, "expected_count": total, "expected_label": raw["name"]},
            "value": raw["value"],
            "display": display_str,
            "ceiling_db": ceiling_db,
        }
    return None


def register(tools: Any, *, refs: dict[str, Callable[..., Any]] | None = None) -> None:
    tool_refs = refs if refs is not None else {}

    @tools.write("Stage Mixer Gain", destructive=True)
    def mixer_gain_stage(
        listen_seconds: Annotated[
            float,
            Field(description="Duration in seconds (1.0..120.0, default 8.0) to measure held peaks per pass."),
        ] = 8.0,
        target_insert_db: Annotated[
            float,
            Field(description="Target maximum peak ceiling in dBFS for active insert tracks (default -12.0 dBFS)."),
        ] = -12.0,
        target_master_db: Annotated[
            float,
            Field(description="Target maximum peak ceiling in dBFS for the Master bus after inserts are staged (default -6.0 dBFS)."),
        ] = -6.0,
        start_bar: Annotated[
            float | None,
            Field(description="Optional 1-based inclusive Playlist start bar to audition the loudest section (restores transport afterward)."),
        ] = None,
        end_bar: Annotated[
            float | None,
            Field(description="Optional 1-based exclusive Playlist end bar to loop during metering (must exceed `start_bar`)."),
        ] = None,
        dry_run: Annotated[
            bool,
            Field(description="If True (default), measure peaks and return proposed dB adjustments without moving faders; set False to apply with an automatic checkpoint."),
        ] = True,
    ) -> dict[str, Any]:
        """Measure held peaks across active Mixer tracks and compute or apply peak-based gain staging to target dBFS headroom.

        Always preview with `dry_run=True` (default) first and get user approval before
        passing `dry_run=False`; applying automatically saves a `pre-gain-stage` mix
        checkpoint, adjusts inserts via `mixer_set_volume_db`, re-measures Master, adjusts
        Master, and verifies resulting peak headroom. Use `mixer_set_volume_db` instead for
        single-track fader adjustments.
        """
        pkg = _pkg()

        def measure():
            with pkg._section(start_bar, end_bar):
                held, _, _, _ = pkg._watch_peaks(listen_seconds, True)
            return held

        tracks = pkg.get_client().call("mixer.snapshot")["tracks"]
        peaks = measure()
        plan = pkg.mix_doctor.gain_plan(tracks, peaks, target_insert_db, target_master_db)
        result = {"ok": True, "dry_run": dry_run, "adjustments": plan, "applied": []}
        if dry_run or not plan:
            return result
        name = pkg.mix_session.automatic_name("pre-gain-stage")
        staged_tracks = sorted({0, *(row["track"] for row in plan)})
        pkg.mix_session.save(name, include_plugin_params=False, track_indices=staged_tracks)
        result["checkpoint"] = name

        def apply(row):
            info = tool_refs["mixer_set_volume_db"](row["track"], row["after_db"])
            result["applied"].append({**row, "verified": info["verified"], "actual_db": info["volume_db"]})
            result["ok"] = result["ok"] and info["verified"]

        try:
            for row in plan:
                if row["track"] != 0:
                    apply(row)
            peaks = measure()
            master = [t for t in tracks if t["index"] == 0]
            for row in pkg.mix_doctor.gain_plan(master, peaks, target_insert_db, target_master_db):
                apply(row)
                peaks = measure()
            result["insert_checks"] = [
                {"track": row["track"], "peak_dbfs": pkg.mix_doctor.to_db(peaks.get(row["track"])),
                 "target_dbfs": target_insert_db}
                for row in result["applied"] if row["track"] != 0]
            result["verified_peaks_dbfs"] = {i: pkg.mix_doctor.to_db(p) for i, p in peaks.items()}
            level = peaks.get(0)
            result["master_verified"] = bool(level and 20*math.log10(level) <= target_master_db + .05)
            result["ok"] = result["ok"] and result["master_verified"]
        except Exception as exc:
            result.update(ok=False, error=str(exc))
        return result

    @tools.write("Auto-Match Mix to Reference or Genre Profile", destructive=True)
    def mixer_auto_match_reference(
        reference_path: Annotated[
            str | None,
            Field(description="Optional path to a reference WAV/FLAC/MP3 audio file to match. Omit to use a built-in calibrated genre `profile`."),
        ] = None,
        profile: Annotated[
            Literal["modern_trap", "dnb", "streaming_pop", "house_club", "lofi_chill", "hiphop_boom_bap", "rock_master"] | None,
            Field(description="Built-in mastering target profile when `reference_path` is omitted (default `'streaming_pop'`)."),
        ] = None,
        target_lufs: Annotated[
            float | None,
            Field(description="Optional explicit integrated LUFS override (-30.0..-3.0); defaults to the reference file or genre profile LUFS."),
        ] = None,
        ceiling_dbtp: Annotated[
            float,
            Field(description="Maximum safe True Peak ceiling in dBTP (-6.0..0.0, default -1.0). Any iteration exceeding this triggers automatic trim or rollback."),
        ] = -1.0,
        seconds: Annotated[
            float,
            Field(description="Duration in seconds of each live loopback audition pass (0.5..30.0, default 4.0)."),
        ] = 4.0,
        start_bar: Annotated[
            float | None,
            Field(description="Optional 1-based inclusive Playlist start bar to loop (e.g. the loudest drop/chorus)."),
        ] = None,
        end_bar: Annotated[
            float | None,
            Field(description="Optional 1-based exclusive Playlist end bar to loop."),
        ] = None,
        max_iterations: Annotated[
            int,
            Field(description="Maximum closed-loop Measure -> Adjust -> Re-Measure passes when `dry_run=False` (1..4, default 2)."),
        ] = 2,
        adjust_eq: Annotated[
            bool,
            Field(description="If True (default), apply damped Master 3-band EQ corrections toward the target tonal curve."),
        ] = True,
        adjust_gain: Annotated[
            bool,
            Field(description="If True (default), trim/raise Master volume within safe True Peak headroom toward target LUFS."),
        ] = True,
        adjust_stereo: Annotated[
            bool,
            Field(description="If True (default), adjust Master stereo separation toward target stereo width and low-end mono correlation."),
        ] = True,
        backend: Annotated[
            Literal["auto", "wasapi_process", "wasapi", "coreaudio_tap", "input"],
            Field(description="Live audio capture backend: 'auto' (Windows WASAPI process/endpoint loopback / macOS CoreAudio Process Tap), 'wasapi_process', 'wasapi', 'coreaudio_tap', or 'input'."),
        ] = "auto",
        device: Annotated[
            str | None,
            Field(description="Optional case-insensitive loopback/input device name substring (see `audio_list_loopback_devices`)."),
        ] = None,
        dry_run: Annotated[
            bool,
            Field(description="If True (default), capture once, score against the target, and preview the exact planned Master adjustments without editing FL Studio; set False to run the closed-loop convergence engine."),
        ] = True,
        strict_fl_only: Annotated[
            bool,
            Field(description="If True, require process-isolated FL-only live audio capture and refuse desktop/browser fallback (default False)."),
        ] = False,
        ctx: Context | None = None,
    ) -> dict[str, Any]:
        """Run a closed-loop live Measure -> Adjust -> Re-Measure mastering pass on the Master track toward a reference audio file or genre profile.

        Captures live mix output via `mixer_listen`, computes damped Master EQ, gain/headroom,
        and stereo-separation deltas against either `reference_path` or one of 7 calibrated
        profiles (`modern_trap`, `dnb`, `streaming_pop`, `house_club`, `lofi_chill`,
        `hiphop_boom_bap`, `rock_master`), applies changes under a scoped Master checkpoint,
        and re-measures after each iteration. Automatically rolls back to the best-scoring
        checkpoint if True Peak exceeds `ceiling_dbtp` or composite error worsens. Records
        before/after A/B audio to the Session Console and MCP `_media` when captures exist.
        Always preview with `dry_run=True` first; requires `[audio]` extras for BS.1770 analysis.
        """
        pkg = _pkg()
        reference_path = _guard_optional_path(reference_path, mode="read", purpose="reference audio")
        if not 1 <= max_iterations <= 4:
            raise ValueError("max_iterations must be between 1 and 4")
        if reference_path is not None and not Path(reference_path).is_file():
            return {"ok": False, "error": f"reference_path not found: {reference_path}"}

        target = pkg.mix_converge.resolve_target(
            reference_path=reference_path,
            profile=profile,
            target_lufs=target_lufs,
            ceiling_dbtp=ceiling_dbtp,
        )
        client = pkg.get_client()
        forwarder = pkg.mcp_ux.make_progress_forwarder(ctx)

        def _prog(fraction: float, message: str) -> None:
            if forwarder is not None:
                forwarder(fraction, message)

        def _read_master_state() -> tuple[list[dict[str, Any]], float, float]:
            info = client.call("mixer.trackInfo", track=0)
            eq_resp = client.call("mixer.getEQ", track=0)
            eq_bands = eq_resp.get("bands") or []
            vol_db = float(info.get("volume_db") if info.get("volume_db") is not None else 0.0)
            stereo_sep = float(info.get("stereo_separation") if info.get("stereo_separation") is not None else 0.0)
            return eq_bands, vol_db, stereo_sep

        def _measure_now() -> dict[str, Any]:
            return tool_refs["mixer_listen"](
                seconds=seconds,
                start_bar=start_bar,
                end_bar=end_bar,
                target_lufs=target.integrated_lufs,
                backend=backend,
                device=device,
                strict_fl_only=strict_fl_only,
                include_media=True,
            )

        def _media_path(listen_res: dict[str, Any]) -> Path | None:
            entries = listen_res.get("_media") or []
            if entries and isinstance(entries[0], dict) and entries[0].get("path"):
                p = Path(str(entries[0]["path"]))
                return p if p.is_file() else None
            return None

        try:
            _prog(0.1, f"Capturing baseline mix for {target.label}")
            first_listen = _measure_now()
            if not first_listen.get("ok"):
                return first_listen
            measured = first_listen["loudness"]
            before_media = _media_path(first_listen)
            eq_bands, vol_db, stereo_sep = _read_master_state()
            first_plan = pkg.mix_converge.plan_master_iteration(
                measured, target, eq_bands, vol_db, stereo_sep,
                adjust_eq=adjust_eq, adjust_gain=adjust_gain, adjust_stereo=adjust_stereo,
            )
            if not first_plan.get("has_signal"):
                return {
                    "ok": False,
                    "dry_run": dry_run,
                    "error": "Captured silence — no measurable mix loudness or spectral energy.",
                    "hint": "Make sure FL Studio has audible tracks in the selected bar range and live loopback is active.",
                    "baseline_score": first_plan["scored"],
                }

            if dry_run or first_plan["converged"] or not first_plan["actions"]:
                _prog(1.0, "Reference match preview ready")
                preview_out: dict[str, Any] = {
                    "ok": True,
                    "dry_run": dry_run,
                    "target": {
                        "label": target.label,
                        "integrated_lufs": target.integrated_lufs,
                        "ceiling_dbtp": target.true_peak_ceiling_dbtp,
                        "width_side_mid": target.width_side_mid,
                        "bands_relative_db": target.bands_relative_db,
                    },
                    "baseline_score": first_plan["scored"],
                    "converged": first_plan["converged"],
                    "planned_actions": first_plan["actions"],
                    "available_profiles": sorted(pkg.mix_converge.GENRE_PROFILES),
                }
                if isinstance(first_listen.get("capture_provenance"), dict):
                    preview_out["capture_provenance"] = first_listen["capture_provenance"]
                return preview_out

            initial_cp = pkg.mix_session.automatic_name("pre-match-ref")
            pkg.mix_session.save(initial_cp, track_indices=[0], include_plugin_params=False)
            best_cp = initial_cp
            best_error = first_plan["scored"]["composite_error"]
            best_tp_excess = float(first_plan["scored"].get("true_peak_excess_db") or 0.0)
            best_after_media: Path | None = None
            best_after_loudness: dict[str, Any] | None = None
            iterations: list[dict[str, Any]] = []
            rolled_back = False
            cur_plan = first_plan

            try:
                client.call("project.saveUndo", name=f"fLMCP auto-match {target.label}")
                for step_num in range(1, max_iterations + 1):
                    actions = cur_plan["actions"]
                    if not actions:
                        break
                    _prog(
                        0.15 + 0.75 * ((step_num - 0.5) / max_iterations),
                        f"Iteration {step_num}/{max_iterations}: applying Master adjustments",
                    )
                    applied_log = []
                    for act in actions:
                        if act["kind"] == "eq_band":
                            res_a = tool_refs["mixer_set_eq_band"](track=0, band=act["band"], gain_db=act["after_db"], freq_hz=act["freq_hz"])
                        elif act["kind"] == "master_volume_db":
                            res_a = tool_refs["mixer_set_volume_db"](track=0, db=act["after_db"])
                        elif act["kind"] == "stereo_separation":
                            res_a = tool_refs["mixer_set_stereo_separation"](track=0, separation=act["after"])
                        else:
                            res_a = {"ok": True}
                        if isinstance(res_a, dict) and res_a.get("ok") is False:
                            raise RuntimeError(str(res_a.get("error") or f"Master edit failed: {act['kind']}"))
                        applied_log.append(act)

                    _prog(
                        0.15 + 0.75 * (step_num / max_iterations),
                        f"Iteration {step_num}/{max_iterations}: re-measuring live mix",
                    )
                    re_listen = _measure_now()
                    if not re_listen.get("ok"):
                        pkg.mix_session.restore(best_cp)
                        rolled_back = True
                        iterations.append({"iteration": step_num, "actions": applied_log, "error": re_listen.get("error"), "rolled_back": True})
                        break

                    after_measured = re_listen["loudness"]
                    eq_bands, vol_db, stereo_sep = _read_master_state()
                    next_plan = pkg.mix_converge.plan_master_iteration(
                        after_measured, target, eq_bands, vol_db, stereo_sep,
                        adjust_eq=adjust_eq, adjust_gain=adjust_gain, adjust_stereo=adjust_stereo,
                    )
                    after_err = next_plan["scored"]["composite_error"]
                    after_tp_excess = float(next_plan["scored"].get("true_peak_excess_db") or 0.0)
                    tp_violated = after_tp_excess > 0.15 and after_tp_excess > best_tp_excess
                    improved = bool(next_plan.get("has_signal")) and (after_err < best_error - 0.05) and not tp_violated
                    iter_entry: dict[str, Any] = {
                        "iteration": step_num,
                        "actions": applied_log,
                        "score_before": cur_plan["scored"],
                        "score_after": next_plan["scored"],
                        "improved": improved,
                    }
                    if tp_violated:
                        iter_entry["true_peak_rollback"] = True
                    if improved:
                        best_error = after_err
                        best_tp_excess = after_tp_excess
                        best_after_media = _media_path(re_listen)
                        best_after_loudness = after_measured
                        iter_cp = pkg.mix_session.automatic_name(f"match-iter-{step_num}")
                        pkg.mix_session.save(iter_cp, track_indices=[0], include_plugin_params=False)
                        best_cp = iter_cp
                        iterations.append(iter_entry)
                        cur_plan = next_plan
                        if next_plan["converged"]:
                            break
                    else:
                        pkg.mix_session.restore(best_cp)
                        rolled_back = True
                        iter_entry["rolled_back_to"] = best_cp
                        iterations.append(iter_entry)
                        break
            except Exception as exc:
                rollback_ok = False
                rollback_error: str | None = None
                try:
                    rb = pkg.mix_session.restore(best_cp)
                    rollback_ok = bool(rb.get("ok", True)) if isinstance(rb, dict) else True
                    if not rollback_ok and isinstance(rb, dict):
                        rollback_error = str(rb.get("error") or "checkpoint restore failed")
                except Exception as rb_exc:
                    rollback_error = str(rb_exc)
                out: dict[str, Any] = {
                    "ok": False,
                    "dry_run": False,
                    "checkpoint": initial_cp,
                    "best_checkpoint": best_cp,
                    "rolled_back": rollback_ok,
                    "error": str(exc),
                    "iterations": iterations,
                }
                if rollback_error is not None:
                    out["rollback_error"] = rollback_error
                return out

            _prog(1.0, "Reference match complete" if not rolled_back else "Rolled back to best checkpoint")
            final_out: dict[str, Any] = {
                "ok": True,
                "dry_run": False,
                "checkpoint": initial_cp,
                "best_checkpoint": best_cp,
                "rolled_back": rolled_back,
                "target": {
                    "label": target.label,
                    "integrated_lufs": target.integrated_lufs,
                    "ceiling_dbtp": target.true_peak_ceiling_dbtp,
                },
                "baseline_error": first_plan["scored"]["composite_error"],
                "final_error": best_error,
                "error_reduction": round(first_plan["scored"]["composite_error"] - best_error, 3),
                "converged": cur_plan["converged"] and not rolled_back,
                "iterations": iterations,
            }
            if before_media is not None and best_after_media is not None:
                ab = pkg.session_console.record_ab_audio(
                    before_media,
                    best_after_media,
                    label=f"Auto-Match ({target.label})",
                    before_lufs=measured.get("integrated_lufs"),
                    after_lufs=(best_after_loudness or {}).get("integrated_lufs"),
                    before_tp_db=measured.get("true_peak_dbtp"),
                    after_tp_db=(best_after_loudness or {}).get("true_peak_dbtp"),
                )
                if ab is not None:
                    final_out["ab_audio_recorded"] = True
                final_out["_media"] = [
                    pkg.mcp_ux.make_media_entry("audio", before_media, label="Before Auto-Match"),
                    pkg.mcp_ux.make_media_entry("audio", best_after_media, label="After Auto-Match"),
                ]
            return final_out
        finally:
            if forwarder is not None:
                forwarder.close()

    @tools.write("Auto-Unmask Two Clashing Tracks", destructive=True)
    def mixer_auto_unmask(
        primary_track: Annotated[
            int,
            Field(description="1-based Mixer insert track index to protect and keep forward (e.g. Kick or Lead Vocal)."),
        ],
        secondary_track: Annotated[
            int,
            Field(description="1-based Mixer insert track index to carve EQ pockets into (e.g. 808/Bass or Pad/Synth; must differ from `primary_track`)."),
        ],
        seconds: Annotated[
            float,
            Field(description="Live loopback capture duration per soloed track in seconds (0.5..30.0, default 3.0)."),
        ] = 3.0,
        start_bar: Annotated[
            float | None,
            Field(description="Optional 1-based inclusive Playlist start bar to audition for both tracks."),
        ] = None,
        end_bar: Annotated[
            float | None,
            Field(description="Optional 1-based exclusive Playlist end bar to loop."),
        ] = None,
        max_cut_db: Annotated[
            float,
            Field(description="Maximum per-band EQ cut depth in dB on `secondary_track` (0.5..9.0, default 4.5)."),
        ] = 4.5,
        apply_sidechain: Annotated[
            bool,
            Field(description="If True and a sub/bass clash (<= 250 Hz) is detected, also wire gentle sidechain ducking from `primary_track` -> `secondary_track` (default False)."),
        ] = False,
        verify: Annotated[
            bool,
            Field(description="If True (default) and `dry_run=False`, re-run `mixer_compare_masking` after applying cuts to report measured before/after overlap reduction."),
        ] = True,
        backend: Annotated[
            Literal["auto", "wasapi_process", "wasapi", "coreaudio_tap", "input"],
            Field(description="Live capture backend: 'auto' (Windows WASAPI process/endpoint loopback / macOS CoreAudio Process Tap), 'wasapi_process', 'wasapi', 'coreaudio_tap', or 'input'."),
        ] = "auto",
        device: Annotated[
            str | None,
            Field(description="Optional case-insensitive loopback/input device name substring."),
        ] = None,
        dry_run: Annotated[
            bool,
            Field(description="If True (default), measure spectral masking and preview the exact EQ cuts (and optional sidechain) without modifying FL Studio; set False to save a scoped checkpoint and apply."),
        ] = True,
        strict_fl_only: Annotated[
            bool,
            Field(description="If True, require process-isolated FL-only live audio capture and refuse desktop/browser fallback (default False)."),
        ] = False,
        ctx: Context | None = None,
    ) -> dict[str, Any]:
        """Detect spectral clashes between two Mixer tracks via live loopback capture and automatically carve complementary EQ pockets on `secondary_track`.

        Runs `mixer_compare_masking` on `primary_track` vs. `secondary_track`, maps the worst
        competing bands onto `secondary_track`'s 3-band track EQ (and optionally wires gentle
        low-end sidechain ducking when clashes fall below 250 Hz), applies changes under a
        scoped rollback checkpoint, and optionally re-measures to verify overlap reduction
        while recording before/after A/B audio to Session Console and MCP `_media`.
        Always preview with `dry_run=True` first.
        """
        pkg = _pkg()
        if not math.isfinite(max_cut_db) or not 0.5 <= max_cut_db <= 9.0:
            raise ValueError("max_cut_db must be finite and between 0.5 and 9.0")
        forwarder = pkg.mcp_ux.make_progress_forwarder(ctx)

        def _prog(fraction: float, message: str) -> None:
            if forwarder is not None:
                forwarder(fraction, message)

        try:
            _prog(0.1, f"Measuring spectral masking between tracks {primary_track} and {secondary_track}")
            masking_before, before_preview = pkg._compare_masking_impl(
                primary_track,
                secondary_track,
                seconds=seconds,
                start_bar=start_bar,
                end_bar=end_bar,
                backend=backend,
                device=device,
                strict_fl_only=strict_fl_only,
                retain_preview_slug=None if dry_run else f"unmask-before-{primary_track}-{secondary_track}",
            )
            if not masking_before.get("ok"):
                return masking_before
            problem = _unusable_masking(masking_before, primary_track, secondary_track)
            if problem is not None:
                return {
                    "ok": False,
                    "dry_run": dry_run,
                    "primary_track": primary_track,
                    "secondary_track": secondary_track,
                    "applied_eq_cuts": [],
                    **problem,
                }

            client = pkg.get_client()
            sec_eq = (client.call("mixer.getEQ", track=secondary_track) or {}).get("bands") or []
            plan = pkg.mix_converge.plan_unmask_actions(
                masking_before,
                primary_track=primary_track,
                secondary_track=secondary_track,
                current_secondary_eq=sec_eq,
                max_cut_db=max_cut_db,
            )
            if dry_run or (not plan["eq_cuts"] and not (apply_sidechain and plan["recommend_sidechain"])):
                _prog(1.0, "Auto-unmask preview ready")
                return {
                    **plan,
                    "dry_run": dry_run,
                    "apply_sidechain": apply_sidechain and plan["recommend_sidechain"],
                    "masking_before": {
                        "overall_overlap": masking_before.get("overall_overlap"),
                        "clashes": masking_before.get("clashes"),
                    },
                }

            checkpoint = pkg.mix_session.automatic_name("pre-unmask")
            pkg.mix_session.save(
                checkpoint,
                track_indices=[primary_track, secondary_track],
                include_plugin_params=bool(apply_sidechain and plan["recommend_sidechain"]),
            )

            applied_cuts = []
            sidechain_result = None
            masking_after = None
            after_preview: Path | None = None
            overlap_reduction = None
            unverified: dict[str, Any] | None = None
            try:
                _prog(0.45, f"Applying {len(plan['eq_cuts'])} unmask EQ cut(s) on track {secondary_track}")
                client.call("project.saveUndo", name=f"fLMCP unmask {primary_track}/{secondary_track}")
                for cut in plan["eq_cuts"]:
                    res = tool_refs["mixer_set_eq_band"](
                        track=secondary_track,
                        band=cut["band"],
                        gain_db=cut["after_db"],
                        freq_hz=cut["freq_hz"],
                        bandwidth=cut["bandwidth"],
                    )
                    applied_cuts.append({**cut, "result": res})

                if apply_sidechain and plan["recommend_sidechain"]:
                    _prog(0.65, f"Setting up gentle sidechain {primary_track} -> {secondary_track}")
                    sc_plan = pkg.mix_macros.plan_sidechain(
                        client, primary_track, secondary_track, style="gentle",
                    )
                    if sc_plan.get("ok"):
                        sidechain_result = pkg.mix_macros.apply_sidechain(
                            client, sc_plan, tool_refs["mixer_load_effect"], tool_refs["mixer_set_slot"],
                        )
                    else:
                        sidechain_result = sc_plan

                if verify:
                    _prog(0.75, "Re-measuring masking to verify overlap reduction")
                    masking_after, after_preview = pkg._compare_masking_impl(
                        primary_track,
                        secondary_track,
                        seconds=seconds,
                        start_bar=start_bar,
                        end_bar=end_bar,
                        backend=backend,
                        device=device,
                        strict_fl_only=strict_fl_only,
                        retain_preview_slug=f"unmask-after-{primary_track}-{secondary_track}",
                    )
                    unverified = _unusable_masking(masking_after, primary_track, secondary_track)
                    if masking_after.get("ok") and unverified is None:
                        before_ov = float(masking_before.get("overall_overlap") or 0.0)
                        after_ov = float(masking_after.get("overall_overlap") or 0.0)
                        overlap_reduction = round(before_ov - after_ov, 3)
            except Exception as exc:
                return {
                    "ok": False,
                    "dry_run": False,
                    "checkpoint": checkpoint,
                    "primary_track": primary_track,
                    "secondary_track": secondary_track,
                    "applied_eq_cuts": applied_cuts,
                    "sidechain": sidechain_result,
                    "error": str(exc),
                    **({"restore_warnings": exc.warnings} if isinstance(exc, SoloNotRestored) else {}),
                }

            _prog(1.0, "Auto-unmask complete")
            cuts_ok = all(not (isinstance(c.get("result"), dict) and c["result"].get("ok") is False) for c in applied_cuts)
            sc_ok = sidechain_result is None or bool(sidechain_result.get("ok", True))
            unmask_out: dict[str, Any] = {
                "ok": cuts_ok and sc_ok,
                "dry_run": False,
                "checkpoint": checkpoint,
                "primary_track": primary_track,
                "secondary_track": secondary_track,
                "applied_eq_cuts": applied_cuts,
                "sidechain": sidechain_result,
                "overall_overlap_before": masking_before.get("overall_overlap"),
                "overall_overlap_after": masking_after.get("overall_overlap") if masking_after else None,
                "overlap_reduction": overlap_reduction,
                "clashes_before": masking_before.get("clashes"),
                "clashes_after": masking_after.get("clashes") if masking_after else None,
            }
            if unverified is not None:
                unmask_out.update(unverified, ok=False, overall_overlap_after=None, clashes_after=None)
                unmask_out["error"] = f"The cuts were applied, but not verified. {unverified['error']}"
            if before_preview is not None and after_preview is not None:
                ab = pkg.session_console.record_ab_audio(
                    before_preview,
                    after_preview,
                    label=f"Auto-Unmask (Track {primary_track} / {secondary_track})",
                )
                if ab is not None:
                    unmask_out["ab_audio_recorded"] = True
                unmask_out["_media"] = [
                    pkg.mcp_ux.make_media_entry("audio", before_preview, label="Before Auto-Unmask"),
                    pkg.mcp_ux.make_media_entry("audio", after_preview, label="After Auto-Unmask"),
                ]
            return unmask_out
        finally:
            if forwarder is not None:
                forwarder.close()

    @tools.write("Balance Mix by Role", destructive=True)
    def mixer_balance(
        profile: Annotated[
            str,
            Field(description="Genre role-balance target profile ('trap', 'house', 'dnb', 'pop', 'hiphop', 'rock', 'electronic', or common aliases like 'modern_trap' / 'streaming_pop'). Default 'trap'."),
        ] = "trap",
        reference_path: Annotated[
            str | None,
            Field(description="Optional path to a reference audio file or directory of pre-split stem WAVs to derive target role loudness ratios from."),
        ] = None,
        tracks: Annotated[
            list[int] | None,
            Field(description="Optional list of 1-based Mixer insert track indices to balance; omit/None to balance all active unmuted inserts with recognized roles."),
        ] = None,
        seconds: Annotated[
            float,
            Field(description="Live capture duration in seconds per soloed role track (0.5..60.0, default 4.0)."),
        ] = 4.0,
        start_bar: Annotated[
            float | None,
            Field(description="Optional 1-based inclusive Playlist start bar to audition (e.g. the main chorus/drop)."),
        ] = None,
        end_bar: Annotated[
            float | None,
            Field(description="Optional 1-based exclusive Playlist end bar to loop during measurement."),
        ] = None,
        max_step_db: Annotated[
            float,
            Field(description="Maximum fader adjustment per track in dB (0.5..12.0, default 6.0)."),
        ] = 6.0,
        strict_fl_only: Annotated[
            bool,
            Field(description="If True (default), require process-isolated FL-only live audio capture and refuse desktop/browser fallback."),
        ] = True,
        preserve_routing: Annotated[
            bool,
            Field(description="If True (default), preserve downstream bus routing during solo capture by keeping non-Master destination buses unmuted and surfacing sidechain/shared-bus warnings."),
        ] = True,
        dry_run: Annotated[
            bool,
            Field(description="If True (default), solo-measure active role tracks and return bounded dB fader adjustments without editing FL; set False to checkpoint and apply."),
        ] = True,
        ctx: Context | None = None,
    ) -> dict[str, Any]:
        """Solo active Mixer tracks by musical role, measure short-term LUFS via FL-only live capture, and plan or apply bounded genre/reference fader balance.

        Uses persistent project memory roles (`project_memory_get`) when available and falls back
        to track/channel name heuristics across canonical roles (`kick`, `bass_808`, `drums`,
        `vocal`, `lead`, `chords_pad`, `fx_perc`). Enforces `max_step_db` bounds and Master
        anti-clipping headroom, flags the worst spectrally overlapping role pair for
        `mixer_auto_unmask` / sidechain, saves a scoped mix checkpoint before live moves
        (`dry_run=False`), forwards MCP progress, and records before/after A/B audio when master
        captures exist. Always preview with `dry_run=True` first; requires `[audio]` extra.
        """
        pkg = _pkg()
        reference_path = _guard_optional_path(reference_path, mode="read", purpose="reference audio")
        missing = pkg._audio_deps_error()
        if missing:
            return missing
        if isinstance(seconds, bool) or not math.isfinite(seconds) or not 0.5 <= seconds <= 60.0:
            raise ValueError("seconds must be finite and between 0.5 and 60.0")
        if isinstance(max_step_db, bool) or not math.isfinite(max_step_db) or not 0.5 <= max_step_db <= 12.0:
            raise ValueError("max_step_db must be finite and between 0.5 and 12.0")
        pkg.mix_balance._resolve_profile(profile)
        pkg.mix_balance._validate_bar_range(start_bar, end_bar)
        if reference_path is not None and not Path(reference_path).expanduser().exists():
            return {"ok": False, "error": f"reference_path not found: {reference_path}"}

        live_audio = _get_live_audio()

        client = pkg.get_client()
        memory_roles = pkg._load_live_memory_roles(client)
        progress_cb, forwarder = pkg._make_balance_progress_cb(ctx)

        def _capture(sec: float, output_path: str | Path | None = None, strict_fl_only: bool = True) -> dict[str, Any]:
            return live_audio.capture_live(
                sec, output_path=output_path, strict_fl_only=strict_fl_only,
            )

        checkpoint: str | None = None
        before_preview: Path | None = None
        after_preview: Path | None = None
        before_loudness: dict[str, Any] | None = None
        after_loudness: dict[str, Any] | None = None

        def _try_master_snapshot(slug: str) -> tuple[Path | None, dict[str, Any] | None]:
            cap: dict[str, Any] | None = None
            try:
                cap, _, _ = pkg._capture_live_section(
                    client,
                    min(float(seconds), 4.0),
                    start_bar=start_bar,
                    end_bar=end_bar,
                    strict_fl_only=strict_fl_only,
                )
                wav_p = Path(str(cap["path"]))
                rep: dict[str, Any] | None = None
                try:
                    from ... import loudness

                    rep = loudness.report(str(wav_p))
                except Exception:
                    rep = None
                prev = pkg._retain_audio_preview(wav_p, slug)
                return prev, rep
            except Exception:
                log.debug("Optional master A/B snapshot (%s) skipped", slug, exc_info=True)
                return None, None
            finally:
                if cap and cap.get("temporary") and cap.get("path"):
                    Path(str(cap["path"])).unlink(missing_ok=True)

        try:
            if tracks is not None:
                for raw_t in tracks:
                    if isinstance(raw_t, bool) or not isinstance(raw_t, int) or raw_t <= 0:
                        raise ValueError(f"tracks must contain positive insert indices (>= 1), got {raw_t!r}")

            if not dry_run:
                scoped_tracks: list[int] | None = None
                if tracks is not None:
                    if tracks:
                        scoped_tracks = sorted({0, *tracks})
                else:
                    try:
                        all_t = (client.call("mixer.allTracks", include_empty=True, layout=True) or {}).get("tracks") or []
                        all_c = (client.call("channels.all") or {}).get("channels") or []
                        inferred_t = pkg.mix_balance.infer_mixer_roles(all_t, all_c, memory_roles=memory_roles)
                        if inferred_t:
                            scoped_tracks = sorted({0, *inferred_t})
                    except Exception:
                        scoped_tracks = None
                checkpoint = pkg.mix_session.automatic_name("pre-balance")
                pkg.mix_session.save(checkpoint, include_plugin_params=False, track_indices=scoped_tracks)
                before_preview, before_loudness = _try_master_snapshot("balance-before")

            result = pkg.mix_balance.balance_mix_live(
                client,
                _capture,
                profile=profile,
                reference_path=reference_path,
                tracks=tracks,
                seconds=seconds,
                start_bar=start_bar,
                end_bar=end_bar,
                max_step_db=max_step_db,
                strict_fl_only=strict_fl_only,
                preserve_routing=preserve_routing,
                dry_run=dry_run,
                progress_cb=progress_cb,
                memory_roles=memory_roles,
            )

            if checkpoint is not None:
                result["checkpoint"] = checkpoint
                result["undo_hint"] = f"mix_checkpoint_restore('{checkpoint}')"
            if memory_roles is not None:
                result["memory_roles_used"] = True

            # Allow explicit before/after audio paths if supplied by engine or capture.
            if result.get("before_audio_path") and before_preview is None:
                before_preview = pkg._retain_audio_preview(result["before_audio_path"], "balance-before")
            if result.get("after_audio_path"):
                after_preview = pkg._retain_audio_preview(result["after_audio_path"], "balance-after")
            elif not dry_run and result.get("applied") and before_preview is not None:
                after_preview, after_loudness = _try_master_snapshot("balance-after")

            if after_loudness is not None:
                pkg.session_console.record_meters(after_loudness)

            if before_preview is not None and after_preview is not None:
                ab = pkg.session_console.record_ab_audio(
                    before_preview,
                    after_preview,
                    label=f"Mix Balance ({result.get('profile', profile)})",
                    before_lufs=(before_loudness or {}).get("integrated_lufs"),
                    after_lufs=(after_loudness or {}).get("integrated_lufs"),
                    before_tp_db=(before_loudness or {}).get("true_peak_dbtp"),
                    after_tp_db=(after_loudness or {}).get("true_peak_dbtp"),
                )
                if ab is not None:
                    result["ab_audio_recorded"] = True
                result["_media"] = [
                    pkg.mcp_ux.make_media_entry("audio", before_preview, label="Before Mix Balance"),
                    pkg.mcp_ux.make_media_entry("audio", after_preview, label="After Mix Balance"),
                ]

            if forwarder is not None:
                forwarder(1.0, "Mix balance complete")
            return result
        finally:
            if forwarder is not None:
                forwarder.close()

    @tools.write("Bounce Live Multi-Track Stems", destructive=False)
    def mixer_bounce_stems(
        output_dir: Annotated[
            str,
            Field(description="Destination directory where sanitized `<index>_<name>.wav` stem WAVs and `stems_manifest.json` will be written."),
        ],
        tracks: Annotated[
            list[int] | None,
            Field(description="Optional list of 0-based Mixer track indices to bounce (0 = Master, 1..N = inserts); omit/None to bounce Master (when `include_master=True`) plus all active unmuted inserts."),
        ] = None,
        include_master: Annotated[
            bool,
            Field(description="If True (default), bounce the full unsoloed Master mix as `0_Master.wav` before soloing individual insert tracks."),
        ] = True,
        seconds: Annotated[
            float,
            Field(description="Live capture duration in seconds per bounced stem (0.5..480.0, default 8.0; supports full 8-minute tracks)."),
        ] = 8.0,
        tail_seconds: Annotated[
            float,
            Field(description="Optional extra reverb/delay tail capture in seconds appended to each stem (0.0..10.0, default 0.0)."),
        ] = 0.0,
        start_bar: Annotated[
            float | None,
            Field(description="Optional 1-based inclusive Playlist start bar to audition for every stem pass."),
        ] = None,
        end_bar: Annotated[
            float | None,
            Field(description="Optional 1-based exclusive Playlist end bar to loop during every stem pass."),
        ] = None,
        strict_fl_only: Annotated[
            bool,
            Field(description="If True (default), require process-isolated FL-only live audio capture and refuse desktop/browser fallback."),
        ] = True,
        preserve_routing: Annotated[
            bool,
            Field(description="If True (default), preserve downstream bus routing during solo capture by keeping non-Master destination buses unmuted and surfacing sidechain/shared-bus warnings."),
        ] = True,
        normalize_db: Annotated[
            float | None,
            Field(description="Optional stem peak normalization ceiling in dBFS (-24.0..0.0, e.g. -1.0); omit/None to preserve raw levels."),
        ] = None,
        normalize_mode: Annotated[
            Literal["linked", "independent", "none"],
            Field(description="Normalization mode when `normalize_db` is set: `'linked'` (default: one shared headroom gain across all non-master stems to preserve exact mix balance), `'independent'` (per-stem peak normalization), or `'none'`."),
        ] = "linked",
        group_by_bus: Annotated[
            bool,
            Field(description="If True, collapse bus-fed inserts into their top-level bus stems (e.g. Drum Bus, Synth Bus) instead of double-printing both feeders and buses (default False)."),
        ] = False,
        fx_return_mode: Annotated[
            Literal["printed_with_source", "isolated_wet", "all"],
            Field(description="How parallel FX return buses (e.g. reverb/delay sends whose feeders also route to Master) are handled (applies for both `group_by_bus=False` and `group_by_bus=True`): `'printed_with_source'` (default: skip duplicate parallel return stems since feeders already print through them), `'isolated_wet'` (temporarily mute feeder->Master direct sends to print pure wet returns and dry sources separately), or `'all'` (legacy print-every-bus)."),
        ] = "printed_with_source",
        ctx: Context | None = None,
    ) -> dict[str, Any]:
        """Solo active Mixer tracks one by one to record live FL-only multi-track WAV stems plus a BS.1770 `stems_manifest.json`.

        Bypasses FL Studio's interactive stem-export boundary while keeping FL open: supports
        full-length songs up to 480 s (8 minutes) plus 0–10 s reverb tails, captures the
        optional Master bus and each requested/active insert (or bus-grouped stems when
        `group_by_bus=True`) into sanitized `<index>_<name>.wav` files inside `output_dir`,
        optionally applies balance-preserving linked normalization (`normalize_mode='linked'`),
        unconditionally restores original solo/mute and transport state, forwards MCP progress,
        and attaches a playable preview via `_media`. Requires the `[audio]` extra.
        """
        pkg = _pkg()
        output_dir = str(
            path_guard.guard_path(output_dir, mode="write", purpose="stems output directory", allow_missing=True)
        )
        missing = pkg._audio_deps_error()
        if missing:
            return missing

        live_audio = _get_live_audio()

        client = pkg.get_client()
        progress_cb, forwarder = pkg._make_balance_progress_cb(ctx)

        def _capture(sec: float, output_path: str | Path | None = None, strict_fl_only: bool = True) -> dict[str, Any]:
            return live_audio.capture_live(
                sec, output_path=output_path, strict_fl_only=strict_fl_only,
            )

        try:
            result = pkg.mix_balance.bounce_live_stems(
                client,
                _capture,
                output_dir=output_dir,
                tracks=tracks,
                include_master=include_master,
                seconds=seconds,
                tail_seconds=tail_seconds,
                start_bar=start_bar,
                end_bar=end_bar,
                strict_fl_only=strict_fl_only,
                preserve_routing=preserve_routing,
                normalize_db=normalize_db,
                normalize_mode=normalize_mode,
                group_by_bus=group_by_bus,
                fx_return_mode=fx_return_mode,
                progress_cb=progress_cb,
            )
            stems = result.get("stems") or []
            if result.get("ok") and stems:
                chosen = next((s for s in stems if s.get("is_master")), stems[0])
                if isinstance(chosen.get("loudness"), dict):
                    pkg.session_console.record_meters(chosen["loudness"])
                stem_path = Path(str(chosen.get("path") or ""))
                if stem_path.is_file() and stem_path.stat().st_size > 0:
                    label = f"Stem Preview: {chosen.get('name') or stem_path.stem}"
                    # Stems are written as PCM_24; inline previews stay PCM16.
                    if pkg._is_pcm16_wav(stem_path) and pkg.mcp_ux.encode_audio_clip_wav(stem_path, max_sec=15.0) is not None:
                        result["_media"] = [pkg.mcp_ux.make_media_entry("audio", stem_path, label=label)]
                    else:
                        prev = pkg._retain_audio_preview(stem_path, f"stem-{chosen.get('track', 0)}")
                        media_path = prev if prev is not None else stem_path
                        result["_media"] = [pkg.mcp_ux.make_media_entry("audio", media_path, label=label)]
            if forwarder is not None:
                forwarder(1.0, f"Bounced {len(stems)} stem(s)")
            return result
        finally:
            if forwarder is not None:
                forwarder.close()

    @tools.write("Converge Multi-Track Mix Closed-Loop", destructive=True)
    def mixer_converge_mix(
        mode: Annotated[
            Literal["full", "kick_bass", "vocal_pocket"],
            Field(description="Closed-loop mix mode: `'full'` (all active role tracks + Master LUFS/True Peak), `'kick_bass'` (40–140 Hz kick/bass unmasking & mono correlation), or `'vocal_pocket'` (1.5–4 kHz instrumental pocket carving, 5–9 kHz de-essing, and vocal level balance)."),
        ] = "full",
        kick_track: Annotated[
            int | None,
            Field(description="Optional 1-based Mixer insert track index for Kick (auto-inferred from Mixer/Channel roles if omitted)."),
        ] = None,
        bass_track: Annotated[
            int | None,
            Field(description="Optional 1-based Mixer insert track index for 808/Bass (auto-inferred from Mixer/Channel roles if omitted)."),
        ] = None,
        vocal_track: Annotated[
            int | None,
            Field(description="Optional 1-based Mixer insert track index for Lead Vocal (auto-inferred from Mixer/Channel roles if omitted)."),
        ] = None,
        instrumental_tracks: Annotated[
            list[int] | None,
            Field(description="Optional list of 1-based Mixer insert track indices for instrumental/melodic tracks competing with vocals (auto-inferred if omitted)."),
        ] = None,
        target_lufs: Annotated[
            float,
            Field(description="Target Master integrated loudness in LUFS (-30.0..-3.0, default -14.0)."),
        ] = -14.0,
        ceiling_dbtp: Annotated[
            float,
            Field(description="Strict Master True Peak ceiling in dBTP (-6.0..0.0, default -1.0); exceeding this ceiling triggers automatic checkpoint rollback."),
        ] = -1.0,
        max_iterations: Annotated[
            int,
            Field(description="Maximum closed-loop Measure -> Adjust -> Verify iterations when `dry_run=False` (1..16, default 4)."),
        ] = 4,
        seconds: Annotated[
            float,
            Field(description="Live loopback capture duration in seconds per measurement pass (0.5..30.0, default 3.0)."),
        ] = 3.0,
        start_bar: Annotated[
            float | None,
            Field(description="Optional 1-based inclusive Playlist start bar to audition (e.g. main chorus/drop)."),
        ] = None,
        end_bar: Annotated[
            float | None,
            Field(description="Optional 1-based exclusive Playlist end bar to loop during capture."),
        ] = None,
        backend: Annotated[
            Literal["auto", "wasapi_process", "wasapi", "coreaudio_tap", "input"],
            Field(description="Live audio capture backend: `'auto'` (Windows WASAPI process/endpoint loopback / macOS CoreAudio Process Tap), `'wasapi_process'`, `'wasapi'`, `'coreaudio_tap'`, or `'input'`."),
        ] = "auto",
        device: Annotated[
            str | None,
            Field(description="Optional case-insensitive loopback/input device name substring (or PID for `'wasapi_process'`)."),
        ] = None,
        dry_run: Annotated[
            bool,
            Field(description="If True (default), measure baseline mix metrics and preview planned EQ/fader/stereo edits without changing FL Studio; set False to save mix checkpoints and run closed-loop convergence with guaranteed rollback."),
        ] = True,
    ) -> dict[str, Any]:
        """Run a closed-loop multi-track mix convergence pass (`full`, `kick_bass`, or `vocal_pocket`) with live audio feedback, mix checkpoints, and guaranteed non-regression rollback.

        Coordinates `closed_loop_mix` (`converge_multitrack_mix`, `converge_kick_bass_unmask`,
        or `converge_vocal_pocket`) over live FL Studio Mixer tracks via `mixer_listen`,
        `mixer_compare_masking`, `mixer_set_volume_db`, `mixer_set_eq_band`, `mixer_set_pan`,
        and `mixer_set_stereo_separation`. Saves scoped `mix_session` checkpoints before live
        edits and guarantees automatic rollback if Master True Peak exceeds `ceiling_dbtp` or
        the composite mix score worsens. Always preview with `dry_run=True` first; requires
        `[audio]` extra.
        """
        pkg = _pkg()
        if mode not in ("full", "kick_bass", "vocal_pocket"):
            raise ValueError(f"Unknown mode {mode!r}. Choose from: 'full', 'kick_bass', 'vocal_pocket'")
        if isinstance(max_iterations, bool) or not isinstance(max_iterations, int) or not 1 <= max_iterations <= 16:
            raise ValueError("max_iterations must be an integer between 1 and 16")
        if isinstance(seconds, bool) or not math.isfinite(seconds) or not 0.5 <= seconds <= 30.0:
            raise ValueError("seconds must be finite and between 0.5 and 30.0")
        if isinstance(target_lufs, bool) or not math.isfinite(target_lufs) or not -30.0 <= target_lufs <= -3.0:
            raise ValueError("target_lufs must be finite and between -30.0 and -3.0")
        if isinstance(ceiling_dbtp, bool) or not math.isfinite(ceiling_dbtp) or not -6.0 <= ceiling_dbtp <= 0.0:
            raise ValueError("ceiling_dbtp must be finite and between -6.0 and 0.0")
        for label, val in (("kick_track", kick_track), ("bass_track", bass_track), ("vocal_track", vocal_track)):
            if val is not None and (isinstance(val, bool) or not isinstance(val, int) or val < 1):
                raise ValueError(f"{label} must be a 1-based Mixer insert track index (>= 1), got {val!r}")
        if instrumental_tracks is not None:
            for item in instrumental_tracks:
                if isinstance(item, bool) or not isinstance(item, int) or item < 1:
                    raise ValueError(f"instrumental_tracks must contain 1-based insert indices (>= 1), got {item!r}")
        _validate_section_bars(start_bar, end_bar)

        missing = pkg._audio_deps_error()
        if missing:
            return missing

        client = pkg.get_client()
        all_tracks = (client.call("mixer.allTracks", include_empty=True, layout=True) or {}).get("tracks") or []
        all_channels = (client.call("channels.all") or {}).get("channels") or []
        memory_roles = pkg._load_live_memory_roles(client)
        inferred = pkg.mix_balance.infer_mixer_roles(all_tracks, all_channels, memory_roles=memory_roles)

        def _first_role(target_role: str, exclude: set[int] | None = None) -> int | None:
            skip = exclude or set()
            for t_idx in sorted(inferred):
                if t_idx not in skip and inferred[t_idx] == target_role:
                    return t_idx
            return None

        def _read_track_eq_map(track_idx: int) -> dict[int, dict[str, float]]:
            eq_resp = client.call("mixer.getEQ", track=track_idx) or {}
            out_eq: dict[int, dict[str, float]] = {}
            for row in eq_resp.get("bands") or ():
                if not isinstance(row, dict) or row.get("band") is None:
                    continue
                b = int(row["band"])
                raw_gain = _finite_float(row.get("gain_db"))
                raw_freq = _finite_float(row.get("freq_hz"))
                raw_bw = _finite_float(row.get("bandwidth"))
                default_hz = 80.0 if b == 0 else (1200.0 if b == 1 else 6800.0)
                out_eq[b] = {
                    "gain_db": raw_gain if raw_gain is not None else 0.0,
                    "freq_hz": raw_freq if (raw_freq is not None and raw_freq > 0.0) else default_hz,
                    "bandwidth": raw_bw if (raw_bw is not None and raw_bw > 0.0) else 0.5,
                }
            return out_eq

        def _read_track_info(track_idx: int) -> dict[str, Any]:
            resp = client.call("mixer.trackInfo", track=track_idx)
            return resp if isinstance(resp, dict) else {}

        def _apply_eq(*, track: int, band: int, freq_hz: float, gain_db: float, bandwidth: float = 0.5) -> dict[str, Any]:
            return tool_refs["mixer_set_eq_band"](
                track=track, band=band, gain_db=gain_db, freq_hz=freq_hz, bandwidth=bandwidth,
            )

        def _apply_gain(*, track: int, gain_db: float) -> dict[str, Any]:
            return tool_refs["mixer_set_volume_db"](track=track, db=gain_db)

        def _listen_master() -> dict[str, Any]:
            return tool_refs["mixer_listen"](
                seconds=seconds,
                start_bar=start_bar,
                end_bar=end_bar,
                target_lufs=target_lufs,
                backend=backend,
                device=device,
                include_media=False,
            )

        def _listen_master_with_lr() -> dict[str, Any]:
            cap: dict[str, Any] | None = None
            try:
                cap, section, started = pkg._capture_live_section(
                    client,
                    seconds,
                    start_bar=start_bar,
                    end_bar=end_bar,
                    backend=backend,
                    device=device,
                    strict_fl_only=False,
                )
            except Exception as exc:
                return {"ok": False, "error": str(exc)}
            wav = Path(str(cap.get("path") or ""))
            try:
                from ...loudness import report as loudness_report

                loud = loudness_report(str(wav), target_lufs)
                if isinstance(loud, dict):
                    pkg.session_console.record_meters(loud)
                lr_bal: tuple[float, float] | None = None
                if isinstance(loud, dict):
                    existing_imb = _finite_float(loud.get("stereo_imbalance_db"))
                    existing_bias = _finite_float(loud.get("stereo_lr_bias_db"))
                    if existing_imb is not None or existing_bias is not None:
                        bias_v = existing_bias if existing_bias is not None else (existing_imb or 0.0)
                        imb_v = existing_imb if existing_imb is not None else abs(bias_v)
                        lr_bal = (round(abs(imb_v), 3), round(bias_v, 3))
                if lr_bal is None and wav.is_file():
                    lr_bal = _measure_wav_lr_balance(wav)
                out_l: dict[str, Any] = {
                    "ok": True,
                    "section": section,
                    "started_playback": started,
                    "loudness": loud,
                }
                if lr_bal is not None:
                    out_l["stereo_imbalance_db"] = lr_bal[0]
                    out_l["stereo_lr_bias_db"] = lr_bal[1]
                return out_l
            except Exception as exc:
                return {"ok": False, "error": str(exc)}
            finally:
                if cap and cap.get("temporary") and cap.get("path"):
                    Path(str(cap["path"])).unlink(missing_ok=True)

        clm = pkg.closed_loop_mix

        def _measure_vocal_bundle(
            eff_vocal: int,
            eff_inst: list[int],
            cap_seconds: float,
            *,
            capture_vocal_stft: bool = False,
        ) -> dict[str, Any]:
            """Measure vocal intelligibility, sibilance, and composite interference across ALL `eff_inst` tracks."""
            pocket_specs = (
                ("Presence", ("Presence", "presence", "high_mid"), 3800.0),
                ("Upper-Mid", ("Upper-Mid", "upper_mid"), 1600.0),
            )
            band_vox_pwrs: dict[str, list[float]] = {}
            band_inst_pwr_sum: dict[str, float] = {}
            band_centers: dict[str, float] = {}
            diff_only_vals: dict[str, list[float]] = {}

            vox_rms_pwrs: list[float] = []
            inst_rms_pwr_sum = 0.0
            audible_inst_count = 0
            inst_pocket_pwr: dict[int, float] = {}
            per_track_metrics: dict[int, dict[str, Any]] = {}

            vox_air_pwrs: list[float] = []
            vox_body_pwrs: list[float] = []
            vox_pres_pwrs_track: list[float] = []
            vox_lm_pwrs_track: list[float] = []
            raw_vocal_wav: Path | None = None

            for t_inst in eff_inst:
                mask, _ = pkg._compare_masking_impl(
                    eff_vocal,
                    t_inst,
                    seconds=cap_seconds,
                    start_bar=start_bar,
                    end_bar=end_bar,
                    backend=backend,
                    device=device,
                )
                if isinstance(mask, dict) and mask.get("restore_warnings"):
                    raise SoloNotRestored(mask["restore_warnings"])
                if not isinstance(mask, dict) or not mask.get("ok") or mask.get("silent_a"):
                    return {"ok": False, "silent": True}
                if raw_vocal_wav is None:
                    for path_key in ("vocal_audio_path", "vocal_path", "path_a", "wav_a", "track_a_path"):
                        cand = mask.get(path_key)
                        if isinstance(cand, (str, Path)) and str(cand).strip():
                            cp = Path(str(cand)).expanduser()
                            if cp.is_file():
                                raw_vocal_wav = cp
                                break
                if mask.get("silent_b"):
                    inst_pocket_pwr[t_inst] = 0.0
                    continue

                audible_inst_count += 1
                bands = mask.get("bands") or {}

                rms_a = _finite_float(mask.get("rms_a_dbfs"))
                rms_b = _finite_float(mask.get("rms_b_dbfs"))
                if rms_a is not None:
                    vox_rms_pwrs.append(_db_to_power(rms_a))
                if rms_b is not None:
                    inst_rms_pwr_sum += _db_to_power(rms_b)

                seen_band_ids: set[int] = set()
                t_pocket_pwr = 0.0
                t_pres_db: float | None = None
                for slot_name, aliases, default_hz in pocket_specs:
                    entry = _lookup_masking_band(bands, *aliases)
                    if not entry or id(entry) in seen_band_ids:
                        continue
                    seen_band_ids.add(id(entry))
                    a_db = _finite_float(entry.get("a_dbfs"))
                    b_db = _finite_float(entry.get("b_dbfs"))
                    raw_hz = _finite_float(entry.get("center_hz"))
                    band_centers[slot_name] = raw_hz if (raw_hz is not None and raw_hz > 0.0) else default_hz
                    if a_db is not None and b_db is not None:
                        p_a = _db_to_power(a_db)
                        p_b = _db_to_power(b_db)
                        band_vox_pwrs.setdefault(slot_name, []).append(p_a)
                        band_inst_pwr_sum[slot_name] = band_inst_pwr_sum.get(slot_name, 0.0) + p_b
                        t_pocket_pwr += p_b
                        if slot_name == "Presence":
                            t_pres_db = b_db
                            vox_pres_pwrs_track.append(p_a)
                        elif t_pres_db is None:
                            t_pres_db = b_db
                    else:
                        d_db = _finite_float(entry.get("diff_db"))
                        if d_db is not None:
                            diff_only_vals.setdefault(slot_name, []).append(d_db)

                # Fallback to Mid if neither Presence nor Upper-Mid had data.
                if t_pocket_pwr <= 0.0 and not diff_only_vals:
                    mid_fb = _lookup_masking_band(bands, "Mid", "mid")
                    if mid_fb:
                        a_m = _finite_float(mid_fb.get("a_dbfs"))
                        b_m = _finite_float(mid_fb.get("b_dbfs"))
                        if a_m is not None and b_m is not None:
                            p_a = _db_to_power(a_m)
                            p_b = _db_to_power(b_m)
                            band_vox_pwrs.setdefault("Mid", []).append(p_a)
                            band_inst_pwr_sum["Mid"] = band_inst_pwr_sum.get("Mid", 0.0) + p_b
                            band_centers.setdefault("Mid", float(_finite_float(mid_fb.get("center_hz")) or 700.0))
                            t_pocket_pwr += p_b

                if t_pocket_pwr <= 0.0 and rms_b is not None:
                    t_pocket_pwr = _db_to_power(rms_b)
                inst_pocket_pwr[t_inst] = t_pocket_pwr

                # Per-track presence / low-mid bands for Mode 3 multi-track planning.
                lm_entry = _lookup_masking_band(bands, "Low-Mid", "low_mid")
                lm_a = _finite_float(lm_entry.get("a_dbfs"))
                lm_b = _finite_float(lm_entry.get("b_dbfs"))
                if lm_a is not None:
                    vox_lm_pwrs_track.append(_db_to_power(lm_a))
                t_bands: dict[str, float] = {}
                if t_pres_db is not None:
                    t_bands["presence"] = round(t_pres_db, 2)
                if lm_b is not None:
                    t_bands["low_mid"] = round(lm_b, 2)
                t_meta: dict[str, Any] = {}
                if rms_b is not None:
                    t_meta["lufs"] = round(rms_b, 2)
                if t_bands:
                    t_meta["bands"] = t_bands
                if t_meta:
                    per_track_metrics[t_inst] = t_meta

                # Vocal sibilance ("Air" / "sibilance" 6-16 kHz) relative to vocal "Presence"/"Upper-Mid"/"Mid".
                air_entry = _lookup_masking_band(bands, "sibilance", "Air", "air")
                air_a = _finite_float(air_entry.get("a_dbfs"))
                if air_a is not None:
                    vox_air_pwrs.append(_db_to_power(air_a))
                pres_entry = _lookup_masking_band(bands, "Presence", "presence", "high_mid")
                umid_entry = _lookup_masking_band(bands, "Upper-Mid", "upper_mid")
                mid_entry = _lookup_masking_band(bands, "Mid", "mid")
                body_p = 0.0
                seen_body: set[int] = set()
                for b_entry in (pres_entry, umid_entry, mid_entry):
                    if b_entry and id(b_entry) not in seen_body:
                        seen_body.add(id(b_entry))
                        va = _finite_float(b_entry.get("a_dbfs"))
                        if va is not None:
                            body_p += _db_to_power(va)
                if body_p > 0.0:
                    vox_body_pwrs.append(body_p)

            if audible_inst_count == 0:
                return {"ok": False, "silent": True}

            vox_rms = _power_to_db(sum(vox_rms_pwrs) / len(vox_rms_pwrs)) if vox_rms_pwrs else -18.0
            total_inst_rms = _power_to_db(inst_rms_pwr_sum) if inst_rms_pwr_sum > 0.0 else -18.0

            # Compute composite vocal intelligibility across Presence & Upper-Mid against ALL instrumentals.
            band_diffs: list[tuple[float, float, float, float]] = []  # (diff_db, center_hz, vox_db, comp_inst_db)
            for slot_name, v_pwrs in band_vox_pwrs.items():
                if not v_pwrs or slot_name not in band_inst_pwr_sum:
                    continue
                v_db = _power_to_db(sum(v_pwrs) / len(v_pwrs))
                i_db = _power_to_db(band_inst_pwr_sum[slot_name])
                band_diffs.append((v_db - i_db, band_centers.get(slot_name, 2700.0), v_db, i_db))

            pocket_hz = 2700.0
            vox_mask_db = 0.0
            if band_diffs:
                active_diffs = [row for row in band_diffs if row[3] >= -45.0]
                pool = active_diffs if active_diffs else band_diffs
                worst_diff, pocket_hz, worst_v_db, worst_i_db = min(pool, key=lambda item: item[0])
                intel_db = worst_diff
                vox_mask_db = float(clm._compute_band_masking_db(worst_v_db, worst_i_db))
            elif diff_only_vals:
                worst_slot, worst_list = min(diff_only_vals.items(), key=lambda kv: min(kv[1]))
                intel_db = min(worst_list)
                pocket_hz = band_centers.get(worst_slot, 2700.0)
                vox_mask_db = max(0.0, 10.0 - intel_db)
            else:
                intel_db = vox_rms - total_inst_rms
                vox_mask_db = float(clm._compute_band_masking_db(vox_rms, total_inst_rms))

            if vox_air_pwrs:
                air_p = sum(vox_air_pwrs) / len(vox_air_pwrs)
                if vox_body_pwrs:
                    body_ref_p = sum(vox_body_pwrs) / len(vox_body_pwrs)
                else:
                    body_ref_p = _db_to_power(vox_rms)
                sib_ratio = max(0.05, min(0.90, air_p / max(body_ref_p + air_p, 1e-12)))
            else:
                sib_ratio = 0.20

            stft_sib: dict[str, Any] | None = None
            if raw_vocal_wav is not None:
                stft_sib = _sibilance_ratio_from_vocal_wav(raw_vocal_wav, pkg.vocal_engine)
            elif capture_vocal_stft and eff_vocal >= 1:
                orig_vox_states = {
                    int(t["index"]): (bool(t.get("is_muted")), bool(t.get("is_solo")))
                    for t in all_tracks
                    if isinstance(t, dict) and isinstance(t.get("index"), int)
                }
                vox_cap: dict[str, Any] | None = None
                last_vox_solo: int | None = None
                try:
                    last_vox_solo = eff_vocal
                    client.call("mixer.solo", track=eff_vocal, solo=True)
                    vox_cap, _, _ = pkg._capture_live_section(
                        client,
                        min(cap_seconds, 4.0),
                        start_bar=start_bar,
                        end_bar=end_bar,
                        backend=backend,
                        device=device,
                        strict_fl_only=False,
                    )
                    if (
                        isinstance(vox_cap, dict)
                        and not vox_cap.get("silent_capture")
                        and vox_cap.get("path")
                    ):
                        stft_sib = _sibilance_ratio_from_vocal_wav(vox_cap["path"], pkg.vocal_engine)
                except Exception:
                    log.debug("Optional raw vocal STFT sibilance capture skipped", exc_info=True)
                finally:
                    try:
                        pkg._restore_solo_mute(client, orig_vox_states, last_vox_solo)
                    except Exception:
                        log.debug("Failed restoring solo/mute after vocal STFT check", exc_info=True)
                    if vox_cap and vox_cap.get("temporary") and vox_cap.get("path"):
                        Path(str(vox_cap["path"])).unlink(missing_ok=True)

            sibilance_freq_hz: float | None = None
            sibilance_source = "band_ratio"
            if stft_sib is not None:
                sib_ratio = stft_sib["sibilance_ratio"]
                sibilance_freq_hz = stft_sib["sibilance_freq_hz"]
                sibilance_source = "vocal_engine_stft"

            max_p = max(inst_pocket_pwr.values(), default=0.0)
            clash_weights: dict[int, float] = {}
            for t_inst in eff_inst:
                p_i = inst_pocket_pwr.get(t_inst, 0.0)
                if max_p > 0.0 and p_i > 0.0:
                    clash_weights[t_inst] = round(max(0.25, min(1.25, math.sqrt(p_i / max_p))), 3)
                else:
                    clash_weights[t_inst] = 0.25

            vox_bands: dict[str, float] = {}
            if vox_pres_pwrs_track:
                vox_bands["presence"] = round(_power_to_db(sum(vox_pres_pwrs_track) / len(vox_pres_pwrs_track)), 2)
            if vox_lm_pwrs_track:
                vox_bands["low_mid"] = round(_power_to_db(sum(vox_lm_pwrs_track) / len(vox_lm_pwrs_track)), 2)
            per_track_metrics[eff_vocal] = {
                "lufs": round(vox_rms, 2),
                **({"bands": vox_bands} if vox_bands else {}),
            }

            bundle_out: dict[str, Any] = {
                "ok": True,
                "silent": False,
                "intelligibility_db": round(intel_db, 3),
                "sibilance_ratio": round(sib_ratio, 4),
                "sibilance_source": sibilance_source,
                "vocal_to_inst_db": round(vox_rms - total_inst_rms, 3),
                "pocket_freq_hz": round(pocket_hz, 1),
                "instrumental_clash_weights": clash_weights,
                "vocal_masking_db": round(vox_mask_db, 3),
                "per_track_metrics": per_track_metrics,
            }
            if sibilance_freq_hz is not None:
                bundle_out["sibilance_freq_hz"] = sibilance_freq_hz
            return bundle_out

        # ------------------------------------------------------------------
        # Mode 1: Kick / Bass low-end unmasking
        # ------------------------------------------------------------------
        if mode == "kick_bass":
            eff_kick = kick_track if kick_track is not None else _first_role("kick")
            eff_bass = bass_track if bass_track is not None else _first_role("bass_808", exclude={eff_kick} if eff_kick else set())
            if eff_kick is None or eff_bass is None:
                raise ValueError(
                    "Could not auto-infer both kick and bass tracks; pass explicit `kick_track` and `bass_track` (1-based inserts)."
                )
            scoped = sorted({0, eff_kick, eff_bass})
            init_cp: str | None = None
            if not dry_run:
                init_cp = pkg.mix_session.automatic_name("pre-converge-kb")
                pkg.mix_session.save(init_cp, include_plugin_params=False, track_indices=scoped)
                client.call("project.saveUndo", name=f"fLMCP converge kick/bass ({eff_kick}/{eff_bass})")

            meas_tps: list[float | None] = []
            base_tp: list[float | None] = [None]

            def _measure_kb() -> dict[str, Any]:
                mask, _ = pkg._compare_masking_impl(
                    eff_kick,
                    eff_bass,
                    seconds=seconds,
                    start_bar=start_bar,
                    end_bar=end_bar,
                    backend=backend,
                    device=device,
                )
                if isinstance(mask, dict) and mask.get("restore_warnings"):
                    raise SoloNotRestored(mask["restore_warnings"])
                if not isinstance(mask, dict) or not mask.get("ok") or mask.get("silent_a") or mask.get("silent_b"):
                    return {"ok": False, "silent": True}
                mask_db, clash_hz, kick_low, bass_low = _extract_low_end_clash(mask, clm)

                low_corr = 0.85
                step_tp: float | None = None
                try:
                    ml = _listen_master()
                    loud = ml.get("loudness") if isinstance(ml, dict) else None
                    if isinstance(loud, dict):
                        if loud.get("low_end_correlation") is not None:
                            low_corr = float(loud["low_end_correlation"])
                        step_tp = _finite_float(loud.get("true_peak_dbtp"))
                        if step_tp is not None and base_tp[0] is None:
                            base_tp[0] = step_tp
                except Exception:
                    log.debug("Optional master listen during kick_bass skipped", exc_info=True)
                meas_tps.append(step_tp)

                bass_eq = _read_track_eq_map(eff_bass)
                kick_eq = _read_track_eq_map(eff_kick)
                bass_b0 = bass_eq.get(0) or {}
                kick_b0 = kick_eq.get(0) or {}
                bass_info = _read_track_info(eff_bass)
                return {
                    "ok": True,
                    "silent": False,
                    "masking_db": mask_db,
                    "clash_freq_hz": clash_hz,
                    "low_end_correlation": low_corr,
                    "kick_low_db": kick_low,
                    "bass_low_db": bass_low,
                    "bass_eq_db": float(bass_b0.get("gain_db", 0.0)),
                    "bass_eq_hz": float(bass_b0.get("freq_hz", clash_hz)),
                    "bass_eq_bw": float(bass_b0.get("bandwidth", 0.5)),
                    "kick_eq_db": float(kick_b0.get("gain_db", 0.0)),
                    "kick_eq_hz": float(kick_b0.get("freq_hz", 95.0 if clash_hz <= 75.0 else 58.0)),
                    "kick_eq_bw": float(kick_b0.get("bandwidth", 0.5)),
                    "bass_gain_db": float(bass_info.get("volume_db") if bass_info.get("volume_db") is not None else 0.0),
                }

            try:
                res = clm.converge_kick_bass_unmask(
                    kick_track=eff_kick,
                    bass_track=eff_bass,
                    measure_pair_fn=_measure_kb,
                    apply_eq_fn=_apply_eq,
                    apply_gain_fn=_apply_gain,
                    max_iterations=max_iterations,
                    dry_run=dry_run,
                )
            except Exception as exc:
                if init_cp is not None:
                    try:
                        pkg.mix_session.restore(init_cp)
                    except Exception:
                        log.debug("Rollback restore failed for %s", init_cp, exc_info=True)
                return {"ok": False, "mode": mode, "dry_run": dry_run, "checkpoint": init_cp, "rolled_back_to_best": init_cp is not None, "error": str(exc)}

            # Verify actual post-convergence Master True Peak (never use stale TP from a rejected iteration!).
            best_iter = int(res.get("best_iteration") or 0) if isinstance(res, dict) else 0
            if not dry_run and init_cp is not None and isinstance(res, dict) and best_iter > 0:
                verified_tp: float | None = None
                try:
                    ml_post = _listen_master()
                    loud_post = ml_post.get("loudness") if isinstance(ml_post, dict) else None
                    if isinstance(loud_post, dict):
                        verified_tp = _finite_float(loud_post.get("true_peak_dbtp"))
                except Exception:
                    log.debug("Post-convergence master True Peak verification skipped", exc_info=True)
                if verified_tp is None and 0 < best_iter < len(meas_tps):
                    verified_tp = meas_tps[best_iter]
                if (
                    verified_tp is not None
                    and verified_tp > ceiling_dbtp + 0.05
                    and (base_tp[0] is None or verified_tp > base_tp[0] + 0.05)
                ):
                    pkg.mix_session.restore(init_cp)
                    res["rolled_back_to_best"] = True
                    res["true_peak_rollback"] = True
                    res["converged"] = False
                    res["best_iteration"] = 0
                    if "baseline_masking_db" in res:
                        res["final_masking_db"] = res["baseline_masking_db"]
                        res["masking_reduction_db"] = 0.0
                    if "baseline_correlation" in res:
                        res["final_correlation"] = res["baseline_correlation"]
                    res["applied_eq"] = []
                    res["applied_gain"] = []
            return {**res, "mode": mode, "checkpoint": init_cp}

        # ------------------------------------------------------------------
        # Mode 2: Vocal pocket carving & sibilance control
        # ------------------------------------------------------------------
        if mode == "vocal_pocket":
            eff_vocal = vocal_track if vocal_track is not None else _first_role("vocal")
            if eff_vocal is None:
                raise ValueError("Could not auto-infer vocal track; pass explicit `vocal_track` (1-based insert).")
            if instrumental_tracks is not None:
                eff_inst = [t for t in instrumental_tracks if t != eff_vocal]
            else:
                eff_inst = [
                    t for t, r in sorted(inferred.items())
                    if t != eff_vocal and r in ("lead", "chords_pad", "drums", "fx_perc")
                ]
            if not eff_inst:
                raise ValueError(
                    "Could not auto-infer competing instrumental tracks; pass explicit `instrumental_tracks` (1-based inserts)."
                )
            scoped = sorted({0, eff_vocal, *eff_inst})
            init_cp = None
            if not dry_run:
                init_cp = pkg.mix_session.automatic_name("pre-converge-vocal")
                pkg.mix_session.save(init_cp, include_plugin_params=False, track_indices=scoped)
                client.call("project.saveUndo", name=f"fLMCP converge vocal pocket (track {eff_vocal})")

            meas_tps_v: list[float | None] = []
            base_tp_v: list[float | None] = [None]
            sib_meta_v: dict[str, Any] = {}

            def _measure_vocal() -> dict[str, Any]:
                vb = _measure_vocal_bundle(eff_vocal, eff_inst, seconds, capture_vocal_stft=True)
                if not vb.get("ok"):
                    return {"ok": False, "silent": True}
                if vb.get("sibilance_source"):
                    sib_meta_v["sibilance_source"] = vb["sibilance_source"]
                if vb.get("sibilance_freq_hz") is not None:
                    sib_meta_v["sibilance_freq_hz"] = vb["sibilance_freq_hz"]

                step_tp_v: float | None = None
                try:
                    ml = _listen_master()
                    loud = ml.get("loudness") if isinstance(ml, dict) else None
                    if isinstance(loud, dict):
                        step_tp_v = _finite_float(loud.get("true_peak_dbtp"))
                        if step_tp_v is not None and base_tp_v[0] is None:
                            base_tp_v[0] = step_tp_v
                except Exception:
                    log.debug("Optional master listen during vocal_pocket skipped", exc_info=True)
                meas_tps_v.append(step_tp_v)

                inst_eq_db = {t: float((_read_track_eq_map(t).get(1) or {}).get("gain_db", 0.0)) for t in eff_inst}
                vox_eq = _read_track_eq_map(eff_vocal)
                vox_info = _read_track_info(eff_vocal)
                vox_meas: dict[str, Any] = {
                    "ok": True,
                    "silent": False,
                    "intelligibility_db": vb["intelligibility_db"],
                    "sibilance_ratio": vb["sibilance_ratio"],
                    "vocal_to_inst_db": vb["vocal_to_inst_db"],
                    "pocket_freq_hz": vb["pocket_freq_hz"],
                    "instrumental_clash_weights": vb["instrumental_clash_weights"],
                    "inst_eq_db": inst_eq_db,
                    "vocal_deess_db": float((vox_eq.get(2) or {}).get("gain_db", 0.0)),
                    "vocal_gain_db": float(vox_info.get("volume_db") if vox_info.get("volume_db") is not None else 0.0),
                }
                if vb.get("sibilance_freq_hz") is not None:
                    vox_meas["sibilance_freq_hz"] = vb["sibilance_freq_hz"]
                return vox_meas

            try:
                res = clm.converge_vocal_pocket(
                    vocal_track=eff_vocal,
                    instrumental_tracks=eff_inst,
                    measure_fn=_measure_vocal,
                    apply_eq_fn=_apply_eq,
                    apply_gain_fn=_apply_gain,
                    max_iterations=max_iterations,
                    dry_run=dry_run,
                )
            except Exception as exc:
                if init_cp is not None:
                    try:
                        pkg.mix_session.restore(init_cp)
                    except Exception:
                        log.debug("Rollback restore failed for %s", init_cp, exc_info=True)
                return {"ok": False, "mode": mode, "dry_run": dry_run, "checkpoint": init_cp, "rolled_back_to_best": init_cp is not None, "error": str(exc)}

            # Verify actual post-convergence Master True Peak (never use stale TP from a rejected iteration!).
            best_iter_v = int(res.get("best_iteration") or 0) if isinstance(res, dict) else 0
            if not dry_run and init_cp is not None and isinstance(res, dict) and best_iter_v > 0:
                verified_tp_v: float | None = None
                try:
                    ml_post_v = _listen_master()
                    loud_post_v = ml_post_v.get("loudness") if isinstance(ml_post_v, dict) else None
                    if isinstance(loud_post_v, dict):
                        verified_tp_v = _finite_float(loud_post_v.get("true_peak_dbtp"))
                except Exception:
                    log.debug("Post-convergence vocal master True Peak verification skipped", exc_info=True)
                if verified_tp_v is None and 0 < best_iter_v < len(meas_tps_v):
                    verified_tp_v = meas_tps_v[best_iter_v]
                if (
                    verified_tp_v is not None
                    and verified_tp_v > ceiling_dbtp + 0.05
                    and (base_tp_v[0] is None or verified_tp_v > base_tp_v[0] + 0.05)
                ):
                    pkg.mix_session.restore(init_cp)
                    res["rolled_back_to_best"] = True
                    res["true_peak_rollback"] = True
                    res["converged"] = False
                    res["best_iteration"] = 0
                    if "baseline_intelligibility_db" in res:
                        res["final_intelligibility_db"] = res["baseline_intelligibility_db"]
                        res["intelligibility_gain_db"] = 0.0
                    if "baseline_sibilance_ratio" in res:
                        res["final_sibilance_ratio"] = res["baseline_sibilance_ratio"]
                    res["applied_eq"] = []
                    res["applied_gain"] = []
            return {**res, "mode": mode, "checkpoint": init_cp, **sib_meta_v}

        # ------------------------------------------------------------------
        # Mode 3: Full multi-track mix convergence
        # ------------------------------------------------------------------
        role_map = dict(inferred)
        if kick_track is not None:
            role_map[kick_track] = "kick"
        if bass_track is not None:
            role_map[bass_track] = "bass_808"
        if vocal_track is not None:
            role_map[vocal_track] = "vocal"
        if instrumental_tracks:
            for idx_i in instrumental_tracks:
                role_map.setdefault(idx_i, "lead")
        if not role_map:
            for row in all_tracks:
                if isinstance(row, dict) and isinstance(row.get("index"), int) and row["index"] >= 1:
                    if not row.get("is_muted") and (row.get("customized") or row.get("slots")):
                        role_map[row["index"]] = "other"

        tracks_spec = [{"track": t_idx, "role": role} for t_idx, role in sorted(role_map.items())]
        scoped_tracks = sorted({0, *(t["track"] for t in tracks_spec)})
        init_limiter = _find_master_limiter_ceiling(client, pkg._parse_display, full_layout=not dry_run)
        limiter_snapshots: dict[str, dict[str, Any]] = {}
        # A checkpoint describes everything we must verify, but it doesn't
        # authorize undoing producer edits to controls we never sent.
        dispatches: list[tuple[int, str]] = []
        positions: dict[str, int] = {}

        init_cp = None
        expected_control = None
        if not dry_run:
            init_cp = pkg.mix_session.automatic_name("pre-converge-mix")
            if init_limiter is not None:
                expected_control = dict(index=0, slot=init_limiter["slot"], param=init_limiter["param"],
                                        layout=init_limiter["layout"], **init_limiter["guard"])
            try:
                pkg.mix_session.save(
                    init_cp, include_plugin_params=init_limiter is not None,
                    track_indices=scoped_tracks, expected_control=expected_control,
                )
            except ValueError as exc:
                return {"ok": False, "mode": mode, "dry_run": False, "checkpoint": None,
                        "rolled_back_to_best": False, "error": str(exc)}
            if init_limiter is not None:
                limiter_snapshots[init_cp] = init_limiter
            positions[init_cp] = 0
            client.call("project.saveUndo", name="fLMCP converge multi-track mix")

        snap_counter = [0]
        last_measured_tp: list[float | None] = [None]
        full_warnings: list[str] = []
        limiter_fallback_used: list[str | None] = [None]

        def _checked_limiter() -> dict[str, Any] | None:
            current = _find_master_limiter_ceiling(client, pkg._parse_display, verify_values=True)
            if current is None and init_limiter is None:
                return None
            if not current or not init_limiter or any(
                current[k] != init_limiter[k] for k in ("slot", "param", "guard", "layout")
            ):
                raise ValueError("Master limiter changed during mix convergence")
            current["layout"] = init_limiter["layout"]  # share the verified tuple across iterations
            return current

        def _measure_full() -> dict[str, Any]:
            listen = _listen_master_with_lr()
            if not isinstance(listen, dict) or not listen.get("ok"):
                return {"ok": False, "silent": True}
            loud = listen.get("loudness")
            if not isinstance(loud, dict) or loud.get("integrated_lufs") is None or loud.get("true_peak_dbtp") is None:
                return {"ok": False, "silent": True}

            tp_now = float(loud["true_peak_dbtp"])
            last_measured_tp[0] = tp_now

            bands = loud.get("bands") or {}
            hm_band = _lookup_masking_band(bands, "High-Mid", "Presence", "high_mid")
            lm_band = _lookup_masking_band(bands, "Low-Mid", "low_mid")
            hm_rel = _finite_float(hm_band.get("relative_db"))
            lm_rel = _finite_float(lm_band.get("relative_db"))
            harsh_db = max(0.0, hm_rel - (-10.0)) if hm_rel is not None else 0.0
            mud_db = max(0.0, lm_rel - (-8.0)) if lm_rel is not None else 0.0
            master_pres_rms = _finite_float(hm_band.get("rms_dbfs"))
            master_lm_rms = _finite_float(lm_band.get("rms_dbfs"))

            master_info = _read_track_info(0)
            master_gain_db = float(master_info.get("volume_db") if master_info.get("volume_db") is not None else 0.0)
            per_track: dict[int, dict[str, Any]] = {}
            for spec in tracks_spec:
                t_idx = int(spec["track"])
                t_info = _read_track_info(t_idx)
                per_track[t_idx] = {
                    "track": t_idx,
                    "role": spec["role"],
                    "gain_db": float(t_info.get("volume_db") if t_info.get("volume_db") is not None else 0.0),
                    "pan": float(t_info.get("pan") if t_info.get("pan") is not None else 0.0),
                    "stereo_separation": float(t_info.get("stereo_separation") if t_info.get("stereo_separation") is not None else 0.0),
                    "eq": _read_track_eq_map(t_idx),
                }

            # Kick/Bass low-end masking with real Title Case bands and real peak clash frequency.
            kb_mask_db = 0.0
            kb_clash_hz: float | None = None
            eff_k = kick_track if kick_track is not None else _first_role("kick")
            eff_b = bass_track if bass_track is not None else _first_role("bass_808", exclude={eff_k} if eff_k else set())
            if eff_k is not None and eff_b is not None:
                try:
                    mk, _ = pkg._compare_masking_impl(
                        eff_k, eff_b, seconds=min(seconds, 2.0), start_bar=start_bar, end_bar=end_bar,
                        backend=backend, device=device,
                    )
                    if isinstance(mk, dict) and mk.get("restore_warnings"):
                        raise SoloNotRestored(mk["restore_warnings"])
                    if isinstance(mk, dict) and mk.get("ok") and not mk.get("silent_a") and not mk.get("silent_b"):
                        kb_mask_db, kb_clash_hz, _kl, _bl = _extract_low_end_clash(mk, clm)
                        mk_bands = mk.get("bands") or {}
                        mk_pres = _lookup_masking_band(mk_bands, "Presence", "presence", "high_mid")
                        mk_lm = _lookup_masking_band(mk_bands, "Low-Mid", "low_mid")
                        for t_id, side_key, rms_key in ((eff_k, "a_dbfs", "rms_a_dbfs"), (eff_b, "b_dbfs", "rms_b_dbfs")):
                            if t_id not in per_track:
                                continue
                            rms_t = _finite_float(mk.get(rms_key))
                            if rms_t is not None:
                                per_track[t_id]["lufs"] = round(rms_t, 2)
                            tb = dict(per_track[t_id].get("bands") or {})
                            pv = _finite_float(mk_pres.get(side_key))
                            lv = _finite_float(mk_lm.get(side_key))
                            if pv is not None:
                                tb["presence"] = round(pv, 2)
                            if lv is not None:
                                tb["low_mid"] = round(lv, 2)
                            if tb:
                                per_track[t_id]["bands"] = tb
                except SoloNotRestored:
                    raise
                except Exception:
                    log.debug("Optional kick/bass masking check inside full converge skipped", exc_info=True)

            # Vocal intelligibility & sibilance when both vocal and instrumental track(s) exist.
            eff_v = vocal_track if vocal_track is not None else _first_role("vocal")
            if instrumental_tracks is not None:
                eff_inst_full = [t for t in instrumental_tracks if t != eff_v]
            else:
                eff_inst_full = [
                    t for t, r in sorted(role_map.items())
                    if t != eff_v and r in ("lead", "chords_pad", "drums", "fx_perc")
                ]
            has_vocal = False
            vox_intel_db: float | None = None
            vox_sib_ratio: float | None = None
            vox_to_inst_db: float | None = None
            vox_mask_db = 0.0
            if eff_v is not None and eff_inst_full:
                try:
                    vb = _measure_vocal_bundle(eff_v, eff_inst_full, min(seconds, 2.0))
                    if vb.get("ok"):
                        has_vocal = True
                        vox_intel_db = vb["intelligibility_db"]
                        vox_sib_ratio = vb["sibilance_ratio"]
                        vox_to_inst_db = vb["vocal_to_inst_db"]
                        vox_mask_db = float(vb.get("vocal_masking_db") or 0.0)
                        for t_id, t_metrics in (vb.get("per_track_metrics") or {}).items():
                            if t_id not in per_track:
                                continue
                            if "lufs" in t_metrics:
                                per_track[t_id]["lufs"] = t_metrics["lufs"]
                            if "bands" in t_metrics:
                                tb = dict(per_track[t_id].get("bands") or {})
                                tb.update(t_metrics["bands"])
                                per_track[t_id]["bands"] = tb
                except SoloNotRestored:
                    raise
                except Exception:
                    log.debug("Optional vocal pocket measurement inside full converge skipped", exc_info=True)

            # Gracefully populate missing per-track bands from live Master spectral fallback when available.
            if master_pres_rms is not None or master_lm_rms is not None:
                for t_info_row in per_track.values():
                    tb = dict(t_info_row.get("bands") or {})
                    if "presence" not in tb and master_pres_rms is not None:
                        tb["presence"] = round(master_pres_rms, 2)
                    if "low_mid" not in tb and master_lm_rms is not None:
                        tb["low_mid"] = round(master_lm_rms, 2)
                    if tb:
                        t_info_row["bands"] = tb

            cur_limiter = (_find_master_limiter_ceiling(client, pkg._parse_display, full_layout=False)
                           if dry_run else _checked_limiter())
            cur_limiter_db = cur_limiter.get("ceiling_db") if cur_limiter is not None else None

            snap_tag: str | None = init_cp
            if not dry_run:
                idx_s = snap_counter[0]
                snap_counter[0] += 1
                if idx_s > 0:
                    snap_tag = pkg.mix_session.automatic_name(f"converge-iter-{idx_s}")
                    pkg.mix_session.save(
                        snap_tag,
                        include_plugin_params=bool(cur_limiter is not None or init_limiter is not None),
                        track_indices=scoped_tracks,
                        expected_control=expected_control,
                    )
                    if cur_limiter is not None:
                        limiter_snapshots[snap_tag] = cur_limiter
                    positions[snap_tag] = len(dispatches)

            stereo_imb = float(_finite_float(listen.get("stereo_imbalance_db")) or 0.0)
            stereo_bias = float(_finite_float(listen.get("stereo_lr_bias_db")) or 0.0)
            overall_mask_db = round(max(kb_mask_db, vox_mask_db), 3)

            meas_out: dict[str, Any] = {
                "ok": True,
                "silent": False,
                "integrated_lufs": float(loud["integrated_lufs"]),
                "true_peak_dbtp": tp_now,
                "low_end_correlation": float(loud["low_end_correlation"]) if loud.get("low_end_correlation") is not None else 0.85,
                "overall_correlation": float(loud["correlation"]) if loud.get("correlation") is not None else 0.75,
                "width_side_mid": float(loud["width_side_mid"]) if loud.get("width_side_mid") is not None else 0.45,
                "stereo_imbalance_db": stereo_imb,
                "stereo_lr_bias_db": stereo_bias,
                "harshness_db": round(harsh_db, 3),
                "mud_db": round(mud_db, 3),
                "kick_bass_masking_db": round(kb_mask_db, 3),
                "vocal_masking_db": round(vox_mask_db, 3),
                "overall_masking_db": overall_mask_db,
                "master_gain_db": master_gain_db,
                "tracks": per_track,
                "snapshot": snap_tag,
            }
            if kb_clash_hz is not None:
                meas_out["kick_bass_clash_hz"] = kb_clash_hz
            if has_vocal:
                meas_out["has_vocal"] = True
                meas_out["vocal_intelligibility_db"] = vox_intel_db
                meas_out["sibilance_ratio"] = vox_sib_ratio
                if vox_to_inst_db is not None:
                    meas_out["vocal_to_inst_db"] = vox_to_inst_db
            if cur_limiter_db is not None:
                meas_out["limiter_ceiling_db"] = cur_limiter_db
            return meas_out

        def _dispatch(action, field, send, /, *args, **kwargs):
            from ...protocol import CommandNotRun

            dispatches.append((kwargs.get("track", 0), field))
            try:
                reply = send(*args, **kwargs)
            except CommandNotRun as exc:
                # The fader/EQ write can succeed before a *readback* is cancelled.
                if exc.action == action:
                    dispatches.pop()
                raise
            if isinstance(reply, dict) and reply.get("ok") is False and reply.get("not_run") is True:
                dispatches.pop()
            return reply

        def _apply_full(actions: list[dict[str, Any]]) -> dict[str, Any]:
            from ._core import _set_volume_db

            master_trimmed_down = False
            for act in actions:
                kind = act.get("kind")
                if kind == "eq_band":
                    from ._fx_eq import _set_eq_band

                    band = int(act["band"])
                    r = _dispatch(
                        "mixer.setEQBand", f"eq.{band}", _set_eq_band, client, report_rejection=True,
                        track=int(act["track"]),
                        band=band,
                        freq_hz=float(act["freq_hz"]),
                        gain_db=float(act["after_db"]),
                        bandwidth=float(act.get("bandwidth", 0.5)),
                    )
                elif kind in ("gain_db", "master_volume_db"):
                    t_id = int(act["track"])
                    r = _dispatch("mixer.setVolumeDb", "volume", _set_volume_db, client,
                                  track=t_id, db=float(act["after_db"]), report_rejection=True)
                    if kind == "master_volume_db" and t_id == 0:
                        delta_v = _finite_float(act.get("delta_db"))
                        if delta_v is not None and delta_v < -0.05:
                            master_trimmed_down = True
                elif kind == "pan":
                    r = _dispatch("mixer.setPan", "pan", client.call, "mixer.setPan",
                                  track=int(act["track"]), pan=float(act["after"]), report_rejection=True)
                elif kind == "stereo_separation":
                    r = _dispatch("mixer.setStereoSep", "stereo_separation", client.call, "mixer.setStereoSep",
                                  track=int(act["track"]), separation=float(act["after"]), report_rejection=True)
                elif kind == "limiter_ceiling_db":
                    target_ceil = float(act["after_db"])
                    lim = _checked_limiter()
                    if lim is not None:
                        r = _dispatch(
                            "plugins.setParamValue", "ceiling", client.call, "plugins.setParamValue",
                            report_rejection=True,
                            index=0,
                            slot=lim["slot"],
                            location="mixer",
                            param=lim["param"],
                            target=f"{target_ceil:.2f} dB",
                            **lim["guard"],
                        )
                    elif master_trimmed_down:
                        limiter_fallback_used[0] = "master_volume_db"
                        warn_msg = (
                            "No Master limiter plugin found on track 0; relying on Master fader ceiling trim "
                            "applied in this pass."
                        )
                        if warn_msg not in full_warnings:
                            full_warnings.append(warn_msg)
                        r = {"ok": True}
                    else:
                        # No Master limiter slot and Master fader was not trimmed yet: apply safe equivalent trim.
                        m_info = _read_track_info(0)
                        cur_m_vol = float(m_info.get("volume_db") if m_info.get("volume_db") is not None else 0.0)
                        before_c = _finite_float(act.get("before_db"))
                        trim_db: float | None = None
                        if last_measured_tp[0] is not None and last_measured_tp[0] > target_ceil:
                            trim_db = -min(14.0, (last_measured_tp[0] - target_ceil) + 0.5)
                        elif before_c is not None and before_c > target_ceil:
                            trim_db = -min(14.0, before_c - target_ceil)
                        if trim_db is None:
                            return {"ok": False, "error": "No Master limiter plugin found to adjust ceiling_db"}
                        target_m_vol = round(max(-20.0, min(3.0, cur_m_vol + trim_db)), 2)
                        if abs(target_m_vol - cur_m_vol) < 0.1:
                            return {
                                "ok": False,
                                "error": "No Master limiter plugin found to adjust ceiling_db and Master fader is already at floor",
                            }
                        r = _dispatch("mixer.setVolumeDb", "volume", _set_volume_db, client,
                                      track=0, db=target_m_vol, report_rejection=True)
                        if not (isinstance(r, dict) and r.get("ok") is False):
                            limiter_fallback_used[0] = "master_volume_db"
                            warn_msg = (
                                f"No Master limiter plugin found on track 0; trimmed Master fader to "
                                f"{target_m_vol:+.2f} dB as ceiling fallback."
                            )
                            if warn_msg not in full_warnings:
                                full_warnings.append(warn_msg)
                else:
                    return {"ok": False, "error": f"Unsupported mix action kind: {kind!r}"}
                if isinstance(r, dict) and r.get("ok") is False:
                    return {"ok": False, "error": str(r.get("error") or f"Action {kind!r} failed")}
            return {"ok": True}

        def _restore_full(snapshot: Any) -> dict[str, Any]:
            from ...plugin_reads import require_normalized

            target_cp = snapshot if isinstance(snapshot, str) and snapshot else init_cp
            if not target_cp:
                return {"ok": False, "error": "Missing mix checkpoint"}
            try:
                # The mix diff normally tolerates float noise. Use the actual
                # checkpoint precision for a ceiling we attempted to change.
                position = positions[target_cp]
                fields = set(dispatches[position:])
                limiter_touched = (0, "ceiling") in fields
                out_rb = pkg.mix_session.restore(target_cp, only_fields=fields,
                                                 exact_control=expected_control if limiter_touched else None)
                if out_rb.get("ok") is not True:
                    reason = out_rb.get("error") or out_rb.get("verification_error") or "Mixer differences remain"
                    if out_rb.get("remaining"):
                        first = out_rb["remaining"][0]
                        reason = f"{reason} ({first['field']}, got {first['before']}, expected {first['after']})"
                    return {**out_rb, "ok": False, "error": f"{target_cp}: {reason}"}
                # mix_session already verified the full plugin diff. Never
                # overwrite that result with a separate discovery reading.
                if limiter_touched and "changes" not in out_rb:
                    # A fader-only restore without a diff needs explicit
                    # verification of the control this run edited.
                    saved = limiter_snapshots[target_cp]
                    require_normalized(saved["value"], saved["param"])
                    current = _checked_limiter()
                    if not current or any(current[k] != saved[k] for k in ("slot", "param", "guard", "layout")):
                        raise ValueError("Master limiter changed since checkpoint")
                    if current["value"] != saved["value"]:
                        written = client.call("plugins.setParam", index=0, location="mixer", slot=saved["slot"],
                                              param=saved["param"], value=saved["value"], **saved["guard"])
                        if written.get("ok") is False or _checked_limiter()["value"] != saved["value"]:
                            raise ValueError(written.get("error") or "Master limiter restore not verified")
                del dispatches[position:]
                return out_rb
            except Exception as exc:
                return {"ok": False, "error": f"{target_cp}: {exc}"}

        try:
            res = clm.converge_multitrack_mix(
                tracks=tracks_spec,
                measure_fn=_measure_full,
                apply_fn=_apply_full,
                restore_fn=_restore_full,
                max_iterations=max_iterations,
                ceiling_dbtp=ceiling_dbtp,
                target_lufs=target_lufs,
                dry_run=dry_run,
            )
        except Exception as exc:
            restored = _restore_full(init_cp) if init_cp else {}
            return {
                "ok": False,
                "mode": mode,
                "dry_run": dry_run,
                "checkpoint": init_cp,
                "rolled_back_to_best": restored.get("ok") is True,
                **({"rollback_error": restored["error"]} if "error" in restored else {}),
                "error": str(exc),
            }

        # Guaranteed hard safety rollback if final state ever worsened or breached True Peak.
        if res.get("rollback_error"):
            res["rolled_back_to_best"] = False
        elif not dry_run and init_cp is not None and isinstance(res, dict):
            base_s = float(res.get("baseline_score") or 0.0)
            fin_s = float(res.get("final_score") or 0.0)
            fin_tp = res.get("final_true_peak_dbtp")
            base_tp_f = res.get("baseline_true_peak_dbtp")
            tp_breach = (
                fin_tp is not None
                and float(fin_tp) > ceiling_dbtp + 0.05
                and (base_tp_f is None or float(fin_tp) > float(base_tp_f) + 0.05)
            )
            if fin_s < base_s - 0.01 or tp_breach:
                restored = _restore_full(init_cp)
                if not restored["ok"]:
                    return {**res, "ok": False, "mode": mode, "checkpoint": init_cp, "tracks": tracks_spec,
                            "rolled_back_to_best": False, "converged": False, "rollback_error": restored["error"],
                            "error": res.get("error") or f"Rollback failed: {restored['error']}"}
                res["rolled_back_to_best"] = True
                res["converged"] = False
                res["best_iteration"] = 0
                res["final_score"] = base_s
                res["score_gain"] = 0.0
                if "baseline_masking_db" in res:
                    res["final_masking_db"] = res["baseline_masking_db"]
                    res["masking_reduction_db"] = 0.0
                if "baseline_true_peak_dbtp" in res:
                    res["final_true_peak_dbtp"] = res["baseline_true_peak_dbtp"]
                    res["true_peak_violation"] = bool(
                        base_tp_f is not None and float(base_tp_f) > ceiling_dbtp + 0.05
                    )
                if "baseline_breakdown" in res:
                    res["final_breakdown"] = res["baseline_breakdown"]
                if tp_breach:
                    res["true_peak_rollback"] = True

        out_full: dict[str, Any] = {**res, "mode": mode, "checkpoint": init_cp, "tracks": tracks_spec}
        if limiter_fallback_used[0] is not None:
            out_full["limiter_ceiling_fallback"] = limiter_fallback_used[0]
        if full_warnings:
            out_full["warnings"] = full_warnings
        return out_full

    @tools.read("Match Mix to Reference Track")
    def mixer_match_reference(
        reference_path: Annotated[str, Field(description="Path to the reference audio file (WAV/FLAC/OGG/MP3) to match against.")],
        mix_path: Annotated[str | None, Field(description="Optional path to your rendered mix audio file to compare against `reference_path`. Omit with `flp_path` to analyze a saved `.flp` offline, or omit both to capture live FL Studio audio.")] = None,
        flp_path: Annotated[str | None, Field(description="Optional path to a saved `.flp` project to preview offline and compare against `reference_path` with track-aware recommendations.")] = None,
        platform: Annotated[Literal["spotify", "apple_music", "youtube", "club", "broadcast", "soundcloud"], Field(description="Target streaming/delivery platform for compliance checks (default 'spotify').")] = "spotify",
        max_eq_move_db: Annotated[float, Field(description="Maximum safe per-band EQ adjustment in dB (0.5..12.0, default 4.0).")] = 4.0,
        max_seconds: Annotated[float, Field(description="Maximum preview duration in seconds when analyzing `flp_path` offline (2..120, default 30.0).")] = 30.0,
        listen_seconds: Annotated[float, Field(description="Capture duration in seconds when neither `mix_path` nor `flp_path` is provided and FL Studio is live (1..15, default 4.0).")] = 4.0,
    ) -> dict[str, Any]:
        """Compare your mix (live FL Studio capture, rendered WAV, or offline `.flp`) against a reference track across 7 frequency bands, per-band stereo width, dynamics, LUFS, and mono safety.

        Returns a calibrated `match_score` (0..100), exact 7-band spectral & stereo deltas,
        bounded Master EQ2 / 3-band Track EQ curves, platform delivery compliance, and
        prioritized ready-to-run `fl_mixer` action recommendations. Works 100% offline when
        `mix_path` or `flp_path` is supplied.
        """
        from ... import path_guard, reference_mix_match

        guarded_ref = path_guard.guard_path(
            reference_path, mode="read", purpose="reference audio", allow_missing=False
        )
        if not guarded_ref.is_file():
            raise ValueError(f"reference_path must be a regular file: {guarded_ref}")
        dur = _finite_float(listen_seconds)
        if dur is None or not (1.0 <= dur <= 15.0):
            raise ValueError(
                f"listen_seconds must be a finite number in [1.0, 15.0], got {listen_seconds!r}"
            )
        if flp_path is not None and mix_path is not None:
            raise ValueError("Pass either `mix_path` or `flp_path`, not both.")
        pkg = _pkg()
        if flp_path is not None:
            path_guard.guard_path(flp_path, mode="read", purpose="project FLP", allow_missing=False)
            res = reference_mix_match.match_flp_to_reference(
                flp_path,
                guarded_ref,
                platform=platform,
                max_seconds=max_seconds,
                max_eq_move_db=max_eq_move_db,
            )
            _safe_record_reference_match(pkg, res)
            return res
        if mix_path is not None:
            path_guard.guard_path(mix_path, mode="read", purpose="mix audio", allow_missing=False)
            res = reference_mix_match.compare_mix_to_reference(
                mix_path,
                guarded_ref,
                platform=platform,
                max_eq_move_db=max_eq_move_db,
            )
            _safe_record_reference_match(pkg, res)
            return res
        # Live FL capture path when neither mix_path nor flp_path is provided.
        import tempfile

        tmp_parent = reference_mix_match._select_temp_parent(guarded_ref.parent)
        with tempfile.TemporaryDirectory(
            prefix="flmcp-refmatch-live-",
            dir=str(tmp_parent) if tmp_parent is not None else None,
        ) as td:
            cap_wav = path_guard.guard_path(
                Path(td) / "live_mix.wav",
                mode="write",
                purpose="live mix capture",
                allow_missing=True,
            )
            try:
                cap = _get_live_audio().capture_live(dur, output_path=str(cap_wav))
            except Exception as exc:
                return {
                    "ok": False,
                    "error": f"{type(exc).__name__}: {exc}",
                    "hint": "Pass `mix_path` (rendered WAV) or `flp_path` (saved .flp) to run Reference Mix Match 100% offline.",
                }
            if not isinstance(cap, dict) or not cap.get("ok") or not cap_wav.is_file():
                return {
                    "ok": False,
                    "error": str((cap or {}).get("error") if isinstance(cap, dict) else "Live FL audio capture unavailable"),
                    "hint": "Pass `mix_path` (rendered WAV) or `flp_path` (saved .flp) to run Reference Mix Match 100% offline.",
                }
            res = reference_mix_match.compare_mix_to_reference(
                cap_wav,
                guarded_ref,
                platform=platform,
                max_eq_move_db=max_eq_move_db,
            )
            res["source_mode"] = "live_capture"
            if isinstance(res.get("master_eq_curve"), dict):
                res["master_eq_curve"]["fit_eq2_master_call"] = {
                    "ready": False,
                    "requires_rendered_wav": True,
                    "render_first": {
                        "tool": "fl_audio",
                        "action": "capture_live",
                        "args": {"seconds": dur, "output_path": "<rendered_wav_path>"},
                    },
                    "then_call": {
                        "tool": "fl_mixer",
                        "action": "fit_eq2_master",
                        "args": {
                            "audio_path": "<rendered_wav_path>",
                            "target": str(guarded_ref),
                            "master_track": 0,
                            "max_step_db": res.get("max_eq_move_db", max_eq_move_db),
                            "apply": False,
                        },
                    },
                }
            _safe_record_reference_match(pkg, res)
            return res
