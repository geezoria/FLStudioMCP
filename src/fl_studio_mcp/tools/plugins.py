"""Plugin introspection + parameter control for both channel generators and mixer FX slots."""

from __future__ import annotations

from contextlib import ExitStack
import logging
import math
import os
import re
import tempfile
import time
from pathlib import Path
from typing import Annotated, Any, Literal, Optional

from mcp.server.mcpserver import Context
from pydantic import Field

from .. import path_guard
from ..bridge_client import RPCError, get_client
from ._meta import ToolRegistrar

log = logging.getLogger(__name__)

_IndexDesc = (
    "0-based global Channel Rack index when `location='channel'`, or Mixer track index "
    "(0 = Master, 1..N = insert) when `location='mixer'`."
)
_SlotDesc = (
    "0-based Mixer FX slot index (within the track's current capacity; see `mixer_fx_slots`) "
    "when `location='mixer'`; keep -1 (default) when `location='channel'`."
)
_LocationDesc = (
    "Where the plugin lives: 'channel' (Channel Rack instrument/generator, default) or "
    "'mixer' (Mixer FX slot, requires a valid 0-based `slot`)."
)


def _guard_optional_path(
    raw: str | os.PathLike[str] | None,
    *,
    mode: Literal["read", "write"] = "read",
    purpose: str = "file",
) -> str | None:
    if raw is None or (isinstance(raw, str) and raw == ""):
        return None
    path_guard.guard_path(raw, mode=mode, purpose=purpose, allow_missing=True)
    return os.fspath(raw)


def _ensure_pcm_wav(path: Path) -> Path:
    """Convert an IEEE-float WAV to 16-bit PCM in-place so stdlib `wave`, `mcp_ux`, and Session Console can inline it."""
    import array
    import os
    import sys
    import wave

    try:
        with wave.open(str(path), "rb") as wf:
            if wf.getcomptype() == "NONE" and wf.getsampwidth() in (1, 2, 3, 4):
                return path
    except (wave.Error, EOFError, OSError):
        log.debug("WAV header check failed for %s; attempting PCM conversion", path, exc_info=True)
    try:
        from ..kit_builder import _read_wav_frames

        left, right, rate = _read_wav_frames(path, max_sec=60.0)
        if not left:
            return path
        if left is right:
            pcm = array.array("h", (int(max(-32767, min(32767, round(v * 32767.0)))) for v in left))
            channels = 1
        else:
            pcm = array.array("h", [0] * (2 * len(left)))
            for i, (lv, rv) in enumerate(zip(left, right)):
                pcm[2 * i] = int(max(-32767, min(32767, round(lv * 32767.0))))
                pcm[2 * i + 1] = int(max(-32767, min(32767, round(rv * 32767.0))))
            channels = 2
        if sys.byteorder != "little":
            pcm.byteswap()
        tmp = path.with_name(f".{path.name}.pcm.tmp")
        with wave.open(str(tmp), "wb") as wf:
            wf.setnchannels(channels)
            wf.setsampwidth(2)
            wf.setframerate(int(rate))
            wf.writeframes(pcm.tobytes())
        os.replace(tmp, path)
    except Exception:
        log.debug("Could not convert WAV %s to 16-bit PCM", path, exc_info=True)
    return path


def _extract_wav_path(audition_result: Any) -> Path | None:
    if not isinstance(audition_result, dict):
        return None
    requested = None
    for key in ("path", "audio_path", "wav_path"):
        val = audition_result.get(key)
        if isinstance(val, (str, Path)) and str(val).strip():
            p = Path(val).expanduser()
            if p.is_file():
                return p
            requested = p
    # Let the attachment builder report a missing file instead of treating
    # it as an audition that never requested a recording.
    return requested


def _pick_metric(source: Any, *keys: str) -> float | None:
    if not isinstance(source, dict):
        return None
    for key in keys:
        val = source.get(key)
        if isinstance(val, (int, float)) and not isinstance(val, bool) and math.isfinite(float(val)):
            return float(val)
    return None


def _remove_unused_recording(path: Path) -> None:
    try:
        path.unlink(missing_ok=True)
    except OSError:
        # A capture device may still hold the file. Preserve the actual error,
        # including the receipt and recovery snapshot after a partial edit.
        log.warning("Could not remove unused recording %s", path, exc_info=True)


def _audition_channel_with_wav(
    client: Any,
    *,
    channel: int,
    note: int,
    output_path: Path,
    velocity: int = 108,
    seconds: float = 1.2,
    strict_fl_only: bool = True,
) -> dict[str, Any]:
    """Trigger a test note on a channel synth, keep the captured WAV on disk, and compute tonal features.

    With `strict_fl_only` (default) the capture must be isolated to FL Studio's
    process: a system-wide loopback would mix in other apps' audio, so the
    audition is refused (`ok` False, `refused` True). The capture's
    `capture_provenance` is returned with the features.
    """
    from ..live_audio import capture_live
    from ..sample_library import _extract_features

    if isinstance(note, bool) or not 0 <= int(note) <= 127:
        raise ValueError("audition note must be a MIDI note between 0 and 127")

    output_path.parent.mkdir(parents=True, exist_ok=True)
    client.call("channels.triggerNote", index=channel, note=int(note), velocity=velocity)
    try:
        cap = capture_live(
            max(0.4, min(5.0, float(seconds))), output_path=output_path, strict_fl_only=strict_fl_only,
        )
    except RuntimeError as exc:
        if "strict_fl_only" not in str(exc):
            raise
        # The audition is optional: report the refusal instead of failing the tool.
        return {"ok": False, "refused": True, "silent": None, "path": None, "error": str(exc)}
    finally:
        try:
            client.call("channels.triggerNote", index=channel, note=int(note), velocity=0)
        except Exception:
            log.debug("Could not send audition note-off on channel %s", channel, exc_info=True)
    wav = Path(cap.get("path") or output_path)
    try:
        if cap.get("ok") is False:
            raise OSError(cap.get("error") or "Capture failed")
        if not wav.stat().st_size:
            raise OSError("Empty recording")
    except OSError as exc:
        return {"ok": False, "path": None, "silent": None, "error": f"Could not read recording {wav}. {exc}"}
    _ensure_pcm_wav(wav)
    out: dict[str, Any] = {
        "ok": True,
        "silent": bool(cap.get("silent_capture")),
        "path": str(wav),
    }
    if isinstance(cap.get("capture_provenance"), dict):
        out["capture_provenance"] = cap["capture_provenance"]
    try:
        feat = _extract_features(wav)
        out.update({
            "centroid_hz": feat["centroid_hz"],
            "sub_ratio": feat["sub_ratio"],
            "high_ratio": feat["high_ratio"],
            "crest_db": feat["crest_db"],
            "rms_dbfs": feat["rms_dbfs"],
            "attack_ms": feat["attack_ms"],
        })
    except Exception:
        log.debug("Could not extract tonal features from audition WAV %s", wav, exc_info=True)
    return out


def _verify_normalized_changes(client, loc, name, expected_count, applied, changes, errors, warnings, positions):
    """A setter echoes its input. Read the actual controls on a later FL callback."""
    from ..plugin_reads import checked_batch, matches_normalized, page_total, validate_param

    pending = [(row, change) for row, change in zip(applied, changes, strict=True)
               if row.get("acknowledged")]
    for start in range(0, len(pending), 31):
        group = pending[start:start + 31]
        actions = [("plugins.name", loc)]
        actions.extend(("plugins.params", dict(loc, offset=positions[row["index"]], limit=1)) for row, _ in group)
        try:
            # The mapping came from direct pages. Preserve that addressing
            # on sparse hosts, including those with no batch pagination.
            direct = any(i != pos for i, pos in positions.items())
            identity, *pages = checked_batch(client, actions, direct=direct)
            if not direct and expected_count and all(
                page.get("params") == [] and page_total(client, loc, page) == 0 for page in pages
            ):
                if identity.get("name", "").strip() != name:
                    raise ValueError("Plugin changed before readback")
                identity, *pages = checked_batch(client, actions, direct=True)
            if identity.get("name", "").strip() != name:
                raise ValueError("Plugin changed before readback")
        except Exception as exc:
            # A failed read does not undo an accepted write. Never resend it.
            pages = [{"error": str(exc) or type(exc).__name__}] * len(group)
        for (row, change), page in zip(group, pages, strict=True):
            try:
                if page.get("error"):
                    raise ValueError(page["error"])
                if expected_count is not None and page_total(client, loc, page) != expected_count:
                    raise ValueError("Plugin parameter count changed before readback")
                actual, = page["params"]
                validate_param(actual, row["index"])
                if actual["name"].strip() != row["name"].strip():
                    raise ValueError("Parameter label changed before readback")
                row["after"] = round(actual["value"], 6)
                row["after_display"] = str(actual.get("value_string") or actual.get("display") or "")
                if actual.get("warning"):
                    warnings.append(actual["warning"])
                # FL 26.2.3 EQ 2 rounds normalized frequency to the nearest
                # 1/65536 step. Keep the actual readback, not the setter echo.
                if not matches_normalized(actual["value"], row["target"]):
                    raise ValueError(f"Requested {row['target']}, read {row['after']}")
            except Exception as exc:  # A separate count RPC can also fail after the acknowledged edit.
                message = f"Write acknowledged but not verified. {exc}. Check the plugin before retrying."
                row.update(verified=False, ok=False, error=message)
                change.update(verified=False, ok=False, error=message)
                errors.append({k: row[k] for k in ("control", "index", "name", "error")})
            else:
                row["verified"] = change["verified"] = True


def _resolve_semantic_target(
    *,
    channel: int | None = None,
    track: int | None = None,
    slot: int | None = None,
    index: int | None = None,
    location: Literal["channel", "mixer"] = "channel",
) -> tuple[Literal["channel", "mixer"], int, int]:
    """Resolve `(location, index, slot)` from `channel` / `track`+`slot` or legacy `index`/`location`."""
    for arg_name, arg_val in (("channel", channel), ("track", track), ("slot", slot), ("index", index)):
        if isinstance(arg_val, bool):
            raise ValueError(f"`{arg_name}` must be an integer, not bool ({arg_val!r})")
    if channel is not None and track is not None:
        raise ValueError(
            "Specify either `channel` (0-based Channel Rack index) or `track` + `slot` "
            "(0-based Mixer track and FX slot), not both."
        )
    if index is not None and (channel is not None or track is not None):
        raise ValueError(
            "Specify either explicit `channel`/`track` or legacy `index`, not both."
        )
    if channel is not None:
        if int(channel) < 0:
            raise ValueError(f"`channel` must be a 0-based integer >= 0, got {channel!r}")
        return "channel", int(channel), -1
    if track is not None:
        if int(track) < 0:
            raise ValueError(f"`track` must be a 0-based Mixer track integer >= 0 (0 = Master), got {track!r}")
        if slot is None or int(slot) < 0:
            raise ValueError("Provide a 0-based Mixer FX `slot` (>= 0) when targeting a Mixer `track`.")
        return "mixer", int(track), int(slot)
    if index is not None:
        if int(index) < 0:
            raise ValueError(f"`index` must be a 0-based integer >= 0, got {index!r}")
        if location == "mixer":
            if slot is None or int(slot) < 0:
                raise ValueError("Provide a 0-based Mixer FX `slot` (>= 0) when `location='mixer'`.")
            return "mixer", int(index), int(slot)
        if location != "channel":
            raise ValueError(f"`location` must be 'channel' or 'mixer', got {location!r}")
        return "channel", int(index), -1
    raise ValueError(
        "Specify `channel` (0-based Channel Rack index) or `track` + `slot` "
        "(0-based Mixer track and FX slot)."
    )


def _fetch_live_plugin_params(
    client: Any,
    *,
    location: Literal["channel", "mixer"],
    index: int,
    slot: int,
    max_params: int = 2048,
    guard: dict[str, Any] | None = None,
) -> tuple[str, list[dict[str, Any]]]:
    """Fetch live parameters. Guarded callers require real values, including for previews."""
    from ..plugin_reads import page_total, parameter_id, require_normalized

    loc = dict(index=index, slot=slot, location=location)
    name_resp = client.call("plugins.name", **loc)
    live_name = str(name_resp.get("name") or "").strip() if isinstance(name_resp, dict) else ""
    if (isinstance(name_resp, dict) and name_resp.get("ok") is False) or not live_name:
        err = name_resp.get("error") if isinstance(name_resp, dict) else None
        raise ValueError(err or f"No plugin loaded at {location} index={index}, slot={slot}")

    all_params: list[dict[str, Any]] = []
    page = 128
    offset = 0
    total_cap = max_params

    while offset < total_cap:
        resp = client.call(
            "plugins.params",
            index=index,
            slot=slot,
            location=location,
            limit=min(page, total_cap - offset),
            offset=offset,
        )
        if not isinstance(resp, dict) or resp.get("ok") is False:
            err = resp.get("error") if isinstance(resp, dict) else None
            raise ValueError(err or f"Failed to read parameters for {live_name!r}")
        if guard is not None:
            # The inventory can be capped or sparse. Use FL's actual count.
            count = page_total(client, loc, resp)
            if guard.setdefault("expected_count", count) != count:
                raise ValueError("Plugin parameter count changed during mapping. Preview again.")
            total_cap = min(max_params, count)
            if not isinstance(resp.get("params"), list) or len(resp["params"]) != min(page, total_cap-offset):
                raise ValueError("Incomplete plugin parameter page. Preview again.")
        elif resp.get("total") is not None:
            try:
                total_cap = min(max_params, max(0, int(resp["total"])))
            except (TypeError, ValueError):
                log.debug("Ignoring non-integer parameter total %r for %r", resp.get("total"), live_name, exc_info=True)
        items = resp.get("params") or []
        if not items:
            break
        for it in items:
            if guard is not None:
                param_idx = parameter_id(it)
                raw_val = it.get("value")
                if it.get("error"):
                    raise ValueError(f"Could not read parameter {param_idx}: {it['error']}")
                require_normalized(raw_val, param_idx)
                param_val = float(raw_val)
            else:
                # Legacy inspection callers tolerate missing values. Never
                # use this fallback to build a live plan or learned profile.
                if not isinstance(it, dict):
                    continue
                raw_idx = it.get("idx", it.get("index"))
                if raw_idx is None or isinstance(raw_idx, bool):
                    continue
                try:
                    param_idx = int(raw_idx)
                except (TypeError, ValueError):
                    continue
                raw_val = it.get("value")
                try:
                    param_val = 0.0 if isinstance(raw_val, bool) else float(raw_val)
                    if not math.isfinite(param_val):
                        param_val = 0.0
                except (TypeError, ValueError, OverflowError):
                    param_val = 0.0
            all_params.append({
                "index": param_idx,
                "name": str(it.get("name") or ""),
                "value": param_val,
                "display": str(it.get("display", it.get("value_string", "")) or ""),
            })
        offset += len(items)
        if len(items) < page:
            break

    return live_name, all_params


_SEMANTIC_GROUP_CANONICAL: dict[str, str] = {
    "filter": "filter",
    "amp_env": "amp_env",
    "osc": "osc",
    "pitch": "pitch",
    "mod": "mod",
    "fx": "fx",
    "level": "level",
    "drive": "fx",
    "mix": "fx",
    "time_fx": "fx",
    "spatial": "fx",
    "output": "level",
    "dynamics": "dynamics",
    "eq": "filter",
}


def _resolve_control_group(
    key: str,
    explicit_group: Any,
    sem_controls: dict[str, Any],
    sd_groups: dict[str, str],
) -> str | None:
    """Resolve canonical control group from explicit metadata or ontologies; never stamp `'other'`."""
    if isinstance(explicit_group, str):
        g = explicit_group.strip().lower()
        if g and g != "other":
            return _SEMANTIC_GROUP_CANONICAL.get(g, g)
    sem_meta = sem_controls.get(key)
    if isinstance(sem_meta, dict):
        g = str(sem_meta.get("group") or "").strip().lower()
        if g and g != "other":
            return _SEMANTIC_GROUP_CANONICAL.get(g, g)
    sd_g = sd_groups.get(key)
    if isinstance(sd_g, str):
        g = sd_g.strip().lower()
        if g and g != "other":
            return _SEMANTIC_GROUP_CANONICAL.get(g, g)
    return None


def _build_closed_loop_controls(
    client: Any,
    *,
    location: Literal["channel", "mixer"],
    index: int,
    slot: int,
    layout: dict[str, Any] | None = None,
) -> tuple[str, dict[str, dict[str, Any]]]:
    """Merge `sound_design.map_plugin_controls` with `plugin_semantics.map_plugin_parameters`."""
    from .. import plugin_semantics, sound_design

    sem_controls = getattr(plugin_semantics, "SEMANTIC_CONTROLS", {})
    sd_groups = getattr(sound_design, "CONTROL_GROUPS", {})

    for_edit = layout is not None
    design_rows = []
    mapped_sd: dict[str, Any] = {}
    try:
        mapped_sd = sound_design.map_plugin_controls(
            client, index=index, slot=slot, location=location, for_edit=for_edit,
            design_rows=design_rows,
        )
    except Exception as exc:
        log.debug("sound_design.map_plugin_controls failed; trying plugin_semantics: %s", exc)

    plugin_name = str(mapped_sd.get("plugin") or "").strip()
    # Public maps round at different precisions. During the initial audition
    # keep the live value from each source until the backup check completes.
    original_values = mapped_sd.get("_values", {})
    controls: dict[str, dict[str, Any]] = {}
    used_indices: dict[int, str] = {}
    for key, info in (mapped_sd.get("controls") or {}).items():
        if not isinstance(info, dict):
            continue
        raw_idx = info.get("idx", info.get("index"))
        if raw_idx is None or isinstance(raw_idx, bool):
            continue
        idx = int(raw_idx)
        entry: dict[str, Any] = {
            "idx": idx,
            "index": idx,
            "name": str(info.get("name") or key),
            "value": float(original_values.get(idx, info.get("value", 0.5))),
            "polarity": int(info.get("polarity", 1)),
        }
        resolved_grp = _resolve_control_group(key, info.get("group"), sem_controls, sd_groups)
        if resolved_grp is not None:
            entry["group"] = resolved_grp
        if "safe_range" in info:
            entry["safe_range"] = info["safe_range"]
        controls[key] = entry
        used_indices[idx] = key

    if design_rows and plugin_name:
        # Reuse the complete, validated page set. Keep the semantic mapper's
        # existing 2,048-control limit, but guard even the labels beyond it.
        live_name = plugin_name
        raw_params = design_rows
    else:
        # A semantic-only adapter may expose sparse IDs in direct reads.
        guard = {}
        live_name, raw_params = _fetch_live_plugin_params(
            client, location=location, index=index, slot=slot, guard=guard,
            max_params=16384 if for_edit else 2048,
        )
        if for_edit and (guard.get("expected_count", len(raw_params)) != len(raw_params)
                         or (plugin_name and live_name != plugin_name)):
            raise ValueError("Incomplete or changed plugin layout. Preview again.")
    if layout is not None:
        layout["batch_count"] = mapped_sd.get("param_count")
        layout["parameters"] = sound_design.design_layout(raw_params)
    try:
        if live_name:
            plugin_name = plugin_name or live_name
        sem = plugin_semantics.map_plugin_parameters(live_name or plugin_name, raw_params[:2048])
        semantic_values = {p.get("idx", p.get("index")): p["value"] for p in raw_params[:2048]} if for_edit else {}
        for sem_key, s_info in (sem.get("controls") or {}).items():
            if not isinstance(s_info, dict) or s_info.get("index") is None:
                continue
            s_idx = int(s_info["index"])
            sem_meta = sem_controls.get(sem_key) if isinstance(sem_controls, dict) else None
            resolved_grp = _resolve_control_group(sem_key, s_info.get("group"), sem_controls, sd_groups)
            if s_idx in used_indices:
                existing = controls[used_indices[s_idx]]
                if "polarity" in s_info:
                    existing["polarity"] = int(s_info["polarity"])
                if "safe_range" in s_info:
                    existing["safe_range"] = s_info["safe_range"]
                elif isinstance(sem_meta, dict) and "safe_range" in sem_meta and "safe_range" not in existing:
                    existing["safe_range"] = sem_meta["safe_range"]
                if "group" not in existing and resolved_grp is not None:
                    existing["group"] = resolved_grp
            elif sem_key not in controls:
                entry = {
                    "idx": s_idx,
                    "index": s_idx,
                    "name": str(s_info.get("name") or sem_key),
                    "value": float(semantic_values.get(s_idx, s_info.get("value", 0.5))),
                    "polarity": int(s_info.get("polarity", 1)),
                }
                if resolved_grp is not None:
                    entry["group"] = resolved_grp
                if "safe_range" in s_info:
                    entry["safe_range"] = s_info["safe_range"]
                elif isinstance(sem_meta, dict) and "safe_range" in sem_meta:
                    entry["safe_range"] = sem_meta["safe_range"]
                controls[sem_key] = entry
                used_indices[s_idx] = sem_key
    except Exception as exc:
        log.debug("plugin_semantics enrichment skipped: %s", exc)
        if not plugin_name:
            raise

    if not plugin_name:
        raise ValueError(f"No plugin loaded at {location} index={index}, slot={slot}")
    return plugin_name, controls


def _read_playhead_state(client: Any) -> dict[str, Any]:
    """Best-effort read of FL transport playback state and current playhead ticks/bars."""
    state: dict[str, Any] = {
        "was_playing": False,
        "position_ticks": None,
        "position_bars": None,
    }
    try:
        st = client.call("transport.status")
        if isinstance(st, dict) and st.get("ok") is not False:
            state["was_playing"] = bool(st.get("is_playing"))
            raw_ticks = st.get("position_ticks")
            if isinstance(raw_ticks, (int, float)) and not isinstance(raw_ticks, bool) and math.isfinite(float(raw_ticks)):
                state["position_ticks"] = int(round(float(raw_ticks)))
            raw_bars = st.get("position_bars")
            if isinstance(raw_bars, (int, float)) and not isinstance(raw_bars, bool) and math.isfinite(float(raw_bars)):
                state["position_bars"] = float(raw_bars)
    except Exception:
        log.debug("Could not read transport status before FX audition", exc_info=True)
    if state["position_ticks"] is None and state["position_bars"] is None:
        try:
            pos_resp = client.call("arrangement.playTime")
            if isinstance(pos_resp, (int, float)) and not isinstance(pos_resp, bool) and math.isfinite(float(pos_resp)):
                state["position_ticks"] = int(round(float(pos_resp)))
            elif isinstance(pos_resp, dict) and pos_resp.get("ok") is not False:
                raw_t = pos_resp.get("position_ticks", pos_resp.get("ticks", pos_resp.get("position")))
                if isinstance(raw_t, (int, float)) and not isinstance(raw_t, bool) and math.isfinite(float(raw_t)):
                    state["position_ticks"] = int(round(float(raw_t)))
                raw_b = pos_resp.get("position_bars", pos_resp.get("bars"))
                if isinstance(raw_b, (int, float)) and not isinstance(raw_b, bool) and math.isfinite(float(raw_b)):
                    state["position_bars"] = float(raw_b)
        except Exception:
            log.debug("Optional arrangement.playTime fallback unavailable", exc_info=True)
    return state


def _is_bridge_offline_error(exc: BaseException) -> bool:
    """True when an exception indicates FL Studio's live bridge is offline or unreachable."""
    if isinstance(exc, (ConnectionError, TimeoutError, OSError)):
        return True
    if type(exc).__name__ == "BridgeUnavailableError":
        return True
    msg = str(exc).lower()
    if isinstance(exc, RPCError):
        return any(
            tok in msg
            for tok in (
                "bridge unavailable",
                "offline",
                "not running",
                "not connected",
                "no response within",
                "timed out",
            )
        )
    return any(tok in msg for tok in ("bridge unavailable", "offline", "not running", "not connected"))


def _build_offline_design_plan(
    resolved_target: dict[str, Any],
    *,
    intent: str,
    channel: int | None,
    track: int | None,
    slot: int | None,
    lock_groups: list[str] | None,
    offline_reason: str,
) -> dict[str, Any]:
    """Build a rich offline 7-D acoustic target & sound-design plan without requiring FL Studio."""
    from .. import closed_loop_sound, plugin_semantics

    canon_intent = str(resolved_target.get("intent") or intent)
    prof = closed_loop_sound.SOUND_TARGET_PROFILES.get(canon_intent, {})
    features = {
        k: resolved_target["features"][k]
        for k in closed_loop_sound.TIMBRAL_METRICS
        if k in resolved_target.get("features", {})
    }
    target_profile: dict[str, Any] = {
        "intent": canon_intent,
        "mode": resolved_target["mode"],
        "description": str(prof.get("description") or ""),
        **features,
    }
    if resolved_target.get("recommended_layers"):
        target_profile["recommended_layers"] = list(resolved_target["recommended_layers"])
    if resolved_target.get("safety_hints"):
        target_profile["safety_hints"] = list(resolved_target["safety_hints"])

    norm_raw = re.sub(r"[\s\-]+", "_", intent.strip().lower()).strip("_")
    macro_aliases = getattr(plugin_semantics, "MACRO_ALIASES", {})
    sound_macros = getattr(plugin_semantics, "SOUND_MACROS", {})
    sem_controls = getattr(plugin_semantics, "SEMANTIC_CONTROLS", {})
    macro_key = (
        macro_aliases.get(canon_intent)
        or macro_aliases.get(norm_raw)
        or (canon_intent if canon_intent in sound_macros else None)
        or (norm_raw if norm_raw in sound_macros else None)
    )

    norm_locks: set[str] = set()
    if lock_groups:
        for g in lock_groups:
            ng = re.sub(r"[\s\-]+", "_", str(g).strip().lower()).strip("_")
            if ng:
                norm_locks.add(ng)

    planned_controls: list[dict[str, Any]] = []
    if macro_key and macro_key in sound_macros:
        macro_spec = sound_macros[macro_key]
        macro_mode = str(macro_spec.get("mode") or "toward")
        raw_vals = macro_spec.get("targets") if macro_mode == "toward" else macro_spec.get("deltas")
        for ctrl_name, val in (raw_vals or {}).items():
            meta = sem_controls.get(ctrl_name) if isinstance(sem_controls, dict) else None
            raw_grp = str(meta.get("group") or "").strip().lower() if isinstance(meta, dict) else ""
            canon_grp = _SEMANTIC_GROUP_CANONICAL.get(raw_grp, raw_grp)
            if (
                ctrl_name.lower() in norm_locks
                or (raw_grp and raw_grp in norm_locks)
                or (canon_grp and canon_grp in norm_locks)
            ):
                continue
            item: dict[str, Any] = {
                "control": ctrl_name,
                "mode": "target" if macro_mode == "toward" else "delta",
                "value": float(val),
            }
            if raw_grp:
                item["group"] = raw_grp
            if isinstance(meta, dict) and isinstance(meta.get("description"), str):
                item["description"] = meta["description"]
            planned_controls.append(item)

    return {
        "ok": True,
        "dry_run": True,
        "mode": "offline_plan",
        "offline_reason": offline_reason,
        "intent": canon_intent,
        "macro": macro_key,
        "target_profile": target_profile,
        "target": {
            "source": resolved_target["source"],
            "mode": resolved_target["mode"],
            "intent": canon_intent,
            "reference_path": resolved_target.get("reference_path"),
            "features": dict(resolved_target["features"]),
        },
        "planned_controls": planned_controls,
        "channel": channel,
        "track": track,
        "slot": slot if track is not None else None,
        "live_required_for_execution": True,
        "hint": (
            "Connect FL Studio (with loopback audio) and pass channel=... or track=... + slot=... "
            "to run live closed-loop convergence."
        ),
    }


def _compact_patch_mine_row(row: dict[str, Any]) -> dict[str, Any]:
    """Return a compact Patch Mine row with slot plugin-name summary + `slot_count`."""
    raw_slots = row.get("slots") or []
    slot_names = [
        str(s.get("plugin") or s.get("display_name") or "")
        if isinstance(s, dict)
        else str(s)
        for s in raw_slots
    ]
    out: dict[str, Any] = {
        "id": row.get("id"),
        "kind": row.get("kind"),
        "name": row.get("name"),
        "source_path": row.get("source_path"),
    }
    if row.get("source_version") is not None:
        out["source_version"] = row["source_version"]
    if row.get("role_tags"):
        out["role_tags"] = row["role_tags"]
    if row.get("kind") == "mixer" or row.get("slot_count") or slot_names:
        if row.get("mixer_track") is not None:
            out["mixer_track"] = row["mixer_track"]
        out["slot_count"] = int(row.get("slot_count") or len(slot_names))
        out["slots"] = slot_names
    else:
        if row.get("plugin") is not None:
            out["plugin"] = row["plugin"]
        if row.get("channel_index") is not None:
            out["channel_index"] = row["channel_index"]
        if row.get("mixer_track") is not None:
            out["mixer_track"] = row["mixer_track"]
        if row.get("sample_path"):
            out["sample_path"] = row["sample_path"]
    if row.get("warnings"):
        out["warnings"] = row["warnings"]
    return out


def _audition_mixer_fx_sound(
    client: Any,
    *,
    seconds: float,
    backend: str,
    device: str | None,
    track: int = 0,
    anchor_ticks: int | None = None,
    anchor_bars: float | None = None,
) -> dict[str, Any]:
    """Capture live audio through a mixer FX slot (soloing insert `track >= 1` and rewinding playhead) and extract 7-D timbre features."""
    from .. import closed_loop_sound, mix_balance
    from ..live_audio import capture_live
    from ..sample_library import _extract_features

    playhead = _read_playhead_state(client)
    was_playing = bool(playhead["was_playing"])
    saved_ticks = playhead["position_ticks"]
    saved_bars = playhead["position_bars"]
    rewind_ticks = anchor_ticks if anchor_ticks is not None else saved_ticks
    rewind_bars = anchor_bars if anchor_bars is not None else saved_bars

    orig_states: dict[int, tuple[bool, bool]] = {}
    solo_ctx: dict[str, Any] = {"soloed_tracks": set(), "last_soloed": None, "cleared_orig_solos": set()}
    mixer_dirty = False
    stopped_for_seek = False
    started = False
    repositioned = False
    cap: dict[str, Any] | None = None

    try:
        # Isolate insert tracks (`track >= 1`) so the optimizer measures this track, not the full Master mix.
        if isinstance(track, int) and not isinstance(track, bool) and track >= 1:
            all_tracks: list[dict[str, Any]] = []
            try:
                resp = client.call("mixer.allTracks", include_empty=True, layout=True)
                if isinstance(resp, dict) and isinstance(resp.get("tracks"), list):
                    all_tracks = [t for t in resp["tracks"] if isinstance(t, dict) and isinstance(t.get("index"), int)]
            except Exception:
                log.debug("Could not fetch mixer layout for topology-aware FX solo", exc_info=True)

            if all_tracks:
                by_idx = {int(t["index"]): t for t in all_tracks}
                orig_states = {
                    idx: (bool(t.get("is_muted")), bool(t.get("is_solo")))
                    for idx, t in by_idx.items()
                }
            if orig_states and track in orig_states:
                mixer_dirty = True
                eff_tracks, _eff_by_idx, effective_states, _cleared = mix_balance._clear_preexisting_solos(
                    client, all_tracks, by_idx, orig_states, solo_ctx,
                )
                topo = mix_balance.analyze_solo_topology(eff_tracks, track)
                mix_balance._isolate_track_for_capture(
                    client, track, effective_states, topo, preserve_routing=True, solo_ctx=solo_ctx,
                )
            else:
                # Minimal stub / layout unavailable: use direct bridge solo and guarantee un-solo in finally.
                solo_ctx["soloed_tracks"].add(track)
                mixer_dirty = True
                client.call("mixer.solo", track=track, solo=True)

        # Rewind playhead before every capture so finite-difference iterations audition the exact same bar.
        if rewind_ticks is not None or rewind_bars is not None:
            if was_playing:
                try:
                    client.call("transport.stop")
                    stopped_for_seek = True
                except Exception:
                    log.debug("Could not pause transport before playhead rewind", exc_info=True)
            try:
                if rewind_ticks is not None:
                    client.call("transport.setPosition", unit="ticks", position=rewind_ticks)
                else:
                    client.call("transport.setPosition", unit="bars", position=rewind_bars)
                repositioned = True
            except Exception:
                log.debug("Could not rewind playhead before FX audition", exc_info=True)

        if not was_playing or stopped_for_seek:
            client.call("transport.start")
            started = True
            time.sleep(0.08)

        cap = capture_live(max(0.4, min(5.0, float(seconds))), backend=backend, device=device)
    finally:
        if started and not was_playing:
            try:
                client.call("transport.stop")
            except Exception:
                log.debug("Could not stop transport after FX audition", exc_info=True)
        if repositioned or saved_ticks is not None or saved_bars is not None:
            restore_ticks = saved_ticks if saved_ticks is not None else rewind_ticks
            restore_bars = saved_bars if saved_bars is not None else rewind_bars
            try:
                if restore_ticks is not None:
                    client.call("transport.setPosition", unit="ticks", position=restore_ticks)
                elif restore_bars is not None:
                    client.call("transport.setPosition", unit="bars", position=restore_bars)
            except Exception:
                log.debug("Could not restore playhead after FX audition", exc_info=True)
        if was_playing and stopped_for_seek and not started:
            try:
                client.call("transport.start")
            except Exception:
                log.debug("Could not resume transport after FX audition", exc_info=True)
        if mixer_dirty:
            if orig_states:
                try:
                    mix_balance._restore_mixer_solo_mute(client, orig_states, solo_ctx["soloed_tracks"])
                except Exception:
                    log.debug("Topology solo/mute restore failed after FX audition", exc_info=True)
            else:
                for s_idx in sorted(solo_ctx["soloed_tracks"]):
                    try:
                        client.call("mixer.solo", track=s_idx, solo=False)
                    except Exception:
                        log.debug("Could not unsolo track %s after FX audition", s_idx, exc_info=True)

    wav = Path(str(cap["path"]))
    try:
        feat = _extract_features(wav)
        try:
            stereo_w = closed_loop_sound._measure_wav_stereo_width(wav)
        except Exception:
            stereo_w = 0.0
        try:
            peakiness = closed_loop_sound._measure_wav_spectral_peakiness(wav)
        except Exception:
            peakiness = 0.25
        return {
            "ok": True,
            "silent": bool(cap.get("silent_capture")),
            "centroid_hz": feat["centroid_hz"],
            "sub_ratio": feat["sub_ratio"],
            "high_ratio": feat["high_ratio"],
            "crest_db": feat["crest_db"],
            "rms_dbfs": feat["rms_dbfs"],
            "attack_ms": feat["attack_ms"],
            "stereo_width": stereo_w,
            "spectral_peakiness": peakiness,
        }
    finally:
        if cap and cap.get("temporary"):
            _remove_unused_recording(wav)


def register(tools: ToolRegistrar) -> None:
    @tools.read("Search Installed Plugins")
    def plugin_search(
        query: Annotated[
            str,
            Field(description="Case-insensitive substring or category keywords to match against FL's Plugin database (e.g. 'reverb', 'limiter', 'eq', 'fabfilter'; empty lists all)."),
        ] = "",
        kind: Annotated[
            Literal["effect", "generator", "any"],
            Field(description="Filter plugin type: 'effect' (default, loadable via `mixer_load_effect`), 'generator' (instruments, loadable via `channel_load_instrument`), or 'any'."),
        ] = "effect",
        limit: Annotated[
            int,
            Field(description="Maximum number of matching plugins to return (clamped to >= 1; default 50)."),
        ] = 50,
    ) -> dict[str, Any]:
        """Search FL Studio's local Plugin database (stock plugins plus scanned VST/AU plugins) by name or category.

        Use to discover exact names before calling `mixer_load_effect` (effects) or
        `channel_load_instrument` (`kind='generator'`); use `plugin_list_mixer_track` or `mixer_fx_slots` to inspect plugins already loaded in
        the live project. Reads local `.fst` database files directly so FL Studio does not
        need to be running.
        """
        from ..plugin_database import search

        found = search(query, None if kind == "any" else kind)
        return {"count": len(found), "plugins": [e.as_dict() for e in found[:max(1, limit)]]}

    @tools.read("Search Plugin and Mixer Presets")
    def plugin_search_presets(
        query: Annotated[
            str,
            Field(description="Case-insensitive substring or keywords matching preset name, plugin folder, or category (e.g. 'cathedral', 'drum room', 'momentary', 'mastering'; empty lists all)."),
        ] = "",
        plugin: Annotated[
            str | None,
            Field(description="Optional plugin name substring to narrow results (e.g. 'Fruity Reeverb 2', 'Gross Beat'). Ignored when `kind='mixer'`."),
        ] = None,
        kind: Annotated[
            Literal["effect", "generator", "mixer", "any"],
            Field(description="Preset tree to search: 'effect' (default, loadable via `mixer_load_effect(plugin=..., preset=...)`), 'generator' (instruments, loadable via `channel_load_instrument(plugin=..., preset=...)`), 'mixer' (mixer track presets), or 'any'."),
        ] = "effect",
        limit: Annotated[
            int,
            Field(description="Maximum number of matching presets to return (clamped to >= 1; default 50)."),
        ] = 50,
    ) -> dict[str, Any]:
        """Search FL Studio's user and factory `.fst` plugin and mixer presets by name, plugin, or category.

        Scans both `<user data>/FL Studio/Presets/Plugin presets` (user presets take priority)
        and `<FL install>/Data/Patches/Plugin presets` (factory presets), plus `Mixer presets`.
        Pass a returned preset name or `.fst` path to `mixer_load_effect` (effects) or
        `channel_load_instrument` (`kind='generator'`) to load it directly instead of stepping
        with `plugin_next_preset`. Runs offline without FL Studio.
        """
        from ..plugin_database import search_presets

        found = search_presets(query=query, plugin=plugin, kind=None if kind == "any" else kind)
        return {"count": len(found), "presets": [e.as_dict() for e in found[:max(1, limit)]]}

    @tools.read("Check Plugin Slot")
    def plugin_is_valid(
        index: Annotated[int, Field(description=_IndexDesc)],
        slot: Annotated[int, Field(description=_SlotDesc)] = -1,
        location: Annotated[Literal["channel", "mixer"], Field(description=_LocationDesc)] = "channel",
    ) -> dict[str, Any]:
        """Verify whether a valid plugin is loaded at a specific Channel Rack channel or Mixer FX slot.

        Use before reading or modifying parameters when unsure if a slot is occupied; prefer
        `mixer_fx_slots` or `plugin_list_mixer_track` to inspect all FX slots of a Mixer
        track at once, or `plugin_name` to read the loaded plugin's display name. Returns
        `valid=False` for empty slots without raising; raises if `index` is out of range.
        """
        return get_client().call("plugins.isValid", index=index, slot=slot, location=location)

    @tools.read("Get Plugin Name")
    def plugin_name(
        index: Annotated[int, Field(description=_IndexDesc)],
        slot: Annotated[int, Field(description=_SlotDesc)] = -1,
        location: Annotated[Literal["channel", "mixer"], Field(description=_LocationDesc)] = "channel",
    ) -> dict[str, Any]:
        """Retrieve the display name of the plugin loaded at a Channel Rack index or Mixer FX slot.

        Pass `location='channel'` with a 0-based channel `index` (and `slot=-1`) for an
        instrument, or `location='mixer'` with a Mixer track `index` (0 = Master) and
        0-based `slot` for an effect. Use `plugin_list_mixer_track` to inspect every FX slot
        on a Mixer track in one call, or `plugin_search` to browse installed plugins not
        yet loaded. Returns an empty/null name or error if the slot is empty or `index` is invalid.
        """
        return get_client().call("plugins.name", index=index, slot=slot, location=location)

    @tools.read("Count Plugin Parameters")
    def plugin_param_count(
        index: Annotated[int, Field(description=_IndexDesc)],
        slot: Annotated[int, Field(description=_SlotDesc)] = -1,
        location: Annotated[Literal["channel", "mixer"], Field(description=_LocationDesc)] = "channel",
    ) -> dict[str, Any]:
        """Return the total count of automatable parameters exposed by a loaded channel or mixer plugin.

        Use to gauge parameter count before paginating with `plugin_params`; prefer
        `plugin_find_param` directly when you already know a keyword like 'wet', 'cutoff',
        or 'threshold'. Raises a tool error if the target slot is empty or out of range.
        """
        return get_client().call("plugins.paramCount", index=index, slot=slot, location=location)

    @tools.read("List Plugin Parameters")
    def plugin_params(
        index: Annotated[int, Field(description=_IndexDesc)],
        slot: Annotated[int, Field(description=_SlotDesc)] = -1,
        location: Annotated[Literal["channel", "mixer"], Field(description=_LocationDesc)] = "channel",
        limit: Annotated[
            int,
            Field(description="Page size — maximum number of parameters to return starting from `offset` (default 128)."),
        ] = 128,
        offset: Annotated[
            int,
            Field(description="0-based starting parameter index for pagination (default 0)."),
        ] = 0,
    ) -> dict[str, Any]:
        """List a plugin's automatable parameters with 0-based indices, names, normalized values, and display strings.

        Use to browse a plugin's full control surface (paginate with `offset`/`limit` on
        large synths); prefer `plugin_find_param` when searching for a specific control by
        name, or `plugin_get_param` to read back one known index. Raises if the slot is empty.
        """
        return get_client().call("plugins.params",
                                 index=index, slot=slot, location=location,
                                 limit=limit, offset=offset)

    @tools.read("Read Plugin Parameter")
    def plugin_get_param(
        index: Annotated[int, Field(description=_IndexDesc)],
        param: Annotated[
            int,
            Field(description="0-based automatable parameter index (discover indices with `plugin_find_param` or `plugin_params`)."),
        ],
        slot: Annotated[int, Field(description=_SlotDesc)] = -1,
        location: Annotated[Literal["channel", "mixer"], Field(description=_LocationDesc)] = "channel",
    ) -> dict[str, Any]:
        """Read one plugin parameter's current normalized value (0.0..1.0) and FL display string (e.g. '-6.0 dB').

        Use to inspect or verify a single parameter after calling `plugin_set_param` or
        `plugin_set_param_value`; use `plugin_params` to read many parameters at once.
        Raises a tool error if the plugin slot is empty or `param` is out of range.
        """
        return get_client().call("plugins.getParam",
                                 index=index, param=param, slot=slot, location=location)

    @tools.write("Set Plugin Parameter", idempotent=True)
    def plugin_set_param(
        index: Annotated[int, Field(description=_IndexDesc)],
        param: Annotated[
            int,
            Field(description="0-based automatable parameter index (discover via `plugin_find_param` or `plugin_params`)."),
        ],
        value: Annotated[
            float,
            Field(description="Normalized parameter value between 0.0 and 1.0 (clamped to 0.0..1.0)."),
        ],
        slot: Annotated[int, Field(description=_SlotDesc)] = -1,
        location: Annotated[Literal["channel", "mixer"], Field(description=_LocationDesc)] = "channel",
    ) -> dict[str, Any]:
        """Set a plugin parameter using a raw normalized float between 0.0 and 1.0.

        Prefer `plugin_set_param_value` whenever you want real-world units like '-3 dB',
        '120 Hz', or '35%'; use this tool for stepped switches, non-numeric modes, or exact
        normalized positions, and use `automation_record_plugin_param` to record time-varying
        ramps. Raises a tool error if the slot is empty or `param` is out of range.
        """
        return get_client().call("plugins.setParam",
                                 index=index, param=param, value=value,
                                 slot=slot, location=location)

    @tools.write("Set Plugin Parameter in Real Units", idempotent=True)
    def plugin_set_param_value(
        index: Annotated[int, Field(description=_IndexDesc)],
        param: Annotated[
            int,
            Field(description="0-based automatable parameter index (discover via `plugin_find_param` or `plugin_params`)."),
        ],
        target: Annotated[
            str,
            Field(description="Desired parameter value in FL Studio's displayed units (e.g. '-6 dB', '2.5 kHz', '120 ms', '35%', or a bare number)."),
        ],
        slot: Annotated[int, Field(description=_SlotDesc)] = -1,
        location: Annotated[Literal["channel", "mixer"], Field(description=_LocationDesc)] = "channel",
    ) -> dict[str, Any]:
        """Set a plugin parameter directly in its displayed real-world units (dB, Hz, ms, %) via binary search.

        Preferred over `plugin_set_param` for continuous musical parameters: the bridge
        bisects the normalized value against FL's live display string and returns
        `value_string`, `verified` (within 1%), and `clamped` (if outside `range`).
        Stepped or non-numeric parameters return `verified=False`—use `plugin_set_param` for those.
        """
        return get_client().call("plugins.setParamValue",
                                 index=index, param=param, target=target,
                                 slot=slot, location=location)

    @tools.read("Find Plugin Parameters by Name")
    def plugin_find_param(
        index: Annotated[int, Field(description=_IndexDesc)],
        name_contains: Annotated[
            str,
            Field(description="Case-insensitive substring to match against parameter names (e.g. 'wet', 'decay', 'cutoff', 'ceil', 'gain')."),
        ],
        slot: Annotated[int, Field(description=_SlotDesc)] = -1,
        location: Annotated[Literal["channel", "mixer"], Field(description=_LocationDesc)] = "channel",
    ) -> dict[str, Any]:
        """Search a loaded plugin's automatable parameters by case-insensitive name substring.

        Fastest way to find the 0-based `param` index needed for `plugin_set_param_value` or
        `plugin_set_param` without dumping hundreds of synth parameters via `plugin_params`.
        Returns an empty list if no parameter name matches; raises if the slot is empty.
        """
        return get_client().call("plugins.findParam",
                                 index=index, name_contains=name_contains,
                                 slot=slot, location=location)

    @tools.read("Count Plugin Presets")
    def plugin_preset_count(
        index: Annotated[int, Field(description=_IndexDesc)],
        slot: Annotated[int, Field(description=_SlotDesc)] = -1,
        location: Annotated[Literal["channel", "mixer"], Field(description=_LocationDesc)] = "channel",
    ) -> dict[str, Any]:
        """Return the number of built-in presets exposed by a loaded channel or mixer plugin.

        Use before cycling presets with `plugin_next_preset` or `plugin_prev_preset` (some
        third-party VSTs report 0 presets to FL's scripting API). Read-only; raises if the
        target slot is empty or out of range.
        """
        return get_client().call("plugins.presetCount", index=index, slot=slot, location=location)

    @tools.write("Load Next Plugin Preset", destructive=True)
    def plugin_next_preset(
        index: Annotated[int, Field(description=_IndexDesc)],
        slot: Annotated[int, Field(description=_SlotDesc)] = -1,
        location: Annotated[Literal["channel", "mixer"], Field(description=_LocationDesc)] = "channel",
    ) -> dict[str, Any]:
        """Advance a loaded channel or mixer plugin to its next built-in preset, overwriting current parameter tweaks.

        FL's public scripting API exposes only relative preset stepping (`plugin_next_preset`
        / `plugin_prev_preset`), not jumping to a named preset. Save a `mix_checkpoint_save`
        first for mixer FX so you can roll back if the preset sounds worse. Raises if empty.
        """
        return get_client().call("plugins.nextPreset", index=index, slot=slot, location=location)

    @tools.write("Load Previous Plugin Preset", destructive=True)
    def plugin_prev_preset(
        index: Annotated[int, Field(description=_IndexDesc)],
        slot: Annotated[int, Field(description=_SlotDesc)] = -1,
        location: Annotated[Literal["channel", "mixer"], Field(description=_LocationDesc)] = "channel",
    ) -> dict[str, Any]:
        """Step a loaded channel or mixer plugin back to its previous built-in preset, overwriting current parameters.

        Pair with `plugin_next_preset` and `plugin_preset_count`. Consider saving a
        `mix_checkpoint_save` first for mixer FX before changing presets. Raises if empty.
        """
        return get_client().call("plugins.prevPreset", index=index, slot=slot, location=location)

    @tools.write("Load Plugin Preset by Index", destructive=True, idempotent=True)
    def plugin_set_preset(
        index: Annotated[int, Field(description=_IndexDesc)],
        preset: Annotated[
            int,
            Field(description="0-based preset index (unsupported by FL's public API; use `plugin_next_preset`/`plugin_prev_preset`)."),
        ],
        slot: Annotated[int, Field(description=_SlotDesc)] = -1,
        location: Annotated[Literal["channel", "mixer"], Field(description=_LocationDesc)] = "channel",
    ) -> dict[str, Any]:
        """Request loading a plugin preset by numeric index (unsupported by FL's public scripting API).

        Hidden from default toolsets (`unsupported` preset only); returns a structured note
        directing you to `plugin_next_preset` or `plugin_prev_preset`.
        """
        return get_client().call("plugins.setPreset",
                                 index=index, preset=preset, slot=slot, location=location)

    @tools.write("Show or Hide Plugin Editor")
    def plugin_show_editor(
        index: Annotated[int, Field(description=_IndexDesc)],
        slot: Annotated[int, Field(description=_SlotDesc)] = -1,
        location: Annotated[Literal["channel", "mixer"], Field(description=_LocationDesc)] = "channel",
        show: Annotated[
            Optional[bool],
            Field(description="True to open the plugin GUI window, False to close it, or None/omit to toggle visibility."),
        ] = None,
    ) -> dict[str, Any]:
        """Open, close, or toggle the GUI editor window of a specific Channel Rack or Mixer FX plugin.

        Pass `show=True/False` for deterministic visibility or omit (`None`) to toggle. Use
        `ui_show_window` / `ui_hide_window` for FL's main panels (Mixer, Piano Roll,
        Playlist). Note: focusing a plugin with its own transport (like Edison) can capture
        spacebar playback until another window is focused.
        """
        return get_client().call("plugins.showEditor",
                                 index=index, slot=slot, location=location, show=show)

    @tools.read("List Mixer Track Plugins")
    def plugin_list_mixer_track(
        track: Annotated[
            int,
            Field(description="Mixer track index (0 = Master, 1..N = insert tracks)."),
        ],
    ) -> dict[str, Any]:
        """List every loaded plugin name and 0-based FX slot index on one Mixer track.

        Use as a compact lookup of what effects are loaded on a track; prefer
        `mixer_fx_slots` when you also need each slot's `enabled` bypass flag, wet/dry
        `mix` level, and the track-wide `slots_enabled` switch. Raises on invalid `track`.
        """
        return get_client().call("plugins.listMixerTrack", track=track)

    @tools.read("Read FPC Drum Pads")
    def plugin_fpc_pads(
        index: Annotated[
            int,
            Field(description="0-based global Channel Rack index hosting an Image-Line FPC drum pad instrument."),
        ],
    ) -> dict[str, Any]:
        """Read pad count, mapped MIDI note numbers, colors, empty flags, and mute states from an FPC drum channel.

        Use before writing piano-roll drum notes (`gen_emit_drum_pattern_notes` or
        `piano_roll_add_notes`) onto an FPC channel so every drum hit targets the exact
        populated pad MIDI notes. Returns a structured error if `index` does not host FPC.
        """
        return get_client().call("plugins.fpcPads", index=index)

    @tools.read("Map Plugin Controls Semantically")
    def plugin_map_controls(
        index: Annotated[int, Field(description=_IndexDesc)],
        slot: Annotated[int, Field(description=_SlotDesc)] = -1,
        location: Annotated[Literal["channel", "mixer"], Field(description=_LocationDesc)] = "channel",
        refresh: Annotated[
            bool,
            Field(description="If True, bypass the local plugin control-map cache and rescan all automatable parameters (default False)."),
        ] = False,
    ) -> dict[str, Any]:
        """Auto-classify any FL stock or 3rd-party synth/FX plugin's parameters into canonical musical controls (cutoff, resonance, ADSR, detune, drive, reverb, etc.).

        Solves the 500–2,000 raw-parameter problem on synths like Serum, Vital, Diva, FLEX,
        Sytrus, or FabFilter: scans once, caches the canonical semantic map locally, and returns
        each mapped control's index, label, group, current normalized value, and display string.
        Pair with `plugin_shape_sound` or `plugin_patch_morph`.
        """
        from ..sound_design import map_plugin_controls
        return map_plugin_controls(get_client(), index=index, slot=slot, location=location, refresh=refresh)

    @tools.read("Map Plugin Semantic Controls")
    def plugin_semantic_map(
        channel: Annotated[
            int | None,
            Field(description="0-based global Channel Rack index hosting a generator plugin (mutually exclusive with `track`)."),
        ] = None,
        track: Annotated[
            int | None,
            Field(description="0-based Mixer track index (0 = Master, 1..N = insert tracks) hosting an FX plugin; requires 0-based `slot` (mutually exclusive with `channel`)."),
        ] = None,
        slot: Annotated[
            int | None,
            Field(description="0-based Mixer FX slot index when targeting a Mixer `track` (ignored when targeting `channel`)."),
        ] = None,
        plugin_name: Annotated[
            str | None,
            Field(description="Optional plugin name override for profile matching, or offline profile lookup when neither `channel` nor `track` is supplied (e.g. 'Serum', 'FabFilter Pro-Q 3', 'Sytrus')."),
        ] = None,
        learn_profile: Annotated[
            bool,
            Field(description="If True when mapping a live FL Studio plugin via `channel` or `track`+`slot`, persist the verified live parameter mapping to the local learned VST profile cache keyed by the live plugin's actual name (ignored in offline `plugin_name` lookup; default False)."),
        ] = False,
    ) -> dict[str, Any]:
        """Map any FL Studio stock or 3rd-party synth/FX plugin's parameters into canonical semantic sound-design controls.

        Inspects a live Channel Rack generator (`channel`, 0-based) or Mixer FX slot (`track`,
        0 = Master / 1..N inserts, plus 0-based `slot`) via the bridge, strips VST wrapper noise
        (`MIDI CC #0..127`, aftertouch, pitch bend, blank/placeholder parameters), prioritizes
        user live-learned profiles over curated profiles for 40 FL stock and top 3rd-party plugins,
        and falls back to fuzzy token scoring for unknown VSTs. Reports honest
        `profile_verification` (`verified_live`, `curated_unverified_vst`, or `heuristic_fuzzy`);
        pass `learn_profile=True` on a live plugin to cache its verified live mapping locally.
        Supply only `plugin_name` without `channel`/`track` to inspect profile coverage and
        available macros offline. Pair with `plugin_shape_sound`.
        """
        from .. import plugin_semantics

        if channel is None and track is None:
            override = (plugin_name or "").strip()
            if not override:
                raise ValueError(
                    "Provide `channel` (0-based), `track` + `slot` (0-based), "
                    "or `plugin_name` for offline profile lookup."
                )
            profile = plugin_semantics.get_plugin_profile(override)
            mapped = plugin_semantics.map_plugin_parameters(override, [])
            return {
                "ok": True,
                "offline": True,
                "location": None,
                "index": None,
                "slot": None,
                "channel": None,
                "track": None,
                **mapped,
                "profile_learned": False,
                "profile_controls": sorted(profile["controls"]) if profile is not None else [],
                "semantic_controls": sorted(plugin_semantics.SEMANTIC_CONTROLS),
                "available_macros": sorted(plugin_semantics.SOUND_MACROS),
                "macro_aliases": dict(plugin_semantics.MACRO_ALIASES),
            }

        eff_location, eff_index, eff_slot = _resolve_semantic_target(
            channel=channel, track=track, slot=slot,
        )
        client = get_client()
        live_name, raw_params = _fetch_live_plugin_params(
            client, location=eff_location, index=eff_index, slot=eff_slot, guard={},
        )
        eff_name = (plugin_name or "").strip() or live_name
        mapped = plugin_semantics.map_plugin_parameters(eff_name, raw_params)
        profile_learned = False
        if learn_profile:
            # Always key persisted learned profiles by the actual live plugin name (never
            # by a user-supplied `plugin_name` override) to prevent profile-cache poisoning.
            try:
                saved = plugin_semantics.save_learned_profile(
                    live_name, mapped, param_count=len(raw_params),
                )
            except ValueError as exc:
                log.warning("Skipping learned profile save for %r: %s", live_name, exc)
            else:
                profile_learned = bool(saved.get("persisted"))
                if profile_learned:
                    mapped = {
                        **mapped,
                        "profile": saved["canonical_name"],
                        "profile_matched": True,
                        "profile_verification": "verified_live",
                    }
        return {
            "ok": True,
            "offline": False,
            "location": eff_location,
            "index": eff_index,
            "slot": eff_slot,
            "channel": eff_index if eff_location == "channel" else None,
            "track": eff_index if eff_location == "mixer" else None,
            "live_plugin": live_name,
            **mapped,
            "profile_learned": profile_learned,
            "available_macros": sorted(plugin_semantics.SOUND_MACROS),
            "macro_aliases": dict(plugin_semantics.MACRO_ALIASES),
        }

    @tools.write("Shape Plugin Sound Semantically", destructive=True)
    def plugin_shape_sound(
        index: Annotated[
            int | None,
            Field(description="Legacy target index: 0-based global Channel Rack index when `location='channel'` or Mixer track (0 = Master, 1..N = insert) when `location='mixer'`. Prefer `channel` or `track` + `slot` for semantic shaping."),
        ] = None,
        intent: Annotated[
            Literal[
                "plucky_lead", "warm_pad", "reese_bass", "tight_808", "acid_303",
                "brighter", "darker", "snappier", "lush", "wider", "tighter", "gritty",
            ] | None,
            Field(description="Legacy musical sound-design archetype or sculpting intent (e.g. 'plucky_lead', 'warm_pad', 'reese_bass', 'tight_808', 'brighter', 'snappier', 'lush', 'gritty'). Use `macro` and/or `controls` for ontology-driven semantic shaping."),
        ] = None,
        amount: Annotated[
            float,
            Field(description="Legacy intent intensity multiplier between 0.1 and 2.0 (default 1.0; used with `intent`)."),
        ] = 1.0,
        lock_groups: Annotated[
            list[str] | None,
            Field(description="Optional semantic groups or control names to keep untouched when using `intent` (e.g. `['amp_env', 'pitch']`, `['reverb_mix']`)."),
        ] = None,
        slot: Annotated[
            int | None,
            Field(description="0-based Mixer FX slot index when targeting a Mixer `track` or `location='mixer'`; omit or pass -1 for Channel Rack generators."),
        ] = None,
        location: Annotated[
            Literal["channel", "mixer"],
            Field(description="Legacy target location when using `index`: 'channel' (Channel Rack generator, default) or 'mixer' (Mixer FX slot)."),
        ] = "channel",
        audition: Annotated[
            bool,
            Field(description="If True (for Channel Rack generators in `intent` mode with `dry_run=False`), trigger a test note before and after via live loopback audio to measure brightness, sub weight, and punch changes (default False)."),
        ] = False,
        audition_note: Annotated[
            int,
            Field(description="MIDI note number (0..127, default 48 = C3) triggered when `audition=True`."),
        ] = 48,
        dry_run: Annotated[
            bool | None,
            Field(description="If True, preview every planned parameter change without modifying FL Studio; if False, apply changes in a single undoable edit. Defaults to True for legacy `intent` mode and False for semantic `controls`/`macro` mode."),
        ] = None,
        channel: Annotated[
            int | None,
            Field(description="0-based global Channel Rack index hosting a generator plugin (mutually exclusive with `track`)."),
        ] = None,
        track: Annotated[
            int | None,
            Field(description="0-based Mixer track index (0 = Master, 1..N = insert tracks) hosting an FX plugin; requires 0-based `slot` (mutually exclusive with `channel`)."),
        ] = None,
        controls: Annotated[
            dict[str, float | int | str] | None,
            Field(description="Semantic control targets mapping canonical keys (e.g. `'cutoff'`, `'resonance'`, `'mix'`, `'decay_time'`, `'highpass_hz'`) to normalized 0.0..1.0 floats or real-unit display strings (e.g. `'80 Hz'`, `'2.4 s'`, `'-6 dB'`)."),
        ] = None,
        macro: Annotated[
            str | None,
            Field(
                description=(
                    "Semantic sound-design macro name or unified alias — core macros: "
                    "`'brighter'`, `'darker'`, `'pluck'`, `'pad_swell'`, `'punchier'`, `'warmer'`, "
                    "`'wider'`, `'narrower'`, `'wetter'`, `'drier'`, `'tighter_bass'`, `'snappier'`; "
                    "EDM-native macros: `'supersaw'`, `'reese_mid'`, `'sub_pure'`, `'neuro_growl'`, "
                    "`'acid_303'`, `'fm_pluck'`, `'chord_stab'`, `'wobble_sub'`, `'sub_drop'`; "
                    "and unified aliases such as `'warm_pad'`, `'plucky_lead'`, `'pluck_lead'`, "
                    "`'reese_bass'`, `'supersaw_lead'`, `'neuro_reese'`, `'dark_808'`, `'pluck_arp'`, "
                    "`'acid'`, `'neuro'`, `'growl'`, `'wobble'`, `'sub_heavy'`."
                ),
            ),
        ] = None,
        intensity: Annotated[
            float,
            Field(description="Relative macro intensity between 0.0 and 1.0 (clamped to 0.0..1.0, default 0.5; used with `macro`)."),
        ] = 0.5,
    ) -> dict[str, Any]:
        """Sculpt any FL Studio stock or 3rd-party synth/FX plugin semantically via canonical controls, macros, or musical intents.

        Target a Channel Rack generator with 0-based `channel` (or legacy `index` + `location='channel'`)
        or a Mixer FX slot with 0-based `track` (0 = Master, 1..N = inserts) + 0-based `slot`.
        Semantic mode (`controls` and/or `macro` with `intensity` in 0.0..1.0) maps parameters via
        `plugin_semantic_map`, previews edits when `dry_run=True`, and applies real-unit display
        targets (`'80 Hz'`, `'2.4 s'`) via `plugins.setParamValue` or normalized 0.0..1.0 targets via
        `plugins.setParam` in a single undoable edit (`project.saveUndo`), returning before/after
        values and display strings. Legacy `intent` mode preserves automatic patch backups and
        optional live loopback A/B auditioning.
        """
        use_semantic = bool(controls) or (macro is not None and str(macro).strip() != "")
        if intent is not None and use_semantic:
            raise ValueError("Specify either semantic `controls`/`macro` or legacy `intent`, not both.")
        if not use_semantic and intent is None:
            raise ValueError("Provide `controls`, `macro`, or `intent` to shape plugin sound.")

        eff_location, eff_index, eff_slot = _resolve_semantic_target(
            channel=channel, track=track, slot=slot, index=index, location=location,
        )

        if use_semantic:
            from .. import plugin_semantics

            eff_dry_run = False if dry_run is None else bool(dry_run)
            client = get_client()
            guard = {}
            live_name, raw_params = _fetch_live_plugin_params(
                client, location=eff_location, index=eff_index, slot=eff_slot, guard=guard,
            )
            semantic_map = plugin_semantics.map_plugin_parameters(live_name, raw_params)
            plan = plugin_semantics.plan_sound_shape(
                semantic_map,
                controls=controls,
                macro=macro,
                intensity=intensity,
            )
            base_out: dict[str, Any] = {
                **plan,
                "location": eff_location,
                "index": eff_index,
                "slot": eff_slot,
                "channel": eff_index if eff_location == "channel" else None,
                "track": eff_index if eff_location == "mixer" else None,
                "dry_run": eff_dry_run,
            }
            if eff_dry_run or not plan["changes"]:
                return base_out

            positions = {p["index"]: pos for pos, p in enumerate(raw_params)}
            if len(positions) != len(raw_params) or any(i < 0 for i in positions):
                raise ValueError("Invalid or duplicate parameter in plugin layout. Preview again.")
            label_suffix = plan["macro"] or "controls"
            client.call("project.saveUndo", name=f"fLMCP shape {live_name} ({label_suffix})")

            applied: list[dict[str, Any]] = []
            result_changes: list[dict[str, Any]] = []
            errors: list[dict[str, Any]] = []
            warnings = []
            loc = dict(location=eff_location, index=eff_index, slot=eff_slot)
            stopped = False
            for change in plan["changes"]:
                change_out = dict(change)
                rpc_exc: Exception | None = None
                resp: Any = None
                try:
                    if stopped:
                        raise ValueError("Not attempted after a target or recovery failure. Check the plugin.")
                    target = dict(**loc, **guard, param=change["index"], expected_name=live_name,
                                  expected_label=change["name"].strip())
                    if change["mode"] == "display":
                        resp = client.call("plugins.setParamValue", **target, target=str(change["target"]))
                    else:
                        resp = client.call("plugins.setParam", **target, value=float(change["target"]))
                except Exception as exc:  # noqa: BLE001 - report per-control RPC failures without aborting mid-batch
                    rpc_exc = exc

                if rpc_exc is not None:
                    err_msg = str(rpc_exc) or type(rpc_exc).__name__
                    # The bridge transports exceptions as text. A rejected
                    # value is local to one knob, a stale address invalidates
                    # the rest of the plan.
                    if "before writing parameter" in err_msg or "restore failed" in err_msg:
                        stopped = True
                    entry = {
                        "control": change["control"],
                        "index": change["index"],
                        "name": change["name"],
                        "mode": change["mode"],
                        "before": change["before"],
                        "before_display": change["before_display"],
                        "target": change["target"],
                        "after": None,
                        "after_display": "",
                        "clamped": bool(change.get("clamped", False)),
                        "ok": False,
                        "error": err_msg,
                    }
                    if change["mode"] == "display":
                        entry["verified"] = False
                        change_out["verified"] = False
                    change_out["ok"] = False
                    change_out["error"] = err_msg
                    errors.append({
                        "control": change["control"],
                        "index": change["index"],
                        "name": change["name"],
                        "error": err_msg,
                    })
                    applied.append(entry)
                    result_changes.append(change_out)
                    continue

                resp_dict = resp if isinstance(resp, dict) else {}
                if resp_dict.get("warning"):
                    warnings.append(resp_dict["warning"])
                rpc_ok = bool(resp_dict) and resp_dict.get("ok", True) is not False
                after_val = resp_dict.get("value")
                after_display = str(resp_dict.get("value_string", resp_dict.get("display", "")) or "")
                clamped_val = bool(resp_dict["clamped"]) if "clamped" in resp_dict else bool(change.get("clamped", False))
                has_verified = "verified" in resp_dict
                verified_val: bool | None = bool(resp_dict["verified"]) if has_verified else (False if not rpc_ok and change["mode"] == "display" else None)
                item_ok = bool(rpc_ok and (verified_val is not False))

                if isinstance(after_val, (int, float)) and not isinstance(after_val, bool) and math.isfinite(float(after_val)):
                    norm_after: Any = round(float(after_val), 6)
                else:
                    norm_after = None if isinstance(after_val, bool) else after_val

                entry = {
                    "control": change["control"],
                    "index": change["index"],
                    "name": change["name"],
                    "mode": change["mode"],
                    "before": change["before"],
                    "before_display": change["before_display"],
                    "target": change["target"],
                    "after": norm_after,
                    "after_display": after_display,
                    "clamped": clamped_val,
                    "ok": item_ok,
                }
                change_out["clamped"] = clamped_val
                change_out["ok"] = item_ok
                if change["mode"] == "normalized" and item_ok:
                    entry.update(acknowledged=True, after=None, after_display="")
                if verified_val is not None:
                    entry["verified"] = verified_val
                    change_out["verified"] = verified_val
                if "range" in resp_dict:
                    entry["range"] = resp_dict["range"]
                    change_out["range"] = resp_dict["range"]
                if not rpc_ok:
                    err_msg = str(resp_dict.get("error") or "Parameter update failed")
                    if "no plugin at" in err_msg:
                        stopped = True
                    entry["error"] = err_msg
                    change_out["error"] = err_msg
                    if resp_dict.get("hint"):
                        entry["hint"] = resp_dict["hint"]
                    errors.append({
                        "control": change["control"],
                        "index": change["index"],
                        "name": change["name"],
                        "error": err_msg,
                    })
                applied.append(entry)
                result_changes.append(change_out)

            _verify_normalized_changes(client, loc, live_name, guard.get("expected_count"),
                                       applied, result_changes, errors, warnings, positions)
            all_verified = all(item.get("verified", item["ok"]) is True for item in applied)
            return {
                **base_out,
                "changes": result_changes,
                "ok": all(item["ok"] for item in applied) and all_verified,
                "all_verified": all_verified,
                **({"warnings": list(dict.fromkeys(warnings))} if warnings else {}),
                "errors": errors,
                "applied": applied,
            }

        from .. import sound_design

        eff_dry_run = True if dry_run is None else bool(dry_run)
        client = get_client()
        mapped = sound_design.map_plugin_controls(client, index=eff_index, slot=eff_slot, location=eff_location,
                                                  for_edit=not eff_dry_run)
        plan = sound_design.plan_shape_sound(mapped, intent=intent, amount=amount, lock_groups=lock_groups)
        if mapped.get("warnings"):
            plan["warnings"] = mapped["warnings"]
        if eff_dry_run or not plan["changes"]:
            return {**plan, "dry_run": eff_dry_run}

        import secrets

        run_tag = f"{int(time.time())}-{secrets.token_hex(2)}"
        aud_fn = sound_design.audition_channel_sound
        aud_patched = (
            getattr(aud_fn, "__module__", None) != sound_design.__name__
            or getattr(aud_fn, "__name__", None) != "audition_channel_sound"
            or hasattr(aud_fn, "__wrapped__")
        )
        with ExitStack() as cleanup:
            keep = set()

            def discard(output):
                if output not in keep:
                    _remove_unused_recording(output)

            def capture(stage):
                if not audition or eff_location != "channel":
                    return None
                if aud_patched:
                    return aud_fn(client, channel=eff_index, note=audition_note)
                directory = Path(tempfile.gettempdir()) / "fLMCP_auditions"
                directory.mkdir(parents=True, exist_ok=True)
                output = directory.resolve() / f"shape_{intent}_{run_tag}_{stage}.wav"
                output.touch(exist_ok=False)
                # Own only the generated destination. A capture backend can
                # return a path to an unrelated recording.
                cleanup.callback(discard, output)
                return _audition_channel_with_wav(
                    client, channel=eff_index, note=audition_note, output_path=output,
                )

            before_audio = capture("before")
            # Audition can take seconds. Check the planned labels and values against
            # the backup immediately before creating undo and dispatching any edits.
            backup = sound_design.save_patch_snapshot(
                client,
                f"pre-shape-{intent}-{run_tag}",
                index=eff_index,
                slot=eff_slot,
                location=eff_location,
                mapped_only=True,
                expected_map=mapped,
            )
            client.call("project.saveUndo", name=f"fLMCP shape {mapped['plugin']} ({intent})")
            receipt = {}
            try:
                applied_legacy = sound_design.apply_param_changes(
                    client, index=eff_index, slot=eff_slot, location=eff_location, changes=plan["changes"],
                    target=sound_design.PluginTarget.from_map(mapped),
                )
                receipt = sound_design.write_receipt(applied_legacy, len(plan["changes"]))
                after_audio = capture("after")
                if audition and eff_location == "channel":
                    sound_design.check_patch_target(
                        client, sound_design.load_patch_snapshot(backup["name"]),
                        index=eff_index, slot=eff_slot, location=eff_location,
                    )
            except Exception as exc:
                status = sound_design.patch_progress(backup["name"], receipt.get("applied_count", 0))
                detail = f" {receipt['error']}" if "error" in receipt else ""
                error = ValueError if isinstance(exc, ValueError) else RuntimeError
                raise error(f"{exc} {status}{detail}") from exc
            before_wav = _extract_wav_path(before_audio)
            after_wav = _extract_wav_path(after_audio)
            keep.update((before_wav, after_wav))

        result: dict[str, Any] = {
            **plan,
            **receipt,
            "dry_run": False,
            "backup_snapshot": backup["name"],
            "applied": applied_legacy,
            "audition_before": before_audio,
            "audition_after": after_audio,
        }
        warnings = [w for source in (mapped, backup, receipt) for w in source.get("warnings", [])]
        for stage, clip in (("before", before_audio), ("after", after_audio)):
            if isinstance(clip, dict) and clip.get("error"):
                warnings.append(f"Could not capture the {stage} audition. {clip['error']}")
        media: list[dict[str, Any]] = []
        if before_wav is not None or after_wav is not None:
            from .. import mcp_ux

            for stage, wav in (("before", before_wav), ("after", after_wav)):
                if wav is None:
                    continue
                try:
                    media.append(mcp_ux.make_media_entry(
                        "audio", wav, label=f"{mapped['plugin']} {stage} ({intent})",
                    ))
                except (OSError, ValueError) as exc:
                    warnings.append(f"Could not attach the {stage} audition. {exc}")
        if warnings:
            result["warnings"] = list(dict.fromkeys(warnings))
        if media:
            result["_media"] = media
        if len(media) == 2:
            from .. import session_console

            session_console.record_ab_audio(
                before_wav,
                after_wav,
                label=f"{mapped['plugin']}: {intent}",
                before_lufs=_pick_metric(before_audio, "integrated_lufs", "lufs"),
                after_lufs=_pick_metric(after_audio, "integrated_lufs", "lufs"),
                before_tp_db=_pick_metric(before_audio, "true_peak_dbtp", "true_peak_db"),
                after_tp_db=_pick_metric(after_audio, "true_peak_dbtp", "true_peak_db"),
            )
        return result

    @tools.write("Snapshot, Mutate or Morph Plugin Patches", destructive=True)
    def plugin_patch_morph(
        action: Annotated[
            Literal["snapshot", "list", "restore", "mutate", "morph"],
            Field(description="Patch workflow action: `'snapshot'` (save current patch), `'list'` (list saved snapshots), `'restore'` (load a saved snapshot), `'mutate'` (controlled random variation with locked groups), or `'morph'` (interpolate between `snapshot_a` and `snapshot_b` at blend `t`)."),
        ],
        index: Annotated[int, Field(description=_IndexDesc)] = 0,
        slot: Annotated[int, Field(description=_SlotDesc)] = -1,
        location: Annotated[Literal["channel", "mixer"], Field(description=_LocationDesc)] = "channel",
        name: Annotated[
            str | None,
            Field(description="Snapshot name for `'snapshot'` or `'restore'` (e.g. 'lead_v1')."),
        ] = None,
        snapshot_a: Annotated[
            str | None,
            Field(description="First saved snapshot name for `'morph'` (`t=0.0`)."),
        ] = None,
        snapshot_b: Annotated[
            str | None,
            Field(description="Second saved snapshot name for `'morph'` (`t=1.0`)."),
        ] = None,
        t: Annotated[
            float,
            Field(description="Interpolation factor for `'morph'` between 0.0 (`snapshot_a`) and 1.0 (`snapshot_b`), default 0.5."),
        ] = 0.5,
        amount: Annotated[
            float,
            Field(description="Perturbation scale for `'mutate'` (0.01..0.6, default 0.15)."),
        ] = 0.15,
        seed: Annotated[
            int,
            Field(description="Deterministic random seed for `'mutate'` so variations are reproducible (default 42)."),
        ] = 42,
        lock_groups: Annotated[
            list[str] | None,
            Field(description="Semantic control groups to lock during `'mutate'` or `'morph'` (defaults to `['pitch', 'level']` for `'mutate'`)."),
        ] = None,
        plugin_filter: Annotated[
            str | None,
            Field(description="Optional plugin name filter when `action='list'`."),
        ] = None,
        dry_run: Annotated[
            bool,
            Field(description="If True (default) on `'restore'`, `'mutate'`, or `'morph'`, preview parameter changes without modifying FL Studio; set False to apply."),
        ] = True,
    ) -> dict[str, Any]:
        """Save named plugin patch snapshots, generate locked-group musical variations (`mutate`), or smoothly interpolate between two saved patches (`morph`).

        Works across FL stock generators/FX and 3rd-party VST synths (Serum, Vital, Diva, etc.).
        `'mutate'` locks `'pitch'` and `'level'` by default so variations stay in key and never
        spike volume. Always preview `'restore'`, `'mutate'`, and `'morph'` with `dry_run=True` first.
        """
        from .. import sound_design

        if action == "list":
            return sound_design.list_patch_snapshots(plugin=plugin_filter)

        client = get_client()
        if action == "snapshot":
            if not name:
                raise ValueError("Provide `name` when action='snapshot'")
            return sound_design.save_patch_snapshot(client, name, index=index, slot=slot, location=location)

        if action == "restore":
            if not name:
                raise ValueError("Provide `name` when action='restore'")
            snap = sound_design.load_patch_snapshot(name)
            target = sound_design.check_patch_target(client, snap, index=index, slot=slot, location=location)
            changes = [{"param": int(k), "after": float(v)} for k, v in (snap.get("params") or {}).items()]
            if dry_run:
                return {"ok": True, "dry_run": True, "action": "restore", "name": snap["name"], "plugin": snap["plugin"], "param_count": len(changes)}
            client.call("project.saveUndo", name=f"fLMCP restore patch {snap['name']}")
            applied = sound_design.apply_param_changes(client, index=index, slot=slot, location=location,
                                                       changes=changes, target=target)
            return {**sound_design.write_receipt(applied, len(changes)), "dry_run": False,
                    "action": "restore", "name": snap["name"], "applied": applied}

        if action == "mutate":
            mapped = sound_design.map_plugin_controls(client, index=index, slot=slot, location=location)
            plan = sound_design.plan_mutate_patch(mapped, amount=amount, seed=seed, lock_groups=lock_groups)
            if dry_run or not plan["changes"]:
                return {**plan, "dry_run": dry_run, "action": "mutate"}
            client.call("project.saveUndo", name=f"fLMCP mutate {mapped['plugin']} (seed={seed})")
            applied = sound_design.apply_param_changes(
                client, index=index, slot=slot, location=location, changes=plan["changes"],
                target=sound_design.PluginTarget.from_map(mapped),
            )
            return {**plan, "ok": all(r["ok"] for r in applied), "dry_run": False, "action": "mutate", "applied": applied}

        if action == "morph":
            if not snapshot_a or not snapshot_b:
                raise ValueError("Provide both `snapshot_a` and `snapshot_b` when action='morph'")
            sa = sound_design.load_patch_snapshot(snapshot_a)
            sb = sound_design.load_patch_snapshot(snapshot_b)
            target = sound_design.check_patch_target(client, sa, sb, index=index, slot=slot, location=location)
            plan = sound_design.plan_morph_patches(sa, sb, t=t, lock_groups=lock_groups)
            if dry_run or not plan["changes"]:
                return {**plan, "dry_run": dry_run, "action": "morph"}
            client.call("project.saveUndo", name=f"fLMCP morph {snapshot_a}->{snapshot_b} ({t:.2f})")
            applied = sound_design.apply_param_changes(client, index=index, slot=slot, location=location,
                                                       changes=plan["changes"], target=target)
            return {**plan, **sound_design.write_receipt(applied, len(plan["changes"])),
                    "dry_run": False, "action": "morph", "applied": applied}

        raise ValueError(f"Unknown action {action!r}")

    @tools.write("Index Patch Mine Library", destructive=False)
    def plugin_patch_mine_index(
        roots: Annotated[
            Optional[list[str]],
            Field(description="Optional folders to scan recursively for `.fst` presets and `.flp` projects (absolute paths). When given, ONLY these roots are scanned: include_factory/include_user are ignored, but include_flps still decides whether `.flp` files in them are read. None scans FL's default user/factory locations."),
        ] = None,
        include_factory: Annotated[
            bool,
            Field(description="If True (default) and `roots` is None, scan FL Studio's factory plugin and mixer preset folders."),
        ] = True,
        include_user: Annotated[
            bool,
            Field(description="If True (default) and `roots` is None, scan the user data folder (Documents/Image-Line/FL Studio) for saved plugin and mixer presets."),
        ] = True,
        include_flps: Annotated[
            bool,
            Field(description="If True (default), also harvest channel and mixer-chain plugin states from `.flp` projects: the user's Projects folder plus FL's templates and demo projects when `roots` is None, or `.flp` files under `roots`. False reads only `.fst` presets."),
        ] = True,
        max_files: Annotated[
            int,
            Field(description="Maximum number of files examined in this pass (>= 1, default 8000); unchanged files (same path, mtime, size) are skipped and deleted files pruned."),
        ] = 8000,
        background: Annotated[
            bool,
            Field(description="If True, run Patch Mine indexing asynchronously in a background job and return `{ok, background, job_id, status}` immediately; poll with `fl_job_status` / `fl_job_result` (default False)."),
        ] = False,
        ctx: Context | None = None,
    ) -> dict[str, Any]:
        """Scan `.fst` presets and `.flp` projects offline and (re)build the local Patch Mine index of plugin states, tagged by plugin, kind and sound role.

        Runs without FL Studio. Only writes the Patch Mine index database (never touches
        presets or projects). Pass `background=True` for large preset trees to avoid blocking.
        Run once, then use `plugin_patch_mine_search` to find harvested patches by keyword,
        plugin name or role (bass, lead, pad...).
        """
        from .. import mcp_ux, patch_mine

        if roots is not None:
            for root in roots:
                path_guard.guard_path(root, mode="read", purpose="patch mine root", allow_missing=True)

        clamped_max = max(1, int(max_files))

        def _work() -> dict[str, Any]:
            return patch_mine.index_patches(
                roots,
                include_factory=include_factory,
                include_user=include_user,
                include_flps=include_flps,
                max_files=clamped_max,
            )

        if background:
            from .. import job_manager

            def _job(job: job_manager.JobContext) -> dict[str, Any]:
                job.check_cancelled()
                job.report_progress(0.05, "Indexing Patch Mine library")
                res = _work()
                job.check_cancelled()
                job.report_progress(1.0, "Patch Mine indexing complete")
                return res

            snap = job_manager.get_job_manager().submit(
                "patch_mine_index",
                _job,
                label="Patch Mine index",
                conflict_paths=[str(patch_mine.default_db_path())],
                # The request ends once the job is queued: no request-scoped forwarder.
                progress_callback=None,
            )
            return {
                "ok": True,
                "background": True,
                "job_id": snap["job_id"],
                "status": snap["status"],
                "kind": snap["kind"],
                "label": snap["label"],
                "hint": "Poll progress or fetch results with `fl_job_status` / `fl_job_result`, or cancel with `fl_job_cancel`.",
            }

        mcp_ux.report_progress_sync(ctx, 0.0, 1.0, "Indexing Patch Mine library")
        result = _work()
        mcp_ux.report_progress_sync(ctx, 1.0, 1.0, "Patch Mine indexing complete")
        return result

    @tools.read("Search Patch Mine Library")
    def plugin_patch_mine_search(
        query: Annotated[
            str,
            Field(description="Case-insensitive keywords; every word must appear in the patch name, plugin name(s), role tags or file path (e.g. 'reese', 'supersaw'; empty lists all)."),
        ] = "",
        kind: Annotated[
            Optional[str],
            Field(description="Optional filter: 'channel' or 'mixer' patch kind, or a source kind 'fst_generator', 'flp_channel', 'fst_mixer', 'flp_mixer'. None matches all."),
        ] = None,
        plugin: Annotated[
            Optional[str],
            Field(description="Optional case-insensitive plugin name filter (e.g. 'Serum', 'Sytrus', 'Fruity Reeverb 2')."),
        ] = None,
        role: Annotated[
            Optional[str],
            Field(description="Optional single role tag filter such as 'bass', 'lead', 'pad', 'pluck', 'keys' or 'fx' (lower-case)."),
        ] = None,
        limit: Annotated[
            int,
            Field(description="Maximum number of matches to return (clamped to 1..200, default 20)."),
        ] = 20,
        include_slots_detail: Annotated[
            bool,
            Field(description="If False (default), return compact mixer `slots` plugin-name summaries plus `slot_count`; set True to include full per-slot metadata dicts and extra fields."),
        ] = False,
    ) -> dict[str, Any]:
        """Search the offline Patch Mine index built by `plugin_patch_mine_index` for harvested plugin states (presets and project-embedded patches).

        Read-only and works without FL Studio. Returns `{ok, count, results}` with compact slot
        summaries (`slots` plugin names list + `slot_count`) by default; pass
        `include_slots_detail=True` for full per-slot metadata dicts. An empty index returns
        `count=0` with a hint to run `plugin_patch_mine_index` first.
        """
        from .. import patch_mine

        res = patch_mine.search_patches(query, kind=kind, plugin=plugin, role=role, limit=max(1, int(limit)))
        if not isinstance(res, dict) or not isinstance(res.get("results"), list):
            return res
        handoff_hint = 'Pass {"patch_id": row["id"]} in flp_build channels[] or mixer_chains to graft directly.'
        if include_slots_detail:
            return {**res, "handoff_hint": handoff_hint}
        return {
            **res,
            "handoff_hint": handoff_hint,
            "results": [_compact_patch_mine_row(r) if isinstance(r, dict) else r for r in res["results"]],
        }

    @tools.write("Generate Plugin Patch Takes and Variations", destructive=True)
    def plugin_variations(
        index: Annotated[int, Field(description=_IndexDesc)],
        slot: Annotated[int, Field(description=_SlotDesc)] = -1,
        location: Annotated[Literal["channel", "mixer"], Field(description=_LocationDesc)] = "channel",
        count: Annotated[
            int,
            Field(description="Number of distinct seeded patch mutation takes to generate (2..6, default 3)."),
        ] = 3,
        amount: Annotated[
            float,
            Field(description="Perturbation scale per control between 0.01 and 0.6 of the normalized parameter range (default 0.25)."),
        ] = 0.25,
        lock_groups: Annotated[
            list[str] | None,
            Field(description="Optional semantic control groups or control names to keep locked across all takes (defaults to `['pitch', 'level']`)."),
        ] = None,
        seed_base: Annotated[
            int,
            Field(description="Base integer random seed for reproducible variations (`seed_base + 1..count`, default 100)."),
        ] = 100,
        audition: Annotated[
            bool,
            Field(description="If True, audition and capture live loopback audio for each take while it is applied and attach WAV previews in `_media` and Session Console (default False)."),
        ] = False,
        audition_note: Annotated[
            int,
            Field(description="MIDI note number (0..127, default 60 = C4) triggered on a channel generator when `audition=True`."),
        ] = 60,
        output_dir: Annotated[
            str | None,
            Field(description="Optional directory to write captured audition WAV files when `audition=True`; omit to write into `<tempdir>/fLMCP_takes`."),
        ] = None,
        dry_run: Annotated[
            bool,
            Field(description="If True, generate and snapshot all takes then restore the baseline patch automatically; False (default) leaves the final take active until kept or restored."),
        ] = False,
    ) -> dict[str, Any]:
        """Generate 2–6 independent seeded patch mutation takes for a loaded synth or FX plugin, optionally audition each take via live capture, and register them in the Takes panel.

        Saves the current patch as a baseline snapshot (`<plugin>_base`), mutates unlocked semantic
        controls independently from that same baseline for each take, saves every take as its own
        snapshot, optionally captures live audio previews (`_media`), and updates the Session Console
        Takes panel (`session_console.record_takes`). Keep a winner with `fl_take_keep` or restore
        the baseline via `plugin_patch_morph`.
        """
        from .. import session_console, variations

        output_dir = _guard_optional_path(output_dir, mode="write", purpose="variations output directory")
        if audition and (isinstance(audition_note, bool) or not 0 <= int(audition_note) <= 127):
            raise ValueError("audition_note must be a MIDI note between 0 and 127")

        client = get_client()
        capture_fn = None
        # The takes store keeps only its own keys, so provenance is attached to the
        # returned takes afterwards, matched by (label, seed, snapshot_name).
        take_provenance: dict[tuple[str, Any, str], dict[str, Any]] = {}
        pending_wavs: set[Path] = set()
        recording_store = variations.get_takes_store() if audition and output_dir is None else None

        def _take_key(take: dict[str, Any]) -> tuple[str, Any, str]:
            return (str(take.get("label") or ""), take.get("seed"), str(take.get("snapshot_name") or ""))

        if audition:
            def _capture_plugin_take(take: dict[str, Any], *, output_dir: Path | None = None) -> dict[str, Any]:
                from ..live_audio import capture_live

                dest_dir = Path(output_dir) if output_dir is not None else Path(tempfile.gettempdir()) / "fLMCP_takes"
                dest_dir.mkdir(parents=True, exist_ok=True)
                stem = str(take.get("snapshot_name") or take.get("label") or "plugin_take")
                safe = re.sub(r"[^A-Za-z0-9._-]+", "_", stem).strip("_") or "plugin_take"
                wav_path = dest_dir.resolve() / f"{safe}.wav"
                if output_dir is None:
                    # Only claim a new destination, never a backend-supplied path.
                    wav_path.touch(exist_ok=False)
                    pending_wavs.add(wav_path)

                if location == "channel":
                    client.call("channels.triggerNote", index=index, note=int(audition_note), velocity=108)
                    try:
                        cap = capture_live(1.2, output_path=wav_path, strict_fl_only=True)
                    finally:
                        try:
                            client.call("channels.triggerNote", index=index, note=int(audition_note), velocity=0)
                        except Exception:
                            log.debug("Could not send take-capture note-off on channel %s", index, exc_info=True)
                else:
                    was_playing = False
                    try:
                        st = client.call("transport.status")
                        was_playing = bool(isinstance(st, dict) and st.get("is_playing"))
                    except Exception:
                        log.debug("Could not read transport status before mixer take capture", exc_info=True)
                    started = False
                    try:
                        if not was_playing:
                            client.call("transport.start")
                            started = True
                            time.sleep(0.08)
                        cap = capture_live(1.5, output_path=wav_path, strict_fl_only=True)
                    finally:
                        if started:
                            try:
                                client.call("transport.stop")
                            except Exception:
                                log.debug("Could not stop transport after mixer take capture", exc_info=True)

                if cap.get("ok") is False:
                    raise RuntimeError(cap.get("error") or "Take capture failed")
                saved = Path(cap.get("path") or wav_path)
                if saved == wav_path:
                    if not saved.is_file() or not saved.stat().st_size:
                        raise RuntimeError("Take capture produced no recording")
                    _ensure_pcm_wav(saved)
                out_cap: dict[str, Any] = {"ok": True, "path": str(saved)}
                prov = cap.get("capture_provenance")
                if isinstance(prov, dict):
                    out_cap["capture_provenance"] = prov
                    take["capture_provenance"] = prov
                    take_provenance[_take_key(take)] = prov
                return out_cap

            capture_fn = _capture_plugin_take

        try:
            result = variations.generate_plugin_variations(
                call_bridge=client,
                store=recording_store,
                index=index,
                slot=slot,
                location=location,
                count=count,
                amount=amount,
                lock_groups=lock_groups,
                seed_base=seed_base,
                capture_fn=capture_fn,
                output_dir=output_dir,
                dry_run=dry_run,
            )
        finally:
            # Registration can succeed even if building the client response fails.
            if pending_wavs and recording_store is not None:
                pending_wavs.difference_update(recording_store.registered_audio_paths())
            for path in pending_wavs:
                _remove_unused_recording(path)
        if take_provenance:
            for take in result.get("takes") or []:
                if isinstance(take, dict):
                    prov = take_provenance.get(_take_key(take))
                    if prov is not None:
                        take["capture_provenance"] = prov
        if isinstance(result.get("console_takes"), list):
            session_console.record_takes(result["console_takes"])
        return result

    @tools.write("Design Synth Sound Closed-Loop", destructive=True)
    def plugin_design_to_target(
        channel: Annotated[
            int | None,
            Field(description="0-based global Channel Rack index hosting a generator synth (mutually exclusive with `track`)."),
        ] = None,
        track: Annotated[
            int | None,
            Field(description="0-based Mixer track index (0 = Master, 1..N = inserts) hosting an FX plugin; uses `slot` (mutually exclusive with `channel`)."),
        ] = None,
        slot: Annotated[
            int,
            Field(description="0-based Mixer FX slot index when targeting a Mixer `track` (default 0; ignored when targeting `channel`)."),
        ] = 0,
        intent: Annotated[
            str | None,
            Field(description="Named acoustic archetype, EDM preset, or relative intent (`'plucky_lead'`, `'warm_pad'`, `'reese_bass'`, `'reese_mid'`, `'sub_pure'`, `'sub_bass'`, `'bright_lead'`, `'dark_pad'`, `'punchy_bass'`, `'supersaw'`, `'acid_303'`, `'neuro_growl'`, `'wobble_sub'`, `'sub_drop'`, `'chord_stab'`, `'brighter'`, `'darker'`, `'snappier'`, `'wider'`, `'tighter_bass'`, or aliases `'pluck_lead'`, `'supersaw_lead'`, `'neuro_reese'`, `'dark_808'`, `'pluck_arp'`, `'acid'`, `'neuro'`, `'wobble'`)."),
        ] = None,
        reference_path: Annotated[
            str | None,
            Field(description="Optional path to a reference WAV/audio file whose 7-D timbral profile (`centroid_hz`, `attack_ms`, `sub_ratio`, `high_ratio`, `crest_db`, `stereo_width`, `spectral_peakiness`) becomes the optimization target."),
        ] = None,
        target_features: Annotated[
            dict[str, float] | None,
            Field(description="Optional explicit target feature overrides mapping timbral metrics (`centroid_hz`, `attack_ms`, `sub_ratio`, `high_ratio`, `crest_db`, `stereo_width`, `spectral_peakiness`) to numeric goals."),
        ] = None,
        max_iterations: Annotated[
            int,
            Field(description="Maximum closed-loop Apply -> Audition -> Refine iterations when `dry_run=False` (1..16, default 6)."),
        ] = 6,
        lock_groups: Annotated[
            list[str] | None,
            Field(description="Optional semantic control groups or control names to keep untouched (e.g. `['amp_env', 'pitch']`, `['stereo_width']`)."),
        ] = None,
        note: Annotated[
            int,
            Field(description="MIDI note number (0..127, default 48 = C3) triggered on a Channel Rack synth during each live audition pass."),
        ] = 48,
        audition_seconds: Annotated[
            float,
            Field(description="Live loopback audition capture duration in seconds per iteration (0.4..5.0, default 1.0)."),
        ] = 1.0,
        backend: Annotated[
            Literal["auto", "wasapi_process", "wasapi", "coreaudio_tap", "input"],
            Field(description="Live audio capture backend: `'auto'` (Windows WASAPI process/endpoint loopback / macOS CoreAudio Process Tap), `'wasapi_process'`, `'wasapi'`, `'coreaudio_tap'`, or `'input'`."),
        ] = "auto",
        device: Annotated[
            str | None,
            Field(description="Optional loopback/input device name substring (or PID for `'wasapi_process'`)."),
        ] = None,
        dry_run: Annotated[
            bool,
            Field(description="If True (default), preview the planned step without mutating FL Studio (works offline when a named `intent` is given and no live target/bridge is available); set False to optimize live with automatic snapshot rollback."),
        ] = True,
    ) -> dict[str, Any]:
        """Iteratively drive a live synth or FX plugin toward an acoustic target (named intent, reference WAV, or explicit timbral features) using live audio feedback and guaranteed rollback.

        Maps controls via `sound_design.map_plugin_controls` enriched with `plugin_semantics`
        curated VST profiles, resolves the 7-D timbral goal (`centroid_hz`, `attack_ms`,
        `sub_ratio`, `high_ratio`, `crest_db`, `stereo_width`, `spectral_peakiness`), runs physics-guided
        Levenberg-Marquardt + sparse-Broyden convergence (`closed_loop_sound.converge_sound_design`),
        and automatically saves a patch snapshot before mutating with guaranteed rollback to
        the lowest-distance state if any iteration regresses or hits silence. Preview with
        `dry_run=True` first; with a named `intent` and `dry_run=True`, returns an offline 7-D
        acoustic target and sound-design plan even when no channel/track is given or FL Studio is offline.
        """
        from .. import closed_loop_sound, sound_design

        reference_path = _guard_optional_path(reference_path, mode="read", purpose="reference audio")
        if isinstance(max_iterations, bool) or not isinstance(max_iterations, int) or not 1 <= max_iterations <= 16:
            raise ValueError("max_iterations must be an integer between 1 and 16")
        if isinstance(note, bool) or not isinstance(note, int) or not 0 <= note <= 127:
            raise ValueError("note must be a MIDI integer between 0 and 127")
        if (
            isinstance(audition_seconds, bool)
            or not isinstance(audition_seconds, (int, float))
            or not math.isfinite(float(audition_seconds))
            or not 0.4 <= float(audition_seconds) <= 5.0
        ):
            raise ValueError("audition_seconds must be a finite number between 0.4 and 5.0")

        has_target = (channel is not None) or (track is not None)
        can_offline_plan = bool(dry_run) and isinstance(intent, str) and bool(intent.strip())
        if has_target:
            eff_location, eff_index, eff_slot = _resolve_semantic_target(
                channel=channel, track=track, slot=slot,
            )
        elif not can_offline_plan:
            eff_location, eff_index, eff_slot = _resolve_semantic_target(
                channel=channel, track=track, slot=slot,
            )

        # Validate target specification (and extract reference WAV timbre) before touching live FL.
        initial_target = closed_loop_sound.resolve_sound_target(
            intent=intent,
            reference_path=reference_path,
            target_features=target_features,
        )

        if not has_target:
            return _build_offline_design_plan(
                initial_target,
                intent=str(intent),
                channel=channel,
                track=track,
                slot=slot,
                lock_groups=lock_groups,
                offline_reason="no_target_specified",
            )

        try:
            client = get_client()
            is_conn = getattr(client, "is_connected", None)
            if can_offline_plan and callable(is_conn) and not is_conn():
                return _build_offline_design_plan(
                    initial_target,
                    intent=str(intent),
                    channel=channel,
                    track=track,
                    slot=slot,
                    lock_groups=lock_groups,
                    offline_reason="bridge_offline",
                )
            layout = {}
            plugin_name, controls = _build_closed_loop_controls(
                client, location=eff_location, index=eff_index, slot=eff_slot, layout=None if dry_run else layout,
            )
        except Exception as exc:
            if can_offline_plan and _is_bridge_offline_error(exc):
                return _build_offline_design_plan(
                    initial_target,
                    intent=str(intent),
                    channel=channel,
                    track=track,
                    slot=slot,
                    lock_groups=lock_groups,
                    offline_reason="bridge_offline",
                )
            raise

        fx_playhead: dict[str, Any] | None = None
        if eff_location == "mixer":
            fx_playhead = _read_playhead_state(client)

        def _live_audition() -> dict[str, Any]:
            if eff_location == "channel":
                aud = sound_design.audition_channel_sound(
                    client,
                    channel=eff_index,
                    note=note,
                    seconds=audition_seconds,
                    backend=backend,
                    device=device,
                )
            else:
                aud = _audition_mixer_fx_sound(
                    client,
                    seconds=audition_seconds,
                    backend=backend,
                    device=device,
                    track=eff_index,
                    anchor_ticks=(fx_playhead or {}).get("position_ticks"),
                    anchor_bars=(fx_playhead or {}).get("position_bars"),
                )
            if isinstance(aud, dict) and aud.get("path"):
                p = Path(str(aud["path"]))
                if p.is_file():
                    extra: dict[str, Any] = {}
                    if "stereo_width" not in aud:
                        try:
                            extra["stereo_width"] = closed_loop_sound._measure_wav_stereo_width(p)
                        except Exception:
                            extra["stereo_width"] = 0.0
                    if "spectral_peakiness" not in aud:
                        try:
                            extra["spectral_peakiness"] = closed_loop_sound._measure_wav_spectral_peakiness(p)
                        except Exception:
                            extra["spectral_peakiness"] = 0.25
                    if extra:
                        aud = {**aud, **extra}
            return aud

        # Capture baseline once so relative intents anchor to the live patch without double-auditioning.
        baseline_aud = _live_audition()
        resolved_target = initial_target
        if (
            initial_target.get("mode") == "relative"
            and isinstance(baseline_aud, dict)
            and baseline_aud.get("ok") is not False
            and not baseline_aud.get("silent")
        ):
            resolved_target = closed_loop_sound.resolve_sound_target(
                intent=intent,
                reference_path=None,
                target_features=target_features,
                baseline_features=baseline_aud,
            )

        cached_first = [baseline_aud]

        def _audition_fn() -> dict[str, Any]:
            if cached_first:
                return cached_first.pop(0)
            return _live_audition()

        def _readback_fn() -> dict[int, float]:
            values = {}
            sound_design.check_patch_target(client, baseline_patch, **loc, readback=values)
            return values

        backup_name: str | None = None
        baseline_patch = None
        loc = dict(index=eff_index, slot=eff_slot, location=eff_location)
        baseline = {int(spec["idx"]): float(spec["value"]) for spec in controls.values()}
        if not dry_run:
            import secrets

            run_tag = f"{int(time.time())}-{secrets.token_hex(2)}"
            snap = sound_design.save_patch_snapshot(
                client, f"pre-design-{run_tag}", **loc, extra_params=baseline,
                expected_targets=(plugin_name, controls, layout),
            )
            backup_name = snap["name"]
            if snap.get("path"):
                baseline_patch = sound_design.load_patch_snapshot(backup_name)
                baseline = {int(i): float(value) for i, value in baseline_patch["params"].items()}
                for spec in controls.values():
                    spec["value"] = baseline[int(spec["idx"])]
            client.call("project.saveUndo", name=f"fLMCP design {plugin_name}")

        # Support both `sound_design` canonical group names and raw `plugin_semantics` group names in `lock_groups`.
        eff_lock_groups = list(lock_groups) if lock_groups else None
        if eff_lock_groups:
            from .. import plugin_semantics

            norm_locks = {
                re.sub(r"[\s\-]+", "_", str(g).strip().lower()).strip("_")
                for g in eff_lock_groups
                if str(g).strip()
            }
            sem_controls = getattr(plugin_semantics, "SEMANTIC_CONTROLS", {})
            for ctrl_key in controls:
                sem_meta = sem_controls.get(ctrl_key) if isinstance(sem_controls, dict) else None
                if isinstance(sem_meta, dict):
                    raw_sem_g = re.sub(
                        r"[\s\-]+", "_", str(sem_meta.get("group") or "").strip().lower(),
                    ).strip("_")
                    if raw_sem_g and raw_sem_g in norm_locks and ctrl_key not in norm_locks:
                        eff_lock_groups.append(ctrl_key)

        acknowledged = 0
        attempted: set[int] = set()

        def _apply_fn(changes: list[dict[str, Any]], *, restoring=False) -> dict[str, Any]:
            nonlocal acknowledged
            # Auditions may take seconds. Never use an old control index on
            # a different layout, even to roll back a failed iteration.
            sent: set[int] = set()
            try:
                target = None
                if baseline_patch is not None:
                    resetting = {c["param"] for c in changes} if restoring else None
                    target = sound_design.check_patch_target(client, baseline_patch, **loc, resetting=resetting)
                applied = sound_design.apply_param_changes(
                    client, **loc, changes=changes, target=target, dispatched=sent,
                )
            except Exception as exc:
                return {"ok": False, "error": str(exc) or type(exc).__name__, "dispatched_params": sent}
            finally:
                attempted.update(sent)
            receipt = sound_design.write_receipt(applied, len(changes))
            acknowledged += receipt["applied_count"]
            return {**receipt, "applied": applied, "dispatched_params": sent}

        try:
            res = closed_loop_sound.converge_sound_design(
                controls=controls,
                target=resolved_target,
                apply_fn=_apply_fn,
                restore_fn=lambda changes: _apply_fn(changes, restoring=True),
                audition_fn=_audition_fn,
                readback_fn=_readback_fn if baseline_patch is not None else None,
                initial_readback=baseline,
                max_iterations=max_iterations,
                lock_groups=eff_lock_groups,
                dry_run=dry_run,
            )
        except Exception as exc:
            rollback_ok = False
            detail = str(exc)
            if not dry_run and baseline:
                try:
                    changes = [{"param": i, "after": v} for i, v in baseline.items() if i in attempted]
                    reset = _apply_fn(changes, restoring=True) if changes else {"ok": True}
                    if not reset["ok"]:
                        detail += f" Baseline restore failed. {reset['error']}"
                    else:
                        if changes and baseline_patch is not None:
                            closed_loop_sound.verify_restoration(baseline, _readback_fn())
                        rollback_ok = True
                except Exception as rollback:
                    detail += f" Baseline restore failed. {rollback}"
            if backup_name:
                detail += " " + sound_design.patch_progress(backup_name, acknowledged)
            return {
                "ok": False,
                "dry_run": dry_run,
                "plugin": plugin_name,
                "location": eff_location,
                "index": eff_index,
                "slot": eff_slot,
                "channel": eff_index if eff_location == "channel" else None,
                "track": eff_index if eff_location == "mixer" else None,
                "backup_snapshot": backup_name,
                "rolled_back_to_best": rollback_ok,
                "error": detail,
            }

        out: dict[str, Any] = {
            **res,
            "plugin": plugin_name,
            "location": eff_location,
            "index": eff_index,
            "slot": eff_slot,
            "channel": eff_index if eff_location == "channel" else None,
            "track": eff_index if eff_location == "mixer" else None,
            "mapped_controls": len(controls),
            "target": {
                "source": resolved_target["source"],
                "mode": resolved_target["mode"],
                "intent": resolved_target.get("intent"),
                "reference_path": resolved_target.get("reference_path"),
                "features": resolved_target["features"],
            },
        }
        if backup_name is not None:
            out["backup_snapshot"] = backup_name
            if out.get("error") and acknowledged:
                out["error"] += " " + sound_design.patch_progress(backup_name, acknowledged)
        return out
