"""fLMCP Session Console: an MCP Apps (`io.modelcontextprotocol/ui`) view.

`build_console_html()` returns one self-contained HTML page (no CDN, no external
fonts or images) that a host renders in a sandboxed iframe for a tool whose
`_meta` is `console_tool_meta()`. The page talks to the host with JSON-RPC 2.0
over `window.parent.postMessage`:

- it sends `ui/initialize`, then `ui/notifications/initialized`;
- it renders `ui/notifications/tool-result` payloads whose `structuredContent`
  carries `resource_uri == CONSOLE_RESOURCE_URI` (other tools' results are ignored,
  so an unrelated `versions` or `project` key can't overwrite the console);
- its buttons send `tools/call` requests (Refresh, Diff, Rollback, Apply Morph,
  Undo Last Action) and render the replies; a Diff reply fills the read-only diff
  panel under the timeline;
- it reports its height with `ui/notifications/size-changed`.

Initial state is embedded as JSON inside `<script type="application/json">` with
`<`, `>`, `&`, U+2028 and U+2029 escaped, and the script only writes text through
`textContent` and SVG attributes, so project names can't inject markup.

State shape (every key optional)::

    project  {name, bpm, key, scale, path}
    bridge   {connected: bool, status: str}
    versions [{id, label, created, parent, current: bool, ops, ops_summary,
               diff: {added, removed, changed}}]
    energy   {sections: [{name, start_bar, end_bar}], current: [{bar, lufs}],
              reference: [{bar, lufs}], target_lufs, axis_unit: "bar" | "sec"}
    meters   {lufs_integrated, true_peak_db, correlation}
    morph    {from, to, amount, plugin, index, slot, location}   amount 0..1
    journal  [{id, time, tool, summary, ok}]
    ab_audio {label, before_uri, after_uri, before_name, after_name, before_seconds,
              after_seconds, before_lufs, after_lufs, before_tp_db, after_tp_db,
              lufs_delta, tp_delta}            URIs are `data:audio/...` or `blob:`
    takes    [{take_id, label, kind, pattern_index, snapshot_name, summary, audio_uri,
              status: "pending" | "kept" | "discarded"}]
    jobs     [{job_id, kind, label, status, progress, message}]   progress 0..1 (or 0..100)
    tools    {refresh, diff, rollback, morph, checkpoint_rollback,
              take_keep, take_discard, job_cancel}   tool names to call
    tool_actions {kind: router action}      for compact routers (`fl_project`…)
    mixer_tracks       [{index, name, volume_db, pan, is_muted, is_solo, color}], at most 17
    mixer_tracks_total int, the real track count when `mixer_tracks` was capped (badge "17 of N")

Since Session Console 2.0 the page has an A/B audition card (Play A, Play B, Toggle A↔B at the
same playback position, LUFS/true-peak delta badges, `a`/`b` keys), a Takes panel
(inline preview, Keep, two-click Discard), a background-jobs strip with progress
and Cancel, and a diff panel that understands the musical diff of
`flp_writer.diff_flp` (`byte_identical`, `musically_identical`, pattern notes, FX
slots, automation envelopes, time signature). The page's CSP allows
`media-src data: blob:` so inline WAV previews play inside the sandboxed iframe.

Live telemetry: analysis tools call `record_sections()` / `record_meters()` (and
`record_ab_audio()` / `record_takes()`) and the console state tool merges
`latest_telemetry()`, so the energy chart, the three gauges, the A/B card and the
takes show the most recent data recorded by this server process.
"""

from __future__ import annotations

import base64
import copy
import functools
import importlib.resources
import io
import json
import logging
import math
import re
import threading
import time
import wave
from pathlib import Path
from typing import Any

from . import state_store

log = logging.getLogger(__name__)

TELEMETRY_STATE_NAMESPACE = "console_telemetry"
# Cap per-side persisted inline audio URIs (~450 KB WAV base64-encoded is ~600 KB chars)
# so cross-process `console_telemetry.json` stays compact and quick to load.
MAX_PERSISTED_AB_URI_CHARS = 640_000
MAX_PERSISTED_ENERGY_POINTS = 512

CONSOLE_RESOURCE_URI = "ui://flmcp/session-console"
CONSOLE_MIME_TYPE = "text/html;profile=mcp-app"
CONSOLE_MIME_TYPE_FALLBACK = "text/html"
CONSOLE_MIME_TYPES = (CONSOLE_MIME_TYPE, CONSOLE_MIME_TYPE_FALLBACK)
MCP_APPS_PROTOCOL_VERSION = "2026-01-26"

# Nothing leaves the page: no network, no external scripts, styles, fonts or images.
# Inline `data:`/`blob:` media is allowed so A/B and take previews play in the iframe.
CONSOLE_CSP = (
    "default-src 'none'; style-src 'unsafe-inline'; script-src 'unsafe-inline'; "
    "img-src data:; media-src data: blob:"
)
CONSOLE_CSP_META = f'<meta http-equiv="Content-Security-Policy" content="{CONSOLE_CSP}">'
# Standalone loopback browser mode (`flmcp console`): adds `connect-src 'self'` so the
# page can talk to its own local `/api/state` and `/api/action` endpoints only.
# Keep `<meta>` free of `frame-ancestors` (ignored in meta tags per CSP spec); the HTTP
# response header uses `CONSOLE_STANDALONE_HTTP_CSP` below.
CONSOLE_STANDALONE_CSP = (
    "default-src 'none'; style-src 'unsafe-inline'; script-src 'unsafe-inline'; "
    "media-src data: blob:; img-src data:; connect-src 'self';"
)
CONSOLE_STANDALONE_CSP_META = (
    f'<meta http-equiv="Content-Security-Policy" content="{CONSOLE_STANDALONE_CSP}">'
)
CONSOLE_STANDALONE_HTTP_CSP = (
    f"{CONSOLE_STANDALONE_CSP} frame-ancestors 'none'; base-uri 'none'; form-action 'none';"
)
# `_meta` of the `ui://` resource: no connect or resource domains at all.
CONSOLE_RESOURCE_META: dict[str, Any] = {
    "ui": {"prefersBorder": True, "csp": {"connectDomains": [], "resourceDomains": []}},
}

DEFAULT_TOOLS: dict[str, str] = {
    "refresh": "fl_session_console",
    "diff": "project_version_diff",
    "rollback": "project_version_rollback",
    "morph": "plugin_patch_morph",
    "checkpoint_rollback": "fl_rollback",
}

# Session Console 2.0 buttons. Kept apart from `DEFAULT_TOOLS` (whose shape callers
# and tests rely on): the page falls back to these when `state.tools` lacks a kind,
# and `state.tools` / `state.tool_actions` still override them.
V2_DEFAULT_TOOLS: dict[str, str] = {
    "take_keep": "fl_take_keep",
    "take_discard": "fl_take_discard",
    "job_cancel": "fl_job_cancel",
}
ALL_DEFAULT_TOOLS: dict[str, str] = {**DEFAULT_TOOLS, **V2_DEFAULT_TOOLS}
# Live-sync handoff buttons. Kept apart from `DEFAULT_TOOLS` and `V2_DEFAULT_TOOLS`
# (whose exact shapes existing v1/v2 tests rely on): `build_console_html()` injects
# this dict as `__SYNC_TOOLS__`, and `session_console.js` falls back to it when
# `state.tools` omits `sync_reload` / `sync_mark_reloaded`.
SYNC_DEFAULT_TOOLS: dict[str, str] = {
    "sync_reload": "project_sync_handoff",
    "sync_mark_reloaded": "project_sync_handoff",
}
# Live transport & save buttons in the Live Transport Strip. Kept separate from
# `DEFAULT_TOOLS` / `V2_DEFAULT_TOOLS` / `ALL_DEFAULT_TOOLS` to preserve exact
# v1/v2 tool-dict contracts.
TRANSPORT_DEFAULT_TOOLS: dict[str, str] = {
    "transport_play": "transport_play",
    "transport_stop": "transport_stop",
    "project_save": "project_save",
}

# Media the page will load: inline data only (the CSP blocks anything else anyway).
AUDIO_URI_PREFIXES = ("data:audio/", "blob:")
_DATA_AUDIO_URI_RE = re.compile(
    r"^data:audio/[a-z0-9.+-]+;base64,(?=\s*[A-Za-z0-9+/=])[A-Za-z0-9+/=\s]+$",
    re.IGNORECASE,
)
_BLOB_URI_RE = re.compile(r"^blob:\S+$")
_HEX_COLOR_RE = re.compile(r"^#[0-9a-fA-F]{6}$")
MAX_TAKES = 48
TAKE_STATUSES = ("pending", "kept", "discarded")

STUDIO_BAND_KEYS: tuple[str, ...] = (
    "sub",
    "low_bass",
    "upper_bass",
    "low_mid",
    "mid",
    "presence",
    "air",
)
STUDIO_BAND_LABELS: dict[str, str] = {
    "sub": "Sub",
    "low_bass": "Low Bass",
    "upper_bass": "Upper Bass",
    "low_mid": "Low Mid",
    "mid": "Mid",
    "presence": "Presence",
    "air": "Air",
}
DELIVERY_PLATFORM_KEYS: tuple[str, ...] = (
    "spotify",
    "apple_music",
    "youtube",
    "tidal",
    "soundcloud",
    "club",
)
DELIVERY_PLATFORM_DEFAULTS: dict[str, dict[str, Any]] = {
    "spotify": {"label": "Spotify", "target_lufs": -14.0, "max_true_peak_dbtp": -1.0},
    "apple_music": {"label": "Apple Music", "target_lufs": -16.0, "max_true_peak_dbtp": -1.0},
    "youtube": {"label": "YouTube", "target_lufs": -14.0, "max_true_peak_dbtp": -1.0},
    "tidal": {"label": "Tidal", "target_lufs": -14.0, "max_true_peak_dbtp": -1.0},
    "soundcloud": {"label": "SoundCloud", "target_lufs": -14.0, "max_true_peak_dbtp": -1.0},
    "club": {"label": "Club", "target_lufs": -8.0, "max_true_peak_dbtp": -0.5},
}
_DELIVERY_PLATFORM_ALIASES: dict[str, str] = {
    "spotify": "spotify",
    "apple_music": "apple_music",
    "apple": "apple_music",
    "youtube": "youtube",
    "tidal": "tidal",
    "tidal_amazon": "tidal",
    "soundcloud": "soundcloud",
    "club": "club",
    "club_dj": "club",
}
_HEALTH_STATUSES = frozenset({"pass", "warn", "fail", "skipped"})
_DELIVERY_STATUSES = frozenset({"pass", "warn", "fail"})
MAX_MIXER_TRACKS = 17  # Master + up to 16 active/named inserts
MAX_REF_MATCH_ACTIONS = 5
MAX_HEALTH_CHECKS = 12


def _bounded_str(value: Any, *, max_len: int = 160) -> str | None:
    """Return a clean, control-char-free string capped at `max_len` chars, or None."""
    if value is None or isinstance(value, bool):
        return None
    text = str(value).replace("\x00", "")
    text = "".join(ch if ord(ch) >= 0x20 else " " for ch in text).strip()
    if not text:
        return None
    if len(text) > max_len:
        text = text[: max_len - 1].rstrip() + "…"
    return text


def _clamped_fnum(
    value: Any,
    lo: float,
    hi: float,
    ndigits: int = 2,
) -> float | None:
    """Return a finite float clamped to `[lo, hi]` and rounded, or None."""
    val = _fnum(value)
    if val is None:
        return None
    clamped = round(max(lo, min(hi, val)), ndigits)
    return 0.0 if clamped == 0.0 else clamped


def _basename_bounded(value: Any, *, max_len: int = 120) -> str | None:
    raw = _bounded_str(value, max_len=512)
    if not raw:
        return None
    # Handle both Windows and POSIX separators safely without filesystem I/O.
    part = raw.replace("\\", "/").rstrip("/").rsplit("/", 1)[-1]
    return _bounded_str(part or raw, max_len=max_len)


def _sanitize_reference_match(raw: Any) -> dict[str, Any] | None:
    """Sanitize and bound a 7-band reference mix match report for console state/persistence."""
    if not isinstance(raw, dict):
        return None
    deltas = raw.get("deltas") if isinstance(raw.get("deltas"), dict) else {}
    raw_bands = deltas.get("bands") if isinstance(deltas.get("bands"), (dict, list)) else raw.get("bands")

    band_map: dict[str, dict[str, Any]] = {}
    if isinstance(raw_bands, dict):
        for k, v in raw_bands.items():
            key = str(k).strip().lower()
            if key in STUDIO_BAND_LABELS and isinstance(v, dict):
                band_map[key] = v
    elif isinstance(raw_bands, list):
        for item in raw_bands:
            if not isinstance(item, dict):
                continue
            key = str(item.get("key") or item.get("name") or "").strip().lower()
            if key in STUDIO_BAND_LABELS:
                band_map[key] = item

    bands_out: list[dict[str, Any]] = []
    has_band_data = False
    for key in STUDIO_BAND_KEYS:
        src = band_map.get(key)
        if not isinstance(src, dict):
            continue
        m_rel = _clamped_fnum(src.get("mix_relative_db"), -120.0, 24.0, 2)
        r_rel = _clamped_fnum(src.get("reference_relative_db"), -120.0, 24.0, 2)
        delta_val = _clamped_fnum(src.get("tonal_delta_db", src.get("delta_db")), -96.0, 96.0, 2)
        if delta_val is None and m_rel is not None and r_rel is not None:
            delta_val = _clamped_fnum(m_rel - r_rel, -96.0, 96.0, 2)
        m_w = _clamped_fnum(src.get("mix_stereo_width", src.get("stereo_width")), 0.0, 1.0, 3)
        r_w = _clamped_fnum(src.get("reference_stereo_width"), 0.0, 1.0, 3)
        w_delta = _clamped_fnum(src.get("stereo_width_delta"), -1.0, 1.0, 3)
        if w_delta is None and m_w is not None and r_w is not None:
            w_delta = _clamped_fnum(m_w - r_w, -1.0, 1.0, 3)
        if any(v is not None for v in (m_rel, r_rel, delta_val, m_w)):
            has_band_data = True
        bands_out.append({
            "key": key,
            "label": STUDIO_BAND_LABELS[key],
            "mix_relative_db": m_rel,
            "reference_relative_db": r_rel,
            "tonal_delta_db": delta_val,
            "mix_stereo_width": m_w,
            "reference_stereo_width": r_w,
            "stereo_width_delta": w_delta,
            "active": bool(src.get("active", True)),
        })

    match_score = _clamped_fnum(raw.get("match_score"), 0.0, 100.0, 1)
    if not has_band_data and match_score is None:
        return None

    sub_scores_out: dict[str, float] = {}
    raw_sub = raw.get("sub_scores")
    if isinstance(raw_sub, dict):
        for sk in ("tonal", "stereo", "dynamics", "loudness", "mono_safety"):
            sv = _clamped_fnum(raw_sub.get(sk), 0.0, 100.0, 1)
            if sv is not None:
                sub_scores_out[sk] = sv

    actions_out: list[dict[str, Any]] = []
    raw_actions = raw.get("actions")
    if isinstance(raw_actions, list):
        for act in raw_actions:
            if len(actions_out) >= MAX_REF_MATCH_ACTIONS:
                break
            if isinstance(act, str):
                s = _bounded_str(act, max_len=220)
                if s:
                    actions_out.append({"summary": s})
                continue
            if not isinstance(act, dict):
                continue
            summary = _bounded_str(act.get("summary"), max_len=220)
            move = _bounded_str(act.get("recommended_move"), max_len=240)
            if not summary and not move:
                continue
            item: dict[str, Any] = {}
            cat = _bounded_str(act.get("category"), max_len=32)
            if cat:
                item["category"] = cat
            prio = act.get("priority")
            if isinstance(prio, int) and not isinstance(prio, bool):
                item["priority"] = max(1, min(5, prio))
            band = _bounded_str(act.get("band"), max_len=32)
            if band:
                item["band"] = band
            delta_v = _clamped_fnum(act.get("delta"), -96.0, 96.0, 2)
            if delta_v is not None:
                item["delta"] = delta_v
            if summary:
                item["summary"] = summary
            if move:
                item["recommended_move"] = move
            actions_out.append(item)

    ref_name = (
        _bounded_str(raw.get("reference_name"), max_len=120)
        or _basename_bounded(raw.get("reference_path"), max_len=120)
    )
    mix_name = (
        _bounded_str(raw.get("mix_name"), max_len=120)
        or _basename_bounded(raw.get("flp_path") or raw.get("mix_path"), max_len=120)
    )
    mono_safe = deltas.get("low_end_mono_safe")
    if not isinstance(mono_safe, bool):
        mono_safe = raw.get("low_end_mono_safe") if isinstance(raw.get("low_end_mono_safe"), bool) else None

    out: dict[str, Any] = {
        "match_score": match_score,
        "platform": _bounded_str(raw.get("platform"), max_len=32) or "spotify",
        "reference_name": ref_name,
        "bands": bands_out,
        "actions": actions_out,
        "updated_at": _fnum(raw.get("updated_at")),
    }
    if mix_name:
        out["mix_name"] = mix_name
    if sub_scores_out:
        out["sub_scores"] = sub_scores_out
    if mono_safe is not None:
        out["low_end_mono_safe"] = mono_safe
    return out


def _sanitize_delivery_compliance(raw: Any) -> dict[str, Any] | None:
    """Sanitize and bound a 6-platform BS.1770 delivery compliance report for console state/persistence."""
    if not isinstance(raw, dict):
        return None
    nested_comp = raw.get("delivery_compliance") if isinstance(raw.get("delivery_compliance"), dict) else None
    metrics_src = raw.get("audio_metrics") if isinstance(raw.get("audio_metrics"), dict) else {}
    comp_src = nested_comp if nested_comp is not None else raw

    raw_platforms = comp_src.get("platforms")
    if not isinstance(raw_platforms, dict):
        raw_platforms = raw.get("platforms") if isinstance(raw.get("platforms"), dict) else {}

    platforms_out: dict[str, dict[str, Any]] = {}

    def _norm_plat_entry(canon_key: str, entry: dict[str, Any]) -> dict[str, Any]:
        defaults = DELIVERY_PLATFORM_DEFAULTS[canon_key]
        raw_status = str(entry.get("status") or "").strip().lower()
        status = raw_status if raw_status in _DELIVERY_STATUSES else "warn"
        notes: list[str] = []
        raw_notes = entry.get("notes")
        if isinstance(raw_notes, str):
            raw_notes = [raw_notes]
        elif not isinstance(raw_notes, list):
            single_note = entry.get("note")
            raw_notes = [single_note] if isinstance(single_note, str) else []
        for note in raw_notes:
            cleaned = _bounded_str(note, max_len=180)
            if cleaned:
                notes.append(cleaned)
            if len(notes) >= 3:
                break
        tgt_lufs = _clamped_fnum(entry.get("target_lufs"), -60.0, 0.0, 1)
        max_tp = _clamped_fnum(entry.get("max_true_peak_dbtp"), -12.0, 0.0, 1)
        out_entry: dict[str, Any] = {
            "label": defaults["label"],
            "status": status,
            "target_lufs": tgt_lufs if tgt_lufs is not None else defaults["target_lufs"],
            "max_true_peak_dbtp": max_tp if max_tp is not None else defaults["max_true_peak_dbtp"],
            "loudness_penalty_db": _clamped_fnum(entry.get("loudness_penalty_db"), -48.0, 48.0, 2),
            "lufs_delta_db": _clamped_fnum(entry.get("lufs_delta_db"), -48.0, 48.0, 2),
            "true_peak_ok": bool(entry.get("true_peak_ok", status == "pass")),
            "notes": notes,
        }
        return out_entry

    for raw_k, raw_v in raw_platforms.items():
        if not isinstance(raw_v, dict):
            continue
        canon = _DELIVERY_PLATFORM_ALIASES.get(str(raw_k).strip().lower())
        if canon is None:
            continue
        # Prefer exact canonical key over alias if both appear.
        if canon not in platforms_out or str(raw_k).strip().lower() == canon:
            platforms_out[canon] = _norm_plat_entry(canon, raw_v)

    # Full loudness/delivery reports share Spotify's -14 LUFS / -1.0 dBTP spec for Tidal & SoundCloud.
    if {"spotify", "apple_music", "youtube"}.issubset(platforms_out.keys()):
        for missing_stream in ("tidal", "soundcloud"):
            if missing_stream not in platforms_out:
                derived = copy.deepcopy(platforms_out["spotify"])
                derived["label"] = DELIVERY_PLATFORM_DEFAULTS[missing_stream]["label"]
                platforms_out[missing_stream] = derived

    ordered_platforms = {k: platforms_out[k] for k in DELIVERY_PLATFORM_KEYS if k in platforms_out}

    def _pick_metric(*keys: str, lo: float, hi: float, ndigits: int = 2) -> float | None:
        for src in (raw, comp_src, metrics_src):
            if not isinstance(src, dict):
                continue
            for k in keys:
                val = _clamped_fnum(src.get(k), lo, hi, ndigits)
                if val is not None:
                    return val
        return None

    integrated_lufs = _pick_metric("integrated_lufs", "lufs_integrated", lo=-120.0, hi=24.0, ndigits=2)
    true_peak_dbtp = _pick_metric("true_peak_dbtp", "true_peak_db", lo=-120.0, hi=24.0, ndigits=2)
    mono_loss_db = _pick_metric("mono_loss_db", "low_end_mono_loss_db", lo=-60.0, hi=0.0, ndigits=2)
    low_end_mono_loss_db = _pick_metric("low_end_mono_loss_db", lo=-60.0, hi=0.0, ndigits=2)
    dc_offset = _pick_metric("dc_offset", lo=-1.0, hi=1.0, ndigits=5)

    if not ordered_platforms and all(
        v is None for v in (integrated_lufs, true_peak_dbtp, mono_loss_db, dc_offset)
    ):
        return None

    issues_out: list[str] = []
    raw_issues = comp_src.get("issues") if isinstance(comp_src.get("issues"), list) else raw.get("issues")
    if isinstance(raw_issues, list):
        for issue in raw_issues:
            cleaned = _bounded_str(issue, max_len=200)
            if cleaned:
                issues_out.append(cleaned)
            if len(issues_out) >= 6:
                break

    source = (
        _bounded_str(raw.get("source"), max_len=120)
        or _basename_bounded(raw.get("master_wav") or raw.get("flp_path") or raw.get("audio_path"), max_len=120)
        or "Master"
    )
    out: dict[str, Any] = {
        "source": source,
        "integrated_lufs": integrated_lufs,
        "true_peak_dbtp": true_peak_dbtp,
        "mono_loss_db": mono_loss_db,
        "dc_offset": dc_offset,
        "platforms": ordered_platforms,
        "issues": issues_out,
        "updated_at": _fnum(raw.get("updated_at")),
    }
    if low_end_mono_loss_db is not None:
        out["low_end_mono_loss_db"] = low_end_mono_loss_db
    target_plat = _bounded_str(comp_src.get("target_platform") or raw.get("platform"), max_len=32)
    if target_plat:
        out["target_platform"] = target_plat
    return out


def _count_mixer_tracks(raw: Any) -> int:
    """How many distinct, valid mixer tracks `raw` holds before the display cap."""
    if not isinstance(raw, (list, tuple)):
        return 0
    seen: set[int] = set()
    for item in raw:
        idx = item.get("index") if isinstance(item, dict) else None
        if not isinstance(idx, bool) and isinstance(idx, int) and 0 <= idx <= 500:
            seen.add(idx)
    return len(seen)


def _sanitize_mixer_tracks(raw: Any) -> list[dict[str, Any]]:
    """Sanitize live FL Studio mixer tracks (Master + up to 16 active/named inserts)."""
    if not isinstance(raw, (list, tuple)):
        return []
    seen: set[int] = set()
    tracks: list[dict[str, Any]] = []
    for item in raw:
        if not isinstance(item, dict):
            continue
        idx = item.get("index")
        if isinstance(idx, bool) or not isinstance(idx, int) or not (0 <= idx <= 500):
            continue
        if idx in seen:
            continue
        seen.add(idx)
        default_name = "Master" if idx == 0 else f"Insert {idx}"
        name = _bounded_str(item.get("name"), max_len=64) or default_name
        raw_color = item.get("color")
        color = raw_color if isinstance(raw_color, str) and _HEX_COLOR_RE.fullmatch(raw_color) else "#636C71"
        vol_db = _clamped_fnum(item.get("volume_db"), -60.0, 5.6, 2)
        vol_norm = _clamped_fnum(item.get("volume"), 0.0, 1.0, 4)
        pan = _clamped_fnum(item.get("pan"), -1.0, 1.0, 3)
        tracks.append({
            "index": idx,
            "name": name,
            "volume": vol_norm,
            "volume_db": vol_db,
            "pan": pan,
            "is_muted": bool(item.get("is_muted", item.get("muted", False))),
            "is_solo": bool(item.get("is_solo", item.get("solo", False))),
            "color": color,
        })
    tracks.sort(key=lambda t: (t["index"] != 0, t["index"]))
    return tracks[:MAX_MIXER_TRACKS]


def _sanitize_health(raw: Any) -> dict[str, Any] | None:
    """Sanitize studio setup & health checklist payload for console state/HTML."""
    if not isinstance(raw, dict):
        return None
    checks_out: list[dict[str, Any]] = []
    raw_checks = raw.get("checks")
    if isinstance(raw_checks, list):
        for chk in raw_checks:
            if len(checks_out) >= MAX_HEALTH_CHECKS:
                break
            if not isinstance(chk, dict):
                continue
            cid = _bounded_str(chk.get("id") or chk.get("step"), max_len=48)
            label = _bounded_str(chk.get("label") or chk.get("step") or cid, max_len=80)
            if not label:
                continue
            raw_st = str(chk.get("status") or chk.get("state") or "warn").strip().lower()
            if raw_st == "ok":
                raw_st = "pass"
            elif raw_st in ("error", "err"):
                raw_st = "fail"
            status = raw_st if raw_st in _HEALTH_STATUSES else "warn"
            entry: dict[str, Any] = {
                "id": cid or label.lower().replace(" ", "_"),
                "label": label,
                "status": status,
                "summary": _bounded_str(
                    chk.get("summary") or chk.get("detail") or chk.get("message"),
                    max_len=200,
                ) or "",
            }
            hint = _bounded_str(chk.get("hint"), max_len=240)
            if hint:
                entry["hint"] = hint
            checks_out.append(entry)

    dialogs_out: list[str] = []
    raw_dialogs = raw.get("open_dialogs")
    if isinstance(raw_dialogs, list):
        for dlg in raw_dialogs:
            cleaned = _bounded_str(dlg, max_len=80)
            if cleaned:
                dialogs_out.append(cleaned)
            if len(dialogs_out) >= 8:
                break

    if checks_out:
        issue_count = sum(1 for c in checks_out if c["status"] == "fail")
        warn_count = sum(1 for c in checks_out if c["status"] == "warn")
        ok = issue_count == 0
    else:
        raw_issues = raw.get("issue_count")
        raw_warns = raw.get("warn_count")
        issue_count = raw_issues if (isinstance(raw_issues, int) and not isinstance(raw_issues, bool) and raw_issues >= 0) else 0
        warn_count = raw_warns if (isinstance(raw_warns, int) and not isinstance(raw_warns, bool) and raw_warns >= 0) else 0
        ok = bool(raw.get("ok", issue_count == 0))

    raw_pm = raw.get("patch_mine_count")
    pm_count = raw_pm if (isinstance(raw_pm, int) and not isinstance(raw_pm, bool) and raw_pm >= 0) else None
    raw_api = raw.get("api_version")
    api_ver: int | str | None = (
        raw_api if (isinstance(raw_api, int) and not isinstance(raw_api, bool))
        else _bounded_str(raw_api, max_len=24)
    )
    return {
        "ok": ok,
        "issue_count": issue_count,
        "warn_count": warn_count,
        "bridge_online": bool(raw.get("bridge_online", False)),
        "fl_version": _bounded_str(raw.get("fl_version"), max_len=48),
        "api_version": api_ver,
        "midi_port": _bounded_str(raw.get("midi_port"), max_len=64),
        "capture_backend": _bounded_str(raw.get("capture_backend"), max_len=64),
        "patch_mine_count": pm_count,
        "welcome_modal_open": bool(raw.get("welcome_modal_open", False)),
        "open_dialogs": dialogs_out,
        "checks": checks_out,
        "checked_at": _fnum(raw.get("checked_at")),
        "source": _bounded_str(raw.get("source"), max_len=32) or "cached",
    }


def _ab_audio_uri(uri: Any) -> str | None:
    """Validate an inline `data:audio/...;base64,...` or non-empty `blob:` URI."""
    if not isinstance(uri, str):
        return None
    if _DATA_AUDIO_URI_RE.match(uri) or _BLOB_URI_RE.match(uri):
        return uri
    return None

_JSON_ESCAPES = {
    "<": "\\u003c",
    ">": "\\u003e",
    "&": "\\u0026",
    " ": "\\u2028",
    " ": "\\u2029",
}


def script_safe_json(value: Any) -> str:
    """JSON that is safe inside any `<script>` element (no `</script>`, `<!--` or line separators)."""
    text = json.dumps(value, ensure_ascii=False, default=str, allow_nan=False, separators=(",", ":"))
    return "".join(_JSON_ESCAPES.get(ch, ch) for ch in text)


def _sanitize_sync_state(sync_info: Any) -> dict[str, Any] | None:
    """Validate and copy a Live <-> Offline sync status dict for the Session Console."""
    if sync_info is None:
        return None
    if not isinstance(sync_info, dict):
        raise ValueError("sync_info must be a dict or None")
    cleaned = json.loads(json.dumps(sync_info, default=str, allow_nan=False))
    raw_state = cleaned.get("state")
    if not isinstance(raw_state, str) or not raw_state.strip():
        return None
    cleaned["state"] = raw_state.strip().lower()
    if "reload_guidance" in cleaned and cleaned["reload_guidance"] is not None and not isinstance(
        cleaned["reload_guidance"], dict
    ):
        cleaned["reload_guidance"] = None
    return cleaned


def _sanitize_state(initial_state: dict[str, Any] | None) -> dict[str, Any]:
    explicit_sync = isinstance(initial_state, dict) and "sync" in initial_state
    if initial_state is None:
        state: dict[str, Any] = {}
    elif isinstance(initial_state, dict):
        # Pre-sanitize Session Console 4.0 rich payloads (finite floats, bounded strings/lists)
        # before strict allow_nan=False round-trip so NaN/Inf in these fields never crashes HTML build.
        prepped = dict(initial_state)
        for key, sanitizer in (
            ("reference_match", _sanitize_reference_match),
            ("delivery_compliance", _sanitize_delivery_compliance),
            ("health", _sanitize_health),
        ):
            if key in prepped:
                cleaned_val = sanitizer(prepped[key])
                if cleaned_val is None:
                    prepped.pop(key, None)
                else:
                    prepped[key] = cleaned_val
        if "mixer_tracks" in prepped:
            total = _count_mixer_tracks(prepped["mixer_tracks"])
            prepped["mixer_tracks"] = _sanitize_mixer_tracks(prepped["mixer_tracks"])
            # The panel shows "17 of N" only when the cap hid some tracks.
            if total > len(prepped["mixer_tracks"]):
                prepped["mixer_tracks_total"] = total
            else:
                prepped.pop("mixer_tracks_total", None)
        # Round-trip through JSON so NaN/inf and odd types fail here, not in the browser.
        state = json.loads(json.dumps(prepped, default=str, allow_nan=False))
    else:
        raise ValueError("initial_state must be a dict or None")
    tools = dict(DEFAULT_TOOLS)
    custom = state.get("tools")
    if isinstance(custom, dict):
        tools.update({str(k): str(v) for k, v in custom.items() if isinstance(v, str) and v})
    state["tools"] = tools
    ab_audio = state.get("ab_audio")
    if isinstance(ab_audio, dict):
        for side_key in ("before_uri", "after_uri"):
            if side_key in ab_audio:
                ab_audio[side_key] = _ab_audio_uri(ab_audio[side_key])
    takes = state.get("takes")
    if isinstance(takes, list):
        for item in takes:
            if isinstance(item, dict) and "audio_uri" in item:
                valid = _ab_audio_uri(item["audio_uri"])
                if valid is None:
                    item.pop("audio_uri", None)
                else:
                    item["audio_uri"] = valid
    if explicit_sync:
        sanitized_sync = _sanitize_sync_state(state.get("sync"))
        if sanitized_sync is None:
            state.pop("sync", None)
        else:
            state["sync"] = sanitized_sync
    else:
        cached_sync = get_sync_state()
        if cached_sync is not None:
            state["sync"] = cached_sync
    return state


def console_state(initial_state: dict[str, Any] | None = None) -> dict[str, Any]:
    """Return sanitized Session Console state, including cached `_SYNC_STATE` when present."""
    return _sanitize_state(initial_state)


def build_console_state(
    initial_state: dict[str, Any] | None = None,
    *,
    include_telemetry: bool = True,
) -> dict[str, Any]:
    """Build sanitized Session Console state merged with live/persisted cross-process telemetry."""
    state = _sanitize_state(initial_state)
    if not include_telemetry:
        return state
    telemetry = get_telemetry()
    for key in ("energy", "meters", "ab_audio", "takes", "reference_match", "delivery_compliance"):
        if key not in state and telemetry.get(key) is not None:
            state[key] = telemetry[key]
    if "sync" not in state and telemetry.get("sync") is not None:
        state["sync"] = telemetry["sync"]
    return state


# ---------------------------------------------------------------------------
# Live telemetry cache (in-process + optional cross-process state_store sync)
# ---------------------------------------------------------------------------

_TELEMETRY_LOCK = threading.Lock()
_TELEMETRY: dict[str, Any] = {}
_TELEMETRY_TS: dict[str, float] = {}
_SYNC_STATE: dict[str, Any] | None = None


def _telemetry_persistence_enabled() -> bool:
    """True when durable cross-process state persistence is active (never writes when FLMCP_PERSIST_STATE=0)."""
    return bool(state_store.env_requests_persistence())


def _cap_persisted_ab_audio(ab: dict[str, Any]) -> dict[str, Any]:
    """Copy `ab_audio` for disk persistence, validating and capping inline data URIs."""
    out: dict[str, Any] = {}
    for key, val in ab.items():
        if key in ("before_uri", "after_uri"):
            valid = _ab_audio_uri(val)
            if valid is not None and len(valid) <= MAX_PERSISTED_AB_URI_CHARS:
                out[key] = valid
            else:
                out[key] = None
                if valid is not None:
                    side = "before" if key == "before_uri" else "after"
                    out[f"{side}_preview_omitted"] = True
        else:
            out[key] = copy.deepcopy(val)
    return out


def _cap_persisted_energy(energy: dict[str, Any]) -> dict[str, Any]:
    """Copy an energy curve dict for disk persistence with bounded point lists."""
    out = copy.deepcopy(energy)
    for list_key in ("sections", "current", "reference"):
        items = out.get(list_key)
        if isinstance(items, list) and len(items) > MAX_PERSISTED_ENERGY_POINTS:
            out[list_key] = items[:MAX_PERSISTED_ENERGY_POINTS]
    return out


def _persist_telemetry_fields(updates: dict[str, Any], ts: float) -> None:
    """Atomically merge lightweight console telemetry fields into `console_telemetry` state."""
    if not updates or not _telemetry_persistence_enabled():
        return
    sanitized: dict[str, Any] = {}
    for key, val in updates.items():
        if key == "ab_audio" and isinstance(val, dict):
            sanitized[key] = _cap_persisted_ab_audio(val)
        elif key == "energy" and isinstance(val, dict):
            sanitized[key] = _cap_persisted_energy(val)
        elif key == "reference_match":
            cleaned_rm = _sanitize_reference_match(val)
            if cleaned_rm is not None:
                sanitized[key] = cleaned_rm
        elif key == "delivery_compliance":
            cleaned_dc = _sanitize_delivery_compliance(val)
            if cleaned_dc is not None:
                sanitized[key] = cleaned_dc
        else:
            sanitized[key] = copy.deepcopy(val)

    def _apply(existing: dict[str, Any] | None) -> dict[str, Any]:
        doc = copy.deepcopy(existing) if isinstance(existing, dict) else {}
        field_ts = dict(doc.get("field_updated_at")) if isinstance(doc.get("field_updated_at"), dict) else {}
        for k, v in sanitized.items():
            if (_fnum(field_ts.get(k)) or 0.0) > ts:
                continue
            doc[k] = v
            field_ts[k] = ts
        doc["field_updated_at"] = field_ts
        prev_ts = _fnum(doc.get("updated_at")) or 0.0
        doc["updated_at"] = max(prev_ts, ts)
        return doc

    state_store.update_state(TELEMETRY_STATE_NAMESPACE, _apply)


def _load_persisted_telemetry() -> dict[str, Any] | None:
    """Read-only load of cross-process `console_telemetry` from state_store, or None."""
    if not _telemetry_persistence_enabled():
        return None
    raw = state_store.load_state(TELEMETRY_STATE_NAMESPACE)
    return raw if isinstance(raw, dict) else None


def _sanitize_persisted_meters(raw: Any) -> dict[str, Any] | None:
    if not isinstance(raw, dict):
        return None
    meters: dict[str, Any] = {
        "lufs_integrated": _fnum(raw.get("lufs_integrated")),
        "true_peak_db": _fnum(raw.get("true_peak_db")),
        "correlation": _fnum(raw.get("correlation")),
    }
    for extra in ("peak_l", "peak_r", "short_term_lufs"):
        val = _fnum(raw.get(extra))
        if val is not None:
            meters[extra] = val
    if all(v is None for v in meters.values()):
        return None
    return meters


def _sanitize_persisted_ab(raw: Any) -> dict[str, Any] | None:
    if not isinstance(raw, dict):
        return None
    out = copy.deepcopy(raw)
    for side_key in ("before_uri", "after_uri"):
        if side_key in out:
            valid = _ab_audio_uri(out[side_key])
            if valid is not None and len(valid) <= MAX_PERSISTED_AB_URI_CHARS:
                out[side_key] = valid
            else:
                out[side_key] = None
                if valid is not None:
                    side = "before" if side_key == "before_uri" else "after"
                    out[f"{side}_preview_omitted"] = True
    return out


def _sanitize_persisted_energy(raw: Any) -> dict[str, Any] | None:
    if not isinstance(raw, dict):
        return None
    sections = raw.get("sections")
    current = raw.get("current")
    reference = raw.get("reference")
    if not any(isinstance(x, list) and x for x in (sections, current, reference)):
        return None
    out: dict[str, Any] = {
        "sections": copy.deepcopy(sections[:MAX_PERSISTED_ENERGY_POINTS]) if isinstance(sections, list) else [],
        "current": copy.deepcopy(current[:MAX_PERSISTED_ENERGY_POINTS]) if isinstance(current, list) else [],
        "reference": copy.deepcopy(reference[:MAX_PERSISTED_ENERGY_POINTS]) if isinstance(reference, list) else [],
        "axis_unit": "sec" if raw.get("axis_unit") == "sec" else "bar",
    }
    if raw.get("planned") is True:
        out["planned"] = True
    return out


def _fnum(value: Any) -> float | None:
    """A finite float, or None for anything else (bools, NaN, inf, huge ints, strings)."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    try:
        out = float(value)
    except (OverflowError, TypeError, ValueError):
        return None
    return out if math.isfinite(out) else None


def _first_num(source: dict[str, Any], *keys: str) -> float | None:
    for key in keys:
        found = _fnum(source.get(key))
        if found is not None:
            return found
    return None


def record_meters(loudness_report: Any) -> dict[str, Any] | None:
    """Remember a loudness report for the console's three gauges.

    Accepts `loudness.report()` output (`integrated_lufs`, `true_peak_dbtp`,
    `correlation`) or an already console-shaped dict. Returns the stored meters,
    or None when the report holds no finite reading (the cache is left alone).
    """
    if not isinstance(loudness_report, dict):
        return None
    meters: dict[str, Any] = {
        "lufs_integrated": _first_num(loudness_report, "integrated_lufs", "lufs_integrated"),
        "true_peak_db": _first_num(loudness_report, "true_peak_dbtp", "true_peak_db"),
        "correlation": _first_num(loudness_report, "correlation"),
    }
    for extra in ("peak_l", "peak_r", "short_term_lufs"):
        val = _fnum(loudness_report.get(extra))
        if val is not None:
            meters[extra] = val
    if all(v is None for v in meters.values()):
        return None
    target = _first_num(loudness_report, "target_lufs")
    ts = time.time()
    persist_updates: dict[str, Any] = {"meters": dict(meters)}
    with _TELEMETRY_LOCK:
        _TELEMETRY["meters"] = dict(meters)
        _TELEMETRY_TS["meters"] = ts
        if target is not None:
            _TELEMETRY["target_lufs"] = target
            _TELEMETRY_TS["target_lufs"] = ts
            persist_updates["target_lufs"] = target
    _persist_telemetry_fields(persist_updates, ts)
    return meters


def record_energy(energy_curve: Any) -> dict[str, Any] | None:
    """Remember a console-shaped energy curve (`sections`, `current`, `reference`, `axis_unit`).

    Persists across processes when state persistence is active so `flmcp console`
    renders energy curves recorded in the MCP stdio server. Returns a copy of the
    stored energy dict, or None when `energy_curve` has no usable sections/points.
    """
    if not isinstance(energy_curve, dict):
        return None
    cleaned = _sanitize_persisted_energy(energy_curve)
    if cleaned is None:
        return None
    target = _fnum(energy_curve.get("target_lufs"))
    ts = time.time()
    persist_updates: dict[str, Any] = {"energy": copy.deepcopy(cleaned)}
    with _TELEMETRY_LOCK:
        _TELEMETRY["energy"] = copy.deepcopy(cleaned)
        _TELEMETRY_TS["energy"] = ts
        if target is not None:
            _TELEMETRY["target_lufs"] = target
            _TELEMETRY_TS["target_lufs"] = ts
            persist_updates["target_lufs"] = target
    _persist_telemetry_fields(persist_updates, ts)
    out = copy.deepcopy(cleaned)
    if target is not None:
        out["target_lufs"] = target
    return out


record_energy_curve = record_energy


def _section_curve(sections: Any, per_unit: float) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """(section spans, stepped loudness points) on the console's bar axis."""
    spans: list[dict[str, Any]] = []
    points: list[dict[str, Any]] = []
    for i, sec in enumerate(sections if isinstance(sections, list) else []):
        if not isinstance(sec, dict):
            continue
        start, end = _fnum(sec.get("start_sec")), _fnum(sec.get("end_sec"))
        if start is None or end is None or end <= start:
            continue
        a, b = round(start * per_unit, 3), round(end * per_unit, 3)
        spans.append({"name": str(sec.get("label") or sec.get("name") or f"section_{i + 1}"),
                      "start_bar": a, "end_bar": b})
        lufs = _fnum(sec.get("integrated_lufs"))
        if lufs is not None:
            # Two points per section draw a level step per section, not a ramp between them.
            points.append({"bar": a, "lufs": lufs})
            points.append({"bar": b, "lufs": lufs})
    return spans, points


def _meters_from_sections(sections: Any) -> dict[str, Any] | None:
    """Whole-bounce gauges estimated from per-section measurements."""
    power = weight = 0.0
    corr_sum = corr_weight = 0.0
    peaks: list[float] = []
    for sec in sections if isinstance(sections, list) else []:
        if not isinstance(sec, dict):
            continue
        start, end = _fnum(sec.get("start_sec")), _fnum(sec.get("end_sec"))
        dur = end - start if start is not None and end is not None and end > start else 0.0
        lufs = _fnum(sec.get("integrated_lufs"))
        if lufs is not None and dur > 0:
            power += dur * 10 ** (lufs / 10)
            weight += dur
        peak = _fnum(sec.get("true_peak_dbtp"))
        if peak is not None:
            peaks.append(peak)
        width = _fnum(sec.get("stereo_width"))
        if width is not None and width >= 0 and dur > 0:
            # side/mid ratio w gives correlation (1 - w^2) / (1 + w^2) for level-matched channels.
            corr_sum += dur * (1 - width * width) / (1 + width * width)
            corr_weight += dur
    meters = {
        "lufs_integrated": round(10 * math.log10(power / weight), 2) if weight > 0 and power > 0 else None,
        "true_peak_db": max(peaks) if peaks else None,
        "correlation": round(corr_sum / corr_weight, 3) if corr_weight > 0 else None,
    }
    return None if all(v is None for v in meters.values()) else meters


def record_sections(result: Any, *, bpm: float | None = None, beats_per_bar: float = 4.0) -> dict[str, Any] | None:
    """Remember an `ears_pro.analyze_sections` result as the console's energy curve.

    Section times are seconds; with a finite `bpm` they become bars (`axis_unit`
    "bar"), otherwise the chart keeps seconds (`axis_unit` "sec"). Also derives the
    three gauges from the sections. Returns the stored energy dict, or None when
    the result has no usable sections (the cache is left alone).
    """
    if not isinstance(result, dict):
        return None
    tempo, beats = _fnum(bpm), _fnum(beats_per_bar)
    in_bars = tempo is not None and tempo > 0 and beats is not None and beats > 0
    per_unit = tempo / 60.0 / beats if in_bars else 1.0
    spans, current = _section_curve(result.get("sections"), per_unit)
    if not spans:
        return None
    reference = result.get("reference")
    _, ref_points = _section_curve(reference.get("sections") if isinstance(reference, dict) else None, per_unit)
    energy = {"sections": spans, "current": current, "reference": ref_points,
              "axis_unit": "bar" if in_bars else "sec"}
    meters = _meters_from_sections(result.get("sections"))
    ts = time.time()
    persist_updates: dict[str, Any] = {"energy": copy.deepcopy(energy)}
    with _TELEMETRY_LOCK:
        _TELEMETRY["energy"] = energy
        _TELEMETRY_TS["energy"] = ts
        if meters is not None:
            _TELEMETRY["meters"] = meters
            _TELEMETRY_TS["meters"] = ts
            persist_updates["meters"] = dict(meters)
    _persist_telemetry_fields(persist_updates, ts)
    return energy


def _wav_seconds(wav_bytes: bytes) -> float | None:
    try:
        with wave.open(io.BytesIO(wav_bytes), "rb") as wf:
            rate = wf.getframerate()
            return round(wf.getnframes() / rate, 3) if rate > 0 else None
    except (wave.Error, EOFError, ValueError):
        return None


def _source_seconds(path: Path) -> float | None:
    try:
        with wave.open(str(path), "rb") as wf:
            rate = wf.getframerate()
            return round(wf.getnframes() / rate, 3) if rate > 0 else None
    except (wave.Error, EOFError, OSError, ValueError):
        return None


def _clip_data_uri(path: str | Path | None, *, max_sec: float, max_bytes: int) -> tuple[str | None, dict[str, Any]]:
    """(`data:audio/wav;base64,...` URI or None, facts about the clip) for one WAV file."""
    if path is None or (isinstance(path, str) and not path.strip()):
        return None, {}
    p = Path(path).expanduser()
    info: dict[str, Any] = {"name": p.name}
    from . import mcp_ux  # lazy: keeps this module stdlib-only at import time

    try:
        clip = mcp_ux.encode_audio_clip_wav(p, max_sec=max_sec, max_bytes=max_bytes)
    except (OSError, ValueError) as exc:  # pragma: no cover - the encoder already catches these
        log.debug("A/B preview of %s failed: %s", p, exc)
        clip = None
    if clip is None:
        info["error"] = "not a readable PCM WAV, or too large for an inline preview"
        return None, info
    wav_bytes, mime = clip
    seconds = _wav_seconds(wav_bytes)
    source = _source_seconds(p)
    info["seconds"] = seconds
    info["bytes"] = len(wav_bytes)
    info["truncated"] = bool(seconds is not None and source is not None and source - seconds > 0.01)
    return f"data:{mime};base64,{base64.b64encode(wav_bytes).decode('ascii')}", info


def _delta(before: float | None, after: float | None) -> float | None:
    return round(after - before, 2) if before is not None and after is not None else None


def record_ab_audio(
    before_path: str | Path | None = None,
    after_path: str | Path | None = None,
    *,
    label: str = "",
    before_lufs: float | None = None,
    after_lufs: float | None = None,
    before_tp_db: float | None = None,
    after_tp_db: float | None = None,
    max_sec: float = 15.0,
    max_bytes: int = 450_000,
) -> dict[str, Any] | None:
    """Remember a before/after pair of WAV files for the console's A/B audition card.

    Each side becomes an inline `data:audio/wav;base64,...` URI from
    `mcp_ux.encode_audio_clip_wav`: the first `max_sec` seconds, mixed to mono and
    downsampled when needed so one side stays under `max_bytes` of WAV data (the
    console page stays light). LUFS and true peak (dBTP) are optional readings shown
    as badges with their after − before deltas. Returns the stored dict, or None when
    neither side could be encoded (the cache is left alone).
    """
    sec = _fnum(max_sec)
    sec = 15.0 if sec is None or sec <= 0 else min(sec, 120.0)
    cap = _fnum(max_bytes)
    cap_bytes = 450_000 if cap is None else int(min(max(cap, 4_096), 4_000_000))
    before_uri, before_info = _clip_data_uri(before_path, max_sec=sec, max_bytes=cap_bytes)
    after_uri, after_info = _clip_data_uri(after_path, max_sec=sec, max_bytes=cap_bytes)
    before_uri = _ab_audio_uri(before_uri)
    after_uri = _ab_audio_uri(after_uri)
    if before_uri is None and after_uri is None:
        return None
    b_lufs, a_lufs = _fnum(before_lufs), _fnum(after_lufs)
    b_tp, a_tp = _fnum(before_tp_db), _fnum(after_tp_db)
    ab: dict[str, Any] = {
        "label": str(label or ""),
        "before_uri": before_uri,
        "after_uri": after_uri,
        "before_lufs": b_lufs,
        "after_lufs": a_lufs,
        "before_tp_db": b_tp,
        "after_tp_db": a_tp,
        "lufs_delta": _delta(b_lufs, a_lufs),
        "tp_delta": _delta(b_tp, a_tp),
    }
    for side, info in (("before", before_info), ("after", after_info)):
        for key in ("name", "seconds", "bytes", "truncated", "error"):
            if key in info:
                ab[f"{side}_{key}"] = info[key]
    ts = time.time()
    with _TELEMETRY_LOCK:
        _TELEMETRY["ab_audio"] = ab
        _TELEMETRY_TS["ab_audio"] = ts
    _persist_telemetry_fields({"ab_audio": ab}, ts)
    return dict(ab)


def _take_audio_uri(raw: dict[str, Any]) -> str | None:
    uri = _ab_audio_uri(raw.get("audio_uri"))
    if uri is not None:
        return uri
    path = raw.get("audio_path")
    if isinstance(path, (str, Path)) and str(path).strip():
        found, _ = _clip_data_uri(path, max_sec=10.0, max_bytes=200_000)
        return _ab_audio_uri(found)
    return None


def _norm_take(raw: Any) -> dict[str, Any] | None:
    if not isinstance(raw, dict):
        return None
    take_id = raw.get("take_id", raw.get("id"))
    if take_id is None or isinstance(take_id, bool) or not str(take_id).strip():
        return None
    take_id = str(take_id).strip()
    raw_status = str(raw.get("status") or "pending").strip().lower()
    status = raw_status if raw_status in TAKE_STATUSES else "pending"
    take: dict[str, Any] = {
        "take_id": take_id,
        "label": str(raw.get("label") or take_id),
        "kind": str(raw.get("kind") or "take"),
        "status": status,
    }
    index = raw.get("pattern_index")
    if isinstance(index, int) and not isinstance(index, bool):
        take["pattern_index"] = index
    for key in ("snapshot_name", "summary"):
        value = raw.get(key)
        if value is not None and str(value) != "":
            take[key] = str(value)
    uri = _take_audio_uri(raw)
    if uri is not None:
        take["audio_uri"] = uri
    return take


def record_takes(takes: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Remember the takes/variations the console lists with Keep and Discard buttons.

    Each take needs a `take_id`; `label`, `kind`, `pattern_index`, `snapshot_name`,
    `summary` and `status` (`pending`, `kept` or `discarded`; default `pending`) are
    optional. `audio_uri` is kept only as a `data:audio/` or `blob:` URI; a take with
    an `audio_path` to a PCM WAV gets a short inline preview instead. Entries without
    an id are skipped, at most `MAX_TAKES` are kept, and an empty list clears the
    panel. Returns the stored takes.
    """
    if not isinstance(takes, (list, tuple)):
        raise ValueError("takes must be a list of dicts with a take_id")
    out: list[dict[str, Any]] = []
    seen: set[str] = set()
    for raw in takes:
        take = _norm_take(raw)
        if take is None or take["take_id"] in seen:
            continue
        seen.add(take["take_id"])
        out.append(take)
        if len(out) >= MAX_TAKES:
            break
    with _TELEMETRY_LOCK:
        _TELEMETRY["takes"] = out
    return copy.deepcopy(out)


def record_reference_match(report: dict[str, Any]) -> dict[str, Any] | None:
    """Remember a 7-band reference mix match report for the Mix & Master tab.

    Stores compact 7-band tonal & stereo width deltas, `match_score` (0..100),
    `platform`, `reference_name`, top 5 prioritized actions, and `updated_at`,
    and persists atomically across processes under `console_telemetry`.
    Returns the stored copy, or None when `report` contains no usable data.
    """
    cleaned = _sanitize_reference_match(report)
    if cleaned is None:
        return None
    ts = time.time()
    if cleaned.get("updated_at") is None:
        cleaned["updated_at"] = round(ts, 3)
    with _TELEMETRY_LOCK:
        _TELEMETRY["reference_match"] = copy.deepcopy(cleaned)
        _TELEMETRY_TS["reference_match"] = ts
    _persist_telemetry_fields({"reference_match": cleaned}, ts)
    return copy.deepcopy(cleaned)


def record_delivery_compliance(report: dict[str, Any]) -> dict[str, Any] | None:
    """Remember a 6-platform BS.1770 delivery compliance report for the Mix & Master tab.

    Stores compact 6-platform pass/warn/fail matrix (Spotify, Apple Music, YouTube,
    Tidal, SoundCloud, Club), `integrated_lufs`, `true_peak_dbtp`, `mono_loss_db`,
    `dc_offset`, `source`, and `updated_at`, persisted atomically under
    `console_telemetry`. Returns the stored copy, or None when unusable.
    """
    cleaned = _sanitize_delivery_compliance(report)
    if cleaned is None:
        return None
    ts = time.time()
    if cleaned.get("updated_at") is None:
        cleaned["updated_at"] = round(ts, 3)
    with _TELEMETRY_LOCK:
        _TELEMETRY["delivery_compliance"] = copy.deepcopy(cleaned)
        _TELEMETRY_TS["delivery_compliance"] = ts
    _persist_telemetry_fields({"delivery_compliance": cleaned}, ts)
    return copy.deepcopy(cleaned)


def record_preview_audit(audit: Any) -> dict[str, Any] | None:
    """Push offline preview audit loudness/peak/correlation into console meters (best-effort)."""
    if not isinstance(audit, dict) or audit.get("silent"):
        return None
    tp = audit.get("true_peak_dbtp")
    return record_meters({
        "integrated_lufs": audit.get("integrated_lufs"),
        "true_peak_dbtp": tp if tp is not None else audit.get("peak_dbfs"),
        "correlation": audit.get("stereo_correlation"),
    })


def record_delivery_pack_result(res: Any) -> dict[str, Any] | None:
    """Extract and record Delivery Pack compliance + audio metrics (best-effort)."""
    if not isinstance(res, dict) or not res.get("ok"):
        return None
    comp = res.get("delivery_compliance")
    if not isinstance(comp, dict):
        return None
    payload = dict(comp)
    audio = res.get("audio_metrics")
    if isinstance(audio, dict):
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
            if key not in payload and audio.get(key) is not None:
                payload[key] = audio[key]
    return record_delivery_compliance(payload)


def record_sync_state(sync_info: dict[str, Any] | None) -> dict[str, Any] | None:
    """Remember the latest Live <-> Offline sync status for the console's sync banner.

    Passing ``None`` (or a dict without a non-empty ``state``) clears the cached
    sync state and returns ``None``. Raises ``ValueError`` if ``sync_info`` is
    neither a dict nor None (or contains non-finite floats).
    """
    global _SYNC_STATE
    sanitized = _sanitize_sync_state(sync_info)
    with _TELEMETRY_LOCK:
        _SYNC_STATE = copy.deepcopy(sanitized) if sanitized is not None else None
    return copy.deepcopy(sanitized) if sanitized is not None else None


def get_sync_state() -> dict[str, Any] | None:
    """Return a copy of the cached Live <-> Offline sync state, or None."""
    with _TELEMETRY_LOCK:
        return copy.deepcopy(_SYNC_STATE) if _SYNC_STATE is not None else None


def reset_sync_state() -> None:
    """Clear the cached Live <-> Offline sync state."""
    global _SYNC_STATE
    with _TELEMETRY_LOCK:
        _SYNC_STATE = None


def _field_ts(doc: dict[str, Any], key: str) -> float:
    fts = doc.get("field_updated_at")
    if isinstance(fts, dict):
        val = _fnum(fts.get(key))
        if val is not None:
            return val
    return _fnum(doc.get("updated_at")) or 0.0


def latest_telemetry() -> dict[str, Any]:
    """A copy of cached telemetry (`energy`, `meters`, `ab_audio`, `takes`, `reference_match`, `delivery_compliance`, `sync`)."""
    with _TELEMETRY_LOCK:
        mem_energy = copy.deepcopy(_TELEMETRY.get("energy")) if _TELEMETRY.get("energy") is not None else None
        mem_target = _TELEMETRY.get("target_lufs")
        mem_meters = dict(_TELEMETRY["meters"]) if _TELEMETRY.get("meters") is not None else None
        mem_ab = dict(_TELEMETRY["ab_audio"]) if _TELEMETRY.get("ab_audio") is not None else None
        mem_takes = copy.deepcopy(_TELEMETRY["takes"]) if _TELEMETRY.get("takes") is not None else None
        mem_ref_match = (
            copy.deepcopy(_TELEMETRY["reference_match"])
            if _TELEMETRY.get("reference_match") is not None
            else None
        )
        mem_delivery = (
            copy.deepcopy(_TELEMETRY["delivery_compliance"])
            if _TELEMETRY.get("delivery_compliance") is not None
            else None
        )
        mem_sync = copy.deepcopy(_SYNC_STATE) if _SYNC_STATE is not None else None
        mem_ts = dict(_TELEMETRY_TS)

    disk = _load_persisted_telemetry()
    if isinstance(disk, dict):
        disk_energy = _sanitize_persisted_energy(disk.get("energy"))
        if disk_energy is not None and (
            mem_energy is None or _field_ts(disk, "energy") > mem_ts.get("energy", -1.0)
        ):
            mem_energy = disk_energy

        disk_target = _fnum(disk.get("target_lufs"))
        if disk_target is not None and (
            mem_target is None or _field_ts(disk, "target_lufs") > mem_ts.get("target_lufs", -1.0)
        ):
            mem_target = disk_target

        disk_meters = _sanitize_persisted_meters(disk.get("meters"))
        if disk_meters is not None and (
            mem_meters is None or _field_ts(disk, "meters") > mem_ts.get("meters", -1.0)
        ):
            mem_meters = disk_meters

        disk_ab = _sanitize_persisted_ab(disk.get("ab_audio"))
        if disk_ab is not None and (
            mem_ab is None or _field_ts(disk, "ab_audio") > mem_ts.get("ab_audio", -1.0)
        ):
            mem_ab = disk_ab

        disk_ref_match = _sanitize_reference_match(disk.get("reference_match"))
        if disk_ref_match is not None and (
            mem_ref_match is None
            or _field_ts(disk, "reference_match") > mem_ts.get("reference_match", -1.0)
        ):
            mem_ref_match = disk_ref_match

        disk_delivery = _sanitize_delivery_compliance(disk.get("delivery_compliance"))
        if disk_delivery is not None and (
            mem_delivery is None
            or _field_ts(disk, "delivery_compliance") > mem_ts.get("delivery_compliance", -1.0)
        ):
            mem_delivery = disk_delivery

    out: dict[str, Any] = {}
    if mem_energy is not None:
        out["energy"] = {**json.loads(json.dumps(mem_energy)), "target_lufs": mem_target}
    if mem_meters is not None:
        out["meters"] = mem_meters
    if mem_ab is not None:
        out["ab_audio"] = mem_ab
    if mem_takes is not None:
        out["takes"] = mem_takes
    if mem_ref_match is not None:
        out["reference_match"] = mem_ref_match
    if mem_delivery is not None:
        out["delivery_compliance"] = mem_delivery
    if mem_sync is not None:
        out["sync"] = mem_sync
    return out


def get_telemetry() -> dict[str, Any]:
    """Alias for `latest_telemetry()` merging in-process and cross-process persisted telemetry."""
    return latest_telemetry()


def clear_telemetry() -> None:
    """Forget every cached measurement, A/B pair, take and sync state (and persisted telemetry when enabled)."""
    global _SYNC_STATE
    with _TELEMETRY_LOCK:
        _TELEMETRY.clear()
        _TELEMETRY_TS.clear()
        _SYNC_STATE = None
    if _telemetry_persistence_enabled():
        state_store.clear_state(TELEMETRY_STATE_NAMESPACE)


def console_tool_meta() -> dict[str, Any]:
    """`_meta` for a tool whose results the Session Console renders."""
    return {"ui": {"resourceUri": CONSOLE_RESOURCE_URI}}


def console_resource(initial_state: dict[str, Any] | None = None) -> dict[str, Any]:
    """The `resources/read` contents entry for `CONSOLE_RESOURCE_URI`."""
    return {
        "uri": CONSOLE_RESOURCE_URI,
        "mimeType": CONSOLE_MIME_TYPE,
        "text": build_console_html(initial_state),
        "_meta": copy.deepcopy(CONSOLE_RESOURCE_META),
    }


_ASSETS_PACKAGE = "fl_studio_mcp.assets"
_ASSETS_FALLBACK_DIR = Path(__file__).parent / "assets"
_TEMPLATE_TOKEN_RE = re.compile(r"\{\{(CSP_META|CSS|INITIAL_STATE|JS)\}\}")
_JS_TOKEN_RE = re.compile(r"__(PROTOCOL|CONSOLE_URI|V2_TOOLS|SYNC_TOOLS)__")


@functools.lru_cache(maxsize=None)
def _load_asset(filename: str) -> str:
    """Load a UTF-8 Session Console web asset from package data, with filesystem fallback."""
    try:
        text = importlib.resources.files(_ASSETS_PACKAGE).joinpath(filename).read_text(encoding="utf-8")
    except (FileNotFoundError, ModuleNotFoundError, NotADirectoryError, TypeError, OSError):
        text = (_ASSETS_FALLBACK_DIR / filename).read_text(encoding="utf-8")
    return text.replace("\r\n", "\n")


def _sanitize_standalone_api(standalone_api: dict[str, Any] | None) -> dict[str, Any] | None:
    if standalone_api is None:
        return None
    if not isinstance(standalone_api, dict):
        raise ValueError("standalone_api must be a dict or None")
    return json.loads(json.dumps(standalone_api, default=str, allow_nan=False))


_JS_REGEX_PREV_CHARS = frozenset("=(:,;!&|?{}[+-*%^~")
_JS_REGEX_PREV_WORDS = frozenset({"return", "case", "in", "typeof", "void", "delete", "new", "else", "do"})


def _is_js_ident_char(ch: str) -> bool:
    return ch.isalnum() or ch in "_$"


def _compact_js_for_html(src: str) -> str:
    """Safely strip comments and redundant whitespace from bundled JS while preserving strings & regexes."""
    out: list[str] = []
    i = 0
    n = len(src)
    prev_tok = ""
    prev_word = ""
    while i < n:
        ch = src[i]
        if ch in ('"', "'"):
            q = ch
            j = i + 1
            while j < n:
                if src[j] == "\\":
                    j += 2
                    continue
                if src[j] == q:
                    j += 1
                    break
                j += 1
            tok = src[i:j]
            out.append(tok)
            prev_tok, prev_word = tok, ""
            i = j
            continue
        if ch == "/" and i + 1 < n and src[i + 1] == "/":
            j = src.find("\n", i + 2)
            i = n if j < 0 else j
            continue
        if ch == "/" and i + 1 < n and src[i + 1] == "*":
            j = src.find("*/", i + 2)
            i = n if j < 0 else j + 2
            continue
        if ch == "/" and (not prev_tok or prev_tok in _JS_REGEX_PREV_CHARS or prev_word in _JS_REGEX_PREV_WORDS):
            j = i + 1
            in_cls = False
            while j < n:
                c = src[j]
                if c == "\\":
                    j += 2
                    continue
                if c == "[":
                    in_cls = True
                elif c == "]":
                    in_cls = False
                elif c == "/" and not in_cls:
                    j += 1
                    while j < n and src[j].isalpha():
                        j += 1
                    break
                j += 1
            tok = src[i:j]
            out.append(tok)
            prev_tok, prev_word = tok, ""
            i = j
            continue
        if ch.isspace():
            has_nl = False
            j = i
            while j < n and src[j].isspace():
                if src[j] == "\n":
                    has_nl = True
                j += 1
            nxt = src[j] if j < n else ""
            if out and nxt:
                last = out[-1][-1]
                if (
                    (_is_js_ident_char(last) and _is_js_ident_char(nxt))
                    or (last == "+" and nxt == "+")
                    or (last == "-" and nxt == "-")
                    or (last == "/" and nxt in ("/", "*"))
                ):
                    out.append(" ")
                elif (
                    has_nl
                    and last not in "{[(,;:=?&|+-*/%<>!~"
                    and nxt not in "}]).,;:=?&|+-*/%<>!~"
                ):
                    out.append("\n")
            i = j
            continue
        if _is_js_ident_char(ch):
            j = i + 1
            while j < n and _is_js_ident_char(src[j]):
                j += 1
            tok = src[i:j]
            out.append(tok)
            prev_tok = prev_word = tok
            i = j
            continue
        out.append(ch)
        prev_tok, prev_word = ch, ""
        i += 1
    res = "".join(out)
    # Preserve readability/contract tokens expected by downstream JSON-RPC contract checks.
    res = res.replace('jsonrpc:"2.0"', 'jsonrpc: "2.0"').replace(
        "event.source!==window.parent", "event.source !== window.parent"
    )
    return res


@functools.lru_cache(maxsize=None)
def _load_compacted_asset(filename: str) -> str:
    raw = _load_asset(filename)
    if filename.endswith(".js"):
        return _compact_js_for_html(raw)
    if filename.endswith(".html"):
        return "\n".join(line.strip() for line in raw.splitlines() if line.strip())
    if filename.endswith(".css"):
        return "\n".join(line.strip() for line in raw.splitlines() if line.strip())
    return raw


def build_console_html(
    initial_state: dict[str, Any] | None = None,
    standalone_api: dict[str, Any] | None = None,
) -> str:
    """Return the self-contained Session Console page with `initial_state` embedded safely.

    When `standalone_api` is ``None`` (default MCP Apps iframe mode), the strict
    ``default-src 'none'`` CSP (without ``connect-src``) is used and no HTTP API
    config is injected. When `standalone_api` is provided (standalone browser
    mode), ``window.__FLMCP_HTTP_API__`` is safely JSON-injected and
    ``connect-src 'self'`` is added to the page's CSP meta tag.
    """
    state = console_state(initial_state)
    api_cfg = _sanitize_standalone_api(standalone_api)
    js_tokens = {
        "PROTOCOL": script_safe_json(MCP_APPS_PROTOCOL_VERSION),
        "CONSOLE_URI": script_safe_json(CONSOLE_RESOURCE_URI),
        "V2_TOOLS": script_safe_json(V2_DEFAULT_TOOLS),
        "SYNC_TOOLS": script_safe_json(SYNC_DEFAULT_TOOLS),
    }
    js = _JS_TOKEN_RE.sub(
        lambda match: js_tokens[match.group(1)],
        _load_compacted_asset("session_console.js"),
    )
    if api_cfg is not None:
        js = f"window.__FLMCP_HTTP_API__ = {script_safe_json(api_cfg)};\n{js}"
    html_tokens = {
        "CSP_META": CONSOLE_STANDALONE_CSP_META if api_cfg is not None else CONSOLE_CSP_META,
        "CSS": _load_compacted_asset("session_console.css"),
        "INITIAL_STATE": script_safe_json(state),
        "JS": js,
    }
    return _TEMPLATE_TOKEN_RE.sub(
        lambda match: html_tokens[match.group(1)],
        _load_compacted_asset("session_console.html"),
    )
