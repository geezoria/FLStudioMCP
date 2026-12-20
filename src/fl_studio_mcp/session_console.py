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

Session Console 2.0 adds an A/B audition card (Play A, Play B, Toggle A↔B at the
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
MAX_TAKES = 48
TAKE_STATUSES = ("pending", "kept", "discarded")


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
        # Round-trip through JSON so NaN/inf and odd types fail here, not in the browser.
        state = json.loads(json.dumps(initial_state, default=str, allow_nan=False))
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
    for key in ("energy", "meters", "ab_audio", "takes"):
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
    """A finite float, or None for anything else (bools, NaN, inf, strings)."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    out = float(value)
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
    """A copy of the cached `energy`, `meters`, `ab_audio`, `takes` and `sync` (merged with persisted telemetry)."""
    with _TELEMETRY_LOCK:
        mem_energy = copy.deepcopy(_TELEMETRY.get("energy")) if _TELEMETRY.get("energy") is not None else None
        mem_target = _TELEMETRY.get("target_lufs")
        mem_meters = dict(_TELEMETRY["meters"]) if _TELEMETRY.get("meters") is not None else None
        mem_ab = dict(_TELEMETRY["ab_audio"]) if _TELEMETRY.get("ab_audio") is not None else None
        mem_takes = copy.deepcopy(_TELEMETRY["takes"]) if _TELEMETRY.get("takes") is not None else None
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

    out: dict[str, Any] = {}
    if mem_energy is not None:
        out["energy"] = {**json.loads(json.dumps(mem_energy)), "target_lufs": mem_target}
    if mem_meters is not None:
        out["meters"] = mem_meters
    if mem_ab is not None:
        out["ab_audio"] = mem_ab
    if mem_takes is not None:
        out["takes"] = mem_takes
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
    js = _JS_TOKEN_RE.sub(lambda match: js_tokens[match.group(1)], _load_asset("session_console.js"))
    if api_cfg is not None:
        js = f"window.__FLMCP_HTTP_API__ = {script_safe_json(api_cfg)};\n{js}"
    html_tokens = {
        "CSP_META": CONSOLE_STANDALONE_CSP_META if api_cfg is not None else CONSOLE_CSP_META,
        "CSS": _load_asset("session_console.css"),
        "INITIAL_STATE": script_safe_json(state),
        "JS": js,
    }
    return _TEMPLATE_TOKEN_RE.sub(
        lambda match: html_tokens[match.group(1)],
        _load_asset("session_console.html"),
    )
