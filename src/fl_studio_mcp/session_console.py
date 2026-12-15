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
import io
import json
import logging
import math
import re
import threading
import wave
from pathlib import Path
from typing import Any

log = logging.getLogger(__name__)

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


def _sanitize_state(initial_state: dict[str, Any] | None) -> dict[str, Any]:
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
    return state


# ---------------------------------------------------------------------------
# Live telemetry cache (in-process, thread-safe)
# ---------------------------------------------------------------------------

_TELEMETRY_LOCK = threading.Lock()
_TELEMETRY: dict[str, Any] = {}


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
    meters = {
        "lufs_integrated": _first_num(loudness_report, "integrated_lufs", "lufs_integrated"),
        "true_peak_db": _first_num(loudness_report, "true_peak_dbtp", "true_peak_db"),
        "correlation": _first_num(loudness_report, "correlation"),
    }
    if all(v is None for v in meters.values()):
        return None
    target = _first_num(loudness_report, "target_lufs")
    with _TELEMETRY_LOCK:
        _TELEMETRY["meters"] = dict(meters)
        if target is not None:
            _TELEMETRY["target_lufs"] = target
    return meters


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
    with _TELEMETRY_LOCK:
        _TELEMETRY["energy"] = energy
        if meters is not None:
            _TELEMETRY["meters"] = meters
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
    with _TELEMETRY_LOCK:
        _TELEMETRY["ab_audio"] = ab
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


def latest_telemetry() -> dict[str, Any]:
    """A copy of the cached `energy`, `meters`, `ab_audio` and `takes` (only the keys that were recorded)."""
    with _TELEMETRY_LOCK:
        out: dict[str, Any] = {}
        energy = _TELEMETRY.get("energy")
        if energy is not None:
            out["energy"] = {**json.loads(json.dumps(energy)), "target_lufs": _TELEMETRY.get("target_lufs")}
        meters = _TELEMETRY.get("meters")
        if meters is not None:
            out["meters"] = dict(meters)
        ab = _TELEMETRY.get("ab_audio")
        if ab is not None:
            out["ab_audio"] = dict(ab)
        takes = _TELEMETRY.get("takes")
        if takes is not None:
            out["takes"] = copy.deepcopy(takes)
    return out


def clear_telemetry() -> None:
    """Forget every cached measurement, A/B pair and take."""
    with _TELEMETRY_LOCK:
        _TELEMETRY.clear()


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


_CSS = """
:root{--bg:#121417;--panel:#1a1d22;--panel2:#20242a;--line:#2c3138;--text:#e4e7eb;--muted:#8b939e;
--accent:#f29b38;--accent2:#5ab0f0;--ok:#4cc38a;--warn:#e8b84a;--bad:#ef5f5f;--radius:8px;
--mono:ui-monospace,SFMono-Regular,Menlo,Consolas,monospace;color-scheme:dark}
*{box-sizing:border-box}
html,body{margin:0;background:var(--bg);color:var(--text);font:13px/1.45 system-ui,-apple-system,"Segoe UI",Roboto,sans-serif}
body{padding:12px}
button{font:inherit;color:var(--text);background:var(--panel2);border:1px solid var(--line);border-radius:6px;
padding:5px 10px;cursor:pointer}
button:hover:not(:disabled){border-color:var(--accent)}
button:focus-visible,input:focus-visible{outline:2px solid var(--accent2);outline-offset:1px}
button:disabled{opacity:.45;cursor:default}
button.primary{background:var(--accent);border-color:var(--accent);color:#1b1206;font-weight:600}
button.danger{border-color:#6b3434}
button.armed{background:var(--bad);border-color:var(--bad);color:#fff}
header{display:flex;flex-wrap:wrap;align-items:center;gap:10px 16px;padding:10px 12px;background:var(--panel);
border:1px solid var(--line);border-radius:var(--radius)}
header h1{font-size:15px;margin:0;font-weight:650;min-width:0;overflow:hidden;text-overflow:ellipsis;white-space:nowrap;flex:1 1 160px}
.stat{display:flex;flex-direction:column;font-size:11px;color:var(--muted)}
.stat b{font:600 14px var(--mono);color:var(--text)}
.pill{display:inline-flex;align-items:center;gap:6px;padding:3px 9px;border-radius:999px;font-size:12px;
background:var(--panel2);border:1px solid var(--line)}
.pill::before{content:"";width:8px;height:8px;border-radius:50%;background:var(--muted)}
.pill.ok::before{background:var(--ok)}.pill.bad::before{background:var(--bad)}.pill.busy::before{background:var(--warn)}
main{display:grid;grid-template-columns:minmax(0,1fr) minmax(0,1fr);gap:12px;margin-top:12px}
section{background:var(--panel);border:1px solid var(--line);border-radius:var(--radius);padding:10px 12px;min-width:0}
section.wide{grid-column:1/-1}
section h2{font-size:12px;letter-spacing:.06em;text-transform:uppercase;color:var(--muted);margin:0 0 8px;font-weight:600}
@media (max-width:640px){main{grid-template-columns:1fr}}
.empty{color:var(--muted);font-style:italic;padding:6px 0}
ol.timeline{list-style:none;margin:0;padding:0;max-height:260px;overflow:auto}
ol.timeline li{display:flex;align-items:center;gap:8px;padding:6px 4px;border-bottom:1px solid var(--line)}
ol.timeline li.current{background:rgba(242,155,56,.08)}
.vlabel{flex:1;min-width:0}
.vlabel div{overflow:hidden;text-overflow:ellipsis;white-space:nowrap}
.vlabel small{color:var(--muted);font-family:var(--mono)}
.badge{font:600 10px var(--mono);padding:1px 6px;border-radius:4px;background:var(--panel2);border:1px solid var(--line);color:var(--muted)}
.badge.add{color:var(--ok)}.badge.del{color:var(--bad)}.badge.chg{color:var(--warn)}.badge.cur{color:var(--accent)}
#diff-view{margin-top:8px;padding:8px;border:1px solid var(--line);border-radius:6px;background:var(--panel2);
font-size:12px;max-height:220px;overflow:auto}
#diff-view[hidden]{display:none}
#diff-view .dhead{font:600 12px var(--mono);margin-bottom:4px}
#diff-view .drow{display:flex;gap:8px;padding:2px 0;border-top:1px solid var(--line)}
#diff-view .dkey{flex:none;width:92px;color:var(--muted)}
#diff-view .dval{flex:1;min-width:0;overflow-wrap:anywhere}
svg{display:block;width:100%;height:auto}
.legend{display:flex;gap:14px;font-size:11px;color:var(--muted);margin-top:4px}
.legend span::before{content:"";display:inline-block;width:14px;height:2px;margin-right:5px;vertical-align:middle;background:var(--accent)}
.legend span.ref::before{background:var(--accent2)}
.gauges{display:grid;grid-template-columns:repeat(3,minmax(0,1fr));gap:10px;margin-top:10px}
.gauge{background:var(--panel2);border:1px solid var(--line);border-radius:6px;padding:8px}
.gauge .name{font-size:11px;color:var(--muted)}
.gauge .val{font:600 16px var(--mono)}
.gauge .track{height:6px;border-radius:3px;background:#0c0e10;margin-top:6px;overflow:hidden}
.gauge .fill{height:100%;width:0;background:var(--ok)}
.morph-row{display:flex;align-items:center;gap:10px;flex-wrap:wrap}
.morph-row input[type=range]{flex:1 1 160px;accent-color:var(--accent)}
.morph-row output{font:600 14px var(--mono);min-width:48px;text-align:right}
.ends{display:flex;justify-content:space-between;color:var(--muted);font-size:11px;margin:2px 0 10px}
.actions{display:flex;gap:8px;flex-wrap:wrap;margin-top:8px}
ul.journal{list-style:none;margin:10px 0 0;padding:0;max-height:200px;overflow:auto;font-size:12px}
ul.journal li{display:flex;gap:8px;padding:4px 0;border-bottom:1px solid var(--line)}
ul.journal time{color:var(--muted);font-family:var(--mono);flex:none}
ul.journal .tool{font-family:var(--mono);color:var(--accent2);flex:none}
ul.journal .fail{color:var(--bad)}
#toast{position:fixed;left:12px;right:12px;bottom:12px;padding:8px 12px;border-radius:6px;background:var(--panel2);
border:1px solid var(--line);font-size:12px;opacity:0;transition:opacity .2s;pointer-events:none}
#toast.show{opacity:1}#toast.err{border-color:var(--bad)}
[hidden]{display:none!important}
.badge.ok{color:var(--ok)}.badge.bad{color:var(--bad)}
button.on{border-color:var(--ok);color:var(--ok)}
#jobs-panel{margin-top:12px}
ul.jobs{list-style:none;margin:0;padding:0;max-height:180px;overflow:auto}
ul.jobs li{display:grid;grid-template-columns:minmax(0,1fr) auto auto;gap:4px 10px;align-items:center;padding:6px 0;
border-bottom:1px solid var(--line)}
ul.jobs .jname{min-width:0;overflow:hidden;text-overflow:ellipsis;white-space:nowrap}
ul.jobs .jmsg{grid-column:1/-1;color:var(--muted);font-size:11px;overflow-wrap:anywhere}
.bar{grid-column:1/-1;height:6px;border-radius:3px;background:#0c0e10;overflow:hidden}
.bar .fill{height:100%;width:0;background:var(--accent2)}
.ab-row{display:flex;gap:8px;flex-wrap:wrap;align-items:center}
.ab-label{font-weight:600;margin-bottom:6px;overflow-wrap:anywhere}
.badges{display:flex;gap:6px;flex-wrap:wrap;margin-top:8px}
.hint{color:var(--muted);font-size:11px;margin-top:6px}
ul.takes{list-style:none;margin:0;padding:0;max-height:320px;overflow:auto}
ul.takes li{display:flex;flex-wrap:wrap;align-items:center;gap:8px;padding:6px 4px;border-bottom:1px solid var(--line)}
ul.takes li.done{opacity:.6}
ul.takes .tlabel{flex:1 1 160px;min-width:0}
ul.takes .tlabel div{overflow:hidden;text-overflow:ellipsis;white-space:nowrap}
ul.takes .tlabel small{color:var(--muted)}
ul.takes audio{flex:1 1 220px;max-width:100%;height:32px}
#diff-view .dbadges{display:flex;gap:6px;flex-wrap:wrap;margin:2px 0 6px}
#diff-view .dsub{margin-top:8px;font:600 10px var(--mono);letter-spacing:.06em;text-transform:uppercase;color:var(--muted)}
"""

_BODY = """
<header>
  <h1 id="project-name">FL Studio session</h1>
  <div class="stat"><span>BPM</span><b id="bpm">–</b></div>
  <div class="stat"><span>Key</span><b id="key">–</b></div>
  <span id="bridge" class="pill" role="status">Bridge unknown</span>
  <button id="refresh" type="button" aria-label="Refresh session state" title="Reload the session state">Refresh</button>
</header>
<section id="jobs-panel" aria-label="Background jobs" hidden>
  <h2>Background jobs</h2>
  <ul id="jobs" class="jobs" aria-live="polite"></ul>
</section>
<main>
  <section id="ab-panel" class="wide" aria-label="A / B audition" hidden>
    <h2>A / B Audition</h2>
    <div id="ab-label" class="ab-label"></div>
    <div class="ab-row">
      <button id="ab-play-a" type="button" aria-label="Play A (Before)" aria-pressed="false">Play A (Before)</button>
      <button id="ab-play-b" type="button" aria-label="Play B (After)" aria-pressed="false">Play B (After)</button>
      <button id="ab-toggle" type="button" class="primary" aria-label="Toggle between A and B at the same position">Toggle A↔B</button>
    </div>
    <div id="ab-badges" class="badges" aria-label="Loudness and true peak, before and after"></div>
    <div class="hint">Keys: <kbd>a</kbd> plays Before, <kbd>b</kbd> plays After; switching keeps the playback position.</div>
    <audio id="ab-a" preload="auto"></audio>
    <audio id="ab-b" preload="auto"></audio>
  </section>
  <section id="takes-panel" class="wide" aria-label="Takes and variations" hidden>
    <h2>Takes &amp; variations</h2>
    <ul id="takes" class="takes" aria-label="Takes"></ul>
  </section>
  <section>
    <h2>Version timeline</h2>
    <ol id="versions" class="timeline" aria-label="Project versions"></ol>
    <div id="diff-view" role="region" aria-label="Version diff" aria-live="polite" hidden></div>
  </section>
  <section>
    <h2>Patch morph &amp; checkpoints</h2>
    <div class="morph-row">
      <input id="morph" type="range" min="0" max="100" step="5" value="0" aria-label="Morph amount">
      <output id="morph-out" for="morph">0%</output>
      <button id="apply-morph" type="button" class="primary" aria-label="Apply Morph to the selected plugin">Apply Morph</button>
    </div>
    <div class="ends"><span id="morph-from">Snapshot A</span><span id="morph-to">Snapshot B</span></div>
    <div class="actions">
      <button id="checkpoint" type="button" class="danger" aria-label="Undo Last Action" title="Undo the most recent journaled fLMCP action">Undo Last Action</button>
    </div>
    <ul id="journal" class="journal" aria-label="Action journal"></ul>
  </section>
  <section class="wide">
    <h2>Section energy vs reference</h2>
    <svg id="energy" viewBox="0 0 640 200" role="img" aria-label="Section loudness, current mix and reference"></svg>
    <div class="legend"><span>Current mix</span><span class="ref">Reference</span></div>
    <div class="gauges">
      <div class="gauge"><div class="name">Integrated LUFS</div><div class="val" id="g-lufs">–</div><div class="track"><div class="fill" id="f-lufs"></div></div></div>
      <div class="gauge"><div class="name">True peak dBTP</div><div class="val" id="g-tp">–</div><div class="track"><div class="fill" id="f-tp"></div></div></div>
      <div class="gauge"><div class="name">Stereo correlation</div><div class="val" id="g-corr">–</div><div class="track"><div class="fill" id="f-corr"></div></div></div>
    </div>
  </section>
</main>
<div id="toast" role="status" aria-label="Session updates" aria-live="polite" aria-atomic="true"></div>
"""

_JS = r"""
(function () {
  "use strict";
  var SVGNS = "http://www.w3.org/2000/svg";
  var PROTOCOL = __PROTOCOL__;
  var CONSOLE_URI = __CONSOLE_URI__;
  // Session Console 2.0 tools, used when `state.tools` doesn't name them.
  var V2_TOOLS = __V2_TOOLS__;
  var state = JSON.parse(document.getElementById("flmcp-initial-state").textContent || "{}");
  var nextId = 1;
  var pending = new Map();
  var busy = false;
  var diffState = null;
  // The armed two-click confirmation lives here, not on a button: every render
  // rebuilds the version rows, so a refresh between the clicks must not disarm it.
  var armedKey = null;
  var armedTimer = null;
  // A/B audition: the URI loaded in each <audio>, and the side played last.
  var abSrc = { a: null, b: null };
  var abLast = null;
  // Take previews survive re-renders (moving a playing <audio> keeps it playing).
  var takeAudio = new Map();
  var pendingSeek = new WeakMap();
  var TAKE_STATUSES = { pending: true, kept: true, discarded: true };
  var DATA_AUDIO_URI_RE = /^data:audio\/[a-z0-9.+-]+;base64,(?=\s*[A-Za-z0-9+/=])[A-Za-z0-9+/=\s]+$/i;
  var BLOB_URI_RE = /^blob:\S+$/;

  function $(id) { return document.getElementById(id); }
  function num(v) { return typeof v === "number" && isFinite(v) ? v : null; }
  function audioUri(v) {
    return typeof v === "string" && (DATA_AUDIO_URI_RE.test(v) || BLOB_URI_RE.test(v)) ? v : null;
  }
  function text(el, v) { el.textContent = v == null ? "" : String(v); return el; }
  function make(tag, cls, content) {
    var el = document.createElement(tag);
    if (cls) el.className = cls;
    if (content != null) el.textContent = String(content);
    return el;
  }
  function svg(tag, attrs, content) {
    var el = document.createElementNS(SVGNS, tag);
    for (var k in attrs) if (Object.prototype.hasOwnProperty.call(attrs, k)) el.setAttribute(k, String(attrs[k]));
    if (content != null) el.textContent = String(content);
    return el;
  }
  function toast(msg, isErr) {
    var t = $("toast");
    text(t, msg);
    t.className = "show" + (isErr ? " err" : "");
    clearTimeout(toast.timer);
    toast.timer = setTimeout(function () { t.className = ""; }, 3500);
  }

  // ---- JSON-RPC over postMessage (MCP Apps) ---------------------------------
  function post(msg) { window.parent.postMessage(msg, "*"); }
  function notify(method, params) { post({ jsonrpc: "2.0", method: method, params: params || {} }); }
  function request(method, params) {
    var id = nextId++;
    return new Promise(function (resolve, reject) {
      var timer = setTimeout(function () {
        pending.delete(id);
        reject(new Error(method + " timed out"));
      }, 60000);
      pending.set(id, { resolve: resolve, reject: reject, timer: timer });
      post({ jsonrpc: "2.0", id: id, method: method, params: params || {} });
    });
  }
  window.addEventListener("message", function (event) {
    if (event.source !== window.parent) return;
    var msg = event.data;
    if (!msg || typeof msg !== "object" || msg.jsonrpc !== "2.0") return;
    if (msg.id != null && !msg.method) {
      var p = pending.get(msg.id);
      if (!p) return;
      pending.delete(msg.id);
      clearTimeout(p.timer);
      if (msg.error) p.reject(new Error(msg.error.message || "Host error"));
      else p.resolve(msg.result);
      return;
    }
    if (msg.method === "ui/notifications/tool-result") {
      applyToolResult(msg.params);
    } else if (msg.method === "ui/resource-teardown" && msg.id != null) {
      post({ jsonrpc: "2.0", id: msg.id, result: {} });
    } else if (msg.method === "ping" && msg.id != null) {
      post({ jsonrpc: "2.0", id: msg.id, result: {} });
    }
  });

  // `kind` names the console button that made the call. Results the host pushes
  // have no kind: they only count when they are console state (`resource_uri`),
  // so another tool's `versions` or `project` key can never replace the console's.
  function applyToolResult(result, kind) {
    if (!result || typeof result !== "object") return;
    var data = result.structuredContent;
    if (data && typeof data === "object" && !Array.isArray(data)) {
      var isConsole = data.resource_uri === CONSOLE_URI;
      if (kind === "diff") {
        if (!result.isError && data.ok !== false) diffState = data;
      } else if (kind === "job_cancel" && !isConsole) {
        if (!result.isError) {
          if (Array.isArray(data.jobs)) state.jobs = data.jobs;
          else {
            var jobUpdate = data.job && typeof data.job === "object" ? data.job : data;
            if (jobUpdate && jobUpdate.job_id != null) mergeJob(jobUpdate);
          }
        }
      } else if ((kind === "take_keep" || kind === "take_discard") && !isConsole) {
        if (!result.isError && data.ok !== false && Array.isArray(data.takes)) {
          state.takes = data.takes;
        }
      } else if (kind === "refresh" || isConsole) {
        var keys = ["project", "bridge", "versions", "energy", "meters", "morph", "journal",
                    "ab_audio", "takes", "jobs"];
        var optionalKeys = ["ab_audio", "takes", "energy", "meters", "morph", "jobs"];
        keys.forEach(function (k) { if (k in data) state[k] = data[k]; });
        if (isConsole) {
          optionalKeys.forEach(function (k) { if (!(k in data)) delete state[k]; });
        }
        if (data.tools && typeof data.tools === "object") {
          state.tools = state.tools || {};
          for (var t in data.tools) if (typeof data.tools[t] === "string") state.tools[t] = data.tools[t];
          // Replace, never merge: switching compact -> flat must drop the stale router actions.
          var acts = data.tool_actions && typeof data.tool_actions === "object" ? data.tool_actions : {};
          state.tool_actions = {};
          for (var a in acts) if (typeof acts[a] === "string") state.tool_actions[a] = acts[a];
        }
      }
      if ((kind || isConsole) && data.journal_entry && typeof data.journal_entry === "object") {
        state.journal = [data.journal_entry].concat(Array.isArray(state.journal) ? state.journal : []);
      }
    }
    if (result.isError) {
      var first = Array.isArray(result.content) && result.content[0];
      toast((first && first.text) || "Tool call failed", true);
    }
    render();
  }

  var COMPACT_ACTIONS = {
    refresh: "session_console",
    diff: "version_diff",
    rollback: "version_rollback",
    morph: "patch_morph",
    checkpoint_rollback: "rollback",
    take_keep: "take_keep",
    take_discard: "take_discard",
    job_cancel: "job_cancel"
  };

  function resolveToolCall(kind, rawArgs) {
    var name = (state.tools && state.tools[kind]) || V2_TOOLS[kind];
    if (!name) return null;
    var actions = state.tool_actions || {};
    var routerAction = typeof actions[kind] === "string" && actions[kind] ? actions[kind] : null;
    if (!routerAction && (name === "fl_project" || name === "fl_plugins")) {
      routerAction = COMPACT_ACTIONS[kind] || null;
    }
    var p = state.project || {};
    var args = Object.assign({}, rawArgs || {});
    if (kind === "refresh") {
      if (p.path && !("project_path" in args)) args.project_path = p.path;
    } else if (kind === "diff" && (name === "project_version_diff" || routerAction === "version_diff")) {
      args = {
        project_path: p.path || "",
        version_a: args.against || "v0001",
        version_b: args.version || "head"
      };
    } else if (kind === "rollback" && (name === "project_version_rollback" || routerAction === "version_rollback")) {
      args = {
        project_path: p.path || "",
        version_id: args.version || ""
      };
    } else if (kind === "morph" && (name === "plugin_patch_morph" || routerAction === "patch_morph")) {
      var m = state.morph || {};
      args = {
        action: "morph",
        snapshot_a: args.from || "",
        snapshot_b: args.to || "",
        t: args.amount,
        dry_run: false
      };
      // Send the morph to the plugin the snapshots were taken from, not the tool's default channel 0.
      if (num(m.index) != null) args.index = m.index;
      if (num(m.slot) != null) args.slot = m.slot;
      if (m.location === "channel" || m.location === "mixer") args.location = m.location;
    }
    if (routerAction) {
      return { name: name, arguments: { action: routerAction, args: args } };
    }
    return { name: name, arguments: args };
  }

  function callTool(kind, args, label, quiet) {
    var req = resolveToolCall(kind, args);
    if (!req || busy) return Promise.resolve();
    var done = false;
    setBusy(true);
    return request("tools/call", req)
      .then(function (res) {
        applyToolResult(res, kind);
        if (!(res && res.isError)) {
          var sc = res && res.structuredContent;
          if (sc && typeof sc === "object" && sc.ok === false) {
            toast(sc.hint || sc.reason || sc.error || (label + " skipped"), true);
            return;
          }
          done = true;
          if (quiet) return;
          if (kind === "diff" && sc && typeof sc === "object" && sc.version_a && sc.version_b) {
            toast(sc.identical === true ? "Versions " + sc.version_a + " and " + sc.version_b + " are identical"
              : "Diff " + sc.version_a + " → " + sc.version_b + " shown below the timeline");
          } else if (kind === "rollback") {
            if (sc && sc.reloaded === true) {
              toast("Reloaded in FL Studio");
            } else if (sc && sc.reload_requested && sc.reloaded == null) {
              toast(sc.reload_note || "Reload requested — FL Studio has not confirmed the load yet");
            } else {
              toast((sc && sc.reload_note) ||
                "Restored — reopen the project in FL Studio (File > Recent files)");
            }
          } else if (kind === "take_keep") {
            if (sc && sc.fl_applied === false) {
              toast(sc.hint || ("Kept " + label + " (not applied in FL Studio)"), true);
            } else {
              toast("Kept " + label);
            }
          } else if (kind === "take_discard") {
            if (sc && sc.fl_applied === false) {
              toast(sc.hint || ("Discarded " + label + " (not applied in FL Studio)"), true);
            } else {
              toast("Discarded " + label);
            }
          } else if (kind === "job_cancel") {
            toast("Cancel requested for " + label);
          } else {
            toast(label + " done");
          }
        }
      })
      .catch(function (err) { toast(label + " failed: " + err.message, true); })
      .then(function () {
        setBusy(false);
        // A rollback or undo moves HEAD and the journal: reload them without replacing the toast.
        if (done && (kind === "rollback" || kind === "checkpoint_rollback")) {
          return callTool("refresh", {}, "Refresh", true).then(function () { return done; });
        }
        return done;
      });
  }

  function mergeJob(update) {
    var jobs = Array.isArray(state.jobs) ? state.jobs : [];
    jobs.forEach(function (j) {
      if (!j || typeof j !== "object" || String(j.job_id) !== String(update.job_id)) return;
      ["status", "progress", "message", "cancel_requested", "error"].forEach(function (k) {
        if (k in update) j[k] = update[k];
      });
    });
  }
  function setTakeStatus(id, status) {
    (Array.isArray(state.takes) ? state.takes : []).forEach(function (t) {
      if (t && typeof t === "object" && String(t.take_id) === String(id)) t.status = status;
    });
  }

  function setBusy(on) {
    busy = on;
    render();
  }

  // Two-step confirmation (sandboxed iframes often block window.confirm).
  // `key` is action + version id; the armed key survives re-renders for 4 s.
  function disarm() {
    clearTimeout(armedTimer);
    armedTimer = null;
    armedKey = null;
  }
  function armed(key, onConfirm) {
    if (armedKey === key) {
      disarm();
      render();
      onConfirm();
      return;
    }
    disarm();
    armedKey = key;
    armedTimer = setTimeout(function () { disarm(); render(); }, 4000);
    render();
  }
  function showArmed(button, key, label, description) {
    var on = armedKey === key && !button.disabled;
    if (on) button.classList.add("armed"); else button.classList.remove("armed");
    text(button, on ? "Confirm?" : label);
    button.setAttribute("aria-label", (on ? "Confirm " : "") + (description || label));
  }

  // ---- rendering -------------------------------------------------------------
  function renderHeader() {
    var p = state.project || {};
    text($("project-name"), p.name || "FL Studio session");
    $("project-name").title = p.path || "";
    var bpm = num(p.bpm);
    text($("bpm"), bpm == null ? "–" : (Math.round(bpm * 100) / 100));
    var key = [p.key, p.scale].filter(Boolean).join(" ");
    text($("key"), key || "–");
  }

  function renderBridge() {
    var b = state.bridge || {};
    var pill = $("bridge");
    var cls = busy ? "busy" : b.connected === true ? "ok" : b.connected === false ? "bad" : "";
    pill.className = "pill" + (cls ? " " + cls : "");
    text(pill, busy ? "Working…" : (b.status || (b.connected ? "Bridge connected" : b.connected === false ? "Bridge offline" : "Bridge unknown")));
  }

  function renderVersions() {
    var list = $("versions");
    var focusedKey = document.activeElement && document.activeElement.dataset && document.activeElement.dataset.rollbackKey;
    list.replaceChildren();
    var versions = Array.isArray(state.versions) ? state.versions : [];
    if (!versions.length) { list.appendChild(make("li", "empty", "No snapshots in .flmcp/versions yet.")); return; }
    versions.forEach(function (v) {
      if (!v || typeof v !== "object") return;
      var li = make("li", v.current ? "current" : "");
      var label = make("div", "vlabel");
      label.appendChild(make("div", null, v.label || v.id));
      var meta = [v.id, v.created].filter(Boolean).join(" · ");
      if (v.parent) meta += "  ← " + v.parent;
      label.appendChild(make("small", null, meta));
      li.appendChild(label);
      if (v.current) li.appendChild(make("span", "badge cur", "HEAD"));
      var ops = num(v.ops);
      if (ops) {
        var opsBadge = make("span", "badge", ops + (ops === 1 ? " op" : " ops"));
        opsBadge.title = v.ops_summary || "";
        li.appendChild(opsBadge);
      }
      var d = v.diff || {};
      if (num(d.added)) li.appendChild(make("span", "badge add", "+" + d.added));
      if (num(d.removed)) li.appendChild(make("span", "badge del", "−" + d.removed));
      if (num(d.changed)) li.appendChild(make("span", "badge chg", "~" + d.changed));
      var diff = make("button", null, "Diff");
      diff.type = "button";
      diff.setAttribute("aria-label", "Diff " + v.id + (v.parent ? " against " + v.parent : ""));
      diff.setAttribute("aria-controls", "diff-view");
      // A root version has no parent to diff against.
      diff.disabled = busy || !v.parent;
      if (!v.parent) diff.title = "First version: nothing to diff against";
      diff.addEventListener("click", function () {
        if (!v.parent) return;
        callTool("diff", { version: v.id, against: v.parent }, "Diff");
      });
      var rb = make("button", "danger", "Rollback");
      rb.type = "button";
      rb.disabled = busy || !!v.current;
      var rbKey = "rollback:" + v.id;
      rb.dataset.rollbackKey = rbKey;
      showArmed(rb, rbKey, "Rollback", "Rollback to " + v.id);
      rb.addEventListener("click", function () {
        armed(rbKey, function () { callTool("rollback", { version: v.id }, "Rollback"); });
      });
      li.appendChild(diff);
      li.appendChild(rb);
      list.appendChild(li);
      // Arming rebuilds the row. Keep keyboard focus on the confirmation.
      if (focusedKey === rbKey && !rb.disabled) rb.focus();
    });
  }

  function diffRow(root, key, value) {
    var row = make("div", "drow");
    row.appendChild(make("span", "dkey", key));
    row.appendChild(make("span", "dval", value));
    root.appendChild(row);
  }
  function shown(v) { return v == null || v === "" ? "(none)" : String(v); }
  function itemNames(items, byIndex) {
    var out = items.slice(0, 4).map(function (it) {
      if (!it || typeof it !== "object") return "?";
      return !byIndex && it.name != null && it.name !== "" ? String(it.name) : "#" + it.index;
    });
    if (items.length > 4) out.push("+" + (items.length - 4) + " more");
    return out.join(", ");
  }
  function indexedSummary(d) {
    if (!d || typeof d !== "object") return "";
    var parts = [];
    var added = Array.isArray(d.added) ? d.added : [];
    var removed = Array.isArray(d.removed) ? d.removed : [];
    var changed = Array.isArray(d.changed) ? d.changed : [];
    if (added.length) parts.push("+" + added.length + " added (" + itemNames(added) + ")");
    if (removed.length) parts.push("−" + removed.length + " removed (" + itemNames(removed) + ")");
    if (changed.length) parts.push("~" + changed.length + " changed (" + itemNames(changed, true) + ")");
    return parts.join("; ");
  }

  // ---- musical diff (flp_writer.diff_flp) ------------------------------------
  var RICH_DIFF_KEYS = ["byte_identical", "musically_identical", "unclassified_binary_changes", "mixer_fx_slots",
    "mixer_routing", "automation_envelopes", "automation_links", "pattern_notes", "time_signature",
    "changed_event_ids"];

  // Read-only summary of the last Diff reply, built from text nodes only.
  function renderDiff() {
    var root = $("diff-view");
    root.replaceChildren();
    var d = diffState;
    if (!d || typeof d !== "object") { root.hidden = true; return; }
    root.hidden = false;
    root.appendChild(make("div", "dhead", shown(d.version_a) + " → " + shown(d.version_b)));
    var rich = RICH_DIFF_KEYS.some(function (k) { return k in d; });
    if (d.identical === true || (rich && d.byte_identical === true)) {
      root.appendChild(make("div", "empty", "Identical"));
      return;
    }
    var binaryOnly = d.unclassified_binary_changes === true ||
      (d.byte_identical === false && d.musically_identical === true);
    if (rich) {
      var badges = make("div", "dbadges");
      var nBadges = 0;
      if (d.musically_identical === false) { badges.appendChild(make("span", "badge chg", "Musical Changes")); nBadges++; }
      if (binaryOnly) { badges.appendChild(make("span", "badge del", "Binary-Only Changes")); nBadges++; }
      if (nBadges) root.appendChild(badges);
    }
    var rows = 0;
    var meta = d.metadata && typeof d.metadata === "object" ? d.metadata : {};
    Object.keys(meta).forEach(function (field) {
      var ch = meta[field] && typeof meta[field] === "object" ? meta[field] : {};
      var value = shown(ch.before) + " → " + shown(ch.after);
      if (field === "tempo" && num(ch.before) != null && num(ch.after) != null) {
        var delta = Math.round((ch.after - ch.before) * 1000) / 1000;
        value += " (" + (delta > 0 ? "+" : "") + delta + " BPM)";
      }
      diffRow(root, field === "tempo" ? "Tempo" : field, value);
      rows++;
    });
    [["Channels", d.channels], ["Patterns", d.patterns], ["Mixer tracks", d.mixer_tracks]].forEach(function (pair) {
      var summary = indexedSummary(pair[1]);
      if (summary) { diffRow(root, pair[0], summary); rows++; }
    });
    var clipsAdded = 0, clipsRemoved = 0, markers = [], tracks = 0, other = [];
    (Array.isArray(d.arrangements) ? d.arrangements : []).forEach(function (a) {
      if (!a || typeof a !== "object") return;
      var hit = false;
      if (num(a.clips_added_count)) { clipsAdded += a.clips_added_count; hit = true; }
      if (num(a.clips_removed_count)) { clipsRemoved += a.clips_removed_count; hit = true; }
      if (num(a.markers_before) != null && num(a.markers_after) != null && a.markers_before !== a.markers_after) {
        markers.push(a.markers_before + " → " + a.markers_after);
        hit = true;
      } else if (a.markers_changed === true) {
        markers.push("edited");
        hit = true;
      }
      if (a.tracks_changed) { tracks++; hit = true; }
      if (!hit) other.push("#" + a.index);
    });
    if (clipsAdded || clipsRemoved) { diffRow(root, "Clips", "+" + clipsAdded + " added; −" + clipsRemoved + " removed"); rows++; }
    if (markers.length) { diffRow(root, "Markers", markers.join(", ")); rows++; }
    if (tracks) { diffRow(root, "Playlist tracks", "names or settings changed"); rows++; }
    if (other.length) { diffRow(root, "Arrangements", other.join(", ") + " changed"); rows++; }
    if (rich) {
      rows += diffSection(root, "Time signature", timeSignatureRows(d.time_signature));
      rows += diffSection(root, "Pattern notes", patternNoteRows(d.pattern_notes));
      rows += diffSection(root, "Mixer FX slots", fxSlotRows(d.mixer_fx_slots, d.mixer_params_changed === true));
      rows += diffSection(root, "Mixer routing", mixerRoutingRows(d.mixer_routing));
      rows += diffSection(root, "Automation", automationRows(d.automation_envelopes));
      rows += diffSection(root, "Automation links", automationLinkRows(d.automation_links));
      if (binaryOnly) {
        var ids = Array.isArray(d.changed_event_ids) ? d.changed_event_ids : [];
        rows += diffSection(root, "Binary-only", [["Events", ids.length
          ? "FLP event ids " + capList(ids.map(String), 12) + " differ; no musical field explains them"
          : "bytes differ; no musical field explains them"]]);
      }
    }
    if (!rows) root.appendChild(make("div", "empty", "No structural changes reported."));
  }

  function capList(parts, max) {
    var out = parts.slice(0, max);
    if (parts.length > max) out.push("+" + (parts.length - max) + " more");
    return out.join(", ");
  }
  function capCountList(parts, max, total) {
    var out = parts.slice(0, max);
    var extra = Math.max(parts.length, num(total) || 0) - out.length;
    if (extra > 0) out.push("+" + extra + " more");
    return out.join(", ");
  }
  function trackLabel(i) {
    return i === 0 ? "Master" : (num(i) != null ? "Insert " + i : "track ?");
  }
  function diffSection(root, title, rowList) {
    if (!rowList.length) return 0;
    root.appendChild(make("div", "dsub", title));
    rowList.forEach(function (r) { diffRow(root, r[0], r[1]); });
    return rowList.length;
  }
  function sig(v) {
    if (Array.isArray(v) && v.length >= 2 && v[0] != null && v[1] != null) return v[0] + "/" + v[1];
    if (v && typeof v === "object" && v.numerator != null && v.denominator != null) return v.numerator + "/" + v.denominator;
    return shown(v);
  }
  function timeSignatureRows(ts) {
    if (!ts || typeof ts !== "object" || ts.changed !== true) return [];
    var out = [];
    var before = sig(ts.before), after = sig(ts.after);
    if (before !== after) out.push(["Project", before + " → " + after]);
    var mb = Array.isArray(ts.markers_before) ? ts.markers_before : [];
    var ma = Array.isArray(ts.markers_after) ? ts.markers_after : [];
    if (JSON.stringify(mb) !== JSON.stringify(ma)) {
      var list = ma.map(function (m) {
        if (!m || typeof m !== "object") return "?";
        var at = num(m.position_ticks) != null ? " @ tick " + m.position_ticks : "";
        return sig([m.numerator, m.denominator]) + at;
      });
      out.push(["Markers", mb.length + " → " + ma.length + " meter markers" + (list.length ? " (" + capList(list, 4) + ")" : "")]);
    }
    if (!out.length) out.push(["Meter", "changed"]);
    return out;
  }
  function patternNoteRows(list) {
    if (!Array.isArray(list)) return [];
    var rowsOut = list.slice(0, 8).map(function (p) {
      if (!p || typeof p !== "object") return ["Pattern ?", "changed"];
      var parts = [];
      if (num(p.added_count)) parts.push("+" + p.added_count + " added");
      if (num(p.removed_count)) parts.push("−" + p.removed_count + " removed");
      if (num(p.changed_count)) parts.push("~" + p.changed_count + " changed");
      if (p.reordered === true) parts.push("reordered");
      var value = parts.length ? parts.join(", ") : "changed";
      if (num(p.notes_before) != null && num(p.notes_after) != null) value += " (" + p.notes_before + " → " + p.notes_after + " notes)";
      return ["Pattern " + shown(p.index), value];
    });
    if (list.length > 8) rowsOut.push(["…", "+" + (list.length - 8) + " more patterns"]);
    return rowsOut;
  }
  function slotPlugin(slots, index) {
    var hit = (Array.isArray(slots) ? slots : []).filter(function (s) { return s && s.slot === index; })[0];
    return hit && hit.plugin ? String(hit.plugin) : "slot " + index;
  }
  function fxSlotRows(list, paramsChanged) {
    var rowsOut = [];
    (Array.isArray(list) ? list : []).slice(0, 8).forEach(function (t) {
      if (!t || typeof t !== "object") return;
      var parts = [];
      (Array.isArray(t.slots_added) ? t.slots_added : []).forEach(function (s) {
        parts.push("slot " + s + " added (" + slotPlugin(t.after, s) + ")");
      });
      (Array.isArray(t.slots_removed) ? t.slots_removed : []).forEach(function (s) {
        parts.push("slot " + s + " removed (" + slotPlugin(t.before, s) + ")");
      });
      (Array.isArray(t.plugins_changed) ? t.plugins_changed : []).forEach(function (s) {
        parts.push("slot " + s + ": " + slotPlugin(t.before, s) + " → " + slotPlugin(t.after, s));
      });
      (Array.isArray(t.states_changed) ? t.states_changed : []).forEach(function (s) {
        parts.push("slot " + s + " settings changed (" + slotPlugin(t.after, s) + ")");
      });
      var key = t.index === 0 ? "Master" : "Insert " + shown(t.index);
      var name = t.name != null && t.name !== "" ? String(t.name) + ": " : "";
      rowsOut.push([key, name + (parts.length ? capList(parts, 4) : "slots changed")]);
    });
    if (Array.isArray(list) && list.length > 8) rowsOut.push(["…", "+" + (list.length - 8) + " more tracks"]);
    if (paramsChanged) rowsOut.push(["Mixer params", "levels, routing or track settings changed"]);
    return rowsOut;
  }
  function envName(e) {
    if (!e || typeof e !== "object") return "?";
    var name = e.name != null && e.name !== "" ? e.name : (e.name_after != null && e.name_after !== "" ? e.name_after : null);
    return name != null ? String(name) : "channel " + shown(e.channel);
  }
  function automationRows(a) {
    if (!a || typeof a !== "object") return [];
    var out = [];
    var added = Array.isArray(a.added) ? a.added : [];
    var removed = Array.isArray(a.removed) ? a.removed : [];
    var changed = Array.isArray(a.changed) ? a.changed : [];
    if (added.length) out.push(["Added", capList(added.map(envName), 4)]);
    if (removed.length) out.push(["Removed", capList(removed.map(envName), 4)]);
    if (changed.length) {
      out.push(["Changed", capList(changed.map(function (c) {
        var what = [];
        var pc = c && c.point_count && typeof c.point_count === "object" ? c.point_count : {};
        if (num(pc.before) != null && num(pc.after) != null && pc.before !== pc.after) what.push(pc.before + " → " + pc.after + " points");
        if (c && c.values_changed) what.push("values");
        if (c && c.curve_changed) what.push("curve");
        if (c && c.header_or_tail_changed) what.push("settings");
        return envName(c) + (what.length ? " (" + what.join(", ") + ")" : "");
      }), 4)]);
    }
    if (a.error) out.push(["Error", String(a.error)]);
    return out;
  }
  function fmtSendLevel(v) {
    return num(v) != null ? Math.round(v * 100) + "%" : "default";
  }
  function routeLabel(rt) {
    if (!rt || typeof rt !== "object") return "?";
    var base = trackLabel(rt.src) + " → " + trackLabel(rt.dst);
    if (rt.sidechain === true) return base + " (sidechain)";
    if (num(rt.level) != null) return base + " (" + Math.round(rt.level * 100) + "%)";
    return base;
  }
  function mixerRoutingRows(r) {
    if (!r || typeof r !== "object") return [];
    var out = [];
    var added = Array.isArray(r.added) ? r.added : [];
    var removed = Array.isArray(r.removed) ? r.removed : [];
    var changed = Array.isArray(r.changed) ? r.changed : [];
    if (added.length || num(r.added_count)) {
      out.push(["Added", added.length ? capCountList(added.map(routeLabel), 4, r.added_count)
        : r.added_count + " routes"]);
    }
    if (removed.length || num(r.removed_count)) {
      out.push(["Removed", removed.length ? capCountList(removed.map(routeLabel), 4, r.removed_count)
        : r.removed_count + " routes"]);
    }
    if (changed.length || num(r.changed_count)) {
      out.push(["Changed", changed.length ? capCountList(changed.map(function (c) {
        if (!c || typeof c !== "object") return "?";
        var what = [];
        var ch = c.changes && typeof c.changes === "object" ? c.changes : {};
        if (ch.sidechain && typeof ch.sidechain === "object") {
          what.push(ch.sidechain.after ? "sidechain on" : "sidechain off");
        }
        if (ch.level && typeof ch.level === "object") {
          what.push("level " + fmtSendLevel(ch.level.before) + " → " + fmtSendLevel(ch.level.after));
        }
        return trackLabel(c.src) + " → " + trackLabel(c.dst) + (what.length ? " (" + what.join(", ") + ")" : "");
      }), 4, r.changed_count) : r.changed_count + " routes"]);
    }
    if (r.error) out.push(["Error", String(r.error)]);
    return out;
  }
  function linkLabel(lk) {
    if (!lk || typeof lk !== "object") return "?";
    var src = lk.source_kind === "automation_clip" && num(lk.channel_index) != null
      ? "Clip ch " + lk.channel_index
      : (lk.source_kind ? String(lk.source_kind).replace(/_/g, " ") : "source " + shown(lk.source_id));
    var target = lk.kind ? String(lk.kind).replace(/_/g, " ") : "param " + shown(lk.param_id);
    var loc = [];
    if (num(lk.track) != null) {
      loc.push(trackLabel(lk.track) + (num(lk.dst) != null ? " → " + trackLabel(lk.dst) : ""));
      if (num(lk.slot) != null) loc.push("slot " + lk.slot);
      if (num(lk.param) != null) loc.push("param " + lk.param);
    } else if (num(lk.channel) != null) {
      loc.push("ch " + lk.channel);
      if (num(lk.param) != null) loc.push("param " + lk.param);
    }
    if (loc.length) target += " (" + loc.join(" ") + ")";
    return src + " → " + target;
  }
  function automationLinkRows(al) {
    if (!al || typeof al !== "object") return [];
    var out = [];
    var added = Array.isArray(al.added) ? al.added : [];
    var removed = Array.isArray(al.removed) ? al.removed : [];
    var changed = Array.isArray(al.changed) ? al.changed : [];
    if (added.length || num(al.added_count)) {
      out.push(["Added", added.length ? capCountList(added.map(linkLabel), 4, al.added_count)
        : al.added_count + " links"]);
    }
    if (removed.length || num(al.removed_count)) {
      out.push(["Removed", removed.length ? capCountList(removed.map(linkLabel), 4, al.removed_count)
        : al.removed_count + " links"]);
    }
    if (changed.length || num(al.changed_count)) {
      out.push(["Changed", changed.length ? capCountList(changed.map(function (c) {
        if (!c || typeof c !== "object") return "?";
        var fields = c.changes && typeof c.changes === "object" ? Object.keys(c.changes) : [];
        return linkLabel(c) + (fields.length ? " (" + capList(fields, 4) + ")" : "");
      }), 4, al.changed_count) : al.changed_count + " links"]);
    }
    if (al.error) out.push(["Error", String(al.error)]);
    return out;
  }

  function renderEnergy() {
    var root = $("energy");
    root.replaceChildren();
    var e = state.energy || {};
    var cur = (Array.isArray(e.current) ? e.current : []).filter(function (p) { return p && num(p.bar) != null && num(p.lufs) != null; });
    var ref = (Array.isArray(e.reference) ? e.reference : []).filter(function (p) { return p && num(p.bar) != null && num(p.lufs) != null; });
    var sections = Array.isArray(e.sections) ? e.sections : [];
    var W = 640, H = 200, L = 40, R = 8, T = 10, B = 24;
    var maxBar = 1;
    cur.concat(ref).forEach(function (p) { maxBar = Math.max(maxBar, p.bar); });
    sections.forEach(function (s) { if (s && num(s.end_bar) != null) maxBar = Math.max(maxBar, s.end_bar); });
    var lo = -36, hi = 0;
    cur.concat(ref).forEach(function (p) { lo = Math.min(lo, Math.floor(p.lufs / 6) * 6); });
    function x(bar) { return L + (bar / maxBar) * (W - L - R); }
    function y(l) { return T + (1 - (Math.max(lo, Math.min(hi, l)) - lo) / (hi - lo)) * (H - T - B); }
    sections.forEach(function (s, i) {
      if (!s || num(s.start_bar) == null || num(s.end_bar) == null) return;
      root.appendChild(svg("rect", { x: x(s.start_bar), y: T, width: Math.max(0, x(s.end_bar) - x(s.start_bar)),
        height: H - T - B, fill: i % 2 ? "#1d2026" : "#22262d" }));
      root.appendChild(svg("text", { x: x(s.start_bar) + 4, y: T + 12, fill: "#8b939e", "font-size": 10 }, s.name || ""));
    });
    for (var g = lo; g <= hi; g += 6) {
      root.appendChild(svg("line", { x1: L, x2: W - R, y1: y(g), y2: y(g), stroke: "#2c3138", "stroke-width": 1 }));
      root.appendChild(svg("text", { x: L - 6, y: y(g) + 3, fill: "#8b939e", "font-size": 10, "text-anchor": "end" }, g));
    }
    if (num(e.target_lufs) != null) {
      root.appendChild(svg("line", { x1: L, x2: W - R, y1: y(e.target_lufs), y2: y(e.target_lufs),
        stroke: "#4cc38a", "stroke-dasharray": "2 4", "stroke-width": 1 }));
    }
    function line(points, color, dash) {
      if (points.length < 2) return;
      var pts = points.slice().sort(function (a, b) { return a.bar - b.bar; })
        .map(function (p) { return x(p.bar).toFixed(1) + "," + y(p.lufs).toFixed(1); }).join(" ");
      var attrs = { points: pts, fill: "none", stroke: color, "stroke-width": 2, "stroke-linejoin": "round" };
      if (dash) attrs["stroke-dasharray"] = dash;
      root.appendChild(svg("polyline", attrs));
    }
    line(ref, "#5ab0f0", "6 4");
    line(cur, "#f29b38");
    root.appendChild(svg("text", { x: W - R, y: H - 6, fill: "#8b939e", "font-size": 10, "text-anchor": "end" },
      e.axis_unit === "sec" ? Math.round(maxBar) + " s" : "bar " + Math.round(maxBar)));
    if (!cur.length && !ref.length) {
      root.appendChild(svg("text", { x: W / 2, y: H / 2, fill: "#8b939e", "font-size": 12, "text-anchor": "middle" }, "No loudness analysis yet"));
    }
  }

  function gauge(id, value, fmt, frac, color) {
    text($("g-" + id), value == null ? "–" : fmt(value));
    var fill = $("f-" + id);
    fill.style.width = value == null ? "0" : Math.round(Math.max(0, Math.min(1, frac)) * 100) + "%";
    fill.style.background = color;
  }

  function renderMeters() {
    var m = state.meters || {};
    var lufs = num(m.lufs_integrated), tp = num(m.true_peak_db), corr = num(m.correlation);
    gauge("lufs", lufs, function (v) { return v.toFixed(1); }, lufs == null ? 0 : (lufs + 30) / 30,
      lufs != null && lufs > -7 ? "var(--warn)" : "var(--ok)");
    gauge("tp", tp, function (v) { return (v > 0 ? "+" : "") + v.toFixed(1); }, tp == null ? 0 : (tp + 12) / 15,
      tp != null && tp > -1 ? "var(--bad)" : "var(--ok)");
    gauge("corr", corr, function (v) { return v.toFixed(2); }, corr == null ? 0 : (corr + 1) / 2,
      corr != null && corr < 0 ? "var(--bad)" : corr != null && corr < 0.3 ? "var(--warn)" : "var(--ok)");
  }

  function renderMorph() {
    var m = state.morph || {};
    text($("morph-from"), m.from || "Snapshot A");
    text($("morph-to"), m.to || "Snapshot B");
    var amount = num(m.amount);
    if (amount != null && !renderMorph.touched) {
      $("morph").value = String(Math.round(Math.max(0, Math.min(1, amount)) * 20) * 5);
    }
    text($("morph-out"), $("morph").value + "%");
  }

  function renderJournal() {
    var list = $("journal");
    list.replaceChildren();
    var items = Array.isArray(state.journal) ? state.journal.slice(0, 50) : [];
    if (!items.length) { list.appendChild(make("li", "empty", "No actions recorded.")); return; }
    items.forEach(function (j) {
      if (!j || typeof j !== "object") return;
      var li = make("li", j.ok === false ? "fail" : "");
      li.appendChild(make("time", null, j.time || ""));
      li.appendChild(make("span", "tool", j.tool || ""));
      li.appendChild(make("span", null, j.summary || ""));
      list.appendChild(li);
    });
  }

  // ---- A / B audition -----------------------------------------------------------
  function abState() { return state.ab_audio && typeof state.ab_audio === "object" ? state.ab_audio : {}; }
  function abUri(side) { var ab = abState(); return audioUri(side === "a" ? ab.before_uri : ab.after_uri); }
  function abEl(side) { return $(side === "a" ? "ab-a" : "ab-b"); }
  function isPlaying(el) { return !!el && el.paused === false && el.ended !== true; }
  function clearPendingSeek(el) {
    if (!el) return;
    var prev = pendingSeek.get(el);
    if (prev) {
      if (el.removeEventListener) el.removeEventListener("loadedmetadata", prev.fn);
      prev.cancelled = true;
      pendingSeek.delete(el);
    }
  }
  function unloadAudio(el) {
    if (!el) return;
    clearPendingSeek(el);
    if (el.pause) el.pause();
    if (el.removeAttribute) el.removeAttribute("src");
    else el.src = "";
    if (el.load) el.load();
  }
  function pauseTakeAudios(exceptEl) {
    takeAudio.forEach(function (v) {
      var el = v && v.el;
      if (el && el !== exceptEl && el.pause && el.paused === false) el.pause();
    });
  }
  function pauseABAudios() {
    var changed = false;
    ["a", "b"].forEach(function (side) {
      var el = abEl(side);
      if (el && el.pause && el.paused === false) {
        el.pause();
        changed = true;
      }
    });
    if (changed) renderAB();
  }
  function applySeek(el, t) {
    var d = num(el.duration);
    if (d != null && d > 0) t = Math.min(t, Math.max(0, d - 0.05));
    try { el.currentTime = Math.max(0, t); } catch (e) { /* not seekable yet */ }
  }
  function seek(el, t) {
    clearPendingSeek(el);
    if (typeof el.readyState === "number" && el.readyState < 1) {
      var entry = { cancelled: false, fn: null };
      entry.fn = function () {
        if (entry.cancelled) return;
        clearPendingSeek(el);
        applySeek(el, t);
      };
      pendingSeek.set(el, entry);
      if (el.addEventListener) el.addEventListener("loadedmetadata", entry.fn, { once: true });
      return;
    }
    applySeek(el, t);
  }
  function startPlayback(el) {
    var p = el.play && el.play();
    if (p && typeof p.catch === "function") {
      p.catch(function (err) { toast("Playback blocked: " + ((err && err.message) || "the host refused audio"), true); renderAB(); });
    }
  }
  // Play one side. Switching sides starts the new one where the last one was,
  // so A and B are compared at the same point of the music.
  function playSide(side) {
    if (!abUri(side)) return;
    var el = abEl(side), other = abEl(side === "a" ? "b" : "a");
    if (isPlaying(el)) {
      el.pause();
      abLast = side;
      renderAB();
      return;
    }
    if (abLast && abLast !== side) {
      var prev = abEl(abLast);
      var t = prev && prev.ended === true ? 0 : num(prev && prev.currentTime);
      if (t != null) seek(el, t);
    } else if (el.ended === true) {
      seek(el, 0);
    }
    if (other && other.pause && other.paused === false) other.pause();
    pauseTakeAudios();
    abLast = side;
    startPlayback(el);
    renderAB();
  }
  function toggleAB() {
    if (!abUri("a") || !abUri("b")) return;
    if (isPlaying(abEl("a"))) playSide("b");
    else if (isPlaying(abEl("b"))) playSide("a");
    else playSide(abLast === "a" ? "b" : "a");
  }
  function signed(v, digits) { return (v > 0 ? "+" : "") + v.toFixed(digits); }
  function renderAB() {
    var ab = abState();
    var uris = { a: abUri("a"), b: abUri("b") };
    $("ab-panel").hidden = !(uris.a || uris.b);
    ["a", "b"].forEach(function (side) {
      if (abSrc[side] === uris[side]) return;
      var el = abEl(side);
      clearPendingSeek(el);
      if (el.pause) el.pause();
      abSrc[side] = uris[side];
      if (uris[side]) el.src = uris[side];
      else if (el.removeAttribute) el.removeAttribute("src");
      if (el.load) el.load();
      abLast = null;
    });
    var names = [ab.label, [ab.before_name, ab.after_name].filter(Boolean).join(" → ")].filter(Boolean);
    text($("ab-label"), names.join(" · "));
    [["a", "ab-play-a", "Play A (Before)", "Pause A (Before)"], ["b", "ab-play-b", "Play B (After)", "Pause B (After)"]]
      .forEach(function (cfg) {
        var btn = $(cfg[1]);
        var on = isPlaying(abEl(cfg[0]));
        btn.disabled = !uris[cfg[0]];
        text(btn, on ? cfg[3] : cfg[2]);
        btn.setAttribute("aria-label", on ? cfg[3] : cfg[2]);
        btn.setAttribute("aria-pressed", on ? "true" : "false");
        if (on) btn.classList.add("on"); else btn.classList.remove("on");
        btn.title = cfg[0] === "a" ? (ab.before_error || "") : (ab.after_error || "");
      });
    $("ab-toggle").disabled = !(uris.a && uris.b);
    var badges = $("ab-badges");
    badges.replaceChildren();
    function badge(cls, label, title) {
      var b = make("span", "badge" + (cls ? " " + cls : ""), label);
      if (title) b.title = title;
      badges.appendChild(b);
    }
    var bl = num(ab.before_lufs), al = num(ab.after_lufs), bt = num(ab.before_tp_db), at = num(ab.after_tp_db);
    if (bl != null) badge("", "A " + bl.toFixed(1) + " LUFS");
    if (al != null) badge("", "B " + al.toFixed(1) + " LUFS");
    var dl = num(ab.lufs_delta);
    if (dl == null && bl != null && al != null) dl = al - bl;
    if (dl != null) badge(Math.abs(dl) < 0.5 ? "ok" : "chg", "ΔLUFS " + signed(dl, 1), "Loudness change, After − Before");
    if (bt != null) badge(bt > -1 ? "bad" : "", "A TP " + signed(bt, 1) + " dBTP");
    if (at != null) badge(at > -1 ? "bad" : "", "B TP " + signed(at, 1) + " dBTP");
    var dt = num(ab.tp_delta);
    if (dt == null && bt != null && at != null) dt = at - bt;
    if (dt != null) badge(at != null && at > -1 ? "bad" : "ok", "ΔTP " + signed(dt, 1) + " dB", "True-peak change, After − Before");
    if (ab.before_truncated || ab.after_truncated) badge("", "preview clipped", "Only the first seconds are inlined");
  }

  // ---- takes & variations ---------------------------------------------------------
  function takePreview(take, uri) {
    var key = String(take.take_id);
    var cached = takeAudio.get(key);
    if (cached && cached.uri === uri) {
      cached.el.setAttribute("aria-label", "Preview " + (take.label || key));
      return cached.el;
    }
    if (cached) unloadAudio(cached.el);
    var el = make("audio");
    el.controls = true;
    el.preload = "none";
    el.src = uri;
    el.setAttribute("aria-label", "Preview " + (take.label || key));
    el.addEventListener("play", function () {
      pauseABAudios();
      pauseTakeAudios(el);
    });
    takeAudio.set(key, { uri: uri, el: el });
    return el;
  }
  function renderTakes() {
    var list = $("takes");
    var focusedKey = document.activeElement && document.activeElement.dataset && document.activeElement.dataset.takeKey;
    list.replaceChildren();
    var takes = (Array.isArray(state.takes) ? state.takes : []).filter(function (t) {
      return t && typeof t === "object" && t.take_id != null && t.take_id !== "";
    });
    $("takes-panel").hidden = !takes.length;
    var live = {};
    takes.slice(0, 48).forEach(function (t) {
      var id = String(t.take_id);
      var rawStatus = String(t.status || "pending").trim().toLowerCase();
      var status = TAKE_STATUSES[rawStatus] ? rawStatus : "pending";
      var isPending = status === "pending";
      var name = t.label || id;
      var li = make("li", isPending ? "" : "done");
      var label = make("div", "tlabel");
      label.appendChild(make("div", null, name));
      var meta = [t.kind, num(t.pattern_index) != null ? "pattern " + t.pattern_index : null,
        t.snapshot_name ? "snapshot " + t.snapshot_name : null].filter(Boolean).join(" · ");
      if (t.summary) meta += (meta ? " — " : "") + t.summary;
      if (meta) label.appendChild(make("small", null, meta));
      li.appendChild(label);
      var uri = audioUri(t.audio_uri);
      if (uri) { li.appendChild(takePreview(t, uri)); live[id] = true; }
      if (!isPending) {
        li.appendChild(make("span", "badge " + (status === "kept" ? "ok" : status === "discarded" ? "del" : ""), status));
      } else {
        var keep = make("button", "primary", "Keep");
        keep.type = "button";
        keep.disabled = busy;
        keep.setAttribute("aria-label", "Keep " + name);
        keep.dataset.takeKey = "keep:" + id;
        keep.addEventListener("click", function () {
          disarm();
          callTool("take_keep", { take_id: id }, name).then(function (ok) {
            if (ok) { setTakeStatus(id, "kept"); render(); }
          });
        });
        var discard = make("button", "danger", "Discard");
        discard.type = "button";
        discard.disabled = busy;
        var dKey = "discard:" + id;
        discard.dataset.takeKey = dKey;
        showArmed(discard, dKey, "Discard", "Discard " + name);
        discard.addEventListener("click", function () {
          armed(dKey, function () {
            callTool("take_discard", { take_id: id }, name).then(function (ok) {
              if (ok) { setTakeStatus(id, "discarded"); render(); }
            });
          });
        });
        li.appendChild(keep);
        li.appendChild(discard);
        list.appendChild(li);
        if (focusedKey === dKey && !discard.disabled) discard.focus();
        else if (focusedKey === "keep:" + id && !keep.disabled) keep.focus();
        return;
      }
      list.appendChild(li);
    });
    // Forget previews of takes that are gone.
    takeAudio.forEach(function (v, k) {
      if (!live[k]) {
        unloadAudio(v && v.el);
        takeAudio.delete(k);
      }
    });
  }

  // ---- background jobs --------------------------------------------------------------
  function jobPercent(j) {
    var status = String(j.status || "").toLowerCase();
    if (status === "completed") return 100;
    var p = num(j.progress);
    if (p == null) return null;
    return Math.round(Math.max(0, Math.min(100, p > 1 ? p : p * 100)));
  }
  function renderJobs() {
    var list = $("jobs");
    list.replaceChildren();
    var jobs = (Array.isArray(state.jobs) ? state.jobs : []).filter(function (j) {
      return j && typeof j === "object" && j.job_id != null && j.job_id !== "";
    });
    $("jobs-panel").hidden = !jobs.length;
    jobs.slice(0, 12).forEach(function (j) {
      var id = String(j.job_id);
      var status = String(j.status || "queued").toLowerCase();
      var active = status === "queued" || status === "running";
      var name = j.label || j.kind || id;
      var li = make("li");
      li.appendChild(make("span", "jname", name + (j.kind && j.label ? " · " + j.kind : "")));
      var badgeCls = status === "completed" ? "ok" : status === "failed" ? "bad" : status === "cancelled" ? "del" : "chg";
      var pct = jobPercent(j);
      li.appendChild(make("span", "badge " + badgeCls,
        status + (active && pct != null ? " " + pct + "%" : "") + (j.cancel_requested === true && active ? " · cancelling" : "")));
      if (active) {
        var cancel = make("button", "danger", "Cancel");
        cancel.type = "button";
        cancel.disabled = busy || j.cancel_requested === true;
        cancel.setAttribute("aria-label", "Cancel " + name);
        cancel.addEventListener("click", function () {
          callTool("job_cancel", { job_id: id }, name).then(function (ok) {
            if (ok) { mergeJob({ job_id: id, cancel_requested: true }); render(); }
          });
        });
        li.appendChild(cancel);
      } else {
        li.appendChild(make("span"));
      }
      var bar = make("div", "bar");
      var fill = make("div", "fill");
      fill.style.width = (pct == null ? 0 : pct) + "%";
      if (status === "failed") fill.style.background = "var(--bad)";
      else if (status === "completed") fill.style.background = "var(--ok)";
      bar.setAttribute("role", "progressbar");
      bar.setAttribute("aria-label", name + " progress");
      bar.setAttribute("aria-valuemin", "0");
      bar.setAttribute("aria-valuemax", "100");
      if (pct != null) bar.setAttribute("aria-valuenow", String(pct));
      bar.appendChild(fill);
      li.appendChild(bar);
      var msg = j.error || j.message;
      if (msg) li.appendChild(make("span", "jmsg", msg));
      list.appendChild(li);
    });
  }

  function render() {
    ["refresh", "checkpoint"].forEach(function (id) { $(id).disabled = busy; });
    var m = state.morph || {};
    var morphReady = !!(m.from && m.to);
    var apply = $("apply-morph");
    apply.disabled = busy || !morphReady;
    apply.title = morphReady
      ? "Morph " + (m.plugin || "the plugin") + " between " + m.from + " and " + m.to
      : "Save two patch snapshots of the same plugin first, then Refresh";
    showArmed($("checkpoint"), "checkpoint_rollback", "Undo Last Action");
    renderHeader(); renderBridge(); renderJobs(); renderAB(); renderTakes();
    renderVersions(); renderDiff(); renderEnergy(); renderMeters(); renderMorph(); renderJournal();
  }

  // ---- controls ---------------------------------------------------------------
  window.addEventListener("keydown", function (event) {
    if (event.key !== "Escape") return;
    if (armedKey) {
      disarm();
      render();
      return;
    }
    if (diffState) {
      diffState = null;
      render();
    }
  });
  // `a` / `b` audition the A/B pair, unless the user is typing or using a slider.
  window.addEventListener("keydown", function (event) {
    if (event.repeat) return;
    var key = typeof event.key === "string" ? event.key.toLowerCase() : "";
    if ((key !== "a" && key !== "b") || event.ctrlKey || event.metaKey || event.altKey) return;
    var target = event.target;
    var tag = target && typeof target.tagName === "string" ? target.tagName.toUpperCase() : "";
    if (tag === "INPUT" || tag === "TEXTAREA" || tag === "SELECT" || (target && target.isContentEditable)) return;
    if (!abUri(key)) return;
    if (typeof event.preventDefault === "function") event.preventDefault();
    playSide(key);
  });
  $("ab-play-a").addEventListener("click", function () { playSide("a"); });
  $("ab-play-b").addEventListener("click", function () { playSide("b"); });
  $("ab-toggle").addEventListener("click", toggleAB);
  ["a", "b"].forEach(function (side) {
    var el = abEl(side), other = abEl(side === "a" ? "b" : "a");
    el.addEventListener("play", function () {
      if (other && other.pause && other.paused === false) other.pause();
      pauseTakeAudios();
      renderAB();
    });
    ["pause", "ended"].forEach(function (ev) { el.addEventListener(ev, renderAB); });
  });
  $("refresh").addEventListener("click", function () { callTool("refresh", {}, "Refresh"); });
  $("morph").addEventListener("input", function () {
    renderMorph.touched = true;
    text($("morph-out"), $("morph").value + "%");
  });
  $("apply-morph").addEventListener("click", function () {
    var m = state.morph || {};
    if (!(m.from && m.to)) return;
    callTool("morph", { from: m.from || null, to: m.to || null, amount: Number($("morph").value) / 100 }, "Morph")
      .then(function () { renderMorph.touched = false; });
  });
  $("checkpoint").addEventListener("click", function () {
    armed("checkpoint_rollback", function () {
      callTool("checkpoint_rollback", { steps: 1, dry_run: false }, "Undo");
    });
  });

  render();
  if (typeof ResizeObserver === "function") {
    new ResizeObserver(function () {
      notify("ui/notifications/size-changed", { height: Math.ceil(document.documentElement.scrollHeight) });
    }).observe(document.body);
  }
  request("ui/initialize", {
    protocolVersion: PROTOCOL,
    appInfo: { name: "fLMCP Session Console", version: "1" },
    appCapabilities: {}
  }).then(function () { notify("ui/notifications/initialized", {}); })
    .catch(function () { /* standalone preview: no host */ });
})();
"""


def build_console_html(initial_state: dict[str, Any] | None = None) -> str:
    """Return the self-contained Session Console page with `initial_state` embedded safely."""
    state = _sanitize_state(initial_state)
    js = (_JS.replace("__PROTOCOL__", script_safe_json(MCP_APPS_PROTOCOL_VERSION))
          .replace("__CONSOLE_URI__", script_safe_json(CONSOLE_RESOURCE_URI))
          .replace("__V2_TOOLS__", script_safe_json(V2_DEFAULT_TOOLS)))
    return (
        "<!doctype html>\n"
        '<html lang="en">\n<head>\n<meta charset="utf-8">\n'
        '<meta name="viewport" content="width=device-width,initial-scale=1">\n'
        f"{CONSOLE_CSP_META}\n"
        "<title>fLMCP Session Console</title>\n"
        f"<style>{_CSS}</style>\n</head>\n<body>\n{_BODY}\n"
        f'<script type="application/json" id="flmcp-initial-state">{script_safe_json(state)}</script>\n'
        f"<script>{js}</script>\n</body>\n</html>\n"
    )
