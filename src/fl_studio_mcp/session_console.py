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
    tools    {refresh, diff, rollback, morph, checkpoint_rollback}   tool names to call

Live telemetry: analysis tools call `record_sections()` / `record_meters()` and the
console state tool merges `latest_telemetry()`, so the energy chart and the three
gauges show the most recent measurement made by this server process.
"""

from __future__ import annotations

import json
import math
import threading
from typing import Any

CONSOLE_RESOURCE_URI = "ui://flmcp/session-console"
CONSOLE_MIME_TYPE = "text/html;profile=mcp-app"
CONSOLE_MIME_TYPE_FALLBACK = "text/html"
CONSOLE_MIME_TYPES = (CONSOLE_MIME_TYPE, CONSOLE_MIME_TYPE_FALLBACK)
MCP_APPS_PROTOCOL_VERSION = "2026-01-26"

DEFAULT_TOOLS: dict[str, str] = {
    "refresh": "fl_session_console",
    "diff": "project_version_diff",
    "rollback": "project_version_rollback",
    "morph": "plugin_patch_morph",
    "checkpoint_rollback": "fl_rollback",
}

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


def latest_telemetry() -> dict[str, Any]:
    """A copy of the cached `energy` and `meters` (only the keys that were recorded)."""
    with _TELEMETRY_LOCK:
        out: dict[str, Any] = {}
        energy = _TELEMETRY.get("energy")
        if energy is not None:
            out["energy"] = {**json.loads(json.dumps(energy)), "target_lufs": _TELEMETRY.get("target_lufs")}
        meters = _TELEMETRY.get("meters")
        if meters is not None:
            out["meters"] = dict(meters)
    return out


def clear_telemetry() -> None:
    """Forget every cached measurement."""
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
        "_meta": {"ui": {"prefersBorder": True, "csp": {"connectDomains": [], "resourceDomains": []}}},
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
"""

_BODY = """
<header>
  <h1 id="project-name">FL Studio session</h1>
  <div class="stat"><span>BPM</span><b id="bpm">–</b></div>
  <div class="stat"><span>Key</span><b id="key">–</b></div>
  <span id="bridge" class="pill" role="status">Bridge unknown</span>
  <button id="refresh" type="button" aria-label="Refresh session state" title="Reload the session state">Refresh</button>
</header>
<main>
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
  var state = JSON.parse(document.getElementById("flmcp-initial-state").textContent || "{}");
  var nextId = 1;
  var pending = new Map();
  var busy = false;
  var diffState = null;
  // The armed two-click confirmation lives here, not on a button: every render
  // rebuilds the version rows, so a refresh between the clicks must not disarm it.
  var armedKey = null;
  var armedTimer = null;

  function $(id) { return document.getElementById(id); }
  function num(v) { return typeof v === "number" && isFinite(v) ? v : null; }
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
      } else if (kind === "refresh" || isConsole) {
        var keys = ["project", "bridge", "versions", "energy", "meters", "morph", "journal"];
        keys.forEach(function (k) { if (k in data) state[k] = data[k]; });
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
    checkpoint_rollback: "rollback"
  };

  function resolveToolCall(kind, rawArgs) {
    var name = state.tools && state.tools[kind];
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
            toast(sc.hint || sc.error || (label + " skipped"), true);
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
          return callTool("refresh", {}, "Refresh", true);
        }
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
    var focusedKey = document.activeElement && document.activeElement.dataset.rollbackKey;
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

  // Read-only summary of the last Diff reply, built from text nodes only.
  function renderDiff() {
    var root = $("diff-view");
    root.replaceChildren();
    var d = diffState;
    if (!d || typeof d !== "object") { root.hidden = true; return; }
    root.hidden = false;
    root.appendChild(make("div", "dhead", shown(d.version_a) + " → " + shown(d.version_b)));
    if (d.identical === true) { root.appendChild(make("div", "empty", "Identical")); return; }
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
      }
      if (a.tracks_changed) { tracks++; hit = true; }
      if (!hit) other.push("#" + a.index);
    });
    if (clipsAdded || clipsRemoved) { diffRow(root, "Clips", "+" + clipsAdded + " added; −" + clipsRemoved + " removed"); rows++; }
    if (markers.length) { diffRow(root, "Markers", markers.join(", ")); rows++; }
    if (tracks) { diffRow(root, "Playlist tracks", "names or settings changed"); rows++; }
    if (other.length) { diffRow(root, "Arrangements", other.join(", ") + " changed"); rows++; }
    if (!rows) root.appendChild(make("div", "empty", "No structural changes reported."));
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
    renderHeader(); renderBridge(); renderVersions(); renderDiff(); renderEnergy(); renderMeters(); renderMorph(); renderJournal();
  }

  // ---- controls ---------------------------------------------------------------
  window.addEventListener("keydown", function (event) {
    if (event.key !== "Escape" || (!armedKey && !diffState)) return;
    disarm();
    diffState = null;
    render();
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
          .replace("__CONSOLE_URI__", script_safe_json(CONSOLE_RESOURCE_URI)))
    return (
        "<!doctype html>\n"
        '<html lang="en">\n<head>\n<meta charset="utf-8">\n'
        '<meta name="viewport" content="width=device-width,initial-scale=1">\n'
        '<meta http-equiv="Content-Security-Policy" content="default-src \'none\'; '
        "style-src 'unsafe-inline'; script-src 'unsafe-inline'; img-src data:\">\n"
        "<title>fLMCP Session Console</title>\n"
        f"<style>{_CSS}</style>\n</head>\n<body>\n{_BODY}\n"
        f'<script type="application/json" id="flmcp-initial-state">{script_safe_json(state)}</script>\n'
        f"<script>{js}</script>\n</body>\n</html>\n"
    )
