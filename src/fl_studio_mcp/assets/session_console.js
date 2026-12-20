(function () {
  "use strict";
  var SVGNS = "http://www.w3.org/2000/svg";
  var PROTOCOL = __PROTOCOL__;
  var CONSOLE_URI = __CONSOLE_URI__;
  // Session Console 2.0, Live-Sync & Live Transport tools, used when `state.tools` doesn't name them.
  var V2_TOOLS = __V2_TOOLS__;
  var SYNC_TOOLS = __SYNC_TOOLS__;
  var TRANSPORT_TOOLS = {
    transport_play: "transport_play",
    transport_stop: "transport_stop",
    project_save: "project_save"
  };
  var TRANSPORT_COMPACT_ROUTERS = {
    transport_play: "fl_transport",
    transport_stop: "fl_transport",
    project_save: "fl_project"
  };
  var STUDIO_TOOLS = {
    mixer_mute: "mixer_mute",
    mixer_solo: "mixer_solo",
    mixer_set_volume_db: "mixer_set_volume_db",
    setup_self_test: "fl_setup"
  };
  var STUDIO_COMPACT_ROUTERS = {
    mixer_mute: "fl_mixer",
    mixer_solo: "fl_mixer",
    mixer_set_volume_db: "fl_mixer",
    setup_self_test: "fl_project"
  };
  var TAB_ORDER = ["studio", "mix", "setup"];
  var HEX_COLOR_RE = /^#[0-9a-fA-F]{6}$/;
  var STUDIO_BAND_ORDER = [
    { key: "sub", label: "Sub" },
    { key: "low_bass", label: "Low Bass" },
    { key: "upper_bass", label: "Upper Bass" },
    { key: "low_mid", label: "Low Mid" },
    { key: "mid", label: "Mid" },
    { key: "presence", label: "Presence" },
    { key: "air", label: "Air" }
  ];
  var DELIVERY_PLATFORMS = [
    { key: "spotify", label: "Spotify", targetLufs: -14.0, maxTp: -1.0 },
    { key: "apple_music", label: "Apple Music", targetLufs: -16.0, maxTp: -1.0 },
    { key: "youtube", label: "YouTube", targetLufs: -14.0, maxTp: -1.0 },
    { key: "tidal", label: "Tidal", targetLufs: -14.0, maxTp: -1.0 },
    { key: "soundcloud", label: "SoundCloud", targetLufs: -14.0, maxTp: -1.0 },
    { key: "club", label: "Club", targetLufs: -8.0, maxTp: -0.5 }
  ];
  var HUMAN_ACTION_MAP = {
    add_automation: "Add Automation",
    match_reference: "Reference Mix Match",
    auto_match_reference: "Reference Mix Match",
    compose_variations: "Compose Variations",
    export_delivery_pack: "Export Delivery Pack",
    delivery_pack: "Export Delivery Pack",
    sketch_beat: "Sketch Beat",
    preview: "Render Preview",
    build: "Build Project",
    arrange: "Arrange Project",
    arrange_song: "Arrange Song",
    add_notes: "Add Piano Roll Notes",
    piano_roll_clear: "Clear Piano Roll",
    quantize: "Quantize Notes",
    transpose: "Transpose Notes",
    humanize: "Humanize Notes",
    pattern_clear: "Clear Pattern",
    pattern_rename: "Rename Pattern",
    set_tempo: "Set Tempo",
    set_volume: "Set Mixer Volume",
    set_volume_db: "Set Mixer Volume",
    set_pan: "Set Mixer Pan",
    mute: "Mute Track",
    solo: "Solo Track",
    set_eq_band: "Adjust Track EQ",
    apply_chain: "Apply FX Chain",
    apply_intent: "Apply Mix Intent",
    converge_mix: "Converge Mix Loudness",
    auto_unmask: "Unmask Frequencies",
    gain_stage: "Gain Stage Mix",
    patch_morph: "Morph Patch",
    take_keep: "Keep Take",
    take_discard: "Discard Take",
    version_rollback: "Rollback Version",
    set_step_sequence: "Update Step Pattern",
    separate_stems: "Separate Stems",
    delivery_check: "Delivery Compliance Check",
    setup: "Studio Self-Test"
  };
  var ACRONYM_WORDS = {
    eq: "EQ", eq2: "EQ2", fx: "FX", bpm: "BPM", midi: "MIDI", flp: "FLP",
    lufs: "LUFS", wav: "WAV", mp3: "MP3", fl: "FL", db: "dB", vfx: "VFX", ab: "A/B"
  };
  var SELFTEST_LABELS = {
    bridge_files: "Bridge & Piano Roll Scripts",
    midi_wake: "MIDI Wake Port",
    bridge_ping: "FL Studio Bridge",
    capture_backend: "FL-Only Audio Loopback",
    patch_mine: "Patch Mine Index",
    piano_roll_diagnostics: "Piano Roll Automation",
    audio_loopback: "Live Audio Loopback"
  };
  var SYNC_STATES = {
    in_sync: { label: "IN SYNC", pill: "ok" },
    disk_ahead: { label: "DISK AHEAD", pill: "busy" },
    diverged: { label: "DIVERGED", pill: "bad" },
    fl_dirty: { label: "FL DIRTY", pill: "bad" },
    fl_closed: { label: "FL CLOSED", pill: "" },
    different_project: { label: "OTHER PROJECT", pill: "" },
    missing: { label: "MISSING", pill: "bad" }
  };
  var stateEl = document.getElementById("flmcp-initial-state");
  var state = stateEl && stateEl.textContent
    ? JSON.parse(stateEl.textContent)
    : (window.__INITIAL_STATE__ && typeof window.__INITIAL_STATE__ === "object" && !Array.isArray(window.__INITIAL_STATE__)
      ? JSON.parse(JSON.stringify(window.__INITIAL_STATE__))
      : {});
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
  var abPeaks = { a: null, b: null };
  var abPeakUris = { a: null, b: null };
  var abLoop = false;
  var abLevelMatch = false;
  // Persistent Windows manual reload steps shown inside the Sync Banner.
  var syncSteps = null;
  // Connection mode for standalone browser SSE / polling lifecycle.
  var connMode = "poll";
  var sseSource = null;
  var sseReconnectTimer = null;
  var sseStableTimer = null;
  var sseRetryMs = 500;
  var sseErrorCount = 0;
  var sseAuthRejected = false;
  var ssePendingReconnect = false;
  var resizeObserver = null;
  var activeTab = "studio";
  var peakHold = { l: null, r: null };
  var peakHoldTimer = null;
  var clipLatched = false;
  var lastMorphActive = null;
  var sectionSigs = {
    versions: null,
    diff: null,
    jobs: null,
    takes: null,
    journal: null,
    energy: null,
    mixer: null,
    refMatch: null,
    delivery: null,
    health: null
  };
  var MAX_WAV_DECODE_BYTES = 4 * 1024 * 1024;
  var MAX_FALLBACK_SEED_CHARS = 1024;
  // Take previews survive re-renders (moving a playing <audio> keeps it playing).
  var takeAudio = new Map();
  var pendingSeek = new WeakMap();
  var TAKE_STATUSES = { pending: true, kept: true, discarded: true };
  var DATA_AUDIO_URI_RE = /^data:audio\/[a-z0-9.+-]+;base64,(?=\s*[A-Za-z0-9+/=])[A-Za-z0-9+/=\s]+$/i;
  var BLOB_URI_RE = /^blob:[A-Za-z0-9:/._-]+$/;

  function $(id) { return document.getElementById(id); }
  function num(v) { return typeof v === "number" && isFinite(v) ? v : null; }
  function safeSig(v) {
    try { return JSON.stringify(v); } catch (e) { return null; }
  }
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
  function dismissToast() {
    var t = $("toast");
    clearTimeout(toast.timer);
    toast.timer = null;
    if (!t) return;
    t.className = "";
    t.replaceChildren();
    text(t, "");
  }
  function toast(msg, isErr) {
    var t = $("toast");
    clearTimeout(toast.timer);
    toast.timer = null;
    t.replaceChildren();
    text(t, msg);
    t.className = "show" + (isErr ? " err" : "");
    if (isErr) {
      var closeBtn = make("button", "toast-dismiss");
      closeBtn.type = "button";
      closeBtn.setAttribute("aria-label", "Dismiss error");
      closeBtn.title = "Dismiss error";
      closeBtn.addEventListener("click", dismissToast);
      t.appendChild(closeBtn);
    } else {
      toast.timer = setTimeout(function () { t.className = ""; }, 3500);
    }
  }
  function isBridgeOffline() {
    return !!(state.bridge && state.bridge.connected === false);
  }
  function isTypingTarget(target) {
    var tag = target && typeof target.tagName === "string" ? target.tagName.toUpperCase() : "";
    return tag === "INPUT" || tag === "TEXTAREA" || tag === "SELECT" || !!(target && target.isContentEditable);
  }
  function humanizeToolAction(toolName, summary) {
    var raw = typeof toolName === "string" ? toolName.trim() : "";
    if (!raw) return typeof summary === "string" && summary.trim() ? summary.trim() : "Studio Action";
    var lower = raw.toLowerCase();
    var actionPart = lower.indexOf(".") >= 0 ? lower.slice(lower.lastIndexOf(".") + 1) : lower;
    if (Object.prototype.hasOwnProperty.call(HUMAN_ACTION_MAP, lower)) return HUMAN_ACTION_MAP[lower];
    if (Object.prototype.hasOwnProperty.call(HUMAN_ACTION_MAP, actionPart)) return HUMAN_ACTION_MAP[actionPart];
    var stripped = actionPart
      .replace(/^(?:project_flp|flp|project|fl|mixer|channel|piano_roll|playlist|transport|plugin|audio|gen)_/, "");
    if (stripped && Object.prototype.hasOwnProperty.call(HUMAN_ACTION_MAP, stripped)) return HUMAN_ACTION_MAP[stripped];
    var cleaned = stripped || actionPart;
    var words = cleaned.split(/[_\s.-]+/).filter(Boolean).map(function (w) {
      if (Object.prototype.hasOwnProperty.call(ACRONYM_WORDS, w)) return ACRONYM_WORDS[w];
      return w.charAt(0).toUpperCase() + w.slice(1);
    });
    return words.length ? words.join(" ") : raw;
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
  function teardownConsole() {
    if (resizeObserver && typeof resizeObserver.disconnect === "function") {
      try { resizeObserver.disconnect(); } catch (e) { /* ignore */ }
    }
    resizeObserver = null;
    disarm();
    clearTimeout(toast.timer);
    toast.timer = null;
    clearTimeout(peakHoldTimer);
    peakHoldTimer = null;
    pending.forEach(function (entry) {
      if (entry && entry.timer != null) clearTimeout(entry.timer);
    });
    pending.clear();
    closeSse();
    stopStandalonePolling();
    ["a", "b"].forEach(function (side) {
      unloadAudio(abEl(side));
      abSrc[side] = null;
    });
    abLast = null;
    takeAudio.forEach(function (v) {
      unloadAudio(v && v.el);
    });
    takeAudio.clear();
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
    } else if (msg.method === "ui/resource-teardown") {
      teardownConsole();
      if (msg.id != null) post({ jsonrpc: "2.0", id: msg.id, result: {} });
    } else if (msg.method === "ping" && msg.id != null) {
      post({ jsonrpc: "2.0", id: msg.id, result: {} });
    }
  });

  function syncStateKey(v) {
    if (!v || typeof v !== "object" || Array.isArray(v)) return "";
    var raw = typeof v.status === "string" && v.status.trim()
      ? v.status.trim().toLowerCase()
      : (typeof v.state === "string" && v.state.trim() ? v.state.trim().toLowerCase() : "");
    if (v.disk_ahead === true && v.fl_dirty === true) return "diverged";
    return raw;
  }

  function isSyncPayload(v) {
    return !!syncStateKey(v);
  }

  function applyMetersDelta(data) {
    if (!data || typeof data !== "object" || Array.isArray(data)) return false;
    var updated = false;
    if (data.transport && typeof data.transport === "object" && !Array.isArray(data.transport)) {
      state.transport = Object.assign(
        {},
        state.transport && typeof state.transport === "object" ? state.transport : {},
        data.transport
      );
      updated = true;
    }
    if (data.meters && typeof data.meters === "object" && !Array.isArray(data.meters)) {
      state.meters = Object.assign(
        {},
        state.meters && typeof state.meters === "object" ? state.meters : {},
        data.meters
      );
      updated = true;
    }
    if (updated) {
      renderLiveMeterStrip();
      renderMeters();
    }
    return updated;
  }

  function applyConsoleState(data, fullReplace) {
    if (!data || typeof data !== "object" || Array.isArray(data)) return;
    var keys = ["project", "bridge", "transport", "versions", "energy", "meters", "morph", "journal",
                "ab_audio", "takes", "jobs", "sync", "mixer_tracks", "mixer_tracks_total", "reference_match",
                "delivery_compliance", "health"];
    var optionalKeys = ["ab_audio", "takes", "energy", "meters", "morph", "jobs", "sync", "transport",
                        "mixer_tracks", "mixer_tracks_total", "reference_match", "delivery_compliance", "health"];
    keys.forEach(function (k) { if (k in data) state[k] = data[k]; });
    if (fullReplace) {
      optionalKeys.forEach(function (k) { if (!(k in data)) delete state[k]; });
    }
    if ("sync" in state && !isSyncPayload(state.sync)) delete state.sync;
    if (data.tools && typeof data.tools === "object") {
      // Replace, never merge: switching compact -> flat with partial `data.tools`
      // must drop stale router names (e.g. `fl_flp`) and stale router actions.
      state.tools = {};
      for (var t in data.tools) if (typeof data.tools[t] === "string") state.tools[t] = data.tools[t];
      var acts = data.tool_actions && typeof data.tool_actions === "object" ? data.tool_actions : {};
      state.tool_actions = {};
      for (var a in acts) if (typeof acts[a] === "string") state.tool_actions[a] = acts[a];
    }
  }

  // ---- Standalone loopback HTTP bridge (`flmcp console`) --------------------
  function httpApi() {
    var api = window.__FLMCP_HTTP_API__ || window.__FLMCP_STANDALONE__;
    return api && typeof api === "object" && typeof api.token === "string" && api.token ? api : null;
  }
  function httpBase(api) {
    return typeof api.baseUrl === "string" ? api.baseUrl.replace(/\/+$/, "") : "";
  }
  function stateUrl(api, projectPath) {
    var url = httpBase(api) + "/api/state";
    var p = projectPath || (state.project && state.project.path) || "";
    if (p) url += "?project_path=" + encodeURIComponent(String(p));
    return url;
  }
  function eventsUrl(api, projectPath) {
    var ep = typeof api.eventsPath === "string" && api.eventsPath ? api.eventsPath : "/api/events";
    var params = [];
    if (!api.sseCookieAuth) {
      params.push("token=" + encodeURIComponent(api.token));
    }
    var p = projectPath || (state.project && state.project.path) || "";
    if (p) params.push("project_path=" + encodeURIComponent(String(p)));
    return httpBase(api) + ep + (params.length ? "?" + params.join("&") : "");
  }
  function parseHttpBody(resp) {
    if (resp && typeof resp.json === "function") {
      return resp.json().catch(function () { return null; });
    }
    if (resp && typeof resp.text === "function") {
      return resp.text().then(function (raw) {
        if (!raw) return null;
        try { return JSON.parse(raw); } catch (e) { return null; }
      });
    }
    return Promise.resolve(null);
  }
  function fetchJson(url, opts) {
    var fn = typeof window.fetch === "function" ? window.fetch : (typeof fetch === "function" ? fetch : null);
    if (!fn) return Promise.reject(new Error("fetch is not available"));
    return fn(url, opts).then(function (resp) {
      return parseHttpBody(resp).then(function (body) {
        if (!resp || !resp.ok) {
          var msg = (body && typeof body === "object" && (body.error || body.message)) ||
            ("HTTP " + (resp && resp.status != null ? resp.status : "error"));
          var err = new Error(String(msg));
          err.status = resp && resp.status != null ? Number(resp.status) : 0;
          if (body && typeof body === "object" && typeof body.error === "string") {
            err.errorCode = body.error;
          }
          throw err;
        }
        if (!body || typeof body !== "object") {
          throw new Error("Invalid JSON response");
        }
        return body;
      });
    });
  }
  function fetchState(api, projectPath) {
    return fetchJson(stateUrl(api, projectPath), {
      method: "GET",
      headers: { "X-FLMCP-Token": api.token }
    });
  }
  function callToolHttp(api, kind, req) {
    if (kind === "refresh") {
      var args = (req && req.arguments) || {};
      var pp = args.project_path || (args.args && args.args.project_path) || "";
      return fetchState(api, pp).then(function (data) {
        return { structuredContent: data, isError: false, _stateRefreshed: true };
      });
    }
    return fetchJson(httpBase(api) + "/api/action", {
      method: "POST",
      headers: {
        "Content-Type": "application/json",
        "X-FLMCP-Token": api.token
      },
      body: JSON.stringify({ name: req.name, arguments: req.arguments || {} })
    }).then(function (body) {
      var hasState = !!(body.state && typeof body.state === "object" && !Array.isArray(body.state));
      if (hasState) {
        applyConsoleState(body.state, body.state.resource_uri === CONSOLE_URI);
      }
      if (body.ok === false) {
        return {
          isError: true,
          content: [{ type: "text", text: String(body.error || "Action failed") }],
          structuredContent: body.result && typeof body.result === "object"
            ? body.result
            : { ok: false, error: body.error || "Action failed" },
          _stateRefreshed: hasState
        };
      }
      var resData = body.result && typeof body.result === "object" ? body.result : {};
      return {
        isError: false,
        structuredContent: resData,
        _stateRefreshed: hasState
      };
    });
  }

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
      } else if (kind === "setup_self_test" && !isConsole) {
        if (!result.isError) {
          if (data.health && typeof data.health === "object" && !Array.isArray(data.health)) {
            state.health = data.health;
          } else if (Array.isArray(data.steps)) {
            state.health = healthFromSelfTest(data);
          }
        }
      } else if ((kind === "mixer_mute" || kind === "mixer_solo" || kind === "mixer_set_volume_db") && !isConsole) {
        if (!result.isError && data.ok !== false) {
          mergeMixerTrackUpdate(data);
        }
      } else if (kind === "refresh" || isConsole) {
        applyConsoleState(data, isConsole);
      }
      if (!result.isError && isSyncPayload(data.sync)) {
        var syncKey = syncStateKey(data.sync);
        if (kind || isConsole || Object.prototype.hasOwnProperty.call(SYNC_STATES, syncKey)) {
          state.sync = data.sync;
        }
      } else if (!result.isError && isSyncPayload(data) && (
        kind === "sync_reload" || kind === "sync_mark_reloaded" || kind === "sync_save" ||
        (Object.prototype.hasOwnProperty.call(SYNC_STATES, syncStateKey(data)) &&
         ("needs_reload" in data || "safe_to_edit_offline" in data))
      )) {
        state.sync = data;
      }
      if (!result.isError && kind === "sync_reload") {
        if (Array.isArray(data.steps) && data.steps.length) {
          syncSteps = data.steps.filter(function (item) {
            return item != null && String(item).trim() !== "";
          }).map(String);
        } else if (data.manual_reload_required) {
          var rg = data.reload_guidance && typeof data.reload_guidance === "object" ? data.reload_guidance : null;
          var manualText = (rg && rg.guidance) || data.hint ||
            "Reopen in FL Studio via File > Recent files, then click Mark Reloaded.";
          syncSteps = [String(manualText)];
        } else if (data.reloaded === true) {
          syncSteps = null;
        }
      } else if (!result.isError && (kind === "sync_mark_reloaded" || kind === "sync_save")) {
        syncSteps = null;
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
    job_cancel: "job_cancel",
    sync_reload: "sync_handoff",
    sync_mark_reloaded: "sync_handoff",
    sync_save: "sync_handoff",
    transport_play: "play",
    transport_stop: "stop",
    project_save: "save",
    mixer_mute: "mute",
    mixer_solo: "solo",
    mixer_set_volume_db: "set_volume_db",
    setup_self_test: "setup"
  };

  function isCompactToolMode() {
    var actions = state.tool_actions || {};
    if (Object.keys(actions).length > 0) return true;
    var tools = state.tools || {};
    return tools.refresh === "fl_project" || tools.diff === "fl_flp" || tools.morph === "fl_plugins";
  }

  function resolveToolCall(kind, rawArgs) {
    var name = (state.tools && state.tools[kind]) || V2_TOOLS[kind] || SYNC_TOOLS[kind];
    if (!name && kind === "sync_save") {
      name = (state.tools && state.tools.sync_reload) || (isCompactToolMode() ? "fl_flp" : SYNC_TOOLS.sync_reload);
    }
    if (!name && TRANSPORT_TOOLS[kind]) {
      name = isCompactToolMode() ? TRANSPORT_COMPACT_ROUTERS[kind] : TRANSPORT_TOOLS[kind];
    }
    if (!name && STUDIO_TOOLS[kind]) {
      name = (!httpApi() && isCompactToolMode()) ? STUDIO_COMPACT_ROUTERS[kind] : STUDIO_TOOLS[kind];
    }
    if (!name) return null;
    var actions = state.tool_actions || {};
    var routerAction = typeof actions[kind] === "string" && actions[kind] ? actions[kind] : null;
    if (!routerAction && (name === "fl_project" || name === "fl_plugins" || name === "fl_flp" ||
                          name === "fl_transport" || name === "fl_mixer")) {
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
    } else if ((kind === "sync_reload" || kind === "sync_mark_reloaded" || kind === "sync_save") &&
               (name === "project_sync_handoff" || routerAction === "sync_handoff")) {
      var s = state.sync && typeof state.sync === "object" ? state.sync : {};
      var syncPath = args.project_path || s.project_path || p.path || "";
      args = {
        mode: kind === "sync_save" ? "save_and_prepare"
          : (kind === "sync_reload" ? "reload_after_edit" : "mark_reloaded")
      };
      if (syncPath) args.project_path = syncPath;
    }
    if (routerAction) {
      return { name: name, arguments: { action: routerAction, args: args } };
    }
    return { name: name, arguments: args };
  }

  function callTool(kind, args, label, quiet) {
    var req = resolveToolCall(kind, args);
    if (!req || busy) return Promise.resolve();
    var api = httpApi();
    var done = false;
    var stateRefreshed = false;
    setBusy(true);
    var callPromise = api ? callToolHttp(api, kind, req) : request("tools/call", req);
    return callPromise
      .then(function (res) {
        if (res && res._stateRefreshed) stateRefreshed = true;
        applyToolResult(res, kind);
        if (!(res && res.isError)) {
          var sc = res && res.structuredContent;
          if (sc && typeof sc === "object" && sc.ok === false) {
            toast(sc.summary || sc.hint || sc.reason || sc.error || (label + " skipped"), true);
            return;
          }
          done = true;
          if (quiet) return;
          if (kind === "setup_self_test") {
            toast((sc && sc.summary) || "Studio self-test passed");
          } else if (kind === "mixer_mute" || kind === "mixer_solo" || kind === "mixer_set_volume_db") {
            toast(label);
          } else if (kind === "diff" && sc && typeof sc === "object" && sc.version_a && sc.version_b) {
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
          } else if (kind === "sync_reload") {
            if (sc && sc.reloaded === true) {
              toast("Reloaded in FL Studio");
            } else if (sc && sc.manual_reload_required) {
              toast(sc.hint || "Reopen in FL Studio via File > Recent files, then click Mark Reloaded");
            } else {
              toast((sc && sc.hint) || "Reload requested");
            }
          } else if (kind === "sync_mark_reloaded") {
            toast((sc && sc.hint) || "Marked project as reloaded in FL Studio");
          } else if (kind === "sync_save") {
            toast((sc && sc.hint) || "Saved in FL Studio");
          } else if (kind === "transport_play") {
            toast(sc && sc.is_playing === false ? "Playback paused" : "Playback started");
          } else if (kind === "transport_stop") {
            toast("Playback stopped");
          } else if (kind === "project_save") {
            toast("Project saved");
          } else {
            toast(label + " done");
          }
        }
      })
      .catch(function (err) { toast(label + " failed: " + err.message, true); })
      .then(function () {
        setBusy(false);
        // A rollback, undo, or transport toggle changes live state: reload quietly if the call didn't return state.
        if (done && !stateRefreshed && (
          kind === "rollback" || kind === "checkpoint_rollback" ||
          kind === "transport_play" || kind === "transport_stop"
        )) {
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
  function mergeMixerTrackUpdate(data) {
    if (!data || typeof data !== "object" || !Array.isArray(state.mixer_tracks)) return;
    var idx = num(data.index) != null ? data.index : num(data.track);
    if (idx == null) return;
    state.mixer_tracks.forEach(function (tr) {
      if (!tr || typeof tr !== "object" || tr.index !== idx) return;
      if (typeof data.is_muted === "boolean") tr.is_muted = data.is_muted;
      if (typeof data.is_solo === "boolean") tr.is_solo = data.is_solo;
      if (num(data.volume_db) != null) tr.volume_db = data.volume_db;
      else if (num(data.expected_db) != null) tr.volume_db = data.expected_db;
      if (num(data.volume) != null) tr.volume = data.volume;
    });
  }
  function healthFromSelfTest(report) {
    var steps = Array.isArray(report && report.steps) ? report.steps : [];
    var checks = [];
    var bridgeOnline = !(state.bridge && state.bridge.connected === false);
    var openDialogs = [];
    steps.forEach(function (st) {
      if (!st || typeof st !== "object") return;
      var sid = String(st.name || st.step || st.id || "check");
      var details = st.details && typeof st.details === "object" ? st.details : {};
      if (sid === "bridge_ping") {
        if (typeof details.online === "boolean") bridgeOnline = details.online;
        if (details.welcome_modal_open === true && !openDialogs.some(function (d) { return /welcome/i.test(d); })) {
          openDialogs.push("Welcome to FL Studio");
        }
      }
      if (sid === "piano_roll_diagnostics" && details.diagnostics && Array.isArray(details.diagnostics.open_dialogs)) {
        openDialogs = details.diagnostics.open_dialogs.map(String);
      }
      checks.push({
        id: sid,
        label: SELFTEST_LABELS[sid] || sid.replace(/_/g, " "),
        status: String(st.status || "warn").toLowerCase(),
        summary: String(st.summary || ""),
        hint: st.hint ? String(st.hint) : ""
      });
    });
    var welcomeOpen = openDialogs.some(function (d) { return /welcome/i.test(d); });
    if (openDialogs.length) {
      checks.push({
        id: "welcome_modal",
        label: "FL Studio Modal Dialogs",
        status: "warn",
        summary: "Open dialog(s): " + openDialogs.slice(0, 4).join(", "),
        hint: "Dismiss Welcome or modal dialogs in FL Studio."
      });
    }
    var issueCount = checks.filter(function (c) { return c.status === "fail"; }).length;
    var warnCount = checks.filter(function (c) { return c.status === "warn"; }).length;
    return {
      ok: issueCount === 0,
      issue_count: issueCount,
      warn_count: warnCount,
      bridge_online: bridgeOnline,
      welcome_modal_open: welcomeOpen,
      open_dialogs: openDialogs,
      checks: checks,
      source: "self_test"
    };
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
  function showArmed(button, key, label, description, confirmLabel) {
    var on = armedKey === key && !button.disabled;
    if (on) button.classList.add("armed"); else button.classList.remove("armed");
    text(button, on ? (confirmLabel || "Confirm?") : label);
    button.setAttribute(
      "aria-label",
      on ? (confirmLabel || ("Confirm " + (description || label))) : (description || label)
    );
  }

  function topUndoableJournalEntry() {
    var items = Array.isArray(state.journal) ? state.journal : [];
    for (var i = 0; i < items.length; i++) {
      var j = items[i];
      if (!j || typeof j !== "object") continue;
      var summary = String(j.summary || "");
      if (j.rolled_back === true || /\(rolled back\)/i.test(summary)) continue;
      var strat = typeof j.strategy === "string" ? j.strategy.trim().toLowerCase() : "";
      if (strat === "noop") continue;
      if (j.ok === false && strat !== "checkpoint") continue;
      return j;
    }
    return null;
  }

  function topJournalNeedsFlUndo() {
    var j = topUndoableJournalEntry();
    if (!j) return false;
    var summary = String(j.summary || "");
    var strat = typeof j.strategy === "string" ? j.strategy.trim().toLowerCase() : "";
    if (strat === "fl_undo") return true;
    if (!strat && /\b(?:fl_undo|project\.undo|native undo stack)\b/i.test(summary)) return true;
    return false;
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

  function renderConnMode() {
    var badge = $("conn-mode");
    if (!badge) return;
    if (!httpApi()) {
      badge.hidden = true;
      return;
    }
    badge.hidden = false;
    if (connMode === "sse") {
      badge.className = "pill conn-pill ok";
      text(badge, "LIVE SSE");
    } else if (connMode === "reconnecting") {
      badge.className = "pill conn-pill busy";
      text(badge, "RECONNECTING");
    } else {
      badge.className = "pill conn-pill";
      text(badge, "POLL");
    }
  }

  function dbColor(db) {
    if (db == null) return "var(--ok)";
    if (db > -1) return "var(--bad)";
    if (db > -6) return "var(--warn)";
    return "var(--ok)";
  }

  function setMeterBar(barId, valId, value, frac, fmt, color) {
    var fill = $(barId);
    var readout = $(valId);
    if (!fill || !readout) return;
    if (value == null) {
      fill.style.width = "0";
      fill.style.background = "var(--ok)";
      text(readout, "–");
      return;
    }
    var pct = Math.round(Math.max(0, Math.min(1, frac)) * 100);
    fill.style.width = pct + "%";
    fill.style.background = color;
    text(readout, fmt(value));
  }

  function renderPeakHoldTick(side, holdDb) {
    var holdEl = $(side === "l" ? "meter-hold-l" : "meter-hold-r");
    if (!holdEl) return;
    if (holdDb == null) {
      holdEl.classList.remove("active");
      holdEl.style.left = "0%";
      return;
    }
    var pct = Math.round(Math.max(0, Math.min(1, (holdDb + 60) / 60)) * 100);
    holdEl.style.left = Math.min(98, pct) + "%";
    holdEl.classList.add("active");
  }

  function schedulePeakHoldDecay() {
    clearTimeout(peakHoldTimer);
    peakHoldTimer = null;
    var m = state.meters && typeof state.meters === "object" ? state.meters : {};
    var tp = num(m.true_peak_db);
    var curL = num(m.peak_l);
    var curR = num(m.peak_r);
    if (curL == null && tp != null) curL = tp;
    if (curR == null && tp != null) curR = tp;
    var needsDecay = (peakHold.l != null && (curL == null || peakHold.l > curL + 0.1)) ||
                     (peakHold.r != null && (curR == null || peakHold.r > curR + 0.1));
    if (!needsDecay) return;
    peakHoldTimer = setTimeout(function () {
      peakHoldTimer = null;
      var mNow = state.meters && typeof state.meters === "object" ? state.meters : {};
      var tpNow = num(mNow.true_peak_db);
      var cL = num(mNow.peak_l);
      var cR = num(mNow.peak_r);
      if (cL == null && tpNow != null) cL = tpNow;
      if (cR == null && tpNow != null) cR = tpNow;
      [["l", cL], ["r", cR]].forEach(function (pair) {
        var side = pair[0], cur = pair[1];
        if (peakHold[side] == null) return;
        var floor = cur != null ? cur : -60;
        if (peakHold[side] > floor + 0.1) {
          peakHold[side] = Math.max(floor, peakHold[side] - 2.0);
          renderPeakHoldTick(side, peakHold[side] <= -59.9 && cur == null ? null : peakHold[side]);
          if (cur == null && peakHold[side] <= -59.9) peakHold[side] = null;
        }
      });
      schedulePeakHoldDecay();
    }, 180);
  }

  function renderLiveMeterStrip() {
    var tr = state.transport && typeof state.transport === "object" ? state.transport : {};
    var playing = tr.playing === true;
    var playBtn = $("btn-transport-play");
    if (playBtn) {
      text(playBtn, playing ? "Pause" : "Play");
      playBtn.setAttribute("aria-label", playing ? "Pause FL Studio transport" : "Play FL Studio transport");
      playBtn.setAttribute("aria-pressed", playing ? "true" : "false");
      if (playing) playBtn.classList.add("on"); else playBtn.classList.remove("on");
    }
    var badge = $("transport-badge");
    if (badge) {
      if (tr.recording === true) {
        badge.className = "pill bad";
        text(badge, "RECORDING");
      } else if (playing) {
        badge.className = "pill ok";
        text(badge, "PLAYING");
      } else {
        badge.className = "pill";
        text(badge, "STOPPED");
      }
    }
    var posEl = $("transport-pos");
    if (posEl) {
      var posText = "–";
      if (typeof tr.time_str === "string" && tr.time_str.trim()) posText = tr.time_str.trim();
      else if (typeof tr.position === "string" && tr.position.trim()) posText = tr.position.trim();
      else if (num(tr.bar) != null) posText = "Bar " + (Math.round(tr.bar * 100) / 100);
      else if (typeof tr.song_pos === "string" && tr.song_pos.trim()) posText = tr.song_pos.trim();
      else if (num(tr.song_pos) != null) posText = String(Math.round(tr.song_pos * 100) / 100);
      text(posEl, posText);
    }

    var m = state.meters && typeof state.meters === "object" ? state.meters : {};
    var tp = num(m.true_peak_db);
    var peakL = num(m.peak_l);
    var peakR = num(m.peak_r);
    if (peakL == null && tp != null) peakL = tp;
    if (peakR == null && tp != null) peakR = tp;
    var lufs = num(m.short_term_lufs);
    if (lufs == null) lufs = num(m.lufs_integrated);

    setMeterBar("meter-peak-l", "meter-peak-l-val", peakL, peakL == null ? 0 : (peakL + 60) / 60,
      function (v) { return v.toFixed(1) + " dB"; }, dbColor(peakL));
    setMeterBar("meter-peak-r", "meter-peak-r-val", peakR, peakR == null ? 0 : (peakR + 60) / 60,
      function (v) { return v.toFixed(1) + " dB"; }, dbColor(peakR));
    setMeterBar("meter-lufs", "meter-lufs-val", lufs, lufs == null ? 0 : (lufs + 36) / 36,
      function (v) { return v.toFixed(1); }, lufs != null && lufs > -7 ? "var(--warn)" : "var(--ok)");
    setMeterBar("meter-tp", "meter-tp-val", tp, tp == null ? 0 : (tp + 12) / 15,
      function (v) { return (v > 0 ? "+" : "") + v.toFixed(1); }, dbColor(tp));

    if (peakL == null && peakR == null && tp == null) {
      peakHold.l = null;
      peakHold.r = null;
      clipLatched = false;
      clearTimeout(peakHoldTimer);
      peakHoldTimer = null;
      renderPeakHoldTick("l", null);
      renderPeakHoldTick("r", null);
    } else {
      [["l", peakL], ["r", peakR]].forEach(function (pair) {
        var side = pair[0], val = pair[1];
        if (val == null) {
          if (peakHold[side] == null) renderPeakHoldTick(side, null);
        } else if (peakHold[side] == null || val >= peakHold[side]) {
          peakHold[side] = val;
          renderPeakHoldTick(side, peakHold[side]);
        }
      });
      schedulePeakHoldDecay();
    }

    var clipping = (peakL != null && peakL >= -0.1) || (peakR != null && peakR >= -0.1) || (tp != null && tp >= 0.0);
    if (clipping) clipLatched = true;
    var clipEl = $("meter-clip-led");
    if (clipEl) {
      var hot = clipping || clipLatched;
      if (hot) clipEl.classList.add("hot"); else clipEl.classList.remove("hot");
      clipEl.setAttribute("aria-pressed", hot ? "true" : "false");
    }
  }

  function renderSyncBanner() {
    var banner = $("sync-banner");
    var s = state.sync;
    var stepsEl = $("sync-steps");
    if (!isSyncPayload(s)) {
      if (armedKey === "sync_save_diverged") disarm();
      var hiddenSave = $("btn-sync-save");
      if (hiddenSave) hiddenSave.classList.remove("armed");
      syncSteps = null;
      banner.hidden = true;
      banner.className = "sync-banner hidden";
      if (stepsEl) {
        stepsEl.hidden = true;
        stepsEl.replaceChildren();
      }
      return;
    }
    var key = syncStateKey(s);
    var cfg = Object.prototype.hasOwnProperty.call(SYNC_STATES, key)
      ? SYNC_STATES[key]
      : { label: key.toUpperCase().replace(/_/g, " "), pill: "" };
    banner.hidden = false;
    banner.className = "sync-banner sync-" + key.replace(/[^a-z0-9_-]/g, "");

    var pill = $("sync-pill");
    pill.className = "pill sync-pill" + (cfg.pill ? " " + cfg.pill : "");
    text(pill, cfg.label);

    var projName = s.project_name || (state.project && state.project.name) || "";
    var projEl = $("sync-project");
    text(projEl, projName);
    projEl.title = s.project_path || "";

    var metaParts = [];
    if (s.live_version_id && s.disk_version_id && s.live_version_id !== s.disk_version_id) {
      metaParts.push("FL " + s.live_version_id + " → Disk " + s.disk_version_id);
    } else if (s.disk_version_id) {
      metaParts.push("Disk " + s.disk_version_id);
    } else if (s.live_version_id) {
      metaParts.push("Live " + s.live_version_id);
    }
    if (s.commit_summary) metaParts.push(String(s.commit_summary));
    text($("sync-meta"), metaParts.join(" · "));

    var isDiverged = key === "diverged";
    var isAhead = key === "disk_ahead" || isDiverged;
    var isDirty = key === "fl_dirty" || isDiverged;
    var hintText = s.hint || (s.reload_guidance && typeof s.reload_guidance === "object" ? s.reload_guidance.guidance : "") ||
      (isDiverged
        ? "Conflict: disk has a newer revision AND FL Studio has unsaved edits. Save As in FL first to preserve live edits, or reopen from disk to keep the offline revision."
        : "");
    text($("sync-hint"), hintText);

    if (!isAhead) syncSteps = null;
    if (stepsEl) {
      stepsEl.replaceChildren();
      var shownSteps = [];
      if (isAhead) {
        if (Array.isArray(syncSteps) && syncSteps.length) {
          shownSteps = syncSteps;
        } else if (Array.isArray(s.steps) && s.steps.length) {
          shownSteps = s.steps.filter(function (st) { return st != null && String(st).trim() !== ""; }).map(String);
        } else if (isDiverged) {
          shownSteps = [
            "Warning: Saving in FL Studio now will overwrite the newer disk revision.",
            "Warning: Reloading from disk will discard your unsaved in-memory FL Studio edits.",
            "To keep both, use File -> Save As in FL Studio to back up live edits, then reopen from disk and click Mark Reloaded."
          ];
        } else if (s.reload_guidance && typeof s.reload_guidance === "object" &&
                   s.reload_guidance.requires_manual_recent_files === true && s.reload_guidance.guidance) {
          shownSteps = [String(s.reload_guidance.guidance)];
        }
      }
      stepsEl.hidden = !shownSteps.length;
      shownSteps.forEach(function (step) {
        stepsEl.appendChild(make("li", null, step));
      });
    }

    $("sync-actions").hidden = !(isAhead || isDirty);
    var btnSave = $("btn-sync-save");
    var btnReload = $("btn-sync-reload");
    var btnAck = $("btn-sync-ack");
    var offline = isBridgeOffline();
    if (btnSave) {
      btnSave.hidden = !isDirty;
      btnSave.disabled = busy || !isDirty || offline;
      if ((!isDiverged || btnSave.disabled) && armedKey === "sync_save_diverged") {
        disarm();
      }
      var saveDesc = isDiverged
        ? ("Warning: Save " + (projName || "project") + " in FL Studio and overwrite newer disk revision")
        : ("Save " + (projName || "project") + " in FL Studio now");
      if (isDiverged) {
        showArmed(btnSave, "sync_save_diverged", "Save in FL (Overwrites Disk)", saveDesc, "Confirm Overwrite Disk?");
      } else {
        btnSave.classList.remove("armed");
        text(btnSave, "Save in FL Now");
        btnSave.setAttribute("aria-label", saveDesc);
      }
      btnSave.title = offline
        ? "FL Studio bridge offline"
        : (isDiverged ? "Warning: overwrites the newer disk revision with your unsaved FL edits" : "Save the project in FL Studio now");
    }
    btnReload.hidden = !isAhead;
    btnAck.hidden = !isAhead;
    btnReload.disabled = busy || !isAhead;
    btnAck.disabled = busy || !isAhead;
    var reloadLabel = s.can_auto_reopen === false ? "Reload Steps" : "Reopen in FL";
    text(btnReload, reloadLabel);
    btnReload.setAttribute("aria-label", reloadLabel + (projName ? " (" + projName + ")" : ""));
    text(btnAck, "Mark Reloaded");
    btnAck.setAttribute("aria-label", "Mark " + (projName || "project") + " as reloaded in FL Studio");
  }

  function renderVersions() {
    var list = $("versions");
    var versions = Array.isArray(state.versions) ? state.versions : [];
    var sig = safeSig({
      v: versions,
      b: !!busy,
      a: armedKey && armedKey.indexOf("rollback:") === 0 ? armedKey : null
    });
    if (sig !== null && sig === sectionSigs.versions) return;
    sectionSigs.versions = sig;
    var focusedKey = document.activeElement && document.activeElement.dataset && document.activeElement.dataset.rollbackKey;
    list.replaceChildren();
    if (!versions.length) { list.appendChild(make("li", "empty", "No saved versions yet — offline commits appear here automatically.")); return; }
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
    var d = diffState && typeof diffState === "object" ? diffState : null;
    var sig = safeSig(d);
    if (sig !== null && sig === sectionSigs.diff) return;
    sectionSigs.diff = sig;
    root.replaceChildren();
    if (!d) { root.hidden = true; return; }
    root.hidden = false;
    var head = make("div", "dhead");
    head.appendChild(make("span", "dhead-title", shown(d.version_a) + " → " + shown(d.version_b)));
    var closeDiff = make("button", "diff-close");
    closeDiff.type = "button";
    closeDiff.setAttribute("aria-label", "Close diff");
    closeDiff.title = "Close diff (Esc)";
    closeDiff.addEventListener("click", function () {
      diffState = null;
      render();
    });
    head.appendChild(closeDiff);
    root.appendChild(head);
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
    var e = state.energy || {};
    var sig = safeSig(e);
    if (sig !== null && sig === sectionSigs.energy) return;
    sectionSigs.energy = sig;
    root.replaceChildren();
    var cur = (Array.isArray(e.current) ? e.current : []).filter(function (p) { return p && num(p.bar) != null && num(p.lufs) != null; });
    var ref = (Array.isArray(e.reference) ? e.reference : []).filter(function (p) { return p && num(p.bar) != null && num(p.lufs) != null; });
    var sections = Array.isArray(e.sections) ? e.sections : [];
    var chartWrap = $("energy-chart-wrap");
    if (chartWrap) chartWrap.hidden = !(cur.length || ref.length || sections.length);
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
    var m = state.morph && typeof state.morph === "object" ? state.morph : {};
    var morphActive = !!(m.from || m.to || m.plugin);
    text($("morph-from"), m.from || "Snapshot A");
    text($("morph-to"), m.to || "Snapshot B");
    var amount = num(m.amount);
    if (amount != null && !renderMorph.touched) {
      $("morph").value = String(Math.round(Math.max(0, Math.min(1, amount)) * 20) * 5);
    }
    text($("morph-out"), $("morph").value + "%");
    var statusBadge = $("morph-status");
    if (statusBadge) {
      if (m.from && m.to) {
        statusBadge.className = "badge ok";
        text(statusBadge, m.plugin ? (m.plugin + " · Ready") : "Ready");
      } else if (morphActive) {
        statusBadge.className = "badge chg";
        text(statusBadge, m.plugin || "1 snapshot");
      } else {
        statusBadge.className = "badge";
        text(statusBadge, "No snapshots");
      }
    }
    var details = $("morph-details");
    if (details && lastMorphActive !== morphActive) {
      lastMorphActive = morphActive;
      details.open = morphActive;
      if (morphActive) details.setAttribute("open", "");
      else if (typeof details.removeAttribute === "function") details.removeAttribute("open");
    }
  }

  function renderJournal() {
    var list = $("journal");
    var items = Array.isArray(state.journal) ? state.journal.slice(0, 50) : [];
    var sig = safeSig(items);
    if (sig !== null && sig === sectionSigs.journal) return;
    sectionSigs.journal = sig;
    list.replaceChildren();
    if (!items.length) { list.appendChild(make("li", "empty", "No actions recorded.")); return; }
    items.forEach(function (j) {
      if (!j || typeof j !== "object") return;
      var li = make("li", j.ok === false ? "fail" : "");
      li.appendChild(make("time", null, j.time || ""));
      var rawTool = j.tool != null ? String(j.tool) : "";
      var toolEl = make("span", "tool", rawTool ? humanizeToolAction(rawTool, j.summary) : "");
      if (rawTool) {
        toolEl.title = rawTool;
        toolEl.dataset.rawTool = rawTool;
      }
      li.appendChild(toolEl);
      li.appendChild(make("span", null, j.summary || ""));
      list.appendChild(li);
    });
  }

  // ---- Console 4.0: 3-Tab Navigation, Live Mixer, Reference Match, Delivery, Health ----
  function setActiveTab(tabKey, moveFocus) {
    if (TAB_ORDER.indexOf(tabKey) < 0) return;
    activeTab = tabKey;
    TAB_ORDER.forEach(function (k) {
      var btn = $("tab-" + k);
      var panel = $("panel-" + k);
      var isOn = k === activeTab;
      if (btn) {
        btn.setAttribute("aria-selected", isOn ? "true" : "false");
        btn.tabIndex = isOn ? 0 : -1;
        btn.setAttribute("tabindex", isOn ? "0" : "-1");
        if (isOn) btn.classList.add("active"); else btn.classList.remove("active");
        if (isOn && moveFocus && typeof btn.focus === "function") btn.focus();
      }
      if (panel) panel.hidden = !isOn;
    });
  }

  function renderMixer() {
    var grid = $("mixer-tracks");
    var hint = $("mixer-hint");
    var countBadge = $("mixer-count");
    if (!grid || !hint) return;
    var offline = isBridgeOffline();
    var rawTracks = Array.isArray(state.mixer_tracks) ? state.mixer_tracks : [];
    var tracks = rawTracks.filter(function (t) {
      return t && typeof t === "object" && num(t.index) != null && t.index >= 0 && t.index <= 500;
    }).slice(0, 17);
    var sig = safeSig({ t: tracks, n: state.mixer_tracks_total, o: offline, b: !!busy });
    if (sig !== null && sig === sectionSigs.mixer) return;
    sectionSigs.mixer = sig;
    var focusedKey = document.activeElement && document.activeElement.dataset && document.activeElement.dataset.mixerKey;
    grid.replaceChildren();
    if (!tracks.length) {
      grid.hidden = true;
      hint.hidden = false;
      if (countBadge) countBadge.hidden = true;
      text(hint, offline
        ? "Connect FL Studio to control live mixer tracks."
        : "No active named mixer tracks yet — Master and named inserts appear here.");
      return;
    }
    grid.hidden = false;
    hint.hidden = true;
    if (countBadge) {
      countBadge.hidden = false;
      var totalTracks = num(state.mixer_tracks_total);
      if (totalTracks != null && totalTracks > tracks.length) {
        text(countBadge, tracks.length + " of " + Math.floor(totalTracks));
        countBadge.title = Math.floor(totalTracks) + " mixer tracks in total; the console shows the first " + tracks.length + ".";
      } else {
        text(countBadge, tracks.length + (tracks.length === 1 ? " track" : " tracks"));
        countBadge.removeAttribute("title");
      }
    }
    tracks.forEach(function (tr) {
      var idx = Math.floor(tr.index);
      var isMaster = idx === 0;
      var tName = typeof tr.name === "string" && tr.name.trim()
        ? tr.name.trim()
        : (isMaster ? "Master" : "Insert " + idx);
      var card = make("div", "mx-card" + (isMaster ? " is-master" : ""));
      var accent = make("div", "mx-accent");
      var safeCol = typeof tr.color === "string" && HEX_COLOR_RE.test(tr.color) ? tr.color : "#636C71";
      accent.style.background = safeCol;
      card.appendChild(accent);

      var head = make("div", "mx-head");
      head.appendChild(make("span", "mx-idx", isMaster ? "M" : "#" + idx));
      var nameEl = make("span", "mx-name", tName);
      nameEl.title = tName;
      head.appendChild(nameEl);
      card.appendChild(head);

      var curDb = num(tr.volume_db);
      var dbVal = curDb != null ? Math.max(-60, Math.min(5.6, curDb)) : -60;
      var dbEl = make("div", "mx-db", curDb == null ? "-∞ dB" : (curDb > 0 ? "+" : "") + curDb.toFixed(1) + " dB");
      card.appendChild(dbEl);

      var slider = make("input", "mx-fader");
      slider.type = "range";
      slider.setAttribute("min", "-60");
      slider.setAttribute("max", "5.6");
      slider.setAttribute("step", "0.5");
      slider.value = String(Math.round(dbVal * 2) / 2);
      slider.disabled = busy || offline;
      slider.title = offline ? "FL Studio bridge offline" : ("Adjust " + tName + " volume (dB)");
      slider.setAttribute("aria-label", tName + " volume in dB");
      slider.dataset.mixerKey = "vol:" + idx;
      slider.addEventListener("input", function () {
        var preview = Number(slider.value);
        if (isFinite(preview)) {
          text(dbEl, preview <= -60 ? "-∞ dB" : (preview > 0 ? "+" : "") + preview.toFixed(1) + " dB");
        }
      });
      slider.addEventListener("change", function () {
        if (isBridgeOffline()) return;
        var targetDb = Number(slider.value);
        if (!isFinite(targetDb)) return;
        targetDb = Math.max(-60, Math.min(5.6, Math.round(targetDb * 10) / 10));
        callTool("mixer_set_volume_db", { track: idx, db: targetDb }, tName + " " + targetDb.toFixed(1) + " dB");
      });
      card.appendChild(slider);

      var btns = make("div", "mx-btns");
      var muted = tr.is_muted === true;
      var solo = tr.is_solo === true;
      var muteBtn = make("button", "mx-btn mx-mute" + (muted ? " on" : ""), "M");
      muteBtn.type = "button";
      muteBtn.disabled = busy || offline;
      muteBtn.setAttribute("aria-pressed", muted ? "true" : "false");
      muteBtn.setAttribute("aria-label", (muted ? "Unmute " : "Mute ") + tName);
      muteBtn.title = offline ? "FL Studio bridge offline" : (muted ? "Unmute " + tName : "Mute " + tName);
      muteBtn.dataset.mixerKey = "mute:" + idx;
      muteBtn.addEventListener("click", function () {
        if (isBridgeOffline()) return;
        var nextMuted = !muted;
        callTool("mixer_mute", { track: idx, muted: nextMuted }, tName + (nextMuted ? " muted" : " unmuted"));
      });

      var soloBtn = make("button", "mx-btn mx-solo" + (solo ? " on" : ""), "S");
      soloBtn.type = "button";
      soloBtn.disabled = busy || offline;
      soloBtn.setAttribute("aria-pressed", solo ? "true" : "false");
      soloBtn.setAttribute("aria-label", (solo ? "Unsolo " : "Solo ") + tName);
      soloBtn.title = offline ? "FL Studio bridge offline" : (solo ? "Unsolo " + tName : "Solo " + tName);
      soloBtn.dataset.mixerKey = "solo:" + idx;
      soloBtn.addEventListener("click", function () {
        if (isBridgeOffline()) return;
        var nextSolo = !solo;
        callTool("mixer_solo", { track: idx, solo: nextSolo }, tName + (nextSolo ? " soloed" : " unsoloed"));
      });

      btns.appendChild(muteBtn);
      btns.appendChild(soloBtn);
      card.appendChild(btns);
      grid.appendChild(card);

      if (focusedKey === "mute:" + idx && !muteBtn.disabled) muteBtn.focus();
      else if (focusedKey === "solo:" + idx && !soloBtn.disabled) soloBtn.focus();
      else if (focusedKey === "vol:" + idx && !slider.disabled) slider.focus();
    });
  }

  function renderRefMatch() {
    var root = $("ref-match-svg");
    var scoreBadge = $("ref-match-score");
    var metaEl = $("ref-match-meta");
    var actionsList = $("ref-match-actions");
    var mixTabBadge = $("tab-mix-badge");
    if (!root) return;
    var rm = state.reference_match && typeof state.reference_match === "object" ? state.reference_match : null;
    var sig = safeSig(rm);
    if (sig !== null && sig === sectionSigs.refMatch) return;
    sectionSigs.refMatch = sig;
    root.replaceChildren();
    if (actionsList) actionsList.replaceChildren();

    var W = 640, H = 220, L = 38, R = 12, T = 26, B = 54;
    if (!rm) {
      if (scoreBadge) scoreBadge.hidden = true;
      if (metaEl) text(metaEl, "");
      if (actionsList) actionsList.hidden = true;
      if (mixTabBadge && !(state.delivery_compliance && typeof state.delivery_compliance === "object")) {
        mixTabBadge.hidden = true;
      }
      root.appendChild(svg("text", { x: W / 2, y: H / 2, fill: "#8b939e", "font-size": 12, "text-anchor": "middle" },
        "No reference mix match yet — run Match My Mix to Reference"));
      return;
    }

    var score = num(rm.match_score);
    if (scoreBadge) {
      if (score != null) {
        var rounded = Math.round(score);
        var sCls = rounded >= 80 ? "ok" : (rounded >= 60 ? "chg" : "bad");
        scoreBadge.hidden = false;
        scoreBadge.className = "badge " + sCls;
        text(scoreBadge, "Match " + rounded + "/100");
        if (mixTabBadge) {
          mixTabBadge.hidden = false;
          mixTabBadge.className = "tab-badge " + (rounded >= 80 ? "ok" : (rounded >= 60 ? "warn" : "bad"));
          text(mixTabBadge, String(rounded));
        }
      } else {
        scoreBadge.hidden = true;
      }
    }
    if (metaEl) {
      var parts = [];
      if (rm.reference_name) parts.push("vs " + rm.reference_name);
      if (rm.platform) parts.push(String(rm.platform).replace(/_/g, " "));
      text(metaEl, parts.join(" · "));
    }

    // Normalize bands into 7-band lookup
    var byKey = {};
    if (Array.isArray(rm.bands)) {
      rm.bands.forEach(function (b) {
        if (b && typeof b === "object" && b.key) byKey[String(b.key).toLowerCase()] = b;
      });
    } else if (rm.bands && typeof rm.bands === "object") {
      Object.keys(rm.bands).forEach(function (k) {
        byKey[k.toLowerCase()] = rm.bands[k];
      });
    } else if (rm.deltas && rm.deltas.bands && typeof rm.deltas.bands === "object") {
      Object.keys(rm.deltas.bands).forEach(function (k) {
        byKey[k.toLowerCase()] = rm.deltas.bands[k];
      });
    }

    var lo = -36, hi = 0;
    STUDIO_BAND_ORDER.forEach(function (spec) {
      var b = byKey[spec.key];
      if (!b) return;
      [num(b.mix_relative_db), num(b.reference_relative_db)].forEach(function (v) {
        if (v != null && v < lo) lo = Math.max(-48, Math.floor(v / 6) * 6);
      });
    });
    var plotH = H - T - B;
    function yPos(db) {
      return T + (1 - (Math.max(lo, Math.min(hi, db)) - lo) / (hi - lo)) * plotH;
    }
    for (var g = lo; g <= hi; g += 12) {
      root.appendChild(svg("line", { x1: L, x2: W - R, y1: yPos(g), y2: yPos(g), stroke: "#2c3138", "stroke-width": 1 }));
      root.appendChild(svg("text", { x: L - 6, y: yPos(g) + 3, fill: "#8b939e", "font-size": 10, "text-anchor": "end" }, g));
    }

    var colW = (W - L - R) / STUDIO_BAND_ORDER.length;
    STUDIO_BAND_ORDER.forEach(function (spec, i) {
      var cx = L + colW * (i + 0.5);
      var b = byKey[spec.key] || {};
      var mDb = num(b.mix_relative_db);
      var rDb = num(b.reference_relative_db);
      var delta = num(b.tonal_delta_db);
      if (delta == null && mDb != null && rDb != null) delta = mDb - rDb;
      var mixW = num(b.mix_stereo_width);

      var barW = Math.max(10, Math.min(22, colW * 0.24));
      if (rDb != null) {
        var ry = yPos(rDb);
        root.appendChild(svg("rect", {
          x: (cx - barW - 2).toFixed(1),
          y: ry.toFixed(1),
          width: barW.toFixed(1),
          height: Math.max(1, (T + plotH) - ry).toFixed(1),
          rx: 2,
          fill: "rgba(90,176,240,0.72)"
        }));
      }
      if (mDb != null) {
        var my = yPos(mDb);
        root.appendChild(svg("rect", {
          x: (cx + 2).toFixed(1),
          y: my.toFixed(1),
          width: barW.toFixed(1),
          height: Math.max(1, (T + plotH) - my).toFixed(1),
          rx: 2,
          fill: "rgba(242,155,56,0.9)"
        }));
      }
      if (delta != null) {
        var absD = Math.abs(delta);
        var dCol = absD <= 1.5 ? "#4cc38a" : (absD <= 3.5 ? "#e8b84a" : "#ef5f5f");
        root.appendChild(svg("text", {
          x: cx.toFixed(1),
          y: 16,
          fill: dCol,
          "font-size": 10,
          "font-weight": 600,
          "text-anchor": "middle"
        }, (delta > 0 ? "+" : "") + delta.toFixed(1) + " dB"));
      }
      root.appendChild(svg("text", {
        x: cx.toFixed(1),
        y: T + plotH + 15,
        fill: "#e4e7eb",
        "font-size": 10,
        "text-anchor": "middle"
      }, spec.label));

      // Per-band stereo width indicator bar + label
      var wtW = Math.max(28, colW * 0.62);
      var wtX = cx - wtW / 2;
      var wtY = T + plotH + 22;
      root.appendChild(svg("rect", { x: wtX.toFixed(1), y: wtY, width: wtW.toFixed(1), height: 4, rx: 2, fill: "#0c0e10" }));
      if (mixW != null) {
        var fillW = Math.max(1, Math.min(1, mixW) * wtW);
        root.appendChild(svg("rect", { x: wtX.toFixed(1), y: wtY, width: fillW.toFixed(1), height: 4, rx: 2, fill: "#4cc38a" }));
        root.appendChild(svg("text", {
          x: cx.toFixed(1),
          y: wtY + 15,
          fill: "#8b939e",
          "font-size": 9,
          "text-anchor": "middle"
        }, "W " + Math.round(Math.max(0, Math.min(1, mixW)) * 100) + "%"));
      }
    });

    var acts = Array.isArray(rm.actions) ? rm.actions.slice(0, 5) : [];
    if (actionsList) {
      actionsList.hidden = !acts.length;
      acts.forEach(function (act) {
        if (!act || typeof act !== "object") return;
        var li = make("li");
        if (act.category) {
          var prioCls = act.priority === 1 ? "bad" : (act.priority === 2 ? "chg" : "");
          li.appendChild(make("span", "badge" + (prioCls ? " " + prioCls : ""), String(act.category).replace(/_/g, " ")));
        }
        if (act.summary) li.appendChild(make("span", null, String(act.summary)));
        if (act.recommended_move) li.appendChild(make("span", "ref-act-move", String(act.recommended_move)));
        actionsList.appendChild(li);
      });
    }
  }

  function renderDelivery() {
    var metricsEl = $("delivery-metrics");
    var grid = $("delivery-platforms");
    var emptyEl = $("delivery-empty");
    var metaEl = $("delivery-meta");
    if (!grid || !metricsEl || !emptyEl) return;
    var dc = state.delivery_compliance && typeof state.delivery_compliance === "object" ? state.delivery_compliance : null;
    var sig = safeSig(dc);
    if (sig !== null && sig === sectionSigs.delivery) return;
    sectionSigs.delivery = sig;
    metricsEl.replaceChildren();
    grid.replaceChildren();

    if (!dc) {
      metricsEl.hidden = true;
      grid.hidden = true;
      emptyEl.hidden = false;
      if (metaEl) text(metaEl, "");
      return;
    }

    emptyEl.hidden = true;
    metricsEl.hidden = false;
    grid.hidden = false;
    if (metaEl) text(metaEl, dc.source ? String(dc.source) : "");

    function metricPill(label, val, cls) {
      metricsEl.appendChild(make("span", "badge" + (cls ? " " + cls : ""), label + " " + val));
    }
    var lufs = num(dc.integrated_lufs);
    var tp = num(dc.true_peak_dbtp);
    var mono = num(dc.mono_loss_db);
    var dco = num(dc.dc_offset);
    metricPill("LUFS", lufs == null ? "–" : lufs.toFixed(1), lufs != null && lufs > -7 ? "chg" : "ok");
    metricPill("True Peak", tp == null ? "–" : (tp > 0 ? "+" : "") + tp.toFixed(1) + " dBTP", tp != null && tp > -1 ? "bad" : "ok");
    metricPill("Mono Loss", mono == null ? "–" : mono.toFixed(1) + " dB", mono != null && mono < -3 ? "bad" : (mono != null && mono < -1.5 ? "chg" : "ok"));
    metricPill("DC Offset", dco == null ? "–" : dco.toFixed(4), dco != null && Math.abs(dco) > 0.01 ? "bad" : "ok");

    var plats = dc.platforms && typeof dc.platforms === "object" ? dc.platforms : {};
    DELIVERY_PLATFORMS.forEach(function (spec) {
      var entry = plats[spec.key];
      if (!entry && spec.key === "tidal") entry = plats.tidal_amazon;
      if (!entry && spec.key === "club") entry = plats.club_dj;
      var st = entry && typeof entry.status === "string" ? entry.status.toLowerCase() : "";
      var pillSt = st === "pass" || st === "warn" || st === "fail" ? st : "";
      var card = make("div", "dlv-card" + (pillSt ? " " + pillSt : ""));
      var top = make("div", "dlv-top");
      top.appendChild(make("span", "dlv-name", spec.label));
      top.appendChild(make("span", "dlv-pill" + (pillSt ? " " + pillSt : ""), pillSt ? pillSt.toUpperCase() : "N/A"));
      card.appendChild(top);
      var tgtLufs = entry && num(entry.target_lufs) != null ? entry.target_lufs : spec.targetLufs;
      var maxTp = entry && num(entry.max_true_peak_dbtp) != null ? entry.max_true_peak_dbtp : spec.maxTp;
      card.appendChild(make("div", "dlv-spec", tgtLufs.toFixed(1) + " LUFS · " + maxTp.toFixed(1) + " dBTP"));
      var noteText = "";
      if (entry && Array.isArray(entry.notes) && entry.notes.length) {
        noteText = String(entry.notes[0]);
      } else if (entry && num(entry.loudness_penalty_db) != null && entry.loudness_penalty_db < -0.2) {
        noteText = "Turned down " + entry.loudness_penalty_db.toFixed(1) + " dB by normalization";
      } else if (pillSt === "pass") {
        noteText = "Ready for release";
      }
      if (noteText) card.appendChild(make("div", "dlv-note", noteText));
      grid.appendChild(card);
    });
  }

  function renderHealth() {
    var pill = $("health-pill");
    var summaryPill = $("health-summary-pill");
    var tabBadge = $("tab-setup-badge");
    var list = $("health-checks");
    if (!list) return;
    var h = state.health && typeof state.health === "object" ? state.health : null;
    var checks = h && Array.isArray(h.checks) ? h.checks : [];
    var issueCount = h && num(h.issue_count) != null ? h.issue_count : checks.filter(function (c) { return c && c.status === "fail"; }).length;
    var warnCount = h && num(h.warn_count) != null ? h.warn_count : checks.filter(function (c) { return c && c.status === "warn"; }).length;

    // Fallback check derived from bridge status when state.health hasn't arrived yet.
    var fallbackChecks = checks;
    if (!h) {
      var b = state.bridge || {};
      var bStatus = b.connected === true ? "pass" : (b.connected === false ? "fail" : "warn");
      if (b.connected === false) issueCount = 1;
      fallbackChecks = [{
        id: "bridge",
        label: "FL Studio Bridge",
        status: bStatus,
        summary: b.connected === true ? "Connected to FL Studio" : (b.connected === false ? "FL Studio bridge offline" : "Bridge status unknown — click Run Self-Test"),
        hint: b.connected === true ? "" : "Open FL Studio with fLMCP Bridge enabled, then click Run Self-Test."
      }];
    }

    var pillCls = "";
    var pillText = "Studio Check";
    if (h || (state.bridge && typeof state.bridge.connected === "boolean")) {
      if (issueCount > 0) {
        pillCls = "bad";
        pillText = issueCount + (issueCount === 1 ? " issue" : " issues");
      } else if (warnCount > 0) {
        pillCls = "busy";
        pillText = warnCount + (warnCount === 1 ? " warning" : " warnings");
      } else {
        pillCls = "ok";
        pillText = "Studio Ready";
      }
    }
    if (pill) {
      pill.className = "pill health-pill" + (pillCls ? " " + pillCls : "");
      text(pill, pillText);
    }
    if (summaryPill) {
      summaryPill.className = "pill" + (pillCls ? " " + pillCls : "");
      text(summaryPill, pillText);
    }
    if (tabBadge) {
      var totalAlerts = issueCount + warnCount;
      if (totalAlerts > 0) {
        tabBadge.hidden = false;
        tabBadge.className = "tab-badge " + (issueCount > 0 ? "bad" : "warn");
        text(tabBadge, String(totalAlerts));
      } else {
        tabBadge.hidden = true;
      }
    }

    var sig = safeSig({ c: fallbackChecks, d: h && h.open_dialogs });
    if (sig !== null && sig === sectionSigs.health) return;
    sectionSigs.health = sig;
    list.replaceChildren();
    fallbackChecks.forEach(function (chk) {
      if (!chk || typeof chk !== "object") return;
      var rawSt = String(chk.status || "warn").toLowerCase();
      var st = (rawSt === "pass" || rawSt === "warn" || rawSt === "fail" || rawSt === "skipped") ? rawSt : "warn";
      var li = make("li", st);
      var head = make("div", "hl-head");
      var bCls = st === "pass" ? "ok" : (st === "fail" ? "bad" : (st === "warn" ? "chg" : ""));
      head.appendChild(make("span", "badge" + (bCls ? " " + bCls : ""), st.toUpperCase()));
      head.appendChild(make("span", "hl-label", String(chk.label || chk.id || "Check")));
      li.appendChild(head);
      if (chk.summary) li.appendChild(make("span", "hl-summary", String(chk.summary)));
      if (chk.hint) li.appendChild(make("div", "hl-hint", String(chk.hint)));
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
        renderABWaveform();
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
  function stopAB() {
    ["a", "b"].forEach(function (side) {
      var el = abEl(side);
      if (!el) return;
      if (el.pause && el.paused === false) el.pause();
      seek(el, 0);
    });
    abLast = null;
    renderAB();
  }
  function fmtTime(sec) {
    var s = num(sec);
    if (s == null || s < 0) return "0:00";
    var whole = Math.floor(s);
    var mins = Math.floor(whole / 60);
    var rem = whole % 60;
    return mins + ":" + (rem < 10 ? "0" : "") + rem;
  }
  function applyABVolumes() {
    var ab = abState();
    var bl = num(ab.before_lufs), al = num(ab.after_lufs);
    var volA = 1.0, volB = 1.0;
    if (abLevelMatch && bl != null && al != null) {
      if (al > bl) {
        volB = Math.max(0.01, Math.min(1.0, Math.pow(10, (bl - al) / 20)));
      } else if (bl > al) {
        volA = Math.max(0.01, Math.min(1.0, Math.pow(10, (al - bl) / 20)));
      }
    }
    try { abEl("a").volume = volA; } catch (e) { /* ignore */ }
    try { abEl("b").volume = volB; } catch (e) { /* ignore */ }
  }
  function renderABTime() {
    var timeEl = $("ab-time");
    if (!timeEl) return;
    var ab = abState();
    var side = isPlaying(abEl("a")) ? "a" : isPlaying(abEl("b")) ? "b"
      : (abLast || (abUri("a") ? "a" : abUri("b") ? "b" : null));
    if (!side) {
      text(timeEl, "0:00 / 0:00");
      return;
    }
    var activeEl = abEl(side);
    var cur = num(activeEl && activeEl.currentTime);
    var dur = num(activeEl && activeEl.duration);
    if (dur == null || dur <= 0) {
      dur = side === "a" ? num(ab.before_seconds) : num(ab.after_seconds);
      if (dur == null || dur <= 0) dur = num(ab.before_seconds) || num(ab.after_seconds);
    }
    text(timeEl, fmtTime(cur == null ? 0 : cur) + " / " + fmtTime(dur));
  }
  function signed(v, digits) { return (v > 0 ? "+" : "") + v.toFixed(digits); }
  // ---- A / B waveform preview canvas --------------------------------------------
  var B64_CHARS = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
  function decodeBase64Bytes(b64, maxBytes) {
    var s = String(b64 || "");
    var cap = num(maxBytes) != null && maxBytes > 0 ? Math.floor(maxBytes) : MAX_WAV_DECODE_BYTES;
    var est = Math.min(cap, Math.ceil((s.length * 3) / 4));
    var hasU8 = typeof Uint8Array === "function";
    if (est <= 0) return hasU8 ? new Uint8Array(0) : [];
    var out = hasU8 ? new Uint8Array(est) : [];
    var outLen = 0;
    var buf = 0, bits = 0;
    for (var i = 0; i < s.length; i++) {
      var code = s.charCodeAt(i);
      if (code <= 32) continue;
      if (code === 61) break;
      var idx = B64_CHARS.indexOf(s.charAt(i));
      if (idx < 0) return hasU8 ? new Uint8Array(0) : [];
      buf = (buf << 6) | idx;
      bits += 6;
      if (bits >= 8) {
        bits -= 8;
        if (outLen >= cap) break;
        out[outLen++] = (buf >> bits) & 255;
      }
    }
    return hasU8 ? out.subarray(0, outLen) : out;
  }
  function u16le(bytes, off) { return (bytes[off] || 0) | ((bytes[off + 1] || 0) << 8); }
  function u32le(bytes, off) {
    return ((bytes[off] || 0) | ((bytes[off + 1] || 0) << 8) |
      ((bytes[off + 2] || 0) << 16) | ((bytes[off + 3] || 0) << 24)) >>> 0;
  }
  function fallbackPeaks(seedText, bins) {
    var sample = String(seedText || "").slice(0, MAX_FALLBACK_SEED_CHARS);
    var out = [];
    var h = 2166136261 >>> 0;
    for (var i = 0; i < sample.length; i++) {
      h = Math.imul(h ^ sample.charCodeAt(i), 16777619) >>> 0;
    }
    for (var b = 0; b < bins; b++) {
      h = (Math.imul(h, 1664525) + 1013904223) >>> 0;
      var env = Math.sin((b + 0.5) / bins * Math.PI);
      out.push(Math.max(0.08, Math.min(0.92, (0.25 + ((h & 255) / 255) * 0.65) * (0.4 + 0.6 * env))));
    }
    return out;
  }
  function extractWavPeaks(uri, bins) {
    if (!uri) return null;
    var comma = uri.indexOf(",");
    if (/^data:audio\//i.test(uri) && comma > 0) {
      var b64Part = uri.slice(comma + 1);
      var head = "";
      for (var hi = 0; hi < b64Part.length && head.length < 16; hi++) {
        if (b64Part.charCodeAt(hi) > 32) head += b64Part.charAt(hi);
      }
      if (head.indexOf("UklGR") === 0) {
        var bytes = decodeBase64Bytes(b64Part, MAX_WAV_DECODE_BYTES);
        if (bytes.length >= 44 &&
            bytes[0] === 82 && bytes[1] === 73 && bytes[2] === 70 && bytes[3] === 70 &&
            bytes[8] === 87 && bytes[9] === 65 && bytes[10] === 86 && bytes[11] === 69) {
          var channels = 1, bitsPerSample = 16, dataOff = -1, dataLen = 0;
          var pos = 12;
          while (pos + 8 <= bytes.length) {
            var cid = String.fromCharCode(bytes[pos], bytes[pos + 1], bytes[pos + 2], bytes[pos + 3]);
            var clen = u32le(bytes, pos + 4);
            var body = pos + 8;
            if (cid === "fmt " && body + 16 <= bytes.length) {
              channels = Math.max(1, u16le(bytes, body + 2));
              bitsPerSample = u16le(bytes, body + 14) || 16;
            } else if (cid === "data") {
              dataOff = body;
              dataLen = Math.min(clen, bytes.length - body);
              break;
            }
            pos = body + clen + (clen & 1);
          }
          var bytesPerSample = Math.max(1, Math.floor(bitsPerSample / 8));
          var frameBytes = bytesPerSample * channels;
          if (dataOff >= 0 && dataLen >= frameBytes && frameBytes > 0) {
            var totalFrames = Math.floor(dataLen / frameBytes);
            var peaks = [];
            for (var b = 0; b < bins; b++) {
              var f0 = Math.floor((b * totalFrames) / bins);
              var f1 = Math.max(f0 + 1, Math.floor(((b + 1) * totalFrames) / bins));
              var step = Math.max(1, Math.floor((f1 - f0) / 32));
              var peak = 0;
              for (var f = f0; f < f1 && f < totalFrames; f += step) {
                var sOff = dataOff + f * frameBytes;
                var val = 0;
                if (bitsPerSample === 8) {
                  val = Math.abs((bytes[sOff] - 128) / 128);
                } else if (bitsPerSample === 16 && sOff + 1 < bytes.length) {
                  var s16 = bytes[sOff] | (bytes[sOff + 1] << 8);
                  if (s16 >= 32768) s16 -= 65536;
                  val = Math.abs(s16 / 32768);
                } else if (bitsPerSample === 24 && sOff + 2 < bytes.length) {
                  var s24 = bytes[sOff] | (bytes[sOff + 1] << 8) | (bytes[sOff + 2] << 16);
                  if (s24 >= 8388608) s24 -= 16777216;
                  val = Math.abs(s24 / 8388608);
                } else if (sOff + 1 < bytes.length) {
                  var sAlt = bytes[sOff] | (bytes[sOff + 1] << 8);
                  if (sAlt >= 32768) sAlt -= 65536;
                  val = Math.abs(sAlt / 32768);
                }
                if (val > peak) peak = val;
              }
              peaks.push(Math.min(1, peak));
            }
            return peaks;
          }
        }
      }
    }
    return fallbackPeaks(uri, bins);
  }
  function canvasDim(el, prop, fallback) {
    var direct = num(el && el[prop]);
    if (direct != null && direct > 0) return direct;
    if (el && typeof el.getAttribute === "function") {
      var parsed = Number(el.getAttribute(prop));
      if (isFinite(parsed) && parsed > 0) return parsed;
    }
    return fallback;
  }
  function updateABWaveformAria() {
    var canvas = $("ab-waveform");
    if (!canvas || typeof canvas.setAttribute !== "function") return;
    var ab = abState();
    var side = isPlaying(abEl("a")) ? "a" : isPlaying(abEl("b")) ? "b"
      : (abLast || (abUri("a") ? "a" : abUri("b") ? "b" : null));
    var cur = 0;
    var dur = null;
    if (side) {
      var activeEl = abEl(side);
      var rawCur = num(activeEl && activeEl.currentTime);
      if (rawCur != null && rawCur >= 0) cur = rawCur;
      dur = num(activeEl && activeEl.duration);
      if (dur == null || dur <= 0) {
        dur = side === "a" ? num(ab.before_seconds) : num(ab.after_seconds);
        if (dur == null || dur <= 0) dur = num(ab.before_seconds) || num(ab.after_seconds);
      }
    }
    var hasDur = dur != null && dur > 0;
    var maxVal = hasDur ? Math.round(dur * 100) / 100 : 100;
    var clampedCur = hasDur ? Math.max(0, Math.min(dur, cur)) : 0;
    var nowVal = hasDur ? Math.round(clampedCur * 100) / 100 : 0;
    canvas.setAttribute("role", "slider");
    canvas.setAttribute("aria-valuemin", "0");
    canvas.setAttribute("aria-valuemax", String(maxVal));
    canvas.setAttribute("aria-valuenow", String(nowVal));
    canvas.setAttribute("aria-valuetext", fmtTime(clampedCur) + " of " + fmtTime(hasDur ? dur : 0));
  }
  function renderABWaveform() {
    renderABTime();
    updateABWaveformAria();
    var canvas = $("ab-waveform");
    if (!canvas || typeof canvas.getContext !== "function") return;
    var ctx = canvas.getContext("2d");
    if (!ctx) return;
    var cssW = canvasDim(canvas, "clientWidth", 0) || canvasDim(canvas, "width", 600);
    var cssH = canvasDim(canvas, "clientHeight", 0) || canvasDim(canvas, "height", 84);
    var dpr = Math.max(1, Math.min(3, num(window.devicePixelRatio) || 1));
    if (dpr > 1 && typeof ctx.setTransform === "function") {
      var targetW = Math.round(cssW * dpr);
      var targetH = Math.round(cssH * dpr);
      if (canvas.width !== targetW) canvas.width = targetW;
      if (canvas.height !== targetH) canvas.height = targetH;
      ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    } else if (typeof ctx.setTransform === "function") {
      ctx.setTransform(1, 0, 0, 1, 0, 0);
    }
    var w = cssW;
    var h = cssH;
    var bins = 96;
    ["a", "b"].forEach(function (side) {
      var u = abUri(side);
      if (abPeakUris[side] !== u) {
        abPeakUris[side] = u;
        abPeaks[side] = u ? extractWavPeaks(u, bins) : null;
      }
    });
    ctx.clearRect(0, 0, w, h);
    ctx.fillStyle = "#0c0e10";
    ctx.fillRect(0, 0, w, h);
    var mid = h / 2;
    ctx.strokeStyle = "#2c3138";
    ctx.lineWidth = 1;
    ctx.beginPath();
    ctx.moveTo(0, mid);
    ctx.lineTo(w, mid);
    ctx.stroke();

    function drawWave(peaks, color, upperBias) {
      if (!peaks || !peaks.length) return;
      var bw = w / peaks.length;
      ctx.fillStyle = color;
      for (var i = 0; i < peaks.length; i++) {
        var amp = Math.max(1.5, peaks[i] * (mid - 6));
        var x = i * bw;
        var barW = Math.max(1, bw - 1);
        if (upperBias < 0) {
          ctx.fillRect(x, mid - amp, barW, amp);
        } else if (upperBias > 0) {
          ctx.fillRect(x, mid, barW, amp);
        } else {
          ctx.fillRect(x, mid - amp, barW, amp * 2);
        }
      }
    }
    if (abPeaks.a && abPeaks.b) {
      drawWave(abPeaks.a, "rgba(242,155,56,0.78)", -1);
      drawWave(abPeaks.b, "rgba(90,176,240,0.78)", 1);
    } else if (abPeaks.a) {
      drawWave(abPeaks.a, "rgba(242,155,56,0.78)", 0);
    } else if (abPeaks.b) {
      drawWave(abPeaks.b, "rgba(90,176,240,0.78)", 0);
    }

    var activeSide = isPlaying(abEl("a")) ? "a" : isPlaying(abEl("b")) ? "b" : abLast;
    if (activeSide) {
      var activeEl = abEl(activeSide);
      var dur = num(activeEl && activeEl.duration);
      var cur = num(activeEl && activeEl.currentTime);
      if (dur != null && dur > 0 && cur != null) {
        var px = Math.max(0, Math.min(w, (cur / dur) * w));
        ctx.strokeStyle = "#e4e7eb";
        ctx.lineWidth = 1.5;
        ctx.beginPath();
        ctx.moveTo(px, 0);
        ctx.lineTo(px, h);
        ctx.stroke();
      }
    }
  }
  function renderAB() {
    var ab = abState();
    var uris = { a: abUri("a"), b: abUri("b") };
    $("ab-panel").hidden = !(uris.a || uris.b);
    var abCount = $("ab-count");
    if (abCount) {
      var deckCnt = (uris.a ? 1 : 0) + (uris.b ? 1 : 0);
      abCount.hidden = deckCnt === 0;
      text(abCount, deckCnt === 2 ? "A ↔ B" : (deckCnt === 1 ? "1 deck" : ""));
    }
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
    var hasAny = !!(uris.a || uris.b);
    var stopBtn = $("ab-stop");
    if (stopBtn) stopBtn.disabled = !hasAny;
    var loopBtn = $("ab-loop");
    if (loopBtn) {
      loopBtn.disabled = !hasAny;
      loopBtn.setAttribute("aria-pressed", abLoop ? "true" : "false");
      if (abLoop) loopBtn.classList.add("on"); else loopBtn.classList.remove("on");
    }
    ["a", "b"].forEach(function (side) {
      var el = abEl(side);
      if (el) el.loop = abLoop;
    });
    var bl = num(ab.before_lufs), al = num(ab.after_lufs), bt = num(ab.before_tp_db), at = num(ab.after_tp_db);
    var matchBtn = $("ab-level-match");
    var canMatch = bl != null && al != null && !!(uris.a && uris.b);
    if (matchBtn) {
      var matchOn = abLevelMatch && canMatch;
      matchBtn.disabled = !canMatch;
      matchBtn.setAttribute("aria-pressed", matchOn ? "true" : "false");
      if (matchOn) matchBtn.classList.add("on"); else matchBtn.classList.remove("on");
      if (!canMatch) {
        matchBtn.title = "Requires both before_lufs and after_lufs";
      } else if (matchOn) {
        var diffDb = Math.abs(al - bl).toFixed(1);
        matchBtn.title = al > bl
          ? "Matching loudness: B attenuated −" + diffDb + " dB"
          : (bl > al ? "Matching loudness: A attenuated −" + diffDb + " dB" : "Loudness matched (0.0 dB)");
      } else {
        matchBtn.title = "Attenuate the louder deck to match LUFS";
      }
    }
    applyABVolumes();
    var badges = $("ab-badges");
    badges.replaceChildren();
    function badge(cls, label, title) {
      var b = make("span", "badge" + (cls ? " " + cls : ""), label);
      if (title) b.title = title;
      badges.appendChild(b);
    }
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
    renderABWaveform();
  }

  // ---- takes & variations ---------------------------------------------------------
  function sanitizeTakeAudioSrc(uri) {
    if (typeof uri !== "string") return null;
    var m = /^data:audio\/([a-z0-9.+-]+);base64,([A-Za-z0-9+/=\s]+)$/i.exec(uri);
    if (m) {
      var subtype = encodeURIComponent(m[1].toLowerCase());
      var b64 = m[2].replace(/\s+/g, "");
      if (!b64) return null;
      return "data:audio/" + subtype + ";base64," + encodeURIComponent(b64)
        .replace(/%2F/g, "/").replace(/%2B/g, "+").replace(/%3D/g, "=");
    }
    if (BLOB_URI_RE.test(uri)) {
      return "blob:" + encodeURIComponent(uri.slice(5)).replace(/%2F/g, "/").replace(/%3A/g, ":");
    }
    return null;
  }
  function takePreview(take, uri) {
    var safeUri = sanitizeTakeAudioSrc(uri);
    if (!safeUri) return document.createElement("span");
    var key = String(take.take_id);
    var cached = takeAudio.get(key);
    if (cached && cached.uri === safeUri) {
      cached.el.setAttribute("aria-label", "Preview " + (take.label || key));
      return cached.el;
    }
    if (cached) unloadAudio(cached.el);
    var el = document.createElement("audio");
    el.controls = true;
    el.preload = "none";
    el.src = safeUri;
    el.setAttribute("aria-label", "Preview " + (take.label || key));
    el.addEventListener("play", function () {
      pauseABAudios();
      pauseTakeAudios(el);
    });
    takeAudio.set(key, { uri: safeUri, el: el });
    return el;
  }
  function renderTakes() {
    var list = $("takes");
    var takes = (Array.isArray(state.takes) ? state.takes : []).filter(function (t) {
      return t && typeof t === "object" && t.take_id != null && t.take_id !== "";
    });
    var sig = safeSig({
      t: takes.slice(0, 48),
      b: !!busy,
      a: armedKey && armedKey.indexOf("discard:") === 0 ? armedKey : null
    });
    if (sig !== null && sig === sectionSigs.takes) return;
    sectionSigs.takes = sig;
    var focusedKey = document.activeElement && document.activeElement.dataset && document.activeElement.dataset.takeKey;
    list.replaceChildren();
    $("takes-panel").hidden = !takes.length;
    var takesCount = $("takes-count");
    if (takesCount) {
      var pendingCnt = takes.filter(function (t) {
        var st = String(t.status || "pending").trim().toLowerCase();
        return !TAKE_STATUSES[st] || st === "pending";
      }).length;
      takesCount.hidden = !takes.length;
      text(takesCount, pendingCnt > 0 ? (pendingCnt + " pending") : (takes.length + " takes"));
    }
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
    var jobs = (Array.isArray(state.jobs) ? state.jobs : []).filter(function (j) {
      return j && typeof j === "object" && j.job_id != null && j.job_id !== "";
    });
    var sig = safeSig({ j: jobs.slice(0, 12), b: !!busy });
    if (sig !== null && sig === sectionSigs.jobs) return;
    sectionSigs.jobs = sig;
    var focusedKey = document.activeElement && document.activeElement.dataset && document.activeElement.dataset.jobKey;
    list.replaceChildren();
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
      var cancelBtn = null;
      var cancelKey = "cancel:" + id;
      if (active) {
        var cancel = make("button", "danger", "Cancel");
        cancel.type = "button";
        cancel.disabled = busy || j.cancel_requested === true;
        cancel.dataset.jobKey = cancelKey;
        cancel.setAttribute("aria-label", "Cancel " + name);
        cancel.addEventListener("click", function () {
          callTool("job_cancel", { job_id: id }, name).then(function (ok) {
            if (ok) { mergeJob({ job_id: id, cancel_requested: true }); render(); }
          });
        });
        li.appendChild(cancel);
        cancelBtn = cancel;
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
      if (cancelBtn && focusedKey === cancelKey && !cancelBtn.disabled) cancelBtn.focus();
    });
  }

  function render() {
    var offline = isBridgeOffline();
    ["refresh", "checkpoint", "btn-run-selftest"].forEach(function (id) {
      var el = $(id);
      if (el) el.disabled = busy;
    });
    [
      ["btn-transport-play", "Start or pause FL Studio playback"],
      ["btn-transport-stop", "Stop FL Studio playback and reset playhead"],
      ["btn-project-save", "Save the currently open FL Studio project"]
    ].forEach(function (pair) {
      var el = $(pair[0]);
      if (!el) return;
      el.disabled = busy || offline;
      el.title = offline ? "FL Studio bridge offline" : pair[1];
    });
    var m = state.morph || {};
    var morphReady = !!(m.from && m.to);
    var apply = $("apply-morph");
    apply.disabled = busy || offline || !morphReady;
    apply.title = offline
      ? "FL Studio bridge offline"
      : morphReady
        ? "Morph " + (m.plugin || "the plugin") + " between " + m.from + " and " + m.to
        : "Save two patch snapshots of the same plugin first, then Refresh";
    var topEntry = topUndoableJournalEntry();
    var topTool = topEntry && typeof topEntry.tool === "string" && topEntry.tool.trim()
      ? topEntry.tool.trim()
      : "";
    var humanTop = topTool ? humanizeToolAction(topTool, topEntry && topEntry.summary) : "";
    var undoDisplay = topTool ? (topTool.indexOf(".") >= 0 ? humanTop : topTool) : "";
    var undoLabel = undoDisplay ? ("Undo: " + undoDisplay) : "Undo Last Action";
    var flUndoConfirm = topJournalNeedsFlUndo() ? "Confirm FL Undo" : null;
    var ckBtn = $("checkpoint");
    showArmed(ckBtn, "checkpoint_rollback", undoLabel, undoLabel, flUndoConfirm);
    if (ckBtn) {
      ckBtn.title = topTool
        ? ("Undo " + humanTop + " (" + topTool + ")")
        : "Undo the most recent journaled fLMCP action";
    }
    renderHeader(); renderBridge(); renderConnMode(); renderLiveMeterStrip();
    renderSyncBanner(); renderJobs(); renderMixer(); renderAB(); renderTakes();
    renderVersions(); renderDiff(); renderRefMatch(); renderDelivery();
    renderEnergy(); renderMeters(); renderMorph(); renderJournal(); renderHealth();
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
      return;
    }
    var t = $("toast");
    var tCls = t ? String(t.className || "") : "";
    if (t && /\berr\b/.test(tCls) && /\bshow\b/.test(tCls)) {
      dismissToast();
    }
  });
  // DAW shortcuts: Space (Play/Pause), Ctrl/Cmd+S (Save in FL), and `a`/`b` (A/B audition).
  window.addEventListener("keydown", function (event) {
    if (event.repeat) return;
    var key = typeof event.key === "string" ? event.key.toLowerCase() : "";
    if ((event.ctrlKey || event.metaKey) && !event.altKey && key === "s") {
      if (busy || isBridgeOffline()) return;
      if (typeof event.preventDefault === "function") event.preventDefault();
      callTool("project_save", {}, "Save");
      return;
    }
    if (!event.ctrlKey && !event.metaKey && !event.altKey && (event.key === " " || event.code === "Space")) {
      var spTarget = event.target;
      var spTag = spTarget && typeof spTarget.tagName === "string" ? spTarget.tagName.toUpperCase() : "";
      if (isTypingTarget(spTarget) || spTag === "BUTTON" || spTag === "A" || spTag === "AUDIO" || spTag === "VIDEO") return;
      if (busy || isBridgeOffline()) return;
      if (typeof event.preventDefault === "function") event.preventDefault();
      callTool("transport_play", {}, "Play");
      return;
    }
    if ((key !== "a" && key !== "b") || event.ctrlKey || event.metaKey || event.altKey) return;
    if (isTypingTarget(event.target)) return;
    if (!abUri(key)) return;
    if (typeof event.preventDefault === "function") event.preventDefault();
    playSide(key);
  });
  $("ab-play-a").addEventListener("click", function () { playSide("a"); });
  $("ab-play-b").addEventListener("click", function () { playSide("b"); });
  $("ab-toggle").addEventListener("click", toggleAB);
  var abStopBtn = $("ab-stop");
  if (abStopBtn) abStopBtn.addEventListener("click", stopAB);
  var abLoopBtn = $("ab-loop");
  if (abLoopBtn) {
    abLoopBtn.addEventListener("click", function () {
      abLoop = !abLoop;
      renderAB();
    });
  }
  var abMatchBtn = $("ab-level-match");
  if (abMatchBtn) {
    abMatchBtn.addEventListener("click", function () {
      abLevelMatch = !abLevelMatch;
      renderAB();
    });
  }
  ["a", "b"].forEach(function (side) {
    var el = abEl(side), other = abEl(side === "a" ? "b" : "a");
    el.addEventListener("play", function () {
      if (other && other.pause && other.paused === false) other.pause();
      pauseTakeAudios();
      renderAB();
    });
    ["pause", "ended", "timeupdate", "loadedmetadata"].forEach(function (ev) { el.addEventListener(ev, renderABWaveform); });
    ["pause", "ended"].forEach(function (ev) { el.addEventListener(ev, renderAB); });
  });
  var waveCanvas = $("ab-waveform");
  if (waveCanvas) {
    waveCanvas.tabIndex = 0;
    if (typeof waveCanvas.setAttribute === "function") {
      waveCanvas.setAttribute("tabindex", "0");
      waveCanvas.setAttribute("role", "slider");
      waveCanvas.setAttribute("aria-valuemin", "0");
      var hasGetAttr = typeof waveCanvas.getAttribute === "function";
      if (!hasGetAttr || !waveCanvas.getAttribute("aria-valuemax")) waveCanvas.setAttribute("aria-valuemax", "100");
      if (!hasGetAttr || !waveCanvas.getAttribute("aria-valuenow")) waveCanvas.setAttribute("aria-valuenow", "0");
    }
  }
  if (waveCanvas && typeof waveCanvas.addEventListener === "function") {
    waveCanvas.addEventListener("keydown", function (event) {
      if (!event || (event.key !== "ArrowLeft" && event.key !== "ArrowRight" && event.key !== "Home" && event.key !== "End")) return;
      var side = isPlaying(abEl("a")) ? "a" : isPlaying(abEl("b")) ? "b" : (abLast || (abUri("a") ? "a" : abUri("b") ? "b" : null));
      if (!side) return;
      var targetEl = abEl(side);
      var ab = abState();
      var dur = num(targetEl && targetEl.duration);
      if (dur == null || dur <= 0) {
        dur = side === "a" ? num(ab.before_seconds) : num(ab.after_seconds);
      }
      if (dur == null || dur <= 0) return;
      var cur = num(targetEl && targetEl.currentTime);
      if (cur == null) cur = 0;
      var nextPos;
      if (event.key === "Home") nextPos = 0;
      else if (event.key === "End") nextPos = dur;
      else nextPos = Math.max(0, Math.min(dur, cur + (event.key === "ArrowRight" ? 2 : -2)));
      if (typeof event.preventDefault === "function") event.preventDefault();
      abLast = side;
      seek(targetEl, nextPos);
      renderABWaveform();
    });
    waveCanvas.addEventListener("click", function (event) {
      var side = isPlaying(abEl("a")) ? "a" : isPlaying(abEl("b")) ? "b" : (abLast || (abUri("a") ? "a" : abUri("b") ? "b" : null));
      if (!side) return;
      var targetEl = abEl(side);
      var dur = num(targetEl && targetEl.duration);
      if (dur == null || dur <= 0) return;
      var rect = typeof waveCanvas.getBoundingClientRect === "function"
        ? waveCanvas.getBoundingClientRect()
        : { left: 0, width: canvasDim(waveCanvas, "width", 600) };
      var width = num(rect && rect.width) || canvasDim(waveCanvas, "width", 600);
      var left = num(rect && rect.left) || 0;
      var cx = num(event && event.clientX);
      if (cx == null || width <= 0) return;
      var frac = Math.max(0, Math.min(1, (cx - left) / width));
      abLast = side;
      seek(targetEl, frac * dur);
      renderABWaveform();
    });
  }
  $("refresh").addEventListener("click", function () { callTool("refresh", {}, "Refresh"); });
  $("btn-transport-play").addEventListener("click", function () { callTool("transport_play", {}, "Play"); });
  $("btn-transport-stop").addEventListener("click", function () { callTool("transport_stop", {}, "Stop"); });
  $("btn-project-save").addEventListener("click", function () { callTool("project_save", {}, "Save"); });
  var clipLedBtn = $("meter-clip-led");
  if (clipLedBtn) {
    clipLedBtn.addEventListener("click", function () {
      clipLatched = false;
      renderLiveMeterStrip();
    });
  }
  var healthPillBtn = $("health-pill");
  if (healthPillBtn) {
    healthPillBtn.addEventListener("click", function () {
      setActiveTab("setup", true);
    });
  }
  TAB_ORDER.forEach(function (tabKey, idx) {
    var tabBtn = $("tab-" + tabKey);
    if (!tabBtn) return;
    tabBtn.addEventListener("click", function () {
      setActiveTab(tabKey, false);
    });
    tabBtn.addEventListener("keydown", function (event) {
      if (!event) return;
      var nextIdx = null;
      if (event.key === "ArrowRight") nextIdx = (idx + 1) % TAB_ORDER.length;
      else if (event.key === "ArrowLeft") nextIdx = (idx - 1 + TAB_ORDER.length) % TAB_ORDER.length;
      else if (event.key === "Home") nextIdx = 0;
      else if (event.key === "End") nextIdx = TAB_ORDER.length - 1;
      if (nextIdx == null) return;
      if (typeof event.preventDefault === "function") event.preventDefault();
      setActiveTab(TAB_ORDER[nextIdx], true);
    });
  });
  var selfTestBtn = $("btn-run-selftest");
  if (selfTestBtn) {
    selfTestBtn.addEventListener("click", function () {
      callTool("setup_self_test", { action: "self_test" }, "Self-Test");
    });
  }
  var btnSyncSave = $("btn-sync-save");
  if (btnSyncSave) {
    btnSyncSave.addEventListener("click", function () {
      if (isBridgeOffline()) return;
      var s = state.sync && typeof state.sync === "object" ? state.sync : {};
      var doSyncSave = function () {
        if (httpApi()) {
          callTool("project_save", {}, "Save");
        } else {
          var curSync = state.sync && typeof state.sync === "object" ? state.sync : {};
          callTool("sync_save", curSync.project_path ? { project_path: curSync.project_path } : {}, "Save in FL");
        }
      };
      if (isSyncPayload(s) && syncStateKey(s) === "diverged") {
        armed("sync_save_diverged", doSyncSave);
      } else {
        disarm();
        doSyncSave();
      }
    });
  }
  $("btn-sync-reload").addEventListener("click", function () {
    var s = state.sync && typeof state.sync === "object" ? state.sync : {};
    callTool("sync_reload", s.project_path ? { project_path: s.project_path } : {}, "Reload");
  });
  $("btn-sync-ack").addEventListener("click", function () {
    var s = state.sync && typeof state.sync === "object" ? state.sync : {};
    callTool("sync_mark_reloaded", s.project_path ? { project_path: s.project_path } : {}, "Mark Reloaded");
  });
  $("morph").addEventListener("input", function () {
    renderMorph.touched = true;
    text($("morph-out"), $("morph").value + "%");
  });
  $("apply-morph").addEventListener("click", function () {
    if (isBridgeOffline()) return;
    var m = state.morph || {};
    if (!(m.from && m.to)) return;
    callTool("morph", { from: m.from || null, to: m.to || null, amount: Number($("morph").value) / 100 }, "Morph")
      .then(function () { renderMorph.touched = false; });
  });
  $("checkpoint").addEventListener("click", function () {
    armed("checkpoint_rollback", function () {
      var undoArgs = { steps: 1, dry_run: false };
      if (topJournalNeedsFlUndo()) undoArgs.allow_global_undo = true;
      callTool("checkpoint_rollback", undoArgs, undoArgs.allow_global_undo ? "FL Undo" : "Undo");
    });
  });

  var pollTimer = null;
  var pollInFlight = false;
  var pollActive = false;
  function stopStandalonePolling() {
    pollActive = false;
    clearTimeout(pollTimer);
    pollTimer = null;
  }
  function startStandalonePolling(api) {
    if (pollActive || sseAuthRejected) return;
    var rawMs = num(api.pollMs);
    if (api.pollMs === false || rawMs === 0) return;
    pollActive = true;
    var intervalMs = rawMs != null && rawMs > 0 ? Math.max(50, Math.floor(rawMs)) : 2500;
    function scheduleNext() {
      if (!pollActive || sseAuthRejected) return;
      clearTimeout(pollTimer);
      pollTimer = setTimeout(pollOnce, intervalMs);
    }
    function pollOnce() {
      pollTimer = null;
      if (!pollActive || sseAuthRejected) return;
      if (document.visibilityState === "hidden" || busy || pollInFlight) {
        scheduleNext();
        return;
      }
      pollInFlight = true;
      fetchState(api)
        .then(function (data) {
          applyConsoleState(data, data.resource_uri === CONSOLE_URI);
          render();
        })
        .catch(function (err) {
          if (err && err.status === 403) {
            sseAuthRejected = true;
            closeSse();
            stopStandalonePolling();
            connMode = "poll";
            renderConnMode();
            toast("Session token rejected (HTTP 403) — reload the console", true);
          }
        })
        .then(function () {
          pollInFlight = false;
          if (!sseAuthRejected) scheduleNext();
        });
    }
    scheduleNext();
  }

  function closeSse() {
    clearTimeout(sseReconnectTimer);
    sseReconnectTimer = null;
    clearTimeout(sseStableTimer);
    sseStableTimer = null;
    ssePendingReconnect = false;
    if (sseSource) {
      try { sseSource.close(); } catch (e) { /* ignore */ }
      sseSource = null;
    }
  }

  function startStandaloneRealtime(api) {
    var closed = false;
    if (typeof window.addEventListener === "function") {
      window.addEventListener("beforeunload", function () {
        closed = true;
        teardownConsole();
      });
    }
    var ES = typeof window.EventSource === "function"
      ? window.EventSource
      : (typeof EventSource === "function" ? EventSource : null);
    if (!ES || api.sse === false) {
      connMode = "poll";
      renderConnMode();
      startStandalonePolling(api);
      return;
    }
    function markSseHealthy() {
      clearTimeout(sseStableTimer);
      sseStableTimer = null;
      sseRetryMs = 500;
      sseErrorCount = 0;
    }
    function handlePayload(raw) {
      if (typeof raw !== "string" || !raw) return false;
      var parsed = null;
      try { parsed = JSON.parse(raw); } catch (e) { return false; }
      if (!parsed || typeof parsed !== "object" || Array.isArray(parsed)) return false;
      applyConsoleState(parsed, parsed.resource_uri === CONSOLE_URI);
      render();
      return true;
    }
    function scheduleReconnect() {
      if (closed || sseAuthRejected) return;
      if (document.visibilityState === "hidden") {
        ssePendingReconnect = true;
        return;
      }
      var baseDelay = sseRetryMs;
      var jitter = Math.floor(Math.random() * Math.max(1, Math.round(baseDelay * 0.25)));
      var delay = baseDelay + jitter;
      sseRetryMs = Math.min(8000, sseRetryMs * 2);
      clearTimeout(sseReconnectTimer);
      sseReconnectTimer = setTimeout(function () {
        sseReconnectTimer = null;
        if (closed || sseAuthRejected) return;
        if (document.visibilityState === "hidden") {
          ssePendingReconnect = true;
          return;
        }
        connect();
      }, delay);
    }
    if (typeof document.addEventListener === "function") {
      document.addEventListener("visibilitychange", function () {
        if (closed || sseAuthRejected) return;
        if (document.visibilityState !== "hidden" && ssePendingReconnect && !sseSource) {
          ssePendingReconnect = false;
          connect();
        }
      });
    }
    function connect() {
      if (closed || sseAuthRejected) return;
      if (document.visibilityState === "hidden") {
        ssePendingReconnect = true;
        return;
      }
      clearTimeout(sseStableTimer);
      sseStableTimer = null;
      if (sseSource) {
        try { sseSource.close(); } catch (e) { /* ignore */ }
        sseSource = null;
      }
      var es;
      try {
        es = new ES(eventsUrl(api));
      } catch (e) {
        connMode = "poll";
        renderConnMode();
        startStandalonePolling(api);
        return;
      }
      sseSource = es;
      var onOpen = function () {
        if (closed || sseAuthRejected || sseSource !== es) return;
        connMode = "sse";
        stopStandalonePolling();
        renderConnMode();
        clearTimeout(sseStableTimer);
        sseStableTimer = setTimeout(function () {
          sseStableTimer = null;
          if (!closed && !sseAuthRejected && sseSource === es) {
            markSseHealthy();
          }
        }, 5000);
      };
      var onState = function (ev) {
        if (closed || sseAuthRejected || sseSource !== es) return;
        if (handlePayload(ev && ev.data)) {
          markSseHealthy();
        }
      };
      var onMeters = function (ev) {
        if (closed || sseAuthRejected || sseSource !== es) return;
        var raw = ev && ev.data;
        if (typeof raw !== "string" || !raw) return;
        var parsed = null;
        try { parsed = JSON.parse(raw); } catch (e) { return; }
        if (applyMetersDelta(parsed)) {
          markSseHealthy();
        }
      };
      var onError = function (ev) {
        if (closed || sseSource !== es) return;
        clearTimeout(sseStableTimer);
        sseStableTimer = null;
        try { es.close(); } catch (e) { /* ignore */ }
        sseSource = null;
        var status = (ev && num(ev.status)) || (es && num(es.status));
        if (status === 403) {
          sseAuthRejected = true;
          closeSse();
          stopStandalonePolling();
          connMode = "poll";
          renderConnMode();
          toast("SSE authentication rejected (HTTP 403) — reload the console", true);
          return;
        }
        sseErrorCount += 1;
        if (sseErrorCount >= 3) {
          connMode = "poll";
          startStandalonePolling(api);
        } else {
          connMode = "reconnecting";
        }
        renderConnMode();
        scheduleReconnect();
      };
      if (typeof es.addEventListener === "function") {
        es.addEventListener("open", onOpen);
        es.addEventListener("state", onState);
        es.addEventListener("meters", onMeters);
        es.addEventListener("message", onState);
        es.addEventListener("error", onError);
      } else {
        es.onopen = onOpen;
        es.onmessage = onState;
        es.onerror = onError;
      }
    }
    connect();
  }

  render();
  var standaloneApi = httpApi();
  if (standaloneApi) {
    startStandaloneRealtime(standaloneApi);
  } else {
    if (typeof ResizeObserver === "function") {
      resizeObserver = new ResizeObserver(function () {
        notify("ui/notifications/size-changed", { height: Math.ceil(document.documentElement.scrollHeight) });
      });
      resizeObserver.observe(document.body);
    }
    request("ui/initialize", {
      protocolVersion: PROTOCOL,
      appInfo: { name: "fLMCP Session Console", version: "1" },
      appCapabilities: {}
    }).then(function () { notify("ui/notifications/initialized", {}); })
      .catch(function () { /* standalone preview: no host */ });
  }
})();
